use super::ImageFamily;
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        box_prompt_embedding::BoxPromptEmbedding,
        spatial_prompt_encoder::{PromptAttention, SpatialPromptEncoder, SpatialPromptLayer},
    },
    nn::{Activation, LayerNorm, Linear, Mlp},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    geometry_encoder_config: Option<Geometry>,
}

#[derive(Deserialize, Default)]
pub(super) struct Geometry {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    hidden_size: Option<usize>,
    roi_size: Option<usize>,
    num_layers: Option<usize>,
    num_attention_heads: Option<NonZeroUsize>,
    intermediate_size: Option<usize>,
    hidden_act: Option<String>,
}

pub struct ImportedSam3BoxEmbedding {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
    pub roi_size: usize,
}

/// Import the box embedding stage of `Sam3Model` before appending CLS or
/// running the geometry transformer. Feed normalized `boxes` in center-x,
/// center-y, width, height order, binary `box_labels`, and the last detector
/// pyramid level as `vision_features`. Use at least one box and positive
/// spatial extents per image.
pub fn import_sam3_box_embedding_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3BoxEmbedding> {
    let geometry = read_geometry(&vision_config(directory, options)?)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = geometry.bind_embedding(&source, "")?;
    let graph = component
        .build(options.graph_limits)
        .context("build SAM3 box coordinate and region embeddings")?;
    let (artifact, weights) = bind_component(
        "sam3_box_embedding",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3BoxEmbedding {
        graph: artifact.into_parts().0,
        weights,
        width: component.width,
        roi_size: component.roi_size,
    })
}

impl Geometry {
    pub(super) fn bind_embedding(
        &self,
        source: &AdmittedSafeTensors,
        prefix: &str,
    ) -> Result<BoxPromptEmbedding> {
        let width = self.hidden_size.unwrap_or(256);
        let roi_size = self.roi_size.unwrap_or(7);
        ensure!(
            width > 0
                && width.is_multiple_of(4)
                && width
                    .checked_add(2)
                    .is_some_and(|w| i64::try_from(w).is_ok())
                && roi_size > 0
                && i64::try_from(roi_size).is_ok(),
            "SAM3 geometry hidden_size={width} must be divisible by four and roi_size={roi_size} must be positive; both must fit ONNX Int64"
        );
        let namespace = format!("{prefix}geometry_encoder.");
        let mut roles = Roles::in_namespace(
            source,
            &namespace,
            "label_embed.weight",
            Some(DataType::Float32),
        )?;
        Ok(BoxPromptEmbedding {
            width,
            roi_size,
            direct: linear(&mut roles, "boxes_direct_project", width, 4)?,
            positional: linear(&mut roles, "boxes_pos_enc_project", width, width + 2)?,
            vision_norm: norm(&mut roles, "vision_layer_norm", width)?,
            pooled: [
                roles.take_parameter(
                    "boxes_pool_project.weight",
                    &[width, width, roi_size, roi_size],
                )?,
                roles.take_parameter("boxes_pool_project.bias", &[width])?,
            ],
            labels: roles.take_parameter("label_embed.weight", &[2, width])?,
        })
    }
}

pub(super) fn read_geometry(bytes: &[u8]) -> Result<Geometry> {
    let family = ImageFamily::read(bytes)?;
    let geometry_type = match family {
        ImageFamily::Standard => "sam3_geometry_encoder",
        ImageFamily::LiteText => "sam3_lite_text_geometry_encoder",
    };
    let config: Config = serde_json::from_slice(bytes).context("read SAM3 geometry config")?;
    let geometry = config.geometry_encoder_config.unwrap_or_default();
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a,[n] if n == family.architecture()))
            && geometry
                .model_type
                .as_deref()
                .is_none_or(|m| m == geometry_type)
            && geometry.auto_map.is_none(),
        "SAM3 box embedding requires built-in {} and {geometry_type} configs without custom code",
        family.architecture()
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|d| d == DataType::Float32),
        "SAM3 box embedding does not support {dtype:?}; provide original Float32 checkpoint weights"
    );
    Ok(geometry)
}

pub struct ImportedSam3GeometryEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
}

/// Refine prepared box embeddings and a right-padded Boolean `box_mask`
/// with the detector feature map and its corresponding spatial positions.
/// Returns CLS-augmented `last_hidden_state` and Boolean `attention_mask`.
pub fn import_sam3_geometry_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3GeometryEncoder> {
    let config = read_geometry(&vision_config(directory, options)?)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = config.bind_encoder(&source, "")?;
    let graph = component
        .build(options.graph_limits)
        .context("build SAM3 geometry refinement")?;
    let (artifact, weights) = bind_component(
        "sam3_geometry_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3GeometryEncoder {
        graph: artifact.into_parts().0,
        weights,
        width: component.width.get(),
    })
}

impl Geometry {
    pub(super) fn bind_encoder(
        &self,
        source: &AdmittedSafeTensors,
        prefix: &str,
    ) -> Result<SpatialPromptEncoder> {
        let width = self.hidden_size.unwrap_or(256);
        let heads = self
            .num_attention_heads
            .unwrap_or(NonZeroUsize::new(8).unwrap());
        let inner = self.intermediate_size.unwrap_or(2048);
        let depth = self.num_layers.unwrap_or(3);
        let width_type = validate_layers(width, inner, heads, depth)?;
        let activation = activation(self.hidden_act.as_deref())?;
        let namespace = format!("{prefix}geometry_encoder.");
        let mut roles = Roles::in_namespace(
            source,
            &namespace,
            "cls_embed.weight",
            Some(DataType::Float32),
        )?;
        let layers = bind_layers(&mut roles, width, inner, depth, activation)?;
        Ok(SpatialPromptEncoder {
            width: width_type,
            heads,
            cls: roles.take_parameter("cls_embed.weight", &[1, width])?,
            projection: linear(&mut roles, "final_proj", width, width)?,
            prompt_norm: norm(&mut roles, "prompt_layer_norm", width)?,
            layers,
            output_norm: norm(&mut roles, "output_layer_norm", width)?,
        })
    }
}

pub(super) fn validate_layers(
    width: usize,
    inner: usize,
    heads: NonZeroUsize,
    depth: usize,
) -> Result<NonZeroUsize> {
    ensure!(
        width.is_multiple_of(heads.get())
            && i64::try_from(width).is_ok()
            && inner > 0
            && i64::try_from(inner).is_ok()
            && (1..=512).contains(&depth),
        "SAM3 prompt-conditioned layers need 1..=512 layers, positive Int64 widths and hidden_size divisible by num_attention_heads"
    );
    NonZeroUsize::new(width).context("SAM3 prompt-conditioned layers require positive hidden_size")
}

pub(super) fn activation(name: Option<&str>) -> Result<Activation> {
    Ok(match name.unwrap_or("relu") {
        "relu" => Activation::Relu,
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "silu" => Activation::Silu,
        other => anyhow::bail!(
            "SAM3 prompt-conditioned layers do not support hidden_act={other:?}; use a built-in activation"
        ),
    })
}

pub(super) fn bind_layers(
    roles: &mut Roles<'_>,
    width: usize,
    inner: usize,
    depth: usize,
    activation: Activation,
) -> Result<Vec<SpatialPromptLayer>> {
    let layers = (0..depth)
        .map(|i| {
            let name = |role: &str| format!("layers.{i}.{role}");
            Ok(SpatialPromptLayer {
                self_attention: attention(roles, &name("self_attn"), width)?,
                cross_attention: attention(roles, &name("cross_attn"), width)?,
                norms: [
                    norm(roles, &name("layer_norm1"), width)?,
                    norm(roles, &name("layer_norm2"), width)?,
                    norm(roles, &name("layer_norm3"), width)?,
                ],
                mlp: Mlp::new(
                    linear(roles, &name("mlp.fc1"), inner, width)?,
                    linear(roles, &name("mlp.fc2"), width, inner)?,
                    activation,
                )?,
            })
        })
        .collect::<Result<_>>()?;
    if let Some(key) = roles.source.keys().find(|key| key.starts_with("layers.")) {
        anyhow::bail!(
            "unexpected SAM3 layer tensor {key:?}; restore the weights matching the layer configuration"
        );
    }
    Ok(layers)
}

pub(super) fn linear(
    roles: &mut Roles<'_>,
    name: &str,
    out: usize,
    input: usize,
) -> Result<Linear> {
    Ok(Linear::new(
        roles.take_parameter(&format!("{name}.weight"), &[out, input])?,
        Some(roles.take_parameter(&format!("{name}.bias"), &[out])?),
        DataType::Float32,
    )?)
}

pub(super) fn norm(roles: &mut Roles<'_>, name: &str, width: usize) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        roles.take_parameter(&format!("{name}.weight"), &[width])?,
        Some(roles.take_parameter(&format!("{name}.bias"), &[width])?),
        1e-5,
        DataType::Float32,
    )?)
}

pub(super) fn attention(
    roles: &mut Roles<'_>,
    name: &str,
    width: usize,
) -> Result<PromptAttention> {
    Ok(PromptAttention {
        query: linear(roles, &format!("{name}.q_proj"), width, width)?,
        key: linear(roles, &format!("{name}.k_proj"), width, width)?,
        value: linear(roles, &format!("{name}.v_proj"), width, width)?,
        output: linear(roles, &format!("{name}.o_proj"), width, width)?,
    })
}
