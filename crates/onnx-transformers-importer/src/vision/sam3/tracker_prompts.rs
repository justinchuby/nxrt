use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component,
    config::declared_dtype,
    open_checkpoint_weights,
    resolver::checkpoint_identity,
    vision::{Size, vision_config},
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
pub use nxrt_mobius::models::fourier_sparse_prompts::SparsePrompts as Sam3TrackerSparsePrompts;
use nxrt_mobius::{
    builder::Parameter,
    models::{dense_mask_prompts::DenseMaskPrompts, fourier_sparse_prompts::FourierSparsePrompts},
    nn::{Activation, LayerNorm},
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    prompt_encoder_config: Option<PromptConfig>,
    image_size: Option<Size>,
}

#[derive(Default, Deserialize)]
pub(super) struct PromptConfig {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    hidden_size: Option<usize>,
    num_point_embeddings: Option<usize>,
    mask_input_channels: Option<usize>,
    layer_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedSam3TrackerPrompts {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_side: usize,
    pub grid_side: usize,
    pub width: usize,
}

/// Import sparse tracker prompts without a mask input. Use pixel-space
/// points `[batch, sets, points, 2]`, labels `[batch, sets, points]`,
/// and/or pixel-space corner boxes `[batch, sets, 4]`.
pub fn import_sam3_tracker_prompts_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    prompts: Sam3TrackerSparsePrompts,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerPrompts> {
    let prompt = read_prompt_config(&vision_config(directory, options)?)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = prompt.bind_sparse(&source)?;
    let graph = component
        .build(prompts, options.graph_limits)
        .context("build SAM3 tracker sparse prompt embeddings")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_prompts",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerPrompts {
        graph: artifact.into_parts().0,
        weights,
        image_side: component.image_side,
        grid_side: component.grid_side,
        width: component.width,
    })
}

impl PromptConfig {
    pub(super) fn bind_sparse(&self, source: &AdmittedSafeTensors) -> Result<FourierSparsePrompts> {
        let (image_side, _, grid_side) = self.geometry()?;
        let width = self.width();
        let labels = self.num_point_embeddings.unwrap_or(4);
        ensure!(
            width > 0
                && width.is_multiple_of(2)
                && labels >= 4
                && [width, labels]
                    .into_iter()
                    .all(|x| i64::try_from(x).is_ok()),
            "SAM3 tracker needs positive even hidden_size and at least four point embeddings within ONNX Int64"
        );
        let (namespace, _) = prompt_namespaces(source)?;
        let mut roles = Roles::in_namespace(
            source,
            namespace,
            "point_embed.weight",
            Some(DataType::Float32),
        )?;
        let component = FourierSparsePrompts {
            image_side,
            grid_side,
            width,
            fourier: roles
                .take_parameter("shared_embedding.positional_embedding", &[2, width / 2])?,
            labels: roles.take_parameter("point_embed.weight", &[labels, width])?,
            not_a_point: roles.take_parameter("not_a_point_embed.weight", &[1, width])?,
            no_mask: roles.take_parameter("no_mask_embed.weight", &[1, width])?,
        };
        if let Some(key) = roles
            .source
            .keys()
            .find(|key| !key.starts_with("mask_embed."))
        {
            anyhow::bail!(
                "unexpected SAM3 tracker prompt tensor {namespace}{key}; restore the original sparse prompt weights"
            );
        }
        Ok(component)
    }
}

pub(super) fn read_prompt_config(bytes: &[u8]) -> Result<PromptConfig> {
    read_prompt_config_for(bytes, false)
}

pub(super) fn read_prompt_config_for(bytes: &[u8], video: bool) -> Result<PromptConfig> {
    let (model, architecture, nested) = if video {
        (
            "sam3_tracker_video",
            "Sam3TrackerVideoModel",
            "sam3_tracker_video_prompt_encoder",
        )
    } else {
        (
            "sam3_tracker",
            "Sam3TrackerModel",
            "sam3_tracker_prompt_encoder",
        )
    };
    ensure!(
        checkpoint_identity(bytes)?.model_type == model,
        "SAM3 tracker prompts require a built-in {architecture} checkpoint"
    );
    let config: Config =
        serde_json::from_slice(bytes).context("read SAM3 tracker prompt config")?;
    let mut prompt = config.prompt_encoder_config.unwrap_or_default();
    if video {
        prompt.image_size = config.image_size;
    }
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == architecture))
            && prompt
                .model_type
                .as_deref()
                .is_none_or(|name| name.is_empty() || name == nested)
            && prompt.auto_map.is_none(),
        "SAM3 tracker prompts require the original built-in tracker and prompt encoder configs"
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let prompt_dtype = declared_dtype(prompt.dtype.as_deref(), prompt.torch_dtype.as_deref())?;
    ensure!(
        [dtype, prompt_dtype]
            .into_iter()
            .flatten()
            .all(|d| d == DataType::Float32),
        "SAM3 tracker prompts require original Float32 weights, got model dtype {dtype:?} and prompt dtype {prompt_dtype:?}"
    );
    Ok(prompt)
}

pub(super) fn bind_image_fourier(source: &AdmittedSafeTensors, width: usize) -> Result<Parameter> {
    let (_, prefix) = prompt_namespaces(source)?;
    let namespace = format!("{prefix}shared_image_embedding.");
    let mut roles = Roles::in_namespace(
        source,
        &namespace,
        "positional_embedding",
        Some(DataType::Float32),
    )?;
    roles.take_parameter("positional_embedding", &[2, width / 2])
}

impl PromptConfig {
    pub(super) fn width(&self) -> usize {
        self.hidden_size.unwrap_or(256)
    }

    pub(super) fn geometry(&self) -> Result<(usize, usize, usize)> {
        let image_side = square(self.image_size.as_ref(), 1008, "image_size")?;
        let patch = square(self.patch_size.as_ref(), 14, "patch_size")?;
        ensure!(
            patch <= image_side,
            "SAM3 tracker patch_size={patch} exceeds image_size={image_side}; restore the original geometry"
        );
        Ok((image_side, patch, image_side / patch))
    }
}

fn prompt_namespaces(source: &AdmittedSafeTensors) -> Result<(&'static str, &'static str)> {
    let namespaces = ["prompt_encoder.", "tracker_model.prompt_encoder."];
    let mut present = [false; 2];
    for (key, _) in source.tensors() {
        for (seen, namespace) in present.iter_mut().zip(namespaces) {
            *seen |= key.starts_with(namespace);
        }
    }
    Ok(match present {
        [true, false] => (namespaces[0], ""),
        [false, true] => (namespaces[1], "tracker_model."),
        _ => anyhow::bail!(
            "SAM3 tracker prompts require exactly one original prompt_encoder namespace (canonical/wrapped presence: {present:?}); restore a complete, unmixed checkpoint"
        ),
    })
}

pub struct ImportedSam3TrackerMaskPrompt {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub mask_side: usize,
    pub grid_side: usize,
    pub width: usize,
}

/// Import tracker mask prompt downsampling and the image-wide position grid.
/// Feed Float32 `input_masks` shaped `[batch, 1, mask_side, mask_side]`.
pub fn import_sam3_tracker_mask_prompt_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskPrompt> {
    let prompt = read_prompt_config(&vision_config(directory, options)?)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = prompt.bind_dense(&source)?;
    let graph = component
        .build(options.graph_limits)
        .context("build SAM3 tracker mask prompts and image position grid")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_mask_prompt",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerMaskPrompt {
        graph: artifact.into_parts().0,
        weights,
        mask_side: component.mask_side,
        grid_side: component.grid_side,
        width: prompt.width(),
    })
}

impl PromptConfig {
    pub(super) fn bind_dense(&self, source: &AdmittedSafeTensors) -> Result<DenseMaskPrompts> {
        let (image_side, patch, grid_side) = self.geometry()?;
        let mask_side = image_side
            .checked_mul(4)
            .map(|side| side / patch)
            .filter(|&side| i64::try_from(side).is_ok())
            .context("SAM3 tracker mask input side must fit ONNX Int64")?;
        let width = self.width();
        let channels = self.mask_input_channels.unwrap_or(16);
        ensure!(
            width > 0
                && width.is_multiple_of(2)
                && channels > 0
                && channels.is_multiple_of(4)
                && [width, channels]
                    .into_iter()
                    .all(|n| i64::try_from(n).is_ok()),
            "SAM3 tracker mask encoding needs a positive even hidden_size and mask_input_channels divisible by four"
        );
        let epsilon = self.layer_norm_eps.unwrap_or(1e-6);
        let activation = match self.hidden_act.as_deref().unwrap_or("gelu") {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "relu" => Activation::Relu,
            "silu" => Activation::Silu,
            name => anyhow::bail!(
                "SAM3 tracker mask encoding does not support hidden_act={name:?}; use the original supported activation"
            ),
        };
        let (namespace, _) = prompt_namespaces(source)?;
        let namespace = format!("{namespace}mask_embed.");
        let mut roles =
            Roles::in_namespace(source, &namespace, "conv1.weight", Some(DataType::Float32))?;
        let mut conv = |name, out, input, kernel| {
            Ok::<_, anyhow::Error>([
                roles.take_parameter(&format!("{name}.weight"), &[out, input, kernel, kernel])?,
                roles.take_parameter(&format!("{name}.bias"), &[out])?,
            ])
        };
        let inner = channels / 4;
        let convolutions = [
            conv("conv1", inner, 1, 2)?,
            conv("conv2", channels, inner, 2)?,
            conv("conv3", width, channels, 1)?,
        ];
        let mut norm = |name, size| {
            Ok::<_, anyhow::Error>(LayerNorm::new(
                roles.take_parameter(&format!("{name}.weight"), &[size])?,
                Some(roles.take_parameter(&format!("{name}.bias"), &[size])?),
                epsilon,
                DataType::Float32,
            )?)
        };
        let norms = [norm("layer_norm1", inner)?, norm("layer_norm2", channels)?];
        if let Some(key) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected SAM3 tracker mask tensor {namespace}{key}; restore the original mask prompt checkpoint"
            );
        }
        let image_fourier = bind_image_fourier(source, width)?;
        Ok(DenseMaskPrompts {
            mask_side,
            grid_side,
            convolutions,
            norms,
            activation,
            image_fourier,
        })
    }
}

fn square(size: Option<&Size>, default: usize, field: &str) -> Result<usize> {
    let [h, w] = match size {
        None => [default; 2],
        Some(Size::Scalar(n)) => [*n; 2],
        Some(Size::Pair(dims)) => *dims,
    };
    ensure!(
        h == w && h > 0 && i64::try_from(h).is_ok(),
        "SAM3 tracker {field}={h}x{w} must be square, positive, and within ONNX Int64"
    );
    Ok(h)
}
