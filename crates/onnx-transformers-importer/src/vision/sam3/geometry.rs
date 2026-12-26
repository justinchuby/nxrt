use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, resolver::checkpoint_identity, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::box_prompt_embedding::BoxPromptEmbedding,
    nn::{LayerNorm, Linear},
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    geometry_encoder_config: Option<Geometry>,
}

#[derive(Deserialize, Default)]
struct Geometry {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    hidden_size: Option<usize>,
    roi_size: Option<usize>,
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
    let bytes = vision_config(directory, options)?;
    ensure!(
        checkpoint_identity(&bytes)?.model_type == "sam3",
        "SAM3 box embedding requires a full built-in Sam3Model checkpoint"
    );
    let config: Config = serde_json::from_slice(&bytes).context("read SAM3 geometry config")?;
    let geometry = config.geometry_encoder_config.unwrap_or_default();
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a,[n] if n == "Sam3Model"))
            && geometry
                .model_type
                .as_deref()
                .is_none_or(|m| m == "sam3_geometry_encoder")
            && geometry.auto_map.is_none(),
        "SAM3 box embedding requires built-in Sam3Model and geometry configs without custom code"
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|d| d == DataType::Float32),
        "SAM3 box embedding does not support {dtype:?}; provide original Float32 checkpoint weights"
    );
    let width = geometry.hidden_size.unwrap_or(256);
    let roi_size = geometry.roi_size.unwrap_or(7);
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
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::in_namespace(
        &source,
        "geometry_encoder.",
        "label_embed.weight",
        Some(DataType::Float32),
    )?;
    let mut linear = |name, input| -> Result<Linear> {
        Ok(Linear::new(
            roles.take_parameter(&format!("{name}.weight"), &[width, input])?,
            Some(roles.take_parameter(&format!("{name}.bias"), &[width])?),
            DataType::Float32,
        )?)
    };
    let direct = linear("boxes_direct_project", 4)?;
    let positional = linear("boxes_pos_enc_project", width + 2)?;
    let component = BoxPromptEmbedding {
        width,
        roi_size,
        direct,
        positional,
        vision_norm: LayerNorm::new(
            roles.take_parameter("vision_layer_norm.weight", &[width])?,
            Some(roles.take_parameter("vision_layer_norm.bias", &[width])?),
            1e-5,
            DataType::Float32,
        )?,
        pooled: [
            roles.take_parameter(
                "boxes_pool_project.weight",
                &[width, width, roi_size, roi_size],
            )?,
            roles.take_parameter("boxes_pool_project.bias", &[width])?,
        ],
        labels: roles.take_parameter("label_embed.weight", &[2, width])?,
    };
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
        width,
        roi_size,
    })
}
