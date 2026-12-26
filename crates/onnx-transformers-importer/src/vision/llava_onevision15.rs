//! Source binding for the original biasless Rice-ViT patch projection.
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::grid_rotary_vision::patch_projection::VideoPatchProjection;
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const NAMESPACE: &str = "visual.patch_embed.proj.";
const WEIGHT: &str = "visual.patch_embed.proj.weight";

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("llava_onevision1_5")
    .with_explicit_component("import_llava_onevision15_patch_stem_checkpoint");

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    in_channels: NonZeroUsize,
    patch_size: NonZeroUsize,
    temporal_patch_size: Option<NonZeroUsize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedLlavaOnevision15PatchStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    /// Flattened rows use channel/height/width order.
    pub patch_shape: [usize; 3],
}

/// Import patch projection from a LLaVA OneVision 1.5 Transformers parent.
/// Pass Float32 flattened complete patches in processor order. CLS, rotary
/// position handling, and the transformer and merger are separate.
pub fn import_llava_onevision15_patch_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLlavaOnevision15PatchStem> {
    ensure!(
        options.context_limit.is_none(),
        "LLaVA OneVision 1.5 patch projection does not use a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "llava_onevision1_5",
        "LLaVA OneVision 1.5 patch projection requires the llava_onevision1_5 Transformers parent config"
    );
    let cfg: Parent = serde_json::from_slice(&bytes)
        .context("read LLaVA OneVision 1.5 Rice-ViT patch geometry")?;
    let v = cfg.vision_config;
    ensure!(
        cfg.architectures
            .as_deref()
            .is_none_or(|a| a == ["LlavaOnevision1_5ForConditionalGeneration"])
            && matches!(
                v.model_type.as_str(),
                "rice_vit" | "llava_onevision1_5_vision"
            )
            && v.temporal_patch_size.is_none_or(|n| n == NonZeroUsize::MIN),
        "LLaVA OneVision 1.5 patch projection needs a Rice-ViT vision config with one frame per patch"
    );
    let source = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect LLaVA OneVision 1.5 weight index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read LLaVA OneVision 1.5 SafeTensors index")?;
        ensure!(
            index
                .weight_map
                .keys()
                .filter(|k| k.starts_with(NAMESPACE))
                .all(|k| k == WEIGHT),
            "LLaVA OneVision 1.5 patch projection is biasless; supply the original projection tensor"
        );
        index.open_selected(directory, [WEIGHT], admission.clone())?
    } else {
        open_checkpoint_weights(directory, admission.clone())?
    };
    let dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(declared_dtype(
        cfg.dtype.as_deref(),
        cfg.torch_dtype.as_deref(),
    )?);
    let mut roles = Roles::in_namespace(&source, NAMESPACE, "weight", dtype)?;
    let patch = v.patch_size.get();
    let patch_shape = [v.in_channels.get(), patch, patch];
    let weight = roles.take_parameter(
        "weight",
        &[v.hidden_size.get(), patch_shape[0], patch, patch],
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected LLaVA OneVision 1.5 patch tensor {:?}; restore the original biasless projection",
        roles.source.keys().next()
    );
    let stem = VideoPatchProjection::spatial(weight)?;
    let graph = stem
        .build(options.graph_limits)
        .context("build LLaVA OneVision 1.5 patch embeddings with ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "llava_onevision15_patch_stem",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedLlavaOnevision15PatchStem {
        graph: artifact.into_parts().0,
        weights,
        dtype: stem.dtype(),
        patch_shape,
    })
}
