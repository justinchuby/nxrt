//! Source binding for Rice-ViT vision components.
use super::open_component_weights as open_component;
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::grid_rotary_vision::patch_projection::VideoPatchProjection;
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const NAMESPACE: &str = "patch_embed.proj.";
const WEIGHT: &str = "patch_embed.proj.weight";

mod block;
mod merger;
mod prelude;
mod tower;
pub use block::import_llava_onevision15_frame_block_checkpoint;
pub use merger::import_llava_onevision15_merger_checkpoint;
pub use prelude::import_llava_onevision15_frame_prelude_checkpoint;
pub use tower::{
    ImportedLlavaOnevision15Vision, LlavaOnevision15VisionInputs,
    import_llava_onevision15_vision_checkpoint,
};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("llava_onevision1_5")
    .with_explicit_component("import_llava_onevision15_vision_checkpoint");
pub(crate) const VISION_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("llava_onevision1_5_vision")
        .with_explicit_component("import_llava_onevision15_vision_checkpoint");

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(skip)]
    prefix: &'static str,
}

#[derive(Deserialize)]
struct Standalone {
    architectures: Option<Vec<String>>,
    #[serde(flatten)]
    vision: Vision,
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    in_channels: NonZeroUsize,
    patch_size: NonZeroUsize,
    temporal_patch_size: Option<NonZeroUsize>,
    spatial_merge_size: Option<NonZeroUsize>,
    out_hidden_size: Option<NonZeroUsize>,
    layer_norm_eps: Option<f32>,
    #[serde(alias = "num_attention_heads")]
    num_heads: Option<NonZeroUsize>,
    #[serde(alias = "num_hidden_layers")]
    depth: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    hidden_act: Option<String>,
    head_dim: Option<NonZeroUsize>,
    rope_parameters: Option<tower::Rope>,
    rope_theta: Option<f64>,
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
    let cfg = Parent::read(directory)?;
    let key = cfg.key(WEIGHT);
    let source = open_component(directory, &cfg.key(NAMESPACE), &[&key], admission.clone())?;
    let (stem, patch_shape) = bind_stem(&cfg, &source)?;
    let graph = stem
        .build(options.graph_limits)
        .context("build LLaVA OneVision 1.5 patch embeddings with ONNX opset 29")?;
    let (graph, weights) = bind_graph("llava_onevision15_patch_stem", graph, &source, admission)?;
    Ok(ImportedLlavaOnevision15PatchStem {
        graph,
        weights,
        dtype: stem.dtype(),
        patch_shape,
    })
}

fn bind_stem(
    cfg: &Parent,
    source: &AdmittedSafeTensors,
) -> Result<(VideoPatchProjection, [usize; 3])> {
    let v = &cfg.vision_config;
    let namespace = cfg.key(NAMESPACE);
    let mut roles = Roles::in_namespace(source, &namespace, "weight", cfg.dtype()?)?;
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
    Ok((VideoPatchProjection::spatial(weight, None)?, patch_shape))
}

impl Parent {
    fn read(directory: &Path) -> Result<Self> {
        let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
        let identity = resolver::checkpoint_identity(&bytes)?;
        if identity.model_type == "llava_onevision1_5_vision" {
            let cfg: Standalone = serde_json::from_slice(&bytes)
                .context("read standalone LLaVA OneVision 1.5 vision configuration")?;
            ensure!(
                cfg.architectures
                    .as_deref()
                    .is_none_or(|a| a == ["LlavaOnevision15VisionModel"])
                    && cfg
                        .vision
                        .temporal_patch_size
                        .is_none_or(|n| n == NonZeroUsize::MIN),
                "standalone LLaVA OneVision 1.5 vision requires LlavaOnevision15VisionModel with one frame per patch"
            );
            return Ok(Self {
                architectures: cfg.architectures,
                vision_config: cfg.vision,
                dtype: None,
                torch_dtype: None,
                prefix: "",
            });
        }
        ensure!(
            identity.model_type == "llava_onevision1_5",
            "LLaVA OneVision 1.5 vision import requires a standalone vision or Transformers parent config"
        );
        let mut cfg: Parent = serde_json::from_slice(&bytes)
            .context("read LLaVA OneVision 1.5 Rice-ViT patch geometry")?;
        let v = &cfg.vision_config;
        ensure!(
            cfg.architectures
                .as_deref()
                .is_none_or(|a| a == ["LlavaOnevision1_5ForConditionalGeneration"])
                && matches!(
                    v.model_type.as_str(),
                    "rice_vit" | "llava_onevision1_5_vision"
                )
                && v.temporal_patch_size.is_none_or(|n| n == NonZeroUsize::MIN),
            "LLaVA OneVision 1.5 vision import needs a Rice-ViT config with one frame per patch"
        );
        cfg.prefix = "visual.";
        Ok(cfg)
    }

    fn key(&self, relative: &str) -> String {
        format!("{}{relative}", self.prefix)
    }

    fn class_prefix(&self) -> &'static str {
        if self.prefix.is_empty() {
            "cls_embeddings."
        } else {
            ""
        }
    }

    fn dtype(&self) -> Result<Option<DataType>> {
        let v = &self.vision_config;
        Ok(
            declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(declared_dtype(
                self.dtype.as_deref(),
                self.torch_dtype.as_deref(),
            )?),
        )
    }
}

fn bind_graph(
    name: &str,
    graph: Graph,
    source: &AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<(Graph, Arc<WeightStore>)> {
    let (artifact, weights) = bind_component(
        name,
        ComponentArtifact::from_graph(graph),
        source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}
