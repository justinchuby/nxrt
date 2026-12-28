//! Checkpoint binding for the original Ovis2.5 visual tokenizer patch projection.

use super::{merge_coordinates, open_component_weights};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, read_checkpoint_metadata, resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::grid_rotary_vision::patch_projection::VideoPatchProjection;
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const NAMESPACE: &str = "visual_tokenizer.vit.vision_model.embeddings.patch_embedding.";
const KEYS: [&str; 2] = [
    "visual_tokenizer.vit.vision_model.embeddings.patch_embedding.weight",
    "visual_tokenizer.vit.vision_model.embeddings.patch_embedding.bias",
];

mod block;
mod embedding;
mod encoder;
mod positions;
mod preprocessing;
mod standalone;
mod text;
mod tokenizer;
mod vision_pipeline;
pub use block::import_ovis25_vision_block_checkpoint;
pub use embedding::{
    Ovis25VisualEmbeddingInput, import_ovis25_transformers_visual_prompt_checkpoint,
    import_ovis25_visual_embedding_checkpoint, import_ovis25_visual_prompt_checkpoint,
    prepare_ovis25_transformers_prompt_ids,
};
pub use encoder::{
    ImportedOvis25VisionEncoder, Ovis25VisionEncoderInputs, import_ovis25_vision_encoder_checkpoint,
};
pub use positions::{
    ImportedOvis25PositionTaps, ImportedOvis25Positions, Ovis25PositionInputs, Ovis25PositionTaps,
    import_ovis25_position_taps_checkpoint, import_ovis25_positions_checkpoint,
};
pub use preprocessing::{
    ImportedOvis25VideoPreprocessing, import_ovis25_transformers_image_program,
    import_ovis25_transformers_video_preprocessing,
};
pub use standalone::{
    ImportedOvis25StandaloneVision, Ovis25FramewiseVideoInputs, Ovis25StandaloneVisionInputs,
    import_ovis25_standalone_vision_checkpoint, import_ovis25_transformers_vision_checkpoint,
    import_ovis25_transformers_vision_embeddings_checkpoint,
    import_ovis25_transformers_vision_tokens_checkpoint,
};
pub use text::{
    ImportedOvis25Text, ImportedOvis25TransformersText, import_ovis25_text_checkpoint,
    import_ovis25_transformers_text_checkpoint,
};
pub use tokenizer::{
    import_ovis25_transformers_visual_tokenizer_checkpoint,
    import_ovis25_visual_tokenizer_checkpoint,
};
pub use vision_pipeline::{
    ImportedOvis25Vision, Ovis25VisionInputs, import_ovis25_vision_checkpoint,
};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("ovis2_5").with_explicit_component("import_ovis25_vision_checkpoint");
pub(crate) const STANDALONE_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("ovis2_5_vision")
        .with_explicit_component("import_ovis25_standalone_vision_checkpoint");

const STANDALONE_PATCH_NS: &str = "embeddings.patch_embedding.";
const STANDALONE_PATCH_KEYS: [&str; 2] = [
    "embeddings.patch_embedding.weight",
    "embeddings.patch_embedding.bias",
];

#[derive(Deserialize)]
struct Parent {
    model_type: String,
    architectures: Option<Vec<String>>,
    auto_map: Option<PublishedMap>,
    vit_config: Vision,
    hidden_size: Option<NonZeroUsize>,
    llm_config: Option<serde_json::Value>,
    visual_vocab_size: Option<NonZeroUsize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PublishedMap {
    #[serde(rename = "AutoConfig")]
    config: String,
    #[serde(rename = "AutoModelForCausalLM")]
    model: String,
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    num_channels: NonZeroUsize,
    patch_size: NonZeroUsize,
    num_patches: i64,
    temporal_patch_size: Option<NonZeroUsize>,
    image_size: Option<NonZeroUsize>,
    hidden_stride: Option<NonZeroUsize>,
    preserve_original_pe: Option<bool>,
    num_hidden_layers: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    layer_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    use_rope: Option<bool>,
    fullatt_block_indexes: Option<String>,
}

#[derive(Deserialize)]
struct StandaloneVision {
    architectures: Option<Vec<String>>,
    hidden_size: Option<NonZeroUsize>,
    image_size: Option<NonZeroUsize>,
    patch_size: Option<NonZeroUsize>,
    spatial_merge_size: Option<NonZeroUsize>,
    num_channels: Option<NonZeroUsize>,
    temporal_patch_size: Option<NonZeroUsize>,
    num_hidden_layers: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    layer_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    layer_types: Option<Vec<String>>,
    window_size: Option<NonZeroUsize>,
    rope_parameters: Option<StandaloneRope>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    vocab_size: Option<NonZeroUsize>,
    num_visual_indicator_tokens: Option<NonZeroUsize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StandaloneRope {
    rope_type: String,
    rope_theta: f64,
}

fn is_standalone_vision(bytes: &[u8]) -> Result<bool> {
    #[derive(Deserialize)]
    struct ModelType<'a> {
        model_type: &'a str,
    }
    let model: ModelType<'_> =
        serde_json::from_slice(bytes).context("read Ovis2.5 vision model_type")?;
    Ok(model.model_type == "ovis2_5_vision")
}

impl StandaloneVision {
    fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(
            checkpoint_identity(bytes)?.model_type == "ovis2_5_vision",
            "standalone Ovis2.5 vision requires model_type=ovis2_5_vision"
        );
        let cfg: Self = serde_json::from_slice(bytes)
            .context("read standalone Ovis2.5 vision configuration")?;
        ensure!(
            cfg.architectures
                .as_deref()
                .is_none_or(|a| a == ["Ovis2_5VisionModel"]),
            "standalone Ovis2.5 vision requires Ovis2_5VisionModel, got {:?}",
            cfg.architectures
        );
        Ok(cfg)
    }

    fn dtype(&self) -> Result<Option<DataType>> {
        declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())
    }

    fn patch_shape(&self) -> Result<[usize; 3]> {
        let channels = self.num_channels.map_or(3, NonZeroUsize::get)
            .checked_mul(self.temporal_patch_size.map_or(1, NonZeroUsize::get))
            .filter(|&n| i64::try_from(n).is_ok())
            .context("Ovis2.5 folded channel count exceeds Int64; check num_channels and temporal_patch_size")?;
        let patch = self.patch_size.map_or(16, NonZeroUsize::get);
        Ok([channels, patch, patch])
    }

    fn width(&self) -> usize {
        self.hidden_size.map_or(1152, NonZeroUsize::get)
    }
    fn merge(&self) -> usize {
        self.spatial_merge_size.map_or(2, NonZeroUsize::get)
    }
}

pub struct ImportedOvis25PatchStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    /// Flattened rows use folded channel (channel × time), height, width order.
    pub patch_shape: [usize; 3],
}

/// Import the biased rank-four patch projection from a standalone or original parent checkpoint.
/// Pass prepared Float32 patch rows in processor order. Positions are not added.
pub fn import_ovis25_patch_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25PatchStem> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 patch projection does not use a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (source, stem, patch_shape) = if is_standalone_vision(&bytes)? {
        let cfg = StandaloneVision::parse(&bytes)?;
        let shape = cfg.patch_shape()?;
        let namespace = STANDALONE_PATCH_NS;
        let source = open_component_weights(
            directory,
            namespace,
            &STANDALONE_PATCH_KEYS,
            admission.clone(),
        )?;
        let stem = bind_patch_projection(&source, namespace, cfg.dtype()?, cfg.width(), shape)?;
        (source, stem, shape)
    } else {
        let cfg = Parent::parse(&bytes)?;
        let source = open_component_weights(directory, NAMESPACE, &KEYS, admission.clone())?;
        let (stem, shape) = bind_stem(&cfg, &source)?;
        (source, stem, shape)
    };
    let graph = stem
        .build(options.graph_limits)
        .context("build the Ovis2.5 patch projection")?;
    let (graph, weights) = bind_graph("ovis25_patch_stem", graph, &source, admission)?;
    Ok(ImportedOvis25PatchStem {
        graph,
        weights,
        dtype: stem.dtype(),
        patch_shape,
    })
}

fn bind_stem(
    cfg: &Parent,
    source: &nxrt_loader::AdmittedSafeTensors,
) -> Result<(VideoPatchProjection, [usize; 3])> {
    let v = &cfg.vit_config;
    let patch = v.patch_size.get();
    let shape = [v.num_channels.get(), patch, patch];
    Ok((
        bind_patch_projection(source, NAMESPACE, cfg.dtype()?, v.hidden_size.get(), shape)?,
        shape,
    ))
}

fn bind_patch_projection(
    source: &AdmittedSafeTensors,
    namespace: &str,
    dtype: Option<DataType>,
    width: usize,
    [channels, height, patch_width]: [usize; 3],
) -> Result<VideoPatchProjection> {
    let mut roles = Roles::in_namespace(source, namespace, "weight", dtype)?;
    let weight = roles.take_parameter("weight", &[width, channels, height, patch_width])?;
    let bias = roles.take_parameter("bias", &[width])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Ovis2.5 patch projection tensor {:?}; restore the original weight and bias",
        roles.source.keys().next()
    );
    Ok(VideoPatchProjection::spatial(weight, Some(bias))?)
}

fn bind_graph(
    name: &str,
    graph: Graph,
    source: &nxrt_loader::AdmittedSafeTensors,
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

impl Parent {
    fn read(directory: &Path) -> Result<Self> {
        let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
        Self::parse(&bytes)
    }

    fn parse(bytes: &[u8]) -> Result<Self> {
        let cfg: Parent = serde_json::from_slice(bytes).context(
            "read original Ovis2.5 vit_config for the visual tokenizer patch projection",
        )?;
        ensure!(
            cfg.model_type == "ovis2_5",
            "Ovis2.5 patch projection needs the original ovis2_5 parent config"
        );
        ensure!(
            cfg.auto_map
                .as_ref()
                .is_none_or(|map| map.config == "configuration_ovis2_5.Ovis2_5_Config"
                    && map.model == "modeling_ovis2_5.Ovis2_5"),
            "Ovis2.5 auto_map differs from the published metadata; use the original checkpoint or a data-only config"
        );
        let v = &cfg.vit_config;
        ensure!(
            cfg.architectures
                .as_deref()
                .is_none_or(|a| a == ["Ovis2_5"])
                && v.model_type == "siglip2_navit"
                && v.num_patches <= 0
                && v.temporal_patch_size.is_none_or(|n| n == NonZeroUsize::MIN),
            "Ovis2.5 patch projection needs the original SigLIP2 NaViT Conv2d profile (num_patches <= 0 and one frame per patch)"
        );
        Ok(cfg)
    }
    fn dtype(&self) -> Result<Option<DataType>> {
        // The released nested backbone config says Float32, but the parent stores BF16 tensors.
        declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())
    }
}
