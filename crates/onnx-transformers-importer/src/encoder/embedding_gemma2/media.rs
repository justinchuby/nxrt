use super::{PARENT_TYPE, TEXT_TYPE};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::rms_projection::RmsProjection, nn::Linear};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Clone, Copy, Debug)]
pub enum EmbeddingGemma2Media {
    /// Shared by image and video frames.
    Vision,
    Audio,
}

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    text_config: Text,
    vision_config: Option<Tower>,
    audio_config: Option<Tower>,
}

#[derive(Deserialize)]
struct Text {
    model_type: String,
    hidden_size: NonZeroUsize,
}

#[derive(Deserialize)]
struct Tower {
    model_type: String,
    hidden_size: NonZeroUsize,
    output_proj_dims: Option<NonZeroUsize>,
    rms_norm_eps: Option<f32>,
}

pub struct ImportedEmbeddingGemma2MediaProjector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub input_width: usize,
    pub output_width: usize,
}

/// Import one EmbeddingGemma 2 media connector. Send already selected
/// tower rows as `media_features` in the original connector dtype.
pub fn import_embedding_gemma2_media_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    media: EmbeddingGemma2Media,
) -> Result<ImportedEmbeddingGemma2MediaProjector> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 media projection does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == PARENT_TYPE,
        "EmbeddingGemma 2 media projection requires the original parent config"
    );
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read original EmbeddingGemma 2 media dimensions")?;
    ensure!(
        cfg.architectures
            .as_deref()
            .is_none_or(|a| a == ["EmbeddingGemma2Model"])
            && cfg.text_config.model_type == TEXT_TYPE,
        "EmbeddingGemma 2 media projection needs the original parent and text tower identities"
    );
    let (tower, namespace, family) = match media {
        EmbeddingGemma2Media::Vision => (cfg.vision_config, "embed_vision.", "gemma4_vision"),
        EmbeddingGemma2Media::Audio => (cfg.audio_config, "embed_audio.", "gemma4_audio"),
    };
    let tower = tower
        .with_context(|| format!("EmbeddingGemma 2 original config has no {media:?} tower"))?;
    ensure!(
        tower.model_type == family,
        "EmbeddingGemma 2 {media:?} connector requires {family}, got {:?}",
        tower.model_type
    );
    let input_width = tower.output_proj_dims.unwrap_or(tower.hidden_size).get();
    let output_width = cfg.text_config.hidden_size.get();
    ensure!(
        [input_width, output_width]
            .into_iter()
            .all(|n| i64::try_from(n).is_ok()),
        "EmbeddingGemma 2 connector widths must fit Int64; restore the original geometry"
    );
    let declared = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles =
        Roles::in_namespace(&source, namespace, "embedding_projection.weight", declared)?;
    let dtype = roles.dtype;
    let projection = Linear::new(
        roles.take_parameter("embedding_projection.weight", &[output_width, input_width])?,
        None,
        dtype,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected EmbeddingGemma 2 connector tensor in {namespace}: {:?}",
        roles.source.keys().next()
    );
    let graph = RmsProjection {
        projection,
        epsilon: tower.rms_norm_eps.unwrap_or(1e-6),
        dtype,
    }
    .build(options.graph_limits)
    .context("build the EmbeddingGemma 2 media connector with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_media_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2MediaProjector {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        input_width,
        output_width,
    })
}
