use super::PARENT_TYPE;
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::masked_projection::MaskedProjection, nn::Linear};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    audio_config: Audio,
}

#[derive(Deserialize)]
struct Audio {
    model_type: String,
    hidden_size: NonZeroUsize,
    output_proj_dims: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedEmbeddingGemma2AudioReadout {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}

/// Import the learned audio output projection and pack only valid rows.
/// Feed final transformer `audio_hidden_states` and the original reduced
/// Bool `audio_attention_mask`. Packed `media_features` feed the audio connector.
pub fn import_embedding_gemma2_audio_readout_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEmbeddingGemma2AudioReadout> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 audio readout does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == PARENT_TYPE,
        "EmbeddingGemma 2 audio readout requires the original parent config"
    );
    let parent: Parent = serde_json::from_slice(&bytes)
        .context("read the original EmbeddingGemma 2 audio readout config")?;
    let audio = parent.audio_config;
    ensure!(
        parent
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["EmbeddingGemma2Model"])
            && audio.model_type == "gemma4_audio",
        "EmbeddingGemma 2 audio readout requires the original Gemma 4 audio tower"
    );
    let input = audio.hidden_size.get();
    let output = audio.output_proj_dims.get();
    ensure!(
        [input, output]
            .into_iter()
            .all(|n| i64::try_from(n).is_ok()),
        "EmbeddingGemma 2 audio readout widths must fit Int64; restore the original geometry"
    );
    let declared = declared_dtype(audio.dtype.as_deref(), audio.torch_dtype.as_deref())?.or(
        declared_dtype(parent.dtype.as_deref(), parent.torch_dtype.as_deref())?,
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut found = ["audio_tower.output_proj.", "model.audio_tower.output_proj."]
        .into_iter()
        .filter(|prefix| {
            source
                .tensors()
                .any(|(key, _)| key == format!("{prefix}weight"))
        });
    let (Some(prefix), None) = (found.next(), found.next()) else {
        bail!("EmbeddingGemma 2 needs one original audio output projection namespace");
    };
    let mut roles = Roles::in_namespace(&source, prefix, "weight", declared)?;
    let dtype = roles.dtype;
    let projection = Linear::new(
        roles.take_parameter("weight", &[output, input])?,
        Some(roles.take_parameter("bias", &[output])?),
        dtype,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected EmbeddingGemma 2 audio readout tensor under {prefix}: {:?}",
        roles.source.keys().next()
    );
    let graph = MaskedProjection { projection, dtype }
        .build(options.graph_limits)
        .context("build the EmbeddingGemma 2 audio readout with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_audio_readout",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2AudioReadout {
        graph: artifact.into_parts().0,
        weights,
        dtype,
    })
}
