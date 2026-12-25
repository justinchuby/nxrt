use super::{AUDIO, Envelope, PARENT_TYPE, open_component};
use crate::{
    CONFIG, ImportOptions, ImportedCheckpoint,
    config::{self, declared_dtype},
    definition_in_namespace,
    placeholder_decoder::bind_placeholder_decoder,
    read_checkpoint_metadata, registry,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use serde::Deserialize;
use serde_json::Value;
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    #[serde(flatten)]
    envelope: Envelope,
    text_config: Value,
    audio_token_id: Option<i64>,
    tie_word_embeddings: Option<bool>,
}

pub struct ImportedMossText {
    pub embeddings: Graph,
    pub embedding_weights: Arc<WeightStore>,
    pub decoder: ImportedCheckpoint,
    pub audio_token_id: i64,
}

/// Import the nested tied Qwen3 decoder and audio-placeholder assembly graph.
/// Pass the projector dtype at import and one packed feature row per placeholder.
/// Ordinary text decode passes an empty feature tensor.
pub fn import_moss_transcribe_diarize_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    feature_dtype: DataType,
) -> Result<ImportedMossText> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let mut cfg: Config = serde_json::from_slice(&bytes)
        .context("read the original MOSS parent text_config and audio_token_id")?;
    let outer = &cfg.envelope.audio;
    ensure!(
        outer.model_type == PARENT_TYPE,
        "MOSS text import requires the original parent config"
    );
    let dtype = declared_dtype(outer.dtype.as_deref(), outer.torch_dtype.as_deref())?;
    let (audio, _, _) = cfg.envelope.audio_config()?;
    ensure!(
        audio.model_type == AUDIO,
        "MOSS text import requires the original nested audio_config"
    );
    let fields = cfg
        .text_config
        .as_object_mut()
        .context("MOSS text_config must be a Qwen3 config object")?;
    ensure!(
        fields.get("model_type").and_then(Value::as_str) == Some("qwen3"),
        "MOSS requires the original nested Qwen3 config"
    );
    ensure!(
        cfg.tie_word_embeddings != Some(false)
            && fields
                .get("tie_word_embeddings")
                .is_none_or(|v| v.as_bool() == Some(true)),
        "MOSS text import requires the original tied embedding and output head"
    );
    fields.insert("tie_word_embeddings".into(), Value::Bool(true));
    let config: config::Config = serde_json::from_value(cfg.text_config)
        .context("resolve the original MOSS Qwen3 text geometry")?;
    let audio_token_id = cfg.audio_token_id.unwrap_or(151671);
    ensure!(
        usize::try_from(audio_token_id).is_ok_and(|id| id < config.vocab_size),
        "MOSS audio_token_id {audio_token_id} is outside vocabulary {}; restore the original tokenizer config",
        config.vocab_size
    );
    let profile =
        registry::built_in("qwen3").context("built-in Qwen3 decoder profile is not registered")?;
    let geometry = config.geometry(profile)?;
    let dtype = config.declared_dtype()?.or(dtype);
    let (source, prefix) = open_component(
        directory,
        admission.clone(),
        &[
            ("model.language_model.", "embed_tokens.weight"),
            ("language_model.", "embed_tokens.weight"),
        ],
    )?;
    let definition = definition_in_namespace(config, geometry, dtype, &source, prefix, "")?;
    let (embeddings, embedding_weights, decoder) = bind_placeholder_decoder(
        definition,
        &source,
        admission,
        options,
        audio_token_id,
        feature_dtype,
    )?;
    Ok(ImportedMossText {
        embeddings,
        embedding_weights,
        decoder,
        audio_token_id,
    })
}
