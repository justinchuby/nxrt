//! Tied Qwen3 and audio-placeholder assembly for the original parent.
use crate::{
    CONFIG, INDEX, ImportOptions, ImportedCheckpoint, ShardIndex,
    config::{self, declared_dtype},
    definition_in_namespace, open_checkpoint_weights,
    placeholder_decoder::bind_placeholder_decoder,
    read_checkpoint_metadata, registry, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use serde::Deserialize;
use std::{path::Path, sync::Arc};

const NAMESPACE: &str = "model.language_model.";

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    text_config: serde_json::Value,
    audio_token_id: i64,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedFunAsrNanoText {
    pub embeddings: Graph,
    pub embedding_weights: Arc<WeightStore>,
    pub decoder: ImportedCheckpoint,
    pub audio_token_id: i64,
}

/// Import the tied Qwen3 trunk and separate audio-placeholder assembly.
/// Pass the adaptor dtype and one packed feature row per audio placeholder;
/// ordinary continuation tokens use zero feature rows.
pub fn import_fun_asr_nano_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    feature_dtype: DataType,
) -> Result<ImportedFunAsrNanoText> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "fun_asr_nano",
        "Fun-ASR-Nano text import requires the original fun_asr_nano parent config"
    );
    let parent: Parent = serde_json::from_slice(&bytes)
        .context("read original Fun-ASR-Nano parent text config and audio token")?;
    ensure!(
        parent.architectures.as_deref().is_none_or(|a| {
            a == ["FunAsrNanoForConditionalGeneration"] || a == ["FunAsrNanoModel"]
        }) && parent.tie_word_embeddings != Some(false)
            && parent
                .text_config
                .get("model_type")
                .and_then(serde_json::Value::as_str)
                == Some("qwen3"),
        "Fun-ASR-Nano text import requires the original tied parent and nested Qwen3 config"
    );
    let text: config::Config = serde_json::from_value(parent.text_config)
        .context("resolve original Fun-ASR-Nano Qwen3 geometry")?;
    let token = parent.audio_token_id;
    ensure!(
        usize::try_from(token).is_ok_and(|id| id < text.vocab_size),
        "Fun-ASR-Nano audio_token_id {token} is outside vocabulary {}; restore the original tokenizer config",
        text.vocab_size
    );
    let profile =
        registry::built_in("qwen3").context("built-in Qwen3 decoder profile is not registered")?;
    let geometry = text.geometry(profile)?;
    ensure!(
        geometry.tied_head,
        "Fun-ASR-Nano text_config must declare tied word embeddings; restore the original Qwen3 config"
    );
    let dtype = text.declared_dtype()?.or(declared_dtype(
        parent.dtype.as_deref(),
        parent.torch_dtype.as_deref(),
    )?);
    let source = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Fun-ASR-Nano shard index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read original Fun-ASR-Nano SafeTensors index")?;
        let keys = index
            .weight_map
            .keys()
            .filter(|key| key.starts_with(NAMESPACE))
            .cloned()
            .collect::<Vec<_>>();
        ensure!(
            !keys.is_empty(),
            "Fun-ASR-Nano index has no {NAMESPACE} weights; restore the original nested Qwen3 tensors"
        );
        ensure!(
            !index.weight_map.contains_key("lm_head.weight"),
            "Fun-ASR-Nano text requires the original tied table, not a separate parent lm_head.weight"
        );
        index.open_selected(
            directory,
            keys.iter().map(String::as_str),
            admission.clone(),
        )?
    } else {
        open_checkpoint_weights(directory, admission.clone())?
    };
    ensure!(
        !source.tensors().any(|(key, _)| key == "lm_head.weight"),
        "Fun-ASR-Nano text requires the original tied table, not a separate parent lm_head.weight"
    );
    let definition = definition_in_namespace(text, geometry, dtype, &source, NAMESPACE, "")?;
    let (embeddings, embedding_weights, decoder) = bind_placeholder_decoder(
        definition,
        &source,
        admission,
        options,
        token,
        feature_dtype,
    )
    .context("build Fun-ASR-Nano audio-placeholder assembly and tied Qwen3 decoder")?;
    Ok(ImportedFunAsrNanoText {
        embeddings,
        embedding_weights,
        decoder,
        audio_token_id: token,
    })
}
