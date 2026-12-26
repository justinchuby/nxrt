use crate::{
    CONFIG, EMBEDDING, INDEX, ImportOptions, ImportedCheckpoint, ShardIndex, config,
    definition_in_namespace, open_checkpoint_weights,
    placeholder_decoder::bind_placeholder_decoder, read_checkpoint_metadata, registry, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use serde::Deserialize;
use serde_json::Value;
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    text_config: Value,
    audio_token_id: i64,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

fn namespace(mut has: impl FnMut(&str) -> bool) -> Result<&'static str> {
    let mut found = ["language_model.", "model.language_model."]
        .into_iter()
        .filter(|p| has(&format!("{p}{EMBEDDING}")));
    match (found.next(), found.next()) {
        (Some(prefix), None) => Ok(prefix),
        _ => bail!(
            "Voxtral text requires exactly one original Llama namespace; restore its token embedding"
        ),
    }
}

pub struct ImportedVoxtralText {
    pub embeddings: Graph,
    pub embedding_weights: Arc<WeightStore>,
    pub decoder: ImportedCheckpoint,
    pub audio_token_id: i64,
}

/// Import offline Voxtral's Llama decoder and audio-placeholder assembly.
/// Pass the audio graph's packed `audio_embeds` as `projected_features`,
/// one row per placeholder; use zero feature rows for ordinary text tokens.
pub fn import_voxtral_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    feature_dtype: DataType,
) -> Result<ImportedVoxtralText> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "voxtral",
        "Voxtral text import requires the original offline voxtral parent configuration"
    );
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read Voxtral's nested Llama config and audio token")?;
    ensure!(
        cfg.architectures
            .as_deref()
            .is_none_or(|a| a == ["VoxtralForConditionalGeneration"] || a == ["VoxtralModel"])
            && cfg.text_config.get("model_type").and_then(Value::as_str) == Some("llama")
            && cfg.tie_word_embeddings != Some(true),
        "Voxtral text import requires original offline Voxtral, nested Llama and an untied original language head"
    );
    let text: config::Config = serde_json::from_value(cfg.text_config)
        .context("resolve the original offline Voxtral Llama geometry")?;
    ensure!(
        usize::try_from(cfg.audio_token_id).is_ok_and(|id| id < text.vocab_size),
        "Voxtral audio_token_id {} is outside vocabulary {}; restore the original tokenizer config",
        cfg.audio_token_id,
        text.vocab_size
    );
    let profile =
        registry::built_in("llama").context("built-in Llama decoder profile is not registered")?;
    let geometry = text.geometry(profile)?;
    ensure!(
        !geometry.tied_head,
        "Voxtral text import requires an independent original language_model.lm_head.weight"
    );
    let dtype = text.declared_dtype()?.or(config::declared_dtype(
        cfg.dtype.as_deref(),
        cfg.torch_dtype.as_deref(),
    )?);
    let (source, prefix) = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Voxtral text checkpoint index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Voxtral SafeTensors index")?;
        let prefix = namespace(|k| index.weight_map.contains_key(k))?;
        let names: Vec<_> = index
            .weight_map
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        let source = index
            .open_selected(
                directory,
                names.iter().map(String::as_str),
                admission.clone(),
            )
            .context("open original Voxtral language shards; restore the listed weight files")?;
        (source, prefix)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let prefix = namespace(|key| source.tensors().any(|(name, _)| name == key))?;
        (source, prefix)
    };
    let definition = definition_in_namespace(text, geometry, dtype, &source, prefix, "model.")?;
    let (embeddings, embedding_weights, decoder) = bind_placeholder_decoder(
        definition,
        &source,
        admission,
        options,
        cfg.audio_token_id,
        feature_dtype,
    )
    .context("build Voxtral's audio-placeholder graph and cached Llama decoder")?;
    Ok(ImportedVoxtralText {
        embeddings,
        embedding_weights,
        decoder,
        audio_token_id: cfg.audio_token_id,
    })
}
