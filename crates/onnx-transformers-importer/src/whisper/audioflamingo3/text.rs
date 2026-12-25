use super::Parent;
use crate::{
    CONFIG, ComponentArtifact, EMBEDDING, INDEX, ImportOptions, ImportedCheckpoint, ShardIndex,
    TaskOptions, bind_component, build_dense, config, definition_in_namespace,
    open_checkpoint_weights, read_checkpoint_metadata, registry, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{builder::Parameter, models::embedding::build_placeholder_embeddings};
use serde::Deserialize;
use serde_json::Value;
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    #[serde(flatten)]
    parent: Parent,
    text_config: Value,
    audio_token_id: i64,
}

fn namespace(mut has: impl FnMut(&str) -> bool) -> Result<&'static str> {
    let mut candidates = ["language_model.", "model.language_model."]
        .into_iter()
        .filter(|p| has(&format!("{p}{EMBEDDING}")));
    let (Some(prefix), None) = (candidates.next(), candidates.next()) else {
        bail!(
            "AudioFlamingo3 needs one original Qwen2 language_model namespace; restore its embedding table"
        );
    };
    Ok(prefix)
}

pub struct ImportedAudioFlamingo3Text {
    pub embeddings: Graph,
    pub embedding_weights: Arc<WeightStore>,
    pub decoder: ImportedCheckpoint,
    pub audio_token_id: i64,
}

/// Import the nested Qwen2 decoder and separate audio-placeholder assembly graph.
/// Pass the adapter's output dtype as `feature_dtype`. Assembly takes `input_ids`
/// and packed `projected_features`, exactly one row per placeholder; run it
/// again with an empty feature tensor for ordinary decode tokens.
pub fn import_audioflamingo3_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    feature_dtype: DataType,
) -> Result<ImportedAudioFlamingo3Text> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "audioflamingo3",
        "AudioFlamingo3 text import requires the original parent config"
    );
    let mut cfg: Config = serde_json::from_slice(&bytes)
        .context("read AudioFlamingo3 parent text config and audio_token_id")?;
    cfg.parent.validate()?;
    let fields = cfg
        .text_config
        .as_object_mut()
        .context("AudioFlamingo3 text_config must be a Qwen2 config object")?;
    ensure!(
        fields.get("model_type").and_then(Value::as_str) == Some("qwen2"),
        "AudioFlamingo3 text import requires the original nested Qwen2 config"
    );
    // This tokenizer-side length does not change decoder/RoPE geometry.
    fields.remove("model_max_length");
    let config: config::Config = serde_json::from_value(cfg.text_config)
        .context("resolve the original AudioFlamingo3 Qwen2 geometry")?;
    ensure!(
        usize::try_from(cfg.audio_token_id).is_ok_and(|id| id < config.vocab_size),
        "AudioFlamingo3 audio_token_id {} is outside vocabulary {}; restore the original tokenizer config",
        cfg.audio_token_id,
        config.vocab_size
    );
    let profile =
        registry::built_in("qwen2").context("built-in Qwen2 decoder profile is not registered")?;
    let geometry = config.geometry(profile)?;
    let (source, prefix) = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect AudioFlamingo3 shard index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read AudioFlamingo3 SafeTensors index")?;
        let prefix = namespace(|key| index.weight_map.contains_key(key))?;
        let names: Vec<_> = index
            .weight_map
            .keys()
            .filter(|key| key.starts_with(prefix))
            .cloned()
            .collect();
        let source = index
            .open_selected(
                directory,
                names.iter().map(String::as_str),
                admission.clone(),
            )
            .context("admit the original AudioFlamingo3 language shards")?;
        (source, prefix)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let prefix = namespace(|key| source.tensors().any(|(name, _)| name == key))?;
        (source, prefix)
    };
    let anchor = format!("{prefix}{EMBEDDING}");
    let storage = source
        .tensors()
        .find_map(|(key, meta)| (key == anchor).then_some(meta.dtype))
        .context("missing original AudioFlamingo3 token embedding")?;
    let declared =
        config
            .declared_dtype()?
            .or(cfg.parent.header.dtype()?.filter(|d| *d == storage));
    let definition = definition_in_namespace(config, geometry, declared, &source, prefix)?;
    let embedding = definition
        .model
        .tensors
        .get(&anchor)
        .cloned()
        .context("original AudioFlamingo3 token embedding lost its initializer binding")?;
    let embeddings = build_placeholder_embeddings(
        Parameter::new(embedding),
        cfg.audio_token_id,
        feature_dtype,
        options.graph_limits,
    )?;
    let (embeddings, embedding_weights) = bind_component(
        "audioflamingo3_embeddings",
        embeddings,
        &source,
        admission.clone(),
    )?;
    let mut model = build_dense(
        definition,
        TaskOptions {
            context_limit: options.context_limit,
            ..TaskOptions::default()
        }
        .with_inputs_embeds(),
        options.graph_limits,
    )?;
    let (artifact, weights) = bind_component(
        "audioflamingo3_decoder",
        ComponentArtifact::from_parts(model.graph, model.decoder.state_groups),
        &source,
        admission,
    )?;
    (model.graph, model.decoder.state_groups) = artifact.into_parts();
    Ok(ImportedAudioFlamingo3Text {
        embeddings: embeddings.into_parts().0,
        embedding_weights,
        decoder: ImportedCheckpoint { model, weights },
        audio_token_id: cfg.audio_token_id,
    })
}
