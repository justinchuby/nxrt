use crate::{
    CONFIG, INDEX, ImportOptions, ImportedCheckpoint, ShardIndex, config, definition_in_namespace,
    open_checkpoint_weights, placeholder_decoder::bind_placeholder_decoder,
    read_checkpoint_metadata, registry, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, SafeTensorsLayout, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use serde::Deserialize;
use serde_json::Value;
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    text_config: Value,
    image_token_id: i64,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedQianfanOcrText {
    pub embeddings: Graph,
    pub embedding_weights: Arc<WeightStore>,
    pub decoder: ImportedCheckpoint,
    pub image_token_id: i64,
}

/// Import the original Qianfan OCR Qwen3 decoder and image-placeholder assembly.
/// Pass the projected vision output as `projected_features` in `feature_dtype`,
/// one row per image placeholder; use zero feature rows for ordinary decode.
pub fn import_qianfan_ocr_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    feature_dtype: DataType,
) -> Result<ImportedQianfanOcrText> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "qianfan_ocr",
        "Qianfan OCR text import needs the original qianfan_ocr parent config"
    );
    let mut parent: Parent = serde_json::from_slice(&bytes)
        .context("read Qianfan OCR parent text config and image token")?;
    ensure!(
        parent
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["QianfanOCRModel"] || a == ["QianfanOCRForConditionalGeneration"])
            && parent.tie_word_embeddings != Some(true),
        "Qianfan OCR text import requires the original untied parent and language head"
    );
    let fields = parent
        .text_config
        .as_object_mut()
        .context("Qianfan OCR text_config must be a Qwen3 object")?;
    ensure!(
        fields.get("model_type").and_then(Value::as_str) == Some("qwen3"),
        "Qianfan OCR text import requires the original nested Qwen3 config"
    );
    // The release includes training switches that don't affect ordinary dense inference.
    for key in ["debug", "micro_forward", "skip_checkpoint", "use_deepep"] {
        ensure!(
            fields.remove(key).is_none_or(|v| v == Value::Bool(false)),
            "Qianfan OCR text_config.{key} is unsupported unless false; restore the original released config"
        );
    }
    ensure!(
        fields
            .remove("ep_size")
            .is_none_or(|v| v.as_u64() == Some(1)),
        "Qianfan OCR text_config.ep_size must be absent or 1; restore the original dense Qwen3 config"
    );
    let text: config::Config = serde_json::from_value(parent.text_config)
        .context("resolve the original Qianfan OCR Qwen3 geometry")?;
    ensure!(
        usize::try_from(parent.image_token_id).is_ok_and(|id| id < text.vocab_size),
        "Qianfan OCR image_token_id {} is outside vocabulary {}; restore the original tokenizer config",
        parent.image_token_id,
        text.vocab_size
    );
    let profile =
        registry::built_in("qwen3").context("built-in Qwen3 decoder profile is not registered")?;
    let geometry = text.geometry(profile)?;
    ensure!(
        !geometry.tied_head,
        "Qianfan OCR requires an independent language_model.lm_head.weight"
    );
    let dtype = text.declared_dtype()?.or(config::declared_dtype(
        parent.dtype.as_deref(),
        parent.torch_dtype.as_deref(),
    )?);
    let source = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Qianfan OCR language shard index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Qianfan OCR language SafeTensors index")?;
        // Released shard labels can be stale. Keep exact, unique indexed keys
        // while using their actual original shard owners for all weight ranges.
        AdmittedSafeTensors::open(
            directory,
            SafeTensorsLayout::IndexedByHeader(&index.weight_map),
            1024,
            admission.clone(),
        )
        .context(
            "open Qianfan OCR language shards; restore the original index and complete shards",
        )?
    } else {
        open_checkpoint_weights(directory, admission.clone())?
    };
    let definition =
        definition_in_namespace(text, geometry, dtype, &source, "language_model.", "model.")?;
    let (embeddings, embedding_weights, decoder) = bind_placeholder_decoder(
        definition,
        &source,
        admission,
        options,
        parent.image_token_id,
        feature_dtype,
    )
    .context("build Qianfan OCR image-placeholder assembly and main causal decoder")?;
    Ok(ImportedQianfanOcrText {
        embeddings,
        embedding_weights,
        decoder,
        image_token_id: parent.image_token_id,
    })
}
