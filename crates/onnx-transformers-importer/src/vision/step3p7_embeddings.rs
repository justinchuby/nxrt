use super::step3p7_projector::validate_auto_map;
use crate::{
    CONFIG, EMBEDDING, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::embedding::build_placeholder_embeddings;
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    image_token_id: i64,
    text_config: Text,
    auto_map: Option<BTreeMap<String, String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    model_type: String,
    hidden_size: NonZeroUsize,
    vocab_size: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedStep3p7Embeddings {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_token_id: i64,
}

/// Import Step 3.7 Flash's original text embedding and image-placeholder assembly.
/// Pass projected rows in token order, with each image's local crops before its
/// global rows. With no placeholders, pass a zero-row `projected_features` tensor.
/// `inputs_embeds` is Float32; this component does not run the language decoder.
pub fn import_step3p7_embeddings_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    feature_dtype: DataType,
) -> Result<ImportedStep3p7Embeddings> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 embedding assembly does not use context_limit; set it on the decoder instead"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read the original Step3.7 parent image token and text geometry")?;
    ensure!(
        cfg.model_type == "step3p7"
            && cfg.text_config.model_type == "step3p5"
            && cfg.architectures.as_deref().is_none_or(|a| {
                a == ["Step3p7ForConditionalGeneration"] || a == ["Step3p7Model"]
            }),
        "Step3.7 embedding assembly requires the original multimodal Step3.7 config with nested Step3p5 text"
    );
    validate_auto_map(cfg.auto_map.as_ref())?;
    let text = cfg.text_config;
    let (vocab, hidden) = (text.vocab_size.get(), text.hidden_size.get());
    ensure!(
        i64::try_from(vocab).is_ok()
            && i64::try_from(hidden).is_ok()
            && usize::try_from(cfg.image_token_id).is_ok_and(|id| id < vocab),
        "Step3.7 requires Int64 embedding dimensions and image_token_id {} inside vocabulary {vocab}; restore the original text and tokenizer geometry",
        cfg.image_token_id
    );
    let dtype = declared_dtype(text.dtype.as_deref(), text.torch_dtype.as_deref())?.or(
        declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?,
    );
    let source = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Step3.7 SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Step3.7 SafeTensors index")?;
        index
            .open_selected(directory, [EMBEDDING], admission.clone())
            .context(
                "open Step3.7 token embeddings; restore the original shard named in the index",
            )?
    } else {
        open_checkpoint_weights(directory, admission.clone())?
    };
    let mut roles = Roles::new(&source, EMBEDDING, dtype)?;
    let table = roles.take_parameter(EMBEDDING, &[vocab, hidden])?;
    let graph = build_placeholder_embeddings(
        table,
        cfg.image_token_id,
        feature_dtype,
        options.graph_limits,
    )
    .context("build Step3.7 image-placeholder assembly with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component("step3p7_embeddings", graph, &source, admission)?;
    Ok(ImportedStep3p7Embeddings {
        graph: artifact.into_parts().0,
        weights,
        image_token_id: cfg.image_token_id,
    })
}
