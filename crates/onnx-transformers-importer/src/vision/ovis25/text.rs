use super::*;
use crate::{
    INDEX, ImportedCheckpoint, ShardIndex, config, definition_in_namespace,
    open_checkpoint_weights, placeholder_decoder::bind_placeholder_decoder_with, registry,
};
use nxrt_mobius::models::embedding::build_negative_marker_embeddings;

const NAMESPACE: &str = "llm.";
pub(super) const VISUAL_MARKERS: [i64; 5] = [-300, -301, -302, -303, -304];

pub struct ImportedOvis25Text {
    pub embeddings: Graph,
    pub embedding_weights: Arc<WeightStore>,
    pub decoder: ImportedCheckpoint,
    /// The atom marker followed by the four reserved indicator markers.
    pub visual_markers: [i64; 5],
}

pub struct ImportedOvis25TransformersText {
    pub embeddings: Graph,
    pub embedding_weights: Arc<WeightStore>,
    pub decoder: ImportedCheckpoint,
}

/// Import published Ovis2.5 positive-marker prompt assembly and the tied
/// Qwen3 decoder. Reuse the decoder's typed KV state across continuation.
pub fn import_ovis25_transformers_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25TransformersText> {
    #[derive(Deserialize)]
    struct TextConfig {
        text_config: config::Config,
    }
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let prompt = embedding::PublishedPromptGeometry::read(&bytes)?;
    let TextConfig { text_config: text } = serde_json::from_slice(&bytes)
        .context("read the original Transformers Ovis2.5 Qwen3 text_config")?;
    let source = open_text_weights(directory, Some(embedding::VISUAL_TABLE), admission.clone())?;
    let definition = bind_qwen_definition(text, prompt.text_dtype, &source)?;
    let (embeddings, embedding_weights, decoder) =
        bind_placeholder_decoder_with(definition, &source, admission, options, |table| {
            Ok(ComponentArtifact::from_graph(
                prompt.build(table, &source, options)?,
            ))
        })
        .context("build the published Ovis2.5 prompt and typed Qwen3 decoder")?;
    Ok(ImportedOvis25TransformersText {
        embeddings,
        embedding_weights,
        decoder,
    })
}

/// Import Ovis2.5's original tied Qwen3 and visual-marker embedding assembly.
/// Provide a feature row for each atom or indicator marker in batch-major
/// prompt order. Continuation steps take no feature rows.
pub fn import_ovis25_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25Text> {
    let mut cfg = Parent::read(directory)?;
    let text = read_qwen_config(&mut cfg)?;
    let source = open_text_weights(directory, None, admission.clone())?;
    let definition = bind_qwen_definition(text, cfg.dtype()?, &source)?;
    let (embeddings, embedding_weights, decoder) =
        bind_placeholder_decoder_with(definition, &source, admission, options, |table| {
            let feature_dtype = table.binding().storage_dtype;
            Ok(build_negative_marker_embeddings(
                table,
                &VISUAL_MARKERS,
                feature_dtype,
                options.graph_limits,
            )?)
        })
        .context("build the Ovis2.5 visual-marker assembly and tied Qwen3 decoder")?;
    Ok(ImportedOvis25Text {
        embeddings,
        embedding_weights,
        decoder,
        visual_markers: VISUAL_MARKERS,
    })
}

fn bind_qwen_definition(
    text: config::Config,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<crate::DecoderDefinition> {
    let profile =
        registry::built_in("qwen3").context("built-in Qwen3 decoder profile is not registered")?;
    let geometry = text.geometry(profile)?;
    ensure!(
        geometry.tied_head,
        "Ovis2.5 text requires the original tied Qwen3 embedding table"
    );
    definition_in_namespace(text, geometry, dtype, source, NAMESPACE, "model.")
}

fn open_text_weights(
    directory: &Path,
    additional: Option<&str>,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<AdmittedSafeTensors> {
    if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Ovis2.5 shard index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read Ovis2.5 SafeTensors index")?;
        let mut keys = index
            .weight_map
            .keys()
            .filter(|k| k.starts_with(NAMESPACE))
            .cloned()
            .collect::<Vec<_>>();
        ensure!(
            !keys.is_empty(),
            "Ovis2.5 index contains no llm. tensors; restore the original nested Qwen3 weights"
        );
        keys.extend(additional.map(str::to_owned));
        index
            .open_selected(directory, keys.iter().map(String::as_str), admission)
            .context("open original Ovis2.5 text and prompt shards")
    } else {
        open_checkpoint_weights(directory, admission)
    }
}

pub(super) fn read_qwen_config(cfg: &mut Parent) -> Result<config::Config> {
    let mut llm_config = cfg
        .llm_config
        .take()
        .context("missing Ovis2.5 llm_config; restore the original nested Qwen3 architecture")?;
    ensure!(
        llm_config
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            == Some("qwen3"),
        "Ovis2.5 text needs the original nested Qwen3 llm_config"
    );
    let fields = llm_config
        .as_object_mut()
        .context("Ovis2.5 llm_config must be a Qwen3 configuration object")?;
    ensure!(
        fields
            .remove("_attn_implementation_autoset")
            .is_none_or(|value| value.is_boolean()),
        "Ovis2.5 llm_config._attn_implementation_autoset must be Boolean; restore the original checkpoint metadata"
    );
    let text: config::Config = serde_json::from_value(llm_config)
        .context("read original Ovis2.5 llm_config Qwen3 geometry")?;
    ensure!(
        cfg.hidden_size
            .is_some_and(|width| width.get() == text.hidden_size),
        "Ovis2.5 parent hidden_size must match llm_config.hidden_size {}; restore the original language embedding width",
        text.hidden_size
    );
    Ok(text)
}
