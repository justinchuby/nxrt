use super::*;
use nxrt_mobius::{
    builder::Parameter,
    models::embedding::{VocabularyInput, build_visual_token_prompt, build_vocabulary_projection},
};

pub(super) const VISUAL_TABLE: &str = "vte.weight";
const TEXT_TABLE: &str = "llm.model.embed_tokens.weight";

/// Select the input port for the released visual embedding table.
#[derive(Clone, Copy)]
pub enum Ovis25VisualEmbeddingInput {
    /// Checkpoint-dtype `token_probabilities`, including the reserved lanes.
    SoftTokens,
    /// Int64 `token_ids` already translated into visual vocabulary indices.
    TokenIds,
}

/// Import the original visual embedding table as a language-width projection.
/// Indicator marker IDs are translated by the caller, not by this graph.
pub fn import_ovis25_visual_embedding_checkpoint(
    directory: &Path,
    input: Ovis25VisualEmbeddingInput,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 visual embeddings do not use a text context_limit; omit it"
    );
    let cfg = Parent::read(directory)?;
    let source = open_component_weights(directory, "vte.", &[VISUAL_TABLE], admission.clone())?;
    let table = bind_visual_table(&cfg, &source)?;
    let input = match input {
        Ovis25VisualEmbeddingInput::SoftTokens => VocabularyInput::Probabilities,
        Ovis25VisualEmbeddingInput::TokenIds => VocabularyInput::TokenIds,
    };
    let graph = build_vocabulary_projection(&table, input, options.graph_limits)
        .context("build the Ovis2.5 visual embedding graph")?;
    bind_graph("ovis25_visual_embedding", graph, &source, admission)
}

fn bind_visual_table(cfg: &Parent, source: &nxrt_loader::AdmittedSafeTensors) -> Result<Parameter> {
    let vocab = cfg
        .visual_vocab_size
        .context("missing Ovis2.5 visual_vocab_size; restore the original visual vocabulary")?
        .get();
    let width = cfg
        .hidden_size
        .context(
            "missing Ovis2.5 parent hidden_size; restore the original language embedding width",
        )?
        .get();
    ensure!(
        vocab > super::tokenizer::RESERVED_INDICATORS.get(),
        "Ovis2.5 visual_vocab_size must exceed its four reserved indicator lanes"
    );
    bind_visual_rows(source, cfg.dtype()?, vocab, width)
}

pub(super) fn bind_visual_rows(
    source: &AdmittedSafeTensors,
    declared: Option<DataType>,
    vocab: usize,
    width: usize,
) -> Result<Parameter> {
    let mut roles = Roles::in_namespace(source, "vte.", "weight", declared)?;
    let table = roles.take_parameter("weight", &[vocab, width])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Ovis2.5 vte tensor {:?}; restore the original vte.weight table",
        roles.source.keys().next()
    );
    Ok(table)
}

/// Import prompt assembly from `input_ids` and checkpoint-dtype `visual_tokens`.
/// Supply one probability row per atom marker in batch-major prompt order.
/// Indicator embeddings are looked up internally; use the text checkpoint's
/// ordinary assembly graph for continuation without visual tokens.
pub fn import_ovis25_visual_prompt_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 visual prompt assembly does not use a text context_limit; omit it"
    );
    let mut cfg = Parent::read(directory)?;
    let config = super::text::read_qwen_config(&mut cfg)?;
    let source = open_component_weights(
        directory,
        "vte.",
        &[VISUAL_TABLE, TEXT_TABLE],
        admission.clone(),
    )?;
    let visual = bind_visual_table(&cfg, &source)?;
    let mut roles =
        Roles::in_namespace(&source, "llm.model.", "embed_tokens.weight", cfg.dtype()?)?;
    let text = roles.take_parameter(
        "embed_tokens.weight",
        &[config.vocab_size, config.hidden_size],
    )?;
    let vocab = i64::try_from(visual.binding().logical_shape[0])
        .context("Ovis2.5 visual vocabulary must fit Int64; restore the original geometry")?;
    let [atom, indicators @ ..] = super::text::VISUAL_MARKERS;
    let start = vocab - indicators.len() as i64;
    let indicators = indicators.into_iter().zip(start..vocab).collect::<Vec<_>>();
    let graph = build_visual_token_prompt(text, &visual, atom, &indicators, options.graph_limits)
        .context("build the Ovis2.5 visual-token prompt assembly")?;
    bind_graph("ovis25_visual_prompt", graph, &source, admission)
}
