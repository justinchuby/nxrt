use super::*;
use nxrt_mobius::models::embedding::{VocabularyInput, build_vocabulary_projection};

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
    let source = open_component_weights(directory, "vte.", &["vte.weight"], admission.clone())?;
    let mut roles = Roles::in_namespace(&source, "vte.", "weight", cfg.dtype()?)?;
    let table = roles.take_parameter("weight", &[vocab, width])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Ovis2.5 vte tensor {:?}; restore the original vte.weight table",
        roles.source.keys().next()
    );
    let input = match input {
        Ovis25VisualEmbeddingInput::SoftTokens => VocabularyInput::Probabilities,
        Ovis25VisualEmbeddingInput::TokenIds => VocabularyInput::TokenIds,
    };
    let graph = build_vocabulary_projection(&table, input, options.graph_limits)
        .context("build the Ovis2.5 visual embedding graph")?;
    bind_graph("ovis25_visual_embedding", graph, &source, admission)
}
