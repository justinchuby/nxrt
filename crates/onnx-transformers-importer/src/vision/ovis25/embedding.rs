use super::*;
use nxrt_mobius::{
    builder::Parameter,
    models::embedding::{
        VocabularyInput, build_projected_visual_prompt, build_visual_token_prompt,
        build_vocabulary_projection,
    },
};

pub(super) const VISUAL_TABLE: &str = "vte.weight";
const TEXT_TABLE: &str = "llm.model.embed_tokens.weight";

#[derive(Deserialize)]
struct PublishedPrompt {
    text_config: PublishedPromptText,
    image_token_id: Option<i64>,
    video_token_id: Option<i64>,
    image_start_token_id: Option<i64>,
    image_end_token_id: Option<i64>,
    video_start_token_id: Option<i64>,
    video_end_token_id: Option<i64>,
}

#[derive(Deserialize)]
struct PublishedPromptText {
    model_type: String,
    hidden_size: NonZeroUsize,
    vocab_size: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub(super) struct PublishedPromptGeometry {
    pub(super) visual_dtype: Option<DataType>,
    pub(super) text_dtype: Option<DataType>,
    vocab: usize,
    width: usize,
    text_vocab: usize,
    atoms: [i64; 2],
    indicators: [(i64, i64); 4],
    merge: usize,
}

/// Expand unadorned image and video placeholders in one tokenized prompt
/// using the published processor's boundary IDs and merge geometry.
/// Pass each modality's prepared grids in the order its placeholders appear.
/// Does not tokenize text, run a chat template, or open weights.
pub fn prepare_ovis25_transformers_prompt_ids(
    directory: &Path,
    input_ids: &[i64],
    image_grids: &[[i64; 3]],
    video_grids: &[[i64; 3]],
    max_tokens: NonZeroUsize,
) -> Result<Vec<i64>> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let geometry = PublishedPromptGeometry::read(&bytes)?;
    geometry.expand_ids(input_ids, [image_grids, video_grids], max_tokens)
}

/// Import prompt assembly for the published Transformers parent. Supply
/// projected image/video rows in independent batch-major placeholder order,
/// and an empty tensor for an unused modality.
pub fn import_ovis25_transformers_visual_prompt_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 visual prompt assembly does not use a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let geometry = PublishedPromptGeometry::read(&bytes)?;
    let source = open_component_weights(
        directory,
        "vte.",
        &[VISUAL_TABLE, TEXT_TABLE],
        admission.clone(),
    )?;
    let mut roles = Roles::in_namespace(
        &source,
        "llm.model.",
        "embed_tokens.weight",
        geometry.text_dtype,
    )?;
    let table = roles.take_parameter(
        "embed_tokens.weight",
        &[geometry.text_vocab, geometry.width],
    )?;
    let graph = geometry.build(table, &source, options)?;
    bind_graph(
        "ovis25_transformers_visual_prompt",
        graph,
        &source,
        admission,
    )
}

impl PublishedPromptGeometry {
    pub(super) fn read(bytes: &[u8]) -> Result<Self> {
        let (vision, declared) = standalone::read_published_vision(bytes)?;
        let config: PublishedPrompt = serde_json::from_slice(bytes)
            .context("read published Ovis2.5 prompt IDs and text geometry")?;
        let text = config.text_config;
        ensure!(
            text.model_type == "qwen3",
            "published Ovis2.5 visual prompts require Qwen3 text_config"
        );
        let vocab = vision.vocab_size.map_or(65536, NonZeroUsize::get);
        let reserved = vision
            .num_visual_indicator_tokens
            .unwrap_or(tokenizer::RESERVED_INDICATORS)
            .get();
        let start = vocab.checked_sub(reserved).filter(|&start| start > 0 && reserved >= 4 && i64::try_from(vocab).is_ok())
        .context("published Ovis2.5 visual vocabulary must fit Int64 and contain at least four boundary indicators and one soft-token row")?;
        let atoms = [
            config.image_token_id.unwrap_or(151655),
            config.video_token_id.unwrap_or(151656),
        ];
        let indicators = [
            config.image_start_token_id.unwrap_or(151670),
            config.image_end_token_id.unwrap_or(151671),
            config.video_start_token_id.unwrap_or(151672),
            config.video_end_token_id.unwrap_or(151673),
        ];
        let indicators = std::array::from_fn::<_, 4, _>(|i| (indicators[i], (start + i) as i64));
        let marker_ids = atoms.into_iter().chain(indicators.map(|(id, _)| id));
        let mut seen = std::collections::BTreeSet::new();
        ensure!(
            marker_ids.into_iter().all(|id| usize::try_from(id)
                .is_ok_and(|id| id < text.vocab_size.get())
                && seen.insert(id)),
            "Ovis2.5 image/video markers must be distinct IDs within text_config.vocab_size; restore the original model config"
        );
        let text_dtype =
            declared_dtype(text.dtype.as_deref(), text.torch_dtype.as_deref())?.or(declared);
        Ok(Self {
            visual_dtype: declared,
            text_dtype,
            vocab,
            width: text.hidden_size.get(),
            text_vocab: text.vocab_size.get(),
            atoms,
            indicators,
            merge: vision.merge(),
        })
    }

    fn expand_ids(
        &self,
        input_ids: &[i64],
        grids: [&[[i64; 3]]; 2],
        max_tokens: NonZeroUsize,
    ) -> Result<Vec<i64>> {
        ensure!(
            !input_ids.is_empty(),
            "Ovis2.5 prompt is empty; supply tokenized text or a visual placeholder"
        );
        let mut expanded = Vec::new();
        let mut consumed = [0; 2];
        for (position, &id) in input_ids.iter().enumerate() {
            ensure!(
                usize::try_from(id).is_ok_and(|id| id < self.text_vocab),
                "Ovis2.5 prompt ID {id} at position {position} is outside the text vocabulary; use the checkpoint tokenizer"
            );
            ensure!(
                !self.indicators.iter().any(|&(boundary, _)| boundary == id),
                "Ovis2.5 prompt already contains a visual boundary at position {position}; pass unexpanded placeholders"
            );
            let media = self.atoms.iter().position(|&atom| atom == id);
            let mut count = 1;
            if let Some(media) = media {
                let index = consumed[media];
                let grid = grids[media].get(index).with_context(|| {
                    format!("Ovis2.5 placeholder {id} at position {position} has no prepared grid; supply one grid per placeholder")
                })?;
                let [t, h, w] = grid.map(|n| usize::try_from(n).unwrap_or(0));
                ensure!(
                    t > 0
                        && h > 0
                        && w > 0
                        && h.is_multiple_of(self.merge)
                        && w.is_multiple_of(self.merge),
                    "Ovis2.5 grid {grid:?} at placeholder {id} needs positive dimensions and spatial axes divisible by merge size {}",
                    self.merge
                );
                count = t
                    .checked_mul(h / self.merge)
                    .and_then(|n| n.checked_mul(w / self.merge))
                    .and_then(|n| n.checked_add(2))
                    .context("Ovis2.5 expanded grid size overflows; use smaller media grids")?;
                consumed[media] += 1;
            }
            ensure!(
                expanded
                    .len()
                    .checked_add(count)
                    .is_some_and(|total| total <= max_tokens.get()),
                "Ovis2.5 expanded prompt exceeds {max_tokens} tokens at position {position}; shorten the prompt or reduce media size"
            );
            expanded
                .try_reserve(count)
                .context("allocate Ovis2.5 prompt IDs; reduce the prompt budget")?;
            if let Some(media) = media {
                expanded.push(self.indicators[2 * media].0);
                expanded.extend(std::iter::repeat_n(id, count - 2));
                expanded.push(self.indicators[2 * media + 1].0);
            } else {
                expanded.push(id);
            }
        }
        ensure!(
            consumed == grids.map(|grids| grids.len()),
            "Ovis2.5 prompt uses {} image and {} video grids but received {} and {}; supply one grid per placeholder",
            consumed[0],
            consumed[1],
            grids[0].len(),
            grids[1].len()
        );
        Ok(expanded)
    }

    pub(super) fn build(
        &self,
        table: Parameter,
        source: &AdmittedSafeTensors,
        options: ImportOptions,
    ) -> Result<Graph> {
        let visual = bind_visual_rows(source, self.visual_dtype, self.vocab, self.width)?;
        build_projected_visual_prompt(
            table,
            &visual,
            self.atoms,
            &self.indicators,
            options.graph_limits,
        )
        .context("build published Ovis2.5 image and video prompt assembly")
    }
}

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
