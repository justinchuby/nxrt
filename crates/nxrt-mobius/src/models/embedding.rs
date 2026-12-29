//! Reusable raw token lookup, feature splice and actual sequence positions.
//! Only tasks bind named ABI ports. Modules pass graph-owned Value handles.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::ComponentArtifact,
    nn,
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};

mod visual_prompt;
pub use visual_prompt::{build_projected_visual_prompt, build_visual_token_prompt};

/// Alternative inputs to an original vocabulary table.
#[derive(Clone, Copy)]
pub enum VocabularyInput {
    Probabilities,
    TokenIds,
}

/// Convert soft token distributions or integer IDs to rows in the original embedding space.
pub fn build_vocabulary_projection(
    table: &Parameter,
    input: VocabularyInput,
    limits: Limits,
) -> Result<Graph> {
    let (vocab, _, dtype) = vocabulary_geometry(table)?;
    let mut graph = GraphBuilder::new(limits);
    let rows = graph.symbol("token_rows")?;
    let x = match input {
        VocabularyInput::Probabilities => {
            graph.input("token_probabilities", dtype, vec![rows, vocab.into()])?
        }
        VocabularyInput::TokenIds => graph.input("token_ids", DataType::Int64, vec![rows])?,
    };
    let op = &mut graph.ops();
    let embedded = match input {
        VocabularyInput::Probabilities => project_probabilities(op, table, &x, dtype)?,
        VocabularyInput::TokenIds => nn::read_parameter_rows(op, table, &x, dtype)?,
    };
    graph.output("embeddings", &embedded)?;
    graph.finish()
}

pub(super) fn vocabulary_geometry(table: &Parameter) -> Result<(usize, usize, DataType)> {
    let binding = table.binding();
    let [vocab, hidden] = *binding.logical_shape.as_slice() else {
        return Err(MobiusError::InvalidArgument(
            "vocabulary projection requires an original [vocabulary, hidden] embedding table"
                .into(),
        ));
    };
    let dtype = binding.storage_dtype;
    if vocab == 0
        || hidden == 0
        || binding.packed_format.is_some()
        || binding.logical_shape != binding.storage_shape
        || !matches!(dtype, DataType::Float32 | DataType::BFloat16)
    {
        return Err(MobiusError::InvalidArgument(
            "vocabulary projection requires an unmodified, nonempty Float32 or BFloat16 embedding table".into(),
        ));
    }
    Ok((vocab, hidden, dtype))
}

pub(super) fn project_probabilities(
    op: &mut OpBuilder<'_>,
    table: &Parameter,
    x: &Value,
    dtype: DataType,
) -> Result<Value> {
    let table = nn::read_parameter(op, table, DataType::Float32)?;
    let x = op.cast(x, DataType::Float32)?;
    let embedded = op.gemm(&x, &table)?;
    op.cast(&embedded, dtype)
}
#[derive(Clone, Copy)]
pub enum SequenceAssembly {
    Tokens,
    InsertFeatures {
        rows: usize,
    },
    /// Splice all runtime rows of `features` (`[N, hidden]`) on `iteration == 0`
    /// and zero rows on subsequent decode steps. Supports variable-resolution
    /// vision projectors, merged patches, multi-image batches, and variable-length audio.
    InsertDynamicFeatures,
    /// Splice two independent runtime feature spans (`features` at `insert_at`
    /// and `secondary_features` at `secondary_insert_at`, both indexed against
    /// the original `token_ids`) on `iteration == 0` for combined vision+audio sidecars.
    InsertTwoDynamicFeatures,
}
#[derive(Clone)]
pub struct TokenEmbedding {
    table: Parameter,
}
impl TokenEmbedding {
    pub fn new(table: Parameter) -> Result<Self> {
        let binding = table.binding();
        if binding.logical_shape.len() != 2 || binding.logical_shape.contains(&0) {
            return Err(MobiusError::InvalidArgument(
                "token embedding parameter must have positive [vocabulary,hidden] logical geometry"
                    .into(),
            ));
        }
        Ok(Self { table })
    }
}
impl Module for TokenEmbedding {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, ids: Value) -> Result<Value> {
        op.type_info(&ids)?;

        nn::read_parameter_rows(op, &self.table, &ids, DataType::Float32)
    }
}

/// Replace placeholder token rows with packed features in batch/sequence order.
pub fn build_placeholder_embeddings(
    table: Parameter,
    placeholder: i64,
    feature_dtype: DataType,
    limits: Limits,
) -> Result<ComponentArtifact> {
    build_named_placeholder_embeddings(
        table,
        &[(
            "projected_features",
            "feature_rows",
            placeholder,
            feature_dtype,
        )],
        limits,
    )
}

/// Replace distinct placeholder tokens with independent named feature streams.
pub fn build_named_placeholder_embeddings(
    table: Parameter,
    streams: &[(&str, &str, i64, DataType)],
    limits: Limits,
) -> Result<ComponentArtifact> {
    let lookup = TokenEmbedding::new(table.clone())?;
    let shape = &table.binding().logical_shape;
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("batch")?;
    let tokens = graph.symbol("tokens")?;
    let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
    let mut seen = std::collections::BTreeSet::new();
    let mut features = Vec::with_capacity(streams.len());
    for &(name, row_dim, placeholder, dtype) in streams {
        if !usize::try_from(placeholder).is_ok_and(|id| id < shape[0])
            || !matches!(
                dtype,
                DataType::Float16 | DataType::BFloat16 | DataType::Float32
            )
            || !seen.insert(placeholder)
        {
            return Err(MobiusError::InvalidArgument(format!(
                "placeholder input {name:?} requires a distinct token inside the vocabulary and floating feature rows"
            )));
        }
        let rows = graph.symbol(row_dim)?;
        let input = graph.input(name, dtype, vec![rows, shape[1].into()])?;
        features.push((placeholder, input));
    }
    let op = &mut graph.ops();
    let mut result = lookup.forward(op, ids.clone())?;
    for (placeholder, features) in features {
        result = replace_token_rows(op, &ids, result, placeholder, &features)?;
    }
    graph.output("inputs_embeds", &result)?;
    graph.finish_component()
}

/// Replace negative prompt markers using one feature stream in batch-major
/// token order. Other negative IDs resolve to token zero, never a negative Gather index.
pub fn build_negative_marker_embeddings(
    table: Parameter,
    markers: &[i64],
    feature_dtype: DataType,
    limits: Limits,
) -> Result<ComponentArtifact> {
    let [first, rest @ ..] = markers else {
        return Err(MobiusError::InvalidArgument(
            "negative marker assembly requires at least one marker".into(),
        ));
    };
    if markers.iter().any(|&id| id >= 0)
        || !matches!(
            feature_dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32
        )
    {
        return Err(MobiusError::InvalidArgument(
            "negative marker assembly requires negative marker IDs and floating features".into(),
        ));
    }
    let lookup = TokenEmbedding::new(table.clone())?;
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("batch")?;
    let tokens = graph.symbol("tokens")?;
    let rows = graph.symbol("feature_rows")?;
    let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
    let features = graph.input(
        "projected_features",
        feature_dtype,
        vec![rows, table.binding().logical_shape[1].into()],
    )?;
    let op = &mut graph.ops();
    let safe_ids = op.onnx("Max", &[(&ids).into(), Input::I64(0)], &[])?;
    let text = lookup.forward(op, safe_ids)?;
    let mut mask = op.onnx("Equal", &[(&ids).into(), Input::I64(*first)], &[])?;
    for &marker in rest {
        let current = op.onnx("Equal", &[(&ids).into(), Input::I64(marker)], &[])?;
        mask = op.onnx("Or", &[(&mask).into(), (&current).into()], &[])?;
    }
    let result = replace_masked_rows(op, &mask, text, &features)?;
    graph.output("inputs_embeds", &result)?;
    graph.finish_component()
}

pub(crate) fn replace_token_rows(
    op: &mut OpBuilder<'_>,
    ids: &Value,
    embeddings: Value,
    placeholder: i64,
    features: &Value,
) -> Result<Value> {
    let mask = op.onnx("Equal", &[ids.into(), Input::I64(placeholder)], &[])?;
    replace_masked_rows(op, &mask, embeddings, features)
}

fn replace_masked_rows(
    op: &mut OpBuilder<'_>,
    mask: &Value,
    embeddings: Value,
    features: &Value,
) -> Result<Value> {
    let indices = mask_indices(op, mask)?;
    replace_indexed_rows(op, embeddings, &indices, features)
}

pub(super) fn mask_indices(op: &mut OpBuilder<'_>, mask: &Value) -> Result<Value> {
    let indices = op.onnx("NonZero", &[mask.into()], &[])?;
    op.transpose(&indices, &[1, 0])
}

pub(super) fn add_indexed_rows(
    op: &mut OpBuilder<'_>,
    embeddings: Value,
    indices: &Value,
    features: &Value,
) -> Result<Value> {
    let rows = op.onnx("GatherND", &[(&embeddings).into(), indices.into()], &[])?;
    let shape = op.shape(&rows)?;
    let features = op.onnx(
        "Reshape",
        &[features.into(), (&shape).into()],
        &[("allowzero", Attribute::Int(1))],
    )?;
    let updates = op.add(&rows, &features)?;
    replace_indexed_rows(op, embeddings, indices, &updates)
}

fn replace_indexed_rows(
    op: &mut OpBuilder<'_>,
    embeddings: Value,
    indices: &Value,
    features: &Value,
) -> Result<Value> {
    let features = op.cast(features, DataType::Float32)?;
    op.onnx(
        "ScatterND",
        &[(&embeddings).into(), indices.into(), (&features).into()],
        &[],
    )
}
pub struct FeatureSpan {
    pub features: Value,
    pub insert_at: Value,
    pub iteration: Value,
}
pub struct SpliceInputs {
    pub embeddings: Value,
    pub span: FeatureSpan,
}
#[derive(Clone)]
pub struct FeatureSplice {
    rows: Option<i64>,
}
impl FeatureSplice {
    pub fn new(rows: usize) -> Result<Self> {
        let rows = i64::try_from(rows).map_err(|_| {
            MobiusError::InvalidArgument("feature span row count exceeds int64".into())
        })?;
        if rows <= 0 {
            return Err(MobiusError::InvalidArgument(
                "feature span row count must be positive".into(),
            ));
        }
        Ok(Self { rows: Some(rows) })
    }

    pub fn dynamic() -> Self {
        Self { rows: None }
    }

    // Two dynamic sidecars normally share an iteration edge. A caller
    // supplying independent iterations must keep independent predicates.
    fn prefill_bounds(&self, op: &mut OpBuilder<'_>, iteration: &Value) -> Result<(Value, Value)> {
        let max_rows = self.rows.unwrap_or(i64::MAX);
        op.memo_pair(
            iteration,
            format!("feature_splice/{max_rows}").into_bytes(),
            |op| {
                let first = op.onnx("Equal", &[iteration.into(), Input::I64(0)], &[])?;
                let count = op.onnx(
                    "Where",
                    &[(&first).into(), Input::Ints(&[max_rows]), Input::Ints(&[0])],
                    &[],
                )?;
                Ok((first, count))
            },
        )
    }
}
impl Module for FeatureSplice {
    type Inputs = SpliceInputs;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: SpliceInputs) -> Result<Value> {
        op.type_info(&input.embeddings)?;
        op.type_info(&input.span.features)?;
        op.type_info(&input.span.insert_at)?;
        op.type_info(&input.span.iteration)?;

        let (first, count) = self.prefill_bounds(op, &input.span.iteration)?;
        let insertion = op.onnx(
            "Where",
            &[
                (&first).into(),
                (&input.span.insert_at).into(),
                Input::Ints(&[0]),
            ],
            &[],
        )?;
        let prefix = op.onnx(
            "Slice",
            &[
                Input::Value(&input.embeddings),
                Input::Ints(&[0]),
                Input::Value(&insertion),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let suffix = op.onnx(
            "Slice",
            &[
                Input::Value(&input.embeddings),
                Input::Value(&insertion),
                Input::Ints(&[i64::MAX]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let features = op.onnx(
            "Slice",
            &[
                Input::Value(&input.span.features),
                Input::Ints(&[0]),
                Input::Value(&count),
                Input::Ints(&[0]),
            ],
            &[],
        )?;
        let features = op.onnx(
            "Unsqueeze",
            &[Input::Value(&features), Input::Ints(&[0])],
            &[],
        )?;
        op.onnx(
            "Concat",
            &[
                Input::Value(&prefix),
                Input::Value(&features),
                Input::Value(&suffix),
            ],
            &[("axis", Attribute::Int(1))],
        )
    }
}
pub struct PositionInputs {
    pub embeddings: Value,
    pub offset: Value,
}
pub struct PositionValues {
    pub positions: Value,
    pub next_offset: Value,
}
#[derive(Clone, Copy)]
pub struct SequencePositions;
impl Module for SequencePositions {
    type Inputs = PositionInputs;
    type Outputs = PositionValues;
    fn forward(&self, op: &mut OpBuilder<'_>, input: PositionInputs) -> Result<PositionValues> {
        op.type_info(&input.embeddings)?;
        op.type_info(&input.offset)?;

        let shape = op.shape(&input.embeddings)?;
        let length = op.onnx(
            "Gather",
            &[Input::Value(&shape), Input::I64(1)],
            &[("axis", Attribute::Int(0))],
        )?;
        let end = op.add(&input.offset, &length)?;
        let positions = op.onnx(
            "Range",
            &[
                Input::Value(&input.offset),
                Input::Value(&end),
                Input::I64(1),
            ],
            &[],
        )?;
        let positions = op.onnx(
            "Unsqueeze",
            &[Input::Value(&positions), Input::Ints(&[0])],
            &[],
        )?;
        Ok(PositionValues {
            positions,
            next_offset: end,
        })
    }
}
pub struct EmbeddingInputs {
    pub token_ids: Value,
    pub position_offset: Value,
    pub span: Option<FeatureSpan>,
    pub secondary_span: Option<FeatureSpan>,
}
pub struct EmbeddingValues {
    pub embeddings: Value,
    pub positions: Value,
    pub next_offset: Value,
}
#[derive(Clone)]
pub struct EmbeddingAssembler {
    pub lookup: TokenEmbedding,
    pub splice: Option<FeatureSplice>,
    pub secondary_splice: Option<FeatureSplice>,
}
impl EmbeddingAssembler {
    pub fn new(table: Parameter, assembly: SequenceAssembly) -> Result<Self> {
        let (splice, secondary_splice) = match assembly {
            SequenceAssembly::Tokens => (None, None),
            SequenceAssembly::InsertFeatures { rows } => (Some(FeatureSplice::new(rows)?), None),
            SequenceAssembly::InsertDynamicFeatures => (Some(FeatureSplice::dynamic()), None),
            SequenceAssembly::InsertTwoDynamicFeatures => (
                Some(FeatureSplice::dynamic()),
                Some(FeatureSplice::dynamic()),
            ),
        };
        Ok(Self {
            lookup: TokenEmbedding::new(table)?,
            splice,
            secondary_splice,
        })
    }
}
impl Module for EmbeddingAssembler {
    type Inputs = EmbeddingInputs;
    type Outputs = EmbeddingValues;
    fn forward(&self, op: &mut OpBuilder<'_>, input: EmbeddingInputs) -> Result<EmbeddingValues> {
        op.type_info(&input.token_ids)?;
        op.type_info(&input.position_offset)?;
        if let Some(span) = &input.span {
            op.type_info(&span.features)?;
            op.type_info(&span.insert_at)?;
            op.type_info(&span.iteration)?;
        }
        if let Some(span) = &input.secondary_span {
            op.type_info(&span.features)?;
            op.type_info(&span.insert_at)?;
            op.type_info(&span.iteration)?;
        }

        if self.splice.is_some() != input.span.is_some()
            || self.secondary_splice.is_some() != input.secondary_span.is_some()
        {
            return Err(MobiusError::InvalidArgument(
                "embedding module's feature span inputs disagree with its resolved assembly contract"
                    .into(),
            ));
        }
        let embeddings = self.lookup.forward(op, input.token_ids)?;
        let (embeddings, first_insert_and_rows) = match (&self.splice, input.span) {
            (Some(splice), Some(span)) => {
                // Only a second insertion needs to translate original token
                // coordinates by the number of rows inserted before it.
                let shift = if input.secondary_span.is_some() {
                    let rows = op.shape_span(&span.features, 0..1)?;
                    let (first, _) = splice.prefill_bounds(op, &span.iteration)?;
                    let inserted = op.onnx(
                        "Where",
                        &[(&first).into(), (&rows).into(), Input::Ints(&[0])],
                        &[],
                    )?;
                    Some((span.insert_at.clone(), inserted))
                } else {
                    None
                };
                let out = splice.forward(op, SpliceInputs { embeddings, span })?;
                (out, shift)
            }
            (None, None) => (embeddings, None),
            _ => unreachable!("assembly contract checked"),
        };
        let embeddings = match (&self.secondary_splice, input.secondary_span) {
            (Some(splice), Some(mut span)) => {
                if let Some((first_at, first_rows)) = first_insert_and_rows {
                    // Both `insert_at` and `secondary_insert_at` are indexed against the original
                    // token sequence; shift secondary right by `first_rows` when at or after `first_at`.
                    let shift = op.onnx(
                        "GreaterOrEqual",
                        &[Input::Value(&span.insert_at), Input::Value(&first_at)],
                        &[],
                    )?;
                    let shifted = op.add(&span.insert_at, &first_rows)?;
                    span.insert_at = op.onnx(
                        "Where",
                        &[
                            Input::Value(&shift),
                            Input::Value(&shifted),
                            Input::Value(&span.insert_at),
                        ],
                        &[],
                    )?;
                }
                splice.forward(op, SpliceInputs { embeddings, span })?
            }
            (None, None) => embeddings,
            _ => unreachable!("assembly contract checked"),
        };
        let positions = SequencePositions.forward(
            op,
            PositionInputs {
                embeddings: embeddings.clone(),
                offset: input.position_offset,
            },
        )?;
        Ok(EmbeddingValues {
            embeddings,
            positions: positions.positions,
            next_offset: positions.next_offset,
        })
    }
}
/// Public component ABI binding, separate from reusable module computation.
pub struct EmbeddingTask;
impl EmbeddingTask {
    pub fn build(self, module: &EmbeddingAssembler, limits: Limits) -> Result<ComponentArtifact> {
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("text_tokens")?;
        let ids = graph.input("token_ids", DataType::Int64, vec![1.into(), tokens])?;
        // Workflow scalar cells use one-element shared tensors. Lower that
        // public ABI to a rank-zero value for the reusable Range computation.
        let offset = graph.input("position_offset", DataType::Int64, vec![1.into()])?;
        let offset = graph.ops().reshape_to(&offset, &[])?;
        let iteration = if module.splice.is_some() || module.secondary_splice.is_some() {
            Some(graph.input("iteration", DataType::Int64, vec![1.into()])?)
        } else {
            None
        };
        let hidden = module.lookup.table.binding().logical_shape[1];
        let span = if module.splice.is_some() {
            let rows = graph.symbol("source_features")?;
            Some(FeatureSpan {
                features: graph.input("features", DataType::Float32, vec![rows, hidden.into()])?,
                insert_at: graph.input("insert_at", DataType::Int64, vec![1.into()])?,
                iteration: iteration.clone().expect("iteration declared"),
            })
        } else {
            None
        };
        let secondary_span = if module.secondary_splice.is_some() {
            let rows = graph.symbol("secondary_source_features")?;
            Some(FeatureSpan {
                features: graph.input(
                    "secondary_features",
                    DataType::Float32,
                    vec![rows, hidden.into()],
                )?,
                insert_at: graph.input("secondary_insert_at", DataType::Int64, vec![1.into()])?,
                iteration: iteration.expect("iteration declared"),
            })
        } else {
            None
        };
        let outputs = module.forward(
            &mut graph.ops(),
            EmbeddingInputs {
                token_ids: ids,
                position_offset: offset,
                span,
                secondary_span,
            },
        )?;
        graph.output("inputs_embeds", &outputs.embeddings)?;
        graph.output("position_ids", &outputs.positions)?;
        let next_offset = graph.ops().reshape_to(&outputs.next_offset, &[1])?;
        graph.output("next_position", &next_offset)?;
        graph.finish_component()
    }
}
#[derive(Clone)]
pub struct EmptyFeatures {
    hidden: usize,
}
impl EmptyFeatures {
    pub fn new(hidden: usize) -> Result<Self> {
        if hidden == 0 {
            return Err(MobiusError::InvalidArgument(
                "empty feature sequence requires its actual positive feature width".into(),
            ));
        }
        Ok(Self { hidden })
    }
}
impl Module for EmptyFeatures {
    type Inputs = ();
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, (): ()) -> Result<Value> {
        op.constant(&TensorData::from_raw(
            DataType::Float32,
            vec![0, self.hidden],
            vec![],
        ))
    }
}
pub struct EmptyFeaturesTask;
impl EmptyFeaturesTask {
    pub fn build(self, module: &EmptyFeatures, limits: Limits) -> Result<ComponentArtifact> {
        let mut graph = GraphBuilder::new(limits);
        let features = module.forward(&mut graph.ops(), ())?;
        graph.output("features", &features)?;
        graph.finish_component()
    }
}
