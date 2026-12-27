//! Portable causal local mask over actual retained KV append indices.
use crate::{
    MobiusError, Result,
    builder::{Input, KvState, Module, OpBuilder, Value},
};
use nxrt_ir::Attribute;
#[derive(Clone)]
pub struct SlidingWindowMask {
    width: i64,
}
pub struct WindowInputs {
    /// Canonical Attention query: [B,S,Hmerged] or [B,H,S,D].
    pub query: Value,
    /// Canonical retained key cache: [B,H,P,D].
    pub past_key: Value,
}
impl SlidingWindowMask {
    /// ONNX Attention counts preceding keys only. Width includes the current key.
    pub(crate) fn left_extent(&self) -> i64 {
        self.width - 1
    }

    pub fn width(&self) -> usize {
        self.width as usize
    }

    /// Width includes the current token. Full attention is represented by no
    /// module, never by a zero-width or unbounded fabricated attribute.
    pub fn new(width: usize) -> Result<Self> {
        let width = i64::try_from(width)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "local attention window must be positive and fit int64".into(),
                )
            })?;
        Ok(Self { width })
    }

    /// Retain the newest window after attention has consumed the whole chunk.
    /// Trimming before attention would discard keys needed by earlier queries.
    pub fn retain_cache(&self, op: &mut OpBuilder<'_>, cache: &Value) -> Result<Value> {
        Self::retain_tail(op, cache, self.width)
    }

    pub(crate) fn retain_tail(op: &mut OpBuilder<'_>, cache: &Value, rows: i64) -> Result<Value> {
        if op.type_info(cache)?.map(|info| info.rank()) != Some(4) {
            return Err(MobiusError::InvalidArgument(
                "local cache retention requires rank 4 [B,H,S,D]; supply the canonical Attention present key or value".into(),
            ));
        }
        op.onnx(
            "Slice",
            &[
                cache.into(),
                Input::Ints(&[-rows]),
                Input::Ints(&[if rows == 0 { 0 } else { i64::MAX }]),
                Input::Ints(&[2]),
            ],
            &[],
        )
    }
}
impl Module for SlidingWindowMask {
    type Inputs = WindowInputs;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: WindowInputs) -> Result<Value> {
        // Validate every origin and its canonical layout before any Shape,
        // literal or node mutation, including a later foreign cache value.
        let query_rank = op.type_info(&input.query)?.map(|info| info.rank());
        let past_rank = op.type_info(&input.past_key)?.map(|info| info.rank());
        let sequence_axis = match query_rank {
            Some(rank @ (3 | 4)) => (rank - 2) as i64,
            _ => return Err(MobiusError::InvalidArgument(
                "local mask query requires known canonical Attention rank 3 [B,S,Hmerged] or rank 4 [B,H,S,D]".into())),
        };
        if past_rank != Some(4) {
            return Err(MobiusError::InvalidArgument(
                "local mask past key requires known canonical rank 4 [B,H,P,D]".into(),
            ));
        }
        let query_shape = op.shape(&input.query)?;
        let query_length = op.onnx(
            "Gather",
            &[Input::Value(&query_shape), Input::I64(sequence_axis)],
            &[("axis", Attribute::Int(0))],
        )?;
        let past_shape = op.shape(&input.past_key)?;
        let past_length = op.onnx(
            "Gather",
            &[Input::Value(&past_shape), Input::I64(2)],
            &[("axis", Attribute::Int(0))],
        )?;
        let total = op.add(&past_length, &query_length)?;
        let query = op.onnx(
            "Range",
            &[
                Input::Value(&past_length),
                Input::Value(&total),
                Input::I64(1),
            ],
            &[],
        )?;
        let query = op.onnx("Unsqueeze", &[Input::Value(&query), Input::Ints(&[1])], &[])?;
        let keys = op.onnx(
            "Range",
            &[Input::I64(0), Input::Value(&total), Input::I64(1)],
            &[],
        )?;
        let lower = op.onnx("Sub", &[Input::Value(&query), Input::I64(self.width)], &[])?;
        let local = op.onnx("Greater", &[Input::Value(&keys), Input::Value(&lower)], &[])?;
        let causal = op.onnx(
            "LessOrEqual",
            &[Input::Value(&keys), Input::Value(&query)],
            &[],
        )?;
        op.onnx("And", &[Input::Value(&local), Input::Value(&causal)], &[])
    }
}

/// Prefix LM over a trailing query. Keys before `prefix_length` are
/// bidirectional, later keys are causal. Use noncausal reader options to
/// retain the prefix, since the reader intersects its own visibility.
pub fn prefix_lm_mask(
    op: &mut OpBuilder<'_>,
    query: &Value,
    history: &KvState,
    prefix_length: usize,
    keep: Option<&Value>,
) -> Result<Value> {
    let length = i64::try_from(prefix_length).map_err(|_| MobiusError::InvalidArgument(
        format!("prefix_length {prefix_length} exceeds INT64. Supply a representable number of prefix keys")
    ))?;
    let (start, total) = history_bounds(op, query, history, keep)?;
    let (keys, queries) = trailing_indices(op, &start, &total)?;
    let prefix = op.onnx("Less", &[(&keys).into(), Input::I64(length)], &[])?;
    let causal = op.onnx("LessOrEqual", &[(&keys).into(), (&queries).into()], &[])?;
    let visible = op.onnx("Or", &[(&prefix).into(), (&causal).into()], &[])?;
    let visible = op.onnx("Unsqueeze", &[(&visible).into(), Input::Ints(&[0, 1])], &[])?;
    super::PositionMaskValue::restrict_visibility(op, visible, keep)
}

fn history_bounds(
    op: &mut OpBuilder<'_>,
    query: &Value,
    history: &KvState,
    keep: Option<&Value>,
) -> Result<(Value, Value)> {
    if !op.type_info(query)?.is_some_and(|ty| ty.rank() == 4) {
        return Err(MobiusError::InvalidArgument(
            "history mask requires a rank-four [B,H,U,D] query".into(),
        ));
    }
    if let Some(keep) = keep
        && !op
            .type_info(keep)?
            .is_some_and(|ty| ty.dtype == nxrt_ir::DataType::Bool && (1..=4).contains(&ty.rank()))
    {
        return Err(MobiusError::InvalidArgument(
            "history mask requires Boolean visibility with one to four axes ending in key length. Supply projected padding or omit the mask".into(),
        ));
    }
    let [keys, _] = history.read(op)?;
    let total = op.axis_extent(&keys, 2)?;
    let count = op.axis_extent(query, 2)?;
    let start = op.sub(&total, &count)?;
    Ok((start, total))
}

fn trailing_indices(
    op: &mut OpBuilder<'_>,
    past_length: &Value,
    total: &Value,
) -> Result<(Value, Value)> {
    let query = op.onnx(
        "Range",
        &[
            Input::Value(past_length),
            Input::Value(total),
            Input::I64(1),
        ],
        &[],
    )?;
    let query = op.onnx("Unsqueeze", &[Input::Value(&query), Input::Ints(&[1])], &[])?;
    let keys = op.onnx(
        "Range",
        &[Input::I64(0), Input::Value(total), Input::I64(1)],
        &[],
    )?;
    Ok((keys, query))
}

/// Portable causal chunked-attention mask (Llama 4): query `q` attends to key `k`
/// iff `k <= q` and `floor(k / chunk_size) == floor(q / chunk_size)`.
#[derive(Clone)]
pub struct ChunkedAttentionMask {
    chunk_size: i64,
}
impl ChunkedAttentionMask {
    pub fn chunk_size(&self) -> usize {
        self.chunk_size as usize
    }

    pub fn new(chunk_size: usize) -> Result<Self> {
        let chunk_size = i64::try_from(chunk_size)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "chunked attention chunk_size must be positive and fit int64".into(),
                )
            })?;
        Ok(Self { chunk_size })
    }

    /// Same-chunk membership for a trailing rank-four query. Pair with
    /// causal visibility to exclude future keys inside the same chunk.
    /// The logical key count comes from this exact immutable version.
    pub fn same_chunk_for_history(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        history: &KvState,
        keep: Option<&Value>,
    ) -> Result<Value> {
        let (start, total) = history_bounds(op, query, history, keep)?;
        let (same, _, _) = self.membership(op, &start, &total)?;
        let same = op.onnx("Unsqueeze", &[(&same).into(), Input::Ints(&[0, 1])], &[])?;
        super::PositionMaskValue::restrict_visibility(op, same, keep)
    }

    fn membership(
        &self,
        op: &mut OpBuilder<'_>,
        past_length: &Value,
        total: &Value,
    ) -> Result<(Value, Value, Value)> {
        let (keys, query) = trailing_indices(op, past_length, total)?;
        let q_chunk = op.onnx(
            "Div",
            &[Input::Value(&query), Input::I64(self.chunk_size)],
            &[],
        )?;
        let k_chunk = op.onnx(
            "Div",
            &[Input::Value(&keys), Input::I64(self.chunk_size)],
            &[],
        )?;
        let same_chunk = op.onnx(
            "Equal",
            &[Input::Value(&k_chunk), Input::Value(&q_chunk)],
            &[],
        )?;
        Ok((same_chunk, keys, query))
    }
}
impl Module for ChunkedAttentionMask {
    type Inputs = WindowInputs;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: WindowInputs) -> Result<Value> {
        let query_rank = op.type_info(&input.query)?.map(|info| info.rank());
        let past_rank = op.type_info(&input.past_key)?.map(|info| info.rank());
        let sequence_axis = match query_rank {
            Some(rank @ (3 | 4)) => (rank - 2) as i64,
            _ => {
                return Err(MobiusError::InvalidArgument(
                    "chunked mask query requires known canonical Attention rank 3 [B,S,Hmerged] or rank 4 [B,H,S,D]".into(),
                ));
            }
        };
        if past_rank != Some(4) {
            return Err(MobiusError::InvalidArgument(
                "chunked mask past key requires known canonical rank 4 [B,H,P,D]".into(),
            ));
        }
        let query_shape = op.shape(&input.query)?;
        let query_length = op.onnx(
            "Gather",
            &[Input::Value(&query_shape), Input::I64(sequence_axis)],
            &[("axis", Attribute::Int(0))],
        )?;
        let past_shape = op.shape(&input.past_key)?;
        let past_length = op.onnx(
            "Gather",
            &[Input::Value(&past_shape), Input::I64(2)],
            &[("axis", Attribute::Int(0))],
        )?;
        let total = op.add(&past_length, &query_length)?;
        let (same_chunk, keys, query) = self.membership(op, &past_length, &total)?;
        let causal = op.onnx(
            "LessOrEqual",
            &[Input::Value(&keys), Input::Value(&query)],
            &[],
        )?;
        op.onnx(
            "And",
            &[Input::Value(&same_chunk), Input::Value(&causal)],
            &[],
        )
    }
}

/// Opt-in causal attention over leading token rows and a trailing window.
/// The mask consumes absolute positions rather than inferring them from cache length.
#[derive(Clone)]
pub struct PrefixWindowMask {
    prefix: i64,
    width: i64,
}

pub struct PrefixWindowInputs {
    /// Nonnegative int64 absolute query positions, in query row order.
    pub query_positions: Value,
    /// Nonnegative int64 absolute key positions, one per K/V row in storage order.
    /// Include current keys and provide each logical token at most once.
    pub key_positions: Value,
}

impl PrefixWindowMask {
    /// Both counts must be positive; width includes the current query token.
    pub fn new(prefix: usize, width: usize) -> Result<Self> {
        let prefix = i64::try_from(prefix)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "attention prefix length must be positive and fit int64".into(),
                )
            })?;
        Ok(Self {
            prefix,
            width: SlidingWindowMask::new(width)?.width,
        })
    }

    /// Build a [B,1,U,L] visibility rule from actual INT32 coordinates.
    pub fn batched(
        &self,
        op: &mut OpBuilder<'_>,
        input: super::PositionBiasInputs,
    ) -> Result<Value> {
        super::linear_distance_bias::validate(op, &input)?;
        let (query, key) = super::linear_distance_bias::layout(op, input)?;
        self.keep(op, &query, &key)
    }

    fn keep(&self, op: &mut OpBuilder<'_>, query: &Value, keys: &Value) -> Result<Value> {
        let lower = op.onnx("Sub", &[query.into(), Input::I64(self.width)], &[])?;
        let local = op.onnx("Greater", &[keys.into(), (&lower).into()], &[])?;
        let prefix = op.onnx("Less", &[keys.into(), Input::I64(self.prefix)], &[])?;
        let visible = op.onnx("Or", &[(&prefix).into(), (&local).into()], &[])?;
        let causal = op.onnx("LessOrEqual", &[keys.into(), query.into()], &[])?;
        op.onnx("And", &[(&visible).into(), (&causal).into()], &[])
    }
}

impl Module for PrefixWindowMask {
    type Inputs = PrefixWindowInputs;
    /// Boolean `[query_rows, key_rows]` attention keep mask.
    type Outputs = Value;

    fn forward(&self, op: &mut OpBuilder<'_>, input: PrefixWindowInputs) -> Result<Value> {
        for (role, value) in [
            ("query", &input.query_positions),
            ("key", &input.key_positions),
        ] {
            if !op
                .type_info(value)?
                .is_some_and(|info| info.rank() == 1 && info.dtype == nxrt_ir::DataType::Int64)
            {
                return Err(MobiusError::InvalidArgument(format!(
                    "prefix-window mask {role} positions must be a rank-one int64 tensor of absolute token indices"
                )));
            }
        }
        let query = op.onnx(
            "Unsqueeze",
            &[Input::Value(&input.query_positions), Input::Ints(&[1])],
            &[],
        )?;
        self.keep(op, &query, &input.key_positions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{GraphBuilder, Limits};
    use nxrt_ir::DataType;
    #[test]
    fn local_mask_rejects_late_foreign_cache_before_any_node_or_literal() -> Result<()> {
        let limits = Limits {
            max_nodes: 100,
            max_inline_bytes: 4096,
        };
        let mut graph = GraphBuilder::new(limits);
        let query = graph.input(
            "query",
            DataType::Float32,
            vec![1.into(), 3.into(), 8.into()],
        )?;
        let mut foreign = GraphBuilder::new(limits);
        let cache = foreign.input(
            "cache",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), 4.into()],
        )?;
        let module = SlidingWindowMask::new(2)?;
        assert!(
            module
                .forward(
                    &mut graph.ops(),
                    WindowInputs {
                        query: query.clone(),
                        past_key: cache
                    }
                )
                .is_err()
        );
        graph.output("probe", &query)?;
        let built = graph.finish()?;
        assert_eq!(
            built.num_nodes(),
            1,
            "only the actual public input alias; no leaked Shape/Range nodes"
        );
        assert!(
            built.initializers().is_empty(),
            "foreign rejection must precede literal promotion"
        );
        let mut graph = GraphBuilder::new(limits);
        let query = graph.input(
            "query",
            DataType::Float32,
            vec![1.into(), 3.into(), 8.into()],
        )?;
        let cache = graph.input(
            "cache",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), 4.into()],
        )?;
        let mask = module.forward(
            &mut graph.ops(),
            WindowInputs {
                query,
                past_key: cache,
            },
        )?;
        graph.output("mask", &mask)?;
        assert!(graph.finish()?.num_nodes() > 1);
        Ok(())
    }
    #[test]
    fn local_mask_bad_and_unknown_layouts_refuse_before_mutation_then_retry() -> Result<()> {
        use crate::builder::Operator;
        use nxrt_shape_inference::{InferenceContext, InferenceRegistry, ShapeInferError};
        fn unknown_contract(_: &mut InferenceContext) -> std::result::Result<(), ShapeInferError> {
            Ok(())
        }
        let mut registry = InferenceRegistry::default_registry();
        registry.register("example.local_mask", "UnknownRank", 1, unknown_contract);
        let limits = Limits {
            max_nodes: 100,
            max_inline_bytes: 4096,
        };
        let mut graph = GraphBuilder::with_registry(limits, registry);
        let query = graph.input(
            "query",
            DataType::Float32,
            vec![1.into(), 3.into(), 8.into()],
        )?;
        let cache = graph.input(
            "cache",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), 4.into()],
        )?;
        let unknown = graph.ops().op(
            Operator {
                domain: "example.local_mask",
                name: "UnknownRank",
                version: 1,
                outputs: 1,
            },
            &[Input::Value(&query)],
            &[],
        )?;
        assert!(graph.ops().type_info(&unknown)?.is_none());
        let bad_query = graph.input("bad_query", DataType::Float32, vec![3.into(), 8.into()])?;
        let bad_cache = graph.input(
            "bad_cache",
            DataType::Float32,
            vec![1.into(), 2.into(), 4.into()],
        )?;
        let module = SlidingWindowMask::new(2)?;
        for (query, past_key) in [
            (bad_query, cache.clone()),
            (query.clone(), bad_cache),
            (unknown.clone(), cache.clone()),
            (query.clone(), unknown),
        ] {
            assert!(
                module
                    .forward(&mut graph.ops(), WindowInputs { query, past_key })
                    .is_err()
            );
        }
        graph.output("probe", &query)?;
        let graph = graph.finish()?;
        assert_eq!(
            graph.num_nodes(),
            2,
            "only the preexisting unknown producer and input export; no failed mask nodes"
        );
        assert!(graph.initializers().is_empty());
        // Unknown-rank refusal followed by a valid 4D retry in the SAME
        // graph also succeeds; no rollback/transaction machinery is needed.
        let mut registry = InferenceRegistry::default_registry();
        registry.register("example.local_mask", "UnknownRank", 1, unknown_contract);
        let mut graph = GraphBuilder::with_registry(limits, registry);
        let query = graph.input(
            "query",
            DataType::Float32,
            vec![1.into(), 2.into(), 3.into(), 4.into()],
        )?;
        let cache = graph.input(
            "cache",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), 4.into()],
        )?;
        let unknown = graph.ops().op(
            Operator {
                domain: "example.local_mask",
                name: "UnknownRank",
                version: 1,
                outputs: 1,
            },
            &[Input::Value(&query)],
            &[],
        )?;
        assert!(
            module
                .forward(
                    &mut graph.ops(),
                    WindowInputs {
                        query: query.clone(),
                        past_key: unknown
                    }
                )
                .is_err()
        );
        let mask = module.forward(
            &mut graph.ops(),
            WindowInputs {
                query,
                past_key: cache,
            },
        )?;
        graph.output("mask", &mask)?;
        assert!(graph.finish()?.num_nodes() > 1);
        Ok(())
    }
}
