//! Shared indexer/causal-rank/physical-mask composition with standard Attention.
use super::grouped_selection::{GroupSelectionInputs, GroupedCausalSelection};
use super::rank_to_physical::{RankToPhysical, RankToPhysicalInputs};
use super::{
    CompressionQueryBoundaries, CompressionQueryInputs, IndexerStepInputs, PooledKeyIndexer,
    PooledKeyIndexerInputs, invalid,
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    state::{KvCache, QsaIndexHistory},
};
use nxrt_ir::{Attribute, DataType, TensorData};
#[derive(Clone, Copy, Debug)]
pub struct IndexedSparseAttentionConfig {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub token_budget: usize,
    pub attention_scale: f32,
}
pub struct IndexedSparseAttention {
    indexer: PooledKeyIndexer,
    boundaries: CompressionQueryBoundaries,
    selection: GroupedCausalSelection,
    config: IndexedSparseAttentionConfig,
    q_width: i64,
    kv_width: i64,
}
pub struct IndexedSparseAttentionInputs {
    pub indexer: PooledKeyIndexerInputs,
    /// Actual projected, normalized and position-rotated decoder Q/K. Indexer
    /// projections are independent; no decoder weights/state are guessed here.
    pub query: Value,
    pub key: Value,
    pub value: Value,
    pub past_key: Value,
    pub past_value: Value,
}
pub struct IndexedSparseAttentionOutputs {
    pub context: Value,
    pub present_key: Value,
    pub present_value: Value,
    pub physical_indices: Value,
    pub visibility: Value,
    pub indexer_keys: Value,
    pub indexer_tail: Value,
    pub indexer_raw_groups: Value,
    pub indexer_raw_states: Value,
    pub query_counts: Value,
    pub sequence_starts: Value,
}

/// A declared feedback edge for tasks, or standalone append operands when the
/// enclosing graph owns its own ports.
pub enum IndexedAttentionCache {
    Declared(KvCache),
    Tensors([Value; 2]),
}

impl IndexedAttentionCache {
    pub(crate) fn operands(&self) -> &[Value; 2] {
        match self {
            Self::Declared(cache) => cache.operands(),
            Self::Tensors(values) => values,
        }
    }

    pub(crate) fn declared(&self) -> Result<&KvCache> {
        match self {
            Self::Declared(cache) => Ok(cache),
            Self::Tensors(_) => Err(invalid(
                "fixed QSA requires declared indexed KV; declare it with indexed_kv_input",
            )),
        }
    }
}

pub(crate) struct IndexedAttentionResult {
    pub context: Value,
    pub cache: IndexedAttentionCache,
    pub physical_indices: Value,
    pub visibility: Value,
    pub index: QsaIndexHistory,
    pub indexer_raw_groups: Value,
    pub indexer_raw_states: Value,
    pub query_counts: Value,
    pub sequence_starts: Value,
}

fn fill_i64(op: &mut OpBuilder<'_>, shape: &Value) -> Result<Value> {
    op.onnx(
        "ConstantOfShape",
        &[shape.into()],
        &[(
            "value",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                0i64.to_le_bytes().to_vec(),
            )),
        )],
    )
}
impl IndexedSparseAttention {
    pub fn new(indexer: PooledKeyIndexer, config: IndexedSparseAttentionConfig) -> Result<Self> {
        if config.query_heads == 0
            || config.kv_heads == 0
            || config.head_width == 0
            || !config.query_heads.is_multiple_of(config.kv_heads)
            || !config.attention_scale.is_finite()
            || config.attention_scale <= 0.
        {
            return Err(invalid(
                "indexed attention requires positive GQA geometry, query heads divisible by KV heads and finite positive explicit attention scale",
            ));
        }
        let q_width = config
            .query_heads
            .checked_mul(config.head_width)
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| invalid("indexed query projection width exceeds INT64"))?;
        let kv_width = config
            .kv_heads
            .checked_mul(config.head_width)
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| invalid("indexed KV projection width exceeds INT64"))?;
        let boundaries = CompressionQueryBoundaries::new(indexer.count_layout());
        let selection = GroupedCausalSelection::new(indexer.group_size(), config.token_budget)?;
        Ok(Self {
            indexer,
            boundaries,
            selection,
            config,
            q_width,
            kv_width,
        })
    }
}
impl Module for IndexedSparseAttention {
    type Inputs = IndexedSparseAttentionInputs;
    type Outputs = IndexedSparseAttentionOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        let result = self.forward_with_context(
            op,
            input.indexer.into(),
            [&input.query, &input.key, &input.value],
            IndexedAttentionCache::Tensors([input.past_key, input.past_value]),
            None,
            None,
        )?;
        let [present_key, present_value] = result.cache.operands().clone();
        Ok(IndexedSparseAttentionOutputs {
            context: result.context,
            present_key,
            present_value,
            physical_indices: result.physical_indices,
            visibility: result.visibility,
            indexer_keys: result.index.pool.value().clone(),
            indexer_tail: result.index.tail.value().clone(),
            indexer_raw_groups: result.indexer_raw_groups,
            indexer_raw_states: result.indexer_raw_states,
            query_counts: result.query_counts,
            sequence_starts: result.sequence_starts,
        })
    }
}

impl IndexedSparseAttention {
    /// Complete groups consume the selection budget. The unfinished tail
    /// is always visible, including when the budget is smaller than one group.
    pub(crate) fn all_visible_limit(&self) -> usize {
        let group = self.indexer.group_size();
        let budget = self.config.token_budget;
        (budget - budget % group).saturating_add(group - 1)
    }

    pub(crate) fn all_groups_visible(&self, context: usize) -> bool {
        context <= self.all_visible_limit()
    }

    pub(crate) fn fixed_causal_mask(
        op: &mut OpBuilder<'_>,
        positions: &Value,
        capacity: usize,
    ) -> Result<Value> {
        let capacity =
            i64::try_from(capacity).map_err(|_| invalid("fixed QSA capacity exceeds INT64"))?;
        let slots: Vec<_> = (0..capacity).collect();
        let positions = op.onnx("Unsqueeze", &[positions.into(), Input::Ints(&[1, 3])], &[])?;
        op.onnx(
            "LessOrEqual",
            &[Input::Ints(&slots), (&positions).into()],
            &[],
        )
    }

    /// Updates fixed-capacity K/V and reads the supplied causal or sparse mask.
    pub(crate) fn forward_fixed(
        &self,
        op: &mut OpBuilder<'_>,
        [query, key, value]: [&Value; 3],
        cache: &KvCache,
        positions: &Value,
        mask: &Value,
    ) -> Result<(Value, KvCache)> {
        let heads = |op: &mut OpBuilder<'_>, value: &Value, n: usize| -> Result<Value> {
            let split = op.reshape_to(value, &[0, 0, n as i64, self.config.head_width as i64])?;
            op.onnx(
                "Transpose",
                &[(&split).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
            )
        };
        let query = heads(op, query, self.config.query_heads)?;
        let key = heads(op, key, self.config.kv_heads)?;
        let value = heads(op, value, self.config.kv_heads)?;
        let next = op.kv_indexed_update_positions(cache, &key, &value, positions)?;
        let [key, value] = next.operands();
        let context = op.onnx(
            "Attention",
            &[(&query).into(), key.into(), value.into(), mask.into()],
            &[("scale", Attribute::Float(self.config.attention_scale))],
        )?;
        let context = op.onnx(
            "Transpose",
            &[(&context).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let context = op.reshape_to(&context, &[0, 0, self.q_width])?;
        Ok((context, next))
    }
    pub(crate) fn forward_with_context(
        &self,
        op: &mut OpBuilder<'_>,
        indexer: IndexerStepInputs,
        qkv @ [query, key, value]: [&Value; 3],
        cache: IndexedAttentionCache,
        contiguous_context: Option<(usize, &Value)>,
        fixed_positions: Option<&Value>,
    ) -> Result<IndexedAttentionResult> {
        // Complete groups consume the budget. An unfinished tail is always
        // visible, up to one position before the next group becomes complete.
        let all_visible =
            contiguous_context.is_some_and(|(ceiling, _)| self.all_groups_visible(ceiling));
        let [past_key, past_value] = cache.operands();
        // Every outside handle is checked BEFORE the first indexer projection/node.
        for operand in [
            &indexer.hidden,
            &indexer.cos,
            &indexer.sin,
            &indexer.boundary_counts,
            indexer.tail.value(),
            indexer.pooled_keys.value(),
            query,
            key,
            value,
            past_key,
            past_value,
        ] {
            op.type_info(operand)?;
        }
        let hidden = op
            .type_info(&indexer.hidden)?
            .cloned()
            .ok_or_else(|| invalid("indexed attention needs actual hidden rank contract"))?;
        if hidden.rank() != 3 {
            return Err(invalid("indexed hidden must be [B,positive_query,H]"));
        }
        for (name, value, width) in [
            ("query", query, self.q_width),
            ("key", key, self.kv_width),
            ("value", value, self.kv_width),
        ] {
            let ty = op.type_info(value)?.ok_or_else(|| {
                invalid(format!("indexed {name} needs actual rank/dtype contract"))
            })?;
            if ty.dtype != DataType::Float32
                || ty.rank() != 3
                || ty.shape[..2] != hidden.shape[..2]
                || ty.shape[2].as_const() != Some(width)
            {
                return Err(invalid(format!(
                    "indexed {name} requires F32 [B,S,{width}] aligned with actual hidden query positions; got {name}={:?}{:?}, hidden={:?}{:?}; preserve the same batch/query axes and configured projection width rather than equating independent unknown dimensions",
                    ty.dtype, ty.shape, hidden.dtype, hidden.shape,
                )));
            }
        }
        let key = op
            .type_info(past_key)?
            .cloned()
            .ok_or_else(|| invalid("indexed past key needs actual shape contract"))?;
        let value = op
            .type_info(past_value)?
            .cloned()
            .ok_or_else(|| invalid("indexed past value needs actual shape contract"))?;
        if key.dtype != DataType::Float32
            || value.dtype != DataType::Float32
            || key.rank() != 4
            || key.shape != value.shape
            || key.shape[0] != hidden.shape[0]
            || key.shape[1].as_const() != Some(self.config.kv_heads as i64)
            || key.shape[3].as_const() != Some(self.config.head_width as i64)
        {
            return Err(invalid(
                "indexed attention past K/V must be aligned [B,kv_heads,past_positions,head_width] with logical F32 elements, including explicit zero-length initial history",
            ));
        }
        let full_boundaries = indexer.boundary_counts.clone();
        let contiguous = contiguous_context.is_some();
        let indexed = self.indexer.forward_with_count_window(
            op,
            indexer,
            contiguous_context.map(|(_, length)| length),
            fixed_positions.is_some(),
        )?;
        let boundaries = if contiguous {
            super::compression_boundaries::contiguous_query_boundaries(
                op,
                &indexed.scores,
                full_boundaries,
            )?
        } else {
            self.boundaries.forward(
                op,
                CompressionQueryInputs {
                    scores: indexed.scores.clone(),
                    boundary_counts: full_boundaries,
                },
            )?
        };
        let ranks = self.selection.forward(
            op,
            GroupSelectionInputs {
                scores: indexed.scores,
                query_counts: boundaries.query_counts.clone(),
                sequence_starts: boundaries.sequence_starts.clone(),
            },
        )?;
        let physical = if contiguous {
            // Grouped selection emits -1 or ranks inside the actual prefix.
            // The contiguous prefix's logical ranks are physical positions.
            ranks
        } else {
            RankToPhysical.forward(
                op,
                RankToPhysicalInputs {
                    selected_ranks: ranks,
                    boundary_counts: boundaries.full_boundaries,
                },
            )?
        };
        // One full KV table is the actual decoder past plus current query rows.
        let query_shape = op.shape(query)?;
        let past_shape = op.shape(past_key)?;
        let batch = op.onnx(
            "Gather",
            &[(&query_shape).into(), Input::Ints(&[0])],
            &[("axis", Attribute::Int(0))],
        )?;
        let queries = op.onnx(
            "Gather",
            &[(&query_shape).into(), Input::Ints(&[1])],
            &[("axis", Attribute::Int(0))],
        )?;
        let old = op.onnx(
            "Gather",
            &[(&past_shape).into(), Input::Ints(&[2])],
            &[("axis", Attribute::Int(0))],
        )?;
        let length = if fixed_positions.is_some() {
            old
        } else {
            op.add(&old, &queries)?
        };
        let mask_shape = op.onnx(
            "Concat",
            &[(&batch).into(), (&queries).into(), (&length).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let empty = fill_i64(op, &mask_shape)?;
        let valid_low = op.onnx("GreaterOrEqual", &[(&physical).into(), Input::I64(0)], &[])?;
        let valid_high = op.onnx("Less", &[(&physical).into(), (&length).into()], &[])?;
        let valid = op.onnx("And", &[(&valid_low).into(), (&valid_high).into()], &[])?;
        let updates = op.cast(&valid, DataType::Int64)?;
        let last = op.onnx("Sub", &[(&length).into(), Input::I64(1)], &[])?;
        let safe = op.onnx("Max", &[(&physical).into(), Input::I64(0)], &[])?;
        let safe = op.onnx("Min", &[(&safe).into(), (&last).into()], &[])?;
        // Add counts then nonzero is exact OR, including duplicate physical indices
        // and all-invalid rows. No O(selected_width * KV_length) comparison cube.
        let counts = op.onnx(
            "ScatterElements",
            &[(&empty).into(), (&safe).into(), (&updates).into()],
            &[
                ("axis", Attribute::Int(-1)),
                ("reduction", Attribute::String(b"add".to_vec())),
            ],
        )?;
        let visibility = op.onnx("Greater", &[(&counts).into(), Input::I64(0)], &[])?;
        let mask = op.onnx("Unsqueeze", &[(&visibility).into(), Input::Ints(&[1])], &[])?;
        let (context, cache) = if let Some(positions) = fixed_positions {
            if contiguous_context.is_none() {
                return Err(invalid("fixed sparse QSA requires contiguous counts"));
            }
            let (context, next) =
                self.forward_fixed(op, qkv, cache.declared()?, positions, &mask)?;
            (context, IndexedAttentionCache::Declared(next))
        } else {
            let mask = (!all_visible).then_some(&mask);
            let attrs = [
                ("is_causal", Attribute::Int(i64::from(all_visible))),
                (
                    "q_num_heads",
                    Attribute::Int(self.config.query_heads as i64),
                ),
                ("kv_num_heads", Attribute::Int(self.config.kv_heads as i64)),
                ("scale", Attribute::Float(self.config.attention_scale)),
            ];
            match cache {
                IndexedAttentionCache::Declared(past) => {
                    let (context, next, _) =
                        op.kv_causal_attention(&past, qkv, mask, &attrs, false, None)?;
                    (context, IndexedAttentionCache::Declared(next))
                }
                IndexedAttentionCache::Tensors([past_key, past_value]) => {
                    let (context, next, _) =
                        op.attention_with_past(qkv, [&past_key, &past_value], mask, &attrs, false)?;
                    (context, IndexedAttentionCache::Tensors(next))
                }
            }
        };
        Ok(IndexedAttentionResult {
            context,
            cache,
            physical_indices: physical,
            visibility,
            index: QsaIndexHistory {
                pool: indexed.pooled_keys,
                tail: indexed.tail,
            },
            indexer_raw_groups: indexed.raw_groups,
            indexer_raw_states: indexed.raw_states,
            query_counts: boundaries.query_counts,
            sequence_starts: boundaries.sequence_starts,
        })
    }
}
