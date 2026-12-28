//! Compact scores derive indices from logical tensor axes. Shape annotations
//! cannot prove that the length belongs to the version being read.
mod broadcast;
mod coordinates;
use super::*;
pub(in crate::state) use broadcast::{BroadcastTarget, broadcast};
pub(in crate::state) use coordinates::{CoordinateSource, Coordinates, PositionRule, coordinates};

#[derive(Debug, Clone, Copy)]
pub(in crate::state) struct ScoreRule {
    pub term: ScoreTerm,
    pub visible: Option<ValueId>,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::state) enum ScoreTerm {
    /// Read the Boolean or FP32 source before a proven broadcast.
    Broadcast(ValueId, BroadcastTarget),
    Linear(ValueId),
    Positions(ValueId, PositionRule),
    SameChunk(std::num::NonZeroU64),
    BidirectionalPrefix(u64),
}

impl ScoreRule {
    /// The independently bound mask or bias before any score arithmetic.
    pub(in crate::state) fn operand(self) -> Option<ValueId> {
        match self.term {
            ScoreTerm::Broadcast(input, _) => Some(input),
            _ => self.visible,
        }
    }
}

/// Only negative infinity excludes a key. A finite sentinel contributes
/// to the softmax, including when every key takes the false branch.
pub(in crate::state) fn per_key(g: &Graph, mask: ValueId, state: KvSource) -> Option<ScoreRule> {
    let Some(_) = node(g, mask, "Where") else {
        return Some(ScoreRule {
            term: ScoreTerm::Linear(linear(g, mask, state)?),
            visible: None,
        });
    };
    let (keep, bias) = restricted(g, mask)?;
    let scale = linear(g, bias, state)?;
    // The key axes are checked independently against the observed version.
    // Only the slope count can widen the visibility's other axes.
    let [batch, heads, rows, _] = kv_mask_axes(g.value(keep).tensor_shape()?, Dim::Static(1))?;
    let slopes = g.value(bias).tensor_shape()?[1];
    let h = if slopes.as_static() == Some(1) {
        heads
    } else {
        slopes
    };
    let [b, qh, u, _] = g.value(mask).tensor_shape()?[..] else {
        return None;
    };
    ([b, qh, u] == [batch, h, rows]).then_some(ScoreRule {
        term: ScoreTerm::Linear(scale),
        visible: Some(keep),
    })
}

/// Prove [1,H,1,L] from a broadcast parameter and Range(0,L,1).
/// Return the parameter ID so a row provider can opt into this exact rule.
/// The tensor fallback retains the arithmetic and original parameter.
fn linear(g: &Graph, mask: ValueId, state: KvSource) -> Option<ValueId> {
    let mul = node(g, mask, "Mul")?;
    let [Some(indices), Some(scale)] = mul.inputs() else {
        return None;
    };
    let [1, h, 1, 1] = *parameter_dims(g, *scale)? else {
        return None;
    };
    let [Dim::Static(1), Dim::Static(heads), Dim::Static(1), _] = g.value(mask).tensor_shape()?[..]
    else {
        return None;
    };
    if !mul.attributes.is_empty() || h == 0 || h != heads {
        return None;
    }
    let cast = node(g, *indices, "Cast")?;
    let [Some(raw)] = cast.inputs() else {
        return None;
    };
    if cast.attributes.len() != 1
        || cast.attr("to")?.as_int()? != i64::from(DataType::Float32.to_onnx())
    {
        return None;
    }
    let (start, limit) = interval(g, *raw)?;
    if !fixed_prefix::scalar(g, start, 0) {
        return None;
    }
    key_length(g, limit, state)?;
    Some(*scale)
}

fn derived<'a>(g: &'a Graph, id: ValueId, name: &str, dtype: DataType) -> Option<&'a Node> {
    let v = g.value(id);
    if v.is_graph_input() || g.is_initializer(id) || v.tensor_dtype() != Some(dtype) {
        return None;
    }
    Some(g.node(producer(g, id, name).ok()?))
}

fn interval(g: &Graph, id: ValueId) -> Option<(ValueId, ValueId)> {
    let range = derived(g, id, "Range", DataType::Int64)?;
    let [Some(start), Some(limit), Some(step)] = range.inputs() else {
        return None;
    };
    (range.attributes.is_empty() && fixed_prefix::scalar(g, *step, 1)).then_some((*start, *limit))
}

fn extent_source(g: &Graph, limit: ValueId) -> Option<ValueId> {
    let squeeze = derived(g, limit, "Squeeze", DataType::Int64)?;
    let [Some(extent), Some(axis)] = squeeze.inputs() else {
        return None;
    };
    let WeightRef::Inline(axis) = immutable(g, *axis)? else {
        return None;
    };
    if !squeeze.attributes.is_empty()
        || axis.dtype != DataType::Int64
        || axis.dims != [1]
        || axis.data.as_slice() != 0i64.to_le_bytes()
    {
        return None;
    }
    let shape = derived(g, *extent, "Shape", DataType::Int64)?;
    let [Some(key)] = shape.inputs() else {
        return None;
    };
    if shape.attributes.len() != 2
        || shape.attr("start")?.as_int()? != 2
        || shape.attr("end")?.as_int()? != 3
    {
        return None;
    }
    Some(*key)
}

fn key_length(g: &Graph, limit: ValueId, state: KvSource) -> Option<()> {
    observed_key(g, extent_source(g, limit)?, state)
}

fn observed_key(g: &Graph, key: ValueId, state: KvSource) -> Option<()> {
    match state {
        KvSource::Native(id) => {
            // Native admission independently validates every KVRead.
            let read = g.node(g.value(key).producer()?);
            (read.domain() == DOMAIN
                && read.op_type == "KVRead"
                && read.inputs() == [Some(id)]
                && read.outputs().first() == Some(&Some(key)))
            .then_some(())
        }
        KvSource::Tensors([k, _]) if k == key => Some(()),
        KvSource::Tensors([k, _]) => {
            let alias = node(g, key, "Identity")?;
            (alias.attributes.is_empty() && alias.inputs() == [Some(k)]).then_some(())
        }
    }
}

fn unsqueezed(g: &Graph, id: ValueId, dtype: DataType, axes: &[i64]) -> Option<ValueId> {
    let node = derived(g, id, "Unsqueeze", dtype)?;
    let [Some(x), Some(axis)] = node.inputs() else {
        return None;
    };
    let WeightRef::Inline(t) = immutable(g, *axis)? else {
        return None;
    };
    (node.attributes.is_empty()
        && t.dtype == DataType::Int64
        && t.dims == [axes.len()]
        && t.data.len() == std::mem::size_of_val(axes)
        && read_vec_le::<i64>(&t.data).ok()? == axes)
        .then_some(*x)
}

fn binary(g: &Graph, id: ValueId, op: &str, dtype: DataType) -> Option<(ValueId, ValueId)> {
    let node = derived(g, id, op, dtype)?;
    let [Some(a), Some(b)] = node.inputs() else {
        return None;
    };
    node.attributes.is_empty().then_some((*a, *b))
}

fn constant(g: &Graph, id: ValueId) -> Option<i64> {
    let WeightRef::Inline(t) = immutable(g, id)? else {
        return None;
    };
    (t.dtype == DataType::Int64 && t.dims.is_empty()).then_some(())?;
    Some(i64::from_le_bytes(t.data.as_slice().try_into().ok()?))
}

/// Both predicates must use k = 0..L and q = L-U..L from this reader.
/// A numerically equal length or a different axis is insufficient.
pub(in crate::state) fn index_predicate(
    g: &Graph,
    mask: ValueId,
    state: KvSource,
    query: ValueId,
) -> Option<ScoreRule> {
    let term = |predicate| {
        let test = unsqueezed(g, predicate, DataType::Bool, &[0, 1])?;
        if let Some((a, b)) = binary(g, test, "Equal", DataType::Bool) {
            let (x, size) = binary(g, a, "Div", DataType::Int64)?;
            let (y, other) = binary(g, b, "Div", DataType::Int64)?;
            let width = constant(g, size)?;
            if width != constant(g, other)? {
                return None;
            }
            trailing_indices(g, x, y, state, query)
                .or_else(|| trailing_indices(g, y, x, state, query))?;
            return Some(ScoreTerm::SameChunk(std::num::NonZeroU64::new(
                width.try_into().ok()?,
            )?));
        }

        // k < P or k <= q. Neither comparison is commutative, but Or is.
        let (a, b) = binary(g, test, "Or", DataType::Bool)?;
        [(a, b), (b, a)].into_iter().find_map(|(prefix, causal)| {
            let (keys, length) = binary(g, prefix, "Less", DataType::Bool)?;
            let (other, queries) = binary(g, causal, "LessOrEqual", DataType::Bool)?;
            if keys != other {
                return None;
            }
            trailing_indices(g, keys, queries, state, query)?;
            Some(ScoreTerm::BidirectionalPrefix(
                constant(g, length)?.try_into().ok()?,
            ))
        })
    };
    if let Some((a, b)) = binary(g, mask, "And", DataType::Bool) {
        return [(a, b), (b, a)].into_iter().find_map(|(keep, predicate)| {
            (g.value(keep).tensor_dtype()? == DataType::Bool).then_some(())?;
            Some(ScoreRule {
                term: term(predicate)?,
                visible: Some(keep),
            })
        });
    }
    Some(ScoreRule {
        term: term(mask)?,
        visible: None,
    })
}

fn trailing_indices(
    g: &Graph,
    keys: ValueId,
    queries: ValueId,
    state: KvSource,
    query: ValueId,
) -> Option<()> {
    let (zero, total) = interval(g, keys)?;
    let (start, end) = interval(g, unsqueezed(g, queries, DataType::Int64, &[1])?)?;
    let (length, count) = binary(g, start, "Sub", DataType::Int64)?;
    if !fixed_prefix::scalar(g, zero, 0)
        || total != end
        || total != length
        || extent_source(g, count)? != query
    {
        return None;
    }
    key_length(g, total, state)
}

pub(in crate::state) fn is_zero(g: &Graph, id: ValueId) -> bool {
    matches!(immutable(g, id), Some(WeightRef::Inline(value))
        if value.dtype == DataType::Float32 && value.dims.is_empty()
            && value.data.as_slice() == 0f32.to_le_bytes())
}

pub(in crate::state) fn restricted(g: &Graph, mask: ValueId) -> Option<(ValueId, ValueId)> {
    let select = node(g, mask, "Where")?;
    let [Some(keep), Some(bias), Some(hidden)] = select.inputs() else {
        return None;
    };
    let WeightRef::Inline(neg) = immutable(g, *hidden)? else {
        return None;
    };
    if !select.attributes.is_empty()
        || neg.dtype != DataType::Float32
        || !neg.dims.is_empty()
        || neg.data.as_slice() != f32::NEG_INFINITY.to_le_bytes()
        || g.value(*keep).tensor_dtype()? != DataType::Bool
    {
        return None;
    }
    Some((*keep, *bias))
}
