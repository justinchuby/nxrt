//! Compact scores derive indices from logical tensor axes. Shape annotations
//! cannot prove that the length belongs to the version being read.
mod coordinates;
use super::*;
pub(in crate::state) use coordinates::{CoordinateSource, Coordinates, PositionRule, coordinates};

#[derive(Debug, Clone, Copy)]
pub(in crate::state) struct ScoreRule {
    pub term: ScoreTerm,
    pub visible: Option<ValueId>,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::state) enum ScoreTerm {
    /// Read this smaller Boolean or FP32 operand with the same key axis.
    Broadcast(ValueId),
    Linear(ValueId),
    Positions(ValueId, PositionRule),
    SameChunk(std::num::NonZeroU64),
}

impl ScoreRule {
    /// The independently bound mask or bias before any score arithmetic.
    pub(in crate::state) fn operand(self) -> Option<ValueId> {
        match self.term {
            ScoreTerm::Broadcast(input) => Some(input),
            _ => self.visible,
        }
    }
}

/// Expand may repeat leading axes, but cannot create new keys. The
/// original and expanded operands must *both* cover the live version.
/// A private zero/-inf selection also preserves Boolean visibility.
pub(in crate::state) fn broadcast(g: &Graph, mask: ValueId) -> Option<ScoreRule> {
    let mut id = mask;
    if let Some(input) = unexpand(g, id) {
        id = input;
    }
    if let Some((keep, zero)) = restricted(g, id) {
        let WeightRef::Inline(value) = immutable(g, zero)? else {
            return None;
        };
        if value.dtype != DataType::Float32
            || !value.dims.is_empty()
            || value.data.as_slice() != 0f32.to_le_bytes()
            || g.value(keep).tensor_shape()? != g.value(id).tensor_shape()?
        {
            return None;
        }
        id = unexpand(g, keep).unwrap_or(keep);
    }
    // Projections of integer padding are checked separately. No other
    // derived source can stand in for a public bias or visibility input.
    let src = g.value(id);
    (id != mask && (src.is_graph_input() || src.tensor_dtype()? == DataType::Bool)).then_some(
        ScoreRule {
            term: ScoreTerm::Broadcast(id),
            visible: None,
        },
    )
}

fn unexpand(g: &Graph, id: ValueId) -> Option<ValueId> {
    let dst = g.value(id);
    let expand = derived(g, id, "Expand", dst.tensor_dtype()?)?;
    let [Some(input), Some(target)] = expand.inputs() else {
        return None;
    };
    let WeightRef::Inline(shape) = immutable(g, *target)? else {
        return None;
    };
    let [rank] = shape.dims[..] else {
        return None;
    };
    let src = g.value(*input);
    let before = src.tensor_shape()?;
    let after = dst.tensor_shape()?;
    if !expand.attributes.is_empty()
        || src.tensor_dtype()? != dst.tensor_dtype()?
        || shape.dtype != DataType::Int64
        || !(1..=4).contains(&rank)
        || shape.data.len() != rank * 8
        || after.len() != rank.max(before.len())
    {
        return None;
    }
    let mut expected = kv_mask_axes(before, Dim::Static(1))?;
    let target = read_vec_le::<i64>(&shape.data).ok()?;
    for (axis, &extent) in expected[4 - rank..].iter_mut().zip(&target) {
        let n = usize::try_from(extent).ok()?;
        if n != 1 && *axis != Dim::Static(n) {
            if n == 0 || *axis != Dim::Static(1) {
                return None;
            }
            *axis = Dim::Static(n);
        }
    }
    (before.last() == after.last() && expected == kv_mask_axes(after, Dim::Static(1))?)
        .then_some(*input)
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
    let key = extent_source(g, limit)?;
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

fn quotient(g: &Graph, id: ValueId) -> Option<(ValueId, i64)> {
    let div = derived(g, id, "Div", DataType::Int64)?;
    let [Some(indices), Some(size)] = div.inputs() else {
        return None;
    };
    let WeightRef::Inline(t) = immutable(g, *size)? else {
        return None;
    };
    let width = i64::from_le_bytes(t.data.as_slice().try_into().ok()?);
    (div.attributes.is_empty() && t.dtype == DataType::Int64 && t.dims.is_empty() && width > 0)
        .then_some((*indices, width))
}

/// Prove Equal(k / C, q / C) with k = 0..L and q = L-U..L.
/// Both lengths must come from the actual operands of this reader.
pub(in crate::state) fn same_chunk(
    g: &Graph,
    mask: ValueId,
    state: KvSource,
    query: ValueId,
) -> Option<ScoreRule> {
    let (same, visible) = if let Some(and) = derived(g, mask, "And", DataType::Bool) {
        let [Some(keep), Some(same)] = and.inputs() else {
            return None;
        };
        if !and.attributes.is_empty() || g.value(*keep).tensor_dtype()? != DataType::Bool {
            return None;
        }
        (*same, Some(*keep))
    } else {
        (mask, None)
    };
    let equal = unsqueezed(g, same, DataType::Bool, &[0, 1])?;
    let compare = derived(g, equal, "Equal", DataType::Bool)?;
    let [Some(k), Some(q)] = compare.inputs() else {
        return None;
    };
    let (keys, size) = quotient(g, *k)?;
    let (queries, other) = quotient(g, *q)?;
    let (zero, total) = interval(g, keys)?;
    let (start, end) = interval(g, unsqueezed(g, queries, DataType::Int64, &[1])?)?;
    let sub = derived(g, start, "Sub", DataType::Int64)?;
    let [Some(length), Some(count)] = sub.inputs() else {
        return None;
    };
    if !compare.attributes.is_empty()
        || size != other
        || !fixed_prefix::scalar(g, zero, 0)
        || total != end
        || total != *length
        || !sub.attributes.is_empty()
        || extent_source(g, *count)? != query
    {
        return None;
    }
    key_length(g, total, state)?;
    Some(ScoreRule {
        term: ScoreTerm::SameChunk(std::num::NonZeroU64::new(size.try_into().ok()?)?),
        visible,
    })
}

fn restricted(g: &Graph, mask: ValueId) -> Option<(ValueId, ValueId)> {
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
