//! Prove a broadcast from the graph. A singleton key by itself never
//! authorizes reading a longer history.
use super::*;

#[derive(Debug, Clone, Copy)]
pub(in crate::state) enum BroadcastTarget {
    PreserveKeys,
    RepeatKey,
    /// [batch, query heads, queries, live keys] from this exact read.
    LiveGrid {
        expanded: ValueId,
        shape: [Dim; 4],
    },
}

impl BroadcastTarget {
    pub(in crate::state) fn repeats_keys(self) -> bool {
        !matches!(self, Self::PreserveKeys)
    }
}

/// A private zero/-inf selection preserves Boolean visibility. Its
/// alternatives are scalars, so its input and output axes must agree.
pub(in crate::state) fn broadcast(
    g: &Graph,
    mask: ValueId,
    query: ValueId,
    state: KvSource,
) -> Option<ScoreRule> {
    let outer = unexpand(g, mask, query, state);
    let (mut id, mut target) = outer.unwrap_or((mask, BroadcastTarget::PreserveKeys));
    if let Some((keep, zero)) = restricted(g, id) {
        let WeightRef::Inline(value) = immutable(g, zero)? else {
            return None;
        };
        if value.dtype != DataType::Float32
            || !value.dims.is_empty()
            || value.data.as_slice() != 0f32.to_le_bytes()
            || g.value(keep).tensor_shape()?.len() != g.value(id).tensor_shape()?.len()
        {
            return None;
        }
        let inner = unexpand(g, keep, query, state);
        // Anonymous dimensions can acquire different symbols on reload.
        // For a live grid the plan checks each declaration independently.
        if !matches!(inner, Some((_, BroadcastTarget::LiveGrid { .. })))
            && g.value(keep).tensor_shape()? != g.value(id).tensor_shape()?
        {
            return None;
        }
        id = keep;
        if let Some((input, inner)) = inner {
            // Two literal, key-preserving broadcasts compose. A second
            // expansion must not hide an unchecked intermediate grid.
            if outer.is_some() && (inner.repeats_keys() || target.repeats_keys()) {
                return None;
            }
            id = input;
            target = inner;
        }
    }
    let src = g.value(id);
    (id != mask && (src.is_graph_input() || src.tensor_dtype()? == DataType::Bool)).then_some(
        ScoreRule {
            term: ScoreTerm::Broadcast(id, target),
            visible: None,
        },
    )
}

fn unexpand(
    g: &Graph,
    id: ValueId,
    query: ValueId,
    state: KvSource,
) -> Option<(ValueId, BroadcastTarget)> {
    let dst = g.value(id);
    let expand = derived(g, id, "Expand", dst.tensor_dtype()?)?;
    let [Some(input), Some(target)] = expand.inputs() else {
        return None;
    };
    let src = g.value(*input);
    let before = src.tensor_shape()?;
    let after = dst.tensor_shape()?;
    if !expand.attributes.is_empty() || src.tensor_dtype()? != dst.tensor_dtype()? {
        return None;
    }
    let mut expected = kv_mask_axes(before, Dim::Static(1))?;
    if after.len() == 4 && live_grid(g, *target, query, state).is_some() {
        // The plan binds all four output axes to this reader, even when
        // an output annotation claims that a non-unit axis is one.
        return Some((
            *input,
            BroadcastTarget::LiveGrid {
                expanded: id,
                shape: after.as_slice().try_into().ok()?,
            },
        ));
    }
    let WeightRef::Inline(shape) = immutable(g, *target)? else {
        return None;
    };
    let [rank] = shape.dims[..] else {
        return None;
    };
    if shape.dtype != DataType::Int64
        || !(1..=4).contains(&rank)
        || shape.data.len() != rank * 8
        || after.len() != rank.max(before.len())
    {
        return None;
    }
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
    let target = if before.last() == after.last() {
        BroadcastTarget::PreserveKeys
    } else {
        BroadcastTarget::RepeatKey
    };
    (expected == kv_mask_axes(after, Dim::Static(1))?).then_some((*input, target))
}

/// Accept a partition of Shape(Q)[0..3] followed by Shape(K)[2..3].
/// A matching annotation or a same-sized sibling is insufficient.
fn live_grid(g: &Graph, id: ValueId, query: ValueId, state: KvSource) -> Option<()> {
    let concat = derived(g, id, "Concat", DataType::Int64)?;
    if concat.attributes.len() != 1
        || !matches!(concat.attr("axis")?.as_int()?, 0 | -1)
        || !(2..=4).contains(&concat.inputs().len())
    {
        return None;
    }
    let (keys, leading) = concat.inputs().split_last()?;
    let slice = |id| {
        let shape = derived(g, id, "Shape", DataType::Int64)?;
        let [Some(src)] = shape.inputs() else {
            return None;
        };
        let start = match shape.attr("start") {
            Some(attr) => attr.as_int()?,
            None => 0,
        };
        if shape.attributes.len() != 1 + usize::from(shape.attr("start").is_some()) {
            return None;
        }
        Some((*src, start, shape.attr("end")?.as_int()?))
    };
    let mut next = 0;
    for piece in leading {
        let (src, start, end) = slice((*piece)?)?;
        if src != query || start != next || end <= start || end > 3 {
            return None;
        }
        next = end;
    }
    let (key, 2, 3) = slice((*keys)?)? else {
        return None;
    };
    (next == 3).then_some(())?;
    observed_key(g, key, state)
}
