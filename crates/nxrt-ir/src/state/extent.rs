//! Recover a contiguous interval of axes from a rank-four attention operand.
//! The consumer must check the source value against the exact query or KV
//! version. Equal dimensions across layers or time steps do not suffice.
use super::*;
use crate::{WeightRef, try_resolve_axis};

pub(super) struct Extent {
    pub source: ValueId,
    pub start: usize,
    pub end: usize,
    shape: NodeId,
    gather: Option<NodeId>,
}

impl Extent {
    pub fn nodes(self) -> impl Iterator<Item = NodeId> {
        std::iter::once(self.shape).chain(self.gather)
    }
}

fn slice(g: &Graph, id: ValueId) -> Option<Extent> {
    let shape = derived_producer(g, id, "Shape", DataType::Int64)?;
    let n = g.node(shape);
    let [Some(source)] = n.inputs() else {
        return None;
    };
    if g.value(*source).tensor_shape()?.len() != 4
        || n.attributes
            .keys()
            .any(|k| !matches!(k.as_str(), "start" | "end"))
    {
        return None;
    }
    let bound = |name, default| match n.attr(name) {
        None => Some(default),
        Some(a) => match a.as_int()? {
            4 => Some(4),
            axis => try_resolve_axis(axis, 4),
        },
    };
    let start = bound("start", 0)?;
    let end = bound("end", 4)?;
    if start >= end {
        return None;
    }
    // Shape itself proves the vector width. Intermediate value_info may
    // omit it, but a contradictory annotation must still decline.
    if let Some(dims) = g.value(id).tensor_shape() {
        let [width] = dims.as_slice() else {
            return None;
        };
        if width.as_static().is_some_and(|w| w != end - start) {
            return None;
        }
    }
    Some(Extent {
        source: *source,
        start,
        end,
        shape,
        gather: None,
    })
}

// Scalar Gather supplies a Range limit. A single-element vector can feed
// Expand or Concat. Interchanging them would change the operator's rank.
fn gather(g: &Graph, id: ValueId, scalar: bool) -> Option<Extent> {
    let gather = derived_producer(g, id, "Gather", DataType::Int64)?;
    let n = g.node(gather);
    let [Some(data), Some(index)] = n.inputs() else {
        return None;
    };
    if n.attributes.len() > 1
        || (!n.attributes.is_empty() && !matches!(n.attr("axis")?.as_int()?, 0 | -1))
    {
        return None;
    }
    let WeightRef::Inline(t) = immutable(g, *index)? else {
        return None;
    };
    let dims: &[Dim] = match (scalar, t.dims.as_slice()) {
        (true, []) => &[],
        (false, [1]) => &[Dim::Static(1)],
        _ => return None,
    };
    if g.value(*index).tensor_dtype() != Some(t.dtype)
        || g.value(*index).tensor_shape()?.as_slice() != dims
        || g.value(id).tensor_shape()?.as_slice() != dims
    {
        return None;
    }
    let bytes = t.data.as_slice();
    let i = match t.dtype {
        DataType::Int64 => i64::from_le_bytes(bytes.try_into().ok()?),
        DataType::Int32 => i32::from_le_bytes(bytes.try_into().ok()?).into(),
        _ => return None,
    };
    let mut e = slice(g, *data)?;
    e.start += try_resolve_axis(i, e.end - e.start)?;
    e.end = e.start + 1;
    e.gather = Some(gather);
    Some(e)
}

pub(super) fn vector(g: &Graph, id: ValueId) -> Option<Extent> {
    if g.node(g.value(id).producer()?).op_type == "Shape" {
        slice(g, id)
    } else {
        gather(g, id, false)
    }
}

pub(super) fn scalar_length(g: &Graph, id: ValueId) -> Option<ValueId> {
    let e = gather(g, id, true)?;
    (e.start == 2).then_some(e.source)
}
