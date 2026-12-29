//! Recover a contiguous interval of axes from a rank-four attention operand.
//! The consumer must check the source value against the exact query or KV
//! version. Equal dimensions across layers or time steps do not suffice.
use super::*;
use crate::{WeightRef, try_resolve_axis};

/// A bound pair agrees on batch, heads and sequence length. Either
/// field proves those axes for this version, never its sibling's width.
pub(super) fn history_field(g: &Graph, source: ValueId, state: KvSource) -> bool {
    match state {
        KvSource::Tensors(pair) => {
            pair.contains(&source)
                || recognize::history_pair(g, pair, |_| {}).contains(&recognize::history_origin(
                    g,
                    source,
                    |_| {},
                ))
        }
        // Native admission independently validates both KVRead results.
        KvSource::Native(id) => g.value(source).producer().is_some_and(|producer| {
            let read = g.node(producer);
            read.domain() == DOMAIN
                && read.op_type == "KVRead"
                && read.inputs() == [Some(id)]
                && read.outputs().contains(&Some(source))
        }),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rank {
    Scalar,
    Vector,
}

impl Rank {
    fn singleton_shape(self) -> &'static [Dim] {
        match self {
            Self::Scalar => &[],
            Self::Vector => &[Dim::Static(1)],
        }
    }
}

pub(super) struct Extent {
    pub source: ValueId,
    pub start: usize,
    pub end: usize,
    shape: NodeId,
    gather: Option<NodeId>,
    view: Option<NodeId>,
    rank: Rank,
}

impl Extent {
    pub fn nodes(self) -> impl Iterator<Item = NodeId> {
        std::iter::once(self.shape)
            .chain(self.gather)
            .chain(self.view)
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
        view: None,
        rank: Rank::Vector,
    })
}

fn base(g: &Graph, id: ValueId) -> Option<Extent> {
    if g.node(g.value(id).producer()?).op_type == "Shape" {
        return slice(g, id);
    }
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
    let rank = match t.dims.as_slice() {
        [] => Rank::Scalar,
        [1] => Rank::Vector,
        _ => return None,
    };
    if g.value(*index).tensor_dtype() != Some(t.dtype)
        || g.value(*index).tensor_shape()?.as_slice() != rank.singleton_shape()
        || g.value(id).tensor_shape()?.as_slice() != rank.singleton_shape()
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
    e.rank = rank;
    Some(e)
}

/// Expand data can broadcast either a scalar or a vector. Prove at most
/// one rank change on a single extent. The only axis of a singleton
/// vector is both 0 and -1, independent of the live dimension value.
pub(super) fn resolve(g: &Graph, id: ValueId) -> Option<Extent> {
    let op = &g.node(g.value(id).producer()?).op_type;
    let (from, to) = match op.as_str() {
        "Squeeze" => (Rank::Vector, Rank::Scalar),
        "Unsqueeze" => (Rank::Scalar, Rank::Vector),
        _ => return base(g, id),
    };
    let view = derived_producer(g, id, op, DataType::Int64)?;
    let n = g.node(view);
    let [Some(data), Some(axes)] = n.inputs() else {
        return None;
    };
    let WeightRef::Inline(t) = immutable(g, *axes)? else {
        return None;
    };
    if !n.attributes.is_empty()
        || t.dtype != DataType::Int64
        || t.dims != [1]
        || g.value(*axes).tensor_dtype() != Some(t.dtype)
        || g.value(*axes).tensor_shape()?.as_slice() != [Dim::Static(1)]
        || !matches!(
            i64::from_le_bytes(t.data.as_slice().try_into().ok()?),
            0 | -1
        )
        || g.value(id)
            .tensor_shape()
            .is_some_and(|shape| shape.as_slice() != to.singleton_shape())
    {
        return None;
    }
    let mut e = base(g, *data)?;
    if e.rank != from || e.end != e.start + 1 {
        return None;
    }
    e.rank = to;
    e.view = Some(view);
    Some(e)
}

/// Expand targets and Concat operands always require vectors.
pub(super) fn vector(g: &Graph, id: ValueId) -> Option<Extent> {
    let e = resolve(g, id)?;
    (e.rank == Rank::Vector).then_some(e)
}

pub(super) fn scalar_length(g: &Graph, id: ValueId) -> Option<ValueId> {
    let e = resolve(g, id)?;
    (e.rank == Rank::Scalar && e.start == 2).then_some(e.source)
}
