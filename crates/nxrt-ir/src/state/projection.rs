//! A rank-four annotation alone cannot prove the length of an internal
//! projection. Follow shape-preserving axes to a concrete public input.
//! This proof grants no permission to remove or execute the producer.
mod hidden;
mod rotary;
mod score;
use super::*;
use crate::{WeightRef, gemm::linear_trans_b, read_vec_le};
pub(super) use hidden::Origins;
pub(super) use score::{
    BroadcastTarget, CoordinateSource, Coordinates, ScoreRule, ScoreTerm, broadcast, coordinates,
    index_predicate, is_zero, per_key, restricted,
};
use std::sync::Arc;

// None means only the geometry is known. A proven prefix also names
// every additional public [B,T,...] input that must agree on T.
// Most layers reuse the same position input. Share the proof across
// projections, residuals and hidden nodes until a new feed appears.
type Prefix = Option<Arc<Vec<String>>>;

fn combine(left: Prefix, right: &Prefix) -> Prefix {
    let mut feeds = left?;
    let extra = right.as_ref()?;
    if feeds.is_empty() {
        return Some(extra.clone());
    }
    if !Arc::ptr_eq(&feeds, extra) {
        for name in extra.iter() {
            if !feeds.contains(name) {
                Arc::make_mut(&mut feeds).push(name.clone());
            }
        }
    }
    Some(feeds)
}

#[derive(Debug, Clone)]
pub(super) enum Projection {
    Gather {
        input: String,
        dtype: DataType,
        shape: Vec<Dim>,
    },
    Row {
        input: String,
        prefix: Prefix,
    },
    Linear {
        input: String,
        shape: [Dim; 3],
        prefix: Prefix,
    },
    Indices {
        input: String,
        prefix: Prefix,
        dtype: DataType,
        shape: [Dim; 2],
    },
    Padding {
        input: String,
        dtype: DataType,
        shape: [Dim; 2],
    },
}

impl Projection {
    pub(super) fn output_dtype(&self) -> DataType {
        match self {
            Self::Padding { .. } => DataType::Bool,
            _ => DataType::Float32,
        }
    }

    /// Geometry alone does not prove prefix independence. Every data edge
    /// must preserve prefixes or come from an immutable parameter.
    pub(super) fn prefix_feeds(&self) -> Option<(KvRowFeed<'_>, &[String])> {
        let (name, axis, prefix) = match self {
            Self::Row { input, prefix } => (input, 2, prefix),
            Self::Linear { input, prefix, .. } | Self::Indices { input, prefix, .. } => {
                (input, 1, prefix)
            }
            Self::Padding { .. } | Self::Gather { .. } => return None,
        };
        Some((KvRowFeed { name, axis }, prefix.as_ref()?.as_slice()))
    }

    /// The original public binding determines the projected batch and time.
    pub(super) fn binding<'a>(&'a self, row: &'a [Dim; 4]) -> (&'a str, DataType, &'a [Dim]) {
        match self {
            Self::Gather {
                input,
                dtype,
                shape,
            } => (input, *dtype, shape),
            Self::Row { input, .. } => (input, DataType::Float32, row),
            Self::Linear { input, shape, .. } => (input, DataType::Float32, shape),
            Self::Indices {
                input,
                dtype,
                shape,
                ..
            }
            | Self::Padding {
                input,
                dtype,
                shape,
            } => (input, *dtype, shape),
        }
    }
}

/// A public [B,L] validity matrix can add two broadcast axes. Keep the
/// Cast and Unsqueeze in the tensor stage. Their output size depends only
/// on the public binding, never on a query or an annotated internal length.
pub(super) fn padding(g: &Graph, id: ValueId, shape: [Dim; 4]) -> Option<Projection> {
    let output = g.value(id);
    if output.tensor_dtype()? != DataType::Bool || output.tensor_shape()?.len() != 4 {
        return None;
    }
    let [b, Dim::Static(1), Dim::Static(1), l] = shape else {
        return None;
    };
    let matrix = unsqueezed(g, id, DataType::Bool, 4, &[1, 2])?;
    let matrix_value = g.value(matrix);
    if matrix_value.tensor_dtype()? != DataType::Bool
        || matrix_value.tensor_shape()?.as_slice() != [b, l]
        || g.is_initializer(matrix)
    {
        return None;
    }
    let feed = if matrix_value.is_graph_input() {
        matrix
    } else {
        let cast = g.node(producer(g, matrix, "Cast").ok()?);
        let [Some(feed)] = cast.inputs() else {
            return None;
        };
        if cast.attributes.len() != 1
            || cast.attr("to")?.as_int()? != i64::from(DataType::Bool.to_onnx())
        {
            return None;
        }
        *feed
    };
    let input = g.value(feed);
    let dtype = input.tensor_dtype()?;
    (input.is_graph_input()
        && input.producer().is_none()
        && !g.is_initializer(feed)
        && matches!(dtype, DataType::Int32 | DataType::Int64 | DataType::Bool)
        && input.tensor_shape()?.as_slice() == [b, l])
    .then_some(Projection::Padding {
        input: input.name.clone()?,
        dtype,
        shape: [b, l],
    })
}

fn node<'a>(g: &'a Graph, id: ValueId, op: &str) -> Option<&'a Node> {
    let value = g.value(id);
    if value.is_graph_input()
        || g.is_initializer(id)
        || value.tensor_dtype() != Some(DataType::Float32)
    {
        return None;
    }
    let n = g.node(value.producer()?);
    (n.op_type == op && standard_output(n, id)).then_some(n)
}

/// A widening Cast keeps every axis. Check both declarations and the
/// actual operator. This proves shape only, never permission to fold data.
fn widened_input(g: &Graph, id: ValueId) -> Option<ValueId> {
    let cast = node(g, id, "Cast")?;
    let [Some(src)] = cast.inputs() else {
        return None;
    };
    if cast.attributes.len() != 1
        || cast.attr("to")?.as_int()? != i64::from(DataType::Float32.to_onnx())
    {
        return None;
    }
    let x = g.value(*src);
    (matches!(
        x.tensor_dtype(),
        Some(DataType::Float16 | DataType::BFloat16)
    ) && x.tensor_shape()? == g.value(id).tensor_shape()?)
    .then_some(*src)
}

/// Dimensions of an immutable operand as consumed by FP32 arithmetic.
fn parameter_dims(g: &Graph, id: ValueId) -> Option<&[usize]> {
    if let Some(w) = immutable(g, id) {
        return (w.dtype() == DataType::Float32).then_some(w.dims());
    }
    let src = widened_input(g, id)?;
    let w = immutable(g, src)?;
    let x = g.value(src);
    let shape = x.tensor_shape()?;
    (x.tensor_dtype() == Some(w.dtype())
        && shape.len() == w.dims().len()
        && shape
            .iter()
            .zip(w.dims())
            .all(|(axis, &d)| axis.as_static() == Some(d)))
    .then_some(w.dims())
}

/// Prove geometry, never ownership of computation. An immutable FP32
/// bias may broadcast *to* a public row but cannot expand any of its axes.
/// In particular a symbolic time axis cannot borrow a fixed bias length.
pub(super) fn prove(
    g: &Graph,
    id: ValueId,
    shape: [Dim; 4],
    origins: &mut Origins,
) -> Option<Projection> {
    let mut prefix = Some(Arc::default());
    let row = rotary::input(g, id, shape, rotary::Layout::HeadMajor, &mut prefix)?;
    if row != id && g.value(row).is_graph_input() {
        let x = g.value(row);
        if x.producer().is_some() || g.is_initializer(row) {
            return None;
        }
        return Some(Projection::Row {
            input: x.name.clone()?,
            prefix,
        });
    }
    if let Some(gather) = node(g, row, "Gather") {
        return gather_projection(g, gather, shape);
    }
    if let Some(add) = node(g, row, "Add") {
        let [Some(a), Some(b)] = add.inputs() else {
            return None;
        };
        if !add.attributes.is_empty() {
            return None;
        }
        let (feed, bias) = if let Some(w) = immutable(g, *b) {
            (*a, w)
        } else {
            (*b, immutable(g, *a)?)
        };
        let x = g.value(feed);
        if !x.is_graph_input()
            || x.producer().is_some()
            || g.is_initializer(feed)
            || x.tensor_dtype() != Some(DataType::Float32)
            || x.tensor_shape()?.as_slice() != shape
            || bias.dtype() != DataType::Float32
            || !broadcasts_to_row(bias.dims(), shape)
        {
            return None;
        }
        return Some(Projection::Row {
            input: x.name.clone()?,
            prefix,
        });
    }
    linear(g, row, id, shape, origins, prefix)
}

// Gather replaces one table dimension with all index dimensions. Prove
// that exact geometry from the immutable table and the public index feed.
// The actual Gather still runs and checks index values. This grants no
// prefix, row-selection or aliasing privileges.
fn gather_projection(g: &Graph, gather: &Node, shape: [Dim; 4]) -> Option<Projection> {
    let [Some(table), Some(index)] = gather.inputs() else {
        return None;
    };
    let dims = parameter_dims(g, *table)?;
    let rank = i64::try_from(dims.len()).ok()?;
    let axis = match gather.attributes.len() {
        0 => 0,
        1 => gather.attr("axis")?.as_int()?,
        _ => return None,
    };
    if !(-rank..rank).contains(&axis) {
        return None;
    }
    let axis = usize::try_from(axis.rem_euclid(rank)).ok()?;
    let feed = g.value(*index);
    let dtype = feed.tensor_dtype()?;
    if !feed.is_graph_input()
        || g.is_initializer(*index)
        || feed.producer().is_some()
        || !matches!(dtype, DataType::Int32 | DataType::Int64)
    {
        return None;
    }
    let indices = feed.tensor_shape()?;
    let geometry = dims[..axis]
        .iter()
        .copied()
        .map(Dim::Static)
        .chain(indices.iter().copied())
        .chain(dims[axis + 1..].iter().copied().map(Dim::Static));
    if !geometry.eq(shape) {
        return None;
    }
    Some(Projection::Gather {
        input: feed.name.clone()?,
        dtype,
        shape: indices.clone(),
    })
}

fn broadcasts_to_row(bias: &[usize], shape: [Dim; 4]) -> bool {
    bias.len() <= shape.len()
        && bias
            .iter()
            .rev()
            .zip(shape.into_iter().rev())
            .all(|(&d, axis)| d == 1 || axis.as_static() == Some(d))
}

fn swap_time_and_heads(g: &Graph, id: ValueId) -> Option<ValueId> {
    let transpose = node(g, id, "Transpose")?;
    let [Some(input)] = transpose.inputs() else {
        return None;
    };
    (transpose.attributes.len() == 1 && transpose.attr("perm")?.as_ints()? == [0, 2, 1, 3])
        .then_some(*input)
}

/// Only literal zero-copy axes preserve batch and time. Reject inferred
/// dimensions even if the sample input happens to have the right size.
fn reshape(g: &Graph, id: ValueId, rank: usize) -> Option<(ValueId, Vec<i64>)> {
    let reshape = node(g, id, "Reshape")?;
    let [Some(z), Some(dims)] = reshape.inputs() else {
        return None;
    };
    if !reshape
        .attributes
        .iter()
        .all(|(key, a)| key == "allowzero" && a.as_int() == Some(0))
    {
        return None;
    }
    let WeightRef::Inline(dims) = immutable(g, *dims)? else {
        return None;
    };
    if dims.dtype != DataType::Int64 || dims.dims != [rank] || dims.data.len() != rank * 8 {
        return None;
    }
    Some((*z, read_vec_le::<i64>(&dims.data).ok()?))
}

/// Prove [B,T,I] x W -> [B,T,N] with a constant matrix. An immutable
/// channel bias cannot change batch or time. Keep the original Gemm intact.
fn gemm_input(g: &Graph, linear: ValueId, n: usize) -> Option<(ValueId, [Dim; 3])> {
    let gemm = node(g, linear, "Gemm")?;
    let transposed = linear_trans_b(g, gemm)?;
    if let Some(c) = gemm.inputs().get(2).copied().flatten()
        && parameter_dims(g, c)? != [n]
    {
        return None;
    }
    let [Some(input), Some(w), ..] = gemm.inputs() else {
        return None;
    };
    let dims = parameter_dims(g, *w)?;
    let x = g.value(*input);
    let [b, t, i] = x.tensor_shape()?[..] else {
        return None;
    };
    let features = i.as_static()?;
    let expected = if transposed {
        [n, features]
    } else {
        [features, n]
    };
    if x.tensor_dtype() != Some(DataType::Float32)
        || g.is_initializer(*input)
        || features == 0
        || dims != expected
    {
        return None;
    }
    Some((*input, [b, t, i]))
}

/// Prove [B,T,I] x W -> [B,T,H*D] -> [B,T,H,D] -> [B,H,T,D].
fn linear(
    g: &Graph,
    row: ValueId,
    id: ValueId,
    shape: [Dim; 4],
    origins: &mut Origins,
    mut prefix: Prefix,
) -> Option<Projection> {
    let split = swap_time_and_heads(g, row)?;
    // A feature slice may already have the final [B,T,H,D] shape.
    // In that case the builder elides both inverse reshapes.
    if let Some(slice) = node(g, split, "Slice") {
        let [b, h, t, d] = shape;
        if g.value(split).tensor_shape()?.as_slice() != [b, t, h, d] {
            return None;
        }
        let width = h.as_static()?.checked_mul(d.as_static()?)?;
        let packed = hidden::grouped_features(g, slice, [b, t], width)?;
        let root = origins.resolve(g, packed)?;
        return origin_binding(g, origins, id, root, prefix);
    }
    let (z, dims) = reshape(g, split, 4)?;
    let [0, 0, h, d] = dims[..] else {
        return None;
    };
    let (h, d) = (usize::try_from(h).ok()?, usize::try_from(d).ok()?);
    let n = h.checked_mul(d)?;
    if n == 0 {
        return None;
    }
    // Signed and zero source scales can introduce a unary negation or
    // a scalar product before the head split. Neither changes any axis.
    let z = if let Some(neg) = node(g, z, "Neg") {
        let [Some(input)] = neg.inputs() else {
            return None;
        };
        if !neg.attributes.is_empty() {
            return None;
        }
        *input
    } else if let Some(mul) = node(g, z, "Mul") {
        let [Some(input), Some(factor)] = mul.inputs() else {
            return None;
        };
        let w = immutable(g, *factor)?;
        if !mul.attributes.is_empty() || w.dtype() != DataType::Float32 || !w.dims().is_empty() {
            return None;
        }
        *input
    } else {
        z
    };
    let z = rotary::input(g, z, shape, rotary::Layout::Packed, &mut prefix)?;
    let linear = if let Some(add) = node(g, z, "Add") {
        let [Some(y), Some(bias)] = add.inputs() else {
            return None;
        };
        if !add.attributes.is_empty() || parameter_dims(g, *bias)? != [n] {
            return None;
        }
        *y
    } else {
        z
    };
    // Fused projections can slice and clip the feature axis before the
    // head split. Check all data paths to the original feed.
    let [b, heads, t, width] = shape;
    if [heads, width] != [Dim::Static(h), Dim::Static(d)] {
        return None;
    }
    let root = if let Some((input, [batch, time, _])) = gemm_input(g, linear, n) {
        if [batch, time] != [b, t] {
            return None;
        }
        origins.resolve(g, input)?
    } else {
        if g.value(linear).tensor_shape()?.as_slice() != [b, t, Dim::Static(n)] {
            return None;
        }
        origins.resolve(g, linear)?
    };
    origin_binding(g, origins, id, root, prefix)
}

fn origin_binding(
    g: &Graph,
    origins: &mut Origins,
    id: ValueId,
    origin: hidden::Origin,
    prefix: Prefix,
) -> Option<Projection> {
    let root = origin.feed;
    let prefix = combine(origin.prefix, &prefix);
    let x = g.value(root);
    origins.projected.insert(
        id,
        hidden::Origin {
            feed: root,
            prefix: prefix.clone(),
        },
    );
    let input = x.name.clone()?;
    match x.tensor_shape()?[..] {
        [batch, time] => Some(Projection::Indices {
            input,
            prefix,
            dtype: x.tensor_dtype()?,
            shape: [batch, time],
        }),
        [batch, time, width] => Some(Projection::Linear {
            input,
            shape: [batch, time, width],
            prefix,
        }),
        _ => None,
    }
}

#[test]
fn bias_cannot_introduce_or_expand_rows() {
    let shape = [
        Dim::Static(1),
        Dim::Static(2),
        Dim::Symbolic(crate::SymbolId(7)),
        Dim::Static(4),
    ];
    for valid in [&[][..], &[4], &[2, 1, 4], &[1, 2, 1, 1]] {
        assert!(broadcasts_to_row(valid, shape));
    }
    for invalid in [&[2, 4][..], &[3], &[2, 2, 1, 4], &[1, 1, 2, 1, 4]] {
        assert!(!broadcasts_to_row(invalid, shape));
    }
    assert!(!broadcasts_to_row(
        &[2, 4],
        [
            Dim::Static(1),
            Dim::Static(2),
            Dim::Static(1),
            Dim::Static(4)
        ]
    ));
}

#[test]
fn gemm_bias_must_be_an_immutable_channel_vector() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let dt = DataType::Float32;
    let x = g.create_value(dt, crate::static_shape([1, 1, 2]));
    g.add_input(x);
    let w = g.create_value(dt, crate::static_shape([2, 3]));
    g.set_initializer(
        w,
        WeightRef::Unresolved {
            dtype: dt,
            dims: vec![2, 3],
        },
    );
    for (dims, accepted) in [(vec![3], true), (vec![2, 3], false), (vec![4], false)] {
        let c = g.create_value(dt, dims.iter().copied().map(Dim::Static).collect());
        g.set_initializer(c, WeightRef::Unresolved { dtype: dt, dims });
        let y = g.create_value(dt, crate::static_shape([1, 1, 3]));
        g.insert_node(Node::new(
            NodeId(0),
            "Gemm",
            vec![Some(x), Some(w), Some(c)],
            vec![y],
        ));
        assert_eq!(gemm_input(&g, y, 3).is_some(), accepted);
        g.add_input(c);
        assert!(gemm_input(&g, y, 3).is_none());
    }
}

#[test]
fn widening_proves_only_immutable_matching_operands() {
    let prove = |to: DataType, declared: usize, stored: usize, overrideable: bool| {
        let mut g = Graph::new();
        let src = g.create_named_value("narrow", DataType::Float16, vec![Dim::Static(4)]);
        g.set_initializer(
            src,
            WeightRef::Unresolved {
                dtype: DataType::Float16,
                dims: vec![stored],
            },
        );
        if overrideable {
            g.add_input(src);
        }
        let dst = g.create_named_value("wide", DataType::Float32, vec![Dim::Static(declared)]);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(src)], vec![dst]);
        cast.attributes
            .insert("to".into(), Attribute::Int(i64::from(to.to_onnx())));
        g.insert_node(cast);
        parameter_dims(&g, dst).map(<[usize]>::to_vec)
    };
    assert_eq!(prove(DataType::Float32, 4, 4, false), Some(vec![4]));
    assert_eq!(prove(DataType::Float16, 4, 4, false), None);
    assert_eq!(prove(DataType::Float32, 8, 4, false), None);
    assert_eq!(prove(DataType::Float32, 4, 8, false), None);
    assert_eq!(prove(DataType::Float32, 4, 4, true), None);
}

/// Return the original score operand for a reduction of exactly the last
/// axis. Geometry proofs and row fusion share this check. Only the latter
/// requires exclusive ownership of the score matrix.
pub(super) fn reduced_scores(g: &Graph, result: ValueId) -> Option<ValueId> {
    let n = node(g, result, "ReduceLogSumExp")?;
    let [Some(scores), Some(axis)] = n.inputs() else {
        return None;
    };
    if !n
        .attributes
        .iter()
        .all(|(k, v)| k == "keepdims" && v.as_int() == Some(1))
    {
        return None;
    }
    let WeightRef::Inline(w) = immutable(g, *axis)? else {
        return None;
    };
    if w.dtype != DataType::Int64
        || w.dims != [1]
        || !matches!(
            i64::from_le_bytes(w.data.as_slice().try_into().ok()?),
            -1 | 3
        )
    {
        return None;
    }
    let [b, h, u, _] = g.value(*scores).tensor_shape()?[..] else {
        return None;
    };
    (g.value(result).tensor_shape()?.as_slice() == [b, h, u, Dim::Static(1)]).then_some(*scores)
}

#[test]
fn gather_proves_the_table_axes_without_granting_row_authority() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let dims = vec![1, 7, 2, 3];
    let table = g.create_value(DataType::Float32, crate::static_shape(dims.clone()));
    g.set_initializer(
        table,
        WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims,
        },
    );
    let length = Dim::Symbolic(g.intern_symbol("length"));
    let index = g.create_named_value("positions", DataType::Int64, vec![length]);
    g.add_input(index);
    let shape = [1.into(), length, 2.into(), 3.into()];
    let row = g.create_value(DataType::Float32, shape.to_vec());
    let mut gather = Node::new(
        NodeId(0),
        "Gather",
        vec![Some(table), Some(index)],
        vec![row],
    );
    for (axis, valid) in [(1, true), (-3, true), (0, false), (4, false), (-5, false)] {
        gather
            .attributes
            .insert("axis".into(), crate::Attribute::Int(axis));
        let proof = gather_projection(&g, &gather, shape);
        assert_eq!(proof.is_some(), valid);
        if let Some(p) = proof {
            assert!(p.prefix_feeds().is_none());
            assert_eq!(
                p.binding(&shape),
                ("positions", DataType::Int64, &[length][..])
            );
        }
        assert!(gather_projection(&g, &gather, [1.into(), length, 3.into(), 2.into()]).is_none());
    }
}
