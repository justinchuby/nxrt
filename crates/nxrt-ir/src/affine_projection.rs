//! Groupwise affine projection expressed with standard ONNX operators.
//! Each row consists of groups of unsigned codes. The scale and offset have
//! shape [rows, groups, 1]. Cast, Mul and Add round separately in that dtype.

use crate::{DataType, Graph, Node, NodeId, ValueId, as_static_shape, gemm, packed_routed::Op};

#[derive(Clone, Copy, Debug)]
pub struct AffineProjection {
    pub activation: ValueId,
    pub words: ValueId,
    pub scales: ValueId,
    pub offsets: ValueId,
    pub output: ValueId,
    pub bits: usize,
    pub group_width: usize,
    pub groups: usize,
    pub rows: usize,
    /// In execution order, excluding the final Gemm.
    pub decoded: [NodeId; 5],
}

/// Only recognize private decode chains. The caller resolves immutable
/// scalar operands and accounts for captures in its graph scope.
pub fn recognize(
    graph: &Graph,
    product: &Node,
    scalar: impl Fn(&Node, usize) -> Option<i64>,
    captured: impl Fn(ValueId) -> bool,
) -> Option<AffineProjection> {
    if !gemm::projection_trans_b(graph, product)? {
        return None;
    }
    let [Some(x), Some(matrix)] = product.inputs() else {
        return None;
    };
    let output = product.outputs()[0]?;
    let dtype = graph.value(*x).dtype();
    if !matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32
    ) || graph.value(output).dtype() != dtype
    {
        return None;
    }
    let source = |id, op: &str, dt| private_source(graph, id, op, dt, &captured);
    let flat = source(*matrix, "Flatten", dtype)?;
    let [Some(sum)] = flat.inputs() else {
        return None;
    };
    if !flat
        .attributes
        .iter()
        .all(|(k, v)| k == "axis" && matches!(v.as_int(), Some(1 | -2)))
    {
        return None;
    }
    let add = source(*sum, "Add", dtype)?;
    let Decode {
        words,
        scales,
        offsets,
        bits,
        group_width,
        decoded,
        intermediates,
        stride: expected,
    } = decode(graph, add, dtype, 3, scalar, &captured)?;
    let shape = |id| as_static_shape(graph.value(id).tensor_shape()?);
    let [rows, groups, stride] = <[usize; 3]>::try_from(shape(words)?).ok()?;
    let width = groups.checked_mul(group_width)?;
    if rows == 0 || width == 0 || expected != stride || shape(*matrix)? != [rows, width] {
        return None;
    }
    for id in intermediates.into_iter().chain([*sum]) {
        if shape(id)? != [rows, groups, group_width] {
            return None;
        }
    }
    for id in [scales, offsets] {
        if graph.value(id).dtype() != dtype || shape(id)? != [rows, groups, 1] {
            return None;
        }
    }
    Some(AffineProjection {
        activation: *x,
        words,
        scales,
        offsets,
        output,
        bits,
        group_width,
        groups,
        rows,
        decoded: [decoded[0], decoded[1], decoded[2], add.id(), flat.id()],
    })
}

fn private_source<'a>(
    graph: &'a Graph,
    id: ValueId,
    op: &str,
    dt: DataType,
    captured: &impl Fn(ValueId) -> bool,
) -> Option<&'a Node> {
    let value = graph.value(id);
    let node = graph.node(value.producer()?);
    (node.is_default_domain()
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
        && node.op_type == op
        && node.outputs() == [Some(id)]
        && value.dtype() == dt
        && graph.num_uses(id) == 1
        && !graph.outputs().contains(&id)
        && !captured(id))
    .then_some(node)
}

struct Decode {
    words: ValueId,
    scales: ValueId,
    offsets: ValueId,
    bits: usize,
    group_width: usize,
    stride: usize,
    decoded: [NodeId; 3],
    intermediates: [ValueId; 3],
}

fn decode(
    graph: &Graph,
    add: &Node,
    dtype: DataType,
    rank: usize,
    scalar: impl Fn(&Node, usize) -> Option<i64>,
    captured: &impl Fn(ValueId) -> bool,
) -> Option<Decode> {
    let source = |id, op: &str, dt| private_source(graph, id, op, dt, captured);
    let [Some(scaled), Some(offsets)] = add.inputs() else {
        return None;
    };
    let mul = source(*scaled, "Mul", dtype)?;
    let [Some(codes), Some(scales)] = mul.inputs() else {
        return None;
    };
    let cast = source(*codes, "Cast", dtype)?;
    let [Some(raw)] = cast.inputs() else {
        return None;
    };
    if !add.attributes.is_empty()
        || !mul.attributes.is_empty()
        || cast.attr("to")?.as_int()? != i64::from(dtype.to_onnx())
        || !cast
            .attributes
            .iter()
            .all(|(k, v)| k == "to" || (k == "saturate" && v.as_int() == Some(1)))
    {
        return None;
    }
    let unpack = source(*raw, "Unpack", DataType::Uint8)?;
    let [Some(words), Some(count)] = unpack.inputs() else {
        return None;
    };
    let Op::Unpack(pack) = Op::from_node(unpack).ok()? else {
        return None;
    };
    if graph.effective_opset(unpack)? < 29
        || pack.axis(rank).ok()? != rank - 1
        || !unpack
            .attributes
            .keys()
            .all(|key| matches!(key.as_str(), "bits" | "axis"))
        || graph.value(*count).dtype() != DataType::Int64
        || graph.value(*count).rank()? != 0
        || graph.value(*words).dtype() != DataType::Uint32
    {
        return None;
    }

    let group_width = usize::try_from(scalar(unpack, 1)?).ok()?;
    Some(Decode {
        words: *words,
        scales: *scales,
        offsets: *offsets,
        bits: pack.bits,
        group_width,
        stride: pack.words(group_width, 32).ok()?,
        decoded: [unpack.id(), cast.id(), mul.id()],
        intermediates: [*raw, *codes, *scaled],
    })
}

/// An affine lookup gathers words and both parameters at the same indices
/// before decoding. Its output retains the group and within-group axes.
#[derive(Clone, Copy, Debug)]
pub struct AffineEmbedding {
    pub indices: ValueId,
    pub words: ValueId,
    pub scales: ValueId,
    pub offsets: ValueId,
    pub output: ValueId,
    pub bits: usize,
    pub group_width: usize,
    pub groups: usize,
    pub rows: usize,
    pub decoded: [NodeId; 6],
}

pub fn recognize_embedding(
    graph: &Graph,
    add: &Node,
    scalar: impl Fn(&Node, usize) -> Option<i64>,
    captured: impl Fn(ValueId) -> bool,
) -> Option<AffineEmbedding> {
    if !add.is_default_domain()
        || !add.overload.is_empty()
        || add.has_runtime_artifact()
        || add.op_type != "Add"
    {
        return None;
    }
    let [Some(output)] = add.outputs() else {
        return None;
    };
    let dtype = graph.value(*output).dtype();
    if !matches!(dtype, DataType::Float16 | DataType::BFloat16) {
        return None;
    }
    let d = decode(graph, add, dtype, 4, scalar, &captured)?;
    let gather = |id, dt| {
        let node = private_source(graph, id, "Gather", dt, &captured)?;
        let [Some(table), Some(indices)] = node.inputs() else {
            return None;
        };
        if graph.value(*table).dtype() != dt
            || !node
                .attributes
                .iter()
                .all(|(k, v)| k == "axis" && matches!(v.as_int(), Some(0 | -3)))
        {
            return None;
        }
        Some((node.id(), *table, *indices))
    };
    let (w, words, indices) = gather(d.words, DataType::Uint32)?;
    let (s, scales, si) = gather(d.scales, dtype)?;
    let (o, offsets, oi) = gather(d.offsets, dtype)?;
    let shape = |id| graph.value(id).tensor_shape();
    let [batch, seq] = shape(indices)?.as_slice() else {
        return None;
    };
    let [rows, groups, stride] = <[usize; 3]>::try_from(as_static_shape(shape(words)?)?).ok()?;
    if indices != si
        || indices != oi
        || graph.value(indices).dtype() != DataType::Int64
        || rows == 0
        || groups.checked_mul(d.group_width)? == 0
        || stride != d.stride
        || as_static_shape(shape(scales)?)? != [rows, groups, 1]
        || shape(scales)? != shape(offsets)?
    {
        return None;
    }
    for (id, width) in [
        (d.words, stride),
        (d.scales, 1),
        (d.offsets, 1),
        (*output, d.group_width),
    ]
    .into_iter()
    .chain(d.intermediates.map(|id| (id, d.group_width)))
    {
        if shape(id)?.as_slice() != [*batch, *seq, groups.into(), width.into()] {
            return None;
        }
    }
    Some(AffineEmbedding {
        indices,
        words,
        scales,
        offsets,
        output: *output,
        bits: d.bits,
        group_width: d.group_width,
        groups,
        rows,
        decoded: [w, s, o, d.decoded[0], d.decoded[1], d.decoded[2]],
    })
}
