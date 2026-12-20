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
    let source = |id, op: &str, dt| {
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
    };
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
        || pack.axis(3).ok()? != 2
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
    let shape = |id| as_static_shape(graph.value(id).tensor_shape()?);
    let [rows, groups, stride] = <[usize; 3]>::try_from(shape(*words)?).ok()?;
    let group_width = usize::try_from(scalar(unpack, 1)?).ok()?;
    let width = groups.checked_mul(group_width)?;
    if rows == 0
        || width == 0
        || pack.words(group_width, 32).ok()? != stride
        || shape(*matrix)? != [rows, width]
    {
        return None;
    }
    for &id in [raw, codes, scaled, sum] {
        if shape(id)? != [rows, groups, group_width] {
            return None;
        }
    }
    for &id in [scales, offsets] {
        if graph.value(id).dtype() != dtype || shape(id)? != [rows, groups, 1] {
            return None;
        }
    }
    Some(AffineProjection {
        activation: *x,
        words: *words,
        scales: *scales,
        offsets: *offsets,
        output,
        bits: pack.bits,
        group_width,
        groups,
        rows,
        decoded: [unpack.id(), cast.id(), mul.id(), add.id(), flat.id()],
    })
}
