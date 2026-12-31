//! Recover a streaming embedding kernel only for matching row selections,
//! full code widths, and row-aligned (possibly padded) zero points.
use super::*;
pub(super) struct Fusion;

fn scalar(g: &Graph, v: ValueId, ty: DataType) -> Option<&[u8]> {
    let WeightRef::Inline(t) = g.initializer(v)? else {
        return None;
    };
    (g.is_constant_initializer(v) && t.dtype == ty && g.value(v).tensor_shape()?.is_empty())
        .then_some(t.data.as_ref())
}
fn recognize(g: &Graph, id: NodeId) -> Option<(Vec<NodeId>, Node)> {
    let n = g.node(id);
    if n.op_type != "DequantizeLinear"
        || n.attributes.len() != 2
        || n.attr("axis")?.as_int() != Some(-1)
    {
        return None;
    }
    let [Some(data), Some(scale), Some(zp)] = n.inputs() else {
        return None;
    };
    let block = usize::try_from(n.attr("block_size")?.as_int()?).ok()?;
    let [Some(y)] = n.outputs() else { return None };
    let mut ids = vec![];
    let mut producer = |v: ValueId, op: &str, attrs: usize| {
        let key = g.value(v).producer()?;
        let p = g.node(key);
        if !p.is_default_domain()
            || !p.overload.is_empty()
            || p.has_runtime_artifact()
            || g.effective_opset(p) != Some(29)
            || p.op_type != op
            || p.attributes.len() != attrs
            || p.outputs() != [Some(v)]
        {
            return None;
        }
        if key != id {
            ids.push(key)
        }
        Some(p)
    };
    producer(*y, "DequantizeLinear", 2)?;
    let unpack = producer(*data, "Unpack", 1)?;
    let bits = unpack.attr("bits")?.as_int()?;
    let [Some(rows), Some(len)] = unpack.inputs() else {
        return None;
    };
    let [Some(table), Some(i)] = producer(*rows, "Gather", 0)?.inputs() else {
        return None;
    };
    let [Some(scales), Some(j)] = producer(*scale, "Gather", 0)?.inputs() else {
        return None;
    };
    let shape = g.value(*table).shape();
    if i != j
        || shape.len() < 2
        || !matches!(bits, 2 | 4 | 8)
        || block < 16
        || !block.is_power_of_two()
        || g.value(*table).dtype() != DataType::Uint8
        || !matches!(g.value(*i).dtype(), DataType::Int32 | DataType::Int64)
        || !matches!(
            g.value(*scales).dtype(),
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        )
        || g.value(*y).dtype() != g.value(*scales).dtype()
    {
        return None;
    }
    let Dim::Static(bytes) = shape.last()? else {
        return None;
    };
    let lanes = 8 / bits as usize;
    let width = bytes.checked_mul(lanes)?;
    let blocks = width.div_ceil(block);
    let mut expected = shape.to_vec();
    *expected.last_mut()? = Dim::Static(blocks);
    if width == 0
        || scalar(g, *len, DataType::Int64)? != i64::try_from(width).ok()?.to_le_bytes()
        || g.value(*scales).shape() != expected
    {
        return None;
    }
    let mut inputs = vec![Some(*table), Some(*i), Some(*scales)];
    if let Some(z) = producer(*zp, "Unpack", 1) {
        let [Some(zrows), Some(count)] = z.inputs() else {
            return None;
        };
        let [Some(ztable), Some(k)] = producer(*zrows, "Gather", 0)?.inputs() else {
            return None;
        };
        *expected.last_mut()? = Dim::Static(blocks.div_ceil(lanes));
        if k != i
            || z.attr("bits")?.as_int() != Some(bits)
            || scalar(g, *count, DataType::Int64)? != (blocks as i64).to_le_bytes()
            || g.value(*ztable).dtype() != DataType::Uint8
            || g.value(*ztable).shape() != expected
        {
            return None;
        }
        inputs.push(Some(*ztable));
    } else {
        let [Some(mid), Some(dims)] = producer(*zp, "Expand", 0)?.inputs() else {
            return None;
        };
        if scalar(g, *mid, DataType::Uint8)? != [1 << (bits - 1)] {
            return None;
        }
        if let Some(shape) = producer(*dims, "Shape", 0) {
            if shape.inputs() != [Some(*scale)] {
                return None;
            }
        } else {
            // Shape folding may already have replaced this edge. Prove its
            // dimensions against the sources, not a potentially stale output.
            let WeightRef::Inline(t) = g.initializer(*dims)? else {
                return None;
            };
            let extents = g
                .value(*i)
                .tensor_shape()?
                .iter()
                .chain(&g.value(*scales).shape()[1..]);
            let expected = extents
                .map(|d| match d {
                    Dim::Static(v) => i64::try_from(*v).ok(),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            if !g.is_constant_initializer(*dims)
                || t.dtype != DataType::Int64
                || g.value(*dims).shape() != [Dim::Static(expected.len())]
                || t.data
                    .iter()
                    .copied()
                    .ne(expected.into_iter().flat_map(i64::to_le_bytes))
            {
                return None;
            }
        }
    }
    let mut fused = n.clone();
    fused.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    fused.version = Some(1);
    fused.op_type = "BlockwiseEmbedding".into();
    fused.set_inputs(inputs);
    fused.attributes.remove("axis");
    fused.attributes.insert("bits".into(), Attribute::Int(bits));
    fused
        .attributes
        .insert("quantize_axis".into(), Attribute::Int(-1));
    Some((ids, fused))
}
impl OptimizationPass for Fusion {
    fn name(&self) -> &str {
        "CpuEmbeddingFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> OptimizerResult<()> {
        rewrite_closed(g, recognize)
    }
}
