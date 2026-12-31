//! Qualify terminal standard math on a graph that already contains a
//! private call. Never consume a possible source region (e.g. square + sum,
//! or a reshape feeding a stream normalization) during direct replay.
use super::*;

// The planner checks every node before committing the direct plan. Inspect
// only adjacent edges here so fan-out and long chains need no recursive walk.
fn math_node(n: &Node) -> bool {
    n.is_default_domain()
        && (n.op_type.starts_with("Reduce")
            || matches!(
                n.op_type.as_str(),
                "MatMul"
                    | "Gemm"
                    | "GlobalAveragePool"
                    | "CumSum"
                    | "CumProd"
                    | "Softmax"
                    | "RMSNormalization"
                    | "LayerNormalization"
            ))
}

pub(super) fn accepts(g: &Graph, n: &Node, version: u64, out: ValueId) -> bool {
    let Some(Some(data)) = n.inputs().first() else {
        return false;
    };
    if !math_node(n) {
        return false;
    }
    let readers = g.consumers(out);
    if (readers.is_empty() && !g.outputs().contains(&out))
        || readers.iter().any(|&id| {
            let next = g.node(id);
            !math_node(next)
                || next.inputs().first() != Some(&Some(out))
                || next.inputs().iter().skip(1).any(|v| *v == Some(out))
        })
        || g.value(*data).producer().is_some_and(|id| {
            let prev = g.node(id);
            prev.is_default_domain() && !math_node(prev)
        })
    {
        return false;
    }
    let dtype = g.value(*data).dtype();
    if g.value(out).dtype() != dtype {
        return false;
    }
    if matches!(n.op_type.as_str(), "MatMul" | "Gemm") {
        return product(g, n, version, out).is_some();
    }
    if let Some(spec) = graph_reduction(g, n) {
        return reduction(g, n, *data, out, &spec).is_some();
    }
    if !matches!(
        n.op_type.as_str(),
        "Softmax" | "LayerNormalization" | "RMSNormalization"
    ) {
        return false;
    }
    let Ok(shape) = logical_shape(g, *data) else {
        return false;
    };
    if !logical_shape(g, out).is_ok_and(|s| s == shape)
        || n.input_values()
            .chain([out])
            .any(|id| g.value(id).dtype() != dtype || tensor(g, id).is_err())
    {
        return false;
    }
    if matches!(dtype, DataType::Float16 | DataType::BFloat16) {
        if !nxrt_ir::checked_numel(&shape)
            .is_some_and(|count| count > 0 && count <= (i32::MAX - 3) as usize)
        {
            return false;
        }
        return match n.op_type.as_str() {
            "LayerNormalization" => half_layer::epsilon(g, n).is_some(),
            "RMSNormalization" => half_rms::epsilon(g, n).is_some(),
            _ => false,
        };
    }
    if dtype != DataType::Float32 {
        return false;
    }
    let kept = retained_axes(&shape);
    if kept.len() > 4 {
        return false;
    }
    if n.op_type == "Softmax" {
        return n.inputs().len() == 1 && channel_softmax(n, version, shape.len(), &kept);
    }
    if !n.input_values().skip(1).all(|id| {
        logical_shape(g, id).is_ok_and(|s| {
            aligned_wire(&s, &shape).is_some()
                && nxrt_ir::broadcast_shapes(&s, &shape).is_ok_and(|dims| dims == shape)
        })
    }) {
        return false;
    }
    if n.op_type == "RMSNormalization" {
        crate::layer_normalization::graph_rms_fp32(n, g, version).is_some()
    } else {
        crate::layer_normalization::Spec::layer_parameters(n, version, shape.len())
            .is_ok_and(|(axis, _)| kept.iter().any(|&i| i >= axis))
    }
}

fn reduction(
    g: &Graph,
    n: &Node,
    data: ValueId,
    out: ValueId,
    spec: &crate::reduction::Reduction,
) -> Option<()> {
    let dtype = g.value(data).dtype();
    let scan = spec.graph_scan(dtype);
    let shape = logical_shape(g, data).ok()?;
    if (dtype != DataType::Float32
        && !(dtype == DataType::Int64 && (scan || spec.graph_int64_extreme())))
        || ((scan || dtype == DataType::Int64) && shape.len() > 4)
    {
        return None;
    }
    tensor(g, data).ok()?;
    tensor(g, out).ok()?;
    let axes = if let Some(Some(id)) = n.inputs().get(1) {
        let values = constant_i64_tensor(g, n, 1, usize::from(!scan)).ok()?;
        let dims = logical_shape(g, *id).ok()?;
        if g.value(*id).dtype() != DataType::Int64
            || dims.len() != usize::from(!scan)
            || nxrt_ir::checked_numel(&dims) != Some(values.len())
        {
            return None;
        }
        Some(values)
    } else {
        None
    };
    // Share the emission planner, including collapsed dimensions, empty
    // axes, legacy attributes and axis range checks for both scans.
    let (_, expected, collapsed) = spec.graph_axes_collapsed(&shape, axes.as_deref()).ok()?;
    crate::bhwc(&collapsed)?;
    (expected == logical_shape(g, out).ok()?).then_some(())
}

// A computed bank may be a transpose, packed reader or paired projection.
// Leave those edges and projection normalization to source planning. For a
// ready bank, use the same concrete geometry as the executable primitive.
fn product(g: &Graph, n: &Node, version: u64, out: ValueId) -> Option<()> {
    if n.input_values()
        .skip(1)
        .any(|id| g.value(id).producer().is_some())
    {
        return None;
    }
    let dims = |id| {
        if g.try_value(id)?.tensor_dtype()? != DataType::Float32 {
            return None;
        }
        let shape = logical_shape(g, id).ok()?;
        crate::checked_dims(&shape)?;
        tensor(g, id).ok()?;
        Some(shape)
    };
    let inputs = n.input_values().map(dims).collect::<Option<Vec<_>>>()?;
    let expected = match n.op_type.as_str() {
        "MatMul" if version >= 1 && graph_float_matmul_fits_primitive(g, n) => {
            crate::matmul_shape(&inputs)?.output
        }
        "Gemm" if !direct_gemm(g, n) && !nxrt_ir::packed_matmul::is_transposed_gemm(g, n) => {
            crate::region::Gemm::new(n, version, &inputs)?.output
        }
        _ => return None,
    };
    (expected == dims(out)?).then_some(())
}
