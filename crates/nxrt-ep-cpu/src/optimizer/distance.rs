//! Stream pairwise distances without allocating the rank-three difference.
use super::*;
use nxrt_optimizer::selection::{Candidate, Selection};

pub(super) struct Fusion;

fn axis_op(g: &Graph, id: NodeId, axis: i64) -> Option<ValueId> {
    let node = g.node(id);
    let [Some(x), Some(v)] = node.inputs() else {
        return None;
    };
    if !g.is_constant_initializer(*v)
        || !node.is_default_domain()
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || g.effective_opset(node) != Some(29)
        || !matches!(node.outputs(), [Some(_)])
    {
        return None;
    }
    let WeightRef::Inline(t) = g.initializer(*v)? else {
        return None;
    };
    (t.dtype == DataType::Int64
        && g.value(*v).shape() == [Dim::Static(1)]
        && t.data.as_ref() == axis.to_le_bytes())
    .then_some(*x)
}

fn match_rows(g: &Graph, id: NodeId, axis: i64) -> Option<ValueId> {
    let n = g.node(id);
    if n.op_type != "Unsqueeze" || !n.attributes.is_empty() {
        return None;
    }
    axis_op(g, id, axis)
}

fn recognize(g: &Graph, id: NodeId) -> Option<([NodeId; 3], Node)> {
    let n = g.node(id);
    let op = match n.op_type.as_str() {
        "ReduceL2" => "PairwiseDistance",
        "ReduceSumSquare" => "PairwiseSquaredDistance",
        _ => return None,
    };
    if n.attributes.len() != 1 || n.attr("keepdims")?.as_int() != Some(0) {
        return None;
    }
    let diff = axis_op(g, id, 2)?;
    let sub = g.value(diff).producer()?;
    let delta = g.node(sub);
    if !delta.is_default_domain()
        || delta.op_type != "Sub"
        || !delta.attributes.is_empty()
        || !delta.overload.is_empty()
        || delta.has_runtime_artifact()
        || g.effective_opset(delta) != Some(29)
        || delta.outputs() != [Some(diff)]
    {
        return None;
    }
    let [Some(a), Some(b)] = delta.inputs() else {
        return None;
    };
    let (left, right) = (g.value(*a).producer()?, g.value(*b).producer()?);
    let (x, y) = (match_rows(g, left, 1)?, match_rows(g, right, 0)?);
    let ([_, d], [_, f]) = (g.value(x).shape(), g.value(y).shape()) else {
        return None;
    };
    if d != f
        || [x, y, *a, *b, diff, n.outputs()[0]?]
            .iter()
            .any(|&v| g.value(v).dtype() != DataType::Float64)
    {
        return None;
    }
    let mut fused = n.clone();
    fused.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    fused.version = Some(1);
    fused.op_type = op.into();
    fused.attributes.clear();
    fused.set_inputs(vec![Some(x), Some(y)]);
    Some(([left, right, sub], fused))
}
impl OptimizationPass for Fusion {
    fn name(&self) -> &str {
        "CpuPairwiseDistanceFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> OptimizerResult<()> {
        if g.opset_import(nxrt_ir::RUNTIME_DOMAIN)
            .is_some_and(|v| v != 1)
        {
            return Ok(());
        }
        let mut groups = Vec::new();
        let mut skipped = std::collections::HashSet::new();
        let mut selection = None;
        for id in g.nodes().keys() {
            let Some((ids, node)) = recognize(g, id) else {
                continue;
            };
            if selection.is_none() {
                let order = g
                    .topological_order()
                    .map_err(|e| OptimizerError::from(vec![e]))?;
                selection = Some(Selection::new(g, &order));
            }
            if selection.as_mut().expect("initialized above").commit(
                Candidate::new(id, ids),
                &mut skipped,
                || true,
            ) {
                let mut region = ids.to_vec();
                region.push(id);
                groups.push((region, node));
            }
        }
        if !groups.is_empty() {
            g.ensure_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
            g.replace_node_groups(groups, &g.outputs().iter().copied().collect());
            g.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}
