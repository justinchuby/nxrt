//! Select a residual normalization only after proving the final axis, operand
//! order and published sum. A shared *partial* sum blocks bias absorption.
use super::*;
use nxrt_optimizer::selection::{Candidate, Selection};

pub(super) struct Fusion;

fn add(g: &Graph, y: ValueId) -> Option<(NodeId, ValueId, ValueId)> {
    let id = g.value(y).producer()?;
    let n = g.node(id);
    let [Some(a), Some(b)] = n.inputs() else {
        return None;
    };
    (n.is_default_domain()
        && n.op_type == "Add"
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
        && n.attributes.is_empty()
        && n.outputs() == [Some(y)]
        && g.effective_opset(n) == Some(29)
        && [*a, *b, y]
            .into_iter()
            .all(|v| g.value(v).dtype() == DataType::Float32))
    .then_some((id, *a, *b))
}

fn recognize(
    g: &Graph,
    n: &Node,
    boundary: &std::collections::HashSet<ValueId>,
) -> Option<(Vec<NodeId>, ValueId, Node)> {
    let rms = match n.op_type.as_str() {
        "LayerNormalization" => false,
        "RMSNormalization" => true,
        _ => return None,
    };
    if !n.is_default_domain()
        || !n.overload.is_empty()
        || n.has_runtime_artifact()
        || g.effective_opset(n) != Some(29)
        || n.attributes
            .keys()
            .any(|k| !matches!(k.as_str(), "axis" | "epsilon" | "stash_type"))
        || !matches!(n.attr("axis"), None | Some(Attribute::Int(-1)))
        || !matches!(n.attr("stash_type"), None | Some(Attribute::Int(1)))
        || !(1..=if rms { 1 } else { 3 }).contains(&n.outputs().len())
        || n.outputs()[0].is_none()
        || n.inputs()
            .iter()
            .chain(n.outputs())
            .flatten()
            .any(|&v| g.value(v).dtype() != DataType::Float32)
    {
        return None;
    }
    let [Some(sum), Some(scale), tail @ ..] = n.inputs() else {
        return None;
    };
    if tail.len() > usize::from(!rms) {
        return None;
    }
    let beta = tail.first().copied().flatten();
    let shape = g.value(*sum).tensor_shape()?;
    let width = *shape.last()?;
    let vector = |v| g.value(v).shape() == [width];
    if !vector(*scale) || !beta.is_none_or(vector) {
        return None;
    }
    let (last, a, b) = add(g, *sum)?;
    let mut ids = vec![last];
    let (x, residual, bias) = if shape.len() > 1 && vector(b) {
        let (first, x, skip) = add(g, a)?;
        ids.push(first);
        (x, skip, Some(b))
    } else {
        (a, b, None)
    };
    if g.value(x).shape() != shape.as_slice() || g.value(residual).shape() != shape.as_slice() {
        return None;
    }
    let eps = match n.attr("epsilon") {
        None => 1e-5,
        Some(a) => a.as_float()?,
    };
    let mut inputs = vec![Some(x), Some(residual), Some(*scale)];
    if !rms {
        inputs.push(beta);
    }
    inputs.push(bias);
    while inputs.last() == Some(&None) {
        inputs.pop();
    }
    // Private outputs are dense. Request Y, (Y, sum), (Y, mean, inv)
    // or (Y, mean, inv, sum). Leave sparse statistics to standard ONNX.
    let mut out = n.outputs().to_vec();
    if out.len() == 2 || out.iter().any(Option::is_none) {
        return None;
    }
    if g.has_uses(*sum) && (g.consumers(*sum).len() > 1 || boundary.contains(sum)) {
        out.push(Some(*sum));
    }
    let mut fused = Node::new_with_output_slots(
        NodeId(0),
        if rms {
            "ResidualRmsNormalization"
        } else {
            "ResidualLayerNormalization"
        },
        inputs,
        out,
    );
    fused.name.clone_from(&n.name);
    fused.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    fused.version = Some(1);
    fused
        .attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    Some((ids, *sum, fused))
}

impl OptimizationPass for Fusion {
    fn name(&self) -> &str {
        "CpuResidualNormalizationFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> OptimizerResult<()> {
        if g.opset_import(nxrt_ir::RUNTIME_DOMAIN)
            .is_some_and(|v| v != 1)
        {
            return Ok(());
        }
        let boundary = nxrt_optimizer::selection::exposed_values(g);
        let mut selection = None;
        let mut groups = vec![];
        let mut skipped = std::collections::HashSet::new();
        for id in g.nodes().keys() {
            let Some((mut ids, sum, node)) = recognize(g, g.node(id), &boundary) else {
                continue;
            };
            if selection.is_none() {
                let order = g
                    .topological_order()
                    .map_err(|e| OptimizerError::from(vec![e]))?;
                selection = Some(Selection::new(g, &order));
            }
            let mut candidate = Candidate::new(id, ids.iter().copied());
            if matches!(node.outputs().len(), 2 | 4) {
                candidate = candidate.publish([sum]);
            }
            if selection.as_mut().expect("initialized above").commit(
                candidate,
                &mut skipped,
                || true,
            ) {
                ids.push(id);
                groups.push((ids, node));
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
