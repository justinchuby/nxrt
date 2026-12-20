//! Keep metadata-sized computation together when a later view depends on values.
use super::*;
use std::{collections::HashSet, sync::Arc};

pub(crate) struct Fuse;
struct Body(Graph);
const OP: &str = "ComputePrefix";

pub(crate) fn body<'a>(g: &Graph, n: &'a Node) -> Option<&'a Graph> {
    if n.op_type != OP
        || n.domain() != crate::drift::DRIFT_DOMAIN
        || !g.owns_required_runtime_artifact(n)
    {
        return None;
    }
    let Body(inner) = n.runtime_artifact::<Body>()?;
    (n.input_values().eq(inner.inputs().iter().copied())
        && n.output_values().eq(inner.outputs().iter().copied()))
    .then_some(inner)
}

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "DriftComputePrefix"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if let Some((members, replacement)) = plan(g) {
            g.ensure_opset_import(crate::drift::DRIFT_DOMAIN, 1);
            g.replace_node_groups(
                vec![(members, replacement)],
                &g.outputs().iter().copied().collect(),
            );
        }
        Ok(())
    }
}

fn plan(g: &Graph) -> Option<(Vec<NodeId>, Node)> {
    if !g
        .nodes()
        .values()
        .any(|n| runtime_parameter(g, n).is_some())
        || !g.captured_inputs_by_node().is_empty()
        || !admits_source_on_backend(g, || true)
    {
        return None;
    }
    let order = g.topological_order().ok()?;
    // Only hoist producer-closed chains. A runtime-sized result blocks every
    // descendant, even when the consumer has an apparently static output.
    let mut blocked = HashSet::new();
    let mut downstream = HashSet::new();
    let mut chained = false;
    let mut members = HashSet::new();
    for &id in &order {
        let n = g.node(id);
        if runtime_parameter(g, n).is_some()
            || n.input_values()
                .any(|v| g.value(v).producer().is_some_and(|p| blocked.contains(&p)))
        {
            blocked.insert(id);
            continue;
        }
        let follows_product = n.input_values().any(|v| {
            g.value(v)
                .producer()
                .is_some_and(|p| downstream.contains(&p))
        });
        if follows_product {
            downstream.insert(id);
        }
        if n.is_default_domain() && matches!(n.op_type.as_str(), "Attention" | "Gemm" | "MatMul") {
            chained |= follows_product;
            downstream.insert(id);
            members.insert(id);
        }
    }
    if !chained {
        return None;
    }
    for &id in order.iter().rev() {
        if members.contains(&id) {
            members.extend(
                g.node(id)
                    .input_values()
                    .filter_map(|v| g.value(v).producer()),
            );
        }
    }
    let nodes = order
        .into_iter()
        .filter(|id| members.contains(id))
        .collect::<Vec<_>>();
    let mut boundary = BTreeSet::new();
    let mut outputs = Vec::new();
    for &id in &nodes {
        let n = g.node(id);
        boundary.extend(
            n.input_values()
                .filter(|&x| g.value(x).producer().is_none()),
        );
        outputs.extend(n.output_values().filter(|&y| {
            g.outputs().contains(&y) || g.consumers(y).iter().any(|c| !members.contains(c))
        }));
    }
    if outputs.is_empty() {
        return None;
    }
    let boundary = boundary.into_iter().collect::<Vec<_>>();
    let mut inner = g.isolate_region(&nodes, &boundary, &outputs).ok()?;
    let inputs = boundary
        .into_iter()
        .filter(|&v| {
            !g.is_constant_initializer(v) || !matches!(g.initializer(v), Some(WeightRef::Inline(_)))
        })
        .collect::<Vec<_>>();
    inner.set_inputs(inputs.clone());
    for &id in &inputs {
        inner.remove_initializer(id);
    }
    if !admits_source_on_backend(&inner, || true) || !admits_default_whole_partition(&inner) {
        return None;
    }
    let mut n = Node::new(
        *nodes.last()?,
        OP,
        inputs.into_iter().map(Some).collect(),
        outputs,
    );
    n.set_domain(crate::drift::DRIFT_DOMAIN);
    n.version = Some(1);
    n.set_required_runtime_artifact(Arc::new(Body(inner)));
    Some((nodes, n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::static_shape;

    #[test]
    fn only_chain_before_value_sized_slice_is_hoisted() {
        for chained in [false, true] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let [x, w, p, q, r, y] =
                std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([4, 4])));
            let [a, b] =
                std::array::from_fn(|_| g.create_value(DataType::Int64, static_shape([1])));
            g.set_inputs(vec![x, w, a, b]);
            g.set_outputs(vec![p, y]);
            for (id, op, inputs, out) in [
                (0, "MatMul", vec![x, w], p),
                (1, "MatMul", vec![if chained { p } else { x }, w], q),
                (2, "Slice", vec![q, a, b], r),
                (3, "MatMul", vec![r, w], y),
            ] {
                g.insert_node(Node::new(
                    NodeId(id),
                    op,
                    inputs.into_iter().map(Some).collect(),
                    vec![out],
                ));
            }
            Fuse.run(&mut g, &PassContext::new()).unwrap();
            g.validate().unwrap();
            assert_eq!(g.outputs(), &[p, y]);
            assert_eq!(g.num_nodes(), if chained { 3 } else { 4 });
            if chained {
                let n = g.nodes().values().find(|n| n.op_type == OP).unwrap();
                let inner = body(&g, n).unwrap();
                inner.validate().unwrap();
                assert_eq!(inner.inputs(), &[x, w]);
                assert_eq!(inner.outputs(), &[p, q]);
                assert_eq!(inner.num_nodes(), 2);
                let mut fake = Node::new(NodeId(1), OP, vec![Some(x), Some(w)], vec![p, q]);
                fake.set_domain(crate::drift::DRIFT_DOMAIN);
                assert!(body(&g, &fake).is_none());
            }
        }
    }
}
