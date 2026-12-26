//! Ordinary tensor computation between proven boundaries. Keep source IDs
//! for dataflow and let normal session preparation choose tensor kernels.
use super::*;

/// The stage graph preserves source IDs. Each input has one explicit origin,
/// in graph input order. Initializers remain immutable weights.
pub struct KvTensorStage {
    pub graph: Graph,
    pub inputs: Vec<KvRowOperand>,
}

impl KvTensorStage {
    pub(super) fn extract(
        g: &Graph,
        sources: &HashMap<ValueId, KvRowOperand>,
        outputs: &[ValueId],
        claimed: &mut HashSet<NodeId>,
    ) -> Option<Self> {
        let stops = sources.keys().copied().collect::<Vec<_>>();
        let nodes = g.nodes_between(&stops, outputs);
        let mut boundary = HashSet::new();
        for &id in &nodes {
            let node = g.node(id);
            if !node.is_default_domain() || node.has_runtime_artifact() || !claimed.insert(id) {
                return None;
            }
            for input in node.input_values() {
                if g.is_initializer(input) && g.value(input).is_graph_input() {
                    return None;
                }
                if sources.contains_key(&input) || g.is_initializer(input) {
                    boundary.insert(input);
                }
            }
        }
        // No implicit capture, hidden result or second execution of a
        // shared producer. The caller separately checks whole-graph coverage.
        if outputs
            .iter()
            .any(|id| sources.contains_key(id) || g.is_initializer(*id))
        {
            return None;
        }
        let mut boundary = boundary.into_iter().collect::<Vec<_>>();
        boundary.sort_unstable_by_key(|id| id.0);
        // A residual or other shared intermediate may be needed again
        // after a row dispatch. Export it at the first computation only.
        let owned = nodes.iter().copied().collect::<HashSet<_>>();
        let mut exports = outputs.to_vec();
        let requested = outputs.iter().copied().collect::<HashSet<_>>();
        for &node in &nodes {
            for value in g.node(node).output_values() {
                if !requested.contains(&value)
                    && g.consumers(value).iter().any(|id| !owned.contains(id))
                {
                    exports.push(value);
                }
            }
        }
        let mut graph = g.isolate_region(&nodes, &boundary, &exports).ok()?;
        graph.retain_inputs(|id| !g.is_initializer(id));
        graph.remove_opset_import(DOMAIN);
        let mut names = HashSet::new();
        for &id in graph.inputs().iter().chain(graph.outputs()) {
            let name = graph.value(id).name.as_deref()?;
            if name.is_empty() || !names.insert(name) {
                return None;
            }
        }
        if uses_state_domain(&graph) || graph.validate().is_err() {
            return None;
        }
        let inputs = graph
            .inputs()
            .iter()
            .map(|id| sources.get(id).cloned())
            .collect::<Option<_>>()?;
        Some(Self { graph, inputs })
    }
}
