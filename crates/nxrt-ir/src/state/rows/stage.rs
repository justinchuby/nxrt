//! Ordinary tensor computation between proven boundaries. Source IDs drive
//! scheduling. Only a selected partition needs private executable graphs.
use super::*;

/// A closed tensor program borrowing its admitted source. All IDs here
/// belong to that source. Materialization gives each stage a fresh arena.
pub struct KvTensorStage<'g> {
    source: &'g Graph,
    nodes: Vec<NodeId>,
    input_ids: Vec<ValueId>,
    initializers: Vec<ValueId>,
    outputs: Vec<ValueId>,
    /// Operand origins in stage input order.
    pub inputs: Vec<KvRowOperand>,
}

impl<'g> KvTensorStage<'g> {
    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }
    pub fn input_ids(&self) -> &[ValueId] {
        &self.input_ids
    }
    pub fn initializers(&self) -> &[ValueId] {
        &self.initializers
    }
    pub fn outputs(&self) -> &[ValueId] {
        &self.outputs
    }

    /// Build only after placement. Bind by port order, never by equality
    /// between a source ID and an ID in the compact graph.
    pub fn materialize(&self) -> crate::Result<Graph> {
        let mut graph = self.source.compact_flat_region(
            &self.nodes,
            &self.input_ids,
            &self.initializers,
            &self.outputs,
        )?;
        graph.remove_opset_import(DOMAIN);
        if uses_state_domain(&graph) {
            return Err(crate::IrError::GraphExtraction {
                reason: "tensor stage retains opaque state, keep state operations outside the tensor boundary".into(),
            });
        }
        Ok(graph)
    }

    pub(super) fn extract(
        g: &'g Graph,
        sources: &HashMap<ValueId, KvRowOperand>,
        outputs: &[ValueId],
        claimed: &mut HashSet<NodeId>,
    ) -> Option<Self> {
        if outputs
            .iter()
            .any(|id| sources.contains_key(id) || g.is_initializer(*id))
        {
            return None;
        }
        let mut nodes = g.nodes_until(outputs, |id| sources.contains_key(&id));
        if nodes.is_empty() {
            return None;
        }
        nodes.sort_unstable();
        let owned = nodes.iter().copied().collect::<HashSet<_>>();
        let mut boundary = HashSet::new();
        let mut exports = outputs.to_vec();
        let requested = outputs.iter().copied().collect::<HashSet<_>>();
        for &id in &nodes {
            let node = g.node(id);
            if !node.is_default_domain() || node.has_runtime_artifact() || !claimed.insert(id) {
                return None;
            }
            for input in node.input_values() {
                let value = g.value(input);
                if g.is_initializer(input) && value.is_graph_input() {
                    return None;
                }
                if sources.contains_key(&input) || g.is_initializer(input) {
                    boundary.insert(input);
                } else if !owned.contains(&value.producer()?) {
                    return None;
                }
            }
            // Export a shared residual at its first computation only.
            for value in node.output_values() {
                if !requested.contains(&value)
                    && (g.value(value).is_graph_output()
                        || g.consumers(value).iter().any(|id| !owned.contains(id)))
                {
                    exports.push(value);
                }
            }
        }
        for &id in outputs {
            if !owned.contains(&g.value(id).producer()?) {
                return None;
            }
        }
        let (mut initializers, mut input_ids): (Vec<_>, Vec<_>) =
            boundary.into_iter().partition(|&id| g.is_initializer(id));
        initializers.sort_unstable();
        input_ids.sort_unstable();
        let mut names = HashSet::new();
        for &id in input_ids.iter().chain(&exports) {
            let name = g.value(id).name.as_deref()?;
            if name.is_empty() || !names.insert(name) {
                return None;
            }
        }
        let inputs = input_ids
            .iter()
            .map(|id| sources.get(id).cloned())
            .collect::<Option<_>>()?;
        Some(Self {
            source: g,
            nodes,
            input_ids,
            initializers,
            outputs: exports,
            inputs,
        })
    }
}
