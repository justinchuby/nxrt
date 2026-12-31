//! Reserve disjoint replacements on one source revision. Discovery sees
//! only the immutable graph. Drop the selection before committing calls
//! or materializing fresh literals and helper nodes.
use super::{Candidate, Selection};
use nxrt_ir::{
    Graph, Node, NodeId, ValueId,
    graph_rewrite::{OptimizerError, Result},
};
use std::collections::HashSet;

// Both installation modes share the same lazy topology and ownership
// checks. No schedule is built for an empty stage.
struct Reservations<'g> {
    graph: &'g Graph,
    selection: Option<Selection<'g>>,
    skipped: HashSet<NodeId>,
}

impl<'g> Reservations<'g> {
    fn new(graph: &'g Graph) -> Self {
        Self {
            graph,
            selection: None,
            skipped: HashSet::new(),
        }
    }
    fn reserve(
        &mut self,
        members: &mut [NodeId],
        inputs: &[Option<ValueId>],
        outputs: &[ValueId],
    ) -> Result<bool> {
        if self.selection.is_none() {
            let order = self
                .graph
                .topological_order()
                .map_err(|e| OptimizerError::from(vec![e]))?;
            self.selection = Some(Selection::new(self.graph, &order));
        }
        let selection = self.selection.as_mut().expect("initialized above");
        Ok(selection.reserve_boundary(members, inputs, outputs, &mut self.skipped))
    }
}

pub struct Replacements<'g> {
    reservations: Reservations<'g>,
    domain: &'g str,
    revision: u64,
    groups: Vec<(Vec<NodeId>, Node)>,
}

/// Install selected calls together and return the number installed. The
/// provider owns the operator semantics, including any internalized literals.
pub fn rewrite_batch(
    graph: &mut Graph,
    domain: &str,
    revision: u64,
    prepare: impl FnOnce(&Graph, &mut Replacements<'_>) -> Result<()>,
) -> Result<usize> {
    if graph.opset_import(domain).is_some_and(|v| v != revision) {
        return Ok(0);
    }
    let mut batch = Replacements {
        reservations: Reservations::new(graph),
        domain,
        revision,
        groups: Vec::new(),
    };
    prepare(graph, &mut batch)?;
    let count = batch.groups.len();
    if count != 0 {
        graph.try_replace_node_groups(batch.groups, Some((domain, revision)))?;
    }
    Ok(count)
}

impl Replacements<'_> {
    /// Reserve every member or none. A provider can try a smaller region
    /// immediately on decline. Retain schema port order even when members
    /// occur in a different topological order.
    pub fn offer(&mut self, members: Vec<NodeId>, replacement: Node) -> Result<bool> {
        self.reserve(members, replacement, None)
    }

    /// Retain an existing member's slot when external placement is keyed by
    /// that definition. This does not preserve any analysis of the old node.
    /// The caller must prove the placement still applies to the replacement.
    pub fn offer_at(
        &mut self,
        slot: NodeId,
        members: Vec<NodeId>,
        replacement: Node,
    ) -> Result<bool> {
        if !members.contains(&slot) {
            return Ok(false);
        }
        self.reserve(members, replacement, Some(slot))
    }

    fn reserve(
        &mut self,
        mut members: Vec<NodeId>,
        replacement: Node,
        slot: Option<NodeId>,
    ) -> Result<bool> {
        if members.is_empty()
            || replacement.domain() != self.domain
            || replacement.has_runtime_artifact()
            || !replacement.overload.is_empty()
            || replacement
                .version
                .is_some_and(|v| u64::try_from(v).ok() != Some(self.revision))
        {
            return Ok(false);
        }
        let outputs: Vec<_> = replacement.output_values().collect();
        if !self
            .reservations
            .reserve(&mut members, replacement.inputs(), &outputs)?
        {
            return Ok(false);
        }
        if let Some(slot) = slot {
            let index = members
                .iter()
                .position(|&id| id == slot)
                .expect("checked member");
            members[index..].rotate_left(1);
        }
        self.groups.push((members, replacement));
        Ok(true)
    }
}

/// Disjoint regions that require new literals or helper calls. Store only
/// small descriptors here so providers can stream large weights at install.
pub struct Materializations<'g, P> {
    reservations: Reservations<'g>,
    plans: Vec<P>,
}

impl<P> Materializations<'_, P> {
    /// The plan must preserve these boundary IDs. Member order is independent
    /// of schema order. Rejection leaves other offers eligible.
    pub fn offer(
        &mut self,
        mut members: Vec<NodeId>,
        inputs: &[Option<ValueId>],
        outputs: &[ValueId],
        plan: P,
    ) -> Result<bool> {
        if !self.reservations.reserve(&mut members, inputs, outputs)? {
            return Ok(false);
        }
        self.plans.push(plan);
        Ok(true)
    }
}

/// Complete all fallible discovery before editing. The provider may decline
/// an unavailable literal at installation (false, with no edits). Otherwise
/// it may only replace its own members, add fresh definitions and collect
/// their orphaned literals. Keep every boundary ID and its metadata intact.
/// This is a streaming install, without rollback of provider programming
/// errors. Prefer rewrite_batch for contractions to a single existing call.
pub fn materialize_batch<P>(
    graph: &mut Graph,
    discover: impl FnOnce(&Graph, &mut Materializations<'_, P>) -> Result<()>,
    mut install: impl FnMut(&mut Graph, P) -> bool,
) -> Result<usize> {
    let plans = {
        let mut batch = Materializations {
            reservations: Reservations::new(graph),
            plans: Vec::new(),
        };
        discover(graph, &mut batch)?;
        batch.plans
    };
    let mut installed = 0;
    for plan in plans {
        installed += usize::from(install(graph, plan));
    }
    if installed != 0 {
        graph.validate().map_err(OptimizerError::from)?;
    }
    Ok(installed)
}

/// Check a single immediate replacement that also creates initializers or
/// helper nodes. The caller must preserve the declared boundary and repeat
/// selection after any mutation. Only immutable literals may disappear.
pub fn can_materialize(
    graph: &Graph,
    mut members: Vec<NodeId>,
    inputs: &[Option<ValueId>],
    outputs: &[ValueId],
) -> bool {
    Reservations::new(graph)
        .reserve(&mut members, inputs, outputs)
        .unwrap_or(false)
}

impl Selection<'_> {
    fn reserve_boundary(
        &mut self,
        members: &mut [NodeId],
        inputs: &[Option<ValueId>],
        outputs: &[ValueId],
        skipped: &mut HashSet<NodeId>,
    ) -> bool {
        let g = self.graph;
        if members.is_empty() || members.iter().any(|id| !self.positions.contains_key(id)) {
            return false;
        }
        // Use a deterministic order for validation and duplicate detection.
        members.sort_unstable_by_key(|id| std::cmp::Reverse(self.positions[id]));
        if members.windows(2).any(|ids| ids[0] == ids[1]) {
            return false;
        }

        if outputs.is_empty()
            || outputs.iter().enumerate().any(|(i, &v)| {
                outputs[..i].contains(&v)
                    || !g
                        .try_value(v)
                        .and_then(|v| v.producer())
                        .is_some_and(|id| members.contains(&id))
            })
            || inputs.iter().flatten().copied().any(|v| {
                !members
                    .iter()
                    .any(|&id| g.node(id).inputs().contains(&Some(v)))
                    || g.value(v)
                        .producer()
                        .is_some_and(|id| members.contains(&id))
            })
        {
            return false;
        }
        // Never specialize a caller-provided input away. The provider
        // proves any omitted literal values and reconstruction semantics.
        if members.iter().any(|&id| {
            let node = g.node(id);
            node.has_runtime_artifact()
                || node.input_values().any(|v| {
                    !inputs.contains(&Some(v))
                        && !g.value(v).producer().is_some_and(|p| members.contains(&p))
                        && !g.is_constant_initializer(v)
                })
        }) {
            return false;
        }
        // Selection normally preserves every anchor output. A replacement
        // can drop optional ports, so explicitly check those too.
        for &anchor in members.iter() {
            let node = g.node(anchor);
            if !node.output_values().any(|v| outputs.contains(&v))
                || node.output_values().any(|v| {
                    !outputs.contains(&v)
                        && (self.exposed(v)
                            || g.consumers(v).iter().any(|id| !members.contains(id)))
                })
            {
                continue;
            }
            let candidate =
                Candidate::new(anchor, members.iter().copied()).publish(outputs.iter().copied());
            if self.commit(candidate, skipped, || true) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, graph_rewrite::OptimizerError};

    #[test]
    fn streaming_materialization_reserves_once_and_counts_only_installs() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, a, b] = std::array::from_fn(|_| graph.create_value(DataType::Float32, vec![]));
        graph.add_input(x);
        let left = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![a]));
        let right = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(a)], vec![b]));
        graph.add_output(b);
        let failed = materialize_batch(
            &mut graph,
            |_, batch| {
                assert!(batch.offer(vec![left], &[Some(x)], &[a], left)?);
                Err(OptimizerError::Fusion(
                    "injected failure after discovery".into(),
                ))
            },
            |_, _| panic!("discovery errors must precede all edits"),
        );
        assert!(failed.is_err());
        let count = materialize_batch(
            &mut graph,
            |_, batch| {
                assert!(!batch.offer(vec![left], &[], &[a], left)?);
                assert!(batch.offer(vec![left], &[Some(x)], &[a], left)?);
                assert!(!batch.offer(vec![left, right], &[Some(x)], &[b], right)?);
                assert!(batch.offer(vec![right], &[Some(a)], &[b], right)?);
                Ok(())
            },
            |g, id| {
                if id == left {
                    return false;
                }
                let mut node = g.node(id).clone();
                node.name = "installed".into();
                g.replace_node(id, node);
                true
            },
        )
        .unwrap();
        assert_eq!(count, 1);
        assert_eq!(graph.node(right).name, "installed");
    }

    #[test]
    fn batch_preserves_live_ports_and_discards_failed_preparation() {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, a, b, y, z] = std::array::from_fn(|_| g.create_value(DataType::Float32, vec![]));
        g.add_input(x);
        let split = g.insert_node(Node::new(NodeId(0), "Split", vec![Some(x)], vec![a, b]));
        let left = g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(a)], vec![y]));
        let right = g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(b)], vec![z]));
        g.set_outputs(vec![z, y]);
        assert!(can_materialize(&g, vec![split], &[Some(x)], &[a, b]));
        assert!(!can_materialize(&g, vec![split], &[], &[a, b]));
        assert!(!can_materialize(&g, vec![split], &[Some(x)], &[b]));
        let pair = |inputs, outputs| {
            let mut n = Node::new(NodeId(0), "Pair", inputs, outputs);
            n.set_domain("test.provider");
            n
        };
        let offer = |batch: &mut Replacements<'_>| {
            batch.offer(vec![right, split, left], pair(vec![Some(x)], vec![y, z]))
        };
        let failed = rewrite_batch(&mut g, "test.provider", 1, |_, batch| {
            assert!(offer(batch)?);
            Err(OptimizerError::Fusion("cancel batch".into()))
        });
        assert!(failed.is_err());
        assert_eq!(g.num_nodes(), 3);
        assert_eq!(g.opset_import("test.provider"), None);
        let hits = rewrite_batch(&mut g, "test.provider", 1, |_, batch| {
            assert!(!batch.offer(vec![split], pair(vec![Some(x)], vec![a]))?);
            assert!(!batch.offer(vec![left, split], pair(vec![Some(x)], vec![y]))?);
            for (input, outputs) in [(a, vec![y, z]), (x, vec![y, y]), (x, vec![y, x])] {
                assert!(!batch.offer(vec![left, right, split], pair(vec![Some(input)], outputs))?);
            }
            assert!(!batch.offer_at(right, vec![left], pair(vec![Some(a)], vec![y]))?);
            assert!(batch.offer_at(
                left,
                vec![left, right, split],
                pair(vec![Some(x)], vec![y, z])
            )?);
            assert!(!offer(batch)?);
            Ok(())
        })
        .unwrap();
        assert_eq!(hits, 1);
        assert_eq!(g.num_nodes(), 1);
        assert_eq!(g.outputs(), [z, y]);
        assert_eq!(g.value(y).producer(), Some(left));
        assert_eq!(g.value(z).producer(), Some(left));
        assert_eq!(
            g.nodes().values().next().unwrap().outputs(),
            [Some(y), Some(z)]
        );
        assert!(g.try_value(a).is_none() && g.try_value(b).is_none());
    }
}
