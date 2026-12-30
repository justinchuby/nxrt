//! Schedule a closed region at one existing dispatch. Keep the graph borrowed
//! so neither a stale node ID nor a partially rewritten graph can be admitted.
use super::{Graph, HashMap, NodeId, ValueId};
use std::collections::HashSet;

/// Non-anchor values are private unless the kernel explicitly publishes
/// them (for example paired K and V writes). The anchor retains its ports.
pub(super) struct Candidate {
    anchor: NodeId,
    consumed: Vec<NodeId>,
    published: Vec<ValueId>,
}

impl Candidate {
    pub(super) fn new(anchor: NodeId, nodes: impl IntoIterator<Item = NodeId>) -> Self {
        Self {
            anchor,
            // Some matchers describe the entire replacement including its
            // anchor (notably rotary). Its dispatch must remain scheduled.
            consumed: nodes.into_iter().filter(|&id| id != anchor).collect(),
            published: Vec::new(),
        }
    }
    pub(super) fn publish(mut self, values: impl IntoIterator<Item = ValueId>) -> Self {
        self.published.extend(values);
        self
    }
}

pub(super) struct Selection<'a> {
    graph: &'a Graph,
    positions: HashMap<NodeId, usize>,
    exposed: HashSet<ValueId>,
    anchors: HashSet<NodeId>,
}

impl<'a> Selection<'a> {
    pub(super) fn new(graph: &'a Graph, order: &[NodeId]) -> Self {
        Self {
            graph,
            positions: order
                .iter()
                .copied()
                .enumerate()
                .map(|(i, n)| (n, i))
                .collect(),
            exposed: graph
                .outputs()
                .iter()
                .copied()
                .chain(graph.captured_inputs_by_node().into_values().flatten())
                .collect(),
            anchors: HashSet::new(),
        }
    }

    // Reject a contraction if it hides a live value or crosses a producer
    // or reader in the chosen schedule. Shared external inputs are harmless.
    fn legal(&self, region: &Candidate, skipped: &HashSet<NodeId>) -> bool {
        let g = self.graph;
        let anchor = region.anchor;
        let Some(&at) = self.positions.get(&anchor) else {
            return false;
        };
        let inside = |n| n == anchor || region.consumed.contains(&n);
        if region
            .published
            .iter()
            .any(|&v| !g.value(v).producer().is_some_and(inside))
        {
            return false;
        }
        for id in std::iter::once(anchor).chain(region.consumed.iter().copied()) {
            if skipped.contains(&id)
                || self.anchors.contains(&id)
                || !self.positions.contains_key(&id)
            {
                return false;
            }
            let node = g.node(id);
            if node
                .input_values()
                .filter_map(|v| g.value(v).producer())
                .any(|p| !inside(p) && self.positions[&p] >= at)
            {
                return false;
            }
            for value in node.output_values() {
                let exported = id == anchor || region.published.contains(&value);
                if (!exported && self.exposed.contains(&value))
                    || g.consumers(value).into_iter().any(|reader| {
                        !inside(reader) && (!exported || self.positions[&reader] <= at)
                    })
                {
                    return false;
                }
            }
        }
        true
    }

    /// Policy and legality are both decided before changing ownership.
    pub(super) fn commit(
        &mut self,
        region: Candidate,
        skipped: &mut HashSet<NodeId>,
        enabled: impl FnOnce() -> bool,
    ) -> bool {
        if !self.legal(&region, skipped) || !enabled() {
            return false;
        }
        self.anchors.insert(region.anchor);
        skipped.extend(region.consumed);
        true
    }
}

/// Two proposals can compete for one of the same smaller plans. Consume
/// neither until both are available and the compound lowering is enabled.
pub(super) fn combine<A, B>(
    left: &mut HashMap<NodeId, A>,
    a: NodeId,
    right: &mut HashMap<NodeId, B>,
    b: NodeId,
    enabled: impl FnOnce() -> bool,
) -> Option<(A, B)> {
    if !left.contains_key(&a) || !right.contains_key(&b) || !enabled() {
        return None;
    }
    Some((
        left.remove(&a).expect("checked left participant"),
        right.remove(&b).expect("checked right participant"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Node, static_shape};
    #[test]
    fn competing_upgrades_do_not_drop_the_losing_fallback() {
        let [a, b, c] = [NodeId(0), NodeId(1), NodeId(2)];
        let mut left = HashMap::from([(a, 10), (b, 20)]);
        let mut right = HashMap::from([(c, 30)]);
        assert_eq!(combine(&mut left, a, &mut right, c, || false), None);
        assert_eq!(
            combine(&mut left, b, &mut right, c, || true),
            Some((20, 30))
        );
        assert_eq!(
            combine(&mut left, a, &mut right, c, || panic!(
                "unavailable proposal"
            )),
            None
        );
        assert_eq!(left[&a], 10);
    }

    #[test]
    fn rejection_keeps_smaller_fallback_and_shared_readers_live() {
        let mut g = Graph::new();
        let [x, a, b, c, d] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1])));
        g.add_input(x);
        let [first, reader, last, other] = [(x, a), (a, b), (a, c), (x, d)]
            .map(|(i, o)| g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(i)], vec![o])));
        for v in [a, b, c, d] {
            g.add_output(v);
        }
        let mut plan = Selection::new(&g, &[first, reader, last, other]);
        let mut skipped = HashSet::new();
        // a is public. Even publishing it at last is too late for reader.
        assert!(!plan.commit(Candidate::new(last, [first]), &mut skipped, || true));
        assert!(!plan.commit(
            Candidate::new(last, [first]).publish([a]),
            &mut skipped,
            || true
        ));
        let smaller = || Candidate::new(reader, [first, reader]).publish([a]);
        assert!(!plan.commit(smaller(), &mut skipped, || false));
        assert!(skipped.is_empty());
        assert!(plan.commit(smaller(), &mut skipped, || true));
        assert!(!plan.commit(smaller(), &mut skipped, || true));
        assert!(plan.commit(Candidate::new(other, []), &mut skipped, || true));
        assert_eq!(skipped, HashSet::from([first]));
    }
}
