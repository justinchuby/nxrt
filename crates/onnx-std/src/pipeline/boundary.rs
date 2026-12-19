use super::{Incompatible, Result};
use nxrt_ir::{Graph, NodeId, ValueId};
use std::collections::{BTreeSet, HashSet};

pub(super) fn check_values<'a>(
    source: &Graph,
    candidate: &Graph,
    values: impl Iterator<Item = &'a ValueId>,
) -> Result<()> {
    for &id in values {
        let (Some(before), Some(after)) = (source.try_value(id), candidate.try_value(id)) else {
            return Err(Incompatible(format!("missing boundary value {id:?}")));
        };
        if before.name != after.name
            || before.declared_type != after.declared_type
            || before
                .tensor_dtype()
                .is_some_and(|d| Some(d) != after.tensor_dtype())
            || before
                .tensor_shape()
                .is_some_and(|s| Some(s) != after.tensor_shape())
            || before.device != after.device
            || before.layout != after.layout
            || source.is_initializer(id) != candidate.is_initializer(id) && before.is_graph_input()
        {
            return Err(Incompatible(format!(
                "boundary contract changed for {:?} ({id:?})",
                before.name
            )));
        }
    }
    Ok(())
}

// Include captures in both directions. A cut with an external path from one
// member to another would create a cycle when contracted into one kernel.
pub(super) fn boundary(
    graph: &Graph,
    nodes: &BTreeSet<NodeId>,
    internal_constants: bool,
) -> Result<(BTreeSet<ValueId>, BTreeSet<ValueId>)> {
    // Graph::captured_inputs_by_node uses indexed bodies. Hand-built IR
    // can carry only inline bodies. Never silently omit those dependencies.
    let mut scopes = vec![graph];
    while let Some(scope) = scopes.pop() {
        for n in scope.nodes().values() {
            for (name, attr) in &n.attributes {
                use nxrt_ir::{Attribute, GraphAttribute};
                let missing = match attr {
                    Attribute::Graph(_) => scope
                        .subgraph(n.id(), &GraphAttribute::single(name))
                        .is_none(),
                    Attribute::Graphs(list) => (0..list.len()).any(|i| {
                        scope
                            .subgraph(n.id(), &GraphAttribute::element(name, i))
                            .is_none()
                    }),
                    _ => false,
                };
                if missing {
                    return Err(Incompatible(format!(
                        "index inline body {name} of {:?} before claiming a partition",
                        n.id()
                    )));
                }
            }
        }
        scopes.extend(scope.subgraphs().values());
    }
    let captures = graph.captured_inputs_by_node();
    let mut inputs = BTreeSet::new();
    let mut outputs = BTreeSet::new();
    let mut pending = Vec::new();
    let mut visited = HashSet::new();
    let external_captures = captures
        .iter()
        .filter(|(owner, _)| !nodes.contains(owner))
        .flat_map(|(_, values)| values.iter().copied())
        .collect::<HashSet<_>>();
    for &id in nodes {
        let Some(node) = graph.try_node(id) else {
            return Err(Incompatible(format!("missing source node {id:?}")));
        };
        for value in node
            .input_values()
            .chain(captures.get(&id).into_iter().flatten().copied())
        {
            if let Some(producer) = graph.value(value).producer() {
                if nodes.contains(&producer) {
                    continue;
                }
                pending.push(producer);
            }
            if !internal_constants || !graph.is_constant_initializer(value) {
                inputs.insert(value);
            }
        }
        for value in node.output_values() {
            if graph.value(value).is_graph_output()
                || external_captures.contains(&value)
                || graph.consumers(value).iter().any(|id| !nodes.contains(id))
            {
                outputs.insert(value);
            }
        }
    }
    while let Some(id) = pending.pop() {
        if !visited.insert(id) {
            continue;
        }
        if nodes.contains(&id) {
            return Err(Incompatible(format!(
                "contracting this partition would create a cycle through {id:?}"
            )));
        }
        pending.extend(
            graph
                .node(id)
                .input_values()
                .chain(captures.get(&id).into_iter().flatten().copied())
                .filter_map(|v| graph.value(v).producer()),
        );
    }
    Ok((inputs, outputs))
}
