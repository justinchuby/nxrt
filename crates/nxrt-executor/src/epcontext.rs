//! Restore compiled contexts on the providers that own their source keys.

use std::collections::{HashMap, hash_map::Entry};
use std::path::Path;

use nxrt_ep_api::{
    EpContext, EpContextRegistry, EpError, EpId, ExecutionProvider, build_ep_context_registry,
};
use nxrt_ir::{Graph, NodeId};
use nxrt_loader::{EpContextNode, ep_context_nodes, resolve_ep_context};

use crate::{PreparationError, Result};

/// Outcome of the EPContext consume pass over a graph.
///
/// [`handled`](Self::handled) lists the EPContext nodes that bypassed placement
/// and were restored (or resolved as a reference) through their owning EP. The
/// executor skips exactly these nodes — they are pre-compiled and must never be
/// run as ordinary kernels.
#[derive(Clone, Debug, Default)]
pub struct EpContextPlacement {
    /// EPContext node ids that were dispatched to an EP (bypassing placement).
    pub handled: Vec<NodeId>,
}

impl EpContextPlacement {
    /// Whether the graph contained (and this pass handled) any EPContext nodes.
    pub fn is_empty(&self) -> bool {
        self.handled.is_empty()
    }
}

/// Consume every `com.microsoft::EPContext` node in `graph`.
///
/// Builds the `source`-keyed [`EpContextRegistry`] from `eps`
/// ([`build_ep_context_registry`] — propagating
/// [`EpError::DuplicateContextSource`] if two EPs claim one key), then for each
/// EPContext node claims the owning EP by its `source` attribute, maps the
/// loader blob + node attributes into the runtime [`EpContext`], and calls
/// [`ExecutionProvider::load_context`]. `main_context=1` primaries load first
/// (deduplicating identical payloads); `main_context=0` references resolve
/// against an already-loaded primary by (`source`, `partition_name`) with no
/// second blob load.
///
/// `model_dir` is the directory of the ONNX model file, needed to resolve
/// `embed_mode=0` external blob paths (identical policy to external weights).
/// Returns the set of handled node ids so the executor can bypass them.
///
/// # Errors
///
/// * [`EpError::DuplicateContextSource`] — two EPs declare the same `source` key.
/// * [`EpError::NoEpForContext`] — a node's `source` matches no registered EP.
/// * [`PreparationError::DanglingEpContext`] — a `main_context=0` reference has no
///   matching primary.
/// * loader errors from [`resolve_ep_context`] (missing payload, bad external
///   path), and any EP error from [`ExecutionProvider::load_context`].
pub fn restore_ep_context_nodes(
    graph: &Graph,
    model_dir: &Path,
    eps: &[(EpId, &dyn ExecutionProvider)],
) -> Result<EpContextPlacement> {
    let nodes: Vec<EpContextNode<'_>> = ep_context_nodes(graph).collect();
    if nodes.is_empty() {
        return Ok(EpContextPlacement::default());
    }

    // Model-agnostic dispatch table: keys come only from each EP's
    // `context_source_keys()`; no vendor name is ever hardcoded.
    let registry = build_ep_context_registry(eps.iter().copied())?;
    let ep_by_id: HashMap<EpId, &dyn ExecutionProvider> = eps.iter().copied().collect();

    // Resolve all declarations before mutating a provider. Equal bytes can
    // share a load only if both primaries declare the same target.
    let mut handled = Vec::with_capacity(nodes.len());
    let mut primaries = HashMap::new();
    let mut payloads = HashMap::new();
    for node in nodes.iter().filter(|n| n.main_context) {
        let ep = claim_ep(&registry, &ep_by_id, node)?;
        node.validate_target()?;
        if let Some(previous) = primaries.insert((node.source, node.partition_name), node) {
            check_target(previous, node)?;
        }
        let bytes = resolve_ep_context(model_dir, node)?.into_bytes();
        match payloads.entry((node.source, bytes)) {
            Entry::Vacant(entry) => {
                entry.insert((handled.len(), ep, node));
            }
            Entry::Occupied(entry) => check_target(entry.get().2, node)?,
        }
        handled.push(node.node);
    }

    for node in nodes.iter().filter(|n| !n.main_context) {
        claim_ep(&registry, &ep_by_id, node)?;
        node.validate_target()?;
        let primary = primaries
            .get(&(node.source, node.partition_name))
            .ok_or_else(|| PreparationError::DanglingEpContext {
                source_key: node.source.map(str::to_owned),
                partition_name: node.partition_name.map(str::to_owned),
            })?;
        check_target(primary, node)?;
        handled.push(node.node);
    }

    // Move the unique buffers into the provider calls in graph order.
    let mut pending: Vec<_> = payloads.into_iter().collect();
    pending.sort_unstable_by_key(|(_, (order, _, _))| *order);
    for ((_, bytes), (_, ep, node)) in pending {
        ep.load_context(&EpContext::new(
            ep.name(),
            node.sdk_version.unwrap_or_default(),
            bytes,
            vec![node.node],
            node.hardware_architecture.unwrap_or_default(),
        ))?;
    }

    Ok(EpContextPlacement { handled })
}

/// References may inherit omitted attributes from their primary.
fn check_target(primary: &EpContextNode<'_>, node: &EpContextNode<'_>) -> Result<()> {
    for (field, expected, actual) in [
        ("ep_sdk_version", primary.sdk_version, node.sdk_version),
        (
            "hardware_architecture",
            primary.hardware_architecture,
            node.hardware_architecture,
        ),
    ] {
        if (node.main_context || actual.is_some()) && actual != expected {
            return Err(nxrt_loader::LoaderError::EpContext(format!(
                "nodes {:?} and {:?} disagree on {field} ({expected:?} vs {actual:?}); re-export the context for one target",
                primary.node, node.node
            )).into());
        }
    }
    Ok(())
}

/// Resolve the EP that owns `node` by its `source` key. An unclaimed
/// node is a clear [`EpError::NoEpForContext`] naming the missing source, never
/// a guess.
fn claim_ep<'e>(
    registry: &EpContextRegistry,
    ep_by_id: &HashMap<EpId, &'e dyn ExecutionProvider>,
    node: &EpContextNode<'_>,
) -> Result<&'e dyn ExecutionProvider> {
    let ep_id = registry
        .claim(node.source)
        .ok_or_else(|| EpError::NoEpForContext {
            source_key: node.source.map(str::to_owned),
        })?;
    // The registry only ever holds ids from `eps`, so this lookup is total; a
    // miss would be an internal inconsistency.
    ep_by_id.get(&ep_id).copied().ok_or_else(|| {
        PreparationError::Internal(format!(
            "EPContext registry returned unknown Ep id {ep_id:?} for source {:?}",
            node.source
        ))
    })
}
/// Reject node-local opsets that would be lost in an EPContext export.
pub fn validate_ep_context_opsets(graph: &Graph) -> Result<()> {
    if let Some((node, node_version)) = graph.conflicting_opset() {
        let graph_version = graph.opset_import(node.domain());
        return Err(PreparationError::EpContextMixedNodeVersion {
            op_type: node.op_type.clone(),
            node: if node.name.is_empty() {
                format!("#{}", node.id().0)
            } else {
                node.name.clone()
            },
            domain: if node.domain().is_empty() {
                "ai.onnx".to_string()
            } else {
                node.domain().to_owned()
            },
            node_version,
            graph_version: graph_version.map_or_else(|| "missing".to_string(), |v| v.to_string()),
        });
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ep_context_export_rejects_mixed_node_version() {
        let mut graph = nxrt_ir::Graph::new();
        graph.set_opset_import(String::new(), 21);
        let x =
            graph.create_named_value("x", nxrt_ir::DataType::Float32, nxrt_ir::static_shape([2]));
        let y =
            graph.create_named_value("y", nxrt_ir::DataType::Float32, nxrt_ir::static_shape([2]));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = nxrt_ir::Node::new(nxrt_ir::NodeId(0), "Swish", vec![Some(x)], vec![y]);
        node.version = Some(24);
        graph.insert_node(node);

        let err = validate_ep_context_opsets(&graph).unwrap_err();
        assert!(matches!(
            err,
            PreparationError::EpContextMixedNodeVersion {
                op_type,
                node_version: 24,
                graph_version,
                ..
            } if op_type == "Swish" && graph_version == "21"
        ));
    }
}
