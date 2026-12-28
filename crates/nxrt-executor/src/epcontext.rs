//! Restore compiled contexts on the providers that own their source keys.

use std::collections::{HashMap, hash_map::Entry};
use std::hash::{Hash, Hasher};
use std::path::Path;

use nxrt_ep_api::{
    EpContext, EpContextRegistry, EpError, EpId, ExecutionProvider, build_ep_context_registry,
};
use nxrt_ir::{Graph, NodeId};
use nxrt_loader::{
    EpContextBlob, EpContextNode, WeightStore, ep_context_nodes, resolve_ep_context,
};

use crate::{PreparationError, Result};

/// Outcome of the EPContext consume pass over a graph.
///
/// [`handled`](Self::handled) lists the nodes dispatched by the explicit
/// provider restore API. Session construction uses [`bind_ep_context_nodes`]
/// to acquire executable nodes with graph-local lifetimes.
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
/// Supply the graph's weight store for package-backed contexts.
/// Returns the set of handled node ids. This does not build an executable graph.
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
    weights: Option<&WeightStore>,
    eps: &[(EpId, &dyn ExecutionProvider)],
) -> Result<EpContextPlacement> {
    dispatch_contexts(graph, model_dir, weights, eps, |ep, ctx| {
        ep.load_context(ctx)?;
        Ok(())
    })
}

/// Bind native contexts to executable nodes. Only rewrite the source after
/// every binary and every replacement boundary has been admitted.
pub fn bind_ep_context_nodes(
    graph: &mut Graph,
    model_dir: &Path,
    weights: &WeightStore,
    eps: &[(EpId, &dyn ExecutionProvider)],
    session: Option<&nxrt_ep_api::SharedWeightSessionGuard>,
) -> Result<()> {
    let mut groups = Vec::new();
    dispatch_contexts(graph, model_dir, Some(weights), eps, |ep, ctx| {
        let nodes = ep.bind_context(graph, ctx, session)?;
        if nodes.len() != ctx.covered_nodes.len() {
            return Err(PreparationError::Internal(format!(
                "{} returned {} executable nodes for {} EPContext occurrences; bind each occurrence exactly once",
                ep.name(),
                nodes.len(),
                ctx.covered_nodes.len()
            )));
        }
        for (&id, replacement) in ctx.covered_nodes.iter().zip(nodes) {
            let original = graph.node(id);
            if replacement.domain() != nxrt_ir::RUNTIME_DOMAIN
                || replacement.inputs() != original.inputs()
                || replacement.outputs() != original.outputs()
            {
                return Err(PreparationError::Internal(format!(
                    "{} returned an invalid binding for EPContext {id:?}; use a private node with the same ordered inputs and outputs",
                    ep.name()
                )));
            }
            groups.push((vec![id], replacement));
        }
        Ok(())
    })?;
    if !groups.is_empty() {
        graph.ensure_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        graph.replace_node_groups(groups, &graph.outputs().iter().copied().collect());
    }
    Ok(())
}

// Keep one mapping or graph borrow per unique binary. A duplicate key
// releases its mapping immediately. Storage kind and path do not participate
// in equality, so an embedded primary can share with a sidecar.
struct Payload<'g>(EpContextBlob<'g>);

impl Hash for Payload<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.bytes().hash(state);
    }
}

impl PartialEq for Payload<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0.bytes() == other.0.bytes()
    }
}

impl Eq for Payload<'_> {}

struct Pending<'a, 'g> {
    ep: &'a dyn ExecutionProvider,
    primary: &'a EpContextNode<'g>,
    covered: Vec<NodeId>,
    payload: Option<EpContextBlob<'g>>,
}

fn dispatch_contexts(
    graph: &Graph,
    model_dir: &Path,
    weights: Option<&WeightStore>,
    eps: &[(EpId, &dyn ExecutionProvider)],
    mut dispatch: impl FnMut(&dyn ExecutionProvider, &EpContext<'_>) -> Result<()>,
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
    let mut pending = Vec::new();
    for node in nodes.iter().filter(|n| n.main_context) {
        let ep = claim_ep(&registry, &ep_by_id, node)?;
        node.validate_target()?;
        let payload = Payload(match weights {
            Some(store) => store.resolve_ep_context(model_dir, node)?,
            None => resolve_ep_context(model_dir, node)?,
        });
        let index = match payloads.entry((node.source, payload)) {
            Entry::Vacant(entry) => {
                let index = pending.len();
                entry.insert(index);
                pending.push(Pending {
                    ep,
                    primary: node,
                    covered: vec![node.node],
                    payload: None,
                });
                index
            }
            Entry::Occupied(entry) => {
                let index = *entry.get();
                let group = &mut pending[index];
                check_target(group.primary, node)?;
                group.covered.push(node.node);
                index
            }
        };
        // Self-contained primaries can reuse a name. Only a reference
        // needs a unique source/name lookup.
        primaries
            .entry((node.source, node.partition_name))
            .and_modify(|owner| {
                if *owner != Some(index) {
                    *owner = None;
                }
            })
            .or_insert(Some(index));
        handled.push(node.node);
    }

    for node in nodes.iter().filter(|n| !n.main_context) {
        claim_ep(&registry, &ep_by_id, node)?;
        node.validate_target()?;
        let index = primaries
            .get(&(node.source, node.partition_name))
            .ok_or_else(|| PreparationError::DanglingEpContext {
                source_key: node.source.map(str::to_owned),
                partition_name: node.partition_name.map(str::to_owned),
            })?;
        let index = index.ok_or_else(|| nxrt_loader::LoaderError::EpContext(format!(
            "reference {:?} has multiple binaries for source {:?} partition {:?}; use distinct partition names",
            node.node, node.source, node.partition_name
        )))?;
        let group = &mut pending[index];
        check_target(group.primary, node)?;
        group.covered.push(node.node);
        handled.push(node.node);
    }

    // Transfer the owners back into first-declaration order. All target
    // and reference checks finish before the first provider callback.
    for ((_, Payload(blob)), index) in payloads {
        pending[index].payload = Some(blob);
    }
    for Pending {
        ep,
        primary: node,
        covered,
        payload,
    } in pending
    {
        let blob = payload.ok_or_else(|| PreparationError::Internal(format!(
            "lost the resolved EPContext payload for primary {:?} before dispatch to {}. Report this executor error",
            node.node, ep.name()
        )))?;
        let ctx = EpContext::new(
            ep.name(),
            node.sdk_version.unwrap_or_default(),
            blob.bytes(),
            covered,
            node.hardware_architecture.unwrap_or_default(),
        );
        dispatch(ep, &ctx)?;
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
