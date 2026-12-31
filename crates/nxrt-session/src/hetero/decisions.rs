//! Classify placement, explain conflicts and authorize fallback.

use super::*;

/// Outcome of classifying a graph against an ordered provider set for the
/// default session build path.
#[derive(Debug)]
pub enum PlacementDecision {
    /// A single provider can use direct ports without a routing table.
    SingleProvider(EpId),
    /// The session needs explicit region ports or transfers.
    Heterogeneous(Box<HeterogeneousPlan>),
}

/// Classify `graph` against `providers` (priority order, front = highest).
///
/// A whole owner with direct ports may handle dynamic interiors. Staging
/// inputs on that device does not require routing. Managed Host outputs can
/// still need a routed plan even when every node has the same owner. Every
/// extracted region must have permission to execute independently.
pub fn classify_placement(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
) -> Result<PlacementDecision> {
    let source = placement_source(graph, providers, limits, executor_owns_node)?;
    match place_regions(source, providers, None)? {
        ControlFlow::Continue(decision) => Ok(decision),
        ControlFlow::Break(placement_summary) => {
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
        }
    }
}

/// A provider may require a closed region instead of standalone extraction.
/// Keep that refusal separate from invalid sources and boundary errors.
pub(crate) fn place_regions(
    (graph, legalized): (Cow<'_, Graph>, bool),
    providers: &[ProviderPlacement],
    checked: Option<geometry::ValidatedSource<'_>>,
) -> Result<ControlFlow<String, PlacementDecision>> {
    let (selection, cache) = standalone_regions(&graph, providers)?;
    let direct = match &selection {
        PriorityRegionSelection::Whole(slot)
            if slot.provider.device_id().is_host_accessible()
                || crate::executor::host_strings::producerless_string_outputs(&graph)
                    .next()
                    .is_none() =>
        {
            Some(slot.ep)
        }
        PriorityRegionSelection::Cover(regions) if regions.is_empty() => Some(providers[0].ep),
        _ => None,
    };
    if let Some(ep) = direct {
        return Ok(ControlFlow::Continue(PlacementDecision::SingleProvider(ep)));
    }
    if !checked.is_some_and(|source| std::ptr::eq(source.0, graph.as_ref())) {
        validate_execution_subset(&graph)?;
    }
    let regions = selection.into_cover(&graph, &cache);
    let plan = select_placement_regions(&graph, regions, providers)?;
    Box::new(plan).admit_ordered_split(graph, legalized, providers)
}

impl HeterogeneousPlan {
    pub(crate) fn admit_ordered_split(
        mut self: Box<Self>,
        graph: Cow<'_, Graph>,
        legalized: bool,
        providers: &[ProviderPlacement],
    ) -> Result<ControlFlow<String, PlacementDecision>> {
        let source = self.legalized_graph.as_deref().unwrap_or(&graph);
        if let Some(reason) = self.standalone_conflict(source, providers)? {
            return Ok(ControlFlow::Break(reason));
        }
        if legalized {
            self.legalized_graph = Some(Arc::new(graph.into_owned()));
        }
        Ok(ControlFlow::Continue(PlacementDecision::Heterogeneous(
            self,
        )))
    }

    /// Check the physical copies left after allocation sharing. Opaque
    /// compiled ports have a separate contract checked by plan_transfers.
    pub(super) fn standalone_conflict(
        &self,
        graph: &Graph,
        providers: &[ProviderPlacement],
    ) -> Result<Option<String>> {
        let provider = |ep| host_provider(providers, ep);
        if let Some(reason) = host_exclusive_conflict(&self.partitions, provider) {
            return Ok(Some(reason));
        }
        if let Some(reason) = extracted_graph_claim_conflict(graph, &self.partitions, provider)? {
            return Ok(Some(reason));
        }
        for edge in &self.transfers {
            if let Err(reason) = edge.buffer_copy() {
                return Ok(Some(reason));
            }
        }
        Ok(None)
    }
}

/// Only a static geometry refusal can be retried against closed region boundaries.
pub(crate) fn standalone_shape_refusal(graph: &Graph) -> Result<Option<String>> {
    validate_mixed_tensor_graph(graph)?;
    match validate_static_values(graph, graph.values().keys()) {
        Ok(()) => Ok(None),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
            Ok(Some(placement_summary))
        }
        Err(error) => Err(error),
    }
}

pub(super) fn validate_extracted_graph_claims<'a>(
    graph: &Graph,
    regions: &[Partition],
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Result<()> {
    if let Some(placement_summary) = extracted_graph_claim_conflict(graph, regions, provider)? {
        return Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary });
    }
    Ok(())
}

fn extracted_graph_claim_conflict<'a>(
    graph: &Graph,
    regions: &[Partition],
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Result<Option<String>> {
    let mut claims = HashMap::new();
    for region in regions {
        if region.execution != PartitionExecution::Extracted {
            continue;
        }
        let provider = provider(region.ep).ok_or_else(|| {
            SessionError::Internal(format!(
                "selected extracted region references missing EpId({}); rebuild the cover with its offering providers",
                region.ep.0
            ))
        })?;
        let provider_claims = match claims.entry(region.ep) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => entry.insert(
                nxrt_ep_api::GraphKernelClaims::query(provider.as_ref(), graph)?,
            ),
        };
        if let Some(&node) = region
            .nodes
            .iter()
            .find(|&&node| provider_claims.contains(node))
        {
            return Ok(Some(format!(
                "provider '{}' has a graph-backed claim for selected source node #{} ({}); assign the node elsewhere, use a closed compiled offer, or keep the graph on one provider",
                provider.name(),
                node.0,
                graph.node(node).op_type,
            )));
        }
    }
    Ok(None)
}

/// Human-readable, per-op placement summary for diagnostics and fail-closed
/// errors. Names the op classes forced onto every non-primary (fallback)
/// provider so the operator forcing a split is visible without a GPU.
pub fn placement_summary(
    plan: &HeterogeneousPlan,
    graph: &Graph,
    providers: &[ProviderPlacement],
) -> String {
    // Node ids in the plan refer to the legalized graph when function fallback
    // expanded kept ops; use it for op-name lookups so the summary is accurate.
    let graph = plan.legalized_graph.as_deref().unwrap_or(graph);
    // The governed two-provider cover indexes Host first for assembly, but
    // Device is the preferred provider and owns the real execution device.
    let compiled_device = plan
        .partitions
        .iter()
        .find(|part| part.is_compiled_device());
    let primary = compiled_device
        .map(|part| part.ep)
        .or_else(|| providers.first().map(|slot| slot.ep));
    let device_name = |ep: EpId| -> String {
        providers
            .iter()
            .find(|slot| slot.ep == ep)
            .map(|slot| {
                let device = compiled_device
                    .filter(|part| part.ep == ep)
                    .map_or_else(|| slot.provider.device_id(), |part| part.device);
                let mut report = format!(
                    "{} ({}:{})",
                    slot.provider.name(),
                    device.device_type.trace_name(),
                    device.index
                );
                let host_outputs =
                    crate::executor::host_strings::producerless_string_outputs(graph).count();
                if host_outputs != 0 {
                    use std::fmt::Write as _;
                    let _ = write!(
                        report,
                        "; {host_outputs} producerless string output(s) kept on host"
                    );
                }
                report
            })
            .unwrap_or_else(|| format!("ep#{}", ep.0))
    };

    let mut per_ep: BTreeMap<u32, usize> = BTreeMap::new();
    for &ep in plan.node_placement.values() {
        *per_ep.entry(ep.0).or_default() += 1;
    }
    let ep_counts = per_ep
        .iter()
        .map(|(&ep, &count)| format!("{count} node(s) on {}", device_name(EpId(ep))))
        .collect::<Vec<_>>()
        .join(", ");

    let mut fallback_ops: BTreeSet<String> = BTreeSet::new();
    for (&node, &ep) in &plan.node_placement {
        if Some(ep) != primary {
            let node = graph.node(node);
            let domain = if node.domain().is_empty() {
                "ai.onnx"
            } else {
                node.domain()
            };
            fallback_ops.insert(format!("{domain}::{}", node.op_type));
        }
    }
    let fallback = if fallback_ops.is_empty() {
        "none".to_string()
    } else {
        fallback_ops.into_iter().collect::<Vec<_>>().join(", ")
    };

    let sharing = if !plan.shared_host_boundaries.is_empty() {
        "; borrowing shared Host boundaries"
    } else {
        ""
    };
    format!(
        "{} partition(s) across {} device(s); {ep_counts}; {} cross-provider transfer(s){sharing}; \
         ops forced onto a fallback provider: {fallback}",
        plan.partitions.len(),
        per_ep.len(),
        plan.transfers.len(),
    )
}

/// Guard a whole-provider fallback when a caller requires mixed placement.
/// Report the selected split before the caller replaces the entire graph
/// with a fallback provider. Disabled guards skip discovery.
pub fn guard_heterogeneous_fallback(
    graph: &Graph,
    providers: &[ProviderPlacement],
    enabled: bool,
    limits: &OnnxLoadLimits,
) -> Result<()> {
    if !enabled {
        return Ok(());
    }
    match classify_placement(graph, providers, limits)? {
        PlacementDecision::SingleProvider(_) => Ok(()),
        PlacementDecision::Heterogeneous(plan) => {
            Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "whole-provider fallback would discard the selected split. Select a provider that covers the whole graph or allow whole-provider fallback with NXRT_HETERO=0. {}",
                    placement_summary(&plan, graph, providers)
                ),
            })
        }
    }
}
