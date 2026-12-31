//! Select compatible regions in provider priority order.

use super::*;

pub(super) enum PriorityRegionSelection<'a> {
    Whole(&'a ProviderPlacement),
    Cover(Vec<Partition>),
    NoRetainedRegion,
}

pub(super) fn standalone_regions<'p>(
    graph: &Graph,
    providers: &'p [ProviderPlacement],
) -> Result<(PriorityRegionSelection<'p>, GraphViewCache)> {
    let cache = source_view_cache(graph)?;
    let selection = select_priority_regions(graph, &cache, providers, Vec::new(), None, None)?;
    Ok((selection, cache))
}

impl PriorityRegionSelection<'_> {
    pub(super) fn into_cover(self, graph: &Graph, cache: &GraphViewCache) -> Vec<Partition> {
        match self {
            Self::Cover(regions) => regions,
            Self::NoRetainedRegion => Vec::new(),
            Self::Whole(slot) => OrtGraphView::new(&nxrt_ir::GraphView::new(graph, cache))
                .partition_selected_nodes(|_| true)
                .into_iter()
                .map(|offer| partition_from_offer(slot, offer.into()))
                .collect(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum HostOfferMode<'a> {
    All,
    Automatic,
    PreferWhole(&'a [std::cell::OnceCell<HostBatch>]),
}

pub(super) struct HostOfferDiscovery<'a> {
    pub(super) initializers: &'a dyn nxrt_ir::graph_rewrite::InitializerResolver,
    pub(super) model_path: Option<&'a Path>,
    pub(super) mode: HostOfferMode<'a>,
}

impl HostOfferDiscovery<'_> {
    pub(super) fn query(
        &self,
        graph: &Graph,
        slot: &ProviderPlacement,
        retained: &[&[NodeId]],
    ) -> Result<Vec<SourceRegionClaim>> {
        if let HostOfferMode::PreferWhole(batches) = self.mode
            && retained.is_empty()
            && let Some(saved) = batches
                .get(slot.ep.0 as usize)
                .and_then(std::cell::OnceCell::get)
            && Arc::ptr_eq(&saved.owner, &slot.provider)
        {
            return Ok(saved.offers.0.clone());
        }
        Ok(SourceRegionClaim::query_with_retained_regions(
            slot.provider.as_ref(),
            graph,
            self.initializers,
            self.model_path,
            retained,
        )?)
    }
}

/// Validate the ordered offers once before greedy selection and recovery.
/// Only the owning batch can retain this evidence, never a residual query
/// against a different set of source cuts.
pub(super) struct ClosedHostOffers(pub(super) Vec<SourceRegionClaim>);

impl ClosedHostOffers {
    pub(super) fn new(view: &OrtGraphView<'_, '_>, mut offers: Vec<SourceRegionClaim>) -> Self {
        offers.retain(|offer| view.classify_boundary(offer).is_closed());
        Self(offers)
    }

    pub(super) fn iter(&self) -> std::slice::Iter<'_, SourceRegionClaim> {
        self.0.iter()
    }
}

struct HostRecoveryBatch<'a> {
    pub(super) slot: &'a ProviderPlacement,
    unseeded_offers: Option<ClosedHostOffers>,
}

struct LeafDecline<'a> {
    slot_index: usize,
    pub(super) provider: &'a str,
    pub(super) reason: Cow<'static, str>,
}

fn standard_region_domain(node: &Node) -> bool {
    node.is_default_domain() || node.domain() == "ai.onnx.ml"
}

/// Classify the current placement snapshot. A prepared node takes precedence
/// over live calls so its provider retains responsibility for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegionSourceKind {
    Standard,
    Custom,
    LiveCalls,
    Prepared,
}

impl RegionSourceKind {
    pub(crate) fn classify(graph: &Graph) -> Self {
        let mut kind = Self::Standard;
        for node in graph.nodes().values() {
            if uses_runtime_leaf_compatibility(node) {
                return Self::Prepared;
            }
            if !standard_region_domain(node) {
                kind = Self::Custom;
            }
        }
        if nxrt_executor::contains_model_function_calls(graph) {
            Self::LiveCalls
        } else {
            kind
        }
    }

    pub(crate) fn can_skip_closed_leaf_discovery(self) -> bool {
        matches!(self, Self::Standard | Self::Custom)
    }
}

/// A closed Host program keeps every child in its original lexical scope.
/// Child catalogs shadow the parent's catalog just as in function expansion.
pub(crate) fn is_portable_host_region_tree(graph: &Graph) -> bool {
    fn visit(scope: &Graph, inherited: &Graph) -> bool {
        let catalog = if scope.model_functions.is_empty() {
            inherited
        } else {
            scope
        };
        scope.nodes().values().all(|node| {
            !uses_runtime_leaf_compatibility(node)
                && (standard_region_domain(node)
                    || catalog
                        .model_functions
                        .contains_key(&nxrt_ir::ModelFunctionKey::from_node(node)))
        }) && scope
            .subgraphs()
            .values()
            .all(|child| visit(child, catalog))
    }
    visit(graph, graph)
}

pub(crate) fn has_fixed_source_ports(graph: &Graph) -> bool {
    graph.subgraphs().is_empty()
        && graph.nodes().values().all(|node| {
            node.input_values().chain(node.output_values()).all(|id| {
                graph.try_value(id).is_some()
                    && ((graph.initializers().contains_key(&id) && !graph.inputs().contains(&id))
                        || validate_host_region_ports(graph, [id]).is_ok())
            })
        })
}

pub(crate) fn is_unprepared_region_source(graph: &Graph) -> bool {
    graph
        .nodes()
        .values()
        .all(|node| !uses_runtime_leaf_compatibility(node))
}

pub(crate) fn is_flat_host_region_source(graph: &Graph) -> bool {
    graph.subgraphs().is_empty() && is_portable_host_region_tree(graph)
}

pub(crate) fn validate_portable_host_calls(graph: &Graph, limits: &OnnxLoadLimits) -> Result<()> {
    if nxrt_executor::contains_model_function_calls(graph) {
        #[cfg(test)]
        PORTABLE_HOST_SOURCE_AUDITS.set(PORTABLE_HOST_SOURCE_AUDITS.get() + 1);
        nxrt_executor::validate_portable_function_expansion(graph, limits)?;
    }
    Ok(())
}

pub(crate) fn host_source_fits_function_expansion_budget(
    graph: &Graph,
    limits: &OnnxLoadLimits,
) -> bool {
    if let Err(error) = validate_portable_host_calls(graph, limits) {
        tracing::trace!(%error, "leaving live function expansion to compatibility placement");
        return false;
    }
    true
}

fn recover_priority_host_cover(
    graph: &Graph,
    view: &OrtGraphView<'_, '_>,
    shape_cuts: &HostShapeCuts<'_>,
    discovery: &HostOfferDiscovery<'_>,
    batches: &mut [HostRecoveryBatch<'_>],
    greedy: &[Partition],
) -> Result<Option<Vec<Partition>>> {
    let Some(earliest) = greedy.first().map(|region| region.ep) else {
        return Ok(None);
    };
    let Some(first) = batches.iter().find(|batch| batch.slot.ep == earliest) else {
        return Ok(None);
    };
    if batches.len() < 2 || first.slot.provider.requires_exclusive_graph_claim() {
        return Ok(None);
    }
    let greedy_offers: HashSet<_> = greedy
        .iter()
        .filter_map(|region| match &region.execution {
            PartitionExecution::CompiledHost(offer) if region.ep == earliest => Some((
                offer.claim.node_ids.as_slice(),
                offer.claim.input_values.as_slice(),
                offer.claim.output_values.as_slice(),
            )),
            _ => None,
        })
        .collect();
    let has_alternate = first
        .unseeded_offers
        .iter()
        .flat_map(ClosedHostOffers::iter)
        .any(|claim| {
            !greedy_offers.contains(&(
                claim.node_ids.as_slice(),
                claim.input_values.as_slice(),
                claim.output_values.as_slice(),
            )) && shape_cuts.validate(claim).is_ok()
        });
    if !has_alternate {
        return Ok(None);
    }

    // Drop the provisional cuts before asking for independent offers. A
    // provider's residual offer is not authority for a different retained set.
    for batch in batches.iter_mut() {
        if batch.unseeded_offers.is_some() || batch.slot.provider.requires_exclusive_graph_claim() {
            continue;
        }
        let compiler = require_host_region_compiler(batch.slot)?;
        let mut claims = discovery.query(graph, batch.slot, &[])?;
        if matches!(discovery.mode, HostOfferMode::Automatic) {
            claims.retain(|offer| compiler.prefers_automatic_host_offer(graph, offer));
        }
        batch.unseeded_offers = Some(ClosedHostOffers::new(view, claims));
    }
    let mut seen = HashSet::new();
    let offers: Vec<_> = batches
        .iter()
        .filter(|batch| !batch.slot.provider.requires_exclusive_graph_claim())
        .flat_map(|batch| {
            batch
                .unseeded_offers
                .iter()
                .flat_map(ClosedHostOffers::iter)
                .filter(|claim| {
                    (batch.slot.ep == earliest || claim.node_ids.len() < graph.num_nodes())
                        && shape_cuts.validate(claim).is_ok()
                })
                .map(|claim| (batch.slot, claim))
        })
        .filter(|(slot, claim)| seen.insert((slot.ep, host_search_offer_key(claim))))
        .collect();
    let mut by_node = HashMap::<_, Vec<_>>::new();
    let mut choice_counts = HashMap::<_, usize>::new();
    let mut invocations = HashSet::new();
    for offer in &offers {
        let first_invocation = invocations.insert((offer.0.ep, host_invocation_key(offer.1)));
        for &id in &offer.1.node_ids {
            *choice_counts.entry(id).or_default() += 1;
            if first_invocation {
                by_node.entry(id).or_default().push(offer);
            }
        }
    }
    if by_node.len() != graph.num_nodes() {
        return Ok(None);
    }

    let mut nodes = graph.topological_order()?;
    // Keep the existing pivot order when dropping metadata-only alternatives:
    // reordering can move a previously reachable cover beyond the trial limit.
    nodes.sort_by_key(|node| choice_counts[node]);
    let mut recovered = None;
    let limit_reached = visit_disjoint_covers(
        &nodes,
        &by_node,
        |offer| &offer.1.node_ids,
        |_, _| true,
        |selected| {
            if !selected.iter().any(|offer| offer.0.ep == earliest)
                || !view.source_regions_are_schedulable(
                    selected.iter().map(|offer| offer.1.node_ids.as_slice()),
                )
            {
                return Ok(true);
            }
            let regions: Vec<_> = selected
                .iter()
                .map(|(slot, claim)| compiled_host_partition(slot, (*claim).clone(), None))
                .collect();
            match validate_host_cover_shapes(graph, regions.iter()) {
                Ok(()) => {}
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                    tracing::trace!(%placement_summary, "declining a recovered Host cover");
                    return Ok(true);
                }
                Err(error) => return Err(error),
            }
            tracing::debug!(
                region_count = regions.len(),
                ?earliest,
                "recovered a priority Host cover"
            );
            recovered = Some(regions);
            Ok(false)
        },
    )?;
    if limit_reached {
        tracing::debug!(
            source_nodes = nodes.len(),
            "Host priority recovery reached its trial limit"
        );
    }
    Ok(recovered)
}

fn uncovered_source_node(graph: &Graph, id: NodeId, reasons: Vec<LeafDecline<'_>>) -> SessionError {
    let node = graph.node(id);
    if reasons.is_empty() {
        return SessionError::Internal(format!(
            "source node #{} has neither a selected native region nor a leaf decline",
            id.0,
        ));
    }
    SessionError::unsupported_op(
        node,
        id,
        graph.effective_opset(node).unwrap_or(u64::MAX),
        reasons
            .iter()
            .map(|decline| decline.provider)
            .collect::<Vec<_>>()
            .join(", "),
        reasons
            .into_iter()
            .map(|decline| format!("{}: {}", decline.provider, decline.reason))
            .collect::<Vec<_>>()
            .join("; "),
    )
}

/// With no retained work and only closed providers before the last slot,
/// compatibility admission can only establish a whole owner or explain a gap.
/// Preserve the first uncovered source ID, even when topological order differs.
pub(crate) fn check_whole_completion(
    graph: &Graph,
    requested: &[ProviderPlacement],
    last: &ProviderPlacement,
) -> Result<()> {
    if let Some((id, decline)) =
        nxrt_ep_api::source_region::independent_cover_gap(graph, last.provider.as_ref())?
    {
        let mut reasons: Vec<_> = requested
            .iter()
            .enumerate()
            .map(|(slot_index, slot)| LeafDecline {
                slot_index,
                provider: slot.provider.name(),
                reason: CLOSED_SOURCE_REGION_REQUIRED.into(),
            })
            .collect();
        reasons.push(LeafDecline {
            slot_index: requested.len(),
            provider: last.provider.name(),
            reason: decline.into_reason(),
        });
        return Err(uncovered_source_node(graph, id, reasons));
    }
    Ok(())
}

pub(crate) fn standalone_policy(
    node: &nxrt_ir::Node,
    sole_provider: bool,
    device: DeviceId,
) -> NativeLeafNodePolicy {
    if geometry::is_map_reader(node) {
        return if device.is_host_accessible() {
            NativeLeafNodePolicy::ExecutorOwned
        } else {
            NativeLeafNodePolicy::Excluded("typed map inputs require a Host reader".into())
        };
    }
    if sole_provider && executor_owns_node(node) {
        NativeLeafNodePolicy::ExecutorOwned
    } else {
        NativeLeafNodePolicy::ProbeProvider
    }
}

fn standalone_region_offers(
    view: &OrtGraphView<'_, '_>,
    slot: &ProviderPlacement,
    retained: &[Partition],
    sole_provider: bool,
    decline: impl FnMut(NodeId, Cow<'static, str>),
) -> Result<NativeLeafRegionOffers> {
    #[cfg(test)]
    SOURCE_LEAF_DISCOVERY_CALLS.set(SOURCE_LEAF_DISCOVERY_CALLS.get() + 1);
    Ok(view.offer_native_leaf_regions(
        slot.provider.as_ref(),
        retained.iter().map(|region| region.nodes.as_slice()),
        |node| standalone_policy(node, sole_provider, slot.provider.device_id()),
        decline,
    )?)
}

pub(super) fn select_priority_regions<'a>(
    graph: &Graph,
    cache: &GraphViewCache,
    providers: &'a [ProviderPlacement],
    mut regions: Vec<Partition>,
    host_discovery: Option<HostOfferDiscovery<'_>>,
    prepare: Option<HostCandidatePreparation<'a, '_>>,
) -> Result<PriorityRegionSelection<'a>> {
    let view = nxrt_ir::GraphView::new(graph, cache);
    let offer_view = OrtGraphView::new(&view);
    let mut covered = HashSet::with_capacity(graph.num_nodes());
    covered.extend(regions.iter().flat_map(|part| part.nodes.iter().copied()));
    let mut declines: HashMap<NodeId, Vec<LeafDecline<'_>>> = HashMap::new();
    let mut closed_only = Vec::new();
    let skip_closed_leaf_discovery = std::cell::OnceCell::new();
    let shape_cuts = std::cell::OnceCell::new();
    let mut rejected_host_boundaries = HashMap::<NodeId, Arc<str>>::new();
    for (index, region) in regions.iter().enumerate() {
        if let PartitionExecution::CompiledHost(offer) = &region.execution {
            shape_cuts
                .get_or_init(|| HostShapeCuts::new(graph))
                .validate(&offer.claim)
                .map_err(|error| match error {
                    SessionError::HeterogeneousExecutionUnsupported { placement_summary } => {
                        SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary: format!(
                                "preselected Host region #{index} on EpId({}): {placement_summary}",
                                region.ep.0,
                            ),
                        }
                    }
                    other => other,
                })?;
        }
    }
    let mut recovery_batches = (regions.is_empty()
        && host_discovery
            .as_ref()
            .is_some_and(|discovery| !matches!(discovery.mode, HostOfferMode::All)))
    .then(Vec::new);
    let ordered_host_discovery = host_discovery
        .as_ref()
        .is_some_and(|discovery| matches!(discovery.mode, HostOfferMode::PreferWhole(_)));
    let mut retained_requested_fork = false;
    let mut standalone_completion = None;
    for (index, slot) in providers.iter().enumerate() {
        if covered.len() == graph.num_nodes() {
            break;
        }
        let last = index + 1 == providers.len();
        let first_fork = matches!(
            &prepare,
            Some(HostCandidatePreparation::Requested { first_fork, .. }) if *first_fork == index
        );
        let first_fork_completion = first_fork && !regions.is_empty();
        let terminal = match &prepare {
            Some(HostCandidatePreparation::Requested { terminal, .. }) => *terminal,
            _ => None,
        };
        let end_of_requested = terminal.is_some() && index + 2 == providers.len();
        let is_terminal = terminal.is_some() && last;
        let is_requested_fork = !is_terminal
            && matches!(&prepare, Some(HostCandidatePreparation::Requested { .. }))
            && slot.provider.host_region_compiler().is_none();
        // An exclusive Host cannot join a split. A resident Device still
        // interrupts Host recovery so its cuts keep their ordered priority.
        let skip_exclusive = !regions.is_empty()
            && ordered_host_discovery
            && slot.provider.requires_exclusive_graph_claim()
            && crate::plugin_provider::resident_device_plugin(slot.provider.as_ref()).is_none();
        // Save the exact prefix before the terminal compiler can claim
        // any nodes. A missing compiler and a partial cover both leave
        // the original CPU responsible for the entire remainder.
        let completion = match &prepare {
            Some(HostCandidatePreparation::Terminal { authority, .. }) => Some(*authority),
            _ => terminal,
        };
        if last
            && !skip_exclusive
            && completion.is_some_and(|policy| policy.admits(&regions))
            && (regions.iter().any(Partition::is_compiled_host)
                || preserves_standalone_order(&providers[..index]))
            && !regions.iter().any(|region| {
                host_provider(providers, region.ep)
                    .is_some_and(|owner| owner.requires_exclusive_graph_claim())
            })
            && slot.provider.independent_regions().is_some()
            && !slot.provider.requires_exclusive_graph_claim()
            && crate::placement::allows_implicit_host_compiler(slot.provider.as_ref())
            && crate::plugin_provider::resident_device_plugin(slot.provider.as_ref()).is_none()
        {
            standalone_completion = Some((slot, regions.len()));
        }
        let candidate = match &prepare {
            Some(HostCandidatePreparation::Terminal { prepare, .. }) if last && !skip_exclusive => {
                if regions.is_empty() {
                    // The terminal fallback only completes retained work.
                    return Ok(PriorityRegionSelection::NoRetainedRegion);
                }
                prepare()?
            }
            Some(HostCandidatePreparation::Requested { .. }) if skip_exclusive && !is_terminal => {
                Some(slot)
            }
            Some(HostCandidatePreparation::Requested { prepare, .. }) => {
                if is_terminal {
                    // An implicit CPU cannot take the place of the requested
                    // peer that justified trying a leading compiler fork.
                    if !retained_requested_fork
                        || !terminal.is_some_and(|authority| authority.admits(&regions))
                    {
                        return Ok(PriorityRegionSelection::NoRetainedRegion);
                    }
                    // Requested recovery already ran. The fallback can only
                    // complete the regions we retained, not replace them.
                    recovery_batches = None;
                    if skip_exclusive {
                        return Ok(PriorityRegionSelection::NoRetainedRegion);
                    }
                }
                // The leading slot may seed a split. A later fork only
                // completes retained work, and cannot skip an unavailable slot.
                if index != 0 && regions.is_empty() && is_requested_fork {
                    return Ok(PriorityRegionSelection::NoRetainedRegion);
                }
                prepare(index)?
            }
            _ => Some(slot),
        };
        let Some(slot) = candidate else {
            if standalone_completion.is_some() {
                break;
            }
            return Ok(PriorityRegionSelection::NoRetainedRegion);
        };
        if let Some(discovery) = &host_discovery
            && (skip_exclusive || slot.provider.host_region_compiler().is_some())
        {
            if !skip_exclusive && !slot.provider.device_id().is_host_accessible() {
                return Err(SessionError::HeterogeneousExecutionUnsupported {
                    placement_summary: format!(
                        "provider '{}' offers a Host compiler with inaccessible boundary storage; select a provider with caller-owned Host buffers",
                        slot.provider.name(),
                    ),
                });
            }
            let retained: Vec<_> = regions
                .iter()
                .map(|region| region.nodes.as_slice())
                .collect();
            let unseeded = retained.is_empty();
            let exclusive = slot.provider.requires_exclusive_graph_claim();
            let mut offers = if skip_exclusive {
                Vec::new()
            } else {
                discovery.query(graph, slot, &retained)?
            };
            if matches!(discovery.mode, HostOfferMode::Automatic)
                && let Some(compiler) = slot.provider.host_region_compiler()
            {
                offers.retain(|offer| compiler.prefers_automatic_host_offer(graph, offer));
            }
            if !matches!(discovery.mode, HostOfferMode::All) {
                offers.retain(|offer| {
                    if offer.node_ids.iter().any(|id| covered.contains(id)) {
                        return false;
                    }
                    if let Err(error) = shape_cuts
                        .get_or_init(|| HostShapeCuts::new(graph))
                        .validate(offer)
                    {
                        tracing::trace!(provider = slot.provider.name(), %error, "declining Host offer before retaining source nodes");
                        if providers.len() == 1
                            && offer_view.classify_boundary(offer).is_closed()
                            && let SessionError::HeterogeneousExecutionUnsupported {
                                placement_summary,
                            } = error
                        {
                            let detail = Arc::<str>::from(placement_summary);
                            for &id in &offer.node_ids {
                                rejected_host_boundaries
                                    .entry(id)
                                    .or_insert_with(|| Arc::clone(&detail));
                            }
                        }
                        return false;
                    }
                    true
                });
            }
            // A complete winner ends ordered discovery before we inspect
            // the boundaries of any fragment offered alongside it.
            if ordered_host_discovery && covered.is_empty() {
                let whole = |offer: &SourceRegionClaim| offer.node_ids.len() == graph.num_nodes();
                if let Some(index) = offers.iter().position(|offer| {
                    whole(offer) && offer_view.classify_boundary(offer).is_closed()
                }) {
                    let region = compiled_host_partition(slot, offers.swap_remove(index), None);
                    return Ok(PriorityRegionSelection::Cover(vec![region]));
                }
                offers.retain(|offer| !whole(offer));
            }
            let offers = ClosedHostOffers::new(&offer_view, offers);
            if !rejected_host_boundaries.is_empty() {
                for id in offers.iter().flat_map(|offer| offer.node_ids.iter()) {
                    rejected_host_boundaries.remove(id);
                }
            }
            let validate_completion = |candidate: &[&SourceRegionClaim]| {
                validate_host_completion(graph, slot, &regions, candidate)
            };
            let require_complete =
                exclusive && unseeded && providers.len() > 1 && ordered_host_discovery;
            let completion = if require_complete {
                Some(HostCompletion::RequireComplete(&validate_completion))
            } else {
                (last
                    || first_fork_completion
                    || end_of_requested
                    || (is_requested_fork && !unseeded && !exclusive))
                    .then_some(HostCompletion::ValidateGreedy(&validate_completion))
            };
            let selected = select_closed_host_offers(
                &offer_view,
                &regions,
                &covered,
                offers.iter(),
                completion.map(|completion| (graph, completion)),
            )?;
            if index == 0 && first_fork && selected.is_empty() {
                return Ok(PriorityRegionSelection::NoRetainedRegion);
            }
            retained_requested_fork |= is_requested_fork && !selected.is_empty();
            for offer in selected {
                for id in &offer.node_ids {
                    covered.insert(*id);
                    declines.remove(id);
                }
                regions.push(compiled_host_partition(slot, offer.clone(), None));
            }
            if covered.len() < graph.num_nodes()
                && let Some(batches) = &mut recovery_batches
            {
                // Retain only incomplete single-provider answers for a later
                // mixed search. Move the batch, leaving whole winners and
                // residual queries free of any cache copy.
                if providers.len() == 1
                    && unseeded
                    && !skip_exclusive
                    && let HostOfferMode::PreferWhole(saved) = discovery.mode
                    && let Some(batch) = saved.get(slot.ep.0 as usize)
                {
                    batch.get_or_init(|| HostBatch {
                        owner: slot.provider.clone(),
                        offers,
                    });
                } else if !skip_exclusive && !require_complete {
                    batches.push(HostRecoveryBatch {
                        slot,
                        unseeded_offers: unseeded.then_some(offers),
                    });
                }
                // Give the original single-fork prefix its existing recovery
                // opportunity before consulting later registrations.
                if (first_fork_completion || end_of_requested)
                    && !last
                    && let Some(recovered) = recover_priority_host_cover(
                        graph,
                        &offer_view,
                        shape_cuts.get_or_init(|| HostShapeCuts::new(graph)),
                        discovery,
                        batches,
                        &regions,
                    )?
                {
                    return Ok(PriorityRegionSelection::Cover(recovered));
                }
            }
            for id in graph.nodes().keys().filter(|id| !covered.contains(id)) {
                declines.entry(id).or_default().push(LeafDecline {
                    slot_index: index,
                    provider: slot.provider.name(),
                    reason: if skip_exclusive {
                        "requires exclusive graph ownership and cannot complete another provider's retained regions; select its complete cover or use another provider".into()
                    } else if require_complete {
                        "requires exclusive graph ownership but offered no complete, schedulable Host cover; offer the full graph or select a different provider".into()
                    } else {
                        "no nonoverlapping, schedulable Host offer with a complete source boundary (including initializers) and compatible geometry covers this node".into()
                    },
                });
            }
            continue;
        }
        recovery_batches = None;
        // This provider already participates in standalone discovery.
        standalone_completion = None;
        let closed_regions_only = slot.provider.independent_regions().is_none();
        if closed_regions_only
            && *skip_closed_leaf_discovery.get_or_init(|| is_unprepared_region_source(graph))
        {
            if providers.len() == 1 && regions.is_empty() {
                // A sole provider can use executor-owned structural nodes
                // without granting it any authority over the other nodes.
                covered.extend(
                    graph
                        .nodes()
                        .iter()
                        .filter_map(|(id, node)| executor_owns_node(node).then_some(id)),
                );
                if covered.len() == graph.num_nodes() {
                    return Ok(PriorityRegionSelection::Whole(slot));
                }
            }
            closed_only.push((index, slot.provider.name()));
            continue;
        }
        if last && index > 0 && closed_only.len() == index && regions.is_empty() {
            check_whole_completion(graph, &providers[..index], slot)?;
            return Ok(PriorityRegionSelection::Whole(slot));
        }
        let offers = standalone_region_offers(
            &offer_view,
            slot,
            &regions,
            providers.len() == 1,
            |node, reason| {
                declines.entry(node).or_default().push(LeafDecline {
                    slot_index: index,
                    provider: slot.provider.name(),
                    reason,
                })
            },
        )?;
        let offers = match offers {
            NativeLeafRegionOffers::Partial(offers) => offers,
            NativeLeafRegionOffers::WholeGraph => return Ok(PriorityRegionSelection::Whole(slot)),
        };
        for offer in offers {
            for &node in &offer.node_ids {
                covered.insert(node);
                declines.remove(&node);
            }
            regions.push(partition_from_offer(slot, offer));
        }
    }
    if covered.len() != graph.num_nodes()
        && let Some((id, node)) = graph.nodes().iter().find(|(id, _)| !covered.contains(id))
    {
        if let (Some(mut batches), Some(discovery)) = (recovery_batches, host_discovery.as_ref())
            && let Some(recovered) = recover_priority_host_cover(
                graph,
                &offer_view,
                shape_cuts.get_or_init(|| HostShapeCuts::new(graph)),
                discovery,
                &mut batches,
                &regions,
            )?
        {
            return Ok(PriorityRegionSelection::Cover(recovered));
        }
        // Exhaust complete compiler covers first. The original provider
        // can own stateful work such as random streams. It must take the
        // entire remainder, never share a slot with a partial compiler.
        if let Some((cpu, prefix)) = standalone_completion {
            regions.truncate(prefix);
            let mut complete = true;
            let offers = standalone_region_offers(&offer_view, cpu, &regions, false, |_, _| {
                complete = false
            })?;
            if complete && let NativeLeafRegionOffers::Partial(offers) = offers {
                regions.extend(
                    offers
                        .into_iter()
                        .map(|offer| partition_from_offer(cpu, offer)),
                );
                return Ok(PriorityRegionSelection::Cover(regions));
            }
        }
        if let [owner] = providers
            && let Some(detail) = rejected_host_boundaries.remove(&id)
        {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "Host provider '{}' (EpId({})) cannot cover source node #{} ({}): {detail}",
                    owner.provider.name(),
                    owner.ep.0,
                    id.0,
                    node.op_type,
                ),
            });
        }
        let mut reasons = declines.remove(&id).unwrap_or_default();
        if !closed_only.is_empty() {
            for (index, provider) in closed_only {
                reasons.push(LeafDecline {
                    slot_index: index,
                    provider,
                    reason: CLOSED_SOURCE_REGION_REQUIRED.into(),
                });
            }
            reasons.sort_unstable_by_key(|decline| decline.slot_index);
        }
        return Err(uncovered_source_node(graph, id, reasons));
    }
    Ok(PriorityRegionSelection::Cover(regions))
}
