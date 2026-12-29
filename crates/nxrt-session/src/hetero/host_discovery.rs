//! Discover and retain ordered Host offers against an immutable source.

use super::*;

/// Plan a heterogeneous execution of `graph` over `providers` (priority order).
pub fn plan(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
) -> Result<HeterogeneousPlan> {
    let (graph, legalized) = placement_source(graph, providers, limits, executor_owns_node)?;
    validate_execution_subset(&graph)?;
    let (selection, cache) = standalone_regions(&graph, providers)?;
    let regions = selection.into_cover(&graph, &cache);
    plan_placement_regions(graph, legalized, regions, providers)
}

/// Discover and select whole Host offers with fixed ports in provider priority order.
/// Within each provider, prefer the first eligible offer in discovery order.
/// This API uses the supplied source snapshot without expanding model functions.
/// Keep the same weight store for execution. Compiled offers may depend on
/// external initializers inspected during discovery. With private child graphs,
/// only an exact whole Host claim can own the program.
pub fn plan_with_host_region_discovery(
    graph: &Graph,
    providers: &[ProviderPlacement],
    weights: &Arc<WeightStore>,
    limits: &OnnxLoadLimits,
) -> Result<HeterogeneousPlan> {
    let regions = discover_host_region_cover(
        graph,
        providers,
        weights,
        limits,
        None,
        HostOfferMode::All,
        None,
    )?
    .ok_or_else(|| {
        SessionError::Internal(
            "explicit Host discovery requires offers from the configured providers".into(),
        )
    })?;
    bind_discovered_host_cover(
        &Arc::new(graph.clone()),
        regions,
        providers,
        weights,
        None,
        None,
    )
}

pub(crate) enum AutomaticHostCover {
    // Any number of regions, including one complete closed source claim.
    Regions(HeterogeneousPlan),
    // The primary won no region. Keep ordinary preparation eligible.
    NoPrimary,
    NoRetainedRegion,
}

impl AutomaticHostCover {
    pub(crate) fn into_plan(self) -> Option<HeterogeneousPlan> {
        match self {
            Self::Regions(plan) => Some(plan),
            Self::NoPrimary | Self::NoRetainedRegion => None,
        }
    }
}

pub(crate) fn plan_automatic_host_cover(
    graph: &Arc<Graph>,
    providers: &mut [ProviderPlacement],
    weights: &Arc<WeightStore>,
    limits: &OnnxLoadLimits,
    model_path: Option<&Path>,
    preparation: crate::PreparationOptions,
    compile_fallback: Option<&PrepareHostFallback<'_>>,
) -> Result<AutomaticHostCover> {
    let Some(regions) = discover_host_cover_with_fallback(
        graph,
        providers,
        weights,
        limits,
        model_path,
        HostOfferMode::Automatic,
        compile_fallback.map(|prepare| (HostTerminal::Configured, prepare)),
    )?
    else {
        return Ok(AutomaticHostCover::NoRetainedRegion);
    };
    let primary = providers[0].ep;
    if !regions.iter().any(|region| {
        region.ep == primary && matches!(region.execution, PartitionExecution::CompiledHost(_))
    }) {
        return Ok(AutomaticHostCover::NoPrimary);
    }
    // A complete offer has the same ownership as each region in a split
    // cover. Do not probe ordinary kernels or prepare another graph first.
    bind_discovered_host_cover(
        graph,
        regions,
        providers,
        weights,
        model_path,
        Some(preparation),
    )
    .map(AutomaticHostCover::Regions)
}

pub(crate) type PrepareHostFallback<'a> =
    dyn Fn() -> Result<Option<Arc<dyn ExecutionProvider>>> + 'a;

/// One selection owns one immutable source, initializer resolver and model
/// path. Reuse only the original, unseeded offers of each registration.
pub(crate) struct OrderedHostSource<'g> {
    pub(crate) graph: &'g Arc<Graph>,
    pub(crate) weights: &'g Arc<WeightStore>,
    pub(super) limits: &'g OnnxLoadLimits,
    pub(super) model_path: Option<&'g Path>,
    pub(crate) portable: std::cell::OnceCell<bool>,
    pub(super) batches: Vec<std::cell::OnceCell<HostBatch>>,
}

pub(super) struct HostBatch {
    pub(super) owner: Arc<dyn ExecutionProvider>,
    pub(super) offers: ClosedHostOffers,
}

impl<'g> OrderedHostSource<'g> {
    pub(crate) fn new(
        graph: &'g Arc<Graph>,
        weights: &'g Arc<WeightStore>,
        limits: &'g OnnxLoadLimits,
        model_path: Option<&'g Path>,
    ) -> Self {
        Self {
            graph,
            weights,
            limits,
            model_path,
            portable: Default::default(),
            batches: Vec::new(),
        }
    }

    pub(crate) fn with_requested_slots(mut self, count: usize) -> Self {
        self.batches.resize_with(count, Default::default);
        self
    }

    pub(crate) fn plan(
        &self,
        providers: &mut [ProviderPlacement],
        preparation: crate::PreparationOptions,
        compile_fallback: Option<(HostTerminal, &PrepareHostFallback<'_>)>,
    ) -> Result<Option<HeterogeneousPlan>> {
        let (graph, weights, limits, model_path) =
            (self.graph, self.weights, self.limits, self.model_path);
        let Some(regions) = discover_host_cover_with_fallback(
            graph,
            providers,
            weights,
            limits,
            model_path,
            HostOfferMode::PreferWhole(&self.batches),
            compile_fallback,
        )?
        else {
            return Ok(None);
        };
        if !regions.iter().any(Partition::is_compiled_host) {
            // A standalone split can be authoritative only if this search
            // considered the same source and every earlier provider's leaves.
            // A compiler decline does not rule out that provider's kernels.
            let Some((_, requested)) = providers.split_last() else {
                return Ok(None);
            };
            if compile_fallback.is_none()
                || !spans_providers(&regions)
                || nxrt_executor::contains_model_function_calls(graph)
                || !preserves_standalone_order(requested)
            {
                return Ok(None);
            }
            validate_execution_subset(graph)?;
            return select_placement_regions(graph, regions, providers).map(Some);
        }
        bind_discovered_host_cover(
            graph,
            regions,
            providers,
            weights,
            model_path,
            Some(preparation),
        )
        .map(Some)
    }
}

pub(crate) fn bind_discovered_host_cover(
    graph: &Arc<Graph>,
    regions: Vec<Partition>,
    providers: &[ProviderPlacement],
    weights: &Arc<WeightStore>,
    model_path: Option<&Path>,
    preparation: Option<crate::PreparationOptions>,
) -> Result<HeterogeneousPlan> {
    let mut plan = plan_host_cover(Arc::clone(graph), regions, |ep| {
        host_provider(providers, ep)
    })?;
    plan.host_model_path = model_path.map(Path::to_path_buf);
    if preparation.is_some() || plan.partitions.iter().any(Partition::is_compiled_host) {
        plan.retain_host_discovery_context(weights, preparation)?;
    }
    Ok(plan)
}

fn discover_host_cover_with_fallback(
    graph: &Graph,
    providers: &mut [ProviderPlacement],
    weights: &WeightStore,
    limits: &OnnxLoadLimits,
    model_path: Option<&Path>,
    mode: HostOfferMode<'_>,
    compile_fallback: Option<(HostTerminal, &PrepareHostFallback<'_>)>,
) -> Result<Option<Vec<Partition>>> {
    let prepared = std::cell::OnceCell::new();
    let prepare = || {
        let (_, compile) = compile_fallback.expect("only called with a fallback compiler");
        let slot = providers.last().expect("validated provider list");
        let Some(provider) = compile()? else {
            return Ok(None);
        };
        Ok(Some(prepared.get_or_init(|| ProviderPlacement {
            ep: slot.ep,
            provider,
        })))
    };
    let regions = discover_host_region_cover(
        graph,
        providers,
        weights,
        limits,
        model_path,
        mode,
        compile_fallback.map(|(authority, _)| HostCandidatePreparation::Terminal {
            authority,
            prepare: &prepare,
        }),
    );
    // Only an accepted compiled offer belongs to the fork. A standalone
    // completion must keep its original issuer for binding and execution.
    if let Some(slot) = prepared.into_inner()
        && let Ok(Some(cover)) = &regions
        && cover
            .iter()
            .any(|part| part.ep == slot.ep && part.is_compiled_host())
    {
        *providers.last_mut().expect("validated provider list") = slot;
    }
    regions
}

type PrepareRequestedHost<'a> = dyn Fn(usize) -> Result<Option<&'a ProviderPlacement>> + 'a;

#[derive(Clone, Copy)]
pub(crate) enum HostTerminal {
    Configured,
    Implicit,
}

// Ordered discovery can skip exclusive slots and uses a compiler's
// offers instead of asking that provider about individual kernels.
pub(super) fn preserves_standalone_order(requested: &[ProviderPlacement]) -> bool {
    requested.iter().all(|slot| {
        !slot.provider.requires_exclusive_graph_claim()
            && slot.provider.host_region_compiler().is_none()
    })
}

pub(super) fn spans_providers(regions: &[Partition]) -> bool {
    regions
        .split_first()
        .is_some_and(|(first, rest)| rest.iter().any(|region| region.ep != first.ep))
}

impl HostTerminal {
    pub(super) fn admits(self, retained: &[Partition]) -> bool {
        match self {
            Self::Configured => !retained.is_empty(),
            Self::Implicit => spans_providers(retained),
        }
    }
}

pub(super) enum HostCandidatePreparation<'a, 'b> {
    Terminal {
        authority: HostTerminal,
        prepare: &'b dyn Fn() -> Result<Option<&'a ProviderPlacement>>,
    },
    Requested {
        first_fork: usize,
        terminal: Option<HostTerminal>,
        prepare: &'b PrepareRequestedHost<'a>,
    },
}

impl OrderedHostSource<'_> {
    pub(crate) fn discover_with_compilers<'a>(
        &self,
        providers: &'a [ProviderPlacement],
        first_fork: usize,
        terminal: Option<HostTerminal>,
        prepare: &PrepareRequestedHost<'a>,
    ) -> Result<Option<Vec<Partition>>> {
        discover_host_region_cover(
            self.graph,
            providers,
            self.weights,
            self.limits,
            self.model_path,
            HostOfferMode::PreferWhole(&self.batches),
            Some(HostCandidatePreparation::Requested {
                first_fork,
                terminal,
                prepare,
            }),
        )
    }
}

fn discover_host_region_cover<'a>(
    graph: &Graph,
    providers: &'a [ProviderPlacement],
    weights: &WeightStore,
    limits: &OnnxLoadLimits,
    model_path: Option<&Path>,
    mode: HostOfferMode<'_>,
    prepare: Option<HostCandidatePreparation<'a, '_>>,
) -> Result<Option<Vec<Partition>>> {
    let scope = validate_source_for_host_regions(graph, providers, limits)?;
    let cache = source_view_cache(graph)?;
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights);
    let discovery = HostOfferDiscovery {
        initializers: &resolver,
        model_path,
        mode,
    };
    if scope == HostRegionScope::Whole {
        // Completion may only extend an existing split. Automatic placement
        // can still ask the primary for a whole program. Ordered probes have
        // already visited every registration and audited their shared source.
        let candidates = match mode {
            HostOfferMode::PreferWhole(_) if prepare.is_some() => return Ok(None),
            HostOfferMode::Automatic => &providers[..1],
            _ => providers,
        };
        if !matches!(mode, HostOfferMode::PreferWhole(_)) {
            validate_portable_host_calls(graph, limits)?;
        }
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let ports = OrtGraphView::new(&view);
        for slot in candidates {
            if slot.provider.host_region_compiler().is_none()
                || !slot.provider.device_id().is_host_accessible()
            {
                continue;
            }
            if let Some(offer) = discovery
                .query(graph, slot, &[])?
                .into_iter()
                .find(|claim| ports.classify_boundary(claim) == SourceBoundary::ExactWhole)
            {
                return Ok(Some(vec![compiled_host_partition(slot, offer, None)]));
            }
        }
        // Only ordered probing can move directly to the next candidate.
        // Automatic placement must preserve its existing CPU retry policy.
        return match mode {
            HostOfferMode::PreferWhole(_) => Ok(None),
            _ => Err(private_body_refusal()),
        };
    }
    let selected = select_priority_regions(
        graph,
        &cache,
        providers,
        Vec::new(),
        Some(discovery),
        prepare,
    )?;
    Ok(match selected {
        PriorityRegionSelection::NoRetainedRegion => None,
        selected => Some(selected.into_cover(graph, &cache)),
    })
}

fn private_body_refusal() -> SessionError {
    SessionError::HeterogeneousExecutionUnsupported {
        placement_summary: "private control-flow bodies require one exact whole Host offer. Select a compiler that covers every node and exposes exactly the source inputs and outputs".into(),
    }
}

pub(super) fn validate_host_offer_path(model_path: Option<&Path>) -> Result<()> {
    if model_path.is_some_and(|path| !path.is_absolute()) {
        return Err(SessionError::Internal(
            "Host offer discovery requires the absolute source model path; resolve the path before querying file-backed offers".into(),
        ));
    }
    Ok(())
}

/// Plan an explicit set of already selected Host offers. Providers named in
/// `selected` are restricted to those offers. Other providers may offer
/// further compiled regions around them in priority order, or use the legacy
/// leaf adapter if they have no Host compiler. All compiled offers use this
/// original source, model path and initializer store. With private child graphs,
/// a nonempty selection must contain one exact whole Host claim.
pub fn plan_with_selected_host_regions(
    graph: &Graph,
    providers: &[ProviderPlacement],
    selected: Vec<(EpId, SourceRegionClaim)>,
    weights: &Arc<WeightStore>,
    model_path: Option<&Path>,
    limits: &OnnxLoadLimits,
) -> Result<HeterogeneousPlan> {
    if selected.is_empty() {
        return plan(graph, providers, limits);
    }
    validate_host_offer_path(model_path)?;
    let scope = validate_source_for_host_regions(graph, providers, limits)?;
    if scope == HostRegionScope::Whole {
        validate_portable_host_calls(graph, limits)?;
        let [(_, claim)] = selected.as_slice() else {
            return Err(private_body_refusal());
        };
        let cache = source_view_cache(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        if OrtGraphView::new(&view).classify_boundary(claim) != SourceBoundary::ExactWhole {
            return Err(private_body_refusal());
        }
    }
    let regions = selected_host_partitions(providers, selected)?;
    let fallback_providers = if scope == HostRegionScope::Whole {
        Vec::new()
    } else {
        let seeded: HashSet<_> = regions.iter().map(|region| region.ep).collect();
        providers
            .iter()
            .filter(|slot| !seeded.contains(&slot.ep))
            .cloned()
            .collect()
    };
    let source = Arc::new(graph.clone());
    let regions = if fallback_providers.is_empty() {
        regions
    } else {
        let cache = source_view_cache(&source)?;
        let view = nxrt_ir::GraphView::new(&source, &cache);
        OrtGraphView::new(&view)
            .validate_retained_source_regions(regions.iter().map(|region| region.nodes.as_slice()))
            .map_err(|error| match error {
                EpError::KernelFailed(placement_summary) => {
                    SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                }
                other => SessionError::from(other),
            })?;
        let mut retained_nodes = HashSet::new();
        let mut value_to_partition = HashMap::new();
        for (index, region) in regions.iter().enumerate() {
            for &node in &region.nodes {
                retained_nodes.insert(node);
                for output in source.node(node).output_values() {
                    value_to_partition.insert(output, index);
                }
            }
        }
        validate_partition_ports(
            &source,
            &regions,
            &value_to_partition,
            source
                .nodes()
                .keys()
                .filter(|id| !retained_nodes.contains(id)),
        )
        .map_err(
            |placement_summary| SessionError::HeterogeneousExecutionUnsupported {
                placement_summary,
            },
        )?;
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        select_priority_regions(
            &source,
            &cache,
            &fallback_providers,
            regions,
            Some(HostOfferDiscovery {
                initializers: &resolver,
                model_path,
                mode: HostOfferMode::All,
            }),
            None,
        )?
        .into_cover(&source, &cache)
    };
    bind_discovered_host_cover(&source, regions, providers, weights, model_path, None)
}
