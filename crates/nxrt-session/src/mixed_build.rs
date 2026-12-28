use super::*;
use crate::hetero::{
    AutomaticHostCover, DeviceBuild, DeviceCoverPolicy, DeviceSearch, HeterogeneousPlan,
    HostCompilerFork, HostTerminal, OrderedDeviceOffers, OrderedMixedPlacement, Partition,
    PlacementDecision, ProviderPlacement, RegionSource, bind_discovered_host_cover,
};
use crate::plugin_provider::{DevicePlacement, resident_device_plugin};

pub(crate) fn compiled_host_fallback(
    host: &Arc<dyn ExecutionProvider>,
    weights: &Arc<WeightStore>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Option<Arc<dyn ExecutionProvider>>> {
    if host.host_region_compiler().is_some() {
        return Ok(Some(Arc::clone(host)));
    }
    let Some(fork) = host.fork_with_host_region_compiler(Arc::new(
        nxrt_executor::NativeGraphCompiler::new(weights.clone(), *limits),
    ))?
    else {
        return Ok(None);
    };
    // The provider owns the allocator contract. These checks do not certify
    // that unrelated buffers with matching device or domain labels can alias.
    let same_domain = match (host.resource_domain(), fork.resource_domain()) {
        (Some(original), Some(forked)) => original.is_same_domain(forked),
        (None, None) => true,
        _ => false,
    };
    let mismatch = if fork.host_region_compiler().is_none() {
        Some("the fork has no Host region compiler")
    } else if fork.device_id() != host.device_id() {
        Some("the fork changed the device")
    } else if !same_domain {
        Some("the fork changed the resource domain")
    } else if fork.requires_exclusive_graph_claim() != host.requires_exclusive_graph_claim() {
        Some("the fork changed graph exclusivity")
    } else {
        None
    };
    if let Some(reason) = mismatch {
        return Err(SessionError::Internal(format!(
            "provider '{}' on {:?} returned an incompatible Host compiler '{}' on {:?}: {reason}; return a compiling fork with the original execution context and admission policy",
            host.name(),
            host.device_id(),
            fork.name(),
            fork.device_id(),
        )));
    }
    Ok(Some(fork))
}

pub(crate) fn optional_host_compiler(
    host: &Arc<dyn ExecutionProvider>,
    weights: &Arc<WeightStore>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Option<Arc<dyn ExecutionProvider>>> {
    match compiled_host_fallback(host, weights, limits) {
        Err(
            error @ SessionError::Ep(
                nxrt_ep_api::EpError::KernelFailed(_)
                | nxrt_ep_api::EpError::NotInitialized
                | nxrt_ep_api::EpError::OutOfMemory { .. },
            ),
        ) => {
            tracing::warn!(
                provider = host.name(),
                %error,
                "keeping standalone Host placement after optional compiler setup failed"
            );
            Ok(None)
        }
        other => other,
    }
}

fn audit_flat_host_source(graph: &Graph, limits: &nxrt_loader::OnnxLoadLimits) -> bool {
    graph.subgraphs().is_empty()
        && crate::hetero::is_unprepared_region_source(graph)
        && crate::hetero::host_source_fits_function_expansion_budget(graph, limits)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold ordered construction reuses the caller's preparation, model path, and load limits"
)]
pub(super) fn try_build_ordered_host_cover(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    slots: &[ProviderPlacement],
    cpu: &Arc<dyn ExecutionProvider>,
    preparation: crate::PreparationOptions,
    log_growing_symbols: bool,
    selected: &BuildEnvironment,
    full_order: bool,
    portable_audit: &std::cell::OnceCell<bool>,
) -> Result<ControlFlow<SessionPlan, Option<Box<HeterogeneousPlan>>>> {
    let limits = &selected.load_limits;
    let model_path = selected.model_path.as_deref();
    let Some((completion, requested)) = slots.split_last() else {
        return Ok(ControlFlow::Continue(None));
    };
    if requested.is_empty()
        || requested
            .iter()
            .any(|slot| !slot.provider.device_id().is_host_accessible())
        || graph
            .nodes()
            .values()
            .any(|node| node.has_runtime_artifact())
    {
        return Ok(ControlFlow::Continue(None));
    }
    let live_functions = nxrt_executor::contains_model_function_calls(graph);
    let ordinary_discovery = !live_functions
        || requested
            .iter()
            .all(|slot| crate::placement::compile_only_host_compiler(slot.provider.as_ref()));
    // Only the original Host cohort can settle standalone placement
    // or introduce forks for requested providers. Filtered retries and
    // explicit pairs only look for compiled covers.
    let full_host_order = full_order
        && requested
            .iter()
            .all(|slot| resident_device_plugin(slot.provider.as_ref()).is_none());
    if (!ordinary_discovery && !full_host_order)
        || (live_functions
            && ordinary_discovery
            && !*portable_audit.get_or_init(|| audit_flat_host_source(graph, limits)))
    {
        return Ok(ControlFlow::Continue(None));
    }
    // A strict Device that cannot offer cuts already had its whole attempt
    // and cannot contribute Host regions or source kernels. Otherwise keep
    // its slot so Host recovery cannot displace its Device cuts.
    let mut providers = Vec::with_capacity(slots.len());
    for slot in requested {
        if let Some(plugin) = resident_device_plugin(slot.provider.as_ref())
            && !plugin.spec().contract().allows_cpu_fallback()
            && matches!(
                plugin.device_placement()?,
                None | Some(DevicePlacement::Whole)
            )
        {
            continue;
        }
        providers.push(slot.clone());
    }
    if providers.is_empty() {
        return Ok(ControlFlow::Continue(None));
    }
    providers.push(completion.clone());
    let fork_plan = if full_host_order {
        plan_ordered_with_host_compiler_forks(
            graph,
            weights,
            &providers,
            preparation,
            selected,
            live_functions,
            portable_audit,
        )?
    } else {
        None
    };
    let plan = if let Some(plan) = fork_plan {
        plan
    } else if ordinary_discovery {
        let compile_fallback = || {
            let compiler = compiled_host_fallback(cpu, weights, limits)?;
            if let Some(compiler) = &compiler {
                attach_host_compiler(compiler, selected.shared_weights.as_deref())?;
            }
            Ok(compiler)
        };
        match crate::hetero::plan_ordered_host_cover(
            graph,
            &mut providers,
            weights,
            limits,
            model_path,
            preparation,
            Some((HostTerminal::for_session(selected), &compile_fallback)),
        ) {
            Ok(Some(plan)) => plan,
            Ok(_)
            | Err(
                SessionError::UnsupportedOp { .. }
                | SessionError::HeterogeneousExecutionUnsupported { .. },
            ) => {
                return Ok(ControlFlow::Continue(None));
            }
            Err(error) => return Err(error),
        }
    } else {
        return Ok(ControlFlow::Continue(None));
    };
    if plan.partitions.iter().all(Partition::is_extracted) {
        let retained = full_host_order.then(|| Box::new(plan));
        return Ok(ControlFlow::Continue(retained));
    }
    let session = build_host_candidate(
        plan,
        graph,
        weights,
        &providers,
        Some(cpu),
        log_growing_symbols,
        preparation,
        selected,
    )?;
    Ok(match session {
        Some(session) => ControlFlow::Break(session),
        None => ControlFlow::Continue(None),
    })
}

impl HostTerminal {
    fn for_session(selected: &BuildEnvironment) -> Self {
        if selected.fallback_ep.is_some() {
            Self::Configured
        } else {
            Self::Implicit
        }
    }
}

fn plan_ordered_with_host_compiler_forks(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    providers: &[ProviderPlacement],
    preparation: crate::PreparationOptions,
    selected: &BuildEnvironment,
    live_functions: bool,
    portable_audit: &std::cell::OnceCell<bool>,
) -> Result<Option<HeterogeneousPlan>> {
    let (terminal, requested) = providers
        .split_last()
        .expect("ordered Host cover includes a completion slot");
    let eligible = |slot: &ProviderPlacement| {
        crate::placement::host_compiler_candidate(
            slot.provider.as_ref(),
            selected.execution_resources.as_ref(),
        )
    };
    let terminal_kind = (selected
        .fallback_ep
        .as_ref()
        .is_none_or(|fallback| Arc::ptr_eq(fallback, &terminal.provider))
        && eligible(terminal))
    .then_some(HostTerminal::for_session(selected));
    let Some(index) = requested
        .iter()
        .position(|slot| slot.provider.host_region_compiler().is_none())
    else {
        return Ok(None);
    };
    let compiler_peers = if index == 0 {
        &requested[1..]
    } else {
        &requested[..index]
    };
    let has_compile_only_peer = compiler_peers
        .iter()
        .any(|slot| crate::placement::compile_only_host_compiler(slot.provider.as_ref()));
    // On flat source without live calls, the ordinary ordered pass already
    // uses installed compilers for the prefix. A later fork can complete it
    // without requiring those providers to disable their standalone path.
    let source_eligible = || {
        if live_functions {
            *portable_audit.get_or_init(|| audit_flat_host_source(graph, &selected.load_limits))
        } else {
            crate::hetero::is_unprepared_region_source(graph)
        }
    };
    if ((index == 0 || live_functions) && !has_compile_only_peer) || !source_eligible() {
        return Ok(None);
    }
    let terminal_kind = terminal_kind.filter(|_| has_compile_only_peer);
    let providers = if !has_compile_only_peer {
        // A legacy-capable prefix only authorizes converting the next slot
        // to a complete compiled tail. Otherwise resume ordinary discovery
        // before a later provider can bypass that slot's standalone kernels.
        &requested[..=index]
    } else if terminal_kind.is_some() {
        providers
    } else {
        requested
    };
    let prepared: Vec<_> = (0..providers.len())
        .map(|_| std::cell::OnceCell::new())
        .collect();
    let prepare = |index: usize| {
        let slot = &providers[index];
        if !eligible(slot) {
            return Ok(None);
        }
        if slot.provider.host_region_compiler().is_some() {
            if index == requested.len() {
                attach_host_compiler(&slot.provider, selected.shared_weights.as_deref())?;
            }
            return Ok(Some(slot));
        }
        let Some(compiler) =
            optional_host_compiler(&slot.provider, weights, &selected.load_limits)?
        else {
            return Ok(None);
        };
        crate::placement::validate_host_compiler_fork(
            slot.ep,
            &slot.provider,
            &compiler,
            selected.execution_resources.as_ref(),
        )?;
        attach_host_compiler(&compiler, selected.shared_weights.as_deref())?;
        Ok(Some(prepared[index].get_or_init(|| ProviderPlacement {
            ep: slot.ep,
            provider: compiler,
        })))
    };
    let regions = match crate::hetero::discover_ordered_host_cover_with_compilers(
        graph,
        providers,
        weights,
        &selected.load_limits,
        selected.model_path.as_deref(),
        index,
        terminal_kind,
        &prepare,
    ) {
        Ok(Some(regions)) => regions,
        Ok(None)
        | Err(
            SessionError::UnsupportedOp { .. }
            | SessionError::HeterogeneousExecutionUnsupported { .. },
        ) => return Ok(None),
        Err(error) => return Err(error),
    };
    let Some(first) = regions.first() else {
        return Ok(None);
    };
    let mut forks = Vec::new();
    let mut candidates = std::borrow::Cow::Borrowed(providers);
    if prepared.iter().any(|slot| slot.get().is_some()) {
        if regions.iter().all(|region| region.ep == first.ep) {
            return Ok(None);
        }
        for (candidate, fork) in candidates.to_mut().iter_mut().zip(prepared) {
            if let Some(fork) = fork.into_inner()
                && regions
                    .iter()
                    .any(|region| region.ep == fork.ep && region.is_compiled_host())
            {
                forks.push(HostCompilerFork {
                    ep: fork.ep,
                    registration: Arc::downgrade(&candidate.provider),
                    compiler: Arc::clone(&fork.provider),
                });
                *candidate = fork;
            }
        }
        if forks.is_empty() {
            return Ok(None);
        }
    } else if live_functions {
        // Without a participating fork this cohort is not eligible for
        // ordinary live-function discovery.
        return Ok(None);
    }
    // Keep the exact installed registrations when discovery needed no fork.
    match bind_discovered_host_cover(
        graph,
        regions,
        &candidates,
        weights,
        selected.model_path.as_deref(),
        Some(preparation),
    ) {
        Ok(mut plan) => {
            plan.bind_host_compiler_forks(forks);
            Ok(Some(plan))
        }
        Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn try_build_ordered_homogeneous_host_cover(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    providers: impl IntoIterator<Item = ProviderPlacement>,
    mode: BuildPlacement,
    selected: &BuildEnvironment,
) -> Result<Option<SessionPlan>> {
    // Neither the source nor the caller's expansion limits change between providers.
    let audit = std::cell::OnceCell::new();
    for provider in providers {
        let mode = BuildPlacement {
            selection: Selection::Ordered(provider.ep),
            hetero_enabled: false,
            ..mode
        };
        if let Some(session) = try_build_homogeneous_host_cover(
            graph,
            weights,
            provider,
            mode,
            selected,
            HomogeneousHostSearch::PreferWhole(&audit),
        )? {
            return Ok(Some(session));
        }
    }
    Ok(None)
}

fn try_build_homogeneous_host_cover(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    provider: ProviderPlacement,
    mode: BuildPlacement,
    selected: &BuildEnvironment,
    search: HomogeneousHostSearch<'_>,
) -> Result<Option<SessionPlan>> {
    let prefer_whole = matches!(search, HomogeneousHostSearch::PreferWhole(_));
    let Some(compiler) = provider.provider.host_region_compiler() else {
        return Ok(None);
    };
    if !allows_host_region_selection(mode, selected)
        || !provider.provider.device_id().is_host_accessible()
        || (!prefer_whole && compiler.automatic_host_fallback().is_none())
        || graph
            .nodes()
            .values()
            .any(|node| node.has_runtime_artifact())
    {
        return Ok(None);
    }

    let limits = &selected.load_limits;
    if nxrt_executor::contains_model_function_calls(graph) {
        let HomogeneousHostSearch::PreferWhole(audit) = &search else {
            return Ok(None);
        };
        if !crate::placement::compile_only_host_compiler(provider.provider.as_ref())
            || !*audit.get_or_init(|| {
                if graph.subgraphs().is_empty() {
                    audit_flat_host_source(graph, limits)
                } else {
                    crate::hetero::is_portable_host_region_tree(graph)
                        && crate::hetero::host_source_fits_function_expansion_budget(graph, limits)
                }
            })
        {
            return Ok(None);
        }
    }
    if let HomogeneousHostSearch::Automatic(attempted) = search {
        *attempted = true;
    }
    let path = selected.model_path.as_deref();
    let mut providers = [provider];
    let plan = if prefer_whole {
        crate::hetero::plan_ordered_host_cover(
            graph,
            &mut providers,
            weights,
            limits,
            path,
            mode.preparation,
            None,
        )
    } else {
        match crate::hetero::plan_automatic_host_cover(
            graph,
            &mut providers,
            weights,
            limits,
            path,
            mode.preparation,
            None,
        ) {
            Ok(AutomaticHostCover::Ordinary(Some(offer))) => {
                return build_whole_host_with_offer(
                    offer,
                    graph,
                    weights,
                    &providers[0],
                    mode,
                    selected,
                )
                .map(Some);
            }
            other => other.map(AutomaticHostCover::into_plan),
        }
    };
    match plan {
        Ok(Some(plan)) => build_host_candidate(
            plan,
            graph,
            weights,
            &providers,
            None,
            mode.log_growing_symbols,
            mode.preparation,
            selected,
        ),
        Ok(None)
        | Err(
            SessionError::UnsupportedOp { .. }
            | SessionError::HeterogeneousExecutionUnsupported { .. },
        ) => Ok(None),
        Err(error) => Err(error),
    }
}

enum HomogeneousHostSearch<'a> {
    PreferWhole(&'a std::cell::OnceCell<bool>),
    Automatic(&'a mut bool),
}

fn allows_host_region_selection(mode: BuildPlacement, selected: &BuildEnvironment) -> bool {
    !mode.require_cuda && !mode.preserve_single_opset && selected.node_state_scope.is_none()
}

pub(super) enum HostPreparation<'a> {
    Sole,
    WithFallback(&'a Arc<dyn ExecutionProvider>),
    ReservedOffer,
}

/// Only a clean provider decline can start a new search. A previously
/// accepted whole offer can also cover missing ordinary kernels. Once
/// preparation succeeds, all later failures belong to the selected plan.
pub(super) fn probe_ordinary_host_candidate(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    provider: &Arc<dyn ExecutionProvider>,
    mode: BuildPlacement,
    selected: &BuildEnvironment,
    preparation: HostPreparation<'_>,
) -> Result<ControlFlow<SessionPlan, SessionError>> {
    let fallback = match preparation {
        HostPreparation::Sole => None,
        HostPreparation::WithFallback(ep) => Some(ep),
        HostPreparation::ReservedOffer => selected.fallback_ep.as_ref(),
    };
    // Let ordinary preparation mutate a private copy without changing the
    // original coordinates needed for closed Host offers.
    let ordinary = build_selected_for_session_with_failure_phase(
        graph.as_ref().clone(),
        Arc::clone(weights),
        Arc::clone(provider),
        mode,
        BuildEnvironment {
            load_limits: selected.load_limits,
            node_state_scope: selected.node_state_scope.clone(),
            fallback_ep: fallback.cloned(),
            execution_resources: selected.execution_resources.clone(),
            model_path: selected.model_path.clone(),
            shared_weights: selected.shared_weights.clone(),
        },
    );
    let decline = match ordinary {
        Ok(executor) => return Ok(ControlFlow::Break(SessionPlan::direct(executor))),
        Err(SelectedBuildFailure::ProviderPreparation(error)) => SessionError::from(error),
        Err(failure) => return Err(failure.into_error().into()),
    };
    let reserved = matches!(preparation, HostPreparation::ReservedOffer);
    // A factory-probed candidate already handled its own complete coverage
    // report. A later preparation error cannot reopen a reserved offer.
    if reserved && provider.requires_candidate_kernel_probe() {
        return Err(decline);
    }
    match &decline {
        SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined {
            ..
        }) => Ok(ControlFlow::Continue(decline)),
        SessionError::UnsupportedOp { .. } if reserved => Ok(ControlFlow::Continue(decline)),
        _ => Err(decline),
    }
}

fn build_whole_host_with_offer(
    offer: Partition,
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    provider: &ProviderPlacement,
    mode: BuildPlacement,
    selected: &BuildEnvironment,
) -> Result<SessionPlan> {
    let decline = match probe_ordinary_host_candidate(
        graph,
        weights,
        &provider.provider,
        mode,
        selected,
        HostPreparation::ReservedOffer,
    )? {
        ControlFlow::Break(plan) => return Ok(plan),
        ControlFlow::Continue(decline) => decline,
    };
    tracing::trace!(%decline, "trying the complete Host offer after ordinary whole-provider admission declined");
    let providers = std::slice::from_ref(provider);
    let plan = match bind_discovered_host_cover(
        graph,
        vec![offer],
        providers,
        weights,
        selected.model_path.as_deref(),
        Some(mode.preparation),
    ) {
        Ok(plan) => plan,
        Err(error @ SessionError::HeterogeneousExecutionUnsupported { .. }) => {
            tracing::trace!(%error, "the reserved whole Host offer cannot be bound");
            return Err(decline);
        }
        Err(error) => return Err(error),
    };
    build_host_candidate(
        plan,
        graph,
        weights,
        providers,
        None,
        mode.log_growing_symbols,
        mode.preparation,
        selected,
    )?
    .ok_or(decline)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Host cover construction retains the caller's preparation and original fallback"
)]
pub(super) fn build_host_candidate(
    plan: HeterogeneousPlan,
    graph: &Graph,
    weights: &Arc<WeightStore>,
    providers: &[ProviderPlacement],
    fallback: Option<&Arc<dyn ExecutionProvider>>,
    log_growing_symbols: bool,
    preparation: crate::PreparationOptions,
    selected: &BuildEnvironment,
) -> Result<Option<SessionPlan>> {
    let winner = if let [first, rest @ ..] = plan.partitions.as_slice()
        && rest.iter().all(|region| region.ep == first.ep)
    {
        Some(providers.iter().find(|slot| slot.ep == first.ep).ok_or_else(|| {
            SessionError::Internal(format!(
                "compiled Host cover selected unknown EpId({}); rebuild it with the original provider list",
                first.ep.0,
            ))
        })?)
    } else {
        None
    };
    let owner = if let Some(slot) = winner {
        &slot.provider
    } else {
        let cpu = fallback.ok_or_else(|| {
            SessionError::Internal(
                "mixed Host cover has no Host allocation owner; rebuild it with the configured CPU fallback".into(),
            )
        })?;
        if let Some(terminal) = providers.last()
            && Arc::ptr_eq(&terminal.provider, cpu)
            && cpu.host_region_compiler().is_none()
            && plan
                .partitions
                .iter()
                .any(|region| region.ep == terminal.ep && region.is_extracted())
        {
            attach_host_compiler(cpu, selected.shared_weights.as_deref())?;
        }
        // An appended, unused CPU need not join the caller's resource domain.
        match &selected.execution_resources {
            Some(resources)
                if selected.fallback_ep.is_none()
                    && !cpu
                        .resource_domain()
                        .is_some_and(|domain| resources.uses_domain(domain)) =>
            {
                &providers[0].provider
            }
            _ => cpu,
        }
    };
    match SessionPlan::build_with_logging(
        plan,
        graph,
        weights,
        winner.map_or(providers, std::slice::from_ref),
        owner,
        selected.execution_resources.clone(),
        log_growing_symbols,
        preparation,
        &selected.load_limits,
        selected.shared_weights.clone(),
        fallback,
    ) {
        Ok(execution) => Ok(Some(execution)),
        Err(SessionError::LegacyHostBoundaryDeclined { reason }) => {
            // Ordinary placement may select different boundaries. No accepted
            // Host offer has been compiled in this abandoned attempt.
            tracing::trace!(%reason, "declining Host cover with an extracted region");
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

pub(super) fn authorize_whole_fallback(
    source: &Graph,
    requested: Arc<dyn ExecutionProvider>,
    environment: &BuildEnvironment,
    placement: BuildPlacement,
) -> Result<Arc<dyn ExecutionProvider>> {
    let cpu = resolve_cpu_fallback(environment.fallback_ep.as_ref())?;
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: requested,
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::clone(&cpu),
        },
    ];
    match crate::hetero::guard_heterogeneous_fallback(
        source,
        &providers,
        placement.hetero_enabled,
        &environment.load_limits,
    ) {
        Ok(()) => {}
        Err(error @ SessionError::UnsupportedOp { .. }) if placement.unclaimed_host_discovery => {
            tracing::trace!(%error, "letting the whole CPU provider prepare an unclaimed Host source");
        }
        Err(error) => return Err(error),
    }
    Ok(cpu)
}

pub(super) fn compile_child(
    request: ChildBuildRequest,
    policy: crate::SessionRuntimePolicy,
) -> Result<Executor> {
    build_child(request, policy, hetero_placement_env_enabled(false))
        .and_then(SessionPlan::into_control_flow_child)
}

pub(super) fn build_child(
    ChildBuildRequest {
        graph,
        weights,
        ep,
        fallback_ep,
        node_state_scope,
        shared_weights,
        execution_resources,
        load_limits,
    }: ChildBuildRequest,
    runtime_policy: crate::SessionRuntimePolicy,
    hetero_enabled: bool,
) -> Result<SessionPlan> {
    build_with_placement(
        graph,
        weights,
        ep,
        SessionBuildEnvironment {
            placement_mode: BuildPlacement {
                preparation: crate::PreparationOptions::Fixed,
                require_cuda: runtime_policy.require_cuda,
                log_growing_symbols: runtime_policy.log_growing_symbols,
                hetero_enabled,
                unclaimed_host_discovery: false,
                selection: Selection::Automatic,
                preserve_single_opset: false,
            },
            selected: BuildEnvironment {
                load_limits,
                fallback_ep,
                node_state_scope: Some(node_state_scope),
                execution_resources,
                model_path: None,
                shared_weights,
            },
        },
    )
}

pub(super) fn prepare_for_placement(
    graph: &mut Graph,
    fallback: Option<&Arc<dyn ExecutionProvider>>,
) -> Result<()> {
    if let Some(fallback) = fallback {
        validate_cpu_fallback(fallback.as_ref())?;
    }
    Ok(prepare_execution(graph)?)
}

fn can_recover_sole_host(
    graph: &Graph,
    ep: &dyn ExecutionProvider,
    mode: BuildPlacement,
    selected: &BuildEnvironment,
) -> bool {
    matches!(mode.selection, Selection::Automatic)
        && allows_host_region_selection(mode, selected)
        && selected.fallback_ep.is_none()
        && crate::placement::compile_only_host_compiler(ep)
        && if graph.subgraphs().is_empty() {
            crate::hetero::is_unprepared_region_source(graph)
        } else {
            // Private bodies require an exact whole offer. Discovery
            // audits all live calls before asking for that offer.
            crate::hetero::is_portable_host_region_tree(graph)
        }
}

fn build_sole_host_with_recovery(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    slot: ProviderPlacement,
    mode: BuildPlacement,
    selected: &BuildEnvironment,
) -> Result<SessionPlan> {
    let decline = match probe_ordinary_host_candidate(
        graph,
        weights,
        &slot.provider,
        mode,
        selected,
        HostPreparation::Sole,
    )? {
        ControlFlow::Break(plan) => return Ok(plan),
        ControlFlow::Continue(decline) => decline,
    };
    recover_sole_host_cover(graph, weights, slot, mode, selected, decline)
}

fn build_explicit_host_pair(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    provider: Arc<dyn ExecutionProvider>,
    fallback: Arc<dyn ExecutionProvider>,
    mode: BuildPlacement,
    mut selected: BuildEnvironment,
    has_live_functions: bool,
) -> Result<SessionPlan> {
    if !has_live_functions
        && provider.device_type() != DeviceType::Cpu
        && crate::hetero::validate_execution_subset(graph).is_ok()
    {
        // Legacy mixed discovery checked the source before the whole build.
        nxrt_loader::function_inline::IrFunctionExpansionBudget::new(&selected.load_limits)
            .graph(graph, 0)?;
    }
    let decline = match probe_ordinary_host_candidate(
        graph,
        weights,
        &provider,
        mode,
        &selected,
        HostPreparation::WithFallback(&fallback),
    )? {
        ControlFlow::Break(plan) => return Ok(plan),
        ControlFlow::Continue(decline) => decline,
    };
    selected.execution_resources = crate::executor::bind_execution_resources(
        provider.as_ref(),
        weights,
        selected.execution_resources.as_ref(),
    )?;
    let slots = [
        ProviderPlacement {
            ep: EpId(0),
            provider,
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: fallback.clone(),
        },
    ];
    try_build_ordered_host_cover(
        graph,
        weights,
        &slots,
        &fallback,
        mode.preparation,
        mode.log_growing_symbols,
        &selected,
        false,
        &std::cell::OnceCell::new(),
    )?
    .break_value()
    .ok_or(decline)
}

pub(super) fn recover_sole_host_cover(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    slot: ProviderPlacement,
    mode: BuildPlacement,
    selected: &BuildEnvironment,
    decline: SessionError,
) -> Result<SessionPlan> {
    if !can_recover_sole_host(graph, slot.provider.as_ref(), mode, selected) {
        return Err(decline);
    }
    tracing::trace!(%decline, "trying a complete Host cover after the sole compiler declined");
    try_build_homogeneous_host_cover(
        graph,
        weights,
        slot,
        mode,
        selected,
        HomogeneousHostSearch::PreferWhole(&std::cell::OnceCell::new()),
    )?
    .ok_or(decline)
}

pub(super) fn build_terminal_candidate(
    graph: Arc<Graph>,
    weights: Arc<WeightStore>,
    slot: ProviderPlacement,
    environment: SessionBuildEnvironment,
) -> Result<SessionPlan> {
    if can_recover_sole_host(
        &graph,
        slot.provider.as_ref(),
        environment.placement_mode,
        &environment.selected,
    ) {
        return build_sole_host_with_recovery(
            &graph,
            &weights,
            slot,
            environment.placement_mode,
            &environment.selected,
        );
    }
    build_whole_candidate(graph, weights, slot.provider, environment, None)
}

pub(super) fn build_with_placement(
    mut graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    mut environment: SessionBuildEnvironment,
) -> Result<SessionPlan> {
    prepare_for_placement(&mut graph, environment.selected.fallback_ep.as_ref())?;
    let exclusive = ep.requires_exclusive_graph_claim();
    let exclusive_host_recovery = exclusive
        && can_recover_sole_host(
            &graph,
            ep.as_ref(),
            environment.placement_mode,
            &environment.selected,
        );
    if matches!(environment.placement_mode.selection, Selection::Assigned(_))
        || (exclusive && !exclusive_host_recovery)
    {
        return build_whole_candidate(Arc::new(graph), weights, ep, environment, None);
    }
    let graph = Arc::new(graph);
    let mut homogeneous_host_discovery_attempted = false;
    if !exclusive
        && !environment.placement_mode.hetero_enabled
        && let Some(exec) = try_build_homogeneous_host_cover(
            &graph,
            &weights,
            ProviderPlacement {
                ep: EpId(0),
                provider: ep.clone(),
            },
            environment.placement_mode,
            &environment.selected,
            HomogeneousHostSearch::Automatic(&mut homogeneous_host_discovery_attempted),
        )?
    {
        return Ok(exec);
    }
    let host_fallback = if exclusive || environment.placement_mode.require_cuda {
        None
    } else {
        automatic_host_fallback(&graph, &ep, &environment)
    };
    let (host_fallback, no_declared_fallback) = match host_fallback {
        Some(AutomaticHostFallback::WholeFirst {
            cpu,
            has_live_functions,
        }) => {
            if has_live_functions {
                // Keep legacy legalization and its diagnostics ahead of this
                // retry where they already applied. Closed discovery still
                // uses the unmodified source and audits portable expansion.
                if let Some(exec) = try_build(&graph, &weights, &ep, &mut environment, None, false)?
                {
                    return Ok(exec);
                }
            }
            return build_explicit_host_pair(
                &graph,
                &weights,
                ep,
                cpu,
                environment.placement_mode,
                environment.selected,
                has_live_functions,
            );
        }
        Some(AutomaticHostFallback::Regions(pair)) => (Some(pair), false),
        Some(AutomaticHostFallback::NoDeclaredFallback) => (None, true),
        None => (None, false),
    };
    let may_retry_host_cover = !homogeneous_host_discovery_attempted && host_fallback.is_none();
    if !exclusive
        && let Some(exec) = try_build(
            &graph,
            &weights,
            &ep,
            &mut environment,
            host_fallback,
            no_declared_fallback,
        )?
    {
        if let Some(scope) = &environment.selected.node_state_scope {
            scope.mark_mixed_placement()?;
        }
        return Ok(exec);
    }
    let SessionBuildEnvironment {
        placement_mode,
        selected,
    } = environment;
    if may_retry_host_cover
        && (exclusive_host_recovery
            || can_recover_sole_host(&graph, ep.as_ref(), placement_mode, &selected))
    {
        return build_sole_host_with_recovery(
            &graph,
            &weights,
            ProviderPlacement {
                ep: EpId(0),
                provider: ep,
            },
            placement_mode,
            &selected,
        );
    }
    build_selected_for_session(
        Arc::unwrap_or_clone(graph),
        weights,
        ep,
        placement_mode,
        selected,
    )
    .map(SessionPlan::direct)
}

struct CertifiedDevice<'a> {
    ep: &'a Arc<dyn ExecutionProvider>,
    plugin: &'a crate::PluginExecutionProvider,
    memory: DevicePlacement,
    policy: DeviceCoverPolicy,
}

fn certified_device_settings<'a>(
    graph: &Graph,
    ep: &'a Arc<dyn ExecutionProvider>,
    mode: BuildPlacement,
    selected: &BuildEnvironment,
    audited_function_cuts: bool,
) -> Result<Option<CertifiedDevice<'a>>> {
    if (mode.require_cuda && ep.device_type() != DeviceType::Cuda)
        || selected.node_state_scope.is_some()
    {
        return Ok(None);
    }
    let Some(plugin) = resident_device_plugin(ep.as_ref()) else {
        return Ok(None);
    };
    // Keep export sources serializable and consume an already-compiled
    // context only as a complete program on the primary.
    let memory = if crate::epcontext_cache::has_context(graph) {
        if !matches!(mode.selection, Selection::Automatic) {
            return Ok(None);
        }
        DevicePlacement::Whole
    } else if mode.preserve_single_opset {
        DevicePlacement::Whole
    } else {
        let Some(memory) = plugin.device_placement()? else {
            return Ok(None);
        };
        memory
    };
    let cpu = plugin.host_context();
    // Splitting cannot change the verified function catalog. Shared weights
    // follow the session guard through both Device cuts and Host preparation.
    let preserve_whole_program =
        !audited_function_cuts && nxrt_executor::contains_model_function_calls(graph);
    let can_govern_cuts = match memory {
        DevicePlacement::Whole => false,
        DevicePlacement::Governed(_) => true,
        // An ordered candidate can retry on the same Device, but it cannot
        // replace a caller-owned execution scope or ask for Host completion.
        #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
        DevicePlacement::Probe { .. } => match mode.selection {
            Selection::Automatic => true,
            Selection::Ordered(_) => selected.execution_resources.is_none(),
            Selection::Assigned(_) => false,
        },
    };
    let single_device = |slot| {
        if can_govern_cuts && !preserve_whole_program {
            DeviceCoverPolicy::DeviceOnly(slot)
        } else {
            DeviceCoverPolicy::WholeDevice(slot)
        }
    };
    let mut policy = if let Selection::Assigned(slot) | Selection::Ordered(slot) = mode.selection {
        single_device(slot)
    } else if matches!(memory, DevicePlacement::Whole)
        // The plugin's allocator still owns its complete program. A different
        // caller fallback must never authorize a fork of this Host compiler.
        || selected.fallback_ep.as_ref().is_some_and(|configured| !Arc::ptr_eq(configured, cpu))
        || mode.require_cuda
        || !mode.hetero_enabled
        || preserve_whole_program
    {
        single_device(EpId(1))
    } else {
        DeviceCoverPolicy::AllowHostCompilerFork {
            host: EpId(0),
            device: EpId(1),
            optional: false,
        }
    };
    if graph
        .nodes()
        .values()
        .any(|node| node.has_runtime_artifact())
    {
        return Ok(None);
    }
    match policy.validate_source(graph, plugin) {
        Ok(geometry) => {
            if !geometry.permits_cuts(plugin.is_governed_static_device()) {
                policy = DeviceCoverPolicy::WholeDevice(policy.device_slot());
            }
        }
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
            tracing::trace!(%placement_summary, "keeping strict Device placement for this source graph");
            return Ok(None);
        }
        Err(error) => return Err(error),
    }
    if !cpu.device_id().is_host_accessible() {
        tracing::trace!(
            provider = ep.name(),
            "declining mixed Device placement without the configured Host compilation context"
        );
        return Ok(None);
    }
    Ok(Some(CertifiedDevice {
        ep,
        plugin,
        memory,
        policy,
    }))
}

#[derive(Default)]
pub(super) struct WholeProbe {
    device: Option<Box<OrderedDeviceOffers>>,
    pub(super) coverage: Option<Box<nxrt_executor::selected::CoverageDecline>>,
}

/// Compile a prepared candidate. An ordered whole-provider probe may not
/// complete a partial Device claim with Host regions.
pub(super) fn build_whole_candidate(
    graph: Arc<Graph>,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    environment: SessionBuildEnvironment,
    whole_decline: Option<&mut WholeProbe>,
) -> Result<SessionPlan> {
    let Some(candidate) = certified_device_settings(
        &graph,
        &ep,
        environment.placement_mode,
        &environment.selected,
        false,
    )?
    else {
        return match build_selected_for_session_with_failure_phase(
            Arc::unwrap_or_clone(graph),
            weights,
            ep,
            environment.placement_mode,
            environment.selected,
        ) {
            Ok(exec) => Ok(SessionPlan::direct(exec)),
            Err(SelectedBuildFailure::ProviderPreparation(
                nxrt_executor::RuntimeError::CoverageDeclined(report),
            )) => {
                let reason = report.to_string();
                if let Some(probe) = whole_decline {
                    probe.coverage = Some(report);
                }
                Err(SessionError::OrderedProviderDeclined { reason })
            }
            Err(failure) => Err(failure.into_error().into()),
        };
    };
    let search = whole_decline.map_or(DeviceSearch::Probe, |probe| {
        DeviceSearch::Record(&mut probe.device)
    });
    candidate.build(&graph, &weights, environment.placement_mode, &environment.selected, search)?
        .ok_or_else(|| SessionError::Internal(format!(
            "provider '{}' lost its validated Device graph during placement. Check the registered geometry and tensor ports",
            ep.name(),
        )))
}

impl CertifiedDevice<'_> {
    /// Whole selection and Host completion use the same registration,
    /// resource binding and error boundary. Only admission may decline.
    fn build(
        self,
        graph: &Arc<Graph>,
        weights: &Arc<WeightStore>,
        mode: BuildPlacement,
        selected: &BuildEnvironment,
        search: DeviceSearch<'_>,
    ) -> Result<Option<SessionPlan>> {
        let Self {
            ep,
            plugin,
            memory,
            policy,
        } = self;
        let build = DeviceBuild {
            shared_weights: selected.shared_weights.clone(),
            limits: &selected.load_limits,
            model_path: selected.model_path.as_deref(),
            preparation: mode.preparation,
            log_growing_symbols: mode.log_growing_symbols,
            resources: crate::executor::bind_execution_resources(
                ep.as_ref(),
                weights,
                selected.execution_resources.as_ref(),
            )?,
        };
        nxrt_loader::validate_native_operators(graph)?;
        let plan = |device, scratch_bytes, policy, search| {
            // SAFETY: a whole program compiles once. Only governed registrations
            // certify independent Compile batches on this exact pinned image.
            unsafe {
                SessionPlan::build_automatic_for_session(
                    RegionSource::Session(graph),
                    weights,
                    plugin.host_context().clone(),
                    device,
                    scratch_bytes,
                    &build,
                    policy,
                    search,
                )
            }
        };
        let cover = match memory {
            DevicePlacement::Whole => plan(ep.clone(), usize::MAX, policy, DeviceSearch::Probe),
            DevicePlacement::Governed(scratch_bytes) => {
                plan(ep.clone(), scratch_bytes, policy, search)
            }
            #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
            DevicePlacement::Probe { ordinal } => {
                // The standard factory owns its allocations and may support kernels
                // absent from the governed profile. Only a discovery decline can
                // authorize a second factory, never a Compile or binding failure.
                let decline = match plan(
                    ep.clone(),
                    usize::MAX,
                    DeviceCoverPolicy::WholeDevice(policy.device_slot()),
                    DeviceSearch::Probe,
                ) {
                    Ok(cover) => return Ok(cover),
                    Err(
                        decline @ SessionError::Optimize(
                            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. },
                        ),
                    ) if matches!(
                        policy,
                        DeviceCoverPolicy::AllowHostCompilerFork { .. }
                            | DeviceCoverPolicy::DeviceOnly(_)
                    ) =>
                    {
                        decline
                    }
                    Err(error) => return Err(ordered_device_decline(mode.selection, error)),
                };
                let Some((governed, scratch_bytes)) = plugin
                    .probe_governed_mixed_device(ordinal)
                    .map_err(|error| {
                    SessionError::ExecutionProviderUnavailable(format!(
                        "{decline}; could not fund Device regions on ordinal {ordinal}: {error}"
                    ))
                })?
                else {
                    let reason = format!(
                        "{decline}; no free memory on Device ordinal {ordinal} for a governed cover; free accelerator memory, select another device, or use CPU",
                    );
                    return Err(if matches!(mode.selection, Selection::Ordered(_)) {
                        SessionError::OrderedProviderDeclined { reason }
                    } else {
                        SessionError::ExecutionProviderUnavailable(reason)
                    });
                };
                plan(
                    Arc::new(governed),
                    scratch_bytes,
                    policy,
                    DeviceSearch::Probe,
                )
            }
        };
        cover.map_err(|error| ordered_device_decline(mode.selection, error))
    }
}

pub(super) fn try_build_ordered_device_host_cover(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    slots: &[ProviderPlacement],
    mode: BuildPlacement,
    selected: &BuildEnvironment,
    audit_function_cuts: bool,
    whole_declines: &[WholeProbe],
) -> Result<Option<SessionPlan>> {
    if !mode.hetero_enabled || mode.require_cuda {
        return Ok(None);
    }
    let Some((fallback_slot, requested)) = slots.split_last() else {
        return Ok(None);
    };
    // The appended CPU can complete a Device cover only when the caller
    // supplied it. With no explicit fallback, only ordered slots are eligible.
    let hosts = match &selected.fallback_ep {
        Some(host) if Arc::ptr_eq(host, &fallback_slot.provider) => {
            std::slice::from_ref(fallback_slot)
        }
        Some(_) => return Ok(None),
        None => requested,
    };
    if explicit_mixed_cpu_owner(hosts).is_none() {
        return Ok(None);
    }
    if audit_function_cuts
        && (!crate::hetero::is_unprepared_region_source(graph)
            || !crate::hetero::is_flat_host_region_source(graph)
            || !crate::hetero::host_source_fits_function_expansion_budget(
                graph,
                &selected.load_limits,
            ))
    {
        return Ok(None);
    }
    debug_assert_eq!(requested.len(), whole_declines.len());
    for (slot, whole_decline) in requested.iter().zip(whole_declines) {
        let Some(mut candidate) = certified_device_settings(
            graph,
            &slot.provider,
            BuildPlacement {
                selection: Selection::Ordered(slot.ep),
                ..mode
            },
            selected,
            audit_function_cuts,
        )?
        else {
            continue;
        };
        let (DevicePlacement::Governed(_), DeviceCoverPolicy::DeviceOnly(device)) =
            (candidate.memory, candidate.policy)
        else {
            continue;
        };
        let Some(completion) = hosts
            .iter()
            .find(|host| Arc::ptr_eq(candidate.plugin.host_context(), &host.provider))
        else {
            continue;
        };
        candidate.policy = DeviceCoverPolicy::AllowHostCompilerFork {
            host: completion.ep,
            device,
            optional: true,
        };
        let search = whole_decline
            .device
            .as_deref()
            .map_or(DeviceSearch::Probe, DeviceSearch::Resume);
        if let Some(cover) = candidate.build(graph, weights, mode, selected, search)? {
            return Ok(Some(cover));
        }
    }
    Ok(None)
}

fn ordered_device_decline(selection: Selection, error: SessionError) -> SessionError {
    match error {
        SessionError::Optimize(
            decline @ nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. },
        ) if matches!(selection, Selection::Ordered(_)) => SessionError::OrderedProviderDeclined {
            reason: decline.to_string(),
        },
        error => error,
    }
}

struct HostPair {
    cpu: Arc<dyn ExecutionProvider>,
    /// Only discovery can decline back to the original standalone candidates.
    /// A selected compiler failure is always terminal.
    retry_standalone: bool,
}

enum AutomaticHostFallback {
    NoDeclaredFallback,
    Regions(HostPair),
    WholeFirst {
        cpu: Arc<dyn ExecutionProvider>,
        has_live_functions: bool,
    },
}

fn automatic_host_fallback(
    graph: &Graph,
    ep: &Arc<dyn ExecutionProvider>,
    environment: &SessionBuildEnvironment,
) -> Option<AutomaticHostFallback> {
    let selected = &environment.selected;
    if !environment.placement_mode.hetero_enabled
        || !allows_host_region_selection(environment.placement_mode, selected)
    {
        return None;
    }
    let declared = ep.host_region_compiler()?.automatic_host_fallback();
    let configured = selected.fallback_ep.as_ref();
    if declared.is_none() && configured.is_none() {
        return Some(AutomaticHostFallback::NoDeclaredFallback);
    }
    if declared.as_ref().is_some_and(|fallback| {
        Arc::ptr_eq(ep, fallback) || configured.is_some_and(|cpu| !Arc::ptr_eq(cpu, fallback))
    }) {
        return None;
    }
    if graph.values().values().any(|value| {
        value
            .tensor_dtype()
            .is_none_or(|dtype| dtype == nxrt_ir::DataType::String)
    }) || graph
        .nodes()
        .values()
        .any(|node| node.has_runtime_artifact())
        || nxrt_loader::ep_context_nodes(graph).next().is_some()
    {
        return None;
    }
    let has_live_functions = nxrt_executor::contains_model_function_calls(graph);
    if let Some(cpu) = declared {
        return (!has_live_functions).then(|| {
            AutomaticHostFallback::Regions(HostPair {
                retry_standalone: cpu.host_region_compiler().is_some(),
                cpu,
            })
        });
    }
    let cpu = configured?;
    if !matches!(environment.placement_mode.selection, Selection::Automatic)
        || ep.allows_implicit_cpu_retry()
        || Arc::ptr_eq(ep, cpu)
        || !graph.subgraphs().is_empty()
        || !crate::placement::allows_implicit_host_compiler(ep.as_ref())
        || resident_device_plugin(ep.as_ref()).is_some()
        || !crate::hetero::is_unprepared_region_source(graph)
        || crate::hetero::validate_host_split_boundary(graph).is_err()
    {
        return None;
    }
    // A closed primary or completion cannot form an ordinary split.
    // Preserve its whole-provider preparation priority. A standalone CPU
    // primary can still move the graph directly into its executor.
    let closed_primary = ep.requires_closed_source_regions();
    if !closed_primary && (has_live_functions || ep.device_type() == DeviceType::Cpu) {
        return None;
    }
    if closed_primary || crate::placement::compile_only_host_compiler(cpu.as_ref()) {
        return Some(AutomaticHostFallback::WholeFirst {
            cpu: cpu.clone(),
            has_live_functions,
        });
    }
    // The caller supplied this exact completion provider. Use the same
    // discovery, cost checks and lazy CPU compiler as a provider-selected
    // pair. A discovery decline must preserve the original standalone split.
    (crate::placement::allows_implicit_host_compiler(cpu.as_ref())
        && !cpu.requires_exclusive_graph_claim()
        && !cpu.requires_closed_source_regions()
        && resident_device_plugin(cpu.as_ref()).is_none())
    .then(|| {
        AutomaticHostFallback::Regions(HostPair {
            cpu: cpu.clone(),
            retry_standalone: true,
        })
    })
}

fn try_build(
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    ep: &Arc<dyn ExecutionProvider>,
    environment: &mut SessionBuildEnvironment,
    host_fallback: Option<HostPair>,
    no_declared_fallback: bool,
) -> Result<Option<SessionPlan>> {
    let BuildPlacement {
        require_cuda,
        log_growing_symbols,
        hetero_enabled,
        ..
    } = environment.placement_mode;
    if require_cuda {
        return Ok(None);
    }
    let discover_host = host_fallback.is_some();
    if ep.device_type() == DeviceType::Cpu && !discover_host {
        return Ok(None);
    }
    let managed_strings = needs_host_string_split(graph, ep.as_ref());
    if !(hetero_enabled || managed_strings) {
        return Ok(None);
    }
    let legacy_source_is_eligible = |mode: &mut BuildPlacement| {
        if managed_strings {
            return Ok(true);
        }
        match crate::hetero::validate_execution_subset(graph) {
            Ok(()) => Ok(true),
            Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => {
                mode.hetero_enabled = false;
                Ok(false)
            }
            Err(error) => Err(error),
        }
    };
    if !discover_host && !legacy_source_is_eligible(&mut environment.placement_mode)? {
        return Ok(None);
    }
    let sole_closed_host = !discover_host
        && environment.selected.fallback_ep.is_none()
        && !ep.allows_implicit_cpu_retry()
        && crate::placement::compile_only_host_compiler(ep.as_ref())
        && crate::hetero::is_unprepared_region_source(graph);
    if sole_closed_host && !nxrt_executor::contains_model_function_calls(graph) {
        // The implicit CPU cannot form a split without a source assignment
        // on the requested provider. Keep the legacy source-limit check,
        // but let the selected Host compiler admit the graph instead.
        nxrt_loader::function_inline::IrFunctionExpansionBudget::new(
            &environment.selected.load_limits,
        )
        .graph(graph, 0)?;
        return Ok(None);
    }
    let (cpu, retry_standalone) = match host_fallback {
        Some(HostPair {
            cpu,
            retry_standalone,
        }) => {
            validate_cpu_fallback(cpu.as_ref())?;
            (cpu, retry_standalone)
        }
        None => (
            resolve_cpu_fallback(environment.selected.fallback_ep.as_ref())?,
            false,
        ),
    };
    let original_resources = if retry_standalone {
        environment.selected.execution_resources.clone()
    } else {
        None
    };
    if discover_host && environment.selected.execution_resources.is_some() {
        environment.selected.execution_resources = crate::executor::bind_execution_resources(
            ep.as_ref(),
            weights,
            environment.selected.execution_resources.as_ref(),
        )?;
    }
    let limits = &environment.selected.load_limits;
    let mut providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::clone(ep),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::clone(&cpu),
        },
    ];
    if discover_host {
        let prepare = || {
            let Some(compiler) = compiled_host_fallback(&cpu, weights, limits)? else {
                return Ok(Some(Arc::clone(&cpu)));
            };
            attach_host_compiler(&compiler, environment.selected.shared_weights.as_deref())?;
            Ok(Some(compiler))
        };
        match crate::hetero::plan_automatic_host_cover(
            graph,
            &mut providers,
            weights,
            limits,
            environment.selected.model_path.as_deref(),
            environment.placement_mode.preparation,
            Some(&prepare),
        ) {
            Ok(AutomaticHostCover::Regions(plan)) => {
                let session = build_host_candidate(
                    plan,
                    graph,
                    weights,
                    &providers,
                    Some(&cpu),
                    log_growing_symbols,
                    environment.placement_mode.preparation,
                    &environment.selected,
                )?;
                if session.is_none() {
                    environment.placement_mode.hetero_enabled = false;
                }
                return Ok(session);
            }
            decline @ (Ok(
                AutomaticHostCover::NoRetainedRegion | AutomaticHostCover::Ordinary(None),
            )
            | Err(
                SessionError::UnsupportedOp { .. }
                | SessionError::HeterogeneousExecutionUnsupported { .. },
            )) if retry_standalone => {
                // No compiler has accepted a cover. Keep the original
                // candidates and their resource scope for standalone discovery.
                if ep.device_type() == DeviceType::Cpu
                    || !legacy_source_is_eligible(&mut environment.placement_mode)?
                {
                    return Ok(None);
                }
                if let Err(error) = decline {
                    tracing::trace!(%error, "checking standalone placement after Host discovery declined");
                }
                environment.selected.execution_resources = original_resources;
            }
            Ok(AutomaticHostCover::NoRetainedRegion) => {
                environment.placement_mode.unclaimed_host_discovery = true;
                return Ok(None);
            }
            Ok(AutomaticHostCover::Ordinary(Some(offer))) => {
                return build_whole_host_with_offer(
                    offer,
                    graph,
                    weights,
                    &providers[0],
                    environment.placement_mode,
                    &environment.selected,
                )
                .map(Some);
            }
            Ok(AutomaticHostCover::Ordinary(None))
            | Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => return Ok(None),
            Err(SessionError::UnsupportedOp { .. }) if !managed_strings => {
                environment.placement_mode.hetero_enabled = false;
                return Ok(None);
            }
            Err(error) => return Err(error),
        }
    }
    let discovery = if sole_closed_host && no_declared_fallback {
        let (source, legalized) = nxrt_executor::placement_source(
            graph,
            &providers,
            limits,
            crate::executor::executor_owns_node,
        )?;
        if crate::hetero::is_unprepared_region_source(&source) {
            // Both a whole implicit CPU assignment and a leaf miss defer to
            // the requested compiler. Compatibility leaves can still form a split.
            source.topological_order()?;
            return Ok(None);
        }
        crate::hetero::classify_legalized_placement(source, legalized, &providers)
    } else {
        crate::hetero::discover_placement(graph, &providers, limits)
    };
    let plan = match discovery {
        Ok(OrderedMixedPlacement::Admitted(PlacementDecision::Heterogeneous(plan))) => *plan,
        Ok(OrderedMixedPlacement::Admitted(PlacementDecision::SingleProvider(_))) => {
            return Ok(None);
        }
        Ok(
            OrderedMixedPlacement::GraphClaimConflict { placement_summary }
            | OrderedMixedPlacement::NonStaticSource { placement_summary },
        ) => {
            if managed_strings {
                return Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary });
            }
            tracing::trace!(%placement_summary, "leaving this split to whole-graph preparation");
            environment.placement_mode.hetero_enabled = false;
            return Ok(None);
        }
        // Source leaf discovery cannot rule out whole-graph preparation.
        Err(SessionError::UnsupportedOp { .. }) if !managed_strings => {
            environment.placement_mode.hetero_enabled = false;
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    match build(
        plan,
        graph,
        weights,
        &providers,
        &cpu,
        environment.selected.execution_resources.clone(),
        log_growing_symbols,
        environment.placement_mode.preparation,
        limits,
        environment.selected.shared_weights.clone(),
    ) {
        Ok(session) => Ok(Some(session)),
        Err(SessionError::HeterogeneousExecutionUnsupported { .. }) if !managed_strings => {
            environment.placement_mode.hetero_enabled = false;
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Mixed coordinator carries explicit logging policy, immutable load limits, and optional shared-weight session guard."
)]
pub(super) fn build(
    plan: HeterogeneousPlan,
    graph: &Arc<Graph>,
    weights: &Arc<WeightStore>,
    providers: &[ProviderPlacement],
    cpu: &Arc<dyn ExecutionProvider>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    log_growing_symbols: bool,
    preparation: crate::PreparationOptions,
    limits: &nxrt_loader::OnnxLoadLimits,
    shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
) -> Result<SessionPlan> {
    SessionPlan::build_with_logging(
        plan,
        graph,
        weights,
        providers,
        cpu,
        execution_resources,
        log_growing_symbols,
        preparation,
        limits,
        shared_weights,
        None,
    )
}
