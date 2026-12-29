//! Session composition over the selected executor.

use std::ops::ControlFlow;
use std::sync::Arc;

use nxrt_ep_api::{DeviceGraphSlot, DeviceType, EpId, ExecutionProvider};
use nxrt_ir::Graph;
#[cfg(test)]
use nxrt_ir::{Node, NodeId};
use nxrt_loader::WeightStore;
use nxrt_shape_inference::{InferenceRegistry, MergePolicy};

#[cfg(test)]
use crate::executor::NodeStateScope;
use crate::executor::{
    BuildEnvironment, ChildBuildRequest, ChildCompiler, Executor, FactoryProbe, RegionAdmission,
    RegionBoundary, SelectedBuildFailure, SelectedBuildOptions, host_strings, prepare_execution,
    validate_cpu_fallback,
};
use crate::hetero::{DeviceBuild, ProviderPlacement, RegionPlanBuilder};
use crate::session_plan::SessionPlan;
use crate::{Result, SessionError};

#[path = "mixed_build.rs"]
mod mixed;
pub(crate) use mixed::{compiled_host_fallback, optional_host_compiler};

/// Ordered candidates may decline. An assigned slot must succeed or fail in place.
#[derive(Clone, Copy)]
enum Selection {
    Automatic,
    Ordered(EpId),
    Assigned(EpId),
}

#[derive(Clone, Copy)]
struct BuildPlacement {
    preparation: crate::PreparationOptions,
    require_cuda: bool,
    log_growing_symbols: bool,
    hetero_enabled: bool,
    unclaimed_host_discovery: bool,
    selection: Selection,
    preserve_single_opset: bool,
}

impl BuildPlacement {
    fn compile(
        self,
        graph: Graph,
        weights: Arc<WeightStore>,
        ep: Arc<dyn ExecutionProvider>,
        environment: BuildEnvironment,
        admission: RegionAdmission,
    ) -> std::result::Result<Executor, SelectedBuildFailure> {
        let options = selected_options(
            self.preparation,
            self.log_growing_symbols,
            self.preserve_single_opset,
            &weights,
            &environment,
        );
        Executor::build_selected_with_failure_phase(
            graph,
            weights,
            ep,
            environment,
            options,
            RegionBoundary::KernelOwned {
                admission,
                ordered_probe: matches!(self.selection, Selection::Ordered(_)),
                child_compiler: &|| child_compiler(self.runtime_policy()),
            },
        )
    }

    fn runtime_policy(self) -> crate::SessionRuntimePolicy {
        crate::SessionRuntimePolicy {
            require_cuda: self.require_cuda,
            log_growing_symbols: self.log_growing_symbols,
        }
    }
}

struct SessionBuildEnvironment {
    placement_mode: BuildPlacement,
    selected: BuildEnvironment,
}

pub(crate) fn child_compiler(policy: crate::SessionRuntimePolicy) -> ChildCompiler {
    ChildCompiler::new(move |request| mixed::compile_child(request, policy).map_err(policy_error))
}

fn policy_error(error: SessionError) -> nxrt_executor::RuntimeError {
    nxrt_executor::RuntimeError::Composition(Box::new(error))
}

fn new_cpu_provider() -> nxrt_executor::RuntimeResult<Arc<dyn ExecutionProvider>> {
    let mut ep = nxrt_ep_cpu::CpuExecutionProvider::new()?;
    ep.initialize(&Default::default())?;
    Ok(Arc::new(ep))
}

pub(crate) fn auto_detect_cpu_ep() -> Result<Arc<dyn ExecutionProvider>> {
    Ok(new_cpu_provider()?)
}

/// A private fork or deferred fallback may not be one of the providers
/// registered at session creation. Bind the actual issuer before discovery.
pub(super) fn attach_host_compiler(
    compiler: &Arc<dyn ExecutionProvider>,
    shared_weights: Option<&nxrt_ep_api::SharedWeightSessionGuard>,
) -> Result<()> {
    if let Some(guard) = shared_weights {
        compiler.attach_shared_weight_group(guard.group())?;
    }
    Ok(())
}

pub(crate) fn build_selected_cover(
    plan: crate::hetero::HeterogeneousPlan,
    graph: &Graph,
    weights: &Arc<WeightStore>,
    providers: &[crate::hetero::ProviderPlacement],
    limits: &nxrt_loader::OnnxLoadLimits,
    resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
) -> Result<SessionPlan> {
    // Discovery retains only the chosen Host compilers in candidate order.
    // A forwarding-only graph has no regions to supply an allocation owner.
    let owner = match providers.first() {
        Some(slot) => Arc::clone(&slot.provider),
        None if resources.is_none() => new_cpu_provider()?,
        None => return Err(SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: "a scoped Host cover needs a selected allocation provider; select a nonempty cover or build the forwarding-only graph without execution resources".into(),
        }),
    };
    RegionPlanBuilder {
        weights,
        providers,
        memory_owner: &owner,
        execution_resources: resources,
        log_growing_symbols: false,
        preparation: crate::PreparationOptions::Fixed,
        limits,
        shared_weights,
    }
    .build(plan, graph)
}

pub(super) fn try_compile_host_root(
    graph: &Graph,
    weights: &Arc<WeightStore>,
    provider: &Arc<dyn ExecutionProvider>,
    preparation: crate::PreparationOptions,
    selected: &BuildEnvironment,
) -> Result<Option<SessionPlan>> {
    let device = provider.device_id();
    if !device.is_host_accessible()
        || provider.requires_exclusive_graph_claim()
        || (!provider.supports_overridable_initializer_inputs()
            && graph.overridable_initializer_inputs().next().is_some())
        || nxrt_loader::ep_context_nodes(graph).next().is_some()
    {
        return Ok(None);
    }
    let resources = crate::executor::bind_execution_resources(
        provider.as_ref(),
        weights,
        selected.execution_resources.as_ref(),
    )?;
    let compiler = nxrt_executor::NativeGraphCompiler::new(weights.clone(), selected.load_limits)
        .with_prepared_root_resources(
            resources.clone(),
            provider.as_ref(),
            selected.shared_weights.as_ref(),
        );
    let mut context = preparation.pass_context(weights);
    if let Some(path) = selected.model_path.as_deref() {
        context = context.with_model_path(path);
    }
    let offer = Arc::clone(provider)
        .select_host_root(graph, &compiler, &context)
        .map_err(|error| match error {
            nxrt_ep_api::EpError::Ir(nxrt_ir::IrError::CycleDetected) => {
                SessionError::Graph(nxrt_ir::GraphError::CycleDetected)
            }
            error => SessionError::Ep(error),
        })?;
    let Some(offer) = offer else {
        return Ok(None);
    };
    if offer.region.leaf.device_id() != device {
        return Err(SessionError::Internal(format!(
            "provider '{}' on {device:?} offered a Host root on {:?}. Select the original provider's execution context",
            provider.name(),
            offer.region.leaf.device_id(),
        )));
    }
    let executor = compiler.compile_host_root(graph, offer, &context)?;
    if executor.device_id() != device {
        return Err(SessionError::Internal(format!(
            "provider '{}' on {device:?} built its Host root on {:?}. Preserve the selected device during graph preparation",
            provider.name(),
            executor.device_id()
        )));
    }
    let same_resources = match (resources.as_ref(), executor.execution_resources()) {
        (None, None) => true,
        (Some(expected), Some(actual)) => Arc::ptr_eq(expected, actual),
        _ => false,
    };
    if !same_resources {
        return Err(SessionError::Internal(format!(
            "provider '{}' changed the resource envelope of its Host root; compile using exactly the session-provided resources",
            provider.name(),
        )));
    }
    let mut plan = SessionPlan::direct(executor);
    plan.bind_host_owner(provider.clone())?;
    Ok(Some(plan))
}

/// Shared standalone CPU execution context for callers that also need a
/// concrete CPU fallback or a provider for borrowed Host memory.
pub fn cpu_allocator() -> Arc<dyn ExecutionProvider> {
    static CPU: std::sync::OnceLock<Arc<dyn ExecutionProvider>> = std::sync::OnceLock::new();
    CPU.get_or_init(|| {
        let mut ep = nxrt_ep_cpu::CpuExecutionProvider::with_resources_and_backend(
            Default::default(),
            nxrt_ep_cpu::CpuBackend::detect(),
        );
        if let Err(error) = ep.initialize(&Default::default()) {
            eprintln!(
                "could not initialize the shared CPU execution context: {error}; check the configured CPU thread budget or supply an explicitly initialized provider"
            );
        }
        Arc::new(ep)
    })
    .clone()
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static IMPLICIT_CPU_FALLBACK_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn resolve_cpu_fallback(
    configured: Option<&Arc<dyn ExecutionProvider>>,
) -> Result<Arc<dyn ExecutionProvider>> {
    match configured {
        Some(provider) => {
            validate_cpu_fallback(provider.as_ref())?;
            Ok(Arc::clone(provider))
        }
        None => {
            #[cfg(test)]
            IMPLICIT_CPU_FALLBACK_BUILDS.set(IMPLICIT_CPU_FALLBACK_BUILDS.get() + 1);
            auto_detect_cpu_ep()
        }
    }
}

pub(super) fn explicit_mixed_cpu_owner(
    providers: &[ProviderPlacement],
) -> Option<&ProviderPlacement> {
    providers
        .iter()
        .find(|slot| slot.provider.device_type() == DeviceType::Cpu)
}

fn ordered_closed_region_candidates<'a>(
    graph: &Graph,
    slots: &'a [ProviderPlacement],
    allow_live_functions: bool,
) -> Option<(&'a [ProviderPlacement], &'a ProviderPlacement, bool)> {
    let (completion, requested) = slots.split_last()?;
    // A non-Host binding could trigger a separate Host retry.
    if requested.is_empty()
        || graph.nodes().is_empty()
        || slots
            .iter()
            .any(|slot| !slot.provider.device_id().is_host_accessible())
        || !requested
            .iter()
            .all(|slot| slot.provider.requires_closed_source_regions())
    {
        return None;
    }
    let plain_source = crate::hetero::is_plain_region_source(graph);
    // Private artifacts still use compatibility. Only an audited retry
    // without a terminal fallback can split a live function source.
    (plain_source
        || crate::hetero::can_skip_closed_provider_leaf_discovery(graph)
        || (allow_live_functions
            && crate::hetero::is_unprepared_region_source(graph)
            && crate::hetero::is_flat_host_region_source(graph)))
    .then_some((requested, completion, plain_source))
}

#[cfg(test)]
fn heterogeneous_api_error_for_test() -> SessionError {
    SessionError::Internal(
        "this fixture requires a selected executor; use the session plan fixture for mixed placement".into(),
    )
}

/// Read the override, using the default of the execution scope when unset.
pub(super) fn hetero_placement_env_enabled(default_enabled: bool) -> bool {
    match std::env::var("NXRT_HETERO") {
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on"
        ),
        Err(std::env::VarError::NotPresent) => default_enabled,
        Err(std::env::VarError::NotUnicode(_)) => false,
    }
}

// Automatic candidate recovery may preserve numeric work on the primary
// while routing managed strings to the Host even without numeric splitting.
// A Host binding (including a plugin facade) already represents strings.
fn needs_host_string_split(graph: &Graph, ep: &dyn ExecutionProvider) -> bool {
    !ep.device_id().is_host_accessible()
        && ep.allows_implicit_cpu_retry()
        && (graph
            .nodes()
            .iter()
            .any(|(_, node)| host_strings::uses_managed_strings(graph, node))
            || host_strings::producerless_string_outputs(graph)
                .next()
                .is_some())
}

/// Count default-domain `Scan` nodes in a graph — the population
/// [`build_decode_inline_sibling`] compares before/after inlining to
/// decide whether a decode-inline plan is warranted.
fn default_domain_scan_count(graph: &Graph) -> usize {
    graph
        .nodes()
        .iter()
        .filter(|(_, node)| node.is_default_domain() && node.op_type == "Scan")
        .count()
}

/// Compile a graph + weights into a runnable executor on the CPU EP.
#[cfg(test)]
pub(crate) fn build(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Executor> {
    build_with_mode(
        graph,
        weights,
        ep,
        false,
        hetero_placement_env_enabled(true),
        fallback_ep,
        execution_resources.clone(),
        limits,
    )
    .and_then(|plan| plan.into_selected(heterogeneous_api_error_for_test))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits, export constraints, and optional model path independently of execution resources."
)]
pub(crate) fn build_ordered(
    graph: Graph,
    weights: Arc<WeightStore>,
    providers: crate::ExecutionProviderOrder,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    runtime_policy: crate::SessionRuntimePolicy,
    preparation: crate::PreparationOptions,
    preserve_single_opset: bool,
    limits: &nxrt_loader::OnnxLoadLimits,
    model_path: Option<std::path::PathBuf>,
    shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    explicit_plan: Option<&crate::hetero::HeterogeneousPlan>,
    try_host_root: bool,
) -> Result<SessionPlan> {
    build_ordered_with_policy(
        graph,
        weights,
        providers,
        runtime_policy,
        hetero_placement_env_enabled(true),
        preparation,
        preserve_single_opset,
        fallback_ep,
        execution_resources.clone(),
        limits,
        model_path,
        shared_weights,
        explicit_plan,
        try_host_root,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits independently of execution resources."
)]
#[cfg(test)]
pub(crate) fn build_ordered_with_mode(
    graph: Graph,
    weights: Arc<WeightStore>,
    providers: crate::ExecutionProviderOrder,
    require_cuda: bool,
    hetero_enabled: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<SessionPlan> {
    build_ordered_with_policy(
        graph,
        weights,
        providers,
        crate::SessionRuntimePolicy::default().with_require_cuda(require_cuda),
        hetero_enabled,
        crate::PreparationOptions::default(),
        false,
        fallback_ep,
        execution_resources,
        limits,
        None,
        None,
        None,
        false,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits independently of execution resources."
)]
fn build_ordered_with_policy(
    mut graph: Graph,
    weights: Arc<WeightStore>,
    providers: crate::ExecutionProviderOrder,
    runtime_policy: crate::SessionRuntimePolicy,
    hetero_enabled: bool,
    preparation: crate::PreparationOptions,
    preserve_single_opset: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
    model_path: Option<std::path::PathBuf>,
    shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    explicit_plan: Option<&crate::hetero::HeterogeneousPlan>,
    try_host_root: bool,
) -> Result<SessionPlan> {
    use crate::hetero::PlacementDecision;

    let preparation = if preserve_single_opset {
        crate::PreparationOptions::Export
    } else {
        preparation
    };
    let require_cuda = runtime_policy.require_cuda;
    let log_growing_symbols = runtime_policy.log_growing_symbols;
    let crate::ExecutionProviderOrder {
        primary,
        additional,
    } = providers;

    let placement_mode = BuildPlacement {
        preparation,
        require_cuda,
        log_growing_symbols,
        hetero_enabled,
        unclaimed_host_discovery: false,
        selection: Selection::Automatic,
        preserve_single_opset,
    };
    let whole = |selection| BuildPlacement {
        selection,
        hetero_enabled: false,
        ..placement_mode
    };
    let selected = BuildEnvironment {
        load_limits: *limits,
        fallback_ep,
        node_state_scope: None,
        execution_resources,
        model_path,
        shared_weights,
    };
    let probe_host_root = |graph: &Graph,
                           weights: &Arc<WeightStore>,
                           provider: &Arc<dyn ExecutionProvider>,
                           selected: &BuildEnvironment| {
        if !try_host_root || require_cuda || preserve_single_opset {
            return Ok(None);
        }
        try_compile_host_root(graph, weights, provider, preparation, selected)
    };
    // A flat, complete root needs no separate fallback if the caller
    // configured the exact same Host, directly or inside the composite.
    // Children may still require independent fallback dispatch.
    let probe_requested_host_root = |graph: &Graph, provider: &Arc<dyn ExecutionProvider>| {
        if let Some(configured) = &selected.fallback_ep {
            if !graph.subgraphs().is_empty()
                || !Arc::ptr_eq(
                    provider.host_root_fallback().unwrap_or(provider),
                    configured,
                )
            {
                return Ok(None);
            }
            validate_cpu_fallback(configured.as_ref())?;
        }
        probe_host_root(graph, &weights, provider, &selected)
    };
    // Honor an explicit PlacementPlanner assignment directly so hard
    // caller controls (require_exclusive, exclude_ep, pin_region, budget
    // spills) govern actual execution rather than being ignored.
    if let Some(plan) = explicit_plan {
        let slots: Vec<ProviderPlacement> = std::iter::once(Arc::clone(&primary))
            .chain(additional.iter().cloned())
            .enumerate()
            .map(|(idx, provider)| ProviderPlacement {
                ep: EpId(idx as u32),
                provider,
            })
            .collect();
        if plan.has_compiled_device_regions() {
            if require_cuda || preserve_single_opset {
                return Err(SessionError::Internal(
                    "pinned Device/Host cover has incompatible session policies; replan with the requested export and CUDA controls".into(),
                ));
            }
            return SessionPlan::compile_pinned_device_host_cover(
                plan.clone(),
                &weights,
                &slots,
                &DeviceBuild {
                    shared_weights: selected.shared_weights.clone(),
                    limits,
                    model_path: selected.model_path.as_deref(),
                    preparation,
                    log_growing_symbols,
                    resources: selected.execution_resources,
                },
            );
        }
        // A whole owner needs only the assignment. Its Device compiler
        // establishes the cuts, so avoid copying the provisional regions.
        let mut owners = plan.node_placement.values().copied();
        let assigned = owners.next();
        if owners.all(|ep| Some(ep) == assigned) {
            let target_ep = assigned.unwrap_or(EpId(0));
            let chosen = slots
                .iter()
                .find(|s| s.ep == target_ep)
                .map(|s| Arc::clone(&s.provider))
                .ok_or_else(|| {
                    SessionError::Internal(format!(
                        "PlacementPlan selected unknown EpId({}); ensure candidate order matches ExecutionProviderOrder",
                        target_ep.0
                    ))
                })?;
            if assigned.is_some() && plan.is_compiled_host_cover() {
                return mixed::build_host_candidate(
                    plan.clone(),
                    &graph,
                    &weights,
                    &slots,
                    None,
                    log_growing_symbols,
                    preparation,
                    &selected,
                )?
                .ok_or_else(|| SessionError::Internal(
                    "an accepted compiled Host assignment unexpectedly declined; rebuild its source offers before compiling".into(),
                ));
            }
            let mut effective_graph = plan.legalized_graph.as_deref().cloned().unwrap_or(graph);
            mixed::prepare_for_placement(&mut effective_graph, selected.fallback_ep.as_ref())?;
            if assigned.is_some()
                && let Some(exec) = probe_requested_host_root(&effective_graph, &chosen)?
            {
                return Ok(exec);
            }
            return mixed::build_whole_candidate(
                Arc::new(effective_graph),
                weights,
                chosen,
                SessionBuildEnvironment {
                    placement_mode: whole(Selection::Assigned(target_ep)),
                    selected,
                },
                None,
            );
        }
        if !plan.is_compiled_host_cover() {
            let effective_graph = plan.legalized_graph.as_deref().unwrap_or(&graph);
            crate::hetero::validate_execution_subset(effective_graph)?;
        }
        let cpu = match explicit_mixed_cpu_owner(&slots) {
            Some(slot) => Arc::clone(&slot.provider),
            None => resolve_cpu_fallback(selected.fallback_ep.as_ref())?,
        };
        return RegionPlanBuilder {
            weights: &weights,
            providers: &slots,
            memory_owner: &cpu,
            execution_resources: selected.execution_resources,
            log_growing_symbols,
            preparation,
            limits,
            shared_weights: selected.shared_weights,
        }
        .build(plan.clone(), &Arc::new(graph));
    }
    if !additional.is_empty() && require_cuda && primary.device_type() != DeviceType::Cuda {
        return Err(SessionError::ExecutionProviderUnavailable(format!(
            "SessionRuntimePolicy::require_cuda requires a CUDA primary in the ordered provider list; '{}' is bound to {:?}. Configure CUDA first or disable require_cuda",
            primary.name(),
            primary.device_id(),
        )));
    }
    if primary.requires_exclusive_graph_claim() && !additional.is_empty() {
        return Err(SessionError::ExecutionProviderUnavailable(format!(
            "provider '{}' requires exclusive graph ownership; select it as the only execution provider",
            primary.name()
        )));
    }
    if additional.is_empty() || require_cuda {
        if let Some(exec) = probe_requested_host_root(&graph, &primary)? {
            return Ok(exec);
        }
        return mixed::build_with_placement(
            graph,
            weights,
            primary,
            SessionBuildEnvironment {
                placement_mode,
                selected,
            },
        );
    }
    // Compiled EPContext artifacts are restored specifically on the primary
    // and cannot enter the ordered or heterogeneous placement paths.
    if nxrt_loader::ep_context_nodes(&graph).next().is_some() {
        return mixed::build_with_placement(
            graph,
            weights,
            primary,
            SessionBuildEnvironment {
                placement_mode: whole(Selection::Automatic),
                selected,
            },
        );
    }
    if let Some(fallback) = &selected.fallback_ep {
        validate_cpu_fallback(fallback.as_ref())?;
    }
    prepare_execution(&mut graph)?;
    // Ordered Device probes, any subsequent mixed search and the selected
    // regions share this source. Only a private mutable build needs a copy.
    let graph = Arc::new(graph);
    let mut primary_decline = None;
    let terminal_slot = EpId((1 + additional.len()) as u32);
    let mut whole_declines: Vec<_> = std::iter::repeat_with(mixed::WholeProbe::default)
        .take(1 + additional.len())
        .collect();
    for (index, ep) in std::iter::once(&primary).chain(&additional).enumerate() {
        if let Some(exec) = probe_requested_host_root(&graph, ep)? {
            return Ok(exec);
        }
        match mixed::build_whole_candidate(
            Arc::clone(&graph),
            Arc::clone(&weights),
            Arc::clone(ep),
            SessionBuildEnvironment {
                placement_mode: whole(Selection::Ordered(EpId(index as u32))),
                selected: BuildEnvironment {
                    load_limits: *limits,
                    fallback_ep: selected.fallback_ep.clone(),
                    node_state_scope: None,
                    execution_resources: selected.execution_resources.clone(),
                    model_path: selected.model_path.clone(),
                    shared_weights: selected.shared_weights.clone(),
                },
            },
            Some(&mut whole_declines[index]),
        ) {
            Ok(exec) => return Ok(exec),
            Err(error @ SessionError::OrderedProviderDeclined { .. }) => {
                if index == 0 {
                    primary_decline = Some(error);
                }
            }
            Err(error) => return Err(error),
        }
    }
    let primary_decline = primary_decline.ok_or_else(|| {
        SessionError::Internal("ordered placement did not record the primary decline".into())
    })?;

    // Whole-graph coverage and partition eligibility are independent.
    // Keep managed strings on the existing primary/host placement path.
    let split_eligible = match crate::hetero::validate_top_level_tensor_graph(&graph) {
        Ok(()) => true,
        Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => false,
        Err(error) => return Err(error),
    };
    if split_eligible && needs_host_string_split(&graph, primary.as_ref()) {
        return mixed::build_with_placement(
            Arc::unwrap_or_clone(graph),
            weights,
            primary,
            SessionBuildEnvironment {
                placement_mode,
                selected,
            },
        );
    }
    // The terminal fallback owns the full graph without reopening mixed placement.
    let build_terminal_fallback =
        |graph: Arc<Graph>, weights, mut selected: BuildEnvironment, primary_decline| {
            let cpu = selected.fallback_ep.take().ok_or(primary_decline)?;
            if let Some(exec) = probe_host_root(&graph, &weights, &cpu, &selected)? {
                return Ok(exec);
            }
            mixed::build_terminal_candidate(
                graph,
                weights,
                ProviderPlacement {
                    ep: terminal_slot,
                    provider: cpu,
                },
                SessionBuildEnvironment {
                    placement_mode: whole(Selection::Automatic),
                    selected,
                },
            )
        };
    // Only a coverage decline grants implicit whole fallback. A provider
    // type alone cannot authorize retrying a failed preparation.
    let primary_coverage = whole_declines[0].coverage.take();
    let no_terminal_whole_fallback = primary_coverage.is_none() && selected.fallback_ep.is_none();
    // Private bodies prohibit cuts, not an exact whole Host offer. Keep
    // the existing whole-probe priority and do not replace a fallback.
    if (split_eligible && !hetero_enabled)
        || (no_terminal_whole_fallback && !graph.subgraphs().is_empty())
    {
        let providers = std::iter::once(&primary)
            .chain(&additional)
            .zip(0_u32..)
            .map(|(provider, id)| ProviderPlacement {
                ep: EpId(id),
                provider: Arc::clone(provider),
            });
        if let Some(exec) = mixed::try_build_ordered_homogeneous_host_cover(
            &graph,
            &weights,
            providers,
            placement_mode,
            &selected,
        )? {
            return Ok(exec);
        }
    }
    let mut use_configured_whole_fallback = false;
    if split_eligible && hetero_enabled {
        let cpu = resolve_cpu_fallback(selected.fallback_ep.as_ref())?;
        let slots = std::iter::once(Arc::clone(&primary))
            .chain(additional)
            .chain(std::iter::once(Arc::clone(&cpu)))
            .zip(0_u32..)
            .map(|(provider, id)| ProviderPlacement {
                ep: EpId(id),
                provider,
            })
            .collect::<Vec<_>>();
        let compiled_host_eligible = !preserve_single_opset;
        let portable_host_audit = std::cell::OnceCell::new();
        let try_host_cover = |slots, full_order| {
            mixed::try_build_ordered_host_cover(
                &graph,
                &weights,
                slots,
                &cpu,
                preparation,
                log_growing_symbols,
                &selected,
                full_order,
                &portable_host_audit,
            )
        };
        let retained = if compiled_host_eligible {
            match try_host_cover(&slots, true)? {
                ControlFlow::Break(exec) => return Ok(exec),
                ControlFlow::Continue(plan) => plan,
            }
        } else {
            None
        };
        let mut prepared_source = None;
        let try_device_cover = |audit_function_cuts| {
            #[cfg(test)]
            crate::hetero::note_ordered_device_cover_attempt();
            mixed::try_build_ordered_device_host_cover(
                &graph,
                &weights,
                &slots,
                placement_mode,
                &selected,
                audit_function_cuts,
                &whole_declines,
            )
        };
        let mut custom_device_declined = false;
        if primary_coverage.is_none()
            && selected.fallback_ep.is_some()
            && portable_host_audit.get() == Some(&true)
            && let [requested @ .., _] = slots.as_slice()
            && requested
                .iter()
                .all(|slot| crate::placement::compile_only_host_compiler(slot.provider.as_ref()))
            && matches!(crate::hetero::standalone_shape_refusal(&graph), Ok(None))
        {
            let (source, changed) = nxrt_executor::placement_source(
                &graph,
                &slots,
                limits,
                crate::executor::executor_owns_node,
            )?;
            if crate::hetero::is_unprepared_region_source(&source) {
                // The requested compilers cannot contribute standalone work,
                // so both coverage and a miss lead to whole fallback preparation.
                source.topological_order()?;
                drop(source);
                tracing::trace!(
                    "ordered Host cover declined; preparing the configured whole fallback without standalone discovery"
                );
                return build_terminal_fallback(graph, weights, selected, primary_decline);
            }
            prepared_source = Some((source, changed));
        }
        if primary_coverage.is_none()
            && let Some((requested, completion, plain_source)) =
                ordered_closed_region_candidates(&graph, &slots, no_terminal_whole_fallback)
        {
            let has_resident_device = std::cell::LazyCell::new(|| {
                requested.iter().any(|slot| {
                    crate::plugin_provider::resident_device_plugin(slot.provider.as_ref()).is_some()
                })
            });
            let known_rank_tensors = || {
                graph
                    .values()
                    .values()
                    .all(|value| value.tensor_shape().is_some())
            };
            if no_terminal_whole_fallback && plain_source {
                if !graph.model_functions.is_empty() {
                    // This shortcut no longer enters legalization for dormant catalogs.
                    nxrt_loader::function_inline::IrFunctionExpansionBudget::new(limits)
                        .graph(&graph, 0)?;
                }
                // The implicit CPU cannot run the graph alone.
                return try_device_cover(false)?.ok_or(primary_decline);
            }
            if no_terminal_whole_fallback
                && compiled_host_eligible
                && (*has_resident_device
                    || crate::hetero::can_skip_closed_provider_leaf_discovery(&graph)
                    || portable_host_audit.get() == Some(&true))
            {
                match crate::hetero::standalone_shape_refusal(&graph) {
                    Ok(shape_refusal) if shape_refusal.is_none() || known_rank_tensors() => {
                        // Only static standalone geometry needs
                        // legalization. Device admission still checks the
                        // source budget before discovery for all geometry.
                        if shape_refusal.is_none() && portable_host_audit.get() != Some(&true) {
                            nxrt_loader::function_inline::IrFunctionExpansionBudget::new(limits)
                                .graph(&graph, 0)?;
                        }
                        let live = nxrt_executor::contains_model_function_calls(&graph);
                        if *has_resident_device && let Some(exec) = try_device_cover(live)? {
                            return Ok(exec);
                        }
                        // Symbolic interiors cannot form an extracted split. The
                        // implicit CPU cannot replace the requested providers.
                        if shape_refusal.is_some() || (!*has_resident_device && !live) {
                            return Err(primary_decline);
                        }
                        // A budget audit alone does not check inferred shapes.
                        // Legalization may also expose compatibility artifacts
                        // which genuinely need the standalone placement path.
                        let (source, changed) = if live {
                            nxrt_executor::placement_source(
                                &graph,
                                &slots,
                                limits,
                                crate::executor::executor_owns_node,
                            )?
                        } else {
                            (std::borrow::Cow::Borrowed(graph.as_ref()), false)
                        };
                        if crate::hetero::is_unprepared_region_source(&source) {
                            if *has_resident_device {
                                source.topological_order()?;
                                crate::hetero::check_whole_completion(
                                    &source, requested, completion,
                                )?;
                                return Err(primary_decline);
                            }
                            if !nxrt_executor::contains_model_function_calls(&source) {
                                return Err(primary_decline);
                            }
                        }
                        prepared_source = Some((source, changed));
                        custom_device_declined = *has_resident_device;
                    }
                    // A non-tensor or unknown-rank value isn't a symbolic
                    // tensor interior. Keep its existing diagnostic path.
                    Ok(_) | Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => {}
                    Err(error) => return Err(error),
                }
            }
            if compiled_host_eligible && !no_terminal_whole_fallback {
                let fallback_is_compile_only = selected
                    .fallback_ep
                    .as_deref()
                    .is_some_and(nxrt_ep_api::ExecutionProvider::requires_closed_source_regions);
                if fallback_is_compile_only {
                    // This cohort has no standalone assignment. Preserve the
                    // eligibility of the optional Device retry, not the probe.
                    match crate::hetero::standalone_shape_refusal(&graph) {
                        Ok(None) => {
                            nxrt_loader::function_inline::IrFunctionExpansionBudget::new(limits)
                                .graph(&graph, 0)?;
                            if let Some(exec) = try_device_cover(false)? {
                                return Ok(exec);
                            }
                        }
                        Ok(Some(_))
                            if *has_resident_device
                                && known_rank_tensors()
                                && crate::placement::compile_only_host_compiler(cpu.as_ref()) =>
                        {
                            // A working whole fallback still wins for symbolic
                            // sources. Only its preparation can authorize retry.
                            if let Some(exec) = probe_host_root(&graph, &weights, &cpu, &selected)?
                            {
                                return Ok(exec);
                            }
                            let decline = match mixed::probe_ordinary_host_candidate(
                                &graph,
                                &weights,
                                &cpu,
                                whole(Selection::Automatic),
                                &selected,
                                mixed::HostPreparation::Sole,
                            )? {
                                ControlFlow::Break(plan) => return Ok(plan),
                                ControlFlow::Continue(decline) => decline,
                            };
                            if let Some(exec) = try_device_cover(false)? {
                                return Ok(exec);
                            }
                            let mut selected = selected;
                            selected.fallback_ep = None;
                            return mixed::recover_sole_host_cover(
                                &graph,
                                &weights,
                                ProviderPlacement {
                                    ep: terminal_slot,
                                    provider: cpu,
                                },
                                whole(Selection::Automatic),
                                &selected,
                                decline,
                            );
                        }
                        Ok(Some(placement_summary)) => {
                            tracing::trace!(%placement_summary, "keeping the configured whole fallback without an eligible ordered Device retry");
                        }
                        Err(error @ SessionError::HeterogeneousExecutionUnsupported { .. }) => {
                            tracing::trace!(%error, "keeping the configured whole fallback without an eligible ordered Device retry");
                        }
                        Err(error) => return Err(error),
                    }
                    return build_terminal_fallback(graph, weights, selected, primary_decline);
                }
                if requested.iter().all(|slot| {
                    let provider = slot.provider.as_ref();
                    provider.host_region_compiler().is_some()
                        && crate::plugin_provider::resident_device_plugin(provider).is_none()
                }) {
                    // No requested standalone region can join the fallback.
                    return build_terminal_fallback(graph, weights, selected, primary_decline);
                }
            }
        }
        let discovery = (|| {
            if let Some(plan) = retained {
                if let Some(reason) = crate::hetero::standalone_claim_conflict(
                    plan.legalized_graph.as_deref().unwrap_or(&graph),
                    &plan.partitions,
                    &slots,
                )? {
                    return Ok(ControlFlow::Break(reason));
                }
                return Ok(ControlFlow::Continue(PlacementDecision::Heterogeneous(
                    plan,
                )));
            }
            #[cfg(test)]
            crate::hetero::note_ordered_region_search();
            let source = match prepared_source {
                Some(source) => source,
                None => {
                    if let Some(reason) = crate::hetero::standalone_shape_refusal(&graph)? {
                        return Ok(ControlFlow::Break(reason));
                    }
                    nxrt_executor::placement_source(
                        &graph,
                        &slots,
                        limits,
                        crate::executor::executor_owns_node,
                    )?
                }
            };
            crate::hetero::place_regions(source, &slots)
        })();
        let mut unclaimed = None;
        let retry_device = match discovery {
            Ok(ControlFlow::Continue(PlacementDecision::SingleProvider(ep))) => {
                let only_implicit_cpu = no_terminal_whole_fallback
                    && slots.last().is_some_and(|completion| completion.ep == ep);
                if only_implicit_cpu
                    && compiled_host_eligible
                    && selected.execution_resources.is_none()
                    && slots
                        .iter()
                        .any(|slot| !slot.provider.device_id().is_host_accessible())
                    && !nxrt_executor::contains_model_function_calls(&graph)
                {
                    // Completion alone cannot win. Live function offers must
                    // still see the original, unfiltered provider cohort.
                    let hosts: Vec<_> = slots
                        .iter()
                        .filter(|slot| slot.provider.device_id().is_host_accessible())
                        .cloned()
                        .collect();
                    if let ControlFlow::Break(exec) = try_host_cover(&hosts, false)? {
                        return Ok(exec);
                    }
                }
                only_implicit_cpu
            }
            Ok(ControlFlow::Continue(PlacementDecision::Heterogeneous(plan)))
                if plan.transfers.iter().all(|edge| {
                    (edge.from.is_host_accessible() && edge.to.is_host_accessible())
                        || edge.from.device_type == DeviceType::Cpu
                        || edge.to.device_type == DeviceType::Cpu
                }) =>
            {
                match (RegionPlanBuilder {
                    weights: &weights,
                    providers: &slots,
                    memory_owner: &cpu,
                    execution_resources: selected.execution_resources.clone(),
                    log_growing_symbols,
                    preparation,
                    limits,
                    shared_weights: selected.shared_weights.clone(),
                })
                .build(*plan, &graph)
                {
                    Ok(session) => return Ok(session),
                    Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => false,
                    Err(error) => return Err(error),
                }
            }
            // Closed regions can prove their own cuts for symbolic interiors,
            // indivisible graph claims and unsupported peer transfers.
            Ok(
                ControlFlow::Break(_) | ControlFlow::Continue(PlacementDecision::Heterogeneous(_)),
            ) => no_terminal_whole_fallback,
            Err(error @ SessionError::UnsupportedOp { .. }) => {
                unclaimed = Some(error);
                true
            }
            Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => false,
            Err(error) => return Err(error),
        };
        if retry_device
            && !custom_device_declined
            && let Some(exec) = try_device_cover(false)?
        {
            return Ok(exec);
        }
        if let Some(error) = unclaimed {
            if selected.fallback_ep.is_none() {
                return Err(error);
            }
            tracing::trace!(%error, "letting the configured whole fallback prepare an unclaimed source");
            use_configured_whole_fallback = true;
        }
    }

    if let Some(report) = primary_coverage.filter(|_| !use_configured_whole_fallback) {
        // The primary transaction has already drained. Preserve its report
        // and compile only the fallback against the original ordered source.
        build_replacement(
            Arc::unwrap_or_clone(graph),
            weights,
            primary,
            whole(Selection::Automatic),
            selected,
            report,
        )
        .map(SessionPlan::direct)
        .map_err(|failure| failure.into_error().into())
    } else {
        build_terminal_fallback(graph, weights, selected, primary_decline)
    }
}

#[cfg(test)]
pub(crate) fn build_with_heterogeneous_enabled(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<SessionPlan> {
    build_with_mode(
        graph,
        weights,
        ep,
        false,
        true,
        None,
        execution_resources.clone(),
        limits,
    )
}

#[cfg(test)]
pub(crate) fn build_logical_child_with_heterogeneous_enabled(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<(SessionPlan, Result<()>)> {
    let mut parent = Graph::new();
    parent.set_opset_imports(graph.opset_imports().clone());
    let owner = parent.insert_node(Node::new(NodeId(0), "If", vec![], vec![]));
    let key = (owner, "then_branch".into());
    parent.set_subgraph(owner, "then_branch", graph.clone());
    let parent_scope = NodeStateScope::root(&parent, Arc::clone(&ep));
    let child_scope = parent_scope.child(&key)?;
    let exec = mixed::build_child(
        ChildBuildRequest {
            graph,
            weights,
            ep,
            fallback_ep: None,
            node_state_scope: child_scope,
            shared_weights: None,
            execution_resources: None,
            load_limits: *limits,
        },
        crate::SessionRuntimePolicy::default(),
        true,
    )?;
    let inventory = parent_scope.require_stateless_inventory();
    Ok((exec, inventory.map_err(Into::into)))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits independently of execution resources."
)]
#[cfg(test)]
pub(crate) fn build_with_mode(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    require_cuda: bool,
    hetero_enabled: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<SessionPlan> {
    mixed::build_with_placement(
        graph,
        weights,
        ep,
        SessionBuildEnvironment {
            placement_mode: BuildPlacement {
                preparation: crate::PreparationOptions::Fixed,
                require_cuda,
                log_growing_symbols: false,
                hetero_enabled,
                unclaimed_host_discovery: false,
                selection: Selection::Automatic,
                preserve_single_opset: false,
            },
            selected: BuildEnvironment {
                load_limits: *limits,
                fallback_ep,
                node_state_scope: None,
                execution_resources,
                model_path: None,
                shared_weights: None,
            },
        },
    )
}

fn build_selected_for_session(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    placement: BuildPlacement,
    environment: BuildEnvironment,
) -> Result<Executor> {
    build_selected_for_session_with_failure_phase(graph, weights, ep, placement, environment)
        .map_err(|failure| failure.into_error().into())
}

fn build_selected_for_session_with_failure_phase(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    placement: BuildPlacement,
    environment: BuildEnvironment,
) -> std::result::Result<Executor, SelectedBuildFailure> {
    let admission = match placement.selection {
        Selection::Assigned(_) => RegionAdmission::Direct,
        Selection::Automatic | Selection::Ordered(_) => RegionAdmission::candidate(
            ep.as_ref(),
            if placement.require_cuda {
                FactoryProbe::Required
            } else {
                FactoryProbe::Candidate
            },
        ),
    };
    // An ordered search owns its source. An exclusive claim, even one
    // requesting speculative factories, cannot implicitly switch to CPU.
    let retry = (matches!(placement.selection, Selection::Automatic)
        && matches!(
            admission,
            RegionAdmission::ProbeFactories(FactoryProbe::Candidate)
        )
        && !ep.requires_exclusive_graph_claim()
        && (environment.fallback_ep.is_some() || ep.allows_implicit_cpu_retry()))
    .then(|| {
        (
            graph.clone(),
            weights.clone(),
            ep.clone(),
            environment.clone(),
        )
    });
    let result = placement.compile(graph, weights, ep, environment, admission);
    // Never retry a failed rollback or an error from an accepted build.
    let Err(SelectedBuildFailure::ProviderPreparation(
        nxrt_executor::RuntimeError::CoverageDeclined(report),
    )) = result
    else {
        return result;
    };
    if placement.require_cuda {
        return Err(SelectedBuildFailure::ProviderPreparation(policy_error(
            SessionError::HeterogeneousPlacementRequired {
                unsupported_nodes: report.to_string(),
            },
        )));
    }
    let Some((source, weights, original, environment)) = retry else {
        return Err(SelectedBuildFailure::ProviderPreparation(
            nxrt_executor::RuntimeError::CoverageDeclined(report),
        ));
    };
    build_replacement(source, weights, original, placement, environment, report)
}

fn build_replacement(
    graph: Graph,
    weights: Arc<WeightStore>,
    requested: Arc<dyn ExecutionProvider>,
    placement: BuildPlacement,
    environment: BuildEnvironment,
    report: Box<nxrt_executor::selected::CoverageDecline>,
) -> std::result::Result<Executor, SelectedBuildFailure> {
    let cpu = mixed::authorize_whole_fallback(&graph, requested, &environment, placement)
        .map_err(|error| SelectedBuildFailure::Build(policy_error(error)))?;
    // Once selected, the replacement is final. Its own preparation or
    // compilation failure cannot reopen discovery.
    let exec = placement
        .compile(
            graph,
            weights,
            cpu,
            environment,
            RegionAdmission::Replacement(report),
        )
        .map_err(|failure| SelectedBuildFailure::Build(failure.into_error()))?;
    if let Some(report) = exec.execution_provider_fallback_report() {
        eprintln!(
            "[nxrt-warning] {report}. Pin the requested provider to reject whole-graph fallback"
        );
    }
    Ok(exec)
}

/// A finalized placement owns its provider. Do not enter placement again or
/// substitute another provider behind the parent plan's transfer bindings.
pub(super) fn build_region(
    mut graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    preparation: crate::PreparationOptions,
    log_growing_symbols: bool,
    environment: BuildEnvironment,
) -> Result<Executor> {
    if let Some(fallback) = &environment.fallback_ep {
        validate_cpu_fallback(fallback.as_ref())?;
    }
    prepare_execution(&mut graph)?;
    let options = selected_options(
        preparation,
        log_growing_symbols,
        false,
        &weights,
        &environment,
    );
    Ok(Executor::build_selected(
        graph,
        weights,
        ep,
        environment,
        options,
        RegionBoundary::CallerProvided,
    )?)
}

fn selected_options(
    preparation: crate::PreparationOptions,
    log_growing_symbols: bool,
    preserve_single_opset: bool,
    weights: &Arc<WeightStore>,
    environment: &BuildEnvironment,
) -> SelectedBuildOptions {
    let mut pass_context = preparation.pass_context(weights);
    if let Some(path) = environment.model_path.as_deref() {
        pass_context = pass_context.with_model_path(path);
    }
    SelectedBuildOptions {
        pass_context,
        preserve_single_opset,
        log_growing_symbols,
        default_host_provider: Some(new_cpu_provider),
    }
}

/// Specialize a private graph only when a recurrent Scan was actually
/// lowered. A routed plan with no Scan needs no direct executor to decline.
pub(crate) fn build_decode_inline_sibling(
    plan: &mut SessionPlan,
    runtime_policy: crate::SessionRuntimePolicy,
    storage: Option<&crate::SiblingStoragePolicy>,
) -> Result<Option<crate::sibling_storage::OwnedSibling>> {
    let scans_before = default_domain_scan_count(plan.graph());
    if scans_before == 0 {
        return Ok(None);
    }
    let graph = nxrt_ir::inline_single_trip_scan_bodies(plan.graph());
    // The transform is a structural no-op unless it actually lowered an
    // eligible Scan; if nothing changed there is no decode-inline plan to
    // build (the model is not on the hybrid single-trip Scan path).
    if default_domain_scan_count(&graph) >= scans_before {
        return Ok(None);
    }

    plan.prepare_stateless_context()?;
    build_funded_sibling(plan, Some(graph), runtime_policy, storage).map(Some)
}

/// Prepare a separate context for verify. Only a direct executor owns
/// a session capture slot. Routed plans bind their original program to
/// fresh Native executors and keep Device replay scoped to a lane.
pub(crate) fn build_verify_sibling(
    plan: &mut SessionPlan,
    runtime_policy: crate::SessionRuntimePolicy,
    storage: Option<&crate::SiblingStoragePolicy>,
) -> Result<crate::sibling_storage::OwnedSibling> {
    // Verification can reject the whole step. Never fork an implicit
    // cursor, even when the original plan consists of one Native region.
    plan.prepare_stateless_context()?;
    if plan.single().is_some() {
        let mut sibling = build_funded_sibling(plan, None, runtime_policy, storage)?;
        let exec = sibling.require_persistent_mut("verify sibling")?;
        exec.set_graph_slot(DeviceGraphSlot::Verify)?;
        exec.set_pin_workspace_lane(true);
        return Ok(sibling);
    }
    let policy = crate::SiblingStoragePolicy::resolve(storage, plan.memory_owner(), None)?;
    let native = plan.native_regions();
    let header = policy.reserve(Some(native.as_slice()))?;
    plan.routing()
        .expect("routed plan")
        .verify_context(native.as_slice(), header)
}

fn build_funded_sibling(
    parent: &SessionPlan,
    inline_graph: Option<Graph>,
    runtime_policy: crate::SessionRuntimePolicy,
    storage: Option<&crate::SiblingStoragePolicy>,
) -> Result<crate::sibling_storage::OwnedSibling> {
    let selected = parent.require_persistent(if inline_graph.is_some() {
        "decode-inline sibling"
    } else {
        "verify sibling"
    })?;
    let owner = parent.allocation_provider();
    let private_leaf = !Arc::ptr_eq(owner, selected.provider());
    let policy = crate::SiblingStoragePolicy::resolve(
        storage,
        owner.as_ref(),
        if private_leaf {
            Some(selected.provider().as_ref())
        } else {
            selected.fallback_provider().map(Arc::as_ref)
        },
    )?;
    let header = policy.reserve(None)?;
    let mut sibling = if inline_graph.is_none()
        && let Some(verify) = selected.try_build_verify_context()?
    {
        SessionPlan::direct(verify)
    } else {
        // Inlining changes the program. Uncertified providers also need
        // private preparation, including remapped interior value shapes.
        let mut graph = inline_graph.unwrap_or_else(|| selected.graph().clone());
        let registry = InferenceRegistry::native_runtime_registry();
        let opset_imports = graph.opset_imports().clone();
        registry.infer_graph(&mut graph, &opset_imports, MergePolicy::Permissive)?;
        SessionPlan::direct(selected.rebuild_sibling(
            graph,
            crate::PreparationOptions::Fixed.pass_context(selected.weights()),
            runtime_policy.log_growing_symbols,
            &|| child_compiler(runtime_policy),
        )?)
    };
    if private_leaf {
        sibling.bind_host_owner(owner.clone())?;
    }
    crate::sibling_storage::OwnedSibling::try_new(sibling, header)
}
