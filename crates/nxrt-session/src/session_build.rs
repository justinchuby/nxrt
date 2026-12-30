//! Session composition over the selected executor.

use std::ops::ControlFlow;
use std::sync::Arc;

use nxrt_ep_api::{DeviceType, EpId, ExecutionProvider};
use nxrt_ir::Graph;
#[cfg(test)]
use nxrt_ir::{Node, NodeId};
use nxrt_loader::WeightStore;

#[cfg(test)]
use crate::executor::NodeStateScope;
use crate::executor::{
    BuildEnvironment, ChildBuildRequest, ChildCompiler, Executor, FactoryProbe, RegionAdmission,
    RegionBoundary, SelectedBuildFailure, SelectedBuildOptions, host_strings, prepare_execution,
    validate_cpu_fallback,
};
use crate::hetero::{DeviceBuild, OrderedHostSource, ProviderPlacement, RegionPlanBuilder};
use crate::session_plan::SessionPlan;
use crate::{Result, SessionError};

#[path = "mixed_build.rs"]
mod mixed;
mod ordered;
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
    selection: Selection,
    preserve_single_opset: bool,
}

impl BuildPlacement {
    fn whole(self, selection: Selection) -> Self {
        Self {
            selection,
            hetero_enabled: false,
            ..self
        }
    }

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
                child_compiler: &|| child_compiler(self.runtime_policy(), self.hetero_enabled),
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

#[derive(Clone)]
struct SessionBuildEnvironment {
    placement_mode: BuildPlacement,
    selected: BuildEnvironment,
}

pub(crate) fn child_compiler(
    policy: crate::SessionRuntimePolicy,
    hetero_enabled: bool,
) -> ChildCompiler {
    ChildCompiler::new(move |request| {
        mixed::build_child(request, policy, hetero_enabled)
            .and_then(SessionPlan::into_control_flow_child)
            .map_err(policy_error)
    })
}

impl nxrt_executor::selected::RoutedChild for SessionPlan {
    fn run(
        &mut self,
        inputs: crate::RegionInputs<'_>,
    ) -> nxrt_executor::RuntimeResult<Vec<crate::Tensor>> {
        self.run_inputs(inputs, None).map_err(policy_error)
    }
    fn set_trace_context(&mut self, trace: nxrt_tracer::TraceContext) {
        SessionPlan::set_trace_context(self, trace);
    }
    fn set_release_dead_values(&mut self, enabled: bool) {
        SessionPlan::set_release_dead_values(self, enabled);
    }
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
        execution_resources,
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
        execution_resources,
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
    let preparation = if preserve_single_opset {
        crate::PreparationOptions::Export
    } else {
        preparation
    };
    let require_cuda = runtime_policy.require_cuda;
    let log_growing_symbols = runtime_policy.log_growing_symbols;
    let placement_mode = BuildPlacement {
        preparation,
        require_cuda,
        log_growing_symbols,
        hetero_enabled,
        selection: Selection::Automatic,
        preserve_single_opset,
    };
    let selected = BuildEnvironment {
        load_limits: *limits,
        fallback_ep,
        node_state_scope: None,
        execution_resources,
        model_path,
        shared_weights,
    };

    let mut environment = SessionBuildEnvironment {
        placement_mode,
        selected,
    };
    // Explicit assignments never enter provider discovery or implicit retry.
    if let Some(plan) = explicit_plan {
        return environment.build_assigned(graph, weights, providers, plan, try_host_root);
    }
    let crate::ExecutionProviderOrder {
        primary,
        additional,
    } = providers;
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

    // A whole-graph probe must observe the same runtime IR as partitioning.
    prepare_for_placement(&mut graph, environment.selected.fallback_ep.as_ref())?;
    let single = additional.is_empty() || require_cuda;
    if single
        && let Some(exec) = environment.probe_root(try_host_root, &graph, &weights, &primary)?
    {
        return Ok(exec);
    }
    // EPContext artifacts belong to the primary registration.
    let primary_only = !single && nxrt_loader::ep_context_nodes(&graph).next().is_some();
    let graph = Arc::new(graph);
    if primary_only {
        environment.placement_mode.hetero_enabled = false;
    }
    if single || primary_only {
        return mixed::build_prepared(graph, weights, primary, environment);
    }
    ordered::build(
        graph,
        weights,
        primary,
        additional,
        environment,
        try_host_root,
    )
}

impl SessionBuildEnvironment {
    fn probe_root(
        &self,
        enabled: bool,
        graph: &Graph,
        weights: &Arc<WeightStore>,
        provider: &crate::Provider,
    ) -> Result<Option<SessionPlan>> {
        let selected = &self.selected;
        // A flat, complete root needs no separate fallback if the caller
        // configured the exact same Host, directly or inside the composite.
        // Children may still require independent fallback dispatch.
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
        let mode = self.placement_mode;
        if !enabled || mode.require_cuda || mode.preserve_single_opset {
            return Ok(None);
        }
        try_compile_host_root(graph, weights, provider, mode.preparation, selected)
    }

    fn build_assigned(
        self,
        graph: Graph,
        weights: Arc<WeightStore>,
        providers: crate::ExecutionProviderOrder,
        plan: &crate::hetero::HeterogeneousPlan,
        try_host_root: bool,
    ) -> Result<SessionPlan> {
        let crate::ExecutionProviderOrder {
            primary,
            additional,
        } = providers;
        let BuildPlacement {
            require_cuda,
            preserve_single_opset,
            preparation,
            log_growing_symbols,
            ..
        } = self.placement_mode;
        let limits = &self.selected.load_limits;
        let slots: Vec<ProviderPlacement> = std::iter::once(primary)
            .chain(additional)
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
                    shared_weights: self.selected.shared_weights.clone(),
                    limits,
                    model_path: self.selected.model_path.as_deref(),
                    preparation,
                    log_growing_symbols,
                    resources: self.selected.execution_resources,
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
                    &self.selected,
                )?
                .ok_or_else(|| SessionError::Internal(
                    "an accepted compiled Host assignment unexpectedly declined; rebuild its source offers before compiling".into(),
                ));
            }
            let mut effective_graph = plan.legalized_graph.as_deref().cloned().unwrap_or(graph);
            prepare_for_placement(&mut effective_graph, self.selected.fallback_ep.as_ref())?;
            if assigned.is_some()
                && let Some(exec) =
                    self.probe_root(try_host_root, &effective_graph, &weights, &chosen)?
            {
                return Ok(exec);
            }
            return mixed::build_whole_candidate(
                Arc::new(effective_graph),
                weights,
                chosen,
                SessionBuildEnvironment {
                    placement_mode: self.placement_mode.whole(Selection::Assigned(target_ep)),
                    selected: self.selected,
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
            None => resolve_cpu_fallback(self.selected.fallback_ep.as_ref())?,
        };
        RegionPlanBuilder {
            weights: &weights,
            providers: &slots,
            memory_owner: &cpu,
            execution_resources: self.selected.execution_resources,
            log_growing_symbols,
            preparation,
            limits,
            shared_weights: self.selected.shared_weights,
        }
        .build(plan.clone(), &Arc::new(graph))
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
        execution_resources,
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
    build_ordered_with_policy(
        graph,
        weights,
        crate::ExecutionProviderOrder::new(ep),
        crate::SessionRuntimePolicy::default().with_require_cuda(require_cuda),
        hetero_enabled,
        crate::PreparationOptions::Fixed,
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

impl SessionBuildEnvironment {
    /// All whole Native candidates use the same admission and failure boundary.
    /// Ordered placement retains its own source. Assigned slots never retry.
    fn build_native(
        self,
        graph: Arc<Graph>,
        weights: Arc<WeightStore>,
        ep: crate::Provider,
        probe: Option<&mut mixed::WholeProbe>,
        split: mixed::SplitSearch,
    ) -> Result<SessionPlan> {
        let mode = self.placement_mode;
        let admission = match mode.selection {
            Selection::Assigned(_) => RegionAdmission::Direct,
            Selection::Automatic | Selection::Ordered(_) => RegionAdmission::candidate(
                ep.as_ref(),
                if mode.require_cuda {
                    FactoryProbe::Required
                } else {
                    FactoryProbe::Candidate
                },
            ),
        };
        // Retain an immutable source only when this search can replace the owner.
        let retry = (matches!(mode.selection, Selection::Automatic)
            && matches!(
                admission,
                RegionAdmission::ProbeFactories(FactoryProbe::Candidate)
            )
            && !ep.requires_exclusive_graph_claim()
            && (self.selected.fallback_ep.is_some() || ep.allows_implicit_cpu_retry()))
        .then(|| (self.clone(), graph.clone(), weights.clone(), ep.clone()));

        let report = match mode.compile(
            Arc::unwrap_or_clone(graph),
            weights,
            ep,
            self.selected,
            admission,
        ) {
            Ok(exec) => return Ok(SessionPlan::direct(exec)),
            Err(SelectedBuildFailure::ProviderPreparation(
                nxrt_executor::RuntimeError::CoverageDeclined(report),
            )) => report,
            // Failed rollback and accepted builds are final.
            Err(failure) => return Err(failure.into_error().into()),
        };
        if mode.require_cuda {
            return Err(SessionError::HeterogeneousPlacementRequired {
                unsupported_nodes: report.to_string(),
            });
        }
        if let Some((environment, source, weights, primary)) = retry {
            let cpu =
                split.fallback(&source, primary, &environment.selected, mode.hetero_enabled)?;
            return environment.replace_declined(source, weights, cpu, report);
        }
        let reason = report.to_string();
        if let Some(probe) = probe {
            probe.coverage = Some(report);
        }
        Err(SessionError::OrderedProviderDeclined { reason })
    }

    /// Both automatic and ordered searches arrive here only after rollback.
    /// The replacement cannot restart candidate discovery.
    fn replace_declined(
        self,
        graph: Arc<Graph>,
        weights: Arc<WeightStore>,
        cpu: crate::Provider,
        report: Box<nxrt_executor::selected::CoverageDecline>,
    ) -> Result<SessionPlan> {
        let exec = self
            .placement_mode
            .compile(
                Arc::unwrap_or_clone(graph),
                weights,
                cpu,
                self.selected,
                RegionAdmission::Replacement(report),
            )
            .map_err(SelectedBuildFailure::into_error)?;
        if let Some(report) = exec.execution_provider_fallback_report() {
            eprintln!(
                "[nxrt-warning] {report}. Pin the requested provider to reject whole-graph fallback"
            );
        }
        Ok(SessionPlan::direct(exec))
    }
}

fn prepare_for_placement(
    graph: &mut Graph,
    fallback: Option<&crate::Provider>,
) -> nxrt_executor::RuntimeResult<()> {
    if let Some(fallback) = fallback {
        validate_cpu_fallback(fallback.as_ref())?;
    }
    prepare_execution(graph)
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
) -> nxrt_executor::RuntimeResult<Executor> {
    prepare_for_placement(&mut graph, environment.fallback_ep.as_ref())?;
    let options = selected_options(
        preparation,
        log_growing_symbols,
        false,
        &weights,
        &environment,
    );
    Executor::build_selected(
        graph,
        weights,
        ep,
        environment,
        options,
        RegionBoundary::CallerProvided,
    )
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
