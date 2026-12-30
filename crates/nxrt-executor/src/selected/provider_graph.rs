use super::*;
use nxrt_ep_api::resources::ExecutionResources;

/// Whether a missing factory during preflight can still decline placement.
/// Only the session can authorize a replacement after a decline.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FactoryProbe {
    Candidate,
    Required,
}

/// An executor prepares exactly one provider. Only a candidate can
/// return a coverage decline to the session for another placement.
pub enum RegionAdmission {
    /// Compile against the final owner without speculative factory calls.
    Direct,
    /// Check concrete factories before committing this candidate.
    ProbeFactories(FactoryProbe),
    Replacement(Box<CoverageDecline>),
}

impl RegionAdmission {
    /// Only unassigned candidates can request speculative kernel creation.
    /// The caller owns any decision to retain the source and retry.
    pub fn candidate(ep: &dyn ExecutionProvider, probe: FactoryProbe) -> Self {
        if ep.requires_candidate_kernel_probe() {
            Self::ProbeFactories(probe)
        } else {
            Self::Direct
        }
    }
}

fn candidate_preparation_error(
    error: crate::PreparationError,
    ordered_probe: bool,
) -> RuntimeError {
    use nxrt_ir::graph_rewrite::OptimizerError;

    match error {
        crate::PreparationError::Optimize(
            error @ (OptimizerError::RequiredRewrite { .. }
            | OptimizerError::ProviderDeclined { .. }),
        ) if ordered_probe => RuntimeError::OrderedProviderDeclined {
            reason: error.to_string(),
        },
        error => error.into(),
    }
}

fn optimize_candidate(
    graph: &mut Graph,
    ep: &dyn ExecutionProvider,
    options: &SelectedBuildOptions,
    execution_resources: Option<&Arc<ExecutionResources>>,
    artifacts: ArtifactScope,
    inherits_node_state: bool,
    ordered_probe: bool,
) -> Result<()> {
    // The provider always runs on its private candidate, even when optional
    // rewrites are disabled, so it can establish the versions it executes.
    ep.optimize_graph(
        graph,
        &options.pass_context,
        execution_resources,
        nxrt_ep_api::GraphPreparationScope {
            artifacts: nxrt_ep_api::GraphKernelScope::Executor {
                provider: artifacts.provider(),
                executor: artifacts.executor(),
                generation: artifacts.generation(),
            },
            inherits_node_state,
        },
    )
    .map_err(|error| candidate_preparation_error(error.into(), ordered_probe))?;
    if let Err(error) = nxrt_loader::validate_native_operators(graph) {
        // A later provider may support a newer schema for these operands.
        // Shared structural errors were already rejected before placement.
        if ordered_probe {
            return Err(RuntimeError::OrderedProviderDeclined {
                reason: format!("{}: {error}", ep.name()),
            });
        }
        return Err(error.into());
    }
    Ok(())
}

pub(super) fn prepare(
    mut graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    artifacts: ArtifactScope,
    environment: BuildEnvironment,
    options: SelectedBuildOptions,
    boundary: RegionBoundary<'_>,
) -> Result<PreparedProviderGraph> {
    let BuildEnvironment {
        load_limits,
        node_state_scope,
        fallback_ep,
        execution_resources,
        model_path,
        shared_weights,
    } = environment;
    let execution_resources =
        bind_execution_resources(ep.as_ref(), &weights, execution_resources.as_ref())?;

    let (admission, ordered_probe, child_compiler, projection) = match boundary {
        RegionBoundary::CallerProvided => (RegionAdmission::Direct, false, None, None),
        RegionBoundary::ChildRegion {
            scope,
            members,
            source,
        } => (
            RegionAdmission::Direct,
            false,
            None,
            Some((scope, members, source)),
        ),
        RegionBoundary::KernelOwned {
            admission,
            ordered_probe,
            child_compiler,
        } => (admission, ordered_probe, Some(child_compiler), None),
    };
    let has_source_bodies = !graph.subgraphs().is_empty();
    let (selection, evidence) = place_graph(
        &mut graph,
        &weights,
        &ep,
        artifacts,
        &options,
        fallback_ep.as_ref(),
        &load_limits,
        model_path.as_deref(),
        execution_resources.as_ref(),
        node_state_scope.is_some(),
        admission,
        ordered_probe,
    )?;
    // Provider preparation may change overridable initializers.
    ensure_provider_supports_initializer_defaults(&graph, ep.as_ref())?;

    let node_state_scope = match projection {
        Some((scope, members, source)) => Some(scope.project_region(&graph, &ep, members, source)?),
        None => node_state_scope,
    };
    let child_context = if graph.subgraphs().is_empty() {
        None
    } else {
        let compiler = if let Some(create) = child_compiler {
            create()
        } else {
            if !has_source_bodies || !fixed_host_boundary(&graph, ep.as_ref()) {
                return Err(RuntimeError::UnsupportedRegionBoundary {
                    reason: "caller-bound control flow requires an admitted Host body and fixed tensor ports. Preserve the source scopes and their boundary".into(),
                });
            }
            NativeGraphCompiler::validate_tensor_program(
                &graph,
                crate::selected::native_graph::TensorProgramPolicy::ControlFlow,
            )
            .map_err(|reason| RuntimeError::UnsupportedRegionBoundary { reason })?;
            fixed_host_child_compiler(true)
        };
        Some(Arc::new(ChildBuildContext {
            compiler,
            weights: weights.clone(),
            ep: ep.clone(),
            fallback_ep: fallback_ep.clone(),
            execution_resources: execution_resources.clone(),
            load_limits,
            shared_weights: shared_weights.clone(),
        }))
    };
    Ok(PreparedProviderGraph {
        selection,
        evidence: Some(evidence),
        graph: crate::SelectedGraph::prepared(graph, weights, shared_weights),
        ep,
        fallback_ep,
        execution_resources,
        load_limits,
        node_state_scope,
        log_growing_symbols: options.log_growing_symbols,
        child_context,
    })
}

/// Check the selected provider and bind every admitted mapping before
/// capability discovery. Child executors reuse an already bound envelope.
pub fn bind_execution_resources(
    provider: &dyn ExecutionProvider,
    weights: &WeightStore,
    resources: Option<&Arc<ExecutionResources>>,
) -> Result<Option<Arc<ExecutionResources>>> {
    let Some(resources) = resources else {
        return Ok(None);
    };
    resources.validate_provider(provider)?;
    Ok(Some(resources.bind_initializer_sources(
        weights.retained_external_mappings(),
    )?))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold composition carries model paths, load limits and the artifact transaction independently."
)]
fn place_graph(
    graph: &mut Graph,
    weights: &Arc<WeightStore>,
    ep: &Arc<dyn ExecutionProvider>,
    artifacts: ArtifactScope,
    options: &SelectedBuildOptions,
    fallback_ep: Option<&Arc<dyn ExecutionProvider>>,
    limits: &nxrt_loader::OnnxLoadLimits,
    model_path: Option<&std::path::Path>,
    execution_resources: Option<&Arc<ExecutionResources>>,
    inherits_node_state: bool,
    admission: RegionAdmission,
    ordered_probe: bool,
) -> Result<(ProviderSelection, CoverageEvidence)> {
    let preserve_single_opset = options.preserve_single_opset;
    let mut placement_span = trace_span("session.node_placement", "session");
    let requested_provider = placement_span.as_ref().map(|_| ep.name().to_string());
    let requested_device = placement_span
        .as_ref()
        .map(|_| ep.device_type().trace_name().into_owned());
    let nodes_before_placement = graph.num_nodes();
    optimize_candidate(
        graph,
        ep.as_ref(),
        options,
        execution_resources,
        artifacts,
        inherits_node_state,
        ordered_probe,
    )?;
    if !options.pass_context.required_only() {
        ep.prepare_weights(&options.pass_context, &mut |scope| {
            fold_constant_weight_subgraphs(
                graph,
                weights,
                fallback_ep,
                options.default_host_provider,
                limits,
                scope,
            );
        });
    }

    // A provider may lower a call or execute its expanded body without
    // implementing the original call as a standalone kernel.
    validate_source_structure(graph, ep.name())?;
    let order = graph.topological_order()?;
    let mut sequences = Executor::classify_special_values(graph, &order)?.sequences;
    optional_ops::classify_optional_values(graph, &order, &mut sequences)?;
    let exclusive = ep.requires_exclusive_graph_claim();
    let ep_pass_nodes_before = graph.num_nodes();
    crate::run_ep_scoped_passes(
        graph,
        weights,
        ep.as_ref(),
        model_path,
        preserve_single_opset,
    )
    .map_err(|error| candidate_preparation_error(error, ordered_probe))?;
    if ep.handles_ep_context_in_custom_passes() {
        let model_dir = model_path
            .and_then(std::path::Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let eps: [(nxrt_ep_api::EpId, &dyn ExecutionProvider); 1] =
            [(nxrt_ep_api::EpId(0), ep.as_ref())];
        crate::restore_ep_context_nodes(graph, model_dir, Some(weights), &eps)?;
    }
    if !exclusive {
        crate::legalize_declined_model_functions(graph, ep, limits, executor_owns_node)?;
    }
    // The graph and its model functions are now stable. Coverage and
    // factory admission must see the exact graph that will execute.
    let lowered_appends = !preserve_single_opset
        && prepare_capacity_appends(graph, ep.as_ref(), &options.pass_context);
    let coverage = match &admission {
        RegionAdmission::ProbeFactories(probe) => Coverage::factories(artifacts, *probe),
        RegionAdmission::Direct | RegionAdmission::Replacement(_) => Coverage::Prepared,
    };
    let (evidence, admitted) = coverage.validate(graph, ep.as_ref(), ordered_probe)?;
    let ep_pass_nodes_after = graph.num_nodes();
    let selection = match admission {
        RegionAdmission::Replacement(decline) => {
            ProviderSelection::Replaced(decline.into_report(graph, ep.name()))
        }
        RegionAdmission::Direct | RegionAdmission::ProbeFactories(_) => {
            ProviderSelection::Original(admitted)
        }
    };
    if let Some(span) = placement_span.as_mut() {
        let fallback_declines = match &selection {
            ProviderSelection::Replaced(report) => report.declines.len(),
            ProviderSelection::Original(_) => 0,
        };
        let mut assigned_ops = BTreeSet::new();
        let assigned_nodes = collect_executable_ops(graph, &mut assigned_ops);
        span.set_args(
            Args::new()
                .with("requested_provider", requested_provider.unwrap_or_default())
                .with("requested_device", requested_device.unwrap_or_default())
                .with("selected_provider", ep.name().to_string())
                .with(
                    "selected_device",
                    ep.device_type().trace_name().into_owned(),
                )
                .with("nodes_before", nodes_before_placement as u64)
                .with("nodes_after", graph.num_nodes() as u64)
                .with("ep_pass_nodes_before", ep_pass_nodes_before as u64)
                .with("ep_pass_nodes_after", ep_pass_nodes_after as u64)
                .with("lowered_capacity_appends", lowered_appends)
                .with("assigned_nodes", assigned_nodes as u64)
                .with("assigned_op_classes", assigned_ops.len() as u64)
                .with("fallback_declines", fallback_declines as u64),
        );
    }
    drop(placement_span);
    Ok((selection, evidence))
}
