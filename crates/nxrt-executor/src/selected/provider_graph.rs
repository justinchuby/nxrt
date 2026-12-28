use super::*;
use nxrt_ep_api::resources::ExecutionResources;

/// Only a candidate that can switch providers needs a pristine source copy.
/// An assigned region has no authorizer and cannot reopen placement.
pub enum FallbackAuthorizer<'a> {
    Reject(fn(&ExecutionProviderFallbackReport) -> RuntimeError),
    Rebind(&'a dyn Fn(FallbackRequest<'_>) -> Result<Arc<dyn ExecutionProvider>>),
}

pub struct FallbackRequest<'a> {
    pub before_provider_passes: &'a Graph,
    pub requested: &'a Arc<dyn ExecutionProvider>,
    pub fallback: Option<&'a Arc<dyn ExecutionProvider>>,
    pub limits: &'a nxrt_loader::OnnxLoadLimits,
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
    .map_err(|error| candidate_preparation_error(error.into(), options.ordered_probe))?;
    if let Err(error) = nxrt_loader::validate_native_operators(graph) {
        // A later provider may support a newer schema for these operands.
        // Shared structural errors were already rejected before placement.
        if options.ordered_probe {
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
    mut ep: Arc<dyn ExecutionProvider>,
    artifact_transaction: &mut ArtifactBuildTransaction,
    environment: BuildEnvironment,
    options: SelectedBuildOptions,
    authorize_fallback: Option<FallbackAuthorizer<'_>>,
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

    let has_source_bodies = !graph.subgraphs().is_empty();
    let selection = place_graph(
        &mut graph,
        &weights,
        &mut ep,
        artifact_transaction,
        &options,
        fallback_ep.as_ref(),
        &load_limits,
        model_path.as_deref(),
        execution_resources.as_ref(),
        node_state_scope.is_some(),
        authorize_fallback,
    )?;
    // Placement may change the provider and its graph's initializer inputs.
    if let Some(resources) = &execution_resources {
        resources.validate_provider(ep.as_ref())?;
    }
    ensure_provider_supports_initializer_defaults(&graph, ep.as_ref())?;

    let child_context = if graph.subgraphs().is_empty() {
        None
    } else {
        let compiler = if options.preallocated_outputs {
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
        } else {
            options.child_compiler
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
    ep: &mut Arc<dyn ExecutionProvider>,
    artifact_transaction: &mut ArtifactBuildTransaction,
    options: &SelectedBuildOptions,
    fallback_ep: Option<&Arc<dyn ExecutionProvider>>,
    limits: &nxrt_loader::OnnxLoadLimits,
    model_path: Option<&std::path::Path>,
    execution_resources: Option<&Arc<ExecutionResources>>,
    inherits_node_state: bool,
    authorize_fallback: Option<FallbackAuthorizer<'_>>,
) -> Result<ProviderSelection> {
    let &SelectedBuildOptions {
        require_cuda,
        ordered_probe,
        preserve_single_opset,
        ..
    } = options;
    let mut placement_span = trace_span("session.node_placement", "session");
    let requested_provider = placement_span.as_ref().map(|_| ep.name().to_string());
    let requested_device = placement_span
        .as_ref()
        .map(|_| ep.device_type().trace_name().into_owned());
    let nodes_before_placement = graph.num_nodes();
    // Save the source before any provider-owned work, including weight
    // derivation. A fallback must see the same graph as the first provider.
    let probe_fallback = authorize_fallback.is_some() && ep.device_type() == DeviceType::Cuda;
    let graph_before_ep_passes = (probe_fallback
        && matches!(authorize_fallback, Some(FallbackAuthorizer::Rebind(_))))
    .then(|| graph.clone());
    optimize_candidate(
        graph,
        ep.as_ref(),
        options,
        execution_resources,
        artifact_transaction.scope(),
        inherits_node_state,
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

    // Preserve source structure and function ownership before the provider
    // specializes its private graph. Ordinary kernels are checked afterwards.
    validate_control_flow_signatures(graph)?;
    let order = graph.topological_order()?;
    let mut sequences = Executor::classify_special_values(graph, &order)?.sequences;
    optional_ops::classify_optional_values(graph, &order, &mut sequences)?;
    let exclusive = ep.requires_exclusive_graph_claim();
    if !exclusive && !probe_fallback && needs_source_diagnostics(graph) {
        check_operator_coverage(
            graph,
            graph,
            ep.as_ref(),
            ordered_probe,
            "graph",
            Coverage::SourceDeclarations,
        )?;
    }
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
    if !probe_fallback {
        check_operator_coverage(
            graph,
            graph,
            ep.as_ref(),
            ordered_probe,
            "graph",
            Coverage::Prepared,
        )?;
    }
    let ep_pass_nodes_after = graph.num_nodes();
    // Capacity rewrites must see the stabilized EP graph and remain subject to coverage checks.
    rewrite_kv_capacity_appends(graph, ep.as_ref());
    // An assigned region goes straight to real scoped compilation. A
    // speculative factory probe could publish a second set of artifacts.
    // Only a static root eagerly materializes all of its leaf kernels.
    // Capture factories after the last rewrite and keep them build-local.
    let mut admitted = (probe_fallback
        && graph.values().iter().all(|(_, value)| {
            value
                .tensor_shape()
                .is_some_and(|shape| nxrt_ir::is_fully_static(shape))
        }))
    .then(|| {
        Box::new(crate::kernel::AdmittedLeaves::new(
            artifact_transaction.scope(),
        ))
    });
    let mut execution_provider_fallback_report = if probe_fallback {
        cuda_fallback_report(
            graph,
            ep.as_ref(),
            artifact_transaction.scope(),
            ordered_probe,
            require_cuda,
            admitted.as_deref_mut(),
        )?
    } else {
        None
    };
    let fallback_declines = execution_provider_fallback_report
        .as_ref()
        .map_or(0, |report| report.declines.len());
    if let (Some(authorize_fallback), Some(report)) =
        (authorize_fallback, &mut execution_provider_fallback_report)
    {
        // A decline cannot transfer a kernel or its generation to the replacement.
        drop(admitted.take());
        let authorize_fallback = match authorize_fallback {
            FallbackAuthorizer::Reject(decline) => return Err(decline(report)),
            FallbackAuthorizer::Rebind(authorize) => authorize,
        };
        let graph_before_ep_passes = graph_before_ep_passes.ok_or_else(|| {
            RuntimeError::Ep(EpError::KernelFailed(
                "fallback requested without a source graph".into(),
            ))
        })?;
        let cpu = authorize_fallback(FallbackRequest {
            before_provider_passes: &graph_before_ep_passes,
            requested: ep,
            fallback: fallback_ep,
            limits,
        })?;
        artifact_transaction.rebind(Arc::clone(&cpu))?;
        *graph = graph_before_ep_passes;
        *ep = cpu;
        if let Some(resources) = execution_resources {
            resources.validate_provider(ep.as_ref())?;
        }
        optimize_candidate(
            graph,
            ep.as_ref(),
            options,
            execution_resources,
            artifact_transaction.scope(),
            inherits_node_state,
        )?;
        crate::run_ep_scoped_passes(
            graph,
            weights,
            ep.as_ref(),
            model_path,
            preserve_single_opset,
        )?;
        let mut assigned_ops = BTreeSet::new();
        report.assigned_node_count = collect_executable_ops(graph, &mut assigned_ops);
        report.assigned_ops = assigned_ops.into_iter().collect();
        eprintln!(
            "[onnx-genai-warning] {report}. Enable SessionRuntimePolicy::require_cuda to reject this fallback"
        );
    }
    if let Some(span) = placement_span.as_mut() {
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
                .with("assigned_nodes", assigned_nodes as u64)
                .with("assigned_op_classes", assigned_ops.len() as u64)
                .with("fallback_declines", fallback_declines as u64),
        );
    }
    drop(placement_span);
    Ok(match execution_provider_fallback_report {
        Some(report) => ProviderSelection::Replaced(report),
        None => ProviderSelection::Original(admitted),
    })
}
