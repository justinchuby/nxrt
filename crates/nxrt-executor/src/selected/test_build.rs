use super::*;

pub(super) fn build(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Executor> {
    build_with_policy(
        graph,
        weights,
        ep,
        false,
        false,
        fallback_ep,
        execution_resources,
        limits,
    )
}

pub(super) fn build_with_cuda_requirement(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    require_cuda: bool,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Executor> {
    build_with_policy(
        graph,
        weights,
        ep,
        require_cuda,
        false,
        None,
        execution_resources,
        limits,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture varies policy, fallback ownership, and resource admission independently."
)]
pub(super) fn build_with_policy(
    mut graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    require_cuda: bool,
    log_growing_symbols: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Executor> {
    if let Some(provider) = &fallback_ep {
        validate_cpu_fallback(provider.as_ref())?;
    }
    prepare_execution(&mut graph)?;
    build_selected(
        graph,
        weights,
        ep,
        require_cuda,
        log_growing_symbols,
        BuildEnvironment {
            load_limits: *limits,
            fallback_ep,
            node_state_scope: None,
            execution_resources,
            model_path: None,
            shared_weights: None,
        },
    )
}

pub(super) fn child_compiler(require_cuda: bool) -> ChildCompiler {
    child_policy(require_cuda, false)
}

fn child_policy(require_cuda: bool, log_growing_symbols: bool) -> ChildCompiler {
    ChildCompiler::new(move |request| {
        let ChildBuildRequest {
            mut graph,
            weights,
            ep,
            fallback_ep,
            node_state_scope,
            shared_weights,
            execution_resources,
            load_limits,
        } = request;
        prepare_execution(&mut graph)?;
        build_selected(
            graph,
            weights,
            ep,
            require_cuda,
            log_growing_symbols,
            BuildEnvironment {
                load_limits,
                fallback_ep,
                node_state_scope: Some(node_state_scope),
                execution_resources,
                model_path: None,
                shared_weights,
            },
        )
        .map(ChildProgram::Direct)
    })
}

fn build_selected(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    require_cuda: bool,
    log_growing_symbols: bool,
    environment: BuildEnvironment,
) -> Result<Executor> {
    let options = || SelectedBuildOptions {
        pass_context: nxrt_ir::graph_rewrite::PassContext::new().with_required_only(),
        preserve_single_opset: false,
        log_growing_symbols,
        default_host_provider: Some(auto_detect_cpu_ep),
    };
    let admission = RegionAdmission::candidate(
        ep.as_ref(),
        if require_cuda {
            FactoryProbe::Required
        } else {
            FactoryProbe::Candidate
        },
    );
    let retry = (matches!(
        admission,
        RegionAdmission::ProbeFactories(FactoryProbe::Candidate)
    ) && !ep.requires_exclusive_graph_claim()
        && (environment.fallback_ep.is_some() || ep.allows_implicit_cpu_retry()))
    .then(|| (graph.clone(), weights.clone(), environment.clone()));
    let compiler = || child_policy(require_cuda, log_growing_symbols);
    let boundary = |admission| RegionBoundary::KernelOwned {
        admission,
        ordered_probe: false,
        child_compiler: &compiler,
    };
    let result = Executor::build_selected(
        graph,
        weights,
        ep,
        environment,
        options(),
        boundary(admission),
    );
    let Err(RuntimeError::CoverageDeclined(report)) = result else {
        return result;
    };
    let Some((graph, weights, environment)) = retry else {
        if !require_cuda {
            return Err(RuntimeError::CoverageDeclined(report));
        }
        return Err(RuntimeError::Composition(Box::new(
            nxrt_session::SessionError::HeterogeneousPlacementRequired {
                unsupported_nodes: report.to_string(),
            },
        )));
    };
    let cpu = match &environment.fallback_ep {
        Some(ep) => {
            validate_cpu_fallback(ep.as_ref())?;
            Arc::clone(ep)
        }
        None => auto_detect_cpu_ep()?,
    };
    Executor::build_selected(
        graph,
        weights,
        cpu,
        environment,
        options(),
        boundary(RegionAdmission::Replacement(report)),
    )
}
