use super::*;

pub(super) fn independent_offer<'g>(
    graph: &'g Graph,
    node: NodeId,
    provider: &dyn ExecutionProvider,
    policy: NativeLeafNodePolicy,
) -> nxrt_ep_api::source_region::IndependentOffer<'g> {
    let (_, mut offers) = nxrt_ep_api::source_region::independent_source_regions(
        graph,
        [node],
        std::iter::once(provider),
        |_, _| policy.clone(),
    )
    .next()
    .unwrap()
    .unwrap();
    offers.next().unwrap()
}

pub(super) fn private_if_with_calls() -> Graph {
    let mut graph = fixed_private_if_graph();
    graph.set_opset_import("", 17);
    graph.set_opset_import("custom.domain", 1);
    let owner = graph.topological_order().unwrap()[1];
    for (name, negate) in [("then_branch", false), ("else_branch", true)] {
        let mut body = kept_fused_add_relu_graph(true);
        let x = body.inputs()[0];
        body.value_mut(x).set_name(Some("captured".into()));
        body.set_inputs(Vec::new());
        if negate {
            let y = body.outputs()[0];
            let z = body.create_named_value("z", DataType::Float32, static_shape([4]));
            body.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![z]));
            body.set_outputs(vec![z]);
        }
        graph.model_functions = std::mem::take(&mut body.model_functions);
        graph.set_subgraph(owner, name, body);
    }
    graph
}

// The simulated accelerator owns a separate weight namespace. It may
// delegate artifact execution to its CPU context, never return the CPU
// leaf as if it belonged to the accelerator registration.
pub(super) fn caller_bound_compiler(
    weights: &Arc<WeightStore>,
    limits: OnnxLoadLimits,
) -> Arc<dyn nxrt_ep_api::GraphKernelCompiler> {
    use nxrt_ep_api::{
        GraphKernelCompiler, GraphKernelRequest, GraphKernelScope, TensorBodyOutputStorage,
        TensorBodyRequest,
    };

    struct CallerBoundCompiler(nxrt_executor::NativeGraphCompiler);

    impl GraphKernelCompiler for CallerBoundCompiler {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: TensorBodyOutputStorage,
            scope: GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            if scope != GraphKernelScope::Unscoped || graph.subgraphs().is_empty() {
                return Ok(Vec::new());
            }
            self.0
                .claim_host_regions(graph, leaf, retained, storage, scope)
        }

        fn compile_host_region(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.0.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.0.compile(request, leaf, shapes, opset)
        }
    }

    Arc::new(CallerBoundCompiler(
        nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
    ))
}

pub(super) fn persistent_state_sessions() -> [crate::InferenceSession; 2] {
    let (mut graph, present, activated) = state_graph();
    graph.set_outputs(vec![present, activated, present]);
    let whole = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    // The fixture delegates allocation to CPU. Match that device for
    // persistent bindings, while retaining two independent allocators.
    let mut first = AcceleratorEp::new(vec!["Relu"]);
    first.device = DeviceId::cpu();
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(first),
        },
        cpu_slot(1),
    ];
    let limits = OnnxLoadLimits::default();
    let regions = SessionPlan::build(
        plan(&graph, &providers, &limits).unwrap(),
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    let mixed = crate::InferenceSession::from_region_plan(regions);
    assert!(mixed.heterogeneous_plan().is_some());
    [whole, mixed]
}

pub(super) fn check_ordered_host_offers(
    resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    memory: nxrt_ep_cpu::CpuMemoryResources,
) {
    use std::sync::atomic::AtomicBool;

    let graph = primitive_add_relu_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiles = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
    let fail_compile = Arc::new(AtomicBool::new(false));
    let provider = |op, count: &Arc<AtomicUsize>| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(memory.clone())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op,
                    requires_retained: false,
                    compiled: count.clone(),
                    fail_compile: if op == "Relu" {
                        fail_compile.clone()
                    } else {
                        Arc::new(AtomicBool::new(false))
                    },
                    work_requests: None,
                })),
        )
    };
    let order = crate::ExecutionProviderOrder::new(provider("Add", &compiles[0]))
        .then(provider("Relu", &compiles[1]));
    let build = |hetero_enabled| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone(),
            false,
            hetero_enabled,
            None,
            resources.clone(),
            &limits,
        )
    };
    assert!(matches!(
        build(false),
        Err(SessionError::OrderedProviderDeclined { .. })
    ));
    let whole = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights.clone(),
        order
            .clone()
            .then(crate::session_build::auto_detect_cpu_ep().unwrap()),
        false,
        true,
        None,
        None,
        &limits,
    )
    .unwrap();
    assert!(whole.single().is_some());
    assert!(whole.native_regions_inline());
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 0)
    );
    let mut plan = build(true).unwrap();
    if let Some(resources) = &resources {
        resources.validate_provider(plan.memory_owner()).unwrap();
        for region in plan.native_regions() {
            assert!(Arc::ptr_eq(
                region.execution_resources().unwrap(),
                resources
            ));
        }
    }
    let Some(execution) = plan.routing() else {
        panic!("ordered Host offers should form a complete compiled mix");
    };
    assert_eq!(execution.program.plan.partitions.len(), 2);
    for (index, partition) in execution.program.plan.partitions.iter().enumerate() {
        assert_eq!(partition.ep, EpId(index as u32));
        assert!(matches!(
            partition.execution,
            PartitionExecution::CompiledHost(_)
        ));
    }
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 1)
    );
    let x = Tensor::from_f32(&[4], &[-5., 4., -12., 30.]).unwrap();
    assert_eq!(
        plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 1., 0., 10.]
    );
    fail_compile.store(true, Ordering::SeqCst);
    let error = build(true)
        .err()
        .expect("an accepted Compile failure is terminal");
    assert!(
        error
            .to_string()
            .contains("fixture accepted a region but its compiler failed")
    );
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 2)
    );
    assert_eq!(
        plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 1., 0., 10.]
    );

    let forks = Arc::new(AtomicUsize::new(0));
    let mut wrapped_fallback = AcceleratorEp::new(vec![]);
    wrapped_fallback.device = DeviceId::cpu();
    wrapped_fallback.host_compiler_forks = Some(forks.clone());
    let wrapped_fallback = Arc::new(wrapped_fallback);
    let mut plan = crate::session_build::build_ordered_with_mode(
        graph,
        weights.clone(),
        crate::ExecutionProviderOrder::new(provider("Add", &compiles[0]))
            .then(provider("Abs", &Arc::new(AtomicUsize::new(0)))),
        false,
        true,
        Some(wrapped_fallback.clone()),
        None,
        &limits,
    )
    .unwrap();
    assert_eq!(forks.load(Ordering::Relaxed), 1);
    let Some(execution) = plan.routing() else {
        panic!("a wrapped fallback should supply a compiled Host region");
    };
    assert_eq!(execution.program.plan.partitions.len(), 2);
    assert!(
        execution
            .program
            .plan
            .partitions
            .iter()
            .all(|part| matches!(part.execution, PartitionExecution::CompiledHost(_)))
    );
    let fallback = execution.program.providers[&EpId(2)]
        .as_any()
        .and_then(|provider| provider.downcast_ref::<CpuExecutionProvider>())
        .unwrap();
    assert!(fallback.shares_host_allocation_context(&wrapped_fallback.inner));
    assert_eq!(
        plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 1., 0., 10.]
    );
}

pub(super) fn two_region_session(
    graph: &Graph,
    providers: [ProviderPlacement; 2],
) -> crate::InferenceSession {
    let parts = graph
        .nodes()
        .iter()
        .zip(&providers)
        .map(|((id, node), provider)| {
            partition_from_offer(
                provider,
                SourceRegionClaim {
                    node_ids: vec![id],
                    input_values: node.input_values().collect(),
                    output_values: node.output_values().collect(),
                    lowered_work: None,
                },
            )
        })
        .collect();
    let plan = plan_selected_regions(graph, parts).unwrap();
    let regions = SessionPlan::build(
        plan,
        graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    crate::InferenceSession::from_region_plan(regions)
}
