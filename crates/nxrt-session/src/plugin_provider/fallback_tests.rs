use super::*;
use nxrt_ep_api::{
    GraphKernelRequest, GraphKernelScope, Kernel, NestedGraphPolicy, TensorMut, TensorView,
    executor_artifacts::ExecutorArtifactGeneration, executor_artifacts::ExecutorArtifactProviderId,
    executor_artifacts::ExecutorInstanceId,
};
use nxrt_ir::{DeviceType, ValueId};
use std::sync::Mutex;

#[derive(Debug)]
struct ObservedRequest {
    graph: usize,
    node: usize,
    inputs: Vec<Option<ValueId>>,
    shapes: Vec<Vec<usize>>,
    opset: u64,
    scope: (u64, u64, u64),
    resolver: Option<usize>,
    resources: Option<usize>,
}
struct Fallback {
    claims: Mutex<Vec<NodeId>>,
    observed: Mutex<Option<ObservedRequest>>,
    phases: Arc<Mutex<Vec<&'static str>>>,
}
impl Fallback {
    fn new(claims: Vec<NodeId>) -> Arc<Self> {
        Arc::new(Self {
            claims: Mutex::new(claims),
            observed: Mutex::new(None),
            phases: Arc::new(Mutex::new(Vec::new())),
        })
    }
}
struct Noop;
impl Kernel for Noop {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
}
struct RecordPhase(&'static str, Arc<Mutex<Vec<&'static str>>>);
impl OptimizationPass for RecordPhase {
    fn name(&self) -> &str {
        self.0
    }
    fn run(&self, _: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        self.1.lock().unwrap().push(self.0);
        Ok(())
    }
}
impl ExecutionProvider for Fallback {
    fn name(&self) -> &str {
        "fallback-graph-test"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn initialize(&mut self, _: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        _: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        KernelMatch::unsupported("test requires the original graph compiler")
    }
    fn get_kernel(
        &self,
        _: &Node,
        _: &[Vec<usize>],
        _: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        Err(EpError::KernelFailed(
            "leaf compilation loses the graph request".into(),
        ))
    }
    fn copy_async(
        &self,
        _: &nxrt_ep_api::DeviceBuffer,
        _: &mut nxrt_ep_api::DeviceBuffer,
        _: usize,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::Fence> {
        Err(EpError::KernelFailed(
            "graph delegation test does not transfer payloads; use the CPU provider for execution"
                .into(),
        ))
    }
    fn claim_graph(&self, _: &Graph) -> nxrt_ep_api::Result<Vec<NodeId>> {
        Ok(self.claims.lock().unwrap().clone())
    }
    fn get_graph_kernel(
        &self,
        request: GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        let GraphKernelScope::Executor {
            provider,
            executor,
            generation,
        } = request.scope
        else {
            return Err(EpError::KernelFailed(
                "test graph compiler requires executor scope".into(),
            ));
        };
        *self.observed.lock().unwrap() = Some(ObservedRequest {
            graph: std::ptr::from_ref(request.graph) as usize,
            node: std::ptr::from_ref(request.node) as usize,
            inputs: request.inputs.to_vec(),
            shapes: shapes.to_vec(),
            opset,
            scope: (provider.get(), executor.get(), generation.get()),
            resolver: request
                .initializer_resolver
                .map(|resolver| std::ptr::from_ref(resolver).cast::<()>() as usize),
            resources: request
                .execution_resources
                .map(|resources| Arc::as_ptr(resources) as usize),
        });
        Ok(Box::new(Noop))
    }
    fn nested_graph_policy(&self) -> NestedGraphPolicy {
        NestedGraphPolicy::PreserveForOwner
    }
    fn partition_preparation_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        vec![Box::new(RecordPhase("prepare", self.phases.clone()))]
    }
    fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        vec![Box::new(RecordPhase("compute", self.phases.clone()))]
    }
    fn allocate(&self, _: usize, _: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        Err(EpError::KernelFailed("unused test allocator".into()))
    }
    fn deallocate(&self, _: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
}
fn provider(
    cpu: Arc<dyn ExecutionProvider>,
    placement: crate::plugin_interop::PluginPlacement,
) -> PluginExecutionProvider {
    PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            "not-loaded-plugin.dylib".into(),
            None,
            "test",
            "test",
            Default::default(),
            placement,
        )
        .unwrap(),
        cpu,
    )
    .unwrap()
}
fn graph() -> (Graph, NodeId) {
    let mut graph = Graph::new();
    let x = graph.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([3]));
    let y = graph.create_named_value("y", DataType::Float32, nxrt_ir::static_shape([3]));
    graph.add_input(x);
    graph.add_output(y);
    let id = graph.insert_node(Node::new(
        NodeId(0),
        "FallbackBody",
        vec![Some(x), None],
        vec![y],
    ));
    (graph, id)
}

#[test]
fn source_region_adapter_keeps_adjacent_graph_claims_separate() {
    let (mut graph, first) = graph();
    let captured = graph.inputs()[0];
    let intermediate = graph.outputs()[0];
    let output = graph.create_named_value("last", DataType::Float32, nxrt_ir::static_shape([3]));
    let constant =
        graph.create_named_value("weight", DataType::Float32, nxrt_ir::static_shape([3]));
    graph.set_initializer(
        constant,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![3],
            vec![0; 12],
        ))),
    );
    let second = graph.insert_node(Node::new(
        NodeId(0),
        "FallbackBody",
        vec![Some(intermediate), None, Some(constant)],
        vec![output],
    ));
    let mut body = Graph::new();
    let capture = body.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([3]));
    let nested_output =
        body.create_named_value("nested", DataType::Float32, nxrt_ir::static_shape([3]));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(capture)],
        vec![nested_output],
    ));
    body.add_output(nested_output);
    graph.set_subgraph(second, "body", body);
    graph.set_outputs(vec![output]);

    let provider = Fallback::new(vec![first, second]);
    let resolver = nxrt_executor::WeightStoreInitializerResolver(nxrt_loader::WeightStore::new());
    let claims =
        nxrt_ep_api::SourceRegionClaim::query(provider.as_ref(), &graph, &resolver, None).unwrap();
    assert_eq!(claims.len(), 2);
    assert_eq!(claims[0].node_ids, [first]);
    assert_eq!(claims[0].input_values, graph.inputs());
    assert_eq!(claims[0].output_values, [intermediate]);
    assert_eq!(claims[1].node_ids, [second]);
    assert_eq!(claims[1].input_values, [intermediate, constant, captured]);
    assert_eq!(claims[1].output_values, [output]);
    assert!(provider.observed.lock().unwrap().is_none());
}

#[test]
fn plugin_leaf_placement_respects_the_cpu_fallback_contract() {
    let (mut graph, node) = graph();
    graph.set_opset_import("", 29);
    graph.node_mut(node).set_op_type("Relu");
    graph.set_node_inputs(node, vec![Some(graph.inputs()[0])]);
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let legacy = crate::session_build::auto_detect_cpu_ep().unwrap();
    let compiled = crate::session_build::compiled_host_fallback(
        &legacy,
        &Arc::new(nxrt_loader::WeightStore::new()),
        &limits,
    )
    .unwrap()
    .expect("the ordinary CPU context can fork a region compiler");
    let plan = |fallback| {
        crate::placement::PlacementPlanner::new(vec![
            crate::EpCandidate::from_provider(
                nxrt_ep_api::EpId(0),
                Arc::new(provider(
                    fallback,
                    crate::plugin_interop::PluginPlacement::AllowCpuFallback,
                )),
            ),
            crate::EpCandidate::from_provider(nxrt_ep_api::EpId(1), legacy.clone()),
        ])
        .plan(&graph, None, &limits)
        .unwrap()
    };

    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let selected = plan(compiled);
    assert_eq!(
        selected.heterogeneous.node_placement[&node],
        nxrt_ep_api::EpId(1)
    );
    assert_eq!(
        crate::placement::SCORED_SOURCE_LEAF_PROBES.get() - before,
        1
    );
    assert!(
        selected
            .summary()
            .contains("requires a closed source region")
    );

    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let selected = plan(legacy.clone());
    assert_eq!(
        crate::placement::SCORED_SOURCE_LEAF_PROBES.get() - before,
        2
    );
    assert!(
        !selected
            .summary()
            .contains("requires a closed source region")
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn host_plugin_executes_a_mixed_cover_with_a_region_only_cpu_fallback() {
    if !crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }
    let (_dir, path) = super::domain_tests::compile_device_fixture(
        "compiled-host-fallback",
        "plugin_device_profile.c",
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, rhs, sum, y] = ["x", "rhs", "sum", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, nxrt_ir::static_shape([2])));
    graph.set_inputs(vec![x, rhs]);
    graph.add_output(y);
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(rhs)],
        vec![sum],
    ));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(sum)], vec![y]));
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let cpu = crate::session_build::compiled_host_fallback(
        &crate::session_build::auto_detect_cpu_ep().unwrap(),
        &weights,
        &Default::default(),
    )
    .unwrap()
    .unwrap();
    let plugin = Arc::new(
        PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path,
                Some("host-add".into()),
                "fixture",
                "cpu",
                Default::default(),
                crate::plugin_interop::PluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu,
        )
        .unwrap(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_provider(plugin)
        .build()
        .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_ne!(plan.node_placement[&add], plan.node_placement[&neg]);
    let input = crate::Tensor::from_f32(&[2], &[-1., 2.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input), ("rhs", &input)]).unwrap()[0].to_vec_f32(),
        [2., -4.]
    );
}

#[test]
fn fallback_graph_claim_preserves_original_boundary_and_executor_scope() {
    let (graph, id) = graph();
    let cpu = Fallback::new(vec![id]);
    let wrapper = provider(
        cpu.clone(),
        crate::plugin_interop::PluginPlacement::AllowCpuFallback,
    );
    assert_eq!(wrapper.claim_graph(&graph).unwrap(), [id]);
    assert!(matches!(
        wrapper.nested_graph_policy(),
        NestedGraphPolicy::PreserveForOwner
    ));
    let node = graph.node(id);
    let shapes = vec![vec![3], vec![]];
    struct Resolver;
    impl nxrt_ir::graph_rewrite::InitializerResolver for Resolver {
        fn bytes<'a>(&'a self, _: &'a nxrt_ir::WeightRef) -> Option<&'a [u8]> {
            None
        }
    }
    let resolver = Resolver;
    let manager = nxrt_memory_governor::ProcessMemoryManager::new().unwrap();
    let resources = Arc::new(
        nxrt_ep_api::resources::ExecutionResources::new(
            nxrt_ep_api::resources::ResourceDomain::new(&manager),
            vec![],
        )
        .unwrap(),
    );
    let kernel = wrapper
        .get_graph_kernel(
            GraphKernelRequest {
                graph: &graph,
                node,
                inputs: node.inputs(),
                initializer_resolver: Some(&resolver),
                execution_resources: Some(&resources),
                scope: GraphKernelScope::Executor {
                    provider: ExecutorArtifactProviderId::from_raw(11),
                    executor: ExecutorInstanceId::from_raw(22),
                    generation: ExecutorArtifactGeneration::from_raw(33),
                },
            },
            &shapes,
            29,
        )
        .unwrap();
    kernel.execute(&[], &mut []).unwrap();
    let seen = cpu.observed.lock().unwrap();
    let seen = seen.as_ref().unwrap();
    assert_eq!(seen.graph, std::ptr::from_ref(&graph) as usize);
    assert_eq!(seen.node, std::ptr::from_ref(node) as usize);
    assert_eq!(seen.inputs, node.inputs());
    assert_eq!(seen.shapes, shapes);
    assert_eq!(seen.opset, 29);
    assert_eq!(seen.scope, (11, 22, 33));
    assert_eq!(seen.resolver, Some(std::ptr::from_ref(&resolver) as usize));
    assert_eq!(seen.resources, Some(Arc::as_ptr(&resources) as usize));
}

#[test]
fn fallback_graph_claim_rejects_duplicates_missing_and_plugin_owned_nodes() {
    let (mut graph, id) = graph();
    let cpu = Fallback::new(vec![id, id]);
    let wrapper = provider(
        cpu.clone(),
        crate::plugin_interop::PluginPlacement::AllowCpuFallback,
    );
    assert!(
        wrapper
            .claim_graph(&graph)
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    *cpu.claims.lock().unwrap() = vec![NodeId(1_000_000)];
    assert!(
        wrapper
            .claim_graph(&graph)
            .unwrap_err()
            .to_string()
            .contains("missing graph node")
    );
    graph.node_mut(id).set_domain(PLUGIN_FUSED_DOMAIN);
    graph.node_mut(id).set_op_type(PLUGIN_FUSED_OP);
    *cpu.claims.lock().unwrap() = vec![id];
    assert!(
        wrapper
            .claim_graph(&graph)
            .unwrap_err()
            .to_string()
            .contains("preserve plugin artifact ownership")
    );
}

#[test]
fn fallback_passes_run_once_on_each_side_of_plugin_partition() {
    let cpu = Fallback::new(vec![]);
    let wrapper = provider(
        cpu.clone(),
        crate::plugin_interop::PluginPlacement::AllowCpuFallback,
    );
    assert!(wrapper.partition_preparation_passes().is_empty());
    let passes = wrapper.custom_passes();
    assert_eq!(
        passes.iter().map(|p| p.name()).collect::<Vec<_>>(),
        ["prepare", "plugin_ep_fusion", "compute"]
    );
    let mut graph = Graph::new();
    for pass in [&passes[0], &passes[2]] {
        pass.run(&mut graph, &PassContext::new()).unwrap();
    }
    assert_eq!(*cpu.phases.lock().unwrap(), ["prepare", "compute"]);
    let strict = provider(cpu, crate::plugin_interop::PluginPlacement::Exclusive);
    assert_eq!(
        strict
            .custom_passes()
            .iter()
            .map(|p| p.name())
            .collect::<Vec<_>>(),
        ["plugin_ep_fusion"]
    );
}

#[test]
fn strict_plugin_never_claims_or_compiles_fallback_graph_nodes() {
    let (graph, id) = graph();
    let cpu = Fallback::new(vec![id]);
    let wrapper = provider(
        cpu.clone(),
        crate::plugin_interop::PluginPlacement::Exclusive,
    );
    assert!(wrapper.claim_graph(&graph).unwrap().is_empty());
    let node = graph.node(id);
    let error = wrapper
        .get_graph_kernel(
            GraphKernelRequest {
                graph: &graph,
                node,
                inputs: node.inputs(),
                initializer_resolver: None,
                execution_resources: None,
                scope: GraphKernelScope::Unscoped,
            },
            &[],
            29,
        )
        .err()
        .unwrap();
    assert!(error.to_string().contains("CPU fallback is disabled"));
    assert!(cpu.observed.lock().unwrap().is_none());
}

#[test]
fn partition_diagnostics_require_an_actual_compiled_runtime_artifact() {
    let (mut graph, id) = graph();
    assert!(crate::plugin_interop::plugin_shape_graph(graph.node(id)).is_none());
    let mut node = graph.node_mut(id);
    node.set_op_type(PLUGIN_FUSED_OP);
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    node.attributes_mut().insert(
        "shape_graph".into(),
        nxrt_ir::Attribute::String(b"model-authored".to_vec()),
    );
    // Neither model attributes nor an arbitrary retained Graph can impersonate
    // the private artifact installed by actual plugin compilation.
    node.set_runtime_artifact(Arc::new(Graph::new()));
    assert!(crate::plugin_interop::plugin_shape_graph(&node).is_none());
}
