use super::*;
use nxrt_ep_api::{GraphKernelCompiler, GraphKernelRequest};
use nxrt_ir::{Graph, NodeId};
use std::sync::Arc;

struct ProbeCompiler;
impl GraphKernelCompiler for ProbeCompiler {
    fn claim_graph(&self, graph: &Graph, leaf: &dyn ExecutionProvider) -> Result<Vec<NodeId>> {
        assert!(
            leaf.claim_graph(graph)?.is_empty(),
            "leaf query cannot recurse into this compiler"
        );
        Ok(graph.nodes().keys().collect())
    }
    fn compile(
        &self,
        _: GraphKernelRequest<'_>,
        leaf: Arc<dyn ExecutionProvider>,
        _: &[Vec<usize>],
        _: u64,
    ) -> Result<Box<dyn Kernel>> {
        assert!(leaf.claim_graph(&Graph::new())?.is_empty());
        Err(EpError::KernelFailed(
            "probe compiler deliberately stops before executing".into(),
        ))
    }
}

#[test]
fn expert_placement_forks_preserve_one_context_and_do_not_initialize_workspace() {
    let root = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_graph_compiler(Arc::new(ProbeCompiler));
    let target =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    let configured = root
        .fork_with_expert_body_provider(
            target,
            vec![1],
            nxrt_ep_api::ExpertPlacementPolicy::StaticEligible,
        )
        .unwrap();
    let leaf = configured.fork_for_native_execution().unwrap();
    assert!(root.expert_target.is_none());
    assert!(Arc::ptr_eq(&root.context, &configured.context));
    assert!(Arc::ptr_eq(&root.context, &leaf.context));
    assert!(Arc::ptr_eq(
        root.graph_compiler.as_ref().unwrap(),
        configured.graph_compiler.as_ref().unwrap()
    ));
    assert!(leaf.graph_compiler.is_none());
    assert!(Arc::ptr_eq(
        configured.expert_target.as_ref().unwrap(),
        leaf.expert_target.as_ref().unwrap()
    ));
    assert!(
        root.context.local_workspace.get().is_none(),
        "placement configuration cannot create an execution lane or resource grant"
    );
}

#[test]
fn graph_leaf_forks_share_the_registry_allocator_and_single_lazy_workspace() {
    let root = CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap();
    assert!(root.context.local_workspace.get().is_none());
    let first = root.fork_for_native_execution().unwrap();
    let second = root.fork_for_native_execution().unwrap();
    assert!(Arc::ptr_eq(&root.context, &first.context));
    assert!(Arc::ptr_eq(&root.context, &second.context));
    assert!(Arc::ptr_eq(&root.context.memory, &first.context.memory));
    assert!(std::ptr::eq(
        root.registry().unwrap(),
        second.registry().unwrap()
    ));
    assert!(first.context.local_workspace.get().is_none());
    assert!(std::ptr::eq(
        first.workspace_pool().unwrap(),
        second.workspace_pool().unwrap()
    ));
    assert!(std::ptr::eq(
        root.workspace_pool().unwrap(),
        first.workspace_pool().unwrap()
    ));
    let weak = Arc::downgrade(&root.context);
    drop(root);
    let buffer = first.allocate(32, 64).unwrap();
    second.deallocate(buffer).unwrap();
    drop(first);
    assert!(weak.upgrade().is_some());
    drop(second);
    assert!(weak.upgrade().is_none(), "last leaf releases the context");
}

#[test]
fn fork_requires_initialization_and_rejects_allocator_splitting() {
    let root = CpuExecutionProvider::new().unwrap();
    let error = root.fork_for_native_execution().unwrap_err().to_string();
    assert!(error.contains("initialize the provider"), "{error}");
    let mut root = root;
    root.initialize(&Default::default()).unwrap();
    let leaf = root.fork_for_native_execution().unwrap();
    let error = root
        .with_memory(default_cpu_memory())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("already shared") && error.contains("before publishing"),
        "{error}"
    );
    let buffer = leaf.allocate(8, 64).unwrap();
    leaf.deallocate(buffer).unwrap();
}

#[test]
fn discovery_and_compilation_receive_hook_free_leaf_contexts() {
    let mut root = CpuExecutionProvider::new()
        .unwrap()
        .with_graph_compiler(Arc::new(ProbeCompiler));
    root.initialize(&Default::default()).unwrap();
    let mut graph = Graph::new();
    let id = graph.insert_node(Node::new(NodeId(0), "If", vec![], vec![]));
    assert_eq!(root.claim_graph(&graph).unwrap(), [id]);
    let leaf = root.fork_for_native_execution().unwrap();
    assert!(leaf.claim_graph(&graph).unwrap().is_empty());
    let error = match root.get_graph_kernel(
        GraphKernelRequest {
            initializer_resolver: None,
            execution_resources: None,
            scope: nxrt_ep_api::GraphKernelScope::Unscoped,
            graph: &graph,
            node: graph.node(id),
            inputs: &[],
        },
        &[],
        24,
    ) {
        Ok(_) => panic!("probe must reach its deliberate error"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("probe compiler deliberately"), "{error}");
}
