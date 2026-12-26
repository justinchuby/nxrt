//! Only measure semantic-state admission. Weight and activation storage are
//! legitimate classifier costs and live outside this interval.
use super::*;

fn classifier() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let rows = nxrt_ir::Dim::Symbolic(graph.intern_symbol("batch"));
    let x = graph.create_named_value("x", DataType::Float32, vec![rows, 2.into()]);
    let w = graph.create_named_value("w", DataType::Float32, static_shape([2, 2]));
    let logits = graph.create_named_value("logits", DataType::Float32, vec![rows, 2.into()]);
    let scores = graph.create_named_value("scores", DataType::Float32, vec![rows, 2.into()]);
    graph.set_inputs(vec![x, w]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Gemm",
        vec![Some(x), Some(w)],
        vec![logits],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Softmax",
        vec![Some(logits)],
        vec![scores],
    ));
    graph.add_output(scores);
    graph
}

#[test]
fn classifier_state_admission_and_inventory_allocate_nothing() {
    let graph = classifier();
    let provider = auto_detect_cpu_ep().unwrap();
    let (scope, count) = count_host_allocations(|| NodeStateScope::for_executor(&graph, &provider));
    assert!(scope.is_none());
    assert_eq!(
        count,
        0,
        "inventory allocated {:?}",
        HOST_ALLOCATION_SIZES.with(Cell::get)
    );
    let mut executor = build_main_exec(graph);
    let w = Tensor::from_f32(&[2, 2], &[1., 0., 0., 1.]).unwrap();
    for batch in [1, 3, 1] {
        let x = Tensor::from_f32(&[batch, 2], &[1., -1.].repeat(batch)).unwrap();
        let outputs = executor.run(&[("x", &x), ("w", &w)]).unwrap();
        assert_eq!(outputs[0].shape, [batch, 2]);
        for row in outputs[0].to_vec_f32().chunks_exact(2) {
            assert!((row[0] - 0.880797).abs() < 1e-5 && (row[1] - 0.119203).abs() < 1e-5);
        }
        assert!(executor.node_state_scope().is_none());
        assert!(executor.cache.node_run_states.is_none());
        let (_, count) = count_host_allocations(|| {
            executor.require_stateless_inventory().unwrap();
            executor
                .visit_initial_node_execution_states(&mut |_, _| panic!("unexpected initial state"))
                .unwrap();
            executor
                .visit_node_execution_states(&mut |_, _| panic!("unexpected live state"))
                .unwrap();
        });
        assert_eq!(count, 0);
    }
}

fn stream() -> Arc<dyn nxrt_ep_api::NodeRunState> {
    Arc::from(nxrt_ep_api::random::Generator::initial_node_run_state())
}

#[test]
fn stateless_is_distinct_from_unknown_and_nested() {
    let graph = classifier();
    let cpu = auto_detect_cpu_ep().unwrap();
    let scope = NodeStateScope::for_executor(&graph, &cpu);
    let id = graph.nodes().keys().next().unwrap();
    let registry = scope.as_ref().map(|s| s.registry().as_ref());
    let error = NodeRunStateRegistry::bind(registry, id, stream())
        .err()
        .unwrap();
    assert!(error.to_string().contains("declared stateless"), "{error}");

    let unknown: Arc<dyn ExecutionProvider> = Arc::new(DeferredValidationEp::new());
    let scope = NodeStateScope::for_executor(&graph, &unknown).unwrap();
    assert!(scope.ensure_inventory(false).is_err());
    let registry = Some(scope.registry().as_ref());
    let first = NodeRunStateRegistry::bind(registry, id, stream()).unwrap();
    let second = NodeRunStateRegistry::bind(registry, id, stream()).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert!(NodeRunStateRegistry::bind(registry, NodeId(999), stream()).is_err());
    assert!(scope.ensure_inventory(false).is_err());

    let parent = NodeStateScope::for_executor(&inplace_capture_if_graph(), &cpu).unwrap();
    parent.ensure_inventory(true).unwrap();
    assert!(
        NodeRunStateRegistry::bind(Some(parent.registry().as_ref()), NodeId(0), stream()).is_err()
    );
}

#[test]
fn one_random_node_retains_its_codec_across_shape_changes() {
    let mut graph = classifier();
    let id = graph.nodes().keys().last().unwrap();
    graph.node_mut(id).set_op_type("RandomUniformLike");
    let mut executor = build_main_exec(graph);
    assert!(executor.require_stateless_inventory().is_err());
    let registry = executor.cache.node_run_states.as_ref().unwrap().clone();
    let retained = NodeRunStateRegistry::bind(Some(&registry), id, stream()).unwrap();
    assert!(NodeRunStateRegistry::bind(Some(&registry), NodeId(0), stream()).is_err());
    let w = Tensor::from_f32(&[2, 2], &[1., 0., 0., 1.]).unwrap();
    for batch in [1, 3, 1] {
        let x = Tensor::from_f32(&[batch, 2], &[1., -1.].repeat(batch)).unwrap();
        executor.run(&[("x", &x), ("w", &w)]).unwrap();
        let mut visited = 0;
        executor
            .visit_node_execution_states(&mut |path, codec| {
                assert_eq!(path.node, id);
                assert!(std::ptr::addr_eq(codec, retained.as_ref()));
                visited += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(visited, 1);
    }
}
