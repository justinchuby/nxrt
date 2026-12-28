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
    let (scope, count) =
        count_host_allocations(|| NodeStateScope::for_executor(&graph, &provider, |_| false));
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

#[test]
fn container_predictions_need_no_state_scope_and_do_not_hide_mutable_nodes() {
    let mut graph = classifier();
    graph.set_opset_import("ai.onnx.ml", 5);
    let scores = graph.outputs()[0];
    let score_node = graph.value(scores).producer().unwrap();
    let maps = graph.create_named_value("predictions", DataType::Undefined, vec![]);
    let mut zip = Node::new(NodeId(0), "ZipMap", vec![Some(scores)], vec![maps]);
    zip.set_domain("ai.onnx.ml");
    zip.attributes.insert(
        "classlabels_int64s".into(),
        nxrt_ir::Attribute::Ints(vec![1, 2]),
    );
    graph.insert_node(zip);
    graph.add_output(maps);

    let cpu = auto_detect_cpu_ep().unwrap();
    let (scope, count) =
        count_host_allocations(|| NodeStateScope::for_executor(&graph, &cpu, |_| false));
    assert!(scope.is_none());
    assert_eq!(count, 0);
    let mut executor = build_main_exec(graph.clone());
    let x = Tensor::from_f32(&[1, 2], &[1., -1.]).unwrap();
    let w = Tensor::from_f32(&[2, 2], &[1., 0., 0., 1.]).unwrap();
    let outputs = executor.run_outputs(&[("x", &x), ("w", &w)]).unwrap();
    let predictions = outputs[1].as_map_sequence().unwrap();
    assert_eq!(
        predictions.values_at(0).unwrap(),
        outputs[0].as_tensor().unwrap().to_vec_f32()
    );
    assert!(executor.node_state_scope().is_none());
    assert!(executor.cache.node_run_states.is_none());

    graph.node_mut(score_node).set_op_type("RandomUniformLike");
    let scope = NodeStateScope::for_executor(&graph, &cpu, |_| false).unwrap();
    scope.ensure_inventory(false).unwrap();
    assert!(scope.ensure_inventory(true).is_err());
    graph.remove_opset_import("ai.onnx.ml");
    let incomplete = NodeStateScope::for_executor(&graph, &cpu, |_| false).unwrap();
    assert!(incomplete.ensure_inventory(false).is_err());
}

fn stream() -> Arc<dyn nxrt_ep_api::NodeRunState> {
    Arc::from(nxrt_ep_api::random::Generator::initial_node_run_state())
}

#[test]
fn stateless_is_distinct_from_unknown_and_nested() {
    let graph = classifier();
    let cpu = auto_detect_cpu_ep().unwrap();
    let scope = NodeStateScope::for_executor(&graph, &cpu, |_| false);
    let id = graph.nodes().keys().next().unwrap();
    let registry = scope.as_ref().map(|s| s.registry().as_ref());
    let error = NodeRunStateRegistry::bind(registry, id, stream())
        .err()
        .unwrap();
    assert!(error.to_string().contains("declared stateless"), "{error}");

    let unknown: Arc<dyn ExecutionProvider> = Arc::new(DeferredValidationEp::new());
    let scope = NodeStateScope::for_executor(&graph, &unknown, |_| false).unwrap();
    assert!(scope.ensure_inventory(false).is_err());
    let registry = Some(scope.registry().as_ref());
    let first = NodeRunStateRegistry::bind(registry, id, stream()).unwrap();
    let second = NodeRunStateRegistry::bind(registry, id, stream()).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert!(NodeRunStateRegistry::bind(registry, NodeId(999), stream()).is_err());
    assert!(scope.ensure_inventory(false).is_err());

    let parent =
        NodeStateScope::for_executor(&inplace_capture_if_graph(), &cpu, |_| false).unwrap();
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
        let ((), allocations) = count_host_allocations(|| {
            executor
                .visit_node_execution_states(&mut |path, codec| {
                    assert_eq!(path.node, id);
                    assert!(std::ptr::addr_eq(codec, retained.as_ref()));
                    visited += 1;
                    Ok(())
                })
                .unwrap()
        });
        assert_eq!(allocations, 0);
        assert_eq!(visited, 1);
    }
}

#[test]
fn region_state_inventory_rejects_late_initial_failure_before_first_visitor() {
    let mut graph = classifier();
    let first = graph.nodes().keys().last().unwrap();
    graph.node_mut(first).set_op_type("RandomUniformLike");
    let mut executor = build_main_exec(graph.clone());
    // Simulate losing the second logical state owner during preparation.
    // The first node is still valid and could otherwise be published early.
    let x = graph.outputs()[0];
    let y = graph.create_named_value("second", DataType::Float32, graph.value(x).shape().to_vec());
    graph.insert_node(Node::new(
        NodeId(0),
        "RandomUniformLike",
        vec![Some(x)],
        vec![y],
    ));
    executor.node_state_scope = Some(NodeStateScope::root(&graph, auto_detect_cpu_ep().unwrap()));
    let error = executor
        .visit_initial_node_execution_states(&mut |_, _| panic!("partial initial inventory"))
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("missing from its original graph"),
        "{error}"
    );
}

#[test]
fn region_state_inventory_rejects_duplicate_paths_before_first_visitor() {
    let mut graph = classifier();
    let id = graph.nodes().keys().last().unwrap();
    graph.node_mut(id).set_op_type("RandomUniformLike");
    let mut first = build_main_exec(graph.clone());
    let mut second = build_main_exec(graph);
    let mut states = crate::RegionNodeStates::default();
    for exec in [&mut first, &mut second] {
        states = states
            .with_mapped(crate::RegionStateAccess::Live(exec), |_, _| Ok(NodeId(9)))
            .unwrap();
    }
    let error = states
        .visit(&mut |_, _| panic!("ambiguous inventory"))
        .unwrap_err();
    assert!(error.to_string().contains("root/node#9"), "{error}");
}

#[test]
fn region_state_inventory_keeps_lexical_owners_and_releases_on_unwind() {
    let mut graph = inplace_capture_if_graph();
    for branch in ["else_branch", "then_branch"] {
        let mut body = identity_capture_body();
        body.node_mut(NodeId(0)).set_op_type("RandomUniformLike");
        graph.set_subgraph(NodeId(2), branch, body);
    }
    let mut executor = build_main_exec(graph);
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = executor.visit_node_execution_states(&mut |_, _| panic!("injected visitor panic"));
    }));
    assert!(unwind.is_err());
    let mut live = Vec::new();
    executor
        .visit_node_execution_states(&mut |path, _| {
            live.push(path.clone());
            Ok(())
        })
        .unwrap();
    let mut initial = Vec::new();
    executor
        .visit_initial_node_execution_states(&mut |path, _| {
            initial.push(path.clone());
            Ok(())
        })
        .unwrap();
    assert_eq!(live, initial);
    assert_eq!(live.len(), 2);
    for (path, branch) in live.iter().zip(["else_branch", "then_branch"]) {
        assert_eq!(path.node, NodeId(0));
        assert_eq!(path.graphs.len(), 1);
        assert_eq!(path.graphs[0].owner, NodeId(2));
        assert_eq!(path.graphs[0].attribute, branch.into());
    }
    let error = crate::RegionNodeStates::default()
        .with_mapped(crate::RegionStateAccess::Live(&mut executor), |id, _| {
            Ok(id)
        })
        .err()
        .expect("root remapping cannot certify a private branch");
    assert!(error.to_string().contains("implicit node state"), "{error}");
}
