use super::*;

fn projection(rows: usize, escape: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let mut value = |name: &str, shape: &[usize]| {
        graph.create_named_value(name, DataType::Float32, static_shape(shape.iter().copied()))
    };
    let x = value("x", &[64, rows]);
    let xt = value("xt", &[rows, 64]);
    let w = value("w", &[64, 256]);
    let b = value("b", &[256]);
    let mm = value("mm", &[rows, 256]);
    let sum = value("sum", &[rows, 256]);
    let hidden = value("hidden", &[rows, 256]);
    let y = value("y", &[rows, 256]);
    for id in [x, w, b] {
        graph.add_input(id);
    }
    for (op, inputs, out) in [
        ("Transpose", vec![Some(x)], xt),
        ("MatMul", vec![Some(xt), Some(w)], mm),
        ("Add", vec![Some(mm), Some(b)], sum),
        ("Relu", vec![Some(sum)], hidden),
        ("Neg", vec![Some(hidden)], y),
    ] {
        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![out]));
    }
    graph.add_output(y);
    if escape {
        graph.add_output(sum);
    }
    graph
}

#[test]
fn projection_cover_keeps_the_selected_owner_across_replay() {
    for (rows, escape) in [(1, false), (16, false), (16, true)] {
        let graph = projection(rows, escape);
        let ids = graph.topological_order().unwrap();
        let weights = weights();
        let limits = OnnxLoadLimits::default();
        let compiled = Arc::new(AtomicUsize::new(0));
        let fail = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let tail = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op: "Neg",
                    requires_retained: false,
                    compiled: compiled.clone(),
                    fail_compile: fail.clone(),
                    work_requests: None,
                })),
        );
        let first = cpu_slot(0).provider;
        let second = cpu_slot(1).provider;
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(first.clone())
                    .then(second.clone())
                    .then(tail.clone()),
            )
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([ids[4]].into()), EpId(2)),
            )
            .build();
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(result.is_err());
            assert_eq!(compiled.load(Ordering::SeqCst), 0);
            continue;
        }
        let mut session = result.unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        for id in &ids[..4] {
            assert_eq!(plan.node_placement[id], EpId(0));
        }
        assert_eq!(plan.node_placement[&ids[4]], EpId(2));
        assert_eq!(compiled.load(Ordering::SeqCst), 1);
        let ops: Vec<_> = session
            .exec
            .native_regions()
            .flat_map(|exec| {
                exec.graph()
                    .nodes()
                    .values()
                    .map(|node| node.op_type.as_str())
            })
            .collect();
        assert!(ops.contains(&"Transpose"), "{ops:?}");
        assert_eq!(ops.contains(&"FusedGemm"), !escape, "{ops:?}");
        if escape {
            assert!(ops.contains(&"Relu"), "{ops:?}");
        }
        // Same numeric IDs and shapes, different liveness at the Add output.
        let planner = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), first),
            EpCandidate::from_provider(EpId(2), tail.clone()),
        ]);
        planner.lowered_cover_cost(&graph, plan).unwrap();
        let rewritten = projection(rows, !escape);
        assert_eq!(rewritten.topological_order().unwrap(), ids);
        let mut stale = plan.clone();
        stale.legalized_graph = Some(Arc::new(rewritten));
        let err = planner.lowered_cover_cost(&graph, &stale).unwrap_err();
        assert!(err.to_string().contains("discovery source"), "{err}");

        let replacement = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), second),
            EpCandidate::from_provider(EpId(2), tail),
        ]);
        let err = replacement.lowered_cover_cost(&graph, plan).unwrap_err();
        assert!(
            err.to_string().contains("lost its original registration"),
            "{err}"
        );
        // Failure after acceptance is not a capability decline. Neither
        // alternate CPU may silently take over this pinned region.
        fail.store(true, Ordering::SeqCst);
        let error = session
            .exec
            .verify_sibling(Default::default(), None)
            .err()
            .expect("compiler failure must surface");
        assert!(error.to_string().contains("its compiler failed"), "{error}");
        assert_eq!(compiled.load(Ordering::SeqCst), 2);
        fail.store(false, Ordering::SeqCst);
        let mut sibling = session
            .exec
            .verify_sibling(Default::default(), None)
            .unwrap();
        // The custom tail compiles once for each owner. Replays must not
        // compile again, including after rejecting an incompatible feed.
        assert_eq!(compiled.load(Ordering::SeqCst), 3);
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let run = |exec: &mut SessionPlan, sign: f32| {
                start.wait();
                replay(exec, rows, escape, sign);
            };
            scope.spawn(move || run(&mut sibling, -1.));
            run(&mut session.exec, 1.);
        });
        assert_eq!(compiled.load(Ordering::SeqCst), 3);
    }
}

fn replay(exec: &mut SessionPlan, rows: usize, escape: bool, sign: f32) {
    let w = Tensor::from_f32(&[64, 256], &vec![0.125; 64 * 256]).unwrap();
    let b = Tensor::from_f32(
        &[256],
        &(0..256)
            .map(|i| if i % 2 == 0 { 1. } else { -128. })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    for step in 0..3 {
        if step == 1 {
            let wrong = Tensor::from_f32(&[1, 64, rows], &vec![0.; 64 * rows]).unwrap();
            assert!(exec.run(&[("x", &wrong), ("w", &w), ("b", &b)]).is_err());
        }
        let x = Tensor::from_f32(
            &[64, rows],
            &(0..64 * rows)
                .map(|i| sign * ((i % rows + step) as f32))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let out = exec.run(&[("x", &x), ("w", &w), ("b", &b)]).unwrap();
        let raw: Vec<_> = (0..rows * 256)
            .map(|i| sign * 8. * ((i / 256 + step) as f32) + if i % 2 == 0 { 1. } else { -128. })
            .collect();
        assert_eq!(
            out[0].to_vec_f32(),
            raw.iter().map(|v| -v.max(0.)).collect::<Vec<_>>()
        );
        if escape {
            assert_eq!(out[1].to_vec_f32(), raw);
        }
    }
}
