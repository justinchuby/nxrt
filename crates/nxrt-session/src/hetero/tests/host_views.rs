use super::*;

#[test]
fn a_private_view_uses_the_region_executor_without_escaping_its_binding() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let transposed =
        graph.create_named_value("transposed", DataType::Float32, static_shape([3, 2]));
    let negated = graph.create_named_value("negated", DataType::Float32, static_shape([3, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 2]));
    graph.add_input(x);
    graph.add_output(y);
    for (op, input, output) in [
        ("Transpose", x, transposed),
        ("Neg", transposed, negated),
        ("Relu", negated, y),
    ] {
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
    }
    let providers = [accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].outputs, [negated]);
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    for values in [[-1., 2., 3., -4., 5., -6.], [7., -8., -9., 10., -11., 12.]] {
        let input = Tensor::from_f32(&[2, 3], &values).unwrap();
        let feeds = [("x", &input)];
        assert_byte_identical(&executor.run(&feeds).unwrap(), &reference(&graph, &feeds));
    }
    graph.add_output(transposed);
    let plan = super::plan(&graph, &providers, &limits).unwrap();
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .err()
    .expect("an escaping view requires a materializing kernel");
    assert!(error.to_string().contains("aliased/view output"), "{error}");
}

#[test]
fn expand_materializes_independent_region_outputs() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let shape = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
    graph.set_initializer(shape, inline_i64(&[2], &[3, 2]));
    let expanded = graph.create_named_value("expanded", DataType::Float32, static_shape([3, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 2]));
    graph.add_input(x);
    graph.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(x), Some(shape)],
        vec![expanded],
    ));
    graph.insert_node(Node::new(NodeId(1), "Relu", vec![Some(expanded)], vec![y]));
    graph.add_output(y);
    let providers = [accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].outputs, [expanded]);
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    for values in [[-1., 2.], [3., -4.]] {
        let input = Tensor::from_f32(&[2], &values).unwrap();
        let out = executor.run(&[("x", &input)]).unwrap();
        assert_eq!(out[0].to_vec_f32(), values.map(|x| x.max(0.)).repeat(3));
    }
}

#[test]
fn view_producing_kernel_is_rejected_before_partition_execution() {
    let graph = build_chain(&["Transpose"]);
    let providers = vec![cpu_slot(0)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("view-producing boundary must fail closed")
    .to_string();
    assert!(error.contains("Transpose"), "{error}");
    assert!(error.contains("aliased/view output"), "{error}");
}

#[test]
fn transpose_packed_cpu_is_admitted_by_heterogeneous_preflight() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 25);
    let x = graph.create_named_value("x", DataType::Uint2, static_shape([3, 5]));
    let y = graph.create_named_value("y", DataType::Uint2, static_shape([5, 3]));
    graph.add_input(x);
    graph.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![y]));
    graph.add_output(y);
    let providers = vec![cpu_slot(0)];
    let packed = Tensor::from_raw(DataType::Uint2, vec![3, 5], &[0xac, 0xc1, 0x1a, 0xec]).unwrap();
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let outputs = plan
        .into_session(&graph, &weights(), &providers, &OnnxLoadLimits::default())
        .and_then(|mut session| session.run(&[("x", &packed)]))
        .unwrap();
    assert_eq!(outputs[0].as_bytes(), &[0xd0, 0xe0, 0xe8, 0x29]);
}

#[test]
fn host_kernel_sized_unique_is_rejected_before_partition_execution() {
    let graph = unique_chain_graph();
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(
        plan.node_placement
            .values()
            .copied()
            .collect::<HashSet<_>>(),
        HashSet::from([EpId(0), EpId(1)])
    );
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("declared static shape must not admit runtime-sized Unique")
    .to_string();
    assert!(error.contains("ai.onnx::Unique@17"), "{error}");
    assert!(error.contains("cpu_ep"), "{error}");
    assert!(error.contains("HostOwned"), "{error}");
    assert!(error.contains("runtime cardinality may differ"), "{error}");
}

#[cfg(feature = "cuda")]
#[test]
fn real_cuda_device_workspace_unique_hits_the_generic_gate() {
    let Ok(mut cuda) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
        eprintln!("skipping heterogeneous CUDA Unique gate: CUDA runtime unavailable");
        return;
    };
    ExecutionProvider::initialize(&mut cuda, &EpConfig::default()).unwrap();
    let graph = unique_chain_graph();
    let providers = vec![
        accel_slot(0, vec!["Relu", "Neg"]),
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(cuda),
        },
    ];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("real CUDA Unique must hit the kernel-sized output gate")
    .to_string();
    assert!(error.contains("ai.onnx::Unique@17"), "{error}");
    assert!(error.contains("cuda_ep"), "{error}");
    assert!(error.contains("DeviceWorkspace"), "{error}");
}

#[test]
fn host_kernel_sized_nms_is_rejected_despite_static_declared_output() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let boxes = graph.create_named_value("boxes", DataType::Float32, static_shape([1, 3, 4]));
    graph.add_input(boxes);
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([1, 1, 3]));
    graph.add_input(scores);
    let relu_scores =
        graph.create_named_value("relu_scores", DataType::Float32, static_shape([1, 1, 3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(scores)],
        vec![relu_scores],
    ));
    let limit = graph.create_named_value("limit", DataType::Int64, static_shape([]));
    graph.set_initializer(limit, inline_i64(&[], &[1]));
    let selected = graph.create_named_value("selected", DataType::Int64, static_shape([3, 3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "NonMaxSuppression",
        vec![Some(boxes), Some(relu_scores), Some(limit)],
        vec![selected],
    ));
    graph.add_output(selected);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let error = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("declared [3,3] must not preallocate a data-dependent NMS output")
    .to_string();
    assert!(error.contains("ai.onnx::NonMaxSuppression@17"), "{error}");
    assert!(error.contains("cpu_ep"), "{error}");
    assert!(error.contains("HostOwned"), "{error}");
}

#[test]
fn device_workspace_kernel_sized_policy_hits_the_same_capability_gate() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("test.dynamic", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let dynamic = graph.create_named_value("dynamic", DataType::Float32, static_shape([4]));
    let mut node = Node::new(NodeId(0), "RuntimeSized", vec![Some(x)], vec![dynamic]);
    node.set_domain("test.dynamic");
    graph.insert_node(node);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(dynamic)],
        vec![output],
    ));
    graph.add_output(output);

    let providers = vec![accel_slot(0, vec!["Relu"]), device_sized_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    let weights = weights();
    let fallback = cpu_slot(2).provider;
    let builder = || RegionPlanBuilder {
        weights: &weights,
        providers: &providers,
        memory_owner: &providers[0].provider,
        execution_resources: None,
        log_growing_symbols: false,
        preparation: crate::PreparationOptions::Fixed,
        limits: &limits,
        shared_weights: None,
    };
    // Candidate status is independent of who supplies the leaf fallback.
    for owner in [None, Some(&fallback)] {
        assert!(
            builder()
                .try_candidate(plan.clone(), &graph, owner)
                .unwrap()
                .is_none()
        );
    }
    let error = builder()
        .build(plan, &graph)
        .err()
        .expect("device-workspace runtime cardinality must fail the generic kernel gate")
        .to_string();
    assert!(error.contains("test.dynamic::RuntimeSized@1"), "{error}");
    assert!(error.contains("accel_ep"), "{error}");
    assert!(error.contains("DeviceWorkspace"), "{error}");
}

#[test]
fn placement_summary_names_the_fallback_op() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let summary = placement_summary(&plan, &graph, &providers);
    assert!(
        summary.contains("Abs"),
        "summary should name Abs: {summary}"
    );
    assert!(
        summary.contains("transfer"),
        "summary should report transfers: {summary}"
    );
}

#[test]
fn guard_disabled_is_a_noop() {
    // With the opt-in flag off, even a genuinely mixed graph is a no-op: the
    // caller's whole-session fallback proceeds unchanged (byte-identical).
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    guard_heterogeneous_fallback(&graph, &providers, false, &OnnxLoadLimits::default()).unwrap();
}

#[test]
fn guard_enabled_homogeneous_is_ok() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    guard_heterogeneous_fallback(&graph, &providers, true, &OnnxLoadLimits::default()).unwrap();
}

#[test]
fn guard_enabled_mixed_fails_closed() {
    // With the flag on and a genuine split, fail closed with an actionable
    // error naming the fallback op instead of silently dropping the session.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let err = guard_heterogeneous_fallback(&graph, &providers, true, &OnnxLoadLimits::default())
        .unwrap_err();
    assert!(matches!(
        err,
        SessionError::HeterogeneousExecutionUnsupported { .. }
    ));
    let msg = err.to_string();
    assert!(
        msg.contains("Abs"),
        "error should name the fallback op: {msg}"
    );
    assert!(
        msg.contains("whole-provider fallback") && msg.contains("NXRT_HETERO=0"),
        "error should explain how to allow the fallback: {msg}"
    );
}

#[test]
fn session_lanes_validate_and_rebind_without_device_resources_on_host() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let cpu = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    assert!(cpu.heterogeneous_plan().is_none());
    let mixed = crate::InferenceSession::from_region_plan(
        crate::session_build::build_with_heterogeneous_enabled(
            graph,
            weights(),
            accel_slot(0, vec!["Relu", "Neg"]).provider,
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap(),
    );
    assert_eq!(mixed.heterogeneous_plan().unwrap().partitions.len(), 3);
    for mut session in [cpu, mixed] {
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        let expected = session.run(&[("x", &input)]).unwrap();
        {
            let mut lane = session.execution_lane();
            assert!(matches!(
                lane.enable_fixed_sequence_capture(),
                Err(SessionError::HeterogeneousExecutionUnsupported { .. })
            ));
            assert!(lane.run(&[]).is_err());
            assert_byte_identical(&lane.run(&[("x", &input)]).unwrap(), &expected);
            let changed = Tensor::from_f32(&[4], &[7., -5., 3., 0.]).unwrap();
            let outputs = lane
                .run_host_inputs(&[("x", changed.borrow_host().unwrap())])
                .unwrap();
            assert_eq!(outputs[0].to_vec_f32(), [-7., -0., -3., -0.]);
            let scoped = lane
                .run_scoped_host_inputs(&[("x", input.borrow_host().unwrap())])
                .unwrap();
            assert_byte_identical(&scoped, &expected);
            assert!(lane.device.stream.is_none());
            assert!(lane.device.workspace.is_none());
            assert!(lane.device.fixed_sequences.is_none());
        }
        let result = std::thread::spawn(move || session.run(&[("x", &input)]).unwrap())
            .join()
            .unwrap();
        assert_byte_identical(&result, &expected);
    }
}

#[test]
fn mixed_host_views_rebind_without_enabling_capture() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let accelerator: Arc<dyn ExecutionProvider> = Arc::new(AcceleratorEp::new(vec!["Relu", "Neg"]));
    let mut executor = crate::session_build::build_with_heterogeneous_enabled(
        graph,
        weights(),
        accelerator,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(executor.heterogeneous_placement_report().is_some());
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let view = crate::HostTensorRef::new(DataType::Float32, &[4], input.as_bytes()).unwrap();
    let first = executor
        .run_inputs(RegionInputs::Host(&[("x", view)]), None)
        .unwrap();
    let scoped = executor
        .run_inputs(RegionInputs::ScopedHost(&[("x", view)]), None)
        .unwrap();
    assert_byte_identical(&scoped, &first);
    let next = {
        let changed = Tensor::from_f32(&[4], &[7., -5., 3., 0.]).unwrap();
        executor
            .run_inputs(
                RegionInputs::ScopedHost(&[("x", changed.borrow_host().unwrap())]),
                None,
            )
            .unwrap()
    };
    assert_eq!(first[0].to_vec_f32(), [-0., -2., -0., -4.]);
    assert_eq!(next[0].to_vec_f32(), [-7., -0., -3., -0.]);
    assert!(matches!(
        executor.try_capture_with_device_bindings(&[("x", &input)], &mut []),
        Ok(crate::DeviceGraphCaptureResult::NotCapturable(_))
    ));
    assert_eq!(
        executor.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -2., -0., -4.]
    );
}

#[test]
fn logical_child_mixed_execution_preserves_outputs_but_invalidates_parent_portability() {
    let graph = build_chain(&["Relu", "Abs"]);
    let input = Tensor::from_f32(&[4], &[-2.0, 1.0, -3.0, 4.0]).unwrap();
    let inputs = [("x", &input)];
    let expected = reference(&graph, &inputs);
    let (mut child, parent_inventory) =
        crate::session_build::build_logical_child_with_heterogeneous_enabled(
            graph,
            weights(),
            accel_slot(0, vec!["Relu"]).provider,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
    let report = child.heterogeneous_placement_report().unwrap();
    assert!(report.contains("1 node(s) on accel_ep"), "{report}");
    assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
    assert_eq!(
        child.run(&inputs).unwrap()[0].as_bytes(),
        expected[0].as_bytes()
    );
    let child_error = child.into_control_flow_child().err().unwrap().to_string();
    assert!(
        child_error.contains("identical provider instance"),
        "{child_error}"
    );
    let error = parent_inventory.unwrap_err().to_string();
    assert!(error.contains("then_branch"), "{error}");
    assert!(
        error.contains("executed across multiple providers"),
        "{error}"
    );
    assert!(
        error.contains("before portable capture or restore"),
        "{error}"
    );
}

#[test]
fn preserved_function_legalization_obeys_shared_load_limits_and_can_retry() {
    let graph = kept_fused_add_relu_graph(true);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..Default::default()
    };
    let error = plan(&graph, &providers, &limits).unwrap_err().to_string();
    assert!(error.contains("expanded_nodes"), "{error}");
    assert_eq!(op_count(&graph, "OuterFusedAddRelu"), 1);
    let planned = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = planned.legalized_graph.as_ref().unwrap();
    assert_eq!(op_count(legalized, "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "InnerFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "Add"), 1);
}

#[test]
fn expand_model_function_nodes_inlines_declined_call_and_refreshes_shapes() {
    let mut graph = kept_fused_add_relu_graph(false);
    let call_id = graph
        .nodes()
        .iter()
        .find_map(|(id, node)| (node.op_type == "FusedAddRelu").then_some(id))
        .expect("preserved model-local function call");
    assert!(contains_model_function_calls(&graph));

    let changed = expand_model_function_nodes(&mut graph, &[call_id], &OnnxLoadLimits::default())
        .expect("expand declined model-local function node");
    assert!(changed);
    assert!(!contains_model_function_calls(&graph));
    assert_eq!(op_count(&graph, "FusedAddRelu"), 0);
    assert_eq!(op_count(&graph, "Add"), 1);
    assert_eq!(op_count(&graph, "Relu"), 1);

    // Non-function nodes are ignored without mutating the graph.
    let add_id = graph
        .nodes()
        .iter()
        .find_map(|(id, node)| (node.op_type == "Add").then_some(id))
        .expect("inlined Add node");
    assert!(
        !expand_model_function_nodes(&mut graph, &[add_id], &OnnxLoadLimits::default()).unwrap()
    );
}

#[test]
fn all_partitions_share_runtime_ir_but_choose_their_own_opsets() {
    let mut graph = build_chain(&["Relu", "Abs", "Neg"]);
    graph.ir_version = Some(9);
    let source = graph.clone();
    let whole = crate::InferenceSession::from_graph_with_provider(
        source.clone(),
        weights(),
        Path::new("."),
        Arc::new(AcceleratorEp::new(vec!["Relu", "Abs", "Neg"])),
        None,
    )
    .unwrap();
    assert_eq!(
        whole.graph().ir_version,
        Some(nxrt_loader::DEFAULT_IR_VERSION)
    );
    assert_eq!(whole.graph().opset_import(""), Some(17));
    nxrt_executor::selected::prepare_execution(&mut graph).unwrap();
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let feeds = [("x", &x)];
    let expected = reference(&graph, &feeds);
    for preparation in [
        crate::PreparationOptions::Provider,
        crate::PreparationOptions::Export,
    ] {
        let plan = plan(&graph, &providers, &limits).unwrap();
        let mut exec = RegionPlanBuilder {
            weights: &weights(),
            providers: &providers,
            memory_owner: &providers[0].provider,
            execution_resources: None,
            log_growing_symbols: false,
            preparation,
            limits: &limits,
            shared_weights: None,
        }
        .build(plan, &graph)
        .unwrap();
        assert_eq!(source.ir_version, Some(9));
        assert_eq!(
            exec.graph().ir_version,
            Some(nxrt_loader::DEFAULT_IR_VERSION)
        );
        assert_eq!(exec.graph().opset_import(""), Some(17));
        assert_eq!(exec.routing().unwrap().program.steps.len(), 3);
        for partition in &exec.routing().unwrap().program.steps {
            let RegionTarget::Native(index) = &partition.runner else {
                panic!("expected an ordinary partition executor");
            };
            let candidate = exec.native_regions().as_slice()[index.0].graph();
            let opset = if partition.ep == EpId(1) {
                nxrt_ir::TARGET_ONNX_OPSET
            } else {
                17
            };
            assert_eq!(candidate.opset_import(""), Some(opset));
            assert_eq!(candidate.ir_version, Some(nxrt_loader::DEFAULT_IR_VERSION));
        }
        assert_byte_identical(&exec.run(&feeds).unwrap(), &expected);
        assert_eq!(exec.routing().unwrap().last_transfer_count, 2);
    }
}

#[test]
fn scoped_device_admission_checks_direct_readers_before_a_host_prefix() {
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let views = [("x", input.borrow_host().unwrap())];
    for reads_input in [true, false] {
        let mut graph = build_chain(&["Relu"]);
        let middle = graph.outputs()[0];
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        let mut inputs = vec![Some(middle)];
        if reads_input {
            inputs.push(Some(graph.inputs()[0]));
        }
        let op = if reads_input { "Add" } else { "Neg" };
        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![y]));
        graph.set_outputs(vec![y]);
        // Stop at the transfer boundary. The CPU-backed fixture cannot
        // execute a kernel on the private destination.
        let mut device = AsyncAcceleratorEp::new(vec![op], Arc::default());
        device.inner.device = DeviceId::new(DeviceType::Cuda, 0);
        device.inner.enable_candidate_recovery();
        *device.fault.lock().unwrap() = Some(CopyFault::Submission);
        let device = Arc::new(device);
        let slot = ProviderPlacement {
            ep: EpId(1),
            provider: device.clone(),
        };
        let mut session = two_region_session(&graph, [cpu_slot(0), slot]);
        let before = session.exec.cache_stats();
        let error = session
            .run_scoped_host_inputs(&views)
            .unwrap_err()
            .to_string();
        if reads_input {
            assert!(
                error.contains("scoped input 'x'") && error.contains("Native executor 1"),
                "{error}"
            );
            assert_eq!(session.exec.cache_stats().misses, before.misses);
            assert!(device.pending.lock().unwrap().is_empty());
        } else {
            assert!(error.contains("event recording failure"), "{error}");
            let expected = Tensor::from_f32(&[4], &[0., 2., 0., 4.]).unwrap();
            assert_eq!(device.pending.lock().unwrap()[0].0, expected.as_bytes());
        }
        *device.fault.lock().unwrap() = None;
    }
}

#[test]
fn region_inventory_refuses_unknown_suffix_before_lending_a_mutable_prefix() {
    let graph = build_chain(&["RandomUniformLike", "Neg"]);
    let mut session = two_region_session(&graph, [cpu_slot(0), accel_slot(1, vec!["Neg"])]);
    for error in [
        session.visit_initial_node_execution_states(|_, _| panic!("partial initial inventory")),
        session.visit_node_execution_states(|_, _| panic!("partial live inventory")),
    ] {
        let error = error.unwrap_err().to_string();
        assert!(
            error.contains("Native executor 1")
                && error.contains("no portable semantic-state inventory"),
            "{error}"
        );
    }
    let input = Tensor::from_f32(&[4], &[1.; 4]).unwrap();
    session.run(&[("x", &input)]).unwrap();
}

#[test]
fn region_node_state_restores_colliding_local_ids_in_source_order() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 22);
    let [x, a, b] = ["x", "a", "b"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
    graph.add_input(x);
    // Both executors see local node zero. The producer runs first despite
    // its larger source ID, and both streams must survive independently.
    for (input, output, seed) in [(a, b, 27.), (x, a, 42.)] {
        let mut node = Node::new(
            NodeId(0),
            "RandomUniformLike",
            vec![Some(input)],
            vec![output],
        );
        node.attributes
            .insert("seed".into(), Attribute::Float(seed));
        graph.insert_node(node);
    }
    graph.set_outputs(vec![a, b]);
    let mut split = two_region_session(&graph, [cpu_slot(0), cpu_slot(1)]);
    let mut direct = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_provider(cpu_slot(0).provider)
        .build()
        .unwrap();
    let capture = |session: &mut crate::InferenceSession, initial| {
        let mut states = Vec::new();
        let mut save = |path: &crate::NodeExecutionStatePath,
                        state: &dyn nxrt_ep_api::NodeRunState|
         -> crate::NodeStateVisitResult {
            let mut payload = vec![0; state.portable_len()];
            state.write_portable(&mut payload)?;
            states.push((path.clone(), state.portable_schema(), payload));
            Ok(())
        };
        if initial {
            session
                .visit_initial_node_execution_states(&mut save)
                .unwrap();
        } else {
            session.visit_node_execution_states(&mut save).unwrap();
        }
        states
    };
    let input = Tensor::from_f32(&[4], &[1.; 4]).unwrap();
    let run = |session: &mut crate::InferenceSession| session.run(&[("x", &input)]).unwrap();
    let initial = capture(&mut direct, true);
    assert_eq!(initial.len(), 2);
    assert_eq!(initial[0].0.node, NodeId(0));
    assert_eq!(initial[1].0.node, NodeId(1));
    assert_eq!(capture(&mut split, false), initial);
    assert!(
        split
            .exec
            .require_stateless_regions()
            .unwrap_err()
            .to_string()
            .contains("implicit node state")
    );
    for session in [&mut split, &mut direct] {
        // No Scan means no specialization and no new state owner.
        assert!(!session.enable_decode_inline().unwrap());
        let error = session.enable_verify_sibling().unwrap_err();
        assert!(error.to_string().contains("implicit node state"), "{error}");
        assert!(!session.verify_sibling_ready());
        assert_eq!(capture(session, false), initial);
    }
    let crate::DeviceGraphCaptureResult::NotCapturable(report) = split
        .try_capture_with_device_bindings(&[("x", &input)], &mut [])
        .unwrap()
    else {
        panic!("routed random generators require eager execution");
    };
    assert!(report.entries[0].reason.contains("per-call binding"));
    assert!(!split.reset_device_graph().unwrap());
    assert_eq!(capture(&mut split, false), initial);
    let first = run(&mut split);
    assert_ne!(first[0].as_bytes(), first[1].as_bytes());
    assert_eq!(capture(&mut direct, false), initial);
    assert_byte_identical(&first, &run(&mut direct));
    let saved = capture(&mut direct, false);
    assert_ne!(saved, initial);
    assert_eq!(capture(&mut split, true), initial);
    assert_eq!(capture(&mut split, false), saved);
    let second = run(&mut direct);
    assert_byte_identical(&run(&mut split), &second);
    for (snapshot, expected) in [(&saved, &second), (&initial, &first)] {
        let mut entries = snapshot.iter();
        split
            .visit_node_execution_states(|path, state| {
                let (id, schema, payload) = entries.next().unwrap();
                assert_eq!(path, id);
                assert_eq!(state.portable_schema(), *schema);
                state.restore_portable(payload)?;
                Ok(())
            })
            .unwrap();
        assert!(entries.next().is_none());
        assert_byte_identical(&run(&mut split), expected);
    }
}

#[test]
fn region_node_state_rejects_reused_slots_without_source_results() {
    let graph = build_chain(&["RandomUniformLike", "RandomUniformLike"]);
    let mut split = two_region_session(&graph, [cpu_slot(0), cpu_slot(1)]);
    let (routes, _) = split.exec.routed_mut().unwrap();
    let ProgramPlan::Execution(plan) = &mut Arc::get_mut(&mut routes.program).unwrap().plan else {
        panic!("expected an unpriced two-region fixture");
    };
    plan.partitions[1].nodes[0] = NodeId(0);
    for error in [
        split.visit_initial_node_execution_states(|_, _| panic!("partial initial inventory")),
        split.visit_node_execution_states(|_, _| panic!("partial live inventory")),
    ] {
        let error = error.unwrap_err().to_string();
        assert!(
            error.contains("Native executor 1") && error.contains("no proven source"),
            "{error}"
        );
    }
}

#[test]
fn extracted_partitions_keep_port_order_and_model_metadata() {
    let mut graph = build_chain(&["Relu"]);
    let x = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![y]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![z]));
    graph.set_outputs(vec![z, y]);
    nxrt_ir::packed_arithmetic::ArithmeticPreference::Q8.stamp_model_metadata(&mut graph);
    let providers = vec![accel_slot(0, vec!["Abs", "Neg"]), cpu_slot(1)];
    let placement = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let partition = placement
        .partitions
        .iter()
        .find(|partition| partition.ep == EpId(0))
        .unwrap();
    assert_eq!(partition.outputs, [y, z]);
    let extraction = extract_subgraph(&graph, partition);
    let extracted = &extraction.graph;
    let output_names: Vec<_> = extracted
        .outputs()
        .iter()
        .map(|&id| extracted.value(id).name.as_deref().unwrap())
        .collect();
    assert_eq!(
        output_names,
        [subgraph_value_name(y), subgraph_value_name(z)]
    );
    assert_eq!(
        nxrt_ir::packed_arithmetic::ArithmeticPreference::from_model_metadata(
            &extraction.graph.model_metadata_props
        )
        .unwrap(),
        nxrt_ir::packed_arithmetic::ArithmeticPreference::Q8
    );
}

#[test]
fn mixed_external_allocations_require_host_proof_and_rebind_each_run() {
    check_external_allocations(true);
}

#[test]
fn direct_external_allocations_require_host_proof_and_rebind_each_run() {
    check_external_allocations(false);
}

fn check_external_allocations(mixed: bool) {
    use crate::{ExternalTensorBinding, InferenceSession, RegionInputs};
    use nxrt_ep_api::ExternalDeviceAllocation;
    use std::{cell::UnsafeCell, ffi::c_void, ptr::NonNull};

    #[repr(align(64))]
    struct Dense(UnsafeCell<[f32; 4]>, bool);

    // SAFETY: each aligned block is initialized, stable while borrowed and
    // never read during its exclusive output loan.
    unsafe impl ExternalDeviceAllocation for Dense {
        fn address(&self) -> NonNull<c_void> {
            assert!(
                self.1,
                "must reject unproven storage before requesting an address"
            );
            NonNull::new(self.0.get().cast()).unwrap()
        }
        fn byte_len(&self) -> usize {
            size_of::<[f32; 4]>()
        }
        fn is_host_accessible(&self) -> bool {
            self.1
        }
    }

    let graph = build_chain(&["Relu", "Neg", "Abs"]);
    let mut session = if mixed {
        let providers = [accel_slot(0, vec!["Neg"]), cpu_slot(1)];
        let limits = OnnxLoadLimits::default();
        let regions = SessionPlan::build(
            plan(&graph, &providers, &limits).unwrap(),
            &graph,
            &weights(),
            &providers,
            &providers[1].provider,
            None,
            &limits,
        )
        .unwrap();
        let session = InferenceSession::from_region_plan(regions);
        assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 3);
        for (index, slot) in [1, 0, 1].into_iter().enumerate() {
            let assignment = session.execution_region(index).unwrap();
            assert_eq!(assignment.provider, providers[slot].provider.name());
            assert_eq!(assignment.device, providers[slot].provider.device_id());
            assert_eq!(assignment.source_nodes, Some(1));
        }
        assert!(session.execution_region(3).is_none());
        session
    } else {
        let session = InferenceSession::from_graph(graph).unwrap();
        assert!(session.exec.single().is_some());
        let assignment = session.execution_region(0).unwrap();
        assert_eq!(assignment.device, session.device_id());
        assert_eq!(assignment.source_nodes, None);
        assert!(session.execution_region(1).is_none());
        session
    };
    let mut run = |bindings: &mut [ExternalTensorBinding<'_>]| {
        // SAFETY: disjoint initialized storage is held until synchronous return.
        unsafe { session.run_with_external_tensor_bindings(RegionInputs::Tensors(&[]), bindings) }
    };
    let dtype = DataType::Float32;
    let mut out = Dense(UnsafeCell::new([99.; 4]), true);
    let mut private = Dense(UnsafeCell::new([0.; 4]), false);
    let err = run(&mut [
        ExternalTensorBinding::output("t2", dtype, &[4], &mut out),
        ExternalTensorBinding::input("x", dtype, &[4], &private),
    ])
    .unwrap_err();
    assert!(err.to_string().contains("certified Host access"), "{err}");
    let err = run(&mut [ExternalTensorBinding::output(
        "t2",
        dtype,
        &[4],
        &mut private,
    )])
    .unwrap_err();
    assert!(err.to_string().contains("certified Host access"), "{err}");
    let err = run(&mut [ExternalTensorBinding::output("t0", dtype, &[4], &mut out)]).unwrap_err();
    if mixed {
        assert!(err.to_string().contains("consuming region"), "{err}");
    } else {
        assert!(err.to_string().contains("t0"), "{err}");
    }
    assert_eq!(*out.0.get_mut(), [99.; 4]);
    let inputs =
        [[-1., 2., 3., -4.], [7., -8., 9., 1.]].map(|data| Dense(UnsafeCell::new(data), true));
    for (input, expected) in inputs.iter().zip([[0., 2., 3., 0.], [7., 0., 9., 1.]]) {
        let (outputs, stats) = run(&mut [
            ExternalTensorBinding::output("t2", dtype, &[4], &mut out),
            ExternalTensorBinding::input("x", dtype, &[4], input),
        ])
        .unwrap();
        assert!(matches!(outputs.as_slice(), [None]));
        assert_eq!(stats, [Default::default(); 2]);
        assert_eq!(*out.0.get_mut(), expected);
    }

    // Caller order B, A, B splits the first group after its leading
    // identity index. Then reuse B alone, and finally split it again.
    let [whole, routed] = persistent_state_sessions();
    let mut state = if mixed { routed } else { whole };
    let [x, past] = &inputs;
    for separate in [true, false, true] {
        let mut ports = vec![ExternalTensorBinding::output(
            "present",
            dtype,
            &[4],
            &mut out,
        )];
        if separate {
            ports.push(ExternalTensorBinding::input("x", dtype, &[4], x));
        }
        ports.push(ExternalTensorBinding::input("past", dtype, &[4], past));
        let ordinary = Tensor::from_f32(&[4], &[2.; 4]).unwrap();
        let feeds = [("x", &ordinary)];
        // SAFETY: both inputs are stable, disjoint from the exclusive output.
        let (outputs, stats) = unsafe {
            state.run_with_external_tensor_bindings(
                RegionInputs::Tensors(if separate { &[] } else { &feeds }),
                &mut ports,
            )
        }
        .unwrap();
        assert_eq!(stats, vec![Default::default(); ports.len()]);
        assert!(matches!(outputs.as_slice(), [None, Some(_), None]));
        let expected = if separate {
            [7., -6., 12., 1.]
        } else {
            [9., -6., 11., 3.]
        };
        assert_eq!(*out.0.get_mut(), expected);
    }
}

#[test]
fn direct_external_allocations_keep_private_device_access_checks() {
    use crate::{ExternalTensorBinding, InferenceSession, RegionInputs};
    #[repr(align(64))]
    struct Private(std::cell::UnsafeCell<[f32; 4]>);
    // SAFETY: the fixture simulates a private device with stable aligned
    // storage. Only its kernel may dereference these invocation pointers.
    unsafe impl nxrt_ep_api::ExternalDeviceAllocation for Private {
        fn address(&self) -> std::ptr::NonNull<std::ffi::c_void> {
            std::ptr::NonNull::new(self.0.get().cast()).unwrap()
        }
        fn byte_len(&self) -> usize {
            size_of::<[f32; 4]>()
        }
    }
    let mut ep = AcceleratorEp::new(vec!["Neg"]);
    ep.device = DeviceId::new(DeviceType::Custom(42), 0);
    let mut session = InferenceSession::builder()
        .model_graph(build_chain(&["Neg"]), weights())
        .execution_provider(Arc::new(ep))
        .build()
        .unwrap();
    assert!(
        !session
            .exec
            .single()
            .unwrap()
            .device_id()
            .is_host_accessible()
    );
    let input = Private(std::cell::UnsafeCell::new([1., -2., 3., -4.]));
    let mut out = Private(std::cell::UnsafeCell::new([99.; 4]));
    // SAFETY: the mock device owns both disjoint buffers until completion.
    let err = unsafe {
        session.run_with_external_tensor_bindings(
            RegionInputs::Tensors(&[]),
            &mut [
                ExternalTensorBinding::input("x", DataType::Float32, &[4], &input),
                ExternalTensorBinding::output("t0", DataType::Float32, &[4], &mut out),
            ],
        )
    }
    .unwrap_err();
    // The private port admits the loan, but the mock EP delegates Neg to
    // a CPU kernel. It must still see a private buffer and refuse to read it.
    assert!(err.to_string().contains("through a CPU pointer"), "{err}");
    assert_eq!(*out.0.get_mut(), [99.; 4]);
}

#[test]
fn direct_external_loans_share_the_region_completion() {
    check_external_loan_completion(false);
}

#[test]
fn mixed_external_loans_share_the_region_completion() {
    check_external_loan_completion(true);
}

fn check_external_loan_completion(mixed: bool) {
    use crate::{ExternalTensorBinding, InferenceSession, RegionInputs};
    let graph = build_chain(&["Relu", "Neg", "Abs"]);
    let mut ep = AcceleratorEp::new(if mixed {
        vec!["Relu", "Abs"]
    } else {
        vec!["Relu", "Neg", "Abs"]
    });
    ep.device = DeviceId::cpu();
    let ep = Arc::new(ep);
    let mut session = if mixed {
        let providers = [
            ProviderPlacement {
                ep: EpId(0),
                provider: ep.clone(),
            },
            cpu_slot(1),
        ];
        let limits = OnnxLoadLimits::default();
        let regions = SessionPlan::build(
            plan(&graph, &providers, &limits).unwrap(),
            &graph,
            &weights(),
            &providers,
            &providers[1].provider,
            None,
            &limits,
        )
        .unwrap();
        let session = InferenceSession::from_region_plan(regions);
        assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 3);
        session
    } else {
        let session = InferenceSession::builder()
            .model_graph(graph, weights())
            .execution_provider(ep.clone())
            .build()
            .unwrap();
        assert!(session.exec.single().is_some());
        session
    };
    let syncs = || ep.syncs.load(Ordering::Relaxed);
    let input = Tensor::from_f32(&[4], &[-1., 2., 3., -4.]).unwrap();
    let feeds = [("x", &input)];
    let mut output = Tensor::from_f32(&[4], &[99.; 4]).unwrap();
    let before = syncs();
    let expected = session.run(&feeds).unwrap();
    let completions = syncs() - before;
    assert!(completions >= if mixed { 2 } else { 1 });
    // Reject after creating the first loan. Its owner must be released
    // before retry, without dispatching a kernel or publishing a write.
    let mut rejected = Tensor::from_f32(&[4], &[77.; 4]).unwrap();
    // SAFETY: both buffers are disjoint and exclusively held until return.
    let error = unsafe {
        session.run_with_external_tensor_bindings(
            RegionInputs::Tensors(&feeds),
            &mut [
                ExternalTensorBinding::output_host("t2", &mut rejected),
                ExternalTensorBinding::output_host("unknown", &mut output),
            ],
        )
    }
    .unwrap_err();
    assert!(error.to_string().contains("unknown"), "{error}");
    assert_eq!(rejected.to_vec_f32(), [77.; 4]);
    assert_eq!(output.to_vec_f32(), [99.; 4]);
    if let Some(routes) = session.exec.routing() {
        let groups = routes.scratch_bindings.parked_groups();
        assert_eq!(groups.len(), 1);
        assert!(groups[0].1 > 0);
        assert_eq!(groups[0].2, 0);
    }
    let mut run = |out: &mut Tensor| {
        // SAFETY: a separate contiguous output stays exclusive until return.
        unsafe {
            session.run_with_external_tensor_bindings(
                RegionInputs::Tensors(&feeds),
                &mut [ExternalTensorBinding::output_host("t2", out)],
            )
        }
    };
    // A routed retry first drains the previous failed region. This is
    // independent of the number of loans and must never be elided.
    for (fault, recovery) in [
        (false, false),
        (true, false),
        (false, mixed),
        (false, false),
    ] {
        ep.reject_completion.store(fault, Ordering::Relaxed);
        let before = syncs();
        let result = run(&mut output);
        if fault {
            let error = result.unwrap_err();
            assert!(error.to_string().contains("completion"), "{error}");
            assert!(syncs() > before);
            continue;
        }
        let (outputs, transfers) = result.unwrap();
        assert!(outputs[0].is_none());
        assert_eq!(transfers, [Default::default()]);
        assert_eq!(output.as_bytes(), expected[0].as_bytes());
        assert_eq!(
            syncs() - before,
            completions + usize::from(recovery),
            "completed loan triggered another provider sync"
        );
        assert_eq!(rejected.to_vec_f32(), [77.; 4]);
    }
}

#[test]
fn mixed_host_output_uses_terminal_owner_and_preserves_unbound_order() {
    use crate::{ExternalTensorBinding, InferenceSession};
    let mut graph = build_chain(&["Relu", "Neg"]);
    let x = graph.inputs()[0];
    let y = graph.outputs()[0];
    let relu = graph.node(graph.value(y).producer().unwrap()).inputs()[0].unwrap();
    graph.set_outputs(vec![y, x, relu, x, y, relu]);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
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
    let mut session = InferenceSession::from_region_plan(regions);
    let mut out = Tensor::from_f32(&[4], &[99.; 4]).unwrap();
    let address = out.as_bytes().as_ptr();
    let mut second = Tensor::from_f32(&[4], &[77.; 4]).unwrap();
    let mut wrong = Tensor::from_f32(&[2], &[3.; 2]).unwrap();
    let input = Tensor::from_f32(&[4], &[-2., 1., 0., 4.]).unwrap();
    let mut run = |feeds: &[(&str, &Tensor)], bindings: &mut [ExternalTensorBinding<'_>]| {
        // SAFETY: independent exclusive Host tensors and synchronous CPU kernels.
        unsafe {
            session.run_with_external_tensor_bindings(crate::RegionInputs::Tensors(feeds), bindings)
        }
    };
    for (mut rejected, reason) in [
        (
            ExternalTensorBinding::output_host("t0", &mut second),
            "consuming region",
        ),
        (
            ExternalTensorBinding::output_host("t1", &mut wrong),
            "expects",
        ),
    ] {
        let error = run(&[("x", &input)], std::slice::from_mut(&mut rejected)).unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
    }
    assert_eq!(second.to_vec_f32(), [77.; 4]);
    let error = run(
        &[("x", &input)],
        &mut [
            ExternalTensorBinding::output_host("t1", &mut out),
            ExternalTensorBinding::output_host("t1", &mut second),
        ],
    )
    .unwrap_err();
    assert!(error.to_string().contains("duplicate"), "{error}");
    let error = run(
        &[],
        &mut [ExternalTensorBinding::output_host("t1", &mut out)],
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("missing required graph input"),
        "{error}"
    );
    assert_eq!(out.to_vec_f32(), [99.; 4]);
    for values in [[-2., 1., 0., 4.], [5., -7., 3., -1.]] {
        let input = Tensor::from_f32(&[4], &values).unwrap();
        let (outputs, stats) = run(
            &[("x", &input)],
            &mut [ExternalTensorBinding::output_host("t1", &mut out)],
        )
        .unwrap();
        assert_eq!(stats, [crate::DeviceBindingTransferStats::default()]);
        assert_eq!(outputs.len(), 6);
        assert!(outputs[0].is_none() && outputs[4].is_none());
        assert_eq!(out.as_bytes().as_ptr(), address);
        assert_eq!(out.to_vec_f32(), values.map(|v| -v.max(0.)));
        for i in [1, 3] {
            assert_eq!(outputs[i].as_ref().unwrap().to_vec_f32(), values);
        }
        for i in [2, 5] {
            assert_eq!(
                outputs[i].as_ref().unwrap().to_vec_f32(),
                values.map(|v| v.max(0.))
            );
        }
    }
}

#[test]
fn mixed_host_alias_rejects_cross_region_mutation_before_dispatch() {
    let graph = build_chain(&["Relu", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let mut regions = SessionPlan::build(
        plan(&graph, &providers, &limits).unwrap(),
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    let initial = regions
        .native_regions()
        .map(|region| region.cache_stats().misses)
        .collect::<Vec<_>>();
    let mut state = Tensor::from_f32(&[4], &[3.; 4]).unwrap();
    assert!(
        regions
            .routing()
            .unwrap()
            .host_alias_writer(regions.native_regions().as_slice(), "x", "t1", "x")
            .is_none()
    );
    let binding = crate::ExternalTensorBinding::alias_host("x", "t1", &mut state);
    // SAFETY: exclusive synchronous Host state. The requested writer is
    // distinct from the reader and must be rejected during admission.
    let error = unsafe { regions.run_external(RegionInputs::Tensors(&[]), &mut [binding], None) }
        .unwrap_err();
    assert!(error.to_string().contains("read exclusively"), "{error}");
    assert_eq!(state.to_vec_f32(), [3.; 4]);
    assert!(
        regions
            .native_regions()
            .map(|region| region.cache_stats().misses)
            .eq(initial)
    );
}
