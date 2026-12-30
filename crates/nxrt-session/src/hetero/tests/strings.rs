use super::*;

#[test]
fn ordered_executor_uses_single_fallback_for_ineligible_split_and_preserves_strict_cuda() {
    use crate::ExecutionProviderOrder;

    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let order = || {
        ExecutionProviderOrder::new(Arc::new(AcceleratorEp::device_sized(vec!["Relu"])))
            .then(accel_slot(1, vec![]).provider)
    };
    let mut single = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(single.heterogeneous_placement_report().is_none());
    let tensor = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let inputs = [("x", &tensor)];
    assert_eq!(
        single.run(&inputs).unwrap()[0].as_bytes(),
        reference(&graph, &inputs)[0].as_bytes()
    );
    let error = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        true,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject this non-CUDA primary");
    assert!(
        error
            .to_string()
            .contains("SessionRuntimePolicy::require_cuda")
    );
}

#[test]
fn ordered_executor_keeps_mixed_kernel_errors_visible() {
    let mut failing = AcceleratorEp::new(vec!["Relu"]);
    failing.unavailable_kernel = true;
    let order = crate::ExecutionProviderOrder::new(Arc::new(failing))
        .then(accel_slot(1, vec!["Abs"]).provider);
    let error = crate::session_build::build_ordered_with_mode(
        build_chain(&["Relu", "Abs", "Neg"]),
        weights(),
        order,
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("an accepted claim that cannot compile is not mixed ineligibility");
    let message = error.to_string();
    assert!(
        message.contains("Relu") && message.contains("not initialized"),
        "{message}"
    );
}

#[test]
fn classified_heterogeneous_plan_still_executes_byte_identically() {
    // De-latenting proof: a classified mixed plan, executed per-op via the
    // standalone host-staged executor, is byte-identical to the single-EP
    // reference.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(17, vec!["Relu", "Neg"]), cpu_slot(9)];
    let limits = OnnxLoadLimits::default();
    let plan = match classify_placement(&graph, &providers, &limits).unwrap() {
        PlacementDecision::Heterogeneous(plan) => *plan,
        other => panic!("expected Heterogeneous, got {other:?}"),
    };
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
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
    assert_eq!(
        executor.routing().unwrap().primary_device(),
        providers[0].provider.device_id()
    );
    let hetero = executor.run(&[("x", &x)]).unwrap();
    assert_byte_identical(&hetero, &reference(&graph, &[("x", &x)]));
}

#[test]
fn accel_cpu_accel_executes_with_two_planned_transfers_and_owned_lifetimes() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let accel_nodes = plan
        .node_placement
        .values()
        .filter(|&&ep| ep == EpId(0))
        .count();
    let cpu_nodes = plan
        .node_placement
        .values()
        .filter(|&&ep| ep == EpId(1))
        .count();
    assert_eq!((accel_nodes, cpu_nodes), (2, 1));
    assert_eq!(
        plan.transfers.len(),
        2,
        "only Accel->CPU and CPU->Accel edges are transfers"
    );

    let boundary = |name| {
        graph
            .values()
            .iter()
            .find_map(|(id, value)| (value.name.as_deref() == Some(name)).then_some(id))
            .unwrap()
    };
    let first_boundary = boundary("t0");
    let second_boundary = boundary("t1");
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let program = executor.routing().unwrap().program.clone();
    let layout = |value, ep| {
        program
            .layouts
            .get(program.slots.get(value, ep).unwrap())
            .unwrap()
    };
    let warm = executor.run(&[("x", &x)]).unwrap();
    assert_eq!(warm[0].to_vec_f32(), [-0., -2., -0., -4.]);
    let x = Tensor::from_f32(&[4], &[5., -6., 7., -8.]).unwrap();
    let output = executor.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), [-5., -0., -7., -0.]);
    assert!(Arc::ptr_eq(&program, &executor.routing().unwrap().program));
    assert_eq!(executor.routing().unwrap().last_transfer_count(), 2);
    for (value, source, destination) in [
        (first_boundary, EpId(0), EpId(1)),
        (second_boundary, EpId(1), EpId(0)),
    ] {
        let producer = layout(value, source);
        assert!(std::ptr::eq(producer, layout(value, destination)));
        assert_eq!(producer.shape, [4]);
        assert_eq!(producer.bytes, 16);
        assert_eq!(
            executor
                .routing()
                .unwrap()
                .last_release_count(value, source),
            1
        );
        assert_eq!(
            executor
                .routing()
                .unwrap()
                .last_release_count(value, destination),
            1
        );
    }
    assert!(
        executor
            .heterogeneous_placement_report()
            .unwrap()
            .contains("2 node(s) on accel_ep")
    );
    assert!(
        executor
            .heterogeneous_placement_report()
            .unwrap()
            .contains("1 node(s) on cpu_ep")
    );
    assert!(
        executor
            .heterogeneous_placement_report()
            .unwrap()
            .contains("2 cross-provider transfer(s)")
    );
}

#[test]
fn default_executor_opt_in_uses_mixed_plan_instead_of_whole_cpu_fallback() {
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
    assert!(
        executor
            .single()
            .and_then(|exec| exec.execution_provider_fallback_report())
            .is_none(),
        "mixed execution must not retain a whole-session CPU fallback report"
    );
    let report = executor
        .heterogeneous_placement_report()
        .expect("the opt-in executor must expose placement");
    assert!(report.contains("2 node(s) on accel_ep"), "{report}");
    assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
    assert!(report.contains("2 cross-provider transfer(s)"), "{report}");

    executor.warmup(None).unwrap();
    let warmed = executor.cache_stats();
    assert_eq!(
        warmed.entries, 3,
        "each Native region owns one cached kernel"
    );
    assert_eq!(executor.native_regions_mut().count(), 3);
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    assert_eq!(
        executor.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        vec![-0.0, -2.0, -0.0, -4.0]
    );

    let ran = executor.cache_stats();
    assert_eq!(ran.entries, warmed.entries);
    assert_eq!(ran.misses, warmed.misses);
    assert!(ran.hits + ran.prebind_hits > warmed.hits + warmed.prebind_hits);
    let unbound = executor
        .run_with_device_bindings(&[("x", &x)], &mut [])
        .unwrap();
    assert_eq!(
        unbound[0].as_ref().unwrap().to_vec_f32(),
        [-0., -2., -0., -4.]
    );
    let crate::DeviceGraphCaptureResult::NotCapturable(report) = executor
        .try_capture_with_device_bindings(&[("x", &x)], &mut [])
        .unwrap()
    else {
        panic!("a routed plan cannot install a session graph");
    };
    assert_eq!(report.entries.len(), 1);
    assert_eq!(report.entries[0].node_id, None);
    assert!(executor.replay_device_graph(&mut []).is_err());
}

#[test]
fn strict_cuda_declines_text_before_partition_execution() {
    let graph = string_then_numeric_graph();
    let mut cuda = AcceleratorEp::new(vec!["Neg"]);
    cuda.device = DeviceId::new(DeviceType::Cuda, 0);
    cuda.enable_candidate_recovery();
    let error = crate::session_build::build_with_mode(
        graph,
        weights(),
        Arc::new(cuda),
        true,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject a graph with managed string nodes");
    let crate::SessionError::HeterogeneousPlacementRequired { unsupported_nodes } = error else {
        panic!("unexpected strict CUDA failure: {error}");
    };
    assert!(
        unsupported_nodes.contains("StringConcat"),
        "{unsupported_nodes}"
    );
    assert!(
        unsupported_nodes.contains("no device representation"),
        "{unsupported_nodes}"
    );
}

#[test]
fn equal_string_strict_cuda_declines_and_hetero_transfers_only_bool() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 19);
    let lhs = graph.create_named_value("lhs", DataType::String, static_shape([2, 1]));
    let rhs = graph.create_named_value("rhs", DataType::String, static_shape([3]));
    graph.add_input(lhs);
    graph.add_input(rhs);
    let equal = graph.create_named_value("matches", DataType::Bool, static_shape([2, 3]));
    let eq_node = graph.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(lhs), Some(rhs)],
        vec![equal],
    ));
    let negated = graph.create_named_value("negated", DataType::Bool, static_shape([2, 3]));
    let not_node = graph.insert_node(Node::new(
        NodeId(0),
        "Not",
        vec![Some(equal)],
        vec![negated],
    ));
    graph.add_output(negated);

    // A CUDA-labelled capability oracle: plan only, no driver or GPU needed.
    let mut cuda = AcceleratorEp::new(vec!["Equal", "Not"]);
    cuda.device = DeviceId::new(DeviceType::Cuda, 0);
    cuda.enable_candidate_recovery();
    let cuda: Arc<dyn ExecutionProvider> = Arc::new(cuda);
    let error = crate::session_build::build_with_mode(
        graph.clone(),
        weights(),
        Arc::clone(&cuda),
        true,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject Equal with managed strings");
    let crate::SessionError::HeterogeneousPlacementRequired { unsupported_nodes } = error else {
        panic!("unexpected strict CUDA failure: {error}");
    };
    assert!(unsupported_nodes.contains("Equal"), "{unsupported_nodes}");
    assert!(
        unsupported_nodes.contains("no device representation"),
        "{unsupported_nodes}"
    );

    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: cuda,
        },
        cpu_slot(1),
    ];
    let placed = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(placed.node_placement[&eq_node], EpId(1));
    assert_eq!(placed.node_placement[&not_node], EpId(0));
    assert_eq!(placed.transfers.len(), 1);
    assert_eq!(placed.transfers[0].value, equal);
    assert_eq!(placed.transfers[0].from_ep, EpId(1));
    assert_eq!(placed.transfers[0].to_ep, EpId(0));
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn host_plugin_cuda_label_does_not_request_native_candidate_factories() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "host-candidate-kernel-probe",
        "plugin_device_profile.c",
    );
    let spec = crate::plugin_interop::NativePluginSpec::host(
        path,
        Some("host-add".into()),
        "fixture",
        "cuda",
        Default::default(),
        crate::plugin_interop::PluginPlacement::AllowCpuFallback,
    )
    .unwrap();
    let provider: Arc<dyn ExecutionProvider> =
        Arc::new(crate::PluginExecutionProvider::new(spec, cpu_slot(1).provider).unwrap());
    assert_eq!(provider.device_type(), DeviceType::Cuda);
    assert_eq!(provider.device_id(), DeviceId::cpu());
    assert!(matches!(
        crate::executor::RegionAdmission::candidate(
            provider.as_ref(),
            crate::executor::FactoryProbe::Candidate
        ),
        crate::executor::RegionAdmission::Direct
    ));
    // The fixture's host-add entry accepts two Float32 vectors of length two.
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, bias, sum, output] = ["x", "bias", "sum", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.add_input(x);
    graph.set_initializer(bias, inline_f32(&[2], &[1., -3.]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![sum],
    ));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![output]));
    graph.add_output(output);
    let mut session = crate::session_build::build_with_mode(
        graph,
        weights(),
        provider,
        false,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(
        session
            .graph()
            .nodes()
            .values()
            .any(Node::has_runtime_artifact)
    );
    for (values, expected) in [([-2., 5.], [0., 2.]), ([8., -3.], [9., 0.])] {
        let input = Tensor::from_f32(&[2], &values).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            expected
        );
    }
}

#[test]
fn host_bound_candidate_probe_preserves_managed_output_even_with_accelerator_identity() {
    let mut graph = build_chain(&["Neg"]);
    let text = graph.create_named_value("passthrough", DataType::String, static_shape([4]));
    graph.add_input(text);
    graph.add_output(text);
    let mut provider = AcceleratorEp::new(vec!["Neg"]);
    provider.device = DeviceId::cpu();
    provider.reported_device_type = Some(DeviceType::Cuda);
    provider.enable_candidate_recovery();
    let provider: Arc<dyn ExecutionProvider> = Arc::new(provider);
    let session = crate::session_build::build_with_mode(
        graph,
        weights(),
        provider.clone(),
        false,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let exec = session.single().expect("host ports need no string split");
    assert!(Arc::ptr_eq(exec.provider(), &provider));
    assert!(exec.execution_provider_fallback_report().is_none());
}

#[test]
fn producerless_string_output_keeps_cuda_nodes_and_declines_strict_cuda() {
    let mut graph = build_chain(&["Neg"]);
    let text = graph.create_named_value("passthrough", DataType::String, static_shape([4]));
    graph.add_input(text);
    graph.add_output(text);
    let mut cuda = AcceleratorEp::new(vec!["Neg"]);
    cuda.device = DeviceId::new(DeviceType::Cuda, 0);
    cuda.enable_candidate_recovery();
    let cuda: Arc<dyn ExecutionProvider> = Arc::new(cuda);
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::clone(&cuda),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["Neg"])),
        },
    ];
    let PlacementDecision::Heterogeneous(placement) =
        classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap()
    else {
        panic!("a CUDA node and a host string output need separate storage");
    };
    assert_eq!(placement.partitions.len(), 1);
    assert_eq!(placement.partitions[0].ep, EpId(0));
    assert!(placement.transfers.is_empty());
    assert!(
        placement_summary(&placement, &graph, &providers)
            .contains("1 producerless string output(s) kept on host")
    );
    let error = crate::session_build::build_with_mode(
        graph,
        weights(),
        cuda,
        true,
        false,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject a host string output")
    .to_string();
    assert!(error.contains("graph output 'passthrough'"), "{error}");
    assert!(error.contains("no device representation"), "{error}");
}

#[test]
fn planner_declines_device_string_claims_and_rejects_cross_provider_string_transfer() {
    let mut graph = string_then_numeric_graph();
    let joined = *graph.outputs().last().unwrap();
    let matches = graph.create_named_value("matches", DataType::Bool, static_shape([4]));
    let mut regex = Node::new(
        NodeId(0),
        "RegexFullMatch",
        vec![Some(joined)],
        vec![matches],
    );
    regex
        .attributes
        .insert("pattern".into(), Attribute::String(b"aa".to_vec()));
    let regex = graph.insert_node(regex);
    graph.add_output(matches);

    // Even an EP whose declared kernel capability accepts a string op cannot
    // claim it on a device with no representation for the operand.
    let mut device = AcceleratorEp::new(vec!["RegexFullMatch", "Neg"]);
    device.device = DeviceId::new(DeviceType::Cuda, 0);
    device.enable_candidate_recovery();
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(device),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["StringConcat", "RegexFullMatch"])),
        },
    ];
    let placed = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(placed.node_placement[&regex], EpId(1));
    assert!(placed.transfers.is_empty());

    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(AcceleratorEp::new(vec!["RegexFullMatch", "Neg"])),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["StringConcat"])),
        },
    ];
    let error = plan(&graph, &providers, &OnnxLoadLimits::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("tensor(string) 'joined'"), "{error}");
    assert!(error.contains("crosses EpId(1) -> EpId(0)"), "{error}");
    assert!(matches!(
        place_regions(
            placement_source(&graph, &providers, &OnnxLoadLimits::default(), executor_owns_node).unwrap(),
            &providers,None,
        ),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("tensor(string) 'joined'")
    ));
}

#[test]
fn mixed_string_outputs_stay_host_owned_and_keep_graph_order() {
    let mut graph = string_then_numeric_graph();
    let joined = graph.remove_output(graph.outputs().len() - 1);
    let matches = graph.create_named_value("matches", DataType::Bool, static_shape([4]));
    let mut regex = Node::new(
        NodeId(0),
        "RegexFullMatch",
        vec![Some(joined)],
        vec![matches],
    );
    regex
        .attributes
        .insert("pattern".into(), Attribute::String(b"aa".to_vec()));
    graph.insert_node(regex);
    let mask = graph.create_named_value("mask", DataType::Float32, static_shape([4]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(matches)], vec![mask]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    graph.add_output(mask);
    graph.add_output(joined);

    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(AcceleratorEp::new(vec!["Neg", "Cast"])),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["StringConcat", "RegexFullMatch"])),
        },
    ];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let text = Tensor::from_strings(
        vec![4],
        ["a", "b", "a", ""].into_iter().map(String::from).collect(),
    )
    .unwrap();
    let outputs = executor.run(&[("x", &x), ("text", &text)]).unwrap();
    assert_eq!(executor.routing().unwrap().last_transfer_count(), 1);
    assert_eq!(outputs[0].to_vec_f32(), vec![-1.0, -2.0, -3.0, -4.0]);
    assert_eq!(outputs[1].to_vec_f32(), vec![1.0, 0.0, 1.0, 0.0]);
    assert_eq!(outputs[2].as_strings().unwrap(), &["aa", "bb", "aa", ""]);
    assert!(outputs[2].device().is_host_accessible());
    assert!(outputs[2].device_ptr().is_null());
}
