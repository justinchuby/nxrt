use super::*;

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
pub(super) fn controlled_device_host_cover_accepts_custom_source_offers() {
    {
        check_controlled_device_host_cover_with_custom_source();
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
pub(super) fn authored_governed_device_cover_respects_ownership_constraints() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "authored-device-cover-with-exclusion",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (mut graph, [writer, relu]) = deferred_device_host_relu_graph();
    graph.set_opset_import("", 17);
    let deferred = graph.node(writer).outputs()[0].unwrap();
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let probes = ProbeLog::default();
    let mut standalone = AcceleratorEp::new(vec!["Relu"]);
    standalone.probes = Some(probes.clone());
    let order = crate::ExecutionProviderOrder::new(Arc::new(standalone))
        .then(host)
        .then(device);
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .placement_control(control)
            .build()
    };
    assert!(matches!(
        build(PlacementControl::new()),
        Err(SessionError::UnsupportedOp { domain, op_type, .. })
            if domain == "fixture" && op_type == "Deferred"
    ));
    let mixed = crate::session_build::hetero_placement_env_enabled(true);
    let device_pin =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([writer].into()), EpId(2));
    if mixed {
        assert!(matches!(
            build(device_pin.clone()),
            Err(SessionError::UnsupportedOp { domain, op_type, .. })
                if domain == "fixture" && op_type == "Deferred"
        ));
    }
    assert_eq!(stats()[3], 0);
    probes.lock().unwrap().clear();
    let scored_before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (run, (excluded, control)) in [
        (true, PlacementControl::new().exclude_ep(EpId(0))),
        (
            true,
            PlacementControl::new().phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    excluded_eps: [EpId(0)].into(),
                    ..Default::default()
                },
            ),
        ),
        (
            false,
            device_pin.pin_region(crate::RegionSelector::Nodes([relu].into()), EpId(1)),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let result = build(control);
        if mixed || excluded {
            assert_eq!(
                crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
                scored_before
            );
            assert!(probes.lock().unwrap().is_empty());
        }
        if !mixed {
            assert!(matches!(result, Err(SessionError::UnsupportedOp { .. })));
            assert_eq!(stats()[3], 0);
            continue;
        }
        let mut session = result.unwrap_or_else(|error| {
            panic!("the eligible authored Device and Host offers must cover the source: {error}")
        });
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(
            plan.node_placement,
            HashMap::from([(writer, EpId(2)), (relu, EpId(1))])
        );
        assert!(plan.partitions[0].is_compiled_device());
        let [edge] = plan.transfers.as_slice() else {
            panic!("expected one cross-provider edge");
        };
        assert_eq!(
            (edge.value, edge.from_ep, edge.to_ep),
            (deferred, EpId(2), EpId(1))
        );
        assert_eq!(session.graph().opset_import(""), Some(17));
        let input = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [4.]);
        drop(session);
        assert_eq!(stats()[3], run + 1);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn check_controlled_device_host_cover_with_custom_source() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "unpinned-device-host-custom-source",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (mut graph, [writer, relu]) = deferred_device_host_relu_graph();
    graph.set_opset_import("", 17);
    let deferred = graph.node(writer).outputs()[0].unwrap();
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let build = |source, control| {
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(host.clone()).then(device.clone()),
            )
            .placement_control(control)
            .build()
    };
    let pin = |node, ep| {
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([node].into()), ep)
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let built = build(graph.clone(), PlacementControl::new());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(matches!(
            built,
            Err(SessionError::UnsupportedOp { domain, op_type, reason, .. })
                if domain == "fixture" && op_type == "Deferred"
                    && reason.contains(CLOSED_SOURCE_REGION_REQUIRED)
        ));
        let mut all_device = graph.clone();
        all_device.node_mut(relu).set_op_type("Deferred");
        all_device.node_mut(relu).set_domain("fixture");
        let mut session = build(all_device, pin(writer, EpId(1)))
            .expect("one pinned Device can compile the complete custom source under opt-out");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.transfers.is_empty());
        assert_eq!(plan.partitions.len(), 2);
        for (partition, node) in plan.partitions.iter().zip([writer, relu]) {
            assert_eq!(partition.ep, EpId(1));
            assert_eq!(partition.nodes, [node]);
            assert!(partition.is_compiled_device());
        }
        let input = Tensor::from_f32(&[1], &[2.]).unwrap();
        assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [4.]);
        drop(session);
        assert_eq!(stats()[3], 2);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

        assert!(matches!(
            build(graph, pin(writer, EpId(1))),
            Err(SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. }))
                if reason.contains("No permitted region cover was found")
        ));
        assert_eq!(stats()[3], 2);
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        return;
    }

    let mut session = built.unwrap_or_else(|error| {
        panic!("the exact Device offer can cover the custom source node: {error}")
    });
    let plan = session.heterogeneous_plan().unwrap();
    let [prefix, tail] = plan.partitions.as_slice() else {
        panic!("expected closed Device and Host regions");
    };
    assert_eq!(
        (prefix.ep, prefix.nodes.as_slice()),
        (EpId(1), &[writer][..])
    );
    assert_eq!(prefix.device, DeviceId::new(DeviceType::Custom(42), 7));
    assert!(prefix.is_compiled_device());
    assert_eq!((tail.ep, tail.nodes.as_slice()), (EpId(0), &[relu][..]));
    assert_eq!(tail.device, DeviceId::cpu());
    assert_eq!(session.graph().node(writer).domain(), "fixture");
    assert_eq!(session.graph().opset_import(""), Some(17));
    let preparation = plan
        .host_preparation
        .expect("keep the selected preparation");
    assert_eq!(preparation, crate::PreparationOptions::Provider);
    let [edge] = plan.transfers.as_slice() else {
        panic!("expected one fixed Device-to-Host transfer");
    };
    assert_eq!(
        (edge.value, edge.from_ep, edge.to_ep),
        (deferred, EpId(1), EpId(0))
    );
    assert_eq!(stats()[3], 1);
    for (value, expected) in [(-3., 0.), (3., 4.)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
    }
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let (mut symbolic, [writer, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    symbolic.set_opset_import("fixture", 1);
    symbolic.node_mut(writer).set_op_type("Deferred");
    symbolic.node_mut(writer).set_domain("fixture");
    let deferred = symbolic.node(writer).outputs()[0].unwrap();
    symbolic
        .value_mut(symbolic.inputs()[0])
        .set_shape(static_shape([2]));
    symbolic.value_mut(deferred).set_shape(static_shape([2]));
    let coords = symbolic.node(nonzero).outputs()[0].unwrap();
    let fully_pinned = pin(writer, EpId(1)).pin_region(
        crate::RegionSelector::Nodes([nonzero, shape].into()),
        EpId(0),
    );
    for (run, control) in [pin(shape, EpId(0)), pin(writer, EpId(1)), fully_pinned]
        .into_iter()
        .enumerate()
    {
        let mut session = build(symbolic.clone(), control)
            .expect("a partial pin must allow completion of the custom source cover");
        let plan = session.heterogeneous_plan().unwrap();
        let [device, host] = plan.partitions.as_slice() else {
            panic!("expected Device computation and private Host coordinates");
        };
        assert_eq!(
            (device.ep, device.nodes.as_slice()),
            (EpId(1), &[writer][..])
        );
        assert_eq!(
            (host.ep, host.nodes.as_slice()),
            (EpId(0), &[nonzero, shape][..])
        );
        let [edge] = plan.transfers.as_slice() else {
            panic!("only the fixed Device result may cross to Host");
        };
        assert_eq!(edge.value, deferred);
        assert_eq!(
            session.graph().value(coords).shape(),
            symbolic.value(coords).shape()
        );
        for (values, count) in [([0., 0.], 1), ([3., 1.], 2)] {
            let x = Tensor::from_f32(&[2], &values).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
                [1, count]
            );
        }
        drop(session);
        assert_eq!(stats()[3], run + 2);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }

    let conflicting =
        pin(shape, EpId(0)).pin_region(crate::RegionSelector::Nodes([nonzero].into()), EpId(1));
    let result = build(symbolic.clone(), conflicting.clone());
    assert!(matches!(
        result,
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("pins would split non-fixed source value")
                && placement_summary.contains("(coords)")
    ));
    let exact_conflict = build(
        symbolic,
        conflicting.pin_region(crate::RegionSelector::Nodes([writer].into()), EpId(1)),
    );
    assert!(matches!(
        exact_conflict,
        Err(SessionError::UnsupportedOp { domain, op_type, reason, .. })
            if domain == "fixture" && op_type == "Deferred"
                && reason.contains(CLOSED_SOURCE_REGION_REQUIRED)
    ));
    assert_eq!(stats()[3], 4, "the conflicting pins must not reach Compile");
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn automatic_governed_cover_keeps_private_symbols_and_rejects_unproved_relations() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "automatic-private-symbolic-host",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let host = cpu_slot(0).provider;
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let build = |source| {
        crate::InferenceSession::builder()
            .model_graph(source, weights())
            .execution_provider(device.clone())
            .build()
    };
    let built = build(graph.clone());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(built.is_err(), "opting out still forbids Host completion");
        assert_eq!(stats()[3], 0);
        return;
    }
    let mut session = built.expect("the visible Device/Host cut is fixed");
    assert!(Arc::ptr_eq(session.exec.allocation_provider(), &host));
    let plan = session.heterogeneous_plan().unwrap();
    let [device_region, host_region] = plan.partitions.as_slice() else {
        panic!("expected one Device and one Host region");
    };
    assert_eq!(device_region.nodes, [neg]);
    assert!(device_region.is_compiled_device());
    assert_eq!(host_region.nodes, [nonzero, shape]);
    assert_eq!(plan.transfers.len(), 1);
    for (value, count) in [(0., 0), (3., 1)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    assert_eq!(stats()[3], 1);
    drop(session);

    let mut related = graph;
    let coords = related.node(nonzero).outputs()[0].unwrap();
    let nxrt_ir::Dim::Symbolic(count) = related.value(coords).shape()[1] else {
        panic!("the Host coordinates must have a private symbol");
    };
    let mut shared_symbol = related.clone();
    let unused = shared_symbol.create_named_value("unused", DataType::Float32, vec![count.into()]);
    shared_symbol.add_input(unused);
    assert!(matches!(
        validate_device_source(&shared_symbol, &device),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("unused")
    ));
    let unowned = related.intern_symbol("unowned");
    related.symbol_unifications.push((count, unowned));
    let error = build(related.clone())
        .err()
        .expect("fixed ports do not prove that the private relation is local");
    assert!(
        matches!(
            &error,
            SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. })
                if reason.contains("shape relation") && reason.contains("is not private")
        ),
        "{error}"
    );
    assert_eq!(
        stats()[3],
        1,
        "reject the mixed cover before a second Device Compile"
    );
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiler = linked_compile_only_cpu(&weights, limits);
    // SAFETY: this test owns the governed fixture that certifies independent ComputeInfos.
    let declined = unsafe {
        crate::InferenceSession::try_from_device_regions(
            &related, &weights, compiler, device, 0, &limits,
        )
    }
    .expect("an optional cover treats the failed cut proof as a clean decline");
    assert!(declined.is_none());
    assert_eq!(stats()[3], 1);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordered_governed_cover_can_keep_symbols_private_when_legacy_cannot_split() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-private-symbolic-host",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut host = AcceleratorEp::new(vec![]);
    host.device = DeviceId::cpu();
    host.inner = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_host_region_compiler(caller_bound_compiler(&weights, limits));
    host.legacy_optimizer_decline = Some("fixture Host compiler needs a retained Device region");
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_retained_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![nonzero, shape],
        input_values: graph.node(neg).output_values().collect(),
        output_values: graph.outputs().to_vec(),
        lowered_work: None,
    }]);
    host.return_host_artifact = true;
    let host = Arc::new(host);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let build = |source, mixed, fallback| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            crate::ExecutionProviderOrder::new(host.clone()).then(device.clone()),
            false,
            mixed,
            fallback,
            None,
            &limits,
        )
    };
    let primary_declined = |result| {
        assert!(matches!(
            result,
            Err(SessionError::OrderedProviderDeclined { reason })
                if reason.contains("fixture Host compiler needs a retained Device region")
        ));
    };
    primary_declined(build(graph.clone(), false, None));
    let fallback = cpu_slot(2).provider;
    let selected = build(graph.clone(), true, Some(fallback.clone())).unwrap();
    assert!(Arc::ptr_eq(selected.allocation_provider(), &fallback));
    assert!(selected.single().is_some());
    assert!(matches!(
        build(graph.clone(), true, Some(host.clone())),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. }
        )) if reason.contains("fixture Host compiler needs a retained Device region")
    ));
    assert_eq!(stats()[3], 0);

    let mut session = build(graph.clone(), true, None).expect("the visible cut is fixed");
    let plan = &session.routing().unwrap().program.plan;
    let [device_region, host_region] = plan.partitions.as_slice() else {
        panic!("expected one Device and one Host region");
    };
    assert_eq!(device_region.ep, EpId(1));
    assert_eq!(device_region.nodes, [neg]);
    assert!(device_region.is_compiled_device());
    assert_eq!(host_region.ep, EpId(0));
    assert_eq!(host_region.nodes, [nonzero, shape]);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(
        plan.transfers[0].value,
        graph.node(neg).outputs()[0].unwrap()
    );
    for (value, count) in [(0., 0), (3., 1)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let mut related = graph;
    let coords = related.node(nonzero).outputs()[0].unwrap();
    let nxrt_ir::Dim::Symbolic(count) = related.value(coords).shape()[1] else {
        panic!("the Host coordinates must have a private symbol");
    };
    let unowned = related.intern_symbol("unowned");
    related.symbol_unifications.push((count, unowned));
    primary_declined(build(related, true, None));
    assert_eq!(
        stats()[3],
        1,
        "an unproved cut must not reach Device Compile"
    );
    assert_eq!(host.compiled_host_claims.lock().unwrap().len(), 1);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn exact_device_host_cover_keeps_private_symbolic_tensors_inside_their_region() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "exact-device-host-private-symbol",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture and the synchronous counter callback
    // writes three values without retaining the supplied pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let stats = || {
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result
    };
    let (device, ledger, _) = deferred_region_provider(path, "negating");
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let input = graph.inputs()[0];
    let coords = graph.node(nonzero).outputs()[0].unwrap();
    let negated = graph.node(neg).outputs()[0].unwrap();
    let output = graph.outputs()[0];
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let host = linked_compile_only_cpu(&weights, limits);
    let build = |source: &Graph, host_offer, device_regions: Option<&[&[NodeId]]>| {
        // SAFETY: this fixture certifies independent ComputeInfos, and the
        // governed registration remains the same throughout compilation.
        unsafe {
            crate::InferenceSession::from_selected_device_regions(
                source,
                &weights,
                host.clone(),
                vec![host_offer],
                device.clone(),
                device_regions,
                0,
                &limits,
            )
        }
    };
    let host_offer = SourceRegionClaim {
        node_ids: vec![nonzero, shape],
        input_values: vec![negated],
        output_values: vec![output],
        lowered_work: None,
    };
    let cuts: &[&[NodeId]] = &[&[neg]];
    for requested in [Some(cuts), None] {
        let before = stats();
        let mut session = build(&graph, host_offer.clone(), requested)
            .expect("the Host region owns its private symbolic coordinates");
        let plan = session.heterogeneous_plan().unwrap();
        let [device_region, host_region] = plan.partitions.as_slice() else {
            panic!("keep the selected Device and Host regions");
        };
        assert!(device_region.is_compiled_device());
        assert_eq!(device_region.nodes, [neg]);
        assert_eq!(host_region.nodes, [nonzero, shape]);
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(plan.transfers[0].value, negated);
        for (value, count) in [(0., 0), (3., 1)] {
            let x = Tensor::from_f32(&[1], &[value]).unwrap();
            let outputs = session.run(&[("x", &x)]).unwrap();
            assert_eq!(outputs[0].to_vec_i64(), [1, count]);
        }
        assert_eq!(stats()[2], before[2] + 1);
    }

    let before = stats();
    let cuts: &[&[NodeId]] = &[&[neg, nonzero]];
    for requested in [Some(cuts), None] {
        let error = build(
            &graph,
            SourceRegionClaim {
                node_ids: vec![shape],
                input_values: vec![coords],
                output_values: vec![output],
                lowered_work: None,
            },
            requested,
        )
        .err()
        .expect("the same coordinates cannot become a cross-provider port");
        assert!(matches!(
            &error,
            SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("coords") && placement_summary.contains("symbolic shape")
        ));
    }
    assert_eq!(stats(), before, "reject the cut before querying the Device");

    let mut shared_symbol = graph.clone();
    let temporary = shared_symbol.create_named_value(
        "temporary",
        DataType::Float32,
        vec![graph.value(coords).shape()[1]],
    );
    let identity = shared_symbol.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(input)],
        vec![temporary],
    ));
    shared_symbol.replace_input(neg, 0, Some(temporary));
    let cuts: &[&[NodeId]] = &[&[identity, neg]];
    for requested in [Some(cuts), None] {
        let error = build(&shared_symbol, host_offer.clone(), requested)
            .err()
            .expect("fixed ports do not make a shared shape symbol private");
        assert!(matches!(
            &error,
            SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("spans selected regions")
        ));
    }
    assert_eq!(stats(), before);

    let error = build(
        &shared_symbol,
        host_offer.clone(),
        Some(&[&[identity], &[neg]]),
    )
    .err()
    .expect("a symbolic Device-to-Device port must also be rejected");
    assert!(matches!(
        &error,
        SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("temporary") && placement_summary.contains("symbolic shape")
    ));

    let mut unknown_rank = graph.clone();
    unknown_rank.value_mut(coords).clear_shape();
    let before = stats();
    let cuts: &[&[NodeId]] = &[&[neg]];
    for requested in [Some(cuts), None] {
        let mut session = build(&unknown_rank, host_offer.clone(), requested)
            .expect("the compiled Host region may own a typed tensor with private rank");
        assert!(session.graph().value(coords).tensor_shape().is_none());
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(plan.transfers[0].value, negated);
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(), [1, 1]);
    }
    assert_eq!(stats()[2], before[2] + 2);

    let before = stats();
    let cuts: &[&[NodeId]] = &[&[neg, nonzero]];
    for requested in [Some(cuts), None] {
        let error = build(
            &unknown_rank,
            SourceRegionClaim {
                node_ids: vec![shape],
                input_values: vec![coords],
                output_values: vec![output],
                lowered_work: None,
            },
            requested,
        )
        .err()
        .expect("the mixed cover cannot expose a tensor of unknown rank");
        assert!(matches!(
            &error,
            SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("coords") && placement_summary.contains("unknown rank")
        ));
    }
    assert_eq!(stats(), before);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn grouped_host_callback_keeps_one_session_and_releases_vetoed_candidates() {
    let group = crate::SharedWeightGroup::new("caller-admitted");
    let mut excluded = AcceleratorEp::new(vec![]);
    excluded.host_group_failure = Some("excluded compiler attached to the group");
    let excluded = Arc::new(excluded);
    let build = |admit| {
        let observed = group.clone();
        crate::InferenceSession::builder()
            .model_graph(primitive_add_relu_graph(), weights())
            .weight_sharing_group(&group)
            .execution_providers(
                crate::ExecutionProviderOrder::new(excluded.clone()).then(cpu_slot(1).provider),
            )
            .placement_control(PlacementControl::new().exclude_ep(EpId(0)))
            .compiled_host_placement(move |plan| {
                assert!(plan.is_compiled_host_cover());
                assert_eq!(observed.stats().unique_weights, 1);
                Ok(admit)
            })
            .build()
    };
    let first = build(true).expect("the eligible compiler can share an inline initializer");
    assert!(first.weight_sharing_group().unwrap().ptr_eq(&group));
    assert_eq!(group.stats().active_sessions, 1);
    assert!(build(false).is_err());
    assert_eq!(group.stats().active_sessions, 1);
    let mut second = build(true).unwrap();
    let backing = |session: &crate::InferenceSession| {
        let WeightRef::Inline(tensor) = session.graph().initializers().values().next().unwrap()
        else {
            panic!("expected inline bias")
        };
        tensor.clone()
    };
    assert!(Arc::ptr_eq(&backing(&first), &backing(&second)));
    drop(first);
    let x = Tensor::from_f32(&[4], &[2.; 4]).unwrap();
    assert_eq!(
        second.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [3., 0., 12., 0.]
    );
    drop(second);
    assert_eq!(group.stats().active_sessions, 0);
    assert_eq!(group.stats().unique_weights, 0);
}

#[test]
fn grouped_host_callback_attaches_the_issuing_fork_before_offers() {
    let graph = build_chain(&["Neg"]);
    let group = crate::SharedWeightGroup::new("private-host");
    let issuer = Arc::new(grouped_host_compiler(
        &graph,
        &graph.topological_order().unwrap(),
    ));
    let mut owner = AcceleratorEp::new(vec![]);
    owner.device = DeviceId::cpu();
    owner.host_compiler_forks = Some(Arc::default());
    owner.host_compiler_fork_result = Some(issuer.clone());
    owner.host_group_failure = Some("only the selected fork owns the compiled artifacts");
    let session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .weight_sharing_group(&group)
        .execution_provider(Arc::new(owner))
        .compiled_host_placement(|_| Ok(true))
        .build()
        .unwrap();
    assert_eq!(
        *issuer.host_search_events.as_ref().unwrap().lock().unwrap(),
        ["group", "offers"]
    );
    assert_eq!(issuer.compiled_host_claims.lock().unwrap().len(), 1);
    drop(session);
    assert_eq!(group.stats().active_sessions, 0);
}

#[test]
fn grouped_host_recovery_keeps_sole_and_ordered_compiler_ownership() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let group = crate::SharedWeightGroup::new("host-order");
    for split in [false, true] {
        let primary = Arc::new(grouped_host_compiler(
            &graph,
            if split { &nodes[..1] } else { &nodes },
        ));
        let mut order = crate::ExecutionProviderOrder::new(primary.clone());
        if split {
            order = order.then(Arc::new(grouped_host_compiler(&graph, &nodes[1..])));
        }
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(order)
            .weight_sharing_group(&group)
            .build();
        if split && !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(result.is_err());
        } else {
            let mut session = result.expect("group membership should preserve complete offers");
            let plan = session.heterogeneous_plan().unwrap();
            assert!(plan.is_compiled_host_cover());
            assert_eq!(plan.node_placement[&nodes[1]], EpId(u32::from(split)));
            assert_eq!(group.stats().active_sessions, 1);
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [1., 0., 3., 0.]
            );
        }
        assert_eq!(group.stats().active_sessions, 0);
    }
}

#[test]
fn grouped_host_fallback_joins_before_discovery_only_when_needed() {
    let mixed = crate::session_build::hetero_placement_env_enabled(true);
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let group = crate::SharedWeightGroup::new("host-fallback");
    for (count, fail) in [(2, true), (1, true), (1, false)] {
        let mut fallback = grouped_host_compiler(&graph, &nodes[1..]);
        fallback.host_group_failure = fail.then_some("fallback group mismatch");
        let fallback = Arc::new(fallback);
        let mut primary = grouped_host_compiler(&graph, &nodes[..count]);
        primary.automatic_host_fallback = Some(fallback.clone());
        let primary = Arc::new(primary);
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_provider(primary.clone())
            .weight_sharing_group(&group)
            .build();
        let events = fallback
            .host_search_events
            .as_ref()
            .unwrap()
            .lock()
            .unwrap();
        if count == 1 && !mixed {
            assert!(
                result.is_err(),
                "one compiler cannot cover the entire graph"
            );
            assert!(events.is_empty());
        } else if count == 1 && fail {
            let error = result.err().expect("a required group attachment failed");
            assert!(
                error.to_string().contains("fallback group mismatch"),
                "{error}"
            );
            assert_eq!(*events, ["group"]);
            assert!(primary.compiled_host_claims.lock().unwrap().is_empty());
        } else {
            let mut session = result.unwrap();
            if count == 2 {
                assert!(events.is_empty());
            } else {
                assert_eq!(*events, ["group", "retained"]);
            }
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [1., 0., 3., 0.]
            );
        }
        assert_eq!(group.stats().active_sessions, 0);
    }
}

#[test]
fn shared_closed_host_cover_preserves_backing_without_assuming_artifact_credit() {
    struct Packed;
    impl nxrt_ep_api::SharedEpWeightArtifact for Packed {
        fn byte_size(&self) -> usize {
            16
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }
    let group = crate::SharedWeightGroup::new("closed-host");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, Default::default());
    let graph = primitive_add_relu_graph();
    let (&bias, weight) = graph.initializers().iter().next().unwrap();
    let id = nxrt_ep_api::WeightId::from_digest(weights.content_digest(weight).unwrap());
    let sibling = group.attach_session("packed");
    sibling
        .get_or_compile_ep_weight::<_, nxrt_ep_api::EpError>(
            &cpu.shared_weight_namespace(),
            id,
            || Ok(Arc::new(Packed)),
        )
        .unwrap();

    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(primitive_add_relu_graph(), weights.clone())
            .weight_sharing_group(&group)
            .execution_provider(cpu.clone())
            .placement_control(control)
            .build()
    };
    let control = PlacementControl::new().require_exclusive(EpId(0));
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let first =
        build(control.clone()).expect("a closed Host region can use canonical initializers");
    let mut second = build(control.clone()).unwrap();
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert!(first.heterogeneous_plan().unwrap().is_compiled_host_cover());
    let backing = |s: &crate::InferenceSession| {
        let WeightRef::Inline(t) = &s.graph().initializers()[&bias] else {
            panic!("missing inline bias")
        };
        t.clone()
    };
    assert!(Arc::ptr_eq(&backing(&first), &backing(&second)));
    let report = &second.placement_plan().unwrap().ep_summaries[0];
    assert_eq!(report.assigned_weight_bytes, 16);
    assert_eq!(report.shared_weight_bytes_saved, 0);
    let budget = report.assigned_weight_bytes + report.assigned_activation_bytes;
    let rejected = build(control.clone().max_device_bytes(EpId(0), budget - 1))
        .err()
        .expect("a sibling pack cannot fund the closed compiler");
    assert!(
        rejected.to_string().contains("exceeds its budget"),
        "{rejected}"
    );
    drop(build(control.max_device_bytes(EpId(0), budget)).unwrap());
    drop((first, sibling));
    assert_eq!(group.stats().active_sessions, 1);
    assert_eq!(group.stats().ep_weight_artifacts, 0);
    let x = Tensor::from_f32(&[4], &[2.; 4]).unwrap();
    assert_eq!(
        second.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [3., 0., 12., 0.]
    );
    drop(second);
    assert_eq!(group.stats().active_sessions, 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn shared_closed_device_covers_keep_the_group_across_hard_pins_and_ordered_recovery() {
    let group = crate::SharedWeightGroup::new("closed-device");
    for (pinned, profile) in [
        (true, "negating"),
        (false, "ordered"),
        (false, "fail-compile"),
    ] {
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            "shared-device-cover",
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, profile);
        let weights = weights();
        let cpu: Arc<dyn ExecutionProvider> = if pinned {
            linked_compile_only_cpu(&weights, Default::default())
        } else {
            cpu_slot(1).provider
        };
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        let (mut graph, head) = deferred_device_graph();
        if pinned {
            graph.node_mut(head).set_domain("");
            graph.node_mut(head).set_op_type("Neg");
        }
        let intermediate = graph.outputs()[0];
        let b = graph.create_named_value("bias", DataType::Float32, static_shape([1]));
        graph.set_initializer(b, inline_f32(&[1], &[4.]));
        let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
        let tail = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(intermediate), Some(b)],
            vec![out],
        ));
        graph.set_outputs(vec![out]);
        let mut builder = crate::InferenceSession::builder()
            .weight_sharing_group(&group)
            .model_graph(graph, weights)
            .execution_providers(crate::ExecutionProviderOrder::new(cpu).then(device));
        if pinned {
            builder = builder.placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([head].into()), EpId(1))
                    .pin_region(crate::RegionSelector::Nodes([tail].into()), EpId(0)),
            );
        }
        let result = builder.build();
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(result.is_err());
            assert_eq!(stats()[3], 0);
        } else if profile == "fail-compile" {
            let error = result
                .err()
                .expect("accepted Device Compile must be terminal");
            assert!(
                error
                    .to_string()
                    .contains("injected Deferred Compile failure"),
                "{error}"
            );
        } else {
            let mut session = result.unwrap();
            let plan = session.heterogeneous_plan().unwrap();
            let [first, last] = plan.partitions.as_slice() else {
                panic!("expected two regions")
            };
            assert!(first.is_compiled_device());
            assert!(matches!(
                last.execution,
                PartitionExecution::CompiledHost(_)
            ));
            assert_eq!((first.ep, last.ep), (EpId(1), EpId(0)));
            assert_eq!(group.stats().active_sessions, 1);
            assert_eq!(group.stats().unique_weights, 1);
            let x = Tensor::from_f32(&[1], &[3.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [if pinned { 1. } else { 8. }]
            );
        }
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(group.stats().active_sessions, 0);
        assert_eq!(group.stats().unique_weights, 0);
    }
}
