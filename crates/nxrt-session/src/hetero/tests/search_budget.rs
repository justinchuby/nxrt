use super::*;

#[test]
fn host_first_preserves_the_last_probe_when_host_offers_split_a_shape_symbol() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "host-first-shape-relation-budget",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "negating");
    let (mut graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let coordinates = graph.node(nonzero).output_values().next().unwrap();
    let sibling_coordinates = graph.create_named_value(
        "sibling_coordinates",
        DataType::Int64,
        graph.value(coordinates).shape().to_vec(),
    );
    let sibling_shape =
        graph.create_named_value("sibling_shape", DataType::Int64, static_shape([2]));
    let input = graph.node(neg).output_values().next().unwrap();
    let sibling = graph.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(input)],
        vec![sibling_coordinates],
    ));
    let tail = graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(sibling_coordinates)],
        vec![sibling_shape],
    ));
    graph.add_output(sibling_shape);
    let graph = Arc::new(graph);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |nodes: &[NodeId]| {
        let members: Vec<_> = nodes
            .iter()
            .map(|&node| view.node_index(node).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &members, |index| members.contains(&index))
    };
    let mut host = AcceleratorEp::new(vec![]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_offers = Some(vec![
        offer(&[nonzero, shape]),
        offer(&[sibling, tail]),
        offer(&[nonzero, shape, sibling, tail]),
    ]);
    let host = Arc::new(host);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: host,
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: device,
    };
    let limits = OnnxLoadLimits::default();
    let build = DeviceBuild {
        shared_weights: None,
        limits: &limits,
        model_path: None,
        preparation: crate::PreparationOptions::Fixed,
        log_growing_symbols: false,
        resources: None,
    };
    let mut remaining = 1;
    let mut selected = None;
    SessionPlan::visit_pinned_device_host_covers(
        &graph,
        &weights(),
        [&host, &device],
        None,
        PinnedDeviceHostAssignment::Trial {
            owners: &HashMap::from([(shape, host.ep)]),
            order: DeviceHostTrialOrder::HostFirst,
        },
        &build,
        &mut remaining,
        |_, _| true,
        |plan| {
            selected = Some(plan);
            Ok(false)
        },
    )
    .unwrap();
    let plan = selected.expect("a shared Host shape symbol must not spend the last Device probe");
    let [device, host] = plan.partitions.as_slice() else {
        panic!("the shared symbol must stay private to one Host region");
    };
    assert_eq!(device.nodes, [neg]);
    assert_eq!(host.nodes, [nonzero, shape, sibling, tail]);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, input);
    assert_eq!(remaining, 0);
    assert_eq!(stats()[3], 0);
}

#[test]
fn host_first_saves_the_last_probe_for_a_bindable_complement() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "host-first-bindable-complement",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "negating");
    let (mut graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let coordinates = graph.node(nonzero).output_values().next().unwrap();
    graph.value_mut(coordinates).set_shape(static_shape([1, 0]));
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |nodes: &[NodeId]| {
        let members: Vec<_> = nodes
            .iter()
            .map(|&node| view.node_index(node).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &members, |index| members.contains(&index))
    };
    let mut host = AcceleratorEp::new(vec![]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_offers = Some(vec![offer(&[shape]), offer(&[nonzero, shape])]);
    let host = Arc::new(host);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: host,
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: device,
    };
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let build = DeviceBuild {
        shared_weights: None,
        limits: &limits,
        model_path: None,
        preparation: crate::PreparationOptions::Fixed,
        log_growing_symbols: false,
        resources: None,
    };
    let mut remaining = 1;
    let mut selected = None;
    let graph = Arc::new(graph);
    let owners = HashMap::from([(shape, host.ep)]);
    SessionPlan::visit_pinned_device_host_covers(
        &graph,
        &weights,
        [&host, &device],
        None,
        PinnedDeviceHostAssignment::Trial {
            owners: &owners,
            order: DeviceHostTrialOrder::HostFirst,
        },
        &build,
        &mut remaining,
        |_, _| true,
        |plan| {
            selected = Some(plan);
            Ok(false)
        },
    )
    .unwrap();
    let plan = selected.expect("the unbindable first complement must not spend the last probe");
    assert_eq!(remaining, 0);
    assert_eq!(
        plan.node_placement,
        HashMap::from([(neg, device.ep), (nonzero, host.ep), (shape, host.ep)])
    );
    let mut remaining = 1;
    let error = SessionPlan::visit_pinned_device_host_covers(
        &graph,
        &weights,
        [&host, &device],
        None,
        PinnedDeviceHostAssignment::Required(&owners),
        &build,
        &mut remaining,
        |_, _| true,
        |_| -> Result<bool> { panic!("an unbindable required complement is terminal") },
    )
    .unwrap_err();
    assert!(
        matches!(&error, SessionError::Ep(EpError::KernelFailed(reason))
            if reason.contains("declined proposed Device region") && reason.contains("empty or oversized")),
        "{error:?}"
    );
    assert_eq!(remaining, 0);
    let mut portable = graph.as_ref().clone();
    portable
        .value_mut(coordinates)
        .set_shape(static_shape([1, 1]));
    let mut call = portable.node_mut(nonzero);
    call.set_domain("test.local");
    call.set_op_type("LocalNonZero");
    let function = nxrt_loader::build_model_function(
        &onnx::FunctionProto {
            domain: "test.local".into(),
            name: "LocalNonZero".into(),
            input: vec!["x".into()],
            output: vec!["y".into()],
            opset_import: vec![onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 29,
            }],
            node: vec![onnx::NodeProto {
                op_type: "NonZero".into(),
                input: vec!["x".into()],
                output: vec!["y".into()],
                ..Default::default()
            }],
            ..Default::default()
        },
        Some(12),
        Arc::from([]),
    )
    .unwrap();
    portable.set_opset_import("test.local", 1);
    portable.model_functions.insert(function.key(), function);
    let mut remaining = 1;
    let mut selected = None;
    SessionPlan::visit_pinned_device_host_covers(
        &Arc::new(portable),
        &weights,
        [&host, &device],
        None,
        PinnedDeviceHostAssignment::Trial {
            owners: &owners,
            order: DeviceHostTrialOrder::HostFirst,
        },
        &build,
        &mut remaining,
        |_, _| true,
        |plan| {
            selected = Some(plan);
            Ok(false)
        },
    )
    .unwrap();
    assert_eq!(
        selected
            .expect("a portable call must not spend the last Device probe")
            .node_placement,
        plan.node_placement,
    );
    assert_eq!(remaining, 0);
    assert_eq!(stats()[3], 0);
}

#[test]
fn automatic_device_cuts_keep_budget_for_bindable_offers() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "automatic-device-fixed-offer-budget",
        "plugin_ordered_regions.c",
    );
    let (plugin, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: the matching fixture image owns this synchronous no-argument hook.
    unsafe {
        let image = libloading::Library::new(&path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let count = graph.intern_symbol("count");
    let coordinate_shape = vec![nxrt_ir::Dim::Static(1), nxrt_ir::Dim::Symbolic(count)];
    let mut coordinate = graph.create_value(DataType::Int64, coordinate_shape.clone());
    let mut coordinates = vec![coordinate];
    graph.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(x)],
        vec![coordinate],
    ));
    for _ in 0..crate::plugin_provider::MAX_OPTIONAL_DEVICE_REGION_PROBES {
        let next = graph.create_value(DataType::Int64, coordinate_shape.clone());
        coordinates.push(next);
        graph.insert_node(Node::new(
            NodeId(0),
            "Neg",
            vec![Some(coordinate)],
            vec![next],
        ));
        coordinate = next;
    }
    let shape = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(coordinate)],
        vec![shape],
    ));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let fixed = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));
    graph.set_outputs(vec![shape, y]);
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let check = |graph: &Graph, boundary: &str| {
        let crate::plugin_provider::DeviceOffers::Cuts { offers, .. } = plugin
            .automatic_device_offers(
                graph,
                &resolver,
                None,
                DeviceCoverPolicy::SuppliedHostCompiler,
                true,
                crate::plugin_provider::WholeDeviceAdmission::Probe,
            )
            .unwrap()
        else {
            panic!("the plugin cannot own the whole source");
        };
        let [accepted] = offers.as_slice() else {
            panic!("{boundary} raw cuts must not exhaust the bindable offer's probe budget");
        };
        assert_eq!(accepted.claim().node_ids, [fixed]);
        assert_eq!(accepted.claim().input_values, [x]);
        assert_eq!(accepted.claim().output_values, [y]);
    };
    check(&graph, "symbolic");
    for value in coordinates {
        graph.value_mut(value).set_shape(static_shape([1, 0]));
    }
    check(&graph, "empty");
    assert_eq!(stats()[3], 0);
}

#[test]
fn automatic_device_cuts_keep_budget_for_verified_function_members() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "automatic-device-function-budget",
        "plugin_ordered_regions.c",
    );
    let (plugin, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: the matching fixture owns this synchronous no-argument hook.
    unsafe {
        let image = libloading::Library::new(&path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("custom.domain", 1);
    let function = add_relu_body("Neg", None);
    graph.model_functions.insert(function.key(), function);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([4]));
    graph.set_inputs(vec![x, bias]);
    let mut input = x;
    for _ in 0..crate::plugin_provider::MAX_OPTIONAL_DEVICE_REGION_PROBES {
        let output = graph.create_value(DataType::Float32, static_shape([4]));
        let mut call = Node::new(
            NodeId(0),
            "Neg",
            vec![Some(input), Some(bias)],
            vec![output],
        );
        call.set_domain("custom.domain");
        graph.insert_node(call);
        input = output;
    }
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let fixed = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(input)], vec![y]));
    graph.set_outputs(vec![y]);
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let crate::plugin_provider::DeviceOffers::Cuts { offers, .. } = plugin
        .automatic_device_offers(
            &graph,
            &resolver,
            None,
            DeviceCoverPolicy::SuppliedHostCompiler,
            true,
            crate::plugin_provider::WholeDeviceAdmission::Probe,
        )
        .unwrap()
    else {
        panic!("portable function calls are not a complete Device program");
    };
    let [accepted] = offers.as_slice() else {
        panic!("unverified live calls must not exhaust the bindable offer's probe budget");
    };
    assert_eq!(accepted.claim().node_ids, [fixed]);
    assert_eq!(accepted.claim().input_values, [input]);
    assert_eq!(accepted.claim().output_values, [y]);
    assert_eq!(stats()[3], 0);

    let limits = OnnxLoadLimits::default();
    let host = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(plugin.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: host,
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: device,
    };
    let build = DeviceBuild {
        shared_weights: None,
        limits: &limits,
        model_path: None,
        preparation: crate::PreparationOptions::Fixed,
        log_growing_symbols: false,
        resources: None,
    };
    let mut remaining = 2;
    let mut selected = None;
    SessionPlan::visit_pinned_device_host_covers(
        &Arc::new(graph),
        &weights,
        [&host, &device],
        None,
        PinnedDeviceHostAssignment::Trial {
            owners: &HashMap::new(),
            order: DeviceHostTrialOrder::DeviceFirstOnly,
        },
        &build,
        &mut remaining,
        |_, _| true,
        |plan| {
            selected = Some(plan);
            Ok(false)
        },
    )
    .unwrap();
    let plan = selected.expect("Device-first must reserve only the verified offer's confirmation");
    assert_eq!(remaining, 0);
    let [host_region, device_region] = plan.partitions.as_slice() else {
        panic!("portable calls stay together on Host and feed the Device");
    };
    assert_eq!(host_region.ep, host.ep);
    assert_eq!(device_region.ep, device.ep);
    assert_eq!(device_region.nodes, [fixed]);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, input);
    assert_eq!(stats()[3], 0);
}

#[test]
fn automatic_device_discovery_skips_the_exact_runtime_without_bindable_cuts() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "automatic-device-no-bindable-cuts",
        "plugin_ordered_regions.c",
    );
    let (plugin, _, _) = deferred_region_provider(path.clone(), "negating");
    let graph = private_symbolic_host_graph();
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    // SAFETY: the fixture owns this callback, which writes exactly three counters.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts = || {
        let mut counts = [0; 3];
        unsafe {
            image
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                .unwrap()(counts.as_mut_ptr());
        }
        counts
    };
    let before = counts();
    let crate::plugin_provider::DeviceOffers::Cuts { offers, .. } = plugin
        .automatic_device_offers(
            &graph,
            &resolver,
            None,
            DeviceCoverPolicy::SuppliedHostCompiler,
            true,
            crate::plugin_provider::WholeDeviceAdmission::Probe,
        )
        .unwrap()
    else {
        panic!("the Host-only source must not compile on Device");
    };
    assert!(offers.is_empty());
    let after = counts();
    assert_eq!(
        (
            after[0] - before[0],
            after[1] - before[1],
            after[2] - before[2]
        ),
        (2, 2, 0),
        "whole and proposal queries must not open an unused exact runtime",
    );
}

#[test]
fn automatic_device_cuts_do_not_repeat_a_declined_singleton() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "automatic-device-declined-singleton",
        "plugin_ordered_regions.c",
    );
    let (plugin, _, _) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the fixture and the callbacks match its C ABI.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    unsafe {
        image
            .get::<unsafe extern "C" fn(u8)>(b"fixture_decline_raw_only_node\0")
            .unwrap()(0);
    }

    // The fixture advertises only the first Neg on the whole graph. Exact
    // confirmation declines it, but the unadvertised second Neg can run.
    let mut graph = build_chain(&["Neg", "Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    graph.node_mut(nodes[0]).set_name("raw_only");
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let crate::plugin_provider::DeviceOffers::Cuts { offers, .. } = plugin
        .automatic_device_offers(
            &graph,
            &resolver,
            None,
            DeviceCoverPolicy::SuppliedHostCompiler,
            true,
            crate::plugin_provider::WholeDeviceAdmission::Probe,
        )
        .unwrap()
    else {
        panic!("the plugin can only cover part of the source");
    };
    let [accepted] = offers.as_slice() else {
        panic!("the unadvertised Neg remains eligible");
    };
    assert_eq!(accepted.claim().node_ids, [nodes[1]]);

    let mut counts = [0; 3];
    unsafe {
        image
            .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
            .unwrap()(counts.as_mut_ptr());
    }
    assert_eq!(
        counts[1], 5,
        "do not re-probe the identical declined singleton"
    );
    assert_eq!(
        counts[0], 3,
        "whole and proposal queries plus one shared exact runtime"
    );
    assert_eq!(counts[2], 0);
}

#[test]
fn governed_device_confirms_a_whole_hint_with_narrower_initializer_scope() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "automatic-device-narrower-initializers",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "negating");
    let provider = provider.with_mixed_device_placement(0).unwrap();
    let mut graph = build_chain(&["Neg"]);
    let orphan = graph.create_named_value("orphan", DataType::Float32, static_shape([1]));
    graph.set_initializer(
        orphan,
        WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims: vec![1],
        },
    );
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let crate::plugin_provider::DeviceOffers::Cuts { offers, .. } = provider
        .automatic_device_offers(
            &graph,
            &resolver,
            None,
            DeviceCoverPolicy::SuppliedHostCompiler,
            true,
            crate::plugin_provider::WholeDeviceAdmission::Probe,
        )
        .unwrap()
    else {
        panic!("whole-program validation must reject the unresolved initializer");
    };
    let [offer] = offers.as_slice() else {
        panic!("the isolated cut does not need the unreferenced initializer");
    };
    assert_eq!(offer.claim().node_ids, graph.topological_order().unwrap());
    assert_eq!(offer.claim().input_values, graph.inputs());
    assert_eq!(offer.claim().output_values, graph.outputs());
    assert_eq!(
        SourceRegionClaim::query(&provider, &graph, &resolver, None).unwrap(),
        [offer.claim().clone()],
    );
    assert_eq!(stats()[3], 0);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

fn retained_device_pair_graph(path: &Path) -> Graph {
    // SAFETY: the test owns this fixture image and the hook takes no arguments.
    unsafe {
        let image = libloading::Library::new(path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_retained_neg_identity\0")
            .unwrap()();
    }
    let mut graph = build_chain(&["Neg", "Neg", "Identity", "Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    for (node, name) in graph.topological_order().unwrap().into_iter().zip([
        "seed",
        "paired_neg",
        "paired_identity",
    ]) {
        graph.node_mut(node).set_name(name);
    }
    graph
}

#[test]
fn automatic_device_recovery_can_discover_a_fused_uncovered_remainder() {
    check_device_remainder(false);
}

#[test]
fn ordered_device_recovery_resumes_fused_remainder_only_for_original_source() {
    check_device_remainder(true);
}

fn check_device_remainder(ordered: bool) {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        if ordered {
            "ordered-device-provider-remainder"
        } else {
            "automatic-device-provider-remainder"
        },
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path.clone(), "negating");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut host = AcceleratorEp::new(vec!["Relu"]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(ModelPathLog::default());
    host.return_host_artifact = true;
    host.inner = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_host_region_compiler(caller_bound_compiler(&weights, limits));
    let host: Arc<dyn ExecutionProvider> = Arc::new(host);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone()).unwrap(),
    );
    let graph = retained_device_pair_graph(&path);
    let [seed, neg, identity, tail] = graph.topological_order().unwrap().try_into().unwrap();

    let mut session = if ordered {
        let graph = Arc::new(graph);
        let registered: Arc<dyn ExecutionProvider> = device.clone();
        let build = DeviceBuild::explicit(&limits);
        let mut saved = None;
        // SAFETY: the fixture supports independent Compile batches and the
        // only admitted Device kernels are Neg and Neg followed by Identity.
        let probe = unsafe {
            SessionPlan::build_automatic_for_session(
                RegionSource::Session(&graph),
                &weights,
                host.clone(),
                registered.clone(),
                0,
                &build,
                DeviceCoverPolicy::DeviceOnly(EpId(1)),
                DeviceSearch::Record(&mut saved),
            )
        };
        assert!(matches!(
            probe,
            Err(SessionError::Optimize(
                nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
            ))
        ));
        let saved = saved.unwrap();
        let cuts = saved.cuts.as_ref().unwrap();
        assert_eq!(cuts.initial_count, 1);
        assert_eq!(cuts.admissions.len(), 2);
        assert_eq!(stats()[3], 0);
        let complete = DeviceCoverPolicy::AllowHostCompilerFork {
            host: EpId(0),
            device: EpId(1),
            optional: true,
        };
        let source = RegionSource::Session(&graph);
        let wrong_slot = DeviceCoverPolicy::AllowHostCompilerFork {
            host: EpId(0),
            device: EpId(2),
            optional: true,
        };
        assert!(
            saved
                .check(&source, &weights, &registered, wrong_slot, None)
                .is_err()
        );
        let foreign = Arc::new(graph.as_ref().clone());
        assert!(
            saved
                .check(
                    &RegionSource::Session(&foreign),
                    &weights,
                    &registered,
                    complete,
                    None
                )
                .is_err()
        );
        assert!(
            saved
                .check(
                    &source,
                    &Arc::new(WeightStore::new()),
                    &registered,
                    complete,
                    None
                )
                .is_err()
        );
        let different: Arc<dyn ExecutionProvider> = fixture.clone();
        assert!(
            saved
                .check(&source, &weights, &different, complete, None)
                .is_err()
        );
        assert!(
            saved
                .check(
                    &source,
                    &weights,
                    &registered,
                    complete,
                    Some(Path::new("changed.onnx"))
                )
                .is_err()
        );
        // SAFETY: same image and source as the Device-only attempt above.
        let plan = unsafe {
            SessionPlan::build_automatic_for_session(
                source,
                &weights,
                host,
                registered,
                0,
                &build,
                complete,
                DeviceSearch::Resume(&saved),
            )
        }
        .unwrap()
        .expect("the original Host should complete the refined cover");
        crate::InferenceSession::from_region_plan(plan)
    } else {
        // SAFETY: each fixture Compile returns the fixed unary ComputeInfo for
        // either Neg or the equivalent Neg -> Identity region.
        unsafe {
            crate::InferenceSession::try_from_device_regions(
                &graph, &weights, host, device, 0, &limits,
            )
        }
        .unwrap()
        .expect("the provider must see the fused remainder that no singleton or Host offer covers")
    };
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| (part.is_compiled_device(), part.nodes.as_slice()))
            .collect::<Vec<_>>(),
        [
            (true, &[seed][..]),
            (true, &[neg, identity][..]),
            (false, &[tail][..])
        ]
    );
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(stats()[3], 2);
    let input = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [3.]);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn device_first_discovery_recovers_fused_regions_around_a_host_pin() {
    check_device_first_recovery_around_host_pin(false);
}

#[test]
fn device_first_host_pin_recovery_reuses_confirmed_and_declined_raw_cuts() {
    check_device_first_recovery_around_host_pin(true);
}

fn check_device_first_recovery_around_host_pin(with_prior_hints: bool) {
    let label = if with_prior_hints {
        "pinned-device-remainder-reuses-raw-cuts"
    } else {
        "pinned-device-provider-remainder"
    };
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        label,
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path.clone(), "negating");
    let mut graph = retained_device_pair_graph(&path);
    let [seed, neg, identity, tail] = graph.topological_order().unwrap().try_into().unwrap();
    // SAFETY: this test owns the image and the fixture hooks have the declared ABI.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    let independent = if with_prior_hints {
        unsafe {
            image
                .get::<unsafe extern "C" fn()>(b"fixture_offer_retained_neg_identity_with_hints\0")
                .unwrap()();
        }
        graph.node_mut(tail).set_name("hinted_relu");
        let output =
            graph.create_named_value("independent_output", DataType::Float32, static_shape([1]));
        let mut node = Node::new(
            NodeId(0),
            "Neg",
            vec![Some(graph.inputs()[0])],
            vec![output],
        );
        node.name = "independent".into();
        graph.add_output(output);
        Some(graph.insert_node(node))
    } else {
        None
    };
    let graph = Arc::new(graph);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let singleton = |id| {
        let index = view.node_index(id).unwrap();
        SourceRegionClaim::from_membership(&view, &[index], |node| node == index)
    };
    let mut host = AcceleratorEp::new(vec!["Neg", "Relu"]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_retained_offers = Some(vec![singleton(seed), singleton(tail)]);
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(host),
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.provider.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        ),
    };
    let limits = OnnxLoadLimits::default();
    let mut remaining = if with_prior_hints { 6 } else { 3 };
    let counters =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let counts = || {
        let mut counters_out = [0; 3];
        unsafe { counters(counters_out.as_mut_ptr()) };
        counters_out
    };
    let before = counts();
    let mut selected = None;
    SessionPlan::visit_pinned_device_host_covers(
        &graph,
        &weights(),
        [&host, &device],
        None,
        PinnedDeviceHostAssignment::Trial {
            owners: &HashMap::from([(seed, host.ep)]),
            order: DeviceHostTrialOrder::DeviceFirstOnly,
        },
        &DeviceBuild {
            shared_weights: None,
            limits: &limits,
            model_path: None,
            preparation: crate::PreparationOptions::Fixed,
            log_growing_symbols: false,
            resources: None,
        },
        &mut remaining,
        |_, _| true,
        |plan| {
            selected = Some(plan);
            Ok(false)
        },
    )
    .unwrap();
    let plan = selected.expect("the provider must see the Device pair without the Host pin");
    let mut expected = HashMap::from([
        (seed, host.ep),
        (neg, device.ep),
        (identity, device.ep),
        (tail, host.ep),
    ]);
    if let Some(independent) = independent {
        expected.insert(independent, device.ep);
    }
    assert_eq!(plan.node_placement, expected);
    assert!(
        plan.partitions
            .iter()
            .any(|part| part.is_compiled_device() && part.nodes == [neg, identity])
    );
    assert_eq!(remaining, 0);
    let after = counts();
    assert_eq!(
        std::array::from_fn(|i| after[i] - before[i]),
        if with_prior_hints {
            [4, 6, 0]
        } else {
            [3, 3, 0]
        },
        "only new cuts should be confirmed after the projected queries"
    );
    assert_eq!(stats()[3], 0);
}

#[test]
fn device_first_retry_reserves_probes_for_required_remainders() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-device-required-remainder",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the image and both hooks take no arguments.
    unsafe {
        let image = libloading::Library::new(&path).unwrap();
        for hook in [
            c"fixture_offer_retained_neg_identity",
            c"fixture_offer_all_profile_nodes",
        ] {
            image
                .get::<unsafe extern "C" fn()>(hook.to_bytes_with_nul())
                .unwrap()();
        }
    }

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, background, stem, middle, bridge, second, y] =
        ["x", "background", "stem", "middle", "bridge", "second", "y"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![background, y]);
    let [optional, seed, neg, identity, next_neg, tail] = [
        ("Neg", "optional", x, background),
        ("Neg", "seed", x, stem),
        ("Neg", "paired_neg", stem, middle),
        ("Identity", "paired_identity", middle, bridge),
        ("Neg", "remainder_neg", bridge, second),
        ("Relu", "tail", second, y),
    ]
    .map(|(op, name, input, output)| {
        let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
        node.name = name.into();
        graph.insert_node(node)
    });
    assert_eq!(graph.topological_order().unwrap()[0], optional);
    let graph = Arc::new(graph);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let mut host = AcceleratorEp::new(vec!["Neg", "Relu"]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_retained_offers = Some(
        [optional, seed, tail]
            .into_iter()
            .map(|id| {
                let index = view.node_index(id).unwrap();
                SourceRegionClaim::from_membership(&view, &[index], |node| node == index)
            })
            .collect(),
    );
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(host),
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.provider.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        ),
    };
    let limits = OnnxLoadLimits::default();
    let mut remaining = 4;
    let mut selected = None;
    SessionPlan::visit_pinned_device_host_covers(
        &graph,
        &weights(),
        [&host, &device],
        None,
        PinnedDeviceHostAssignment::Trial {
            owners: &HashMap::from([(seed, host.ep), (neg, device.ep), (next_neg, device.ep)]),
            order: DeviceHostTrialOrder::DeviceFirstOnly,
        },
        &DeviceBuild {
            shared_weights: None,
            limits: &limits,
            model_path: None,
            preparation: crate::PreparationOptions::Fixed,
            log_growing_symbols: false,
            resources: None,
        },
        &mut remaining,
        |_, _| true,
        |plan| {
            selected = Some(plan);
            Ok(false)
        },
    )
    .unwrap();
    let plan = selected.expect("the optional remainder must not take the required Device probe");
    assert_eq!(
        plan.node_placement,
        HashMap::from([
            (optional, host.ep),
            (seed, host.ep),
            (neg, device.ep),
            (identity, device.ep),
            (next_neg, device.ep),
            (tail, host.ep),
        ])
    );
    assert_eq!(remaining, 0);
    assert_eq!(stats()[3], 0);
}

#[test]
fn automatic_device_coalescing_does_not_repeat_a_declined_raw_pair() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "automatic-device-declined-pair",
        "plugin_ordered_regions.c",
    );
    let (plugin, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: the per-test fixture image supplies both synchronous callbacks.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    let confirmations = unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_neg_pair_only_on_source\0")
            .unwrap()();
        image
            .get::<unsafe extern "C" fn() -> usize>(b"fixture_neg_pair_confirmations\0")
            .unwrap()
    };
    let graph = build_chain(&["Neg", "Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let crate::plugin_provider::DeviceOffers::Cuts { offers, .. } = plugin
        .automatic_device_offers(
            &graph,
            &resolver,
            None,
            DeviceCoverPolicy::SuppliedHostCompiler,
            true,
            crate::plugin_provider::WholeDeviceAdmission::Probe,
        )
        .unwrap()
    else {
        panic!("the fixture must decline whole Device coverage");
    };
    assert_eq!(
        offers
            .iter()
            .map(|offer| offer.claim().node_ids.as_slice())
            .collect::<Vec<_>>(),
        [&nodes[..1], &nodes[1..2]],
    );
    // SAFETY: the image and its counter symbol stay live through the call.
    assert_eq!(
        unsafe { confirmations() },
        1,
        "coalescing must not repeat the same declined pair"
    );
    assert_eq!(stats()[3], 0);
}

#[test]
fn mixed_device_provider_query_returns_confirmed_offers_after_whole_decline() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "governed-source-offers",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path.clone(), "negating");
    let mut graph = build_chain(&["Neg", "Neg", "Relu"]);
    let [neg, hidden, _] = graph.topological_order().unwrap().try_into().unwrap();
    graph.node_mut(neg).set_name("raw_only");
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    assert!(
        SourceRegionClaim::query(fixture.as_ref(), &graph, &resolver, None)
            .unwrap()
            .is_empty(),
        "whole-only registration must not offer partial regions"
    );
    let provider = Arc::new(fixture.with_mixed_device_placement(0).unwrap());
    assert!(
        provider
            .strict_device_region_offers(&graph, &resolver, None, &[])
            .unwrap()
            .is_empty(),
        "explicit whole-program discovery retains its original contract"
    );
    let offers = SourceRegionClaim::query(provider.as_ref(), &graph, &resolver, None).unwrap();
    let [offer] = offers.as_slice() else {
        panic!("expected the provider's confirmed Neg region, got {offers:?}");
    };
    assert_eq!(offer.node_ids, [neg]);
    assert_eq!(offer.input_values, graph.inputs());
    assert_eq!(
        offer.output_values,
        graph.node(hidden).input_values().collect::<Vec<_>>()
    );
    // SAFETY: the test owns the matching image and the hook's argument has the fixture ABI.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    unsafe {
        image
            .get::<unsafe extern "C" fn(u8)>(b"fixture_decline_raw_only_node\0")
            .unwrap()(0);
    }
    assert!(
        SourceRegionClaim::query(provider.as_ref(), &graph, &resolver, None)
            .unwrap()
            .is_empty(),
        "a declined raw hint does not authorize itself or the unproposed Neg"
    );
    let retained = [&[neg][..]];
    assert!(
        provider
            .strict_device_region_offers(&graph, &resolver, None, &retained)
            .unwrap()
            .is_empty(),
        "the retained-region complement cannot compile as a single cut"
    );
    let residual = SourceRegionClaim::query_with_retained_regions(
        provider.as_ref(),
        &graph,
        &resolver,
        None,
        &retained,
    )
    .unwrap();
    let [offer] = residual.as_slice() else {
        panic!("expected the provider to offer the Neg in the remainder, got {residual:?}");
    };
    assert_eq!(offer.node_ids, [hidden]);
    assert_eq!(
        offer.input_values,
        graph.node(hidden).input_values().collect::<Vec<_>>()
    );
    assert_eq!(
        offer.output_values,
        graph.node(hidden).output_values().collect::<Vec<_>>()
    );
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let budget = crate::plugin_provider::MAX_OPTIONAL_DEVICE_REGION_PROBES;
    let many = build_chain(&["Neg"; crate::plugin_provider::MAX_OPTIONAL_DEVICE_REGION_PROBES + 1]);
    let order = many.topological_order().unwrap();
    let bounded = SourceRegionClaim::query(provider.as_ref(), &many, &resolver, None).unwrap();
    assert_eq!(
        bounded
            .iter()
            .map(|offer| offer.node_ids[0])
            .collect::<Vec<_>>(),
        order[..budget],
        "whole-source raw discovery preserves the full confirmation budget"
    );
    assert_eq!(stats()[3], 0);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn governed_device_query_confirms_a_whole_membership_with_distinct_ports() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "governed-whole-membership-with-distinct-ports",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let provider =
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu_slot(0).provider)
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap();
    let mut graph = build_chain(&["Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let input = graph.inputs()[0];
    let extent = graph.intern_symbol("unused_extent");
    let unused = graph.create_named_value("unused", DataType::Float32, vec![extent.into()]);
    graph.set_inputs(vec![unused, input]);
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    assert!(
        provider
            .strict_device_region_offers(&graph, &resolver, None, &[])
            .unwrap()
            .is_empty(),
        "the full declared Device boundary still requires a static unused input"
    );

    let offers = SourceRegionClaim::query(&provider, &graph, &resolver, None).unwrap();
    let [offer] = offers.as_slice() else {
        panic!("expected an offer limited to the referenced ports, got {offers:?}");
    };
    assert_eq!(offer.node_ids, graph.topological_order().unwrap());
    assert_eq!(offer.input_values, [input]);
    assert_eq!(offer.output_values, graph.outputs());
    assert_eq!(stats()[3], 0);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let neg = offer.node_ids[0];
    let intermediate = graph.outputs()[0];
    let output = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    let relu = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(intermediate)],
        vec![output],
    ));
    graph.set_outputs(vec![output]);

    let mut consumed = graph.clone();
    consumed.set_node_inputs(neg, vec![Some(unused)]);
    assert!(matches!(
        validate_device_source(&consumed, &provider),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("unused")
    ));
    let built = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_provider(Arc::new(provider))
        .build();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(built.is_err(), "opting out still forbids Host completion");
        assert_eq!(stats()[3], 0);
        return;
    }
    let mut session = built.expect("an unused symbolic input must not block a fixed mixed cover");
    let plan = session.heterogeneous_plan().unwrap();
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected Device Neg followed by Host Relu");
    };
    assert!(device.is_compiled_device());
    assert_eq!(device.nodes, [neg]);
    assert_eq!(device.inputs, [input]);
    assert_eq!(host.nodes, [relu]);
    assert!(session.inputs().iter().any(|port| port.name == "unused"));
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert!(
        session
            .run(&[("x", &x)])
            .unwrap_err()
            .to_string()
            .contains("missing required graph input 'unused'")
    );
    let before = stats();
    for (n, value, expected) in [(2, -3., 3.), (3, 5., 0.)] {
        let unused = Tensor::from_f32(&[n], &vec![7.; n]).unwrap();
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("unused", &unused), ("x", &x)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
    }
    assert_eq!(stats()[1] - before[1], 2 * size_of::<f32>());
    assert_eq!(stats()[3], 1);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn governed_device_query_batches_declined_remainders_beside_confirmed_cuts() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "governed-partial-remainder",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, _) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the fixture and the synchronous hook writes three counters.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    let counters =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let counts = || {
        let mut stats = [0; 3];
        unsafe { counters(stats.as_mut_ptr()) };
        stats
    };

    let provider = fixture.with_mixed_device_placement(0).unwrap();
    let graph = build_chain(&[
        "Neg", "Identity", "Neg", "Relu", "Identity", "Neg", "Relu", "Identity", "Neg",
    ]);
    let [
        first,
        host,
        recovered,
        _,
        middle_host,
        later_recovered,
        _,
        last_host,
        last,
    ] = graph.topological_order().unwrap().try_into().unwrap();
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let retained = [&[host][..], &[middle_host][..], &[last_host][..]];
    let before = counts();
    let offers = SourceRegionClaim::query_with_retained_regions(
        &provider, &graph, &resolver, None, &retained,
    )
    .unwrap();
    let [intact, later, extra, later_extra] = offers.as_slice() else {
        panic!("keep both accepted cuts and recover inside both declined cuts, got {offers:?}");
    };
    assert_eq!(intact.node_ids, [first]);
    assert_eq!(later.node_ids, [last]);
    for (offer, predecessor, member) in [
        (extra, host, recovered),
        (later_extra, middle_host, later_recovered),
    ] {
        assert_eq!(offer.node_ids, [member]);
        assert_eq!(
            offer.input_values,
            graph.node(predecessor).output_values().collect::<Vec<_>>()
        );
        assert_eq!(
            offer.output_values,
            graph.node(member).output_values().collect::<Vec<_>>()
        );
    }
    let after = counts();
    assert_eq!(
        std::array::from_fn(|i| after[i] - before[i]),
        [3, 8, 0],
        "one factory each for initial confirmation, declined-remainder proposals, and recovered confirmation"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn device_recovery_does_not_repeat_a_decline_when_only_weight_order_changes() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "governed-reordered-source-weights",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, _) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: the test owns the live fixture and both hooks match its ABI.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_reordered_owned_remainder\0")
            .unwrap()();
    }
    let counters =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let counts = || {
        let mut stats = [0; 3];
        unsafe { counters(stats.as_mut_ptr()) };
        stats
    };
    let provider = fixture.with_mixed_device_placement(0).unwrap();
    let mut graph = build_chain(&["Identity", "Add", "Add"]);
    let [host, first, last] = graph.topological_order().unwrap().try_into().unwrap();
    for (node, name) in [(first, "w1"), (last, "w2")] {
        let weight = graph.create_named_value(name, DataType::Float32, static_shape([4]));
        graph.set_initializer(weight, inline_f32(&[4], &[1.; 4]));
        let x = graph.node(node).inputs()[0];
        graph.set_node_inputs(node, vec![Some(weight), x]);
    }
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let before = counts();
    let offers = SourceRegionClaim::query_with_retained_regions(
        &provider,
        &graph,
        &resolver,
        None,
        &[&[host]],
    )
    .unwrap();
    assert!(offers.is_empty());
    let after = counts();
    assert_eq!(
        std::array::from_fn(|i| after[i] - before[i]),
        [2, 2, 0],
        "an exact decline and a raw whole remainder hint with identical invocation ports"
    );

    let input = graph.inputs()[0];
    let mut inputs = graph.node(first).inputs().to_vec();
    inputs[1] = Some(input);
    graph.set_node_inputs(first, inputs);
    graph.remove_node(host);

    let automatic_counts = |graph: &Graph| {
        let before = counts();
        let crate::plugin_provider::DeviceOffers::Cuts { offers, .. } = provider
            .automatic_device_offers(
                graph,
                &resolver,
                None,
                DeviceCoverPolicy::SuppliedHostCompiler,
                true,
                crate::plugin_provider::WholeDeviceAdmission::Probe,
            )
            .unwrap()
        else {
            panic!("the fixture must decline the whole graph");
        };
        assert_eq!(
            offers
                .iter()
                .map(|offer| offer.claim().node_ids.as_slice())
                .collect::<Vec<_>>(),
            [&[first][..], &[last][..]],
        );
        let after = counts();
        std::array::from_fn(|i| after[i] - before[i])
    };
    assert_eq!(
        automatic_counts(&graph),
        [3, 4, 0],
        "whole decline, raw query and two singleton confirmations, without re-probing the whole cut"
    );

    // With unrelated Host work, the raw pair is a different cut. Its exact
    // decline cannot justify skipping either singleton or retrying coalescing.
    let tail = graph.outputs()[0];
    let output = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let tail_node = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(tail)], vec![output]));
    graph.set_outputs(vec![output]);
    assert_eq!(
        automatic_counts(&graph),
        [3, 6, 0],
        "coalescing does not retry the pair when only the initializer order changes"
    );

    let mut host = AcceleratorEp::new(vec!["Relu"]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![tail_node],
        input_values: vec![tail],
        output_values: vec![output],
        lowered_work: None,
    }]);
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(host),
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.provider.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        ),
    };
    let owners = HashMap::from([(tail_node, host.ep)]);
    let limits = OnnxLoadLimits::default();
    let build = DeviceBuild {
        shared_weights: None,
        limits: &limits,
        model_path: None,
        preparation: crate::PreparationOptions::Fixed,
        log_growing_symbols: false,
        resources: None,
    };
    for (changes_runtime_order, expected_calls) in [(false, 2), (true, 3)] {
        let mut source = graph.clone();
        if changes_runtime_order {
            // Reversing the reported member order now also reverses the order
            // of the two runtime inputs to the cut.
            let z = source.create_named_value("z", DataType::Float32, static_shape([4]));
            source.add_input(z);
            source.replace_input(last, 0, Some(z));
        }
        let before = counts();
        let mut remaining = 3;
        SessionPlan::visit_pinned_device_host_covers(
            &Arc::new(source),
            &weights,
            [&host, &device],
            None,
            PinnedDeviceHostAssignment::Trial {
                owners: &owners,
                order: DeviceHostTrialOrder::HostThenDevice,
            },
            &build,
            &mut remaining,
            |_, _| true,
            |_| -> Result<bool> { panic!("the fixture never confirms the two-node Device cut") },
        )
        .unwrap();
        assert_eq!(
            counts()[1] - before[1],
            expected_calls,
            "pinned raw recovery should retry only for a new runtime port order"
        );
        assert_eq!(remaining, 3 - expected_calls);
    }
}

#[test]
fn device_first_keeps_confirming_after_one_raw_offer_cleanly_declines() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-first-clean-decline",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the matching fixture image, and each signature
    // matches the synchronous hook declared in the fixture.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let set_decline = unsafe {
        image
            .get::<unsafe extern "C" fn(u8)>(b"fixture_decline_raw_only_node\0")
            .unwrap()
    };
    let read_build_counts = unsafe {
        image
            .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
            .unwrap()
    };
    let build_counts = || {
        let mut counts = [0; 3];
        unsafe { read_build_counts(counts.as_mut_ptr()) };
        counts
    };
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, z, left, right, clamped] = ["x", "z", "left", "right", "clamped"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x, z]);
    graph.set_outputs(vec![left, clamped]);
    let mut raw_only = Node::new(NodeId(0), "Neg", vec![Some(x)], vec![left]);
    raw_only.name = "raw_only".into();
    let declined = graph.insert_node(raw_only);
    let accepted = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(z)], vec![right]));
    let relu = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(right)],
        vec![clamped],
    ));
    let graph = Arc::new(graph);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let host = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: host,
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: device,
        },
    ];
    let build = DeviceBuild {
        shared_weights: None,
        limits: &limits,
        model_path: None,
        preparation: crate::PreparationOptions::Fixed,
        log_growing_symbols: false,
        resources: None,
    };
    let search =
        |graph: &Arc<Graph>, owners: &HashMap<NodeId, EpId>, remaining: &mut usize| -> Result<_> {
            let mut selected = None;
            SessionPlan::visit_pinned_device_host_covers(
                graph,
                &weights,
                [&providers[0], &providers[1]],
                None,
                PinnedDeviceHostAssignment::Trial {
                    owners,
                    order: DeviceHostTrialOrder::DeviceFirstOnly,
                },
                &build,
                remaining,
                |_, _| true,
                |plan| {
                    selected = Some(plan);
                    Ok(false)
                },
            )?;
            Ok(selected)
        };
    let mut full = build_chain(&["Neg", "Neg"]);
    full.set_opset_import("", 29);
    let order = full.topological_order().unwrap();
    full.node_mut(order[0]).set_name("raw_only");
    let full = Arc::new(full);
    let unpinned = HashMap::new();
    let mut remaining = 3;
    assert!(search(&full, &unpinned, &mut remaining).unwrap().is_none());
    assert_eq!(
        remaining, 0,
        "both offers confirm, but there is no Host remainder"
    );

    let mut remaining = 2;
    let prefix = search(&graph, &unpinned, &mut remaining)
        .unwrap()
        .expect("an extra offer must not crowd out the original affordable Device cut");
    assert_eq!(remaining, 0);
    assert_eq!(prefix.node_placement[&declined], EpId(1));
    assert_eq!(prefix.node_placement[&accepted], EpId(0));

    unsafe { set_decline(0) };
    let mut remaining = 3;
    let before = build_counts();
    let recovered = search(&full, &unpinned, &mut remaining)
        .unwrap()
        .expect("one exact decline in a full raw union leaves a Host remainder");
    let after = build_counts();
    assert_eq!(
        std::array::from_fn(|i| after[i] - before[i]),
        [2, 3, 0],
        "raw discovery and both exact callbacks need two runtimes and no Compile"
    );
    assert_eq!(remaining, 0);
    assert_eq!(recovered.node_placement[&order[0]], EpId(0));
    assert_eq!(recovered.node_placement[&order[1]], EpId(1));
    let [edge] = recovered.transfers.as_slice() else {
        panic!("one declined Device region's output feeds the confirmed region");
    };
    assert_eq!((edge.from_ep, edge.to_ep), (EpId(0), EpId(1)));

    let mut remaining = 2;
    let pinned = search(
        &graph,
        &HashMap::from([(accepted, EpId(1))]),
        &mut remaining,
    )
    .unwrap()
    .expect("a required Device offer gets the probe before an earlier optional offer");
    assert_eq!(remaining, 0);
    assert_eq!(pinned.node_placement[&declined], EpId(0));
    assert_eq!(pinned.node_placement[&accepted], EpId(1));
    let mut remaining = 3;
    assert!(
        search(
            &graph,
            &HashMap::from([(declined, EpId(1))]),
            &mut remaining
        )
        .unwrap()
        .is_none()
    );
    assert_eq!(remaining, 0);

    let mut remaining = 3;
    let plan = search(&graph, &unpinned, &mut remaining)
        .unwrap()
        .expect("a clean decline of one exact offer must not discard the other offer");
    assert_eq!(remaining, 0);
    assert_eq!(plan.node_placement[&declined], EpId(0));
    assert_eq!(plan.node_placement[&accepted], EpId(1));
    assert_eq!(plan.node_placement[&relu], EpId(0));
    let [edge] = plan.transfers.as_slice() else {
        panic!("one confirmed Device output feeds Host");
    };
    assert_eq!(
        (edge.value, edge.from_ep, edge.to_ep),
        (right, EpId(1), EpId(0))
    );
    unsafe { set_decline(1) };
    let Err(error) = search(&graph, &unpinned, &mut 3) else {
        panic!("an explicitly empty confirmation claim must not be a clean decline");
    };
    assert!(
        matches!(&error, SessionError::Ep(EpError::KernelFailed(reason))
            if reason.contains("strict Device capability claim #0 is empty")),
        "{error:?}"
    );
    assert_eq!(stats()[3], 0);
    let mut session =
        SessionPlan::compile_pinned_device_host_cover(plan, &weights, &providers, &build).unwrap();
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    let z = Tensor::from_f32(&[1], &[4.]).unwrap();
    let output = session.run(&[("x", &x), ("z", &z)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), [-3.]);
    assert_eq!(output[1].to_vec_f32(), [0.]);
    drop(session);
    assert_eq!(stats()[3], 1);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}
