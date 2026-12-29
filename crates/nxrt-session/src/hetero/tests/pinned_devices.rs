use super::*;

#[test]
fn fully_pinned_device_host_placement_uses_closed_offers() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "fully-pinned-device-host-cover",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture and the callback writes exactly
    // three counters during the call.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counters =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let counts = || {
        let mut stats = [0; 3];
        unsafe { counters(stats.as_mut_ptr()) };
        stats
    };
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, bridge, last] = graph.topological_order().unwrap().try_into().unwrap();
    let control = PlacementControl::new()
        .latency_vs_memory_bias(1.0)
        .pin_region(crate::RegionSelector::Nodes([first, last].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(0));
    let graph = Arc::new(graph);
    let build = |host, control| {
        crate::InferenceSession::builder()
            .model_graph(graph.as_ref().clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(host).then(device.clone()))
            .placement_control(control)
            .build()
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let result = build(cpu.clone(), control.clone());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(
            result.is_err(),
            "opting out still forbids a mixed assignment"
        );
        assert!(build(cpu.clone(), control.clone().max_device_bytes(EpId(1), 8)).is_err());
        assert_eq!(stats()[3], 0);
        return;
    }
    let slots = [
        ProviderPlacement {
            ep: EpId(0),
            provider: cpu.clone(),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: device.clone(),
        },
    ];
    let build_context = DeviceBuild {
        shared_weights: None,
        limits: &limits,
        model_path: None,
        preparation: crate::PreparationOptions::Fixed,
        log_growing_symbols: false,
        resources: None,
    };
    let before_exact = counts();
    let mut selected = None;
    let owners = HashMap::from([(first, EpId(1)), (bridge, EpId(0)), (last, EpId(1))]);
    SessionPlan::visit_pinned_device_host_covers(
        &graph,
        &weights,
        [&slots[0], &slots[1]],
        None,
        PinnedDeviceHostAssignment::Required(&owners),
        &build_context,
        &mut 0,
        |_, _| true,
        |plan| {
            selected = Some(plan);
            Ok(false)
        },
    )
    .unwrap();
    let selected = selected.expect("both exact pinned Device regions must be offered");
    assert_eq!(selected.node_placement, owners);
    let after_exact = counts();
    assert_eq!(
        std::array::from_fn(|i| after_exact[i] - before_exact[i]),
        [1, 2, 0],
        "required Device cuts share a runtime and do not invoke Compile during discovery"
    );
    let before_rejection = counts();
    let restricted = PlacementPlanner::new(vec![
        EpCandidate::from_provider(EpId(0), cpu.clone()),
        EpCandidate::new(
            EpId(1),
            device.clone(),
            EpHardwareProfile::new("scalar-only Device").with_max_tensor_rank(0),
        ),
    ])
    .with_control(control.clone())
    .plan(&graph, Some(&weights), &limits)
    .expect_err("the pinned Device cannot bind rank-one tensors");
    assert!(
        matches!(&restricted, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("Neg") && placement_summary.contains("EpId(1)")
                && placement_summary.contains("tensor rank 1") && placement_summary.contains("limit of 0")),
        "{restricted}"
    );
    assert_eq!(
        counts(),
        before_rejection,
        "hardware rejection precedes discovery"
    );
    let mut session = result.expect("hard pins can be satisfied by closed Device and Host offers");
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let report = session.placement_plan().unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(report.heterogeneous.node_placement, plan.node_placement);
    assert_eq!(report.heterogeneous.transfers, plan.transfers);
    assert_eq!(
        report
            .heterogeneous
            .partitions
            .iter()
            .map(|part| (part.ep, part.device, part.nodes.as_slice()))
            .collect::<Vec<_>>(),
        plan.partitions
            .iter()
            .map(|part| (part.ep, part.device, part.nodes.as_slice()))
            .collect::<Vec<_>>()
    );
    assert!(report.partitions.iter().all(|part| matches!(
        part.rationale,
        crate::PlacementRationale::PinnedByCaller { .. }
    )));
    let [head, middle, tail] = plan.partitions.as_slice() else {
        panic!("expected Device/Host/Device placement");
    };
    assert_eq!([head.ep, middle.ep, tail.ep], [EpId(1), EpId(0), EpId(1)]);
    assert!(head.is_compiled_device() && tail.is_compiled_device());
    assert!(matches!(
        middle.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(plan.transfers.len(), 2);
    assert_eq!(report.total_estimated_time, None);
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
    drop(session);
    assert_eq!(stats()[3], 2);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let other = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    assert!(matches!(
        build(other, control.clone()),
        Err(SessionError::UnsupportedOp { .. })
    ));
    let error = build(cpu.clone(), control.clone().max_device_bytes(EpId(1), 7))
        .err()
        .expect("the modeled ceiling must reject the entire fixed Device/Host cover");
    let detail = error.to_string();
    assert!(detail.contains("requires 8 bytes"), "{detail}");
    assert!(detail.contains("exceeds its budget of 7 bytes"), "{detail}");
    assert_eq!(stats()[3], 2, "an over-budget assignment must not compile");
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    let mut budgeted = build(cpu.clone(), control.clone().max_device_bytes(EpId(1), 8))
        .expect("an exact-fit Device ceiling keeps the fully pinned cover");
    let plan = budgeted.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement, owners);
    assert_eq!(plan.transfers.len(), 2);
    assert_eq!(
        budgeted.placement_plan().unwrap().ep_summaries[1].budget_bytes,
        Some(8)
    );
    assert_eq!(budgeted.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
    drop(budgeted);
    assert_eq!(stats()[3], 4);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert!(
        build(
            cpu.clone(),
            control.clone().max_device_bytes(EpId(0), 1 << 20)
        )
        .is_err()
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let incompatible = control
        .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([last].into()), EpId(0));
    let error = build(cpu.clone(), incompatible)
        .err()
        .expect("a Device decline cannot move the pinned Relu");
    assert!(
        matches!(&error, SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(reason))
            if reason.contains("fixture") && reason.contains("declined proposed Device region")),
        "{error}"
    );
    assert_eq!(stats()[3], 4, "rejected assignments must not compile");
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

fn host_add_plugin(path: &Path, cpu: Arc<dyn ExecutionProvider>) -> Arc<dyn ExecutionProvider> {
    Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.to_path_buf(),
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
    )
}

#[test]
fn host_plugin_refines_a_clean_full_source_decline() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "host-retained-after-full-decline",
        "plugin_device_profile.c",
    );
    // SAFETY: the test owns this image and the counter hook fills three slots.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_require_single_host_node\0")
            .unwrap()();
    }
    let read_stats =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let stats = || {
        let mut counts = [0; 3];
        unsafe { read_stats(counts.as_mut_ptr()) };
        counts
    };
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let plugin = host_add_plugin(&path, cpu.clone());
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, activated, bias, y] = ["x", "activated", "bias", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.set_initializer(bias, inline_f32(&[2], &[4., -1.]));
    let first = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![activated]));
    let second = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(activated), Some(bias)],
        vec![y],
    ));
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    assert!(
        SourceRegionClaim::query(plugin.as_ref(), &graph, &resolver, None)
            .unwrap()
            .is_empty()
    );
    let mut retained = SourceRegionClaim::query_with_retained_regions(
        cpu.as_ref(),
        &graph,
        &resolver,
        None,
        &[&[second]],
    )
    .unwrap();
    let claim = retained.pop().expect("CPU offers the retained Relu");
    assert!(retained.is_empty());
    assert_eq!(claim.node_ids, [first]);
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: cpu.clone(),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: plugin,
        },
    ];
    let plan = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(EpId(0), claim)],
        &weights,
        None,
        &limits,
    )
    .expect("the clean full-source decline must not hide a valid residual offer");
    assert_eq!(
        plan.node_placement,
        HashMap::from([(first, EpId(0)), (second, EpId(1))])
    );
    let mut session =
        SessionPlan::build(plan, &graph, &weights, &providers, &cpu, None, &limits).unwrap();
    let x = Tensor::from_f32(&[2], &[-2., 3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [4., 2.]);
    drop(session);

    let partial =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([second].into()), EpId(1));
    let snapshot = HostRegionOffers::query_with_control(
        &graph,
        weights.clone(),
        None,
        providers
            .iter()
            .map(|entry| EpCandidate::from_provider(entry.ep, entry.provider.clone()))
            .collect(),
        &limits,
        partial.clone(),
    )
    .unwrap();
    let before = stats();
    assert!(matches!(
        snapshot.search(PlacementCostModel::new(), partial.clone(), |_| {
            panic!("the snapshot has no complete cover for this pin")
        }),
        Err(SessionError::HeterogeneousExecutionUnsupported { .. })
    ));
    assert_eq!(stats(), before, "search must not refresh an offer snapshot");
    let full = partial
        .clone()
        .pin_region(crate::RegionSelector::Nodes([first].into()), EpId(0));
    let builder = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(providers[0].provider.clone())
                    .then(providers[1].provider.clone()),
            )
            .placement_control(control)
    };
    if !crate::session_build::hetero_placement_env_enabled(true) {
        let before = stats();
        for control in [full, partial.clone()] {
            let error = builder(control)
                .build()
                .err()
                .expect("a split Host cover is disabled");
            assert!(
                matches!(
                    error,
                    SessionError::UnsupportedOp { .. }
                        | SessionError::HeterogeneousExecutionUnsupported { .. }
                ),
                "{error}"
            );
        }
        let error = builder(partial)
            .compiled_host_placement(|_| {
                panic!("a disabled split must not reach resource admission")
            })
            .build()
            .err()
            .expect("the pinned Host plugin cannot own Relu");
        assert!(
            matches!(
                error,
                SessionError::HeterogeneousExecutionUnsupported { .. }
            ),
            "{error}"
        );
        assert_eq!(stats()[2], before[2], "a disabled split must not compile");
        return;
    }
    for (mode, control) in [
        ("fully pinned", full),
        ("partially pinned", partial.clone()),
    ] {
        let mut controlled = builder(control)
            .build()
            .unwrap_or_else(|error| panic!("{mode} Host discovery must recover the cut: {error}"));
        let plan = controlled.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            HashMap::from([(first, EpId(0)), (second, EpId(1))])
        );
        assert_eq!(
            controlled.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [4., 2.]
        );
    }

    let admissions = Arc::new(AtomicUsize::new(0));
    let accepted = admissions.clone();
    let mut resource_selected = builder(partial.clone())
        .compiled_host_placement(move |plan| {
            assert_eq!(
                plan.node_placement,
                HashMap::from([(first, EpId(0)), (second, EpId(1))])
            );
            accepted.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        })
        .build()
        .expect("resource-admitted Host discovery must recover the compatible residual cover");
    assert_eq!(admissions.load(Ordering::Relaxed), 1);
    assert_eq!(
        resource_selected.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [4., 2.]
    );

    let error = builder(partial)
        .compiled_host_placement(move |plan| {
            assert_eq!(plan.node_placement.get(&second), Some(&EpId(1)));
            Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: "fixture rejected a recovered cover".into(),
            })
        })
        .build()
        .err()
        .expect("resource admission must still run after recovery");
    assert!(
        error
            .to_string()
            .contains("fixture rejected a recovered cover")
    );

    let cpu_pin =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([first].into()), EpId(0));
    for hard_error in [false, true] {
        let before = stats();
        let vetoes = Arc::new(AtomicUsize::new(0));
        let rejected = vetoes.clone();
        let error = builder(cpu_pin.clone())
            .compiled_host_placement(move |_| -> Result<bool> {
                rejected.fetch_add(1, Ordering::Relaxed);
                if hard_error {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: "fixture admission error".into(),
                    });
                }
                Ok(false)
            })
            .build()
            .err()
            .expect("resource admission must still be authoritative");
        if hard_error {
            assert!(error.to_string().contains("fixture admission error"));
        }
        assert_eq!(
            vetoes.load(Ordering::Relaxed),
            1,
            "do not reconsider a rejected cover"
        );
        let after = stats();
        assert_eq!(after[1] - before[1], 1, "do not retry capability discovery");
        assert_eq!(after[2], before[2], "do not compile a rejected cover");
    }
}

#[test]
fn ordered_host_plugins_discover_and_compile_around_retained_work() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-host-retained-cuts",
        "plugin_device_profile.c",
    );
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let host_add = || host_add_plugin(&path, cpu.clone());
    let mut providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: host_add(),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: host_add(),
        },
        ProviderPlacement {
            ep: EpId(2),
            provider: host_add(),
        },
    ];
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, rhs, sum, bias, next, y] = ["x", "rhs", "sum", "bias", "next", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.set_inputs(vec![x, rhs]);
    graph.set_outputs(vec![y]);
    graph.set_initializer(bias, inline_f32(&[2], &[4., -1.]));
    let [first, second, third] =
        [([x, rhs], sum), ([sum, bias], next), ([next, bias], y)].map(|(inputs, output)| {
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                inputs.into_iter().map(Some).collect(),
                vec![output],
            ))
        });
    let graph = Arc::new(graph);
    // SAFETY: this test owns the image and the hook fills three counters.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    let counters =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let mut before = [0; 3];
    unsafe { counters(before.as_mut_ptr()) };
    let plan = OrderedHostSource::new(&graph, &weights, &limits, None)
        .plan(&mut providers, crate::PreparationOptions::Fixed, None)
        .expect("the second plugin can cover the Add outside the retained first offer")
        .unwrap();
    let mut after = [0; 3];
    unsafe { counters(after.as_mut_ptr()) };
    assert_eq!(
        std::array::from_fn(|i| after[i] - before[i]),
        [3, 6, 0],
        "each Host provider uses one discovery factory for all its source and exact projection callbacks"
    );
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([
            (first, providers[0].ep),
            (second, providers[1].ep),
            (third, providers[2].ep),
        ])
    );
    assert_eq!(plan.partitions[1].inputs, [sum, bias]);
    assert_eq!(plan.partitions[1].outputs, [next]);
    let mut session =
        SessionPlan::build(plan, &graph, &weights, &providers, &cpu, None, &limits).unwrap();
    let input = Tensor::from_f32(&[2], &[-1., 2.]).unwrap();
    let outputs = session.run(&[("x", &input), ("rhs", &input)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [6., 2.]);
    drop(session);

    // SAFETY: this test owns the fixture image and the hook changes its future claims.
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_duplicate_nodes\0")
            .unwrap()();
    }
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let error = SourceRegionClaim::query_with_retained_regions(
        providers[1].provider.as_ref(),
        &graph,
        &resolver,
        None,
        &[&[first]],
    )
    .unwrap_err();
    assert!(matches!(error, EpError::KernelFailed(reason)
        if reason.contains("invalid Host region") && reason.contains("overlapping retained work")));
}

#[test]
fn fully_pinned_device_cover_refines_a_declined_group_without_moving_nodes() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-provider-owned-device-cuts",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the image and the hooks match the fixture's ABI.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let counters =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let counts = || {
        let mut stats = [0; 3];
        unsafe { counters(stats.as_mut_ptr()) };
        stats
    };
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let provider = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Neg", "Relu", "Neg", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, bridge, middle, last] = graph.topological_order().unwrap().try_into().unwrap();
    let graph = Arc::new(graph);
    let slots = [
        ProviderPlacement {
            ep: EpId(0),
            provider: cpu,
        },
        ProviderPlacement {
            ep: EpId(1),
            provider,
        },
    ];
    let owners = HashMap::from([
        (first, slots[1].ep),
        (bridge, slots[0].ep),
        (middle, slots[1].ep),
        (last, slots[1].ep),
    ]);
    let build = DeviceBuild {
        shared_weights: None,
        limits: &limits,
        model_path: None,
        preparation: crate::PreparationOptions::Fixed,
        log_growing_symbols: false,
        resources: None,
    };
    let discover = |assignment, remaining: &mut usize| {
        let mut selected = None;
        SessionPlan::visit_pinned_device_host_covers(
            &graph,
            &weights,
            [&slots[0], &slots[1]],
            None,
            assignment,
            &build,
            remaining,
            |_, _| true,
            |plan| {
                selected = Some(plan);
                Ok(false)
            },
        )?;
        Ok::<_, SessionError>(selected)
    };

    let required = PinnedDeviceHostAssignment::Required(&owners);
    let error = discover(required, &mut 2).unwrap_err();
    assert!(
        matches!(error, SessionError::Ep(EpError::KernelFailed(reason))
        if reason.contains("declined proposed Device region #1"))
    );
    assert_eq!(stats()[3], 0);
    let mut trial_budget = 2;
    assert!(
        discover(
            PinnedDeviceHostAssignment::FixedTrial(&owners),
            &mut trial_budget
        )
        .unwrap()
        .is_none(),
        "a fixed trial must not admit its accepted prefix without a complete cover"
    );
    assert_eq!(trial_budget, 1, "one finer offer query");
    assert_eq!(stats()[3], 0);

    let mut remaining = 3;
    let plan = discover(required, &mut remaining).unwrap().unwrap();
    assert_eq!(remaining, 0, "one proposal and two exact confirmations");
    assert_eq!(plan.node_placement, owners);
    assert_eq!(
        plan.partitions
            .iter()
            .filter(|partition| partition.is_compiled_device())
            .map(|partition| partition.nodes.as_slice())
            .collect::<Vec<_>>(),
        [&[first][..], &[middle][..], &[last][..]],
    );
    assert_eq!(stats()[3], 0, "discovery must not compile");
    assert_eq!(
        plan.transfers.len(),
        2,
        "only the Host bridge crosses devices"
    );
    let before = counts();
    let mut changed = plan.clone();
    changed.partitions[0].outputs.clear();
    let error = SessionPlan::compile_pinned_device_host_cover(changed, &weights, &slots, &build)
        .err()
        .expect("changing the selected ports must fail before Compile");
    assert!(
        error.to_string().contains("members or ordered ports"),
        "{error}"
    );
    assert_eq!(counts(), before);
    let scheduled = plan.partitions.as_ptr();
    let transfers = plan.transfers.as_ptr();
    let mut selected =
        SessionPlan::compile_pinned_device_host_cover(plan, &weights, &slots, &build).unwrap();
    assert!(std::ptr::eq(selected.graph(), graph.as_ref()));
    let routed = &selected.routing().unwrap().program.plan;
    assert_eq!(routed.partitions.as_ptr(), scheduled);
    assert_eq!(routed.transfers.as_ptr(), transfers);
    assert_eq!(stats()[3], 3, "compile each selected region exactly once");
    let after = counts();
    assert_eq!(
        std::array::from_fn(|i| after[i] - before[i]),
        [1, 3, 3],
        "one batch runtime revalidates the three selected claims during Compile, without a second discovery batch"
    );
    let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert_eq!(
        selected.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [3.]
    );
    drop(selected);

    if crate::session_build::hetero_placement_env_enabled(true) {
        let mut authored = graph.as_ref().clone();
        authored.set_opset_import("fixture", 1);
        authored.node_mut(middle).set_domain("fixture");
        authored.node_mut(last).set_domain("fixture");
        let pins = crate::PlacementControl::new()
            .pin_region(
                crate::RegionSelector::Nodes([first, middle, last].into()),
                slots[1].ep,
            )
            .pin_region(crate::RegionSelector::Nodes([bridge].into()), slots[0].ep);
        let before = stats()[3];
        let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut session = crate::InferenceSession::builder()
            .model_graph(authored, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(slots[0].provider.clone())
                    .then(slots[1].provider.clone())
                    .then(accel_slot(2, vec!["Neg", "Relu"]).provider),
            )
            .placement_control(pins)
            .build()
            .expect("authored pins constrain owners without requiring a fused Device region");
        let cover = session.heterogeneous_plan().unwrap();
        assert_eq!(cover.node_placement, owners);
        assert_eq!(cover.partitions.len(), 4);
        assert_eq!(cover.transfers.len(), 2);
        assert_eq!(session.graph().node(middle).domain(), "fixture");
        assert_eq!(stats()[3] - before, 3);
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
        assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [3.]);
    }

    let plan = discover(required, &mut 3).unwrap().unwrap();
    let before = counts();
    // SAFETY: this updates stream negotiation for future factories on the same live image.
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_disable_device_streams\0")
            .unwrap()();
    }
    let error = SessionPlan::compile_pinned_device_host_cover(plan, &weights, &slots, &build)
        .err()
        .expect("Compile must not replace the stream capability used to select the cover");
    assert!(
        matches!(error, SessionError::Ep(EpError::EpLoadFailed { reason, .. })
        if reason.contains("changed stream capability"))
    );
    let after = counts();
    assert_eq!(
        std::array::from_fn(|i| after[i] - before[i]),
        [1, 0, 0],
        "reject changed stream negotiation before GetCapability or Compile"
    );
}

#[test]
pub(super) fn partially_pinned_device_placement_does_not_require_a_host_pin() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partial-device-pins",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let build = |source, control| {
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .placement_control(control)
            .build()
    };
    let mut mixed = build_chain(&["Neg", "Relu", "Neg"]);
    for id in mixed.values().keys().collect::<Vec<_>>() {
        mixed.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, bridge, last] = mixed.topological_order().unwrap().try_into().unwrap();
    let mixed_control = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([first, last].into()), EpId(0));
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let built = build(mixed.clone(), mixed_control.clone());
    let mixed_enabled = crate::session_build::hetero_placement_env_enabled(true);
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    if mixed_enabled {
        let mut session = built.expect("the exact compiling Host can cover the unpinned bridge");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&first], EpId(0));
        assert_eq!(plan.node_placement[&bridge], EpId(1));
        assert_eq!(plan.node_placement[&last], EpId(0));
        assert_eq!(plan.transfers.len(), 2);
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
        drop(session);
        assert_eq!(stats()[3], 2);
        assert!(build(mixed.clone(), mixed_control.clone().exclude_ep(EpId(1))).is_err());
        assert_eq!(stats()[3], 2, "an excluded Host cannot complete the pins");
    } else {
        assert!(built.is_err());
        assert_eq!(stats()[3], 0);
    }

    let mut all_device = Graph::new();
    all_device.set_opset_import("", 29);
    let input = all_device.create_named_value("x", DataType::Float32, static_shape([1]));
    all_device.set_inputs(vec![input]);
    let [first, second] = ["first", "second"].map(|name| {
        let output = all_device.create_named_value(name, DataType::Float32, static_shape([1]));
        all_device.add_output(output);
        all_device.insert_node(Node::new(NodeId(0), "Neg", vec![Some(input)], vec![output]))
    });
    let before_compile = stats()[3];
    let selector = crate::RegionSelector::Nodes([first].into());
    let device_pin = PlacementControl::new().pin_region(selector.clone(), EpId(0));
    let control = if mixed_enabled {
        device_pin.clone()
    } else {
        PlacementControl::new()
            .pin_region(selector.clone(), EpId(1))
            .phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    pinned_regions: vec![(selector, EpId(0))],
                    ..Default::default()
                },
            )
    };
    let mut session = build(all_device.clone(), control)
        .expect("an all-Device closed cover does not need a Host region");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement[&first], EpId(0));
    assert_eq!(plan.node_placement[&second], EpId(0));
    assert_eq!(plan.partitions.len(), 2);
    assert!(plan.partitions.iter().all(Partition::is_compiled_device));
    assert!(plan.transfers.is_empty());
    assert_eq!(
        plan.node_placement,
        session
            .placement_plan()
            .unwrap()
            .heterogeneous
            .node_placement
    );
    if !mixed_enabled {
        let report = session.placement_plan().unwrap();
        let pinned = report
            .partitions
            .iter()
            .find(|p| p.nodes == [first])
            .unwrap();
        let remainder = report
            .partitions
            .iter()
            .find(|p| p.nodes == [second])
            .unwrap();
        assert!(matches!(
            pinned.rationale,
            crate::PlacementRationale::PinnedByCaller { .. }
        ));
        assert_eq!(
            remainder.rationale,
            crate::PlacementRationale::HomogeneousPinRequirement
        );
    }
    let outputs = session.run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [3.]);
    assert_eq!(outputs[1].to_vec_f32(), [3.]);
    drop(session);
    assert_eq!(stats()[3] - before_compile, 2);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    if !mixed_enabled {
        let before_compile = stats()[3];
        let conflicting = device_pin
            .clone()
            .pin_region(crate::RegionSelector::Nodes([second].into()), EpId(1));
        assert!(build(all_device.clone(), conflicting).is_err());
        let limits = OnnxLoadLimits::default();
        let profiled = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), device.clone()),
            EpCandidate::from_provider(EpId(1), cpu.clone()).with_remaining_device_bytes(1 << 20),
        ])
        .with_control(device_pin.clone())
        .plan(&all_device, Some(&weights), &limits);
        assert!(matches!(profiled, Err(SessionError::UnsupportedOp { .. })));
        let error = build(
            all_device.clone(),
            device_pin.clone().max_device_bytes(EpId(0), 7),
        )
        .err()
        .expect("the fixed Device assignment is larger than the modeled ceiling");
        assert!(
            error.to_string().contains("requires 8 bytes")
                && error.to_string().contains("exceeds its budget of 7 bytes"),
            "{error}"
        );
        assert_eq!(stats()[3], before_compile);

        let mut budgeted = build(all_device, device_pin.max_device_bytes(EpId(0), 8))
            .expect("the partially pinned Device can cover the whole graph at its exact ceiling");
        let plan = budgeted.heterogeneous_plan().unwrap();
        assert_eq!(
            plan.node_placement,
            HashMap::from([(first, EpId(0)), (second, EpId(0))])
        );
        assert!(plan.partitions.iter().all(Partition::is_compiled_device));
        assert!(plan.transfers.is_empty());
        let report = budgeted.placement_plan().unwrap();
        assert_eq!(report.ep_summaries[0].budget_bytes, Some(8));
        assert!(report.partitions.iter().any(|p| {
            p.nodes == [second]
                && p.rationale == crate::PlacementRationale::HomogeneousPinRequirement
        }));
        let outputs = budgeted.run(&[("x", &x)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [3.]);
        assert_eq!(outputs[1].to_vec_f32(), [3.]);
        drop(budgeted);
        assert_eq!(stats()[3] - before_compile, 2);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
        return;
    }

    let competitor = Arc::new(AcceleratorEp::new(vec!["Relu"]));
    let build_with_competitor = |control| {
        crate::InferenceSession::builder()
            .model_graph(mixed.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone())
                    .then(cpu.clone())
                    .then(competitor.clone()),
            )
            .placement_control(control)
            .build()
    };
    assert!(matches!(
        build_with_competitor(mixed_control.clone()),
        Err(SessionError::UnsupportedOp { .. })
    ));
    let after_legacy = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    assert!(
        after_legacy > before,
        "the additional eligible provider keeps the legacy path"
    );
    assert_eq!(stats()[3], 4);
    let mut session = build_with_competitor(mixed_control.exclude_ep(EpId(2)))
        .expect("excluding the standalone competitor restores exact two-provider coverage");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement[&bridge], EpId(1));
    assert_eq!(plan.transfers.len(), 2);
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
    drop(session);
    assert_eq!(stats()[3], 6);
    assert_eq!(
        crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
        after_legacy
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
pub(super) fn partially_pinned_host_placement_can_select_a_whole_or_mixed_closed_cover() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partial-host-pins",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture; the callback writes exactly three
    // counters during the call without retaining the pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let capability_calls = || {
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result[1]
    };
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, bridge, last] = graph.topological_order().unwrap().try_into().unwrap();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for device_first in [false, true] {
        let host_ep = EpId(u32::from(device_first));
        let device_ep = EpId(u32::from(!device_first));
        let order = if device_first {
            crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone())
        };
        let before_caps = capability_calls();
        let before_compile = stats()[3];
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([bridge].into()), host_ep),
            )
            .build();
        let choose_device_regions =
            device_first && crate::session_build::hetero_placement_env_enabled(true);
        let mut session = result.expect("Host pins preserve both valid closed placements");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(
            plan.node_placement,
            session
                .placement_plan()
                .unwrap()
                .heterogeneous
                .node_placement
        );
        assert_eq!(plan.node_placement[&bridge], host_ep);
        for node in [first, last] {
            assert_eq!(
                plan.node_placement[&node],
                if choose_device_regions {
                    device_ep
                } else {
                    host_ep
                }
            );
        }
        assert_eq!(
            plan.transfers.len(),
            if choose_device_regions { 2 } else { 0 }
        );
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
        drop(session);
        if !choose_device_regions {
            assert_eq!(
                capability_calls(),
                before_caps,
                "a winning Host cover needs no Device probe"
            );
        }
        assert_eq!(
            stats()[3] - before_compile,
            if choose_device_regions { 2 } else { 0 }
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    if crate::session_build::hetero_placement_env_enabled(true) {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, positive, doubled, y] = ["x", "positive", "doubled", "y"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![positive]));
        let add = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(positive), Some(positive)],
            vec![doubled],
        ));
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(doubled)], vec![y]));
        let mut profile = DeviceProfile::new("fixture-calibrated CPU");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e6);
        profile.launch_overhead = Some(Duration::ZERO);
        let mut model = PlacementCostModel::new();
        model.set_hardware_profile(
            DeviceKey::cpu(),
            EpHardwareProfile::from_device_profile(profile)
                .with_dispatch_overhead(Duration::from_micros(3)),
        );
        let before_caps = capability_calls();
        let before_compile = stats()[3];
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph, weights)
            .execution_providers(crate::ExecutionProviderOrder::new(cpu).then(device))
            .placement_cost_model(model)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([add].into()), EpId(0)),
            )
            .build()
            .expect("an empty split complement must leave the calibrated Host cover intact");
        let report = session.placement_plan().unwrap();
        assert_eq!(report.total_estimated_time, Some(Duration::from_micros(31)));
        assert!(!report.selected_by_region_cost);
        assert_eq!(
            capability_calls() - before_caps,
            1,
            "only the proposed Device remainder is probed"
        );
        assert_eq!(stats()[3], before_compile);
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [6.]);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn partially_pinned_device_host_placement_selects_a_complete_remainder() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partial-pins-competing-remainder",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let host_id = DeviceId::cpu();
    let device_id = DeviceId::new(DeviceType::Custom(42), 7);
    let mut model = PlacementCostModel::new();
    for (from, to) in [(host_id, device_id), (device_id, host_id)] {
        model.set_transfer_profile(
            DeviceKey::from(from),
            DeviceKey::from(to),
            TransferProfile {
                latency_base: Some(Duration::from_micros(3)),
                pageable_bandwidth: Some(1.0e6),
                ..Default::default()
            },
        );
    }
    for (device_first, tail_op, tail_on_device, expected) in [
        (false, "Neg", false, -3.),
        (true, "Neg", true, -3.),
        (true, "Relu", false, 3.),
    ] {
        let mut graph = build_chain(&["Neg", "Relu", tail_op]);
        for id in graph.values().keys().collect::<Vec<_>>() {
            graph.value_mut(id).set_shape(static_shape([1]));
        }
        let [first, bridge, tail] = graph.topological_order().unwrap().try_into().unwrap();
        let device_ep = EpId(u32::from(!device_first));
        let host_ep = EpId(u32::from(device_first));
        let order = if device_first {
            crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone())
        };
        let control = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([first].into()), device_ep)
            .pin_region(crate::RegionSelector::Nodes([bridge].into()), host_ep);
        let compiled_before = stats()[3];
        let builder = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(order)
            .placement_control(control);
        let result = if device_first {
            builder.placement_cost_model(model.clone()).build()
        } else {
            builder.build()
        };
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(result.is_err());
            assert_eq!(stats()[3], compiled_before);
            continue;
        }
        let mut session = result.expect("a valid complete remainder must not need leaf scoring");
        let report = session.placement_plan().unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement, report.heterogeneous.node_placement);
        assert_eq!(plan.transfers, report.heterogeneous.transfers);
        assert_eq!(plan.node_placement[&first], device_ep);
        assert_eq!(plan.node_placement[&bridge], host_ep);
        assert_eq!(
            plan.node_placement[&tail],
            if tail_on_device { device_ep } else { host_ep }
        );
        assert_eq!(plan.transfers.len(), 1 + usize::from(tail_on_device));
        assert_eq!(report.total_estimated_time, None);
        if tail_on_device {
            assert!(matches!(
                report.partitions[2].rationale,
                crate::PlacementRationale::PriorityFallback
            ));
            for record in &report.partitions[1..] {
                assert_eq!(
                    record.estimated_transfer_in_cost,
                    Some(PlacementCost::estimate(Duration::from_micros(7), 4))
                );
            }
        }
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
        drop(session);
        assert_eq!(
            stats()[3] - compiled_before,
            1 + usize::from(tail_on_device)
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
pub(super) fn unpinned_priority_device_cover_recovers_only_after_a_host_first_miss() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "unpinned-priority-device-first-recovery",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (graph, [writer, relu]) = deferred_device_host_relu_graph();
    let deferred = graph.node(writer).outputs()[0].unwrap();
    let weights = weights();
    let enabled = crate::session_build::hetero_placement_env_enabled(true);
    for (run, requires_retained) in [false, true].into_iter().enumerate() {
        let compiled = Arc::new(AtomicUsize::new(0));
        let host = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(
                        weights.clone(),
                        Default::default(),
                    ),
                    op: "Relu",
                    requires_retained,
                    compiled: compiled.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        );
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        let before = OPTIONAL_DEVICE_FIRST_PROBES.get();
        let host_first = HOST_FIRST_SPLIT_QUERIES.get();
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(host).then(device))
            .placement_control(PlacementControl::new())
            .build();
        if !enabled {
            assert!(matches!(
                result,
                Err(SessionError::UnsupportedOp { domain, op_type, .. })
                    if domain == "fixture" && op_type == "Deferred"
            ));
            assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before);
            assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), host_first);
            assert_eq!(compiled.load(Ordering::SeqCst), 0);
            assert_eq!(stats()[3], 0);
            continue;
        }

        let mut session =
            result.expect("priority can select a complete cover without calibrated costs");
        let report = session.placement_plan().unwrap();
        assert!(!report.selected_by_region_cost);
        let plan = session.heterogeneous_plan().unwrap();
        let [device, host] = plan.partitions.as_slice() else {
            panic!("expected confirmed Device and Host offers");
        };
        assert_eq!(
            (device.ep, device.nodes.as_slice()),
            (EpId(1), &[writer][..])
        );
        assert!(device.is_compiled_device());
        assert_eq!((host.ep, host.nodes.as_slice()), (EpId(0), &[relu][..]));
        let [edge] = plan.transfers.as_slice() else {
            panic!("expected one fixed cross-provider transfer");
        };
        assert_eq!(
            (edge.value, edge.from_ep, edge.to_ep),
            (deferred, EpId(1), EpId(0))
        );
        assert_eq!(
            OPTIONAL_DEVICE_FIRST_PROBES.get(),
            before + usize::from(requires_retained)
        );
        assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), host_first + 1);
        assert_eq!(compiled.load(Ordering::SeqCst), 1);
        assert_eq!(stats()[3], run + 1);
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [4.]);
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[test]
pub(super) fn partially_pinned_priority_device_cover_can_recover_after_a_host_first_miss() {
    struct RetainedPair {
        inner: SubsetCompiler,
        writers: [NodeId; 2],
    }

    impl nxrt_ep_api::GraphKernelCompiler for RetainedPair {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            if !self
                .writers
                .iter()
                .all(|id| retained.iter().any(|region| region.contains(id)))
            {
                return Ok(Vec::new());
            }
            self.inner
                .claim_host_regions(graph, leaf, retained, storage, scope)
        }

        fn compile_host_region(
            &self,
            request: nxrt_ep_api::TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.inner.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: nxrt_ep_api::GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.inner.compile(request, leaf, shapes, opset)
        }
    }

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partially-pinned-priority-device-first-recovery",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture and the callback only sets its offer flag.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (mut graph, [first, relu]) = deferred_device_host_relu_graph();
    let first_output = graph.node(first).outputs()[0].unwrap();
    let second_output = graph.create_named_value("second", DataType::Float32, static_shape([1]));
    let mut second = Node::new(
        NodeId(0),
        "Deferred",
        vec![Some(first_output)],
        vec![second_output],
    );
    second.set_domain("fixture");
    let second = graph.insert_node(second);
    graph.replace_input(relu, 0, Some(second_output));
    let weights = weights();
    let compiles = Arc::new(AtomicUsize::new(0));
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(RetainedPair {
                inner: SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(
                        weights.clone(),
                        Default::default(),
                    ),
                    op: "Relu",
                    requires_retained: false,
                    compiled: compiles.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                },
                writers: [first, second],
            })),
    );
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let order = crate::ExecutionProviderOrder::new(host).then(device);
    let pin = |node, ep| {
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([node].into()), ep)
    };
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .placement_control(control)
            .build()
    };
    let enabled = crate::session_build::hetero_placement_env_enabled(true);
    let before_raw = OPTIONAL_DEVICE_FIRST_PROBES.get();
    let before_host = HOST_FIRST_SPLIT_QUERIES.get();
    for (run, control) in [pin(relu, EpId(0)), pin(first, EpId(1))]
        .into_iter()
        .enumerate()
    {
        let built = build(control);
        if !enabled {
            assert!(
                built.is_err(),
                "opt-out cannot split a partially pinned graph"
            );
            assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before_raw);
            assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), before_host);
            assert_eq!(compiles.load(Ordering::SeqCst), 0);
            assert_eq!(stats()[3], 0);
            continue;
        }
        let mut session =
            built.expect("priority recovery can complete the pinned Host or Device remainder");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&first], EpId(1));
        assert_eq!(plan.node_placement[&second], EpId(1));
        assert_eq!(plan.node_placement[&relu], EpId(0));
        let [edge] = plan.transfers.as_slice() else {
            panic!("only the completed Device prefix output crosses to Host");
        };
        assert_eq!(
            (edge.value, edge.from_ep, edge.to_ep),
            (second_output, EpId(1), EpId(0))
        );
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [5.]);
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(compiles.load(Ordering::SeqCst), run + 1);
        assert_eq!(stats()[3], 2 * (run + 1));
    }
    if enabled {
        assert!(
            build(pin(second, EpId(0))).is_err(),
            "the Device proposal cannot absorb a Host pin"
        );
        assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before_raw + 3);
        assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), before_host + 3);
        assert_eq!(compiles.load(Ordering::SeqCst), 2);
        assert_eq!(stats()[3], 4);
    }
}

#[test]
fn device_first_drops_an_unbindable_offer_with_only_one_confirmation_left() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-first-nonfixed-offer",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the matching fixture image; the hook takes no arguments.
    unsafe {
        let image = libloading::Library::new(&path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let input = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    let negated = graph.create_named_value("negated", DataType::Float32, static_shape([1]));
    let count = graph.intern_symbol("count");
    let coordinate_shape = vec![nxrt_ir::Dim::Static(1), nxrt_ir::Dim::Symbolic(count)];
    let coords = graph.create_named_value("coordinates", DataType::Int64, coordinate_shape.clone());
    let negative =
        graph.create_named_value("negative_coordinates", DataType::Int64, coordinate_shape);
    let y = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
    graph.add_input(input);
    graph.set_outputs(vec![negated, y]);
    let device_node = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(input)],
        vec![negated],
    ));
    let nonzero = graph.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(negated)],
        vec![coords],
    ));
    let host_neg = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(coords)],
        vec![negative],
    ));
    let shape = graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(negative)], vec![y]));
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
    let owners = HashMap::new();
    let search = |graph: &Arc<Graph>, remaining: &mut usize| {
        let mut selected = None;
        SessionPlan::visit_pinned_device_host_covers(
            graph,
            &weights,
            [&providers[0], &providers[1]],
            None,
            PinnedDeviceHostAssignment::Trial {
                owners: &owners,
                order: DeviceHostTrialOrder::DeviceFirstOnly,
            },
            &build,
            remaining,
            |_, _| true,
            |plan| {
                selected = Some(plan);
                Ok(false)
            },
        )
        .unwrap();
        selected
    };
    let before = OPTIONAL_DEVICE_FIRST_PROBES.get();
    assert!(search(&graph, &mut 1).is_none());
    assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before);
    let mut remaining = 2;
    let plan =
        search(&graph, &mut remaining).expect("two probes fund discovery and the surviving offer");
    assert_eq!(remaining, 0);
    assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before + 1);
    let [device, host] = plan.partitions.as_slice() else {
        panic!("the non-fixed Neg belongs with both of its Host neighbors");
    };
    assert_eq!(device.nodes.as_slice(), &[device_node]);
    assert!(device.is_compiled_device());
    assert_eq!(host.nodes.as_slice(), &[nonzero, host_neg, shape]);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, negated);
    assert_eq!(stats()[3], 0);
    let mut session =
        SessionPlan::compile_pinned_device_host_cover(plan, &weights, &providers, &build).unwrap();
    for (x, count) in [(0., 0), (3., 1)] {
        let input = Tensor::from_f32(&[1], &[x]).unwrap();
        let actual = session.run(&[("x", &input)]).unwrap();
        assert_eq!(actual[0].to_vec_f32(), [-x]);
        assert_eq!(actual[1].to_vec_i64(), [1, count]);
    }
    drop(session);
    assert_eq!(stats()[3], 1);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    // The same Host-only island can also have fixed, empty geometry.
    // Fixed extents alone were enough to include its Neg in the raw batch
    // and incorrectly require a second exact confirmation.
    let mut empty = graph.as_ref().clone();
    for value in [coords, negative] {
        empty.value_mut(value).set_shape(static_shape([1, 0]));
    }
    let mut remaining = 2;
    let plan = search(&Arc::new(empty), &mut remaining)
        .expect("an empty Device offer must not claim the remaining confirmation budget");
    assert_eq!(remaining, 0);
    assert_eq!(plan.node_placement[&device_node], EpId(1));
    assert_eq!(plan.node_placement[&host_neg], EpId(0));
    assert_eq!(stats()[3], 1, "the search does not compile either offer");
}

#[test]
fn device_first_host_completion_recovers_a_private_symbolic_cover() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-first-private-symbolic-host-completion",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "negating");
    let (mut graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let dimensions = graph.outputs()[0];
    let output = graph.create_named_value("absolute_shape", DataType::Int64, static_shape([2]));
    let abs = graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(dimensions)],
        vec![output],
    ));
    graph.set_outputs(vec![output]);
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
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let build = DeviceBuild {
        shared_weights: None,
        limits: &limits,
        model_path: None,
        preparation: crate::PreparationOptions::Fixed,
        log_growing_symbols: false,
        resources: None,
    };
    for (prefix, failure) in [
        (
            &[nonzero][..],
            "a symbolic Host port must not displace a closed alternative",
        ),
        (
            &[nonzero, shape][..],
            "Host completion must backtrack without requiring static interiors",
        ),
    ] {
        let mut host = AcceleratorEp::new(vec![]);
        host.device = DeviceId::cpu();
        host.host_model_paths = Some(ModelPathLog::default());
        host.host_retained_offers = Some(vec![offer(prefix), offer(&[nonzero, shape, abs])]);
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
        let mut remaining = 2;
        let mut selected = None;
        SessionPlan::visit_pinned_device_host_covers(
            &graph,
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
        let plan = selected.expect(failure);
        let [device, host] = plan.partitions.as_slice() else {
            panic!("one fixed Device result must feed the closed Host remainder");
        };
        assert_eq!(device.nodes, [neg]);
        assert!(device.is_compiled_device());
        assert_eq!(host.nodes, [nonzero, shape, abs]);
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(
            plan.transfers[0].value,
            graph.node(neg).output_values().next().unwrap()
        );
        assert_eq!(remaining, 0);
    }
    assert_eq!(stats()[3], 0);
}
