use super::*;

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_host_placement_can_split_the_remainder() {
    check_one_sided_split_recovery(true);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_host_placement_can_split_the_remainder_without_device_hints() {
    check_one_sided_split_recovery(false);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn check_one_sided_split_recovery(requires_retained: bool) {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        if requires_retained {
            "split-remainder-with-retained"
        } else {
            "split-remainder-host-only"
        },
        "plugin_ordered_regions.c",
    );
    // SAFETY: the per-test image owns this synchronous three-slot counter.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let read_counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let counts = || {
        let mut result = [0; 3];
        unsafe { read_counts(result.as_mut_ptr()) };
        result
    };
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let host_compiles = Arc::new(AtomicUsize::new(0));
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Relu",
                requires_retained,
                compiled: host_compiles.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Neg", "Relu", "Neg", "Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, bridge, middle, tail] = graph.topological_order().unwrap().try_into().unwrap();
    let control = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([first].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(0));
    let builder = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone()),
            )
            .placement_control(control)
    };
    let build = |control| builder(control).build();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let result = build(control.clone());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(result.is_err());
        assert!(build(control.clone().max_device_bytes(EpId(1), 8)).is_err());
        assert_eq!(stats()[3], 0);
        assert_eq!(host_compiles.load(Ordering::SeqCst), 0);
        return;
    }
    let mut session = result.expect("partial pins allow complementary closed offers");
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let report = &session.placement_plan().unwrap().heterogeneous;
    let plan = session.heterogeneous_plan().unwrap();
    assert!(std::ptr::eq(plan, report));
    assert_eq!(plan.transfers.len(), 3);
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| (part.ep, part.nodes.as_slice()))
            .collect::<Vec<_>>(),
        [
            (EpId(1), &[first][..]),
            (EpId(0), &[bridge][..]),
            (EpId(1), &[middle][..]),
            (EpId(0), &[tail][..])
        ]
    );
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
    drop(session);
    assert_eq!(stats()[3], 2);
    assert_eq!(host_compiles.load(Ordering::SeqCst), 2);
    let before_rejection = counts();
    let before_host_probes = HOST_FIRST_SPLIT_QUERIES.get();
    let before_device_probes = OPTIONAL_DEVICE_FIRST_PROBES.get();
    for control in [
        control.clone(),
        control
            .clone()
            .pin_region(crate::RegionSelector::Nodes([middle].into()), EpId(1))
            .pin_region(crate::RegionSelector::Nodes([tail].into()), EpId(0)),
    ] {
        let over_budget = build(control.max_device_bytes(EpId(1), 7));
        assert!(matches!(
            over_budget,
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                if placement_summary.contains("required Device/Host assignment already exceeds")
                    && placement_summary.contains("requires 8 bytes")
                    && placement_summary.contains("exceeds its budget of 7 bytes")
        ));
    }
    assert_eq!(
        counts(),
        before_rejection,
        "required ownership is over budget before capability"
    );
    assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), before_host_probes);
    assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before_device_probes);
    assert_eq!(stats()[3], 2);
    assert_eq!(host_compiles.load(Ordering::SeqCst), 2);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    let mut budgeted = build(control.clone().max_device_bytes(EpId(1), 8))
        .expect("an exact-fit ceiling must keep both partial pins and complete the remainder");
    let plan = budgeted.heterogeneous_plan().unwrap();
    assert_eq!(
        plan.node_placement,
        HashMap::from([
            (first, EpId(1)),
            (bridge, EpId(0)),
            (middle, EpId(1)),
            (tail, EpId(0))
        ])
    );
    assert_eq!(plan.transfers.len(), 3);
    assert_eq!(budgeted.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
    drop(budgeted);
    assert_eq!(stats()[3], 4);
    assert_eq!(host_compiles.load(Ordering::SeqCst), 4);
    assert!(matches!(
        build(control.pin_region(crate::RegionSelector::Nodes([tail].into()), EpId(1))),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert_eq!(stats()[3], 4, "cannot move pinned work to Host");
    assert_eq!(host_compiles.load(Ordering::SeqCst), 4);
    let missing_host = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([middle].into()), EpId(1))
        .pin_region(
            crate::RegionSelector::Nodes([first, bridge, tail].into()),
            EpId(0),
        );
    let error = build(missing_host)
        .err()
        .expect("the pinned Host cannot complete the required cover");
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("cpu_ep") && placement_summary.contains("EpId(0)")
                && placement_summary.contains("no complete closed cover")),
        "{error}"
    );
    assert_eq!(stats()[3], 4);
    assert_eq!(host_compiles.load(Ordering::SeqCst), 4);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    let (pinned, owner) = if requires_retained {
        (first, EpId(1))
    } else {
        (bridge, EpId(0))
    };
    let extra_device = (!requires_retained).then(|| {
        let (dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            "split-remainder-extra-device",
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        (dir, device, ledger, stats)
    });
    for (pin, extra) in [
        (Some((pinned, owner)), None),
        (None, None),
        (None, extra_device.as_ref()),
        (Some((first, EpId(2))), extra_device.as_ref()),
    ]
    .into_iter()
    .take(if requires_retained { 1 } else { 4 })
    {
        let control = if let Some((node, ep)) = pin {
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([node].into()), ep)
        } else {
            PlacementControl::new()
        };
        let (builder, device_ep) = if let Some((_, extra, _, _)) = extra {
            (
                builder(control).execution_providers(
                    crate::ExecutionProviderOrder::new(cpu.clone())
                        .then(extra.clone())
                        .then(device.clone()),
                ),
                EpId(2),
            )
        } else {
            (builder(control), EpId(1))
        };
        let leaf_before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut session = builder
            .build()
            .expect("split recovery discovers complementary claims");
        assert_eq!(
            crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
            leaf_before
        );
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(
            plan.node_placement,
            [
                (first, device_ep),
                (bridge, EpId(0)),
                (middle, device_ep),
                (tail, EpId(0))
            ]
            .into()
        );
        assert_eq!(plan.transfers.len(), 3);
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
        drop(session);
    }
    if let Some((_, _, extra_ledger, extra_stats)) = extra_device {
        assert_eq!(extra_stats()[3], 0);
        assert_eq!(extra_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    let expected = if requires_retained { 6 } else { 12 };
    assert_eq!(stats()[3], expected);
    assert_eq!(host_compiles.load(Ordering::SeqCst), expected);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn split_remainder_host_selection_honors_pins_and_can_defer_optional_work() {
    let graph = build_chain(&["Neg", "Relu", "Relu", "Neg"]);
    let [device, optional, pinned, _] = graph.topological_order().unwrap().try_into().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let claim = |nodes: &[NodeId]| {
        let members: Vec<_> = nodes
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &members, |index| members.contains(&index))
    };
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: linked_compile_only_cpu(&weights(), OnnxLoadLimits::default()),
    };
    let mut selected = None;
    visit_pinned_host_cuts(
        &ports,
        &host,
        &HashSet::from([device]),
        &[pinned],
        &[claim(&[optional]), claim(&[optional, pinned])],
        |regions| {
            selected = Some(regions);
            Ok(false)
        },
    )
    .unwrap();
    let selected = selected.unwrap();
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].nodes, [optional, pinned]);

    let mut attempts = Vec::new();
    visit_pinned_host_cuts(
        &ports,
        &host,
        &HashSet::from([device]),
        &[pinned],
        &[claim(&[optional]), claim(&[pinned])],
        |regions| {
            let mut selected: Vec<_> = regions.into_iter().flat_map(|part| part.nodes).collect();
            selected.sort_unstable();
            let keep_searching = selected != [pinned];
            attempts.push(selected);
            Ok(keep_searching)
        },
    )
    .unwrap();
    assert_eq!(attempts, [vec![optional, pinned], vec![pinned]]);

    // Deduplicating only at the visitor still lets the repeated fused cut
    // exhaust the trial allowance before reaching the pinned singleton.
    let mut offers = vec![claim(&[optional, pinned]); 80];
    offers.push(claim(&[pinned]));
    attempts.clear();
    visit_pinned_host_cuts(
        &ports,
        &host,
        &HashSet::from([device]),
        &[pinned],
        &offers,
        |regions| {
            let nodes: Vec<_> = regions.into_iter().flat_map(|part| part.nodes).collect();
            let keep_searching = nodes != [pinned];
            attempts.push(nodes);
            Ok(keep_searching)
        },
    )
    .unwrap();
    assert_eq!(
        attempts,
        [vec![optional, pinned], vec![pinned]],
        "repeated Host cuts must not hide a distinct Device complement"
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn partially_pinned_device_host_placement_tries_another_host_cut_after_device_declines() {
    use nxrt_ep_api::{
        GraphKernelCompiler, GraphKernelRequest, GraphKernelScope, TensorBodyOutputStorage,
        TensorBodyRequest,
    };

    struct PrefixFirst(SubsetCompiler);

    impl GraphKernelCompiler for PrefixFirst {
        fn claim_graph(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
        ) -> EpResult<Vec<NodeId>> {
            self.0.claim_graph(graph, leaf)
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: TensorBodyOutputStorage,
            scope: GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let mut offers = self
                .0
                .claim_host_regions(graph, leaf, retained, storage, scope)?;
            if let Some(pair) = offers.iter().find(|claim| claim.node_ids.len() == 2) {
                let first = pair.node_ids[0];
                let cache = source_view_cache(graph).unwrap();
                let view = nxrt_ir::GraphView::new(graph, &cache);
                let index = view.node_index(first).unwrap();
                let prefix = SourceRegionClaim::from_membership(&view, &[index], |id| id == index);
                offers.insert(0, prefix);
            }
            Ok(offers)
        }

        fn compile_host_region(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.0.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.0.compile(request, leaf, shapes, opset)
        }
    }

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partial-pins-alternative-host-cuts",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let host_compiles = Arc::new(AtomicUsize::new(0));
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(PrefixFirst(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                op: "Relu",
                requires_retained: true,
                compiled: host_compiles.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            }))),
    );
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (ops, expected_regions, expected) in [
        (
            &["Neg", "Relu", "Relu", "Neg"][..],
            &[&[0][..], &[1, 2][..], &[3][..]][..],
            -3.,
        ),
        (
            &["Neg", "Relu", "Neg", "Relu", "Relu", "Neg"][..],
            &[&[0][..], &[1][..], &[2][..], &[3, 4][..], &[5][..]][..],
            0.,
        ),
    ] {
        let mut graph = build_chain(ops);
        for id in graph.values().keys().collect::<Vec<_>>() {
            graph.value_mut(id).set_shape(static_shape([1]));
        }
        let nodes = graph.topological_order().unwrap();
        let device_before = stats()[3];
        let host_before = host_compiles.load(Ordering::SeqCst);
        let built = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone()),
            )
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(1))
                    .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(0)),
            )
            .build();
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(built.is_err());
            assert_eq!(stats()[3], device_before);
            assert_eq!(host_compiles.load(Ordering::SeqCst), host_before);
            continue;
        }
        let mut session = built.expect("the second Host offer leaves a complete Device complement");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.transfers.len(), expected_regions.len() - 1);
        assert_eq!(plan.partitions.len(), expected_regions.len());
        for (index, (part, region)) in plan.partitions.iter().zip(expected_regions).enumerate() {
            assert_eq!(
                part.nodes,
                region.iter().map(|&id| nodes[id]).collect::<Vec<_>>()
            );
            assert_eq!(part.is_compiled_device(), index % 2 == 0);
            assert_eq!(part.ep, EpId(u32::from(index % 2 == 0)));
        }
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
        drop(session);
        assert_eq!(
            stats()[3] - device_before,
            expected_regions.len().div_ceil(2)
        );
        assert_eq!(
            host_compiles.load(Ordering::SeqCst) - host_before,
            expected_regions.len() / 2
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn fully_pinned_device_host_placement_keeps_private_symbolic_geometry() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-device-host-private-symbol",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture, and the callback writes three
    // counters synchronously without retaining their address.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let stats = || {
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result
    };
    let (fixture, ledger, _) = deferred_region_provider(path, "negating");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let control = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(1))
        .pin_region(
            crate::RegionSelector::Nodes([nonzero, shape].into()),
            EpId(0),
        );
    let build = |source, control| {
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone()),
            )
            .placement_control(control)
            .build()
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let built = build(graph.clone(), control.clone());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(built.is_err());
        assert_eq!(stats(), [0; 3]);
        return;
    }
    let mut session = built.expect("all pinned cuts have fixed ports");
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let report = &session.placement_plan().unwrap().heterogeneous;
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement, report.node_placement);
    assert_eq!(plan.transfers, report.transfers);
    let [device_region, host_region] = plan.partitions.as_slice() else {
        panic!("keep the requested Device/Host cover");
    };
    assert_eq!(
        (device_region.ep, device_region.nodes.as_slice()),
        (EpId(1), &[neg][..])
    );
    assert_eq!(
        (host_region.ep, host_region.nodes.as_slice()),
        (EpId(0), &[nonzero, shape][..])
    );
    assert_eq!(plan.transfers.len(), 1);
    for (value, count) in [(0., 0), (3., 1)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    drop(session);
    assert_eq!(stats()[2], 1);
    for pinned_host in [nonzero, shape] {
        let partial = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(1))
            .pin_region(crate::RegionSelector::Nodes([pinned_host].into()), EpId(0));
        let mut session = build(graph.clone(), partial)
            .expect("a symbolic edge must keep its producer and consumer on the same provider");
        let report = &session.placement_plan().unwrap().heterogeneous;
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement, report.node_placement);
        assert_eq!(plan.node_placement[&neg], EpId(1));
        assert_eq!(plan.node_placement[&nonzero], EpId(0));
        assert_eq!(plan.node_placement[&shape], EpId(0));
        assert_eq!(plan.transfers.len(), 1);
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(), [1, 1]);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(stats()[2], 3);
    let before = stats();
    let conflicting = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nonzero].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([shape].into()), EpId(0));
    let assert_pin_cut_error = |result: Result<crate::InferenceSession>| {
        let error = result
            .err()
            .expect("a symbolic tensor cannot cross a pinned cut");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("(coords)") && placement_summary.contains("EpId(0)")
                    && placement_summary.contains("EpId(1)") && placement_summary.contains("specialize")),
            "{error}"
        );
    };
    assert_pin_cut_error(build(graph.clone(), conflicting));
    assert_eq!(
        stats(),
        before,
        "conflicting pins must not query the factory"
    );
    let exposed = control
        .clone()
        .pin_region(crate::RegionSelector::Nodes([nonzero].into()), EpId(1));
    assert_pin_cut_error(build(graph.clone(), exposed));
    assert_eq!(
        stats(),
        before,
        "reject a symbolic Device cut before querying the factory"
    );

    let mut related = graph;
    let coords = related.node(nonzero).outputs()[0].unwrap();
    let nxrt_ir::Dim::Symbolic(count) = related.value(coords).shape()[1] else {
        panic!("expected private symbolic coordinates");
    };
    let unowned = related.intern_symbol("unowned");
    related.symbol_unifications.push((count, unowned));
    let inferred = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([shape].into()), EpId(0));
    for control in [control, inferred] {
        let error = build(related.clone(), control)
            .err()
            .expect("an unproved shape relation cannot cross a fixed assignment");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("source shape relation")
                    && placement_summary.contains("is not private to one selected region")),
            "{error}"
        );
    }
    assert_eq!(
        stats()[2],
        before[2],
        "reject an unproved shape relation before Compile"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn static_whole_device_accepts_private_symbolic_geometry_but_not_symbolic_ports() {
    use crate::plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-private-symbolic-edge",
        "plugin_device_profile.c",
    );
    // SAFETY: this test owns the fixture and the synchronous counter callback
    // writes three values without retaining the supplied pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let stats = |image: &libloading::Library| {
        let counts =
            unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }
                .unwrap();
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result
    };
    // SAFETY: the fixture owns its Device allocations and completes writes on Flush.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            path.clone(),
            Some("whole".into()),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    let device = Arc::new(crate::PluginExecutionProvider::new(spec, cpu_slot(1).provider).unwrap());
    let mut graph = build_chain(&["Deferred", "Deferred"]);
    graph.set_opset_import("fixture", 1);
    let nodes = graph.topological_order().unwrap();
    for &node in &nodes {
        graph.node_mut(node).set_domain("fixture");
    }
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([2]));
    }
    let private = graph.node(nodes[0]).outputs()[0].unwrap();
    let dynamic = nxrt_ir::Dim::Symbolic(graph.intern_symbol("private_rows"));
    graph.value_mut(private).set_shape(vec![dynamic]);
    let build = |source| {
        crate::InferenceSession::builder()
            .model_graph(source, weights())
            .execution_provider(device.clone())
            .placement_control(PlacementControl::new())
            .build()
    };
    let mut session = build(graph.clone())
        .expect("static public ports can enclose provider-owned dynamic geometry");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 1);
    assert!(plan.partitions[0].is_compiled_device());
    assert_eq!(plan.partitions[0].nodes, nodes);
    assert_eq!(session.graph().value(private).shape(), [dynamic]);
    let input = Tensor::from_f32(&[2], &[5., 2.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [6., 2.]
    );
    assert_eq!(stats(&image), [1, 1, 1]);
    drop(session);

    for port in [graph.inputs()[0], graph.outputs()[0]] {
        let mut exposed = graph.clone();
        exposed.value_mut(port).set_shape(vec![dynamic]);
        assert!(matches!(
            validate_device_source(&exposed, &device),
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                if placement_summary.contains(exposed.value(port).name.as_ref().unwrap())
        ));
        assert!(build(exposed).is_err());
    }

    let mut unknown_rank = graph.clone();
    unknown_rank.value_mut(private).clear_shape();
    let mut session = build(unknown_rank).expect("a whole Device program owns private tensor rank");
    assert!(session.graph().value(private).tensor_shape().is_none());
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [6., 2.]
    );
    drop(session);
    assert_eq!(stats(&image), [2, 2, 2]);

    let mut container = graph.clone();
    container
        .value_mut(private)
        .set_declared_type(Some(nxrt_ir::onnx::TypeProto {
            value: Some(nxrt_ir::onnx::type_proto::Value::SequenceType(
                Default::default(),
            )),
            ..Default::default()
        }));
    assert!(matches!(
        validate_device_source(&container, &device),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("must be a tensor")
    ));
    assert!(build(container).is_err());
    let mut unknown_weight = graph.clone();
    let weight = unknown_weight.create_named_value("weight", DataType::Float32, static_shape([2]));
    unknown_weight.set_initializer(weight, inline_f32(&[2], &[0., 0.]));
    unknown_weight.value_mut(weight).set_shape(vec![dynamic]);
    assert!(matches!(
        validate_device_source(&unknown_weight, &device),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("weight")
    ));
    assert!(build(unknown_weight).is_err());
    assert_eq!(
        stats(&image),
        [2, 2, 2],
        "invalid boundaries do not reach the factory"
    );

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-private-symbolic-edge-cuts",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the separate fixture for governed cuts.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let (governed, ledger, _) = deferred_region_provider(path, "ordered");
    let (mut partial, _) = deferred_device_graph();
    let private = partial.outputs()[0];
    let dynamic = nxrt_ir::Dim::Symbolic(partial.intern_symbol("private_rows"));
    partial.value_mut(private).set_shape(vec![dynamic]);
    let output = partial.create_named_value("public", DataType::Float32, static_shape([1]));
    partial.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(private)],
        vec![output],
    ));
    partial.set_outputs(vec![output]);
    let governed = Arc::new(governed.with_mixed_device_placement(0).unwrap());
    let builder = |source| {
        crate::InferenceSession::builder()
            .model_graph(source, weights())
            .execution_provider(governed.clone())
    };
    for assigned in [false, true] {
        let before = stats(&image);
        let builder = builder(partial.clone());
        let result = if assigned {
            builder.placement_control(PlacementControl::new()).build()
        } else {
            builder.build()
        };
        let error = result
            .err()
            .expect("private symbolic geometry cannot become a cut");
        assert!(matches!(
            &error,
            SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. })
                if reason.contains("No permitted region cover was found")
        ));
        assert_eq!(
            stats(&image)[2],
            before[2],
            "never compile across an unproved cut"
        );
    }
    partial.value_mut(private).set_shape(static_shape([1]));
    let before = stats(&image);
    assert!(
        builder(partial)
            .placement_control(PlacementControl::new())
            .build()
            .is_err()
    );
    assert!(
        stats(&image)[1] > before[1] + 1,
        "fixed geometry still allows cut probes"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn exclusive_standard_device_keeps_its_factory_and_reports_the_compiled_ordinal() {
    use crate::plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };
    use nxrt_ep_api::abi::PluginHardwareDevice;

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "exclusive-standard-device",
        "plugin_ordered_regions.c",
    );
    // SAFETY: the fixture is owned by this test, and both counter callbacks
    // stay borrowed from the loaded image.
    let fixture = unsafe { libloading::Library::new(&path) }.unwrap();
    let (counts, probes) = unsafe {
        (
            fixture
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                .unwrap(),
            fixture
                .get::<unsafe extern "C" fn() -> usize>(b"fixture_memory_probes\0")
                .unwrap(),
        )
    };
    let stats = || {
        let mut result = [0; 3];
        // SAFETY: the fixture writes exactly three counters before returning.
        unsafe { counts(result.as_mut_ptr()) };
        result
    };
    let cpu =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    let register = |kind, enumeration, geometry, ordinal| {
        // SAFETY: the fixture allocates its own ports and completes writes on Flush.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                path.clone(),
                Some("ordered".into()),
                "fixture",
                kind,
                Default::default(),
                PluginDeviceFactory::Standard(enumeration),
                geometry,
            )
        }
        .unwrap();
        let ep = crate::PluginExecutionProvider::new(spec, cpu.clone()).unwrap();
        Arc::new(if let Some(ordinal) = ordinal {
            ep.prefer_probed_mixed_device_placement(ordinal)
        } else {
            ep
        })
    };
    let plugin_with_geometry = |enumeration, geometry, ordinal| {
        register(DeviceType::Custom(42), enumeration, geometry, ordinal)
    };
    let plugin = |enumeration, ordinal| {
        plugin_with_geometry(enumeration, PluginDeviceGeometry::Static, ordinal)
    };
    let slot = EpId(1);
    let build_with_control = |graph, plugin, control| {
        crate::InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_providers(crate::ExecutionProviderOrder::new(cpu.clone()).then(plugin))
            .placement_control(control)
            .build()
    };
    let build = |graph, plugin| {
        build_with_control(
            graph,
            plugin,
            PlacementControl::new().require_exclusive(slot),
        )
    };

    let (graph, writer) = deferred_device_graph();
    for mut invalid in [build_chain(&["Relu", "Relu"]), graph.clone()] {
        let rows = invalid.intern_symbol("rows");
        let input_id = invalid.inputs()[0];
        invalid.value_mut(input_id).set_shape(vec![rows.into()]);
        let all_nodes = invalid.nodes().keys().collect();
        for control in [
            PlacementControl::new().require_exclusive(slot),
            PlacementControl::new().exclude_ep(EpId(0)),
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes(all_nodes), slot),
        ] {
            let error = build_with_control(
                invalid.clone(),
                plugin(PluginDeviceEnumeration::Plugin, None),
                control,
            )
            .err()
            .expect("static Device cannot bind a symbolic public input");
            assert!(
                matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                    if placement_summary.contains("(x) has unknown rank or symbolic shape")
                        && placement_summary.contains("Specialize this value")),
                "{error}"
            );
        }
        let stale = build_with_control(
            invalid,
            plugin(PluginDeviceEnumeration::Plugin, None),
            PlacementControl::new()
                .require_exclusive(slot)
                .pin_region(crate::RegionSelector::Nodes([NodeId(99)].into()), slot),
        )
        .err()
        .expect("pin validation must precede the fixed-port error");
        assert!(
            stale.to_string().contains("stale or missing node"),
            "{stale}"
        );
    }
    assert_eq!(
        stats(),
        [0; 3],
        "invalid boundaries do not reach the factory"
    );

    let self_enumerated = PluginDeviceEnumeration::Plugin;
    let device = DeviceId::new(DeviceType::Custom(42), 7);
    let input = Tensor::from_f32(&[1], &[4.]).unwrap();
    for hint in [None, Some(7)] {
        let before = stats();
        let mut session = build(graph.clone(), plugin(self_enumerated, hint))
            .expect("an assigned standard Device does not need a caller-bound ordinal");
        let report = session.placement_plan().unwrap();
        assert_eq!(report.heterogeneous.node_placement[&writer], slot);
        assert_eq!(report.heterogeneous.partitions[0].device, device);
        assert_eq!(report.partitions[0].device, device);
        assert_eq!(
            report
                .ep_summaries
                .iter()
                .find(|summary| summary.ep == slot)
                .unwrap()
                .device,
            device
        );
        assert!(report.total_estimated_time.is_none());
        let cover = session.heterogeneous_plan().unwrap();
        assert_eq!(cover.partitions[0].device, device);
        assert_eq!(cover.partitions.len(), 1);
        assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [5.]);
        drop(session);
        assert_eq!(stats(), before.map(|count| count + 1));
    }

    let mut chain = graph.clone();
    let y = chain.outputs()[0];
    let z = chain.create_named_value("z", DataType::Float32, static_shape([1]));
    let mut tail = Node::new(NodeId(0), "Deferred", vec![Some(y)], vec![z]);
    tail.set_domain("fixture");
    chain.insert_node(tail);
    chain.set_outputs(vec![z]);
    let before = stats();
    let bounded = PlacementControl::new()
        .require_exclusive(slot)
        .max_device_bytes(slot, 1 << 20);
    assert!(matches!(
        build_with_control(graph.clone(), plugin(self_enumerated, None), bounded),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert_eq!(
        stats(),
        before,
        "a memory ceiling cannot admit whole compilation"
    );
    for hint in [None, Some(7)] {
        let before = stats();
        let decline = build(chain.clone(), plugin(self_enumerated, hint))
            .err()
            .expect("assignment does not authorize a new factory");
        assert!(
            matches!(
                decline,
                SessionError::Optimize(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                )
            ),
            "{decline}"
        );
        assert_eq!(
            stats(),
            [before[0] + 1, before[1] + 1, before[2]],
            "a partial whole claim must not Compile"
        );
    }

    let wrong = build(graph.clone(), plugin(self_enumerated, Some(6)))
        .err()
        .expect("a compile on a different ordinal cannot satisfy the assignment");
    assert!(
        wrong.to_string().contains("different Device ordinal"),
        "{wrong}"
    );
    assert_eq!(stats(), [5, 5, 3]);

    let hardware = |ordinal| {
        PluginDeviceEnumeration::Explicit(PluginHardwareDevice::new(
            nxrt_api::OrtHardwareDeviceType_GPU,
            42,
            ordinal,
        ))
    };
    let explicit = |ordinal| plugin(hardware(ordinal), None);
    let mut session = build(graph.clone(), explicit(7))
        .expect("an explicit hardware candidate authorizes whole-region admission");
    let report = session.placement_plan().unwrap();
    assert_eq!(report.heterogeneous.node_placement[&writer], slot);
    assert_eq!(report.partitions[0].device, device);
    let cover = session.heterogeneous_plan().unwrap();
    assert_eq!(cover.partitions[0].device, device);
    assert_eq!(cover.partitions.len(), 1);
    assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [5.]);
    drop(session);
    assert_eq!(stats(), [6, 6, 4]);
    assert!(matches!(
        build(chain.clone(), explicit(7)),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(
        stats(),
        [7, 7, 4],
        "an explicit candidate cannot Compile a partial claim"
    );
    let tagged = plugin(hardware(7), Some(7));
    let strict = crate::session_build::build_ordered_with_mode(
        chain.clone(),
        weights(),
        crate::ExecutionProviderOrder::new(tagged),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    );
    assert!(matches!(
        strict,
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(
        stats(),
        [8, 8, 4],
        "an explicit candidate does not opt into a replacement factory"
    );
    let error = build(graph.clone(), explicit(6))
        .err()
        .expect("the factory must reject the wrong explicit candidate");
    assert!(
        error
            .to_string()
            .contains("explicit GPU candidate for vendor 42 at ordinal 7"),
        "{error}"
    );
    assert_eq!(
        stats(),
        [9, 8, 4],
        "a rejected candidate cannot reach GetCapability or Compile"
    );
    // Unified physical memory does not make a strict plugin's opaque
    // allocation tokens CPU tensors. Both access paths use its boundary.
    let unified = register(
        DeviceType::Mlx,
        self_enumerated,
        PluginDeviceGeometry::Static,
        None,
    );
    let mut session = build(graph.clone(), unified).unwrap();
    assert_eq!(
        session.heterogeneous_plan().unwrap().partitions[0].device,
        DeviceId::new(DeviceType::Mlx, 7)
    );
    session.resident_program().unwrap();
    assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [5.]);
    drop(session);

    let mut symbolic = graph;
    let extent = nxrt_ir::Dim::Symbolic(symbolic.intern_symbol("rows"));
    for id in [symbolic.inputs()[0], symbolic.outputs()[0]] {
        symbolic.value_mut(id).set_shape(vec![extent]);
    }
    let symbolic_plugin =
        plugin_with_geometry(hardware(7), PluginDeviceGeometry::Symbolic, Some(6));
    let mut session = build(symbolic, symbolic_plugin)
        .expect("symbolic geometry must preserve the explicit ordinal, not the probe hint");
    assert_eq!(
        session.heterogeneous_plan().unwrap().partitions[0].device,
        device
    );
    for values in [&[2., 4.][..], &[5.][..]] {
        let input = Tensor::from_f32(&[values.len()], values).unwrap();
        let output = session.run(&[("x", &input)]).unwrap();
        let mut expected = values.to_vec();
        expected[0] += 1.;
        assert_eq!(output[0].shape, [values.len()]);
        assert_eq!(output[0].to_vec_f32(), expected);
    }
    let before = stats();
    let partial =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([writer].into()), slot);
    let decline = build_with_control(chain, plugin(self_enumerated, None), partial)
        .err()
        .expect("a partial whole claim cannot compile");
    if crate::session_build::hetero_placement_env_enabled(true) {
        assert!(
            matches!(decline, SessionError::UnsupportedOp { .. }),
            "{decline}"
        );
        assert_eq!(stats(), before);
    } else {
        // The pin forces the original factory to try the whole graph.
        assert!(
            matches!(
                decline,
                SessionError::Optimize(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                )
            ),
            "{decline}"
        );
        assert_eq!(stats(), [before[0] + 1, before[1] + 1, before[2]]);
    }
    // SAFETY: this callback only reads a fixture-global counter.
    assert_eq!(
        unsafe { probes() },
        0,
        "assignment must not probe or replace the factory"
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordinary_governed_compile_failure_never_retries_or_falls_back() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-failure",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "fail-compile");
    let error = crate::InferenceSession::builder()
        .model_graph(deferred_device_graph().0, Default::default())
        .execution_provider(Arc::new(provider.with_mixed_device_placement(0).unwrap()))
        .build()
        .err()
        .expect("Compile failure must reach the caller");
    assert!(
        error
            .to_string()
            .contains("injected Deferred Compile failure"),
        "{error}"
    );
    assert_eq!(stats(), [0, 0, 0, 1]);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn ordinary_governed_distinct_fallback_authorizes_only_a_complete_program() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "distinct-device-host",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "ordered");
    let host = CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap();
    let provider =
        crate::PluginExecutionProvider::new(fixture.spec().clone(), Arc::new(host)).unwrap();
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let build = |graph| {
        crate::InferenceSession::from_graph_with_providers(
            graph,
            weights(),
            Path::new("."),
            crate::ExecutionProviderOrder::new(device.clone()),
            Some(cpu_slot(1).provider),
        )
    };
    let (mut graph, _) = deferred_device_graph();
    let session = build(graph.clone()).unwrap();
    assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
    session
        .resident_program()
        .unwrap()
        .require_owner(&device)
        .unwrap();
    let middle = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(middle)], vec![z]));
    graph.set_outputs(vec![z]);
    assert!(matches!(
        build(graph),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(stats()[3], 1);
}
