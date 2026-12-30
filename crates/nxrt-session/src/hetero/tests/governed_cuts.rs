use super::*;

#[test]
fn opaque_placement_budgets_follow_storage_on_unified_hardware() {
    use nxrt_cost_model::MemoryTopology;
    use nxrt_memory_governor::LedgerGovernor;

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "opaque-budget",
        "plugin_ordered_regions.c",
    );
    for (kind, topology) in [
        (DeviceType::Mlx, MemoryTopology::UnifiedHost),
        (DeviceType::Custom(42), MemoryTopology::DiscreteDevice),
    ] {
        let (device, ledger, _) = deferred_region_provider_on(path.clone(), "ordered", kind);
        let governor = LedgerGovernor::new(ledger);
        let opaque = EpCandidate::from_provider(EpId(1), device);
        assert_eq!(opaque.hardware_profile.memory_topology, topology);
        assert_eq!(
            opaque
                .clone()
                .with_memory_governor(&governor)
                .remaining_device_bytes,
            Some(64 << 20)
        );
        assert_eq!(
            opaque
                .with_remaining_device_bytes(17)
                .with_memory_governor(&governor)
                .remaining_device_bytes,
            Some(17)
        );
        // The same unified topology with Native Host buffers uses the
        // ledger's empty Host tier.
        let host = EpCandidate::from_provider(EpId(0), accel_slot(0, vec!["Relu"]).provider);
        assert_eq!(
            host.hardware_profile.memory_topology,
            MemoryTopology::UnifiedHost
        );
        assert_eq!(
            host.with_memory_governor(&governor).remaining_device_bytes,
            Some(0)
        );
    }
}

#[test]
fn governed_opaque_cuts_preserve_transfers_on_unified_memory() {
    use nxrt_ep_api::abi::PluginDeviceIo;
    use nxrt_memory_api::Tier;

    // Same governed callbacks on both placements. The MLX label describes
    // unified memory, but the fixture still returns opaque Device tokens.
    for kind in [DeviceType::Mlx, DeviceType::Custom(42)] {
        let label = format!("opaque-cuts-{kind:?}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        // SAFETY: this private test image offers both increments independently.
        let image = unsafe { libloading::Library::new(&path).unwrap() };
        unsafe {
            image
                .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
                .unwrap()();
        }
        let (fixture, ledger, _) = deferred_region_provider_on(path, "record", kind);
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu_slot(0).provider)
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        let (mut graph, [first, middle]) = deferred_device_host_relu_graph();
        let y = graph.node(first).outputs()[0].unwrap();
        let z = graph.outputs()[0];
        let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
        let mut node = Node::new(NodeId(0), "Deferred", vec![Some(z)], vec![out]);
        node.set_domain("fixture");
        let last = graph.insert_node(node);
        // Both cuts are public. Only the Device-to-Host cut can supply
        // a readback mirror, and the Host result must survive the upload.
        graph.set_outputs(vec![y, z, out]);
        let exec = crate::session_build::build_with_heterogeneous_enabled(
            graph,
            weights(),
            device,
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
        let mut session = crate::InferenceSession::from_region_plan(exec);
        let plan = session.heterogeneous_plan().unwrap();
        let [head, bridge, tail] = plan.partitions.as_slice() else {
            panic!("expected a Device/Host/Device cover");
        };
        let gpu = DeviceId::new(kind, 7);
        assert_eq!(
            [head.nodes[0], bridge.nodes[0], tail.nodes[0]],
            [first, middle, last]
        );
        assert_eq!(
            [head.device, bridge.device, tail.device],
            [gpu, DeviceId::cpu(), gpu]
        );
        assert!(head.is_compiled_device() && tail.is_compiled_device());
        assert_eq!(plan.transfers.len(), 2);
        // A different plugin on the same GPU cannot consume the first
        // plugin's private backing just by reporting the same ordinal.
        let mut peer = tail.clone();
        peer.ep = EpId(2);
        peer.inputs = vec![y];
        let error = plan_transfers(&[head.clone(), peer], &HashMap::from([(y, 0)]))
            .expect_err("opaque peer copies need an explicit contract");
        assert!(error.to_string().contains("compiled Host endpoint"));
        let mut copies = Vec::new();
        plan.visit_public_device_copies(session.graph(), |value, _, from, to| {
            copies.push((value, from, to));
        });
        assert_eq!(
            copies,
            [
                (session.graph().inputs()[0], DeviceId::cpu(), gpu),
                (out, gpu, DeviceId::cpu()),
            ]
        );
        let mut lane = session.execution_lane();
        lane.enable_fixed_sequence_capture().unwrap();
        for (step, value) in [3.0_f32, -4.0, 3.0].into_iter().enumerate() {
            let input = Tensor::from_f32(&[1], &[value]).unwrap();
            let (outputs, io) = PluginDeviceIo::measure(|| lane.run(&[("x", &input)]).unwrap());
            let y = value + 1.;
            let z = y.max(0.);
            assert_eq!(
                outputs
                    .iter()
                    .map(|t| t.to_vec_f32()[0])
                    .collect::<Vec<_>>(),
                [y, z, z + 1.]
            );
            assert_eq!((io.upload.calls, io.upload.bytes), (2, 8));
            assert_eq!((io.readback.calls, io.readback.bytes), (2, 8));
            assert_eq!(io.local.calls, 0);
            // Each region fences warmup, recording and replay on the
            // first call. Later calls only fence the two replays.
            assert_eq!(io.flush.calls, if step == 0 { 6 } else { 2 });
        }
        assert_eq!(lane.captured_device_sequence_count(), 2);
        let charged = ledger.used(Tier::Device);
        let (_, io) = PluginDeviceIo::measure(|| {
            assert!(lane.reset_device_graph().unwrap());
            assert!(!lane.reset_device_graph().unwrap());
        });
        assert_eq!(
            (io.flush.calls, io.upload.calls, io.readback.calls),
            (0, 0, 0)
        );
        assert_eq!(lane.captured_device_sequence_count(), 0);
        assert_eq!(ledger.used(Tier::Device), charged);
        let input = Tensor::from_f32(&[1], &[6.]).unwrap();
        let outputs = lane.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[2].to_vec_f32(), [8.]);
        assert_eq!(lane.captured_device_sequence_count(), 0);
        drop(lane);
        drop(session);
        assert_eq!(ledger.used(Tier::Device), 0);
    }
}

#[test]
fn ordered_governed_cover_reuses_the_configured_host_context_after_whole_declines() {
    let (mut graph, head) = deferred_device_graph();
    let y = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
    let bridge = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![z]));
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(z)], vec![out]);
    node.set_domain("fixture");
    let tail = graph.insert_node(node);
    graph.set_outputs(vec![out]);
    for (profile, hetero_enabled, listed_host, fallback_matches, expected_host_slot) in [
        ("ordered", true, false, Some(true), Some(4)),
        ("ordered", false, false, Some(true), None),
        ("ordered", true, false, Some(false), None),
        ("ordered", true, true, Some(false), None),
        ("ordered", true, true, Some(true), Some(4)),
        ("fail-compile", true, false, Some(true), Some(4)),
        ("ordered", true, true, None, Some(3)),
        ("fail-compile", true, true, None, Some(3)),
        ("ordered", true, false, None, None),
    ] {
        let label = format!(
            "ordered-host-completion-{profile}-{hetero_enabled}-{listed_host}-{fallback_matches:?}"
        );
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        // SAFETY: this test owns the fixture and keeps it loaded for the build.
        let image = unsafe { libloading::Library::new(&path) }.unwrap();
        let (fixture, ledger, stats) = deferred_region_provider(path, profile);
        let host = cpu_slot(4).provider;
        let provider =
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone()).unwrap();
        let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
        let order = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
            .then(Arc::new(AcceleratorEp::new(vec![])))
            .then(device)
            .then(if listed_host {
                host.clone()
            } else {
                Arc::new(AcceleratorEp::new(vec![]))
            });
        let fallback = fallback_matches.map(|matching| {
            if matching {
                host.clone()
            } else {
                cpu_slot(4).provider
            }
        });
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            hetero_enabled,
            fallback,
            None,
            &OnnxLoadLimits::default(),
        );
        let mut counts = [0usize; 3];
        // SAFETY: fixture_build_stats writes exactly three synchronous counters.
        unsafe {
            image
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                .unwrap()(counts.as_mut_ptr());
        }
        // The first pass makes five capability queries including exact cuts.
        // Only the actual Compile calls may recheck them on the chosen image.
        let compiles = match (expected_host_slot, profile) {
            (None, _) => 0,
            (Some(_), "fail-compile") => 1,
            (Some(_), _) => 2,
        };
        assert_eq!(
            counts,
            [3 + usize::from(compiles != 0), 5 + compiles, compiles],
            "{label}"
        );
        if let Some(host_slot) = expected_host_slot {
            let host_slot = EpId(host_slot);
            if profile == "fail-compile" {
                let error = built
                    .err()
                    .expect("an accepted mixed Compile failure is terminal");
                assert!(
                    error
                        .to_string()
                        .contains("injected Deferred Compile failure"),
                    "{error}"
                );
                assert_eq!(stats()[3], 1);
                assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
                continue;
            }
            let mut session =
                built.expect("the configured Host can complete the ordered Device cover");
            assert!(Arc::ptr_eq(session.allocation_provider(), &host));
            let plan = &session.routing().unwrap().program.plan;
            let [first, middle, last] = plan.partitions.as_slice() else {
                panic!("expected Device/Host/Device placement");
            };
            for (region, id) in [(first, head), (last, tail)] {
                assert_eq!(region.ep, EpId(2));
                assert_eq!(region.nodes, [id]);
                assert!(region.is_compiled_device());
            }
            assert_eq!(middle.ep, host_slot);
            assert_eq!(middle.nodes, [bridge]);
            assert!(matches!(
                middle.execution,
                PartitionExecution::CompiledHost(_)
            ));
            assert_eq!(
                plan.transfers
                    .iter()
                    .map(|edge| (edge.value, edge.from_ep, edge.to_ep))
                    .collect::<Vec<_>>(),
                [(y, EpId(2), host_slot), (z, host_slot, EpId(2))]
            );
            for (value, expected) in [(-4., 1.), (3., 5.)] {
                let input = Tensor::from_f32(&[1], &[value]).unwrap();
                assert_eq!(
                    session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                    [expected]
                );
            }
            assert_eq!(stats()[3], 2);
            drop(session);
        } else {
            let error = built
                .err()
                .expect("an unauthorized Host context must not complete the Device cover");
            assert!(
                matches!(&error, SessionError::UnsupportedOp { op_type, .. }
                if op_type == "Deferred"),
                "{label}: {error}"
            );
            assert_eq!(stats()[3], 0, "{label}");
        }
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[test]
fn selected_device_cover_prices_only_reported_lowered_work() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "lowered-device-work",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "priced-negating");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut profile = DeviceProfile::new("fixture Device calibration");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    profile.launch_overhead = Some(Duration::from_micros(2));
    let hardware = EpHardwareProfile::from_device_profile(profile)
        .with_dispatch_overhead(Duration::from_micros(3));
    let mut graph = build_chain(&["Neg", "Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [neg, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let planner = PlacementPlanner::new(vec![
        EpCandidate::from_provider(EpId(0), cpu),
        EpCandidate::new(EpId(1), device, hardware),
    ])
    .with_control(
        PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(1))
            .pin_region(crate::RegionSelector::Nodes([relu].into()), EpId(0)),
    );
    for (preparation, expected) in [
        (
            crate::PreparationOptions::Fixed,
            Some(PlacementCost::estimate(Duration::from_micros(37), 28)),
        ),
        (crate::PreparationOptions::Provider, None),
    ] {
        let report = planner
            .plan_for_build(
                &graph,
                Some(&weights),
                &limits,
                Some(crate::placement::SessionRegionPlanning {
                    resources: None,
                    model_path: None,
                    preparation,
                }),
            )
            .map(|(plan, _)| plan.report);
        if crate::session_build::hetero_placement_env_enabled(true) {
            let report = report.unwrap();
            let [device, host] = report.partitions.as_slice() else {
                panic!("expected the original pinned Device and Host claims");
            };
            assert_eq!(device.ep, EpId(1));
            assert_eq!(device.estimated_compute_cost, expected);
            assert_eq!(host.estimated_compute_cost, None);
            assert_eq!(report.total_estimated_time, None);
        } else {
            assert!(report.is_err());
        }
        assert_eq!(stats()[3], 0, "work reporting must not call Compile");
    }
}

#[test]
fn selected_device_cover_prices_physical_transfers_without_inventing_work() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "physical-device-cover-cost",
        "plugin_ordered_regions.c",
    );
    let (session, _, stats) = deferred_region_session(path, "ordered", true);
    let routing = session.exec.routing().unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    let graph = &routing.program.graph;
    let [edge] = plan.transfers.as_slice() else {
        panic!("one Device-to-Host copy should appear in the cover");
    };
    assert_eq!(edge.from, DeviceId::new(DeviceType::Custom(42), 7));
    assert_eq!(edge.to, DeviceId::cpu());
    let device = &routing.program.providers[&edge.from_ep];
    assert_eq!(device.device_id(), DeviceId::cpu());
    let candidates = || {
        routing
            .program
            .providers
            .iter()
            .map(|(&ep, provider)| EpCandidate::from_provider(ep, provider.clone()))
            .collect::<Vec<_>>()
    };
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::from(edge.from),
        DeviceKey::from(edge.to),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pinned_bandwidth: Some(2.0e6),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let planner = PlacementPlanner::new(candidates()).with_cost_model(model);
    let breakdown = planner.lowered_cover_cost(graph, plan).unwrap();
    assert_eq!(breakdown.regions, [None, None, None]);
    assert_eq!(
        breakdown.transfers,
        [Some(PlacementCost::estimate(Duration::from_micros(7), 4))]
    );
    assert_eq!(breakdown.total, None);

    let mut wrong_device = plan.clone();
    wrong_device
        .partitions
        .iter_mut()
        .find(|region| region.ep == edge.from_ep)
        .unwrap()
        .device = DeviceId::new(DeviceType::Custom(42), 8);
    assert!(planner.lowered_cover_cost(graph, &wrong_device).is_err());

    let mut wrong_transfer = plan.clone();
    wrong_transfer.transfers[0].from = DeviceId::new(DeviceType::Custom(42), 8);
    let error = planner
        .lowered_cover_cost(graph, &wrong_transfer)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not match the selected device")
    );

    let replacement = device
        .as_any()
        .unwrap()
        .downcast_ref::<crate::PluginExecutionProvider>()
        .unwrap()
        .with_mixed_device_placement(0)
        .unwrap();
    let mut replaced = candidates();
    replaced
        .iter_mut()
        .find(|candidate| candidate.ep == edge.from_ep)
        .unwrap()
        .provider = Arc::new(replacement);
    let error = PlacementPlanner::new(replaced)
        .lowered_cover_cost(graph, plan)
        .unwrap_err();
    assert!(error.to_string().contains("offering provider"), "{error}");
    assert_eq!(stats()[3], 1, "pricing must not recompile a region");
}

#[test]
fn ordered_unexecutable_legacy_splits_allow_a_closed_device_host_cover() {
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let nodes = graph.topological_order().unwrap();
    let bridge = graph.node(nodes[1]);
    let offer = SourceRegionClaim {
        node_ids: vec![bridge.id()],
        input_values: bridge.input_values().collect(),
        output_values: bridge.output_values().collect(),
        lowered_work: None,
    };
    for (device_peer, graph_claim, fallback, governed_cuts) in [
        (true, false, false, true),
        (false, true, false, true),
        (false, false, false, true),
        (true, false, true, true),
        (false, true, true, true),
        (true, false, false, false),
        (false, true, false, false),
    ] {
        let label = format!(
            "ordered-ineligible-split-{device_peer}-{graph_claim}-{fallback}-{governed_cuts}"
        );
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
        let mut host = AcceleratorEp::new(vec![]);
        host.device = DeviceId::cpu();
        host.host_model_paths = Some(ModelPathLog::default());
        host.host_offers = Some(Vec::new());
        host.host_retained_offers = Some(vec![offer.clone()]);
        host.return_host_artifact = true;
        let host = Arc::new(host);
        let completion = cpu_slot(4);
        let context: Arc<dyn ExecutionProvider> = if fallback {
            completion.provider.clone()
        } else {
            host.clone()
        };
        let device = crate::PluginExecutionProvider::new(fixture.spec().clone(), context).unwrap();
        let device = Arc::new(if governed_cuts {
            device.with_mixed_device_placement(0).unwrap()
        } else {
            device
        });
        let mut head = AcceleratorEp::new(vec!["Neg"]);
        if graph_claim {
            head.graph_claims.push("Neg");
        }
        head.device = DeviceId::new(
            if device_peer {
                DeviceType::Custom(24)
            } else {
                DeviceType::Mlx
            },
            0,
        );
        let mut middle = AcceleratorEp::new(vec!["Relu"]);
        middle.device = if device_peer {
            DeviceId::new(DeviceType::Custom(25), 0)
        } else {
            DeviceId::cpu()
        };
        let head = Arc::new(head);
        let middle = Arc::new(middle);
        let limits = OnnxLoadLimits::default();
        let providers: [Arc<dyn ExecutionProvider>; 4] =
            [head.clone(), middle.clone(), device.clone(), host.clone()];
        let slots: Vec<_> = providers
            .into_iter()
            .zip(0_u32..)
            .map(|(provider, id)| ProviderPlacement {
                provider,
                ep: EpId(id),
            })
            .chain(std::iter::once(completion.clone()))
            .collect();
        // Inspect the proposed transfers before checking whether the
        // selected providers actually permit extraction.
        let cache = source_view_cache(&graph).unwrap();
        let regions = select_priority_regions(&graph, &cache, &slots, Vec::new(), None, None)
            .unwrap()
            .into_cover(&graph, &cache);
        let legacy = select_placement_regions(&graph, regions, &slots).unwrap();
        assert_eq!(legacy.transfers.len(), 2);
        assert_eq!(
            legacy
                .transfers
                .iter()
                .all(|edge| !edge.from.is_host_accessible() && !edge.to.is_host_accessible()),
            device_peer
        );
        if graph_claim {
            let source = placement_source(&graph, &slots, &limits, executor_owns_node).unwrap();
            let discovery = place_regions(source, &slots, None).unwrap();
            assert!(
                matches!(discovery, ControlFlow::Break(placement_summary)
                    if placement_summary.contains("graph-backed claim")),
                "{label}: a standalone kernel cannot execute the selected graph claim"
            );
        }
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(head)
                .then(middle)
                .then(device)
                .then(host.clone()),
            false,
            true,
            fallback.then(|| completion.provider.clone()),
            None,
            &limits,
        );
        if !governed_cuts {
            assert!(
                matches!(built, Err(SessionError::OrderedProviderDeclined { reason })
                    if reason.contains("unsupported operator ai.onnx::Relu")),
                "{label}: keep the original primary decline without a certified cover"
            );
            assert_eq!(stats()[3], 0);
            continue;
        }
        let mut session = built.unwrap_or_else(|error| panic!("{label}: {error}"));
        let plan = session.routing().map(|routes| &routes.program.plan);
        if fallback {
            assert!(plan.is_none());
            assert!(Arc::ptr_eq(
                session.allocation_provider(),
                &completion.provider
            ));
        } else {
            let plan = plan.unwrap();
            let [first, middle, last] = plan.partitions.as_slice() else {
                panic!("{label}: expected three regions");
            };
            let owners = if device_peer || graph_claim {
                [EpId(2), EpId(3), EpId(2)]
            } else {
                [EpId(0), EpId(1), EpId(0)]
            };
            assert_eq!([first.ep, middle.ep, last.ep], owners);
            assert_eq!(plan.transfers.len(), 2);
        }
        let expect_device_cover = (device_peer || graph_claim) && !fallback;
        assert_eq!(stats()[3], if expect_device_cover { 2 } else { 0 });
        assert_eq!(
            host.compiled_host_claims.lock().unwrap().len(),
            usize::from(expect_device_cover)
        );
        for value in [-4., 3.] {
            let input = Tensor::from_f32(&[1], &[value]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [value.min(0.)]
            );
        }
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[test]
fn ordered_host_cover_recovers_across_a_declined_strict_device_slot() {
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [first, second, third] = graph.topological_order().unwrap().try_into().unwrap();
    let offer = |node_ids: Vec<NodeId>| SourceRegionClaim {
        input_values: graph.node(node_ids[0]).input_values().collect(),
        output_values: graph
            .node(*node_ids.last().unwrap())
            .output_values()
            .collect(),
        node_ids,
        lowered_work: None,
    };
    for (governed, suppress_dump) in [(false, false), (true, false), (true, true)] {
        let label = format!("strict-device-between-host-offers-{governed}-{suppress_dump}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
        let weights = weights();
        let limits = OnnxLoadLimits::default();
        let mut head = AcceleratorEp::new(vec![]);
        head.host_model_paths = Some(ModelPathLog::default());
        head.host_offers = Some(vec![offer(vec![first, second]), offer(vec![first])]);
        head.return_host_artifact = true;
        let mut completion = AcceleratorEp::new(vec![]);
        completion.device = DeviceId::cpu();
        completion.inner = CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(caller_bound_compiler(&weights, limits));
        completion.host_model_paths = Some(ModelPathLog::default());
        completion.host_retained_offers = Some(vec![offer(vec![second])]);
        completion.host_offers = Some(vec![offer(vec![second, third])]);
        completion.return_host_artifact = true;
        let head = Arc::new(head);
        let completion = Arc::new(completion);
        let device =
            crate::PluginExecutionProvider::new(fixture.spec().clone(), completion.clone())
                .unwrap();
        assert!(device.device_id().is_host_accessible());
        let device = if governed {
            device.with_mixed_device_placement(0).unwrap()
        } else {
            device
        };
        let device = Arc::new(if suppress_dump {
            device.without_ep_context_dump().unwrap()
        } else {
            device
        });
        let allow_cuts = governed && !suppress_dump;
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights,
            crate::ExecutionProviderOrder::new(head.clone()).then(device),
            false,
            true,
            Some(completion.clone()),
            None,
            &limits,
        )
        .unwrap_or_else(|error| panic!("{label}: {error}"));
        let plan = &session.routing().unwrap().program.plan;
        let expected = if allow_cuts {
            vec![
                (EpId(1), vec![first]),
                (EpId(2), vec![second]),
                (EpId(1), vec![third]),
            ]
        } else {
            vec![(EpId(0), vec![first]), (EpId(2), vec![second, third])]
        };
        assert_eq!(plan.is_compiled_host_cover(), !allow_cuts);
        assert_eq!(
            plan.partitions
                .iter()
                .map(|part| (part.ep, part.nodes.clone()))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            head.compiled_host_claims.lock().unwrap().len(),
            usize::from(!allow_cuts)
        );
        assert_eq!(completion.compiled_host_claims.lock().unwrap().len(), 1);
        assert_eq!(stats()[3], if allow_cuts { 2 } else { 0 });
        for value in [-1., 2.] {
            let input = Tensor::from_f32(&[1], &[value]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [value.min(0.)]
            );
        }
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[test]
fn ordered_custom_device_cover_can_win_without_a_terminal_fallback() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-custom-device-without-terminal-fallback",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path.clone(), "ordered");
    // SAFETY: the per-test image supplies a synchronous callback that writes three counters.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let build_stats =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let capability_calls = || {
        let mut counts = [0; 3];
        // SAFETY: the image stays live and the slice has room for all three counters.
        unsafe { build_stats(counts.as_mut_ptr()) };
        counts[1]
    };
    let (graph, [writer, relu]) = deferred_device_host_relu_graph();
    let deferred = graph.node(writer).outputs()[0].unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let host: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let order = crate::ExecutionProviderOrder::new(host.clone()).then(device);
    let build = |source| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            order.clone(),
            false,
            true,
            None,
            None,
            &limits,
        )
    };
    let before = ORDERED_REGION_DISCOVERY_CALLS.get();
    let attempts = ORDERED_DEVICE_COVER_ATTEMPTS.get();
    let before_capability = capability_calls();
    let source = graph.clone();
    let original_writer = std::ptr::from_ref(source.node(writer));
    let mut session = build(source).unwrap();
    assert!(std::ptr::eq(original_writer, session.graph().node(writer)));
    assert_eq!(
        capability_calls() - before_capability,
        5,
        "mixed recovery must reuse both the whole decline and the exact Device cuts"
    );
    assert!(Arc::ptr_eq(session.allocation_provider(), &host));
    let plan = &session.routing().unwrap().program.plan;
    let [device, host_region] = plan.partitions.as_slice() else {
        panic!("expected Device and listed Host regions");
    };
    assert_eq!(
        (device.ep, device.nodes.as_slice()),
        (EpId(1), &[writer][..])
    );
    assert!(device.is_compiled_device());
    assert_eq!(
        (host_region.ep, host_region.nodes.as_slice()),
        (EpId(0), &[relu][..])
    );
    let [transfer] = plan.transfers.as_slice() else {
        panic!("expected one fixed Device-to-Host transfer");
    };
    assert_eq!(
        (transfer.from_ep, transfer.to_ep, transfer.value),
        (EpId(1), EpId(0), deferred)
    );
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [4.]);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert_eq!(stats()[3], 1);
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 1);

    let mut uncovered = graph;
    uncovered.node_mut(writer).set_op_type("Unclaimed");
    assert!(matches!(
        build(uncovered),
        Err(SessionError::UnsupportedOp { domain, op_type, reason, .. })
            if domain == "fixture" && op_type == "Unclaimed"
                && reason.contains(CLOSED_SOURCE_REGION_REQUIRED)
    ));
    assert_eq!(stats()[3], 1, "an unclaimed source must not reach Compile");
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 2);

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
    let mut session =
        build(symbolic.clone()).expect("the symbolic coordinates stay private to Host");
    let plan = &session.routing().unwrap().program.plan;
    let [device, host_region] = plan.partitions.as_slice() else {
        panic!("expected Device computation and private Host coordinates");
    };
    assert_eq!(
        (device.ep, device.nodes.as_slice()),
        (EpId(1), &[writer][..])
    );
    assert!(device.is_compiled_device());
    assert_eq!(
        (host_region.ep, host_region.nodes.as_slice()),
        (EpId(0), &[nonzero, shape][..])
    );
    let [transfer] = plan.transfers.as_slice() else {
        panic!("only the fixed Device result may cross to Host");
    };
    assert_eq!(
        (transfer.from_ep, transfer.to_ep, transfer.value),
        (EpId(1), EpId(0), deferred)
    );
    assert!(!nxrt_ir::is_fully_static(
        plan.legalized_graph
            .as_deref()
            .unwrap()
            .value(coords)
            .shape()
    ));
    for (input, count) in [([0., 0.], 1), ([3., 1.], 2)] {
        let x = Tensor::from_f32(&[2], &input).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    drop(session);
    assert_eq!(stats()[3], 2);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 3);

    let mut container = symbolic.clone();
    let sequence = container.create_named_value("unused_sequence", DataType::Undefined, vec![]);
    container
        .value_mut(sequence)
        .set_declared_type(Some(nxrt_ir::onnx::TypeProto {
            value: Some(nxrt_ir::onnx::type_proto::Value::SequenceType(
                Default::default(),
            )),
            ..Default::default()
        }));
    let rows = symbolic.intern_symbol("unproved_cut");
    symbolic.value_mut(deferred).set_shape(vec![rows.into()]);
    assert!(matches!(
        build(symbolic),
        Err(SessionError::OrderedProviderDeclined { reason })
            if reason.contains("cpu_ep") && reason.contains("Deferred")
    ));
    assert_eq!(
        stats()[3],
        2,
        "a symbolic cut must not reach Device Compile"
    );
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 4);

    let Err(error) = build(container) else {
        panic!("source with a declared container unexpectedly built");
    };
    assert!(
        matches!(&error, SessionError::OrderedProviderDeclined { reason }
            if reason.contains("cpu_ep") && reason.contains("Deferred")),
        "{error}"
    );
    assert_eq!(stats()[3], 2);
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before + 1);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 5);
    assert_eq!(
        ORDERED_REGION_DISCOVERY_AT_DEVICE_ATTEMPT.get(),
        before + 1,
        "a declared container must keep legacy discovery before its Device retry"
    );
}

#[test]
fn ordered_symbolic_terminal_cover_recovers_after_device_decline() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-symbolic-terminal-cover",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    for fail_after_device_compile in [false, true] {
        let (mut graph, nodes) = private_symbolic_host_graph_with_negation();
        if fail_after_device_compile {
            graph.set_opset_import("fixture", 1);
            graph.node_mut(nodes[0]).set_op_type("Deferred");
            graph.node_mut(nodes[0]).set_domain("fixture");
        }
        let cache = source_view_cache(&graph).unwrap();
        let view = nxrt_ir::GraphView::new(&graph, &cache);
        let members: Vec<_> = view.nodes().collect();
        let claim = SourceRegionClaim::from_membership(&view, &members, |_| true);
        let tail_members: Vec<_> = members
            .iter()
            .copied()
            .filter(|&index| view.node_id(index) != nodes[0])
            .collect();
        let tail = SourceRegionClaim::from_membership(&view, &tail_members, |index| {
            tail_members.contains(&index)
        });
        let weights = weights();
        let limits = OnnxLoadLimits::default();
        let mut fallback = AcceleratorEp::new(Vec::new());
        fallback.inner = CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(caller_bound_compiler(&weights, limits));
        fallback.device = DeviceId::cpu();
        fallback.compiled_regions_only = true;
        fallback.return_host_artifact = true;
        fallback.legacy_optimizer_decline = Some("terminal fixture needs its source region");
        fallback.host_model_paths = Some(ModelPathLog::default());
        fallback.host_offers = Some(vec![claim.clone()]);
        fallback.host_retained_offers = Some(vec![tail.clone()]);
        fallback.prepared_host_decline = fail_after_device_compile
            .then_some("selected Host region declined after Device Compile");
        fallback.host_search_events = Some(Mutex::default());
        let fallback = Arc::new(fallback);
        let owner: Arc<dyn ExecutionProvider> = fallback.clone();
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), owner.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        let mut first = AcceleratorEp::new(Vec::new());
        first.compiled_regions_only = true;
        first.host_model_paths = Some(ModelPathLog::default());
        first.legacy_optimizer_decline = Some("first fixture cannot prepare this source");
        let attempts = ORDERED_DEVICE_COVER_ATTEMPTS.get();
        let discovery = ORDERED_REGION_DISCOVERY_CALLS.get();
        let result = crate::session_build::build_ordered_with_mode(
            graph,
            weights,
            crate::ExecutionProviderOrder::new(Arc::new(first)).then(device),
            false,
            true,
            Some(owner.clone()),
            None,
            &limits,
        );
        assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts + 1);
        assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), discovery);
        assert_eq!(stats()[3], usize::from(fail_after_device_compile));
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(
            *fallback
                .host_search_events
                .as_ref()
                .unwrap()
                .lock()
                .unwrap(),
            [if fail_after_device_compile {
                "retained"
            } else {
                "offers"
            }]
        );
        if fail_after_device_compile {
            let Err(error) = result else {
                panic!("an accepted Device/Host build failure must be terminal")
            };
            assert!(
                error
                    .to_string()
                    .contains("selected Host region declined after Device Compile"),
                "{error}"
            );
            assert_eq!(*fallback.compiled_host_claims.lock().unwrap(), [tail]);
            continue;
        }
        let mut session = result.expect("a Device miss must not hide an exact terminal Host offer");
        assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
        let plan = &session.routing().unwrap().program.plan;
        assert!(plan.is_compiled_host_cover());
        assert!(plan.transfers.is_empty());
        assert_eq!(
            plan.node_placement,
            nodes.into_iter().map(|id| (id, EpId(2))).collect()
        );
        assert_eq!(*fallback.compiled_host_claims.lock().unwrap(), [claim]);
        for (value, count) in [(0., 0), (3., 1)] {
            let input = Tensor::from_f32(&[1], &[value]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
                [1, count]
            );
        }
    }
}
