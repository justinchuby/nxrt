use super::*;

#[test]
fn ordered_compile_only_fallback_completes_custom_device_cover_without_leaf_discovery() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-custom-device-with-fallback",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (graph, [writer, relu]) = deferred_device_host_relu_graph();
    let deferred = graph.node(writer).outputs()[0].unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let fallback: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), fallback.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let requested = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Abs",
                requires_retained: true,
                compiled: Arc::new(Default::default()),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let order = crate::ExecutionProviderOrder::new(requested).then(device);
    let build = |source| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            order.clone(),
            false,
            true,
            Some(fallback.clone()),
            None,
            &limits,
        )
    };
    let before = ORDERED_REGION_DISCOVERY_CALLS.get();
    let mut session = build(graph).unwrap();
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let plan = &session.routing().unwrap().program.plan;
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected Device and terminal Host fallback regions");
    };
    assert_eq!(
        (device.ep, device.nodes.as_slice()),
        (EpId(1), &[writer][..])
    );
    assert!(device.is_compiled_device());
    assert_eq!((host.ep, host.nodes.as_slice()), (EpId(2), &[relu][..]));
    let [transfer] = plan.transfers.as_slice() else {
        panic!("expected one fixed Device-to-Host transfer");
    };
    assert_eq!(
        (transfer.from_ep, transfer.to_ep, transfer.value),
        (EpId(1), EpId(2), deferred)
    );
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [4.]);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert_eq!(stats()[3], 1);
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);

    // The Device/Host cut is fixed; only the Host's NonZero output is symbolic.
    let (mut symbolic, [writer, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let before_attempt = ORDERED_DEVICE_COVER_ATTEMPTS.get();
    let mut whole = build(symbolic.clone()).unwrap();
    assert_host_owner(&whole.routing().unwrap().program.plan, EpId(2));
    assert!(Arc::ptr_eq(whole.allocation_provider(), &fallback));
    assert_eq!(whole.run(&[("x", &x)]).unwrap()[0].to_vec_i64(), [1, 1]);
    drop(whole);
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), before_attempt + 1);

    symbolic.set_opset_import("fixture", 1);
    symbolic.node_mut(writer).set_op_type("Deferred");
    symbolic.node_mut(writer).set_domain("fixture");
    let edge = symbolic.node(writer).output_values().next().unwrap();
    let input = symbolic.inputs()[0];
    symbolic.value_mut(input).set_shape(static_shape([2]));
    symbolic.value_mut(edge).set_shape(static_shape([2]));
    let mut symbolic_cut = symbolic.clone();
    let rows = symbolic_cut.intern_symbol("rows");
    symbolic_cut
        .value_mut(edge)
        .set_shape(vec![nxrt_ir::Dim::Symbolic(rows)]);
    assert!(matches!(
        build(symbolic_cut),
        Err(SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { provider, reason }))
            if provider == "cpu_ep" && reason.contains("Deferred")
    ));
    assert_eq!(
        stats()[3],
        1,
        "an unproved cut never reaches Device Compile"
    );

    let mut session = build(symbolic).unwrap();
    let plan = &session.routing().unwrap().program.plan;
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected Device and terminal Host fallback regions");
    };
    assert_eq!(device.nodes.as_slice(), &[writer]);
    assert!(device.is_compiled_device());
    assert_eq!(
        (host.ep, host.nodes.as_slice()),
        (EpId(2), &[nonzero, shape][..])
    );
    let [transfer] = plan.transfers.as_slice() else {
        panic!("expected one fixed Device-to-Host transfer");
    };
    assert_eq!(transfer.value, edge);
    for (input, count) in [([3., 0.], 1), ([3., 3.], 2)] {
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
}

#[test]
fn ordered_host_compiler_does_not_shadow_a_resident_device_retry() {
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let fallback: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-host-wrapper-with-resident-device",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let plugin = crate::PluginExecutionProvider::new(fixture.spec().clone(), fallback.clone())
        .unwrap()
        .with_mixed_device_placement(0)
        .unwrap();
    let mut wrapper = AcceleratorEp::new(vec![]);
    wrapper.device = plugin.device_id();
    wrapper.reported_device_type = Some(plugin.device_type());
    wrapper.resident_plugin = Some(plugin);
    wrapper.host_model_paths = Some(ModelPathLog::default());
    let other = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_host_region_compiler(Arc::new(SubsetCompiler {
            native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
            op: "Abs",
            requires_retained: true,
            compiled: Arc::new(Default::default()),
            fail_compile: Arc::new(Default::default()),
            work_requests: None,
        }));
    let order = crate::ExecutionProviderOrder::new(Arc::new(wrapper)).then(Arc::new(other));
    let build = |source| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            order.clone(),
            false,
            true,
            Some(fallback.clone()),
            None,
            &limits,
        )
    };
    let before = ORDERED_REGION_DISCOVERY_CALLS.get();
    let (private, [writer, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let edge = private.node(writer).outputs()[0].unwrap();
    let mut session = build(private).unwrap();
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    // A private symbolic result does not veto the earlier Device's fixed cut.
    let plan = &session.routing().unwrap().program.plan;
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected a Device prefix and a terminal Host region");
    };
    assert!(device.is_compiled_device());
    assert_eq!(
        (device.ep, device.nodes.as_slice()),
        (EpId(0), &[writer][..])
    );
    assert_eq!(
        (host.ep, host.nodes.as_slice()),
        (EpId(2), &[nonzero, shape][..])
    );
    let [transfer] = plan.transfers.as_slice() else {
        panic!("expected only the fixed cut");
    };
    assert_eq!(
        (transfer.value, transfer.from_ep, transfer.to_ep),
        (edge, EpId(0), EpId(2))
    );
    for (value, count) in [(0., 0), (3., 1)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [1, count]
        );
    }
    assert_eq!(stats()[3], 1);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let mut session = build(graph).unwrap();
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let plan = &session.routing().unwrap().program.plan;
    assert_eq!(
        plan.partitions
            .iter()
            .map(|region| (region.ep, region.is_compiled_device()))
            .collect::<Vec<_>>(),
        [(EpId(0), true), (EpId(2), false), (EpId(0), true)]
    );
    assert_eq!(stats()[3], 3);
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.]);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
}

#[test]
fn ordered_compile_only_retry_checks_source_budget_after_whole_only_probes() {
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-whole-only-source-budget",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "negating");
    let mut context = AcceleratorEp::new(vec![]);
    context.device = DeviceId::new(DeviceType::Custom(42), 7);
    context.reported_device_type = Some(DeviceType::Cpu);
    let context = Arc::new(context);
    let wrapper = || {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.resident_plugin = Some(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), context.clone()).unwrap(),
        );
        Arc::new(provider)
    };
    let order = crate::ExecutionProviderOrder::new(wrapper()).then(wrapper());
    let fallback: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let build = |source, fallback, limits| {
        crate::session_build::build_ordered_with_mode(
            source,
            weights.clone(),
            order.clone(),
            false,
            true,
            fallback,
            None,
            limits,
        )
    };

    let before = ORDERED_REGION_DISCOVERY_CALLS.get();
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..limits
    };
    assert!(matches!(
        build(graph.clone(), Some(fallback.clone()), &limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            requested: 2,
            maximum: 1,
        }))
    ));
    let session = build(graph.clone(), Some(fallback.clone()), &limits).unwrap();
    assert_host_owner(&session.routing().unwrap().program.plan, EpId(2));
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let mut dormant = graph;
    dormant.set_opset_import("custom.domain", 1);
    dormant.model_functions = kept_fused_add_relu_graph(true).model_functions;
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(dormant.num_nodes()).unwrap(),
        ..limits
    };
    assert!(matches!(
        build(dormant, None, &limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            ..
        }))
    ));
    assert_eq!(stats()[3], 0);
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
}

#[test]
fn ordered_compile_only_candidates_can_select_a_cover_without_legacy_discovery() {
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let mut decline_builds = None;
    for (host_op, legacy_candidate) in [
        ("Relu", false),
        ("Relu", true),
        ("Abs", true),
        ("Abs", false),
    ] {
        let label = format!("ordered-compiled-only-{host_op}-{legacy_candidate}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path.clone(), "negating");
        let compiled = Arc::new(AtomicUsize::new(0));
        let cpu = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op: host_op,
                    requires_retained: true,
                    compiled: compiled.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        );
        let plugin =
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone()).unwrap();
        let device = Arc::new(plugin.with_mixed_device_placement(0).unwrap());
        let mut order = crate::ExecutionProviderOrder::new(cpu.clone()).then(device);
        if legacy_candidate {
            order = order.then(Arc::new(AcceleratorEp::new(vec![])));
        }
        let before = ORDERED_REGION_DISCOVERY_CALLS.get();
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order,
            false,
            true,
            None,
            None,
            &limits,
        );
        let complete_cover = host_op == "Relu";
        assert_eq!(
            ORDERED_REGION_DISCOVERY_CALLS.get() - before,
            usize::from(legacy_candidate),
            "{label}: compile-only cohorts must not run legacy discovery, even after a decline"
        );
        if complete_cover {
            let mut session = built.unwrap_or_else(|error| panic!("{label}: {error}"));
            let owner: Arc<dyn ExecutionProvider> = cpu;
            assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
            let plan = &session.routing().unwrap().program.plan;
            assert_eq!(plan.transfers.len(), 2);
            assert_eq!(
                plan.partitions.iter().map(|p| p.ep).collect::<Vec<_>>(),
                [EpId(1), EpId(0), EpId(1)]
            );
            assert_eq!(compiled.load(Ordering::SeqCst), 1);
            assert_eq!(stats()[3], 2);
            let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [-3.]
            );
        } else {
            assert!(matches!(
                built,
                Err(SessionError::OrderedProviderDeclined { .. })
            ));
            assert_eq!(stats()[3], 0);
            // SAFETY: this test owns the fixture and the synchronous
            // callback fills exactly three counts while the image is live.
            let image = unsafe { libloading::Library::new(&path) }.unwrap();
            let mut builds = [0; 3];
            unsafe {
                image
                    .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                    .unwrap()(builds.as_mut_ptr());
            }
            if legacy_candidate {
                assert!(builds[1] > 0);
                decline_builds = Some(builds);
            } else {
                assert_eq!(
                    Some(builds),
                    decline_builds,
                    "the compile-only cohort must not retry the Device decline"
                );
            }
        }
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[test]
fn legacy_mixed_discovery_does_not_probe_compile_only_source_leaves() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "closed-source-leaf-discovery",
        "plugin_ordered_regions.c",
    );
    let (device, _, stats) = deferred_region_provider(path, "negating");
    let graph = build_chain(&["Neg", "Relu"]);
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let mut slots = [
        ProviderPlacement {
            ep: EpId(4),
            provider: linked_compile_only_cpu(&weights, limits),
        },
        ProviderPlacement {
            ep: EpId(2),
            provider: device,
        },
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(AcceleratorEp::new(vec!["Neg", "Relu"])),
        },
    ];
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    assert!(matches!(
        classify_placement(&graph, &slots, &limits),
        Ok(PlacementDecision::SingleProvider(EpId(0)))
    ));
    assert_eq!(
        SOURCE_LEAF_DISCOVERY_CALLS.get() - before,
        0,
        "the only possible whole owner needs no partition search"
    );

    for (available, uncovered) in [(vec![], "Neg"), (vec!["Neg"], "Relu")] {
        slots[2].provider = Arc::new(AcceleratorEp::new(available));
        let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let error = classify_placement(&graph, &slots, &limits).unwrap_err();
        let SessionError::UnsupportedOp {
            op_type,
            execution_providers,
            reason,
            ..
        } = error
        else {
            panic!("keep the unsupported source diagnostic: {error}");
        };
        assert_eq!(op_type, uncovered);
        assert_eq!(execution_providers, "cpu_ep, fixture, accel_ep");
        assert!(reason.contains("cpu_ep: requires a closed source region"));
        assert!(reason.contains("fixture: requires a closed source region"));
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get() - before, 0);
    }

    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let first = view
        .node_index(graph.topological_order().unwrap()[0])
        .unwrap();
    let seed = SourceRegionClaim::from_membership(&view, &[first], |node| node == first);
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    let error = plan_with_selected_host_regions(
        &graph,
        &slots[..2],
        vec![(slots[0].ep, seed)],
        &weights,
        None,
        &limits,
    )
    .unwrap_err();
    assert!(
        matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
            if op_type == "Relu" && reason.contains("requires a closed source region")),
        "{error}"
    );
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);

    let (custom_source, _) = deferred_device_graph();
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    assert!(matches!(
        classify_placement(&custom_source, &slots, &limits),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert_eq!(
        SOURCE_LEAF_DISCOVERY_CALLS.get() - before,
        0,
        "a custom source refusal needs no partition search"
    );
    assert_eq!(stats()[3], 0);
}

#[test]
fn ordered_implicit_cpu_nomination_does_not_hide_device_host_coverage() {
    use nxrt_ep_api::resources::ExecutionResources;
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    let values: Vec<_> = graph.values().keys().collect();
    for id in values {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let nodes = graph.topological_order().unwrap();
    let bridge = graph.node(nodes[1]);
    let bridge_offer = SourceRegionClaim {
        node_ids: vec![bridge.id()],
        input_values: bridge.input_values().collect(),
        output_values: bridge.output_values().collect(),
        lowered_work: None,
    };
    let make_host = |memory: Option<&CpuMemoryResources>| {
        let mut host = AcceleratorEp::new(vec![]);
        host.device = DeviceId::cpu();
        host.host_model_paths = Some(ModelPathLog::default());
        host.host_offers = Some(Vec::new());
        host.host_retained_offers = Some(vec![bridge_offer.clone()]);
        host.return_host_artifact = true;
        if let Some(memory) = memory {
            host.inner = CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap();
        }
        Arc::new(host)
    };
    for (hetero, same_host, whole_fallback, scoped) in [
        (true, true, false, false),
        (false, true, false, false),
        (true, false, false, false),
        (true, true, true, false),
        (true, true, false, true),
        (true, false, false, true),
        (true, true, true, true),
    ] {
        let label = format!("ordered-implicit-cpu-{hetero}-{same_host}-{whole_fallback}-{scoped}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
        let memory = scoped.then(|| {
            let manager = ProcessMemoryManager::new().unwrap();
            let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                1 << 20,
                0,
            )));
            CpuMemoryResources::default()
                .with_buffer_memory(CpuBufferMemory::governed(&manager, governor).unwrap())
                .unwrap()
        });
        let context = make_host(memory.as_ref());
        let listed = if same_host {
            context.clone()
        } else {
            make_host(memory.as_ref())
        };
        let resources = scoped.then(|| {
            Arc::new(
                ExecutionResources::new(context.resource_domain().unwrap().clone(), Vec::new())
                    .unwrap(),
            )
        });
        let plugin = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), context.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        let fallback = whole_fallback.then(|| -> Arc<dyn ExecutionProvider> {
            if let Some(memory) = &memory {
                Arc::new(CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap())
            } else {
                cpu_slot(2).provider
            }
        });
        if hetero && same_host && !whole_fallback {
            let slots = [
                ProviderPlacement {
                    ep: EpId(0),
                    provider: listed.clone(),
                },
                ProviderPlacement {
                    ep: EpId(1),
                    provider: plugin.clone(),
                },
                cpu_slot(2),
            ];
            assert!(matches!(
                classify_placement(&graph, &slots, &OnnxLoadLimits::default()),
                Ok(PlacementDecision::SingleProvider(EpId(2)))
            ));
        }
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(listed.clone()).then(plugin),
            false,
            hetero,
            fallback.clone(),
            resources.clone(),
            &OnnxLoadLimits::default(),
        );
        if hetero && same_host && !whole_fallback {
            let mut session = built.expect("the implicit CPU cannot mask a listed closed cover");
            let owner: Arc<dyn ExecutionProvider> = context.clone();
            assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
            if let Some(resources) = &resources {
                let host = session.native_regions().next().unwrap();
                assert!(
                    host.execution_resources()
                        .is_some_and(|bound| Arc::ptr_eq(bound, resources))
                );
            }
            let plan = &session.routing().unwrap().program.plan;
            assert_eq!(plan.partitions.len(), 3);
            assert_eq!(
                plan.transfers
                    .iter()
                    .map(|edge| (edge.value, edge.from_ep, edge.to_ep))
                    .collect::<Vec<_>>(),
                [
                    (bridge_offer.input_values[0], EpId(1), EpId(0)),
                    (bridge_offer.output_values[0], EpId(0), EpId(1)),
                ]
            );
            for (index, region) in plan.partitions.iter().enumerate() {
                assert_eq!(region.nodes, [nodes[index]]);
                assert_eq!(region.ep, EpId(u32::from(index != 1)));
                if index == 1 {
                    assert!(matches!(
                        region.execution,
                        PartitionExecution::CompiledHost(_)
                    ));
                } else {
                    assert!(region.is_compiled_device());
                }
            }
            assert_eq!(
                context.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&bridge_offer)
            );
            for (value, expected) in [(3., 0.), (-1., -1.), (-2., -2.)] {
                let input = Tensor::from_f32(&[1], &[value]).unwrap();
                assert_eq!(
                    session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                    [expected]
                );
            }
            drop(session);
            assert_eq!(stats()[3], 2);
        } else {
            if let Some(fallback) = &fallback {
                let session = built.expect("the explicit whole fallback keeps its priority");
                assert!(Arc::ptr_eq(session.allocation_provider(), fallback));
                assert!(session.routing().is_none());
            } else {
                assert!(
                    matches!(built, Err(SessionError::OrderedProviderDeclined { .. })),
                    "{label}"
                );
            }
            assert!(context.compiled_host_claims.lock().unwrap().is_empty());
            assert!(listed.compiled_host_claims.lock().unwrap().is_empty());
            assert_eq!(stats()[3], 0);
        }
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[test]
fn region_inventory_compiles_only_uncovered_host_suffix_and_publishes_feedback() {
    use crate::state::{
        GraphStateBinding, StateDecision, StateExtent, TensorSlot, TensorStateSpec,
    };
    let group = crate::SharedWeightGroup::new("mixed-feedback");
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-split",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "ordered");
    let host: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    let provider =
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone()).unwrap();
    let (mut graph, writer) = deferred_device_graph();
    let middle = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    let suffix = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(middle)], vec![z]));
    graph.set_outputs(vec![z]);
    let built = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .weight_sharing_group(&group)
        .execution_provider(Arc::new(provider.with_mixed_device_placement(0).unwrap()))
        .build();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(matches!(
            built,
            Err(SessionError::Optimize(
                nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
            ))
        ));
        assert_eq!(stats(), [0; 4]);
        return;
    }
    let mut session = built.unwrap();
    assert!(
        Arc::ptr_eq(session.exec.allocation_provider(), &host),
        "the compiler fork must not replace the original session allocation owner"
    );
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].nodes, [writer]);
    assert!(plan.partitions[0].is_compiled_device());
    assert_eq!(plan.partitions[1].nodes, [suffix]);
    assert!(matches!(
        plan.partitions[1].execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(plan.transfers.len(), 1);
    session
        .visit_initial_node_execution_states(|_, _| panic!("hidden initial state"))
        .unwrap();
    session
        .visit_node_execution_states(|_, _| panic!("hidden live state"))
        .unwrap();
    for (value, expected) in [(-4., 0.), (4., 5.)] {
        let input = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
    }
    let spec = TensorStateSpec::new(
        &group,
        vec![TensorSlot {
            name: "counter".into(),
            dtype: DataType::Float32,
            shape: vec![StateExtent::Fixed(1)],
        }],
    )
    .unwrap();
    let mut feedback = session
        .bind_state(
            &spec,
            &[GraphStateBinding {
                slot: "counter",
                input: "x",
                output: "z",
            }],
        )
        .unwrap();
    let start = |value| {
        spec.start(vec![("counter", Tensor::from_f32(&[1], &[value]).unwrap())])
            .unwrap()
    };
    let head = start(-4.);
    let version = head.version().unwrap();
    let aborted = feedback
        .run_with_decision(head.reserve(&version).unwrap(), &[], |outputs| {
            assert_eq!(outputs[0].to_vec_f32(), [0.]);
            Ok(StateDecision::Abort)
        })
        .unwrap();
    assert!(aborted.is_none());
    assert_eq!(head.version().unwrap(), version);
    for expected in [0., 1.] {
        let step = feedback
            .run(head.reserve(&head.version().unwrap()).unwrap(), &[])
            .unwrap();
        assert_eq!(
            step.state.get().get("counter").unwrap().to_vec_f32(),
            [expected]
        );
    }
    // Both failures occur after enqueue. Neither can publish a candidate.
    for (value, reason) in [
        (-1., "failed after enqueue"),
        (-2., "fixture replay fence failed"),
    ] {
        let failed = start(value);
        let before = failed.version().unwrap();
        let Err(error) = feedback.run(failed.reserve(&before).unwrap(), &[]) else {
            panic!("expected {reason}");
        };
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(failed.version().unwrap(), before);
        let pin = failed.pin().unwrap();
        assert_eq!(pin.get().get("counter").unwrap().to_vec_f32(), [value]);
        assert!(failed.reserve(&before).is_ok());
    }
    assert_eq!(stats()[3], 1);
    assert_eq!(group.stats().active_sessions, 1);
    drop(feedback);
    assert_eq!(group.stats().active_sessions, 0);
}

#[test]
fn ordinary_governed_rejects_cpu_only_and_propagates_capability_failure() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-decline",
        "plugin_ordered_regions.c",
    );
    let (provider, _, stats) = deferred_region_provider(path, "ordered");
    let build = |source| {
        crate::InferenceSession::builder()
            .model_graph(source, Default::default())
            .execution_provider(Arc::new(provider.with_mixed_device_placement(0).unwrap()))
            .build()
            .err()
            .expect("expected strict refusal")
    };
    let error = build(build_chain(&["Relu"]));
    assert!(
        matches!(
            error,
            SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. })
        ),
        "{error}"
    );
    // The fixture rejects any capability query for more than four nodes.
    // A callback error must not start singleton discovery.
    let error = build(build_chain(&["Relu"; 5]));
    assert!(
        error
            .to_string()
            .contains("fixture received the wrong graph node count"),
        "{error}"
    );
    assert_eq!(stats(), [0; 4]);
}

#[test]
fn ordinary_governed_feedback_preserves_group_and_publication() {
    use crate::state::{GraphStateBinding, StateExtent, TensorSlot, TensorStateSpec};
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-feedback",
        "plugin_ordered_regions.c",
    );
    let (graph, _) = deferred_device_graph();
    let (provider, ledger, stats) = deferred_region_provider(path, "ordered");
    let group = crate::SharedWeightGroup::new("counter");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let mut forwarded = graph.clone();
    forwarded.set_outputs(vec![graph.outputs()[0], graph.inputs()[0]]);
    // The routed session can forward an input, but its independent Device
    // invocation has only the computed output. Do not grant it the extra port.
    let mut routed = crate::InferenceSession::builder()
        .model_graph(forwarded, Default::default())
        .execution_provider(device.clone())
        .weight_sharing_group(&group)
        .build()
        .unwrap();
    assert!(routed.resident_program().is_err());
    routed
        .visit_initial_node_execution_states(|_, _| panic!("hidden state"))
        .unwrap();
    let input = Tensor::from_f32(&[1], &[3.]).unwrap();
    let outputs = routed.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].to_vec_f32(), [4.]);
    assert_eq!(outputs[1].to_vec_f32(), [3.]);
    drop((outputs, routed));
    assert_eq!(group.stats().active_sessions, 0);
    assert_eq!(ledger.used(Tier::Device), 0);
    assert_eq!(stats()[3], 1);
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(device)
        .weight_sharing_group(&group)
        .build()
        .unwrap();
    assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
    session
        .visit_node_execution_states(|_, _| panic!("hidden state"))
        .unwrap();
    let spec = |owner: &crate::SharedWeightGroup| {
        TensorStateSpec::new(
            owner,
            vec![TensorSlot {
                name: "counter".into(),
                dtype: DataType::Float32,
                shape: vec![StateExtent::Fixed(1)],
            }],
        )
        .unwrap()
    };
    let ports = [GraphStateBinding {
        slot: "counter",
        input: "x",
        output: "y",
    }];
    let program = session
        .resident_program()
        .unwrap()
        .require_owner(&provider)
        .unwrap();
    assert!(
        program
            .prepare_feedback(&spec(&crate::SharedWeightGroup::new("counter")), &ports)
            .is_err()
    );
    let spec = spec(&group);
    let feedback = program.prepare_feedback(&spec, &ports).unwrap();
    let seed = spec
        .initial(vec![("counter", Tensor::from_f32(&[1], &[4.]).unwrap())])
        .unwrap();
    let head = feedback.start(seed).unwrap();
    let version = head.version().unwrap();
    let before = stats();
    let step = || {
        let mut loans = vec![feedback.stream().allocate(4).unwrap()];
        feedback
            .enqueue(
                head.reserve(&head.version().unwrap()).unwrap(),
                &[],
                &mut loans,
                &mut vec![],
            )
            .unwrap()
            .finish()
            .unwrap()
    };
    drop(step());
    assert_eq!(head.version().unwrap(), version);
    let first = step().publish().unwrap();
    let second = step().publish().unwrap();
    assert_eq!(&stats()[1..3], &before[1..3]);
    for (pin, value) in [(first.state, 5f32), (second.state, 6f32)] {
        let resident = pin.get().get("counter").unwrap();
        assert_eq!(
            feedback.stream().readback(resident).unwrap(),
            value.to_ne_bytes()
        );
    }
    drop((head, feedback, session));
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn synchronous_device_regions_bind_all_ports_and_publish_only_after_readback() {
    use nxrt_ep_api::abi::PluginOutputDisposition;
    use nxrt_memory_api::Tier;
    let copy = Some("synchronous-failure");
    let scratch = Some("synchronous-scratch");
    for (kind, mixed, failure, private) in [
        (DeviceType::Custom(42), false, None, false),
        (DeviceType::Custom(42), true, None, false),
        (DeviceType::Custom(42), true, copy, false),
        (DeviceType::Custom(42), true, scratch, false),
        (DeviceType::Custom(42), true, None, true),
        (DeviceType::Custom(42), true, copy, true),
        (DeviceType::Mlx, true, None, false),
        (DeviceType::Mlx, true, copy, false),
    ] {
        let mode = failure.unwrap_or("synchronous");
        let label = format!("sync-ports-{kind:?}-{mixed}-{mode}-{private}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let address = crate::plugin_provider::domain_tests::readback_address(&path);
        let (provider, ledger, stats) = deferred_region_provider_on(path, mode, kind);
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        graph.set_opset_import("fixture", 1);
        let [x, a, y, w, z] = ["x", "a", "y", "w", "z"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
        graph.set_inputs(vec![x]);
        let mut offers = Vec::new();
        let mut neg = |graph: &mut Graph, input, output| {
            let id =
                graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(input)], vec![output]));
            offers.push(SourceRegionClaim {
                node_ids: vec![id],
                input_values: vec![input],
                output_values: vec![output],
                lowered_work: None,
            });
        };
        if mixed {
            neg(&mut graph, x, a);
        }
        let mut node = Node::new(
            NodeId(1),
            "Deferred",
            vec![Some(if mixed { a } else { x })],
            vec![y, w],
        );
        node.set_domain("fixture");
        let writer = graph.insert_node(node);
        if mixed {
            neg(&mut graph, y, z);
            graph.set_outputs(if private {
                vec![x, z, w]
            } else {
                vec![x, y, z, w]
            });
        } else {
            graph.set_outputs(vec![y, w]);
        }
        let weights = weights();
        let limits = OnnxLoadLimits::default();
        let host = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    limits,
                ))),
        );
        // SAFETY: the test owns this image. Its synchronous Compute initializes
        // every declared output and its copy routine never retains Host borrows.
        let mut session = unsafe {
            crate::InferenceSession::from_selected_device_regions(
                &graph,
                &weights,
                host,
                offers,
                provider,
                Some(&[&[writer]]),
                0,
                &limits,
            )
        }
        .unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.partitions.len(), if mixed { 3 } else { 1 });
        assert_eq!(plan.transfers.len(), if mixed { 2 } else { 0 });
        assert_eq!(plan.partitions[usize::from(mixed)].nodes, [writer]);
        if !mixed {
            let program = session.resident_program().unwrap();
            let error = program
                .prepare(&[
                    PluginOutputDisposition::Host,
                    PluginOutputDisposition::Resident,
                ])
                .err()
                .expect("inline Compute cannot publish a resident port")
                .to_string();
            assert!(error.contains("request every output on Host"), "{error}");
            assert_eq!(stats()[1..], [0, 0, 1]);
        }
        let mut lane = session.execution_lane();
        let mut mirror = None;
        for (step, x) in [3., -7., 5.].into_iter().enumerate() {
            let input = Tensor::from_f32(&[1], &[x]).unwrap();
            let inputs = [("x", &input)];
            if failure.is_some() && step > 0 {
                let mut sentinel = Tensor::from_f32(&[1], &[91.]).unwrap();
                // SAFETY: the terminal CPU result has exclusive access to this
                // independent destination until the synchronous run returns.
                let error = unsafe {
                    lane.run_with_external_tensor_bindings(
                        RegionInputs::ScopedHost(&[("x", input.borrow_host().unwrap())]),
                        &mut [crate::ExternalTensorBinding::output_host(
                            "z",
                            &mut sentinel,
                        )],
                    )
                }
                .unwrap_err()
                .to_string();
                assert_eq!(sentinel.to_vec_f32(), [91.]);
                assert!(
                    error.contains(if step > 1 {
                        "Quarantined"
                    } else if failure == scratch {
                        "Device scratch request failed"
                    } else {
                        "second slot"
                    }),
                    "{error}"
                );
                // Scratch refusal must stop before either download.
                let downloaded = if failure == scratch { 8 } else { 16 };
                assert_eq!(stats(), [3, 8, downloaded, 1]);
                assert!(lane.device.workspace.is_none());
                assert_eq!(ledger.used(Tier::Device), 12);
                continue;
            }
            let results = if step == 1 {
                lane.run_scoped_host_inputs(&[("x", input.borrow_host().unwrap())])
                    .unwrap()
            } else {
                lane.run(&inputs).unwrap()
            };
            if mixed {
                assert_ne!(results[0].device_ptr(), input.device_ptr());
            }
            drop(input);
            if private {
                // The first download feeds Neg. The second is published.
                assert_eq!(*mirror.get_or_insert(address(1)), address(1));
                assert_ne!(address(1), address(0));
            } else {
                assert_eq!(results[usize::from(mixed)].device_ptr().addr(), address(1));
            }
            assert_eq!(results.last().unwrap().device_ptr().addr(), address(0));
            let values = results
                .iter()
                .map(|t| t.to_vec_f32()[0])
                .collect::<Vec<_>>();
            let workspace = lane.device.workspace.as_ref().unwrap();
            assert_eq!(workspace.bindings.ports.len(), 3);
            assert!(workspace.region_scratch.is_empty());
            if private {
                assert_eq!(values, [x, x - 1., 2. - x]);
            } else if mixed {
                assert_eq!(values, [x, 1. - x, x - 1., 2. - x]);
            } else {
                assert_eq!(values, [x + 1., x + 2.]);
            }
            assert_eq!(stats(), [3, 4 * (step + 1), 8 * (step + 1), 1]);
            assert_eq!(ledger.used(Tier::Device), 12);
        }
        drop(lane);
        if failure.is_none() {
            assert_eq!(ledger.used(Tier::Device), 0);
            let input = Tensor::from_f32(&[1], &[4.]).unwrap();
            let results = session.run(&[("x", &input)]).unwrap();
            assert_eq!(
                results.last().unwrap().to_vec_f32(),
                [if mixed { -2. } else { 6. }]
            );
            assert_eq!(stats(), [6, 16, 32, 1]);
            assert_eq!(ledger.used(Tier::Device), 0);
        }
    }
}
