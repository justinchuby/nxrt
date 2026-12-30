use super::*;

#[test]
fn ordered_device_region_forwards_unpublished_outputs_across_certified_queues() {
    use nxrt_ep_api::abi::{DeviceDispatchInput, PluginOutputDisposition};
    use nxrt_memory_api::Tier;

    for profile in ["ordered", "queues"] {
        let label = format!("queue-edge-{profile}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (provider, ledger, stats) = deferred_region_provider(path.clone(), profile);
        let (graph, _) = deferred_device_graph();
        let session = crate::InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(provider)
            .build()
            .unwrap();
        let invocation = session
            .resident_program()
            .unwrap()
            .prepare(&[PluginOutputDisposition::Resident])
            .unwrap();
        let producer = invocation.open_device_stream().unwrap();
        let consumer = invocation.open_device_stream().unwrap();
        let resolved = invocation.resolve_resident(None).unwrap();
        let prepare = |x: f32| {
            let seed = invocation.upload_input(0, &x.to_ne_bytes(), None).unwrap();
            let calls = [
                resolved
                    .prepare_dispatch(
                        &producer,
                        [Ok(&seed)],
                        &mut vec![producer.allocate(4).unwrap()],
                        &mut vec![],
                    )
                    .unwrap(),
                resolved
                    .prepare_dispatch(
                        &consumer,
                        [DeviceDispatchInput::EarlierOutput { call: 0, output: 0 }].map(Ok),
                        &mut vec![consumer.allocate(4).unwrap()],
                        &mut vec![],
                    )
                    .unwrap(),
            ];
            (seed, calls)
        };
        if profile == "queues" {
            // SAFETY: this test owns the fixture image and only reads recording counts.
            let image = unsafe { libloading::Library::new(&path) }.unwrap();
            let x = -5f32;
            let (_, mut calls) = prepare(x);
            let before = stats();
            let mut fixed = producer.prepare_fixed_sequence(&mut calls).unwrap();
            fixed
                .run_with_recording_during(&mut nxrt_ep_api::abi::FixedRecording::Initial, || {})
                .unwrap();
            assert!(!fixed.is_captured());
            assert_eq!(fixture_recording_stats(&image), [0, 0]);
            assert_eq!(stats(), before);
            assert_eq!(fixed.readback(1, 0).unwrap(), (x + 2.).to_ne_bytes());
            for input in [9f32, -7.] {
                fixed.refill_input(0, 0, &input.to_ne_bytes()).unwrap();
                assert!(fixed.readback(1, 0).is_err());
                let before = stats();
                fixed.run().unwrap();
                assert_eq!(stats(), before);
                assert_eq!(fixed.readback(0, 0).unwrap(), (input + 1.).to_ne_bytes());
                assert_eq!(fixed.readback(1, 0).unwrap(), (input + 2.).to_ne_bytes());
            }
            // This fixture rejects -1 after submitting the producer.
            fixed.refill_input(0, 0, &(-1f32).to_ne_bytes()).unwrap();
            let error = fixed.run().unwrap_err().to_string();
            assert!(
                error.contains("ordered fixture failed after enqueue"),
                "{error}"
            );
            assert!(fixed.readback(1, 0).is_err());
            producer.ensure_idle().unwrap();
        }
        assert_eq!(ledger.used(Tier::Device), 0);
        for (x, cancel) in [(3f32, false), (4., true), (-7., false)] {
            if cancel && profile != "queues" {
                continue;
            }
            let (_seed, mut calls) = prepare(x);
            let before = stats();
            if cancel {
                let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = producer.run_certified_dispatches_during(&mut calls, || {
                        panic!("independent Host work cancelled");
                    });
                }));
                assert!(unwind.is_err());
                producer.ensure_idle().unwrap();
                assert_eq!(stats(), before);
                assert_eq!(ledger.used(Tier::Device), 4, "only the seed remains");
                continue;
            }
            let results = producer.run_certified_dispatches(&mut calls);
            assert_eq!(
                stats(),
                before,
                "the edge allocates and copies no tensor payloads"
            );
            if profile == "ordered" {
                let error = results.err().unwrap().to_string();
                assert!(error.contains("certified queue transition"), "{error}");
                let result = calls[0].enqueue().unwrap().finish().unwrap();
                assert_eq!(
                    producer.readback(&result[0]).unwrap(),
                    (x + 1.).to_ne_bytes()
                );
            } else {
                let results = results.unwrap();
                assert_eq!(
                    consumer.readback(&results[1].outputs[0]).unwrap(),
                    (x + 2.).to_ne_bytes()
                );
                assert_eq!(
                    producer.readback(&results[0].outputs[0]).unwrap(),
                    (x + 1.).to_ne_bytes()
                );
            }
        }
        assert_eq!(ledger.used(Tier::Device), 0);
    }
}

#[test]
fn ordinary_provider_owned_factory_only_probes_for_uncovered_nodes() {
    use crate::plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
        PluginOutputDisposition, StrictDevicePluginSpec,
    };
    use nxrt_ep_api::resources::ExecutionResources;
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    for (profile, ordinal, suffix, hetero_enabled, ordered_selection, scoped) in [
        ("ordered", 7, None, false, false, false),
        ("ordered", 6, None, false, false, false),
        ("fail-compile", 7, None, false, false, false),
        ("duplicate-claim", 7, None, false, false, false),
        ("ordered", 7, Some("Relu"), false, false, false),
        ("ordered", 7, Some("Relu"), true, false, false),
        ("ordered", 7, Some("Deferred"), false, false, false),
        ("ordered", 7, Some("Deferred"), true, false, false),
        ("ordered", 7, None, false, true, false),
        ("ordered", 7, Some("Deferred"), false, true, false),
        ("ordered", 7, Some("Deferred"), true, true, false),
        ("ordered", 7, Some("Deferred"), false, true, true),
        ("ordered", 7, Some("Relu"), false, true, false),
        ("ordered", 7, Some("Relu"), true, true, false),
        ("ordered", 6, Some("Deferred"), false, true, false),
        ("fail-compile", 7, Some("Deferred"), true, true, false),
        ("no-free-memory", 7, Some("Deferred"), false, false, false),
        ("no-free-memory", 7, Some("Deferred"), true, true, false),
    ] {
        let label = format!(
            "provider-owned-{profile}-{ordinal}-{hetero_enabled}-{ordered_selection}-{scoped}-{}",
            suffix.unwrap_or("root")
        );
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        // SAFETY: this test owns the image and keeps the counter function
        // borrowed only until its library is dropped.
        let fixture = unsafe { libloading::Library::new(&path) }.unwrap();
        let probes =
            unsafe { fixture.get::<unsafe extern "C" fn() -> usize>(b"fixture_memory_probes\0") }
                .unwrap();
        // SAFETY: the fixture owns its allocations, uses the supplied stream
        // and completes each Deferred call on Flush.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                path,
                Some(profile.into()),
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Static,
            )
        }
        .unwrap();
        let memory = if scoped {
            let manager = ProcessMemoryManager::new().unwrap();
            let ledger = LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1 << 20, 0);
            CpuMemoryResources::default()
                .with_buffer_memory(
                    CpuBufferMemory::governed(&manager, Arc::new(LedgerGovernor::new(ledger)))
                        .unwrap(),
                )
                .unwrap()
        } else {
            CpuMemoryResources::default()
        };
        let scoped_primary = scoped.then(|| {
            let mut primary = AcceleratorEp::new(vec![]);
            primary.inner =
                CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap();
            primary.host_compiler_forks = Some(Default::default());
            Arc::new(primary)
        });
        let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(memory).unwrap());
        let resources = scoped.then(|| {
            Arc::new(
                ExecutionResources::new(cpu.resource_domain().unwrap().clone(), vec![]).unwrap(),
            )
        });
        let device = Arc::new(
            crate::PluginExecutionProvider::new(spec, cpu.clone())
                .unwrap()
                .prefer_probed_mixed_device_placement(ordinal),
        );
        let (mut graph, writer) = deferred_device_graph();
        if let Some(op) = suffix {
            let y = graph.outputs()[0];
            let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
            let mut node = Node::new(NodeId(0), op, vec![Some(y)], vec![z]);
            if op == "Deferred" {
                node.set_domain("fixture");
            }
            graph.insert_node(node);
            graph.set_outputs(vec![z]);
        }
        let next_candidate = if ordered_selection && profile == "no-free-memory" {
            let (dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
                "provider-owned-next-device",
                "plugin_ordered_regions.c",
            );
            let (provider, _, _) = deferred_region_provider(path, "dynamic");
            Some((
                dir,
                Arc::new(provider.with_mixed_device_placement(8).unwrap()),
            ))
        } else {
            None
        };
        let mut order = if let Some(primary) = scoped_primary {
            crate::ExecutionProviderOrder::new(primary).then(device)
        } else if ordered_selection {
            crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
                .then(Arc::new(AcceleratorEp::new(vec![])))
                .then(device)
        } else {
            crate::ExecutionProviderOrder::new(device)
        };
        if let Some((_, provider)) = &next_candidate {
            order = order.then(provider.clone());
        }
        let built = crate::session_build::build_ordered_with_mode(
            graph,
            weights(),
            order,
            false,
            hetero_enabled,
            None,
            resources,
            &OnnxLoadLimits::default(),
        )
        .map(crate::InferenceSession::from_region_plan);
        // SAFETY: the fixture synchronously fills three counters in this array.
        let mut counts = [0usize; 3];
        unsafe {
            fixture
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                .unwrap()(counts.as_mut_ptr());
        }
        if profile == "duplicate-claim" {
            let error = built.err().expect("malformed membership must fail");
            assert!(
                matches!(
                    error,
                    SessionError::Ep(EpError::KernelFailed(ref reason))
                        if reason.contains("repeats source node")
                ),
                "{error}"
            );
            assert_eq!(counts, [1, 1, 0]);
            assert_eq!(unsafe { probes() }, 0);
            continue;
        }
        if suffix.is_none() {
            assert_eq!(counts, [1, 1, 1], "one factory, capability and Compile");
        }
        assert_eq!(
            unsafe { probes() },
            usize::from(suffix.is_some() && !scoped),
            "{label}"
        );
        if scoped {
            let error = built
                .err()
                .expect("the caller scope forbids factory replacement");
            assert!(
                matches!(error, SessionError::OrderedProviderDeclined { .. }),
                "{label}: {error}"
            );
            assert_eq!(counts, [1, 1, 0], "{label}");
            continue;
        }
        if ordinal != 7 && suffix.is_some() {
            let error = built
                .err()
                .expect("an operational probe failure must propagate");
            assert!(
                matches!(&error, SessionError::ExecutionProviderUnavailable(reason)
                if reason.contains("could not fund Device regions on ordinal 6")),
                "{label}: {error}"
            );
            assert_eq!(counts[2], 0);
            continue;
        }
        if profile == "no-free-memory" {
            assert_eq!(counts[2], 0, "an unfunded retry must not Compile");
            if ordered_selection {
                let mut session = built.unwrap();
                let plan = session.heterogeneous_plan().unwrap();
                assert_eq!(plan.partitions.len(), 2);
                assert!(
                    plan.partitions
                        .iter()
                        .all(|region| region.ep == EpId(3) && region.is_compiled_device())
                );
                let input = Tensor::from_f32(&[1], &[5.]).unwrap();
                assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [7.]);
            } else {
                assert!(matches!(
                    built,
                    Err(SessionError::ExecutionProviderUnavailable(reason))
                        if reason.contains("no free memory on Device ordinal 7")
                ));
            }
            continue;
        }
        if suffix == Some("Relu") && (!hetero_enabled || ordered_selection) {
            if ordered_selection {
                let error = built
                    .err()
                    .expect("the ordered retry cannot use Host completion");
                // With mixed placement enabled, the subsequent compatibility
                // search reports the unclaimed source op.
                let expected = if hetero_enabled {
                    matches!(error, SessionError::UnsupportedOp { .. })
                } else {
                    matches!(error, SessionError::OrderedProviderDeclined { .. })
                };
                assert!(expected, "{label}: {error}");
            } else {
                assert!(matches!(
                    built,
                    Err(SessionError::Optimize(
                        nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                    ))
                ));
            }
            assert_eq!(
                counts[2], 0,
                "an incomplete Device-only cover never compiles"
            );
        } else if ordinal != 7 || profile == "fail-compile" {
            let error = built
                .err()
                .expect("bad ordinal and failed Compile must propagate");
            let expected = if ordinal != 7 {
                "different Device ordinal"
            } else {
                "injected Deferred Compile failure"
            };
            assert!(error.to_string().contains(expected), "{error}");
        } else {
            let mut session = built.unwrap();
            let plan = session.heterogeneous_plan().unwrap();
            assert_eq!(plan.partitions.len(), 1 + usize::from(suffix.is_some()));
            assert_eq!(plan.partitions[0].nodes, [writer]);
            assert_eq!(
                plan.partitions[0].device,
                DeviceId::new(DeviceType::Custom(42), 7)
            );
            if suffix == Some("Deferred") {
                assert_eq!(counts[2], 2);
                assert!(plan.partitions.iter().all(Partition::is_compiled_device));
                assert!(plan.transfers.is_empty());
            }
            if ordered_selection {
                assert!(plan.partitions.iter().all(|region| region.ep == EpId(2)));
            }
            let value = if suffix == Some("Deferred") { -4. } else { -3. };
            let input = Tensor::from_f32(&[1], &[value]).unwrap();
            let direct = session
                .resident_program()
                .and_then(|program| program.prepare(&[PluginOutputDisposition::Host]));
            if suffix.is_some() {
                assert!(direct.is_err(), "a suffix cannot be skipped");
            } else {
                use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput};
                let result = direct
                    .unwrap()
                    .run(vec![PluginDeviceInput::Host(input.as_bytes())], None)
                    .unwrap();
                let [PluginDeviceOutput::Host(bytes)] = result.as_slice() else {
                    panic!("expected one explicit readback");
                };
                assert_eq!(&bytes[..], &(-2.0f32).to_ne_bytes());
            }
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [match suffix {
                    Some("Relu") => 0.,
                    _ => -2.,
                }]
            );
        }
    }
}

fn retained_device_projection_source(tamper: bool) -> (Graph, NodeId) {
    use nxrt_ir::{dequantize_packed::Format, gguf_functions};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(gguf_functions::DOMAIN, gguf_functions::VERSION as u64);
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 32]));
    let w = g.create_named_value("packed", DataType::Uint8, static_shape([34]));
    let y = g.create_named_value("y", DataType::Float32, static_shape([1, 1]));
    g.add_input(x);
    g.add_output(y);
    let mut bytes = vec![0, 0x3c];
    bytes.extend([2; 32]);
    g.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![34],
            bytes,
        ))),
    );
    let f = gguf_functions::packed_mul_mat(Format::Q8_0, 1, 32).unwrap();
    let mut node = Node::new(NodeId(0), &f.name, vec![Some(x), Some(w)], vec![y]);
    node.set_domain(&f.domain);
    node.overload.clone_from(&f.overload);
    node.version = Some(gguf_functions::VERSION);
    let id = g.insert_node(node);
    let mut body = f.clone();
    if tamper {
        body.node.last_mut().unwrap().output[0] = "product".into();
        body.node.push(onnx::NodeProto {
            op_type: "Identity".into(),
            input: vec!["product".into()],
            output: vec!["Y".into()],
            ..Default::default()
        });
    }
    let mut function = nxrt_loader::build_model_function(&body, Some(12), Arc::from([])).unwrap();
    function.declaration = f;
    g.model_functions.insert(function.key(), function);
    (g, id)
}

#[test]
fn region_source_tracks_live_calls_and_preserves_artifact_diagnostics() {
    let (mut graph, id) = retained_device_projection_source(false);
    let classify = RegionSourceKind::classify;
    assert_eq!(classify(&graph), RegionSourceKind::LiveCalls);
    let mut prepared = graph.clone();
    let mut context = Node::new(NodeId(1), "EPContext", vec![], vec![]);
    context.set_domain("com.microsoft");
    prepared.insert_node(context);
    assert_eq!(classify(&prepared), RegionSourceKind::Prepared);
    assert!(!classify(&prepared).can_skip_closed_leaf_discovery());

    // An unused function catalog does not force expansion or exclude custom ops.
    graph.node_mut(id).set_op_type("Extension");
    assert_eq!(classify(&graph), RegionSourceKind::Custom);
    assert!(classify(&graph).can_skip_closed_leaf_discovery());
    graph.node_mut(id).set_domain("ai.onnx.ml");
    assert_eq!(classify(&graph), RegionSourceKind::Standard);
    graph.node_mut(id).set_domain(nxrt_ir::RUNTIME_DOMAIN);
    assert_eq!(classify(&graph), RegionSourceKind::Prepared);
}

#[test]
fn device_projection_checks_repeated_function_bodies_once_per_opset() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-projection-retention-cache",
        "plugin_ordered_regions.c",
    );
    let (provider, _, _) = deferred_region_provider(path.clone(), "ordered");
    // SAFETY: the test owns this image, and the hook only reads its counter.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let checks = unsafe {
        image
            .get::<unsafe extern "C" fn() -> usize>(b"fixture_retained_function_checks\0")
            .unwrap()
    };
    let (mut source, first) = retained_device_projection_source(false);
    let original = source.node(first).clone();
    let mut call = |label, version, has_attributes| {
        let output = source.create_named_value(label, DataType::Float32, static_shape([1, 1]));
        let mut node = Node::new(
            NodeId(0),
            &original.op_type,
            original.inputs().to_vec(),
            vec![output],
        );
        node.set_domain(original.domain());
        node.overload.clone_from(&original.overload);
        node.version = version;
        if has_attributes {
            node.attributes
                .insert("unverified".into(), Attribute::Int(1));
        }
        node.set_verified_function_specialization(std::num::NonZeroU8::new(14));
        source.add_output(output);
        source.insert_node(node)
    };
    let second = call("second", original.version, false);
    let other_opset = call("other_opset", Some(2), false);
    let attributed = call("attributed", original.version, true);
    let before = unsafe { checks() };
    let projection = provider.device_proposal_projection(&source);
    let after = unsafe { checks() };
    for id in [first, second] {
        assert_eq!(
            projection.node(id).verified_function_specialization(),
            std::num::NonZeroU8::new(14)
        );
    }
    for id in [other_opset, attributed] {
        assert!(
            projection
                .node(id)
                .verified_function_specialization()
                .is_none()
        );
        assert!(source.node(id).verified_function_specialization().is_some());
    }
    assert_eq!(
        after - before,
        3,
        "check the declaration and body once for the repeated calls, and decline the other opset"
    );

    let cache = GraphViewCache::build(&source).unwrap();
    let view = nxrt_ir::GraphView::new(&source, &cache);
    let candidates = view
        .nodes()
        .map(|index| SourceRegionClaim::from_membership(&view, &[index], |node| node == index))
        .collect();
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let before = unsafe { checks() };
    let offers = provider
        .confirm_raw_device_candidates(&source, &resolver, None, candidates)
        .unwrap();
    assert_eq!(
        offers
            .iter()
            .map(|offer| offer.claim().node_ids.as_slice())
            .collect::<Vec<_>>(),
        [&[first][..], &[second][..]],
    );
    assert_eq!(
        unsafe { checks() } - before,
        3,
        "exact callbacks for disjoint cuts reuse only the same catalog and opset proof"
    );
}

#[test]
fn strict_device_verifies_retained_functions_before_compiling_a_source_region() {
    use crate::plugin_interop::PluginOutputDisposition;
    use nxrt_ir::gguf_functions;

    // The base image has the same capability and Compile callbacks but
    // no retention hook. A loader-verified tag must not grant permission.
    let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("no-retention");
    let (provider, _, stats) = deferred_region_provider(path, "ordered");
    let (mut source, id) = retained_device_projection_source(false);
    source.refresh_model_function_specializations();
    assert!(source.node(id).verified_function_specialization().is_some());
    let error = crate::InferenceSession::builder()
        .model_graph(source, Default::default())
        .execution_provider(provider)
        .build()
        .err()
        .expect("missing retention hook");
    assert!(
        error
            .to_string()
            .contains("verified canonical packed operation"),
        "{error}"
    );
    assert_eq!(stats()[3], 0);
    for profile in ["ordered", "symbolic"] {
        let label = format!("retained-projection-{profile}");
        let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            &label,
            "plugin_ordered_regions.c",
        );
        let (provider, _, stats) = deferred_region_provider(path, profile);
        let build = |g| {
            crate::InferenceSession::builder()
                .model_graph(g, Default::default())
                .execution_provider(provider.clone())
                .build()
        };
        let error = build(retained_device_projection_source(true).0)
            .err()
            .expect("mismatched function body");
        assert!(
            error
                .to_string()
                .contains("verified canonical packed operation"),
            "{error}"
        );
        assert_eq!(stats()[3], 0);
        let (g, id) = retained_device_projection_source(false);
        let mut session = build(g).unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.partitions.len(), 1);
        assert_eq!(plan.partitions[0].nodes, [id]);
        assert!(plan.transfers.is_empty());
        assert_eq!(session.inputs().len(), 1);
        let program = session
            .resident_program()
            .unwrap()
            .require_owner(&provider)
            .unwrap();
        let source = program.source();
        assert_eq!(source.initializers().len(), 1);
        assert_eq!(source.node(id).op_type, gguf_functions::PACKED_MUL_MAT);
        assert!(!source.node(id).has_runtime_artifact());
        let invocation = program.prepare(&[PluginOutputDisposition::Host]).unwrap();
        assert_eq!(invocation.requires_extents(), profile == "symbolic");
        let mut lane = session.execution_lane();
        for value in [1., -2.] {
            let x = Tensor::from_f32(&[1, 32], &[value; 32]).unwrap();
            assert_eq!(
                lane.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [64. * value]
            );
        }
        assert_eq!(&stats()[1..], &[256, 8, 1]);
    }
}

#[test]
fn fixed_device_placement_retains_verified_functions_without_leaf_discovery() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "fixed-device-function-retention",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "ordered");
    let (source, call) = retained_device_projection_source(false);
    let weights = weights();
    let device_ep = EpId(1);
    let build = |source: Graph, control, tight_limit: bool| {
        let function = source.model_functions.values().next().unwrap();
        let source_nodes =
            source.num_nodes() + function.declaration.node.len() + function.body.num_nodes();
        let mut limits = OnnxLoadLimits::default();
        if tight_limit {
            limits.expanded_nodes = std::num::NonZeroUsize::new(source_nodes).unwrap();
        }
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                    .then(provider.clone()),
            )
            .load_limits(limits)
            .placement_control(control)
            .build()
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (run, control) in [
        PlacementControl::new().require_exclusive(device_ep),
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([call].into()), device_ep),
    ]
    .into_iter()
    .enumerate()
    {
        let mut session = build(source.clone(), control.clone(), true)
            .expect("the fixed Device may retain the verified original call");
        let plan = session.heterogeneous_plan().unwrap();
        let [region] = plan.partitions.as_slice() else {
            panic!("expected one closed Device offer");
        };
        assert_eq!(
            (region.ep, region.nodes.as_slice()),
            (device_ep, &[call][..])
        );
        assert!(region.is_compiled_device());
        assert!(plan.transfers.is_empty());
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        let input = Tensor::from_f32(&[1, 32], &[-2.; 32]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-128.]
        );
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(stats()[3], run + 1);
        let Err(error) = build(retained_device_projection_source(true).0, control, true) else {
            panic!("a mismatched function body must not enter the fixed Device cover");
        };
        assert!(
            matches!(
                &error,
                SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                    limit: "expanded_nodes",
                    ..
                })
            ),
            "{error:?}"
        );
        assert_eq!(stats()[3], run + 1);
    }
    let stale = PlacementControl::new()
        .require_exclusive(device_ep)
        .pin_region(
            crate::RegionSelector::Nodes([NodeId(u32::MAX)].into()),
            device_ep,
        );
    assert!(matches!(
        build(source, stale, false),
        Err(SessionError::Internal(reason)) if reason.contains("references stale or missing node")
    ));
    assert_eq!(stats()[3], 2);
}

#[test]
fn mixed_partial_pin_keeps_verified_functions_on_device_and_completes_the_host_tail() {
    if !crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "mixed-pinned-device-function",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path.clone(), "ordered");
    let source_with_tail = |tamper| {
        let (mut graph, call) = retained_device_projection_source(tamper);
        let projection = graph.outputs()[0];
        let count = graph.intern_symbol("nonzeros");
        let coordinates = graph.create_named_value(
            "coordinates",
            DataType::Int64,
            vec![nxrt_ir::Dim::Static(2), nxrt_ir::Dim::Symbolic(count)],
        );
        let y = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
        let nonzero = graph.insert_node(Node::new(
            NodeId(0),
            "NonZero",
            vec![Some(projection)],
            vec![coordinates],
        ));
        let shape = graph.insert_node(Node::new(
            NodeId(0),
            "Shape",
            vec![Some(coordinates)],
            vec![y],
        ));
        graph.set_outputs(vec![y]);
        (graph, [call, nonzero, shape], projection)
    };
    let (source, [call, nonzero, shape], projection) = source_with_tail(false);
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let pin =
        |ep| PlacementControl::new().pin_region(crate::RegionSelector::Nodes([call].into()), ep);
    let build = |source: Graph, control| {
        let function = source.model_functions.values().next().unwrap();
        let source_nodes =
            source.num_nodes() + function.declaration.node.len() + function.body.num_nodes();
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(host.clone()).then(device.clone()),
            )
            .load_limits(OnnxLoadLimits {
                expanded_nodes: std::num::NonZeroUsize::new(source_nodes).unwrap(),
                ..OnnxLoadLimits::default()
            })
            .placement_control(control)
            .build()
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let mut session = build(source.clone(), pin(EpId(1)))
        .expect("pinned native function needs only the original source budget");
    let plan = session.heterogeneous_plan().unwrap();
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected a fixed Device call and an unpinned Native CPU tail");
    };
    assert_eq!((device.ep, device.nodes.as_slice()), (EpId(1), &[call][..]));
    assert!(device.is_compiled_device());
    assert_eq!(
        (host.ep, host.nodes.as_slice()),
        (EpId(0), &[nonzero, shape][..])
    );
    let [transfer] = plan.transfers.as_slice() else {
        panic!("only the fixed projection can cross the cut");
    };
    assert_eq!(
        (transfer.from_ep, transfer.to_ep, transfer.value),
        (EpId(1), EpId(0), projection)
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    for (input, count) in [(0., 0), (3., 1)] {
        let x = Tensor::from_f32(&[1, 32], &[input; 32]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(),
            [2, count]
        );
    }
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    assert_eq!(stats()[3], 1);
    for (source, control) in [
        (source.clone(), PlacementControl::new()),
        (source.clone(), pin(EpId(0))),
        (source_with_tail(true).0, pin(EpId(1))),
    ] {
        let Err(error) = build(source, control) else {
            panic!("a live call without verified Device ownership cannot bypass compatibility");
        };
        assert!(
            matches!(
                error,
                SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                    limit: "expanded_nodes",
                    ..
                })
            ),
            "{error:?}"
        );
    }
    let full_after_propagation =
        pin(EpId(1)).pin_region(crate::RegionSelector::Nodes([shape].into()), EpId(0));
    let mut conflicting = source.clone();
    let extent = conflicting.intern_symbol("projection_extent");
    conflicting.value_mut(projection).set_shape(vec![
        nxrt_ir::Dim::Static(1),
        nxrt_ir::Dim::Symbolic(extent),
    ]);
    assert!(matches!(
        build(conflicting, full_after_propagation.clone()),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("pins would split non-fixed source value")
    ));

    // SAFETY: this test owns the matching fixture image and the hook has no arguments.
    unsafe {
        let image = libloading::Library::new(&path).unwrap();
        let decline_projection = image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_neg_pair\0")
            .unwrap();
        decline_projection();
    }
    let Err(error) = build(source, full_after_propagation) else {
        panic!("a clean Device decline must leave the compatibility diagnostic");
    };
    assert!(
        matches!(
            error,
            SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                ..
            })
        ),
        "{error:?}"
    );
    assert_eq!(stats()[3], 1);
}

#[test]
fn mixed_pins_charge_portable_host_calls_but_not_retained_device_calls() {
    if !crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "mixed-device-native-host-portable-functions",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path.clone(), "ordered");
    let (mut source, projection) = retained_device_projection_source(false);
    let projected = source.outputs()[0];
    let negated = source.create_named_value("negated", DataType::Float32, static_shape([1, 1]));
    let restored = source.create_named_value("restored", DataType::Float32, static_shape([1, 1]));
    let y = source.create_named_value("y_abs", DataType::Float32, static_shape([1, 1]));
    let declaration = onnx::FunctionProto {
        name: "LocalNeg".into(),
        domain: "test.local".into(),
        input: vec!["x".into()],
        output: vec!["y".into()],
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 29,
        }],
        node: vec![onnx::NodeProto {
            op_type: "Neg".into(),
            input: vec!["x".into()],
            output: vec!["y".into()],
            ..Default::default()
        }],
        ..Default::default()
    };
    let function =
        nxrt_loader::build_model_function(&declaration, Some(12), Arc::from([])).unwrap();
    source.set_opset_import("test.local", 1);
    source.model_functions.insert(function.key(), function);
    let mut local = Node::new(NodeId(0), "LocalNeg", vec![Some(projected)], vec![negated]);
    local.set_domain("test.local");
    let local = source.insert_node(local);
    let mut second = Node::new(NodeId(0), "LocalNeg", vec![Some(negated)], vec![restored]);
    second.set_domain("test.local");
    let second = source.insert_node(second);
    let abs = source.insert_node(Node::new(NodeId(0), "Abs", vec![Some(restored)], vec![y]));
    source.set_outputs(vec![negated, y]);

    // Each one-node expansion adds five nodes: the call snapshot,
    // declaration and body snapshot, isolated body, and inlined node.
    let max_nodes = source.num_nodes()
        + source
            .model_functions
            .values()
            .map(|f| f.declaration.node.len() + f.body.num_nodes())
            .sum::<usize>()
        + 2 * 5;
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let pinned_device = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([projection].into()), EpId(1));
    let pinned_both = pinned_device.clone().pin_region(
        crate::RegionSelector::Nodes([local, second].into()),
        EpId(0),
    );
    let pinned_all = pinned_both
        .clone()
        .pin_region(crate::RegionSelector::Nodes([abs].into()), EpId(0));
    let build = |graph, control, max_nodes, extra_peer| {
        let order = crate::ExecutionProviderOrder::new(host.clone()).then(device.clone());
        let order = if extra_peer {
            order.then(accel_slot(2, vec!["Abs"]).provider)
        } else {
            order
        };
        crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(order)
            .load_limits(OnnxLoadLimits {
                expanded_nodes: std::num::NonZeroUsize::new(max_nodes).unwrap(),
                ..OnnxLoadLimits::default()
            })
            .placement_control(control)
            .build()
    };
    for (control, limit, extra_peer) in [
        (pinned_device, max_nodes, false),
        (pinned_both.clone(), max_nodes - 1, false),
        (pinned_all.clone(), max_nodes - 1, false),
        (pinned_all.clone(), max_nodes - 1, true),
    ] {
        let Err(error) = build(source.clone(), control, limit, extra_peer) else {
            panic!(
                "the portable Host calls must be pinned and their expansions funded (extra peer={extra_peer})"
            );
        };
        assert!(
            matches!(
                error,
                SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                    limit: "expanded_nodes",
                    maximum,
                    ..
                }) if maximum == limit
            ),
            "{error:?}"
        );
    }
    let mut conflict = source.clone();
    let extent = conflict.intern_symbol("projection_extent");
    conflict.value_mut(projected).set_shape(vec![
        nxrt_ir::Dim::Static(1),
        nxrt_ir::Dim::Symbolic(extent),
    ]);
    let Err(error) = build(conflict, pinned_both.clone(), max_nodes, false) else {
        panic!("opposite pins cannot split a non-fixed projection");
    };
    assert!(
        matches!(
            error,
            SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                maximum,
                ..
            }) if maximum == max_nodes
        ),
        "{error:?}"
    );
    assert_eq!(stats()[3], 0);

    for (run, (pins, extra_peer)) in [
        (pinned_both, false),
        (pinned_all.clone(), false),
        (pinned_all, true),
    ]
    .into_iter()
    .enumerate()
    {
        let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut session = build(source.clone(), pins, max_nodes, extra_peer).unwrap_or_else(|error| {
        panic!("only the pinned portable Host calls need expansion funding (extra peer={extra_peer}): {error}")
    });
        let plan = session.heterogeneous_plan().unwrap();
        let [device, host] = plan.partitions.as_slice() else {
            panic!("expected the retained Device call and privately expanded Host tail");
        };
        assert_eq!(
            (device.ep, device.nodes.as_slice()),
            (EpId(1), &[projection][..])
        );
        assert!(device.is_compiled_device());
        assert_eq!(
            (host.ep, host.nodes.as_slice()),
            (EpId(0), &[local, second, abs][..])
        );
        let [transfer] = plan.transfers.as_slice() else {
            panic!("only the fixed projection can cross the cut");
        };
        assert_eq!(transfer.value, projected);
        assert_eq!(session.graph().node(local).op_type, "LocalNeg");
        assert_eq!(session.graph().node(second).op_type, "LocalNeg");
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
        let x = Tensor::from_f32(&[1, 32], &[1.; 32]).unwrap();
        let output = session.run(&[("x", &x)]).unwrap();
        assert_eq!(output[0].to_vec_f32(), [-64.]);
        assert_eq!(output[1].to_vec_f32(), [64.]);
        drop(session);
        assert_eq!(stats()[3], run + 1);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }

    // SAFETY: the exact test image owns these hooks for its future offers.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let (mut portable, first) = deferred_device_graph();
    let intermediate = portable.outputs()[0];
    let boundary = portable.create_named_value("boundary", DataType::Float32, static_shape([1]));
    let mut next = Node::new(
        NodeId(0),
        "Deferred",
        vec![Some(intermediate)],
        vec![boundary],
    );
    next.set_domain("fixture");
    let next = portable.insert_node(next);
    let output = portable.create_named_value("result", DataType::Float32, static_shape([1]));
    let mut tail = Node::new(NodeId(0), "LocalNeg", vec![Some(boundary)], vec![output]);
    tail.set_domain("test.local");
    let tail = portable.insert_node(tail);
    portable.set_opset_import("test.local", 1);
    portable.set_outputs(vec![output]);
    let key = ModelFunctionKey::new("test.local", "LocalNeg", "");
    let function = source.model_functions[&key].clone();
    let max_nodes =
        portable.num_nodes() + function.declaration.node.len() + function.body.num_nodes() + 5;
    portable.model_functions.insert(key, function);
    let pins = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([first, next].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([tail].into()), EpId(0));
    let before = stats()[3];
    let error = build(portable.clone(), pins.clone(), max_nodes - 1, true)
        .err()
        .expect("even with no retained calls, portable expansion must be funded");
    assert!(
        matches!(error, SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
        limit: "expanded_nodes", maximum, ..
    }) if maximum == max_nodes - 1)
    );
    assert_eq!(stats()[3], before);
    let mut session = build(portable, pins, max_nodes, true)
        .expect("two adjacent Device cuts may refine around a portable Host call");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| (part.ep, part.nodes.as_slice()))
            .collect::<Vec<_>>(),
        [
            (EpId(1), &[first][..]),
            (EpId(1), &[next][..]),
            (EpId(0), &[tail][..])
        ]
    );
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, boundary);
    assert_eq!(stats()[3] - before, 2);
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-5.]);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn unpinned_live_function_cover_keeps_whole_host_and_device_recovery_priority() {
    if !crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "unpinned-live-function-cover",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (mut graph, call) = retained_device_projection_source(false);
    let projection = graph.outputs()[0];
    let y = graph.create_named_value("negative", DataType::Float32, static_shape([1, 1]));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(projection)], vec![y]));
    graph.set_outputs(vec![y]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for requires_retained in [Some(true), Some(false), None] {
        let host = if let Some(requires_retained) = requires_retained {
            Arc::new(
                CpuExecutionProvider::initialized_with_resources(Default::default())
                    .unwrap()
                    .with_host_region_compiler(Arc::new(SubsetCompiler {
                        native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                        op: "Neg",
                        requires_retained,
                        compiled: Arc::new(Default::default()),
                        fail_compile: Arc::new(Default::default()),
                        work_requests: None,
                    })),
            )
        } else {
            linked_compile_only_cpu(&weights, limits)
        };
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        let before_probe = OPTIONAL_DEVICE_FIRST_PROBES.get();
        let before_compile = stats()[3];
        let before_leaf = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut control = PlacementControl::new();
        if requires_retained == Some(false) {
            control = control.pin_region(crate::RegionSelector::Nodes(Default::default()), EpId(1));
        }
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(host).then(device))
            .placement_control(control)
            .build()
            .expect("an audited unpinned live source should use closed region placement");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&neg], EpId(0));
        if requires_retained.is_some() {
            let [device, host] = plan.partitions.as_slice() else {
                panic!("expected the original Device call and closed Host tail");
            };
            assert_eq!((device.ep, device.nodes.as_slice()), (EpId(1), &[call][..]));
            assert!(device.is_compiled_device());
            assert_eq!(host.nodes.as_slice(), &[neg]);
            let [transfer] = plan.transfers.as_slice() else {
                panic!("expected exactly one fixed transfer");
            };
            assert_eq!(transfer.value, projection);
        } else {
            assert!(plan.is_compiled_host_cover());
            assert_eq!(plan.partitions.len(), 1);
            assert_eq!(plan.node_placement[&call], EpId(0));
            assert!(plan.transfers.is_empty());
        }
        assert_eq!(
            crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
            before_leaf
        );
        assert_eq!(
            OPTIONAL_DEVICE_FIRST_PROBES.get() - before_probe,
            usize::from(requires_retained == Some(true))
        );
        let input = Tensor::from_f32(&[1, 32], &[-2.; 32]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [128.]
        );
        drop(session);
        assert_eq!(
            stats()[3] - before_compile,
            usize::from(requires_retained.is_some())
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[test]
fn ordered_closed_device_cover_keeps_native_and_portable_live_calls() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-live-function-cover",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let source = |tamper| {
        let (mut graph, projection) = retained_device_projection_source(tamper);
        let projected = graph.outputs()[0];
        let y = graph.create_named_value("negative", DataType::Float32, static_shape([1, 1]));
        let function = nxrt_loader::build_model_function(
            &onnx::FunctionProto {
                domain: "test.local".into(),
                name: "LocalNeg".into(),
                input: vec!["x".into()],
                output: vec!["y".into()],
                opset_import: vec![onnx::OperatorSetIdProto {
                    domain: String::new(),
                    version: 29,
                }],
                node: vec![onnx::NodeProto {
                    op_type: "Neg".into(),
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
        graph.set_opset_import("test.local", 1);
        graph.model_functions.insert(function.key(), function);
        let mut neg = Node::new(NodeId(0), "LocalNeg", vec![Some(projected)], vec![y]);
        neg.set_domain("test.local");
        let neg = graph.insert_node(neg);
        graph.set_outputs(vec![y]);
        (graph, projection, projected, neg)
    };
    let (graph, projection, projected, neg) = source(false);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiles = Arc::new(AtomicUsize::new(0));
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "LocalNeg",
                requires_retained: true,
                compiled: compiles.clone(),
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
    let order = crate::ExecutionProviderOrder::new(host).then(device);
    let build = |graph, limits| {
        crate::session_build::build_ordered_with_mode(
            graph,
            weights.clone(),
            order.clone(),
            false,
            true,
            None,
            None,
            limits,
        )
    };
    let before = ORDERED_REGION_DISCOVERY_CALLS.get();
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    let mut session = build(graph.clone(), &limits)
        .expect("ordered recovery should keep the portable call on Host, not decline the Device");
    let plan = &session.routing().unwrap().program.plan;
    let [device, host] = plan.partitions.as_slice() else {
        panic!("the Device call must feed one closed Host region");
    };
    assert!(device.is_compiled_device());
    assert_eq!(
        (device.ep, device.nodes.as_slice()),
        (EpId(1), &[projection][..])
    );
    assert_eq!((host.ep, host.nodes.as_slice()), (EpId(0), &[neg][..]));
    let [edge] = plan.transfers.as_slice() else {
        panic!("only the projection should cross to Host");
    };
    assert_eq!(
        (edge.value, edge.from_ep, edge.to_ep),
        (projected, device.ep, host.ep)
    );
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 1);
    assert_eq!(stats()[3], 1);
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    let x = Tensor::from_f32(&[1, 32], &[-2.; 32]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [128.]);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let error = build(source(true).0, &limits).err().unwrap();
    assert!(
        matches!(&error, SessionError::OrderedProviderDeclined { reason }
        if reason.contains("cpu_ep") && reason.contains("MulMat") && reason.contains("not covered")),
        "{error}"
    );
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    let source_nodes = graph.num_nodes()
        + graph
            .model_functions
            .values()
            .map(|function| function.declaration.node.len() + function.body.num_nodes())
            .sum::<usize>();
    let tight = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(source_nodes).unwrap(),
        ..limits
    };
    let Err(error) = build(graph, &tight) else {
        panic!("an unaudited live function cannot enter ordered Device recovery");
    };
    assert!(
        matches!(
            &error,
            SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                requested, maximum
            }) if *maximum == source_nodes && *requested == source_nodes + 1
        ),
        "{error:?}"
    );
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    assert_eq!(stats()[3], 1);
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
}

#[test]
fn ordinary_symbolic_device_binds_current_rows_before_upload() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-symbolic",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "symbolic");
    let (mut graph, writer) = deferred_device_graph();
    let rows = nxrt_ir::Dim::Symbolic(graph.intern_symbol("rows"));
    for id in [graph.inputs()[0], graph.outputs()[0]] {
        graph.value_mut(id).set_shape(vec![rows]);
    }
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(provider)
        .build()
        .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].nodes, [writer]);
    assert!(plan.transfers.is_empty());
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    let before = stats();
    let mut previous = None;
    for (i, n) in [2, 2, 1, 1, 3].into_iter().enumerate() {
        let mut data = vec![i as f32 + 2.; n];
        let x = Tensor::from_f32(&[n], &data).unwrap();
        let y = if i % 2 == 1 {
            lane.run_scoped_host_inputs(&[("x", x.borrow_host().unwrap())])
                .unwrap()
        } else {
            lane.run(&[("x", &x)]).unwrap()
        };
        data[0] += 1.;
        assert_eq!(&y[0].shape[..], &[n]);
        assert_eq!(y[0].to_vec_f32(), data);
        assert_eq!(lane.captured_device_sequence_count(), 0);
        let allocations = stats()[0];
        if let Some((last, count)) = previous
            && last == n
        {
            assert_eq!(allocations, count);
        }
        previous = Some((n, allocations));
    }
    let after = stats();
    assert_eq!((after[1] - before[1], after[2] - before[2]), (36, 36));
    assert_eq!(after[3], 1);
    // A zero-size output cannot be published. Resolve it before uploading.
    let x = Tensor::from_f32(&[0], &[]).unwrap();
    assert!(lane.run(&[("x", &x)]).is_err());
    assert_eq!(stats(), after);
    let retry = Tensor::from_f32(&[2], &[5., 7.]).unwrap();
    let y = lane.run(&[("x", &retry)]).unwrap();
    assert_eq!(y[0].shape, [2]);
    assert_eq!(y[0].to_vec_f32(), [6., 7.]);
    let retried = stats();
    assert_eq!((retried[1] - after[1], retried[2] - after[2]), (8, 8));
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}
