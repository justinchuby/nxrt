use super::*;

#[test]
fn resident_ports_reuse_the_whole_device_region_after_session_drop() {
    use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "resident-ports",
        "plugin_device_profile.c",
    );
    let (graph, _) = deferred_device_graph();
    let (provider, ledger, stats) = deferred_region_provider(path.clone(), "ordered");
    // SAFETY: this test owns the fixture and the synchronous counter writes three values.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let probe_counts = || {
        let mut counts = [0; 3];
        unsafe {
            image
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                .unwrap()(counts.as_mut_ptr());
        }
        counts
    };
    let before = probe_counts();
    let host = provider.host_context().clone();
    let foreign =
        crate::PluginExecutionProvider::new(provider.spec().clone(), host.clone()).unwrap();
    // SAFETY: the fixture preserves every returned ComputeInfo and fences on Flush.
    let session = unsafe {
        crate::InferenceSession::try_from_device_regions(
            &graph,
            &weights(),
            host,
            provider.clone(),
            0,
            &OnnxLoadLimits::default(),
        )
    }
    .unwrap()
    .unwrap();
    let after = probe_counts();
    assert_eq!(
        after[1] - before[1],
        1,
        "the accepted whole Device graph needs only one capability callback"
    );
    assert_eq!(after[2] - before[2], 1);
    let before = stats();
    let policy = [PluginOutputDisposition::Resident];
    assert!(
        session
            .resident_program()
            .unwrap()
            .require_owner(&foreign)
            .is_err()
    );
    let program = session
        .resident_program()
        .unwrap()
        .require_owner(&provider)
        .unwrap();
    assert!(program.prepare_external("missing").is_err());
    assert!(program.prepare(&[]).is_err());
    let resident = program.prepare(&policy).unwrap();
    let external = program.prepare_external("x").unwrap();
    assert_eq!(
        probe_counts(),
        after,
        "reusing a program must not reprobe the source"
    );
    assert_eq!(before, stats());
    drop(session);
    drop(provider);

    let payload = Box::new([5.0_f32]);
    // SAFETY: the fixture reads one aligned float synchronously. The producer
    // owns that range until retirement and never aliases an output.
    let first = unsafe {
        external.run(move |stream| {
            assert_ne!(stream, 0);
            Ok(payload.as_ptr() as usize)
        })
    }
    .unwrap();
    let results = resident
        .run(vec![PluginDeviceInput::Resident(&first)], None)
        .unwrap();
    let [PluginDeviceOutput::Resident(second)] = results.as_slice() else {
        panic!("expected a resident output");
    };
    let after = stats();
    assert_eq!(&after[1..3], &before[1..3]);
    let stream = resident.open_device_stream().unwrap();
    assert_eq!(stream.readback(second).unwrap(), 7.0_f32.to_ne_bytes());
    drop((stream, results, first, resident, external));
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn resident_ports_reject_a_forwarded_output_outside_the_only_device_region() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "resident-forwarded",
        "plugin_device_profile.c",
    );
    let (mut graph, writer) = deferred_device_graph();
    graph.set_outputs(vec![graph.outputs()[0], graph.inputs()[0]]);
    let (provider, _, _) = deferred_region_provider(path, "ordered");
    // SAFETY: the single Deferred region has one input and one output.
    // The session forwards the second output outside that region.
    let mut session = unsafe {
        crate::InferenceSession::from_selected_device_regions(
            &graph,
            &weights(),
            provider.host_context().clone(),
            vec![],
            provider.clone(),
            Some(&[&[writer]]),
            0,
            &OnnxLoadLimits::default(),
        )
    }
    .unwrap();
    let error = session
        .resident_program()
        .err()
        .expect("incomplete Device boundary");
    assert!(
        error.to_string().contains("one complete Device region"),
        "{error}"
    );
    let x = Tensor::from_f32(&[1], &[4.]).unwrap();
    let outputs = session.execution_lane().run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [5.]);
    assert_eq!(outputs[1].to_vec_f32(), [4.]);
}

#[test]
fn whole_device_cover_uses_the_same_fenced_lane_without_a_host_compiler() {
    use crate::InferenceSession;
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "whole-regions",
        "plugin_ordered_regions.c",
    );
    let address = crate::plugin_provider::domain_tests::readback_address(&path);
    let (graph, writer) = deferred_device_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for automatic in [true, false] {
        let (provider, ledger, stats) = deferred_region_provider(path.clone(), "record");
        let host = provider.host_context().clone();
        assert!(host.host_region_compiler().is_none());
        // SAFETY: this image retains one immutable ComputeInfo throughout.
        let mut session = unsafe {
            if automatic {
                InferenceSession::try_from_device_regions(
                    &graph,
                    &weights,
                    host,
                    provider.clone(),
                    0,
                    &limits,
                )
                .unwrap()
                .expect("complete Device offer")
            } else {
                InferenceSession::from_selected_device_regions(
                    &graph,
                    &weights,
                    host,
                    vec![],
                    provider.clone(),
                    Some(&[&[writer]]),
                    0,
                    &limits,
                )
                .unwrap()
            }
        };
        // The versioned table deliberately omits external validation. The
        // legacy symbol in the same image must not override that table.
        let error = session
            .resident_program()
            .unwrap()
            .require_owner(&provider)
            .unwrap()
            .prepare_external("x")
            .err()
            .expect("missing range validator");
        assert!(
            error
                .to_string()
                .contains("external device range validation"),
            "{error}"
        );
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.partitions.len(), 1);
        assert!(plan.partitions[0].is_compiled_device());
        assert_eq!(
            plan.partitions[0].device,
            DeviceId::new(DeviceType::Custom(42), 7)
        );
        assert_eq!(plan.partitions[0].nodes, [writer]);
        assert!(plan.transfers.is_empty());
        assert_eq!(session.exec.native_regions().count(), 0);
        // A plan is not an executable. Bind exactly one result per slot,
        // with the same checks on automatic and explicit covers.
        let (_, kernel) = session
            .exec
            .routing()
            .unwrap()
            .whole_device_kernel()
            .unwrap();
        let slots = [ProviderPlacement {
            ep: plan.partitions[0].ep,
            provider: provider.clone(),
        }];
        let before = stats();
        for (batch, expected) in [
            (Vec::new(), "no unique compiled kernel at slot 0"),
            (
                vec![kernel.clone(), kernel.clone()],
                "unclaimed kernel at slot 1",
            ),
        ] {
            let error = RegionPlanBuilder {
                weights: &weights,
                providers: &slots,
                memory_owner: provider.host_context(),
                execution_resources: None,
                log_growing_symbols: false,
                preparation: crate::PreparationOptions::Fixed,
                limits: &limits,
                shared_weights: None,
            }
            .assemble(
                plan.clone(),
                plan.legalized_graph.clone().unwrap(),
                RegionBindings::CompiledDevice {
                    kernels: batch,
                    scratch_bytes: 0,
                },
            )
            .err()
            .expect("a mismatched compilation batch must fail before dispatch");
            assert!(error.to_string().contains(expected), "{error}");
        }
        assert_eq!(stats(), before);
        let first = Tensor::from_f32(&[1], &[3.]).unwrap();
        let second = Tensor::from_f32(&[1], &[8.]).unwrap();
        let reference = session.run(&[("x", &first)]).unwrap();
        assert_eq!(reference[0].device_ptr().addr(), address(0));
        assert_eq!(reference[0].to_vec_f32(), [4.]);
        assert_eq!(ledger.used(Tier::Device), 0);

        {
            let mut lane = session.execution_lane();
            assert_byte_identical(&lane.run(&[("x", &first)]).unwrap(), &reference);
            assert!(matches!(
                lane.device.fixed_sequences.as_ref().unwrap().starts.get(&0),
                Some(FixedSequence::Prepared {
                    plan: FixedSequencePlan { calls: 1, .. },
                    ..
                })
            ));
            assert_eq!(
                lane.captured_device_sequence_count(),
                0,
                "the first run warms"
            );
            assert!(!lane.request_fixed_sequence_recapture(0).unwrap());
            if !automatic {
                lane.enable_fixed_sequence_reuse().unwrap();
            }
            assert!(!lane.request_fixed_sequence_recapture(0).unwrap());
            assert_eq!(lane.run(&[("x", &second)]).unwrap()[0].to_vec_f32(), [9.]);
            assert_eq!(
                lane.captured_device_sequence_count(),
                usize::from(automatic)
            );
            if automatic {
                assert!(lane.retire_fixed_sequence_capture(0).unwrap());
                assert_byte_identical(&lane.run(&[("x", &first)]).unwrap(), &reference);
                assert_eq!(
                    lane.captured_device_sequence_count(),
                    0,
                    "retirement stays in effect"
                );
            }
            // Upgrading reuse preserves the bindings. Only a lane without
            // an earlier recording attempt can initiate its first capture.
            let allocations = stats()[0];
            lane.enable_fixed_sequence_capture().unwrap();
            lane.enable_fixed_sequence_reuse().unwrap();
            if !automatic {
                assert!(!lane.request_fixed_sequence_recapture(0).unwrap());
            }
            assert_byte_identical(&lane.run(&[("x", &first)]).unwrap(), &reference);
            assert_eq!(
                lane.captured_device_sequence_count(),
                usize::from(!automatic)
            );
            assert_eq!(stats()[0], allocations);
            assert!(ledger.used(Tier::Device) > 0);
        }
        assert_eq!(ledger.used(Tier::Device), 0);

        let mut lane = session.execution_lane();
        lane.enable_fixed_sequence_capture().unwrap();
        let before = stats();
        let snapshot = lane.run(&[("x", &first)]).unwrap();
        assert_eq!(snapshot[0].device_ptr().addr(), address(0));
        assert!(matches!(
            lane.device.fixed_sequences.as_ref().unwrap().starts.get(&0),
            Some(FixedSequence::Prepared {
                plan: FixedSequencePlan { calls: 1, .. },
                ..
            })
        ));
        assert_eq!(lane.captured_device_sequence_count(), 1);
        let outputs = lane
            .run_host_inputs(&[("x", second.borrow_host().unwrap())])
            .unwrap();
        assert_eq!(outputs[0].device_ptr().addr(), address(0));
        assert_ne!(outputs[0].device_ptr(), snapshot[0].device_ptr());
        assert_eq!(outputs[0].to_vec_f32(), [9.]);
        assert_byte_identical(&snapshot, &reference);
        let after = stats();
        assert_eq!(after[0] - before[0], 2);
        assert_eq!((after[1] - before[1], after[2] - before[2]), (8, 8));
        assert!(lane.retire_fixed_sequence_capture(0).unwrap());
        assert_eq!(lane.captured_device_sequence_count(), 0);
        assert!(lane.request_fixed_sequence_recapture(0).unwrap());
        assert_byte_identical(&lane.run(&[("x", &first)]).unwrap(), &reference);
        assert_eq!(lane.captured_device_sequence_count(), 1);
        assert_eq!(stats()[0], after[0]);
        drop(lane);
        assert_eq!(ledger.used(Tier::Device), 0);
    }
}

#[test]
fn failed_recording_fence_pins_bindings_without_installing_or_replaying() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "failed-recording-fence",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture and keeps the image through all queries.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let (mut session, ledger, stats) = deferred_region_session(path, "fail-record-fence", true);
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    let x = Tensor::from_f32(&[1], &[2.]).unwrap();
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let feeds = [("x", &x), ("a", &a), ("idx", &idx)];
    let error = lane.run(&feeds).unwrap_err().to_string();
    assert!(
        error.contains("fixture replay fence failed") && error.contains("quarantined"),
        "{error}"
    );
    assert_eq!(lane.captured_device_sequence_count(), 0);
    assert_eq!(fixture_recording_stats(&image), [0, 0]);
    let stopped = stats();
    let pinned = ledger.used(Tier::Device);
    assert!(pinned > 0);
    assert!(
        lane.run(&feeds)
            .unwrap_err()
            .to_string()
            .to_lowercase()
            .contains("quarantin")
    );
    assert_eq!(stats(), stopped);
    assert_eq!(fixture_recording_stats(&image), [0, 0]);
    drop(lane);
    drop(session);
    assert_eq!(ledger.used(Tier::Device), pinned);
}

#[test]
fn first_replay_drains_on_independent_cpu_error_and_retries_with_current_inputs() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "first-replay-host-error",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "record", true);
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    let run = |lane: &mut SessionExecutionLane<'_>, value, index| {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let a = Tensor::from_f32(&[1], &[4.]).unwrap();
        let idx = Tensor::from_i64(&[1], &[index]).unwrap();
        lane.run(&[("x", &x), ("a", &a), ("idx", &idx)])
    };
    let error = run(&mut lane, 2., 1).unwrap_err().to_string();
    assert!(error.contains("out of"), "{error}");
    assert_eq!(lane.captured_device_sequence_count(), 1);
    let before = stats();
    let outputs = run(&mut lane, 9., 0).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [14.]);
    assert_eq!(outputs[1].to_vec_f32(), [10.]);
    assert_eq!(
        stats()[0],
        before[0],
        "retry must reuse the same Device ports"
    );
    assert_eq!(stats()[3], before[3], "retry must keep the compiled writer");
    assert_eq!(lane.captured_device_sequence_count(), 1);
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn retained_device_lane_does_not_repeat_a_default_capture_decline() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "default-capture-decline",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, _) = deferred_region_session(path, "ordered", false);
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let _span = trace.span("test.default_capture_decline", "test");
    let mut lane = session.execution_lane();
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let past = Tensor::from_f32(&[1], &[5.]).unwrap();
    let run = |lane: &mut SessionExecutionLane<'_>, value, index| {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let idx = Tensor::from_i64(&[1], &[index]).unwrap();
        lane.run(&[("x", &x), ("a", &a), ("idx", &idx), ("past", &past)])
    };
    for value in [3., 8.] {
        assert_eq!(
            run(&mut lane, value, 0).unwrap()[1].to_vec_f32(),
            [value + 1.]
        );
        assert_eq!(lane.captured_device_sequence_count(), 0);
    }
    assert!(ledger.used(Tier::Device) > 0);
    let error = run(&mut lane, 1., 1).unwrap_err().to_string();
    assert!(error.contains("out of"), "{error}");
    assert_eq!(ledger.used(Tier::Device), 0);
    let fixed_runs = || {
        events
            .events()
            .iter()
            .filter(|entry| entry.name == "session.fixed_device_sequence_run")
            .count()
    };
    let before_recovery = fixed_runs();
    for (step, value) in [5., 6., 7.].into_iter().enumerate() {
        if step == 2 {
            lane.enable_fixed_sequence_capture().unwrap();
        }
        assert_eq!(
            run(&mut lane, value, 0).unwrap()[1].to_vec_f32(),
            [value + 1.]
        );
        assert_eq!(lane.captured_device_sequence_count(), 0);
    }
    assert_eq!(fixed_runs() - before_recovery, 3);
    let events = events.events();
    assert_eq!(
        events
            .iter()
            .filter(|entry| entry.name == "session.fixed_device_sequence_prepare")
            .map(|entry| entry.args.as_ref().unwrap()["captured"].as_bool().unwrap())
            .collect::<Vec<_>>(),
        [false]
    );
}

#[test]
fn device_only_cuts_preserve_resident_edges_and_refuse_incomplete_placement() {
    use crate::InferenceSession;
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-only-cuts",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "dynamic");
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let [x, y, z] = ["x", "y", "z"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![z]);
    let [first, second] = [(x, y), (y, z)].map(|(input, output)| {
        let mut node = Node::new(NodeId(0), "Deferred", vec![Some(input)], vec![output]);
        node.set_domain("fixture");
        graph.insert_node(node)
    });
    let weights = weights();
    // A Host-only result cannot satisfy the second cut's resident port.
    let (_sync_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "synchronous-cuts",
        "plugin_ordered_regions.c",
    );
    let (sync, _, counters) = deferred_region_provider(path, "synchronous");
    let mut fanout = graph.clone();
    fanout.set_node_inputs(second, vec![Some(x)]);
    fanout.add_output(y);
    for rejected in [&graph, &fanout] {
        // SAFETY: the fixture synchronously completes all Host-only bindings.
        let error = unsafe {
            InferenceSession::from_selected_device_regions(
                rejected,
                &weights,
                sync.host_context().clone(),
                vec![],
                sync.clone(),
                Some(&[&[first], &[second]]),
                8,
                &OnnxLoadLimits::default(),
            )
        }
        .err()
        .expect("resident Device input requires a stream");
        assert!(
            matches!(
                error,
                SessionError::HeterogeneousExecutionUnsupported { ref placement_summary }
                    if placement_summary.contains("requires a resident Device value")
            ),
            "{error}"
        );
    }
    assert_eq!(counters(), [0; 4], "residency is checked before Compile");
    let (_changed_dir, changed_path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "changed-stream-capability",
        "plugin_ordered_regions.c",
    );
    let (changed, _, changed_stats) = deferred_region_provider(changed_path, "stream-change");
    // SAFETY: this fixture retains each ComputeInfo; the compilation factory
    // stops advertising streams after both cuts share one discovery factory.
    let error = unsafe {
        InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            changed.host_context().clone(),
            vec![],
            changed,
            Some(&[&[first], &[second]]),
            8,
            &OnnxLoadLimits::default(),
        )
    }
    .err()
    .expect("the batch factory must agree with the discovery factory");
    assert!(
        matches!(
            error,
            SessionError::Ep(EpError::EpLoadFailed { ref reason, .. })
                if reason.contains("changed stream capability")
        ),
        "{error}"
    );
    assert_eq!(changed_stats(), [0; 4]);
    // SAFETY: each Compile returns the same immutable callbacks, with
    // separate state and a fence before any subsequent submission.
    let build = |cuts: &[&[NodeId]]| unsafe {
        InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            provider.host_context().clone(),
            vec![],
            provider.clone(),
            Some(cuts),
            8,
            &OnnxLoadLimits::default(),
        )
    };
    let before = stats();
    let error = build(&[&[first]]).err().expect("missing region");
    assert!(
        error.to_string().contains("does not cover source node"),
        "{error}"
    );
    assert_eq!(stats(), before);

    let mut session = build(&[&[second], &[first]]).unwrap();
    let error = session
        .resident_program()
        .err()
        .expect("incomplete Device boundary");
    assert!(
        error.to_string().contains("one complete Device region"),
        "{error}"
    );
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].nodes, [first]);
    assert_eq!(plan.partitions[1].nodes, [second]);
    for (partition, slot) in plan.partitions.iter().zip([1, 0]) {
        let PartitionExecution::CompiledDevice(_, DeviceRegionInputs::Bound(kernel, inputs)) =
            &partition.execution
        else {
            panic!("each scheduled Device region must retain its compiled invocation");
        };
        assert_eq!(*kernel, DeviceKernelSlot(slot));
        assert_eq!(inputs.as_ref(), partition.inputs);
    }
    assert!(plan.transfers.is_empty());
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    for value in [2., 5.] {
        let before = stats();
        let input = Tensor::from_f32(&[1], &[value]).unwrap();
        let outputs = lane.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [value + 2.]);
        let after = stats();
        assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
        assert_eq!(after[0] - before[0], if value == 2. { 4 } else { 0 });
        assert_eq!(ledger.used(Tier::Device), 24);
        assert_eq!(lane.captured_device_sequence_count(), 0);
    }
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn governed_device_cuts_cover_a_graph_without_host_placement() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "governed-device-only-cuts",
        "plugin_ordered_regions.c",
    );
    let (provider, _, stats) = deferred_region_provider(path, "dynamic");
    let mut graph = build_chain(&["Deferred", "Deferred"]);
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let values: Vec<_> = graph.values().keys().collect();
    for value in values {
        graph.value_mut(value).set_shape(static_shape([1]));
    }
    let nodes = graph.topological_order().unwrap();
    for &id in &nodes {
        graph.node_mut(id).set_domain("fixture");
    }
    let build = |graph, order| {
        crate::session_build::build_ordered_with_mode(
            graph,
            weights(),
            order,
            false,
            false,
            None,
            None,
            &OnnxLoadLimits::default(),
        )
    };
    let compile_count = stats()[3];
    let decline = build(
        graph.clone(),
        crate::ExecutionProviderOrder::new(provider.clone()),
    )
    .err()
    .expect("without a scratch budget, Device cuts must not be compiled");
    assert!(matches!(
        decline,
        SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. })
    ));
    assert_eq!(stats()[3], compile_count);

    let provider = Arc::new(provider.with_mixed_device_placement(8).unwrap());
    let mut incomplete = graph.clone();
    incomplete.node_mut(nodes[1]).set_op_type("Relu");
    incomplete.node_mut(nodes[1]).set_domain("");
    let decline = build(
        incomplete,
        crate::ExecutionProviderOrder::new(provider.clone()),
    )
    .err()
    .expect("an incomplete Device-only cover must decline");
    assert!(matches!(
        decline,
        SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. })
    ));
    assert_eq!(stats()[3], compile_count);

    let (_sync_dir, sync_path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "non-streaming-device-only-cuts",
        "plugin_ordered_regions.c",
    );
    let (sync, _, sync_stats) = deferred_region_provider(sync_path, "synchronous");
    let sync = Arc::new(sync.with_mixed_device_placement(8).unwrap());
    for ordered in [false, true] {
        let order = if ordered {
            crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
                .then(sync.clone())
                .then(provider.clone())
        } else {
            crate::ExecutionProviderOrder::new(provider.clone())
        };
        let before = stats();
        let mut plan = build(graph.clone(), order).unwrap();
        let routes = plan.routing().expect("retain the declared Device cuts");
        assert!(routes.program.plan.transfers.is_empty());
        assert_eq!(routes.program.plan.partitions.len(), 2);
        for (region, node) in routes.program.plan.partitions.iter().zip(&nodes) {
            assert_eq!(region.ep, EpId(1 + u32::from(ordered)));
            assert_eq!(region.nodes, [*node]);
            assert!(region.is_compiled_device());
        }
        assert_eq!(stats()[3] - before[3], 2);
        let x = Tensor::from_f32(&[1], &[5.]).unwrap();
        assert_eq!(plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [7.]);
    }
    assert_eq!(
        sync_stats()[3],
        0,
        "an unusable resident edge must decline before Compile"
    );
    let mut fanout = graph.clone();
    fanout.set_node_inputs(nodes[1], vec![Some(graph.inputs()[0])]);
    fanout.add_output(graph.node(nodes[0]).output_values().next().unwrap());
    let order = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
        .then(sync)
        .then(provider);
    let mut plan = build(fanout, order).unwrap();
    assert!(
        plan.routing()
            .unwrap()
            .program
            .plan
            .partitions
            .iter()
            .all(|region| region.ep == EpId(2))
    );
    assert_eq!(
        sync_stats()[3],
        0,
        "a reused upload also requires residency"
    );
    let x = Tensor::from_f32(&[1], &[5.]).unwrap();
    let outputs = plan.run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [6.]);
    assert_eq!(outputs[1].to_vec_f32(), [6.]);
}

#[test]
fn synchronous_automatic_mixed_covers_require_host_boundaries_before_compile() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "synchronous-automatic-mixed",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "synchronous");
    let host =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    let provider = crate::PluginExecutionProvider::new(fixture.spec().clone(), host).unwrap();
    let provider = Arc::new(provider.with_mixed_device_placement(8).unwrap());
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let graph = |ops: &[&str]| {
        let mut graph = build_chain(ops);
        graph.set_opset_import("", 29);
        graph.set_opset_import("fixture", 1);
        for value in graph.values().keys().collect::<Vec<_>>() {
            graph.value_mut(value).set_shape(static_shape([1]));
        }
        for mut node in graph.nodes_mut().filter(|node| node.op_type == "Deferred") {
            node.set_domain("fixture");
        }
        graph
    };
    let build = |graph| {
        crate::session_build::build_ordered_with_mode(
            graph,
            weights.clone(),
            crate::ExecutionProviderOrder::new(provider.clone()),
            false,
            true,
            None,
            None,
            &limits,
        )
    };
    let resident_edge = graph(&["Deferred", "Deferred", "Relu"]);
    let mut shared_upload = graph(&["Relu", "Deferred", "Deferred"]);
    let nodes = shared_upload.topological_order().unwrap();
    let host_output = shared_upload.node(nodes[0]).output_values().next().unwrap();
    let first_output = shared_upload.node(nodes[1]).output_values().next().unwrap();
    shared_upload.set_node_inputs(nodes[2], vec![Some(host_output)]);
    shared_upload.add_output(first_output);
    let before = stats();
    for rejected in [resident_edge, shared_upload] {
        let error = build(rejected.clone())
            .err()
            .expect("requires Device residency");
        assert!(
            matches!(
                error,
                SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { ref reason, .. })
                    if reason.contains("requires a resident Device value")
            ),
            "{error}"
        );
        // SAFETY: this fixture returns immutable ComputeInfos for independent Compile.
        let candidate = unsafe {
            crate::InferenceSession::try_from_device_regions(
                &rejected,
                &weights,
                linked_compile_only_cpu(&weights, limits),
                provider.clone(),
                8,
                &limits,
            )
        };
        assert!(candidate.unwrap().is_none());
    }
    assert_eq!(
        stats(),
        before,
        "a rejected plan must not reach Device Compile"
    );

    let mut plan = build(graph(&["Deferred", "Relu", "Deferred"])).unwrap();
    let routes = plan.routing().unwrap();
    assert_eq!(routes.program.plan.transfers.len(), 2);
    assert_eq!(stats()[3] - before[3], 2);
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    assert_eq!(plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [1.]);
}

#[test]
fn pinned_synchronous_device_covers_report_required_resident_inputs() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-synchronous-resident-input",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "synchronous-relu");
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [input, a, b] = ["x", "a", "b"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![input]);
    graph.set_outputs(vec![a, b]);
    let first = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(input)], vec![a]));
    let second = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(input)], vec![b]));
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(host.clone()),
            )
            .placement_control(control)
            .build()
    };
    let one_pin =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([first].into()), EpId(0));
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(build(one_pin).is_err());
        assert_eq!(stats()[3], 0);
        return;
    }

    // Both Device offers would share the upload in the first trial. The
    // unpinned second region can instead run on Host.
    let mut session = build(one_pin).expect("a trial can decline in favor of a Host remainder");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(
        plan.node_placement,
        [(first, EpId(0)), (second, EpId(1))].into()
    );
    let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
    let outputs = session.run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [0.]);
    assert_eq!(outputs[1].to_vec_f32(), [0.]);
    drop(session);
    assert_eq!(stats()[3], 1);

    // Keep an actual Host assignment so the explicit Device/Host path,
    // not the whole-Device path, must reject the shared upload.
    let host_out = graph.create_named_value("host_out", DataType::Float32, static_shape([1]));
    let host_node = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(input)],
        vec![host_out],
    ));
    graph.add_output(host_out);
    let control = PlacementControl::new()
        .pin_region(
            crate::RegionSelector::Nodes([first, second].into()),
            EpId(0),
        )
        .pin_region(crate::RegionSelector::Nodes([host_node].into()), EpId(1));
    let error = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(crate::ExecutionProviderOrder::new(device).then(host))
        .placement_control(control)
        .build()
        .err()
        .expect("the fixed cover cannot share a Device upload without a stream");
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("'x'") && placement_summary.contains("requires a resident Device value")
                && placement_summary.contains("stream-aware registration")),
        "{error}"
    );
    assert_eq!(
        stats()[3],
        1,
        "reject the fixed cover before Device Compile"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}
