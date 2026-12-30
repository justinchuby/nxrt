use super::*;

#[test]
fn ordered_sequence_stages_ready_inputs_until_the_first_device_release() {
    use nxrt_memory_api::Tier;

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-ready-inputs",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture. It offers separate increments
    // and returns a synchronous count of stream Flush calls.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let flushes = || unsafe {
        image
            .get::<unsafe extern "C" fn() -> usize>(b"fixture_queue_flushes\0")
            .unwrap()()
    };
    for host_prefix in [false, true] {
        let weights = weights();
        let limits = OnnxLoadLimits::default();
        let (provider, ledger, stats) = deferred_region_provider(path.clone(), "queues");
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        graph.set_opset_import("fixture", 1);
        let [x, b, y, z, out] = ["x", "b", "y", "z", "out"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
        graph.set_inputs(vec![x, b]);
        graph.set_outputs(vec![y, z, out]);
        // Exercise both external feeds and two completed Host results.
        let mut offers = vec![];
        let (x, b) = if host_prefix {
            let [a, sum] = ["a", "sum"]
                .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
            let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![a]));
            let add = graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(a), Some(b)],
                vec![sum],
            ));
            offers.push(SourceRegionClaim {
                node_ids: vec![neg, add],
                input_values: vec![x, b],
                output_values: vec![a, sum],
                lowered_work: None,
            });
            (a, sum)
        } else {
            (x, b)
        };
        let mut append = |input, output| {
            let mut node = Node::new(NodeId(0), "Deferred", vec![Some(input)], vec![output]);
            node.set_domain("fixture");
            graph.insert_node(node)
        };
        let first = append(x, y);
        let second = append(b, z);
        let third = append(x, out);
        // SAFETY: the fixture certifies all three calls on the same stream.
        let mut session = unsafe {
            crate::InferenceSession::from_selected_device_regions(
                &graph,
                &weights,
                linked_compile_only_cpu(&weights, limits),
                offers,
                provider,
                Some(&[&[first], &[second], &[third]]),
                0,
                &limits,
            )
        }
        .unwrap();

        // The last reader of x keeps it live past the new upload of b.
        // Retire b at its scheduled last use before submitting call three.
        for (x, b) in [(4., 8.), (3., -1.), (7., 2.)] {
            let (a, late) = if host_prefix { (-x, b - x) } else { (x, b) };
            let a = Tensor::from_f32(&[1], &[a]).unwrap();
            let late = Tensor::from_f32(&[1], &[late]).unwrap();
            let before = stats();
            let fences = flushes();
            let result = session.run(&[("x", &a), ("b", &late)]);
            let after = stats();
            assert_eq!(after[1] - before[1], 8, "upload x and b once each");
            assert_eq!(ledger.used(Tier::Device), 0);
            if b == -1. {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("failed after enqueue"), "{error}");
                assert_eq!(flushes() - fences, 1);
                assert_eq!(after[2], before[2], "no partial publication");
            } else {
                let outputs = result.unwrap();
                assert_eq!(outputs[0].to_vec_f32(), [x + 1.]);
                assert_eq!(outputs[1].to_vec_f32(), [b + 1.]);
                assert_eq!(outputs[2].to_vec_f32(), [x + 1.]);
                assert_eq!(after[2] - before[2], 12);
                assert_eq!(flushes() - fences, 2);
            }
        }

        // An ordered pair followed by an inline singleton must keep
        // the drained batch storage available across lane invocations.
        let mut lane = session.execution_lane();
        lane.disable_fixed_sequences().unwrap();
        let mut table = None;
        for x in [3., 7.] {
            let a = Tensor::from_f32(&[1], &[x]).unwrap();
            let late = Tensor::from_f32(&[1], &[11.]).unwrap();
            let before = flushes();
            let result = lane.run(&[("x", &a), ("b", &late)]).unwrap();
            let expected = if host_prefix { -x } else { x };
            assert_eq!(result[2].to_vec_f32(), [expected + 1.]);
            assert_eq!(flushes() - before, 2);
            let calls = &lane.device.workspace.as_ref().unwrap().bindings.dispatches;
            assert!(calls.is_empty() && calls.capacity() >= 2);
            assert_eq!(*table.get_or_insert(calls.as_ptr()), calls.as_ptr());
        }
    }
}

#[test]
fn fixed_sequence_keeps_device_readers_across_a_host_cut_eager() {
    use nxrt_memory_api::Tier;

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "fixed-reader-cut",
        "plugin_ordered_regions.c",
    );
    // SAFETY: the fixture offers each scalar increment separately.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let (provider, ledger, stats) = deferred_region_provider(path, "record");
    for reuse_upload in [false, true] {
        let (mut graph, first) = deferred_device_graph();
        let x = graph.inputs()[0];
        let y = graph.outputs()[0];
        let [a, z, out] = ["a", "z", "out"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
        let host = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![a]));
        let mut append = |input, output| {
            let mut node = Node::new(NodeId(0), "Deferred", vec![Some(input)], vec![output]);
            node.set_domain("fixture");
            graph.insert_node(node)
        };
        let second = append(if reuse_upload { x } else { y }, z);
        let third = append(a, out);
        graph.set_outputs(vec![z, out]);
        let limits = OnnxLoadLimits::default();
        let weights = weights();
        let offer = SourceRegionClaim {
            node_ids: vec![host],
            input_values: vec![y],
            output_values: vec![a],
            lowered_work: None,
        };
        // SAFETY: each compiled increment owns immutable callbacks in this fixture.
        let mut session = unsafe {
            crate::InferenceSession::from_selected_device_regions(
                &graph,
                &weights,
                linked_compile_only_cpu(&weights, limits),
                vec![offer],
                provider.clone(),
                Some(&[&[first], &[second], &[third]]),
                0,
                &limits,
            )
        }
        .unwrap();
        let steps = &session.exec.routing().unwrap().program.steps;
        let spans: Vec<_> = steps
            .iter()
            .map(|step| match &step.runner {
                RegionTarget::Device(call) => call.ports.streamed().fixed,
                RegionTarget::Native(_) => None,
            })
            .collect();
        assert_eq!(
            spans,
            [
                Some(FixedSpan { first: 0, last: 2 }),
                None,
                Some(FixedSpan { first: 0, last: 2 }),
                Some(FixedSpan { first: 3, last: 3 }),
            ]
        );
        let mut lane = session.execution_lane();
        lane.enable_fixed_sequence_capture().unwrap();
        for value in [4., 9.] {
            let before = stats();
            let input = Tensor::from_f32(&[1], &[value]).unwrap();
            let result = lane.run(&[("x", &input)]).unwrap();
            assert_eq!(
                result[0].to_vec_f32(),
                [value + if reuse_upload { 1. } else { 2. }]
            );
            assert_eq!(result[1].to_vec_f32(), [-value]);
            assert_eq!(stats()[1] - before[1], 8);
            for index in [0, 2] {
                assert!(matches!(
                    lane.fixed_sequence_at(index).unwrap(),
                    Some(FixedSequence::Declined)
                ));
            }
            assert_eq!(lane.captured_device_sequence_count(), 1);
        }
        drop(lane);
        drop(session);
        assert_eq!(ledger.used(Tier::Device), 0);
    }
}

#[test]
fn fixed_sequence_refills_late_ingress_and_forwards_private_outputs() {
    use nxrt_memory_api::Tier;

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "fixed-late-ingress",
        "plugin_ordered_regions.c",
    );
    // SAFETY: the fixture owns this setting for its lifetime and offers
    // each scalar Deferred call independently.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
    }
    let (provider, ledger, stats) = deferred_region_provider(path, "record");
    let (mut graph, first) = deferred_device_graph();
    let y = graph.outputs()[0];
    let [b, z, out] = ["b", "z", "out"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.add_input(b);
    graph.set_outputs(vec![y, out]);
    let mut append = |input, output| {
        let mut node = Node::new(NodeId(0), "Deferred", vec![Some(input)], vec![output]);
        node.set_domain("fixture");
        graph.insert_node(node)
    };
    let second = append(b, z);
    let third = append(z, out);
    // SAFETY: each immutable fixture ComputeInfo runs one ordered increment.
    let mut session = unsafe {
        crate::InferenceSession::from_selected_device_regions(
            &graph,
            &weights(),
            provider.host_context().clone(),
            vec![],
            provider,
            Some(&[&[first], &[second], &[third]]),
            0,
            &OnnxLoadLimits::default(),
        )
    }
    .unwrap();
    let program = &session.exec.routing().unwrap().program;
    assert_eq!(program.device_runtimes.as_slice(), &[0]);
    let ports = &program.fixed_ports;
    assert_eq!(ports.refills, [(0, 0), (1, 0)]);
    assert_eq!(ports.readbacks, [(0, 0), (2, 0)]);
    // A shortened first sequence must not refill the second input or
    // publish the third output. A later start uses the same immutable table.
    assert_eq!(program.fixed_refills(0, 1), [(0, 0)]);
    assert_eq!(program.fixed_readbacks(0, 1), [(0, 0)]);
    assert_eq!(program.fixed_refills(1, 2), [(1, 0)]);
    assert_eq!(program.fixed_readbacks(1, 2), [(2, 0)]);
    assert!(program.fixed_refills(2, 1).is_empty());
    assert!(program.fixed_readbacks(1, 1).is_empty());
    assert_eq!(
        program.steps[2].input_feeds[0].source.forwarded(1),
        Some((0, 0))
    );
    assert_eq!(program.steps[2].input_feeds[0].source.forwarded(2), None);
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    let baseline = stats();
    let mut snapshot = None;
    for (round, (x, b)) in [(4., 8.), (11., 3.), (6., 13.)].into_iter().enumerate() {
        let a = Tensor::from_f32(&[1], &[x]).unwrap();
        let late = Tensor::from_f32(&[1], &[b]).unwrap();
        let outputs = lane.run(&[("x", &a), ("b", &late)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [x + 1.]);
        assert_eq!(outputs[1].to_vec_f32(), [b + 2.]);
        assert_eq!(lane.captured_device_sequence_count(), 1);
        assert!(matches!(
            lane.fixed_sequence_at(0).unwrap(),
            Some(FixedSequence::Prepared { calls: 3, .. })
        ));
        let bindings = &lane.device.workspace.as_ref().unwrap().bindings;
        assert!(bindings.output_slots.is_empty() && bindings.output_slots.capacity() > 0);
        assert_eq!(bindings.dispatches.capacity(), 0);
        let after = stats();
        assert_eq!(after[0] - baseline[0], 5);
        assert_eq!(after[1] - baseline[1], 8 * (round + 1));
        assert_eq!(after[2] - baseline[2], 8 * (round + 1));
        assert_eq!(ledger.used(Tier::Device), 20);
        assert_eq!(fixture_recording_stats(&image), [0, round + 1]);
        snapshot.get_or_insert(outputs);
    }
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
    assert_eq!(snapshot.unwrap()[1].to_vec_f32(), [10.]);

    // The larger live set is opt-in. Automatic reuse cannot lengthen an
    // eager submission or allocate an extra private set of ingress ports.
    let mut lane = session.execution_lane();
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let late = Tensor::from_f32(&[1], &[8.]).unwrap();
    let inputs = [("x", &a), ("b", &late)];
    for _ in 0..2 {
        assert_eq!(lane.run(&inputs).unwrap()[1].to_vec_f32(), [10.]);
        assert_eq!(lane.captured_device_sequence_count(), 0);
    }
    lane.enable_fixed_sequence_reuse().unwrap();
    let failure = Tensor::from_f32(&[1], &[-1.]).unwrap();
    let error = lane.run(&[("x", &a), ("b", &failure)]).unwrap_err();
    assert!(
        error.to_string().contains("failed after enqueue"),
        "{error}"
    );
    assert_eq!(ledger.used(Tier::Device), 0);
    assert!(matches!(
        lane.fixed_sequence_at(0).unwrap(),
        Some(FixedSequence::Failed)
    ));
    assert_eq!(lane.run(&inputs).unwrap()[1].to_vec_f32(), [10.]);
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn completed_readback_moves_only_to_the_last_matching_host_reader() {
    use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "readback-last-reader",
        "plugin_ordered_regions.c",
    );
    let address = crate::plugin_provider::domain_tests::readback_address(&path);
    let (provider, _ledger, stats) = deferred_region_provider(path, "synchronous");
    let (graph, _) = deferred_device_graph();
    let session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(provider)
        .build()
        .unwrap();
    let invocation = session
        .resident_program()
        .unwrap()
        .prepare(&[PluginOutputDisposition::Host])
        .unwrap();
    let host = || {
        let mut ep = AcceleratorEp::new(vec![]);
        ep.device = DeviceId::cpu();
        Arc::new(ep)
    };
    let a = host();
    let b = host();
    let owner: Arc<dyn ExecutionProvider> = a.clone();
    let other: Arc<dyn ExecutionProvider> = b.clone();
    let mut outputs = invocation
        .run_in(
            vec![PluginDeviceInput::Host(&3f32.to_ne_bytes())],
            None,
            &owner,
            &mut PluginDevicePorts::default(),
        )
        .unwrap();
    let PluginDeviceOutput::Host(download) = outputs.pop().unwrap() else {
        panic!("the synchronous invocation must return a Host download");
    };
    assert_eq!(download.as_ptr().addr(), address(0));
    assert!(Arc::ptr_eq(download.provider(), &owner));
    let mut source = RegionValue::Readback(Some(download));
    let mut lane = DeviceLane::default();
    let layout = BoundaryLayout::new(DataType::Float32, vec![1]).unwrap();
    for (target, last) in [(&owner, false), (&other, true), (&owner, true)] {
        let output = RegionRouting::device_readback(
            &mut source,
            &mut lane,
            target,
            &layout,
            ReadbackUse {
                private: false,
                last_reader: last,
            },
        )
        .unwrap();
        assert!(Arc::ptr_eq(&output.owner, target));
        // SAFETY: the single fixture download and any Host copies completed.
        let published = unsafe { output.publish(layout.clone()) }.unwrap();
        assert_eq!(published.to_vec_f32(), [4.]);
        assert_eq!(
            published.device_ptr().addr() == address(0),
            last && Arc::ptr_eq(target, &owner)
        );
    }
    assert!(matches!(source, RegionValue::Readback(None)));
    assert_eq!(stats()[2], 4);
    assert_eq!(a.allocations.load(Ordering::Relaxed), 2);
    assert_eq!(b.allocations.load(Ordering::Relaxed), 1);
    for ep in [a, b] {
        assert_eq!(
            ep.frees.load(Ordering::Relaxed),
            ep.allocations.load(Ordering::Relaxed)
        );
    }
}

#[test]
fn retained_lane_reuses_private_host_readback_after_the_last_consumer() {
    check_private_host_readback("record");
}

#[test]
fn synchronous_lane_reuses_private_host_readback_after_the_last_consumer() {
    check_private_host_readback("synchronous");
}

fn check_private_host_readback(profile: &str) {
    use nxrt_memory_api::Tier;
    let label = format!("lane-private-readback-{profile}");
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        &label,
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test exclusively controls the fixture image and calls the
    // no-argument failure hook only between completed runs.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    let (provider, ledger, stats) = deferred_region_provider(path, profile);
    let (graph, [writer, relu]) = deferred_device_host_relu_graph();
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let mut host = AcceleratorEp::new(vec!["Relu"]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(Default::default());
    host.return_host_artifact = true;
    let host = Arc::new(host);
    let offer = SourceRegionClaim {
        node_ids: vec![relu],
        input_values: vec![graph.node(writer).outputs()[0].unwrap()],
        output_values: graph.outputs().to_vec(),
        lowered_work: None,
    };
    // SAFETY: the fixture owns all private ports and fences the increment.
    let mut session = unsafe {
        crate::InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            host.clone(),
            vec![offer],
            provider,
            Some(&[&[writer]]),
            0,
            &limits,
        )
    }
    .unwrap();
    for capture in [false, true] {
        let mut lane = session.execution_lane();
        if !capture {
            lane.disable_fixed_sequences().unwrap();
        }
        let mut snapshots = Vec::new();
        for (i, value) in [3., -5., 7.].into_iter().enumerate() {
            let before = host.allocations.load(Ordering::Relaxed);
            let transfers = stats();
            let x = Tensor::from_f32(&[1], &[value]).unwrap();
            let result = lane.run(&[("x", &x)]).unwrap();
            assert_eq!(stats()[2] - transfers[2], 4);
            assert_eq!(result[0].to_vec_f32(), [(value + 1.).max(0.)]);
            snapshots.push(result);
            assert_eq!(
                host.allocations.load(Ordering::Relaxed) - before,
                1 + usize::from(i == 0),
                "only the published result needs new backing after warmup, run {i}, capture {capture}",
            );
        }
        assert_eq!(snapshots[0][0].to_vec_f32(), [4.]);
        assert_eq!(
            lane.captured_device_sequence_count(),
            usize::from(capture && profile == "record")
        );
        drop(lane);
        assert_eq!(ledger.used(Tier::Device), 0);
        drop(snapshots);
        assert_eq!(
            host.frees.load(Ordering::Relaxed),
            host.allocations.load(Ordering::Relaxed)
        );
    }

    let mut lane = session.execution_lane();
    let x = Tensor::from_f32(&[1], &[4.]).unwrap();
    let snapshot = lane.run(&[("x", &x)]).unwrap();
    // A failed Host consumer must quarantine the same port until its
    // completion is proved, even though the download itself succeeded.
    let frees = host.frees.load(Ordering::Relaxed);
    host.reject_completion.store(true, Ordering::Relaxed);
    let error = lane.run(&[("x", &x)]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected Host completion failure"),
        "{error}"
    );
    assert!(lane.device.workspace.is_none());
    assert_eq!(host.frees.load(Ordering::Relaxed), frees);
    let error = lane.run(&[("x", &x)]).unwrap_err();
    assert!(error.to_string().contains("quarantined"), "{error}");
    assert_eq!(host.frees.load(Ordering::Relaxed), frees);
    host.reject_completion.store(false, Ordering::Relaxed);
    let retry = lane.run(&[("x", &x)]).unwrap();
    assert_eq!(retry[0].to_vec_f32(), [5.]);
    drop(retry);
    assert_eq!(
        host.frees.load(Ordering::Relaxed) + 2,
        host.allocations.load(Ordering::Relaxed)
    );
    let before = host.allocations.load(Ordering::Relaxed);
    // SAFETY: the preceding readback completed on this same fixture.
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_fail_next_readback\0")
            .unwrap()();
    }
    let changed = Tensor::from_f32(&[1], &[8.]).unwrap();
    let error = lane.run(&[("x", &changed)]).unwrap_err();
    assert!(
        error.to_string().contains("fixture lost completion"),
        "{error}"
    );
    assert!(lane.device.workspace.is_none());
    assert!(lane.run(&[("x", &x)]).is_err());
    assert_eq!(host.allocations.load(Ordering::Relaxed), before);
    assert_eq!(host.frees.load(Ordering::Relaxed) + 2, before);
    assert_eq!(snapshot[0].to_vec_f32(), [5.]);
}

#[test]
fn fixed_sequence_refills_from_the_current_host_region_before_replay() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "host-fed-replay",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "record");
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let [x, a, b, y] = ["x", "a", "b", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.add_input(x);
    let head = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![a]));
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(a)], vec![b]);
    node.set_domain("fixture");
    let device = graph.insert_node(node);
    let tail = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(b)], vec![y]));
    graph.set_outputs(vec![y]);
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, limits);
    let offers = [(head, x, a), (tail, b, y)].map(|(node, input, output)| SourceRegionClaim {
        node_ids: vec![node],
        input_values: vec![input],
        output_values: vec![output],
        lowered_work: None,
    });
    // SAFETY: the local fixture certifies one Deferred compute info. The
    // recorder stores the private Device pointers until lane teardown.
    let mut session = unsafe {
        crate::InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            host,
            offers.into(),
            provider,
            Some(&[&[device]]),
            64 << 10,
            &limits,
        )
    }
    .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 3);
    assert_eq!(plan.transfers.len(), 2);
    let host = plan.partitions[0].ep;
    let device = plan.partitions[1].ep;
    let mut bound = [
        session
            .allocate_device_binding("x", None::<String>, DataType::Float32, vec![1], vec![1])
            .unwrap(),
        session
            .allocate_device_output_binding("y", DataType::Float32, vec![1], vec![1])
            .unwrap(),
    ];
    bound[0].write_bytes(0, &(-5f32).to_ne_bytes()).unwrap();
    let sentinel = 91f32.to_ne_bytes();
    bound[1].write_bytes(0, &sentinel).unwrap();
    let before = stats();
    let crate::DeviceGraphCaptureResult::NotCapturable(report) = session
        .try_capture_with_device_bindings(&[], &mut bound)
        .unwrap()
    else {
        panic!("session capture cannot own a thread-bound Device lane");
    };
    assert_eq!(report.entries.len(), 1);
    assert_eq!(report.entries[0].node_id, None);
    assert!(report.entries[0].reason.contains("execution_lane"));
    assert!(matches!(
        session.cpu_worker_plan(),
        Err(SessionError::UnsupportedCpuWorkerPlan { .. })
    ));
    let main = session.bound_program(crate::ProgramTarget::Main).unwrap();
    assert_eq!(main.captured_segment_count(), 0);
    assert!(main.capture_segmentation().is_empty());
    assert_eq!(session.captured_graph_segment_count(), 0);
    assert!(session.capture_segmentation().is_empty());
    assert!(session.replay_device_graph(&mut bound).is_err());
    assert!(!session.reset_device_graph().unwrap());
    assert_eq!(stats(), before);
    assert_eq!(bound[1].read_bytes().unwrap(), sentinel);
    let outputs = session.run_with_device_bindings(&[], &mut bound).unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(bound[1].read_bytes().unwrap(), (-6f32).to_ne_bytes());
    let after = stats();
    assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
    let mut lane = session.execution_lane();
    lane.prepare_with_device_bindings(&[], &mut bound)
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(ledger.used(Tier::Device), 0);
    for (round, value) in [-3., -7., -4., -9., -6., -8.].into_iter().enumerate() {
        let before = stats();
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        if round == 1 || round == 3 {
            // Change Host addresses during recording and again after replay.
            bound[0].write_bytes(0, x.as_bytes()).unwrap();
            let outputs = lane
                .run_with_device_bindings(RegionInputs::Tensors(&[]), &mut bound)
                .unwrap();
            assert!(outputs[0].is_none());
            assert_eq!(bound[1].read_bytes().unwrap(), (value - 1.).to_ne_bytes());
        } else {
            let out = if round == 2 {
                lane.run_scoped_host_inputs(&[("x", x.borrow_host().unwrap())])
                    .unwrap()
            } else if round % 2 == 0 {
                lane.run(&[("x", &x)]).unwrap()
            } else {
                lane.run_host_inputs(&[("x", x.borrow_host().unwrap())])
                    .unwrap()
            };
            assert_eq!(out[0].to_vec_f32(), [value - 1.]);
        }
        let after = stats();
        assert_eq!(after[0] - before[0], if round == 0 { 2 } else { 0 });
        assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
        assert_eq!(ledger.used(Tier::Device), 8);
        assert!(matches!(
            lane.fixed_sequence_at(1).unwrap(),
            Some(FixedSequence::Prepared { .. })
        ));
        assert_eq!(
            lane.captured_device_sequence_count(),
            usize::from(round > 0)
        );
        let routes = lane.plan.routing().unwrap();
        assert_eq!(routes.last_transfer_count(), 2);
        assert_eq!(routes.last_release_count(a, host), 1);
        assert_eq!(routes.last_release_count(b, device), 1);
    }
    drop(lane);
    assert!(!session.reset_device_graph().unwrap());
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn mixed_lane_reclaims_direct_outputs_only_after_readback() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "direct-regions",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "ordered", false);
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let first = Tensor::from_f32(&[1], &[2.]).unwrap();
    let second = Tensor::from_f32(&[1], &[9.]).unwrap();
    let inputs = [("a", &a), ("x", &first), ("idx", &idx), ("past", &a)];
    let reference = session.run(&inputs).unwrap();
    assert_eq!(ledger.used(Tier::Device), 0);

    let mut lane = session.execution_lane();
    lane.disable_fixed_sequences().unwrap();
    let snapshot = lane.run(&inputs).unwrap();
    let cache = lane.device.workspace.as_ref().unwrap();
    assert!(cache.bindings.output_slots.is_empty());
    assert!(cache.bindings.output_slots.capacity() > 0);
    let slots = cache.bindings.output_slots.as_ptr();
    // One certified call must not allocate a sequence table.
    assert_eq!(cache.bindings.dispatches.capacity(), 0);
    let before = stats();
    let changed = lane
        .run(&[("a", &a), ("x", &second), ("idx", &idx), ("past", &a)])
        .unwrap();
    let cache = lane.device.workspace.as_ref().unwrap();
    assert!(cache.bindings.dispatches.is_empty());
    assert_eq!(cache.bindings.dispatches.capacity(), 0);
    assert_eq!(cache.bindings.output_slots.as_ptr(), slots);
    assert!(cache.bindings.output_slots.is_empty());
    assert!(cache.region_scratch.is_empty());
    assert_eq!(changed[1].to_vec_f32(), [10.]);
    assert_eq!(snapshot[1].to_vec_f32(), [3.]);
    assert_byte_identical(&reference, &snapshot);
    assert_eq!(stats()[0], before[0]);
    assert_eq!(ledger.used(Tier::Device), 8);

    lane.enable_fixed_sequence_capture().unwrap();
    assert_eq!(ledger.used(Tier::Device), 0);
    // The plugin declines graph recording but the certified singleton
    // keeps private bindings and refills them on the next run.
    assert_byte_identical(&lane.run(&inputs).unwrap(), &reference);
    assert_eq!(lane.captured_device_sequence_count(), 0);
    let cache = &lane.device.workspace.as_ref().unwrap().bindings;
    assert_eq!(cache.dispatches.capacity(), 0);
    assert_eq!(cache.output_slots.as_ptr(), slots);
    assert_eq!(stats()[0] - before[0], 2);
    assert_eq!(ledger.used(Tier::Device), 8);
    assert!(
        lane.device
            .workspace
            .as_ref()
            .unwrap()
            .bindings
            .ports
            .is_empty()
    );
    assert_byte_identical(&lane.run(&inputs).unwrap(), &reference);
    assert_eq!(stats()[0] - before[0], 2);
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn mixed_device_plan_routes_only_terminal_host_writers() {
    check_terminal_host_writers("ordered");
}

#[test]
fn budgeted_mixed_device_plan_routes_only_terminal_host_writers() {
    check_terminal_host_writers("dynamic");
}

fn check_terminal_host_writers(profile: &str) {
    use crate::ExternalTensorBinding;
    use nxrt_memory_api::Tier;
    let label = format!("bound-regions-{profile}");
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        &label,
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, profile, false);
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let x = Tensor::from_f32(&[1], &[2.]).unwrap();
    let past = Tensor::from_f32(&[1], &[7.]).unwrap();
    let inputs = [("a", &a), ("x", &x), ("idx", &idx), ("past", &past)];
    let mut out = Tensor::from_f32(&[1], &[91.]).unwrap();
    let mut invalid = Tensor::from_f32(&[1], &[92.]).unwrap();

    let before = stats();
    // SAFETY: exclusive, disjoint outputs. A private Device writer must
    // fail admission before the first upload or any external writes.
    let error = unsafe {
        session.run_with_external_tensor_bindings(
            RegionInputs::Tensors(&inputs),
            &mut [
                ExternalTensorBinding::output_host("z", &mut out),
                ExternalTensorBinding::output_host("y", &mut invalid),
            ],
        )
    }
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("output 'y' belongs to region #0"),
        "{error}"
    );
    assert_eq!(stats(), before);
    assert_eq!(out.to_vec_f32(), [91.]);
    assert_eq!(invalid.to_vec_f32(), [92.]);

    // SAFETY: the terminal Add has exclusive access to this output.
    let (outputs, transfers) = unsafe {
        session.run_with_external_tensor_bindings(
            RegionInputs::Tensors(&inputs),
            &mut [ExternalTensorBinding::output_host("z", &mut out)],
        )
    }
    .unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [3.]);
    assert_eq!(out.to_vec_f32(), [11.]);
    assert_eq!(transfers, [crate::DeviceBindingTransferStats::default()]);
    assert_eq!(ledger.used(Tier::Device), 0);

    let before = stats();
    assert!(
        session
            .allocate_device_output_binding("y", DataType::Float32, vec![1], vec![1])
            .is_err()
    );
    assert_eq!(stats(), before);
    {
        let mut z = session
            .allocate_device_output_binding("z", DataType::Float32, vec![1], vec![1])
            .unwrap();
        let before = stats();
        let report = session
            .prepare_with_device_bindings(&inputs, std::slice::from_mut(&mut z))
            .unwrap();
        assert!(
            report
                .require_complete()
                .unwrap_err()
                .to_string()
                .contains("Device region #0")
        );
        assert_eq!(stats(), before);
        assert_eq!(ledger.used(Tier::Device), 0);
        let sentinel = 91f32.to_ne_bytes();
        z.write_bytes(0, &sentinel).unwrap();
        let mut lane = session.execution_lane();
        let report = lane
            .prepare_with_device_bindings(&inputs, std::slice::from_mut(&mut z))
            .unwrap();
        assert_eq!(report.require_complete().is_ok(), profile == "ordered");
        assert_eq!(ledger.used(Tier::Device), 0);
        assert_eq!(z.read_bytes().unwrap(), sentinel);
        let failed = Tensor::from_f32(&[1], &[-1.]).unwrap();
        let bad = [("a", &a), ("x", &failed), ("idx", &idx), ("past", &past)];
        let error = lane
            .run_with_device_bindings(RegionInputs::Tensors(&bad), std::slice::from_mut(&mut z))
            .unwrap_err();
        assert!(
            error.to_string().contains("failed after enqueue"),
            "{error}"
        );
        assert_eq!(z.read_bytes().unwrap(), sentinel);
        let outputs = lane
            .run_with_device_bindings(RegionInputs::Tensors(&inputs), std::slice::from_mut(&mut z))
            .unwrap();
        assert!(outputs[0].is_none());
        assert_eq!(z.read_bytes().unwrap(), 11f32.to_ne_bytes());
    }
    assert_eq!(ledger.used(Tier::Device), 0);

    let mut lane = session.execution_lane();
    // This plan could run Gather and Add before Flush with ordinary
    // outputs. A caller-owned write must wait for that receipt.
    let mut step = |x: f32, prior: &Tensor, next: &mut Tensor| {
        let input = Tensor::from_f32(&[1], &[x]).unwrap();
        let views = [
            ("a", a.borrow_host().unwrap()),
            ("idx", idx.borrow_host().unwrap()),
            ("x", input.borrow_host().unwrap()),
            ("past", prior.borrow_host().unwrap()),
        ];
        // SAFETY: the synchronous CPU region receives a separate next state.
        let output = ExternalTensorBinding::output_host("z", next);
        let feeds = if profile == "ordered" {
            RegionInputs::Host(&views)
        } else {
            RegionInputs::ScopedHost(&views)
        };
        unsafe { lane.run_with_external_tensor_bindings(feeds, &mut [output]) }
    };
    let mut state = Tensor::from_f32(&[1], &[5.]).unwrap();
    let mut other = Tensor::from_f32(&[1], &[8.]).unwrap();
    let (outputs, _) = step(1., &other, &mut state).unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(state.to_vec_f32(), [12.]);
    let warmed = stats();
    let (outputs, _) = step(7., &state, &mut other).unwrap();
    assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [8.]);
    assert_eq!(outputs[2].as_ref().unwrap().to_vec_f32(), [4.]);
    assert_eq!(other.to_vec_f32(), [16.]);
    assert_eq!(state.to_vec_f32(), [12.]);
    assert_eq!(stats()[0], warmed[0]);

    let error = step(-1., &other, &mut state).unwrap_err().to_string();
    assert!(error.contains("failed after enqueue"), "{error}");
    assert_eq!(state.to_vec_f32(), [12.]);
    assert_eq!(ledger.used(Tier::Device), 0);
    step(1., &other, &mut state).unwrap();
    assert_eq!(state.to_vec_f32(), [20.]);
    let error = step(-2., &state, &mut other).unwrap_err().to_string();
    assert!(error.contains("fixture replay fence failed"), "{error}");
    assert_eq!(other.to_vec_f32(), [16.]);
    let before = stats();
    let error = lane
        .prepare_with_device_bindings(&inputs, &mut [])
        .unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let error = lane.reset_device_graph().unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    drop(lane);
    let error = session
        .prepare_with_device_bindings(&inputs, &mut [])
        .unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let error = session.warmup(&[]).unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let error = session.enable_verify_sibling().unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert!(!session.verify_sibling_ready());
    let error = session.reset_device_graph().unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let error = session.replay_device_graph(&mut []).unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let Err(error) = session.try_capture_with_device_bindings(&inputs, &mut []) else {
        panic!("an unproven fence must never authorize eager retry");
    };
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(stats(), before);
    assert!(ledger.used(Tier::Device) >= 8);
}

#[test]
fn mixed_lane_rejects_quarantine_before_an_earlier_host_write() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "host-before-fence-failure",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "ordered");
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let [x, a, early, y] = ["x", "a", "early", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.add_input(x);
    let head = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![a]));
    let output = graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(a)], vec![early]));
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(a)], vec![y]);
    node.set_domain("fixture");
    let device = graph.insert_node(node);
    graph.set_outputs(vec![early, y]);
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, limits);
    let offer = SourceRegionClaim {
        node_ids: vec![head, output],
        input_values: vec![x],
        output_values: vec![a, early],
        lowered_work: None,
    };
    // SAFETY: the fixture retains independent immutable ComputeInfos across
    // compilations on the same registration, device and budget.
    let mut separate = unsafe {
        crate::InferenceSession::try_from_device_regions(
            &deferred_device_graph().0,
            &weights,
            provider.host_context().clone(),
            provider.clone(),
            0,
            &limits,
        )
    }
    .unwrap()
    .unwrap();
    // SAFETY: the fixture owns one compute info for this Deferred node.
    let mut session = unsafe {
        crate::InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            host,
            vec![offer],
            provider,
            Some(&[&[device]]),
            64 << 10,
            &limits,
        )
    }
    .unwrap();
    assert_eq!(
        session.heterogeneous_plan().unwrap().partitions[0].nodes,
        [head, output]
    );
    let runtime = &session.exec.routing().unwrap().program.steps[1]
        .device_call()
        .invocation;
    let other = &separate.exec.routing().unwrap().program.steps[0]
        .device_call()
        .invocation;
    assert!(!runtime.shares_runtime_with(other));
    let mut bound = [session
        .allocate_device_output_binding("early", DataType::Float32, vec![1], vec![1])
        .unwrap()];
    let good = Tensor::from_f32(&[1], &[-4.]).unwrap();
    let feeds = [("x", &good)];
    let fail = Tensor::from_f32(&[1], &[2.]).unwrap();
    let mut lane = session.execution_lane();
    let outputs = lane
        .run_with_device_bindings(RegionInputs::Tensors(&feeds), &mut bound)
        .unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(bound[0].read_bytes().unwrap(), 4f32.to_ne_bytes());
    assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [5.]);
    let error = lane.run(&[("x", &fail)]).unwrap_err();
    assert!(
        error.to_string().contains("fixture replay fence failed"),
        "{error}"
    );
    let retained = ledger.used(Tier::Device);
    assert!(retained >= 8);
    let before = stats();
    let sentinel = 91f32.to_ne_bytes();
    bound[0].write_bytes(0, &sentinel).unwrap();
    let error = lane
        .run_with_device_bindings(RegionInputs::Tensors(&feeds), &mut bound)
        .unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(bound[0].read_bytes().unwrap(), sentinel);
    drop(lane);
    let error = session
        .run_with_device_bindings(&feeds, &mut bound)
        .unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(bound[0].read_bytes().unwrap(), sentinel);
    assert_eq!(stats(), before);
    assert_eq!(ledger.used(Tier::Device), retained);
    let mut healthy = separate.execution_lane();
    healthy
        .prepare_with_device_bindings(&feeds, &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(healthy.run(&feeds).unwrap()[0].to_vec_f32(), [-3.]);
    drop(healthy);
    assert_eq!(ledger.used(Tier::Device), retained);
}

#[test]
fn mixed_lane_reuses_fenced_scratch_and_rechecks_each_request() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "dynamic-regions",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "dynamic", true);
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let mut lane = session.execution_lane();
    let mut slots = None;
    let mut run = |n: f32| {
        let x = Tensor::from_f32(&[1], &[n]).unwrap();
        let result = lane.run(&[("a", &a), ("x", &x), ("idx", &idx)]);
        if let Some(cache) = lane.device.workspace.as_ref() {
            assert!(result.is_ok());
            assert!(cache.bindings.output_slots.is_empty());
            assert!(cache.bindings.output_slots.capacity() > 0);
            assert_eq!(
                *slots.get_or_insert(cache.bindings.output_slots.as_ptr()),
                cache.bindings.output_slots.as_ptr()
            );
            assert_eq!(cache.region_scratch.len(), usize::from(n != 0.));
        } else {
            assert!(result.is_err());
            slots = None;
        }
        result.map(|out| out.iter().map(|v| v.to_vec_f32()[0]).collect::<Vec<_>>())
    };
    // Two four-byte ports stay live. Only a new scratch extent needs
    // another allocation, even when an invocation skips scratch entirely.
    for (x, bytes, expected) in [
        (2., 16, 3),
        (5., 16, 0),
        (10., 24, 1),
        (11., 24, 0),
        (0., 8, 0),
        (3., 16, 1),
    ] {
        let before = stats();
        assert_eq!(run(x).unwrap(), [x + 5., x + 1., 4.]);
        let after = stats();
        assert_eq!(after[0] - before[0], expected, "input {x}");
        assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
        assert_eq!(ledger.used(Tier::Device), bytes);
    }
    assert!(
        run(-1.)
            .unwrap_err()
            .to_string()
            .contains("failed after enqueue")
    );
    assert_eq!(ledger.used(Tier::Device), 0);
    let before = stats();
    assert_eq!(run(7.).unwrap(), [12., 8., 4.]);
    assert_eq!(stats()[0] - before[0], 3);
    assert_eq!(ledger.used(Tier::Device), 16);
    let workspace = lane.device.workspace.as_deref_mut().unwrap();
    assert!(workspace.bindings.ports.take(16).is_none());
    assert_eq!(ledger.used(Tier::Device), 8);
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn ordered_device_fence_follows_independent_cpu_and_precedes_dependent_cpu() {
    check_device_fence("ordered", true);
}

#[test]
fn ordered_device_singleton_drains_and_quarantines_without_fixed_bindings() {
    check_device_fence("ordered", false);
}

#[test]
fn budgeted_device_fence_follows_independent_cpu_and_precedes_dependent_cpu() {
    check_device_fence("dynamic", true);
}

fn check_device_fence(profile: &str, automatic: bool) {
    use nxrt_memory_api::Tier;
    let label = format!("ordered-regions-{profile}");
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        &label,
        "plugin_ordered_regions.c",
    );
    let address = crate::plugin_provider::domain_tests::readback_address(&path);
    let (mut session, ledger, stats) = deferred_region_session(path, profile, true);
    let routes = session.exec.routing().unwrap();
    let native_ids: Vec<_> = routes
        .program
        .steps
        .iter()
        .filter_map(|part| match part.runner {
            RegionTarget::Native(index) => Some(index.0),
            RegionTarget::Device(_) => None,
        })
        .collect();
    assert!(matches!(
        routes.program.steps[0].runner,
        RegionTarget::Device(_)
    ));
    assert_eq!(
        native_ids,
        (0..session.exec.native_regions().len()).collect::<Vec<_>>()
    );
    assert!(!native_ids.is_empty());
    let mut lane = session.execution_lane();
    if !automatic {
        lane.disable_fixed_sequences().unwrap();
    }
    let mut run = |x: f32, idx: i64| {
        let x = Tensor::from_f32(&[1], &[x]).unwrap();
        let a = Tensor::from_f32(&[1], &[4.]).unwrap();
        let idx = Tensor::from_i64(&[1], &[idx]).unwrap();
        lane.run(&[("a", &a), ("x", &x), ("idx", &idx)]).map(|out| {
            assert_eq!(out[1].device_ptr().addr(), address(0));
            out.iter().map(|v| v.to_vec_f32()[0]).collect::<Vec<_>>()
        })
    };
    assert_eq!(run(2., 0).unwrap(), [7., 3., 4.]);
    let live_bytes = if profile == "dynamic" { 16 } else { 8 };
    assert_eq!(ledger.used(Tier::Device), live_bytes);
    let before = stats();
    assert_eq!(run(3., 0).unwrap(), [8., 4., 4.]);
    assert_eq!(stats()[0], before[0]);
    let error = run(5., 1).unwrap_err().to_string();
    assert!(error.contains("out of"), "{error}");
    assert_eq!(ledger.used(Tier::Device), 0);
    assert_eq!(run(6., 0).unwrap(), [11., 7., 4.]);
    // A failed launch must skip even independent work and still drain the stream.
    let error = run(-1., 1).unwrap_err().to_string();
    assert!(
        error.contains("failed after enqueue") && !error.contains("out of"),
        "{error}"
    );
    assert_eq!(run(8., 0).unwrap(), [13., 9., 4.]);
    // Both errors prove Gather ran before the failing fence. Nothing is
    // published and the unfenced buffers remain charged after teardown.
    let before_failed_fence = stats();
    let error = run(-2., 1).unwrap_err().to_string();
    assert!(
        error.contains("fixture replay fence failed") && error.contains("out of"),
        "{error}"
    );
    assert_eq!(stats()[2], before_failed_fence[2], "no failed readback");
    let retained = ledger.used(Tier::Device);
    assert!(retained >= live_bytes);
    assert!(run(1., 0).is_err());
    drop(lane);
    drop(session);
    assert_eq!(ledger.used(Tier::Device), retained);
}

#[test]
fn first_fixed_reuse_run_fences_before_releasing_failed_submissions() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "fixed-reuse-fence",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, _) = deferred_region_session(path, "ordered", true);
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_reuse().unwrap();
    let x = Tensor::from_f32(&[1], &[-2.]).unwrap();
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[1]).unwrap();
    let error = lane
        .run(&[("a", &a), ("x", &x), ("idx", &idx)])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("fixture replay fence failed") && error.contains("out of"),
        "{error}"
    );
    let retained = ledger.used(Tier::Device);
    assert!(
        retained >= 8,
        "the failed fence must not release the still-live backing"
    );
    drop(lane);
    drop(session);
    assert_eq!(ledger.used(Tier::Device), retained);
}
