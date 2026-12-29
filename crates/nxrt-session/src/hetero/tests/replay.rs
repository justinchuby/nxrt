use super::*;

#[test]
fn ordered_whole_device_keeps_the_source_after_an_earlier_decline() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-whole-source",
        "plugin_ordered_regions.c",
    );
    let (provider, _, _) = deferred_region_provider(path, "ordered");
    let order =
        crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![]))).then(provider);
    let (source, writer) = deferred_device_graph();
    let original_writer = std::ptr::from_ref(source.node(writer));
    let mut session = crate::session_build::build_ordered_with_mode(
        source,
        weights(),
        order,
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let plan = &session.routing().unwrap().program.plan;
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].ep, EpId(1));
    assert!(plan.partitions[0].is_compiled_device());
    assert!(std::ptr::eq(original_writer, session.graph().node(writer)));
    assert!(std::ptr::eq(
        session.graph(),
        plan.legalized_graph.as_deref().unwrap()
    ));
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [4.]);
}

#[test]
fn whole_device_and_mixed_sessions_retire_independent_recordings_on_one_provider() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "independent-cover-recordings",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the image. Both sessions keep their own
    // runtime and immutable ComputeInfo on the same registration.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let (provider, ledger, stats) = deferred_region_provider(path, "record");
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let (graph, _) = deferred_device_graph();
    // SAFETY: the fixture keeps previous handles valid across Compile.
    let mut full = unsafe {
        crate::InferenceSession::try_from_device_regions(
            &graph,
            &weights,
            provider.host_context().clone(),
            provider.clone(),
            0,
            &limits,
        )
    }
    .unwrap()
    .unwrap();
    let (mixed_graph, [writer, relu]) = deferred_device_host_relu_graph();
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    let offer = SourceRegionClaim {
        node_ids: vec![relu],
        input_values: mixed_graph.node(relu).input_values().collect(),
        output_values: mixed_graph.outputs().to_vec(),
        lowered_work: None,
    };
    // SAFETY: this separate runtime supports the same one-writer contract.
    let mut mixed = unsafe {
        crate::InferenceSession::from_selected_device_regions(
            &mixed_graph,
            &weights,
            host,
            vec![offer],
            provider,
            Some(&[&[writer]]),
            0,
            &limits,
        )
    }
    .unwrap();
    let mut first = full.execution_lane();
    let mut second = mixed.execution_lane();
    let step = |lane: &mut SessionExecutionLane<'_>, value: f32, expected: f32| {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(lane.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [expected]);
    };
    first.enable_fixed_sequence_capture().unwrap();
    second.enable_fixed_sequence_capture().unwrap();
    step(&mut first, -4., -3.);
    step(&mut second, -4., 0.);
    assert_eq!(fixture_recording_stats(&image), [0, 2]);
    let warm = stats();
    assert_eq!(ledger.used(Tier::Device), 16);
    assert!(first.retire_fixed_sequence_capture(0).unwrap());
    step(&mut second, 9., 10.);
    step(&mut first, 2., 3.);
    assert_eq!(fixture_recording_stats(&image), [0, 3]);
    assert!(first.request_fixed_sequence_recapture(0).unwrap());
    step(&mut first, 5., 6.);
    assert_eq!(first.captured_device_sequence_count(), 1);
    first.disable_fixed_sequences().unwrap();
    assert_eq!(first.captured_device_sequence_count(), 0);
    assert_eq!(second.captured_device_sequence_count(), 1);
    assert_eq!(ledger.used(Tier::Device), 8);
    drop(first);
    drop(full);
    assert_eq!(ledger.used(Tier::Device), 8);
    step(&mut second, 3., 4.);
    assert_eq!(fixture_recording_stats(&image), [0, 5]);
    assert_eq!(stats()[0], warm[0]);
    assert_eq!(stats()[3], warm[3]);
    drop(second);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn routed_verify_retiring_one_recording_keeps_the_other_lane_replaying() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "verify-recordings",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "record", true);
    let before = stats();
    let (mut primary, mut verify) = session.execution_lanes_with_verify().unwrap();
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let step = |lane: &mut SessionExecutionLane<'_>, value: f32| {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let outputs = lane.run(&[("x", &x), ("a", &a), ("idx", &idx)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [value + 5.]);
        assert_eq!(outputs[1].to_vec_f32(), [value + 1.]);
    };
    for lane in [&mut primary, &mut verify] {
        lane.enable_fixed_sequence_capture().unwrap();
    }
    step(&mut primary, 1.);
    step(&mut verify, 9.);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    assert_eq!(verify.captured_device_sequence_count(), 1);
    let warm = stats();
    assert_eq!(warm[0] - before[0], 4);
    assert_eq!(ledger.used(Tier::Device), 16);
    // Simulate a foreign entry in the batch. A shared runtime is not a
    // shared recording stream. Neither handle may be released.
    let sibling = &mut verify.device.fixed_sequences.as_mut().unwrap().starts;
    let owned = &mut primary.device.fixed_sequences.as_mut().unwrap().starts;
    owned.insert(1, sibling.remove(&0).unwrap());
    let error = primary.reset_device_graph().unwrap_err();
    assert!(error.to_string().contains("recording stream"), "{error}");
    assert_eq!(primary.captured_device_sequence_count(), 2);
    let owned = &mut primary.device.fixed_sequences.as_mut().unwrap().starts;
    sibling.insert(0, owned.remove(&1).unwrap());
    std::mem::swap(&mut primary.device.stream, &mut verify.device.stream);
    let refused = primary.retire_fixed_sequence_capture(0);
    std::mem::swap(&mut primary.device.stream, &mut verify.device.stream);
    let error = refused.unwrap_err();
    assert!(error.to_string().contains("recording stream"), "{error}");
    assert_eq!(primary.captured_device_sequence_count(), 1);
    assert_eq!(verify.captured_device_sequence_count(), 1);
    assert_eq!(stats(), warm);
    step(&mut verify, 3.);
    step(&mut primary, 6.);
    assert!(verify.reset_device_graph().unwrap());
    assert!(!verify.reset_device_graph().unwrap());
    assert_eq!(ledger.used(Tier::Device), 16);
    step(&mut verify, 8.);
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    step(&mut primary, 4.);
    drop(verify);
    assert_eq!(ledger.used(Tier::Device), 8);
    step(&mut primary, 7.);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    primary.disable_fixed_sequences().unwrap();
    primary.disable_fixed_sequences().unwrap();
    assert_eq!(primary.captured_device_sequence_count(), 0);
    assert_eq!(ledger.used(Tier::Device), 0);
    drop(primary);
    assert_eq!(ledger.used(Tier::Device), 0);
    let after = stats();
    assert_eq!(after[0], warm[0]);
    assert_eq!(after[3], before[3]);
    assert_eq!((after[1] - before[1], after[2] - before[2]), (28, 28));
}

#[test]
fn declined_verify_recording_keeps_primary_replay_and_allows_explicit_retry() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "verify-recording-decline",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path.clone(), "record", true);
    // SAFETY: this test owns the fixture image. The synchronous callback
    // only changes whether the next recording is admitted.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let allow_recording = |allowed| unsafe {
        image
            .get::<unsafe extern "C" fn(u8)>(b"fixture_allow_recording\0")
            .unwrap()(u8::from(allowed));
    };
    let recording_stats = || fixture_recording_stats(&image);

    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let _span = trace.span("test.verify_recording_decline", "test");
    let (mut primary, mut verify) = session.execution_lanes_with_verify().unwrap();
    for lane in [&mut primary, &mut verify] {
        lane.enable_fixed_sequence_capture().unwrap();
    }
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let step = |lane: &mut SessionExecutionLane<'_>, value: f32| {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let outputs = lane.run(&[("x", &x), ("a", &a), ("idx", &idx)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [value + 5.]);
        assert_eq!(outputs[1].to_vec_f32(), [value + 1.]);
        outputs
    };

    let overlaps = || {
        events
            .events()
            .iter()
            .filter(|e| e.name == "session.independent_cpu_regions")
            .count()
    };
    let primary_snapshot = step(&mut primary, 1.);
    // Only the independent Gather may run during the first replay. The
    // dependent Add needs the completed Device result.
    assert_eq!(overlaps(), 1);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    allow_recording(false);
    let verify_snapshot = step(&mut verify, 8.);
    assert_eq!(overlaps(), 1, "a decline has no replay to overlap");
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert_eq!(recording_stats(), [1, 1]);
    step(&mut primary, 2.);
    assert_eq!(recording_stats(), [1, 2]);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    assert_eq!(ledger.used(Tier::Device), 16);
    let warm = stats();

    allow_recording(true);
    step(&mut verify, 3.);
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert_eq!(recording_stats(), [1, 2]);
    assert!(verify.request_fixed_sequence_recapture(0).unwrap());
    // Reset only installed executables, preserving this pending request.
    assert!(!verify.reset_device_graph().unwrap());
    let before = overlaps();
    step(&mut verify, 4.);
    assert_eq!(
        overlaps(),
        before + 1,
        "recapture must overlap exactly once"
    );
    assert_eq!(verify.captured_device_sequence_count(), 1);
    assert_eq!(recording_stats(), [1, 3]);
    step(&mut primary, 5.);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    assert_eq!(stats()[0], warm[0], "retry must reuse the prepared ports");
    assert_eq!(stats()[3], warm[3], "retry must not recompile either lane");
    assert_eq!(
        events
            .events()
            .iter()
            .filter(|event| event.name == "session.fixed_device_sequence_prepare")
            .map(|event| {
                let args = event.args.as_ref().unwrap();
                (
                    args["captured"].as_bool().unwrap(),
                    args["recapture"].as_bool().unwrap(),
                )
            })
            .collect::<Vec<_>>(),
        [(true, false), (false, false), (true, true)]
    );
    assert!(verify.retire_fixed_sequence_capture(0).unwrap());
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert_eq!(ledger.used(Tier::Device), 16);
    drop(verify);
    assert_eq!(ledger.used(Tier::Device), 8);
    step(&mut primary, 6.);
    assert_eq!(recording_stats(), [1, 5]);
    drop(primary);
    assert_eq!(ledger.used(Tier::Device), 0);
    assert_eq!(primary_snapshot[0].to_vec_f32(), [6.]);
    assert_eq!(primary_snapshot[1].to_vec_f32(), [2.]);
    assert_eq!(verify_snapshot[0].to_vec_f32(), [13.]);
    assert_eq!(verify_snapshot[1].to_vec_f32(), [9.]);
}

#[test]
fn routed_verify_lost_fence_blocks_sibling_recording_changes() {
    for retired in [false, true] {
        check_lost_fence_recording_changes(retired);
    }
}

fn check_lost_fence_recording_changes(retired: bool) {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "verify-lost-fence",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "record", true);
    let (mut primary, mut verify) = session.execution_lanes_with_verify().unwrap();
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let step = |lane: &mut SessionExecutionLane<'_>, value: f32| {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        lane.run(&[("x", &x), ("a", &a), ("idx", &idx)])
    };
    for lane in [&mut primary, &mut verify] {
        lane.enable_fixed_sequence_capture().unwrap();
        step(lane, 1.).unwrap();
        assert_eq!(lane.captured_device_sequence_count(), 1);
    }
    if retired {
        assert!(primary.retire_fixed_sequence_capture(0).unwrap());
    }
    let error = step(&mut verify, -2.).unwrap_err();
    assert!(
        error.to_string().contains("fixture replay fence failed"),
        "{error}"
    );
    let stopped = stats();
    let charged = ledger.used(Tier::Device);
    assert!(charged > 0);
    let x = Tensor::from_f32(&[1], &[1.]).unwrap();
    for error in [
        primary
            .prepare_with_device_bindings(&[("x", &x), ("a", &a), ("idx", &idx)], &mut [])
            .unwrap_err(),
        step(&mut primary, 1.).unwrap_err(),
        primary.request_fixed_sequence_recapture(0).unwrap_err(),
        primary.retire_fixed_sequence_capture(0).unwrap_err(),
        primary.reset_device_graph().unwrap_err(),
        primary.enable_fixed_sequence_capture().unwrap_err(),
        primary.enable_fixed_sequence_reuse().unwrap_err(),
        primary.disable_fixed_sequences().unwrap_err(),
    ] {
        assert!(
            error.to_string().to_lowercase().contains("quarantin"),
            "{error}"
        );
    }
    assert!(matches!(
        primary
            .device
            .fixed_sequences
            .as_ref()
            .unwrap()
            .starts
            .get(&0),
        Some(FixedSequence::Prepared {
            recording: FixedRecording::Attempted,
            ..
        })
    ));
    assert_eq!(
        primary.captured_device_sequence_count(),
        usize::from(!retired)
    );
    assert_eq!(stats(), stopped);
    assert_eq!(ledger.used(Tier::Device), charged);
}

#[test]
fn routed_verify_shares_device_program_and_isolates_execution_resources() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "verify-regions",
        "plugin_ordered_regions.c",
    );
    let (mut session, ledger, stats) = deferred_region_session(path, "ordered", true);
    let mut out = session
        .allocate_device_output_binding("z", DataType::Float32, vec![1], vec![1])
        .unwrap();
    let before = stats();
    assert!(session.enable_verify_sibling().unwrap());
    let verify = session.verify_exec.as_deref().unwrap();
    assert_ne!(verify.instance_id(), session.exec.instance_id());
    assert!(Arc::ptr_eq(
        verify.allocation_provider(),
        session.exec.allocation_provider()
    ));
    let instance = verify.instance_id();
    assert!(std::ptr::eq(
        session.exec.routing().unwrap().boundary_ports(),
        verify.routing().unwrap().boundary_ports()
    ));
    assert!(Arc::ptr_eq(
        &session.exec.routing().unwrap().program,
        &verify.routing().unwrap().program,
    ));
    assert_eq!(verify.native_regions().len(), 2);
    for (primary, other) in session.exec.native_regions().zip(verify.native_regions()) {
        assert_ne!(primary.instance_id(), other.instance_id());
        assert!(Arc::ptr_eq(primary.provider(), other.provider()));
        assert!(Arc::ptr_eq(primary.weights(), other.weights()));
        assert!(std::ptr::eq(primary.graph(), other.graph()));
    }
    assert!(session.enable_verify_sibling().unwrap());
    assert_eq!(
        session.verify_exec.as_deref().unwrap().instance_id(),
        instance
    );
    assert_eq!(stats(), before, "no Device recompile or new Device storage");
    let a = Tensor::from_f32(&[1], &[4.]).unwrap();
    let idx = Tensor::from_i64(&[1], &[0]).unwrap();
    let address = out.device_ptr();
    let sentinel = 91f32.to_ne_bytes();
    out.write_bytes(0, &sentinel).unwrap();
    for (verify, value) in [(true, -1.), (false, 2.), (true, 7.), (false, 5.)] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        let feeds = [("x", &x), ("a", &a), ("idx", &idx)];
        let ports = std::slice::from_mut(&mut out);
        if value < 0. {
            assert!(matches!(
                session
                    .bound_program(crate::ProgramTarget::Verify)
                    .unwrap()
                    .try_capture(&feeds, ports),
                Ok(crate::DeviceGraphCaptureResult::NotCapturable(_))
            ));
            assert_eq!(stats(), before);
            let err = session
                .bound_program(crate::ProgramTarget::Verify)
                .unwrap()
                .run(crate::RegionInputs::Tensors(&feeds), ports)
                .unwrap_err();
            assert!(err.to_string().contains("failed after enqueue"), "{err}");
            assert_eq!(out.read_bytes().unwrap(), sentinel);
            assert!(
                !session
                    .reset_program_graph(crate::ProgramTarget::Verify)
                    .unwrap()
            );
            continue;
        }
        let outputs = if verify {
            session
                .bound_program(crate::ProgramTarget::Verify)
                .unwrap()
                .run(crate::RegionInputs::Tensors(&feeds), ports)
        } else {
            session.run_with_device_bindings(&feeds, ports)
        }
        .unwrap();
        assert!(outputs[0].is_none());
        assert_eq!(outputs[1].as_ref().unwrap().to_vec_f32(), [value + 1.]);
        assert_eq!(outputs[2].as_ref().unwrap().to_vec_f32(), [4.]);
        assert_eq!(out.device_ptr(), address);
        assert_eq!(out.read_bytes().unwrap(), (value + 5.).to_ne_bytes());
        assert_eq!(ledger.used(Tier::Device), 0);
    }
    assert_eq!(stats()[3], before[3]);
}

#[test]
fn ordinary_governed_session_records_one_complete_device_region() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordinary-record",
        "plugin_ordered_regions.c",
    );
    let (graph, writer) = deferred_device_graph();
    let (provider, ledger, stats) = deferred_region_provider(path, "record");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(device)
        .build()
        .unwrap();
    assert!(session.exec.single().is_none());
    assert_eq!(session.exec.native_regions().len(), 0);
    session.set_main_exec_pin_workspace_lane(true);
    assert!(!session.main_exec_workspace_lane_pinned());
    let plan = session
        .heterogeneous_plan()
        .expect("ordinary whole Device placement");
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].nodes, [writer]);
    assert!(plan.partitions[0].is_compiled_device());
    assert_eq!(
        plan.partitions[0].device,
        DeviceId::new(DeviceType::Custom(42), 7)
    );
    assert!(plan.transfers.is_empty());
    assert!(session.execution_provider_fallback_report().is_none());
    let before = stats();
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert!(matches!(
        session.try_capture_with_device_bindings(&[("x", &x)], &mut []),
        Ok(crate::DeviceGraphCaptureResult::NotCapturable(_))
    ));
    assert_eq!(stats(), before);
    assert!(session.enable_verify_sibling().unwrap());
    assert_eq!(stats(), before);
    let verify = session
        .bound_program(crate::ProgramTarget::Verify)
        .unwrap()
        .run(crate::RegionInputs::Tensors(&[("x", &x)]), &mut [])
        .unwrap();
    assert_eq!(verify[0].as_ref().unwrap().to_vec_f32(), [4.]);
    assert_eq!(stats()[3], before[3]);
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    let before = stats();
    let mut warm = None;
    for value in [3., 8., 3.] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            lane.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [value + 1.]
        );
        assert_eq!(lane.captured_device_sequence_count(), 1);
        assert_eq!(*warm.get_or_insert(stats()[0]), stats()[0]);
    }
    let after = stats();
    assert_eq!((after[1] - before[1], after[2] - before[2]), (12, 12));
    assert_eq!(after[3], 1);
    drop(lane);
    assert!(!session.reset_device_graph().unwrap());
    assert_eq!(stats(), after);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn scoped_device_replay_stages_only_current_bytes_and_preserves_capture_on_invalid_feeds() {
    use nxrt_memory_api::Tier;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "scoped-device-replay",
        "plugin_ordered_regions.c",
    );
    let (graph, _) = deferred_device_graph();
    let (provider, ledger, stats) = deferred_region_provider(path, "record");
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(provider)
        .build()
        .unwrap();
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    let before = stats();
    let mut outputs = Vec::new();
    let mut buffers = [[0xcd; 12]; 3];
    for (bytes, value) in buffers.iter_mut().zip([3f32, 8., 5.]) {
        let offset = usize::from(bytes.as_ptr().addr().is_multiple_of(4));
        bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        let view = crate::HostTensorRef::new(DataType::Float32, &[1], &bytes[offset..]).unwrap();
        outputs.push(lane.run_scoped_host_inputs(&[("x", view)]).unwrap());
        bytes.fill(0);
        let warm = stats();
        assert_eq!(warm[0] - before[0], 2);
        assert_eq!(lane.captured_device_sequence_count(), 1);
        let wrong = crate::HostTensorRef::new(DataType::Float32, &[2], bytes).unwrap();
        let error = lane.run_scoped_host_inputs(&[("x", wrong)]).unwrap_err();
        assert!(error.to_string().contains("shape mismatch"), "{error}");
        assert_eq!(stats(), warm);
        assert_eq!(lane.captured_device_sequence_count(), 1);
    }
    assert_eq!(
        outputs
            .iter()
            .map(|y| y[0].to_vec_f32()[0])
            .collect::<Vec<_>>(),
        [4., 9., 6.]
    );
    assert_eq!((stats()[1] - before[1], stats()[2] - before[2]), (12, 12));
    drop(lane);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn ordered_device_region_keeps_the_winning_slot_and_replays() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-device-slot",
        "plugin_ordered_regions.c",
    );
    let (provider, _, stats) = deferred_region_provider(path, "record");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec![]).provider)
        .then(accel_slot(1, vec![]).provider)
        .then(device.clone());
    let (graph, writer) = deferred_device_graph();
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph,
        weights(),
        Path::new("."),
        order,
        Some(cpu_slot(3).provider),
    )
    .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement[&writer], EpId(2));
    assert_eq!(plan.partitions.len(), 1);
    assert!(plan.partitions[0].is_compiled_device());
    assert_eq!(
        plan.partitions[0].device,
        DeviceId::new(DeviceType::Custom(42), 7)
    );
    assert!(plan.transfers.is_empty());
    assert!(session.execution_provider_fallback_report().is_none());
    session
        .resident_program()
        .unwrap()
        .require_owner(&device)
        .unwrap();
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    for value in [3., 8.] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            lane.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [value + 1.]
        );
        assert_eq!(lane.captured_device_sequence_count(), 1);
    }
    assert_eq!(stats()[3], 1);
}

#[test]
fn ordered_device_region_only_advances_on_decline() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-device-errors",
        "plugin_ordered_regions.c",
    );
    let (provider, _, stats) = deferred_region_provider(path, "fail-compile");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let build = |graph| {
        let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec![]).provider)
            .then(device.clone())
            .then(cpu_slot(2).provider);
        crate::InferenceSession::from_graph_with_providers(
            graph,
            weights(),
            Path::new("."),
            order,
            None,
        )
    };
    let mut session = build(build_chain(&["Relu"])).unwrap();
    let x = Tensor::from_f32(&[4], &[-1., 0., 1., 2.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 0., 1., 2.]
    );
    let error = build(build_chain(&["Relu"; 5]))
        .err()
        .expect("capability failure");
    assert!(
        error
            .to_string()
            .contains("fixture received the wrong graph node count"),
        "{error}"
    );
    assert_eq!(stats(), [0; 4]);
    let error = build(deferred_device_graph().0)
        .err()
        .expect("compile failure");
    assert!(
        error
            .to_string()
            .contains("injected Deferred Compile failure"),
        "{error}"
    );
    assert_eq!(stats(), [0, 0, 0, 1]);
}

#[test]
fn assigned_device_region_owns_slot_zero_and_cannot_advance() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "assigned-device-slot",
        "plugin_ordered_regions.c",
    );
    let (provider, ledger, stats) = deferred_region_provider(path, "ordered");
    let device = Arc::new(provider.with_mixed_device_placement(0).unwrap());
    let build = |device: &Arc<crate::PluginExecutionProvider>, graph: Graph| {
        let slots = [
            ProviderPlacement {
                ep: EpId(0),
                provider: device.clone(),
            },
            cpu_slot(1),
        ];
        let plan = plan_assigned(Cow::Borrowed(&graph), false, &slots, |_| Some(EpId(0))).unwrap();
        let order =
            crate::ExecutionProviderOrder::new(device.clone()).then(slots[1].provider.clone());
        crate::session_build::build_ordered(
            graph,
            weights(),
            order,
            None,
            None,
            Default::default(),
            Default::default(),
            false,
            &Default::default(),
            None,
            None,
            Some(&plan),
            true, // Explicit placement must win even when Host root probing is enabled.
        )
    };
    let (graph, writer) = deferred_device_graph();
    let compiled = build(&device, graph).unwrap();
    let Some(execution) = compiled.routing() else {
        panic!("assigned slot must use the region plan");
    };
    assert_eq!(execution.program.plan.node_placement[&writer], EpId(0));
    assert!(execution.program.plan.partitions[0].is_compiled_device());
    assert_eq!(stats()[3], 1);
    drop(compiled);

    let (mut chain, head) = deferred_device_graph();
    let intermediate = chain.outputs()[0];
    let output = chain.create_named_value("z", DataType::Float32, static_shape([1]));
    let mut node = Node::new(
        NodeId(0),
        "Deferred",
        vec![Some(intermediate)],
        vec![output],
    );
    node.set_domain("fixture");
    let tail = chain.insert_node(node);
    chain.set_outputs(vec![output]);
    let mut incomplete = chain.clone();
    incomplete.node_mut(tail).set_op_type("Relu");
    incomplete.node_mut(tail).set_domain("");

    assert!(matches!(
        build(&provider, chain.clone()),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(stats()[3], 1, "assignment alone does not authorize cuts");

    let mut compiled =
        build(&device, chain).expect("a complete Device cover honors the assigned owner");
    let plan = &compiled.routing().unwrap().program.plan;
    let [first, second] = plan.partitions.as_slice() else {
        panic!("the provider offers each node as a separate Device region");
    };
    for (region, id) in [(first, head), (second, tail)] {
        assert_eq!(region.ep, EpId(0));
        assert_eq!(region.nodes, [id]);
        assert_eq!(region.device, DeviceId::new(DeviceType::Custom(42), 7));
        assert!(region.is_compiled_device());
    }
    assert!(plan.transfers.is_empty());
    for value in [-4., 7.] {
        let before = stats();
        let input = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            compiled.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [value + 2.]
        );
        let after = stats();
        assert_eq!((after[1] - before[1], after[2] - before[2]), (4, 4));
    }
    assert_eq!(stats()[3], 3);
    drop(compiled);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    assert!(matches!(
        build(&device, incomplete),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert!(matches!(
        build(&device, build_chain(&["Relu"])),
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
        ))
    ));
    assert_eq!(stats()[3], 3, "an incomplete assignment must not Compile");
}

#[test]
fn fixed_governed_device_assignment_checks_modeled_ceiling_before_compile() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "budgeted-fixed-device",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Neg"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let node = graph.topological_order().unwrap()[0];
    let ep = EpId(1);
    let order = crate::ExecutionProviderOrder::new(host).then(device);
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .placement_control(control)
            .build()
    };
    let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for control in [
        PlacementControl::new().require_exclusive(ep),
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([node].into()), ep),
    ] {
        let compiled_before = stats()[3];
        let budgeted = control.max_device_bytes(ep, 8);
        let error = build(budgeted.clone().phase_override(
            crate::PhaseKind::General,
            crate::PhasePlacementOverride {
                max_device_bytes: [(ep, 7)].into(),
                ..Default::default()
            },
        ))
        .err()
        .expect("the tighter phase ceiling must reject the fixed Device owner");
        let detail = error.to_string();
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("required Device assignment already exceeds")),
            "{detail}"
        );
        assert!(detail.contains("requires 8 bytes"), "{detail}");
        assert!(detail.contains("exceeds its budget of 7 bytes"), "{detail}");
        assert_eq!(stats()[3], compiled_before);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

        assert!(matches!(
            build(budgeted.clone().max_device_bytes(EpId(0), 1 << 20)),
            Err(SessionError::UnsupportedOp { .. })
        ));
        let mut session =
            build(budgeted).expect("an exact-fit ceiling keeps the fixed Device owner");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement.get(&node), Some(&ep));
        assert!(plan.partitions.iter().all(Partition::is_compiled_device));
        assert!(plan.transfers.is_empty());
        let summary = &session.placement_plan().unwrap().ep_summaries[1];
        assert_eq!(summary.budget_bytes, Some(8));
        assert_eq!(summary.assigned_activation_bytes, 8);
        assert_eq!(summary.node_count, 1);
        assert_eq!(summary.spilled_partition_count, 0);
        assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [3.]);
        drop(session);
        assert_eq!(stats()[3], compiled_before + 1);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}
