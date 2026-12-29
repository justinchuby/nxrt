use super::*;

fn transfer_fixture(graph: &Graph) -> (SessionPlan, Arc<AcceleratorEp>, Arc<AsyncAcceleratorEp>) {
    let mut source = AcceleratorEp::new(vec!["Relu", "Abs"]);
    source.device = DeviceId::cpu();
    let source = Arc::new(source);
    let dest = Arc::new(AsyncAcceleratorEp::new(vec!["Neg", "Add"], Arc::default()));
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: source.clone(),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: dest.clone(),
        },
    ];
    let limits = OnnxLoadLimits::default();
    let placement = plan(graph, &providers, &limits).unwrap();
    assert_eq!(placement.partitions.len(), 2);
    let executor = SessionPlan::build(
        placement,
        graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    (executor, source, dest)
}

#[test]
fn region_buffer_loans_complete_once_and_recover_both_sides_of_a_failed_kernel() {
    let (mut executor, source, dest) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
    let x = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    let retry = Tensor::from_f32(&[4], &[-5., 6., -7., 8.]).unwrap();
    let syncs = || {
        (
            source.syncs.load(Ordering::Relaxed),
            dest.inner.syncs.load(Ordering::Relaxed),
        )
    };
    let _ = executor.run(&[("x", &x)]).unwrap();
    let empty_capacity =
        |plan: &SessionPlan| plan.routing().unwrap().scratch_values.empty_capacity();
    let warmed = empty_capacity(&executor);
    assert!(warmed.0 > 0 && warmed.1 > 0);
    let before = syncs();
    let output = executor.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), [-1., 0., -3., 0.]);
    let after = syncs();
    // One producer completion, one transfer drain, one consumer completion.
    assert_eq!((after.0 - before.0, after.1 - before.1), (1, 2));
    let frees = || dest.inner.frees.load(Ordering::Relaxed);
    let baseline = frees();
    *dest.fault.lock().unwrap() = Some(CopyFault::Consumer);
    let error = executor.run(&[("x", &x)]).unwrap_err();
    assert!(error.to_string().contains("consumer completion"), "{error}");
    assert!(dest.pending.lock().unwrap().is_empty());
    assert_eq!(frees(), baseline);
    assert_eq!(empty_capacity(&executor), warmed);
    let blocked = executor.run(&[("x", &retry)]).unwrap_err();
    assert!(blocked.to_string().contains("quarantined"), "{blocked}");
    assert_eq!(frees(), baseline);
    *dest.fault.lock().unwrap() = None;
    let result = executor.run(&[("x", &retry)]).unwrap();
    assert_eq!(result[0].to_vec_f32(), [0., -6., 0., -8.]);
    assert_eq!(empty_capacity(&executor), warmed);
    assert!(frees() >= baseline + 2);
    assert_eq!(output[0].to_vec_f32(), [-1., 0., -3., 0.]);
}

#[test]
fn async_transfer_failures_retain_both_endpoints_until_retry() {
    let (mut sibling, _, _) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let retry = Tensor::from_f32(&[4], &[7., -6., 5., -4.]).unwrap();
    for fault in [
        CopyFault::Submission,
        CopyFault::Wait,
        CopyFault::Completion,
        CopyFault::Unwind,
    ] {
        let (mut executor, source, dest) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
        let frees = || {
            (
                source.frees.load(Ordering::Relaxed),
                dest.inner.frees.load(Ordering::Relaxed),
            )
        };
        let baseline = frees();
        *dest.fault.lock().unwrap() = Some(fault);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            executor.run(&[("x", &input)])
        }));
        match fault {
            CopyFault::Unwind => assert!(result.is_err()),
            _ => assert!(
                result
                    .unwrap()
                    .unwrap_err()
                    .to_string()
                    .contains("injected")
            ),
        }
        assert_eq!(dest.drains.load(Ordering::Relaxed), 1);
        assert_eq!(dest.pending.lock().unwrap().len(), 1);
        assert_eq!(frees(), baseline, "{fault:?}");
        let error = executor.run(&[("x", &retry)]).unwrap_err();
        assert!(error.to_string().contains("quarantined"), "{error}");
        assert_eq!(dest.pending.lock().unwrap().len(), 1);
        assert_eq!(frees(), baseline);
        assert_eq!(
            sibling.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-0., -2., -0., -4.]
        );

        *dest.fault.lock().unwrap() = None;
        let result = executor.run(&[("x", &retry)]).unwrap();
        assert!(dest.pending.lock().unwrap().is_empty());
        assert_eq!(result[0].to_vec_f32(), [-7., -0., -5., -0.]);
        let after = frees();
        assert!(after.0 > baseline.0 && after.1 > baseline.1);
    }
}

#[test]
fn retryable_contexts_wait_for_the_previous_transfer_before_binding() {
    let (mut plan, _, dest) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
    let x = Tensor::from_f32(&[4], &[3.; 4]).unwrap();
    *dest.fault.lock().unwrap() = Some(CopyFault::Completion);
    assert!(plan.run(&[("x", &x)]).is_err());

    // The fixture cannot certify an empty state inventory. Its rejection
    // must not mask an earlier transfer failure or strand the loans.
    let writers = [[("pk", "nk"), ("pv", "nv")]];
    let bind_error = |plan: &mut SessionPlan| {
        SessionExecutionLane::new(plan)
            .bind_fixed_append(&writers, 1)
            .err()
            .expect("the transfer fixture has no writer")
            .to_string()
    };
    let error = bind_error(&mut plan);
    assert!(error.contains("quarantined"), "{error}");
    assert_eq!(dest.pending.lock().unwrap().len(), 1);
    *dest.fault.lock().unwrap() = None;
    let error = bind_error(&mut plan);
    assert!(
        error.contains("cannot certify stateless execution"),
        "{error}"
    );
    assert!(dest.pending.lock().unwrap().is_empty());
    assert_eq!(plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.; 4]);
}

#[test]
fn region_capture_awaits_transfer_recovery_before_allowing_eager_retry() {
    let (mut plan, _, dest) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
    let x = Tensor::from_f32(&[4], &[3.; 4]).unwrap();
    *dest.fault.lock().unwrap() = Some(CopyFault::Completion);
    assert!(plan.run(&[("x", &x)]).is_err());
    let Err(error) = plan.try_capture_with_device_bindings(&[("x", &x)], &mut []) else {
        panic!("a transfer with unknown completion must block eager retry");
    };
    assert!(error.to_string().contains("quarantined"), "{error}");
    assert!(plan.reset_device_graph().is_err());
    let error = plan.replay_device_graph(&mut []).unwrap_err();
    assert!(error.to_string().contains("quarantined"), "{error}");
    assert_eq!(dest.pending.lock().unwrap().len(), 1);
    *dest.fault.lock().unwrap() = None;
    let error = plan.replay_device_graph(&mut []).unwrap_err();
    assert!(
        matches!(error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
        if placement_summary.contains("No session graph"))
    );
    assert!(dest.pending.lock().unwrap().is_empty());
    assert!(!plan.reset_device_graph().unwrap());
    let drains = dest.drains.load(Ordering::Relaxed);
    assert!(matches!(
        plan.try_capture_with_device_bindings(&[("x", &x)], &mut []),
        Ok(crate::DeviceGraphCaptureResult::NotCapturable(_))
    ));
    assert_eq!(dest.drains.load(Ordering::Relaxed), drains);
    assert_eq!(plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [-3.; 4]);
}

#[test]
fn async_transfer_teardown_drains_before_releasing_owners() {
    let (mut executor, source, dest) = transfer_fixture(&build_chain(&["Relu", "Neg"]));
    let input = Tensor::from_f32(&[4], &[3.; 4]).unwrap();
    *dest.fault.lock().unwrap() = Some(CopyFault::Wait);
    assert!(executor.run(&[("x", &input)]).is_err());
    assert_eq!(dest.drains.load(Ordering::Relaxed), 1);
    let source_frees = source.frees.load(Ordering::Relaxed);
    let target_frees = dest.inner.frees.load(Ordering::Relaxed);
    *dest.fault.lock().unwrap() = None;
    drop(executor);
    assert_eq!(dest.drains.load(Ordering::Relaxed), 2);
    assert!(dest.pending.lock().unwrap().is_empty());
    assert!(source.frees.load(Ordering::Relaxed) > source_frees);
    assert!(dest.inner.frees.load(Ordering::Relaxed) > target_frees);
}

#[test]
fn async_transfer_batch_keeps_earlier_copies_on_partial_submission() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let b = graph.outputs()[0];
    let a = graph.node(graph.value(b).producer().unwrap()).inputs()[0].unwrap();
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    graph.set_outputs(vec![sum]);
    let (mut executor, source, dest) = transfer_fixture(&graph);
    assert_eq!(executor.routing().unwrap().program.plan.transfers.len(), 2);
    let input = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    *dest.fault.lock().unwrap() = Some(CopyFault::SecondSubmission);
    let error = executor.run(&[("x", &input)]).unwrap_err();
    assert!(error.to_string().contains("event recording"), "{error}");
    assert_eq!(dest.waits.load(Ordering::Relaxed), 1);
    assert_eq!(dest.pending.lock().unwrap().len(), 2);
    assert_eq!(source.frees.load(Ordering::Relaxed), 0);
    assert_eq!(dest.inner.frees.load(Ordering::Relaxed), 0);
    assert_eq!(dest.drains.load(Ordering::Relaxed), 1);
    *dest.fault.lock().unwrap() = None;
    let result = executor.run(&[("x", &input)]).unwrap();
    assert_eq!(result[0].to_vec_f32(), [2., 0., 6., 0.]);
    // One recovery drain, then one Host visibility boundary for both inputs.
    assert_eq!(dest.drains.load(Ordering::Relaxed), 3);
    assert_eq!(dest.waits.load(Ordering::Relaxed), 3);
}

#[test]
fn async_transfer_only_the_submitting_provider_inherits_stream_order() {
    let private = || {
        let mut ep = AsyncAcceleratorEp::new(vec![], Arc::default());
        ep.inner.device = DeviceId::new(DeviceType::Cuda, 0);
        ep.inner.enable_candidate_recovery();
        Arc::new(ep)
    };
    let dest = private();
    let owner: Arc<dyn ExecutionProvider> = dest.clone();
    let other: Arc<dyn ExecutionProvider> = private();
    let cpu = cpu_slot(0).provider;
    let transfer = Transfer {
        value: ValueId(0),
        from_ep: EpId(0),
        to_ep: EpId(1),
        from: cpu.device_id(),
        to: owner.device_id(),
    };
    assert_eq!(owner.device_id(), other.device_id());
    for consumer in [&owner, &other] {
        let layout = BoundaryLayout::new(DataType::Uint8, vec![4]).unwrap();
        let mut source = ResidentValue::allocate(&layout, cpu.clone()).unwrap();
        cpu.copy_from_host(&[1, 2, 3, 4], source.buffer_mut())
            .unwrap();
        let mut values = RegionValues::default();
        values.start(2);
        values
            .insert(RegionSlot(0), RegionValue::Buffer(source))
            .unwrap();
        let mut recovery = TransferRecovery::default();
        let mut batch = TransferBatch::new(&mut values, &owner, &mut recovery);
        let target = ResidentValue::allocate(&layout, owner.clone()).unwrap();
        batch
            .submit(transfer, RegionSlot(0), RegionSlot(1), target, 4)
            .unwrap();
        let initial = dest.drains.load(Ordering::Relaxed);
        batch.before_consumer(consumer).unwrap();
        assert_eq!(
            dest.drains.load(Ordering::Relaxed) - initial,
            usize::from(!Arc::ptr_eq(consumer, &owner))
        );
        // A successful scoped consumer has synchronized its own provider.
        consumer.sync().unwrap();
        batch.completed();
        assert_eq!(dest.drains.load(Ordering::Relaxed), initial + 1);
        assert!(dest.pending.lock().unwrap().is_empty());
    }
}

#[test]
fn async_destination_waits_for_transfer_before_consumer_runs() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let waits = Arc::new(AtomicUsize::new(0));
    let providers = vec![
        async_accel_slot(0, vec!["Relu", "Neg"], Arc::clone(&waits)),
        cpu_slot(1),
    ];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let output = executor.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![-0.0, -2.0, -0.0, -4.0]);
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the CPU->accelerator copy fence must be awaited exactly once"
    );
}

#[test]
fn control_flow_and_sequence_fail_during_planning() {
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];

    let control_flow = build_chain(&["If"]);
    let error = plan(&control_flow, &providers, &OnnxLoadLimits::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("control flow"), "{error}");
    assert!(error.contains("If"), "{error}");

    let sequence = build_chain(&["SequenceEmpty"]);
    let error = plan(&sequence, &providers, &OnnxLoadLimits::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("structural container operator"), "{error}");
    assert!(error.contains("SequenceEmpty"), "{error}");
}

#[test]
fn mixed_region_uses_one_live_generation_and_rolls_back_only_the_rejected_build() {
    let audit = Arc::new(RegionAudit::default());
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device_sized.push("Abs");
    provider.audit = Some(audit.clone());
    let providers = vec![
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(provider),
        },
        cpu_slot(1),
    ];
    let limits = OnnxLoadLimits::default();
    let build = |op| {
        let graph = build_chain(&[op, "Neg"]);
        let plan = plan(&graph, &providers, &limits).unwrap();
        SessionPlan::build(
            plan,
            &graph,
            &weights(),
            &providers,
            &providers[0].provider,
            None,
            &limits,
        )
    };
    let mut live = build("Relu").unwrap();
    let original = audit.compiled.lock().unwrap()[0];
    assert_ne!(original.0, ExecutorInstanceId::UNSCOPED);
    assert_ne!(original.1.get(), 0);
    assert_eq!(
        original.0,
        live.native_regions().next().unwrap().instance_id()
    );
    // The only ports of this one-node region are supplied at invocation.
    assert_eq!(audit.allocations.load(Ordering::Relaxed), 0);
    let error = build("Abs")
        .err()
        .expect("scoped kernel chooses a dynamic output");
    assert!(matches!(
        error,
        SessionError::HeterogeneousExecutionUnsupported { .. }
    ));
    assert!(error.to_string().contains("DeviceWorkspace"), "{error}");
    let rejected = audit.compiled.lock().unwrap()[1];
    assert_ne!(rejected.0, original.0);
    assert_ne!(rejected.1, original.1);
    assert_eq!(*audit.drained.lock().unwrap(), [rejected]);
    for values in [[-1., 2., -3., 4.], [1., -3., 2., 5.]] {
        let x = Tensor::from_f32(&[4], &values).unwrap();
        let outputs = live.run(&[("x", &x)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), values.map(|x| -x.max(0.)));
    }
    assert_eq!(*audit.compiled.lock().unwrap(), [original, rejected]);
    drop(live);
    assert_eq!(*audit.drained.lock().unwrap(), [rejected, original]);
}
