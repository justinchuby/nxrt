use super::*;

#[test]
fn invalid_region_buffers_reject_before_launch_and_do_not_pin_the_port() {
    let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();
    ep.fail_next.store(false, Ordering::Relaxed);
    let mut storage = ep.allocate(8, 64).unwrap();
    for (slot, shape, error) in [(1, [2], "out of range"), (0, [3], "needs 12 bytes")] {
        let output = RegionBuffer::Output {
            slot,
            dtype: DataType::Float32,
            shape: &shape,
            buffer: &mut storage,
        };
        let failure = listed_region_outputs(
            &mut executor,
            &[],
            &[],
            &mut bindings[..1],
            &mut [],
            &mut [output],
        )
        .unwrap_err();
        assert!(failure.to_string().contains(error), "{failure}");
        assert!(ep.validation_state.lock().unwrap().active.is_none());
    }
    let output = RegionBuffer::Output {
        slot: 0,
        dtype: DataType::Float32,
        shape: &[2],
        buffer: &mut storage,
    };
    let duplicate = listed_region_outputs(
        &mut executor,
        &[],
        &[],
        &mut bindings,
        &mut [],
        &mut [output],
    )
    .unwrap_err();
    assert!(
        duplicate
            .to_string()
            .contains("duplicate device output binding"),
        "{duplicate}"
    );
    assert_eq!(ep.executions.load(Ordering::Relaxed), 0);
    let result =
        listed_region_outputs(&mut executor, &[], &[], &mut bindings, &mut [], &mut []).unwrap();
    assert!(matches!(result.as_slice(), [None]));
    assert_eq!(ep.executions.load(Ordering::Relaxed), 1);
    ep.deallocate(storage).unwrap();
}

#[test]
fn region_buffer_validation_is_consumed_without_a_public_output_recipient() {
    let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();
    let mut storage = ep.allocate(8, 64).unwrap();
    let mut run = || {
        let output = RegionBuffer::Output {
            slot: 0,
            dtype: DataType::Float32,
            shape: &[2],
            buffer: &mut storage,
        };
        listed_region_outputs(
            &mut executor,
            &[],
            &[],
            &mut bindings[..1],
            &mut [],
            &mut [output],
        )
    };
    let error = run().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("device validation failed (flags=0x40)"),
        "{error}"
    );
    assert!(ep.validation_state.lock().unwrap().active.is_none());
    assert!(matches!(run().unwrap().as_slice(), [None]));
    assert_eq!(ep.validation_consume_attempts.load(Ordering::Relaxed), 2);
    assert_eq!(executor.port_storage.outputs.len(), 1);
    assert!(
        executor
            .port_storage
            .outputs
            .values()
            .all(|value| value.ptr == 0 && value.backing_source.is_none())
    );
    let mut bytes = [0; 8];
    ep.copy_to_host(&storage, &mut bytes).unwrap();
    assert_eq!(
        &bytes,
        Tensor::from_f32(&[2], &[3., 7.]).unwrap().as_bytes()
    );
    ep.deallocate(storage).unwrap();
}

#[test]
fn scoped_region_validates_before_temporary_bindings_disappear() {
    for host_loan in [false, true] {
        let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();
        let input = Tensor::from_f32(&[2], &[3., 7.]).unwrap();
        let loans = [("input", input.borrow_host().unwrap())];
        let mut run = || {
            if host_loan {
                listed_region_outputs(
                    &mut executor,
                    &[],
                    &loans,
                    &mut bindings[1..],
                    &mut [],
                    &mut [],
                )
            } else {
                listed_region_outputs(&mut executor, &[], &[], &mut bindings, &mut [], &mut [])
            }
        };
        // No later binding read exists to discover the injected failure.
        let error = run().expect_err("the region must report its own validation failure");
        assert!(
            error
                .to_string()
                .contains("device validation failed (flags=0x40)"),
            "{error}"
        );
        assert!(ep.validation_state.lock().unwrap().active.is_none());
        assert_eq!(ep.synchronized_executions.load(Ordering::Relaxed), 1);
        let outputs = run().expect("a new region can retry after validation retires");
        assert!(matches!(outputs.as_slice(), [None]));
        assert!(ep.validation_state.lock().unwrap().active.is_none());
        assert_eq!(ep.synchronized_executions.load(Ordering::Relaxed), 2);
        assert_eq!(ep.validation_consume_attempts.load(Ordering::Relaxed), 2);
    }
}

#[test]
fn deferred_device_validation_is_request_local_and_checked_after_sync() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "DeferredValidation",
        vec![Some(input)],
        vec![output],
    ));
    graph.add_output(output);

    let ep = Arc::new(DeferredValidationEp::new());
    let resets = Arc::clone(&ep.resets);
    let executions = Arc::clone(&ep.executions);
    let synchronized = Arc::clone(&ep.synchronized_executions);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_f32(&[2], &[3.0, 7.0]).unwrap();

    let first = executor.run(&[("input", &input)]).unwrap_err();
    assert!(
        first
            .to_string()
            .contains("device validation failed (flags=0x40)"),
        "the run that set the deferred latch must fail after synchronization: {first}"
    );

    let second = executor
        .run(&[("input", &input)])
        .expect("the prior run's validation latch must not poison a healthy request");
    assert_eq!(second[0].to_vec_f32(), vec![3.0, 7.0]);
    assert_eq!(executions.load(Ordering::Relaxed), 2);
    assert_eq!(
        synchronized.load(Ordering::Relaxed),
        executions.load(Ordering::Relaxed),
        "validation must be checked only after the request synchronization boundary"
    );
    assert_eq!(
        resets.load(Ordering::Relaxed),
        4,
        "each request must reset the latch before execution and after checking it"
    );
}

#[test]
fn unconsumed_bound_failure_rejects_later_success_or_failure_without_erasure() {
    for second_would_fail in [false, true] {
        let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();

        executor
            .run_with_device_bindings(&[], &mut bindings)
            .expect("bound run A submits asynchronously");
        assert_eq!(ep.executions.load(Ordering::Relaxed), 1);

        ep.fail_next.store(second_would_fail, Ordering::Relaxed);
        let second = executor
            .run_with_device_bindings(&[], &mut bindings)
            .expect_err("run B must be rejected until run A is consumed");
        assert!(
            second
                .to_string()
                .contains("previous deferred device validation is still pending"),
            "unexpected run-B refusal: {second}"
        );
        assert_eq!(
            ep.executions.load(Ordering::Relaxed),
            1,
            "rejected run B must not execute, regardless of whether it would succeed or fail"
        );

        let first = bindings[1].read_bytes_range(0, 4).unwrap_err();
        assert!(
            first
                .to_string()
                .contains("device validation failed (flags=0x40)"),
            "run A's sticky failure must remain observable after run B: {first}"
        );
        assert!(ep.validation_state.lock().unwrap().active.is_none());
    }
}

#[test]
fn foreign_binding_executor_drop_and_reset_cannot_consume_owned_validation() {
    #[derive(Clone, Copy, Debug)]
    enum ForeignAction {
        BindingDrop,
        ExecutorDrop,
        GraphReset,
    }

    for action in [
        ForeignAction::BindingDrop,
        ForeignAction::ExecutorDrop,
        ForeignAction::GraphReset,
    ] {
        let ep = Arc::new(DeferredValidationEp::new());
        let (mut owner, mut owner_bindings) =
            deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
        let (foreign, mut foreign_bindings) =
            deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
        assert_ne!(
            owner.validation_registration.as_ref().unwrap().owner(),
            foreign.validation_registration.as_ref().unwrap().owner()
        );

        owner
            .run_with_device_bindings(&[], &mut owner_bindings)
            .expect("the owner submits one deferred failing generation");
        assert_eq!(
            ep.executions.load(Ordering::Relaxed),
            1,
            "{action:?}: positive control must execute the owner's failing kernel"
        );
        let active = ep
            .validation_state
            .lock()
            .unwrap()
            .active
            .expect("the owner's validation token must remain pending");
        assert_eq!(
            active.owner(),
            owner.validation_registration.as_ref().unwrap().owner()
        );

        let sync_before = ep.sync_calls.load(Ordering::Relaxed);
        let mut foreign = Some(foreign);
        match action {
            ForeignAction::BindingDrop => {
                drop(foreign_bindings.remove(1));
            }
            ForeignAction::ExecutorDrop => {
                drop(foreign.take());
            }
            ForeignAction::GraphReset => {
                assert!(!foreign.as_mut().unwrap().reset_device_graph().unwrap());
            }
        }
        assert!(
            ep.sync_calls.load(Ordering::Relaxed) > sync_before,
            "{action:?}: positive control must prove the foreign teardown/reset synchronized"
        );
        assert_eq!(
            ep.validation_consume_attempts.load(Ordering::Relaxed),
            0,
            "{action:?}: a foreign owner must not even attempt to consume the active token"
        );
        assert_eq!(
            ep.validation_state
                .lock()
                .unwrap()
                .active
                .expect("foreign action must preserve the owner's token"),
            active
        );

        let error = owner_bindings[1].read_bytes_range(0, 4).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("device validation failed (flags=0x40)"),
            "{action:?}: the submitting owner's unseen failure must remain observable: {error}"
        );
        assert_eq!(
            ep.validation_consume_attempts.load(Ordering::Relaxed),
            1,
            "{action:?}: only the submitting binding may consume the token"
        );
        assert!(ep.validation_state.lock().unwrap().active.is_none());
    }
}

#[test]
fn refused_executor_unregister_keeps_only_the_pending_owner_alive() {
    let ep = Arc::new(DeferredValidationEp::new());
    let provider = Arc::downgrade(&ep);
    let (mut executor, bindings) = deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
    // Hold an unresolved generation in the EP even though the executor
    // has no submission receipt to consume during cleanup.
    let token = ep
        .begin_device_validation(executor.validation_registration.as_ref().unwrap())
        .unwrap();
    let err = executor.release_owned_resources().unwrap_err();
    assert!(err.to_string().contains("still pending"), "{err}");
    drop(executor);
    drop(bindings);
    {
        let state = ep.validation_state.lock().unwrap();
        assert_eq!(state.owners.len(), 1);
        assert_eq!(state.active, Some(token));
    }
    drop(ep);
    assert!(
        provider.upgrade().is_some(),
        "an unresolved registration still requires the provider"
    );
}

#[test]
fn completed_binding_receipt_survives_more_than_64_later_owner_submissions() {
    const LATER_SUBMISSIONS: usize = 96;

    let ep = Arc::new(DeferredValidationEp::new());
    let (mut first, mut first_bindings) =
        deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
    first
        .run_with_device_bindings(&[], &mut first_bindings)
        .expect("first owner submits one deferred failure");
    assert_eq!(
        first.check_device_capture_error().unwrap(),
        0x40,
        "the executor receipt must complete the shared submission while the binding stays unread"
    );

    ep.fail_next.store(false, Ordering::Relaxed);
    for submission in 0..LATER_SUBMISSIONS {
        let (mut sibling, mut sibling_bindings) =
            deferred_validation_bound_fixture_for_provider(Arc::clone(&ep));
        sibling
            .run_with_device_bindings(&[], &mut sibling_bindings)
            .unwrap_or_else(|error| panic!("later submission {submission} failed: {error}"));
        sibling_bindings[1]
            .read_bytes_range(0, 4)
            .unwrap_or_else(|error| panic!("later receipt {submission} failed: {error}"));
        drop(sibling_bindings);
        drop(sibling);
    }

    assert_eq!(
        ep.validation_state.lock().unwrap().owners.len(),
        3,
        "all 96 sibling executor/binding registrations must retire without leaking"
    );
    for observation in 1..=2 {
        let error = first_bindings[1].read_bytes_range(0, 4).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("device validation failed (flags=0x40)"),
            "old receipt observation {observation} was overwritten after {LATER_SUBMISSIONS} \
             later submissions: {error}"
        );
    }

    drop(first_bindings);
    drop(first);
    assert_eq!(
        ep.validation_state.lock().unwrap().owners.len(),
        0,
        "final owner teardown must retire every setup-time validation slot"
    );
    eprintln!(
        "validation-lifetime old_receipt_observations=2 later_submissions={LATER_SUBMISSIONS} \
         leaked_owner_slots=0"
    );
}

#[test]
fn stale_generation_cannot_consume_or_clear_current_submission() {
    let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .expect("first submission");
    let stale = bindings[1]
        .device_validation_token()
        .expect("first binding token");
    assert_eq!(executor.check_device_capture_error().unwrap(), 0x40);

    ep.fail_next.store(true, Ordering::Relaxed);
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .expect("second submission");
    let current = bindings[1]
        .device_validation_token()
        .expect("second binding token");
    assert_ne!(stale.generation(), current.generation());
    let error = ep
        .consume_device_validation_error(bindings[1].validation_registration(), stale)
        .expect_err("stale generation must fail closed");
    assert!(
        error.to_string().contains("cannot consume active"),
        "stale token must be rejected without touching the active generation: {error}"
    );
    assert_eq!(
        ep.validation_state.lock().unwrap().active,
        Some(nxrt_ep_api::DeviceValidationToken::new(
            executor.validation_registration.as_ref().unwrap().owner(),
            current.generation()
        )),
        "stale consume must not clear or replace the current active submission"
    );
    let current_error = bindings[1].read_bytes_range(0, 4).unwrap_err();
    assert!(
        current_error
            .to_string()
            .contains("device validation failed (flags=0x40)")
    );
}

#[test]
fn panicking_bound_run_consumes_deferred_validation_before_reuse() {
    let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();
    ep.panic_next.store(true, Ordering::Relaxed);

    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = executor.run_with_device_bindings(&[], &mut bindings);
    }));
    assert!(panic.is_err());
    assert!(
        ep.validation_state.lock().unwrap().active.is_none(),
        "the unwind guard must consume the pending generation"
    );
    assert_eq!(
        ep.validation_latch.load(Ordering::Acquire),
        0,
        "the failing latch must be cleared only after it was observed during unwind"
    );

    ep.fail_next.store(false, Ordering::Relaxed);
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .expect("the executor must remain reusable after panic cleanup");
    bindings[1]
        .read_bytes_range(0, 4)
        .expect("the healthy follow-up run must consume cleanly");
}

#[test]
fn a_panicking_unwind_fence_leaves_validation_for_explicit_recovery() {
    let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();
    ep.panic_next.store(true, Ordering::Relaxed);
    ep.panic_workspace_sync.store(true, Ordering::Relaxed);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = executor.run_with_device_bindings(&[], &mut bindings);
    }))
    .unwrap_err();
    assert_eq!(
        panic.downcast_ref::<&str>().copied(),
        Some("forced deferred validation kernel panic")
    );
    assert!(ep.validation_state.lock().unwrap().active.is_some());
    let error = executor.finish_pending_device_validation().unwrap_err();
    assert!(error.to_string().contains("flags=0x40"), "{error}");
    assert!(ep.validation_state.lock().unwrap().active.is_none());
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    bindings[1].read_bytes_range(0, 4).unwrap();
}

#[test]
fn foreign_ports_cannot_begin_validation_or_retire_an_installed_graph() {
    let (mut executor, ep, mut own) = deferred_validation_bound_fixture();
    let (_other, _, mut foreign) = deferred_validation_bound_fixture();
    let token =
        nxrt_ep_api::DeviceGraphToken::new(executor.graph_owner, DeviceGraphSlot::Primary, 7);
    executor.capture.device_graph = Some(DeviceGraphRegistration::new(&executor.ep, token));
    let generation = ep.next_validation_generation.load(Ordering::Relaxed);
    for i in 0..own.len() {
        std::mem::swap(&mut own[i], &mut foreign[i]);
        let check = |error: RuntimeError| {
            assert!(error.to_string().contains("allocation domain"), "{error}");
        };
        check(
            executor
                .run_with_device_bindings(&[], &mut own)
                .err()
                .unwrap(),
        );
        check(
            executor
                .try_capture_with_device_bindings(&[], &mut own)
                .err()
                .unwrap(),
        );
        check(executor.replay_device_graph(&mut own).err().unwrap());
        std::mem::swap(&mut own[i], &mut foreign[i]);
        assert_eq!(executor.capture.device_graph_token(), Some(token));
        assert_eq!(ep.graph_reset_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            ep.next_validation_generation.load(Ordering::Relaxed),
            generation
        );
    }
    assert!(executor.reset_device_graph().unwrap());

    // Separate executors can reuse bindings from the same provider.
    let (_sibling, mut shared) = deferred_validation_bound_fixture_for_provider(ep.clone());
    ep.fail_next.store(false, Ordering::Relaxed);
    executor.run_with_device_bindings(&[], &mut shared).unwrap();
    shared[1].read_bytes().unwrap();
    assert_eq!(ep.executions.load(Ordering::Relaxed), 1);
}

#[test]
fn dropping_shared_ports_retires_every_capture_before_releasing_the_backing() {
    let (executor, ep, mut bindings) = deferred_validation_bound_fixture();
    let tokens = [
        DeviceGraphToken::new(executor.graph_owner, DeviceGraphSlot::Primary, 1),
        DeviceGraphToken::new(executor.graph_owner, DeviceGraphSlot::Verify, 1),
        DeviceGraphToken::new(DeviceGraphOwner::new(), DeviceGraphSlot::Primary, 1),
    ];
    for token in tokens {
        let registration = DeviceGraphRegistration::new(&executor.ep, token);
        for binding in &mut bindings {
            // SAFETY: the mock registers this generation against both addresses.
            unsafe { binding.register_device_graph(&registration) };
        }
    }
    let releases = ep.binding_releases.load(Ordering::Relaxed);
    drop(bindings.pop().unwrap());
    assert_eq!(*ep.retired_graphs.lock().unwrap(), tokens);
    assert_eq!(ep.binding_releases.load(Ordering::Relaxed), releases + 1);
    drop(bindings);
    assert_eq!(*ep.retired_graphs.lock().unwrap(), tokens);
    assert_eq!(ep.binding_releases.load(Ordering::Relaxed), releases + 2);
}

#[test]
fn concurrent_binding_drops_share_a_single_graph_retirement() {
    let (executor, ep, mut bindings) = deferred_validation_bound_fixture();
    let token = DeviceGraphToken::new(executor.graph_owner, DeviceGraphSlot::Primary, 1);
    let registration = DeviceGraphRegistration::new(&executor.ep, token);
    for binding in &mut bindings {
        // SAFETY: both addresses are owned by this mock provider and recorded together.
        unsafe { binding.register_device_graph(&registration) };
    }
    let releases = ep.binding_releases.load(Ordering::Relaxed);
    let start = std::sync::Barrier::new(bindings.len());
    std::thread::scope(|scope| {
        for binding in bindings {
            let start = &start;
            scope.spawn(move || {
                start.wait();
                drop(binding);
            });
        }
    });
    assert_eq!(*ep.retired_graphs.lock().unwrap(), [token]);
    assert_eq!(ep.binding_releases.load(Ordering::Relaxed), releases + 2);
}

#[test]
fn failed_binding_retirement_quarantines_storage_and_keeps_tokens_retryable() {
    let (executor, ep, mut bindings) = deferred_validation_bound_fixture();
    let tokens = [DeviceGraphSlot::Primary, DeviceGraphSlot::Verify]
        .map(|slot| DeviceGraphToken::new(executor.graph_owner, slot, 1));
    for token in tokens {
        let registration = DeviceGraphRegistration::new(&executor.ep, token);
        for binding in &mut bindings {
            // SAFETY: each mock graph uses both of these allocations.
            unsafe { binding.register_device_graph(&registration) };
        }
    }
    let releases = ep.binding_releases.load(Ordering::Relaxed);
    ep.graph_reset_failure.store(true, Ordering::Relaxed);
    drop(bindings.pop().unwrap());
    assert_eq!(*ep.retired_graphs.lock().unwrap(), tokens);
    assert_eq!(ep.binding_releases.load(Ordering::Relaxed), releases);

    ep.graph_reset_failure.store(false, Ordering::Relaxed);
    drop(bindings);
    assert_eq!(*ep.retired_graphs.lock().unwrap(), tokens.repeat(2));
    assert_eq!(ep.binding_releases.load(Ordering::Relaxed), releases + 1);
}

#[test]
fn resetting_one_registration_does_not_retire_a_sibling_or_replacement() {
    let (mut executor, ep, mut bindings) = deferred_validation_bound_fixture();
    let token = |owner, slot, generation| DeviceGraphToken::new(owner, slot, generation);
    let original = token(executor.graph_owner, DeviceGraphSlot::Primary, 1);
    let next = token(executor.graph_owner, DeviceGraphSlot::Primary, 2);
    let (mut sibling, _ports) = deferred_validation_bound_fixture_for_provider(ep.clone());
    let verify = token(sibling.graph_owner, DeviceGraphSlot::Verify, 1);
    for generation in [original, verify, next] {
        let installation = DeviceGraphRegistration::new(&executor.ep, generation);
        // SAFETY: both mock executors record the same input allocation.
        unsafe { bindings[0].register_device_graph(&installation) };
        if generation == verify {
            sibling.capture.device_graph = Some(installation);
        } else {
            executor.capture.device_graph = Some(installation);
        }
        if generation == original {
            assert!(executor.reset_device_graph().unwrap());
        }
    }
    assert_eq!(*ep.retired_graphs.lock().unwrap(), [original]);
    drop(bindings);
    assert_eq!(*ep.retired_graphs.lock().unwrap(), [original, verify, next]);
    assert!(!executor.reset_device_graph().unwrap());
    assert!(!sibling.reset_device_graph().unwrap());
    assert_eq!(ep.graph_reset_calls.load(Ordering::Relaxed), 3);
}

#[test]
fn failed_variant_retirement_cannot_publish_or_bypass_retry() {
    let (mut executor, ep, _bindings) = deferred_validation_bound_fixture();
    let token =
        nxrt_ep_api::DeviceGraphToken::new(executor.graph_owner, DeviceGraphSlot::Primary, 7);
    let recording = DeviceGraphRegistration::new(&executor.ep, token);
    let node = executor.graph.node(NodeId(0));
    let facts = KernelShapeFacts::default();
    let mut cache = KernelCache::default();
    let compile =
        |cache: &mut KernelCache, artifacts: &mut CompiledProviderArtifacts, width, recording| {
            cache
                .get_or_create(
                    NodeId(0),
                    node,
                    &[vec![width]],
                    &[DataType::Float32],
                    &[false],
                    &[None],
                    17,
                    facts,
                    artifacts,
                    ep.as_ref(),
                    recording,
                    None,
                    None,
                )
                .map(|(_, key)| key)
        };
    let artifacts = &mut executor.provider_artifacts;
    let cap = variants_per_node();
    let variants: Vec<_> = (1..=cap)
        .map(|width| compile(&mut cache, artifacts, width, None).unwrap())
        .collect();
    // Refresh the oldest binding to exercise LRU selection on retry.
    assert!(
        cache
            .get_prebound(&variants[0], &[vec![1]], facts)
            .is_some()
    );
    let before = cache.stats();
    let next = artifacts.checked_next_epoch().unwrap();
    let new_key = KernelKey::new(0, vec![vec![cap + 1]], facts);
    ep.graph_reset_failure.store(true, Ordering::Relaxed);
    for attempt in 1..=2 {
        let err = compile(&mut cache, artifacts, cap + 1, Some(&recording)).unwrap_err();
        assert!(
            err.to_string()
                .contains("forced device graph reset failure"),
            "{err}"
        );
        assert_eq!(ep.graph_reset_calls.load(Ordering::Relaxed), attempt);
        assert_eq!(cache.stats(), before);
        assert_eq!(artifacts.checked_next_epoch().unwrap(), next);
        assert!(!cache.entries.contains_key(&new_key));
        assert!(variants.iter().all(|key| cache.entries.contains_key(key)));
    }
    ep.graph_reset_failure.store(false, Ordering::Relaxed);
    assert_eq!(
        compile(&mut cache, artifacts, cap + 1, Some(&recording)).unwrap(),
        new_key
    );
    assert_eq!(ep.graph_reset_calls.load(Ordering::Relaxed), 3);
    assert_eq!(cache.stats().entries, cap);
    assert_eq!(cache.stats().misses, before.misses + 1);
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(
        artifacts.checked_next_epoch().unwrap().get(),
        next.get() + 1
    );
    assert!(!cache.entries.contains_key(&variants[usize::from(cap > 1)]));
    assert!(
        cache
            .get_prebound(&new_key, &[vec![cap + 1]], facts)
            .is_some()
    );
}
