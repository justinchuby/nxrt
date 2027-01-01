use super::*;

#[test]
fn aborted_transaction_cannot_publish_its_prepared_artifacts() {
    let ep = Arc::new(DeferredValidationEp::new());
    let (transaction, mut artifacts) = test_artifact_owner(ep.clone());
    drop(transaction);

    let error = artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .unwrap_err();
    assert!(error.to_string().contains("already retired this scope"));
    assert!(ep.artifact_finalization_cache.lock().unwrap().is_none());
}

#[test]
fn poisoned_or_cleanup_failed_build_cannot_commit_artifact_owner() {
    for panic in [true, false] {
        let ep = Arc::new(DeferredValidationEp::new());
        let (mut transaction, mut artifacts) = test_artifact_owner(ep.clone());
        if panic {
            ep.panic_artifact_inspection.store(true, Ordering::Relaxed);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    artifacts.finalize_if_needed(&Graph::new(), &[])
                }))
                .is_err()
            );
        } else {
            transaction.record_buffer_cleanup_error(EpError::KernelFailed(
                "injected staged buffer cleanup failure".into(),
            ));
            ep.fail_artifact_drain.store(true, Ordering::Relaxed);
        }
        let result: crate::RuntimeResult<_> = Ok(artifacts);
        let mut quarantined = false;
        let failure = match transaction.finish(
            result,
            |artifacts| artifacts,
            |_| {
                quarantined = true;
            },
        ) {
            Ok(_) => panic!("a failed build must not commit"),
            Err(failure) => failure,
        };
        if panic {
            assert!(failure.build.to_string().contains("panicked during build"));
            assert!(failure.rollback.is_none());
        } else {
            assert!(matches!(
                failure.build,
                crate::RuntimeError::ArtifactCommitCleanupFailed { .. }
            ));
            assert!(
                failure
                    .rollback
                    .unwrap()
                    .to_string()
                    .contains("injected artifact drain failure")
            );
        }
        assert_eq!(quarantined, !panic);
        assert_eq!(ep.artifact_drains.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn failed_buffer_cleanup_drain_quarantines_candidate_at_handoff_without_retry() {
    let ep = Arc::new(DeferredValidationEp::new());
    let (mut transaction, artifacts) = test_artifact_owner(ep.clone());
    ep.fail_artifact_drain.store(true, Ordering::Relaxed);
    assert!(!transaction.abort_for_buffer_cleanup());

    let mut quarantined = false;
    let result: crate::RuntimeResult<_> = Ok(artifacts);
    let failure = match transaction.finish(
        result,
        |artifacts| artifacts,
        |_| {
            quarantined = true;
        },
    ) {
        Ok(_) => panic!("a previously failed drain must reject handoff"),
        Err(failure) => failure,
    };
    assert!(matches!(
        failure.build,
        crate::RuntimeError::ArtifactCommitCleanupFailed { .. }
    ));
    assert!(quarantined);
    assert_eq!(ep.artifact_drains.load(Ordering::Relaxed), 1);
}

#[test]
fn route_residency_finalization_rejects_foreign_capability() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.route_boundary_required.store(true, Ordering::Relaxed);
    ep.return_foreign_artifact_finalization
        .store(true, Ordering::Relaxed);
    let (_transaction, mut artifacts) = test_artifact_owner(ep.clone());
    let executor = artifacts.scope().executor();

    let error = artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .expect_err("a provider cannot resolve another executor's route boundary");
    assert!(
        error
            .to_string()
            .contains("provider artifact report mismatch")
            && error
                .to_string()
                .contains(&format!("executor {}", executor.get())),
        "unexpected foreign-owner diagnostic: {error}"
    );
}

#[test]
fn executor_build_rejects_foreign_provider_device_before_compilation() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.return_foreign_config_device
        .store(true, Ordering::Relaxed);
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

    let error = match crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("a foreign-device artifact template must fail before compilation"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("configuration for device")
            && error.to_string().contains("authoritative device"),
        "unexpected foreign-device diagnostic: {error}"
    );
    assert_eq!(ep.executions.load(Ordering::Relaxed), 0);
    assert!(ep.artifact_finalization_cache.lock().unwrap().is_none());
}

#[test]
fn disabled_artifact_config_rejects_required_finalization_without_publication() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.return_foreign_artifact_finalization
        .store(true, Ordering::Relaxed);
    let (_transaction, mut artifacts) = test_artifact_owner(ep.clone());
    assert_eq!(
        artifacts.scope().route_residency(),
        ExecutorRouteResidencyConfig::Disabled
    );

    let error = artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .expect_err("Disabled cannot accept a Required finalization");
    assert!(
        error
            .to_string()
            .contains("provider artifact report mismatch"),
        "unexpected Disabled/Required diagnostic: {error}"
    );
    assert_eq!(ep.route_boundary_calls.load(Ordering::Relaxed), 0);
    assert!(ep.route_lifecycle_events.lock().unwrap().is_empty());
}

#[test]
fn stale_finalization_epoch_replay_fails_closed() {
    let ep = Arc::new(DeferredValidationEp::new());
    ep.route_boundary_required.store(true, Ordering::Relaxed);
    let (_transaction, mut artifacts) = test_artifact_owner(ep.clone());
    artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .expect("initial exact-generation finalization");

    artifacts.advance_to(ExecutorArtifactReadinessEpoch::new(1));
    ep.replay_artifact_finalization
        .store(true, Ordering::Relaxed);
    let error = artifacts
        .finalize_if_needed(&Graph::new(), &[])
        .expect_err("a finalization from the previous epoch cannot be replayed");
    assert!(
        error
            .to_string()
            .contains("provider artifact report mismatch")
            && error.to_string().contains("epoch 0")
            && error.to_string().contains("epoch 1"),
        "unexpected stale-epoch diagnostic: {error}"
    );
    assert_eq!(ep.route_boundary_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn readiness_exhaustion_rejects_before_kernel_publication_and_stays_exhausted() {
    let ep = Arc::new(CpuExecutionProvider::new().unwrap());
    let (_transaction, mut artifacts) = test_artifact_owner(ep.clone());
    let mut cache = KernelCache::default();
    artifacts.advance_to(ExecutorArtifactReadinessEpoch::new(u64::MAX));
    let node = Node::new(NodeId(0), "Relu", vec![Some(ValueId(0))], vec![ValueId(1)]);

    for _ in 0..2 {
        let error = match cache.get_or_create(
            NodeId(0),
            &node,
            &[vec![1]],
            &[DataType::Float32],
            &[false],
            &[None],
            17,
            KernelShapeFacts::default(),
            &mut artifacts,
            ep.as_ref(),
            None,
            None,
            None,
        ) {
            Ok(_) => panic!("readiness exhaustion must fail closed"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("readiness epoch space exhausted"),
            "unexpected exhaustion diagnostic: {error}"
        );
        assert_eq!(
            cache.stats().entries,
            0,
            "an exhausted epoch must not publish a kernel"
        );
    }
}

#[test]
fn routed_strings_leave_numeric_outputs_bound_and_reject_incomplete_plans() {
    const COUNT: usize = 32;
    let mut graph = Graph::new();
    graph.set_opset_import("", 24);
    let text = graph.create_named_value("text", DataType::String, static_shape([1]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    graph.set_inputs(vec![text, x]);
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));
    let mut output_ids = vec![y; COUNT];
    output_ids[1] = text;
    output_ids[COUNT - 1] = text;
    graph.set_outputs(output_ids);
    let mut regions = [build_main_exec(graph)];
    let lanes = RegionWorkspaces::plan(&regions);
    let mut ports = [regions[0]
        .allocate_device_output_binding("y".into(), DataType::Float32, vec![1], vec![1])
        .unwrap()];
    let sentinel = Tensor::from_f32(&[1], &[17.]).unwrap();
    ports[0].write_bytes(0, sentinel.as_bytes()).unwrap();
    let mut run = |word: &str, slots: &[usize], ports: &mut [DeviceIoBinding]| {
        let input = Tensor::from_f32(&[1], &[4.]).unwrap();
        let text = Tensor::from_strings(vec![1], vec![word.to_owned()]).unwrap();
        let feeds = [
            ("x", RegionFeed::Tensor(&input)),
            ("text", RegionFeed::Tensor(&text)),
        ];
        let region = lanes.activate(&mut regions, 0).unwrap();
        // SAFETY: no interior buffers are borrowed.
        RegionOutputs::routed(COUNT, slots, |outputs| unsafe {
            region.run(&feeds, &[], &[], ports, &mut [], &mut [], outputs)
        })
    };
    let slots = [1, COUNT - 1];
    for invalid in [&[0, COUNT - 1][..], &[1], &[1, COUNT - 1, COUNT]] {
        let err = run("bad", invalid, &mut ports).unwrap_err();
        assert!(err.to_string().contains("output"), "{err}");
        assert_eq!(ports[0].read_bytes().unwrap(), sentinel.as_bytes());
    }
    let err = run("missing", &slots, &mut []).unwrap_err();
    assert!(err.to_string().contains("unbound output"), "{err}");
    for word in ["first", "second"] {
        let outputs = run(word, &slots, &mut ports).unwrap();
        assert_eq!(outputs.len(), slots.len());
        for output in outputs {
            assert_eq!(output.as_strings().unwrap(), [word]);
        }
        assert_eq!(
            ports[0].read_bytes().unwrap(),
            Tensor::from_f32(&[1], &[-4.]).unwrap().as_bytes()
        );
    }
}

#[test]
fn routed_bound_publication_needs_no_output_list() {
    for with_text in [false, true] {
        check_routed_allocations(with_text);
    }
}

#[test]
fn incomplete_capture_declines_before_opening_a_submission() {
    let (mut exec, ep, mut ports) = deferred_validation_bound_fixture();
    let generation = ep.next_validation_generation.load(Ordering::Relaxed);
    let syncs = ep.sync_calls.load(Ordering::Relaxed);
    let DeviceGraphCaptureResult::NotCapturable(report) = exec
        .try_capture_with_device_bindings(&[], &mut ports[..1])
        .unwrap()
    else {
        panic!("capture requires a persistent output");
    };
    assert!(
        report.to_string().contains("every graph output"),
        "{report}"
    );
    assert_eq!(
        ep.next_validation_generation.load(Ordering::Relaxed),
        generation
    );
    assert_eq!(ep.sync_calls.load(Ordering::Relaxed), syncs);
    assert_eq!(ep.executions.load(Ordering::Relaxed), 0);
    assert!(ports[0].device_validation_token().is_none());

    ep.fail_next.store(false, Ordering::Relaxed);
    let input = Tensor::from_f32(&[2], &[4., 5.]).unwrap();
    ports[0].write_bytes(0, input.as_bytes()).unwrap();
    exec.run_with_device_bindings(&[], &mut ports).unwrap();
    assert_eq!(ports[1].read_bytes().unwrap(), input.as_bytes());
}

#[test]
fn invalid_feeds_leave_bound_recipients_and_device_queue_untouched() {
    for projected in [false, true] {
        let (mut exec, ep, mut ports) = deferred_validation_bound_fixture();
        ep.fail_next.store(false, Ordering::Relaxed);
        let output = &mut ports[1];
        let sentinel = Tensor::from_f32(&[2], &[-1., -2.]).unwrap();
        output.write_bytes(0, sentinel.as_bytes()).unwrap();
        let generation = ep.next_validation_generation.load(Ordering::Relaxed);
        let syncs = ep.sync_calls.load(Ordering::Relaxed);
        let run = |exec: &mut Executor, output: &mut DeviceIoBinding, input: Option<&Tensor>| {
            if projected {
                let mut region = [RegionBinding::new(output, None, Some("output".into())).unwrap()];
                let feed = input.map(|x| ("input", RegionFeed::Tensor(x)));
                listed_region_outputs(exec, feed.as_slice(), &[], &mut [], &mut region, &mut [])
            } else {
                let feed = input.map(|x| ("input", x));
                exec.run_with_device_bindings(feed.as_slice(), std::slice::from_mut(output))
            }
        };
        let wrong = Tensor::from_f32(&[1], &[3.]).unwrap();
        for input in [None, Some(&wrong)] {
            let error = run(&mut exec, output, input).unwrap_err();
            assert!(error.to_string().contains("input"), "{error}");
            assert_eq!(ep.executions.load(Ordering::Relaxed), 0);
            assert_eq!(
                ep.next_validation_generation.load(Ordering::Relaxed),
                generation
            );
            assert_eq!(ep.sync_calls.load(Ordering::Relaxed), syncs);
            assert!(output.device_validation_token().is_none());
        }
        assert_eq!(output.read_bytes().unwrap(), sentinel.as_bytes());
        let x = Tensor::from_f32(&[2], &[3., 7.]).unwrap();
        assert!(matches!(
            run(&mut exec, output, Some(&x)).unwrap().as_slice(),
            [None]
        ));
        assert_eq!(output.read_bytes().unwrap(), x.as_bytes());
        assert_eq!(ep.executions.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn bound_region_checks_destinations_before_launch_and_waits_for_validation() {
    let (executor, ep, mut ports) = deferred_validation_bound_fixture();
    let mut regions = [executor];
    let lanes = RegionWorkspaces::plan(&regions);
    let mut run = |count, supplied| {
        let region = lanes.activate(&mut regions, 0).unwrap();
        // SAFETY: no interior buffer is borrowed.
        RegionOutputs::routed(count, &[], |outputs| unsafe {
            region.run(
                &[],
                &[],
                &[],
                &mut ports[..supplied],
                &mut [],
                &mut [],
                outputs,
            )
        })
    };
    assert!(run(2, 2).unwrap_err().to_string().contains("output count"));
    assert!(
        run(1, 1)
            .unwrap_err()
            .to_string()
            .contains("unbound output")
    );
    assert_eq!(ep.executions.load(Ordering::Relaxed), 0);
    assert_eq!(ep.validation_consume_attempts.load(Ordering::Relaxed), 0);
    let failure = run(1, 2).unwrap_err();
    assert!(failure.to_string().contains("flags=0x40"), "{failure}");
    assert!(ep.validation_state.lock().unwrap().active.is_none());
    run(1, 2).unwrap();
    assert_eq!(ep.validation_consume_attempts.load(Ordering::Relaxed), 2);
    assert_eq!(
        ports[1].read_bytes().unwrap(),
        Tensor::from_f32(&[2], &[3., 7.]).unwrap().as_bytes()
    );
}

#[test]
fn independent_region_inside_kernel_owns_validation() {
    let mut provider = DeferredValidationEp::new();
    provider.fail_next.store(false, Ordering::Relaxed);
    provider.independent_region = Some(|| {
        let (mut inner, ep, mut bindings) = deferred_validation_bound_fixture();
        let error = listed_region_outputs(&mut inner, &[], &[], &mut bindings, &mut [], &mut [])
            .expect_err("an independent executor must consume its own device error");
        assert!(
            error
                .to_string()
                .contains("device validation failed (flags=0x40)"),
            "{error}"
        );
        assert_eq!(ep.validation_consume_attempts.load(Ordering::Relaxed), 1);
        assert!(ep.validation_state.lock().unwrap().active.is_none());
    });
    let ep = Arc::new(provider);
    let (mut outer, _) = deferred_validation_bound_fixture_for_provider(ep.clone());
    let input = Tensor::from_f32(&[2], &[3., 7.]).unwrap();
    let outputs = outer
        .run_host_inputs(&[("input", input.borrow_host().unwrap())])
        .unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [3., 7.]);
    assert_eq!(ep.validation_consume_attempts.load(Ordering::Relaxed), 1);
    assert!(ep.validation_state.lock().unwrap().active.is_none());
}
