use super::*;

#[test]
fn native_slot_state_and_capacity_are_committed_before_terminal_replies() {
    let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-engine");
    let mut engine = Engine::from_dir(
        &model,
        nxrt_engine::EngineConfig {
            decode_backend: nxrt_engine::EngineDecodeBackend::Native,
            native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
    .unwrap();
    let slot = crate::slots::NativeSlot::from_engine(&engine).unwrap();
    let capacity = Arc::new(Semaphore::new(1));
    let mut completion = Some(slot.begin());
    let (admission, _admission_rx) = oneshot::channel();
    let (events, mut receiver) = driver_event_channel(64);
    let mut request = GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 3;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    run_generation(
        &mut engine,
        &mut completion,
        PendingGeneration {
            target: GenerationTarget::Request(None),
            input: None,
            delivery_mode: GenerationDelivery::Buffered,
            request,
            tool_call_policy: ToolCallPolicy::Disabled,
            admission,
            events,
            permit: WorkerPermit::untracked(Arc::clone(&capacity).try_acquire_owned().unwrap()),
        },
    );
    let mut finished = false;
    while let Ok(event) = receiver.try_recv() {
        match event {
            DriverEvent::Finished(_) => finished = true,
            DriverEvent::Error(error) => panic!("{}", error.message),
            _ => {}
        }
    }
    assert!(finished);
    // The guard remains alive and the fallback-loop epilogue has NOT run.
    let snapshot = slot.snapshot().unwrap();
    assert!(snapshot.n_past > 1);
    assert!(!snapshot.is_processing);
    assert_eq!(
        snapshot.n_past,
        engine.native_slot_state().unwrap().materialized_tokens
    );
    assert_eq!(capacity.available_permits(), 1);
    let before = snapshot.n_past;
    completion = Some(slot.begin());
    let (response, mut reply) = oneshot::channel();
    handle_driver_command(
        &mut engine,
        DriverCommand::Slot {
            operation: crate::slots::SlotOperation::Erase,
            response,
            _permit: Arc::clone(&capacity).try_acquire_owned().unwrap(),
        },
        &mut completion,
        &mut LocalPins::default(),
    );
    let result = reply.try_recv().unwrap().unwrap();
    assert_eq!(result["n_erased"], before);
    let snapshot = slot.snapshot().unwrap();
    assert_eq!(snapshot.n_past, 0);
    assert!(!snapshot.is_processing);
    assert_eq!(capacity.available_permits(), 1);
}

#[test]
fn native_cold_and_prompt_lookup_abort_without_driver_token_or_finished_events() {
    fn pending(
        request: GenerateRequest,
    ) -> (
        PendingGeneration,
        oneshot::Receiver<Result<(), DriverFailure>>,
        DriverEventReceiver,
    ) {
        let (admission, admission_rx) = oneshot::channel();
        let (events, events_rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        (
            PendingGeneration {
                target: GenerationTarget::Request(None),
                input: None,
                delivery_mode: GenerationDelivery::Buffered,
                request,
                tool_call_policy: ToolCallPolicy::Disabled,
                admission,
                events,
                permit: WorkerPermit::untracked(permit),
            },
            admission_rx,
            events_rx,
        )
    }

    for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let mut engine = Engine::from_dir(
            &model_dir,
            nxrt_engine::EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                ..nxrt_engine::EngineConfig::default()
            },
        )
        .expect("load native test fixture");
        let mut request = GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(vec![0]));
        request.options.max_new_tokens = 3;
        request.options.temperature = 0.0;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        if speculative {
            request.options.speculative_mode = Some(nxrt_engine::SpeculativeMode::PromptLookup {
                ngram: 1,
                max_tokens: 2,
            });
        }

        // The test hook fails only when the second selected token attempts
        // to enter the commit-only journal, so token one was already staged.
        engine.set_native_output_staging_limit_for_test(Some(1));
        let (pending_generation, mut admission_rx, mut events_rx) = pending(request.clone());
        run_generation(&mut engine, &mut None, pending_generation);
        assert!(
            admission_rx
                .try_recv()
                .expect("admitted native generation must resolve admission")
                .is_ok(),
            "{route} must report scheduler admission before executing"
        );
        let mut saw_error = false;
        while let Ok(event) = events_rx.try_recv() {
            match event {
                DriverEvent::Error(failure) => {
                    assert!(!saw_error, "{route} duplicated its terminal error");
                    saw_error = true;
                    assert!(
                        failure.message.contains(
                            "output staging exhausted its 1-token admission after buffering 1"
                        ),
                        "{route} must fail after staging token one: {}",
                        failure.message
                    );
                }
                DriverEvent::PromptProgress(_) => assert!(
                    !saw_error,
                    "{route} emitted progress after its terminal error"
                ),
                DriverEvent::Token(token) => panic!(
                    "{route} leaked DriverEvent::Token({}) from an aborted turn",
                    token.token_id
                ),
                DriverEvent::WorkflowPublications(_) => {
                    panic!("{route} leaked workflow publications from an aborted turn")
                }
                DriverEvent::Finished(_) => {
                    panic!("{route} leaked a success completion from an aborted turn")
                }
            }
        }
        assert!(
            saw_error,
            "aborted generation must report its terminal error"
        );

        engine.set_native_output_staging_limit_for_test(None);
        let (pending_generation, mut admission_rx, mut events_rx) = pending(request);
        run_generation(&mut engine, &mut None, pending_generation);
        assert!(
            admission_rx
                .try_recv()
                .expect("retry admission must resolve")
                .is_ok(),
            "{route} retry must be admitted"
        );
        let mut tokens = Vec::new();
        let mut finished = None;
        let mut progress = Vec::new();
        let mut samples = Vec::new();
        while let Ok(event) = events_rx.try_recv() {
            match event {
                DriverEvent::Token(token) => {
                    assert_eq!(
                        progress.len(),
                        2,
                        "{route} must report prompt before committed tokens"
                    );
                    samples.push(token.timings.expect("committed token timing"));
                    tokens.push(token.token_id);
                }
                DriverEvent::PromptProgress(update) => {
                    assert!(tokens.is_empty());
                    progress.push(update);
                }
                DriverEvent::WorkflowPublications(_) => {}
                DriverEvent::Finished(result) => finished = Some(result),
                DriverEvent::Error(failure) => {
                    panic!("{route} deterministic retry failed: {}", failure.message)
                }
            }
        }
        let finished = finished.expect("{route} retry must publish success completion");
        assert_eq!(
            tokens, finished.token_ids,
            "{route} retry token event order"
        );
        assert_eq!(tokens, vec![1, 1, 1], "{route} retry must be deterministic");
        assert_eq!(progress[0].processed, 0);
        assert_eq!(progress[1].processed, 1);
        assert_eq!(
            samples
                .iter()
                .map(|sample| sample.generated_tokens)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(finished.timings, samples.last().copied());
        let timing = finished.timings.unwrap();
        let wire = crate::timings::render(timing);
        if speculative {
            let stats = timing.speculative.expect("verified prompt-lookup counters");
            assert_eq!(stats, engine.last_speculative_stats());
            assert!(stats.proposed_tokens > 0);
            assert_eq!(wire["draft_n"], stats.proposed_tokens);
            assert_eq!(wire["draft_n_accepted"], stats.accepted_tokens);
            assert!(
                samples
                    .iter()
                    .filter_map(|sample| sample.speculative)
                    .all(|sample| sample.proposed_tokens <= stats.proposed_tokens)
            );
        } else {
            assert!(timing.speculative.is_none());
            assert!(wire.get("draft_n").is_none());
            assert!(wire.get("draft_n_accepted").is_none());
        }
        assert_eq!(
            finished.timings.unwrap().prompt_elapsed,
            progress[1].elapsed
        );
    }
}

/// Shutting a driver down destroys the engine on the thread that owns it,
/// before the call returns — and says so the same way twice.
#[tokio::test]
async fn shutdown_joins_the_engine_worker_and_is_idempotent() {
    let model_dir =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let caller_thread = thread::current().id();
    let (constructed_tx, constructed_rx) = std::sync::mpsc::sync_channel(1);
    let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
    let (driver, ()) = EngineDriver::start_with_drop_probe(
        move || {
            constructed_tx
                .send(thread::current().id())
                .expect("record construction thread");
            Ok((
                Engine::from_dir(&model_dir, nxrt_engine::EngineConfig::default())?,
                (),
            ))
        },
        1,
        2,
        EngineDropThread(dropped_tx),
        Arc::new(Default::default()),
    )
    .expect("load tiny fixture on worker");
    let construction_thread = constructed_rx
        .recv()
        .expect("worker reports construction thread");
    assert_ne!(
        construction_thread, caller_thread,
        "the engine must be constructed on the worker, not the caller"
    );
    assert_eq!(driver.workers.len(), 1, "phase one runs a pool of one");
    let worker = Arc::clone(driver.workers.primary());
    assert!(worker.is_running());

    // A session is opened on, and named by, the pool's only worker.
    let session = driver.open_session(None, None).await.expect("open session");
    assert_eq!(session.worker, WorkerId::PRIMARY);
    let leases = crate::lease::SessionLeases::with_shards(1);
    let lease = leases
        .acquire(driver.binding(session), "sess-shutdown")
        .expect("an idle session is leasable");
    driver
        .close_session(SessionRetirement(lease))
        .await
        .expect("close session");

    driver.shutdown();
    assert!(worker.is_joined(), "shutdown must join the worker thread");
    assert!(!worker.is_running());
    assert_eq!(
        dropped_rx.recv().expect("record engine teardown thread"),
        construction_thread,
        "the engine must be destroyed on the thread that constructed it",
    );

    // Idempotent: a second shutdown neither panics nor waits on anything.
    driver.shutdown();
    assert!(worker.is_joined());

    // And every command now fails the way a stopped driver always has.
    let error = driver
        .open_session(None, None)
        .await
        .expect_err("a stopped driver opens no sessions");
    assert_eq!(
        error.to_string(),
        "engine driver stopped for worker 0; reload the model before submitting another request"
    );
    assert!(matches!(
        driver
            .generate_on(
                None,
                warmup_request(),
                ToolCallPolicy::Disabled,
                None,
                GenerationDelivery::Buffered,
                None,
            )
            .await,
        Err(GenerateSubmitError::DriverStopped)
    ));
    assert!(matches!(
        driver.session_token_count(session).await,
        Err(error) if matches!(error.downcast_ref::<WorkerUnavailable>(), Some(WorkerUnavailable::Stopped(worker)) if *worker == WorkerId::PRIMARY)
            && error.to_string() == "engine driver stopped for worker 0; reload the model before submitting another request"
    ));
}

#[test]
fn initialization_panic_is_returned_as_a_driver_start_error() {
    let error = match EngineDriver::start(
        || -> anyhow::Result<(Engine, ())> {
            panic!("fixture engine initializer panicked");
        },
        1,
        1,
        Arc::new(Default::default()),
    ) {
        Ok(_) => panic!("a panicked initializer must not produce a driver"),
        Err(error) => format!("{error:#}"),
    };

    assert!(
        error.contains("failed to start engine worker 0")
            && error.contains("engine worker initialization panicked")
            && error.contains("fixture engine initializer panicked"),
        "panic must retain worker and initialization context: {error}",
    );
}

/// A session-bound command addressed to a worker the pool does not have is
/// refused by name, not routed to whichever worker happens to exist.
#[tokio::test]
async fn a_session_on_an_unknown_worker_is_refused() {
    let (commands, _rx) = mpsc::channel(1);
    let driver = EngineDriver {
        adapters: None,
        native_slots: Arc::new(WorkerBacking::for_test(vec![])),
        parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
            .unwrap(),
        reranking: None,
        decision: None,
        transcription: None,
        realtime: None,
        runtime_sampling: false,
        has_native_decode_session: false,
        graph_pcm_output: None,
        speculation: crate::speculation::ResolvedSpeculation::None,
        workflow_facts: WorkflowFacts {
            components: 0,
            graph_components: 0,
            declares_generation_loop: false,
        },
        workers: WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands)),
        execution_metrics: Arc::new(Default::default()),
        model: ModelKey::new("stub"),
        stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        generation_capacity: Arc::new(Semaphore::new(1)),
        generation_capacity_size: 1,
        kv_telemetry: Arc::new(KvTelemetry::default()),
        worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Arc::new(
            KvTelemetry::default(),
        )])),
        resource_snapshot: Arc::new(Mutex::new(None)),
        memory_strategy_plan: Arc::new(nxrt_engine::MemoryStrategyPlan::unknown(
            0,
            None,
            "driver test stub",
        )),
        memory_accounting: None,
        batching: Arc::new(BatchingReport::single_sequence_stub()),
    };
    let elsewhere = SessionPlacement::new(WorkerId::new(4), 1, driver.workers.model_instance());

    let leases = crate::lease::SessionLeases::with_shards(1);
    let lease = leases
        .acquire(driver.binding(elsewhere), "sess-elsewhere")
        .expect("a lease is taken before the worker is even consulted");
    let error = driver
        .close_session(SessionRetirement(lease))
        .await
        .expect_err("worker 4 is not in a pool of one");
    assert!(
        error
            .to_string()
            .contains("engine worker 4 is not in this pool (1 worker(s) loaded)")
    );
    let mismatch = error.downcast::<SessionCloseMismatch>().unwrap();
    assert_eq!(mismatch.retirement.placement(), elsewhere);
    drop(mismatch);
    assert!(
        !leases.is_held(&driver.binding(elsewhere)),
        "a close that failed still gave the lease back"
    );
}

/// A turn that never reaches a worker leaves nothing leased.
///
/// The guard travels *inside* the command, which is what makes every
/// terminal path release it without a release call to remember. This pins
/// the two exits that never reach the engine at all: a full admission
/// gate, and a send onto a channel whose worker is gone. Leaking either
/// would make the session permanently unusable — every later turn on it
/// would be refused 409 forever, with no turn in flight to justify it.
#[tokio::test]
async fn a_turn_that_never_reaches_a_worker_releases_its_lease() {
    let (commands, rx) = mpsc::channel(1);
    let driver = EngineDriver {
        adapters: None,
        native_slots: Arc::new(WorkerBacking::for_test(vec![])),
        parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
            .unwrap(),
        reranking: None,
        decision: None,
        transcription: None,
        realtime: None,
        runtime_sampling: false,
        has_native_decode_session: false,
        graph_pcm_output: None,
        speculation: crate::speculation::ResolvedSpeculation::None,
        workflow_facts: WorkflowFacts {
            components: 0,
            graph_components: 0,
            declares_generation_loop: false,
        },
        workers: WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands)),
        execution_metrics: Arc::new(Default::default()),
        model: ModelKey::new("stub"),
        stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        // One permit, so the second acquisition below finds the gate shut.
        generation_capacity: Arc::new(Semaphore::new(1)),
        generation_capacity_size: 1,
        kv_telemetry: Arc::new(KvTelemetry::default()),
        worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Arc::new(
            KvTelemetry::default(),
        )])),
        resource_snapshot: Arc::new(Mutex::new(None)),
        memory_strategy_plan: Arc::new(nxrt_engine::MemoryStrategyPlan::unknown(
            0,
            None,
            "driver test stub",
        )),
        memory_accounting: None,
        batching: Arc::new(BatchingReport::single_sequence_stub()),
    };
    let session = SessionPlacement::new(WorkerId::PRIMARY, 7, driver.workers.model_instance());
    let leases = crate::lease::SessionLeases::with_shards(1);

    // 1. Refused by the admission gate, before a command is ever built.
    let hog = Arc::clone(&driver.generation_capacity)
        .try_acquire_owned()
        .expect("the only permit");
    let lease = leases
        .acquire(driver.binding(session), "sess-overloaded")
        .expect("an idle session is leasable");
    assert!(leases.is_held(&driver.binding(session)));
    assert!(matches!(
        driver
            .generate_on(
                Some(lease),
                warmup_request(),
                ToolCallPolicy::Disabled,
                None,
                GenerationDelivery::Buffered,
                None,
            )
            .await,
        Err(GenerateSubmitError::Overloaded)
    ));
    assert!(
        !leases.is_held(&driver.binding(session)),
        "a turn refused admission is not a turn in flight"
    );
    drop(hog);

    // 2. Accepted by the gate, then handed to a worker that is gone.
    drop(rx);
    let lease = leases
        .acquire(driver.binding(session), "sess-stopped")
        .expect("still leasable");
    assert!(matches!(
        driver
            .generate_on(
                Some(lease),
                warmup_request(),
                ToolCallPolicy::Disabled,
                None,
                GenerationDelivery::Buffered,
                None,
            )
            .await,
        Err(GenerateSubmitError::DriverStopped)
    ));
    assert_eq!(
        leases.held(),
        0,
        "a stopped driver leaves no session leased forever"
    );

    // And the session is ordinary again: the refusals cost it nothing.
    drop(
        leases
            .acquire(driver.binding(session), "sess-after")
            .expect("leasable after both refusals"),
    );
}
