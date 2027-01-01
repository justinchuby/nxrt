use super::*;

#[test]
fn i32_max_owners_are_refused_by_real_host_backing_before_additional_workers() {
    use nxrt_memory_api::Tier;
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-scalar-gqa");
    let mut config = nxrt_engine::EngineConfig {
        decode_backend: nxrt_engine::EngineDecodeBackend::Native,
        native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    config.limits.host_ram_limit = ResourceLimit::Bytes(32 * 1024 * 1024);
    let provider = Arc::new(nxrt_engine::ResourceManager::new(config.limits.vram_limit));
    let manager = provider.allocation_registry();
    let additions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let observed = additions.clone();
    let error = match EngineDriver::start_inner(
        move || {
            let engine = Engine::from_dir_with_resources(&path, config.clone(), provider.clone())?;
            let factory = engine.native_cpu_worker_factory(path, config, provider)?;
            Ok((
                engine,
                (),
                Some(Arc::new(OwnerEngineWorkerFactory::NativeCpu(Box::new(
                    factory,
                )))),
            ))
        },
        crate::ParallelWorkerCount::new(i32::MAX as usize).unwrap(),
        1,
        1,
        (),
        Arc::new(move |_| {
            observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }),
        Arc::new(Default::default()),
    ) {
        Ok(_) => {
            panic!("giant owner layout must not allocate outside the canonical Host budget")
        }
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("worker handle table") && error.contains("--parallel"),
        "{error}"
    );
    assert_eq!(additions.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "failed pre-allocation cohort must refund every reservation and primary Engine"
    );
}

#[test]
fn queued_command_product_and_tokio_capacity_refuse_before_engine_construction() {
    for depth in [0, usize::MAX, Semaphore::MAX_PERMITS] {
        let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed = called.clone();
        let result = EngineDriver::start_inner(
            move || -> anyhow::Result<(Engine, (), Option<Arc<OwnerEngineWorkerFactory>>)> {
                observed.store(true, std::sync::atomic::Ordering::SeqCst);
                anyhow::bail!("engine construction must not run for invalid queue layout")
            },
            crate::ParallelWorkerCount::new(i32::MAX as usize).unwrap(),
            1,
            depth,
            (),
            Arc::new(|_| Ok(())),
            Arc::new(Default::default()),
        );
        assert!(result.is_err());
        assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
    }
}

#[test]
fn native_partial_startup_joins_owner_and_releases_canonical_memory() {
    use nxrt_memory_api::Tier;
    let package = crate::tests::external_weight_mtp_worker_fixture();
    let path = package.path().to_path_buf();
    let config = crate::tests::explicit_native_mtp_worker_config(&path);
    let provider = Arc::new(nxrt_engine::ResourceManager::new(config.limits.vram_limit));
    let manager = provider.allocation_registry();
    let observed = manager.clone();
    let caller = thread::current().id();
    let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
    let error = match EngineDriver::start_inner(
        move || {
            let engine = Engine::from_dir_with_resources(&path, config.clone(), provider.clone())?;
            let factory = engine.native_cpu_worker_factory(path, config, provider)?;
            Ok((
                engine,
                (),
                Some(Arc::new(OwnerEngineWorkerFactory::NativeCpu(Box::new(
                    factory,
                )))),
            ))
        },
        crate::ParallelWorkerCount::new(2).unwrap(),
        1,
        8,
        EngineDropThread(dropped_tx),
        Arc::new(move |_| {
            anyhow::ensure!(
                observed.process_used(Tier::Host) > 0,
                "the first Native owner must really allocate before the injected failure"
            );
            anyhow::bail!("injected additional Native owner failure")
        }),
        Arc::new(Default::default()),
    ) {
        Ok(_) => panic!("additional owner failure must roll back startup"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("startup was rolled back after 1 of 2"),
        "{error:#}"
    );
    assert_ne!(
        dropped_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the ready owner must be joined"),
        caller
    );
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "rollback must release Native allocations on their actual owner"
    );
}

#[test]
fn partial_worker_startup_rolls_back_and_joins_ready_workers() {
    let model_dir =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let config = nxrt_engine::EngineConfig {
        native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
        ..nxrt_engine::EngineConfig::default()
    };
    let build_config = config.clone();
    let caller = thread::current().id();
    let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);

    let error = match EngineDriver::start_inner(
        move || {
            let (engine, factory) = native_worker_pool(model_dir, build_config)?;
            Ok((engine, (), Some(Arc::new(factory))))
        },
        crate::ParallelWorkerCount::new(2).unwrap(),
        1,
        8,
        EngineDropThread(dropped_tx),
        Arc::new(|worker| {
            anyhow::ensure!(
                worker != WorkerId::new(1),
                "injected worker startup failure"
            );
            Ok(())
        }),
        Arc::new(Default::default()),
    ) {
        Ok(_) => panic!("the injected second-worker failure must abort pool startup"),
        Err(error) => error,
    };

    assert!(
        format!("{error:#}").contains("startup was rolled back after 1 of 2"),
        "{error:#}"
    );
    assert_ne!(
        dropped_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("ready worker was shut down and joined"),
        caller,
        "the first engine must be destroyed on its owner thread"
    );
}

#[test]
fn typed_context_refusals_are_client_errors_without_reclassifying_backend_or_memory() {
    for error in [
        nxrt_engine::ContextLimitError::ExceededPrompt {
            maximum: 16,
            prompt_tokens: 16,
        },
        nxrt_engine::ContextLimitError::UnsupportedPolicy {
            reason: "graph-owned loop".into(),
        },
        nxrt_engine::ContextLimitError::AmbiguousHistory { carried_tokens: 15 },
    ] {
        let wrapped = anyhow::Error::new(error).context("prepare actual interpreted generation");
        assert_eq!(
            DriverFailure::from_engine_error(&wrapped).kind,
            DriverFailureKind::InvalidRequest
        );
    }
    let backend = anyhow::anyhow!("Native Gather input index100 exceeds actual data extent1")
        .context("execute Native component");
    assert_eq!(
        DriverFailure::from_engine_error(&backend).kind,
        DriverFailureKind::Internal
    );
    let memory = anyhow::Error::new(nxrt_memory_api::MemoryError::TierExhausted {
        tier: "host",
        requested: 4096,
        used: 8192,
        limit: 8192,
        available: 0,
        role: nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
    })
    .context("prepare context-capped Native workspace");
    assert_eq!(
        DriverFailure::from_engine_error(&memory).kind,
        DriverFailureKind::MemoryOverload
    );
}

#[test]
fn malformed_image_is_client_error_but_backend_preprocessing_is_internal() {
    let processor = nxrt_preprocess::image::ImagePreprocessor::from_input(&[1, 3, 2, 2]).unwrap();
    let error = processor
        .preprocess_encoded([b"not an image".as_slice()])
        .unwrap_err();
    let grouped = anyhow::Error::new(
        nxrt_preprocess::batching::EncoderBatchingError::InvalidMedia { source: error },
    )
    .context("execute image adapter");
    assert_eq!(
        DriverFailure::from_engine_error(&grouped).kind,
        DriverFailureKind::InvalidRequest
    );
    let internal = anyhow::Error::new(
        nxrt_preprocess::batching::EncoderBatchingError::Preprocessing {
            detail: "backend output contract mismatch".into(),
        },
    );
    assert_eq!(
        DriverFailure::from_engine_error(&internal).kind,
        DriverFailureKind::Internal
    );
}

#[tokio::test]
async fn continuous_admission_waits_for_row_assignment_not_queue_insertion() {
    let (route, mut admission_rx, mut events_rx) = pending_route();
    let mut routes = HashMap::from([(7, route)]);

    assert!(matches!(
        admission_rx.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    assert!(events_rx.try_recv().is_err(), "no token is required");

    route_continuous_admissions(
        vec![ContinuousBatchAdmission::Assigned {
            handle: ContinuousBatchHandle { id: 7 },
        }],
        &mut routes,
    );

    assert!(admission_rx.await.unwrap().is_ok());
    assert!(events_rx.try_recv().is_err(), "headers precede first token");
}

#[tokio::test]
async fn continuous_row_failure_rejects_before_headers_without_memory_misclassification() {
    let (route, admission_rx, mut events_rx) = pending_route();
    let mut routes = HashMap::from([(9, route)]);

    route_continuous_admissions(
        vec![ContinuousBatchAdmission::Rejected {
            handle: ContinuousBatchHandle { id: 9 },
            error: anyhow::anyhow!("row assignment failed"),
        }],
        &mut routes,
    );

    let failure = admission_rx.await.unwrap().unwrap_err();
    assert_eq!(failure.kind, DriverFailureKind::Internal);
    assert!(routes.is_empty());
    assert!(matches!(
        events_rx.recv().await,
        Some(DriverEvent::Error(DriverFailure {
            kind: DriverFailureKind::Internal,
            ..
        }))
    ));
}

#[test]
fn governed_capacity_failures_are_memory_overload() {
    let memory_error: anyhow::Error = SchedulerAdmissionError::ByteBudget {
        request_id: 1,
        seq_id: 2,
        prompt_tokens: 10,
        max_tokens: 20,
        bytes_per_token: 1024,
        requested: 30_720,
        minimum_required: 11_264,
        used: 4096,
        limit: 8192,
        available: 4096,
        shortfall: 7168,
        running: 1,
        max_batch_size: 32,
    }
    .into();
    assert_eq!(
        DriverFailure::from_engine_error(&memory_error).kind,
        DriverFailureKind::MemoryOverload
    );
    let workspace_error: anyhow::Error = nxrt_memory_api::MemoryError::TierExhausted {
        tier: "device",
        requested: 4096,
        used: 8192,
        limit: 8192,
        available: 0,
        role: nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
    }
    .into();
    assert_eq!(
        DriverFailure::from_engine_error(&workspace_error).kind,
        DriverFailureKind::MemoryOverload
    );
    let mapped_physical_error: anyhow::Error = nxrt_memory_api::MemoryError::CapacityUnavailable {
        tier: "device",
        requested: 4096,
        available: 0,
        role: nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
        detail: "cuMemMap could not grow the physical handle pool".into(),
        // Shaped the way the allocator actually reports this: the
        // governor's refusal is carried whole, so classification must
        // not depend on the wording of `detail`.
        source: Some(Box::new(nxrt_memory_api::MemoryError::TierExhausted {
            tier: "device",
            requested: 4096,
            used: 0,
            limit: 0,
            available: 0,
            role: nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
        })),
    }
    .into();
    assert_eq!(
        DriverFailure::from_engine_error(&mapped_physical_error).kind,
        DriverFailureKind::MemoryOverload
    );
    let invalid_error: anyhow::Error = nxrt_memory_api::MemoryError::InvalidRequest {
        tier: "device",
        requested: 1,
        reason: "invalid allocation range",
    }
    .into();
    assert_eq!(
        DriverFailure::from_engine_error(&invalid_error).kind,
        DriverFailureKind::Internal
    );

    let batch_error: anyhow::Error = SchedulerAdmissionError::BatchFull {
        running: 32,
        max_batch_size: 32,
    }
    .into();
    assert_eq!(
        DriverFailure::from_engine_error(&batch_error).kind,
        DriverFailureKind::Internal
    );
}

#[test]
fn actual_process_capacity_refusal_preserves_typed_source_and_memory_overload() -> anyhow::Result<()>
{
    use nxrt_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationRegistry, LeaseLedger, MemoryAuthority, MemoryLedger, ProcessMemoryLimits,
    };
    let manager = AllocationRegistry::with_limits(ProcessMemoryLimits {
        host_bytes: 0,
        ..ProcessMemoryLimits::UNLIMITED
    })?;
    let governor = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64,
        0,
    )));
    let authority = manager.register_authority(
        DeviceKey::HOST,
        "HTTP process-capacity fixture",
        Arc::new(()),
        governor.clone(),
    )?;
    let holder = manager.register_holder(&authority, "response payload", None)?;
    let source = manager
        .reserve_external_capacity(&authority, &holder, Tier::Host, MemoryRole::KvCache, 4)
        .expect_err("zero process quota must refuse a real capacity transaction");
    let error = anyhow::Error::new(source).context("prepare response payload before publication");
    assert!(error.chain().any(|cause| cause.is::<MemoryError>()));
    let failure = DriverFailure::from_engine_error(&error);
    assert_eq!(failure.kind, DriverFailureKind::MemoryOverload);
    assert!(failure.message.contains("host"), "{}", failure.message);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(governor.used(Tier::Host), 0);
    assert!(manager.snapshot()?.external_capacities.is_empty());
    manager.set_process_limit(Tier::Host, 4)?;
    let retry = manager.reserve_external_capacity(
        &authority,
        &holder,
        Tier::Host,
        MemoryRole::KvCache,
        4,
    )?;
    assert_eq!(manager.process_used(Tier::Host), 4);
    drop(retry);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(governor.used(Tier::Host), 0);
    Ok(())
}

#[tokio::test]
async fn resource_snapshot_uses_mirror_even_when_command_queue_is_full() {
    let model_dir =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let engine = Engine::from_dir(&model_dir, nxrt_engine::EngineConfig::default())
        .expect("load tiny fixture");
    let snapshot = engine.resource_snapshot();
    let (commands, _rx) = mpsc::channel(1);
    let (reply, _reply_rx) = tokio::sync::oneshot::channel();
    commands
        .try_send(DriverCommand::ResourceSnapshot(reply))
        .expect("fill command queue");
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
        workflow_facts: crate::driver::WorkflowFacts {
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
        resource_snapshot: Arc::new(Mutex::new(Some(snapshot.clone()))),
        memory_strategy_plan: Arc::new(engine.memory_strategy_plan().clone()),
        memory_accounting: None,
        batching: Arc::new(BatchingReport::from_capability(
            &engine.batching_capability(),
            1,
        )),
    };

    assert_eq!(driver.resource_snapshot().await.unwrap(), snapshot);
}

/// A real declared audio tensor must reach the tensor-bound arm and resolve
/// its admission sender with Ok before the server publishes headers. Passing
/// None for that arm's callback leaves the sender to the failure/drop path;
/// merely checking that the receiver resolves would miss the regression.
#[tokio::test]
async fn a_tensor_bound_request_is_told_it_was_admitted() {
    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let mut engine = Engine::from_dir(
        &model_dir,
        nxrt_engine::EngineConfig {
            decode_backend: nxrt_engine::EngineDecodeBackend::Native,
            native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
    .expect("load declared audio decoder fixture");
    let directory = nxrt_model_io::PipelineModelDirectory::load_if_declared(
        &model_dir,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap()
    .unwrap();
    let spec = nxrt_engine::multimodal::build(&directory)
        .unwrap()
        .audio
        .unwrap();
    let make_input = || {
        MultimodalInput::from_samples(
            &spec,
            &[0.0f32; 512],
            16_000,
            nxrt_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
        )
        .expect("preprocess the fixture's explicitly declared audio input")
    };
    let probe = make_input()
        .bind(PipelineGenerateRequest::new(GenerateRequest::new(
            nxrt_engine::GeneratePrompt::TokenIds(vec![1]),
        )))
        .unwrap();
    assert_eq!(probe.inputs.len(), 1);
    assert!(probe.inputs.contains_key("request.audio_features"));
    let input = make_input();

    let mut request = GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(vec![1]));
    request.options.max_new_tokens = 1;
    request.options.stop_on_eos = false;

    let (admission, admission_rx) = oneshot::channel();
    let (events, mut events_rx) = driver_event_channel(64);
    let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();

    run_generation(
        &mut engine,
        &mut None,
        PendingGeneration {
            target: GenerationTarget::Request(None),
            input: Some(GenerationMedia::Tensors(input)),
            delivery_mode: GenerationDelivery::Buffered,
            request,
            tool_call_policy: ToolCallPolicy::Disabled,
            admission,
            events,
            permit: WorkerPermit::untracked(permit),
        },
    );

    let admitted = admission_rx
        .await
        .expect("the admission sender must be resolved, not dropped");
    if let Err(failure) = admitted {
        panic!(
            "a tensor-bound request that the scheduler admitted must be told so, \
                 got Err({failure:?}): this oneshot is what the server waits on before \
                 sending headers, and the bound arm's `Some(&mut admitted)` is its only \
                 resolver on success"
        );
    }
    let mut finished = 0;
    while let Some(event) = events_rx.recv().await {
        match event {
            DriverEvent::Finished(result) => {
                assert_eq!(result.token_ids.len(), 1);
                finished += 1;
            }
            DriverEvent::Error(failure) => {
                panic!("declared audio generation failed: {failure:?}")
            }
            _ => {}
        }
    }
    assert_eq!(
        finished, 1,
        "admitted real audio generation must finish once"
    );
}
