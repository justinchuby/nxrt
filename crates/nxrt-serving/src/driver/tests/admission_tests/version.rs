//! A lease routes to the current owner. A version identifies the turn
//! that produced the input, even after the worker or local ID changes.
use super::*;
use nxrt_engine::{GeneratePrompt, SessionVersion};

fn request(tokens: Vec<u32>) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens));
    request.options.max_new_tokens = 2;
    request.options.stop_on_eos = false;
    request
}

async fn reject(
    driver: &EngineDriver,
    lease: SessionLeaseGuard,
    stale: SessionVersion,
) -> anyhow::Result<()> {
    let (turn, receipt) = driver
        .generate_at_version(
            lease,
            stale,
            request(vec![1, 2, 3]),
            ToolCallPolicy::Disabled,
            None,
            GenerationDelivery::Streaming,
        )
        .await?;
    assert_eq!(
        turn.admission.await?.unwrap_err().kind,
        DriverFailureKind::SessionConflict
    );
    let mut events = turn.events;
    assert!(
        matches!(events.recv().await, Some(DriverEvent::Error(err)) if err.kind == DriverFailureKind::SessionConflict)
    );
    assert!(events.recv().await.is_none());
    assert!(receipt.committed_version().is_none());
    assert!(matches!(receipt.outcome(), Some(TurnOutcome::Conflict)));
    Ok(())
}

#[tokio::test]
async fn abandoned_turn_wakes_every_receipt_without_claiming_rollback() {
    let (owner, receipt) = TurnObserver::pair(None);
    let copy = receipt.clone();
    let waits = async { tokio::join!(receipt.wait(), copy.wait()) };
    tokio::pin!(waits);
    tokio::select! {
        biased;
        _ = &mut waits => panic!("owner has not reported"),
        _ = tokio::task::yield_now() => {}
    }
    drop(owner);
    let (a, b) = tokio::time::timeout(Duration::from_secs(5), waits)
        .await
        .unwrap();
    assert!(matches!(a, TurnOutcome::Indeterminate));
    assert!(std::ptr::eq(a, b));
    assert!(std::ptr::eq(a, receipt.wait().await));
}

#[tokio::test]
async fn disconnected_turn_reports_its_prefix_even_after_a_later_edit() -> anyhow::Result<()> {
    disconnect_after_first_batch(true, 8).await?;
    disconnect_after_first_batch(false, 8).await?;
    // The final batch is durable even if response finalization is cancelled.
    disconnect_after_first_batch(true, 1).await
}

async fn disconnect_after_first_batch(checked: bool, limit: usize) -> anyhow::Result<()> {
    // Stop the real Native worker just after publishing its first batch.
    let (reached, first) = tokio::sync::oneshot::channel();
    let reached = std::sync::Mutex::new(Some(reached));
    let (release, wait) = std::sync::mpsc::sync_channel(1);
    let wait = std::sync::Mutex::new(wait);
    let gate = nxrt_engine::test_support::NativeStreamTestGate::new(move |n, _| {
        if n > 0
            && let Some(signal) = reached.lock().unwrap().take()
        {
            let _ = signal.send(());
            wait.lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(10))
                .unwrap();
        }
    });
    let config = nxrt_engine::EngineConfig::default().with_native_stream_test_gate(Some(gate));
    let driver = decoder_workers_with_config(1, config)?;
    let registry = SessionRegistry::new(1);
    let owner = driver
        .register_session(&registry, "partial".into(), None, None)
        .await?
        .binding;
    let acquire = || registry.acquire(owner.clone(), "partial").unwrap();
    let base = driver.session_version(&acquire()).await?;
    let mut prompt = request(vec![1]);
    prompt.options.max_new_tokens = limit;
    let (turn, receipt) = driver
        .observe_generation(
            acquire(),
            checked.then(|| base.clone()),
            prompt,
            ToolCallPolicy::Disabled,
            None,
            GenerationDelivery::Streaming,
        )
        .await?;
    turn.admission.await??;
    tokio::time::timeout(Duration::from_secs(5), first).await??;
    assert!(receipt.outcome().is_none());
    drop(turn.events);
    release.send(())?;
    let observed = tokio::time::timeout(Duration::from_secs(5), receipt.wait()).await?;
    wait_for_prior_commands(&driver).await;
    assert_eq!(registry.leases().held(), 0);
    let prefix = driver.session_version(&acquire()).await?;
    assert_ne!(prefix, base);
    let count = driver.session_token_count(owner.placement()).await?;
    assert_eq!(count, 2, "one prompt token and the first committed token");
    assert!(matches!(observed, TurnOutcome::FailedAfterAdvance {
        version, token_count: Ok(2)
    } if version == &prefix));
    assert!(receipt.committed_version().is_none());
    assert!(receipt.committed_token_count().is_err());
    reject(&driver, acquire(), base).await?;

    let mut edit = request(vec![2]);
    edit.options.session_prompt_mode = nxrt_engine::SessionPromptMode::Full;
    let (next, completed) = driver
        .generate_at_version(
            acquire(),
            prefix.clone(),
            edit,
            ToolCallPolicy::Disabled,
            None,
            GenerationDelivery::Buffered,
        )
        .await?;
    // The next reply fits the queue. Discard it only after execution
    // completed to distinguish a lost reply from an interrupted call.
    next.admission.await??;
    wait_for_prior_commands(&driver).await;
    drop(next.events);
    assert!(matches!(
        completed.wait().await,
        TurnOutcome::Completed {
            token_count: Ok(3),
            ..
        }
    ));
    assert_ne!(completed.committed_version().unwrap(), prefix);
    assert!(
        matches!(receipt.outcome(), Some(TurnOutcome::FailedAfterAdvance {
        version, token_count: Ok(2)
    }) if version == &prefix)
    );
    driver.shutdown();
    Ok(())
}

#[tokio::test]
async fn named_tensor_turn_receipts_follow_the_native_owner() -> anyhow::Result<()> {
    use nxrt_engine::multimodal;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let spec = multimodal::load(&root, &Default::default())?
        .unwrap()
        .multimodal
        .audio
        .unwrap();
    let (driver, ()) = EngineDriver::start(
        move || {
            let engine = Engine::from_dir(
                &root,
                nxrt_engine::EngineConfig {
                    native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            Ok((engine, ()))
        },
        1,
        8,
        Arc::new(Default::default()),
    )?;
    let registry = SessionRegistry::new(1);
    let owner = driver
        .register_session(&registry, "audio".into(), None, None)
        .await?
        .binding;
    let acquire = || registry.acquire(owner.clone(), "audio").unwrap();
    let submit = |base, delivery| -> anyhow::Result<_> {
        let input = multimodal::MultimodalInput::from_samples(
            &spec,
            &[0.; 256],
            8000,
            nxrt_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
        )?;
        Ok(driver.generate_at_version(
            acquire(),
            base,
            request(vec![4]),
            ToolCallPolicy::Disabled,
            Some(GenerationMedia::Tensors(input)),
            delivery,
        ))
    };
    let start = driver.session_version(&acquire()).await?;
    assert!(matches!(start, SessionVersion::Native(_)));
    let (turn, receipt) = submit(start.clone(), GenerationDelivery::Buffered)?.await?;
    finish(turn).await?;
    let first = receipt.committed_version().unwrap();
    assert_ne!(first, start);
    assert_eq!(driver.session_version(&acquire()).await?, first);

    let (stale, refused) = submit(start, GenerationDelivery::Streaming)?.await?;
    assert_eq!(
        stale.admission.await?.unwrap_err().kind,
        DriverFailureKind::SessionConflict
    );
    let mut events = stale.events;
    assert!(
        matches!(events.recv().await, Some(DriverEvent::Error(e)) if e.kind == DriverFailureKind::SessionConflict)
    );
    assert!(events.recv().await.is_none());
    assert!(refused.committed_version().is_none());
    assert_eq!(driver.session_version(&acquire()).await?, first);

    let (next, receipt) = submit(first.clone(), GenerationDelivery::Streaming)?.await?;
    finish(next).await?;
    let last = receipt.committed_version().unwrap();
    assert_ne!(last, first);
    assert_eq!(driver.session_version(&acquire()).await?, last);
    assert_eq!(driver.session_token_count(owner.placement()).await?, 6);
    assert_eq!(registry.leases().held(), 0);
    driver.shutdown();
    Ok(())
}

#[tokio::test]
async fn workflow_versions_reject_colliding_owners_and_delayed_turns() -> anyhow::Result<()> {
    let driver = portable_driver(2)?;
    let registry = SessionRegistry::new(2);
    let open = |worker, name: &str| {
        driver.register_session(&registry, name.to_string(), Some(worker), None)
    };
    let left = open(WorkerId::PRIMARY, "left").await?.binding;
    let right = open(WorkerId::new(1), "right").await?.binding;
    assert_eq!(
        left.placement().engine_session_id,
        right.placement().engine_session_id
    );
    let acquire = || registry.acquire(left.clone(), "left").unwrap();
    let base = driver.session_version(&acquire()).await?;
    assert!(matches!(base, SessionVersion::Workflow(_)));
    let peer = driver
        .session_version(&registry.acquire(right.clone(), "right")?)
        .await?;
    assert_ne!(base, peer);
    reject(&driver, acquire(), peer.clone()).await?;
    assert_eq!(driver.session_version(&acquire()).await?, base);
    let mut current = base;
    let mut prompt = vec![1];
    for delivery in [GenerationDelivery::Buffered, GenerationDelivery::Streaming] {
        let (turn, receipt) = driver
            .generate_at_version(
                acquire(),
                current.clone(),
                request(prompt.clone()),
                ToolCallPolicy::Disabled,
                None,
                delivery,
            )
            .await?;
        let result = finish(turn).await?;
        let committed = receipt.committed_version().unwrap();
        assert_ne!(committed, current);
        assert_eq!(driver.session_version(&acquire()).await?, committed);
        reject(&driver, acquire(), current).await?;
        assert_eq!(driver.session_version(&acquire()).await?, committed);
        let expected = session_turn(&driver, &registry, "right", prompt.clone()).await?;
        assert_eq!(result.token_ids.as_slice(), expected);
        current = committed;
        prompt.extend(expected);
        prompt.push(1);
    }
    assert_eq!(registry.leases().held(), 0);
    driver.shutdown();
    Ok(())
}

#[tokio::test]
async fn versioned_close_disconnect_respects_the_detach_boundary() -> anyhow::Result<()> {
    for driver in [portable_decoder(1)?, portable_driver(1)?] {
        let sessions = SessionRegistry::new(1);
        let owner = driver
            .register_session(&sessions, "discard".into(), None, None)
            .await?
            .binding;
        let acquire = || sessions.acquire(owner.clone(), "discard");
        let stamp = driver.session_version(&acquire()?).await?;
        let close = |registry| {
            driver.close_session_at_version(
                registry,
                "discard".into(),
                acquire().unwrap(),
                stamp.clone(),
            )
        };
        let error = close(SessionRegistry::new(1)).await.unwrap_err();
        assert!(error.to_string().contains("another registry"), "{error:#}");
        for cancel in [true, false] {
            let release = block_worker(&driver).await;
            let mut pending = Box::pin(close(sessions.clone()));
            tokio::select! {
                biased;
                done = &mut pending => panic!("blocked owner replied {done:?}"),
                _ = tokio::task::yield_now() => {}
            }
            assert!(acquire().is_err());
            let mut reply = Some(pending);
            if cancel {
                drop(reply.take());
            }
            release.send(()).unwrap();
            wait_for_prior_commands(&driver).await;
            // Losing the reply after detachment cannot undo retirement.
            drop(reply);
            assert_eq!(sessions.leases().held(), 0);
            assert_eq!(sessions.inspect_placement("discard")?.is_some(), cancel);
            assert_eq!(
                driver.worker_statuses()[0].worker.live_sessions,
                usize::from(cancel)
            );
            if cancel {
                assert_eq!(driver.session_version(&acquire()?).await?, stamp);
            }
        }
        driver.shutdown();
    }
    Ok(())
}

#[tokio::test]
async fn transfer_receipt_precedes_an_edit_during_source_retirement() -> anyhow::Result<()> {
    for driver in [portable_decoder(2)?, portable_driver(2)?] {
        let sessions = SessionRegistry::new(2);
        let original = driver
            .register_session(&sessions, "moving".into(), Some(WorkerId::PRIMARY), None)
            .await?
            .binding;
        session_turn(&driver, &sessions, "moving", vec![1]).await?;
        let source = driver
            .session_version(&sessions.acquire(original, "moving")?)
            .await?;
        let point = driver
            .checkpoint_session_at_version(
                sessions.clone(),
                "moving".into(),
                source.clone(),
                Default::default(),
            )
            .await?;
        let registry = sessions.clone();
        let (send, observed) = oneshot::channel();
        let publication = driver
            .migrate_session_with_retirement(
                LiveMigration::Checkpoint(point.clone()),
                WorkerId::new(1),
                async move |owner, old| {
                    // Routing already points at the new worker. Finish another
                    // request before the original caller can receive its reply.
                    let binding = registry.get("moving")?.unwrap();
                    let before = owner
                        .session_version(&registry.acquire(binding, "moving")?)
                        .await?;
                    session_turn(&owner, &registry, "moving", vec![1, 2, 3]).await?;
                    send.send(before).unwrap();
                    owner.close_session(SessionRetirement(old)).await
                },
            )
            .await?;
        let lease = || {
            sessions
                .acquire(driver.binding(publication.placement()), "moving")
                .unwrap()
        };
        let latest = driver.session_version(&lease()).await?;
        assert_eq!(publication.version(), &observed.await?);
        assert_ne!(publication.version(), &source);
        assert_ne!(publication.version(), &latest);
        assert!(!point.0.owner()?.is_current());
        reject(&driver, lease(), source).await?;
        reject(&driver, lease(), publication.version().clone()).await?;
        assert_eq!(driver.session_version(&lease()).await?, latest);
        driver
            .close_session(sessions.take_for_close("moving")?)
            .await?;
        driver.shutdown();
    }
    Ok(())
}

#[tokio::test]
async fn workflow_handoff_rekeys_the_same_local_id_before_accepting_more_input()
-> anyhow::Result<()> {
    let driver = portable_driver(2)?;
    let registry = SessionRegistry::new(2);
    let before = driver
        .register_session(&registry, "moving".into(), Some(WorkerId::PRIMARY), None)
        .await?
        .binding;
    session_turn(&driver, &registry, "moving", vec![1]).await?;
    let old = driver
        .session_version(&registry.acquire(before.clone(), "moving")?)
        .await?;
    let point = driver
        .checkpoint_session(registry.clone(), "moving".into(), Default::default())
        .await?;
    let published = driver.migrate_checkpoint(&point, WorkerId::new(1)).await?;
    let moved = published.placement();
    assert_eq!(
        moved.engine_session_id,
        before.placement().engine_session_id
    );
    let acquire = || registry.acquire(driver.binding(moved), "moving").unwrap();
    let current = published.version().clone();
    assert_eq!(driver.session_version(&acquire()).await?, current);
    assert_ne!(old, current);
    let refused = driver
        .fork_session(registry.clone(), acquire(), old.clone(), "stale".into())
        .await
        .unwrap_err();
    assert!(refused.is::<nxrt_engine::SessionVersionConflict>());
    assert!(registry.inspect_placement("stale")?.is_none());
    let conflict = driver
        .checkpoint_session_at_version(
            registry.clone(),
            "moving".into(),
            old.clone(),
            Default::default(),
        )
        .await
        .err()
        .context("a migrated stamp authorized a new export")?;
    assert!(conflict.is::<nxrt_engine::SessionVersionConflict>());
    reject(&driver, acquire(), old).await?;
    assert!(point.0.owner()?.is_current());
    let (turn, receipt) = driver
        .generate_at_version(
            acquire(),
            current.clone(),
            request(vec![1, 2, 3]),
            ToolCallPolicy::Disabled,
            None,
            GenerationDelivery::Buffered,
        )
        .await?;
    finish(turn).await?;
    assert!(!point.0.owner()?.is_current());
    let after = driver.session_version(&acquire()).await?;
    assert_ne!(after, current);
    assert_eq!(receipt.committed_version(), Some(after));
    driver.shutdown();
    Ok(())
}

#[tokio::test]
async fn shared_slots_fork_move_and_survive_owner_exit() -> anyhow::Result<()> {
    exercise_pinned_peers(SessionTransferStorage::SharedSlots).await
}

#[tokio::test]
async fn migratable_slots_fork_move_and_survive_owner_exit() -> anyhow::Result<()> {
    exercise_pinned_peers(SessionTransferStorage::MigratableSlots).await
}

fn checkpoint_workers() -> anyhow::Result<(tempfile::TempDir, crate::Runtime)> {
    use nxrt_engine::test_support::workflow_package::{fixture, pack, save};
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("src");
    let archive = dir.path().join("peer.nxrtpackage");
    let mut metadata = fixture(&root)?;
    metadata["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        serde_json::json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    save(&root, &metadata)?;
    pack(&root, &archive)?;
    let mut config = crate::RuntimeConfig {
        parallel: crate::ParallelWorkerCount::new(2).unwrap(),
        ..Default::default()
    };
    config.engine_config.native_state_files = nxrt_engine::NativeStateFilePolicy::Required;
    config.engine_config.managed_kv = nxrt_engine::managed::ManagedKvStorage::Paged;
    config.engine_config.page_size = 2;
    let runtime = crate::Runtime::load_with_config(&archive, Some("workflow".into()), config)?;
    Ok((dir, runtime))
}

#[tokio::test]
async fn local_pin_storage_counts_one_worker_after_close() -> anyhow::Result<()> {
    let (_dir, runtime) = checkpoint_workers()?;
    let model = runtime.registry.load("workflow").await?;
    let driver = &model.engine;
    let sessions = &runtime.sessions;
    let owner = driver
        .register_session(sessions, "active".into(), Some(WorkerId::new(1)), None)
        .await?
        .binding;
    session_turn(driver, sessions, "active", vec![1, 2, 3]).await?;
    let lease = || sessions.acquire(owner.clone(), "active").unwrap();
    let version = driver.session_version(&lease()).await?;
    let pin = driver
        .pin_session_at_version(lease(), version.clone())
        .await?;
    let second = driver
        .pin_session_at_version(lease(), version.clone())
        .await?;
    let saved = std::slice::from_ref(&pin);
    let usage = driver
        .workflow_slot_retention(
            sessions,
            &["active"],
            saved,
            SlotScope::Group("history".into()),
        )
        .await?;
    assert_eq!(usage.live.logical_bytes, 80);
    assert_eq!(usage.combined.logical_bytes, 160);
    assert_eq!(usage.additional_bytes(), 0);
    assert_eq!(
        driver
            .workflow_slot_retention(sessions, &["active"], &[], SlotScope::All)
            .await?
            .combined,
        usage.live
    );
    assert_eq!(driver.session_version(&lease()).await?, version);
    let remote = driver
        .register_session(sessions, "remote".into(), Some(WorkerId::PRIMARY), None)
        .await?
        .binding;
    assert_eq!(
        remote.placement().engine_session_id,
        owner.placement().engine_session_id
    );
    let error = driver
        .workflow_slot_retention(sessions, &["remote"], saved, SlotScope::All)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("multiple workers"), "{error:#}");
    driver
        .close_session(sessions.take_for_close("active")?)
        .await?;
    let alone = driver
        .workflow_slot_retention(sessions, &[], saved, SlotScope::Slot("left".into()))
        .await?;
    assert_eq!(alone.additional_bytes(), usage.live.unique_bytes);
    assert_eq!(alone.combined, usage.live);
    let both = driver
        .workflow_slot_retention(sessions, &[], &[pin.clone(), second], SlotScope::All)
        .await?;
    assert_eq!(both.combined, usage.combined);
    let err = driver
        .workflow_slot_retention(sessions, &[], &[pin.clone(), pin.clone()], SlotScope::All)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("duplicate checkpoint"), "{err:#}");
    let err = driver
        .workflow_slot_retention(&SessionRegistry::new(2), &[], saved, SlotScope::All)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("another session registry"),
        "{err:#}"
    );
    let err = driver
        .workflow_slot_retention(sessions, &[], saved, SlotScope::Group("left".into()))
        .await
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("unknown opaque group"),
        "{err:#}"
    );
    assert_eq!(sessions.leases().held(), 0);
    driver
        .close_session(sessions.take_for_close("remote")?)
        .await?;
    Ok(())
}

#[tokio::test]
async fn local_pin_storage_rechecks_placement_without_queued_leases() -> anyhow::Result<()> {
    let (_dir, runtime) = checkpoint_workers()?;
    let model = runtime.registry.load("workflow").await?;
    let driver = &model.engine;
    let sessions = &runtime.sessions;
    let register =
        |id: &str| driver.register_session(sessions, id.to_owned(), Some(WorkerId::PRIMARY), None);
    let first = register("first").await?.binding;
    let second = register("second").await?.binding;
    for id in ["first", "second"] {
        session_turn(driver, sessions, id, vec![1, 2, 3]).await?;
    }
    let lease = sessions.acquire(first, "first")?;
    let version = driver.session_version(&lease).await?;
    let pin = driver.pin_session_at_version(lease, version).await?;
    let saved = std::slice::from_ref(&pin);
    let query =
        || driver.workflow_slot_retention(sessions, &["first", "second"], saved, SlotScope::All);
    let release = block_worker(driver).await;
    let commands = driver.workers.primary_sender()?;
    let free = commands.capacity();
    let owners = Arc::strong_count(sessions.leases());
    tokio::select! {
        biased;
        result = query() => panic!("blocked query replied: {result:?}"),
        () = std::future::ready(()) => {}
    }
    assert_eq!(commands.capacity() + 1, free);
    assert_eq!(
        Arc::strong_count(sessions.leases()),
        owners,
        "queue retained a cancelled query"
    );
    let mut pending = Box::pin(query());
    tokio::select! {
        biased;
        result = &mut pending => panic!("blocked query replied: {result:?}"),
        () = std::future::ready(()) => {}
    }
    assert_eq!(commands.capacity() + 2, free);
    assert_eq!(sessions.leases().held(), 0);
    let busy = sessions.acquire(second, "second")?;
    release.send(())?;
    assert!(pending.await.is_err());
    assert_eq!(
        sessions.leases().held(),
        1,
        "released the first lease on refusal"
    );
    drop(busy);
    assert_eq!(query().await?.live.logical_bytes, 160);
    let release = block_worker(driver).await;
    let mut pending = Box::pin(query());
    tokio::select! {
        biased;
        result = &mut pending => panic!("blocked query replied: {result:?}"),
        () = std::future::ready(()) => {}
    }
    let closing = sessions.take_for_close("second")?;
    release.send(())?;
    let err = pending.await.unwrap_err();
    assert!(
        matches!(
            err.downcast_ref::<nxrt_engine::PackageExecutionError>(),
            Some(nxrt_engine::PackageExecutionError::SessionPlacementChanged { .. })
        ),
        "{err:#}"
    );
    driver.close_session(closing).await?;
    for ids in [&["first", "first"][..], &["second"], &[]] {
        assert!(
            driver
                .workflow_slot_retention(sessions, ids, &[], SlotScope::All)
                .await
                .is_err()
        );
    }
    driver
        .close_session(sessions.take_for_close("first")?)
        .await?;
    assert_eq!(sessions.leases().held(), 0);
    Ok(())
}

#[tokio::test]
async fn queued_restore_estimate_rechecks_the_cut_without_pinning_or_reserving()
-> anyhow::Result<()> {
    let (_dir, runtime) = checkpoint_workers()?;
    let model = runtime.registry.load("workflow").await?;
    let driver = &model.engine;
    let sessions = &runtime.sessions;
    let target = WorkerId::PRIMARY;
    let live = driver
        .register_session(sessions, "active".into(), Some(WorkerId::new(1)), None)
        .await?
        .binding;
    let step = || session_turn(driver, sessions, "active", vec![1, 2, 3]);
    step().await?;
    let save = || {
        driver.checkpoint_session(
            sessions.clone(),
            "active".into(),
            SessionTransferLimits {
                storage: SessionTransferStorage::MigratableSlots,
                ..Default::default()
            },
        )
    };
    let point = save().await?;
    let shared = driver.estimate_checkpoint_restore(&point, target).await?;
    assert_eq!(shared.host.peak_bytes(), 0);
    assert_eq!(shared.groups["history"].shared_bytes, 80);
    let held = sessions.acquire(live.clone(), "active")?;
    assert!(
        driver
            .estimate_checkpoint_restore(&point, target)
            .await
            .is_err()
    );
    drop(held);
    assert!(
        driver
            .estimate_checkpoint_restore(&point, WorkerId::new(2))
            .await
            .is_err()
    );
    let cancelled = save().await?;
    let weak = Arc::downgrade(&cancelled.0);
    let release = block_worker(driver).await;
    let commands = driver.workers.sender_for(target)?;
    let free = commands.capacity();
    tokio::select! {
        biased;
        result = driver.estimate_checkpoint_restore(&cancelled, target) => panic!("blocked estimate replied: {result:?}"),
        () = std::future::ready(()) => {}
    }
    assert_eq!(commands.capacity() + 1, free, "probe reached the queue");
    drop(cancelled);
    assert!(
        weak.upgrade().is_none(),
        "an abandoned request pinned a checkpoint"
    );
    let mut estimate = Box::pin(driver.estimate_checkpoint_restore(&point, target));
    tokio::select! {
        biased;
        result = &mut estimate => panic!("blocked estimate replied: {result:?}"),
        () = std::future::ready(()) => {}
    }
    assert_eq!(sessions.leases().held(), 0);
    assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
    assert_eq!(
        commands.capacity() + 2,
        free,
        "both probes reached the queue"
    );
    // Advance the parent on the other thread before the probe gets to run.
    step().await?;
    release.send(())?;
    let err = estimate.await.unwrap_err();
    assert!(format!("{err:#}").contains("stale"), "{err:#}");
    assert_eq!(sessions.inspect_placement("active")?, Some(live));
    assert_eq!(sessions.leases().held(), 0);
    assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
    driver
        .close_session(sessions.take_for_close("active")?)
        .await?;
    Ok(())
}

async fn exercise_pinned_peers(storage: SessionTransferStorage) -> anyhow::Result<()> {
    let (_dir, runtime) = checkpoint_workers()?;
    let model = runtime.registry.load("workflow").await?;
    let driver = &model.engine;
    let sessions = &runtime.sessions;
    let primary = WorkerId::PRIMARY;
    let peer = WorkerId::new(1);
    let before = driver
        .register_session(sessions, "parent".into(), Some(primary), None)
        .await?
        .binding;
    let limits = SessionTransferLimits {
        storage,
        ..Default::default()
    };
    let start = driver
        .session_version(&sessions.acquire(before.clone(), "parent")?)
        .await?;
    let initial = driver
        .checkpoint_session_at_version(sessions.clone(), "parent".into(), start, limits)
        .await?;
    assert_eq!(initial.pinned_slot_bytes(), 0);
    assert!(
        driver
            .estimate_checkpoint_restore(&initial, peer)
            .await?
            .groups
            .is_empty()
    );
    let fresh = driver
        .fork_checkpoint(&initial, peer, "fresh".into())
        .await?
        .placement();
    assert_eq!(driver.session_token_count(fresh).await?, 0);
    let first = session_turn(driver, sessions, "fresh", vec![1, 2, 3]).await?;
    driver
        .close_session(sessions.take_for_close("fresh")?)
        .await?;
    assert!(initial.0.owner()?.is_current());
    let reply = session_turn(driver, sessions, "parent", vec![1, 2, 3]).await?;
    assert_eq!(first, reply);
    assert!(!initial.0.owner()?.is_current());
    drop(initial);
    let old = driver
        .session_version(&sessions.acquire(before.clone(), "parent")?)
        .await?;
    let capture = || {
        driver.checkpoint_session_at_version(sessions.clone(), "parent".into(), old.clone(), limits)
    };
    let point = capture().await?;
    assert_eq!(point.storage(), storage);
    assert_eq!(point.pinned_slot_bytes(), 80);
    if storage == SessionTransferStorage::SharedSlots {
        let refusal = driver.park_checkpoint(&point).await.unwrap_err();
        assert!(
            format!("{refusal:#}").contains("Host or Disk"),
            "{refusal:#}"
        );
    }
    assert!(!point.is_parked()?);
    assert_eq!(sessions.inspect_placement("parent")?, Some(before));
    let mut damaged = capture().await?;
    Arc::get_mut(&mut damaged.0)
        .unwrap()
        .transfer
        .truncate_for_test(1)?;
    assert!(
        driver
            .fork_checkpoint(&damaged, peer, "failed".into())
            .await
            .is_err()
    );
    assert!(sessions.inspect_placement("failed")?.is_none());
    drop(damaged);
    let child = driver
        .fork_checkpoint(&point, peer, "child".into())
        .await?
        .placement();
    assert_eq!(driver.session_token_count(child).await?, reply.len());
    let control = session_turn(driver, sessions, "child", vec![1, 2, 3]).await?;
    assert!(point.0.owner()?.is_current());
    let moved = driver.migrate_checkpoint(&point, peer).await?.placement();
    assert_eq!(driver.session_token_count(moved).await?, reply.len());
    assert_eq!(
        sessions.inspect_placement("parent")?,
        Some(driver.binding(moved))
    );
    driver
        .close_session(sessions.take_for_close("child")?)
        .await?;
    fail_owner(driver, peer).await?;
    let recovered = driver.recover_session(&point, primary).await?.placement();
    assert_eq!(driver.session_token_count(recovered).await?, reply.len());
    let lease = sessions.acquire(driver.binding(recovered), "parent")?;
    assert_ne!(driver.session_version(&lease).await?, old);
    drop(lease);
    let actual = session_turn(driver, sessions, "parent", vec![1, 2, 3]).await?;
    assert_eq!(actual, control);
    assert!(!point.0.owner()?.is_current());
    driver
        .close_session(sessions.take_for_close("parent")?)
        .await?;
    Ok(())
}

#[tokio::test]
async fn package_turn_receipts_track_opaque_slots_without_persistence() -> anyhow::Result<()> {
    use nxrt_engine::test_support::workflow_package::{fixture, pack};
    let source = tempfile::tempdir()?;
    let clean = tempfile::tempdir()?;
    let archive = clean.path().join("only.nxrtpackage");
    fixture(source.path())?;
    pack(source.path(), &archive)?;
    source.close()?;
    let runtime =
        crate::Runtime::load_with_config(&archive, Some("workflow".into()), Default::default())?;
    let handle = runtime.registry.load("workflow").await?;
    let driver = &handle.engine;
    let sessions = &runtime.sessions;
    let binding = driver
        .register_session(sessions, "package".into(), None, None)
        .await?
        .binding;
    let lease = || sessions.acquire(binding.clone(), "package").unwrap();
    let start = driver.session_version(&lease()).await?;
    let (first, receipt) = driver
        .generate_at_version(
            lease(),
            start.clone(),
            request(vec![1, 2, 3]),
            ToolCallPolicy::Disabled,
            None,
            GenerationDelivery::Buffered,
        )
        .await?;
    assert_eq!(finish(first).await?.token_ids.as_slice(), [4, 5]);
    let next = receipt.committed_version().unwrap();
    assert_ne!(next, start);
    reject(driver, lease(), start.clone()).await?;
    // A live opaque fork requires branch permission only. The same owner
    // deliberately has no checkpoint codec for its private KV slots.
    let export = |stamp| {
        driver.checkpoint_session_at_version(
            sessions.clone(),
            "package".into(),
            stamp,
            Default::default(),
        )
    };
    assert!(
        export(start.clone())
            .await
            .err()
            .context("stale export")?
            .is::<nxrt_engine::SessionVersionConflict>()
    );
    let disabled = export(next.clone())
        .await
        .err()
        .context("private slots exported")?;
    assert!(
        format!("{disabled:#}").contains("slot_groups.history is private"),
        "{disabled:#}"
    );
    let fork = |version| driver.fork_session(sessions.clone(), lease(), version, "local".into());
    assert!(
        fork(start)
            .await
            .unwrap_err()
            .is::<nxrt_engine::SessionVersionConflict>()
    );
    assert!(sessions.inspect_placement("local")?.is_none());
    fork(next.clone()).await?;
    let branch = session_turn(driver, sessions, "local", vec![1, 2, 3]).await?;
    driver
        .close_session(sessions.take_for_close("local")?)
        .await?;
    let (second, second_receipt) = driver
        .generate_at_version(
            lease(),
            next.clone(),
            request(vec![1, 2, 3]),
            ToolCallPolicy::Disabled,
            None,
            GenerationDelivery::Streaming,
        )
        .await?;
    assert_eq!(branch, [0, 0]);
    assert_eq!(finish(second).await?.token_ids.as_slice(), branch);
    assert_eq!(receipt.committed_version(), Some(next.clone()));
    assert_ne!(second_receipt.committed_version(), Some(next));
    assert_eq!(
        second_receipt.committed_version(),
        Some(driver.session_version(&lease()).await?)
    );
    // Selection is local to the fork domain. No file or export permission is needed.
    let base = driver.session_version(&lease()).await?;
    fork(base.clone()).await?;
    let child = || {
        sessions
            .acquire(sessions.get("local").unwrap().unwrap(), "local")
            .unwrap()
    };
    let stale = driver.session_version(&child()).await?;
    let output = session_turn(driver, sessions, "local", vec![1, 2, 3]).await?;
    let selected = driver.session_version(&child()).await?;
    assert!(
        driver
            .promote_session_at_version(lease(), base.clone(), child(), stale)
            .await
            .unwrap_err()
            .is::<nxrt_engine::SessionVersionConflict>()
    );
    let advanced = driver
        .promote_session_at_version(lease(), base.clone(), child(), selected.clone())
        .await?;
    assert_eq!(sessions.leases().held(), 0);
    assert_eq!(driver.session_version(&lease()).await?, advanced);
    assert_eq!(driver.session_version(&child()).await?, selected);
    assert_eq!(
        driver.session_token_count(binding.placement()).await?,
        branch.len() + 2 + output.len()
    );
    reject(driver, lease(), base).await?;
    driver
        .close_session(sessions.take_for_close("local")?)
        .await?;
    // Private slots can outlive a closed candidate without portable export.
    let undo = driver
        .pin_session_at_version(lease(), advanced.clone())
        .await?;
    fork(advanced.clone()).await?;
    session_turn(driver, sessions, "local", vec![1, 2, 3]).await?;
    let tip = driver.session_version(&child()).await?;
    let chosen = driver.pin_session_at_version(child(), tip).await?;
    let count = driver.session_token_count(child().placement()).await?;
    driver
        .close_session(sessions.take_for_close("local")?)
        .await?;
    chosen
        .fork(driver, sessions.clone(), "private".into())
        .await?;
    let private = sessions.get("private")?.unwrap();
    assert_eq!(
        driver.session_token_count(private.placement()).await?,
        count
    );
    driver
        .close_session(sessions.take_for_close("private")?)
        .await?;
    let next = chosen.promote_at_version(driver, lease(), advanced).await?;
    assert_eq!(
        driver.session_token_count(binding.placement()).await?,
        count
    );
    undo.restore_at_version(driver, lease(), next).await?;
    assert_eq!(
        driver.session_token_count(binding.placement()).await?,
        branch.len() + 2 + output.len()
    );
    driver
        .close_session(sessions.take_for_close("package")?)
        .await?;
    Ok(())
}

#[tokio::test]
async fn pinned_fork_serving_checks_registry_reused_names_and_cancelled_publication()
-> anyhow::Result<()> {
    for driver in [portable_decoder(2)?, portable_driver(2)?] {
        let sessions = SessionRegistry::new(2);
        let open =
            || driver.register_session(&sessions, "source".into(), Some(WorkerId::PRIMARY), None);
        let parent = open().await?.binding;
        let mut prompt = vec![1, 2, 3];
        prompt.extend(session_turn(&driver, &sessions, "source", prompt.clone()).await?);
        let lease = || sessions.acquire(parent.clone(), "source").unwrap();
        let version = driver.session_version(&lease()).await?;
        let saved = driver
            .pin_session_at_version(lease(), version.clone())
            .await?;
        prompt.push(1);
        let oracle = session_turn(&driver, &sessions, "source", prompt.clone()).await?;
        driver
            .close_session(sessions.take_for_close("source")?)
            .await?;
        let replacement = open().await?.binding;
        let current = || sessions.acquire(replacement.clone(), "source").unwrap();
        let base = driver.session_version(&current()).await?;
        assert_ne!(base, version);
        let foreign = SessionRegistry::new(1);
        let err = saved
            .fork(&driver, foreign.clone(), "cut".into())
            .await
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("another session registry"),
            "{err:#}"
        );
        assert_eq!(foreign.len(), 0);
        let fork = || saved.fork(&driver, sessions.clone(), "cut".into());
        let release = block_worker(&driver).await;
        let mut pending = Box::pin(fork());
        tokio::select! {
            biased;
            done = &mut pending => panic!("blocked owner replied {done:?}"),
            _ = tokio::task::yield_now() => {}
        }
        drop(pending);
        release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(sessions.len(), 1);
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 1);
        let publication = fork().await?;
        assert!(
            saved
                .fork(&driver, sessions.clone(), "extra".into())
                .await
                .is_err()
        );
        let child = sessions.get("cut")?.unwrap();
        assert_eq!(child.placement().worker, parent.placement().worker);
        assert_eq!(child.placement(), publication.placement());
        let child_lease = || sessions.acquire(child.clone(), "cut").unwrap();
        assert_eq!(
            driver.session_version(&child_lease()).await?,
            *publication.version()
        );
        assert_eq!(
            session_turn(&driver, &sessions, "cut", prompt).await?,
            oracle
        );
        let tip = driver.session_version(&child_lease()).await?;
        assert_ne!(tip, *publication.version());
        assert!(
            driver
                .promote_session_at_version(current(), base.clone(), child_lease(), tip)
                .await
                .is_err()
        );
        assert_eq!(driver.session_version(&current()).await?, base);
        for id in ["cut", "source"] {
            driver.close_session(sessions.take_for_close(id)?).await?;
        }
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
    }
    Ok(())
}

#[tokio::test]
async fn leased_session_path_keeps_every_intermediate_until_the_decision() -> anyhow::Result<()> {
    for driver in [portable_decoder(1)?, portable_driver(1)?] {
        for pinned in [false, true] {
            let sessions = SessionRegistry::new(4);
            let root = driver
                .register_session(&sessions, "root".into(), None, None)
                .await?
                .binding;
            let lease = |name: &str| {
                sessions
                    .acquire(sessions.get(name).unwrap().unwrap(), name)
                    .unwrap()
            };
            let mut prompt = vec![1, 2, 3];
            prompt.extend(session_turn(&driver, &sessions, "root", prompt.clone()).await?);
            let base = driver.session_version(&lease("root")).await?;
            driver
                .fork_session(
                    sessions.clone(),
                    lease("root"),
                    base.clone(),
                    "draft".into(),
                )
                .await?;
            let draft = driver.session_version(&lease("draft")).await?;
            driver
                .fork_session(
                    sessions.clone(),
                    lease("draft"),
                    draft.clone(),
                    "revision".into(),
                )
                .await?;
            let revision = driver.session_version(&lease("revision")).await?;
            driver
                .fork_session(
                    sessions.clone(),
                    lease("revision"),
                    revision.clone(),
                    "leaf".into(),
                )
                .await?;
            prompt.push(1);
            prompt.extend(session_turn(&driver, &sessions, "leaf", prompt.clone()).await?);
            let tip = driver.session_version(&lease("leaf")).await?;
            let accepted = driver
                .session_token_count(lease("leaf").placement())
                .await?;
            let pin = if pinned {
                let cut = driver
                    .pin_session_at_version(lease("leaf"), tip.clone())
                    .await?;
                driver
                    .close_session(sessions.take_for_close("leaf")?)
                    .await?;
                Some(cut)
            } else {
                None
            };
            let choose = || async {
                let path = vec![
                    (lease("draft"), draft.clone()),
                    (lease("revision"), revision.clone()),
                ];
                if let Some(saved) = &pin {
                    saved
                        .promote_path_at_version(&driver, lease("root"), base.clone(), path)
                        .await
                } else {
                    driver
                        .promote_session_path_at_version(
                            lease("root"),
                            base.clone(),
                            path,
                            lease("leaf"),
                            tip.clone(),
                        )
                        .await
                }
            };
            // Drop the receiver before dispatch and, separately, after the
            // worker commits but before the caller reads the result.
            for cancel in [true, false] {
                let release = block_worker(&driver).await;
                let mut pending = Box::pin(choose());
                tokio::select! {
                    biased;
                    done = &mut pending => panic!("blocked owner replied {done:?}"),
                    _ = tokio::task::yield_now() => {}
                }
                let mut reply = Some(pending);
                if cancel {
                    drop(reply.take());
                }
                assert_eq!(sessions.leases().held(), if pinned { 3 } else { 4 });
                for name in ["root", "draft", "revision"] {
                    assert!(sessions.take_for_close(name).is_err());
                }
                release.send(()).unwrap();
                wait_for_prior_commands(&driver).await;
                drop(reply);
                assert_eq!(sessions.leases().held(), 0);
                let current = driver.session_version(&lease("root")).await?;
                assert_eq!(current == base, cancel);
                assert_eq!(driver.session_version(&lease("draft")).await?, draft);
                assert_eq!(driver.session_version(&lease("revision")).await?, revision);
                if !pinned {
                    assert_eq!(driver.session_version(&lease("leaf")).await?, tip);
                }
            }
            assert_eq!(
                driver.session_token_count(root.placement()).await?,
                accepted
            );
            assert!(
                choose()
                    .await
                    .unwrap_err()
                    .is::<nxrt_engine::SessionVersionConflict>()
            );
            assert_eq!(sessions.leases().held(), 0);
            if let Some(saved) = &pin {
                saved.fork(&driver, sessions.clone(), "leaf".into()).await?;
            }
            prompt.push(2);
            let expected = session_turn(&driver, &sessions, "leaf", prompt.clone()).await?;
            assert_eq!(
                session_turn(&driver, &sessions, "root", prompt).await?,
                expected
            );
            for name in ["leaf", "revision", "draft", "root"] {
                driver.close_session(sessions.take_for_close(name)?).await?;
            }
            assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn leased_session_path_rejects_unrelated_guards_and_stale_turns() -> anyhow::Result<()> {
    for driver in [portable_decoder(2)?, portable_driver(2)?] {
        let sessions = SessionRegistry::new(4);
        let foreign = SessionRegistry::new(1);
        let lease = |name: &str| {
            sessions
                .acquire(sessions.get(name).unwrap().unwrap(), name)
                .unwrap()
        };
        for (name, worker) in [("root", WorkerId::PRIMARY), ("remote", WorkerId::new(1))] {
            let registration = driver
                .register_session(&sessions, name.into(), Some(worker), None)
                .await?;
            assert!(registration.evicted.is_none());
        }
        session_turn(&driver, &sessions, "root", vec![1, 2, 3]).await?;
        let base = driver.session_version(&lease("root")).await?;
        driver
            .fork_session(
                sessions.clone(),
                lease("root"),
                base.clone(),
                "child".into(),
            )
            .await?;
        let child = driver.session_version(&lease("child")).await?;
        driver
            .fork_session(
                sessions.clone(),
                lease("child"),
                child.clone(),
                "leaf".into(),
            )
            .await?;
        let tip = driver.session_version(&lease("leaf")).await?;
        let saved = driver
            .pin_session_at_version(lease("leaf"), tip.clone())
            .await?;
        let choose = |guard, stamp| {
            driver.promote_session_path_at_version(
                lease("root"),
                base.clone(),
                vec![(guard, stamp)],
                lease("leaf"),
                tip.clone(),
            )
        };
        let remote = driver.session_version(&lease("remote")).await?;
        assert_eq!(base.session_id(), remote.session_id());
        let err = choose(lease("remote"), remote).await.unwrap_err();
        assert!(err.to_string().contains("same worker"), "{err:#}");
        let binding = sessions.get("child")?.unwrap();
        let other = || {
            foreign
                .acquire_unpublished(binding.clone(), "wrong")
                .unwrap()
        };
        let err = choose(other(), child.clone()).await.unwrap_err();
        assert!(err.to_string().contains("another registry"), "{err:#}");
        let err = saved
            .promote_path_at_version(
                &driver,
                lease("root"),
                base.clone(),
                vec![(other(), child.clone())],
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("another registry"), "{err:#}");
        assert_eq!(foreign.leases().held(), 0);
        let err = choose(lease("child"), tip.clone()).await.unwrap_err();
        assert!(err.is::<nxrt_engine::SessionVersionConflict>());
        // Selecting identical contents changes only the child's revision.
        let changed = saved
            .promote_at_version(&driver, lease("child"), child.clone())
            .await?;
        let err = choose(lease("child"), child).await.unwrap_err();
        assert!(err.is::<nxrt_engine::SessionVersionConflict>());
        assert!(choose(lease("child"), changed.clone()).await.is_err());
        assert_eq!(sessions.leases().held(), 0);
        assert_eq!(driver.session_version(&lease("root")).await?, base);
        assert_eq!(driver.session_version(&lease("child")).await?, changed);
        assert_eq!(driver.session_version(&lease("leaf")).await?, tip);
        // A fresh descendant of the current revision can still win.
        driver
            .close_session(sessions.take_for_close("leaf")?)
            .await?;
        driver
            .fork_session(
                sessions.clone(),
                lease("child"),
                changed.clone(),
                "leaf".into(),
            )
            .await?;
        let fresh = driver.session_version(&lease("leaf")).await?;
        let committed = driver
            .promote_session_path_at_version(
                lease("root"),
                base.clone(),
                vec![(lease("child"), changed.clone())],
                lease("leaf"),
                fresh,
            )
            .await?;
        assert_ne!(committed, base);
        assert_eq!(driver.session_version(&lease("root")).await?, committed);
        assert_eq!(driver.session_version(&lease("child")).await?, changed);
        assert_eq!(sessions.leases().held(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn local_pin_selects_closed_candidates_and_rejects_stale_or_foreign_targets()
-> anyhow::Result<()> {
    for driver in [portable_decoder(2)?, portable_driver(2)?] {
        let registry = SessionRegistry::new(3);
        let parent = driver
            .register_session(&registry, "parent".into(), Some(WorkerId::PRIMARY), None)
            .await?
            .binding;
        let peer = driver
            .register_session(&registry, "other".into(), Some(WorkerId::new(1)), None)
            .await?
            .binding;
        assert_eq!(
            parent.placement().engine_session_id,
            peer.placement().engine_session_id
        );
        let lease = || registry.acquire(parent.clone(), "parent").unwrap();
        let remote = || registry.acquire(peer.clone(), "other").unwrap();
        let mut prompt = vec![1, 2, 3];
        prompt.extend(session_turn(&driver, &registry, "parent", prompt.clone()).await?);
        let count = driver.session_token_count(parent.placement()).await?;
        let base = driver.session_version(&lease()).await?;
        let undo = driver.pin_session_at_version(lease(), base.clone()).await?;
        let foreign = driver.session_version(&remote()).await?;
        assert!(
            undo.restore_at_version(&driver, remote(), foreign.clone())
                .await
                .is_err()
        );
        assert_eq!(driver.session_version(&remote()).await?, foreign);
        driver
            .fork_session(registry.clone(), lease(), base.clone(), "candidate".into())
            .await?;
        let child = || {
            registry
                .acquire(registry.get("candidate").unwrap().unwrap(), "candidate")
                .unwrap()
        };
        let first = driver.session_version(&child()).await?;
        prompt.push(1);
        prompt.extend(session_turn(&driver, &registry, "candidate", prompt.clone()).await?);
        let tip = driver.session_version(&child()).await?;
        assert!(
            driver
                .pin_session_at_version(child(), first)
                .await
                .unwrap_err()
                .is::<nxrt_engine::SessionVersionConflict>()
        );
        let pin = driver.pin_session_at_version(child(), tip.clone()).await?;
        assert_eq!(pin.version(), &tip);
        let accepted = driver.session_token_count(child().placement()).await?;
        prompt.push(2);
        let oracle = session_turn(&driver, &registry, "candidate", prompt.clone()).await?;
        driver
            .close_session(registry.take_for_close("candidate")?)
            .await?;
        assert_eq!(registry.leases().held(), 0);
        assert!(
            pin.restore_at_version(&driver, lease(), base.clone())
                .await
                .is_err()
        );
        let chosen = pin
            .promote_at_version(&driver, lease(), base.clone())
            .await?;
        assert_eq!(driver.session_version(&lease()).await?, chosen);
        assert_eq!(
            driver.session_token_count(parent.placement()).await?,
            accepted
        );
        assert_eq!(
            session_turn(&driver, &registry, "parent", prompt).await?,
            oracle
        );
        let now = driver.session_version(&lease()).await?;
        assert!(
            undo.restore_at_version(&driver, lease(), chosen)
                .await
                .unwrap_err()
                .is::<nxrt_engine::SessionVersionConflict>()
        );
        let rolled = undo.restore_at_version(&driver, lease(), now).await?;
        assert_ne!(rolled, base);
        assert!(
            pin.promote_at_version(&driver, lease(), rolled.clone())
                .await
                .is_err()
        );
        assert_eq!(driver.session_version(&lease()).await?, rolled);
        assert_eq!(driver.session_token_count(parent.placement()).await?, count);
        for id in ["parent", "other"] {
            driver.close_session(registry.take_for_close(id)?).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn local_pin_capacity_follows_last_clone_and_owner_lifetime() -> anyhow::Result<()> {
    for driver in [portable_decoder(1)?, portable_driver(1)?] {
        let registry = SessionRegistry::new(1);
        let owner = driver
            .register_session(&registry, "only".into(), None, None)
            .await?
            .binding;
        let lease = || registry.acquire(owner.clone(), "only").unwrap();
        session_turn(&driver, &registry, "only", vec![1, 2, 3]).await?;
        let version = driver.session_version(&lease()).await?;
        let capacity = lease().local_pin_capacity().clone();
        let capture = || driver.pin_session_at_version(lease(), version.clone());
        let first = capture().await?;
        let wrong =
            crate::lease::SessionLeases::with_shards(1).acquire(owner.clone(), "foreign")?;
        let refusal = first
            .restore_at_version(&driver, wrong, version.clone())
            .await
            .unwrap_err();
        assert!(format!("{refusal:#}").contains("another session registry"));
        assert_eq!(driver.session_version(&lease()).await?, version);
        let keep = first.clone();
        drop(first);
        assert_eq!(capacity.available_permits(), 0);
        let err = capture().await.unwrap_err();
        assert!(format!("{err:#}").contains("pin capacity"), "{err:#}");
        assert_eq!(registry.leases().held(), 0);
        // Exhaust every ordinary send permit without sending another command.
        // Final release must still wake the idle owner and refund the slot.
        let commands = driver.workers.primary_sender()?;
        let permits = commands
            .reserve_many(commands.max_capacity())
            .await
            .unwrap();
        assert_eq!(commands.capacity(), 0);
        drop(keep);
        let credit = tokio::time::timeout(Duration::from_secs(5), capacity.acquire()).await??;
        drop(credit);
        drop(permits);
        let retained = capture().await?;
        driver
            .close_session(registry.take_for_close("only")?)
            .await?;
        assert_eq!(capacity.available_permits(), 0);
        driver.shutdown();
        assert_eq!(capacity.available_permits(), 1);
        assert_eq!(retained.version(), &version);
    }
    Ok(())
}

#[tokio::test]
async fn local_pin_concurrent_release_reclaims_all_slots_with_a_full_queue() -> anyhow::Result<()> {
    const PINS: usize = 8;
    let driver = portable_decoder(1)?;
    let registry = SessionRegistry::new(PINS);
    let owner = driver
        .register_session(&registry, "only".into(), None, None)
        .await?
        .binding;
    let lease = || registry.acquire(owner.clone(), "only").unwrap();
    session_turn(&driver, &registry, "only", vec![1, 2, 3]).await?;
    let version = driver.session_version(&lease()).await?;
    let capacity = lease().local_pin_capacity().clone();
    let mut cuts = Vec::new();
    for _ in 0..PINS {
        cuts.push(
            driver
                .pin_session_at_version(lease(), version.clone())
                .await?,
        );
    }
    assert_eq!(capacity.available_permits(), 0);
    let release = block_worker(&driver).await;
    let commands = driver.workers.primary_sender()?;
    let permits = commands
        .reserve_many(commands.max_capacity())
        .await
        .unwrap();
    let ready = std::sync::Barrier::new(PINS);
    std::thread::scope(|scope| {
        for cut in cuts {
            let barrier = &ready;
            scope.spawn(move || {
                barrier.wait();
                drop(cut);
            });
        }
    });
    assert_eq!(capacity.available_permits(), 0);
    release.send(()).unwrap();
    let all =
        tokio::time::timeout(Duration::from_secs(5), capacity.acquire_many(PINS as u32)).await??;
    drop(all);
    drop(permits);
    assert_eq!(driver.session_version(&lease()).await?, version);
    driver
        .close_session(registry.take_for_close("only")?)
        .await?;
    Ok(())
}

#[tokio::test]
async fn local_pin_disconnect_respects_lease_and_publication_boundary() -> anyhow::Result<()> {
    let driver = portable_driver(1)?;
    let sessions = SessionRegistry::new(1);
    let owner = driver
        .register_session(&sessions, "s".into(), None, None)
        .await?
        .binding;
    let lease = || sessions.acquire(owner.clone(), "s").unwrap();
    session_turn(&driver, &sessions, "s", vec![1, 2, 3]).await?;
    let initial = driver.session_version(&lease()).await?;
    let capacity = lease().local_pin_capacity().clone();
    let release = block_worker(&driver).await;
    let mut capture = Box::pin(driver.pin_session_at_version(lease(), initial.clone()));
    tokio::select! {
        biased;
        done = &mut capture => panic!("blocked owner replied {done:?}"),
        _ = tokio::task::yield_now() => {}
    }
    drop(capture);
    assert_eq!(sessions.leases().held(), 1);
    release.send(()).unwrap();
    wait_for_prior_commands(&driver).await;
    assert_eq!(capacity.available_permits(), 1);
    let saved = driver
        .pin_session_at_version(lease(), initial.clone())
        .await?;
    let count = driver.session_token_count(owner.placement()).await?;
    session_turn(&driver, &sessions, "s", vec![2, 3]).await?;
    let advanced = driver.session_version(&lease()).await?;
    assert_ne!(driver.session_token_count(owner.placement()).await?, count);
    for cancel_before_admission in [true, false] {
        let release = block_worker(&driver).await;
        let mut pending = Box::pin(saved.restore_at_version(&driver, lease(), advanced.clone()));
        tokio::select! {
            biased;
            done = &mut pending => panic!("blocked owner replied {done:?}"),
            _ = tokio::task::yield_now() => {}
        }
        let mut reply = Some(pending);
        if cancel_before_admission {
            drop(reply.take());
        }
        assert_eq!(sessions.leases().held(), 1);
        release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        drop(reply);
        assert_eq!(sessions.leases().held(), 0);
        let current = driver.session_version(&lease()).await?;
        assert_eq!(current == advanced, cancel_before_admission);
        assert_ne!(current, initial);
    }
    assert_eq!(driver.session_token_count(owner.placement()).await?, count);
    fail_owner(&driver, WorkerId::PRIMARY).await?;
    assert_eq!(capacity.available_permits(), 1);
    assert_eq!(saved.version(), &initial);
    Ok(())
}

#[tokio::test]
async fn versioned_fork_and_checkpoint_reject_rewrites_and_foreign_owners() -> anyhow::Result<()> {
    use nxrt_engine::SessionVersionConflict;
    for driver in [portable_decoder(2)?, portable_driver(2)?] {
        let registry = SessionRegistry::new(3);
        let open = |id: &str, worker| {
            driver.register_session(&registry, id.to_owned(), Some(worker), None)
        };
        let parent = open("parent", WorkerId::PRIMARY).await?.binding;
        let other = open("other", WorkerId::new(1)).await?.binding;
        assert_eq!(
            parent.placement().engine_session_id,
            other.placement().engine_session_id
        );
        let lease = || registry.acquire(parent.clone(), "parent").unwrap();
        let fork = |stamp| driver.fork_session(registry.clone(), lease(), stamp, "local".into());
        let save = |stamp| {
            driver.checkpoint_session_at_version(
                registry.clone(),
                "parent".into(),
                stamp,
                Default::default(),
            )
        };
        let first = vec![1, 2, 3];
        session_turn(&driver, &registry, "parent", first.clone()).await?;
        session_turn(&driver, &registry, "other", first).await?;
        let foreign = driver
            .session_version(&registry.acquire(other, "other")?)
            .await?;
        let base = driver.session_version(&lease()).await?;
        let at = driver.session_token_count(parent.placement()).await?;
        let mut prompt = vec![1, 3, 2];
        prompt.extend(session_turn(&driver, &registry, "parent", prompt.clone()).await?);
        if matches!(base, SessionVersion::Native(_)) {
            assert_eq!(driver.session_token_count(parent.placement()).await?, at);
        }
        let current = driver.session_version(&lease()).await?;
        assert_ne!(current, base);
        for rejected in [base, foreign] {
            assert!(
                fork(rejected.clone())
                    .await
                    .unwrap_err()
                    .is::<SessionVersionConflict>()
            );
            let error = save(rejected)
                .await
                .err()
                .context("stale checkpoint published")?;
            assert!(error.is::<SessionVersionConflict>(), "{error:#}");
            assert_eq!(registry.leases().held(), 0);
            assert!(registry.inspect_placement("local")?.is_none());
            assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 1);
            assert_eq!(driver.session_version(&lease()).await?, current);
        }

        // The refused attempts leave the last slot and the name reusable.
        fork(current.clone()).await?;
        let local = registry.inspect_placement("local")?.unwrap();
        let sibling = driver
            .session_version(&registry.acquire(local, "local")?)
            .await?;
        assert!(
            save(sibling)
                .await
                .err()
                .context("wrong owner captured")?
                .is::<SessionVersionConflict>()
        );
        let point = save(current).await?;
        driver
            .close_session(registry.take_for_close("other")?)
            .await?;
        driver
            .fork_checkpoint(&point, WorkerId::new(1), "peer".into())
            .await?;
        prompt.push(1);
        let a = session_turn(&driver, &registry, "local", prompt.clone()).await?;
        let b = session_turn(&driver, &registry, "peer", prompt.clone()).await?;
        assert!(point.0.owner()?.is_current());
        let control = session_turn(&driver, &registry, "parent", prompt).await?;
        assert_eq!(a, control);
        assert_eq!(b, control);
        assert!(!point.0.owner()?.is_current());
        for id in ["local", "peer", "parent"] {
            driver.close_session(registry.take_for_close(id)?).await?;
        }
        driver.shutdown();
    }
    Ok(())
}
