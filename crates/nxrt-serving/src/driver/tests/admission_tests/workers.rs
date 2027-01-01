use super::*;

#[test]
fn engine_worker_state_is_structurally_not_send() {
    const {
        assert!(
            !IsSend::<EngineWorkerState<()>>::VALUE,
            "engine worker state must not cross threads"
        );
    }
}

#[tokio::test]
async fn scoped_serving_preserves_partition_through_batch_and_backfill() -> anyhow::Result<()> {
    use GenerationDelivery::{Buffered, Streaming};
    let model =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let (driver, ()) = EngineDriver::start(
        move || {
            let engine = Engine::from_dir(
                &model,
                nxrt_engine::EngineConfig {
                    native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                    native_decode_batch: Some(2),
                    native_max_sessions: 1,
                    kv_cache_ram_bytes: Some(1 << 20),
                    kv_cache_disk_bytes: Some(0),
                    kv_cache_block_tokens: Some(3),
                    ..Default::default()
                },
            )?;
            Ok((engine, ()))
        },
        2,
        8,
        Arc::new(Default::default()),
    )?;
    assert_eq!(driver.batching().effective_max_batch, 2);
    let a = nxrt_engine::PrefixCacheScope::new([0; 32]);
    let b = nxrt_engine::PrefixCacheScope::new([1; 32]);
    let owner = driver.open_session(None, Some(a)).await?;
    let leases = crate::lease::SessionLeases::with_shards(1);
    let acquire = || {
        leases
            .acquire(driver.binding(owner), "scoped-serving")
            .unwrap()
    };
    let request = |len: u32| {
        let mut req =
            GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds((1..=len).collect()));
        req.options.greedy = true;
        req.options.stop_on_eos = false;
        req.options.max_new_tokens = 2;
        req
    };
    let submit = |scope, len, mode| {
        driver.submit_in_scope(scope, request(len), ToolCallPolicy::Disabled, mode, None)
    };
    let named = |len| {
        driver.generate_on(
            Some(acquire()),
            request(len),
            ToolCallPolicy::Disabled,
            None,
            Buffered,
            None,
        )
    };
    let seed = finish(named(7).await?).await?;
    let version = driver.session_version(&acquire()).await?;
    // A lone streaming request must work even at the named-session limit.
    let single = finish(submit(a, 7, Streaming).await?).await?;
    assert_eq!(single.prefix_cache_hit_len, 6);
    assert_eq!(single.token_ids, seed.token_ids);
    assert_eq!(single.retained_cache_tokens, 0);

    // Guarantee that a two-slot batch sees the first pair together.
    // The queued third request is unscoped, distinct even from [0; 32].
    let release = block_worker(&driver).await;
    let extension = submit(a, 10, Buffered).await?;
    let isolated = submit(b, 7, Streaming).await?;
    let default = driver
        .generate_on(
            None,
            request(4),
            ToolCallPolicy::Disabled,
            None,
            Buffered,
            None,
        )
        .await?;
    release.send(())?;
    let extension = finish(extension).await?;
    assert_eq!(extension.prefix_cache_hit_len, 6);
    let isolated = finish(isolated).await?;
    assert_eq!(isolated.prefix_cache_hit_len, 0);
    assert_eq!(isolated.token_ids, seed.token_ids);
    assert_eq!(finish(default).await?.prefix_cache_hit_len, 0);
    assert_eq!(driver.session_version(&acquire()).await?, version);
    let peer = finish(submit(b, 10, Buffered).await?).await?;
    assert_eq!(peer.prefix_cache_hit_len, 6);
    assert_eq!(peer.token_ids, extension.token_ids);
    let resumed = finish(named(10).await?).await?;
    assert_eq!(resumed.prefix_cache_hit_len, 9);
    assert_eq!(resumed.token_ids, extension.token_ids);
    driver.shutdown();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn versioned_native_turns_validate_the_leased_owner_before_admission() -> anyhow::Result<()> {
    use GenerationDelivery::{Buffered, Streaming};
    use nxrt_engine::{GeneratePrompt, SessionPromptMode};

    let driver = two_native_workers();
    let a = driver.open_session(None, None).await?;
    let b = driver.open_session(None, None).await?;
    let peer = driver.open_session(Some(a.worker), None).await?;
    assert_eq!(a.engine_session_id, b.engine_session_id);
    assert_ne!(a.engine_session_id, peer.engine_session_id);
    let leases = crate::lease::SessionLeases::with_shards(1);
    let acquire = |placement| {
        leases
            .acquire(driver.binding(placement), "version-test")
            .unwrap()
    };
    let base = driver.session_version(&acquire(a)).await?;
    let mut append = warmup_request();
    append.options.session_prompt_mode = SessionPromptMode::Append;
    append.options.greedy = true;
    append.options.stop_on_eos = false;
    let (first, receipt) = driver
        .generate_at_version(
            acquire(a),
            base.clone(),
            append.clone(),
            ToolCallPolicy::Disabled,
            None,
            Buffered,
        )
        .await?;
    let initial = finish(first).await?;
    assert_eq!(driver.session_token_count(a).await?, 2);
    let after = receipt.committed_version().unwrap();
    assert_ne!(after, base);
    assert_eq!(driver.session_version(&acquire(a)).await?, after);

    let mut ambiguous = append.clone();
    ambiguous.prompt = GeneratePrompt::Text("unknown token boundary".into());
    let mut full = append.clone();
    full.options.session_prompt_mode = SessionPromptMode::Full;
    for (target, stamp, request, expected) in [
        // Same local id, generation and revision. Only the owner differs.
        (
            b,
            base.clone(),
            append.clone(),
            DriverFailureKind::SessionConflict,
        ),
        (
            peer,
            after.clone(),
            append.clone(),
            DriverFailureKind::SessionConflict,
        ),
        (a, base, full, DriverFailureKind::SessionConflict),
        (
            a,
            after.clone(),
            ambiguous,
            DriverFailureKind::InvalidRequest,
        ),
    ] {
        let (turn, rejected) = driver
            .generate_at_version(
                acquire(target),
                stamp,
                request,
                ToolCallPolicy::Disabled,
                None,
                Streaming,
            )
            .await?;
        assert_eq!(turn.admission.await?.unwrap_err().kind, expected);
        let mut events = turn.events;
        assert!(
            matches!(events.recv().await, Some(DriverEvent::Error(err)) if err.kind == expected)
        );
        assert!(events.recv().await.is_none());
        assert_eq!(rejected.committed_version(), None);
        if expected == DriverFailureKind::SessionConflict {
            assert!(matches!(rejected.outcome(), Some(TurnOutcome::Conflict)));
        } else {
            assert!(matches!(
                rejected.outcome(),
                Some(TurnOutcome::FailedUnchanged)
            ));
        }
        assert_eq!(leases.held(), 0);
        assert_eq!(driver.session_version(&acquire(a)).await?, after);
    }
    assert_eq!(driver.session_token_count(b).await?, 0);
    assert_eq!(driver.session_token_count(peer).await?, 0);

    let (next, second) = driver
        .generate_at_version(
            acquire(a),
            after.clone(),
            append.clone(),
            ToolCallPolicy::Disabled,
            None,
            Streaming,
        )
        .await?;
    let result = finish(next).await?;
    assert_eq!(driver.session_token_count(a).await?, 4);
    let current = second.committed_version().unwrap();
    assert_ne!(after, current);
    assert_eq!(receipt.committed_version(), Some(after.clone()));
    assert_eq!(driver.session_version(&acquire(a)).await?, current);

    // Ordinary submissions always reconcile a complete prompt, even
    // when a caller left Append set. Use a fresh peer as the oracle.
    let mut fresh = append.clone();
    fresh.prompt = GeneratePrompt::TokenIds(vec![0, initial.token_ids[0], 0]);
    let reference = finish(
        driver
            .generate_on(
                Some(acquire(b)),
                fresh,
                ToolCallPolicy::Disabled,
                None,
                Buffered,
                None,
            )
            .await?,
    )
    .await?;
    assert_eq!(result.token_ids.as_slice(), reference.token_ids.as_slice());
    let replaced = finish(
        driver
            .generate_on(
                Some(acquire(a)),
                append,
                ToolCallPolicy::Disabled,
                None,
                Buffered,
                None,
            )
            .await?,
    )
    .await?;
    assert_eq!(replaced.token_ids.as_slice(), initial.token_ids.as_slice());
    assert_eq!(driver.session_token_count(a).await?, 2);
    let equal_length = driver.session_version(&acquire(a)).await?;
    assert_ne!(equal_length, after);
    let (stale, refused) = driver
        .generate_at_version(
            acquire(a),
            after,
            warmup_request(),
            ToolCallPolicy::Disabled,
            None,
            Buffered,
        )
        .await?;
    assert_eq!(
        stale.admission.await?.unwrap_err().kind,
        DriverFailureKind::SessionConflict
    );
    assert_eq!(refused.committed_version(), None);
    assert_eq!(driver.session_version(&acquire(a)).await?, equal_length);
    let mut edit = warmup_request();
    edit.prompt = GeneratePrompt::TokenIds(vec![1, 0]);
    edit.options.session_prompt_mode = SessionPromptMode::Full;
    let (replacement, accepted) = driver
        .generate_at_version(
            acquire(a),
            equal_length,
            edit,
            ToolCallPolicy::Disabled,
            None,
            Buffered,
        )
        .await?;
    finish(replacement).await?;
    assert_eq!(driver.session_token_count(a).await?, 3);
    assert_eq!(
        accepted.committed_version(),
        Some(driver.session_version(&acquire(a)).await?)
    );
    driver.shutdown();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_promotion_refuses_distinct_workers_with_colliding_ids() -> anyhow::Result<()> {
    let driver = two_native_workers();
    let a = driver.open_session(None, None).await?;
    let b = driver.open_session(None, None).await?;
    assert_ne!(a.worker, b.worker);
    assert_eq!(a.engine_session_id, b.engine_session_id);
    let leases = crate::lease::SessionLeases::with_shards(1);
    let acquire = |placement| {
        leases
            .acquire(driver.binding(placement), "promotion")
            .unwrap()
    };
    let parent = decoder_stamp(driver.session_version(&acquire(a)).await?);
    let child = decoder_stamp(driver.session_version(&acquire(b)).await?);
    let refusal = driver
        .promote_session_at_version(
            acquire(a),
            nxrt_engine::SessionVersion::Native(parent),
            acquire(b),
            nxrt_engine::SessionVersion::Native(child),
        )
        .await
        .unwrap_err();
    assert!(refusal.to_string().contains("same worker"), "{refusal:#}");
    assert_eq!(leases.held(), 0);
    assert_eq!(
        decoder_stamp(driver.session_version(&acquire(a)).await?),
        parent
    );
    assert_eq!(
        decoder_stamp(driver.session_version(&acquire(b)).await?),
        child
    );
    driver.shutdown();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn disconnected_versioned_turn_releases_queued_lease_without_advancing() -> anyhow::Result<()>
{
    let driver = two_native_workers();
    let a = driver.open_session(Some(WorkerId::PRIMARY), None).await?;
    let leases = crate::lease::SessionLeases::with_shards(1);
    let acquire = || leases.acquire(driver.binding(a), "queued-turn").unwrap();
    let base = driver.session_version(&acquire()).await?;
    for delivery in [GenerationDelivery::Buffered, GenerationDelivery::Streaming] {
        let release = block_worker(&driver).await;
        let (turn, receipt) = driver
            .generate_at_version(
                acquire(),
                base.clone(),
                warmup_request(),
                ToolCallPolicy::Disabled,
                None,
                delivery,
            )
            .await?;
        drop(turn);
        assert_eq!(leases.held(), 1);
        release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(leases.held(), 0);
        assert_eq!(receipt.committed_version(), None);
        assert_eq!(driver.session_version(&acquire()).await?, base);
        assert_eq!(driver.session_token_count(a).await?, 0);
    }
    driver.shutdown();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_native_workers_run_distinct_sessions_concurrently_with_colliding_local_ids() {
    let driver = two_native_workers();

    let first = driver
        .open_session(None, None)
        .await
        .expect("first session");
    let second = driver
        .open_session(None, None)
        .await
        .expect("second session");
    assert_eq!(first.worker, WorkerId::new(0));
    assert_eq!(second.worker, WorkerId::new(1));
    assert_eq!(
        first.engine_session_id, second.engine_session_id,
        "worker-local session ids may collide; placement keeps them distinct"
    );

    let barrier = Arc::new(std::sync::Barrier::new(2));
    let mut request = GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(vec![1]));
    request.options.max_new_tokens = 2;
    request.options.stop_on_eos = false;
    let (first_tx, first_rx) = std::sync::mpsc::sync_channel(1);
    let (second_tx, second_rx) = std::sync::mpsc::sync_channel(1);
    driver
        .workers
        .sender_for(first.worker)
        .unwrap()
        .send(DriverCommand::BarrierGenerate {
            session_id: first.engine_session_id,
            barrier: Arc::clone(&barrier),
            request: Box::new(request.clone()),
            response: first_tx,
        })
        .await
        .unwrap();
    driver
        .workers
        .sender_for(second.worker)
        .unwrap()
        .send(DriverCommand::BarrierGenerate {
            session_id: second.engine_session_id,
            barrier,
            request: Box::new(request),
            response: second_tx,
        })
        .await
        .unwrap();

    let deadline = Duration::from_secs(10);
    assert!(
        first_rx
            .recv_timeout(deadline)
            .expect("worker 0 crossed the barrier")
            .is_ok()
    );
    assert!(
        second_rx
            .recv_timeout(deadline)
            .expect("worker 1 crossed the barrier")
            .is_ok()
    );
    driver.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn w2_resource_snapshot_tracks_worker1_host_release_without_worker0_command() {
    let driver = two_native_workers();

    let mut worker0_at_ready = driver
        .resource_snapshot
        .lock()
        .unwrap()
        .clone()
        .expect("worker 0 readiness snapshot");
    let backing = driver.parallel_policy.backing.as_ref().unwrap().clone();
    worker0_at_ready.host_ram.used = worker0_at_ready
        .host_ram
        .used
        .checked_sub(backing.startup_readiness_payload_bytes)
        .unwrap();
    let both_workers = driver.resource_snapshot().await.unwrap();
    assert!(
        both_workers.host_ram.used > worker0_at_ready.host_ram.used,
        "worker 1 KV allocation must appear without a worker 0 refresh: worker0={}, live={}",
        worker0_at_ready.host_ram.used,
        both_workers.host_ram.used,
    );

    driver
        .workers
        .sender_for(WorkerId::new(1))
        .unwrap()
        .send(DriverCommand::Panic)
        .await
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while driver.worker_statuses()[1].worker.health != crate::worker::WorkerHealth::Failed {
        assert!(Instant::now() < deadline, "worker 1 did not report failure");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let after_worker1_failure = driver.resource_snapshot().await.unwrap();
    assert_eq!(
        after_worker1_failure.host_ram.used, worker0_at_ready.host_ram.used,
        "worker 1 KV release must disappear without executing a worker 0 command",
    );

    driver.shutdown();
    let after_teardown = driver.resource_snapshot().await.unwrap();
    assert_eq!(
        after_teardown.host_ram.used, backing.retained_payload_bytes,
        "only the actual live driver metadata may remain funded after Engines stop"
    );
    assert_eq!(after_teardown.vram.used, 0);
    let accounting = driver.memory_accounting.clone().unwrap();
    drop(driver);
    assert_eq!(
        accounting.host_snapshot().used,
        0,
        "final driver metadata destruction must refund its real backing"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_worker_failure_loses_only_its_sessions() {
    let driver = two_native_workers();
    let lost = driver
        .open_session(None, None)
        .await
        .expect("worker 0 session");
    let survivor = driver
        .open_session(None, None)
        .await
        .expect("worker 1 session");

    driver
        .workers
        .sender_for(lost.worker)
        .unwrap()
        .send(DriverCommand::Panic)
        .await
        .unwrap();
    let timeout = Instant::now() + Duration::from_secs(5);
    loop {
        if driver.worker_statuses()[0].worker.health == crate::worker::WorkerHealth::Failed {
            break;
        }
        assert!(Instant::now() < timeout, "worker 0 did not report failure");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        driver.worker_statuses()[0].worker.live_sessions,
        0,
        "failed-worker placements are invalidated"
    );
    let leases = crate::lease::SessionLeases::with_shards(1);
    let lease = leases
        .acquire(driver.binding(lost), "lost-session")
        .expect("the failed worker cannot strand the routing lease");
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
        Err(GenerateSubmitError::Failed(DriverFailure {
            kind: DriverFailureKind::WorkerUnavailable,
            ..
        }))
    ));

    let lost_error = driver
        .session_token_count(lost)
        .await
        .expect_err("the failed worker's session is lost");
    assert!(
        lost_error
            .to_string()
            .contains("sessions placed on this worker"),
        "{lost_error:#}"
    );
    assert!(
        driver.session_token_count(survivor).await.is_ok(),
        "worker 1 remains available"
    );
    let replacement = driver
        .open_session(None, None)
        .await
        .expect("healthy worker accepts");
    assert_eq!(replacement.worker, WorkerId::new(1));
    driver.shutdown();
}
