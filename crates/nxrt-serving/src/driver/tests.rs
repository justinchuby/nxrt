use std::collections::HashMap;
use std::thread;
use std::time::{Duration, Instant};

use nxrt_engine::{
    ContinuousBatchAdmission, ContinuousBatchEvent, ContinuousBatchHandle, GenerateResult,
    GenerateToken, PipelineGenerateRequest, SchedulerAdmissionError,
};

use super::types::*;
use super::worker_loop::*;
use super::*;
use crate::metrics::GenerationMetrics;

fn decoder_stamp(version: nxrt_engine::SessionVersion) -> nxrt_engine::NativeSessionVersion {
    let nxrt_engine::SessionVersion::Native(stamp) = version else {
        panic!("expected a decoder version for promotion")
    };
    stamp
}

#[cfg(test)]
mod image_metrics_tests {
    use std::path::PathBuf;

    use super::*;
    use crate::state::AppState;

    #[tokio::test]
    async fn failed_image_execution_restores_pending_metric() {
        let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/comfyui_workflows/txt2img_sd15");
        let state = AppState::load(&model_dir, Some("image-metrics-error".to_string())).unwrap();
        let handle = state
            .registry
            .resolve("image-metrics-error")
            .unwrap()
            .unwrap();
        let baseline = crate::metrics::snapshot().pending_requests;

        // Omitting the required application-owned negative-prompt input makes
        // the workflow fail after the image command starts.
        let result = handle
            .engine
            .generate_image(ImageExecutionRequest {
                negative_prompt: None,
                request: GenerateRequest {
                    prompt: nxrt_engine::GeneratePrompt::TokenIds(vec![2, 3]),
                    options: GenerateOptions {
                        max_new_tokens: 1,
                        seed: Some(1),
                        ..GenerateOptions::default()
                    },
                },
                inputs: Vec::new(),
            })
            .await
            .expect("image command submitted");

        assert!(
            result.is_err(),
            "malformed image workflow request must fail"
        );
        assert_eq!(crate::metrics::snapshot().pending_requests, baseline);
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    struct IsSend<T: ?Sized>(std::marker::PhantomData<T>);
    trait SendFallback {
        const VALUE: bool = false;
    }
    impl<T: ?Sized> SendFallback for IsSend<T> {}
    #[allow(dead_code)]
    impl<T: ?Sized + Send> IsSend<T> {
        const VALUE: bool = true;
    }

    struct EngineDropThread(std::sync::mpsc::SyncSender<thread::ThreadId>);

    impl Drop for EngineDropThread {
        fn drop(&mut self) {
            let _ = self.0.send(thread::current().id());
        }
    }

    pub(super) async fn block_worker(driver: &EngineDriver) -> std::sync::mpsc::SyncSender<()> {
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .workers
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Block {
                entered: entered_tx,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker entered blocking command");
        release_tx
    }

    pub(super) async fn wait_for_prior_commands(driver: &EngineDriver) {
        let release = block_worker(driver).await;
        release.send(()).unwrap();
    }

    #[test]
    fn engine_worker_state_is_structurally_not_send() {
        const {
            assert!(
                !IsSend::<EngineWorkerState<()>>::VALUE,
                "engine worker state must not cross threads"
            );
        }
    }

    fn native_worker_pool(
        path: std::path::PathBuf,
        config: nxrt_engine::EngineConfig,
    ) -> anyhow::Result<(Engine, OwnerEngineWorkerFactory)> {
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let engine = Engine::from_dir_with_memory_authority_provider(
            &path,
            config.clone(),
            provider.clone(),
        )?;
        let factory = engine.native_cpu_worker_factory(path, config, provider)?;
        Ok((
            engine,
            OwnerEngineWorkerFactory::NativeCpu(Box::new(factory)),
        ))
    }

    fn two_native_workers() -> EngineDriver {
        decoder_workers(2, nxrt_engine::NativeStateFilePolicy::Disabled)
            .expect("start two Native workers")
    }

    async fn finish(generation: DriverGeneration) -> anyhow::Result<GenerateResult> {
        generation.admission.await??;
        let mut events = generation.events;
        while let Some(event) = events.recv().await {
            match event {
                DriverEvent::Finished(result) => return Ok(result),
                DriverEvent::Error(error) => return Err(error.into()),
                _ => {}
            }
        }
        anyhow::bail!("missing terminal event")
    }

    #[tokio::test]
    async fn scoped_serving_preserves_partition_through_batch_and_backfill() -> anyhow::Result<()> {
        use GenerationDelivery::{Buffered, Streaming};
        let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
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
    async fn versioned_native_turns_validate_the_leased_owner_before_admission()
    -> anyhow::Result<()> {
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
    async fn disconnected_versioned_turn_releases_queued_lease_without_advancing()
    -> anyhow::Result<()> {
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_session_and_embedding_calls_finish_worker_owned_cleanup() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let (driver, ()) = EngineDriver::start(
            move || {
                Ok((
                    Engine::from_dir(&model_dir, nxrt_engine::EngineConfig::default())?,
                    (),
                ))
            },
            1,
            8,
            Arc::new(Default::default()),
        )
        .expect("load tiny fixture");

        // Cancellation after enqueue drops the acknowledgement and response.
        // The worker creates, closes, and releases the pending reservation.
        let create_release = block_worker(&driver).await;
        let pending_create = driver
            .enqueue_session_creation_on(None, None)
            .await
            .unwrap();
        drop(pending_create);
        create_release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        // Even after the response was delivered, ownership is not transferred
        // until the submitting future sends its non-awaiting acknowledgement.
        let mut delivered_create = driver
            .enqueue_session_creation_on(None, None)
            .await
            .unwrap();
        (&mut delivered_create.response).await.unwrap().unwrap();
        drop(delivered_create);
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        // A close command owns both the exclusive lease and its accounting.
        // Dropping the response receiver cannot admit another turn early or
        // leave the live-session count behind.
        let session = driver.open_session(None, None).await.unwrap();
        let leases = crate::lease::SessionLeases::with_shards(1);
        let binding = driver.binding(session);
        let lease = leases.acquire(binding.clone(), "cancel-close").unwrap();
        let close_release = block_worker(&driver).await;
        let close_response = driver
            .enqueue_session_close(SessionRetirement(lease))
            .await
            .unwrap();
        drop(close_response);
        assert!(leases.is_held(&binding));
        close_release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert!(!leases.is_held(&binding));
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        // Embedding admission and turn accounting travel with the queued work.
        // They stay charged after the caller disconnects and release only once
        // the worker has actually attempted the embedding.
        let embed_release = block_worker(&driver).await;
        let embed_response = driver
            .enqueue_embedding(vec![1], EmbeddingOptions::default())
            .await
            .unwrap();
        drop(embed_response);
        assert_eq!(driver.generation_capacity.available_permits(), 7);
        assert_eq!(driver.worker_statuses()[0].worker.active_turns, 1);
        embed_release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.generation_capacity.available_permits(), 8);
        assert_eq!(driver.worker_statuses()[0].worker.active_turns, 0);

        driver.shutdown();
    }

    #[tokio::test]
    async fn portable_native_workflow_missing_ack_is_uncertain() {
        let (response, imported) = oneshot::channel::<anyhow::Result<()>>();
        drop(response);
        assert!(matches!(
            migration_ack(imported.await),
            Err(SessionMigrationError::Uncertain(_))
        ));
    }

    #[tokio::test]
    async fn portable_native_workflow_migrates_between_two_real_serving_workers()
    -> anyhow::Result<()> {
        verify_portable_migration(portable_driver(2)?, false).await
    }

    #[tokio::test]
    async fn portable_native_workflow_retirement_failure_keeps_destination() -> anyhow::Result<()> {
        verify_portable_migration(portable_driver(2)?, true).await
    }

    fn portable_driver(workers: usize) -> anyhow::Result<EngineDriver> {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decoder");
        let config = nxrt_engine::EngineConfig {
            decode_backend: nxrt_engine::EngineDecodeBackend::Native,
            native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
            native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
            ..Default::default()
        };
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine = Engine::from_dir_with_memory_authority_provider(
                    &path,
                    config.clone(),
                    provider.clone(),
                )?;
                let factory = engine.native_cpu_worker_factory(path, config, provider)?;
                Ok((
                    engine,
                    (),
                    Arc::new(OwnerEngineWorkerFactory::NativeCpu(Box::new(factory))),
                ))
            },
            crate::ParallelWorkerCount::new(workers).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )?;
        Ok(driver)
    }

    async fn session_turn(
        driver: &EngineDriver,
        registry: &crate::session::SessionRegistry,
        id: &str,
        prompt: Vec<u32>,
    ) -> anyhow::Result<Vec<u32>> {
        Ok(
            observe_turn(driver, registry, id, prompt, GenerationDelivery::Buffered)
                .await?
                .0,
        )
    }

    async fn observe_turn(
        driver: &EngineDriver,
        registry: &SessionRegistry,
        id: &str,
        prompt: Vec<u32>,
        delivery: GenerationDelivery,
    ) -> anyhow::Result<(Vec<u32>, Option<Instant>)> {
        let lease = registry.acquire(registry.get(id)?.context("missing test session")?, id)?;
        let mut request = GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(prompt));
        request.options.max_new_tokens = 2;
        request.options.stop_on_eos = false;
        let mut generation = driver
            .generate_on(
                Some(lease),
                request,
                ToolCallPolicy::Disabled,
                None,
                delivery,
                None,
            )
            .await
            .map_err(|error| anyhow::anyhow!("submit session turn: {error:?}"))?;
        generation.admission.await??;
        let mut first = None;
        while let Some(event) = generation.events.recv().await {
            match event {
                DriverEvent::Token(_) if first.is_none() => first = Some(Instant::now()),
                DriverEvent::Finished(result) => {
                    return Ok((result.token_ids.into_iter().collect(), first));
                }
                DriverEvent::Error(error) => return Err(error.into()),
                _ => {}
            }
        }
        anyhow::bail!("worker did not report completion")
    }

    async fn fail_owner(driver: &EngineDriver, failed: WorkerId) -> anyhow::Result<()> {
        driver
            .workers
            .sender_for(failed)?
            .send(DriverCommand::Panic)
            .await
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !driver.workers.worker(failed)?.failed_and_exited() {
            assert!(Instant::now() < deadline, "source did not exit");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Ok(())
    }

    #[tokio::test]
    async fn portable_native_workflow_rearms_only_the_restored_point_across_two_owner_failures()
    -> anyhow::Result<()> {
        verify_successive_failures(portable_driver(3)?).await
    }

    #[tokio::test]
    async fn portable_decoder_rearms_across_two_owner_failures() -> anyhow::Result<()> {
        verify_successive_failures(portable_decoder(3)?).await
    }

    async fn verify_successive_failures(driver: EngineDriver) -> anyhow::Result<()> {
        let source = WorkerId::new(2);
        let middle = WorkerId::PRIMARY;
        let survivor = WorkerId::new(1);
        let registry = crate::session::SessionRegistry::new(3);
        let mut prompt = vec![1];
        for (id, worker) in [
            ("control", survivor),
            ("moving", source),
            ("advancing", source),
        ] {
            let session = driver.open_session(Some(worker), None).await?;
            registry.insert(id.into(), driver.binding(session))?;
            let prefix = session_turn(&driver, &registry, id, vec![1]).await?;
            if id == "control" {
                prompt.extend(prefix);
            } else {
                assert_eq!(&prompt[1..], prefix);
            }
        }
        prompt.push(1);
        let save = |id: &str| {
            driver.checkpoint_session(registry.clone(), id.to_owned(), Default::default())
        };
        let point = save("moving").await?;
        let copy = point.clone();
        let unrelated = save("moving").await?;
        let advancing = save("advancing").await?;
        fail_owner(&driver, source).await?;

        // Lose the first caller after enqueue. Only the destination worker can
        // rearm the surviving handle, and only for the file it actually read.
        let release = block_worker(&driver).await;
        tokio::select! {
            biased;
            result = driver.recover_session(&point, middle) => {
                panic!("blocked peer cannot have replied: {result:?}")
            }
            () = std::future::ready(()) => {}
        }
        drop(point);
        release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(
            registry
                .inspect_placement("moving")?
                .unwrap()
                .placement()
                .worker,
            middle
        );
        driver.recover_session(&advancing, middle).await?;
        let expected = session_turn(&driver, &registry, "control", prompt.clone()).await?;
        assert_eq!(
            session_turn(&driver, &registry, "advancing", prompt.clone()).await?,
            expected
        );
        fail_owner(&driver, middle).await?;

        assert!(matches!(
            driver.recover_session(&unrelated, survivor).await,
            Err(SessionMigrationError::Refused(_))
        ));
        let err = driver
            .recover_session(&advancing, survivor)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("checkpoint is stale"));
        let restored = driver.recover_session(&copy, survivor).await?.placement();
        assert_eq!(restored.worker, survivor);
        assert_eq!(
            registry.inspect_placement("moving")?.unwrap().placement(),
            restored
        );
        assert_eq!(
            session_turn(&driver, &registry, "moving", prompt).await?,
            expected
        );
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 2);
        driver.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn portable_native_workflow_recovers_only_the_last_cut_after_owner_failure()
    -> anyhow::Result<()> {
        verify_session_recovery(portable_driver(2)?).await
    }

    #[tokio::test]
    async fn portable_decoder_recovers_only_the_last_cut_after_owner_failure() -> anyhow::Result<()>
    {
        verify_session_recovery(portable_decoder(2)?).await
    }

    #[tokio::test]
    async fn portable_host_checkpoint_clones_share_one_grant_until_last_drop() -> anyhow::Result<()>
    {
        for driver in [portable_decoder(2)?, portable_driver(2)?] {
            let registry = SessionRegistry::new(1);
            let source = driver.open_session(Some(WorkerId::PRIMARY), None).await?;
            registry.insert("moving".into(), driver.binding(source))?;
            session_turn(&driver, &registry, "moving", vec![1]).await?;
            let save = |storage| {
                driver.checkpoint_session(
                    registry.clone(),
                    "moving".into(),
                    SessionTransferLimits {
                        storage,
                        ..Default::default()
                    },
                )
            };
            let err = save(SessionTransferStorage::Disk)
                .await
                .err()
                .context("Disk must require authorization")?;
            assert!(format!("{err:#}").contains("disk_spill_limit"), "{err:#}");
            let baseline = driver.resource_snapshot().await?.host_ram.used;
            let point = save(SessionTransferStorage::Host).await?;
            assert_eq!(point.storage(), SessionTransferStorage::Host);
            let bytes = point.retained_bytes();
            assert!(bytes > 0);
            let copy = point.clone();
            drop(point);
            assert_eq!(
                driver.resource_snapshot().await?.host_ram.used,
                baseline + bytes
            );
            let other = save(SessionTransferStorage::Host).await?;
            assert_eq!(
                driver.resource_snapshot().await?.host_ram.used,
                baseline + 2 * bytes
            );
            drop(other);
            drop(copy);
            assert_eq!(driver.resource_snapshot().await?.host_ram.used, baseline);
            driver.shutdown();
        }
        Ok(())
    }

    #[tokio::test]
    async fn portable_disk_checkpoint_refuses_overcommit_and_survives_owner_exit()
    -> anyhow::Result<()> {
        let start = |limit| {
            let mut config = nxrt_engine::EngineConfig {
                native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
                ..Default::default()
            };
            config.limits.disk_spill_limit = Some(ResourceLimit::Bytes(limit));
            decoder_workers_with_config(2, config)
        };
        let mut limit = 1024 * 1024;
        for tight in [false, true] {
            let driver = start(limit)?;
            let registry = SessionRegistry::new(2);
            let from = WorkerId::new(1);
            let source = driver.open_session(Some(from), None).await?;
            registry.insert("moving".into(), driver.binding(source))?;
            let mut prompt = vec![1];
            prompt.extend(session_turn(&driver, &registry, "moving", vec![1]).await?);
            prompt.push(1);
            let save = || {
                driver.checkpoint_session(
                    registry.clone(),
                    "moving".into(),
                    SessionTransferLimits {
                        storage: SessionTransferStorage::Disk,
                        ..Default::default()
                    },
                )
            };
            let mut point = save().await?;
            assert_eq!(point.storage(), SessionTransferStorage::Disk);
            let bytes = point.retained_bytes();
            assert_eq!(
                driver.resource_snapshot().await?.disk_spill.unwrap().used,
                bytes
            );
            if !tight {
                limit = bytes;
                Arc::get_mut(&mut point.0)
                    .unwrap()
                    .transfer
                    .truncate_for_test(1)?;
                assert!(
                    driver
                        .migrate_checkpoint(&point, WorkerId::PRIMARY)
                        .await
                        .is_err()
                );
                assert_eq!(
                    registry.inspect_placement("moving")?,
                    Some(driver.binding(source))
                );
            } else {
                assert_eq!(bytes, limit);
                let refusal = save()
                    .await
                    .err()
                    .context("second checkpoint exceeded Disk budget")?;
                assert!(
                    format!("{refusal:#}").contains("disk_spill_limit"),
                    "{refusal:#}"
                );
                assert_eq!(
                    driver.resource_snapshot().await?.disk_spill.unwrap().used,
                    bytes
                );
                drop(point);
                point = save().await?;
                fail_owner(&driver, from).await?;
                driver.recover_session(&point, WorkerId::PRIMARY).await?;
                let control = driver.open_session(Some(WorkerId::PRIMARY), None).await?;
                registry.insert("control".into(), driver.binding(control))?;
                assert_eq!(
                    session_turn(&driver, &registry, "moving", prompt.clone()).await?,
                    session_turn(&driver, &registry, "control", prompt).await?
                );
            }
            drop(point);
            assert_eq!(
                driver.resource_snapshot().await?.disk_spill.unwrap().used,
                0
            );
            driver.shutdown();
        }
        Ok(())
    }

    fn rotation_runtime(limit: usize, large: std::path::PathBuf) -> anyhow::Result<crate::Runtime> {
        let small = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let specs = [("a", small), ("b", large)]
            .into_iter()
            .map(|(id, path)| crate::ModelSpec {
                id: id.into(),
                path: path.into(),
                eager: id == "a",
                package_variant: None,
                preset: None,
                warmup: false,
                pinned: false,
            })
            .collect();
        let mut config = crate::RuntimeConfig {
            max_loaded_models: Some(limit),
            parallel: crate::ParallelWorkerCount::ONE,
            ..Default::default()
        };
        config.engine_config.native_state_files = nxrt_engine::NativeStateFilePolicy::Required;
        crate::Runtime::load_from_specs(specs, config)
    }

    mod reload;
    mod version;

    #[tokio::test]
    async fn model_lru_protects_pending_and_idle_sessions_until_parked() -> anyhow::Result<()> {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let runtime = rotation_runtime(1, path)?;
        let registry = &runtime.registry;
        let sessions = &runtime.sessions;
        let worker = WorkerId::PRIMARY;
        let a = registry.lookup_loaded("a")?.unwrap();
        let driver = a.engine.clone();
        let bytes = a.resident_bytes();
        assert!(bytes > 0);
        drop(a);

        let pending = driver.workers.reserve_session_on(worker)?;
        let err = registry
            .load("b")
            .await
            .err()
            .context("LRU evicted a pending session")?;
        assert!(err.to_string().contains("session"), "{err:#}");
        drop(pending);
        let registered = driver
            .register_session(sessions, "idle".into(), Some(worker), None)
            .await?;
        assert!(registered.evicted.is_none());
        let tokens = session_turn(&driver, sessions, "idle", vec![1]).await?;
        let err = registry
            .enforce_memory_eviction_for_test(bytes, 1, "b")
            .unwrap_err();
        assert!(err.to_string().contains("session"), "{err:#}");
        let err = registry
            .load("b")
            .await
            .err()
            .context("LRU evicted an idle session")?;
        assert!(err.to_string().contains("--max-loaded-models"), "{err:#}");
        let point = driver
            .checkpoint_session(sessions.clone(), "idle".into(), Default::default())
            .await?;
        driver.park_checkpoint(&point).await?;
        drop(registry.load("b").await?);
        assert!(registry.lookup_loaded("a")?.is_none());
        assert!(driver.workers.reserve_session_on(worker).is_err());
        let reloaded = registry.load("a").await?;
        assert!(registry.lookup_loaded("b")?.is_none());
        let restored = reloaded
            .engine
            .resume_checkpoint(&point, worker)
            .await?
            .placement();
        assert_ne!(restored.instance(), driver.model_instance());
        assert_eq!(
            reloaded.engine.session_token_count(restored).await?,
            1 + tokens.len()
        );
        reloaded
            .engine
            .close_session(sessions.take_for_close("idle")?)
            .await?;
        drop(reloaded);
        drop(registry.load("b").await?);
        Ok(())
    }

    /// Run each arm in a fresh process via docs/validation/state-kv/rotation.py.
    #[tokio::test]
    #[ignore = "requires the generated rotation fixture and an isolated process"]
    async fn model_rotation_trace() -> anyhow::Result<()> {
        use std::time::Instant;
        let limit = std::env::var("NXRT_TRACE_MODELS")?.parse()?;
        assert!(matches!(limit, 1 | 2));
        let runtime = rotation_runtime(limit, std::env::var("NXRT_TRACE_PEER")?.into())?;
        let registry = &runtime.registry;
        let sessions = &runtime.sessions;
        let worker = WorkerId::PRIMARY;
        let ledger = registry
            .lookup_loaded("a")?
            .unwrap()
            .engine
            .memory_accounting
            .clone()
            .unwrap();
        let mut prompts = [vec![1], vec![1]];
        let mut points = [None, None];
        let mut trace = Vec::new();
        for turn in 0..4 {
            for (i, id) in ["a", "b"].into_iter().enumerate() {
                let miss = registry.lookup_loaded(id)?.is_none();
                let start = Instant::now();
                let model = registry.load(id).await?;
                let loaded = start.elapsed().as_micros();
                let driver = &model.engine;
                let placement = if let Some(point) = points[i].take() {
                    driver.resume_checkpoint(&point, worker).await?.placement()
                } else if turn == 0 {
                    let created = driver
                        .register_session(sessions, id.into(), Some(worker), None)
                        .await?;
                    assert!(created.evicted.is_none());
                    created.binding.placement()
                } else {
                    sessions.inspect_placement(id)?.unwrap().placement()
                };
                let ready = start.elapsed().as_micros();
                let tokens = session_turn(driver, sessions, id, prompts[i].clone()).await?;
                let generated = start.elapsed().as_micros();
                prompts[i].extend(&tokens);
                let cursor = driver.session_token_count(placement).await?;
                assert_eq!(cursor, prompts[i].len());
                prompts[i].push(1);
                let park = Instant::now();
                if limit == 1 {
                    let point = driver
                        .checkpoint_session(sessions.clone(), id.into(), Default::default())
                        .await?;
                    driver.park_checkpoint(&point).await?;
                    points[i] = Some(point);
                }
                let park_us = park.elapsed().as_micros();
                let count = registry.ids()?.len();
                assert!(count <= limit);
                trace.push(serde_json::json!({
                    "turn": turn, "model": id, "miss": miss, "models": count,
                    "load_us": loaded, "bind_us": ready - loaded, "generate_us": generated - ready,
                    "park_us": park_us, "tokens": tokens, "cursor": cursor,
                    "host_bytes": ledger.host_snapshot().used,
                }));
            }
        }
        drop(points);
        for id in registry.ids()? {
            if limit == 2 {
                let model = registry.lookup_loaded(&id)?.unwrap();
                model
                    .engine
                    .close_session(sessions.take_for_close(&id)?)
                    .await?;
            }
            registry.unload(&id)?;
        }
        assert!(sessions.is_empty());
        assert_eq!(ledger.host_snapshot().used, 0);
        println!("ROTATION {}", serde_json::to_string(&trace)?);
        Ok(())
    }

    #[tokio::test]
    async fn parked_decoder_reloads_only_under_matching_authority_and_content() -> anyhow::Result<()>
    {
        use crate::state::{Runtime, RuntimeConfig};
        let original = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let root = tempfile::tempdir()?;
        for file in [
            "model.onnx.textproto",
            "tokenizer.json",
            "inference_metadata.yaml",
        ] {
            std::fs::copy(original.join(file), root.path().join(file))?;
        }
        let mut config = RuntimeConfig::default();
        config.engine_config.native_state_files = nxrt_engine::NativeStateFilePolicy::Required;
        config.engine_config.limits.disk_spill_limit = Some(ResourceLimit::Bytes(1024 * 1024));
        let spec = |id: &str, path: std::path::PathBuf| crate::ModelSpec {
            id: id.into(),
            path: path.into(),
            eager: id == "decoder",
            package_variant: None,
            preset: None,
            warmup: false,
            pinned: false,
        };
        // The peer is a self-contained text workflow with a fixed-width
        // prompt, a tokenizer and an explicit portable slot group.
        use nxrt_engine::test_support::workflow_package::{fixture, save};
        let package = tempfile::tempdir()?;
        let mut metadata = fixture(package.path())?;
        metadata["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
            serde_json::json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
        save(package.path(), &metadata)?;
        let runtime = Runtime::load_from_specs(
            vec![
                spec("decoder", root.path().into()),
                spec("workflow", package.path().into()),
            ],
            config.clone(),
        )?;
        let sessions = &runtime.sessions;
        let pool = &runtime.registry;
        let source = pool.lookup_loaded("decoder")?.unwrap();
        let driver = &source.engine;
        let worker = WorkerId::PRIMARY;
        let scope = Some(nxrt_engine::PrefixCacheScope::new([7; 32]));
        let original = driver
            .register_session(sessions, "idle".into(), Some(worker), scope)
            .await?
            .binding;
        let mut prompt = vec![1];
        prompt.extend(session_turn(driver, sessions, "idle", vec![1]).await?);
        prompt.push(1);
        let point = driver
            .checkpoint_session(
                sessions.clone(),
                "idle".into(),
                SessionTransferLimits {
                    storage: SessionTransferStorage::Disk,
                    ..Default::default()
                },
            )
            .await?;
        let retained = point.retained_bytes();
        driver.park_checkpoint(&point).await?;
        let old = Arc::clone(driver.workers.primary());
        drop(source);
        pool.unload("decoder")?;
        assert!(old.is_joined());

        // Run another model on the same budgets during the gap. Its
        // different routing key cannot consume the detached state.
        let other = pool.load("workflow").await?;
        let err = other
            .engine
            .resume_checkpoint(&point, worker)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("belongs to model"), "{err:#}");
        let peer = other
            .engine
            .register_session(sessions, "peer".into(), Some(worker), None)
            .await?;
        assert!(peer.evicted.is_none());
        let tokens = session_turn(&other.engine, sessions, "peer", vec![1, 2, 3]).await?;
        assert_eq!(tokens, [4, 5]);
        other
            .engine
            .close_session(sessions.take_for_close("peer")?)
            .await?;
        assert_eq!(
            other
                .engine
                .resource_snapshot()
                .await?
                .disk_spill
                .unwrap()
                .used,
            retained
        );
        drop(other);
        pool.unload("workflow")?;

        // A matching artifact and name cannot transfer outstanding
        // charges into a different server's budget.
        {
            let foreign = Runtime::load_with_config(root.path(), Some("decoder".into()), config)?;
            let wrong = foreign.registry.lookup_loaded("decoder")?.unwrap();
            let err = wrong
                .engine
                .resume_checkpoint(&point, worker)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("memory authority"), "{err:#}");
            assert!(point.is_parked()?);
            assert!(sessions.is_empty());
            assert!(foreign.sessions.is_empty());
            assert_eq!(wrong.engine.worker_statuses()[0].worker.live_sessions, 0);
        }

        // Same key and server, different authored contract.
        let path = root.path().join("inference_metadata.yaml");
        let yaml = std::fs::read_to_string(&path)?;
        assert!(yaml.contains("max_sequence_length: 16"));
        std::fs::write(
            &path,
            yaml.replace("max_sequence_length: 16", "max_sequence_length: 17"),
        )?;
        let changed = pool.load("decoder").await?;
        let err = changed
            .engine
            .resume_checkpoint(&point, worker)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("model identity"), "{err:#}");
        assert!(point.is_parked()?);
        assert!(sessions.is_empty());
        assert_eq!(sessions.leases().held(), 0);
        assert_eq!(changed.engine.worker_statuses()[0].worker.live_sessions, 0);
        drop(changed);
        pool.unload("decoder")?;

        std::fs::write(path, yaml)?;
        let replacement = pool.load("decoder").await?;
        let driver = &replacement.engine;
        let restored = driver.resume_checkpoint(&point, worker).await?.placement();
        assert_eq!(
            restored.engine_session_id,
            original.placement().engine_session_id
        );
        assert_ne!(restored.instance(), original.placement().instance());
        assert_eq!(restored.instance(), driver.model_instance());
        assert!(driver.validate_session_binding(&original).is_err());
        assert!(sessions.acquire(original, "idle").is_err());
        assert_eq!(
            sessions.inspect_placement("idle")?,
            Some(driver.binding(restored))
        );
        assert_eq!(
            driver.session_token_count(restored).await?,
            prompt.len() - 1
        );
        let saved = driver
            .checkpoint_session(sessions.clone(), "idle".into(), Default::default())
            .await?;
        assert!(saved.0.transfer.prefix_scope() == scope);
        assert_eq!(
            driver.resource_snapshot().await?.disk_spill.unwrap().used,
            retained
        );
        let fresh = driver
            .register_session(sessions, "fresh".into(), Some(worker), scope)
            .await?;
        assert!(fresh.evicted.is_none());
        assert_eq!(
            session_turn(driver, sessions, "idle", prompt.clone()).await?,
            session_turn(driver, sessions, "fresh", prompt).await?
        );
        assert!(
            driver
                .park_checkpoint(&point)
                .await
                .unwrap_err()
                .to_string()
                .contains("stale")
        );
        drop(point);
        assert_eq!(
            driver.resource_snapshot().await?.disk_spill.unwrap().used,
            0
        );
        Ok(())
    }

    #[tokio::test]
    #[ignore = "explicit 60-second idle trace"]
    async fn portable_park_during_tool_wait() -> anyhow::Result<()> {
        let mut config = nxrt_engine::EngineConfig {
            native_max_sessions: 1,
            native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
            ..Default::default()
        };
        config.limits.disk_spill_limit = Some(ResourceLimit::Bytes(1024 * 1024));
        let driver = decoder_workers_with_config(2, config)?;
        let registry = SessionRegistry::new(2);
        let target = WorkerId::new(1);
        let register = |id: &str, worker| {
            driver.register_session(&registry, id.to_owned(), Some(worker), None)
        };
        let mut prompt = vec![1];
        for (id, worker) in [("resident", WorkerId::PRIMARY), ("offload", target)] {
            assert!(register(id, worker).await?.evicted.is_none());
            let tokens = session_turn(&driver, &registry, id, vec![1]).await?;
            if id == "resident" {
                prompt.extend(tokens);
            } else {
                assert_eq!(tokens, prompt[1..]);
            }
        }
        prompt.push(1);
        let point = driver
            .checkpoint_session(
                registry.clone(),
                "offload".into(),
                SessionTransferLimits {
                    storage: SessionTransferStorage::Disk,
                    ..Default::default()
                },
            )
            .await?;
        driver.park_checkpoint(&point).await?;
        let start = tokio::time::Instant::now();
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 0);
        assert!(register("other", target).await?.evicted.is_none());
        let other = session_turn(&driver, &registry, "other", vec![1]).await?;
        assert_eq!(other, prompt[1..prompt.len() - 1]);
        driver
            .close_session(registry.take_for_close("other")?)
            .await?;
        let wait = Duration::from_secs(60);
        assert!(start.elapsed() < wait);
        tokio::time::sleep_until(start + wait).await;
        assert_eq!(registry.leases().held(), 0);
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 1);
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 0);
        let disk = driver.resource_snapshot().await?.disk_spill.unwrap().used;
        assert_eq!(disk, point.retained_bytes());
        let restored = driver.resume_checkpoint(&point, target).await?.placement();
        assert_eq!(
            driver.session_token_count(restored).await?,
            prompt.len() - 1
        );
        let (resident, resumed) = tokio::join!(
            session_turn(&driver, &registry, "resident", prompt.clone()),
            session_turn(&driver, &registry, "offload", prompt),
        );
        let tokens = resumed?;
        assert_eq!(resident?, tokens);
        eprintln!(
            "60s wait, resident slots 1, parked slots 0, checkpoint {disk} B, next IDs {tokens:?}"
        );
        driver.shutdown();
        Ok(())
    }

    mod bursts;

    #[tokio::test]
    async fn portable_park_releases_the_only_slot_for_peer_work_and_retries() -> anyhow::Result<()>
    {
        let mut config = nxrt_engine::EngineConfig {
            native_max_sessions: 1,
            native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
            ..Default::default()
        };
        config.limits.disk_spill_limit = Some(ResourceLimit::Bytes(1024 * 1024));
        for (driver, storage) in [
            (
                decoder_workers_with_config(1, config)?,
                SessionTransferStorage::Disk,
            ),
            (portable_driver(1)?, SessionTransferStorage::Host),
        ] {
            let registry = SessionRegistry::new(1);
            let target = WorkerId::PRIMARY;
            let register = |name: &str| {
                driver.register_session(&registry, name.to_owned(), Some(target), None)
            };
            let parent = register("idle").await?.binding;
            let mut prompt = vec![1];
            prompt.extend(session_turn(&driver, &registry, "idle", vec![1]).await?);
            prompt.push(1);
            let save = || {
                driver.checkpoint_session(
                    registry.clone(),
                    "idle".into(),
                    SessionTransferLimits {
                        storage,
                        ..Default::default()
                    },
                )
            };
            let point = save().await?;
            let other = save().await?;
            let bytes = point.retained_bytes();
            let copy = point.clone();
            let busy = registry.acquire(parent.clone(), "idle")?;
            assert!(driver.park_checkpoint(&point).await.is_err());
            drop(busy);
            assert!(!point.is_parked()?);
            assert!(driver.resume_checkpoint(&point, target).await.is_err());
            driver.park_checkpoint(&point).await?;
            assert!(copy.is_parked()?);
            assert!(registry.is_empty());
            assert_eq!(registry.leases().held(), 0);
            assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
            assert!(driver.resume_checkpoint(&other, target).await.is_err());
            assert!(driver.park_checkpoint(&other).await.is_err());
            assert!(driver.migrate_checkpoint(&copy, target).await.is_err());
            drop(other);
            drop(point);
            assert_eq!(copy.retained_bytes(), bytes);
            if storage == SessionTransferStorage::Disk {
                assert_eq!(
                    driver.resource_snapshot().await?.disk_spill.unwrap().used,
                    bytes
                );
            }

            let peer = register("peer").await?.binding;
            let first = session_turn(&driver, &registry, "peer", vec![1]).await?;
            assert_eq!(first, prompt[1..prompt.len() - 1]);
            let expected = session_turn(&driver, &registry, "peer", prompt.clone()).await?;
            let err = driver.resume_checkpoint(&copy, target).await.unwrap_err();
            assert!(matches!(err, SessionMigrationError::Refused(ref e)
                if matches!(e.downcast_ref(), Some(crate::session::SessionRegistryError::NoVacancy { bound: 1 }))));
            assert_eq!(registry.inspect_placement("peer")?, Some(peer));
            assert!(copy.is_parked()?);
            driver
                .close_session(registry.take_for_close("peer")?)
                .await?;

            let restored = driver.resume_checkpoint(&copy, target).await?.placement();
            assert_ne!(parent.placement(), restored);
            assert!(!copy.is_parked()?);
            assert_eq!(
                driver.session_token_count(restored).await?,
                prompt.len() - 1
            );
            assert_eq!(
                session_turn(&driver, &registry, "idle", prompt).await?,
                expected
            );
            assert!(
                driver
                    .park_checkpoint(&copy)
                    .await
                    .unwrap_err()
                    .to_string()
                    .contains("stale")
            );
            assert_eq!(
                registry.inspect_placement("idle")?,
                Some(driver.binding(restored))
            );
            drop(copy);
            if storage == SessionTransferStorage::Disk {
                assert_eq!(
                    driver.resource_snapshot().await?.disk_spill.unwrap().used,
                    0
                );
            }
            driver.shutdown();
        }
        Ok(())
    }

    #[tokio::test]
    async fn portable_park_serializes_clones_despite_lost_replies_and_name_reuse()
    -> anyhow::Result<()> {
        let driver = portable_decoder(2)?;
        let registry = SessionRegistry::new(2);
        let primary = WorkerId::PRIMARY;
        let peer = WorkerId::new(1);
        let register =
            |worker| driver.register_session(&registry, "idle".into(), Some(worker), None);
        let parent = register(primary).await?.binding;
        session_turn(&driver, &registry, "idle", vec![1]).await?;
        let point = driver
            .checkpoint_session(registry.clone(), "idle".into(), Default::default())
            .await?;
        let copy = point.clone();
        let blocked = block_worker(&driver).await;
        tokio::select! {
            biased;
            result = driver.park_checkpoint(&point) => panic!("blocked close finished: {result:?}"),
            () = std::future::ready(()) => {}
        }
        assert!(copy.is_parked()?);
        assert!(registry.is_empty());
        assert!(registry.leases().is_held(&parent));
        assert!(driver.resume_checkpoint(&copy, peer).await.is_err());
        blocked.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        let blocked = block_worker(&driver).await;
        let mut queued = std::pin::pin!(driver.resume_checkpoint(&point, primary));
        tokio::select! {
            biased;
            result = &mut queued => panic!("blocked import finished: {result:?}"),
            () = std::future::ready(()) => {}
        }
        assert!(driver.resume_checkpoint(&copy, peer).await.is_err());
        let winner = register(peer).await?.binding;
        blocked.send(()).unwrap();
        assert!(matches!(
            queued.await,
            Err(SessionMigrationError::Refused(_))
        ));
        assert!(copy.is_parked()?);
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
        assert!(driver.resume_checkpoint(&point, primary).await.is_err());
        assert_eq!(registry.inspect_placement("idle")?, Some(winner));
        driver
            .close_session(registry.take_for_close("idle")?)
            .await?;

        let blocked = block_worker(&driver).await;
        tokio::select! {
            biased;
            result = driver.resume_checkpoint(&copy, primary) => panic!("blocked import finished: {result:?}"),
            () = std::future::ready(()) => {}
        }
        blocked.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert!(!point.is_parked()?);
        assert_eq!(registry.len(), 1);
        assert_eq!(registry.leases().held(), 0);
        assert!(driver.resume_checkpoint(&copy, peer).await.is_err());
        // Crash between detachment and close. A lost close acknowledgement
        // must identify the parked cut, never invite a second detachment.
        let blocked = block_worker(&driver).await;
        driver
            .workers
            .sender_for(primary)?
            .send(DriverCommand::Panic)
            .await
            .unwrap();
        let mut parking = std::pin::pin!(driver.park_checkpoint(&point));
        tokio::select! {
            biased;
            result = &mut parking => panic!("blocked close finished: {result:?}"),
            () = std::future::ready(()) => {}
        }
        assert!(copy.is_parked()?);
        blocked.send(()).unwrap();
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(5), parking).await?,
            Err(SessionMigrationError::ParkedRetirementFailed { .. })
        ));
        let restored = driver.resume_checkpoint(&copy, peer).await?.placement();
        assert_eq!(
            registry.inspect_placement("idle")?,
            Some(driver.binding(restored))
        );
        assert_eq!(driver.session_token_count(restored).await?, 3);
        driver.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn portable_peer_branch_keeps_parent_cut_until_the_parent_advances() -> anyhow::Result<()>
    {
        let decoder = decoder_workers_with_config(
            2,
            nxrt_engine::EngineConfig {
                native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
                native_max_sessions: 1,
                ..Default::default()
            },
        )?;
        for driver in [decoder, portable_driver(2)?] {
            let registry = SessionRegistry::new(2);
            let target = WorkerId::new(1);
            let scope = driver
                .has_native_decode_session
                .then_some(nxrt_engine::PrefixCacheScope::new([19; 32]));
            let from = driver.open_session(Some(WorkerId::PRIMARY), scope).await?;
            let parent = driver.binding(from);
            registry.insert("parent".into(), parent.clone())?;
            let mut prompt = vec![1];
            prompt.extend(session_turn(&driver, &registry, "parent", vec![1]).await?);
            prompt.push(1);
            let point = driver
                .checkpoint_session(registry.clone(), "parent".into(), Default::default())
                .await?;
            let branch = |name: &str| driver.fork_checkpoint(&point, target, name.to_owned());
            assert!(
                driver
                    .fork_checkpoint(&point, from.worker, "local".into())
                    .await
                    .is_err()
            );
            let busy = registry.acquire(parent.clone(), "parent")?;
            assert!(branch("busy").await.is_err());
            drop(busy);

            // Refuse a duplicate before reserving the peer's only slot.
            let err = branch("parent").await.unwrap_err();
            assert!(
                matches!(err, SessionMigrationError::Refused(ref e) if e.is::<crate::session::SessionRegistryError>()),
                "{err:#}"
            );
            assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 0);
            let blocked = block_worker(&driver).await;
            let result = tokio::time::timeout(Duration::from_secs(5), branch("child")).await;
            blocked.send(()).unwrap();
            let publication = result??;
            let child = publication.placement();
            let lease = registry.acquire(driver.binding(child), "child")?;
            assert_eq!(
                driver.session_version(&lease).await?,
                *publication.version()
            );
            drop(lease);
            assert_eq!(child.worker, target);
            assert_eq!(registry.inspect_placement("parent")?, Some(parent.clone()));
            assert_eq!(
                registry.inspect_placement("child")?,
                Some(driver.binding(child))
            );
            assert_eq!(point.0.owner()?.binding, parent);
            assert_eq!(driver.session_token_count(child).await?, prompt.len() - 1);
            if let Some(expected) = scope {
                let saved = driver
                    .checkpoint_session(registry.clone(), "child".into(), Default::default())
                    .await?;
                assert!(saved.0.transfer.prefix_scope() == Some(expected));
            }
            assert!(branch("full").await.is_err());
            assert!(registry.inspect_placement("full")?.is_none());
            assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 1);
            let next = session_turn(&driver, &registry, "child", prompt.clone()).await?;
            assert!(point.0.owner()?.is_current());
            assert_eq!(driver.session_token_count(from).await?, prompt.len() - 1);
            assert_eq!(
                session_turn(&driver, &registry, "parent", prompt).await?,
                next
            );
            let err = branch("stale").await.unwrap_err();
            assert!(err.to_string().contains("stale"), "{err:#}");
            assert!(registry.inspect_placement("stale")?.is_none());
            driver.shutdown();
        }
        Ok(())
    }

    #[tokio::test]
    async fn portable_peer_branch_rechecks_the_slot_after_queued_competition() -> anyhow::Result<()>
    {
        use crate::session::SessionRegistryError;

        let driver = portable_decoder(3)?;
        let registry = SessionRegistry::new(2);
        let parent = driver
            .register_session(&registry, "parent".into(), Some(WorkerId::new(1)), None)
            .await?;
        session_turn(&driver, &registry, "parent", vec![1]).await?;
        let point = driver
            .checkpoint_session(registry.clone(), "parent".into(), Default::default())
            .await?;
        let branch = |id: &str| driver.fork_checkpoint(&point, WorkerId::PRIMARY, id.to_owned());
        let release = block_worker(&driver).await;
        let mut pending = std::pin::pin!(branch("child"));
        tokio::select! {
            biased;
            result = &mut pending => panic!("blocked peer completed: {result:?}"),
            () = std::future::ready(()) => {}
        }
        assert!(registry.leases().is_held(&parent.binding));
        let winner = driver
            .register_session(&registry, "child".into(), Some(WorkerId::new(2)), None)
            .await?;
        assert!(winner.evicted.is_none());
        release.send(()).unwrap();
        assert!(matches!(
            pending.await,
            Err(SessionMigrationError::Refused(error))
                if matches!(error.downcast_ref(), Some(SessionRegistryError::AlreadyBound))
        ));
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
        assert_eq!(registry.inspect_placement("child")?, Some(winner.binding));

        // Both refusals must be synchronous while the destination is blocked.
        let release = block_worker(&driver).await;
        for id in ["child", "overflow"] {
            let error = tokio::select! {
                biased;
                result = branch(id) => result.unwrap_err(),
                () = std::future::ready(()) => panic!("dispatched impossible fork {id}"),
            };
            let SessionMigrationError::Refused(error) = error else {
                panic!("unexpected fork outcome: {error:#}");
            };
            assert!(matches!(
                (id, error.downcast_ref()),
                ("child", Some(SessionRegistryError::AlreadyBound))
                    | (
                        "overflow",
                        Some(SessionRegistryError::NoVacancy { bound: 2 })
                    )
            ));
            assert!(!registry.leases().is_held(&parent.binding));
        }
        release.send(()).unwrap();
        driver
            .close_session(registry.take_for_close("child")?)
            .await?;
        assert_eq!(branch("child").await?.placement().worker, WorkerId::PRIMARY);
        driver.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn portable_peer_branch_cancel_and_damage_leave_recovery_available() -> anyhow::Result<()>
    {
        let driver = portable_decoder(3)?;
        let registry = SessionRegistry::new(2);
        let from = driver.open_session(Some(WorkerId::new(1)), None).await?;
        let parent = driver.binding(from);
        registry.insert("parent".into(), parent.clone())?;
        session_turn(&driver, &registry, "parent", vec![1]).await?;
        let save =
            || driver.checkpoint_session(registry.clone(), "parent".into(), Default::default());
        let point = save().await?;
        let mut broken = save().await?;
        Arc::get_mut(&mut broken.0)
            .unwrap()
            .transfer
            .truncate_for_test(2)?;
        let branch = |point| driver.fork_checkpoint(point, WorkerId::PRIMARY, "child".into());
        assert!(branch(&broken).await.is_err());
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
        let blocked = block_worker(&driver).await;
        tokio::select! {
            biased;
            result = branch(&point) => panic!("queued branch unexpectedly completed: {result:?}"),
            () = std::future::ready(()) => {}
        }
        assert!(registry.acquire(parent.clone(), "parent").is_err());
        blocked.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert!(registry.inspect_placement("child")?.is_none());
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
        let child = branch(&point).await?.placement();
        fail_owner(&driver, from.worker).await?;
        let recovered = driver
            .recover_session(&point, WorkerId::new(2))
            .await?
            .placement();
        assert_eq!(
            registry.inspect_placement("child")?,
            Some(driver.binding(child))
        );
        assert_eq!(
            registry.inspect_placement("parent")?,
            Some(driver.binding(recovered))
        );
        assert_eq!(
            driver.session_token_count(child).await?,
            driver.session_token_count(recovered).await?
        );
        driver.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn portable_peer_branch_requires_permission_even_when_migration_is_allowed()
    -> anyhow::Result<()> {
        let original = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let root = tempfile::tempdir()?;
        for file in ["model.onnx.textproto", "tokenizer.json"] {
            std::fs::copy(original.join(file), root.path().join(file))?;
        }
        let metadata = "inference_metadata.yaml";
        let yaml = std::fs::read_to_string(original.join(metadata))?;
        assert!(yaml.contains("branch_access: allowed"));
        std::fs::write(
            root.path().join(metadata),
            yaml.replace("branch_access: allowed", "branch_access: denied"),
        )?;
        let model = root.path().to_owned();
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let (engine, factory) = native_worker_pool(
                    model,
                    nxrt_engine::EngineConfig {
                        native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                        native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
                        ..Default::default()
                    },
                )?;
                Ok((engine, (), Arc::new(factory)))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )?;
        let registry = SessionRegistry::new(2);
        let from = driver.open_session(Some(WorkerId::PRIMARY), None).await?;
        registry.insert("parent".into(), driver.binding(from))?;
        session_turn(&driver, &registry, "parent", vec![1]).await?;
        let point = driver
            .checkpoint_session(registry.clone(), "parent".into(), Default::default())
            .await?;
        driver.park_checkpoint(&point).await?;
        driver.resume_checkpoint(&point, WorkerId::PRIMARY).await?;
        for target in [WorkerId::new(1), WorkerId::PRIMARY] {
            let err = driver
                .fork_checkpoint(&point, target, "child".into())
                .await
                .unwrap_err();
            assert!(err.to_string().contains("branch_access"), "{err:#}");
            assert!(registry.inspect_placement("child")?.is_none());
            assert_eq!(
                driver
                    .migrate_checkpoint(&point, target)
                    .await?
                    .placement()
                    .worker,
                target
            );
        }
        driver.shutdown();
        Ok(())
    }

    fn portable_decoder(workers: usize) -> anyhow::Result<EngineDriver> {
        decoder_workers(workers, nxrt_engine::NativeStateFilePolicy::Required)
    }

    fn decoder_workers(
        workers: usize,
        files: nxrt_engine::NativeStateFilePolicy,
    ) -> anyhow::Result<EngineDriver> {
        decoder_workers_with_config(
            workers,
            nxrt_engine::EngineConfig {
                native_state_files: files,
                ..Default::default()
            },
        )
    }

    fn decoder_workers_with_config(
        workers: usize,
        mut config: nxrt_engine::EngineConfig,
    ) -> anyhow::Result<EngineDriver> {
        let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        config.native_device = Some(nxrt_engine::NativeDecodeDevice::Cpu);
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let (engine, factory) = native_worker_pool(model, config)?;
                Ok((engine, (), Arc::new(factory)))
            },
            crate::ParallelWorkerCount::new(workers).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )?;
        assert!(driver.has_native_decode_session);
        Ok(driver)
    }

    #[tokio::test]
    async fn registration_race_and_rebind_isolate_each_portable_owner() -> anyhow::Result<()> {
        for driver in [portable_decoder(2)?, portable_driver(2)?] {
            let registry = SessionRegistry::new(1);
            let register =
                |worker| driver.register_session(&registry, "same".into(), Some(worker), None);
            let (left, right) =
                tokio::join!(register(WorkerId::PRIMARY), register(WorkerId::new(1)));
            let (winner, refusal) = match (left, right) {
                (Ok(winner), Err(error)) | (Err(error), Ok(winner)) => (winner, error),
                results => panic!("expected exactly one published session, got {results:?}"),
            };
            assert!(matches!(
                refusal.downcast_ref::<crate::session::SessionRegistryError>(),
                Some(crate::session::SessionRegistryError::AlreadyBound)
            ));
            assert!(winner.evicted.is_none());
            let original = winner.binding;
            let worker = original.placement().worker;
            for status in driver.worker_statuses() {
                assert_eq!(
                    status.worker.live_sessions,
                    usize::from(status.worker.id == worker)
                );
            }
            assert!(registry.acquire(original.clone(), "alias").is_err());
            assert!(
                SessionRegistry::new(1)
                    .acquire(original.clone(), "same")
                    .is_err()
            );
            session_turn(&driver, &registry, "same", vec![1]).await?;
            let point = driver
                .checkpoint_session(registry.clone(), "same".into(), Default::default())
                .await?;
            let detached = registry.take_for_close("same")?;
            // Reusing a client id during retirement must give the new caller
            // independent state, even on the very same worker.
            let next = register(worker).await?;
            assert!(next.evicted.is_none());
            assert_ne!(original, next.binding);
            assert!(registry.acquire(original.clone(), "same").is_err());
            assert!(
                driver
                    .migrate_checkpoint(&point, WorkerId::new(1 - worker.index()))
                    .await
                    .is_err()
            );
            let turn = registry.acquire(next.binding.clone(), "same")?;
            driver.close_session(detached).await?;
            assert!(
                driver
                    .session_token_count(original.placement())
                    .await
                    .is_err()
            );
            assert_eq!(driver.session_token_count(turn.placement()).await?, 0);
            assert!(registry.take_for_close("same").is_err());
            drop(turn);
            driver
                .close_session(registry.take_for_close("same")?)
                .await?;
            assert_eq!(registry.leases().held(), 0);
            assert!(
                driver
                    .worker_statuses()
                    .iter()
                    .all(|status| status.worker.live_sessions == 0)
            );
            driver.shutdown();
        }
        Ok(())
    }

    #[tokio::test]
    async fn decoder_close_survives_disconnect_before_queue_admission() -> anyhow::Result<()> {
        verify_backpressured_close(decoder_workers_with_config(
            1,
            nxrt_engine::EngineConfig {
                native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
                native_max_sessions: 2,
                ..Default::default()
            },
        )?)
        .await
    }

    #[tokio::test]
    async fn workflow_close_survives_disconnect_before_queue_admission() -> anyhow::Result<()> {
        verify_backpressured_close(portable_driver(1)?).await
    }

    async fn verify_backpressured_close(driver: EngineDriver) -> anyhow::Result<()> {
        let registry = crate::session::SessionRegistry::new(1);
        let first = driver.open_session(None, None).await?;
        let second = driver.open_session(None, None).await?;
        registry.insert("first".into(), driver.binding(first))?;
        session_turn(&driver, &registry, "first", vec![1]).await?;
        let point = driver
            .checkpoint_session(registry.clone(), "first".into(), Default::default())
            .await?;
        let evicted = registry
            .insert("second".into(), driver.binding(second))?
            .unwrap();
        let deleted = registry.take_for_close("second")?;
        assert!(registry.is_empty());

        // Reserve the entire queue so neither close can reach the worker
        // before its caller disconnects. No sleeps or worker timing needed.
        let commands = driver.workers.primary_sender()?;
        let permits = commands.try_reserve_many(commands.max_capacity()).unwrap();
        assert_eq!(commands.capacity(), 0);
        for lease in [evicted, deleted] {
            let binding = lease.binding().clone();
            tokio::select! {
                biased;
                result = driver.close_session(lease) => panic!("saturated queue replied: {result:?}"),
                () = std::future::ready(()) => {}
            }
            assert!(
                registry.leases().is_held(&binding),
                "lost cleanup before queue admission"
            );
        }
        assert!(point.0.owner()?.is_current());
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 2);
        drop(permits);
        drop(commands);
        tokio::time::timeout(Duration::from_secs(5), async {
            while registry.leases().held() != 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .context("pending closes did not reach the owner")?;
        assert!(!point.0.owner()?.is_current());
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
        for old in [first, second] {
            assert!(driver.session_token_count(old).await.is_err());
        }
        // A named session cap must be fully available again.
        for _ in 0..2 {
            driver.open_session(None, None).await?;
        }
        driver.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn backpressured_close_reports_owner_failure_and_releases_lease() -> anyhow::Result<()> {
        let driver = portable_decoder(1)?;
        let registry = crate::session::SessionRegistry::new(1);
        let session = driver.open_session(None, None).await?;
        let binding = driver.binding(session);
        registry.insert("closing".into(), binding.clone())?;
        let lease = registry.take_for_close("closing")?;
        let commands = driver.workers.primary_sender()?;
        let mut permits = commands.try_reserve_many(commands.max_capacity()).unwrap();
        let close = driver.close_session(lease);
        tokio::pin!(close);
        tokio::select! {
            biased;
            result = &mut close => panic!("saturated queue replied: {result:?}"),
            () = std::future::ready(()) => {}
        }
        assert!(registry.leases().is_held(&binding));
        // The owner exits before it can process the close. A sender can
        // win the freed slot or observe a closed receiver. Neither is an ack.
        permits.next().unwrap().send(DriverCommand::Panic);
        drop(permits);
        drop(commands);
        let error = tokio::time::timeout(Duration::from_secs(5), close)
            .await?
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("stopped") && message.contains("session close"),
            "{message}"
        );
        assert!(!registry.leases().is_held(&binding));
        driver.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn portable_decoder_live_checkpoint_survives_disconnect_and_failover()
    -> anyhow::Result<()> {
        verify_live_checkpoint(portable_decoder(2)?).await
    }

    #[tokio::test]
    async fn portable_workflow_live_checkpoint_survives_disconnect_and_failover()
    -> anyhow::Result<()> {
        verify_live_checkpoint(portable_driver(2)?).await
    }

    async fn verify_live_checkpoint(driver: EngineDriver) -> anyhow::Result<()> {
        let registry = crate::session::SessionRegistry::new(2);
        let source = WorkerId::PRIMARY;
        let target = WorkerId::new(1);
        let first = driver.open_session(Some(source), None).await?;
        let control = driver.open_session(Some(source), None).await?;
        let binding = driver.binding(first);
        registry.insert("moving".into(), binding.clone())?;
        registry.insert("control".into(), driver.binding(control))?;
        let save =
            || driver.checkpoint_session(registry.clone(), "moving".into(), Default::default());
        let mut prompt = vec![1];
        let prefix = session_turn(&driver, &registry, "moving", prompt.clone()).await?;
        assert_eq!(
            session_turn(&driver, &registry, "control", prompt.clone()).await?,
            prefix
        );
        prompt.extend(prefix);
        prompt.push(1);
        let point = save().await?;
        let retained = point.clone();
        let unrelated = save().await?;
        let mut damaged = save().await?;
        Arc::get_mut(&mut damaged.0)
            .unwrap()
            .transfer
            .truncate_for_test(1)?;
        assert!(matches!(
            driver.migrate_checkpoint(&damaged, target).await,
            Err(SessionMigrationError::Refused(_))
        ));
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 0);
        assert_eq!(registry.inspect_placement("moving")?, Some(binding.clone()));
        assert!(driver.migrate_checkpoint(&point, source).await.is_err());
        let busy = registry.acquire(binding.clone(), "moving")?;
        assert!(driver.migrate_checkpoint(&point, target).await.is_err());
        drop(busy);

        // Block the old owner. A fresh export would stall here. The saved
        // point must publish before the source can process retirement.
        let release = block_worker(&driver).await;
        tokio::select! {
            result = driver.migrate_checkpoint(&point, target) => {
                panic!("blocked source cannot have retired: {result:?}")
            }
            () = async {
                let deadline = Instant::now() + Duration::from_secs(5);
                while registry.inspect_placement("moving").unwrap() == Some(binding.clone()) {
                    assert!(Instant::now() < deadline, "move waited on the source for a new export");
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            } => {}
        }
        drop(point);
        let moved = registry.inspect_placement("moving")?.unwrap();
        assert_eq!(moved.placement().worker, target);
        assert_eq!(retained.0.owner()?.binding, moved);
        assert!(registry.leases().is_held(&binding));
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while registry.leases().is_held(&binding) {
            assert!(
                Instant::now() < deadline,
                "disconnect abandoned source retirement"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 1);
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 1);

        fail_owner(&driver, target).await?;
        assert!(
            driver
                .migrate_checkpoint(&retained, source)
                .await
                .unwrap_err()
                .to_string()
                .contains("recover_session")
        );
        assert!(driver.recover_session(&unrelated, source).await.is_err());
        let restored = driver.recover_session(&retained, source).await?.placement();
        assert_eq!(restored.worker, source);
        assert_eq!(
            session_turn(&driver, &registry, "moving", prompt.clone()).await?,
            session_turn(&driver, &registry, "control", prompt).await?
        );
        let stale = driver
            .migrate_checkpoint(&retained, target)
            .await
            .unwrap_err();
        assert!(stale.to_string().contains("checkpoint is stale"));
        assert_eq!(
            registry.inspect_placement("moving")?,
            Some(driver.binding(restored))
        );
        driver.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn portable_decoder_pressure_keeps_leased_owner_and_retries_recovery()
    -> anyhow::Result<()> {
        let driver = decoder_workers_with_config(
            2,
            nxrt_engine::EngineConfig {
                native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
                native_max_sessions: 1,
                ..Default::default()
            },
        )?;
        let registry = crate::session::SessionRegistry::new(3);
        let source = driver.open_session(Some(WorkerId::PRIMARY), None).await?;
        let target = WorkerId::new(1);
        let peer = driver.open_session(Some(target), None).await?;
        registry.insert("source".into(), driver.binding(source))?;
        registry.insert("peer".into(), driver.binding(peer))?;
        let mut prompt = vec![1];
        let prefix = session_turn(&driver, &registry, "source", prompt.clone()).await?;
        assert_eq!(
            session_turn(&driver, &registry, "peer", prompt.clone()).await?,
            prefix
        );
        prompt.extend(prefix);
        prompt.push(1);
        let point = driver
            .checkpoint_session(registry.clone(), "source".into(), Default::default())
            .await?;
        let lease = registry.acquire(driver.binding(source), "source")?;
        let before = driver.session_version(&lease).await?;
        for attempt in [
            driver.open_session(Some(source.worker), None).await,
            driver
                .open_session(
                    Some(source.worker),
                    Some(nxrt_engine::PrefixCacheScope::new([1; 32])),
                )
                .await,
        ] {
            let error = attempt.unwrap_err();
            assert_eq!(
                error
                    .downcast_ref::<nxrt_engine::NativeSessionLimit>()
                    .unwrap()
                    .maximum,
                1
            );
        }
        // Anonymous work has one private cache and may not reclaim a named owner.
        let anonymous = driver
            .generate_on(
                None,
                warmup_request(),
                ToolCallPolicy::Disabled,
                None,
                GenerationDelivery::Buffered,
                None,
            )
            .await?;
        finish(anonymous).await?;
        assert_eq!(driver.session_version(&lease).await?, before);
        assert!(point.0.owner()?.is_current());
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 1);
        drop(lease);
        let refusal = driver.migrate_checkpoint(&point, target).await.unwrap_err();
        assert!(
            matches!(refusal, SessionMigrationError::Refused(ref err) if err.is::<nxrt_engine::NativeSessionLimit>())
        );
        let lease = registry.acquire(driver.binding(source), "source")?;
        assert_eq!(driver.session_version(&lease).await?, before);
        assert!(point.0.owner()?.is_current());
        drop(lease);
        fail_owner(&driver, source.worker).await?;
        let refusal = driver.recover_session(&point, target).await.unwrap_err();
        assert!(
            matches!(refusal, SessionMigrationError::Refused(ref err) if err.is::<nxrt_engine::NativeSessionLimit>())
        );
        assert_eq!(
            registry.inspect_placement("source")?.unwrap().placement(),
            source
        );
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 1);
        let expected = session_turn(&driver, &registry, "peer", prompt.clone()).await?;
        driver
            .close_session(registry.take_for_close("peer")?)
            .await?;
        let moved = driver.recover_session(&point, target).await?.placement();
        assert_eq!(moved.worker, target);
        assert_eq!(
            session_turn(&driver, &registry, "source", prompt).await?,
            expected
        );
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 1);
        driver.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn portable_decoder_move_rekeys_deltas_and_preserves_prefix_scope() -> anyhow::Result<()>
    {
        use nxrt_engine::{PrefixCacheScope, SessionPromptMode};
        let driver = portable_decoder(2)?;
        let scope = PrefixCacheScope::new([3; 32]);
        let registry = crate::session::SessionRegistry::new(1);
        let registration = driver
            .register_session(
                &registry,
                "moving".into(),
                Some(WorkerId::PRIMARY),
                Some(scope),
            )
            .await?;
        assert!(registration.evicted.is_none());
        let first = registration.binding.placement();
        let lease = || {
            registry
                .acquire(registry.get("moving").unwrap().unwrap(), "moving")
                .unwrap()
        };
        let mut append = warmup_request();
        append.options.session_prompt_mode = SessionPromptMode::Append;
        append.options.greedy = true;
        append.options.stop_on_eos = false;
        let submit = |version| {
            driver.generate_at_version(
                lease(),
                version,
                append.clone(),
                ToolCallPolicy::Disabled,
                None,
                GenerationDelivery::Buffered,
            )
        };
        let empty = driver.session_version(&lease()).await?;
        let (turn, receipt) = submit(empty).await?;
        finish(turn).await?;
        let old = receipt.committed_version().unwrap();
        let moved = driver
            .migrate_session(
                registry.clone(),
                "moving".into(),
                WorkerId::new(1),
                Default::default(),
            )
            .await?
            .placement();
        assert_eq!(first.engine_session_id, moved.engine_session_id);
        let saved = driver
            .checkpoint_session(registry.clone(), "moving".into(), Default::default())
            .await?;
        assert!(saved.0.transfer.prefix_scope() == Some(scope));
        let current = driver.session_version(&lease()).await?;
        assert_ne!(current, old);
        let (stale, rejected) = submit(old).await?;
        assert_eq!(
            stale.admission.await?.unwrap_err().kind,
            DriverFailureKind::SessionConflict
        );
        assert!(rejected.committed_version().is_none());
        assert!(saved.0.owner()?.is_current());
        let (turn, receipt) = submit(current).await?;
        let result = finish(turn).await?;
        assert_eq!(result.prefix_cache_hit_len, 1);
        assert_eq!(result.timings.unwrap().prompt_tokens, 2);
        assert_eq!(driver.session_token_count(moved).await?, 4);
        assert_eq!(
            receipt.committed_version(),
            Some(driver.session_version(&lease()).await?)
        );
        assert!(!saved.0.owner()?.is_current());
        driver.shutdown();
        Ok(())
    }

    async fn verify_session_recovery(driver: EngineDriver) -> anyhow::Result<()> {
        let failed = WorkerId::new(1);
        let target = WorkerId::PRIMARY;
        let first = driver.open_session(Some(failed), None).await?;
        let second = driver.open_session(Some(target), None).await?;
        let registry = crate::session::SessionRegistry::new(2);
        let binding = driver.binding(first);
        registry.insert("moving".into(), binding.clone())?;
        registry.insert("control".into(), driver.binding(second))?;
        let save =
            || driver.checkpoint_session(registry.clone(), "moving".into(), Default::default());
        let mut prompt = vec![1];
        let mut stale = None;
        for _ in 0..2 {
            let prefix = session_turn(&driver, &registry, "moving", prompt.clone()).await?;
            assert_eq!(
                prefix,
                session_turn(&driver, &registry, "control", prompt.clone()).await?
            );
            prompt.extend(prefix);
            prompt.push(1);
            if stale.is_none() {
                stale = Some(save().await?);
            }
        }
        let old = stale.unwrap();
        let current = save().await?;
        let mut damaged = save().await?;
        let count = driver.session_token_count(first).await?;
        let err = driver.recover_session(&current, target).await.unwrap_err();
        assert!(err.to_string().contains("has not failed and exited"));
        fail_owner(&driver, failed).await?;
        let err = driver.recover_session(&old, target).await.unwrap_err();
        assert!(err.to_string().contains("checkpoint is stale"));
        Arc::get_mut(&mut damaged.0)
            .unwrap()
            .transfer
            .truncate_for_test(1)?;
        assert!(matches!(
            driver.recover_session(&damaged, target).await,
            Err(SessionMigrationError::Refused(_))
        ));
        assert_eq!(registry.inspect_placement("moving")?, Some(binding.clone()));
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 1);
        let lease = registry.acquire(binding.clone(), "moving")?;
        assert!(driver.recover_session(&current, target).await.is_err());
        drop(lease);
        // Disconnect after enqueue, before the peer can read the file. The
        // command must retain the source lease until placement is published.
        let release = block_worker(&driver).await;
        tokio::select! {
            biased;
            result = driver.recover_session(&current, target) => {
                panic!("blocked peer cannot have replied: {result:?}")
            }
            () = std::future::ready(()) => {}
        }
        assert!(registry.leases().is_held(&binding));
        assert!(driver.recover_session(&current, target).await.is_err());
        release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert!(!registry.leases().is_held(&binding));
        let moved = registry.inspect_placement("moving")?.unwrap().placement();
        assert_eq!(moved.worker, target);
        assert!(driver.recover_session(&current, target).await.is_err());
        assert_eq!(driver.session_token_count(moved).await?, count);
        assert_eq!(
            session_turn(&driver, &registry, "moving", prompt.clone()).await?,
            session_turn(&driver, &registry, "control", prompt).await?
        );
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 2);
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 0);
        driver.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn portable_decoder_moves_between_live_workers() -> anyhow::Result<()> {
        verify_portable_migration(portable_decoder(2)?, false).await
    }

    async fn verify_portable_migration(
        driver: EngineDriver,
        fail_retirement: bool,
    ) -> anyhow::Result<()> {
        let first = driver.open_session(Some(WorkerId::PRIMARY), None).await?;
        let second = driver.open_session(Some(WorkerId::new(1)), None).await?;
        assert_ne!(first.worker, second.worker);
        assert_eq!(driver.session_token_count(first).await?, 0);
        assert_eq!(driver.session_token_count(second).await?, 0);
        let registry = crate::session::SessionRegistry::new(2);
        let binding = driver.binding(first);
        registry.insert("moving".into(), binding.clone())?;
        registry.insert("control".into(), driver.binding(second))?;
        let mut prompt = vec![1];
        let prefix = session_turn(&driver, &registry, "moving", prompt.clone()).await?;
        assert_eq!(
            prefix,
            session_turn(&driver, &registry, "control", prompt.clone()).await?
        );
        prompt.extend(prefix);
        prompt.push(1);
        assert!(matches!(
            driver
                .migrate_session(
                    registry.clone(),
                    "moving".into(),
                    second.worker,
                    SessionTransferLimits {
                        storage: SessionTransferStorage::Host,
                        native: nxrt_engine::NativeStateFileLimits {
                            max_bytes: 1,
                            ..Default::default()
                        },
                        workflow: nxrt_engine::WorkflowStateFileLimits {
                            max_bytes: 1,
                            ..Default::default()
                        },
                    },
                )
                .await,
            Err(SessionMigrationError::Refused(_))
        ));
        assert_eq!(registry.inspect_placement("moving")?, Some(binding.clone()));
        let count = driver.session_token_count(first).await?;
        assert!(count > 0);
        let (lease, mut damaged) = driver
            .export_session(
                registry.clone(),
                "moving".into(),
                registry.acquire(binding.clone(), "moving")?,
                None,
                Default::default(),
            )
            .await?;
        Arc::get_mut(&mut damaged.0)
            .unwrap()
            .transfer
            .truncate_for_test(0)?;
        assert!(matches!(
            driver
                .import_session(
                    &damaged,
                    lease,
                    driver.workers.reserve_session_on(second.worker)?,
                    SessionImport::Move,
                )
                .await,
            Err(SessionMigrationError::Refused(_))
        ));
        assert_eq!(registry.inspect_placement("moving")?, Some(binding.clone()));
        assert_eq!(driver.session_token_count(first).await?, count);
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 1);
        let publication = if fail_retirement {
            let error = driver
                .migrate_session_with_retirement(
                    LiveMigration::Export {
                        registry: registry.clone(),
                        client_id: "moving".into(),
                        limits: Default::default(),
                    },
                    second.worker,
                    move |_, lease| async move {
                        assert_eq!(lease.placement(), first);
                        anyhow::bail!("injected source retirement failure")
                    },
                )
                .await
                .expect_err("source retirement was refused");
            assert!(error.to_string().contains("do not retry migration"));
            let SessionMigrationError::RetirementFailed {
                destination,
                source_placement,
                error,
            } = error
            else {
                anyhow::bail!("expected a committed destination, got {error:#}");
            };
            assert_eq!(source_placement, first);
            assert_eq!(destination.placement().worker, second.worker);
            assert_eq!(error.to_string(), "injected source retirement failure");
            assert_eq!(driver.session_token_count(first).await?, count);
            *destination
        } else {
            driver
                .migrate_session(
                    registry.clone(),
                    "moving".into(),
                    second.worker,
                    Default::default(),
                )
                .await?
        };
        let moved = publication.placement();
        assert_eq!(
            registry.inspect_placement("moving")?,
            Some(driver.binding(moved))
        );
        let lease = registry.acquire(driver.binding(moved), "moving")?;
        assert_eq!(
            driver.session_version(&lease).await?,
            *publication.version()
        );
        drop(lease);
        assert!(matches!(
            registry.acquire(binding, "moving"),
            Err(nxrt_engine::PackageExecutionError::SessionPlacementChanged { .. })
        ));
        assert_eq!(driver.session_token_count(moved).await?, count);
        assert_eq!(
            session_turn(&driver, &registry, "moving", prompt.clone()).await?,
            session_turn(&driver, &registry, "control", prompt).await?
        );
        assert_eq!(
            driver.worker_statuses()[0].worker.live_sessions,
            usize::from(fail_retirement)
        );
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 2);
        driver.shutdown();
        Ok(())
    }

    #[test]
    fn i32_max_owners_are_refused_by_real_host_backing_before_additional_workers() {
        use nxrt_engine::MemoryAuthorityProvider;
        use nxrt_memory_api::Tier;
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-scalar-gqa");
        let mut config = nxrt_engine::EngineConfig {
            decode_backend: nxrt_engine::EngineDecodeBackend::Native,
            native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        config.limits.host_ram_limit = ResourceLimit::Bytes(32 * 1024 * 1024);
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let manager = provider.process_memory_manager();
        let additions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = additions.clone();
        let error = match EngineDriver::start_inner(
            move || {
                let engine = Engine::from_dir_with_memory_authority_provider(
                    &path,
                    config.clone(),
                    provider.clone(),
                )?;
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
        use nxrt_engine::MemoryAuthorityProvider;
        use nxrt_memory_api::Tier;
        let package = crate::tests::external_weight_mtp_worker_fixture();
        let path = package.path().to_path_buf();
        let config = crate::tests::explicit_native_mtp_worker_config(&path);
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let manager = provider.process_memory_manager();
        let observed = manager.clone();
        let caller = thread::current().id();
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
        let error = match EngineDriver::start_inner(
            move || {
                let engine = Engine::from_dir_with_memory_authority_provider(
                    &path,
                    config.clone(),
                    provider.clone(),
                )?;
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
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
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

    fn pending_route() -> (
        DriverRoute,
        oneshot::Receiver<Result<(), DriverFailure>>,
        DriverEventReceiver,
    ) {
        let (admission, admission_rx) = oneshot::channel();
        let (events, events_rx) = driver_event_channel(1);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        (
            DriverRoute {
                admission: Some(admission),
                events,
                _permit: WorkerPermit::untracked(permit),
                metrics: GenerationMetrics::start(),
            },
            admission_rx,
            events_rx,
        )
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
            let wrapped =
                anyhow::Error::new(error).context("prepare actual interpreted generation");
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
        let processor =
            nxrt_preprocess::image::ImagePreprocessor::from_input(&[1, 3, 2, 2]).unwrap();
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
        let mapped_physical_error: anyhow::Error =
            nxrt_memory_api::MemoryError::CapacityUnavailable {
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
    fn actual_process_capacity_refusal_preserves_typed_source_and_memory_overload()
    -> anyhow::Result<()> {
        use nxrt_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
        use nxrt_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryLimits, ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 0,
            ..ProcessMemoryLimits::UNLIMITED
        })?;
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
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
        let error =
            anyhow::Error::new(source).context("prepare response payload before publication");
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
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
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
                request.options.speculative_mode =
                    Some(nxrt_engine::SpeculativeMode::PromptLookup {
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
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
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

    fn warmup_request() -> GenerateRequest {
        GenerateRequest {
            prompt: nxrt_engine::GeneratePrompt::TokenIds(vec![0]),
            options: GenerateOptions {
                max_new_tokens: 1,
                ..GenerateOptions::default()
            },
        }
    }

    /// A lone request with nothing else outstanding must be admitted at once.
    ///
    /// This is the regression that made the "solo fast path" not fast: the loop
    /// had no exit for this case except the settle deadline, so every solo
    /// generation on a batching-capable engine paid MICROBATCH_MIN_WAIT of
    /// first-token latency before taking a path that was supposed to skip the
    /// batching machinery entirely.
    #[test]
    fn a_solo_request_is_admitted_without_waiting_to_settle() {
        assert_eq!(
            admission_step(1, 1, 0, true, false),
            AdmissionStep::Admit,
            "a solo request must not wait out the settle window"
        );
    }

    /// The same request must still be admitted once the window has closed.
    #[test]
    fn a_solo_request_is_admitted_after_the_settle_window_too() {
        assert_eq!(admission_step(1, 1, 0, true, true), AdmissionStep::Admit);
    }

    /// An outstanding sibling holds the batch open to the hard deadline.
    #[test]
    fn an_outstanding_sibling_holds_the_batch_open() {
        assert_eq!(
            admission_step(1, 2, 0, true, false),
            AdmissionStep::WaitForSibling
        );
        assert_eq!(
            admission_step(1, 2, 0, true, true),
            AdmissionStep::WaitForSibling,
            "a sibling outranks the settle deadline"
        );
    }

    /// A sibling that stops being outstanding must release the request.
    ///
    /// `saw_pending_sibling` used to latch, so a single transient over-count
    /// pinned a lone request to the slow continuous-batch path for the rest of
    /// the admission window even after the supposed sibling had drained.
    #[test]
    fn a_sibling_that_drains_stops_holding_the_batch() {
        assert_eq!(
            admission_step(1, 2, 0, true, false),
            AdmissionStep::WaitForSibling
        );
        // Next iteration: the sibling is gone.
        assert_eq!(
            admission_step(1, 1, 0, true, false),
            AdmissionStep::Admit,
            "the decision must be re-derived, not latched"
        );
    }

    /// Having just accepted an arrival, wait briefly for its neighbours.
    #[test]
    fn a_fresh_arrival_waits_out_the_settle_window() {
        assert_eq!(
            admission_step(2, 2, 1, true, false),
            AdmissionStep::WaitToSettle,
            "an arrival suggests more may be in flight"
        );
        assert_eq!(
            admission_step(2, 2, 1, true, true),
            AdmissionStep::Admit,
            "but only until the window closes"
        );
    }

    /// Queued commands mean more work is available, so do not admit early.
    #[test]
    fn queued_commands_prevent_the_early_solo_exit() {
        assert_eq!(
            admission_step(1, 1, 0, false, false),
            AdmissionStep::WaitToSettle,
            "a non-empty deferred queue is not a solo request"
        );
    }
}

#[cfg(test)]
mod driver_delivery_tests {
    fn fixture_text(text: &str) -> nxrt_engine::Utf8Text {
        nxrt_engine::Utf8Text::copy_from(
            nxrt_engine::ProcessorAllocationScope::standalone(text.len() as u64),
            text,
            nxrt_engine::ProcessorAllocationRole::Output,
        )
        .unwrap()
    }

    use super::*;
    use nxrt_engine::FinishReason;

    fn token(id: u32) -> GenerateToken {
        GenerateToken {
            channels: None,
            timings: None,
            logprob: None,
            token_id: id,
            text: fixture_text(&format!("t{id}")),
            finish_reason: None,
        }
    }

    fn result(tokens: usize) -> GenerateResult {
        GenerateResult {
            channels: None,
            channel_fragments: Default::default(),
            timings: None,
            retained_cache_tokens: 0,
            text_fragments: nxrt_engine::TokenTextFragments::empty(),
            preserved_tokens: Default::default(),
            text: fixture_text("done"),
            token_ids: nxrt_engine::TokenIds::copy_from(
                nxrt_engine::ProcessorAllocationScope::standalone(
                    u64::try_from(tokens.checked_mul(4).unwrap()).unwrap(),
                ),
                &(0..tokens as u32).collect::<Vec<_>>(),
                nxrt_engine::ProcessorAllocationRole::Output,
            )
            .unwrap(),
            finish_reason: FinishReason::EosToken,
            tool_calls: Vec::new(),
            prefix_cache_hit_len: 0,
            logprobs: None,
            budget_cap: None,
        }
    }

    /// The defect: a generation longer than the output buffer aborted, and the
    /// terminal event was then dropped into the same full buffer, so the client
    /// was told the stream ended rather than what happened. A single request
    /// owns its channel, so the driver must wait for capacity instead.
    #[test]
    fn a_generation_longer_than_the_output_buffer_still_delivers_every_event() {
        let (events, mut rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let produced = DRIVER_OUTPUT_BUFFER * 3;
        let sender = thread::spawn(move || {
            for _ in 0..produced {
                deliver_event(&events, DriverEvent::Token(token(0)))
                    .expect("a live receiver must accept every token");
            }
            deliver_event(&events, DriverEvent::Finished(result(0)))
                .expect("the terminal event must not be dropped for a full buffer");
        });

        let mut tokens = 0;
        let mut finished = false;
        while let Some(event) = rx.blocking_recv() {
            match event {
                DriverEvent::Token(_) => tokens += 1,
                DriverEvent::PromptProgress(_) => {}
                DriverEvent::WorkflowPublications(_) => {}
                DriverEvent::Finished(_) => {
                    finished = true;
                    break;
                }
                DriverEvent::Error(error) => panic!("unexpected failure: {}", error.message),
            }
        }
        sender.join().expect("sender thread panicked");
        assert_eq!(tokens, produced);
        assert!(finished, "the result must reach the caller");
    }

    /// A receiver that is genuinely gone must still be reported, so a
    /// disconnected client stops the generation instead of blocking it forever.
    #[test]
    fn a_dropped_receiver_is_reported_as_a_closed_stream() {
        let (events, rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        drop(rx);
        let error = deliver_event(&events, DriverEvent::Token(token(0)))
            .expect_err("a dropped receiver cannot accept events");
        assert!(error.to_string().contains("stream receiver closed"));
    }

    /// Waiting for capacity must stay bounded. These paths run on the driver's
    /// one dedicated thread, so a consumer that holds its receiver but never
    /// reads it has to be abandoned, or every later request waits behind it.
    /// It is reported as stalled, not as closed, because those differ.
    #[test]
    fn a_receiver_that_never_reads_is_abandoned_within_the_budget() {
        let (events, _held) = driver_event_channel(1);
        deliver_event(&events, DriverEvent::Token(token(0))).expect("the first event fits");

        let started = Instant::now();
        let error = deliver_event(&events, DriverEvent::Token(token(0)))
            .expect_err("a receiver that never reads cannot be waited on forever");
        let waited = started.elapsed();

        assert!(error.to_string().contains("stream consumer stalled"));
        assert!(waited >= DELIVERY_GRACE, "gave up too early: {waited:?}");
        assert!(
            waited < DELIVERY_GRACE * 3,
            "held the driver far past the budget: {waited:?}"
        );
    }

    fn route(capacity: usize) -> (DriverRoute, DriverEventReceiver) {
        let (events, events_rx) = driver_event_channel(capacity);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        (
            DriverRoute {
                admission: None,
                events,
                _permit: WorkerPermit::untracked(permit),
                metrics: GenerationMetrics::start(),
            },
            events_rx,
        )
    }

    #[tokio::test]
    async fn full_channel_applies_backpressure_instead_of_failing() {
        // Regression: a generation longer than the bounded channel used to abort
        // with "stream receiver closed: no available capacity" even though the
        // consumer was alive and reading.
        let (events, mut events_rx) = driver_event_channel(2);
        let producer = tokio::task::spawn_blocking(move || {
            for id in 0..8 {
                deliver_driver_event(&events, DriverEvent::Token(token(id)), DELIVERY_GRACE)
                    .expect("live consumer must not be treated as disconnected");
            }
        });

        let mut seen = Vec::new();
        while let Some(DriverEvent::Token(token)) = events_rx.recv().await {
            seen.push(token.token_id);
        }
        producer.await.unwrap();
        assert_eq!(seen, (0..8).collect::<Vec<_>>(), "no token may be dropped");
    }

    #[tokio::test]
    async fn dropped_consumer_reports_disconnect() {
        let (events, events_rx) = driver_event_channel(1);
        drop(events_rx);
        let failed = tokio::task::spawn_blocking(move || {
            deliver_driver_event(&events, DriverEvent::Token(token(0)), DELIVERY_GRACE).is_err()
        })
        .await
        .unwrap();
        assert!(
            failed,
            "a closed channel must surface as a delivery failure"
        );
    }

    #[tokio::test]
    async fn slow_batch_consumer_keeps_route_and_receives_terminal_event() {
        let handle = ContinuousBatchHandle { id: 7 };
        let (driver_route, mut events_rx) = route(2);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        let mut events: Vec<_> = (0..6)
            .map(|id| ContinuousBatchEvent::Token {
                handle,
                token: token(id),
            })
            .collect();
        events.push(ContinuousBatchEvent::Finished {
            handle,
            result: result(6),
        });

        let routing = tokio::task::spawn_blocking(move || {
            route_continuous_events(events, &mut routes, &mut abandoned);
            (routes.len(), abandoned.len())
        });

        let mut tokens = Vec::new();
        let mut finished = false;
        while let Some(event) = events_rx.recv().await {
            match event {
                DriverEvent::Token(token) => tokens.push(token.token_id),
                DriverEvent::PromptProgress(_) => {}
                DriverEvent::WorkflowPublications(_) => {}
                DriverEvent::Finished(_) => finished = true,
                DriverEvent::Error(error) => panic!("unexpected failure: {error:?}"),
            }
        }

        let (live, abandoned) = routing.await.unwrap();
        assert_eq!(tokens, (0..6).collect::<Vec<_>>());
        assert!(finished, "the terminal event must survive a full channel");
        assert_eq!(abandoned, 0, "a reading consumer must not be abandoned");
        assert_eq!(live, 0, "the finished route is retired, not abandoned");
    }

    #[tokio::test]
    async fn aborted_continuous_turn_publishes_only_an_error() {
        let handle = ContinuousBatchHandle { id: 13 };
        let (driver_route, mut events_rx) = route(2);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        route_continuous_events(
            vec![ContinuousBatchEvent::Aborted {
                handle,
                outcome: nxrt_engine::pipeline::TurnTransactionOutcome::AbortToBaseline {
                    transaction: nxrt_engine::pipeline::TurnTransactionId(3),
                    baseline: nxrt_engine::pipeline::TurnBaselineId(3),
                    reason: nxrt_engine::pipeline::TurnAbortReason::ExecutionFailure,
                    streams: Vec::new(),
                },
                error: "injected later execution failure".to_string(),
            }],
            &mut routes,
            &mut abandoned,
        );

        match events_rx.recv().await {
            Some(DriverEvent::Error(failure)) => assert!(
                failure
                    .message
                    .contains("aborted to its committed baseline")
                    && failure.message.contains("injected later execution failure"),
                "abort error must preserve actionable turn context: {}",
                failure.message
            ),
            Some(DriverEvent::Token(token)) => {
                panic!("aborted turn leaked DriverEvent::Token({})", token.token_id)
            }
            Some(DriverEvent::PromptProgress(_)) => {}
            Some(DriverEvent::WorkflowPublications(_)) => {
                panic!("aborted turn leaked committed workflow publications")
            }
            Some(DriverEvent::Finished(_)) => {
                panic!("aborted turn leaked a success completion")
            }
            None => panic!("aborted turn must publish an error"),
        }
        assert!(
            events_rx.recv().await.is_none(),
            "aborted turn must not publish token or success completion after its error"
        );
        assert!(routes.is_empty(), "aborted route must be retired");
        assert!(
            abandoned.is_empty(),
            "aborted route must not remain retained"
        );
    }

    #[tokio::test]
    async fn stalled_consumer_is_abandoned_after_the_grace_period() {
        // A consumer that stops draining entirely must lose its route so it
        // cannot hold up the rows batched alongside it.
        let handle = ContinuousBatchHandle { id: 11 };
        let (driver_route, _held_rx) = route(1);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        let elapsed = tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            route_continuous_events(
                (0..4).map(|id| ContinuousBatchEvent::Token {
                    handle,
                    token: token(id),
                }),
                &mut routes,
                &mut abandoned,
            );
            (started.elapsed(), routes.len(), abandoned.len())
        })
        .await
        .unwrap();

        let (duration, live, abandoned) = elapsed;
        assert_eq!(live, 0, "a stalled route is dropped");
        assert_eq!(abandoned, 1);
        assert!(
            duration < DELIVERY_GRACE * 3,
            "the driver must not wait out the grace period once per token, took {duration:?}"
        );
    }

    #[tokio::test]
    async fn disconnected_batch_consumer_is_abandoned() {
        let handle = ContinuousBatchHandle { id: 3 };
        let (driver_route, events_rx) = route(4);
        drop(events_rx);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        route_continuous_events(
            vec![ContinuousBatchEvent::Token {
                handle,
                token: token(0),
            }],
            &mut routes,
            &mut abandoned,
        );

        assert!(routes.is_empty(), "a dead consumer loses its route");
        assert_eq!(abandoned.len(), 1);
    }
}

#[cfg(test)]
mod native_batch_queue_tests {
    use super::*;
    use nxrt_engine::TokenBatchSink;
    #[test]
    fn native_batch_queue_reservation_refuses_full_and_closed_receivers_before_commit() {
        let (events, receiver) = driver_event_channel(1);
        events
            .try_send(DriverEvent::Error(DriverFailure::internal(
                "held queue fixture",
            )))
            .unwrap();
        crate::metrics::generation_queued();
        let metrics = std::sync::Arc::new(std::sync::Mutex::new(GenerationMetrics::start()));
        let mut sink = NativeBatchSink {
            events: events.clone(),
            metrics: metrics.clone(),
        };
        let before = Instant::now();
        let error = sink
            .reserve()
            .err()
            .expect("a full bounded queue cannot provide a commit permit");
        assert!(
            error.downcast_ref::<DriverDeliveryError>().is_some(),
            "{error:#}"
        );
        assert!(
            error.to_string().contains("stream consumer stalled"),
            "{error:#}"
        );
        assert!(before.elapsed() >= DELIVERY_GRACE);
        drop(receiver);
        let before = Instant::now();
        let error = sink
            .reserve()
            .err()
            .expect("a closed receiver cannot reserve a batch slot");
        assert!(
            error.to_string().contains("stream receiver closed"),
            "{error:#}"
        );
        assert!(before.elapsed() < DELIVERY_GRACE);
    }
    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }
    fn actual_ngram_engine(root: &std::path::Path) -> anyhow::Result<Engine> {
        Engine::from_dir(
            root,
            nxrt_engine::EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                speculative_mode: nxrt_engine::SpeculativeMode::NgramSimple(
                    nxrt_engine::NgramSimpleConfig::new(1, 3, 1)?,
                ),
                limits: nxrt_engine::ResourceLimits {
                    host_ram_limit: nxrt_engine::ResourceLimit::Bytes(32 * 1024 * 1024),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    }
    struct CaptureSink {
        batches: Arc<Mutex<Vec<nxrt_engine::CommittedTokenBatch>>>,
        control: nxrt_engine::pipeline::StreamingGenerationControl,
    }
    struct CapturePermit {
        batches: Arc<Mutex<Vec<nxrt_engine::CommittedTokenBatch>>>,
        control: nxrt_engine::pipeline::StreamingGenerationControl,
    }
    impl nxrt_engine::TokenBatchPermit for CapturePermit {
        fn publish(self: Box<Self>, batch: nxrt_engine::CommittedTokenBatch) {
            let mut batches = self.batches.lock().unwrap();
            assert!(
                batches.is_empty() && batches.capacity() >= 1,
                "test sink must reserve its whole owner slot before commit"
            );
            batches.push(batch);
            drop(batches);
            self.control.cancel();
        }
    }
    impl TokenBatchSink for CaptureSink {
        fn reserve(&mut self) -> anyhow::Result<Box<dyn nxrt_engine::TokenBatchPermit>> {
            Ok(Box::new(CapturePermit {
                batches: self.batches.clone(),
                control: self.control.clone(),
            }))
        }
    }
    fn actual_committed_batch() -> anyhow::Result<(
        nxrt_engine::CommittedTokenBatch,
        nxrt_engine::EngineMemoryAccounting,
    )> {
        let root = tempfile::tempdir()?;
        let cycle = fixture::build_cycle(
            root.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            ["tok22", "tok23", "tok24", "tok25"],
        )?;
        let mut engine = actual_ngram_engine(root.path())?;
        let accounting = engine.governor().memory_accounting();
        let control = nxrt_engine::pipeline::StreamingGenerationControl::new();
        let batches = Arc::new(Mutex::new(Vec::with_capacity(1)));
        let mut sink = CaptureSink {
            batches: batches.clone(),
            control: control.clone(),
        };
        let mut request = GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(
            cycle
                .iter()
                .copied()
                .cycle()
                .take(2 * cycle.len())
                .collect(),
        ));
        request.options.max_new_tokens = 6;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request.options.stop_on_eos = false;
        let error = engine
            .generate_committed_batches_with_tool_policy_sink(
                None,
                request,
                ToolCallPolicy::Disabled,
                control,
                None,
                &mut sink,
            )
            .expect_err("cancel only after the actual first multi-token physical commit");
        assert!(
            error
                .downcast_ref::<nxrt_engine::pipeline::GenerationCancelled>()
                .is_some(),
            "{error:#}"
        );
        assert!(engine.last_speculative_stats().verification_steps > 0);
        let batch = batches.lock().unwrap().remove(0);
        assert_eq!(batch.len(), 4);
        assert_eq!(
            batch
                .events()
                .iter()
                .map(|event| event.token_id)
                .collect::<Vec<_>>(),
            vec![cycle[0], cycle[1], cycle[2], cycle[3]]
        );
        drop(engine);
        assert!(
            accounting.host_snapshot().used > 0,
            "the real output owner must outlive its engine"
        );
        Ok((batch, accounting))
    }
    fn native_sink(events: DriverEventSender) -> NativeBatchSink {
        crate::metrics::generation_queued();
        NativeBatchSink {
            events,
            metrics: Arc::new(Mutex::new(GenerationMetrics::start())),
        }
    }
    #[test]
    fn native_batch_queue_first_token_drop_releases_actual_unread_owner_and_capacity()
    -> anyhow::Result<()> {
        let (batch, accounting) = actual_committed_batch()?;
        let before = accounting.host_snapshot().used;
        let (events, mut receiver) = driver_event_channel(1);
        let mut sink = native_sink(events.clone());
        let permit = sink.reserve()?;
        assert_eq!(
            events.0.capacity(),
            0,
            "the actual queue position must be reserved before physical publication"
        );
        permit.publish(batch);
        let token = match receiver.try_recv()? {
            DriverEvent::Token(token) => token,
            other => anyhow::bail!("batch receiver exposed an unexpected frame: {other:?}"),
        };
        assert!(!token.text.is_empty());
        drop(token);
        let retained = accounting.host_snapshot().used;
        assert!(
            retained > 0 && retained < before,
            "unread records and actual vector backing stay funded after the first record is released"
        );
        assert_eq!(
            events.0.capacity(),
            1,
            "one queue slot represents a whole accepted owner, not four fake callbacks"
        );
        drop(receiver);
        assert_eq!(
            accounting.host_snapshot().used,
            0,
            "dropping a partial SSE consumer must release every unread output/backing grant"
        );
        Ok(())
    }
    #[test]
    fn native_batch_queue_reserved_publish_survives_close_and_refunds_after_receiver_drop()
    -> anyhow::Result<()> {
        for dropped in [false, true] {
            let (batch, accounting) = actual_committed_batch()?;
            let (events, mut receiver) = driver_event_channel(1);
            let mut sink = native_sink(events.clone());
            let permit = sink.reserve()?;
            if dropped {
                drop(receiver);
                permit.publish(batch);
                drop(sink);
                drop(events);
            } else {
                receiver.receiver.close();
                assert!(sink.reserve().is_err(), "closing rejects new reservations");
                permit.publish(batch);
                assert!(
                    matches!(receiver.try_recv()?, DriverEvent::Token(_)),
                    "the existing permit can still transfer the already committed batch"
                );
                drop(receiver);
            }
            assert_eq!(
                accounting.host_snapshot().used,
                0,
                "reserved publication on a closed channel must eventually destroy the actual backing, not strand its funding"
            );
        }
        Ok(())
    }
    #[test]
    fn native_batch_queue_reservation_returns_on_actual_advance_error_and_same_engine_retries()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let token = fixture::build(
            root.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )?;
        let mut engine = actual_ngram_engine(root.path())?;
        let accounting = engine.governor().memory_accounting();
        let (events, mut receiver) = driver_event_channel(1);
        let mut sink = native_sink(events.clone());
        let observed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let forwards = observed.clone();
        let queue = events.clone();
        let control = GenerationControl::new()
            .with_checkpoint(move |boundary| {
                if boundary == nxrt_engine::pipeline::GenerationBoundary::AfterDecoderForward {
                    assert_eq!(
                        queue.0.capacity(),
                        0,
                        "the real NativeBatchSink permit must precede actual decoder execution"
                    );
                    forwards.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    anyhow::bail!(
                        "injected real Native advance error with reserved queue capacity"
                    );
                }
                Ok(())
            })
            .into_streaming()?;
        let mut request =
            GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(vec![token; 6]));
        request.options.max_new_tokens = 6;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request.options.stop_on_eos = false;
        let error = engine
            .generate_committed_batches_with_tool_policy_sink(
                None,
                request.clone(),
                ToolCallPolicy::Disabled,
                control,
                None,
                &mut sink,
            )
            .expect_err("actual advance error must drop its precommit queue permit");
        assert!(
            format!("{error:#}").contains("injected real Native advance error"),
            "{error:#}"
        );
        assert_eq!(observed.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(events.0.capacity(), 1);
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        assert_eq!(
            engine.native_slot_state().unwrap().materialized_tokens,
            0,
            "failed first quantum must restore the cached physical baseline"
        );
        request.options.max_new_tokens = 1;
        let result = engine.generate_committed_batches_with_tool_policy_sink(
            None,
            request,
            ToolCallPolicy::Disabled,
            nxrt_engine::pipeline::StreamingGenerationControl::new(),
            None,
            &mut sink,
        )?;
        assert_eq!(result.token_ids.as_ref(), &[token]);
        assert!(matches!(receiver.try_recv()?, DriverEvent::Token(_)));
        drop(receiver);
        drop(result);
        drop(engine);
        assert_eq!(accounting.host_snapshot().used, 0);
        Ok(())
    }
}

#[cfg(test)]
mod native_fork_publication_tests {
    use super::*;

    fn runtime() -> anyhow::Result<crate::Runtime> {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-random-state");
        crate::AppState::load_with_config(
            &directory,
            Some("native-fork-lease".into()),
            crate::ServerConfig {
                parallel: crate::ParallelWorkerCount::ONE,
                engine_config: nxrt_engine::EngineConfig {
                    decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                    native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    }

    #[tokio::test]
    async fn driver_selects_exact_live_versions_and_holds_both_leases_until_publication()
    -> anyhow::Result<()> {
        use nxrt_engine::{NativeSessionVersion, SessionPosition, SessionVersionConflict};

        async fn advance(
            driver: &EngineDriver,
            lease: SessionLeaseGuard,
            base: NativeSessionVersion,
        ) -> anyhow::Result<(NativeSessionVersion, GenerateResult)> {
            let mut request = GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(vec![0]));
            request.options.session_prompt_mode = nxrt_engine::SessionPromptMode::Append;
            request.options.max_new_tokens = 1;
            request.options.temperature = 0.;
            request.options.stop_on_eos = false;
            let (turn, receipt) = driver
                .generate_at_version(
                    lease,
                    nxrt_engine::SessionVersion::Native(base),
                    request,
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                )
                .await?;
            turn.admission.await??;
            let mut events = turn.events;
            while let Some(event) = events.recv().await {
                match event {
                    DriverEvent::Finished(result) => {
                        return Ok((decoder_stamp(receipt.committed_version().unwrap()), result));
                    }
                    DriverEvent::Error(error) => return Err(error.into()),
                    _ => {}
                }
            }
            anyhow::bail!("missing completion")
        }

        let state = runtime()?;
        let handle = state
            .registry
            .resolve("native-fork-lease")?
            .context("loaded model")?;
        let driver = &handle.engine;
        let sessions = &state.sessions;
        let lease = |id: &str| -> anyhow::Result<_> {
            Ok(sessions.acquire(sessions.get(id)?.context("missing session")?, id)?)
        };
        let parent = crate::conversation::create_session(&state, "", None).await?;
        let initial = decoder_stamp(driver.session_version(&lease(&parent)?).await?);
        let (base, _) = advance(driver, lease(&parent)?, initial).await?;
        let (child, first) =
            crate::conversation::fork_session(&state, &parent, SessionPosition::new(2)).await?;
        let first = decoder_stamp(first);
        let (middle, _) = advance(driver, lease(&child)?, first).await?;
        let (leaf, tip) =
            crate::conversation::fork_session(&state, &child, SessionPosition::new(4)).await?;
        let tip = decoder_stamp(tip);
        let (tip, _) = advance(driver, lease(&leaf)?, tip).await?;
        assert!(
            driver
                .promote_session_at_version(
                    lease(&parent)?,
                    nxrt_engine::SessionVersion::Native(base),
                    lease(&leaf)?,
                    nxrt_engine::SessionVersion::Native(tip)
                )
                .await
                .is_err()
        );
        let selected = decoder_stamp(
            driver
                .promote_session_at_version(
                    lease(&child)?,
                    nxrt_engine::SessionVersion::Native(middle),
                    lease(&leaf)?,
                    nxrt_engine::SessionVersion::Native(tip),
                )
                .await?,
        );
        assert_ne!(selected, middle);
        assert_eq!(sessions.leases().held(), 0);
        crate::conversation::delete_session(&state, &leaf).await?;
        let choose = |parent_stamp, child_stamp| -> anyhow::Result<_> {
            Ok(Box::pin(driver.promote_session_at_version(
                lease(&parent)?,
                nxrt_engine::SessionVersion::Native(parent_stamp),
                lease(&child)?,
                nxrt_engine::SessionVersion::Native(child_stamp),
            )))
        };

        for (p, c) in [(selected, base), (base, first)] {
            let err = choose(p, c)?.await.unwrap_err();
            assert!(err.is::<SessionVersionConflict>(), "{err:#}");
            assert_eq!(
                decoder_stamp(driver.session_version(&lease(&parent)?).await?),
                base
            );
            assert_eq!(
                decoder_stamp(driver.session_version(&lease(&child)?).await?),
                selected
            );
        }

        // Drop before worker admission, then lose the reply after publication.
        for cancel_queued in [true, false] {
            let release = admission_tests::block_worker(driver).await;
            let mut pending = choose(base, selected)?;
            tokio::select! {
                biased;
                done = &mut pending => panic!("blocked worker completed: {done:?}"),
                _ = tokio::task::yield_now() => {}
            }
            let mut reply = Some(pending);
            if cancel_queued {
                drop(reply.take());
            }
            assert!(lease(&parent).is_err());
            assert!(lease(&child).is_err());
            release.send(()).unwrap();
            admission_tests::wait_for_prior_commands(driver).await;
            drop(reply);
            assert_eq!(sessions.leases().held(), 0);
            let now = decoder_stamp(driver.session_version(&lease(&parent)?).await?);
            assert_eq!(now == base, cancel_queued);
            assert_eq!(
                decoder_stamp(driver.session_version(&lease(&child)?).await?),
                selected
            );
        }
        assert!(
            choose(base, selected)?
                .await
                .unwrap_err()
                .is::<SessionVersionConflict>()
        );
        let promoted = decoder_stamp(driver.session_version(&lease(&parent)?).await?);
        assert_eq!(
            driver
                .session_token_count(lease(&parent)?.placement())
                .await?,
            6
        );
        let (_, oracle) = advance(driver, lease(&child)?, selected).await?;
        crate::conversation::delete_session(&state, &child).await?;
        let (_, actual) = advance(driver, lease(&parent)?, promoted).await?;
        assert_eq!(actual.token_ids.as_slice(), oracle.token_ids.as_slice());
        crate::conversation::delete_session(&state, &parent).await?;
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
        Ok(())
    }

    #[tokio::test]
    async fn driver_fork_retains_source_lease_until_registry_publication_or_cleanup()
    -> anyhow::Result<()> {
        let state = runtime()?;
        let handle = state
            .registry
            .resolve("native-fork-lease")?
            .context("test model is loaded")?;
        let driver = &handle.engine;
        let registration = driver
            .register_session(&state.sessions, "source".into(), None, None)
            .await?;
        assert!(registration.evicted.is_none());
        let binding = registration.binding;
        let foreign = SessionRegistry::new(1);
        let error = driver
            .fork_session(
                foreign.clone(),
                state.sessions.acquire(binding.clone(), "source")?,
                nxrt_engine::SessionPosition::new(0),
                "foreign".into(),
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("another registry"));
        assert!(foreign.is_empty());
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 1);
        let fork = |id: &str| -> anyhow::Result<_> {
            let lease = state.sessions.acquire(binding.clone(), "source")?;
            Ok(Box::pin(driver.fork_session(
                state.sessions.clone(),
                lease,
                nxrt_engine::SessionPosition::new(0),
                id.to_owned(),
            )))
        };
        let live = || driver.worker_statuses()[0].worker.live_sessions;

        // Hold the registry decision while the worker creates the child.
        // Cancel after engine admission but before publication.
        let release = admission_tests::block_worker(driver).await;
        let mut pending = fork("cancelled")?;
        tokio::select! {
            biased;
            result = &mut pending => panic!("unexpected publication: {result:?}"),
            _ = tokio::task::yield_now() => {}
        }
        let gate = state.sessions.block_publication()?;
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            while live() != 2 {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        assert!(state.sessions.leases().is_held(&binding));
        drop(pending);
        assert!(state.sessions.leases().is_held(&binding));
        drop(gate);
        admission_tests::wait_for_prior_commands(driver).await;
        assert!(state.sessions.inspect_placement("cancelled")?.is_none());
        assert_eq!(live(), 1);

        // A worker can publish and take the next command without the
        // caller polling an intermediate offer. Losing the reply after
        // this decision must leave the committed binding intact.
        let release = admission_tests::block_worker(driver).await;
        let mut pending = fork("published")?;
        tokio::select! {
            biased;
            result = &mut pending => panic!("fork ran on a blocked worker: {result:?}"),
            _ = tokio::task::yield_now() => {}
        }
        assert!(state.sessions.acquire(binding.clone(), "source").is_err());
        release.send(()).unwrap();
        admission_tests::wait_for_prior_commands(driver).await;
        drop(pending);
        assert!(!state.sessions.leases().is_held(&binding));
        let child = state
            .sessions
            .inspect_placement("published")?
            .context("missing committed child")?;
        assert_eq!(driver.session_token_count(child.placement()).await?, 0);
        assert_eq!(live(), 2);

        // An impossible fork must complete without waiting for the worker.
        let release = admission_tests::block_worker(driver).await;
        let error = tokio::select! {
            biased;
            result = fork("published")? => result.unwrap_err(),
            () = std::future::ready(()) => panic!("dispatched a duplicate fork"),
        };
        release.send(()).unwrap();
        assert!(matches!(
            error.downcast_ref::<crate::session::SessionRegistryError>(),
            Some(crate::session::SessionRegistryError::AlreadyBound)
        ));
        assert_eq!(state.sessions.inspect_placement("published")?, Some(child));
        assert_eq!(live(), 2);
        driver
            .close_session(state.sessions.take_for_close("published")?)
            .await?;
        let source_lease = state.sessions.take_for_close("source")?;
        handle.engine.close_session(source_lease).await?;
        Ok(())
    }
}
