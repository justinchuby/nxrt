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

    fn native_worker_pool(
        path: std::path::PathBuf,
        config: nxrt_engine::EngineConfig,
    ) -> anyhow::Result<(Engine, OwnerEngineWorkerFactory)> {
        let provider = Arc::new(nxrt_engine::ResourceManager::new(config.limits.vram_limit));
        let engine = Engine::from_dir_with_resources(&path, config.clone(), provider.clone())?;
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

    fn portable_driver(workers: usize) -> anyhow::Result<EngineDriver> {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decoder");
        let config = nxrt_engine::EngineConfig {
            decode_backend: nxrt_engine::EngineDecodeBackend::Native,
            native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
            native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
            ..Default::default()
        };
        let provider = Arc::new(nxrt_engine::ResourceManager::new(config.limits.vram_limit));
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine =
                    Engine::from_dir_with_resources(&path, config.clone(), provider.clone())?;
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

    mod bursts;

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

    fn warmup_request() -> GenerateRequest {
        GenerateRequest {
            prompt: nxrt_engine::GeneratePrompt::TokenIds(vec![0]),
            options: GenerateOptions {
                max_new_tokens: 1,
                ..GenerateOptions::default()
            },
        }
    }

    mod batch;
    mod failures;
    mod ownership;
    mod parking;
    mod pressure;
    mod reload_policy;
    mod warmup;
    mod workers;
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
        let accounting = engine.resources().memory_accounting();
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
        let accounting = engine.resources().memory_accounting();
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
