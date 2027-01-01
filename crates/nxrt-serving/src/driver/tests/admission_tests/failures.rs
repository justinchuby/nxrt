use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_session_and_embedding_calls_finish_worker_owned_cleanup() {
    let model_dir =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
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
async fn portable_native_workflow_migrates_between_two_real_serving_workers() -> anyhow::Result<()>
{
    verify_portable_migration(portable_driver(2)?, false).await
}

#[tokio::test]
async fn portable_native_workflow_retirement_failure_keeps_destination() -> anyhow::Result<()> {
    verify_portable_migration(portable_driver(2)?, true).await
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

#[tokio::test]
async fn portable_native_workflow_recovers_only_the_last_cut_after_owner_failure()
-> anyhow::Result<()> {
    verify_session_recovery(portable_driver(2)?).await
}

#[tokio::test]
async fn portable_decoder_recovers_only_the_last_cut_after_owner_failure() -> anyhow::Result<()> {
    verify_session_recovery(portable_decoder(2)?).await
}

#[tokio::test]
async fn portable_host_checkpoint_clones_share_one_grant_until_last_drop() -> anyhow::Result<()> {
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
async fn portable_disk_checkpoint_refuses_overcommit_and_survives_owner_exit() -> anyhow::Result<()>
{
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
