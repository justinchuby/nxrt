use super::*;

#[tokio::test]
async fn portable_park_serializes_clones_despite_lost_replies_and_name_reuse() -> anyhow::Result<()>
{
    let driver = portable_decoder(2)?;
    let registry = SessionRegistry::new(2);
    let primary = WorkerId::PRIMARY;
    let peer = WorkerId::new(1);
    let register = |worker| driver.register_session(&registry, "idle".into(), Some(worker), None);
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
async fn portable_peer_branch_keeps_parent_cut_until_the_parent_advances() -> anyhow::Result<()> {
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
async fn portable_peer_branch_rechecks_the_slot_after_queued_competition() -> anyhow::Result<()> {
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
async fn portable_peer_branch_cancel_and_damage_leave_recovery_available() -> anyhow::Result<()> {
    let driver = portable_decoder(3)?;
    let registry = SessionRegistry::new(2);
    let from = driver.open_session(Some(WorkerId::new(1)), None).await?;
    let parent = driver.binding(from);
    registry.insert("parent".into(), parent.clone())?;
    session_turn(&driver, &registry, "parent", vec![1]).await?;
    let save = || driver.checkpoint_session(registry.clone(), "parent".into(), Default::default());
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
    let original =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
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

#[tokio::test]
async fn registration_race_and_rebind_isolate_each_portable_owner() -> anyhow::Result<()> {
    for driver in [portable_decoder(2)?, portable_driver(2)?] {
        let registry = SessionRegistry::new(1);
        let register =
            |worker| driver.register_session(&registry, "same".into(), Some(worker), None);
        let (left, right) = tokio::join!(register(WorkerId::PRIMARY), register(WorkerId::new(1)));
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
