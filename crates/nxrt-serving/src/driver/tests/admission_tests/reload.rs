//! A checkpoint can outlive all owner threads and the model that issued it.
use super::*;

#[tokio::test]
async fn failed_single_worker_recovers_across_reloads_without_rebinding_stale_points()
-> anyhow::Result<()> {
    let path =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let runtime = rotation_runtime(2, path.clone())?;
    let models = &runtime.registry;
    let sessions = &runtime.sessions;
    let worker = WorkerId::PRIMARY;
    let first = models.load("a").await?;
    let driver = &first.engine;
    let original = driver
        .register_session(sessions, "moving".into(), Some(worker), None)
        .await?
        .binding;
    let save = || driver.checkpoint_session(sessions.clone(), "moving".into(), Default::default());
    let mut prompt = vec![1];
    prompt.extend(session_turn(driver, sessions, "moving", prompt.clone()).await?);
    let stale = save().await?;
    prompt.push(1);
    prompt.extend(session_turn(driver, sessions, "moving", prompt.clone()).await?);
    let point = save().await?;
    let other = save().await?;
    let old_worker = Arc::downgrade(driver.workers.primary());
    fail_owner(driver, worker).await?;
    drop(first);
    models.unload("a")?;
    assert!(old_worker.upgrade().is_none());

    let wrong = models.load("b").await?;
    let denial = wrong
        .engine
        .estimate_checkpoint_restore(&point, worker)
        .await
        .unwrap_err();
    assert!(
        denial.to_string().contains("belongs to model"),
        "{denial:#}"
    );
    let error = wrong
        .engine
        .recover_session(&point, worker)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("belongs to model"), "{error:#}");
    let foreign = rotation_runtime(1, path)?;
    let other_server = foreign.registry.load("a").await?;
    let error = other_server
        .engine
        .recover_session(&point, worker)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("memory authority"), "{error:#}");
    assert_eq!(
        other_server.engine.worker_statuses()[0]
            .worker
            .live_sessions,
        0
    );

    let second = models.load("a").await?;
    let next = &second.engine;
    let error = next.recover_session(&stale, worker).await.unwrap_err();
    assert!(
        error.to_string().contains("checkpoint is stale"),
        "{error:#}"
    );
    assert_eq!(
        sessions.inspect_placement("moving")?,
        Some(original.clone())
    );
    assert_eq!(sessions.leases().held(), 0);
    let claim = next.recover_session(&point, worker).await?;
    let moved = claim.placement();
    let lease = sessions.acquire(next.binding(moved), "moving")?;
    assert_eq!(next.session_version(&lease).await?, *claim.version());
    drop(lease);
    assert_eq!(
        moved.engine_session_id,
        original.placement().engine_session_id
    );
    assert_ne!(moved.instance(), original.placement().instance());
    assert!(sessions.acquire(original, "moving").is_err());
    assert_eq!(
        sessions.inspect_placement("moving")?,
        Some(next.binding(moved))
    );
    assert!(next.recover_session(&other, worker).await.is_err());
    assert!(next.recover_session(&point, worker).await.is_err());
    assert_eq!(next.session_token_count(moved).await?, prompt.len());

    fail_owner(next, worker).await?;
    drop(second);
    models.unload("a")?;
    let third = models.load("a").await?;
    let driver = &third.engine;
    assert!(driver.recover_session(&other, worker).await.is_err());
    let restored = driver.recover_session(&point, worker).await?;
    assert_ne!(restored.version(), claim.version());
    let restored = restored.placement();
    assert_ne!(restored.instance(), moved.instance());
    assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 1);
    let fresh = driver
        .register_session(sessions, "fresh".into(), Some(worker), None)
        .await?;
    assert!(fresh.evicted.is_none());
    prompt.push(1);
    assert_eq!(
        session_turn(driver, sessions, "moving", prompt.clone()).await?,
        session_turn(driver, sessions, "fresh", prompt).await?
    );
    for id in ["moving", "fresh"] {
        driver.close_session(sessions.take_for_close(id)?).await?;
    }
    assert_eq!(sessions.leases().held(), 0);
    assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
    Ok(())
}

#[tokio::test]
async fn orderly_shutdown_never_authorizes_failover() -> anyhow::Result<()> {
    let path =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let runtime = rotation_runtime(1, path)?;
    let sessions = &runtime.sessions;
    let worker = WorkerId::PRIMARY;
    let first = runtime.registry.load("a").await?;
    let binding = first
        .engine
        .register_session(sessions, "old".into(), Some(worker), None)
        .await?
        .binding;
    session_turn(&first.engine, sessions, "old", vec![1]).await?;
    let point = first
        .engine
        .checkpoint_session(sessions.clone(), "old".into(), Default::default())
        .await?;
    let handle = first.engine.workers.primary().clone();
    runtime.registry.unload("a")?;
    let second = runtime.registry.load("a").await?;
    let must_refuse = async || -> anyhow::Result<()> {
        let err = second
            .engine
            .estimate_checkpoint_restore(&point, worker)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("has not failed and exited"),
            "{err:#}"
        );
        let err = second
            .engine
            .recover_session(&point, worker)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("has not failed and exited"),
            "{err:#}"
        );
        assert_eq!(sessions.inspect_placement("old")?, Some(binding.clone()));
        assert_eq!(second.engine.worker_statuses()[0].worker.live_sessions, 0);
        Ok(())
    };
    must_refuse().await?;
    drop(first);
    handle.shutdown();
    assert!(handle.is_joined());
    must_refuse().await?;
    assert_eq!(sessions.leases().held(), 0);
    Ok(())
}

#[tokio::test]
async fn workflow_reload_keeps_the_failed_binding_leased_after_disconnect() -> anyhow::Result<()> {
    use nxrt_engine::test_support::workflow_package::{fixture, save};
    let package = tempfile::tempdir()?;
    let mut metadata = fixture(package.path())?;
    metadata["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        serde_json::json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    save(package.path(), &metadata)?;
    let mut config = crate::RuntimeConfig::default();
    config.engine_config.native_state_files = nxrt_engine::NativeStateFilePolicy::Required;
    config.engine_config.limits.disk_spill_limit = Some(ResourceLimit::Bytes(1024 * 1024));
    let runtime =
        crate::Runtime::load_with_config(package.path(), Some("workflow".into()), config)?;
    let sessions = &runtime.sessions;
    let worker = WorkerId::PRIMARY;
    let first = runtime.registry.load("workflow").await?;
    let original = first
        .engine
        .register_session(sessions, "request".into(), Some(worker), None)
        .await?
        .binding;
    let tokens = session_turn(&first.engine, sessions, "request", vec![1, 2, 3]).await?;
    let save = || {
        first.engine.checkpoint_session(
            sessions.clone(),
            "request".into(),
            SessionTransferLimits {
                storage: SessionTransferStorage::Disk,
                ..Default::default()
            },
        )
    };
    let point = save().await?;
    let mut damaged = save().await?;
    Arc::get_mut(&mut damaged.0)
        .unwrap()
        .transfer
        .truncate_for_test(1)?;
    fail_owner(&first.engine, worker).await?;
    drop(first);
    runtime.registry.unload("workflow")?;
    let second = runtime.registry.load("workflow").await?;
    let driver = &second.engine;
    assert!(
        driver
            .estimate_checkpoint_restore(&damaged, worker)
            .await
            .is_err()
    );
    assert_eq!(sessions.leases().held(), 0);
    assert!(matches!(
        driver.recover_session(&damaged, worker).await,
        Err(SessionMigrationError::Refused(_))
    ));
    assert!(
        Arc::get_mut(&mut damaged.0).is_some(),
        "the failed import must release its checkpoint before replying"
    );
    drop(damaged);
    assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
    assert_eq!(
        sessions.inspect_placement("request")?,
        Some(original.clone())
    );
    assert_eq!(
        driver.resource_snapshot().await?.disk_spill.unwrap().used,
        point.retained_bytes()
    );

    let quote = driver.estimate_checkpoint_restore(&point, worker).await?;
    assert_eq!(quote.groups["history"].import_bytes, 80);
    assert_eq!(sessions.leases().held(), 0);
    let gate = block_worker(driver).await;
    tokio::select! {
        biased;
        result = driver.recover_session(&point, worker) => panic!("blocked restore replied: {result:?}"),
        () = std::future::ready(()) => {}
    }
    assert!(sessions.leases().is_held(&original));
    assert!(sessions.take_for_close("request").is_err());
    assert!(driver.recover_session(&point, worker).await.is_err());
    gate.send(()).unwrap();
    wait_for_prior_commands(driver).await;
    assert_eq!(sessions.leases().held(), 0);
    let placement = sessions.inspect_placement("request")?.unwrap().placement();
    assert_eq!(placement.instance(), driver.model_instance());
    assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 1);
    drop(point);
    assert_eq!(
        driver.resource_snapshot().await?.disk_spill.unwrap().used,
        0
    );
    // A fresh first turn and a resumed second turn intentionally differ.
    let control = driver
        .register_session(sessions, "control".into(), Some(worker), None)
        .await?;
    assert!(control.evicted.is_none());
    assert_eq!(
        session_turn(driver, sessions, "control", vec![1, 2, 3]).await?,
        tokens
    );
    let expected = session_turn(driver, sessions, "control", vec![1, 2, 3]).await?;
    assert_ne!(expected, tokens);
    assert_eq!(
        session_turn(driver, sessions, "request", vec![1, 2, 3]).await?,
        expected
    );
    for id in ["control", "request"] {
        driver.close_session(sessions.take_for_close(id)?).await?;
    }
    Ok(())
}

#[tokio::test]
async fn pinned_history_survives_parking_and_last_worker_failure() -> anyhow::Result<()> {
    use nxrt_engine::test_support::workflow_package::{fixture, pack, save};
    use std::fs;
    let source = tempfile::tempdir()?;
    let mut metadata = fixture(source.path())?;
    metadata["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        serde_json::json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    save(source.path(), &metadata)?;
    let files = tempfile::tempdir()?;
    let archive = files.path().join("model.nxrtpackage");
    let original = files.path().join("original.nxrtpackage");
    let changed = files.path().join("changed.nxrtpackage");
    pack(source.path(), &archive)?;
    metadata["pipeline"]["workflow"]["inputs"]["query"]["default"] = serde_json::json!([1., 0.]);
    save(source.path(), &metadata)?;
    pack(source.path(), &changed)?;
    source.close()?;

    let settings = || {
        let mut config = crate::RuntimeConfig::default();
        config.engine_config.native_state_files = nxrt_engine::NativeStateFilePolicy::Required;
        config.engine_config.managed_kv = nxrt_engine::managed::ManagedKvStorage::Paged;
        config.engine_config.page_size = 2;
        config
    };
    let runtime = crate::Runtime::load_with_config(&archive, Some("workflow".into()), settings())?;
    let sessions = &runtime.sessions;
    let models = &runtime.registry;
    let worker = WorkerId::PRIMARY;
    let first = models.load("workflow").await?;
    let driver = &first.engine;
    let registered = driver
        .register_session(sessions, "agent".into(), Some(worker), None)
        .await?;
    assert!(registered.evicted.is_none());
    let prompt = || vec![1, 2, 3];
    let one = session_turn(driver, sessions, "agent", prompt()).await?;
    let capture = |name: &str, storage, bytes| {
        driver.checkpoint_session(
            sessions.clone(),
            name.to_owned(),
            SessionTransferLimits {
                storage,
                workflow: nxrt_engine::WorkflowStateFileLimits {
                    max_restore_slot_host_bytes: Some(bytes),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    };
    // Five 16 B rows occupy three 2-row pages after reload. Independent
    // pools lend rows, so no additional block staging is required.
    let point = capture("agent", SessionTransferStorage::MigratableSlots, 96).await?;
    let strict = capture("agent", SessionTransferStorage::SharedSlots, 0).await?;
    let limited = driver
        .register_session(sessions, "limited".into(), Some(worker), None)
        .await?;
    assert!(limited.evicted.is_none());
    assert_eq!(
        session_turn(driver, sessions, "limited", prompt()).await?,
        one
    );
    let short = capture("limited", SessionTransferStorage::MigratableSlots, 95).await?;
    driver.park_checkpoint(&short).await?;
    assert_eq!(point.storage(), SessionTransferStorage::MigratableSlots);
    assert_eq!(point.pinned_slot_bytes(), 80);
    assert_eq!(point.retained_bytes(), strict.retained_bytes());
    assert!(driver.park_checkpoint(&strict).await.is_err());
    drop(strict);
    driver.park_checkpoint(&point).await?;
    drop(first);
    models.unload("workflow")?;

    // Same artifacts and model key but a different process memory authority.
    let foreign = crate::Runtime::load_with_config(&archive, Some("workflow".into()), settings())?;
    let other = foreign.registry.load("workflow").await?;
    let denial = other
        .engine
        .estimate_checkpoint_restore(&point, worker)
        .await
        .unwrap_err();
    assert!(
        format!("{denial:#}").contains("memory authority"),
        "{denial:#}"
    );
    let error = other
        .engine
        .resume_checkpoint(&point, worker)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("memory authority"), "{error:#}");
    drop((other, foreign));

    // Same authority and schema but a different program.
    fs::rename(&archive, &original)?;
    fs::rename(&changed, &archive)?;
    let wrong = models.load("workflow").await?;
    let denial = wrong
        .engine
        .estimate_checkpoint_restore(&point, worker)
        .await
        .unwrap_err();
    assert!(format!("{denial:#}").contains("identity"), "{denial:#}");
    let error = wrong
        .engine
        .resume_checkpoint(&point, worker)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("identity"), "{error:#}");
    assert!(point.is_parked()?);
    assert!(sessions.inspect_placement("agent")?.is_none());
    assert_eq!(wrong.engine.worker_statuses()[0].worker.live_sessions, 0);
    drop(wrong);
    models.unload("workflow")?;

    fs::rename(&archive, &changed)?;
    fs::rename(&original, &archive)?;
    let second = models.load("workflow").await?;
    let low = second
        .engine
        .estimate_checkpoint_restore(&short, worker)
        .await?;
    let ok = second
        .engine
        .estimate_checkpoint_restore(&point, worker)
        .await?;
    assert_eq!(low.host.peak_bytes(), 96);
    assert_eq!(low.groups, ok.groups);
    assert_eq!(ok.groups["history"].import_bytes, 80);
    assert!(!low.fits_limit() && ok.fits_limit());
    assert!(short.is_parked()? && point.is_parked()?);
    assert_eq!(sessions.leases().held(), 0);
    assert!(sessions.is_empty());
    assert_eq!(second.engine.worker_statuses()[0].worker.live_sessions, 0);
    let error = second
        .engine
        .resume_checkpoint(&short, worker)
        .await
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("requires 96 Host bytes"),
        "{error:#}"
    );
    assert!(short.is_parked()?);
    assert!(sessions.inspect_placement("limited")?.is_none());
    assert_eq!(second.engine.worker_statuses()[0].worker.live_sessions, 0);
    drop(short);
    let moved = second
        .engine
        .resume_checkpoint(&point, worker)
        .await?
        .placement();
    assert_eq!(second.engine.session_token_count(moved).await?, one.len());
    assert!(!point.is_parked()?);
    fail_owner(&second.engine, worker).await?;
    drop(second);
    models.unload("workflow")?;
    let third = models.load("workflow").await?;
    let driver = &third.engine;
    let retry = driver.estimate_checkpoint_restore(&point, worker).await?;
    assert_eq!(retry.groups, ok.groups);
    assert_eq!(
        sessions.inspect_placement("agent")?.unwrap().placement(),
        moved
    );
    let restored = driver.recover_session(&point, worker).await?.placement();
    assert_ne!(moved.instance(), restored.instance());
    assert_eq!(driver.session_token_count(restored).await?, one.len());
    let registered = driver
        .register_session(sessions, "control".into(), Some(worker), None)
        .await?;
    assert!(registered.evicted.is_none());
    assert_eq!(
        session_turn(driver, sessions, "control", prompt()).await?,
        one
    );
    let expected = session_turn(driver, sessions, "control", prompt()).await?;
    assert_ne!(expected, one);
    assert_eq!(
        session_turn(driver, sessions, "agent", prompt()).await?,
        expected
    );
    assert!(!point.0.owner()?.is_current());
    drop(point);
    for id in ["agent", "control"] {
        driver.close_session(sessions.take_for_close(id)?).await?;
    }
    assert_eq!(sessions.leases().held(), 0);
    Ok(())
}
