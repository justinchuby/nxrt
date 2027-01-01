use super::*;

#[tokio::test]
async fn model_lru_protects_pending_and_idle_sessions_until_parked() -> anyhow::Result<()> {
    let path =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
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
async fn parked_decoder_reloads_only_under_matching_authority_and_content() -> anyhow::Result<()> {
    use crate::state::{Runtime, RuntimeConfig};
    let original =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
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
    let register =
        |id: &str, worker| driver.register_session(&registry, id.to_owned(), Some(worker), None);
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

#[tokio::test]
async fn portable_park_releases_the_only_slot_for_peer_work_and_retries() -> anyhow::Result<()> {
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
        let register =
            |name: &str| driver.register_session(&registry, name.to_owned(), Some(target), None);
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
