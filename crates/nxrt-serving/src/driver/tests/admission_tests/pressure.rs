use super::*;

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
async fn portable_decoder_live_checkpoint_survives_disconnect_and_failover() -> anyhow::Result<()> {
    verify_live_checkpoint(portable_decoder(2)?).await
}

#[tokio::test]
async fn portable_workflow_live_checkpoint_survives_disconnect_and_failover() -> anyhow::Result<()>
{
    verify_live_checkpoint(portable_driver(2)?).await
}

#[tokio::test]
async fn portable_decoder_pressure_keeps_leased_owner_and_retries_recovery() -> anyhow::Result<()> {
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
async fn portable_decoder_move_rekeys_deltas_and_preserves_prefix_scope() -> anyhow::Result<()> {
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

#[tokio::test]
async fn portable_decoder_moves_between_live_workers() -> anyhow::Result<()> {
    verify_portable_migration(portable_decoder(2)?, false).await
}
