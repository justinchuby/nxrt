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
async fn workflow_handoff_rekeys_the_same_local_id_before_accepting_more_input()
-> anyhow::Result<()> {
    let driver = portable_driver(2)?;
    let registry = SessionRegistry::new(1);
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
    let moved = driver.migrate_checkpoint(&point, WorkerId::new(1)).await?;
    assert_eq!(
        moved.engine_session_id,
        before.placement().engine_session_id
    );
    let acquire = || registry.acquire(driver.binding(moved), "moving").unwrap();
    let current = driver.session_version(&acquire()).await?;
    assert_ne!(old, current);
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
    reject(driver, lease(), start).await?;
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
    assert_eq!(finish(second).await?.token_ids.as_slice(), [0, 0]);
    assert_eq!(receipt.committed_version(), Some(next.clone()));
    assert_ne!(second_receipt.committed_version(), Some(next));
    assert_eq!(
        second_receipt.committed_version(),
        Some(driver.session_version(&lease()).await?)
    );
    driver
        .close_session(sessions.take_for_close("package")?)
        .await?;
    Ok(())
}
