//! Fixed-capacity admission across independent workers and client histories.
use super::*;

async fn parked_clients(
    driver: &EngineDriver,
    registry: &SessionRegistry,
) -> anyhow::Result<Vec<(String, SessionRecoveryPoint, Vec<u32>)>> {
    let mut clients = Vec::new();
    for input in 1..=4 {
        let id = format!("client-{input}");
        let registration = driver
            .register_session(registry, id.clone(), Some(WorkerId::PRIMARY), None)
            .await?;
        assert!(registration.evicted.is_none());
        let mut prompt = vec![input];
        prompt.extend(session_turn(driver, registry, &id, prompt.clone()).await?);
        prompt.push(input);
        let point = driver
            .checkpoint_session(registry.clone(), id.clone(), Default::default())
            .await?;
        driver.park_checkpoint(&point).await?;
        clients.push((id, point, prompt));
    }
    Ok(clients)
}

#[tokio::test]
async fn failed_private_restore_returns_its_slot_before_reply() -> anyhow::Result<()> {
    let driver = portable_decoder(1)?;
    let registry = SessionRegistry::new(1);
    let mut clients = parked_clients(&driver, &registry).await?;
    // A cancelled sender must return both credits while the queue is
    // still full. Nothing was transferred to the worker yet.
    let commands = driver.workers.primary_sender()?;
    let all = commands.try_reserve_many(commands.max_capacity()).unwrap();
    tokio::select! {
        biased;
        result = driver.resume_checkpoint(&clients[0].1, WorkerId::PRIMARY) => panic!("sent into a full queue: {result:?}"),
        () = std::future::ready(()) => {}
    }
    assert_eq!(registry.leases().held(), 0);
    assert!(clients[0].1.is_parked()?);
    drop(registry.admit_binding("next".into())?);
    drop(all);

    let (_, mut bad, _) = clients.pop().unwrap();
    assert!(
        driver
            .resume_checkpoint(&bad, WorkerId::new(9))
            .await
            .is_err()
    );
    Arc::get_mut(&mut bad.0)
        .unwrap()
        .transfer
        .truncate_for_test(0)?;
    let failed = driver
        .resume_checkpoint(&bad, WorkerId::PRIMARY)
        .await
        .unwrap_err();
    assert!(
        matches!(failed, SessionMigrationError::Refused(ref e)
        if e.downcast_ref::<crate::session::SessionRegistryError>().is_none()),
        "{failed:#}"
    );
    assert!(bad.is_parked()?);
    assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);
    let (id, point, _) = &clients[0];
    driver.resume_checkpoint(point, WorkerId::PRIMARY).await?;
    driver.close_session(registry.take_for_close(id)?).await?;
    assert_eq!(registry.leases().held(), 0);
    driver.shutdown();
    Ok(())
}

#[tokio::test]
async fn concurrent_resumes_bound_private_work_before_dispatch() -> anyhow::Result<()> {
    let driver = portable_decoder(2)?;
    let registry = SessionRegistry::new(1);
    let clients = parked_clients(&driver, &registry).await?;
    let release = block_worker(&driver).await;
    let mut first = std::pin::pin!(driver.resume_checkpoint(&clients[0].1, WorkerId::PRIMARY));
    tokio::select! {
        biased;
        result = &mut first => panic!("blocked restore finished: {result:?}"),
        () = std::future::ready(()) => {}
    }
    assert!(registry.is_empty());
    for (_, point, _) in &clients[1..] {
        let result = tokio::select! {
            biased;
            result = driver.resume_checkpoint(point, WorkerId::new(1)) => result,
            () = std::future::ready(()) => panic!("excess restore reached the peer queue"),
        };
        assert!(matches!(result, Err(SessionMigrationError::Refused(error))
            if matches!(error.downcast_ref(), Some(crate::session::SessionRegistryError::NoVacancy { bound: 1 }))));
        assert!(point.is_parked()?);
    }
    assert_eq!(registry.leases().held(), 1);
    release.send(()).unwrap();
    first.await?;
    for (index, (id, point, prompt)) in clients.iter().enumerate() {
        if index > 0 {
            driver.resume_checkpoint(point, WorkerId::new(1)).await?;
        }
        assert_eq!(registry.len(), 1);
        assert_eq!(
            session_turn(&driver, &registry, id, prompt.clone())
                .await?
                .len(),
            2
        );
        driver.close_session(registry.take_for_close(id)?).await?;
    }
    assert!(registry.is_empty());
    assert_eq!(registry.leases().held(), 0);
    driver.shutdown();
    Ok(())
}

async fn resume_turn(
    driver: &EngineDriver,
    registry: &SessionRegistry,
    client: &mut (String, SessionRecoveryPoint, Vec<u32>),
    target: WorkerId,
    start: Instant,
) -> anyhow::Result<serde_json::Value> {
    let (id, point, prompt) = client;
    let queue = start.elapsed();
    let placement = driver.resume_checkpoint(point, target).await?.placement();
    let ready = start.elapsed();
    let (tokens, first) = observe_turn(
        driver,
        registry,
        id,
        prompt.clone(),
        GenerationDelivery::Streaming,
    )
    .await?;
    let first = first
        .context("stream completed without a token")?
        .duration_since(start);
    assert_eq!(tokens.len(), 2);
    prompt.extend(tokens);
    assert_eq!(driver.session_token_count(placement).await?, prompt.len());
    prompt.push(prompt[0]);
    *point = driver
        .checkpoint_session(registry.clone(), id.clone(), Default::default())
        .await?;
    driver.park_checkpoint(point).await?;
    Ok(serde_json::json!({
        "id": id, "queue_us": queue.as_micros(), "resume_us": (ready - queue).as_micros(),
        "first_us": first.as_micros(), "idle_bytes": point.retained_bytes()
    }))
}

#[tokio::test]
async fn interleaved_resumes_match_resident_histories() -> anyhow::Result<()> {
    let mut config = nxrt_engine::EngineConfig {
        native_max_sessions: 1,
        native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
        ..Default::default()
    };
    config.limits.host_ram_limit = ResourceLimit::Bytes(64 << 20);
    let driver = decoder_workers_with_config(2, config)?;
    let registry = SessionRegistry::new(2);

    // Ordinary resident execution of each complete conversation is the oracle.
    let mut expected = Vec::new();
    for input in 1..=4 {
        let reg = driver
            .register_session(&registry, "control".into(), Some(WorkerId::PRIMARY), None)
            .await?;
        assert!(reg.evicted.is_none());
        let mut prompt = vec![input];
        for turn in 0..5 {
            let start = Instant::now();
            let (tokens, first) = observe_turn(
                &driver,
                &registry,
                "control",
                prompt.clone(),
                GenerationDelivery::Streaming,
            )
            .await?;
            let first = first.context("resident stream completed without a token")?;
            if turn > 0 {
                eprintln!("RESIDENT {}", first.duration_since(start).as_micros());
            }
            prompt.extend(tokens);
            prompt.push(input);
        }
        expected.push(prompt);
        driver
            .close_session(registry.take_for_close("control")?)
            .await?;
    }

    // Rotate the caller's FIFO order so each conversation visits every
    // position and both workers. No timing thresholds in the correctness gate.
    for parallel in [false, true, true, false] {
        let mut clients = parked_clients(&driver, &registry).await?;
        for round in 0..4 {
            let mut samples = Vec::with_capacity(4);
            let start = Instant::now();
            for pair in clients.chunks_exact_mut(2) {
                let [a, b] = pair else { unreachable!() };
                let left = resume_turn(&driver, &registry, a, WorkerId::PRIMARY, start);
                let right = resume_turn(&driver, &registry, b, WorkerId::new(1), start);
                let (a, b) = if parallel {
                    tokio::try_join!(left, right)?
                } else {
                    (left.await?, right.await?)
                };
                samples.extend([a, b]);
            }
            let elapsed = start.elapsed().as_micros();
            assert!(registry.is_empty());
            assert_eq!(registry.leases().held(), 0);
            assert!(
                driver
                    .worker_statuses()
                    .iter()
                    .all(|w| w.worker.live_sessions == 0)
            );
            eprintln!(
                "BURST {}",
                serde_json::json!({
                    "parallel":parallel, "round":round, "elapsed_us":elapsed, "samples":samples
                })
            );
            clients.rotate_left(1);
        }
        for ((_, point, history), oracle) in clients.iter().zip(&expected) {
            assert!(point.is_parked()?);
            assert_eq!(history, oracle);
        }
    }
    driver.shutdown();
    Ok(())
}
