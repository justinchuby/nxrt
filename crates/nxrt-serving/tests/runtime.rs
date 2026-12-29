//! External consumer contract. No imports of the HTTP adapter or engine internals.
use nxrt_serving::{
    ChatMessage, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest,
    NativeDecodeDevice, Runtime, RuntimeConfig,
};
use std::path::Path;

async fn runtime() -> anyhow::Result<Runtime> {
    build_runtime(EngineConfig::default()).await
}

async fn build_runtime(config: EngineConfig) -> anyhow::Result<Runtime> {
    build_workers(config, 1).await
}

async fn build_workers(config: EngineConfig, workers: usize) -> anyhow::Result<Runtime> {
    Runtime::builder()
        .model(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"))
        .config(RuntimeConfig {
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..config
            },
            max_output_tokens: 16,
            ..Default::default()
        })
        .parallel(workers)
        .max_batch(2)
        .build()
        .await
}

fn request(ids: &[u32]) -> GenerateRequest {
    let mut r = GenerateRequest::new(GeneratePrompt::TokenIds(ids.to_vec()));
    r.options.greedy = true;
    r.options.stop_on_eos = false;
    r.options.max_new_tokens = 4;
    r
}

#[tokio::test]
async fn scoped_serving_runtime_keeps_anonymous_and_trusted_prefixes_apart() -> anyhow::Result<()> {
    let runtime = build_runtime(EngineConfig {
        kv_cache_ram_bytes: Some(1 << 20),
        kv_cache_disk_bytes: Some(0),
        kv_cache_block_tokens: Some(3),
        ..Default::default()
    })
    .await?;
    let a = nxrt_serving::PrefixCacheScope::new([0; 32]);
    let b = nxrt_serving::PrefixCacheScope::new([1; 32]);
    let prompt = request(&[1, 2, 3, 4, 5, 6, 7]);
    let expected = runtime.generate(prompt.clone()).await?.result;
    for (scope, cold, hit) in [
        (a, false, 0),
        (a, false, 6),
        (b, false, 0),
        (a, true, 0),
        (a, false, 6),
    ] {
        let mut req = prompt.clone();
        req.options.cold_start = cold;
        let actual = runtime.generate_in_scope("", scope, req).await?.result;
        assert_eq!(actual.prefix_cache_hit_len, hit);
        assert_eq!(actual.token_ids, expected.token_ids);
    }
    let mut over = prompt;
    over.options.max_new_tokens = 17;
    assert!(runtime.generate_in_scope("", a, over).await.is_err());
    assert_eq!(
        runtime
            .registry
            .resolve("")?
            .unwrap()
            .active_request_count(),
        0
    );
    runtime.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn scoped_serving_chat_uses_host_scope_for_buffered_and_streamed_turns() -> anyhow::Result<()>
{
    let runtime = build_runtime(EngineConfig {
        kv_cache_ram_bytes: Some(1 << 20),
        kv_cache_disk_bytes: Some(0),
        kv_cache_block_tokens: Some(2),
        ..Default::default()
    })
    .await?;
    let a = nxrt_serving::PrefixCacheScope::new([1; 32]);
    let b = nxrt_serving::PrefixCacheScope::new([2; 32]);
    let chat = || {
        runtime
            .chat(vec![ChatMessage::user("tok1 tok2 tok3 tok4 tok5")])
            .max_tokens(2)
    };
    let first = chat().prefix_scope(a).generate().await?;
    assert_eq!(first.generation.result.prefix_cache_hit_len, 0);
    let mut stream = chat().prefix_scope(a).stream().await?;
    while let Some(delta) = stream.next().await {
        delta?;
    }
    let hit = stream.result().unwrap().prefix_cache_hit_len;
    assert!(hit > 0 && hit < first.prompt_tokens);
    for other in [chat().prefix_scope(b), chat()] {
        assert_eq!(
            other
                .generate()
                .await?
                .generation
                .result
                .prefix_cache_hit_len,
            0
        );
    }
    let session = nxrt_serving::conversation::create_session(&runtime, "", None).await?;
    for bad in [
        chat().session(&session).prefix_scope(a),
        chat().prefix_scope(a).session(&session),
    ] {
        let error = bad
            .generate()
            .await
            .err()
            .expect("scope override must fail");
        assert!(
            error
                .to_string()
                .contains("named session owns its prefix scope"),
            "{error:#}"
        );
    }
    nxrt_serving::conversation::delete_session(&runtime, &session).await?;
    runtime.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn native_public_runtime_backfills_and_shuts_down() -> anyhow::Result<()> {
    let runtime = runtime().await?;
    let health = runtime.health()?;
    assert_eq!(health.state, nxrt_serving::RuntimeHealth::Healthy);
    assert!(health.ready);
    let model = runtime.registry.resolve("")?.unwrap();
    assert_eq!(model.engine.worker_count(), 1);
    assert_eq!(model.engine.batching().effective_max_batch, 2);
    let first = request(&[1]);
    let second = request(&[2]);
    let expected = runtime
        .generate(first.clone())
        .await?
        .result
        .token_ids
        .to_vec();
    let expected2 = runtime
        .generate(second.clone())
        .await?
        .result
        .token_ids
        .to_vec();
    let (a, b, c) = tokio::join!(
        runtime.generate(first.clone()),
        runtime.generate(second),
        runtime.generate(first.clone())
    );
    assert_eq!(a?.result.token_ids.to_vec(), expected);
    assert_eq!(b?.result.token_ids.to_vec(), expected2);
    assert_eq!(c?.result.token_ids.to_vec(), expected);
    assert_eq!(model.active_request_count(), 0);
    assert!(runtime.generate_on("missing", first.clone()).await.is_err());
    let mut over = first.clone();
    over.options.max_new_tokens = 17;
    assert!(runtime.generate(over).await.is_err());
    runtime.shutdown().await?;
    let health = runtime.health()?;
    assert_eq!(health.state, nxrt_serving::RuntimeHealth::Unhealthy);
    assert!(!health.ready);
    assert!(runtime.generate(first).await.is_err());
    Ok(())
}

#[tokio::test]
async fn chat_channels_match_buffered_and_release_dropped_stream() -> anyhow::Result<()> {
    let runtime = runtime().await?;
    let handle = runtime.registry.resolve("")?.unwrap();
    let chat = || {
        runtime
            .chat(vec![ChatMessage::user("tok1 tok2")])
            .max_tokens(4)
    };
    assert!(runtime.chat(Vec::new()).generate().await.is_err());
    let buffered = chat().generate().await?;
    let mut stream = chat().stream().await?;
    assert_eq!(handle.active_request_count(), 1);
    assert_eq!(stream.prompt_tokens, buffered.prompt_tokens);
    let mut content = String::new();
    let mut reasoning = String::new();
    while let Some(delta) = stream.next().await {
        let delta = delta?;
        content.push_str(&delta.content);
        reasoning.push_str(&delta.reasoning);
    }
    assert_eq!(content, buffered.output.content);
    assert_eq!(reasoning, buffered.output.reasoning);
    assert_eq!(
        stream.result().unwrap().token_ids.to_vec(),
        buffered.generation.result.token_ids.to_vec()
    );
    assert_eq!(handle.active_request_count(), 0);
    let abandoned = chat().stream().await?;
    drop(abandoned);
    // Owner cancellation is cooperative. The model remains protected until
    // its worker has released the turn, even after the client lease drops.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while handle.active_request_count() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    let session = nxrt_serving::conversation::create_session(&runtime, "", None).await?;
    chat().session(&session).generate().await?;
    nxrt_serving::conversation::delete_session(&runtime, &session).await?;
    runtime.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn session_admission_scoped_chat_requires_a_live_name_after_eviction() -> anyhow::Result<()> {
    use nxrt_serving::conversation::{ConversationError, create_session, delete_session};
    let runtime = Runtime::builder()
        .model(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"))
        .config(RuntimeConfig {
            max_sessions: 1,
            engine_config: EngineConfig {
                native_device: Some(NativeDecodeDevice::Cpu),
                kv_cache_ram_bytes: Some(1 << 20),
                kv_cache_disk_bytes: Some(0),
                kv_cache_block_tokens: Some(2),
                ..Default::default()
            },
            ..Default::default()
        })
        .parallel(1)
        .build()
        .await?;
    let a = nxrt_serving::PrefixCacheScope::new([1; 32]);
    let b = nxrt_serving::PrefixCacheScope::new([2; 32]);
    let chat = || {
        runtime
            .chat(vec![ChatMessage::user("tok1 tok2 tok3 tok4 tok5")])
            .max_tokens(2)
    };
    let first = create_session(&runtime, "", Some(a)).await?;
    chat().session(&first).generate().await?;
    assert!(
        chat()
            .prefix_scope(a)
            .generate()
            .await?
            .generation
            .result
            .prefix_cache_hit_len
            > 0
    );
    assert_eq!(
        chat()
            .prefix_scope(b)
            .generate()
            .await?
            .generation
            .result
            .prefix_cache_hit_len,
        0
    );
    let second = create_session(&runtime, "", Some(b)).await?;
    let winner = runtime.sessions.inspect_placement(&second)?.unwrap();
    assert!(runtime.sessions.inspect_placement(&first)?.is_none());
    for error in [
        chat().session(&first).generate().await.err().unwrap(),
        chat().session(&first).stream().await.err().unwrap(),
    ] {
        assert!(
            matches!(error.downcast_ref(), Some(ConversationError::NotFound(reason)) if reason.contains(&first) && reason.contains("full history")),
            "{error:#}"
        );
    }
    assert_eq!(runtime.sessions.inspect_placement(&second)?, Some(winner));
    assert!(runtime.sessions.inspect_placement(&first)?.is_none());
    let mut stream = chat().session(&second).stream().await?;
    while let Some(delta) = stream.next().await {
        delta?;
    }
    assert!(stream.result().unwrap().prefix_cache_hit_len > 0);
    delete_session(&runtime, &second).await?;
    assert!(chat().session(&second).generate().await.is_err());
    assert!(runtime.sessions.inspect_placement(&second)?.is_none());
    runtime.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn session_admission_native_chat_reconciles_full_history_after_an_edit() -> anyhow::Result<()>
{
    use nxrt_serving::conversation::{create_session, delete_session};
    let runtime = runtime().await?;
    let session = create_session(&runtime, "", None).await?;
    let messages = |system: &str| {
        vec![
            ChatMessage {
                role: "system".into(),
                ..ChatMessage::user(system)
            },
            ChatMessage::user("tok5"),
        ]
    };
    let mut previous = 0;
    for system in ["tok1", "tok2 tok3"] {
        let reference = runtime
            .chat(messages(system))
            .max_tokens(2)
            .generate()
            .await?;
        let named = runtime
            .chat(messages(system))
            .session(&session)
            .max_tokens(2)
            .generate()
            .await?;
        assert!(reference.prompt_tokens > previous);
        assert_eq!(named.prompt_tokens, reference.prompt_tokens);
        assert_eq!(
            named.generation.result.token_ids,
            reference.generation.result.token_ids
        );
        previous = reference.prompt_tokens;
    }
    delete_session(&runtime, &session).await?;
    runtime.shutdown().await
}

fn assert_stale_turn(error: anyhow::Error) {
    use nxrt_serving::driver::{DriverFailure, DriverFailureKind};
    assert!(
        matches!(error.downcast_ref::<DriverFailure>(), Some(failure) if failure.kind == DriverFailureKind::SessionConflict),
        "{error:#}"
    );
}

#[tokio::test]
async fn chat_revision_fences_edits_streams_and_forks() -> anyhow::Result<()> {
    use nxrt_serving::conversation::{
        ConversationError, create_session, delete_session, fork_session, session_version,
    };
    let runtime = runtime().await?;
    let id = create_session(&runtime, "", None).await?;
    let chat = |text: &str| runtime.chat(vec![ChatMessage::user(text)]).max_tokens(2);
    let empty = session_version(&runtime, &id).await?;
    let first = chat("tok1")
        .session(&id)
        .if_version(&empty)
        .generate()
        .await?;
    let receipt = first.receipt.unwrap();
    let base = receipt.committed_version().unwrap();
    let count = first.prompt_tokens + first.generation.result.token_ids.len();
    assert_eq!(receipt.committed_token_count()?, count);
    assert_eq!(session_version(&runtime, &id).await?, base);
    assert_ne!(base, empty);
    let (child, start) = fork_session(&runtime, &id, base.clone()).await?;
    assert_eq!(start, session_version(&runtime, &child).await?);
    assert_stale_turn(
        chat("tok2")
            .session(&child)
            .if_version(&base)
            .generate()
            .await
            .err()
            .unwrap(),
    );
    delete_session(&runtime, &child).await?;

    let mut next = chat("tok1 tok2 tok3 tok4")
        .if_version(&base)
        .session(&id)
        .stream()
        .await?;
    let after = next.receipt().unwrap().clone();
    assert!(next.result().is_none());
    while let Some(delta) = next.next().await {
        delta?;
    }
    let current = after.committed_version().unwrap();
    assert_ne!(current, base);
    assert_eq!(
        after.committed_token_count()?,
        next.prompt_tokens + next.result().unwrap().token_ids.len()
    );
    assert!(after.committed_token_count()? > count);
    // This receipt belongs to its original output even after later publication.
    assert_eq!(receipt.committed_token_count()?, count);
    assert_eq!(receipt.committed_version().unwrap(), base);
    assert_stale_turn(
        chat("tok5")
            .session(&id)
            .if_version(&base)
            .stream()
            .await
            .err()
            .unwrap(),
    );
    assert_stale_turn(
        chat("tok5")
            .session(&id)
            .if_version(&base)
            .generate()
            .await
            .err()
            .unwrap(),
    );
    assert!(matches!(
        fork_session(&runtime, &id, base.clone()).await,
        Err(ConversationError::Conflict(_))
    ));
    assert_eq!(session_version(&runtime, &id).await?, current);
    assert!(chat("tok5").if_version(&base).generate().await.is_err());
    let fresh = chat("tok5").generate().await?;
    assert!(fresh.receipt.is_none());
    let retry = chat("tok5")
        .session(&id)
        .if_version(&current)
        .generate()
        .await?;
    assert_eq!(
        retry.generation.result.token_ids,
        fresh.generation.result.token_ids
    );
    delete_session(&runtime, &id).await?;
    assert_eq!(after.committed_version().unwrap(), current);
    runtime.shutdown().await
}

#[tokio::test]
async fn chat_revision_rejects_reused_name_on_reloaded_owner() -> anyhow::Result<()> {
    use nxrt_serving::conversation::{
        NamedVersion, create_session, delete_session, session_version,
    };
    let original = runtime().await?;
    let id = create_session(&original, "", None).await?;
    let stamp = session_version(&original, &id).await?;
    delete_session(&original, &id).await?;
    original.shutdown().await?;
    let replacement = runtime().await?;
    let handle = replacement.registry.resolve("")?.unwrap();
    let registration = handle
        .engine
        .register_session(&replacement.sessions, id.clone(), None, None)
        .await?;
    assert!(registration.evicted.is_none());
    let now = session_version(&replacement, &id).await?;
    assert_eq!(stamp.session_id(), now.session_id());
    assert_ne!(stamp, now);
    let err = replacement
        .chat(vec![ChatMessage::user("tok1")])
        .session(&id)
        .if_version(&stamp)
        .max_tokens(2)
        .stream()
        .await
        .err()
        .unwrap();
    assert_stale_turn(err);
    assert!(
        NamedVersion::new(&id, &stamp)
            .close(&replacement)
            .await
            .unwrap_err()
            .is::<nxrt_serving::SessionVersionConflict>()
    );
    assert_eq!(session_version(&replacement, &id).await?, now);
    NamedVersion::new(&id, &now).close(&replacement).await?;
    replacement.shutdown().await
}

#[tokio::test]
async fn transfer_receipt_guards_the_first_append_on_a_peer() -> anyhow::Result<()> {
    use nxrt_serving::{
        NativeStateFilePolicy,
        conversation::{NamedVersion, create_session, delete_session, session_version},
        worker::WorkerId,
    };
    let runtime = build_workers(
        EngineConfig {
            native_state_files: NativeStateFilePolicy::Required,
            ..Default::default()
        },
        2,
    )
    .await?;
    let id = create_session(&runtime, "", None).await?;
    let start = session_version(&runtime, &id).await?;
    let (first, receipt) = runtime
        .generate_at_version(NamedVersion::new(&id, &start), request(&[1, 2, 3]))
        .await?;
    let base = receipt.committed_version().unwrap();
    let model = runtime.registry.resolve("")?.unwrap();
    let owner = runtime
        .sessions
        .inspect_placement(&id)?
        .unwrap()
        .placement()
        .worker;
    let peer = if owner == WorkerId::PRIMARY {
        WorkerId::new(1)
    } else {
        WorkerId::PRIMARY
    };
    let point = model
        .engine
        .checkpoint_session_at_version(
            runtime.sessions.clone(),
            id.clone(),
            base.clone(),
            Default::default(),
        )
        .await?;
    let published = model.engine.migrate_checkpoint(&point, peer).await?;
    assert_eq!(published.placement().worker, peer);
    let append = |target| runtime.generate_at_version(target, request(&[4]));
    assert_stale_turn(append(NamedVersion::new(&id, &base)).await.err().unwrap());
    let target = NamedVersion::new(&id, published.version());
    let (second, receipt) = append(target).await?;
    assert_stale_turn(append(target).await.err().unwrap());
    assert_eq!(
        session_version(&runtime, &id).await?,
        receipt.committed_version().unwrap()
    );
    let mut full = vec![1, 2, 3];
    full.extend(first.result.token_ids);
    full.push(4);
    let reference = runtime.generate(request(&full)).await?;
    assert_eq!(second.result.token_ids, reference.result.token_ids);
    delete_session(&runtime, &id).await?;
    runtime.shutdown().await
}

#[tokio::test]
async fn named_version_selects_closed_leaf_and_restores_without_replaying_the_branch()
-> anyhow::Result<()> {
    use nxrt_serving::conversation::{
        Branch, NamedVersion, create_session, delete_session, fork_session, session_version,
    };
    let runtime = runtime().await?;
    let root = create_session(&runtime, "", None).await?;
    let empty = session_version(&runtime, &root).await?;
    let mut ids = vec![1, 2, 3];
    let (initial, receipt) = runtime
        .generate_at_version(NamedVersion::new(&root, &empty), request(&ids))
        .await?;
    ids.extend(initial.result.token_ids);
    let base = receipt.committed_version().unwrap();
    let parent = NamedVersion::new(&root, &base);
    let undo = parent.pin(&runtime).await?;

    let (mid, fork) = fork_session(&runtime, &root, base.clone()).await?;
    let old = NamedVersion::new(&mid, &fork);
    let (second, next) = runtime.generate_at_version(old, request(&[4])).await?;
    ids.push(4);
    ids.extend(&second.result.token_ids);
    assert_eq!(next.committed_token_count()?, ids.len());
    let step = next.committed_version().unwrap();
    let intermediate = NamedVersion::new(&mid, &step);
    let (leaf, origin) = fork_session(&runtime, &mid, step.clone()).await?;
    let start = NamedVersion::new(&leaf, &origin);
    let (third, tip) = runtime.generate_at_version(start, request(&[5])).await?;
    ids.push(5);
    ids.extend(third.result.token_ids);
    let accepted = tip.committed_version().unwrap();
    let live = NamedVersion::new(&leaf, &accepted);
    let saved = live.pin(&runtime).await?;

    // Missing or stale edges must leave every participant available.
    assert!(
        parent
            .promote(&runtime, &[], Branch::Live(live))
            .await
            .is_err()
    );
    assert!(
        parent
            .promote(&runtime, &[old], Branch::Live(live))
            .await
            .unwrap_err()
            .is::<nxrt_serving::SessionVersionConflict>()
    );
    assert!(
        parent
            .promote(&runtime, &[intermediate], Branch::Live(start))
            .await
            .unwrap_err()
            .is::<nxrt_serving::SessionVersionConflict>()
    );
    assert_eq!(session_version(&runtime, &root).await?, base);
    assert_eq!(session_version(&runtime, &leaf).await?, accepted);
    let (_, advance) = runtime.generate_at_version(live, request(&[7])).await?;
    assert!(
        live.close(&runtime)
            .await
            .unwrap_err()
            .is::<nxrt_serving::SessionVersionConflict>()
    );
    let latest = advance.committed_version().unwrap();
    assert_eq!(session_version(&runtime, &leaf).await?, latest);
    NamedVersion::new(&leaf, &latest).close(&runtime).await?;
    assert!(runtime.sessions.inspect_placement(&leaf)?.is_none());
    let chosen = parent
        .promote(&runtime, &[intermediate], Branch::Pinned(&saved))
        .await?;
    assert_eq!(session_version(&runtime, &mid).await?, step);
    assert_eq!(session_version(&runtime, &root).await?, chosen);
    assert!(
        parent
            .restore(&runtime, &undo)
            .await
            .unwrap_err()
            .is::<nxrt_serving::SessionVersionConflict>()
    );
    let winner = NamedVersion::new(&root, &chosen);
    let (continued, after) = runtime.generate_at_version(winner, request(&[6])).await?;
    ids.push(6);
    let fresh = runtime.generate(request(&ids)).await?;
    assert_eq!(continued.result.token_ids, fresh.result.token_ids);
    assert_eq!(
        after.committed_token_count()?,
        ids.len() + fresh.result.token_ids.len()
    );
    let current = after.committed_version().unwrap();
    let restored = NamedVersion::new(&root, &current)
        .restore(&runtime, &undo)
        .await?;
    assert_ne!(restored, base);
    let retry = NamedVersion::new(&root, &restored);
    let (replayed, retried) = runtime.generate_at_version(retry, request(&[4])).await?;
    assert_eq!(replayed.result.token_ids, second.result.token_ids);
    assert_eq!(
        retried.committed_token_count()?,
        next.committed_token_count()?
    );
    delete_session(&runtime, &mid).await?;
    delete_session(&runtime, &root).await?;
    runtime.shutdown().await
}

#[tokio::test]
async fn named_version_releases_partial_paths_and_rejects_ambiguous_deltas() -> anyhow::Result<()> {
    use nxrt_serving::conversation::{
        Branch, NamedVersion, create_session, delete_session, fork_session, session_version,
    };
    let runtime = runtime().await?;
    let id = create_session(&runtime, "", None).await?;
    let empty = session_version(&runtime, &id).await?;
    let start = NamedVersion::new(&id, &empty);
    let mut text = request(&[1]);
    text.prompt = GeneratePrompt::Text("tok1 tok2".into());
    let refusal = runtime
        .generate_at_version(start, text.clone())
        .await
        .err()
        .unwrap();
    assert!(refusal.to_string().contains("SessionPromptMode::Full"));
    text.options.session_prompt_mode = nxrt_serving::SessionPromptMode::Full;
    text.options.max_new_tokens = 17;
    assert!(
        runtime
            .generate_at_version(start, text.clone())
            .await
            .err()
            .unwrap()
            .to_string()
            .contains("16")
    );
    text.options.max_new_tokens = 2;
    let (_, first) = runtime.generate_at_version(start, text).await?;
    let base = first.committed_version().unwrap();
    let parent = NamedVersion::new(&id, &base);
    assert_stale_turn(
        runtime
            .generate_at_version(start, request(&[3]))
            .await
            .err()
            .unwrap(),
    );
    assert!(
        start
            .pin(&runtime)
            .await
            .unwrap_err()
            .is::<nxrt_serving::SessionVersionConflict>()
    );
    let (child, fork) = fork_session(&runtime, &id, base.clone()).await?;
    let (_, next) = runtime
        .generate_at_version(NamedVersion::new(&child, &fork), request(&[3]))
        .await?;
    let selected = next.committed_version().unwrap();
    let candidate = NamedVersion::new(&child, &selected);
    let busy = runtime
        .sessions
        .acquire(runtime.sessions.get(&child)?.unwrap(), &child)?;
    assert!(
        parent
            .promote(&runtime, &[], Branch::Live(candidate))
            .await
            .is_err()
    );
    assert_eq!(session_version(&runtime, &id).await?, base);
    drop(busy);
    let promoted = parent
        .promote(&runtime, &[], Branch::Live(candidate))
        .await?;
    assert_eq!(session_version(&runtime, &id).await?, promoted);
    assert_eq!(session_version(&runtime, &child).await?, selected);
    assert!(
        parent
            .promote(&runtime, &[], Branch::Live(candidate))
            .await
            .unwrap_err()
            .is::<nxrt_serving::SessionVersionConflict>()
    );
    delete_session(&runtime, &id).await?;
    delete_session(&runtime, &child).await?;
    runtime.shutdown().await
}
