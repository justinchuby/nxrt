//! The real HTTP routes and normal owner worker consume the same closed
//! package as a local Engine. No test-only transport or package adapter.
use super::*;
use nxrt_engine::{
    GenerateOptions, GeneratePrompt, GenerateRequest,
    test_support::workflow_package::{fixture, pack, save},
};
use std::{fs, path::Path};

fn local(root: &Path) -> anyhow::Result<String> {
    let config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        ..Default::default()
    };
    let mut engine = Engine::from_workflow_package(root, None, &config, 32.try_into()?, None)?;
    let result = engine.generate(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![1, 2, 3]),
        options: GenerateOptions {
            temperature: 0.,
            max_new_tokens: 3,
            ..Default::default()
        },
    })?;
    assert_eq!(result.token_ids.as_slice(), [4, 5]);
    Ok(result.text.as_str().to_owned())
}

async fn post(url: &str, body: Value) -> anyhow::Result<String> {
    post_turn(url, body, None).await
}

async fn post_turn(url: &str, body: Value, session: Option<&str>) -> anyhow::Result<String> {
    let mut request = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(30))
        .build()?
        .post(url)
        .header("Content-Type", "application/json")
        .body(body.to_string());
    if let Some(id) = session {
        request = request.header("X-Session-Id", id);
    }
    let response = request.send().await?;
    let status = response.status();
    let text = response.text().await?;
    anyhow::ensure!(status.is_success(), "{url} returned {status}: {text}");
    Ok(text)
}

async fn exercise(
    root: &Path,
    expected: &str,
    args: &[&str],
    parallel: ParallelWorkerCount,
) -> anyhow::Result<()> {
    use clap::Parser;
    #[derive(Parser)]
    struct Runtime {
        #[command(flatten)]
        engine: crate::runtime_args::EngineArgs,
    }
    let engine =
        Runtime::try_parse_from(std::iter::once("test").chain(args.iter().copied()))?.engine;
    let mut engine_config = engine.to_config()?;
    if parallel == ParallelWorkerCount::new(2).unwrap() {
        engine_config.native_state_files = nxrt_engine::NativeStateFilePolicy::Required;
    }
    let state = AppState::load_with_config(
        root,
        Some("served".into()),
        ServerConfig {
            engine_config,
            parallel,
            ..Default::default()
        },
    )?;
    let handle = state.registry.lookup_loaded("served")?.unwrap();
    let expected_owners = match parallel {
        ParallelWorkerCount::Auto => 1,
        ParallelWorkerCount::Fixed(n) => n.get(),
    };
    assert_eq!(handle.engine.worker_count(), expected_owners);
    assert_eq!(handle.engine.parallel_policy.requested, parallel);
    assert_eq!(
        handle.generation_defaults().and_then(|d| d.do_sample),
        Some(false)
    );
    assert_eq!(
        handle.tool_protocol.as_ref().unwrap().parsed(),
        nxrt_metadata::ToolProtocol::TaggedJsonV1
    );
    let sessions = state.sessions.clone();
    let router = app(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let chat = format!("http://{address}/v1/chat/completions");
    let completion = format!("http://{address}/v1/completions");
    let request =
        json!({"model":"served","messages":[{"role":"user","content":"hello"}],"max_tokens":3});
    // The session route appends the message content directly. Bind three
    // tokens, matching the fixed prefill width of the test graph.
    let mut turn = request.clone();
    turn["messages"][0]["content"] = json!("user user assistant");
    let first: Value = serde_json::from_str(&post_turn(&chat, turn.clone(), Some("a")).await?)?;
    assert_eq!(session_tokens(&first), 1);
    let fork = format!("http://{address}/v1/sessions/a/fork");
    let child: Value =
        serde_json::from_str(&post(&fork, json!({"position":session_tokens(&first)})).await?)?;
    let id = child["id"]
        .as_str()
        .expect("fork returns the new session ID");
    assert_ne!(id, "a");
    if expected_owners == 2 {
        // Move only the parent. The child stays on the original worker.
        let from = sessions.inspect_placement("a")?.unwrap().placement();
        let target = crate::worker::WorkerId::new(1 - from.worker.index());
        let moved = handle
            .engine
            .migrate_session(sessions.clone(), "a".into(), target, Default::default())
            .await?
            .placement();
        assert_eq!(moved.worker, target);
        assert_eq!(sessions.inspect_placement("a")?.unwrap().placement(), moved);
        assert_eq!(
            sessions.inspect_placement(id)?.unwrap().placement().worker,
            from.worker
        );
        assert_eq!(handle.engine.session_token_count(moved).await?, 1);
        assert!(handle.engine.session_token_count(from).await.is_err());
    }
    // Preserve a third copy of the same prefix. After serving the live
    // branches, lose this owner and resume the fork on its surviving peer.
    let backup = if expected_owners == 2 {
        let child: Value = serde_json::from_str(&post(&fork, json!({"position":1})).await?)?;
        let name = child["id"].as_str().unwrap().to_owned();
        let point = handle
            .engine
            .checkpoint_session(sessions.clone(), name.clone(), Default::default())
            .await?;
        // A checkpoint can seed an independent branch without moving
        // the owner whose recovery is exercised below.
        let owner = sessions.inspect_placement(&name)?.unwrap();
        let target = crate::worker::WorkerId::new(1 - owner.placement().worker.index());
        let remote = handle
            .engine
            .fork_checkpoint(&point, target, "peer".into())
            .await?
            .placement();
        assert_eq!(remote.worker, target);
        assert_eq!(sessions.inspect_placement(&name)?, Some(owner));
        assert_eq!(
            sessions.inspect_placement("peer")?.unwrap().placement(),
            remote
        );
        handle.engine.park_checkpoint(&point).await?;
        assert!(point.is_parked()?);
        assert!(sessions.inspect_placement(&name)?.is_none());
        Some((name, point))
    } else {
        None
    };

    // The negative sum stored in KV keeps this prompt negative (EOS).
    // The same prompt in an independent session selects "reply".
    turn["messages"][0]["content"] = json!("user hello assistant");
    for session in [id, "a"].into_iter().chain(backup.as_ref().map(|_| "peer")) {
        let next: Value =
            serde_json::from_str(&post_turn(&chat, turn.clone(), Some(session)).await?)?;
        assert_eq!(session_tokens(&next), 2);
        assert_eq!(next["usage"]["completion_tokens"], 1, "{next}");
        assert_ne!(next["choices"][0]["message"]["content"], expected, "{next}");
    }
    let fresh: Value = serde_json::from_str(&post_turn(&chat, turn.clone(), Some("b")).await?)?;
    assert_eq!(session_tokens(&fresh), 2);
    assert_eq!(
        fresh["choices"][0]["message"]["content"], expected,
        "{fresh}"
    );

    let mut streaming = request.clone();
    streaming["stream"] = json!(true);
    let mut invalid = request.clone();
    invalid["temperature"] = json!(0.0);
    let denied = post(&chat, invalid).await.unwrap_err();
    assert!(
        denied.to_string().contains("400") && denied.to_string().contains("temperature"),
        "{denied:#}"
    );
    let (first, second, third) = tokio::join!(
        post(&chat, request),
        post(&chat, streaming),
        post(
            &completion,
            json!({"model":"served","prompt":[1,2,3],"max_tokens":3})
        ),
    );
    if let Some((name, point)) = backup {
        // Resume after the intervening HTTP work, then exercise failover
        // through the same point without capturing the state again.
        let resumed = handle
            .engine
            .resume_checkpoint(&point, crate::worker::WorkerId::PRIMARY)
            .await?
            .placement();
        assert_eq!(
            sessions.inspect_placement(&name)?.unwrap().placement(),
            resumed
        );
        let from = resumed.worker;
        let peer = crate::worker::WorkerId::new(1 - from.index());
        let pool = handle.engine.test_workers();
        let exits = pool.exit_witnesses();
        pool.sender_for(from)?
            .send(nxrt_serving::driver::DriverCommand::Panic)
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while !exits[from.index()].is_complete() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await?;
        let resumed = handle
            .engine
            .recover_session(&point, peer)
            .await?
            .placement();
        assert_eq!(resumed.worker, peer);
        let next: Value = serde_json::from_str(&post_turn(&chat, turn, Some(&name)).await?)?;
        assert_eq!(session_tokens(&next), 2);
        assert_eq!(next["usage"]["completion_tokens"], 1, "{next}");
        assert_ne!(next["choices"][0]["message"]["content"], expected, "{next}");
    }
    server.abort();
    let _ = server.await;
    let buffered: Value = serde_json::from_str(&first?)?;
    assert_eq!(
        buffered["choices"][0]["message"]["content"], expected,
        "{buffered}"
    );
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    let text: Value = serde_json::from_str(&third?)?;
    assert_eq!(text["choices"][0]["text"], expected, "{text}");
    let stream = second?;
    let mut fragments = String::new();
    let mut finish = false;
    let mut done = false;
    for data in stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        assert!(!done);
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let chunk: Value = serde_json::from_str(data)?;
        assert!(chunk.get("error").is_none(), "{chunk}");
        let choice = &chunk["choices"][0];
        if let Some(delta) = choice["delta"]["content"].as_str() {
            fragments.push_str(delta);
        }
        finish |= choice["finish_reason"] == "stop";
    }
    assert!(finish && done, "{stream}");
    assert_eq!(fragments, expected);
    Ok(())
}

#[tokio::test]
async fn loopback_uses_the_same_generation_after_relocation_and_restart() -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let clean = tempfile::tempdir()?;
    let original = source.path().join("program");
    let mut metadata = fixture(&original)?;
    metadata["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    metadata["generation"] = json!({"defaults":{"do_sample":false}});
    metadata["package"]["tool_protocol"] = json!({"identity":"tagged-json","version":"v1"});
    save(&original, &metadata)?;
    let expected = local(&original)?;
    assert!(!expected.is_empty());
    let archive = clean.path().join("only.nxrtpackage");
    pack(&original, &archive)?;
    source.close()?;
    exercise(&archive, &expected, &[], ParallelWorkerCount::Auto).await?;
    exercise(
        &archive,
        &expected,
        &["--managed-kv", "paged"],
        ParallelWorkerCount::new(2).unwrap(),
    )
    .await?;
    let dir = clean.path().join("expanded");
    fixture(&dir)?;
    save(&dir, &metadata)?;
    fs::write(dir.join("chat_template.jinja"), "{% invalid %}")?;
    exercise(
        &dir,
        &expected,
        &["--managed-kv", "contiguous"],
        ParallelWorkerCount::ONE,
    )
    .await?;
    Ok(())
}

#[tokio::test]
async fn parked_package_rejects_replacement_then_resumes_after_reload() -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let mut metadata = fixture(source.path())?;
    metadata["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    metadata["generation"] = json!({"defaults":{"do_sample":false}});
    save(source.path(), &metadata)?;
    let expected = local(source.path())?;
    let files = tempfile::tempdir()?;
    let archive = files.path().join("model.nxrtpackage");
    let backup = files.path().join("original.nxrtpackage");
    let different = files.path().join("different.nxrtpackage");
    pack(source.path(), &archive)?;
    // Leave all tensor shapes and routes intact, change a workflow literal.
    metadata["pipeline"]["workflow"]["inputs"]["query"]["default"] = json!([1.0, 0.0]);
    save(source.path(), &metadata)?;
    pack(source.path(), &different)?;
    source.close()?;

    let mut config = ServerConfig::default();
    config.engine_config.native_state_files = nxrt_engine::NativeStateFilePolicy::Required;
    let state = AppState::load_with_config(&archive, Some("served".into()), config)?;
    let registry = state.registry.clone();
    let sessions = state.sessions.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let chat = format!("http://{}/v1/chat/completions", listener.local_addr()?);
    let server = tokio::spawn(async move { axum::serve(listener, app(state)).await });
    let mut turn = json!({"model":"served","messages":[{"role":"user","content":"user user assistant"}],"max_tokens":3});
    let first: Value = serde_json::from_str(&post_turn(&chat, turn.clone(), Some("idle")).await?)?;
    assert_eq!(session_tokens(&first), 1);
    let old = sessions.inspect_placement("idle")?.unwrap();
    let handle = registry.lookup_loaded("served")?.unwrap();
    let exits = handle.engine.test_workers().exit_witnesses();
    let point = handle
        .engine
        .checkpoint_session(sessions.clone(), "idle".into(), Default::default())
        .await?;
    handle.engine.park_checkpoint(&point).await?;
    drop(handle);
    registry.unload("served")?;
    assert!(exits.iter().all(|exit| exit.is_complete()));

    fs::rename(&archive, &backup)?;
    fs::rename(&different, &archive)?;
    let worker = crate::worker::WorkerId::PRIMARY;
    let changed = registry.load("served").await?;
    let refusal = changed
        .engine
        .resume_checkpoint(&point, worker)
        .await
        .unwrap_err();
    assert!(refusal.to_string().contains("identity"), "{refusal:#}");
    assert!(point.is_parked()?);
    assert!(sessions.inspect_placement("idle")?.is_none());
    assert_eq!(changed.engine.worker_statuses()[0].worker.live_sessions, 0);
    drop(changed);
    registry.unload("served")?;

    fs::rename(&archive, &different)?;
    fs::rename(&backup, &archive)?;
    let reloaded = registry.load("served").await?;
    let publication = reloaded.engine.resume_checkpoint(&point, worker).await?;
    let restored = publication.placement();
    let current = || sessions.acquire(reloaded.engine.binding(restored), "idle");
    assert_eq!(
        reloaded.engine.session_version(&current()?).await?,
        *publication.version()
    );
    assert_eq!(restored.instance(), reloaded.engine.model_instance());
    assert_ne!(restored.instance(), old.placement().instance());
    assert_eq!(
        sessions.inspect_placement("idle")?.unwrap().placement(),
        restored
    );
    turn["messages"][0]["content"] = json!("user hello assistant");
    let next: Value = serde_json::from_str(&post_turn(&chat, turn.clone(), Some("idle")).await?)?;
    assert_ne!(
        reloaded.engine.session_version(&current()?).await?,
        *publication.version()
    );
    let fresh: Value = serde_json::from_str(&post_turn(&chat, turn, Some("fresh")).await?)?;
    server.abort();
    let _ = server.await;
    assert_eq!(session_tokens(&next), 2);
    assert_eq!(next["usage"]["completion_tokens"], 1, "{next}");
    assert_ne!(next["choices"][0]["message"]["content"], expected);
    assert_eq!(fresh["choices"][0]["message"]["content"], expected);
    Ok(())
}

#[test]
fn malformed_packages_fail_before_publication() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let original = fixture(dir.path())?;
    let reject = |path: &Path, what: &str| -> anyhow::Result<()> {
        let err = AppState::load(path, Some("invalid".into()))
            .err()
            .expect("package unexpectedly admitted");
        assert!(format!("{err:#}").contains(what), "{err:#}");
        Ok(())
    };
    let mut bad = original.clone();
    bad["pipeline"]["workflow"]["slot_groups"]["history"]["binding"]["slots"]["left"]["bindings"]
        ["decode"]["input"] = json!("no_such_port");
    save(dir.path(), &bad)?;
    reject(dir.path(), "no_such_port")?;
    bad = original.clone();
    bad["profiles"] = json!({"bad":{"kind":"unknown-service","requirement":"required","version":"1","outputs":{"tokens":"tokens"}}});
    save(dir.path(), &bad)?;
    reject(dir.path(), "unknown-service")?;
    bad = original.clone();
    bad["package"]["tool_protocol"] = json!({"identity":"tagged-json","version":"not-supported"});
    save(dir.path(), &bad)?;
    reject(dir.path(), "not-supported")?;
    save(dir.path(), &original)?;
    let outside = tempfile::tempdir()?;
    fs::rename(
        dir.path().join("chat.jinja"),
        outside.path().join("chat.jinja"),
    )?;
    let archive = outside.path().join("model.nxrtpackage");
    pack(dir.path(), &archive)?;
    reject(&archive, "chat.jinja")?;
    reject(dir.path(), "chat.jinja")?;
    Ok(())
}

#[tokio::test]
async fn disconnect_cancels_real_selection_and_the_owner_can_retry() -> anyhow::Result<()> {
    for owners in [1, 2] {
        disconnect_with_owners(owners).await?;
    }
    Ok(())
}

async fn disconnect_with_owners(owners: usize) -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    fixture(directory.path())?;
    let expected = local(directory.path())?;
    // Hold the first real selection, after prefill has already built private
    // history. Only the TCP disconnect can cancel this turn.
    let (send, recv) = tokio::sync::oneshot::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let first = std::sync::Mutex::new(Some((send, wait)));
    let gate = nxrt_engine::test_support::WorkflowSelectionTestGate::new(move |_, control| {
        let blocked = first.lock().unwrap().take();
        if let Some((send, wait)) = blocked {
            let _ = send.send(control);
            let _ = wait.recv_timeout(Duration::from_secs(15));
        }
    });
    let state = AppState::load_with_config(
        directory.path(),
        Some("served".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(owners).unwrap(),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                ..Default::default()
            }
            .with_workflow_selection_test_gate(Some(gate)),
            ..Default::default()
        },
    )?;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/v1/chat/completions", listener.local_addr()?);
    let server = tokio::spawn(async move { axum::serve(listener, app(state)).await });
    let request = json!({"model":"served","messages":[{"role":"user","content":"hello"}],"temperature":0,"max_tokens":3});
    let client = tokio::spawn({
        let mut streaming = request.clone();
        streaming["stream"] = json!(true);
        let url = url.clone();
        async move { post(&url, streaming).await }
    });
    let probe = timeout(Duration::from_secs(8), recv)
        .await??
        .expect("HTTP request must carry cancellation");
    if owners > 1 {
        // A second owner must finish before we release the blocked one.
        let peer: Value = serde_json::from_str(
            &timeout(Duration::from_secs(8), post(&url, request.clone())).await??,
        )?;
        assert_eq!(peer["choices"][0]["message"]["content"], expected);
        assert!(!probe.observe()?);
    }
    client.abort();
    assert!(client.await.unwrap_err().is_cancelled());
    timeout(Duration::from_secs(5), async {
        while !probe.observe()? {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    release.send(())?;
    let retry: Value = serde_json::from_str(&post(&url, request).await?)?;
    server.abort();
    let _ = server.await;
    assert_eq!(retry["choices"][0]["message"]["content"], expected);
    Ok(())
}

#[tokio::test]
async fn declared_protocol_delivers_the_selected_tool_over_http() -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let clean = tempfile::tempdir()?;
    let mut metadata = fixture(source.path())?;
    metadata["package"]["tool_protocol"] = json!({"identity":"tagged-json","version":"v1"});
    save(source.path(), &metadata)?;
    let path = source.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let reply = vocab.remove("reply").unwrap();
    vocab.insert(
        r#"<tool_call>{"name":"ping","arguments":{}}</tool_call>"#.into(),
        reply,
    );
    fs::write(path, serde_json::to_vec(&tokenizer)?)?;
    let archive = clean.path().join("tool.nxrtpackage");
    pack(source.path(), &archive)?;
    source.close()?;
    let router = app(AppState::load(&archive, Some("served".into()))?);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/v1/chat/completions", listener.local_addr()?);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let body = json!({
        "model":"served","messages":[{"role":"user","content":"hello"}],
        "temperature":0,"max_tokens":3,"tools":[{"type":"function","function":{
            "name":"ping","parameters":{"type":"object","properties":{},"additionalProperties":false}
        }}]
    });
    let response = post(&url, body).await;
    server.abort();
    let _ = server.await;
    let wire: Value = serde_json::from_str(&response?)?;
    let choice = &wire["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{wire}");
    assert_eq!(
        choice["message"]["tool_calls"][0]["function"]["name"], "ping",
        "{wire}"
    );
    Ok(())
}

#[tokio::test]
async fn named_version_publishes_packaged_history_to_http() -> anyhow::Result<()> {
    use nxrt_serving::conversation::{
        Branch, NamedVersion, create_session, fork_session, session_version,
    };
    let source = tempfile::tempdir()?;
    let files = tempfile::tempdir()?;
    let archive = files.path().join("only.nxrtpackage");
    let mut metadata = fixture(source.path())?;
    metadata["generation"] = json!({"defaults":{"do_sample":false}});
    save(source.path(), &metadata)?;
    pack(source.path(), &archive)?;
    source.close()?;
    let state = AppState::load_with_config(
        &archive,
        Some("served".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )?;
    let runtime = &state.runtime;
    let root = create_session(runtime, "served", None).await?;
    let base = session_version(runtime, &root).await?;
    assert!(matches!(base, nxrt_serving::SessionVersion::Workflow(_)));
    let (child, fork) = fork_session(runtime, &root, base.clone()).await?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 1, 3]));
    request.options.temperature = 0.;
    request.options.max_new_tokens = 3;
    let (result, receipt) = runtime
        .generate_at_version(NamedVersion::new(&child, &fork), request)
        .await?;
    assert_eq!(result.result.token_ids.as_slice(), [5]);
    assert_eq!(receipt.committed_token_count()?, 1);
    let selected = receipt.committed_version().unwrap();
    let version = NamedVersion::new(&root, &base)
        .promote(
            runtime,
            &[],
            Branch::Live(NamedVersion::new(&child, &selected)),
        )
        .await?;
    assert!(
        NamedVersion::new(&child, &fork)
            .close(runtime)
            .await
            .unwrap_err()
            .is::<nxrt_serving::SessionVersionConflict>()
    );
    assert_eq!(session_version(runtime, &child).await?, selected);
    NamedVersion::new(&child, &selected).close(runtime).await?;
    assert!(runtime.sessions.inspect_placement(&child)?.is_none());
    assert_eq!(session_version(runtime, &root).await?, version);

    // The three-token input is a workflow port on every turn. Only the
    // promoted KV history makes this same input terminate immediately.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let chat = format!("http://{}/v1/chat/completions", listener.local_addr()?);
    let server = tokio::spawn(async move { axum::serve(listener, app(state)).await });
    let turn = json!({"model":"served","messages":[{"role":"user","content":"user hello assistant"}],"max_tokens":3});
    let continued: Value =
        serde_json::from_str(&post_turn(&chat, turn.clone(), Some(&root)).await?)?;
    let fresh: Value = serde_json::from_str(&post_turn(&chat, turn, Some("fresh")).await?)?;
    server.abort();
    let _ = server.await;
    assert_eq!(session_tokens(&continued), 2);
    assert_eq!(continued["usage"]["completion_tokens"], 1);
    assert_eq!(fresh["usage"]["completion_tokens"], 2);
    assert_ne!(
        continued["choices"][0]["message"]["content"],
        fresh["choices"][0]["message"]["content"]
    );
    Ok(())
}
