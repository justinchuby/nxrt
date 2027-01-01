use super::*;

#[tokio::test]
async fn chat_revision_delayed_response_keeps_its_workflow_count_after_close() -> anyhow::Result<()>
{
    use nxrt_serving::{
        ChatMessage,
        conversation::{ChatTarget, create_session, delete_session, session_version, submit_chat},
        driver::{DriverFailure, DriverFailureKind, GenerationDelivery},
    };
    let scratch = tempfile::tempdir()?;
    let state = AppState::load_with_config(
        &workflow_session_package(&scratch),
        Some("workflow-multi-turn".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )?;
    let runtime = &state.runtime;
    let handle = runtime.registry.resolve("")?.unwrap();
    let id = create_session(runtime, "", None).await?;
    let base = session_version(runtime, &id).await?;
    let mut request = ChatCompletionRequest::new(vec![ChatMessage::user("hello world")]);
    request.model = handle.id.clone();
    request.max_completion_tokens = Some(2);
    let turn = submit_chat(
        runtime,
        &handle,
        &request,
        ChatTarget::AtVersion(&id, &base),
        "chatcmpl-delayed",
        GenerationDelivery::Buffered,
    )
    .await?;
    turn.generation.admission.await??;
    // Queue a read behind this turn on its owner, leaving the response unread.
    let placement = runtime
        .sessions
        .inspect_placement(&id)?
        .unwrap()
        .placement();
    let original_count = handle.engine.session_token_count(placement).await?;
    let original = session_version(runtime, &id).await?;
    assert_ne!(base, original);
    let delayed = runtime
        .chat(vec![ChatMessage::user("the quick")])
        .session(&id)
        .if_version(&base)
        .max_tokens(2)
        .stream()
        .await
        .err()
        .unwrap();
    assert!(
        matches!(delayed.downcast_ref::<DriverFailure>(), Some(e) if e.kind == DriverFailureKind::SessionConflict),
        "{delayed:#}"
    );
    let (status, body) = chat_turn(app(state.clone()), Some(&id), "the quick").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(session_tokens(&body) > original_count as u64);
    delete_session(runtime, &id).await?;

    let result = collect_generation_result(turn.generation.events).await?;
    let receipt = turn.receipt.unwrap();
    assert_eq!(receipt.committed_version().unwrap(), original);
    assert_eq!(receipt.committed_token_count()?, original_count);
    assert_eq!(
        original_count,
        turn.usage.prepared().unwrap().0 + result.token_ids.len()
    );
    Ok(())
}

/// Three turns in one session accumulate one conversation; a fourth id does not
/// see it; deleting the session releases it.
///
/// The arithmetic is what makes this non-vacuous. `usage.prompt_tokens` is what
/// this turn was actually prefilled with — the conversation plus the request —
/// and `session_token_count` is what the session holds afterwards, so the two
/// differ by exactly this turn's generation. A turn that restarted would be
/// prefilled with its own request alone, and both numbers would be short by
/// everything said before it.
#[tokio::test]
async fn chat_completions_continue_a_conversation_across_requests() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);

    let session = "sess-multi-turn";
    let mut turns = Vec::new();
    let mut previous = 0u64;
    for (index, prompt) in ["hello world", "the quick", "brown fox"].iter().enumerate() {
        let (status, body) = chat_turn(router.clone(), Some(session), prompt).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let prefill = body["usage"]["prompt_tokens"]
            .as_u64()
            .expect("prompt tokens");
        let generated = body["usage"]["completion_tokens"]
            .as_u64()
            .expect("completion tokens");
        assert!(
            prefill > previous,
            "turn {} is prefilled with the conversation ({previous}) and its own request: {body}",
            index + 1
        );
        assert_eq!(
            session_tokens(&body),
            prefill + generated,
            "the conversation after turn {} is what it was prefilled with plus what it \
             generated: {body}",
            index + 1
        );
        previous = prefill + generated;
        turns.push(body);
    }
    let third = turns.pop().expect("three turns");
    assert_eq!(third["session_id"].as_str(), Some(session));

    // A different id is a different conversation, from its first turn.
    let (status, isolated) = chat_turn(router.clone(), Some("sess-other"), "brown fox").await;
    assert_eq!(status, StatusCode::OK, "{isolated}");
    assert!(
        session_tokens(&isolated) < session_tokens(&third),
        "an independent session starts its own conversation"
    );
    assert_eq!(
        session_tokens(&isolated),
        isolated["usage"]["prompt_tokens"].as_u64().unwrap()
            + isolated["usage"]["completion_tokens"].as_u64().unwrap(),
        "a first turn is prefilled with its own request and nothing else"
    );

    // And the session the server handed out is released when it is deleted.
    let created = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::OK);
    let created: Value =
        serde_json::from_slice(&to_bytes(created.into_body(), usize::MAX).await.unwrap()).unwrap();
    let id = created["id"].as_str().expect("session id").to_string();
    let deleted = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/sessions/{id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
    let missing = router
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/sessions/{id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        missing.status(),
        StatusCode::NOT_FOUND,
        "a deleted session is gone, not emptied"
    );
}

/// A request with no session is unchanged by the package declaring one.
#[tokio::test]
async fn chat_completions_without_a_session_stay_stateless() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);

    let (first_status, first) = chat_turn(router.clone(), None, "hello world").await;
    let (second_status, second) = chat_turn(router.clone(), None, "hello world").await;
    assert_eq!(first_status, StatusCode::OK, "{first}");
    assert_eq!(second_status, StatusCode::OK, "{second}");
    assert!(first["session_token_count"].is_null());
    assert_eq!(
        first["usage"], second["usage"],
        "a stateless request leaves nothing behind for the next one"
    );
    assert_eq!(
        first["choices"][0]["message"]["content"],
        second["choices"][0]["message"]["content"]
    );
}

/// A package that cannot continue a conversation says so with a status a client
/// can act on.
///
/// 500 told a caller the server had failed and to retry something that will
/// never succeed. 409 says the request and the loaded package disagree, which
/// is what happened.
#[tokio::test]
async fn sessions_are_refused_with_a_conflict_for_a_package_that_cannot_continue_one() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_package_without_conversation(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);

    // The direct session endpoint.
    let created = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::CONFLICT);
    let body: Value =
        serde_json::from_slice(&to_bytes(created.into_body(), usize::MAX).await.unwrap()).unwrap();
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("scope: session"),
        "the refusal names what the package has to declare: {body}"
    );

    // And a completion that carries a session id, which creates one implicitly.
    let (status, chat) = chat_turn(router.clone(), Some("sess-refused"), "hello world").await;
    assert_eq!(status, StatusCode::CONFLICT, "{chat}");

    let completion = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "sess-refused")
                .body(Body::from(
                    json!({
                        "model": "workflow-multi-turn",
                        "prompt": "hello world",
                        "max_tokens": 3,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(completion.status(), StatusCode::CONFLICT);

    // Stateless generation against the same package is unaffected: a package
    // with no conversation answers one question at a time, which is a fact
    // about it rather than a fault.
    let (status, stateless) = chat_turn(router, None, "hello world").await;
    assert_eq!(status, StatusCode::OK, "{stateless}");
}

/// A non-token workflow keeps its session handle.
///
/// A speech package has no conversation to lose, so refusing it a session would
/// make "sessions" a property of which package shape was loaded — which is the
/// caller-side split this runtime does not have.
#[tokio::test]
async fn sessions_still_open_for_a_package_that_publishes_no_tokens() {
    let router = app(speech_state_from("speech_wav", "workflow-sessions-speech"));
    let created = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::OK);
}

/// Concurrent turns of one conversation cannot lose an update.
///
/// Two turns that both read the conversation before either writes it would
/// leave the loser's prompt and generation nowhere, and nothing would report
/// that they were lost. The routing lease settles it by refusing, so each
/// racing turn either ran or said out loud that it did not: the conversation is
/// exactly what the *admitted* turns produce in series, and every turn that was
/// not admitted answered with a typed conflict naming the session.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_turns_on_one_session_do_not_lose_a_conversation() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-concurrent";

    // The same prompt every time, so each admitted turn contributes an
    // identical number of request tokens and the expected total is exact
    // arithmetic rather than a bound.
    const TURNS: usize = 4;
    // A barrier rather than four spawns in a row: every task is released into
    // the router at the same instant, on a runtime with real threads, so the
    // race the lease exists to settle is actually run.
    let start = Arc::new(tokio::sync::Barrier::new(TURNS));
    let mut inflight = Vec::new();
    for _ in 0..TURNS {
        let router = router.clone();
        let start = start.clone();
        inflight.push(tokio::spawn(async move {
            start.wait().await;
            chat_turn(router, Some(session), "hello world").await
        }));
    }
    let mut generated = 0u64;
    let mut first_turn_prefill = u64::MAX;
    let mut conversation = 0u64;
    let mut admitted = 0u64;
    let mut refused = 0u64;
    for handle in inflight {
        let (status, body) = handle.await.expect("turn completed");
        match status {
            StatusCode::OK => {
                admitted += 1;
                generated += body["usage"]["completion_tokens"]
                    .as_u64()
                    .expect("generated");
                // Whichever turn ran first was prefilled with its own request
                // alone.
                first_turn_prefill = first_turn_prefill
                    .min(body["usage"]["prompt_tokens"].as_u64().expect("prefill"));
                conversation = conversation.max(session_tokens(&body));
            }
            StatusCode::CONFLICT => {
                refused += 1;
                assert_eq!(body["error"]["type"], "conflict_error", "{body}");
                assert!(
                    body["error"]["message"]
                        .as_str()
                        .expect("a refusal explains itself")
                        .contains(session),
                    "a refusal names the conversation it is about: {body}"
                );
            }
            other => panic!("a racing turn is admitted or refused, not {other}: {body}"),
        }
    }
    assert!(admitted >= 1, "somebody has to win the race");
    assert_eq!(admitted + refused, TURNS as u64);

    // Every admitted turn's request is in the conversation exactly once, and so
    // is every token it generated. A lost update leaves the total short by the
    // turn whose write was overwritten; a silently queued turn leaves it long.
    assert_eq!(
        conversation,
        first_turn_prefill * admitted + generated,
        "the conversation is every admitted turn's request and generation, once each"
    );

    // The race is over, so nothing may still be holding a lease.
    assert_eq!(leases_held(&state), 0, "a finished race leaves no lease");
    assert!(
        state.sessions.get(session).expect("registry").is_some(),
        "a refused turn does not take the conversation with it"
    );
}

/// A turn already in flight refuses the next one instead of queueing it.
///
/// This is the whole of Phase 2 in one assertion. The lease a live turn holds
/// is taken here directly, which is exactly the guard a live turn carries, and
/// a second turn is raced against it on another thread: it must come back 409
/// *while the first is still holding*, not later and not 200. Queueing it
/// behind the first would be the pre-Phase-2 behaviour — a slow success that
/// reads a conversation the first turn is part-way through replacing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_second_turn_on_a_busy_session_is_refused_rather_than_queued() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-busy";

    // One sequential turn establishes the conversation and its placement.
    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let established = session_tokens(&first);

    let engine = state
        .registry
        .resolve("")
        .expect("resolve default model")
        .expect("a model is loaded")
        .engine
        .clone();
    // Stand in for a turn in flight: this is the same guard `generate` carries.
    let held = state
        .sessions
        .acquire(binding_of(&state, session), session)
        .expect("an idle session is leasable");

    let start = Arc::new(tokio::sync::Barrier::new(2));
    let racer = tokio::spawn({
        let router = router.clone();
        let start = start.clone();
        async move {
            start.wait().await;
            chat_turn(router, Some(session), "hello world").await
        }
    });
    start.wait().await;
    let (status, body) = racer.await.expect("the racing turn answered");
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "a busy session refuses, it does not queue: {body}"
    );
    assert_eq!(body["error"]["type"], "conflict_error", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .expect("a refusal explains itself")
            .contains(session),
        "{body}"
    );

    // And the refused turn did no work on its way to being refused: it never
    // charged an admission permit, which is what distinguishes a refusal taken
    // before enqueue from one taken after the request was already queued.
    assert_eq!(
        engine.generation_capacity.available_permits(),
        usize::try_from(engine.generation_capacity_size).expect("capacity fits"),
        "a refused turn occupies no queue slot"
    );

    // The refusal cost the conversation nothing.
    assert_eq!(
        state
            .sessions
            .get(session)
            .expect("registry")
            .map(|binding| binding.placement().engine_session_id),
        Some(held.placement().engine_session_id),
        "a refused turn leaves the binding exactly where it was"
    );

    // And when the turn that held it ends, the session is ordinary again.
    drop(held);
    assert_eq!(leases_held(&state), 0);
    let (status, resumed) = chat_turn(router, Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{resumed}");
    assert!(
        session_tokens(&resumed) > established,
        "the conversation continued from where it was: {resumed}"
    );
}

/// Two different conversations do not refuse each other.
///
/// The lease is keyed by session, so distinct sessions are behaviour-identical
/// to before: both are admitted. They may still execute one after the other —
/// this phase adds no parallelism — but neither is ever told it conflicts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn turns_on_distinct_sessions_are_all_admitted() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());

    const SESSIONS: [&str; 4] = ["sess-a", "sess-b", "sess-c", "sess-d"];
    let start = Arc::new(tokio::sync::Barrier::new(SESSIONS.len()));
    let mut inflight = Vec::new();
    for session in SESSIONS {
        let router = router.clone();
        let start = start.clone();
        inflight.push(tokio::spawn(async move {
            start.wait().await;
            chat_turn(router, Some(session), "hello world").await
        }));
    }
    for handle in inflight {
        let (status, body) = handle.await.expect("turn completed");
        assert_eq!(
            status,
            StatusCode::OK,
            "distinct conversations never conflict: {body}"
        );
    }
    assert_eq!(leases_held(&state), 0);
    for session in SESSIONS {
        assert!(
            state.sessions.get(session).expect("registry").is_some(),
            "{session} kept its binding"
        );
    }
}

/// A stateless request is untouched by any of this.
///
/// Requests that carry no session take no lease, so racing them cannot refuse
/// them — including while a session on the same engine is mid-turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stateless_requests_take_no_lease_and_are_never_refused() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());

    let (status, first) =
        chat_turn(router.clone(), Some("sess-stateless-peer"), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let held = state
        .sessions
        .acquire(
            binding_of(&state, "sess-stateless-peer"),
            "sess-stateless-peer",
        )
        .expect("an idle session is leasable");

    let start = Arc::new(tokio::sync::Barrier::new(3));
    let mut inflight = Vec::new();
    for _ in 0..2 {
        let router = router.clone();
        let start = start.clone();
        inflight.push(tokio::spawn(async move {
            start.wait().await;
            chat_turn(router, None, "hello world").await
        }));
    }
    start.wait().await;
    for handle in inflight {
        let (status, body) = handle.await.expect("turn completed");
        assert_eq!(
            status,
            StatusCode::OK,
            "a stateless turn is never refused: {body}"
        );
    }
    assert_eq!(leases_held(&state), 1, "only the held session has a lease");
    drop(held);
    assert_eq!(leases_held(&state), 0);
}

/// Deleting a session mid-turn is refused, not raced.
///
/// Close is a mutation of the conversation, so it takes the same lease a turn
/// does. A delete that raced a live turn would free the engine session the turn
/// is still writing, and would let the client id be handed to a new
/// conversation while the old one was still running.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deleting_a_session_during_a_turn_is_refused_and_the_session_survives() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-delete-race";

    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let held = state
        .sessions
        .acquire(binding_of(&state, session), session)
        .expect("an idle session is leasable");

    let start = Arc::new(tokio::sync::Barrier::new(2));
    let deleter = tokio::spawn({
        let router = router.clone();
        let start = start.clone();
        async move {
            start.wait().await;
            let response = router
                .oneshot(
                    Request::builder()
                        .method("DELETE")
                        .uri(format!("/v1/sessions/{session}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let body: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                    .unwrap();
            (status, body)
        }
    });
    start.wait().await;
    let (status, body) = deleter.await.expect("the delete answered");
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["type"], "conflict_error", "{body}");
    assert!(
        state.sessions.get(session).expect("registry").is_some(),
        "a refused delete does not remove the binding"
    );

    // Once the turn ends the delete goes through, and the id is free again.
    drop(held);
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/sessions/{session}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert!(state.sessions.get(session).expect("registry").is_none());
    assert_eq!(leases_held(&state), 0);
}
