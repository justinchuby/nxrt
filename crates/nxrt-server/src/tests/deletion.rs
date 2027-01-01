use super::*;

/// `DELETE` closes the conversation on the model that owns it.
///
/// The route used to resolve the *default* model and close there. With two
/// models loaded and their placements collided, that closed model-a's
/// conversation whenever a client deleted model-b's — destroying a live
/// conversation nobody asked about while leaving the one that was asked about
/// running, and orphaned.
#[tokio::test]
async fn deleting_a_session_closes_it_on_the_model_that_owns_it() {
    let (state, (placement_a, placement_b)) =
        colliding_two_model_sessions(ServerConfig::default()).await;
    let router = app(state.clone());
    let a = handle_for(&state, "model-a");
    let b = handle_for(&state, "model-b");

    let response = router
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/sessions/sess-on-b")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert!(state.sessions.get("sess-on-b").expect("registry").is_none());
    assert_eq!(leases_held(&state), 0, "the close released its lease");

    let error = b
        .engine
        .session_token_count(placement_b)
        .await
        .expect_err("the DELETE already closed it on model-b");
    assert!(error.to_string().contains("not found"), "{error}");

    // model-a's identically placed conversation was never touched.
    let lease = state.sessions.take_for_close("sess-on-a").expect("idle");
    assert_eq!(lease.placement(), placement_a);
    a.engine
        .close_session(lease)
        .await
        .expect("model-a's session is exactly where it was");
}

/// A lease taken on one model cannot be spent on another.
///
/// The guard names the model it leased, and the driver checks that name before
/// it destroys anything. This is the backstop for the whole model-qualified
/// key: even if a future caller resolved the wrong engine, the close is refused
/// rather than performed on the wrong conversation.
#[tokio::test]
async fn a_lease_from_one_model_cannot_close_another_models_session() {
    let (state, (placement_a, _placement_b)) =
        colliding_two_model_sessions(ServerConfig::default()).await;
    let a = handle_for(&state, "model-a");
    let b = handle_for(&state, "model-b");

    let lease = state.sessions.take_for_close("sess-on-a").expect("idle");
    assert_eq!(lease.placement(), placement_a);
    let error = b
        .engine
        .close_session(lease)
        .await
        .expect_err("model-b must refuse a lease it did not issue");
    assert!(
        error
            .to_string()
            .contains("cannot be closed on model 'model-b'"),
        "{error}"
    );

    assert_eq!(a.engine.session_token_count(placement_a).await.unwrap(), 0);
    assert_eq!(leases_held(&state), 1);
    let mismatch = error
        .downcast::<crate::session::SessionCloseMismatch>()
        .unwrap();
    a.engine
        .close_session(mismatch.retirement)
        .await
        .expect("retry on the original owner");
    assert_eq!(leases_held(&state), 0);
}

/// Eviction never takes another model's live conversation, refuses when every
/// binding is busy, and closes what it does take on the right engine.
///
/// Three properties in one arc, because they are one arc: a full registry has
/// to choose a victim, that choice has to skip whatever has a turn in flight
/// regardless of which model it belongs to, and when there is nothing to choose
/// the answer is a refusal rather than a quiet overshoot of `max_sessions`.
#[tokio::test]
async fn eviction_across_models_skips_live_conversations_and_refuses_when_all_are_busy() {
    let (state, (placement_a, placement_b)) = colliding_two_model_sessions(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        max_sessions: 2,
        ..ServerConfig::default()
    })
    .await;
    let a = handle_for(&state, "model-a");
    let b = handle_for(&state, "model-b");

    // A turn in flight on model-b's session, and model-b's binding made the
    // least recently accessed one: the obvious victim, and the wrong one.
    let turn_on_b = state
        .sessions
        .acquire(b.engine.binding(placement_b), "sess-on-b")
        .expect("a turn on model-b");
    state
        .sessions
        .get("sess-on-a")
        .expect("registry")
        .expect("still bound");

    let registered = a
        .engine
        .register_session(&state.sessions, "sess-on-a-2".into(), None, None)
        .await
        .expect("room can be made");
    let second_on_a = registered.binding.placement();
    let evicted = registered.evicted.expect("something had to go");
    assert_eq!(
        evicted.model().as_str(),
        "model-a",
        "the live model-b conversation is skipped, however old it is",
    );
    assert_eq!(evicted.placement(), placement_a);
    // Closed on the model the guard names — which for a collided placement is
    // the only thing that distinguishes it from destroying model-b's.
    a.engine
        .close_session(evicted)
        .await
        .expect("the evicted conversation is closed on its own engine");
    assert_eq!(state.sessions.len(), 2, "the bound holds");

    // Now every bound conversation has a turn in flight, so there is no victim.
    let turn_on_a = state
        .sessions
        .acquire(a.engine.binding(second_on_a), "sess-on-a-2")
        .expect("a turn on model-a");
    let refused = b
        .engine
        .register_session(&state.sessions, "sess-on-b-2".into(), None, None)
        .await
        .expect_err("a bound that yields under load is not a bound");
    assert!(matches!(
        refused.downcast_ref::<crate::session::SessionRegistryError>(),
        Some(crate::session::SessionRegistryError::AtCapacity { bound: 2 })
    ));
    assert_eq!(b.engine.worker_statuses()[0].worker.live_sessions, 1);
    assert_eq!(
        state.sessions.len(),
        2,
        "the registry never went over its bound, even transiently",
    );

    // The refusal is transient: model-b's turn ends, and its binding becomes
    // the victim it always was — closed on model-b's engine.
    drop(turn_on_b);
    let evicted = b
        .engine
        .register_session(&state.sessions, "sess-on-b-2".into(), None, None)
        .await
        .expect("room can be made again")
        .evicted
        .expect("something had to go");
    assert_eq!(evicted.model().as_str(), "model-b");
    assert_eq!(evicted.placement(), placement_b);
    b.engine
        .close_session(evicted)
        .await
        .expect("model-b's conversation is closed on model-b");
    assert_eq!(state.sessions.len(), 2);

    drop(turn_on_a);
    assert_eq!(leases_held(&state), 0, "nothing leaked a lease");
}

/// A session id from one model is refused on another, not silently continued
/// into whatever conversation shares its placement there.
#[tokio::test]
async fn a_session_bound_to_one_model_is_refused_on_another() {
    let (state, _placement) = colliding_two_model_sessions(ServerConfig::default()).await;
    let router = app(state.clone());

    let (status, body) = chat_turn_for(router, "model-a", Some("sess-on-b"), "hello").await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "model-a must not generate into model-b's conversation: {body}"
    );
    assert_eq!(body["error"]["type"], "conflict_error", "{body}");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains("model-b"), "{body}");
    assert!(message.contains("model-a"), "{body}");
    assert_eq!(leases_held(&state), 0, "a refusal takes no lease with it");
}

/// A full registry whose every conversation is busy refuses a new session
/// instead of admitting one over the bound.
///
/// `max_sessions` is what an operator sized the server's session memory
/// against. Admitting one anyway left the registry permanently at `max + k` —
/// nothing ever walks it back down, because the next insert evicts one and adds
/// one. The refusal is a 429 for the same reason every other "at capacity"
/// answer here is: the request succeeds unchanged once any turn ends.
#[tokio::test]
async fn creating_a_session_when_every_conversation_is_busy_is_refused_not_overshot() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_sessions: 1,
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with a one-session bound");
    let router = app(state.clone());

    let first = create_http_session(&router).await;
    assert_eq!(state.sessions.len(), 1);
    let turn = state
        .sessions
        .acquire(binding_of(&state, &first), &first)
        .expect("a turn on the only session");

    let response = router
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
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(
        response.headers().contains_key("retry-after"),
        "a transient capacity refusal says when to come back",
    );
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["error"]["type"], "resource_limit_error", "{body}");
    assert_eq!(
        state.sessions.len(),
        1,
        "the refused create left the registry at its bound, not over it",
    );
    assert!(
        state.sessions.get(&first).expect("registry").is_some(),
        "and it did not close the live conversation to make room",
    );

    // Once the turn ends the same request succeeds, by evicting — and the
    // registry is still at exactly its bound.
    drop(turn);
    let second = create_http_session(&router).await;
    assert_ne!(second, first);
    assert_eq!(state.sessions.len(), 1);
    assert!(state.sessions.get(&first).expect("registry").is_none());
    assert_eq!(leases_held(&state), 0);
}

/// A request that fails admission must not open a session, and must not evict
/// somebody else's.
///
/// Counting the conversation before admission is right; *creating* the session
/// before admission was not. A client whose requests are all rejected would
/// otherwise destroy one live conversation per rejection once the registry is
/// full, and strand an engine session it never used.
#[tokio::test]
async fn a_rejected_request_neither_opens_nor_evicts_a_session() {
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

    // A live conversation.
    let (status, first) = chat_turn(router.clone(), Some("sess-live"), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let live = state
        .sessions
        .get("sess-live")
        .expect("registry")
        .expect("the live session is registered");

    // A request that cannot be admitted: more output than the model's context.
    let rejected = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "sess-rejected")
                .body(Body::from(
                    json!({
                        "model": "workflow-multi-turn",
                        "messages": [{"role": "user", "content": "hello world"}],
                        "max_tokens": 1_000_000,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);

    assert_eq!(
        state.sessions.get("sess-rejected").expect("registry"),
        None,
        "a rejected request opens no session"
    );
    assert_eq!(
        state.sessions.get("sess-live").expect("registry"),
        Some(live),
        "a rejected request evicts nobody"
    );

    // And the live conversation still continues.
    let (status, second) = chat_turn(router, Some("sess-live"), "the quick").await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert!(session_tokens(&second) > session_tokens(&first));
}

/// A fill-in-the-middle completion is not a turn in a conversation, and never
/// opens one.
///
/// The route refuses the combination outright, and `conversational_session_id`
/// is the second answer to the same question for any caller that reaches
/// `run_completion` another way: the FIM submit path takes no session, so
/// opening one would claim an LRU slot — closing another client's live
/// conversation once the registry is full — for a request that never touches it.
#[tokio::test]
async fn a_fim_completion_carrying_a_session_id_opens_no_session() {
    let (_package, state) = tiny_fim_state();
    let router = app(state.clone());

    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-session-id", "sess-fim")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "prefix",
                        "suffix": "suffix",
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::BAD_REQUEST,
        "a FIM completion cannot be a turn in a conversation"
    );
    assert_eq!(
        state.sessions.get("sess-fim").expect("registry"),
        None,
        "and it opens no session on its way to being refused"
    );

    // Without the header the same request is an ordinary FIM completion.
    let plain = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "prefix",
                        "suffix": "suffix",
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let plain = assert_fim_ok(plain).await;
    assert_eq!(plain.status(), StatusCode::OK);
}

/// HTTP sends the full conversation. Matching KV saves work without appending history.
#[tokio::test]
async fn a_native_decode_core_session_is_charged_for_what_it_attends() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("load fixture");
    let router = app(state);
    let session = "sess-decode-core";

    let (status, first) = chat_turn_for(router.clone(), "tiny-llm", Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let first_prompt = first["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt tokens");
    let retained = session_tokens(&first);
    assert_eq!(
        retained,
        first_prompt
            + first["usage"]["completion_tokens"]
                .as_u64()
                .expect("generated"),
        "the session retains this turn's prompt and generation: {first}"
    );

    let (status, second) = chat_turn_for(router, "tiny-llm", Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(
        second["usage"]["prompt_tokens"]
            .as_u64()
            .expect("prompt tokens"),
        first_prompt,
        "reusing the same rendered prompt must not duplicate the history: {second}"
    );
    assert_eq!(second["timings"]["cache_n"], first_prompt - 1);
    assert_eq!(second["timings"]["prompt_n"], 1);
    assert_eq!(session_tokens(&second), retained);
}

/// A conversation beyond the model window is refused rather than returning an
/// empty successful completion.
#[tokio::test]
async fn a_decode_core_conversation_past_the_window_is_refused_not_answered_empty() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("load fixture");
    let router = app(state);
    let session = "sess-decode-core-window";
    // Five content tokens plus eight framing tokens and three output tokens
    // fill this fixture's window exactly. Doubling just the content exceeds it.
    let message = "the quick brown fox jumps";

    let (status, first) = chat_turn_for(router.clone(), "tiny-llm", Some(session), message).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert!(
        first["usage"]["completion_tokens"]
            .as_u64()
            .expect("generated")
            > 0,
        "the first turn generates: {first}"
    );

    // Only the actual rendered input can overflow the 16-token window.
    let over = format!("{message} {message}");
    let (status, second) = chat_turn_for(router, "tiny-llm", Some(session), &over).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{second}");
    assert!(
        second["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("context limit"),
        "the refusal names the limit it hit: {second}"
    );
}

/// A lease the graph carries is not in front of the prompt, so it is not
/// charged.
///
/// This is the half of the accounting that is genuinely zero: a loop-carried or
/// group-held lease lives in a cache the package bounds itself. Charging a
/// request for it would refuse turns for context they do not occupy.
#[tokio::test]
async fn a_graph_carried_lease_is_not_charged_against_the_prompt() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    // Drop the prompt continuation and session-scope a loop-carried cache cell,
    // so the session is carried inside the graph instead.
    let metadata = package.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    let state_cells = document["pipeline"]["workflow"]["state"]
        .as_object_mut()
        .expect("workflow declares state");
    state_cells.remove("conversation").expect("a conversation");
    let cache = state_cells.get_mut("cache_0").expect("a cache cell");
    cache["scope"] = Value::String("session".into());
    cache["release_boundary"] = Value::String("session".into());
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");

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
    let session = "sess-graph-carried";

    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let first_prompt = first["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt tokens");

    let (status, second) = chat_turn(router, Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(
        second["usage"]["prompt_tokens"]
            .as_u64()
            .expect("prompt tokens"),
        first_prompt,
        "a lease carried inside the graph is not in front of the prompt: {second}"
    );
}
