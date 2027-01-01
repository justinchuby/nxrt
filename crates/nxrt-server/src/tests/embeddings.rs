use super::*;

#[tokio::test]
async fn admin_endpoints_return_404_when_gate_is_off() {
    // Admin endpoints disabled (default): routes are not mounted.
    let state = lazy_state(ServerConfig::default());
    for (method, uri) in [
        ("GET", "/v1/admin/models"),
        ("POST", "/v1/admin/models/model-b/load"),
        ("POST", "/v1/admin/models/model-a/warm"),
        ("DELETE", "/v1/admin/models/model-a"),
        ("POST", "/v1/admin/resources/vram-limit"),
    ] {
        let resp = app(state.clone())
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_FOUND,
            "{method} {uri} must 404 when admin endpoints are disabled"
        );
    }
}

#[tokio::test]
async fn empty_model_field_falls_back_to_default_on_embeddings() {
    // An empty `model` field on /v1/embeddings must resolve to the registry's
    // default model and return 200, not 400.
    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-mtp-full".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load tiny-mtp-full fixture");
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "",
                        "input": "hello"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn unknown_model_returns_404_on_embeddings_endpoint() {
    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-mtp-full".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load tiny-mtp-full fixture");
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "no-such-model",
                        "input": "hello"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn concurrent_lazy_loads_of_same_id_load_once() {
    let state = lazy_state(ServerConfig::default());
    // Fire many concurrent requests for the same lazy model.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let state = state.clone();
        handles.push(tokio::spawn(async move {
            app(state)
                .oneshot(chat_request("model-b"))
                .await
                .unwrap()
                .status()
        }));
    }
    for handle in handles {
        assert_eq!(handle.await.unwrap(), StatusCode::OK);
    }
    // Exactly one loaded instance of model-b exists in the registry.
    assert!(state.registry.resolve("model-b").unwrap().is_some());
    let mut ids = state.registry.ids().unwrap();
    ids.sort();
    assert_eq!(ids, vec!["model-a", "model-b"]);
}

#[tokio::test]
async fn unknown_content_part_types_are_rejected_by_name() {
    let (status, body) = post_json(
        tiny_state(),
        "/v1/chat/completions",
        json!({
            "model": "tiny-llm",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "input_video", "input_video": {"data": "..."}}
                ]
            }],
            "max_tokens": 1
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = error_message(&body);
    assert_actionable(&message);
    assert!(
        message.contains("input_video") && message.contains("content part 1"),
        "the offending part and its index must be named: {message}"
    );
    assert!(
        message.contains("image_url"),
        "the accepted types must be listed: {message}"
    );
}

#[tokio::test]
async fn a_malformed_image_url_part_names_the_part_and_the_expected_shape() {
    // A common client mistake: image_url sent as a bare string.
    let (status, body) = post_json(
        tiny_state(),
        "/v1/chat/completions",
        json!({
            "model": "tiny-llm",
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": "https://example.invalid/cat.png"}]
            }],
            "max_tokens": 1
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = error_message(&body);
    assert_actionable(&message);
    assert!(
        message.contains("content part 0") && message.contains("image_url"),
        "message: {message}"
    );
}

#[tokio::test]
async fn content_parts_must_be_objects_with_a_type() {
    for (content, expected) in [
        (json!(["just a string"]), "content part 0"),
        (json!([{"text": "no type here"}]), "`type`"),
        (json!(42), "content"),
    ] {
        let (status, body) = post_json(
            tiny_state(),
            "/v1/chat/completions",
            json!({
                "model": "tiny-llm",
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 1
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
        let message = error_message(&body);
        assert_actionable(&message);
        assert!(message.contains(expected), "message: {message}");
    }
}

#[tokio::test]
async fn poisoned_model_registry_returns_http_500() {
    let state = tiny_state();
    state.registry.poison_for_test();

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("poisoned registry must produce an HTTP response");
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_well_formed_error_without_internal_path(&body, "server_error");
    assert_eq!(error_message(&body), "model registry failed");
}

#[tokio::test]
async fn a_json_syntax_error_is_reported_as_an_actionable_400() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{\"model\": "))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_actionable(&error_message(&body));
}

#[test]
fn serde_position_suffixes_are_stripped_from_rejection_messages() {
    use crate::routes::strip_serde_position;

    assert_eq!(
        strip_serde_position("What: bad part. How: fix it. at line 1 column 74"),
        "What: bad part. How: fix it."
    );
    // A message that merely mentions a line is left alone.
    assert_eq!(
        strip_serde_position("What: something at line boundaries"),
        "What: something at line boundaries"
    );
}

#[test]
fn content_parts_render_images_where_they_were_written() {
    use crate::types::ChatMessageContent;

    let content: ChatMessageContent = serde_json::from_value(json!([
        {"type": "text", "text": "compare "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
        {"type": "text", "text": " with "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB"}},
        {"type": "text", "text": "."}
    ]))
    .expect("content parts parse");

    assert_eq!(
        content.render(Some("<image>")).unwrap(),
        "compare <image> with <image>.",
        "each image must be written where it appeared"
    );
    // Without an image contract the parts are dropped, as before; such a
    // request is rejected moments later by the admission check.
    assert_eq!(content.render(None).unwrap(), "compare  with .");
}

#[tokio::test]
async fn debug_profile_reports_stage_totals() {
    // Asking a running server where its time went should not require a trace
    // viewer, so the aggregate is served as data.
    let body = get_body("/v1/debug/profile").await;

    assert!(body["stages"].is_array(), "body: {body}");
    assert!(
        body["collecting"].is_boolean(),
        "whether anything is being collected must be stated, not inferred from \
         an empty list: {body}"
    );
    assert!(
        body["note"]
            .as_str()
            .is_some_and(|note| note.contains("NXRT_PROFILE")),
        "an empty profile must say how to fill it: {body}"
    );
    let plans = body["memory_strategy_plans"]
        .as_array()
        .expect("profile must expose model memory strategy plans");
    assert_eq!(plans.len(), 1, "body: {body}");
    assert_eq!(plans[0]["model_id"], "tiny-llm");
    assert!(
        plans[0]["plan"]["strategy"].is_string(),
        "the effective strategy must be present: {body}"
    );
    assert!(
        plans[0]["plan"]["decisions"]
            .as_array()
            .is_some_and(|decisions| decisions.iter().all(|decision| {
                decision["source"].is_string()
                    && decision["reason"].is_string()
                    && decision["evidence"].is_string()
            })),
        "every strategy decision must include provenance: {body}"
    );
}

#[tokio::test]
async fn an_uncollected_profile_is_empty_rather_than_invented() {
    // Tests run without NXRT_PROFILE, so this is the real state.
    let body = get_body("/v1/debug/profile").await;
    assert_eq!(body["collecting"], false, "nothing enabled it: {body}");
    assert_eq!(
        body["stages"].as_array().map(Vec::len),
        Some(0),
        "an uncollected profile must be empty, not fabricated: {body}"
    );
}

#[tokio::test]
async fn the_trace_endpoint_points_at_the_aggregate_profile() {
    // A caller who found the trace endpoint should be able to discover the
    // cheaper question from it.
    let body = get_body("/v1/debug/trace").await;
    assert_eq!(
        body["aggregate_profile"], "/v1/debug/profile",
        "body: {body}"
    );
}

/// `/v1/resources` reports on a running batch, so parking its snapshot until the
/// batch drains makes it readable only when there is nothing to report. This is
/// asserted against `handle_or_defer_during_batch` rather than through the HTTP
/// stack on purpose: the test fixtures generate in under a millisecond, so a
/// racing integration test cannot land a request inside the batch window and
/// passes whether or not the bug is present.
#[tokio::test]
async fn resource_snapshots_are_answered_during_a_batch_not_deferred() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let engine = Engine::from_dir(&model_dir, EngineConfig::default()).unwrap();

    // The mirror is what the driver refreshes between steps; a batch in flight
    // holds `&mut Engine`, so the answer has to come from here.
    let mirror = std::sync::Mutex::new(Some(engine.resource_snapshot()));

    let (reply, rx) = tokio::sync::oneshot::channel();
    let deferred = crate::driver::handle_or_defer_during_batch(
        &mirror,
        crate::driver::DriverCommand::ResourceSnapshot(reply),
    );

    assert!(
        deferred.is_none(),
        "a resource snapshot was pushed to the deferred queue; /v1/resources will \
         appear to hang until every in-flight generation completes"
    );
    rx.await
        .expect("the snapshot reply channel was dropped without an answer")
        .expect("the snapshot itself failed");
}

/// Before the driver has ever refreshed the mirror there is nothing truthful to
/// report, so the snapshot must be deferred rather than answered with a
/// fabricated or default value.
#[tokio::test]
async fn an_empty_snapshot_mirror_defers_rather_than_fabricating() {
    let mirror: std::sync::Mutex<Option<nxrt_engine::ResourceSnapshot>> =
        std::sync::Mutex::new(None);

    let (reply, _rx) = tokio::sync::oneshot::channel();
    let deferred = crate::driver::handle_or_defer_during_batch(
        &mirror,
        crate::driver::DriverCommand::ResourceSnapshot(reply),
    );

    assert!(
        matches!(
            deferred,
            Some(crate::driver::DriverCommand::ResourceSnapshot(_))
        ),
        "an unpopulated mirror must defer, not invent a snapshot"
    );
}

/// The complement: commands that *reconfigure* the engine must still be parked until the/// batch drains. This pins the helper's contract to "answer read-only observability",
/// not "answer anything".
#[tokio::test]
async fn mutating_commands_are_still_deferred() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let engine = Engine::from_dir(&model_dir, EngineConfig::default()).unwrap();

    let mirror = std::sync::Mutex::new(Some(engine.resource_snapshot()));

    let (reply, _rx) = tokio::sync::oneshot::channel();
    let deferred = crate::driver::handle_or_defer_during_batch(
        &mirror,
        crate::driver::DriverCommand::SetVramLimit {
            limit: nxrt_engine::ResourceLimit::Auto,
            reply,
        },
    );

    assert!(
        matches!(
            deferred,
            Some(crate::driver::DriverCommand::SetVramLimit { .. })
        ),
        "a command requiring &mut Engine must stay deferred"
    );
}

/// Sessions work for a package whose components the interpreter invokes.
///
/// `/v1/sessions` used to reject these outright, on the grounds that they own
/// no decode-core KV sequence. That conflated two different things: a session
/// is the conversation a client is having, and where the runtime keeps it —
/// a paged KV sequence, or the `scope: session` cells the workflow declares —
/// is not something a client can act on. A client that opened a session against
/// one package and got a 400 against another would have to know which kind it
/// was talking to, which is exactly the caller-side split this removes.
#[tokio::test]
async fn sessions_open_and_close_for_an_interpreted_package() {
    let state = speech_state_from("speech_wav", "workflow-sessions");
    let router = app(state);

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
    assert_eq!(
        created.status(),
        StatusCode::OK,
        "a package the interpreter drives still has conversations"
    );
    let created: Value =
        serde_json::from_slice(&to_bytes(created.into_body(), usize::MAX).await.unwrap()).unwrap();
    let id = created["id"].as_str().expect("session id").to_string();

    let deleted = router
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
}
