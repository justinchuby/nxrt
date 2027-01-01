use super::*;

#[tokio::test]
async fn empty_model_field_falls_back_to_default() {
    let router = app(two_model_state());
    // Sending an empty string for model should resolve to the first loaded model.
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 1,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    // Should succeed (200) – empty model falls back to the default, not 404.
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn models_endpoint_lists_all_loaded_models() {
    let router = app(two_model_state());
    let resp = router
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|obj| obj["id"].as_str().unwrap())
        .collect();
    assert!(
        ids.contains(&"model-a"),
        "model-a not in /v1/models: {body}"
    );
    assert!(
        ids.contains(&"model-b"),
        "model-b not in /v1/models: {body}"
    );
    assert_eq!(ids.len(), 2);
}

#[tokio::test]
async fn unknown_model_returns_404_on_completions_endpoint() {
    let router = app(tiny_state());
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "no-such-model",
                        "prompt": "hello",
                        "max_tokens": 1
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
async fn single_model_startup_still_works_via_load_with_config() {
    // Regression guard: the existing load_with_config / single-model path must
    // behave identically to M1.
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig::default(),
    )
    .expect("single-model load must still work");
    // Registry has exactly one entry with the expected id.
    assert_eq!(state.registry.ids().unwrap().len(), 1);
    assert_eq!(
        state.registry.default_id().unwrap().as_deref(),
        Some("tiny-llm")
    );

    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": 1,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[cfg(feature = "metrics")]
#[tokio::test]
async fn metrics_keep_shared_vram_after_default_model_unload() {
    let state = lazy_state(ServerConfig::default());
    state.registry.load("model-b").await.unwrap();
    state.registry.unload("model-a").unwrap();

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();
    let used = prometheus_sample(&body, "onnx_genai_vram_used_bytes");
    let limit = prometheus_sample(&body, "onnx_genai_vram_limit_bytes");
    let headroom = prometheus_sample(&body, "onnx_genai_vram_headroom_bytes");
    assert!(used > 0);
    assert!(limit > used);
    assert_eq!(headroom, limit - used);
}

#[tokio::test]
async fn admin_vram_update_with_no_loaded_models_sets_future_policy() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        engine_config: EngineConfig {
            allow_runtime_override: true,
            ..EngineConfig::default()
        },
        ..ServerConfig::default()
    });
    state.registry.unload("model-a").unwrap();

    let response = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/resources/vram-limit")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"limit": "7GiB"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);

    let loaded = state.registry.load("model-b").await.unwrap();
    assert_eq!(
        loaded.engine.resource_snapshot().await.unwrap().vram.limit,
        7 << 30
    );
}

#[tokio::test]
async fn lazy_model_is_loaded_on_first_request() {
    let state = lazy_state(ServerConfig::default());
    // Only the eager model is loaded at startup.
    assert_eq!(state.registry.ids().unwrap(), vec!["model-a"]);
    assert!(state.registry.contains_available("model-b").unwrap());

    // Routing to the lazy model triggers a load and succeeds.
    let resp = app(state.clone())
        .oneshot(chat_request("model-b"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["model"], "model-b");

    // The shared registry now has both models loaded.
    let mut ids = state.registry.ids().unwrap();
    ids.sort();
    assert_eq!(ids, vec!["model-a", "model-b"]);
}

#[tokio::test]
async fn admin_load_then_route_to_lazy_model() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });

    // Admin-load the lazy model.
    let resp = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-b/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(state.registry.resolve("model-b").unwrap().is_some());

    // Subsequent routing works without re-loading.
    let resp = app(state.clone())
        .oneshot(chat_request("model-b"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn admin_warmup_loaded_model_returns_success_and_is_idempotent() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });

    let first_response = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-a/warm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(first_response.status(), StatusCode::OK);
    let first_body = json_body(first_response).await;
    assert_eq!(first_body["id"], "model-a");
    assert_eq!(first_body["warmed"], true);
    assert!(first_body["duration_ms"].is_number());

    let second_response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-a/warm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(second_response.status(), StatusCode::OK);
    let second_body = json_body(second_response).await;
    assert_eq!(second_body["duration_ms"], 0);
}

#[tokio::test]
async fn admin_warmup_unknown_model_returns_404() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    let response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/no-such-model/warm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn admin_warmup_loaded_model_generation_failure_returns_500() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        max_queue_depth: 1,
        ..ServerConfig::default()
    });
    let handle = state.registry.resolve("model-a").unwrap().unwrap();
    let _occupied = handle
        .engine
        .generation_capacity
        .clone()
        .try_acquire_owned()
        .unwrap();

    let response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-a/warm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn configured_warmup_runs_when_an_eager_model_loads() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_from_specs(
        vec![ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-a".to_string(),
            path: path.into(),
            eager: true,
            warmup: true,
            pinned: false,
        }],
        ServerConfig::default(),
    )
    .expect("load and warm tiny model");
    assert!(state.registry.is_warmed_for_test("model-a"));
}

#[tokio::test]
async fn admin_unload_then_lazy_reload() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    // Unload the eager, default model.
    let resp = app(state.clone())
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/admin/models/model-a")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NO_CONTENT);
    assert!(state.registry.resolve("model-a").unwrap().is_none());
    // The spec is retained for lazy reload.
    assert!(state.registry.contains_available("model-a").unwrap());

    // A subsequent request for the default (empty model) lazily reloads it.
    let resp = app(state.clone()).oneshot(chat_request("")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(state.registry.resolve("model-a").unwrap().is_some());
}

#[tokio::test]
async fn admin_unload_unknown_model_returns_404() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    // model-b is available but not loaded → unload is a 404.
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/admin/models/model-b")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn admin_unload_distinguishes_poisoned_registry_from_absent_model() {
    let absent_model_state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    let absent_model_response = app(absent_model_state)
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/admin/models/model-b")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(absent_model_response.status(), StatusCode::NOT_FOUND);
    let body: Value = serde_json::from_slice(
        &to_bytes(absent_model_response.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_well_formed_error_without_internal_path(&body, "not_found_error");
    assert_eq!(error_message(&body), "model 'model-b' is not loaded");

    let poisoned_registry_state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    poisoned_registry_state.registry.poison_for_test();
    let poisoned_registry_response = app(poisoned_registry_state)
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/admin/models/model-a")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("poisoned registry must produce an HTTP response");
    assert_eq!(
        poisoned_registry_response.status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    let body: Value = serde_json::from_slice(
        &to_bytes(poisoned_registry_response.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_well_formed_error_without_internal_path(&body, "server_error");
    assert_eq!(error_message(&body), "model registry failed");
}

#[tokio::test]
async fn admin_load_unknown_model_returns_404() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/no-such-model/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn max_loaded_models_evicts_least_recently_used() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        max_loaded_models: Some(1),
        ..ServerConfig::default()
    });
    // model-a is loaded at startup (cap = 1).
    assert_eq!(state.registry.ids().unwrap(), vec!["model-a"]);

    let owner = state
        .registry
        .lookup_loaded("model-a")
        .unwrap()
        .unwrap()
        .engine
        .clone();
    let registration = owner
        .register_session(&state.sessions, "idle".into(), None, None)
        .await
        .unwrap();
    assert!(registration.evicted.is_none());
    let response = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-b/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let message = json_body(response).await;
    assert!(
        message["error"]["message"]
            .as_str()
            .unwrap()
            .contains("model-a (session"),
        "{message}"
    );
    assert_eq!(state.registry.ids().unwrap(), vec!["model-a"]);
    owner
        .close_session(state.sessions.take_for_close("idle").unwrap())
        .await
        .unwrap();

    // Loading model-b must evict model-a to respect the cap.
    let resp = app(state.clone())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/models/model-b/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        state.registry.ids().unwrap(),
        vec!["model-b"],
        "model-a should be evicted"
    );
    assert!(state.registry.contains_available("model-a").unwrap());
}

#[tokio::test]
async fn admin_list_reports_loaded_and_available() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_admin_endpoints: true,
        ..ServerConfig::default()
    });
    let resp = app(state)
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/admin/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    let entries = body["data"].as_array().unwrap();
    assert_eq!(entries.len(), 2);
    let a = entries.iter().find(|e| e["id"] == "model-a").unwrap();
    let b = entries.iter().find(|e| e["id"] == "model-b").unwrap();
    assert_eq!(a["loaded"], true);
    assert_eq!(a["is_default"], true);
    assert!(a["last_request_at"].is_number());
    assert_eq!(b["loaded"], false);
    assert_eq!(b["is_default"], false);
    assert!(b["last_request_at"].is_null());
}
