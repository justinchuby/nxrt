use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multiple_workers_still_refuse_a_second_turn_on_one_session() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            parallel: ParallelWorkerCount::new(2).unwrap(),
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with two test workers");
    let router = app(state.clone());
    let session = "sess-two-workers";
    let (status, first) = chat_turn_for(router.clone(), "tiny-llm", Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");

    let held = state
        .sessions
        .acquire(binding_of(&state, session), session)
        .expect("an idle session is leasable");
    let (status, conflict) = chat_turn_for(router, "tiny-llm", Some(session), "again").await;
    assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
    assert_eq!(conflict["error"]["type"], "conflict_error");
    drop(held);
}

#[test]
fn multiple_native_workers_fail_closed_for_composite_workflows() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/realtime");
    let error = match AppState::load_with_config(
        &model_dir,
        Some("composite".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                ..Default::default()
            },
            ..ServerConfig::default()
        },
    ) {
        Ok(_) => panic!("composite execution must not silently fall back to one worker"),
        Err(error) => error,
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("independent owner capability"),
        "{message}"
    );
    assert!(message.contains("--parallel 1"), "{message}");
}

#[test]
fn multiple_native_cpu_workers_have_distinct_physical_slots() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-scalar-gqa");
    let state = AppState::load_with_config(
        &model_dir,
        Some("native".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::new(2).unwrap(),
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
            ..ServerConfig::default()
        },
    )
    .expect("independent Native CPU engines must load without ORT fallback");
    let handle = state
        .registry
        .resolve("native")
        .expect("resolve Native model")
        .expect("loaded Native model");
    assert_eq!(handle.engine.worker_statuses().len(), 2);
    assert_eq!(handle.engine.test_slots().len(), 2);
    let first = handle.engine.test_slots()[0].as_ref().unwrap();
    let second = handle.engine.test_slots()[1].as_ref().unwrap();
    assert!(
        !Arc::ptr_eq(first, second),
        "physical status is per owner, not one shared logical slot"
    );
    handle.engine.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_parallel_shared_host_quota_rolls_back_failed_model_and_same_load_retries() {
    use nxrt_memory_api::Tier;
    let package = external_weight_mtp_worker_fixture();
    let path = package.path().to_path_buf();
    let spec = |id: &str, eager| ModelSpec {
        preset: None,
        id: id.into(),
        path: path.clone().into(),
        package_variant: None,
        eager,
        warmup: false,
        pinned: false,
    };
    let mut config = ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        engine_config: explicit_native_mtp_worker_config(&path),
        enable_admin_endpoints: true,
        ..Default::default()
    };
    // Measure the fixture's real governed allocation, rather than guessing a
    // model-shaped byte constant or treating duplicated weights as shared.
    let authorities = Arc::new(nxrt_engine::ResourceManager::new(
        config.engine_config.limits.vram_limit,
    ));
    let manager = authorities.allocation_registry();
    let measured = crate::state::build_handle_with_authorities(
        &spec("measure", true),
        &config.runtime_config(),
        authorities.clone(),
    )
    .unwrap();
    let one = manager.process_used(Tier::Host);
    let allocations = manager.snapshot().unwrap();
    assert!(
        allocations
            .external_capacities
            .iter()
            .any(
                |allocation| allocation.role == nxrt_memory_api::MemoryRole::Weights
                    && allocation.bytes > 0
            ),
        "the explicit canonical MTP loader must own real governed CPU Weights, not merely pool metadata"
    );
    assert!(
        one > 0,
        "the Native fixture must actually allocate governed CPU weights"
    );
    let readiness = measured
        .engine
        .parallel_policy
        .backing
        .as_ref()
        .unwrap()
        .startup_readiness_payload_bytes;
    measured.engine.shutdown();
    drop(measured);
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "shutdown must release independent CPU owner allocations"
    );
    let budget = one
        .checked_mul(3)
        .and_then(|bytes| {
            readiness
                .checked_mul(2)
                .and_then(|staging| bytes.checked_add(staging))
        })
        .unwrap();
    // Three steady owner payloads plus real two-owner startup readiness staging.
    // Auto's four-owner candidate is capability-based, not quota-adaptive.
    // Three copies' real governed budget must reject instead of shrinking.
    let mut automatic = config.clone();
    automatic.parallel = ParallelWorkerCount::Auto;
    automatic.engine_config.limits.host_ram_limit = nxrt_engine::ResourceLimit::Bytes(budget);
    let automatic_authorities = Arc::new(nxrt_engine::ResourceManager::new(
        automatic.engine_config.limits.vram_limit,
    ));
    let automatic_manager = automatic_authorities.allocation_registry();
    let rejected = crate::state::build_handle_with_authorities(
        &spec("automatic", true),
        &automatic.runtime_config(),
        automatic_authorities,
    );
    let error = match rejected {
        Ok(handle) => {
            handle.engine.shutdown();
            panic!("Auto must not reduce its four-owner policy to fit three copies")
        }
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("--parallel"),
        "quota refusal must give a smaller-worker remedy: {error}"
    );
    assert_eq!(
        automatic_manager.process_used(Tier::Host),
        0,
        "failed Auto startup must release every ready owner"
    );
    config.parallel = ParallelWorkerCount::new(2).unwrap();
    config.engine_config.limits.host_ram_limit = nxrt_engine::ResourceLimit::Bytes(budget);
    let state =
        AppState::load_from_specs(vec![spec("alpha", true), spec("beta", false)], config).unwrap();
    let alpha = state.registry.lookup_loaded("alpha").unwrap().unwrap();
    let before = alpha
        .engine
        .resource_snapshot()
        .await
        .unwrap()
        .host_ram
        .used;
    assert!(
        before >= one * 2,
        "each CPU owner must charge its actual independent allocation: {before} vs one {one}"
    );
    let router = app(state.clone());
    let load = || {
        Request::post("/v1/admin/models/beta/load")
            .body(Body::empty())
            .unwrap()
    };
    let rejected = router.clone().oneshot(load()).await.unwrap();
    assert!(
        !rejected.status().is_success(),
        "a second two-owner model must not bypass the shared host quota"
    );
    let error = json_body(rejected).await;
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("host")
                || message.contains("Host")
                || message.contains("memory")),
        "{error}"
    );
    assert!(
        state.registry.lookup_loaded("beta").unwrap().is_none(),
        "partial startup must never publish a model"
    );
    assert_eq!(
        alpha
            .engine
            .resource_snapshot()
            .await
            .unwrap()
            .host_ram
            .used,
        before,
        "failed additional workers must release their allocations without touching alpha"
    );
    drop(alpha);
    let removed = router
        .clone()
        .oneshot(
            Request::delete("/v1/admin/models/alpha")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(removed.status(), StatusCode::NO_CONTENT);
    // Same model, same config, same HTTP load request: removing another owner
    // frees the canonical quota rather than requiring a special retry path.
    let retry = router.oneshot(load()).await.unwrap();
    assert!(retry.status().is_success(), "{}", json_body(retry).await);
    let beta = state.registry.lookup_loaded("beta").unwrap().unwrap();
    assert_eq!(beta.engine.test_slots().len(), 2);
    assert!(beta.engine.test_slots().iter().all(Option::is_some));
    beta.engine.shutdown();
}

#[tokio::test]
async fn status_node_id_reflects_configured_value() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            node_id: "gpu-7".to_string(),
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with node id");

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/v1/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["node_id"], "gpu-7");
}

#[tokio::test]
async fn status_active_sessions_reflect_real_state() {
    let state = tiny_state();
    let handle = state.registry.resolve("").unwrap().unwrap();
    // Create a real engine session and register it, mirroring the session route.
    let client_id = state.sessions.next_client_id().unwrap();
    let registered = handle
        .engine
        .register_session(&state.sessions, client_id, None, None)
        .await
        .expect("register session");
    assert!(registered.evicted.is_none());

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/v1/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        body["active_sessions"].as_u64().unwrap() >= 1,
        "active_sessions must reflect the registered session"
    );
    let sessions = body["sessions"].as_array().unwrap();
    assert!(
        !sessions.is_empty(),
        "sessions list must include the registered session"
    );
    assert!(sessions[0]["id"].as_str().unwrap().starts_with("sess-"));
}

#[tokio::test]
async fn debug_endpoints_expose_config_sessions_cache_and_trace_state() {
    let router = app(tiny_state_with_debug());

    let config = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/debug/config")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(config.status(), StatusCode::OK);
    let config: Value =
        serde_json::from_slice(&to_bytes(config.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(config["model_id"], "tiny-llm");
    assert_eq!(config["max_queue_depth"], 256);
    // Facts about the package's serialized workflow, not about which executor
    // the runtime chose for a declared step.
    assert_eq!(config["workflow_components"], 2);
    assert_eq!(config["workflow_graph_components"], 1);
    assert_eq!(config["workflow_declares_generation_loop"], true);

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

    let sessions = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/debug/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sessions.status(), StatusCode::OK);
    let sessions: Value =
        serde_json::from_slice(&to_bytes(sessions.into_body(), usize::MAX).await.unwrap()).unwrap();
    // The list must contain a redacted entry for the created session, but must NOT
    // contain the raw bearer credential (full capability ID).
    let raw_id = created["id"].as_str().unwrap();
    let session_list = sessions["sessions"].as_array().unwrap();
    assert!(
        !session_list.iter().any(|v| v.as_str() == Some(raw_id)),
        "raw session ID must not appear in debug/sessions response"
    );
    // Redacted form starts with "sess-" and ends with "…"
    assert!(
        session_list.iter().any(|v| v
            .as_str()
            .is_some_and(|s| s.starts_with("sess-") && s.ends_with('…'))),
        "expected a redacted session entry (sess-<prefix>…) in debug/sessions"
    );

    let cache = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/debug/kv")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cache.status(), StatusCode::OK);
    let cache: Value =
        serde_json::from_slice(&to_bytes(cache.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(cache["prefix_cache_hits"].is_u64());
    assert!(cache["pending_queue_depth"].is_u64());
    assert!(cache["available_admission_slots"].is_u64());

    let trace = router
        .oneshot(
            Request::builder()
                .uri("/v1/debug/trace")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(trace.status(), StatusCode::OK);
    let trace: Value =
        serde_json::from_slice(&to_bytes(trace.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(trace["tracing_span"], "http.request");
    assert!(trace["latest_trace_id"].is_string());
    assert_eq!(
        trace["perfetto_export"]["endpoint"],
        "/v1/debug/trace/perfetto"
    );
    assert!(trace["perfetto_export"]["recorded_events"].is_u64());
    assert!(trace["perfetto_export"]["collecting"].is_boolean());
    assert!(
        trace["otlp_export"].as_str().unwrap().contains("deferred"),
        "OTLP export must be reported as deferred"
    );
}

#[tokio::test]
async fn debug_endpoints_report_no_loaded_model_without_panicking() {
    let state = lazy_state(ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        enable_debug_endpoints: true,
        ..ServerConfig::default()
    });
    state
        .registry
        .unload("model-a")
        .expect("unload the only loaded model");
    let router = app(state);

    for path in ["/v1/debug/config", "/v1/debug/kv"] {
        let response = router
            .clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(error_message(&body), "no model loaded");
    }
}

#[tokio::test]
async fn debug_trace_perfetto_returns_well_formed_chrome_trace() {
    let router = app(tiny_state_with_debug());

    let resp = router
        .oneshot(
            Request::builder()
                .uri("/v1/debug/trace/perfetto")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    assert!(
        resp.headers()
            .get(header::CONTENT_DISPOSITION)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("onnx-genai-trace.json")),
        "Perfetto export must be served as a downloadable attachment"
    );
    let doc: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    // Chrome Trace Event Format: an object with a `traceEvents` array. It may be
    // empty (no spans recorded in this process) but must be well-formed so it
    // opens directly in https://ui.perfetto.dev.
    assert!(
        doc["traceEvents"].is_array(),
        "Perfetto document must contain a traceEvents array"
    );
    assert_eq!(doc["displayTimeUnit"], "ms");
}

#[tokio::test]
async fn debug_endpoints_return_404_when_gate_is_off() {
    // Default state has enable_debug_endpoints = false; routes must not be registered.
    let router = app(tiny_state());
    for path in &[
        "/v1/debug/config",
        "/v1/debug/sessions",
        "/v1/debug/kv",
        "/v1/debug/trace",
        "/v1/debug/trace/perfetto",
    ] {
        let resp = router
            .clone()
            .oneshot(Request::builder().uri(*path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_FOUND,
            "{path} must return 404 when debug endpoints are disabled"
        );
    }
}

#[cfg(feature = "metrics")]
#[tokio::test]
async fn metrics_exposes_prometheus_families_and_request_counter_increments() {
    let router = app(tiny_state());
    let before = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let before = to_bytes(before.into_body(), usize::MAX).await.unwrap();
    let before = String::from_utf8(before.to_vec()).unwrap();
    let before_health = prometheus_sample(
        &before,
        "onnx_genai_requests_total{endpoint=\"/health\",status=\"200\"}",
    );

    for _ in 0..2 {
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    let response = router
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/plain; version=0.0.4; charset=utf-8"
    );
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();
    assert!(body.contains("# TYPE onnx_genai_requests_total counter"));
    assert!(body.contains("# TYPE onnx_genai_time_to_first_token_seconds histogram"));
    assert!(body.contains("# TYPE onnx_genai_e2e_request_latency_seconds histogram"));
    assert!(body.contains("onnx_genai_sessions_active"));
    assert!(body.contains("onnx_genai_requests_waiting"));
    assert!(body.contains("onnx_genai_batch_size_current"));
    assert!(body.contains("onnx_genai_prefix_cache_hit_rate"));
    assert!(body.contains("onnx_genai_rejections_total"));
    assert!(body.contains("onnx_genai_vram_used_bytes"));
    assert!(body.contains("onnx_genai_vram_limit_bytes"));
    assert!(body.contains("onnx_genai_host_ram_used_bytes"));
    assert!(body.contains("onnx_genai_host_ram_limit_bytes"));
    assert!(body.contains("onnx_genai_kv_budget_bytes"));
    let after_health = prometheus_sample(
        &body,
        "onnx_genai_requests_total{endpoint=\"/health\",status=\"200\"}",
    );
    assert!(after_health >= before_health + 2);
}

/// `/metrics` must say WHICH case a scrape is in when the governor family is
/// absent.
///
/// The handler previously used `if let Ok(snapshot) = ...`, so an unreadable
/// governor dropped the whole `onnx_genai_*` family with no trace. In Prometheus
/// a series that simply stops is indistinguishable from a scrape gap, a
/// restart, or a relabel -- the graph just ends, which is the one shape an
/// operator reads as "nothing to see". An absent resource ceiling is exactly
/// the condition you most need to alert on, so it must be published, not
/// omitted.
///
/// This asserts the INVARIANT BINDING the marker to the family, not merely that
/// a string is present: the marker must be 1 exactly when the gauges are there.
///
/// ⚠️ WHAT THIS TEST CANNOT PROVE, stated because I measured it rather than
/// assumed it: `tiny_state`'s governor ALWAYS resolves, so this exercises only
/// the success branch. Reverting the handler to the old silent-omission form
/// leaves this test GREEN -- verified by mutation, not by reasoning. The
/// absent branch is covered by
/// `an_unreadable_governor_is_published_as_absent_not_omitted`, which drives
/// the encoder directly because no route-level fixture can make the governor
/// fail on demand.
///
/// Note this deliberately does NOT use `prometheus_sample`, whose `unwrap_or(0)`
/// renders an ABSENT metric as the value `0` -- the precise absent/zero
/// conflation this test exists to detect. It would report success on a handler
/// that emitted nothing at all.
#[cfg(feature = "metrics")]
#[tokio::test]
async fn metrics_states_governor_availability_rather_than_dropping_the_family() {
    let response = app(tiny_state())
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

    let marker = crate::metrics::RESOURCE_GOVERNOR_AVAILABLE;
    let available = body
        .lines()
        .find_map(|line| line.strip_prefix(marker)?.trim().parse::<u64>().ok())
        .unwrap_or_else(|| {
            panic!(
                "{marker} is absent. Every scrape must state whether the \
                 resource-governor gauges are real; without it an unreadable \
                 governor is indistinguishable from a scrape gap.\n{body}"
            )
        });

    // The family and its marker must agree in BOTH directions, which is what
    // makes this a guard rather than a spelling check.
    let family_present = body.contains("onnx_genai_vram_limit_bytes");
    match available {
        1 => assert!(
            family_present,
            "{marker} is 1 but the governor gauges are absent; the marker \
             promises readings that are not there"
        ),
        0 => assert!(
            !family_present,
            "{marker} is 0 but the governor gauges are present; the marker \
             disclaims readings that ARE there, so operators would discard \
             good data"
        ),
        other => panic!("{marker} must be 0 or 1, got {other}"),
    }
}
