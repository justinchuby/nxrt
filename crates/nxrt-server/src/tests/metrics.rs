use super::*;

/// The unavailable branch, driven directly because no route fixture reaches it.
///
/// This is the half that carries the fix. It is mutation-verified: deleting the
/// `RESOURCE_GOVERNOR_AVAILABLE` gauge from `encode_resource_governor_unavailable`
/// (i.e. returning the empty string, which is what the old handler effectively
/// did) reddens this and nothing else in the suite.
#[cfg(feature = "metrics")]
#[test]
fn an_unreadable_governor_is_published_as_absent_not_omitted() {
    let marker = crate::metrics::RESOURCE_GOVERNOR_AVAILABLE;
    let output = crate::metrics::encode_resource_governor_unavailable();

    assert!(
        output.contains(&format!("{marker} 0\n")),
        "an unreadable governor must publish {marker} 0. Emitting nothing \
         makes a broken governor look identical to a scrape gap, and the \
         resource ceilings are exactly what an operator needs to alert on \
         when they cannot be read.\ngot: {output:?}"
    );
    assert!(
        output.contains(&format!("# TYPE {marker} gauge")),
        "the marker must carry its TYPE line or Prometheus will not scrape \
         it as a gauge:\n{output}"
    );

    // The disclaimer must not be accompanied by the readings it disclaims.
    assert!(
        !output.contains("onnx_genai_vram_limit_bytes"),
        "the unavailable path emitted governor gauges; a 0 marker beside real \
         readings would make operators discard good data:\n{output}"
    );
}

#[tokio::test]
async fn resources_get_and_admin_vram_override_report_governor_state() {
    let router = app(resource_state(true));
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/resources")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    for key in [
        "configured_limits",
        "resolved_limits",
        "derived_kv_budget",
        "vram",
        "host_ram",
        "disk_spill",
    ] {
        assert!(body.get(key).is_some(), "missing resource key {key}");
    }
    for key in ["used", "limit", "headroom"] {
        assert!(body["vram"].get(key).is_some(), "missing VRAM key {key}");
        assert!(
            body["host_ram"].get(key).is_some(),
            "missing host RAM key {key}"
        );
    }

    // #755: the resolved memory strategy (strategy, offload state, managed
    // no-spill VMM state, resolved budget) must be observable over /v1/resources.
    let memory_strategy = body
        .get("memory_strategy")
        .expect("resources must report the resolved memory strategy");
    for key in [
        "strategy",
        "weight_offload_enabled",
        "managed_no_spill",
        "auto_enabled",
    ] {
        assert!(
            memory_strategy.get(key).is_some(),
            "missing memory_strategy key {key}"
        );
    }
    assert!(
        memory_strategy["strategy"].is_string(),
        "memory strategy must be named: {body}"
    );
    // #874: the reported strategy must be the one the platform default actually
    // selects, not merely a well-formed string. The keys above were already
    // asserted before #874 changed the *value* on Windows, so a silent revert of
    // that decision would not have failed any test — exactly the shape of gap
    // that let `device_policy` go unnoticed for months (#678).
    //
    // This model fits, so both platforms must infer `FullResident` with offload
    // off. The platform split only appears for an over-budget model: Windows/WDDM
    // prefers the OS shared-memory path (`Compatibility`), while Linux keeps
    // managed streaming because there is no fallback there and the alternative is
    // "does not run" (#783 — do not inherit a WDDM-specific conclusion).
    assert_eq!(
        memory_strategy["strategy"], "FullResident",
        "a fitting model must stay fully resident on every platform: {body}"
    );
    assert_eq!(
        memory_strategy["weight_offload_enabled"], false,
        "a fitting model must not enable weight offload: {body}"
    );
    assert_eq!(
        memory_strategy["auto_enabled"], false,
        "nothing should be auto-enabled from a vram limit for a fitting model: {body}"
    );
    let impossible = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/resources/vram-limit")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"limit": "1"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(impossible.status(), StatusCode::CONFLICT);
    let impossible = json_body(impossible).await;
    assert!(
        impossible["error"]["message"]
            .as_str()
            .unwrap()
            .contains("cannot satisfy lowered resource limit")
    );
    // A 409 is never a fault: nothing broke and the caller can act on it.
    assert_eq!(
        impossible["error"]["type"].as_str(),
        Some("conflict_error"),
        "{impossible}"
    );

    let valid = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/resources/vram-limit")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"limit": "auto"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(valid.status(), StatusCode::OK);
    assert!(json_body(valid).await["vram"]["limit"].is_number());
}

#[tokio::test]
async fn explicit_max_batch_above_one_is_refused_on_non_batching_backend() {
    // Native CPU now admits interleaved slots. Explicitly constrain the
    // decoder to one row, then ask the scheduler for a width it cannot honor.
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let error = match AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config: EngineConfig {
                native_decode_batch: Some(1),
                ..Default::default()
            },
            max_batch: Some(4),
            ..ServerConfig::default()
        },
    ) {
        Ok(_) => panic!("explicit --max-batch 4 must be refused on a non-batching backend"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("failed to start engine worker 0")
            && error.contains("engine worker initialization failed")
            && error.contains("--max-batch 4")
            && error.contains("cannot be honored"),
        "the worker's typed initialization failure must reach model loading with context: {error}"
    );
}

#[tokio::test]
async fn default_max_batch_is_silently_clamped_on_non_batching_backend() {
    // With no explicit `--max-batch`, the same non-batching model must still load
    // (the default width is clamped, not refused), and `/v1/resources` must
    // report the honest capability so an operator is not left guessing.
    let router = app(tiny_state());
    let response = router
        .oneshot(
            Request::builder()
                .uri("/v1/resources")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(
        body["batching"]["supported"], false,
        "tiny-llm cannot batch on the CPU EP"
    );
    assert_eq!(
        body["batching"]["effective_max_batch"], 1,
        "non-batching backend must clamp the effective width to 1"
    );
    assert!(
        body["batching"]["reason"]
            .as_str()
            .is_some_and(|r| !r.is_empty()),
        "batching report must carry a non-empty reason"
    );
}

#[tokio::test]
async fn admin_vram_override_requires_engine_runtime_override() {
    let response = app(resource_state(false))
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/admin/resources/vram-limit")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"limit": "auto"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let body = json_body(response).await;
    assert_eq!(body["error"]["type"], "permission_error");
    assert_eq!(body["error"]["code"], 403);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("allow_runtime_override")
    );
}

#[tokio::test]
async fn vision_request_routes_through_tiny_vlm_pipeline() {
    let model_dir = image_chat_package();
    let state = AppState::load_with_config(
        model_dir.path(),
        Some("tiny-vlm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load fixture");
    let router = app(state);
    let request = |image: String| {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": "tiny-vlm",
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image_url", "image_url": {"url": image}}
                        ]
                    }],
                    "max_tokens": 1,
                    "temperature": 0.0
                })
                .to_string(),
            ))
            .unwrap()
    };
    // This package requires four patches. The 3x4 input produces only two.
    let invalid = router
        .clone()
        .oneshot(request(tiny_png_data_uri()))
        .await
        .unwrap();
    let status = invalid.status();
    let error = to_bytes(invalid.into_body(), usize::MAX).await.unwrap();
    let error = String::from_utf8_lossy(&error);
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error.contains("image.pixel_values") && error.contains("shape"),
        "{error}"
    );
    let response = router.oneshot(request(png_data_uri(1, 1))).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(body["choices"][0]["message"]["content"].is_string());
}

#[test]
fn completion_suffix_maps_to_fim_generation() {
    let (_package, state) = tiny_fim_state();
    let handle = state.registry.resolve("").unwrap().unwrap();
    let request: CompletionRequest = serde_json::from_value(json!({
        "model": "tiny-llm",
        "prompt": "prefix",
        "suffix": "suffix",
        "max_tokens": 7,
        "min_p": 0.2,
        "frequency_penalty": 0.3,
        "presence_penalty": 0.4
    }))
    .unwrap();

    let prepared = prepare_completion(&request, &handle, &ServerConfig::default()).unwrap();
    match prepared.generation {
        CompletionGeneration::Fim { tokens, options } => {
            assert_eq!(
                tokens,
                handle
                    .tokenizer
                    .encode(
                        &handle
                            .fim_config
                            .as_ref()
                            .unwrap()
                            .format_prompt("prefix", "suffix")
                    )
                    .unwrap()
            );
            assert_eq!(options.max_new_tokens, 7);
            assert_eq!(options.min_p, 0.2);
            assert_eq!(options.frequency_penalty, 0.3);
            assert_eq!(options.presence_penalty, 0.4);
        }
        CompletionGeneration::Plain(_) => panic!("suffix must route to FIM generation"),
    }
}

#[tokio::test]
async fn completion_suffix_uses_fim_and_returns_text_completion() {
    let (_package, state) = tiny_fim_state();

    let response = app(state)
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

    let response = assert_fim_ok(response).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "text_completion");
    assert!(json["choices"][0]["text"].is_string());
    assert!(json["choices"][0]["logprobs"].is_null());
}

#[test]
fn stop_boundary_buffer_holds_partial_stop_sequence() {
    let mut buffer = StopBoundaryBuffer::new(vec!["tok20".to_string()]);
    assert_eq!(buffer.push("to"), "");
    assert_eq!(buffer.push("k"), "");
    assert_eq!(buffer.push("2"), "");
    assert_eq!(buffer.push("1"), "tok21");
    assert_eq!(buffer.finish("tok21").unwrap(), "");
}

#[test]
fn stop_boundary_buffer_suppresses_matched_stop_sequence() {
    let mut buffer = StopBoundaryBuffer::new(vec!["tok20".to_string()]);
    assert_eq!(buffer.push("hello tok"), "hello ");
    assert_eq!(buffer.push("20"), "");
    assert_eq!(buffer.finish("hello tok20").unwrap(), "");
}

#[tokio::test]
async fn fim_stream_returns_headers_before_generation_finishes() {
    let (_package, state) = tiny_fim_state();
    let request = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "tiny-llm",
                "prompt": "prefix",
                "suffix": "suffix",
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();

    // The property is that headers follow *admission* rather than a completed
    // generation — the bug this guards against withheld them until the whole
    // FIM response was decoded, which is seconds on a real request.
    //
    // The budget is deliberately far wider than the thing being measured. At
    // 100 ms it was measuring the machine: on a saturated box under
    // `--test-threads=$(nproc)` it fails while the request itself takes
    // milliseconds. A whole probe run — load plus six 64-token generations —
    // measures 115 ms, so two seconds separates "after admission" from "after
    // generation" with room the scheduler cannot eat.
    let response = timeout(Duration::from_secs(2), app(state).oneshot(request))
        .await
        .expect("SSE headers must follow admission, not completed FIM generation")
        .unwrap();
    let response = assert_fim_ok(response).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = timeout(
        Duration::from_secs(10),
        to_bytes(response.into_body(), usize::MAX),
    )
    .await
    .expect("FIM stream did not terminate")
    .unwrap();
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .ends_with("data: [DONE]\n\n")
    );
}

#[tokio::test]
async fn accepted_zero_visible_output_stream_returns_headers_and_terminates() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "prompt": "hello",
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "stop": "tok22",
                        "logprobs": 1,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let events = sse_json_events(&body);
    assert!(
        events.iter().all(|event| event["choices"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .is_empty()),
        "the stop sequence must suppress all visible token text: {}",
        std::str::from_utf8(&body).unwrap()
    );
    assert_eq!(
        events.last().unwrap()["choices"][0]["finish_reason"],
        "stop"
    );
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .ends_with("data: [DONE]\n\n")
    );
}

#[tokio::test]
async fn loaded_server_model_reports_nonzero_device_ledger_usage() {
    let state = tiny_state();
    let handle = state.registry.resolve("").unwrap().unwrap();
    let snapshot = handle.engine.resource_snapshot().await.unwrap();

    assert!(
        snapshot.breakdown.model_weights_bytes > 0,
        "fixture must charge a quantity, not just emit a load event"
    );
    assert!(
        snapshot.vram.used > 0,
        "server metrics must read the engine ledger after load; a zero here recreates #706"
    );
}

#[tokio::test]
async fn queue_depth_admission_limit_returns_429_with_retry_after() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            max_output_tokens: 16,
            max_sessions: 8,
            max_queue_depth: 1,
            enable_debug_endpoints: false,
            ..ServerConfig::default()
        },
    )
    .unwrap();
    let handle = state.registry.resolve("").unwrap().unwrap();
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
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[header::RETRY_AFTER], "1");
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("generation capacity exceeded")
    );
}

#[tokio::test]
async fn stalled_output_route_does_not_block_another_completion() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let (driver, ()) = EngineDriver::start(
        move || Ok((Engine::from_dir(&model_dir, EngineConfig::default())?, ())),
        2,
        2,
        Arc::new(Default::default()),
    )
    .unwrap();
    let slow_request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "tiny-llm",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8
    }))
    .unwrap();
    let fast_request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "tiny-llm",
        "messages": [{"role": "user", "content": "world"}],
        "max_tokens": 2
    }))
    .unwrap();
    let (slow_tx, _slow_rx) = crate::driver::driver_event_channel(1);
    let (slow_admission, _slow_admission_rx) = tokio::sync::oneshot::channel();
    let slow_permit = driver
        .generation_capacity
        .clone()
        .try_acquire_owned()
        .unwrap();
    driver
        .test_workers()
        .primary_sender()
        .expect("driver worker is running")
        .send(DriverCommand::Generate(Box::new(
            crate::driver::PendingGeneration {
                delivery_mode: crate::driver::GenerationDelivery::Buffered,
                input: None,
                target: crate::driver::GenerationTarget::Request(None),
                request: build_generate_request(&slow_request, &fixture_tokenizer()).unwrap(),
                tool_call_policy: nxrt_engine::ToolCallPolicy::Disabled,
                admission: slow_admission,
                events: slow_tx,
                permit: crate::driver::WorkerPermit::untracked(slow_permit),
            },
        )))
        .await
        .unwrap();
    let fast_rx = driver
        .generate_on(
            None,
            build_generate_request(&fast_request, &fixture_tokenizer()).unwrap(),
            nxrt_engine::ToolCallPolicy::Disabled,
            None,
            crate::driver::GenerationDelivery::Buffered,
            None,
        )
        .await
        .unwrap();

    let fast_result = timeout(
        Duration::from_secs(5),
        collect_generation_result(fast_rx.events),
    )
    .await
    .expect("fast request timed out behind stalled consumer")
    .expect("fast request failed");
    assert_eq!(fast_result.token_ids.len(), 2);
}

#[tokio::test]
async fn native_driver_sessions_generate_through_server_path() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-sub4-engine");
    let (driver, ()) = EngineDriver::start(
        move || {
            Ok((
                Engine::from_dir(
                    &model_dir,
                    EngineConfig {
                        decode_backend: EngineDecodeBackend::Native,
                        ..EngineConfig::default()
                    },
                )?,
                (),
            ))
        },
        2,
        4,
        Arc::new(Default::default()),
    )
    .unwrap();
    let sessions = crate::session::SessionRegistry::new(1);
    let registered = driver
        .register_session(&sessions, "native-session".into(), None, None)
        .await
        .unwrap();
    assert!(registered.evicted.is_none());
    let session_id = registered.binding.placement();

    let mut request =
        nxrt_engine::GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 2;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    let generation = driver
        .generate_on(
            Some(
                sessions
                    .acquire(registered.binding, "native-session")
                    .expect("a session with no turn in flight is leasable"),
            ),
            request,
            nxrt_engine::ToolCallPolicy::Disabled,
            None,
            crate::driver::GenerationDelivery::Buffered,
            None,
        )
        .await
        .unwrap();
    let result = timeout(
        Duration::from_secs(5),
        collect_generation_result(generation.events),
    )
    .await
    .expect("native session generation timed out")
    .expect("native session generation failed");

    assert_eq!(result.token_ids, vec![1, 1]);
    assert_eq!(driver.session_token_count(session_id).await.unwrap(), 3);
    // The route that holds the turn's lease is dropped by the driver *after*
    // it sends `Finished`, so a returned result does not by itself imply a
    // released lease — it only implies the release is imminent. Poll rather
    // than assume: this still fails if the release never happens, without
    // racing the driver thread when it does.
    let mut lease = None;
    for _ in 0..200 {
        match sessions.take_for_close("native-session") {
            Ok(guard) => {
                lease = Some(guard);
                break;
            }
            Err(_) => tokio::time::sleep(Duration::from_millis(25)).await,
        }
    }
    let lease = lease.expect("the finished turn never released its lease");
    driver.close_session(lease).await.unwrap();
}

// ── KV cache dtype CLI/env surface tests ─────────────────────────────────────

/// Parse each accepted KV-cache dtype string using the same function that the
/// server binary uses (`parse_kv_cache_dtype`), and verify that the result is
/// threaded through `ServerConfig.engine_config.kv_cache_dtype`.
#[test]
fn kv_cache_dtype_parses_all_accepted_values() {
    use crate::state::parse_kv_cache_dtype;
    use nxrt_engine::KvDType;

    for (input, expected) in [
        ("f16", KvDType::F16),
        ("FP16", KvDType::F16),
        ("float16", KvDType::F16),
        ("f32", KvDType::F32),
        ("fp32", KvDType::F32),
        ("float32", KvDType::F32),
        ("int8", KvDType::Int8),
        ("fp8_e4m3fn", KvDType::Fp8E4M3Fn),
        ("float8_e4m3fn", KvDType::Fp8E4M3Fn),
        ("fp8_e5m2", KvDType::Fp8E5M2),
        ("float8_e5m2", KvDType::Fp8E5M2),
    ] {
        let parsed = parse_kv_cache_dtype(input)
            .unwrap_or_else(|_| panic!("expected '{input}' to parse successfully"));
        assert_eq!(parsed, expected, "'{input}' should parse to {expected:?}");
    }
}

#[test]
fn kv_cache_dtype_rejects_garbage_values() {
    use crate::state::parse_kv_cache_dtype;

    for bad in ["fp4", "nope", "", "int4", "float64"] {
        assert!(
            parse_kv_cache_dtype(bad).is_err(),
            "'{bad}' should be rejected as an invalid KV dtype"
        );
    }
}

#[test]
fn server_config_engine_config_kv_cache_dtype_defaults_to_f16() {
    use nxrt_engine::KvDType;
    let config = ServerConfig::default();
    assert_eq!(
        config.engine_config.kv_cache_dtype,
        KvDType::F16,
        "default ServerConfig must use F16 KV storage"
    );
}

#[test]
fn server_config_engine_config_kv_cache_dtype_can_be_set() {
    use nxrt_engine::KvDType;
    let config = ServerConfig {
        parallel: ParallelWorkerCount::ONE,
        engine_config: EngineConfig {
            kv_cache_dtype: KvDType::Fp8E4M3Fn,
            ..EngineConfig::default()
        },
        ..ServerConfig::default()
    };
    assert_eq!(config.engine_config.kv_cache_dtype, KvDType::Fp8E4M3Fn);
}

#[tokio::test]
async fn named_model_routes_to_the_correct_handle() {
    let router = app(two_model_state());
    // Request for model-a returns 200 and echoes model-a in the response.
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "model-a",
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
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["model"], "model-a");
}

#[tokio::test]
async fn unknown_named_model_returns_404() {
    let router = app(two_model_state());
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "does-not-exist",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let body: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("does-not-exist"),
        "error should name the unknown model: {body}"
    );
}
