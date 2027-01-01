use super::*;

#[tokio::test]
async fn transcription_multipart_against_non_audio_model_returns_501() {
    // Send the correct model name (tiny-llm) so routing succeeds, then the handler
    // returns 501 because tiny-llm declares no transcription capability.
    let (boundary, body) = multipart_audio_body_for_model("tiny-llm", "json");
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("What:"), "message: {message}");
    assert!(message.contains("How:"), "message: {message}");
    assert!(
        message.contains("audio input"),
        "the missing contract must be named: {message}"
    );
}

#[tokio::test]
async fn speech_endpoint_rejects_streaming_before_execution() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "input": "lyrics",
                        "instructions": "music description",
                        "response_format": "wav",
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("stream=true")
    );
}

#[tokio::test]
async fn speech_endpoint_rejects_unsupported_output_encoding() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-llm",
                        "input": "lyrics",
                        "response_format": "mp3"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("response_format must be wav or pcm")
    );
}

#[tokio::test]
async fn non_speech_registry_entry_does_not_expose_speech_route() {
    let response = app(tiny_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "tiny-llm",
                        "input": "lyrics",
                        "instructions": "music",
                        "response_format": "wav",
                        "stream": false
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8(body.to_vec()).expect("UTF-8");
    assert!(
        body.contains("compatible buffered PCM16 WAV output"),
        "{body}"
    );
}

/// Raw `/v1/audio/speech` conformance against an ONNX-owned, self-contained
/// workflow package: a text prompt assembled by a generic text-assembly adapter
/// is synthesized into a buffered PCM16 WAV that honours the package's declared
/// `media` contract (audio/wav, two channels, 24 kHz, 16-bit). The runtime only
/// consumes canonical metadata fields, so this holds for any package that
/// declares the same contract.
#[tokio::test]
async fn speech_endpoint_synthesizes_buffered_pcm16_wav() {
    let response = app(speech_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-wav",
                        "input": "hello world",
                        "instructions": "the quick brown fox",
                        "response_format": "wav",
                        "stream": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("audio/wav")
    );

    let wav = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(wav.len() > 44, "WAV must carry a header plus PCM samples");
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    // Audio format tag 1 == PCM.
    assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1);
    // Channel count and sample rate come from the declared media contract.
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 2);
    assert_eq!(
        u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
        24000
    );
    // pcm_s16_le is 16-bit.
    assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
    assert_eq!(&wav[36..40], b"data");
}

/// The optional `max_output_units` budget is honoured against the package's
/// declared ceiling. The value is read from the canonical text-assembly
/// contract (`speech_processor.json`), not from any model-family default, so an
/// explicit in-range budget still renders a valid buffered WAV.
#[tokio::test]
async fn speech_endpoint_honors_explicit_max_output_units() {
    let response = app(speech_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-wav",
                        "input": "hello world",
                        "instructions": "the quick brown fox",
                        "response_format": "wav",
                        "stream": false,
                        "max_output_units": 3
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("audio/wav")
    );
    let wav = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
}

/// The raw speech route fails closed when `max_output_units` falls outside the
/// canonical `[1, max_output_units]` budget declared by the package. Both the
/// zero and over-ceiling cases are rejected before any execution, and the error
/// names the declared ceiling generically (no model-specific constant).
#[tokio::test]
async fn speech_endpoint_rejects_out_of_range_max_output_units() {
    for units in [0_usize, 9999_usize] {
        let response = app(speech_state())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "speech-wav",
                            "input": "hello world",
                            "response_format": "wav",
                            "stream": false,
                            "max_output_units": units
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
            "max_output_units={units} must be rejected"
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("max_output_units must be between 1 and"),
            "message: {}",
            body["error"]["message"]
        );
    }
}

/// The declared ceiling itself is exactly the inclusive upper bound: a request
/// for the full budget (64) renders a valid WAV, while the first value beyond it
/// (65) fails closed with an error that names the declared ceiling verbatim.
#[tokio::test]
async fn speech_endpoint_enforces_declared_max_output_units_ceiling() {
    // The package declares `max_output_units: 64`; 64 is admitted.
    let response = app(speech_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-wav",
                        "input": "hello world",
                        "response_format": "wav",
                        "stream": false,
                        "max_output_units": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "the declared ceiling of 64 must be admitted"
    );
    let wav = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");

    // 65 is the first value beyond the ceiling and must be rejected.
    let response = app(speech_state())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-wav",
                        "input": "hello world",
                        "response_format": "wav",
                        "stream": false,
                        "max_output_units": 65
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    let message = body["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("64"),
        "error must name the declared ceiling of 64: {message}"
    );
}

/// Admission and execution must bind the *exact* compatible output resolved at
/// load time, not merely "any" role: audio output. The mixed fixture declares
/// two role: audio outputs where the map-first key (`audio`) is an incompatible
/// raw float stream and only the second (`waveform`) is a compatible buffered
/// PCM16 WAV (mono, 16 kHz, 64 samples => 128 bytes of PCM). A correct binding
/// encodes `waveform`; the old "first role: audio" behaviour would have selected
/// the incompatible `audio` output instead.
#[tokio::test]
async fn speech_endpoint_encodes_resolved_output_not_map_first_role_audio() {
    let response = app(try_load_speech_fixture("speech_wav_mixed_audio", "speech-mixed").unwrap())
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "speech-mixed",
                        "input": "hello world",
                        "instructions": "the quick brown fox",
                        "response_format": "wav",
                        "stream": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("audio/wav")
    );
    let wav = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    // The resolved `waveform` output is mono at 16 kHz; the incompatible,
    // map-first `audio` output would have been stereo at 24 kHz.
    assert_eq!(
        u16::from_le_bytes([wav[22], wav[23]]),
        1,
        "must encode the resolved mono waveform output, not the stereo audio output"
    );
    assert_eq!(
        u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
        16000,
        "must encode the resolved output's 16 kHz sample rate"
    );
    assert_eq!(&wav[36..40], b"data");
    // 64 samples * 1 channel * 2 bytes (pcm_s16_le) == 128 bytes of PCM data.
    assert_eq!(
        u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]),
        128,
        "must carry exactly the resolved mono output's PCM payload"
    );
}

/// Fail closed when more than one workflow output declares a compatible buffered
/// PCM16 WAV audio contract: the load cannot decide which output the speech
/// adapter binds to, so it rejects with a clear error naming both candidates.
#[test]
fn speech_load_rejects_ambiguous_audio_outputs() {
    let error = match try_load_speech_fixture("speech_wav_two_audio", "speech-two-audio") {
        Ok(_) => panic!("ambiguous compatible audio outputs must be rejected at load"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("download") && error.contains("voice"),
        "error must explain the ambiguity: {error}"
    );
}

/// Fail closed when more than one component implements the text-assembly
/// contract: the speech processor cannot be resolved unambiguously, so the load
/// rejects with a clear error.
#[test]
fn speech_load_rejects_multiple_text_assembly_adapters() {
    let error = match try_load_speech_fixture("speech_wav_two_adapters", "speech-two-adapters") {
        Ok(_) => panic!("multiple text-assembly adapters must be rejected at load"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("select exactly one text assembly interface"),
        "error must explain the adapter ambiguity: {error}"
    );
}

#[tokio::test]
async fn audio_endpoints_route_through_feature_transcription() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/transcription_features");
    let router = app(AppState::load_with_config(
        &model_dir,
        Some("tiny-asr".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load feature transcription fixture"));

    let chat_response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny-asr",
                        "messages": [{
                            "role": "user",
                            "content": [{
                                "type": "input_audio",
                                "input_audio": {
                                    "data": tiny_wav_base64(),
                                    "format": "wav"
                                }
                            }]
                        }],
                        "max_tokens": 2,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = chat_response.status();
    let chat_body = to_bytes(chat_response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&chat_body)
    );
    let chat_body: Value = serde_json::from_slice(&chat_body).unwrap();
    assert!(chat_body["choices"][0]["message"]["content"].is_string());

    let (boundary, body) = multipart_audio_body("json");
    let transcription_response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(transcription_response.status(), StatusCode::OK);
    let transcription_body = to_bytes(transcription_response.into_body(), usize::MAX)
        .await
        .unwrap();
    let transcription_body: Value = serde_json::from_slice(&transcription_body).unwrap();
    assert!(transcription_body["text"].is_string());

    let (boundary, body) = multipart_audio_body("text");
    let text_response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(text_response.status(), StatusCode::OK);
    assert_eq!(
        text_response.headers()[header::CONTENT_TYPE],
        "text/plain; charset=utf-8"
    );
    let text_body = to_bytes(text_response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(!text_body.is_empty());
}

#[tokio::test]
async fn status_reports_node_status_contract() {
    let response = app(tiny_state())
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

    // node_id is present, non-empty, and NOT the model id (model-agnostic).
    let node_id = body["node_id"].as_str().expect("node_id is a string");
    assert!(!node_id.is_empty(), "node_id must not be empty");
    assert_ne!(node_id, "tiny-llm", "node_id must not be the model id");

    assert_eq!(body["healthy"], true);
    // Real metrics serialize with the right JSON types.
    assert!(body["queue_depth"].is_u64());
    assert!(body["active_sessions"].is_u64());
    assert!(body["paused_sessions"].is_u64());
    assert!(body["kv_usage"].is_number());
    assert!(body["kv_pages_used"].is_u64());
    assert!(body["kv_pages_total"].is_u64());
    assert!(body["kv_pages_shared"].is_u64());
    assert!(body["tokens_per_second"].is_number());
    assert!(body["batch_utilization"].is_number());
    assert!(body["sessions"].is_array());
    assert!(body["prefix_hashes"].is_array());
    let workers = body["workers"].as_array().expect("workers is an array");
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0]["worker_id"], 0);
    assert!(workers[0]["active_turns"].is_u64());
    assert!(workers[0]["live_sessions"].is_u64());
    assert_eq!(workers[0]["health"], "healthy");
}

#[tokio::test]
async fn status_reports_each_configured_native_worker() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                ..Default::default()
            },
            parallel: ParallelWorkerCount::new(2).unwrap(),
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with two Native workers");

    let response = app(state)
        .oneshot(
            Request::builder()
                .uri("/v1/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    let workers = body["workers"].as_array().expect("workers is an array");
    assert_eq!(workers.len(), 2);
    assert_eq!(workers[0]["worker_id"], 0);
    assert_eq!(workers[1]["worker_id"], 1);
    assert!(workers.iter().all(|worker| worker["health"] == "healthy"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn resources_and_metrics_track_worker1_host_release_without_worker0_command() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let state = AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            engine_config: EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                ..Default::default()
            },
            parallel: ParallelWorkerCount::new(2).unwrap(),
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with two Native workers");
    let handle = state.registry.resolve("").unwrap().unwrap();
    let worker0_at_ready = handle
        .engine
        .resource_snapshot
        .lock()
        .unwrap()
        .clone()
        .unwrap()
        .host_ram
        .used
        .checked_sub(
            handle
                .engine
                .parallel_policy
                .backing
                .as_ref()
                .unwrap()
                .startup_readiness_payload_bytes,
        )
        .unwrap();
    let router = app(state.clone());

    let before = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/resources")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let before = json_body(before).await;
    let both_workers = before["host_ram"]["used"].as_u64().unwrap();
    assert!(
        both_workers > worker0_at_ready,
        "worker 1 allocation must be visible through /v1/resources"
    );

    handle
        .engine
        .test_workers()
        .sender_for(crate::worker::WorkerId::new(1))
        .unwrap()
        .send(DriverCommand::Panic)
        .await
        .unwrap();
    timeout(Duration::from_secs(5), async {
        loop {
            if handle.engine.worker_statuses()[1].worker.health
                == crate::worker::WorkerHealth::Failed
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("worker 1 reports failure");
    for path in ["/health", "/v1/status"] {
        let response = router
            .clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["runtime_health"], "degraded");
        assert_eq!(
            body[if path == "/health" {
                "ready"
            } else {
                "healthy"
            }],
            true
        );
    }

    let after = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/resources")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let after = json_body(after).await;
    let worker0_only = after["host_ram"]["used"].as_u64().unwrap();
    assert_eq!(worker0_only, worker0_at_ready);

    let metrics = router
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let metrics = String::from_utf8(
        to_bytes(metrics.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics.contains("onnx_genai_runtime_degraded 1\n"));
    assert!(metrics.contains("onnx_genai_worker_failed 1\n"));
    assert!(metrics.contains("onnx_genai_runtime_ready 1\n"));
    assert!(
        metrics.contains(&format!("onnx_genai_host_ram_used_bytes {worker0_only}\n")),
        "metrics must use the same live shared-ledger snapshot:\n{metrics}"
    );
}
