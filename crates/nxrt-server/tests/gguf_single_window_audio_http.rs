use anyhow::Context;
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use nxrt_engine::{EngineConfig, EngineDecodeBackend, ImportedKvStorage, NativeDecodeDevice};
use nxrt_model_io::{
    ChatMessage, TemplateContentPart, TemplateLimits, gguf_source::GgufSourceSelection,
};
use nxrt_server::{AppState, ParallelWorkerCount, ServerConfig, app};
use serde_json::{Value, json};
use std::{
    num::{NonZeroU64, NonZeroUsize},
    path::PathBuf,
    time::Duration,
};
use tower::ServiceExt;

async fn chat(router: axum::Router, body: Value) -> anyhow::Result<(StatusCode, Value)> {
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))?,
        )
        .await?;
    let status = response.status();
    let raw = to_bytes(response.into_body(), 1 << 20).await?;
    Ok((status, serde_json::from_slice(&raw)?))
}

#[tokio::test]
#[ignore = "requires the SHA-256-verified original Omni decoder, projector and sidecars"]
async fn original_omni_buffered_chat_http_projects_once_and_reports_physical_usage()
-> anyhow::Result<()> {
    let root = PathBuf::from(
        std::env::var_os("OMNI_ORIGINAL_HTTP_ROOT")
            .context("provide the verified original asset directory")?,
    );
    let decoder = root.join("Qwen2.5-Omni-3B-Q4_K_M.gguf");
    let projector = root.join("mmproj-Qwen2.5-Omni-3B-f16.gguf");
    let mut engine_config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        context_limit: NonZeroUsize::new(96),
        mmproj: Some(GgufSourceSelection::Discover(projector)),
        ..Default::default()
    };
    engine_config.limits.host_ram_limit = nxrt_engine::ResourceLimit::Bytes(16 << 30);
    engine_config.gguf_import.kv_storage = ImportedKvStorage::Float32;
    engine_config
        .gguf_import
        .single_window_audio_max_peak_kv_bytes = NonZeroUsize::new(64 << 20);
    engine_config.gguf_import.hf_config = Some(root.join("config.json"));
    engine_config
        .gguf_import
        .auxiliary_configs
        .insert("audio_processor".into(), root.join("preprocessor.json"));
    let state = AppState::load_with_config(
        &decoder,
        Some("omni".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            engine_config,
            ..Default::default()
        },
    )?;
    let handle = state
        .runtime
        .registry
        .lookup_loaded("omni")?
        .context("original Omni model was not loaded")?;
    let prepared = handle
        .prepared_model
        .as_ref()
        .context("missing original prepared Omni model")?;
    assert!(prepared.has_windowed_audio_worker());
    let snapshot = prepared.prepare_single_window_audio_chat_prompt(
        &[ChatMessage::user("").with_content_parts(vec![
            TemplateContentPart::Text {
                text: "Before.\n".into(),
            },
            TemplateContentPart::Audio {},
            TemplateContentPart::Text {
                text: "After.".into(),
            },
        ])],
        TemplateLimits {
            max_output_bytes: NonZeroUsize::new(4096).unwrap(),
            max_operations: NonZeroU64::new(100_000).unwrap(),
        },
    )?;
    let lexical = snapshot.token_ids().len();
    assert_eq!(lexical, 25);
    assert_eq!(&snapshot.token_ids()[16..18], &[151647, 151648]);
    assert!(!snapshot.token_ids().contains(&151646));
    let registry = state.runtime.sessions.clone();
    let router = app(state);
    assert!(registry.is_empty());

    let pcm = (0..641)
        .map(|i| (((i * 37) % 127) as f32 - 63.0) / 128.0)
        .collect::<Vec<_>>();
    let wav = nxrt_preprocess::audio::encode_wav_f32(&pcm, 16000, 1)?;
    let request = |data: &str, stream| {
        json!({
            "model":"omni",
            "messages":[{"role":"user","content":[
                {"type":"text","text":"Before.\n"},
                {"type":"input_audio","input_audio":{"data":data,"format":"wav"}},
                {"type":"text","text":"After."}
            ]}],
            "max_tokens":2,"temperature":0,"ignore_eos":true,"logprobs":true,"stream":stream
        })
    };
    let (status, error) = chat(router.clone(), request("!", true)).await?;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("buffered and stateless")
    );
    let (status, error) = chat(
        router.clone(),
        request(&STANDARD.encode(b"RIFF\x04\x00\x00\x00WAVE"), false),
    )
    .await?;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("decode and preprocess"),
        "{error}"
    );

    let (status, result) = tokio::time::timeout(
        Duration::from_secs(600),
        chat(router, request(&STANDARD.encode(wav), false)),
    )
    .await??;
    assert_eq!(status, StatusCode::OK, "{result}");
    assert_eq!(
        result["usage"],
        json!({
            "prompt_tokens":lexical + 1,
            "completion_tokens":2,
            "total_tokens":lexical + 3,
        })
    );
    let choice = &result["choices"][0];
    let content = choice["message"]["content"]
        .as_str()
        .context("missing assistant content")?;
    let logprobs = choice["logprobs"]["content"]
        .as_array()
        .context("missing generated token records")?;
    assert_eq!(logprobs.len(), 2);
    let decoded: String = logprobs
        .iter()
        .map(|record| record["token"].as_str().unwrap())
        .collect();
    eprintln!(
        "OMNI_ORIGINAL_HTTP lexical={lexical} physical={} projected=1 output_records={} content={content:?} finish={} no_sessions={}",
        result["usage"]["prompt_tokens"],
        logprobs.len(),
        choice["finish_reason"],
        registry.is_empty()
    );
    assert_eq!(content, decoded);
    assert!(!content.trim().is_empty());
    // Buffered Chat only emits HTTP 200 after completed() verifies zero
    // cached prompt positions and zero retained Engine KV for this media turn.
    assert!(registry.is_empty());
    assert!(result["session_id"].is_null());
    Ok(())
}
