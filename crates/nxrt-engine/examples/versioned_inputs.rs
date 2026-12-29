//! Run with `cargo run -p nxrt-engine --example versioned_inputs`.
use anyhow::{Context, Result, ensure};
use nxrt_engine::{
    Engine, EngineConfig, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    PipelineGenerateRequest, SessionPromptMode, SessionVersionConflict,
};
use nxrt_model_io::Value;
use std::path::Path;

fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
    let mut engine = Engine::from_dir(
        &root,
        EngineConfig {
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )?;
    let session = engine.create_session()?;
    // This fixture takes a single log-mel tensor. Real hosts supply their
    // prepared features on every turn, even when sending only new token IDs.
    let turn = |token| -> Result<_> {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![token]));
        request.options.session_prompt_mode = SessionPromptMode::Append;
        request.options.max_new_tokens = 1;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        Ok(PipelineGenerateRequest::new(request).with_input(
            "request.audio_features",
            Value::from_slice_f32(&[0.; 28], &[1, 7, 4])?,
        ))
    };

    let start = engine.session_version(session)?;
    engine.generate_with_pipeline_at_version(&start, turn(4)?, Default::default())?;
    let committed = engine.session_version(session)?;
    println!(
        "first turn: {} tokens",
        engine.session_token_count(session)?
    );

    // A delayed input prepared before the first turn cannot overwrite it.
    let error = engine
        .generate_with_pipeline_at_version(&start, turn(6)?, Default::default())
        .err()
        .context("stale input was accepted")?;
    ensure!(error.is::<SessionVersionConflict>(), "{error:#}");
    ensure!(
        engine.session_version(session)? == committed,
        "stale input advanced history"
    );
    println!("discarded stale input");

    // Only the input prepared for the committed result should be appended.
    engine.generate_with_pipeline_at_version(&committed, turn(5)?, Default::default())?;
    println!(
        "second turn: {} tokens",
        engine.session_token_count(session)?
    );
    engine.close_session(session)
}
