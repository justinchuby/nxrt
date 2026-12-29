//! Run with `cargo run -p nxrt-engine --example pipeline_session`.
use anyhow::{Context, Result, ensure};
use nxrt_engine::{
    Engine, EngineConfig, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    PipelineGenerateRequest, SessionPromptMode,
};
use std::path::Path;

fn main() -> Result<()> {
    let model =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let mut engine = Engine::from_dir(
        &model,
        EngineConfig {
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )?;
    let id = engine.create_session()?;
    let turn = |token| {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![token]));
        request.options.session_prompt_mode = SessionPromptMode::Append;
        request.options.max_new_tokens = 1;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        PipelineGenerateRequest::new(request).with_session_id(id.to_string())
    };

    // Each call supplies one new prompt token and generates one more.
    for (token, expected) in [(4, 2), (5, 4)] {
        engine.generate_with_pipeline_request(turn(token))?;
        let count = engine.session_token_count(id)?;
        ensure!(count == expected, "expected {expected} tokens, got {count}");
        println!("committed tokens: {count}");
    }

    engine.reset_session(id)?;
    println!("after reset: {}", engine.session_token_count(id)?);
    engine.generate_with_pipeline_request(turn(4))?;
    ensure!(
        engine.session_token_count(id)? == 2,
        "reset retained history"
    );
    engine.close_session(id)?;
    let error = engine
        .generate_with_pipeline_request(turn(5))
        .err()
        .context("closed session unexpectedly accepted a new turn")?;
    println!("after close: {error:#}");
    Ok(())
}
