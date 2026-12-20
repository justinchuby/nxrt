//! Generate an instrumental from the package's default workflow.
//! Usage: ace_music_v1_flash_render MODEL_DIR CAPTION FRAMES OUT.wav
use anyhow::{Context, Result, ensure};
use nxrt_engine::{
    AudioOutputFormat, Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest,
    NativeDecodeDevice, PipelineGenerateRequest,
};
use std::{env, fs, path::Path, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let [_, dir, caption, frames, path] = args.as_slice() else {
        anyhow::bail!("Usage: ace_music_v1_flash_render MODEL_DIR CAPTION FRAMES OUT.wav")
    };
    let start = Instant::now();
    let mut engine = Engine::from_dir(
        Path::new(dir),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )?;
    eprintln!("Loaded package in {:?}", start.elapsed());
    let caption = caption.trim();
    ensure!(
        !caption.is_empty()
            && caption.lines().count() == 1
            && !caption.contains("<|")
            && !caption.contains("<think>")
            && !caption.contains("</think>"),
        "supply a single-line caption without control tokens"
    );
    let mut request = GenerateRequest::new(GeneratePrompt::Text(caption.into()));
    request.options.max_new_tokens = frames
        .parse()
        .context("FRAMES must be a positive integer at 25 frames per second")?;
    ensure!(
        request.options.max_new_tokens > 0,
        "FRAMES must be positive"
    );
    let render = Instant::now();
    let outputs = engine.run_generation_outputs(PipelineGenerateRequest::new(request))?;
    let wav = engine.encode_audio_output(&outputs, "audio", AudioOutputFormat::Wav)?;
    fs::write(path, &wav.bytes).with_context(|| format!("writing {path}"))?;
    eprintln!(
        "Wrote {path} ({} channels at {} Hz) in {:?}",
        wav.channels,
        wav.sample_rate_hz,
        render.elapsed()
    );
    Ok(())
}
