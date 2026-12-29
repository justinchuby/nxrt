//! Run with `cargo run -p nxrt-engine --example scoped_batch`.
use anyhow::{Result, bail, ensure};
use nxrt_engine::{
    AdmissionOptions, ContinuousBatchEvent, Engine, EngineConfig, GenerateOptions, GeneratePrompt,
    GenerateRequest, NativeDecodeDevice, PrefixCacheScope,
};
use std::{collections::HashMap, path::Path};

fn main() -> Result<()> {
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &model,
        EngineConfig {
            native_device: Some(NativeDecodeDevice::Cpu),
            native_decode_batch: Some(2),
            kv_cache_ram_bytes: Some(1 << 20),
            kv_cache_disk_bytes: Some(0),
            kv_cache_block_tokens: Some(3),
            ..Default::default()
        },
    )?;
    let request = GenerateRequest {
        prompt: GeneratePrompt::TokenIds((1..=7).collect()),
        options: GenerateOptions {
            greedy: true,
            stop_on_eos: false,
            max_new_tokens: 2,
            ..Default::default()
        },
    };

    // In production the host assigns these IDs after authorizing each caller.
    let a = PrefixCacheScope::new([1; 32]);
    let b = PrefixCacheScope::new([2; 32]);
    let source = engine.create_native_session_in_scope(a)?;
    let reference = engine.generate_in_session(source, request.clone())?;
    engine.close_session(source)?;

    let mut batch = engine.continuous_batch_manager(2)?;
    let same = batch.submit_in_scope(request.clone(), a, AdmissionOptions::default())?;
    let other = batch.submit_in_scope(request, b, AdmissionOptions::default())?;
    while batch.has_pending_work() {
        batch.step()?;
    }
    batch.drain()?;

    // Completions can arrive in either order. Match by handle, never by slot.
    let mut hits = HashMap::new();
    for event in batch.poll() {
        match event {
            ContinuousBatchEvent::Finished { handle, result } => {
                ensure!(result.token_ids == reference.token_ids);
                hits.insert(handle, result.prefix_cache_hit_len);
            }
            ContinuousBatchEvent::Aborted { error, .. } => bail!("{error}"),
            ContinuousBatchEvent::Token { .. } => {}
        }
    }
    ensure!(
        hits.get(&same) == Some(&6) && hits.get(&other) == Some(&0),
        "unexpected hits {hits:?}"
    );
    println!(
        "same scope reused {} tokens, different scope reused {}",
        hits[&same], hits[&other]
    );
    println!("both outputs match the original session");
    Ok(())
}
