//! Run with `cargo run -p nxrt-serving --example scoped_prefixes`.
use anyhow::{Result, ensure};
use nxrt_serving::{
    EngineConfig, GeneratePrompt, GenerateRequest, NativeDecodeDevice, PrefixCacheScope, Runtime,
    RuntimeConfig,
};
use std::path::Path;

#[tokio::main]
async fn main() -> Result<()> {
    let runtime = Runtime::builder()
        .model(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"))
        .config(RuntimeConfig {
            engine_config: EngineConfig {
                native_device: Some(NativeDecodeDevice::Cpu),
                kv_cache_ram_bytes: Some(1 << 20),
                kv_cache_disk_bytes: Some(0),
                kv_cache_block_tokens: Some(3),
                ..Default::default()
            },
            ..Default::default()
        })
        .parallel(1)
        .max_batch(2)
        .build()
        .await?;

    // A real host derives these stable IDs from its own authorization policy.
    let a = PrefixCacheScope::new([1; 32]);
    let b = PrefixCacheScope::new([2; 32]);
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds((1..=7).collect()));
    request.options.max_new_tokens = 2;
    request.options.greedy = true;
    request.options.stop_on_eos = false;

    // Await the first commit before submitting two independent requests.
    let seed = runtime
        .generate_in_scope("", a, request.clone())
        .await?
        .result;
    let (peer, other) = tokio::join!(
        runtime.generate_in_scope("", a, request.clone()),
        runtime.generate_in_scope("", b, request),
    );
    runtime.shutdown().await?;
    for (name, result, expected) in [
        ("first A", &seed, 0),
        ("next A", &peer?.result, 6),
        ("first B", &other?.result, 0),
    ] {
        println!("{name} reused {} tokens", result.prefix_cache_hit_len);
        ensure!(
            result.prefix_cache_hit_len == expected,
            "unexpected hit for {name}"
        );
        ensure!(
            result.token_ids == seed.token_ids,
            "output changed for {name}"
        );
    }
    Ok(())
}
