//! Run with `cargo run -p nxrt-serving --example versioned_chat`.
use anyhow::{Context, Result, ensure};
use nxrt_serving::{
    ChatMessage, EngineConfig, NativeDecodeDevice, Runtime, RuntimeConfig,
    conversation::{create_session, delete_session, session_version},
    driver::{DriverFailure, DriverFailureKind},
};
use std::path::Path;

#[tokio::main]
async fn main() -> Result<()> {
    let runtime = Runtime::builder()
        .model(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"))
        .config(RuntimeConfig {
            engine_config: EngineConfig {
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            ..Default::default()
        })
        .parallel(1)
        .build()
        .await?;
    let id = create_session(&runtime, "", None).await?;
    // Each edit supplies the full replacement prompt to this Native decoder.
    let edit = |text: &str| {
        runtime
            .chat(vec![ChatMessage::user(text)])
            .session(&id)
            .max_tokens(2)
    };
    let first = edit("tok1").generate().await?;
    let receipt = first.receipt.context("expected a named chat receipt")?;
    let base = receipt
        .committed_version()
        .context("missing initial revision")?;

    // Save the version with an external job. No lease is held during the wait.
    // Here the user edits the conversation before the job returns.
    let mut stream = edit("tok2 tok3").if_version(&base).stream().await?;
    // Save a handle before reading. On a disconnect, drop the stream
    // first and call revised.wait().await to inspect the owner outcome.
    let revised = stream
        .receipt()
        .context("missing named turn receipt")?
        .clone();
    while let Some(delta) = stream.next().await {
        delta?;
    }
    stream.result().context("missing final chat result")?;
    let current = revised
        .committed_version()
        .context("missing edited revision")?;
    ensure!(current != base, "edit did not advance the conversation");

    // The delayed result still names the first revision. Never retry it
    // against the new revision without reconciling the two inputs.
    let Err(error) = edit("tok1 tok4").if_version(&base).stream().await else {
        anyhow::bail!("a stale result opened a stream");
    };
    ensure!(
        matches!(error.downcast_ref::<DriverFailure>(), Some(failure)
        if failure.kind == DriverFailureKind::SessionConflict),
        "{error:#}"
    );
    ensure!(
        session_version(&runtime, &id).await? == current,
        "stale write advanced the conversation"
    );
    delete_session(&runtime, &id).await?;
    println!("stale edit refused before streaming");
    println!(
        "committed positions after close were {} and {}",
        receipt.committed_token_count()?,
        revised.committed_token_count()?
    );
    runtime.shutdown().await
}
