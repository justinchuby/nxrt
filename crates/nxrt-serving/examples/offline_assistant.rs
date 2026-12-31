//! Offline, deterministic speech → completion → playback with public APIs.
#[path = "../tests/support/assistant.rs"]
mod assistant;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    assistant::exercise().await
}
