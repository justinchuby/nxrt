#[path = "support/assistant.rs"]
mod assistant;

#[test]
fn offline_assistant() -> anyhow::Result<()> {
    // Direct execution builds the same graphs on the caller stack as the
    // standalone binary. Match the SDK owner stack in debug builds.
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?
                .block_on(assistant::exercise())
        })?
        .join()
        .unwrap()
}
