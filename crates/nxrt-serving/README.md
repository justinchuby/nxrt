# nxrt-serving

Host models behind an async Rust API. A shared `Runtime` handles model
lifetimes, engine owner threads, scheduling, session affinity and cancellation.
The built-in HTTP server and custom applications use the same implementation.

```rust
use nxrt_serving::{ChatMessage, Runtime};

async fn chat(path: &std::path::Path) -> anyhow::Result<()> {
    let runtime = Runtime::builder().model(path).parallel(1).build().await?;
    let mut stream = runtime.chat(vec![ChatMessage::user("Hello")])
        .max_tokens(4).stream().await?;
    while let Some(delta) = stream.next().await {
        print!("{}", delta?.content);
    }
    runtime.shutdown().await
}
```

In a service, build once, share the runtime across handlers and shut down
after draining requests. Dropping an unfinished stream cancels its generation.
See the [Axum service](examples/chat_server.rs) and [serving guide](../../docs/server/RUST_SERVING.md).

To share committed prefixes across independent requests within an authorized
group, run `cargo run -p nxrt-serving --example scoped_prefixes` and follow
the [partitioning guide](../../docs/server/RUST_SERVING.md#partition-prefix-reuse-across-requests).

To reject late tool results after a conversation edit, run
`cargo run -p nxrt-serving --example versioned_chat` and follow
the [versioned chat guide](../../docs/server/RUST_SERVING.md#resume-after-a-tool-wait).
