use super::*;
struct Release(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
impl Drop for Release {
    fn drop(&mut self) {
        let (lock, wake) = &*self.0;
        *lock.lock().unwrap() = true;
        wake.notify_all();
    }
}
#[tokio::test]
async fn dead_model_handle_still_waits_for_actual_native_worker_backing_exit() {
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let release = Release(gate.clone());
    let callback = gate.clone();
    let (reached, reached_rx) = tokio::sync::oneshot::channel();
    let reached = std::sync::Mutex::new(Some(reached));
    let mut engine_config = nxrt_engine::EngineConfig {
        decode_backend: nxrt_engine::EngineDecodeBackend::Native,
        native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    engine_config.set_native_stream_test_gate(Some(
        nxrt_engine::test_support::NativeStreamTestGate::new(move |_, _| {
            if let Some(sender) = reached.lock().unwrap().take() {
                let _ = sender.send(());
            }
            let (lock, wake) = &*callback;
            let (open, timeout) = wake
                .wait_timeout_while(
                    lock.lock().unwrap(),
                    std::time::Duration::from_secs(10),
                    |open| !*open,
                )
                .unwrap();
            assert!(
                *open && !timeout.timed_out(),
                "actual Native stream release timed out"
            );
        }),
    ));
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-engine");
    let state = crate::AppState::load_with_config(
        &root,
        Some("detached-native".into()),
        crate::ServerConfig {
            parallel: crate::ParallelWorkerCount::ONE,
            engine_config,
            ..Default::default()
        },
    )
    .unwrap();
    let model = state.registry.resolve("detached-native").unwrap().unwrap();
    let weak = Arc::downgrade(&model);
    let generation = model
        .engine
        .generate_on(
            None,
            nxrt_engine::GenerateRequest {
                prompt: nxrt_engine::GeneratePrompt::TokenIds(vec![0]),
                options: nxrt_engine::GenerateOptions {
                    max_new_tokens: 8,
                    stop_on_eos: false,
                    ..Default::default()
                },
            },
            nxrt_engine::ToolCallPolicy::Disabled,
            None,
            crate::driver::GenerationDelivery::Streaming,
            None,
        )
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(10), reached_rx)
        .await
        .unwrap()
        .unwrap();
    state.registry.unload("detached-native").unwrap();
    drop(model);
    assert!(weak.upgrade().is_none());
    let witness = state.registry.inner.read().unwrap().retired[0].clone();
    assert!(witness.is_detached());
    assert!(!witness.is_complete());
    assert!(state.registry.begin_shutdown().unwrap().is_empty());
    let registry = state.registry.clone();
    let completion = registry.finish_shutdown_retired();
    tokio::pin!(completion);
    let pending = std::future::poll_fn(|context| {
        std::task::Poll::Ready(std::future::Future::poll(completion.as_mut(), context).is_pending())
    })
    .await;
    assert!(pending, "live Native engine cannot be treated as completed");
    drop(release);
    tokio::time::timeout(std::time::Duration::from_secs(10), completion)
        .await
        .unwrap()
        .unwrap();
    assert!(witness.is_complete());
    drop(generation); // Original event consumer stayed alive throughout cancellation/exit.
}
