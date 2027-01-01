use std::{path::PathBuf, sync::Arc};

use super::*;
use crate::driver::EngineDriver;

#[tokio::test]
async fn lazy_resolution_is_exact_and_reuses_the_default() {
    let empty = ModelRegistry::new_for_test();
    assert!(matches!(
        empty.resolve_or_load("").await,
        Err(ModelResolutionError::NoDefault)
    ));
    let spec = ModelSpec {
        id: "default".into(),
        path: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm")
            .into(),
        eager: false,
        warmup: false,
        pinned: false,
        package_variant: None,
        preset: None,
    };
    let registry =
        ModelRegistry::from_sources(&[spec], Vec::new(), ServerConfig::default()).unwrap();
    assert!(
        matches!(registry.resolve_or_load("other").await,Err(ModelResolutionError::Unknown(id)) if id=="other")
    );
    let handle = registry.resolve_or_load(" ").await.unwrap();
    assert!(Arc::ptr_eq(
        &handle,
        &registry.resolve_or_load("default").await.unwrap()
    ));
    let lease = handle.acquire_lease();
    assert_eq!(handle.active_request_count(), 1);
    drop(lease);
    assert_eq!(handle.active_request_count(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_workers_and_models_share_preload_host_disk_books_but_servers_are_isolated() {
    use nxrt_memory_api::{MemoryRole, Tier};
    let package = crate::tests::external_weight_mtp_worker_fixture();
    let path = package.path().to_path_buf();
    let make_config = || {
        let mut config = ServerConfig {
            parallel: crate::ParallelWorkerCount::new(2).unwrap(),
            engine_config: crate::tests::explicit_native_mtp_worker_config(&path),
            ..Default::default()
        };
        config.engine_config.limits.host_ram_limit =
            nxrt_engine::ResourceLimit::Bytes(32 * 1024 * 1024);
        config.engine_config.limits.disk_spill_limit =
            Some(nxrt_engine::ResourceLimit::Bytes(1024 * 1024));
        config
    };
    let spec = |id: &str| ModelSpec {
        preset: None,
        id: id.into(),
        path: path.clone().into(),
        package_variant: None,
        eager: false,
        warmup: false,
        pinned: false,
    };
    let registry =
        ModelRegistry::from_sources(&[spec("alpha"), spec("beta")], Vec::new(), make_config())
            .unwrap();
    // The authority exists before any planning/model payload is opened.
    let canonical = registry
        .authority_provider
        .host_authority(32 * 1024 * 1024, 1024 * 1024)
        .unwrap();
    let manager = registry.authority_provider.allocation_registry();
    let alpha = registry.load("alpha").await.unwrap();
    let a = alpha.engine.memory_accounting.as_ref().unwrap().clone();
    assert_eq!(alpha.engine.native_slots.len(), 2);
    assert!(alpha.engine.native_slots.iter().all(Option::is_some));
    assert_eq!(a.host_authority_id(), canonical.host_authority_id());
    assert_eq!(a.disk_authority_id(), canonical.disk_authority_id());
    let weights = |manager: &nxrt_memory_governor::AllocationRegistry| {
        manager
            .snapshot()
            .unwrap()
            .external_capacities
            .iter()
            .filter(|allocation| {
                allocation.tier == Tier::Host && allocation.role == MemoryRole::Weights
            })
            .map(|allocation| allocation.bytes)
            .sum::<u64>()
    };
    let two_weights = weights(&manager);
    assert!(
        two_weights > 0,
        "two Native MTP owners must load real governed CPU weights"
    );
    let beta = registry.load("beta").await.unwrap();
    let b = beta.engine.memory_accounting.as_ref().unwrap().clone();
    assert_eq!(b.host_authority_id(), a.host_authority_id());
    assert_eq!(b.disk_authority_id(), a.disk_authority_id());
    assert_eq!(
        weights(&manager),
        two_weights.checked_mul(2).unwrap(),
        "four independently loaded CPU owners must charge the actual managed weight copies"
    );
    let snapshot = manager.snapshot().unwrap();
    assert!(
        snapshot
            .allocations
            .iter()
            .filter(|allocation| allocation.tier == Tier::Host)
            .all(|allocation| allocation.memory_authority == Some(canonical.host_authority_id())),
        "Native planning, weights and runtime backing must use the original Host books"
    );
    for external in snapshot
        .external_capacities
        .iter()
        .filter(|allocation| allocation.tier == Tier::Host)
    {
        let authority = snapshot
            .authority_snapshots
            .iter()
            .find(|authority| authority.authority == external.authority)
            .unwrap();
        assert_eq!(
            authority.memory_authority,
            Some(canonical.host_authority_id())
        );
    }
    let both = a.host_snapshot().used;
    assert_eq!(both, b.host_snapshot().used);
    let mut plan_holders = Vec::new();
    for handle in [&alpha, &beta] {
        for worker in 0..handle.engine.worker_statuses().len() {
            let (reply, received) = tokio::sync::oneshot::channel();
            handle
                .engine
                .workers
                .sender_for(crate::worker::WorkerId::new(worker))
                .unwrap()
                .send(crate::driver::DriverCommand::MemoryPlanHoldings(reply))
                .await
                .unwrap();
            plan_holders.extend(
                received
                    .await
                    .unwrap()
                    .into_iter()
                    .filter(|(_, tier, _)| *tier == Tier::Host),
            );
        }
    }
    // load.rs reserves the full declared Native context up front; this is
    // future KV capacity, not currently materialized process backing.
    assert_eq!(plan_holders.len(), 4);
    assert!(
        plan_holders.iter().all(
            |(holder, tier, bytes)| *holder == "native decode KV tensors"
                && *tier == Tier::Host
                && *bytes > 0
        ),
        "unexpected non-process Host charge: {plan_holders:?}"
    );
    let kv_capacity = plan_holders
        .iter()
        .try_fold(0_u64, |sum, (_, _, bytes)| sum.checked_add(*bytes))
        .unwrap();
    assert_eq!(
        both,
        manager
            .process_used(Tier::Host)
            .checked_add(kv_capacity)
            .unwrap(),
        "canonical Host includes exactly actual process-owned payload plus each real owner's declared full-context KV reservation"
    );
    assert_eq!(
        registry
            .aggregate_resource_snapshot()
            .await
            .unwrap()
            .unwrap()
            .host_ram
            .used,
        both,
        "shared Host books must be read once, not summed once per model/worker"
    );
    let independent =
        ModelRegistry::from_sources(&[spec("gamma")], Vec::new(), make_config()).unwrap();
    let gamma = independent.load("gamma").await.unwrap();
    let c = gamma.engine.memory_accounting.as_ref().unwrap().clone();
    assert_ne!(a.host_authority_id(), c.host_authority_id());
    assert_ne!(a.disk_authority_id(), c.disk_authority_id());
    assert!(c.host_snapshot().used > 0);
    drop(gamma);
    let retiring = independent.clone();
    tokio::task::spawn_blocking(move || retiring.unload("gamma"))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(c.host_snapshot().used, 0);
    assert_eq!(
        a.host_snapshot().used,
        both,
        "another server cannot release this server's owners"
    );
    drop(alpha);
    let retiring = registry.clone();
    tokio::task::spawn_blocking(move || retiring.unload("alpha"))
        .await
        .unwrap()
        .unwrap();
    assert!(b.host_snapshot().used > 0 && b.host_snapshot().used < both);
    drop(beta);
    let retiring = registry.clone();
    tokio::task::spawn_blocking(move || retiring.unload("beta"))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(a.host_snapshot().used, 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}
const ID: &str = "lifecycle-native";
#[test]
fn loading_attempt_cleanup_matches_original_control_and_snapshot_is_observer_free() {
    let registry = ModelRegistry::new_for_test();
    registry.write().unwrap().available.insert(
        ID.into(),
        Registration::Configured(ModelSpec {
            id: ID.into(),
            path: PathBuf::from("not-opened-authority-test").into(),
            eager: false,
            warmup: false,
            preset: None,
            package_variant: None,
            pinned: false,
        }),
    );
    let old = nxrt_engine::ModelLoadControl::uncancelled();
    registry
        .write()
        .unwrap()
        .available
        .begin_load(ID, old.clone())
        .unwrap();
    let attempt = LoadAttemptGuard {
        inner: registry.inner.clone(),
        id: ID.into(),
        control: old.clone(),
        published: false,
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let replacement =
        nxrt_engine::ModelLoadControl::uncancelled().with_phase_observer(Arc::new(move |_| {
            observed.fetch_add(1, Ordering::SeqCst);
        }));
    registry
        .write()
        .unwrap()
        .available
        .begin_load(ID, replacement.clone())
        .unwrap();
    drop(attempt);
    assert!(old.is_cancelled());
    assert!(!replacement.is_cancelled());
    assert_eq!(registry.lifecycle(ID).unwrap(), ModelLifecycle::Loading);
    assert_eq!(
        registry.statuses().unwrap()[0].lifecycle,
        ModelLifecycle::Loading
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "status observation must not invoke construction checkpoints"
    );
    assert_eq!(
        registry.unload(ID).unwrap(),
        UnloadOutcome::CancelledPreparing
    );
    assert_eq!(registry.lifecycle(ID).unwrap(), ModelLifecycle::Unloaded);
    assert!(replacement.is_cancelled());
    assert!(registry.contains_available(ID).unwrap());
    assert!(registry.unload(ID).is_err());
}

async fn cached_fixture() -> (
    tempfile::TempDir,
    crate::model_cache::ModelCache,
    Arc<crate::model_cache::PublishedPackage>,
    tokio::task::JoinHandle<()>,
) {
    let root = tempfile::tempdir().unwrap();
    let (cache, _, _) = crate::model_cache::ModelCache::open(
        root.path(),
        crate::model_cache::CacheLimits {
            bytes: 4 * 1024 * 1024,
            files: 32,
            models: 2,
        },
    )
    .unwrap();
    let (client, task) =
        crate::model_hub::fixtures::hub(crate::model_hub::fixtures::Transfer::Valid).await;
    let plan = client
        .plan(
            crate::model_hub::HubModel::new("owner/package".into(), "main".into()).unwrap(),
            cache.hub_limits(),
        )
        .await
        .unwrap();
    let package = crate::model_cache::tests::complete(&cache, &client, plan).await;
    (root, cache, package, task)
}
#[tokio::test]
async fn cached_models_stop_their_workers_before_deleting_their_files() {
    let (_root, cache, package, task) = cached_fixture().await;
    let path = package
        .executable_spec()
        .expect("executable package fixture")
        .path;
    let registry = ModelRegistry::new_for_test();
    registry.register_cached(package, None).await.unwrap();
    let handle = registry.load("owner/package").await.unwrap();
    registry
        .remove_cached(cache, "owner/package".into())
        .await
        .unwrap();
    assert!(
        handle
            .engine
            .workers
            .sender_for(crate::worker::WorkerId::PRIMARY)
            .is_err()
    );
    assert!(
        handle
            .engine
            .workers
            .worker(crate::worker::WorkerId::PRIMARY)
            .unwrap()
            .is_joined()
    );
    drop(handle);
    assert!(!path.exists());
    assert!(!registry.contains_available("owner/package").unwrap());
    assert!(registry.default_id().unwrap().is_none());
    task.abort();
}
#[tokio::test]
async fn cached_model_delete_failure_restores_the_available_registration() {
    let (_root, cache, package, task) = cached_fixture().await;
    let other = tempfile::tempdir().unwrap();
    let (wrong_cache, _, _) = crate::model_cache::ModelCache::open(
        other.path(),
        crate::model_cache::CacheLimits {
            bytes: 4 * 1024 * 1024,
            files: 32,
            models: 2,
        },
    )
    .unwrap();
    let registry = ModelRegistry::new_for_test();
    registry.register_cached(package, None).await.unwrap();
    let error = registry
        .remove_cached(wrong_cache, "owner/package".into())
        .await
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("different cache"),
        "{error:#}"
    );
    assert!(registry.contains_available("owner/package").unwrap());
    let handle = registry.load("owner/package").await.unwrap();
    drop(handle);
    registry
        .remove_cached(cache, "owner/package".into())
        .await
        .unwrap();
    task.abort();
}
#[tokio::test]
async fn cached_model_delete_never_removes_operator_configured_paths() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("operator-data"), "keep").unwrap();
    let registry = ModelRegistry::from_sources(
        &[ModelSpec {
            preset: None,
            package_variant: None,
            id: "configured".into(),
            path: root.path().into(),
            eager: false,
            warmup: false,
            pinned: false,
        }],
        Vec::new(),
        ServerConfig::default(),
    )
    .unwrap();
    let cache_root = tempfile::tempdir().unwrap();
    let (cache, _, _) = crate::model_cache::ModelCache::open(
        cache_root.path(),
        crate::model_cache::CacheLimits {
            bytes: 4 * 1024 * 1024,
            files: 32,
            models: 2,
        },
    )
    .unwrap();
    let error = registry
        .remove_cached(cache, "configured".into())
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("operator-configured"),
        "{error:#}"
    );
    assert!(registry.contains_available("configured").unwrap());
    assert_eq!(
        std::fs::read_to_string(root.path().join("operator-data")).unwrap(),
        "keep"
    );
}

#[test]
fn repeated_remote_source_publication_preserves_active_load_but_replacement_cancels_it() {
    use crate::model_cache::gguf_execution_tests as fixture;
    let root = tempfile::tempdir().unwrap();
    let (cache, _, _) =
        crate::model_cache::ModelCache::open(root.path(), fixture::limits()).unwrap();
    let files = [("model.gguf", fixture::MODEL)];
    let package = fixture::publish(
        &cache,
        fixture::plan(&["model.gguf"], &[], &[], &files),
        &files,
    );
    let registry = ModelRegistry::new_for_test();
    let id = "remote-publication";
    registry
        .register_remote_preset(
            id.into(),
            package.request().clone(),
            Default::default(),
            false,
        )
        .unwrap();
    let source = match registry.registration_for(id).unwrap().unwrap() {
        Registration::RemotePreset { source, .. } => source,
        _ => panic!("remote declaration was replaced"),
    };
    registry
        .publish_remote_preset_source(id, &source, Arc::clone(&package))
        .unwrap();
    let control = nxrt_engine::ModelLoadControl::uncancelled();
    registry
        .write()
        .unwrap()
        .available
        .begin_load(id, control.clone())
        .unwrap();
    registry
        .publish_remote_preset_source(id, &source, Arc::clone(&package))
        .unwrap();
    control
        .check(nxrt_engine::ModelLoadPhase::LoadSession)
        .unwrap();
    assert!(
        registry
            .read()
            .unwrap()
            .available
            .loading
            .get(id)
            .unwrap()
            .is_same_load(&control)
    );
    assert!(Arc::ptr_eq(
        &registry
            .registration_for(id)
            .unwrap()
            .unwrap()
            .package()
            .unwrap(),
        &package
    ));
    registry.write().unwrap().available.insert(
        id.into(),
        Registration::Configured(ModelSpec {
            preset: None,
            package_variant: None,
            id: id.into(),
            path: PathBuf::from("replacement-source").into(),
            eager: false,
            warmup: false,
            pinned: false,
        }),
    );
    assert!(
        control
            .check(nxrt_engine::ModelLoadPhase::LoadSession)
            .is_err()
    );
    let replacement_control = nxrt_engine::ModelLoadControl::uncancelled();
    registry
        .write()
        .unwrap()
        .available
        .begin_load(id, replacement_control.clone())
        .unwrap();
    let error = registry
        .publish_remote_preset_source(id, &source, package)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("changed while its download completed"),
        "{error:#}"
    );
    replacement_control
        .check(nxrt_engine::ModelLoadPhase::LoadSession)
        .unwrap();
    assert!(matches!(
        registry.registration_for(id).unwrap(),
        Some(Registration::Configured(_))
    ));
}

#[tokio::test]
async fn lazy_load_rechecks_registration_after_waiting_for_its_guard() {
    let registry = ModelRegistry::new_for_test();
    registry.write().unwrap().available.insert(
        "removed".into(),
        Registration::Configured(ModelSpec {
            preset: None,
            package_variant: None,
            id: "removed".into(),
            path: PathBuf::from("must-not-be-opened").into(),
            eager: false,
            warmup: false,
            pinned: false,
        }),
    );
    let guard = registry.load_guard("removed").await;
    let held = guard.lock().await;
    let mut load = Box::pin(registry.load("removed"));
    std::future::poll_fn(|cx| {
        assert!(std::future::Future::poll(load.as_mut(), cx).is_pending());
        std::task::Poll::Ready(())
    })
    .await;
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while Arc::strong_count(&guard) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("supervised load must reach the held per-id guard before removal");
    registry.write().unwrap().available.remove("removed");
    drop(held);
    let error = load
        .await
        .err()
        .expect("removed registration must fail before opening its old path");
    assert!(
        error.to_string().contains("removed while waiting"),
        "{error:#}"
    );
}

/// Build a minimal `ModelHandle` stub backed by the tiny-llm tokenizer fixture.
/// The stub has a dead command channel (no engine thread); it is only used to
/// exercise registry ordering / eviction — never for actual generation.
fn stub_handle(id: &str, tokenizer: Arc<Tokenizer>) -> Arc<ModelHandle> {
    stub_handle_at(id, tokenizer, now_millis())
}

fn stub_handle_at(id: &str, tokenizer: Arc<Tokenizer>, last_request_at: u64) -> Arc<ModelHandle> {
    Arc::new(ModelHandle {
        output_constraint: None,
        id: id.to_string(),
        model_path: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm")
            .into(),
        engine: EngineDriver::detached_registry_stub(),
        tokenizer,
        chat_template: None,
        tool_protocol: None,
        tool_protocol_metadata_path: None,
        model_max_context: None,
        generation_policy: None,
        fim_config: None,
        multimodal: None,
        speech: None,
        image_pipeline: None,
        world_model: None,
        response_template: None,
        last_request_at: AtomicU64::new(last_request_at),
        pinned: AtomicBool::new(false),
        resident_bytes: AtomicU64::new(0),
        active_requests: AtomicUsize::new(0),
        warmed: AtomicBool::new(false),
        warmup_lock: std::sync::Mutex::new(()),
        prepared_model: None,
    })
}

#[test]
fn registry_does_not_infer_speech_capability_from_adapter_files_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
            dir.path().join("inference_metadata.yaml"),
            "pipeline:\n  workflow:\n    components:\n      prompt:\n        contract:\n          id: onnx-genai.text-assembly\n        implementation:\n          artifact: speech_processor.json\n",
        )
        .expect("metadata");
    std::fs::write(
        dir.path().join("speech_processor.json"),
        r#"{"max_input_tokens":1,"max_output_units":1,"segments":[{"literal":"x"}]}"#,
    )
    .expect("processor");

    let handle = ModelHandle::new(ModelHandleParts {
        id: "adapter-only".to_string(),
        model_path: dir.path().into(),
        estimated_source_bytes: 0,
        engine: EngineDriver::detached_registry_stub(),
        tokenizer: load_tokenizer(),
        chat_template: None,
        response_template: None,
        tool_protocol: None,
        tool_protocol_metadata_path: None,
        model_max_context: None,
        generation_policy: None,
        fim_config: None,
        multimodal: None,
        speech: None,
        image_pipeline: None,
        world_model: None,
    });

    assert!(
        handle.speech.is_none(),
        "registry must require the loader's compatible audio-output decision"
    );
}

fn load_tokenizer() -> Arc<Tokenizer> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/tokenizer.json");
    Arc::new(Tokenizer::from_file(&path).expect("load test tokenizer"))
}

#[test]
fn registry_insertion_order_is_deterministic() {
    let tokenizer = load_tokenizer();
    let ids = ["gamma", "alpha", "delta", "beta", "epsilon"];

    let registry = ModelRegistry::new_for_test();
    for id in &ids {
        registry.insert_for_test(stub_handle(id, Arc::clone(&tokenizer)));
    }

    let resolved = registry
        .resolve("")
        .expect("registry lock must be available")
        .expect("resolve empty should succeed");
    assert_eq!(resolved.id, "gamma");
    assert_eq!(registry.default_id().unwrap().as_deref(), Some("gamma"));
    assert_eq!(registry.ids().unwrap(), ids);
}

#[tokio::test]
async fn production_load_path_shares_device_authority_and_metrics_ledger() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "first".to_string(),
            path: model_dir.clone().into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "second".to_string(),
            path: model_dir.into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
    ];
    let registry =
        ModelRegistry::from_sources(&specs, Vec::new(), ServerConfig::default()).unwrap();
    let first = registry.resolve("first").unwrap().unwrap();
    let second = registry.resolve("second").unwrap().unwrap();
    let first_accounting = first.engine.memory_accounting.as_ref().unwrap().clone();
    let second_accounting = second.engine.memory_accounting.as_ref().unwrap().clone();

    assert_eq!(
        first_accounting.device_authority_id(),
        second_accounting.device_authority_id()
    );
    let aggregate_used = first_accounting.device_snapshot().used;
    assert!(aggregate_used > 0);
    assert_eq!(
        first.engine.resource_snapshot().await.unwrap().vram.used,
        aggregate_used
    );
    assert_eq!(
        second.engine.resource_snapshot().await.unwrap().vram.used,
        aggregate_used
    );

    drop(first);
    registry.unload("first").unwrap();
    for _ in 0..100 {
        if first_accounting.device_snapshot().used < aggregate_used {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(first_accounting.device_snapshot().used < aggregate_used);
    assert!(first_accounting.device_snapshot().used > 0);
    assert_eq!(
        second.engine.resource_snapshot().await.unwrap().vram.used,
        first_accounting.device_snapshot().used
    );
    let metrics_snapshot = registry
        .aggregate_resource_snapshot()
        .await
        .unwrap()
        .unwrap();
    let live_device = first_accounting.device_snapshot();
    assert_eq!(metrics_snapshot.vram.used, live_device.used);
    assert_eq!(metrics_snapshot.vram.limit, live_device.limit);
    assert_eq!(metrics_snapshot.vram.headroom, live_device.headroom);
}

#[tokio::test]
async fn runtime_limit_update_applies_to_future_lazy_loads() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "eager".to_string(),
            path: model_dir.clone().into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "lazy".to_string(),
            path: model_dir.into(),
            eager: false,
            warmup: false,
            pinned: false,
        },
    ];
    let mut config = ServerConfig::default();
    config.engine_config.allow_runtime_override = true;
    let registry = ModelRegistry::from_sources(&specs, Vec::new(), config).unwrap();
    let new_limit = nxrt_engine::ResourceLimit::Bytes(7 << 30);
    let snapshot = registry.set_vram_limit(new_limit).await.unwrap().unwrap();
    let effective_limit = snapshot.vram.limit;

    let lazy = registry.load("lazy").await.unwrap();
    assert_eq!(
        lazy.engine.resource_snapshot().await.unwrap().vram.limit,
        effective_limit
    );
    assert_eq!(
        registry.authority_provider.configured_limit().unwrap(),
        new_limit
    );
}

#[tokio::test]
async fn failed_runtime_shrink_preserves_policy_and_ledger_limit() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![ModelSpec {
        preset: None,
        package_variant: None,
        id: "model".to_string(),
        path: model_dir.into(),
        eager: true,
        warmup: false,
        pinned: false,
    }];
    let mut config = ServerConfig::default();
    config.engine_config.allow_runtime_override = true;
    let registry = ModelRegistry::from_sources(&specs, Vec::new(), config).unwrap();
    let old_policy = registry.authority_provider.configured_limit().unwrap();
    let handle = registry.resolve("model").unwrap().unwrap();
    let before = handle.engine.resource_snapshot().await.unwrap();

    let error = registry
        .set_vram_limit(nxrt_engine::ResourceLimit::Bytes(1))
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("cannot satisfy lowered resource limit"),
        "expected a limit-rejection error, got: {error}"
    );
    let after = handle.engine.resource_snapshot().await.unwrap();
    assert_eq!(after.vram.limit, before.vram.limit);
    assert_eq!(after.vram.used, before.vram.used);
    assert_eq!(
        registry.authority_provider.configured_limit().unwrap(),
        old_policy
    );
}

#[tokio::test]
async fn runtime_limit_update_with_no_loaded_models_applies_to_future_load() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "eager".to_string(),
            path: model_dir.clone().into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "lazy".to_string(),
            path: model_dir.into(),
            eager: false,
            warmup: false,
            pinned: false,
        },
    ];
    let mut config = ServerConfig::default();
    config.engine_config.allow_runtime_override = true;
    let registry = ModelRegistry::from_sources(&specs, Vec::new(), config).unwrap();
    registry.unload("eager").unwrap();
    let new_limit = nxrt_engine::ResourceLimit::Bytes(7 << 30);

    assert!(registry.set_vram_limit(new_limit).await.unwrap().is_none());
    assert_eq!(
        registry.authority_provider.configured_limit().unwrap(),
        new_limit
    );
    let lazy = registry.load("lazy").await.unwrap();
    assert_eq!(
        lazy.engine.resource_snapshot().await.unwrap().vram.limit,
        7 << 30
    );
}

#[test]
fn registry_reinsert_does_not_duplicate_order() {
    let tokenizer = load_tokenizer();
    let registry = ModelRegistry::new_for_test();
    registry.insert_for_test(stub_handle("x", Arc::clone(&tokenizer)));
    registry.insert_for_test(stub_handle("x", Arc::clone(&tokenizer)));
    registry.insert_for_test(stub_handle("y", Arc::clone(&tokenizer)));

    assert_eq!(registry.ids().unwrap(), vec!["x", "y"]);
    assert_eq!(registry.default_id().unwrap().as_deref(), Some("x"));
}

/// Eviction must remove the least-recently-used **non-default** model first.
#[test]
fn eviction_picks_least_recently_used_non_default() {
    let tokenizer = load_tokenizer();
    let registry = ModelRegistry::new_for_test();
    // default = "a" (oldest timestamp), "b" newest, "c" middle.
    registry.insert_for_test(stub_handle_at("a", Arc::clone(&tokenizer), 100));
    registry.insert_for_test(stub_handle_at("b", Arc::clone(&tokenizer), 300));
    registry.insert_for_test(stub_handle_at("c", Arc::clone(&tokenizer), 200));

    // Cap at 2 while "loading" b; the LRU non-default ("c") must be evicted,
    // even though the default "a" has an older timestamp.
    registry.enforce_eviction_for_test(Some(2), "b");

    let mut ids = registry.ids().unwrap();
    ids.sort();
    assert_eq!(ids, vec!["a", "b"], "LRU non-default 'c' should be evicted");
}

/// Eviction must never drop below one model and only evicts the default as a
/// last resort.
#[test]
fn eviction_never_evicts_below_one_and_spares_default() {
    let tokenizer = load_tokenizer();
    let registry = ModelRegistry::new_for_test();
    registry.insert_for_test(stub_handle_at("a", Arc::clone(&tokenizer), 100)); // default
    registry.insert_for_test(stub_handle_at("b", Arc::clone(&tokenizer), 300));

    // Cap at 1 while loading "b": the only evictable candidate is default "a".
    registry.enforce_eviction_for_test(Some(1), "b");
    assert_eq!(
        registry.ids().unwrap(),
        vec!["b"],
        "default evicted as last resort"
    );
}

#[test]
fn unload_removes_from_models_but_reports_missing_when_absent() {
    let tokenizer = load_tokenizer();
    let registry = ModelRegistry::new_for_test();
    registry.insert_for_test(stub_handle("a", Arc::clone(&tokenizer)));
    registry.insert_for_test(stub_handle("b", Arc::clone(&tokenizer)));

    registry.unload("b").expect("unload loaded model");
    assert_eq!(registry.ids().unwrap(), vec!["a"]);
    // Unloading an id that is not loaded is an error (mapped to 404).
    assert!(registry.unload("b").is_err());
}

/// Unloading a real model stops its engine worker and waits for it, so the
/// engine is destroyed on its owner thread before the call returns.
#[tokio::test]
async fn unload_stops_and_joins_the_engine_worker() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![ModelSpec {
        preset: None,
        package_variant: None,
        id: "tiny".to_string(),
        path: model_dir.into(),
        eager: true,
        warmup: false,
        pinned: false,
    }];
    let registry =
        ModelRegistry::from_sources(&specs, Vec::new(), ServerConfig::default()).unwrap();
    // Keep the worker addressable without keeping the *handle* alive: the
    // registry must be the last owner for the unload to be able to join.
    let worker = {
        let handle = registry.resolve("tiny").unwrap().unwrap();
        Arc::clone(handle.engine.workers.primary())
    };
    assert!(worker.is_running());

    registry.unload("tiny").expect("unload loaded model");

    assert!(
        worker.is_joined(),
        "unload must join the engine worker before returning",
    );
    assert!(!worker.is_running());
    assert_eq!(registry.ids().unwrap(), Vec::<String>::new());
    // The spec stays available, so the model can be lazily reloaded.
    assert!(registry.contains_available("tiny").unwrap());
}

#[test]
fn dropping_the_last_registry_joins_the_engine_worker() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![ModelSpec {
        preset: None,
        package_variant: None,
        id: "tiny".to_string(),
        path: model_dir.into(),
        eager: true,
        warmup: false,
        pinned: false,
    }];
    let registry =
        ModelRegistry::from_sources(&specs, Vec::new(), ServerConfig::default()).unwrap();
    let worker = {
        let handle = registry.resolve("tiny").unwrap().unwrap();
        Arc::clone(handle.engine.workers.primary())
    };

    drop(registry);

    assert!(
        worker.is_joined(),
        "dropping the last registry must wait for engine teardown",
    );
    assert!(!worker.is_running());
}

/// An unload racing an in-flight request does not tear the engine out from
/// under it: the worker keeps running for whoever still holds the handle.
#[tokio::test]
async fn unload_leaves_an_in_flight_engine_running() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![ModelSpec {
        preset: None,
        package_variant: None,
        id: "tiny".to_string(),
        path: model_dir.into(),
        eager: true,
        warmup: false,
        pinned: false,
    }];
    let registry =
        ModelRegistry::from_sources(&specs, Vec::new(), ServerConfig::default()).unwrap();
    let in_flight = registry.resolve("tiny").unwrap().unwrap();

    registry.unload("tiny").expect("unload loaded model");

    let worker = in_flight.engine.workers.primary();
    assert!(!worker.is_joined());
    assert!(
        worker.is_running(),
        "an engine still serving a request must keep answering it",
    );
    assert!(in_flight.engine.open_session(None, None).await.is_ok());
}

#[test]
fn poisoned_lock_returns_an_error() {
    let registry = ModelRegistry::new_for_test();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = registry.inner.write().expect("new lock must be available");
        panic!("poison registry lock");
    }));

    assert_eq!(
        registry
            .resolve("")
            .err()
            .expect("poisoned lock must fail")
            .to_string(),
        "registry lock poisoned"
    );
}
