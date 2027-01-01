use super::*;
fn load_test_tokenizer() -> Arc<Tokenizer> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/tokenizer.json");
    Arc::new(Tokenizer::from_file(&path).expect("load tiny-llm tokenizer"))
}

fn sized_stub(id: &str, tokenizer: Arc<Tokenizer>, ts: u64, bytes: u64) -> Arc<ModelHandle> {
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
        last_request_at: AtomicU64::new(ts),
        pinned: AtomicBool::new(false),
        resident_bytes: AtomicU64::new(bytes),
        active_requests: AtomicUsize::new(0),
        warmed: AtomicBool::new(false),
        warmup_lock: std::sync::Mutex::new(()),
        prepared_model: None,
    })
}

#[test]
fn byte_budget_evicts_lru_and_spares_pinned_and_in_flight_models() {
    let tok = load_test_tokenizer();
    let registry = ModelRegistry::new_for_test();
    let a = sized_stub("a", Arc::clone(&tok), 100, 1_000); // default
    let b = sized_stub("b", Arc::clone(&tok), 200, 1_000); // oldest non-default -> pinned
    let c = sized_stub("c", Arc::clone(&tok), 300, 1_000); // middle -> in-flight lease
    let d = sized_stub("d", Arc::clone(&tok), 400, 1_000); // newest -> evictable!

    b.set_pinned(true);
    registry.insert_for_test(a);
    registry.insert_for_test(b);
    let c_lease = c.acquire_lease();
    registry.insert_for_test(c);
    registry.insert_for_test(d);

    // Budget is 3_500 B, incoming model is 500 B -> need to free 1_000 B.
    // 'b' is pinned, 'c' is in-flight, 'a' is default -> must evict 'd'!
    let evicted = registry
        .enforce_memory_eviction_for_test(3_500, 500, "incoming")
        .expect("should evict idle unpinned 'd'");
    assert_eq!(evicted, 1);
    let mut ids = registry.ids().unwrap();
    ids.sort();
    assert_eq!(ids, vec!["a", "b", "c"]);

    let oversized = registry
        .enforce_memory_eviction_for_test(3_500, 3_501, "oversized")
        .expect_err("the incoming source alone cannot fit");
    let message = oversized.to_string();
    assert!(message.contains("alone exceeds"), "{message}");
    assert!(message.contains("select a smaller model"), "{message}");
    assert_eq!(registry.ids().unwrap().len(), 3);

    // Atomic two-phase guarantee: an impossible 503 request (incoming 2_600 B
    // against 3_500 B budget while 'b' pinned + 'c' in-flight = 2_000 B)
    // MUST reject WITHOUT evicting idle unpinned 'a'!
    let err_atomic = registry
        .enforce_memory_eviction_for_test(3_500, 2_600, "too-big")
        .expect_err("cannot fit 2_600 B alongside 2_000 B of pinned/in-flight models");
    assert!(err_atomic.to_string().contains("too-big"));
    let mut ids_untouched = registry.ids().unwrap();
    ids_untouched.sort();
    assert_eq!(
        ids_untouched,
        vec!["a", "b", "c"],
        "a rejected 503 must not evict healthy idle models"
    );

    // Now pin 'a' too; all 3 loaded models (3_000 B) are pinned or leased!
    registry.set_pinned("a", true).unwrap();
    let err = registry
        .enforce_memory_eviction_for_test(3_500, 1_000, "incoming-large")
        .expect_err("all remaining models are pinned or leased");
    let msg = err.to_string();
    assert!(msg.contains("incoming-large"), "{msg}");
    assert!(msg.contains("pinned"), "{msg}");
    assert!(msg.contains("in-flight"), "{msg}");

    // Dropping c's in-flight lease makes 'c' evictable again!
    drop(c_lease);
    let evicted_after = registry
        .enforce_memory_eviction_for_test(3_500, 1_000, "incoming-large")
        .expect("dropping lease frees 'c' for eviction");
    assert_eq!(evicted_after, 1);
    let mut ids_after = registry.ids().unwrap();
    ids_after.sort();
    assert_eq!(ids_after, vec!["a", "b"]);
}

#[test]
fn contended_second_victim_leaves_first_pool_open() {
    let tokenizer = load_test_tokenizer();
    let registry = ModelRegistry::new_for_test();
    let default = sized_stub("default", Arc::clone(&tokenizer), 100, 500);
    let other = sized_stub("other", tokenizer, 200, 500);
    let last = default.engine.workers.clone();
    let first = other.engine.workers.clone();
    registry.insert_for_test(default);
    registry.insert_for_test(other);

    // Non-default goes first. Race a reservation at the final gate.
    let held = last.hold_idle().unwrap();
    let err = registry
        .enforce_memory_eviction_for_test(1000, 1000, "incoming")
        .unwrap_err();
    assert!(matches!(err.downcast_ref::<ModelEvictionBlocked>(),
            Some(ModelEvictionBlocked::Busy { victim, .. }) if victim == "default"));
    assert_eq!(registry.ids().unwrap().len(), 2);
    drop(
        first
            .reserve_session_on(crate::worker::WorkerId::PRIMARY)
            .unwrap(),
    );
    drop(held);
    assert_eq!(
        registry
            .enforce_memory_eviction_for_test(1000, 1000, "incoming")
            .unwrap(),
        2
    );
}

#[test]
fn pin_and_unpin_admin_override_controls_eviction() {
    let tok = load_test_tokenizer();
    let registry = ModelRegistry::new_for_test();
    registry.insert_for_test(sized_stub("default", Arc::clone(&tok), 100, 500));
    registry.insert_for_test(sized_stub("older", Arc::clone(&tok), 200, 500));
    registry.insert_for_test(sized_stub("newer", Arc::clone(&tok), 300, 500));

    // Pin "older", then enforce max_loaded = 2 -> must evict "newer" instead of "older".
    assert!(registry.set_pinned("older", true).unwrap());
    registry.enforce_eviction_for_test(Some(2), "default");
    let mut ids = registry.ids().unwrap();
    ids.sort();
    assert_eq!(ids, vec!["default", "older"]);

    // Unpin "older" -> now "older" can be evicted when cap drops to 1.
    assert!(!registry.set_pinned("older", false).unwrap());
    registry.enforce_eviction_for_test(Some(1), "default");
    assert_eq!(registry.ids().unwrap(), vec!["default"]);
}

#[tokio::test]
async fn live_reload_keeps_unchanged_hot_and_drains_removed_or_updated() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut config = ServerConfig::default();
    config.engine_config.decode_backend = nxrt_engine::EngineDecodeBackend::Native;

    let initial_specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "keep-hot".into(),
            path: model_dir.clone().into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "remove-me".into(),
            path: model_dir.clone().into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
    ];
    let registry = ModelRegistry::from_sources(&initial_specs, Vec::new(), config).unwrap();
    let before_hot = registry.lookup_loaded("keep-hot").unwrap().unwrap();
    let removed_worker = {
        let h = registry.lookup_loaded("remove-me").unwrap().unwrap();
        Arc::clone(h.engine.workers.primary())
    };
    assert!(!before_hot.is_pinned());
    assert!(removed_worker.is_running());

    // Reload: keep-hot stays at same path (pinned flipped to true), remove-me dropped, new-model added.
    let reloaded_specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "keep-hot".into(),
            path: model_dir.clone().into(),
            eager: true,
            warmup: false,
            pinned: true,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "added-eager".into(),
            path: model_dir.into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
    ];
    let report = registry.reload_specs(reloaded_specs).await.unwrap();
    assert_eq!(report.unchanged, vec!["keep-hot"]);
    assert_eq!(report.removed, vec!["remove-me"]);
    assert_eq!(report.added, vec!["added-eager"]);
    assert_eq!(report.loaded, vec!["added-eager"]);
    assert!(
        report.failed.is_empty(),
        "unexpected reload failures: {:?}",
        report.failed
    );

    // Unchanged model MUST retain exact same Arc handle (zero downtime) and pick up pinned=true!
    let after_hot = registry.lookup_loaded("keep-hot").unwrap().unwrap();
    assert!(
        Arc::ptr_eq(&before_hot, &after_hot),
        "unchanged model must remain hot across live reload"
    );
    assert!(after_hot.is_pinned(), "in-place pinned change must apply");
    assert!(
        removed_worker.is_joined(),
        "removed model worker must be gracefully drained and joined"
    );
    assert!(registry.lookup_loaded("remove-me").unwrap().is_none());
    assert!(registry.lookup_loaded("added-eager").unwrap().is_some());
}
