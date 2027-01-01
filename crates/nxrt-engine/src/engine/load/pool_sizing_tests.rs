use super::*;

#[cfg(feature = "native-cuda")]
fn cuda_plan(
    strategy: MemoryStrategy,
    total_weight_bytes: u64,
    resolved_device_budget_bytes: u64,
    application: MemoryPolicyApplication,
) -> MemoryStrategyPlan {
    let mut plan = MemoryStrategyPlan::unknown(total_weight_bytes, None, "CUDA policy test plan");
    plan.strategy = strategy;
    plan.inferred_strategy = strategy;
    plan.resolved_device_budget_bytes = Some(resolved_device_budget_bytes);
    plan.fits_resolved_device_budget = Some(total_weight_bytes <= resolved_device_budget_bytes);
    plan.application = application;
    plan
}

fn geometry(layers: usize) -> Vec<nxrt_kv::LayerTensorConfig> {
    (0..layers)
        .map(|_| nxrt_kv::LayerTensorConfig::new(8, 128))
        .collect()
}

fn tiny_llm_model_path() -> anyhow::Result<std::path::PathBuf> {
    Ok(Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/model.onnx.textproto")
        .canonicalize()?)
}

fn tiny_llm_io() -> anyhow::Result<nxrt_metadata::DecoderAbi> {
    let metadata_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/inference_metadata.yaml")
        .canonicalize()?;
    let metadata = nxrt_metadata::load_metadata(&metadata_path)?;
    metadata
        .decoder_io()
        .cloned()
        .context("tiny-llm fixture must declare a decode ABI")
}

fn profile_json(name: &str) -> anyhow::Result<serde_json::Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/profiles")
        .join(name);
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("failed to read profile {}", path.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("failed to parse profile {}", path.display()))
}

fn profile_u64(profile: &serde_json::Value, pointer: &str) -> anyhow::Result<u64> {
    profile
        .pointer(pointer)
        .and_then(serde_json::Value::as_u64)
        .with_context(|| format!("profile field {pointer} must be a u64"))
}

#[test]
fn native_f32_graph_keeps_its_width_while_default_ort_mirror_uses_half() -> anyhow::Result<()> {
    let model_path = tiny_llm_model_path()?;
    let io = tiny_llm_io()?;
    let config = EngineConfig::default();

    let environment = Environment::new("onnx-genai-engine-native-kv-geometry-test")
        .map_err(|e| anyhow::anyhow!("Failed to create ORT environment: {e}"))?;
    let session = Session::new(
        &environment,
        &model_path,
        nxrt_ort::SessionOptions::default(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load ORT fixture session: {e}"))?;
    let ort_kv_model = infer_kv_model_info(
        &session,
        Some(&io),
        config.page_size,
        config.kv_cache_dtype,
        None,
    )?
    .context("ORT fixture session should expose KV geometry")?;

    let native_graph_io = nxrt_model_io::graph_io_from_model_path(
        &model_path,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to read native fixture graph I/O metadata: {e}"))?;
    let native_kv_model = infer_kv_model_info(
        &native_graph_io,
        Some(&io),
        config.page_size,
        config.kv_cache_dtype,
        None,
    )?
    .context("native graph I/O should expose KV geometry")?;

    let ort_config = governor_kv_config(Some(&ort_kv_model), &config)?;
    let native_config = governor_native_kv_config(Some(&native_kv_model), &config)?;

    assert_eq!(
        native_config.page_size_bytes,
        ort_config.page_size_bytes.map(|bytes| bytes * 2)
    );
    assert_eq!(
        native_config.bytes_per_token(),
        ort_config.bytes_per_token().map(|bytes| bytes * 2)
    );
    assert_ne!(
        native_config.page_size_bytes,
        Some(config.page_size as u64),
        "KV page byte size must not be the token count"
    );
    assert!(
        native_config
            .bytes_per_token()
            .is_some_and(|bytes| bytes > 1),
        "KV bytes/token must come from real geometry, not the old 1 B/token fallback"
    );
    Ok(())
}

#[test]
fn committed_native_profiles_use_ort_kv_page_geometry() -> anyhow::Result<()> {
    for (ort_name, native_name) in [
        ("qwen2.5-0.5b-cpu.json", "qwen2.5-0.5b-native.json"),
        ("qwen2.5-0.5b-metal.json", "qwen2.5-0.5b-native-mlx.json"),
        ("qwen2.5-0.5b-f16-cpu.json", "qwen2.5-0.5b-f16-native.json"),
    ] {
        let ort = profile_json(ort_name)?;
        let native = profile_json(native_name)?;
        let native_page_bytes = profile_u64(&native, "/device_memory_breakdown/kv_page_bytes")?;
        let native_tokens = profile_u64(&native, "/kv_cache_max_tokens")?;

        assert_eq!(
            native_page_bytes,
            profile_u64(&ort, "/device_memory_breakdown/kv_page_bytes")?,
            "{native_name} must report the same KV page byte geometry as {ort_name}"
        );
        assert_eq!(
            profile_u64(&native, "/device_memory_breakdown/kv_pages")?,
            profile_u64(&ort, "/device_memory_breakdown/kv_pages")?,
            "{native_name} must report the same derived KV page count as {ort_name}"
        );
        assert_eq!(
            native_tokens,
            profile_u64(&ort, "/kv_cache_max_tokens")?,
            "{native_name} must report the same derived KV token budget as {ort_name}"
        );
        assert_ne!(
            native_page_bytes, 16,
            "{native_name} must not store a token count in kv_page_bytes"
        );
        assert!(
            native_page_bytes.div_ceil(16) > 1,
            "{native_name} must not imply 1 B/token admission"
        );
    }
    Ok(())
}

/// The pool must never be sized by a budget divided by the wrong page size.
///
/// `derived_budget.total_pages` divides the KV budget by the governor's
/// page byte size. If that byte size ever came from a token-count
/// placeholder, an 8 GiB device would resolve to ~483 million pages, and
/// because the table pre-creates one `Page` per slot, building that pool
/// exhausts the machine before any KV exists -- which is exactly how this
/// was found, as a CI runner dying with SIGTERM mid-test.
///
/// So the count has to come from the geometry the pages will really have,
/// and the resulting pool has to fit the budget it was derived from.
#[test]
fn pages_derived_from_a_budget_produce_a_pool_that_fits_that_budget() {
    let configs = geometry(32);
    let dtype = nxrt_kv::KvDType::F32;
    for budget in [
        64 * 1024 * 1024u64,
        1024 * 1024 * 1024,
        8 * 1024 * 1024 * 1024,
    ] {
        let pages = kv_pages_for_budget(budget, u64::MAX, 1 << 20, 16, dtype, &configs);
        let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
        let planned = nxrt_kv::PageTable::planned_pool_bytes(16, pages, &configs, Some(&quant));
        assert!(
            planned <= budget,
            "a {budget} byte budget produced {pages} pages needing {planned} bytes"
        );
        assert!(pages >= 1, "a usable budget produced a pool with no pages");
    }
}

/// A budget too small for even one page still yields a usable pool.
///
/// Returning zero pages would defer the failure to the first decode, which
/// would simply cache nothing and look like a mysterious slowdown.
#[test]
fn a_budget_below_one_page_still_yields_one_page() {
    assert_eq!(
        kv_pages_for_budget(1, u64::MAX, 65536, 16, nxrt_kv::KvDType::F32, &geometry(32)),
        1
    );
}

/// Without geometry the pool is bookkeeping only and takes a fixed bound.
#[test]
fn a_pool_without_geometry_is_bounded_rather_than_derived() {
    assert_eq!(
        kv_pages_for_budget(
            8 * 1024 * 1024 * 1024,
            u64::MAX,
            65536,
            16,
            nxrt_kv::KvDType::F32,
            &[]
        ),
        BOOKKEEPING_POOL_PAGES
    );
}
/// A large budget must not become a large eager allocation.
///
/// The page table materialises every page at construction, so sizing the
/// pool by the *ceiling* claims the whole KV budget before a token is
/// generated -- 8 GiB on an 8 GiB device. The budget is a limit, not a
/// target; the scheduler's working set is the target. This caught a second
/// bug after the first fix: engine tests went from ~2s to 872s because
/// every engine built a pool sized to the entire device.
#[test]
fn a_huge_budget_does_not_produce_a_huge_pool() {
    let configs = geometry(32);
    let dtype = nxrt_kv::KvDType::F32;
    let working_set = 65_536;
    let pages = kv_pages_for_budget(
        64 * 1024 * 1024 * 1024,
        u64::MAX,
        working_set,
        16,
        dtype,
        &configs,
    );

    assert_eq!(
        pages,
        working_set / 16,
        "the pool should hold the scheduler's working set, not the whole budget"
    );

    let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
    let planned = nxrt_kv::PageTable::planned_pool_bytes(16, pages, &configs, Some(&quant));
    assert!(
        planned < 64 * 1024 * 1024 * 1024,
        "a 64 GiB budget produced a {planned} byte pool"
    );
}

/// A budget smaller than the working set still caps the pool.
#[test]
fn the_budget_still_caps_a_working_set_that_does_not_fit() {
    let configs = geometry(32);
    let dtype = nxrt_kv::KvDType::F32;
    let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
    let per_page = nxrt_kv::PageTable::planned_pool_bytes(16, 1, &configs, Some(&quant));
    let budget = per_page * 4;

    let pages = kv_pages_for_budget(budget, u64::MAX, 1 << 20, 16, dtype, &configs);
    assert_eq!(pages, 4, "the budget must cap a working set it cannot hold");
}
/// Host RAM caps the pool even when the KV budget would allow more.
///
/// A page is a `Vec<f32>`, so a pool that fits the KV policy budget but not
/// physical host memory still cannot be allocated. Charging only the KV
/// budget would let a CPU deployment OOM while every counter reported
/// headroom.
#[test]
fn host_memory_caps_the_pool_even_when_the_kv_budget_would_allow_more() {
    let configs = geometry(32);
    let dtype = nxrt_kv::KvDType::F32;
    let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
    let per_page = nxrt_kv::PageTable::planned_pool_bytes(16, 1, &configs, Some(&quant));

    let pages = kv_pages_for_budget(
        u64::MAX,     // KV policy budget: unlimited
        per_page * 3, // host RAM: three pages
        1 << 20,      // working set: far more than three pages
        16,
        dtype,
        &configs,
    );
    assert_eq!(pages, 3, "host memory did not cap the pool");
}

/// The working set bounds the pool only while it is the smallest term.
///
/// Stated explicitly because the sibling test's name invites the opposite
/// reading: when a ceiling binds, the pool still eagerly allocates up to
/// that ceiling. That is the intended behaviour for a pre-allocated pool,
/// but it is not the unconditional bound the phrase "does not produce a
/// huge pool" suggests, so it is pinned rather than left to the reader.
#[test]
fn a_binding_ceiling_is_still_allocated_eagerly() {
    let configs = geometry(32);
    let dtype = nxrt_kv::KvDType::F32;
    let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, configs.len());
    let per_page = nxrt_kv::PageTable::planned_pool_bytes(16, 1, &configs, Some(&quant));

    let pages = kv_pages_for_budget(per_page * 64, u64::MAX, 1 << 30, 16, dtype, &configs);
    assert_eq!(
        pages, 64,
        "a binding budget should be taken in full, not reduced further"
    );
}

/// With offload off, the device holds the whole package.
///
/// With it on, it does not -- that is what offload is for -- so reserving
/// the package *and* letting the residency cache hold a slice of it counts
/// the same bytes twice. On an 8 GiB card a 6 GiB model would reserve 6 GiB,
/// leaving 2 GiB for KV, while the residency cache separately held up to
/// its own budget of the same weights.
#[test]
fn offload_reserves_what_the_device_holds_not_the_whole_package() {
    let package = 6u64 << 30;

    assert_eq!(
        device_weight_reservation_for(package, None, None),
        package,
        "with offload off every weight is resident"
    );
    assert_eq!(
        device_weight_reservation_for(package, Some(2 << 30), None),
        2 << 30,
        "with offload on the device holds the residency budget, not the package"
    );
}

/// A budget larger than the model cannot be filled.
///
/// The default is 4 GiB, so any model smaller than that would otherwise
/// reserve more than it could possibly occupy -- and the reservation comes
/// straight out of what KV is offered.
#[test]
fn a_budget_larger_than_the_model_reserves_only_the_model() {
    let package = 1u64 << 30;
    assert_eq!(
        device_weight_reservation_for(package, Some(4 << 30), None),
        package
    );
}

#[test]
fn offload_startup_reservation_leaves_one_kv_page_unwarned() {
    assert_eq!(
        device_weight_reservation_for(10_000, Some(6_000), Some(128)),
        5_872,
        "the temporary startup claim must leave the governor a one-page KV floor; \
             the CUDA provider later adopts the full offload budget as the real claim"
    );
}

#[test]
fn native_kv_reservation_uses_runtime_capacity_before_metadata() {
    let (max_len, source) = native_kv_reservation_max_context(
        Some((4096, "NXRT_CUDA_KV_MAX_LEN".into())),
        Some(131_072),
    )
    .expect("runtime capacity should be available");

    assert_eq!(max_len, 4096);
    assert_eq!(source, "NXRT_CUDA_KV_MAX_LEN");
}

#[test]
fn native_kv_reservation_falls_back_to_metadata() {
    let (max_len, source) = native_kv_reservation_max_context(None, Some(131_072))
        .expect("metadata capacity should be available");

    assert_eq!(max_len, 131_072);
    assert_eq!(source, "model.max_sequence_length");
}

#[test]
fn native_kv_reservation_ignores_unbounded_runtime_capacity_without_metadata() {
    assert_eq!(
        native_kv_reservation_max_context(Some((usize::MAX, "unbounded".into())), None),
        None
    );
}

#[test]
fn native_kv_reservation_uses_metadata_after_unbounded_runtime_capacity() {
    let (max_len, source) =
        native_kv_reservation_max_context(Some((usize::MAX, "unbounded".into())), Some(131_072))
            .expect("metadata capacity should be available");

    assert_eq!(max_len, 131_072);
    assert_eq!(source, "model.max_sequence_length");
}

#[cfg(feature = "native-cuda")]
#[test]
fn elastic_lending_requires_reclaim_path_to_be_guaranteed() {
    // Elastic lending is only safe when the reclaim path exists, which is
    // exactly managed no-spill + an on-demand-committing arena + lending on.
    assert!(elastic_weight_lending_active(true, true, true));
    // Any missing precondition falls back to the static full-context
    // reservation that guarantees max context on its own.
    assert!(!elastic_weight_lending_active(false, true, true));
    assert!(!elastic_weight_lending_active(true, false, true));
    assert!(!elastic_weight_lending_active(true, true, false));
}

#[cfg(feature = "native-cuda")]
#[test]
fn elastic_kv_floor_is_the_first_bucket_and_never_exceeds_max_context() {
    // The floor is exactly the engine's first KV bucket, capped at the
    // declared maximum, so the two stay single-sourced.
    let expected_large = nxrt_kv::kv_capacity_bucket(1, 8192).min(8192);
    assert_eq!(elastic_kv_floor_context(8192), expected_large);
    assert!(
        elastic_kv_floor_context(8192) < 8192,
        "a large context must lend most of its reservation"
    );
    // A context at or below the first bucket cannot be lent below itself.
    assert_eq!(elastic_kv_floor_context(64), 64);
    // The floor never exceeds the declared maximum.
    for max in [1usize, 100, 256, 1024, 8192, 131_072] {
        assert!(elastic_kv_floor_context(max) <= max, "max={max}");
    }
}

#[cfg(feature = "native-cuda")]
#[test]
fn elastic_weight_budget_leaves_headroom_and_never_regresses_below_baseline() {
    // resolved_vram=100, full-context KV reservation=40, floor=4.
    // elastic available = 100 - 4 = 96; static baseline = 100 - 40 = 60.
    let elastic_available = 96u64;
    let baseline = 60u64;

    // With a 10-byte headroom we lend up to the high-water mark, not the last
    // byte: 96 - 10 = 86, comfortably above the baseline and below available.
    let budget = elastic_weight_budget_bytes(elastic_available, baseline, 10);
    assert_eq!(budget, 86);
    assert!(budget < elastic_available, "headroom is kept unlent");
    assert!(
        budget > baseline,
        "still lends more than the static reservation"
    );

    // A headroom so large it would push below the static reservation is
    // clamped: elastic lending is never a regression versus baseline.
    let clamped = elastic_weight_budget_bytes(elastic_available, baseline, 90);
    assert_eq!(clamped, baseline);
    assert!(clamped >= baseline);

    // Zero headroom lends everything above the floor (opt-in maximal lending).
    assert_eq!(
        elastic_weight_budget_bytes(elastic_available, baseline, 0),
        elastic_available
    );
}

#[cfg(feature = "native-cuda")]
#[test]
fn elastic_lending_headroom_defaults_to_a_conservative_nonzero_margin() {
    // The default must be non-zero so we never lend to the last byte while
    // the WDDM granule-eviction question is open.
    const {
        assert!(DEFAULT_ELASTIC_LENDING_HEADROOM_BYTES > 0);
    }
    // The helper returns the default when the override is absent or
    // unparseable; in an unset environment that is the conservative default.
    if std::env::var_os(ELASTIC_LENDING_HEADROOM_BYTES_ENV).is_none() {
        assert_eq!(
            elastic_lending_headroom_bytes(),
            DEFAULT_ELASTIC_LENDING_HEADROOM_BYTES
        );
    }
}

#[test]
fn explicit_vram_limit_fails_without_an_offload_capable_backend() {
    let mut plan = MemoryStrategyPlan::unknown(10_000, None, "test plan");
    plan.strategy = MemoryStrategy::DynamicWeightResidency;
    plan.resolved_device_budget_bytes = Some(6_000);
    let error = fail_explicit_vram_limit_without_offload(&plan, true)
        .unwrap_err()
        .to_string();

    assert!(error.contains("require 10000 bytes"), "{error}");
    assert!(error.contains("allows 6000 bytes"), "{error}");
    assert!(error.contains("automatically offload weights"), "{error}");
}

#[test]
fn explicit_vram_limit_does_not_reject_host_only_execution() {
    let mut plan = MemoryStrategyPlan::unknown(10_000, None, "test plan");
    plan.strategy = MemoryStrategy::DynamicWeightResidency;
    plan.resolved_device_budget_bytes = Some(6_000);
    fail_explicit_vram_limit_without_offload(&plan, false)
        .expect("a VRAM limit should not reject a host-only execution provider");
}

#[cfg(feature = "native-cuda")]
#[test]
fn explicit_vram_limit_auto_enables_cuda_weight_offload() {
    let plan = cuda_plan(
        MemoryStrategy::DynamicWeightResidency,
        10_000,
        6_000,
        MemoryPolicyApplication {
            weight_offload_enabled: true,
            device_budget_bytes: Some(6_000),
            scan_resistant_dense: true,
            managed_no_spill: true,
            managed_limit_bytes: Some(6_000),
            device_budget_is_override: false,
            auto_enabled_from_vram_limit: true,
        },
    );
    let policy = cuda_offload_resolution_from_plan(
        &crate::native_decode::NativeDecodeDevice::Cuda { index: Some(0) },
        &plan,
    )
    .expect("weights above an explicit CUDA VRAM limit should enable offload");

    assert!(policy.policy.enabled);
    assert!(policy.policy.managed_no_spill);
    assert_eq!(policy.policy.managed_limit_bytes, Some(6_000));
    assert_eq!(policy.policy.device_budget_bytes, Some(6_000));
    assert!(!policy.policy.async_pagein, "prefetch remains disabled");
    assert!(policy.auto_enabled_from_vram_limit);
    assert!(uses_governed_physical_pool(Some(policy), true, false));
    assert_eq!(
        cuda_weight_startup_reservation(10_000, Some(policy), true, None),
        0
    );
    assert!(
        !uses_governed_physical_pool(Some(policy), false, false),
        "the lending opt-out must preserve the compatibility reservation path"
    );
    assert_eq!(
        cuda_weight_startup_reservation(10_000, Some(policy), false, None),
        6_000,
        "the non-pool offload path keeps its existing device-budget reservation"
    );
}

#[cfg(feature = "native-cuda")]
#[test]
fn explicit_weight_offload_device_bytes_overrides_vram_limit_derivation() {
    let plan = cuda_plan(
        MemoryStrategy::DynamicWeightResidency,
        10_000,
        6_000,
        MemoryPolicyApplication {
            weight_offload_enabled: true,
            device_budget_bytes: Some(4_000),
            scan_resistant_dense: true,
            managed_no_spill: true,
            managed_limit_bytes: Some(6_000),
            device_budget_is_override: true,
            auto_enabled_from_vram_limit: false,
        },
    );
    let policy = cuda_offload_resolution_from_plan(
        &crate::native_decode::NativeDecodeDevice::Cuda { index: Some(0) },
        &plan,
    )
    .expect("the explicit limit still triggers offload");

    assert_eq!(policy.policy.device_budget_bytes, Some(4_000));
    assert_eq!(policy.policy.managed_limit_bytes, Some(6_000));
    assert!(policy.device_budget_is_override);
}

#[cfg(feature = "native-cuda")]
#[test]
fn explicit_vram_limit_selects_managed_mode_even_when_weights_fit() {
    let plan = cuda_plan(
        MemoryStrategy::FullResident,
        10_000,
        12_000,
        MemoryPolicyApplication {
            weight_offload_enabled: false,
            device_budget_bytes: None,
            scan_resistant_dense: true,
            managed_no_spill: true,
            managed_limit_bytes: Some(12_000),
            device_budget_is_override: false,
            auto_enabled_from_vram_limit: false,
        },
    );
    let policy = cuda_offload_resolution_from_plan(
        &crate::native_decode::NativeDecodeDevice::Cuda { index: Some(0) },
        &plan,
    )
    .expect("explicit byte limit selects managed allocation");
    assert!(!policy.policy.enabled);
    assert!(policy.policy.managed_no_spill);
    assert!(
        uses_governed_physical_pool(Some(policy), true, false),
        "managed VMM owns physical weight handles even when offload is unnecessary"
    );
    assert_eq!(
        cuda_weight_startup_reservation(10_000, Some(policy), true, Some(256)),
        0,
        "pool-owned resident weights must not also reserve package bytes"
    );
    assert!(
        !uses_governed_physical_pool(Some(policy), false, false),
        "lending opt-out keeps the resident package-reservation path"
    );
}

#[cfg(feature = "native-cuda")]
#[test]
fn resident_non_vmm_weights_keep_package_reservation() {
    let resolution = CudaOffloadResolution {
        policy: nxrt_ep_api::offload::DeviceOffloadPolicy {
            enabled: false,
            managed_no_spill: false,
            ..nxrt_ep_api::offload::DeviceOffloadPolicy::default()
        },
        device_budget_is_override: false,
        auto_enabled_from_vram_limit: false,
    };

    assert_eq!(
        cuda_weight_startup_reservation(10_000, Some(resolution), false, Some(256)),
        10_000
    );
}

#[test]
fn native_state_only_scheduler_does_not_require_kv_geometry() {
    let mut scheduler = nxrt_scheduler::SchedulerConfig::default();
    let kv_config =
        governor_no_paged_kv_config(&EngineConfig::default()).expect("state-only KV config");

    populate_scheduler_bytes_per_token(&mut scheduler, kv_config)
        .expect("state-only native load keeps absent KV geometry valid");

    assert!(!kv_config.page_geometry_required);
    assert_eq!(scheduler.bytes_per_token, None);
}
