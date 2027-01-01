#[cfg(feature = "gpu-tests")]
#[test]
fn physical_stream_fences_outlive_runtime_without_retaining_its_graph_registry() {
    use nxrt_cuda_memory::deferred_release::ReleaseFenceSource;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    let runtime = Arc::new(
        super::CudaRuntime::new(0).expect("CUDA fence lifetime regression requires a device"),
    );
    let weak = Arc::downgrade(&runtime);
    let fences = runtime.deferred_release_fences();
    assert_eq!(Arc::strong_count(&runtime), 1);
    assert_eq!(fences.record().unwrap().len(), 2);
    runtime
        .legacy_upload_release_latch()
        .store(true, Ordering::Release);
    assert_eq!(fences.record().unwrap().len(), 3);
    let streams = [
        Arc::clone(runtime.stream()),
        Arc::clone(runtime.copy_stream()),
        runtime.cuda_context().default_stream(),
    ];
    drop(runtime);
    assert!(
        weak.upgrade().is_none(),
        "physical fence pins cannot root the runtime graph registry"
    );
    let recorded = fences.record().unwrap();
    assert_eq!(
        recorded.len(),
        3,
        "the legacy failure latch survives runtime teardown"
    );
    for stream in streams {
        stream.synchronize().unwrap();
    }
    assert!(recorded.iter().all(|fence| fence.is_complete()));
}

use super::*;
use cudarc::driver::PushKernelArg;

#[test]
fn captured_address_owner_requires_registration_and_exact_resource() {
    let resource = DeviceGraphResource::new(17, Arc::new(()));
    let resources = [resource];
    let error = validate_captured_address_owner(false, Some(&resources), 17, "test metadata")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("no registered ownership token")
            && error.contains("test metadata")
            && error.contains("abort capture")
    );
    for missing in [None, Some(&[][..]), Some(&resources[..])] {
        let error = validate_captured_address_owner(true, missing, 18, "test metadata")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("did not retain the ownership token")
                && error.contains("register the warmed kernel's real resources")
        );
    }
    validate_captured_address_owner(true, Some(&resources), 17, "test metadata").unwrap();
}
#[test]
fn failed_legacy_upload_latches_release_fence_until_context_retirement() {
    let unsettled = AtomicBool::new(false);
    track_legacy_upload(&unsettled, Ok(())).unwrap();
    assert!(!unsettled.load(Ordering::Acquire));
    let error = track_legacy_upload::<()>(
        &unsettled,
        Err(EpError::KernelFailed(
            "injected legacy completion failure".into(),
        )),
    )
    .unwrap_err();
    assert!(error.to_string().contains("legacy completion failure"));
    assert!(unsettled.load(Ordering::Acquire));
    track_legacy_upload(&unsettled, Ok(())).unwrap();
    assert!(
        unsettled.load(Ordering::Acquire),
        "success must not erase an earlier unsettled transfer"
    );
}

#[test]
fn validation_generation_exhaustion_fails_without_wrap_or_aba() {
    let next = AtomicU64::new(VALIDATION_MAX_GENERATION - 1);
    assert_eq!(
        take_validation_generation(&next).unwrap(),
        VALIDATION_MAX_GENERATION - 1
    );
    let error = take_validation_generation(&next)
        .expect_err("generation allocation must fail instead of wrapping");
    assert!(error.to_string().contains("generation space exhausted"));
    assert_eq!(
        next.load(Ordering::Relaxed),
        VALIDATION_MAX_GENERATION,
        "failed allocation must not wrap or reuse an earlier generation"
    );
}

#[test]
fn fence_dispatch_consumes_fresh_event_once_and_propagates_wait_errors() {
    let registry = Mutex::new(HashMap::from([(7, "fresh event")]));
    let mut backend_waits = 0;
    assert!(
        dispatch_registered_fence_wait(&registry, 7, |event| {
            backend_waits += 1;
            assert_eq!(*event, "fresh event");
            Ok(())
        })
        .expect("fresh fence dispatch")
    );
    assert_eq!(backend_waits, 1, "fresh fence must invoke one backend wait");
    assert!(
        registry.lock().unwrap().is_empty(),
        "fresh event ownership must leave the registry before dispatch"
    );

    for fence_id in [7, 99, 0] {
        assert!(
            !dispatch_registered_fence_wait(&registry, fence_id, |_| {
                backend_waits += 1;
                Ok(())
            })
            .expect("resolved, unknown, and zero fences are no-ops")
        );
    }
    assert_eq!(
        backend_waits, 1,
        "resolved, unknown, and zero fences must not redispatch"
    );

    registry.lock().unwrap().insert(11, "failing event");
    let error = dispatch_registered_fence_wait(&registry, 11, |_| {
        backend_waits += 1;
        Err(EpError::KernelFailed(
            "synthetic cuStreamWaitEvent failure".into(),
        ))
    })
    .expect_err("backend wait failure must propagate");
    let detail = error.to_string();
    assert!(
        detail.contains("fence 11")
            && detail.contains("consumed")
            && detail.contains("synthetic cuStreamWaitEvent failure"),
        "wait failure must retain fence ownership and backend context: {detail}"
    );
    assert_eq!(backend_waits, 2);
    assert!(
        registry.lock().unwrap().is_empty(),
        "a failed wait still consumes the uniquely owned event exactly once"
    );
}

#[test]
fn submitted_htod_failure_reports_completion_after_fallback_sync() {
    let error = classify_submitted_htod_failure("injected end-event record failure".into(), Ok(()));
    let (detail, completion) = error.into_parts();
    assert!(detail.contains("completion was established"));
    assert!(matches!(completion, FailedHtodCompletion::Completed(_)));
}

#[test]
fn submitted_htod_failure_reports_possible_in_flight_copy_when_sync_fails() {
    let error = classify_submitted_htod_failure(
        "injected end-event record failure".into(),
        Err("injected copy-stream synchronization failure".into()),
    );
    let (detail, completion) = error.into_parts();
    assert!(detail.contains("could not establish completion"));
    assert!(matches!(completion, FailedHtodCompletion::MayBeInFlight));
}

#[test]
fn raw_allocation_profile_attributes_driver_and_pool_paths() {
    let profile = RawAllocationProfile::new(true);
    let location = std::panic::Location::caller();
    profile.record(location, 513, 1024, false);
    profile.record(location, 700, 1024, true);

    let sites = profile.snapshot();
    assert_eq!(sites.len(), 1);
    assert_eq!(
        sites[0],
        RawDeviceAllocationSiteStats {
            file: location.file(),
            line: location.line(),
            requests: 2,
            requested_bytes: 1213,
            driver_allocations: 1,
            driver_bytes: 1024,
            pool_hits: 1,
            pool_hit_bytes: 1024,
        }
    );
}

#[test]
fn disabled_raw_allocation_profile_has_no_hot_path_state() {
    let profile = RawAllocationProfile::new(false);
    profile.record(std::panic::Location::caller(), 4096, 4096, false);
    assert!(profile.snapshot().is_empty());
}

/// The pool hands a recycled block to a *different* request than the one it
/// was carved for, so the only thing standing between reuse and a buffer
/// overrun is that the class is never smaller than the request. Check that
/// directly, including the boundary where the rounding rule changes.
#[test]
fn raw_pool_size_class_never_undersizes_a_request() {
    let sizes = [
        1usize,
        2,
        511,
        512,
        513,
        4096,
        (1 << 20) - 1,
        1 << 20,
        (1 << 20) + 1,
        3_000_000,
        1 << 24,
    ];
    for bytes in sizes {
        let class = raw_pool_size_class(bytes);
        assert!(
            class >= bytes,
            "class {class} is smaller than the {bytes}-byte request it must satisfy"
        );
        assert!(
            class >= 512,
            "class {class} is below the minimum block size"
        );
    }
    // Monotonic, so a larger request can never land in a smaller class and
    // pick up a block that does not fit it.
    let mut previous = 0;
    for bytes in sizes {
        let class = raw_pool_size_class(bytes);
        assert!(class >= previous, "class fell from {previous} to {class}");
        previous = class;
    }
}

#[test]
fn native_artifact_backing_keeps_exact_bytes_and_checks_addressability() {
    assert_eq!(native_artifact_backing_bytes(0).unwrap(), 1);
    for bytes in [
        1,
        511,
        512,
        513,
        32_784,
        (1 << 20) + 16,
        isize::MAX as usize,
    ] {
        assert_eq!(native_artifact_backing_bytes(bytes).unwrap(), bytes);
    }
    for bytes in [isize::MAX as usize + 1, usize::MAX] {
        let message = native_artifact_backing_bytes(bytes)
            .unwrap_err()
            .to_string();
        assert!(message.contains(&bytes.to_string()));
        assert!(message.contains("reduce the retained artifact size"));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn raw_pool_recycles_freed_blocks_without_reentering_the_driver() {
    let Ok(runtime) = CudaRuntime::new(0) else {
        eprintln!("skipping raw pool reuse: CUDA runtime unavailable");
        return;
    };
    let bytes = 4 << 20;
    let first = runtime.alloc_raw(bytes).unwrap();
    let allocations_after_first = runtime.allocation_counts().allocations;
    // SAFETY: `first` came from this runtime's `alloc_raw` and is freed once.
    unsafe { runtime.free_raw(first).unwrap() };

    let second = runtime.alloc_raw(bytes).unwrap();
    assert_eq!(
        second, first,
        "the pool must hand back the block it just retained"
    );
    assert_eq!(
        runtime.raw_pool_hits(),
        1,
        "the second request must be served from the pool"
    );
    assert_eq!(
        runtime.allocation_counts().allocations,
        allocations_after_first,
        "a pooled request must not reach cuMemAlloc"
    );
    // SAFETY: `second` is the same live block, freed once.
    unsafe { runtime.free_raw(second).unwrap() };
}

/// With pooling disabled the runtime must behave exactly as it did before:
/// every request reaches the driver. This is the bisect switch, so it has
/// to actually switch something.
#[test]
#[ignore = "requires a CUDA device"]
fn raw_pool_disabled_returns_every_block_to_the_driver() {
    let Ok(runtime) = CudaRuntime::new(0) else {
        eprintln!("skipping raw pool disable: CUDA runtime unavailable");
        return;
    };
    // SAFETY: this ignored GPU test runs serially; no other thread reads the
    // variable concurrently.
    unsafe { std::env::set_var(CUDA_RAW_POOL_BYTES_ENV, "0") };
    let bytes = 4 << 20;
    let first = runtime.alloc_raw(bytes).unwrap();
    // SAFETY: `first` came from `alloc_raw` and is freed once.
    unsafe { runtime.free_raw(first).unwrap() };
    let before = runtime.allocation_counts().allocations;
    let second = runtime.alloc_raw(bytes).unwrap();
    assert_eq!(
        runtime.raw_pool_hits(),
        0,
        "pooling is disabled, so nothing may be served from the pool"
    );
    assert_eq!(
        runtime.allocation_counts().allocations,
        before + 1,
        "with pooling disabled every request must reach cuMemAlloc"
    );
    assert_eq!(runtime.raw_pool_retained_bytes(), 0);
    // SAFETY: `second` is live and freed once.
    unsafe { runtime.free_raw(second).unwrap() };
    // SAFETY: restore the process-global default for other tests.
    unsafe { std::env::remove_var(CUDA_RAW_POOL_BYTES_ENV) };
}

#[test]
fn derives_ptx_arch_from_compute_capability() {
    for (major, minor, expected) in [
        (6, 0, "compute_60"),
        (7, 5, "compute_75"),
        (8, 0, "compute_80"),
        (8, 6, "compute_86"),
        (8, 9, "compute_89"),
        (9, 0, "compute_90"),
        (10, 0, "compute_100"),
        (12, 0, "compute_120"),
    ] {
        assert_eq!(ptx_arch_for(major, minor), expected);
    }
}

#[test]
fn derives_cubin_arch_from_compute_capability() {
    for (major, minor, expected) in [
        (6, 0, "sm_60"),
        (7, 5, "sm_75"),
        (8, 0, "sm_80"),
        (8, 6, "sm_86"),
        (8, 9, "sm_89"),
        (9, 0, "sm_90"),
        (10, 0, "sm_100"),
        (12, 0, "sm_120"),
    ] {
        assert_eq!(cubin_arch_for(major, minor), expected);
    }
}

#[test]
fn capability_limits_use_conservative_fallbacks() {
    let capabilities =
        CudaDeviceCapabilities::from_reported_limits((7, 0), None, None, None, None, None, None);
    assert_eq!(capabilities.compute_capability(), (7, 0));
    assert_eq!(capabilities.max_threads_per_block, 256);
    assert_eq!(capabilities.max_grid_dim_x(), SAFE_MAX_GRID_DIM_X_FALLBACK);
    assert_eq!(
        capabilities.max_shared_memory_per_block,
        SAFE_SHARED_MEMORY_PER_BLOCK_FALLBACK
    );
    assert_eq!(
        capabilities.max_shared_memory_per_block_optin(),
        SAFE_SHARED_MEMORY_PER_BLOCK_FALLBACK
    );
    assert_eq!(capabilities.multiprocessor_count(), 1);
    assert_eq!(capabilities.l2_cache_size(), 0);
}

#[test]
fn capability_limits_never_reduce_optin_below_default() {
    let capabilities = CudaDeviceCapabilities::from_reported_limits(
        (12, 0),
        Some(1024),
        Some(2_147_483_647),
        Some(64 * 1024),
        Some(48 * 1024),
        Some(200),
        Some(96 * 1024 * 1024),
    );
    assert_eq!(capabilities.max_grid_dim_x(), 2_147_483_647);
    assert_eq!(capabilities.max_shared_memory_per_block_optin(), 64 * 1024);
    assert_eq!(capabilities.multiprocessor_count(), 200);
    assert_eq!(capabilities.l2_cache_size(), 96 * 1024 * 1024);
}

#[test]
fn reduction_launch_is_clamped_to_device_limits() {
    assert_eq!(
        reduction_launch_params(256, 1024, 4, 227 * 1024),
        Some((256, 1024))
    );
    assert_eq!(
        reduction_launch_params(256, 128, 4, 227 * 1024),
        Some((128, 512))
    );
    assert_eq!(reduction_launch_params(256, 1024, 4, 768), Some((128, 512)));
    assert_eq!(reduction_launch_params(256, 1024, 8, 0), None);
}

#[test]
fn dynamic_shared_memory_optin_respects_device_budgets() {
    let default_budget = 48 * 1024;
    // Fits the 48 KB non-opt-in budget: launch as-is, no attribute change.
    assert_eq!(
        dynamic_shared_memory_optin(32 * 1024, default_budget, 227 * 1024),
        Ok(None)
    );
    // Boundary: exactly the default budget still needs no opt-in.
    assert_eq!(
        dynamic_shared_memory_optin(default_budget, default_budget, 100 * 1024),
        Ok(None)
    );
    // Over 48 KB but within a consumer (sm_86/sm_89) ~100 KB opt-in ceiling:
    // must opt the function into the exact request.
    assert_eq!(
        dynamic_shared_memory_optin(64 * 1024, default_budget, 100 * 1024),
        Ok(Some(64 * 1024))
    );
    // Sized for an H200 (227 KB) but launched on a 100 KB consumer card:
    // reject loudly rather than crash at launch.
    assert_eq!(
        dynamic_shared_memory_optin(160 * 1024, default_budget, 100 * 1024),
        Err(())
    );
}

/// Nothing is offered to NVRTC that is not a CUDA header directory.
///
/// Two headers qualify a directory, not one. A toolkit install keeps them
/// together, but the pip wheels split them: `cuda_fp16.h` ships in
/// `nvidia-cuda-runtime` and the `crt/` tree that `mma.h` includes ships in
/// `nvidia-cuda-nvcc`. Requiring `cuda_fp16.h` of every directory dropped
/// the second, and the tensor-core kernels then failed inside NVRTC with
/// `cannot open source file "crt/mma.h"`.
#[test]
fn nvrtc_include_paths_only_returns_cuda_header_dirs() {
    for path in nvrtc_include_paths() {
        let path = Path::new(&path);
        assert!(
            path.join("cuda_fp16.h").is_file() || path.join("crt/mma.h").is_file(),
            "{path:?} carries neither cuda_fp16.h nor crt/mma.h"
        );
    }
}

fn maybe_runtime() -> Option<Arc<CudaRuntime>> {
    std::panic::catch_unwind(|| CudaRuntime::new(0).ok().map(Arc::new))
        .ok()
        .flatten()
}

#[test]
fn graph_device_allocation_does_not_retain_runtime() {
    let Some((_provider, runtime)) = crate::test_support::maybe_native_runtime() else {
        eprintln!("skipping graph allocation ownership test: CUDA runtime unavailable");
        return;
    };
    let strong_before = Arc::strong_count(&runtime);
    let allocation = NativeDeviceAllocation::allocate_shared(
        &runtime,
        8,
        nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
    )
    .unwrap();
    let resource = NativeDeviceAllocation::device_graph_resource(&allocation);
    assert_eq!(
        Arc::strong_count(&runtime),
        strong_before,
        "allocation/resource ownership must be weak back to CudaRuntime"
    );
    drop(resource);
    drop(allocation);
}

#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn native_artifact_admission_requires_domain_and_counts_survive_provider_retirement() {
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_memory_api::MemoryRole;
    let raw = Arc::new(CudaRuntime::new(0).expect("CUDA runtime required"));
    let before = raw.allocation_counts();
    let error = NativeDeviceAllocation::allocate_shared(&raw, 8, MemoryRole::Weights).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("live provider allocation domain"),
        "{error}"
    );
    assert_eq!(raw.allocation_counts(), before);
    drop(raw);

    let provider = crate::CudaExecutionProvider::new(0).expect("native provider required");
    let runtime = Arc::clone(provider.runtime());
    let before = runtime.allocation_counts();
    let strong_before = Arc::strong_count(&runtime);
    let artifact =
        NativeDeviceAllocation::allocate_shared(&runtime, 0, MemoryRole::Weights).unwrap();
    assert_eq!(artifact.bytes(), 0);
    assert_eq!(
        artifact.allocation.as_ref().unwrap().len(),
        1,
        "logical zero still admits real backing"
    );
    let after = runtime.allocation_counts();
    assert_eq!(after.allocations, before.allocations + 1);
    assert_eq!(after.frees, before.frees);
    assert_eq!(
        provider.device_allocation_counts(),
        Some((after.allocations, after.frees)),
        "provider/runtime must not double-count"
    );
    assert_eq!(
        Arc::strong_count(&runtime),
        strong_before,
        "artifact must not root runtime"
    );
    let weak_domain = runtime
        .native_allocation_domain
        .get()
        .unwrap()
        .domain
        .clone();
    let queue = Arc::clone(provider.release_queue());
    drop(provider);
    assert!(
        weak_domain.upgrade().is_some(),
        "artifact owns its retirement domain"
    );
    drop(artifact);
    assert!(
        queue.wait_until_idle(std::time::Duration::from_secs(30)),
        "{:?}",
        queue.stats()
    );
    assert!(weak_domain.upgrade().is_none());
    let settled = runtime.allocation_counts();
    assert_eq!(settled.allocations, after.allocations);
    assert_eq!(settled.frees, after.frees + 1);
    assert_eq!(
        runtime.allocation_counts(),
        settled,
        "cumulative native counters cannot disappear with domain"
    );
}

/// The on-disk kernel cache stores PTX *text* and restores it through a
/// different driver entry point than a freshly compiled image uses.
///
/// This is the property the whole cache rests on: if a restored module ever
/// computed something different from a compiled one, every second run of
/// every model would be silently wrong. A pure round-trip test of the bytes
/// would not catch that — the module has to actually run.
#[test]
fn a_module_restored_from_cached_ptx_computes_what_a_compiled_one_does() {
    const MODULE: &str = "kernel_cache_roundtrip_v1";
    const SOURCE: &str = r#"
extern "C" __global__ void add_seven(float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (float)i + 7.0f;
}
"#;
    let Some(runtime) = maybe_runtime() else {
        eprintln!("skipping cached-PTX equivalence: CUDA runtime unavailable");
        return;
    };
    runtime.bind().unwrap();
    let include_paths = nvrtc_include_paths();
    let before = crate::kernel_cache::kernel_compile_stats();
    let ptx = runtime.nvrtc_ptx(MODULE, SOURCE, &include_paths).unwrap();
    let after = crate::kernel_cache::kernel_compile_stats();

    // The accounting must be wired to the real path. A counter that never
    // moves is worse than no counter: it reports "nothing was compiled",
    // which is exactly the answer a warm cache is supposed to give.
    //
    // The bound is `>= 1`, not `== 1`. These counters are process-global
    // and the harness runs several hundred tests as parallel threads, so
    // other threads resolve their own modules between the two reads. An
    // exact count would be asserting that no other test was running, which
    // is not a property of the code under test. What still holds -- and is
    // what this guards -- is that a counter moved at all.
    assert!(
        (after.compiled - before.compiled) + (after.cache_hits - before.cache_hits) >= 1,
        "resolving a module must advance the compiled or cache-hit counter: \
             {before:?} -> {after:?}"
    );
    if after.compiled > before.compiled {
        assert!(
            after.compile_time > before.compile_time,
            "a recorded compile must carry time: {before:?} -> {after:?}"
        );
    }

    // Whatever the first resolution did, a second one for the same key is a
    // hit: the negative control that separates "the cache is wired up" from
    // "some counter happens to be moving".
    let warm_before = crate::kernel_cache::kernel_compile_stats();
    runtime.nvrtc_ptx(MODULE, SOURCE, &include_paths).unwrap();
    let warm_after = crate::kernel_cache::kernel_compile_stats();
    assert!(
        warm_after.cache_hits > warm_before.cache_hits,
        "re-resolving an already cached module must count a cache hit: \
             {warm_before:?} -> {warm_after:?}"
    );

    // Exactly the bytes `kernel_cache::store` writes, read back exactly the
    // way `nvrtc_ptx` reads them on a hit.
    let stored = ptx.to_src().into_bytes();
    let restored = cudarc::nvrtc::Ptx::from_src(String::from_utf8(stored).unwrap());

    let n = 1024usize;
    let bytes = n * std::mem::size_of::<f32>();
    let run = |ptx: cudarc::nvrtc::Ptx| -> Vec<f32> {
        let module = runtime.context.load_module(ptx).unwrap();
        let function = module.load_function("add_seven").unwrap();
        let out = runtime.alloc_raw(bytes).unwrap();
        let mut builder = runtime.stream().launch_builder(&function);
        let n_u64 = n as u64;
        builder.arg(&out).arg(&n_u64);
        unsafe {
            builder
                .launch(LaunchConfig::for_num_elems(n as u32))
                .unwrap();
        }
        runtime.synchronize().unwrap();
        let mut host = vec![0.0f32; n];
        let host_bytes =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), bytes) };
        unsafe { runtime.dtoh(host_bytes, out) }.unwrap();
        let _ = unsafe { runtime.free_raw(out) };
        host
    };

    let fresh = run(ptx);
    let cached = run(restored);

    assert_eq!(fresh[0], 7.0, "the kernel must have actually run");
    assert_eq!(fresh, cached, "cached PTX must not change the result");
}

// The producer, copy and completion check must be ordered even with
// eager synchronization disabled. A later dtoh would hide a missing wait.
#[test]
fn dtod_waits_for_pending_stream_writes() {
    const MODULE: &str = "runtime_dtod_race_test";
    // Each thread spins on the GPU clock (~a few ms) before storing its
    // sentinel, guaranteeing the store is still in flight when the racing
    // default-stream copy would otherwise run.
    const SOURCE: &str = r#"
extern "C" __global__ void slow_fill(float* out, unsigned long long n, long long spin) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long start = clock64();
    while (clock64() - start < spin) { }
    out[i] = 1.0f + (float)(i % 7);
}
"#;
    let Some(runtime) = maybe_runtime() else {
        eprintln!("skipping dtod race regression: CUDA runtime unavailable");
        return;
    };
    let function = runtime.nvrtc_function(MODULE, SOURCE, "slow_fill").unwrap();
    let n = 4096usize;
    let bytes = n * std::mem::size_of::<f32>();
    let src = runtime.alloc_raw(bytes).unwrap();
    let dst = runtime.alloc_raw(bytes).unwrap();

    // Poison the source so a premature (racing) copy is detectable.
    let poison = vec![-999.0f32; n];
    let poison_bytes = unsafe { std::slice::from_raw_parts(poison.as_ptr().cast::<u8>(), bytes) };
    // Run several iterations; a race is probabilistic per launch, but the
    // fix must make every iteration correct.
    for _ in 0..8 {
        unsafe { runtime.htod(poison_bytes, src) }.unwrap();
        runtime.synchronize().unwrap();

        // Enqueue the slow producer on the EP stream, then immediately copy
        // WITHOUT an explicit synchronize — `dtod` must order this itself.
        let spin: i64 = 8_000_000;
        let mut builder = runtime.stream().launch_builder(&function);
        let n_u64 = n as u64;
        builder.arg(&src).arg(&n_u64).arg(&spin);
        unsafe {
            builder
                .launch(LaunchConfig::for_num_elems(n as u32))
                .unwrap();
        }
        runtime.set_defer_eager_sync(true);
        let before = runtime.forced_synchronization_count();
        unsafe { runtime.dtod(src, dst, bytes) }.unwrap();
        assert_eq!(runtime.forced_synchronization_count(), before + 1);
        // SAFETY: this test owns the bound runtime and its live stream.
        assert_eq!(
            unsafe { cudarc::driver::sys::cuStreamQuery(runtime.stream_ptr()) },
            cudarc::driver::sys::CUresult::CUDA_SUCCESS
        );

        let mut out = vec![0.0f32; n];
        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes) };
        unsafe { runtime.dtoh(out_bytes, dst) }.unwrap();

        for (i, value) in out.iter().enumerate() {
            let expected = 1.0f32 + (i % 7) as f32;
            assert_eq!(
                *value, expected,
                "dtod observed unsynchronized/poison data at index {i}: \
                     got {value}, expected {expected} (stream-ordering race)"
            );
        }
    }

    unsafe { runtime.free_raw(src) }.unwrap();
    unsafe { runtime.free_raw(dst) }.unwrap();
}

// Companion to the sync-`dtod` guard: a stream-ordered `dtod_async` issued on
// the EP compute stream (as `copy_reshape` uses for Reshape/Squeeze) must be
// implicitly ordered after a producer kernel on the same stream, WITHOUT any
// host synchronize. A later `dtoh` (which drains the stream) must then read
// the fully-produced sentinel, never the pre-launch poison.
#[test]
fn dtod_async_is_ordered_after_same_stream_producer() {
    const MODULE: &str = "runtime_dtod_async_order_test";
    const SOURCE: &str = r#"
extern "C" __global__ void slow_fill(float* out, unsigned long long n, long long spin) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long start = clock64();
    while (clock64() - start < spin) { }
    out[i] = 1.0f + (float)(i % 7);
}
"#;
    let Some(runtime) = maybe_runtime() else {
        eprintln!("skipping dtod_async ordering test: CUDA runtime unavailable");
        return;
    };
    let function = runtime.nvrtc_function(MODULE, SOURCE, "slow_fill").unwrap();
    let n = 4096usize;
    let bytes = n * std::mem::size_of::<f32>();
    let src = runtime.alloc_raw(bytes).unwrap();
    let dst = runtime.alloc_raw(bytes).unwrap();
    let poison = vec![-999.0f32; n];
    let poison_bytes = unsafe { std::slice::from_raw_parts(poison.as_ptr().cast::<u8>(), bytes) };

    for _ in 0..8 {
        unsafe { runtime.htod(poison_bytes, src) }.unwrap();
        runtime.synchronize().unwrap();

        let spin: i64 = 8_000_000;
        let mut builder = runtime.stream().launch_builder(&function);
        let n_u64 = n as u64;
        builder.arg(&src).arg(&n_u64).arg(&spin);
        unsafe {
            builder
                .launch(LaunchConfig::for_num_elems(n as u32))
                .unwrap();
        }
        // Stream-ordered copy: no explicit synchronize, ordering is by stream.
        unsafe { runtime.dtod_async(src, dst, bytes) }.unwrap();

        let mut out = vec![0.0f32; n];
        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes) };
        unsafe { runtime.dtoh(out_bytes, dst) }.unwrap();

        for (i, value) in out.iter().enumerate() {
            let expected = 1.0f32 + (i % 7) as f32;
            assert_eq!(
                *value, expected,
                "dtod_async observed poison at index {i}: got {value}, expected {expected} \
                     (same-stream ordering violated)"
            );
        }
    }

    unsafe { runtime.free_raw(src) }.unwrap();
    unsafe { runtime.free_raw(dst) }.unwrap();
}

// Phase-4 compute/transfer overlap — read-after-write ordering.
//
// A weight prefetch is an *asynchronous* host→device copy issued on the
// dedicated transfer stream, while the consuming kernel runs on the separate
// compute stream. The two non-blocking streams have NO implicit ordering, so
// the compute kernel must wait on the transfer's completion event before it
// may read the destination. This test delays the async copy behind a spin
// kernel on the transfer stream, then relies solely on
// `record_copy_fence` + `compute_wait_fence` to order the consumer after it.
// With the event wait the consumer always reads the fully-transferred
// payload; if the fence were a no-op placeholder the consumer would race
// ahead and read the pre-transfer poison.
#[test]
fn async_prefetch_h2d_event_orders_copy_before_consume() {
    const MODULE: &str = "runtime_async_prefetch_raw_test";
    const SOURCE: &str = r#"
extern "C" __global__ void spin_delay(long long spin) {
    long long start = clock64();
    while (clock64() - start < spin) { }
}
extern "C" __global__ void copy_out(const float* in, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = in[i];
}
"#;
    let Some(runtime) = maybe_runtime() else {
        eprintln!("skipping async prefetch RAW test: CUDA runtime unavailable");
        return;
    };
    let spin_delay = runtime
        .nvrtc_function(MODULE, SOURCE, "spin_delay")
        .unwrap();
    let copy_out = runtime.nvrtc_function(MODULE, SOURCE, "copy_out").unwrap();
    let n = 4096usize;
    let bytes = n * std::mem::size_of::<f32>();
    let dst = runtime.alloc_raw(bytes).unwrap();
    let out = runtime.alloc_raw(bytes).unwrap();

    let mut staging = runtime.alloc_pinned(bytes).unwrap();
    let payload: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32).collect();
    staging.as_mut_slice().copy_from_slice(unsafe {
        std::slice::from_raw_parts(payload.as_ptr().cast::<u8>(), bytes)
    });

    for _ in 0..8 {
        // Poison the destination so a premature (racing) read is detectable.
        let poison = vec![-999.0f32; n];
        let poison_bytes =
            unsafe { std::slice::from_raw_parts(poison.as_ptr().cast::<u8>(), bytes) };
        unsafe { runtime.htod(poison_bytes, dst) }.unwrap();
        runtime.synchronize().unwrap();

        // Occupy the transfer stream so the async H2D copy cannot complete
        // immediately, widening the race the event wait must close.
        let spin: i64 = 8_000_000;
        let mut delay = runtime.copy_stream().launch_builder(&spin_delay);
        delay.arg(&spin);
        unsafe { delay.launch(LaunchConfig::for_num_elems(1)).unwrap() };

        // Async prefetch on the transfer stream, then fence it.
        unsafe { runtime.htod_async(staging.as_slice(), dst) }.unwrap();
        let fence = runtime.record_copy_fence().unwrap();

        // Order the compute stream after the transfer, then consume.
        runtime.compute_wait_fence(fence).unwrap();
        let n_u64 = n as u64;
        let mut consume = runtime.stream().launch_builder(&copy_out);
        consume.arg(&dst).arg(&out).arg(&n_u64);
        unsafe {
            consume
                .launch(LaunchConfig::for_num_elems(n as u32))
                .unwrap()
        };

        let mut host = vec![0.0f32; n];
        let host_bytes =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), bytes) };
        unsafe { runtime.dtoh(host_bytes, out) }.unwrap();

        for (i, value) in host.iter().enumerate() {
            let expected = 1.0f32 + (i % 7) as f32;
            assert_eq!(
                *value, expected,
                "async prefetch consumer read poison at index {i}: got {value}, \
                     expected {expected} (transfer→compute event ordering violated)"
            );
        }
    }

    unsafe { runtime.free_raw(dst) }.unwrap();
    unsafe { runtime.free_raw(out) }.unwrap();
}

// Phase-4 double-buffering — write-after-read safety across waves.
//
// The executor prefetches wave N+1's weights into the *alternate* of two
// device staging buffers while wave N's kernel consumes the current one.
// With only two buffers, buffer B is reused every second wave, so the
// transfer that refills B for wave N+2 must not overwrite it while wave N's
// (still-running) consumer is reading it. `copy_wait_fence` makes the
// transfer stream wait on the consumer's completion event before the reuse
// copy; `compute_wait_fence` makes each consumer wait on its transfer. Every
// wave's output must equal that wave's distinct payload; a missing WAR fence
// would let a later prefetch clobber a buffer mid-read and corrupt an
// earlier wave's result.
#[test]
fn double_buffered_prefetch_is_race_free_across_waves() {
    const MODULE: &str = "runtime_double_buffer_war_test";
    const SOURCE: &str = r#"
extern "C" __global__ void slow_copy(const float* in, float* out, unsigned long long n, long long spin) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long start = clock64();
    while (clock64() - start < spin) { }
    out[i] = in[i];
}
"#;
    let Some(runtime) = maybe_runtime() else {
        eprintln!("skipping double-buffer WAR test: CUDA runtime unavailable");
        return;
    };
    let slow_copy = runtime.nvrtc_function(MODULE, SOURCE, "slow_copy").unwrap();
    let waves = 6usize;
    let n = 2048usize;
    let bytes = n * std::mem::size_of::<f32>();
    let n_u64 = n as u64;
    let spin: i64 = 8_000_000;
    let payload = |w: usize| -> Vec<f32> {
        (0..n)
            .map(|i| 1.0 + (w as f32) * 13.0 + (i % 5) as f32)
            .collect()
    };

    // Two double-buffered device staging regions, poisoned up front.
    let buf = [
        runtime.alloc_raw(bytes).unwrap(),
        runtime.alloc_raw(bytes).unwrap(),
    ];
    let poison = vec![-777.0f32; n];
    let poison_bytes = unsafe { std::slice::from_raw_parts(poison.as_ptr().cast::<u8>(), bytes) };
    for b in buf {
        unsafe { runtime.htod(poison_bytes, b) }.unwrap();
    }
    // Per-wave output buffers and pre-filled pinned host payloads.
    let results: Vec<CUdeviceptr> = (0..waves)
        .map(|_| runtime.alloc_raw(bytes).unwrap())
        .collect();
    let pinned: Vec<PinnedStaging> = (0..waves)
        .map(|w| {
            let mut p = runtime.alloc_pinned(bytes).unwrap();
            let src = payload(w);
            p.as_mut_slice().copy_from_slice(unsafe {
                std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), bytes)
            });
            p
        })
        .collect();
    runtime.synchronize().unwrap();

    let mut copy_fence = [0u64; 2];
    let mut last_compute_fence = [0u64; 2];

    // Prime the first buffer (no prior consumer, so no WAR wait), then run
    // the double-buffered loop.
    unsafe { runtime.htod_async(pinned[0].as_slice(), buf[0]) }.unwrap();
    copy_fence[0] = runtime.record_copy_fence().unwrap();
    for w in 0..waves {
        let cur = w % 2;
        if w + 1 < waves {
            let nxt = (w + 1) % 2;
            // WAR: do not overwrite buffer `nxt` until the prior wave that
            // consumed it has finished (no-op the first time it is used).
            runtime.copy_wait_fence(last_compute_fence[nxt]).unwrap();
            unsafe { runtime.htod_async(pinned[w + 1].as_slice(), buf[nxt]) }.unwrap();
            copy_fence[nxt] = runtime.record_copy_fence().unwrap();
        }
        // RAW: consumer waits on this buffer's transfer, then reads it.
        runtime.compute_wait_fence(copy_fence[cur]).unwrap();
        let mut consume = runtime.stream().launch_builder(&slow_copy);
        let result = results[w];
        let src = buf[cur];
        consume.arg(&src).arg(&result).arg(&n_u64).arg(&spin);
        unsafe {
            consume
                .launch(LaunchConfig::for_num_elems(n as u32))
                .unwrap()
        };
        // Mark the buffer busy until this consumer completes so a future
        // reuse prefetch waits for it.
        last_compute_fence[cur] = runtime.record_compute_fence().unwrap();
    }
    runtime.synchronize().unwrap();

    for (w, &result) in results.iter().enumerate() {
        let mut host = vec![0.0f32; n];
        let host_bytes =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), bytes) };
        unsafe { runtime.dtoh(host_bytes, result) }.unwrap();
        let expected = payload(w);
        assert_eq!(
            host, expected,
            "wave {w} output corrupted — a reuse prefetch clobbered its \
                 staging buffer mid-read (write-after-read fence violated)"
        );
    }

    for b in buf {
        unsafe { runtime.free_raw(b) }.unwrap();
    }
    for result in results {
        unsafe { runtime.free_raw(result) }.unwrap();
    }
}
