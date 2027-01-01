use super::*;

impl CudaRuntime {
    /// Initialise the primary context on CUDA device `ordinal`, its dedicated
    /// stream, and a cuBLASLt handle. Returns an error (never panics) when no
    /// such device exists or the CUDA driver / cuBLASLt cannot be loaded.
    pub fn new(ordinal: u32) -> Result<Self> {
        Self::new_with_capture_latch(ordinal, true)
    }

    /// The governed plugin rejects capture, so it does not need its unmanaged
    /// bootstrap allocation for the capture-validation latch.
    pub(crate) fn new_without_capture_latch(ordinal: u32) -> Result<Self> {
        Self::new_with_capture_latch(ordinal, false)
    }

    pub(super) fn new_with_capture_latch(ordinal: u32, capture_latch: bool) -> Result<Self> {
        // Preload the wheel-provided dependency chain by its absolute discovered
        // paths. CUDA component wheels live in sibling directories, so relying on
        // cuBLASLt's ambient dependency lookup would make `nxrt[cuda]` depend on
        // a system CUDA installation.
        //
        // Dependants last. `cublas64_*.dll` imports `cublasLt64_*.dll`, and
        // Windows resolves that import through the default search order, which
        // does not include the directory the importing DLL was loaded from. So
        // loading cuBLAS first fails outright unless the wheel directory also
        // happens to be on `PATH` -- which is exactly the case wheel discovery
        // exists to stop depending on. Loading cuBLASLt first puts it in the
        // process, and cuBLAS's import then resolves against the already-loaded
        // module.
        for library in [
            CudaLibrary::Driver,
            CudaLibrary::CublasLt,
            CudaLibrary::Cublas,
        ] {
            require(library).map_err(|message| {
                EpError::KernelFailed(format!(
                    "cuda_ep: {message}; CPU execution remains available"
                ))
            })?;
        }
        // cudart is preloaded when present but is not required, because nothing
        // here calls it. Measured with `dumpbin /dependents` on the NVIDIA cu12
        // wheels: `cublasLt64_12.dll` imports only `KERNEL32.dll`, and
        // `cublas64_12.dll` only cuBLASLt and `KERNEL32.dll` -- NVIDIA links the
        // runtime statically into its redistributables. No `cudaXxx` symbol is
        // resolved anywhere in this crate either.
        //
        // Requiring it therefore only turned "works" into "fails" on machines
        // that could run us. Nothing becomes silent: if cuBLAS genuinely needs
        // cudart on some platform, `require(Cublas)` above already fails, and it
        // names the library that could not load rather than a proxy for it.
        //
        // The wheel is still a real dependency -- NVRTC compiles our f16/bf16
        // kernels against `cuda_fp16.h` and `cuda_bf16.h`, which ship in
        // `nvidia/cuda_runtime/include`. That is a *header* dependency, checked
        // where those kernels are built, not a reason to demand the DLL here.
        let _ = require(CudaLibrary::Runtime);
        let context = shared_context(ordinal)?;
        let major = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(|e| driver_err("querying CUDA compute capability major", e))?;
        let minor = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(|e| driver_err("querying CUDA compute capability minor", e))?;
        let major = u32::try_from(major).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep: CUDA device {ordinal} reported invalid compute capability major {major}"
            ))
        })?;
        let minor = u32::try_from(minor).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep: CUDA device {ordinal} reported invalid compute capability minor {minor}"
            ))
        })?;
        if major == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: CUDA device {ordinal} reported invalid compute capability {major}.{minor}"
            )));
        }
        let compute_capability = (major, minor);
        let capabilities = CudaDeviceCapabilities::from_reported_limits(
            compute_capability,
            positive_attribute(
                &context,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            ),
            positive_attribute(
                &context,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
            ),
            positive_attribute(
                &context,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
            ),
            positive_attribute(
                &context,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            ),
            positive_attribute(
                &context,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            ),
            positive_attribute(
                &context,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
            ),
        );
        let ptx_arch = ptx_arch_for(major, minor);
        let cubin_arch = cubin_arch_for(major, minor);
        // A dedicated non-blocking stream (not the legacy NULL stream, which the
        // driver refuses to capture) so device-resident kernels are eligible for
        // CUDA-graph capture. The whole EP drives this single stream. Synchronous
        // H2D copies explicitly drain it before using and synchronizing the
        // legacy default stream; CUDA does not implicitly order non-blocking
        // streams against that stream.
        let stream = context
            .new_stream()
            .map_err(|e| driver_err("create compute stream", e))?;
        // A second dedicated non-blocking stream for host→device weight
        // prefetch. Keeping transfers off the compute stream is what lets a
        // prefetch of expert N+1's weights overlap the wave-N kernel; the two
        // streams are ordered against each other only through explicit
        // completion events (see `record_copy_fence` / `compute_wait_fence`).
        let copy_stream = context
            .new_stream()
            .map_err(|e| driver_err("create transfer stream", e))?;
        let blas = CublasLt::new()?;
        let cudnn = CudnnBackend::new(stream.clone());
        let runtime = Self {
            native_allocation_domain: OnceLock::new(),
            context,
            stream,
            copy_stream,
            owned_graphs: ArcSwap::from_pointee(HashMap::new()),
            owned_graphs_write: Mutex::new(()),
            graph_use: GraphUseGate::default(),
            active_capture_resources: ArcSwapOption::empty(),
            blas,
            cudnn,
            ordinal,
            capabilities,
            ptx_arch,
            cubin_arch,
            modules: Mutex::new(HashMap::new()),
            raw_modules: Mutex::new(HashMap::new()),
            nvrtc_cubin_fallback: AtomicBool::new(false),
            allocations: AtomicU64::new(0),
            frees: AtomicU64::new(0),
            raw_pool: Mutex::new(HashMap::new()),
            raw_pool_classes: Mutex::new(HashMap::new()),
            raw_pool_retained: AtomicU64::new(0),
            raw_pool_hits: AtomicU64::new(0),
            runtime_id: NEXT_RUNTIME_ID.fetch_add(1, Ordering::Relaxed),
            interleave: crate::interleave_cache::InterleaveCache::default(),
            weights_may_be_paged: std::sync::atomic::AtomicBool::new(false),
            raw_allocation_profile: RawAllocationProfile::new(
                nxrt_tracer::profile::probes().cuda_alloc,
            ),
            host_to_device_copies: AtomicU64::new(0),
            device_to_host_copies: AtomicU64::new(0),
            async_host_to_device_copies: AtomicU64::new(0),
            forced_synchronizations: AtomicU64::new(0),
            fences: Mutex::new(HashMap::new()),
            next_fence_id: AtomicU64::new(1),
            capture_error: 0,
            validation_state: AtomicU64::new(validation_word(ValidationPhase::Idle, 0)),
            validation_head: AtomicPtr::new(std::ptr::null_mut()),
            validation_submitter: AtomicPtr::new(std::ptr::null_mut()),
            next_validation_generation: AtomicU64::new(1),
            validation_runtime_id: next_validation_runtime_id(),
            validation_owners: Mutex::new(Vec::new()),
            registered_validation_owners: AtomicUsize::new(0),
            validation_registry_lock_acquisitions: AtomicU64::new(0),
            validation_submissions: AtomicU64::new(0),
            #[cfg(feature = "gpu-tests")]
            validation_cleanups: AtomicU64::new(0),
            #[cfg(feature = "gpu-tests")]
            validation_consumer_pause: AtomicBool::new(false),
            #[cfg(feature = "gpu-tests")]
            validation_consumer_claimed: AtomicBool::new(false),
            #[cfg(feature = "gpu-tests")]
            validation_reset_pause: AtomicBool::new(false),
            #[cfg(feature = "gpu-tests")]
            validation_reset_claimed: AtomicBool::new(false),
            legacy_upload_unsettled: Arc::new(AtomicBool::new(false)),
            defer_eager_sync: AtomicBool::new(
                // On by default; only an explicit falsey value restores the old
                // always-sync eager path (escape hatch for debugging).
                std::env::var("NXRT_DEFER_EAGER_SYNC")
                    .ok()
                    .as_deref()
                    .map(str::trim)
                    .map(str::to_ascii_lowercase)
                    .is_none_or(|v| !matches!(v.as_str(), "0" | "false" | "off" | "no")),
            ),
            teardown_section: None,
        };
        if capture_latch {
            runtime.with_capture_error_word()
        } else {
            Ok(runtime)
        }
    }
}
