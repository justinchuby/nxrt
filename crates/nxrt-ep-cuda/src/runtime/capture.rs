use super::*;

impl CudaRuntime {
    /// Driver-reported capture status for the EP stream.
    /// Observe the actual compute stream without acquiring a graph lifecycle
    /// mutex. This is a driver observation, not an ownership/installation proof.
    /// In particular it must remain callable inside a process synchronizing
    /// section: capture begin holds lifecycle state while waiting for that gate.
    pub fn stream_capture_status(&self) -> Result<cudarc::driver::sys::CUstreamCaptureStatus> {
        self.stream
            .capture_status()
            .map_err(|error| driver_err("query CUDA stream capture status", error))
    }

    /// Hold stream admission across both event edges and the DMA enqueue.
    /// These operations use explicit non-default queues and do not synchronize
    /// the device. Unrelated sessions can keep capturing on their own streams.
    pub(crate) fn admit_boundary_copy(&self) -> Result<impl Drop + '_> {
        let admission = self.graph_use.admit_copy()?;
        self.bind()?;
        // Check externally initiated capture as well as registered graph owners.
        if self.is_capturing()? {
            return Err(EpError::KernelFailed(
                "cuda_ep: boundary copy on a capturing stream would capture borrowed storage; stage the input before capture".into()
            ));
        }
        Ok(admission)
    }

    /// Start capture directly on the stream without installing a lifecycle
    /// ownership sink. Test-only proof that sealed launches fail closed rather
    /// than embedding addresses in an externally owned graph.
    #[doc(hidden)]
    pub fn test_begin_unregistered_graph_capture(&self) -> Result<()> {
        self.stream
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .map_err(|error| driver_err("begin unregistered CUDA graph capture", error))
    }

    /// End and destroy the raw test capture started above.
    #[doc(hidden)]
    pub fn test_end_unregistered_graph_capture(&self) -> Result<()> {
        self.context
            .bind_to_thread()
            .map_err(|error| driver_err("bind unregistered CUDA graph capture context", error))?;
        // SAFETY: the test helper owns the active capture on this stream.
        let graph = unsafe {
            cudarc::driver::result::stream::end_capture(self.stream.cu_stream())
                .map_err(|error| driver_err("end unregistered CUDA graph capture", error))?
        };
        if !graph.is_null() {
            // SAFETY: no executable was instantiated; this helper exclusively
            // owns the fresh raw graph handle.
            unsafe { cudarc::driver::result::graph::destroy(graph) }
                .map_err(|error| driver_err("destroy unregistered CUDA graph", error))
        } else {
            Ok(())
        }
    }

    /// Raw driver allocation/free calls plus native logical admissions/settled
    /// releases. Native counter handles remain valid after the domain retires.
    pub fn allocation_counts(&self) -> CudaAllocationCounts {
        let native = self.native_allocation_domain.get().map_or(
            CudaAllocationCounts::default(),
            NativeAllocationDomain::counts,
        );
        CudaAllocationCounts {
            allocations: self.allocations.load(Ordering::Relaxed) + native.allocations,
            frees: self.frees.load(Ordering::Relaxed) + native.frees,
        }
    }

    /// Snapshot source-attributed [`Self::alloc_raw`] activity.
    pub fn raw_allocation_site_stats(&self) -> Vec<RawDeviceAllocationSiteStats> {
        self.raw_allocation_profile.snapshot()
    }

    /// Snapshot explicit host/device transfer calls made through this runtime.
    pub fn transfer_counts(&self) -> CudaTransferCounts {
        CudaTransferCounts {
            host_to_device: self.host_to_device_copies.load(Ordering::Relaxed),
            device_to_host: self.device_to_host_copies.load(Ordering::Relaxed),
            async_host_to_device: self.async_host_to_device_copies.load(Ordering::Relaxed),
        }
    }

    /// Number of unconditional compute-stream synchronization calls.
    pub fn forced_synchronization_count(&self) -> u64 {
        self.forced_synchronizations.load(Ordering::Relaxed)
    }

    /// Validate a requested dynamic shared-memory allocation against the device
    /// limits and, when it exceeds the default (non-opt-in) per-block budget,
    /// opt the function into the larger dynamic size the hardware supports.
    ///
    /// Every architecture caps *non-opt-in* dynamic shared memory at roughly
    /// 48&nbsp;KB, while the opt-in ceiling is device specific (for example
    /// ~100&nbsp;KB on sm_86/sm_89 consumer cards, ~163&nbsp;KB on sm_80, and
    /// ~227&nbsp;KB on sm_90). A kernel that requests more than 48&nbsp;KB without
    /// setting `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` fails to launch
    /// on *any* GPU, and one that requests more than the device's opt-in ceiling
    /// fails on that specific GPU — a request sized for an H200 can therefore
    /// crash a consumer card outright. This helper returns a loud error (never
    /// launching) when even the opt-in maximum cannot satisfy the request, so the
    /// caller can route to a portable fallback instead of hitting a hard launch
    /// failure. The static shared memory the function already reserves is
    /// subtracted from both budgets.
    pub fn configure_dynamic_shared_memory(
        &self,
        function: &CudaFunction,
        requested_bytes: u32,
    ) -> Result<()> {
        let static_shared_memory = function
            .shared_size_bytes()
            .map_err(|error| driver_err("querying CUDA function static shared memory", error))?;
        let static_shared_memory = u32::try_from(static_shared_memory).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep: CUDA function reported invalid static shared memory {static_shared_memory}"
            ))
        })?;
        let optin_budget = self
            .capabilities
            .max_shared_memory_per_block_optin
            .saturating_sub(static_shared_memory);
        let default_budget = self
            .capabilities
            .max_shared_memory_per_block
            .saturating_sub(static_shared_memory);
        match dynamic_shared_memory_optin(requested_bytes, default_budget, optin_budget) {
            Err(()) => Err(EpError::KernelFailed(format!(
                "cuda_ep: kernel requests {requested_bytes} dynamic shared-memory bytes, but \
                 device SM {}.{} allows at most {optin_budget} opt-in bytes \
                 ({static_shared_memory} already reserved statically); route this shape to a \
                 portable kernel instead of launching",
                self.capabilities.compute_capability.0, self.capabilities.compute_capability.1,
            ))),
            Ok(None) => Ok(()),
            Ok(Some(bytes)) => {
                let bytes_i32 = i32::try_from(bytes).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: dynamic shared-memory request {bytes} exceeds i32"
                    ))
                })?;
                function
                    .set_attribute(
                        CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        bytes_i32,
                    )
                    .map_err(|error| {
                        driver_err("opting CUDA function into dynamic shared memory", error)
                    })
            }
        }
    }

    /// Build a power-of-two reduction launch that fits both the function and
    /// device thread/shared-memory limits. If the launch exceeds the legacy
    /// shared-memory limit, opt the function into the required dynamic size.
    pub fn reduction_launch_config(
        &self,
        function: &CudaFunction,
        grid_x: u32,
        preferred_threads: u32,
        bytes_per_thread: u32,
    ) -> Result<LaunchConfig> {
        let function_max_threads = function
            .max_threads_per_block()
            .map_err(|error| driver_err("querying CUDA function max threads", error))?;
        let function_max_threads = u32::try_from(function_max_threads).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep: CUDA function reported invalid max threads {function_max_threads}"
            ))
        })?;
        let static_shared_memory = function
            .shared_size_bytes()
            .map_err(|error| driver_err("querying CUDA function static shared memory", error))?;
        let static_shared_memory = u32::try_from(static_shared_memory).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep: CUDA function reported invalid static shared memory {static_shared_memory}"
            ))
        })?;
        let max_dynamic_shared_memory = self
            .capabilities
            .max_shared_memory_per_block_optin
            .saturating_sub(static_shared_memory);
        let max_threads = self
            .capabilities
            .max_threads_per_block
            .min(function_max_threads);
        let (threads, shared_mem_bytes) = reduction_launch_params(
            preferred_threads,
            max_threads,
            bytes_per_thread,
            max_dynamic_shared_memory,
        )
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep: reduction launch needs {bytes_per_thread} shared-memory bytes per \
                 thread, but device SM {}.{} allows {max_dynamic_shared_memory} dynamic bytes",
                self.capabilities.compute_capability.0, self.capabilities.compute_capability.1,
            ))
        })?;

        let default_dynamic_shared_memory = self
            .capabilities
            .max_shared_memory_per_block
            .saturating_sub(static_shared_memory);
        if shared_mem_bytes > default_dynamic_shared_memory {
            let shared_mem_bytes_i32 = i32::try_from(shared_mem_bytes).map_err(|_| {
                EpError::KernelFailed(format!(
                    "cuda_ep: dynamic shared-memory request {shared_mem_bytes} exceeds i32"
                ))
            })?;
            function
                .set_attribute(
                    CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    shared_mem_bytes_i32,
                )
                .map_err(|error| {
                    driver_err("opting CUDA function into dynamic shared memory", error)
                })?;
        }

        Ok(LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes,
        })
    }

    /// Get a [`CudaFunction`] for entry point `entry` in the NVRTC module named
    /// `module_key`, compiling `src` to PTX and loading it on first use and
    /// reusing the cached module thereafter.
    ///
    /// The compile targets the device's detected virtual compute architecture.
    /// If the installed NVRTC emits a PTX ISA newer than the driver accepts,
    /// compilation is retried for the matching real SM architecture and the
    /// resulting CUBIN is loaded instead. An NVRTC failure surfaces the compiler
    /// log via [`nvrtc_err`] (RULES.md #1).
    ///
    /// Compiler output is also persisted by [`crate::kernel_cache`], so only the
    /// first process to see a given kernel pays NVRTC for it. That matters most
    /// for decode-only kernels: they are first launched inside the first decode
    /// step, where the compile lands as a single multi-hundred-millisecond
    /// inter-token stall.
    pub fn nvrtc_function(
        &self,
        module_key: &'static str,
        src: &str,
        entry: &str,
    ) -> Result<CudaFunction> {
        require(CudaLibrary::Nvrtc).map_err(|message| {
            EpError::KernelFailed(format!(
                "cuda_ep: {message}; CPU execution remains available"
            ))
        })?;
        self.bind()?;
        let module = {
            let mut cache = self.modules.lock().expect("cuda_ep module cache poisoned");
            if let Some(m) = cache.get(module_key) {
                m.clone()
            } else {
                // Cache hits above do not query capture status. A cold load must
                // reject real capture before compilation or context mutation.
                // The process gate protects other registered captures; it is
                // not evidence that this stream is eager.
                // Loading a module into the context synchronizes the device,
                // invalidating a CUDA graph capture in progress on another
                // thread. Held across the whole compile-and-load block: the
                // NVRTC half is host work, but splitting the section would only
                // add a second gate acquisition for no benefit. See
                // `alloc_raw`.
                let _section = capture_gate::synchronizing_section();
                self.require_eager_resource_preparation(format_args!(
                    "NVRTC module '{module_key}'"
                ))?;
                let include_paths = nvrtc_include_paths();
                let m = if self.nvrtc_cubin_fallback.load(Ordering::Relaxed) {
                    self.load_nvrtc_cubin(module_key, src, &include_paths)?
                } else {
                    let ptx = self.nvrtc_ptx(module_key, src, &include_paths)?;
                    match self.context.load_module(ptx) {
                        Ok(module) => module,
                        Err(error)
                            if error.0
                                == cudarc::driver::sys::CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION =>
                        {
                            self.nvrtc_cubin_fallback.store(true, Ordering::Relaxed);
                            self.load_nvrtc_cubin(module_key, src, &include_paths)?
                        }
                        Err(error) => {
                            return Err(driver_err(
                                &format!("loading NVRTC module '{module_key}'"),
                                error,
                            ));
                        }
                    }
                };
                cache.insert(module_key, m.clone());
                m
            }
        };
        module
            .load_function(entry)
            .map_err(|e| driver_err(&format!("loading NVRTC function '{entry}'"), e))
    }

    /// Resolve a prepared raw function handle for allocation-free launches.
    pub(crate) fn nvrtc_raw_function(
        &self,
        module_key: &'static str,
        src: &str,
        entry: &str,
    ) -> Result<RawCudaFunction> {
        require(CudaLibrary::Nvrtc).map_err(|message| {
            EpError::KernelFailed(format!(
                "cuda_ep: {message}; CPU execution remains available"
            ))
        })?;
        self.bind()?;
        let module = {
            let mut cache = self
                .raw_modules
                .lock()
                .expect("cuda_ep raw module cache poisoned");
            if let Some(module) = cache.get(module_key) {
                module.clone()
            } else {
                let _section = capture_gate::synchronizing_section();
                self.require_eager_resource_preparation(format_args!(
                    "raw NVRTC module '{module_key}'"
                ))?;
                let include_paths = nvrtc_include_paths();
                let module = if self.nvrtc_cubin_fallback.load(Ordering::Relaxed) {
                    let image = self.nvrtc_cubin_image(module_key, src, &include_paths)?;
                    self.load_raw_module(module_key, image.as_ptr().cast())?
                } else {
                    let ptx = self.nvrtc_ptx(module_key, src, &include_paths)?;
                    let image = CString::new(ptx.to_src()).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "cuda_ep: loading NVRTC module '{module_key}': PTX contains a NUL byte"
                        ))
                    })?;
                    match self.load_raw_module(module_key, image.as_ptr().cast()) {
                        Ok(module) => module,
                        Err(EpError::KernelFailed(message))
                            if message.contains("CUDA_ERROR_UNSUPPORTED_PTX_VERSION") =>
                        {
                            self.nvrtc_cubin_fallback.store(true, Ordering::Relaxed);
                            let image = self.nvrtc_cubin_image(module_key, src, &include_paths)?;
                            self.load_raw_module(module_key, image.as_ptr().cast())?
                        }
                        Err(error) => return Err(error),
                    }
                };
                cache.insert(module_key, module.clone());
                module
            }
        };
        let name = CString::new(entry).expect("static kernel entry cannot contain a NUL byte");
        // SAFETY: `module` remains retained by the returned function handle.
        let function = unsafe { cudarc::driver::result::module::get_function(module.module, name) }
            .map_err(|error| driver_err(&format!("loading raw NVRTC function '{entry}'"), error))?;
        Ok(RawCudaFunction {
            function,
            _module: module,
        })
    }

    pub(super) fn load_raw_module(
        &self,
        module_key: &'static str,
        image: *const c_void,
    ) -> Result<Arc<RawCudaModule>> {
        // SAFETY: callers provide either a live NUL-terminated PTX string or a
        // live CUBIN image for the duration of this synchronous load call.
        let module =
            unsafe { cudarc::driver::result::module::load_data(image) }.map_err(|error| {
                driver_err(&format!("loading raw NVRTC module '{module_key}'"), error)
            })?;
        Ok(Arc::new(RawCudaModule {
            module,
            context: self.context.clone(),
        }))
    }

    /// PTX for `module_key`, from the on-disk cache when possible.
    ///
    /// A cached hit is returned as PTX source rather than a compiled image;
    /// both load through the same driver entry point, and the driver keeps its
    /// own PTX→SASS cache, so the only work skipped here is the NVRTC frontend.
    /// That frontend is the expensive half for this crate's templated kernels.
    pub(super) fn nvrtc_ptx(
        &self,
        module_key: &'static str,
        src: &str,
        include_paths: &[String],
    ) -> Result<cudarc::nvrtc::Ptx> {
        let key = kernel_cache::CacheKey {
            module_key,
            source: src,
            arch: &self.ptx_arch,
            include_paths,
            kind: kernel_cache::ArtifactKind::Ptx,
            nvrtc_version: kernel_cache::nvrtc_version_tag(),
        };
        if let Some(bytes) = kernel_cache::load(&key)
            && let Ok(text) = String::from_utf8(bytes)
        {
            return Ok(cudarc::nvrtc::Ptx::from_src(text));
        }
        let opts = cudarc::nvrtc::CompileOptions {
            include_paths: include_paths.to_vec(),
            options: vec![format!("--gpu-architecture={}", self.ptx_arch)],
            ..Default::default()
        };
        let started = Instant::now();
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts)
            .map_err(|e| nvrtc_err(&format!("compiling NVRTC module '{module_key}'"), e))?;
        kernel_cache::record_compile(started.elapsed());
        kernel_cache::store(&key, ptx.to_src().as_bytes());
        Ok(ptx)
    }

    pub(super) fn load_nvrtc_cubin(
        &self,
        module_key: &'static str,
        src: &str,
        include_paths: &[String],
    ) -> Result<Arc<CudaModule>> {
        let image = self.nvrtc_cubin_image(module_key, src, include_paths)?;
        self.context
            .load_module(cudarc::nvrtc::Ptx::from_binary(image))
            .map_err(|error| {
                driver_err(
                    &format!("loading NVRTC CUBIN fallback module '{module_key}'"),
                    error,
                )
            })
    }

    pub(super) fn nvrtc_cubin_image(
        &self,
        module_key: &'static str,
        src: &str,
        include_paths: &[String],
    ) -> Result<Vec<u8>> {
        let key = kernel_cache::CacheKey {
            module_key,
            source: src,
            arch: &self.cubin_arch,
            include_paths,
            kind: kernel_cache::ArtifactKind::Cubin,
            nvrtc_version: kernel_cache::nvrtc_version_tag(),
        };
        let image = match kernel_cache::load(&key) {
            Some(image) => image,
            None => {
                let started = Instant::now();
                let image = self.compile_nvrtc_cubin(module_key, src, include_paths)?;
                kernel_cache::record_compile(started.elapsed());
                kernel_cache::store(&key, &image);
                image
            }
        };
        Ok(image)
    }
}
