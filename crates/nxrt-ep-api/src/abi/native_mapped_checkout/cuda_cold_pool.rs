use super::*;
use crate::abi::{
    code::{NativeCodeImage, NativeCodePin},
    cuda_plugin::CudaPluginFactoryHandle,
};
use nxrt_memory_api::{
    AllocationReleaseOutcome, DeviceAllocator, DeviceKey, MemoryError, MemoryRole,
};
use nxrt_memory_governor::{
    ProcessMemoryManager, RegisteredMemoryAuthority, RegisteredMemoryContext,
    RegisteredMemoryHolder, RegisteredMemoryMechanism,
};
use std::{
    fmt,
    io::Write,
    path::Path,
    ptr::NonNull,
    sync::atomic::{AtomicU64, Ordering},
};

struct Factory {
    handle: NonNull<c_void>,
    scope: NativeMappedScopeV1,
    release: ReleaseCudaColdPoolV1,
    device: DeviceKey,
    _code: NativeCodePin,
}

// SAFETY: this Native factory synchronizes independent callbacks and the
// library stays loaded until its factory's final release returns.
unsafe impl Send for Factory {}
unsafe impl Sync for Factory {}

impl fmt::Debug for Factory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Native CUDA cold pool")
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl Drop for Factory {
    fn drop(&mut self) {
        unsafe { (self.release)(self.handle.as_ptr(), &self.scope) };
    }
}

impl DeviceAllocator for Factory {
    fn allocate(&self, bytes: usize, _: usize) -> std::result::Result<NonNull<u8>, MemoryError> {
        Err(MemoryError::InvalidRequest {
            tier: "device",
            requested: bytes as u64,
            reason: "this registered CUDA allocator accepts only its enrolled Native cold checkout",
        })
    }

    unsafe fn release(&self, _: NonNull<u8>, _: usize, _: usize) -> AllocationReleaseOutcome {
        AllocationReleaseOutcome::failed("release this CUDA handle by its Native owner receipt")
    }

    fn device(&self) -> DeviceKey {
        self.device
    }
}

/// Retires only the context and mechanism established by this bootstrap, not
/// the surrounding authority/holder. A mapped-pool owner retains it until
/// disposal, so this cleanup runs after the pool's binding and lease drop.
struct Registration {
    manager: ProcessMemoryManager,
    context: RegisteredMemoryContext,
    mechanism: Option<RegisteredMemoryMechanism>,
    _factory: Arc<Factory>,
    _funding: Option<crate::resources::ResourceFunding>,
}

impl fmt::Debug for Registration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Native CUDA pool registration")
            .field("factory", &self._factory)
            .finish_non_exhaustive()
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let result = (|| {
            if let Some(mechanism) = &self.mechanism {
                self.manager.retire(mechanism)?;
                self.manager.remove_mechanism(mechanism)?;
            }
            self.manager.remove_provider_context(&self.context)
        })();
        if let Err(error) = result {
            let _ = writeln!(
                std::io::stderr().lock(),
                "Native CUDA cold pool could not retire its registration: {error}; retain the original context until its owners are settled"
            );
        }
    }
}

/// Explicit opt-in Native factory for one actual CUDA physical granule. It
/// owns the real provider context and cannot allocate through ordinary V1.
pub struct CudaHostFundedColdPool {
    checkout: NativeMappedCheckout,
    request: NativeMappedRequestV1,
}

struct ComputeEnrollment<'a> {
    factory: &'a CudaPluginFactoryHandle,
    funding: Option<crate::resources::ResourceFunding>,
}

impl CudaHostFundedColdPool {
    /// # Safety
    /// `path` must select a trusted CUDA Native plugin. It must implement the
    /// cold bootstrap contract on the device selected by `authority`.
    pub unsafe fn open(
        path: &Path,
        manager: &ProcessMemoryManager,
        authority: &RegisteredMemoryAuthority,
        holder: &RegisteredMemoryHolder,
        enable_lending: bool,
    ) -> Result<Self> {
        unsafe { Self::open_granules(path, manager, authority, holder, enable_lending, 1) }
    }

    /// # Safety
    /// Same trusted plugin requirement as [`Self::open`].
    pub unsafe fn open_granules(
        path: &Path,
        manager: &ProcessMemoryManager,
        authority: &RegisteredMemoryAuthority,
        holder: &RegisteredMemoryHolder,
        enable_lending: bool,
        granules: usize,
    ) -> Result<Self> {
        unsafe {
            Self::open_scope(
                path,
                manager,
                authority,
                holder,
                enable_lending,
                granules,
                None,
            )
        }
    }

    /// Create a mapped scope paired with this exact configured compute factory.
    pub fn open_for_compute(
        factory: &CudaPluginFactoryHandle,
        manager: &ProcessMemoryManager,
        authority: &RegisteredMemoryAuthority,
        holder: &RegisteredMemoryHolder,
        granules: usize,
    ) -> Result<Self> {
        Self::open_funded(factory, manager, authority, holder, granules, None)
    }

    pub(crate) fn open_funded(
        factory: &CudaPluginFactoryHandle,
        manager: &ProcessMemoryManager,
        authority: &RegisteredMemoryAuthority,
        holder: &RegisteredMemoryHolder,
        granules: usize,
        funding: Option<crate::resources::ResourceFunding>,
    ) -> Result<Self> {
        if granules < 2 {
            return Err(failure(
                "open dense backing",
                "the configured compute scope needs a multi-granule virtual reservation",
            ));
        }
        let (_, library) = factory.factory_parts();
        match (&library.governed_device, authority.memory_authority_id()) {
            (Some(memory), Some(registered)) if memory.authority_id() == registered => {}
            _ => {
                return Err(failure(
                    "open dense backing",
                    "enroll the pool with the same registered Device memory authority used to configure the compute factory",
                ));
            }
        }
        // The factory already owns a trusted loaded CUDA plugin.
        unsafe {
            Self::open_scope(
                factory.plugin_path(),
                manager,
                authority,
                holder,
                true,
                granules,
                Some(ComputeEnrollment { factory, funding }),
            )
        }
    }

    unsafe fn open_scope(
        path: &Path,
        manager: &ProcessMemoryManager,
        authority: &RegisteredMemoryAuthority,
        holder: &RegisteredMemoryHolder,
        enable_lending: bool,
        granules: usize,
        compute: Option<ComputeEnrollment<'_>>,
    ) -> Result<Self> {
        if !(1..=nxrt_memory_governor::MAX_MAPPED_BATCH_GRANULES).contains(&granules) {
            return Err(failure(
                "create CUDA pool",
                "invalid bounded reservation granule count",
            ));
        }
        if !enable_lending {
            return Err(failure(
                "create CUDA pool",
                "explicitly enable lending for the Native cold factory",
            ));
        }
        manager
            .validate_mapped_pool_authority(authority, holder)
            .map_err(host_error)?;
        let device = authority.device();
        let image = if let Some(compute) = &compute {
            Arc::clone(&compute.factory.factory_parts().1.image)
        } else {
            NativeCodeImage::new(unsafe { libloading::Library::new(path) }.map_err(|error| {
                failure(
                    "open CUDA factory",
                    &format!("cannot load {}: {error}", path.display()),
                )
            })?)
        };
        let library = image.library();
        // Resolve every required slot before creating the provider context.
        // Never fall back to a governed V1 factory for this explicit route.
        let create =
            unsafe { load::<CreateCudaColdPoolV1>(library, CREATE_CUDA_COLD_POOL_SYMBOL) }?;
        let enroll =
            unsafe { load::<EnrollCudaColdPoolV1>(library, ENROLL_CUDA_COLD_POOL_SYMBOL) }?;
        let release =
            unsafe { load::<ReleaseCudaColdPoolV1>(library, RELEASE_CUDA_COLD_POOL_SYMBOL) }?;
        let query = unsafe {
            load::<QueryNativeMappedCheckoutV1>(library, NATIVE_MAPPED_CHECKOUT_V1_SYMBOL)
        }?;
        // The last cold-factory release may defer VA/context cleanup until a
        // capture drains, so the callback image must remain resident.
        let code = image.retain_for_callback()?;
        static NEXT_ENROLLMENT: AtomicU64 = AtomicU64::new(1);
        let authority_stamp = NEXT_ENROLLMENT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| {
                failure(
                    "create CUDA pool",
                    "enrollment generations are exhausted; restart the process",
                )
            })?;
        let mut bootstrap = CudaColdPoolBootstrapV1::query();
        bootstrap.granules = granules;
        let compute_factory = compute.as_ref().map_or(std::ptr::null_mut(), |compute| {
            compute.factory.factory_parts().0.factory
        });
        bootstrap.compute_factory = compute_factory;
        let status = unsafe { create(device.index, authority_stamp, &mut bootstrap) };
        let factory = NonNull::new(bootstrap.factory).map(|handle| {
            Arc::new(Factory {
                handle,
                scope: bootstrap.scope,
                release,
                device,
                _code: code,
            })
        });
        if status != 0 {
            return Err(status_error("reserve CUDA pool", status));
        }
        let factory = factory
            .ok_or_else(|| failure("reserve CUDA pool", "provider returned no factory owner"))?;
        if bootstrap.version != NATIVE_MAPPED_CHECKOUT_V1_VERSION
            || bootstrap.struct_size != size_of::<CudaColdPoolBootstrapV1>() as u32
            || !bootstrap.scope.is_valid()
            || bootstrap.scope.authority_generation != authority_stamp
            || bootstrap.request.allocation == 0
            || bootstrap.request.allocation_generation == 0
            || bootstrap.request.offset != 0
            || bootstrap.request.bytes == 0
            || bootstrap.granules != granules
            || bootstrap.compute_factory != compute_factory
        {
            return Err(failure(
                "reserve CUDA pool",
                "provider returned an invalid reservation or different enrollment generation",
            ));
        }
        let context = manager
            .register_provider_context(device, "Native CUDA cold pool context", factory.clone())
            .map_err(|error| host_error(error.into()))?;
        let mut registration = Registration {
            manager: manager.clone(),
            context,
            mechanism: None,
            _factory: factory.clone(),
            _funding: compute.as_ref().and_then(|compute| compute.funding.clone()),
        };
        let mechanism = manager
            .register_allocator(
                &registration.context,
                authority,
                "Native CUDA cold pool allocator",
                factory.clone(),
            )
            .map_err(host_error)?;
        registration.mechanism = Some(mechanism.clone());
        let registration = Arc::new(registration);
        let binding = manager.bind_registered(&mechanism).map_err(host_error)?;
        let pool = Arc::new(
            binding
                .register_mapped_pool(holder, MemoryRole::KvCache, bootstrap.request.bytes)
                .map_err(host_error)?,
        );
        let status = unsafe { enroll(factory.handle.as_ptr(), &bootstrap.scope) };
        if status != 0 {
            return Err(status_error("enroll CUDA pool", status));
        }
        let checkout = unsafe {
            NativeMappedCheckout::negotiate(
                factory.handle.as_ptr(),
                Some(query),
                bootstrap.scope,
                pool,
                registration.clone(),
            )
        }?
        .ok_or_else(|| {
            failure(
                "enroll CUDA pool",
                "enrolled provider refused the Native checkout protocol",
            )
        })?;
        if compute.is_some() && checkout.0.dense.pin.is_none() {
            return Err(failure(
                "enroll dense backing",
                "the paired CUDA factory does not support dense ownership; install a compatible Native plugin",
            ));
        }
        Ok(Self {
            checkout,
            request: bootstrap.request,
        })
    }

    pub fn request(&self) -> NativeMappedRequestV1 {
        self.request
    }

    pub fn checkout(&self, request: NativeMappedRequestV1) -> Result<NativeMappedResult> {
        self.checkout.checkout(request)
    }

    pub fn checkout_batch(&self, request: &[NativeBatchGranuleV1]) -> Result<NativeBatchResult> {
        self.checkout.checkout_batch(request)
    }

    pub fn mapped_bytes(&self) -> u64 {
        self.checkout.0.pool.mapped_bytes()
    }

    pub(in crate::abi) fn transport(&self) -> &NativeMappedCheckout {
        &self.checkout
    }

    /// Retry disposal of dropped dense buffers after outstanding pool work or
    /// capture has finished. An error leaves the original ownership charged.
    pub fn drain_released_dense_backing(&self) -> Result<()> {
        self.checkout.drain_released_dense_backing()
    }
}

unsafe fn load<T: Copy>(library: &libloading::Library, name: &[u8]) -> Result<T> {
    unsafe { library.get::<T>(name) }
        .map(|slot| *slot)
        .map_err(|error| {
            let name = String::from_utf8_lossy(&name[..name.len() - 1]);
            failure(
                "open CUDA factory",
                &format!("{name} unavailable: {error}; select a Native cold-checkout plugin build"),
            )
        })
}
