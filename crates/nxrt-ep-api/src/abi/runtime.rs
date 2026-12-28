use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use nxrt_api as ort;

use super::ffi_helpers::MAX_PLUGIN_THREAD_STATES;
use super::host::{
    HostKernelContext, check_compute_status, check_status, ort_api_base, release_status,
};
use super::memory_info;
use crate::error::{EpError, Result};
use crate::kernel::{ARG_BYTES, ARG_DEVICE, ARG_FLOPS, CAT_KERNEL_WORKER, Kernel};
use crate::tensor::{TensorMut, TensorView};

pub(super) struct PluginRuntime {
    // Original payload/OrtValue owners survive Drop's ReleaseNodeComputeInfos,
    // ReleaseEp, and ReleaseFactory, as well as every KernelShared ReleaseState.
    pub(super) initializer_owners: Vec<Arc<super::host::HostInitializer>>,
    pub(super) path: std::path::PathBuf,
    // Kept as a lifetime anchor for every function pointer and plugin object released in Drop.
    pub(super) lib: Arc<super::code::NativeCodeImage>,
    pub(super) factory: *mut ort::OrtEpFactory,
    pub(super) ep: *mut ort::OrtEp,
    pub(super) release_factory:
        Option<unsafe extern "C" fn(*mut ort::OrtEpFactory) -> *mut ort::OrtStatus>,
    pub(super) compute_infos: Vec<Vec<*mut ort::OrtNodeComputeInfo>>,
    pub(super) registered_device: Option<super::device::RegisteredDevice>,
    pub(super) device: Option<super::device::DeviceBoundary>,
}

unsafe impl Send for PluginRuntime {}
unsafe impl Sync for PluginRuntime {}

#[derive(PartialEq, Eq)]
enum PluginLoadPurpose {
    Ordinary,
    DeviceBatch,
    DeviceProposals,
}

impl PluginRuntime {
    pub(super) fn load_from_library(
        library: &super::PluginLibrary,
        registration_name: Option<&CStr>,
    ) -> Result<Self> {
        Self::load(library, registration_name, PluginLoadPurpose::Ordinary)
    }

    pub(super) fn load_for_device_batch(
        library: &super::PluginLibrary,
        registration_name: Option<&CStr>,
    ) -> Result<Self> {
        Self::load(library, registration_name, PluginLoadPurpose::DeviceBatch)
    }

    pub(super) fn load_for_device_proposals(
        library: &super::PluginLibrary,
        registration_name: Option<&CStr>,
    ) -> Result<Self> {
        Self::load(
            library,
            registration_name,
            PluginLoadPurpose::DeviceProposals,
        )
    }

    /// Registration selects and owns the hardware descriptor used both for
    /// compiled model validation and for execution. It never creates an EP.
    pub(super) fn registered_factory(
        library: &super::PluginLibrary,
        registration_name: Option<&CStr>,
    ) -> Result<Self> {
        let mut runtime = Self::create_factory(library, registration_name)?;
        if !library.contract.host_accessible() {
            if unsafe { (*runtime.factory).ort_version_supported } < 23 {
                return Err(runtime.load_error(
                    "Native device execution requires ORT EP ABI 1.23 or newer for allocator and transfer callbacks; upgrade the plugin or select the Host profile",
                ));
            }
            if runtime.release_factory.is_none()
                || unsafe { (*runtime.factory).ReleaseEp }.is_none()
            {
                return Err(runtime.load_error(
                    "Native device execution requires ReleaseEpFactory and ReleaseEp to own device lifetimes; use a complete device plugin",
                ));
            }
            let registration =
                super::device::RegisteredDevice::open(&runtime, library.contract.candidate())?;
            if let Some(memory) = library.contract.governed_memory()
                && registration.ordinal() != memory.ordinal()
            {
                return Err(runtime.load_error(&format!(
                    "governed device {} registered device {}; bind the factory to the selected device allocator",
                    memory.ordinal(),
                    registration.ordinal()
                )));
            }
            runtime.registered_device = Some(registration);
        }
        Ok(runtime)
    }

    pub(super) fn hardware(&self) -> *const ort::OrtHardwareDevice {
        self.registered_device.as_ref().map_or_else(
            super::device::cpu_hardware_device,
            super::device::RegisteredDevice::hardware,
        )
    }

    fn load(
        library: &super::PluginLibrary,
        registration_name: Option<&CStr>,
        purpose: PluginLoadPurpose,
    ) -> Result<Self> {
        let library_path = &library.path;
        let mut runtime = Self::registered_factory(library, registration_name)?;
        let hardware = [runtime.hardware()];
        let metadata = [ptr::null()];
        let factory_ep_name = unsafe { (*runtime.factory).GetName }.and_then(|get_name| {
            let ptr = unsafe { get_name(runtime.factory) };
            (!ptr.is_null())
                .then(|| unsafe { CStr::from_ptr(ptr) }.to_str().ok())
                .flatten()
        });
        // Governed Native factories use compiled regions, whether they use
        // the configured entry point or the legacy governed entry point.
        let session_options = library
            .session_options
            .clone()
            .with_ep_prefix(factory_ep_name)
            .with_native_marker(
                super::STAGED_DEVICE_PARTITIONS,
                library.contract.stages_device_io(),
            )
            .with_native_marker(
                super::NATIVE_COMPILE_ONLY,
                library.contract.governed_memory().is_some(),
            )
            .with_native_marker(
                super::DEVICE_REGION_PROPOSALS_ONLY,
                purpose == PluginLoadPurpose::DeviceProposals
                    && library.contract.governed_memory().is_some(),
            );
        // SAFETY: the aligned arrays, immutable options and EP out-pointer
        // remain live for this synchronous CreateEp call.
        let mut ep = ptr::null_mut();
        let status = unsafe {
            let create_ep = (*runtime.factory)
                .CreateEp
                .ok_or_else(|| EpError::EpLoadFailed {
                    path: library_path.to_path_buf(),
                    reason: "OrtEpFactory.CreateEp is null; use a complete plugin EP factory"
                        .into(),
                })?;
            create_ep(
                runtime.factory,
                hardware.as_ptr(),
                metadata.as_ptr(),
                hardware.len(),
                session_options.as_ort(),
                super::host::host_default_logger(),
                &mut ep,
            )
        };
        check_status(library_path, "OrtEpFactory.CreateEp", status)?;
        if ep.is_null() {
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: "OrtEpFactory.CreateEp returned a null EP; check plugin Host-device support and session options".into(),
            });
        }
        if !ep.is_aligned() {
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "OrtEpFactory.CreateEp returned a misaligned OrtEp pointer ({ep:p}, required alignment {}); return a properly aligned OrtEp struct",
                    std::mem::align_of::<ort::OrtEp>()
                ),
            });
        }
        runtime.ep = ep;
        if purpose == PluginLoadPurpose::DeviceBatch
            && unsafe { (*ep).ReleaseNodeComputeInfos }.is_none()
        {
            return Err(runtime.load_error(
                "selected Device regions require ReleaseNodeComputeInfos for rollback; use a plugin that releases compiled groups",
            ));
        }
        if let Some(registration) = &runtime.registered_device {
            let explicit = runtime.default_memory_device()?;
            let info = registration.resolve(explicit).ok_or_else(|| runtime.load_error(
                &format!("default memory {explicit:?} does not match a registered device allocator (including alignment); use a plugin that registers its device default with EpDevice_AddAllocatorInfo"),
            ))?;
            // Stream support is a factory capability. Resolve it once while
            // registration owns the factory, before publishing the runtime.
            // SAFETY: the factory and its callback are pinned by this runtime.
            let stream_aware = unsafe { (*runtime.factory).IsStreamAware }
                .is_some_and(|query| unsafe { query(runtime.factory) });
            let access = library.contract.device_access().ok_or_else(|| runtime.load_error(
                "Device registration requires explicit storage access. Select a Device factory before registering an allocator",
            ))?;
            runtime.device = Some(super::device::DeviceBoundary::new(
                info,
                stream_aware,
                access,
            ));
        } else {
            runtime.require_host_memory_boundary()?;
        }
        Ok(runtime)
    }

    pub(super) fn load_error(&self, reason: &str) -> EpError {
        EpError::EpLoadFailed {
            path: self.path.clone(),
            reason: reason.into(),
        }
    }

    pub(super) fn supports_device_stream(&self) -> bool {
        self.device
            .as_ref()
            .is_some_and(|boundary| boundary.stream_aware)
    }

    fn default_memory_device(&self) -> Result<Option<memory_info::MemoryDevice>> {
        if unsafe { (*self.ep).ort_version_supported } < 27 {
            return Ok(None);
        }
        let Some(get_default) = (unsafe { (*self.ep).GetDefaultMemoryDevice }) else {
            return Ok(None);
        };
        let mut device = ptr::null();
        let status = unsafe { get_default(self.ep, &mut device) };
        check_status(&self.path, "OrtEp.GetDefaultMemoryDevice", status)?;
        if device.is_null() {
            return Ok(None);
        }
        memory_info::memory_device(device).map(Some).ok_or_else(|| self.load_error(
            "plugin returned an unknown default memory descriptor; create it through Native's OrtApi",
        ))
    }

    fn require_host_memory_boundary(&self) -> Result<()> {
        let host = memory_info::host_cpu_memory_device();
        if let Some(desc) = self.default_memory_device()?.filter(|&desc| desc != host) {
            return Err(self.load_error(&format!(
                "plugin selected non-Host default memory {desc:?}; the Native Host profile exposes only {host:?}. Select the plugin's Host boundary or explicitly opt in to Native device execution"
            )));
        }
        Ok(())
    }

    fn create_factory(
        library: &super::PluginLibrary,
        registration_name: Option<&CStr>,
    ) -> Result<Self> {
        let library_path = &library.path;
        let lib = Arc::clone(&library.image);
        type CreateEpFactories = unsafe extern "C" fn(
            *const c_char,
            *const ort::OrtApiBase,
            *const ort::OrtLogger,
            *mut *mut ort::OrtEpFactory,
            usize,
            *mut usize,
        ) -> *mut ort::OrtStatus;
        type ReleaseEpFactory = unsafe extern "C" fn(*mut ort::OrtEpFactory) -> *mut ort::OrtStatus;
        // SAFETY: Optional release symbol from the same plugin ABI.
        let release_factory = unsafe {
            lib.library()
                .get::<ReleaseEpFactory>(b"ReleaseEpFactory")
                .ok()
                .map(|symbol| *symbol)
        };
        let mut factories: [*mut ort::OrtEpFactory; 1] = [ptr::null_mut()];
        let mut num_factories = 0usize;
        let name_ptr = registration_name.map_or(ptr::null(), CStr::as_ptr);
        let action = if let Some(create_configured) = lib.extensions().create_configured_factory {
            let error = |reason| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason,
            };
            if library.contract.governed_memory().is_some() && release_factory.is_none() {
                return Err(error("Native governed factories require ReleaseEpFactory; use a plugin that can tear down its factory and leases".into()));
            }
            let entries = &library.session_options.pre_factory;
            let (keys, values): (Vec<_>, Vec<_>) = entries
                .iter()
                .map(|(key, value)| (key.as_ptr(), value.as_ptr()))
                .unzip();
            let governed_abi = library
                .contract
                .governed_memory()
                .map(super::GovernedDeviceMemory::abi);
            let governed_ptr = governed_abi.as_ref().map_or(ptr::null(), ptr::from_ref);
            let _pin = if library.contract.governed_memory().is_some() {
                Some(lib.retain_for_callback()?)
            } else {
                None
            };
            // SAFETY: `governed_ptr` (if non-null), `keys`, `values`, and `factories[0]`
            // remain valid for the duration of this synchronous FFI call.
            let status = unsafe {
                create_configured(
                    governed_ptr,
                    name_ptr,
                    ort_api_base(),
                    keys.as_ptr(),
                    values.as_ptr(),
                    keys.len(),
                    &mut factories[0],
                )
            };
            if let Err(error) =
                check_status(library_path, "nxrt_ep_create_configured_factory_v1", status)
            {
                if let Some(release) = release_factory
                    && !factories[0].is_null()
                {
                    release_status(unsafe { release(factories[0]) });
                }
                return Err(error);
            }
            num_factories = usize::from(!factories[0].is_null());
            "nxrt_ep_create_configured_factory_v1"
        } else if let Some(memory) = library.contract.governed_memory() {
            let error = |reason| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason,
            };
            let create = lib
                .extensions()
                .create_governed_factory
                .ok_or_else(|| error(
                    "governed factory requires nxrt_ep_create_governed_factory_v1 (via nxrt_ep_query_extensions_v1 or direct symbol); use a plugin with Native governed allocation support".into(),
                ))?;
            if release_factory.is_none() {
                return Err(error("Native governed factories require ReleaseEpFactory; use a plugin that can tear down its factory and leases".into()));
            }
            apply_pre_factory_options(library)?;
            // Even failed construction can retire backing asynchronously.
            let _pin = lib.retain_for_callback()?;
            let status =
                unsafe { create(&memory.abi(), name_ptr, ort_api_base(), &mut factories[0]) };
            if let Err(error) =
                check_status(library_path, "nxrt_ep_create_governed_factory_v1", status)
            {
                if let Some(release) = release_factory
                    && !factories[0].is_null()
                {
                    release_status(unsafe { release(factories[0]) });
                }
                return Err(error);
            }
            num_factories = usize::from(!factories[0].is_null());
            "nxrt_ep_create_governed_factory_v1"
        } else {
            // SAFETY: Symbol type matches ONNX Runtime's plugin EP C ABI.
            let create = unsafe { lib.library().get::<CreateEpFactories>(b"CreateEpFactories") }.map_err(|err| {
                EpError::EpLoadFailed {
                    path: library_path.to_path_buf(),
                    reason: format!(
                        "CreateEpFactories symbol was not found ({err}); fix by using an ONNX Runtime plugin-EP library built against the plugin EP C ABI"
                    ),
                }
            })?;
            apply_pre_factory_options(library)?;
            // SAFETY: Output pointers reference live stack storage and API base is static.
            let status = unsafe {
                create(
                    name_ptr,
                    ort_api_base(),
                    super::host::host_default_logger(),
                    factories.as_mut_ptr(),
                    factories.len(),
                    &mut num_factories,
                )
            };
            check_status(library_path, "CreateEpFactories", status)?;
            "CreateEpFactories"
        };
        if num_factories == 0 || factories[0].is_null() {
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "{action} returned no factories; check that the plugin supports this platform, factory profile and ABI version"
                ),
            });
        }
        let factory = factories[0];
        let supported_version = unsafe { (*factory).ort_version_supported };
        if supported_version == 0 || supported_version > ort::ORT_API_VERSION {
            if let Some(release_factory) = release_factory {
                // SAFETY: The factory was returned by CreateEpFactories and the
                // optional release callback was resolved from that same library.
                let status = unsafe { release_factory(factory) };
                release_status(status);
            }
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "plugin factory requires ORT API version {supported_version}, but this host supports version {}; fix by using a plugin built for a compatible ORT plugin-EP ABI",
                    ort::ORT_API_VERSION
                ),
            });
        }
        Ok(Self {
            path: library_path.to_path_buf(),
            lib,
            factory,
            ep: ptr::null_mut(),
            release_factory,
            compute_infos: Vec::new(),
            initializer_owners: Vec::new(),
            registered_device: None,
            device: None,
        })
    }
}

pub(super) fn apply_pre_factory_options(library: &super::PluginLibrary) -> Result<()> {
    let entries = &library.session_options.pre_factory;
    if entries.is_empty() {
        return Ok(());
    }
    let configure = library
        .image
        .extensions()
        .configure
        .ok_or_else(|| EpError::EpLoadFailed {
            path: library.path.clone(),
            reason: "pre-factory options require a plugin exporting nxrt_ep_configure_v1 (via nxrt_ep_query_extensions_v1 or direct symbol); use a compatible plugin or remove the nxrt.pre_factory entries".into(),
        })?;
    let (keys, values): (Vec<_>, Vec<_>) = entries
        .iter()
        .map(|(key, value)| (key.as_ptr(), value.as_ptr()))
        .unzip();
    let code = unsafe { configure(keys.as_ptr(), values.as_ptr(), keys.len()) };
    if code != 0 {
        return Err(EpError::EpLoadFailed {
            path: library.path.clone(),
            reason: format!(
                "plugin rejected pre-factory options {:?} (status {code}); check the plugin's supported keys, value formats and build features",
                entries.keys().collect::<Vec<_>>()
            ),
        });
    }
    Ok(())
}

impl Drop for PluginRuntime {
    fn drop(&mut self) {
        // SAFETY: Release callbacks belong to the plugin objects this runtime
        // owns, and the dynamic library is still loaded while they run.
        unsafe {
            if !self.ep.is_null()
                && !self.compute_infos.is_empty()
                && let Some(release_infos) = (*self.ep).ReleaseNodeComputeInfos
            {
                for batch in self.compute_infos.iter_mut().rev() {
                    release_infos(self.ep, batch.as_mut_ptr(), batch.len());
                }
            }
            if !self.ep.is_null()
                && let Some(release_ep) = (*self.factory).ReleaseEp
            {
                release_ep(self.factory, self.ep);
            }
            self.registered_device.take();
            if let Some(release_factory) = &self.release_factory {
                let st = release_factory(self.factory);
                if !st.is_null() {
                    release_status(st);
                }
            }
        }
    }
}

pub(super) struct PluginKernelShared {
    pub(super) runtime: Arc<PluginRuntime>,
    pub(super) info: *mut ort::OrtNodeComputeInfo,
    pub(super) semantic_state: super::semantic_state::Declaration,
    pub(super) compute_context: super::host::HostNodeComputeContext,
    pub(super) create_state: unsafe extern "C" fn(
        *mut ort::OrtNodeComputeInfo,
        *mut ort::OrtNodeComputeContext,
        *mut *mut c_void,
    ) -> *mut ort::OrtStatus,
    pub(super) compute: unsafe extern "C" fn(
        *mut ort::OrtNodeComputeInfo,
        *mut c_void,
        *mut ort::OrtKernelContext,
    ) -> *mut ort::OrtStatus,
    pub(super) release_state:
        Option<unsafe extern "C" fn(*mut ort::OrtNodeComputeInfo, *mut c_void)>,
    /// Plugin state, one per thread that has executed this kernel.
    ///
    /// Per-thread because a plugin may be thread-affine -- the MLX one is, and
    /// reusing its state from a second thread fails on the next token. The
    /// entries are bounded by [`MAX_PLUGIN_THREAD_STATES`]: the decode path
    /// uses a small fixed set of threads, so exceeding it means threads are
    /// being created per call, and quietly accumulating plugin state for each
    /// would be a leak that only shows up as memory growth much later.
    pub(super) states: Mutex<HashMap<std::thread::ThreadId, *mut c_void>>,
    pub(super) index: usize,
    pub(super) calls: AtomicU64,
    pub(super) device_label: Arc<str>,
    pub(super) ports: CompiledPorts,
    pub(super) host_provider: Arc<dyn crate::ExecutionProvider>,
    pub(super) resource_domain: Option<crate::resources::ResourceDomain>,
    // Bound once for a selected region. Ordinary per-call Host kernels
    // continue to use the envelope from their caller.
    pub(super) bound_resources: Option<Arc<crate::resources::ExecutionResources>>,
    pub(super) scratch_peak: Arc<AtomicUsize>,
    pub(super) input_bindings: super::host::CompiledInputBindings,
    pub(super) context_scratch: Mutex<Vec<super::host::HostContextScratch>>,
}

unsafe impl Send for PluginKernelShared {}
unsafe impl Sync for PluginKernelShared {}

/// A claim has exactly one allocation strategy. Device geometry describes
/// its ports, while access and synchronization belong to the live runtime.
#[derive(Clone)]
pub(super) enum CompiledPorts {
    Host,
    KernelSized(Vec<nxrt_ir::DataType>),
    Device(super::device::DeviceGeometry),
}

impl CompiledPorts {
    pub(super) fn device(&self) -> Option<&super::device::DeviceGeometry> {
        match self {
            Self::Device(geometry) => Some(geometry),
            _ => None,
        }
    }

    fn kernel_sized(&self) -> Option<&[nxrt_ir::DataType]> {
        match self {
            Self::KernelSized(dtypes) => Some(dtypes),
            _ => None,
        }
    }
}

impl PluginKernelShared {
    pub(super) fn resident_geometry(&self) -> Result<&super::device::DeviceGeometry> {
        use super::device::{DeviceAccess, kernel_error};
        let boundary = self.runtime.device.as_ref().ok_or_else(|| kernel_error(
            "resident invocation requires an opted-in Device plan; select a registered Device factory",
        ))?;
        if boundary.access != DeviceAccess::Resident {
            return Err(kernel_error(
                "staged Device partitions do not expose resident tensors or external bindings; use the strict Device profile",
            ));
        }
        self.ports.device().ok_or_else(|| kernel_error(
            "resident bindings require compiled Device ports; recompile the region with its original Device factory",
        ))
    }

    pub(super) fn bind_resources(
        &mut self,
        resources: Arc<crate::resources::ExecutionResources>,
    ) -> Result<()> {
        if self.bound_resources.is_some() {
            return Err(super::device::kernel_error(
                "this plugin kernel already has a resource envelope. Compile a fresh program to change scopes",
            ));
        }
        if !self
            .resource_domain
            .as_ref()
            .is_some_and(|domain| resources.uses_domain(domain))
        {
            return Err(super::device::kernel_error(
                "Plugin execution resources require the compiled program's governed model domain. Prepare scopes with the original Host provider",
            ));
        }
        self.bound_resources = Some(resources);
        Ok(())
    }

    pub(super) fn call_create_state(&self, state: &mut *mut c_void) -> ort::OrtStatusPtr {
        // The ABI gives CreateState a mutable handle, but the host context
        // only exposes the immutable fused name during this call.
        let context = ptr::from_ref(&self.compute_context).cast_mut().cast();
        unsafe { (self.create_state)(self.info, context, state) }
    }
}

impl Drop for PluginKernelShared {
    /// Release every per-thread state.
    ///
    /// Known limitation: these are released on whichever thread drops the
    /// session, not on the thread that created each one. For a plugin that is
    /// merely thread-affine for *execution* that is fine, and it is what the
    /// one plugin exercised here does; for a plugin whose teardown is also
    /// thread-affine it is not, and the fix is to own the executing threads so
    /// each state can be released on its own. Left as is because the executor
    /// does not own those threads today, and leaking state instead would be a
    /// worse trade.
    fn drop(&mut self) {
        if let Some(release_state) = self.release_state
            && let Ok(states) = self.states.get_mut()
        {
            for (_, state) in states.drain() {
                // SAFETY: each state was returned by this compute-info's
                // CreateState and is released before PluginRuntime releases
                // the compute infos.
                unsafe { release_state(self.info, state) };
            }
        }
    }
}

/// A native-runtime kernel backed by an ORT plugin `OrtNodeComputeInfo`.
#[derive(Clone)]
pub struct PluginCompiledKernel {
    pub(super) shared: Arc<PluginKernelShared>,
}

/// An invocation bound to one compiled Device kernel and one output policy.
/// Preparation does not allocate Device buffers or publish logical state.
pub struct PreparedDeviceInvocation {
    kernel: PluginCompiledKernel,
    host_slots: Box<[usize]>,
}

/// One checked input/output geometry borrowed from a prepared resident call.
/// All uploads and dispatches through this handle use the same symbol binding.
pub struct ResolvedDeviceInvocation<'a> {
    shared: &'a Arc<PluginKernelShared>,
    partition: std::borrow::Cow<'a, super::device::Partition>,
}

impl ResolvedDeviceInvocation<'_> {
    /// Check an immutable tensor against a compiled port before planning a
    /// share or bridge. Ownership is checked on the issuing runtime. This
    /// performs no transfer and does not reserve either stream.
    pub fn check_input_source(
        &self,
        slot: usize,
        source: &super::PluginDeviceStream,
        tensor: &super::PluginDeviceTensor,
    ) -> Result<()> {
        source.check_input_source(tensor, &self.partition, slot)
    }

    /// Exact output loan sizes in compiled port order.
    pub fn output_bytes(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.partition.output_bytes()
    }

    /// Seed an input, reusing a supplied exact backing or allocating on a miss.
    /// The exact runtime's stream owns one reusable synchronous Host upload
    /// workspace. Empty symbolic seeds reserve a token without copying bytes.
    pub fn upload_input(
        &self,
        stream: &super::PluginDeviceStream,
        slot: usize,
        bytes: &[u8],
        loan: &mut Option<super::PluginDeviceAllocation>,
    ) -> Result<super::PluginDeviceTensor> {
        let storage = super::device::ResidentUploadStorage::reuse(loan);
        super::device::upload_resident_input(
            self.shared,
            &self.partition,
            slot,
            bytes,
            storage,
            Some(stream),
        )
    }

    /// Upload a retained, aligned Host input using this runtime's reusable
    /// allocator and synchronous transfer. Supply an exact loan or leave
    /// it empty for allocation. A successful copy releases the
    /// Host owner immediately. An uncertain copy quarantines both endpoints.
    pub fn upload_retained_input(
        &self,
        stream: &super::PluginDeviceStream,
        slot: usize,
        bytes: crate::HostOutputBytes,
        loan: &mut Option<super::PluginDeviceAllocation>,
    ) -> Result<super::PluginDeviceTensor> {
        super::device::upload_retained_input(
            self.shared,
            &self.partition,
            slot,
            bytes,
            super::device::ResidentUploadStorage::reuse(loan),
            Some(stream),
        )
    }

    /// Prepare one fenced invocation with dynamic scratch outside capture.
    /// Supply exclusive loans from an earlier completed run, or an empty Vec.
    /// Every request is rechecked against the current byte limit. Only the
    /// matching prefix is reused. A changed suffix is allocated on demand.
    /// Preparation takes the output and scratch loans only after admission.
    pub fn prepare_budgeted_dispatch(
        &self,
        stream: &super::PluginDeviceStream,
        inputs: &[&super::PluginDeviceTensor],
        outputs: &mut Vec<super::PluginDeviceAllocation>,
        scratch: &mut Vec<super::PluginDeviceAllocation>,
        scratch_byte_limit: usize,
    ) -> Result<super::PreparedBudgetedDispatch> {
        self.prepare(
            stream,
            inputs
                .iter()
                .map(|&input| super::DeviceDispatchInput::Resident(input)),
            outputs,
            super::device::DispatchWorkspace::Budgeted {
                loans: scratch,
                byte_limit: scratch_byte_limit,
            },
        )
        .map(super::PreparedBudgetedDispatch::new)
    }

    fn prepare<'a>(
        &self,
        stream: &super::PluginDeviceStream,
        inputs: impl ExactSizeIterator<Item = super::DeviceDispatchInput<'a>>,
        outputs: &mut Vec<super::PluginDeviceAllocation>,
        workspace: super::device::DispatchWorkspace<'_>,
    ) -> Result<super::PreparedDeviceDispatch> {
        super::device::prepare_dispatch(
            self.shared,
            &self.partition,
            stream,
            inputs,
            outputs,
            workspace,
        )
    }
}

impl PreparedDeviceInvocation {
    fn geometry(&self) -> &super::device::DeviceGeometry {
        self.kernel
            .shared
            .ports
            .device()
            .expect("prepared Device invocation")
    }

    /// Borrow the exact compiled region for independent bindings or a new
    /// output policy without reselecting the provider or recompiling.
    pub fn kernel(&self) -> &PluginCompiledKernel {
        &self.kernel
    }

    /// Check for a failed fence without opening a new stream or reserving
    /// the runtime. A healthy snapshot grants no permission to submit work.
    pub fn ensure_not_quarantined(&self) -> Result<()> {
        self.kernel
            .shared
            .runtime
            .device
            .as_ref()
            .expect("prepared Device runtime")
            .ensure_not_quarantined()
    }

    /// Open an explicit submission stream for this exact strict Device runtime.
    pub fn open_device_stream(&self) -> Result<super::PluginDeviceStream> {
        self.try_open_device_stream()?.ok_or_else(|| {
            super::device::kernel_error(
                "prebound dispatch requires a stream-aware Device plugin with Flush",
            )
        })
    }

    /// A synchronous factory can execute one Host-to-Host call without a
    /// stream. Failure to create an advertised stream always returns an error.
    pub fn try_open_device_stream(&self) -> Result<Option<super::PluginDeviceStream>> {
        super::device::PluginDeviceStream::try_open(&self.kernel.shared)
    }

    /// Whether this exact compiled invocation certifies prebound dispatch on
    /// the supplied stream without an intervening host fence or host scratch.
    pub fn supports_ordered_dispatch_on(&self, stream: &super::PluginDeviceStream) -> bool {
        self.host_slots.is_empty() && stream.certifies_ordered_call(&self.kernel.shared)
    }

    /// Bind one invocation with completed resident inputs and the caller's
    /// exclusive outputs and ordered whole-allocation scratch loans. Prepare
    /// outside graph capture. Validation or busy rejection leaves the loans
    /// with the caller. The dispatch requires an explicit completion fence.
    pub fn prepare_bound_dispatch(
        &self,
        stream: &super::PluginDeviceStream,
        inputs: &[&super::PluginDeviceTensor],
        outputs: &mut Vec<super::PluginDeviceAllocation>,
        scratch: &mut Vec<super::PluginDeviceAllocation>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::PreparedDeviceDispatch> {
        self.prepare_dispatch_with_workspace(
            stream,
            inputs
                .iter()
                .map(|&input| super::DeviceDispatchInput::Resident(input)),
            outputs,
            super::device::DispatchWorkspace::Loans(scratch),
            extents,
        )
    }

    /// Prepare a call that may read a prior output in `run_dispatches`.
    /// Earlier outputs are resolved and checked only when the complete
    /// ordered sequence is admitted, not published as resident tensors.
    pub fn prepare_sequence_dispatch(
        &self,
        stream: &super::PluginDeviceStream,
        inputs: &[super::DeviceDispatchInput<'_>],
        outputs: &mut Vec<super::PluginDeviceAllocation>,
        scratch: &mut Vec<super::PluginDeviceAllocation>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::PreparedDeviceDispatch> {
        self.prepare_dispatch_with_workspace(
            stream,
            inputs.iter().copied(),
            outputs,
            super::device::DispatchWorkspace::Loans(scratch),
            extents,
        )
    }

    /// Prepare one fenced invocation with dynamic scratch outside capture.
    /// Supply exclusive loans from an earlier completed run, or an empty Vec.
    /// Every request is rechecked against the current byte limit. Only the
    /// matching prefix is reused. A changed suffix is allocated on demand.
    /// Preparation takes the output and scratch loans only after admission.
    pub fn prepare_budgeted_dispatch(
        &self,
        stream: &super::PluginDeviceStream,
        inputs: &[&super::PluginDeviceTensor],
        outputs: &mut Vec<super::PluginDeviceAllocation>,
        scratch: &mut Vec<super::PluginDeviceAllocation>,
        scratch_byte_limit: usize,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::PreparedBudgetedDispatch> {
        self.resolve_resident(extents)?.prepare_budgeted_dispatch(
            stream,
            inputs,
            outputs,
            scratch,
            scratch_byte_limit,
        )
    }

    fn prepare_dispatch_with_workspace<'a>(
        &self,
        stream: &super::PluginDeviceStream,
        inputs: impl ExactSizeIterator<Item = super::DeviceDispatchInput<'a>>,
        outputs: &mut Vec<super::PluginDeviceAllocation>,
        workspace: super::device::DispatchWorkspace<'_>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::PreparedDeviceDispatch> {
        self.resolve_resident(extents)?
            .prepare(stream, inputs, outputs, workspace)
    }

    /// Whether each invocation requires a complete explicit boundary binding.
    pub fn requires_extents(&self) -> bool {
        matches!(self.geometry(), super::device::DeviceGeometry::Explicit(_))
    }

    /// Resolve every port before allocating or uploading any input. A static
    /// invocation borrows the compiled geometry without copying its shapes.
    pub fn resolve_resident(
        &self,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<ResolvedDeviceInvocation<'_>> {
        if !self.host_slots.is_empty() {
            return Err(super::device::kernel_error(
                "bound dispatch requires resident output dispositions; request explicit readback after finishing the dispatch",
            ));
        }
        let shared = &self.kernel.shared;
        let partition = self.geometry().invocation_partition(extents)?;
        Ok(ResolvedDeviceInvocation { shared, partition })
    }

    /// Prepare an explicitly certified one-entry paired recurrent recorder.
    #[doc(hidden)]
    pub fn prepare_paired_recurrent_for_turns(
        &self,
        maximum_extents: &HashMap<nxrt_ir::SymbolId, usize>,
        authored: &[super::AuthoredRecurrentReplace<'_>; 2],
        backing_limit: usize,
    ) -> Result<super::PreparedDeviceReplay> {
        super::device::prepare_paired_recurrent(
            &self.kernel.shared,
            &self.host_slots,
            maximum_extents,
            authored,
            backing_limit,
        )
    }

    /// Prepare the exact compiled recurrent/FFN enclosing route.
    #[doc(hidden)]
    pub fn prepare_recurrent_ffn_for_turns(
        &self,
        maximum_extents: &HashMap<nxrt_ir::SymbolId, usize>,
        authored: &[super::AuthoredRecurrentReplace<'_>; 2],
        backing_limit: usize,
    ) -> Result<super::PreparedDeviceReplay> {
        super::device::prepare_recurrent_ffn(
            &self.kernel.shared,
            &self.host_slots,
            maximum_extents,
            authored,
            backing_limit,
        )
    }

    /// Prepare the explicitly authorized replacement-only recurrent cut.
    /// Authored declarations must originate from the trusted decoder metadata,
    /// not from a guessed shape or from plugin route descriptors.
    #[doc(hidden)]
    pub fn prepare_recurrent_replace_for_turns(
        &self,
        maximum_extents: &HashMap<nxrt_ir::SymbolId, usize>,
        authored: &[super::AuthoredRecurrentReplace<'_>; 2],
        backing_limit: usize,
    ) -> Result<super::PreparedDeviceReplay> {
        super::device::prepare_recurrent_replace(
            &self.kernel.shared,
            &self.host_slots,
            maximum_extents,
            authored,
            backing_limit,
        )
    }

    /// Prepare a private two-bank replay for this exact compiled partition.
    /// `maximum_extents` are ceilings on logical ONNX symbols, not physical
    /// shapes. Each `(past_input, present_output)` pair is in compiled port order.
    /// The initial past is empty; subsequent past is taken only from the last
    /// completed call. No device buffers escape this handle.
    #[doc(hidden)]
    pub fn prepare_replay(
        &self,
        maximum_extents: &HashMap<nxrt_ir::SymbolId, usize>,
        state_pairs: &[(usize, usize)],
    ) -> Result<super::PreparedDeviceReplay> {
        super::device::prepare_replay(
            &self.kernel.shared,
            &self.host_slots,
            maximum_extents,
            state_pairs,
            super::device::ReplayMode::Step,
        )
    }

    /// Prepare a private fixed-capacity pair with a prefix-bounded reader.
    /// Append requires an additional write-range declaration. Neither mode
    /// falls back to compact replay. Only the certified attention result may
    /// leave the plan. The prefix begins empty and the inactive tail is opaque.
    /// A shared position port borrows the original upload at a stable address
    /// and requires its completed source turn on each invocation.
    #[doc(hidden)]
    pub fn prepare_fixed_pair_replay(
        &self,
        maximum_extents: &HashMap<nxrt_ir::SymbolId, usize>,
        state_pairs: &[(usize, usize); 2],
        storage: crate::device_recording::FixedReplayStorage,
        positions: Option<super::SharedReplayPositions<'_>>,
    ) -> Result<super::PreparedDeviceReplay> {
        super::device::prepare_fixed_replay(
            &self.kernel.shared,
            &self.host_slots,
            maximum_extents,
            state_pairs,
            storage,
            positions,
        )
    }

    /// Price the exact retained Turn route without allocating Device backing.
    /// Only a valid over-budget plan returns false. Preparing the turn repeats
    /// authorization and all capacity checks on this same compiled invocation.
    #[doc(hidden)]
    pub fn replay_turn_backing_fits(
        &self,
        maximum_extents: &HashMap<nxrt_ir::SymbolId, usize>,
        state_pairs: &[(usize, usize)],
        backing_limit: usize,
    ) -> Result<bool> {
        super::PreparedDeviceReplay::turn_backing_fits(
            &self.kernel.shared,
            &self.host_slots,
            maximum_extents,
            state_pairs,
            backing_limit,
        )
    }

    /// Prepare a private retained plan for atomic multi-forward turns. The
    /// committed predecessor stays read-only while two other banks are used
    /// provisionally. The byte limit covers all Native Device backing owned by
    /// the three banks and shared ingress, excluding weights, driver overhead
    /// and Host readbacks. No plugin wire or output ownership policy changes.
    #[doc(hidden)]
    pub fn prepare_replay_for_turns(
        &self,
        maximum_extents: &HashMap<nxrt_ir::SymbolId, usize>,
        state_pairs: &[(usize, usize)],
        backing_limit: usize,
    ) -> Result<super::PreparedDeviceReplay> {
        super::device::prepare_replay(
            &self.kernel.shared,
            &self.host_slots,
            maximum_extents,
            state_pairs,
            super::device::ReplayMode::Turn { backing_limit },
        )
    }

    /// Upload one input once and retain it on this invocation's
    /// Device allocator. Rebind the returned tensor with
    /// [`super::PluginDeviceInput::Resident`] to avoid uploading it on each run.
    pub fn upload_input(
        &self,
        slot: usize,
        bytes: &[u8],
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::PluginDeviceTensor> {
        self.upload_input_with_storage(
            slot,
            bytes,
            super::device::ResidentUploadStorage::Allocate,
            extents,
        )
    }

    /// Upload immutable, owned native-endian Host bytes directly. The payload
    /// must have the compiled input's exact size and element alignment. For
    /// borrowed or unaligned data use [Self::upload_input] to stage a copy.
    /// A failed transfer with uncertain completion retains both endpoints
    /// in the issuing runtime's quarantine.
    pub fn upload_retained_input(
        &self,
        slot: usize,
        bytes: crate::HostOutputBytes,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::PluginDeviceTensor> {
        let contract = self.geometry().invocation_partition(extents)?;
        super::device::upload_retained_input(
            &self.kernel.shared,
            &contract,
            slot,
            bytes,
            super::device::ResidentUploadStorage::Allocate,
            None,
        )
    }

    /// Fill one input-sized Host range and upload it synchronously. An
    /// optional (issuing stream, completed tensor, prefix bytes) seeds the
    /// range by synchronous readback. The prefix must be nonempty, cover
    /// whole elements of the same dtype and fit both tensors. All other
    /// bytes start at zero.
    ///
    /// The callback runs outside both transactions and may reshape the
    /// contents in place. Failure skips upload. An ambiguous copy retains
    /// both endpoints in the responsible runtime's quarantine.
    pub fn upload_input_with(
        &self,
        slot: usize,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
        initial: Option<(
            &super::PluginDeviceStream,
            &super::PluginDeviceTensor,
            usize,
        )>,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<super::PluginDeviceTensor> {
        let mut staged = self.stage_input(slot, extents, initial)?;
        fill(staged.bytes_mut())?;
        staged.upload(None, &mut None)
    }

    /// Prepare the same bytes as [Self::upload_input_with] but allow a
    /// scheduling or cancellation decision between readback and upload.
    pub fn stage_input(
        &self,
        slot: usize,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
        initial: Option<(
            &super::PluginDeviceStream,
            &super::PluginDeviceTensor,
            usize,
        )>,
    ) -> Result<super::StagedDeviceInput<'_>> {
        let contract = self.geometry().invocation_partition(extents)?;
        super::StagedDeviceInput::new(&self.kernel.shared, contract, slot, initial)
    }

    /// Synchronously upload an input into exact caller-owned Device
    /// backing without allocating a new Device buffer. Validation or busy
    /// rejection keeps the loan. Once a transfer starts, a failed completion
    /// quarantines the backing instead of making it writable again.
    pub fn upload_input_into(
        &self,
        slot: usize,
        bytes: &[u8],
        allocation: &mut Option<super::PluginDeviceAllocation>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::PluginDeviceTensor> {
        self.upload_input_with_storage(
            slot,
            bytes,
            super::device::ResidentUploadStorage::Caller(allocation),
            extents,
        )
    }

    fn upload_input_with_storage(
        &self,
        slot: usize,
        bytes: &[u8],
        storage: super::device::ResidentUploadStorage<'_>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<super::PluginDeviceTensor> {
        let shared = &self.kernel.shared;
        let contract = self.geometry().invocation_partition(extents)?;
        super::device::upload_resident_input(shared, &contract, slot, bytes, storage, None)
    }

    /// Run with Host seeds or read-only residents in compiled input order.
    ///
    /// For symbolic geometry, supply extents for every boundary symbol from
    /// the caller's shape contract; this checks bindings, not shape equations.
    /// A zero-length input is valid for symbolic geometry and skips upload.
    /// Outputs must be nonempty. Nothing is returned until the invocation
    /// fence and every selected readback succeed.
    pub fn run(
        &self,
        inputs: Vec<super::PluginDeviceInput<'_>>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
    ) -> Result<Vec<super::PluginDeviceOutput>> {
        self.run_to(
            inputs,
            extents,
            super::device::StagedReadback,
            &mut super::PluginDevicePorts::default(),
        )
    }

    /// Read Host results directly into the supplying provider's owned buffers.
    /// Every requested readback must succeed before any output can escape.
    pub fn run_in(
        &self,
        inputs: Vec<super::PluginDeviceInput<'_>>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
        owner: &Arc<dyn crate::ExecutionProvider>,
        ports: &mut super::PluginDevicePorts,
    ) -> Result<Vec<super::PluginDeviceOutput<crate::HostOutputBytes>>> {
        self.run_to(inputs, extents, owner, ports)
    }

    fn run_to<T: super::device::ReadbackTarget>(
        &self,
        inputs: Vec<super::PluginDeviceInput<'_>>,
        extents: Option<&HashMap<nxrt_ir::SymbolId, usize>>,
        target: T,
        ports: &mut super::PluginDevicePorts,
    ) -> Result<Vec<super::PluginDeviceOutput<T::Output>>> {
        let shared = &self.kernel.shared;
        let partition = self.geometry().invocation_partition(extents)?;
        super::device::execute_prepared_device(
            shared,
            &partition,
            inputs,
            &self.host_slots,
            target,
            ports,
        )
    }
}

impl PluginCompiledKernel {
    /// Like `execute_external_to_device`, with explicit synchronous Host readback.
    ///
    /// # Safety
    /// The producer must uphold the contract of `execute_external_to_device`.
    #[doc(hidden)]
    pub unsafe fn execute_external_to_host(
        &self,
        producer: Box<dyn FnMut(usize) -> Result<usize>>,
    ) -> Result<Vec<u8>> {
        let contract = self.external_partition()?;
        super::device::execute_external_to_host(&self.shared, contract, producer)
    }

    /// Check that a Session can prepare a single-input external invocation.
    #[doc(hidden)]
    pub fn require_external_device_invocation(&self) -> Result<()> {
        self.external_partition().map(|_| ())
    }

    fn external_partition(&self) -> Result<&super::device::Partition> {
        self.require_stateless_semantic_inventory()?;
        let contract = self.shared.resident_geometry()?.static_partition()?;
        if contract.input_count() != 1 || contract.output_count() != 1 {
            return Err(super::device::kernel_error(
                "external producer requires exactly one compiled input and output",
            ));
        }
        // Reject before a producer can enqueue work on a stream that
        // cannot validate its range. The actual pointer is checked at use.
        if self
            .shared
            .runtime
            .lib
            .extensions()
            .validate_external_device_range
            .is_none()
        {
            return Err(super::device::kernel_error(
                "plugin lacks external device range validation v1; use plugin-owned storage",
            ));
        }
        Ok(contract)
    }

    /// Submit one external input on this stateless Device kernel's exact stream.
    ///
    /// # Safety
    /// The producer must keep its allocation and deleter image in the callback
    /// owner, order its accesses on the supplied stream, and return immutable,
    /// nonaliasing storage of the compiled input's shape, alignment and dtype.
    #[doc(hidden)]
    pub unsafe fn execute_external_to_device(
        &self,
        producer: Box<dyn FnMut(usize) -> Result<usize>>,
    ) -> Result<super::PluginDeviceTensor> {
        let contract = self.external_partition()?;
        super::device::execute_external_to_device(&self.shared, contract, producer)
    }

    /// Attach the session's prepared scopes before publishing this strict
    /// Device kernel. A cloned kernel, prepared call or replay cannot be rebound.
    pub fn bind_device_resources(
        &mut self,
        resources: Arc<crate::resources::ExecutionResources>,
    ) -> Result<()> {
        let shared = Arc::get_mut(&mut self.shared).ok_or_else(|| super::device::kernel_error(
            "cannot attach resources to a shared Device kernel. Bind the original compiled kernel before preparing calls or cloning it",
        ))?;
        shared.resident_geometry()?;
        shared.bind_resources(resources)
    }

    /// Check a retained region before adopting its graph in another executor.
    pub fn check_bound_resources(
        &self,
        actual: Option<&crate::resources::ExecutionResources>,
    ) -> Result<()> {
        if let Some(expected) = self.shared.bound_resources.as_deref()
            && !actual.is_some_and(|actual| std::ptr::eq(expected, actual))
        {
            return Err(EpError::KernelFailed(
                "compiled plugin region requires its original prepared resource envelope. Recompile the source graph with the current scopes".into(),
            ));
        }
        Ok(())
    }

    /// Whether the factory advertises explicit streams for Device submissions.
    /// Opening a stream can still fail and must never silently change the plan.
    pub fn supports_device_stream(&self) -> bool {
        self.shared.runtime.supports_device_stream()
    }

    /// Fix the output disposition of a reusable, stateless Device invocation.
    /// This accepts only a strict Device kernel; prepare from the owning
    /// Session when using Session port order.
    pub fn prepare_device_invocation(
        &self,
        dispositions: &[super::PluginOutputDisposition],
    ) -> Result<PreparedDeviceInvocation> {
        self.require_stateless_semantic_inventory()?;
        let output_count = self.shared.resident_geometry()?.output_count();
        if dispositions.len() != output_count {
            return Err(super::device::kernel_error(format!(
                "expected {output_count} output dispositions, got {}; specify one disposition per compiled port",
                dispositions.len(),
            )));
        }
        Ok(PreparedDeviceInvocation {
            kernel: self.clone(),
            host_slots: dispositions
                .iter()
                .enumerate()
                .filter_map(|(slot, disposition)| {
                    (*disposition == super::PluginOutputDisposition::Host).then_some(slot)
                })
                .collect(),
        })
    }

    /// Ordinal of the hardware accepted by the plugin's device registration.
    /// Host-profile plugins do not register execution hardware.
    pub fn registered_device_ordinal(&self) -> Option<u32> {
        self.shared
            .runtime
            .registered_device
            .as_ref()
            .map(super::device::RegisteredDevice::ordinal)
    }

    /// Inspect the allocation protocol selected for this compiled plan.
    #[cfg(feature = "staged-kv-tail-test-probe")]
    pub fn uses_kernel_sized_outputs_for_test(&self) -> bool {
        self.shared.ports.kernel_sized().is_some()
    }

    /// Maximum compact Host verification rows certified by this exact plan.
    pub fn host_kv_tail_rows(&self, input: &str, output: &str, positions: &str) -> Option<u32> {
        self.shared.ports.kernel_sized()?;
        let symbol: &[u8] = b"nxrt_query_host_kv_tail_v1\0";
        #[cfg(feature = "staged-kv-tail-test-probe")]
        let symbol = if staged_tail_opted_in() {
            b"nxrt_test_query_staged_kv_tail_v1\0"
        } else {
            symbol
        };
        self.query_host_kv_tail_rows(symbol, input, output, positions)
    }

    #[cfg(feature = "staged-kv-tail-test-probe")]
    pub fn staged_caller_sized_kv_tail_rows_for_test(
        &self,
        input: &str,
        output: &str,
        positions: &str,
    ) -> Option<u32> {
        if !matches!(self.shared.ports, CompiledPorts::Host) || !staged_tail_opted_in() {
            return None;
        }
        self.query_host_kv_tail_rows(
            b"nxrt_test_query_staged_kv_tail_v1\0",
            input,
            output,
            positions,
        )
    }

    /// Maximum compact rows for caller-sized outputs with original retained Host history.
    pub fn host_retained_kv_tail_rows(
        &self,
        input: &str,
        output: &str,
        positions: &str,
    ) -> Option<u32> {
        if !matches!(self.shared.ports, CompiledPorts::Host) {
            return None;
        }
        self.query_host_kv_tail_rows(
            b"nxrt_query_host_retained_kv_tail_v1\0",
            input,
            output,
            positions,
        )
    }

    fn query_host_kv_tail_rows(
        &self,
        symbol: &[u8],
        input: &str,
        output: &str,
        positions: &str,
    ) -> Option<u32> {
        type BoundExtent = unsafe extern "C" fn(*const ort::OrtKernelContext, usize, usize) -> i64;
        type Query = unsafe extern "C" fn(
            *const ort::OrtNodeComputeInfo,
            *const c_char,
            *const c_char,
            *const c_char,
            BoundExtent,
        ) -> u32;
        let input = CString::new(input).ok()?;
        let output = CString::new(output).ok()?;
        let positions = CString::new(positions).ok()?;
        // SAFETY: the compute info and optional symbol belong to the same
        // pinned image. Names are borrowed only for this query.
        let rows = unsafe {
            let lib = self.shared.runtime.lib.library();
            let query = lib.get::<Query>(symbol).ok()?;
            query(
                self.shared.info,
                input.as_ptr(),
                output.as_ptr(),
                positions.as_ptr(),
                super::host::bound_output_extent,
            )
        };
        (rows != 0).then_some(rows)
    }

    /// Cold cached inventory from this actual compiled compute-info. Missing
    /// or unknown plugin declarations cannot certify portable snapshot/restore.
    pub fn require_stateless_semantic_inventory(&self) -> Result<()> {
        self.shared.semantic_state.require_stateless()
    }
    /// Cold opt-in to a bounded and synchronous Host write on the actual
    /// compiled partition. Names only identify ports within this plan.
    pub fn supports_host_alias(
        &self,
        input: &str,
        output: &str,
        slot: &str,
        axis: u32,
        rows: u32,
    ) -> bool {
        type Query = unsafe extern "C" fn(
            *const ort::OrtNodeComputeInfo,
            *const c_char,
            *const c_char,
            *const c_char,
            u32,
            u32,
        ) -> i32;
        let (Ok(input), Ok(output), Ok(slot)) = (
            CString::new(input),
            CString::new(output),
            CString::new(slot),
        ) else {
            return false;
        };
        // SAFETY: optional versioned symbol from the pinned image that owns
        // this Compile result; the borrowed names remain alive for the query.
        unsafe {
            self.shared
                .runtime
                .lib
                .library()
                .get::<Query>(b"nxrt_query_host_alias_v1\0")
                .is_ok_and(|query| {
                    query(
                        self.shared.info,
                        input.as_ptr(),
                        output.as_ptr(),
                        slot.as_ptr(),
                        axis,
                        rows,
                    ) == 1
                })
        }
    }

    fn compute<'a>(
        &'a self,
        mut context: HostKernelContext<'a>,
        execution: crate::resources::KernelExecutionContext<'a>,
    ) -> Result<HostKernelContext<'a>> {
        if self.shared.bound_resources.is_some() {
            self.check_bound_resources(execution.resources())?;
        } else if let Some(resources) = execution.resources() {
            let domain = self.shared.resource_domain.as_ref().ok_or_else(|| EpError::KernelFailed(
                "plugin received native resources but compilation had no governed model domain; compile with the configured governed Host provider".into()))?;
            if !resources.uses_domain(domain) {
                return Err(EpError::KernelFailed("plugin execution resources belong to another model domain; prepare scopes from this compiled graph's domain".into()));
            }
        }
        context.bind_host_caller(&self.shared.runtime.lib, execution.resources());
        context.output_provider = execution.output_provider;
        context.prepare_scratch(
            self.shared.host_provider.as_ref(),
            self.shared.scratch_peak.as_ref(),
            execution.workspace(),
        )?;
        let mut states = self.shared.states.lock().map_err(|_| {
            EpError::KernelFailed(
                "plugin fused-subgraph state mutex was poisoned; recreate the session".into(),
            )
        })?;
        let thread_id = std::thread::current().id();
        let state = if let Some(&state) = states.get(&thread_id) {
            state
        } else {
            // Bounded, because each entry holds plugin-side resources until the
            // session ends. Decode runs on a small fixed set of threads, so
            // passing this means threads are being created per call and the map
            // would grow without limit -- better to say so than to leak.
            if states.len() >= MAX_PLUGIN_THREAD_STATES {
                return Err(EpError::KernelFailed(format!(
                    "the execution provider plugin has been asked to run fused subgraph {} from \
                     more than {MAX_PLUGIN_THREAD_STATES} threads, and it holds per-thread state \
                     for each. Why: plugin state is created per executing thread because plugins \
                     may be thread-affine, so a caller creating a fresh thread per call would \
                     grow it without bound. Fix by running generation from a bounded thread pool.",
                    self.shared.index
                )));
            }
            let mut state: *mut c_void = ptr::null_mut();
            let status = self.shared.call_create_state(&mut state);
            check_status(
                &self.shared.runtime.path,
                "OrtNodeComputeInfo.CreateState",
                status,
            )?;
            states.insert(thread_id, state);
            state
        };
        // Released before calling into the plugin. The map only guards *state
        // lookup*; holding it across Compute would serialise every fused
        // subgraph in the process behind one lock, which is the opposite of
        // why the state is per-thread in the first place.
        drop(states);
        let _span = nxrt_tracer::global_context().map(|trace| {
            let bytes = context.byte_size();
            let span = trace
                .span(
                    format!("plugin_fused_{}", self.shared.index),
                    CAT_KERNEL_WORKER,
                )
                .without_source();
            nxrt_tracer::annotate_current_span_with(|| {
                let args = nxrt_tracer::Args::new()
                    .with(ARG_DEVICE, self.shared.device_label.to_string())
                    .with(ARG_BYTES, bytes as u64)
                    .with(ARG_FLOPS, 0_u64);
                if let Some(index) = self.registered_device_ordinal() {
                    args.with("device_index", u64::from(index))
                } else {
                    args
                }
            });
            span
        });
        // SAFETY: The kernel context is a stack-owned HostKernelContext whose
        // OrtValue pointers borrow the input/output TensorViews for this call.
        // The plugin must not retain them after Compute returns (ORT contract).
        let status = unsafe {
            (self.shared.compute)(
                self.shared.info,
                state,
                (&mut context as *mut HostKernelContext).cast::<ort::OrtKernelContext>(),
            )
        };
        // Not `check_status`: that reports a load failure and tells the reader
        // to check plugin compatibility and ORT_API_VERSION, which is exactly
        // wrong once the plugin has already loaded, compiled and run. A
        // failure here is about this call.
        let execution = check_compute_status(&self.shared.runtime.path, self.shared.index, status);
        let cleanup = context.finish_scratch(execution.is_ok());
        if let Err(error) = execution {
            if let Err(cleanup) = cleanup {
                return Err(EpError::KernelFailed(format!(
                    "{error}; additionally, Host scratch cleanup failed: {cleanup}; recreate the plugin execution plan"
                )));
            }
            return Err(error);
        }
        cleanup?;
        self.shared.calls.fetch_add(1, Ordering::Relaxed);
        Ok(context)
    }
}

#[cfg(feature = "staged-kv-tail-test-probe")]
fn staged_tail_opted_in() -> bool {
    std::env::var("NXRT_STAGED_KV_TAIL_TEST_PROBE").as_deref() == Ok("1")
}

impl Kernel for PluginCompiledKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            crate::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: crate::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        if let Some(contract) = self.shared.ports.device() {
            let contract = contract.static_partition()?;
            if kernel_execution_context.resources().is_some()
                || kernel_execution_context.workspace().is_some()
            {
                return Err(super::device::kernel_error(
                    "this profile does not accept governed execution resources or borrowed scratch; use the Host profile for a governed session",
                ));
            }
            return super::device::execute(&self.shared, contract, inputs, outputs, |_| Ok(()));
        }
        let scratch = self
            .shared
            .context_scratch
            .lock()
            .ok()
            .and_then(|mut pool| pool.pop())
            .unwrap_or_default();
        let context = self.compute(
            HostKernelContext::new_with_compiled_bindings(
                inputs,
                outputs,
                &self.shared.input_bindings,
                scratch,
            )?,
            kernel_execution_context,
        )?;
        let compact_check = context.require_compact_kv_outputs_acquired();
        let scratch = context.into_scratch();
        if let Ok(mut pool) = self.shared.context_scratch.lock()
            && pool.len() < 4
        {
            pool.push(scratch);
        }
        compact_check?;
        Ok(())
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        self.shared.ports.kernel_sized().is_some()
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested: &[bool],

        kernel_execution_context: crate::resources::KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<crate::KernelSizedOutput>>> {
        let dtypes = self.shared.ports.kernel_sized().ok_or_else(|| {
            EpError::KernelFailed("plugin kernel was compiled with static output allocation".into())
        })?;
        self.compute(
            HostKernelContext::dynamic_with_compiled_bindings(
                inputs,
                dtypes,
                requested,
                &self.shared.input_bindings,
            )?,
            kernel_execution_context,
        )?
        .into_dynamic_outputs()
    }

    fn supports_bound_kernel_sized_outputs(&self) -> bool {
        self.shared.ports.kernel_sized().is_some()
    }

    fn execute_bound_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested: &[bool],
        bound: &mut [Option<TensorMut>],
        kernel_execution_context: crate::resources::KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<crate::KernelSizedOutput>>> {
        let dtypes = self.shared.ports.kernel_sized().ok_or_else(|| {
            EpError::KernelFailed("plugin kernel was compiled with static output allocation".into())
        })?;
        let mut context = HostKernelContext::dynamic_with_compiled_bindings(
            inputs,
            dtypes,
            requested,
            &self.shared.input_bindings,
        )?;
        context.bind_dynamic_outputs(bound)?;
        self.compute(context, kernel_execution_context)?
            .into_dynamic_outputs()
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        false
    }
}

#[cfg(all(test, unix))]
mod factory_release_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader and a C compiler")]
    fn governed_factory_is_explicit_and_never_uses_the_legacy_export() {
        use super::super::{
            PluginDeviceFactory, PluginDeviceGeometry, PluginLibrary, StrictDevicePluginSpec,
        };
        use nxrt_ir::DeviceType;
        use nxrt_memory_api::{DeviceKey, Tier};
        use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let dir = root
            .join("target")
            .join(format!("governed-factory-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        for hook in [false, true] {
            let path = dir.join(if hook { "versioned.so" } else { "legacy.so" });
            assert!(
                std::process::Command::new("cc")
                    .args([
                        "-shared",
                        "-fPIC",
                        if hook { "-DHAS_HOOK=1" } else { "-DHAS_HOOK=0" }
                    ])
                    .arg(root.join("tests/fixtures/governed_factory.c"))
                    .arg("-o")
                    .arg(&path)
                    .status()
                    .unwrap()
                    .success()
            );
            let legacy = unsafe { super::super::PluginLibrary::open(&path) }.unwrap();
            let error = |library: &super::super::PluginLibrary| {
                PluginRuntime::create_factory(library, Some(c"fixture"))
                    .err()
                    .expect("fixture must reject creation")
                    .to_string()
            };
            assert!(error(&legacy).contains("CreateEpFactories returned no factories"));
            let ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 11, 0, 0);
            let governor = Arc::new(LedgerGovernor::new(ledger.clone()));
            let weak = Arc::downgrade(&governor);
            assert!(super::super::GovernedDeviceMemory::new(8, governor.clone()).is_err());
            let memory = super::super::GovernedDeviceMemory::new(7, governor).unwrap();
            // A Host registration cannot carry a governed Device factory.
            assert!(legacy.contract.governed_memory().is_none());
            drop(legacy);
            let open = |roots: &str, memory| {
                let options = super::super::PluginSessionOptions::new([(
                    "nxrt.pre_factory.fixture.roots".into(),
                    roots.into(),
                )])
                .unwrap();
                // SAFETY: the fixture is built above and rejects execution.
                let spec = unsafe {
                    StrictDevicePluginSpec::new(
                        path.clone(),
                        Some("fixture".into()),
                        "fixture",
                        DeviceType::Custom(0),
                        options,
                        PluginDeviceFactory::Governed(memory),
                        PluginDeviceGeometry::Static,
                    )
                }
                .unwrap();
                unsafe { PluginLibrary::open_native(spec.spec()) }.unwrap()
            };
            if hook {
                let invalid = open("/wrong", memory.clone());
                assert!(error(&invalid).contains("plugin rejected pre-factory options"));
            }
            let device = open("/wheel-b:/wheel-a", memory);
            let message = error(&device);
            assert!(
                message.contains(if hook {
                    "nxrt_ep_create_governed_factory_v1 returned no factories"
                } else {
                    "governed factory requires nxrt_ep_create_governed_factory_v1"
                }),
                "{message}"
            );
            assert_eq!(ledger.used(Tier::Device), 0);
            if hook {
                ledger.set_limit(Tier::Device, 12);
                let runtime = PluginRuntime::create_factory(&device, Some(c"fixture")).unwrap();
                let image = Arc::clone(&device.image);
                drop(device);
                drop(runtime);
                assert_eq!(ledger.used(Tier::Device), 12);
                assert!(weak.upgrade().is_some());
                let settle = unsafe {
                    image
                        .library()
                        .get::<unsafe extern "C" fn() -> i32>(b"settle_deferred_lease")
                }
                .unwrap();
                assert_eq!(unsafe { settle() }, 0);
                assert_eq!(ledger.used(Tier::Device), 0);
                assert!(weak.upgrade().is_none());
            }
        }
    }

    #[repr(C)]
    struct Factory {
        api: ort::OrtEpFactory,
        order: AtomicUsize,
    }
    unsafe extern "C" fn release_ep(factory: *mut ort::OrtEpFactory, _ep: *mut ort::OrtEp) {
        let factory = unsafe { &*factory.cast::<Factory>() };
        factory.order.store(
            factory.order.load(Ordering::SeqCst) * 10 + 1,
            Ordering::SeqCst,
        );
    }
    unsafe extern "C" fn release_factory(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus {
        let factory = unsafe { &*factory.cast::<Factory>() };
        factory.order.store(
            factory.order.load(Ordering::SeqCst) * 10 + 2,
            Ordering::SeqCst,
        );
        ptr::null_mut()
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "requires the OS dynamic loader; native unit tests cover release ordering"
    )]
    fn failed_ep_creation_releases_factory_and_live_ep_precedes_factory_release() {
        for live_ep in [false, true] {
            // SAFETY: all vtable pointer fields are Option function pointers;
            // zero initializes their valid None representation.
            let mut factory = Factory {
                api: unsafe { std::mem::zeroed() },
                order: AtomicUsize::new(0),
            };
            factory.api.ReleaseEp = Some(release_ep);
            let mut ep: ort::OrtEp = unsafe { std::mem::zeroed() };
            let library: libloading::Library = libloading::os::unix::Library::this().into();
            let runtime = PluginRuntime {
                path: Default::default(),
                lib: super::super::code::NativeCodeImage::new(library),
                factory: &mut factory.api,
                ep: if live_ep { &mut ep } else { ptr::null_mut() },
                release_factory: Some(release_factory),
                compute_infos: vec![],
                initializer_owners: vec![],
                registered_device: None,
                device: None,
            };
            drop(runtime);
            assert_eq!(
                factory.order.load(Ordering::SeqCst),
                if live_ep { 12 } else { 2 }
            );
        }
    }
}

#[cfg(test)]
mod memory_device_tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn memory_boundary_accepts_only_the_exposed_host_device() {
        #[repr(C)]
        struct MemoryEp {
            api: ort::OrtEp,
            device: *const ort::OrtMemoryDevice,
        }

        unsafe extern "C" fn get_device(
            ep: *const ort::OrtEp,
            out: *mut *const ort::OrtMemoryDevice,
        ) -> ort::OrtStatusPtr {
            // SAFETY: The test passes the first field of a live MemoryEp and a writable out pointer.
            unsafe { *out = (*ep.cast::<MemoryEp>()).device };
            ptr::null_mut()
        }

        let mut factory = ort::OrtEpFactory::default();
        let mut ep = MemoryEp {
            api: ort::OrtEp {
                ort_version_supported: ort::ORT_API_VERSION,
                GetDefaultMemoryDevice: Some(get_device),
                ..Default::default()
            },
            device: ptr::null(),
        };
        let library: libloading::Library = libloading::os::unix::Library::this().into();
        let runtime = PluginRuntime {
            path: "test-plugin".into(),
            lib: super::super::code::NativeCodeImage::new(library),
            factory: &mut factory,
            ep: ptr::from_mut(&mut ep).cast(),
            release_factory: None,
            compute_infos: vec![],
            initializer_owners: vec![],
            registered_device: None,
            device: None,
        };
        // SAFETY: The test owns every fixture descriptor and releases it after the query.
        unsafe {
            for (vendor, id, alignment) in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 64)] {
                let mut info = ptr::null_mut();
                assert!(
                    memory_info::create(
                        c"Test CPU".as_ptr(),
                        ort::OrtMemoryInfoDeviceType_CPU,
                        vendor,
                        id,
                        ort::OrtDeviceMemoryType_DEFAULT,
                        alignment,
                        ort::OrtDeviceAllocator,
                        &mut info,
                    )
                    .is_null()
                );
                (*runtime.ep.cast::<MemoryEp>()).device = memory_info::device_from_info(info);
                let result = runtime.require_host_memory_boundary();
                memory_info::release(info);
                if (vendor, id, alignment) == (0, 0, 0) {
                    result.unwrap();
                } else {
                    let error = result.unwrap_err().to_string();
                    assert!(error.contains("non-Host default memory"), "{error}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires NXRT_MLX_PLUGIN_PATH, ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 and Metal"]
    fn mlx_device_memory_is_negotiated_but_not_mislabelled_host() {
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
            .expect("set NXRT_MLX_PLUGIN_PATH to the trusted MLX plugin built for this test");
        // SAFETY: the hardware fixture explicitly selects a trusted plugin.
        let image = unsafe { super::super::PluginLibrary::open(std::path::Path::new(&path)) }
            .expect("open the selected MLX hardware fixture library");
        let err = match PluginRuntime::load_from_library(&image, None) {
            Ok(_) => panic!("MLX device mode was treated as a Host plugin"),
            Err(err) => err,
        };
        let message = err.to_string();
        let mlx = memory_info::MemoryDevice {
            kind: ort::OrtMemoryInfoDeviceType_GPU,
            memory_type: ort::OrtDeviceMemoryType_DEFAULT,
            vendor: 0x106b,
            id: 0,
            alignment: 64,
        };
        assert!(
            message.contains(&format!("selected non-Host default memory {mlx:?}"))
                && message.contains("explicitly opt in to Native device execution"),
            "expected a negotiated MLX device refusal, got {message}"
        );
    }
}
