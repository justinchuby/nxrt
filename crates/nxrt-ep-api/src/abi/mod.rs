//! ORT graph ABI bridge for legacy plugin EPs.
//!
//! Projects our IR through the small ONNX Runtime C graph API subset that a
//! plugin EP uses during capability discovery. The bridge deliberately owns the
//! raw FFI boundary here so the rest of the native runtime can keep using safe
//! Rust graph data.

/// Maximum nested-graph depth transported through the ORT callback bridge.
/// Both import and export reject deeper structures before recursive traversal.
pub const MAX_GRAPH_NESTING: usize = 128;

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use nxrt_api as ort;
use nxrt_ir::{Graph, NodeId, ValueId};

use crate::error::{EpError, Result};
use crate::kernel::{Kernel, KernelMatch};
use crate::provider::{DeviceBuffer, EpConfig, EpId, ExecutionProvider, Fence};
mod code;
mod device;
#[doc(hidden)]
pub mod device_region_work;
pub mod device_submission;
pub mod extensions;
mod ffi_helpers;
mod governed;
mod host;
pub mod input_backing;
mod memory_info;
pub mod model_function;
pub mod native_arena;
mod native_spec;
mod output_allocation;
pub mod resources;
mod runtime;
pub mod semantic_state;
mod session_options;
pub use governed::{ForeignDeviceGovernor, GovernedDeviceMemory, GovernedDeviceV1};
pub use native_spec::{
    NativePluginSpec, PluginContract, PluginDeviceEnumeration, PluginDeviceFactory,
    PluginDeviceGeometry, PluginPlacement, StrictDevicePluginSpec,
};
pub use session_options::PluginSessionOptions;
pub use session_options::{
    DEVICE_REGION_PROPOSALS_ONLY, NATIVE_COMPILE_ONLY, STAGED_DEVICE_PARTITIONS,
};

/// Native-only factory export. On failure return a host status and leave the
/// output null; on success return one factory with a `ReleaseEpFactory` export.
pub const GOVERNED_FACTORY_V1: &[u8] = b"nxrt_ep_create_governed_factory_v1";

/// Optional graph-independent CUDA legacy-stream fence and range validation.
/// `(0, 0)` requests a fence without validation. Errors use the supplied host API.
pub const CUDA_LEGACY_STREAM_FENCE_V1: &[u8] = b"nxrt_ep_cuda_legacy_stream_fence_v1\0";
pub type CreateTransportStatus =
    unsafe extern "C" fn(ort::OrtErrorCode, *const std::ffi::c_char) -> *mut ort::OrtStatus;
pub type CudaLegacyStreamFenceV1 =
    unsafe extern "C" fn(CreateTransportStatus, u32, usize, usize) -> *mut ort::OrtStatus;

/// V1 factory construction with a borrowed, device-bound host lease context.
pub type CreateGovernedFactoryV1 = unsafe extern "C" fn(
    *const GovernedDeviceV1,
    *const std::ffi::c_char,
    *const nxrt_api::OrtApiBase,
    *mut *mut nxrt_api::OrtEpFactory,
) -> *mut nxrt_api::OrtStatus;
mod partition_artifact;
pub mod shared_tensor;
mod weights;

#[doc(hidden)]
pub use device::{
    AuthoredRecurrentReplace, DeviceReplayTurnOwner, OwnedPreparedDeviceReplayTurn,
    PreparedDeviceReplay, PreparedDeviceReplayTurn, RecurrentReplaceRole, SharedReplayPositions,
};
pub use device::{
    CompletedDeviceDispatch, DeviceDispatchInput, FixedDeviceFeedback, FixedDeviceSequence,
    FixedFeedbackRun, PendingDeviceDispatch, PluginDeviceAllocation, PluginDeviceInput,
    PluginDeviceOutput, PluginDevicePorts, PluginDeviceStream, PluginDeviceTensor,
    PluginHardwareDevice, PluginOutputDisposition, PreparedBudgetedDispatch,
    PreparedDeviceDispatch, StagedDeviceInput, StagedDeviceRefill,
};
use host::{HostGraph, HostNode, HostSupportInfo, check_status};

/// The Native host ABI used when a caller explicitly manages a plugin factory.
pub fn host_ort_api_base() -> *const ort::OrtApiBase {
    host::ort_api_base()
}

/// Project a provider's private IR through the same read-only graph callbacks
/// used at capability discovery. No library is loaded or provider invoked.
///
/// The graph pointer and objects obtained from it are valid only during
/// the callback. Use the supplied API for these objects, even when the
/// source partition was handed to the provider by a different host.
pub fn with_ort_graph<T>(
    graph: &Graph,
    visit: impl FnOnce(&ort::OrtApi, *const ort::OrtGraph) -> T,
) -> std::result::Result<T, String> {
    let host = HostGraph::new(graph, None, None)?;
    // SAFETY: the Native API table is initialized once and lives for the process.
    Ok(visit(unsafe { &*host::ort_api() }, host.as_ort_graph()))
}

/// Consume a status from a plugin called with the Native host ABI.
///
/// # Safety
/// A non-null status must be a live, owned result allocated by this host.
pub unsafe fn check_host_status(
    path: &Path,
    action: &str,
    status: ort::OrtStatusPtr,
) -> Result<()> {
    check_status(path, action, status)
}

/// Release a status allocated by the Native host ABI.
///
/// # Safety
/// A non-null status must be a live, owned result allocated by this host.
pub unsafe fn release_host_status(status: ort::OrtStatusPtr) {
    host::release_status(status);
}
pub use partition_artifact::{
    PLUGIN_FUSED_DOMAIN, PLUGIN_FUSED_OP, PluginGraphCompilation, PluginPartitionArtifact,
    is_plugin_fused_node, plugin_host_kv_tail_rows, plugin_host_retained_kv_tail_rows,
    plugin_shape_graph, plugin_supports_host_alias,
};
#[cfg(feature = "staged-kv-tail-test-probe")]
pub use partition_artifact::{
    plugin_staged_caller_sized_kv_tail_rows_for_test, plugin_uses_kernel_sized_outputs_for_test,
};
use runtime::{CompiledPorts, PluginKernelShared, PluginRuntime};
pub use runtime::{PluginCompiledKernel, PreparedDeviceInvocation, ResolvedDeviceInvocation};

/// Optional plugin ABI extension for model-local function candidacy before inlining.
pub const RETAIN_MODEL_FUNCTION_SYMBOL: &[u8] = b"nxrt_plugin_retain_model_function";

/// Inspect a bounded protobuf-encoded ONNX FunctionProto before loader inlining.
/// Zero declines retention. One requests regular capability discovery.
/// Tags above one request a provider-local specialization. Such tags only reach
/// a plugin's OrtNode after the host re-verifies the declaration and projected body.
/// This function neither claims a node nor guarantees successful compilation.
pub type RetainModelFunction = unsafe extern "C" fn(*const u8, usize, u64) -> u8;

pub use crate::source_region::{
    CLOSED_SOURCE_REGION_REQUIRED, NativeLeafDecline, NativeLeafNodePolicy, NativeLeafRegionOffers,
    NativeLeafSingleton, NativeLeafSingletonOffer, SourceRegionView as OrtGraphView, SubgraphClaim,
    uses_runtime_leaf_compatibility,
};

/// Result of asking an ORT plugin EP factory whether a cached `EPContext`
/// compatibility string is still valid for the current hardware/driver/SDK.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PluginModelCompatibility {
    /// Cached model is optimal for the current device/EP.
    Optimal,
    /// Cached model can still run, though recompiling may improve performance.
    PreferRecompilation,
    /// Cached model is not compatible and must be recompiled.
    Unsupported,
    /// Plugin factory does not implement `ValidateCompiledModelCompatibilityInfo`.
    Unavailable,
}

/// Metadata for a single `com.microsoft::EPContext` node emitted by an ORT
/// plugin EP during `OrtEp::Compile` when `ep.context_enable=1`.
#[derive(Clone, Debug)]
pub struct PluginEpContextNode {
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<(String, nxrt_ir::Attribute)>,
}

/// A compiled ORT plugin-EP subgraph that can be dispatched by the native executor.
///
/// ORT plugin EPs return opaque `OrtNodeComputeInfo` callbacks instead of native
/// Rust [`Kernel`]s. This wrapper owns the plugin library, EP instance, compute
/// infos, and per-subgraph compute states so the executor can treat each fused
/// subgraph as a normal kernel while preserving the ORT callback lifetimes.
pub struct PluginExecutionPlan {
    // Kept as a lifetime anchor so plugin callbacks remain loaded until all kernels are dropped.
    #[allow(dead_code)]
    inner: Arc<PluginRuntime>,
    kernels: Vec<Arc<PluginKernelShared>>,
    ep_context_nodes: Vec<Option<PluginEpContextNode>>,
    compatibility_info: Option<String>,
}

/// A pinned native plugin image shared by one provider's compile and allocation paths.
#[derive(Clone)]
pub struct PluginLibrary {
    path: std::path::PathBuf,
    image: Arc<code::NativeCodeImage>,
    session_options: PluginSessionOptions,
    contract: PluginContract,
}

impl PluginLibrary {
    /// Fence CUDA legacy stream `1` on `ordinal`, optionally validating a live
    /// device range in that exact primary context. Does not take ownership.
    /// Keep the producer alive on failure: completion may not have been proven.
    /// This does not fence other streams except as ordered by the producer.
    pub fn fence_cuda_legacy_stream(
        &self,
        ordinal: u32,
        range: Option<(std::num::NonZeroUsize, std::num::NonZeroUsize)>,
    ) -> Result<()> {
        let fence = self
            .image
            .extensions()
            .cuda_legacy_stream_fence
            .ok_or_else(|| EpError::EpLoadFailed {
                path: self.path.clone(),
                reason: "CUDA legacy-stream fence v1 unavailable; install a CUDA plugin exporting nxrt_ep_query_extensions_v1 (CAP_CUDA_LEGACY_STREAM_FENCE_V1) or nxrt_ep_cuda_legacy_stream_fence_v1".into(),
            })?;
        let (address, bytes) =
            range.map_or((0, 0), |(address, bytes)| (address.get(), bytes.get()));
        runtime::apply_pre_factory_options(self)?;
        let status = unsafe { fence(host::host_create_status, ordinal, address, bytes) };
        check_status(
            &self.path,
            &format!("CUDA legacy-stream fence on ordinal {ordinal}"),
            status,
        )
    }

    /// Open an explicitly configured plugin library and retain its original image.
    ///
    /// # Safety
    /// The selected image and its native dependencies must be trusted and
    /// implement the configured plugin ABI.
    pub unsafe fn open(path: &Path) -> Result<Self> {
        // SAFETY: the runtime loads this library as native code by explicit configuration.
        let library = unsafe { libloading::Library::new(path) }.map_err(|err| {
            EpError::EpLoadFailed {
                path: path.to_path_buf(),
                reason: format!(
                    "failed to open plugin dynamic library ({err}); fix by building the plugin dylib and passing the correct absolute path"
                ),
            }
        })?;
        // SAFETY: `library` remains owned by `NativeCodeImage` for the entire lifetime of any
        // resolved extension callbacks.
        let extensions =
            unsafe { extensions::ResolvedPluginExtensions::from_library(path, &library) }?;
        Ok(Self {
            path: path.to_path_buf(),
            image: code::NativeCodeImage::with_extensions(library, extensions),
            session_options: PluginSessionOptions::default(),
            contract: PluginContract::host(PluginPlacement::AllowCpuFallback),
        })
    }

    /// Return the negotiated nxrt extension capability bitmask advertised by this plugin.
    #[must_use]
    pub fn extension_capabilities(&self) -> u64 {
        self.image.extensions().capabilities
    }

    /// Whether this image certifies independent ComputeInfo batches for
    /// governed Device registrations. This does not certify stream support
    /// or admit a particular region.
    pub fn supports_independent_compute_infos(&self) -> bool {
        self.image
            .extensions()
            .independent_compute_infos
            .is_some_and(|check| check() == 1)
    }

    /// Probe whether device `ordinal` is available when this plugin advertises
    /// [`extensions::CAP_DEVICE_PROBE_V1`].
    #[must_use]
    pub fn probe_device_available(&self, ordinal: u32) -> Option<bool> {
        let probe = self.image.extensions().probe_device_available?;
        // SAFETY: `self.image` retains the dynamic library for the duration of the call.
        Some(unsafe { probe(ordinal) == 1 })
    }

    /// Query the free and total memory visible to this exact plugin image on
    /// `ordinal`. `None` means the image did not advertise a memory probe.
    /// This is a snapshot, not an allocation or reservation.
    pub fn probe_device_memory(
        &self,
        ordinal: u32,
    ) -> Result<Option<extensions::DeviceMemoryInfo>> {
        self.image.extensions().device_memory(&self.path, ordinal)
    }

    /// Query the plugin's live retained object count when it advertises
    /// [`extensions::CAP_QUERY_UNLOAD_READINESS_V1`].
    pub fn query_unload_readiness(&self) -> Result<Option<u64>> {
        // SAFETY: `self.image` retains the plugin library while the callback executes.
        unsafe { self.image.extensions().query_unload_readiness(&self.path) }
    }

    /// Supply validated immutable options for every EP created from this image.
    /// Options are read during CreateEp only; inference dispatch does not inspect them.
    pub fn with_session_config(mut self, options: PluginSessionOptions) -> Self {
        self.session_options = options;
        self
    }

    /// Opt in to opaque device I/O for stateless regions with a standard factory.
    /// Ordinary compilation requires static shapes.
    /// AllowCpuFallback stages each selected region through Host memory. Exclusive
    /// requires complete coverage and permits resident bindings.
    /// Immutable dense initializers are available in Compile, not Compute.
    ///
    /// # Safety
    /// If claiming with `drop_constant_initializers`, the plugin must copy or
    /// upload needed initializer data into its own storage during Compile.
    /// A stream-aware plugin must submit invocation work to the supplied stream
    /// (or order it before that stream's `Flush` completes).
    /// For every pair accepted by `CanCopy`, a successful `CopyTensors` with
    /// null streams must have finished accessing both endpoints on return.
    /// This includes same-device copies between distinct resident allocations.
    /// An `ORT_INVALID_ARGUMENT` Compute error is recoverable only after this
    /// same stream's `Flush` proves that every use of invocation buffers ended.
    /// A single-output plugin without stream support must order its synchronous
    /// readback after the output's producer on the calling thread. Multiple
    /// outputs require a stream completion proof. For an admitted partition it
    /// must not retain or use boundary allocations or Compute state in any
    /// detached work that can outlive that readback. Readback is not a general
    /// device or stream fence.
    pub unsafe fn with_device_execution(
        mut self,
        enumeration: PluginDeviceEnumeration,
        placement: PluginPlacement,
    ) -> Self {
        self.contract = PluginContract::device(
            placement,
            PluginDeviceFactory::Standard(enumeration),
            match placement {
                PluginPlacement::Exclusive => {
                    native_spec::DeviceIo::Resident(PluginDeviceGeometry::Static)
                }
                PluginPlacement::AllowCpuFallback => native_spec::DeviceIo::Staged,
            },
        );
        self
    }

    /// Read the optional function-candidacy callback from the pinned image.
    ///
    /// # Safety
    /// The returned callback must only be invoked under this ABI's contract
    /// while a clone of this library remains live.
    pub unsafe fn retain_model_function(&self) -> Option<RetainModelFunction> {
        self.image.extensions().retain_model_function
    }

    /// Resolve classification bound to this library's exact pinned factory options.
    ///
    /// # Safety
    /// The caller must have selected the plugin-enumerated standard strict
    /// symbolic Device profile when opening this library.
    #[doc(hidden)]
    pub unsafe fn classify_configured_model_function(
        &self,
        function: &[u8],
        opset: u64,
    ) -> Option<u8> {
        let callback = self.image.extensions().retain_configured_model_function?;
        let (keys, values): (Vec<_>, Vec<_>) = self
            .session_options
            .pre_factory
            .iter()
            .map(|(key, value)| (key.as_ptr(), value.as_ptr()))
            .unzip();
        // SAFETY: the image stays loaded and receives live borrowed bytes and
        // canonical C strings for the duration of this synchronous call.
        Some(unsafe {
            callback(
                function.as_ptr(),
                function.len(),
                opset,
                keys.as_ptr(),
                values.as_ptr(),
                keys.len(),
            )
        })
    }

    #[doc(hidden)]
    pub fn has_configured_model_function_matcher(&self) -> bool {
        self.image
            .extensions()
            .retain_configured_model_function
            .is_some()
    }

    /// Discover the optional allocator from this already loaded plugin image.
    pub fn shared_tensor_allocator(
        &self,
        registration: Option<&CStr>,
    ) -> Result<Option<Arc<shared_tensor::PluginSharedTensorAllocator>>> {
        if self.contract.governed_memory().is_some() {
            return Err(EpError::EpLoadFailed {
                path: self.path.clone(),
                reason: "legacy shared allocation cannot honor Native governed Device memory; use the governed factory's Device allocator".into(),
            });
        }
        shared_tensor::PluginSharedTensorAllocator::from_image(&self.image, registration)
    }

    /// Ask the plugin's `OrtEpFactory::ValidateCompiledModelCompatibilityInfo`
    /// whether a previously cached `EPContext` compatibility string is valid on
    /// this device/driver/SDK, passing the exact hardware descriptor used by
    /// `CreateEp` for this library. Returns [`PluginModelCompatibility::Unavailable`]
    /// when the factory does not implement the hook or when the profile's
    /// hardware descriptor is not statically known.
    pub fn validate_compiled_model_compatibility(
        &self,
        registration: Option<&CStr>,
        device_type: nxrt_ir::DeviceType,
        compatibility_info: &str,
    ) -> Result<PluginModelCompatibility> {
        let hw_device = match (self.contract.host_accessible(), device_type) {
            (true, nxrt_ir::DeviceType::Cpu) => device::cpu_hardware_device(),
            // Non-CPU Host-profile plugins (e.g. QNN HTP selected via
            // `backend_path`) do not have a platform-enumerated accelerator
            // OrtHardwareDevice here; passing a synthetic CPU descriptor would
            // misreport hardware incompatibility. Let the EP's own Compile()
            // on the real backend validate the cached EPContext binary.
            _ => return Ok(PluginModelCompatibility::Unavailable),
        };
        let compat_c = CString::new(compatibility_info).map_err(|_| EpError::EpLoadFailed {
            path: self.path.clone(),
            reason: "compiled model compatibility string contains an interior NUL byte".into(),
        })?;
        let runtime = PluginRuntime::create_factory_only(self, registration)?;
        if unsafe { (*runtime.factory).ort_version_supported } < 23 {
            return Ok(PluginModelCompatibility::Unavailable);
        }
        let Some(validate) = (unsafe { (*runtime.factory).ValidateCompiledModelCompatibilityInfo })
        else {
            return Ok(PluginModelCompatibility::Unavailable);
        };
        let hardware = [hw_device];
        let mut compat = ort::OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
        let status = unsafe {
            validate(
                runtime.factory,
                hardware.as_ptr(),
                hardware.len(),
                compat_c.as_ptr(),
                &mut compat,
            )
        };
        if !status.is_null() {
            host::release_status(status);
            return Ok(PluginModelCompatibility::Unsupported);
        }
        Ok(match compat {
            ort::OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL => {
                PluginModelCompatibility::Optimal
            }
            ort::OrtCompiledModelCompatibility_EP_SUPPORTED_PREFER_RECOMPILATION => {
                PluginModelCompatibility::PreferRecompilation
            }
            ort::OrtCompiledModelCompatibility_EP_UNSUPPORTED => {
                PluginModelCompatibility::Unsupported
            }
            _ => PluginModelCompatibility::Unavailable,
        })
    }
}

/// An ORT plugin EP loaded through its stable C ABI.
///
/// Plugin EPs claim and compile *graphs*, rather than individual Rust
/// [`Node`](nxrt_ir::Node)s. Consequently, [`ExecutionProvider::supports_op`] intentionally
/// declines individual-node dispatch; use [`PluginExecutionPlan::compile`] to
/// query its graph-level capabilities and obtain runnable kernels.
pub struct LegacyOrtEp {
    _inner: PluginRuntime,
    name: String,
}

impl LegacyOrtEp {
    /// Load and instantiate an ORT plugin EP from `path`.
    ///
    /// `legacy.registration_name`, when present in `config`, is passed to the
    /// plugin's `CreateEpFactories` entry point. See [`PluginSessionOptions::new`]
    /// for pre-factory configuration; ordinary entries are exposed during CreateEp.
    pub fn load(path: impl AsRef<Path>, config: &EpConfig) -> Result<Self> {
        let path = path.as_ref();
        let registration_name = config
            .options
            .get("legacy.registration_name")
            .map(|name| {
                CString::new(name.as_str()).map_err(|_| EpError::EpLoadFailed {
                    path: path.to_path_buf(),
                    reason: "legacy.registration_name contains an interior NUL byte".into(),
                })
            })
            .transpose()?;
        let options = PluginSessionOptions::new(
            config
                .options
                .iter()
                .filter(|(key, _)| key.as_str() != "legacy.registration_name")
                .map(|(key, value)| (key.clone(), value.clone())),
        )?;
        Self::load_with_registration_name(path, registration_name.as_deref(), options)
    }

    fn load_with_registration_name(
        path: &Path,
        registration_name: Option<&CStr>,
        options: PluginSessionOptions,
    ) -> Result<Self> {
        // SAFETY: the caller explicitly selected this native plugin.
        let library = unsafe { PluginLibrary::open(path) }?.with_session_config(options);
        let inner = PluginRuntime::load_from_library(&library, registration_name)?;
        let name = unsafe {
            (*inner.factory).GetName.and_then(|get_name| {
                let name = get_name(inner.factory);
                (!name.is_null()).then(|| CStr::from_ptr(name).to_string_lossy().into_owned())
            })
        }
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|stem| stem.to_str())
                .map_or_else(|| "legacy_ort_ep".into(), |stem| format!("legacy_{stem}"))
        });
        Ok(Self {
            _inner: inner,
            name,
        })
    }
}

impl ExecutionProvider for LegacyOrtEp {
    fn name(&self) -> &str {
        &self.name
    }

    fn device_type(&self) -> nxrt_ir::DeviceType {
        // The plugin-EP ABI does not expose a portable device-type query.
        nxrt_ir::DeviceType::Custom(0)
    }

    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::new(self.device_type(), 0)
    }

    fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        _op: &nxrt_ir::Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _input_dtypes: &[nxrt_ir::DataType],
        _layouts: &[nxrt_ir::TensorLayout],
    ) -> KernelMatch {
        KernelMatch::unsupported(
            "legacy ORT plugin EPs select graph subgraphs through PluginExecutionPlan, not individual nodes",
        )
    }

    fn get_kernel(
        &self,
        _op: &nxrt_ir::Node,
        _shapes: &[Vec<usize>],
        _opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        Err(EpError::KernelFailed(format!(
            "{} requires graph-level PluginExecutionPlan compilation before dispatch",
            self.name
        )))
    }

    fn allocate(&self, _size: usize, _alignment: usize) -> Result<DeviceBuffer> {
        Err(EpError::KernelFailed(format!(
            "{} does not expose allocation through the legacy plugin EP ABI",
            self.name
        )))
    }

    fn deallocate(&self, _buffer: DeviceBuffer) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{} does not expose deallocation through the legacy plugin EP ABI",
            self.name
        )))
    }

    fn copy(&self, _src: &DeviceBuffer, _dst: &mut DeviceBuffer, _size: usize) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{} does not expose copies through the legacy plugin EP ABI",
            self.name
        )))
    }

    fn copy_async(
        &self,
        _src: &DeviceBuffer,
        _dst: &mut DeviceBuffer,
        _size: usize,
    ) -> Result<Fence> {
        Err(EpError::KernelFailed(format!(
            "{} does not expose asynchronous copies through the legacy plugin EP ABI",
            self.name
        )))
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

/// Whether capability discovery may decline the entire graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PluginClaimRequirement {
    AtLeastOneNode,
    AllowNoNodes,
    CompleteTensorBody,
}

/// Strict Device capability discovery separates missing coverage from a
/// failed plugin operation.
pub enum StrictDeviceRegionDiscovery {
    Complete {
        claim: SubgraphClaim,
        /// Owned work supplied by the backend for precisely this claim.
        lowered_work: Option<Arc<[crate::KernelStructure]>>,
        /// Stream capability advertised by the factory that made the offer.
        stream_aware: bool,
    },
    Declined(EpError),
}

/// Capability-only queries on one registration. Host plugins can inspect
/// several separate graph projections without reopening their factory.
pub struct PluginCapabilityProbe<'registration> {
    library: &'registration PluginLibrary,
    registration_name: Option<&'registration CStr>,
    runtime: Option<PluginRuntime>,
    _thread_local: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl<'registration> PluginCapabilityProbe<'registration> {
    /// Bind the registration. The first valid graph projection opens it.
    pub fn new(
        library: &'registration PluginLibrary,
        registration_name: Option<&'registration CStr>,
    ) -> Self {
        Self {
            library,
            registration_name,
            runtime: None,
            _thread_local: std::marker::PhantomData,
        }
    }

    /// Query one source projection with fresh graph and support-info handles.
    /// Those handles expire when the capability callback returns. This does
    /// not compile or publish artifacts. Use `StrictDeviceProbe` for batches
    /// of separately confirmed Device regions.
    pub fn query(
        &mut self,
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        model_path: Option<&Path>,
        resource_domain: Option<&crate::resources::ResourceDomain>,
    ) -> Result<Vec<SubgraphClaim>> {
        if self.runtime.is_some() && !self.library.contract.host_accessible() {
            return Err(EpError::KernelFailed(
                "reusing a capability probe requires a Host plugin registration; open a separate probe or use strict Device discovery".into(),
            ));
        }
        let host = HostGraph::new_with_model_path(
            graph,
            resource_domain.cloned(),
            initializer_resolver,
            model_path,
        )
        .map_err(|reason| EpError::EpLoadFailed {
            path: self.library.path.clone(),
            reason,
        })?;
        let runtime = match &mut self.runtime {
            Some(runtime) => runtime,
            slot @ None => slot.insert(PluginRuntime::load_from_library(
                self.library,
                self.registration_name,
            )?),
        };
        Ok(query_plugin_support(runtime, &host)?.into_claims(graph, EpId(0)))
    }
}

/// Cold, capability-only probes on one strict Device registration. A raw
/// proposal still needs complete-claim verification on its isolated source.
pub struct StrictDeviceProbe<'registration> {
    library: &'registration PluginLibrary,
    registration_name: Option<&'registration CStr>,
    geometry: PluginDeviceGeometry,
    confirmation_runtime: Option<PluginRuntime>,
    proposal_runtime: Option<PluginRuntime>,
    _thread_local: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl<'registration> StrictDeviceProbe<'registration> {
    /// Bind the registration without opening either runtime. Exact
    /// confirmation opens its own runtime after the geometry check.
    pub fn new(
        library: &'registration PluginLibrary,
        registration_name: Option<&'registration CStr>,
        geometry: PluginDeviceGeometry,
    ) -> Result<Self> {
        Self::validate_profile(library)?;
        Ok(Self {
            library,
            registration_name,
            geometry,
            confirmation_runtime: None,
            proposal_runtime: None,
            _thread_local: std::marker::PhantomData,
        })
    }

    /// Check that each supplied port has a nonempty, addressable static
    /// Device tensor representation. This does not prove a complete region
    /// or authorize compilation. Port IDs must come from the supplied graph.
    pub fn validate_static_ports(
        graph: &Graph,
        ports: impl IntoIterator<Item = ValueId>,
    ) -> Result<()> {
        for id in ports {
            if graph.try_value(id).is_none() {
                return Err(device::kernel_error(format!(
                    "Device port {id:?} is absent from the source graph; validate the source claim first"
                )));
            }
            device::TensorSpec::new(graph, id)?;
        }
        Ok(())
    }

    /// Check canonical retained functions in a flat Device proposal without
    /// isolating it. The source must already carry tags for the pinned image.
    /// Call with members from the supplied graph after validating their IDs.
    pub fn validate_retained_functions(
        graph: &Graph,
        members: impl IntoIterator<Item = NodeId>,
    ) -> Result<()> {
        device::validate_retained_functions(graph, members)
    }

    /// Ask for disjoint, schedulable candidate regions without the normal
    /// whole-graph publication gate. This registration never reaches Compile.
    pub fn source_candidates(
        graph: &Graph,
        resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        model_path: Option<&Path>,
        resource_domain: Option<&crate::resources::ResourceDomain>,
    ) -> Result<Vec<SubgraphClaim>> {
        Self::validate_profile(library)?;
        let runtime = PluginRuntime::load_for_device_proposals(library, registration_name)?;
        Self::query_source_candidates(&runtime, graph, resolver, model_path, resource_domain)
    }

    /// Request source hints using one lazy proposal-only runtime. Each query
    /// projects a fresh graph. Hints still require confirmation on their
    /// exact cuts using the ordinary registration.
    pub fn propose(
        &mut self,
        graph: &Graph,
        resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        model_path: Option<&Path>,
        resource_domain: Option<&crate::resources::ResourceDomain>,
    ) -> Result<Vec<SubgraphClaim>> {
        let runtime = match &mut self.proposal_runtime {
            Some(runtime) => runtime,
            slot @ None => slot.insert(PluginRuntime::load_for_device_proposals(
                self.library,
                self.registration_name,
            )?),
        };
        Self::query_source_candidates(runtime, graph, resolver, model_path, resource_domain)
    }

    fn query_source_candidates(
        runtime: &PluginRuntime,
        graph: &Graph,
        resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        model_path: Option<&Path>,
        resource_domain: Option<&crate::resources::ResourceDomain>,
    ) -> Result<Vec<SubgraphClaim>> {
        let claims = Self::support(runtime, graph, resolver, model_path, resource_domain)?
            .into_claims(graph, EpId(0));
        // Membership validation already establishes the singleton case.
        if claims.iter().any(|claim| claim.node_ids.len() > 1) {
            let cache = nxrt_ir::GraphViewCache::build(graph)?;
            let view = nxrt_ir::GraphView::new(graph, &cache);
            if !OrtGraphView::new(&view).source_regions_are_schedulable(
                claims.iter().map(|claim| claim.node_ids.as_slice()),
            ) {
                return Err(device::kernel_error(
                    "Device source proposals form a cycle when treated as indivisible regions; return disjoint convex cuts that can execute in dependency order",
                ));
            }
        }
        Ok(claims)
    }

    fn validate_profile(library: &PluginLibrary) -> Result<()> {
        if library.contract.resident_binding().is_none() {
            return Err(device::kernel_error(
                "strict Device discovery requires a strict Device plugin registration; select that profile before requesting a closed Device offer",
            ));
        }
        Ok(())
    }

    fn support(
        runtime: &PluginRuntime,
        graph: &Graph,
        resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        model_path: Option<&Path>,
        resource_domain: Option<&crate::resources::ResourceDomain>,
    ) -> Result<HostSupportInfo> {
        let host =
            HostGraph::new_with_model_path(graph, resource_domain.cloned(), resolver, model_path)
                .map_err(|reason| EpError::EpLoadFailed {
                path: runtime.path.clone(),
                reason,
            })?;
        let mut support = query_plugin_support(runtime, &host)?;
        support.validate_strict_device_membership(graph)?;
        support.exclude_runtime_artifacts(graph)?;
        Ok(support)
    }

    /// Prove this complete region can be offered at the configured geometry.
    pub fn confirm(
        &mut self,
        graph: &Graph,
        resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        model_path: Option<&Path>,
        resource_domain: Option<&crate::resources::ResourceDomain>,
    ) -> Result<StrictDeviceRegionDiscovery> {
        if let Err(reason) = device::DeviceGeometry::for_geometry(graph, self.geometry) {
            return Ok(StrictDeviceRegionDiscovery::Declined(reason));
        }
        let runtime = match &mut self.confirmation_runtime {
            Some(runtime) => runtime,
            slot @ None => slot.insert(PluginRuntime::load_from_library(
                self.library,
                self.registration_name,
            )?),
        };
        let support = Self::support(runtime, graph, resolver, model_path, resource_domain)?;
        let lowered_work = support.complete_lowered_work();
        match strict_device_claim(graph, support) {
            Ok(claim) => Ok(StrictDeviceRegionDiscovery::Complete {
                claim,
                lowered_work,
                stream_aware: runtime.supports_device_stream(),
            }),
            Err(reason @ EpError::DeviceClaimDeclined(_)) => {
                Ok(StrictDeviceRegionDiscovery::Declined(reason))
            }
            Err(error) => Err(error),
        }
    }
}

type HostClaimSelector<'a> = dyn FnMut(&[SubgraphClaim], &mut [bool]) + 'a;

/// One unpublished Compile callback. `PluginRuntime` owns its compute infos
/// and initializer lifetimes until all staged groups are published together.
#[derive(Default)]
struct PendingPluginCompilation {
    claims: Vec<SubgraphClaim>,
    infos: Vec<*mut ort::OrtNodeComputeInfo>,
    entries: Vec<PendingKernel>,
    ep_context_nodes: Vec<Option<PluginEpContextNode>>,
    compatibility_info: Option<String>,
    resource_domain: Option<crate::resources::ResourceDomain>,
}

/// Prepared in exactly the same order as the contiguous ORT ComputeInfo
/// array. Each claim carries its own binding and allocation decisions.
struct PendingKernel {
    context: host::HostNodeComputeContext,
    inputs: host::CompiledInputBindings,
    ports: CompiledPorts,
}

fn query_plugin_support(runtime: &PluginRuntime, graph: &HostGraph<'_>) -> Result<HostSupportInfo> {
    let mut support = HostSupportInfo::default();
    // SAFETY: The live EP and graph projection outlive this callback. The
    // plugin writes its claims only into the support-info object we supply.
    let status = unsafe {
        let get_capability = (*runtime.ep).GetCapability.ok_or_else(|| EpError::EpLoadFailed {
            path: runtime.path.clone(),
            reason: "OrtEp.GetCapability is null; use a plugin that implements graph capability discovery".into(),
        })?;
        get_capability(
            runtime.ep,
            graph.as_ort_graph(),
            ptr::from_mut(&mut support).cast(),
        )
    };
    check_status(&runtime.path, "OrtEp.GetCapability", status)?;
    Ok(support)
}

fn strict_device_claim(graph: &Graph, support: HostSupportInfo) -> Result<SubgraphClaim> {
    if !device::referenced_initializers(graph).is_empty()
        && !support.owns_initializers_for_complete_claim()
    {
        return Err(device::claim_declined(
            "Device initializers require one complete claim with drop_constant_initializers; select a plugin that owns initializer storage after Compile",
        ));
    }
    let mut claims = support.into_claims(graph, EpId(0));
    device::canonicalize_complete_claim(graph, &mut claims)?;
    Ok(claims.remove(0))
}

impl PluginExecutionPlan {
    /// Compile selected strict Device regions as independent executables
    /// sharing one registered runtime, allocator domain, and stream authority.
    /// Each callback still receives one complete region. No kernel escapes if
    /// any region is declined or fails to compile. The batch factory must
    /// advertise the same stream capability as discovery before any Compile.
    ///
    /// # Safety
    /// The plugin must keep earlier compute infos live across subsequent
    /// GetCapability and Compile callbacks on the same EP, including failed
    /// calls. Symbolic geometry requires the same
    /// explicit-extent safety contract as [`Self::compile_with_explicit_device_extents`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn compile_strict_device_regions<G: std::borrow::Borrow<Graph>>(
        graphs: impl IntoIterator<Item = Result<G>>,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
        geometry: PluginDeviceGeometry,
        model_path: Option<&Path>,
        expected_stream_aware: bool,
    ) -> Result<Vec<PluginCompiledKernel>> {
        Self::validate_host_provider(host_provider.as_ref())?;
        if library.contract.resident_binding().is_none() {
            return Err(device::kernel_error(
                "selected Device regions need a strict Device plugin registration; staged and Host profiles cannot share this runtime",
            ));
        }
        if library
            .session_options
            .get("ep.context_enable")
            .is_some_and(|value| value != "0")
        {
            return Err(device::kernel_error(
                "selected Device region compilation does not export EPContext; use the whole-model export path",
            ));
        }
        let mut graphs = graphs.into_iter().peekable();
        if graphs.peek().is_none() {
            return Ok(Vec::new());
        }
        let mut runtime = PluginRuntime::load_for_device_batch(library, registration_name)?;
        let actual_stream_aware = runtime.supports_device_stream();
        if actual_stream_aware != expected_stream_aware {
            return Err(runtime.load_error(&format!(
                "Device batch factory changed stream capability (discovery: {expected_stream_aware}, Compile: {actual_stream_aware}); use a plugin registration with stable stream support",
            )));
        }
        let mut pending = Vec::new();
        for (index, graph) in graphs.enumerate() {
            let graph = graph?;
            let prepared = Self::stage_compile(
                &mut runtime,
                graph.borrow(),
                initializer_resolver,
                host_provider.as_ref(),
                PluginClaimRequirement::AtLeastOneNode,
                geometry,
                model_path,
                None,
                index,
            )
            .map_err(|error| {
                device::kernel_error(format!("selected Device region {index}: {error}"))
            })?;
            pending.push(prepared);
        }
        let runtime = Arc::new(runtime);
        let label: Arc<str> = Arc::from(device_label.into());
        pending
            .into_iter()
            .enumerate()
            .map(|(index, prepared)| {
                let (_, plan) = Self::publish_compile(runtime.clone(), prepared, host_provider.clone(), label.clone(), index)?;
                plan.kernel(0).ok_or_else(|| {
                    device::kernel_error(format!("selected Device region {index} did not compile a kernel; correct the plugin's complete-claim implementation"))
                })
            })
            .collect()
    }

    /// Ask a strict Device plugin if it can compile the entire source region
    /// at this geometry. The returned ports are the invocation boundary in
    /// declared order, excluding proven provider-owned initializers.
    /// A coverage or geometry miss declines without calling `Compile`.
    pub fn discover_strict_device_claim(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        geometry: PluginDeviceGeometry,
        model_path: Option<&Path>,
        resource_domain: Option<&crate::resources::ResourceDomain>,
    ) -> Result<StrictDeviceRegionDiscovery> {
        StrictDeviceProbe::new(library, registration_name, geometry)?.confirm(
            graph,
            initializer_resolver,
            model_path,
            resource_domain,
        )
    }

    /// Load `library_path`, run capability discovery, compile the selected fused
    /// groups, and return the claims plus runnable kernels in the same order.
    /// `host_provider` is the caller's configured CPU workspace source for
    /// foreign Compute scratch callbacks; clones preserve its resource domain.
    pub fn compile(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library_path: impl AsRef<Path>,
        registration_name: Option<&CStr>,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        // SAFETY: the execution provider library is explicitly configured as
        // trusted native code, as required by the plugin compiler.
        let library = unsafe { PluginLibrary::open(library_path.as_ref()) }?;
        Self::compile_with_device_label(
            graph,
            initializer_resolver,
            &library,
            registration_name,
            "plugin",
            host_provider,
            PluginClaimRequirement::AtLeastOneNode,
        )
    }

    /// Like [`Self::compile`], but uses `device_label` in fused-dispatch trace spans.
    pub fn compile_with_device_label(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        Self::compile_with_device_label_and_model_path(
            graph,
            initializer_resolver,
            library,
            registration_name,
            device_label,
            host_provider,
            requirement,
            None,
        )
        .map(PluginGraphCompilation::into_parts)
    }

    /// Like [`Self::compile_with_device_label`], also threading `model_path` to
    /// `OrtApi::Graph_GetModelPath` so plugin EPs can resolve relative external
    /// artifacts (such as `embed_mode=0` EPContext binaries).
    /// The compilation borrows the source for retaining ordered partition artifacts.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_with_device_label_and_model_path<'graph>(
        graph: &'graph Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
        model_path: Option<&Path>,
    ) -> Result<PluginGraphCompilation<'graph>> {
        let (claims, plan) = Self::compile_checked(
            graph,
            initializer_resolver,
            library,
            registration_name,
            device_label.into(),
            host_provider,
            requirement,
            PluginDeviceGeometry::Static,
            model_path,
            None,
        )?;
        Ok(PluginGraphCompilation {
            source: graph,
            claims,
            plan,
        })
    }

    /// Select from all validated Host offers before output sizing and `Compile`.
    /// The callback marks accepted indices in an initially false mask. Selected
    /// offers are compiled in discovery order. Declining every offer yields an
    /// empty plan; `requirement` still governs discovery when there are no offers.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_selected_host_claims<'graph>(
        graph: &'graph Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
        model_path: Option<&Path>,
        select: &mut HostClaimSelector<'_>,
    ) -> Result<PluginGraphCompilation<'graph>> {
        if !library.contract.host_accessible()
            || requirement == PluginClaimRequirement::CompleteTensorBody
        {
            return Err(EpError::KernelFailed(
                "claim selection requires a Host plugin graph; use the complete-claim API for a tensor body or Device invocation".into(),
            ));
        }
        let (claims, plan) = Self::compile_checked(
            graph,
            initializer_resolver,
            library,
            registration_name,
            device_label.into(),
            host_provider,
            requirement,
            PluginDeviceGeometry::Static,
            model_path,
            Some(select),
        )?;
        Ok(PluginGraphCompilation {
            source: graph,
            claims,
            plan,
        })
    }

    /// Compile one complete trusted Device partition whose ranked boundary
    /// shapes will be resolved before each invocation. Initializers remain static.
    ///
    /// # Safety
    /// The plugin must support the symbolic graph at Compile. At Compute it
    /// must derive its write geometry from the invocation, check the resulting
    /// output shape with GetOutput, and return errors without writing past the
    /// allocation, even for inconsistent extents. The requirements of
    /// [`PluginLibrary::with_device_execution`] also apply.
    pub unsafe fn compile_with_explicit_device_extents(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<(SubgraphClaim, PluginCompiledKernel)> {
        let (mut claims, plan) = unsafe {
            Self::compile_plan_with_explicit_device_extents(
                graph,
                initializer_resolver,
                library,
                registration_name,
                device_label,
                host_provider,
            )
        }?;
        let kernel = plan.kernel(0).ok_or_else(|| {
            device::kernel_error(
                "complete Device plan has no compiled kernel; check plugin Compile",
            )
        })?;
        Ok((claims.remove(0), kernel))
    }

    /// Compile the explicit Device partition for attachment to a lowered graph.
    ///
    /// # Safety
    /// Same contract as [`Self::compile_with_explicit_device_extents`].
    #[doc(hidden)]
    pub unsafe fn compile_plan_with_explicit_device_extents(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        unsafe {
            Self::compile_plan_with_explicit_device_extents_with_requirement(
                graph,
                initializer_resolver,
                library,
                registration_name,
                device_label,
                host_provider,
                PluginClaimRequirement::AtLeastOneNode,
                None,
            )
            .map(PluginGraphCompilation::into_parts)
        }
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn compile_plan_with_explicit_device_extents_with_requirement<'graph>(
        graph: &'graph Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
        model_path: Option<&Path>,
    ) -> Result<PluginGraphCompilation<'graph>> {
        let (claims, plan) = Self::compile_checked(
            graph,
            initializer_resolver,
            library,
            registration_name,
            device_label.into(),
            host_provider,
            requirement,
            PluginDeviceGeometry::Symbolic,
            model_path,
            None,
        )?;
        Ok(PluginGraphCompilation {
            source: graph,
            claims,
            plan,
        })
    }

    /// Compile one complete tensor body without CPU fallback or splitting the
    /// expert across independently claimed regions. Validate coverage before
    /// invoking plugin Compile; runtime input declarations are prepared by the caller.
    pub fn compile_tensor_body(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: impl Into<String>,
        host_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<(SubgraphClaim, PluginCompiledKernel)> {
        let (mut claims, plan) = Self::compile_checked(
            graph,
            initializer_resolver,
            library,
            registration_name,
            device_label.into(),
            host_provider,
            PluginClaimRequirement::CompleteTensorBody,
            PluginDeviceGeometry::Static,
            None,
            None,
        )?;
        let kernel = plan.kernel(0).ok_or_else(|| EpError::KernelFailed(
            "complete plugin tensor body has no compiled kernel; rebuild the plugin's compile callbacks".into()
        ))?;
        Ok((claims.remove(0), kernel))
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_checked(
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        device_label: String,
        host_provider: Arc<dyn ExecutionProvider>,
        requirement: PluginClaimRequirement,
        geometry: PluginDeviceGeometry,
        model_path: Option<&Path>,
        select_host_claims: Option<&mut HostClaimSelector<'_>>,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        Self::validate_host_provider(host_provider.as_ref())?;
        if geometry == PluginDeviceGeometry::Symbolic
            && library.contract.resident_binding().is_none()
        {
            return Err(device::kernel_error(
                "explicit extents require strict Device execution; opt in with with_device_execution, not staged Device execution",
            ));
        }
        let mut runtime = PluginRuntime::load_from_library(library, registration_name)?;
        let pending = Self::stage_compile(
            &mut runtime,
            graph,
            initializer_resolver,
            host_provider.as_ref(),
            requirement,
            geometry,
            model_path,
            select_host_claims,
            0,
        )?;
        Self::publish_compile(
            Arc::new(runtime),
            pending,
            host_provider,
            Arc::from(device_label),
            0,
        )
    }

    fn validate_host_provider(host_provider: &dyn ExecutionProvider) -> Result<()> {
        if host_provider.device_type() != nxrt_ir::DeviceType::Cpu {
            return Err(EpError::KernelFailed(format!(
                "plugin Host scratch source must be a CPU execution provider, got {:?}; pass this session’s configured Host provider",
                host_provider.device_id()
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_compile(
        runtime: &mut PluginRuntime,
        graph: &Graph,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        host_provider: &dyn ExecutionProvider,
        requirement: PluginClaimRequirement,
        geometry: PluginDeviceGeometry,
        model_path: Option<&Path>,
        select_host_claims: Option<&mut HostClaimSelector<'_>>,
        first_index: usize,
    ) -> Result<PendingPluginCompilation> {
        let library_path = &runtime.path;
        let access = runtime.device.as_ref().map(|device| device.access);
        // Validate a complete resident boundary before calling the plugin.
        // Staged claims have their own concrete ports after isolation.
        let mut resident_geometry = (access == Some(device::DeviceAccess::Resident))
            .then(|| device::DeviceGeometry::for_geometry(graph, geometry))
            .transpose()?;
        let host = HostGraph::new_with_model_path(
            graph,
            host_provider.resource_domain().cloned(),
            initializer_resolver,
            model_path,
        )
        .map_err(|reason| EpError::EpLoadFailed {
            path: library_path.to_path_buf(),
            reason,
        })?;

        let mut support = query_plugin_support(runtime, &host)?;
        if access == Some(device::DeviceAccess::Resident) {
            support.validate_strict_device_membership(graph)?;
        }
        support.exclude_runtime_artifacts(graph)?;
        let mut claims = match access {
            Some(device::DeviceAccess::Resident) => vec![strict_device_claim(graph, support)?],
            Some(device::DeviceAccess::StagingOnly) => support
                .into_claims_with_ownership(graph, EpId(0))
                .into_iter()
                .filter_map(|(claim, owns_initializers)| {
                    let incompatible = claim.input_values.iter().any(|id| {
                        graph.is_initializer(*id)
                            && (!owns_initializers
                                || graph.inputs().contains(id)
                                || graph.sparse_initializers().contains_key(id))
                    });
                    (!incompatible).then_some(claim)
                })
                .collect(),
            None => support.into_claims(graph, EpId(0)),
        };
        if claims.is_empty() {
            if requirement == PluginClaimRequirement::AllowNoNodes
                || (requirement != PluginClaimRequirement::CompleteTensorBody
                    && graph
                        .nodes()
                        .values()
                        .any(|node| node.has_runtime_artifact()))
            {
                // Existing opaque nodes remain independently owned. There is
                // no new Compile work, not an authorization to re-wrap them.
                return Ok(PendingPluginCompilation::default());
            }
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason:
                    "plugin loaded but GetCapability claimed no nodes; fix by selecting a model/operator set the plugin supports or using a different provider"
                        .into(),
            });
        }

        if let Some(select) = select_host_claims {
            let mut selected = vec![false; claims.len()];
            select(&claims, &mut selected);
            let mut selected = selected.into_iter();
            claims.retain(|_| selected.next() == Some(true));
            if claims.is_empty() {
                return Ok(PendingPluginCompilation::default());
            }
        }

        if requirement == PluginClaimRequirement::CompleteTensorBody {
            let complete = claims.len() == 1 && {
                let nodes: HashSet<_> = claims[0].node_ids.iter().copied().collect();
                nodes.len() == claims[0].node_ids.len()
                    && nodes.len() == graph.nodes().len()
                    && graph.nodes().keys().all(|id| nodes.contains(&id))
            };
            if !complete {
                return Err(EpError::KernelFailed(format!(
                    "plugin tensor body requires one complete claim for {} nodes, got {} claims; select a provider that supports the whole expert body instead of CPU fallback or split execution",
                    graph.nodes().len(),
                    claims.len()
                )));
            }
        }

        let compile = unsafe { (*runtime.ep).Compile }.ok_or_else(|| EpError::EpLoadFailed {
            path: library_path.to_path_buf(),
            reason:
                "OrtEp.Compile is null; fix by using a plugin EP that returns OrtNodeComputeInfo for claimed subgraphs"
                    .into(),
        })?;

        let mut subgraphs = Vec::with_capacity(claims.len());
        let mut fused_nodes = Vec::with_capacity(claims.len());
        let mut entries = Vec::with_capacity(claims.len());
        for (index, claim) in claims.iter_mut().enumerate() {
            let ports = match access {
                Some(device::DeviceAccess::Resident) => CompiledPorts::Device(
                    resident_geometry.take().ok_or_else(|| device::kernel_error(
                        "resident Device compilation requires one complete claim; compile separate regions independently",
                    ))?,
                ),
                Some(device::DeviceAccess::StagingOnly) => {
                    let mut region = graph
                        .isolate_region(&claim.node_ids, &claim.input_values, &claim.output_values)
                        .map_err(|error| device::kernel_error(format!("cannot isolate staged Device claim: {error}")))?;
                    claim.input_values.retain(|id| !graph.initializers().contains_key(id));
                    region.set_inputs(claim.input_values.clone());
                    let partition = device::Partition::new(&region)?;
                    if output_allocation::kernel_sized_dtypes(graph, claim)?.is_some() {
                        return Err(device::kernel_error(
                            "staged Device claims require caller-sized outputs; leave kernel-sized outputs to a Host provider",
                        ));
                    }
                    CompiledPorts::Device(device::DeviceGeometry::Static(partition))
                }
                None => output_allocation::kernel_sized_dtypes(graph, claim)?
                    .map_or(CompiledPorts::Host, CompiledPorts::KernelSized),
            };
            let mut compile_claim = claim.clone();
            let mut subgraph = HostGraph::new_for_claim_with_model_path(
                graph,
                claim,
                host.resource_domain.clone(),
                initializer_resolver,
                model_path,
            )
            .map_err(|reason| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason,
            })?;
            let bindings = if access.is_none() {
                if requirement == PluginClaimRequirement::CompleteTensorBody {
                    let (compiled, bindings) = subgraph.bind_complete_claim(graph, claim)?;
                    compile_claim = compiled;
                    host::CompiledInputBindings::compact(bindings)
                } else {
                    subgraph.bind_host_fixed_inputs(graph, claim)?
                }
            } else {
                host::CompiledInputBindings::default()
            };
            subgraphs.push(subgraph);

            let node =
                HostNode::fused(graph, &compile_claim, first_index + index).map_err(|reason| {
                    EpError::EpLoadFailed {
                        path: library_path.to_path_buf(),
                        reason,
                    }
                })?;
            entries.push(PendingKernel {
                context: node.compute_context(),
                inputs: bindings,
                ports,
            });
            fused_nodes.push(node);
        }
        let mut graph_ptrs: Vec<*const ort::OrtGraph> =
            subgraphs.iter().map(HostGraph::as_ort_graph).collect();
        let mut fused_ptrs: Vec<*const ort::OrtNode> = fused_nodes
            .iter()
            .map(|node| (&**node as *const HostNode).cast::<ort::OrtNode>())
            .collect();
        let mut infos: Vec<*mut ort::OrtNodeComputeInfo> = vec![ptr::null_mut(); claims.len()];
        let mut ep_context_nodes: Vec<*mut ort::OrtNode> = vec![ptr::null_mut(); claims.len()];

        // SAFETY: All arrays contain `claims.len()` entries and point to host
        // graph/fused-node projections that remain alive until Compile returns.
        let status = unsafe {
            compile(
                runtime.ep,
                graph_ptrs.as_mut_ptr(),
                fused_ptrs.as_mut_ptr(),
                claims.len(),
                infos.as_mut_ptr(),
                ep_context_nodes.as_mut_ptr(),
            )
        };
        // Retain payloads requested during Compile before any error path can
        // release partially created compute infos.
        for subgraph in &subgraphs {
            subgraph.retain_initializer_owners(&mut runtime.initializer_owners);
        }
        let owned_infos: Vec<_> = infos
            .iter()
            .copied()
            .filter(|info| !info.is_null())
            .collect();
        if !owned_infos.is_empty() {
            runtime.compute_infos.push(owned_infos);
        }
        // Reclaim any plugin-emitted EPContext OrtNodes before checking status
        // so error paths never leak heap allocations created by ModelEditorApi.
        let captured_ep_context_nodes: Vec<Option<PluginEpContextNode>> = ep_context_nodes
            .into_iter()
            .map(|node_ptr| {
                if node_ptr.is_null() {
                    return None;
                }
                // SAFETY: non-null entries were allocated by host_model_editor_create_node.
                let boxed = unsafe { Box::from_raw(node_ptr.cast::<HostNode<'static>>()) };
                Some(boxed.into_plugin_ep_context_node())
            })
            .collect();
        check_status(library_path, "OrtEp.Compile", status)?;
        if infos.iter().any(|info| info.is_null()) {
            return Err(EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason:
                    "OrtEp.Compile returned a null OrtNodeComputeInfo; fix the plugin compile implementation"
                        .into(),
            });
        }
        let compatibility_info = if unsafe { (*runtime.ep).ort_version_supported } >= 23 {
            unsafe { (*runtime.ep).GetCompiledModelCompatibilityInfo }.and_then(|get_compat| {
                let ptr = unsafe { get_compat(runtime.ep, host.as_ort_graph()) };
                if ptr.is_null() {
                    None
                } else {
                    unsafe { CStr::from_ptr(ptr) }
                        .to_str()
                        .ok()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                }
            })
        } else {
            None
        };
        Ok(PendingPluginCompilation {
            claims,
            infos,
            entries,
            ep_context_nodes: captured_ep_context_nodes,
            compatibility_info,
            resource_domain: host.resource_domain.clone(),
        })
    }

    fn publish_compile(
        inner: Arc<PluginRuntime>,
        pending: PendingPluginCompilation,
        host_provider: Arc<dyn ExecutionProvider>,
        device_label: Arc<str>,
        first_index: usize,
    ) -> Result<(Vec<SubgraphClaim>, Self)> {
        if pending.infos.is_empty() {
            return Ok((
                pending.claims,
                Self {
                    inner,
                    kernels: Vec::new(),
                    ep_context_nodes: Vec::new(),
                    compatibility_info: None,
                },
            ));
        }
        let PendingPluginCompilation {
            claims,
            infos,
            entries,
            ep_context_nodes,
            compatibility_info,
            resource_domain,
        } = pending;
        let library_path = &inner.path;
        let semantic_api = semantic_state::load(inner.lib.as_ref());
        let mut kernels = Vec::with_capacity(infos.len());
        for (index, (info, entry)) in infos.into_iter().zip(entries).enumerate() {
            // SAFETY: info is this pinned image's live, non-null Compile result.
            let semantic_state = unsafe { semantic_state::query(&semantic_api, info) };
            if entry.ports.device().is_some() {
                semantic_state.require_stateless()?;
            }
            let create_state = unsafe { (*info).CreateState }.ok_or_else(|| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "OrtNodeComputeInfo[{index}].CreateState is null; fix the plugin compute-info callbacks"
                ),
            })?;
            let compute = unsafe { (*info).Compute }.ok_or_else(|| EpError::EpLoadFailed {
                path: library_path.to_path_buf(),
                reason: format!(
                    "OrtNodeComputeInfo[{index}].Compute is null; fix the plugin compute-info callbacks"
                ),
            })?;
            kernels.push(Arc::new(PluginKernelShared {
                runtime: Arc::clone(&inner),
                host_provider: host_provider.clone(),
                resource_domain: resource_domain.clone(),
                bound_resources: None,
                scratch_peak: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                input_bindings: entry.inputs,
                context_scratch: Mutex::new(Vec::new()),
                info,
                semantic_state,
                create_state,
                compute_context: entry.context,
                compute,
                release_state: unsafe { (*info).ReleaseState },
                states: Mutex::new(HashMap::new()),
                index: first_index + index,
                calls: AtomicU64::new(0),
                device_label: Arc::clone(&device_label),
                ports: entry.ports,
            }));
        }
        Ok((
            claims,
            Self {
                inner,
                kernels,
                ep_context_nodes,
                compatibility_info,
            },
        ))
    }

    /// Return a runnable kernel for the claim at `index`.
    pub fn kernel(&self, index: usize) -> Option<PluginCompiledKernel> {
        self.kernels.get(index).map(|shared| PluginCompiledKernel {
            shared: Arc::clone(shared),
        })
    }

    /// Plugin-emitted `EPContext` nodes returned by `OrtEp::Compile`, aligned
    /// with the compiled claims.
    pub fn ep_context_nodes(&self) -> &[Option<PluginEpContextNode>] {
        &self.ep_context_nodes
    }

    /// Opaque compiled-model compatibility string returned by
    /// `OrtEp::GetCompiledModelCompatibilityInfo`, if implemented by the plugin.
    pub fn compatibility_info(&self) -> Option<&str> {
        self.compatibility_info.as_deref()
    }

    /// Number of fused subgraph compute calls observed through this plan.
    pub fn compute_calls(&self) -> u64 {
        self.kernels
            .iter()
            .map(|kernel| kernel.calls.load(Ordering::Relaxed))
            .sum()
    }
}

impl OrtGraphView<'_, '_> {
    /// Load an ORT plugin-EP dynamic library and run its `GetCapability` method.
    ///
    /// The plugin sees this graph as an `OrtGraph` and reports fused node groups
    /// via `OrtEpGraphSupportInfo_AddNodesToFuse`. This does not compile or run
    /// the groups; it is the Stage-1 capability discovery boundary.
    /// For subsequent compilation use the same source model path, resolver and
    /// Host resource domain.
    pub fn query_plugin_capabilities(
        &self,
        library: &PluginLibrary,
        registration_name: Option<&CStr>,
        initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
        model_path: Option<&Path>,
        resource_domain: Option<&crate::resources::ResourceDomain>,
    ) -> Result<Vec<SubgraphClaim>> {
        PluginCapabilityProbe::new(library, registration_name).query(
            self.view.graph(),
            initializer_resolver,
            model_path,
            resource_domain,
        )
    }
}
