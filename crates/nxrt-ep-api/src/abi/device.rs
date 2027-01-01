use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    ffi::c_void,
    ptr,
    rc::Rc,
    sync::{Arc, Mutex},
};

use nxrt_api as ort;
use nxrt_ir::{DataType, DeviceId, Dim, Graph, SymbolId, ValueId, checked_expected_bytes};

use super::{
    SubgraphClaim,
    host::{
        HostKernelContext, HostKeyValuePairs, HostOrtValue, HostOrtValueStorage,
        HostTensorTypeAndShapeInfo, check_compute_status, status_error,
    },
    memory_info,
    runtime::{PluginKernelShared, PluginRuntime},
};
use crate::tensor::{TensorMut, TensorView};
use crate::{EpError, Result};

struct Hardware {
    kind: ort::OrtHardwareDeviceType,
    vendor: u32,
    id: u32,
    metadata: Option<super::host::HostKeyValuePairs>,
}

static CPU: Hardware = Hardware {
    kind: ort::OrtHardwareDeviceType_CPU,
    vendor: 0,
    id: 0,
    metadata: None,
};

pub(super) fn cpu_hardware_device() -> *const ort::OrtHardwareDevice {
    ptr::from_ref(&CPU).cast()
}

/// Hardware facts supplied by the caller rather than probed by the ABI host.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PluginHardwareDevice {
    kind: ort::OrtHardwareDeviceType,
    vendor: u32,
    id: u32,
}

impl PluginHardwareDevice {
    pub const fn new(kind: ort::OrtHardwareDeviceType, vendor_id: u32, ordinal: u32) -> Self {
        Self {
            kind,
            vendor: vendor_id,
            id: ordinal,
        }
    }

    /// Ordinal of the caller-supplied hardware candidate.
    pub const fn ordinal(&self) -> u32 {
        self.id
    }

    fn hardware(self) -> Hardware {
        Hardware {
            kind: self.kind,
            vendor: self.vendor,
            id: self.id,
            metadata: None,
        }
    }
}

pub(super) unsafe extern "C" fn hardware_type(
    device: *const ort::OrtHardwareDevice,
) -> ort::OrtHardwareDeviceType {
    unsafe { (*device.cast::<Hardware>()).kind }
}

pub(super) unsafe extern "C" fn hardware_vendor(device: *const ort::OrtHardwareDevice) -> u32 {
    unsafe { (*device.cast::<Hardware>()).vendor }
}

pub(super) unsafe extern "C" fn hardware_id(device: *const ort::OrtHardwareDevice) -> u32 {
    unsafe { (*device.cast::<Hardware>()).id }
}

pub(super) unsafe extern "C" fn hardware_metadata(
    device: *const ort::OrtHardwareDevice,
) -> *const ort::OrtKeyValuePairs {
    if device.is_null() {
        return ptr::null();
    }
    unsafe {
        (*device.cast::<Hardware>())
            .metadata
            .as_ref()
            .map_or(ptr::null(), super::host::HostKeyValuePairs::as_ort)
    }
}

struct EpDevice {
    allocators: Option<Vec<memory_info::RegisteredMemoryInfo>>,
    hardware: *const ort::OrtHardwareDevice,
}

struct Discovery {
    factory: *mut ort::OrtEpFactory,
    hardware: *const ort::OrtHardwareDevice,
    virtual_hardware: Option<HashMap<*const ort::OrtHardwareDevice, (Arc<Hardware>, bool)>>,
    devices: HashMap<*mut ort::OrtEpDevice, Box<EpDevice>>,
}

pub(super) unsafe extern "C" fn create_hardware_device(
    kind: ort::OrtHardwareDeviceType,
    vendor: u32,
    id: u32,
    vendor_name: *const std::ffi::c_char,
    metadata: *const ort::OrtKeyValuePairs,
    out: *mut *mut ort::OrtHardwareDevice,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error("CreateHardwareDevice: pass a writable output pointer");
    }
    unsafe { *out = ptr::null_mut() };
    if kind != ort::OrtHardwareDeviceType_GPU
        || id > i32::MAX as u32
        || vendor_name.is_null()
        || !metadata.is_null()
    {
        return status_error(
            "CreateHardwareDevice: Native Device requires GPU hardware, a representable ordinal, a vendor name, and no metadata",
        );
    }
    DISCOVERY.with_borrow_mut(|slot| {
        let Some(devices) = slot.as_mut().and_then(|d| d.virtual_hardware.as_mut()) else {
            return status_error("CreateHardwareDevice: enable empty Device enumeration and create hardware during GetSupportedDevices");
        };
        let hardware = Arc::new(Hardware {
            kind,
            vendor,
            id,
            metadata: super::host::HostKeyValuePairs::clone_from_ort(metadata),
        });
        let handle = Arc::as_ptr(&hardware).cast();
        devices.insert(handle, (hardware, true));
        unsafe { *out = handle.cast_mut() };
        ptr::null_mut()
    })
}

pub(super) unsafe extern "C" fn release_hardware_device(device: *mut ort::OrtHardwareDevice) {
    DISCOVERY.with_borrow_mut(|slot| {
        if let Some((_, active)) = slot
            .as_mut()
            .and_then(|d| d.virtual_hardware.as_mut())
            .and_then(|devices| devices.get_mut(&device.cast_const()))
        {
            *active = false;
        }
    });
}

thread_local! {
    static DISCOVERY: RefCell<Option<Discovery>> = const { RefCell::new(None) };
}

pub(super) unsafe extern "C" fn create_ep_device(
    factory: *mut ort::OrtEpFactory,
    hardware: *const ort::OrtHardwareDevice,
    metadata: *const ort::OrtKeyValuePairs,
    options: *const ort::OrtKeyValuePairs,
    out: *mut *mut ort::OrtEpDevice,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error("CreateEpDevice: pass a writable output pointer");
    }
    unsafe { *out = ptr::null_mut() };
    // The portable outbound adapter supplies empty ORT dictionaries. They
    // carry no discovery configuration and are equivalent to null here.
    // SAFETY: CreateEpDevice's dictionaries come from this host's OrtApi.
    if !unsafe { HostKeyValuePairs::is_empty_ort(metadata) }
        || !unsafe { HostKeyValuePairs::is_empty_ort(options) }
    {
        return status_error(
            "CreateEpDevice: this Native device profile does not support discovery metadata or options; pass null or empty dictionaries",
        );
    }
    DISCOVERY.with_borrow_mut(|slot| {
        let Some(discovery) = slot.as_mut().filter(|d| {
            d.factory == factory && !hardware.is_null() && (d.hardware == hardware
                || d.virtual_hardware.as_ref().and_then(|devices| devices.get(&hardware))
                    .is_some_and(|(_, active)| *active))
        })
        else {
            return status_error("CreateEpDevice: register the discovered hardware from GetSupportedDevices on its calling thread");
        };
        let mut entry = Box::new(EpDevice {
            allocators: Some(Vec::new()),
            hardware,
        });
        let handle = ptr::from_mut(entry.as_mut()).cast();
        discovery.devices.insert(handle, entry);
        unsafe { *out = handle };
        ptr::null_mut()
    })
}

pub(super) unsafe extern "C" fn release_ep_device(device: *mut ort::OrtEpDevice) {
    DISCOVERY.with_borrow_mut(|slot| {
        if let Some(entry) = slot.as_mut().and_then(|d| d.devices.get_mut(&device)) {
            // Keep the handle's address reserved until discovery ends so a
            // late duplicate release cannot retire a new registration.
            entry.allocators.take();
        }
    });
}

pub(super) unsafe extern "C" fn add_allocator_info(
    device: *mut ort::OrtEpDevice,
    info: *const ort::OrtMemoryInfo,
) -> ort::OrtStatusPtr {
    let Some(info) = memory_info::RegisteredMemoryInfo::copy_from(info) else {
        return status_error(
            "EpDevice_AddAllocatorInfo: create a live descriptor with CreateMemoryInfo_V2",
        );
    };
    let (desc, allocator) = memory_info::identity(info.as_ptr()).expect("live registration copy");
    if !matches!(
        desc.memory_type,
        ort::OrtDeviceMemoryType_DEFAULT | ort::OrtDeviceMemoryType_HOST_ACCESSIBLE
    ) || !(allocator == ort::OrtDeviceAllocator
        || (allocator == ort::OrtReadOnlyAllocator
            && desc.memory_type == ort::OrtDeviceMemoryType_DEFAULT))
    {
        return status_error(
            "EpDevice_AddAllocatorInfo: register a supported DEFAULT or HOST_ACCESSIBLE allocator entry",
        );
    }
    DISCOVERY.with_borrow_mut(|slot| {
        let Some(entry) = slot.as_mut().and_then(|d| d.devices.get_mut(&device)) else {
            return status_error("EpDevice_AddAllocatorInfo: register a live device returned by CreateEpDevice in this discovery call");
        };
        let Some(allocators) = entry.allocators.as_mut() else {
            return status_error("EpDevice_AddAllocatorInfo: register a live device returned by CreateEpDevice in this discovery call");
        };
        allocators.retain(|old| {
            !memory_info::identity(old.as_ptr()).is_some_and(|(old, ty)| {
                ty == allocator && old.memory_type == desc.memory_type
            })
        });
        allocators.push(info);
        ptr::null_mut()
    })
}

impl Discovery {
    fn adopt(&mut self, handle: *mut ort::OrtEpDevice) -> Option<Box<EpDevice>> {
        self.devices
            .remove(&handle)
            .filter(|entry| entry.allocators.is_some())
    }
}

pub(super) struct RegisteredDevice {
    hardware: Arc<Hardware>,
    device: Box<EpDevice>,
}

impl RegisteredDevice {
    pub(super) fn open(
        runtime: &super::runtime::PluginRuntime,
        candidate: Option<PluginHardwareDevice>,
    ) -> Result<Self> {
        let hardware = candidate.map(|candidate| Arc::new(candidate.hardware()));
        let hardware_ptr: *const ort::OrtHardwareDevice = hardware
            .as_ref()
            .map_or(ptr::null(), |h| Arc::as_ptr(h).cast());
        let candidates = (!hardware_ptr.is_null()).then_some(hardware_ptr);
        let factory = runtime.factory;
        let get_supported = unsafe { (*factory).GetSupportedDevices }.ok_or_else(|| {
            runtime.load_error("OrtEpFactory.GetSupportedDevices is missing; use a plugin that registers device allocators")
        })?;
        DISCOVERY.with_borrow_mut(|slot| {
            if slot.is_some() {
                return Err(runtime.load_error("nested device discovery is unsupported; register plugins without re-entering discovery"));
            }
            *slot = Some(Discovery { factory, hardware: hardware_ptr, virtual_hardware: candidate.is_none().then(HashMap::new), devices: HashMap::new() });
            Ok(())
        })?;
        let mut out = ptr::null_mut();
        let mut count = 0;
        let candidates = candidates.as_slice();
        let status = unsafe {
            get_supported(
                factory,
                candidates.as_ptr(),
                candidates.len(),
                &mut out,
                1,
                &mut count,
            )
        };
        let mut discovery = DISCOVERY
            .with_borrow_mut(Option::take)
            .expect("active discovery");
        super::host::check_status(&runtime.path, "OrtEpFactory.GetSupportedDevices", status)?;
        let device = discovery.adopt(out);
        match (count, device) {
            (1, Some(device)) => {
                let hardware = hardware.or_else(|| {
                    discovery.virtual_hardware.as_mut()?.remove(&device.hardware).map(|(owner, _)| owner)
                }).ok_or_else(|| runtime.load_error("GetSupportedDevices returned an EP device without owned hardware"))?;
                Ok(Self { hardware, device })
            }
            _ => Err(runtime.load_error("GetSupportedDevices did not register exactly one EP device; select a compatible hardware candidate or a plugin that enumerates its own device")),
        }
    }

    pub(super) fn hardware(&self) -> *const ort::OrtHardwareDevice {
        Arc::as_ptr(&self.hardware).cast()
    }

    pub(super) fn ordinal(&self) -> u32 {
        self.hardware.id
    }

    pub(super) fn resolve(
        &self,
        explicit: Option<memory_info::MemoryDevice>,
    ) -> Option<*const ort::OrtMemoryInfo> {
        self.device
            .allocators
            .as_ref()?
            .iter()
            .map(memory_info::RegisteredMemoryInfo::as_ptr)
            .find(|&info| {
                memory_info::identity(info).is_some_and(|(desc, ty)| {
                    ty == ort::OrtDeviceAllocator
                        && desc != memory_info::host_cpu_memory_device()
                        && desc.kind == ort::OrtMemoryInfoDeviceType_GPU
                        && desc.vendor == self.hardware.vendor
                        && desc.id == self.hardware.id as i32
                        && explicit
                            .map_or(desc.memory_type == ort::OrtDeviceMemoryType_DEFAULT, |id| {
                                id == desc
                            })
                })
            })
    }
}

/// Permission granted by the loaded factory's registration. Geometry and
/// stream availability never grant a caller access to opaque storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DeviceAccess {
    StagingOnly,
    Resident,
}

pub(super) struct DeviceBoundary {
    pub(super) access: DeviceAccess,
    pub(super) stream_aware: bool,
    pub(super) info: *const ort::OrtMemoryInfo,
    transaction: Mutex<DeviceTransaction>,
    allocations: Mutex<HashSet<usize>>,
    #[cfg(test)]
    pub(super) readback_probe: std::sync::OnceLock<fn(&mut HostOrtValue) -> Result<()>>,
}

impl DeviceBoundary {
    pub(super) fn new(
        info: *const ort::OrtMemoryInfo,
        stream_aware: bool,
        access: DeviceAccess,
    ) -> Self {
        Self {
            access,
            info,
            stream_aware,
            transaction: Mutex::new(DeviceTransaction::Idle),
            allocations: Mutex::new(HashSet::new()),
            #[cfg(test)]
            readback_probe: std::sync::OnceLock::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceTransaction {
    Idle,
    Acquiring,
    PreparingDispatch,
    PendingDispatch,
    Quarantined,
}

type ValidateExternalRangeV1 =
    unsafe extern "C" fn(*mut ort::OrtSyncStreamImpl, usize, usize) -> *mut ort::OrtStatus;

pub(super) struct InvocationStream {
    pub(super) raw: *mut ort::OrtSyncStreamImpl,
    release: unsafe extern "C" fn(*mut ort::OrtSyncStreamImpl),
    runtime: Arc<PluginRuntime>,
}

impl InvocationStream {
    pub(super) fn validate_external_device_range(
        &self,
        runtime: &Arc<PluginRuntime>,
        address: usize,
        bytes: usize,
    ) -> Result<()> {
        self.validate_external_range_with(runtime, address, bytes, || {
            self.runtime.lib.extensions().validate_external_device_range
        })
    }

    fn validate_external_range_with(
        &self,
        runtime: &Arc<PluginRuntime>,
        address: usize,
        bytes: usize,
        negotiate: impl FnOnce() -> Option<ValidateExternalRangeV1>,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.runtime, runtime) {
            return Err(kernel_error(
                "external range requires the exact invocation runtime; use its retained stream",
            ));
        }
        let validate = negotiate().ok_or_else(|| {
            kernel_error(
                "plugin lacks external device range validation v1; use plugin-owned storage",
            )
        })?;
        super::host::check_status(
            &runtime.path,
            "nxrt_ep_validate_external_device_range_v1",
            unsafe { validate(self.raw, address, bytes) },
        )
    }

    fn create(runtime: &Arc<PluginRuntime>, boundary: &DeviceBoundary) -> Result<Option<Rc<Self>>> {
        if !boundary.stream_aware {
            return Ok(None);
        }
        let factory = unsafe { &*runtime.factory };
        let mut raw = ptr::null_mut();
        let ep = unsafe { &*runtime.ep };
        let status = if ep.ort_version_supported >= 23
            && let Some(create) = ep.CreateSyncStreamForDevice
        {
            unsafe { create(runtime.ep, boundary.info.cast(), &mut raw) }
        } else {
            let create = factory.CreateSyncStreamForDevice.ok_or_else(|| {
                kernel_error(
                    "stream-aware plugin has no stream creator; supply CreateSyncStreamForDevice",
                )
            })?;
            unsafe { create(runtime.factory, boundary.info.cast(), ptr::null(), &mut raw) }
        };
        let owner = if raw.is_null() {
            None
        } else {
            unsafe { (*raw).Release }.map(|release| Self {
                raw,
                release,
                runtime: Arc::clone(runtime),
            })
        };
        super::host::check_status(&runtime.path, "CreateSyncStreamForDevice", status)?;
        let owner = owner
            .ok_or_else(|| kernel_error("stream creator did not return a stream with Release"))?;
        let table = unsafe { &*raw };
        if !(23..=ort::ORT_API_VERSION).contains(&table.ort_version_supported)
            || table.Flush.is_none()
            || table.GetHandle.is_none()
        {
            return Err(kernel_error(
                "stream requires a compatible ABI, GetHandle, and Flush; use a complete stream-aware plugin",
            ));
        }
        Ok(Some(Rc::new(owner)))
    }

    fn flush(&self, index: usize) -> Result<()> {
        let flush = unsafe { (*self.raw).Flush }.expect("validated stream");
        let started = io::start();
        let status = unsafe { flush(self.raw) };
        if let Some(started) = started {
            io::record(started, 0, !status.is_null(), |io| &mut io.flush);
        }
        check_compute_status(&self.runtime.path, index, status)
            .map_err(|e| kernel_error(format!("OrtSyncStreamImpl.Flush: {e}")))
    }
}

impl Drop for InvocationStream {
    fn drop(&mut self) {
        unsafe { (self.release)(self.raw) };
    }
}

pub(super) struct DeviceBuffer {
    pub(super) token: *mut c_void,
    pub(super) len: usize,
    pub(super) info: *const ort::OrtMemoryInfo,
    allocator: Rc<DeviceAllocator>,
}

mod bound;
mod io;
pub use io::{PluginCalls, PluginDeviceIo};
mod replay;
pub use bound::{
    CompletedDeviceDispatch, DeviceDispatchInput, FixedDeviceFeedback, FixedDeviceSequence,
    FixedFeedbackRun, FixedRecording, PendingDeviceDispatch, PluginDeviceAllocation,
    PluginDevicePorts, PluginDeviceStream, PluginHostReadback, PreparedBudgetedDispatch,
    PreparedDeviceDispatch, StagedDeviceRefill,
};
pub(super) use bound::{DispatchWorkspace, prepare_dispatch};
pub use replay::{
    AuthoredRecurrentReplace, DeviceReplayTurnOwner, OwnedPreparedDeviceReplayTurn,
    PreparedDeviceReplay, PreparedDeviceReplayTurn, RecurrentReplaceRole, SharedReplayPositions,
};
pub(super) use replay::{ReplayMode, prepare_fixed_replay, prepare_replay};
pub(super) use replay::{
    prepare_paired_recurrent, prepare_recurrent_ffn, prepare_recurrent_replace,
};

/// An opaque, completed allocation from a Native plugin invocation.
/// It is thread-local and can only be rebound to its originating runtime.
pub struct PluginDeviceTensor(HostOrtValue);

/// A Host seed or completed device allocation for a resident invocation.
pub enum PluginDeviceInput<'a> {
    /// Contiguous native-endian bytes of the compiled input's shape and dtype.
    Host(&'a [u8]),
    Resident(&'a PluginDeviceTensor),
}

/// Completion disposition for one compiled output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PluginOutputDisposition {
    Host,
    Resident,
}

/// One completed output, in compiled port order.
pub enum PluginDeviceOutput<Host = Vec<u8>> {
    /// Contiguous native-endian tensor bytes.
    Host(Host),
    Resident(PluginDeviceTensor),
}

struct DeviceAllocator {
    raw: *mut ort::OrtAllocator,
    release: unsafe extern "C" fn(*mut ort::OrtEpFactory, *mut ort::OrtAllocator),
    free: unsafe extern "C" fn(*mut ort::OrtAllocator, *mut c_void),
    runtime: Arc<PluginRuntime>,
}

pub(super) struct DeviceScratch {
    info: *const ort::OrtMemoryInfo,
    live: HashSet<*mut c_void>,
    backing: ScratchBacking,
}

enum ScratchBacking {
    Dynamic(bound::DynamicScratch),
    Replay(replay::ScratchLoans),
    Borrowed(bound::DispatchScratch),
}

mod scratch;
pub(super) use scratch::DeviceWorkspace;

impl DeviceBuffer {
    fn validate_binding(&self, runtime: &Arc<PluginRuntime>, spec: &TensorSpec) -> Result<()> {
        if !Arc::ptr_eq(&self.allocator.runtime, runtime)
            || !runtime
                .device
                .as_ref()
                .is_some_and(|device| device.info == self.info)
            || self.len != spec.len
        {
            return Err(kernel_error(format!(
                "cannot bind {:?} {:?}: expected {} bytes from this plan's registered device allocator, got {} bytes; allocate the tensor from this plan",
                spec.dtype, spec.shape, spec.len, self.len
            )));
        }
        Ok(())
    }

    fn bind(self, runtime: &Arc<PluginRuntime>, spec: &TensorSpec) -> Result<HostOrtValue> {
        self.validate_binding(runtime, spec)?;
        spec.value(HostOrtValueStorage::Device(self))
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        // Transfer the token back to the allocator. A valid allocator can
        // publish its replacement from inside Free, before that callback returns.
        self.allocator
            .runtime
            .device
            .as_ref()
            .expect("registered Device allocator")
            .allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.token.addr());
        unsafe { (self.allocator.free)(self.allocator.raw, self.token) };
    }
}

impl Drop for DeviceAllocator {
    fn drop(&mut self) {
        unsafe { (self.release)(self.runtime.factory, self.raw) };
    }
}

pub(super) fn kernel_error(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("Native plugin device execution: {reason}"))
}

pub(super) fn claim_declined(reason: &str) -> EpError {
    EpError::DeviceClaimDeclined(format!("Native plugin device execution: {reason}"))
}

/// Strict Device contracts are flat; only node operands can reference an initializer.
pub(super) fn referenced_initializers(graph: &Graph) -> HashSet<ValueId> {
    graph
        .nodes()
        .values()
        .flat_map(|node| node.input_values())
        .filter(|id| graph.initializers().contains_key(id))
        .collect()
}

/// GetCapability reports node membership, not a positional port ABI. Only an
/// exact complete Strict Device claim can use the model's declared I/O order.
pub(super) fn canonicalize_complete_claim(
    graph: &Graph,
    claims: &mut [SubgraphClaim],
) -> Result<()> {
    let node_error = || {
        claim_declined(
            "the plugin did not claim the complete graph; strict Device requires one complete claim covering every graph node exactly once without CPU fallback",
        )
    };
    let [claim] = claims else {
        return Err(node_error());
    };
    if !same_unique_members(&claim.node_ids, graph.nodes().keys()) {
        return Err(node_error());
    }

    // The Device contract already requires immutable, non-overridable
    // initializers. Prove the full source boundary before removing the
    // plugin-owned initializers from the invocation ports.
    if !same_unique_members(
        &claim.input_values,
        graph
            .inputs()
            .iter()
            .copied()
            .chain(referenced_initializers(graph)),
    ) {
        return Err(kernel_error(
            "strict Device claim inputs do not match the declared inputs and referenced immutable initializers exactly once; check the plugin's complete-graph claim",
        ));
    }
    if !same_unique_members(&claim.output_values, graph.outputs().iter().copied()) {
        return Err(kernel_error(
            "strict Device claim outputs do not match the declared graph outputs exactly once; check the plugin's complete-graph claim",
        ));
    }
    claim.input_values = graph.inputs().to_vec();
    claim.output_values = graph.outputs().to_vec();
    Ok(())
}

fn same_unique_members<T: Copy + Eq + std::hash::Hash>(
    reported: &[T],
    expected: impl IntoIterator<Item = T>,
) -> bool {
    let mut remaining: HashSet<_> = reported.iter().copied().collect();
    remaining.len() == reported.len()
        && expected.into_iter().all(|id| remaining.remove(&id))
        && remaining.is_empty()
}

mod partition;
pub(super) use partition::*;

mod transfer;
use transfer::*;

struct State {
    shared: Arc<PluginKernelShared>,
    raw: *mut c_void,
    release: unsafe extern "C" fn(*mut ort::OrtNodeComputeInfo, *mut c_void),
}

impl State {
    // Count a successful invocation only after its required transfers and
    // completion checks have succeeded, including replay and fixed calls.
    fn record_completion(&self) {
        self.shared
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn compute(&self, context: &mut HostKernelContext<'_>) -> Result<()> {
        let shared = &self.shared;
        invoke_device_compute(context, &shared.runtime, shared.index, |context| unsafe {
            (shared.compute)(shared.info, self.raw, context)
        })
    }

    // The producer may enqueue before failing or unwinding. Retire it only
    // after its exact stream has fenced, including on range rejection.
    fn acquire_external_input(
        &self,
        reservation: &mut bound::DispatchReservation<'_>,
        context: &HostKernelContext<'_>,
        spec: &TensorSpec,
        acquire: &mut dyn FnMut(usize) -> Result<usize>,
    ) -> std::result::Result<HostOrtValue, SubmissionFailure> {
        let stream = context.stream.as_ref().expect("external input stream");
        let get_handle = unsafe { (*stream.raw).GetHandle }.expect("validated stream");
        let handle = unsafe { get_handle(stream.raw) } as usize;
        if handle == 0 {
            return Err(SubmissionFailure::Retire(kernel_error(
                "external producer requires a non-null native invocation stream",
            )));
        }
        let acquired = reservation.acquire_external(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| acquire(handle)))
                .unwrap_or_else(|_| {
                    Err(kernel_error(
                        "external producer panicked during stream acquisition",
                    ))
                })
        });
        acquired
            .and_then(|address| {
                stream.validate_external_device_range(&self.shared.runtime, address, spec.len)?;
                let ptr = ptr::without_provenance_mut(address);
                let mut bindings = context.device_scratch().loans.borrow_mut();
                if !bindings.live.insert(ptr) {
                    return Err(kernel_error(
                        "external producer address aliases another invocation binding",
                    ));
                }
                spec.value(HostOrtValueStorage::ExternalDevice {
                    ptr,
                    len: spec.len,
                    info: bindings.info,
                })
            })
            .map_err(|error| SubmissionFailure::rejected(error, stream.flush(self.shared.index)))
    }

    // Immediate invocations validate every output after the required fence,
    // even when all outputs stay on Device. A certified replay may discard
    // an incomplete successor without quarantining its committed bank.
    fn compute_fenced<'a>(
        &self,
        context: &'a mut HostKernelContext<'_>,
        incomplete: impl FnOnce(EpError) -> SubmissionFailure,
    ) -> std::result::Result<&'a [HostOrtValue], SubmissionFailure> {
        let submitted = self.compute(context);
        finish_compute(context, self.shared.index, submitted)?;
        context.acquired_device_outputs().map_err(incomplete)
    }

    fn context(
        &self,
        inputs: Vec<Option<HostOrtValue>>,
        outputs: Vec<HostOrtValue>,
        live: HashSet<*mut c_void>,
        backing: ScratchBacking,
        stream: Option<Rc<InvocationStream>>,
    ) -> HostKernelContext<'static> {
        let info = self
            .shared
            .runtime
            .device
            .as_ref()
            .expect("Device boundary")
            .info;
        let mut context = HostKernelContext::device(
            inputs,
            outputs,
            DeviceScratch {
                info,
                live,
                backing,
            },
        );
        context.stream = stream;
        context.bind_device_caller(&self.shared);
        context
    }

    fn create(shared: &Arc<PluginKernelShared>) -> Result<Self> {
        let release = shared.release_state.ok_or_else(|| {
            kernel_error("compute info has no ReleaseState; provide same-thread state teardown")
        })?;
        let mut state = Self {
            shared: Arc::clone(shared),
            raw: ptr::null_mut(),
            release,
        };
        let status = shared.call_create_state(&mut state.raw);
        check_compute_status(&shared.runtime.path, shared.index, status)?;
        Ok(state)
    }
}

impl Drop for State {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.release)(self.shared.info, self.raw) };
        }
    }
}

#[cfg(test)]
thread_local! {
    static STAGING_ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

type HostProvider = Arc<dyn crate::ExecutionProvider>;

#[cfg(test)]
use super::host::staging_provider;

pub(super) struct HostStaging {
    // A transfer may outlive the submitting session or enter quarantine.
    // Keep physical backing and its funding together until actual retirement.
    owner: crate::host_output::HostAllocation,
    data: std::ptr::NonNull<u8>,
    // Only the active range is visible to the ABI, even after a larger prefill.
    len: usize,
}

impl HostStaging {
    fn new(host: &HostProvider, spec: &TensorSpec) -> Result<Self> {
        Self::allocate(host, spec.len, spec.dtype.byte_size())
    }

    fn allocate(host: &HostProvider, len: usize, alignment: usize) -> Result<Self> {
        if len == 0 {
            return Err(kernel_error(
                "empty Host staging would have no storage; skip the transfer for a zero-length tensor",
            ));
        }
        // Zero the whole allocation and request physical release on drop.
        // Only the stream or replay owner can keep a reusable workspace.
        let mut owner =
            crate::host_output::HostAllocation::reserve(host, len).map_err(|source| {
                EpError::Backend {
                    operation: "reserve Host staging for Device transfer",
                    source: Box::new(source),
                }
            })?;
        let data =
            std::ptr::NonNull::new(owner.as_mut_ptr().cast::<u8>()).expect("validated Host buffer");
        if !data.as_ptr().addr().is_multiple_of(alignment) {
            return Err(kernel_error(format!(
                "provider '{}' returned misaligned Host staging for {len} bytes. Supply storage aligned to {alignment}",
                host.name()
            )));
        }
        #[cfg(test)]
        STAGING_ALLOCS.with(|n| n.set(n.get() + 1));
        Ok(Self { owner, data, len })
    }

    fn capacity(&self) -> usize {
        self.owner.buffer().len()
    }

    fn reclaim(source: HostOrtValue) -> Self {
        let HostOrtValueStorage::Staging(owner) = source.storage else {
            unreachable!("only owned staging enters the upload workspace")
        };
        owner
    }

    /// Release the old workspace before requesting larger backing. Every
    /// Host tensor allocation already satisfies the native dtype alignments.
    fn workspace(
        host: &HostProvider,
        previous: Option<Self>,
        size: usize,
        alignment: usize,
    ) -> Result<Self> {
        if let Some(mut workspace) = previous {
            if workspace.capacity() >= size && workspace.ptr().addr().is_multiple_of(alignment) {
                workspace.len = size;
                return Ok(workspace);
            }
            workspace.owner.release()?;
        }
        Self::allocate(host, size, alignment)
    }

    fn refill(
        host: &HostProvider,
        previous: Option<Self>,
        bytes: &[u8],
        alignment: usize,
    ) -> Result<Self> {
        let staging = Self::workspace(host, previous, bytes.len(), alignment)?;
        // SAFETY: this exclusive allocation has sufficient extent and alignment.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), staging.ptr(), bytes.len()) };
        Ok(staging)
    }

    pub(super) fn ptr(&self) -> *mut u8 {
        self.data.as_ptr()
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: the sole owner controls this initialized range and the
        // mutable borrow excludes any transfer or recycling of the bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.len()) }
    }

    fn as_bytes(&self) -> &[u8] {
        // SAFETY: allocation zeroes the full capacity. Transfers retain
        // exclusive ownership until completion. Only expose the active range.
        unsafe { std::slice::from_raw_parts(self.ptr(), self.len()) }
    }
}

#[allow(
    clippy::mem_forget,
    reason = "unfenced device work may retain these owners until process exit"
)]
fn quarantine_submission(
    transaction: &mut DeviceTransaction,
    owners: impl Sized,
    error: EpError,
) -> EpError {
    *transaction = DeviceTransaction::Quarantined;
    // Without completion, owners must survive for the process lifetime.
    let _owners = std::mem::ManuallyDrop::new(owners);
    kernel_error(format!(
        "{error}; withheld the output and quarantined the submission because completion is unproven; restart the process before retrying"
    ))
}

// A rejected submission and an uncertain completion have different
// ownership rules even though neither can publish results. A new failure
// (e.g. during a subsequent copy) requires its own completion proof.
#[derive(Debug)]
enum SubmissionFailure {
    Retire(EpError),
    Quarantine(EpError),
}

impl From<EpError> for SubmissionFailure {
    fn from(error: EpError) -> Self {
        Self::Quarantine(error)
    }
}

impl SubmissionFailure {
    fn rejected(error: EpError, fence: Result<()>) -> Self {
        match fence {
            Ok(()) => Self::Retire(error),
            Err(fence) => Self::Quarantine(kernel_error(format!(
                "{error}; fencing the failed Device dispatch also failed: {fence}"
            ))),
        }
    }

    fn resolve(self, reservation: bound::DispatchReservation<'_>, owners: impl Sized) -> EpError {
        match self {
            Self::Retire(error) => error,
            Self::Quarantine(error) => reservation.quarantine(owners, error),
        }
    }
}

fn after_fence(
    submitted: Result<()>,
    fence: Result<()>,
) -> std::result::Result<(), SubmissionFailure> {
    match submitted {
        Err(error) => Err(SubmissionFailure::rejected(error, fence)),
        Ok(()) => fence.map_err(SubmissionFailure::Quarantine),
    }
}

fn finish_compute(
    context: &HostKernelContext<'_>,
    index: usize,
    submitted: Result<()>,
) -> std::result::Result<(), SubmissionFailure> {
    // The ordinary plugin contract only permits recovery from rejected
    // arguments. Replay has its own certified write bounds. A prepared
    // dispatch explicitly owns every outstanding port until its fence.
    #[allow(
        clippy::unnecessary_cast,
        reason = "OrtErrorCode is platform-dependent"
    )]
    const INVALID_ARGUMENT: u32 = ort::ORT_INVALID_ARGUMENT as u32;
    let refused: fn(EpError) -> SubmissionFailure = if let Some(stream) = &context.stream
        && (submitted.is_ok()
            || context.device_replay.is_some()
            || matches!(
                &submitted,
                Err(EpError::PluginExecutionFailed {
                    code: INVALID_ARGUMENT,
                    ..
                })
            )) {
        after_fence(submitted, stream.flush(index))?;
        SubmissionFailure::Retire
    } else {
        submitted?;
        // An ignored scratch refusal without a fence cannot release the call.
        SubmissionFailure::Quarantine
    };
    context.device_scratch().require_complete().map_err(refused)
}

fn invoke_device_compute(
    context: &mut HostKernelContext<'_>,
    runtime: &PluginRuntime,
    index: usize,
    compute: impl FnOnce(*mut ort::OrtKernelContext) -> ort::OrtStatusPtr,
) -> Result<()> {
    context.device_submission_active = true;
    let status = compute(ptr::from_mut(context).cast());
    context.device_submission_active = false;
    check_compute_status(&runtime.path, index, status)
}

enum StreamInputs<'a> {
    Ports(Vec<PluginDeviceInput<'a>>),
    // ExternalDeviceInvocation certifies one port. Keep the producer and
    // its code image alive through the fence, even on acquisition failure.
    External(Box<dyn FnMut(usize) -> Result<usize>>),
}

/// Own the destination before submitting any transfer. All implementations
/// travel through the same completion and quarantine paths. Only a successful
/// readback can turn this storage into a result.
pub(super) trait ReadbackTarget: Copy {
    type Output;
    fn prepare_readback(self, spec: &TensorSpec, host: &HostProvider) -> Result<HostOrtValue>;
    fn finish(self, host: HostOrtValue) -> Self::Output;
}

#[derive(Clone, Copy)]
pub(super) struct StagedReadback;

impl ReadbackTarget for StagedReadback {
    type Output = Vec<u8>;

    fn prepare_readback(self, spec: &TensorSpec, host: &HostProvider) -> Result<HostOrtValue> {
        spec.value(HostOrtValueStorage::Staging(HostStaging::new(host, spec)?))
    }

    fn finish(self, host: HostOrtValue) -> Vec<u8> {
        let HostOrtValueStorage::Staging(bytes) = host.storage else {
            unreachable!("private Host staging")
        };
        bytes.as_bytes().to_vec()
    }
}

/// A complete read into a stream's reusable synchronous transfer workspace.
/// Never use this for a prefix, whose suffix must be initialized separately.
#[derive(Clone, Copy)]
struct WorkspaceReadback<'a>(&'a SyncTransfers);

impl ReadbackTarget for WorkspaceReadback<'_> {
    type Output = HostStaging;

    fn prepare_readback(self, spec: &TensorSpec, _host: &HostProvider) -> Result<HostOrtValue> {
        let workspace = HostStaging::workspace(
            &self.0.host,
            self.0.staging.take(),
            spec.len,
            spec.dtype.byte_size(),
        )?;
        spec.value(HostOrtValueStorage::Staging(workspace))
    }

    fn finish(self, host: HostOrtValue) -> HostStaging {
        HostStaging::reclaim(host)
    }
}

/// Download a nonempty prefix into a larger, zero-initialized Host
/// allocation. Only the prefix is visible to the plugin.
#[derive(Clone, Copy, Debug)]
pub struct ReadbackPrefix {
    pub bytes: usize,
    pub destination_bytes: usize,
}

/// Exclusive Host backing for a series of synchronous input transfers.
/// Move it into each staged input. Only a completed upload can return it.
pub struct DeviceInputWorkspace(HostStaging);

impl DeviceInputWorkspace {
    pub(super) fn reserve(host: &HostProvider, bytes: usize) -> Result<Self> {
        let alignment = nxrt_ir::TensorLayout::contiguous().alignment;
        HostStaging::allocate(host, bytes, alignment).map(Self)
    }

    fn prepare(
        workspace: Option<Self>,
        host: &HostProvider,
        spec: &TensorSpec,
        prefix: usize,
    ) -> Result<HostStaging> {
        let Some(Self(mut staging)) = workspace else {
            return HostStaging::new(host, spec);
        };
        let owner = staging.owner.provider();
        if !Arc::ptr_eq(host, owner) || staging.capacity() < spec.len {
            return Err(kernel_error(format!(
                "input requires {} Host staging bytes from '{}', got {} bytes from '{}'. Reserve the largest input on this invocation before transferring",
                spec.len,
                host.name(),
                staging.capacity(),
                owner.name()
            )));
        }
        // A successful readback replaces the prefix. Never expose stale
        // bytes from a previous slot through the writable destination.
        staging.len = spec.len;
        staging.as_bytes_mut()[prefix..].fill(0);
        Ok(staging)
    }
}

/// Stage the source at the beginning of one zeroed upload allocation.
/// Only the source extent is accessible through the readback ABI.
#[derive(Clone, Copy)]
struct UploadReadback<'a>(&'a TensorSpec);

impl UploadReadback<'_> {
    fn prepare_readback(
        self,
        source: &TensorSpec,
        host: &HostProvider,
        workspace: Option<DeviceInputWorkspace>,
    ) -> Result<HostOrtValue> {
        let target = self.0;
        if source.dtype != target.dtype || source.len == 0 || source.len > target.len {
            return Err(kernel_error(format!(
                "cannot stage {:?} ({} bytes) in a {:?} input ({} bytes). Use a nonempty source of the same type that fits the destination",
                source.dtype, source.len, target.dtype, target.len
            )));
        }
        let mut staging = DeviceInputWorkspace::prepare(workspace, host, target, source.len)?;
        staging.len = source.len;
        source.value(HostOrtValueStorage::Staging(staging))
    }

    fn finish(self, host: HostOrtValue) -> HostStaging {
        let mut staging = HostStaging::reclaim(host);
        // Restore the input extent, never spare capacity, only after synchronous
        // completion. The untouched suffix is still zero initialized.
        staging.len = self.0.len;
        staging
    }
}

impl ReadbackTarget for &Arc<dyn crate::ExecutionProvider> {
    type Output = PluginHostReadback;

    fn prepare_readback(self, spec: &TensorSpec, _host: &HostProvider) -> Result<HostOrtValue> {
        spec.value(HostOrtValueStorage::Output(
            crate::host_output::HostAllocation::new(self, spec.len)?,
        ))
    }

    fn finish(self, host: HostOrtValue) -> PluginHostReadback {
        PluginHostReadback::completed(host)
    }
}

// The ORT adapter uploads synchronously and reads every port. Prepared
// calls upload on the stream even when all their outputs go to Host.
// Slot numbers belong to the plan, never to the per-call destinations.
#[derive(Clone, Copy)]
enum ReadbackPlan<'a> {
    Blocking,
    Prepared(&'a [usize]),
}

impl ReadbackPlan<'_> {
    fn slots(self, outputs: usize) -> impl ExactSizeIterator<Item = usize> {
        let count = match self {
            Self::Blocking => outputs,
            Self::Prepared(slots) => slots.len(),
        };
        (0..count).map(move |i| match self {
            Self::Blocking => i,
            Self::Prepared(slots) => slots[i],
        })
    }

    fn prepare(
        self,
        contract: &Partition,
        host: &HostProvider,
        target: impl ReadbackTarget,
    ) -> Result<Vec<HostOrtValue>> {
        self.slots(contract.output_count())
            .map(|i| target.prepare_readback(&contract.outputs[i], host))
            .collect()
    }

    // Keep every destination private until the entire batch succeeds.
    fn complete(
        self,
        state: &State,
        transfer: Option<&Transfer>,
        written: &[HostOrtValue],
        destinations: &mut [HostOrtValue],
    ) -> Result<()> {
        let slots = self.slots(written.len());
        debug_assert_eq!(slots.len(), destinations.len());
        for (slot, dst) in slots.zip(destinations) {
            let transfer = transfer.expect("each planned Host output has a transfer");
            #[cfg(test)]
            if let Some(probe) = transfer
                .runtime
                .device
                .as_ref()
                .unwrap()
                .readback_probe
                .get()
            {
                probe(dst)?;
            }
            transfer.copy(
                state.shared.index,
                "device-to-Host readback",
                &written[slot],
                dst,
            )?;
        }
        state.record_completion();
        Ok(())
    }
}

fn staged_value(
    host: &HostProvider,
    spec: &TensorSpec,
    bytes: &[u8],
    idle: Option<HostStaging>,
) -> Result<HostOrtValue> {
    debug_assert_eq!(spec.len, bytes.len());
    spec.value(HostOrtValueStorage::Staging(HostStaging::refill(
        host,
        idle,
        bytes,
        spec.dtype.byte_size(),
    )?))
}

fn seal_host_indices(staged: &HostOrtValue, spec: &TensorSpec, bound: i64) -> Result<()> {
    let HostOrtValueStorage::Staging(storage) = &staged.storage else {
        return Err(kernel_error(
            "retained index validation requires the owned Host staging allocation",
        ));
    };
    let width = spec.dtype.byte_size();
    if bound <= 0
        || !matches!(spec.dtype, DataType::Int32 | DataType::Int64)
        || spec.len == 0
        || storage.len() != spec.len
        || !spec.len.is_multiple_of(width)
    {
        return Err(kernel_error(
            "retained index validation requires exact nonempty signed Host bytes and a positive logical bound",
        ));
    }

    for (offset, word) in storage.as_bytes().chunks_exact(width).enumerate() {
        let raw = if spec.dtype == DataType::Int32 {
            i64::from(i32::from_ne_bytes(
                word.try_into().expect("four-byte Index32"),
            ))
        } else {
            i64::from_ne_bytes(word.try_into().expect("eight-byte Index64"))
        };
        if !(-bound..bound).contains(&raw) {
            return Err(EpError::InvalidTensorData {
                reason: format!(
                    "retained index {offset} is {raw}, outside [{}, {bound}); supply in-range signed Host indices",
                    -bound
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn retained_signed_index_seal_checks_owned_staging_bytes() {
    for dtype in [DataType::Int32, DataType::Int64] {
        let generate = |indices: [i64; 2]| {
            indices
                .into_iter()
                .flat_map(|index| {
                    if dtype == DataType::Int32 {
                        (index as i32).to_ne_bytes().to_vec()
                    } else {
                        index.to_ne_bytes().to_vec()
                    }
                })
                .collect::<Vec<_>>()
        };
        let spec = TensorSpec {
            dtype,
            shape: vec![2],
            len: 2 * dtype.byte_size(),
        };
        let mut intended = generate([-7, 6]);
        let owned = staged_value(&staging_provider(), &spec, &intended, None).unwrap();
        intended.copy_from_slice(&generate([-8, 7]));
        seal_host_indices(&owned, &spec, 7).unwrap();
        for invalid in [[-8, 0], [0, 7], [i64::from(i32::MIN), 0]] {
            let owned = staged_value(&staging_provider(), &spec, &generate(invalid), None).unwrap();
            assert!(matches!(
                seal_host_indices(&owned, &spec, 7),
                Err(EpError::InvalidTensorData { .. })
            ));
        }
    }
}

// Reserve before borrowing destinations, staging inputs or calling a Host
// allocator. No transaction mutex is held during preparation. A preflight
// failure drops the reservation without marking any work as submitted.
fn submit_streamed<T: ReadbackTarget>(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: StreamInputs<'_>,
    plan: ReadbackPlan<'_>,
    target: T,
) -> Result<Vec<HostOrtValue>> {
    let runtime = &shared.runtime;
    let boundary = runtime.device.as_ref().expect("device runtime");
    let mut reservation =
        bound::DispatchReservation::acquire(boundary, DeviceTransaction::PendingDispatch)?;
    let upload_count = match &inputs {
        StreamInputs::Ports(ports) => validate_device_inputs(contract, ports, false)?,
        StreamInputs::External(_) => 0,
    };
    let host = &shared.host_provider;
    let mut readbacks = plan.prepare(contract, host, target)?;
    let blocking = matches!(plan, ReadbackPlan::Blocking);
    let readback = !readbacks.is_empty();
    // Bind resident inputs directly into their final slots and protect all
    // live tokens before asking the Device allocator for writable storage.
    let mut live = HashSet::new();
    let mut uploads = Vec::with_capacity(upload_count);
    let mut device_inputs = Vec::with_capacity(contract.inputs.len());
    let mut producer = match inputs {
        StreamInputs::Ports(ports) => {
            for (index, (spec, input)) in contract.inputs.iter().zip(ports).enumerate() {
                device_inputs.push(match input {
                    PluginDeviceInput::Resident(tensor) => Some(bind_resident_input(
                        runtime,
                        boundary.info,
                        spec,
                        tensor,
                        &mut live,
                    )?),
                    PluginDeviceInput::Host(bytes) => {
                        if !bytes.is_empty() {
                            uploads.push((index, staged_value(host, spec, bytes, None)?));
                        }
                        None
                    }
                });
            }
            None
        }
        StreamInputs::External(producer) => {
            device_inputs.push(None);
            Some(producer)
        }
    };
    let stream = InvocationStream::create(runtime, boundary)?.ok_or_else(requires_stream)?;
    let allocator = DeviceAllocator::create(runtime)?;
    if producer.is_none() {
        for (slot, spec) in device_inputs.iter_mut().zip(&contract.inputs) {
            if slot.is_none() {
                *slot = Some(
                    allocator
                        .allocate(spec, Some(&mut live))?
                        .bind(runtime, spec)?,
                );
            }
        }
    }
    let upload_action = if blocking {
        "Host-to-device upload"
    } else {
        "resident Host upload"
    };
    let transfer = if readback || !uploads.is_empty() {
        let transfer = Transfer::create(runtime)?;
        let host = memory_info::host_cpu_memory_info().cast();
        if !uploads.is_empty() {
            transfer.check_pair(upload_action, host, boundary.info.cast())?;
        }
        if readback {
            transfer.check_pair("device-to-Host readback", boundary.info.cast(), host)?;
        }
        Some(transfer)
    } else {
        None
    };
    let outputs = contract
        .outputs
        .iter()
        .map(|spec| {
            allocator
                .allocate(spec, Some(&mut live))?
                .bind(runtime, spec)
        })
        .collect::<Result<_>>()?;
    // Ordinary invocations are constrained by their governed allocator.
    let backing = ScratchBacking::Dynamic(bound::DynamicScratch::new(
        allocator,
        Vec::new(),
        usize::MAX,
    ));
    let state = State::create(shared)?;
    let mut context = state.context(device_inputs, outputs, live, backing, Some(stream.clone()));
    if let Some(acquire) = &mut producer {
        let input = match state.acquire_external_input(
            &mut reservation,
            &context,
            &contract.inputs[0],
            acquire,
        ) {
            Ok(value) => value,
            Err(failure) => return Err(failure.resolve(reservation, (state, context, producer))),
        };
        context.device_inputs_mut()[0] = Some(input);
    }
    let submitted = (|| -> std::result::Result<(), SubmissionFailure> {
        for (index, src) in &uploads {
            transfer
                .as_ref()
                .expect("upload transfer")
                .copy_with_stream(
                    shared.index,
                    upload_action,
                    src,
                    context.device_inputs_mut()[*index]
                        .as_mut()
                        .expect("required input"),
                    (!blocking).then_some(stream.as_ref()),
                )?;
        }
        let written = state.compute_fenced(&mut context, SubmissionFailure::Quarantine)?;
        plan.complete(&state, transfer.as_ref(), written, &mut readbacks)?;
        Ok(())
    })();
    if let Err(failure) = submitted {
        return Err(failure.resolve(
            reservation,
            (state, context, transfer, uploads, readbacks, producer),
        ));
    }
    drop(state);
    drop(transfer);
    // Host slots are a unique, ordered subsequence of the compiled ports.
    // A full readback is already the result in publication order.
    if readbacks.len() == contract.output_count() {
        return Ok(readbacks);
    }
    let (_, mut outputs) = context.into_device_ports();
    for (slot, host) in plan.slots(outputs.len()).zip(readbacks) {
        outputs[slot] = host;
    }
    Ok(outputs)
}

fn bind_resident_input(
    runtime: &Arc<PluginRuntime>,
    info: *const ort::OrtMemoryInfo,
    spec: &TensorSpec,
    tensor: &PluginDeviceTensor,
    live: &mut HashSet<*mut c_void>,
) -> Result<HostOrtValue> {
    let HostOrtValueStorage::Resident(buffer) = &tensor.0.storage else {
        unreachable!("resident tensor owns a Device allocation");
    };
    bind_device_input(runtime, info, spec, &tensor.0, buffer)?
        .filter(|_| live.insert(buffer.token))
        .ok_or_else(|| kernel_error(format!(
            "resident input must be a distinct completed {:?} {:?} tensor from this exact runtime",
            spec.dtype, spec.shape
        )))
}

// A forwarded output and a completed tensor must satisfy the same contract.
// Keep the checked tensor descriptor for the actual Compute binding.
fn bind_device_input(
    runtime: &Arc<PluginRuntime>,
    info: *const ort::OrtMemoryInfo,
    spec: &TensorSpec,
    value: &HostOrtValue,
    buffer: &Rc<DeviceBuffer>,
) -> Result<Option<HostOrtValue>> {
    if !Arc::ptr_eq(&buffer.allocator.runtime, runtime) || buffer.info != info {
        return Ok(None);
    }
    Ok(
        matching_port(spec, value, buffer)?.map(|tensor| HostOrtValue {
            tensor,
            storage: HostOrtValueStorage::Resident(buffer.clone()),
        }),
    )
}

fn matching_port(
    spec: &TensorSpec,
    value: &HostOrtValue,
    buffer: &DeviceBuffer,
) -> Result<Option<HostTensorTypeAndShapeInfo>> {
    let expected =
        HostTensorTypeAndShapeInfo::concrete(spec.dtype, &spec.shape).map_err(kernel_error)?;
    Ok((buffer.len == spec.len
        && value.tensor.dtype == expected.dtype
        && value.tensor.dims == expected.dims)
        .then_some(expected))
}

fn resident_output(value: HostOrtValue) -> PluginDeviceTensor {
    let buffer = match value.storage {
        HostOrtValueStorage::Device(buffer) => Rc::new(buffer),
        HostOrtValueStorage::BoundDeviceOutput(buffer) => buffer,
        _ => unreachable!("completed resident output owns a Device allocation"),
    };
    PluginDeviceTensor(HostOrtValue {
        tensor: value.tensor,
        storage: HostOrtValueStorage::Resident(buffer),
    })
}

// A stream and its fixed sequences share synchronous transfers. Check
// each direction lazily, since a provider may support just one. Remove
// owners before a copy and only return them after proven completion.
struct SyncTransfers {
    host: HostProvider,
    upload: std::cell::Cell<Option<Transfer>>,
    readback: std::cell::Cell<Option<Transfer>>,
    local: std::cell::Cell<Option<Transfer>>,
    staging: std::cell::Cell<Option<HostStaging>>,
}

impl SyncTransfers {
    fn new(host: &HostProvider) -> Self {
        Self {
            host: host.clone(),
            upload: Default::default(),
            readback: Default::default(),
            local: Default::default(),
            staging: Default::default(),
        }
    }

    fn take_local(&self, runtime: &Arc<PluginRuntime>, action: &str) -> Result<Option<Transfer>> {
        if let Some(transfer) = self.local.take() {
            return Ok(Some(transfer));
        }
        let device = runtime.device.as_ref().expect("Device stream").info.cast();
        let transfer = Transfer::create(runtime)?;
        Ok(transfer
            .supports_pair(action, device, device)?
            .then_some(transfer))
    }

    fn take_upload(&self, runtime: &Arc<PluginRuntime>, action: &str) -> Result<Transfer> {
        match self.upload.take() {
            Some(transfer) => Ok(transfer),
            None => Transfer::for_upload(runtime, action),
        }
    }

    fn take_readback(&self, runtime: &Arc<PluginRuntime>, action: &str) -> Result<Transfer> {
        if let Some(transfer) = self.readback.take() {
            return Ok(transfer);
        }
        let boundary = runtime.device.as_ref().expect("Device stream");
        let transfer = Transfer::create(runtime)?;
        transfer.check_pair(
            action,
            boundary.info.cast(),
            memory_info::host_cpu_memory_info().cast(),
        )?;
        Ok(transfer)
    }

    fn recycle_upload(&self, source: HostOrtValue, transfer: Transfer) {
        self.staging.set(Some(HostStaging::reclaim(source)));
        self.upload.set(Some(transfer));
    }
}

pub(super) enum ResidentUploadStorage<'a> {
    Allocate,
    Caller(&'a mut Option<PluginDeviceAllocation>),
}

impl<'a> ResidentUploadStorage<'a> {
    pub(super) fn reuse(loan: &'a mut Option<PluginDeviceAllocation>) -> Self {
        if loan.is_some() {
            Self::Caller(loan)
        } else {
            Self::Allocate
        }
    }
}

// Borrow the owners together only after checking the stream's exact
// runtime. A standalone upload creates its allocator on demand.
struct UploadResources<'a> {
    transfers: &'a SyncTransfers,
    allocator: Option<&'a Rc<DeviceAllocator>>,
}

fn upload_spec(contract: &Partition, slot: usize) -> Result<&TensorSpec> {
    let spec = contract.inputs.get(slot).ok_or_else(|| {
        kernel_error(format!(
            "cannot upload input {slot}: this invocation has {} input ports; select a compiled input slot",
            contract.inputs.len()
        ))
    })?;
    Ok(spec)
}

// Only a borrowed input should populate the stream's reusable workspace.
// Caller-owned staging and pinned uploads are retired on synchronous success.
enum UploadSource<'a> {
    Borrowed(&'a [u8]),
    Retained(crate::HostOutputBytes),
    Staged(HostStaging, &'a mut Option<HostStaging>),
}

/// Initial contents of a staged input, before an optional in-place fill.
pub enum DeviceInputSeed<'a> {
    Zeroed,
    /// Exactly the input's native-endian bytes.
    Host(&'a [u8]),
    /// Issuing stream, completed tensor and live prefix bytes. Zero the suffix.
    Readback(&'a PluginDeviceStream, &'a PluginDeviceTensor, usize),
    /// Read a same-type prefix and repack it after completion, outside the
    /// Device transaction. The callback sees max(prefix, input) bytes and
    /// must place the input at the front. Only the input reaches upload.
    Repack {
        stream: &'a PluginDeviceStream,
        tensor: &'a PluginDeviceTensor,
        bytes: usize,
        repack: &'a mut dyn FnMut(&mut [u8]) -> Result<()>,
    },
}

/// One initialized Host payload for a specific compiled input. No Device
/// transaction or allocation is held while the caller prepares the bytes.
#[must_use = "upload the input or drop its private staging"]
pub struct StagedDeviceInput<'a> {
    shared: &'a Arc<PluginKernelShared>,
    contract: std::borrow::Cow<'a, Partition>,
    slot: usize,
    staging: HostStaging,
}

impl<'a> StagedDeviceInput<'a> {
    pub(super) fn new(
        shared: &'a Arc<PluginKernelShared>,
        contract: std::borrow::Cow<'a, Partition>,
        slot: usize,
        initial: DeviceInputSeed<'_>,
        workspace: Option<DeviceInputWorkspace>,
    ) -> Result<Self> {
        let spec = match initial {
            DeviceInputSeed::Host(bytes) => checked_upload_spec(&contract, slot, bytes.len())?,
            _ => upload_spec(&contract, slot)?,
        };
        if spec.len == 0 {
            return Err(kernel_error(format!(
                "cannot fill empty input {slot}, use upload_input with an empty slice"
            )));
        }
        let host = &shared.host_provider;
        let staging = match initial {
            DeviceInputSeed::Zeroed => DeviceInputWorkspace::prepare(workspace, host, spec, 0)?,
            DeviceInputSeed::Host(bytes) => {
                let mut staging =
                    DeviceInputWorkspace::prepare(workspace, host, spec, bytes.len())?;
                staging.as_bytes_mut().copy_from_slice(bytes);
                staging
            }
            DeviceInputSeed::Repack {
                stream,
                tensor,
                bytes,
                repack,
            } => {
                let read = stream.readback_region(&tensor.0, Some(bytes), |source| {
                    if source.dtype != spec.dtype {
                        return Err(kernel_error(format!(
                            "cannot repack {:?} as {:?} for input {slot}, supply matching element types", source.dtype, spec.dtype
                        )));
                    }
                    let larger = if source.len > spec.len { source } else { spec };
                    UploadReadback(larger).prepare_readback(source, host, workspace)
                })?;
                let mut staging = HostStaging::reclaim(read);
                staging.len = spec.len.max(staging.len);
                repack(staging.as_bytes_mut())?;
                staging.len = spec.len;
                staging
            }
            DeviceInputSeed::Readback(stream, tensor, bytes) => {
                let target = UploadReadback(spec);
                target.finish(stream.readback_region(&tensor.0, Some(bytes), |source| {
                    target.prepare_readback(source, host, workspace)
                })?)
            }
        };
        Ok(Self {
            shared,
            contract,
            slot,
            staging,
        })
    }

    /// The full destination, including any zeroed suffix after the readback.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        self.staging.as_bytes_mut()
    }

    /// Finish synchronously, optionally reusing the exact runtime's allocator
    /// and transfer. Supply an exact loan or leave it empty for allocation.
    /// An ambiguous copy quarantines both endpoints.
    pub fn upload(
        self,
        stream: Option<&PluginDeviceStream>,
        loan: &mut Option<PluginDeviceAllocation>,
    ) -> Result<PluginDeviceTensor> {
        self.upload_reusing(stream, loan).map(|(value, _)| value)
    }

    /// As [Self::upload], returning the exclusive Host workspace after
    /// synchronous completion. An ambiguous copy retains it in quarantine.
    pub fn upload_reusing(
        self,
        stream: Option<&PluginDeviceStream>,
        loan: &mut Option<PluginDeviceAllocation>,
    ) -> Result<(PluginDeviceTensor, DeviceInputWorkspace)> {
        let mut returned = None;
        let value = upload_prepared(
            self.shared,
            &self.contract.inputs[self.slot],
            self.slot,
            ResidentUploadStorage::reuse(loan),
            stream,
            UploadSource::Staged(self.staging, &mut returned),
        )?;
        Ok((
            value,
            DeviceInputWorkspace(returned.expect("nonempty staged upload completed")),
        ))
    }
}

fn checked_upload_spec(contract: &Partition, slot: usize, len: usize) -> Result<&TensorSpec> {
    let spec = upload_spec(contract, slot)?;
    if len != spec.len {
        return Err(kernel_error(format!(
            "cannot upload input {slot} ({:?} {:?}): expected {} native-endian bytes, got {}; supply the complete input",
            spec.dtype, spec.shape, spec.len, len
        )));
    }
    Ok(spec)
}

pub(super) fn check_retained_input<'a>(
    contract: &'a Partition,
    slot: usize,
    bytes: &[u8],
) -> Result<&'a TensorSpec> {
    let spec = checked_upload_spec(contract, slot, bytes.len())?;
    let alignment = spec.dtype.byte_size();
    if !bytes.is_empty() && !(bytes.as_ptr() as usize).is_multiple_of(alignment) {
        return Err(kernel_error(format!(
            "retained input {slot} needs {alignment}-byte alignment for {:?}, use upload_input for unaligned Host bytes",
            spec.dtype
        )));
    }
    Ok(spec)
}

pub(super) fn upload_retained_input(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    slot: usize,
    bytes: crate::HostOutputBytes,
    storage: ResidentUploadStorage<'_>,
    stream: Option<&PluginDeviceStream>,
) -> Result<PluginDeviceTensor> {
    let spec = check_retained_input(contract, slot, &bytes)?;
    upload_prepared(
        shared,
        spec,
        slot,
        storage,
        stream,
        UploadSource::Retained(bytes),
    )
}

pub(super) fn upload_resident_input(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    slot: usize,
    bytes: &[u8],
    storage: ResidentUploadStorage<'_>,
    stream: Option<&PluginDeviceStream>,
) -> Result<PluginDeviceTensor> {
    let spec = checked_upload_spec(contract, slot, bytes.len())?;
    upload_prepared(
        shared,
        spec,
        slot,
        storage,
        stream,
        UploadSource::Borrowed(bytes),
    )
}

// Caller fill callbacks finish before reservation. No transaction mutex
// is held across allocator or transfer callbacks.
fn upload_prepared(
    shared: &Arc<PluginKernelShared>,
    spec: &TensorSpec,
    slot: usize,
    storage: ResidentUploadStorage<'_>,
    stream: Option<&PluginDeviceStream>,
    stage: UploadSource<'_>,
) -> Result<PluginDeviceTensor> {
    let transient;
    let resources = match stream {
        Some(stream) => stream.upload_resources(shared)?,
        None => {
            transient = SyncTransfers::new(&shared.host_provider);
            UploadResources {
                transfers: &transient,
                allocator: None,
            }
        }
    };
    let runtime = &shared.runtime;
    let boundary = runtime.device.as_ref().expect("prepared Device runtime");
    let mut reservation =
        bound::DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
    upload_reserved(
        &mut reservation,
        shared,
        spec,
        slot,
        storage,
        resources,
        stage,
    )
}

fn upload_reserved(
    reservation: &mut bound::DispatchReservation<'_>,
    shared: &Arc<PluginKernelShared>,
    spec: &TensorSpec,
    slot: usize,
    storage: ResidentUploadStorage<'_>,
    resources: UploadResources<'_>,
    stage: UploadSource<'_>,
) -> Result<PluginDeviceTensor> {
    let UploadResources {
        transfers,
        allocator,
    } = resources;
    let runtime = &shared.runtime;
    if let ResidentUploadStorage::Caller(loan) = &storage {
        loan.as_ref()
            .ok_or_else(|| {
                kernel_error(format!(
                    "input {slot} has no caller-owned Device allocation; reserve or reclaim its exclusive backing before uploading"
                ))
            })?
            .0
            .validate_binding(runtime, spec)?;
    }
    let take_backing = || match storage {
        ResidentUploadStorage::Allocate => {
            let local;
            let allocator = match allocator {
                Some(cached) => cached,
                None => {
                    local = DeviceAllocator::create(runtime)?;
                    &local
                }
            };
            allocator.allocate(spec, None)
        }
        ResidentUploadStorage::Caller(loan) => Ok(loan.take().expect("validated upload loan").0),
    };
    // Empty symbolic seeds require a unique registered token and no
    // transfer. A reclaimed zero-length loan has the same exact contract.
    if spec.len == 0 {
        return Ok(resident_output(take_backing()?.bind(runtime, spec)?));
    }
    let action = "resident Host upload";
    let transfer = transfers.take_upload(runtime, action)?;
    let workspace = matches!(stage, UploadSource::Borrowed(_));
    let mut returned = None;
    let source = match stage {
        UploadSource::Borrowed(bytes) => {
            staged_value(&transfers.host, spec, bytes, transfers.staging.take())?
        }
        UploadSource::Retained(bytes) => spec.value(HostOrtValueStorage::Upload(bytes))?,
        UploadSource::Staged(staging, destination) => {
            returned = Some(destination);
            spec.value(HostOrtValueStorage::Staging(staging))?
        }
    };
    let tensor =
        HostTensorTypeAndShapeInfo::concrete(spec.dtype, &spec.shape).map_err(kernel_error)?;
    let backing = take_backing()?;
    let mut device = HostOrtValue {
        tensor,
        storage: HostOrtValueStorage::Device(backing),
    };
    // The Device profile guarantees a copy without an invocation stream is
    // synchronous. On failure retain both endpoints just as submit does.
    if let Err(error) = transfer.copy(shared.index, action, &source, &mut device) {
        return Err(reservation.quarantine_active((source, device, transfer), error));
    }
    if workspace {
        transfers.recycle_upload(source, transfer);
    } else {
        if let Some(destination) = returned {
            *destination = Some(HostStaging::reclaim(source));
        }
        transfers.upload.set(Some(transfer));
    }
    Ok(resident_output(device))
}

pub(super) fn execute_prepared_device<T: ReadbackTarget>(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: Vec<PluginDeviceInput<'_>>,
    host_slots: &[usize],
    target: T,
    ports: &mut PluginDevicePorts,
) -> Result<Vec<PluginDeviceOutput<T::Output>>> {
    let values = submit_device_inputs(
        shared,
        contract,
        inputs,
        ReadbackPlan::Prepared(host_slots),
        target,
        ports,
    )?;
    Ok(values
        .into_iter()
        .map(|value| match &value.storage {
            HostOrtValueStorage::Staging(_) | HostOrtValueStorage::Output(_) => {
                PluginDeviceOutput::Host(target.finish(value))
            }
            _ => PluginDeviceOutput::Resident(resident_output(value)),
        })
        .collect())
}

fn validate_device_inputs(
    contract: &Partition,
    inputs: &[PluginDeviceInput<'_>],
    inline: bool,
) -> Result<usize> {
    if inputs.len() != contract.inputs.len() {
        return Err(kernel_error(format!(
            "expected {} resident invocation inputs, got {}",
            contract.inputs.len(),
            inputs.len()
        )));
    }
    let mut uploads = 0;
    for (index, (spec, input)) in contract.inputs.iter().zip(inputs).enumerate() {
        match input {
            PluginDeviceInput::Host(bytes) if bytes.len() != spec.len => {
                return Err(kernel_error(format!(
                    "Host input {index} needs {} bytes for {:?} {:?}, got {}",
                    spec.len,
                    spec.dtype,
                    spec.shape,
                    bytes.len()
                )));
            }
            PluginDeviceInput::Host(bytes) => uploads += usize::from(!bytes.is_empty()),
            PluginDeviceInput::Resident(_) if inline => return Err(requires_stream()),
            PluginDeviceInput::Resident(_) => {}
        }
    }
    Ok(uploads)
}

fn submit_device_inputs<T: ReadbackTarget>(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: Vec<PluginDeviceInput<'_>>,
    plan: ReadbackPlan<'_>,
    target: T,
    ports: &mut PluginDevicePorts,
) -> Result<Vec<HostOrtValue>> {
    let host = &shared.host_provider;
    if !shared.runtime.supports_device_stream() {
        return bound::run_inline(
            shared,
            contract,
            inputs,
            |_| {
                debug_assert!(
                    plan.slots(contract.output_count())
                        .eq(0..contract.output_count())
                );
                plan.prepare(contract, host, target)
            },
            ports,
        );
    }
    submit_streamed(shared, contract, StreamInputs::Ports(inputs), plan, target)
}

pub(super) fn requires_stream() -> EpError {
    kernel_error(
        "resident or external Device bindings require a stream-aware plugin with Flush; supply Host inputs and request every output on Host",
    )
}

/// A prepared, stateless, single-port Device call accepting an external producer.
/// Owns the compiled runtime independently of the session lock.
pub struct ExternalDeviceInvocation(super::PreparedDeviceInvocation);

impl super::PluginCompiledKernel {
    /// Require a static, stream-aware invocation with a checked external input.
    /// Use the session's resident program to validate a named input.
    pub fn prepare_external_device_invocation(&self) -> Result<ExternalDeviceInvocation> {
        let invocation = self.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
        let contract = invocation.geometry().static_partition()?;
        if contract.input_count() != 1 {
            return Err(kernel_error(format!(
                "external producer requires one compiled input, got {}; use explicit Device bindings for multiple ports",
                contract.input_count()
            )));
        }
        if self
            .shared
            .runtime
            .lib
            .extensions()
            .validate_external_device_range
            .is_none()
        {
            return Err(kernel_error(
                "plugin lacks external device range validation v1; use plugin-owned storage",
            ));
        }
        Ok(ExternalDeviceInvocation(invocation))
    }
}

impl ExternalDeviceInvocation {
    /// Acquire the input on this invocation's stream and return a fenced Device output.
    /// Release any session or producer locks before entering the callback.
    ///
    /// # Safety
    /// The producer must order its writes on the supplied stream, return immutable
    /// nonaliasing storage of the compiled input's shape, alignment and dtype, and
    /// retain its backing and deleter image through retirement even on failure.
    pub unsafe fn run(
        &self,
        producer: impl FnMut(usize) -> Result<usize> + 'static,
    ) -> Result<PluginDeviceTensor> {
        self.submit(Box::new(producer), &[]).map(resident_output)
    }

    /// Acquire the input and synchronously read the completed output to Host.
    ///
    /// # Safety
    /// The producer and caller must uphold the contract of [`Self::run`].
    pub unsafe fn run_to_host(
        &self,
        producer: impl FnMut(usize) -> Result<usize> + 'static,
    ) -> Result<Vec<u8>> {
        self.submit(Box::new(producer), &[0])
            .map(|value| StagedReadback.finish(value))
    }

    fn submit(
        &self,
        producer: Box<dyn FnMut(usize) -> Result<usize>>,
        host_slots: &[usize],
    ) -> Result<HostOrtValue> {
        let contract = self.0.geometry().static_partition()?;
        let shared = &self.0.kernel().shared;
        let mut outputs = submit_streamed(
            shared,
            contract,
            StreamInputs::External(producer),
            ReadbackPlan::Prepared(host_slots),
            StagedReadback,
        )?;
        Ok(outputs.pop().expect("one prepared external output"))
    }
}

pub(super) fn execute(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: &[TensorView<'_>],
    outputs: &mut [TensorMut<'_>],
) -> Result<()> {
    if outputs.len() != contract.output_count() {
        return Err(kernel_error(format!(
            "expected {} outputs, got {}; bind the complete graph boundary",
            contract.output_count(),
            outputs.len()
        )));
    }
    if inputs.len() != contract.inputs.len() {
        return Err(kernel_error(format!(
            "expected {} inputs, got {}; bind the complete graph boundary",
            contract.inputs.len(),
            inputs.len()
        )));
    }
    let mut output_ranges = Vec::with_capacity(outputs.len());
    for (index, (spec, output)) in contract.outputs.iter().zip(outputs.iter_mut()).enumerate() {
        output.validate()?;
        spec.validate(
            &format!("output {index}"),
            output.dtype,
            output.shape,
            output.device == DeviceId::cpu()
                && output.byte_offset == 0
                && !output.is_absent()
                && output.is_contiguous(),
        )?;
        let start = output.data_ptr_mut::<u8>() as usize;
        let end = start.checked_add(spec.len).ok_or_else(|| {
            kernel_error("output address range overflows; supply a valid Host allocation")
        })?;
        if output_ranges
            .iter()
            .any(|&(other_start, other_end)| start < other_end && other_start < end)
        {
            return Err(kernel_error(format!(
                "output {index} overlaps another output; bind separate Host allocations"
            )));
        }
        output_ranges.push((start, end));
    }
    let mut host_inputs = Vec::with_capacity(inputs.len());
    for (index, (spec, input)) in contract.inputs.iter().zip(inputs).enumerate() {
        input.validate()?;
        spec.validate(
            &format!("input {index}"),
            input.dtype,
            input.shape,
            input.device == DeviceId::cpu()
                && input.byte_offset == 0
                && !input.is_absent()
                && input.is_contiguous(),
        )?;
        let start = input.data_ptr::<u8>() as usize;
        let end = start.checked_add(spec.len).ok_or_else(|| {
            kernel_error("input address range overflows; supply a valid Host allocation")
        })?;
        if output_ranges
            .iter()
            .any(|&(output_start, output_end)| start < output_end && output_start < end)
        {
            return Err(kernel_error(format!(
                "input {index} overlaps the output; bind separate Host allocations"
            )));
        }
        // TensorView promises a live payload, and the exact CPU device and dense
        // geometry were checked above. No plugin address is ever read here.
        let bytes = unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), spec.len) };
        host_inputs.push(PluginDeviceInput::Host(bytes));
    }
    let staging = submit_device_inputs(
        shared,
        contract,
        host_inputs,
        ReadbackPlan::Blocking,
        StagedReadback,
        &mut PluginDevicePorts::default(),
    )?;
    // Publish only after all readbacks have succeeded.
    for (staging, output) in staging.iter().zip(outputs) {
        let HostOrtValueStorage::Staging(bytes) = &staging.storage else {
            unreachable!("the readback staging value owns private Host bytes");
        };
        unsafe { ptr::copy_nonoverlapping(bytes.ptr(), output.data_ptr_mut::<u8>(), bytes.len()) };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::host;
    use super::*;

    #[cfg(any(unix, windows))]
    fn check_shared_append_positions(
        writer: &mut PreparedDeviceReplay,
        reader: &mut PreparedDeviceReplay,
        query: SymbolId,
        provisional: impl Fn(&mut PreparedDeviceReplayTurn<'_>, i64) -> Result<Vec<Option<Vec<u8>>>>,
    ) {
        // Two single-row uploads end at row 2, but the latest seal
        // authorizes only [1, 2). Reject a reader expecting [0, 2)
        // before any transfer, then retry both writers from zero.
        for rows in [2, 1] {
            let mut source = writer.begin_turn().unwrap();
            for pos in 0..rows {
                provisional(&mut source, pos as i64).unwrap();
            }
            let mut sink = reader.begin_turn().unwrap();
            let keys = [7u16.to_ne_bytes(); 2].concat();
            let values = [70u16.to_ne_bytes(); 2].concat();
            let feeds = [
                None,
                None,
                Some(&keys[..2 * rows]),
                Some(&values[..2 * rows]),
                Some(&[0; 8][..4 * rows]),
                None,
            ];
            let extents = HashMap::from([(query, rows)]);
            let host = staging_provider();
            let (result, io) = PluginDeviceIo::measure(|| {
                sink.run_single_in(&feeds, &extents, &host, Some(&source))
            });
            if rows == 2 {
                let error = result.err().unwrap().to_string();
                assert!(error.contains("rows 0..2"), "{error}");
                assert_eq!(io, PluginDeviceIo::default());
                assert!(sink.commit().is_err());
                source.rollback().unwrap();
            } else {
                let (slot, bytes) = result.unwrap();
                assert_eq!(slot, 2);
                assert_eq!(&*bytes, &78u32.to_ne_bytes());
                // Retry the same prefix using the full output list.
                sink.rollback().unwrap();
                let mut sink = reader.begin_turn().unwrap();
                let (full, repeated) =
                    PluginDeviceIo::measure(|| sink.run_in(&feeds, &extents, &host, Some(&source)));
                for observed in [io, repeated] {
                    let traffic = |calls: PluginCalls| (calls.calls, calls.bytes, calls.failures);
                    assert_eq!(traffic(observed.upload), (3, 8, 0));
                    assert_eq!(traffic(observed.readback), (1, 4, 0));
                    assert_eq!(traffic(observed.local), (0, 0, 0));
                    assert_eq!(traffic(observed.flush), (1, 0, 0));
                }
                let full = full.unwrap();
                assert!(full[..slot].iter().all(Option::is_none));
                assert_eq!(full[slot].as_deref(), Some(&*bytes));
                PreparedDeviceReplayTurn::commit_fixed_appends(vec![source, sink]).unwrap();
            }
        }
    }

    #[cfg(any(unix, windows))]
    fn check_dense_readback(kernel: super::super::PluginCompiledKernel) {
        use std::sync::atomic::Ordering::Relaxed;

        let invocation = kernel
            .prepare_device_invocation(&[PluginOutputDisposition::Host; 2])
            .unwrap();
        let run = || invocation.run(vec![PluginDeviceInput::Host(&7_u32.to_ne_bytes())], None);
        let results = run().unwrap();
        let [
            PluginDeviceOutput::Host(first),
            PluginDeviceOutput::Host(second),
        ] = results.as_slice()
        else {
            panic!("both output ports must publish in compiled order");
        };
        assert_eq!(first, &8_u32.to_ne_bytes());
        assert_eq!(second, &18_u32.to_ne_bytes());
        assert_eq!(kernel.shared.calls.load(Relaxed), 1);

        // Reject the second destination after the first has received data.
        thread_local! {
            static COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        let boundary = kernel.shared.runtime.device.as_ref().unwrap();
        boundary
            .readback_probe
            .set(|_| {
                if COPIES.replace(COPIES.get() + 1) == 0 {
                    Ok(())
                } else {
                    Err(kernel_error("injected second readback failure"))
                }
            })
            .unwrap();
        let error = run().err().unwrap().to_string();
        assert!(error.contains("second readback failure"), "{error}");
        assert_eq!(COPIES.get(), 2);
        assert_eq!(kernel.shared.calls.load(Relaxed), 1);
        assert_eq!(
            *boundary.transaction.lock().unwrap(),
            DeviceTransaction::Quarantined
        );
    }

    #[cfg(any(unix, windows))]
    fn check_readback_admission(shared: &Arc<PluginKernelShared>) {
        // Stop before any actual upload. Preparation must only run inside
        // the reservation and a declined allocation must leave it reusable.
        #[derive(Clone, Copy)]
        struct Reject<'a>(&'a DeviceBoundary);

        impl ReadbackTarget for Reject<'_> {
            type Output = ();

            fn prepare_readback(self, _: &TensorSpec, _: &HostProvider) -> Result<HostOrtValue> {
                let phase = *self
                    .0
                    .transaction
                    .try_lock()
                    .expect("no lock during allocation");
                assert!(matches!(
                    phase,
                    DeviceTransaction::PreparingDispatch | DeviceTransaction::PendingDispatch
                ));
                Err(kernel_error("readback allocation refused by fixture"))
            }

            fn finish(self, _: HostOrtValue) {
                unreachable!("failed readback was published")
            }
        }

        let boundary = shared.runtime.device.as_ref().unwrap();
        let contract = shared.ports.device().unwrap().static_partition().unwrap();
        for state in [
            DeviceTransaction::PendingDispatch,
            DeviceTransaction::Quarantined,
            DeviceTransaction::Idle,
        ] {
            *boundary.transaction.lock().unwrap() = state;
            let error = execute_prepared_device(
                shared,
                contract,
                vec![PluginDeviceInput::Host(&[0; 4])],
                &[0],
                Reject(boundary),
                &mut PluginDevicePorts::default(),
            )
            .err()
            .expect("readback must decline")
            .to_string();
            let reason = if state == DeviceTransaction::Idle {
                "readback allocation refused by fixture".to_owned()
            } else {
                format!("{state:?}")
            };
            assert!(error.contains(&reason), "{error}");
            assert_eq!(*boundary.transaction.lock().unwrap(), state);
        }
    }

    mod discovery;
    #[cfg(any(unix, windows))]
    mod resident_handoff;
    mod staging;
}
