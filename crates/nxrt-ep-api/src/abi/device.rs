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

#[derive(Clone)]
pub(super) struct TensorSpec {
    dtype: DataType,
    shape: Vec<usize>,
    len: usize,
}

impl TensorSpec {
    pub(super) fn check_geometry(
        &self,
        slot: usize,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<()> {
        if self.dtype != dtype || self.shape != shape {
            return Err(kernel_error(format!(
                "Device input {slot} requires {:?} {:?}, got {dtype:?} {shape:?}. Supply a matching tensor or convert explicitly",
                self.dtype, self.shape
            )));
        }
        Ok(())
    }

    pub(super) fn new(graph: &Graph, id: ValueId) -> Result<Self> {
        TensorShape::new(graph, id)?.resolve(&HashMap::new(), false)
    }
}

#[derive(Clone)]
struct TensorShape {
    name: Option<String>,
    dtype: DataType,
    dims: Vec<Dim>,
}

impl TensorShape {
    fn new(graph: &Graph, id: ValueId) -> Result<Self> {
        let value = graph.value(id);
        let dtype = value.tensor_dtype().filter(|dtype| {
            (dtype.is_float() || dtype.is_int() || dtype.is_complex())
                && dtype.byte_size() > 0 && !dtype.is_sub_byte()
        }).ok_or_else(|| kernel_error(format!(
            "value {:?} needs a byte-aligned numeric dtype; use the Host profile for this boundary", value.name,
        )))?;
        let dims = value.tensor_shape().ok_or_else(|| {
            kernel_error(format!(
                "value {:?} needs a ranked tensor shape; supply a ranked Device boundary",
                value.name
            ))
        })?;
        Ok(Self {
            name: value.name.clone(),
            dtype,
            dims: dims.clone(),
        })
    }

    fn resolve(&self, extents: &HashMap<SymbolId, usize>, allow_empty: bool) -> Result<TensorSpec> {
        let dtype = self.dtype;
        let shape = self.dims
            .iter()
            .enumerate()
            .map(|(axis, dim)| match *dim {
                Dim::Static(extent) => Ok(extent),
                Dim::Symbolic(symbol) => extents.get(&symbol).copied().ok_or_else(|| {
                    kernel_error(format!(
                        "value {:?} needs a concrete shape: axis {axis} has unresolved symbol {symbol:?}; use a static model or the Host profile",
                        self.name
                    ))
                }),
            })
            .collect::<Result<Vec<_>>>()?;
        let len = checked_expected_bytes(dtype, &shape).filter(|&len| (allow_empty || len > 0) && len <= isize::MAX as usize)
            .ok_or_else(|| kernel_error(format!("value {:?} has an empty or oversized {dtype:?} shape {shape:?}; bind a nonempty addressable tensor", self.name)))?;
        Ok(TensorSpec { dtype, shape, len })
    }
}

impl TensorSpec {
    fn validate(
        &self,
        label: &str,
        dtype: DataType,
        shape: &[usize],
        cpu_contiguous: bool,
    ) -> Result<()> {
        if !cpu_contiguous || self.dtype != dtype || self.shape != shape {
            return Err(kernel_error(format!(
                "{label} expects contiguous, zero-offset CPU {:?} {:?}, got {dtype:?} {shape:?}; materialize the expected Host tensor",
                self.dtype, self.shape,
            )));
        }
        Ok(())
    }

    fn value(&self, storage: HostOrtValueStorage) -> Result<HostOrtValue> {
        Ok(HostOrtValue {
            tensor: HostTensorTypeAndShapeInfo::concrete(self.dtype, &self.shape)
                .map_err(kernel_error)?,
            storage,
        })
    }
}

#[derive(Clone)]
pub(super) struct Partition {
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
}

impl Partition {
    pub(super) fn output_bytes(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.outputs.iter().map(|spec| spec.len)
    }
}

#[derive(Clone)]
pub(super) enum DeviceGeometry {
    Static(Partition),
    Explicit(PartitionTemplate),
}

impl DeviceGeometry {
    pub(super) fn for_geometry(
        graph: &Graph,
        geometry: super::PluginDeviceGeometry,
    ) -> Result<Self> {
        match geometry {
            super::PluginDeviceGeometry::Static => Partition::new(graph).map(Self::Static),
            super::PluginDeviceGeometry::Symbolic => {
                PartitionTemplate::new(graph).map(Self::Explicit)
            }
        }
        .map_err(|error| match error {
            // These are pre-callback checks of the requested Device boundary,
            // which can be narrower than the source graph's legal boundary.
            EpError::KernelFailed(reason) => EpError::DeviceClaimDeclined(reason),
            error => error,
        })
    }

    pub(super) fn static_partition(&self) -> Result<&Partition> {
        match self {
            Self::Static(partition) => Ok(partition),
            Self::Explicit(_) => Err(kernel_error(
                "this Device plan requires explicit invocation extents; prepare a Device invocation and supply the symbol bindings",
            )),
        }
    }

    pub(super) fn output_count(&self) -> usize {
        match self {
            Self::Static(partition) => partition.output_count(),
            Self::Explicit(template) => template.outputs.len(),
        }
    }

    pub(super) fn invocation_partition(
        &self,
        extents: Option<&HashMap<SymbolId, usize>>,
    ) -> Result<std::borrow::Cow<'_, Partition>> {
        use std::borrow::Cow;
        match (self, extents) {
            (Self::Static(partition), None) => Ok(Cow::Borrowed(partition)),
            (Self::Explicit(template), Some(extents)) => {
                template.resolve(extents, true).map(Cow::Owned)
            }
            (Self::Static(_), Some(_)) => Err(kernel_error(
                "static Device invocation does not accept extents; omit the symbol bindings",
            )),
            (Self::Explicit(_), None) => Err(kernel_error(
                "this Device plan requires explicit invocation extents; supply the symbol bindings",
            )),
        }
    }
}

#[derive(Clone)]
pub(super) struct PartitionTemplate {
    inputs: Vec<TensorShape>,
    outputs: Vec<TensorShape>,
}

impl Partition {
    pub(super) fn input_count(&self) -> usize {
        self.inputs.len()
    }

    pub(super) fn output_count(&self) -> usize {
        self.outputs.len()
    }

    pub(super) fn new(graph: &Graph) -> Result<Self> {
        PartitionTemplate::new(graph)?.resolve(&HashMap::new(), false)
    }
}

pub(super) fn validate_retained_functions(
    graph: &Graph,
    members: impl IntoIterator<Item = nxrt_ir::NodeId>,
) -> Result<()> {
    let catalog = &graph.model_functions;
    for id in members {
        let node = graph.try_node(id).ok_or_else(|| kernel_error(format!(
            "Device region member #{} is absent from the source graph; validate the source claim first", id.0
        )))?;
        if catalog.is_empty() {
            continue;
        }
        let key = nxrt_ir::ModelFunctionKey::from_node(node);
        if catalog.contains_key(&key)
            && !nxrt_ir::gguf_functions::verify_model_function_in_catalog(catalog, &key)
                .is_some_and(|(_, tag)| {
                    node.verified_function_specialization() == Some(tag)
                        && nxrt_ir::gguf_functions::parse_verified(node).is_some()
                })
        {
            return Err(kernel_error(format!(
                "Device local function {}::{} is not a verified canonical packed operation; inline the function or use a plugin that verifies the canonical declaration and executable body",
                node.domain(),
                node.op_type,
            )));
        }
    }
    Ok(())
}

impl PartitionTemplate {
    pub(super) fn new(graph: &Graph) -> Result<Self> {
        let inputs: HashSet<_> = graph.inputs().iter().copied().collect();
        let outputs: HashSet<_> = graph.outputs().iter().copied().collect();
        if graph.nodes().is_empty()
            || inputs.is_empty()
            || inputs.len() != graph.inputs().len()
            || outputs.is_empty()
            || outputs.len() != graph.outputs().len()
            || !inputs.is_disjoint(&outputs)
            || !graph.sparse_initializers().is_empty()
            || !graph.subgraphs().is_empty()
        {
            return Err(kernel_error(
                "a nonempty graph with distinct explicit inputs and separate outputs is required; use the Host profile for sparse initializers, control flow, or aliases",
            ));
        }
        if !graph.model_functions.is_empty() {
            validate_retained_functions(graph, graph.nodes().keys())?;
        }
        let constants: HashSet<_> = graph.initializers().keys().copied().collect();
        for (&id, weight) in graph.initializers() {
            if !graph.values().contains(id)
                || inputs.contains(&id)
                || outputs.contains(&id)
                || matches!(weight, nxrt_ir::WeightRef::Unresolved { .. })
            {
                return Err(kernel_error(format!(
                    "initializer {id:?} must have immutable dense backing and cannot alias external I/O; use the Host profile"
                )));
            }
            let spec = TensorSpec::new(graph, id)?;
            if spec.dtype != weight.dtype() || spec.shape != weight.dims() {
                return Err(kernel_error(format!(
                    "initializer {id:?} dtype or dimensions disagree with its static graph type; repair the initializer"
                )));
            }
        }
        let order = graph.topological_order().map_err(|error| {
            kernel_error(format!(
                "invalid Device partition topology: {error}; supply an acyclic graph"
            ))
        })?;
        let mut producers = HashMap::new();
        for id in order {
            let node = graph.node(id);
            // Omitted optional slots have no storage or dependency. Keep the
            // positions in the plugin graph, but only validate actual edges.
            if node.has_runtime_artifact()
                || node.input_values().any(|value| {
                    !inputs.contains(&value)
                        && !constants.contains(&value)
                        && !producers.contains_key(&value)
                })
            {
                return Err(kernel_error(format!(
                    "node {:?} has an opaque artifact or input outside the explicit Device partition; use the Host profile",
                    node.name
                )));
            }
            for value in node.outputs() {
                let Some(value) = value.filter(|value| {
                    graph.values().contains(*value)
                        && !inputs.contains(value)
                        && !constants.contains(value)
                }) else {
                    return Err(kernel_error(format!(
                        "node {:?} has an absent, unknown, or aliased output; use distinct explicit Device bindings",
                        node.name
                    )));
                };
                if producers.insert(value, id).is_some() {
                    return Err(kernel_error(
                        "Device partition has multiple producers for one value; supply an SSA graph",
                    ));
                }
            }
        }
        // No work may lie outside the dependency closure of the output boundary.
        let mut pending = graph.outputs().to_vec();
        let mut reached = HashSet::new();
        let mut used_inputs = HashSet::new();
        while let Some(value) = pending.pop() {
            if let Some(&id) = producers.get(&value) {
                if reached.insert(id) {
                    pending.extend(graph.node(id).inputs().iter().flatten().copied());
                }
            } else if !constants.contains(&value) {
                used_inputs.insert(value);
            }
        }
        if reached.len() != graph.nodes().len()
            || used_inputs != inputs
            || inputs.iter().any(|&id| !graph.values().contains(id))
        {
            return Err(kernel_error(
                "the Device outputs must depend on every node and explicit input and have no undeclared dependencies; use one closed region or the Host profile",
            ));
        }
        Ok(Self {
            inputs: graph
                .inputs()
                .iter()
                .map(|&id| TensorShape::new(graph, id))
                .collect::<Result<_>>()?,
            outputs: graph
                .outputs()
                .iter()
                .map(|&id| TensorShape::new(graph, id))
                .collect::<Result<_>>()?,
        })
    }

    pub(super) fn resolve(
        &self,
        extents: &HashMap<SymbolId, usize>,
        allow_empty_inputs: bool,
    ) -> Result<Partition> {
        self.resolve_boundary(extents, allow_empty_inputs, None)
    }

    fn resolve_boundary(
        &self,
        extents: &HashMap<SymbolId, usize>,
        allow_empty_inputs: bool,
        certified_empty_output: Option<usize>,
    ) -> Result<Partition> {
        Ok(Partition {
            inputs: self
                .inputs
                .iter()
                .map(|shape| shape.resolve(extents, allow_empty_inputs))
                .collect::<Result<_>>()?,
            outputs: self
                .outputs
                .iter()
                .enumerate()
                .map(|(slot, shape)| shape.resolve(extents, certified_empty_output == Some(slot)))
                .collect::<Result<_>>()?,
        })
    }
}

struct Transfer {
    raw: *mut ort::OrtDataTransferImpl,
    release: unsafe extern "C" fn(*mut ort::OrtDataTransferImpl),
    runtime: Arc<PluginRuntime>,
}

impl Transfer {
    fn for_upload(runtime: &Arc<PluginRuntime>, action: &str) -> Result<Self> {
        let boundary = runtime.device.as_ref().expect("prepared Device runtime");
        let transfer = Self::create(runtime)?;
        transfer.check_pair(
            action,
            memory_info::host_cpu_memory_info().cast(),
            boundary.info.cast(),
        )?;
        Ok(transfer)
    }

    fn create(runtime: &Arc<PluginRuntime>) -> Result<Self> {
        let create = unsafe { (*runtime.factory).CreateDataTransfer }.ok_or_else(|| {
            kernel_error("factory has no CreateDataTransfer; use a plugin supporting synchronous device transfers")
        })?;
        let mut raw = ptr::null_mut();
        let status = unsafe { create(runtime.factory, &mut raw) };
        let owner = if let Some(raw) = std::ptr::NonNull::new(raw) {
            unsafe { raw.as_ref().Release }.map(|release| Self {
                raw: raw.as_ptr(),
                release,
                runtime: Arc::clone(runtime),
            })
        } else {
            None
        };
        super::host::check_status(&runtime.path, "OrtEpFactory.CreateDataTransfer", status)?;
        owner.ok_or_else(|| kernel_error("CreateDataTransfer did not return a releasable transfer; use a complete device plugin"))
    }

    fn check_pair(
        &self,
        action: &str,
        src: *const ort::OrtMemoryDevice,
        dst: *const ort::OrtMemoryDevice,
    ) -> Result<()> {
        if !self.supports_pair(action, src, dst)? {
            return Err(kernel_error(format!(
                "{action} was rejected by CanCopy for {:?} -> {:?}; use a plugin supporting this device/Host pair",
                memory_info::memory_device(src),
                memory_info::memory_device(dst)
            )));
        }
        Ok(())
    }

    fn supports_pair(
        &self,
        action: &str,
        src: *const ort::OrtMemoryDevice,
        dst: *const ort::OrtMemoryDevice,
    ) -> Result<bool> {
        let table = unsafe { &*self.raw };
        if !(23..=ort::ORT_API_VERSION).contains(&table.ort_version_supported) {
            return Err(kernel_error(format!(
                "{action} transfer ABI {} is not supported; rebuild the plugin with a compatible ORT ABI",
                table.ort_version_supported
            )));
        }
        let can_copy = table
            .CanCopy
            .ok_or_else(|| kernel_error("transfer has no CanCopy; use a complete device plugin"))?;
        if table.CopyTensors.is_none() {
            return Err(kernel_error(
                "transfer has no CopyTensors; use a complete device plugin",
            ));
        }
        Ok(unsafe { can_copy(self.raw, src, dst) })
    }

    fn copy(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
    ) -> Result<()> {
        self.copy_with_stream(index, action, src, dst, None)
    }

    fn copy_with_stream(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
        stream: Option<&InvocationStream>,
    ) -> Result<()> {
        let src_mem = src.memory_info().cast();
        let dst_mem = dst.memory_info().cast();
        let device = self
            .runtime
            .device
            .as_ref()
            .expect("device runtime")
            .info
            .cast();
        let host = memory_info::host_cpu_memory_device();
        let desc = memory_info::memory_device(device);
        let matched = match (
            memory_info::memory_device(src_mem),
            memory_info::memory_device(dst_mem),
        ) {
            (Some(a), Some(b)) => (a == host && Some(b) == desc) || (Some(a) == desc && b == host),
            _ => false,
        };
        if !matched {
            return Err(kernel_error(format!(
                "{action} descriptor mismatch; use one Host tensor and one tensor from the registered allocator"
            )));
        }
        self.submit(index, action, src, dst, stream)
    }

    fn copy_local(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
    ) -> Result<()> {
        let info = self.runtime.device.as_ref().expect("Device runtime").info;
        let owned = |buffer: &DeviceBuffer| {
            buffer.info == info && Arc::ptr_eq(&buffer.allocator.runtime, &self.runtime)
        };
        if !matches!((&src.storage, &dst.storage),
            (HostOrtValueStorage::Resident(a), HostOrtValueStorage::BoundDeviceOutput(b))
                if owned(a) && owned(b) && a.token != b.token)
        {
            return Err(kernel_error(format!(
                "{action} requires distinct allocations on this exact runtime. Check the source stream and fixed input binding"
            )));
        }
        self.submit(index, action, src, dst, None)
    }

    fn submit(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
        stream: Option<&InvocationStream>,
    ) -> Result<()> {
        if src.tensor.dtype != dst.tensor.dtype
            || src.tensor.dims != dst.tensor.dims
            || src.byte_len() != dst.byte_len()
        {
            return Err(kernel_error(format!(
                "{action} descriptor, shape, dtype or byte extent mismatch; use matching tensors from the registered allocator"
            )));
        }
        let copy = unsafe { (*self.raw).CopyTensors }.expect("copy direction was preflighted");
        let mut source = ptr::from_ref(src).cast();
        let mut destination = ptr::from_mut(dst).cast();
        let mut stream_handle = stream.map(|stream| stream.raw.cast());
        let streams = stream_handle
            .as_mut()
            .map_or(ptr::null_mut(), ptr::from_mut);
        let started = io::start();
        let status = unsafe { copy(self.raw, &mut source, &mut destination, streams, 1) };
        if let Some(started) = started {
            io::record(started, src.byte_len(), !status.is_null(), |io| {
                let host = memory_info::host_cpu_memory_info();
                if src.memory_info() == host {
                    &mut io.upload
                } else if dst.memory_info() == host {
                    &mut io.readback
                } else {
                    &mut io.local
                }
            });
        }
        check_compute_status(&self.runtime.path, index, status)
            .map_err(|e| kernel_error(format!("{action}: {e}")))
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        unsafe { (self.release)(self.raw) };
    }
}

impl DeviceAllocator {
    fn create(runtime: &Arc<PluginRuntime>) -> Result<Rc<Self>> {
        let info = runtime
            .device
            .as_ref()
            .expect("registered Device allocator")
            .info;
        let factory = unsafe { &*runtime.factory };
        let create = factory.CreateAllocator.ok_or_else(|| kernel_error("factory has no CreateAllocator; use a plugin that provides its registered allocator"))?;
        let release = factory.ReleaseAllocator.ok_or_else(|| {
            kernel_error(
                "factory has no ReleaseAllocator; use a plugin that owns its allocator lifecycle",
            )
        })?;
        let mut raw = ptr::null_mut();
        let status = unsafe { create(runtime.factory, info, ptr::null(), &mut raw) };
        let owner = if raw.is_null() {
            None
        } else if let Some(free) = unsafe { (*raw).Free } {
            Some(Rc::new(Self {
                raw,
                release,
                free,
                runtime: Arc::clone(runtime),
            }))
        } else {
            unsafe { release(runtime.factory, raw) };
            None
        };
        super::host::check_status(&runtime.path, "OrtEpFactory.CreateAllocator", status)?;
        let owner = owner.ok_or_else(|| kernel_error("CreateAllocator did not return an allocator with Free; use a complete device plugin"))?;
        let get_info = unsafe { (*raw).Info }.ok_or_else(|| {
            kernel_error("allocator has no Info callback; return its registered descriptor")
        })?;
        let actual = memory_info::identity(unsafe { get_info(raw) });
        let expected = memory_info::identity(info);
        if actual.is_none() || actual != expected {
            return Err(kernel_error(format!(
                "allocator descriptor {actual:?} differs from registered device descriptor {expected:?}; return the same memory identity including alignment"
            )));
        }
        Ok(owner)
    }

    fn allocate(
        self: &Rc<Self>,
        spec: &TensorSpec,
        live: Option<&mut HashSet<*mut c_void>>,
    ) -> Result<DeviceBuffer> {
        self.allocate_buffer(spec.dtype, &spec.shape, spec.len, live)
    }

    fn allocate_bytes(
        self: &Rc<Self>,
        bytes: usize,
        live: Option<&mut HashSet<*mut c_void>>,
    ) -> Result<DeviceBuffer> {
        self.allocate_buffer(DataType::Uint8, &[bytes], bytes.max(1), live)
    }

    // The runtime registry protects every allocation. Only a call with
    // other bindings (including external addresses) needs a local set.
    fn allocate_buffer(
        self: &Rc<Self>,
        dtype: DataType,
        shape: &[usize],
        len: usize,
        live: Option<&mut HashSet<*mut c_void>>,
    ) -> Result<DeviceBuffer> {
        let boundary = self
            .runtime
            .device
            .as_ref()
            .expect("registered Device allocator");
        let alloc = unsafe { (*self.raw).Alloc }.ok_or_else(|| {
            kernel_error("allocator has no Alloc callback; use a complete device plugin")
        })?;
        // Empty inputs still carry a real Device pointer, but no payload.
        let allocation_len = len.max(dtype.byte_size());
        let token = unsafe { alloc(self.raw, allocation_len) };
        if token.is_null() {
            return Err(kernel_error(format!(
                "allocator rejected {allocation_len} bytes for {dtype:?} {shape:?}; reduce tensor size or check device memory"
            )));
        }
        if live.as_ref().is_some_and(|set| set.contains(&token))
            || !boundary.allocations.lock().map_err(|_| {
                    kernel_error("Device allocation registry is poisoned; recreate the runtime before acquiring another owner")
                })?.insert(token.addr())
        {
            return Err(kernel_error(
                "allocator returned the same live token twice; use an allocator that keeps input and output storage separate",
            ));
        }
        if let Some(live) = live {
            live.insert(token);
        }
        Ok(DeviceBuffer {
            token,
            len,
            info: boundary.info,
            allocator: Rc::clone(self),
        })
    }
}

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

    #[cfg(any(unix, windows))]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn resident_handoff_and_legacy_readback_use_distinct_transfer_modes() {
        use std::cell::Cell;

        type MockAllocation = [u32; 4];
        type ReentryHook = Box<dyn FnOnce()>;
        type FreeHandoff = Box<dyn FnOnce(*mut c_void)>;
        thread_local! {
            static BOUND_REENTRY: RefCell<Option<ReentryHook>> = const { RefCell::new(None) };
            static FREE_HANDOFF: RefCell<Option<FreeHandoff>> = const { RefCell::new(None) };
            static LAST_ALLOCATION: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
            static DUPLICATE_NEXT: Cell<bool> = const { Cell::new(false) };
            static LAST_STREAM: Cell<usize> = const { Cell::new(0) };
            static CERTIFIED_STREAM: Cell<usize> = const { Cell::new(0) };
            static OTHER_QUEUE: Cell<usize> = const { Cell::new(0) };
            static QUEUE_FAULT: Cell<QueueFault> = const { Cell::new(QueueFault::None) };
            static NOTIFICATIONS: Cell<usize> = const { Cell::new(0) };
            static WAITS: Cell<usize> = const { Cell::new(0) };
            static REFILL_SOURCE: Cell<usize> = const { Cell::new(0) };
            static TRANSFERS_CREATED: Cell<usize> = const { Cell::new(0) };
            static ALLOCATORS_CREATED: Cell<usize> = const { Cell::new(0) };
            static EXTRA_SCRATCH: Cell<Option<usize>> = const {Cell::new(None)};
            static FIRST_SCRATCH: Cell<usize> = const {Cell::new(0)};
            static LAST_SYNC_DESTINATION: Cell<usize> = const { Cell::new(0) };
        }
        unsafe extern "C" fn certify_mock_compute(
            info: *const ort::OrtNodeComputeInfo,
            stream: usize,
        ) -> u8 {
            u8::from(
                info.addr() == 6
                    && stream != 0
                    && (CERTIFIED_STREAM.get() == stream || OTHER_QUEUE.get() == stream),
            )
        }
        fn run_reentry_hook() {
            if let Some(hook) = BOUND_REENTRY.with(|slot| slot.borrow_mut().take()) {
                hook();
            }
        }

        // Verify both callbacks without a blocking lock or a panic across FFI.
        // A nested stream request must see the reservation, even if the
        // caller runs a direct invocation or retains the same replay stream.
        fn probe_callbacks(shared: &Arc<PluginKernelShared>) -> Rc<Cell<usize>> {
            fn arm(shared: Arc<PluginKernelShared>, hits: Rc<Cell<usize>>) {
                BOUND_REENTRY.with(|slot| {
                    slot.replace(Some(Box::new(move || {
                        let boundary = shared.runtime.device.as_ref().unwrap();
                        if !boundary
                            .transaction
                            .try_lock()
                            .is_ok_and(|phase| *phase == DeviceTransaction::PendingDispatch)
                        {
                            return;
                        }
                        if !bound::PluginDeviceStream::try_open(&shared)
                            .is_err_and(|e| e.to_string().contains("PendingDispatch"))
                        {
                            return;
                        }
                        hits.set(hits.get() + 1);
                        if hits.get() == 1 {
                            arm(shared, hits);
                        }
                    })));
                });
            }
            let hits = Rc::new(Cell::new(0));
            arm(shared.clone(), hits.clone());
            hits
        }

        #[repr(C)]
        struct Allocator {
            api: ort::OrtAllocator,
            info: *const ort::OrtMemoryInfo,
        }
        unsafe extern "C" fn alloc(_: *mut ort::OrtAllocator, bytes: usize) -> *mut c_void {
            if bytes > size_of::<MockAllocation>() {
                return ptr::null_mut();
            }
            DEVICE_ALLOCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if DUPLICATE_NEXT.with(|flag| flag.replace(false)) {
                return LAST_ALLOCATION.with(Cell::get);
            }
            let fill = FIXED_POISON.with(|poison| if poison.get() { 0x7e00_7e00 } else { 0 });
            let token = Box::into_raw(Box::new([fill; 4])).cast();
            LAST_ALLOCATION.with(|last| last.set(token));
            token
        }
        unsafe extern "C" fn free(_: *mut ort::OrtAllocator, data: *mut c_void) {
            if let Some(handoff) = FREE_HANDOFF.with(|slot| slot.borrow_mut().take()) {
                handoff(data);
                return;
            }
            let value = unsafe { Box::from_raw(data.cast::<MockAllocation>()) };
            DEVICE_FREES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if value[0] == SCRATCH_MARKER {
                SCRATCH_FREES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        unsafe extern "C" fn info(a: *const ort::OrtAllocator) -> *const ort::OrtMemoryInfo {
            unsafe { (*a.cast::<Allocator>()).info }
        }
        unsafe extern "C" fn create_allocator(
            _: *mut ort::OrtEpFactory,
            info_ptr: *const ort::OrtMemoryInfo,
            _: *const ort::OrtKeyValuePairs,
            out: *mut *mut ort::OrtAllocator,
        ) -> ort::OrtStatusPtr {
            ALLOCATORS_CREATED.with(|count| count.set(count.get() + 1));
            unsafe {
                *out = Box::into_raw(Box::new(Allocator {
                    api: ort::OrtAllocator {
                        Alloc: Some(alloc),
                        Free: Some(free),
                        Info: Some(info),
                        ..Default::default()
                    },
                    info: info_ptr,
                }))
                .cast();
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn release_allocator(
            _: *mut ort::OrtEpFactory,
            raw: *mut ort::OrtAllocator,
        ) {
            drop(unsafe { Box::from_raw(raw.cast::<Allocator>()) });
        }
        #[repr(C)]
        struct Stream {
            api: ort::OrtSyncStreamImpl,
            work: MockSubmission,
            queued: Vec<MockSubmission>,
            forwarded: bool,
            producer: *mut u32,
        }
        #[derive(Default)]
        struct MockSubmission {
            source: *const u32,
            pending: [*mut u32; 2],
            scratch: *mut u32,
            recording: *const u32,
            rejected_before_scratch: bool,
        }
        impl Stream {
            fn start(&mut self, state: *mut c_void) {
                if !self.work.pending[0].is_null() {
                    self.queued.push(std::mem::take(&mut self.work));
                }
                self.work.recording = state.cast();
            }
        }
        unsafe extern "C" fn handle(raw: *mut ort::OrtSyncStreamImpl) -> *mut c_void {
            raw.cast()
        }
        unsafe extern "C" fn flush(raw: *mut ort::OrtSyncStreamImpl) -> ort::OrtStatusPtr {
            run_reentry_hook();
            FLUSHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if FAIL_FLUSH.load(std::sync::atomic::Ordering::Relaxed) {
                return status_error("fake flush could not prove completion");
            }
            // SAFETY: this mock callback owns exclusive access to its stream.
            let stream = unsafe { &mut *raw.cast::<Stream>() };
            if stream.forwarded && stream.work.pending[0].is_null() && stream.queued.is_empty() {
                stream.forwarded = false;
                return ptr::null_mut();
            }
            let producer = stream.producer;
            if !producer.is_null() {
                if unsafe { *producer } != 42 {
                    return status_error("external producer was not retained through flush");
                }
                if stream.work.pending[0].is_null() && stream.queued.is_empty() {
                    return ptr::null_mut();
                }
            }
            for work in stream
                .queued
                .drain(..)
                .chain([std::mem::take(&mut stream.work)])
            {
                if !work.rejected_before_scratch
                    && (work.scratch.is_null() || unsafe { *work.scratch } != SCRATCH_MARKER)
                {
                    return status_error("fake compute scratch was not retained through flush");
                }
                if work.pending[0].is_null() {
                    return status_error("fake compute did not submit to this stream");
                }
                if work.recording.is_null() || unsafe { *work.recording } != STATE_MARKER {
                    return status_error(
                        "fake submitted graph state was not retained through flush",
                    );
                }
                for (index, value) in work.pending.into_iter().enumerate() {
                    if !value.is_null() {
                        unsafe {
                            if !work.source.is_null() {
                                *value = *work.source + index as u32 * 10;
                            }
                            *value += 1;
                        };
                    }
                }
            }
            ptr::null_mut()
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum QueueFault {
            None,
            Decline,
            Incomplete,
            Activate,
            Wait,
            Fence,
        }

        #[repr(C)]
        struct Notification {
            table: ort::OrtSyncNotificationImpl,
            source: *mut Stream,
            active: bool,
        }
        unsafe extern "C" fn certify_edge(
            from: *const ort::OrtNodeComputeInfo,
            src: usize,
            to: *const ort::OrtNodeComputeInfo,
            dst: usize,
        ) -> u8 {
            u8::from(
                QUEUE_FAULT.get() != QueueFault::Decline
                    && from.addr() == 6
                    && to.addr() == 6
                    && ((src, dst) == (CERTIFIED_STREAM.get(), OTHER_QUEUE.get())
                        || (src, dst) == (OTHER_QUEUE.get(), CERTIFIED_STREAM.get())),
            )
        }
        unsafe extern "C" fn create_notification(
            stream: *mut ort::OrtSyncStreamImpl,
            out: *mut *mut ort::OrtSyncNotificationImpl,
        ) -> ort::OrtStatusPtr {
            let notification = Box::new(Notification {
                table: ort::OrtSyncNotificationImpl {
                    ort_version_supported: ort::ORT_API_VERSION,
                    Release: Some(release_notification),
                    Activate: Some(activate),
                    WaitOnDevice: if QUEUE_FAULT.get() == QueueFault::Incomplete
                        && stream.addr() == OTHER_QUEUE.get()
                    {
                        None
                    } else {
                        Some(wait)
                    },
                    WaitOnHost: None,
                },
                source: stream.cast(),
                active: false,
            });
            NOTIFICATIONS.set(NOTIFICATIONS.get() + 1);
            unsafe { *out = Box::into_raw(notification).cast() };
            ptr::null_mut()
        }
        unsafe extern "C" fn release_notification(raw: *mut ort::OrtSyncNotificationImpl) {
            NOTIFICATIONS.set(NOTIFICATIONS.get() - 1);
            drop(unsafe { Box::from_raw(raw.cast::<Notification>()) });
        }
        unsafe extern "C" fn activate(raw: *mut ort::OrtSyncNotificationImpl) -> ort::OrtStatusPtr {
            if QUEUE_FAULT.get() == QueueFault::Activate {
                return status_error("failed producer notification");
            }
            unsafe { (*raw.cast::<Notification>()).active = true };
            ptr::null_mut()
        }
        unsafe extern "C" fn wait(
            raw: *mut ort::OrtSyncNotificationImpl,
            target: *mut ort::OrtSyncStream,
        ) -> ort::OrtStatusPtr {
            let event = unsafe { &mut *raw.cast::<Notification>() };
            if !event.active || target.is_null() || target.cast() == event.source {
                return status_error("expected activated producer and distinct consumer");
            }
            // Move deferred work into the waiting queue. No value becomes
            // readable until Flush, including on a return to the first queue.
            let src = unsafe { &mut *event.source };
            let dst = unsafe { &mut *target.cast::<Stream>() };
            if src.work.pending[0].is_null() || !dst.work.pending[0].is_null() {
                return status_error("unexpected queue handoff order");
            }
            dst.queued.append(&mut src.queued);
            dst.work = std::mem::take(&mut src.work);
            src.forwarded = true;
            WAITS.set(WAITS.get() + 1);
            if QUEUE_FAULT.get() == QueueFault::Wait {
                return status_error("failed after enqueueing wait");
            }
            ptr::null_mut()
        }

        unsafe extern "C" fn release_stream(raw: *mut ort::OrtSyncStreamImpl) {
            drop(unsafe { Box::from_raw(raw.cast::<Stream>()) });
        }
        unsafe extern "C" fn create_stream(
            _: *mut ort::OrtEpFactory,
            _: *const ort::OrtMemoryDevice,
            _: *const ort::OrtKeyValuePairs,
            out: *mut *mut ort::OrtSyncStreamImpl,
        ) -> ort::OrtStatusPtr {
            let raw = Box::into_raw(Box::new(Stream {
                api: ort::OrtSyncStreamImpl {
                    ort_version_supported: ort::ORT_API_VERSION,
                    GetHandle: Some(handle),
                    Flush: Some(flush),
                    Release: Some(release_stream),
                    CreateNotification: Some(create_notification),
                    ..Default::default()
                },
                work: MockSubmission::default(),
                queued: Vec::new(),
                forwarded: false,
                producer: ptr::null_mut(),
            }))
            .cast::<ort::OrtSyncStreamImpl>();
            LAST_STREAM.with(|last| last.set(raw.addr()));
            unsafe { *out = raw };
            ptr::null_mut()
        }
        unsafe extern "C" fn stream_aware(_: *const ort::OrtEpFactory) -> bool {
            true
        }
        static UPLOADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        const SCRATCH_MARKER: u32 = 0x9fa0_1234;
        const STATE_MARKER: u32 = 0x4c1a_7979;
        static STATE_RELEASES: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        static SCRATCH_FREES: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        static DEVICE_FREES: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        static DEVICE_ALLOCS: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        static COMPUTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static FLUSHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static FAIL_FLUSH: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        static FAIL_READBACK: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        static SYNCHRONOUS_COPIES: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        unsafe extern "C" fn can_copy(
            _: *const ort::OrtDataTransferImpl,
            src: *const ort::OrtMemoryDevice,
            dst: *const ort::OrtMemoryDevice,
        ) -> bool {
            let (src, dst) = (
                memory_info::memory_device(src),
                memory_info::memory_device(dst),
            );
            let cpu = Some(memory_info::host_cpu_memory_device());
            (src == cpu && dst.is_some_and(|d| d.vendor == 42))
                || (dst == cpu && src.is_some_and(|d| d.vendor == 42))
        }
        unsafe extern "C" fn copy(
            _: *mut ort::OrtDataTransferImpl,
            src: *mut *const ort::OrtValue,
            dst: *mut *mut ort::OrtValue,
            streams: *mut *mut ort::OrtSyncStream,
            count: usize,
        ) -> ort::OrtStatusPtr {
            if count != 1 || (!streams.is_null() && unsafe { (*streams).is_null() }) {
                return status_error(
                    "fake transfer requires one tensor and a live stream if supplied",
                );
            }
            if streams.is_null() && FAIL_READBACK.load(std::sync::atomic::Ordering::Relaxed) {
                return status_error("fake readback failure");
            }
            let api = unsafe { &*host::ort_api() };
            let (mut src_data, mut dst_data) = (ptr::null(), ptr::null_mut());
            unsafe {
                let status = api.GetTensorData.unwrap()(*src, &mut src_data);
                if !status.is_null() {
                    return status;
                }
                let status = api.GetTensorMutableData.unwrap()(*dst, &mut dst_data);
                if !status.is_null() {
                    return status;
                }
                let source = super::super::ffi_helpers::ort_value_from_ptr(*src);
                let destination = super::super::ffi_helpers::ort_value_from_ptr(*dst);
                if source.byte_len() != destination.byte_len()
                    || source.byte_len() > size_of::<MockAllocation>()
                {
                    return status_error(
                        "fake transfer needs equal logical views within the mock allocation",
                    );
                }
                ptr::copy_nonoverlapping(
                    src_data.cast::<u8>(),
                    dst_data.cast::<u8>(),
                    source.byte_len(),
                );
                if streams.is_null() {
                    REFILL_SOURCE.with(|source| source.set(src_data.addr()));
                    LAST_SYNC_DESTINATION.with(|destination| destination.set(dst_data.addr()));
                }
                if !streams.is_null()
                    && source.tensor.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                {
                    FIXED_UPLOAD.with_borrow_mut(|upload| {
                        *upload = Some((
                            src_data.addr(),
                            dst_data.addr(),
                            std::slice::from_raw_parts(src_data.cast::<u8>(), source.byte_len())
                                .to_vec(),
                        ));
                    });
                }
            }
            let counter = if streams.is_null() {
                &SYNCHRONOUS_COPIES
            } else {
                &UPLOADS
            };
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ptr::null_mut()
        }
        unsafe extern "C" fn release_transfer(raw: *mut ort::OrtDataTransferImpl) {
            drop(unsafe { Box::from_raw(raw) });
        }
        unsafe extern "C" fn create_transfer(
            _: *mut ort::OrtEpFactory,
            out: *mut *mut ort::OrtDataTransferImpl,
        ) -> ort::OrtStatusPtr {
            unsafe {
                TRANSFERS_CREATED.with(|count| count.set(count.get() + 1));
                *out = Box::into_raw(Box::new(ort::OrtDataTransferImpl {
                    ort_version_supported: ort::ORT_API_VERSION,
                    CanCopy: Some(can_copy),
                    CopyTensors: Some(copy),
                    Release: Some(release_transfer),
                }))
            };
            ptr::null_mut()
        }
        unsafe extern "C" fn create_state(
            _: *mut ort::OrtNodeComputeInfo,
            _: *mut ort::OrtNodeComputeContext,
            state: *mut *mut c_void,
        ) -> ort::OrtStatusPtr {
            unsafe { *state = Box::into_raw(Box::new(STATE_MARKER)).cast() };
            ptr::null_mut()
        }
        unsafe extern "C" fn release_state(_: *mut ort::OrtNodeComputeInfo, state: *mut c_void) {
            drop(unsafe { Box::from_raw(state.cast::<u32>()) });
            STATE_RELEASES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        unsafe extern "C" fn compute(
            info: *mut ort::OrtNodeComputeInfo,
            state: *mut c_void,
            ctx: *mut ort::OrtKernelContext,
        ) -> ort::OrtStatusPtr {
            COMPUTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            run_reentry_hook();
            let api = unsafe { &*host::ort_api() };
            let (mut input, mut output, mut src, mut dst, mut stream) = (
                ptr::null(),
                ptr::null_mut(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            unsafe {
                for status in [
                    api.KernelContext_GetInput.unwrap()(ctx, 0, &mut input),
                    api.KernelContext_GetOutput.unwrap()(ctx, 0, [1_i64].as_ptr(), 1, &mut output),
                    api.GetTensorData.unwrap()(input, &mut src),
                    api.GetTensorMutableData.unwrap()(output, &mut dst),
                    api.KernelContext_GetGPUComputeStream.unwrap()(ctx, &mut stream),
                ] {
                    if !status.is_null() {
                        return status;
                    }
                    let certified = super::super::device_submission::certified_stream(api, ctx);
                    if certified.ok().map(std::num::NonZeroUsize::get) != Some(stream.addr()) {
                        return status_error(
                            "fake Device submission did not certify the exact stream",
                        );
                    }
                }
                (*stream.cast::<Stream>()).start(state);
                if matches!(
                    super::super::ffi_helpers::ort_value_from_ptr(input).storage,
                    HostOrtValueStorage::Resident(_) | HostOrtValueStorage::ExternalDevice { .. }
                ) {
                    let mut writable = ptr::null_mut();
                    let status = api.GetTensorMutableData.unwrap()(input.cast_mut(), &mut writable);
                    if status.is_null() || !writable.is_null() {
                        return status_error("fake resident input was writable");
                    }
                    api.ReleaseStatus.unwrap()(status);
                }
                (*stream.cast::<Stream>()).work.source = src.cast();
                (*stream.cast::<Stream>()).work.pending[0] = dst.cast();
                if info.addr() == 6 {
                    // Scratch-free Compute used by the fixed-sequence fixture.
                    (*stream.cast::<Stream>()).work.rejected_before_scratch = true;
                    return ptr::null_mut();
                }
                let mut descriptor = ptr::null();
                let status = api.GetTensorMemoryInfo.unwrap()(output, &mut descriptor);
                if !status.is_null() {
                    return status;
                }
                let mut scratch = ptr::null_mut();
                let status = api.KernelContext_GetScratchBuffer.unwrap()(
                    ctx,
                    descriptor,
                    size_of::<u32>(),
                    &mut scratch,
                );
                if !status.is_null() {
                    (*stream.cast::<Stream>()).work.rejected_before_scratch = true;
                    return status;
                }
                if scratch.is_null() || scratch == dst {
                    return status_error("fake scratch must have distinct storage");
                }
                *scratch.cast::<u32>() = SCRATCH_MARKER;
                (*stream.cast::<Stream>()).work.scratch = scratch.cast();
                FIRST_SCRATCH.with(|slot| slot.set(scratch.addr()));
                if let Some(bytes) = EXTRA_SCRATCH.with(Cell::get) {
                    let mut extra = ptr::null_mut();
                    let status = api.KernelContext_GetScratchBuffer.unwrap()(
                        ctx, descriptor, bytes, &mut extra,
                    );
                    if !status.is_null() {
                        return status;
                    }
                    if extra.is_null() || extra == scratch || extra == dst {
                        return status_error("extra scratch must have distinct storage");
                    }
                }
                if info.addr() == 5 {
                    // This fixture intentionally ignores the failure after
                    // the first successful workspace allocation.
                    // The budgeted path rejects 5 bytes after its first loan.
                    // The ordinary path reaches the mock allocator's 16-byte limit.
                    for bytes in [5, 4, 17] {
                        let status = api.KernelContext_GetScratchBuffer.unwrap()(
                            ctx,
                            descriptor,
                            bytes,
                            &mut scratch,
                        );
                        if !status.is_null() {
                            api.ReleaseStatus.unwrap()(status);
                        }
                    }
                }
                let mut count = 0;
                let status = api.KernelContext_GetOutputCount.unwrap()(ctx, &mut count);
                if !status.is_null() {
                    return status;
                }
                if info.addr() == 4 {
                    return status_error("fake Compute failed with unproven completion");
                }
                if count == 2 && info.addr() != 2 {
                    let mut second = ptr::null_mut();
                    let extent = [if info.addr() == 3 { 2_i64 } else { 1 }];
                    let status = api.KernelContext_GetOutput.unwrap()(
                        ctx,
                        1,
                        extent.as_ptr(),
                        extent.len(),
                        &mut second,
                    );
                    if !status.is_null() {
                        return status;
                    }
                    let mut second_data = ptr::null_mut();
                    let status = api.GetTensorMutableData.unwrap()(second, &mut second_data);
                    if !status.is_null() {
                        return status;
                    }
                    if second_data == dst {
                        return status_error("fake outputs alias");
                    }
                    (*stream.cast::<Stream>()).work.pending[1] = second_data.cast();
                }
            }
            ptr::null_mut()
        }
        thread_local! {
            static REPLAY_CALLS: std::cell::RefCell<Vec<(crate::device_recording::ReplaySubmission, usize, usize, usize)>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static FIXED_UPLOAD: RefCell<Option<(usize, usize, Vec<u8>)>> =
                const { RefCell::new(None) };
            static FIXED_POISON: Cell<bool> = const { Cell::new(false) };
            static APPEND_AUDIT: RefCell<Option<[[u16; 6]; 2]>> = const { RefCell::new(None) };
        }
        unsafe extern "C" fn compute_replay(
            info: *mut ort::OrtNodeComputeInfo,
            state: *mut c_void,
            ctx: *mut ort::OrtKernelContext,
        ) -> ort::OrtStatusPtr {
            run_reentry_hook();
            let api = unsafe { &*host::ort_api() };
            let Ok(Some(binding)) =
                (unsafe { super::super::device_submission::certified_replay(api, ctx) })
            else {
                return status_error("mock replay requires the live retained context");
            };
            if binding.plan != info.addr() {
                return status_error("mock replay received another compiled plan");
            }
            let mut stream = ptr::null_mut();
            let status =
                unsafe { api.KernelContext_GetGPUComputeStream.unwrap()(ctx, &mut stream) };
            if !status.is_null() {
                return status;
            }
            if stream.addr() != binding.stream {
                return status_error("mock replay token does not identify the exact stream");
            }
            let stream = stream.cast::<Stream>();
            let (mut seed, mut prior, mut host_output, mut successor) =
                (ptr::null(), ptr::null(), ptr::null_mut(), ptr::null_mut());
            let (mut seed_data, mut prior_data, mut host_data, mut successor_data) =
                (ptr::null(), ptr::null(), ptr::null_mut(), ptr::null_mut());
            unsafe {
                for status in [
                    api.KernelContext_GetInput.unwrap()(ctx, 0, &mut seed),
                    api.KernelContext_GetInput.unwrap()(ctx, 1, &mut prior),
                    api.GetTensorData.unwrap()(seed, &mut seed_data),
                    api.GetTensorData.unwrap()(prior, &mut prior_data),
                    api.KernelContext_GetOutput.unwrap()(
                        ctx,
                        0,
                        [1_i64].as_ptr(),
                        1,
                        &mut host_output,
                    ),
                    api.GetTensorMutableData.unwrap()(host_output, &mut host_data),
                ] {
                    if !status.is_null() {
                        return status;
                    }
                }
                let mut descriptor = ptr::null();
                let status = api.GetTensorMemoryInfo.unwrap()(host_output, &mut descriptor);
                if !status.is_null() {
                    return status;
                }
                let token = *seed_data.cast::<u32>();
                *host_data.cast::<u32>() = token;
                (*stream).start(state);
                (*stream).work.pending = [host_data.cast(), ptr::null_mut()];
                (*stream).work.rejected_before_scratch = token == 92;
                let scratch =
                    match super::super::device_submission::ReplayScratchAllocator::discover(
                        api, ctx,
                    ) {
                        Ok(allocator) => allocator,
                        Err(error) => return status_error(&error),
                    };
                let seal = crate::device_recording::ReplayIndexSeal {
                    input: 0,
                    onnx_dtype: DataType::Int32.to_onnx(),
                    rows: 128,
                };
                if !scratch.verify_index(seal, seed_data.addr())
                    || scratch.verify_index(seal, prior_data.addr())
                    || scratch.verify_index(
                        crate::device_recording::ReplayIndexSeal { rows: 129, ..seal },
                        seed_data.addr(),
                    )
                    || scratch.verify_index(
                        crate::device_recording::ReplayIndexSeal { input: 1, ..seal },
                        seed_data.addr(),
                    )
                {
                    return status_error(
                        "mock retained index seal did not distinguish exact port, address and table bound",
                    );
                }
                if token == 92 {
                    return match scratch.allocate(descriptor, 1, DataType::Uint8.to_onnx(), 1) {
                        Ok(_) => status_error("mock unexpectedly accepted swapped scratch"),
                        Err(error) => status_error(&error),
                    };
                }
                let first = match scratch.allocate(descriptor, 0, DataType::Uint32.to_onnx(), 4) {
                    Ok(ptr) => ptr,
                    Err(error) => return status_error(&error),
                };
                *first.cast::<u32>() = SCRATCH_MARKER;
                (*stream).work.scratch = first.cast();
                if token == 99 {
                    return status_error("fake retained Compute failed after partial recording");
                }
                if token != 90 {
                    let (slot, dtype, bytes) = match token {
                        91 => (0, DataType::Uint32, 4),
                        93 => (1, DataType::Uint8, 2),
                        94 => (1, DataType::Bool, 1),
                        _ => (1, DataType::Uint8, 1),
                    };
                    match scratch.allocate(descriptor, slot, dtype.to_onnx(), bytes) {
                        Ok(second) if second != first => {}
                        Ok(_) => return status_error("mock typed scratch ports alias"),
                        Err(error) => return status_error(&error),
                    }
                }
                if token == 98 {
                    // Report success and fence normally, but never acquire a successor.
                    return ptr::null_mut();
                }
                let len = super::super::ffi_helpers::ort_value_from_ptr(prior).byte_len();
                let status = api.KernelContext_GetOutput.unwrap()(
                    ctx,
                    1,
                    [(len + 1) as i64].as_ptr(),
                    1,
                    &mut successor,
                );
                if !status.is_null() {
                    return status;
                }
                let status = api.GetTensorMutableData.unwrap()(successor, &mut successor_data);
                if !status.is_null() {
                    return status;
                }
                ptr::copy_nonoverlapping(prior_data.cast::<u8>(), successor_data.cast::<u8>(), len);
                *successor_data.cast::<u8>().add(len) = token as u8;
                if token == 96 {
                    // Typed requests past the compiled list cannot be ignored either.
                    if scratch
                        .allocate(descriptor, 2, DataType::Uint8.to_onnx(), 1)
                        .is_ok()
                    {
                        return status_error("extra typed scratch unexpectedly succeeded");
                    }
                    return ptr::null_mut();
                }
                if token == 95 {
                    // All compiled scratch slots and outputs are present.
                    // A broken EP ignores a further, untyped refusal.
                    let mut rejected = ptr::dangling_mut::<c_void>();
                    let status = api.KernelContext_GetScratchBuffer.unwrap()(
                        ctx,
                        descriptor,
                        4,
                        &mut rejected,
                    );
                    if status.is_null() || !rejected.is_null() {
                        return status_error("untyped scratch unexpectedly succeeded on replay");
                    }
                    api.ReleaseStatus.unwrap()(status);
                    return ptr::null_mut();
                }
            }
            REPLAY_CALLS.with_borrow_mut(|calls| {
                calls.push((
                    binding,
                    prior_data.addr(),
                    successor_data.addr(),
                    state.addr(),
                ))
            });
            ptr::null_mut()
        }

        static FIXED_COMPUTES: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);

        unsafe extern "C" fn compute_fixed_pair(
            info: *mut ort::OrtNodeComputeInfo,
            state: *mut c_void,
            ctx: *mut ort::OrtKernelContext,
        ) -> ort::OrtStatusPtr {
            FIXED_COMPUTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: all ABI objects are confined to this mock Compute call.
            unsafe {
                let api = &*host::ort_api();
                let Ok(Some(binding)) = super::super::device_submission::certified_replay(api, ctx)
                else {
                    return status_error("fixed fixture requires the retained context");
                };
                let mut stream = ptr::null_mut();
                let status = api.KernelContext_GetGPUComputeStream.unwrap()(ctx, &mut stream);
                if !status.is_null() {
                    return status;
                }
                if binding.plan != info.addr() || binding.stream != stream.addr() {
                    return status_error("fixed fixture received a foreign plan or stream");
                }
                let mut sources = [ptr::null(); 6];
                let mut data = [ptr::null(); 6];
                for (port, (value, address)) in sources.iter_mut().zip(&mut data).enumerate() {
                    let status = api.KernelContext_GetInput.unwrap()(ctx, port, value);
                    if !status.is_null() {
                        return status;
                    }
                    let status = api.GetTensorData.unwrap()(*value, address);
                    if !status.is_null() {
                        return status;
                    }
                }
                let positions_value = super::super::ffi_helpers::ort_value_from_ptr(sources[5]);
                let positions =
                    std::slice::from_raw_parts(data[5].cast::<u8>(), positions_value.byte_len());
                if !FIXED_UPLOAD.with_borrow(|upload| {
                    upload.as_ref().is_some_and(|(_, destination, copied)| {
                        *destination == data[5].addr() && copied.as_slice() == positions
                    })
                }) {
                    return status_error(
                        "fixed recorder did not receive the exact staged position bytes",
                    );
                }
                let query = positions.len() / 8;
                let start = i64::from_ne_bytes(positions[..8].try_into().unwrap()) as usize;
                let end = start + query;
                let fault = *data[4].cast::<f32>();
                let writer =
                    |output,
                     shape: &[i64]|
                     -> std::result::Result<*mut c_void, ort::OrtStatusPtr> {
                        let mut value = ptr::null_mut();
                        let status = api.KernelContext_GetOutput.unwrap()(
                            ctx,
                            output,
                            shape.as_ptr(),
                            shape.len(),
                            &mut value,
                        );
                        if !status.is_null() {
                            return Err(status);
                        }
                        let mut dst = ptr::null_mut();
                        let status = api.GetTensorMutableData.unwrap()(value, &mut dst);
                        if !status.is_null() {
                            return Err(status);
                        }
                        Ok(dst)
                    };
                let y = match writer(2, &[1, 1, query as i64, 1]) {
                    Ok(y) => y.cast::<u32>(),
                    Err(status) => return status,
                };
                *y = 0;
                let stream = stream.cast::<Stream>();
                (*stream).start(state);
                (*stream).work.pending = [y, ptr::null_mut()];
                (*stream).work.rejected_before_scratch = true; // No scratch required by this recorder.
                for operand in [sources[0], sources[1], sources[5]] {
                    let mut write = ptr::null_mut();
                    let status = api.GetTensorMutableData.unwrap()(operand.cast_mut(), &mut write);
                    if status.is_null() || !write.is_null() {
                        return status_error("fixed recorder received writable carry or positions");
                    }
                    if fault == -2.0 && operand == sources[5] {
                        return status;
                    }
                    api.ReleaseStatus.unwrap()(status);
                }
                let mut sum = 0;
                for side in 0..2 {
                    let dst = match writer(side, &[1, 1, 6, 1]) {
                        Ok(dst) => dst.cast::<u16>(),
                        Err(status) => return status,
                    };
                    let append = APPEND_AUDIT.with_borrow(Option::is_some);
                    if append {
                        if data[side] != dst.cast::<c_void>().cast_const() {
                            return status_error("append writer lost the original cache");
                        }
                    } else {
                        if data.contains(&dst.cast::<c_void>().cast_const()) {
                            return status_error("fixed successor aliases a recorder input");
                        }
                        ptr::copy_nonoverlapping(data[side].cast::<u16>(), dst, start);
                    }
                    ptr::copy_nonoverlapping(data[side + 2].cast::<u16>(), dst.add(start), query);
                    if append {
                        // The test allocator filled all six cells with sentinels.
                        APPEND_AUDIT.with_borrow_mut(|audit| {
                            audit.as_mut().unwrap()[side]
                                .copy_from_slice(std::slice::from_raw_parts(dst, 6))
                        });
                    }
                    sum += std::slice::from_raw_parts(dst, end)
                        .iter()
                        .copied()
                        .map(u32::from)
                        .sum::<u32>();
                    if side == 0 && fault == -1.0 {
                        return status_error("fixed Compute failed after writing K only");
                    }
                    if side == 0 && fault == -3.0 {
                        return ptr::null_mut(); // Missing V is detected after Flush.
                    }
                }
                // The mock Flush increments the first Host output word.
                *y = sum;
                for row in 1..query {
                    *y.add(row) = sum;
                }
                ptr::null_mut()
            }
        }
        let mut memory = ptr::null_mut();
        assert!(
            unsafe {
                memory_info::create(
                    c"Fake".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    42,
                    0,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    4,
                    ort::OrtDeviceAllocator,
                    &mut memory,
                )
            }
            .is_null()
        );
        let mut factory = ort::OrtEpFactory {
            IsStreamAware: Some(stream_aware),
            CreateSyncStreamForDevice: Some(create_stream),
            CreateAllocator: Some(create_allocator),
            ReleaseAllocator: Some(release_allocator),
            CreateDataTransfer: Some(create_transfer),
            ..Default::default()
        };
        let mut ep = ort::OrtEp::default();
        let image = super::super::code::NativeCodeImage::current_process();
        let runtime = |factory, ep, device| PluginRuntime {
            initializer_owners: vec![],
            path: "fake-resident".into(),
            lib: image.clone(),
            factory,
            ep,
            release_factory: None,
            compute_infos: vec![],
            registered_device: None,
            device,
        };
        let shared = |runtime, mode| {
            let spec = TensorSpec {
                dtype: DataType::Uint32,
                shape: vec![1],
                len: 4,
            };
            Arc::new(PluginKernelShared {
                runtime,
                info: ptr::without_provenance_mut(mode),
                semantic_state: super::super::semantic_state::Declaration::Stateless,
                compute_context: super::super::host::HostNodeComputeContext(c"fake".to_owned()),
                create_state,
                compute,
                release_state: Some(release_state),
                states: Mutex::new(HashMap::new()),
                index: 0,
                calls: Default::default(),
                device_label: "fake".into(),
                host_provider: staging_provider(),
                resource_domain: None,
                bound_resources: None,
                scratch_peak: Default::default(),
                input_bindings: super::super::host::CompiledInputBindings::default(),
                context_scratch: Mutex::new(Vec::new()),
                ports: super::super::CompiledPorts::Device(DeviceGeometry::Static(Partition {
                    inputs: vec![TensorSpec {
                        dtype: DataType::Uint32,
                        shape: vec![1],
                        len: 4,
                    }],
                    outputs: vec![spec; if matches!(mode, 0 | 6) { 1 } else { 2 }],
                })),
            })
        };
        for stream_aware in [false, true] {
            let device = DeviceBoundary::new(memory, stream_aware, DeviceAccess::Resident);
            let owner = Arc::new(runtime(&mut factory, &mut ep, Some(device)));
            check_readback_admission(&shared(owner, 0));
        }
        let boundary = || Some(DeviceBoundary::new(memory, true, DeviceAccess::Resident));
        let owner = Arc::new(runtime(&mut factory, &mut ep, boundary()));
        let kernel = super::super::PluginCompiledKernel {
            shared: shared(owner.clone(), 0),
        };
        let resident_only = [PluginOutputDisposition::Resident; 2];
        let invocation = kernel
            .prepare_device_invocation(&resident_only[..1])
            .unwrap();
        let run_single = |input| {
            let mut outputs = invocation.run(vec![input], None)?;
            assert_eq!(outputs.len(), 1);
            let Some(PluginDeviceOutput::Resident(output)) = outputs.pop() else {
                panic!("expected a resident output");
            };
            Ok::<_, EpError>(output)
        };
        let seed = 42_u32.to_ne_bytes();
        let hits = probe_callbacks(&kernel.shared);
        let first = run_single(PluginDeviceInput::Host(&seed)).unwrap();
        assert_eq!(
            hits.get(),
            2,
            "direct Compute and Flush must reject reentry"
        );
        assert_eq!(SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed), 1);
        for _ in 0..2 {
            let second = run_single(PluginDeviceInput::Resident(&first)).unwrap();
            let HostOrtValueStorage::Resident(buffer) = &second.0.storage else {
                unreachable!()
            };
            assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 44);
        }
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        let input = 80_u32;
        let mut output = 0_u32;
        let input = TensorView::new(
            crate::tensor::DevicePtr(ptr::from_ref(&input).cast()),
            DataType::Uint32,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        let out = TensorMut::new(
            crate::tensor::DevicePtrMut(ptr::from_mut(&mut output).cast()),
            DataType::Uint32,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        let hits = probe_callbacks(&kernel.shared);
        execute(
            &kernel.shared,
            kernel
                .shared
                .ports
                .device()
                .unwrap()
                .static_partition()
                .unwrap(),
            &[input],
            &mut [out],
        )
        .unwrap();
        assert_eq!(
            hits.get(),
            2,
            "staged Compute and Flush must reject reentry"
        );
        assert_eq!(output, 81);
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            2
        );
        {
            use std::sync::atomic::Ordering::Relaxed;
            let stream = Rc::new(invocation.open_device_stream().unwrap());
            let second_stream = invocation.open_device_stream().unwrap();
            let loan = stream.allocate(4).unwrap();
            let frees = DEVICE_FREES.load(Relaxed);
            DUPLICATE_NEXT.with(|flag| flag.set(true));
            let error = second_stream.allocate(4).err().unwrap().to_string();
            assert!(error.contains("same live token twice"), "{error}");
            assert_eq!(
                DEVICE_FREES.load(Relaxed),
                frees,
                "a duplicate token is not a second owner"
            );
            drop(loan);
            assert_eq!(DEVICE_FREES.load(Relaxed), frees + 1);
            let HostOrtValueStorage::Resident(prior) = &first.0.storage else {
                panic!("expected resident input from the legacy invocation");
            };
            LAST_ALLOCATION.with(|last| last.set(prior.token));
            DUPLICATE_NEXT.with(|flag| flag.set(true));
            let error = second_stream.allocate(4).err().unwrap().to_string();
            assert!(error.contains("same live token twice"), "{error}");
            assert_eq!(DEVICE_FREES.load(Relaxed), frees + 1);
            let reusable = stream.allocate(4).unwrap();
            let replacement = Rc::new(RefCell::new(None));
            let issued = replacement.clone();
            FREE_HANDOFF.with(|slot| {
                slot.replace(Some(Box::new(move |released| {
                    LAST_ALLOCATION.with(|last| last.set(released));
                    DUPLICATE_NEXT.with(|flag| flag.set(true));
                    *issued.borrow_mut() = Some(second_stream.allocate(4).unwrap());
                })));
            });
            drop(reusable);
            drop(
                replacement
                    .borrow_mut()
                    .take()
                    .expect("allocator reused its released token"),
            );
            let resolved = invocation.resolve_resident(None).unwrap();
            let prepare = |scratch_bytes| {
                resolved
                    .prepare_dispatch(
                        &stream,
                        [Ok(&first)],
                        &mut vec![stream.allocate(4).unwrap()],
                        &mut vec![stream.allocate(scratch_bytes).unwrap()],
                    )
                    .unwrap()
            };
            let mut output = vec![stream.allocate(4).unwrap()];
            let slots = output.as_ptr();
            let mut scratch = vec![stream.allocate(4).unwrap()];
            for (inputs, cause) in [
                (vec![], "missing input 0"),
                (vec![Ok(&first), Ok(&first)], "remove extra bindings"),
                (
                    vec![Err(kernel_error("missing resident feed"))],
                    "missing resident feed",
                ),
            ] {
                let error = resolved
                    .prepare_dispatch(&stream, inputs, &mut output, &mut scratch)
                    .err()
                    .unwrap();
                assert!(error.to_string().contains(cause), "{error}");
                assert_eq!((output.len(), scratch.len()), (1, 1));
                assert_eq!(output.as_ptr(), slots);
            }
            drop(scratch);
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let error = resolved
                .prepare_budgeted_dispatch(&stream, [Ok(&first)], &mut output, &mut Vec::new(), 3)
                .unwrap()
                .run()
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("3-byte budget"), "{error}");
            assert!(output.is_empty());
            assert_eq!(
                output.as_ptr(),
                slots,
                "the empty table stays with its caller"
            );
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            // The Host callback runs with all Device owners still live.
            // Even a panic must fence before dropping the output and scratch.
            let mut interrupted = resolved
                .prepare_budgeted_dispatch(
                    &stream,
                    [Ok(&first)],
                    &mut vec![stream.allocate(4).unwrap()],
                    &mut Vec::new(),
                    4,
                )
                .unwrap();
            let flushes = FLUSHES.load(Relaxed);
            let frees = DEVICE_FREES.load(Relaxed);
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                interrupted
                    .run_during(|| {
                        assert_eq!(FLUSHES.load(Relaxed), flushes);
                        assert_eq!(DEVICE_FREES.load(Relaxed), frees);
                        let error = stream.allocate(4).err().unwrap().to_string();
                        assert!(error.contains("PendingDispatch"), "{error}");
                        panic!("independent Host work failed");
                    })
                    .unwrap();
            }))
            .unwrap_err();
            assert_eq!(
                panic.downcast_ref::<&str>(),
                Some(&"independent Host work failed")
            );
            assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
            assert_eq!(DEVICE_FREES.load(Relaxed), frees + 2);
            let mut output = vec![stream.allocate(4).unwrap()];
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let mut warm = resolved
                .prepare_budgeted_dispatch(&stream, [Ok(&first)], &mut output, &mut Vec::new(), 4)
                .unwrap()
                .run()
                .unwrap();
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations + 1);
            assert_eq!(warm.outputs.len(), 1);
            assert_eq!(warm.scratch.len(), 1);
            assert_eq!(warm.scratch[0].byte_len(), 4);
            let address = FIRST_SCRATCH.with(Cell::get);
            assert_ne!(address, 0);
            let mut output = vec![
                warm.outputs
                    .pop()
                    .unwrap()
                    .try_into_allocation()
                    .ok()
                    .unwrap(),
            ];
            let error = resolved
                .prepare_budgeted_dispatch(&stream, [Ok(&first)], &mut output, &mut warm.scratch, 3)
                .err()
                .unwrap();
            assert!(
                error
                    .to_string()
                    .contains("exceeds the current byte budget")
            );
            assert_eq!((output.len(), warm.scratch.len()), (1, 1));

            // Each iteration reuses the same exclusive output. Count only
            // Device allocation misses for the actual scratch requests.
            for (extra, misses, retired) in [
                (None, 0, 0),
                (Some(3), 1, 0),
                (Some(3), 0, 0),
                (Some(5), 1, 1),
                (Some(0), 1, 1),
                (None, 0, 1),
            ] {
                let allocs = DEVICE_ALLOCS.load(Relaxed);
                let frees = DEVICE_FREES.load(Relaxed);
                let computes = COMPUTES.load(Relaxed);
                EXTRA_SCRATCH.with(|slot| slot.set(extra));
                warm = resolved
                    .prepare_budgeted_dispatch(
                        &stream,
                        [Ok(&first)],
                        &mut output,
                        &mut warm.scratch,
                        9,
                    )
                    .unwrap()
                    .run()
                    .unwrap();
                assert_eq!(FIRST_SCRATCH.with(Cell::get), address);
                assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocs + misses);
                assert_eq!(DEVICE_FREES.load(Relaxed), frees + retired);
                assert_eq!(COMPUTES.load(Relaxed), computes + 1);
                assert_eq!(warm.scratch.len(), 1 + usize::from(extra.is_some()));
                if let Some(size) = extra {
                    assert_eq!(warm.scratch[1].byte_len(), size.max(1));
                }
                let HostOrtValueStorage::Resident(buffer) = &warm.outputs[0].0.storage else {
                    panic!("expected a resident output");
                };
                // SAFETY: the fixture uses a live, fenced u32 allocation.
                assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 44);
                output.push(
                    warm.outputs
                        .pop()
                        .unwrap()
                        .try_into_allocation()
                        .ok()
                        .unwrap(),
                );
            }
            drop(output);
            let mut first_call = resolved
                .prepare_dispatch(
                    &stream,
                    [Ok(&first)],
                    &mut vec![stream.allocate(4).unwrap()],
                    &mut warm.scratch,
                )
                .unwrap();
            assert!(warm.scratch.is_empty());
            let mut blocked_call = prepare(3);
            let mut held_outputs = vec![stream.allocate(4).unwrap()];
            let mut held_scratch = vec![stream.allocate(4).unwrap()];
            let check_reentry = || {
                let stream = stream.clone();
                let runtime = owner.clone();
                BOUND_REENTRY.with(|slot| {
                    slot.replace(Some(Box::new(move || {
                        let boundary = runtime.device.as_ref().unwrap();
                        assert_eq!(
                            *boundary.transaction.try_lock().unwrap(),
                            DeviceTransaction::PendingDispatch
                        );
                        let error = stream.allocate(4).err().unwrap().to_string();
                        assert!(error.contains("PendingDispatch"), "{error}");
                    })))
                });
            };
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let flushes = FLUSHES.load(Relaxed);
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            check_reentry();
            let pending = first_call.enqueue().unwrap();
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            assert_eq!(FLUSHES.load(Relaxed), flushes);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
            let error = stream
                .with_readback(&first, |_| panic!("pending bytes escaped"))
                .unwrap_err()
                .to_string();
            assert!(error.contains("PendingDispatch"), "{error}");
            let frees = DEVICE_FREES.load(Relaxed);
            let error = blocked_call.enqueue().err().unwrap().to_string();
            assert!(error.contains("PendingDispatch"), "{error}");
            assert_eq!(
                DEVICE_FREES.load(Relaxed),
                frees,
                "busy enqueue keeps the prepared loans"
            );
            let error = resolved
                .prepare_dispatch(&stream, [Ok(&first)], &mut held_outputs, &mut held_scratch)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("PendingDispatch"), "{error}");
            assert_eq!(held_outputs.len(), 1);
            assert_eq!(held_scratch.len(), 1);
            assert_eq!(
                DEVICE_FREES.load(Relaxed),
                frees,
                "busy prepare leaves caller loans untouched"
            );
            check_reentry();
            let result = pending.finish_with_scratch().unwrap();
            assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
            let HostOrtValueStorage::Resident(buffer) = &result.outputs[0].0.storage else {
                panic!("expected a completed resident output");
            };
            assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 44);
            assert_eq!(result.scratch.len(), 1);
            assert_eq!(result.scratch[0].byte_len(), 4);
            let error = blocked_call
                .enqueue()
                .unwrap()
                .finish()
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("needs 4 bytes but has 3"), "{error}");
            assert_eq!(FLUSHES.load(Relaxed), flushes + 2);
            assert_eq!(
                DEVICE_ALLOCS.load(Relaxed),
                allocations,
                "scratch shortage must not allocate"
            );
            assert_eq!(
                *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
                DeviceTransaction::Idle
            );
            check_reentry();
            run_single(PluginDeviceInput::Resident(&first)).unwrap();
        }
        let other = super::super::PluginCompiledKernel {
            shared: shared(Arc::new(runtime(&mut factory, &mut ep, boundary())), 0),
        };
        assert!(
            other
                .prepare_device_invocation(&resident_only[..1])
                .unwrap()
                .run(vec![PluginDeviceInput::Resident(&first)], None)
                .err()
                .unwrap()
                .to_string()
                .contains("this exact runtime")
        );
        let multi = super::super::PluginCompiledKernel {
            shared: shared(owner.clone(), 1),
        };
        let seed = 7_u32.to_ne_bytes();
        assert!(
            multi
                .prepare_device_invocation(&resident_only[..1])
                .err()
                .unwrap()
                .to_string()
                .contains("expected 2 output dispositions")
        );
        let flushes = FLUSHES.load(std::sync::atomic::Ordering::Relaxed);
        let resident = multi
            .prepare_device_invocation(&resident_only)
            .unwrap()
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .unwrap();
        let contents: Vec<_> = resident
            .iter()
            .map(|output| {
                let PluginDeviceOutput::Resident(value) = output else {
                    panic!("expected a resident output");
                };
                let HostOrtValueStorage::Resident(buffer) = &value.0.storage else {
                    unreachable!()
                };
                unsafe { *buffer.token.cast::<u32>() }
            })
            .collect();
        assert_eq!(contents, [8, 18]);
        assert_eq!(
            FLUSHES.load(std::sync::atomic::Ordering::Relaxed),
            flushes + 1
        );
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            2
        );
        drop(resident);
        {
            use std::sync::atomic::Ordering::Relaxed;
            // Mix a staged port and a completed tensor in either order. The
            // Compute fixture returns the first input plus one.
            let mut mixed = shared(owner.clone(), 0);
            let super::super::CompiledPorts::Device(DeviceGeometry::Static(partition)) =
                &mut Arc::get_mut(&mut mixed).unwrap().ports
            else {
                panic!("expected a static mock partition");
            };
            partition.inputs.push(partition.inputs[0].clone());
            let mixed = super::super::PluginCompiledKernel { shared: mixed }
                .prepare_device_invocation(&[PluginOutputDisposition::Host])
                .unwrap();
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            let uploads = UPLOADS.load(Relaxed);
            let computes = COMPUTES.load(Relaxed);
            let resident = || PluginDeviceInput::Resident(&first);
            let error = mixed.run(vec![resident(), resident()], None).err().unwrap();
            assert!(error.to_string().contains("distinct completed"));
            assert_eq!(COMPUTES.load(Relaxed), computes);
            let host = || PluginDeviceInput::Host(&seed);
            for (inputs, expected) in [
                (vec![resident(), host()], 44_u32),
                (vec![host(), resident()], 8),
            ] {
                let outputs = mixed.run(inputs, None).unwrap();
                let [PluginDeviceOutput::Host(bytes)] = outputs.as_slice() else {
                    panic!("expected one completed Host output");
                };
                assert_eq!(bytes, &expected.to_ne_bytes());
            }
            assert_eq!(UPLOADS.load(Relaxed), uploads + 2);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 2);
            assert_eq!(COMPUTES.load(Relaxed), computes + 2);
        }
        let dispositions = [
            PluginOutputDisposition::Resident,
            PluginOutputDisposition::Host,
        ];
        let flushes = FLUSHES.load(std::sync::atomic::Ordering::Relaxed);
        let copies = SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed);
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        let mixed_plan = multi.prepare_device_invocation(&dispositions).unwrap();
        let mixed = mixed_plan
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .unwrap();
        let [
            PluginDeviceOutput::Resident(retained),
            PluginDeviceOutput::Host(logits),
        ] = mixed.as_slice()
        else {
            panic!("mixed outputs must follow the compiled port order");
        };
        assert_eq!(logits, &18_u32.to_ne_bytes());
        assert_eq!(
            FLUSHES.load(std::sync::atomic::Ordering::Relaxed),
            flushes + 1
        );
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            copies + 1
        );
        let next = mixed_plan
            .run(vec![PluginDeviceInput::Resident(retained)], None)
            .unwrap();
        assert!(
            matches!(&next[1], PluginDeviceOutput::Host(bytes) if bytes == &19_u32.to_ne_bytes())
        );
        assert_eq!(
            UPLOADS.load(std::sync::atomic::Ordering::Relaxed),
            uploads + 1
        );
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            copies + 2
        );
        let copies = SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed);
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(invocation.upload_input(1, &seed, None).is_err());
        assert!(invocation.upload_input(0, &seed[..3], None).is_err());
        assert!(
            invocation
                .upload_retained_input(0, seed[..3].to_vec().into(), None)
                .is_err()
        );
        #[repr(align(4))]
        struct Unaligned([u8; 5]);
        impl AsRef<[u8]> for Unaligned {
            fn as_ref(&self) -> &[u8] {
                &self.0[1..]
            }
        }
        let odd = crate::HostOutputBytes::retain(Unaligned([0; 5]));
        let error = invocation
            .upload_retained_input(0, odd, None)
            .err()
            .unwrap();
        assert!(error.to_string().contains("alignment"), "{error}");
        assert!(
            invocation
                .upload_input_with(1, None, DeviceInputSeed::Zeroed, |_| unreachable!())
                .is_err()
        );
        assert!(
            invocation
                .upload_input_with(0, None, DeviceInputSeed::Zeroed, |bytes| {
                    assert_eq!(bytes, &[0; 4]);
                    bytes[0] = 42;
                    Err(kernel_error("injected Host fill failure"))
                })
                .is_err()
        );
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            copies
        );
        let prepared = invocation
            .upload_input_with(0, None, DeviceInputSeed::Zeroed, |bytes| {
                assert_eq!(bytes, &[0; 4]);
                bytes.copy_from_slice(&seed);
                Ok(())
            })
            .unwrap();
        for _ in 0..2 {
            let result = run_single(PluginDeviceInput::Resident(&prepared)).unwrap();
            let HostOrtValueStorage::Resident(buffer) = &result.0.storage else {
                unreachable!()
            };
            assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 8);
        }
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            copies + 1,
        );
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
        assert!(
            other
                .prepare_device_invocation(&resident_only[..1])
                .unwrap()
                .run(vec![PluginDeviceInput::Resident(&prepared)], None)
                .is_err()
        );
        {
            use std::sync::atomic::Ordering::Relaxed;
            let token_of = |value: &PluginDeviceTensor| match &value.0.storage {
                HostOrtValueStorage::Resident(buffer) => buffer.token,
                _ => panic!("expected resident Device backing"),
            };
            let input_token = token_of(&prepared);
            let stream = invocation.open_device_stream().unwrap();
            let provider = staging_provider();
            let before = (
                SYNCHRONOUS_COPIES.load(Relaxed),
                STAGING_ALLOCS.with(Cell::get),
            );
            for (bytes, destination_bytes) in [(0, 8), (3, 8), (8, 8), (4, 2), (4, 7)] {
                let error = stream
                    .reserve_readback_in(
                        &prepared,
                        &provider,
                        Some(ReadbackPrefix {
                            bytes,
                            destination_bytes,
                        }),
                    )
                    .err()
                    .unwrap();
                assert!(error.to_string().contains("prefix"), "{error}");
            }
            assert_eq!(
                before,
                (
                    SYNCHRONOUS_COPIES.load(Relaxed),
                    STAGING_ALLOCS.with(Cell::get)
                )
            );
            let read = stream
                .reserve_readback_in(
                    &prepared,
                    &provider,
                    Some(ReadbackPrefix {
                        bytes: 4,
                        destination_bytes: 16,
                    }),
                )
                .unwrap();
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), before.0);
            let (expanded, counters) = PluginDeviceIo::measure(|| read().unwrap());
            assert_eq!(counters.readback.bytes, 4);
            assert_eq!(counters.readback.calls, 1);
            assert_eq!(counters.flush.calls, 0);
            assert_eq!(&expanded[..4], &seed);
            assert_eq!(&expanded[4..], &[0; 12]);
            let address = expanded.as_ptr();
            let (allocator, buffer) = expanded.into_parts();
            assert!(Arc::ptr_eq(&allocator, &provider));
            assert_eq!(address, buffer.as_ptr().cast::<u8>());
            assert_eq!(buffer.len(), 16);
            allocator.deallocate(buffer).unwrap();
            let foreign = other
                .prepare_device_invocation(&resident_only[..1])
                .unwrap()
                .open_device_stream()
                .unwrap();
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            let staged = invocation
                .stage_input(0, None, DeviceInputSeed::Zeroed, None)
                .unwrap();
            let mut destination = Some(stream.allocate(4).unwrap());
            let reason = staged
                .upload(Some(&foreign), &mut destination)
                .err()
                .unwrap();
            assert!(
                reason.to_string().contains("different Device runtime"),
                "{reason}"
            );
            assert!(destination.is_some());
            let mut wrong = Some(foreign.allocate(4).unwrap());
            let staged = invocation
                .stage_input(0, None, DeviceInputSeed::Zeroed, None)
                .unwrap();
            let reason = staged.upload(Some(&stream), &mut wrong).err().unwrap();
            assert!(
                reason.to_string().contains("registered device allocator"),
                "{reason}"
            );
            assert!(wrong.is_some());
            drop(wrong);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
            let staging = STAGING_ALLOCS.with(Cell::get);
            for bytes in [0, 3, 8, usize::MAX] {
                let error = invocation
                    .upload_input_with(
                        0,
                        None,
                        DeviceInputSeed::Readback(&stream, &prepared, bytes),
                        |_| unreachable!(),
                    )
                    .err()
                    .unwrap();
                assert!(error.to_string().contains("prefix"), "{error}");
            }
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
            let seeded = invocation
                .upload_input_with(
                    0,
                    None,
                    DeviceInputSeed::Readback(&stream, &prepared, prepared.byte_len()),
                    |out| {
                        stream.ensure_idle()?;
                        assert_eq!(out, seed);
                        out.copy_from_slice(&42_u32.to_ne_bytes());
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 2);
            assert_eq!(stream.readback(&seeded).unwrap(), 42_u32.to_ne_bytes());
            drop(seeded);
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            assert!(
                invocation
                    .upload_input_with(
                        0,
                        None,
                        DeviceInputSeed::Readback(&stream, &prepared, prepared.byte_len()),
                        |_| { Err(kernel_error("injected fill failure after readback")) }
                    )
                    .is_err()
            );
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 1);
            stream.ensure_idle().unwrap();
            // Repacking is outside the stream transaction. A rejected fill
            // must not reach the second callback or issue an upload.
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            let err = invocation
                .upload_input_with(
                    0,
                    None,
                    DeviceInputSeed::Repack {
                        stream: &stream,
                        tensor: &prepared,
                        bytes: prepared.byte_len(),
                        repack: &mut |data| {
                            stream.ensure_idle()?;
                            assert_eq!(data, seed);
                            Err(kernel_error("repack rejected"))
                        },
                    },
                    |_| unreachable!(),
                )
                .err()
                .unwrap();
            assert!(err.to_string().contains("repack rejected"), "{err}");
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 1);
            stream.ensure_idle().unwrap();
            // An explicit migration buffer must not become the stream's
            // idle workspace. A normal borrowed refill then caches its own.
            let error = invocation
                .stage_input(0, None, DeviceInputSeed::Host(&[1]), None)
                .err()
                .unwrap();
            assert!(
                error.to_string().contains("expected 4 native-endian bytes"),
                "{error}"
            );
            let workspace = invocation.reserve_input_workspace(32).unwrap();
            let mut staged = invocation
                .stage_input(0, None, DeviceInputSeed::Zeroed, Some(workspace))
                .unwrap();
            assert_eq!(staged.bytes_mut(), &[0; 4]);
            let address = staged.bytes_mut().as_ptr();
            staged.bytes_mut().copy_from_slice(&seed);
            let staging = STAGING_ALLOCS.with(Cell::get);
            let token = destination.as_ref().unwrap().0.token;
            let (uploaded, workspace) = staged
                .upload_reusing(Some(&stream), &mut destination)
                .unwrap();
            let mut next = invocation
                .stage_input(0, None, DeviceInputSeed::Zeroed, Some(workspace))
                .unwrap();
            assert_eq!(next.bytes_mut().as_ptr(), address);
            assert_eq!(next.bytes_mut(), &[0; 4]);
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging);
            drop(next);
            assert!(destination.is_none());
            assert_eq!(token_of(&uploaded), token);
            drop(uploaded);
            let resident = invocation.resolve_resident(None).unwrap();
            for _ in 0..2 {
                drop(resident.upload_input(&stream, 0, &seed, &mut None).unwrap());
                assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
            }
            let output = stream.allocate(4).unwrap();
            let output_token = output.0.token;
            let mut reader = resident
                .prepare_dispatch(
                    &stream,
                    [Ok(&prepared)],
                    &mut vec![output],
                    &mut vec![stream.allocate(4).unwrap()],
                )
                .unwrap();
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let prepared = prepared.try_into_allocation().err().unwrap();
            let pending = reader.enqueue().unwrap();
            let prepared = prepared.try_into_allocation().err().unwrap();
            assert_eq!(token_of(&prepared), input_token);
            let mut completed = pending.finish_with_scratch().unwrap();
            let mut input_loan = prepared.try_into_allocation().ok();
            let error = other
                .prepare_device_invocation(&resident_only[..1])
                .unwrap()
                .upload_input_into(0, &seed, &mut input_loan, None)
                .err()
                .unwrap();
            assert!(error.to_string().contains("registered device allocator"));
            assert_eq!(input_loan.as_ref().unwrap().0.token, input_token);
            let input = invocation
                .upload_input_into(0, &11_u32.to_ne_bytes(), &mut input_loan, None)
                .unwrap();
            assert!(input_loan.is_none());
            assert_eq!(token_of(&input), input_token);
            let output = completed
                .outputs
                .pop()
                .unwrap()
                .try_into_allocation()
                .ok()
                .unwrap();
            let mut result = resident
                .prepare_dispatch(
                    &stream,
                    [Ok(&input)],
                    &mut vec![output],
                    &mut completed.scratch,
                )
                .unwrap()
                .enqueue()
                .unwrap()
                .finish()
                .unwrap();
            let result = result.pop().unwrap();
            assert_eq!(token_of(&result), output_token);
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            let staging = STAGING_ALLOCS.with(Cell::get);
            let word = stream
                .with_readback(&result, |bytes| {
                    u32::from_ne_bytes(bytes.try_into().unwrap())
                })
                .unwrap();
            assert_eq!(word, 12);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 1);
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging);
            // A nested read cannot borrow the outer callback's workspace.
            stream
                .with_readback(&result, |outer| {
                    stream
                        .with_readback(&input, |inner| {
                            assert_eq!(inner, 11_u32.to_ne_bytes());
                            assert_eq!(outer, 12_u32.to_ne_bytes());
                        })
                        .unwrap();
                })
                .unwrap();
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
            stream
                .with_readback(&result, |bytes| assert_eq!(bytes, 12_u32.to_ne_bytes()))
                .unwrap();
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
            assert_eq!(stream.readback(&result).unwrap(), 12_u32.to_ne_bytes());
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            let prepare = |stream: &PluginDeviceStream, input, scratch_bytes| {
                resident
                    .prepare_dispatch(
                        stream,
                        [Ok(input)],
                        &mut vec![stream.allocate(4).unwrap()],
                        &mut vec![stream.allocate(scratch_bytes).unwrap()],
                    )
                    .unwrap()
            };
            let alternate_stream = invocation.open_device_stream().unwrap();
            let mut calls = [
                prepare(&stream, &first, 4),
                prepare(&alternate_stream, &input, 4),
            ];
            let flushes = FLUSHES.load(Relaxed);
            let computes = COMPUTES.load(Relaxed);
            // SAFETY: the mock records all deferred work on the supplied stream.
            let error = unsafe { stream.run_dispatches(&mut calls) }.err().unwrap();
            assert!(error.to_string().contains("call 1 uses a different stream"));
            assert_eq!(FLUSHES.load(Relaxed), flushes);
            assert_eq!(COMPUTES.load(Relaxed), computes);
            // Both preparations survive the preflight failure.
            let [mut left, mut right] = calls;
            left.enqueue().unwrap().finish().unwrap();
            right.enqueue().unwrap().finish().unwrap();

            let mut calls = [prepare(&stream, &first, 4), prepare(&stream, &input, 4)];
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            let flushes = FLUSHES.load(Relaxed);
            let computes = COMPUTES.load(Relaxed);
            let error = stream.run_certified_dispatches(&mut calls).err().unwrap();
            assert!(error.to_string().contains("call 0 does not certify"));
            assert_eq!(COMPUTES.load(Relaxed), computes);
            assert_eq!(FLUSHES.load(Relaxed), flushes);
            // SAFETY: the mock records all deferred work on the supplied stream.
            let mut completed = unsafe { stream.run_dispatches(&mut calls) }
                .unwrap()
                .into_iter();
            for expected in [44_u32, 12] {
                let result = completed.next().unwrap();
                let token = token_of(&result.outputs[0]);
                // SAFETY: the mock token owns one initialized Host u32 after
                // the stream fence. Production Device pointers are opaque.
                assert_eq!(unsafe { *token.cast::<u32>() }, expected);
                assert_eq!(result.scratch.len(), 1);
            }
            assert!(completed.next().is_none());
            assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);

            let prepare_consumer = |invocation: &super::super::PreparedDeviceInvocation| {
                invocation
                    .resolve_resident(None)
                    .unwrap()
                    .prepare_dispatch(
                        &stream,
                        [DeviceDispatchInput::EarlierOutput { call: 0, output: 0 }].map(Ok),
                        &mut vec![stream.allocate(4).unwrap()],
                        &mut vec![stream.allocate(4).unwrap()],
                    )
                    .unwrap()
            };
            let mut consumer = prepare_consumer(&invocation);
            let error = consumer.enqueue().err().unwrap();
            assert!(error.to_string().contains("submit it with its producer"));
            let mut linked = [consumer, prepare(&stream, &first, 4)];
            let computes = COMPUTES.load(Relaxed);
            let flushes = FLUSHES.load(Relaxed);
            // SAFETY: the mock defers reading inputs and writing outputs until
            // Flush, where it executes the queued work in submission order.
            let error = unsafe { stream.run_dispatches(&mut linked) }.err().unwrap();
            assert!(
                error
                    .to_string()
                    .contains("select a strictly earlier producer")
            );
            assert_eq!(COMPUTES.load(Relaxed), computes);
            assert_eq!(FLUSHES.load(Relaxed), flushes);

            linked.swap(0, 1);
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            // SAFETY: the mock executes all queued reads and writes in order
            // at Flush, including the consumer's read of the producer output.
            let mut results = unsafe { stream.run_dispatches(&mut linked) }.unwrap();
            assert_eq!(results.len(), 2);
            for (result, expected) in results.iter().zip([44_u32, 45]) {
                // SAFETY: the mock token owns one initialized Host u32 after Flush.
                assert_eq!(
                    unsafe { *token_of(&result.outputs[0]).cast::<u32>() },
                    expected
                );
            }
            assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
            let producer = results[0].outputs.pop().unwrap();
            let token = token_of(&producer);
            let reclaimed = producer
                .try_into_allocation()
                .unwrap_or_else(|_| panic!("the fence released the consumer's read-only loan"));
            assert_eq!(reclaimed.0.token, token);

            let mut different = shared(owner.clone(), 0);
            let super::super::CompiledPorts::Device(DeviceGeometry::Static(partition)) =
                &mut Arc::get_mut(&mut different).unwrap().ports
            else {
                panic!("expected a static mock partition");
            };
            partition.inputs[0].dtype = DataType::Int32;
            let different = super::super::PluginCompiledKernel { shared: different }
                .prepare_device_invocation(&resident_only[..1])
                .unwrap();
            let mut linked = [prepare(&stream, &first, 4), prepare_consumer(&different)];
            let computes = COMPUTES.load(Relaxed);
            let flushes = FLUSHES.load(Relaxed);
            // SAFETY: the mock executes deferred work in stream submission order.
            let error = unsafe { stream.run_dispatches(&mut linked) }.err().unwrap();
            assert!(error.to_string().contains("call 1 input 0 expects Int32"));
            assert_eq!(COMPUTES.load(Relaxed), computes);
            assert_eq!(FLUSHES.load(Relaxed), flushes);

            let incomplete = super::super::PluginCompiledKernel {
                shared: shared(owner.clone(), 2),
            }
            .prepare_device_invocation(&resident_only)
            .unwrap()
            .resolve_resident(None)
            .unwrap()
            .prepare_dispatch(
                &stream,
                [Ok(&first)],
                &mut vec![stream.allocate(4).unwrap(), stream.allocate(4).unwrap()],
                &mut vec![stream.allocate(4).unwrap()],
            )
            .unwrap();
            let mut linked = [incomplete, prepare_consumer(&invocation)];
            let computes = COMPUTES.load(Relaxed);
            let flushes = FLUSHES.load(Relaxed);
            // SAFETY: the mock executes deferred work in stream submission order.
            let error = unsafe { stream.run_dispatches(&mut linked) }.err().unwrap();
            assert!(error.to_string().contains("did not acquire output 1"));
            assert_eq!(COMPUTES.load(Relaxed), computes + 1);
            assert_eq!(FLUSHES.load(Relaxed), flushes + 1);

            let mut calls = [
                prepare(&stream, &first, 4),
                prepare(&stream, &input, 3),
                prepare(&stream, &first, 4),
            ];
            let computes = COMPUTES.load(Relaxed);
            let flushes = FLUSHES.load(Relaxed);
            let published = kernel.shared.calls.load(Relaxed);
            // SAFETY: the mock records all deferred work on the supplied stream.
            let error = unsafe { stream.run_dispatches(&mut calls) }.err().unwrap();
            let error = error.to_string();
            assert!(error.contains("sequence call 1 failed"));
            assert!(error.contains("needs 4 bytes but has 3"));
            assert_eq!(COMPUTES.load(Relaxed), computes + 2);
            assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
            assert_eq!(kernel.shared.calls.load(Relaxed), published);
            assert_eq!(
                *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
                DeviceTransaction::Idle
            );
        }
        {
            use std::sync::atomic::Ordering::Relaxed;
            let image = super::super::code::NativeCodeImage::current_process_with_extensions(
                super::super::extensions::ResolvedPluginExtensions {
                    capabilities: super::super::extensions::CAP_ORDERED_DEVICE_COMPUTE_V1
                        | super::super::extensions::CAP_DEVICE_QUEUE_EDGE_V1,
                    ordered_device_compute: Some(certify_mock_compute),
                    device_queue_edge: Some(certify_edge),
                    ..Default::default()
                },
            );
            let new_invocation = |factory, ep| {
                let mut certified = runtime(factory, ep, boundary());
                certified.lib = image.clone();
                super::super::PluginCompiledKernel {
                    shared: shared(Arc::new(certified), 6),
                }
                .prepare_device_invocation(&resident_only[..1])
                .unwrap()
            };
            let invocation = new_invocation(&mut factory, &mut ep);
            let stream = invocation.open_device_stream().unwrap();
            assert!(!invocation.supports_ordered_dispatch_on(&stream));
            let resolved = invocation.resolve_resident(None).unwrap();
            let transfers = TRANSFERS_CREATED.with(Cell::get);
            let allocators = ALLOCATORS_CREATED.with(Cell::get);
            let staging = STAGING_ALLOCS.with(Cell::get);
            let first = resolved
                .upload_input(&stream, 0, &5_u32.to_ne_bytes(), &mut None)
                .unwrap();
            let seed_source = REFILL_SOURCE.with(Cell::get);
            // Retained uploads use the original bytes and leave the
            // borrowed-input staging buffer available for the next seed.
            #[repr(C, align(4))]
            struct Seed([u8; 4], Arc<()>);
            impl AsRef<[u8]> for Seed {
                fn as_ref(&self) -> &[u8] {
                    &self.0
                }
            }
            let owner = Arc::new(());
            let mut destination = None;
            for value in [11_u32, 13] {
                let bytes =
                    crate::HostOutputBytes::retain(Seed(value.to_ne_bytes(), owner.clone()));
                let ptr = bytes.as_ptr().addr();
                let uploaded = resolved
                    .upload_retained_input(&stream, 0, bytes, &mut destination)
                    .unwrap();
                assert!(destination.is_none());
                assert_eq!(REFILL_SOURCE.with(Cell::get), ptr);
                assert_eq!(Arc::strong_count(&owner), 1);
                assert_eq!(uploaded.byte_len(), 4);
                destination = Some(uploaded.try_into_allocation().ok().unwrap());
            }
            drop(destination);
            let mut loan = Some(first.try_into_allocation().ok().unwrap());
            let seed = resolved
                .upload_input(&stream, 0, &7_u32.to_ne_bytes(), &mut loan)
                .unwrap();
            assert!(loan.is_none());
            assert_eq!(REFILL_SOURCE.with(Cell::get), seed_source);
            assert_eq!(ALLOCATORS_CREATED.with(Cell::get) - allocators, 0);
            assert_eq!(TRANSFERS_CREATED.with(Cell::get), transfers + 1);
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
            let prepare = |seed: &PluginDeviceTensor, mut scratch| {
                resolved
                    .prepare_dispatch(
                        &stream,
                        [Ok(seed)],
                        &mut vec![stream.allocate(4).unwrap()],
                        &mut scratch,
                    )
                    .unwrap()
            };
            let mut calls = [
                prepare(&seed, vec![]),
                resolved
                    .prepare_dispatch(
                        &stream,
                        [DeviceDispatchInput::EarlierOutput { call: 0, output: 0 }].map(Ok),
                        &mut vec![stream.allocate(4).unwrap()],
                        &mut vec![],
                    )
                    .unwrap(),
                prepare(&seed, vec![]),
            ];
            let rejected = stream.prepare_fixed_sequence(&mut calls).err().unwrap();
            assert!(rejected.to_string().contains("does not certify"));
            let mut single = prepare(&seed, vec![]);
            let before = (COMPUTES.load(Relaxed), FLUSHES.load(Relaxed));
            let rejected = stream
                .run_certified_dispatch_during(&mut single, || panic!("not admitted"))
                .err()
                .unwrap();
            assert!(rejected.to_string().contains("does not certify"));
            assert_eq!((COMPUTES.load(Relaxed), FLUSHES.load(Relaxed)), before);
            CERTIFIED_STREAM.with(|expected| expected.set(LAST_STREAM.with(Cell::get)));
            {
                let linked = |call| {
                    resolved
                        .prepare_dispatch(
                            &stream,
                            [DeviceDispatchInput::EarlierOutput { call, output: 0 }].map(Ok),
                            &mut vec![stream.allocate(4).unwrap()],
                            &mut vec![],
                        )
                        .unwrap()
                };
                let computes = COMPUTES.load(Relaxed);
                let flushes = FLUSHES.load(Relaxed);
                let rejected = stream
                    .run_certified_dispatch_during(&mut calls[1], || panic!("unbound predecessor"))
                    .err()
                    .unwrap();
                assert!(rejected.to_string().contains("strictly earlier producer"));
                let mut invalid = [prepare(&seed, vec![]), linked(0), linked(2)];
                let error = stream.run_certified_dispatches(&mut invalid).err().unwrap();
                assert!(error.to_string().contains("strictly earlier producer"));
                assert_eq!(COMPUTES.load(Relaxed), computes);
                assert_eq!(FLUSHES.load(Relaxed), flushes);

                let completed_calls = || invocation.kernel().shared.calls.load(Relaxed);
                let before = completed_calls();
                // Fan out the first output to a non-adjacent consumer.
                let mut sequence = [prepare(&seed, vec![]), linked(0), linked(1), linked(0)];
                let allocations = DEVICE_ALLOCS.load(Relaxed);
                let copies = SYNCHRONOUS_COPIES.load(Relaxed);
                let mut ran = false;
                let completed = stream
                    .run_certified_dispatches_during(&mut sequence, || {
                        assert_eq!(completed_calls(), before);
                        assert_eq!(COMPUTES.load(Relaxed), computes + 4);
                        assert_eq!(FLUSHES.load(Relaxed), flushes);
                        assert!(
                            stream
                                .allocate(4)
                                .err()
                                .unwrap()
                                .to_string()
                                .contains("PendingDispatch")
                        );
                        ran = true;
                    })
                    .unwrap();
                assert!(ran);
                assert_eq!(COMPUTES.load(Relaxed), computes + 4);
                assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
                assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
                assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
                assert_eq!(completed_calls(), before + 4);
                assert_eq!(completed.len(), 4);
                for (call, expected) in completed.iter().zip([8_u32, 9, 10, 9]) {
                    assert_eq!(
                        stream.readback(&call.outputs[0]).unwrap(),
                        expected.to_ne_bytes()
                    );
                }

                let flushes = FLUSHES.load(Relaxed);
                let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut calls = [prepare(&seed, vec![])];
                    let _ = stream
                        .run_certified_dispatches_during(&mut calls, || panic!("Host unwind"));
                }));
                assert!(unwind.is_err());
                assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
                assert_eq!(completed_calls(), before + 4, "unwind must not publish");
                // Admission failures preserved both the singleton and the
                // forwarded input used in the fixed sequence below.
                let mut ran = false;
                let result = stream
                    .run_certified_dispatch_during(&mut single, || {
                        ran = true;
                        assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
                    })
                    .unwrap();
                assert!(ran);
                assert_eq!(FLUSHES.load(Relaxed), flushes + 2);
                assert_eq!(
                    stream.readback(&result.outputs[0]).unwrap(),
                    8_u32.to_ne_bytes()
                );
                assert_eq!(completed_calls(), before + 5);
                let rejected = stream
                    .run_certified_dispatch_during(&mut single, || panic!("duplicate Compute"))
                    .err()
                    .unwrap();
                assert!(rejected.to_string().contains("already enqueued"));
            }
            let mut scratch_bound = [prepare(&seed, vec![stream.allocate(4).unwrap()])];
            let rejected = stream
                .prepare_fixed_sequence(&mut scratch_bound)
                .err()
                .unwrap();
            assert!(rejected.to_string().contains("no scratch loans"));
            let mut fixed = stream.prepare_fixed_sequence(&mut calls).unwrap();
            assert!(
                fixed
                    .with_readback(1, 0, |_| panic!("unpublished output"))
                    .is_err()
            );
            let computes = COMPUTES.load(Relaxed);
            let flushes = FLUSHES.load(Relaxed);
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let releases = STATE_RELEASES.load(Relaxed);
            // The image certifies ordered Compute but has no graph API.
            // A decline must publish the warmup without a second submission.
            let mut recording = FixedRecording::Initial;
            fixed
                .run_with_recording_during(&mut recording, || {
                    panic!("declined capture has no replay")
                })
                .unwrap();
            assert_eq!(recording, FixedRecording::Attempted);
            assert!(!fixed.is_captured());
            assert_eq!(fixed.readback(2, 0).unwrap(), 8_u32.to_ne_bytes());
            assert_eq!(COMPUTES.load(Relaxed), computes + 3);
            assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            for turn in 0..2 {
                let mut ran = false;
                fixed
                    .run_during(|| {
                        assert_eq!(FLUSHES.load(Relaxed), flushes + 1 + turn);
                        ran = true;
                    })
                    .unwrap();
                assert!(ran);
                assert_eq!(fixed.readback(0, 0).unwrap(), 8_u32.to_ne_bytes());
                let staging = STAGING_ALLOCS.with(Cell::get);
                let word = fixed
                    .with_readback(1, 0, |bytes| u32::from_ne_bytes(bytes.try_into().unwrap()))
                    .unwrap();
                assert_eq!(word, 9);
                assert_eq!(STAGING_ALLOCS.with(Cell::get), staging);
            }
            assert_eq!(COMPUTES.load(Relaxed), computes + 9);
            assert_eq!(FLUSHES.load(Relaxed), flushes + 3);
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            assert_eq!(STATE_RELEASES.load(Relaxed), releases);
            let pending = scratch_bound[0].enqueue().unwrap();
            let mut retry = FixedRecording::Recapture;
            let busy = fixed
                .run_with_recording_during(&mut retry, || unreachable!())
                .unwrap_err();
            assert!(busy.to_string().contains("PendingDispatch"));
            assert_eq!(retry, FixedRecording::Recapture);
            assert!(!fixed.retire_capture().unwrap());
            pending.finish().unwrap();
            assert_eq!(fixed.readback(1, 0).unwrap(), 9_u32.to_ne_bytes());

            let snapshot = fixed.readback(2, 0).unwrap();
            let changed = 11_u32.to_ne_bytes();
            let error = fixed.refill_input(1, 0, &changed).unwrap_err();
            assert!(error.to_string().contains("is forwarded"));
            let error = fixed.refill_input(0, 0, &changed).unwrap_err();
            assert!(error.to_string().contains("still owned outside"));
            let other_reader = prepare(&seed, vec![]);
            let HostOrtValueStorage::Resident(buffer) = &seed.0.storage else {
                panic!("expected resident input backing");
            };
            let input_address = buffer.token.addr();
            drop(seed);
            let error = fixed.refill_input(0, 0, &changed).unwrap_err();
            assert!(error.to_string().contains("still owned outside"));
            drop(other_reader);
            let invalid = fixed.refill_input(0, 0, &changed[..2]).unwrap_err();
            assert!(invalid.to_string().contains("requires 4 nonempty"));
            assert_eq!(fixed.readback(2, 0).unwrap(), snapshot);
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            let transfers = TRANSFERS_CREATED.with(Cell::get);
            let staging = STAGING_ALLOCS.with(Cell::get);
            fixed.refill_input(0, 0, &13_u32.to_ne_bytes()).unwrap();
            let source = REFILL_SOURCE.with(Cell::get);
            assert_eq!(source, seed_source);
            fixed.run().unwrap();
            // A later refill must use the same workspace and the new bytes.
            fixed.refill_input(0, 0, &changed).unwrap();
            assert_eq!(REFILL_SOURCE.with(Cell::get), source);
            assert_eq!(TRANSFERS_CREATED.with(Cell::get), transfers);
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 2);
            assert_eq!(LAST_SYNC_DESTINATION.with(Cell::get), input_address);
            assert!(fixed.readback(2, 0).is_err());
            fixed.run().unwrap();
            assert_eq!(fixed.readback(0, 0).unwrap(), 12_u32.to_ne_bytes());
            assert_eq!(fixed.readback(1, 0).unwrap(), 13_u32.to_ne_bytes());
            assert_eq!(fixed.readback(2, 0).unwrap(), 12_u32.to_ne_bytes());
            // These three readbacks reuse the checked reverse transfer while
            // still returning independently owned snapshots.
            assert_eq!(TRANSFERS_CREATED.with(Cell::get), transfers);
            assert_eq!(snapshot, 8_u32.to_ne_bytes());
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            let releases = STATE_RELEASES.load(Relaxed);
            drop(fixed);
            assert_eq!(STATE_RELEASES.load(Relaxed), releases + 3);

            let seed = invocation.upload_input(0, &changed, None).unwrap();
            let mut failed = stream
                .prepare_fixed_sequence(&mut [prepare(&seed, vec![])])
                .unwrap();
            let mut warmed = stream
                .prepare_fixed_sequence(&mut [prepare(&seed, vec![])])
                .unwrap();
            warmed.run().unwrap();
            let releases = STATE_RELEASES.load(Relaxed);
            let frees = DEVICE_FREES.load(Relaxed);
            FAIL_FLUSH.store(true, Relaxed);
            let error = failed.run().unwrap_err();
            FAIL_FLUSH.store(false, Relaxed);
            assert!(error.to_string().contains("quarantined"));
            assert!(failed.readback(0, 0).is_err());
            for error in [
                warmed.capture().unwrap_err(),
                warmed.retire_capture().unwrap_err(),
            ] {
                assert!(error.to_string().contains("Quarantined"), "{error}");
            }
            assert!(
                failed
                    .run()
                    .unwrap_err()
                    .to_string()
                    .contains("no longer owns")
            );
            assert_eq!(STATE_RELEASES.load(Relaxed), releases);
            assert_eq!(DEVICE_FREES.load(Relaxed), frees);

            let next_invocation = new_invocation(&mut factory, &mut ep);
            let next_stream = next_invocation.open_device_stream().unwrap();
            CERTIFIED_STREAM.with(|expected| expected.set(LAST_STREAM.with(Cell::get)));
            let error = resolved
                .upload_input(&next_stream, 0, &changed, &mut None)
                .err()
                .unwrap();
            assert!(
                error.to_string().contains("different Device runtime"),
                "{error}"
            );
            let bytes = crate::HostOutputBytes::retain(Seed(changed, owner.clone()));
            let error = resolved
                .upload_retained_input(&next_stream, 0, bytes, &mut None)
                .err()
                .unwrap();
            assert!(
                error.to_string().contains("different Device runtime"),
                "{error}"
            );
            assert_eq!(Arc::strong_count(&owner), 1);
            let next_seed = next_invocation.upload_input(0, &changed, None).unwrap();
            let next_call = next_invocation
                .resolve_resident(None)
                .unwrap()
                .prepare_dispatch(
                    &next_stream,
                    [Ok(&next_seed)],
                    &mut vec![next_stream.allocate(4).unwrap()],
                    &mut vec![],
                )
                .unwrap();
            let mut failed_refill = next_stream
                .prepare_fixed_sequence(&mut [next_call])
                .unwrap();
            drop(next_seed);
            failed_refill.refill_input(0, 0, &changed).unwrap();
            let transfers = TRANSFERS_CREATED.with(Cell::get);
            let releases = STATE_RELEASES.load(Relaxed);
            let frees = DEVICE_FREES.load(Relaxed);
            FAIL_READBACK.store(true, Relaxed);
            let error = failed_refill.refill_input(0, 0, &changed).unwrap_err();
            FAIL_READBACK.store(false, Relaxed);
            assert!(error.to_string().contains("quarantined"));
            assert_eq!(TRANSFERS_CREATED.with(Cell::get), transfers);
            assert!(failed_refill.readback(0, 0).is_err());
            assert!(
                failed_refill
                    .run()
                    .unwrap_err()
                    .to_string()
                    .contains("no longer owns")
            );
            assert_eq!(STATE_RELEASES.load(Relaxed), releases);
            assert_eq!(DEVICE_FREES.load(Relaxed), frees);
            // Every queue transition must be authorized, even when returning
            // to the original queue. Check failure before and after enqueue.
            for fault in [
                QueueFault::Decline,
                QueueFault::Incomplete,
                QueueFault::Activate,
                QueueFault::Wait,
                QueueFault::None,
                QueueFault::Fence,
            ] {
                let invocation = new_invocation(&mut factory, &mut ep);
                let a = invocation.open_device_stream().unwrap();
                CERTIFIED_STREAM.set(LAST_STREAM.get());
                let b = invocation.open_device_stream().unwrap();
                OTHER_QUEUE.set(LAST_STREAM.get());
                let seed = invocation
                    .upload_input(0, &7u32.to_ne_bytes(), None)
                    .unwrap();
                let prepare = |stream: &PluginDeviceStream, input| {
                    invocation
                        .resolve_resident(None)
                        .unwrap()
                        .prepare_dispatch(
                            stream,
                            [Ok(input)],
                            &mut vec![stream.allocate(4).unwrap()],
                            &mut vec![],
                        )
                        .unwrap()
                };
                let prepare_sequence = || {
                    [
                        prepare(&a, DeviceDispatchInput::Resident(&seed)),
                        prepare(
                            &b,
                            DeviceDispatchInput::EarlierOutput { call: 0, output: 0 },
                        ),
                        prepare(
                            &a,
                            DeviceDispatchInput::EarlierOutput { call: 1, output: 0 },
                        ),
                    ]
                };
                let mut sequence = prepare_sequence();
                // No implicit stream switch, even for a certified pair.
                assert!(b.prepare_fixed_sequence(&mut sequence).is_err());
                if matches!(fault, QueueFault::Decline | QueueFault::Incomplete) {
                    QUEUE_FAULT.set(fault);
                    assert!(a.prepare_fixed_sequence(&mut sequence).is_err());
                    assert_eq!(NOTIFICATIONS.get(), 0);
                    QUEUE_FAULT.set(QueueFault::None);
                }
                if fault == QueueFault::None {
                    let mut fixed = a.prepare_fixed_sequence(&mut prepare_sequence()).unwrap();
                    let completed_calls = || invocation.kernel().shared.calls.load(Relaxed);
                    let before = completed_calls();
                    let storage = fixed.notification_storage();
                    let allocations = DEVICE_ALLOCS.load(Relaxed);
                    let flushes = FLUSHES.load(Relaxed);
                    WAITS.set(0);
                    let mut recording = FixedRecording::Initial;
                    fixed
                        .run_with_recording_during(&mut recording, || panic!("multi-queue replay"))
                        .unwrap();
                    assert_eq!(recording, FixedRecording::Attempted);
                    assert!(!fixed.is_captured());
                    assert_eq!(fixed.readback(2, 0).unwrap(), 10u32.to_ne_bytes());
                    assert_eq!(NOTIFICATIONS.get(), 0);
                    assert_eq!(WAITS.get(), 2);
                    assert_eq!(FLUSHES.load(Relaxed), flushes + 2);
                    assert_eq!(fixed.notification_storage(), storage);
                    // Fail the return edge while renewing notifications.
                    // No work may be issued and the bindings remain reusable.
                    let computes = COMPUTES.load(Relaxed);
                    QUEUE_FAULT.set(QueueFault::Incomplete);
                    let error = fixed.run().unwrap_err().to_string();
                    QUEUE_FAULT.set(QueueFault::None);
                    assert!(error.contains("WaitOnDevice"), "{error}");
                    assert_eq!(COMPUTES.load(Relaxed), computes);
                    assert_eq!(NOTIFICATIONS.get(), 0);
                    assert_eq!(fixed.notification_storage(), storage);
                    assert_eq!(fixed.readback(2, 0).unwrap(), 10u32.to_ne_bytes());

                    fixed
                        .run_during(|| {
                            assert_eq!(NOTIFICATIONS.get(), 2);
                            assert_eq!(completed_calls(), before + 3);
                            assert_eq!(WAITS.get(), 4);
                            assert_eq!(FLUSHES.load(Relaxed), flushes + 2);
                        })
                        .unwrap();
                    assert_eq!(fixed.readback(2, 0).unwrap(), 10u32.to_ne_bytes());
                    assert_eq!(FLUSHES.load(Relaxed), flushes + 4);
                    assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
                    assert_eq!(NOTIFICATIONS.get(), 0);
                    assert_eq!(fixed.notification_storage(), storage);
                    QUEUE_FAULT.set(QueueFault::Wait);
                    let error = fixed.run().unwrap_err().to_string();
                    QUEUE_FAULT.set(QueueFault::None);
                    assert!(error.contains("failed after enqueueing wait"), "{error}");
                    assert_eq!(FLUSHES.load(Relaxed), flushes + 6);
                    assert_eq!(NOTIFICATIONS.get(), 0);
                    assert_eq!(completed_calls(), before + 6, "failed wait cannot publish");
                    assert!(fixed.readback(2, 0).is_err());
                    assert!(fixed.run().is_err());
                    a.ensure_idle().unwrap();
                }
                let computes = COMPUTES.load(Relaxed);
                let flushes = FLUSHES.load(Relaxed);
                let allocations = DEVICE_ALLOCS.load(Relaxed);
                let released = STATE_RELEASES.load(Relaxed);
                QUEUE_FAULT.set(fault);
                WAITS.set(0);
                FAIL_FLUSH.store(fault == QueueFault::Fence, Relaxed);
                let mut ran = false;
                let result = a.run_certified_dispatches_during(&mut sequence, || {
                    ran = true;
                    assert_eq!(NOTIFICATIONS.get(), 2);
                    assert_eq!(WAITS.get(), 2);
                    assert_eq!(FLUSHES.load(Relaxed), flushes);
                    assert_eq!(STATE_RELEASES.load(Relaxed), released);
                });
                FAIL_FLUSH.store(false, Relaxed);
                QUEUE_FAULT.set(QueueFault::None);
                assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
                assert_eq!(ran, matches!(fault, QueueFault::None | QueueFault::Fence));
                let (issued, fenced, expected) = match fault {
                    QueueFault::Decline => (0, 0, "certified queue transition"),
                    QueueFault::Incomplete => (0, 0, "WaitOnDevice"),
                    QueueFault::Activate => (1, 1, "failed producer notification"),
                    QueueFault::Wait => (1, 2, "failed after enqueueing wait"),
                    QueueFault::None => (3, 2, ""),
                    QueueFault::Fence => (3, 2, "quarantined"),
                };
                assert_eq!(COMPUTES.load(Relaxed), computes + issued);
                assert_eq!(FLUSHES.load(Relaxed), flushes + fenced);
                assert_eq!(
                    NOTIFICATIONS.get(),
                    if fault == QueueFault::Fence { 2 } else { 0 }
                );
                if fault == QueueFault::None {
                    for (call, value) in result.unwrap().iter().zip([8u32, 9, 10]) {
                        assert_eq!(a.readback(&call.outputs[0]).unwrap(), value.to_ne_bytes());
                    }
                } else {
                    let msg = result.err().unwrap().to_string();
                    assert!(msg.contains(expected), "{msg}");
                }
                if issued == 0 {
                    assert!(sequence[0].enqueue().unwrap().finish().is_ok());
                }
                assert_eq!(a.ensure_idle().is_err(), fault == QueueFault::Fence);
                if fault == QueueFault::Fence {
                    assert_eq!(STATE_RELEASES.load(Relaxed), released);
                }
            }
            OTHER_QUEUE.set(0);
            CERTIFIED_STREAM.with(|expected| expected.set(0));
        }
        check_dense_readback(super::super::PluginCompiledKernel {
            shared: shared(Arc::new(runtime(&mut factory, &mut ep, boundary())), 1),
        });
        let failed_runtime = Arc::new(runtime(&mut factory, &mut ep, boundary()));
        let failed = super::super::PluginCompiledKernel {
            shared: shared(failed_runtime.clone(), 1),
        };
        FAIL_READBACK.store(true, std::sync::atomic::Ordering::Relaxed);
        let error = failed
            .prepare_device_invocation(&dispositions)
            .unwrap()
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .err()
            .unwrap()
            .to_string();
        FAIL_READBACK.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(error.contains("fake readback failure"), "{error}");
        assert_eq!(
            *failed_runtime
                .device
                .as_ref()
                .unwrap()
                .transaction
                .lock()
                .unwrap(),
            DeviceTransaction::Quarantined,
        );
        assert_eq!(
            failed
                .shared
                .calls
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        let failed_upload = other
            .prepare_device_invocation(&resident_only[..1])
            .unwrap();
        let failed_stream = failed_upload.open_device_stream().unwrap();
        let mut loan = Some(failed_stream.allocate(4).unwrap());
        let frees = DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed);
        FAIL_READBACK.store(true, std::sync::atomic::Ordering::Relaxed);
        let error = failed_upload
            .upload_input_into(0, &seed, &mut loan, None)
            .err()
            .unwrap();
        FAIL_READBACK.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(error.to_string().contains("fake readback failure"));
        assert!(loan.is_none(), "failed transfer must retain the backing");
        assert_eq!(
            DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed),
            frees
        );
        assert!(
            failed_stream
                .allocate(4)
                .err()
                .unwrap()
                .to_string()
                .contains("Quarantined")
        );
        {
            use std::sync::atomic::Ordering::Relaxed;
            let runtime = Arc::new(runtime(&mut factory, &mut ep, boundary()));
            let kernel = super::super::PluginCompiledKernel {
                shared: shared(runtime.clone(), 0),
            };
            let invocation = kernel
                .prepare_device_invocation(&resident_only[..1])
                .unwrap();
            let stream = invocation.open_device_stream().unwrap();
            let input = invocation.upload_input(0, &seed, None).unwrap();
            let mut calls = [(); 2].map(|()| {
                invocation
                    .resolve_resident(None)
                    .unwrap()
                    .prepare_dispatch(
                        &stream,
                        [Ok(&input)],
                        &mut vec![stream.allocate(4).unwrap()],
                        &mut vec![stream.allocate(4).unwrap()],
                    )
                    .unwrap()
            });
            let frees = DEVICE_FREES.load(Relaxed);
            let releases = STATE_RELEASES.load(Relaxed);
            FAIL_FLUSH.store(true, Relaxed);
            // SAFETY: the mock records all deferred work on the supplied stream.
            let error = unsafe { stream.run_dispatches(&mut calls) }.err().unwrap();
            FAIL_FLUSH.store(false, Relaxed);
            assert!(error.to_string().contains("withheld the output"));
            assert_eq!(DEVICE_FREES.load(Relaxed), frees);
            assert_eq!(STATE_RELEASES.load(Relaxed), releases);
            assert_eq!(kernel.shared.calls.load(Relaxed), 0);
            assert_eq!(
                *runtime.device.as_ref().unwrap().transaction.lock().unwrap(),
                DeviceTransaction::Quarantined
            );
        }
        for (mode, expected, transaction) in [
            (
                2,
                "did not acquire output 1",
                DeviceTransaction::Quarantined,
            ),
            (3, "requested shape differs", DeviceTransaction::Idle),
            (4, "unproven completion", DeviceTransaction::Quarantined),
        ] {
            let runtime = Arc::new(runtime(&mut factory, &mut ep, boundary()));
            let kernel = super::super::PluginCompiledKernel {
                shared: shared(runtime.clone(), mode),
            };
            let error = kernel
                .prepare_device_invocation(&resident_only)
                .unwrap()
                .run(vec![PluginDeviceInput::Host(&seed)], None)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains(expected), "{error}");
            assert_eq!(
                *runtime.device.as_ref().unwrap().transaction.lock().unwrap(),
                transaction
            );
            assert_eq!(
                kernel
                    .shared
                    .calls
                    .load(std::sync::atomic::Ordering::Relaxed),
                0
            );
        }
        let HostOrtValueStorage::Resident(buffer) = &first.0.storage else {
            unreachable!()
        };
        let weak = Rc::downgrade(buffer);
        assert_eq!(weak.strong_count(), 1, "successful reuse releases its loan");
        let scratch_frees = SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed);
        let state_releases = STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            state_releases > 0,
            "completed runs must release graph state"
        );
        FAIL_FLUSH.store(true, std::sync::atomic::Ordering::Relaxed);
        let error = invocation
            .run(vec![PluginDeviceInput::Resident(&first)], None)
            .err()
            .unwrap()
            .to_string();
        FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed),
            scratch_frees,
            "quarantine must retain unfenced scratch"
        );
        assert_eq!(
            STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
            state_releases,
            "quarantine must retain state owning the submitted graph and command modules"
        );
        assert!(
            error.contains("fake flush could not prove completion"),
            "{error}"
        );
        assert_eq!(
            *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
            DeviceTransaction::Quarantined
        );
        drop(first);
        assert_eq!(weak.strong_count(), 1, "quarantine retains the allocation");
        drop((multi, kernel, other, owner));
        let past = SymbolId(0);
        let present = SymbolId(1);
        let shape = |name, dtype, dims| TensorShape {
            name: Some(name),
            dtype,
            dims,
        };
        let scalar = shape("token".into(), DataType::Int32, vec![1.into()]);
        let replay_contract = DeviceGeometry::Explicit(PartitionTemplate {
            inputs: vec![
                scalar.clone(),
                shape("past".into(), DataType::Uint8, vec![Dim::Symbolic(past)]),
                shape("mask".into(), DataType::Uint8, vec![3.into()]),
            ],
            outputs: vec![
                scalar,
                shape(
                    "present".into(),
                    DataType::Uint8,
                    vec![Dim::Symbolic(present)],
                ),
            ],
        });
        let make_replay = |runtime| {
            let mut compiled = shared(runtime, 1);
            let inner = Arc::get_mut(&mut compiled).unwrap();
            inner.compute = compute_replay;
            inner.ports = super::super::CompiledPorts::Device(replay_contract.clone());
            compiled
        };
        let compiled = make_replay(Arc::new(runtime(&mut factory, &mut ep, boundary())));
        let bindings = |p, t| HashMap::from([(past, p), (present, t)]);
        let capacity = bindings(3, 4);
        let error = prepare_replay(&compiled, &[0, 1], &capacity, &[(1, 1)], ReplayMode::Step)
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("does not authorize retained replay"),
            "{error}"
        );
        let scratch = [
            crate::device_recording::ReplayScratchSpec {
                slot: 0,
                source_input: 0,
                onnx_dtype: DataType::Uint32.to_onnx(),
                trailing_width: 0,
            },
            crate::device_recording::ReplayScratchSpec {
                slot: 1,
                source_input: 0,
                onnx_dtype: DataType::Uint8.to_onnx(),
                trailing_width: 0,
            },
        ];
        let indices = [crate::device_recording::ReplayIndexSpec::fixed(
            crate::device_recording::ReplayIndexSeal {
                input: 0,
                onnx_dtype: DataType::Int32.to_onnx(),
                rows: 128,
            },
        )];
        let mut replay = replay::prepare_authorized(
            &compiled,
            &[0, 1],
            &capacity,
            &[(1, 1)],
            &scratch,
            &indices,
            ReplayMode::Step,
        )
        .unwrap();
        assert!(
            replay.begin_turn().is_err(),
            "two-bank replay cannot pin a turn baseline"
        );
        let input = |value: u32| value.to_ne_bytes();
        let mask = Some(&[1u8, 2, 3][..]);
        assert!(
            replay
                .run(&[Some(&input(9)), None, mask], &bindings(1, 2))
                .is_err()
        );
        assert!(
            replay
                .run(&[Some(&input(9)), Some(&[]), mask], &bindings(0, 1))
                .is_err()
        );
        REPLAY_CALLS.with_borrow(|calls| assert!(calls.is_empty()));
        let invalid = 128i32.to_ne_bytes();
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(matches!(
            replay.run(&[Some(&invalid), None, mask], &bindings(0, 1)),
            Err(EpError::InvalidTensorData { .. })
        ));
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
        REPLAY_CALLS.with_borrow(|calls| assert!(calls.is_empty()));
        for p in 0..3 {
            if p == 1 {
                for (mode, reason) in [
                    (95, "compiled slot and dtype"),
                    (96, "next compiled slot is 2"),
                ] {
                    let failure = replay
                        .run(&[Some(&input(mode)), None, mask], &bindings(p, p + 1))
                        .expect_err("a refused scratch request must withhold the successor");
                    assert!(failure.to_string().contains(reason), "{mode}: {failure}");
                    assert_eq!(compiled.calls.load(std::sync::atomic::Ordering::Relaxed), 1);
                }
            }
            let before = STAGING_ALLOCS.with(Cell::get);
            let bytes = input(p as u32 + 1);
            let hits = probe_callbacks(&compiled);
            let result = replay
                .run(&[Some(&bytes), None, mask], &bindings(p, p + 1))
                .unwrap();
            assert_eq!(
                hits.get(),
                2,
                "replayed Compute and Flush must reject reentry"
            );
            assert_eq!(result[1].as_deref().unwrap(), &([1, 2, 3][..p + 1]));
            // Two independent readbacks each time. The first valid step adds
            // only the mask, reusing even the rejected index's staging.
            assert_eq!(
                STAGING_ALLOCS.with(Cell::get) - before,
                2 + usize::from(p == 0)
            );
        }
        REPLAY_CALLS.with_borrow(|calls| {
            let [
                (first, old0, new0, state0),
                (second, old1, new1, _),
                (third, old2, new2, state2),
            ] = calls.as_slice()
            else {
                panic!("three replay calls");
            };
            assert_eq!(first.stream, second.stream);
            assert_eq!(first.stream, third.stream);
            assert_ne!(first.slot, second.slot);
            assert_eq!(
                (first.slot, old0, new0, state0),
                (third.slot, old2, new2, state2)
            );
            assert_eq!((old0, new0), (new1, old1));
            assert!(first.generation < second.generation && second.generation < third.generation);
        });
        for (mode, expected) in [
            (90, "only 1 of 2 compiled scratch slots"),
            (91, "next compiled slot is 1"),
            (92, "next compiled slot is 0"),
            (93, "1 logical bytes"),
            (94, "expected Uint8"),
        ] {
            let error = replay
                .run(&[Some(&input(mode)), None, mask], &bindings(3, 4))
                .unwrap_err();
            assert!(error.to_string().contains(expected), "{mode}: {error}");
            assert_eq!(compiled.calls.load(std::sync::atomic::Ordering::Relaxed), 3);
        }
        let releases = STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed);
        let rejected = replay
            .run(&[Some(&input(99)), None, mask], &bindings(3, 4))
            .unwrap_err();
        assert!(
            rejected
                .to_string()
                .contains("fake retained Compute failed")
        );
        assert_eq!(
            STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
            releases + 1,
            "a successfully fenced error retires only the failed slot"
        );
        let releases = releases + 1;
        let frees = SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed);
        let device_frees = DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed);
        FAIL_FLUSH.store(true, std::sync::atomic::Ordering::Relaxed);
        let failed = replay.run(&[Some(&input(99)), None, mask], &bindings(3, 4));
        FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(failed.unwrap_err().to_string().contains("quarantined"));
        assert!(
            replay
                .run(&[Some(&input(4)), None, mask], &bindings(3, 4))
                .unwrap_err()
                .to_string()
                .contains("quarantined")
        );
        assert_eq!(compiled.calls.load(std::sync::atomic::Ordering::Relaxed), 3);
        drop(replay);
        assert_eq!(
            STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
            releases,
            "both recording states stay pinned on unknown completion"
        );
        assert_eq!(
            SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed),
            frees,
            "both scratch banks stay pinned on unknown completion"
        );
        assert_eq!(
            DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed),
            device_frees,
            "none of the two-bank backing is freed without a fence"
        );

        REPLAY_CALLS.with_borrow_mut(Vec::clear);
        let compiled = make_replay(Arc::new(runtime(&mut factory, &mut ep, boundary())));
        let prepare_turns = |backing_limit| {
            replay::prepare_authorized(
                &compiled,
                &[0, 1],
                &bindings(10, 11),
                &[(1, 1)],
                &scratch,
                &indices,
                ReplayMode::Turn { backing_limit },
            )
        };
        let allocations = DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed);
        // Shared scalar and mask (7), three banks of scalar, present and
        // two typed scratch slots (4 + 11 + 4 + 1 each).
        let error = prepare_turns(66).err().unwrap().to_string();
        assert!(error.contains("needs 67 Device backing bytes"), "{error}");
        assert_eq!(
            DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed),
            allocations
        );
        let mut replay = prepare_turns(67).unwrap();
        assert_eq!(
            DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed),
            allocations + 14
        );
        assert!(
            replay
                .run(&[Some(&input(1)), None, mask], &bindings(0, 1))
                .is_err()
        );
        assert!(replay.begin_turn().unwrap().commit().is_err());
        let turns = DeviceReplayTurnOwner::new(replay).unwrap();
        let run = |turn: &mut OwnedPreparedDeviceReplayTurn, token, p| {
            turn.run(&[Some(&input(token)), None, mask], &bindings(p, p + 1))
                .map(|outputs| outputs[1].clone().unwrap())
        };
        let mut seed = turns.begin().unwrap();
        assert!(
            turns
                .begin()
                .err()
                .unwrap()
                .to_string()
                .contains("already owns this plan")
        );
        assert_eq!(run(&mut seed, 1, 0).unwrap(), [1]);
        assert_eq!(run(&mut seed, 2, 1).unwrap(), [1, 2]);
        seed.commit().unwrap();

        // A committed predecessor is available for the first forward, but
        // cannot itself authorize a second publication.
        assert!(turns.begin().unwrap().commit().is_err());
        let mut candidate = turns.begin().unwrap();
        assert_eq!(run(&mut candidate, 31, 2).unwrap(), [1, 2, 31]);
        assert_eq!(run(&mut candidate, 32, 3).unwrap(), [1, 2, 31, 32]);
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        let copies = SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed);
        drop(candidate);
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
        assert_eq!(
            SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            copies
        );
        let mut stale = turns.begin().unwrap();
        assert!(
            run(&mut stale, 3, 4)
                .unwrap_err()
                .to_string()
                .contains("last completed output")
        );
        assert!(stale.commit().is_err());
        let mut retry = turns.begin().unwrap();
        assert_eq!(run(&mut retry, 3, 2).unwrap(), [1, 2, 3]);
        assert_eq!(run(&mut retry, 4, 3).unwrap(), [1, 2, 3, 4]);
        retry.commit().unwrap();
        REPLAY_CALLS.with_borrow(|calls| {
            assert_eq!(calls.len(), 6);
            for (discarded, retried) in [(2, 4), (3, 5)] {
                let (d, past, present, state) = calls[discarded];
                let (r, other_past, other_present, other_state) = calls[retried];
                assert_eq!(
                    (d.slot, past, present, state),
                    (r.slot, other_past, other_present, other_state)
                );
                assert!(d.generation < r.generation);
            }
            assert_ne!(calls[2].2, calls[2].1);
            assert_ne!(
                calls[3].2, calls[2].1,
                "second forward must not replace the pinned baseline"
            );
        });

        {
            let mut known_failure = turns.begin().unwrap();
            let releases = STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(run(&mut known_failure, 5, 4).unwrap(), [1, 2, 3, 4, 5]);
            assert_eq!(
                STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
                releases + 1,
                "changing predecessor must retire the old executable for this destination"
            );
            let rejected = run(&mut known_failure, 99, 5).unwrap_err().to_string();
            assert!(
                rejected.contains("fake retained Compute failed"),
                "{rejected}"
            );
            assert!(run(&mut known_failure, 6, 5).is_err());
            assert!(
                known_failure.commit().is_err(),
                "a progressed turn cannot commit after a fenced error"
            );
        }
        let mut incomplete = turns.begin().unwrap();
        assert_eq!(run(&mut incomplete, 5, 4).unwrap(), [1, 2, 3, 4, 5]);
        let completed = compiled.calls.load(std::sync::atomic::Ordering::Relaxed);
        let (rejected, io) = PluginDeviceIo::measure(|| run(&mut incomplete, 98, 5));
        let rejected = rejected.unwrap_err().to_string();
        assert_eq!(io.flush.calls, 1);
        assert_eq!(io.readback.calls, 0);
        assert_eq!(
            compiled.calls.load(std::sync::atomic::Ordering::Relaxed),
            completed
        );
        assert!(
            rejected.contains("did not acquire output 1") && !rejected.contains("quarantined"),
            "{rejected}"
        );
        assert!(incomplete.commit().is_err());
        let mut continued = turns.begin().unwrap();
        assert_eq!(run(&mut continued, 6, 4).unwrap(), [1, 2, 3, 4, 6]);
        assert_eq!(
            compiled.calls.load(std::sync::atomic::Ordering::Relaxed),
            completed + 1
        );
        assert_eq!(run(&mut continued, 7, 5).unwrap(), [1, 2, 3, 4, 6, 7]);
        continued.commit().unwrap();

        let mut unknown = turns.begin().unwrap();
        for (p, token) in (6..9).zip([8, 9, 10]) {
            let output = run(&mut unknown, token, p).unwrap();
            assert_eq!(&output[..6], &[1, 2, 3, 4, 6, 7]);
        }
        let released = STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed);
        let freed = DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed);
        let completed = compiled.calls.load(std::sync::atomic::Ordering::Relaxed);
        FAIL_FLUSH.store(true, std::sync::atomic::Ordering::Relaxed);
        let failure = run(&mut unknown, 99, 9);
        FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(failure.unwrap_err().to_string().contains("quarantined"));
        assert!(
            unknown
                .commit()
                .unwrap_err()
                .to_string()
                .contains("quarantined")
        );
        assert!(
            turns
                .begin()
                .err()
                .unwrap()
                .to_string()
                .contains("quarantined")
        );
        assert_eq!(
            compiled.calls.load(std::sync::atomic::Ordering::Relaxed),
            completed
        );
        drop(turns);
        assert_eq!(
            STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
            released
        );
        assert_eq!(
            DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed),
            freed,
            "unknown fence quarantines all reachable owners, including the pinned baseline"
        );
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/external_device_range.c");
            let dylib = std::env::temp_dir().join(format!(
                "nxrt-external-device-range-{}.so",
                std::process::id()
            ));
            assert!(
                std::process::Command::new("cc")
                    .args(["-shared", "-fPIC"])
                    .arg(fixture)
                    .arg("-o")
                    .arg(&dylib)
                    .status()
                    .unwrap()
                    .success()
            );
            let transport = unsafe { super::super::PluginLibrary::open(&dylib) }.unwrap();
            std::fs::remove_file(&dylib).unwrap();
            let retained = transport.clone().with_session_config(
                super::super::PluginSessionOptions::new([(
                    "nxrt.pre_factory.cuda.wheel_search_paths".into(),
                    "/fixture/site-packages".into(),
                )])
                .unwrap(),
            );
            drop(transport);
            let range = |address, bytes| {
                Some((
                    std::num::NonZeroUsize::new(address).unwrap(),
                    std::num::NonZeroUsize::new(bytes).unwrap(),
                ))
            };
            retained.fence_cuda_legacy_stream(3, None).unwrap();
            retained.fence_cuda_legacy_stream(3, range(42, 4)).unwrap();
            assert!(
                retained
                    .fence_cuda_legacy_stream(3, range(42, 5))
                    .unwrap_err()
                    .to_string()
                    .contains("outside the selected primary context")
            );
            assert!(
                retained
                    .fence_cuda_legacy_stream(2, None)
                    .unwrap_err()
                    .to_string()
                    .contains("could not be fenced")
            );
            let image = retained.image.clone();
            let mut missing = retained;
            missing.image = super::super::code::NativeCodeImage::current_process();
            assert!(
                missing
                    .fence_cuda_legacy_stream(3, None)
                    .unwrap_err()
                    .to_string()
                    .contains("fence v1 unavailable")
            );
            for (error, fail_fence) in [(false, false), (true, false), (false, true), (true, true)]
            {
                let mut exact = runtime(&mut factory, &mut ep, boundary());
                exact.lib = image.clone();
                let exact = Arc::new(exact);
                let shared = shared(exact.clone(), 0);
                let mut value = Rc::new(42_u32);
                let address = Rc::get_mut(&mut value).unwrap() as *mut u32;
                let weak = Rc::downgrade(&value);
                let plan = Rc::new(
                    super::super::PluginCompiledKernel { shared }
                        .prepare_external_device_invocation()
                        .unwrap(),
                );
                let nested = plan.clone();
                let producer = move |handle: usize| {
                    assert_eq!(*value, 42);
                    assert_eq!(
                        *nested
                            .0
                            .kernel()
                            .shared
                            .runtime
                            .device
                            .as_ref()
                            .unwrap()
                            .transaction
                            .try_lock()
                            .unwrap(),
                        DeviceTransaction::Acquiring,
                    );
                    // SAFETY: reentry must decline before the callback.
                    let nested_error =
                        unsafe { nested.run(|_| panic!("unexpected nested producer")) }
                            .err()
                            .expect("nested submission must reject the busy stream");
                    assert!(
                        nested_error
                            .to_string()
                            .contains("reserved by an external producer")
                    );
                    unsafe { (*(handle as *mut Stream)).producer = address };
                    if error {
                        Err(kernel_error("fake producer enqueued then failed"))
                    } else {
                        Ok(address as usize)
                    }
                };
                FAIL_FLUSH.store(fail_fence, std::sync::atomic::Ordering::Relaxed);
                // SAFETY: the callback owns the aligned u32 until stream retirement.
                let result = unsafe { plan.run(producer) };
                FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
                assert_eq!(
                    *exact.device.as_ref().unwrap().transaction.lock().unwrap(),
                    if fail_fence {
                        DeviceTransaction::Quarantined
                    } else {
                        DeviceTransaction::Idle
                    },
                );
                assert_eq!(weak.strong_count(), usize::from(fail_fence));
                if error || fail_fence {
                    let message = result.err().unwrap().to_string();
                    if error {
                        assert!(
                            message.contains("fake producer enqueued then failed"),
                            "{message}"
                        );
                    }
                    if fail_fence {
                        assert!(
                            message.contains("fake flush could not prove completion"),
                            "{message}"
                        );
                    }
                } else {
                    let output = result.unwrap();
                    let HostOrtValueStorage::Resident(buffer) = &output.0.storage else {
                        unreachable!()
                    };
                    assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 43);
                }
                if fail_fence {
                    // SAFETY: no pointer is returned. Quarantine must precede acquisition.
                    let blocked = unsafe {
                        plan.run_to_host(|_| panic!("quarantined runtime acquired a new producer"))
                    }
                    .unwrap_err();
                    assert!(blocked.to_string().contains("Quarantined"), "{blocked}");
                } else {
                    // Even an unwinding producer may have enqueued work.
                    // Flush reads its input before the producer can drop.
                    let mut input = Rc::new(42_u32);
                    let address = ptr::from_mut(Rc::get_mut(&mut input).unwrap());
                    let released = Rc::downgrade(&input);
                    let flushes = FLUSHES.load(std::sync::atomic::Ordering::Relaxed);
                    // SAFETY: the closure pins its input and the mock stream
                    // checks that exact value on Flush.
                    let error = unsafe {
                        plan.run_to_host(move |handle| {
                            assert_eq!(*input, 42);
                            (*(handle as *mut Stream)).producer = address;
                            panic!("producer unwound after enqueue")
                        })
                    }
                    .unwrap_err();
                    assert!(
                        error
                            .to_string()
                            .contains("panicked during stream acquisition")
                    );
                    assert_eq!(
                        FLUSHES.load(std::sync::atomic::Ordering::Relaxed),
                        flushes + 1
                    );
                    assert!(released.upgrade().is_none());
                    // SAFETY: this independent producer owns its current input.
                    let next = Box::new([7_u32]);
                    let bytes =
                        unsafe { plan.run_to_host(move |_| Ok(next.as_ptr() as usize)) }.unwrap();
                    assert_eq!(bytes, 8_u32.to_ne_bytes());
                }
            }
        }
        // A genuine zero-scratch fixed route uses the same invocation stream,
        // disjoint banks, fenced publication and quarantine as compact replay.
        let query = SymbolId(11);
        let static_dim = Dim::Static;
        let live_dim = Dim::Symbolic(query);
        let cache = |name| {
            shape(
                name,
                DataType::Float16,
                vec![static_dim(1), static_dim(1), static_dim(6), static_dim(1)],
            )
        };
        let rows = |name, dtype| {
            shape(
                name,
                dtype,
                vec![static_dim(1), static_dim(1), live_dim, static_dim(1)],
            )
        };
        let fixed_runtime = Arc::new(runtime(&mut factory, &mut ep, boundary()));
        let mut compiled = shared(fixed_runtime.clone(), 1);
        let inner = Arc::get_mut(&mut compiled).unwrap();
        inner.compute = compute_fixed_pair;
        inner.ports =
            super::super::CompiledPorts::Device(DeviceGeometry::Explicit(PartitionTemplate {
                inputs: vec![
                    cache("past_k".into()),
                    cache("past_v".into()),
                    rows("update_k".into(), DataType::Float16),
                    rows("update_v".into(), DataType::Float16),
                    rows("query".into(), DataType::Float32),
                    shape(
                        "positions".into(),
                        DataType::Int64,
                        vec![static_dim(1), live_dim],
                    ),
                ],
                outputs: vec![
                    cache("present_k".into()),
                    cache("present_v".into()),
                    rows("y".into(), DataType::Float32),
                ],
            }));
        let pairs = [(0, 0), (1, 1)];
        let ceilings = HashMap::from([(query, 2)]);
        let outputs = [
            PluginOutputDisposition::Resident,
            PluginOutputDisposition::Resident,
            PluginOutputDisposition::Host,
        ];
        let invocation = super::super::PluginCompiledKernel {
            shared: compiled.clone(),
        }
        .prepare_device_invocation(&outputs)
        .unwrap();
        assert!(
            invocation
                .prepare_fixed_pair_replay(&ceilings, &pairs, FixedReplayStorage::Separate, None)
                .err()
                .unwrap()
                .to_string()
                .contains("does not authorize fixed-pair replay")
        );
        use crate::device_recording::FixedReplayStorage;
        let route = replay::FixedPairRoute {
            key_update: 2,
            value_update: 3,
            query: 4,
            positions: 5,
            output: 2,
        };
        let step = |replay: &mut PreparedDeviceReplay,
                    positions: &[i64],
                    keys: &[u16],
                    values: &[u16],
                    marker: f32| {
            let pos = positions
                .iter()
                .flat_map(|p| p.to_ne_bytes())
                .collect::<Vec<_>>();
            let key = keys
                .iter()
                .flat_map(|p| p.to_ne_bytes())
                .collect::<Vec<_>>();
            let value = values
                .iter()
                .flat_map(|p| p.to_ne_bytes())
                .collect::<Vec<_>>();
            let q = positions
                .iter()
                .flat_map(|_| marker.to_ne_bytes())
                .collect::<Vec<_>>();
            FIXED_UPLOAD.with_borrow_mut(|upload| *upload = None);
            let result = replay.run(
                &[None, None, Some(&key), Some(&value), Some(&q), Some(&pos)],
                &HashMap::from([(query, positions.len())]),
            );
            FIXED_UPLOAD.with_borrow(|upload| {
                if let Some((source, _, staged)) = upload {
                    assert_ne!(
                        *source,
                        pos.as_ptr().addr(),
                        "upload loans its own Host copy"
                    );
                    assert_eq!(
                        *staged, pos,
                        "the validated copy is the original exact payload"
                    );
                }
            });
            result
        };
        let output = |returned: Vec<Option<Vec<u8>>>| {
            assert!(returned[0].is_none() && returned[1].is_none());
            returned[2]
                .as_ref()
                .unwrap()
                .chunks_exact(4)
                .map(|bytes| u32::from_ne_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let allocated = DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed);
        let mut full = replay::prepare_fixed_authorized(
            &compiled,
            &[2],
            &ceilings,
            &pairs,
            route,
            FixedReplayStorage::Separate,
            None,
        )
        .unwrap();
        assert_eq!(
            output(step(&mut full, &[0, 1], &[1, 2], &[10, 20], 0.).unwrap()),
            [34, 33]
        );
        let staging = STAGING_ALLOCS.with(Cell::get);
        let position_source = FIXED_UPLOAD.with_borrow(|v| v.as_ref().unwrap().0);
        assert_eq!(
            output(step(&mut full, &[2, 3], &[3, 4], &[30, 40], 0.).unwrap()),
            [111, 110]
        );
        assert_eq!(
            FIXED_UPLOAD.with_borrow(|v| v.as_ref().unwrap().0),
            position_source
        );
        // Only the independent Host snapshot still allocates.
        assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        let computes = FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed);
        let error = step(&mut full, &[4, 6], &[99, 99], &[99, 99], 0.)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("position_ids row 1 is 6, expected 5"),
            "{error}"
        );
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
        assert_eq!(
            FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed),
            computes
        );
        assert_eq!(
            output(step(&mut full, &[4, 5], &[5, 6], &[50, 60], 0.).unwrap()),
            [232, 231]
        );
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        let computes = FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed);
        let error = step(&mut full, &[6, 7], &[99, 99], &[99, 99], 0.)
            .unwrap_err()
            .to_string();
        assert!(error.contains("6 with 2 rows but capacity is 6"), "{error}");
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
        assert_eq!(
            FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed),
            computes
        );
        assert_eq!(
            DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed) - allocated,
            10
        );
        drop(full);

        // A failed write to the private suffix must never advance the cursor.
        // Recover with a shorter append, then truncate and reset without
        // migrating the banks or revealing stale rows from the previous use.
        {
            use std::sync::atomic::Ordering::Relaxed;
            let allocated = DEVICE_ALLOCS.load(Relaxed);
            let freed = DEVICE_FREES.load(Relaxed);
            const P: u16 = 0x7e00;
            FIXED_POISON.set(true);
            APPEND_AUDIT.replace(Some([[P; 6]; 2]));
            let mut append = replay::prepare_fixed_authorized(
                &compiled,
                &[2],
                &ceilings,
                &pairs,
                route,
                FixedReplayStorage::Append,
                None,
            )
            .unwrap();
            FIXED_POISON.set(false);
            assert_eq!(DEVICE_ALLOCS.load(Relaxed) - allocated, 7);
            assert!(append.truncate_fixed_prefix(1).is_err());
            assert_eq!(
                output(step(&mut append, &[0, 1], &[1, 2], &[10, 20], 0.).unwrap()),
                [34, 33]
            );
            let prefill_source = FIXED_UPLOAD.with_borrow(|v| v.as_ref().unwrap().0);
            let snapshot = || APPEND_AUDIT.with_borrow(|cells| cells.unwrap());
            let before = [[1, 2, P, P, P, P], [10, 20, P, P, P, P]];
            assert_eq!(snapshot(), before);
            let uploads = UPLOADS.load(Relaxed);
            for invalid in [[1, 2], [2, 2], [2, 4]] {
                assert!(step(&mut append, &invalid, &[7, 8], &[70, 80], 0.).is_err());
            }
            assert_eq!(UPLOADS.load(Relaxed), uploads);
            assert_eq!(snapshot(), before);
            for marker in [-1., -3.] {
                assert!(step(&mut append, &[2, 3], &[7, 8], &[70, 80], marker).is_err());
                assert!(append.truncate_fixed_prefix(3).is_err());
                assert_eq!(snapshot(), [[1, 2, 7, 8, P, P], [10, 20, P, P, P, P]]);
            }
            let staging = STAGING_ALLOCS.with(Cell::get);
            assert_eq!(
                output(step(&mut append, &[2], &[3], &[30], 0.).unwrap()),
                [67]
            );
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
            assert_eq!(
                FIXED_UPLOAD.with_borrow(|v| v.as_ref().unwrap().0),
                prefill_source
            );
            assert_eq!(snapshot(), [[1, 2, 3, 8, P, P], [10, 20, 30, P, P, P]]);
            append.truncate_fixed_prefix(1).unwrap();
            assert!(append.truncate_fixed_prefix(2).is_err());
            assert_eq!(
                output(step(&mut append, &[1, 2], &[4, 5], &[40, 50], 0.).unwrap()),
                [111, 110]
            );
            append.truncate_fixed_prefix(0).unwrap();
            assert_eq!(
                output(step(&mut append, &[0], &[6], &[60], 0.).unwrap()),
                [67]
            );
            assert_eq!(snapshot(), [[6, 4, 5, 8, P, P], [60, 40, 50, P, P, P]]);
            assert_eq!(DEVICE_ALLOCS.load(Relaxed) - allocated, 7);
            append.truncate_fixed_prefix(0).unwrap();
            step(&mut append, &[0, 1], &[1, 2], &[10, 20], 0.).unwrap();
            let provisional = |turn: &mut PreparedDeviceReplayTurn<'_>, pos: i64| {
                turn.run(
                    &[
                        None,
                        None,
                        Some(&7u16.to_ne_bytes()),
                        Some(&70u16.to_ne_bytes()),
                        Some(&0f32.to_ne_bytes()),
                        Some(&pos.to_ne_bytes()),
                    ],
                    &HashMap::from([(query, 1)]),
                )
            };
            {
                let mut turn = append.begin_turn().unwrap();
                assert_eq!(output(provisional(&mut turn, 2).unwrap()), [111]);
                assert_eq!(output(provisional(&mut turn, 3).unwrap()), [188]);
                // A downstream error drops the guard without publishing either row.
            }
            assert!(append.truncate_fixed_prefix(3).is_err());
            let mut turn = append.begin_turn().unwrap();
            provisional(&mut turn, 2).unwrap();
            assert!(provisional(&mut turn, 2).is_err());
            assert!(turn.commit().is_err());
            let mut turn = append.begin_turn().unwrap();
            provisional(&mut turn, 2).unwrap();
            turn.commit().unwrap();
            assert!(step(&mut append, &[2], &[3], &[30], 0.).is_err());
            append.truncate_fixed_prefix(2).unwrap();
            assert_eq!(DEVICE_ALLOCS.load(Relaxed) - allocated, 7);
            drop(append);
            assert_eq!(DEVICE_FREES.load(Relaxed) - freed, 7);

            // No earlier writer may commit or truncate when a later writer
            // has an empty turn, a different end position or a shorter prefix.
            FIXED_POISON.set(true);
            let prepare_writer = || {
                replay::prepare_fixed_authorized(
                    &compiled,
                    &[2],
                    &ceilings,
                    &pairs,
                    route,
                    FixedReplayStorage::Append,
                    None,
                )
            };
            let mut group = [(); 2].map(|_| prepare_writer().unwrap());
            FIXED_POISON.set(false);
            // A new plan cannot take ownership of a live bank. The original
            // group must still be able to append after the rejected allocation.
            let freed = DEVICE_FREES.load(Relaxed);
            DUPLICATE_NEXT.set(true);
            let error = prepare_writer().err().unwrap().to_string();
            assert!(error.contains("same live token twice"), "{error}");
            assert_eq!(DEVICE_FREES.load(Relaxed), freed);
            for second_rows in [0, 2, 1] {
                let mut turns = group
                    .iter_mut()
                    .map(|p| p.begin_turn().unwrap())
                    .collect::<Vec<_>>();
                provisional(&mut turns[0], 0).unwrap();
                for row in 0..second_rows {
                    provisional(&mut turns[1], row).unwrap();
                }
                let storage = turns.as_ptr();
                let result = PreparedDeviceReplayTurn::commit_fixed_appends(&mut turns);
                assert!(turns.is_empty());
                assert_eq!(storage, turns.as_ptr());
                assert_eq!(result.is_ok(), second_rows == 1, "{result:?}");
            }
            step(&mut group[0], &[1, 2], &[2, 3], &[20, 30], 0.).unwrap();
            assert!(PreparedDeviceReplay::truncate_fixed_prefixes(&mut group, 2).is_err());
            group[0].truncate_fixed_prefix(3).unwrap();
            group[0].truncate_fixed_prefix(0).unwrap();
            let mut reader = replay::prepare_fixed_authorized(
                &compiled,
                &[2],
                &ceilings,
                &pairs,
                route,
                FixedReplayStorage::Append,
                Some(SharedReplayPositions {
                    source: &group[0],
                    source_input: 5,
                    destination_input: 5,
                }),
            )
            .unwrap();
            check_shared_append_positions(&mut group[0], &mut reader, query, provisional);
            drop(reader);
            // A failed fence must pin even a partially written bank. Reset
            // cannot turn an unconfirmed stream into a fresh session.
            let mut isolated = shared(Arc::new(runtime(&mut factory, &mut ep, boundary())), 1);
            let inner = Arc::get_mut(&mut isolated).unwrap();
            inner.compute = compute_fixed_pair;
            inner.ports = compiled.ports.clone();
            for (target, source_input, destination_input) in
                [(&isolated, 5, 5), (&compiled, 2, 5), (&compiled, 5, 4)]
            {
                let before = DEVICE_ALLOCS.load(Relaxed);
                assert!(
                    replay::prepare_fixed_authorized(
                        target,
                        &[2],
                        &ceilings,
                        &pairs,
                        route,
                        FixedReplayStorage::Append,
                        Some(SharedReplayPositions {
                            source: &group[0],
                            source_input,
                            destination_input
                        })
                    )
                    .is_err()
                );
                assert_eq!(DEVICE_ALLOCS.load(Relaxed), before);
            }
            drop(group);
            let mut attempt = replay::prepare_fixed_authorized(
                &isolated,
                &[2],
                &ceilings,
                &pairs,
                route,
                FixedReplayStorage::Append,
                None,
            )
            .unwrap();
            step(&mut attempt, &[0], &[1], &[10], 0.).unwrap();
            let released = DEVICE_FREES.load(Relaxed);
            FAIL_FLUSH.store(true, Relaxed);
            let error = step(&mut attempt, &[1], &[2], &[20], -1.).unwrap_err();
            FAIL_FLUSH.store(false, Relaxed);
            assert!(error.to_string().contains("quarantined"), "{error}");
            let uploads = UPLOADS.load(Relaxed);
            assert!(attempt.truncate_fixed_prefix(0).is_err());
            assert!(step(&mut attempt, &[1], &[2], &[20], 0.).is_err());
            assert_eq!(UPLOADS.load(Relaxed), uploads);
            drop(attempt);
            assert_eq!(DEVICE_FREES.load(Relaxed), released);
            APPEND_AUDIT.replace(None);
        }

        let allocated = DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed);
        FIXED_POISON.set(true);
        let mut replay = replay::prepare_fixed_authorized(
            &compiled,
            &[2],
            &ceilings,
            &pairs,
            route,
            FixedReplayStorage::Separate,
            None,
        )
        .unwrap();
        FIXED_POISON.set(false);
        assert_eq!(
            DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed) - allocated,
            4 + 2 * 3,
            "only four ingress owners and the two banks of physical K/V/Y; no dummy scratch"
        );
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            step(&mut replay, &[1, 2], &[1, 2], &[10, 20], 0.).is_err(),
            "cold history must start at zero"
        );
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
        assert_eq!(
            output(step(&mut replay, &[0, 1], &[1, 2], &[10, 20], 0.).unwrap()),
            [34, 33]
        );
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        let computes = FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed);
        for invalid in [[1, 2], [2, 2], [2, 4], [2, -1]] {
            assert!(matches!(
                step(&mut replay, &invalid, &[3, 4], &[30, 40], 0.),
                Err(EpError::InvalidTensorData { .. })
            ));
        }
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
        assert_eq!(
            FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed),
            computes
        );
        for (marker, message) in [
            (-1., "failed after writing K only"),
            (-2., "read-only tensor storage"),
            (-3., "did not acquire output 1"),
        ] {
            let error = step(&mut replay, &[2, 3], &[99, 99], &[99, 99], marker)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(message) && !error.contains("quarantined"),
                "{error}"
            );
        }
        assert_eq!(
            output(step(&mut replay, &[2], &[3], &[30], 0.).unwrap()),
            [67]
        );
        assert_eq!(
            DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed) - allocated,
            10,
            "retries must reuse the prepared banks"
        );
        let released = DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed);
        let calls = compiled.calls.load(std::sync::atomic::Ordering::Relaxed);
        FAIL_FLUSH.store(true, std::sync::atomic::Ordering::Relaxed);
        let error = step(&mut replay, &[3], &[4], &[40], 0.)
            .unwrap_err()
            .to_string();
        FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(error.contains("quarantined"), "{error}");
        let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            step(&mut replay, &[3], &[4], &[40], 0.)
                .unwrap_err()
                .to_string()
                .contains("quarantined")
        );
        assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
        assert_eq!(
            compiled.calls.load(std::sync::atomic::Ordering::Relaxed),
            calls
        );
        drop(replay);
        assert_eq!(
            DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed),
            released
        );

        for abandon in [false, true] {
            use std::sync::atomic::Ordering::Relaxed;
            let owner = Arc::new(runtime(&mut factory, &mut ep, boundary()));
            let compiled = super::super::PluginCompiledKernel {
                shared: shared(owner.clone(), 0),
            };
            let invocation = compiled
                .prepare_device_invocation(&[PluginOutputDisposition::Resident])
                .unwrap();
            let input = invocation
                .upload_input(0, &42_u32.to_ne_bytes(), None)
                .unwrap();
            let stream = invocation.open_device_stream().unwrap();
            let pending = invocation
                .resolve_resident(None)
                .unwrap()
                .prepare_dispatch(
                    &stream,
                    [Ok(&input)],
                    &mut vec![stream.allocate(4).unwrap()],
                    &mut vec![stream.allocate(4).unwrap()],
                )
                .unwrap()
                .enqueue()
                .unwrap();
            let flushes = FLUSHES.load(Relaxed);
            let frees = DEVICE_FREES.load(Relaxed);
            let states = STATE_RELEASES.load(Relaxed);
            drop((input, stream));
            if abandon {
                drop(pending);
            } else {
                FAIL_FLUSH.store(true, Relaxed);
                let error = pending.finish().err().unwrap().to_string();
                FAIL_FLUSH.store(false, Relaxed);
                assert!(
                    error.contains("fake flush could not prove completion"),
                    "{error}"
                );
            }
            assert_eq!(FLUSHES.load(Relaxed), flushes + usize::from(!abandon));
            assert_eq!(DEVICE_FREES.load(Relaxed), frees);
            assert_eq!(STATE_RELEASES.load(Relaxed), states);
            assert_eq!(
                *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
                DeviceTransaction::Quarantined
            );
        }

        for fail_fence in [false, true] {
            use std::sync::atomic::Ordering::Relaxed;
            let owner = Arc::new(runtime(&mut factory, &mut ep, boundary()));
            let compiled = super::super::PluginCompiledKernel {
                shared: shared(owner.clone(), 5),
            };
            let invocation = compiled
                .prepare_device_invocation(&[PluginOutputDisposition::Resident; 2])
                .unwrap();
            let input = invocation
                .upload_input(0, &42_u32.to_ne_bytes(), None)
                .unwrap();
            // A successful plugin status cannot mask a rejected allocation,
            // even outside the explicitly budgeted path.
            let error = invocation
                .run(vec![PluginDeviceInput::Host(&42_u32.to_ne_bytes())], None)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("allocator rejected 17 bytes"), "{error}");
            assert_eq!(
                *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
                DeviceTransaction::Idle
            );
            let stream = invocation.open_device_stream().unwrap();
            let mut warm = invocation
                .resolve_resident(None)
                .unwrap()
                .prepare_budgeted_dispatch(
                    &stream,
                    [Ok(&input)],
                    &mut vec![stream.allocate(4).unwrap(), stream.allocate(4).unwrap()],
                    &mut vec![stream.allocate(4).unwrap()],
                    8,
                )
                .unwrap();
            let (allocs, frees, states) = (
                DEVICE_ALLOCS.load(Relaxed),
                DEVICE_FREES.load(Relaxed),
                STATE_RELEASES.load(Relaxed),
            );
            FAIL_FLUSH.store(fail_fence, Relaxed);
            let error = warm.run().err().unwrap().to_string();
            FAIL_FLUSH.store(false, Relaxed);
            assert!(
                error.contains("request for 5 bytes exceeds the remaining 4 bytes"),
                "{error}"
            );
            assert_eq!(error.contains("quarantined"), fail_fence, "{error}");
            assert_eq!(
                DEVICE_ALLOCS.load(Relaxed),
                allocs,
                "reuse the completed loan and never allocate after refusal"
            );
            assert_eq!(
                DEVICE_FREES.load(Relaxed),
                frees + if fail_fence { 0 } else { 3 }
            );
            assert_eq!(
                STATE_RELEASES.load(Relaxed),
                states + usize::from(!fail_fence)
            );
            assert_eq!(
                *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
                if fail_fence {
                    DeviceTransaction::Quarantined
                } else {
                    DeviceTransaction::Idle
                }
            );
        }

        unsafe { memory_info::release(memory) };
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn enumeration_retains_explicit_or_plugin_hardware_until_runtime_teardown() {
        unsafe extern "C" fn discover_fake(
            factory: *mut ort::OrtEpFactory,
            candidates: *const *const ort::OrtHardwareDevice,
            num: usize,
            out: *mut *mut ort::OrtEpDevice,
            _: usize,
            count: *mut usize,
        ) -> ort::OrtStatusPtr {
            if num > 1 {
                return status_error("fake factory expected at most one candidate");
            }
            let mut hw = ptr::null_mut();
            let api = unsafe { &*(*host::ort_api()).GetEpApi.unwrap()() };
            unsafe {
                if num == 0 {
                    let status = api.CreateHardwareDevice.unwrap()(
                        ort::OrtHardwareDeviceType_GPU,
                        4321,
                        7,
                        c"Fake".as_ptr(),
                        ptr::null(),
                        &mut hw,
                    );
                    if !status.is_null() {
                        return status;
                    }
                } else {
                    hw = (*candidates).cast_mut();
                }
                let (vendor, ordinal) = (hardware_vendor(hw), hardware_id(hw));
                let Ok(ordinal) = i32::try_from(ordinal) else {
                    return status_error("fake factory expected a signed allocator ordinal");
                };
                let status =
                    api.CreateEpDevice.unwrap()(factory, hw, ptr::null(), ptr::null(), out);
                if num == 0 {
                    api.ReleaseHardwareDevice.unwrap()(hw);
                }
                if !status.is_null() {
                    return status;
                }
                let mut info = ptr::null_mut();
                let status = memory_info::create(
                    c"Fake".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    vendor,
                    ordinal,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    64,
                    ort::OrtDeviceAllocator,
                    &mut info,
                );
                if !status.is_null() {
                    return status;
                }
                let status = api.EpDevice_AddAllocatorInfo.unwrap()(*out, info);
                memory_info::release(info);
                if !status.is_null() {
                    return status;
                }
                *count = 1;
                ptr::null_mut()
            }
        }
        let library: libloading::Library = libloading::os::unix::Library::this().into();
        let mut factory = ort::OrtEpFactory {
            GetSupportedDevices: Some(discover_fake),
            ..Default::default()
        };
        let runtime = PluginRuntime {
            initializer_owners: vec![],
            path: "fake-discovery".into(),
            lib: super::super::code::NativeCodeImage::new(library),
            factory: &mut factory,
            ep: ptr::null_mut(),
            release_factory: None,
            compute_infos: vec![],
            registered_device: None,
            device: None,
        };
        for (candidate, vendor, ordinal) in [
            (None, 4321, 7),
            (
                Some(PluginHardwareDevice::new(
                    ort::OrtHardwareDeviceType_GPU,
                    1234,
                    19,
                )),
                1234,
                19,
            ),
        ] {
            let registered = RegisteredDevice::open(&runtime, candidate).unwrap();
            assert_eq!(registered.hardware(), registered.device.hardware);
            assert_eq!(registered.ordinal(), ordinal);
            assert_eq!(unsafe { hardware_vendor(registered.hardware()) }, vendor);
            let info = registered.resolve(None).unwrap();
            let mut wrong = memory_info::identity(info).unwrap().0;
            wrong.id += 1;
            assert!(registered.resolve(Some(wrong)).is_none());
            let lifetime = memory_info::lifetime(info);
            drop(registered);
            assert!(lifetime.upgrade().is_none());
        }
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn compute_observes_the_flushed_stream_and_failed_flush_quarantines_it() {
        use std::sync::atomic::{AtomicBool, Ordering};

        #[repr(C)]
        struct FakeStream {
            table: ort::OrtSyncStreamImpl,
            seen_by_compute: bool,
            fail: bool,
            released: Arc<AtomicBool>,
        }
        unsafe extern "C" fn handle(raw: *mut ort::OrtSyncStreamImpl) -> *mut c_void {
            raw.cast()
        }
        unsafe extern "C" fn flush(raw: *mut ort::OrtSyncStreamImpl) -> ort::OrtStatusPtr {
            let stream = unsafe { &*raw.cast::<FakeStream>() };
            if !stream.seen_by_compute || stream.fail {
                status_error("fake stream did not complete")
            } else {
                ptr::null_mut()
            }
        }
        unsafe extern "C" fn release(raw: *mut ort::OrtSyncStreamImpl) {
            let stream = unsafe { Box::from_raw(raw.cast::<FakeStream>()) };
            stream.released.store(true, Ordering::Release);
        }
        let image: libloading::Library = libloading::os::unix::Library::this().into();
        let image = super::super::code::NativeCodeImage::new(image);
        let make_runtime = || {
            Arc::new(PluginRuntime {
                initializer_owners: vec![],
                path: "fake-stream".into(),
                lib: image.clone(),
                factory: ptr::null_mut(),
                ep: ptr::null_mut(),
                release_factory: None,
                compute_infos: vec![],
                registered_device: None,
                device: None,
            })
        };
        let runtime = make_runtime();
        let other_runtime = make_runtime();
        let mut no_stream =
            HostKernelContext::device(vec![], vec![], DeviceScratch::empty_for_test());
        let mut out = ptr::null_mut();
        // SAFETY: out is writable. An invalid descriptor is rejected before use.
        unsafe {
            no_stream
                .device_scratch()
                .request(ptr::null(), 1, None, &mut out)
        }
        .unwrap_err();
        assert!(matches!(
            finish_compute(&no_stream, 0, Ok(())),
            Err(SubmissionFailure::Quarantine(error)) if error.to_string().contains("scratch request failed")
        ));
        let submitted = invoke_device_compute(&mut no_stream, &runtime, 0, |_| unsafe {
            host::host_create_status(ort::ORT_INVALID_ARGUMENT, c"invalid index".as_ptr())
        });
        let Err(SubmissionFailure::Quarantine(error)) = finish_compute(&no_stream, 0, submitted)
        else {
            panic!("an invalid argument without a stream cannot prove completion");
        };
        let mut transaction = DeviceTransaction::Idle;
        let error = quarantine_submission(&mut transaction, no_stream, error);
        assert_eq!(transaction, DeviceTransaction::Quarantined);
        assert!(error.to_string().contains("invalid index"));

        for (fail, invalid) in [(false, false), (true, false), (false, true), (true, true)] {
            let released = Arc::new(AtomicBool::new(false));
            let raw = Box::into_raw(Box::new(FakeStream {
                table: ort::OrtSyncStreamImpl {
                    ort_version_supported: ort::ORT_API_VERSION,
                    GetHandle: Some(handle),
                    Flush: Some(flush),
                    Release: Some(release),
                    ..Default::default()
                },
                seen_by_compute: false,
                fail,
                released: released.clone(),
            }));
            let spec = TensorSpec {
                dtype: DataType::Float32,
                shape: vec![1],
                len: 4,
            };
            let output = spec
                .value(HostOrtValueStorage::Staging(
                    HostStaging::new(&staging_provider(), &spec).unwrap(),
                ))
                .unwrap();
            let mut context =
                HostKernelContext::device(vec![], vec![output], DeviceScratch::empty_for_test());
            context.stream = Some(Rc::new(InvocationStream {
                raw: raw.cast(),
                release,
                runtime: runtime.clone(),
            }));
            let stream = context.stream.as_ref().unwrap();
            assert!(
                stream
                    .validate_external_range_with(&other_runtime, 42, 4, || {
                        panic!("must not negotiate across runtimes")
                    })
                    .unwrap_err()
                    .to_string()
                    .contains("exact invocation runtime")
            );
            assert!(
                stream
                    .validate_external_device_range(&runtime, 42, 4)
                    .unwrap_err()
                    .to_string()
                    .contains("lacks external device range validation v1")
            );
            unsafe extern "C" fn validate(
                raw: *mut ort::OrtSyncStreamImpl,
                address: usize,
                bytes: usize,
            ) -> *mut ort::OrtStatus {
                let stream = unsafe { &*raw.cast::<FakeStream>() };
                if stream.table.GetHandle.is_some() && address == 42 && bytes == 4 {
                    ptr::null_mut()
                } else {
                    status_error("unexpected invocation range")
                }
            }
            assert!(
                stream
                    .validate_external_range_with(&runtime, 42, 4, || Some(validate))
                    .is_ok()
            );
            assert!(
                stream
                    .validate_external_range_with(&runtime, 42, 3, || Some(validate))
                    .unwrap_err()
                    .to_string()
                    .contains("unexpected invocation range")
            );
            let submitted = invoke_device_compute(&mut context, &runtime, 0, |context| unsafe {
                let api = &*host::ort_api();
                let mut sync = ptr::null_mut();
                let mut gpu = ptr::null_mut();
                assert!(api.KernelContext_GetSyncStream.unwrap()(context, &mut sync).is_null());
                assert!(
                    api.KernelContext_GetGPUComputeStream.unwrap()(context, &mut gpu).is_null()
                );
                assert_eq!(sync, raw.cast());
                assert_eq!(gpu, raw.cast());
                assert_eq!(api.SyncStream_GetHandle.unwrap()(sync), gpu);
                (*raw).seen_by_compute = true;
                if invalid {
                    host::host_create_status(ort::ORT_INVALID_ARGUMENT, c"invalid index".as_ptr())
                } else {
                    ptr::null_mut()
                }
            });
            let (result, counters) =
                PluginDeviceIo::measure(|| finish_compute(&context, 0, submitted));
            assert_eq!(counters.flush.calls, 1);
            assert_eq!(counters.flush.failures, u64::from(fail));
            if fail {
                let mut quarantined = DeviceTransaction::Idle;
                let Err(SubmissionFailure::Quarantine(error)) = result else {
                    panic!("failed fence must reject completion");
                };
                let error = quarantine_submission(&mut quarantined, context, error);
                assert_eq!(quarantined, DeviceTransaction::Quarantined);
                assert!(error.to_string().contains("OrtSyncStreamImpl.Flush"));
                if invalid {
                    assert!(error.to_string().contains("invalid index"));
                }
                assert!(!released.load(Ordering::Acquire));
            } else {
                if invalid {
                    let Err(SubmissionFailure::Retire(error)) = result else {
                        panic!("bad input must retire after a successful fence");
                    };
                    assert!(error.to_string().contains("invalid index"));
                } else {
                    assert!(result.is_ok());
                }
                drop(context);
                assert!(released.load(Ordering::Acquire));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn opaque_device_binding_keeps_exact_plan_alive_and_checks_extent() {
        unsafe extern "C" fn free(_: *mut ort::OrtAllocator, _: *mut c_void) {}
        unsafe extern "C" fn release(_: *mut ort::OrtEpFactory, _: *mut ort::OrtAllocator) {}

        let mut info = ptr::null_mut();
        assert!(
            unsafe {
                memory_info::create(
                    c"Fake device".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    123,
                    7,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    64,
                    ort::OrtDeviceAllocator,
                    &mut info,
                )
            }
            .is_null()
        );
        let image: libloading::Library = libloading::os::unix::Library::this().into();
        let image = super::super::code::NativeCodeImage::new(image);
        let runtime = || {
            Arc::new(PluginRuntime {
                initializer_owners: vec![],
                path: "fake-device".into(),
                lib: image.clone(),
                factory: ptr::null_mut(),
                ep: ptr::null_mut(),
                release_factory: None,
                compute_infos: vec![],
                registered_device: None,
                device: Some(DeviceBoundary::new(info, false, DeviceAccess::Resident)),
            })
        };
        let owner = runtime();
        let weak = Arc::downgrade(&owner);
        let token = ptr::dangling_mut::<u8>().cast();
        let buffer = |len| DeviceBuffer {
            token,
            len,
            info,
            allocator: Rc::new(DeviceAllocator {
                raw: ptr::null_mut(),
                release,
                free,
                runtime: owner.clone(),
            }),
        };
        let spec = TensorSpec {
            dtype: DataType::Float32,
            shape: vec![1],
            len: 4,
        };
        assert!(buffer(4).bind(&runtime(), &spec).is_err());
        assert!(buffer(8).bind(&owner, &spec).is_err());
        let value = buffer(4).bind(&owner, &spec).unwrap();
        assert_eq!(value.memory_info(), info);
        assert!(
            matches!(&value.storage, HostOrtValueStorage::Device(storage) if storage.token == token)
        );
        drop(owner);
        assert!(weak.upgrade().is_some());
        drop(value);
        assert!(weak.upgrade().is_none());
        unsafe { memory_info::release(info) };
    }

    #[test]
    fn registration_resolves_default_and_rejects_alignment_mismatch() {
        let hardware = Arc::new(Hardware {
            kind: ort::OrtHardwareDeviceType_GPU,
            vendor: 123,
            id: 7,
            metadata: None,
        });
        let hardware_ptr = ptr::from_ref(hardware.as_ref()).cast();
        let mut factory = ort::OrtEpFactory::default();
        let factory = ptr::from_mut(&mut factory);
        DISCOVERY.with_borrow_mut(|slot| {
            *slot = Some(Discovery {
                factory,
                hardware: hardware_ptr,
                virtual_hardware: None,
                devices: HashMap::new(),
            });
        });
        let mut device = ptr::null_mut();
        let mut info = ptr::null_mut();
        // SAFETY: all pointers are live test fixtures in this synchronous registration.
        unsafe {
            assert!(
                create_ep_device(factory, hardware_ptr, ptr::null(), ptr::null(), &mut device)
                    .is_null()
            );
            assert!(
                memory_info::create(
                    c"Test GPU".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    123,
                    7,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    64,
                    ort::OrtDeviceAllocator,
                    &mut info,
                )
                .is_null()
            );
            assert!(add_allocator_info(device, info).is_null());
        }
        let mut discovery = DISCOVERY.with_borrow_mut(Option::take).unwrap();
        let registration = RegisteredDevice {
            hardware,
            device: discovery.adopt(device).unwrap(),
        };
        let mut actual = memory_info::identity(info).unwrap().0;
        assert_eq!(registration.ordinal(), 7);
        let copied = registration.resolve(None).unwrap();
        assert_ne!(copied, info.cast_const());
        assert_eq!(memory_info::identity(copied), memory_info::identity(info));
        assert_eq!(registration.resolve(Some(actual)), Some(copied));
        actual.alignment = 32;
        assert!(registration.resolve(Some(actual)).is_none());
        let lifetime = memory_info::lifetime(copied);
        drop(registration);
        assert!(lifetime.upgrade().is_none());
        assert!(memory_info::identity(info).is_some());
        unsafe { memory_info::release(info) };
    }

    #[test]
    fn two_registrations_do_not_free_each_other_or_the_caller_descriptor() {
        let hardware = cpu_hardware_device();
        let factory = &mut ort::OrtEpFactory::default();
        let factory = ptr::from_mut(factory);
        DISCOVERY.with_borrow_mut(|slot| {
            *slot = Some(Discovery {
                factory,
                hardware,
                virtual_hardware: None,
                devices: HashMap::new(),
            });
        });
        let mut info = ptr::null_mut();
        let mut handles = [ptr::null_mut(); 2];
        unsafe {
            assert!(
                memory_info::create(
                    c"Fake".as_ptr(),
                    ort::OrtMemoryInfoDeviceType_GPU,
                    123,
                    0,
                    ort::OrtDeviceMemoryType_DEFAULT,
                    64,
                    ort::OrtDeviceAllocator,
                    &mut info,
                )
                .is_null()
            );
            for handle in &mut handles {
                assert!(
                    create_ep_device(factory, hardware, ptr::null(), ptr::null(), handle).is_null()
                );
                assert!(add_allocator_info(*handle, info).is_null());
            }
        }
        let copies = DISCOVERY.with_borrow(|slot| {
            handles.map(|handle| {
                slot.as_ref().unwrap().devices[&handle]
                    .allocators
                    .as_ref()
                    .unwrap()[0]
                    .as_ptr()
            })
        });
        assert_ne!(copies[0], copies[1]);
        let lifetimes = copies.map(memory_info::lifetime);
        unsafe { release_ep_device(handles[0]) };
        assert!(lifetimes[0].upgrade().is_none());
        assert!(lifetimes[1].upgrade().is_some());
        assert_eq!(
            memory_info::identity(copies[1]),
            memory_info::identity(info)
        );
        drop(DISCOVERY.with_borrow_mut(Option::take));
        assert!(lifetimes[1].upgrade().is_none());
        assert!(memory_info::identity(info).is_some());
        unsafe { memory_info::release(info) };
    }

    #[test]
    fn device_discovery_accepts_empty_ort_dictionaries_but_not_configuration() {
        let hardware = cpu_hardware_device();
        let mut factory = ort::OrtEpFactory::default();
        let factory = ptr::from_mut(&mut factory);
        DISCOVERY.with_borrow_mut(|slot| {
            *slot = Some(Discovery {
                factory,
                hardware,
                virtual_hardware: None,
                devices: HashMap::new(),
            });
        });
        let empty = HostKeyValuePairs::new();
        let mut nonempty = HostKeyValuePairs::new();
        nonempty.insert(c"mode".into(), c"unsupported".into());
        let mut live = ptr::null_mut();
        // SAFETY: All dictionaries and the registered hardware outlive CreateEpDevice.
        unsafe {
            assert!(
                create_ep_device(factory, hardware, empty.as_ort(), empty.as_ort(), &mut live)
                    .is_null()
            );
            for (metadata, options) in [
                (empty.as_ort(), nonempty.as_ort()),
                (nonempty.as_ort(), empty.as_ort()),
            ] {
                let mut rejected = live;
                let status = create_ep_device(factory, hardware, metadata, options, &mut rejected);
                assert!(!status.is_null());
                assert!(rejected.is_null());
                host::release_status(status);
            }
        }
        assert!(
            DISCOVERY
                .with_borrow_mut(Option::take)
                .unwrap()
                .adopt(live)
                .is_some()
        );
    }

    #[test]
    fn release_ep_device_retires_pending_handle_without_reusing_it() {
        let hardware = cpu_hardware_device();
        let mut factory = ort::OrtEpFactory::default();
        let factory = ptr::from_mut(&mut factory);
        DISCOVERY.with_borrow_mut(|slot| {
            *slot = Some(Discovery {
                factory,
                hardware,
                virtual_hardware: None,
                devices: HashMap::new(),
            });
        });
        let mut released = ptr::null_mut();
        let mut live = ptr::null_mut();
        unsafe {
            let api = &*host::ort_api();
            let ep = &*api.GetEpApi.unwrap()();
            let create = ep.CreateEpDevice.unwrap();
            let release = ep.ReleaseEpDevice.unwrap();
            assert!(create(factory, hardware, ptr::null(), ptr::null(), &mut released).is_null());
            release(released);
            assert!(create(factory, hardware, ptr::null(), ptr::null(), &mut live).is_null());
            assert_ne!(released, live);
            release(released);
            let status = ep.EpDevice_AddAllocatorInfo.unwrap()(
                released,
                memory_info::host_cpu_memory_info(),
            );
            assert!(!status.is_null());
            host::release_status(status);
        }
        let mut discovery = DISCOVERY.with_borrow_mut(Option::take).unwrap();
        assert!(discovery.adopt(released).is_none());
        assert!(discovery.adopt(live).is_some());
        assert!(discovery.adopt(live).is_none());
    }

    #[test]
    fn upload_readback_exposes_only_the_source_then_the_initialized_destination() {
        use std::cell::Cell;

        let spec = |dtype: DataType, count: usize| TensorSpec {
            dtype,
            shape: vec![count],
            len: count * dtype.byte_size(),
        };
        let destination = spec(DataType::Float32, 4);
        let target = UploadReadback(&destination);
        let before = STAGING_ALLOCS.with(Cell::get);
        for invalid in [
            spec(DataType::Float32, 0),
            spec(DataType::Float32, 5),
            spec(DataType::Int32, 2),
        ] {
            let error = target
                .prepare_readback(&invalid, &staging_provider(), None)
                .err()
                .unwrap();
            assert!(error.to_string().contains("nonempty source"), "{error}");
        }
        assert_eq!(STAGING_ALLOCS.with(Cell::get), before);
        let host = target
            .prepare_readback(&spec(DataType::Float32, 2), &staging_provider(), None)
            .unwrap();
        assert_eq!(host.byte_len(), 8);
        let HostOrtValueStorage::Staging(staging) = &host.storage else {
            unreachable!();
        };
        let ptr = staging.ptr();
        // SAFETY: the simulated synchronous readback initializes the exposed
        // source bytes. No reference to the allocation survives this write.
        unsafe { ptr.write_bytes(0x5a, 8) };
        let complete = target.finish(host);
        assert_eq!(complete.ptr(), ptr);
        assert_eq!(complete.len(), 16);
        // SAFETY: the owned range was zeroed before the mock copy above.
        let bytes = unsafe { std::slice::from_raw_parts(complete.ptr(), complete.len()) };
        assert_eq!(bytes[..8], [0x5a; 8]);
        assert_eq!(bytes[8..], [0; 8]);
        assert_eq!(STAGING_ALLOCS.with(Cell::get), before + 1);
    }

    #[test]
    fn input_workspace_rejects_foreign_or_short_backing_and_hides_spare_bytes() {
        let provider = staging_provider();
        let spec = |count| TensorSpec {
            dtype: DataType::Float32,
            shape: vec![count],
            len: count * 4,
        };
        let dest = spec(4);
        let target = UploadReadback(&dest);
        for workspace in [
            DeviceInputWorkspace::reserve(&staging_provider(), 32).unwrap(),
            DeviceInputWorkspace::reserve(&provider, 8).unwrap(),
        ] {
            let reason = target
                .prepare_readback(&spec(2), &provider, Some(workspace))
                .err()
                .unwrap();
            assert!(
                reason.to_string().contains("Reserve the largest input"),
                "{reason}"
            );
        }
        let mut workspace = DeviceInputWorkspace::reserve(&provider, 32).unwrap();
        workspace.0.as_bytes_mut().fill(0x5a);
        let host = target
            .prepare_readback(&spec(2), &provider, Some(workspace))
            .unwrap();
        assert_eq!(host.byte_len(), 8);
        let staged = target.finish(host);
        assert_eq!(staged.capacity(), 32);
        assert_eq!(staged.len(), 16);
        assert_eq!(&staged.as_bytes()[8..], &[0; 8]);
    }

    #[test]
    fn fixed_readback_borrows_the_full_workspace_but_exposes_only_the_frame() {
        use std::cell::Cell;

        let transfers = SyncTransfers::new(&staging_provider());
        let owner = HostStaging::refill(&transfers.host, None, &[42; 64], 8).unwrap();
        let address = owner.ptr();
        transfers.staging.set(Some(owner));
        let target = WorkspaceReadback(&transfers);
        let before = STAGING_ALLOCS.with(Cell::get);
        for len in [64, 4, 32, 8, 64] {
            let frame = TensorSpec {
                dtype: DataType::Float32,
                shape: vec![len / 4],
                len,
            };
            let host = target.prepare_readback(&frame, &transfers.host).unwrap();
            assert!(transfers.staging.take().is_none());
            assert_eq!(host.byte_len(), len);
            let HostOrtValueStorage::Staging(range) = &host.storage else {
                panic!("readback must own its workspace")
            };
            assert_eq!(range.ptr(), address);
            // SAFETY: emulate a completed full copy into this exclusive range.
            unsafe { range.ptr().write_bytes(7, len) };
            let staged = target.finish(host);
            assert_eq!(staged.len(), len);
            assert_eq!(staged.as_bytes(), vec![7; len]);
            assert_eq!(staged.capacity(), 64);
            transfers.staging.set(Some(staged));
        }
        assert_eq!(STAGING_ALLOCS.with(Cell::get), before);
    }

    #[test]
    fn refill_staging_reuses_the_largest_extent_and_alignment_across_ports() {
        let host = staging_provider();
        let mut stage = HostStaging::new(
            &host,
            &TensorSpec {
                dtype: DataType::Uint8,
                shape: vec![3],
                len: 3,
            },
        )
        .unwrap();
        stage = HostStaging::refill(&host, Some(stage), &[1; 33], 1).unwrap();
        stage = HostStaging::refill(&host, Some(stage), &[2; 8], 8).unwrap();
        let ptr = stage.ptr();
        assert_eq!(ptr.align_offset(8), 0);
        for (len, align) in [(33, 1), (8, 8), (16, 4), (3, 1)] {
            let bytes = vec![len as u8; len];
            stage = HostStaging::refill(&host, Some(stage), &bytes, align).unwrap();
            assert_eq!(stage.ptr(), ptr);
            assert_eq!(stage.len(), len);
            assert_eq!(stage.capacity(), 33);
            assert_eq!(unsafe { std::slice::from_raw_parts(ptr, len) }, bytes);
        }
    }

    #[test]
    fn staging_payload_is_writable_via_the_transfer_abi() {
        let spec = TensorSpec {
            dtype: DataType::Float32,
            shape: vec![1],
            len: 4,
        };
        let owner = HostStaging::new(&staging_provider(), &spec).unwrap();
        let mut value = spec.value(HostOrtValueStorage::Staging(owner)).unwrap();
        let value_ptr = ptr::from_mut(&mut value).cast();
        unsafe {
            let api = &*host::ort_api();
            let mut data = ptr::null();
            let mut write = ptr::null_mut();
            assert!(api.GetTensorData.unwrap()(value_ptr, &mut data).is_null());
            data.cast_mut().cast::<f32>().write(91.0);
            assert!(api.GetTensorMutableData.unwrap()(value_ptr, &mut write).is_null());
            assert_eq!(write.cast_const(), data);
            assert_eq!(write.cast::<f32>().read(), 91.0);
        }
    }

    #[test]
    fn device_partition_resolves_independent_past_and_successor_extents() {
        use nxrt_ir::{Node, NodeId, static_shape};
        let mut graph = Graph::new();
        let past = graph.intern_symbol("past");
        let present = graph.intern_symbol("present");
        let state_shape = |length| vec![Dim::Static(1), Dim::Symbolic(length), Dim::Static(2)];
        let input = graph.create_named_value("past", DataType::Float32, state_shape(past));
        let token = graph.create_named_value("token", DataType::Float32, static_shape([1, 1, 2]));
        let output = graph.create_named_value("present", DataType::Float32, state_shape(present));
        graph.set_inputs(vec![input, token]);
        graph.set_outputs(vec![output]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Concat",
            vec![Some(input), Some(token)],
            vec![output],
        ));

        assert!(Partition::new(&graph).is_err());
        let template = PartitionTemplate::new(&graph).unwrap();
        assert!(matches!(
            template.resolve(&HashMap::from([(past, 3)]), true),
            Err(error) if error.to_string().contains("\"present\"") && error.to_string().contains("axis 1")
        ));
        let resolved = template
            .resolve(&HashMap::from([(past, 3), (present, 4)]), true)
            .unwrap();
        assert_eq!(resolved.inputs[0].shape, [1, 3, 2]);
        assert_eq!(resolved.inputs[1].shape, [1, 1, 2]);
        assert_eq!(resolved.outputs[0].shape, [1, 4, 2]);
        assert_eq!((resolved.inputs[0].len, resolved.outputs[0].len), (24, 32));
        for (past_extent, present_extent, allow_empty_inputs) in
            [(0, 4, false), (usize::MAX, 4, true), (3, 0, true)]
        {
            assert!(matches!(
                template.resolve(
                    &HashMap::from([(past, past_extent), (present, present_extent)]),
                    allow_empty_inputs,
                ),
                Err(error) if error.to_string().contains("empty or oversized")
            ));
        }
    }

    #[test]
    fn device_attention_boundary_accepts_absent_mask_for_empty_and_growing_kv() {
        use nxrt_ir::{Node, NodeId, static_shape};
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let sequence = graph.intern_symbol("sequence");
        let past = graph.intern_symbol("past");
        let present = graph.intern_symbol("present");
        let sequence_shape =
            |width| vec![Dim::Static(1), Dim::Symbolic(sequence), Dim::Static(width)];
        let kv_shape = |extent| {
            vec![
                Dim::Static(1),
                Dim::Static(3),
                Dim::Symbolic(extent),
                Dim::Static(64),
            ]
        };
        let q = graph.create_named_value("q", DataType::Float32, sequence_shape(576));
        let k = graph.create_named_value("k", DataType::Float32, sequence_shape(192));
        let v = graph.create_named_value("v", DataType::Float32, sequence_shape(192));
        let past_k = graph.create_named_value("past_k", DataType::Float32, kv_shape(past));
        let past_v = graph.create_named_value("past_v", DataType::Float32, kv_shape(past));
        let y = graph.create_named_value("y", DataType::Float32, sequence_shape(576));
        let present_k = graph.create_named_value("present_k", DataType::Float32, kv_shape(present));
        let present_v = graph.create_named_value("present_v", DataType::Float32, kv_shape(present));
        let mask =
            graph.create_named_value("unbound_mask", DataType::Bool, static_shape([1, 1, 1, 1]));
        graph.set_inputs(vec![q, k, v, past_k, past_v]);
        graph.set_outputs(vec![y, present_k, present_v]);
        let node = |mask| {
            Node::new(
                NodeId(0),
                "Attention",
                vec![Some(q), Some(k), Some(v), mask, Some(past_k), Some(past_v)],
                vec![y, present_k, present_v],
            )
        };
        graph.insert_node(node(None));
        let template = PartitionTemplate::new(&graph).unwrap();
        for (s, p, t) in [(3, 0, 3), (1, 3, 4)] {
            let resolved = template
                .resolve(
                    &HashMap::from([(sequence, s), (past, p), (present, t)]),
                    true,
                )
                .unwrap();
            assert_eq!(resolved.input_count(), 5);
            assert_eq!(resolved.output_count(), 3);
            assert_eq!(resolved.inputs[3].shape, [1, 3, p, 64]);
            assert_eq!(resolved.inputs[4].shape, [1, 3, p, 64]);
            assert_eq!(resolved.outputs[0].shape, [1, s, 576]);
            assert_eq!(resolved.outputs[1].shape, [1, 3, t, 64]);
            assert_eq!(resolved.outputs[2].shape, [1, 3, t, 64]);
        }
        graph.replace_node(NodeId(0), node(Some(mask)));
        assert!(matches!(
            PartitionTemplate::new(&graph),
            Err(error) if error.to_string().contains("outside the explicit Device partition")
        ));
    }

    #[test]
    fn device_partition_requires_distinct_separate_outputs() {
        use nxrt_ir::{Node, NodeId, static_shape};
        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
        assert!(Partition::new(&graph).is_ok());
        graph.add_output(x);
        assert!(
            matches!(Partition::new(&graph), Err(e) if e.to_string().contains("separate outputs"))
        );
        let z = graph.create_named_value("z", DataType::Float32, static_shape([2]));
        graph.insert_node(Node::new(NodeId(1), "Identity", vec![Some(x)], vec![z]));
        graph.set_outputs(vec![z, y]);
        assert_eq!(Partition::new(&graph).unwrap().output_count(), 2);
        graph.set_outputs(vec![z, z]);
        assert!(Partition::new(&graph).is_err());
        graph.set_outputs(vec![x]);
        assert!(
            matches!(Partition::new(&graph), Err(e) if e.to_string().contains("separate outputs"))
        );
    }
}
