use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::sync::Arc;

use libloading::Library;
use nxrt_ep_api::{
    EpError, Result,
    device_recording::{DeviceRecording, ReplaySubmission},
};

use crate::ffi::{load_library, symbol};

pub(crate) type Handle = *mut c_void;

// ROCm's hipKernelNodeParams uses dim3 (three unsigned ints), not a pointer.
#[repr(C)]
struct GraphKernelParams {
    block_dim: [c_uint; 3],
    extra: *mut Handle,
    function: Handle,
    grid_dim: [c_uint; 3],
    args: *mut Handle,
    shared_bytes: c_uint,
}

#[derive(Clone, Copy)]
pub(crate) struct GraphApi {
    create: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    add_kernel: unsafe extern "C" fn(
        *mut Handle,
        Handle,
        *const Handle,
        usize,
        *const GraphKernelParams,
    ) -> c_int,
    instantiate:
        unsafe extern "C" fn(*mut Handle, Handle, *mut Handle, *mut c_char, usize) -> c_int,
    launch: unsafe extern "C" fn(Handle, Handle) -> c_int,
    destroy_exec: unsafe extern "C" fn(Handle) -> c_int,
    destroy_graph: unsafe extern "C" fn(Handle) -> c_int,
}

pub(crate) struct InvocationGraph {
    graph_api: GraphApi,
    device: Arc<HipDevice>,
    kernels: Vec<Arc<HipKernel>>,
    graph: Handle,
    tail: Handle,
    exec: Handle,
    mask: Option<NonNull<c_void>>,
    aggregate: bool,
    replay: Option<ReplayRecording>,
}

type UpdateGraphKernel = unsafe extern "C" fn(Handle, Handle, *const GraphKernelParams) -> c_int;

struct ReplayRecording {
    binding: ReplaySubmission,
    update: UpdateGraphKernel,
    nodes: Vec<(Handle, Handle)>,
    cursor: usize,
}

// SAFETY: All driver operations select the retained device, only exclusively
// borrowed state records or submits, and pending work retains the entire owner.
unsafe impl Send for InvocationGraph {}

impl InvocationGraph {
    pub(crate) fn is_retained(&self) -> bool {
        self.replay.is_some()
    }

    pub(crate) fn matches_submission(&self, binding: ReplaySubmission) -> bool {
        self.replay
            .as_ref()
            .is_some_and(|replay| replay.binding == binding)
    }

    fn new(
        kernel: &Arc<HipKernel>,
        graph_api: GraphApi,
        mask: Option<NonNull<c_void>>,
        aggregate: bool,
    ) -> Result<Self> {
        let mut graph = Self {
            graph_api,
            device: kernel.device.clone(),
            kernels: Vec::new(),
            graph: ptr::null_mut(),
            tail: ptr::null_mut(),
            exec: ptr::null_mut(),
            mask,
            aggregate,
            replay: None,
        };
        let device = &kernel.device;
        let _guard = aggregate.then(|| device.select()).transpose()?;
        // SAFETY: The output is writable and the owning device is selected.
        device.api.check(
            unsafe { (graph_api.create)(&mut graph.graph, 0) },
            "hipGraphCreate",
            device.ordinal,
        )?;
        if graph.graph.is_null() {
            return Err(EpError::KernelFailed(
                "hipGraphCreate returned no graph; restore the AMD HIP runtime and recreate the session".into(),
            ));
        }
        Ok(graph)
    }

    pub(crate) fn for_partition(
        kernel: &Arc<HipKernel>,
        graph_api: GraphApi,
        stream: std::num::NonZeroUsize,
    ) -> Result<Box<dyn DeviceRecording>> {
        if kernel.device.stream().addr() != stream.get() {
            return Err(EpError::KernelFailed(
                "AMD aggregate recording requires the exact compiled provider HIP stream; recreate the strict Device plan with the owning factory".into(),
            ));
        }
        Ok(Box::new(Self::new(kernel, graph_api, None, true)?))
    }

    pub(crate) fn from_recording(recording: &mut dyn DeviceRecording) -> Result<&mut Self> {
        (recording as &mut dyn std::any::Any)
            .downcast_mut::<Self>()
            .ok_or_else(|| EpError::KernelFailed(
                "AMD graph entry received a recorder from a different provider; recompile the strict Device partition".into(),
            ))
    }

    // SAFETY: params address a function in `kernel`'s module and match its ABI.
    unsafe fn add(
        &mut self,
        kernel: &Arc<HipKernel>,
        params: &GraphKernelParams,
        stage: &str,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.device, &kernel.device) {
            return Err(EpError::KernelFailed(format!(
                "cannot record AMD {stage} on this graph: use the same provider stream"
            )));
        }
        let device = &self.device;
        let _guard = self.aggregate.then(|| device.select()).transpose()?;
        if !self.exec.is_null() {
            let Some(replay) = self.replay.as_mut() else {
                return Err(EpError::KernelFailed(format!(
                    "cannot update AMD {stage} without a certified retained Device slot"
                )));
            };
            let Some(&(node, function)) = replay.nodes.get(replay.cursor) else {
                return Err(EpError::KernelFailed(format!(
                    "retained AMD graph received an extra {stage} entry; rebuild the original compiled plan"
                )));
            };
            if function != params.function {
                return Err(EpError::KernelFailed(format!(
                    "retained AMD graph function changed at entry {} ({stage}); rebuild the original compiled plan",
                    replay.cursor
                )));
            }
            // SAFETY: The previously fenced executable and its original node
            // are live; HIP copies the checked parameters for that same function.
            let status = unsafe { (replay.update)(self.exec, node, params) };
            replay.cursor += 1;
            return self.check(status, "hipGraphExecKernelNodeSetParams", stage);
        }
        if !self
            .kernels
            .iter()
            .any(|pinned| Arc::ptr_eq(pinned, kernel))
        {
            self.kernels.push(kernel.clone());
        }
        let (deps, count) = if self.tail.is_null() {
            (ptr::null(), 0)
        } else {
            (ptr::from_ref(&self.tail), 1)
        };
        let mut node = ptr::null_mut();
        self.check(
            unsafe { (self.graph_api.add_kernel)(&mut node, self.graph, deps, count, params) },
            "hipGraphAddKernelNode",
            stage,
        )?;
        if node.is_null() {
            return Err(EpError::KernelFailed(format!(
                "hipGraphAddKernelNode returned no node for AMD {stage}; restore the HIP runtime and recreate the session"
            )));
        }
        self.tail = node;
        if let Some(replay) = &mut self.replay {
            replay.nodes.push((node, params.function));
            replay.cursor += 1;
        }
        Ok(())
    }

    fn check(&self, status: c_int, operation: &str, stage: &str) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let device = &self.device;
        device
            .api
            .check(status, &format!("{operation} ({stage})"), device.ordinal)
    }

    fn instantiate_selected(&mut self, stage: &str) -> Result<()> {
        if self.tail.is_null() || !self.exec.is_null() {
            return Err(EpError::KernelFailed(format!(
                "cannot enqueue AMD {stage}: record the complete graph and submit it only once"
            )));
        }
        // SAFETY: Every node and any private mask scratch are owned by this
        // invocation; the strict Device caller pins the boundary bindings.
        let status = unsafe {
            (self.graph_api.instantiate)(
                &mut self.exec,
                self.graph,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            )
        };
        self.check(status, "hipGraphInstantiate", stage)?;
        if self.exec.is_null() {
            return Err(EpError::KernelFailed(format!(
                "hipGraphInstantiate returned no executable for AMD {stage}; restore the HIP runtime and recreate the session"
            )));
        }
        Ok(())
    }

    // SAFETY: Select the owning device, instantiate, and retain this owner
    // with all its bound storage until completion or permanent quarantine.
    unsafe fn launch_selected(&self, stage: &str) -> Result<()> {
        self.check(
            unsafe { (self.graph_api.launch)(self.exec, self.device.stream()) },
            "hipGraphLaunch",
            stage,
        )
    }

    fn submit(mut self, stage: &str) -> Result<()> {
        self.instantiate_selected(stage)?;
        // SAFETY: this owner and the strictly owned bindings remain live
        // through the fence or are quarantined on unconfirmed completion.
        let launch = unsafe { self.launch_selected(stage) };
        if let Err(fence) = self.device.synchronize_selected() {
            let _retained = std::mem::ManuallyDrop::new(self);
            return Err(EpError::KernelFailed(format!(
                "AMD HIP graph completion for {stage} is unknown ({fence}); its bindings must be quarantined and the process restarted"
            )));
        }
        launch
    }
}

impl DeviceRecording for InvocationGraph {
    unsafe fn begin_replay(&mut self, binding: ReplaySubmission) -> Result<()> {
        if !self.aggregate || binding.stream != self.device.stream().addr() {
            return Err(EpError::KernelFailed(
                "retained AMD recording requires the exact aggregate HIP stream; recreate the owning Device plan".into(),
            ));
        }
        if let Some(replay) = &mut self.replay {
            let old = replay.binding;
            if binding.plan != old.plan
                || binding.slot != old.slot
                || binding.generation <= old.generation
                || replay.cursor != replay.nodes.len()
                || self.exec.is_null()
            {
                return Err(EpError::KernelFailed(
                    "retained AMD replay slot, plan, or generation changed unexpectedly; discard the recording and recreate the Device slot".into(),
                ));
            }
            replay.binding = binding;
            replay.cursor = 0;
        } else {
            if !self.tail.is_null() || !self.exec.is_null() {
                return Err(EpError::KernelFailed(
                    "cannot promote a per-invocation AMD graph to retained replay; prepare a fresh Device slot".into(),
                ));
            }
            // SAFETY: Resolve the exact ROCm ABI from the retained HIP image.
            let update =
                unsafe { symbol(&self.device.api.library, c"hipGraphExecKernelNodeSetParams")? };
            self.replay = Some(ReplayRecording {
                binding,
                update,
                nodes: Vec::new(),
                cursor: 0,
            });
        }
        Ok(())
    }

    unsafe fn enqueue(&mut self) -> Result<()> {
        let device = self.device.clone();
        let _guard = device.select()?;
        let stage = "aggregate masked Flash partition";
        if let Some(replay) = &self.replay
            && (replay.cursor == 0 || replay.cursor != replay.nodes.len())
        {
            return Err(EpError::KernelFailed(
                "retained AMD graph did not validate every recorded entry; do not replay a partial plan".into(),
            ));
        }
        if self.exec.is_null() {
            self.instantiate_selected(stage)?;
        } else if self.replay.is_none() {
            return Err(EpError::KernelFailed(
                "AMD invocation-local graph may only be enqueued once; prepare a retained slot for replay".into(),
            ));
        }
        // SAFETY: The adapter retains State and all routed backing through the
        // exact stream's final fence or quarantines the submission.
        unsafe { self.launch_selected(stage) }
    }
}

impl Drop for InvocationGraph {
    fn drop(&mut self) {
        let device = &self.device;
        // Each region caller already holds its device guard through retirement.
        // Aggregate retirement comes later from Native's ReleaseState instead.
        let _guard = match self.aggregate.then(|| device.select()).transpose() {
            Ok(guard) => guard,
            Err(error) => {
                tracing::error!(%error, "AMD HIP graph retirement could not select its owning device");
                return;
            }
        };
        // SAFETY: All callers either never submitted this graph or received
        // successful stream completion before releasing the owner.
        for (handle, destroy, label) in [
            (
                self.exec,
                self.graph_api.destroy_exec,
                "hipGraphExecDestroy",
            ),
            (self.graph, self.graph_api.destroy_graph, "hipGraphDestroy"),
        ] {
            if !handle.is_null()
                && let Err(error) =
                    device
                        .api
                        .check(unsafe { destroy(handle) }, label, device.ordinal)
            {
                tracing::error!(%error, "AMD invocation HIP graph teardown failed");
            }
        }
        // SAFETY: The scratch owner is private to the completed or
        // unsubmitted graph and is released exactly once.
        if let Some(mask) = self.mask
            && let Err(error) = unsafe { device.free(mask.as_ptr()) }
        {
            tracing::error!(%error, "AMD invocation HIP mask release failed");
        }
    }
}

pub(crate) fn mask_conversion_grid(elements: usize) -> Result<u32> {
    u32::try_from(elements.div_ceil(256))
        .ok()
        .filter(|n| *n != 0 && n.checked_mul(256).is_some())
        .ok_or_else(|| EpError::KernelFailed(
            "AMD masked Flash mask conversion exceeds HIP launch limits; reduce batch or sequence".into()
        ))
}

#[derive(Clone, Copy)]
#[repr(i32)]
pub(crate) enum CopyKind {
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
}

pub(crate) enum CopyFailure {
    Settled(EpError),
    CompletionUnknown(EpError),
}

struct HipApi {
    library: Library,
    get_device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    set_device: unsafe extern "C" fn(c_int) -> c_int,
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    malloc: unsafe extern "C" fn(*mut Handle, usize) -> c_int,
    free: unsafe extern "C" fn(Handle) -> c_int,
    stream_create_with_flags: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    stream_destroy: unsafe extern "C" fn(Handle) -> c_int,
    stream_synchronize: unsafe extern "C" fn(Handle) -> c_int,
    memcpy_async: unsafe extern "C" fn(Handle, *const c_void, usize, CopyKind, Handle) -> c_int,
    module_load_data: unsafe extern "C" fn(*mut Handle, *const c_void) -> c_int,
    module_unload: unsafe extern "C" fn(Handle) -> c_int,
    module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int,
    module_launch_kernel: unsafe extern "C" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut Handle,
        *mut Handle,
    ) -> c_int,
}

impl HipApi {
    fn load(path: &Path) -> Result<Self> {
        let library = load_library(path)?;
        // SAFETY: These signatures match the ROCm HIP runtime C ABI.
        unsafe {
            Ok(Self {
                get_device_count: symbol(&library, c"hipGetDeviceCount")?,
                get_device: symbol(&library, c"hipGetDevice")?,
                set_device: symbol(&library, c"hipSetDevice")?,
                error_string: symbol(&library, c"hipGetErrorString")?,
                malloc: symbol(&library, c"hipMalloc")?,
                free: symbol(&library, c"hipFree")?,
                stream_create_with_flags: symbol(&library, c"hipStreamCreateWithFlags")?,
                stream_destroy: symbol(&library, c"hipStreamDestroy")?,
                stream_synchronize: symbol(&library, c"hipStreamSynchronize")?,
                memcpy_async: symbol(&library, c"hipMemcpyAsync")?,
                module_load_data: symbol(&library, c"hipModuleLoadData")?,
                module_unload: symbol(&library, c"hipModuleUnload")?,
                module_get_function: symbol(&library, c"hipModuleGetFunction")?,
                module_launch_kernel: symbol(&library, c"hipModuleLaunchKernel")?,
                library,
            })
        }
    }

    fn visible_ordinal(&self, ordinal: u32) -> Result<c_int> {
        let ordinal = c_int::try_from(ordinal).map_err(|_| {
            EpError::KernelFailed(format!(
                "AMD GPU ordinal {ordinal} exceeds the HIP ordinal range; select a visible GPU"
            ))
        })?;
        let mut count = 0;
        // SAFETY: The output pointer is writable, and the library remains loaded.
        self.check(
            unsafe { (self.get_device_count)(&mut count) },
            "hipGetDeviceCount",
            ordinal,
        )?;
        if ordinal >= count {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU ordinal {ordinal} is unavailable ({count} visible); select a visible ROCm GPU"
            )));
        }
        Ok(ordinal)
    }

    fn check(&self, status: c_int, operation: &str, ordinal: c_int) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: HIP returns a static, null-terminated string for this status.
        let message = unsafe { (self.error_string)(status) };
        let message = if message.is_null() {
            "unknown HIP error".into()
        } else {
            unsafe { CStr::from_ptr(message) }.to_string_lossy()
        };
        Err(EpError::KernelFailed(format!(
            "AMD GPU {ordinal}: {operation} failed ({status}: {message}); check ROCm device visibility, access, and available VRAM"
        )))
    }

    fn select(&self, ordinal: c_int) -> Result<DeviceGuard<'_>> {
        let mut previous = 0;
        // SAFETY: The output is writable, and both calls operate on this thread.
        unsafe {
            self.check((self.get_device)(&mut previous), "hipGetDevice", ordinal)?;
            if previous != ordinal {
                self.check((self.set_device)(ordinal), "hipSetDevice", ordinal)?;
            }
        }
        Ok(DeviceGuard {
            api: self,
            restore: (previous != ordinal).then_some(previous),
            _thread: PhantomData,
        })
    }
}

pub(crate) fn probe_device_memory(
    path: &Path,
    ordinal: u32,
) -> Result<nxrt_ep_api::abi::extensions::DeviceMemoryInfo> {
    let api = HipApi::load(path)?;
    let ordinal = api.visible_ordinal(ordinal)?;
    // SAFETY: hipMemGetInfo takes two writable size_t outputs. Keep the
    // runtime loaded and select the owning device on this thread.
    let query: unsafe extern "C" fn(*mut usize, *mut usize) -> c_int =
        unsafe { symbol(&api.library, c"hipMemGetInfo")? };
    let _guard = api.select(ordinal)?;
    let (mut free, mut total) = (0, 0);
    api.check(
        unsafe { query(&mut free, &mut total) },
        "hipMemGetInfo",
        ordinal,
    )?;
    Ok(nxrt_ep_api::abi::extensions::DeviceMemoryInfo {
        free_bytes: free as u64,
        total_bytes: total as u64,
    })
}

pub(crate) struct DeviceGuard<'a> {
    api: &'a HipApi,
    restore: Option<c_int>,
    _thread: PhantomData<Rc<()>>,
}

impl Drop for DeviceGuard<'_> {
    fn drop(&mut self) {
        if let Some(ordinal) = self.restore {
            // SAFETY: The non-Send guard restores its own thread's HIP selection.
            if let Err(error) = self.api.check(
                unsafe { (self.api.set_device)(ordinal) },
                "restore hipSetDevice",
                ordinal,
            ) {
                tracing::error!(%error);
            }
        }
    }
}

pub(crate) struct HipDevice {
    api: HipApi,
    stream: NonNull<c_void>,
    ordinal: c_int,
}

// SAFETY: HIP streams are thread-safe for enqueue and synchronization. Each
// caller selects the owning GPU on its own thread and holds a live device borrow.
unsafe impl Send for HipDevice {}
// SAFETY: Same invariant as Send; no host dereference of the stream pointer.
unsafe impl Sync for HipDevice {}

impl HipDevice {
    pub(crate) fn load(path: &Path, ordinal: u32) -> Result<Arc<Self>> {
        let api = HipApi::load(path)?;
        let ordinal = api.visible_ordinal(ordinal)?;
        let mut stream = ptr::null_mut();
        {
            let _guard = api.select(ordinal)?;
            // SAFETY: Select the owning device and create a new nonblocking HIP stream.
            let status = unsafe { (api.stream_create_with_flags)(&mut stream, 1) };
            api.check(status, "hipStreamCreateWithFlags", ordinal)?;
        }
        let stream = NonNull::new(stream).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "AMD GPU {ordinal}: HIP returned a null stream after creation; check the ROCm runtime installation"
            ))
        })?;
        Ok(Arc::new(Self {
            api,
            stream,
            ordinal,
        }))
    }

    pub(crate) fn select(&self) -> Result<DeviceGuard<'_>> {
        self.api.select(self.ordinal)
    }

    pub(crate) fn stream(&self) -> Handle {
        self.stream.as_ptr()
    }

    pub(crate) fn wave_width(&self) -> Result<u32> {
        // hipDeviceAttributeWarpSize from the AMD hipDeviceAttribute_t ABI.
        const WARP_SIZE: c_int = 87;
        // SAFETY: This optional capability query uses the HIP runtime C ABI,
        // a writable output and the already validated visible device ordinal.
        unsafe {
            let get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int =
                symbol(&self.api.library, c"hipDeviceGetAttribute")?;
            let mut width = 0;
            let status = get_attribute(&mut width, WARP_SIZE, self.ordinal);
            self.api.check(
                status,
                "hipDeviceGetAttribute(hipDeviceAttributeWarpSize)",
                self.ordinal,
            )?;
            u32::try_from(width).ok().filter(|&width| width != 0).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "AMD GPU {} returned invalid wave width {width}; check the ROCm runtime installation",
                    self.ordinal
                ))
            })
        }
    }

    pub(crate) fn allocate(&self, bytes: usize) -> Result<NonNull<c_void>> {
        let _guard = self.select()?;
        let mut ptr = ptr::null_mut();
        // SAFETY: HIP writes the allocation address through a valid local.
        let status = unsafe { (self.api.malloc)(&mut ptr, bytes.max(1)) };
        if status != 0 {
            self.api
                .check(status, &format!("hipMalloc({bytes} bytes)"), self.ordinal)?;
        }
        NonNull::new(ptr).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "AMD GPU {}: hipMalloc({bytes} bytes) returned a null pointer; check available VRAM and the ROCm runtime",
                self.ordinal
            ))
        })
    }

    /// `ptr` must be a live, exclusively owned allocation on this device.
    pub(crate) unsafe fn free(&self, ptr: Handle) -> Result<()> {
        let _guard = self.select()?;
        self.api
            .check(unsafe { (self.api.free)(ptr) }, "hipFree", self.ordinal)
    }

    /// The ranges must be valid, nonoverlapping, and in the memory domains of `kind`.
    pub(crate) unsafe fn copy(
        &self,
        src: *const c_void,
        dst: Handle,
        bytes: usize,
        kind: CopyKind,
    ) -> Result<()> {
        // SAFETY: this wrapper has the same buffer requirements.
        unsafe { self.copy_with_completion(src, dst, bytes, kind) }
            .map_err(|failure| match failure {
                CopyFailure::Settled(error) | CopyFailure::CompletionUnknown(error) => error,
            })
    }

    /// Same ranges as `copy`. On unknown completion, both backing owners must
    /// remain live because HIP may still be accessing them.
    pub(crate) unsafe fn copy_with_completion(
        &self,
        src: *const c_void,
        dst: Handle,
        bytes: usize,
        kind: CopyKind,
    ) -> std::result::Result<(), CopyFailure> {
        if bytes == 0 {
            return Ok(());
        }

        let _guard = self.select().map_err(CopyFailure::Settled)?;
        let status = unsafe { (self.api.memcpy_async)(dst, src, bytes, kind, self.stream()) };
        let enqueue = self.api.check(status, "hipMemcpyAsync", self.ordinal);
        match self.synchronize_selected() {
            Ok(()) => enqueue.map_err(CopyFailure::Settled),
            Err(error) => Err(CopyFailure::CompletionUnknown(match enqueue {
                Ok(()) => error,
                Err(enqueue) => {
                    EpError::KernelFailed(format!("{enqueue}; completion unconfirmed: {error}"))
                }
            })),
        }
    }

    /// The ranges must be live, disjoint Device buffers on this HIP stream
    /// until the caller establishes completion, even if enqueue fails.
    pub(crate) unsafe fn enqueue_device_copy(
        &self,
        src: *const c_void,
        dst: Handle,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _guard = self.select()?;
        // SAFETY: the caller keeps the checked device ranges live until completion.
        let status = unsafe {
            (self.api.memcpy_async)(dst, src, bytes, CopyKind::DeviceToDevice, self.stream())
        };
        self.api
            .check(status, "HIP region device-to-device copy", self.ordinal)
    }

    pub(crate) fn synchronize_selected(&self) -> Result<()> {
        // SAFETY: The stream remains live and the caller has selected its GPU.
        self.api.check(
            unsafe { (self.api.stream_synchronize)(self.stream()) },
            "hipStreamSynchronize",
            self.ordinal,
        )
    }
}

pub(crate) struct StatusFlag {
    device: Arc<HipDevice>,
    address: NonNull<c_void>,
}

// SAFETY: the flag is an opaque allocation on the retained HIP device;
// mutation requires exclusive access and every use synchronizes.
unsafe impl Send for StatusFlag {}

impl StatusFlag {
    pub(crate) fn new(device: Arc<HipDevice>) -> Result<Self> {
        let address = device.allocate(size_of::<u32>())?;
        Ok(Self { device, address })
    }

    pub(crate) fn reset(&mut self) -> Result<*mut c_void> {
        let address = self.address.as_ptr();
        // SAFETY: the flag is live and exclusively borrowed; the host value
        // outlives the synchronous copy.
        unsafe {
            self.device.copy(
                ptr::from_ref(&0u32).cast(),
                address,
                size_of::<u32>(),
                CopyKind::HostToDevice,
            )?;
        }
        Ok(address)
    }

    pub(crate) fn is_set(&mut self) -> Result<bool> {
        let mut value = 0u32;
        // SAFETY: the synchronized launch has completed and the borrowed
        // allocation and host destination both cover a u32.
        unsafe {
            self.device.copy(
                self.address.as_ptr(),
                ptr::from_mut(&mut value).cast(),
                size_of::<u32>(),
                CopyKind::DeviceToHost,
            )?;
        }
        Ok(value != 0)
    }
}

impl Drop for StatusFlag {
    fn drop(&mut self) {
        // SAFETY: this flag uniquely owns the allocation; its uses are synchronous.
        if let Err(error) = unsafe { self.device.free(self.address.as_ptr()) } {
            tracing::error!(%error, "AMD GPU status flag release failed");
        }
    }
}

pub(crate) struct ImmutableAllocation {
    device: Arc<HipDevice>,
    address: NonNull<c_void>,
}

// SAFETY: the opaque allocation is initialized before publication, and
// launches synchronize before relinquishing their borrow of the owner.
unsafe impl Send for ImmutableAllocation {}
// SAFETY: shared borrowers can only read the allocation.
unsafe impl Sync for ImmutableAllocation {}

impl ImmutableAllocation {
    pub(crate) fn upload(device: Arc<HipDevice>, bytes: &[u8]) -> Result<Self> {
        let address = device.allocate(bytes.len())?;
        let allocation = Self { device, address };
        // SAFETY: fresh, disjoint storage and live host bytes through completion.
        unsafe {
            allocation.device.copy(
                bytes.as_ptr().cast(),
                address.as_ptr(),
                bytes.len(),
                CopyKind::HostToDevice,
            )
        }?;
        Ok(allocation)
    }

    pub(crate) fn as_ptr(&self) -> *const c_void {
        self.address.as_ptr().cast_const()
    }
}

impl Drop for ImmutableAllocation {
    fn drop(&mut self) {
        // SAFETY: no synchronized launch can still borrow this allocation.
        if let Err(error) = unsafe { self.device.free(self.address.as_ptr()) } {
            tracing::error!(%error, "AMD GPU immutable allocation release failed");
        }
    }
}

pub(crate) struct HipKernel {
    device: Arc<HipDevice>,
    module: NonNull<c_void>,
    function: NonNull<c_void>,
}

// SAFETY: A loaded module and its function are immutable until the final owner
// drops. The invocation or its enclosing submission pins the module through completion.
unsafe impl Send for HipKernel {}
// SAFETY: HIP permits concurrent host enqueues through a live loaded function.
unsafe impl Sync for HipKernel {}

impl HipKernel {
    pub(crate) fn replay_supported(&self) -> bool {
        // SAFETY: Probe only this compiled module's owning HIP image.
        unsafe {
            symbol::<UpdateGraphKernel>(
                &self.device.api.library,
                c"hipGraphExecKernelNodeSetParams",
            )
        }
        .is_ok()
    }

    /// Submit one kernel graph without retaining borrowed tensor addresses.
    ///
    /// # Safety
    /// The arguments must match this module function's ABI. A strict Device
    /// invocation must own the buffers through completion or quarantine.
    pub(crate) unsafe fn launch_graph_node(
        self: &Arc<Self>,
        api: &GraphApi,
        stage: &str,
        blocks: u32,
        threads: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        let _guard = self.device.select()?;
        let mut invocation = InvocationGraph::new(self, *api, None, false)?;
        unsafe { self.record_graph_node(&mut invocation, stage, blocks, threads, args) }?;
        invocation.submit(stage)
    }

    /// # Safety
    /// Arguments must match this function's ABI; launch is only allowed while
    /// their backing owners will remain live through completion or quarantine.
    pub(crate) unsafe fn record_graph_node(
        self: &Arc<Self>,
        invocation: &mut InvocationGraph,
        stage: &str,
        blocks: u32,
        threads: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        unsafe { self.record_graph_node_with_shared(invocation, stage, blocks, threads, 0, args) }
    }

    /// # Safety
    /// The argument ABI and dynamic shared memory must match the function.
    /// The invocation must retain all backing through completion or quarantine.
    pub(crate) unsafe fn record_graph_node_with_shared(
        self: &Arc<Self>,
        invocation: &mut InvocationGraph,
        stage: &str,
        blocks: u32,
        threads: u32,
        shared_bytes: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        let params = GraphKernelParams {
            block_dim: [threads, 1, 1],
            extra: ptr::null_mut(),
            function: self.function.as_ptr(),
            grid_dim: [blocks, 1, 1],
            args: args.as_mut_ptr(),
            shared_bytes,
        };
        unsafe { invocation.add(self, &params, stage) }
    }

    pub(crate) fn graph_api(&self) -> Result<GraphApi> {
        let library = &self.device.api.library;
        // SAFETY: All entries come from the same retained HIP image and
        // match the graph-management ABI. Only the graph path requires them.
        unsafe {
            Ok(GraphApi {
                create: symbol(library, c"hipGraphCreate")?,
                add_kernel: symbol(library, c"hipGraphAddKernelNode")?,
                instantiate: symbol(library, c"hipGraphInstantiate")?,
                launch: symbol(library, c"hipGraphLaunch")?,
                destroy_exec: symbol(library, c"hipGraphExecDestroy")?,
                destroy_graph: symbol(library, c"hipGraphDestroy")?,
            })
        }
    }

    /// Submit only a HIP graph. Device buffers must be owned by the strict
    /// invocation, which quarantines its bindings if completion is unknown.
    /// Argument types must match this module function's kernel ABI.
    pub(crate) unsafe fn launch_masked_graph(
        self: &Arc<Self>,
        graph_api: &GraphApi,
        blocks: u32,
        threads: u32,
        flash_args: [Handle; 18],
        mut raw_mask: *const i64,
        elements: usize,
    ) -> Result<()> {
        let device = &self.device;
        let _guard = device.select()?;
        let check = |status, name| device.api.check(status, name, device.ordinal);
        let convert_grid = mask_conversion_grid(elements)?;
        let mut converter = ptr::null_mut();
        // SAFETY: The converter symbol is in the same retained module.
        check(
            unsafe {
                (device.api.module_get_function)(
                    &mut converter,
                    self.module.as_ptr(),
                    c"nxrt_flash_mask_cast_i64_bool".as_ptr(),
                )
            },
            "hipModuleGetFunction(mask converter)",
        )?;
        let mask = device.allocate(elements)?;
        let mut invocation = InvocationGraph::new(self, *graph_api, Some(mask), false)?;
        let mut bool_mask = mask.as_ptr();
        let mut elements = elements as u64;
        let mut converter_args = [
            ptr_arg(&mut raw_mask),
            ptr_arg(&mut bool_mask),
            ptr_arg(&mut elements),
        ];
        let converter_params = GraphKernelParams {
            block_dim: [256, 1, 1],
            extra: ptr::null_mut(),
            function: converter,
            grid_dim: [convert_grid, 1, 1],
            args: converter_args.as_mut_ptr(),
            shared_bytes: 0,
        };
        let mut args = [ptr::null_mut(); 19];
        args[..18].copy_from_slice(&flash_args);
        args[18] = ptr_arg(&mut bool_mask);
        let params = GraphKernelParams {
            block_dim: [threads, 1, 1],
            extra: ptr::null_mut(),
            function: self.function.as_ptr(),
            grid_dim: [blocks, 1, 1],
            args: args.as_mut_ptr(),
            shared_bytes: 0,
        };
        // SAFETY: No executable reaches the stream until the graph and its
        // two dependent kernel nodes are completely instantiated. BOOL
        // Unsqueeze is a shape-only view over the conversion destination.
        unsafe { invocation.add(self, &converter_params, "mask conversion") }?;
        unsafe { invocation.add(self, &params, "Flash Attention") }?;
        invocation.submit("mask conversion and Flash Attention")
    }

    pub(crate) fn load(device: Arc<HipDevice>, code: &[u8], name: &CStr) -> Result<Self> {
        let guard = device.select()?;
        let mut module = ptr::null_mut();
        let mut function = ptr::null_mut();
        // SAFETY: Code is a live HIPRTC image. Both out pointers are writable.
        let status = unsafe { (device.api.module_load_data)(&mut module, code.as_ptr().cast()) };
        device
            .api
            .check(status, "hipModuleLoadData", device.ordinal)?;
        let module = NonNull::new(module).ok_or_else(|| {
            EpError::KernelFailed(
                "HIP loaded a null module; check the ROCm runtime installation".into(),
            )
        })?;
        // SAFETY: The module and NUL-terminated function name remain live.
        let status = unsafe {
            (device.api.module_get_function)(&mut function, module.as_ptr(), name.as_ptr())
        };
        let function = device
            .api
            .check(status, "hipModuleGetFunction", device.ordinal)
            .and_then(|()| {
                NonNull::new(function).ok_or_else(|| EpError::KernelFailed(format!(
                "HIP resolved a null function for {name:?}; check the ROCm runtime installation"
            )))
            });
        let function = match function {
            Ok(function) => function,
            Err(error) => {
                // SAFETY: The module has not escaped and the correct device is selected.
                let status = unsafe { (device.api.module_unload)(module.as_ptr()) };
                if let Err(cleanup) = device.api.check(status, "hipModuleUnload", device.ordinal) {
                    tracing::error!(%cleanup);
                }
                return Err(error);
            }
        };
        drop(guard);
        Ok(Self {
            device,
            module,
            function,
        })
    }

    /// Arguments must match the loaded function ABI; GPU buffers must live
    /// through launch completion and output ranges must be exclusively writable.
    pub(crate) unsafe fn launch(
        &self,
        blocks: u32,
        threads: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        unsafe { self.launch_with_shared(blocks, threads, 0, args) }
    }

    /// Same requirements as `launch`; shared bytes must cover the kernel's
    /// dynamically sized thread-block storage.
    pub(crate) unsafe fn launch_with_shared(
        &self,
        blocks: u32,
        threads: u32,
        shared: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        let _guard = self.device.select()?;
        // SAFETY: The caller supplies the ABI and storage, and this scope
        // always fences the selected stream, even on a failed launch.
        let launch = unsafe { self.enqueue_selected(blocks, threads, shared, args) };
        let completion = self.device.synchronize_selected();
        launch.and(completion)
    }

    pub(crate) fn stream(&self) -> Handle {
        self.device.stream()
    }

    /// Same requirements as `launch`. The enclosing submission must retain
    /// this module and all device buffers and fence even on error.
    pub(crate) unsafe fn enqueue(
        &self,
        blocks: u32,
        threads: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        let _guard = self.device.select()?;
        // SAFETY: The owning device is selected and the caller owns the fence.
        unsafe { self.enqueue_selected(blocks, threads, 0, args) }
    }

    unsafe fn enqueue_selected(
        &self,
        blocks: u32,
        threads: u32,
        shared: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        let status = unsafe {
            (self.device.api.module_launch_kernel)(
                self.function.as_ptr(),
                blocks,
                1,
                1,
                threads,
                1,
                1,
                shared,
                self.device.stream(),
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        self.device
            .api
            .check(status, "hipModuleLaunchKernel", self.device.ordinal)
    }
}

pub(crate) fn ptr_arg<T>(arg: &mut T) -> *mut c_void {
    std::ptr::from_mut(arg).cast()
}

pub(crate) fn overlaps(x: usize, n: usize, y: usize, m: usize) -> bool {
    n != 0 && m != 0 && if x <= y { y - x < n } else { x - y < m }
}

impl Drop for HipKernel {
    fn drop(&mut self) {
        let result = self.device.select().and_then(|_guard| {
            // SAFETY: This is the last owner, with no in-flight invocation.
            self.device.api.check(
                unsafe { (self.device.api.module_unload)(self.module.as_ptr()) },
                "hipModuleUnload",
                self.device.ordinal,
            )
        });
        if let Err(error) = result {
            tracing::error!(%error);
        }
    }
}

impl Drop for HipDevice {
    fn drop(&mut self) {
        let result = self.select().and_then(|_guard| {
            // SAFETY: Last owner of the stream; safe callers return only after synchronization.
            self.api.check(
                unsafe { (self.api.stream_destroy)(self.stream()) },
                "hipStreamDestroy",
                self.ordinal,
            )
        });
        if let Err(error) = result {
            tracing::error!(%error);
        }
    }
}
