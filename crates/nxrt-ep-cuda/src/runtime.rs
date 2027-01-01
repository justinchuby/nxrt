//! Shared CUDA runtime state: the driver context, its dedicated stream, and vendor
//! library backends. One [`CudaRuntime`] is created per
//! [`CudaExecutionProvider`] and shared (via `Arc`) into every kernel the
//! provider hands out, so the whole EP drives a single device + stream.

mod recordings;
use recordings::GraphNamespace;
#[cfg(all(test, feature = "gpu-tests"))]
use recordings::Recording;

use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, CString, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use arc_swap::{ArcSwap, ArcSwapOption};
use cudarc::driver::sys::{
    CUdevice_attribute, CUdeviceptr, CUfunction, CUfunction_attribute_enum, CUmodule,
};
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaModule, CudaStream, LaunchConfig};

fn check_foreign_device_range(
    same_context: bool,
    device_memory: bool,
    ptr: CUdeviceptr,
    len: usize,
    allocation: impl FnOnce() -> Result<(CUdeviceptr, usize)>,
) -> Result<()> {
    if !same_context || !device_memory {
        return Err(EpError::KernelFailed(format!(
            "CUDA foreign buffer rejected (same context: {same_context}, device memory: {device_memory}); use a device allocation from the selected CUDA context"
        )));
    }
    let (base, size) = allocation()?;
    let remaining = ptr
        .checked_sub(base)
        .and_then(|offset| usize::try_from(offset).ok())
        .and_then(|offset| size.checked_sub(offset));
    if remaining.is_none_or(|remaining| len > remaining) {
        return Err(EpError::KernelFailed(format!(
            "CUDA foreign buffer requests {len} bytes outside its {size}-byte allocation; pass a view fully contained in the original allocation"
        )));
    }
    Ok(())
}

#[test]
fn foreign_device_range_rejects_unproven_or_out_of_bounds_views() {
    let unexpected = || panic!("must not query extent for an ineligible pointer");
    assert!(check_foreign_device_range(false, true, 108, 8, unexpected).is_err());
    assert!(check_foreign_device_range(true, false, 108, 8, unexpected).is_err());
    let allocation = || Ok((100, 16));
    assert!(check_foreign_device_range(true, true, 108, 8, allocation).is_ok());
    for (ptr, len) in [(108, 9), (99, 1), (116, 1), (108, usize::MAX)] {
        assert!(check_foreign_device_range(true, true, ptr, len, allocation).is_err());
    }
}

use nxrt_ep_api::EpError;
use nxrt_ep_api::Kernel;
use nxrt_ep_api::{
    DeviceGraphOwner, DeviceGraphResource, DeviceGraphSlot, DeviceGraphToken,
    DeviceValidationOwner, DeviceValidationRegistration, DeviceValidationToken,
};
use nxrt_ep_api::{RawDeviceAllocationSiteStats, Result};

use crate::blas::CublasLt;
use crate::cudnn::CudnnBackend;
use crate::dynamic_library::{CudaLibrary, require, wheel_cuda_include_paths};
use crate::error::{driver_err, nvrtc_err};
#[cfg(feature = "gpu-tests")]
pub use crate::graph::CapturedGraphBenchmark;
use crate::graph::{
    CaptureCompletion, CaptureFinish, CudaGraphLifecycle, RecordedCudaSegments, ReplayInstallation,
};
use crate::kernel_cache;
use nxrt_cuda_memory::capture_gate;

#[cfg(feature = "gpu-tests")]
fn warm_transaction_faults() -> &'static Mutex<HashMap<u64, usize>> {
    static FAULTS: OnceLock<Mutex<HashMap<u64, usize>>> = OnceLock::new();
    FAULTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Counts raw driver calls plus native logical admissions/settled releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaAllocationCounts {
    pub allocations: u64,
    pub frees: u64,
}

/// Both caller and kernel workspace pins obey the same provider-context rule.
/// Enumerate kernel resources once, before capture starts, and retain real pins.
fn collect_capture_resources(
    kernels: &[&dyn Kernel],
    mut resources: Vec<DeviceGraphResource>,
    context: impl FnOnce() -> Result<nxrt_memory_api::ProviderContextIdentity>,
) -> Result<Vec<DeviceGraphResource>> {
    resources.extend(
        kernels
            .iter()
            .flat_map(|kernel| kernel.device_graph_resources()),
    );
    // A raw kernel recording without workspace needs no provider domain.
    // Check every span before deduplication, including repeated owners.
    let mut spans = resources
        .iter()
        .filter_map(DeviceGraphResource::workspace_span)
        .peekable();
    if spans.peek().is_some() {
        let expected = context()?;
        for span in spans {
            span.require_context(expected)?;
        }
    }
    resources.sort_unstable_by_key(DeviceGraphResource::identity);
    resources.dedup_by_key(|resource| resource.identity());
    Ok(resources)
}

fn require_workspace_capture_pin(
    resources: Option<&[DeviceGraphResource]>,
    workspace: nxrt_ep_api::WorkspaceView,
    label: &str,
) -> Result<()> {
    let address = workspace.ptr().0 as usize;
    if resources.is_some_and(|resources| {
        resources.iter().any(|resource| {
            resource
                .workspace_span()
                .is_some_and(|span| span.covers(address, workspace.bytes()))
        })
    }) {
        return Ok(());
    }
    Err(EpError::KernelFailed(format!(
        "cuda_ep: capture did not retain one real workspace owner covering {label} at {address:#x} for {} bytes; pass WorkspaceAllocation::device_graph_resource through owned capture or begin_graph_capture_with_resources and retain the backing until graph retirement",
        workspace.bytes()
    )))
}

/// One native owner; shared graph pins or an exclusive pipeline slot keep its
/// allocation domain alive.
/// No strong runtime back-edge or pointer-only/synchronous fallback is permitted.
pub(crate) struct NativeDeviceAllocation {
    allocation: Option<nxrt_ep_api::DeviceBuffer>,
    domain: Arc<crate::provider::CudaAllocationDomain>,
    runtime: Weak<CudaRuntime>,
    bytes: usize,
}

impl std::fmt::Debug for NativeDeviceAllocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeDeviceAllocation")
            .field("ptr", &self.ptr())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl NativeDeviceAllocation {
    pub(crate) fn allocate_shared(
        runtime: &Arc<CudaRuntime>,
        bytes: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<Arc<Self>> {
        Self::allocate(runtime, bytes, role).map(Arc::new)
    }

    pub(crate) fn allocate(
        runtime: &Arc<CudaRuntime>,
        bytes: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<Self> {
        let backing_bytes = native_artifact_backing_bytes(bytes)?;
        let domain = runtime.allocation_domain()?;
        let allocation = domain.allocate_governed(runtime, backing_bytes, 256, role)?;
        Ok(Self::from_owned(
            allocation,
            domain,
            Arc::downgrade(runtime),
            bytes,
        ))
    }

    pub(crate) fn from_owned(
        allocation: nxrt_ep_api::DeviceBuffer,
        domain: Arc<crate::provider::CudaAllocationDomain>,
        runtime: Weak<CudaRuntime>,
        bytes: usize,
    ) -> Self {
        Self {
            allocation: Some(allocation),
            domain,
            runtime,
            bytes,
        }
    }

    pub(crate) fn ptr(&self) -> CUdeviceptr {
        self.allocation
            .as_ref()
            .map_or(0, |buffer| cuptr(buffer.as_ptr()))
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn identity(owner: &Arc<Self>) -> usize {
        Arc::as_ptr(owner) as usize
    }

    pub(crate) fn device_graph_resource(owner: &Arc<Self>) -> DeviceGraphResource {
        DeviceGraphResource::new(Self::identity(owner), Arc::clone(owner))
    }

    pub(crate) fn workspace_graph_resource(self: &Arc<Self>) -> Result<DeviceGraphResource> {
        let owner = self
            .allocation
            .as_ref()
            .and_then(nxrt_ep_api::DeviceBuffer::bound_owner)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "CUDA recorded workspace needs its registered allocation owner".into(),
                )
            })?;
        Ok(DeviceGraphResource::for_workspace(owner)?.with_backing_owner(Arc::clone(self)))
    }

    pub(crate) fn release(&mut self) -> Result<()> {
        let Some(buffer) = self.take_buffer() else {
            return Ok(());
        };
        self.domain.retire_owned(buffer)
    }

    pub(crate) fn quarantine(
        &mut self,
        reason: nxrt_memory_api::QuarantineReason,
    ) -> Result<Option<nxrt_memory_api::AllocationReleaseOutcome>> {
        self.take_buffer()
            .map(|buffer| self.domain.quarantine_owned(buffer, reason))
            .transpose()
    }

    fn take_buffer(&mut self) -> Option<nxrt_ep_api::DeviceBuffer> {
        let buffer = self.allocation.take()?;
        if let Some(runtime) = self.runtime.upgrade() {
            runtime.invalidate_interleaved_for(cuptr(buffer.as_ptr()), buffer.len());
        }
        Some(buffer)
    }
}

impl Drop for NativeDeviceAllocation {
    fn drop(&mut self) {
        if let Err(error) = self.release() {
            eprintln!(
                "cuda_ep: native device allocation retirement failed; ownership remains retained/quarantined, inspect release diagnostics: {error}"
            );
        }
    }
}

/// One immutable installation, with counter handles that survive domain teardown.
struct NativeAllocationDomain {
    domain: Weak<crate::provider::CudaAllocationDomain>,
    allocations: Arc<AtomicU64>,
    frees: Arc<AtomicU64>,
}

impl NativeAllocationDomain {
    fn counts(&self) -> CudaAllocationCounts {
        CudaAllocationCounts {
            allocations: self.allocations.load(Ordering::Relaxed),
            frees: self.frees.load(Ordering::Relaxed),
        }
    }
}

/// Counts successful CUDA graph capture installations and executable launches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaGraphExecutionCounts {
    pub captures: u64,
    pub replays: u64,
}

/// Counts explicit host/device transfers made through a runtime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaTransferCounts {
    pub host_to_device: u64,
    pub device_to_host: u64,
    /// Stream-ordered asynchronous host→device copies issued on the dedicated
    /// transfer stream by [`CudaRuntime::htod_async`] (Phase-4 weight prefetch).
    pub async_host_to_device: u64,
}

const VALIDATION_PHASE_BITS: u32 = 3;
const VALIDATION_PHASE_MASK: u64 = (1 << VALIDATION_PHASE_BITS) - 1;
const VALIDATION_MAX_GENERATION: u64 = u64::MAX >> VALIDATION_PHASE_BITS;

// Invariant: one coordinator word and each owner's one slot word are the sole
// authority for generation phase, result visibility, and cleanup ownership.
fn next_validation_runtime_id() -> u64 {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
            next.checked_add(1)
        })
        .unwrap_or_else(|_| {
            panic!("CUDA validation runtime identity space exhausted; refusing ABA reuse")
        })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
enum ValidationPhase {
    Idle = 0,
    Resetting = 1,
    Preparing = 2,
    Attaching = 3,
    Active = 4,
    Consuming = 5,
}

fn validation_word(phase: ValidationPhase, generation: u64) -> u64 {
    (generation << VALIDATION_PHASE_BITS) | phase as u64
}

fn validation_phase(word: u64) -> ValidationPhase {
    match word & VALIDATION_PHASE_MASK {
        0 => ValidationPhase::Idle,
        1 => ValidationPhase::Resetting,
        2 => ValidationPhase::Preparing,
        3 => ValidationPhase::Attaching,
        4 => ValidationPhase::Active,
        5 => ValidationPhase::Consuming,
        _ => unreachable!("all validation phase values are encoded by this module"),
    }
}

fn validation_generation(word: u64) -> u64 {
    word >> VALIDATION_PHASE_BITS
}

fn take_validation_generation(next: &AtomicU64) -> Result<u64> {
    next.try_update(Ordering::Relaxed, Ordering::Relaxed, |generation| {
        (generation < VALIDATION_MAX_GENERATION).then_some(generation + 1)
    })
    .map_err(|_| {
        EpError::KernelFailed(
            "cuda_ep: device validation generation space exhausted; rebuild the provider".into(),
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
enum ValidationSlotPhase {
    Idle = 0,
    Pending = 1,
    Complete = 2,
    Retired = 3,
}

fn validation_slot_word(phase: ValidationSlotPhase, generation: u64) -> u64 {
    (generation << VALIDATION_PHASE_BITS) | phase as u64
}

fn validation_slot_phase(word: u64) -> ValidationSlotPhase {
    match word & VALIDATION_PHASE_MASK {
        0 => ValidationSlotPhase::Idle,
        1 => ValidationSlotPhase::Pending,
        2 => ValidationSlotPhase::Complete,
        3 => ValidationSlotPhase::Retired,
        _ => unreachable!("all validation slot phase values are encoded by this module"),
    }
}

#[derive(Debug)]
struct CudaValidationRegistration {
    runtime_id: u64,
    slot: usize,
    retired: bool,
}

#[derive(Debug)]
struct DeviceValidationSlot {
    owner: DeviceValidationOwner,
    state: AtomicU64,
    flags: AtomicU32,
    next: AtomicPtr<DeviceValidationSlot>,
}

impl DeviceValidationSlot {
    fn new(owner: DeviceValidationOwner) -> Self {
        Self {
            owner,
            state: AtomicU64::new(validation_slot_word(ValidationSlotPhase::Idle, 0)),
            flags: AtomicU32::new(0),
            next: AtomicPtr::new(std::ptr::null_mut()),
        }
    }
}

/// No CUDA calls: only the setup-owned host slot can prove this generation's
/// completion. Recheck after reading flags so a later submission cannot lend its
/// result to an older token.
fn completed_validation_slot(
    slot: &DeviceValidationSlot,
    token: DeviceValidationToken,
) -> Result<Option<u32>> {
    if slot.owner != token.owner() {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep: validation token owner={} is foreign to slot owner={}; use the submitting owner's registration",
            token.owner().get(),
            slot.owner.get()
        )));
    }
    let pending = validation_slot_word(ValidationSlotPhase::Pending, token.generation());
    let complete = validation_slot_word(ValidationSlotPhase::Complete, token.generation());
    loop {
        let state = slot.state.load(Ordering::Acquire);
        if state == pending {
            return Ok(None);
        }
        if state == complete {
            // If this reads a later generation's payload, its Release store
            // also orders that generation's Pending transition before our
            // verification load, which must then reject the old Complete word.
            let flags = slot.flags.load(Ordering::Acquire);
            if slot.state.load(Ordering::Acquire) == complete {
                return Ok(Some(flags));
            }
            continue;
        }
        return Err(EpError::KernelFailed(format!(
            "cuda_ep: validation token owner={} generation={} is stale for slot phase {:?} generation {}; observe the original generation before beginning another submission",
            token.owner().get(),
            token.generation(),
            validation_slot_phase(state),
            validation_generation(state)
        )));
    }
}

/// Whether a failed measured H2D operation can still be using its source and
/// destination.
#[derive(Debug)]
pub enum FailedHtodCompletion {
    /// No copy was successfully submitted.
    NotSubmitted,
    /// A fallback copy-stream synchronization proved the submitted copy ended.
    Completed(CopyCompleted),
    /// A copy was submitted and the fallback synchronization also failed.
    MayBeInFlight,
}

/// Failure from [`CudaRuntime::htod_async_elapsed_ms`] with ordering evidence.
#[derive(Debug)]
pub struct HtodAsyncElapsedError {
    detail: String,
    completion: FailedHtodCompletion,
}

impl HtodAsyncElapsedError {
    pub fn into_parts(self) -> (String, FailedHtodCompletion) {
        (self.detail, self.completion)
    }
}

impl std::fmt::Display for HtodAsyncElapsedError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for HtodAsyncElapsedError {}

fn classify_submitted_htod_failure(
    error: String,
    synchronization: std::result::Result<(), String>,
) -> HtodAsyncElapsedError {
    match synchronization {
        Ok(()) => HtodAsyncElapsedError {
            detail: format!("{error}; copy-stream completion was established before rollback"),
            completion: FailedHtodCompletion::Completed(CopyCompleted::new()),
        },
        Err(sync_error) => HtodAsyncElapsedError {
            detail: format!(
                "{error}; cuStreamSynchronize(copy) could not establish completion: {sync_error}"
            ),
            completion: FailedHtodCompletion::MayBeInFlight,
        },
    }
}

pub(crate) fn nvrtc_pointwise_half_headers_available() -> bool {
    let paths = nvrtc_include_paths();
    ["cuda_fp16.h", "cuda_bf16.h"].iter().all(|header| {
        paths
            .iter()
            .any(|path| Path::new(path).join(header).is_file())
    })
}

fn nvrtc_include_paths() -> Vec<String> {
    let mut candidates = Vec::<PathBuf>::new();
    for variable in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(root) = std::env::var_os(variable) {
            candidates.push(PathBuf::from(root).join("include"));
        }
    }
    candidates.push(PathBuf::from("/usr/local/cuda/include"));
    candidates.extend(wheel_cuda_include_paths());

    if let Some(paths) = std::env::var_os("LD_LIBRARY_PATH") {
        for path in std::env::split_paths(&paths) {
            // Recover the wheel root through the shared helper rather than
            // matching one layout's spelling: this previously only recognised
            // `nvidia/cuda_nvrtc/lib`, so a consolidated wheel's loader path
            // never yielded its sibling headers.
            if let Some(root) = nxrt_cuda_version_guard::wheel_root_of(&path) {
                candidates.extend(
                    nxrt_cuda_version_guard::WHEEL_CUDA_MAJORS
                        .iter()
                        .map(|major| root.join("nvidia").join(major).join("include")),
                );
                candidates.push(root.join("nvidia/cuda_runtime/include"));
            }
        }
    }

    candidates.sort();
    candidates.dedup();
    candidates
        .into_iter()
        // A directory earns its place by carrying headers NVRTC actually needs.
        // Two different ones qualify: `cuda_fp16.h` for the half-precision
        // kernels, and `crt/mma.h` for the tensor-core ones. They live in one
        // directory in a toolkit install but in two separate wheels
        // (`nvidia-cuda-runtime` and `nvidia-cuda-nvcc`), so testing only for
        // `cuda_fp16.h` would silently drop the half that `mma.h` needs.
        .filter(|path| path.join("cuda_fp16.h").is_file() || path.join("crt/mma.h").is_file())
        .map(|path| path.to_string_lossy().into_owned())
        .collect()
}

fn ptx_arch_for(major: u32, minor: u32) -> String {
    format!("compute_{major}{minor}")
}

fn cubin_arch_for(major: u32, minor: u32) -> String {
    format!("sm_{major}{minor}")
}

const SAFE_MAX_THREADS_PER_BLOCK_FALLBACK: u32 = 256;
const SAFE_SHARED_MEMORY_PER_BLOCK_FALLBACK: u32 = 48 * 1024;
const SAFE_MAX_GRID_DIM_X_FALLBACK: u32 = 65_535;

/// Hardware limits used to select portable CUDA launch configurations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaDeviceCapabilities {
    compute_capability: (u32, u32),
    max_threads_per_block: u32,
    max_grid_dim_x: u32,
    max_shared_memory_per_block: u32,
    max_shared_memory_per_block_optin: u32,
    multiprocessor_count: u32,
    l2_cache_size: u32,
}

impl CudaDeviceCapabilities {
    fn from_reported_limits(
        compute_capability: (u32, u32),
        max_threads_per_block: Option<u32>,
        max_grid_dim_x: Option<u32>,
        max_shared_memory_per_block: Option<u32>,
        max_shared_memory_per_block_optin: Option<u32>,
        multiprocessor_count: Option<u32>,
        l2_cache_size: Option<u32>,
    ) -> Self {
        let max_threads_per_block = max_threads_per_block
            .filter(|&value| value > 0)
            .unwrap_or(SAFE_MAX_THREADS_PER_BLOCK_FALLBACK);
        let max_grid_dim_x = max_grid_dim_x
            .filter(|&value| value > 0)
            .unwrap_or(SAFE_MAX_GRID_DIM_X_FALLBACK);
        let max_shared_memory_per_block = max_shared_memory_per_block
            .filter(|&value| value > 0)
            .unwrap_or(SAFE_SHARED_MEMORY_PER_BLOCK_FALLBACK);
        let max_shared_memory_per_block_optin = max_shared_memory_per_block_optin
            .filter(|&value| value > 0)
            .unwrap_or(max_shared_memory_per_block)
            .max(max_shared_memory_per_block);
        let multiprocessor_count = multiprocessor_count.filter(|&value| value > 0).unwrap_or(1);
        // L2 size is a hint only (Ada L2-residency tiling); 0 means "unknown",
        // which every consumer must treat as "no L2-residency assumptions".
        let l2_cache_size = l2_cache_size.filter(|&value| value > 0).unwrap_or(0);
        Self {
            compute_capability,
            max_threads_per_block,
            max_grid_dim_x,
            max_shared_memory_per_block,
            max_shared_memory_per_block_optin,
            multiprocessor_count,
            l2_cache_size,
        }
    }

    pub fn compute_capability(self) -> (u32, u32) {
        self.compute_capability
    }

    pub fn max_shared_memory_per_block_optin(self) -> u32 {
        self.max_shared_memory_per_block_optin
    }

    pub fn max_threads_per_block(self) -> u32 {
        self.max_threads_per_block
    }

    pub fn max_grid_dim_x(self) -> u32 {
        self.max_grid_dim_x
    }

    pub fn multiprocessor_count(self) -> u32 {
        self.multiprocessor_count
    }

    /// Device L2 cache size in bytes, or `0` when the driver did not report it.
    /// Used as a *hint* for the pending Ada L2-residency tiling lever; a `0`
    /// here must be treated as "make no L2-residency assumptions".
    pub fn l2_cache_size(self) -> u32 {
        self.l2_cache_size
    }

    /// Arch tier this device maps to (see [`crate::arch::ArchTier`]). The
    /// mapping is total: every compute capability resolves to a tier without
    /// panicking, and `sm_90` resolves to [`crate::arch::ArchTier::Hopper`].
    pub fn arch_tier(self) -> crate::arch::ArchTier {
        crate::arch::ArchTier::from_compute_capability(self.compute_capability)
    }

    /// Default, tier-derived kernel configuration hints for this device. This is
    /// pure scaffolding for the pending RTX/arch kernels: nothing in the live
    /// kernel-selection path consumes it yet, so it cannot change today's
    /// behavior on any device (see [`crate::arch::ArchConfig`]).
    pub fn arch_config(self) -> crate::arch::ArchConfig {
        crate::arch::ArchConfig::for_capabilities(self)
    }

    /// Per-SM resident-warp estimate for the int4/accuracy_level=4 decode
    /// GEMV's one-wave occupancy math, delegated to the arch layer (see
    /// [`crate::arch::decode_resident_warps_per_sm`]). Byte-identical to the
    /// ladder the decode selectors used inline before, so consuming it here does
    /// not change selection on any device (`sm_90` → 64).
    pub fn decode_resident_warps_per_sm(self) -> u32 {
        crate::arch::decode_resident_warps_per_sm(self.compute_capability)
    }

    /// Test-only constructor: synthesize capabilities for an arbitrary arch tier
    /// so the SM-dispatch scaffolding can be exercised without that hardware.
    #[cfg(test)]
    pub(crate) fn for_test(
        compute_capability: (u32, u32),
        multiprocessor_count: u32,
        l2_cache_size: u32,
    ) -> Self {
        Self::from_reported_limits(
            compute_capability,
            None,
            None,
            None,
            None,
            Some(multiprocessor_count),
            Some(l2_cache_size),
        )
    }
}

/// The process-wide CUDA context for `ordinal`, created at most once.
///
/// `CudaContext::new` retains the device's **primary** context, so every
/// `CudaRuntime` on a device already shares one `CUcontext` — caching the
/// `Arc` changes no semantics. What it removes is the retain/release churn:
/// when the last `Arc` for a device dropped, cudarc released the primary
/// context, and a primary-context teardown synchronizes the device. That
/// invalidates any CUDA graph capture in progress on another thread, which is
/// how a test doing nothing but constructing and dropping a runtime could break
/// an unrelated test's capture. Holding one reference for the life of the
/// process keeps the refcount off zero and takes the teardown off the table.
///
/// The entries are intentionally never evicted. A released primary context is
/// exactly the hazard being avoided, and a handful of per-device contexts is
/// bounded by the machine's device count.
fn shared_context(ordinal: u32) -> Result<Arc<CudaContext>> {
    static CONTEXTS: OnceLock<Mutex<HashMap<u32, Arc<CudaContext>>>> = OnceLock::new();
    let contexts = CONTEXTS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut contexts = contexts.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(context) = contexts.get(&ordinal) {
        return Ok(Arc::clone(context));
    }
    // Creating a context synchronizes the device; see `CudaRuntime::alloc_raw`.
    let _section = capture_gate::synchronizing_section();
    let context =
        CudaContext::new(ordinal as usize).map_err(|e| driver_err("CudaContext::new", e))?;
    contexts.insert(ordinal, Arc::clone(&context));
    Ok(context)
}

/// Fence the selected primary context's legacy stream, then optionally inspect
/// a live foreign allocation. No compute runtime or graph is constructed.
pub fn fence_legacy_stream(ordinal: u32, range: Option<(usize, usize)>) -> Result<()> {
    require(CudaLibrary::Driver).map_err(|error| {
        EpError::KernelFailed(format!(
            "CUDA legacy-stream fence requires the CUDA driver: {error}"
        ))
    })?;
    let context = shared_context(ordinal)?;
    context
        .bind_to_thread()
        .map_err(|e| driver_err("bind CUDA primary context for legacy-stream fence", e))?;
    let _section = capture_gate::synchronizing_section();
    // CUDA defines a null stream as the bound context's legacy stream here.
    unsafe { cudarc::driver::result::stream::synchronize(std::ptr::null_mut()) }.map_err(|e| {
        driver_err(
            "fence CUDA legacy stream; retire the producer only after completion is proven",
            e,
        )
    })?;
    if let Some((address, bytes)) = range {
        validate_bound_foreign_device_range(&context, address as CUdeviceptr, bytes)?;
    }
    Ok(())
}

fn positive_attribute(context: &CudaContext, attribute: CUdevice_attribute) -> Option<u32> {
    context
        .attribute(attribute)
        .ok()
        .and_then(|value| u32::try_from(value).ok())
        .filter(|&value| value > 0)
}

fn reduction_launch_params(
    preferred_threads: u32,
    max_threads: u32,
    bytes_per_thread: u32,
    max_dynamic_shared_memory: u32,
) -> Option<(u32, u32)> {
    if preferred_threads == 0 || max_threads == 0 || bytes_per_thread == 0 {
        return None;
    }
    let threads_by_shared_memory = max_dynamic_shared_memory / bytes_per_thread;
    let thread_limit = preferred_threads
        .min(max_threads)
        .min(threads_by_shared_memory);
    if thread_limit == 0 {
        return None;
    }
    let threads = 1 << (31 - thread_limit.leading_zeros());
    Some((threads, threads * bytes_per_thread))
}

/// Decide how a dynamic shared-memory request maps onto a device's per-block
/// budgets. `default_budget` is the non-opt-in ceiling (~48&nbsp;KB on every
/// architecture) and `optin_budget` the device-specific opt-in ceiling, both
/// already net of the kernel's static shared memory. Returns:
/// * `Err(())` — the request exceeds even the opt-in ceiling, so no launch on
///   this GPU can satisfy it and the caller must route to a portable fallback.
/// * `Ok(None)` — the request fits the default budget; launch as-is.
/// * `Ok(Some(bytes))` — the request needs the function opted into `bytes` of
///   dynamic shared memory before it can launch.
fn dynamic_shared_memory_optin(
    requested_bytes: u32,
    default_budget: u32,
    optin_budget: u32,
) -> std::result::Result<Option<u32>, ()> {
    if requested_bytes > optin_budget {
        return Err(());
    }
    if requested_bytes > default_budget {
        Ok(Some(requested_bytes))
    } else {
        Ok(None)
    }
}

/// Device context, stream, and vendor-library backends shared across the EP.
/// Environment override for the `alloc_raw` pool bound, in bytes.
///
/// `0` disables pooling, restoring one `cuMemAlloc`/`cuMemFree` pair per
/// request — which is what to set when bisecting a suspected reuse bug.
pub const CUDA_RAW_POOL_BYTES_ENV: &str = "NXRT_CUDA_RAW_POOL_BYTES";

/// Default bound on device bytes held in the `alloc_raw` pool.
///
/// Sized for the transient scratch one prefill chunk holds rather than for the
/// model, so pooling never competes with weights for a meaningful share of the
/// device.
const DEFAULT_RAW_POOL_BYTES: u64 = 2 << 30;

fn raw_pool_limit_bytes() -> u64 {
    std::env::var(CUDA_RAW_POOL_BYTES_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_RAW_POOL_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct RawAllocationSite {
    file: &'static str,
    line: u32,
}

#[derive(Debug, Default)]
struct RawAllocationProfile {
    enabled: bool,
    sites: Mutex<BTreeMap<RawAllocationSite, RawDeviceAllocationSiteStats>>,
}

impl RawAllocationProfile {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            sites: Mutex::new(BTreeMap::new()),
        }
    }

    fn record(
        &self,
        location: &'static std::panic::Location<'static>,
        requested: usize,
        class: usize,
        pool_hit: bool,
    ) {
        if !self.enabled {
            return;
        }
        let key = RawAllocationSite {
            file: location.file(),
            line: location.line(),
        };
        let mut sites = self
            .sites
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let site = sites
            .entry(key)
            .or_insert_with(|| RawDeviceAllocationSiteStats {
                file: key.file,
                line: key.line,
                ..RawDeviceAllocationSiteStats::default()
            });
        site.requests = site.requests.saturating_add(1);
        site.requested_bytes = site.requested_bytes.saturating_add(requested as u64);
        if pool_hit {
            site.pool_hits = site.pool_hits.saturating_add(1);
            site.pool_hit_bytes = site.pool_hit_bytes.saturating_add(class as u64);
        } else {
            site.driver_allocations = site.driver_allocations.saturating_add(1);
            site.driver_bytes = site.driver_bytes.saturating_add(class as u64);
        }
    }

    fn snapshot(&self) -> Vec<RawDeviceAllocationSiteStats> {
        self.sites
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .values()
            .cloned()
            .collect()
    }
}

/// Round a raw allocation to the size class the pool keys on.
///
/// Rounding up is what lets a recycled block satisfy a slightly different
/// request without ever being too small, and keeps the number of distinct
/// classes bounded when shapes vary a little between chunks.
fn raw_pool_size_class(bytes: usize) -> usize {
    const SMALL: usize = 1 << 20;
    if bytes <= SMALL {
        bytes.next_power_of_two().max(512)
    } else {
        bytes.div_ceil(SMALL) * SMALL
    }
}

/// Logical zero-byte artifacts still retain one real backing byte for an address.
fn native_artifact_backing_bytes(bytes: usize) -> Result<usize> {
    (bytes <= isize::MAX as usize).then_some(bytes.max(1)).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "cuda_ep: retained artifact request of {bytes} bytes exceeds addressable capacity; reduce the retained artifact size"
        ))
    })
}

/// Source of [`CudaRuntime::runtime_id`]. Monotonic and never reset, so an id
/// is never handed to a second runtime.
static NEXT_RUNTIME_ID: AtomicU64 = AtomicU64::new(1);

fn validate_captured_address_owner(
    registered: bool,
    resources: Option<&[DeviceGraphResource]>,
    identity: usize,
    label: &str,
) -> Result<()> {
    if !registered {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep: active CUDA graph capture has no registered ownership token for sealed {label}; abort capture and use the runtime capture API with the warmed kernel's real resources"
        )));
    }
    if !resources.is_some_and(|resources| {
        resources
            .iter()
            .any(|resource| resource.identity() == identity)
    }) {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep: active CUDA graph capture did not retain the ownership token for sealed {label}; abort capture and register the warmed kernel's real resources before recording"
        )));
    }
    Ok(())
}

struct RawCudaModule {
    module: CUmodule,
    context: Arc<CudaContext>,
}

// Mirrors cudarc's `CudaModule`: the driver module is context-owned and its
// handle may be used from threads that bind that context.
unsafe impl Send for RawCudaModule {}
unsafe impl Sync for RawCudaModule {}

impl Drop for RawCudaModule {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        // SAFETY: this module was loaded exactly once by `load_raw_module` and
        // the runtime cache is its sole owner.
        let _ = unsafe { cudarc::driver::result::module::unload(self.module) };
    }
}

/// Allocation-free launch handle for prepared decode kernels.
///
/// cudarc's safe launch builder allocates argument/event vectors on every
/// launch. This handle retains the loaded module but accepts a fixed stack
/// parameter array, so warmed eager execution and graph recording perform no
/// host allocation.
#[derive(Clone)]
pub(crate) struct RawCudaFunction {
    function: CUfunction,
    _module: Arc<RawCudaModule>,
}

// CUDA function handles are immutable and cudarc gives its equivalent wrapper
// the same cross-thread guarantees.
unsafe impl Send for RawCudaFunction {}
unsafe impl Sync for RawCudaFunction {}

impl RawCudaFunction {
    /// Launch with caller-owned scalar storage and a stack-backed parameter
    /// pointer array.
    ///
    /// # Safety
    /// Every entry in `kernel_params` must point to a live value matching the
    /// loaded kernel ABI, and all referenced device storage must remain live
    /// until the stream has consumed the launch.
    pub(crate) unsafe fn launch(
        &self,
        stream: &CudaStream,
        config: LaunchConfig,
        kernel_params: &mut [*mut c_void],
    ) -> std::result::Result<(), cudarc::driver::result::DriverError> {
        // SAFETY: upheld by this method's caller contract.
        unsafe {
            cudarc::driver::result::launch_kernel(
                self.function,
                config.grid_dim,
                config.block_dim,
                config.shared_mem_bytes,
                stream.cu_stream(),
                kernel_params,
            )
        }
    }
}

/// A retired-on-drop executable with its originating runtime and pins.
pub(crate) struct CudaRecordedGraph {
    segments: RecordedCudaSegments,
    runtime: Arc<CudaRuntime>,
}

struct CudaOwnedGraphExecutable {
    installation: Arc<ReplayInstallation>,
    runtime: Arc<CudaRuntime>,
}

impl nxrt_ep_api::DeviceGraphExecutable for CudaOwnedGraphExecutable {
    fn is_live(&self) -> bool {
        self.installation.is_live()
    }

    fn segment_count(&self) -> usize {
        self.installation.segment_count()
    }

    fn replay_segment(&self, index: usize) -> Result<()> {
        let _launch = self.runtime.graph_use.admit_replay()?;
        self.installation.replay_segment(index)
    }
}

impl CudaRecordedGraph {
    pub(crate) fn replay(&self) -> Result<()> {
        if self.segments.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "CUDA whole-graph replay requires one segment, got {}; replay segments around their eager work",
                self.segments.len()
            )));
        }
        self.replay_segment(0)
    }

    pub(crate) fn replay_segment(&self, index: usize) -> Result<()> {
        let _launch = self.runtime.graph_use.admit_replay()?;
        self.segments.replay_segment(index)
    }
}

impl Drop for CudaRecordedGraph {
    fn drop(&mut self) {
        let segments = std::mem::take(&mut self.segments);
        retire_detached((segments, Arc::clone(&self.runtime)));
    }
}

fn retire_detached(owner: impl Send + 'static) {
    capture_gate::defer_for_pending_capture(move || drop(owner));
}

/// Owns an unpublished capture across multiple segments on one runtime.
/// The caller controls where eager work occurs and how completed segments launch.
pub(crate) struct DetachedGraphRecorder {
    graph: Option<CudaGraphLifecycle>,
    continuation: Option<DeviceGraphToken>,
    runtime: Arc<CudaRuntime>,
}

impl DetachedGraphRecorder {
    pub(crate) fn record_segment(
        &mut self,
        resources: Vec<DeviceGraphResource>,
        record: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let graph = self.graph.as_ref().ok_or_else(|| {
            EpError::KernelFailed(
                "CUDA detached recorder previously failed; start a new recording".into(),
            )
        })?;
        let token = self
            .runtime
            .begin_registered_capture(resources, |resources| {
                graph.begin(self.continuation, resources)
            })?;
        let mut pending = PendingGraphRecording(Some(ActiveGraphRecording {
            // Once capture starts, a failed segment discards the entire sequence.
            graph: self.graph.take().expect("active detached recorder"),
            token,
            runtime: Arc::clone(&self.runtime),
        }));
        if let Err(error) = record() {
            return match pending.abort() {
                Ok(()) => Err(error),
                Err(abort) => Err(EpError::KernelFailed(format!(
                    "CUDA detached segment recording failed: {error}; abort also failed: {abort}"
                ))),
            };
        }
        let recording = pending.finish()?;
        self.continuation = Some(recording.token);
        self.graph = Some(recording.graph);
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<CudaRecordedGraph> {
        let Some(token) = self.continuation else {
            return Err(EpError::KernelFailed(
                "CUDA detached recorder has no complete segments to publish; record the entire graph first".into(),
            ));
        };
        let Some(graph) = self.graph.take() else {
            return Err(EpError::KernelFailed(
                "CUDA detached recorder previously failed; start a new recording".into(),
            ));
        };
        Ok(CudaRecordedGraph {
            segments: graph.into_recorded_segments(token)?,
            runtime: Arc::clone(&self.runtime),
        })
    }
}

impl Drop for DetachedGraphRecorder {
    fn drop(&mut self) {
        if self.continuation.is_some()
            && let Some(graph) = self.graph.take()
        {
            retire_detached((graph, Arc::clone(&self.runtime)));
        }
    }
}

struct ActiveGraphRecording {
    graph: CudaGraphLifecycle,
    token: DeviceGraphToken,
    runtime: Arc<CudaRuntime>,
}

struct PendingGraphRecording(Option<ActiveGraphRecording>);

impl PendingGraphRecording {
    fn finish(mut self) -> Result<ActiveGraphRecording> {
        let recording = self.0.as_ref().expect("active graph recording");
        let completion = recording
            .graph
            .finish(recording.token, CaptureFinish::Install)?;
        let recording = self.0.take().expect("settled graph recording");
        if let Err(error) = recording
            .runtime
            .complete_registered_capture(completion)
            .into_result()
        {
            retire_detached(recording);
            return Err(error);
        }
        Ok(recording)
    }

    fn abort(&mut self) -> Result<()> {
        let recording = self.0.as_ref().expect("active graph recording");
        let completion = recording
            .graph
            .finish(recording.token, CaptureFinish::Abort)?;
        let recording = self.0.take().expect("settled graph recording");
        let result = recording
            .runtime
            .complete_registered_capture(completion)
            .into_result();
        retire_detached(recording);
        result
    }
}

impl Drop for PendingGraphRecording {
    fn drop(&mut self) {
        if self.0.is_some()
            && let Err(error) = self.abort()
        {
            eprintln!("CUDA graph recording cleanup failed: {error}");
            // If settlement was not confirmed, keep the exact runtime,
            // recording exclusion and all address owners alive.
            if let Some(recording) = self.0.take() {
                std::mem::forget(recording);
            }
        }
    }
}

/// One stream admits either a registered capture or other graph operations.
/// Replay holds admission through enqueue; explicit retirement holds it until
/// the same-stream reset has finished.
#[derive(Default)]
struct GraphUseGate(AtomicUsize);

struct GraphStreamAdmission<'a>(&'a AtomicUsize);

impl Drop for GraphStreamAdmission<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

impl GraphUseGate {
    const CAPTURING: usize = usize::MAX;

    fn admit_capture(&self) -> Result<()> {
        self.0
            .compare_exchange(0, Self::CAPTURING, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|state| {
                if state == Self::CAPTURING {
                    EpError::KernelFailed(
                        "cuda_ep: another registered capture is active on this stream; finish or abort it before capturing again".into(),
                    )
                } else {
                    EpError::KernelFailed(
                        "cuda_ep: graph replay, retirement or a boundary copy is still in progress on this stream; finish these operations before beginning capture".into(),
                    )
                }
            })
    }

    fn release_capture(&self) {
        let released =
            self.0
                .compare_exchange(Self::CAPTURING, 0, Ordering::Release, Ordering::Relaxed);
        debug_assert!(
            released.is_ok(),
            "registered CUDA capture released without admission"
        );
    }

    fn is_capturing(&self) -> bool {
        self.0.load(Ordering::Acquire) == Self::CAPTURING
    }

    fn admit_replay(&self) -> Result<GraphStreamAdmission<'_>> {
        self.admit_stream_operation("replay a CUDA graph")
    }

    fn admit_retirement(&self) -> Result<GraphStreamAdmission<'_>> {
        self.admit_stream_operation("reset a CUDA graph")
    }

    fn admit_copy(&self) -> Result<GraphStreamAdmission<'_>> {
        self.admit_stream_operation("enqueue a boundary copy")
    }

    fn admit_stream_operation(&self, operation: &str) -> Result<GraphStreamAdmission<'_>> {
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                state.checked_add(1).filter(|&next| next != Self::CAPTURING)
            })
            .map(|_| GraphStreamAdmission(&self.0))
            .map_err(|state| {
                if state == Self::CAPTURING {
                    EpError::KernelFailed(format!(
                        "cuda_ep: cannot {operation} during a registered capture on this stream; finish or abort it on the recording thread and retry after capture has settled",
                    ))
                } else {
                    EpError::KernelFailed(
                        "cuda_ep: too many concurrent graph operations; finish pending operations before retrying".into(),
                    )
                }
            })
    }
}

#[test]
fn graph_use_gate_keeps_registered_capture_and_replay_enqueues_disjoint() {
    let gate = GraphUseGate::default();
    let first = gate.admit_replay().unwrap();
    let second = gate.admit_replay().unwrap();
    let copy = gate.admit_copy().unwrap();
    assert!(gate.admit_capture().is_err());
    drop(first);
    assert!(gate.admit_capture().is_err());
    drop(second);
    assert!(gate.admit_capture().is_err());
    drop(copy);

    gate.admit_capture().unwrap();
    assert!(gate.is_capturing());
    assert!(gate.admit_capture().is_err());
    assert!(gate.admit_replay().is_err());
    assert!(gate.admit_copy().is_err());
    gate.release_capture();
    assert!(!gate.is_capturing());
    drop(gate.admit_replay().unwrap());
    gate.admit_capture().unwrap();
    gate.release_capture();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    doc = r#"
The isolated capture-error reset is intentionally absent from ordinary builds.
The runtime type remains publicly usable while the test-only mutation does not:

```
use nxrt_ep_cuda::CudaRuntime;

fn accepts_runtime(_: &CudaRuntime) {}
```

```compile_fail,E0599
use nxrt_ep_cuda::CudaRuntime;

fn production_cannot_reset_capture_error(runtime: &CudaRuntime) {
    unsafe {
        runtime.reset_capture_error_for_isolated_test().unwrap();
    }
}
```
"#
)]
pub struct CudaRuntime {
    native_allocation_domain: OnceLock<NativeAllocationDomain>,
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// Dedicated non-blocking transfer stream, distinct from the compute
    /// `stream`, used by [`CudaRuntime::htod_async`] so weight-paging host→device
    /// copies overlap kernels already queued on the compute stream (Phase-4
    /// compute/transfer overlap). Cross-stream ordering between the two streams
    /// is established explicitly through completion events, never an implicit
    /// default-stream barrier.
    copy_stream: Arc<CudaStream>,
    /// Registered graph lifecycles. The atomically published map makes the
    /// warmed replay lookup allocation- and mutex-free; capture/reset clone the
    /// small map under `owned_graphs_write`.
    owned_graphs: ArcSwap<HashMap<(GraphNamespace, DeviceGraphSlot), Arc<CudaGraphLifecycle>>>,
    owned_graphs_write: Mutex<()>,
    graph_use: GraphUseGate,
    active_capture_resources: ArcSwapOption<Vec<DeviceGraphResource>>,
    blas: CublasLt,
    cudnn: CudnnBackend,
    ordinal: u32,
    capabilities: CudaDeviceCapabilities,
    ptx_arch: String,
    cubin_arch: String,
    /// Cache of NVRTC-compiled modules, keyed by a stable module name, so each
    /// runtime compiles a given kernel (e.g. the fused attention softmax) at
    /// most once and reuses the loaded module for every kernel invocation.
    modules: Mutex<HashMap<&'static str, Arc<CudaModule>>>,
    /// Raw launch modules used by kernels whose warmed host path must not
    /// allocate. Kept separate from cudarc's safe-module cache because cudarc
    /// does not expose a raw function handle.
    raw_modules: Mutex<HashMap<&'static str, Arc<RawCudaModule>>>,
    /// Set after a driver rejects the toolkit's PTX ISA. Subsequent modules are
    /// compiled directly to the device's native SM CUBIN instead of repeating
    /// the failed load.
    nvrtc_cubin_fallback: AtomicBool,
    allocations: AtomicU64,
    frees: AtomicU64,
    /// Blocks freed through `free_raw` and held for reuse, keyed by size class.
    ///
    /// `free_raw` is told only a pointer, so the class each live block was
    /// carved from is recorded in `raw_pool_classes` at allocation time. Device
    /// addresses rather than pointers, so this stays `Send`/`Sync`; nothing
    /// here is dereferenced on the host.
    raw_pool: Mutex<HashMap<usize, Vec<CUdeviceptr>>>,
    raw_pool_classes: Mutex<HashMap<CUdeviceptr, usize>>,
    raw_pool_retained: AtomicU64,
    raw_pool_hits: AtomicU64,
    /// Identity for this runtime, unique in this process and never reused.
    ///
    /// Not the ordinal: several runtimes may share a device, and the point of
    /// the id is to tell them apart. Not an address either -- a dropped
    /// runtime's address can be handed to the next one, which is the very reuse
    /// this guards against. See [`crate::interleave_cache`].
    runtime_id: u64,
    /// Interleaved copies of int4 packed weights, keyed by the source weight's
    /// device address.
    ///
    /// A field rather than a process global because the key *is* an address
    /// this runtime's allocator minted: once the runtime goes away the address
    /// means nothing, and serving a later session's weight from an entry keyed
    /// on it is the #1726 defect. See [`crate::interleave_cache`].
    interleave: crate::interleave_cache::InterleaveCache,
    /// Whether device weight offload is on, meaning weight buffers may be paged.
    ///
    /// Set once by the provider when it configures residency. A paged weight's
    /// pages are retired by `weight_paging` without passing through
    /// `deallocate`, so `interleave` is never told the address died and cannot
    /// safely key on one. It refuses to cache at all when this is set; see
    /// [`crate::interleave_cache::InterleaveDevice::interleave_frees_are_observed`].
    weights_may_be_paged: std::sync::atomic::AtomicBool,
    raw_allocation_profile: RawAllocationProfile,
    host_to_device_copies: AtomicU64,
    device_to_host_copies: AtomicU64,
    async_host_to_device_copies: AtomicU64,
    forced_synchronizations: AtomicU64,
    /// Completion events recorded on a transfer/compute stream, keyed by an
    /// opaque fence id handed out to the executor inside an
    /// [`nxrt_ep_api::Fence`]. `wait_*_fence` removes and waits on the
    /// event, establishing a stream-ordered (non host-blocking) cross-stream
    /// dependency. See [`CudaRuntime::record_copy_fence`].
    fences: Mutex<HashMap<u64, CudaEvent>>,
    next_fence_id: AtomicU64,
    /// Persistent four-byte device word into which kernels latch an out-of-range
    /// bounds violation during deferred eager execution or CUDA-graph replay. It
    /// is set (via `atomicOr`) and never auto-cleared on the device. Only the
    /// owner-scoped validation lifecycle clears it while opening a generation or
    /// after publishing that generation's result. Graph reset never clears it.
    /// The host reads it after a request synchronization so eager or captured
    /// validation failures become hard errors before outputs are consumed.
    capture_error: CUdeviceptr,
    /// Sole authority for the provider-wide validation phase and cleanup owner.
    /// Recipient slots are setup-allocated and linked while this word is in
    /// `Preparing`/`Attaching`; the `Active -> Consuming` CAS is the cleanup
    /// linearization point.
    validation_state: AtomicU64,
    validation_head: AtomicPtr<DeviceValidationSlot>,
    validation_submitter: AtomicPtr<DeviceValidationSlot>,
    next_validation_generation: AtomicU64,
    validation_runtime_id: u64,
    // Boxes keep intrusive-list addresses stable when setup registration grows.
    #[allow(clippy::vec_box)]
    validation_owners: Mutex<Vec<Box<DeviceValidationSlot>>>,
    registered_validation_owners: AtomicUsize,
    validation_registry_lock_acquisitions: AtomicU64,
    validation_submissions: AtomicU64,
    #[cfg(feature = "gpu-tests")]
    validation_cleanups: AtomicU64,
    #[cfg(feature = "gpu-tests")]
    validation_consumer_pause: AtomicBool,
    #[cfg(feature = "gpu-tests")]
    validation_consumer_claimed: AtomicBool,
    #[cfg(feature = "gpu-tests")]
    validation_reset_pause: AtomicBool,
    #[cfg(feature = "gpu-tests")]
    validation_reset_claimed: AtomicBool,
    /// When set, the public [`CudaRuntime::synchronize`] becomes a no-op so the
    /// redundant trailing per-op eager device syncs (issued by kernels on the
    /// `!capturing` branch) are elided and launches pipeline on the in-order EP
    /// stream. Synchronous copies (`dtoh`/`dtod`) call the private
    /// [`CudaRuntime::force_synchronize`] and are therefore unaffected. On by
    /// default (eager decode is made consistent with the captured path, which
    /// already elides these); disable via `NXRT_DEFER_EAGER_SYNC=0`.
    defer_eager_sync: AtomicBool,
    /// Latched after a legacy-default-stream upload fails without a completion
    /// proof. Future final releases also fence that stream; success cannot clear
    /// an earlier failure's pending use.
    legacy_upload_unsettled: Arc<AtomicBool>,
    /// Capture-gate section covering this runtime's teardown, acquired in
    /// [`Drop::drop`] rather than at construction.
    ///
    /// **This field must stay last.** Fields drop in declaration order *after*
    /// the `drop` body returns, so a guard bound as a local inside that body is
    /// released too early -- before the modules and streams whose destruction is
    /// the hazard. Declared last, it is released last, and every earlier field's
    /// teardown happens while it is still held.
    teardown_section: Option<capture_gate::SynchronizingSection>,
}

/// Remove one registered event and transfer its ownership to exactly one
/// backend wait. Fence zero and absent/already-consumed ids are no-ops.
///
/// Keeping registry removal and backend dispatch in this small CUDA-agnostic
/// core makes the at-most-once ownership rule directly testable without a
/// second implementation of the production bookkeeping.
fn dispatch_registered_fence_wait<Event>(
    registry: &Mutex<HashMap<u64, Event>>,
    fence_id: u64,
    wait: impl FnOnce(&Event) -> Result<()>,
) -> Result<bool> {
    if fence_id == 0 {
        return Ok(false);
    }
    let event = registry
        .lock()
        .expect("cuda fence registry poisoned")
        .remove(&fence_id);
    let Some(event) = event else {
        return Ok(false);
    };
    wait(&event).map_err(|error| {
        EpError::KernelFailed(format!(
            "cuda_ep: fence {fence_id} was consumed, but its backend wait failed: {error}"
        ))
    })?;
    Ok(true)
}

impl std::fmt::Debug for CudaRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaRuntime")
            .field("ordinal", &self.ordinal)
            .field("capabilities", &self.capabilities)
            .finish()
    }
}

mod capture;
mod compile;
mod construction;
mod validation;
impl CudaRuntime {
    pub(crate) fn install_allocation_domain(
        &self,
        domain: &Arc<crate::provider::CudaAllocationDomain>,
    ) -> Result<()> {
        if domain.device() != nxrt_ir::DeviceId::cuda(self.ordinal) {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: cannot install allocation domain for {:?} into CUDA runtime {}; construct both for the same device",
                domain.device(),
                self.ordinal,
            )));
        }
        let (allocations, frees) = domain.counter_handles();
        self.native_allocation_domain.set(NativeAllocationDomain {
            domain: Arc::downgrade(domain), allocations, frees,
        }).map_err(|_| EpError::KernelFailed(format!(
            "cuda_ep: CUDA runtime {} already has an allocation domain; select allocator backing before constructing the provider instead of replacing its domain",
            self.ordinal,
        )))
    }

    fn allocation_domain(&self) -> Result<Arc<crate::provider::CudaAllocationDomain>> {
        self.native_allocation_domain.get().and_then(|installed| installed.domain.upgrade())
            .ok_or_else(|| EpError::KernelFailed(format!(
                "cuda_ep: native device allocation admission on CUDA runtime {} requires its live provider allocation domain; construct through CudaExecutionProvider and retain it during preparation",
                self.ordinal,
            )))
    }

    /// Fail the `checkpoint`th staged warm-cache mutation for this runtime.
    ///
    /// The seam is runtime-wide because all capture-capable kernels share the
    /// same transaction contract. Tests choose a later checkpoint to prove that
    /// a multi-slot candidate rolls back after real allocation/upload work.
    #[cfg(feature = "gpu-tests")]
    #[doc(hidden)]
    pub fn fail_warm_transaction_at_for_test(&self, checkpoint: usize) {
        assert!(checkpoint > 0, "warm transaction checkpoint is one-based");
        warm_transaction_faults()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(self.runtime_id, checkpoint);
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn staged_warm_cache_mutation(&self, stage: &str) -> Result<()> {
        let mut faults = warm_transaction_faults()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(remaining) = faults.get_mut(&self.runtime_id) else {
            return Ok(());
        };
        *remaining -= 1;
        if *remaining != 0 {
            return Ok(());
        }
        faults.remove(&self.runtime_id);
        Err(EpError::KernelFailed(format!(
            "cuda_ep injected staged warm-cache failure after {stage}"
        )))
    }

    #[cfg(not(feature = "gpu-tests"))]
    pub(crate) fn staged_warm_cache_mutation(&self, _stage: &str) -> Result<()> {
        Ok(())
    }

    /// Allocate and zero the persistent capture-error latch word. Split out of
    /// [`CudaRuntime::new`] so it can use the runtime's own bound-context
    /// alloc/copy helpers.
    fn with_capture_error_word(mut self) -> Result<Self> {
        let ptr = self.alloc_raw(std::mem::size_of::<u32>())?;
        // SAFETY: `ptr` is a fresh four-byte device allocation owned by this
        // runtime; zeroing it establishes the un-latched initial state.
        unsafe { self.htod(&0_u32.to_ne_bytes(), ptr) }?;
        self.capture_error = ptr;
        Ok(self)
    }

    /// The CUDA device ordinal this runtime drives.
    /// The CUDA context this runtime is bound to.
    ///
    /// Exposed so driver-only components -- the device allocator and the
    /// virtual-memory backing -- can share the context without depending on the
    /// runtime's cudart and cuBLAS preconditions.
    pub fn cuda_context(&self) -> std::sync::Arc<cudarc::driver::CudaContext> {
        std::sync::Arc::clone(&self.context)
    }

    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// Hardware capabilities reported by the selected CUDA device.
    pub fn capabilities(&self) -> CudaDeviceCapabilities {
        self.capabilities
    }

    /// The cuBLASLt handle.
    pub fn blas(&self) -> &CublasLt {
        &self.blas
    }

    /// The lazily initialized cuDNN backend bound to this runtime's stream.
    pub fn cudnn(&self) -> &CudnnBackend {
        &self.cudnn
    }

    /// The raw CUDA stream the EP submits work on.
    pub fn stream_ptr(&self) -> cudarc::driver::sys::CUstream {
        self.stream.cu_stream()
    }

    /// The EP's compute stream (for `launch_builder`-based kernel launches).
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The EP's dedicated host→device transfer stream, used for asynchronous
    /// weight prefetch that overlaps compute (Phase-4). Kept distinct from the
    /// compute [`stream`](Self::stream) so a prefetch of the next expert's
    /// weights runs concurrently with the current wave's kernels.
    pub fn copy_stream(&self) -> &Arc<CudaStream> {
        &self.copy_stream
    }

    /// Raw device pointer to the persistent capture-error latch word, passed to
    /// capture-safe kernels so they can `atomicOr` a bounds-violation code into
    /// it (and read it back to propagate the poison to later kernels/replays).
    pub fn capture_error_ptr(&self) -> CUdeviceptr {
        self.capture_error
    }

    /// Read the latching capture-error word device → host, returning the raw
    /// violation bitmask (zero when no capture-safe kernel has tripped).
    ///
    /// This does not clear the latch: once set, subsequent work stays poisoned
    /// until [`CudaRuntime::reset_capture_error`]. Callers invoke this only after
    /// a request-level host synchronization boundary.
    pub fn check_capture_error(&self) -> Result<u32> {
        self.require_capture_latch()?;
        let mut bytes = [0_u8; std::mem::size_of::<u32>()];
        // SAFETY: `capture_error` is a live four-byte device allocation owned by
        // this runtime for its whole lifetime.
        unsafe { self.dtoh(&mut bytes, self.capture_error) }?;
        Ok(u32::from_ne_bytes(bytes))
    }
}

fn validate_bound_foreign_device_range(
    context: &CudaContext,
    ptr: CUdeviceptr,
    len: usize,
) -> Result<()> {
    use cudarc::driver::sys as cu;

    if ptr == 0 || len == 0 {
        return Err(EpError::KernelFailed(
                "CUDA foreign buffer requires a non-null pointer and nonzero byte extent; handle empty tensors separately".into(),
            ));
    }
    let mut owner: cu::CUcontext = std::ptr::null_mut();
    let mut memory_type = 0u32;
    // These driver queries inspect metadata without dereferencing the address.
    unsafe {
        cu::cuPointerGetAttribute(
            std::ptr::from_mut(&mut owner).cast(),
            cu::CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
            ptr,
        )
        .result()
        .map_err(|e| {
            driver_err(
                "query foreign CUDA pointer context; use an allocation from the selected context",
                e,
            )
        })?;
        cu::cuPointerGetAttribute(
            std::ptr::from_mut(&mut memory_type).cast(),
            cu::CUpointer_attribute::CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
            ptr,
        )
        .result()
        .map_err(|e| {
            driver_err(
                "query foreign CUDA pointer memory type; use a live device allocation",
                e,
            )
        })?;
    }
    check_foreign_device_range(
        owner == context.cu_ctx(),
        memory_type == cu::CUmemorytype::CU_MEMORYTYPE_DEVICE as u32,
        ptr,
        len,
        || {
            let mut base = 0;
            let mut size = 0;
            unsafe { cu::cuMemGetAddressRange_v2(&mut base, &mut size, ptr) }
                    .result()
                    .map_err(|e| driver_err("query foreign CUDA allocation extent; use an allocation supported by cuMemGetAddressRange", e))?;
            Ok((base, size))
        },
    )
}

mod allocation;
mod fence;
mod transfer;
impl CudaRuntime {
    /// Block until all submitted work on the EP's dedicated stream completes.
    ///
    /// Deferred by default (eager decode is made consistent with the captured
    /// path); this becomes a no-op unless `NXRT_DEFER_EAGER_SYNC=0`
    /// restores the old always-sync behavior. The trailing per-op eager syncs
    /// are redundant because (a) kernel→kernel ordering is guaranteed by the
    /// single in-order EP stream and (b) synchronous copies (`dtoh`/`dtod`)
    /// issue their own [`force_synchronize`] before returning. Eliding
    /// these lets eager decode pipeline launches the way a captured graph does.
    pub fn synchronize(&self) -> Result<()> {
        if self.defer_eager_sync.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.force_synchronize()
    }

    /// Unconditional stream drain for completion boundaries regardless of
    /// the eager-sync deferral flag.
    fn force_synchronize(&self) -> Result<()> {
        self.forced_synchronizations.fetch_add(1, Ordering::Relaxed);
        self.stream
            .synchronize()
            .map_err(|e| driver_err("stream synchronize", e))
    }

    /// Unconditional compute-stream drain used as a **correctness barrier**
    /// before releasing or remapping device memory a kernel may still be
    /// reading — e.g. immediately before `cuMemUnmap` of an evicted weight
    /// granule in `weight_paging.rs`.
    ///
    /// Unlike [`synchronize`], this ignores the `defer_eager_sync` deferral
    /// (#1383). Eliding a *trailing per-op* eager sync is safe — the single
    /// in-order EP stream preserves kernel→kernel ordering — but eliding a
    /// *pre-unmap* drain is a use-after-unmap: the granule is unmapped while an
    /// in-flight decode kernel still references its VA. This was observed as
    /// `CUDA_ERROR_ILLEGAL_ADDRESS` on the weight-offload repro (11/11 runs).
    ///
    /// A silent variant — a late read returning a *successor weight's* bytes
    /// under stable-slot reuse (#716) — was hypothesised and then **falsified**:
    /// stable slots are keyed by weight `key`, a slot's VA is reused only for
    /// the same key, and on collision admission refuses rather than remaps, so a
    /// stale read hits either decommitted physical memory (faults) or the same
    /// weight's byte-identical bytes — never a different weight. The 11/11 runs
    /// all crashed; 0 diverged. The hazard here is therefore a loud fault, not
    /// silent corruption. See #1439 for the full chain.
    ///
    /// Any caller that must know all prior compute has retired before
    /// freeing/remapping memory MUST use this, never `synchronize()`.
    pub fn drain_for_unmap(&self) -> Result<()> {
        self.force_synchronize()
    }

    /// Toggle the eager-sync deferral at runtime (see [`synchronize`]).
    pub fn set_defer_eager_sync(&self, enabled: bool) {
        self.defer_eager_sync.store(enabled, Ordering::Relaxed);
    }

    /// Whether the eager-fast path is active. When true, kernels skip their
    /// eager-only host-side validation readbacks (index/position bounds checks)
    /// — these are numerically inert (a correct model never trips them) and the
    /// captured path already relies on the device error latch instead of a
    /// per-op D2H. Eliding them removes the blocking scalar D2H that otherwise
    /// serializes each eager op against the GPU.
    pub fn eager_sync_deferred(&self) -> bool {
        self.defer_eager_sync.load(Ordering::Relaxed)
    }

    /// Whether the EP's compute stream is currently capturing into a CUDA graph.
    /// A stream synchronize is illegal during capture, so device-resident kernels
    /// use this to skip the trailing sync while a graph is being recorded.
    pub fn is_capturing(&self) -> Result<bool> {
        Ok(self.stream_capture_status()?
            != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    }

    /// Cold resource misses must fail before any device mutation. The process
    /// gate excludes other registered captures but is reentrant on their own
    /// thread and cannot observe externally started capture on this stream.
    /// Call only after a cache/pool miss so warm reuse adds no driver query.
    fn require_eager_resource_preparation(&self, resource: impl std::fmt::Display) -> Result<()> {
        let status = self
            .stream_capture_status()
            .map_err(|source| EpError::Backend {
                operation: "observe CUDA capture before resource preparation",
                source: Box::new(source),
            })?;
        if status != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: cannot prepare {resource} during CUDA graph capture; \
                 prepare and warm the complete resource set before beginning capture"
            )));
        }
        Ok(())
    }

    /// Require the real owner on a path already confirmed to be capturing.
    /// An external stream capture has no tracked flags, but still cannot embed
    /// private addresses without a registered ownership sink.
    pub(crate) fn require_captured_address_owner(
        &self,
        identity: usize,
        label: &str,
    ) -> Result<()> {
        let resources = self.active_capture_resources.load();
        validate_captured_address_owner(
            self.graph_use.is_capturing(),
            resources.as_ref().map(|resources| resources.as_slice()),
            identity,
            label,
        )
    }

    /// Require a registered owner for a borrowed workspace before embedding it
    /// in a capture. Call only on the capture path; raw/unregistered capture
    /// must never turn an address or arbitrary token into ownership permission.
    pub(crate) fn require_registered_workspace_capture(
        &self,
        workspace: nxrt_ep_api::WorkspaceView,
        label: &str,
    ) -> Result<()> {
        let resources = self.active_capture_resources.load();
        let registered = self.graph_use.is_capturing();
        require_workspace_capture_pin(
            if registered {
                resources.as_ref().map(|resources| resources.as_slice())
            } else {
                None
            },
            workspace,
            label,
        )
    }

    /// This runtime's process-unique identity. See [`Self::runtime_id`].
    pub(crate) fn runtime_id(&self) -> u64 {
        self.runtime_id
    }

    /// Prepare a shared owning conversion for an explicitly immutable source.
    pub(crate) fn prepare_interleaved_int4(
        self: &Arc<Self>,
        source: crate::interleave_cache::ImmutablePackedWeight,
    ) -> Result<(Arc<crate::interleave_cache::InterleaveEntry>, bool)> {
        self.interleave.prepare(self, source)
    }

    /// Release every interleaved weight copy this runtime holds.
    ///
    /// The backstop, for anything still cached when the runtime itself goes
    /// away. The load-bearing eviction is [`Self::invalidate_interleaved_for`],
    /// which runs per buffer as the provider frees it.
    #[cfg(test)]
    pub(crate) fn release_interleaved_weights(&self) {
        self.interleave.release_all();
    }

    /// Drop any interleaved copy derived from the buffer at `base`.
    ///
    /// The provider calls this as it frees a device buffer, passing the whole
    /// allocation — an entry is keyed on a weight's data pointer, which may sit
    /// at an offset inside the buffer being freed. That address names that
    /// weight only until this moment; past it the allocator may hand it to the
    /// next weight of the same size, whose interleave would otherwise be served
    /// out of this entry (#1726). A provider outlives its executors — sibling
    /// plans share one, and the control-flow child-executor cache evicts plans
    /// and frees their initializers back into the same arena — so runtime
    /// scoping alone leaves that window open and this is what closes it.
    pub(crate) fn invalidate_interleaved_for(&self, base: CUdeviceptr, len: usize) {
        self.interleave.invalidate(base, len);
    }

    /// Record that device weight offload is on, so weight buffers may be paged.
    ///
    /// One-way: a runtime that has ever paged weights can have had an address
    /// recycled behind the interleave cache's back, so there is no sound way
    /// back to caching for the rest of its life.
    pub(crate) fn set_weights_may_be_paged(&self) {
        self.weights_may_be_paged
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether weight buffers on this runtime may be paged by the offload path.
    pub(crate) fn weights_may_be_paged(&self) -> bool {
        self.weights_may_be_paged
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Interleaved weight copies this runtime currently holds.
    #[cfg(test)]
    pub(crate) fn interleaved_weight_count(&self) -> usize {
        self.interleave.len()
    }

    /// Allocate `bytes` of page-locked (pinned) host staging memory suitable as
    /// the source of [`CudaRuntime::htod_async`]. Pinned memory lets the driver
    /// DMA host→device without an internal pageable-staging copy, which is what
    /// makes the transfer genuinely asynchronous and overlappable.
    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedStaging> {
        self.bind()?;
        // Page-locking host memory synchronizes the device; see `alloc_raw`.
        let _section = capture_gate::synchronizing_section();
        // SAFETY: `malloc_host` returns a fresh page-locked host allocation on
        // the bound context; `PinnedStaging` owns it and frees it once on drop.
        let ptr = unsafe { cudarc::driver::result::malloc_host(bytes.max(1), 0) }
            .map_err(|e| driver_err("cuMemHostAlloc", e))?;
        Ok(PinnedStaging {
            ptr: ptr.cast::<u8>(),
            len: bytes,
            context: self.context.clone(),
        })
    }

    /// Copy immutable bytes into page-locked, device-mapped host memory.
    ///
    /// Kernels read the returned table in place over the bus, so a large table
    /// of which each step touches only a few rows costs no device memory.
    /// The allocation is write-combined: the device reads it without snooping
    /// CPU caches, and the host never reads it back.
    pub fn alloc_mapped_host_copy(&self, bytes: &[u8]) -> Result<MappedHostTable> {
        const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;
        const CU_MEMHOSTALLOC_WRITECOMBINED: u32 = 0x04;
        self.bind()?;
        // Page-locking host memory synchronizes the device; see `alloc_raw`.
        let _section = capture_gate::synchronizing_section();
        let len = bytes.len().max(1);
        // SAFETY: `malloc_host` returns a fresh page-locked, device-mapped
        // allocation of `len` bytes on the bound context. `MappedHostTable`
        // owns it from here and frees it once on drop.
        let ptr = unsafe {
            cudarc::driver::result::malloc_host(
                len,
                CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_WRITECOMBINED,
            )
        }
        .map_err(|e| driver_err("cuMemHostAlloc(DEVICEMAP)", e))?;
        let mut table = MappedHostTable {
            ptr: ptr.cast::<u8>(),
            device_ptr: 0,
            len: bytes.len(),
            context: self.context.clone(),
        };
        // SAFETY: the destination is a live `len`-byte host allocation that
        // nothing else references yet, and it cannot overlap `bytes`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), table.ptr, bytes.len()) };
        let mut device_ptr: CUdeviceptr = 0;
        // SAFETY: `ptr` was allocated with DEVICEMAP on this context, so the
        // driver has a device address covering the whole allocation.
        unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut device_ptr, ptr, 0) }
            .result()
            .map_err(|e| driver_err("cuMemHostGetDevicePointer", e))?;
        table.device_ptr = device_ptr;
        Ok(table)
    }
}

/// Owned page-locked host table that device kernels read through its mapped
/// device address. Freed exactly once on drop through the owning CUDA context.
pub struct MappedHostTable {
    ptr: *mut u8,
    device_ptr: CUdeviceptr,
    len: usize,
    context: Arc<CudaContext>,
}

// SAFETY: the table owns one immutable page-locked allocation; its addresses
// are plain values that may move between threads, and nothing mutates the
// contents after construction.
unsafe impl Send for MappedHostTable {}
unsafe impl Sync for MappedHostTable {}

impl MappedHostTable {
    /// Device address of the first byte.
    pub fn device_ptr(&self) -> CUdeviceptr {
        self.device_ptr
    }

    /// Number of table bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl std::fmt::Debug for MappedHostTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedHostTable")
            .field("len", &self.len)
            .finish()
    }
}

impl Drop for MappedHostTable {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        // Unpinning synchronizes the device; see `CudaRuntime::alloc_raw`.
        let _section = capture_gate::synchronizing_section();
        // SAFETY: `ptr` came from `malloc_host` on this context and is freed
        // exactly once here.
        let _ = unsafe { cudarc::driver::result::free_host(self.ptr.cast::<c_void>()) };
    }
}

/// Witness that a host→device copy issued on the transfer stream has **completed
/// on the host timeline** — not merely been enqueued.
///
/// It is a zero-sized token whose sole field is private to this module, so it
/// can only be minted by a copy primitive here that host-synchronizes the copy
/// before returning (today, [`CudaRuntime::htod_async_elapsed_ms`]). Nothing
/// outside `runtime` can fabricate one.
///
/// Its purpose is a compile-time proof obligation: reusing (or freeing) the
/// pinned buffer that was the *source* of a copy is only sound once that copy's
/// DMA read has finished. The pinned-staging pool's reuse path
/// (`PinnedStagingPool::release` / `PooledStaging::retire`) consumes a
/// `CopyCompleted`. If the page-in path is ever switched to a non-blocking
/// `htod_async` + deferred fence, no `CopyCompleted` is available at the reuse
/// site, so the code **fails to compile** until the author threads the witness
/// through after awaiting the fence — the hazard cannot be reached by accident.
#[derive(Debug)]
#[must_use = "a CopyCompleted witness exists to gate pinned-buffer reuse; dropping it is pointless"]
pub struct CopyCompleted(());

impl CopyCompleted {
    /// Mint a witness. Private to `runtime` so only a host-synchronizing copy
    /// primitive in this module can produce one.
    fn new() -> Self {
        CopyCompleted(())
    }

    /// Test-only constructor. Unit tests in this crate that exercise the pool
    /// without issuing a real copy need a witness; this keeps them honest about
    /// requiring one without granting non-test code the ability to forge it.
    #[cfg(test)]
    pub(crate) fn new_for_test() -> Self {
        CopyCompleted(())
    }
}

/// Owned page-locked (pinned) host staging buffer used as the source of an
/// asynchronous host→device weight prefetch. Freed exactly once on drop through
/// the owning CUDA context.
pub struct PinnedStaging {
    ptr: *mut u8,
    len: usize,
    context: Arc<CudaContext>,
}

// SAFETY: `PinnedStaging` owns a single page-locked host allocation; the raw
// pointer is a plain address that is safe to move between threads. Concurrent
// access to the *contents* is governed by `&`/`&mut self` like any `Vec<u8>`.
unsafe impl Send for PinnedStaging {}
unsafe impl Sync for PinnedStaging {}

impl PinnedStaging {
    /// Number of bytes in the staging buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the staging buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Host-writable view of the staging bytes (fill this before prefetching).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` names a live `len`-byte host allocation uniquely borrowed
        // through `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Host-readable view of the staging bytes.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` names a live `len`-byte host allocation shared through
        // `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl std::fmt::Debug for PinnedStaging {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedStaging")
            .field("len", &self.len)
            .finish()
    }
}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        // Unpinning synchronizes the device; see `CudaRuntime::alloc_raw`.
        let _section = capture_gate::synchronizing_section();
        // SAFETY: `ptr` came from `malloc_host` on this context and is freed
        // exactly once here.
        let _ = unsafe { cudarc::driver::result::free_host(self.ptr.cast::<c_void>()) };
    }
}

impl Drop for CudaRuntime {
    fn drop(&mut self) {
        // Tearing a runtime down unloads its modules and destroys its streams.
        // `cuModuleUnload` and `cuStreamDestroy` synchronize the device, so a
        // runtime going out of scope on one thread can invalidate a CUDA graph
        // capture on another. Those calls are made by `cudarc` as the fields
        // drop, not by this crate, so the section has to cover the whole
        // teardown rather than any individual call.
        //
        // Stored in the last-declared field instead of a local: locals are
        // released when this body returns, which is *before* the fields drop.
        // See `teardown_section`.
        self.teardown_section = capture_gate::synchronizing_section();
        // Revoke source names and release the cache's native owners before
        // field teardown. Graph pins may retain independent domain ownership;
        // native retirement does not need to upgrade this dying runtime.
        self.interleave.release_all();
        if self.capture_error != 0 {
            // SAFETY: `capture_error` was allocated by this runtime's `alloc_raw`
            // in `with_capture_error_word` and is freed exactly once here.
            let _ = unsafe { self.free_raw(self.capture_error) };
            self.capture_error = 0;
        }
    }
}

/// Reinterpret an EP [`nxrt_ep_api::DeviceBuffer`] raw pointer (or a
/// [`nxrt_ep_api::TensorView`] data pointer) as a CUDA device pointer.
/// CUDA device pointers are integer addresses; the EP stores them in the opaque
/// pointer slot, so this is a value reinterpretation, never a host deref.
#[inline]
pub fn cuptr(raw: *const c_void) -> CUdeviceptr {
    raw as usize as CUdeviceptr
}

/// Inverse of [`cuptr`]: pack a CUDA device pointer into the opaque pointer slot
/// used by [`nxrt_ep_api::DeviceBuffer`].
#[inline]
pub fn raw_ptr(dptr: CUdeviceptr) -> *mut c_void {
    dptr as usize as *mut c_void
}

fn track_legacy_upload<T>(unsettled: &AtomicBool, result: Result<T>) -> Result<T> {
    if result.is_err() {
        unsettled.store(true, Ordering::Release);
    }
    result
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod workspace_capture_resources_tests;

#[cfg(test)]
mod validation_completion_tests {
    use super::*;

    #[test]
    fn host_poll_preserves_pending_and_sticky_success_or_failure() {
        let owner = DeviceValidationOwner::new();
        let slot = DeviceValidationSlot::new(owner);
        let token = DeviceValidationToken::new(owner, 7);
        slot.flags.store(0xdead, Ordering::Relaxed);
        slot.state.store(
            validation_slot_word(ValidationSlotPhase::Pending, 7),
            Ordering::Release,
        );
        assert_eq!(completed_validation_slot(&slot, token).unwrap(), None);
        assert_eq!(slot.flags.load(Ordering::Relaxed), 0xdead);
        for flags in [0, 0x40] {
            slot.flags.store(flags, Ordering::Release);
            let complete = validation_slot_word(ValidationSlotPhase::Complete, 7);
            slot.state.store(complete, Ordering::Release);
            for _ in 0..3 {
                assert_eq!(
                    completed_validation_slot(&slot, token).unwrap(),
                    Some(flags)
                );
                assert_eq!(slot.state.load(Ordering::Acquire), complete);
                assert_eq!(slot.flags.load(Ordering::Relaxed), flags);
            }
        }
    }

    #[test]
    fn host_poll_refuses_foreign_stale_idle_and_retired_generations() {
        let owner = DeviceValidationOwner::new();
        let slot = DeviceValidationSlot::new(owner);
        let token = DeviceValidationToken::new(owner, 7);
        for phase in [
            ValidationSlotPhase::Idle,
            ValidationSlotPhase::Retired,
            ValidationSlotPhase::Pending,
            ValidationSlotPhase::Complete,
        ] {
            slot.state
                .store(validation_slot_word(phase, 8), Ordering::Release);
            let error = completed_validation_slot(&slot, token)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("stale") && error.contains("generation=7"),
                "{error}"
            );
        }
        let foreign = DeviceValidationToken::new(DeviceValidationOwner::new(), 8);
        assert!(
            completed_validation_slot(&slot, foreign)
                .unwrap_err()
                .to_string()
                .contains("foreign")
        );
    }

    #[test]
    fn host_poll_never_borrows_a_replacement_generations_flags() {
        let owner = DeviceValidationOwner::new();
        let slot = Arc::new(DeviceValidationSlot::new(owner));
        let writer = slot.clone();
        let update = std::thread::spawn(move || {
            for generation in 1..=2048u64 {
                writer.state.store(
                    validation_slot_word(ValidationSlotPhase::Pending, generation),
                    Ordering::Release,
                );
                writer
                    .flags
                    .store(generation as u32 ^ 0x1234, Ordering::Release);
                writer.state.store(
                    validation_slot_word(ValidationSlotPhase::Complete, generation),
                    Ordering::Release,
                );
            }
        });
        for generation in 1..=2048u64 {
            if let Ok(Some(flags)) =
                completed_validation_slot(&slot, DeviceValidationToken::new(owner, generation))
            {
                assert_eq!(flags, generation as u32 ^ 0x1234);
            }
        }
        update.join().unwrap();
        assert_eq!(
            completed_validation_slot(&slot, DeviceValidationToken::new(owner, 2048)).unwrap(),
            Some(2048 ^ 0x1234)
        );
    }
}

#[cfg(all(test, feature = "gpu-tests"))]
mod cold_resource_capture_tests {
    use super::*;

    #[test]
    fn cold_resource_misses_reject_real_capture_without_publishing_or_allocating() {
        const SOURCE: &str = r#"extern "C" __global__ void no_op() {}"#;
        for registered in [false, true] {
            let runtime = CudaRuntime::new(0).expect("CUDA device required with gpu-tests");
            runtime
                .nvrtc_function("preflight_warm", SOURCE, "no_op")
                .unwrap();
            runtime
                .nvrtc_raw_function("preflight_warm_raw", SOURCE, "no_op")
                .unwrap();
            // The warm pool route is deliberately retained: this check guards
            // new driver allocation, not a new quota protocol around reuse.
            let pooled = runtime.alloc_raw(256).unwrap();
            unsafe { runtime.free_raw(pooled) }.unwrap();
            assert!(
                runtime.raw_pool_retained_bytes() > 0,
                "fixture requires the default nonzero raw pool"
            );
            let allocations = runtime.allocation_counts();
            let transfers = runtime.transfer_counts();
            let syncs = runtime.forced_synchronization_count();
            let modules = runtime.modules.lock().unwrap().len();
            let raw_modules = runtime.raw_modules.lock().unwrap().len();
            let fallback = runtime.nvrtc_cubin_fallback.load(Ordering::Relaxed);
            if registered {
                runtime.begin_graph_capture(&[]).unwrap();
            } else {
                runtime.stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
            }
            let lifecycle_locks = runtime.graph_lifecycle_lock_acquisition_count();
            let regular = runtime
                .nvrtc_function("preflight_cold", SOURCE, "no_op")
                .expect_err("cold regular module must reject capture");
            let raw = runtime
                .nvrtc_raw_function("preflight_cold_raw", SOURCE, "no_op")
                .err()
                .expect("cold raw module must reject capture");
            let allocation = runtime.alloc_raw(16 << 20).unwrap_err();
            for (failure, resource) in [
                (regular, "NVRTC module 'preflight_cold'"),
                (raw, "raw NVRTC module 'preflight_cold_raw'"),
                (allocation, "device allocation of 16777216 bytes"),
            ] {
                let message = failure.to_string();
                assert!(
                    message.contains(resource)
                        && message.contains("during CUDA graph capture")
                        && message.contains("before beginning capture"),
                    "{message}"
                );
            }
            assert_eq!(
                runtime.graph_lifecycle_lock_acquisition_count(),
                lifecycle_locks
            );
            assert_eq!(runtime.modules.lock().unwrap().len(), modules);
            assert_eq!(runtime.raw_modules.lock().unwrap().len(), raw_modules);
            assert_eq!(
                runtime.nvrtc_cubin_fallback.load(Ordering::Relaxed),
                fallback
            );
            runtime
                .nvrtc_function("preflight_warm", SOURCE, "no_op")
                .unwrap();
            runtime
                .nvrtc_raw_function("preflight_warm_raw", SOURCE, "no_op")
                .unwrap();
            let reused = runtime.alloc_raw(256).unwrap();
            assert_eq!(reused, pooled);
            assert_eq!(
                runtime.stream.capture_status().unwrap(),
                cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE,
                "rejection must not invalidate capture"
            );
            assert_eq!(runtime.allocation_counts(), allocations);
            assert_eq!(runtime.transfer_counts(), transfers);
            assert_eq!(runtime.forced_synchronization_count(), syncs);
            if registered {
                runtime.abort_graph_capture().unwrap();
            } else {
                runtime.test_end_unregistered_graph_capture().unwrap();
            }
            unsafe { runtime.free_raw(reused) }.unwrap();
            // A rejected miss leaves no poisoned entry: eager re-preparation
            // can publish both kinds of module and perform the allocation.
            runtime
                .nvrtc_function("preflight_cold", SOURCE, "no_op")
                .unwrap();
            runtime
                .nvrtc_raw_function("preflight_cold_raw", SOURCE, "no_op")
                .unwrap();
            let fresh = runtime.alloc_raw(16 << 20).unwrap();
            unsafe { runtime.free_raw(fresh) }.unwrap();
        }
    }
}

#[cfg(all(test, feature = "gpu-tests"))]
mod stream_capture_observation_tests;
