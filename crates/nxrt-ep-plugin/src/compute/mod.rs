//! `ExportedComputeInfo` — wraps Rust `Kernel`s as `OrtNodeComputeInfo` callbacks.
//!
//! # Shape-inference contract
//!
//! Every op that can appear in a subgraph must have an explicit `ShapeInference`
//! variant. The **fail-closed** policy: if an op has no modelled rule its
//! `ShapeInference` is `Declined { op_type, domain }` and `infer_shapes` returns
//! an error naming the op and domain. This surfaces at Compute time — never
//! silently producing a wrong-shape tensor.
//!
//! [`ShapeInference::for_node`] is the single dispatch point: it takes the
//! compiled IR `Node`, its input shapes and its output count, and selects either
//! the shared native registry adapter or a plugin-only rule. There is
//! deliberately no attribute-blind op-name entry point.

#[cfg(test)]
use nxrt_ep_api::WorkspaceRequirement;

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_api as ort;
use nxrt_ep_api::device_recording::{
    PairedRecurrentLoan, PairedRecurrentRouteV1, RecurrentFfnRouteV1,
};
use nxrt_ep_api::kernel::validate_kernel_sized_outputs;
use nxrt_ep_api::kernel::{
    Kernel, KernelSizedOutput, KernelSizedOutputMetadata, KernelSizedOutputPolicy, OutputMetadata,
    TensorMetadata, WorkspaceLifetime, WorkspacePreparation, WorkspaceView,
};
use nxrt_ep_api::tensor::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
use nxrt_ep_api::{HostToDeviceCopier, WorkspaceContextKey, WorkspaceContextReader};
use nxrt_ir::{DataType, DeviceId};

use crate::kernel_ctx::{
    CachedConstantInput, OutputAllocationError, allocate_output, read_inputs_into_with_cache,
};
use crate::status::{fail_status, ok_status};

mod shape_inference;

// Keep the FFI accounting and scratch ownership audits on the same sources.
#[cfg(test)]
pub(crate) const COMPUTE_SOURCES: &str = concat!(
    include_str!("mod.rs"),
    "\n",
    include_str!("export.rs"),
    "\n",
    include_str!("placement.rs"),
    "\n",
    include_str!("staging.rs"),
    "\n",
    include_str!("execution.rs"),
    "\n",
    include_str!("kernel_outputs.rs"),
    "\n",
    include_str!("scratch.rs"),
    "\n",
    include_str!("shape_inference.rs"),
    "\n",
    include_str!("workspace.rs")
);
#[cfg(test)]
mod tests;
mod workspace;
#[cfg(test)]
mod workspace_tests;

use shape_inference::*;
pub use shape_inference::{ConvSpatialAxis, DeclineReason, ShapeInference};
#[cfg(feature = "testutil")]
pub use shape_inference::{
    infer_shapes_for_test, kernel_sized_output_strategy_census, shared_native_rule_names_for_test,
};
use workspace::*;
#[allow(unused_imports)]
pub(crate) use workspace::{HostPool, IntermediateBuf, IntermediateStorage, RunScratch};

/// A compiled kernel bundled with the metadata needed to drive execution
/// through the ORT kernel context.
pub struct CompiledKernelEntry {
    pub kernel: Box<dyn Kernel>,
    pub num_inputs: usize,
    pub num_outputs: usize,
    /// Per-output declared IR dtype, read from the ORT graph's value info at
    /// Compile time. Indexed by output slot. Never inferred from inputs —
    /// this is the authoritative dtype for each output tensor. Absent optional
    /// outputs carry their actual ORT-declared dtype (not `Undefined`) so
    /// scratch buffers can be sized correctly for f16/bf16 ops.
    pub output_dtypes: Vec<DataType>,
    /// Which output slots are absent (omitted optional outputs). Absent slots
    /// get a scratch buffer at runtime; present slots are allocated via ORT.
    pub absent_output_slots: HashSet<usize>,
    pub shape_inference: ShapeInference,
    /// Maps node input position → `Some(ort_index)` for present inputs,
    /// `None` for absent optional inputs. Used by the single-kernel fast
    /// path to reconstruct the positional input list with absent sentinels.
    /// Routed partitions leave this empty and use SubgraphRouting instead.
    pub input_slots: Vec<Option<usize>>,
}

// ──────────────────────────────────────────────────────────────────────────────
// Scratch buffer sizing — single source of truth
// ──────────────────────────────────────────────────────────────────────────────

/// Size discarded optional-output storage from its complete logical shape.
/// Keep at least one padded element, including for an empty tensor. The
/// eight-byte minimum per element preserves kernels that write wider internal
/// statistics than the declared output dtype. Both compute paths use this rule.
fn absent_output_scratch_bytes(shape: &[usize], dtype: DataType) -> Result<usize, String> {
    let bytes = || {
        if dtype == DataType::Undefined || dtype.byte_size() == 0 {
            return None;
        }
        nxrt_ir::checked_numel(shape)?
            .max(1)
            .checked_mul(dtype.byte_size().max(8))
            .filter(|&bytes| bytes <= isize::MAX as usize)
    };
    bytes().ok_or_else(|| format!(
        "absent output dtype {dtype:?} shape {shape:?} cannot represent padded scratch storage; provide a fixed-width dtype and reduce output dimensions"
    ))
}

// ──────────────────────────────────────────────────────────────────────────────
// Multi-node subgraph routing
// ──────────────────────────────────────────────────────────────────────────────

/// Where a node's i-th input tensor comes from in a fused multi-node subgraph.
#[derive(Clone, Debug)]
pub enum NodeInputSource {
    /// Take from ORT's kernel-context input at this index.
    Ort(usize),
    /// Borrow immutable storage uploaded once at Compile.
    Weight(usize),
    /// Take from an intermediate buffer written by an earlier node.
    Buffer(usize),
    /// Borrow an ORT output already written by an earlier node.
    OrtOutput(usize),
    /// The input is absent (omitted optional). Must not be read by the kernel.
    Absent,
}

/// Where a node's i-th output tensor goes in a fused multi-node subgraph.
#[derive(Clone, Debug)]
pub enum NodeOutputSink {
    /// Write to ORT's kernel-context output at this index.
    Ort(usize),
    /// Write to an intermediate buffer for a later node.
    Buffer(usize),
    /// The output is absent (omitted optional). Scratch-allocated at compute
    /// time; does not consume an intermediate buffer slot.
    Absent,
}

/// Routing table for a fused multi-node subgraph.
///
/// `input_sources[node_idx]` and `output_sinks[node_idx]` are indexed by
/// the kernel's input/output slot, in the same order as `CompiledKernelEntry`.
#[derive(Clone, Debug)]
pub struct SubgraphRouting {
    pub input_sources: Vec<Vec<NodeInputSource>>,
    pub output_sinks: Vec<Vec<NodeOutputSink>>,
    pub num_intermediate_buffers: usize,
}

impl SubgraphRouting {
    /// Select the ordinary one-kernel executor only when it can publish outputs
    /// in ORT boundary order. Input order comes from the boundary map, never
    /// from first occurrence in the kernel's operands. Computed once at Compile.
    pub(crate) fn single_kernel_input_slots(&self) -> Option<Vec<Option<usize>>> {
        if self.input_sources.len() != 1
            || self.output_sinks.len() != 1
            || self.num_intermediate_buffers != 0
        {
            return None;
        }
        let mut next_output = 0;
        for sink in &self.output_sinks[0] {
            match sink {
                NodeOutputSink::Ort(index) if *index == next_output => next_output += 1,
                NodeOutputSink::Absent => {}
                _ => return None,
            }
        }
        self.input_sources[0]
            .iter()
            .map(|source| match source {
                NodeInputSource::Ort(index) => Some(Some(*index)),
                NodeInputSource::Absent => Some(None),
                _ => None,
            })
            .collect()
    }
}

/// Only output descriptors are retained; ORT owns each payload through Compute.
/// Dense slots are resolved once by set_routing, outside the inference hot path.
struct PublishedOrtOutputs<'a> {
    slots: &'a std::collections::HashMap<usize, usize>,
    values: Vec<Option<crate::kernel_ctx::OwnedOutput>>,
}
impl<'a> PublishedOrtOutputs<'a> {
    fn new(slots: &'a std::collections::HashMap<usize, usize>) -> Self {
        Self {
            slots,
            values: (0..slots.len()).map(|_| None).collect(),
        }
    }
    fn view(&self, index: usize) -> Result<TensorView<'_>, String> {
        let value = self.slots.get(&index).and_then(|&slot| self.values.get(slot)).and_then(Option::as_ref)
            .ok_or_else(|| format!("Compute: routed ORT output {index} has not been written; repair the subgraph's topological routing"))?;
        Ok(value.view())
    }
    fn publish(
        &mut self,
        sinks: &[NodeOutputSink],
        outputs: &mut Vec<crate::kernel_ctx::OwnedOutput>,
    ) -> Result<(), String> {
        if self.slots.is_empty() {
            outputs.clear();
            return Ok(());
        }
        let mut indices = sinks.iter().filter_map(|sink| match sink {
            NodeOutputSink::Ort(index) => Some(*index),
            _ => None,
        });
        for output in outputs.drain(..) {
            let index = indices
                .next()
                .ok_or("Compute: ORT output descriptors exceed routed output slots")?;
            let Some(&slot) = self.slots.get(&index) else {
                continue;
            };
            if self.values[slot].is_some() {
                return Err(format!(
                    "Compute: routed ORT output {index} was published twice; use one producer per subgraph output"
                ));
            }
            self.values[slot] = Some(output);
        }
        if indices.next().is_some() {
            return Err("Compute: routed ORT output slots exceed written descriptors".into());
        }
        Ok(())
    }
}

/// Heap-allocated compute info whose raw pointer is returned as
/// `OrtNodeComputeInfo*`.
///
/// The first field is the `OrtNodeComputeInfo` vtable.
#[repr(C)]
pub struct ExportedComputeInfo {
    pub vtable: ort::OrtNodeComputeInfo,
    pub(crate) device_recording: bool,
    /// The compiled kernel entries for this subgraph (in topological order).
    pub entries: Vec<CompiledKernelEntry>,
    pub(crate) semantic_state: crate::semantic_state::Inventory,
    /// Kernels are Send, not Sync. Independent states of the same compiled info
    /// must serialize host execution as well as retaining disjoint workspaces.
    execution: Mutex<()>,
    /// Captured while the origin is available; no provider lock in Compute.
    workspace_context: WorkspaceContextReader,
    /// Optional routing table for multi-node fused subgraphs.
    routing: Option<SubgraphRouting>,
    routed_output_slots: std::collections::HashMap<usize, usize>,
    // Buffer slots retired after each routed node, indexed by prefix offsets.
    routed_retirements: (Vec<usize>, Vec<usize>),
    pub(crate) weights: crate::weights::BoundWeights,
    /// One [`WorkspacePlanCache`] per entry in `entries`, same index. Built in
    /// [`ExportedComputeInfo::new`] so it is always exactly as long as
    /// `entries`.
    workspace_plans: Vec<WorkspacePlanCache>,
    /// Device staging context (#982). `Some` only for a device EP: it lets
    /// `Compute` upload a host-resident boundary input into device scratch
    /// before launching a device kernel, on an interspersed CPU→device
    /// partition where ORT never inserts the host→device copy. `None` for the
    /// CPU EP (and any host EP), which uses its inputs verbatim exactly as
    /// before.
    device_staging: Option<DeviceStaging>,
    /// Whether ORT places this EP's tensors in **host-accessible** memory.
    ///
    /// This is the same `DeviceSupport::host_accessible` the plugin factory
    /// keys allocator registration on (`factory.rs`, `CreateAllocator`): when
    /// it is true ORT hands out its own default host allocator, so every
    /// `OrtValue` this EP sees is host-resident and a routed subgraph's
    /// intermediates belong in host buffers. That lets `Compute` skip the
    /// per-input `OrtMemoryInfo` scan entirely.
    ///
    /// Deliberately **defaults to `false`** — the conservative answer. A
    /// caller that never sets it gets the full scan, i.e. the historical
    /// behaviour, so a device EP cannot be mis-served by a forgotten setter.
    /// Note this must *not* be inferred from `device_staging`: that is set
    /// from `host_to_device_copier()`, which defaults to `None` and which a
    /// device EP may legitimately decline (see `provider.rs`), so a device EP
    /// can have `device_staging == None` and device-resident inputs.
    host_accessible: bool,
    /// Whether ORT's intra-op pool has ever been seen running our elementwise
    /// chunks, and when to ask again if not.
    ///
    /// Lives here, rather than in a process-global, because a process may hold
    /// one session at `intra_op = 1` and another at `intra_op = 16`, and the
    /// right answer -- whether to borrow ORT's threads or use our own -- is
    /// the opposite for each. See `nxrt_ep_api::host_parallel`.
    host_pool_probe: std::sync::atomic::AtomicU32,
    /// Drop after kernels and other compute-owned resources. Production compile
    /// always retains the original provider; standalone synthetic kernels may
    /// omit it and cannot request provider-owned persistent workspace.
    provider: Option<crate::ep::EpHandle>,
    pub(crate) workspace_execution: Option<crate::workspace::OrderedWorkspace>,
    /// Per-ORT-input-slot flag indicating session-lifetime constant initializers
    /// (`ValueInfo_IsConstantInitializer == true`) whose metadata and certified
    /// mapped-source descriptors may be cached across `Compute` calls once the
    /// live `OrtValue*` pointer matches.
    constant_input_slots: Vec<bool>,
    /// Whether this subgraph's arity exceeds [`SCRATCH_MAX_CAPACITY`], in which
    /// case `ComputeState` retains reusable scratch buffers for the session
    /// lifetime rather than allocating and dropping them on every `Compute`.
    uses_state_scratch: bool,
}

const _: () = assert!(std::mem::offset_of!(ExportedComputeInfo, vtable) == 0);

/// Everything `Compute` needs to stage host-resident boundary inputs onto the
/// EP's device (#982): a synchronous uploader and a reconstructed device
/// `OrtMemoryInfo` used as a fallback allocation target when no device-resident
/// `OrtValue` is otherwise visible in the call.
struct DeviceStaging {
    copier: Arc<dyn HostToDeviceCopier>,
    /// Reconstructed device memory info, matching the one the plugin factory
    /// registered the device allocator against. Used only when neither an
    /// input nor an output of the node yields a device `OrtMemoryInfo`.
    recon_mem_info: Option<ReconstructedMemInfo>,
}

/// Owns an `OrtMemoryInfo` rebuilt via `CreateMemoryInfo_V2`, released on drop.
struct ReconstructedMemInfo {
    ptr: *const ort::OrtMemoryInfo,
    /// Whether `ptr` denotes device memory, recorded from the `device_type` it
    /// was built with rather than asked of ORT afterwards.
    ///
    /// `mem_info_is_device` is exactly `device_type != CPU`, and this memory
    /// info was created by passing `device_type` straight to
    /// `CreateMemoryInfo_V2`, so the two agree by construction. Every EP that
    /// supplies a host-to-device copier today is non-CPU, which would make a
    /// hardcoded `true` correct — but nothing in `HostToDeviceCopier` requires
    /// that, and a CPU-typed EP that grew a copier would then be handed host
    /// memory as a device scratch target. Deriving it costs nothing and cannot
    /// drift.
    is_device: bool,
}

// SAFETY: the pointer is read-only after construction and released only on drop.
unsafe impl Send for ReconstructedMemInfo {}
unsafe impl Sync for ReconstructedMemInfo {}

impl Drop for ReconstructedMemInfo {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let api = crate::status::host_api();
        if api.is_null() {
            return;
        }
        if let Some(release) = unsafe { (*api).ReleaseMemoryInfo } {
            crate::dispatch_probe::ort_call();
            unsafe { release(self.ptr.cast_mut()) };
        }
    }
}

/// Certified mapped-source entry cached for one constant-initializer input slot.
#[derive(Clone, Copy)]
struct CachedMappedSlot {
    ort_value: usize,
    data_ptr: usize,
    byte_size: usize,
    info: nxrt_ep_api::abi::resources::CertifiedMappedSourceInfo,
}

#[derive(Default)]
struct MappedSourceCache {
    slots: Vec<Option<CachedMappedSlot>>,
    /// One representative `(slot, ort_value, info)` per distinct shard identity.
    /// Verifying these representatives against the current `Compute` context
    /// proves every cached shard mapping remains certified in the active
    /// `ExecutionResources` without querying all ~731 weight slots per token.
    representatives: Vec<(
        usize,
        usize,
        nxrt_ep_api::abi::resources::CertifiedMappedSourceInfo,
    )>,
}

impl MappedSourceCache {
    fn clear(&mut self) {
        self.slots.clear();
        self.representatives.clear();
    }
}

/// Reusable scratch buffers owned by a wide-arity `ComputeState` (freed when
/// the session drops) so wide whole-graph partitions avoid per-token heap churn
/// without relaxing thread-local `RUN_SCRATCH`'s `SCRATCH_MAX_CAPACITY`.
#[derive(Default)]
struct WideScratch {
    inputs: Vec<crate::kernel_ctx::OwnedInput>,
    owned: Vec<crate::kernel_ctx::OwnedOutput>,
    slots: Vec<SlotKind>,
    shapes: Vec<crate::dim_vec::DimVec<usize>>,
    kernel_inputs: Vec<TensorView<'static>>,
    output_views: Vec<TensorMut<'static>>,
}

impl WideScratch {
    fn clear(&mut self) {
        self.inputs.clear();
        self.owned.clear();
        self.slots.clear();
        self.shapes.clear();
        self.kernel_inputs.clear();
        self.output_views.clear();
    }
}

// SAFETY: `WideScratch` is always cleared by `WideScratchGuard::drop` before
// leaving `compute_execute`, so parked vectors are empty and hold no borrowed
// pointers across calls.
unsafe impl Send for WideScratch {}

struct WideScratchGuard<'a> {
    scratch: &'a mut WideScratch,
}

impl Drop for WideScratchGuard<'_> {
    fn drop(&mut self) {
        self.scratch.clear();
    }
}

#[derive(Default)]
struct ComputeStateCache {
    constant_inputs: Vec<Option<CachedConstantInput>>,
    mapped_sources: MappedSourceCache,
    wide_scratch: WideScratch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecurrentFfnBacking {
    Input(usize),
    Weight(usize),
    Routed(usize),
    Output(usize),
    Loan(usize),
}

fn bind_recurrent_ffn_range(
    ranges: &mut Vec<(RecurrentFfnBacking, std::ops::Range<usize>)>,
    kind: RecurrentFfnBacking,
    start: usize,
    len: usize,
) -> Result<(), String> {
    // The existing empty K=1 history view has no accessible bytes.
    if len == 0 {
        return Ok(());
    }
    let end = start
        .checked_add(len)
        .filter(|_| start != 0)
        .ok_or_else(|| {
            format!("Compute: recurrent/FFN {kind:?} has an unaddressable {len}-byte range")
        })?;
    for (prior, range) in ranges.iter() {
        if *prior == kind {
            return if range.start == start && range.end == end {
                Ok(())
            } else {
                Err(format!(
                    "Compute: recurrent/FFN {kind:?} changed while recording"
                ))
            };
        }
        if start < range.end && range.start < end {
            return Err(format!(
                "Compute: recurrent/FFN {kind:?} overlaps live {prior:?}"
            ));
        }
    }
    ranges.push((kind, start..end));
    Ok(())
}

struct ComputeStateInner {
    workspace: crate::workspace::WorkspaceLane,
    cache: ComputeStateCache,
    device_recording: Option<Box<dyn nxrt_ep_api::device_recording::DeviceRecording>>,
}

/// Per-session state created by `CreateState`.
struct ComputeState {
    inner: Mutex<ComputeStateInner>,
}

/// Reuse an empty `Vec` allocation across lifetime-parameterized view types of
/// identical layout (`TensorView<'a>` ↔ `TensorView<'static>`, `TensorMut`).
fn reuse_empty_vec<T, U>(mut vec: Vec<T>) -> Vec<U> {
    const {
        assert!(std::mem::size_of::<T>() == std::mem::size_of::<U>());
        assert!(std::mem::align_of::<T>() == std::mem::align_of::<U>());
    }
    vec.clear();
    vec.into_iter().map(|_| unreachable!()).collect()
}

/// Attach certified immutable mapped sources to `kernel_inputs`, using the
/// shard-verified cache ONLY for host-certified fixed initializer slots
/// (`ConstantSlotCache::Fixed`, whose `ExternalMmap` provenance is baked into
/// `HostFixedInput` and cannot be stripped or replaced by a caller).
fn attach_mapped_inputs<'a>(
    sources: nxrt_ep_api::abi::resources::ComputeInputSources<'a>,
    mapped_slots: &[usize],
    ort_slot_for_position: impl Fn(usize) -> Option<usize>,
    constant_cache: &[Option<CachedConstantInput>],
    mapped_cache: &mut MappedSourceCache,
    kernel_inputs: &mut [TensorView<'a>],
) -> Result<(), String> {
    if !sources.has_resources().map_err(|e| e.to_string())? {
        return Ok(());
    }
    if !mapped_cache.representatives.is_empty() {
        let mut all_valid = true;
        for &(rep_slot, rep_ort_value, rep_info) in &mapped_cache.representatives {
            let fixed_matches = constant_cache
                .get(rep_slot)
                .and_then(|entry| entry.as_ref())
                .is_some_and(|entry| entry.ort_value == rep_ort_value);
            if !fixed_matches
                || sources
                    .query_slot_info(rep_slot)
                    .map_err(|e| e.to_string())?
                    != Some(rep_info)
            {
                all_valid = false;
                break;
            }
        }
        if !all_valid {
            mapped_cache.clear();
        }
    }
    for &position in mapped_slots {
        let Some(slot) = ort_slot_for_position(position) else {
            continue;
        };
        let fixed_ort_value = constant_cache
            .get(slot)
            .and_then(|entry| entry.as_ref())
            .map(|entry| entry.ort_value);
        let input = kernel_inputs[position];
        if let Some(ort_value) = fixed_ort_value
            && let Some(Some(cached)) = mapped_cache.slots.get(slot)
            && cached.ort_value == ort_value
            && cached.data_ptr == input.data.0 as usize
            && cached.byte_size == input.byte_size()
        {
            // SAFETY: `slot` is a host-certified `Fixed` input whose
            // `ExternalMmapRegion` and backing pointer are immutable for this
            // compiled plan, and `mapped_cache.representatives` verified this
            // shard's certification in `sources` for this live `Compute` call.
            kernel_inputs[position] = unsafe { sources.attach_certified(slot, cached.info, input) }
                .map_err(|e| e.to_string())?;
            continue;
        }
        match sources.query_slot_info(slot).map_err(|e| e.to_string())? {
            Some(info) => {
                // SAFETY: `info` was just certified by `sources.query_slot_info(slot)`.
                kernel_inputs[position] = unsafe { sources.attach_certified(slot, info, input) }
                    .map_err(|e| e.to_string())?;
                if let Some(ort_value) = fixed_ort_value {
                    if mapped_cache.slots.len() <= slot {
                        mapped_cache.slots.resize(slot + 1, None);
                    }
                    mapped_cache.slots[slot] = Some(CachedMappedSlot {
                        ort_value,
                        data_ptr: input.data.0 as usize,
                        byte_size: input.byte_size(),
                        info,
                    });
                    if !mapped_cache
                        .representatives
                        .iter()
                        .any(|(_, _, rep)| rep.identity() == info.identity())
                    {
                        mapped_cache.representatives.push((slot, ort_value, info));
                    }
                }
            }
            None => {
                if fixed_ort_value.is_some() && slot < mapped_cache.slots.len() {
                    mapped_cache.slots[slot] = None;
                }
            }
        }
    }
    Ok(())
}

/// Native extension callback for plugins using this adapter.
///
/// # Safety
/// A non-null `info` must satisfy [`ExportedComputeInfo::from_callback`].
#[doc(hidden)]
pub unsafe extern "C" fn ordered_device_compute(
    info: *const ort::OrtNodeComputeInfo,
    native_stream: usize,
) -> u8 {
    std::panic::catch_unwind(|| {
        let Some(stream) = std::num::NonZeroUsize::new(native_stream) else {
            return 0;
        };
        // SAFETY: the extension caller supplies a live ComputeInfo from this image.
        let Some(info) = (unsafe { ExportedComputeInfo::from_callback(info) }) else {
            return 0;
        };
        // Kernels are Send, not Sync. Decline concurrent inspection and
        // reentrant admission while Compute owns this compiled instance.
        let Ok(_execution) = info.execution.try_lock() else {
            return 0;
        };
        u8::from(info.orders_device_dispatch_on(stream))
    })
    .unwrap_or(0)
}

mod export;

/// CreateState: allocate per-session compute state.
unsafe extern "C" fn compute_create_state(
    info: *mut ort::OrtNodeComputeInfo,
    _compute_context: *mut ort::OrtNodeComputeContext,
    out_state: *mut *mut c_void,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out_state.is_null() {
            return fail_status("CreateState: out_state is null");
        }
        if info.is_null() {
            unsafe {
                *out_state = std::ptr::null_mut();
            }
            return fail_status(
                "CreateState: compute info is null; use the callback from a compiled node compute info",
            );
        }
        // SAFETY: ORT passes the compute info that owns this callback.
        let exported = unsafe { &*info.cast::<ExportedComputeInfo>() };
        let state = Box::new(ComputeState {
            inner: Mutex::new(ComputeStateInner {
                workspace: crate::workspace::WorkspaceLane::new(
                    exported.provider.clone(),
                    exported.workspace_execution.clone(),
                ),
                cache: ComputeStateCache::default(),
                device_recording: None,
            }),
        });
        unsafe { *out_state = Box::into_raw(state).cast::<c_void>() };
        ok_status()
    }));
    result.unwrap_or_else(|_| fail_status("CreateState: internal panic"))
}

mod placement;
pub(crate) use placement::*;

/// Cumulative count of workspace placement resolutions (see
/// [`WORKSPACE_PLACEMENT_QUERIES`]).
pub fn workspace_placement_queries() -> usize {
    WORKSPACE_PLACEMENT_QUERIES.load(Ordering::Relaxed)
}

/// Reset the workspace placement counter. For tests and diagnostics only.
pub fn reset_workspace_placement_queries() {
    WORKSPACE_PLACEMENT_QUERIES.store(0, Ordering::Relaxed);
}

/// Cumulative count of node kernels **this EP actually executed** inside a
/// `Run`, across every compiled subgraph.
///
/// Distinct from [`crate::ep::compiled_node_count`], and the distinction is the
/// point. That counter is an *assignment* signal: it says ORT gave this EP the
/// node at session-build time. This one is an *execution* signal: it says our
/// kernel ran for that node during `Run`. Only the pair is a proof that
/// selecting this EP kept the work here — a node can be assigned to us and
/// still not be the thing that produced the output (a partition that never
/// runs, an ORT-side constant fold, or a future short-circuit), and nothing in
/// an output comparison against ORT can tell those apart, because agreeing
/// with ORT is exactly what a correct kernel does.
///
/// Deliberately not `cfg(test)`-gated, for the same reason as
/// [`WORKSPACE_PLACEMENT_QUERIES`]: the only way to observe it is a real ORT
/// `Run` against the shipped cdylib, which is compiled without `cfg(test)`.
/// Cost is one relaxed increment per node per `Run` — unmeasurable next to a
/// kernel dispatch, and it is the counter the no-defer rule is checked with.
static EXECUTED_NODE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Number of node kernels this EP has executed since process start (see
/// [`EXECUTED_NODE_COUNT`]).
pub fn executed_node_count() -> usize {
    EXECUTED_NODE_COUNT.load(Ordering::Relaxed)
}

/// Reset the executed-node counter. For tests and diagnostics only.
pub fn reset_executed_node_count() {
    EXECUTED_NODE_COUNT.store(0, Ordering::Relaxed);
}

/// Emit one staging-trace line, formatting the arguments only when the trace is
/// on.
///
/// The gate has to come first: the bare `staging_log(&format!(..))` spelling
/// builds and drops a `String` on every call whether or not anyone is
/// listening, and one of these sites is on the per-`Run` dispatch path.
macro_rules! staging_log {
    ($($arg:tt)*) => {
        if staging_trace_enabled() {
            staging_log(&format!($($arg)*));
        }
    };
}

mod staging;
use staging::*;

mod scratch;
use scratch::*;

mod execution;
use execution::compute_execute;

fn output_failure_status(
    error: OutputAllocationError,
    input_rejected: &mut bool,
) -> ort::OrtStatusPtr {
    if error.invalid_argument {
        *input_rejected = true;
        crate::status::invalid_arg_status(&format!("Compute: {error}"))
    } else {
        fail_status(&format!("Compute: {error}"))
    }
}

#[cfg(test)]
static KERNEL_SIZED_MATERIALIZATION_COPIES: AtomicUsize = AtomicUsize::new(0);

/// ReleaseState: drop per-session compute state.
///
/// Returns `void` — there is no status channel to surface an error. A panic
/// in the drop path (or any future `ComputeState` extension) must not unwind
/// across the `extern "C"` boundary (undefined behaviour); we catch it here and
/// swallow it, matching the guard pattern in `compute_create_state` and
/// `compute_execute`. This fixes NEW-1 from the EP plugin security audit.
unsafe extern "C" fn compute_release_state(
    _info: *mut ort::OrtNodeComputeInfo,
    state: *mut c_void,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !state.is_null() {
            unsafe { drop(Box::from_raw(state.cast::<ComputeState>())) };
        }
    }));
    // Panic swallowed: no status channel exists for ReleaseState.
}

mod kernel_outputs;
use kernel_outputs::*;
