//! The [`ExecutionProvider`] trait and its supporting types.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::epcontext::EpContext;
use crate::error::{EpError, Result};
use crate::kernel::{Kernel, KernelMatch};
use crate::weight::ExecutionProviderCapabilities;
use nxrt_ir::{
    DataType, DeviceId, DeviceType, Graph, GraphView, Node, NodeId, NodeIndex, Shape, TensorLayout,
    ValueId,
};
use nxrt_memory_api::{AllocationIdentity, MemoryRole, OwningAllocation, ProviderContextIdentity};
use nxrt_memory_governor::ManagedAllocation;

/// Immutable dense CPU initializers borrowed only for the current partition
/// callback. Keys are source value IDs. The graph supplies shape and dtype.
/// An absent entry gives no permission to freeze an input or default.
pub type PartitionWeights<'a> = std::collections::HashMap<ValueId, &'a [u8]>;

/// Index of an EP within an [`crate::registry::EpRegistry`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct EpId(pub u32);

mod artifacts;
pub use artifacts::*;

/// Tie-break policy for [`ExecutionProvider::device_argmax`] when two or more
/// logits share the maximum value.
///
/// The default ([`ArgmaxTieBreak::LowestIndex`]) matches the canonical ONNX
/// `ArgMax` operator (`select_last_index=false`) and the host greedy references
/// `sample_greedy` / `argmax_logits_tensor` ("ties keep the lowest token id"),
/// which is the base-decode / ORT byte-identity contract.
/// [`ArgmaxTieBreak::HighestIndex`] instead keeps the highest token id on ties,
/// matching Rust's `Iterator::max_by` (returns the LAST maximal element) as used
/// by the engine/reference greedy `max_by` probes, and ONNX `ArgMax` with
/// `select_last_index=true`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ArgmaxTieBreak {
    /// Ties resolve to the lowest token id (first maximal element).
    #[default]
    LowestIndex,
    /// Ties resolve to the highest token id (last maximal element).
    HighestIndex,
}

impl ArgmaxTieBreak {
    /// Whether ties select the LAST (highest-index) maximal element.
    #[must_use]
    pub fn select_last_index(self) -> bool {
        matches!(self, ArgmaxTieBreak::HighestIndex)
    }
}

mod capture;
pub use capture::*;

/// Opaque, namespaced configuration passed to [`ExecutionProvider::initialize`].
#[derive(Clone, Debug, Default)]
pub struct EpConfig {
    /// Namespaced key/value options (e.g. `"cuda.arena_extend_strategy"`).
    pub options: std::collections::HashMap<String, String>,
}

mod buffers;
pub use buffers::*;

/// Executor workspace retaining the provider's physical backing owner.
///
/// Managed providers carry charges and release settlement inside `DeviceBuffer`.
/// There is no separate workspace lease or second accounting authority. A raw
/// allocator remains explicitly ungoverned unless its provider supplies ownership.
#[derive(Debug)]
pub struct WorkspaceAllocation {
    buffer: DeviceBuffer,
}

impl WorkspaceAllocation {
    pub fn new(buffer: DeviceBuffer) -> Self {
        Self { buffer }
    }

    pub fn buffer(&self) -> &DeviceBuffer {
        &self.buffer
    }

    pub fn buffer_mut(&mut self) -> &mut DeviceBuffer {
        &mut self.buffer
    }

    /// Produce a real allocation pin for a capture boundary. Raw or borrowed
    /// backing has no binding-issued ownership proof and returns `None`.
    pub fn device_graph_resource(&self) -> Result<Option<crate::DeviceGraphResource>> {
        self.buffer
            .bound_owner()
            .map(crate::DeviceGraphResource::for_workspace)
            .transpose()
    }

    pub fn into_buffer(self) -> DeviceBuffer {
        self.buffer
    }
}

impl std::ops::Deref for WorkspaceAllocation {
    type Target = DeviceBuffer;

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

impl std::ops::DerefMut for WorkspaceAllocation {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.buffer
    }
}

// SAFETY: `DeviceBuffer` is an owning *handle* — it stores only a base address
// plus metadata and exposes no safe way to read or write the pointed-to memory
// (all access goes through `as_ptr`/`as_mut_ptr`, which are safe to *call* but
// `unsafe` to *use*). Moving the handle to another thread transfers ownership of
// the address; this is sound for every allocator we target — host `malloc`,
// CUDA device pointers, and MLX unified memory are all address-portable and not
// thread-affine at the pointer level. Any data race on the *contents* is
// prevented one layer up by `&`/`&mut` aliasing on `TensorView`/`TensorMut` and
// by the scheduler, not by this type. If a future EP wires a genuinely
// thread-affine allocator, it must wrap the handle in a non-`Send` owner rather
// than weaken this invariant (this is flagged for a dedicated review when
// ep-cpu lands real memory).
unsafe impl Send for DeviceBuffer {}
// SAFETY: `&DeviceBuffer` grants no interior mutability — it can only produce a
// `*const` via `as_ptr` (a plain address copy) and read `Copy` metadata, so
// concurrent shared reads of the handle are race-free. Writing requires
// `as_mut_ptr`, which needs `&mut self`; obtaining a writable pointer therefore
// cannot happen through a shared reference in safe code. As with `Send`,
// mutating the underlying memory is gated behind `unsafe` pointer use whose
// synchronization is the caller's responsibility.
unsafe impl Sync for DeviceBuffer {}

/// A synchronization fence returned by async operations.
///
/// The `id` is an opaque, EP-private handle to a completion event recorded on a
/// transfer stream by [`ExecutionProvider::copy_async`]. Await it by passing the
/// fence back to [`ExecutionProvider::wait_fence`], which makes the EP's compute
/// stream wait on the recorded event so a later kernel never reads bytes the
/// asynchronous copy is still transferring.
///
/// The id `0` is reserved for an **already-signalled** fence: a fully
/// synchronous copy (e.g. the CPU EP, or a zero-byte transfer) needs no wait, so
/// [`Fence::default`] / [`Fence::signalled`] returns id `0` and
/// [`ExecutionProvider::wait_fence`] treats it as a no-op.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Fence {
    pub id: u64,
}

impl Fence {
    /// A fence that is already complete; awaiting it is a no-op.
    pub fn signalled() -> Self {
        Self { id: 0 }
    }

    /// Wrap an EP-private completion-event handle.
    pub fn new(id: u64) -> Self {
        Self { id }
    }

    /// Whether this fence is already complete (needs no wait).
    pub fn is_signalled(&self) -> bool {
        self.id == 0
    }
}

/// Order a transfer between the last use of the endpoints on the compute queue
/// and their next use there. Both waits enqueue dependencies. Neither proves
/// that the host may release the backing allocations.
///
/// # Safety
/// The caller must have matched the invocation to this EP's compute queue and
/// excluded capture. Keep both allocations alive and free of conflicting access
/// until the queues complete, including after a partially submitted failure.
pub unsafe fn enqueue_fenced_copy(
    ep: &dyn ExecutionProvider,
    src: &DeviceBuffer,
    dst: &mut DeviceBuffer,
    size: usize,
) -> Result<()> {
    let prior = ep.record_compute_fence()?;
    if !prior.is_signalled() {
        ep.copy_wait_fence(&prior)?;
    }
    let copied = ep.copy_async(src, dst, size)?;
    if !copied.is_signalled() {
        ep.wait_fence(&copied)?;
    }
    Ok(())
}

/// Resolved-shape facts needed by an EP's structural capture-region policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureRegionShapeStatus {
    /// Every present node input has a concrete shape before capture.
    pub inputs_resolved: bool,
    /// Every node output has a concrete shape before capture.
    pub outputs_resolved: bool,
}

/// Structural reason an EP excludes a node from a device-graph capture region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructuralCaptureDecline {
    /// Host-driven control-flow or sequence semantics.
    HostControlFlowOrSequence,
    /// A data-dependent output shape was unresolved before capture.
    UnresolvedOutputShape,
    /// A data-dependent input shape was unresolved before capture.
    UnresolvedInputShape,
}

impl StructuralCaptureDecline {
    /// Stable diagnostic text matching the executor's original capture audit.
    pub const fn reason(self) -> &'static str {
        match self {
            Self::HostControlFlowOrSequence => {
                "control-flow and sequence nodes are not device-graph capturable"
            }
            Self::UnresolvedOutputShape => {
                "data-dependent output shape was unresolved before capture"
            }
            Self::UnresolvedInputShape => {
                "data-dependent input shape was unresolved before capture"
            }
        }
    }
}

/// Uploads host bytes into a raw device address for a device EP.
///
/// This is the narrow capability the plugin's fused-subgraph executor needs to
/// stage a host-resident boundary input into device memory when ORT runs an
/// interspersed CPU→device partition and never inserts the host→device copy
/// itself (issue #982). It is deliberately smaller than the full
/// [`ExecutionProvider`] surface — a device address and a length — so it can be
/// captured once at compile time and stored on the executor without holding an
/// EP reference (which would change EP teardown semantics).
///
/// Implementations must perform a **synchronous** upload: on return the bytes
/// are resident at `dst`, so the caller may launch a kernel that reads them.
pub trait HostToDeviceCopier: Send + Sync {
    /// Copy `src` host bytes into device destination `dst`.
    ///
    /// # Safety
    ///
    /// `dst` must point to a live device allocation, on this copier's device,
    /// of at least `src.len()` bytes.
    unsafe fn copy_host_to_device(&self, src: &[u8], dst: *mut c_void) -> Result<()>;
}

mod regions;
pub use regions::*;

/// Source-attributed device allocations made outside an EP's allocator seam.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RawDeviceAllocationSiteStats {
    pub file: &'static str,
    pub line: u32,
    pub requests: u64,
    pub requested_bytes: u64,
    pub driver_allocations: u64,
    pub driver_bytes: u64,
    pub pool_hits: u64,
    pub pool_hit_bytes: u64,
}

/// An owned device allocation for one dense tensor.
///
/// # Safety
/// The allocation must be exclusive, initialized or GPU-writable as appropriate,
/// on the selected executor's device, and valid at the returned address for
/// `byte_len` bytes for the entire lifetime of its owner. The address cannot
/// change when the owner moves.
pub unsafe trait ExternalDeviceAllocation {
    fn address(&self) -> NonNull<c_void>;
    fn byte_len(&self) -> usize;

    /// Opt into borrowing this allocation as dense Host memory. Returning
    /// true guarantees direct CPU access with the requested read or write
    /// rights for the lifetime of the loan. It grants no Device import rights.
    fn is_host_accessible(&self) -> bool {
        false
    }
}

/// An optional source of dense shared backing for synchronous Host regions.
///
/// # Safety
/// Every successful allocation must be independent and directly readable
/// and writable by the CPU and both participating providers. Its address
/// and extent must stay valid through drop. Release must be synchronous.
/// The allocation must not issue a second charge against the Host domain.
pub unsafe trait SharedHostAllocator: Send + Sync {
    fn supports_dtype(&self, dtype: DataType) -> bool;

    fn allocate(
        &self,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<Box<dyn ExternalDeviceAllocation + Send + Sync>>;
}

/// Immutable, provider-owned device allocation prepared from graph-constant
/// bytes before a kernel's first launch.
///
/// The allocation exposes only a read-only pointer plus the identities a
/// kernel needs to reject cross-provider/runtime substitution. It cannot be
/// converted back into a mutable [`DeviceBuffer`].
pub trait SealedDeviceAllocation: Send + Sync {
    fn ptr(&self) -> crate::DevicePtr;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn device(&self) -> DeviceId;
    fn provider_context(&self) -> ProviderContextIdentity;
    fn allocation_identity(&self) -> AllocationIdentity;
    fn runtime_identity(&self) -> usize;
}

/// Exact funding domain for every ordinary Host buffer produced by an EP.
/// This proves buffer funding only, not complete session/worker ownership.
#[derive(Clone, Debug)]
pub struct HostPayloadFunding {
    authority: nxrt_memory_governor::MemoryAuthorityId,
    manager: nxrt_memory_governor::AllocationRegistry,
}
impl HostPayloadFunding {
    /// Providers must supply the authority and manager retained by their actual
    /// ordinary-buffer owner, rather than a separately configured budget.
    pub fn new(
        authority: nxrt_memory_governor::MemoryAuthorityId,
        manager: nxrt_memory_governor::AllocationRegistry,
    ) -> Self {
        Self { authority, manager }
    }
    /// Both identities must match; either alone is insufficient funding proof.
    pub fn matches(
        &self,
        authority: nxrt_memory_governor::MemoryAuthorityId,
        manager: &nxrt_memory_governor::AllocationRegistry,
    ) -> bool {
        self.authority == authority && self.manager.is_same_instance(manager)
    }
}

/// Ephemeral attestation from an explicit synchronous Host workspace service.
/// It carries no ownership or quota and should be obtained for each dispatch.
pub struct HostWorkspaceExecutionProof {
    _private: (),
}

/// Explicit capability for completed synchronous Host execution. Device/ordered
/// providers must not advertise this service merely because pointers are host
/// accessible. Tight replacement is cold: it physically retires old backing rather
/// than recycling it, then obtains exact demand. No capture synchronization or
/// new work may occur here. Preflight failures preserve the original owner;
/// failures after physical retirement leave None and retain funded errors.
pub trait SynchronousHostWorkspace: Send + Sync {
    /// Attempt a complete optional owner without pressure. The slot retains its
    /// mandatory backing on refusal, and contains the new owner on success.
    /// An error retiring old backing still retains the funded candidate in the
    /// slot. Capacity and alignment never decrease. Only call when no borrowed
    /// workspace view is live; a child cannot replace its parent's backing.
    fn try_upgrade(
        &self,
        current: &mut Option<WorkspaceAllocation>,
        preferred: u64,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<bool>;

    fn execution_proof(&self) -> HostWorkspaceExecutionProof {
        HostWorkspaceExecutionProof { _private: () }
    }

    fn replace_tight(
        &self,
        old: &mut Option<WorkspaceAllocation>,
        minimum: u64,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<WorkspaceAllocation>;
}

/// Caller-local, best-effort optional attempts for one physical owner epoch.
/// This owns no memory authority and never polls quota. Refused layouts suppress
/// identical or more demanding layouts until the owner changes or `reset` runs.
/// Smaller/incomparable layouts can still try. The nondominated frontier has at
/// most one entry per power-of-two alignment, not one entry per kernel/token.
/// Explicit preparation resets the epoch; unrelated capacity returns do not.
#[derive(Debug, Default)]
pub struct WorkspaceUpgradeAttempts {
    owner: Option<AllocationIdentity>,
    declined: Vec<crate::WorkspaceRequirement>,
}

impl WorkspaceUpgradeAttempts {
    pub fn reset(&mut self) {
        self.owner = None;
        self.declined.clear();
    }

    pub fn try_upgrade(
        &mut self,
        service: &dyn SynchronousHostWorkspace,
        current: &mut Option<WorkspaceAllocation>,
        preferred: crate::HostAdmissionRequirement,
    ) -> Result<bool> {
        let identity = current
            .as_ref()
            .and_then(|owner| owner.bound_owner())
            .map(|owner| owner.identity());
        if identity != self.owner {
            self.reset();
            self.owner = identity;
        }
        let requirement = preferred.requirement();
        if identity.is_some()
            && self
                .declined
                .iter()
                .any(|failed| Self::dominates(*failed, requirement))
        {
            return Ok(false);
        }
        let upgraded = service.try_upgrade(
            current,
            requirement.capacity.minimum(),
            requirement.alignment,
            requirement.role(),
        )?;
        if !upgraded && identity.is_some() {
            self.declined
                .retain(|failed| !Self::dominates(requirement, *failed));
            self.declined.push(requirement);
        }
        Ok(upgraded)
    }

    fn dominates(
        failed: crate::WorkspaceRequirement,
        requested: crate::WorkspaceRequirement,
    ) -> bool {
        failed.lifetime == requested.lifetime
            && failed.capacity.minimum() <= requested.capacity.minimum()
            && failed.alignment <= requested.alignment
    }
}

/// Consumers whose execution contract permits a materialized constant.
pub enum WeightFoldScope<'a> {
    /// The entire private candidate accepts precomputed weights.
    EntireCandidate,
    /// Query the provider's partitioner before and after tentative folding.
    /// An empty set declines the rewrite. Both queries use stable consumer IDs.
    Claimed(&'a dyn Fn(&Graph) -> std::collections::HashSet<NodeId>),
}

/// Bounded constant evaluation supplied to a provider during compilation.
pub type WeightFolder<'a> = dyn FnMut(WeightFoldScope<'_>) + 'a;

/// The core EP interface. Every backend crate implements this.
pub trait ExecutionProvider: Send + Sync {
    /// Optional in-process resident feedback. Ordinary tensor support or
    /// a synchronous region compiler does not imply private bank support.
    fn fixed_bundle_compiler(&self) -> Option<&dyn crate::state_region::FixedBundleCompiler> {
        None
    }

    /// Optional synchronous FP32 KV row compiler. Probe the declared access
    /// and every reader option before compilation. A region with no readers
    /// must acquire the append once and return no outputs. Decline it if
    /// the kernel requires attention. Claim only supported reader alignments.
    /// Clip to valid_keys independently of query_start, preserving physical
    /// mask strides. AttentionWindow::reader_range handles these rules.
    /// Tensor kernels and legacy plugin capabilities imply no such support.
    fn kv_row_compiler(
        &self,
    ) -> Option<&dyn crate::state_region::StateCompiler<nxrt_ir::state::KvRowRegion>> {
        None
    }

    /// Opt into fixed or dynamic batch-one KV chunks on a claimed region.
    /// The compiled kernel must consume head-major inputs. Each query
    /// has its own row count and mask over the complete observed version,
    /// independent of how many rows were appended.
    fn supports_kv_chunks(&self, _region: &nxrt_ir::state::KvRowRegion) -> bool {
        false
    }

    /// One signal path with a caller-selected cut for every raw history.
    fn conv_chain_compiler(
        &self,
    ) -> Option<&dyn crate::state_region::StateCompiler<nxrt_ir::state::ConvChainRegion>> {
        None
    }

    /// Synchronous FP32 causal convolution over borrowed raw history.
    fn conv_chunk_compiler(
        &self,
    ) -> Option<&dyn crate::state_region::StateCompiler<nxrt_ir::state::ConvRegion>> {
        None
    }

    /// Rewrite this private native candidate before kernel selection. The
    /// default preserves the source. The host always calls this with the
    /// provider's own private graph, even when optional optimization is
    /// disabled. Providers run their own passes here, respecting the source
    /// boundary. A provider converts whatever it needs in order to execute,
    /// here or privately inside its claim and compile methods, so the host
    /// never learns which operator versions it understands.
    /// `ctx` limits only optional rewrites such as fusion, folding and
    /// opportunistic upgrades, never a rewrite the provider requires. When
    /// `ctx.folding_only()` holds, optional work is limited to folding
    /// constants and removing dead nodes; when `ctx.required_only()` holds,
    /// no optional work is allowed. Report an unsatisfiable requirement with
    /// `OptimizerError::RequiredRewrite`; the host then rejects this candidate.
    /// A compiler that installs in-process regions must retain the exact
    /// prepared resource envelope, when present. Stateful regions require an
    /// executor scope and may not be reused under another scope.
    fn optimize_graph(
        &self,
        _graph: &mut Graph,
        _ctx: &nxrt_ir::graph_rewrite::PassContext,
        _execution_resources: Option<&Arc<crate::resources::ExecutionResources>>,
        _scope: GraphPreparationScope,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        Ok(())
    }

    /// Optionally lower proven boundary appends on the stabilized private
    /// Native graph before final coverage and kernel construction. The
    /// executor supplies its mask and state-flow analysis lazily. Only the
    /// returned append sites may change. Preserve their identities, source
    /// ports and logical extents. Kernel and layout admission belong to the
    /// provider. This grants no storage alias or write authority.
    ///
    /// Return true if any site changed. A provider with no such lowering
    /// pays no graph traversal cost, even if it registers an append kernel.
    fn lower_capacity_appends(
        &self,
        _graph: &mut Graph,
        _eligible: fn(&Graph) -> HashSet<NodeId>,
    ) -> bool {
        false
    }

    /// Validate metadata only for an external address on this provider's native stream.
    /// This does not acquire ownership or establish producer ordering.
    #[doc(hidden)]
    fn validate_external_device_range(
        &self,
        _stream: usize,
        _address: usize,
        _bytes: usize,
    ) -> Result<()> {
        Err(crate::EpError::KernelFailed(
            "provider does not validate external device ranges; use provider-owned storage".into(),
        ))
    }

    /// Cold query forwarded to the factory selected for this graph/node.
    /// Geometry alone supplies neither immutable backing proof nor residency.
    fn expert_bank_metadata(
        &self,
        _graph: &Graph,
        _node: &Node,
    ) -> Result<Vec<crate::ExpertBankMetadata>> {
        Ok(Vec::new())
    }

    /// The actual model funding domain, shared by provider forks. Ungoverned
    /// providers expose no issuer; native-resource users must reject its absence.
    fn resource_domain(&self) -> Option<&crate::resources::ResourceDomain> {
        None
    }

    /// EP identifier (snake_case, e.g. `"cpu_ep"`, `"cuda_ep"`).
    fn name(&self) -> &str;

    /// A provider/executor integration may consume mutable initializer inputs
    /// only when compilation preserves their runtime values and input buffers.
    /// This is distinct from immutable prepared weights.
    fn supports_overridable_initializer_inputs(&self) -> bool {
        false
    }

    fn device_type(&self) -> DeviceType;
    fn device_id(&self) -> DeviceId;

    /// Optionally derive immutable weights after private graph preparation.
    /// The default preserves authored weights. Fixed programs skip this hook.
    fn prepare_weights(
        &self,
        _ctx: &nxrt_ir::graph_rewrite::PassContext,
        _fold: &mut WeightFolder<'_>,
    ) {
    }

    /// Optional proof of an interchangeable Host output allocation context.
    /// By default only the original provider instance can take ownership.
    fn host_output_domain(self: Arc<Self>) -> Option<crate::HostOutputDomain> {
        None
    }

    /// Return this only when ordinary Host allocations retain the reported
    /// authority and process-manager owners through their physical release.
    fn host_payload_funding(&self) -> Option<HostPayloadFunding> {
        None
    }

    /// Ambient context reader required to memoize this provider's workspace bounds.
    /// Caches must include its read key alongside tensor metadata. The reader
    /// itself is fixed for this provider's lifetime and can be captured cold,
    /// avoiding provider locks on each dispatch. The default is
    /// valid only when requirements do not depend on the caller's environment.
    /// Keys are scoped to this provider and must stay stable during one prepare
    /// or dispatch; a new context requires preparation/refinement before launch.
    /// Implementations must not allocate scratch, issue quota calls or spawn a
    /// scheduler just to report this key. Delegating providers must forward it.
    fn workspace_preparation_context(&self) -> crate::WorkspaceContextReader {
        crate::WorkspaceContextReader::STABLE
    }

    /// PCI vendor id of this EP's device memory (0 = generic/host). Used by the
    /// plugin executor to reconstruct the device `OrtMemoryInfo` ORT registered
    /// the device allocator against, as a fallback for staging host-resident
    /// boundary inputs when no device-resident `OrtValue` is otherwise visible
    /// (issue #982). Host EPs keep the default.
    fn memory_vendor_id(&self) -> u32 {
        0
    }

    /// A synchronous host→device uploader, or `None` for host EPs.
    ///
    /// Device EPs return a small [`HostToDeviceCopier`] the plugin's fused
    /// executor captures at compile time and uses to stage host-resident
    /// boundary inputs into device scratch before launching a device kernel
    /// (issue #982). Returning `None` (the default) opts an EP out of staging
    /// entirely: its inputs are used verbatim, exactly as before.
    fn host_to_device_copier(&self) -> Option<std::sync::Arc<dyn HostToDeviceCopier>> {
        None
    }

    /// Prepare immutable, host-accessible initializer inputs at model load,
    /// even when activation shapes are unresolved. No runtime inputs are supplied.
    /// Returned state is owned by this executor until teardown, so providers can
    /// retain warmed constants without process-global lifetime or admission flags.
    /// `constant_inputs` describes immutable graph operands independently of host
    /// byte availability. A missing descriptor is not proof that an input varies.
    /// The executor offers returned state to each node's first kernel through
    /// [`crate::Kernel::adopt_shareable_constant_state`]; unrecognized state stays
    /// alive until teardown and ordinary kernel preparation still runs.
    fn prepare_static_constants(
        &self,
        _node: &Node,
        _opset: u64,
        _constant_inputs: &[bool],
        _constants: &[Option<crate::KernelConstantInput<'_>>],
    ) -> Result<Option<Arc<dyn Any + Send + Sync>>> {
        Ok(None)
    }

    /// Optional executor-to-EP capabilities. Stock EPs advertise none and
    /// continue receiving resident [`crate::TensorView`] inputs.
    fn capabilities(&self) -> ExecutionProviderCapabilities {
        ExecutionProviderCapabilities::stock()
    }

    /// Identity of the concrete runtime/context used by kernels from this EP.
    ///
    /// Device providers that support sealed constants override this. `None`
    /// keeps stock providers out of the sealed-admission contract.
    fn runtime_identity(&self) -> Option<usize> {
        None
    }

    /// Identity of the provider memory context that owns sealed constants.
    fn provider_context_identity(&self) -> Option<ProviderContextIdentity> {
        None
    }

    /// Complete cold weight-bank declaration of the selected kernel. Resolve
    /// once per node through the same versioned factory as `get_kernel`, then
    /// validate before building handles or groups. Wrappers delegate only to
    /// the provider whose kernel they actually execute.
    fn weight_delivery(&self, _node: &Node, _opset: u64) -> crate::NodeWeightDelivery {
        crate::NodeWeightDelivery::Resident
    }

    /// Whether this provider replaces one graph-constant input with immutable
    /// provider-owned storage during kernel preparation.
    ///
    /// The session may omit the ordinary resident initializer buffer only when
    /// every consumer slot returns `true`; dispatch then requires the prepared
    /// kernel to supply an exact [`Kernel::constant_input_override`] before the
    /// input can reach execution. Stock providers retain the resident path.
    fn prepares_immutable_constant(&self, node: &Node, input_idx: usize) -> bool {
        let _ = (node, input_idx);
        false
    }

    /// Validate-before-upload sink used by kernels with immutable graph-weight
    /// contracts. The default fails closed; a provider must explicitly support
    /// generation-bound sealed allocations.
    fn upload_sealed_constant(
        &self,
        bytes: &[u8],
        alignment: usize,
    ) -> Result<Arc<dyn SealedDeviceAllocation>> {
        let _ = (bytes, alignment);
        Err(EpError::KernelFailed(format!(
            "{} does not support sealed constant admission",
            self.name()
        )))
    }

    /// Upload borrowed, non-overlapping ranges into one sealed allocation.
    /// Unwritten padding is not tensor data and must not be exposed as a tensor.
    fn upload_sealed_constant_parts(
        &self,
        size: usize,
        alignment: usize,
        parts: &[(usize, &[u8])],
    ) -> Result<Arc<dyn SealedDeviceAllocation>> {
        let _ = (size, alignment, parts);
        Err(EpError::KernelFailed(format!(
            "{} does not support segmented sealed constant uploads; use a provider with governed packed storage support",
            self.name()
        )))
    }

    /// Page a lazy weight into device memory for live dispatch (WEIGHT_OFFLOAD
    /// Phase 3b). Returns a [`crate::PagedWeight`] whose device pointer the
    /// executor substitutes into the weight's input view; the binding must be
    /// held for the kernel's lifetime so the residency is not reclaimed early.
    ///
    /// `key` is a stable per-weight identity (the executor passes the
    /// initializer's value id) an EP may use to cache/evict residency across
    /// decode steps. The default returns `None`: stock EPs never receive lazy
    /// handles and the executor falls back to the host-materialization route.
    fn page_lazy_weight(
        &self,
        key: u64,
        weight: &crate::LazyWeight,
        source: &dyn crate::MmapRegionSource,
    ) -> Result<Option<crate::PagedWeight>> {
        let _ = (key, weight, source);
        Ok(None)
    }

    /// Executor-scoped lazy-weight paging.
    ///
    /// Providers with executor-owned stable reservations override this method;
    /// stock providers preserve the historical unscoped path.
    fn page_lazy_weight_for_executor(
        &self,
        _executor: ExecutorInstanceId,
        key: u64,
        weight: &crate::LazyWeight,
        source: &dyn crate::MmapRegionSource,
    ) -> Result<Option<crate::PagedWeight>> {
        self.page_lazy_weight(key, weight, source)
    }

    /// Prove routed-bank residency for a QMoE-family dispatch and mint a
    /// guard the executor keeps alive for the kernel's lifetime, exactly like
    /// [`Self::page_lazy_weight`]'s `PagedWeight`.
    ///
    /// `requirement` names what the caller can prove before expert execution.
    /// Scoped routed programs supply their consumed snapshot's exact active set;
    /// kernels that route inside device launches retain FusedRoutingUnknown.
    /// Borrowed expert IDs cannot be retained by the returned guard; `catalog`
    /// is the same per-boundary [`nxrt_ir::weight_layout::WeightRegionCatalog`]
    /// `page_lazy_weight` callers already have from `expert_region_candidates`.
    /// The default returns `None`: stock EPs (and the CUDA EP when offload is
    /// disabled) never mint a guard and the executor does not gate resize on
    /// one, matching every other lazy-weight default in this trait.
    fn acquire_routed_residency(
        &self,
        key: u64,
        requirement: crate::RoutedResidencyRequirement<'_>,
        catalog: &nxrt_ir::weight_layout::WeightRegionCatalog,
    ) -> Result<Option<Box<dyn crate::RoutedResidencyGuardHandle>>> {
        let _ = (key, requirement, catalog);
        Ok(None)
    }

    /// Executor-scoped routed-residency proof acquisition.
    fn acquire_routed_residency_for_executor(
        &self,
        _executor: ExecutorInstanceId,
        key: u64,
        requirement: crate::RoutedResidencyRequirement<'_>,
        catalog: &nxrt_ir::weight_layout::WeightRegionCatalog,
    ) -> Result<Option<Box<dyn crate::RoutedResidencyGuardHandle>>> {
        self.acquire_routed_residency(key, requirement, catalog)
    }

    /// Best-effort lookahead page-in for a lazy weight the executor knows will be
    /// needed by a later node. Returns `true` only when a transfer was actually
    /// enqueued, so callers can distinguish a real prefetch from a no-op or
    /// eviction-neutrality guard decline. The default is a no-op so providers
    /// that do not own a residency cache do not need to participate.
    fn prefetch_lazy_weight(
        &self,
        key: u64,
        weight: &crate::LazyWeight,
        source: &dyn crate::MmapRegionSource,
    ) -> Result<bool> {
        let _ = (key, weight, source);
        Ok(false)
    }

    /// Executor-scoped lazy-weight prefetch.
    fn prefetch_lazy_weight_for_executor(
        &self,
        _executor: ExecutorInstanceId,
        key: u64,
        weight: &crate::LazyWeight,
        source: &dyn crate::MmapRegionSource,
    ) -> Result<bool> {
        self.prefetch_lazy_weight(key, weight, source)
    }

    /// Bare option names accepted by a fresh plugin instance. The outbound
    /// adapter reads only these keys from the provider's ep.<name>. namespace
    /// during CreateEp and passes their values to initialize. An explicit
    /// FUSION_OPTIONS_V1 entry requests the global extension key. Shared device
    /// contexts are configured at factory creation instead.
    fn plugin_session_option_keys(&self) -> &'static [&'static str] {
        &[]
    }

    /// Initialize device resources / load libraries.
    fn initialize(&mut self, config: &EpConfig) -> Result<()>;
    /// Release device resources.
    fn shutdown(&mut self) -> Result<()>;

    /// Whether this EP can run `op` at the model's effective `opset` with the
    /// given input shapes, dtypes, and layouts, and at what cost.
    ///
    /// Every [`KernelMatch::Unsupported`] result must carry an actionable reason:
    /// state what the EP accepts and, where possible, how to fix the model or
    /// registration rather than returning a bare decline.
    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch;

    /// Whether a source node may become executable once private lowering
    /// receives a bounded, immutable shape operand. Only a proposal: normal
    /// exact confirmation must still prove all geometry and kernel bindings.
    fn can_lower_with_owned_shape_operand(&self, _node: &Node, _opset: u64) -> bool {
        false
    }

    /// Query one node through an immutable structural graph lens.
    ///
    /// This compatibility adapter allocates metadata arrays before calling
    /// [`Self::supports_op`]. EPs can override it with native indexed metadata
    /// traversal to make capability discovery allocation-free.
    fn supports_node(&self, view: &GraphView<'_>, node: NodeIndex, opset: u64) -> KernelMatch {
        let inputs = view.node_inputs(node);
        let shapes = inputs
            .iter()
            .map(|input| {
                input
                    .map(|value| view.value(value).shape().to_vec())
                    .unwrap_or_default()
            })
            .collect::<Vec<_>>();
        let input_dtypes = inputs
            .iter()
            .map(|input| {
                input
                    .map(|value| view.value(value).dtype())
                    .unwrap_or(DataType::Undefined)
            })
            .collect::<Vec<_>>();
        let layouts = inputs
            .iter()
            .map(|input| {
                input
                    .map(|value| view.value(value).layout.clone())
                    .unwrap_or_else(TensorLayout::contiguous)
            })
            .collect::<Vec<_>>();
        self.supports_op(view.node(node), opset, &shapes, &input_dtypes, &layouts)
    }

    /// Resolve complete semantic node state without requiring concrete tensor
    /// shapes. Unknown providers fail closed rather than certifying an opaque
    /// compiled kernel as stateless. CPU registry factories provide the
    /// participant; device residency requires a separate explicit capability.
    fn create_node_run_state(
        &self,
        op: &Node,
        _opset: u64,
    ) -> Result<Option<Box<dyn crate::NodeRunState>>> {
        Err(crate::EpError::KernelFailed(format!(
            "provider '{}' has no portable semantic-state inventory for node '{}' ({}); select an admitted CPU provider or implement its state participant",
            self.name(),
            op.name,
            op.op_type
        )))
    }

    /// Get or create a kernel for `op` specialized to concrete `shapes`.
    ///
    /// `opset` is the effective operator-set version for `op`'s domain in the
    /// owning graph. EPs use it to select opset-specialized kernels (e.g. the
    /// opset-13 per-axis vs. the legacy opset-<13 2D-coercion `Softmax`).
    fn get_kernel(&self, op: &Node, shapes: &[Vec<usize>], opset: u64) -> Result<Box<dyn Kernel>>;

    /// Executor-scoped kernel creation under a resolved artifact configuration.
    ///
    /// The default preserves providers that own no executor-scoped artifacts.
    /// Providers whose factories publish producer handles override this method
    /// so compilation is attributed to the owning executor/provider generation
    /// rather than to a graph-local node id shared by sibling sessions. Such
    /// providers must reject foreign provider labels and stale generations
    /// before publishing producer state.
    fn get_kernel_for_executor(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        let _ = (provider, executor, generation);
        self.get_kernel(op, shapes, opset)
    }

    /// Classify whether `op` may be compiled without a session-issued executor
    /// generation.
    ///
    /// The default keeps generic providers and kernels unchanged. Providers
    /// that publish executor-owned artifacts must return
    /// [`ExecutorKernelScope::Required`] for exactly those factories.
    fn executor_kernel_scope(&self, _op: &Node) -> ExecutorKernelScope {
        ExecutorKernelScope::Unscoped
    }

    /// Apply EP-owned structural policy to one prospective capture-region node.
    ///
    /// The executor supplies only graph structure and resolved-shape presence.
    /// Kernel warmth and the selected compiled kernel's capture support remain
    /// executor-owned mechanism and are checked only after this hook admits the
    /// node. Implementations must decline when either shape-status field is
    /// false; admitting an unresolved shape violates the executor contract. The
    /// default preserves the original predicate precedence exactly.
    fn plan_capture_region(
        &self,
        node: &Node,
        shape_status: CaptureRegionShapeStatus,
    ) -> Option<StructuralCaptureDecline> {
        if is_control_flow_or_sequence(node) {
            return Some(StructuralCaptureDecline::HostControlFlowOrSequence);
        }
        if !shape_status.outputs_resolved {
            return Some(StructuralCaptureDecline::UnresolvedOutputShape);
        }
        if !shape_status.inputs_resolved {
            return Some(StructuralCaptureDecline::UnresolvedInputShape);
        }
        None
    }

    /// Allocate device memory.
    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer>;

    /// Allocation granule for prepared, managed Host inputs. Offer only on
    /// contexts that can export complete granules through stable_input_backing.
    /// The caller still needs the proof for the exact allocation.
    fn host_input_granularity(&self) -> Option<usize> {
        None
    }

    /// Certify physical backing stability for a persistent input export.
    /// Providers opt in per actual allocation, never merely by device type.
    /// `None` keeps the input invocation-bounded. This cold query must not
    /// reserve quota or replace the allocation being certified.
    fn stable_input_backing<'a>(
        &self,
        _buffer: &'a DeviceBuffer,
    ) -> Option<StableInputBacking<'a>> {
        None
    }

    fn allocate_with_mapped_growth(
        &self,
        size: usize,
        alignment: usize,
        grant: nxrt_memory_governor::MappedGrowthGrant,
    ) -> Result<DeviceBuffer> {
        let newly_mapped_bytes = self.mapped_bytes_for_allocation(size, alignment)?;
        let allocation = self.allocate(size, alignment)?;
        if let Err(error) = grant.commit_bytes(newly_mapped_bytes) {
            let _ = self.deallocate(allocation);
            return Err(EpError::Memory(error));
        }
        Ok(allocation)
    }

    /// Allocate executor workspace with provider-owned funding and release.
    ///
    /// Managed providers override this to borrow a funded lane or construct one
    /// allocation transaction. The default uses the raw allocator and optional
    /// mapped-growth capability; it does not add an independent quota charge.
    /// This default chooses the minimum. Providers with atomic range admission
    /// may return more capacity, without making the preference mandatory.
    /// Synchronous Host cold-admission support. Absence is an explicit refusal,
    /// not permission to use ordinary replacement or synchronize device work.
    fn synchronous_host_workspace(&self) -> Option<&dyn SynchronousHostWorkspace> {
        None
    }

    fn allocate_workspace(
        &self,
        capacity: crate::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<WorkspaceAllocation> {
        let size = usize::try_from(capacity.minimum()).map_err(|_| {
            crate::EpError::KernelFailed(format!(
                "workspace minimum {} exceeds usize; reduce workspace dimensions",
                capacity.minimum()
            ))
        })?;

        let target_mapped = self.mapped_bytes_for_allocation(size, alignment)?;
        let buffer = match self.prepare_mapped_growth(target_mapped, role)? {
            Some(grant) => self.allocate_with_mapped_growth(size, alignment, grant)?,
            None => self.allocate(size, alignment)?,
        };
        Ok(WorkspaceAllocation::new(buffer))
    }

    /// Replace executor workspace without granting the replacement until the
    /// old allocation's provider-specific release boundary is satisfied.
    ///
    /// Synchronous providers use this default. Deferred providers override it
    /// to await a structured release outcome with a finite deadline.
    ///
    /// `old` remains Some until the provider consumes the previous owner.
    /// Refusal or synchronization failure before `take()` preserves it. Once
    /// taken, release/allocation failures leave None: callers must not recreate
    /// or retry a consumed owner. On success the previous slot is None.
    /// Providers must reject unsupported recording before synchronization,
    /// accounting, waiting for release, or taking the owner. Fitting and zero
    /// workspace demands never call this cold replacement boundary.
    fn replace_workspace(
        &self,
        old: &mut Option<WorkspaceAllocation>,
        capacity: crate::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<WorkspaceAllocation> {
        usize::try_from(capacity.minimum()).map_err(|_| {
            crate::EpError::KernelFailed(format!(
                "workspace minimum {} exceeds usize; reduce workspace dimensions",
                capacity.minimum()
            ))
        })?;

        if old.is_some() {
            self.sync()?;
        }
        if let Some(previous) = old.take() {
            self.deallocate_workspace(previous)?;
        }
        self.allocate_workspace(capacity, alignment, role)
    }

    /// Allocate device address space while committing only selected byte ranges.
    ///
    /// Providers whose allocator cannot reserve without committing should use
    /// the default, preserving eager allocation. CUDA VMM overrides this so
    /// shape-stable buffers such as KV can keep one virtual address while
    /// mapping physical granules only where the live sequence reaches.
    fn allocate_committed(
        &self,
        size: usize,
        alignment: usize,
        committed_ranges: &[std::ops::Range<usize>],
    ) -> Result<DeviceBuffer> {
        let _ = committed_ranges;
        self.allocate(size, alignment)
    }

    /// Ensure a byte range in an existing allocation is backed by physical
    /// memory. Eager providers committed everything at allocation time, so their
    /// default is a no-op.
    fn commit_allocation_range(
        &self,
        buffer: &DeviceBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<()> {
        let _ = (buffer, offset, bytes);
        Ok(())
    }

    /// Commit all listed ranges as one allocator transaction.
    fn commit_allocation_ranges(&self, ranges: &[(&DeviceBuffer, usize, usize)]) -> Result<()> {
        for &(buffer, offset, bytes) in ranges {
            self.commit_allocation_range(buffer, offset, bytes)?;
        }
        Ok(())
    }

    fn commit_allocation_ranges_with_mapped_growth(
        &self,
        ranges: &[(&DeviceBuffer, usize, usize)],
        grant: &mut nxrt_memory_governor::MappedGrowthGrant,
    ) -> Result<u64> {
        let _ = grant;
        self.commit_allocation_ranges(ranges)?;
        self.mapped_bytes_for_allocation_ranges(ranges)
    }

    fn mapped_bytes_for_allocation_ranges(
        &self,
        ranges: &[(&DeviceBuffer, usize, usize)],
    ) -> Result<u64> {
        Ok(ranges.iter().fold(0_u64, |total, (_, _, bytes)| {
            total.saturating_add(*bytes as u64)
        }))
    }

    /// Release physical backing from a byte range in an existing allocation
    /// while preserving its virtual address. Lazy providers use this for
    /// transactional growth rollback. Eager providers return an actionable
    /// unsupported error: unlike commit, decommit has no eager equivalent.
    /// Returns the bytes actually unmapped after shared references are applied.
    fn decommit_allocation_range(
        &self,
        buffer: &DeviceBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<u64> {
        let _ = (buffer, offset, bytes);
        Err(EpError::KernelFailed(format!(
            "{}: partial decommit requires a VirtualBacking capability",
            self.name()
        )))
    }

    /// Physical bytes currently claimed by `buffer`. Eager providers return
    /// `buffer.len()`; lazy providers may report the committed subset.
    fn allocation_committed_bytes(&self, buffer: &DeviceBuffer) -> usize {
        buffer.len()
    }

    /// Retire owned device memory. If `requires_backing_release` is set, bypass
    /// idle reuse while preserving synchronization/deferred release and
    /// quarantine. Borrowed handles remain non-owning regardless of intent.
    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()>;

    /// Wait until releases previously accepted by [`Self::deallocate`] have
    /// reached a terminal state.
    ///
    /// Synchronous providers need no work here. Providers whose `deallocate`
    /// queues ownership behind device fences override this method and wait on
    /// their structured release queue. This is a lifecycle boundary for owners
    /// such as an ORT allocator; it is not a per-operation synchronization
    /// primitive.
    fn wait_for_deferred_releases(&self) -> Result<()> {
        Ok(())
    }

    /// Release workspace through the provider that owns its physical backing.
    ///
    /// An asynchronous provider must retain that owner and its charge until its
    /// structured settlement completes. Returning `Ok` alone does not refund it.
    fn deallocate_workspace(&self, workspace: WorkspaceAllocation) -> Result<()> {
        self.deallocate(workspace.into_buffer())
    }

    /// Free device memory and report mapped-zone bytes actually unmapped.
    ///
    /// The report is based on global mapping references, not which allocation
    /// originally caused the mapping.
    fn deallocate_with_unmapped(&self, buffer: DeviceBuffer) -> Result<u64> {
        self.deallocate(buffer)?;
        Ok(0)
    }

    /// Synchronous copy (host↔device or device↔device).
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()>;

    /// Enqueue a Host upload or same-device copy ordered on the supplied native
    /// compute stream. Return `Ok(false)` only before submitting any work, to
    /// select the synchronous path. An error must never trigger a second copy.
    /// An accepting EP must order both prior and future compute accesses and
    /// drain all participating queues at [`Self::sync`].
    ///
    /// # Safety
    /// The stream is live. The caller retains both allocations until completion,
    /// even on errors, and orders conflicting accesses on that stream.
    unsafe fn try_copy_on_stream(
        &self,
        _stream: std::num::NonZeroUsize,
        _src: &DeviceBuffer,
        _dst: &mut DeviceBuffer,
        _size: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Asynchronous copy; returns a [`Fence`] to await.
    ///
    /// The copy is enqueued on a dedicated transfer stream (not the compute
    /// stream) so it can overlap compute already queued on the compute stream —
    /// this is the mechanism half of Phase-4 compute/transfer overlap for weight
    /// paging. The returned [`Fence`] names a completion event on that transfer
    /// stream; the caller must order any consumer of `dst` after the transfer by
    /// passing the fence to [`ExecutionProvider::wait_fence`] before launching a
    /// kernel that reads `dst`. A synchronous EP may perform the copy inline and
    /// return an already-signalled [`Fence::signalled`].
    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence>;

    /// Order this EP's compute stream after the transfer named by `fence`.
    ///
    /// Makes the compute stream wait on the fence's completion event (a
    /// stream-ordered, non-host-blocking cross-stream wait) so a subsequently
    /// launched kernel observes the fully-transferred bytes produced by the
    /// matching [`ExecutionProvider::copy_async`]. Awaiting an already-signalled
    /// fence ([`Fence::is_signalled`]) is a no-op. The default implementation is
    /// a no-op, correct for synchronous EPs whose `copy_async` already completed
    /// the transfer before returning.
    fn wait_fence(&self, _fence: &Fence) -> Result<()> {
        Ok(())
    }

    /// Record a completion event for all compute enqueued on this EP's compute
    /// stream so far, returning a [`Fence`] that later transfers can wait on.
    ///
    /// This is the write-after-read (WAR) half of double-buffered prefetch: once
    /// a kernel that *reads* a staging buffer has been launched on the compute
    /// stream, record a fence over it and pass that fence to
    /// [`ExecutionProvider::copy_wait_fence`] before enqueueing the async copy
    /// that *overwrites* the same buffer, so the transfer stream never clobbers
    /// bytes a still-running consumer is reading. The default implementation
    /// returns an already-signalled [`Fence::signalled`] — correct for
    /// synchronous EPs whose compute completes inline, making the paired
    /// [`ExecutionProvider::copy_wait_fence`] a no-op.
    fn record_compute_fence(&self) -> Result<Fence> {
        Ok(Fence::signalled())
    }

    /// Order this EP's transfer stream after the compute named by `fence`.
    ///
    /// Makes the transfer (copy) stream wait on the fence's completion event (a
    /// stream-ordered, non-host-blocking cross-stream wait) so an async copy
    /// enqueued afterwards does not overwrite a buffer while the prior consumer
    /// recorded by [`ExecutionProvider::record_compute_fence`] is still reading
    /// it (WAR hazard on double-buffer reuse). Awaiting an already-signalled
    /// fence ([`Fence::is_signalled`]) is a no-op, as is the default
    /// implementation — correct for synchronous EPs.
    fn copy_wait_fence(&self, _fence: &Fence) -> Result<()> {
        Ok(())
    }

    /// Whether this EP can select the first maximum f32 element on-device and
    /// return the token id together with its capture-error status.
    fn device_argmax_supported(&self) -> bool {
        false
    }

    /// Launch an allocation-free device argmax over `batch` sequences of
    /// `elements` contiguous `dtype` values (Float32 or Float16) each, laid out
    /// as a `[batch, elements]` row-major block. `result` receives, per sequence
    /// `s`, two native-endian u32 values at word offset `2*s`: the token id, then
    /// the latching device capture-error bitmask. At `batch == 1` this is the
    /// previous single-sequence contract byte-for-byte.
    ///
    /// `tie_break` selects which token id wins when several logits share the
    /// maximum value; see [`ArgmaxTieBreak`]. [`ArgmaxTieBreak::LowestIndex`] is
    /// the base-decode / ORT byte-identity default.
    fn device_argmax(
        &self,
        _logits: &DeviceBuffer,
        _elements: usize,
        _batch: usize,
        _dtype: DataType,
        _result: &mut DeviceBuffer,
        _tie_break: ArgmaxTieBreak,
    ) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{}: device argmax is not supported",
            self.name()
        )))
    }

    /// Fold the just-selected greedy token (from a prior [`device_argmax`],
    /// `result[0]`) into the persistent decode bindings device-to-device, for
    /// the native CUDA device-token-loop: write the token as an `i64` into
    /// `input_ids`, write `next_position` into `position_ids`, set the mask `1`
    /// at `next_position` (guarded by `mask_len`), append the token to
    /// `scratch[step]`, and OR the shared capture-error word (`result[1]`) into
    /// `scratch[capacity]`. No host sync — the caller drains `scratch` once per
    /// chain. EPs without device kernels reject the request.
    ///
    /// [`device_argmax`]: ExecutionProvider::device_argmax
    #[allow(clippy::too_many_arguments)]
    fn device_token_writer(
        &self,
        _result: &DeviceBuffer,
        _input_ids: &DeviceBuffer,
        _position_ids: &DeviceBuffer,
        _attention_mask: &DeviceBuffer,
        _scratch: &DeviceBuffer,
        _capacity: usize,
        _next_position: i64,
        _mask_len: usize,
        _write_position: bool,
        _step: u32,
    ) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{}: device token writer is not supported",
            self.name()
        )))
    }

    /// Request the final eager shapes and binding signature for subsequent
    /// device graph capture. The executor reads this once at construction.
    /// This opts out of eager decode memoization. It does not authorize
    /// capture or relax the per-kernel and binding checks.
    fn needs_capture_warm_shapes(&self) -> bool {
        false
    }

    /// Begin capture in an executor-owned namespace and return the exact
    /// installation token. `continuation` is supplied for later segments of the
    /// same capture and must identify the already-installed generation. Caller
    /// resources must remain owned by their installed segment until retirement;
    /// aborting a continuation must not discard resources of prior segments.
    /// Providers must implement exact ownership explicitly. A legacy slot
    /// alone does not distinguish executors and is never an owned fallback.
    fn begin_owned_device_graph_capture(
        &self,
        _owner: DeviceGraphOwner,
        _slot: DeviceGraphSlot,
        _continuation: Option<DeviceGraphToken>,
        _kernels: &[&dyn Kernel],
        _resources: Vec<crate::DeviceGraphResource>,
    ) -> Result<DeviceGraphToken> {
        Err(unsupported_owned_graph(self.name()))
    }

    /// End the active capture identified by `token`.
    fn end_owned_device_graph_capture(&self, _token: DeviceGraphToken) -> Result<()> {
        Err(unsupported_owned_graph(self.name()))
    }

    /// Abort the active capture identified by `token`.
    fn abort_owned_device_graph_capture(&self, _token: DeviceGraphToken) -> Result<()> {
        Err(unsupported_owned_graph(self.name()))
    }

    /// Replay the exact installed graph generation identified by `token`.
    fn replay_owned_device_graph(&self, _token: DeviceGraphToken) -> Result<()> {
        Err(unsupported_owned_graph(self.name()))
    }

    /// Replay one segment of the exact installed generation.
    fn replay_owned_device_graph_segment(
        &self,
        _token: DeviceGraphToken,
        _index: usize,
    ) -> Result<()> {
        Err(unsupported_owned_graph(self.name()))
    }

    /// Seal a completed recording and retain the executable for the scheduler.
    /// Providers accepting capture must implement this operation. Errors
    /// after recording require retirement and cannot authorize an eager retry.
    fn retain_owned_device_graph_executable(
        &self,
        _token: DeviceGraphToken,
    ) -> Result<SharedDeviceGraphExecutable> {
        Err(unsupported_owned_graph(self.name()))
    }

    /// Reset only the exact installed generation identified by `token`.
    /// A provider that implemented begin but cannot settle the supplied token
    /// must not report successful retirement and let the caller release pins.
    fn reset_owned_device_graph(&self, _token: DeviceGraphToken) -> Result<bool> {
        Err(unsupported_owned_graph(self.name()))
    }

    /// Retire empty graph-lifecycle slots for an executor owner at final drop.
    ///
    /// Ordinary reset deliberately retains the lifecycle so a repeated capture
    /// cannot reuse an earlier installation generation.
    fn retire_owned_device_graphs(&self, _owner: DeviceGraphOwner) -> Result<()> {
        Ok(())
    }

    /// Whether the exact installed generation identified by `token` is live.
    fn has_owned_device_graph(&self, _token: DeviceGraphToken) -> Result<bool> {
        Ok(false)
    }

    /// Register one executor or persistent binding during setup.
    ///
    /// Owners are registered once at executor/binding setup. Providers with
    /// deferred validation may reject this call while a previous generation is
    /// still executing. The returned token is the submitting executor's exact
    /// authority for this generation.
    fn register_device_validation_owner(&self) -> Result<DeviceValidationRegistration> {
        let owner = DeviceValidationOwner::new();
        Ok(DeviceValidationRegistration::new(owner, ()))
    }

    /// Retire one executor/binding validation owner at teardown.
    fn unregister_device_validation_owner(
        &self,
        _registration: &mut DeviceValidationRegistration,
    ) -> Result<()> {
        Ok(())
    }

    /// Begin one top-level device-validation generation for `registration`.
    fn begin_device_validation(
        &self,
        registration: &DeviceValidationRegistration,
    ) -> Result<DeviceValidationToken> {
        Ok(DeviceValidationToken::new(registration.owner(), 0))
    }

    /// Add one pre-registered output binding as an exact recipient of the
    /// active submission. The returned token is sticky in that binding's
    /// owner-scoped slot until the binding participates in a later submission
    /// or is unregistered.
    fn add_device_validation_recipient(
        &self,
        submission: DeviceValidationToken,
        recipient: &DeviceValidationRegistration,
    ) -> Result<DeviceValidationToken> {
        Ok(DeviceValidationToken::new(
            recipient.owner(),
            submission.generation(),
        ))
    }

    /// Seal recipient attachment and make the submission consumable.
    fn activate_device_validation(&self, _submission: DeviceValidationToken) -> Result<()> {
        Ok(())
    }

    /// Recover an executor submission while its stack is unwinding.
    fn abort_device_validation_submission(
        &self,
        _submission: DeviceValidationToken,
    ) -> Result<u32> {
        Ok(0)
    }

    /// Whether top-level execution defers validation until a host-visible read.
    fn defers_device_validation(&self) -> bool {
        false
    }

    /// Observe a previously submitted generation without waiting, synchronizing,
    /// consuming/resetting validation, issuing device work, or allocating.
    /// Implementations validate registration, owner and generation and preserve
    /// sticky failures. Unavailable never authorizes pending workspace reuse.
    fn poll_device_validation_completion(
        &self,
        _registration: &DeviceValidationRegistration,
        _token: DeviceValidationToken,
    ) -> Result<DeviceValidationCompletion> {
        Ok(DeviceValidationCompletion::Unavailable)
    }

    /// Consume the exact top-level device-validation generation after a host
    /// synchronization boundary. Implementations reject foreign and stale
    /// tokens; concurrent exact consumers converge on the same sticky result.
    fn consume_device_validation_error(
        &self,
        _registration: &DeviceValidationRegistration,
        _token: DeviceValidationToken,
    ) -> Result<u32> {
        Ok(0)
    }

    /// Consume this executor's completed route-telemetry window.
    ///
    /// The session invokes this only after synchronizing device work and
    /// consuming the exact owner-scoped deferred-validation receipt. The
    /// executor identity is mandatory: providers must not consult unscoped or
    /// process-global producer state to satisfy this boundary. Non-participating
    /// providers have no route lifecycle and keep the no-op default.
    fn consume_route_residency_at_boundary_for_executor(
        &self,
        _executor: ExecutorInstanceId,
    ) -> Result<()> {
        Ok(())
    }

    /// Report immutable provider policy for a session executor.
    ///
    /// The returned value is untrusted policy data. It contains no session
    /// owner, generation, capability, or finalization authority. The session
    /// snapshots it once into private state before compilation.
    fn executor_artifact_policy(&self) -> Result<ExecutorArtifactPolicy> {
        Ok(ExecutorArtifactPolicy::new(
            ExecutorArtifactProviderId::UNSCOPED,
            self.device_id(),
            ExecutorRouteResidencyConfig::Disabled,
        ))
    }

    /// Inspect provider artifacts required by one executor generation.
    ///
    /// Static build and every newly compiled symbolic/dynamic specialization
    /// invoke this same idempotent path after kernel factories have published
    /// their producer handles and before any execution, capture, or replay.
    /// `readiness` advances at every executor kernel-cache miss, including
    /// binding preparation and runtime dispatch; the executor never calls a
    /// provider twice for the same pending/failed epoch. Structural declines
    /// may be terminal; readiness-dependent absence returns a pending report
    /// without poisoning a later epoch. An `Err` is also fail-closed and may be
    /// retried only after a later compilation epoch.
    ///
    /// This method supplies data only. It cannot finalize a session: the
    /// session validates the report against its private immutable policy and
    /// readiness epoch before publishing a runnable state.
    fn inspect_executor_artifacts(
        &self,
        _provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        readiness: ExecutorArtifactReadinessEpoch,
        _graph: &Graph,
        _banks: &[crate::FinalizedExpertBank],
    ) -> Result<ExecutorArtifactReport> {
        Ok(ExecutorArtifactReport::observed(
            self.executor_artifact_policy()?.provider(),
            executor,
            generation,
            readiness,
            match self.executor_artifact_policy()?.route_residency() {
                ExecutorRouteResidencyConfig::Disabled => ExecutorArtifactState::Disabled,
                ExecutorRouteResidencyConfig::Enabled => ExecutorArtifactState::Declined,
            },
        ))
    }

    /// Drain exactly the artifacts owned by `executor`.
    ///
    /// The default is a no-op. Participating providers must make this
    /// idempotent and must not clear producer/boundary state owned by sibling
    /// executors sharing the same provider. A foreign or stale scope must fail
    /// without consuming another executor's artifacts.
    fn drain_executor_artifacts(
        &self,
        _provider: ExecutorArtifactProviderId,
        _executor: ExecutorInstanceId,
        _generation: ExecutorArtifactGeneration,
    ) -> Result<()> {
        Ok(())
    }

    /// Retain the exact requirement installed by a privately validated
    /// `Required` report.
    ///
    /// This is a provider-owned use lease source, not session finalization
    /// authority. The session calls it only after validating the report's exact
    /// provider/executor/generation/readiness labels against private immutable
    /// state. Providers must return the same retained state while the artifact
    /// is active, retiring, or retired so baked graphs fail closed after
    /// teardown instead of interpreting missing live registry state as
    /// "nothing required."
    fn executor_artifact_requirement(
        &self,
        _provider: ExecutorArtifactProviderId,
        _executor: ExecutorInstanceId,
        _generation: ExecutorArtifactGeneration,
    ) -> Result<Option<Arc<dyn ExecutorArtifactRequirementState>>> {
        Ok(None)
    }

    /// Explicit device allocation/free counters, when the EP exposes them.
    fn device_allocation_counts(&self) -> Option<(u64, u64)> {
        None
    }

    /// Opt-in attribution for allocations made outside [`Self::allocate`].
    fn raw_device_allocation_site_stats(&self) -> Vec<RawDeviceAllocationSiteStats> {
        Vec::new()
    }

    fn prepare_mapped_growth(
        &self,
        bytes: u64,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<Option<nxrt_memory_governor::MappedGrowthGrant>> {
        // `role` describes content/lifetime. Providers whose allocator
        // suballocates shared granules must canonicalize it to the arena's
        // physical mapped-attribution zone.
        let _ = (bytes, role);
        Ok(None)
    }

    fn mapped_bytes_for_allocation(&self, bytes: usize, alignment: usize) -> Result<u64> {
        let _ = alignment;
        Ok(bytes as u64)
    }

    fn release_mapped_growth(&self, bytes: u64, role: nxrt_memory_api::MemoryRole) {
        // This must use the same canonical physical zone as
        // `prepare_mapped_growth`; allocation lifetime is not map ownership.
        let _ = (bytes, role);
    }

    /// Place any long-lived device memory this provider holds under `governor`.
    ///
    /// Some providers keep a standing pool for as long as a model is loaded --
    /// the CUDA weight-residency cache is one. A pool that picks its own size is
    /// a second claim on memory the governor is already dividing up, and neither
    /// side can see the other: grant the KV pool most of a card, let a residency
    /// cache default to some fraction of it, and both are individually satisfied
    /// while the device is oversubscribed.
    ///
    /// This is the seam that ends that. It is on the provider contract rather
    /// than on one backend because it is not a CUDA question: any provider with
    /// a standing pool has it, and a third-party provider should be able to join
    /// the same accounting rather than run a ledger of its own.
    ///
    /// Returns the bytes now governed. The default is zero -- most providers
    /// hold no standing pool, and saying so is not a failure.
    ///
    /// # Errors
    ///
    /// If the tier cannot afford what the provider already holds. That is worth
    /// failing on: it says the model does not fit *before* the pool is used,
    /// rather than at an allocation somewhere unrelated later.
    ///
    /// Whether the memory this provider hands out commits physically as it is
    /// used rather than when it is requested.
    ///
    /// A forwarder, not a fact of its own: a provider should preserve the
    /// selected allocator's explicit [`DeviceAllocator::commits_on_demand`]
    /// signal. That signal requires both lazy physical mapping and governor
    /// charging; optional `VirtualBacking` capability presence alone is not
    /// enough. It is repeated here only because a caller holding a session
    /// reaches the allocator through the provider.
    ///
    /// `false` is the safe default -- a consumer that believes `true` will
    /// under-reserve.
    ///
    /// [`DeviceAllocator::commits_on_demand`]: nxrt_memory_api::DeviceAllocator::commits_on_demand
    fn commits_on_demand(&self) -> bool {
        false
    }

    /// Resize a provider-owned weight-residency budget before it joins a
    /// governor, returning the budget that will be adopted.
    ///
    /// `--vram-limit` is resolved after the model and backend are known, but a
    /// CUDA EP is constructed before the engine can size native KV. This hook
    /// lets load-time admission subtract the non-weight device claims first,
    /// preventing #712's "weights took the whole limit, KV failed later" path.
    fn set_weight_residency_budget(&self, _budget_bytes: u64) -> Result<Option<u64>> {
        Ok(None)
    }

    fn adopt_memory_governor(
        &self,
        _governor: &dyn nxrt_memory_governor::MemoryAuthority,
        _tier: nxrt_memory_api::Tier,
        _holder: nxrt_memory_governor::HolderId,
    ) -> Result<u64> {
        Ok(0)
    }

    /// Synchronously upload host bytes into a buffer owned by this EP.
    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> Result<()> {
        if !dst.device().is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{}: host upload is not implemented for device {:?}",
                self.name(),
                dst.device()
            )));
        }
        if src.len() > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "{}: host upload of {} bytes exceeds destination {} bytes",
                self.name(),
                src.len(),
                dst.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: host accessibility is checked above, `dst` is uniquely
        // borrowed, and its allocation is at least `src.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast(), src.len());
        }
        Ok(())
    }

    /// Synchronously upload host bytes into a byte range of a buffer owned by
    /// this EP.
    fn copy_from_host_at(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
        byte_offset: usize,
    ) -> Result<()> {
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            EpError::KernelFailed(format!("{}: host upload range overflows", self.name()))
        })?;
        if end > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "{}: host upload range {byte_offset}..{end} exceeds destination {} bytes",
                self.name(),
                dst.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        if !dst.device().is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{}: ranged host upload is not implemented for device {:?}",
                self.name(),
                dst.device()
            )));
        }
        // SAFETY: host accessibility and bounds are checked above, and `dst` is
        // uniquely borrowed for the duration of the copy.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                dst.as_mut_ptr().cast::<u8>().add(byte_offset),
                src.len(),
            );
        }
        Ok(())
    }

    /// Synchronously download a buffer owned by this EP into host bytes.
    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> Result<()> {
        if !src.device().is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{}: host download is not implemented for device {:?}",
                self.name(),
                src.device()
            )));
        }
        if dst.len() > src.len() {
            return Err(EpError::KernelFailed(format!(
                "{}: host download of {} bytes exceeds source {} bytes",
                self.name(),
                dst.len(),
                src.len()
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: host accessibility is checked above, `dst` is uniquely
        // borrowed, and `src` contains at least `dst.len()` readable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().cast(), dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    /// Synchronously download a buffer owned by this EP into a potentially
    /// uninitialized host buffer.
    ///
    /// Host-accessible buffers copy directly without an extra zero-fill pass;
    /// device providers that overwrite every byte of `dst` should override this
    /// to avoid the fallback zero-initialization before [`Self::copy_to_host`].
    fn copy_to_host_uninit(
        &self,
        src: &DeviceBuffer,
        dst: &mut [std::mem::MaybeUninit<u8>],
    ) -> Result<()> {
        if dst.len() > src.len() {
            return Err(EpError::KernelFailed(format!(
                "{}: host download of {} bytes exceeds source {} bytes",
                self.name(),
                dst.len(),
                src.len()
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        if src.device().is_host_accessible() {
            // SAFETY: host accessibility is checked above, `dst` is uniquely
            // borrowed, and `src` contains at least `dst.len()` readable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr().cast::<u8>(),
                    dst.len(),
                );
            }
            return Ok(());
        }
        let len = dst.len();
        let ptr = dst.as_mut_ptr().cast::<u8>();
        // SAFETY: `dst` holds `len` writable bytes; zero-initializing before
        // delegating to `copy_to_host` preserves Rust's `&mut [u8]` invariant.
        let init = unsafe {
            std::ptr::write_bytes(ptr, 0, len);
            std::slice::from_raw_parts_mut(ptr, len)
        };
        self.copy_to_host(src, init)
    }

    /// Existing pressure registry for the authority funding workspace backing.
    ///
    /// Executors may publish both completed workspace lifetime peaks to a
    /// reclaimable idle lane when this returns a registry. Without it,
    /// SessionPersistent stays active and StepScoped uses normal retirement.
    /// This cold capability
    /// lookup must use the workspace allocator's actual authority/tier, without
    /// creating another budget or holder. The provider's `deallocate_workspace`
    /// must retire backing and settle its charge rather than move the owner to
    /// another retained cache. Pending/captured owners remain with the executor
    /// and never enter reclaimable idle storage.
    fn workspace_pressure_registry(
        &self,
    ) -> Result<Option<nxrt_memory_governor::PressureRegistry>> {
        Ok(None)
    }

    /// Block until all pending work on this EP completes.
    fn sync(&self) -> Result<()>;

    /// Explain this provider's device-validation latch `flags`, as reported by
    /// a request-level validation check, in operator terms (which operator,
    /// which invariant), so the failure is actionable. `None` leaves only the
    /// raw flags in the error.
    fn describe_device_validation_flags(&self, _flags: u32) -> Option<String> {
        None
    }

    /// Copy `bytes` device→device, from `src[src_offset..]` into
    /// `dst[dst_offset..]`, both allocations owned by this EP.
    ///
    /// The default errors: only device EPs with a native device-to-device copy
    /// (CUDA) implement it. Used by the speculative recurrent-state snapshot to
    /// stage the destructive GDN/conv state into device scratch WITHOUT a PCIe
    /// round-trip through host memory. The copy is stream-ordered on the EP's
    /// compute stream, so it composes with the surrounding forward passes
    /// (snapshot before the verify overwrites the state; restore before the
    /// accepted-token re-advance) with no host synchronization.
    fn copy_device_to_device(
        &self,
        _src: &DeviceBuffer,
        _src_offset: usize,
        _dst: &mut DeviceBuffer,
        _dst_offset: usize,
        _bytes: usize,
    ) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{}: device-to-device copy is not implemented",
            self.name()
        )))
    }

    /// Whether the EP requires exclusive ownership through its graph rewrite.
    ///
    /// The executor runs the provider's claim rewrite before leaf coverage
    /// checks and excludes heterogeneous placement. The provider must reject
    /// uncovered nodes in its rewrite and decline executable leaf kernels.
    /// Request loader preservation of a portable ONNX local function call.
    ///
    /// This is an early candidate check, before the loader knows concrete
    /// shapes. A retained call still needs the normal graph capability and
    /// compilation checks. The planner may inline unsupported function bodies.
    fn retains_model_function(
        &self,
        node: &Node,
        opset: u64,
        dtypes: &[DataType],
        _function: &nxrt_ir::onnx::FunctionProto,
        _has_local_calls: bool,
    ) -> bool {
        self.supports_op(node, opset, &[], dtypes, &[])
            .is_supported()
    }

    /// Request scoped kernel creation while evaluating a whole Native
    /// candidate. Capability metadata alone may not prove that concrete
    /// kernels can be constructed. A decline can then be reported before
    /// selection, and matching static root kernels can be adopted on success.
    ///
    /// This is a cold, stable property of the provider, independent of its
    /// device and tensor storage. It does not grant permission to switch
    /// providers. Assigned regions always go straight to compilation.
    fn requires_candidate_kernel_probe(&self) -> bool {
        false
    }

    /// Permit an automatic search to nominate the default CPU when no
    /// completion provider was configured. Applies to recovery from a clean
    /// candidate decline, including a Host cut for managed strings. It
    /// never overrides an assignment, an exclusive claim or strict policy.
    /// Requesting a kernel probe alone cannot authorize that recovery.
    fn allows_implicit_cpu_retry(&self) -> bool {
        false
    }

    fn requires_exclusive_graph_claim(&self) -> bool {
        false
    }

    /// Opt in to offering independently executable source nodes. A positive
    /// kernel probe alone never grants placement rights. Providers that only
    /// compile closed regions leave this unset, even if they have internal
    /// kernels for individual nodes.
    ///
    /// Keep this capability stable for the lifetime of a placement plan.
    /// A wrapper may forward its configured fallback's registry when it
    /// dispatches ordinary source nodes to that fallback.
    fn independent_regions(&self) -> Option<crate::source_region::IndependentRegions<'_>> {
        None
    }

    /// Optional downcasting seam for session-level wrapper inspection (e.g.
    /// host-side EPContext cache key derivation).
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// Whether this provider consumes `com.microsoft::EPContext` nodes directly
    /// inside its `custom_passes()` (as ORT Plugin EPs do via `GetCapability` +
    /// `Compile`) instead of through the pure-Rust `load_context` trait method.
    fn handles_ep_context_in_custom_passes(&self) -> bool {
        false
    }

    /// Normalize boundaries that must remain with this provider before an
    /// enclosing provider partitions the remaining source graph. These passes
    /// must not lower unrelated compute into provider-private operations.
    /// Hosts run this phase before `custom_passes`; a composite provider runs
    /// its fallback's preparation before its own claims, then the fallback's
    /// ordinary passes on the remaining graph. Each phase runs exactly once.
    fn partition_preparation_passes(
        &self,
    ) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        Vec::new()
    }

    /// EP-specific optimization passes, after partition preparation and the
    /// generic optimizer. Composite providers preserve their fallback's order.
    fn custom_passes(&self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        Vec::new()
    }

    /// Declare nested partitioning before the host rewrites child scopes.
    fn nested_graph_policy(&self) -> NestedGraphPolicy {
        NestedGraphPolicy::PartitionIndependently
    }

    /// Claim graph-backed kernels using the complete owning graph, including
    /// control-flow bodies and lexical capture metadata. Called before kernel
    /// planning, and again after structural rewrites. This query must not
    /// allocate executor artifacts. Every returned ID must be live and unique.
    ///
    /// An accepted control-flow node executes the provider's compiled kernel;
    /// unclaimed control flow retains the runtime's standard implementation.
    fn claim_graph(&self, graph: &Graph) -> Result<Vec<NodeId>> {
        let _ = graph;
        Ok(Vec::new())
    }

    /// Opt into rebuilding a single, already lowered Device call from its
    /// wire signature. The provider must validate all semantics without
    /// source nodes or runtime artifacts. This does not authorize a kernel
    /// or transfer ownership. The adapter still requires a graph claim,
    /// matching registry entry and governed initializer bindings.
    fn accepts_owned_device_call(&self, _graph: &Graph, _node: &Node) -> bool {
        false
    }

    /// Offer graph-backed regions before provider optimization. Members and
    /// ordered ports refer to the supplied source graph, not the lowered graph.
    /// Keep the provider's runtime port order; provider-owned inputs such as
    /// compiled initializers need not be runtime ports.
    /// Discovering a region must not compile it or publish executor artifacts.
    /// `retained` names prior whole regions the provider can plan around.
    /// It does not change the supplied source graph or authorize splitting a
    /// selected region. Providers unable to refine offers may ignore it.
    /// The default treats graph-backed node kernels as singleton regions.
    /// Query consumers use [`SourceRegionClaim::query`] to check source IDs.
    fn claim_source_regions(
        &self,
        graph: &Graph,
        _initializers: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
        _model_path: Option<&std::path::Path>,
        _retained: &[&[NodeId]],
    ) -> Result<Vec<SourceRegionClaim>> {
        SourceRegionClaim::from_graph_kernels(self, graph)
    }

    /// Optional compiler for closed Host offers that can run with caller-owned
    /// partition buffers. Its source offers include external initializer
    /// inputs for extraction, even if the executable privately owns them.
    /// List alternatives in preference order. Discovery must not compile or
    /// publish artifacts.
    fn host_region_compiler(&self) -> Option<&dyn HostRegionCompiler> {
        None
    }

    /// Create a region-compiling Host provider over this provider's existing
    /// execution context using the supplied compiler. The fork must preserve
    /// device identity, allocation ownership, resource authority, and graph
    /// exclusivity. Return `None` when this context cannot be used for compiled
    /// Host regions.
    fn fork_with_host_region_compiler(
        &self,
        _compiler: Arc<dyn GraphKernelCompiler>,
    ) -> Result<Option<Arc<dyn ExecutionProvider>>> {
        Ok(None)
    }

    /// Can this leaf build another independent executor from the exact
    /// immutable graph it prepared, without rerunning placement or rewrites?
    /// Opt in only when preparation leaves no executor-local side effects
    /// needed by the new generation. Kernels and buffers are built afresh.
    fn can_share_prepared_host_graph(&self) -> bool {
        false
    }

    /// The exact Host registration already serving residual work inside
    /// this provider's complete root. A separately configured fallback may
    /// only be absorbed when it is this same registration.
    fn host_root_fallback(&self) -> Option<&Arc<dyn ExecutionProvider>> {
        None
    }

    /// Offer one complete Host region for this registration. A composite
    /// may lend itself to keep its placement and caches. A wrapper may
    /// delegate only when the leaf respects its own admission policy.
    /// Return None to decline before compilation. Once selected, the
    /// session compiles its original graph with the prepared resources.
    fn select_host_root(
        self: Arc<Self>,
        _graph: &Graph,
        _compiler: &dyn GraphKernelCompiler,
        _context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> Result<Option<HostRootOffer>> {
        Ok(None)
    }

    /// Compile a previously accepted graph-backed node under its executor's
    /// artifact namespace or an explicitly unscoped ORT callback. Providers
    /// requiring executor-owned artifacts must reject `GraphKernelScope::Unscoped`.
    /// An accepted claim must compile or report an error;
    /// compilation failure never silently switches execution semantics.
    fn get_graph_kernel(
        &self,
        request: GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        let _ = (shapes, opset);
        Err(EpError::KernelFailed(format!(
            "{} claimed graph node #{} ('{}::{}') but provides no graph compiler; implement get_graph_kernel or decline this node in claim_graph",
            self.name(),
            request.node.id().0,
            request.node.domain(),
            request.node.op_type,
        )))
    }

    /// Opt in to borrowing immutable Host initializer payloads for a closed
    /// graph. Leave disabled when declarations and bounded metadata suffice.
    fn borrow_partition_initializers(&self, _graph: &Graph) -> bool {
        false
    }

    /// Admit a source graph directly through the partition compiler. This is
    /// independent of per-node kernel admission. Providers returning true own
    /// the complete graph and must implement `compile_claimed_partition`.
    fn admits_whole_partition(&self, _graph: &Graph, _weights: &PartitionWeights<'_>) -> bool {
        false
    }

    /// Optionally lower a closed source region privately for a shared runner.
    /// Keep the exact external contract; new internal values may include
    /// owned literals. A selected Host runner that owns its results may use
    /// different private output symbols if it validates actual geometry
    /// against the original ports before publication. Admission and
    /// compilation apply the same lowering without allocating device
    /// resources during discovery. This does not select a provider, and
    /// `None` leaves ordinary compilation in charge.
    fn lower_closed_region(
        &self,
        _source: &Graph,
    ) -> nxrt_ir::graph_rewrite::Result<Option<Graph>> {
        Ok(None)
    }

    /// Describe the complete Device work of an admitted private lowering, in
    /// execution order, without compiling kernels or allocating Device resources.
    /// Report only the recipe that Compile will use, excluding transfers at the
    /// outer region boundary. Return `None` if any lowered work is unknown.
    fn lowered_device_region_work(&self, _lowered: &Graph) -> Option<Vec<crate::KernelStructure>> {
        None
    }

    /// Optionally compile a claimed partition as one kernel with the graph's
    /// exact input/output order. Dynamic outputs require metadata-only shape
    /// resolution. Returning `None`
    /// leaves ordinary node compilation in charge. An error aborts the claim.
    fn compile_claimed_partition(
        &self,
        _graph: &Graph,
        _weights: &PartitionWeights<'_>,
    ) -> Result<Option<Box<dyn Kernel>>> {
        Ok(None)
    }

    /// Compile an explicit tensor region in this provider's existing context.
    /// The compiler validates the complete region before preparing artifacts.
    fn get_tensor_body_kernel(&self, request: TensorBodyRequest<'_>) -> Result<Box<dyn Kernel>> {
        Err(EpError::KernelFailed(format!(
            "provider '{}' has no tensor-body compiler for nodes {:?}; install a supporting graph compiler or select a provider with tensor-body compilation",
            self.name(),
            request.nodes
        )))
    }

    /// The `EPContext` node `source` key(s) this EP accepts for compiled-context
    /// dispatch. The keys come from the EP's own
    /// config/data — **never** hardcoded in loader/session dispatch. An empty
    /// list (the default) means the EP does not participate in `EPContext`
    /// (e.g. the pure-Rust CPU EP has no compile step).
    fn context_source_keys(&self) -> Vec<String> {
        Vec::new()
    }

    /// Produce the runtime [`EpContext`] for this EP's freshly compiled subgraph
    /// (the EPContext dump path calls this). Default: unsupported — an EP with no
    /// compile step returns [`EpError::UnsupportedContext`].
    fn save_context(&self) -> Result<EpContext<'static>> {
        Err(EpError::UnsupportedContext {
            ep: self.name().to_string(),
        })
    }

    /// Export the binary that owns this exact executable partition. Providers
    /// with graph-local contexts must use the pinned resource on the nodes.
    fn save_partition_context(
        &self,
        _graph: &Graph,
        _nodes: &[NodeId],
        _partition_name: &str,
    ) -> Result<EpContext<'static>> {
        self.save_context()
    }

    /// Explicitly replace the provider's active context. Session replay uses
    /// [`Self::bind_context`] to keep the executable local to its graph.
    /// Finish reading the payload before returning or retain an owned copy.
    fn load_context(&self, ctx: &EpContext<'_>) -> Result<()> {
        let _ = ctx;
        Err(EpError::UnsupportedContext {
            ep: self.name().to_string(),
        })
    }

    /// Bind one resolved binary to every node in `ctx.covered_nodes` in order.
    /// Return one private executable node per occurrence, preserving the exact
    /// boundary. Pin the binary's resources on those nodes without changing
    /// shared provider state. A failed session build can drop them all.
    /// The supplied byte slice may expire immediately after this callback.
    /// Asynchronous consumers must own any bytes they retain.
    /// Only the calling session's guard authorizes cross-session reuse of
    /// immutable artifacts. A provider can outlive or serve several sessions.
    fn bind_context(
        &self,
        _graph: &Graph,
        _ctx: &EpContext<'_>,
        _session: Option<&crate::SharedWeightSessionGuard>,
    ) -> Result<Vec<Node>> {
        Err(EpError::UnsupportedContext {
            ep: self.name().to_string(),
        })
    }

    /// Optional hardware capability and rate profile advertised by this EP for
    /// resource- and capability-aware placement planning. Returns `None` when
    /// the EP does not self-describe hardware rates/limits (the planner then
    /// uses caller-supplied or calibrated [`nxrt_cost_model::EpHardwareProfile`]s).
    fn hardware_profile(&self) -> Option<nxrt_cost_model::EpHardwareProfile> {
        None
    }

    /// Artifact isolation namespace used when storing compiled weights or
    /// multi-graph contexts in a [`crate::SharedWeightGroup`].
    fn shared_weight_namespace(&self) -> crate::shared_weights::EpArtifactNamespace {
        crate::shared_weights::EpArtifactNamespace::new(self.name(), self.device_id(), "")
    }

    /// Notify this EP that a session belonging to `group` is being built so it
    /// can bind to shared compiled weights or a multi-graph shared binary
    /// context (`QnnContext`-style weight sharing).
    fn attach_shared_weight_group(
        &self,
        _group: &crate::shared_weights::SharedWeightGroup,
    ) -> Result<()> {
        Ok(())
    }

    /// Group-aware counterpart to [`Self::prepare_static_constants`].
    ///
    /// When a session belongs to a [`crate::SharedWeightGroup`], the executor
    /// calls this hook with the content-addressed [`crate::WeightId`] of each
    /// constant input. Use [`crate::SharedWeightSessionGuard::get_or_compile_ep_weight`]
    /// to share the prepared artifact with siblings in this session's group.
    /// The default delegates to [`Self::prepare_static_constants`].
    fn prepare_shared_static_constants(
        &self,
        node: &Node,
        opset: u64,
        constant_inputs: &[bool],
        constants: &[Option<crate::KernelConstantInput<'_>>],
        _weight_ids: &[Option<crate::shared_weights::WeightId>],
        _session: &crate::shared_weights::SharedWeightSessionGuard,
    ) -> Result<Option<Arc<dyn Any + Send + Sync>>> {
        self.prepare_static_constants(node, opset, constant_inputs, constants)
    }
}

fn unsupported_owned_graph(ep: &str) -> EpError {
    EpError::KernelFailed(format!(
        "{ep}: executor-owned device graphs are not supported; use eager execution or implement exact owner and generation checks"
    ))
}

fn is_control_flow_or_sequence(node: &Node) -> bool {
    if !(node.domain().is_empty() || node.domain() == "ai.onnx") {
        return false;
    }
    matches!(
        node.op_type.as_str(),
        "If" | "Loop"
            | "Scan"
            | "SequenceEmpty"
            | "SequenceConstruct"
            | "SequenceInsert"
            | "SequenceErase"
            | "SequenceAt"
            | "SequenceLength"
            | "SplitToSequence"
            | "ConcatFromSequence"
    )
}

#[cfg(test)]
mod tests;
