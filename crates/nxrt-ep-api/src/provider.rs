//! The [`ExecutionProvider`] trait and its supporting types.

use std::any::Any;
use std::collections::HashSet;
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

/// Process-unique identity of one executor instance sharing an execution
/// provider.
///
/// A session may own several executors (base decode, decode-inline, MTP verify)
/// over the same `Arc<dyn ExecutionProvider>`. Provider-owned artifacts whose
/// lifetime follows an executor use this identity instead of graph-local
/// [`NodeId`]s, which collide across sibling executors.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ExecutorInstanceId(u64);

impl ExecutorInstanceId {
    /// Reserved identity for direct provider tests and callers that do not own a
    /// session executor.
    pub const UNSCOPED: Self = Self(0);

    /// Stable numeric representation for provider-owned maps and diagnostics.
    pub fn get(self) -> u64 {
        self.0
    }

    /// Reconstitute an identity stored in provider-owned atomic state.
    #[doc(hidden)]
    pub const fn from_raw(id: u64) -> Self {
        Self(id)
    }
}

/// Exact provider-instance label echoed through session artifact calls.
///
/// This is intentionally non-secret routing data, not a capability. The
/// provider validates it against its own private instance state so a session
/// cannot accidentally carry an artifact generation across provider rebuilds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExecutorArtifactProviderId(u64);

impl ExecutorArtifactProviderId {
    pub const UNSCOPED: Self = Self(0);

    #[doc(hidden)]
    pub const fn from_raw(id: u64) -> Self {
        Self(id)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Immutable route-residency input resolved before an executor compiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExecutorRouteResidencyConfig {
    /// Producer publication, telemetry, and request boundaries are forbidden.
    #[default]
    Disabled,
    /// Producer publication is permitted; finalization may still decline when
    /// the graph or provider artifacts cannot support route residency.
    Enabled,
}

/// Whether a kernel factory requires a session-issued executor scope.
///
/// Ordinary providers and kernels remain [`Unscoped`](Self::Unscoped). A
/// provider returns [`Required`](Self::Required) only for a factory that
/// publishes executor-generation-owned artifacts while compiling. Calling
/// [`ExecutionProvider::get_kernel`] for such a factory must fail clearly;
/// session compilation uses [`ExecutionProvider::get_kernel_for_executor`]
/// with the one capability issued for the executor generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExecutorKernelScope {
    #[default]
    Unscoped,
    Required,
}

/// Provider-supplied, non-authoritative policy data for one executor build.
///
/// This value deliberately contains no issuer, capability, proof, owner, or
/// generation. The session snapshots it into a private lifecycle value and is
/// the only crate that can turn a provider report into runnable readiness.
/// Providers must treat every executor/generation identifier received through
/// [`ExecutionProvider`] as untrusted routing data.
///
/// ```
/// use nxrt_ep_api::executor_artifacts::{
///     ExecutorArtifactPolicy, ExecutorArtifactProviderId, ExecutorRouteResidencyConfig,
/// };
/// use nxrt_ir::DeviceId;
///
/// let policy = ExecutorArtifactPolicy::new(
///     ExecutorArtifactProviderId::from_raw(1),
///     DeviceId::cpu(),
///     ExecutorRouteResidencyConfig::Disabled,
/// );
/// assert_eq!(policy.device(), DeviceId::cpu());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExecutorArtifactPolicy {
    provider: ExecutorArtifactProviderId,
    device: DeviceId,
    route_residency: ExecutorRouteResidencyConfig,
}

impl ExecutorArtifactPolicy {
    /// Describe immutable provider policy. This constructs data, not authority.
    pub const fn new(
        provider: ExecutorArtifactProviderId,
        device: DeviceId,
        route_residency: ExecutorRouteResidencyConfig,
    ) -> Self {
        Self {
            provider,
            device,
            route_residency,
        }
    }

    pub const fn provider(self) -> ExecutorArtifactProviderId {
        self.provider
    }

    pub const fn device(self) -> DeviceId {
        self.device
    }

    pub const fn route_residency(self) -> ExecutorRouteResidencyConfig {
        self.route_residency
    }
}

/// Process-unique generation label assigned by the session.
///
/// This is routing data, not an authority token. The constructor exists so the
/// session can carry its private checked counter through the public EP trait;
/// providers must validate it only against state already owned by the exact
/// provider instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExecutorArtifactGeneration(u64);

impl ExecutorArtifactGeneration {
    #[doc(hidden)]
    pub const fn from_raw(generation: u64) -> Self {
        Self(generation)
    }

    /// Stable numeric representation for diagnostics.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Monotonic executor-local epoch for concrete kernel/producer readiness.
///
/// The session advances this at the kernel-cache publication chokepoint whenever
/// any build, binding-preparation, or runtime-dispatch path creates a new
/// specialization. A provider that returns a pending proof is not called again
/// for the same epoch: another attempt requires a concrete compilation
/// transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExecutorArtifactReadinessEpoch(u64);

impl ExecutorArtifactReadinessEpoch {
    pub const INITIAL: Self = Self(0);

    pub const fn new(epoch: u64) -> Self {
        Self(epoch)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Typed reason provider-artifact finalization cannot yet reach a terminal
/// outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutorArtifactPending {
    /// A graph node that requires an execution-time producer has not published
    /// it for this executor yet.
    ProducerUnavailable { node: NodeId },
    /// Provider-specific readiness which is not represented by a graph node.
    ProviderReadiness { reason: String },
}

impl ExecutorArtifactPending {
    pub fn reason(&self) -> String {
        match self {
            Self::ProducerUnavailable { node } => {
                format!("producer for graph node {node:?} is not registered")
            }
            Self::ProviderReadiness { reason } => reason.clone(),
        }
    }
}

/// Provider-observed state for one artifact inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutorArtifactState {
    Disabled,
    Declined,
    Required,
    Pending(ExecutorArtifactPending),
}

/// Untrusted provider report for the current executor/generation/epoch.
///
/// This is intentionally data rather than a proof. A provider can report what
/// it observed, but only the session's private lifecycle state can validate the
/// echoed labels against immutable policy and turn it into runnable readiness.
///
/// A report has no public `Complete` state that an external caller can mint:
///
/// ```compile_fail
/// use nxrt_ep_api::executor_artifacts::ExecutorArtifactState;
///
/// let _forged = ExecutorArtifactState::Complete;
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutorArtifactReport {
    provider: ExecutorArtifactProviderId,
    executor: ExecutorInstanceId,
    generation: ExecutorArtifactGeneration,
    readiness: ExecutorArtifactReadinessEpoch,
    state: ExecutorArtifactState,
}

impl ExecutorArtifactReport {
    pub fn observed(
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        readiness: ExecutorArtifactReadinessEpoch,
        state: ExecutorArtifactState,
    ) -> Self {
        Self {
            provider,
            executor,
            generation,
            readiness,
            state,
        }
    }

    pub const fn provider(&self) -> ExecutorArtifactProviderId {
        self.provider
    }

    pub const fn executor(&self) -> ExecutorInstanceId {
        self.executor
    }

    pub const fn generation(&self) -> ExecutorArtifactGeneration {
        self.generation
    }

    pub const fn readiness(&self) -> ExecutorArtifactReadinessEpoch {
        self.readiness
    }

    pub fn into_state(self) -> ExecutorArtifactState {
        self.state
    }
}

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

/// Which captured device-graph slot an EP graph operation targets.
///
/// A decode EP historically owns exactly one captured graph (the `Primary`
/// slot): the shape-invariant M=1 decode step it replays every token. MTP
/// self-speculative decode adds a *second*, differently-shaped forward — the
/// fixed-width `M = k+1` verify step — that must be captured and replayed
/// independently of the M=1 step, because the two graphs bake different query
/// geometries and cannot share one slot without invalidating each other every
/// step (the empirically-measured `replays=0` MTP blocker; see
/// `gaff-mtp-graph-retain-capture-unsafe-blocker.md`). `Verify` names that
/// second slot so the executor can hold and replay both graphs by shape key on
/// the same EP/stream (one CUDA graph per shape, no per-step recapture).
///
/// EPs that support only a single captured graph (the historical behaviour)
/// accept `Primary` and reject `Verify`; the CUDA EP owns one
/// [`CudaGraphLifecycle`](../../nxrt_ep_cuda) per slot.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum DeviceGraphSlot {
    /// The shape-invariant M=1 decode graph (the only slot before MTP).
    #[default]
    Primary,
    /// The fixed-width `M = k+1` speculative verify graph.
    Verify,
}

impl DeviceGraphSlot {
    /// Number of distinct captured-graph slots. Used to size per-slot host
    /// capture-state arrays on the executor so `Primary` (M=1 decode) and
    /// `Verify` (M=k+1) graphs can coexist without clobbering each other.
    pub const COUNT: usize = 2;

    /// Dense array index for this slot (`Primary` = 0, `Verify` = 1). `Primary`
    /// is index 0 so the historical single-slot code path — which only ever
    /// touches `Primary` — maps to slot 0 and stays byte-identical.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            DeviceGraphSlot::Primary => 0,
            DeviceGraphSlot::Verify => 1,
        }
    }

    /// Reconstruct a slot from its wire/array index (`0` = `Primary`, `1` = `Verify`).
    #[inline]
    pub const fn from_index(index: u32) -> Option<Self> {
        match index {
            0 => Some(DeviceGraphSlot::Primary),
            1 => Some(DeviceGraphSlot::Verify),
            _ => None,
        }
    }
}

/// Immutable identity of one executor's device-graph namespace.
///
/// A provider may be shared by several sessions. The owner prevents one
/// executor's `Primary` or `Verify` graph from naming another executor's slot.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DeviceGraphOwner(u64);

impl DeviceGraphOwner {
    /// Mint a process-unique owner identity. Identities are never reused.
    pub fn new() -> Self {
        static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
        let owner = NEXT_OWNER
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .unwrap_or_else(|_| {
                panic!(
                    "device validation owner identity space exhausted; refusing to wrap and \
                     create an ABA collision"
                )
            });
        Self(owner)
    }

    /// Stable process-local numeric identity.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Reconstruct a non-zero owner identity across FFI.
    pub const fn from_raw(raw: u64) -> Option<Self> {
        if raw == 0 { None } else { Some(Self(raw)) }
    }
}

impl Default for DeviceGraphOwner {
    fn default() -> Self {
        Self::new()
    }
}

/// Immutable identity of one executor's deferred-validation namespace.
///
/// A provider may be shared by several sessions. Only the executor that opened
/// a validation generation, or an output binding carrying its exact token, may
/// consume that generation's result.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DeviceValidationOwner(u64);

impl DeviceValidationOwner {
    /// Mint a process-unique owner identity. Identities are never reused.
    pub fn new() -> Self {
        static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
        let owner = NEXT_OWNER
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .unwrap_or_else(|_| {
                panic!(
                    "device validation owner identity space exhausted; refusing to wrap and \
                     create an ABA collision"
                )
            });
        Self(owner)
    }

    /// Stable process-local numeric identity.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Default for DeviceValidationOwner {
    fn default() -> Self {
        Self::new()
    }
}

/// Setup-time proof that one deferred-validation owner is registered with an EP.
///
/// The provider-specific state is allocated only here. Submission paths borrow
/// this proof, so they neither look up an owner in a map nor clone a reference-
/// counted handle.
pub struct DeviceValidationRegistration {
    owner: DeviceValidationOwner,
    state: Box<dyn Any + Send + Sync>,
}

/// Opaque lease proving provider-owned executor artifacts are safe to use.
///
/// Providers with mutable reservation-backed artifacts return a lease that
/// remains live from the final health check through the last kernel or graph
/// launch. This closes the check-then-launch race with boundary-time artifact
/// transitions. Providers without mutable artifact state return `None`.
pub trait ExecutorArtifactUseGuard: Send + Sync {}

/// Provider-owned state retained by the session after it privately validates a
/// `Required` artifact report. The session stores the returned `Arc` in its
/// private executor state and in every baked graph requirement; there is no
/// public constructor, issuer, binder, proof resolver, or finalization path.
pub trait ExecutorArtifactRequirementState: Send + Sync {
    fn acquire_use(&self) -> Result<Box<dyn ExecutorArtifactUseGuard>>;
}

impl DeviceValidationRegistration {
    /// Construct a registration carrying provider-specific state.
    pub fn new<T>(owner: DeviceValidationOwner, state: T) -> Self
    where
        T: Any + Send + Sync,
    {
        Self {
            owner,
            state: Box::new(state),
        }
    }

    /// Registered owner identity.
    pub const fn owner(&self) -> DeviceValidationOwner {
        self.owner
    }

    /// Terminal retirement by the provider that registered this slot.
    /// A failed unregister can leave a live recipient on a device stream.
    /// Keep the exact slot and the provider that owns its code together.
    pub fn retire(self, provider: &Arc<dyn ExecutionProvider>) -> Result<()> {
        self.retire_with(
            provider,
            ExecutionProvider::unregister_device_validation_owner,
        )
    }

    /// For provider-internal registrations owned by a runtime directly.
    /// A successful callback certifies that no outstanding generation still
    /// needs this slot. Call only at final teardown, after any retry policy.
    pub fn retire_with<C: ?Sized + 'static>(
        mut self,
        context: &Arc<C>,
        unregister: impl FnOnce(&C, &mut Self) -> Result<()>,
    ) -> Result<()> {
        let owner = self.owner.get();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            unregister(context, &mut self)
        }));
        let source = match outcome {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(error)) => error,
            Err(payload) => {
                let reason = if let Some(text) = payload.downcast_ref::<String>() {
                    text.as_str()
                } else if let Some(text) = payload.downcast_ref::<&str>() {
                    *text
                } else {
                    // An unknown payload can itself panic on drop.
                    let _poisoned_payload = std::mem::ManuallyDrop::new(payload);
                    "non-string panic payload"
                };
                EpError::KernelFailed(format!("provider panicked during unregister: {reason}"))
            }
        };
        // There is no longer a caller that can retry retirement. Neither
        // the registration destructor nor provider teardown is safe here.
        let _quarantined = std::mem::ManuallyDrop::new((self, Arc::clone(context)));
        Err(EpError::Backend {
            operation: "unregister device validation owner",
            source: Box::new(ValidationRetirementError { owner, source }),
        })
    }

    /// Borrow provider-specific registration state.
    #[doc(hidden)]
    pub fn state<T: Any>(&self) -> Option<&T> {
        self.state.downcast_ref()
    }

    /// Mutably borrow provider-specific registration state during teardown.
    #[doc(hidden)]
    pub fn state_mut<T: Any>(&mut self) -> Option<&mut T> {
        self.state.downcast_mut()
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "validation owner {owner} and its provider context are quarantined until process exit, restart the provider process before retrying: {source}"
)]
struct ValidationRetirementError {
    owner: u64,
    #[source]
    source: EpError,
}

impl std::fmt::Debug for DeviceValidationRegistration {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DeviceValidationRegistration")
            .field("owner", &self.owner)
            .finish_non_exhaustive()
    }
}

/// Exact identity of one submitted deferred-validation generation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DeviceValidationToken {
    owner: DeviceValidationOwner,
    generation: u64,
}

impl DeviceValidationToken {
    /// Construct a provider-issued validation token.
    pub const fn new(owner: DeviceValidationOwner, generation: u64) -> Self {
        Self { owner, generation }
    }

    pub const fn owner(self) -> DeviceValidationOwner {
        self.owner
    }

    pub const fn generation(self) -> u64 {
        self.generation
    }
}

/// Host-only observation of one exact validation generation. Completion proves
/// all workspace users in that submission have finished, including helper-stream
/// dependencies. Nonzero flags are a completed failure, never reusable clean work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceValidationCompletion {
    /// The provider offers no nonblocking completion proof.
    Unavailable,
    Pending,
    Complete {
        flags: u32,
    },
}

/// Exact identity of one installed device-graph generation.
///
/// All replay, liveness, reset, and invalidation operations require this token.
/// Re-capture mints a new generation even for the same executor and slot.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DeviceGraphToken {
    owner: DeviceGraphOwner,
    slot: DeviceGraphSlot,
    generation: u64,
}

/// An executable for one sealed device graph installation on its originating
/// provider context. The caller must validate bindings and open any required
/// validation submission before replay. Retirement revokes this executable;
/// it must never replay a replacement installation.
pub trait DeviceGraphExecutable: Send + Sync {
    fn is_live(&self) -> bool;
    fn segment_count(&self) -> usize;
    fn replay_segment(&self, index: usize) -> Result<()>;
}

impl DeviceGraphToken {
    /// Construct a provider-issued installation token.
    pub const fn new(owner: DeviceGraphOwner, slot: DeviceGraphSlot, generation: u64) -> Self {
        Self {
            owner,
            slot,
            generation,
        }
    }

    pub const fn owner(self) -> DeviceGraphOwner {
        self.owner
    }

    pub const fn slot(self) -> DeviceGraphSlot {
        self.slot
    }

    pub const fn generation(self) -> u64 {
        self.generation
    }
}

/// Opaque, namespaced configuration passed to [`ExecutionProvider::initialize`].
#[derive(Clone, Debug, Default)]
pub struct EpConfig {
    /// Namespaced key/value options (e.g. `"cuda.arena_extend_strategy"`).
    pub options: std::collections::HashMap<String, String>,
}

/// One-way retirement intent. It requests actual backing release, never proves
/// completion or permits bypassing device fences and structured quarantine.
#[derive(Clone, Copy, Debug, Default)]
pub struct BufferRetirement {
    require_backing_release: bool,
}
impl BufferRetirement {
    /// Restore an escaped intent without allowing a stricter owner to become
    /// reusable. Raw ownership adapters must carry this with their owner.
    pub fn restore(self, buffer: &mut DeviceBuffer) {
        buffer.retirement.require_backing_release |= self.require_backing_release;
    }
    pub fn requires_backing_release(self) -> bool {
        self.require_backing_release
    }
}

/// An owning handle to a single device allocation.
///
/// # Ownership & lifetime
///
/// A `DeviceBuffer` is the **sole owner** of the allocation it names. It is
/// produced only by [`ExecutionProvider::allocate`] and released only by
/// [`ExecutionProvider::deallocate`], which consumes it *by value*. The owning
/// EP is both allocator and deallocator: the buffer records the [`DeviceId`]
/// (hence which EP instance) that may free it, so a buffer must never be handed
/// to a different EP. Ownership is unique — no two `DeviceBuffer`s ever alias
/// the same allocation.
///
/// # Owning representations
///
/// * **Raw owning** ([`DeviceBuffer::from_raw_parts`]) — an address plus size
///   and alignment. The EP is trusted to pair it with exactly one free. This is
///   what the CPU EP and adapter/plugin paths use.
/// * **Bound owning** ([`DeviceBuffer::from_owning_allocation`]) — the exact
///   [`OwningAllocation`] that minted the address, carrying its binding identity
///   and allocation generation. Final release goes back through that owner, so
///   a stale handle over a reused address cannot free anything, and a release
///   can never be attributed to the wrong mechanism.
/// * **Managed owning** ([`DeviceBuffer::from_managed_allocation`]) — the boxed
///   process-manager owner, retaining its physical allocation and settlement
///   token together. Reusable workspace loans carry the same box through this
///   handle and recover it with [`DeviceBuffer::into_bound_ownership`].
///
/// A bound buffer is still non-`Clone` and still has no `Drop`: the generation
/// is what makes the release safe, and the owner's own `Drop` quarantines
/// rather than frees.
///
/// # No `Drop`
///
/// `DeviceBuffer` deliberately does **not** implement [`Drop`]. Freeing device
/// memory generally needs the EP's context/stream (a CUDA context, an MLX
/// queue, an allocator arena) that this bare handle does not carry, so a silent
/// drop could not free correctly. Consequences:
/// * Dropping a `DeviceBuffer` without passing it to `deallocate` **leaks** the
///   allocation (a bound buffer instead quarantines it, so the bytes stay
///   accounted for). It can never *double-free*, which is the memory-safety
///   property we prioritize.
/// * The session layer owns the discipline of pairing every `allocate` with
///   exactly one `deallocate`. Higher layers may wrap this handle in an
///   RAII/`Arc` type that calls back into the EP; that policy lives above the
///   EP contract, not here.
///
/// # Access
///
/// The base address is reachable only through [`DeviceBuffer::as_ptr`]
/// (shared) and [`DeviceBuffer::as_mut_ptr`] (unique). Obtaining a pointer is
/// safe; *dereferencing* it is `unsafe` and valid only on host-accessible
/// devices ([`DeviceType::is_host_accessible`]) within the owning EP's context.
///
/// # Thread-safety
///
/// See the `Send`/`Sync` impls below for the exact invariant.
#[derive(Debug)]
pub struct DeviceBuffer {
    retirement: BufferRetirement,
    device: DeviceId,
    size: usize,
    align: usize,
    /// Non-null base address of the allocation. For CPU and MLX unified memory
    /// this is a dereferenceable host pointer; for CUDA/ROCm it is an opaque
    /// device address only meaningful inside the owning EP's context.
    ptr: NonNull<c_void>,
    /// Whether this handle *owns* the pointed-to allocation.
    ///
    /// [`BufferOwner::Owned`] (the default for [`DeviceBuffer::from_raw_parts`])
    /// is the original contract: the owning EP must free it exactly once in
    /// `deallocate`. [`BufferOwner::Bound`] carries the generation-checked
    /// owner instead of trusting the raw triple. Borrowed handles alias memory
    /// owned by *someone else*. Read-only aliases come from
    /// [`DeviceBuffer::from_borrowed_parts`]; exclusive writable aliases come
    /// from [`DeviceBuffer::from_borrowed_mut_parts`]. `deallocate` must **not**
    /// free either borrowed kind.
    owner: BufferOwner,
}

/// Provider proof that one exact allocation keeps the same physical backing
/// until its owning buffer is released. This borrows metadata; it neither owns
/// the allocation nor grants read/write access. A persistent consumer must also
/// retain the original allocation owner and obey invocation completion rules.
#[derive(Debug)]
pub struct StableInputBacking<'a> {
    buffer: &'a DeviceBuffer,
}

impl<'a> StableInputBacking<'a> {
    /// Certify the exact allocation selected by the provider.
    ///
    /// # Safety
    /// The provider must guarantee that the entire buffer's physical backing
    /// cannot be decommitted, remapped, or replaced until that buffer's actual
    /// owner releases it. This promise outlives this temporary proof. A stable
    /// virtual address or a fully committed snapshot is not sufficient.
    pub unsafe fn new(buffer: &'a DeviceBuffer) -> Self {
        Self { buffer }
    }

    /// Exact allocation descriptor covered by the provider's guarantee.
    pub fn buffer(&self) -> &'a DeviceBuffer {
        self.buffer
    }
}

/// Whether a [`DeviceBuffer`] owns the allocation it names, or merely borrows
/// (aliases) memory owned elsewhere.
#[derive(Debug)]
enum BufferOwner {
    /// This handle is the sole owner; the owning EP frees it in `deallocate`.
    Owned,
    /// This handle is the sole owner *and* carries the binding-issued owner
    /// that minted the address. Release consumes that owner, so it is validated
    /// against the binding identity and the allocation generation.
    Bound(Box<OwningAllocation>),
    /// Binding-issued ownership whose authority/process charges remain pinned
    /// until the Phase-4 structured release outcome settles.
    Managed(Box<ManagedAllocation>),
    /// This handle aliases foreign memory (e.g. an mmap). `deallocate` must be
    /// a no-op free; the real owner must outlive the buffer and every use of it.
    Borrowed,
    /// This handle has temporary exclusive write access to an allocation owned
    /// elsewhere. Deallocation remains a no-op.
    BorrowedMut,
}

impl DeviceBuffer {
    /// Wrap a raw device allocation in an owning handle.
    ///
    /// # Safety
    ///
    /// The caller (the owning EP) must guarantee all of:
    /// * `ptr` is non-null and points to the start of an allocation of at least
    ///   `size` bytes on `device`, aligned to at least `align` bytes.
    /// * The allocation was produced by `device`'s EP and will be freed exactly
    ///   once, only by returning this handle to that EP's `deallocate` (or via
    ///   an equivalent raw free of the pointer obtained from
    ///   [`DeviceBuffer::into_raw`]).
    /// * No other live `DeviceBuffer` aliases the same allocation.
    ///
    /// `align` must be a power of two (checked in debug builds).
    pub unsafe fn from_raw_parts(
        ptr: *mut c_void,
        device: DeviceId,
        size: usize,
        align: usize,
    ) -> Self {
        debug_assert!(align.is_power_of_two(), "alignment must be a power of two");
        Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr).expect("DeviceBuffer::from_raw_parts: null pointer"),
            retirement: BufferRetirement::default(),
            owner: BufferOwner::Owned,
        }
    }

    /// Wrap **foreign, borrowed** memory in a non-owning `DeviceBuffer`.
    ///
    /// Unlike [`DeviceBuffer::from_raw_parts`], the returned handle does **not**
    /// own the allocation: it aliases memory owned by someone else (for example
    /// a `memmap2::Mmap` over an on-disk weight file). This lets an EP reference
    /// initializer bytes zero-copy instead of allocating + copying them into
    /// fresh RAM.
    ///
    /// [`is_borrowed`](DeviceBuffer::is_borrowed) returns `true`, and the owning
    /// EP's `deallocate` must treat it as a **no-op free** (the guard checks
    /// `is_borrowed()`). [`into_raw`](DeviceBuffer::into_raw) still yields the
    /// raw pointer, but the caller must **not** free it.
    ///
    /// # Safety
    ///
    /// The caller must guarantee all of:
    /// * `ptr` is non-null and points to the start of a readable region of at
    ///   least `size` bytes on `device`, aligned to at least `align` bytes.
    /// * The memory is owned by another object (e.g. an mmap) that **outlives
    ///   this buffer and every use of it** (read via `as_ptr`). Nothing else may
    ///   free or unmap it while this handle or any alias derived from it lives.
    /// * The buffer is treated as **read-only**: it is never written through
    ///   (`as_mut_ptr` must not be used to mutate borrowed memory) and is never
    ///   passed to an EP's `deallocate` expecting a free — `deallocate` skips
    ///   the free for borrowed buffers.
    ///
    /// `align` must be a power of two (checked in debug builds).
    pub unsafe fn from_borrowed_parts(
        ptr: *mut c_void,
        device: DeviceId,
        size: usize,
        align: usize,
    ) -> Self {
        debug_assert!(align.is_power_of_two(), "alignment must be a power of two");
        Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr).expect("DeviceBuffer::from_borrowed_parts: null pointer"),
            retirement: BufferRetirement::default(),
            owner: BufferOwner::Borrowed,
        }
    }

    /// Wrap foreign memory in a non-owning, exclusively writable buffer handle.
    ///
    /// This is intended for persistent external output bindings: the real owner
    /// retains the allocation while an executor temporarily writes through this
    /// alias.
    ///
    /// # Safety
    ///
    /// The caller must guarantee all of:
    /// * `ptr` names a non-null writable allocation of at least `size` bytes on
    ///   `device`, aligned to at least `align` bytes.
    /// * The real owner outlives this handle and every operation using it.
    /// * No other writer accesses the allocation while this handle is live.
    /// * This handle is never used to free the allocation; `deallocate` treats
    ///   it as borrowed.
    pub unsafe fn from_borrowed_mut_parts(
        ptr: *mut c_void,
        device: DeviceId,
        size: usize,
        align: usize,
    ) -> Option<Self> {
        debug_assert!(align.is_power_of_two(), "alignment must be a power of two");
        Some(Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr)?,
            retirement: BufferRetirement::default(),
            owner: BufferOwner::BorrowedMut,
        })
    }

    /// Forbid retaining this allocation in an idle reuse cache on retirement.
    /// This is monotonic and does not authorize releasing borrowed memory or
    /// skipping pending-work barriers. Forward the original buffer to its EP.
    pub fn require_backing_release(&mut self) {
        self.retirement.require_backing_release = true;
    }
    pub fn requires_backing_release(&self) -> bool {
        self.retirement.requires_backing_release()
    }

    /// Whether this handle merely *borrows* (aliases) foreign memory rather than
    /// owning it. A borrowed buffer must never be freed by `deallocate`.
    pub fn is_borrowed(&self) -> bool {
        matches!(self.owner, BufferOwner::Borrowed | BufferOwner::BorrowedMut)
    }

    /// The span certified readable by [`Self::from_borrowed_parts`]. Writable
    /// external bindings certify capacity, not that any bytes were written.
    #[doc(hidden)]
    pub fn readable_alias_len(&self) -> Option<usize> {
        matches!(self.owner, BufferOwner::Borrowed).then_some(self.size)
    }

    /// Wrap a **binding-issued owning allocation** in a `DeviceBuffer`.
    ///
    /// The buffer's address, size, and alignment are taken from `owner`, so a
    /// bound buffer can never describe a different region than the owner it
    /// carries. Final release consumes that owner
    /// ([`into_bound_ownership`](Self::into_bound_ownership)), which matches the binding
    /// identity and the allocation generation before anything is freed: a stale
    /// handle over a reused device address is refused instead of freeing a live
    /// allocation.
    ///
    /// This is safe to call — the safety obligations were discharged when the
    /// binding issued (or adopted) the allocation.
    pub fn from_owning_allocation(owner: OwningAllocation, device: DeviceId) -> Self {
        let ptr = owner.as_ptr();
        let size = owner.len();
        let align = owner.alignment().max(1);
        Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr.as_ptr().cast::<c_void>())
                .expect("an owning allocation holds a non-null address"),
            retirement: BufferRetirement::default(),
            owner: BufferOwner::Bound(Box::new(owner)),
        }
    }

    /// Wrap a process-manager transaction result in a device buffer.
    ///
    /// The manager settlement token stays inseparable from physical ownership;
    /// consuming release must use [`into_bound_ownership`](Self::into_bound_ownership).
    /// Keep the existing box intact so reusable execution lanes do not allocate
    /// an ownership wrapper on every checkout.
    pub fn from_managed_allocation(owner: Box<ManagedAllocation>, device: DeviceId) -> Self {
        let ptr = owner.as_ptr();
        let size = owner.len();
        let align = owner.alignment().max(1);
        Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr.as_ptr().cast::<c_void>())
                .expect("a managed allocation holds a non-null address"),
            retirement: BufferRetirement::default(),
            owner: BufferOwner::Managed(owner),
        }
    }

    /// Whether this handle carries a binding-issued owner whose release is
    /// generation-validated.
    pub fn is_bound(&self) -> bool {
        matches!(self.owner, BufferOwner::Bound(_) | BufferOwner::Managed(_))
    }

    /// Borrow the binding-issued owner, for a bound capability call (commit,
    /// decommit, mapped-byte queries) that must be validated against the
    /// allocation generation.
    ///
    /// Returns `None` for raw-owning and borrowed buffers, which is how a
    /// generation-checked path fails closed on foreign memory.
    pub fn bound_owner(&self) -> Option<&OwningAllocation> {
        match &self.owner {
            BufferOwner::Bound(owner) => Some(owner),
            BufferOwner::Managed(owner) => Some(owner.owner_ref()),
            _ => None,
        }
    }

    /// Borrow process-manager ownership when this buffer carries it.
    pub fn managed_owner(&self) -> Option<&ManagedAllocation> {
        match &self.owner {
            BufferOwner::Managed(owner) => Some(owner),
            _ => None,
        }
    }

    /// Allocation-specific release settlement when this buffer is manager-owned.
    pub fn managed_settlement_wait(
        &self,
    ) -> Option<nxrt_memory_governor::AllocationSettlementWait> {
        self.managed_owner().map(ManagedAllocation::settlement_wait)
    }

    /// Consume the handle and recover its complete binding-issued ownership.
    /// Providers must read retirement intent before this final-release boundary.
    /// An adapter reconstructing a buffer must preserve that intent; the raw
    /// escape below returns it explicitly alongside the owner.
    ///
    /// This is the only way a bound buffer's ownership leaves the handle, and it
    /// is what a provider's `deallocate` calls before preparing or deferring the
    /// physical release. `Err` hands the buffer back untouched when it is not
    /// bound, so a caller that requires generation-checked release can refuse
    /// foreign memory without losing it.
    pub fn into_bound_ownership(self) -> std::result::Result<BoundBufferOwnership, Self> {
        match self.owner {
            BufferOwner::Bound(owner) => Ok(BoundBufferOwnership::Binding(owner)),
            BufferOwner::Managed(owner) => Ok(BoundBufferOwnership::Managed(owner)),
            owner => Err(Self { owner, ..self }),
        }
    }

    /// The device this allocation lives on (and whose EP must free it).
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Allocation size in bytes.
    pub fn len(&self) -> usize {
        self.size
    }

    /// Whether the allocation is zero-length.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Alignment (bytes) the base pointer was allocated to.
    pub fn alignment(&self) -> usize {
        self.align
    }

    /// Shared base pointer. Safe to obtain; dereferencing is `unsafe` and only
    /// sound on host-accessible devices within the owning EP's context.
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr()
    }

    /// Unique mutable base pointer. Requires `&mut self` so the borrow checker
    /// forbids two writers sharing one buffer — this is what makes the `Sync`
    /// impl sound (a shared `&DeviceBuffer` can never hand out a writable
    /// pointer through safe code).
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    /// Copy a prefix between buffers on the same host-visible device, allowing overlap.
    ///
    /// # Safety
    /// If a nonzero copy passes validation, both pointers must have provenance
    /// over the full copied ranges, with pending device work ordered before the
    /// copy. The source must be readable and the destination writable, without
    /// conflicting access during the copy. Rejected and zero-byte calls do not
    /// dereference either pointer.
    pub unsafe fn copy_from_host_buffer(
        &mut self,
        device: DeviceId,
        source: &Self,
        bytes: usize,
    ) -> Result<()> {
        if !device.is_host_accessible() || source.device() != device || self.device() != device {
            return Err(EpError::KernelFailed(format!(
                "host buffer copy on {device:?} cannot access {:?} -> {:?}; use the owning provider's device transfer",
                source.device(),
                self.device()
            )));
        }
        if bytes > source.len() || bytes > self.len() {
            return Err(EpError::KernelFailed(format!(
                "host buffer copy of {bytes} bytes exceeds src {} or dst {}; use a prefix within both buffers",
                source.len(),
                self.len()
            )));
        }
        if bytes == 0 {
            return Ok(());
        }
        if matches!(self.owner, BufferOwner::Borrowed) {
            return Err(EpError::KernelFailed(
                "host buffer copy destination is read-only; bind a writable buffer instead".into(),
            ));
        }
        // SAFETY: The caller supplies ordered, accessible storage; the length
        // and destination owner were checked above. Raw ranges may overlap.
        unsafe {
            std::ptr::copy(
                source.as_ptr().cast::<u8>(),
                self.as_mut_ptr().cast(),
                bytes,
            )
        };
        Ok(())
    }

    /// Consume the handle, returning the raw pointer *without* freeing it. For
    /// an owned buffer the caller assumes the single-free obligation from
    /// [`DeviceBuffer::from_raw_parts`]. For a **borrowed** buffer (see
    /// [`DeviceBuffer::from_borrowed_parts`]) the pointer must **not** be freed;
    /// check [`is_borrowed`](DeviceBuffer::is_borrowed) first if the caller
    /// intends to free. This pointer-only escape is for final raw release;
    /// reconstruction must use `into_raw_with_bound_ownership` to retain the
    /// one-way retirement intent too.
    ///
    /// # Panics
    ///
    /// For a **bound** buffer ([`DeviceBuffer::from_owning_allocation`]) this
    /// panics rather than silently downgrading generation-checked ownership to
    /// a bare address. Handing out the raw pointer alone would let a caller free
    /// it without matching the binding identity or the allocation generation —
    /// exactly the stale-pointer free the binding exists to prevent — while the
    /// owner it left behind would quarantine the same bytes. Use
    /// [`into_raw_with_bound_ownership`](Self::into_raw_with_bound_ownership) when the raw address
    /// *and* the owner are both wanted, or
    /// [`into_bound_ownership`](Self::into_bound_ownership) to take ownership back.
    pub fn into_raw(self) -> *mut c_void {
        assert!(
            !self.is_bound(),
            "DeviceBuffer::into_raw: this buffer carries a binding-issued owning allocation, so \
             returning the raw pointer alone would bypass binding-identity and allocation-\
             generation validation on release. Use into_raw_with_bound_ownership or into_bound_ownership."
        );
        self.ptr.as_ptr()
    }

    /// Consume the handle, returning the raw pointer **together with** the
    /// binding-issued owner when there is one.
    ///
    /// This is the explicit escape hatch [`into_raw`](Self::into_raw) refuses to
    /// be: the caller receives the address and the generation-checked ownership
    /// in the same step, so the release obligation travels with the pointer
    /// instead of being dropped on the floor. `None` means the buffer was raw
    /// owning or borrowed and the raw contract applies. The returned retirement
    /// intent must be restored if the caller reconstructs a buffer.
    pub fn into_raw_with_bound_ownership(
        self,
    ) -> (*mut c_void, Option<BoundBufferOwnership>, BufferRetirement) {
        let ptr = self.ptr.as_ptr();
        match self.owner {
            BufferOwner::Bound(owner) => (
                ptr,
                Some(BoundBufferOwnership::Binding(owner)),
                self.retirement,
            ),
            BufferOwner::Managed(owner) => (
                ptr,
                Some(BoundBufferOwnership::Managed(owner)),
                self.retirement,
            ),
            _ => (ptr, None, self.retirement),
        }
    }
}

/// Complete binding-issued ownership carried by a [`DeviceBuffer`].
#[derive(Debug)]
pub enum BoundBufferOwnership {
    Binding(Box<OwningAllocation>),
    /// Existing ownership wrapper, preserved across reusable execution loans.
    Managed(Box<ManagedAllocation>),
}

impl BoundBufferOwnership {
    pub fn owner(&self) -> &OwningAllocation {
        match self {
            Self::Binding(owner) => owner,
            Self::Managed(owner) => owner.owner_ref(),
        }
    }
}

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

/// Validated graph-local claims from one provider query. Classification is
/// recomputed after graph rewrites; arena IDs cannot be carried across scopes.
pub struct GraphKernelClaims(std::collections::HashSet<NodeId>);

impl GraphKernelClaims {
    pub fn query(provider: &(impl ExecutionProvider + ?Sized), graph: &Graph) -> Result<Self> {
        let mut nodes = std::collections::HashSet::new();
        for id in provider.claim_graph(graph)? {
            if graph.try_node(id).is_none() || !nodes.insert(id) {
                return Err(EpError::KernelFailed(format!(
                    "provider '{}' returned an invalid or duplicate whole-graph claim for node #{}; return each live node in this graph at most once",
                    provider.name(),
                    id.0,
                )));
            }
        }
        Ok(Self(nodes))
    }

    pub fn contains(&self, node: NodeId) -> bool {
        self.0.contains(&node)
    }
}

/// One graph-backed region offered by a provider before preparation. Node and
/// value IDs are relative to the source graph. The caller supplies provider
/// identity; the provider supplies its ordered runtime ports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRegionClaim {
    pub node_ids: Vec<NodeId>,
    pub input_values: Vec<ValueId>,
    pub output_values: Vec<ValueId>,
    /// Ordered work for this offer's private lowering, not the source nodes.
    /// `None` means unknown. An empty slice certifies no kernel work.
    /// Host estimates describe required-only compilation, not a program
    /// compiled with optional rewrites.
    /// Costing metadata never changes admission or the ordered ports.
    pub lowered_work: Option<Arc<[crate::KernelStructure]>>,
}

/// Compile an already selected Host offer without claiming unrelated nodes.
/// The returned node stays in source value coordinates and must carry the
/// provider's runtime artifact and a local opset if it introduces a new domain.
/// The existing partition executor owns I/O. Implementations must support
/// caller-sized outputs with independent storage, not borrowed output views.
pub trait HostRegionCompiler: Send + Sync {
    /// Opt in to automatic mixed placement with this exact Host fallback.
    /// Accepted static, typed offers must compile to unscoped artifacts with
    /// caller-sized buffers and their original ordered source ports.
    /// An absent fallback leaves the compiler available only for explicit offers.
    fn automatic_host_fallback(&self) -> Option<Arc<dyn ExecutionProvider>> {
        None
    }

    /// Certify that immutable Host buffers can be borrowed in either direction
    /// with this exact fallback instance. The allocating provider keeps ownership.
    /// The allocator relationship must remain stable for the lifetime of the plan.
    fn shares_host_buffers_with(&self, _fallback: &Arc<dyn ExecutionProvider>) -> bool {
        false
    }

    /// Offer storage for private fixed-width boundaries with this exact peer.
    /// Called only for plans admitting shared Host buffers. The session owns
    /// admission and retains one Host capacity grant per live allocation.
    fn shared_host_allocator(
        &self,
        _peer: &Arc<dyn ExecutionProvider>,
    ) -> Result<Option<Arc<dyn SharedHostAllocator>>> {
        Ok(None)
    }

    /// Apply the provider's configured selection preference after discovery.
    /// This does not change which offers are executable.
    fn prefers_automatic_host_offer(&self, _graph: &Graph, _claim: &SourceRegionClaim) -> bool {
        true
    }

    /// Describe the work of an offer compiled with required rewrites only.
    /// Do not read weight payloads, compile kernels, or substitute source
    /// estimates when private preparation cannot establish the work.
    fn required_host_work(
        &self,
        _graph: &Graph,
        _claim: &SourceRegionClaim,
    ) -> Result<Option<Arc<[crate::KernelStructure]>>> {
        Ok(None)
    }

    /// Offer a privately lowered graph for direct execution in the selected
    /// caller-bound region. The leaf must retain this registration's device,
    /// allocation and weight authorities. A decline keeps the artifact
    /// protocol. An error after selection must never reopen placement.
    fn prepare_native_region(
        &self,
        _graph: &Graph,
        _claim: &SourceRegionClaim,
        _context: &nxrt_ir::graph_rewrite::PassContext,
        _resources: Option<&Arc<crate::resources::ExecutionResources>>,
    ) -> Result<Option<PreparedHostRegion>> {
        Ok(None)
    }

    /// Preserve the prepared caller resource envelope exactly, or decline if
    /// this compiler cannot use it. Do not prepare replacement scopes for a
    /// partition inside an already admitted execution. The context carries the
    /// original initializer resolver, model path, and optional rewrite limits.
    fn compile_selected_host_region(
        &self,
        graph: &Graph,
        claim: &SourceRegionClaim,
        context: &nxrt_ir::graph_rewrite::PassContext,
        execution_resources: Option<&Arc<crate::resources::ExecutionResources>>,
    ) -> Result<Node>;
}

/// A private graph with its exact execution leaf and source-coordinate
/// boundary. The selected executor owns all mutable compiler products.
pub struct PreparedHostRegion {
    pub graph: Graph,
    pub leaf: Arc<dyn ExecutionProvider>,
}

impl SourceRegionClaim {
    /// Project graph-backed node kernels as singleton source regions.
    pub fn from_graph_kernels(
        provider: &(impl ExecutionProvider + ?Sized),
        graph: &Graph,
    ) -> Result<Vec<Self>> {
        let claims = GraphKernelClaims::query(provider, graph)?;
        if claims.0.is_empty() {
            return Ok(Vec::new());
        }
        graph.validate().map_err(|error| {
            EpError::KernelFailed(format!(
                "provider '{}' cannot project source region claims from invalid IR: {error:?}; repair graph dependencies before querying regions",
                provider.name()
            ))
        })?;
        let cache = nxrt_ir::GraphViewCache::build(graph).map_err(|error| {
            EpError::KernelFailed(format!(
                "provider '{}' cannot project source region claims: {error}; supply a valid source graph",
                provider.name()
            ))
        })?;
        let view = GraphView::new(graph, &cache);
        Ok(view
            .nodes()
            .filter(|&node| claims.contains(view.node_id(node)))
            .map(|node| Self::from_membership(&view, &[node], |member| member == node))
            .collect())
    }

    /// Discover region offers and check that each names live source members
    /// and well-formed ports. Offers may overlap; only selected claims must be
    /// disjoint. The caller must still check boundary coverage and scheduling
    /// for the selected cover. Pass the original model path and initializer
    /// resolver again when compiling a selected file-backed region.
    pub fn query(
        provider: &dyn ExecutionProvider,
        graph: &Graph,
        initializers: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
        model_path: Option<&std::path::Path>,
    ) -> Result<Vec<Self>> {
        Self::query_with_retained_regions(provider, graph, initializers, model_path, &[])
    }

    /// Let the provider propose new regions around indivisible, already
    /// selected source regions. The host still validates its complete cover.
    pub fn query_with_retained_regions(
        provider: &dyn ExecutionProvider,
        graph: &Graph,
        initializers: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
        model_path: Option<&std::path::Path>,
        retained: &[&[NodeId]],
    ) -> Result<Vec<Self>> {
        let claims = provider.claim_source_regions(graph, initializers, model_path, retained)?;
        for (index, claim) in claims.iter().enumerate() {
            claim.validate_source_ids(graph).map_err(|reason| {
                EpError::KernelFailed(format!(
                    "provider '{}' offered invalid source region #{index}: {reason}; return unique live members and ports from the supplied source graph",
                    provider.name(),
                ))
            })?;
        }
        Ok(claims)
    }

    pub(crate) fn validate_source_ids(&self, graph: &Graph) -> std::result::Result<(), String> {
        if self.node_ids.is_empty() {
            return Err("region has no source nodes".into());
        }
        let mut members = HashSet::with_capacity(self.node_ids.len());
        for &node in &self.node_ids {
            if graph.try_node(node).is_none() {
                return Err(format!("source node #{} does not exist", node.0));
            }
            if !members.insert(node) {
                return Err(format!("source node #{} is repeated", node.0));
            }
        }
        for (ports, is_output) in [(&self.input_values, false), (&self.output_values, true)] {
            let kind = if is_output { "output" } else { "input" };
            let mut seen = HashSet::with_capacity(ports.len());
            for &id in ports {
                let value = graph.try_value(id).ok_or_else(|| {
                    format!("{kind} value #{} does not exist in the source graph", id.0)
                })?;
                if !seen.insert(id) {
                    return Err(format!("{kind} value #{} is repeated", id.0));
                }
                let produced_inside = value.producer().is_some_and(|node| members.contains(&node));
                if produced_inside != is_output {
                    let expected = if is_output {
                        "must be produced by a region member"
                    } else {
                        "must be supplied from outside the region"
                    };
                    return Err(format!("{kind} value #{} {expected}", id.0));
                }
            }
        }
        Ok(())
    }

    /// Derive the ordered boundary of a known source node set, including
    /// external initializer operands and lexical captures.
    pub fn from_membership(
        view: &GraphView<'_>,
        nodes: &[NodeIndex],
        contains: impl Fn(NodeIndex) -> bool,
    ) -> Self {
        let mut inputs = Vec::new();
        let mut seen_inputs = HashSet::new();
        let mut outputs = Vec::new();
        let mut seen_outputs = HashSet::new();
        for &node in nodes {
            for input in view.node_dependencies(node) {
                if view
                    .producer(input)
                    .is_none_or(|producer| !contains(producer))
                    && seen_inputs.insert(input)
                {
                    inputs.push(view.value_id(input));
                }
            }
            for &output in view.node_outputs(node).iter().flatten() {
                let crosses_partition = view.dependent_nodes(output).any(|user| !contains(user));
                if (crosses_partition || view.value(output).is_graph_output())
                    && seen_outputs.insert(output)
                {
                    outputs.push(view.value_id(output));
                }
            }
        }
        Self {
            node_ids: nodes.iter().map(|&node| view.node_id(node)).collect(),
            input_values: inputs,
            output_values: outputs,
            lowered_work: None,
        }
    }
}

/// Artifact authority available to a graph compiler. Foreign ORT callbacks
/// are unscoped; native execution supplies its existing private namespace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraphKernelScope {
    #[default]
    Unscoped,
    Executor {
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    },
}

/// Native graph preparation authority. A graph may own new executor artifacts
/// while still executing with a logical state inventory inherited from a parent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphPreparationScope {
    pub artifacts: GraphKernelScope,
    pub inherits_node_state: bool,
}

/// Whole-graph compilation input for an explicitly claimed node.
/// Positional inputs retain ONNX slots; lexical captures follow them in stable
/// value-ID order. The graph includes every sibling and recursively nested body.
pub struct GraphKernelRequest<'a> {
    pub initializer_resolver: Option<&'a dyn nxrt_ir::graph_rewrite::InitializerResolver>,
    pub execution_resources: Option<&'a Arc<crate::resources::ExecutionResources>>,
    pub scope: GraphKernelScope,
    pub graph: &'a Graph,
    pub node: &'a Node,
    pub inputs: &'a [Option<ValueId>],
}

/// Required output ownership protocol for an independently compiled body.
/// A compiler must reject an unsupported protocol before preparing execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorBodyOutputStorage {
    CallerProvided,
    KernelOwned,
}

/// Explicit tensor computation region, with a runtime-only ordered input
/// boundary. Send the complete original graph for topology inspection; `nodes`
/// and `outputs` identify the closed body. Initializer declarations on `inputs`
/// are removed before compilation: selected expert slices are rebound per call,
/// never materialized as whole banks by a body compiler.
#[derive(Clone, Copy)]
pub struct TensorBodyRequest<'a> {
    pub initializer_resolver: Option<&'a dyn nxrt_ir::graph_rewrite::InitializerResolver>,
    pub execution_resources: Option<&'a Arc<crate::resources::ExecutionResources>>,
    pub output_storage: TensorBodyOutputStorage,
    pub scope: GraphKernelScope,
    pub graph: &'a Graph,
    pub nodes: &'a [NodeId],
    pub inputs: &'a [ValueId],
    pub outputs: &'a [ValueId],
}

impl TensorBodyRequest<'_> {
    /// Extract the source region with a fixed-width runtime boundary. Both
    /// native and plugin compilers consume this one preparation rule.
    pub fn isolate(&self) -> Result<Graph> {
        let mut boundary = self.inputs.to_vec();
        let captures = self.graph.captured_inputs_by_node();
        for &id in self.nodes {
            if let Some(node) = self.graph.try_node(id) {
                for value in node
                    .input_values()
                    .chain(captures.get(&id).into_iter().flatten().copied())
                {
                    if self.graph.is_constant_initializer(value) && !boundary.contains(&value) {
                        boundary.push(value);
                    }
                }
            }
        }
        let mut graph = self
            .graph
            .isolate_region(self.nodes, &boundary, self.outputs)
            .map_err(|error| EpError::KernelFailed(format!("compile tensor body: {error}")))?;
        // A constant dependency closes extraction without becoming a mutable
        // runtime input. Preserve its original owner; never read/materialize a
        // declaration that the caller explicitly rebinds at runtime.
        graph.set_inputs(self.inputs.to_vec());
        for value in self.inputs {
            graph.remove_initializer(*value);
            graph.remove_sparse_initializer(*value);
        }
        for &value in graph.inputs().iter().chain(graph.outputs()) {
            if graph
                .value(value)
                .tensor_dtype()
                .is_none_or(|dtype| dtype.bit_size() == 0)
            {
                return Err(EpError::KernelFailed(format!(
                    "tensor body boundary value {value:?} ({:?}) requires fixed-width tensor metadata, got {:?}; bind a supported numeric tensor boundary",
                    graph.value(value).name,
                    graph.value(value).dtype()
                )));
            }
        }
        Ok(graph)
    }
}

/// Whether the host may partition nested bodies before querying their owner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NestedGraphPolicy {
    /// Each scope may independently claim and fuse its nodes.
    #[default]
    PartitionIndependently,
    /// Keep nested source operators intact for their owning graph compiler.
    /// Unsupported owning graphs remain unclaimed; this does not promise a
    /// separate leaf partition inside an otherwise unsupported owner.
    PreserveForOwner,
}

/// An in-process root Host program, or a coverage decline. Build failures
/// retain their original error type.
pub type HostRootBuildResult = std::result::Result<
    Option<Box<dyn std::any::Any + Send>>,
    Box<dyn std::error::Error + Send + Sync>,
>;

/// Whether discovery should attempt partial regions for this Host invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostRegionSearch {
    Cover,
    /// Only prepare a candidate if one region covers the complete source,
    /// for adoption by the session rather than use as an unscoped kernel.
    CompleteGraph,
}

impl dyn GraphKernelCompiler + '_ {
    /// Ask the selected provider for one complete source claim and compile it
    /// with the same execution context. A composite can retain its own identity
    /// while a compile-only facade can supply a private execution leaf.
    pub fn compile_complete_host_root(
        &self,
        graph: &Graph,
        leaf: Arc<dyn ExecutionProvider>,
        context: &nxrt_ir::graph_rewrite::PassContext,
        execution_resources: Option<&Arc<crate::resources::ExecutionResources>>,
    ) -> HostRootBuildResult {
        let storage = TensorBodyOutputStorage::KernelOwned;
        let scope = GraphKernelScope::Unscoped;
        let offers = self.claim_host_regions(
            graph,
            leaf.as_ref(),
            &[],
            storage,
            scope,
            HostRegionSearch::CompleteGraph,
        )?;
        let [claim] = offers.as_slice() else {
            return Ok(None);
        };
        if claim.node_ids.len() != graph.num_nodes() {
            return Ok(None);
        }
        let cache = nxrt_ir::GraphViewCache::build(graph).map_err(|error| {
            EpError::KernelFailed(format!(
                "cannot verify the whole Host source offer for {}: {error}. Provide a valid source graph", leaf.name()
            ))
        })?;
        let view = GraphView::new(graph, &cache);
        if !crate::source_region::SourceRegionView::new(&view).exact_source_ports(claim) {
            return Err(EpError::KernelFailed(format!(
                "the whole Host offer for {} does not match the source graph boundary. Supply an exact closed offer", leaf.name()
            )).into());
        }
        // The claim covers node dependencies, while the root program also
        // serves session ports forwarded directly from inputs or initializers.
        self.compile_root_host_program(
            TensorBodyRequest {
                initializer_resolver: context.initializer_resolver(),
                execution_resources,
                output_storage: storage,
                scope,
                graph,
                nodes: &claim.node_ids,
                inputs: graph.inputs(),
                outputs: graph.outputs(),
            },
            leaf,
            context,
        )
    }
}

/// Optional whole-graph compiler injected by the host runtime. The provider
/// supplies an owned leaf execution context; a compiler must never reconstruct
/// allocators, workspace domains or memory authorities from configuration.
pub trait GraphKernelCompiler: Send + Sync {
    fn nested_graph_policy(&self) -> NestedGraphPolicy {
        NestedGraphPolicy::PreserveForOwner
    }

    /// Read-only capability query over the complete graph. Do not construct an
    /// executor or allocate provider artifacts during discovery.
    fn claim_graph(
        &self,
        graph: &Graph,
        leaf_provider: &dyn ExecutionProvider,
    ) -> Result<Vec<NodeId>>;

    /// Discover closed source-coordinate Host regions for a compile-only
    /// facade. Use the same private preparation and caller-output admission
    /// as `compile_tensor_body`. Discovery must not compile or publish artifacts.
    fn claim_host_regions(
        &self,
        _graph: &Graph,
        _leaf_provider: &dyn ExecutionProvider,
        _retained: &[&[NodeId]],
        _output_storage: TensorBodyOutputStorage,
        _scope: GraphKernelScope,
        _search: HostRegionSearch,
    ) -> Result<Vec<SourceRegionClaim>> {
        Ok(Vec::new())
    }

    /// Identify source inputs the selected Host compiler can retain as
    /// immutable initializers, borrowing the exact admitted backing. The
    /// caller supplies candidates it has proved private to the region. The
    /// returned IDs must be a subset of those candidates and of the original
    /// request's ordered inputs. The caller can omit them from runtime slots
    /// only after validating the full source claim. Do not copy weights or
    /// construct an executor here.
    fn retained_host_initializers(
        &self,
        _request: &TensorBodyRequest<'_>,
        _leaf_provider: &dyn ExecutionProvider,
        _candidates: &[ValueId],
    ) -> Result<Vec<ValueId>> {
        Ok(Vec::new())
    }

    /// Compile a selected, stateless Host region with the storage contract
    /// used when offering it. Respect the caller's rewrite limits and keep
    /// the enclosing resource envelope unchanged.
    fn compile_host_region(
        &self,
        request: TensorBodyRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
        _pass_context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> Result<Box<dyn Kernel>> {
        self.compile_tensor_body(request, leaf_provider)
    }

    /// Authorize direct Native execution of the prepared region. This is
    /// separate from work estimation. A custom compiler can require its
    /// own kernel even when it can describe the graph for pricing.
    fn prepare_routed_host_region(
        &self,
        _request: TensorBodyRequest<'_>,
        _leaf: &dyn ExecutionProvider,
    ) -> Result<Option<Graph>> {
        Ok(None)
    }

    /// Return the private body on which the leaf may report work when
    /// compiling the same request with required rewrites only. Return `None`
    /// if its lowered geometry cannot be established during discovery.
    fn prepare_required_host_work(
        &self,
        _request: TensorBodyRequest<'_>,
        _leaf_provider: &dyn ExecutionProvider,
    ) -> Result<Option<Graph>> {
        Ok(None)
    }

    /// Compile one whole, unscoped Host graph for adoption as the session's
    /// root program. The opaque result is not a region kernel. `None` means no
    /// compatible whole program was admitted; build failures retain their
    /// typed cause and must not be retried on a fallback provider.
    fn compile_root_host_program(
        &self,
        _request: TensorBodyRequest<'_>,
        _leaf_provider: Arc<dyn ExecutionProvider>,
        _pass_context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> HostRootBuildResult {
        Ok(None)
    }

    /// Compile an explicitly requested, no-owner tensor body. This is distinct
    /// from claiming a control-flow node; do not manufacture a synthetic owner.
    /// Use the supplied leaf context and its existing allocation authorities.
    fn compile_tensor_body(
        &self,
        request: TensorBodyRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
    ) -> Result<Box<dyn Kernel>> {
        Err(EpError::KernelFailed(format!(
            "provider '{}' graph compiler does not compile tensor body nodes {:?}; implement compile_tensor_body or select a compiler with this capability",
            leaf_provider.name(),
            request.nodes
        )))
    }

    fn compile(
        &self,
        request: GraphKernelRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>>;
}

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
    manager: nxrt_memory_governor::ProcessMemoryManager,
}
impl HostPayloadFunding {
    /// Providers must supply the authority and manager retained by their actual
    /// ordinary-buffer owner, rather than a separately configured budget.
    pub fn new(
        authority: nxrt_memory_governor::MemoryAuthorityId,
        manager: nxrt_memory_governor::ProcessMemoryManager,
    ) -> Self {
        Self { authority, manager }
    }
    /// Both identities must match; either alone is insufficient funding proof.
    pub fn matches(
        &self,
        authority: nxrt_memory_governor::MemoryAuthorityId,
        manager: &nxrt_memory_governor::ProcessMemoryManager,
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
    /// during CreateEp and passes their values to initialize. Shared device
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

    /// Begin recording the supplied, already-compiled kernel sequence into a
    /// device graph. EPs without graph support reject the request.
    fn begin_device_graph_capture(&self, _kernels: &[&dyn Kernel]) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{}: device graph capture is not supported",
            self.name()
        )))
    }

    /// End device-graph capture and install the resulting executable.
    fn end_device_graph_capture(&self) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{}: device graph capture is not supported",
            self.name()
        )))
    }

    /// Abort an in-progress device-graph capture, returning the stream and
    /// lifecycle to a clean idle state so a subsequent [`reset_device_graph`]
    /// succeeds. Called on the error path of segmented capture when a node
    /// fails mid-record: the capture must always be ended before reset, so the
    /// stream is not left wedged in capture mode. EPs without device graphs have
    /// nothing to abort.
    ///
    /// [`reset_device_graph`]: ExecutionProvider::reset_device_graph
    fn abort_device_graph_capture(&self) -> Result<()> {
        Ok(())
    }

    /// Replay the installed device graph.
    ///
    /// When the EP holds multiple captured **segments** (segmented capture), this
    /// replays every installed segment in capture order. For the single-graph
    /// fast path (one whole-subgraph capture) that is exactly the one graph.
    fn replay_device_graph(&self) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{}: device graph replay is not supported",
            self.name()
        )))
    }

    /// Replay one captured **segment** by its zero-based capture-order index.
    ///
    /// Segmented capture claims a whole subgraph even when only parts are
    /// device-graph capturable: the executor captures each maximal capturable
    /// run as its own segment and, at replay time, launches the segment graphs
    /// in order while running the non-capturable seam nodes eagerly in between.
    /// EPs without segmented graph support reject the request.
    fn replay_device_graph_segment(&self, _index: usize) -> Result<()> {
        Err(EpError::KernelFailed(format!(
            "{}: segmented device graph replay is not supported",
            self.name()
        )))
    }

    /// Destroy any installed device graph before its referenced buffers move or
    /// are released.
    fn reset_device_graph(&self) -> Result<bool> {
        Ok(false)
    }

    /// Slot-parameterized [`begin_device_graph_capture`]. The default routes the
    /// [`DeviceGraphSlot::Primary`] slot to the single-slot method and rejects
    /// any other slot, so EPs that own only one captured graph are unchanged.
    /// Multi-slot EPs (the CUDA EP) override this to record into the named slot.
    ///
    /// [`begin_device_graph_capture`]: ExecutionProvider::begin_device_graph_capture
    fn begin_device_graph_capture_in(
        &self,
        slot: DeviceGraphSlot,
        kernels: &[&dyn Kernel],
    ) -> Result<()> {
        match slot {
            DeviceGraphSlot::Primary => self.begin_device_graph_capture(kernels),
            other => Err(unsupported_graph_slot(self.name(), other)),
        }
    }

    /// Slot-parameterized [`end_device_graph_capture`].
    ///
    /// [`end_device_graph_capture`]: ExecutionProvider::end_device_graph_capture
    fn end_device_graph_capture_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        match slot {
            DeviceGraphSlot::Primary => self.end_device_graph_capture(),
            other => Err(unsupported_graph_slot(self.name(), other)),
        }
    }

    /// Slot-parameterized [`abort_device_graph_capture`].
    ///
    /// [`abort_device_graph_capture`]: ExecutionProvider::abort_device_graph_capture
    fn abort_device_graph_capture_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        match slot {
            DeviceGraphSlot::Primary => self.abort_device_graph_capture(),
            other => Err(unsupported_graph_slot(self.name(), other)),
        }
    }

    /// Slot-parameterized [`replay_device_graph`].
    ///
    /// [`replay_device_graph`]: ExecutionProvider::replay_device_graph
    fn replay_device_graph_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        match slot {
            DeviceGraphSlot::Primary => self.replay_device_graph(),
            other => Err(unsupported_graph_slot(self.name(), other)),
        }
    }

    /// Slot-parameterized [`replay_device_graph_segment`].
    ///
    /// [`replay_device_graph_segment`]: ExecutionProvider::replay_device_graph_segment
    fn replay_device_graph_segment_in(&self, slot: DeviceGraphSlot, index: usize) -> Result<()> {
        match slot {
            DeviceGraphSlot::Primary => self.replay_device_graph_segment(index),
            other => Err(unsupported_graph_slot(self.name(), other)),
        }
    }

    /// Slot-parameterized [`reset_device_graph`]. A multi-slot EP resets only the
    /// named slot, leaving the other slot's installed graph intact.
    ///
    /// [`reset_device_graph`]: ExecutionProvider::reset_device_graph
    fn reset_device_graph_in(&self, slot: DeviceGraphSlot) -> Result<bool> {
        match slot {
            DeviceGraphSlot::Primary => self.reset_device_graph(),
            // No graph is ever installed in a non-Primary slot on a single-slot
            // EP, so there is nothing to reset (mirrors `reset_device_graph`'s
            // "no graph" return rather than erroring, so unconditional
            // per-slot reset sweeps are safe on every EP).
            DeviceGraphSlot::Verify => Ok(false),
        }
    }

    /// Whether the named slot currently holds a replayable installed graph
    /// executable.
    ///
    /// The executor uses this as a pre-replay liveness check: an installed graph
    /// can be reset out-of-band (e.g. a kernel-variant eviction retires kernels
    /// baked into a captured graph and resets its slot) while the executor's
    /// host-side capture signature/schedule stays live. Replaying an emptied slot
    /// would hard-error; querying this first lets the executor detect the
    /// desync and re-warm/re-capture gracefully instead.
    ///
    /// The default reports `true` ("assume present, replay as usual") so EPs that
    /// never lose an installed graph out-of-band keep their existing behavior;
    /// only EPs whose slots can be emptied out-of-band (the CUDA EP) override this
    /// with the real per-slot check.
    fn has_device_graph_in(&self, slot: DeviceGraphSlot) -> Result<bool> {
        let _ = slot;
        Ok(true)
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

    /// Seal a completed installation and retain direct access for the host
    /// scheduler. A sealed installation can no longer accept segments.
    /// `None` keeps legacy token replay. Resetting the token still revokes a
    /// retained executable and lets the provider release its pinned resources.
    fn retain_owned_device_graph_executable(
        &self,
        _token: DeviceGraphToken,
    ) -> Result<Option<Arc<dyn DeviceGraphExecutable>>> {
        Ok(None)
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
        _governor: &dyn nxrt_memory_governor::MemoryGovernor,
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

    fn requires_exclusive_graph_claim(&self) -> bool {
        false
    }

    /// Require closed region offers when placing ordinary source graph work.
    /// The planner must not use standalone kernel capability as a substitute
    /// for an offer. Direct dispatch and executor artifacts have separate
    /// contracts. Legacy leaf providers leave this unset.
    fn requires_closed_source_regions(&self) -> bool {
        false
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

    /// Attempt a complete Host root for this candidate alone, without external fallback
    /// or restored EP contexts. The caller may be probing an ordered list;
    /// an accepted program must execute the whole graph on this provider's
    /// context. Prepare a private candidate and retain the source graph's
    /// ordered public ports. Return `Ok(None)` when there is no complete
    /// offer; a failure compiling an
    /// accepted offer is an error. Return only a program from the supplied
    /// compiler using the original execution context; any other artifact is
    /// rejected. A wrapper must not delegate in a way that bypasses its own
    /// placement or admission policy. This hook is not used in mixed placement.
    /// When resources are supplied, the root must retain that exact prepared
    /// envelope rather than reconstructing its scopes or allocation owner.
    /// The owned reference lets a composite lend its exact registration to
    /// the injected compiler without copying caches or rebuilding a facade.
    fn try_compile_host_root(
        self: Arc<Self>,
        _graph: &Graph,
        _compiler: &dyn GraphKernelCompiler,
        _context: &nxrt_ir::graph_rewrite::PassContext,
        _execution_resources: Option<&Arc<crate::resources::ExecutionResources>>,
    ) -> HostRootBuildResult {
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

/// Error for a graph-slot operation on an EP that does not own that slot.
fn unsupported_graph_slot(ep: &str, slot: DeviceGraphSlot) -> EpError {
    EpError::KernelFailed(format!(
        "{ep}: device graph slot {slot:?} is not supported (this EP owns only the Primary slot)"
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
mod tests {
    use super::*;

    #[test]
    fn validation_retirement_keeps_only_the_unresolved_slot_and_context() {
        let context = Arc::new(());
        let retired = Arc::new(());
        let pending = Arc::new(());
        let registration = |slot: &Arc<()>| {
            DeviceValidationRegistration::new(DeviceValidationOwner::new(), Arc::clone(slot))
        };
        registration(&retired)
            .retire_with(&context, |_, _| Ok(()))
            .unwrap();
        assert_eq!(Arc::strong_count(&context), 1);
        assert_eq!(Arc::strong_count(&retired), 1);

        let slot = registration(&pending);
        let id = slot.owner().get();
        let error = slot
            .retire_with(&context, |_, _| Err(EpError::NotInitialized))
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains(&format!("validation owner {id} ")),
            "{message}"
        );
        assert!(
            message.contains("quarantined until process exit"),
            "{message}"
        );
        let cause = std::error::Error::source(&error).unwrap().source().unwrap();
        assert!(matches!(
            cause.downcast_ref::<EpError>(),
            Some(EpError::NotInitialized)
        ));
        assert_eq!(Arc::strong_count(&pending), 2);
        assert_eq!(Arc::strong_count(&context), 2);
        assert_eq!(Arc::strong_count(&retired), 1);
    }

    #[test]
    fn source_region_checks_members_and_ports_without_reordering_them() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, vec![]);
        let midpoint = graph.create_value(DataType::Float32, vec![]);
        let output = graph.create_value(DataType::Float32, vec![]);
        graph.add_input(input);
        graph.set_outputs(vec![midpoint, output]);
        let first = graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![midpoint],
        ));
        let second = graph.insert_node(Node::new(
            NodeId(0),
            "Neg",
            vec![Some(midpoint)],
            vec![output],
        ));
        let claim = SourceRegionClaim {
            node_ids: vec![first, second],
            input_values: vec![input],
            output_values: vec![output, midpoint],
            lowered_work: None,
        };
        assert!(claim.validate_source_ids(&graph).is_ok());
        assert_eq!(claim.output_values, [output, midpoint]);

        let duplicate = SourceRegionClaim {
            node_ids: vec![first, first],
            ..claim.clone()
        };
        assert!(
            duplicate
                .validate_source_ids(&graph)
                .unwrap_err()
                .contains("repeated")
        );
        let foreign_output = SourceRegionClaim {
            node_ids: vec![first],
            ..claim.clone()
        };
        assert!(
            foreign_output
                .validate_source_ids(&graph)
                .unwrap_err()
                .contains("output")
        );
        let stale = SourceRegionClaim {
            input_values: vec![ValueId(u32::MAX)],
            ..claim
        };
        assert!(
            stale
                .validate_source_ids(&graph)
                .unwrap_err()
                .contains("does not exist")
        );
    }

    #[test]
    fn host_buffer_copy_rejects_unwritable_or_foreign_storage_without_writing() {
        let bytes = [0x12_u8, 0x34];
        let output = [0x56_u8, 0x78];
        let device = DeviceId::cpu();
        // SAFETY: Both CPU arrays stay live and both handles are read-only.
        let (source, mut target) = unsafe {
            (
                DeviceBuffer::from_borrowed_parts(
                    bytes.as_ptr().cast_mut().cast(),
                    device,
                    bytes.len(),
                    1,
                ),
                DeviceBuffer::from_borrowed_parts(
                    output.as_ptr().cast_mut().cast(),
                    device,
                    output.len(),
                    1,
                ),
            )
        };
        // SAFETY: None of these calls passes the checks for a nonzero copy.
        unsafe {
            target.copy_from_host_buffer(device, &source, 0).unwrap();
            let error = target
                .copy_from_host_buffer(device, &source, bytes.len())
                .unwrap_err();
            assert!(error.to_string().contains("read-only"));
            let error = target
                .copy_from_host_buffer(DeviceId::cuda(0), &source, bytes.len())
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("owning provider's device transfer")
            );
        }
        assert_eq!(output, [0x56, 0x78]);
    }

    #[test]
    fn host_buffer_copy_checks_both_device_ids_before_writing() {
        let device = DeviceId::cpu();
        let foreign = DeviceId::new(DeviceType::Cpu, 1);
        for (source_id, target_id) in [(foreign, device), (device, foreign)] {
            let bytes = [0x12_u8, 0x34];
            let mut output = [0x56_u8, 0x78];
            // SAFETY: Both logical CPU IDs use accessible Host test storage.
            // The arrays stay live and the destination is exclusively writable.
            let (source, mut target) = unsafe {
                (
                    DeviceBuffer::from_borrowed_parts(
                        bytes.as_ptr().cast_mut().cast(),
                        source_id,
                        bytes.len(),
                        1,
                    ),
                    DeviceBuffer::from_borrowed_mut_parts(
                        output.as_mut_ptr().cast(),
                        target_id,
                        output.len(),
                        1,
                    )
                    .unwrap(),
                )
            };
            // SAFETY: The live arrays have valid provenance and do not alias.
            let error =
                unsafe { target.copy_from_host_buffer(device, &source, bytes.len()) }.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("owning provider's device transfer")
            );
            assert_eq!(output, [0x56, 0x78]);
        }
    }

    fn _assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn backing_release_intent_survives_raw_escape_and_cannot_be_cleared() {
        let mut buffer = host_alloc(32, 1);
        assert!(!buffer.requires_backing_release());
        buffer.require_backing_release();
        let buffer = buffer
            .into_bound_ownership()
            .expect_err("raw owner remains intact");
        assert!(buffer.requires_backing_release());
        let (ptr, owner, retirement) = buffer.into_raw_with_bound_ownership();
        assert!(owner.is_none());
        assert!(retirement.requires_backing_release());
        // SAFETY: reconstruct the exact unique raw allocation just escaped.
        let mut restored = unsafe { DeviceBuffer::from_raw_parts(ptr, DeviceId::cpu(), 32, 1) };
        retirement.restore(&mut restored);
        BufferRetirement::default().restore(&mut restored);
        assert!(
            restored.requires_backing_release(),
            "a weaker intent cannot re-enable reuse"
        );
        let ptr = restored.into_raw();
        // SAFETY: host_alloc leaked this exact Box<[u8]>; release exactly once.
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                ptr.cast::<u8>(),
                32,
            )));
        }

        let mut storage = [7u8; 8];
        // SAFETY: storage remains live and exclusively borrowed through retirement.
        let mut borrowed = unsafe {
            DeviceBuffer::from_borrowed_mut_parts(
                storage.as_mut_ptr().cast(),
                DeviceId::cpu(),
                8,
                1,
            )
        }
        .unwrap();
        borrowed.require_backing_release();
        assert!(
            borrowed.is_borrowed(),
            "retirement intent never grants ownership"
        );
        assert!(borrowed.into_bound_ownership().is_err());
        assert_eq!(storage, [7; 8]);
    }

    /// Leak a boxed byte slice as a stand-in host allocation.
    fn host_alloc(size: usize, align: usize) -> DeviceBuffer {
        let boxed = vec![0u8; size].into_boxed_slice();
        let ptr = Box::into_raw(boxed) as *mut c_void;
        // SAFETY: `ptr` is a valid, unique, non-null allocation of `size` bytes
        // on the host, aligned to the allocator's guarantee (>= 1); we treat the
        // CPU EP as its owner and free it exactly once in `host_free`.
        unsafe { DeviceBuffer::from_raw_parts(ptr, DeviceId::cpu(), size, align) }
    }

    fn host_free(buf: DeviceBuffer) {
        let size = buf.len();
        let ptr = buf.into_raw() as *mut u8;
        // SAFETY: reconstruct the exact `Box<[u8]>` leaked in `host_alloc` so it
        // is freed once. `into_raw` consumed the handle, so no alias remains.
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, size)));
        }
    }

    #[test]
    fn workspace_upgrade_attempts_follow_owner_identity_and_keep_errors_visible() {
        struct Refuse {
            calls: std::sync::atomic::AtomicUsize,
            error: std::sync::atomic::AtomicBool,
        }
        impl SynchronousHostWorkspace for Refuse {
            fn try_upgrade(
                &self,
                _: &mut Option<WorkspaceAllocation>,
                _: u64,
                _: usize,
                _: MemoryRole,
            ) -> Result<bool> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                if self.error.load(Ordering::Relaxed) {
                    return Err(EpError::KernelFailed("injected context failure".into()));
                }
                Ok(false)
            }
            fn replace_tight(
                &self,
                _: &mut Option<WorkspaceAllocation>,
                _: u64,
                _: usize,
                _: MemoryRole,
            ) -> Result<WorkspaceAllocation> {
                panic!("attempt suppression must not request mandatory replacement")
            }
        }
        fn demand(bytes: u64, alignment: usize) -> crate::HostAdmissionRequirement {
            crate::HostAdmissionRequirement::new(crate::WorkspaceRequirement {
                capacity: crate::CapacityRange::exact(bytes),
                alignment,
                lifetime: crate::WorkspaceLifetime::StepScoped,
            })
            .unwrap()
        }
        fn release(workspace: WorkspaceAllocation) {
            let BoundBufferOwnership::Binding(owner) =
                workspace.into_buffer().into_bound_ownership().unwrap()
            else {
                panic!("real binding owner required")
            };
            assert!(owner.release_now().unwrap().is_complete());
        }
        let binding = host_binding();
        let allocate = || {
            WorkspaceAllocation::new(DeviceBuffer::from_owning_allocation(
                binding.allocate_owning(16, 16).unwrap(),
                DeviceId::cpu(),
            ))
        };
        let mut current = Some(allocate());
        let first = current.as_ref().unwrap().bound_owner().unwrap().identity();
        let service = Refuse {
            calls: Default::default(),
            error: Default::default(),
        };
        let mut attempts = WorkspaceUpgradeAttempts::default();
        assert!(
            !attempts
                .try_upgrade(&service, &mut current, demand(64, 16))
                .unwrap()
        );
        for _ in 0..128 {
            assert!(
                !attempts
                    .try_upgrade(&service, &mut current, demand(64, 16))
                    .unwrap()
            );
            assert!(
                !attempts
                    .try_upgrade(&service, &mut current, demand(128, 32))
                    .unwrap()
            );
        }
        assert_eq!(service.calls.load(Ordering::Relaxed), 1);
        assert!(
            !attempts
                .try_upgrade(&service, &mut current, demand(32, 16))
                .unwrap()
        );
        assert!(
            !attempts
                .try_upgrade(&service, &mut current, demand(16, 64))
                .unwrap()
        );
        assert_eq!(
            service.calls.load(Ordering::Relaxed),
            3,
            "smaller/incomparable candidates retain an opportunity"
        );
        assert_eq!(attempts.declined.len(), 2);
        attempts.reset();
        assert!(
            !attempts
                .try_upgrade(&service, &mut current, demand(64, 16))
                .unwrap()
        );
        assert_eq!(service.calls.load(Ordering::Relaxed), 4);
        release(current.take().unwrap());
        current = Some(allocate());
        assert_ne!(
            current.as_ref().unwrap().bound_owner().unwrap().identity(),
            first
        );
        assert!(
            !attempts
                .try_upgrade(&service, &mut current, demand(64, 16))
                .unwrap()
        );
        assert_eq!(
            service.calls.load(Ordering::Relaxed),
            5,
            "new ownership re-arms even if an allocator reuses the address"
        );
        service.error.store(true, Ordering::Relaxed);
        for _ in 0..2 {
            assert!(
                attempts
                    .try_upgrade(&service, &mut current, demand(8, 16))
                    .unwrap_err()
                    .to_string()
                    .contains("injected context failure")
            );
        }
        assert_eq!(
            service.calls.load(Ordering::Relaxed),
            7,
            "context errors must never become cached capacity refusal"
        );
        release(current.take().unwrap());
    }

    #[test]
    fn device_buffer_is_send_sync() {
        _assert_send_sync::<DeviceBuffer>();
    }

    #[test]
    fn artifact_policy_is_non_authoritative_provider_data() {
        let policy = ExecutorArtifactPolicy::new(
            ExecutorArtifactProviderId::UNSCOPED,
            DeviceId::cpu(),
            ExecutorRouteResidencyConfig::Enabled,
        );
        assert_eq!(policy.device(), DeviceId::cpu());
        assert_eq!(
            policy.route_residency(),
            ExecutorRouteResidencyConfig::Enabled
        );
    }

    #[test]
    fn buffer_metadata_and_single_free() {
        let mut buf = host_alloc(128, 64);
        assert_eq!(buf.len(), 128);
        assert!(!buf.is_empty());
        assert_eq!(buf.alignment(), 64);
        assert_eq!(buf.device(), DeviceId::cpu());
        assert!(!buf.as_ptr().is_null());
        assert!(!buf.as_mut_ptr().is_null());
        // Single free path — a double free here would trip ASan/Miri.
        host_free(buf);
    }

    #[test]
    fn buffer_moves_across_thread() {
        let buf = host_alloc(64, 16);
        let base = buf.as_ptr() as usize;
        let handle = std::thread::spawn(move || {
            assert_eq!(buf.len(), 64);
            assert_eq!(buf.as_ptr() as usize, base);
            buf // hand ownership back so the main thread frees it once
        });
        let buf = handle.join().unwrap();
        host_free(buf);
    }

    #[test]
    fn owned_buffer_is_not_borrowed() {
        let buf = host_alloc(32, 16);
        assert!(
            !buf.is_borrowed(),
            "from_raw_parts must produce an owned buffer"
        );
        host_free(buf);
    }

    /// A borrowed buffer aliases memory owned by someone else (here a `Vec`):
    /// it reports `is_borrowed()`, exposes the aliased pointer, and consuming it
    /// via `into_raw` must NOT free the backing — the `Vec` stays valid.
    #[test]
    fn borrowed_buffer_aliases_without_owning() {
        let mut backing = vec![7u8; 64];
        let ptr = backing.as_mut_ptr() as *mut c_void;
        // SAFETY: `ptr`/`len` name `backing`'s live allocation (aligned to 1);
        // `backing` outlives the buffer and every use below, and we never write
        // through the borrowed handle.
        let buf = unsafe { DeviceBuffer::from_borrowed_parts(ptr, DeviceId::cpu(), 64, 1) };
        assert!(buf.is_borrowed());
        assert_eq!(buf.len(), 64);
        assert_eq!(buf.as_ptr(), ptr as *const c_void);
        // Consume without freeing: `into_raw` must never free a borrowed buffer.
        let raw = buf.into_raw();
        assert_eq!(raw, ptr);
        // `backing` is still fully valid — a free would be a use-after-free here.
        assert!(backing.iter().all(|&b| b == 7));
        backing[0] = 9;
        assert_eq!(backing[0], 9);
    }

    /// A host-backed binding, so the bound-ownership contract can be exercised
    /// without a device.
    fn host_binding() -> nxrt_memory_api::MemoryBinding {
        use nxrt_memory_api::{BindingRegistry, DeviceKey, HostAllocator};
        use std::sync::Arc;

        #[derive(Debug)]
        struct Pin;

        let registry = BindingRegistry::new().expect("registry");
        let context = registry
            .register_provider_context(DeviceKey::HOST, Arc::new(Pin))
            .expect("provider context");
        let authority = registry
            .register_authority(DeviceKey::HOST, Arc::new(Pin))
            .expect("authority");
        let mechanism = registry
            .register_allocator(context, authority, Arc::new(HostAllocator))
            .expect("allocator");
        registry.select(mechanism).expect("selection");
        registry.bind(DeviceKey::HOST).expect("binding")
    }

    #[test]
    fn workspace_capture_pin_retains_real_owner_until_every_segment_retires() {
        let binding = host_binding();
        let owner = binding.allocate_owning(128, 16).unwrap();
        let workspace =
            WorkspaceAllocation::new(DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu()));
        let base = workspace.as_ptr() as usize;
        let first = workspace.device_graph_resource().unwrap().unwrap();
        let span = first.workspace_span().unwrap();
        assert_eq!(span.binding(), binding.identity());
        assert!(span.covers(base, 128));
        assert!(span.covers(base + 16, 32));
        assert!(!span.covers(base - 1, 1));
        assert!(!span.covers(base + 127, 2));
        assert!(!span.covers(usize::MAX, 2));
        let installed_segment = first.clone();
        let continuation = workspace.device_graph_resource().unwrap().unwrap();
        assert_eq!(workspace.bound_owner().unwrap().outstanding_views(), 2);
        drop(first);
        let BoundBufferOwnership::Binding(owner) =
            workspace.into_buffer().into_bound_ownership().unwrap()
        else {
            panic!("binding owner")
        };
        let refused = owner.release_now().unwrap_err();
        assert_eq!(refused.allocation().outstanding_views(), 2);
        let (_, owner) = refused.into_parts();
        // Aborting the new segment drops only its pin, not the installed one.
        drop(continuation);
        let refused = owner.release_now().unwrap_err();
        assert_eq!(refused.allocation().outstanding_views(), 1);
        let (_, owner) = refused.into_parts();
        drop(installed_segment);
        assert!(owner.release_now().unwrap().is_complete());
    }

    #[test]
    fn workspace_capture_retires_view_before_retained_backing() {
        use std::sync::Arc;

        struct Backing(Option<nxrt_memory_api::OwningAllocation>);

        impl Drop for Backing {
            fn drop(&mut self) {
                assert!(self.0.take().unwrap().release_now().unwrap().is_complete());
            }
        }

        let backing = Arc::new(Backing(Some(
            host_binding().allocate_owning(128, 16).unwrap(),
        )));
        let observer = Arc::downgrade(&backing);
        let graph_pin = crate::DeviceGraphResource::for_workspace(backing.0.as_ref().unwrap())
            .unwrap()
            .with_backing_owner(Arc::clone(&backing));
        let last_segment = graph_pin.clone();
        drop(backing);
        drop(graph_pin);
        assert!(observer.upgrade().is_some());
        drop(last_segment);
        assert!(observer.upgrade().is_none());
    }

    #[test]
    fn workspace_capture_pin_requires_bound_ownership_not_arbitrary_tokens() {
        let raw = WorkspaceAllocation::new(host_alloc(64, 16));
        assert!(raw.device_graph_resource().unwrap().is_none());
        let token = crate::DeviceGraphResource::new(raw.as_ptr() as usize, std::sync::Arc::new(()));
        assert!(token.workspace_span().is_none());
        host_free(raw.into_buffer());
    }

    #[test]
    fn workspace_capture_pin_preserves_provider_context_identity() {
        let first = host_binding();
        let second = host_binding();
        let owner = first.allocate_owning(32, 16).unwrap();
        let pin = crate::DeviceGraphResource::for_workspace(&owner).unwrap();
        let span = pin.workspace_span().unwrap();
        assert_eq!(
            span.binding().provider_context(),
            first.identity().provider_context()
        );
        assert_ne!(
            span.binding().provider_context(),
            second.identity().provider_context()
        );
        span.require_context(first.identity().provider_context())
            .unwrap();
        let error = span
            .require_context(second.identity().provider_context())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("allocate capture workspace through this provider")
        );
        drop(pin);
        assert!(owner.release_now().unwrap().is_complete());
    }

    /// Give back the host bytes a test deliberately left quarantined.
    ///
    /// Quarantine is retention, not release: the runtime keeps the address and
    /// discharges it only at confirmed context termination, which makes no
    /// allocator call because the device state is gone by then. That is right
    /// for device memory and wrong for the host heap, where nothing else ever
    /// reclaims those bytes -- so a test that asserts quarantine happened is,
    /// under Miri's leak check, a test that leaks. Rather than exempt these
    /// tests from that check or weaken it globally, the test reclaims what it
    /// asked the runtime to retain.
    fn reclaim_quarantined(binding: &nxrt_memory_api::MemoryBinding) -> usize {
        use nxrt_memory_api::{DeviceAllocator, HostAllocator};

        let quarantined = binding.quarantined().expect("quarantine list");
        for record in &quarantined {
            let Some(ptr) = std::ptr::NonNull::new(record.address as *mut u8) else {
                continue;
            };
            // SAFETY: the record carries the exact address, size and alignment
            // `HostAllocator` handed out, the runtime has stopped tracking it as
            // live, and quarantined ownership is by construction not aliased by
            // any surviving handle.
            unsafe {
                assert!((HostAllocator.release(ptr, record.bytes, record.align)).is_complete())
            };
        }
        quarantined.len()
    }

    #[test]
    fn a_bound_buffer_carries_the_owner_that_minted_it() {
        let binding = host_binding();
        let owner = binding.allocate_owning(256, 64).expect("owning allocation");
        let identity = owner.identity();
        let address = owner.as_ptr().as_ptr() as usize;
        let buffer = DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu());
        assert!(buffer.is_bound());
        assert!(!buffer.is_borrowed(), "a bound buffer owns its allocation");
        assert_eq!(buffer.len(), 256);
        assert_eq!(buffer.alignment(), 64);
        assert_eq!(buffer.as_ptr() as usize, address);
        assert_eq!(
            buffer.bound_owner().expect("bound owner").identity(),
            identity,
            "the buffer never describes a different allocation than its owner"
        );
        // The only way ownership leaves the handle is the consuming extractor,
        // and what comes back is the same generation-checked owner.
        let BoundBufferOwnership::Binding(recovered) =
            buffer.into_bound_ownership().expect("bound")
        else {
            panic!("plain binding owner changed representation");
        };
        assert_eq!(recovered.identity(), identity);
        let outcome = recovered.release_now().expect("release");
        assert!(outcome.is_complete());
    }

    #[test]
    fn a_managed_buffer_keeps_charge_attached_to_bound_ownership() {
        use nxrt_memory_api::{DeviceKey, HostAllocator, MemoryRole, Tier};
        use nxrt_memory_governor::{
            AllocationPublication, AllocationRequest, LeaseLedger, LedgerGovernor, MemoryGovernor,
            ProcessMemoryManager,
        };
        use std::sync::Arc;

        #[derive(Debug)]
        struct Pin;

        let manager = ProcessMemoryManager::new().unwrap();
        let context = manager
            .register_provider_context(DeviceKey::HOST, "host context", Arc::new(Pin))
            .unwrap();
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "host authority",
                Arc::new(Pin),
                governor.clone() as Arc<dyn MemoryGovernor + Send + Sync>,
            )
            .unwrap();
        let holder = manager
            .register_holder(&authority, "workspace", None)
            .unwrap();
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                "host allocator",
                Arc::new(HostAllocator),
            )
            .unwrap();
        let owner = manager
            .bind_registered(&mechanism)
            .unwrap()
            .allocate(
                AllocationRequest::managed(
                    128,
                    16,
                    Tier::Host,
                    MemoryRole::Workspace { step_scoped: false },
                    holder,
                    128,
                ),
                AllocationPublication::exclusive(128, 128, 128),
            )
            .unwrap();
        assert_eq!(governor.used(Tier::Host), 128);
        let mut owner = Box::new(owner);
        let wrapper = std::ptr::from_ref(owner.as_ref());
        let address = owner.as_ptr();
        for escape in 0..2 {
            let buffer = DeviceBuffer::from_managed_allocation(owner, DeviceId::cpu());
            assert!(buffer.is_bound());
            assert_eq!(std::ptr::from_ref(buffer.managed_owner().unwrap()), wrapper);
            let ownership = match escape {
                0 => buffer.into_bound_ownership().expect("managed ownership"),
                _ => {
                    let (ptr, ownership, retirement) = buffer.into_raw_with_bound_ownership();
                    assert!(!retirement.requires_backing_release());
                    assert_eq!(ptr, address.as_ptr().cast());
                    ownership.unwrap()
                }
            };
            let BoundBufferOwnership::Managed(returned) = ownership else {
                panic!("manager ownership changed representation");
            };
            assert_eq!(std::ptr::from_ref(returned.as_ref()), wrapper);
            assert_eq!(governor.used(Tier::Host), 128);
            owner = returned;
        }
        crate::host_buffer::release_bound(BoundBufferOwnership::Managed(owner)).unwrap();
        assert_eq!(governor.used(Tier::Host), 0);
    }

    #[test]
    fn workspace_release_keeps_funding_until_physical_completion() {
        use nxrt_memory_api::{DeviceAllocator, DeviceKey, HostAllocator, MemoryRole, Tier};
        use nxrt_memory_governor::{
            AllocationPublication, AllocationRequest, LeaseLedger, LedgerGovernor,
            ManagedAllocationState, MemoryGovernor, ProcessMemoryManager,
        };

        #[derive(Clone, Copy, Debug)]
        enum Release {
            Complete,
            Fail,
            Abandon,
        }

        #[derive(Debug)]
        struct WorkspaceDeallocationEp {
            release: Release,
        }

        impl ExecutionProvider for WorkspaceDeallocationEp {
            fn name(&self) -> &str {
                "workspace-deallocation-test"
            }

            fn device_type(&self) -> DeviceType {
                DeviceType::Cpu
            }

            fn device_id(&self) -> DeviceId {
                DeviceId::cpu()
            }

            fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
                Ok(())
            }

            fn shutdown(&mut self) -> Result<()> {
                Ok(())
            }

            fn supports_op(
                &self,
                _op: &Node,
                _opset: u64,
                _shapes: &[Shape],
                _input_dtypes: &[DataType],
                _layouts: &[TensorLayout],
            ) -> KernelMatch {
                KernelMatch::unsupported("unused test provider")
            }

            fn get_kernel(
                &self,
                _op: &Node,
                _shapes: &[Vec<usize>],
                _opset: u64,
            ) -> Result<Box<dyn Kernel>> {
                Err(EpError::KernelFailed("unused test kernel".into()))
            }

            fn allocate(&self, _size: usize, _alignment: usize) -> Result<DeviceBuffer> {
                Err(EpError::KernelFailed("unused test allocation".into()))
            }

            fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
                if matches!(self.release, Release::Fail) {
                    return Err(EpError::KernelFailed(
                        "injected workspace deallocation failure".into(),
                    ));
                }
                if matches!(self.release, Release::Complete) {
                    let BoundBufferOwnership::Managed(owner) =
                        buffer.into_bound_ownership().unwrap()
                    else {
                        panic!("test workspace must retain its managed owner");
                    };
                    assert!(owner.release_now().unwrap().is_complete());
                }
                Ok(())
            }

            fn copy(
                &self,
                _src: &DeviceBuffer,
                _dst: &mut DeviceBuffer,
                _size: usize,
            ) -> Result<()> {
                Err(EpError::KernelFailed("unused test copy".into()))
            }

            fn copy_async(
                &self,
                _src: &DeviceBuffer,
                _dst: &mut DeviceBuffer,
                _size: usize,
            ) -> Result<Fence> {
                Err(EpError::KernelFailed("unused test async copy".into()))
            }

            fn sync(&self) -> Result<()> {
                Ok(())
            }
        }

        for release in [Release::Fail, Release::Abandon, Release::Complete] {
            let books = std::sync::Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                1024,
                0,
            )));
            let manager = ProcessMemoryManager::new().unwrap();
            let context = manager
                .register_provider_context(
                    DeviceKey::HOST,
                    "test Host context",
                    std::sync::Arc::new(()),
                )
                .unwrap();
            let authority = manager
                .register_authority(
                    DeviceKey::HOST,
                    "test Host authority",
                    std::sync::Arc::new(()),
                    books.clone(),
                )
                .unwrap();
            let holder = manager
                .register_holder(&authority, "test workspace", None)
                .unwrap();
            let mechanism = manager
                .register_allocator(
                    &context,
                    &authority,
                    "test Host backing",
                    std::sync::Arc::new(HostAllocator),
                )
                .unwrap();
            let owner = manager
                .bind_registered(&mechanism)
                .unwrap()
                .allocate(
                    AllocationRequest::managed(
                        64,
                        16,
                        Tier::Host,
                        MemoryRole::Workspace { step_scoped: true },
                        holder,
                        64,
                    ),
                    AllocationPublication::exclusive(64, 64, 64),
                )
                .unwrap();
            let raw = owner.as_ptr();
            let identity = owner.identity();
            let workspace = WorkspaceAllocation::new(DeviceBuffer::from_managed_allocation(
                Box::new(owner),
                DeviceId::cpu(),
            ));
            assert_eq!(books.used(Tier::Host), 64);
            assert_eq!(manager.process_used(Tier::Host), 64);
            let result = WorkspaceDeallocationEp { release }.deallocate_workspace(workspace);
            if matches!(release, Release::Fail) {
                assert!(result.unwrap_err().to_string().contains("injected"));
            } else {
                result.unwrap();
            }
            if !matches!(release, Release::Complete) {
                assert_eq!(
                    books.used(Tier::Host),
                    64,
                    "dropping an unsettled owner must not refund backing, even if the EP returns Ok"
                );
                assert_eq!(manager.process_used(Tier::Host), 64);
                let allocations = manager.snapshot().unwrap().allocations;
                let entry = allocations.iter().find(|a| a.identity == identity).unwrap();
                assert_eq!(entry.state, ManagedAllocationState::Quarantined);
                assert_eq!(entry.charged_bytes, 64);
                // Test-only teardown: the dropped owner quarantined rather than
                // freeing this exact Host allocation. Prove physical release
                // before confirming termination of this isolated test context.
                // No synthetic release outcome or early quota refund is used.
                // SAFETY: raw preserves the original allocation's provenance;
                // neither the consumed owner nor any view can access it again.
                unsafe { assert!((HostAllocator.release(raw, 64, 16)).is_complete()) };
                assert_eq!(books.used(Tier::Host), 64);
                manager
                    .invalidate_device(DeviceKey::HOST, "test backing physically released")
                    .unwrap();
                manager.confirm_context_terminated(&context).unwrap();
                assert_eq!(books.used(Tier::Host), 0);
                assert_eq!(manager.process_used(Tier::Host), 0);
                assert!(manager.snapshot().unwrap().allocations.is_empty());
            } else {
                assert_eq!(
                    books.used(Tier::Host),
                    0,
                    "only proven physical release refunds its owner"
                );
                assert_eq!(manager.process_used(Tier::Host), 0);
            }
        }
    }

    #[test]
    fn a_raw_or_borrowed_buffer_has_no_bound_owner() {
        let raw = host_alloc(64, 16);
        assert!(!raw.is_bound());
        assert!(raw.bound_owner().is_none());
        // Failing to extract hands the buffer back untouched rather than losing
        // it, which is what lets a generation-checked path fail closed.
        let raw = raw.into_bound_ownership().expect_err("not bound");
        assert_eq!(raw.len(), 64);
        host_free(raw);
    }

    #[test]
    fn into_raw_refuses_to_strip_bound_ownership() {
        let binding = host_binding();
        let owner = binding.allocate_owning(128, 16).expect("owning allocation");
        let buffer = DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu());
        // Handing out the address alone would let a caller free it without
        // matching the binding identity or the allocation generation.
        //
        // Caught rather than `#[should_panic]` so the test can still run after
        // the unwind: the buffer's `Drop` quarantines on the way out, and those
        // host bytes are the test's to give back.
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = buffer.into_raw();
        }))
        .expect_err("into_raw must refuse a bound buffer");
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .expect("panic payload is a string");
        assert!(
            message.contains("would bypass binding-identity"),
            "unexpected panic message: {message}"
        );
        assert_eq!(
            reclaim_quarantined(&binding),
            1,
            "the refused buffer is retained, not silently freed"
        );
    }

    #[test]
    fn into_raw_with_owner_is_the_explicit_escape_hatch() {
        let binding = host_binding();
        let owner = binding.allocate_owning(128, 16).expect("owning allocation");
        let expected = owner.as_ptr().as_ptr() as usize;
        let mut buffer = DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu());
        buffer.require_backing_release();
        let (ptr, owner, retirement) = buffer.into_raw_with_bound_ownership();
        assert!(retirement.requires_backing_release());
        assert_eq!(ptr as usize, expected);
        let BoundBufferOwnership::Binding(owner) =
            owner.expect("the release obligation travels with the pointer")
        else {
            panic!("plain binding owner changed representation");
        };
        let mut restored = DeviceBuffer::from_owning_allocation(*owner, DeviceId::cpu());
        retirement.restore(&mut restored);
        BufferRetirement::default().restore(&mut restored);
        assert!(restored.requires_backing_release());
        let BoundBufferOwnership::Binding(owner) = restored.into_bound_ownership().unwrap() else {
            panic!("restored binding owner changed representation");
        };
        assert!(owner.release_now().expect("release").is_complete());

        // A raw-owning buffer keeps the historical contract: no owner, and the
        // caller still owes the free.
        let raw = host_alloc(32, 8);
        let (ptr, owner, retirement) = raw.into_raw_with_bound_ownership();
        assert!(!retirement.requires_backing_release());
        assert!(owner.is_none());
        // SAFETY: reconstruct the exact `Box<[u8]>` leaked in `host_alloc`.
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                ptr as *mut u8,
                32,
            )));
        }
    }

    #[test]
    fn dropping_a_bound_buffer_quarantines_instead_of_freeing() {
        let binding = host_binding();
        let owner = binding.allocate_owning(64, 16).expect("owning allocation");
        let buffer = DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu());
        drop(buffer);
        let quarantined = binding.quarantined().expect("quarantine list");
        assert_eq!(
            quarantined.len(),
            1,
            "a dropped bound buffer stays accounted for instead of being freed"
        );
        assert_eq!(quarantined[0].retained_bytes, 64);
        assert_eq!(reclaim_quarantined(&binding), 1);
    }

    #[test]
    fn borrowed_mut_buffer_writes_without_owning() {
        let mut backing = vec![0u8; 8];
        let ptr = backing.as_mut_ptr() as *mut c_void;
        // SAFETY: `backing` exclusively owns this writable region and outlives
        // the temporary alias.
        let mut buffer =
            unsafe { DeviceBuffer::from_borrowed_mut_parts(ptr, DeviceId::cpu(), 8, 1) }
                .expect("non-null backing");
        assert!(buffer.is_borrowed());
        // SAFETY: the alias has exclusive access to all eight backing bytes.
        unsafe {
            std::ptr::copy_nonoverlapping([1u8, 2, 3].as_ptr(), buffer.as_mut_ptr().cast(), 3);
        }
        assert_eq!(buffer.into_raw(), ptr);
        assert_eq!(&backing[..3], &[1, 2, 3]);
        assert!(
            unsafe {
                DeviceBuffer::from_borrowed_mut_parts(std::ptr::null_mut(), DeviceId::cpu(), 0, 1)
            }
            .is_none()
        );
    }
}
