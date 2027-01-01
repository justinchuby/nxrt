//! Live GPU weight paging (WEIGHT_OFFLOAD Phase 3b): allocate a bounded VRAM
//! page for one offloaded `pkg.nxrt._private::BlockQuantizedMoE` weight tensor, copy its
//! canonical compressed bytes host→device, and hand back an owned device
//! binding a kernel can read.
//!
//! This is the CUDA implementation of the [`LazyDeviceWeightBinder`] seam that
//! Phase 3a stubbed out with [`Phase3aHostOnlyBinder`]. It copies only the
//! selected external-data region bytes (resolved through [`MmapRegionSource`]),
//! never a full host expansion, so it upholds the weight-offload invariant
//! that residency never allocates an unbudgeted full expert/model expansion and
//! keeps compressed blocks in VRAM. The copied bytes are the exact
//! canonical backing bytes, so an offloaded weight is byte-identical to the
//! resident-weight path — offload is an optimization, never an output change.
//!
//! Deferred (clean seams left in place): wiring this binder + [`CudaWeightResidency`]
//! into the executor's live MoE dispatch so the fused kernel consumes the device
//! page, and async prefetch overlap (issues #82/#87).

mod config;

pub use config::{EvictOrderProbe, WEIGHT_OFFLOAD_EVICT_ORDER_ENV, evict_order_probe_from_env};
use config::{
    PIN_PROBE_GRANULE_BYTES, pin_checksum_keys, pin_refill_every, retain_slotted_enabled,
    slot_bypass_retain_enabled, sync_before_fill_enabled, zero_copy_budget_bytes,
    zero_copy_copy_instead, zero_copy_debug, zero_copy_max_binds,
};

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::sys::CUdeviceptr;
use nxrt_ep_api::{
    ExternalMmapRegion, FinalizedExpertBank, LazyDeviceWeightBinder, LazyWeight,
    LazyWeightBoundary, MmapRegionSource, PagedWeight, WeightHandleError,
    executor_artifacts::ExecutorArtifactGeneration, executor_artifacts::ExecutorArtifactProviderId,
    executor_artifacts::ExecutorInstanceId,
};
use nxrt_ir::{DataType, DeviceId, DeviceType, ValueId};
use nxrt_memory_api::{Tier, VirtualBacking};

use crate::pinned_pool::{PinnedStagingPool, PooledStaging};
use crate::prefill_double_buffer::{
    CudaPrefillError, CudaPrefillTransfer, LayerTicket, PrefillDoubleBuffer, PrefillLayerRequest,
    PrefillReject,
};
use crate::runtime::{CudaRuntime, FailedHtodCompletion, raw_ptr};
use nxrt_cuda_memory::deferred_release::CudaDeferredReleaseQueue;

mod page;
mod policy;
mod route_reservation;
mod telemetry;
#[cfg(test)]
mod tests;

pub use nxrt_ep_api::offload::{
    DeviceOffloadPolicy, GlobalOffloadStats, WEIGHT_OFFLOAD_ASYNC_PAGEIN_ENV,
    WEIGHT_OFFLOAD_BYTE_AWARE_ENV, WEIGHT_OFFLOAD_DEVICE_BYTES_ENV, WEIGHT_OFFLOAD_ENV,
    WEIGHT_OFFLOAD_SCAN_RESISTANT_ENV, WEIGHT_OFFLOAD_ZERO_COPY_HYBRID_ENV, WeightKeyTrace,
    async_pagein_from_env_value, byte_aware_from_env_value, byte_aware_residency_from_env,
    parse_budget_bytes, scan_resistant_from_env_value, zero_copy_hybrid_from_env,
};
use page::*;
pub use page::{CudaWeightPage, CudaWeightPager, SlotStatus};
pub(crate) use page::{SlotOperationState, fill_staging_from_regions};
use policy::*;
use route_reservation::*;
pub use route_reservation::{
    RouteBankReservationReject, RouteReservationAuthorities, RouteReservationHealth,
    RouteReservationRetirementStats, RoutedResidencyGuard,
};
#[allow(unused_imports)]
pub(crate) use route_reservation::{
    RouteReservationRequirement, RouteReservationTransitionGuard, RouteReservationUseGuard,
};
pub(crate) use route_reservation::{
    RouteReservationRetirementCleanup, RouteReservationRetirementCounters,
    RouteReservationRetirementResources, RouteReservationRetirementStart,
};
use telemetry::*;
pub use telemetry::{
    CudaResidencyStats, PREFILL_DOUBLE_BUFFER_ENV, global_offload_stats, pinned_hot_set,
    prefill_double_buffer_enabled, reset_global_offload_stats, weight_paging_key_trace,
};

/// A bounded-VRAM LRU cache of live device weight pages (WEIGHT_OFFLOAD Phase 3b
/// "page-in + eviction").
///
/// Pages are keyed by a stable caller identifier (e.g. the graph `ValueId` of the
/// offloaded initializer). On a miss the weight's canonical region bytes are
/// streamed host→device through [`CudaWeightPager`]; on a hit the already-resident
/// [`CudaWeightPage`] is reused with no H2D traffic. When admitting a page would
/// exceed the VRAM budget, least-recently-used pages are evicted first.
///
/// Production VMM pooling changes the admission unit, not the cache-efficiency
/// unit: the governor admits incremental authority-owned granules while hit
/// rate and resident-content metrics continue to count canonical weight bytes.
/// The non-VMM path intentionally retains content-byte admission until its
/// allocator can report truthful physical ownership.
///
/// Eviction is use-safe: a page is only reclaimed while the cache is its sole
/// owner (`Arc::strong_count == 1`). A page handed out and still referenced by an
/// in-flight kernel is never freed, so a paged weight can never be pulled out from
/// under a running MoE dispatch.
///
/// A single weight larger than the whole budget is still paged in (correctness
/// beats the budget); the cache simply runs transiently over budget for it.
///
/// Page-in currently performs measured, host-blocking H2D copies. The earlier
/// prefetch/in-flight path was removed because it kept VRAM outside the lease
/// and reported non-blocking stream-wait enqueue time as copy waiting.
pub struct CudaWeightResidency {
    runtime: Arc<CudaRuntime>,
    /// The provider/context-owned queue every page's final release goes to.
    /// `None` until a provider installs one, in which case pages fall back to
    /// the inline compatibility release.
    queue: Option<Arc<CudaDeferredReleaseQueue>>,
    scan_resistant_dense: bool,
    /// Byte-aware admission (#837 item 3): keep the largest tensors resident by
    /// evicting the smallest evictable resident to admit a strictly-larger
    /// incoming tensor, instead of streaming it transiently. Default false so
    /// the shipped path is byte-identical; opt in via
    /// `NXRT_WEIGHT_OFFLOAD_BYTE_AWARE=1`.
    byte_aware: bool,
    /// Eviction victim ordering for the size-blind admission path (#888). Only
    /// changes which unreferenced page is chosen for physical room; the
    /// always-bypass decision is unchanged. Default [`EvictOrderProbe::Lru`] is
    /// byte-identical to the shipped path.
    evict_order_probe: EvictOrderProbe,
    /// Enable the zero-copy hybrid (#864): read the cold, over-budget remainder
    /// in place from host-mapped memory instead of copying it into VRAM every
    /// step. Only effective with `physical` (VMM stable-VA) installed.
    zero_copy_hybrid: bool,
    /// Owns the host registrations and derives device pointers for cold weights
    /// bound zero-copy. A separate lock from `inner` so the cold path never
    /// contends the residency mutex for its (idempotent) registration bookkeeping.
    host_registry: Mutex<HostMapRegistry>,
    physical: OnceLock<PhysicalAdmission>,
    context_scope: OnceLock<nxrt_memory_governor::MemoryContextScope>,
    context_terminated: AtomicBool,
    /// Reused pinned host staging buffers for weight page-ins. Shared so every
    /// page-in draws from the same bounded free-list instead of page-locking a
    /// fresh buffer per miss (issue #837). See [`crate::pinned_pool`] for the
    /// fence-safety argument.
    staging_pool: Arc<PinnedStagingPool>,
    /// Exact executor-owned routed-bank reservations. Each reservation owns one
    /// dedicated allocator/VA and is removed only by that executor's teardown.
    route_reservations: Mutex<HashMap<ExecutorInstanceId, Arc<RouteReservationSet>>>,
    route_retirement_counters: Arc<RouteReservationRetirementCounters>,
    inner: Mutex<ResidencyInner>,
    /// Count of live [`nxrt_ep_api::RoutedResidencyProof`] guards
    /// acquired via [`CudaWeightResidency::acquire_routed_residency`]. Only
    /// this residency owner increments/decrements it (on acquire / on the
    /// returned guard's `Drop`), so it cannot be forged or bypassed from
    /// outside this module. `resize_safe_point` folds it into
    /// `routed_guards_active` so a resize fails closed while any dispatch
    /// still holds a proof that a region set stays resident.
    routed_guards_active: AtomicU64,
    /// Whether the whole-layer prefill double-buffer pipeline may be used for
    /// eligible `BlockQuantizedMoe` prefetch/page-in. Read once from
    /// [`PREFILL_DOUBLE_BUFFER_ENV`] at construction; when `false` the pipeline
    /// is never built and every prefetch/page call is byte-identical to the
    /// shipped single-slot path (it issues no extra CUDA work).
    prefill_double_buffer_enabled: bool,
    /// The two-slot streaming pipeline, lazily built (sized to the first
    /// eligible layer) the first time an eligible whole-layer BQMoE prefetch is
    /// routed while enabled. `None` until then. A separate lock from `inner`
    /// because a fill's only host-wait (a reused slot's prior-copy drain) must
    /// not contend the residency mutex an on-demand page-in also takes. This is
    /// a *staging* pipeline over the shared runtime/pool — it admits nothing to
    /// `inner.pages`, so it is not a second residency/cache authority.
    prefill_pipeline: Mutex<Option<PrefillPipeline>>,
}

struct ResidencyInner {
    policy: WeightResidencyPolicy,
    pages: HashMap<u64, Arc<CudaWeightPage>>,
    mapped_allowance: Option<nxrt_memory_governor::MappedAllowance>,
    /// The governor grant this budget came from, when it came from one.
    ///
    /// Held for its `Drop`: releasing the lease is how the tier learns these
    /// bytes are available again. `None` means the budget was chosen locally and
    /// no governor knows about it.
    ///
    /// **Declared after `pages` on purpose.** Rust drops fields in declaration
    /// order, so this releases the entitlement only once the pages holding the
    /// VRAM have been dropped. The other order tells the governor those bytes
    /// are free while they are still held, and hands them to the next requester
    /// on top of memory that has not been returned yet.
    ///
    /// Note this only orders the pages *this cache* still holds. An
    /// `Arc<CudaWeightPage>` handed to a caller keeps its page alive
    /// independently, so a caller outliving the cache still outlives the lease.
    /// See `residency_holds_its_lease_until_its_pages_are_gone`.
    lease: Option<nxrt_memory_governor::MemoryLease>,
    admission_no_progress: u64,
    /// Per-key **stable virtual address slots** (issue #716). A key's slot is
    /// reserved once (VA only, no physical bytes) on its first retained page-in
    /// and reused for every subsequent page-in of that key, so the device
    /// pointer a captured CUDA graph baked stays valid across evict→repage
    /// cycles. Only retained (resident-set) keys get a slot; transient bypass
    /// page-ins keep their own throwaway VA and never appear here.
    slots: HashMap<u64, StableWeightSlot>,
    /// Cold weights bound zero-copy from host-mapped memory (#864 hybrid). Kept
    /// separate from `pages` because these own no VRAM and must never be counted
    /// as resident, evicted, or reported in the residency byte ledger. Each is
    /// bound once and its `Arc` reused for every subsequent decode step (the
    /// device pointer is stable for the residency's lifetime), so steady-state
    /// cold lookups allocate nothing.
    cold_pages: HashMap<u64, Arc<CudaWeightPage>>,
    /// Keys in the static hot-set pin (#837 item 3): admitted once and never
    /// evicted or re-admitted. Excluded from every eviction-victim selector, so
    /// a pinned page is served as a hit across steps and never re-enters the
    /// evict-and-re-admit population #886/#888 localised the corruption to.
    /// Empty on the shipped path (`static_pin_config()` is `None`).
    pinned: HashSet<u64>,
    /// Distinct bytes held by [`Self::pinned`], for the pin-budget cap.
    pinned_bytes: u64,
    /// #945 diagnostics only (off unless a probe env is set). Per-key count of
    /// hits served for a pinned key, i.e. the decode step index at which the
    /// retained page was read without a re-fill.
    pin_hit_step: HashMap<u64, u64>,
    /// #945 diagnostics only. Per-granule FNV-1a hash of a pinned probe key's
    /// device copy captured on admission, compared against on every later hit to
    /// detect retained-page staleness.
    pin_granule_hashes: HashMap<u64, Vec<u64>>,
    /// At most one in-flight ahead-of-need `BlockQuantizedMoE` prefill prefetch
    /// (issue #82). A single slot matches the "provably known next boundary"
    /// invariant: the executor's look-ahead only ever names *one* upcoming
    /// node's lazy weight at a time, so there is never more than one legitimate
    /// candidate in flight, and no second admission/eviction authority is
    /// needed to arbitrate between several.
    pending_prefetch: Option<PendingPrefetch>,
    /// Per-instance mirror of the `GLOBAL_PREFETCH_*` process counters (issue
    /// #82 cycle 7). The global atomics are shared across every residency in
    /// the process, so they can only be asserted with `>=` in a test binary
    /// that runs tests in parallel; these fields are scoped to one
    /// [`CudaWeightResidency`], so tests can assert exact counts the same way
    /// `page_ins`/`hits`/`evictions` already do.
    prefetch_stats: PrefetchStats,
}

/// Per-residency-instance prefetch activity, exposed read-only via
/// [`CudaResidencyStats`]. See [`ResidencyInner::prefetch_stats`] for why this
/// exists alongside the process-global counters.
#[derive(Debug, Default, Clone, Copy)]
struct PrefetchStats {
    issued: u64,
    issued_bytes: u64,
    promoted: u64,
    promote_wait_ns: u64,
    declined_budget: u64,
    declined_busy: u64,
    declined_unsupported: u64,
    declined_resident: u64,
    declined_pool_capacity: u64,
}

/// An asynchronously-started `BlockQuantizedMoE` weight page-in that has not
/// yet been promoted into [`ResidencyInner::pages`].
///
/// The destination page's device bytes are not yet valid — the transfer named
/// by `fence_id` may still be in flight on the copy stream — until a consumer
/// resolves the fence (see [`CudaWeightResidency::promote_pending_prefetch`]).
/// Until that happens the page must never be handed to a kernel, counted as
/// resident, or considered for eviction.
struct PendingPrefetch {
    key: u64,
    page: Arc<CudaWeightPage>,
    /// A [`CudaRuntime::record_copy_fence`] id naming the transfer's
    /// completion event on the copy stream.
    fence_id: u64,
    /// The pinned staging buffer backing the transfer, drawn from the same
    /// [`PinnedStagingPool`] every on-demand page-in uses (not a dedicated
    /// `cuMemHostAlloc`/`cuMemFreeHost` pair per prefetch — that would
    /// recreate issue #837's exact steady-state cost for this path). Returned
    /// to the pool via [`PooledStaging::retire`] once
    /// [`CudaRuntime::resolve_prefetch_fence`] mints the
    /// [`crate::runtime::CopyCompleted`] witness proving the transfer's read
    /// of it complete.
    staging: PooledStaging,
    bytes: u64,
}

mod mapped;
mod prefetch;
mod reservation;
mod resize;
mod rollback;
mod vmm;
impl CudaWeightResidency {
    /// Build a residency cache with an explicit VRAM `budget_bytes`. This
    /// constructor is synchronous by itself so tests can choose deliberately;
    /// [`DeviceOffloadPolicy::from_env`] supplies the runtime default.
    ///
    /// Prefer [`Self::new_leased`] where a governor exists. A budget invented
    /// here is a second claim on the same VRAM the governor is already handing
    /// out, and neither side can see the other's.
    pub fn new(runtime: Arc<CudaRuntime>, budget_bytes: u64) -> Self {
        replace_global_budget(0, budget_bytes);
        // See `CudaWeightPager::new`: a runtime that can page weights must say
        // so before anything can page one, so the interleave cache stops
        // keying on addresses this will recycle.
        runtime.set_weights_may_be_paged();
        Self {
            runtime: Arc::clone(&runtime),
            queue: None,
            scan_resistant_dense: false,
            byte_aware: false,
            evict_order_probe: EvictOrderProbe::Lru,
            zero_copy_hybrid: false,
            host_registry: Mutex::new(HostMapRegistry::new()),
            physical: OnceLock::new(),
            context_scope: OnceLock::new(),
            context_terminated: AtomicBool::new(false),
            staging_pool: PinnedStagingPool::new(Arc::clone(&runtime)),
            route_reservations: Mutex::new(HashMap::new()),
            route_retirement_counters: Arc::new(RouteReservationRetirementCounters::default()),
            inner: Mutex::new(ResidencyInner {
                policy: WeightResidencyPolicy::new(budget_bytes),
                lease: None,
                pages: HashMap::new(),
                mapped_allowance: None,
                admission_no_progress: 0,
                slots: HashMap::new(),
                cold_pages: HashMap::new(),
                pinned: HashSet::new(),
                pinned_bytes: 0,
                pin_hit_step: HashMap::new(),
                pin_granule_hashes: HashMap::new(),
                pending_prefetch: None,
                prefetch_stats: PrefetchStats::default(),
            }),
            routed_guards_active: AtomicU64::new(0),
            prefill_double_buffer_enabled: prefill_double_buffer_enabled(),
            prefill_pipeline: Mutex::new(None),
        }
    }

    /// Build a residency cache whose budget is *leased* from `governor` rather
    /// than chosen here.
    ///
    /// This cache holds device memory for as long as a model is loaded, so a
    /// budget it picks for itself is a second ledger over the same VRAM the
    /// governor is dividing between KV and everything else. Nothing reconciles
    /// the two: grant KV most of an 8 GiB card and let this default to 4 GiB,
    /// and both are individually satisfied while the card is oversubscribed.
    ///
    /// The lease is taken under [`MemoryRole::Weights`], which is what these
    /// bytes are and which already carries the right eviction semantics --
    /// immutable, shareable, and re-readable from the package on disk, so the
    /// cheapest thing to demote under pressure.
    ///
    /// # Errors
    ///
    /// If the tier cannot grant `budget_bytes`. Failing here is the point: it
    /// says the model does not fit *before* pages start being admitted, rather
    /// than letting two budgets agree separately and discovering it at a
    /// `cuMemAlloc` in the middle of generation.
    pub fn new_leased(
        runtime: Arc<CudaRuntime>,
        budget_bytes: u64,
        governor: &dyn nxrt_memory_governor::MemoryAuthority,
        tier: nxrt_memory_api::Tier,
        holder: nxrt_memory_governor::HolderId,
    ) -> Result<Self, nxrt_memory_api::MemoryError> {
        let lease = governor.reserve(
            tier,
            budget_bytes,
            nxrt_memory_api::MemoryRole::Weights,
            holder,
        )?;
        replace_global_budget(0, lease.bytes());
        Ok(Self {
            runtime: Arc::clone(&runtime),
            queue: None,
            scan_resistant_dense: false,
            byte_aware: false,
            evict_order_probe: EvictOrderProbe::Lru,
            zero_copy_hybrid: false,
            host_registry: Mutex::new(HostMapRegistry::new()),
            physical: OnceLock::new(),
            context_scope: OnceLock::new(),
            context_terminated: AtomicBool::new(false),
            staging_pool: PinnedStagingPool::new(Arc::clone(&runtime)),
            route_reservations: Mutex::new(HashMap::new()),
            route_retirement_counters: Arc::new(RouteReservationRetirementCounters::default()),
            inner: Mutex::new(ResidencyInner {
                policy: WeightResidencyPolicy::new(lease.bytes()),
                lease: Some(lease),
                pages: HashMap::new(),
                mapped_allowance: None,
                admission_no_progress: 0,
                slots: HashMap::new(),
                cold_pages: HashMap::new(),
                pinned: HashSet::new(),
                pinned_bytes: 0,
                pin_hit_step: HashMap::new(),
                pin_granule_hashes: HashMap::new(),
                pending_prefetch: None,
                prefetch_stats: PrefetchStats::default(),
            }),
            routed_guards_active: AtomicU64::new(0),
            prefill_double_buffer_enabled: prefill_double_buffer_enabled(),
            prefill_pipeline: Mutex::new(None),
        })
    }

    /// Bytes this cache is entitled to, and whether that came from a governor.
    ///
    /// `false` means the budget was chosen locally and nothing reconciles it
    /// with any other claim on the same device.
    pub fn budget(&self) -> (u64, bool) {
        let inner = self.inner.lock().expect("residency lock poisoned");
        (
            inner.policy.budget,
            inner.lease.is_some() || inner.mapped_allowance.is_some(),
        )
    }

    /// Replace the locally chosen budget before the cache is governed.
    ///
    /// Automatic `--vram-limit` offload must leave room for native KV and fixed
    /// state. The CUDA EP is constructed before those bytes are known, so the
    /// engine corrects the provisional residency budget after sizing the
    /// session but before adoption. Refusing once governed prevents silently
    /// shrinking a lease while pages may already be resident.
    pub fn set_ungoverned_budget(
        &self,
        budget_bytes: u64,
    ) -> Result<u64, nxrt_memory_api::MemoryError> {
        let mut inner = self.inner.lock().expect("residency lock poisoned");
        if inner.lease.is_some() || inner.mapped_allowance.is_some() {
            return Ok(inner.policy.budget);
        }
        let old = inner.policy.budget;
        inner.policy.budget = budget_bytes;
        replace_global_budget(old, budget_bytes);
        Ok(inner.policy.budget)
    }

    /// Replace a locally chosen budget with one leased from `governor`.
    ///
    /// The execution provider is built before the engine's governor exists, so
    /// the cache starts with the operator's figure or a default. This is where
    /// that becomes a claim the rest of the system can see. Nothing has paged in
    /// yet at that point, so no resident bytes are stranded by the swap.
    ///
    /// Asks for the budget it already had. That figure is what the operator
    /// pinned or what the EP defaulted to; the governor's job here is to say
    /// whether the device can actually afford it alongside everything else, not
    /// to invent a different number.
    ///
    /// # Errors
    ///
    /// If the tier cannot grant it. The budget is left as it was, so a caller
    /// that chooses to continue ungoverned is no worse off than before -- but it
    /// now knows.
    pub fn adopt_governed_budget(
        &self,
        governor: &dyn nxrt_memory_governor::MemoryAuthority,
        tier: nxrt_memory_api::Tier,
        holder: nxrt_memory_governor::HolderId,
    ) -> Result<u64, nxrt_memory_api::MemoryError> {
        if let Some(physical) = self.physical.get() {
            if physical.governor.authority_id(Tier::Device) != governor.authority_id(tier) {
                return Err(nxrt_memory_api::MemoryError::InvalidRequest {
                    tier: tier.name(),
                    requested: 0,
                    reason: "VMM weight residency was built with a different physical-memory authority",
                });
            }
            let mut inner = self.lock();
            if inner.mapped_allowance.is_none() {
                inner.mapped_allowance = Some(governor.reserve_mapped_allowance(
                    tier,
                    inner.policy.budget,
                    nxrt_memory_api::MemoryRole::Weights,
                    holder,
                )?);
            }
            return Ok(inner.policy.budget);
        }
        let requested = {
            let inner = self.inner.lock().expect("residency lock poisoned");
            if inner.lease.is_some() {
                return Ok(inner.policy.budget);
            }
            inner.policy.budget
        };
        let lease = governor.reserve(
            tier,
            requested,
            nxrt_memory_api::MemoryRole::Weights,
            holder,
        )?;
        let granted = lease.bytes();
        let mut inner = self.inner.lock().expect("residency lock poisoned");
        let old = inner.policy.budget;
        inner.policy.budget = granted;
        inner.lease = Some(lease);
        replace_global_budget(old, granted);
        Ok(granted)
    }

    /// Current [`nxrt_ep_api::ResizeSafePoint`] snapshot for this
    /// cache: capture state comes from `runtime`, pending-deferred-release
    /// count comes from the installed provider queue (`0` when none is
    /// installed, matching `reclaim_mapped`'s own "no queue" refusal path),
    /// and in-flight admission comes from the existing bookkeeping this
    /// residency already tracks for the quarantine/no-progress paths.
    /// `multi_device` is always `true` when `device_count` is more than one:
    /// no existing barrier/authority in this codebase coordinates a resize
    /// across devices/TP, so a caller running under TP must pass its own
    /// device count and this fails closed rather than invent one.
    pub fn resize_safe_point(&self, device_count: usize) -> nxrt_ep_api::ResizeSafePoint {
        let capturing = self.runtime.is_capturing().unwrap_or(true);
        let pending_deferred_releases = self
            .queue
            .as_ref()
            .map_or(0, |queue| queue.pending() as u64);
        let admission_in_flight = !in_flight_fill_quarantine()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty();
        nxrt_ep_api::ResizeSafePoint {
            capturing,
            pending_deferred_releases,
            admission_in_flight,
            multi_device: device_count > 1,
            routed_guards_active: self.routed_guards_active.load(Ordering::SeqCst),
        }
    }

    /// Select the asynchronous (default `true`) vs synchronous page-in path.
    /// Install the provider/context-owned deferred release queue.
    ///
    /// Every page this cache hands out then releases its device memory through
    /// that queue, after completion events recorded on both the compute and the
    /// copy stream — so an eviction never drains a stream and a page's backing
    /// stays alive until the release terminally completes.
    pub fn with_deferred_release_queue(mut self, queue: Arc<CudaDeferredReleaseQueue>) -> Self {
        self.queue = Some(queue);
        self
    }

    pub fn install_context_scope(
        &self,
        scope: nxrt_memory_governor::MemoryContextScope,
    ) -> Result<(), &'static str> {
        self.context_scope
            .set(scope)
            .map_err(|_| "weight residency context scope was already installed")
    }

    fn enter_context_operation(
        &self,
    ) -> Result<Option<nxrt_memory_governor::MemoryContextOperation>, WeightHandleError> {
        if self.context_terminated.load(Ordering::Acquire) {
            return Err(WeightHandleError::DeviceBinding(
                "weight residency belongs to a terminated provider context".into(),
            ));
        }
        self.context_scope
            .get()
            .map(nxrt_memory_governor::MemoryContextScope::enter)
            .transpose()
            .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
    }

    /// Discharge residency-owned authority capacity after externally confirmed
    /// context termination. No CUDA operation is performed.
    pub fn confirm_context_terminated(&self) {
        if self.context_terminated.swap(true, Ordering::AcqRel) {
            return;
        }
        let (allowance, lease) = {
            let mut inner = self.lock();
            // Context loss is terminal for every baked address. In particular,
            // a refill that was pending when teardown was confirmed must not
            // later restore the slot to idle and expose a pointer into the dead
            // context; finish_refill's compare-exchange preserves this poison.
            for slot in inner.slots.values() {
                slot.state.poison();
            }
            let allowance = inner.mapped_allowance.take();
            let lease = inner.lease.take();
            inner.policy.budget = 0;
            (allowance, lease)
        };
        if let Some(allowance) = allowance {
            allowance.confirm_context_terminated();
        }
        drop(lease);
    }

    /// The deferred release queue this cache hands page releases to.
    pub fn deferred_release_queue(&self) -> Option<&Arc<CudaDeferredReleaseQueue>> {
        self.queue.as_ref()
    }

    pub fn with_async_pagein(self, async_pagein: bool) -> Self {
        let _ = async_pagein;
        self
    }

    /// Select whether dense per-layer weights use scan-resistant residency.
    pub fn with_scan_resistant_dense(mut self, scan_resistant_dense: bool) -> Self {
        self.scan_resistant_dense = scan_resistant_dense;
        self
    }

    /// Select the rejected byte-aware admission experiment for isolated policy
    /// tests. CUDA provider construction never exposes an enabled pager.
    pub fn with_byte_aware_residency(mut self, byte_aware: bool) -> Self {
        self.byte_aware = byte_aware;
        self
    }

    /// Select the eviction victim order for the size-blind admission path (#888
    /// investigation). Default [`EvictOrderProbe::Lru`] is byte-identical to the
    /// shipped path; other orders isolate whether decode correctness depends on
    /// eviction order independently of byte-aware's retain-vs-bypass change.
    pub fn with_evict_order_probe(mut self, evict_order_probe: EvictOrderProbe) -> Self {
        self.evict_order_probe = evict_order_probe;
        self
    }

    /// Select the zero-copy hybrid (#864): read the cold, over-budget weight
    /// remainder in place from host-mapped memory instead of copying it into
    /// VRAM every decode step. Only effective once VMM stable-VA admission is
    /// installed; inert (byte-identical) otherwise.
    pub fn with_zero_copy_hybrid(mut self, zero_copy_hybrid: bool) -> Self {
        self.zero_copy_hybrid = zero_copy_hybrid;
        self
    }

    /// Use the production VMM arena and its existing committed-byte authority
    /// for weight pages. The configured cache budget remains an observability
    /// value; admission is governed by incremental authority-owned bytes, not
    /// by a second private lease.
    pub fn with_vmm_admission(
        self,
        allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
        governor: Arc<dyn nxrt_memory_governor::MemoryAuthority + Send + Sync>,
    ) -> Result<Self, WeightHandleError> {
        if self.lock().lease.is_some() {
            return Err(WeightHandleError::DeviceBinding(
                "cannot install VMM physical admission on a cache that already holds a \
                 content-byte governor lease"
                    .into(),
            ));
        }
        if !vmm_committed_authority_matches(allocator.as_ref(), governor.as_ref()) {
            return Err(WeightHandleError::DeviceBinding(format!(
                "VMM weight residency and its governor must share one committed-byte \
                     authority (allocator: {:?}, governor: {:?})",
                allocator.committed_byte_authority(),
                governor.authority_id(Tier::Device)
            )));
        }
        let _ = self.physical.set(PhysicalAdmission {
            allocator,
            governor,
        });
        Ok(self)
    }

    pub(crate) fn install_vmm_admission(
        &self,
        allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
        governor: Arc<dyn nxrt_memory_governor::MemoryAuthority + Send + Sync>,
    ) -> Result<(), WeightHandleError> {
        if self.lock().lease.is_some() {
            return Err(WeightHandleError::DeviceBinding(
                "cannot install VMM physical admission on a cache that already holds a \
                 content-byte governor lease"
                    .into(),
            ));
        }
        if !vmm_committed_authority_matches(allocator.as_ref(), governor.as_ref()) {
            return Err(WeightHandleError::DeviceBinding(format!(
                "VMM weight residency and its governor must share one committed-byte \
                     authority (allocator: {:?}, governor: {:?})",
                allocator.committed_byte_authority(),
                governor.authority_id(Tier::Device)
            )));
        }
        self.physical
            .set(PhysicalAdmission {
                allocator,
                governor,
            })
            .map_err(|_| {
                WeightHandleError::DeviceBinding(
                    "VMM weight residency admission was installed more than once".into(),
                )
            })
    }

    fn eviction_for(&self, boundary: LazyWeightBoundary) -> WeightEvictionPolicy {
        eviction_for_boundary(self.scan_resistant_dense, boundary)
    }

    /// Look up `key`, marking it most-recently-used and counting a hit.
    fn get_hit(&self, key: u64) -> Option<Arc<CudaWeightPage>> {
        let mut inner = self.lock();
        if let Some(page) = inner.pages.get(&key).cloned() {
            // A pinned refill writes this resident page after releasing `inner`.
            // Decline every fast-path lookup until the refill has terminally
            // completed; resident_vmm_with will return a retryable pending error
            // or a terminal poisoned error without exposing the pointer.
            if inner
                .slots
                .get(&key)
                .is_some_and(|slot| slot.state.status() != SlotStatus::Idle)
            {
                return None;
            }
            let is_pinned = inner.pinned.contains(&key);
            // #945 experiment 1: when forcing a periodic re-fill of a pinned key,
            // decline the fast-path hit here so the caller falls through to the
            // fill path (`resident_vmm_with`), which re-copies the host source
            // into the *same* resident device VA. The page is never evicted or
            // re-admitted; only its bytes are rewritten. With the env unset this
            // is skipped and the shipped hit path is byte-for-byte unchanged.
            if is_pinned && pin_refill_every().is_some() {
                return None;
            }
            inner.record_hit(key);
            // #945 experiment 2/3: the retained lm_head is read once per decode
            // step through this fast path (its device pointer is not re-resolved
            // elsewhere), so this is where a stale device copy would be observed.
            if is_pinned && pin_checksum_keys().is_some_and(|keys| keys.contains(&key)) {
                let step = {
                    let counter = inner.pin_hit_step.entry(key).or_insert(0);
                    *counter += 1;
                    *counter
                };
                let baseline = inner.pin_granule_hashes.get(&key).cloned();
                let (ptr, len) = (page.ptr, page.len);
                drop(inner);
                if let Some(baseline) = baseline {
                    match self.hash_page_granules(ptr, len) {
                        Ok(current) => report_pin_granule_diff(key, step, &baseline, &current),
                        Err(error) => eprintln!(
                            "weight_pin_checksum[#945]: key={key} step={step} readback failed: {error}"
                        ),
                    }
                }
                return Some(page);
            }
            Some(page)
        } else {
            None
        }
    }

    /// #945 staleness probe: read the current device copy at `ptr..ptr+len` back
    /// to the host and return a per-granule FNV-1a hash vector. Both streams are
    /// drained first so the read-back observes every fill and kernel enqueued for
    /// prior steps, not an in-flight snapshot. Diagnostic-only: reached only when
    /// a `NXRT_WEIGHT_PIN_CHECKSUM` key is set, never on the shipped path.
    fn hash_page_granules(
        &self,
        ptr: CUdeviceptr,
        len: usize,
    ) -> Result<Vec<u64>, WeightHandleError> {
        self.runtime.drain_for_unmap().map_err(|error| {
            WeightHandleError::DeviceBinding(format!("pin-checksum compute drain: {error}"))
        })?;
        self.runtime.copy_stream().synchronize().map_err(|error| {
            WeightHandleError::DeviceBinding(format!("pin-checksum copy drain: {error}"))
        })?;
        let mut host = vec![0u8; len];
        // SAFETY: `ptr` owns `len` device bytes (it is a live resident page's VA);
        // `dtoh` copies exactly `len` bytes and synchronizes before returning.
        unsafe { self.runtime.dtoh(&mut host, ptr) }.map_err(|error| {
            WeightHandleError::DeviceBinding(format!("pin-checksum dtoh: {error}"))
        })?;
        Ok(host.chunks(PIN_PROBE_GRANULE_BYTES).map(fnv1a_64).collect())
    }

    /// Insert a freshly paged-in `page` under `key`, evicting LRU pages to fit the
    /// budget.
    ///
    /// The compute stream is drained **only when admitting must evict**, so no
    /// in-flight kernel still references an about-to-be-freed page's VRAM (the
    /// original WAR/reuse guarantee). A page-in that fits the budget frees nothing
    /// and therefore skips the sync, letting its async transfer overlap the
    /// current compute. This sync is one of the quantities reported in the
    /// offload counters because an unexpected host drain can erase prefetch
    /// overlap without changing correctness.
    fn admit(
        &self,
        key: u64,
        page: Arc<CudaWeightPage>,
        eviction: WeightEvictionPolicy,
    ) -> Result<Arc<CudaWeightPage>, WeightHandleError> {
        let bytes = page.len() as u64;
        {
            let mut inner = self.lock();
            // A concurrent caller may have populated `key` while we paged in;
            // prefer the already-resident page and drop ours. Dropping it is
            // safe without draining the transfer stream: the page's release is
            // deferred behind completion events recorded on both the compute and
            // the copy stream, so an in-flight upload into it still finishes
            // before its memory is released.
            if let Some(existing) = inner.pages.get(&key).cloned() {
                inner.record_hit(key);
                drop(inner);
                return Ok(existing);
            }
            // Fits without eviction: nothing is freed, so no consumer drain is
            // needed. Admit directly so the async transfer keeps overlapping.
            if inner.policy.can_fit(bytes) {
                inner.insert_page(key, Arc::clone(&page), bytes);
                return Ok(page);
            }
        }
        // Eviction required. This used to drain the compute stream here so an
        // evicted page could not be freed while a consumer was still reading it;
        // the evicted page's release is now deferred behind completion events
        // recorded on both streams, which is the same ordering guarantee without
        // stalling the admission.
        let mut inner = self.lock();
        // Re-check: another thread may have admitted this key meanwhile.
        if let Some(existing) = inner.pages.get(&key).cloned() {
            inner.record_hit(key);
            drop(inner);
            return Ok(existing);
        }
        if eviction == WeightEvictionPolicy::StableResident && !inner.policy.can_fit(bytes) {
            inner.record_bypassed_page_in(key, bytes);
            return Ok(page);
        }
        inner.evict_to_fit(bytes, eviction);
        // Eviction is best effort: a page larger than the whole budget, or
        // pinned pages that cannot be evicted, both leave no room. Admitting
        // anyway is what this used to do, and it left the cache physically
        // holding more than it leased -- a total the governor reported as
        // correct while it was not.
        //
        // So ask for the difference first. Growing is a fresh claim and obeys
        // G4, so a refusal leaves the tier and the lease exactly as they were,
        // and the page-in fails instead of the accounting quietly going wrong.
        if let Some(over) = inner
            .policy
            .resident_bytes
            .saturating_add(bytes)
            .checked_sub(inner.policy.budget)
            .filter(|over| *over > 0)
        {
            match inner.lease.as_mut() {
                Some(lease) => {
                    lease.grow(over).map_err(|error| {
                        WeightHandleError::DeviceBinding(format!(
                            "the weight-residency cache needs {over} bytes beyond its \
                             {} byte budget for a {bytes} byte page, and eviction could not \
                             free them: {error}",
                            inner.policy.budget
                        ))
                    })?;
                    inner.policy.budget = inner.policy.budget.saturating_add(over);
                    replace_global_budget(inner.policy.budget - over, inner.policy.budget);
                }
                // No lease means no governor knows about this cache, so there is
                // nothing to ask and nothing whose total this would falsify.
                // Keep the previous behaviour rather than inventing a refusal
                // the operator never asked for.
                None => {
                    inner.policy.budget = inner.policy.budget.saturating_add(over);
                    replace_global_budget(inner.policy.budget - over, inner.policy.budget);
                }
            }
        }
        inner.insert_page(key, Arc::clone(&page), bytes);
        Ok(page)
    }

    /// Snapshot the cache's activity counters.
    pub fn stats(&self) -> CudaResidencyStats {
        let inner = self.lock();
        let physical_owned_bytes = self
            .physical
            .get()
            .and_then(|physical| physical.allocator.physical_pool_stats())
            .map_or(inner.policy.resident_bytes, |stats| {
                stats.snapshot().total_owned_bytes
            });
        let mapped_physical_bytes = inner
            .mapped_allowance
            .as_ref()
            .map_or(inner.policy.resident_bytes, |allowance| {
                allowance.mapped_bytes()
            });
        CudaResidencyStats {
            budget_bytes: inner.policy.budget,
            resident_bytes: inner.policy.resident_bytes,
            peak_resident_bytes: inner.policy.peak_resident_bytes,
            pages_resident: inner.pages.len() as u64,
            page_ins: inner.policy.page_ins,
            hits: inner.policy.hits,
            evictions: inner.policy.evictions,
            physical_owned_bytes,
            mapped_physical_bytes,
            admission_no_progress: inner.admission_no_progress,
            prefetch_issued: inner.prefetch_stats.issued,
            prefetch_issued_bytes: inner.prefetch_stats.issued_bytes,
            prefetch_promoted: inner.prefetch_stats.promoted,
            prefetch_promote_wait_ns: inner.prefetch_stats.promote_wait_ns,
            prefetch_declined_budget: inner.prefetch_stats.declined_budget,
            prefetch_declined_busy: inner.prefetch_stats.declined_busy,
            prefetch_declined_unsupported: inner.prefetch_stats.declined_unsupported,
            prefetch_declined_resident: inner.prefetch_stats.declined_resident,
            prefetch_declined_pool_capacity: inner.prefetch_stats.declined_pool_capacity,
            pinned_pool_alloc_calls: self.staging_pool.alloc_calls(),
            pinned_pool_reuses: self.staging_pool.reuses(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ResidencyInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether page-ins go through the stable-virtual-address VMM path (issue
    /// #716). When `true`, every retained weight `key` is served from a
    /// reserved-once device VA whose physical granules are mapped/unmapped
    /// underneath, so a captured CUDA graph that baked a weight pointer stays
    /// valid across evict→repage. This is the gate the decode session uses to
    /// decide that weight offload no longer forces whole-step graph capture
    /// OFF. `false` means the non-VMM `alloc_raw`/`free_raw` path is in use,
    /// which hands out a different pointer per page-in and is capture-illegal.
    pub fn stable_va_paging_active(&self) -> bool {
        self.physical.get().is_some()
    }

    /// Build a whole-layer prefill double buffer over this residency's runtime
    /// and shared pinned staging pool.
    ///
    /// **Default-off / byte-identical.** Returns [`PrefillReject::Disabled`]
    /// unless [`PREFILL_DOUBLE_BUFFER_ENV`] is set, so the shipped default path
    /// never constructs the pipeline and stays byte-identical. This is the
    /// (deliberately caller-less, primitive-only) opt-in entry: it reserves two
    /// stable staging slots so layer `N` computes while layer `N+1`'s transfer
    /// overlaps, without becoming a second residency/cache authority — the
    /// native provider domain owns allocation and settlement. The pipeline does
    /// not reserve a separate residency budget or create another quota ledger.
    ///
    /// `layer_bytes` is the largest layer's transfer size the pipeline is sized
    /// for; every layer submitted must fit it. The layer region bytes for each
    /// fill are supplied per call via
    /// [`PrefillLayerRequest`](crate::prefill_double_buffer::PrefillLayerRequest),
    /// not owned by the
    /// pipeline.
    pub fn prefill_double_buffer(
        &self,
        layer_bytes: u64,
    ) -> Result<PrefillDoubleBuffer<CudaPrefillTransfer>, PrefillReject<CudaPrefillError>> {
        if !prefill_double_buffer_enabled() {
            return Err(PrefillReject::Disabled);
        }
        self.build_prefill_double_buffer(layer_bytes)
    }

    /// Construct the pipeline regardless of the env gate. Exposed for the GPU
    /// correctness/overlap tests, which drive the primitive directly; the
    /// shipped code path only reaches it through the gated
    /// [`Self::prefill_double_buffer`].
    #[doc(hidden)]
    pub fn build_prefill_double_buffer(
        &self,
        layer_bytes: u64,
    ) -> Result<PrefillDoubleBuffer<CudaPrefillTransfer>, PrefillReject<CudaPrefillError>> {
        let transfer =
            CudaPrefillTransfer::new(Arc::clone(&self.runtime), Arc::clone(&self.staging_pool));
        PrefillDoubleBuffer::new(transfer, layer_bytes)
    }

    /// Test/advanced override: force the whole-layer prefill double buffer on
    /// (or off) for this residency regardless of [`PREFILL_DOUBLE_BUFFER_ENV`].
    ///
    /// The env gate remains the production default control; this exists so the
    /// wiring can be driven deterministically in tests without mutating
    /// process-global environment under parallel execution. It only flips the
    /// eligibility gate — every downstream refusal (capture, pool capacity,
    /// oversize, boundary) still applies, so it cannot manufacture a
    /// success-shaped path.
    #[doc(hidden)]
    #[must_use]
    pub fn with_prefill_double_buffer_enabled(mut self, enabled: bool) -> Self {
        self.prefill_double_buffer_enabled = enabled;
        self
    }

    /// Try to route an eligible whole-layer `BlockQuantizedMoe` look-ahead
    /// prefetch through the two-slot streaming pipeline.
    ///
    /// Returns [`PrefillRoute::Prefetched`] when an async fill was started (a
    /// later [`Self::prefill_pipeline_page`] for the same `key` redeems it), or
    /// [`PrefillRoute::Declined`] with a typed, property-based reason the caller
    /// falls back to the single-slot path on. Every decision is a *property*
    /// (boundary, storage location, format size, lifecycle), never a model
    /// name.
    ///
    /// The pipeline is built lazily, sized to the first eligible layer's
    /// transfer bytes; a later layer larger than that fixed capacity is declined
    /// *before* prefetch (so a `fill_slot` capacity error can never poison a
    /// slot), while a smaller one fits. When the residency is not
    /// double-buffer-enabled this is a byte-identical no-op: nothing is built
    /// and no CUDA work is issued.
    pub fn prefill_pipeline_prefetch(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn MmapRegionSource,
    ) -> PrefillRoute {
        if !self.prefill_double_buffer_enabled {
            return PrefillRoute::Declined(PrefillWireDecline::Disabled);
        }
        // Whole-layer BlockQuantizedMoe only — the single boundary this
        // streaming primitive stages. Any other boundary is the single-slot
        // path's business.
        if weight.boundary != LazyWeightBoundary::BlockQuantizedMoe {
            return PrefillRoute::Declined(PrefillWireDecline::Boundary);
        }
        // VMM stable-VA admission and the zero-copy hybrid own their own
        // mapping/lifecycle state machines; the streaming pipeline only drives
        // the plain runtime-alloc paging path, mirroring the single-slot
        // prefetch's own decline so the two never both claim a layer.
        if self.physical.get().is_some() || self.zero_copy_hybrid {
            return PrefillRoute::Declined(PrefillWireDecline::Unsupported);
        }
        let bytes = weight.region_bytes_len() as u64;
        if bytes == 0 {
            return PrefillRoute::Declined(PrefillWireDecline::Empty);
        }

        let mut guard = self
            .prefill_pipeline
            .lock()
            .expect("prefill pipeline lock poisoned");
        if guard.is_none() {
            // Lazily size the whole pipeline to this first eligible layer. Uses
            // the ungated builder (the env gate is already proven above), so a
            // build refusal here is a real fail-closed reason (capture active /
            // pool cannot retain two buffers), not the disabled gate.
            match self.build_prefill_double_buffer(bytes) {
                Ok(inner) => {
                    *guard = Some(PrefillPipeline {
                        inner,
                        tickets: HashMap::new(),
                        stats: PrefillWireStats::default(),
                    });
                }
                Err(reject) => {
                    return PrefillRoute::Declined(PrefillWireDecline::Build(reject));
                }
            }
        }
        let pipeline = guard.as_mut().expect("pipeline built above");
        let capacity = pipeline.inner.layer_bytes();
        if bytes > capacity {
            pipeline.stats.declined_oversize += 1;
            return PrefillRoute::Declined(PrefillWireDecline::Oversize {
                layer_bytes: bytes,
                capacity,
            });
        }
        let req = PrefillLayerRequest::new(weight, source);
        match pipeline.inner.prefetch(key, &req) {
            Ok(ticket) => {
                pipeline.tickets.insert(key, ticket);
                pipeline.stats.routed += 1;
                PrefillRoute::Prefetched
            }
            Err(PrefillReject::SlotsBusy) => {
                // Both slots still hold un-released layers (the executor's
                // look-ahead ran deeper than the pipeline's depth of two). Fall
                // back for this layer; a freed slot lets the next one route.
                pipeline.stats.declined_slots_busy += 1;
                PrefillRoute::Declined(PrefillWireDecline::Prefetch(PrefillReject::SlotsBusy))
            }
            Err(reject) => {
                pipeline.stats.declined_prefetch += 1;
                PrefillRoute::Declined(PrefillWireDecline::Prefetch(reject))
            }
        }
    }

    /// Redeem a pipeline-prefetched layer for `key`, if one is pending.
    ///
    /// Orders the caller's compute stream after the layer's H2D copy
    /// (enqueue-only, no host sync) and returns a [`PagedWeight`] whose
    /// keep-alive releases the slot back to the pipeline when the kernel binding
    /// drops. Returns `Ok(None)` when `key` was not routed through the pipeline,
    /// so the caller uses the single-slot page path unchanged.
    pub fn prefill_pipeline_page(
        self: &Arc<Self>,
        key: u64,
        device: DeviceId,
    ) -> Result<Option<PagedWeight>, WeightHandleError> {
        if !self.prefill_double_buffer_enabled {
            return Ok(None);
        }
        let mut guard = self
            .prefill_pipeline
            .lock()
            .expect("prefill pipeline lock poisoned");
        let Some(pipeline) = guard.as_mut() else {
            return Ok(None);
        };
        let Some(ticket) = pipeline.tickets.remove(&key) else {
            return Ok(None);
        };
        let view = match pipeline.inner.wait(&ticket) {
            Ok(view) => view,
            Err(reject) => {
                pipeline.stats.wait_failed += 1;
                // The staged bytes for this key are unusable (slot reused out
                // from under the ticket / poisoned / fence failure). Fail closed
                // rather than serve another layer's bytes; the ticket is already
                // consumed, so there is nothing to release.
                return Err(WeightHandleError::DeviceBinding(format!(
                    "prefill double-buffer wait for key {key}: {reject:?}"
                )));
            }
        };
        pipeline.stats.consumed += 1;
        let device_ptr = raw_ptr(view.device_ptr) as *const std::ffi::c_void;
        let len = view.len;
        drop(guard);

        let keep_alive: Arc<dyn Any + Send + Sync> = Arc::new(PrefillSlotGuard {
            residency: Arc::clone(self),
            ticket: Some(ticket),
        });
        Ok(Some(PagedWeight::new(device_ptr, device, len, keep_alive)))
    }

    /// Release a consumed pipeline slot back for reuse. Best-effort, called from
    /// [`PrefillSlotGuard`]'s `Drop` after the kernel that read the slot has
    /// been dropped: a failure here means the slot was already reused or the
    /// pipeline torn down, so there is nothing to undo.
    fn prefill_pipeline_release(&self, ticket: LayerTicket) {
        if let Ok(mut guard) = self.prefill_pipeline.lock()
            && let Some(pipeline) = guard.as_mut()
            && pipeline.inner.release(ticket).is_ok()
        {
            pipeline.stats.released += 1;
        }
    }

    /// Snapshot of the double-buffer *wiring* counters, or `None` if the
    /// pipeline was never built (disabled, or no eligible layer routed). For
    /// tests/telemetry.
    pub fn prefill_pipeline_stats(&self) -> Option<PrefillWireStats> {
        self.prefill_pipeline
            .lock()
            .ok()?
            .as_ref()
            .map(|pipeline| pipeline.stats)
    }

    /// Snapshot of the primitive's own activity metrics, or `None` if unbuilt.
    pub fn prefill_pipeline_metrics(&self) -> Option<crate::prefill_double_buffer::PrefillMetrics> {
        self.prefill_pipeline
            .lock()
            .ok()?
            .as_ref()
            .map(|pipeline| pipeline.inner.metrics())
    }

    /// Number of pipeline slot-buffer sets quarantined for process lifetime
    /// (transfer failure/poison), or `None` if unbuilt. For leak/accounting
    /// tests.
    pub fn prefill_pipeline_quarantined(&self) -> Option<usize> {
        self.prefill_pipeline
            .lock()
            .ok()?
            .as_ref()
            .map(|pipeline| pipeline.inner.transfer().quarantined_len())
    }

    /// Whether the pipeline has been built (an eligible layer was routed). For
    /// the disabled-path byte-identity assertion.
    pub fn prefill_pipeline_active(&self) -> bool {
        self.prefill_pipeline
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }
}

/// The residency-owned two-slot streaming pipeline plus the map from a paging
/// `key` to the in-flight ticket that redeems it. Lazily built and sized to the
/// first eligible layer. Not a residency/cache authority: it admits nothing to
/// `ResidencyInner::pages`; it stages layer bytes through two stable buffers and
/// hands each straight to the kernel that consumes it.
struct PrefillPipeline {
    inner: PrefillDoubleBuffer<CudaPrefillTransfer>,
    /// Paging key -> ticket for a layer prefetched but not yet consumed.
    tickets: HashMap<u64, LayerTicket>,
    stats: PrefillWireStats,
}

/// Keep-alive for a pipeline-paged weight: its `Drop` records the slot's
/// release fence (enqueue-only) so the two-slot pipeline can reuse the slot for
/// a later layer once the kernel that read it has finished. The executor holds
/// exactly one per paged weight for the kernel's lifetime via [`PagedWeight`]'s
/// keep-alive, so slot release is tied to weight-binding drop.
struct PrefillSlotGuard {
    residency: Arc<CudaWeightResidency>,
    ticket: Option<LayerTicket>,
}

impl Drop for PrefillSlotGuard {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take() {
            self.residency.prefill_pipeline_release(ticket);
        }
    }
}

/// Per-layer counters for the whole-layer prefill double-buffer *wiring*
/// (residency-level routing), distinct from the primitive's own
/// [`crate::prefill_double_buffer::PrefillMetrics`]. Every `declined_*` field is
/// a property-based routing refusal, so a test attributes each declined layer to
/// its exact cause without matching on model names.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrefillWireStats {
    /// Layers whose prefetch the pipeline accepted (async fill started).
    pub routed: u64,
    /// Layers redeemed by a later page-in (consumed a Ready slot).
    pub consumed: u64,
    /// Slots released back for reuse after the kernel dropped its binding.
    pub released: u64,
    /// Larger than the pipeline's fixed slot capacity; declined before fill.
    pub declined_oversize: u64,
    /// Both slots still busy (look-ahead deeper than depth two); declined.
    pub declined_slots_busy: u64,
    /// Prefetch refused for any other typed reason (e.g. capture went active).
    pub declined_prefetch: u64,
    /// A redeem found its slot no longer serving the ticket (stale/poisoned).
    pub wait_failed: u64,
}

/// Typed, property-based reason a layer was not routed through the double-buffer
/// pipeline. None of these is an error — each tells the caller to use the
/// single-slot path for this layer.
#[derive(Debug)]
pub enum PrefillWireDecline {
    /// The residency is not double-buffer-enabled (default).
    Disabled,
    /// Not a whole-layer `BlockQuantizedMoe` weight.
    Boundary,
    /// A VMM/zero-copy-hybrid residency owns this layer's lifecycle instead.
    Unsupported,
    /// The layer has zero transfer bytes.
    Empty,
    /// The layer exceeds the pipeline's fixed slot capacity.
    Oversize {
        /// This layer's transfer bytes.
        layer_bytes: u64,
        /// The pipeline's fixed per-slot capacity.
        capacity: u64,
    },
    /// Building the pipeline failed closed (capture active / pool capacity).
    Build(PrefillReject<CudaPrefillError>),
    /// The primitive refused the prefetch (slots busy / capture / transfer).
    Prefetch(PrefillReject<CudaPrefillError>),
}

/// Outcome of routing a layer to the double-buffer pipeline.
#[derive(Debug)]
pub enum PrefillRoute {
    /// The pipeline started an async fill for this key; a later
    /// [`CudaWeightResidency::prefill_pipeline_page`] for the same key redeems
    /// it.
    Prefetched,
    /// The pipeline declined; the caller uses the single-slot path.
    Declined(PrefillWireDecline),
}

impl std::fmt::Debug for CudaWeightResidency {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaWeightResidency")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl nxrt_memory_governor::ReclaimableMappedHolder for CudaWeightResidency {
    fn allowance(&self) -> nxrt_memory_governor::MappedAllowance {
        self.lock()
            .mapped_allowance
            .clone()
            .expect("registered VMM weight residency must have a mapped allowance")
    }

    fn reclaim_priority(&self) -> u32 {
        0
    }

    fn mapped_bytes(&self) -> u64 {
        self.lock()
            .mapped_allowance
            .as_ref()
            .map_or(0, |allowance| allowance.mapped_bytes())
    }

    fn reclaim_mapped(
        &self,
        target_bytes: u64,
    ) -> Result<nxrt_memory_governor::MappedReclaimReport, nxrt_memory_api::MemoryError> {
        let allowance = self.allowance();
        let before = allowance.mapped_bytes();
        let mut inner = self.lock();
        let max_attempts = inner.pages.len();
        let mut attempts = 0usize;
        while before.saturating_sub(allowance.mapped_bytes()) < target_bytes
            && attempts < max_attempts
        {
            let Some(queue) = self.queue.as_ref().cloned() else {
                return Err(nxrt_memory_api::MemoryError::InvalidRequest {
                    tier: Tier::Device.name(),
                    requested: target_bytes,
                    reason: "mapped weight reclaim requires the provider deferred-release queue",
                });
            };
            let Some(key) = inner.next_evictable_key(WeightEvictionPolicy::Lru) else {
                break;
            };
            inner.remove_page(key);
            attempts += 1;
            if !queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT) {
                let reclaimed = before.saturating_sub(allowance.mapped_bytes());
                return Err(nxrt_memory_api::MemoryError::CapacityUnavailable {
                    tier: Tier::Device.name(),
                    requested: target_bytes,
                    available: reclaimed,
                    role: allowance.role(),
                    detail: format!(
                        "deferred weight reclaim did not settle within \
                             {DEFERRED_RELEASE_WAIT_TIMEOUT:?}; mapped capacity remains charged"
                    ),
                    // A timeout, not a refusal from underneath: nothing
                    // declined this, the queue simply had not finished.
                    source: None,
                });
            }
        }
        let reclaimed = before.saturating_sub(allowance.mapped_bytes());
        Ok(nxrt_memory_governor::MappedReclaimReport {
            target_bytes,
            reclaimed_bytes: reclaimed,
        })
    }
}

impl Drop for CudaWeightResidency {
    fn drop(&mut self) {
        let budget = self
            .inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .policy
            .budget;
        let resident = self
            .inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .policy
            .resident_bytes;
        replace_global_budget(budget, 0);
        let _ = GLOBAL_CONTENT_RESIDENT_BYTES.try_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |current| Some(current.saturating_sub(resident)),
        );
    }
}

impl ResidencyInner {
    /// Record a cache hit for `key`: mark it most-recently-used and bump the
    /// per-instance and process-global hit counters.
    ///
    /// Also accumulates the **bytes** served from residency. The count-based hit
    /// rate is a poor proxy for streaming cost, because the resident set skews
    /// toward many small tensors (norms, biases) while misses skew toward few
    /// large ones. Measured on qwen14b-zp: raising the weight budget moved the
    /// count hit rate 57.09% -> 81.31% while the byte gap to the streaming floor
    /// *widened* from 1.78x to 2.30x (#857). `htod_bytes` drives cost, so the
    /// byte-weighted rate `hit_bytes / (hit_bytes + htod_bytes)` is the metric
    /// residency-policy work must be judged on (#837 item 3).
    fn record_hit(&mut self, key: u64) {
        self.policy.record_hit(key);
        GLOBAL_HITS.fetch_add(1, Ordering::Relaxed);
        if let Some(page) = self.pages.get(&key) {
            GLOBAL_HIT_BYTES.fetch_add(page.len as u64, Ordering::Relaxed);
            record_key_trace(key, page.len as u64, KeyTraceEvent::Hit);
        }
    }

    /// Insert a freshly paged-in `page` of `bytes` under `key`, updating the
    /// order, residency accounting, and the page-in counters.
    fn insert_page(&mut self, key: u64, page: Arc<CudaWeightPage>, bytes: u64) {
        record_key_trace(key, bytes, KeyTraceEvent::Retained);
        self.pages.insert(key, page);
        self.policy.insert_page(key, bytes);
        let global_resident = GLOBAL_CONTENT_RESIDENT_BYTES
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        GLOBAL_PEAK_RESIDENT_BYTES.fetch_max(global_resident, Ordering::Relaxed);
        GLOBAL_PAGE_INS.fetch_add(1, Ordering::Relaxed);
    }

    /// Count a miss whose freshly paged-in allocation is returned directly to
    /// the caller instead of becoming part of the resident set.
    fn record_bypassed_page_in(&mut self, key: u64, bytes: u64) {
        record_key_trace(key, bytes, KeyTraceEvent::Bypass);
        self.policy.record_page_in();
        GLOBAL_PAGE_INS.fetch_add(1, Ordering::Relaxed);
        GLOBAL_BYPASSED_PAGE_INS.fetch_add(1, Ordering::Relaxed);
        GLOBAL_BYPASSED_PAGE_IN_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Add `key` (of `bytes`) to the static hot-set pin so it is never selected
    /// as an eviction victim again (#837 item 3). Idempotent; updates the live
    /// pinned-set gauges once per distinct key.
    fn mark_pinned(&mut self, key: u64, bytes: u64) {
        if self.pinned.insert(key) {
            self.pinned_bytes = self.pinned_bytes.saturating_add(bytes);
            GLOBAL_PINNED_KEYS.fetch_add(1, Ordering::Relaxed);
            GLOBAL_PINNED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    fn next_evictable_key(&self, eviction: WeightEvictionPolicy) -> Option<u64> {
        self.policy
            .next_evictable_index(eviction, &mut |key| {
                !self.pinned.contains(&key)
                    && self.slot_is_idle(key)
                    && self
                        .pages
                        .get(&key)
                        .is_some_and(|page| Arc::strong_count(page) == 1)
            })
            .map(|index| self.policy.order[index])
    }

    /// Smallest evictable resident page as `(key, bytes)`, or `None` when no
    /// page is evictable.
    ///
    /// "Evictable" is the same predicate [`Self::next_evictable_key`] uses: the
    /// cache must be the page's sole owner (`Arc::strong_count == 1`) and the key
    /// must not be pinned, so a page still read by an in-flight kernel — or held
    /// in the static hot set — is never a candidate. Byte-aware admission uses
    /// this to displace only the cheapest resident, protecting the large tensors
    /// that dominate streaming cost (#837 item 3).
    fn smallest_evictable(&self) -> Option<(u64, u64)> {
        let mut best: Option<(u64, u64)> = None;
        for (&key, &bytes) in &self.policy.bytes_by_key {
            let evictable = !self.pinned.contains(&key)
                && self.slot_is_idle(key)
                && self
                    .pages
                    .get(&key)
                    .is_some_and(|page| Arc::strong_count(page) == 1);
            if evictable && best.is_none_or(|(_, best_bytes)| bytes < best_bytes) {
                best = Some((key, bytes));
            }
        }
        best
    }

    /// Select the eviction victim for the size-blind admission path under the
    /// #888 eviction-order probe. [`EvictOrderProbe::Lru`] delegates to
    /// [`Self::next_evictable_key`], so the default path is byte-identical to
    /// the shipped code. Every variant applies the identical "evictable" filter
    /// (`Arc::strong_count == 1` and not pinned), so no order can ever target a
    /// page still read by an in-flight kernel or held in the static hot set —
    /// the only thing that changes is *which* unreferenced page is freed for
    /// physical room.
    fn evictable_key_by_probe(
        &self,
        probe: EvictOrderProbe,
        eviction: WeightEvictionPolicy,
    ) -> Option<u64> {
        let is_evictable = |key: u64| -> bool {
            !self.pinned.contains(&key)
                && self.slot_is_idle(key)
                && self
                    .pages
                    .get(&key)
                    .is_some_and(|page| Arc::strong_count(page) == 1)
        };
        match probe {
            EvictOrderProbe::Lru => self.next_evictable_key(eviction),
            EvictOrderProbe::Mru => self
                .policy
                .order
                .iter()
                .rev()
                .copied()
                .find(|&k| is_evictable(k)),
            EvictOrderProbe::Smallest => self.smallest_evictable().map(|(key, _)| key),
            EvictOrderProbe::Largest => {
                let mut best: Option<(u64, u64)> = None;
                for (&key, &bytes) in &self.policy.bytes_by_key {
                    if is_evictable(key) && best.is_none_or(|(_, best_bytes)| bytes > best_bytes) {
                        best = Some((key, bytes));
                    }
                }
                best.map(|(key, _)| key)
            }
        }
    }

    fn remove_page(&mut self, key: u64) {
        if self.pages.remove(&key).is_some()
            && let Some(bytes) = self.policy.remove_page(key)
        {
            let _ = GLOBAL_CONTENT_RESIDENT_BYTES.try_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |current| Some(current.saturating_sub(bytes)),
            );
            GLOBAL_EVICTIONS.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn remove_page_after_stream_sync(&mut self, key: u64) {
        let Some(page) = self.pages.remove(&key) else {
            return;
        };
        let bytes = self.policy.remove_page(key);
        if let Ok(mut page) = Arc::try_unwrap(page) {
            page.retire_after_stream_sync();
        }
        if let Some(bytes) = bytes {
            let _ = GLOBAL_CONTENT_RESIDENT_BYTES.try_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |current| Some(current.saturating_sub(bytes)),
            );
            GLOBAL_EVICTIONS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Evict currently-unreferenced pages until admitting `incoming` bytes fits
    /// the budget (best effort; stops when nothing more is evictable).
    fn evict_to_fit(&mut self, incoming: u64, eviction: WeightEvictionPolicy) {
        let evicted = {
            let pages = &self.pages;
            let slots = &self.slots;
            self.policy.evict_to_fit(incoming, eviction, |key| {
                slots
                    .get(&key)
                    .is_none_or(|slot| slot.state.status() == SlotStatus::Idle)
                    && pages
                        .get(&key)
                        .is_some_and(|page| Arc::strong_count(page) == 1)
            })
        };
        for key in evicted {
            if let Some(page) = self.pages.remove(&key) {
                let bytes = page.len() as u64;
                let _ = GLOBAL_CONTENT_RESIDENT_BYTES.try_update(
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                    |current| Some(current.saturating_sub(bytes)),
                );
                GLOBAL_EVICTIONS.fetch_add(1, Ordering::Relaxed);
                // The page's Drop frees VRAM here when the cache was sole owner.
            }
        }
    }

    fn slot_is_idle(&self, key: u64) -> bool {
        self.slots
            .get(&key)
            .is_none_or(|slot| slot.state.status() == SlotStatus::Idle)
    }
}
