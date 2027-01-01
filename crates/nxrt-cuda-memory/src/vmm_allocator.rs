//! Device memory from the CUDA virtual memory APIs, on one CUDA device.
//!
//! # Why not `cuMemAlloc`
//!
//! `cuMemAlloc` allocates virtual *and* physical memory together. That is the
//! "reservation-based" model vAttention
//! ([arXiv 2405.04437](https://arxiv.org/abs/2405.04437)) identifies as the
//! root of the problem PagedAttention exists to work around: because you cannot
//! reserve an address range without also taking the physical memory behind it,
//! a buffer that might grow has to either take its maximum up front or be
//! stitched together from blocks that are not adjacent.
//!
//! The CUDA VMM APIs separate the two. `cuMemAddressReserve` takes address
//! space, which is free and effectively unlimited; `cuMemCreate` plus
//! `cuMemMap` take physical memory, in granules. So a buffer can hold one
//! contiguous address range for its whole lifetime while the physical memory
//! under it grows and shrinks.
//!
//! # Why this also fixes the accounting
//!
//! The memory ledger charges standing claims rather than allocations, because
//! a governor round-trip on every `Alloc` an execution provider makes would
//! cost more than the precision is worth (#652).
//!
//! Under VMM that trade changes, and it changes in a way that makes the strict
//! answer affordable. Physical memory is taken in granules -- 2 MiB on every
//! CUDA device we have looked at -- so a 4 GiB working set is roughly two
//! thousand commits over the life of a session rather than a charge per tensor
//! per inference. Charging every commit is therefore both **complete** and off
//! the hot path: the allocations that dominate by count are handed out from
//! granules that are already mapped and never reach the governor at all.
//!
//! What the ledger holds is the committed bytes. Reserved address space is not
//! charged, because it is not memory.
//!
//! # Granularity and who this is for
//!
//! CUDA's minimum granularity is 2 MiB. vAttention patches the open-source UVM
//! driver down to 64 KiB because at server concurrency the internal
//! fragmentation of 2 MiB granules is severe. That patch is not portable and we
//! do not take it: this runtime targets local, low-concurrency use, where the
//! waste is a few percent of a card rather than a multiple of it.
//!
//! Suballocation is what keeps that true. A granule is shared by as many
//! allocations as fit in it, so the fragmentation bound is one partially-used
//! granule per *arena*, not per allocation. An allocator that gave every
//! request its own granule would turn ONNX Runtime's many small tensors into
//! 2 MiB each, which is the failure mode this design exists to avoid.
//!
//! # Why there is no eager alternative to fall back to
//!
//! This is the **only** built-in CUDA memory mechanism. The eager `cuMemAlloc`
//! allocator that used to sit beside it, and the environment flag that chose
//! between them, are gone: a second built-in mechanism means every accounting,
//! capture-safety and teardown invariant has to hold twice, and the eager one
//! could not hold the capture-safety half at all. A caller who needs a
//! different mechanism supplies it through the ordinary `DeviceAllocator`
//! contract instead of flipping a flag.

use std::collections::{BTreeMap, BTreeSet};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_memory_api::{
    AllocationCommitRange, AllocationReleaseOutcome, AllocationReleaseState, DeviceAllocator,
    DeviceKey, MemoryError, MemoryRole, QuarantineReason, ResidualOwnership, SharedDevicePrefix,
    SharedMapping, SharedPrefixCommitInfo, Tier, VirtualBacking as MemoryVirtualBacking,
};
use nxrt_memory_governor::{
    HolderId, MappedPhysicalCapacityToken, MemoryAuthority, MemoryAuthorityId, MemoryLease,
};
use nxrt_virtual_memory::{PhysicalMemoryAccounting, ReservationBacking};

use crate::release::{MappedBlock, SpanReleaseReport, block_bytes};
use crate::virtual_memory::{
    CudaVirtualBacking, PhysicalHandlePool, PhysicalHandlePoolStats, PhysicalLocation,
    RangeDecommit, SharedPrefixReservation,
};
use cudarc::driver::CudaContext;

/// Opt-in retained-byte bound for the production physical-handle pool.
///
/// When unset, the standalone (plugin) VMM path falls back to the
/// `default_pool_bytes` its caller supplies (issue #956), so scratch reuse is
/// pooled by default.
///
/// # Why there is no companion switch that turns the arena itself on
///
/// There used to be one (`ONNX_GENAI_CUDA_VMM`). It existed because the arena
/// was the alternative to an eager `cuMemAlloc` allocator and the default was
/// not to be moved until the arena had been measured against it. The arena is
/// now the only built-in mechanism, so there is nothing for a switch to select
/// between: an unset flag would have to mean "use the arena" and a set one
/// would mean the same thing.
pub const CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV: &str = "NXRT_CUDA_PHYSICAL_HANDLE_POOL_BYTES";

/// Parse a retained-byte pool bound, without reading the environment.
///
/// Split from [`physical_handle_pool_bytes`] so the parsing rules can be
/// asserted directly. A test that has to set a process-global environment
/// variable to reach them races every other test in the binary, and a racy
/// test is one that will eventually be quietened rather than fixed.
fn parse_physical_handle_pool_bytes(value: Option<&str>) -> Option<usize> {
    value
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&bytes| bytes > 0)
}

fn physical_handle_pool_bytes() -> Option<usize> {
    parse_physical_handle_pool_bytes(
        std::env::var(CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV)
            .ok()
            .as_deref(),
    )
}

/// Whether VMM allocations use the authority-owned production handle pool.
///
/// The arena is always the mechanism, so this asks only whether an explicit
/// retained-byte bound was configured for it.
pub fn production_physical_pool_enabled() -> bool {
    physical_handle_pool_bytes().is_some()
}
/// The device tier name used in errors raised before a governor is consulted.
const TIER: &str = "device";

/// Process-global VMM arena counters.
///
/// # Why these are global rather than per-arena
///
/// A caller profiling a run wants to know what the arena did, and it holds a
/// session rather than an allocator -- the allocator is several layers down
/// inside an execution provider. Threading a handle out for the sake of a
/// number is more coupling than the number is worth, and this repository
/// already answers the same question the same way for weight offload
/// (`global_offload_stats`).
///
/// # Why byte gauges accompany operation counts
///
/// The arena was once installed, logged that it was installed, and committed
/// **zero bytes** for an entire generation (#659). The log line was true and
/// useless: it could not be told apart from a hook that never fired. The byte
/// gauges answer whether memory is really mapped; the operation counts answer
/// whether the driver is being called too often.
static GLOBAL_COMMITS: AtomicU64 = AtomicU64::new(0);
static GLOBAL_RELEASES: AtomicU64 = AtomicU64::new(0);
static GLOBAL_COMMITTED_BYTES: AtomicU64 = AtomicU64::new(0);
static GLOBAL_RESERVED_BYTES: AtomicU64 = AtomicU64::new(0);
static GLOBAL_PEAK_COMMITTED_BYTES: AtomicU64 = AtomicU64::new(0);
static GLOBAL_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
/// Times a granule was released whose reference count was already zero.
///
/// Always zero in a correct run. A non-zero reading means some allocation
/// committed a granule without taking a reference for it, or released one
/// twice -- an accounting error that would otherwise show up only as another
/// allocation's memory being unmapped underneath it.
static GLOBAL_REF_UNDERFLOWS: AtomicU64 = AtomicU64::new(0);
/// Times a byte counter was decremented below zero and had to be clamped.
///
/// Always zero in a correct run. Every byte subtracted from these counters is
/// supposed to have been added first, so reaching zero from below means a
/// commit path mapped memory without counting it. On a `u64` the natural
/// `fetch_sub` **wraps**, turning a small accounting slip into an enormous
/// number in `--profile` -- which looks like a catastrophic leak and is
/// actually the opposite. Clamping keeps the reading sane; this counter is how
/// the underlying fault stays visible rather than being smoothed away.
static GLOBAL_BYTE_UNDERFLOWS: AtomicU64 = AtomicU64::new(0);
/// Committed bytes the arena could not move from its private startup ledger
/// into the adopted governor.
///
/// Always zero for the reference governor. A non-zero value means a
/// third-party governor kept the compatibility default for `record_committed`
/// and refused a bookkeeping record for bytes already mapped. Continuing is
/// less disruptive than failing a load that can run, but the number must stay
/// visible because downstream admission now reads a ledger that understates
/// device use.
static GLOBAL_UNACCOUNTED_COMMITTED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Subtract without wrapping, recording the fault if the counter would go
/// negative.
///
/// Deliberately does **not** assert. One caller is `Drop`, and a panic there
/// aborts the process instead of failing a test -- the first draft did assert
/// and turned a clean assertion into `STATUS_STACK_BUFFER_OVERRUN` with no
/// message. Recording the fault and letting tests assert on
/// [`GlobalVmmStats::byte_underflows`] keeps the diagnosis readable and keeps
/// `Drop` infallible.
fn subtract_counted(counter: &AtomicU64, amount: u64) {
    let clamped = counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            Some(current.saturating_sub(amount))
        })
        .is_ok_and(|previous| previous < amount);
    if clamped {
        GLOBAL_BYTE_UNDERFLOWS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Snapshot of the process-global VMM arena counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalVmmStats {
    /// `cuMemMap` operations since the process started. Physical handles are
    /// currently one granule each, so this is also the number of granules
    /// mapped.
    pub commits: u64,
    /// Contiguous `cuMemUnmap` runs since the process started. One run may
    /// release several adjacent granules.
    pub releases: u64,
    /// Physical bytes mapped right now.
    pub committed_bytes: u64,
    /// Address space reserved right now. Costs nothing but address space; the
    /// gap between this and `committed_bytes` is the point of the approach.
    pub reserved_bytes: u64,
    /// High-water mark of `committed_bytes`.
    pub peak_committed_bytes: u64,
    /// Spans handed out. Compare with `commits`: many allocations per commit
    /// is granule sharing working, and one commit per allocation would mean
    /// every small tensor is costing a whole 2 MiB granule.
    pub allocations: u64,
    /// Times a granule was released whose reference count was already zero.
    ///
    /// **Anything but zero is a bug**, and the reason this is reported rather
    /// than merely defended against: the release path skips such a granule to
    /// avoid unmapping memory another allocation is still using, which is the
    /// safe action but also a silent one. Without this counter a refcount
    /// imbalance is indistinguishable from correct operation until the wrong
    /// memory is unmapped somewhere else entirely.
    pub ref_underflows: u64,
    /// Times a byte counter would have gone negative and was clamped.
    ///
    /// **Anything but zero is a bug.** Without the clamp a `u64` subtraction
    /// wraps, so a small accounting slip reads as an enormous committed byte
    /// count -- which looks like a catastrophic leak and is actually the
    /// opposite.
    pub byte_underflows: u64,
    /// Committed bytes not recorded in the adopted memory ledger.
    ///
    /// **Anything but zero is a fault.** The memory is mapped, but admission
    /// will not see it through the governor and can therefore over-admit later
    /// work.
    pub unaccounted_committed_bytes: u64,
}

/// Read the process-global VMM arena counters.
///
/// All zero means no arena was ever built -- the state of a process that never
/// constructed a CUDA provider -- and is distinguishable from an arena that was
/// built and never used (`reserved_bytes > 0`, `commits == 0`).
pub fn global_vmm_stats() -> GlobalVmmStats {
    GlobalVmmStats {
        commits: GLOBAL_COMMITS.load(Ordering::Relaxed),
        releases: GLOBAL_RELEASES.load(Ordering::Relaxed),
        committed_bytes: GLOBAL_COMMITTED_BYTES.load(Ordering::Relaxed),
        reserved_bytes: GLOBAL_RESERVED_BYTES.load(Ordering::Relaxed),
        peak_committed_bytes: GLOBAL_PEAK_COMMITTED_BYTES.load(Ordering::Relaxed),
        allocations: GLOBAL_ALLOCATIONS.load(Ordering::Relaxed),
        ref_underflows: GLOBAL_REF_UNDERFLOWS.load(Ordering::Relaxed),
        byte_underflows: GLOBAL_BYTE_UNDERFLOWS.load(Ordering::Relaxed),
        unaccounted_committed_bytes: GLOBAL_UNACCOUNTED_COMMITTED_BYTES.load(Ordering::Relaxed),
    }
}

/// Reset the counters. Tests only -- they are process-global, so a test that
/// reads them must not race another that writes them.
pub fn reset_global_vmm_stats() {
    GLOBAL_COMMITS.store(0, Ordering::Relaxed);
    GLOBAL_RELEASES.store(0, Ordering::Relaxed);
    GLOBAL_COMMITTED_BYTES.store(0, Ordering::Relaxed);
    GLOBAL_RESERVED_BYTES.store(0, Ordering::Relaxed);
    GLOBAL_PEAK_COMMITTED_BYTES.store(0, Ordering::Relaxed);
    GLOBAL_ALLOCATIONS.store(0, Ordering::Relaxed);
    GLOBAL_REF_UNDERFLOWS.store(0, Ordering::Relaxed);
    GLOBAL_BYTE_UNDERFLOWS.store(0, Ordering::Relaxed);
    GLOBAL_UNACCOUNTED_COMMITTED_BYTES.store(0, Ordering::Relaxed);
}

fn note_commit(granularity: usize) {
    GLOBAL_COMMITS.fetch_add(1, Ordering::Relaxed);
    let now = GLOBAL_COMMITTED_BYTES.fetch_add(granularity as u64, Ordering::Relaxed)
        + granularity as u64;
    GLOBAL_PEAK_COMMITTED_BYTES.fetch_max(now, Ordering::Relaxed);
}

fn note_release(bytes: usize) {
    GLOBAL_RELEASES.fetch_add(1, Ordering::Relaxed);
    subtract_counted(&GLOBAL_COMMITTED_BYTES, bytes as u64);
}

fn contiguous_granule_runs(granules: impl IntoIterator<Item = usize>) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    for granule in granules {
        match runs.last_mut() {
            Some((_, end)) if *end == granule => *end += 1,
            _ => runs.push((granule, granule + 1)),
        }
    }
    runs
}

fn invalid(requested: usize, reason: String) -> MemoryError {
    // The variant carries a &'static str; these are constructed once on a
    // failure path, so leaking the formatted text is cheaper than widening the
    // contract crate's error type for one caller.
    let reason: &'static str = Box::leak(reason.into_boxed_str());
    MemoryError::InvalidRequest {
        tier: TIER,
        requested: requested as u64,
        reason,
    }
}

fn round_up(granularity: usize, bytes: usize) -> usize {
    debug_assert!(granularity.is_power_of_two() || granularity > 0);
    bytes.div_ceil(granularity) * granularity
}

/// Which spans of a reservation are handed out, and which granules are mapped.
///
/// Split from [`Arena`] so that it holds no CUDA state. This is where every
/// off-by-one that would corrupt memory lives, and keeping a reservation out
/// of it means it can be tested on a machine with no GPU rather than only
/// where the hardware tests run -- which, as #636 found, was nowhere by
/// default.
#[derive(Debug)]
struct Spans {
    granularity: usize,
    /// Live allocations touching each granule. A granule is committed while
    /// this is non-zero.
    ///
    /// Counting *allocations* rather than bytes is what lets a granule be
    /// shared: the last allocation to leave releases it, and one that merely
    /// shrinks does not.
    granule_refs: Vec<u32>,
    /// Free spans as `offset -> len`, kept coalesced so an allocation freed
    /// next to another leaves one span rather than two.
    free: BTreeMap<usize, usize>,
    /// Live spans as `offset -> span`, so `deallocate` can release exactly the
    /// granules this allocation claimed even when it reserved more address
    /// space than it committed.
    live: BTreeMap<usize, LiveSpan>,
    /// Spans whose release did not reach a terminal state, as `offset -> span`.
    ///
    /// A quarantined span is in neither `free` nor `live`: it can never be
    /// carved again, and every commit, decommit or release naming its address
    /// fails closed rather than pretending it is usable. This is the record
    /// that makes "we still own something we could not give back" a fact the
    /// allocator holds rather than an error message that scrolled past.
    quarantine: BTreeMap<usize, QuarantinedSpan>,
    /// Granules that must not be committed while an old mapping may survive.
    ///
    /// A granule lands here when its `cuMemUnmap` failed: the mapping is still
    /// there, so mapping something else over it would either fail or — far
    /// worse — hand a second allocation an address whose old contents are
    /// still live behind it. Poisoning is per granule rather than per span
    /// because a granule at the boundary of a quarantined span can be shared
    /// with a live neighbour.
    poisoned: BTreeSet<usize>,
    failed_commits: Vec<FailedCommit>,
    /// Bytes currently committed, which is `lease.bytes()` when a lease exists.
    committed: usize,
}

#[derive(Debug)]
struct LiveSpan {
    len: usize,
    /// Recorded so a structured release can report the residual VA exactly as
    /// the caller allocated it, without the caller having to supply it again.
    align: usize,
    committed: BTreeSet<usize>,
}

/// One allocation the allocator still owns after a release that could not
/// finish.
///
/// Every field is a fact the runtime must keep to stay honest: the address
/// range it refuses to reuse, the granules that are still mapped, the physical
/// handles it holds after their mappings went away, the bytes it refunded on
/// each accounting axis, and why. The CUDA context is retained implicitly —
/// the arena's reservation owns it, and a quarantined span keeps the arena
/// alive — so the residual can never outlive the context it belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuarantinedSpan {
    /// Offset of the retained address range inside the arena reservation.
    pub offset: usize,
    /// Length of the retained address range.
    pub len: usize,
    /// The alignment the allocation was made at.
    pub align: usize,
    /// Device address of the retained range.
    pub address: usize,
    /// The device this span's memory belongs to.
    pub device: DeviceKey,
    /// Granules still mapped, with the handles behind them.
    pub still_mapped: Vec<MappedBlock>,
    /// Blocks whose mapping is gone but whose physical handle could not be
    /// given back. Their bytes stay charged on the owned axis.
    pub unmapped_handle_owned: Vec<MappedBlock>,
    /// Bytes refunded on the mapped axis by this release, counted once.
    pub refunded_mapped_bytes: u64,
    /// Physical bytes still owned, across both residual kinds.
    pub retained_owned_bytes: u64,
    pub state: AllocationReleaseState,
    pub reason: QuarantineReason,
    /// Every driver fault, in order, so the cause is never only in a log line.
    pub faults: Vec<String>,
}

impl QuarantinedSpan {
    /// The residual ownership record a release outcome reports.
    pub fn residual(&self) -> ResidualOwnership {
        ResidualOwnership {
            state: self.state,
            reason: self.reason,
            retained_bytes: self.retained_owned_bytes,
            address: self.address,
            align: self.align,
        }
    }

    fn fault_summary(&self) -> String {
        if self.faults.is_empty() {
            return String::from("no driver fault was reported");
        }
        self.faults.join("; ")
    }
}

impl Spans {
    fn new(granularity: usize, capacity: usize) -> Self {
        let mut free = BTreeMap::new();
        free.insert(0, capacity);
        Self {
            granularity,
            granule_refs: vec![0; capacity / granularity],
            free,
            live: BTreeMap::new(),
            quarantine: BTreeMap::new(),
            poisoned: BTreeSet::new(),
            failed_commits: Vec::new(),
            committed: 0,
        }
    }

    fn capacity(&self) -> usize {
        self.granule_refs.len() * self.granularity
    }

    /// The granule indices spanned by `[offset, offset + len)`.
    fn granules(&self, offset: usize, len: usize) -> std::ops::Range<usize> {
        let first = offset / self.granularity;
        let last = (offset + len - 1) / self.granularity;
        first..last + 1
    }

    /// Take the first free span that fits `len` bytes at `align`, splitting it.
    ///
    /// First fit rather than best fit: the request stream here is a session's
    /// tensors, not an adversary, and a best-fit scan costs more than the
    /// fragmentation it saves at this scale.
    fn carve(&mut self, len: usize, align: usize) -> Option<usize> {
        let (&start, &span) = self
            .free
            .iter()
            .find(|&(&start, &span)| aligned_fits(start, span, len, align))?;
        let offset = start.next_multiple_of(align);
        self.free.remove(&start);
        // Whatever alignment skipped at the front stays free.
        if offset > start {
            self.free.insert(start, offset - start);
        }
        let tail = start + span - (offset + len);
        if tail > 0 {
            self.free.insert(offset + len, tail);
        }
        Some(offset)
    }

    /// Retain `[offset, offset + len)` and everything still owned inside it.
    ///
    /// The span goes to neither the free list nor the live map, which is the
    /// whole point: a partially released address that came back to `free`
    /// would be handed to the next allocation with the old mapping still under
    /// part of it.
    fn quarantine_span(&mut self, span: QuarantinedSpan) {
        for block in &span.still_mapped {
            self.poisoned.insert(block.offset / self.granularity);
        }
        self.quarantine.insert(span.offset, span);
    }

    /// Apply one run's release report to the granule bookkeeping and report
    /// the mapped-axis refund.
    ///
    /// Pure by construction — no CUDA state reaches this type — so the rule
    /// that decides whether an address becomes reusable is provable on a
    /// machine with no GPU, which is where it was previously untestable.
    ///
    /// * every granule in the run gives up its reference;
    /// * a granule whose mapping survived takes one back and is poisoned, so
    ///   nothing unmaps or commits it again;
    /// * the refund counts only bytes whose mapping is genuinely gone, whether
    ///   or not the handle behind them could be given back.
    fn settle_release_run(
        &mut self,
        run: std::ops::Range<usize>,
        report: &crate::release::SpanReleaseReport,
    ) -> u64 {
        for granule in run {
            self.granule_refs[granule] = 0;
        }
        for block in &report.still_mapped {
            let granule = block.offset / self.granularity;
            self.granule_refs[granule] = 1;
            self.poisoned.insert(granule);
        }
        let unmapped = report.unmapped_bytes();
        self.committed = self.committed.saturating_sub(unmapped as usize);
        unmapped
    }

    /// The first poisoned granule in `granules`, if any.
    fn first_poisoned(&self, granules: impl IntoIterator<Item = usize>) -> Option<usize> {
        granules
            .into_iter()
            .find(|granule| self.poisoned.contains(granule))
    }

    fn has_unproven_commits(&self) -> bool {
        self.failed_commits
            .iter()
            .any(|record| record.unproven_granules.is_some())
    }

    fn with_raw_access<R>(&self, edit: impl FnOnce() -> R) -> Result<R, MemoryError> {
        if self.failed_commits.is_empty() {
            return Ok(edit());
        }
        Err(invalid(
            0,
            "CUDA raw reservation access refused: this arena still owns a failed range \
             commit; recover its exact residuals or recreate the arena"
                .into(),
        ))
    }

    fn adopt_nonpooled_lease(
        &self,
        lease: &mut MemoryLease,
        governor: &dyn MemoryAuthority,
        holder: HolderId,
    ) -> VmmAdoption {
        let owned = lease.bytes();
        // An unknown attempt might not be represented by the mapped gauge or
        // the nominal lease balance. Keep its original authority pinned.
        if !self.has_unproven_commits()
            && let Ok(replacement) =
                governor.record_committed(Tier::Device, owned, lease.role(), holder)
        {
            *lease = replacement;
            VmmAdoption {
                recorded_bytes: owned,
                unaccounted_bytes: 0,
            }
        } else {
            VmmAdoption {
                recorded_bytes: 0,
                unaccounted_bytes: owned,
            }
        }
    }

    fn validate_shared_prefix_target(
        &self,
        granules: std::ops::Range<usize>,
        allocation_bytes: usize,
    ) -> Result<(), MemoryError> {
        if let Some(granule) = self.first_poisoned(granules.clone()) {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "shared prefix would overlay quarantined CUDA granule {granule}; settle the failed commit or restart the CUDA context/process before remapping it"
                ),
            ));
        }
        for granule in granules {
            if self.granule_refs[granule] != 0 {
                return Err(invalid(
                    allocation_bytes,
                    format!(
                        "shared prefix would overlay granule {granule}, which is already \
                         committed; a shared prefix maps only into an uncommitted region"
                    ),
                ));
            }
        }
        Ok(())
    }

    fn retain_failed_commit(
        &mut self,
        mapped: Vec<MappedBlock>,
        unmapped: Vec<MappedBlock>,
        unknown: Option<&[usize]>,
    ) -> RangeCommitReceipt {
        for block in &mapped {
            let granule = block.offset / self.granularity;
            debug_assert_eq!(self.granule_refs[granule], 0);
            self.granule_refs[granule] = 1;
            self.poisoned.insert(granule);
            self.committed += block.len;
        }
        if let Some(attempted) = unknown {
            self.poisoned.extend(attempted);
        }
        let receipt = RangeCommitReceipt(Arc::new(()));
        self.failed_commits.push(FailedCommit {
            receipt: receipt.clone(),
            mapped,
            unmapped,
            unproven_granules: unknown.map(<[usize]>::to_vec),
        });
        receipt
    }

    fn record_mapping_failure(
        &mut self,
        source: MemoryError,
        mapped: Vec<MappedBlock>,
        unmapped: Vec<MappedBlock>,
    ) -> RangeCommitFailure {
        if mapped.is_empty() && unmapped.is_empty() {
            return RangeCommitFailure::RolledBack(source);
        }
        let mapped_bytes = block_bytes(&mapped);
        let unmapped_owned_bytes = block_bytes(&unmapped);
        let receipt = self.retain_failed_commit(mapped, unmapped, None);
        RangeCommitFailure::Retained {
            source,
            receipt,
            mapped_bytes,
            unmapped_owned_bytes,
        }
    }

    fn record_unknown_commit(
        &mut self,
        source: MemoryError,
        attempted: &[usize],
    ) -> RangeCommitFailure {
        let receipt = self.retain_failed_commit(Vec::new(), Vec::new(), Some(attempted));
        RangeCommitFailure::Unknown { source, receipt }
    }

    fn retry_failed_commit(
        &mut self,
        receipt: &RangeCommitReceipt,
        physical_lease: Option<&mut MemoryLease>,
        release: impl FnOnce(&[MappedBlock]) -> Result<SpanReleaseReport, MemoryError>,
    ) -> Result<RangeCommitRollback, MemoryError> {
        let Some(index) = self
            .failed_commits
            .iter()
            .position(|record| Arc::ptr_eq(&record.receipt.0, &receipt.0))
        else {
            return Err(invalid(0, "range-commit receipt is stale or belongs to a different CUDA arena; use the live receipt returned by this allocator".into()));
        };
        let record = &mut self.failed_commits[index];
        if record.unproven_granules.is_some() || record.mapped.is_empty() {
            return Err(invalid(
                0,
                "range-commit rollback has no exact releasable mapping; restart the CUDA context/process to retire the quarantined ownership".into(),
            ));
        }
        let report = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            release(&record.mapped)
        })) {
            Ok(report) => report?,
            Err(payload) => {
                // A user-defined panic payload can panic in Drop.
                std::mem::forget(payload);
                record.unproven_granules = Some(
                    record
                        .mapped
                        .iter()
                        .map(|block| block.offset / self.granularity)
                        .collect(),
                );
                return Err(invalid(0, "range-commit rollback retry panicked; mapping completion is unknown, so restart the CUDA context/process rather than retrying".into()));
            }
        };
        for block in report.settled.iter().chain(&report.unmapped_handle_owned) {
            let granule = block.offset / self.granularity;
            debug_assert_eq!(self.granule_refs[granule], 1);
            self.granule_refs[granule] = 0;
            self.poisoned.remove(&granule);
            self.committed -= block.len;
        }
        record.mapped.clone_from(&report.still_mapped);
        record
            .unmapped
            .extend_from_slice(&report.unmapped_handle_owned);
        let retained_mapped_bytes = block_bytes(&record.mapped);
        let retained_unmapped_owned_bytes = block_bytes(&record.unmapped);
        if retained_mapped_bytes == 0 && retained_unmapped_owned_bytes == 0 {
            self.failed_commits.swap_remove(index);
        }
        if let Some(lease) = physical_lease {
            lease.shrink(block_bytes(&report.settled));
        }
        Ok(RangeCommitRollback {
            released: report,
            retained_mapped_bytes,
            retained_unmapped_owned_bytes,
        })
    }

    /// Return `[offset, offset + len)` to the free list, merging with either
    /// neighbour so the list cannot fragment into adjacent free spans.
    fn give_back(&mut self, offset: usize, len: usize) {
        debug_assert!(
            !self
                .quarantine
                .values()
                .any(|span| { span.offset < offset + len && offset < span.offset + span.len }),
            "vmm arena: {offset}..{} overlaps a quarantined span and must never return to the \
             free list",
            offset + len
        );
        let mut start = offset;
        let mut end = offset + len;
        if let Some((&before, &span)) = self.free.range(..offset).next_back()
            && before + span == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(&span) = self.free.get(&end) {
            self.free.remove(&end);
            end += span;
        }
        self.free.insert(start, end - start);
    }
}

/// One reserved address range and the bookkeeping over it.
#[derive(Debug)]
struct Arena {
    reservation: <CudaVirtualBacking as ReservationBacking>::Reservation,
    spans: Spans,
    /// The ledger claim covering non-pooled physical handles, even if an
    /// unmap succeeded but disposal failed. Pools carry their own claims.
    ///
    /// Taken at construction at zero bytes so every commit is a `grow` on an
    /// existing claim. That keeps the governor out of this type: a lease is
    /// owned, a `&dyn` borrow is not, and the execution-provider contract
    /// hands over the latter.
    lease: MemoryLease,
    /// One mapped-attribution allowance owns every granule in this arena.
    mapped_owner: Option<usize>,
}

/// Result of moving an arena's committed-byte claim to a real governor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmmAdoption {
    /// Bytes recorded in the adopted governor.
    pub recorded_bytes: u64,
    /// Bytes still held only by the arena's private startup ledger.
    pub unaccounted_bytes: u64,
}

/// Result of atomically admitting physical backing for an existing VMM span.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpanCommit {
    /// Physical bytes newly owned by the shared backing pool.
    ///
    /// Mapping a retained pool handle reports zero because that physical
    /// memory was already authority-owned. Creating a handle reports one
    /// allocation granule.
    pub additional_owned_bytes: u64,
    /// Bytes newly mapped into this allocation.
    pub newly_mapped_bytes: u64,
}

/// Identity of one failed mapping attempt, usable only at its creating arena
/// and while that arena still owns its rollback record. Carries no address or
/// ownership; cloning it cannot duplicate the rollback.
#[derive(Clone, Debug)]
pub struct RangeCommitReceipt(Arc<()>);

#[derive(Debug)]
struct FailedCommit {
    receipt: RangeCommitReceipt,
    mapped: Vec<MappedBlock>,
    unmapped: Vec<MappedBlock>,
    unproven_granules: Option<Vec<usize>>,
}

/// Exact progress of a rollback retry. The retained byte counts include
/// residuals from the original attempt, not just failures on this retry.
#[derive(Debug)]
pub struct RangeCommitRollback {
    pub released: SpanReleaseReport,
    pub retained_mapped_bytes: u64,
    pub retained_unmapped_owned_bytes: u64,
}

/// Failure of a range commit. Success returns [`SpanCommit`] only after the
/// allocation has received every reference. Neither residual outcome grants
/// the requested allocations any new references.
#[derive(Debug)]
pub enum RangeCommitFailure {
    /// No new mapping or unsettled physical handle was left by the attempt.
    RolledBack(MemoryError),
    /// Exact physical residuals are registered with the reservation and pool.
    Retained {
        source: MemoryError,
        receipt: RangeCommitReceipt,
        mapped_bytes: u64,
        unmapped_owned_bytes: u64,
    },
    /// The arena retained ownership without declaring any mapping/refund.
    Unknown {
        source: MemoryError,
        receipt: RangeCommitReceipt,
    },
}

impl RangeCommitFailure {
    fn cause(&self) -> &MemoryError {
        match self {
            Self::RolledBack(source)
            | Self::Retained { source, .. }
            | Self::Unknown { source, .. } => source,
        }
    }
}

impl std::fmt::Display for RangeCommitFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.cause().fmt(formatter)
    }
}

impl std::error::Error for RangeCommitFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.cause())
    }
}

impl From<MemoryError> for RangeCommitFailure {
    fn from(error: MemoryError) -> Self {
        Self::RolledBack(error)
    }
}

impl From<RangeCommitFailure> for MemoryError {
    fn from(failure: RangeCommitFailure) -> Self {
        match failure {
            RangeCommitFailure::RolledBack(source)
            | RangeCommitFailure::Retained { source, .. }
            | RangeCommitFailure::Unknown { source, .. } => source,
        }
    }
}

/// Byte accounting for one transactional decommit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecommitAccounting {
    /// Bytes the caller asked to decommit.
    pub requested_bytes: u64,
    /// Bytes whose mapping is actually gone. Refunded on the mapped axis.
    ///
    /// Zero is a valid complete result: every granule in the range may still
    /// be shared with another live allocation, in which case this decommit
    /// only dropped a reference.
    pub unmapped_bytes: u64,
    /// Physical bytes whose handles could not be given back and are now held
    /// in quarantine. Still charged on the owned axis, never reusable.
    ///
    /// The mapping is gone, so the allocation's topology is exactly what the
    /// caller asked for; what remains is a pool-level ownership residual and
    /// not a hole in a live buffer.
    pub quarantined_owned_bytes: u64,
}

/// What a transactional decommit did to a live allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecommitOutcome {
    /// The requested range is unmapped and the allocation is still live and
    /// usable with exactly the topology the caller asked for.
    Complete { accounting: DecommitAccounting },
    /// The decommit was refused and the original mapping was restored. The
    /// allocation is byte-for-byte what it was.
    RolledBack { reason: String },
    /// The decommit could not be completed *or* rolled back, so the allocation
    /// is quarantined whole: its address range is retained, its residual
    /// mappings and handles stay owned, and it can never be used again.
    Quarantined {
        accounting: DecommitAccounting,
        residual: ResidualOwnership,
        reason: String,
    },
}

impl DecommitOutcome {
    /// Bytes whose mapping is gone, for a caller that only needs the refund.
    pub const fn unmapped_bytes(&self) -> u64 {
        match self {
            Self::Complete { accounting } => accounting.unmapped_bytes,
            Self::RolledBack { .. } => 0,
            Self::Quarantined { accounting, .. } => accounting.unmapped_bytes,
        }
    }

    /// Whether the allocation is still live and usable afterwards.
    pub const fn allocation_remains_usable(&self) -> bool {
        matches!(self, Self::Complete { .. } | Self::RolledBack { .. })
    }
}

/// A pinned, read-only shared prefix: physical granules created **once**
/// through the #740 pool and mappable into many sequences' reservations at zero
/// incremental owned bytes (#777).
///
/// This is the explicit pinned-prefix primitive the #793 probe named as the
/// smallest next increment: a pinned system prompt / tool schema / RAG document
/// whose KV is written once and then read, unchanged, by every concurrent
/// request that shares it. Detection (hashing) and copy-on-write at divergence
/// are deliberately **not** here — this is the allocator primitive only.
///
/// Fill the prefix's KV once through [`device_ptr`](Self::device_ptr), then map
/// it into each sequence with [`CudaVmmAllocator::commit_shared_prefix`]. The
/// physical granules live for the **union** of this owner and every sharer: the
/// pool's shared refcount retains them until the last mapping — this owner's on
/// `Drop`, or any sharer's on deallocation — is gone.
pub struct SharedPrefix {
    reservation: SharedPrefixReservation,
    device: DeviceKey,
    authority: Option<MemoryAuthorityId>,
    requested_bytes: usize,
}

// SAFETY: the inner reservation is `Send + Sync` (its physical handles are
// plain integers and every driver call binds the context first); the other
// fields are trivially so.
unsafe impl Send for SharedPrefix {}
unsafe impl Sync for SharedPrefix {}

impl std::fmt::Debug for SharedPrefix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedPrefix")
            .field("device", &self.device)
            .field("granules", &self.reservation.granule_count())
            .field("committed_physical_bytes", &self.committed_physical_bytes())
            .field("requested_bytes", &self.requested_bytes)
            .finish()
    }
}

impl SharedPrefix {
    /// Device address of the writable owner window. Fill the prefix's KV here
    /// once, before or after sharing; sharers see it read-only.
    pub fn device_ptr(&self) -> u64 {
        self.reservation.base() as u64
    }

    /// The granule-rounded byte length the prefix actually spans.
    pub fn mapped_bytes(&self) -> usize {
        self.reservation.granule_count() * self.reservation.granularity()
    }

    /// Bytes requested at construction, before granule rounding.
    pub fn requested_bytes(&self) -> usize {
        self.requested_bytes
    }

    /// Physical device bytes this prefix owns — charged **once**, on the owned
    /// axis, no matter how many sequences share it. This is the reported
    /// *physical* cost, never nominal content bytes.
    pub fn committed_physical_bytes(&self) -> u64 {
        self.reservation.owned_bytes()
    }

    fn granule_count(&self) -> usize {
        self.reservation.granule_count()
    }

    fn granularity(&self) -> usize {
        self.reservation.granularity()
    }
}

impl SharedDevicePrefix for SharedPrefix {
    fn device_ptr(&self) -> u64 {
        SharedPrefix::device_ptr(self)
    }

    fn committed_physical_bytes(&self) -> u64 {
        SharedPrefix::committed_physical_bytes(self)
    }

    fn mapped_bytes(&self) -> usize {
        SharedPrefix::mapped_bytes(self)
    }

    fn requested_bytes(&self) -> usize {
        SharedPrefix::requested_bytes(self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The accounting outcome of mapping a shared prefix into one sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedPrefixCommit {
    /// Physical bytes newly owned by mapping the prefix here.
    ///
    /// Always **zero**: the prefix's granules were charged once when it was
    /// created, so admitting the Nth sharer costs only its *private* bytes —
    /// the admission arithmetic the multi-request serving path (#745) needs.
    pub additional_owned_bytes: u64,
    /// Physical bytes newly mapped into this sequence's reservation. One
    /// mapping of already-owned physical memory, reported on the mapped axis.
    pub newly_mapped_bytes: u64,
    /// Granules mapped read-only into the sequence.
    pub granules: usize,
}

/// Held open while a CUDA graph capture or replay may touch this allocator's
/// reservations. While any guard is alive, [`CudaVmmAllocator::commit_shared_prefix`]
/// refuses to map — `cuMemMap` inside a capture is not proven replayable.
#[must_use = "the capture is only guarded while this guard is held"]
pub struct SharedPrefixCaptureGuard<'a> {
    allocator: &'a CudaVmmAllocator,
}

impl Drop for SharedPrefixCaptureGuard<'_> {
    fn drop(&mut self) {
        // No assertion here: this is a Drop path, and a panic here aborts the
        // process (STATUS_STACK_BUFFER_OVERRUN on this platform). The decrement
        // is balanced one-for-one with the increment in `enter_graph_capture`,
        // so a plain `fetch_sub` cannot underflow.
        self.allocator.capture_depth.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Device memory carved out of one reserved address range, with physical
/// granules mapped on demand and charged to a [`MemoryAuthority`].
pub struct CudaVmmAllocator {
    backing: CudaVirtualBacking,
    arena: Mutex<Arena>,
    holder: HolderId,
    role: MemoryRole,
    device: DeviceKey,
    /// Non-zero while a CUDA graph capture (or a replay that may be in flight)
    /// is declared open on this allocator.
    ///
    /// Mapping a shared prefix into a reservation issues `cuMemMap`, which
    /// returns `CUDA_SUCCESS` inside a capture but is **not proven replayable**
    /// (#777/#727). Rather than leave that as a comment, this gate makes the
    /// rule enforceable: [`commit_shared_prefix`] refuses while it is non-zero.
    ///
    /// [`commit_shared_prefix`]: CudaVmmAllocator::commit_shared_prefix
    capture_depth: AtomicU64,
}

struct VmmConstruction {
    context: Arc<CudaContext>,
    device: DeviceKey,
    device_ordinal: i32,
    capacity: usize,
    holder: HolderId,
    role: MemoryRole,
    pool_bytes: Option<usize>,
    physical_pool: Option<Arc<PhysicalHandlePool>>,
    teardown_synchronizer: Option<crate::virtual_memory::TeardownSynchronizer>,
    reservation_queue: Option<Arc<dyn crate::virtual_memory::DeferredReservationQueue>>,
}

// `MemoryAuthority` is a replaceable contract and does not require `Debug`, so
// the derive cannot see through it. Reporting what the arena is doing is more
// useful in a log than the governor's identity would be anyway.
impl std::fmt::Debug for CudaVmmAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (committed, reserved) = self.committed_and_reserved();
        f.debug_struct("CudaVmmAllocator")
            .field("device", &self.device)
            .field("holder", &self.holder)
            .field("role", &self.role)
            .field("committed", &committed)
            .field("reserved", &reserved)
            .finish()
    }
}

mod commitment;
mod construction;
mod granules;
mod quarantine;
impl CudaVmmAllocator {
    /// Stats for this allocator's compatible shared physical pool.
    pub fn physical_pool_stats(&self) -> Option<PhysicalHandlePoolStats> {
        self.backing.physical_pool().map(|pool| pool.stats())
    }

    /// Authority owning the shared pool, when production pooling is enabled.
    pub fn physical_pool_authority(&self) -> Option<nxrt_memory_governor::MemoryAuthorityId> {
        self.backing.physical_pool().map(|pool| pool.authority())
    }

    /// Authority currently charged for this allocator's committed bytes.
    ///
    /// When a retained physical-handle pool is active it owns the committed
    /// bytes; otherwise the arena's own device-tier lease does.
    pub fn committed_byte_authority(&self) -> Option<nxrt_memory_governor::MemoryAuthorityId> {
        self.physical_pool_authority()
            .or_else(|| self.lock().lease.authority_id())
    }

    /// Bytes of physical memory mapped right now, and the address space
    /// reserved for them.
    ///
    /// The gap between the two is the point of this allocator, so both are
    /// reported: a large reservation with a small commitment is working as
    /// intended, not leaking.
    pub fn committed_and_reserved(&self) -> (usize, usize) {
        let arena = self.lock();
        (arena.spans.committed, arena.spans.capacity())
    }

    /// The [`DeviceKey`] this allocator's arena is bound to. Used by callers
    /// that hold several allocators keyed by an unrelated identifier (e.g.
    /// `ValueId`) to verify they all belong to the same physical device
    /// before performing any cross-allocator device-scoped operation, rather
    /// than assuming it.
    pub fn device_key(&self) -> DeviceKey {
        self.device
    }

    /// Execute a closure with exclusive access to the arena's reservation
    /// and this allocator's `CudaVirtualBacking`.
    ///
    /// This is the one authorized path for `transition_granule_range`
    /// (from `nxrt-ep-cuda`) to reach the mutable
    /// [`CudaReservation`] that backs a specific VMM allocation: the arena
    /// lock is held across the closure, so no concurrent commit/decommit
    /// can interleave.
    ///
    /// The closure receives `(&mut CudaReservation, &CudaVirtualBacking)`.
    /// It **must not** attempt to re-lock this allocator (would deadlock).
    ///
    /// A reservation retaining a failed commit cannot be exposed to a raw
    /// edit: the callback could replace it and split ownership from its lease.
    /// Recover its exact residuals or recreate the arena before using raw
    /// reservation access again.
    ///
    /// [`CudaReservation`]: nxrt_virtual_memory::ReservationBacking::Reservation
    pub fn with_reservation_mut<R, F>(&self, f: F) -> Result<R, MemoryError>
    where
        F: FnOnce(
            &mut <CudaVirtualBacking as nxrt_virtual_memory::ReservationBacking>::Reservation,
            &CudaVirtualBacking,
        ) -> R,
    {
        let _section = crate::capture_gate::synchronizing_section();
        let mut arena = self.lock();
        let Arena {
            spans, reservation, ..
        } = &mut *arena;
        spans.with_raw_access(|| f(reservation, &self.backing))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Arena> {
        self.arena
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Name the quarantine when `offset` is one, so a caller sees why an address
/// it holds stopped working instead of the generic "not live".
fn quarantine_or(arena: &Arena, offset: usize, otherwise: &str) -> String {
    match arena.spans.quarantine.get(&offset) {
        Some(span) => format!(
            "this address names a span quarantined after a failed release ({}); it retains {} B \
             of physical ownership and can never be committed, used, or released again: {}",
            span.reason,
            span.retained_owned_bytes,
            span.fault_summary(),
        ),
        None => otherwise.to_string(),
    }
}

/// Whether a free span starting at `start` can hold `len` bytes once the start
/// is pushed up to `align`.
fn aligned_fits(start: usize, span: usize, len: usize, align: usize) -> bool {
    let offset = start.next_multiple_of(align);
    offset
        .checked_add(len)
        .is_some_and(|end| end <= start + span)
}

fn batch_granule_references(
    by_allocation: &BTreeMap<usize, BTreeSet<usize>>,
) -> BTreeMap<usize, u32> {
    let mut references = BTreeMap::<usize, u32>::new();
    for granules in by_allocation.values() {
        for &granule in granules {
            *references.entry(granule).or_default() += 1;
        }
    }
    references
}

impl CudaVmmAllocator {
    fn commit_allocation_ranges_inner(
        &self,
        ranges: &[AllocationCommitRange],
        mut capacity: Option<&mut MappedPhysicalCapacityToken>,
    ) -> Result<SpanCommit, RangeCommitFailure> {
        // Take capture exclusion before the arena lock: a capturing thread
        // can need the arena before it releases the gate.
        let _section = crate::capture_gate::synchronizing_section();
        let mut arena = self.lock();
        if let Some(capacity) = capacity.as_deref()
            && let Some(owner) = arena.mapped_owner
            && owner != capacity.owner_id()
        {
            return Err(invalid(
                ranges.iter().map(|range| range.bytes).sum(),
                "mapped capacity token belongs to a different allowance than this arena"
                    .to_string(),
            )
            .into());
        }
        let mut by_allocation = BTreeMap::<usize, BTreeSet<usize>>::new();
        for range in ranges {
            let (offset, granules) = self.uncommitted_granules(
                &arena,
                range.ptr,
                range.allocation_bytes,
                range.offset,
                range.bytes,
            )?;
            by_allocation.entry(offset).or_default().extend(granules);
        }
        let references = batch_granule_references(&by_allocation);
        let union = references.keys().copied().collect::<Vec<_>>();
        let (claimed, commit) = match capacity.as_deref_mut() {
            Some(capacity) => {
                self.claim_granules_limited(&mut arena, union, u64::MAX, Some(capacity))?
            }
            None => self.claim_granules_limited(&mut arena, union, u64::MAX, None)?,
        };
        for (&granule, &count) in &references {
            if count > 1 {
                arena.spans.granule_refs[granule] =
                    arena.spans.granule_refs[granule].saturating_add(count - 1);
            }
        }
        debug_assert_eq!(claimed.len(), references.len());
        for (offset, granules) in by_allocation {
            if let Some(live) = arena.spans.live.get_mut(&offset) {
                live.committed.extend(granules);
            }
        }
        if let Some(capacity) = capacity {
            arena.mapped_owner.get_or_insert(capacity.owner_id());
        }
        Ok(commit)
    }

    /// Reserve one allocation and atomically consume governor-owned mapped
    /// capacity for the granules that become newly mapped.
    ///
    /// This stays inherent because [`MappedPhysicalCapacityToken`] belongs to
    /// the governor, not to the low-level [`MemoryVirtualBacking`] capability.
    pub fn allocate_committed_with_capacity(
        &self,
        bytes: usize,
        align: usize,
        committed_ranges: &[std::ops::Range<usize>],
        capacity: &mut MappedPhysicalCapacityToken,
    ) -> Result<nxrt_memory_api::MappedAllocation<NonNull<u8>>, MemoryError> {
        if capacity.role() != self.role {
            return Err(invalid(
                bytes,
                format!(
                    "mapped allocation role {:?} does not match arena zone {:?}",
                    capacity.role(),
                    self.role
                ),
            ));
        }
        let ptr = <Self as MemoryVirtualBacking>::allocate_committed(self, bytes, align, &[])?;
        let ranges = committed_ranges
            .iter()
            .map(|range| AllocationCommitRange {
                ptr,
                allocation_bytes: bytes,
                align,
                offset: range.start,
                bytes: range.len(),
            })
            .collect::<Vec<_>>();
        let commit = match self.commit_allocation_ranges_inner(&ranges, Some(capacity)) {
            Ok(commit) => commit,
            Err(error) => {
                // SAFETY: this exact live allocation has not escaped.
                let outcome = unsafe { self.release(ptr, bytes, align) };
                return if outcome.is_complete() {
                    Err(error.into())
                } else {
                    Err(MemoryError::AllocationOwnershipRetained {
                        tier: self.device.tier.name(),
                        requested: bytes as u64,
                        reason: format!("mapped allocation failed: {error}"),
                        outcome: Box::new(outcome),
                    })
                };
            }
        };
        Ok(nxrt_memory_api::MappedAllocation {
            allocation: ptr,
            additional_owned_bytes: commit.additional_owned_bytes,
            newly_mapped_bytes: commit.newly_mapped_bytes,
        })
    }

    /// Commit ranges while atomically consuming governor-owned mapped capacity.
    pub fn commit_allocation_ranges_with_capacity(
        &self,
        ranges: &[AllocationCommitRange],
        capacity: &mut MappedPhysicalCapacityToken,
    ) -> Result<u64, MemoryError> {
        self.commit_allocation_ranges_inner(ranges, Some(capacity))
            .map(|commit| commit.newly_mapped_bytes)
            .map_err(Into::into)
    }

    /// Commit backing and preserve the allocator's exact rollback evidence on
    /// error. This does not reserve or settle mapped allowance on a host's
    /// behalf.
    pub fn commit_allocation_ranges_reported(
        &self,
        ranges: &[AllocationCommitRange],
    ) -> Result<SpanCommit, RangeCommitFailure> {
        let outcome = self.commit_allocation_ranges_inner(ranges, None);
        #[cfg(feature = "tracing")]
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tracing::debug!(target: "onnx_runtime::cuda::vmm", ?outcome, "CUDA range commit settled");
        })) {
            std::mem::forget(payload);
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "cuda_ep: tracing subscriber panicked after a CUDA range commit; delivering the recorded outcome"
            );
        }
        outcome
    }

    /// Retry disposal of the exact unpublished mappings named by this receipt.
    /// An unmapped handle already quarantined in the pool or reservation is
    /// not retried: no primitive proves that it is still safe to release.
    /// A pooled handle becoming reusable is not a physical lease refund.
    pub fn retry_range_commit_rollback(
        &self,
        receipt: &RangeCommitReceipt,
    ) -> Result<RangeCommitRollback, MemoryError> {
        let _section = crate::capture_gate::synchronizing_section();
        let mut arena = self.lock();
        let Arena {
            spans,
            reservation,
            lease,
            ..
        } = &mut *arena;
        let non_pooled = matches!(
            self.backing.physical_memory_accounting(),
            PhysicalMemoryAccounting::Buffer
        );
        let result = spans.retry_failed_commit(receipt, non_pooled.then_some(lease), |blocks| {
            if !blocks.iter().all(|block| reservation.mapped_blocks().contains(block)) {
                return Err(invalid(0, "range-commit rollback no longer matches the CUDA reservation; no mappings were released; restart the CUDA context/process".into()));
            }
            // These exact blocks failed before publication and have no live
            // span or execution-stream reader. Never release by a VA range.
            Ok(self.backing.release_blocks_reporting(reservation, blocks.to_vec()))
        });
        if spans.has_unproven_commits() {
            reservation.retain_unknown_commit();
        }
        let outcome = result?;
        let unmapped = outcome.released.unmapped_bytes();
        if unmapped != 0 {
            note_release(unmapped as usize);
        }
        Ok(outcome)
    }
}

// SAFETY: every pointer handed out lies inside this allocator's reservation,
// in a span removed from the free list and recorded in `live`, so no two live
// allocations overlap. The granules under a span stay mapped while its
// reference count is non-zero, so the memory remains valid until terminal release.
// `device` names the CUDA device the reservation belongs to.
impl DeviceAllocator for CudaVmmAllocator {
    fn allocate(&self, bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError> {
        let full = 0..bytes;
        <Self as MemoryVirtualBacking>::allocate_committed(
            self,
            bytes,
            align,
            std::slice::from_ref(&full),
        )
    }

    /// Whole-allocation release with honest terminal state.
    ///
    /// `bytes` is checked against the live record rather than trusted: a
    /// mismatch means the caller is not describing this allocation, and
    /// releasing on that basis would unmap granules belonging to something
    /// else. Such a call mutates nothing and reports
    /// [`AllocationReleaseOutcome::Failed`].
    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> AllocationReleaseOutcome {
        if let Some(mismatch) = self.release_size_mismatch(ptr, bytes, align) {
            return AllocationReleaseOutcome::failed(mismatch);
        }
        self.deallocate_span_outcome(ptr)
    }

    fn device(&self) -> DeviceKey {
        self.device
    }

    fn commits_on_demand(&self) -> bool {
        true
    }

    fn as_virtual_backing(&self) -> Option<&dyn MemoryVirtualBacking> {
        Some(self)
    }

    fn as_shared_mapping(&self) -> Option<&dyn SharedMapping> {
        self.backing.physical_pool().is_some().then_some(self)
    }
}

impl MemoryVirtualBacking for CudaVmmAllocator {
    fn allocate_committed(
        &self,
        bytes: usize,
        align: usize,
        committed_ranges: &[std::ops::Range<usize>],
    ) -> Result<NonNull<u8>, MemoryError> {
        if bytes == 0 {
            return Err(invalid(
                bytes,
                String::from("a zero-byte allocation has no address to return"),
            ));
        }
        let align = align.max(1);
        if !align.is_power_of_two() {
            return Err(invalid(
                bytes,
                format!("alignment {align} is not a power of two"),
            ));
        }
        let _section =
            (!committed_ranges.is_empty()).then(crate::capture_gate::synchronizing_section);
        let mut arena = self.lock();
        let Some(offset) = arena.spans.carve(bytes, align) else {
            let free: usize = arena.spans.free.values().sum();
            return Err(invalid(
                bytes,
                format!(
                    "no free span of {bytes} bytes at alignment {align} in the reserved range; \
                     {free} bytes are free but fragmented across {} spans",
                    arena.spans.free.len()
                ),
            ));
        };
        let mut committed = BTreeSet::new();
        for range in committed_ranges {
            if range.start > range.end || range.end > bytes {
                let reason = format!(
                    "committed subrange {}..{} lies outside allocation of {bytes} bytes",
                    range.start, range.end
                );
                return Err(self.unwind_partial_allocation(
                    &mut arena, offset, bytes, align, &committed, reason,
                ));
            }
            if range.is_empty() {
                continue;
            }
            let absolute = offset + range.start..offset + range.end;
            let granules = arena
                .spans
                .granules(absolute.start, absolute.len())
                .filter(|granule| !committed.contains(granule))
                .collect::<Vec<_>>();
            let claimed = match self.claim_granules(&mut arena, granules) {
                Ok(claimed) => claimed,
                Err(error) => {
                    let reason = error.to_string();
                    let unwind = self.unwind_partial_allocation(
                        &mut arena, offset, bytes, align, &committed, reason,
                    );
                    // The original refusal is the useful diagnosis unless the
                    // unwind itself left something owned, which outranks it.
                    return Err(if arena.spans.quarantine.contains_key(&offset) {
                        unwind
                    } else {
                        error
                    });
                }
            };
            committed.extend(claimed);
        }
        arena.spans.live.insert(
            offset,
            LiveSpan {
                len: bytes,
                align,
                committed,
            },
        );
        GLOBAL_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        // SAFETY: `base` is non-null (cuMemAddressReserve refuses otherwise) and
        // `offset` is within the reservation, so the sum cannot be null.
        Ok(unsafe { NonNull::new_unchecked((base + offset) as *mut u8) })
    }

    fn commit_allocation_range(
        &self,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        _align: usize,
        byte_offset: usize,
        bytes: usize,
    ) -> Result<(), MemoryError> {
        let end = byte_offset.checked_add(bytes).ok_or_else(|| {
            invalid(
                allocation_bytes,
                format!("commit range offset {byte_offset} plus {bytes} bytes overflows"),
            )
        })?;
        if end > allocation_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "commit range {byte_offset}..{end} exceeds allocation of {allocation_bytes} bytes"
                ),
            ));
        }
        if bytes == 0 {
            return Ok(());
        }

        let _section = crate::capture_gate::synchronizing_section();
        let mut arena = self.lock();
        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        let address = ptr.as_ptr() as usize;
        let Some(offset) = address.checked_sub(base) else {
            return Err(invalid(
                allocation_bytes,
                "commit pointer is below the VMM arena reservation".to_string(),
            ));
        };
        let Some(live) = arena.spans.live.get(&offset) else {
            return Err(invalid(
                allocation_bytes,
                quarantine_or(
                    &arena,
                    offset,
                    "commit pointer is not a live VMM allocation",
                ),
            ));
        };
        let len = live.len;
        if len != allocation_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "commit allocation size {allocation_bytes} does not match live VMM allocation size {len}"
                ),
            ));
        }
        let absolute = offset + byte_offset..offset + end;
        let granules = arena
            .spans
            .granules(absolute.start, absolute.len())
            .filter(|granule| !live.committed.contains(granule))
            .collect::<Vec<_>>();
        let claimed = self.claim_granules(&mut arena, granules)?;
        if let Some(live) = arena.spans.live.get_mut(&offset) {
            live.committed.extend(claimed);
        }
        Ok(())
    }

    fn commit_allocation_ranges(
        &self,
        ranges: &[AllocationCommitRange],
    ) -> Result<(), MemoryError> {
        self.commit_allocation_ranges_inner(ranges, None)
            .map(|_| ())
            .map_err(Into::into)
    }

    fn mapped_bytes_for_allocation_ranges(
        &self,
        ranges: &[AllocationCommitRange],
    ) -> Result<u64, MemoryError> {
        let arena = self.lock();
        let mut identities = BTreeSet::new();
        for range in ranges {
            let (_, granules) = self.uncommitted_granules(
                &arena,
                range.ptr,
                range.allocation_bytes,
                range.offset,
                range.bytes,
            )?;
            identities.extend(
                granules
                    .into_iter()
                    .filter(|&granule| arena.spans.granule_refs[granule] == 0),
            );
        }
        Ok(identities.len().saturating_mul(arena.spans.granularity) as u64)
    }

    fn mapped_bytes_for_allocation(&self, bytes: usize, _align: usize) -> Result<u64, MemoryError> {
        let granularity = self.lock().spans.granularity;
        Ok(round_up(granularity, bytes) as u64)
    }

    /// Migration adapter over [`decommit_allocation_range_outcome`].
    ///
    /// `Ok(bytes)` means the range really is unmapped and the allocation is
    /// still live. `Err` means the allocation is either exactly as it was (the
    /// decommit rolled back) or quarantined whole (the rollback failed) — the
    /// message says which, because the two demand different responses from the
    /// caller.
    ///
    /// [`decommit_allocation_range_outcome`]: CudaVmmAllocator::decommit_allocation_range_outcome
    fn decommit_allocation_range(
        &self,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        _align: usize,
        byte_offset: usize,
        bytes: usize,
    ) -> Result<u64, MemoryError> {
        let end = byte_offset.saturating_add(bytes);
        match self.decommit_allocation_range_outcome(ptr, allocation_bytes, byte_offset, bytes)? {
            DecommitOutcome::Complete { accounting } => Ok(accounting.unmapped_bytes),
            DecommitOutcome::RolledBack { reason } => Err(invalid(
                allocation_bytes,
                format!(
                    "decommit of {byte_offset}..{end} was refused and the original mapping was \
                     restored, so the allocation is unchanged and still usable: {reason}"
                ),
            )),
            DecommitOutcome::Quarantined {
                accounting,
                residual,
                reason,
            } => Err(invalid(
                allocation_bytes,
                format!(
                    "decommit of {byte_offset}..{end} could not be rolled back; the whole \
                     allocation at {:#x} is quarantined with {} B of physical ownership retained \
                     after {} B were actually unmapped, and can no longer be used or released: \
                     {reason}",
                    residual.address, residual.retained_bytes, accounting.unmapped_bytes,
                ),
            )),
        }
    }

    fn allocation_committed_bytes(
        &self,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        _align: usize,
    ) -> usize {
        let arena = self.lock();
        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        let address = ptr.as_ptr() as usize;
        let Some(offset) = address.checked_sub(base) else {
            return allocation_bytes;
        };
        arena
            .spans
            .live
            .get(&offset)
            .map(|live| live.committed.len() * arena.spans.granularity)
            .unwrap_or(allocation_bytes)
    }
}

impl SharedMapping for CudaVmmAllocator {
    fn create_shared_prefix(
        &self,
        bytes: usize,
    ) -> Result<Box<dyn SharedDevicePrefix>, MemoryError> {
        let prefix = CudaVmmAllocator::create_shared_prefix(self, bytes)?;
        Ok(Box::new(prefix))
    }

    fn incremental_owned_bytes_for_shared_prefix(
        &self,
        prefix: &dyn SharedDevicePrefix,
    ) -> Result<u64, MemoryError> {
        let prefix = prefix.as_any().downcast_ref::<SharedPrefix>().ok_or_else(|| {
            invalid(
                prefix.requested_bytes(),
                String::from(
                    "shared prefix was not created by a CUDA VMM allocator; no incremental cost \
                     can be reported for an unmappable prefix",
                ),
            )
        })?;
        CudaVmmAllocator::incremental_owned_bytes_for_shared_prefix(self, prefix)
    }

    fn commit_shared_prefix(
        &self,
        prefix: &dyn SharedDevicePrefix,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        byte_offset: usize,
    ) -> Result<SharedPrefixCommitInfo, MemoryError> {
        let prefix = prefix.as_any().downcast_ref::<SharedPrefix>().ok_or_else(|| {
            invalid(
                allocation_bytes,
                String::from(
                    "shared prefix was not created by a CUDA VMM allocator; it cannot be mapped \
                     here",
                ),
            )
        })?;
        let commit = CudaVmmAllocator::commit_shared_prefix(
            self,
            prefix,
            ptr,
            allocation_bytes,
            byte_offset,
        )?;
        Ok(SharedPrefixCommitInfo {
            additional_owned_bytes: commit.additional_owned_bytes,
            newly_mapped_bytes: commit.newly_mapped_bytes,
            granules: commit.granules,
        })
    }
}

impl Drop for CudaVmmAllocator {
    fn drop(&mut self) {
        // Report what was actually mapped. Without this the arena's whole
        // premise -- that reserved address space is large and committed memory
        // is small -- is unfalsifiable from outside: `committed_and_reserved`
        // exists but nothing calls it, so "is this doing anything?" has no
        // answer short of a debugger.
        let (committed, reserved, granularity, quarantined_mapped, quarantined_spans) = {
            let arena = self.lock();
            let quarantined_mapped = arena
                .spans
                .quarantine
                .values()
                .map(|span| block_bytes(&span.still_mapped))
                .sum::<u64>();
            (
                arena.spans.committed,
                arena.spans.capacity(),
                arena.spans.granularity,
                quarantined_mapped,
                arena.spans.quarantine.len(),
            )
        };
        let mut arena = self.lock();
        let held = (arena.spans.committed as u64).saturating_sub(quarantined_mapped);
        let charged = arena.lease.bytes();
        let unknown_commit = arena.spans.has_unproven_commits();
        if charged != 0 || unknown_commit {
            // Moving the charge to the backing does not require admission.
            let lease = arena
                .lease
                .split_off(charged)
                .expect("split full arena lease");
            arena.reservation.attach_teardown_lease(lease);
        }
        if unknown_commit {
            // The reservation deliberately retains its VA, context, pool and
            // lease; don't declare even its known bytes released at close.
            return;
        }
        arena.spans.committed = quarantined_mapped as usize;

        // Keep the process-global counters honest. Without this the arena's
        // bytes stay on the books after it is gone, and a second run in the
        // same process reads the first run's memory as if it were still
        // mapped.
        subtract_counted(&GLOBAL_COMMITTED_BYTES, held);
        subtract_counted(&GLOBAL_RESERVED_BYTES, reserved as u64);

        drop(arena);
        use std::io::Write;
        let mut diagnostics = std::io::stderr().lock();
        let _ = writeln!(
            diagnostics,
            "cuda_ep: VMM arena closing: committed {committed} B of {reserved} B reserved \
             ({} granules of {granularity} B)",
            committed / granularity.max(1),
        );
        if quarantined_spans > 0 {
            let _ = writeln!(
                diagnostics,
                "cuda_ep: WARNING: VMM arena closing with {quarantined_spans} quarantined span(s) \
                 holding {quarantined_mapped} B still mapped; those bytes stay charged because \
                 the driver never confirmed they were released"
            );
        }
    }
}

#[cfg(test)]
mod tests;
