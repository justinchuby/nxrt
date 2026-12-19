use super::*;
pub use nxrt_memory_governor::MAX_MAPPED_BATCH_GRANULES;
pub const BATCH_RELEASE_RETAINED_UNMAPPED: i32 = 2;
/// Cache return was rejected without changing the original owner.
pub const BATCH_CACHE_REFUSED_UNCHANGED: i32 = 3;
use nxrt_memory_governor::{MappedBatchItem, MappedBatchOutcome};
use std::{
    collections::{HashMap, HashSet},
    sync::atomic::Ordering,
};

const EXISTING: u32 = 1;
const CACHE_HIT: u32 = 2;
const PURCHASE: u32 = 3;
const UNCHANGED: u32 = 1;
const MAPPED: u32 = 2;
const CACHED: u32 = 3;
const DISPOSED: u32 = 4;
const RETAINED_MAPPED: u32 = 5;
const RETAINED_UNMAPPED: u32 = 6;
const UNKNOWN: u32 = 7;
const NOT_ACQUIRED: u32 = 8;

/// A whole, disjoint granule of an exact provider allocation generation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct NativeBatchGranuleV1 {
    pub allocation: u64,
    pub generation: u64,
    pub offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeBatchItemV1 {
    pub granule: NativeBatchGranuleV1,
    /// Current provider owner generation, zero for a new purchase.
    pub owner: u64,
    pub kind: u32,
    pub reserved: u32,
}

impl NativeBatchItemV1 {
    pub const ALREADY_MAPPED: u32 = EXISTING;
    pub const CACHED_REMAP: u32 = CACHE_HIT;
    pub const COLD_PURCHASE: u32 = PURCHASE;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeBatchSnapshotV1 {
    pub scope: NativeMappedScopeV1,
    /// Monotonically increasing within the enrolled scope. Rejected
    /// observations may return the same nonce; claims consume it once.
    pub nonce: u64,
    pub mapped_bytes: u64,
    pub new_physical_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeBatchCompletionV1 {
    pub owner: u64,
    pub disposition: u32,
    pub reserved: u32,
}

impl NativeBatchCompletionV1 {
    pub const UNCHANGED: u32 = UNCHANGED;
    pub const MAPPED: u32 = MAPPED;
    pub const CACHED: u32 = CACHED;
    pub const DISPOSED: u32 = DISPOSED;
    pub const RETAINED_MAPPED: u32 = RETAINED_MAPPED;
    pub const RETAINED_UNMAPPED: u32 = RETAINED_UNMAPPED;
    pub const UNKNOWN: u32 = UNKNOWN;
    pub const NOT_ACQUIRED: u32 = NOT_ACQUIRED;
}

type SnapshotBatch = unsafe extern "C" fn(
    *mut c_void,
    *const NativeBatchGranuleV1,
    usize,
    *mut NativeBatchSnapshotV1,
    *mut NativeBatchItemV1,
) -> i32;
type ClaimBatch = unsafe extern "C" fn(
    *mut c_void,
    *const NativeBatchSnapshotV1,
    *const NativeBatchItemV1,
    usize,
    *mut u64,
) -> i32;
type RunBatch = unsafe extern "C" fn(*mut c_void, u64, *mut NativeBatchCompletionV1, usize) -> i32;
type CacheBatchOwner = unsafe extern "C" fn(*mut c_void, u64, *mut u64) -> i32;

/// Extends the same experimental Native table; all batch slots are optional
/// together. Snapshot writes exactly `count` entries with no locks retained;
/// claim rechecks every granule/owner, atomically pins the plan, and consumes
/// its nonce. Run writes one ordered disposition per entry without publishing
/// it to compute. An already-mapped entry is read-only to the transaction,
/// even during rollback. `dispose` and `unpin` from the enclosing table also handle
/// these receipts. A cache return issues a fresh generation.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NativeBatchV1 {
    pub snapshot: Option<SnapshotBatch>,
    pub claim: Option<ClaimBatch>,
    pub run: Option<RunBatch>,
    pub cache_owner: Option<CacheBatchOwner>,
}

impl NativeBatchV1 {
    pub(super) fn is_valid(self) -> bool {
        let count = [
            self.snapshot.is_some(),
            self.claim.is_some(),
            self.run.is_some(),
            self.cache_owner.is_some(),
        ]
        .into_iter()
        .filter(|present| *present)
        .count();
        count == 0 || count == 4
    }
}

#[derive(Clone, Copy)]
enum State {
    Mapped(NativeBatchGranuleV1),
    Cached,
    Retained,
    CachePending,
    Blocked,
}

struct BatchOwner {
    id: MappedPoolOwnerId,
    state: State,
}

#[derive(Default)]
pub(super) struct BatchOwners {
    live: HashMap<u64, BatchOwner>,
    last_receipt: u64,
}

/// No entry in an unsuccessful batch may be exposed as a new KV mapping.
pub struct NativeBatchResult {
    pub published: bool,
    /// Per-granule outcomes, in the original request order.
    pub outcomes: Vec<MappedBatchOutcome>,
    /// Fresh owner receipts in request order.
    pub owners: Vec<Option<NativeBatchOwner>>,
}

/// Scope-bound receipt for a newly established or retained physical owner.
#[must_use = "retain or explicitly settle this physical owner; dropping the receipt cannot refund it"]
pub struct NativeBatchOwner {
    binding: Arc<Binding>,
    receipt: u64,
}

impl NativeBatchOwner {
    /// Dispose exactly this backing. `false` means its charge remains live.
    pub fn try_dispose(&mut self) -> Result<bool> {
        NativeMappedCheckout(Arc::clone(&self.binding))
            .settle_batch_owner(self.receipt, false)
            .map(|owner| owner.is_some())
    }

    /// Move a published mapping into the cache without refunding its backing.
    /// The old receipt is stale once a new cache owner is returned.
    pub fn try_cache(&mut self) -> Result<Option<Self>> {
        NativeMappedCheckout(Arc::clone(&self.binding))
            .settle_batch_owner(self.receipt, true)
            .map(|receipt| {
                receipt.map(|receipt| Self {
                    binding: Arc::clone(&self.binding),
                    receipt,
                })
            })
    }
}

/// Candidate receipts that have not yet moved into a tensor. Once a checkout
/// issues them, any later refusal must settle or keep their exact backing.
pub(in crate::abi) struct UnboundDenseBatch<'a> {
    pub transport: &'a NativeMappedCheckout,
    pub owners: Vec<NativeBatchOwner>,
}

impl Drop for UnboundDenseBatch<'_> {
    fn drop(&mut self) {
        let mut receipts = self.owners.iter().map(|owner| owner.receipt).collect();
        self.transport.0.retire_dense_receipts(&mut receipts);
    }
}

impl NativeMappedCheckout {
    pub fn checkout_batch(&self, request: &[NativeBatchGranuleV1]) -> Result<NativeBatchResult> {
        let binding = &*self.0;
        let (Some(snapshot), Some(claim), Some(run), Some(_)) = (
            binding.batch.snapshot,
            binding.batch.claim,
            binding.batch.run,
            binding.batch.cache_owner,
        ) else {
            return Err(failure(
                "batch",
                "the enrolled provider does not support the complete bounded-batch contract",
            ));
        };
        let bytes = binding.pool.handle_bytes();
        let mut unique = HashSet::new();
        if request.is_empty()
            || request.len() > MAX_MAPPED_BATCH_GRANULES
            || request.iter().any(|entry| {
                entry.allocation == 0
                    || entry.generation == 0
                    || !entry.offset.is_multiple_of(bytes)
                    || entry.offset.checked_add(bytes).is_none()
                    || !unique.insert((entry.allocation, entry.offset))
            })
        {
            return Err(failure(
                "batch",
                "supply up to 64 unique, aligned granules with live allocation generations",
            ));
        }
        self.drain_released_dense_backing()?;
        let mut header = NativeBatchSnapshotV1::default();
        let mut entries = vec![NativeBatchItemV1::default(); request.len()];
        let status = unsafe {
            snapshot(
                binding.context,
                request.as_ptr(),
                request.len(),
                &mut header,
                entries.as_mut_ptr(),
            )
        };
        if status != 0 {
            return Err(status_error("snapshot batch", status));
        }
        if header.scope != binding.scope
            || header.nonce == 0
            || header.nonce <= binding.last_claimed_batch.load(Ordering::Acquire)
            || entries
                .iter()
                .zip(request)
                .any(|(entry, expected)| entry.granule != *expected || entry.reserved != 0)
        {
            return Err(failure(
                "snapshot batch",
                "stale scope, replayed nonce, or invalid granule plan",
            ));
        }
        let plan = binding.resolve_batch(&entries)?;
        let mapped = plan
            .iter()
            .filter(|item| !matches!(item, MappedBatchItem::AlreadyMapped(_)))
            .count() as u64;
        let purchased = plan
            .iter()
            .filter(|item| **item == MappedBatchItem::New)
            .count() as u64;
        if mapped.checked_mul(bytes) != Some(header.mapped_bytes)
            || purchased.checked_mul(bytes) != Some(header.new_physical_bytes)
        {
            return Err(failure(
                "snapshot batch",
                "mapped and physical bounds do not match the exact handle plan",
            ));
        }
        let grant = binding.pool.prepare_batch(&plan).map_err(host_error)?;
        let Ok(_operation) = binding.batch_operation.try_lock() else {
            binding.pool.cancel(grant).map_err(host_error)?;
            return Err(failure(
                "claim batch",
                "another batch operation is using the pool; retry",
            ));
        };
        if header.nonce <= binding.last_claimed_batch.load(Ordering::Acquire) {
            binding.pool.cancel(grant).map_err(host_error)?;
            return Err(failure(
                "claim batch",
                "the plan nonce was consumed during preparation",
            ));
        }
        match binding.resolve_batch(&entries) {
            Ok(current) if current == plan => {}
            _ => {
                binding.pool.cancel(grant).map_err(host_error)?;
                return Err(failure(
                    "claim batch",
                    "host pool owners changed during preparation; resnapshot before retrying",
                ));
            }
        }
        let mut pin = 0;
        let status = unsafe {
            claim(
                binding.context,
                &header,
                entries.as_ptr(),
                entries.len(),
                &mut pin,
            )
        };
        if status != 0 || pin == 0 {
            if pin != 0 {
                unsafe { (binding.unpin)(binding.context, pin) };
            }
            binding.pool.cancel(grant).map_err(host_error)?;
            return Err(failure(
                "claim batch",
                &format!("provider did not pin the exact plan (status {status})"),
            ));
        }
        let pin = CheckoutPin { binding, pin };
        binding
            .last_claimed_batch
            .store(header.nonce, Ordering::Release);
        let mut raw = vec![NativeBatchCompletionV1::default(); plan.len()];
        let result = unsafe {
            binding.pool.checkout_batch(grant, &plan, || {
                let status = run(binding.context, pin.pin, raw.as_mut_ptr(), raw.len());
                if status != 0 {
                    return Vec::new();
                }
                binding.decode_batch(&raw)
            })
        }
        .map_err(host_error)?;
        let mut owners = binding
            .batch_owners
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for entry in &entries {
            if entry.kind == CACHE_HIT {
                owners.live.remove(&entry.owner);
            }
        }
        let mut receipts: Vec<_> = (0..plan.len()).map(|_| None).collect();
        for (index, id) in result.owners.into_iter().enumerate() {
            let Some(id) = id else { continue };
            let state = match result.outcomes[index] {
                MappedBatchOutcome::Unknown => continue, // host quarantine owns it
                MappedBatchOutcome::Cached => State::Cached,
                MappedBatchOutcome::Mapped => State::Mapped(request[index]),
                _ => State::Retained,
            };
            let receipt = raw[index].owner;
            owners.last_receipt = owners.last_receipt.max(receipt);
            owners.live.insert(receipt, BatchOwner { id, state });
            receipts[index] = Some(NativeBatchOwner {
                binding: Arc::clone(&self.0),
                receipt,
            });
        }
        Ok(NativeBatchResult {
            published: result.published,
            outcomes: result.outcomes,
            owners: receipts,
        })
    }

    pub(super) fn settle_batch_owner(&self, receipt: u64, cache: bool) -> Result<Option<u64>> {
        let binding = &*self.0;
        let _operation = binding.batch_operation.try_lock().map_err(|_| {
            failure(
                "release batch owner",
                "a batch operation is using the pool; retry",
            )
        })?;
        self.settle_batch_owner_locked(receipt, cache)
    }

    pub(super) fn settle_batch_owner_locked(
        &self,
        receipt: u64,
        cache: bool,
    ) -> Result<Option<u64>> {
        let binding = &*self.0;
        let mut owners = binding
            .batch_owners
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut owner = owners.live.remove(&receipt).ok_or_else(|| {
            failure(
                "release batch owner",
                "receipt is stale or belongs to a different pool",
            )
        })?;
        drop(owners);
        let mut new_receipt = 0;
        let status = if cache {
            let callback = binding.batch.cache_owner.ok_or_else(|| {
                failure("cache batch owner", "provider has no cache-return callback")
            })?;
            if !matches!(owner.state, State::Mapped(_) | State::CachePending) {
                binding
                    .batch_owners
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .live
                    .insert(receipt, owner);
                return Err(failure(
                    "cache batch owner",
                    "only a published mapping may return to the cache",
                ));
            }
            unsafe { callback(binding.context, receipt, &mut new_receipt) }
        } else {
            unsafe { (binding.dispose)(binding.context, receipt) }
        };
        let id = owner.id;
        let mut owners = binding
            .batch_owners
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if status == OWNER_RELEASE_PENDING {
            owner.state = if cache {
                State::CachePending
            } else {
                State::Retained
            };
            owners.live.insert(receipt, owner);
            unsafe { binding.pool.release(id, MappedPoolRelease::Unproven) }.map_err(host_error)?;
            return Ok(None);
        }
        if cache && status == BATCH_CACHE_REFUSED_UNCHANGED {
            owners.live.insert(receipt, owner);
            return Err(failure(
                "cache batch owner",
                "pool cannot cache this mapping; dispose its original owner instead",
            ));
        }
        if status != 0 {
            let disposition = if !cache && status == BATCH_RELEASE_RETAINED_UNMAPPED {
                MappedPoolRelease::RetainedUnmapped
            } else {
                MappedPoolRelease::Unproven
            };
            unsafe { binding.pool.release(id, disposition) }.map_err(host_error)?;
            owner.state = State::Blocked;
            owners.live.insert(receipt, owner);
            return Err(status_error("release batch owner", status));
        }
        if cache && new_receipt <= owners.last_receipt {
            unsafe { binding.pool.release(id, MappedPoolRelease::Unproven) }.map_err(host_error)?;
            return Err(failure(
                "cache batch owner",
                "provider returned an invalid cache generation; the charge stays retained",
            ));
        }
        let next = unsafe {
            binding.pool.release(
                id,
                if cache {
                    MappedPoolRelease::Cached
                } else {
                    MappedPoolRelease::Disposed
                },
            )
        }
        .map_err(host_error)?;
        if let Some(id) = next {
            owners.last_receipt = new_receipt;
            owners.live.insert(
                new_receipt,
                BatchOwner {
                    id,
                    state: State::Cached,
                },
            );
        }
        Ok(Some(new_receipt))
    }
}

impl Binding {
    pub(super) fn dense_receipts(
        self: &Arc<Self>,
        granule: NativeBatchGranuleV1,
        receipts: &[NativeBatchOwner],
    ) -> Result<Vec<u64>> {
        let owners = self.batch_owners.lock().unwrap_or_else(|p| p.into_inner());
        let bytes = self.pool.handle_bytes();
        receipts.iter().enumerate().map(|(index, receipt)| {
            let offset = (index as u64).checked_mul(bytes).and_then(|delta| granule.offset.checked_add(delta));
            if !Arc::ptr_eq(self, &receipt.binding)
                || !matches!(owners.live.get(&receipt.receipt), Some(BatchOwner { state: State::Mapped(item), .. })
                    if item.allocation == granule.allocation && item.generation == granule.generation && Some(item.offset) == offset)
            {
                return Err(failure("acquire dense backing", "the port includes a stale, foreign, overlapping, or unbacked granule"));
            }
            Ok(receipt.receipt)
        }).collect()
    }

    fn resolve_batch(&self, entries: &[NativeBatchItemV1]) -> Result<Vec<MappedBatchItem>> {
        let owners = self.batch_owners.lock().unwrap_or_else(|p| p.into_inner());
        if owners.live.values().any(|owner| {
            matches!(
                owner.state,
                State::Retained | State::CachePending | State::Blocked
            )
        }) {
            return Err(failure(
                "resolve batch",
                "settle retained or pending pool ownership before admitting more mappings",
            ));
        }
        let mut seen = HashSet::new();
        entries
            .iter()
            .map(|entry| {
                if entry.kind != EXISTING && owners.live.values().any(|owner| {
                    matches!(owner.state, State::Mapped(granule) if granule.allocation == entry.granule.allocation && granule.offset == entry.granule.offset)
                }) {
                    return Err(failure("resolve batch", "a live mapping cannot be submitted as a cold or cached remap"));
                }
                if entry.kind == PURCHASE && entry.owner == 0 {
                    return Ok(MappedBatchItem::New);
                }
                if !seen.insert(entry.owner) {
                    return Err(failure(
                        "resolve batch",
                        "the same live handle cannot back two planned granules",
                    ));
                }
                match (entry.kind, owners.live.get(&entry.owner)) {
                    (
                        EXISTING,
                        Some(BatchOwner {
                            id,
                            state: State::Mapped(granule),
                        }),
                    ) if *granule == entry.granule => Ok(MappedBatchItem::AlreadyMapped(*id)),
                    (
                        CACHE_HIT,
                        Some(BatchOwner {
                            id,
                            state: State::Cached,
                        }),
                    ) => Ok(MappedBatchItem::Cached(*id)),
                    _ => Err(failure(
                        "resolve batch",
                        "a granule uses a stale, foreign, or incompatible owner generation",
                    )),
                }
            })
            .collect()
    }

    fn decode_batch(&self, raw: &[NativeBatchCompletionV1]) -> Vec<MappedBatchOutcome> {
        let owners = self.batch_owners.lock().unwrap_or_else(|p| p.into_inner());
        let mut seen = HashSet::new();
        raw.iter()
            .map(|entry| {
                use MappedBatchOutcome as O;
                if entry.reserved != 0 {
                    return None;
                }
                Some(match (entry.disposition, entry.owner) {
                    (UNCHANGED, 0) => O::Unchanged,
                    (DISPOSED, 0) => O::Disposed,
                    (NOT_ACQUIRED, 0) => O::NotAcquired,
                    (UNKNOWN, 0) => O::Unknown,
                    (kind, owner) if owner > owners.last_receipt && seen.insert(owner) => {
                        match kind {
                            MAPPED => O::Mapped,
                            CACHED => O::Cached,
                            RETAINED_MAPPED => O::RetainedMapped,
                            RETAINED_UNMAPPED => O::RetainedUnmapped,
                            _ => return None,
                        }
                    }
                    _ => return None,
                })
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    }
}

#[cfg(test)]
pub(in crate::abi) mod tests;
