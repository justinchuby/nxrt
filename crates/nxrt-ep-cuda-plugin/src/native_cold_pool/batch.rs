use super::*;
use nxrt_cuda_memory::virtual_memory::{ColdBatchInput, ColdBatchOutcome, ColdHandle, ColdRelease};
use nxrt_ep_api::abi::native_mapped_checkout::{
    BATCH_CACHE_REFUSED_UNCHANGED, BATCH_RELEASE_RETAINED_UNMAPPED, MAX_MAPPED_BATCH_GRANULES,
    NativeBatchCompletionV1 as Completion, NativeBatchGranuleV1 as Granule,
    NativeBatchItemV1 as Item, NativeBatchSnapshotV1 as Snapshot, NativeBatchV1,
};

pub(super) const MAX: usize = MAX_MAPPED_BATCH_GRANULES;

#[derive(Clone, Copy)]
enum Owner {
    Mapped { offset: u64, handle: ColdHandle },
    Cached(ColdHandle),
    RetainedMapped { offset: u64, handle: ColdHandle },
    RetainedUnmapped,
    Blocked,
}

#[derive(Default)]
pub(super) struct Batch {
    owners: HashMap<u64, Owner>,
    observed: Option<Plan>,
    pub(super) plan: Option<Plan>,
}

#[derive(PartialEq, Eq)]
pub(super) struct Plan {
    snapshot: Snapshot,
    items: Vec<Item>,
}

impl Factory {
    fn plan(&self, batch: &Batch, requests: &[Granule], nonce: u64) -> Option<Plan> {
        let bytes = self.request.bytes;
        let extent = bytes.checked_mul(self.granules as u64)?;
        let mut seen = std::collections::HashSet::new();
        let mut cached = batch
            .owners
            .iter()
            .filter_map(|(&receipt, owner)| matches!(owner, Owner::Cached(_)).then_some(receipt))
            .collect::<Vec<_>>();
        cached.sort_unstable();
        let mut cached = cached.into_iter();
        let mut mapped = 0;
        let mut purchased = 0;
        let mut items = Vec::with_capacity(requests.len());
        for &granule in requests {
            if granule.allocation != self.request.allocation
                || granule.generation != self.request.allocation_generation
                || !granule.offset.is_multiple_of(bytes)
                || granule.offset >= extent
                || !seen.insert(granule.offset)
            {
                return None;
            }
            let existing = batch
                .owners
                .iter()
                .find_map(|(&receipt, owner)| match *owner {
                    Owner::Mapped { offset, .. } if offset == granule.offset => Some(receipt),
                    _ => None,
                });
            let (kind, owner) = if let Some(receipt) = existing {
                (Item::ALREADY_MAPPED, receipt)
            } else {
                mapped += bytes;
                if let Some(receipt) = cached.next() {
                    (Item::CACHED_REMAP, receipt)
                } else {
                    purchased += bytes;
                    (Item::COLD_PURCHASE, 0)
                }
            };
            items.push(Item {
                granule,
                kind,
                owner,
                reserved: 0,
            });
        }
        Some(Plan {
            snapshot: Snapshot {
                scope: self.scope,
                nonce,
                mapped_bytes: mapped,
                new_physical_bytes: purchased,
            },
            items,
        })
    }
}

pub(super) fn api() -> NativeBatchV1 {
    NativeBatchV1 {
        snapshot: Some(snapshot),
        claim: Some(claim),
        run: Some(run),
        cache_owner: Some(cache),
    }
}

// The Native table requires initialized disjoint inputs and writable output
// arrays of exactly count elements. Check count and alignment before forming
// a slice or writing; only the pinned count may be written by run.
fn array<T>(ptr: *const T, count: usize) -> bool {
    (1..=MAX).contains(&count) && !ptr.is_null() && ptr.is_aligned()
}

fn pinned_output(capacity: usize, plan: &Plan) -> bool {
    capacity == plan.items.len()
}

#[cfg(test)]
#[test]
fn batch_output_count_must_match_the_pinned_plan_before_any_write() {
    let scope = NativeMappedScopeV1::default();
    let factory = Arc::new(Factory {
        scope,
        request: NativeMappedRequestV1::default(),
        granules: 2,
        state: Mutex::new(State {
            pool: None,
            enrolled: true,
            snapshot: 0,
            pin: 3,
            consumed: false,
            owner: 0,
            batch: Batch {
                plan: Some(Plan {
                    snapshot: Snapshot::default(),
                    items: vec![Item::default(); 2],
                }),
                ..Batch::default()
            },
        }),
    });
    let handle = Arc::as_ptr(&factory).cast_mut().cast::<c_void>();
    registry()
        .lock()
        .unwrap()
        .insert(handle as usize, factory.clone());
    {
        let state = factory.state.lock().unwrap();
        let plan = state.batch.plan.as_ref().unwrap();
        assert!(pinned_output(2, plan));
        assert!(!pinned_output(1, plan));
    }
    let mut canary = Completion {
        owner: 93,
        disposition: 72,
        reserved: 0,
    };
    assert_eq!(unsafe { run(handle, 3, &mut canary, 1) }, REJECTED);
    assert_eq!((canary.owner, canary.disposition), (93, 72));
    assert!(factory.state.lock().unwrap().batch.plan.is_some());
    unsafe { nxrt_ep_release_cuda_cold_pool_v1(handle, &scope) };
}

unsafe extern "C" fn snapshot(
    context: *mut c_void,
    requests: *const Granule,
    count: usize,
    out: *mut Snapshot,
    entries: *mut Item,
) -> i32 {
    ffi(|| {
        let Some(factory) = lookup(context) else {
            return REJECTED;
        };
        if !array(requests, count) || !array(entries, count) || !array(out, 1) {
            return REJECTED;
        }
        let requests = unsafe { std::slice::from_raw_parts(requests, count) };
        let Ok(mut state) = factory.state.lock() else {
            return REJECTED;
        };
        if !state.enrolled
            || factory.granules <= 1
            || !state
                .pool
                .as_ref()
                .is_some_and(NativeColdCudaPool::accepts_batch)
            || state.pin != 0
            || state.batch.owners.values().any(|owner| {
                matches!(
                    owner,
                    Owner::RetainedMapped { .. } | Owner::RetainedUnmapped | Owner::Blocked
                )
            })
        {
            return REJECTED;
        }
        if state.batch.observed.as_ref().is_some_and(|plan| {
            !plan
                .items
                .iter()
                .map(|item| item.granule)
                .eq(requests.iter().copied())
        }) {
            state.snapshot = 0;
        }
        let Some(nonce) = state.snapshot_nonce() else {
            return REJECTED;
        };
        let Some(plan) = factory.plan(&state.batch, requests, nonce) else {
            return REJECTED;
        };
        unsafe {
            out.write(plan.snapshot);
            entries.copy_from_nonoverlapping(plan.items.as_ptr(), count);
        }
        state.batch.observed = Some(plan);
        0
    })
}

unsafe extern "C" fn claim(
    context: *mut c_void,
    snapshot: *const Snapshot,
    entries: *const Item,
    count: usize,
    out: *mut u64,
) -> i32 {
    ffi(|| {
        let Some(factory) = lookup(context) else {
            return REJECTED;
        };
        if !array(snapshot, 1) || !array(entries, count) || !array(out, 1) {
            return REJECTED;
        }
        unsafe { out.write(0) };
        let snapshot = unsafe { *snapshot };
        let entries = unsafe { std::slice::from_raw_parts(entries, count) };
        let Ok(mut state) = factory.state.lock() else {
            return REJECTED;
        };
        if !state.enrolled
            || factory.granules <= 1
            || state.pin != 0
            || !state
                .pool
                .as_ref()
                .is_some_and(NativeColdCudaPool::accepts_batch)
            || snapshot.nonce == 0
            || snapshot.nonce != state.snapshot
        {
            return REJECTED;
        }
        let requests: Vec<_> = entries.iter().map(|item| item.granule).collect();
        let Some(plan) = factory.plan(&state.batch, &requests, state.snapshot) else {
            return REJECTED;
        };
        if plan.items != entries
            || plan.snapshot != snapshot
            || state.batch.observed.as_ref() != Some(&plan)
        {
            return REJECTED;
        }
        state.batch.observed = None;
        state.batch.plan = Some(plan);
        state.snapshot = 0;
        state.pin = snapshot.nonce;
        unsafe { out.write(state.pin) };
        0
    })
}

unsafe extern "C" fn run(
    context: *mut c_void,
    pin: u64,
    out: *mut Completion,
    count: usize,
) -> i32 {
    ffi(|| {
        let Some(factory) = lookup(context) else {
            return REJECTED;
        };
        if !array(out, count) {
            return REJECTED;
        }
        let (plan, inputs, receipts, mut pool) = {
            let Ok(mut state) = factory.state.lock() else {
                return REJECTED;
            };
            if state.pin != pin
                || pin == 0
                || state
                    .batch
                    .plan
                    .as_ref()
                    .is_none_or(|plan| !pinned_output(count, plan))
            {
                return REJECTED;
            }
            let plan = state.batch.plan.as_ref().expect("checked pinned plan");
            let mut inputs = Vec::with_capacity(count);
            let Some(receipts) = (0..count).map(|_| generation()).collect::<Option<Vec<_>>>()
            else {
                return REJECTED;
            };
            for item in &plan.items {
                let offset = item.granule.offset as usize;
                match item.kind {
                    Item::ALREADY_MAPPED => continue,
                    Item::CACHED_REMAP => {
                        let Some(Owner::Cached(handle)) = state.batch.owners.get(&item.owner)
                        else {
                            return REJECTED;
                        };
                        inputs.push(ColdBatchInput::Cached {
                            offset,
                            handle: *handle,
                        });
                    }
                    _ => inputs.push(ColdBatchInput::New { offset }),
                }
            }
            let Some(pool) = state.pool.take() else {
                return REJECTED;
            };
            let plan = state.batch.plan.take().expect("checked pinned plan");
            for item in &plan.items {
                if item.kind == Item::CACHED_REMAP {
                    state.batch.owners.remove(&item.owner);
                }
            }
            (plan, inputs, receipts, pool)
        };
        // No registry or factory lock is held during driver work. The host
        // has already spent only the cold purchases against the pinned plan.
        let mut outcomes = unsafe { pool.commit_funded_batch(&inputs) }.into_iter();
        let mut state = factory.state.lock().unwrap_or_else(|p| p.into_inner());
        state.pool = Some(pool);
        for (index, (item, receipt)) in plan.items.iter().zip(receipts).enumerate() {
            let offset = item.granule.offset;
            let (disposition, owner) = if item.kind == Item::ALREADY_MAPPED {
                (Completion::UNCHANGED, None)
            } else {
                match outcomes.next().expect("one result per acquired checkout") {
                    ColdBatchOutcome::Mapped(handle) => {
                        (Completion::MAPPED, Some(Owner::Mapped { offset, handle }))
                    }
                    ColdBatchOutcome::Cached(handle) => {
                        (Completion::CACHED, Some(Owner::Cached(handle)))
                    }
                    ColdBatchOutcome::NotAcquired => (Completion::NOT_ACQUIRED, None),
                    ColdBatchOutcome::Disposed => (Completion::DISPOSED, None),
                    ColdBatchOutcome::RetainedMapped(handle) => (
                        Completion::RETAINED_MAPPED,
                        Some(Owner::RetainedMapped { offset, handle }),
                    ),
                    ColdBatchOutcome::RetainedUnmapped => {
                        (Completion::RETAINED_UNMAPPED, Some(Owner::RetainedUnmapped))
                    }
                    ColdBatchOutcome::Unknown => (Completion::UNKNOWN, None),
                }
            };
            let receipt = owner.map_or(0, |owner| {
                state.batch.owners.insert(receipt, owner);
                receipt
            });
            unsafe {
                out.add(index).write(Completion {
                    owner: receipt,
                    disposition,
                    reserved: 0,
                })
            };
        }
        0
    })
}

unsafe extern "C" fn cache(context: *mut c_void, receipt: u64, out: *mut u64) -> i32 {
    ffi(|| {
        let Some(factory) = lookup(context) else {
            return REJECTED;
        };
        if !array(out, 1) {
            return REJECTED;
        }
        unsafe { out.write(0) };
        settle(&factory, receipt, Some(out))
    })
}

pub(super) fn settle(factory: &Factory, receipt: u64, cache: Option<*mut u64>) -> i32 {
    let (mut pool, offset, handle, replacement) = {
        let Ok(mut state) = factory.state.lock() else {
            return REJECTED;
        };
        if factory.granules <= 1 || state.pin != 0 {
            return REJECTED;
        }
        let Some(owner) = state.batch.owners.get(&receipt).copied() else {
            return REJECTED;
        };
        let (offset, handle) = match owner {
            Owner::Mapped { offset, handle } => (Some(offset as usize), handle),
            Owner::Cached(handle) if cache.is_none() => (None, handle),
            Owner::RetainedMapped { offset, handle } if cache.is_none() => {
                (Some(offset as usize), handle)
            }
            Owner::RetainedUnmapped if cache.is_none() => return BATCH_RELEASE_RETAINED_UNMAPPED,
            Owner::RetainedUnmapped | Owner::Blocked => return REJECTED,
            _ => return REJECTED,
        };
        let replacement = if cache.is_some() {
            let Some(id) = generation() else {
                return REJECTED;
            };
            id
        } else {
            0
        };
        let Some(pool) = state.pool.take() else {
            return OWNER_RELEASE_PENDING;
        };
        (pool, offset, handle, replacement)
    };
    // The receipt was checked and the exclusive pool removed from the
    // factory. This reservation has no external device-work consumers.
    let result = unsafe { pool.settle_batch_handle(offset, handle, cache.is_some()) };
    let mut state = factory.state.lock().unwrap_or_else(|p| p.into_inner());
    state.pool = Some(pool);
    match result {
        ColdRelease::Pending => OWNER_RELEASE_PENDING,
        ColdRelease::CacheRefused => BATCH_CACHE_REFUSED_UNCHANGED,
        ColdRelease::RetainedUnmapped => {
            state.batch.owners.insert(receipt, Owner::RetainedUnmapped);
            state.snapshot = 0;
            state.batch.observed = None;
            BATCH_RELEASE_RETAINED_UNMAPPED
        }
        ColdRelease::Retained => {
            state.batch.owners.insert(receipt, Owner::Blocked);
            state.snapshot = 0;
            state.batch.observed = None;
            REJECTED
        }
        ColdRelease::Complete => {
            state.snapshot = 0;
            state.batch.observed = None;
            state.batch.owners.remove(&receipt);
            if let Some(out) = cache {
                state
                    .batch
                    .owners
                    .insert(replacement, Owner::Cached(handle));
                unsafe { out.write(replacement) };
            }
            0
        }
    }
}
