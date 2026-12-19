use super::*;
use crate::abi::native_mapped_checkout::tests::PoolMechanism;
use nxrt_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
use nxrt_memory_governor::{
    HolderId, LeaseLedger, LedgerGovernor, MappedAllowance, MappedReclaimReport, MemoryGovernor,
    MemoryLease, ProcessMemoryManager, ReclaimableMappedHolder,
};
use std::{ptr, slice, sync::Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    First,
    Mixed,
    Partial,
    Unknown,
    Inspect,
}

const SCOPE: NativeMappedScopeV1 = NativeMappedScopeV1 {
    factory_generation: 101,
    pool_generation: 102,
    context_generation: 103,
    authority_generation: 104,
};

#[derive(Debug)]
struct State {
    step: Step,
    nonce: u64,
    claimed: u64,
    runs: usize,
    release_pending: bool,
    release_retained_unmapped: bool,
    stale_claim: bool,
    foreign_owner: bool,
    bad_budget: bool,
    replay: bool,
    used_at_run: u64,
}

#[derive(Debug)]
struct Fake {
    state: Mutex<State>,
    ledger: Arc<LedgerGovernor>,
}

impl Fake {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }
}

fn granule(offset: u64) -> NativeBatchGranuleV1 {
    NativeBatchGranuleV1 {
        allocation: 99,
        generation: 1,
        offset,
    }
}

unsafe extern "C" fn snapshot(
    context: *mut c_void,
    request: *const NativeBatchGranuleV1,
    count: usize,
    header: *mut NativeBatchSnapshotV1,
    entries: *mut NativeBatchItemV1,
) -> i32 {
    let fake = unsafe { &*context.cast::<Fake>() };
    let mut state = fake.lock();
    let request = unsafe { slice::from_raw_parts(request, count) };
    let planned: &[(u32, u64)] = match state.step {
        Step::First => &[(PURCHASE, 0)],
        Step::Mixed => &[(CACHE_HIT, 2), (PURCHASE, 0)],
        Step::Partial | Step::Unknown => &[(PURCHASE, 0), (PURCHASE, 0)],
        Step::Inspect => &[(EXISTING, 3)],
    };
    if count != planned.len() || request.iter().any(|item| item.generation != 1) {
        return -1;
    }
    if !state.replay {
        state.nonce += 1;
    }
    let mapped = planned.iter().filter(|(kind, _)| *kind != EXISTING).count() as u64 * 8;
    let purchased = planned.iter().filter(|(kind, _)| *kind == PURCHASE).count() as u64 * 8;
    unsafe {
        header.write(NativeBatchSnapshotV1 {
            scope: SCOPE,
            nonce: state.nonce,
            mapped_bytes: mapped,
            new_physical_bytes: purchased + u64::from(state.bad_budget),
        })
    };
    for (index, (&granule, &(kind, owner))) in request.iter().zip(planned).enumerate() {
        unsafe {
            entries.add(index).write(NativeBatchItemV1 {
                granule,
                kind,
                owner: if state.foreign_owner && kind != PURCHASE {
                    999
                } else {
                    owner
                },
                reserved: 0,
            })
        };
    }
    0
}

unsafe extern "C" fn claim(
    context: *mut c_void,
    header: *const NativeBatchSnapshotV1,
    _: *const NativeBatchItemV1,
    _: usize,
    pin: *mut u64,
) -> i32 {
    let fake = unsafe { &*context.cast::<Fake>() };
    let mut state = fake.lock();
    let header = unsafe { *header };
    if state.stale_claim
        || state.claimed != 0
        || header.scope != SCOPE
        || header.nonce != state.nonce
    {
        return -1;
    }
    state.claimed = header.nonce;
    unsafe { pin.write(state.claimed) };
    0
}

unsafe extern "C" fn run(
    context: *mut c_void,
    pin: u64,
    out: *mut NativeBatchCompletionV1,
    count: usize,
) -> i32 {
    let fake = unsafe { &*context.cast::<Fake>() };
    let mut state = fake.lock();
    if state.claimed != pin {
        return -1;
    }
    state.claimed = 0;
    state.runs += 1;
    state.used_at_run = fake.ledger.used(Tier::Device);
    let outcomes: &[(u32, u64)] = match state.step {
        Step::First => &[(MAPPED, 1)],
        Step::Mixed => &[(MAPPED, 3), (MAPPED, 4)],
        Step::Partial => &[(DISPOSED, 0), (RETAINED_UNMAPPED, 1)],
        Step::Unknown => &[(RETAINED_MAPPED, 1), (UNKNOWN, 0)],
        Step::Inspect => &[(UNCHANGED, 0)],
    };
    if count != outcomes.len() {
        return -1;
    }
    for (index, &(disposition, owner)) in outcomes.iter().enumerate() {
        unsafe {
            out.add(index).write(NativeBatchCompletionV1 {
                disposition,
                owner,
                reserved: 0,
            })
        };
    }
    0
}

unsafe extern "C" fn cache(_: *mut c_void, owner: u64, replacement: *mut u64) -> i32 {
    if owner != 1 {
        return BATCH_CACHE_REFUSED_UNCHANGED;
    }
    unsafe { replacement.write(2) };
    0
}

unsafe extern "C" fn dispose(context: *mut c_void, _: u64) -> i32 {
    let fake = unsafe { &*context.cast::<Fake>() };
    let state = fake.lock();
    if state.release_retained_unmapped {
        BATCH_RELEASE_RETAINED_UNMAPPED
    } else if state.release_pending {
        OWNER_RELEASE_PENDING
    } else {
        0
    }
}

unsafe extern "C" fn unpin(context: *mut c_void, pin: u64) {
    let fake = unsafe { &*context.cast::<Fake>() };
    let mut state = fake.lock();
    if state.claimed == pin {
        state.claimed = 0;
    }
}

unsafe extern "C" fn cold_snapshot(
    _: *mut c_void,
    _: *const NativeMappedRequestV1,
    _: *mut NativeMappedSnapshotV1,
) -> i32 {
    -1
}
unsafe extern "C" fn cold_claim(
    _: *mut c_void,
    _: *const NativeMappedSnapshotV1,
    _: *mut u64,
) -> i32 {
    -1
}
unsafe extern "C" fn cold_run(_: *mut c_void, _: u64, _: *mut NativeMappedCompletionV1) -> i32 {
    -1
}

unsafe extern "C" fn query(context: *mut c_void, out: *mut NativeMappedCheckoutApiV1) -> i32 {
    unsafe {
        ptr::write(
            out,
            NativeMappedCheckoutApiV1 {
                scope: SCOPE,
                context,
                snapshot: Some(cold_snapshot),
                claim: Some(cold_claim),
                run: Some(cold_run),
                unpin: Some(unpin),
                dispose: Some(dispose),
                batch: NativeBatchV1 {
                    snapshot: Some(snapshot),
                    claim: Some(claim),
                    run: Some(run),
                    cache_owner: Some(cache),
                },
                ..NativeMappedCheckoutApiV1::query()
            },
        )
    };
    0
}

fn setup(step: Step) -> (Arc<Fake>, Arc<RegisteredMappedPool>, NativeMappedCheckout) {
    let device = DeviceKey::device(0);
    let ledger = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        device, 16, 0, 0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let authority = manager
        .register_authority(device, "batch books", Arc::new(()), ledger.clone())
        .unwrap();
    manager
        .delegate_authority_capacity(&authority, Tier::Device, 16)
        .unwrap();
    let context = manager
        .register_provider_context(device, "batch context", Arc::new(()))
        .unwrap();
    let mechanism = manager
        .register_allocator(
            &context,
            &authority,
            "batch allocator",
            Arc::new(PoolMechanism),
        )
        .unwrap();
    let holder = manager
        .register_holder(&authority, "batch holder", None)
        .unwrap();
    let pool = Arc::new(
        manager
            .bind_registered(&mechanism)
            .unwrap()
            .register_mapped_pool(&holder, MemoryRole::KvCache, 8)
            .unwrap(),
    );
    let fake = Arc::new(Fake {
        ledger,
        state: Mutex::new(State {
            step,
            nonce: 0,
            claimed: 0,
            runs: 0,
            release_pending: false,
            release_retained_unmapped: false,
            stale_claim: false,
            foreign_owner: false,
            bad_budget: false,
            replay: false,
            used_at_run: 0,
        }),
    });
    let transport = unsafe {
        NativeMappedCheckout::negotiate(
            Arc::as_ptr(&fake).cast_mut().cast(),
            Some(query),
            SCOPE,
            pool.clone(),
            fake.clone(),
        )
    }
    .unwrap()
    .unwrap();
    (fake, pool, transport)
}

#[test]
fn native_batch_mixes_cached_and_new_handles_and_rejects_unenrolled_plans() {
    let (fake, pool, transport) = setup(Step::First);
    let mut first = transport.checkout_batch(&[granule(0)]).unwrap();
    assert!(first.published);
    let mut cached = first.owners[0]
        .as_mut()
        .unwrap()
        .try_cache()
        .unwrap()
        .unwrap();
    assert_eq!(
        (fake.ledger.used(Tier::Device), pool.mapped_bytes()),
        (8, 0)
    );
    fake.lock().step = Step::Mixed;
    let request = [granule(0), granule(8)];
    assert!(transport.checkout_batch(&[granule(0), granule(0)]).is_err());
    fake.lock().foreign_owner = true;
    assert!(transport.checkout_batch(&request).is_err());
    fake.lock().foreign_owner = false;
    fake.lock().bad_budget = true;
    assert!(transport.checkout_batch(&request).is_err());
    fake.lock().bad_budget = false;
    fake.lock().stale_claim = true;
    assert!(transport.checkout_batch(&request).is_err());
    fake.lock().stale_claim = false;
    assert_eq!((fake.lock().runs, fake.ledger.used(Tier::Device)), (1, 8));
    let mut mixed = transport.checkout_batch(&request).unwrap();
    assert!(mixed.published);
    assert_eq!(fake.lock().used_at_run, 16);
    assert_eq!(
        (fake.ledger.used(Tier::Device), pool.mapped_bytes()),
        (16, 16)
    );
    assert!(cached.try_dispose().is_err());
    assert!(mixed.owners[0].as_mut().unwrap().try_cache().is_err());
    fake.lock().step = Step::First;
    assert!(transport.checkout_batch(&[granule(0)]).is_err());
    assert_eq!(
        fake.lock().runs,
        2,
        "cannot treat a published mapping as a cold purchase"
    );
    fake.lock().step = Step::Inspect;
    {
        let mut state = fake.lock();
        state.nonce = transport.0.last_claimed_batch.load(Ordering::Acquire);
        state.replay = true;
    }
    assert!(transport.checkout_batch(&[granule(0)]).is_err());
    fake.lock().replay = false;
    let unchanged = transport.checkout_batch(&[granule(0)]).unwrap();
    assert!(unchanged.published);
    assert_eq!(unchanged.outcomes, [MappedBatchOutcome::Unchanged]);
    assert!(unchanged.owners[0].is_none());
    for owner in mixed.owners.iter_mut().flatten() {
        assert!(owner.try_dispose().unwrap());
    }
    assert_eq!(
        (fake.ledger.used(Tier::Device), pool.mapped_bytes()),
        (0, 0)
    );
}

#[test]
fn native_batch_never_publishes_partial_rollback_and_keeps_delayed_disposal_charged() {
    let (fake, pool, transport) = setup(Step::Partial);
    let mut partial = transport.checkout_batch(&[granule(0), granule(8)]).unwrap();
    assert!(!partial.published);
    assert_eq!(
        partial.outcomes,
        [
            MappedBatchOutcome::Disposed,
            MappedBatchOutcome::RetainedUnmapped
        ]
    );
    assert!(partial.owners[0].is_none());
    assert_eq!(fake.lock().used_at_run, 16);
    assert_eq!(
        (fake.ledger.used(Tier::Device), pool.mapped_bytes()),
        (8, 0)
    );
    fake.lock().release_pending = true;
    let residual = partial.owners[1].as_mut().unwrap();
    assert!(!residual.try_dispose().unwrap());
    assert_eq!(fake.ledger.used(Tier::Device), 8);
    fake.lock().release_pending = false;
    assert!(residual.try_dispose().unwrap());
    assert!(residual.try_dispose().is_err());
    assert_eq!(fake.ledger.used(Tier::Device), 0);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "unproved physical disposal intentionally retains the pool"
)]
fn native_batch_dispose_accounts_for_proven_unmapping_without_refunding_the_handle() {
    let (fake, pool, transport) = setup(Step::First);
    let mut first = transport.checkout_batch(&[granule(0)]).unwrap();
    let owner = first.owners[0].as_mut().unwrap();
    fake.lock().release_retained_unmapped = true;
    assert!(owner.try_dispose().is_err());
    assert!(owner.try_dispose().is_err());
    assert_eq!(
        (fake.ledger.used(Tier::Device), pool.mapped_bytes()),
        (8, 0)
    );
}

#[test]
fn native_batch_reclaim_is_unlocked_and_recursive_batch_cannot_spend() {
    struct Victim {
        transport: Arc<NativeMappedCheckout>,
        fake: Arc<Fake>,
        allowance: MappedAllowance,
        lease: Mutex<MemoryLease>,
    }
    impl ReclaimableMappedHolder for Victim {
        fn allowance(&self) -> MappedAllowance {
            self.allowance.clone()
        }
        fn reclaim_priority(&self) -> u32 {
            0
        }
        fn mapped_bytes(&self) -> u64 {
            self.allowance.mapped_bytes()
        }
        fn reclaim_mapped(
            &self,
            bytes: u64,
        ) -> std::result::Result<MappedReclaimReport, MemoryError> {
            assert!(
                self.fake.state.try_lock().is_ok(),
                "provider snapshot lock must be released"
            );
            assert!(
                self.transport.0.batch_operation.try_lock().is_ok(),
                "host transport lock must be released"
            );
            self.fake.lock().replay = true;
            assert!(self.transport.checkout_batch(&[granule(0)]).is_err());
            self.fake.lock().replay = false;
            let released = self.allowance.unmap(bytes);
            self.lease.lock().unwrap().shrink(released);
            Ok(MappedReclaimReport {
                target_bytes: bytes,
                reclaimed_bytes: released,
            })
        }
    }
    let (fake, pool, transport) = setup(Step::First);
    let ledger = &fake.ledger;
    let holder = HolderId::new(100);
    let allowance = ledger
        .reserve_mapped_allowance(Tier::Device, 16, MemoryRole::Weights, holder)
        .unwrap();
    allowance.try_map(16).unwrap();
    let lease = ledger
        .reserve(Tier::Device, 16, MemoryRole::Weights, holder)
        .unwrap();
    let transport = Arc::new(transport);
    let victim: Arc<dyn ReclaimableMappedHolder> = Arc::new(Victim {
        transport: transport.clone(),
        fake: fake.clone(),
        allowance,
        lease: Mutex::new(lease),
    });
    let _registration = ledger.register_reclaimable_mapped_holder(&victim).unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        sender
            .send(transport.checkout_batch(&[granule(0)]))
            .unwrap();
    });
    let mut applied = receiver
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("recursive batch must not deadlock")
        .unwrap();
    worker.join().unwrap();
    assert!(applied.published);
    assert_eq!(fake.lock().runs, 1);
    assert_eq!((ledger.used(Tier::Device), pool.mapped_bytes()), (16, 8));
    assert!(applied.owners[0].as_mut().unwrap().try_dispose().unwrap());
    assert_eq!(ledger.used(Tier::Device), 8);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "unproved pool ownership intentionally survives all owners"
)]
fn native_batch_preserves_known_and_unknown_ownership_separately() {
    let (fake, pool, transport) = setup(Step::Unknown);
    let mut result = transport.checkout_batch(&[granule(0), granule(8)]).unwrap();
    assert!(!result.published);
    assert_eq!(
        result.outcomes,
        [
            MappedBatchOutcome::RetainedMapped,
            MappedBatchOutcome::Unknown
        ]
    );
    assert!(result.owners[1].is_none());
    assert_eq!(
        (fake.ledger.used(Tier::Device), pool.mapped_bytes()),
        (16, 8)
    );
    assert!(result.owners[0].as_mut().unwrap().try_dispose().unwrap());
    assert_eq!(
        (fake.ledger.used(Tier::Device), pool.mapped_bytes()),
        (8, 0)
    );
    assert!(transport.checkout_batch(&[granule(0), granule(8)]).is_err());
}
