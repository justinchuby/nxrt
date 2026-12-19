use super::*;
use nxrt_memory_api::{
    AllocationReleaseOutcome, DeviceAllocator, DeviceKey, MemoryError, MemoryRole, Tier,
};
use nxrt_memory_governor::{
    HolderId, LeaseLedger, LedgerGovernor, MappedAllowance, MappedReclaimReport, MemoryGovernor,
    MemoryLease, ProcessMemoryLimits, ProcessMemoryManager, ReclaimableMappedHolder,
};
use std::ptr::NonNull;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

const SCOPE: NativeMappedScopeV1 = NativeMappedScopeV1 {
    factory_generation: 19,
    pool_generation: 23,
    context_generation: 29,
    authority_generation: 31,
};

#[derive(Debug)]
pub(super) struct PoolMechanism;

impl DeviceAllocator for PoolMechanism {
    fn allocate(&self, bytes: usize, _: usize) -> std::result::Result<NonNull<u8>, MemoryError> {
        Err(MemoryError::InvalidRequest {
            tier: "device",
            requested: bytes as u64,
            reason: "fixture accepts only registered mapped checkouts",
        })
    }

    unsafe fn release(&self, _: NonNull<u8>, _: usize, _: usize) -> AllocationReleaseOutcome {
        AllocationReleaseOutcome::failed("no ordinary allocations belong to this pool")
    }

    fn device(&self) -> DeviceKey {
        DeviceKey::device(0)
    }
}

#[derive(Debug)]
struct Physical {
    allocation_generation: u64,
    generation_at_snapshot: u64,
    next_snapshot: u64,
    pin: u64,
    started: bool,
    ran: u64,
    owned: u64,
    funded_on_entry: u64,
    result: u32,
    can_dispose: bool,
}

#[derive(Debug)]
struct Provider {
    ledger: Arc<LedgerGovernor>,
    physical: Mutex<Physical>,
}

impl Provider {
    fn lock(&self) -> std::sync::MutexGuard<'_, Physical> {
        self.physical.lock().unwrap_or_else(|p| p.into_inner())
    }
}

unsafe extern "C" fn snapshot(
    context: *mut c_void,
    request: *const NativeMappedRequestV1,
    out: *mut NativeMappedSnapshotV1,
) -> i32 {
    let provider = unsafe { &*context.cast::<Provider>() };
    let request = unsafe { *request };
    let mut physical = provider.lock();
    if request.allocation != 4 || request.allocation_generation != physical.allocation_generation {
        return -1;
    }
    physical.next_snapshot += 1;
    physical.generation_at_snapshot = physical.allocation_generation;
    unsafe {
        out.write(NativeMappedSnapshotV1 {
            scope: SCOPE,
            nonce: physical.next_snapshot,
            mapped_upper_bound: 8,
        })
    };
    0
}

unsafe extern "C" fn claim(
    context: *mut c_void,
    snapshot: *const NativeMappedSnapshotV1,
    out: *mut u64,
) -> i32 {
    let provider = unsafe { &*context.cast::<Provider>() };
    let snapshot = unsafe { *snapshot };
    let mut physical = provider.lock();
    if snapshot.scope != SCOPE
        || snapshot.nonce != physical.next_snapshot
        || physical.generation_at_snapshot != physical.allocation_generation
        || physical.pin != 0
        || physical.owned != 0
    {
        return -1;
    }
    physical.generation_at_snapshot = 0;
    physical.pin = snapshot.nonce;
    physical.started = false;
    unsafe { out.write(physical.pin) };
    0
}

unsafe extern "C" fn run(
    context: *mut c_void,
    pin: u64,
    out: *mut NativeMappedCompletionV1,
) -> i32 {
    let provider = unsafe { &*context.cast::<Provider>() };
    let mut physical = provider.lock();
    if pin == 0 || pin != physical.pin || physical.started {
        return -1;
    }
    physical.started = true;
    physical.ran += 1;
    physical.funded_on_entry = provider.ledger.used(Tier::Device);
    let mut evidence = NativeMappedCompletionV1 {
        outcome: physical.result,
        ..NativeMappedCompletionV1::default()
    };
    if evidence.outcome != CHECKOUT_ROLLED_BACK {
        physical.owned = pin;
        evidence.physical_receipt = pin;
    }
    evidence.mapped_bytes = match evidence.outcome {
        CHECKOUT_APPLIED => 8,
        CHECKOUT_RETAINED => 4,
        _ => 0,
    };
    unsafe { out.write(evidence) };
    0
}

unsafe extern "C" fn unpin(context: *mut c_void, pin: u64) {
    let provider = unsafe { &*context.cast::<Provider>() };
    let mut physical = provider.lock();
    if physical.pin == pin {
        physical.pin = 0;
    }
}

unsafe extern "C" fn dispose(context: *mut c_void, receipt: u64) -> i32 {
    let provider = unsafe { &*context.cast::<Provider>() };
    let mut physical = provider.lock();
    if receipt == 0 || receipt != physical.owned {
        return -1;
    }
    if !physical.can_dispose {
        return OWNER_RELEASE_PENDING;
    }
    physical.owned = 0;
    0
}

unsafe extern "C" fn query(factory: *mut c_void, out: *mut NativeMappedCheckoutApiV1) -> i32 {
    if unsafe { (*out).version } != NATIVE_MAPPED_CHECKOUT_V1_VERSION
        || unsafe { (*out).struct_size } != size_of::<NativeMappedCheckoutApiV1>() as u32
    {
        return CHECKOUT_UNSUPPORTED;
    }
    unsafe {
        out.write(NativeMappedCheckoutApiV1 {
            scope: SCOPE,
            context: factory,
            snapshot: Some(snapshot),
            claim: Some(claim),
            run: Some(run),
            unpin: Some(unpin),
            dispose: Some(dispose),
            ..NativeMappedCheckoutApiV1::query()
        })
    };
    0
}

unsafe extern "C" fn wrong_version(
    factory: *mut c_void,
    out: *mut NativeMappedCheckoutApiV1,
) -> i32 {
    let status = unsafe { query(factory, out) };
    if status == 0 {
        unsafe { (*out).version += 1 };
    }
    status
}

struct Fixture {
    provider: Arc<Provider>,
    pool: Arc<RegisteredMappedPool>,
}

impl Fixture {
    fn new() -> Self {
        let device = DeviceKey::device(0);
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            device_bytes: 32,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let ledger = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            device, 32, 0, 0,
        )));
        let authority = manager
            .register_authority(
                device,
                "fixture Device authority",
                Arc::new(()),
                ledger.clone(),
            )
            .unwrap();
        manager
            .delegate_authority_capacity(&authority, Tier::Device, 32)
            .unwrap();
        let context = manager
            .register_provider_context(device, "fixture provider context", Arc::new(()))
            .unwrap();
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                "fixture physical pool",
                Arc::new(PoolMechanism),
            )
            .unwrap();
        manager.select(&mechanism).unwrap();
        let holder = manager
            .register_holder(&authority, "fixture pool holder", None)
            .unwrap();
        let pool = manager
            .bind_registered(&mechanism)
            .unwrap()
            .register_mapped_pool(&holder, MemoryRole::KvCache, 8)
            .unwrap();
        Self {
            pool: Arc::new(pool),
            provider: Arc::new(Provider {
                ledger,
                physical: Mutex::new(Physical {
                    allocation_generation: 1,
                    generation_at_snapshot: 0,
                    next_snapshot: 0,
                    pin: 0,
                    started: false,
                    ran: 0,
                    owned: 0,
                    funded_on_entry: 0,
                    result: CHECKOUT_APPLIED,
                    can_dispose: false,
                }),
            }),
        }
    }

    fn negotiate(
        &self,
        scope: NativeMappedScopeV1,
        export: Option<QueryNativeMappedCheckoutV1>,
    ) -> Result<Option<NativeMappedCheckout>> {
        // Test registration created this exact physical mechanism and scope.
        // The FFI transport never receives the manager or the standing lease.
        unsafe {
            NativeMappedCheckout::negotiate(
                Arc::as_ptr(&self.provider).cast_mut().cast(),
                export,
                scope,
                self.pool.clone(),
                self.provider.clone(),
            )
        }
    }

    fn checkout(&self) -> NativeMappedCheckout {
        self.negotiate(SCOPE, Some(query)).unwrap().unwrap()
    }
}

fn request(generation: u64) -> NativeMappedRequestV1 {
    NativeMappedRequestV1 {
        allocation: 4,
        allocation_generation: generation,
        offset: 0,
        bytes: 8,
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the separately built CUDA-enabled cdylib; set ONNX_GENAI_CUDA_EP_LIB"]
fn dynamic_cuda_cold_pool_enrollment_spends_once_and_closes_without_v1_fallback() {
    const LIMIT: u64 = 64 << 20;
    let path = std::path::PathBuf::from(
        std::env::var_os("ONNX_GENAI_CUDA_EP_LIB").expect("CUDA plugin path"),
    )
    .canonicalize()
    .unwrap();
    let device = DeviceKey::device(0);
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        device_bytes: LIMIT,
        ..ProcessMemoryLimits::UNLIMITED
    })
    .unwrap();
    let ledger = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        device, LIMIT, 0, 0,
    )));
    let authority = manager
        .register_authority(
            device,
            "H200 Device authority",
            Arc::new(()),
            ledger.clone(),
        )
        .unwrap();
    manager
        .delegate_authority_capacity(&authority, Tier::Device, LIMIT)
        .unwrap();
    let holder = manager
        .register_holder(&authority, "Native CUDA cold pool", None)
        .unwrap();
    assert!(
        unsafe { CudaHostFundedColdPool::open(&path, &manager, &authority, &holder, false) }
            .is_err()
    );
    let other_manager = ProcessMemoryManager::new().unwrap();
    let other_authority = other_manager
        .register_authority(device, "foreign owner", Arc::new(()), ledger.clone())
        .unwrap();
    let foreign_holder = other_manager
        .register_holder(&other_authority, "foreign holder", None)
        .unwrap();
    assert!(
        unsafe { CudaHostFundedColdPool::open(&path, &manager, &authority, &foreign_holder, true) }
            .is_err()
    );
    assert_eq!(ledger.used(Tier::Device), 0);
    let initial = manager.snapshot().unwrap();
    assert!(
        initial.external_capacities.is_empty(),
        "failed enrollment must not leave a standing lease"
    );
    assert!(
        initial.mechanism_snapshots.is_empty(),
        "failed enrollment must retire its provider registration"
    );

    let pool = unsafe { CudaHostFundedColdPool::open(&path, &manager, &authority, &holder, true) }
        .unwrap();
    let request = pool.request();
    let granule = request.bytes;
    assert!(granule > 0 && granule <= LIMIT);
    let opened = manager.snapshot().unwrap();
    assert_eq!(opened.external_capacities.len(), 1);
    assert_eq!(opened.external_capacities[0].bytes, 0);
    assert_eq!(
        ledger.used(Tier::Device),
        0,
        "bootstrap reserves only virtual space"
    );
    assert!(
        pool.checkout(NativeMappedRequestV1 {
            allocation_generation: request.allocation_generation + 1,
            ..request
        })
        .is_err()
    );
    assert_eq!(
        ledger.used(Tier::Device),
        0,
        "stale generation cannot spend"
    );

    let pressure = ledger
        .reserve_mapped_allowance(Tier::Device, LIMIT, MemoryRole::Weights, HolderId::new(91))
        .unwrap();
    assert!(
        pool.checkout(request).is_err(),
        "mapped allowance pressure refuses the checkout"
    );
    assert_eq!(
        ledger.used(Tier::Device),
        0,
        "refused grant cannot create a handle"
    );
    drop(pressure);
    let result = pool.checkout(request).unwrap();
    assert_eq!(
        result.outcome,
        MappedPoolOutcome::Applied {
            mapped_bytes: granule
        }
    );
    let mut owner = result.owner.unwrap();
    assert_eq!(ledger.used(Tier::Device), granule);
    let mapped = manager.snapshot().unwrap();
    assert_eq!(mapped.external_capacities.len(), 1);
    assert_eq!(mapped.external_capacities[0].bytes, granule);
    assert_eq!(
        manager.process_used(Tier::Device),
        LIMIT,
        "uses the one delegated process budget"
    );
    assert!(
        pool.checkout(request).is_err(),
        "a live scope cannot buy or remap a second granule"
    );
    assert_eq!(ledger.used(Tier::Device), granule);
    drop(pool);
    assert_eq!(
        ledger.used(Tier::Device),
        granule,
        "owner pins the real plugin/context"
    );
    assert!(owner.try_dispose().unwrap());
    assert_eq!(ledger.used(Tier::Device), 0);
    drop(owner);
    let closed = manager.snapshot().unwrap();
    assert!(closed.external_capacities.is_empty());
    assert!(closed.mechanism_snapshots.is_empty());
    println!(
        "Native CUDA cold pool: stale, foreign enrollment and pressured checkout refused; one grant mapped and charged {granule} B; close left 0 physical bytes and no registration"
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU and the separately built CUDA-enabled cdylib; set ONNX_GENAI_CUDA_EP_LIB"]
fn dynamic_cuda_batch_mixes_cached_and_fresh_granules_under_one_lease() {
    use super::NativeBatchGranuleV1;
    let path = std::path::PathBuf::from(
        std::env::var_os("ONNX_GENAI_CUDA_EP_LIB").expect("CUDA plugin path"),
    );
    let device = DeviceKey::device(0);
    let limit = 64 << 20;
    let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
        device_bytes: limit,
        ..ProcessMemoryLimits::UNLIMITED
    })
    .unwrap();
    let ledger = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        device, limit, 0, 0,
    )));
    let authority = manager
        .register_authority(
            device,
            "Device batch authority",
            Arc::new(()),
            ledger.clone(),
        )
        .unwrap();
    manager
        .delegate_authority_capacity(&authority, Tier::Device, limit)
        .unwrap();
    let holder = manager
        .register_holder(&authority, "Native CUDA batch", None)
        .unwrap();
    let pool = unsafe {
        CudaHostFundedColdPool::open_granules(&path, &manager, &authority, &holder, true, 3)
    }
    .unwrap();
    let request = pool.request();
    let bytes = request.bytes;
    ledger.ledger().set_limit(Tier::Device, 2 * bytes);
    let granule = |index| NativeBatchGranuleV1 {
        allocation: request.allocation,
        generation: request.allocation_generation,
        offset: index * bytes,
    };
    assert!(pool.checkout(request).is_err());
    assert!(
        pool.checkout_batch(&[NativeBatchGranuleV1 {
            generation: request.allocation_generation + 1,
            ..granule(0)
        }])
        .is_err()
    );
    assert_eq!(ledger.used(Tier::Device), 0);
    let mut first = pool.checkout_batch(&[granule(0)]).unwrap();
    assert!(first.published);
    let mut cached = first.owners[0]
        .as_mut()
        .unwrap()
        .try_cache()
        .unwrap()
        .unwrap();
    assert_eq!((ledger.used(Tier::Device), pool.mapped_bytes()), (bytes, 0));

    let pressure = ledger
        .reserve(Tier::Device, bytes, MemoryRole::Weights, HolderId::new(91))
        .unwrap();
    assert!(pool.checkout_batch(&[granule(0), granule(1)]).is_err());
    assert_eq!(
        (ledger.used(Tier::Device), pool.mapped_bytes()),
        (2 * bytes, 0)
    );
    drop(pressure);
    let mut mixed = pool.checkout_batch(&[granule(0), granule(1)]).unwrap();
    assert!(mixed.published);
    assert_eq!(
        (ledger.used(Tier::Device), pool.mapped_bytes()),
        (2 * bytes, 2 * bytes)
    );
    let accounting = manager.snapshot().unwrap();
    assert_eq!(accounting.external_capacities.len(), 1);
    assert_eq!(accounting.external_capacities[0].bytes, 2 * bytes);
    assert!(cached.try_dispose().is_err());
    let unchanged = pool.checkout_batch(&[granule(1)]).unwrap();
    assert!(unchanged.published);
    assert!(unchanged.owners[0].is_none());
    assert!(pool.checkout_batch(&[granule(2)]).is_err());
    assert!(mixed.owners[0].as_mut().unwrap().try_dispose().unwrap());
    let mut regrowth = pool.checkout_batch(&[granule(1), granule(2)]).unwrap();
    assert!(regrowth.published);
    assert!(regrowth.owners[0].is_none());
    assert_eq!(
        (ledger.used(Tier::Device), pool.mapped_bytes()),
        (2 * bytes, 2 * bytes)
    );
    drop(pool);
    assert!(mixed.owners[1].as_mut().unwrap().try_dispose().unwrap());
    assert!(regrowth.owners[1].as_mut().unwrap().try_dispose().unwrap());
    assert_eq!(ledger.used(Tier::Device), 0);
    drop((first, cached, mixed, regrowth));
    let closed = manager.snapshot().unwrap();
    assert!(closed.external_capacities.is_empty());
    assert!(closed.mechanism_snapshots.is_empty());
    println!(
        "Native CUDA batch: mixed cache/new and same-scope regrowth mapped {} B on one standing lease; close left zero physical bytes and no registration",
        2 * bytes
    );
}

#[test]
fn cold_cuda_pool_rejects_foreign_registration_before_loading_the_plugin() {
    use nxrt_memory_governor::AllocationTransactionError;

    let device = DeviceKey::device(0);
    let ledger = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        device, 32, 0, 0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let authority = manager
        .register_authority(device, "request authority", Arc::new(()), ledger.clone())
        .unwrap();
    manager
        .delegate_authority_capacity(&authority, Tier::Device, 32)
        .unwrap();
    let elsewhere = ProcessMemoryManager::new().unwrap();
    let foreign = elsewhere
        .register_authority(device, "foreign authority", Arc::new(()), ledger)
        .unwrap();
    let holder = elsewhere
        .register_holder(&foreign, "foreign holder", None)
        .unwrap();
    let outcome = unsafe {
        CudaHostFundedColdPool::open(
            std::path::Path::new("unreachable-cuda-plugin"),
            &manager,
            &authority,
            &holder,
            true,
        )
    };
    let Err(EpError::Backend { source, .. }) = outcome else {
        panic!("host registration must be checked before accessing the plugin path");
    };
    assert!(matches!(
        source.downcast_ref::<AllocationTransactionError>(),
        Some(AllocationTransactionError::ForeignHandle(
            "mapped pool holder"
        ))
    ));
    assert!(manager.snapshot().unwrap().mechanism_snapshots.is_empty());
}

#[test]
fn native_mapped_checkout_is_optional_and_validates_exact_scope() {
    let fixture = Fixture::new();
    assert!(fixture.negotiate(SCOPE, None).unwrap().is_none());
    assert!(fixture.negotiate(SCOPE, Some(wrong_version)).is_err());
    let wrong = NativeMappedScopeV1 {
        pool_generation: SCOPE.pool_generation + 1,
        ..SCOPE
    };
    assert!(fixture.negotiate(wrong, Some(query)).is_err());
    let checkout = fixture.checkout();
    assert!(checkout.checkout(request(2)).is_err());
    assert!(
        checkout
            .checkout(NativeMappedRequestV1 {
                bytes: 9,
                ..request(1)
            })
            .is_err()
    );
    assert_eq!(fixture.provider.lock().ran, 0);
    assert_eq!(fixture.provider.ledger.used(Tier::Device), 0);
    assert!(
        fixture.negotiate(SCOPE, Some(query)).is_err(),
        "a pool already owns its backing generation"
    );
}

#[test]
fn native_mapped_checkout_cannot_attach_to_a_pool_after_first_work() {
    let fixture = Fixture::new();
    let grant = fixture.pool.prepare(8).unwrap();
    let rolled_back = unsafe {
        fixture.pool.checkout(grant, MappedPoolCheckout::New, || {
            MappedPoolOutcome::RolledBack
        })
    }
    .unwrap();
    assert!(rolled_back.owner.is_none());
    assert_eq!(fixture.provider.ledger.used(Tier::Device), 0);
    assert!(
        fixture.negotiate(SCOPE, Some(query)).is_err(),
        "zero current charge does not prove a never-used pool"
    );
    assert_eq!(fixture.provider.lock().ran, 0);
}

#[test]
fn native_mapped_checkout_preserves_partial_ownership_until_exact_disposal() {
    let fixture = Fixture::new();
    fixture.provider.lock().result = CHECKOUT_RETAINED;
    let transport = fixture.checkout();
    let result = transport.checkout(request(1)).unwrap();
    assert_eq!(
        result.outcome,
        MappedPoolOutcome::Retained { mapped_bytes: 4 }
    );
    let mut owner = result.owner.unwrap();
    assert_eq!(fixture.provider.lock().funded_on_entry, 8);
    assert_eq!(fixture.provider.ledger.used(Tier::Device), 8);
    assert_eq!(fixture.pool.mapped_bytes(), 4);
    assert!(!owner.try_dispose().unwrap());
    assert_eq!(fixture.provider.ledger.used(Tier::Device), 8);
    assert_eq!(fixture.pool.mapped_bytes(), 4);
    let mut evidence = NativeMappedCompletionV1::default();
    assert_ne!(
        unsafe {
            run(
                Arc::as_ptr(&fixture.provider).cast_mut().cast(),
                1,
                &mut evidence,
            )
        },
        0,
        "a finished provider pin cannot replay"
    );
    fixture.provider.lock().can_dispose = true;
    assert!(owner.try_dispose().unwrap());
    assert!(
        owner.try_dispose().unwrap(),
        "completed disposal is not sent again"
    );
    assert_eq!(fixture.pool.mapped_bytes(), 0);
    assert_eq!(fixture.provider.ledger.used(Tier::Device), 0);
    fixture.provider.lock().result = CHECKOUT_ROLLED_BACK;
    let rolled_back = transport.checkout(request(1)).unwrap();
    assert_eq!(rolled_back.outcome, MappedPoolOutcome::RolledBack);
    assert!(rolled_back.owner.is_none());
    assert_eq!(fixture.provider.lock().ran, 2);
    assert_eq!(fixture.provider.ledger.used(Tier::Device), 0);
    let provider = Arc::downgrade(&fixture.provider);
    drop(owner);
    drop(transport);
    drop(fixture);
    assert!(
        provider.upgrade().is_none(),
        "settled backing is not pinned forever"
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "intentionally retains an unproved physical owner for process lifetime"
)]
fn native_mapped_checkout_unknown_owner_cannot_be_refunded() {
    let fixture = Fixture::new();
    fixture.provider.lock().result = CHECKOUT_UNKNOWN;
    let result = fixture.checkout().checkout(request(1)).unwrap();
    assert_eq!(result.outcome, MappedPoolOutcome::Unknown);
    let mut owner = result.owner.unwrap();
    fixture.provider.lock().can_dispose = true;
    assert!(owner.try_dispose().is_err());
    assert_ne!(fixture.provider.lock().owned, 0);
    assert_eq!(fixture.provider.ledger.used(Tier::Device), 8);
    assert_eq!(fixture.pool.mapped_bytes(), 0);
    drop(owner);
    assert_eq!(fixture.provider.ledger.used(Tier::Device), 8);
    let provider = Arc::downgrade(&fixture.provider);
    drop(fixture);
    assert!(
        provider.upgrade().is_some(),
        "unresolved backing cannot drop with its host facade"
    );
}

#[test]
fn native_mapped_checkout_reclaims_unlocked_and_refuses_a_stale_snapshot_before_work() {
    struct Victim {
        fixture: Arc<Fixture>,
        allowance: MappedAllowance,
        lease: Mutex<MemoryLease>,
        reclaimed: AtomicBool,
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
            let mut provider = self
                .fixture
                .provider
                .physical
                .try_lock()
                .expect("reclaim must run after the provider snapshot lock is released");
            assert!(
                self.fixture.pool.prepare(1).is_err(),
                "recursive checkout cannot join its own grant queue"
            );
            provider.allocation_generation += 1;
            let reclaimed = self.allowance.unmap(bytes);
            self.lease.lock().unwrap().shrink(reclaimed);
            self.reclaimed.store(true, Ordering::Release);
            Ok(MappedReclaimReport {
                target_bytes: bytes,
                reclaimed_bytes: reclaimed,
            })
        }
    }
    let fixture = Arc::new(Fixture::new());
    let ledger = &fixture.provider.ledger;
    let holder = HolderId::new(100);
    let allowance = ledger
        .reserve_mapped_allowance(Tier::Device, 32, MemoryRole::Weights, holder)
        .unwrap();
    allowance.try_map(32).unwrap();
    let lease = ledger
        .reserve(Tier::Device, 32, MemoryRole::Weights, holder)
        .unwrap();
    let victim = Arc::new(Victim {
        fixture: fixture.clone(),
        allowance,
        lease: Mutex::new(lease),
        reclaimed: AtomicBool::new(false),
    });
    let erased: Arc<dyn ReclaimableMappedHolder> = victim.clone();
    let _registration = ledger.register_reclaimable_mapped_holder(&erased).unwrap();
    let transport = Arc::new(fixture.checkout());
    let (sender, receiver) = std::sync::mpsc::channel();
    let worker_transport = Arc::clone(&transport);
    let worker = std::thread::spawn(move || {
        sender.send(worker_transport.checkout(request(1))).unwrap();
    });
    assert!(
        receiver
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("reclaim must not deadlock")
            .is_err()
    );
    worker.join().unwrap();
    assert!(victim.reclaimed.load(Ordering::Acquire));
    assert_eq!(fixture.provider.lock().ran, 0);
    assert_eq!(ledger.used(Tier::Device), 24);
    assert_eq!(fixture.pool.mapped_bytes(), 0);
    let mut owner = transport.checkout(request(2)).unwrap().owner.unwrap();
    assert_eq!(fixture.provider.lock().funded_on_entry, 32);
    fixture.provider.lock().can_dispose = true;
    assert!(owner.try_dispose().unwrap());
    assert_eq!(ledger.used(Tier::Device), 24);
}
