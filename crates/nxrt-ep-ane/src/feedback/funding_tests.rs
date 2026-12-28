use super::*;
use nxrt_ep_api::resources::ResourceDomain;
use nxrt_memory_api::Tier;
use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

// Logical bytes at completed Host copies, independent of the session plan.
// The fixed EP copies on the caller thread, including async submit and finish.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Traffic {
    pub seed: usize,
    pub read: usize,
    pub input: usize,
    pub output: usize,
    pub private_caches: usize,
}

thread_local! {
    // Benchmark control. Keep production dispatch and cache capacity unchanged.
    pub(crate) static FRESH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static COPIES: std::cell::Cell<Traffic> = const { std::cell::Cell::new(Traffic {
        seed: 0, read: 0, input: 0, output: 0, private_caches: 0,
    }) };
}

pub(super) fn record(update: impl FnOnce(&mut Traffic)) {
    COPIES.with(|counter| {
        let mut traffic = counter.get();
        update(&mut traffic);
        counter.set(traffic);
    });
}

pub(crate) fn take_traffic() -> Traffic {
    COPIES.take()
}

pub(crate) struct Books {
    manager: ProcessMemoryManager,
    ledger: Arc<LeaseLedger>,
    pub funding: ResourceFunding,
}

impl Books {
    pub fn new(device: DeviceKey) -> Self {
        let manager = ProcessMemoryManager::new().unwrap();
        let ledger = LeaseLedger::new_for_device(device, 1 << 20, 1 << 20, 0);
        let authority = manager
            .register_authority(
                device,
                "feedback test",
                Arc::new(()),
                Arc::new(LedgerGovernor::new(ledger.clone())),
            )
            .unwrap();
        let funding = ResourceDomain::new(&manager)
            .register_funding(authority, "feedback surfaces")
            .unwrap();
        Self {
            manager,
            ledger,
            funding,
        }
    }

    pub fn checkpoint_memory(&self) -> Result<nxrt_ep_cpu::CpuBufferMemory> {
        nxrt_ep_cpu::CpuBufferMemory::governed(
            &self.manager,
            Arc::new(LedgerGovernor::new(self.ledger.clone())),
        )
    }

    pub fn limit(&self, bytes: usize) {
        self.manager
            .set_process_limit(Tier::Host, bytes as u64)
            .unwrap();
    }

    pub fn check(&self, bytes: usize) {
        assert_eq!(self.manager.process_used(Tier::Host), bytes as u64);
        assert_eq!(self.ledger.used(Tier::Host), bytes as u64);
    }
}

#[test]
fn reject_device_funding_and_release_partial_host_capacity() {
    let foreign = Books::new(DeviceKey::device(0));
    let error = AneExecutionProvider::default()
        .with_feedback_funding(foreign.funding)
        .err()
        .unwrap();
    assert!(error.to_string().contains("Host funding"), "{error}");
    let books = Books::new(DeviceKey::HOST);
    let ep = AneExecutionProvider::default()
        .with_feedback_funding(books.funding.clone())
        .unwrap();
    books.limit(63);
    assert!(ep.reserve_feedback(0).unwrap().is_none());
    let first = ep.reserve_feedback(32).unwrap().unwrap();
    assert!(ep.reserve_feedback(32).is_err());
    books.check(32);
    drop(first);
    books.check(0);
}

#[test]
fn preflight_counts_the_last_partial_surface_page() {
    let spec = TensorSpec::new("", &[1, 1, 1, 8224], ane::DataType::Float16).unwrap();
    let requested = spec.requested_surface_bytes();
    let reserved = spec.surface_page_bytes();
    assert!(requested < reserved);
    let mut budget = Budget {
        limit: reserved - 1,
        used: 0,
    };
    assert!(budget.charge(&spec, 1).is_err());
    assert!(budget.allocate(&spec, true).is_err());
    assert_eq!(budget.used, 0);
    budget.limit = reserved;
    budget.charge(&spec, 1).unwrap();
    assert_eq!(budget.used, reserved);
    for funded in [true, false] {
        budget.used = 0;
        let data = budget.allocate(&spec, funded).unwrap();
        assert!((requested..=reserved).contains(&data.allocation_size()));
        assert_eq!(budget.used, reserved);
    }
}

#[test]
fn feedback_checks_addressable_bytes_separately_from_page_grants() {
    let spec = TensorSpec::new("", &[1, 1, 1, 8224], ane::DataType::Float16).unwrap();
    let requested = spec.requested_surface_bytes();
    let reserved = spec.surface_page_bytes();
    let mut budget = Budget {
        limit: 2 * reserved,
        used: 0,
    };
    for funded in [true, false] {
        assert!(
            budget
                .account_surface(&spec, requested - 1, funded)
                .is_err()
        );
    }
    assert!(budget.account_surface(&spec, reserved + 1, true).is_err());
    assert_eq!(budget.used, 0);
    budget.account_surface(&spec, requested, true).unwrap();
    assert_eq!(budget.used, reserved);
    assert!(budget.account_surface(&spec, reserved + 1, false).is_err());
    assert_eq!(budget.used, reserved);
}
