//! Store events since attachment. Logical rollback cannot undo physical work.
use super::KvTelemetry;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering::Relaxed},
};

/// Independent gauges and counters for one observed pool. Sample between
/// operations for exact deltas. Copies count successful store calls even
/// when publication later fails. No bus traffic or EP scratch is inferred.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvPageTraffic {
    /// Store-reported bytes including free slots and temporary stores.
    pub store_bytes: u64,
    /// Maximum simultaneous store bytes since attachment.
    pub peak_store_bytes: u64,
    pub cow_pages: u64,
    pub cow_bytes: u64,
    pub migration_pages: u64,
    pub migration_bytes: u64,
    /// Rollback clones measured by allocation size.
    pub snapshot_pages: u64,
    pub snapshot_bytes: u64,
}

#[derive(Default, Debug)]
pub(super) struct Traffic {
    stores: AtomicU64,
    peak: AtomicU64,
    cow: Copies,
    migrations: Copies,
    snapshots: Copies,
}

#[derive(Default, Debug)]
struct Copies {
    pages: AtomicU64,
    bytes: AtomicU64,
}

impl Copies {
    fn record(&self, bytes: u64) {
        self.pages.fetch_add(1, Relaxed);
        self.bytes.fetch_add(bytes, Relaxed);
    }
    fn reset(&self) {
        self.pages.store(0, Relaxed);
        self.bytes.store(0, Relaxed);
    }
}

impl KvTelemetry {
    /// Attach one mirror per table. Reattaching starts a new traffic interval.
    pub fn page_traffic(&self) -> KvPageTraffic {
        let t = &self.traffic;
        KvPageTraffic {
            store_bytes: t.stores.load(Relaxed),
            peak_store_bytes: t.peak.load(Relaxed),
            cow_pages: t.cow.pages.load(Relaxed),
            cow_bytes: t.cow.bytes.load(Relaxed),
            migration_pages: t.migrations.pages.load(Relaxed),
            migration_bytes: t.migrations.bytes.load(Relaxed),
            snapshot_pages: t.snapshots.pages.load(Relaxed),
            snapshot_bytes: t.snapshots.bytes.load(Relaxed),
        }
    }

    pub(crate) fn start_traffic(&self, bytes: u64) {
        self.traffic.stores.store(bytes, Relaxed);
        self.traffic.peak.store(bytes, Relaxed);
        self.traffic.cow.reset();
        self.traffic.migrations.reset();
        self.traffic.snapshots.reset();
    }

    pub(crate) fn end_traffic(&self) {
        self.traffic.stores.store(0, Relaxed);
    }

    pub(crate) fn note_cow(&self, bytes: u64) {
        self.traffic.cow.record(bytes);
    }

    pub(crate) fn note_migration(&self, bytes: u64) {
        self.traffic.migrations.record(bytes);
    }

    // One table owns the only writer. Pollers only read these gauges.
    pub(crate) fn add_store(&self, bytes: u64) {
        let next = self.traffic.stores.load(Relaxed).saturating_add(bytes);
        self.traffic.stores.store(next, Relaxed);
        self.traffic.peak.fetch_max(next, Relaxed);
    }

    pub(crate) fn remove_store(&self, bytes: u64) {
        let next = self.traffic.stores.load(Relaxed).saturating_sub(bytes);
        self.traffic.stores.store(next, Relaxed);
    }

    pub(crate) fn snapshot_store(self: &Arc<Self>, bytes: u64) -> TemporaryStore {
        self.traffic.snapshots.record(bytes);
        self.temporary_store(bytes)
    }

    pub(crate) fn temporary_store(self: &Arc<Self>, bytes: u64) -> TemporaryStore {
        self.add_store(bytes);
        TemporaryStore {
            mirror: Arc::clone(self),
            bytes,
        }
    }
}

/// On abort the candidate disappears. On installation the displaced store
/// disappears instead. Its size can differ from that of the new backing.
pub(crate) struct TemporaryStore {
    mirror: Arc<KvTelemetry>,
    bytes: u64,
}

impl TemporaryStore {
    pub(crate) fn replaces(&mut self, displaced: u64) {
        self.bytes = displaced;
    }
}

impl Drop for TemporaryStore {
    fn drop(&mut self) {
        self.mirror.remove_store(self.bytes);
    }
}
