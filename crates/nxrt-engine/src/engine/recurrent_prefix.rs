//! Idle checkpoints are reclaimable by any claim against the same Host
//! authority. The decoder and mutable session state stay on the owner thread.
use super::*;
use nxrt_kv::PrefixCache;
use nxrt_memory_api::{MemoryError, Tier};
use nxrt_memory_governor::{MemoryGovernor, PressureRegistration, PressureResponder};
use std::sync::Mutex;

pub(super) struct NativePrefixSnapshot {
    pub(super) snapshot: crate::native_decode::NativePastSnapshot,
    pub(super) loaded_identity: Option<[u8; 32]>,
    pub(super) origin: Arc<()>,
    key_lease: nxrt_memory_governor::MemoryLease,
}

impl NativePrefixSnapshot {
    pub(super) fn capture(
        native: &mut crate::native_decode::NativeDecodeSession,
        memory: &dyn MemoryGovernor,
        key: &[TokenId],
    ) -> anyhow::Result<Self> {
        // Admit the full key even for shared radix edges. Split the grant so
        // evicting a restored cut cannot refund a live decoder's payload.
        let purpose = crate::native_decode::NativeSnapshotPurpose::Retained;
        let payload = native.snapshot_reservation_for(purpose)?;
        let bytes = payload
            .checked_add(u64::try_from(std::mem::size_of_val(key))?)
            .context("Native prefix key and snapshot exceed the Host byte limit, shorten the semantic prefix")?;
        let mut key_lease = memory.reserve(
            Tier::Host,
            bytes,
            Holder::RecurrentPrefixSnapshot.role(),
            Holder::RecurrentPrefixSnapshot.id(),
        )?;
        let mut snapshot = native.snapshot_past_with_purpose(purpose)?;
        snapshot.retain_snapshot_lease(key_lease.split_off(payload)?);
        Ok(Self {
            snapshot,
            loaded_identity: native.state_identity,
            origin: Arc::clone(native.physical_output_origin()),
            key_lease,
        })
    }

    pub(super) fn reclaimable_bytes(&self) -> u64 {
        self.key_lease.bytes() + self.snapshot.exclusive_snapshot_quota()
    }
}

#[derive(Default)]
struct IdlePrefixes(Mutex<PrefixCache>);

impl PressureResponder for IdlePrefixes {
    fn on_pressure(&self, tier: Tier, want: u64) -> Result<u64, MemoryError> {
        // Pressure can arrive from a different worker or reenter from an
        // allocation. Never wait for the index or acquire a decoder lock.
        if tier != Tier::Host || want == 0 {
            return Ok(0);
        }
        let Ok(mut index) = self.0.try_lock() else {
            return Ok(0);
        };
        Ok(index.reclaim_idle_snapshots(want, NativePrefixSnapshot::reclaimable_bytes))
    }
}

/// Allocate the radix tree and enroll it only on first publication. The
/// registry retains a weak reference and never keeps the engine alive.
#[derive(Default)]
pub(crate) struct RecurrentPrefixes(Option<(Arc<IdlePrefixes>, PressureRegistration)>);

impl RecurrentPrefixes {
    pub(super) fn lookup(&self, key: &[TokenId]) -> Option<(usize, Arc<NativePrefixSnapshot>)> {
        let (idle, _) = self.0.as_ref()?;
        // Return a pin and drop the guard before restoring or claiming memory.
        idle.0.lock().ok()?.lookup_snapshot(key)
    }

    pub(super) fn insert(
        &mut self,
        memory: &dyn MemoryGovernor,
        key: &[TokenId],
        snapshot: Arc<NativePrefixSnapshot>,
    ) -> anyhow::Result<()> {
        let (idle, _) = match &self.0 {
            Some(pair) => pair,
            None => {
                let registry = memory.pressure_registry(Tier::Host)
                    .context("Host pressure registry unavailable, skip retaining optional recurrent checkpoints")?;
                registry.validate(memory.authority_id(Tier::Host), Tier::Host)?;
                let idle = Arc::new(IdlePrefixes::default());
                let responder: Arc<dyn PressureResponder> = idle.clone();
                let registration = registry.register(&responder)?;
                self.0.insert((idle, registration))
            }
        };
        idle.0
            .lock()
            .map_err(|_| {
                anyhow::anyhow!(
                    "recurrent prefix index poisoned, reload the model to resume checkpoint reuse"
                )
            })?
            .insert_snapshot(key, snapshot);
        Ok(())
    }
}
