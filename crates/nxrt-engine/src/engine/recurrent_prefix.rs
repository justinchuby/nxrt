//! Idle checkpoints are reclaimable by any claim against the same Host
//! authority. The decoder and mutable session state stay on the owner thread.
use super::*;
use nxrt_kv::PrefixCache;
use nxrt_memory_api::{MemoryError, Tier};
use nxrt_memory_governor::{MemoryAuthority, PressureRegistration, PressureResponder};
use std::sync::Mutex;

pub(crate) struct NativePrefixSnapshot {
    pub(crate) snapshot: crate::native_decode::NativePastSnapshot,
    pub(super) loaded_identity: Option<[u8; 32]>,
    pub(crate) origin: Arc<()>,
    key_lease: nxrt_memory_governor::MemoryLease,
}

impl NativePrefixSnapshot {
    /// Frame the scope, loaded artifact and conditioning before the borrowed
    /// tokens. Each optional 32-byte identity has a separate presence word.
    /// The physical origin still guards reuse when file identity is disabled.
    pub(super) fn key_header<'a>(
        native: &crate::native_decode::NativeDecodeSession,
        scope: Option<crate::PrefixCacheScope>,
        words: &'a mut [TokenId; 3 * (1 + 8)],
    ) -> &'a [TokenId] {
        let conditioning = native.conditioning_identity();
        let mut len = 0;
        for identity in [
            scope.as_ref().map(crate::PrefixCacheScope::as_bytes),
            native.state_identity.as_ref(),
            conditioning.as_ref().map(|identity| identity.bytes()),
        ] {
            words[len] = u32::from(identity.is_some());
            len += 1;
            if let Some(bytes) = identity {
                for &word in bytes.as_chunks::<4>().0 {
                    words[len] = u32::from_le_bytes(word);
                    len += 1;
                }
            }
        }
        &words[..len]
    }

    pub(super) fn capture(
        native: &mut crate::native_decode::NativeDecodeSession,
        memory: &dyn MemoryAuthority,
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
pub(crate) struct RecurrentPrefixes {
    index: Option<(Arc<IdlePrefixes>, PressureRegistration)>,
    // Eviction can only lower the actual maximum. A stale upper bound
    // costs a lookup but never authorizes reuse.
    max_published: usize,
}

impl RecurrentPrefixes {
    pub(crate) fn may_improve(&self, live: usize) -> bool {
        self.max_published > live
    }

    #[cfg(test)]
    pub(super) fn lookup(&self, key: &[TokenId]) -> Option<(usize, Arc<NativePrefixSnapshot>)> {
        self.lookup_parts(&[], key)
    }

    pub(super) fn lookup_parts(
        &self,
        header: &[TokenId],
        tokens: &[TokenId],
    ) -> Option<(usize, Arc<NativePrefixSnapshot>)> {
        let (idle, _) = self.index.as_ref()?;
        // Return a pin and drop the guard before restoring or claiming memory.
        idle.0.lock().ok()?.lookup_snapshot_parts(header, tokens)
    }

    pub(super) fn insert(
        &mut self,
        memory: &dyn MemoryAuthority,
        key: &[TokenId],
        snapshot: Arc<NativePrefixSnapshot>,
    ) -> anyhow::Result<()> {
        let (idle, _) = match &self.index {
            Some(pair) => pair,
            None => {
                let registry = memory.pressure_registry(Tier::Host)
                    .context("Host pressure registry unavailable, skip retaining optional recurrent checkpoints")?;
                registry.validate(memory.authority_id(Tier::Host), Tier::Host)?;
                let idle = Arc::new(IdlePrefixes::default());
                let responder: Arc<dyn PressureResponder> = idle.clone();
                let registration = registry.register(&responder)?;
                self.index.insert((idle, registration))
            }
        };
        let rows = snapshot.snapshot.len();
        idle.0
            .lock()
            .map_err(|_| {
                anyhow::anyhow!(
                    "recurrent prefix index poisoned, reload the model to resume checkpoint reuse"
                )
            })?
            .insert_snapshot(key, snapshot);
        self.max_published = self.max_published.max(rows);
        Ok(())
    }
}

pub(crate) enum PrefixCapture {
    Recurrent(Vec<TokenId>),
    Tiered {
        store: Arc<nxrt_kv::TieredPrefixStore>,
        scope: Option<crate::PrefixCacheScope>,
        hash: nxrt_kv::PrefixBlockHash,
        sidecar: Option<String>,
    },
}

impl PrefixCapture {
    pub(crate) fn stage(
        self,
        native: &mut crate::native_decode::NativeDecodeSession,
        memory: &dyn MemoryAuthority,
    ) -> Option<PendingNativePrefix> {
        match self {
            Self::Recurrent(key) => match NativePrefixSnapshot::capture(native, memory, &key) {
                Ok(snapshot) => Some(PendingNativePrefix::Recurrent(key, Arc::new(snapshot))),
                Err(error) => {
                    tracing::debug!(%error, "skipping optional recurrent prefix capture");
                    None
                }
            },
            Self::Tiered {
                store,
                scope,
                hash,
                sidecar,
            } => crate::native_decode::StagedPrefixBlock::capture(
                native,
                store,
                scope,
                hash,
                sidecar.as_deref(),
                memory,
            )
            .map(|block| PendingNativePrefix::Tiered(Box::new(block))),
        }
    }
}

/// A turn may prepare one reusable boundary. Keep it private through
/// generation, including priority suspension. Dropping the turn discards
/// the candidate without changing cache visibility or queuing disk I/O.
pub(crate) enum PendingNativePrefix {
    Recurrent(Vec<TokenId>, Arc<NativePrefixSnapshot>),
    Tiered(Box<crate::native_decode::StagedPrefixBlock>),
}

impl PendingNativePrefix {
    pub(super) fn publish(self, engine: &mut Engine) {
        self.publish_to(
            &mut engine.prefix_cache,
            &mut engine.native_recurrent_prefix_stats,
            engine.governor.memory(),
        )
    }

    pub(crate) fn publish_to(
        self,
        cache: &mut RecurrentPrefixes,
        stats: &mut RecurrentPrefixCacheStats,
        memory: &dyn MemoryAuthority,
    ) {
        match self {
            Self::Recurrent(key, snapshot) => match cache.insert(memory, &key, snapshot) {
                Ok(()) => stats.stores += 1,
                Err(error) => {
                    tracing::warn!(%error, "skipping optional recurrent checkpoint publication")
                }
            },
            Self::Tiered(entry) => entry.publish(),
        }
    }
}

#[derive(Default)]
pub(crate) struct RecurrentPlan {
    pub(crate) hit: Option<Arc<NativePrefixSnapshot>>,
    pub(crate) capture: Option<PrefixCapture>,
}

impl RecurrentPrefixes {
    /// Search only the caller's eligible tokens. A hit must cover the full
    /// identity header and an exact cut, never a slice of recurrent state.
    pub(crate) fn plan(
        &self,
        native: &crate::native_decode::NativeDecodeSession,
        scope: Option<crate::PrefixCacheScope>,
        tokens: &[TokenId],
        capture: bool,
        stats: &mut RecurrentPrefixCacheStats,
    ) -> anyhow::Result<RecurrentPlan> {
        let mut words = Default::default();
        let header = NativePrefixSnapshot::key_header(native, scope, &mut words);
        stats.lookups += 1;
        let mut plan = RecurrentPlan::default();
        let mut saved = 0;
        if let Some((matched, snapshot)) = self.lookup_parts(header, tokens) {
            saved = snapshot.snapshot.len();
            anyhow::ensure!(
                (1..=tokens.len()).contains(&saved)
                    && matched == header.len() + saved
                    && snapshot.loaded_identity == native.state_identity
                    && snapshot.snapshot.conditioning_identity() == native.conditioning_identity(),
                "Native semantic prefix snapshot differs in length, loaded artifact or conditioning source; discard the cache before retrying"
            );
            plan.hit = Some(snapshot);
        }
        if capture && saved < tokens.len() {
            plan.capture = Some(PrefixCapture::Recurrent([header, tokens].concat()));
        }
        Ok(plan)
    }
}
