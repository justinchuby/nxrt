//! Waiting is opt-in. Allocator callbacks use try_acquire and never join a queue.
use super::*;
use std::sync::{Condvar, OnceLock};
use std::time::Instant;

#[derive(Debug, Default)]
pub(super) struct Changes(pub(super) OnceLock<(Mutex<u64>, Condvar)>);

impl Changes {
    pub(super) fn notify(&self) {
        if let Some((gate, changed)) = self.0.get() {
            // Pair the final capacity check with entry into the wait.
            let mut epoch = gate.lock().unwrap_or_else(|e| e.into_inner());
            *epoch = epoch.wrapping_add(1);
            changed.notify_all();
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AcquireError {
    #[error("memory request cancelled, submit a fresh request to retry")]
    Cancelled,
    #[error(
        "timed out waiting for {bytes} bytes on {tier:?}, release capacity or extend the deadline"
    )]
    Timeout { tier: Tier, bytes: u64 },
    #[error(transparent)]
    Refused(#[from] MemoryError),
}

/// One request, bound to the same books as the immediate allocator path.
/// Cancellation and publication race through one compare-exchange.
#[derive(Debug)]
pub struct MemoryRequest {
    ledger: Arc<LeaseLedger>,
    tier: Tier,
    bytes: u64,
    role: MemoryRole,
    holder: HolderId,
    resolved: std::sync::atomic::AtomicBool,
}

impl MemoryLedger {
    /// Immediate claim without invoking reclaim policy.
    pub fn try_acquire(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.ledger.try_acquire(tier, bytes, role, holder)
    }

    pub fn request(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Arc<MemoryRequest> {
        Arc::new(MemoryRequest {
            ledger: self.ledger.clone(),
            tier,
            bytes,
            role,
            holder,
            resolved: false.into(),
        })
    }
}

impl LeaseLedger {
    pub(super) fn try_acquire(
        self: &Arc<Self>,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.try_claim_raw(tier, bytes, role)?;
        Ok(MemoryLease::new(tier, bytes, role, holder, self.clone()))
    }
}

impl MemoryRequest {
    /// Returns true only if this call prevented delivery.
    pub fn cancel(&self) -> bool {
        if self.resolved.swap(true, Ordering::AcqRel) {
            return false;
        }
        self.ledger.changes_for(self.tier).notify();
        true
    }

    /// Block a caller-owned worker, never a runtime or allocator callback.
    pub fn acquire(&self, deadline: Instant) -> Result<MemoryLease, AcquireError> {
        let (gate, changed) = self
            .ledger
            .changes_for(self.tier)
            .0
            .get_or_init(Default::default);
        let result = loop {
            if self.resolved.load(Ordering::Acquire) {
                return Err(AcquireError::Cancelled);
            }
            if Instant::now() >= deadline {
                break Err(AcquireError::Timeout {
                    tier: self.tier,
                    bytes: self.bytes,
                });
            }
            // Observe changes across the claim, including partial returns,
            // shared pool changes and a zero-byte request during overage.
            let observed = *gate.lock().unwrap_or_else(|e| e.into_inner());
            match self
                .ledger
                .try_acquire(self.tier, self.bytes, self.role, self.holder)
            {
                Ok(lease) => break Ok(lease),
                Err(MemoryError::TierExhausted { .. }) => {}
                Err(e) => break Err(e.into()),
            }
            // Do not take a claim gate while holding the notification lock.
            let guard = gate.lock().unwrap_or_else(|e| e.into_inner());
            if self.resolved.load(Ordering::Acquire) {
                return Err(AcquireError::Cancelled);
            }
            if *guard != observed {
                continue;
            }
            drop(
                changed
                    .wait_timeout(guard, deadline.saturating_duration_since(Instant::now()))
                    .unwrap_or_else(|e| e.into_inner()),
            );
        };
        if self.resolved.swap(true, Ordering::AcqRel) {
            return Err(AcquireError::Cancelled);
        }
        self.ledger.changes_for(self.tier).notify();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{thread, time::Duration};
    #[test]
    fn concurrent_grants_children_limit_change_and_retry() {
        const M: u64 = 1 << 20;
        let ledger = MemoryLedger::new(LeaseLedger::new(0, 600 * M, 0));
        let claim =
            || ledger.try_acquire(Tier::Host, 400 * M, MemoryRole::Weights, HolderId::new(1));
        let mut first = thread::scope(|s| {
            let other = s.spawn(claim);
            let here = claim();
            let there = other.join().unwrap();
            assert_ne!(here.is_ok(), there.is_ok());
            here.or(there).unwrap()
        });
        let child = first.split_off(200 * M).unwrap();
        ledger.ledger().set_limit(Tier::Host, 100 * M);
        assert_eq!(ledger.oversubscribed_bytes(Tier::Host), 300 * M);
        drop(first);
        assert!(claim().is_err());
        ledger.ledger().set_limit(Tier::Host, 500 * M);
        let ticket = ledger.request(Tier::Host, 400 * M, MemoryRole::Weights, HolderId::new(2));
        let granted = thread::scope(|s| {
            let waiter = s.spawn(|| ticket.acquire(Instant::now() + Duration::from_secs(3)));
            drop(child);
            waiter.join().unwrap().unwrap()
        });
        assert!(!ticket.cancel());
        assert_eq!(ledger.used(Tier::Host), 400 * M);
        drop(granted);
        assert_eq!(ledger.available(Tier::Host), 500 * M);
    }

    #[test]
    fn timeout_and_cancellation_race_return_exactly_once() {
        let ledger = MemoryLedger::new(LeaseLedger::new(0, 1, 0));
        let request = || ledger.request(Tier::Host, 1, MemoryRole::Activation, HolderId::new(1));
        for _ in 0..32 {
            let held = ledger
                .try_acquire(Tier::Host, 1, MemoryRole::Activation, HolderId::new(2))
                .unwrap();
            assert!(matches!(
                request().acquire(Instant::now() + Duration::from_millis(1)),
                Err(AcquireError::Timeout { .. })
            ));
            let ticket = request();
            thread::scope(|s| {
                let waiter = s.spawn(|| ticket.acquire(Instant::now() + Duration::from_secs(3)));
                drop(held);
                let cancelled = ticket.cancel();
                let result = waiter.join().unwrap();
                assert!(matches!(
                    (cancelled, result),
                    (true, Err(AcquireError::Cancelled)) | (false, Ok(_))
                ));
            });
            assert_eq!(ledger.used(Tier::Host), 0);
        }
    }
}
