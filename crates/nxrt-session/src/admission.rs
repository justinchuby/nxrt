//! Optional host grant for synchronous calls across independent sessions.
//! The host chooses a limit. Reductions never reclaim a live caller's resources.
use std::sync::{Arc, Mutex, MutexGuard};

/// Point-in-time counts. Zero active calls does not imply zero resident resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConcurrencySnapshot {
    pub limit: u32,
    pub active: u32,
}

/// Shared by explicit opt-in only. ConcurrencyLimiter never queues work or waits for a
/// running model. Hosts can close admission before observing the drain count.
#[derive(Clone, Debug)]
pub struct ConcurrencyLimiter(Arc<Mutex<ConcurrencySnapshot>>);

impl ConcurrencyLimiter {
    pub fn new(limit: u32) -> Self {
        Self(Arc::new(Mutex::new(ConcurrencySnapshot {
            limit,
            active: 0,
        })))
    }

    fn counts(&self) -> MutexGuard<'_, ConcurrencySnapshot> {
        // No external code or fallible work executes under this lock.
        self.0.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    pub fn snapshot(&self) -> ConcurrencySnapshot {
        *self.counts()
    }

    /// Zero pauses new admissions. Already admitted calls may finish.
    pub fn set_limit(&self, limit: u32) {
        self.counts().limit = limit;
    }

    /// Hold the permit until synchronous completion, including error paths.
    pub fn try_enter(&self) -> Result<CallPermit<'_>, ConcurrencySnapshot> {
        let mut counts = self.counts();
        if counts.active >= counts.limit {
            return Err(*counts);
        }
        counts.active += 1;
        Ok(CallPermit(self))
    }
}

#[must_use = "retain the permit through completion"]
pub struct CallPermit<'a>(&'a ConcurrencyLimiter);

impl Drop for CallPermit<'_> {
    fn drop(&mut self) {
        self.0.counts().active -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reducing_shared_grants_does_not_invalidate_admitted_calls() {
        let host = ConcurrencyLimiter::new(2);
        let sibling = host.clone();
        let first = host.try_enter().unwrap();
        let second = sibling.try_enter().unwrap();
        assert!(host.try_enter().is_err());
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    sibling.set_limit(0);
                    assert_eq!(
                        sibling.snapshot(),
                        ConcurrencySnapshot {
                            limit: 0,
                            active: 2
                        }
                    );
                })
                .join()
                .unwrap();
        });
        drop(first);
        host.set_limit(1);
        assert!(sibling.try_enter().is_err());
        drop(second);
        assert_eq!(host.snapshot().active, 0);
        for _ in 0..100 {
            sibling.set_limit(0);
            assert!(host.try_enter().is_err());
            host.set_limit(1);
            let _permit = sibling.try_enter().unwrap();
            assert_eq!(host.snapshot().active, 1);
        }
        assert_eq!(host.snapshot().active, 0);
    }
}
