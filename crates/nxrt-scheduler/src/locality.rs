//! Best-effort locality for repeated graph calls within a loaded model.
//! A lease is never a correctness lock. Slow or blocked peers must not
//! prevent another worker from making progress.
use std::collections::HashSet;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct LoopLocality {
    active: Mutex<HashSet<String>>,
    changed: Condvar,
}

#[must_use]
pub struct LoopLease<'a> {
    owner: &'a LoopLocality,
    group: &'a str,
}

impl LoopLocality {
    /// Prefer running the entire loop together, bounded by a short wait.
    /// Cancellation polling happens outside the scheduler mutex.
    pub fn enter<'a, E>(
        &'a self,
        group: &'a str,
        poll: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<LoopLease<'a>>, E> {
        self.acquire(group, Duration::from_secs(3), poll)
    }

    fn acquire<'a, E>(
        &'a self,
        group: &'a str,
        budget: Duration,
        mut poll: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<LoopLease<'a>>, E> {
        let start = Instant::now();
        loop {
            let Ok(mut active) = self.active.lock() else {
                return Ok(None);
            };
            if !active.contains(group) {
                active.insert(group.to_owned());
                return Ok(Some(LoopLease { owner: self, group }));
            }
            let remaining = budget.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Ok(None);
            }
            let wait = remaining.min(Duration::from_millis(10));
            drop(self.changed.wait_timeout(active, wait));
            poll()?;
        }
    }
}

impl Drop for LoopLease<'_> {
    fn drop(&mut self) {
        if let Ok(mut active) = self.owner.active.lock() {
            active.remove(self.group);
        }
        self.owner.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_groups_progress_and_timeouts_do_not_release_the_owner() {
        let groups = LoopLocality::default();
        let attempt = |name| {
            groups
                .acquire(name, Duration::ZERO, || Ok::<_, ()>(()))
                .unwrap()
        };
        let owner = attempt("a").unwrap();
        assert!(attempt("b").is_some());
        assert!(attempt("a").is_none());
        assert!(matches!(groups.enter("a", || Err("stop")), Err("stop")));
        assert!(attempt("a").is_none());
        drop(owner);
        assert!(attempt("a").is_some());
    }

    #[test]
    fn waiting_worker_can_claim_after_release() {
        let groups = LoopLocality::default();
        let lease = groups.enter("a", || Ok::<_, ()>(())).unwrap().unwrap();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                groups
                    .enter("a", || {
                        let _ = tx.try_send(());
                        Ok::<_, ()>(())
                    })
                    .unwrap()
                    .is_some()
            });
            rx.recv_timeout(Duration::from_secs(2)).unwrap();
            drop(lease);
            assert!(waiter.join().unwrap());
        });
    }
}
