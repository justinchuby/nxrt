//! Best-effort locality for repeated graph calls within a loaded model.
//! A lease is never a correctness lock. Slow or blocked peers must not
//! prevent another worker from making progress.
use std::collections::{HashMap, HashSet};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LoopPriority {
    Regular,
    FirstWindow,
}

#[derive(Default)]
struct State {
    active: HashSet<String>,
    first_waiting: HashMap<String, usize>,
}

#[derive(Default)]
pub struct LoopLocality {
    state: Mutex<State>,
    changed: Condvar,
}

#[must_use]
pub struct LoopLease<'a> {
    owner: &'a LoopLocality,
    group: &'a str,
    can_yield: bool,
}

// Register only contended first windows. An error, timeout or unwind must
// withdraw the request before another ordinary loop can claim the group.
struct FirstWaiter<'a>(&'a LoopLocality, &'a str);

impl Drop for FirstWaiter<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.0.state.lock()
            && let Some(count) = state.first_waiting.get_mut(self.1)
        {
            *count -= 1;
            if *count == 0 {
                state.first_waiting.remove(self.1);
            }
        }
        self.0.changed.notify_all();
    }
}

impl<'a> LoopLease<'a> {
    /// Call between completed iterations. A regular loop may give up its
    /// turn once, then resume without interrupting the first window.
    pub fn between_iterations<E>(
        self,
        poll: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<Self>, E> {
        if !self.can_yield
            || !self
                .owner
                .state
                .lock()
                .is_ok_and(|s| s.first_waiting.contains_key(self.group))
        {
            return Ok(Some(self));
        }
        let (owner, group) = (self.owner, self.group);
        drop(self);
        let mut resumed = owner.enter(group, LoopPriority::Regular, poll)?;
        if let Some(lease) = &mut resumed {
            lease.can_yield = false;
        }
        Ok(resumed)
    }
}

impl LoopLocality {
    /// Prefer running the entire loop together, bounded by a short wait.
    /// Cancellation polling happens outside the scheduler mutex.
    pub fn enter<'a, E>(
        &'a self,
        group: &'a str,
        priority: LoopPriority,
        poll: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<LoopLease<'a>>, E> {
        self.acquire(group, priority, Duration::from_secs(3), poll)
    }

    fn acquire<'a, E>(
        &'a self,
        group: &'a str,
        priority: LoopPriority,
        budget: Duration,
        mut poll: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<LoopLease<'a>>, E> {
        let start = Instant::now();
        let mut waiting = None;
        loop {
            let Ok(mut state) = self.state.lock() else {
                return Ok(None);
            };
            let first = priority == LoopPriority::FirstWindow;
            if !state.active.contains(group) && (first || !state.first_waiting.contains_key(group))
            {
                state.active.insert(group.to_owned());
                return Ok(Some(LoopLease {
                    owner: self,
                    group,
                    can_yield: !first,
                }));
            }
            if first && waiting.is_none() {
                *state.first_waiting.entry(group.to_owned()).or_default() += 1;
                waiting = Some(FirstWaiter(self, group));
            }
            let remaining = budget.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Ok(None);
            }
            let wait = remaining.min(Duration::from_millis(10));
            drop(self.changed.wait_timeout(state, wait));
            poll()?;
        }
    }
}

impl Drop for LoopLease<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.owner.state.lock() {
            state.active.remove(self.group);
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
                .acquire(name, LoopPriority::Regular, Duration::ZERO, || {
                    Ok::<_, ()>(())
                })
                .unwrap()
        };
        let owner = attempt("a").unwrap();
        assert!(attempt("b").is_some());
        assert!(attempt("a").is_none());
        assert!(matches!(
            groups.enter("a", LoopPriority::Regular, || Err("stop")),
            Err("stop")
        ));
        assert!(attempt("a").is_none());
        drop(owner);
        assert!(attempt("a").is_some());
    }

    #[test]
    fn waiting_worker_can_claim_after_release() {
        let groups = LoopLocality::default();
        let lease = groups
            .enter("a", LoopPriority::Regular, || Ok::<_, ()>(()))
            .unwrap()
            .unwrap();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                groups
                    .enter("a", LoopPriority::Regular, || {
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

    #[test]
    fn first_window_gets_one_turn_at_an_iteration_boundary() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let groups = LoopLocality::default();
        let ready = || Ok::<_, ()>(());
        let lease = groups
            .enter("a", LoopPriority::Regular, ready)
            .unwrap()
            .unwrap();
        let entered = AtomicBool::new(false);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let first = groups
                    .enter("a", LoopPriority::FirstWindow, || {
                        let _ = tx.try_send(());
                        ready()
                    })
                    .unwrap()
                    .unwrap();
                assert!(!first.can_yield);
                entered.store(true, Ordering::Release);
            });
            rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(!entered.load(Ordering::Acquire));
            let resumed = lease.between_iterations(ready).unwrap().unwrap();
            assert!(entered.load(Ordering::Acquire));
            assert!(!resumed.can_yield);
        });
        assert!(groups.state.lock().unwrap().first_waiting.is_empty());
    }

    #[test]
    fn abandoned_first_windows_leave_no_priority_claim() {
        let groups = LoopLocality::default();
        let ready = || Ok::<_, ()>(());
        let owner = groups
            .enter("a", LoopPriority::Regular, ready)
            .unwrap()
            .unwrap();
        assert!(matches!(
            groups.enter("a", LoopPriority::FirstWindow, || Err("stop")),
            Err("stop")
        ));
        assert!(
            groups
                .acquire("a", LoopPriority::FirstWindow, Duration::ZERO, ready)
                .unwrap()
                .is_none()
        );
        assert!(groups.state.lock().unwrap().first_waiting.is_empty());
        assert!(owner.between_iterations(ready).unwrap().unwrap().can_yield);
    }
}
