//! Ticket policy for shared workspace. The protocol counters describe only the
//! queue. Every granted entry owns exactly one lease on the physical books.
use super::*;
use crate::Tier;
use std::time::Instant;

#[derive(Clone)]
pub struct WorkspaceQueue {
    policy: HostLedger,
    books: Arc<crate::LeaseLedger>,
}

impl std::fmt::Debug for WorkspaceQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkspaceQueue").finish_non_exhaustive()
    }
}

impl WorkspaceQueue {
    pub fn new(ledger: &crate::MemoryLedger) -> Self {
        // No policy sublimit. Runtime changes apply directly at try_acquire.
        let mut policy = HostLedger::new(HostLedgerConfig::new(u64::MAX))
            .expect("empty policy with nonzero cancellation mailbox");
        let books = ledger.ledger().clone();
        Arc::get_mut(&mut policy.inner)
            .expect("unpublished queue")
            .backing = Some(books.clone());
        Self { policy, books }
    }

    pub fn request(
        &self,
        bytes: u64,
        priority: HostPriority,
    ) -> Result<Arc<WorkspaceTicket>, PressureError> {
        let ticket = self.policy.request_host_pages(HostPageRequest::pageable(
            LocalDeviceId::new(0),
            bytes,
            priority,
        ))?;
        self.changes().notify();
        Ok(Arc::new(WorkspaceTicket {
            queue: self.clone(),
            ticket: Mutex::new(Some(ticket)),
        }))
    }

    fn changes(&self) -> &crate::acquire::Changes {
        self.books.changes_for(Tier::Host)
    }
}

/// One delivery across all clones. Drop the last clone or cancel to give up an
/// unclaimed grant. No application code runs under the arbitration lock.
pub struct WorkspaceTicket {
    queue: WorkspaceQueue,
    ticket: Mutex<Option<PressureTicket>>,
}

impl WorkspaceTicket {
    pub fn cancel(&self) -> bool {
        let Some(ticket) = lock_recover(&self.ticket).take() else {
            return false;
        };
        drop(ticket);
        // The protocol mailbox is deferred. Drain even with no future submitter.
        let _ = self.queue.policy.process_cancellations();
        self.queue.changes().notify();
        true
    }

    /// Park until a capacity change, cancellation, or deadline.
    pub fn acquire(&self, deadline: Instant) -> Result<WorkspaceGrant, PressureError> {
        let changes = self.queue.changes();
        let (gate, changed) = changes.0.get_or_init(Default::default);
        loop {
            let observed = *lock_recover(gate);
            let mut slot = lock_recover(&self.ticket);
            let Some(ticket) = slot.as_mut() else {
                return Err(PressureError::InvalidHostRequest {
                    reason: "workspace ticket cancelled or consumed".into(),
                });
            };
            let policy = &self.queue.policy;
            if Instant::now() >= deadline {
                policy.time_out(ticket.request_id())?;
            } else {
                // Direct leases and common backing can return capacity without
                // entering the pressure protocol. Recheck in policy order.
                let wakes = policy.arbitrate_locked(&mut policy.inner.lock_ledger())?;
                if !wakes.is_empty() {
                    HostLedger::wake_all(wakes);
                    changes.notify();
                }
            }
            match ticket.try_claim() {
                TicketPoll::Granted(allocation) => {
                    slot.take();
                    changes.notify();
                    return Ok(WorkspaceGrant {
                        policy: policy.clone(),
                        allocation: Some(allocation),
                    });
                }
                TicketPoll::Failed(err) => {
                    slot.take();
                    changes.notify();
                    return Err(err);
                }
                TicketPoll::Cancelled => {
                    return Err(PressureError::InvalidHostRequest {
                        reason: "workspace request cancelled".into(),
                    });
                }
                TicketPoll::Pending => {}
            }
            drop(slot);
            let guard = lock_recover(gate);
            if *guard == observed {
                drop(
                    changed
                        .wait_timeout(guard, deadline.saturating_duration_since(Instant::now()))
                        .unwrap_or_else(|e| e.into_inner()),
                );
            }
        }
    }
}
impl Drop for WorkspaceTicket {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Retain through the last physical use, including pending completions.
#[must_use]
pub struct WorkspaceGrant {
    policy: HostLedger,
    allocation: Option<HostAllocation>,
}
impl Drop for WorkspaceGrant {
    fn drop(&mut self) {
        if let Some(allocation) = self.allocation.take() {
            let result = self.policy.release_host_pages(allocation);
            debug_assert!(result.is_ok());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger, MemoryRole};
    use std::time::Duration;

    fn deadline() -> Instant {
        Instant::now() + Duration::from_secs(5)
    }

    #[test]
    fn priority_grants_block_immediate_claims_and_release_on_abandonment() {
        let books = MemoryLedger::new(LeaseLedger::new(0, 10, 0));
        let queue = WorkspaceQueue::new(&books);
        let direct = || books.try_acquire(Tier::Host, 10, MemoryRole::Activation, HolderId::new(1));
        let lease = direct().unwrap();
        let low = queue.request(10, 1).unwrap();
        let high = queue.request(10, 9).unwrap();
        drop(lease);
        let grant = high.acquire(deadline()).unwrap();
        assert!(direct().is_err());
        drop(grant);
        assert_eq!(books.used(Tier::Host), 10);
        drop(low);
        assert_eq!(books.used(Tier::Host), 0);
        let expired = queue.request(10, 1).unwrap();
        assert!(matches!(
            expired.acquire(Instant::now()),
            Err(PressureError::HostPressureTimeout { .. })
        ));
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn priority_wait_observes_external_release_and_cancel_race() {
        let books = MemoryLedger::new(LeaseLedger::new(0, 10, 0));
        let queue = WorkspaceQueue::new(&books);
        for cancel in [false, true] {
            let lease = books
                .try_acquire(Tier::Host, 10, MemoryRole::Activation, HolderId::new(1))
                .unwrap();
            let ticket = queue.request(10, 1).unwrap();
            let worker = ticket.clone();
            let waiter = std::thread::spawn(move || worker.acquire(deadline()));
            drop(lease);
            let cancelled = cancel && ticket.cancel();
            let result = waiter.join().unwrap();
            assert_eq!(result.is_ok(), !cancelled);
            drop(result);
            assert_eq!(books.used(Tier::Host), 0);
        }
    }
}
