//! Optional in-process publication of one immutable bundle per lineage.
//!
//! Put coupled results in one T. T must own its backing and grants, and must
//! not expose mutation of published data through shared references. The caller
//! validates semantics and completes device work before publication. A queue
//! must retain its pins, candidate and ticket through the last use, including
//! after logical cancellation. This module never waits for a device.
//!
//! No payload, user callback or provider destructor runs under the head lock.
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum StateConflict {
    #[error("the state belongs to another lineage or generation, bind a version from this handle")]
    Foreign,
    #[error(
        "the selected snapshot belongs to another branch, use a committed pin from this fork point’s direct child"
    )]
    WrongBranch,
    #[error(
        "expected state epoch {expected}, found {actual}, reread the committed bundle before retrying"
    )]
    Stale { expected: u64, actual: u64 },
    #[error("another writer reserved this state, wait for its outcome before retrying")]
    Busy,
    #[error(
        "batch members {first} and {second} target the same state, combine their writes or fork an independent lineage"
    )]
    DuplicateWriter { first: usize, second: usize },
    #[error("the write was cancelled, discard the candidate and acquire a fresh ticket")]
    Cancelled,
    #[error("the lineage was revoked, bind a new handle")]
    Revoked,
    #[error("state epoch exhausted, create a fresh lineage")]
    Exhausted,
    #[error("the source representation changed, restart the transfer from a fresh pin")]
    Replaced,
    #[error("replica differs from the pinned bundle, discard the transfer")]
    Inexact,
}

/// A cheap expected-version token. Holds neither payload nor write rights.
/// The allocation is unique for the lifetime of every token, even if an
/// external slot is recycled. Numeric epochs alone never establish identity.
#[derive(Clone, Debug)]
pub struct StateVersion {
    lineage: Arc<()>,
    epoch: u64,
}

impl PartialEq for StateVersion {
    fn eq(&self, other: &Self) -> bool {
        self.epoch == other.epoch && Arc::ptr_eq(&self.lineage, &other.lineage)
    }
}
impl Eq for StateVersion {}

impl StateVersion {
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub(super) fn check(&self, actual: &Self) -> Result<(), StateConflict> {
        if !Arc::ptr_eq(&self.lineage, &actual.lineage) {
            return Err(StateConflict::Foreign);
        }
        if self.epoch != actual.epoch {
            return Err(StateConflict::Stale {
                expected: self.epoch,
                actual: actual.epoch,
            });
        }
        Ok(())
    }
}

/// Proof of one direct fork. Retains only lineage identities and the
/// parent epoch. It cannot keep old payloads or coordinators alive.
#[derive(Clone, Debug)]
pub struct ForkPoint {
    parent: StateVersion,
    child: Arc<()>,
}

impl ForkPoint {
    /// Reserve this exact parent version when the winner is known.
    pub fn parent(&self) -> &StateVersion {
        &self.parent
    }
}

/// An explicit, repeatable read, including after reset or executor destruction.
pub struct VersionPin<T> {
    version: StateVersion,
    value: Arc<T>,
}

impl<T> Clone for VersionPin<T> {
    fn clone(&self) -> Self {
        Self {
            version: self.version.clone(),
            value: self.value.clone(),
        }
    }
}

impl<T> VersionPin<T> {
    pub fn version(&self) -> &StateVersion {
        &self.version
    }

    pub fn get(&self) -> &T {
        &self.value
    }

    /// Only for adapters that completed a lossless conversion of this
    /// exact pin. A replica grants read access, never a second writer.
    pub(super) fn verified_replica<U>(&self, value: impl Into<Arc<U>>) -> VersionPin<U> {
        VersionPin {
            version: self.version.clone(),
            value: value.into(),
        }
    }

    fn check_representation(&self, current: &Self) -> Result<(), StateConflict> {
        self.version.check(&current.version)?;
        if !Arc::ptr_eq(&self.value, &current.value) {
            return Err(StateConflict::Replaced);
        }
        Ok(())
    }

    /// Reclaim a retired bundle only after every other owner (including
    /// committed heads, forks and in-flight tickets) has released it.
    /// Storage-specific read leases may still prevent allocation reuse.
    pub fn try_into_value(self) -> Result<T, Self> {
        Arc::try_unwrap(self.value).map_err(|value| Self {
            version: self.version,
            value,
        })
    }

    /// Start an independent lineage at epoch zero without copying the payload.
    pub fn fork(&self) -> StateHandle<T> {
        StateHandle::from_shared(self.value.clone(), Arc::new(()))
    }

    /// Like [Self::fork], with the option to publish a complete child
    /// snapshot back to this exact parent version via [WriteTicket::promote].
    pub fn fork_for_promotion(&self) -> (StateHandle<T>, ForkPoint) {
        let point = ForkPoint {
            parent: self.version.clone(),
            child: Arc::new(()),
        };
        let child = StateHandle::from_shared(self.value.clone(), point.child.clone());
        (child, point)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WriteOutcome {
    Aborted,
    Published(StateVersion),
}

// Only the owner thread needs access to the payload. Cancellation, drop,
// revocation and commit all compete for this one terminal decision.
type Attempt = Arc<OnceLock<WriteOutcome>>;

/// Read-only completion of exactly one reservation. Holds no head, payload,
/// device fence or cancellation authority. Safe to pass off the owner thread
/// even when the state itself is thread-affine.
#[derive(Clone, Debug)]
pub struct WriteReceipt(Attempt);

impl WriteReceipt {
    /// None while unresolved. A successful outcome identifies the original
    /// commit even if another writer has already replaced the current head.
    pub fn outcome(&self) -> Option<&WriteOutcome> {
        self.0.get()
    }
}

struct Head<T> {
    current: Option<VersionPin<T>>,
    writer: Option<Attempt>,
}

impl<T> Head<T> {
    fn current(&self) -> Result<&VersionPin<T>, StateConflict> {
        self.current.as_ref().ok_or(StateConflict::Revoked)
    }

    // Cancellation can resolve the attempt without touching a thread-local
    // head. The next reservation replaces the resolved marker in place.
    fn active_writer(&self) -> Option<&Attempt> {
        self.writer.as_ref().filter(|a| a.get().is_none())
    }

    fn check_transfer(&self, source: &VersionPin<T>) -> Result<(), StateConflict> {
        source.check_representation(self.current()?)?;
        if self.active_writer().is_some() {
            return Err(StateConflict::Busy);
        }
        Ok(())
    }

    fn abort(&mut self) {
        if let Some(attempt) = self.writer.take() {
            attempt.get_or_init(|| WriteOutcome::Aborted);
        }
    }
}

fn lock<T>(head: &Mutex<Head<T>>) -> MutexGuard<'_, Head<T>> {
    head.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Cloning a handle follows the same latest head. Use a pin for a snapshot.
pub struct StateHandle<T>(Arc<Mutex<Head<T>>>);

impl<T> Clone for StateHandle<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> StateHandle<T> {
    pub fn new(initial: T) -> Self {
        Self::from_shared(Arc::new(initial), Arc::new(()))
    }

    fn from_shared(value: Arc<T>, lineage: Arc<()>) -> Self {
        Self::from_pin(VersionPin {
            value,
            version: StateVersion { lineage, epoch: 0 },
        })
    }

    fn from_pin(pin: VersionPin<T>) -> Self {
        Self(Arc::new(Mutex::new(Head {
            current: Some(pin),
            writer: None,
        })))
    }

    /// Remember a version across a wait without pinning its storage.
    pub fn version(&self) -> Result<StateVersion, StateConflict> {
        Ok(lock(&self.0).current()?.version.clone())
    }

    pub fn pin(&self) -> Result<VersionPin<T>, StateConflict> {
        Ok(lock(&self.0).current()?.clone())
    }

    /// Reserve before doing work. Dropping the returned ticket aborts it.
    pub fn reserve(&self, expected: &StateVersion) -> Result<WriteTicket<T>, StateConflict> {
        let mut head = lock(&self.0);
        let current = head.current()?;
        expected.check(current.version())?;
        if head.active_writer().is_some() {
            return Err(StateConflict::Busy);
        }
        let next_epoch = expected
            .epoch
            .checked_add(1)
            .ok_or(StateConflict::Exhausted)?;
        let base = current.clone();
        let attempt = Arc::new(OnceLock::new());
        head.writer = Some(attempt.clone());
        Ok(WriteTicket {
            handle: self.clone(),
            attempt,
            base,
            next_epoch,
        })
    }

    /// Reserve distinct independent writers in a consistent order and return
    /// them in the caller's order. On error every partial reservation is
    /// released. Publication is still per ticket. Coupled updates belong
    /// under one handle containing the entire bundle.
    pub fn reserve_many(
        members: &[(&Self, &StateVersion)],
    ) -> Result<Vec<WriteTicket<T>>, StateConflict> {
        // Only compare addresses of live, strongly held heads. A fork can
        // share the same payload while owning a completely different head.
        let identity = |index: usize| {
            let (handle, _) = members[index];
            Arc::as_ptr(&handle.0)
        };
        let mut order: Vec<_> = (0..members.len()).collect();
        order.sort_by_key(|&index| identity(index));
        for pair in order.windows(2) {
            if identity(pair[0]) == identity(pair[1]) {
                return Err(StateConflict::DuplicateWriter {
                    first: pair[0],
                    second: pair[1],
                });
            }
        }
        let mut tickets = Vec::with_capacity(order.len());
        for index in order {
            let (handle, expected) = members[index];
            tickets.push((index, handle.reserve(expected)?));
        }
        tickets.sort_unstable_by_key(|&(index, _)| index);
        Ok(tickets.into_iter().map(|(_, ticket)| ticket).collect())
    }

    /// End admission for all clones. Existing immutable pins remain valid.
    pub fn revoke(&self) {
        let retired = {
            let mut head = lock(&self.0);
            head.abort();
            head.current.take()
        };
        drop(retired);
    }

    /// Avoid starting another transfer after the source changed. This is
    /// advisory only. Installation repeats the check under the head lock.
    pub(super) fn check_replica_source(&self, source: &VersionPin<T>) -> Result<(), StateConflict> {
        source.check_representation(lock(&self.0).current()?)
    }

    /// Check before starting a representation change that also moves the
    /// writer to a differently typed handle. The final check is authoritative.
    pub(super) fn check_transfer(&self, source: &VersionPin<T>) -> Result<(), StateConflict> {
        lock(&self.0).check_transfer(source)
    }

    /// Move the writer to a complete replica of this exact version.
    /// Prepare the destination privately. Closing the old handle (including
    /// all aliases) is the sole linearization point. Pins survive the move.
    pub(super) fn transfer_to<U>(
        &self,
        source: &VersionPin<T>,
        replica: VersionPin<U>,
    ) -> Result<StateHandle<U>, StateConflict> {
        replica.version.check(source.version())?;
        let destination = StateHandle::from_pin(replica);
        let retired = {
            let mut head = lock(&self.0);
            head.check_transfer(source)?;
            head.current.take()
        };
        drop(retired);
        Ok(destination)
    }

    /// Install a ready, lossless copy of the exact source allocation. T's
    /// equality must compare all logical data. Existing readers keep their
    /// backing. A representation change is not a semantic update.
    pub fn install_replica(&self, source: &VersionPin<T>, replica: T) -> Result<(), StateConflict>
    where
        T: Eq,
    {
        if source.get() != &replica {
            return Err(StateConflict::Inexact);
        }
        self.install_verified_replica(source, replica)
    }

    /// Only for state adapters which have completed a lossless transfer of
    /// this exact pin. Never expose unchecked installation to callers.
    pub(super) fn install_verified_replica(
        &self,
        source: &VersionPin<T>,
        replica: T,
    ) -> Result<(), StateConflict> {
        let replica = Arc::new(replica);
        let retired = {
            let mut head = lock(&self.0);
            let current = head.current.as_mut().ok_or(StateConflict::Revoked)?;
            source.check_representation(current)?;
            std::mem::replace(&mut current.value, replica)
        };
        drop(retired);
        Ok(())
    }
}

/// Authority to cancel one attempt from any thread. This holds no state,
/// writer or device handles. It neither waits for nor releases device loans.
pub struct WriteCancellation(Attempt);

impl WriteCancellation {
    /// The winning decision is stable even after a new writer takes over.
    pub fn cancel(&self) -> WriteOutcome {
        self.0.get_or_init(|| WriteOutcome::Aborted).clone()
    }
}

/// Non-cloneable coordinator authority for one candidate. A provider receives
/// scoped access to data, never this ticket.
#[must_use = "dropping an unpublished write aborts the reservation"]
pub struct WriteTicket<T> {
    handle: StateHandle<T>,
    attempt: Attempt,
    base: VersionPin<T>,
    next_epoch: u64,
}

impl<T> WriteTicket<T> {
    pub fn base(&self) -> &VersionPin<T> {
        &self.base
    }

    /// Record this before dispatch when observers need to resolve a lost reply.
    pub fn receipt(&self) -> WriteReceipt {
        WriteReceipt(self.attempt.clone())
    }

    pub fn cancellation(&self) -> WriteCancellation {
        WriteCancellation(self.attempt.clone())
    }

    /// Skip work for a cancelled or revoked attempt. Success is advisory,
    /// since a concurrent cancellation can still win until publication.
    pub fn ensure_active(&self) -> Result<(), StateConflict> {
        // The reservation can be lost only by cancellation or revocation.
        // Successful attempts never retain a ticket.
        if self.attempt.get().is_none() {
            return Ok(());
        }
        self.check_writer(&lock(&self.handle.0))
    }

    fn check_writer(&self, head: &Head<T>) -> Result<(), StateConflict> {
        let current = head.current()?;
        if !head
            .active_writer()
            .is_some_and(|a| Arc::ptr_eq(a, &self.attempt))
        {
            return Err(StateConflict::Cancelled);
        }
        self.base.version.check(&current.version)
    }

    /// Publish a complete new bundle, including an explicit reset.
    pub fn publish(self, candidate: T) -> Result<StateVersion, StateConflict> {
        self.publish_pinned(candidate).map(|pin| pin.version)
    }

    /// Return exactly this commit even if a sibling immediately advances the head.
    pub fn publish_pinned(self, candidate: T) -> Result<VersionPin<T>, StateConflict> {
        self.commit(Arc::new(candidate))
    }

    /// Publish a pinned child outcome as a fresh parent epoch, sharing
    /// its immutable backing. The child may have advanced since the cut.
    /// A nested choice must be promoted one direct edge at a time.
    pub fn promote(
        self,
        point: &ForkPoint,
        selected: &VersionPin<T>,
    ) -> Result<VersionPin<T>, StateConflict> {
        point.parent.check(self.base.version())?;
        if !Arc::ptr_eq(&point.child, &selected.version.lineage) {
            return Err(StateConflict::WrongBranch);
        }
        self.commit(selected.value.clone())
    }

    /// Restore exact data from this lineage at a fresh epoch.
    pub fn restore(self, snapshot: &VersionPin<T>) -> Result<StateVersion, StateConflict> {
        if !Arc::ptr_eq(&self.base.version.lineage, &snapshot.version.lineage) {
            return Err(StateConflict::Foreign);
        }
        self.commit(snapshot.value.clone()).map(|pin| pin.version)
    }

    fn commit(self, value: Arc<T>) -> Result<VersionPin<T>, StateConflict> {
        let version = StateVersion {
            lineage: self.base.version.lineage.clone(),
            epoch: self.next_epoch,
        };
        let committed = VersionPin { version, value };
        let retired = {
            let mut head = lock(&self.handle.0);
            self.check_writer(&head)?;
            // Cancellation can win even after check_writer. Only the winning
            // initializer may swap the pin. Publish the receipt after the swap
            // and retire the displaced payload outside both locks.
            let mut previous = None;
            let outcome = self.attempt.get_or_init(|| {
                previous = head.current.replace(committed.clone());
                head.writer = None;
                WriteOutcome::Published(committed.version.clone())
            });
            if matches!(outcome, WriteOutcome::Aborted) {
                return Err(StateConflict::Cancelled);
            }
            previous
        };
        drop(retired);
        Ok(committed)
    }
}

impl<T> Drop for WriteTicket<T> {
    fn drop(&mut self) {
        self.attempt.get_or_init(|| WriteOutcome::Aborted);
    }
}

#[cfg(test)]
mod tests;
