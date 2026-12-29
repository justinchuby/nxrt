//! Optional in-process publication of one immutable bundle per lineage.
//!
//! Put coupled results in one T. T must own its backing and grants, and must
//! not expose mutation of published data through shared references. The caller
//! validates semantics and completes device work before publication. A queue
//! must retain its pins, candidate and ticket through the last use, including
//! after logical cancellation. This module never waits for a device.
//!
//! No payload, user callback or provider destructor runs under the head lock.
use std::marker::PhantomData;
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
        "promotion intermediate {index} no longer matches its fork point, check the path from the root and reevaluate the branch: {cause}"
    )]
    PromotionParent {
        index: usize,
        #[source]
        cause: Box<StateConflict>,
    },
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
    #[error("batch member {index} was revoked, rebind it before taking a new snapshot")]
    RevokedMember { index: usize },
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

    fn check_lineage(&self, actual: &Self) -> Result<(), StateConflict> {
        if !Arc::ptr_eq(&self.lineage, &actual.lineage) {
            return Err(StateConflict::Foreign);
        }
        Ok(())
    }

    pub(super) fn check(&self, actual: &Self) -> Result<(), StateConflict> {
        self.check_lineage(actual)?;
        if self.epoch != actual.epoch {
            return Err(StateConflict::Stale {
                expected: self.epoch,
                actual: actual.epoch,
            });
        }
        Ok(())
    }
}

/// Proof of one direct fork. The source and destination epochs belong
/// to the same lineage. Neither payload nor coordinator is retained.
#[derive(Clone, Debug)]
pub struct ForkPoint {
    parent: StateVersion,
    source_epoch: u64,
    child: Arc<()>,
}

impl ForkPoint {
    /// Reserve this exact parent version when the winner is known.
    pub fn parent(&self) -> &StateVersion {
        &self.parent
    }

    /// Epoch of the original pin. Replay can start before [Self::parent].
    pub fn source_epoch(&self) -> u64 {
        self.source_epoch
    }

    fn check(&self, parent: &StateVersion, selected: &StateVersion) -> Result<(), StateConflict> {
        self.parent.check(parent)?;
        self.check_child(selected)
    }

    fn check_child(&self, selected: &StateVersion) -> Result<(), StateConflict> {
        if !Arc::ptr_eq(&self.child, &selected.lineage) {
            return Err(StateConflict::WrongBranch);
        }
        Ok(())
    }
}

/// An explicit, repeatable read, including after reset or executor destruction.
pub struct VersionPin<T, G = ()> {
    guard: PhantomData<G>,
    version: StateVersion,
    value: Arc<T>,
}

impl<T, G> Clone for VersionPin<T, G> {
    fn clone(&self) -> Self {
        Self {
            version: self.version.clone(),
            guard: PhantomData,
            value: self.value.clone(),
        }
    }
}

impl<T, G> VersionPin<T, G> {
    pub fn version(&self) -> &StateVersion {
        &self.version
    }

    pub fn get(&self) -> &T {
        &self.value
    }

    /// Retain the immutable backing without carrying a branch's version
    /// into a different lineage when a replica is forked or promoted.
    pub(super) fn shared_value(&self) -> &Arc<T> {
        &self.value
    }

    /// Only for adapters that completed a lossless conversion of this
    /// exact pin. A replica grants read access, never a second writer.
    pub(super) fn verified_replica<U, H>(&self, value: impl Into<Arc<U>>) -> VersionPin<U, H> {
        VersionPin {
            version: self.version.clone(),
            guard: PhantomData,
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
            guard: PhantomData,
            value,
        })
    }

    /// Start an independent lineage at epoch zero without copying the payload.
    pub fn fork(&self) -> StateHandle<T, G> {
        StateHandle::from_shared(self.value.clone(), Arc::new(()))
    }

    /// Like [Self::fork], with the option to publish a complete child
    /// snapshot back to this exact parent version via [WriteTicket::promote].
    pub fn fork_for_promotion(&self) -> (StateHandle<T, G>, ForkPoint) {
        self.fork_at(self.version.clone())
    }

    fn fork_at(&self, parent: StateVersion) -> (StateHandle<T, G>, ForkPoint) {
        let point = ForkPoint {
            parent,
            source_epoch: self.version.epoch(),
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
    /// Clones of one reservation match even before completion. Two aborted
    /// attempts can have the same base and outcome but distinct identities.
    pub fn same_attempt(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// None while unresolved. A successful outcome identifies the original
    /// commit even if another writer has already replaced the current head.
    pub fn outcome(&self) -> Option<&WriteOutcome> {
        self.0.get()
    }
}

struct Head<T, G> {
    current: Option<VersionPin<T, G>>,
    writer: Option<Attempt>,
}

impl<T, G> Head<T, G> {
    fn current(&self) -> Result<&VersionPin<T, G>, StateConflict> {
        self.current.as_ref().ok_or(StateConflict::Revoked)
    }

    // Cancellation can resolve the attempt without touching a thread-local
    // head. The next reservation replaces the resolved marker in place.
    fn active_writer(&self) -> Option<&Attempt> {
        self.writer.as_ref().filter(|a| a.get().is_none())
    }

    fn check_transfer(&self, source: &VersionPin<T, G>) -> Result<(), StateConflict> {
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

fn lock<T, G>(head: &Mutex<Head<T, G>>) -> MutexGuard<'_, Head<T, G>> {
    head.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Cloning a handle follows the same latest head. Use a pin for a snapshot.
pub struct StateHandle<T, G = ()>(Arc<Mutex<Head<T, G>>>);

// One lock order for every operation that observes multiple live heads.
// The position map restores caller order and makes aliases safe to inspect.
struct LockedHeads<'a, T, G> {
    locks: Vec<MutexGuard<'a, Head<T, G>>>,
    positions: Vec<usize>,
}

impl<'a, T, G> LockedHeads<'a, T, G> {
    fn new(members: impl Iterator<Item = &'a StateHandle<T, G>>) -> Self {
        let mut order: Vec<_> = members.enumerate().collect();
        order.sort_unstable_by_key(|(_, handle)| Arc::as_ptr(&handle.0));
        let mut positions = vec![0; order.len()];
        let mut locks = Vec::with_capacity(order.len());
        for group in order.chunk_by(|(_, a), (_, b)| Arc::ptr_eq(&a.0, &b.0)) {
            for &(i, _) in group {
                positions[i] = locks.len();
            }
            let (_, handle) = group[0];
            locks.push(lock(&handle.0));
        }
        Self { locks, positions }
    }
}

impl<T, G> Clone for StateHandle<T, G> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> StateHandle<T> {
    pub fn new(initial: T) -> Self {
        Self::with_guard(initial)
    }
}

impl<T, G> StateHandle<T, G> {
    /// Start with an already admitted value. All later replacements and
    /// all forks use the same storage check, selected at compile time.
    pub fn with_guard(initial: T) -> Self
    where
        G: PublicationGuard<T>,
    {
        Self::from_shared(Arc::new(initial), Arc::new(()))
    }

    fn from_shared(value: Arc<T>, lineage: Arc<()>) -> Self {
        Self::from_pin(VersionPin {
            guard: PhantomData,
            value,
            version: StateVersion { lineage, epoch: 0 },
        })
    }

    fn from_pin(pin: VersionPin<T, G>) -> Self {
        Self(Arc::new(Mutex::new(Head {
            current: Some(pin),
            writer: None,
        })))
    }

    /// Remember a version across a wait without pinning its storage.
    pub fn version(&self) -> Result<StateVersion, StateConflict> {
        Ok(lock(&self.0).current()?.version.clone())
    }

    pub fn pin(&self) -> Result<VersionPin<T, G>, StateConflict> {
        Ok(lock(&self.0).current()?.clone())
    }

    /// Recompute from a retained cut while keeping the expected head live.
    /// The child shares the checkpoint's representation, even if the parent
    /// moved devices. Only promotion against the observed head can replace it.
    /// No writer is reserved during replay. The caller must verify that the
    /// checkpoint is a valid starting point for the replacement inputs.
    pub fn fork_for_replay<U, H>(
        &self,
        expected: &StateVersion,
        checkpoint: &VersionPin<U, H>,
    ) -> Result<(StateHandle<U, H>, ForkPoint), StateConflict> {
        let parent = self.version()?;
        expected.check(&parent)?;
        // A committed pin from this lineage cannot be newer than the head
        // observed above. Even a restore publishes at a fresh epoch.
        parent.check_lineage(checkpoint.version())?;
        Ok(checkpoint.fork_at(parent))
    }

    /// Capture committed versions that coexisted at one instant, in input
    /// order. Aliases repeat the same pin. Pending writes stay private.
    /// Revocation fails the whole read, identifying a rejected input.
    ///
    /// Locks only the selected heads, never across caller or device work.
    /// This does not group independent publications into one transaction.
    pub fn pin_many(members: &[&Self]) -> Result<Vec<VersionPin<T, G>>, StateConflict> {
        let mut pins = Vec::with_capacity(members.len());
        let LockedHeads { locks, positions } = LockedHeads::new(members.iter().copied());
        // All selected heads are now stable. Read in caller order so even
        // the first rejected input is independent of allocation order.
        for (index, position) in positions.into_iter().enumerate() {
            let pin = locks[position]
                .current
                .as_ref()
                .ok_or(StateConflict::RevokedMember { index })?;
            pins.push(pin.clone());
        }
        Ok(pins)
    }

    /// Reserve before doing work. Dropping the returned ticket aborts it.
    pub fn reserve(&self, expected: &StateVersion) -> Result<WriteTicket<T, G>, StateConflict> {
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
    ) -> Result<Vec<WriteTicket<T, G>>, StateConflict> {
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
    pub(super) fn check_replica_source(
        &self,
        source: &VersionPin<T, G>,
    ) -> Result<(), StateConflict> {
        source.check_representation(lock(&self.0).current()?)
    }

    /// Check before starting a representation change that also moves the
    /// writer to a differently typed handle. The final check is authoritative.
    pub(super) fn check_transfer(&self, source: &VersionPin<T, G>) -> Result<(), StateConflict> {
        lock(&self.0).check_transfer(source)
    }

    /// Move the writer to a complete replica of this exact version.
    /// Prepare the destination privately. Closing the old handle (including
    /// all aliases) is the sole linearization point. Pins survive the move.
    pub(super) fn transfer_to<U, H>(
        &self,
        source: &VersionPin<T, G>,
        replica: VersionPin<U, H>,
    ) -> Result<StateHandle<U, H>, StateConflict> {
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
    pub fn install_replica(&self, source: &VersionPin<T, G>, replica: T) -> Result<(), G::Error>
    where
        T: Eq,
        G: PublicationGuard<T>,
    {
        if source.get() != &replica {
            return Err(StateConflict::Inexact.into());
        }
        G::check(source.get(), &replica)?;
        Ok(self.install_verified_replica(source, replica)?)
    }

    /// Only for state adapters which have completed a lossless transfer of
    /// this exact pin. Never expose unchecked installation to callers.
    pub(super) fn install_verified_replica(
        &self,
        source: &VersionPin<T, G>,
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
pub struct WriteTicket<T, G = ()> {
    handle: StateHandle<T, G>,
    attempt: Attempt,
    base: VersionPin<T, G>,
    next_epoch: u64,
}

impl<T, G> WriteTicket<T, G> {
    pub fn base(&self) -> &VersionPin<T, G> {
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

    fn check_writer(&self, head: &Head<T, G>) -> Result<(), StateConflict> {
        let current = head.current()?;
        if !head
            .active_writer()
            .is_some_and(|a| Arc::ptr_eq(a, &self.attempt))
        {
            return Err(StateConflict::Cancelled);
        }
        self.base.version.check(&current.version)
    }
}

/// A storage adapter can require a last availability check on every write,
/// including restore, promotion and equal replicas. It runs before the head
/// lock. The guard must only inspect already completed resources. The adapter
/// keeps them valid through commit. The default leaves validation to the caller.
pub trait PublicationGuard<T> {
    type Error: From<StateConflict>;
    fn check(base: &T, candidate: &T) -> Result<(), Self::Error>;
}

impl<T> PublicationGuard<T> for () {
    type Error = StateConflict;

    fn check(_: &T, _: &T) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl<T, G: PublicationGuard<T>> WriteTicket<T, G> {
    /// Publish a complete new bundle, including an explicit reset.
    pub fn publish(self, candidate: T) -> Result<StateVersion, G::Error> {
        self.publish_pinned(candidate).map(|pin| pin.version)
    }

    /// Return exactly this commit even if a sibling immediately advances the head.
    pub fn publish_pinned(self, candidate: T) -> Result<VersionPin<T, G>, G::Error> {
        self.commit(Arc::new(candidate))
    }

    /// Publish a pinned child outcome as a fresh parent epoch, sharing
    /// its immutable backing. The child may have advanced since the cut.
    /// Use [Self::promote_path] for a descendant several forks away.
    pub fn promote(
        self,
        point: &ForkPoint,
        selected: &VersionPin<T, G>,
    ) -> Result<VersionPin<T, G>, G::Error> {
        point.check(self.base.version(), selected.version())?;
        self.commit(selected.value.clone())
    }

    /// Publish a committed descendant in one root update. Supply the root's
    /// fork point, then each live intermediate and its outgoing fork point
    /// in root-to-leaf order. Only the final selection may be a historical
    /// pin. Intermediate readers and pending writers retain their rights.
    pub fn promote_path(
        self,
        point: &ForkPoint,
        intermediates: &[(&StateHandle<T, G>, &ForkPoint)],
        selected: &VersionPin<T, G>,
    ) -> Result<VersionPin<T, G>, G::Error> {
        if intermediates.is_empty() {
            return self.promote(point, selected);
        }
        // Check the immutable edge identities before invoking the adapter.
        self.ensure_active()?;
        point.parent.check(self.base.version())?;
        let mut outgoing = point;
        for &(_, next) in intermediates {
            outgoing.check_child(next.parent())?;
            outgoing = next;
        }
        outgoing.check_child(selected.version())?;
        let committed = self.prepare_commit(selected.value.clone())?;
        let retired = {
            let members = std::iter::once(&self.handle)
                .chain(intermediates.iter().map(|&(handle, _)| handle));
            let LockedHeads {
                mut locks,
                positions,
            } = LockedHeads::new(members);
            for (index, &(_, next)) in intermediates.iter().enumerate() {
                locks[positions[index + 1]]
                    .current()
                    .and_then(|pin| next.parent().check(pin.version()))
                    .map_err(|cause| StateConflict::PromotionParent {
                        index,
                        cause: Box::new(cause),
                    })?;
            }
            self.install_locked(&mut locks[positions[0]], Install::Here(&committed))?
        };
        drop(retired);
        Ok(committed)
    }

    /// Restore exact data from this lineage at a fresh epoch.
    pub fn restore(self, snapshot: &VersionPin<T, G>) -> Result<StateVersion, G::Error> {
        self.base.version.check_lineage(snapshot.version())?;
        self.commit(snapshot.value.clone()).map(|pin| pin.version)
    }

    fn commit(self, value: Arc<T>) -> Result<VersionPin<T, G>, G::Error> {
        let committed = self.prepare_commit(value)?;
        self.install(Install::Here(&committed))?;
        Ok(committed)
    }

    fn prepare_commit(&self, value: Arc<T>) -> Result<VersionPin<T, G>, G::Error> {
        G::check(self.base.get(), &value)?;
        Ok(VersionPin {
            version: self.successor_version(),
            value,
            guard: PhantomData,
        })
    }
}

// A differently typed head must be ready and private before retiring
// the old one. These unguarded adapters validate the conversion and all
// successors. Guarded adapters must also check destination availability.
impl<T> WriteTicket<T> {
    pub(super) fn publish_into<U>(
        self,
        candidate: U,
    ) -> Result<(StateHandle<U>, VersionPin<U>), StateConflict> {
        self.move_into(Arc::new(candidate))
    }

    /// The adapter checks the complete state contract across representations.
    /// Only the parent lineage and epoch change. The selected backing stays pinned.
    pub(super) fn promote_into<U>(
        self,
        point: &ForkPoint,
        selected: &VersionPin<U>,
    ) -> Result<(StateHandle<U>, VersionPin<U>), StateConflict> {
        point.check(self.base.version(), selected.version())?;
        self.move_into(selected.value.clone())
    }
}

type MovedHead<T, G> = (StateHandle<T, G>, VersionPin<T, G>);

impl<T, G> WriteTicket<T, G> {
    // Like transfer_to, only the storage adapter can prove that the
    // destination is valid. It must check the new representation's guard
    // before calling this method. The old device may already be lost.
    pub(super) fn move_into<U, H>(
        self,
        value: impl Into<Arc<U>>,
    ) -> Result<MovedHead<U, H>, StateConflict> {
        let committed = VersionPin {
            version: self.successor_version(),
            value: value.into(),
            guard: PhantomData,
        };
        let destination = StateHandle::from_pin(committed.clone());
        self.install(Install::Moved(committed.version()))?;
        Ok((destination, committed))
    }
}

enum Install<'a, T, G> {
    Here(&'a VersionPin<T, G>),
    Moved(&'a StateVersion),
}

impl<T, G> WriteTicket<T, G> {
    fn successor_version(&self) -> StateVersion {
        StateVersion {
            lineage: self.base.version.lineage.clone(),
            epoch: self.next_epoch,
        }
    }

    fn install(&self, target: Install<'_, T, G>) -> Result<(), StateConflict> {
        let retired = self.install_locked(&mut lock(&self.handle.0), target)?;
        drop(retired);
        Ok(())
    }

    fn install_locked(
        &self,
        head: &mut Head<T, G>,
        target: Install<'_, T, G>,
    ) -> Result<Option<VersionPin<T, G>>, StateConflict> {
        self.check_writer(head)?;
        // Cancellation can win even after check_writer. Only the winning
        // initializer may swap the pin. Publish the receipt after the swap
        // and retire the displaced payload outside both locks.
        let mut previous = None;
        let outcome = self.attempt.get_or_init(|| {
            let (replacement, version) = match target {
                Install::Here(pin) => (Some(pin.clone()), pin.version()),
                Install::Moved(version) => (None, version),
            };
            previous = std::mem::replace(&mut head.current, replacement);
            head.writer = None;
            WriteOutcome::Published(version.clone())
        });
        if matches!(outcome, WriteOutcome::Aborted) {
            return Err(StateConflict::Cancelled);
        }
        Ok(previous)
    }
}

impl<T, G> Drop for WriteTicket<T, G> {
    fn drop(&mut self) {
        self.attempt.get_or_init(|| WriteOutcome::Aborted);
    }
}

#[cfg(test)]
mod tests;
