use super::*;
use std::sync::{
    Barrier, Weak,
    atomic::{AtomicUsize, Ordering},
};

mod indexed;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Bundle {
    history: Vec<u32>,
    draws: u64,
}

impl Bundle {
    fn step(&mut self, n: u32) {
        self.history.push(n);
        self.draws += 3;
    }
}

// A transfer can outlive its submitting handle. Only the queue retains
// implementation objects. The oracle tracks logical and storage changes
// independently, without reading either identity from the coordinator.
struct Transfer {
    destination: StateHandle<Bundle>,
    source: VersionPin<Bundle>,
    owner: usize,
    epoch: u64,
    migration: usize,
    copy: Bundle,
}

#[derive(Default)]
struct Fences {
    pending: Vec<Transfer>,
    installed: usize,
    stale: usize,
    replaced: usize,
}

impl Fences {
    fn signal(&mut self, index: usize, expected: &[(u64, Bundle)], migrations: &mut [usize]) {
        let Transfer {
            destination,
            source,
            owner,
            epoch,
            migration,
            copy,
        } = self.pending.swap_remove(index);
        let (current, data) = &expected[owner];
        assert_eq!(source.get(), &copy);
        let before = destination.pin().unwrap();
        let result = destination.install_replica(&source, copy);
        if epoch != *current {
            assert_eq!(
                result,
                Err(StateConflict::Stale {
                    expected: epoch,
                    actual: *current
                })
            );
            self.stale += 1;
        } else if migration != migrations[owner] {
            assert_eq!(result, Err(StateConflict::Replaced));
            self.replaced += 1;
        } else {
            assert_eq!(result, Ok(()));
            migrations[owner] += 1;
            self.installed += 1;
        }
        let after = destination.pin().unwrap();
        assert_eq!(after.version(), before.version());
        assert_eq!(after.get(), data);
        assert_eq!(std::ptr::eq(before.get(), after.get()), result.is_err());
    }
}

// The oracle owns full independent copies, never implementation pins or IDs.
#[test]
fn mixed_histories_match_deep_copies() {
    let mut seed = 1729u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 8
    };
    let mut handles = vec![StateHandle::new(Bundle::default())];
    let mut expected = vec![(0u64, Bundle::default())];
    let mut aliases = vec![0];
    let mut migrations = vec![0];
    let mut fences = Fences::default();
    let mut snapshots = Vec::new();
    let mut hits = [0; 9];
    let mut rollbacks = 0;
    for _ in 0..4096 {
        let slot = next() as usize % handles.len();
        let id = aliases[slot];
        let h = &handles[slot];
        let base = h.pin().unwrap();
        let op = next() as usize % hits.len();
        hits[op] += 1;
        match op {
            0 if handles.len() < 20 => {
                handles.push(h.clone());
                aliases.push(id);
            }
            1 if handles.len() < 20 => {
                aliases.push(expected.len());
                expected.push((0, expected[id].1.clone()));
                migrations.push(0);
                handles.push(base.fork());
            }
            2 if handles.len() > 1 => {
                handles.swap_remove(slot);
                aliases.swap_remove(slot);
            }
            3 => {
                snapshots.push((id, base, expected[id].clone()));
                if snapshots.len() > 32 {
                    snapshots.remove(0);
                }
            }
            4 if !snapshots.is_empty() => {
                let (owner, old, (epoch, copy)) = &snapshots[next() as usize % snapshots.len()];
                let result = h.reserve(base.version()).unwrap().restore(old);
                if id == *owner {
                    result.unwrap();
                    if *epoch < expected[id].0 {
                        rollbacks += 1;
                    }
                    expected[id].0 += 1;
                    expected[id].1 = copy.clone();
                } else {
                    assert_eq!(result, Err(StateConflict::Foreign));
                }
            }
            5 => {
                let write = h.reserve(base.version()).unwrap();
                write.publish(Bundle::default()).unwrap();
                expected[id].0 += 1;
                expected[id].1 = Bundle::default();
            }
            6 => {
                // Two independent readers start from one backing. A commit
                // invalidates both. Otherwise only one copy can be installed.
                for _ in 0..2 {
                    fences.pending.push(Transfer {
                        destination: h.clone(),
                        source: base.clone(),
                        owner: id,
                        epoch: expected[id].0,
                        migration: migrations[id],
                        copy: expected[id].1.clone(),
                    });
                }
            }
            7 => {
                let write = h.reserve(base.version()).unwrap();
                if next() % 2 == 0 {
                    assert_eq!(write.cancellation().cancel(), WriteOutcome::Aborted);
                    assert_eq!(
                        write.publish(Bundle::default()),
                        Err(StateConflict::Cancelled)
                    );
                }
            }
            _ => {
                let row = next();
                let write = h.reserve(base.version()).unwrap();
                let mut bundle = write.base().get().clone();
                bundle.step(row);
                write.publish(bundle).unwrap();
                expected[id].0 += 1;
                expected[id].1.step(row);
                assert!(matches!(
                    h.reserve(base.version()),
                    Err(StateConflict::Stale { .. })
                ));
            }
        }
        let queued = fences.pending.len();
        if queued > 12 || (queued > 0 && next() % 4 == 0) {
            fences.signal(next() as usize % queued, &expected, &mut migrations);
        }
        for (handle, &owner) in handles.iter().zip(&aliases) {
            let actual = handle.pin().unwrap();
            assert_eq!(actual.version().epoch(), expected[owner].0);
            assert_eq!(actual.get(), &expected[owner].1);
        }
        for (_, pin, (epoch, snapshot)) in &snapshots {
            assert_eq!(pin.version().epoch(), *epoch);
            assert_eq!(pin.get(), snapshot);
        }
    }
    while !fences.pending.is_empty() {
        fences.signal(0, &expected, &mut migrations);
    }
    assert!(hits.into_iter().all(|n| n > 300));
    assert!(
        rollbacks > 0,
        "must restore an older snapshot on its own lineage"
    );
    assert_eq!(
        fences.installed + fences.stale + fences.replaced,
        hits[6] * 2
    );
    assert!(fences.installed > 0 && fences.stale > 0 && fences.replaced > 0);
}

#[test]
fn cancellation_and_publication_have_one_winner() {
    for i in 0..64 {
        let state = StateHandle::new((0, 0));
        let original = state.pin().unwrap();
        let write = state.reserve(original.version()).unwrap();
        let cancel = write.cancellation();
        assert!(matches!(
            state.clone().reserve(original.version()),
            Err(StateConflict::Busy)
        ));
        let start = Barrier::new(2);
        let (result, outcome) = std::thread::scope(|s| {
            let worker = s.spawn(|| {
                start.wait();
                cancel.cancel()
            });
            start.wait();
            let result = write.publish((1, i));
            (result, worker.join().unwrap())
        });
        let current = state.pin().unwrap();
        match outcome {
            WriteOutcome::Aborted => {
                assert_eq!(result, Err(StateConflict::Cancelled));
                assert_eq!(current.version(), original.version());
                assert_eq!(current.get(), &(0, 0));
            }
            WriteOutcome::Published(ref version) => {
                assert_eq!(result.as_ref().unwrap(), version);
                assert_eq!(current.get(), &(1, i));
            }
        }
        let retry = state.reserve(current.version()).unwrap();
        assert_eq!(cancel.cancel(), outcome);
        assert!(matches!(
            state.reserve(current.version()),
            Err(StateConflict::Busy)
        ));
        retry.publish((2, 2)).unwrap();
        assert_eq!(cancel.cancel(), outcome);
        assert_eq!(original.get(), &(0, 0));
    }
}

struct Backing(Arc<AtomicUsize>);
impl Drop for Backing {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

// The queue owns each pending submission until its fake fence signals.
// Only a completion callback may release a submitted candidate and input.
struct Pending {
    ticket: WriteTicket<Backing>,
    candidate: Backing,
}
impl Pending {
    fn signal(self) -> Result<StateVersion, StateConflict> {
        self.ticket.publish(self.candidate)
    }
}

#[test]
fn late_fences_cannot_release_recycled_slots_or_newer_tickets() {
    let drops = Arc::new(AtomicUsize::new(0));
    let alloc = || Backing(drops.clone());
    let mut slot = StateHandle::new(alloc());
    let expected = slot.pin().unwrap().version().clone();
    let ticket = slot.reserve(&expected).unwrap();
    let cancel = ticket.cancellation();
    let delayed = Pending {
        ticket,
        candidate: alloc(),
    };
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = slot.reserve(&expected).unwrap();
    let late_retry = Pending {
        ticket: retry,
        candidate: alloc(),
    };
    // Independent read on a second stream.
    let reader = slot.pin().unwrap();
    slot.revoke();
    slot = StateHandle::new(alloc());
    assert!(matches!(
        slot.reserve(&expected),
        Err(StateConflict::Foreign)
    ));
    let live = slot.pin().unwrap().version().clone();
    let first = slot.reserve(&live).unwrap();
    let cancelled = first.cancellation();
    let pending = Pending {
        ticket: first,
        candidate: alloc(),
    };
    cancelled.cancel();
    let winner = slot.reserve(&live).unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(late_retry.signal(), Err(StateConflict::Revoked));
    assert_eq!(pending.signal(), Err(StateConflict::Cancelled));
    assert!(matches!(slot.reserve(&live), Err(StateConflict::Busy)));
    assert_eq!(delayed.signal(), Err(StateConflict::Revoked));
    assert_eq!(drops.load(Ordering::SeqCst), 3);
    drop(reader);
    assert_eq!(drops.load(Ordering::SeqCst), 4);
    let receipt = winner.cancellation();
    let version = winner.publish(alloc()).unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 5);
    drop(slot);
    assert_eq!(drops.load(Ordering::SeqCst), 6);
    assert_eq!(receipt.cancel(), WriteOutcome::Published(version));
}

#[test]
fn guarded_forks_reject_equal_replicas_with_unsuitable_storage() {
    struct FixedBank;
    impl PublicationGuard<Vec<u8>> for FixedBank {
        type Error = StateConflict;

        fn check(base: &Vec<u8>, candidate: &Vec<u8>) -> Result<(), Self::Error> {
            if candidate.capacity() > base.capacity() {
                return Err(StateConflict::Inexact);
            }
            Ok(())
        }
    }
    let head = StateHandle::<_, FixedBank>::with_guard(vec![1]);
    let branch = head.pin().unwrap().fork();
    let pin = branch.pin().unwrap();
    let mut extra = Vec::with_capacity(pin.get().capacity() + 1);
    extra.push(1);
    assert_eq!(
        branch.install_replica(&pin, extra),
        Err(StateConflict::Inexact)
    );
    branch.install_replica(&pin, vec![1]).unwrap();
    assert_eq!(branch.version().unwrap(), *pin.version());
}

#[test]
fn transfer_checks_both_source_version_and_representation() {
    let state = StateHandle::new(vec![0u8]);
    let old = state.pin().unwrap();
    let child = old.fork();
    assert_eq!(
        child.install_replica(&old, vec![0]),
        Err(StateConflict::Foreign)
    );
    assert_eq!(
        state.install_replica(&old, vec![1]),
        Err(StateConflict::Inexact)
    );
    let write = state.reserve(old.version()).unwrap();
    state.install_replica(&old, vec![0]).unwrap();
    assert_eq!(
        state.install_replica(&old, vec![0]),
        Err(StateConflict::Replaced)
    );
    let v1 = write.publish(vec![1]).unwrap();
    let v2 = state.reserve(&v1).unwrap().restore(&old).unwrap();
    assert_eq!(v2.epoch(), 2);
    assert!(matches!(
        state.install_replica(&old, vec![0]),
        Err(StateConflict::Stale { .. })
    ));
    assert_eq!(state.pin().unwrap().get(), &[0]);
    let write = state.reserve(&v2).unwrap();
    state.revoke();
    assert_eq!(write.publish(vec![4]), Err(StateConflict::Revoked));
    assert!(matches!(state.pin(), Err(StateConflict::Revoked)));
    assert!(matches!(state.reserve(&v2), Err(StateConflict::Revoked)));
    assert_eq!(child.pin().unwrap().get(), &[0]);
}

#[test]
fn typed_transfer_rechecks_the_pin_and_moves_write_admission_once() {
    let head = StateHandle::new(5u32);
    let old = head.pin().unwrap();
    head.check_transfer(&old).unwrap();
    head.install_replica(&old, 5).unwrap();
    assert!(matches!(
        head.transfer_to(&old, old.verified_replica::<u64, ()>(5u64)),
        Err(StateConflict::Replaced)
    ));
    let current = head.pin().unwrap();
    head.check_transfer(&current).unwrap();
    let writer = head.reserve(current.version()).unwrap();
    assert!(matches!(
        head.transfer_to(&current, current.verified_replica::<u64, ()>(5u64)),
        Err(StateConflict::Busy)
    ));
    writer.publish(7).unwrap();
    assert!(matches!(
        head.transfer_to(&current, current.verified_replica::<u64, ()>(5u64)),
        Err(StateConflict::Stale { .. })
    ));

    let source = head.pin().unwrap();
    assert!(matches!(
        head.transfer_to(&source, current.verified_replica::<u64, ()>(5u64)),
        Err(StateConflict::Stale { .. })
    ));
    assert!(matches!(
        head.transfer_to(&source, source.fork().pin().unwrap()),
        Err(StateConflict::Foreign)
    ));
    let both = Barrier::new(2);
    let take = || {
        head.check_transfer(&source).unwrap();
        both.wait();
        head.transfer_to(
            &source,
            source.verified_replica::<u64, ()>(u64::from(*source.get())),
        )
    };
    let attempts = std::thread::scope(|s| {
        let other = s.spawn(take);
        (take(), other.join().unwrap())
    });
    let owner = match attempts {
        (Ok(owner), Err(StateConflict::Revoked)) | (Err(StateConflict::Revoked), Ok(owner)) => {
            owner
        }
        _ => panic!("exactly one destination must retain write authority"),
    };
    assert_eq!(owner.version().unwrap(), *source.version());
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(
        owner
            .reserve(source.version())
            .unwrap()
            .publish(9)
            .unwrap()
            .epoch(),
        2
    );
    assert_eq!(*source.get(), 7);
}

#[test]
fn racing_replica_installation_never_moves_a_committed_writer_back() {
    for i in 1..=64 {
        let head = StateHandle::new(vec![0u8]);
        let original = head.pin().unwrap();
        let old = Arc::downgrade(&original.value);
        let writer = head.reserve(original.version()).unwrap();
        let receipt = writer.receipt();
        let start = Barrier::new(2);
        let (commit, installation) = std::thread::scope(|s| {
            let worker = s.spawn(|| {
                let replica = original.get().clone();
                start.wait();
                head.install_replica(&original, replica)
            });
            start.wait();
            let commit = writer.publish(vec![i]).unwrap();
            (commit, worker.join().unwrap())
        });
        // A copy installed first does not invalidate a reserved writer.
        // If the writer won, the replica must have failed its last check.
        assert!(matches!(
            installation,
            Ok(())
                | Err(StateConflict::Stale {
                    expected: 0,
                    actual: 1
                })
        ));
        let current = head.pin().unwrap();
        assert_eq!(current.version(), &commit);
        assert_eq!(current.get(), &[i]);
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Published(commit)));
        assert_eq!(original.get(), &[0]);
        drop(original);
        assert!(old.upgrade().is_none());
    }
}

#[test]
fn abandoned_attempts_and_epoch_exhaustion_do_not_strand_a_writer() {
    let state = StateHandle::new(3);
    let v = state.version().unwrap();
    let ticket = state.reserve(&v).unwrap();
    let observer = ticket.cancellation();
    drop(ticket);
    let retry = state.reserve(&v).unwrap();
    assert_eq!(observer.cancel(), WriteOutcome::Aborted);
    retry.publish(4).unwrap();
    assert!(matches!(
        state.reserve(&v),
        Err(StateConflict::Stale { .. })
    ));
    lock(&state.0).current.as_mut().unwrap().version.epoch = u64::MAX;
    let last = state.version().unwrap();
    assert!(matches!(
        state.reserve(&last),
        Err(StateConflict::Exhausted)
    ));
    assert_eq!(*state.pin().unwrap().get(), 4);
    assert!(lock(&state.0).writer.is_none());
}

#[test]
fn payloads_are_released_outside_the_publication_lock() {
    struct Payload(Weak<Mutex<Head<Payload, ()>>>);
    impl Drop for Payload {
        fn drop(&mut self) {
            if let Some(head) = self.0.upgrade() {
                assert!(head.try_lock().is_ok());
            }
        }
    }
    let state = StateHandle::new(Payload(Weak::new()));
    let make = || Payload(Arc::downgrade(&state.0));
    let write = || state.reserve(&state.version().unwrap()).unwrap();
    write().publish(make()).unwrap();
    write().publish(make()).unwrap();
    let aborted = write();
    aborted.cancellation().cancel();
    assert_eq!(aborted.publish(make()), Err(StateConflict::Cancelled));
    state.revoke();
}

#[test]
fn pin_many_locks_aliases_once_and_preserves_fork_identity_and_storage() {
    struct Payload;
    assert!(StateHandle::<Payload>::pin_many(&[]).unwrap().is_empty());
    let a = StateHandle::new(Payload);
    let alias = a.clone();
    let b = a.pin().unwrap().fork();
    let writer = a.reserve(&a.version().unwrap()).unwrap();
    let pins = StateHandle::pin_many(&[&alias, &b, &a]).unwrap();
    assert_eq!(pins[0].version(), writer.base().version());
    assert_eq!(pins[1].version(), &b.version().unwrap());
    assert_ne!(pins[0].version(), pins[1].version());
    assert_eq!(pins[2].version(), pins[0].version());
    assert!(Arc::ptr_eq(&pins[0].value, &pins[1].value));
    writer.publish(Payload).unwrap();
    assert!(!Arc::ptr_eq(&a.pin().unwrap().value, &pins[2].value));
    b.revoke();
    let live = a.pin().unwrap();
    assert!(matches!(
        StateHandle::pin_many(&[&a, &b, &alias, &b]),
        Err(StateConflict::RevokedMember { index: 1 })
    ));
    a.revoke();
    assert!(live.try_into_value().is_ok());
    assert!(matches!(
        StateHandle::pin_many(&[&b, &a]),
        Err(StateConflict::RevokedMember { index: 0 })
    ));
}

#[test]
fn pin_many_opposite_orders_observe_only_coexisting_commits() {
    let a = StateHandle::new(0);
    let b = StateHandle::new(0);
    let start = Barrier::new(3);
    std::thread::scope(|scope| {
        for (members, left) in [([&a, &b, &a], 0), ([&b, &a, &b], 1)] {
            let start = &start;
            scope.spawn(move || {
                start.wait();
                for _ in 0..1024 {
                    let pins = StateHandle::pin_many(&members).unwrap();
                    assert_eq!(pins[0].version(), pins[2].version());
                    let (left, right) = (*pins[left].get(), *pins[1 - left].get());
                    // A advances first. The in-between state is observable.
                    assert!(left == right || left == right + 1);
                }
            });
        }
        start.wait();
        for epoch in 1..=1024 {
            for head in [&a, &b] {
                head.reserve(&head.version().unwrap())
                    .unwrap()
                    .publish(epoch)
                    .unwrap();
            }
        }
    });
}

#[test]
fn batch_writers_distinguish_shared_versions_from_shared_heads_and_unwind_conflicts() {
    let a = StateHandle::new(7);
    let b = a.pin().unwrap().fork();
    let alias = a.clone();
    let av = a.version().unwrap();
    let bv = b.version().unwrap();
    assert!(matches!(
        StateHandle::reserve_many(&[(&a, &av), (&b, &bv), (&alias, &av)]),
        Err(StateConflict::DuplicateWriter {
            first: 0,
            second: 2
        })
    ));
    for members in [[(&a, &av), (&b, &bv)], [(&b, &bv), (&a, &av)]] {
        let blocker = members[1].0.reserve(members[1].1).unwrap();
        assert!(matches!(
            StateHandle::reserve_many(&members),
            Err(StateConflict::Busy)
        ));
        drop(members[0].0.reserve(members[0].1).unwrap());
        assert!(blocker.ensure_active().is_ok());
        drop(blocker);
        let tickets = StateHandle::reserve_many(&members).unwrap();
        assert_eq!(tickets.len(), 2);
        for (i, ticket) in tickets.iter().enumerate() {
            assert_eq!(ticket.base().version(), members[i].1);
        }
    }
    a.reserve(&av).unwrap().publish(9).unwrap();
    assert!(matches!(
        StateHandle::reserve_many(&[(&b, &bv), (&a, &av)]),
        Err(StateConflict::Stale { .. })
    ));
    assert!(matches!(
        StateHandle::reserve_many(&[(&b, &bv), (&a, &bv)]),
        Err(StateConflict::Foreign)
    ));
    b.reserve(&bv).unwrap().publish(10).unwrap();
    assert_eq!(*a.pin().unwrap().get(), 9);
    assert_eq!(*b.pin().unwrap().get(), 10);
}

#[test]
fn remote_cancel_needs_neither_the_owner_lock_nor_a_sendable_payload() {
    let payload = std::rc::Rc::new(());
    let owner = StateHandle::new(payload.clone());
    let base = owner.version().unwrap();
    let ticket = owner.reserve(&base).unwrap();
    let cancel = ticket.cancellation();
    let receipt = ticket.receipt();
    let late = ticket.cancellation();
    {
        // The device owner cannot service requests while it drains a fence.
        let _busy = lock(&owner.0);
        let decision = std::thread::spawn(move || cancel.cancel()).join().unwrap();
        assert_eq!(decision, WriteOutcome::Aborted);
        assert_eq!(receipt.outcome(), Some(&decision));
    }
    assert_eq!(ticket.ensure_active(), Err(StateConflict::Cancelled));
    let retry = owner.reserve(&base).unwrap();
    assert_eq!(
        ticket.publish(payload.clone()),
        Err(StateConflict::Cancelled)
    );
    let winner = retry.cancellation();
    let committed = retry.publish(payload.clone()).unwrap();
    drop(owner);
    assert_eq!(std::rc::Rc::strong_count(&payload), 1);
    std::thread::spawn(move || {
        assert_eq!(late.cancel(), WriteOutcome::Aborted);
        assert_eq!(winner.cancel(), WriteOutcome::Published(committed));
    })
    .join()
    .unwrap();
}

#[test]
fn passive_receipt_crosses_threads_without_retaining_or_aborting_the_owner() {
    let payload = std::rc::Rc::new(());
    let head = StateHandle::new(payload.clone());
    let base = head.version().unwrap();
    let ticket = head.reserve(&base).unwrap();
    let receipt = ticket.receipt();
    let check = receipt.clone();
    assert!(check.same_attempt(&ticket.receipt()));
    std::thread::spawn(move || assert_eq!(check.outcome(), None))
        .join()
        .unwrap();
    let committed = ticket.publish(payload.clone()).unwrap();
    let next = head.reserve(&committed).unwrap();
    let lost = next.receipt();
    drop(next);
    let replacement = head.reserve(&committed).unwrap();
    let revoked = replacement.receipt();
    head.revoke();
    drop((head, replacement));
    assert_eq!(std::rc::Rc::strong_count(&payload), 1);
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Published(committed)));
    assert_eq!(lost.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(revoked.outcome(), Some(&WriteOutcome::Aborted));
    assert!(!lost.same_attempt(&revoked));
    assert!(!lost.same_attempt(&receipt));
}

#[test]
fn replay_separates_the_retained_cut_from_the_parent_compare_and_swap() {
    let head = StateHandle::new(vec![1u32]);
    let seed = head.pin().unwrap();
    let append = |head: &StateHandle<Vec<u32>>, value| {
        let ticket = head.reserve(&head.version().unwrap()).unwrap();
        let mut next = ticket.base().get().clone();
        next.push(value);
        ticket.publish_pinned(next).unwrap()
    };
    let current = append(&head, 2);
    assert!(matches!(
        head.fork_for_replay(seed.version(), &seed),
        Err(StateConflict::Stale { .. })
    ));
    let foreign = seed.fork().pin().unwrap();
    assert_eq!(
        head.fork_for_replay(current.version(), &foreign).err(),
        Some(StateConflict::Foreign)
    );
    let (replay, point) = head.fork_for_replay(current.version(), &seed).unwrap();
    assert!(std::ptr::eq(replay.pin().unwrap().get(), seed.get()));
    assert_eq!(point.parent(), current.version());
    assert_eq!(point.source_epoch(), seed.version().epoch());
    let result = append(&replay, 3);
    // A concurrent writer can even restore the same physical cut. Its
    // epoch still invalidates this attempt, including under a fresh ticket.
    let winner = head
        .reserve(current.version())
        .unwrap()
        .restore(&seed)
        .unwrap();
    assert_eq!(
        head.reserve(&winner)
            .unwrap()
            .promote(&point, &result)
            .err(),
        Some(StateConflict::Stale {
            expected: 1,
            actual: 2
        })
    );
    assert!(std::ptr::eq(head.pin().unwrap().get(), seed.get()));
    let (retry, next) = head.fork_for_replay(&winner, &seed).unwrap();
    let ticket = head.reserve(&winner).unwrap();
    assert_eq!(
        ticket.promote(&next, &result).err(),
        Some(StateConflict::WrongBranch)
    );
    let accepted = head
        .reserve(&winner)
        .unwrap()
        .promote(&next, &append(&retry, 4))
        .unwrap();
    assert_eq!(accepted.get(), &[1, 4]);
    assert_eq!(accepted.version().epoch(), 3);
    assert_eq!(current.get(), &[1, 2]);
    head.revoke();
    assert_eq!(
        head.fork_for_replay(accepted.version(), &seed).err(),
        Some(StateConflict::Revoked)
    );
}

#[test]
fn nested_promotion_checks_every_live_parent_and_keeps_pending_writers() {
    let root = StateHandle::new(0);
    let (a, outer) = root.pin().unwrap().fork_for_promotion();
    let (b, middle) = a.pin().unwrap().fork_for_promotion();
    let (leaf, inner) = b.pin().unwrap().fork_for_promotion();
    let selected = leaf
        .reserve(&leaf.version().unwrap())
        .unwrap()
        .publish_pinned(3)
        .unwrap();
    let reserve = || root.reserve(outer.parent()).unwrap();
    let path = [(&a, &middle), (&b, &inner)];
    // A missing edge, unrelated selection, wrong head or repeated lock
    // cannot establish ancestry, even if all parent payloads are identical.
    assert_eq!(
        reserve().promote_path(&outer, &path[1..], &selected).err(),
        Some(StateConflict::WrongBranch)
    );
    assert_eq!(
        reserve()
            .promote_path(&outer, &path, &a.pin().unwrap())
            .err(),
        Some(StateConflict::WrongBranch)
    );
    for wrong in [&a, &root] {
        let error = reserve()
            .promote_path(&outer, &[(&a, &middle), (wrong, &inner)], &selected)
            .err();
        assert_eq!(
            error,
            Some(StateConflict::PromotionParent {
                index: 1,
                cause: Box::new(StateConflict::Foreign)
            })
        );
    }
    assert_eq!(&root.version().unwrap(), outer.parent());
    let pending = b.reserve(inner.parent()).unwrap();
    let winner = reserve();
    let receipt = winner.receipt();
    let published = winner.promote_path(&outer, &path, &selected).unwrap();
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(published.version().clone()))
    );
    assert!(std::ptr::eq(published.get(), selected.get()));
    assert_eq!(&a.version().unwrap(), middle.parent());
    assert_eq!(&b.version().unwrap(), inner.parent());
    pending.publish(8).unwrap();
    assert_eq!(*root.pin().unwrap().get(), 3);
}

#[test]
fn nested_promotion_rechecks_after_the_storage_guard() {
    struct Pause;
    impl PublicationGuard<Option<Arc<Barrier>>> for Pause {
        type Error = StateConflict;
        fn check(
            _: &Option<Arc<Barrier>>,
            candidate: &Option<Arc<Barrier>>,
        ) -> Result<(), Self::Error> {
            if let Some(gate) = candidate {
                gate.wait();
                gate.wait();
            }
            Ok(())
        }
    }
    for conflict in [
        StateConflict::Stale {
            expected: 0,
            actual: 1,
        },
        StateConflict::Revoked,
        StateConflict::Cancelled,
    ] {
        let gate = Arc::new(Barrier::new(2));
        let root = StateHandle::<_, Pause>::with_guard(Some(gate.clone()));
        let (child, outer) = root.pin().unwrap().fork_for_promotion();
        let (leaf, inner) = child.pin().unwrap().fork_for_promotion();
        let chosen = leaf.pin().unwrap();
        let ticket = root.reserve(outer.parent()).unwrap();
        let receipt = ticket.receipt();
        let cancel = ticket.cancellation();
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| ticket.promote_path(&outer, &[(&child, &inner)], &chosen));
            // The guard must run without holding any of these head locks.
            gate.wait();
            let expected = if conflict == StateConflict::Cancelled {
                cancel.cancel();
                StateConflict::Cancelled
            } else {
                if conflict == StateConflict::Revoked {
                    child.revoke();
                } else {
                    child
                        .reserve(inner.parent())
                        .unwrap()
                        .publish(None)
                        .unwrap();
                }
                StateConflict::PromotionParent {
                    index: 0,
                    cause: Box::new(conflict),
                }
            };
            gate.wait();
            assert_eq!(worker.join().unwrap().err(), Some(expected));
        });
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert_eq!(&root.version().unwrap(), outer.parent());
        root.reserve(outer.parent()).unwrap().publish(None).unwrap();
    }
}

#[test]
fn promotion_requires_both_ends_of_the_exact_fork() {
    let parent = StateHandle::new(String::from("base"));
    let base = parent.pin().unwrap();
    let (child, point) = base.fork_for_promotion();
    let (sibling, other) = base.fork_for_promotion();
    let chosen = child
        .reserve(&child.version().unwrap())
        .unwrap()
        .publish_pinned("selected".into())
        .unwrap();
    let next = child
        .reserve(chosen.version())
        .unwrap()
        .publish("later".into())
        .unwrap();
    let ticket = || parent.reserve(point.parent()).unwrap();
    let wrong = sibling
        .reserve(&sibling.version().unwrap())
        .unwrap()
        .publish_pinned("wrong".into())
        .unwrap();
    assert_eq!(chosen.version().epoch(), wrong.version().epoch());
    assert_eq!(
        ticket().promote(&point, &wrong).err(),
        Some(StateConflict::WrongBranch)
    );
    assert_eq!(
        ticket().promote(&other, &chosen).err(),
        Some(StateConflict::WrongBranch)
    );
    assert_eq!(
        child.reserve(&next).unwrap().promote(&point, &chosen).err(),
        Some(StateConflict::Foreign)
    );
    let cancelled = ticket();
    let receipt = cancelled.receipt();
    assert_eq!(cancelled.cancellation().cancel(), WriteOutcome::Aborted);
    let winner = ticket();
    assert_eq!(
        cancelled.promote(&point, &chosen).err(),
        Some(StateConflict::Cancelled)
    );
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(
        parent.reserve(point.parent()).err(),
        Some(StateConflict::Busy)
    );
    let receipt = winner.receipt();
    let promoted = winner.promote(&point, &chosen).unwrap();
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(promoted.version().clone()))
    );
    assert_eq!(promoted.version().epoch(), 1);
    assert_ne!(promoted.version(), chosen.version());
    assert!(std::ptr::eq(promoted.get(), chosen.get()));
    assert_eq!(child.pin().unwrap().get(), "later");

    // Even restoring the identical backing cannot revive a stale proof.
    let restored = parent
        .reserve(promoted.version())
        .unwrap()
        .restore(&base)
        .unwrap();
    let stale = parent.reserve(&restored).unwrap();
    assert_eq!(
        stale.promote(&point, &chosen).err(),
        Some(StateConflict::Stale {
            expected: 0,
            actual: 2
        })
    );
    assert_eq!(parent.version().unwrap(), restored);
    assert!(std::ptr::eq(base.get(), parent.pin().unwrap().get()));
    drop(parent);
    drop(child);
    drop(promoted);
    assert_eq!(base.try_into_value().ok().as_deref(), Some("base"));
    assert_eq!(chosen.try_into_value().ok().as_deref(), Some("selected"));
    assert_eq!(point.parent().epoch(), 0);
}

#[test]
fn cancellation_racing_a_typed_move_leaves_exactly_one_writer() {
    for i in 0..64 {
        let source = StateHandle::new(i);
        let old = source.pin().unwrap();
        let ticket = source.reserve(old.version()).unwrap();
        let cancel = ticket.cancellation();
        let receipt = ticket.receipt();
        let start = Barrier::new(2);
        let (moved, decision) = std::thread::scope(|s| {
            let worker = s.spawn(|| {
                start.wait();
                cancel.cancel()
            });
            start.wait();
            let result = ticket.publish_into([i, i + 1]);
            (result, worker.join().unwrap())
        });
        assert_eq!(receipt.outcome(), Some(&decision));
        match decision {
            WriteOutcome::Aborted => {
                assert!(matches!(moved, Err(StateConflict::Cancelled)));
                source
                    .reserve(old.version())
                    .unwrap()
                    .publish(i + 1)
                    .unwrap();
            }
            WriteOutcome::Published(version) => {
                let (head, pin) = moved.unwrap();
                assert_eq!(source.version(), Err(StateConflict::Revoked));
                assert_eq!(pin.version(), &version);
                assert_eq!(pin.get(), &[i, i + 1]);
                head.reserve(&version)
                    .unwrap()
                    .publish([i + 1, i + 2])
                    .unwrap();
            }
        }
        assert_eq!(*old.get(), i);
    }
}
