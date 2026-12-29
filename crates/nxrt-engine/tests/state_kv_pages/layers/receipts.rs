//! The reply can disappear after commit. Only the exact receipt authorizes
//! replaying a result. The window must not keep a paged model alive.
use super::*;
use nxrt_engine::operation::{OperationError, OperationKey, OperationOutcome, OperationWindow};
use nxrt_session::state::StateHandle;
use sha2::{Digest, Sha256};

fn key<T>(head: &StateHandle<T>, number: u64) -> OperationKey {
    operation(head, number, b"fixture")
}

fn operation<T>(head: &StateHandle<T>, number: u64, inputs: &[u8]) -> OperationKey {
    OperationKey {
        number,
        expected: head.version().unwrap(),
        input_digest: Sha256::digest(inputs).into(),
    }
}

#[test]
fn lost_reply_survives_another_commit_and_teardown_without_reexecuting() -> anyhow::Result<()> {
    let pool = store(8, 2)?;
    let layers = stack(&pool)?;
    let head = layers.start(0u32)?;
    let mut window = OperationWindow::new(2.try_into()?);
    let first = operation(&head, 1, b"two-layer-fp32/v1;rows=1,3,5;accept=2");
    let (ticket, slot) = window.reserve(&head, &first)?;
    let mut executions = 0;
    let mut run = |step: &mut PagedLayerStep<'_>, carry: &u32, &token: &u32| {
        executions += 1;
        read(step, 0, &[token as f32, 1.])?;
        let row = read(step, 1, &[token as f32, 2., 3.])?;
        Ok((carry + token, row))
    };
    let proposal = layers.stage(ticket, &[1, 3, 5], &mut run)?;
    let expected = proposal.outputs()[1].clone();
    let committed = proposal.publish_prefix_with(2.try_into()?, |carry, accepted| {
        assert_eq!(*carry, 4);
        slot.stage(accepted.last().unwrap().clone())?;
        // Waiting for an acknowledgement must neither expose an uncommitted
        // result nor cancel the candidate.
        assert!(matches!(window.recover(&first)?, OperationOutcome::Pending));
        Ok(())
    })?;
    let version = committed.version().clone();
    drop(committed); // lose the response
    assert_eq!(
        window.reserve(&head, &first).err(),
        Some(OperationError::Recorded(1))
    );
    let second = operation(&head, 2, b"two-layer-fp32/v1;rows=7;accept=1");
    let (ticket, reply) = window.reserve(&head, &second)?;
    let next = layers.stage(ticket, &[7], &mut run)?.publish_prefix_with(
        NonZeroUsize::MIN,
        |_, rows| {
            reply.stage(rows[0].clone())?;
            Ok(())
        },
    )?;
    assert_eq!(*next.get().carry(), 11);
    assert_ne!(next.version(), &version);
    assert_eq!(
        window.reserve(&head, &first).err(),
        Some(OperationError::Recorded(1))
    );
    assert_eq!(executions, 4);
    let OperationOutcome::Committed { receipt: newer, .. } = window.recover(&second)? else {
        panic!("missing second result")
    };
    assert_eq!(
        window.retire(&first, &newer),
        Err(OperationError::WrongAttempt(1))
    );
    drop((head, next, layers));
    assert_eq!(pool.live_page_counts()?, (0, 0));
    let OperationOutcome::Committed {
        receipt,
        version: found,
        result: Some(row),
    } = window.recover(&first)?
    else {
        panic!("lost the original committed row")
    };
    assert_eq!(found, version);
    assert_eq!(*row, expected);
    window.retire(&first, &receipt)?;
    assert_eq!(
        window.recover(&first).err(),
        Some(OperationError::Unknown(1))
    );
    assert_eq!(Arc::strong_count(&row), 1);
    Ok(())
}

#[test]
fn delayed_retirement_cannot_erase_a_second_abort() -> anyhow::Result<()> {
    let head = StateHandle::new(0);
    let request = key(&head, 7);
    let mut window = OperationWindow::<u32>::new(NonZeroUsize::MIN);
    let (first, _) = window.reserve(&head, &request)?;
    drop(first);
    let OperationOutcome::Aborted(delayed) = window.recover(&request)? else {
        panic!("missing original abort")
    };
    let (second, _) = window.reserve(&head, &request)?;
    assert!(matches!(
        window.recover(&request)?,
        OperationOutcome::Pending
    ));
    assert_eq!(
        window.retire(&request, &delayed),
        Err(OperationError::WrongAttempt(7))
    );
    drop(second);
    assert_eq!(
        window.retire(&request, &delayed),
        Err(OperationError::WrongAttempt(7))
    );
    let OperationOutcome::Aborted(current) = window.recover(&request)? else {
        panic!("stale acknowledgement erased the retry")
    };
    window.retire(&request, &current)?;
    assert_eq!(
        window.recover(&request).err(),
        Some(OperationError::Unknown(7))
    );
    Ok(())
}

#[test]
fn retries_are_attempt_scoped_and_never_infer_success_from_stale() -> anyhow::Result<()> {
    let head = StateHandle::new(0);
    let request = key(&head, 7);
    let mut window = OperationWindow::<u32>::new(NonZeroUsize::MIN);
    let (first, old) = window.reserve(&head, &request)?;
    let cancelled = first.cancellation();
    assert!(matches!(
        window.recover(&request)?,
        OperationOutcome::Pending
    ));
    assert_eq!(
        window.reserve(&head, &request).err(),
        Some(OperationError::Recorded(7))
    );
    let foreign = key(&head.pin()?.fork(), 7);
    let mut changed = request.clone();
    changed.input_digest[0] ^= 1;
    for invalid in [&foreign, &changed] {
        assert_eq!(
            window.recover(invalid).err(),
            Some(OperationError::Conflict(7))
        );
        assert_eq!(
            window.reserve(&head, invalid).err(),
            Some(OperationError::Conflict(7))
        );
    }
    assert_eq!(cancelled.cancel(), WriteOutcome::Aborted);
    assert!(matches!(
        window.recover(&request)?,
        OperationOutcome::Aborted(_)
    ));
    let (retry, staged) = window.reserve(&head, &request)?;
    assert_eq!(old.stage(11), Err(OperationError::Resolved));
    assert_eq!(first.publish(11), Err(StateConflict::Cancelled));
    staged.stage(22)?;
    drop(retry);
    let OperationOutcome::Aborted(previous) = window.recover(&request)? else {
        panic!("missing abort before the final retry")
    };
    let (winner, late) = window.reserve(&head, &request)?;
    let committed = winner.publish(33)?;
    assert_eq!(late.stage(33), Err(OperationError::Resolved));
    let OperationOutcome::Committed {
        version,
        result: None,
        receipt,
    } = window.recover(&request)?
    else {
        panic!("expected a commit without a result")
    };
    assert_eq!(version, committed);
    assert_eq!(
        window.reserve(&head, &key(&head, 8)).err(),
        Some(OperationError::Full)
    );
    assert_eq!(
        window.retire(&request, &previous),
        Err(OperationError::WrongAttempt(7))
    );
    window.retire(&request, &receipt)?;
    assert_eq!(
        window.reserve(&head, &key(&head, 7)).err(),
        Some(OperationError::Unknown(7))
    );
    let unseen = OperationKey {
        number: 8,
        ..request
    };
    assert!(matches!(
        window.reserve(&head, &unseen),
        Err(OperationError::State(StateConflict::Stale { .. }))
    ));
    assert_eq!(
        window.recover(&unseen).err(),
        Some(OperationError::Unknown(8))
    );
    let fresh = key(&head, 8);
    let (ticket, _unused) = window.reserve(&head, &fresh)?;
    drop(ticket);
    let OperationOutcome::Aborted(receipt) = window.recover(&fresh)? else {
        panic!("expected an abort")
    };
    window.retire(&fresh, &receipt)?;
    Ok(())
}

// Normal callers stage before commit. If an independent worker races that
// boundary, every observer must still see one stable answer, even for None.
#[test]
fn publication_cannot_gain_a_late_result_after_recovery() -> anyhow::Result<()> {
    use std::sync::Barrier;
    let head = StateHandle::new(0u32);
    let mut window = OperationWindow::new(NonZeroUsize::MIN);
    for i in 1..=32u32 {
        let request = key(&head, i.into());
        let (ticket, slot) = window.reserve(&head, &request)?;
        let barrier = Barrier::new(2);
        let (committed, first, staged) = std::thread::scope(|scope| {
            let gate = &barrier;
            let worker = scope.spawn(move || {
                gate.wait();
                slot.stage(i)
            });
            barrier.wait();
            let version = ticket.publish(i).unwrap();
            let first = window.recover(&request).unwrap();
            (version, first, worker.join().unwrap())
        });
        let expected = match staged {
            Ok(()) => Some(i),
            Err(OperationError::Resolved) => None,
            other => panic!("unexpected stage outcome {other:?}"),
        };
        let OperationOutcome::Committed { receipt, .. } = &first else {
            panic!("missing first observation")
        };
        for observation in [&first, &window.recover(&request)?] {
            let OperationOutcome::Committed {
                version, result, ..
            } = observation
            else {
                panic!("missing terminal outcome")
            };
            assert_eq!(version, &committed);
            assert_eq!(result.as_deref().copied(), expected);
        }
        window.retire(&request, receipt)?;
    }
    Ok(())
}

fn append(
    layers: &PagedLayers,
    ticket: nxrt_session::state::WriteTicket<PagedBundle<u32>>,
    tokens: &[u32],
) -> anyhow::Result<VersionPin<PagedBundle<u32>>> {
    layers
        .stage(ticket, tokens, |step, carry, &x| {
            read(step, 0, &[x as f32, 1.])?;
            read(step, 1, &[x as f32, 2., 3.])?;
            Ok((carry + x, ()))
        })?
        .publish_prefix(tokens.len().try_into()?)
}

#[path = "receipts/restart.rs"]
mod restart;

#[test]
fn memory_waiter_revalidates_its_original_version_after_another_call_commits() -> anyhow::Result<()>
{
    // Ten two-row commits fill ten pages. Another request temporarily owns the last two.
    let pool = store(12, 0)?;
    let layers = stack_with_capacity(&pool, 32)?;
    let head = layers.start(0u32)?;
    for _ in 0..10 {
        append(&layers, head.reserve(&head.version()?)?, &[1, 1])?;
    }
    let blocker = layers.start(0u32)?;
    append(&layers, blocker.reserve(&blocker.version()?)?, &[2; 4])?;
    assert_eq!(pool.live_page_counts()?, (12, 0));
    let waiting = operation(&head, 1, b"two-layer-fp32/v1;rows=3;accept=1");
    assert_eq!(waiting.expected.epoch(), 10);
    let mut window = OperationWindow::<u32>::new(NonZeroUsize::MIN);
    let (ticket, response) = window.reserve(&head, &waiting)?;
    let failure = append(&layers, ticket, &[3]).err().expect("pool full");
    assert!(
        matches!(
            failure.downcast_ref::<nxrt_kv::KvError>(),
            Some(nxrt_kv::KvError::OutOfMemory { .. })
        ),
        "{failure:#}"
    );
    assert!(matches!(
        window.recover(&waiting)?,
        OperationOutcome::Aborted(_)
    ));

    // Release pressure. Another writer wins before the queued retry wakes.
    drop(blocker);
    assert_eq!(pool.live_page_counts()?, (10, 0));
    let winner = head.reserve(&waiting.expected)?;
    assert_eq!(
        window.reserve(&head, &waiting).err(),
        Some(OperationError::State(StateConflict::Busy))
    );
    let committed = append(&layers, winner, &[5])?;
    assert_eq!(pool.live_page_counts()?, (11, 0));
    assert_eq!(
        window.reserve(&head, &waiting).err(),
        Some(OperationError::State(StateConflict::Stale {
            expected: 10,
            actual: 11
        }))
    );
    assert_eq!(response.stage(3), Err(OperationError::Resolved));
    assert!(matches!(
        window.recover(&waiting)?,
        OperationOutcome::Aborted(_)
    ));
    assert_eq!(*committed.get().carry(), 25);
    assert_eq!(committed.get().rows(), 21);
    assert_eq!(head.version()?, *committed.version());
    drop((head, committed));
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn delayed_tool_result_needs_its_original_cut_even_after_slot_reuse() -> anyhow::Result<()> {
    let pool = store(4, 2)?;
    let layers = stack(&pool)?;
    let mut slot = layers.start(0u32)?;
    let retained = append(&layers, slot.reserve(&slot.version()?)?, &[1])?;
    let request = operation(&slot, 42, b"two-layer-fp32/v1;tool-result=9");
    let mut window = OperationWindow::<u32>::new(NonZeroUsize::MIN);

    // A new user edit supersedes the outstanding tool input.
    append(&layers, slot.reserve(&request.expected)?, &[2])?;
    assert_eq!(
        window.reserve(&slot, &request).err(),
        Some(OperationError::State(StateConflict::Stale {
            expected: 1,
            actual: 2
        }))
    );
    assert_eq!(
        window.recover(&request).err(),
        Some(OperationError::Unknown(42))
    );

    // The caller explicitly retained a snapshot. Reconcile on its fork,
    // leaving the edited history alone.
    let branch = retained.fork();
    let alternative = append(&layers, branch.reserve(&branch.version()?)?, &[9])?;
    assert_eq!(*alternative.get().carry(), 10);
    assert_eq!(*slot.pin()?.get().carry(), 3);
    assert_eq!(
        alternative.get().export()?.layers[0].value,
        [1., 1., 9., 1.]
    );
    assert_eq!(
        slot.pin()?.get().export()?.layers[0].value,
        [1., 1., 2., 1.]
    );
    drop((alternative, branch, retained));

    // A version alone must leave no pages behind. Even at the same numeric
    // epoch, the replacement has a different generation.
    slot.revoke();
    assert_eq!(pool.live_page_counts()?, (0, 0));
    assert_eq!(
        window.reserve(&slot, &request).err(),
        Some(OperationError::State(StateConflict::Revoked))
    );
    slot = layers.start(0u32)?;
    append(&layers, slot.reserve(&slot.version()?)?, &[7])?;
    assert_eq!(slot.version()?.epoch(), request.expected.epoch());
    assert_eq!(
        window.reserve(&slot, &request).err(),
        Some(OperationError::State(StateConflict::Foreign))
    );
    assert_eq!(*slot.pin()?.get().carry(), 7);
    drop(slot);
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}
