//! The reply can disappear after commit. Only the exact receipt authorizes
//! replaying a result. The window must not keep a paged model alive.
use super::*;
use nxrt_engine::operation::{OperationError, OperationKey, OperationOutcome, OperationWindow};
use nxrt_session::state::StateHandle;
use sha2::{Digest, Sha256};

fn key<T>(head: &StateHandle<T>, number: u64) -> OperationKey {
    OperationKey {
        number,
        expected: head.version().unwrap(),
        input_digest: Sha256::digest(b"two-layer-fp32/v1;rows=1,3,5;accept=2").into(),
    }
}

#[test]
fn lost_reply_survives_another_commit_and_teardown_without_reexecuting() -> anyhow::Result<()> {
    let pool = store(8, 2)?;
    let layers = stack(&pool, StateEncoding::ExperimentalV1)?;
    let head = layers.start(0u32)?;
    let mut window = OperationWindow::new(2.try_into()?);
    let first = key(&head, 1);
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
    let second = key(&head, 2);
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
    assert_eq!(
        window.retire(&first, &WriteOutcome::Published(next.version().clone())),
        Err(OperationError::WrongOutcome(1))
    );
    drop((head, next, layers));
    assert_eq!(pool.live_page_counts()?, (0, 0));
    let OperationOutcome::Committed {
        version: found,
        result: Some(row),
    } = window.recover(&first)?
    else {
        panic!("lost the original committed row")
    };
    assert_eq!(found, version);
    assert_eq!(*row, expected);
    window.retire(&first, &WriteOutcome::Published(found))?;
    assert_eq!(
        window.recover(&first).err(),
        Some(OperationError::Unknown(1))
    );
    assert_eq!(Arc::strong_count(&row), 1);
    Ok(())
}

#[test]
fn retries_are_attempt_scoped_and_never_infer_success_from_stale() -> anyhow::Result<()> {
    let head = StateHandle::new(0);
    let request = key(&head, 7);
    let mut window = OperationWindow::<u32>::new(NonZeroUsize::MIN);
    let (first, old) = window.reserve(&head, &request)?;
    let cancelled = first.cancellation();
    assert_eq!(
        window.retire(&request, &WriteOutcome::Aborted),
        Err(OperationError::Pending(7))
    );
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
        OperationOutcome::Aborted
    ));
    let (retry, staged) = window.reserve(&head, &request)?;
    assert_eq!(old.stage(11), Err(OperationError::Resolved));
    assert_eq!(first.publish(11), Err(StateConflict::Cancelled));
    staged.stage(22)?;
    drop(retry);
    assert!(matches!(
        window.recover(&request)?,
        OperationOutcome::Aborted
    ));
    let (winner, late) = window.reserve(&head, &request)?;
    let committed = winner.publish(33)?;
    assert_eq!(late.stage(33), Err(OperationError::Resolved));
    assert!(
        matches!(window.recover(&request)?, OperationOutcome::Committed { version, result: None } if version == committed)
    );
    assert_eq!(
        window.reserve(&head, &key(&head, 8)).err(),
        Some(OperationError::Full)
    );
    assert_eq!(
        window.retire(&request, &WriteOutcome::Aborted),
        Err(OperationError::WrongOutcome(7))
    );
    window.retire(&request, &WriteOutcome::Published(committed))?;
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
    window.retire(&fresh, &WriteOutcome::Aborted)?;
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
        for observation in [first, window.recover(&request)?] {
            let OperationOutcome::Committed { version, result } = observation else {
                panic!("missing terminal outcome")
            };
            assert_eq!(version, committed);
            assert_eq!(result.as_deref().copied(), expected);
        }
        window.retire(&request, &WriteOutcome::Published(committed))?;
    }
    Ok(())
}
