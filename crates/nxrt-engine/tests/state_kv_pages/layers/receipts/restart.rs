//! The workflow owns the journal. Simulate process loss between completed
//! writes by dropping all in-process resources and reopening the files.
use super::*;
use std::{fs, path::Path};

#[test]
fn restart_closes_all_issued_numbers_including_pending_and_skipped() -> anyhow::Result<()> {
    let old = StateHandle::new(0);
    let request = key(&old, 42);
    let mut original = OperationWindow::<()>::new(NonZeroUsize::MIN);
    let (pending, _) = original.reserve(&old, &request)?;
    drop((original, old, pending));

    let head = StateHandle::new(0);
    let mut window = OperationWindow::<()>::resume_after(NonZeroUsize::MIN, 42);
    for stale in [request, key(&head, 42), key(&head, 41)] {
        let unknown = Some(OperationError::Unknown(stale.number));
        assert_eq!(window.recover(&stale).err(), unknown);
        assert_eq!(window.reserve(&head, &stale).err(), unknown);
    }
    let next = key(&head, 43);
    let (ticket, _) = window.reserve(&head, &next)?;
    ticket.publish(1)?;
    let OperationOutcome::Committed { receipt, .. } = window.recover(&next)? else {
        panic!("new operation failed")
    };
    window.retire(&next, &receipt)?;
    assert_eq!(
        window.reserve(&head, &key(&head, 42)).err(),
        Some(OperationError::Unknown(42))
    );

    let mut exhausted = OperationWindow::<()>::resume_after(NonZeroUsize::MIN, u64::MAX);
    for n in [0, u64::MAX] {
        assert_eq!(
            exhausted.reserve(&head, &key(&head, n)).err(),
            Some(OperationError::Unknown(n))
        );
    }
    Ok(())
}

// A non-idempotent edit. The mock service can authoritatively report
// whether a call has executed after the old worker has stopped.
fn edit(path: &Path) -> std::io::Result<()> {
    use std::io::Write;
    fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?
        .write_all(b"edit")
}

#[derive(PartialEq, Eq, Debug)]
enum Delivery {
    Uncertain,
    Ready(String),
    Acknowledged,
}

fn reconcile(dir: &Path, online: bool) -> anyhow::Result<Delivery> {
    let call = fs::read_to_string(dir.join("intent"))?;
    let result = dir.join("result");
    if dir.join("ack").try_exists()? {
        return Ok(Delivery::Acknowledged);
    }
    if !result.try_exists()? {
        if !online {
            return Ok(Delivery::Uncertain);
        }
        let remote = dir.join(call);
        if !remote.try_exists()? {
            edit(&remote)?;
        }
        fs::copy(remote, &result)?;
    }
    Ok(Delivery::Ready(fs::read_to_string(result)?))
}

#[test]
fn restart_reconciles_an_external_edit_without_blind_redelivery() -> anyhow::Result<()> {
    enum Cut {
        Intent,
        Effect,
        Result,
        Ack,
    }
    for cut in [Cut::Intent, Cut::Effect, Cut::Result, Cut::Ack] {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let remote = dir.join("call-42");
        let pool = store(8, 2)?;
        {
            let layers = stack(&pool)?;
            let head = layers.start(0u32)?;
            let mut window = OperationWindow::new(NonZeroUsize::MIN);
            let request = operation(&head, 42, b"edit-v1");
            fs::write(dir.join("issued"), request.number.to_string())?;
            let (ticket, slot) = window.reserve(&head, &request)?;
            slot.stage("call-42")?;
            append(&layers, ticket, &[1])?;
            let OperationOutcome::Committed {
                result: Some(call), ..
            } = window.recover(&request)?
            else {
                panic!("cannot dispatch an uncommitted request")
            };
            fs::write(dir.join("intent"), *call)?;
            if !matches!(cut, Cut::Intent) {
                edit(&remote)?;
            }
            if matches!(cut, Cut::Result | Cut::Ack) {
                fs::copy(&remote, dir.join("result"))?;
            }
            if matches!(cut, Cut::Ack) {
                fs::write(dir.join("ack"), [])?;
            }
        }
        assert_eq!(pool.live_page_counts()?, (0, 0));
        let issued = fs::read_to_string(dir.join("issued"))?.parse()?;
        let mut window = OperationWindow::<&str>::resume_after(NonZeroUsize::MIN, issued);
        let head = stack(&pool)?.start(0u32)?;
        let retry = operation(&head, 42, b"edit-v1");
        assert_eq!(
            window.reserve(&head, &retry).err(),
            Some(OperationError::Unknown(42))
        );

        let ready = Delivery::Ready("edit".into());
        match cut {
            Cut::Intent | Cut::Effect => {
                assert_eq!(reconcile(dir, false)?, Delivery::Uncertain);
                assert_eq!(remote.try_exists()?, matches!(cut, Cut::Effect));
            }
            Cut::Result => assert_eq!(reconcile(dir, false)?, ready),
            Cut::Ack => assert_eq!(reconcile(dir, false)?, Delivery::Acknowledged),
        }
        if !matches!(cut, Cut::Ack) {
            assert_eq!(reconcile(dir, true)?, ready);
            fs::write(dir.join("ack"), [])?;
        }
        assert_eq!(reconcile(dir, true)?, Delivery::Acknowledged);
        assert_eq!(fs::read(remote)?, b"edit");
    }
    Ok(())
}
