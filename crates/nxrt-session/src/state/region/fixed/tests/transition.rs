use super::*;
use crate::state::{ResidentTransfer, ResidentTransferLimits};
use std::{cell::Cell, rc::Rc};

const BOTH: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 32,
    device_inputs: 32,
};

#[derive(Default, Clone)]
struct Source {
    reads: Rc<Cell<usize>>,
    cancel: Rc<Cell<Option<WriteCancellation>>>,
}

impl FeedbackSnapshot for Source {
    fn read(&self, out: &mut [TensorMut]) -> EpResult<()> {
        self.reads.set(self.reads.get() + 1);
        for (t, value) in out.iter_mut().zip([1, 2]) {
            nxrt_ep_api::tensor::host::write_dense_bytes(t, &[value; 16])?;
        }
        if let Some(cancel) = self.cancel.take() {
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        }
        Ok(())
    }
}

fn pair() -> Result<(FixedBundleProgram, FixedBundleProgram, Source)> {
    let owner = BundleOwner::new();
    let bindings = ["a", "b"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner: &owner,
    });
    Ok((
        bound(&["a", "b"], &bindings)?,
        bound(&["b", "a"], &bindings)?,
        Source::default(),
    ))
}

#[test]
fn admit_complete_bridge_before_read_and_reorder_by_name() -> Result<()> {
    let (first, mut next, source) = pair()?;
    let head = StateHandle::new(first.origin.version(Box::new(source.clone())));
    let host = HostTensorAllocator::standalone();
    let old = head.pin()?;
    let ticket = head.reserve(old.version())?;
    for limits in [
        ResidentTransferLimits {
            host_staging: 31,
            ..BOTH
        },
        ResidentTransferLimits {
            device_inputs: 31,
            ..BOTH
        },
    ] {
        let plan = next.plan_step(&ticket)?;
        assert_eq!(
            plan.transfer(),
            ResidentTransfer::ViaHost {
                bytes_per_direction: 32,
                peak_staging_bytes: 32,
            }
        );
        let err = plan.stage(&host, limits, &[], &mut []).err().unwrap();
        assert!(err.to_string().contains("32 Host staging bytes"), "{err}");
    }
    let mut driver = Driver::new(next.storage(), None);
    driver.reports = vec![
        FeedbackAvailability {
            free_banks: 1,
            free_lanes: 1,
        },
        FeedbackAvailability {
            free_banks: 2,
            free_lanes: 0,
        },
    ]
    .into_iter();
    next.kernel = Box::new(driver);
    for _ in 0..2 {
        let err = next
            .plan_step(&ticket)?
            .stage(&host, BOTH, &[], &mut [])
            .err()
            .unwrap();
        assert!(err.to_string().contains("2 free banks"), "{err}");
    }
    assert_eq!(source.reads.get(), 0);
    let (mut a, mut b) = ([0; 4], [0; 4]);
    let candidate =
        next.plan_step(&ticket)?
            .stage(&host, BOTH, &[], &mut [output(&mut b), output(&mut a)])?;
    assert_eq!((a, b), ([0x01010101; 4], [0x02020202; 4]));
    assert_eq!(source.reads.get(), 1);
    assert!(std::ptr::eq(old.get(), head.pin()?.get()));
    assert_eq!(ticket.publish(candidate)?.epoch(), 1);
    next.check(head.pin()?.get())?;
    Ok(())
}

#[test]
fn reuse_committed_checkpoint_without_read_or_host_staging() -> Result<()> {
    let (first, mut next, source) = pair()?;
    let host = HostTensorAllocator::standalone();
    let head = StateHandle::new(
        first
            .origin
            .version(Box::new(source.clone()))
            .with_host_standby(&host, 32)?,
    );
    let old = head.pin()?;
    let ticket = head.reserve(old.version())?;
    let plan = next.plan_step(&ticket)?;
    assert_eq!(
        plan.transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 32 }
    );
    assert!(plan.stage(&host, Default::default(), &[], &mut []).is_err());
    let (mut a, mut b) = ([0; 4], [0; 4]);
    let candidate = next.plan_step(&ticket)?.stage(
        &host,
        ResidentTransferLimits {
            host_staging: 0,
            ..BOTH
        },
        &[],
        &mut [output(&mut b), output(&mut a)],
    )?;
    assert_eq!((a, b), ([0x01010101; 4], [0x02020202; 4]));
    assert_eq!(source.reads.get(), 1);
    drop((ticket, candidate));
    assert!(std::ptr::eq(old.get(), head.pin()?.get()));
    Ok(())
}

#[test]
fn cancellation_during_read_or_upload_stops_before_forward() -> Result<()> {
    let (first, mut next, source) = pair()?;
    let host = HostTensorAllocator::standalone();
    let head = StateHandle::new(first.origin.version(Box::new(source.clone())));
    let old = head.pin()?;
    for during_read in [true, false] {
        let ticket = head.reserve(old.version())?;
        if during_read {
            source.cancel.set(Some(ticket.cancellation()));
        }
        let cancel = ticket.cancellation();
        next.kernel = Box::new(Driver::new(
            next.storage(),
            Some(Box::new(move || {
                assert!(!during_read, "cancelled read triggered an upload");
                assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
                Ok(())
            })),
        ));
        assert!(matches!(
            next.plan_step(&ticket)?.submit(&host, BOTH, &[]),
            Err(SessionError::StateConflict(StateConflict::Cancelled))
        ));
        assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    }
    assert_eq!(source.reads.get(), 2);
    let retry = head.reserve(old.version())?;
    let mut values = [[0; 4]; 2];
    let candidate =
        next.plan_step(&retry)?
            .stage(&host, BOTH, &[], &mut values.each_mut().map(output))?;
    assert_eq!(retry.publish(candidate)?.epoch(), 1);
    Ok(())
}
