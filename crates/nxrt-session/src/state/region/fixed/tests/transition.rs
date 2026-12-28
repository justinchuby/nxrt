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
        let plan = next.plan_step(head.reserve(old.version())?)?;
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
            .plan_step(head.reserve(old.version())?)?
            .stage(&host, BOTH, &[], &mut [])
            .err()
            .unwrap();
        assert!(err.to_string().contains("2 free banks"), "{err}");
    }
    assert_eq!(source.reads.get(), 0);
    let (mut a, mut b) = ([0; 4], [0; 4]);
    let candidate = next.plan_step(head.reserve(old.version())?)?.stage(
        &host,
        BOTH,
        &[],
        &mut [output(&mut b), output(&mut a)],
    )?;
    assert_eq!((a, b), ([0x01010101; 4], [0x02020202; 4]));
    assert_eq!(source.reads.get(), 1);
    assert!(std::ptr::eq(old.get(), head.pin()?.get()));
    assert_eq!(candidate.publish()?.version().epoch(), 1);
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
    let plan = next.plan_step(head.reserve(old.version())?)?;
    assert_eq!(
        plan.transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 32 }
    );
    assert!(plan.stage(&host, Default::default(), &[], &mut []).is_err());
    let (mut a, mut b) = ([0; 4], [0; 4]);
    let candidate = next.plan_step(head.reserve(old.version())?)?.stage(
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
    drop(candidate);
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
            next.plan_step(ticket)?.submit(&host, BOTH, &[]),
            Err(SessionError::StateConflict(StateConflict::Cancelled))
        ));
        assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    }
    assert_eq!(source.reads.get(), 2);
    let retry = head.reserve(old.version())?;
    let mut values = [[0; 4]; 2];
    let candidate =
        next.plan_step(retry)?
            .stage(&host, BOTH, &[], &mut values.each_mut().map(output))?;
    assert_eq!(candidate.publish()?.version().epoch(), 1);
    Ok(())
}

pub(super) struct Submitted(pub(super) Box<dyn FeedbackSnapshot>);

impl FeedbackDrain for Submitted {
    fn wait_timeout(&self, _: Duration) -> bool {
        true
    }
    fn discard(self: Box<Self>) -> EpResult<()> {
        Ok(())
    }
}

impl FeedbackSubmission for Submitted {
    fn finish(self: Box<Self>, outputs: &mut [TensorMut]) -> EpResult<Box<dyn FeedbackSnapshot>> {
        self.0.read(outputs)?;
        Ok(self.0)
    }

    fn try_into_drain(
        self: Box<Self>,
    ) -> std::result::Result<Box<dyn FeedbackDrain + Send>, Box<dyn FeedbackSubmission>> {
        Err(self)
    }
}

#[test]
fn cancelled_successor_cannot_advance_a_replacement_at_the_same_epoch() -> Result<()> {
    let (first, mut next, source) = pair()?;
    let host = HostTensorAllocator::standalone();
    let head = StateHandle::new(first.origin.version(Box::new(source)));
    let old = head.pin()?;
    let ticket = head.reserve(old.version())?;
    let receipt = ticket.receipt();
    let cancel = ticket.cancellation();
    let mut outputs = [[0; 4]; 2];
    let ready =
        next.plan_step(ticket)?
            .stage(&host, BOTH, &[], &mut outputs.each_mut().map(output))?;
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = head.reserve(old.version())?;
    assert!(matches!(
        ready.publish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let receipt = retry.receipt();
    let retry = next.plan_step(retry)?.into_ticket();
    let pending = next.plan_step(retry)?.submit(&host, BOTH, &[])?;
    assert!(pending.wait_timeout(Duration::ZERO));
    drop(next);
    let ready = pending.finish(&mut outputs.each_mut().map(output))?;
    let staged = ready.with_host_standby(&host, 32)?;
    assert!(receipt.outcome().is_none());
    let committed = staged.publish()?;
    assert_eq!(committed.version().epoch(), 1);
    assert!(committed.host_standby().is_some());
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(committed.version().clone()))
    );
    Ok(())
}

#[test]
fn local_drain_releases_source_before_retirement() -> Result<()> {
    let (first, mut next, source) = pair()?;
    let host = HostTensorAllocator::standalone();
    let weak = Rc::downgrade(&source.reads);
    let head = StateHandle::new(first.origin.version(Box::new(source)));
    let old = head.pin()?;
    let ticket = head.reserve(old.version())?;
    let receipt = ticket.receipt();
    let pending = next.plan_step(ticket)?.submit(&host, BOTH, &[])?;
    let local = pending.cancel_into_drain().err().expect("local only");
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    let replacement = head.reserve(old.version())?;
    let mut outputs = [[42; 4]; 2];
    let cancelled = next.plan_step(replacement)?.submit(&host, BOTH, &[])?;
    cancelled.discard()?;
    let replacement = head.reserve(old.version())?;
    let receipt = replacement.receipt();
    let ready = next
        .plan_step(replacement)?
        .submit(&host, BOTH, &[])?
        .finish(&mut outputs.each_mut().map(output))?;
    assert!(ready.with_host_standby(&host, 31).is_err());
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    // The bridge uploaded an independent input. The local wait must not
    // retain the original writer, its source bank or any future heads.
    drop((head, old));
    assert!(weak.upgrade().is_none());
    assert!(local.wait_timeout(Duration::ZERO));
    local.wait()?;
    Ok(())
}
