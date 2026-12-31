use super::*;
use crate::state::{ResidentTransfer, ResidentTransferLimits};
use std::{cell::Cell, rc::Rc};

const BOTH: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 32,
    device_inputs: 32,
};

#[derive(Default, Clone)]
pub(super) struct Source {
    pub(super) reads: Rc<Cell<usize>>,
    offline: Rc<Cell<bool>>,
    cancel: Rc<Cell<Option<WriteCancellation>>>,
}

impl FeedbackSnapshot for Source {
    fn read(&self, out: &mut [TensorMut]) -> EpResult<()> {
        self.reads.set(self.reads.get() + 1);
        if self.offline.get() {
            return Err(EpError::KernelFailed("source device lost".into()));
        }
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

pub(super) struct Submitted(
    pub(super) Box<dyn FeedbackSnapshot>,
    pub(super) Option<Completion>,
);

impl FeedbackDrain for Submitted {
    fn wait_timeout(&self, _: Duration) -> bool {
        true
    }
    fn discard(self: Box<Self>) -> EpResult<()> {
        Ok(())
    }
}

impl FeedbackSubmission for Submitted {
    fn complete(self: Box<Self>) -> EpResult<CompletedFeedback> {
        if let Some(complete) = self.1 {
            return complete();
        }
        let snapshot = (&*self.0 as &dyn std::any::Any)
            .downcast_ref::<Snapshot>()
            .unwrap()
            .clone();
        Ok(CompletedFeedback {
            state: self.0,
            outputs: Box::new(TestOutputs(Some(snapshot))),
        })
    }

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
fn cancellation_while_settling_never_returns_ready() -> Result<()> {
    let (mut first, mut next, source) = pair()?;
    let head = StateHandle::new(first.origin.version(Box::new(source.clone())));
    let old = head.pin()?;
    let host = HostTensorAllocator::standalone();
    let mut outputs = [host.zeros(Float32, vec![4])?, host.zeros(Float32, vec![4])?];
    for submitted in [false, true] {
        let ticket = head.reserve(old.version())?;
        let receipt = ticket.receipt();
        source.cancel.set(Some(ticket.cancellation()));
        // Stage reads its base, finish reads its successor. Both complete
        // their private output writes before cancelling the original ticket.
        let mut driver = Driver::new(first.storage(), None);
        driver.next_result = Some(Box::new(source.clone()));
        first.kernel = Box::new(driver);
        let plan = first.plan_step(ticket)?;
        let result = if submitted {
            plan.submit_preserving(&host, BOTH, &[], &mut outputs)?
                .finish()
        } else {
            plan.stage_preserving(&host, BOTH, &[], &mut outputs)
        };
        assert!(
            matches!(
                result,
                Err(SessionError::StateConflict(StateConflict::Cancelled))
            ),
            "cancelled provider completion returned the wrong outcome, submitted={submitted}"
        );
        drop(result);
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert!(std::ptr::eq(head.pin()?.get(), old.get()));
        for out in &outputs {
            assert_eq!(out.try_as_host_bytes()?, &[0; 16]);
        }
    }
    assert_eq!(source.reads.get(), 2);
    let limits = ResidentTransferLimits {
        host_staging: 64,
        ..BOTH
    };
    let pin = next
        .plan_step(head.reserve(old.version())?)?
        .submit_preserving(&host, limits, &[], &mut outputs)?
        .finish()?
        .publish()?;
    assert_eq!(pin.version().epoch(), 1);
    assert_eq!(source.reads.get(), 3);
    assert_eq!(outputs[0].try_as_host_bytes()?, &[2; 16]);
    assert_eq!(outputs[1].try_as_host_bytes()?, &[1; 16]);
    Ok(())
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

#[test]
fn recover_from_saved_checkpoint_after_source_loss_and_failed_upload() -> Result<()> {
    let (first, mut next, source) = pair()?;
    let host = HostTensorAllocator::standalone();
    let head = StateHandle::new(first.origin.version(Box::new(source.clone())));
    let original = head.pin()?;
    let saved = original.host_checkpoint(&host, 32)?;
    drop(first);
    source.offline.set(true);
    let reserve = || head.reserve(original.version());
    let mut outputs = [[0; 4]; 2];
    let error = next
        .plan_step(reserve()?)?
        .submit(&host, BOTH, &[])
        .err()
        .unwrap();
    assert!(error.to_string().contains("source device lost"), "{error}");
    assert_eq!(source.reads.get(), 2);

    let (_, mut foreign, _) = pair()?;
    let error = foreign
        .plan_step_from_checkpoint(reserve()?, &saved)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("foreign TensorBundle"),
        "{error}"
    );

    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 32,
    };
    next.kernel = Box::new(Driver::new(
        next.storage(),
        Some(Box::new(|| {
            Err(EpError::KernelFailed("upload fault".into()))
        })),
    ));
    let plan = next.plan_step_from_checkpoint(reserve()?, &saved)?;
    assert_eq!(
        plan.transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 32 }
    );
    assert!(plan.submit(&host, Default::default(), &[]).is_err());
    let error = next
        .plan_step_from_checkpoint(reserve()?, &saved)?
        .submit(&host, limits, &[])
        .err()
        .unwrap();
    assert!(error.to_string().contains("upload fault"), "{error}");
    assert!(std::ptr::eq(head.pin()?.get(), original.get()));

    let pending = next
        .plan_step_from_checkpoint(reserve()?, &saved)?
        .submit(&host, limits, &[])?;
    drop(saved);
    let ready = pending.finish(&mut outputs.each_mut().map(output))?;
    assert_eq!(outputs, [[0x02020202; 4], [0x01010101; 4]]);
    assert!(std::ptr::eq(head.pin()?.get(), original.get()));
    let committed = ready.publish()?;
    assert_eq!(committed.version().epoch(), 1);
    next.check(committed.get())?;
    assert_eq!(source.reads.get(), 2);
    Ok(())
}

#[test]
fn recover_from_replica_uses_only_the_selected_backing() -> Result<()> {
    let (mut first, mut next, source) = pair()?;
    let host = HostTensorAllocator::standalone();
    let head = StateHandle::new(first.origin.version(Box::new(source.clone())));
    let original = head.pin()?;
    let saved = original.host_checkpoint(&host, 32)?;
    let upload = FixedBundleUpload::DeviceOnly { max_bytes: 32 };
    let bridge = first.replicate(&saved, upload)?;
    let retained = first.replicate(&saved, FixedBundleUpload::KeepHost { max_bytes: 32 })?;
    let local = next.replicate(&saved, upload)?;
    drop((first, saved));
    source.offline.set(true);
    let reserve = || head.reserve(original.version());
    let mut outputs = [[0; 4]; 2];
    // Both copies have the opposite slot order. Only one has a standby.
    let plan = next.plan_step_from_replica(reserve()?, &bridge)?;
    assert!(matches!(plan.transfer(), ResidentTransfer::ViaHost { .. }));
    drop(bridge);
    let ready = plan.stage(&host, BOTH, &[], &mut outputs.each_mut().map(output))?;
    assert_eq!(outputs, [[0x02020202; 4], [0x01010101; 4]]);
    drop(ready);
    let plan = next.plan_step_from_replica(reserve()?, &retained)?;
    assert_eq!(
        plan.transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 32 }
    );
    drop(retained);
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 32,
    };
    drop(plan.submit(&host, limits, &[])?);
    assert!(std::ptr::eq(head.pin()?.get(), original.get()));
    let plan = next.plan_step_from_replica(reserve()?, &local)?;
    assert_eq!(plan.transfer(), ResidentTransfer::Shared { bytes: 32 });
    drop(local);
    let step = plan.submit(&host, Default::default(), &[])?;
    outputs = [[0; 4]; 2];
    let committed = step
        .finish(&mut outputs.each_mut().map(output))?
        .publish()?;
    assert_eq!(outputs, [[0x02020202; 4], [0x01010101; 4]]);
    assert_eq!(committed.version().epoch(), 1);
    assert_eq!(source.reads.get(), 1);
    Ok(())
}

#[test]
fn reject_foreign_and_stale_recovery_pins_before_dispatch() -> Result<()> {
    let (first, mut next, source) = pair()?;
    let host = HostTensorAllocator::standalone();
    let head = StateHandle::new(first.origin.version(Box::new(source)));
    let old = head.pin()?;
    let saved = old.host_checkpoint(&host, 32)?;
    let local = next.replicate(&saved, FixedBundleUpload::DeviceOnly { max_bytes: 32 })?;
    let sibling = old.fork();
    let version = sibling.version()?;
    let reserve = || sibling.reserve(&version);
    assert!(matches!(
        next.plan_step_from_checkpoint(reserve()?, &saved),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert!(matches!(
        next.plan_step_from_replica(reserve()?, &local),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    let new = head.reserve(old.version())?.restore(&old)?;
    assert!(matches!(
        next.plan_step_from_checkpoint(head.reserve(&new)?, &saved),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert!(matches!(
        next.plan_step_from_replica(head.reserve(&new)?, &local),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    head.reserve(&new)?.ensure_active()?;
    Ok(())
}

#[test]
fn private_bank_chain_checks_each_bridge_and_commits_only_the_last_step() -> Result<()> {
    let (mut first, mut next, source) = pair()?;
    let host = HostTensorAllocator::standalone();
    let head = StateHandle::new(first.seed(&[view(&[5; 4]), view(&[7; 4])])?);
    let old = head.pin()?;
    let mut start = || -> Result<_> {
        first.kernel = Box::new(Driver {
            next_result: Some(Box::new(source.clone())),
            ..Driver::new(first.storage(), None)
        });
        let ticket = head.reserve(old.version())?;
        let cancel = ticket.cancellation();
        let receipt = ticket.receipt();
        let mut out = [[0; 4]; 2];
        let ready = first.plan_step(ticket)?.stage(
            &host,
            Default::default(),
            &[],
            &mut out.each_mut().map(output),
        )?;
        assert_eq!(out, [[5; 4], [7; 4]]);
        Ok((ready, cancel, receipt))
    };
    let (ready, _, receipt) = start()?;
    let plan = ready.plan_fixed(&mut next)?;
    assert!(matches!(plan.transfer(), ResidentTransfer::ViaHost { .. }));
    assert!(
        plan.submit(
            &host,
            ResidentTransferLimits {
                host_staging: 31,
                ..BOTH
            },
            &[]
        )
        .is_err()
    );
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(source.reads.get(), 0);
    let (ready, _, receipt) = start()?;
    source.offline.set(true);
    let err = ready
        .plan_fixed(&mut next)?
        .submit(&host, BOTH, &[])
        .err()
        .unwrap();
    assert!(err.to_string().contains("source device lost"), "{err}");
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    source.offline.set(false);

    let (ready, cancel, receipt) = start()?;
    source.cancel.set(Some(cancel));
    assert!(matches!(
        ready.into_host(&host, 32),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));

    // Successful readback and upload do not authorize publication if
    // the second provider fails while finishing its accepted submission.
    let (ready, _, receipt) = start()?;
    next.kernel = Box::new(Driver {
        next_result: Some(Box::new(Snapshot(Arc::from([])))),
        ..Driver::new(next.storage(), None)
    });
    let pending = ready.plan_fixed(&mut next)?.submit(&host, BOTH, &[])?;
    assert!(receipt.outcome().is_none());
    let err = pending.finish(&mut []).err().unwrap();
    assert!(err.to_string().contains("read fault"), "{err}");
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));

    let (ready, _, receipt) = start()?;
    let saved = ready.with_host_standby(&host, 32)?;
    source.offline.set(true);
    let reads = source.reads.get();
    let plan = saved.plan_fixed(&mut next)?;
    assert_eq!(
        plan.transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 32 }
    );
    let pending = plan.submit(
        &host,
        ResidentTransferLimits {
            host_staging: 0,
            ..BOTH
        },
        &[],
    )?;
    let mut outputs = [[0; 4]; 2];
    let ready = pending.finish(&mut outputs.each_mut().map(output))?;
    assert_eq!(outputs, [[0x02020202; 4], [0x01010101; 4]]);
    assert_eq!(source.reads.get(), reads);
    assert!(matches!(
        head.reserve(old.version()),
        Err(StateConflict::Busy)
    ));
    assert!(receipt.outcome().is_none());
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let end = ready.publish()?;
    assert_eq!(end.version().epoch(), 1);
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(end.version().clone()))
    );
    assert!(end.host_standby().is_none());
    Ok(())
}

#[test]
fn protected_outputs_share_the_budget_and_commit_with_the_ticket() -> Result<()> {
    let (first, mut next, source) = pair()?;
    let head = StateHandle::new(first.origin.version(Box::new(source.clone())));
    let old = head.pin()?;
    let host = HostTensorAllocator::standalone();
    let mut outputs = [host.zeros(Float32, vec![4])?, host.zeros(Float32, vec![4])?];
    let address = |t: &crate::Tensor| t.try_as_host_bytes().unwrap().as_ptr();
    let original = outputs.each_ref().map(address);
    let unchanged = |outputs: &[crate::Tensor; 2]| {
        assert_eq!(outputs.each_ref().map(address), original);
        for tensor in outputs {
            assert_eq!(tensor.try_as_host_bytes().unwrap(), &[0; 16]);
        }
    };
    let reserve = || head.reserve(old.version());
    let limits = ResidentTransferLimits {
        host_staging: 64,
        ..BOTH
    };
    let err = next
        .plan_step(reserve()?)?
        .submit_preserving(
            &host,
            ResidentTransferLimits {
                host_staging: 63,
                ..limits
            },
            &[],
            &mut outputs,
        )
        .err()
        .unwrap();
    assert!(err.to_string().contains("64 Host staging bytes"), "{err}");
    // An invalid public descriptor must not expand the initialized prefix
    // or allow a submission before validation of the last output.
    outputs[1].shape[0] = 5;
    assert!(matches!(
        next.plan_step(reserve()?)?
            .submit_preserving(&host, limits, &[], &mut outputs),
        Err(SessionError::FixedOutputStaging { index: 1, .. })
    ));
    outputs[1].shape[0] = 4;
    let (cpu, _, _, memory) = crate::host_tensor_tests::fixture(16);
    let small = HostTensorAllocator::new(cpu)?;
    assert!(matches!(
        next.plan_step(reserve()?)?
            .stage_preserving(&small, limits, &[], &mut outputs),
        Err(SessionError::FixedOutputStaging { index: 1, .. })
    ));
    assert_eq!(memory.retained_bytes(), 0);
    assert_eq!(source.reads.get(), 0);
    unchanged(&outputs);

    let ticket = reserve()?;
    let cancel = ticket.cancellation();
    let ready = next
        .plan_step(ticket)?
        .stage_preserving(&host, limits, &[], &mut outputs)?;
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = reserve()?;
    assert!(matches!(
        ready.publish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    unchanged(&outputs);
    let pending = next
        .plan_step(retry)?
        .submit_preserving(&host, limits, &[], &mut outputs)?;
    assert!(pending.wait_timeout(Duration::ZERO));
    assert!(pending.finish()?.with_host_standby(&host, 31).is_err());
    unchanged(&outputs);
    assert!(std::ptr::eq(old.get(), head.pin()?.get()));

    let pending =
        next.plan_step(reserve()?)?
            .submit_preserving(&host, limits, &[], &mut outputs)?;
    pending.discard()?;
    unchanged(&outputs);
    let pending =
        next.plan_step(reserve()?)?
            .submit_preserving(&host, limits, &[], &mut outputs)?;
    let drain = pending.cancel_into_drain().err().unwrap();
    unchanged(&outputs);
    let retry = reserve()?;
    drain.wait()?;
    let ready = next
        .plan_step(retry)?
        .submit_preserving(&host, limits, &[], &mut outputs)?
        .finish()?
        .with_host_standby(&host, 32)?;
    let published = ready.publish()?;
    assert_eq!(published.version().epoch(), 1);
    assert!(published.host_standby().is_some());
    assert_eq!(outputs[0].try_as_host_bytes()?, &[2; 16]);
    assert_eq!(outputs[1].try_as_host_bytes()?, &[1; 16]);
    Ok(())
}

#[test]
fn protected_outputs_discard_partial_provider_writes_and_move_the_host_writer() -> Result<()> {
    struct Partial(WriteCancellation);
    impl FeedbackSnapshot for Partial {
        fn read(&self, out: &mut [TensorMut]) -> EpResult<()> {
            nxrt_ep_api::tensor::host::write_dense_bytes(&mut out[0], &[9; 16])?;
            assert_eq!(self.0.cancel(), WriteOutcome::Aborted);
            Err(EpError::KernelFailed("second output failed".into()))
        }
    }
    let (first, mut next, source) = pair()?;
    let host = HostTensorAllocator::standalone();
    let head = StateHandle::new(first.origin.version(Box::new(source)));
    let saved = head.pin()?.host_checkpoint(&host, 32)?;
    let writer = saved.take_over_fixed(&head)?;
    let reserve = || writer.reserve(saved.version());
    let mut outputs = [host.zeros(Float32, vec![4])?, host.zeros(Float32, vec![4])?];
    let mut driver = Driver::new(next.storage(), None);
    let ticket = reserve()?;
    driver.next_result = Some(Box::new(Partial(ticket.cancellation())));
    next.kernel = Box::new(driver);
    let failed = next
        .plan_step_from_host(ticket)?
        .submit_preserving(&host, BOTH, &[], &mut outputs)?
        .finish()
        .err()
        .unwrap();
    assert!(
        failed.to_string().contains("second output failed"),
        "{failed}"
    );
    assert_eq!(outputs[0].try_as_host_bytes()?, &[0; 16]);
    assert_eq!(outputs[1].try_as_host_bytes()?, &[0; 16]);
    assert!(std::ptr::eq(writer.pin()?.get(), saved.get()));
    let ready =
        next.plan_step_from_host(reserve()?)?
            .stage_preserving(&host, BOTH, &[], &mut outputs)?;
    let (new, published) = ready.publish_to_fixed()?;
    assert_eq!(new.version()?, *published.version());
    assert_eq!(writer.version(), Err(StateConflict::Revoked));
    assert_eq!(outputs[0].try_as_host_bytes()?, &[2; 16]);
    assert_eq!(outputs[1].try_as_host_bytes()?, &[1; 16]);
    Ok(())
}
