use super::*;

const COPY: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 16,
    device_inputs: 20,
};

fn ready(primary: &Fixture, ticket: ResidentTicket) -> ReadyResidentStep {
    primary
        .plan
        .warmup(ticket, &[], &mut primary.outputs(), 65536)
        .unwrap()
}

#[test]
fn standby_checks_cost_identity_and_decision_before_copying() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("admit-primary", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("admit-backup", "growth-target", &group, &spec, 2);
    let (_c, c) = fixture("admit-wrong", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let original = head.pin().unwrap();
    let candidate = || ready(&a, reserve(&head));
    let step = candidate();
    assert_eq!(
        step.standby_transfer(&b.plan).unwrap(),
        ResidentTransfer::ViaHost {
            bytes_per_direction: 20,
            peak_staging_bytes: 16,
        }
    );
    assert!(
        step.standby_transfer(&c.plan)
            .unwrap_err()
            .to_string()
            .contains("shape")
    );
    assert!(
        step.publish_with_standby(&b.plan, Default::default(), |_| Ok(StateDecision::Abort))
            .unwrap()
            .is_none()
    );
    let error = candidate()
        .publish_with_standby(&a.plan, COPY, |_| Ok(StateDecision::Publish))
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("shares the candidate runtime"),
        "{error}"
    );
    for (host_staging, device_inputs) in [(15, 20), (16, 19)] {
        let err = candidate()
            .publish_with_standby(
                &b.plan,
                ResidentTransferLimits {
                    host_staging,
                    device_inputs,
                },
                |_| Ok(StateDecision::Publish),
            )
            .err()
            .unwrap();
        assert!(
            err.to_string()
                .contains("16 Host staging bytes and 20 new Device input bytes"),
            "{err}"
        );
    }
    let writer = reserve(&head);
    let cancel = writer.cancellation();
    let outcome = ready(&a, writer).publish_with_standby(&b.plan, COPY, |_| {
        cancel.cancel();
        Ok(StateDecision::Publish)
    });
    assert!(matches!(
        outcome,
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    head.check_replica_source(&original).unwrap();
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (20, 0, 0));
    assert_eq!((a.live_allocations(), b.live_allocations()), (2, 0));
}

#[test]
fn failed_second_copy_never_publishes_or_exposes_a_partial_backup() {
    for read_failure in [false, true] {
        let (group, spec) = profiles();
        let source = if read_failure {
            "growth-read-failure"
        } else {
            "growth-source"
        };
        let target = if read_failure {
            "growth-target"
        } else {
            "growth-upload-failure"
        };
        let (_a, a) = fixture("fail-primary", source, &group, &spec, 2);
        let (_b, b) = fixture("fail-backup", target, &group, &spec, 2);
        let head = start(&a.plan, &spec);
        let original = head.pin().unwrap();
        let ticket = reserve(&head);
        let receipt = ticket.receipt();
        let err = ready(&a, ticket)
            .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
            .err()
            .unwrap();
        assert!(
            matches!(&err, SessionError::ResidentHandoff {slot, ..} if slot == "x"),
            "{err}"
        );
        assert!(err.to_string().contains("quarantined"), "{err}");
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        head.check_replica_source(&original).unwrap();
        assert_eq!(a.plan.stream().ensure_idle().is_err(), read_failure);
        assert_eq!(b.plan.stream().ensure_idle().is_err(), !read_failure);
        if read_failure {
            assert_eq!((b.bytes(), b.live_allocations()), (4, 0));
        } else {
            assert_eq!(a.live_allocations(), 2);
            let next = ready(&a, reserve(&head)).publish().unwrap().state;
            assert_eq!(next.version().epoch(), 1);
            check_values(&next, &[3., 93., 1., 94.], 4.);
        }
    }
}

#[test]
fn grow_and_commit_with_standby_then_recover_from_a_later_lost_fence() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("small", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("larger", "growth-late-failure", &group, &spec, 4);
    let (_c, c) = fixture("spare", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let old = head.pin().unwrap();
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let seed = initializer();
    let candidate = b
        .plan
        .plan_growth(ticket, &[change(&seed)])
        .unwrap()
        .stage(LIMITS)
        .unwrap()
        .warmup(&[], &mut b.outputs(), 65536)
        .unwrap();
    let (step, saved) = candidate
        .publish_with_standby(&c.plan, LIMITS, |_| {
            head.check_replica_source(&old).unwrap();
            assert!(receipt.outcome().is_none());
            assert_eq!(c.bytes(), 0);
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(saved.version().clone()))
    );
    assert_eq!(step.state.version(), saved.version());
    assert_eq!(saved.version().epoch(), 1);
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (40, 72, 36));
    let err = b
        .plan
        .warmup(reserve(&head), &[], &mut b.outputs(), 65536)
        .err()
        .unwrap();
    assert!(
        err.to_string().contains("fixture replay fence failed"),
        "{err}"
    );
    let repair = c
        .plan
        .plan_handoff(&step.state)
        .unwrap()
        .with_replica(&saved)
        .unwrap();
    repair
        .stage(&head, Default::default())
        .unwrap()
        .install(&head)
        .unwrap();
    drop((old, a, b, saved, step));
    let next = ready(&c, reserve(&head)).publish().unwrap().state;
    assert_eq!(c.bytes(), 36);
    assert_eq!(next.version().epoch(), 2);
    check_values(&next, &[7., 17., 18., 19., 5., 27., 28., 29.], 8.);
}

#[test]
fn host_can_resume_on_a_standby_without_upload_after_primary_quarantine() {
    let (group, spec) = profiles();
    let cpu = host_profile(&group, &spec, 2);
    let (_a, a) = fixture("lost-primary", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("retained", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let host = saved
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    assert!(
        a.plan
            .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().ensure_idle().is_err());
    let usage = || (a.bytes(), b.bytes(), b.live_allocations());
    let before = usage();
    let recovered = cpu.take_over_checkpoint(&head, &host).unwrap();
    let alias = recovered.clone();
    assert!(a.plan.take_over_replica(&recovered, &step.state).is_err());
    assert!(b.plan.take_over_replica(&recovered, &step.state).is_err());
    let write = recovered.reserve(saved.version()).unwrap();
    assert!(matches!(
        b.plan.take_over_replica(&recovered, &saved),
        Err(SessionError::StateConflict(StateConflict::Busy))
    ));
    drop(write);
    let resumed = b.plan.take_over_replica(&recovered, &saved).unwrap();
    assert_eq!(alias.version(), Err(StateConflict::Revoked));
    assert_eq!(resumed.version().unwrap(), *saved.version());
    assert_eq!(usage(), before);
    drop((head, step, a, saved, host, cpu));
    let next = ready(&b, reserve(&resumed)).publish().unwrap().state;
    assert_eq!(next.version().epoch(), 2);
    check_values(&next, &[7., 97., 5., 98.], 8.);
}

#[test]
fn returning_to_the_same_device_buffers_cannot_revive_an_old_installation() {
    let (group, spec) = profiles();
    let mut cpu = host_profile(&group, &spec, 2);
    let (_b, b) = fixture("return-retained", "growth-target", &group, &spec, 2);
    let host = StateHandle::new(initial_bundle(&spec));
    let pin = host.pin().unwrap();
    let saved = b.plan.upload_checkpoint(&pin, COPY).unwrap();
    assert!(matches!(
        b.plan.take_over_replica(&pin.fork(), &saved),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    let first = b.plan.take_over_replica(&host, &saved).unwrap();
    let original = first.pin().unwrap();
    let late = b
        .plan
        .plan_handoff(&original)
        .unwrap()
        .stage(&first, Default::default())
        .unwrap();
    let recovered = cpu.take_over_checkpoint(&first, &pin).unwrap();
    let second = b.plan.take_over_replica(&recovered, &original).unwrap();
    assert!(matches!(
        late.install(&second),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    let resumed = cpu.take_over_checkpoint(&second, &pin).unwrap();
    let next = cpu
        .run(resumed.reserve(pin.version()).unwrap(), &[])
        .unwrap();
    assert!(matches!(
        b.plan.take_over_replica(&resumed, &saved),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert_eq!(resumed.version().unwrap(), *next.state.version());
    assert_eq!((b.bytes(), b.live_allocations()), (20, 2));
}
