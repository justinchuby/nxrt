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
fn equal_profile_switch_commits_only_after_the_first_fenced_forward() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("switch-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("switch-b", "growth-fence-failure", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let old = head.pin().unwrap();
    let writer = reserve(&head);
    let receipt = writer.receipt();
    let plan = b.plan.plan_transition(writer, &[]).unwrap();
    assert_eq!(
        plan.cost(),
        ResidentTransitionCost {
            readback_bytes: 20,
            upload_bytes: 20,
            peak_staging_bytes: 16,
            shared_bytes: 0,
        }
    );
    let pending = plan
        .stage(COPY)
        .unwrap()
        .enqueue(&[], &mut b.outputs(), &mut vec![])
        .unwrap();
    head.check_replica_source(&old).unwrap();
    assert!(receipt.outcome().is_none());
    let error = pending.finish().err().unwrap();
    assert!(
        error.to_string().contains("fixture replay fence failed"),
        "{error}"
    );
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert!(b.plan.stream().ensure_idle().is_err());
    head.check_replica_source(&old).unwrap();

    // Continue on the original device without installing a repair.
    let prior = ready(&a, reserve(&head)).publish().unwrap().state;
    check_values(&prior, &[3., 93., 1., 94.], 4.);
    let (_c, c) = fixture("switch-c", "growth-target", &group, &spec, 2);
    let writer = reserve(&head);
    let receipt = writer.receipt();
    let staged = c
        .plan
        .plan_transition(writer, &[])
        .unwrap()
        .stage(COPY)
        .unwrap();
    let next = staged.warmup(&[], &mut c.outputs(), 65536).unwrap();
    head.check_replica_source(&prior).unwrap();
    assert!(receipt.outcome().is_none());
    let committed = next.publish().unwrap().state;
    assert_eq!(committed.version().epoch(), 2);
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(committed.version().clone()))
    );
    head.check_replica_source(&committed).unwrap();
    check_values(&committed, &[7., 97., 5., 98.], 8.);
    check_values(&old, &[1., 91., -1., 92.], 2.);
    assert_eq!(
        ready(&c, reserve(&head))
            .publish()
            .unwrap()
            .state
            .version()
            .epoch(),
        3
    );
}

#[test]
fn equal_profile_retry_shares_the_replica_and_rejects_a_late_result() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("retry-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("retry-b", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, replica) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let before = (a.bytes(), b.bytes());
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let plan = b.plan.plan_transition(ticket, &[]).unwrap();
    assert_eq!(
        plan.cost(),
        ResidentTransitionCost {
            shared_bytes: 20,
            ..Default::default()
        }
    );
    let late = plan
        .stage(Default::default())
        .unwrap()
        .enqueue(&[], &mut b.outputs(), &mut vec![])
        .unwrap()
        .finish()
        .unwrap();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    head.check_replica_source(&step.state).unwrap();
    let retry = b
        .plan
        .plan_transition_from_replica(reserve(&head), &replica, &[])
        .unwrap();
    let winner = retry
        .stage(Default::default())
        .unwrap()
        .warmup(&[], &mut b.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap()
        .state;
    assert!(matches!(
        late.publish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert!(matches!(
        b.plan
            .plan_transition_from_replica(reserve(&head), &replica, &[]),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert_eq!(before, (a.bytes(), b.bytes()));
    head.check_replica_source(&winner).unwrap();
    assert_eq!(winner.version().epoch(), 2);
    check_values(&winner, &[7., 97., 5., 98.], 8.);
}

#[test]
fn equal_profile_recovery_uploads_only_the_committed_host_cut() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("recover-a", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("recover-b", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (prior, saved) = ready(&a, reserve(&head))
        .publish_with_checkpoint(&HostTensorAllocator::standalone(), 20, |_| {
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    assert!(
        a.plan
            .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().is_quarantined().unwrap());
    let before = a.bytes();
    let plan = || b.plan.plan_transition(reserve(&head), &[]).unwrap();
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 20,
    };
    assert_eq!(
        plan().cost(),
        ResidentTransitionCost {
            upload_bytes: 20,
            ..Default::default()
        }
    );
    assert!(
        plan()
            .stage(ResidentTransferLimits {
                device_inputs: 19,
                ..limits
            })
            .is_err()
    );
    assert_eq!(b.bytes(), 0);
    let mut cursor = plan().prefetch(limits).unwrap();
    assert_eq!(
        cursor.next_transfer(),
        ("v", ResidentTransferStep::Upload(4))
    );
    cursor = cursor.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        cursor.next_transfer(),
        ("x", ResidentTransferStep::Upload(16))
    );
    drop(cursor);
    assert_eq!(b.live_allocations(), 0);
    head.check_replica_source(&prior.state).unwrap();
    let retry = b
        .plan
        .plan_transition_from_checkpoint(reserve(&head), &saved, &[])
        .unwrap();
    let staged = retry.stage(limits).unwrap();
    assert_eq!((a.bytes(), b.bytes()), (before, 24));
    let winner = staged
        .warmup(&[], &mut b.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap()
        .state;
    assert_eq!(winner.version().epoch(), 2);
    check_values(&winner, &[7., 97., 5., 98.], 8.);
}

#[test]
fn replica_takeover_preserves_the_committed_host_standby() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("retain-roundtrip", "growth-late-failure", &group, &spec, 2);
    let mut cpu = host_profile(&group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_checkpoint(&HostTensorAllocator::standalone(), 20, |_| {
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    let version = saved.version().clone();
    let copy = Arc::downgrade(saved.shared_value());
    let before = (a.bytes(), a.live_allocations());
    let host = cpu.take_over_checkpoint(&head, &saved).unwrap();
    let active = a.plan.take_over_replica(&host, &step.state).unwrap();
    assert_eq!((a.bytes(), a.live_allocations()), before);
    drop((host, saved, step));
    assert!(
        a.plan
            .warmup(reserve(&active), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().ensure_idle().is_err());
    let saved = active
        .pin()
        .unwrap()
        .host_standby()
        .expect("lost the Host standby on takeover");
    assert_eq!(saved.version(), &version);
    assert!(Arc::ptr_eq(&copy.upgrade().unwrap(), saved.shared_value()));
    let resumed = cpu.take_over_checkpoint(&active, &saved).unwrap();
    let next = cpu.run(resumed.reserve(&version).unwrap(), &[]).unwrap();
    assert_eq!(next.state.version().epoch(), 2);
    assert_eq!(next.state.get().get("v").unwrap().to_vec_f32(), [8.]);
    assert_eq!(a.bytes(), before.0);
}

#[test]
fn promoted_host_snapshot_can_recover_after_the_first_device_failure() {
    let (group, spec) = profiles();
    let mut cpu = host_profile(&group, &spec, 2);
    let (_a, a) = fixture("promote-upload", "growth-fence-failure", &group, &spec, 2);
    let parent = start(&a.plan, &spec);
    let base = parent
        .pin()
        .unwrap()
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let (branch, point) = base.fork_for_promotion();
    let selected = cpu
        .run(branch.reserve(&branch.version().unwrap()).unwrap(), &[])
        .unwrap()
        .state;
    let newer = cpu
        .run(branch.reserve(selected.version()).unwrap(), &[])
        .unwrap()
        .state;
    let route = || a.plan.plan_upload(&selected).unwrap().keep_host();
    let before = a.bytes();
    assert!(route().replicate(Default::default()).is_err());
    assert!(matches!(
        route().stage(&branch, COPY),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert_eq!(a.bytes(), before);
    let candidate = route().replicate(COPY).unwrap();
    assert_eq!(a.bytes(), before + 20);
    let winner = reserve(&parent).promote(&point, &candidate).unwrap();
    assert_eq!(branch.version().unwrap(), *newer.version());
    assert!(matches!(
        cpu.take_over_checkpoint(&parent, &selected),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    let copy = Arc::downgrade(selected.shared_value());
    drop((branch, selected, candidate, winner));
    assert!(
        a.plan
            .warmup(reserve(&parent), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().ensure_idle().is_err());
    let checkpoint = parent.pin().unwrap().host_standby().unwrap();
    assert_eq!(checkpoint.version(), &parent.version().unwrap());
    assert!(Arc::ptr_eq(
        &copy.upgrade().unwrap(),
        checkpoint.shared_value()
    ));
    let recovered = cpu.take_over_checkpoint(&parent, &checkpoint).unwrap();
    let resumed = cpu
        .run(recovered.reserve(checkpoint.version()).unwrap(), &[])
        .unwrap()
        .state;
    for slot in ["v", "x"] {
        assert_eq!(
            resumed.get().get(slot).unwrap().as_bytes(),
            newer.get().get(slot).unwrap().as_bytes()
        );
    }
    assert_eq!(a.bytes(), before + 20);
}

#[test]
fn lost_publish_result_keeps_host_checkpoint_through_primary_failure() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("lost-result-host", "growth-late-failure", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let host = HostTensorAllocator::standalone();
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let (published, saved) = ready(&a, ticket)
        .publish_with_checkpoint(&host, 20, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let copy = Arc::downgrade(saved.shared_value());
    drop((published, saved));
    let version = head.version().unwrap();
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(version.clone()))
    );
    assert!(
        a.plan
            .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().ensure_idle().is_err());
    assert!(copy.upgrade().is_some(), "lost committed Host checkpoint");
    let before = a.bytes();
    let current = head.pin().unwrap();
    assert!(current.device_standby().is_none());
    let checkpoint = current.host_standby().unwrap();
    assert_eq!(checkpoint.version(), &version);
    assert!(Arc::ptr_eq(
        &copy.upgrade().unwrap(),
        checkpoint.shared_value()
    ));
    let mut cpu = host_profile(&group, &spec, 2);
    let recovered = cpu.take_over_checkpoint(&head, &checkpoint).unwrap();
    drop((current, checkpoint));
    let next = cpu
        .run(recovered.reserve(&version).unwrap(), &[])
        .unwrap()
        .state;
    assert_eq!(next.version().epoch(), 2);
    assert_eq!(
        next.get().get("x").unwrap().to_vec_f32(),
        [7., 97., 5., 98.]
    );
    assert_eq!(a.bytes(), before);
    assert!(copy.upgrade().is_none());
}

#[test]
fn lost_publish_result_keeps_standby_through_primary_failure() {
    let (group, spec) = profiles();
    let (_a, a) = fixture(
        "lost-result-primary",
        "growth-late-failure",
        &group,
        &spec,
        2,
    );
    let (_b, b) = fixture("lost-result-standby", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (published, saved) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    drop((published, saved));
    assert!(
        a.plan
            .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().ensure_idle().is_err());
    assert_eq!(b.live_allocations(), 2, "lost committed standby");
    let before = (a.bytes(), b.bytes());
    let primary = head.pin().unwrap();
    let standby = primary.device_standby().unwrap();
    assert!(primary.host_standby().is_none());
    assert!(standby.device_standby().is_none());
    assert_eq!(standby.version(), primary.version());
    b.plan
        .plan_handoff(&primary)
        .unwrap()
        .with_replica(&standby)
        .unwrap()
        .stage(&head, Default::default())
        .unwrap()
        .install(&head)
        .unwrap();
    assert!(head.pin().unwrap().device_standby().is_none());
    assert_eq!(head.version().unwrap(), *primary.version());
    drop((primary, standby));
    let next = ready(&b, reserve(&head)).publish().unwrap().state;
    assert_eq!((a.bytes(), b.bytes()), before);
    assert_eq!(next.version().epoch(), 2);
    check_values(&next, &[7., 97., 5., 98.], 8.);
}

#[test]
fn quarantine_unlocks_standby_for_new_handoffs_and_snapshots() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("bridge-primary", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("bridge-backup", "growth-target", &group, &spec, 2);
    let (_c, c) = fixture("bridge-fresh", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    drop(saved);
    let old = step.state;
    let host = HostTensorAllocator::standalone();
    let plan = || c.plan.plan_handoff(&old).unwrap();
    let planned = plan();
    let paused = old
        .prefetch_checkpoint(&head, &host, 20)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap();
    let backup = b.bytes();
    let in_flight = a
        .plan
        .enqueue(reserve(&head), &[], &mut a.outputs(), &mut vec![])
        .unwrap();
    assert!(a.plan.stream().ensure_idle().is_err());
    assert!(!a.plan.stream().is_quarantined().unwrap());
    // Contention alone must not redirect a healthy primary's traffic.
    assert!(plan().stage(&head, COPY).is_err());
    assert_eq!(b.bytes(), backup);
    assert!(in_flight.finish().is_err());
    assert!(a.plan.stream().is_quarantined().unwrap());
    let primary = a.bytes();
    assert!(paused.advance().is_err());
    assert!(planned.stage(&head, COPY).is_err());
    assert!(
        plan()
            .with_replica(&old)
            .unwrap()
            .stage(&head, COPY)
            .is_err()
    );
    assert!(
        plan()
            .stage(
                &head,
                ResidentTransferLimits {
                    host_staging: 15,
                    ..COPY
                }
            )
            .is_err()
    );
    assert!(old.host_checkpoint(&host, 19).is_err());
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (primary, backup, 0));

    let snapshot = old.host_checkpoint(&host, 20).unwrap();
    let paced = old
        .prefetch_checkpoint(&head, &host, 20)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap()
        .advance()
        .unwrap()
        .break_value()
        .unwrap();
    for pin in [snapshot, paced] {
        assert_eq!(pin.version(), old.version());
        assert_eq!(pin.get().get("x").unwrap().to_vec_f32(), [3., 93., 1., 94.]);
        assert_eq!(pin.get().get("v").unwrap().to_vec_f32(), [4.]);
    }
    plan().stage(&head, COPY).unwrap().install(&head).unwrap();
    let current = head.pin().unwrap();
    assert_eq!(current.version(), old.version());
    assert!(current.device_standby().is_some());
    assert_eq!(
        (a.bytes(), b.bytes(), c.bytes()),
        (primary, backup + 60, 20)
    );
    check_values(&current, &[3., 93., 1., 94.], 4.);
}

#[test]
fn growth_replans_from_standby_only_after_discarding_partial_transfer() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("grow-primary", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("grow-backup", "growth-target", &group, &spec, 2);
    let (_c, c) = fixture("grow-fresh", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    drop(saved);
    let old = step.state;
    let seed = initializer();
    let grow = || {
        c.plan
            .plan_transition(reserve(&head), &[change(&seed)])
            .unwrap()
    };
    let before = (a.bytes(), b.bytes());
    let pending = grow().prefetch(LIMITS).unwrap();
    let pending = pending.advance().unwrap().continue_value().unwrap();
    let pending = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("x", ResidentTransferStep::Readback(12))
    );
    assert_eq!(
        (a.bytes(), b.bytes(), c.bytes()),
        (before.0 + 4, before.1, 4)
    );
    // A sibling loses the primary after the carry has already been copied.
    assert!(
        a.plan
            .warmup(reserve(&old.fork()), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().is_quarantined().unwrap());
    let primary = a.bytes();
    assert!(pending.advance().is_err());
    assert_eq!(c.live_allocations(), 0);
    head.check_replica_source(&old).unwrap();
    assert!(
        c.plan
            .plan_transition_from_replica(reserve(&head), &old, &[change(&seed)])
            .unwrap()
            .stage(LIMITS)
            .is_err()
    );
    assert!(
        grow()
            .stage(ResidentTransferLimits {
                device_inputs: 35,
                ..LIMITS
            })
            .is_err()
    );
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (primary, before.1, 4));
    let retry = grow();
    assert_eq!(
        retry.cost(),
        ResidentTransitionCost {
            shared_bytes: 0,
            readback_bytes: 16,
            upload_bytes: 36,
            peak_staging_bytes: 32,
        }
    );
    let ready = retry
        .stage(LIMITS)
        .unwrap()
        .warmup(&[], &mut c.outputs(), 65536)
        .unwrap();
    head.check_replica_source(&old).unwrap();
    let next = ready.publish().unwrap().state;
    assert_eq!(next.version().epoch(), old.version().epoch() + 1);
    assert!(next.device_standby().is_none());
    assert_eq!(
        (a.bytes(), b.bytes(), c.bytes()),
        (primary, before.1 + 16, 4 + 36)
    );
    check_values(&next, &[7., 15., 16., 17., 5., 25., 26., 27.], 8.);
}

fn shared(
    plan: &ResidentFeedbackSession,
    head: &ResidentHandle,
    pin: &ResidentPin,
) -> ResidentReplica {
    plan.plan_handoff(pin)
        .unwrap()
        .stage(head, Default::default())
        .unwrap()
}

fn lose_fence(backup: &Fixture, spec: &TensorStateSpec) {
    let other = start(&backup.plan, spec);
    let error = backup
        .plan
        .warmup(reserve(&other), &[], &mut backup.outputs(), 65536)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("fixture replay fence failed"),
        "{error}"
    );
    assert!(backup.plan.stream().is_quarantined().unwrap());
}

#[test]
fn inherited_standby_loss_blocks_relocation_until_explicit_replacement() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("keep-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("keep-b", "growth-fence-failure", &group, &spec, 2);
    let (_c, c) = fixture("keep-c", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, _) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let old = step.state;
    let staged = c
        .plan
        .plan_handoff(&old)
        .unwrap()
        .stage(&head, COPY)
        .unwrap();
    let peer = shared(&a.plan, &head, &old);
    lose_fence(&b, &spec);
    let bytes = (a.bytes(), b.bytes(), c.bytes());
    let error = staged.install(&head).unwrap_err();
    assert!(error.to_string().contains("standby"), "{error}");
    assert!(matches!(
        peer.into_pin(),
        Err(SessionError::ResidentStandby { .. })
    ));
    head.check_replica_source(&old).unwrap();
    assert_eq!(c.live_allocations(), 0);
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), bytes);

    let saved = old
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    shared(&a.plan, &head, &old)
        .install_with_standby(&head, Some(ResidentStandby::Host(&saved)))
        .unwrap();
    let current = head.pin().unwrap();
    assert_eq!(current.version(), old.version());
    assert!(current.device_standby().is_none());
    assert!(current.host_standby().is_some());
    let next = ready(&a, reserve(&head)).publish().unwrap().state;
    check_values(&next, &[7., 97., 5., 98.], 8.);
}

#[test]
fn inherited_standby_loss_blocks_promotion_and_restore() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("parent-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("child-b", "growth-fence-failure", &group, &spec, 2);
    let parent = start(&a.plan, &spec);
    let base = parent.pin().unwrap();
    let (branch, point) = base.fork_for_promotion();
    let (step, _) = ready(&a, reserve(&branch))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let selected = step.state;
    let later = ready(&a, reserve(&branch)).publish().unwrap().state;
    lose_fence(&b, &spec);
    let ticket = reserve(&parent);
    let receipt = ticket.receipt();
    assert!(matches!(
        ticket.promote(&point, &selected),
        Err(SessionError::ResidentStandby { .. })
    ));
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert!(matches!(
        reserve(&branch).restore(&selected),
        Err(SessionError::ResidentStandby { .. })
    ));
    parent.check_replica_source(&base).unwrap();
    branch.check_replica_source(&later).unwrap();

    // Strip only the lost backup from the historical selection. The
    // existing branch stays live, and the parent receives no stale promise.
    let bytes = (a.bytes(), b.bytes());
    let primary = a
        .plan
        .plan_handoff(&selected)
        .unwrap()
        .without_standby()
        .replicate(Default::default())
        .unwrap();
    let winner = reserve(&parent).promote(&point, &primary).unwrap();
    reserve(&branch).restore(&primary).unwrap();
    assert_eq!(winner.version().epoch(), 1);
    assert_eq!(branch.version().unwrap().epoch(), 3);
    assert!(selected.device_standby().is_some());
    assert!(winner.device_standby().is_none());
    assert_eq!((a.bytes(), b.bytes()), bytes);
    check_values(&winner, &[3., 93., 1., 94.], 4.);
    check_values(&branch.pin().unwrap(), &[3., 93., 1., 94.], 4.);
}

#[test]
fn inherited_standby_loss_preserves_the_host_writer() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("host-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("host-b", "growth-fence-failure", &group, &spec, 2);
    let mut cpu = host_profile(&group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, _) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let saved = step
        .state
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let host = cpu.take_over_checkpoint(&head, &saved).unwrap();
    lose_fence(&b, &spec);
    assert!(matches!(
        a.plan.take_over_replica(&host, &step.state),
        Err(SessionError::ResidentStandby { .. })
    ));
    let next = cpu
        .run(host.reserve(saved.version()).unwrap(), &[])
        .unwrap();
    assert_eq!(next.state.get().get("v").unwrap().to_vec_f32(), [8.]);
}

#[test]
fn busy_standby_allows_read_pins_but_defers_installation() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("busy-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("busy-b", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, _) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let old = step.state;
    let other = start(&b.plan, &spec);
    let pending = b
        .plan
        .enqueue(reserve(&other), &[], &mut b.outputs(), &mut vec![])
        .unwrap();
    assert!(!b.plan.stream().is_quarantined().unwrap());
    let shared_primary = || shared(&a.plan, &head, &old);
    let read = shared_primary().into_pin().unwrap();
    assert!(read.device_standby().is_some());
    assert!(matches!(
        shared_primary().install(&head),
        Err(SessionError::ResidentStandby { .. })
    ));
    head.check_replica_source(&old).unwrap();

    pending.finish().unwrap().publish().unwrap();
    let bytes = (a.bytes(), b.bytes());
    shared_primary().install(&head).unwrap();
    let current = head.pin().unwrap();
    assert_eq!(current.version(), old.version());
    assert_eq!((a.bytes(), b.bytes()), bytes);
    check_values(&current.device_standby().unwrap(), &[3., 93., 1., 94.], 4.);
}

#[test]
fn rotate_standbys_without_transfers_or_retaining_a_chain() {
    use crate::plugin_interop::PluginDeviceIo;
    let (group, spec) = profiles();
    let (_a, a) = fixture("rotate-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("rotate-b", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let first = head.pin().unwrap();
    let checkpoint = first
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let peer = b
        .plan
        .plan_handoff(&first)
        .unwrap()
        .replicate(COPY)
        .unwrap();
    let version = first.version().clone();
    let counts = (a.bytes(), b.bytes());
    let (_, io) = PluginDeviceIo::measure(|| {
        shared(&a.plan, &head, &first)
            .install_with_standby(&head, Some(ResidentStandby::Device(&peer)))
            .unwrap();
        drop((first, peer));
        for target in [&b, &a, &b] {
            let old = head.pin().unwrap();
            let previous = Arc::downgrade(old.shared_value());
            shared(&target.plan, &head, &old)
                .install_with_standby(&head, Some(ResidentStandby::Device(&old)))
                .unwrap();
            drop(old);
            assert!(previous.upgrade().is_none());
            let pin = head.pin().unwrap();
            assert_eq!(pin.version(), &version);
            let saved = pin.device_standby().unwrap();
            assert!(saved.device_standby().is_none());
            assert!(saved.host_standby().is_none());
            assert_eq!((a.live_allocations(), b.live_allocations()), (2, 2));
        }
        let old = head.pin().unwrap();
        let child = old.fork();
        let late = shared(&b.plan, &head, &old);
        shared(&b.plan, &head, &old)
            .install_with_standby(&head, Some(ResidentStandby::Host(&checkpoint)))
            .unwrap();
        assert!(matches!(
            late.install_with_standby(&head, None),
            Err(SessionError::StateConflict(StateConflict::Replaced))
        ));
        drop(old);
        assert!(child.pin().unwrap().device_standby().is_some());
        assert_eq!(a.live_allocations(), 2);
        drop(child);
        assert_eq!(a.live_allocations(), 0);
        let backed = head.pin().unwrap();
        assert!(Arc::ptr_eq(
            backed.host_standby().unwrap().shared_value(),
            checkpoint.shared_value()
        ));
        let retained = Arc::downgrade(checkpoint.shared_value());
        drop(checkpoint);
        shared(&b.plan, &head, &backed)
            .install_with_standby(&head, None)
            .unwrap();
        assert!(retained.upgrade().is_some());
        drop(backed);
        assert!(retained.upgrade().is_none());
    });
    assert_eq!(io, PluginDeviceIo::default());
    assert_eq!((a.bytes(), b.bytes()), counts);
    let current = head.pin().unwrap();
    assert_eq!(current.version(), &version);
    assert!(current.host_standby().is_none());
    assert!(current.device_standby().is_none());
    let next = ready(&b, reserve(&head)).publish().unwrap().state;
    check_values(&next, &[3., 93., 1., 94.], 4.);
}

#[test]
fn rotated_standby_recovers_after_the_new_primary_loses_its_fence() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("restore-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("restore-b", "growth-fence-failure", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    {
        let (step, _) = ready(&a, reserve(&head))
            .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
            .unwrap()
            .unwrap();
        shared(&b.plan, &head, &step.state)
            .install_with_standby(&head, Some(ResidentStandby::Device(&step.state)))
            .unwrap();
    }
    let before = (a.bytes(), b.bytes());
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let error = b
        .plan
        .warmup(ticket, &[], &mut b.outputs(), 65536)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("fixture replay fence failed"),
        "{error}"
    );
    assert!(b.plan.stream().is_quarantined().unwrap());
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(head.version().unwrap().epoch(), 1);

    // No external pins are needed to run the next step on A.
    let retry = a.plan.plan_transition(reserve(&head), &[]).unwrap();
    assert_eq!(
        retry.cost(),
        ResidentTransitionCost {
            shared_bytes: 20,
            ..Default::default()
        }
    );
    let next = retry
        .stage(Default::default())
        .unwrap()
        .warmup(&[], &mut a.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap()
        .state;
    assert_eq!((a.bytes(), b.bytes()), before);
    assert_eq!(next.version().epoch(), 2);
    check_values(&next, &[7., 97., 5., 98.], 8.);
}

#[test]
fn reject_unusable_recovery_pins_without_replacing_the_head() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("reject-a", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("reject-b", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let prior = head.pin().unwrap();
    let stale = prior
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let old = step.state;
    let install = |standby| shared(&b.plan, &head, &old).install_with_standby(&head, Some(standby));
    assert!(
        install(ResidentStandby::Device(&saved))
            .unwrap_err()
            .to_string()
            .contains("independent runtime")
    );
    let foreign = old.fork().pin().unwrap();
    assert!(matches!(
        install(ResidentStandby::Device(&foreign)),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert!(matches!(
        install(ResidentStandby::Host(&stale)),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    let staged = shared(&b.plan, &head, &old);
    assert!(
        a.plan
            .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().is_quarantined().unwrap());
    let before = (a.bytes(), b.bytes());
    assert!(
        staged
            .install_with_standby(&head, Some(ResidentStandby::Device(&old)))
            .is_err()
    );
    head.check_replica_source(&old).unwrap();
    // Recovery must not depend on re-reading a quarantined primary.
    shared(&b.plan, &head, &old)
        .install_with_standby(&head, None)
        .unwrap();
    assert_eq!((a.bytes(), b.bytes()), before);
    let next = ready(&b, reserve(&head)).publish().unwrap().state;
    check_values(&next, &[7., 97., 5., 98.], 8.);
}

#[test]
fn default_handoff_shares_only_a_destination_standby() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("prefer-primary", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("prefer-standby", "growth-target", &group, &spec, 2);
    let (_c, c) = fixture("prefer-foreign", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    drop(saved);
    let old = step.state;
    let before = (a.bytes(), b.bytes(), b.live_allocations(), c.bytes());
    let bridge = ResidentTransfer::ViaHost {
        bytes_per_direction: 20,
        peak_staging_bytes: 16,
    };
    assert_eq!(c.plan.plan_handoff(&old).unwrap().transfer(), bridge);
    assert_eq!(
        b.plan
            .plan_handoff(&old)
            .unwrap()
            .with_replica(&old)
            .unwrap()
            .transfer(),
        bridge
    );
    let route = b.plan.plan_handoff(&old).unwrap();
    assert_eq!(route.transfer(), ResidentTransfer::Shared { bytes: 20 });
    let pending = route.prefetch(&head, Default::default()).unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("v", ResidentTransferStep::Share(4))
    );
    let pending = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("x", ResidentTransferStep::Share(16))
    );
    let stale = pending.advance().unwrap().break_value().unwrap();
    b.plan
        .plan_handoff(&old)
        .unwrap()
        .stage(&head, Default::default())
        .unwrap()
        .install(&head)
        .unwrap();
    assert!(matches!(
        stale.install(&head),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    assert_eq!(
        (a.bytes(), b.bytes(), b.live_allocations(), c.bytes()),
        before
    );
    let current = head.pin().unwrap();
    assert_eq!(current.version(), old.version());
    assert!(current.device_standby().is_none());
    drop((old, a));
    check_values(&current, &[3., 93., 1., 94.], 4.);
}

#[test]
fn checkpoint_uses_committed_host_bytes_across_primary_loss() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("capture-saved", "growth-late-failure", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_checkpoint(&HostTensorAllocator::standalone(), 20, |_| {
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    let old = step.state;
    let before = a.bytes();
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(20);
    let host = HostTensorAllocator::new(cpu).unwrap();
    let verify = |checkpoint: &VersionPin<TensorState>| {
        assert_eq!(checkpoint.version(), old.version());
        assert_eq!(governor.used(Tier::Host), 20);
        for name in ["v", "x"] {
            let original = saved.get().get(name).unwrap().as_bytes();
            let copy = checkpoint.get().get(name).unwrap().as_bytes();
            assert_eq!(copy, original);
            assert_ne!(copy.as_ptr(), original.as_ptr());
        }
    };
    assert!(old.host_checkpoint(&host, 19).is_err());
    assert!(old.prefetch_checkpoint(&head, &host, 19).is_err());
    // Even with a fully funded backup, the receiving allocator must admit
    // both fields. A refusal on x refunds the provisional v allocation.
    let (small, small_manager, _, _memory) = crate::host_tensor_tests::fixture(19);
    let small = HostTensorAllocator::new(small).unwrap();
    assert!(matches!(
        old.host_checkpoint(&small, 20),
        Err(SessionError::CheckpointAllocation {
            index: 1,
            bytes: 20,
            ..
        })
    ));
    assert_eq!(small_manager.process_used(Tier::Host), 0);
    let pending = old.prefetch_checkpoint(&head, &host, 20).unwrap();
    assert_eq!(pending.next_slot(), ("v", 4));
    let pending = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(pending.next_slot(), ("x", 16));
    assert_eq!(governor.used(Tier::Host), 4);
    assert_eq!(
        a.bytes(),
        before,
        "read the Device despite a committed Host pin"
    );
    drop(pending);
    assert_eq!(manager.process_used(Tier::Host), 0);

    // A same-epoch relocation still invalidates the scheduled read.
    let pending = old
        .prefetch_checkpoint(&head, &host, 20)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap();
    a.plan
        .plan_handoff(&old)
        .unwrap()
        .stage(&head, Default::default())
        .unwrap()
        .install(&head)
        .unwrap();
    assert!(matches!(
        pending.advance(),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    assert_eq!(manager.process_used(Tier::Host), 0);
    let current = head.pin().unwrap();
    assert_eq!(current.version(), old.version());
    assert_eq!(a.bytes(), before);

    let pending = current
        .prefetch_checkpoint(&head, &host, 20)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap();
    let failure = a
        .plan
        .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
        .err()
        .unwrap();
    assert!(
        failure.to_string().contains("fixture replay fence failed"),
        "{failure}"
    );
    assert!(a.plan.stream().ensure_idle().is_err());
    let lost = a.bytes();
    let captured = pending.advance().unwrap().break_value().unwrap();
    verify(&captured);
    drop(captured);
    memory.trim_idle(u64::MAX).unwrap();

    let direct = old.host_checkpoint(&host, 20).unwrap();
    verify(&direct);
    assert_eq!(a.bytes(), lost);
    assert_eq!(&head.version().unwrap(), old.version());
}

#[test]
fn default_handoff_uses_committed_checkpoint_after_primary_loss() {
    let (group, spec) = profiles();
    let (_a, a) = fixture(
        "prefer-host-source",
        "growth-late-failure",
        &group,
        &spec,
        2,
    );
    let (_b, b) = fixture("prefer-host-target", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_checkpoint(&HostTensorAllocator::standalone(), 20, |_| {
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    drop(saved);
    let old = step.state;
    assert_eq!(
        a.plan.plan_handoff(&old).unwrap().transfer(),
        ResidentTransfer::Shared { bytes: 20 }
    );
    assert!(
        a.plan
            .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().ensure_idle().is_err());
    let before = a.bytes();
    let plan = || b.plan.plan_handoff(&old).unwrap();
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 20,
    };
    assert_eq!(
        plan().transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 20 }
    );
    assert!(
        plan()
            .with_replica(&old)
            .unwrap()
            .stage(&head, COPY)
            .is_err()
    );
    assert!(
        plan()
            .stage(
                &head,
                ResidentTransferLimits {
                    device_inputs: 19,
                    ..limits
                }
            )
            .is_err()
    );
    assert_eq!(b.bytes(), 0);
    let pending = plan().prefetch(&head, limits).unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("v", ResidentTransferStep::Upload(4))
    );
    let pending = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("x", ResidentTransferStep::Upload(16))
    );
    pending
        .advance()
        .unwrap()
        .break_value()
        .unwrap()
        .install(&head)
        .unwrap();
    assert_eq!((a.bytes(), b.bytes()), (before, 20));
    let current = head.pin().unwrap();
    assert_eq!(current.version(), old.version());
    assert!(current.host_standby().is_some());
    check_values(&current, &[3., 93., 1., 94.], 4.);
}

#[test]
fn failed_checkpoint_upload_never_retries_from_primary() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("auto-retry-source", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture(
        "auto-retry-target",
        "growth-upload-failure",
        &group,
        &spec,
        2,
    );
    let head = start(&a.plan, &spec);
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_checkpoint(&HostTensorAllocator::standalone(), 20, |_| {
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    let before = a.bytes();
    // Enough for a full bridge too. A lost transfer must remain terminal.
    let error = b
        .plan
        .plan_handoff(&step.state)
        .unwrap()
        .stage(&head, COPY)
        .err()
        .expect("second upload must fail");
    assert!(
        matches!(&error, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
        "{error}"
    );
    assert!(error.to_string().contains("quarantined"), "{error}");
    assert!(b.plan.stream().ensure_idle().is_err());
    head.check_replica_source(&step.state).unwrap();
    assert_eq!(a.bytes(), before);
    let next = ready(&a, reserve(&head)).publish().unwrap().state;
    assert_eq!(next.version().epoch(), saved.version().epoch() + 1);
    assert!(next.host_standby().is_none());
    assert!(matches!(
        b.plan.plan_handoff(&next).unwrap().transfer(),
        ResidentTransfer::ViaHost { .. }
    ));
    check_values(&next, &[7., 97., 5., 98.], 8.);
}

#[test]
fn default_growth_reuses_checkpoint_without_touching_quarantined_device() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("auto-grow-source", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("auto-grow-target", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_checkpoint(&HostTensorAllocator::standalone(), 20, |_| {
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    let version = saved.version().clone();
    drop((step, saved));
    assert!(
        a.plan
            .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().ensure_idle().is_err());
    let before = a.bytes();
    let seed = initializer();
    let grow = || {
        b.plan
            .plan_transition(reserve(&head), &[change(&seed)])
            .unwrap()
    };
    assert_eq!(
        grow().cost(),
        ResidentTransitionCost {
            shared_bytes: 0,
            readback_bytes: 0,
            upload_bytes: 36,
            peak_staging_bytes: 32,
        }
    );
    let pending = grow().prefetch(LIMITS).unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("v", ResidentTransferStep::Upload(4))
    );
    let pending = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("x", ResidentTransferStep::Upload(32))
    );
    drop(pending);
    assert_eq!(b.live_allocations(), 0);
    let ready = grow()
        .stage(LIMITS)
        .unwrap()
        .warmup(&[], &mut b.outputs(), 65536)
        .unwrap();
    assert_eq!(head.version().unwrap(), version);
    let step = ready.publish().unwrap();
    assert_eq!(step.state.version().epoch(), version.epoch() + 1);
    assert_eq!((a.bytes(), b.bytes()), (before, 4 + 36));
    check_values(&step.state, &[7., 15., 16., 17., 5., 25., 26., 27.], 8.);
}

#[test]
fn retained_checkpoint_follows_the_pin_across_forks_promotion_and_relocation() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("retain-primary", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("retain-target", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    assert!(head.pin().unwrap().host_standby().is_none());
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_checkpoint(&HostTensorAllocator::standalone(), 20, |_| {
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    let (child, point) = step.state.fork_for_promotion();
    let child_pin = child.pin().unwrap();
    let child_copy = child_pin.host_standby().unwrap();
    assert_eq!(child_copy.version(), child_pin.version());
    assert_ne!(child_copy.version(), saved.version());
    let parent = reserve(&head).promote(&point, &child_pin).unwrap();
    assert_eq!(parent.version().epoch(), 2);
    b.plan
        .plan_handoff(&parent)
        .unwrap()
        .stage(&head, COPY)
        .unwrap()
        .install(&head)
        .unwrap();
    let relocated = head.pin().unwrap().host_standby().unwrap();
    assert_eq!(relocated.version(), parent.version());
    assert!(std::ptr::eq(relocated.get(), saved.get()));
    assert!(std::ptr::eq(child_copy.get(), saved.get()));
    let old = Arc::downgrade(saved.shared_value());
    drop((saved, step, parent, child, child_pin, child_copy, relocated));
    assert!(old.upgrade().is_some());
    let next = ready(&b, reserve(&head)).publish().unwrap().state;
    assert!(next.host_standby().is_none());
    assert!(old.upgrade().is_none());
}

#[test]
fn synchronous_device_copies_reserve_every_input_before_io() {
    let (group, spec) = profiles();
    let (_primary, primary) = fixture("fund-source", "growth-source", &group, &spec, 2);
    let exercise = |label, capacity, run: &dyn Fn(&Fixture, &ResidentHandle) -> Result<()>| {
        let head = start(&primary.plan, &spec);
        let pin = head.pin().unwrap();
        let (_dir, dst) = fixture(label, "growth-allocation-failure", &group, &spec, capacity);
        let before = primary.bytes();
        let error = run(&dst, &head).unwrap_err();
        assert!(
            matches!(&error, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
            "{label}: {error}"
        );
        assert_eq!(
            (primary.bytes(), dst.bytes(), dst.live_allocations()),
            (before, 0, 0),
            "{label}"
        );
        assert_eq!(head.version().unwrap(), *pin.version());
        dst.plan.stream().ensure_idle().unwrap();
        run(&dst, &head).unwrap();
        assert_eq!(dst.bytes(), if capacity == 2 { 20 } else { 36 }, "{label}");
    };
    exercise("fund-seed", 2, &|dst, _| {
        dst.plan.start(initial_bundle(&spec)).map(drop)
    });
    exercise("fund-upload", 2, &|dst, _| {
        let checkpoint = StateHandle::new(initial_bundle(&spec)).pin().unwrap();
        dst.plan.upload_checkpoint(&checkpoint, COPY).map(drop)
    });
    exercise("fund-bridge", 2, &|dst, head| {
        dst.plan
            .plan_handoff(&head.pin()?)?
            .stage(head, COPY)
            .map(drop)
    });
    exercise("fund-standby", 2, &|dst, head| {
        ready(&primary, reserve(head))
            .publish_with_standby(&dst.plan, COPY, |_| Ok(StateDecision::Publish))
            .map(drop)
    });
    exercise("fund-growth", 4, &|dst, head| {
        let seed = initializer();
        dst.plan
            .plan_transition(reserve(head), &[change(&seed)])?
            .stage(LIMITS)
            .map(drop)
    });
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
fn standby_can_stop_before_either_upload_and_after_the_final_copy() {
    use ResidentTransferStep::{Readback, Upload};
    let (group, spec) = profiles();
    let (_a, a) = fixture("yield-primary", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("yield-backup", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let original = head.pin().unwrap();
    let copies = [
        ("v", Readback(4), 0, 0, 0),
        ("v", Upload(4), 4, 0, 0),
        ("x", Readback(16), 4, 4, 1),
        ("x", Upload(16), 20, 4, 1),
    ];
    for stop in 0..=copies.len() {
        let ticket = reserve(&head);
        let cancel = ticket.cancellation();
        let before = (a.bytes(), b.bytes());
        let mut pending = ready(&a, ticket)
            .prefetch_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
            .unwrap()
            .unwrap();
        for (i, (slot, action, read, sent, allocated)) in copies.into_iter().enumerate() {
            assert_eq!(pending.next_transfer(), (slot, action));
            assert_eq!((a.bytes(), b.bytes()), (before.0 + read, before.1 + sent));
            assert_eq!(b.live_allocations(), allocated);
            a.plan.stream().ensure_idle().unwrap();
            b.plan.stream().ensure_idle().unwrap();
            head.check_replica_source(&original).unwrap();
            assert!(matches!(
                head.reserve(original.version()),
                Err(StateConflict::Busy)
            ));
            if i == stop {
                assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
                let retry = reserve(&head);
                assert!(matches!(
                    pending.advance(),
                    Err(SessionError::StateConflict(StateConflict::Cancelled))
                ));
                assert_eq!((a.bytes(), b.bytes()), (before.0 + read, before.1 + sent));
                retry.ensure_active().unwrap();
                break;
            }
            match pending.advance().unwrap() {
                std::ops::ControlFlow::Continue(next) => pending = next,
                std::ops::ControlFlow::Break(staged) => {
                    assert_eq!((i + 1, stop), (4, 4));
                    assert_eq!((a.bytes(), b.bytes()), (before.0 + 20, before.1 + 20));
                    assert_eq!(b.live_allocations(), 2);
                    head.check_replica_source(&original).unwrap();
                    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
                    assert!(matches!(
                        staged.publish(),
                        Err(SessionError::StateConflict(StateConflict::Cancelled))
                    ));
                    break;
                }
            }
        }
        assert_eq!((a.live_allocations(), b.live_allocations()), (2, 0));
        head.check_replica_source(&original).unwrap();
    }
    let (step, saved) = ready(&a, reserve(&head))
        .publish_with_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!(saved.version(), step.state.version());
    assert_eq!(saved.version().epoch(), 1);
    check_values(&saved, &[3., 93., 1., 94.], 4.);
}

#[test]
fn a_lost_standby_fence_after_copy_prevents_publication() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("staged-primary", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("staged-backup", "growth-late-failure", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let original = head.pin().unwrap();
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let mut pending = ready(&a, ticket)
        .prefetch_standby(&b.plan, COPY, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let staged = loop {
        match pending.advance().unwrap() {
            std::ops::ControlFlow::Continue(next) => pending = next,
            std::ops::ControlFlow::Break(staged) => break staged,
        }
    };
    let other = start(&b.plan, &spec);
    ready(&b, reserve(&other)).publish().unwrap();
    let failure = b
        .plan
        .warmup(reserve(&other), &[], &mut b.outputs(), 65536)
        .err()
        .unwrap();
    assert!(
        failure.to_string().contains("fixture replay fence failed"),
        "{failure}"
    );
    let err = staged.publish().err().unwrap();
    assert!(err.to_string().contains("Quarantined"), "{err}");
    head.check_replica_source(&original).unwrap();
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    let next = ready(&a, reserve(&head)).publish().unwrap();
    assert_eq!(next.state.version().epoch(), 1);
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
        .plan_transition(ticket, &[change(&seed)])
        .unwrap()
        .stage(LIMITS)
        .unwrap()
        .warmup(&[], &mut b.outputs(), 65536)
        .unwrap();
    // Cost planning observes the private, grown layout without reading it back.
    let before = (a.bytes(), b.bytes(), c.bytes());
    assert_eq!(old.get().checkpoint_bytes().unwrap(), 20);
    assert_eq!(candidate.checkpoint_bytes().unwrap(), 36);
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), before);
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
    // A uploads 20 bytes at startup. Growth reads only the 4-byte carry
    // and the 12 bytes ending at the second row's live element.
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (36, 72, 36));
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
fn host_prefetch_yields_to_a_writer_and_only_transfers_complete_versions() {
    let (group, spec) = profiles();
    let mut cpu = host_profile(&group, &spec, 2);
    let (_d, dst) = fixture("yield-upload", "growth-target", &group, &spec, 2);
    let host = StateHandle::new(initial_bundle(&spec));
    let alias = host.clone();
    let pin = host.pin().unwrap();
    let plan = || dst.plan.plan_upload(&pin).unwrap().keep_host();
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 20,
    };
    let baseline = dst.live_allocations();
    assert_eq!(
        plan().transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 20 }
    );
    assert!(
        plan()
            .prefetch(
                &host,
                ResidentTransferLimits {
                    device_inputs: 19,
                    ..limits
                }
            )
            .is_err()
    );
    assert!(matches!(
        plan().prefetch(&pin.fork(), limits),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert_eq!((dst.bytes(), dst.live_allocations()), (0, baseline));

    let partial = || {
        let pending = plan().prefetch(&host, limits).unwrap();
        assert_eq!(
            pending.next_transfer(),
            ("v", ResidentTransferStep::Upload(4))
        );
        let pending = pending.advance().unwrap().continue_value().unwrap();
        assert_eq!(
            pending.next_transfer(),
            ("x", ResidentTransferStep::Upload(16))
        );
        assert_eq!(
            dst.last_source(),
            pin.get().get("v").unwrap().as_bytes().as_ptr() as usize
        );
        assert_eq!(dst.live_allocations(), baseline + 1);
        pending
    };
    drop(partial());
    assert_eq!((dst.bytes(), dst.live_allocations()), (4, baseline));
    let pending = partial();
    let next = cpu
        .run(host.reserve(pin.version()).unwrap(), &[])
        .unwrap()
        .state;
    assert!(matches!(
        pending.advance(),
        Err(SessionError::StateConflict(StateConflict::Stale {
            expected: 0,
            actual: 1
        }))
    ));
    assert_eq!((dst.bytes(), dst.live_allocations()), (8, baseline));

    let stage = || {
        dst.plan
            .plan_upload(&next)
            .unwrap()
            .stage(&host, limits)
            .unwrap()
    };
    let candidate = stage();
    let writer = host.reserve(next.version()).unwrap();
    assert!(matches!(
        candidate.take_over(&host),
        Err(SessionError::StateConflict(StateConflict::Busy))
    ));
    drop(writer);
    assert_eq!(alias.version().unwrap(), *next.version());
    assert_eq!(dst.live_allocations(), baseline);
    let complete = dst
        .plan
        .plan_upload(&next)
        .unwrap()
        .keep_host()
        .prefetch(&host, limits)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap()
        .advance()
        .unwrap()
        .break_value()
        .unwrap();
    let before = (dst.bytes(), dst.live_allocations());
    let active = complete.take_over(&host).unwrap();
    let copy = active.pin().unwrap().host_standby().unwrap();
    assert!(std::ptr::eq(copy.get(), next.get()));
    assert_eq!((dst.bytes(), dst.live_allocations()), before);
    assert_eq!(alias.version(), Err(StateConflict::Revoked));
    assert_eq!(active.version().unwrap(), *next.version());
    check_values(&active.pin().unwrap(), &[3., 93., 1., 94.], 4.);
    let committed = ready(&dst, reserve(&active)).publish().unwrap();
    assert_eq!(committed.state.version().epoch(), 2);
    assert!(committed.state.host_standby().is_none());
    check_values(&committed.state, &[7., 97., 5., 98.], 8.);
}

#[test]
fn host_upload_revalidates_the_writer_and_device_after_staging() {
    let (group, spec) = profiles();
    let mut cpu = host_profile(&group, &spec, 2);
    let (_d, dst) = fixture("upload-fence", "growth-fence-failure", &group, &spec, 2);
    let host = StateHandle::new(initial_bundle(&spec));
    let pin = host.pin().unwrap();
    let stale = dst
        .plan
        .plan_upload(&pin)
        .unwrap()
        .stage(&host, COPY)
        .unwrap();
    let next = cpu
        .run(host.reserve(pin.version()).unwrap(), &[])
        .unwrap()
        .state;
    assert!(matches!(
        stale.take_over(&host),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    let staged = dst
        .plan
        .plan_upload(&next)
        .unwrap()
        .stage(&host, COPY)
        .unwrap();
    let other = start(&dst.plan, &spec);
    assert!(
        dst.plan
            .warmup(reserve(&other), &[], &mut dst.outputs(), 65536)
            .is_err()
    );
    let error = staged.take_over(&host).err().expect("lost target");
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let resumed = cpu.run(host.reserve(next.version()).unwrap(), &[]).unwrap();
    assert_eq!(resumed.state.version().epoch(), 2);
    assert_eq!(resumed.state.get().get("v").unwrap().to_vec_f32(), [8.]);
}

#[test]
fn returning_to_the_same_device_buffers_cannot_revive_an_old_installation() {
    let (group, spec) = profiles();
    let mut cpu = host_profile(&group, &spec, 2);
    let (_b, b) = fixture("return-retained", "growth-target", &group, &spec, 2);
    let host = StateHandle::new(initial_bundle(&spec));
    let pin = host.pin().unwrap();
    let saved = b.plan.upload_checkpoint(&pin, COPY).unwrap();
    assert!(saved.host_standby().is_none());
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
