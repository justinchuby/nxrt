use super::*;

const SHARE: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 0,
    device_inputs: 0,
};
const BRIDGE: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 4,
    device_inputs: 8,
};

fn initial(plan: &ResidentFeedbackSession) -> ResidentHandle {
    let host = plan
        .layout
        .spec
        .initial(vec![
            ("v", Tensor::from_f32(&[1], &[2.]).unwrap()),
            ("x", Tensor::from_f32(&[1], &[1.]).unwrap()),
        ])
        .unwrap();
    plan.start(&host).unwrap()
}

fn advance(plan: &ResidentFeedbackSession, head: &ResidentHandle) {
    plan.warmup(reserve(head), &[], &mut loans(plan), 65536)
        .unwrap()
        .publish()
        .unwrap();
}

fn assert_pair(pin: &ResidentPin, x: f32, v: f32) {
    let host = pin
        .get()
        .download(&HostTensorAllocator::standalone())
        .unwrap();
    assert_eq!(host.get("x").unwrap().to_vec_f32(), [x]);
    assert_eq!(host.get("v").unwrap().to_vec_f32(), [v]);
}

fn same_runtime(plugin: StrictDevicePluginSpec) {
    let (group, spec) = paired_schema(false);
    let (provider, session) = paired_session(plugin, &group);
    let from = bind_pair(&provider, &session, &spec, false);
    let to = bind_pair(&provider, &session, &spec, false);
    let head = initial(&from);
    advance(&from, &head);
    let old = head.pin().unwrap();
    // A branch can switch on its first forward without installing the
    // source as a new head or funding another upload.
    let branch = old.fork();
    let inputs = to
        .plan_transition(reserve(&branch), &[])
        .unwrap()
        .stage(SHARE)
        .unwrap();
    let ready = inputs.warmup(&[], &mut loans(&to), 65536).unwrap();
    assert_eq!(branch.version().unwrap().epoch(), 0);
    let switched = ready.publish().unwrap().state;
    assert_eq!(switched.version().epoch(), 1);
    drop(branch);
    head.check_replica_source(&old).unwrap();
    let route = to.plan_handoff(&old).unwrap();
    assert_eq!(route.transfer(), ResidentTransfer::Shared { bytes: 8 });
    let late = to.plan_handoff(&old).unwrap().stage(&head, SHARE).unwrap();
    let orphan = to.plan_handoff(&old).unwrap().stage(&head, SHARE).unwrap();
    assert!(matches!(
        orphan.install(&old.fork()),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    route.stage(&head, SHARE).unwrap().install(&head).unwrap();
    assert!(matches!(
        late.install(&head),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    assert_eq!(&head.version().unwrap(), old.version());
    drop((from, session, provider));
    let prior = old.try_into_value().ok().unwrap().into_values();
    // The transferred readers hold the actual allocations. The C fixture
    // rejects the next dispatch if it observes more than two seed uploads.
    for value in prior {
        assert!(value.try_into_allocation().is_err());
    }
    advance(&to, &head);
    assert_pair(&head.pin().unwrap(), 11., 7.);
    assert_pair(&switched, 11., 7.);
}

#[test]
fn shared_runtime_rebinds_without_transfers_and_pins_the_original_buffers() {
    let (_dir, plugin) = pair_fixture("share-handoff", "feedback-pair");
    same_runtime(plugin);
}

#[test]
fn preuploaded_host_version_can_resume_under_another_binding_on_the_runtime() {
    let (_dir, plugin) = pair_fixture("preupload", "feedback-pair");
    let (group, spec) = paired_schema(false);
    let (provider, session) = paired_session(plugin, &group);
    let from = bind_pair(&provider, &session, &spec, false);
    let to = bind_pair(&provider, &session, &spec, false);
    let host = StateHandle::new(
        spec.initial(vec![
            ("v", Tensor::from_f32(&[1], &[2.]).unwrap()),
            ("x", Tensor::from_f32(&[1], &[1.]).unwrap()),
        ])
        .unwrap(),
    );
    let replica = from
        .upload_checkpoint(&host.pin().unwrap(), BRIDGE)
        .unwrap();
    let active = to.take_over_replica(&host, &replica).unwrap();
    drop((from, replica, session, provider, host));
    advance(&to, &active);
    assert_pair(&active.pin().unwrap(), 4., 3.);
}

fn siblings(source: StrictDevicePluginSpec, target: StrictDevicePluginSpec) {
    let (group, spec) = paired_schema(false);
    let (provider, session) = paired_session(source, &group);
    let from = bind_pair(&provider, &session, &spec, false);
    let (provider2, session2) = paired_session(target, &group);
    let to = bind_pair(&provider2, &session2, &spec, false);
    let head = initial(&from);
    advance(&from, &head);
    drop((from, provider, session));
    let old = head.pin().unwrap();
    let branch = old.fork();
    let plan = to.plan_handoff(&old).unwrap();
    assert_eq!(
        plan.transfer(),
        ResidentTransfer::ViaHost {
            bytes_per_direction: 8,
            peak_staging_bytes: 4
        }
    );
    for limit in [0, 3] {
        let e = to
            .plan_handoff(&old)
            .unwrap()
            .stage(
                &head,
                ResidentTransferLimits {
                    host_staging: limit,
                    ..BRIDGE
                },
            )
            .err()
            .unwrap();
        assert!(e.to_string().contains("4 Host staging bytes"), "{e}");
    }
    assert!(
        to.stream()
            .import_resident(to.stream(), old.get().get("v").unwrap(), 0)
            .is_err()
    );
    let replica = plan.stage(&head, BRIDGE).unwrap();
    drop((session2, provider2));
    replica.install(&head).unwrap();
    assert_eq!(head.version().unwrap(), *old.version());
    advance(&to, &head);
    assert_eq!(head.version().unwrap().epoch(), 2);
    assert_pair(&head.pin().unwrap(), 11., 7.);
    assert_pair(&branch.pin().unwrap(), 4., 3.);
}

#[test]
fn independent_sessions_transfer_both_slots_with_one_slot_of_host_staging() {
    let (_a, source) = pair_fixture("bridge-a", "feedback-pair");
    let (_b, target) = pair_fixture("bridge-b", "feedback-pair");
    siblings(source, target);
}

#[test]
fn failed_second_upload_quarantines_only_destination_and_never_installs_a_partial_pair() {
    let (_a, source) = pair_fixture("fail-a", "feedback-feed");
    let (_b, target) = pair_fixture("fail-b", "feedback-copy-failure");
    let (group, spec) = paired_schema(false);
    let (provider, session) = paired_session(source, &group);
    let from = bind_pair(&provider, &session, &spec, false);
    let (provider, session) = paired_session(target, &group);
    let to = bind_pair(&provider, &session, &spec, false);
    let head = initial(&from);
    let old = head.pin().unwrap();
    let e = to
        .plan_handoff(&old)
        .unwrap()
        .stage(&head, BRIDGE)
        .err()
        .unwrap();
    let message = e.to_string();
    assert!(
        message.contains("slot \"v\"")
            && message.contains("second slot")
            && message.contains("quarantined"),
        "{message}"
    );
    assert!(
        to.stream()
            .allocate(4)
            .err()
            .unwrap()
            .to_string()
            .contains("Quarantined")
    );
    assert_eq!(head.version().unwrap(), *old.version());
    advance(&from, &head);
    assert_pair(&head.pin().unwrap(), 4., 3.);
    assert_pair(&old, 1., 2.);
}

#[test]
fn migration_racing_writer_and_revocation_cannot_replace_newer_data() {
    let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("race-handoff");
    let group = SharedWeightGroup::new("filter");
    let (provider, session) = build(&path, &group);
    let spec = schema(&group);
    let program = session
        .resident_program()
        .unwrap()
        .require_owner(&provider)
        .unwrap();
    let bind = |spec| program.prepare_feedback(spec, &[PORT]).unwrap();
    let from = bind(&spec);
    let to = bind(&spec);
    let head = from.start(&seed(&spec)).unwrap();
    let old = head.pin().unwrap();
    assert!(bind(&schema(&group)).plan_handoff(&old).is_err());
    let stage = || to.plan_handoff(&old).unwrap().stage(&head, SHARE);
    let stale = stage().unwrap();
    let moved = stage().unwrap();
    let writer = reserve(&head);
    moved.install(&head).unwrap();
    let pending = submit(&from, writer, 7);
    assert!(matches!(
        stage(),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    assert!(
        to.plan_handoff(&head.pin().unwrap())
            .unwrap()
            .stage(&head, SHARE)
            .err()
            .unwrap()
            .to_string()
            .contains("PendingDispatch")
    );
    pending.finish().unwrap().publish().unwrap();
    assert!(matches!(
        stale.install(&head),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    check(&head.pin().unwrap(), 8.);
    let replica = to
        .plan_handoff(&head.pin().unwrap())
        .unwrap()
        .stage(&head, SHARE)
        .unwrap();
    head.revoke();
    assert!(matches!(
        replica.install(&head),
        Err(SessionError::StateConflict(StateConflict::Revoked))
    ));
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH"]
fn cuda_resident_handoff_shares_and_bridges() {
    same_runtime(cuda_plugin());
    siblings(cuda_plugin(), cuda_plugin());
}

fn history_plans(a: &Path, b: &Path) -> ([ResidentFeedbackSession; 2], TensorStateSpec) {
    let group = SharedWeightGroup::new("filter");
    let spec = schema(&group);
    let bind = |path: &Path| {
        let (provider, session) = build(path, &group);
        session
            .resident_program()
            .unwrap()
            .require_owner(&provider)
            .unwrap()
            .prepare_feedback(&spec, &[PORT])
            .unwrap()
    };
    ([bind(a), bind(b)], spec)
}

#[test]
fn fenced_standby_recovers_after_lost_submission_without_another_host_bridge() {
    let (_a, a) = crate::plugin_provider::domain_tests::device_fixture("primary");
    let (_b, b) = crate::plugin_provider::domain_tests::device_fixture("standby");
    let ([primary, standby], spec) = history_plans(&a, &b);
    let head = primary.start(&seed(&spec)).unwrap();
    let pin = submit(&primary, reserve(&head), 7)
        .finish()
        .unwrap()
        .publish()
        .unwrap()
        .state;
    let backup = standby
        .plan_handoff(&pin)
        .unwrap()
        .stage(&head, BRIDGE)
        .unwrap()
        .into_pin()
        .unwrap();
    let late = primary
        .plan_handoff(&pin)
        .unwrap()
        .stage(&head, SHARE)
        .unwrap();
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    assert!(submit(&primary, ticket, 14).finish().is_err());
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert!(
        late.into_pin()
            .err()
            .unwrap()
            .to_string()
            .contains("Quarantined")
    );
    assert!(
        standby
            .plan_handoff(&pin)
            .unwrap()
            .stage(&head, BRIDGE)
            .is_err()
    );
    let repair = standby
        .plan_handoff(&pin)
        .unwrap()
        .with_replica(&backup)
        .unwrap();
    assert_eq!(repair.transfer(), ResidentTransfer::Shared { bytes: 4 });
    repair.stage(&head, SHARE).unwrap().install(&head).unwrap();
    assert_eq!(&head.version().unwrap(), pin.version());
    drop((backup, primary, pin));
    // The fixture checks the input history before advancing it.
    let next = submit(&standby, reserve(&head), 8)
        .finish()
        .unwrap()
        .publish()
        .unwrap()
        .state;
    assert_eq!(next.version().epoch(), 2);
    check(&next, 9.);
}

#[test]
fn quarantined_after_staging_cannot_displace_a_healthy_source() {
    let (_a, a) = crate::plugin_provider::domain_tests::device_fixture("handoff-live");
    let (_b, b) = crate::plugin_provider::domain_tests::device_fixture("handoff-lost");
    let ([from, to], spec) = history_plans(&a, &b);
    let head = from.start(&seed(&spec)).unwrap();
    let old = head.pin().unwrap();
    let checkpoint = old
        .host_checkpoint(&HostTensorAllocator::standalone(), 8)
        .unwrap();
    let archived = to.upload_checkpoint(&checkpoint, BRIDGE).unwrap();
    let other = to.start(&seed(&spec)).unwrap();
    // Moving to another plan requires an idle target. A busy rejection
    // spends neither the expected version nor the right to retry.
    let pending = submit(&to, reserve(&other), 7);
    let error = reserve(&head).restore(&archived).unwrap_err();
    assert!(error.to_string().contains("PendingDispatch"), "{error}");
    assert_eq!(head.version().unwrap(), *old.version());
    drop(pending.finish().unwrap());
    let restored = reserve(&head).restore(&archived).unwrap();
    assert_eq!(restored.epoch(), 1);
    check(&head.pin().unwrap(), 7.);
    reserve(&head).restore(&old).unwrap();

    // Prepare new candidates for the current parent epoch. A different
    // submission loses its fence after their successful upload.
    let old = head.pin().unwrap();
    let replica = to.plan_handoff(&old).unwrap().stage(&head, BRIDGE).unwrap();
    let (child, point) = old.fork_for_promotion();
    let selected = to
        .upload_checkpoint(
            &child
                .pin()
                .unwrap()
                .host_checkpoint(&HostTensorAllocator::standalone(), 8)
                .unwrap(),
            BRIDGE,
        )
        .unwrap();
    assert!(submit(&to, reserve(&other), 14).finish().is_err());
    let error = replica.install(&head).unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let writer = reserve(&head);
    let receipt = writer.receipt();
    let error = writer
        .promote(&point, &selected)
        .err()
        .expect("unusable child");
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    let error = reserve(&head).restore(&archived).unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    let fork = archived.fork();
    let error = reserve(&fork).restore(&fork.pin().unwrap()).unwrap_err();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(head.version().unwrap(), *old.version());
    let next = submit(&from, reserve(&head), 7)
        .finish()
        .unwrap()
        .publish()
        .unwrap();
    check(&next.state, 8.);
}

#[test]
fn variable_spec_does_not_authorize_a_different_concrete_slot_extent() {
    let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("shape-handoff");
    let group = SharedWeightGroup::new("filter");
    let spec = schema(&group);
    let (provider, session) = build(&path, &group);
    let program = session
        .resident_program()
        .unwrap()
        .require_owner(&provider)
        .unwrap();
    let bind = || program.prepare_feedback(&spec, &[PORT]).unwrap();
    let from = bind();
    let mut to = bind();
    // Simulate a second static profile under the same AtMost(2) schema.
    // No kernel or transfer may see this deliberately inconsistent fixture.
    Rc::get_mut(&mut to.layout).unwrap().slots[0].1[1] = 2;
    let head = from.start(&seed(&spec)).unwrap();
    let old = head.pin().unwrap();
    let error = to.plan_handoff(&old).err().unwrap().to_string();
    assert!(
        error.contains("history") && error.contains("[1, 2]"),
        "{error}"
    );
    check(&old, 7.);
}

#[test]
fn lost_second_readback_quarantines_source_and_allows_independent_target_recovery() {
    let (_a, source) = pair_fixture("read-fail-a", "feedback-read-failure");
    let (_b, target) = pair_fixture("read-fail-b", "feedback-feed");
    let (group, spec) = paired_schema(false);
    let (provider, session) = paired_session(source, &group);
    let from = bind_pair(&provider, &session, &spec, false);
    let (provider, session) = paired_session(target, &group);
    let to = bind_pair(&provider, &session, &spec, false);
    let head = initial(&from);
    let old = head.pin().unwrap();
    let e = to
        .plan_handoff(&old)
        .unwrap()
        .stage(&head, BRIDGE)
        .err()
        .unwrap();
    assert!(
        matches!(&e, SessionError::ResidentHandoff { slot, .. } if slot == "v"),
        "{e}"
    );
    assert!(e.to_string().contains("quarantined"), "{e}");
    assert_eq!(head.version().unwrap(), *old.version());
    assert!(from.stream().ensure_idle().is_err());
    assert!(
        old.get()
            .download(&HostTensorAllocator::standalone())
            .is_err()
    );
    let recovered = initial(&to);
    advance(&to, &recovered);
    assert_pair(&recovered.pin().unwrap(), 4., 3.);
}

fn standby_across_replay(primary: StrictDevicePluginSpec, standby: StrictDevicePluginSpec) {
    let (group, spec) = paired_schema(true);
    let (provider, session) = paired_session(primary, &group);
    let plan = bind_pair(&provider, &session, &spec, true);
    let sibling = bind_pair(&provider, &session, &spec, true);
    let (backup_provider, backup_session) = paired_session(standby, &group);
    let target = bind_pair(&backup_provider, &backup_session, &spec, true);
    let seed = spec
        .initial(vec![("x", Tensor::from_f32(&[1], &[1.]).unwrap())])
        .unwrap();
    let head = plan.start(&seed).unwrap();
    let feed = plan.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    let mut cycle = plan
        .prepare_cycle(head.pin().unwrap().get(), &[&feed], &mut loans(&plan), true)
        .unwrap();
    let limits = ResidentTransferLimits {
        host_staging: 4,
        device_inputs: 4,
    };
    let mut snapshots = vec![];
    for output in [3f32, 6., 12., 24.] {
        let before = head.version().unwrap();
        let ready = cycle.run(reserve(&head)).unwrap();
        assert!(ready.standby_transfer(&sibling).is_err());
        let (step, saved) = ready
            .publish_with_standby(&target, limits, |candidate| {
                assert_eq!(candidate.output_count(), 1);
                candidate.with_readback(0, 4, |v| assert_eq!(v, output.to_ne_bytes()))?;
                assert_eq!(head.version().unwrap(), before);
                Ok(StateDecision::Publish)
            })
            .unwrap()
            .unwrap();
        assert_eq!(saved.version(), step.state.version());
        assert_eq!(
            plan.stream().readback(&step.outputs[0]).unwrap(),
            output.to_ne_bytes()
        );
        snapshots.push(saved);
    }
    assert_eq!(cycle.captured_count(), 2);
    // Both primary banks have been overwritten. No backup may retain
    // either bank or borrow the ordinary output that shares its lifetime.
    drop((cycle, head, feed, plan, sibling, session, provider));
    for (saved, x) in snapshots.iter().zip([4f32, 10., 22., 46.]) {
        let bytes = target
            .stream()
            .readback(saved.get().get("x").unwrap())
            .unwrap();
        assert_eq!(bytes, x.to_ne_bytes());
    }
}

#[test]
fn captured_standby_preserves_old_versions_after_both_banks_are_reused() {
    let (_a, primary) = pair_fixture("captured-primary", "feedback-feed");
    let (_b, standby) = pair_fixture("captured-spare", "feedback-feed");
    standby_across_replay(primary, standby);
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH"]
fn cuda_captured_standby_preserves_old_versions() {
    standby_across_replay(cuda_plugin(), cuda_plugin());
}

// With v supplied as an ordinary feed, the two Adds compute
// y = x + v, x' = x + y. Only x crosses the recovery boundary.
fn recapture_after_lost_replay(target: StrictDevicePluginSpec) {
    let (_dir, source) = pair_fixture("lost-replay", "feedback-feed");
    let (group, spec) = paired_schema(true);
    let bind = |plugin| {
        let (provider, session) = paired_session(plugin, &group);
        bind_pair(&provider, &session, &spec, true)
    };
    let plan = bind(source);
    let seed = spec
        .initial(vec![("x", Tensor::from_f32(&[1], &[1.]).unwrap())])
        .unwrap();
    let head = plan.start(&seed).unwrap();
    let prepare = |p: &ResidentFeedbackSession, v: f32| {
        let feed = p.upload_input(1, &v.to_ne_bytes()).unwrap();
        p.prepare_cycle(head.pin().unwrap().get(), &[&feed], &mut loans(p), true)
            .unwrap()
    };
    let host = HostTensorAllocator::standalone();
    let mut old = prepare(&plan, 2.);
    old.run(reserve(&head)).unwrap().publish().unwrap();
    let (_, saved) = old
        .run(reserve(&head))
        .unwrap()
        .publish_with_checkpoint(&host, 4, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!(old.captured_count(), 2);
    assert_eq!(saved.get().get("x").unwrap().to_vec_f32(), [10.]);

    // The source fixture treats -2 as a lost fence after submitting
    // a replay. The destination evaluates the same feed normally.
    let retry = -2f32;
    old.refill_input(1, &retry.to_ne_bytes()).unwrap();
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let err = old.run(ticket).err().unwrap();
    assert!(
        err.to_string().contains("fixture replay fence failed"),
        "{err}"
    );
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert!(plan.stream().ensure_idle().is_err());
    assert_eq!(&head.version().unwrap(), saved.version());

    let next = bind(target);
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 4,
    };
    next.stage_repair(&head, &saved, limits)
        .unwrap()
        .install(&head)
        .unwrap();
    assert_eq!(&head.version().unwrap(), saved.version());
    let stale = old.run(reserve(&head)).err().unwrap();
    assert!(
        stale.to_string().contains("foreign resident state"),
        "{stale}"
    );
    drop((old, plan, saved));

    let mut cycle = prepare(&next, retry);
    assert_eq!(cycle.captured_count(), 0);
    // Record A -> B and B -> A, then replay the first direction.
    for count in [1, 2] {
        cycle.run(reserve(&head)).unwrap().publish().unwrap();
        assert_eq!(cycle.captured_count(), count);
    }
    let done = cycle.run(reserve(&head)).unwrap().publish().unwrap();
    assert_eq!(cycle.captured_count(), 2);
    assert_eq!(done.state.version().epoch(), 5);
    assert_eq!(
        next.stream().readback(&done.outputs[0]).unwrap(),
        32f32.to_ne_bytes()
    );
    let final_state = done.state.get().download(&host).unwrap();
    assert_eq!(final_state.get("x").unwrap().to_vec_f32(), [66.]);
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
}

#[test]
fn lost_replay_recaptures_only_on_the_repaired_banks() {
    let (_dir, target) = pair_fixture("recapture", "feedback-pair");
    recapture_after_lost_replay(target);
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH with graph capture"]
fn cuda_recaptures_after_lost_replay() {
    recapture_after_lost_replay(cuda_plugin());
}
