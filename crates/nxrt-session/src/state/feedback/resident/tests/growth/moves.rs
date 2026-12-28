//! Exercise the real session boundary with the strict plugin fixture.
use super::*;

const UPLOAD: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 0,
    device_inputs: 20,
};

fn first_device_result(
    primary: &ResidentFeedbackSession,
    writer: WriteTicket<TensorState>,
) -> ReadyResidentStep<TensorState, ()> {
    primary
        .plan_transition_from_host(writer, &[])
        .unwrap()
        .stage(UPLOAD)
        .unwrap()
        .enqueue(&[], &mut outputs(primary), &mut vec![])
        .unwrap()
        .finish()
        .unwrap()
}

const BACKUP: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 16,
    device_inputs: 20,
};

fn move_with_standby(
    spec: &TensorStateSpec,
    primary: &ResidentFeedbackSession,
    standby: &ResidentFeedbackSession,
    after_commit: impl FnOnce(&ResidentHandle),
) {
    let host = StateHandle::new(wide_seed(spec));
    let initial = host.pin().unwrap();
    let writer = host.reserve(initial.version()).unwrap();
    let receipt = writer.receipt();
    // A standby protects the new profile, even when the writer owns a
    // wider cut. It neither retains nor uploads that original padding.
    let seed = Tensor::from_f32(&[2, 2], &[0., 91., 0., 92.]).unwrap();
    let ready = primary
        .plan_transition_from_host(writer, &[change(&seed)])
        .unwrap()
        .stage(BACKUP)
        .unwrap()
        .enqueue(&[], &mut outputs(primary), &mut vec![])
        .unwrap()
        .finish()
        .unwrap();
    assert_eq!(ready.checkpoint_bytes().unwrap(), 20);
    assert_eq!(
        ready.standby_transfer(standby).unwrap(),
        ResidentTransfer::ViaHost {
            bytes_per_direction: 20,
            peak_staging_bytes: 16,
        }
    );
    let (head, step) = ready
        .publish_to_device_with_standby(standby, BACKUP)
        .unwrap();
    assert_eq!(host.version(), Err(StateConflict::Revoked));
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(step.state.version().clone()))
    );
    drop(step);
    after_commit(&head);
    let active = head.pin().unwrap();
    let backup = active.device_standby().unwrap();
    assert_eq!(backup.version(), active.version());
    assert_eq!(active.version().epoch(), 1);
    assert!(backup.device_standby().is_none());
    assert!(active.host_standby().is_none());

    // Recover from the committed head alone. Neither another Host transfer
    // nor installing the standby as an intermediate epoch is necessary.
    let resume = standby.plan_transition(reserve(&head), &[]).unwrap();
    assert_eq!(
        resume.cost(),
        ResidentTransitionCost {
            shared_bytes: 20,
            ..Default::default()
        }
    );
    let next = resume
        .stage(Default::default())
        .unwrap()
        .warmup(&[], &mut outputs(standby), 65536)
        .unwrap()
        .publish()
        .unwrap();
    assert_eq!(next.state.version().epoch(), 2);
    check_values(&next.state, &[7., 97., 5., 98.], 8.);
    check_values(&backup, &[3., 93., 1., 94.], 4.);
    assert_eq!(initial.get().get("v").unwrap().to_vec_f32(), [2.]);
}

#[test]
fn first_device_commit_survives_primary_loss_on_a_standby() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("first-primary", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("first-standby", "growth-target", &group, &spec, 2);
    move_with_standby(&spec, &a.plan, &b.plan, |head| {
        assert_eq!((a.bytes(), b.bytes()), (40, 20));
        assert!(
            a.plan
                .warmup(reserve(head), &[], &mut a.outputs(), 65536)
                .is_err()
        );
        assert!(a.plan.stream().is_quarantined().unwrap());
    });
    // The only later transfers are two explicit validation downloads.
    assert_eq!((a.bytes(), b.bytes()), (40, 60));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Apple Silicon, NXRT_MLX_PLUGIN_PATH and ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1"]
fn mlx_resident_first_device_standby() {
    let (group, spec) = profiles();
    let (cpu, manager, governor, _) = crate::host_tensor_tests::fixture(16);
    let a = build_plan(mlx_plugin(), &group, &spec, 2, cpu.clone());
    let b = build_plan(mlx_plugin(), &group, &spec, 2, cpu);
    move_with_standby(&spec, &a, &b, |head| {
        use crate::plugin_interop::PluginDeviceIo;
        let (_, io) = PluginDeviceIo::measure(|| {
            for plan in [&b, &a] {
                let pin = head.pin().unwrap();
                plan.plan_handoff(&pin)
                    .unwrap()
                    .stage(head, Default::default())
                    .unwrap()
                    .install_with_standby(head, Some(ResidentStandby::Device(&pin)))
                    .unwrap();
            }
        });
        assert_eq!(io, PluginDeviceIo::default());
    });
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn first_device_backup_failure_or_cancellation_keeps_host_authoritative() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("first-keep", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("first-fault", "growth-upload-failure", &group, &spec, 2);
    let host = StateHandle::new(initial_bundle(&spec));
    let base = host.pin().unwrap();
    let writer = || host.reserve(base.version()).unwrap();
    let attempt = || first_device_result(&a.plan, writer());
    let ready = attempt();
    assert!(ready.standby_transfer(&a.plan).is_err());
    let short = ResidentTransferLimits {
        host_staging: 15,
        ..BACKUP
    };
    assert!(
        ready
            .publish_to_device_with_standby(&b.plan, short)
            .is_err()
    );
    assert_eq!((a.bytes(), b.bytes()), (20, 0));

    let ticket = writer();
    let receipt = ticket.receipt();
    let err = first_device_result(&a.plan, ticket)
        .publish_to_device_with_standby(&b.plan, BACKUP)
        .err()
        .unwrap();
    assert!(
        matches!(&err, SessionError::ResidentHandoff {slot, ..} if slot == "x"),
        "{err}"
    );
    assert!(b.plan.stream().is_quarantined().unwrap());
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    host.check_replica_source(&base).unwrap();
    assert_eq!(a.live_allocations(), 0);

    // The first result can also be backed in Host memory. A cancellation
    // between the two reads must not spend the remaining payload.
    let allocator = HostTensorAllocator::standalone();
    let ticket = writer();
    let cancel = ticket.cancellation();
    let reads = first_device_result(&a.plan, ticket)
        .prefetch_checkpoint(&allocator, 20)
        .unwrap();
    assert_eq!(reads.next_slot(), ("v", 4));
    let reads = reads.advance().unwrap().continue_value().unwrap();
    assert_eq!(reads.next_slot(), ("x", 16));
    let before = a.bytes();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = attempt();
    assert!(matches!(
        reads.advance(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(a.bytes(), before + 20);
    host.check_replica_source(&base).unwrap();
    let reads = retry.prefetch_checkpoint(&allocator, 20).unwrap();
    let reads = reads.advance().unwrap().continue_value().unwrap();
    let staged = reads.advance().unwrap().break_value().unwrap();
    host.check_replica_source(&base).unwrap();
    let (head, step) = staged.publish_to_device().unwrap();
    let saved = head.pin().unwrap().host_standby().unwrap();
    assert_eq!(saved.version(), step.state.version());
    assert_eq!(
        saved.get().get("x").unwrap().to_vec_f32(),
        [3., 93., 1., 94.]
    );
}

#[test]
fn first_device_move_rechecks_both_runtimes_and_writer_after_last_copy() {
    enum Fault {
        Primary,
        Standby,
        Cancel,
    }
    for fault in [Fault::Primary, Fault::Standby, Fault::Cancel] {
        let (group, spec) = profiles();
        let (_a, a) = fixture("first-fence", "growth-late-failure", &group, &spec, 2);
        let (_b, b) = fixture("second-fence", "growth-late-failure", &group, &spec, 2);
        let host = StateHandle::new(initial_bundle(&spec));
        let original = host.pin().unwrap();
        let ticket = host.reserve(original.version()).unwrap();
        let receipt = ticket.receipt();
        let cancel = ticket.cancellation();
        let mut pending = first_device_result(&a.plan, ticket)
            .prefetch_standby(&b.plan, BACKUP)
            .unwrap();
        let staged = loop {
            host.check_replica_source(&original).unwrap();
            assert!(receipt.outcome().is_none());
            match pending.advance().unwrap() {
                ControlFlow::Break(staged) => break staged,
                ControlFlow::Continue(next) => pending = next,
            }
        };
        assert_eq!((a.bytes(), b.bytes()), (40, 20));
        if matches!(fault, Fault::Cancel) {
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        } else {
            let target = if matches!(fault, Fault::Primary) {
                &a
            } else {
                &b
            };
            let other = start(&target.plan, &spec);
            if matches!(fault, Fault::Standby) {
                target
                    .plan
                    .warmup(reserve(&other), &[], &mut target.outputs(), 65536)
                    .unwrap()
                    .publish()
                    .unwrap();
            }
            assert!(
                target
                    .plan
                    .warmup(reserve(&other), &[], &mut target.outputs(), 65536)
                    .is_err()
            );
            assert!(target.plan.stream().is_quarantined().unwrap());
        }
        let err = staged.publish_to_device().err().unwrap();
        match fault {
            Fault::Cancel => assert!(matches!(
                err,
                SessionError::StateConflict(StateConflict::Cancelled)
            )),
            _ => assert!(err.to_string().contains("Quarantined"), "{err}"),
        }
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        host.check_replica_source(&original).unwrap();
        drop(host.reserve(original.version()).unwrap());
    }
}

#[test]
fn first_forward_moves_the_writer_in_both_directions() {
    let (group, spec) = profiles();
    let (_dir, gpu) = fixture("move-roundtrip", "growth-late-failure", &group, &spec, 2);
    let mut cpu = host_profile(&group, &spec, 2);
    let host = StateHandle::new(initial_bundle(&spec));
    let alias = host.clone();
    let initial = host.pin().unwrap();
    let ticket = host.reserve(initial.version()).unwrap();
    let receipt = ticket.receipt();
    let pending = gpu
        .plan
        .plan_transition_from_host(ticket, &[])
        .unwrap()
        .stage(UPLOAD)
        .unwrap()
        .enqueue(&[], &mut gpu.outputs(), &mut vec![])
        .unwrap();
    host.check_replica_source(&initial).unwrap();
    let first = pending.finish().unwrap();
    assert!(receipt.outcome().is_none());
    assert!(matches!(
        alias.reserve(initial.version()),
        Err(StateConflict::Busy)
    ));
    let (device, step) = first
        .publish_to_device_with_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    assert_eq!(alias.version(), Err(StateConflict::Revoked));
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(step.state.version().clone()))
    );
    let saved = step.state.host_standby().unwrap();
    assert_eq!(saved.version().epoch(), 1);
    assert_eq!(saved.get().get("v").unwrap().to_vec_f32(), [4.]);
    assert_eq!(gpu.bytes(), 40);

    // Lose the Device on the second forward. The stale initial pin and
    // a different branch cannot authorize a replay of the first step.
    assert!(
        gpu.plan
            .warmup(reserve(&device), &[], &mut gpu.outputs(), 65536)
            .is_err()
    );
    assert!(gpu.plan.stream().is_quarantined().unwrap());
    let before = gpu.bytes();
    let accept = |_: &[Tensor]| Ok(StateDecision::Publish);
    assert!(matches!(
        cpu.plan_from_resident(reserve(&device), Some(&initial), &[]),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert!(matches!(
        cpu.plan_from_resident(reserve(&step.state.fork()), Some(&saved), &[]),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert!(
        host_profile(&group, &spec, 4)
            .plan_from_resident(reserve(&device), Some(&saved), &[])
            .is_err()
    );
    let ticket = reserve(&device);
    let cancel = ticket.cancellation();
    assert!(matches!(
        cpu.plan_from_resident(ticket, Some(&saved), &[])
            .unwrap()
            .run(&[], 0, |results| {
                assert_eq!(results[0].to_vec_f32(), [7., 97., 5., 98.]);
                assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
                Ok(StateDecision::Publish)
            }),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert!(
        cpu.plan_from_resident(reserve(&device), Some(&saved), &[])
            .unwrap()
            .run(&[], 0, |_| Ok(StateDecision::Abort))
            .unwrap()
            .is_none()
    );
    device.check_replica_source(&step.state).unwrap();
    let ticket = reserve(&device);
    let receipt = ticket.receipt();
    let (resumed, second) = cpu
        .plan_from_resident(ticket, None, &[])
        .unwrap()
        .run(&[], 0, accept)
        .unwrap()
        .unwrap();
    assert_eq!(device.version(), Err(StateConflict::Revoked));
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(second.state.version().clone()))
    );
    assert_eq!(second.state.version().epoch(), 2);
    assert_eq!(
        second.state.get().get("x").unwrap().to_vec_f32(),
        [7., 97., 5., 98.]
    );
    let third = cpu
        .run(resumed.reserve(second.state.version()).unwrap(), &[])
        .unwrap();
    assert_eq!(third.state.get().get("v").unwrap().to_vec_f32(), [16.]);
    assert_eq!(gpu.bytes(), before);
    assert_eq!(initial.get().get("v").unwrap().to_vec_f32(), [2.]);
}

fn wide_seed(spec: &TensorStateSpec) -> TensorState {
    spec.initial(vec![
        (
            "x",
            Tensor::from_f32(&[2, 4], &[1., 91., 92., 93., -1., 94., 95., 96.]).unwrap(),
        ),
        ("v", Tensor::from_f32(&[1], &[2.]).unwrap()),
    ])
    .unwrap()
}

fn shrink_profiles(
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    wide: &ResidentFeedbackSession,
    narrow: &ResidentFeedbackSession,
) {
    let head = wide.start(wide_seed(spec)).unwrap();
    let old = head.pin().unwrap();
    let seed = Tensor::from_f32(&[2, 2], &[0., 7., 0., 8.]).unwrap();
    let resize = [change(&seed)];
    let expected = [3., 9., 1., 10.];
    let limits = ResidentTransferLimits {
        host_staging: 20,
        device_inputs: 20,
    };
    assert!(
        narrow
            .plan_transition(
                reserve(&head),
                &[PrefixResize {
                    live: 3,
                    ..resize[0]
                }]
            )
            .is_err()
    );

    // Reading the last live value crosses three padding elements. Only
    // the final two columns per row may reach the smaller graph.
    let plan = || narrow.plan_transition(reserve(&head), &resize).unwrap();
    assert_eq!(
        plan().cost(),
        ResidentTransitionCost {
            shared_bytes: 0,
            readback_bytes: 24,
            upload_bytes: 20,
            peak_staging_bytes: 20,
        }
    );
    assert!(
        plan()
            .stage(ResidentTransferLimits {
                host_staging: 19,
                ..limits
            })
            .is_err()
    );
    let mut pending = plan().prefetch(limits).unwrap();
    for action in [
        ResidentTransferStep::Readback(4),
        ResidentTransferStep::Upload(4),
        ResidentTransferStep::Readback(20),
    ] {
        assert_eq!(pending.next_transfer().1, action);
        pending = pending.advance().unwrap().continue_value().unwrap();
    }
    assert_eq!(
        pending.next_transfer(),
        ("x", ResidentTransferStep::Upload(16))
    );
    drop(pending);
    head.check_replica_source(&old).unwrap();
    let step = plan()
        .stage(limits)
        .unwrap()
        .warmup(&[], &mut outputs(narrow), 65536)
        .unwrap()
        .publish()
        .unwrap();
    assert_eq!(step.state.version().epoch(), 1);
    check_values(&step.state, &expected, 4.);

    // A Host consumer keeps both backing allocations until the first
    // forward completes. Its 20 B of logical inputs need 24 B of backing.
    let fork = old.fork();
    let mut host = host_profile(group, spec, 2);
    let read = host
        .plan_from_resident(reserve(&fork), None, &resize)
        .unwrap();
    let cost = read.cost();
    assert_eq!((cost.readback_bytes, cost.readback_overhead_bytes), (24, 4));
    assert_eq!((cost.copied_bytes, cost.initialized_bytes), (12, 8));
    assert!(read.run(&[], 23, |_| panic!("underfunded")).is_err());
    let (_, result) = host
        .plan_from_resident(reserve(&fork), None, &resize)
        .unwrap()
        .run(&[], 24, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!(result.state.get().get("x").unwrap().to_vec_f32(), expected);
    assert_eq!(result.state.get().get("v").unwrap().to_vec_f32(), [4.]);

    // A Host source can read disjoint rows directly, with no gap charge.
    let input = StateHandle::new(wide_seed(spec));
    let ticket = input.reserve(&input.version().unwrap()).unwrap();
    let cpu = host
        .plan_resize(ticket.base().get(), &resize)
        .unwrap()
        .stage(&[], 16)
        .unwrap();
    assert_eq!(cpu.state.get("x").unwrap().to_vec_f32(), expected);
    let upload = narrow.plan_transition_from_host(ticket, &resize).unwrap();
    assert_eq!(upload.cost().peak_staging_bytes, 16);
    let (_, step) = upload
        .stage(ResidentTransferLimits {
            host_staging: 16,
            ..limits
        })
        .unwrap()
        .warmup(&[], &mut outputs(narrow), 65536)
        .unwrap()
        .publish_to_device()
        .unwrap();
    check_values(&step.state, &expected, 4.);
    check_values(&old, &[1., 91., 92., 93., -1., 94., 95., 96.], 2.);
}

#[test]
fn shrink_strided_prefixes_before_the_first_forward_on_host_and_device() {
    let (group, spec) = profiles();
    let (_a, wide) = fixture("shrink-wide", "growth-source", &group, &spec, 4);
    let (_b, narrow) = fixture("shrink-narrow", "growth-target", &group, &spec, 2);
    shrink_profiles(&group, &spec, &wide.plan, &narrow.plan);
    assert_eq!(wide.live_allocations(), 0);
    assert_eq!(narrow.live_allocations(), 0);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Apple Silicon, NXRT_MLX_PLUGIN_PATH and ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1"]
fn mlx_resident_shrink_strided_profiles() {
    let (group, spec) = profiles();
    let (cpu, manager, governor, _) = crate::host_tensor_tests::fixture(20);
    let wide = build_plan(mlx_plugin(), &group, &spec, 4, cpu.clone());
    let narrow = build_plan(mlx_plugin(), &group, &spec, 2, cpu);
    shrink_profiles(&group, &spec, &wide, &narrow);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn shrinking_funds_the_source_span_and_quarantines_the_failed_upload() {
    let (group, spec) = profiles();
    let (_a, wide) = fixture("shrink-active", "growth-source", &group, &spec, 4);
    let head = wide.plan.start(wide_seed(&spec)).unwrap();
    let old = head.pin().unwrap();
    let seed = Tensor::from_f32(&[2, 2], &[0., 7., 0., 8.]).unwrap();
    let limits = ResidentTransferLimits {
        host_staging: 20,
        device_inputs: 20,
    };
    for budget in [19, 20] {
        let (cpu, manager, governor, _) = crate::host_tensor_tests::fixture(budget);
        let label = format!("shrink-fail-{budget}");
        let (_b, narrow) = fixture_on(&label, "growth-upload-failure", &group, &spec, 2, cpu);
        let before = wide.bytes();
        let (err, io) = crate::plugin_interop::PluginDeviceIo::measure(|| {
            narrow
                .plan
                .plan_transition(reserve(&head), &[change(&seed)])
                .unwrap()
                .stage(limits)
                .err()
                .unwrap()
        });
        assert_eq!(
            (io.readback.bytes, io.upload.bytes),
            ((wide.bytes() - before) as u64, narrow.bytes() as u64)
        );
        assert_eq!(io.upload.failures, u64::from(budget == 20));
        assert!(
            matches!(&err, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
            "{err}"
        );
        if budget == 19 {
            assert_eq!(
                (wide.bytes(), narrow.bytes(), narrow.live_allocations()),
                (before, 0, 0)
            );
            narrow.plan.stream().ensure_idle().unwrap();
        } else {
            assert_eq!((wide.bytes() - before, narrow.bytes()), (24, 20));
            assert_eq!(wide.last_destination(), narrow.last_source());
            assert!(narrow.plan.stream().is_quarantined().unwrap());
        }
        drop(narrow);
        let retained = if budget == 19 { 0 } else { 20 };
        assert_eq!(governor.used(Tier::Host), retained);
        assert_eq!(manager.process_used(Tier::Host), retained);
        head.check_replica_source(&old).unwrap();
        wide.plan.stream().ensure_idle().unwrap();
    }
    let (_retry, dst) = fixture("shrink-retry", "growth-target", &group, &spec, 2);
    let step = dst
        .plan
        .plan_transition(reserve(&head), &[change(&seed)])
        .unwrap()
        .stage(limits)
        .unwrap()
        .warmup(&[], &mut dst.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap();
    check_values(&step.state, &[3., 9., 1., 10.], 4.);
}

fn grow_directly_on_host(
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    device: &ResidentHandle,
    live: usize,
    expected: &[f32],
) {
    let mut cpu = host_profile(group, spec, 4);
    let seed = initializer();
    let changes = [PrefixResize {
        live,
        ..change(&seed)
    }];
    let plan = cpu
        .plan_from_resident(reserve(device), None, &changes)
        .unwrap();
    let cost = plan.cost();
    assert_eq!(cost.borrowed_bytes, 0);
    assert_eq!(cost.copied_bytes, 4 + 8 * live);
    assert_eq!(cost.initialized_bytes, 32 - 8 * live);
    assert_eq!(cost.readback_bytes, if live == 0 { 4 } else { 16 });
    let epoch = device.version().unwrap().epoch();
    let (host, step) = plan
        .run(&[], 36, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!(host.version().unwrap().epoch(), epoch + 1);
    assert_eq!(device.version(), Err(StateConflict::Revoked));
    assert_eq!(step.state.get().get("x").unwrap().to_vec_f32(), expected);
}

#[test]
fn direct_host_growth_reads_only_live_spans_and_keeps_the_writer_until_publish() {
    let (group, spec) = profiles();
    let (_dir, gpu) = fixture("direct-host", "growth-source", &group, &spec, 2);
    let device = start(&gpu.plan, &spec);
    let pin = device.pin().unwrap();
    let before = gpu.bytes();
    let mut cpu = host_profile(&group, &spec, 4);
    let seed = initializer();
    let changes = [change(&seed)];
    let plan = cpu
        .plan_from_resident(reserve(&device), None, &changes)
        .unwrap();
    let err = plan.run(&[], 35, |_| panic!("short budget")).err().unwrap();
    assert!(err.to_string().contains("36 destination bytes"), "{err}");
    assert_eq!(gpu.bytes(), before);

    let ticket = reserve(&device);
    let cancel = ticket.cancellation();
    let attempt = cpu.plan_from_resident(ticket, None, &changes).unwrap();
    let expected = [3., 13., 14., 15., 1., 23., 24., 25.];
    assert!(matches!(
        attempt.run(&[], 36, |values| {
            assert_eq!(values[1].to_vec_f32(), expected);
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            Ok(StateDecision::Publish)
        }),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    device.check_replica_source(&pin).unwrap();
    assert_eq!(gpu.bytes() - before, 16);
    grow_directly_on_host(&group, &spec, &device, 1, &expected);
    assert_eq!(gpu.bytes() - before, 32);
    grow_directly_on_host(
        &group,
        &spec,
        &pin.fork(),
        0,
        &[2., 13., 14., 15., 2., 23., 24., 25.],
    );
    assert_eq!(gpu.bytes() - before, 36);
    let mut exact = host_profile(&group, &spec, 2);
    let sibling = pin.fork();
    let plan = exact
        .plan_from_resident(reserve(&sibling), None, &[])
        .unwrap();
    assert_eq!(plan.cost().readback_bytes, 20);
    let (_, step) = plan
        .run(&[], 20, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!(
        step.state.get().get("x").unwrap().to_vec_f32(),
        [3., 93., 1., 94.]
    );
    assert_eq!(gpu.bytes() - before, 56);
}

#[test]
fn direct_host_growth_funds_final_buffers_and_quarantines_the_whole_destination() {
    let (group, spec) = profiles();
    let (_dir, gpu) = fixture(
        "direct-read-failure",
        "growth-read-failure",
        &group,
        &spec,
        2,
    );
    let device = start(&gpu.plan, &spec);
    let pin = device.pin().unwrap();
    let before = gpu.bytes();
    let seed = initializer();
    for (limit, retained) in [(35, 0), (36, 32)] {
        let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(4096);
        let mut target = bind_host_on(&group, &spec, profile_graph(4), cpu.clone());
        // The graph owns its output buffers already. Leave precisely the
        // requested grant free for inputs, independent of that baseline.
        let spare = 4096 - governor.used(Tier::Host) - limit;
        let _pressure = HostTensorAllocator::new(cpu)
            .unwrap()
            .zeros(DataType::Int8, vec![spare as usize])
            .unwrap();
        let baseline = 4096 - limit;
        assert_eq!(governor.used(Tier::Host), baseline);
        let error = target
            .plan_from_resident(reserve(&device), None, &[change(&seed)])
            .unwrap()
            .run(&[], 36, |_| panic!("incomplete read"))
            .err()
            .unwrap();
        assert!(
            matches!(&error, SessionError::ResidentHandoff {slot,..} if slot == "x"),
            "{error}"
        );
        if limit == 35 {
            assert_eq!(gpu.bytes(), before);
            gpu.plan.stream().ensure_idle().unwrap();
        } else {
            assert!(error.to_string().contains("quarantined"), "{error}");
            assert!(gpu.plan.stream().is_quarantined().unwrap());
        }
        assert_eq!(governor.used(Tier::Host), baseline + retained);
        assert_eq!(manager.process_used(Tier::Host), baseline + retained);
        assert_eq!(memory.retained_bytes(), 0);
        device.check_replica_source(&pin).unwrap();
        drop(reserve(&device));
    }
}

#[test]
fn direct_host_growth_uses_a_committed_standby_after_primary_loss() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("direct-primary", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("direct-standby", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    a.plan
        .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
        .unwrap()
        .publish_with_standby(&b.plan, LIMITS, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert!(
        a.plan
            .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().is_quarantined().unwrap());
    let before = (a.bytes(), b.bytes());
    grow_directly_on_host(
        &group,
        &spec,
        &head,
        1,
        &[7., 15., 16., 17., 5., 25., 26., 27.],
    );
    assert_eq!((a.bytes(), b.bytes()), (before.0, before.1 + 16));
}

#[test]
fn direct_host_growth_from_an_independent_replica_checks_the_exact_version() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("donor-lost", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("donor-kept", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let copy = |pin: &ResidentPin| b.plan.plan_handoff(pin).unwrap().replicate(LIMITS).unwrap();
    let stale = copy(&head.pin().unwrap());
    let current = a
        .plan
        .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap()
        .state;
    let replica = copy(&current);
    assert!(current.device_standby().is_none());
    assert!(current.host_standby().is_none());
    assert!(
        a.plan
            .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
            .is_err()
    );
    assert!(a.plan.stream().is_quarantined().unwrap());

    let before = (a.bytes(), b.bytes());
    let mut cpu = host_profile(&group, &spec, 4);
    let seed = initializer();
    let changes = [change(&seed)];
    assert!(matches!(
        cpu.plan_from_resident_replica(reserve(&head), &stale, &changes),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    let fork = replica.fork().pin().unwrap();
    assert!(matches!(
        cpu.plan_from_resident_replica(reserve(&head), &fork, &changes),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    drop(fork);
    head.check_replica_source(&current).unwrap();
    let plan = cpu
        .plan_from_resident_replica(reserve(&head), &replica, &changes)
        .unwrap();
    assert_eq!(plan.cost().readback_bytes, 16);
    assert_eq!((a.bytes(), b.bytes()), before);
    drop(replica);
    let (host, step) = plan
        .run(&[], 36, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!((a.bytes(), b.bytes()), (before.0, before.1 + 16));
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(host.version().unwrap().epoch(), 2);
    assert_eq!(step.state.get().get("v").unwrap().to_vec_f32(), [8.]);
    assert_eq!(
        step.state.get().get("x").unwrap().to_vec_f32(),
        [7., 15., 16., 17., 5., 25., 26., 27.]
    );
}

#[test]
fn upload_fence_and_backup_failures_leave_host_authoritative() {
    let (group, spec) = profiles();
    let host = StateHandle::new(initial_bundle(&spec));
    let pin = host.pin().unwrap();
    let writer = || host.reserve(pin.version()).unwrap();
    for failure in [
        "growth-upload-failure",
        "growth-fence-failure",
        "growth-read-failure",
    ] {
        let label = format!("move-{failure}");
        let (_dir, gpu) = fixture(&label, failure, &group, &spec, 2);
        let ticket = writer();
        let receipt = ticket.receipt();
        let result = gpu
            .plan
            .plan_transition_from_host(ticket, &[])
            .unwrap()
            .stage(UPLOAD)
            .and_then(|staged| staged.warmup(&[], &mut gpu.outputs(), 65536))
            .and_then(|ready| {
                ready.publish_to_device_with_checkpoint(&HostTensorAllocator::standalone(), 20)
            });
        let error = result.err().expect(failure);
        assert!(
            gpu.plan.stream().is_quarantined().unwrap(),
            "{failure}: {error}"
        );
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        host.check_replica_source(&pin).unwrap();
    }
    let (_dir, gpu) = fixture("move-budget", "growth-target", &group, &spec, 2);
    assert!(
        gpu.plan
            .plan_transition_from_host(writer(), &[])
            .unwrap()
            .stage(ResidentTransferLimits {
                device_inputs: 19,
                ..UPLOAD
            })
            .is_err()
    );
    assert_eq!(gpu.bytes(), 0);
    let ready = gpu
        .plan
        .plan_transition_from_host(writer(), &[])
        .unwrap()
        .stage(UPLOAD)
        .unwrap()
        .warmup(&[], &mut gpu.outputs(), 65536)
        .unwrap();
    let (cpu, manager, _governor, _memory) = crate::host_tensor_tests::fixture(19);
    assert!(matches!(
        ready.publish_to_device_with_checkpoint(&HostTensorAllocator::new(cpu).unwrap(), 20),
        Err(SessionError::ResidentHandoff { slot, .. }) if slot == "x"
    ));
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(gpu.bytes(), 20);
    host.check_replica_source(&pin).unwrap();
    let step = host_profile(&group, &spec, 2).run(writer(), &[]).unwrap();
    assert_eq!(step.state.version().epoch(), 1);
    assert_eq!(
        step.state.get().get("x").unwrap().to_vec_f32(),
        [3., 93., 1., 94.]
    );
}

#[test]
fn preuploaded_move_rechecks_identity_and_discards_cancelled_outputs() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("move-share", "growth-target", &group, &spec, 2);
    let (_b, b) = fixture("move-foreign", "growth-target", &group, &spec, 2);
    let host = StateHandle::new(initial_bundle(&spec));
    let base = host.pin().unwrap();
    let writer = || host.reserve(base.version()).unwrap();
    let copy = a.plan.upload_checkpoint(&base, UPLOAD).unwrap();
    let cross = b
        .plan
        .plan_transition_from_replica(writer(), &copy, &[])
        .unwrap();
    assert_eq!(cross.cost().readback_bytes, 20);
    assert!(cross.stage(Default::default()).is_err());
    assert_eq!(b.bytes(), 0);
    let branch = base.fork();
    assert!(matches!(
        a.plan.plan_transition_from_replica(
            branch.reserve(&branch.version().unwrap()).unwrap(),
            &copy,
            &[]
        ),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    let ticket = writer();
    let cancel = ticket.cancellation();
    let late = a
        .plan
        .plan_transition_from_replica(ticket, &copy, &[])
        .unwrap()
        .stage(Default::default())
        .unwrap()
        .enqueue(&[], &mut a.outputs(), &mut vec![])
        .unwrap()
        .finish()
        .unwrap();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let plan = a
        .plan
        .plan_transition_from_replica(writer(), &copy, &[])
        .unwrap();
    assert_eq!(plan.cost().shared_bytes, 20);
    let next = plan.stage(Default::default()).unwrap();
    drop(copy);
    assert!(matches!(
        late.publish_to_device(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    let (device, step) = next
        .warmup(&[], &mut a.outputs(), 65536)
        .unwrap()
        .publish_to_device()
        .unwrap();
    assert_eq!(a.bytes(), 20);
    assert_eq!(host.version(), Err(StateConflict::Revoked));
    device.check_replica_source(&step.state).unwrap();
    assert!(step.state.host_standby().is_none());
    check_values(&step.state, &[3., 93., 1., 94.], 4.);
}

#[test]
fn first_device_outputs_stay_scoped_until_commit() {
    let (_dir, plugin) = pair_fixture("move-output", "feedback-feed");
    let (group, spec) = paired_schema(true);
    let (provider, session) = paired_session(plugin, &group);
    let plan = bind_pair(&provider, &session, &spec, true);
    let host = spec
        .start(vec![("x", Tensor::from_f32(&[1], &[1.]).unwrap())])
        .unwrap();
    let base = host.pin().unwrap();
    let feed = plan.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    let run = || {
        plan.plan_transition_from_host(host.reserve(base.version()).unwrap(), &[])
            .unwrap()
            .stage(UPLOAD)
            .unwrap()
            .warmup(&[&feed], &mut loans(&plan), 65536)
            .unwrap()
    };
    let trial = run();
    let view = trial.candidate().unwrap();
    assert_eq!(view.output_count(), 1);
    assert!(
        view.with_readback(0, 3, |_| panic!("insufficient budget"))
            .is_err()
    );
    view.with_readback(0, 4, |bytes| assert_eq!(bytes, 3f32.to_ne_bytes()))
        .unwrap();
    drop(trial);
    host.check_replica_source(&base).unwrap();
    let (head, step) = run()
        .publish_to_device_with_checkpoint(&HostTensorAllocator::standalone(), 4)
        .unwrap();
    assert_eq!(
        plan.stream().readback(&step.outputs[0]).unwrap(),
        3f32.to_ne_bytes()
    );
    let saved = step.state.host_standby().unwrap();
    let mut cpu = InferenceSession::builder()
        .model_graph(paired_graph(), Default::default())
        .device(DevicePreference::Cpu)
        .weight_sharing_group(&group)
        .build()
        .unwrap()
        .bind_state(
            &spec,
            &[GraphStateBinding {
                slot: "x",
                input: "x",
                output: "x1",
            }],
        )
        .unwrap();
    let v = Tensor::from_f32(&[1], &[2.]).unwrap();
    assert!(
        cpu.plan_from_resident(reserve(&head), Some(&saved), &[])
            .unwrap()
            .run(&[], 0, |_| panic!("missing feed"))
            .is_err()
    );
    head.check_replica_source(&step.state).unwrap();
    let (_, result) = cpu
        .plan_from_resident(reserve(&head), Some(&saved), &[])
        .unwrap()
        .run(&[("v", &v)], 0, |values| {
            assert_eq!(values[0].to_vec_f32(), [6.]);
            assert_eq!(values[1].to_vec_f32(), [10.]);
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    assert_eq!(result.outputs.len(), 1);
    assert_eq!(result.outputs[0].to_vec_f32(), [6.]);
    assert_eq!(result.state.get().get("x").unwrap().to_vec_f32(), [10.]);
}

#[test]
fn first_device_result_cannot_retire_host_after_a_later_lost_fence() {
    let (group, spec) = profiles();
    let (_dir, gpu) = fixture("move-late", "growth-late-failure", &group, &spec, 2);
    let host = StateHandle::new(initial_bundle(&spec));
    let base = host.pin().unwrap();
    let ticket = host.reserve(base.version()).unwrap();
    let receipt = ticket.receipt();
    let ready = gpu
        .plan
        .plan_transition_from_host(ticket, &[])
        .unwrap()
        .stage(UPLOAD)
        .unwrap()
        .warmup(&[], &mut gpu.outputs(), 65536)
        .unwrap();
    assert!(ready.candidate().is_ok());
    let sibling = start(&gpu.plan, &spec);
    assert!(
        gpu.plan
            .warmup(reserve(&sibling), &[], &mut gpu.outputs(), 65536)
            .is_err()
    );
    assert!(gpu.plan.stream().is_quarantined().unwrap());
    assert!(ready.candidate().is_err());
    assert!(ready.publish_to_device().is_err());
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    host.check_replica_source(&base).unwrap();
    drop(host.reserve(base.version()).unwrap());
}

// The Host owns width 1, the Device only accepts width 2, and the
// recovery graph only accepts width 4. Neither intermediate can be run
// or published on the old profile.
fn growing_round_trip(
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    target: &ResidentFeedbackSession,
    after_commit: impl FnOnce(&ResidentHandle),
) {
    let host = spec
        .start(vec![
            ("x", Tensor::from_f32(&[2, 1], &[1., -1.]).unwrap()),
            ("v", Tensor::from_f32(&[1], &[2.]).unwrap()),
        ])
        .unwrap();
    let saved = host.pin().unwrap();
    let writer = || host.reserve(saved.version()).unwrap();
    let seed = Tensor::from_f32(&[2, 2], &[0., 91., 0., 92.]).unwrap();
    let plan = |ticket| {
        target
            .plan_transition_from_host(ticket, &[change(&seed)])
            .unwrap()
    };
    let limits = ResidentTransferLimits {
        host_staging: 16,
        device_inputs: 20,
    };
    assert!(target.plan_transition_from_host(writer(), &[]).is_err());
    assert_eq!(
        plan(writer()).cost(),
        ResidentTransitionCost {
            shared_bytes: 0,
            readback_bytes: 0,
            upload_bytes: 20,
            peak_staging_bytes: 16,
        }
    );
    let short = plan(writer())
        .stage(ResidentTransferLimits {
            host_staging: 15,
            ..limits
        })
        .err()
        .unwrap();
    assert!(
        short.to_string().contains("16 Host staging bytes"),
        "{short}"
    );

    let ticket = writer();
    let cancel = ticket.cancellation();
    let pending = plan(ticket).prefetch(limits).unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("v", ResidentTransferStep::Upload(4))
    );
    let pending = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("x", ResidentTransferStep::Upload(16))
    );
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = writer();
    assert!(matches!(
        pending.advance(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    let ready = plan(retry)
        .stage(limits)
        .unwrap()
        .warmup(&[], &mut outputs(target), 65536)
        .unwrap();
    host.check_replica_source(&saved).unwrap();
    let (device, step) = ready
        .publish_to_device_with_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    assert_eq!(host.version(), Err(StateConflict::Revoked));
    let checkpoint = step.state.host_standby().unwrap();
    assert_eq!(checkpoint.version().epoch(), 1);
    assert_eq!(
        checkpoint.get().get("x").unwrap().to_vec_f32(),
        [3., 93., 1., 94.]
    );
    after_commit(&device);

    let mut cpu = host_profile(group, spec, 4);
    let seed = initializer();
    let changes = [change(&seed)];
    let prepare = cpu
        .plan_from_resident(reserve(&device), Some(&checkpoint), &changes)
        .unwrap();
    let cost = prepare.cost();
    assert_eq!(
        (
            cost.copied_bytes,
            cost.initialized_bytes,
            cost.borrowed_bytes
        ),
        (8, 24, 4)
    );
    let short = prepare
        .run(&[], 31, |_| panic!("short input budget"))
        .err()
        .unwrap();
    assert!(
        short.to_string().contains("32 destination bytes"),
        "{short}"
    );
    let ticket = reserve(&device);
    let cancel = ticket.cancellation();
    let trial = cpu
        .plan_from_resident(ticket, Some(&checkpoint), &changes)
        .unwrap();
    let expected = [7., 15., 16., 17., 5., 25., 26., 27.];
    assert!(matches!(
        trial.run(&[], 32, |outputs| {
            assert_eq!(outputs[1].to_vec_f32(), expected);
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            Ok(StateDecision::Publish)
        }),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    device.check_replica_source(&step.state).unwrap();
    let (resumed, result) = cpu
        .plan_from_resident(reserve(&device), Some(&checkpoint), &changes)
        .unwrap()
        .run(&[], 32, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!(device.version(), Err(StateConflict::Revoked));
    assert_eq!(resumed.version().unwrap().epoch(), 2);
    assert_eq!(result.state.get().get("x").unwrap().to_vec_f32(), expected);
    assert_eq!(result.state.get().get("v").unwrap().to_vec_f32(), [8.]);
    assert_eq!(
        checkpoint.get().get("x").unwrap().to_vec_f32(),
        [3., 93., 1., 94.]
    );
    assert_eq!(saved.get().get("x").unwrap().to_vec_f32(), [1., -1.]);
}

#[test]
fn grow_and_move_on_first_forward_then_recover_after_device_loss() {
    let (group, spec) = profiles();
    let (_dir, gpu) = fixture("grow-move", "growth-late-failure", &group, &spec, 2);
    growing_round_trip(&group, &spec, &gpu.plan, |device| {
        // One cancelled 4 B upload, one complete upload and one checkpoint.
        assert_eq!(gpu.bytes(), 44);
        assert!(
            gpu.plan
                .warmup(reserve(device), &[], &mut gpu.outputs(), 65536)
                .is_err()
        );
        assert!(gpu.plan.stream().is_quarantined().unwrap());
    });
    assert_eq!(gpu.bytes(), 44);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Apple Silicon, NXRT_MLX_PLUGIN_PATH and ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1"]
fn mlx_resident_growth_on_both_writer_moves() {
    let (group, spec) = profiles();
    let (cpu, manager, governor, _) = crate::host_tensor_tests::fixture(16);
    let target = build_plan(mlx_plugin(), &group, &spec, 2, cpu);
    growing_round_trip(&group, &spec, &target, |_| {});
    let fresh = start(&target, &spec);
    grow_directly_on_host(
        &group,
        &spec,
        &fresh,
        1,
        &[3., 13., 14., 15., 1., 23., 24., 25.],
    );
    // Read the producer's actual Device output without a Host checkpoint.
    let head = start(&target, &spec);
    let step = target
        .warmup(reserve(&head), &[], &mut outputs(&target), 65536)
        .unwrap()
        .publish()
        .unwrap();
    assert!(step.state.host_standby().is_none());
    grow_directly_on_host(
        &group,
        &spec,
        &head,
        1,
        &[7., 15., 16., 17., 5., 25., 26., 27.],
    );
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Apple Silicon, NXRT_MLX_PLUGIN_PATH and ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1"]
fn mlx_resident_writer_round_trip() {
    let (group, spec) = profiles();
    let (cpu, manager, governor, _memory) = crate::host_tensor_tests::fixture(32);
    let plan = |width| build_plan(mlx_plugin(), &group, &spec, width, cpu.clone());
    let a = plan(2);
    let host = StateHandle::new(initial_bundle(&spec));
    let initial = host.pin().unwrap();
    let ticket = || host.reserve(initial.version()).unwrap();
    let writer = ticket();
    let cancel = writer.cancellation();
    let discarded = a
        .plan_transition_from_host(writer, &[])
        .unwrap()
        .stage(UPLOAD)
        .unwrap()
        .enqueue(&[], &mut outputs(&a), &mut vec![])
        .unwrap();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = ticket();
    assert!(matches!(
        discarded.finish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    host.check_replica_source(&initial).unwrap();
    let (device, step) = a
        .plan_transition_from_host(retry, &[])
        .unwrap()
        .stage(UPLOAD)
        .unwrap()
        .warmup(&[], &mut outputs(&a), 65536)
        .unwrap()
        .publish_to_device_with_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    assert_eq!(host.version(), Err(StateConflict::Revoked));
    check_values(&step.state, &[3., 93., 1., 94.], 4.);
    let saved = step.state.host_standby().unwrap();
    let b = plan(4);
    let seed = initializer();
    // A completed 4-byte read on A still occupies its reusable workspace.
    // B cannot allocate 32 more bytes against the same 32-byte Host budget.
    a.stream()
        .with_readback(step.state.get().get("v").unwrap(), |bytes| {
            assert_eq!(bytes, 4f32.to_ne_bytes());
            assert_eq!(a.stream().trim_host_staging().unwrap(), 0);
        })
        .unwrap();
    assert_eq!(governor.used(Tier::Host), 4);
    let error = b
        .plan_transition(reserve(&device), &[change(&seed)])
        .unwrap()
        .stage(LIMITS)
        .err()
        .expect("the other session holds 4 bytes");
    assert!(error.to_string().contains("Host staging"), "{error}");
    device.check_replica_source(&step.state).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 4);
    assert_eq!(a.stream().trim_host_staging().unwrap(), 4);
    assert_eq!(a.stream().trim_host_staging().unwrap(), 0);
    assert_eq!(governor.used(Tier::Host), 0);
    let grow = b
        .plan_transition(reserve(&device), &[change(&seed)])
        .unwrap();
    assert_eq!(grow.cost().readback_bytes, 0);
    assert_eq!(grow.cost().upload_bytes, 36);
    assert_eq!(grow.cost().peak_staging_bytes, 32);
    let ready = grow
        .stage(LIMITS)
        .unwrap()
        .enqueue(&[], &mut outputs(&b), &mut vec![])
        .unwrap()
        .finish()
        .unwrap();
    device.check_replica_source(&step.state).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    let (grown, backup) = ready
        .publish_with_checkpoint(&HostTensorAllocator::standalone(), 36, |_| {
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    check_values(&grown.state, &[7., 15., 16., 17., 5., 25., 26., 27.], 8.);
    drop((a, b));
    let mut cpu = host_profile(&group, &spec, 4);
    let (resumed, last) = cpu
        .plan_from_resident(reserve(&device), Some(&backup), &[])
        .unwrap()
        .run(&[], 0, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!(resumed.version().unwrap().epoch(), 3);
    assert_eq!(
        last.state.get().get("x").unwrap().to_vec_f32(),
        [15., 23., 24., 25., 13., 33., 34., 35.]
    );
    assert_eq!(last.state.get().get("v").unwrap().to_vec_f32(), [16.]);
    assert_eq!(saved.get().get("v").unwrap().to_vec_f32(), [4.]);
}
