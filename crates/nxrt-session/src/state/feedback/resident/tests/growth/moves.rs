//! Exercise the real session boundary with the strict plugin fixture.
use super::*;

const UPLOAD: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 0,
    device_inputs: 20,
};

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
        .stage_from_host(ticket, UPLOAD)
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
        cpu.run_from_resident(reserve(&device), &initial, &[], accept),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert!(matches!(
        cpu.run_from_resident(reserve(&step.state.fork()), &saved, &[], accept),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert!(
        host_profile(&group, &spec, 4)
            .run_from_resident(reserve(&device), &saved, &[], |_| panic!(
                "incompatible profile reached decision"
            ))
            .is_err()
    );
    let ticket = reserve(&device);
    let cancel = ticket.cancellation();
    assert!(matches!(
        cpu.run_from_resident(ticket, &saved, &[], |results| {
            assert_eq!(results[0].to_vec_f32(), [7., 97., 5., 98.]);
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            Ok(StateDecision::Publish)
        }),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert!(
        cpu.run_from_resident(reserve(&device), &saved, &[], |_| Ok(StateDecision::Abort))
            .unwrap()
            .is_none()
    );
    device.check_replica_source(&step.state).unwrap();
    let ticket = reserve(&device);
    let receipt = ticket.receipt();
    let (resumed, second) = cpu
        .run_from_resident(ticket, &saved, &[], accept)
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
            .stage_from_host(ticket, UPLOAD)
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
            .stage_from_host(
                writer(),
                ResidentTransferLimits {
                    device_inputs: 19,
                    ..UPLOAD
                }
            )
            .is_err()
    );
    assert_eq!(gpu.bytes(), 0);
    let ready = gpu
        .plan
        .stage_from_host(writer(), UPLOAD)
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
    assert!(b.plan.stage_from_host_replica(writer(), &copy).is_err());
    assert_eq!(b.bytes(), 0);
    let branch = base.fork();
    assert!(matches!(
        a.plan
            .stage_from_host_replica(branch.reserve(&branch.version().unwrap()).unwrap(), &copy),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    let ticket = writer();
    let cancel = ticket.cancellation();
    let late = a
        .plan
        .stage_from_host_replica(ticket, &copy)
        .unwrap()
        .enqueue(&[], &mut a.outputs(), &mut vec![])
        .unwrap()
        .finish()
        .unwrap();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let next = a.plan.stage_from_host_replica(writer(), &copy).unwrap();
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
        plan.stage_from_host(host.reserve(base.version()).unwrap(), UPLOAD)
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
        cpu.run_from_resident(reserve(&head), &saved, &[], |_| panic!("missing feed"))
            .is_err()
    );
    head.check_replica_source(&step.state).unwrap();
    let (_, result) = cpu
        .run_from_resident(reserve(&head), &saved, &[("v", &v)], |values| {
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
        .stage_from_host(ticket, UPLOAD)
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
        .stage_from_host(writer, UPLOAD)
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
        .stage_from_host(retry, UPLOAD)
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
        .run_from_resident(reserve(&device), &backup, &[], |_| {
            Ok(StateDecision::Publish)
        })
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
