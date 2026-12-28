//! Native Host recovery keeps the old device writer until commit.
use super::*;
use crate::{
    ExecutionProviderOrder,
    state::{
        BoundInvocation, InvocationSession, ResidentTransfer, ResidentTransferLimits, SlotBinding,
        TensorLink,
    },
};

fn invocation(owner: &BundleOwner, slot: &str) -> Result<BoundInvocation> {
    let graph = graph(&["a"]);
    InvocationSession::new(
        graph.graph().clone(),
        Arc::new(nxrt_loader::WeightStore::new()),
        ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new().unwrap())),
        &[("a", owner.clone())],
    )?
    .bind_slots(&[SlotBinding {
        slot,
        input: "a",
        successor: Some("a_next"),
    }])
}

fn initial(owner: &BundleOwner) -> Result<StateHandle<FixedBundleVersion>> {
    let bindings = ["a", "b"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner,
    });
    let mut program = bound(&["a", "b"], &bindings)?;
    let negative = (-2.0f32).to_bits();
    let state = program.seed(&[view(&[negative; 4]), view(&[7; 4])])?;
    Ok(StateHandle::new(state))
}

#[test]
fn host_chain_moves_writer_once_and_preserves_untouched_slots() -> Result<()> {
    let owner = BundleOwner::new();
    let head = initial(&owner)?;
    let alias = head.clone();
    let old = head.pin()?;
    let saved = old.host_checkpoint(&HostTensorAllocator::standalone(), 32)?;
    let mut cpu = invocation(&owner, "a")?;
    let ticket = head.reserve(old.version())?;
    let receipt = ticket.receipt();
    let cancel = ticket.cancellation();
    let private = cpu
        .stage_from_fixed(ticket, &saved, &[])?
        .then(&mut cpu, &[], &[])?;
    assert!(private.inspect()?.is_empty());
    assert!(receipt.outcome().is_none());
    assert!(matches!(
        alias.reserve(old.version()),
        Err(StateConflict::Busy)
    ));
    assert!(std::ptr::eq(alias.pin()?.get(), old.get()));
    let (host, result) = private.publish_to_host()?;
    let published = WriteOutcome::Published(result.state.version().clone());
    assert_eq!(receipt.outcome(), Some(&published));
    assert_eq!(cancel.cancel(), published);
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(alias.version(), Err(StateConflict::Revoked));
    assert_eq!(host.version()?.epoch(), 1);
    assert!(std::ptr::eq(host.pin()?.get(), result.state.get()));
    assert!(matches!(
        host.reserve(old.version()),
        Err(StateConflict::Stale { .. })
    ));
    let fields = result.state.get().get("a")?.export_fields()?;
    let values = fields[0].1.try_as_host_bytes()?;
    assert_eq!(values, &[0; 16]);
    let untouched = result.state.get().get("b")?.export_fields()?;
    assert_eq!(
        untouched[0].1.try_as_host_bytes()?,
        [7u32.to_ne_bytes(); 4].concat()
    );
    let (mut a, mut b) = ([0; 4], [0; 4]);
    old.get().read(&mut [output(&mut a), output(&mut b)])?;
    assert_eq!((a, b), ([(-2.0f32).to_bits(); 4], [7; 4]));
    let second = cpu.run(host.reserve(result.state.version())?, &[])?;
    assert_eq!(second.state.version().epoch(), 2);
    Ok(())
}

#[test]
fn failed_host_attempt_never_retires_the_fixed_head() -> Result<()> {
    let owner = BundleOwner::new();
    let head = initial(&owner)?;
    let old = head.pin()?;
    let saved = old.host_checkpoint(&HostTensorAllocator::standalone(), 32)?;
    let mut cpu = invocation(&owner, "a")?;
    let reserve = || head.reserve(old.version());
    let fork = old.fork();
    assert!(matches!(
        cpu.stage_from_fixed(fork.reserve(&fork.version()?)?, &saved, &[]),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    let mut wrong = invocation(&BundleOwner::new(), "a")?;
    assert!(wrong.stage_from_fixed(reserve()?, &saved, &[]).is_err());
    let mut absent = invocation(&owner, "absent")?;
    let private = cpu.stage_from_fixed(reserve()?, &saved, &[])?;
    let err = private.then(&mut absent, &[], &[]).err().unwrap();
    assert!(err.to_string().contains("absent"), "{err}");
    let ticket = reserve()?;
    let cancel = ticket.cancellation();
    let late = cpu.stage_from_fixed(ticket, &saved, &[])?;
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let replacement = reserve()?;
    assert!(matches!(
        late.publish_to_host(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let new = replacement.restore(&old)?;
    assert!(matches!(
        cpu.stage_from_fixed(head.reserve(&new)?, &saved, &[]),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    let fresh = head
        .pin()?
        .host_checkpoint(&HostTensorAllocator::standalone(), 32)?;
    let pending = cpu.stage_from_fixed(head.reserve(&new)?, &fresh, &[])?;
    head.revoke();
    assert!(matches!(
        pending.publish_to_host(),
        Err(SessionError::StateConflict(StateConflict::Revoked))
    ));
    Ok(())
}

#[test]
fn fixed_return_rejects_partial_groups_and_cancellation_before_moving_host() -> Result<()> {
    let owner = BundleOwner::new();
    let source = initial(&owner)?;
    let host = HostTensorAllocator::standalone();
    let saved = source.pin()?.host_checkpoint(&host, 32)?;
    let head = saved.take_over_fixed(&source)?;
    let reserve = || head.reserve(saved.version());
    let bindings = ["a", "b"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner: &owner,
    });
    let mut partial = bound(&["a"], &bindings[..1])?;
    let err = partial.plan_step_from_host(reserve()?).err().unwrap();
    assert!(err.to_string().contains("entire atomic group"), "{err}");
    let mut next = bound(&["b", "a"], &bindings)?;
    let plan = next.plan_step_from_host(reserve()?)?;
    assert_eq!(
        plan.transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 32 }
    );
    assert!(plan.submit(&host, Default::default(), &[]).is_err());

    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 32,
    };
    let ticket = reserve()?;
    let cancel = ticket.cancellation();
    next.kernel = Box::new(Driver::new(
        next.storage(),
        Some(Box::new(move || {
            cancel.cancel();
            Ok(())
        })),
    ));
    assert!(matches!(
        next.plan_step_from_host(ticket)?.submit(&host, limits, &[]),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    let mut outputs = [[0; 4]; 2];
    let ticket = reserve()?;
    let cancel = ticket.cancellation();
    let ready = next.plan_step_from_host(ticket)?.stage(
        &host,
        limits,
        &[],
        &mut outputs.each_mut().map(output),
    )?;
    cancel.cancel();
    let retry = reserve()?;
    assert!(matches!(
        ready.publish_to_fixed(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert!(std::ptr::eq(head.pin()?.get(), saved.get()));

    let receipt = retry.receipt();
    let pending = next
        .plan_step_from_host(retry)?
        .submit(&host, limits, &[])?;
    let ready = pending
        .finish(&mut outputs.each_mut().map(output))?
        .with_host_standby(&host, 32)?;
    assert!(receipt.outcome().is_none());
    assert!(std::ptr::eq(head.pin()?.get(), saved.get()));
    let (device, committed) = ready.publish_to_fixed()?;
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(device.version()?))
    );
    assert_eq!(committed.version().epoch(), 1);
    assert_eq!(
        committed.host_standby().unwrap().version(),
        committed.version()
    );
    assert_eq!(outputs, [[7; 4], [(-2.0f32).to_bits(); 4]]);
    Ok(())
}

#[test]
fn promote_across_placements_preserves_direct_edges_and_selected_cuts() -> Result<()> {
    let owner = BundleOwner::new();
    let head = initial(&owner)?;
    let old = head.pin()?;
    let root = old.host_checkpoint(&HostTensorAllocator::standalone(), 32)?;
    let (child, outer) = root.fork_for_promotion();
    let (leaf, inner) = child.pin()?.fork_for_promotion();
    let mut cpu = invocation(&owner, "a")?;
    let chosen = cpu.run(leaf.reserve(&leaf.version()?)?, &[])?.state;
    let bindings = ["a", "b"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner: &owner,
    });
    let mut plan = bound(&["b", "a"], &bindings)?;
    let bank = plan.replicate(&chosen, FixedBundleUpload::KeepHost { max_bytes: 32 })?;
    // A grandchild cannot skip the still live Host parent.
    assert!(matches!(
        head.reserve(outer.parent())?
            .promote_to_host(&outer, &chosen),
        Err(SessionError::StateConflict(StateConflict::WrongBranch))
    ));
    let ticket = child.reserve(inner.parent())?;
    let receipt = ticket.receipt();
    let (device, winner) = ticket.promote_to_fixed(&inner, &bank)?;
    assert_eq!(child.version(), Err(StateConflict::Revoked));
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(device.version()?))
    );
    assert!(std::ptr::eq(winner.get(), bank.get()));
    let saved = winner.host_standby().unwrap();
    assert_eq!(saved.version(), winner.version());
    assert!(std::ptr::eq(saved.get(), chosen.get()));
    // The winner can keep advancing independently after we select this cut.
    let advanced = device.reserve(winner.version())?.restore(&winner)?;
    assert_eq!(advanced.epoch(), 2);
    let ticket = head.reserve(outer.parent())?;
    let cancelled = ticket.cancellation();
    assert_eq!(cancelled.cancel(), WriteOutcome::Aborted);
    let replacement = head.reserve(outer.parent())?;
    assert!(matches!(
        ticket.promote_to_host(&outer, &saved),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let receipt = replacement.receipt();
    let (parent, pin) = replacement.promote_to_host(&outer, &saved)?;
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(parent.version()?))
    );
    assert_eq!(pin.version().epoch(), 1);
    assert_ne!(pin.version(), saved.version());
    assert!(std::ptr::eq(pin.get(), chosen.get()));
    assert_eq!(
        cpu.run(parent.reserve(pin.version())?, &[])?
            .state
            .version()
            .epoch(),
        2
    );
    Ok(())
}

#[test]
fn promotion_checks_the_complete_group_and_original_parent() -> Result<()> {
    let owner = BundleOwner::new();
    let head = initial(&owner)?;
    let host = HostTensorAllocator::standalone();
    let root = head.pin()?.host_checkpoint(&host, 32)?;
    let (child, point) = root.fork_for_promotion();
    let saved = child.pin()?;
    let (leaf, inner) = saved.fork_for_promotion();
    let other = BundleOwner::new();
    let mut plan = bound(
        &["a", "b"],
        &["a", "b"].map(|input| FixedBundleBinding {
            input,
            slot: input,
            owner: &other,
        }),
    )?;
    let foreign = initial(&other)?.pin()?.host_checkpoint(&host, 32)?;
    let reset = leaf
        .reserve(&leaf.version()?)?
        .publish_pinned(foreign.get().clone())?;
    let invalid = plan.replicate(&reset, FixedBundleUpload::DeviceOnly { max_bytes: 32 })?;
    let error = child
        .reserve(inner.parent())?
        .promote_to_fixed(&inner, &invalid)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("foreign TensorBundle owner"),
        "{error}"
    );
    assert_eq!(child.version()?, *saved.version());
    let partial = StateSlots::new(&[("a", saved.get().get("a")?.clone())])?;
    // Even a pin published by the correct direct child can be a reset
    // with an unrelated owner or an incomplete set of fields.
    for (reset, reason) in [
        (partial, "entire atomic group"),
        (foreign.get().clone(), "foreign TensorBundle owner"),
    ] {
        let invalid = child.reserve(&child.version()?)?.publish_pinned(reset)?;
        let error = head
            .reserve(point.parent())?
            .promote_to_host(&point, &invalid)
            .err()
            .unwrap();
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(head.version()?, *point.parent());
    }
    head.reserve(point.parent())?.restore(&head.pin()?)?;
    assert!(matches!(
        head.reserve(&head.version()?)?
            .promote_to_host(&point, &saved),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert_eq!(head.version()?.epoch(), 1);
    Ok(())
}

#[test]
fn host_and_fixed_calls_can_return_to_the_original_writer_atomically() -> Result<()> {
    let owner = BundleOwner::new();
    let device = initial(&owner)?;
    let host = HostTensorAllocator::standalone();
    let saved = device.pin()?.host_checkpoint(&host, 32)?;
    let head = saved.fork();
    let alias = head.clone();
    let base = head.pin()?;
    let mut cpu = invocation(&owner, "a")?;
    let bindings = ["a", "b"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner: &owner,
    });
    let mut program = bound(&["b", "a"], &bindings)?;
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 32,
    };
    let mut outputs = [[0; 4]; 2];
    let mut stage = || -> Result<_> {
        let ticket = head.reserve(base.version())?;
        let receipt = ticket.receipt();
        let cancel = ticket.cancellation();
        let ready = cpu
            .stage(ticket, &[])?
            .plan_fixed(&mut program)?
            .submit(&host, limits, &[])?
            .finish(&mut outputs.each_mut().map(output))?;
        assert_eq!(outputs, [[7; 4], [0; 4]]);
        Ok((ready, receipt, cancel))
    };
    let (ready, receipt, _) = stage()?;
    let err = ready.into_host(&host, 31).err().unwrap();
    assert!(err.to_string().contains("limit 31"), "{err}");
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    let (ready, receipt, cancel) = stage()?;
    let late = ready.into_host(&host, 32)?;
    cancel.cancel();
    let (ready, winner, _) = stage()?;
    assert!(matches!(
        late.publish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    let pending = ready
        .with_host_standby(&host, 32)?
        .into_host(&host, 32)?
        .then(&mut cpu, &[], &[])?;
    assert!(pending.inspect()?.is_empty());
    assert!(winner.outcome().is_none());
    assert!(std::ptr::eq(alias.pin()?.get(), base.get()));
    let result = pending.publish()?;
    assert_eq!(alias.version()?.epoch(), 1);
    assert_eq!(
        winner.outcome(),
        Some(&WriteOutcome::Published(alias.version()?))
    );
    assert_eq!(
        result.state.get().get("a")?.export_fields()?[0]
            .1
            .try_as_host_bytes()?,
        &[0; 16]
    );

    // Reverse direction. The old fixed writer remains authoritative through
    // CPU recovery and the next fixed upload, including a failed upload.
    let reserve = || device.reserve(saved.version());
    let mut partial = bound(&["a"], &bindings[..1])?;
    let err = cpu
        .stage_from_fixed(reserve()?, &saved, &[])?
        .plan_fixed(&mut partial)
        .err()
        .unwrap();
    assert!(err.to_string().contains("entire atomic group"), "{err}");
    let attempt = cpu
        .stage_from_fixed(reserve()?, &saved, &[])?
        .plan_fixed(&mut program)?;
    assert!(attempt.submit(&host, Default::default(), &[]).is_err());
    let restored = cpu
        .stage_from_fixed(reserve()?, &saved, &[])?
        .plan_fixed(&mut program)?
        .stage(&host, limits, &[], &mut outputs.each_mut().map(output))?;
    assert_eq!(device.version()?, *saved.version());
    let committed = restored.publish()?;
    assert_eq!(device.version()?.epoch(), 1);
    assert_eq!(committed.version(), &device.version()?);
    assert_eq!(outputs, [[7; 4], [0; 4]]);
    Ok(())
}

fn tapped(names: &[&str], labels: &[&str]) -> Graph {
    let mut g = graph(names).graph().clone();
    let taps = g
        .nodes()
        .values()
        .filter(|n| n.op_type == "Relu")
        .map(|n| n.outputs()[0].unwrap())
        .collect::<Vec<_>>();
    let mut outputs = Vec::new();
    for ((tap, label), successor) in taps.into_iter().zip(labels).zip(g.outputs().to_vec()) {
        g.value_mut(tap).set_name(Some((*label).into()));
        outputs.extend([tap, successor]);
    }
    g.set_outputs(outputs);
    g
}

#[test]
fn fixed_outputs_feed_the_next_host_graph_under_one_ticket() -> Result<()> {
    let owner = BundleOwner::new();
    let bindings = ["a", "b"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner: &owner,
    });
    let program = bound_source(
        &NativeStateGraph::new(tapped(&["b", "a"], &["right", "left"]), &[]).unwrap(),
        &bindings,
    )?;
    let prepared = program.prepared().unwrap();
    drop(program);
    let mut program = prepared.bind(
        FeedbackCapacity {
            max_buffer_bytes: 64,
            ..LIMIT
        },
        &bindings,
    )?;
    assert_eq!(program.host_return_bytes()?, 64);
    let host = HostTensorAllocator::standalone();
    let head =
        StateHandle::new(program.seed(&[view(&[7f32.to_bits(); 4]), view(&[2f32.to_bits(); 4])])?);
    let old = head.pin()?;
    let limits = ResidentTransferLimits {
        host_staging: 64,
        device_inputs: 0,
    };
    let mut g = graph(&["a"]).graph().clone();
    let state = g
        .nodes()
        .values()
        .find(|n| n.op_type == "Relu")
        .unwrap()
        .outputs()[0]
        .unwrap();
    let input = g.create_named_value("increment", Float32, static_shape([4]));
    let sum = g.create_named_value("sum", Float32, static_shape([4]));
    g.add_input(input);
    g.add_output(sum);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(state), Some(input)],
        vec![sum],
    ));
    let mut cpu = InvocationSession::new(
        g,
        Arc::new(nxrt_loader::WeightStore::new()),
        ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new().unwrap())),
        &[("a", owner.clone())],
    )?
    .bind_slots(&[SlotBinding {
        slot: "a",
        input: "a",
        successor: Some("a_next"),
    }])?;
    let link = |output| TensorLink {
        output,
        input: "increment",
    };
    let reserve = || head.reserve(old.version());
    let first = program
        .plan_step(reserve()?)?
        .stage_to_host(&host, limits, &[])?;
    assert_eq!(first.inspect()?.len(), 2);
    assert_eq!(
        first.inspect()?["left"].as_tensor().unwrap().to_vec_f32(),
        [2.; 4]
    );
    assert!(first.then(&mut cpu, &[link("a_next")], &[]).is_err());
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let ticket = reserve()?;
    let cancel = ticket.cancellation();
    let late = program
        .plan_step(ticket)?
        .submit_to_host(&host, limits, &[])?
        .finish()?
        .then(&mut cpu, &[link("right")], &[])?;
    cancel.cancel();
    let retry = reserve()?;
    assert!(late.inspect().is_err());
    assert!(late.publish_to_host().is_err());
    let receipt = retry.receipt();
    let pending = program
        .plan_step(retry)?
        .submit_to_host(&host, limits, &[])?;
    drop(program);
    let pending = pending.finish()?.then(&mut cpu, &[link("right")], &[])?;
    assert!(receipt.outcome().is_none());
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let (moved, result) = pending.publish_to_host()?;
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(moved.version()?.epoch(), 1);
    assert_eq!(result.outputs.len(), 1);
    assert_eq!(
        result.outputs["sum"].as_tensor().unwrap().to_vec_f32(),
        [9.; 4]
    );
    assert_eq!(
        result.state.get().get("b")?.export_fields()?[0]
            .1
            .to_vec_f32(),
        [7.; 4]
    );
    Ok(())
}

#[test]
fn fixed_host_result_reserves_the_whole_cut_before_copy_or_dispatch() -> Result<()> {
    let owner = BundleOwner::new();
    let bindings = ["a", "b"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner: &owner,
    });
    let first = bound(&["a", "b"], &bindings)?;
    let mut target = bound_source(
        &NativeStateGraph::new(tapped(&["b", "a"], &["right", "left"]), &[]).unwrap(),
        &bindings,
    )?;
    let source = super::transition::Source::default();
    let head = StateHandle::new(first.origin.version(Box::new(source.clone())));
    let old = head.pin()?;
    let reserve = || head.reserve(old.version());
    let host = HostTensorAllocator::standalone();
    let limits = ResidentTransferLimits {
        host_staging: 64,
        device_inputs: 32,
    };
    let err = target
        .plan_step(reserve()?)?
        .submit_to_host(
            &host,
            ResidentTransferLimits {
                host_staging: 63,
                ..limits
            },
            &[],
        )
        .err()
        .unwrap();
    assert!(err.to_string().contains("64 Host staging bytes"), "{err}");
    let (cpu, _, _, memory) = crate::host_tensor_tests::fixture(48);
    let small = HostTensorAllocator::new(cpu)?;
    assert!(matches!(
        target
            .plan_step(reserve()?)?
            .stage_to_host(&small, limits, &[]),
        Err(SessionError::CheckpointAllocation { index: 1, .. })
    ));
    assert_eq!(memory.retained_bytes(), 0);
    assert_eq!(source.reads.get(), 0);
    let (cpu, _, _, memory) = crate::host_tensor_tests::fixture(64);
    let exact = HostTensorAllocator::new(cpu)?;
    let pending = target
        .plan_step(reserve()?)?
        .submit_to_host(&exact, limits, &[])?;
    let result = pending.finish()?;
    assert_eq!(
        result.inspect()?["right"]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        &[2; 16]
    );
    assert_eq!(
        result.inspect()?["left"]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        &[1; 16]
    );
    drop(result);
    memory.trim_idle(u64::MAX)?;
    assert_eq!(source.reads.get(), 1);
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));

    // Both ordinary outputs were written before reading the successor failed.
    let mut faulty = Driver::new(target.storage(), None);
    faulty.next_result = Some(Box::new(Snapshot(Vec::new().into())));
    target.kernel = Box::new(faulty);
    let err = target
        .plan_step(reserve()?)?
        .stage_to_host(&exact, limits, &[])
        .err()
        .unwrap();
    assert!(err.to_string().contains("read fault"), "{err}");
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let checkpoint = old.host_checkpoint(&host, 32)?;
    let writer = checkpoint.take_over_fixed(&head)?;
    let ready = target
        .plan_step_from_host(writer.reserve(checkpoint.version())?)?
        .stage_to_host(
            &host,
            ResidentTransferLimits {
                host_staging: 64,
                ..limits
            },
            &[],
        )?;
    let result = ready.publish()?;
    assert_eq!(writer.version()?.epoch(), 1);
    assert_eq!(
        result.outputs["right"]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        &[2; 16]
    );
    Ok(())
}

#[test]
fn host_return_reuses_fields_across_a_three_slot_rotation() -> Result<()> {
    let owner = BundleOwner::new();
    let bindings = ["a", "b", "c"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner: &owner,
    });
    let mut source = bound(&["a", "b", "c"], &bindings)?;
    let head = StateHandle::new(source.seed(&[view(&[1; 4]), view(&[2; 4]), view(&[3; 4])])?);
    let graph = tapped(&["c", "a", "b"], &["third", "first", "second"]);
    let mut target = bound_source(&NativeStateGraph::new(graph, &[]).unwrap(), &bindings)?;
    let limits = ResidentTransferLimits {
        host_staging: 96,
        device_inputs: 48,
    };
    let (cpu, _, _, _) = crate::host_tensor_tests::fixture(96);
    let (_, result) = target
        .plan_step(head.reserve(&head.version()?)?)?
        .stage_to_host(&HostTensorAllocator::new(cpu)?, limits, &[])?
        .publish_to_host()?;
    // Verification exports independent copies outside the 96-byte grant.
    let inspection = HostTensorAllocator::standalone();
    for (slot, name, value) in [("a", "first", 1), ("b", "second", 2), ("c", "third", 3)] {
        let expected = [value; 4].map(u32::to_ne_bytes).concat();
        assert_eq!(
            result.outputs[name]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            expected
        );
        assert_eq!(
            result
                .state
                .get()
                .get(slot)?
                .export_fields_in(&inspection)?[0]
                .1
                .try_as_host_bytes()?,
            expected
        );
    }
    Ok(())
}

fn linked_pair(owner: &BundleOwner) -> Result<(BoundInvocation, FixedBundleProgram)> {
    let cpu = InvocationSession::new(
        tapped(&["a"], &["feature"]),
        Arc::new(nxrt_loader::WeightStore::new()),
        ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new().unwrap())),
        &[("a", owner.clone())],
    )?
    .bind_slots(&[SlotBinding {
        slot: "a",
        input: "a",
        successor: Some("a_next"),
    }])?;
    let mut g = tapped(&["b", "a"], &["right", "left"]);
    let bias = g.create_named_value("bias", Float32, static_shape([4]));
    let frame = g.create_named_value("frame", Float32, static_shape([4]));
    g.set_inputs(vec![bias, g.inputs()[0], frame, g.inputs()[1]]);
    let bindings = ["a", "b"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner,
    });
    let target = bound_source(&NativeStateGraph::new(g, &[]).unwrap(), &bindings)?;
    let rebound = target.prepared().unwrap().bind(
        FeedbackCapacity {
            max_buffer_bytes: 64,
            ..LIMIT
        },
        &bindings,
    )?;
    Ok((cpu, rebound))
}

#[test]
fn resident_links_validate_names_authority_and_retire_declines() -> Result<()> {
    let owner = BundleOwner::new();
    let (_, mut first) = linked_pair(&owner)?;
    let (_, mut last) = linked_pair(&owner)?;
    let (_, mut foreign) = linked_pair(&BundleOwner::new())?;
    let head = StateHandle::new(first.seed(&[view(&[7; 4]), view(&[2; 4])])?);
    let old = head.pin()?;
    let host = HostTensorAllocator::standalone();
    let mut start = || {
        first.plan_step(head.reserve(old.version())?)?.submit(
            &host,
            ResidentTransferLimits {
                host_staging: 0,
                device_inputs: 0,
            },
            &[view(&[0; 4]), view(&[1; 4])],
        )
    };
    let frame = TensorLink {
        output: "right",
        input: "frame",
    };
    let bias = TensorLink {
        output: "left",
        input: "bias",
    };
    let links = [frame, bias];
    for (invalid, reason) in [
        (&[frame][..], "missing"),
        (&[frame, frame], "duplicate"),
        (
            &[
                frame,
                TensorLink {
                    output: "a_next",
                    ..bias
                },
            ],
            "unknown fixed output",
        ),
        (
            &[frame, TensorLink { input: "a", ..bias }],
            "unknown fixed input",
        ),
        (
            &[
                frame,
                TensorLink {
                    output: "right",
                    ..bias
                },
            ],
            "submit_for_link",
        ),
    ] {
        let err = start()?.then_resident(&mut last, invalid).err().unwrap();
        assert!(err.to_string().contains(reason), "{err}");
    }
    assert!(start()?.then_resident(&mut foreign, &links).is_err());
    let pending = start()?.then_resident(&mut last, &links)?;
    drop(first);
    drop(last);
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let mut values = [[0; 4]; 2];
    let new = pending
        .finish(&mut values.each_mut().map(output))?
        .publish()?;
    assert_eq!(values, [[7; 4], [2; 4]]);
    assert_eq!(new.version().epoch(), 1);
    Ok(())
}

#[test]
fn named_results_fence_faults_and_retries_under_the_original_writer() -> Result<()> {
    use std::{cell::Cell, rc::Rc};
    struct Partial(Rc<Cell<usize>>);
    impl FeedbackOutputs for Partial {
        fn read(self: Box<Self>, outputs: &mut [TensorMut]) -> EpResult<()> {
            self.0.set(self.0.get() + 1);
            nxrt_ep_api::tensor::host::write_dense_bytes(&mut outputs[0], &[9; 16])?;
            Err(EpError::KernelFailed("second output unavailable".into()))
        }
    }

    let owner = BundleOwner::new();
    let (_, mut first) = linked_pair(&owner)?;
    let (_, mut last) = linked_pair(&owner)?;
    let host = HostTensorAllocator::standalone();
    let head = StateHandle::new(first.seed(&[view(&[7; 4]), view(&[2; 4])])?);
    let old = head.pin()?;
    let links = [
        TensorLink {
            output: "right",
            input: "frame",
        },
        TensorLink {
            output: "left",
            input: "bias",
        },
    ];
    let mut start = |last: &mut FixedBundleProgram, ticket| {
        first
            .plan_step(ticket)?
            .submit(&host, Default::default(), &[view(&[0; 4]), view(&[1; 4])])?
            .then_resident(last, &links)
    };
    #[derive(Clone, Copy)]
    enum Fault {
        Completion,
        Cancel,
        Read,
    }
    let reads = Rc::new(Cell::new(0));
    for fault in [Fault::Completion, Fault::Cancel, Fault::Read] {
        let ticket = head.reserve(old.version())?;
        let receipt = ticket.receipt();
        let cancel = ticket.cancellation();
        let observed = reads.clone();
        let mut driver = Driver::new(last.storage(), None);
        driver.completion = Some(Box::new(move || {
            match fault {
                Fault::Completion => {
                    return Err(EpError::KernelFailed("late completion failure".into()));
                }
                Fault::Cancel => {
                    cancel.cancel();
                }
                Fault::Read => {}
            }
            Ok(CompletedFeedback {
                state: Box::new(Snapshot(Arc::from([vec![9; 16], vec![8; 16]]))),
                outputs: Box::new(Partial(observed)),
            })
        }));
        last.kernel = Box::new(driver);
        let pending = start(&mut last, ticket)?;
        assert!(receipt.outcome().is_none());
        let err = pending.finish_named(&host, 32).err().unwrap();
        match fault {
            Fault::Completion => {
                assert!(err.to_string().contains("late completion failure"), "{err}")
            }
            Fault::Cancel => assert!(matches!(
                err,
                SessionError::StateConflict(StateConflict::Cancelled)
            )),
            Fault::Read => assert!(
                err.to_string().contains("second output unavailable"),
                "{err}"
            ),
        }
        assert_eq!(reads.get(), usize::from(matches!(fault, Fault::Read)));
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    }

    // A ready result that loses its ticket cannot attach to the next
    // reservation, even if the retry starts at exactly the same version.
    let ticket = head.reserve(old.version())?;
    let cancel = ticket.cancellation();
    let stale = start(&mut last, ticket)?.finish_named(&host, 32)?;
    cancel.cancel();
    let retry = head.reserve(old.version())?;
    let receipt = retry.receipt();
    assert!(stale.publish().is_err());
    let pending = start(&mut last, retry)?;
    drop((first, last));
    let ready = pending
        .finish_named(&host, 32)?
        .with_host_standby(&host, 32)?;
    assert!(receipt.outcome().is_none());
    let result = ready.publish()?;
    assert_eq!(result.outputs.len(), 2);
    for (name, n) in [("right", 7u32), ("left", 2u32)] {
        assert_eq!(
            result.outputs[name]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            n.to_ne_bytes().repeat(4)
        );
    }
    assert_eq!(result.state.version().epoch(), 1);
    assert_eq!(
        result.state.host_standby().unwrap().version(),
        result.state.version()
    );
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(result.state.version().clone()))
    );
    Ok(())
}

#[test]
fn bounded_link_stages_only_on_decline_and_keeps_the_original_ticket() -> Result<()> {
    let owner = BundleOwner::new();
    let (_, mut first) = linked_pair(&owner)?;
    let (_, mut last) = linked_pair(&owner)?;
    let head = StateHandle::new(first.seed(&[view(&[7; 4]), view(&[2; 4])])?);
    let old = head.pin()?;
    let host = HostTensorAllocator::standalone();
    let links = [
        TensorLink {
            output: "left",
            input: "frame",
        },
        TensorLink {
            output: "right",
            input: "bias",
        },
    ];
    let mut start = || -> Result<_> {
        let ticket = head.reserve(old.version())?;
        let cancel = ticket.cancellation();
        let receipt = ticket.receipt();
        let pending = first.plan_step(ticket)?.submit(
            &host,
            Default::default(),
            &[view(&[0; 4]), view(&[1; 4])],
        )?;
        Ok((pending, cancel, receipt))
    };
    let limits = ResidentTransferLimits {
        host_staging: 32,
        device_inputs: 32,
    };
    for fault in [true, false] {
        let (pending, cancel, receipt) = start()?;
        let mut driver = Driver::new(last.storage(), None);
        driver.on_link = Some(Box::new(move || {
            if fault {
                return Err(EpError::KernelFailed("consumer submission fault".into()));
            }
            cancel.cancel();
            Ok(())
        }));
        last.kernel = Box::new(driver);
        let err = pending
            .then_with_fallback(&mut last, &links, &host, limits)
            .err()
            .unwrap();
        if fault {
            assert!(
                err.to_string().contains("consumer submission fault"),
                "{err}"
            );
        } else {
            assert!(matches!(
                err,
                SessionError::StateConflict(StateConflict::Cancelled)
            ));
        }
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    }
    let (pending, _, receipt) = start()?;
    drop(first);
    let (next, cost) = pending.then_with_fallback(&mut last, &links, &host, limits)?;
    assert_eq!(
        (
            cost.shared_bytes,
            cost.readback_bytes,
            cost.upload_bytes,
            cost.peak_staging_bytes
        ),
        (32, 32, 32, 32)
    );
    let mut values = [[0; 4]; 2];
    let ready = next.finish(&mut values.each_mut().map(output))?;
    assert!(receipt.outcome().is_none());
    assert_eq!(ready.publish()?.version().epoch(), 1);
    assert_eq!(values, [[7; 4], [2; 4]]);
    Ok(())
}

#[test]
fn linked_fixed_steps_share_state_and_reject_cancelled_results() -> Result<()> {
    let owner = BundleOwner::new();
    let (_, mut first) = linked_pair(&owner)?;
    let (_, mut last) = linked_pair(&owner)?;
    let head = StateHandle::new(first.seed(&[view(&[7; 4]), view(&[2; 4])])?);
    let host = HostTensorAllocator::standalone();
    let old = head.pin()?;
    let reserve = || head.reserve(old.version());
    let links = [
        TensorLink {
            output: "left",
            input: "frame",
        },
        TensorLink {
            output: "right",
            input: "bias",
        },
    ];
    let inputs = [view(&[0; 4]), view(&[1; 4])];
    let limits = ResidentTransferLimits {
        host_staging: 32,
        device_inputs: 0,
    };
    assert_eq!(first.host_output_bytes()?, 32);
    assert_eq!(first.host_return_bytes()?, 64);
    let ticket = reserve()?;
    let cancel = ticket.cancellation();
    let late = first
        .plan_step(ticket)?
        .submit_for_link(&host, limits, &inputs)?
        .finish()?;
    cancel.cancel();
    let retry = reserve()?;
    assert!(
        late.with_fixed(&mut last, &links, &[], |_, _| -> Result<()> {
            panic!("cancelled intermediate reached the consumer")
        })
        .is_err()
    );
    let ready = first
        .plan_step(retry)?
        .stage_for_link(&host, limits, &inputs)?;
    let error = ready
        .with_fixed(&mut last, &links, &[], |step, views| {
            step.submit(
                &host,
                ResidentTransferLimits {
                    host_staging: 0,
                    device_inputs: 31,
                },
                views,
            )
        })
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("32 new Device input bytes"),
        "{error}"
    );
    assert!(std::ptr::eq(old.get(), head.pin()?.get()));
    let ticket = reserve()?;
    let receipt = ticket.receipt();
    let pending = first
        .plan_step(ticket)?
        .submit_for_link(&host, limits, &inputs)?;
    drop(first);
    let next = pending
        .finish()?
        .with_fixed(&mut last, &links, &[], |step, views| {
            let ResidentTransfer::Mixed(cost) = step.transfer() else {
                panic!("expected mixed route")
            };
            assert_eq!(
                (
                    cost.shared_bytes,
                    cost.readback_bytes,
                    cost.upload_bytes,
                    cost.peak_staging_bytes
                ),
                (32, 0, 32, 0)
            );
            for (v, expected) in views.iter().zip([7u32, 2]) {
                assert_eq!(
                    nxrt_ep_api::tensor::host::to_dense_bytes(v)?,
                    expected.to_ne_bytes().repeat(4)
                );
            }
            step.submit(
                &host,
                ResidentTransferLimits {
                    host_staging: 0,
                    device_inputs: 32,
                },
                views,
            )
        })?;
    let (mut a, mut b) = ([0; 4], [0; 4]);
    let ready = next.finish(&mut [output(&mut a), output(&mut b)])?;
    assert!(receipt.outcome().is_none());
    assert!(std::ptr::eq(old.get(), head.pin()?.get()));
    assert_eq!(ready.publish()?.version().epoch(), 1);
    assert_eq!((a, b), ([7; 4], [2; 4]));
    Ok(())
}

#[test]
fn linked_fixed_bridge_budgets_state_and_ordinary_tensors_together() -> Result<()> {
    let owner = BundleOwner::new();
    let bindings = ["a", "b"].map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner: &owner,
    });
    let mut first = bound_source(
        &NativeStateGraph::new(tapped(&["a", "b"], &["left", "right"]), &[]).unwrap(),
        &bindings,
    )?;
    let (_, mut last) = linked_pair(&owner)?;
    let head = StateHandle::new(first.seed(&[view(&[2; 4]), view(&[7; 4])])?);
    let host = HostTensorAllocator::standalone();
    let old = head.pin()?;
    let links = [
        TensorLink {
            output: "left",
            input: "frame",
        },
        TensorLink {
            output: "right",
            input: "bias",
        },
    ];
    // The direct binder declines a permuted state. The frame and the
    // checkpoint coexist. Reject either short budget before reading back.
    for (host_staging, device_inputs) in [(63, 64), (64, 63), (64, 64)] {
        let attempt = first
            .plan_step(head.reserve(old.version())?)?
            .submit(&host, Default::default(), &[])?
            .then_with_fallback(
                &mut last,
                &links,
                &host,
                ResidentTransferLimits {
                    host_staging,
                    device_inputs,
                },
            );
        if host_staging == 64 && device_inputs == 64 {
            let (pending, cost) = attempt?;
            assert_eq!(
                (
                    cost.shared_bytes,
                    cost.readback_bytes,
                    cost.upload_bytes,
                    cost.peak_staging_bytes
                ),
                (0, 64, 64, 64)
            );
            let mut values = [[0; 4]; 2];
            drop(pending.finish(&mut values.each_mut().map(output))?);
            assert_eq!(values, [[7; 4], [2; 4]]);
        } else {
            let err = attempt.err().unwrap();
            assert!(
                err.to_string()
                    .contains("64 Host staging bytes and 64 new Device input bytes"),
                "{err}"
            );
        }
        assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    }

    // A private standby also covers the changed slot order. It removes
    // the input readback but still charges both uploads and the new outputs.
    let saved = first
        .plan_step(head.reserve(old.version())?)?
        .stage_for_link(
            &host,
            ResidentTransferLimits {
                host_staging: 32,
                device_inputs: 0,
            },
            &[],
        )?
        .with_host_standby(&host, 32)?;
    let linked = saved.with_fixed(&mut last, &links, &[], |step, inputs| {
        assert_eq!(
            step.transfer(),
            ResidentTransfer::Checkpoint { upload_bytes: 64 }
        );
        step.submit_for_link(
            &host,
            ResidentTransferLimits {
                host_staging: 32,
                device_inputs: 64,
            },
            inputs,
        )
    })?;
    linked.discard()?;
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));

    let mut stage = |limits| {
        first
            .plan_step(head.reserve(old.version())?)?
            .stage_for_link(
                &host,
                ResidentTransferLimits {
                    host_staging: 32,
                    device_inputs: 0,
                },
                &[],
            )?
            .with_fixed(&mut last, &links, &[], |step, inputs| {
                let ResidentTransfer::Mixed(cost) = step.transfer() else {
                    panic!("expected bridge")
                };
                assert_eq!(
                    (
                        cost.shared_bytes,
                        cost.readback_bytes,
                        cost.upload_bytes,
                        cost.peak_staging_bytes
                    ),
                    (0, 32, 64, 32)
                );
                step.stage_for_link(&host, limits, inputs)
            })
    };
    for (host_staging, device_inputs) in [(63, 64), (64, 63)] {
        let error = stage(ResidentTransferLimits {
            host_staging,
            device_inputs,
        })
        .err()
        .unwrap();
        assert!(
            error
                .to_string()
                .contains("64 Host staging bytes and 64 new Device input bytes"),
            "{error}"
        );
        assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    }
    let ready = stage(ResidentTransferLimits {
        host_staging: 64,
        device_inputs: 64,
    })?;
    let limits = ResidentTransferLimits {
        host_staging: 64,
        device_inputs: 32,
    };
    let next = ready.with_fixed(&mut last, &links, &[], |step, views| {
        for (v, expected) in views.iter().zip([7u32, 2]) {
            assert_eq!(
                nxrt_ep_api::tensor::host::to_dense_bytes(v)?,
                expected.to_ne_bytes().repeat(4)
            );
        }
        step.stage_to_host(&host, limits, views)
    })?;
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    assert_eq!(next.publish_to_host()?.1.state.version().epoch(), 1);
    Ok(())
}

#[test]
fn fixed_links_borrow_inputs_in_graph_order_and_charge_the_complete_upload() -> Result<()> {
    use crate::{HostTensorRef, state::StateInputs};
    let owner = BundleOwner::new();
    let (mut cpu, mut target) = linked_pair(&owner)?;
    let host = HostTensorAllocator::standalone();
    let head = initial(&owner)?.pin()?.host_checkpoint(&host, 32)?.fork();
    let old = head.pin()?;
    let link = TensorLink {
        output: "feature",
        input: "frame",
    };
    let limits = ResidentTransferLimits {
        host_staging: 64,
        device_inputs: 64,
    };
    let reserve = || head.reserve(old.version());
    target.kernel = Box::new(Driver::new(
        target.storage(),
        Some(Box::new(|| panic!("budget must be checked before seed"))),
    ));
    let bias = host.from_raw(Float32, vec![4], &[3; 16])?;
    let err = cpu
        .stage(reserve()?, &[])?
        .with_fixed(&mut target, &[link], &[("bias", &bias)], |step, inputs| {
            assert_eq!(
                step.transfer(),
                ResidentTransfer::Checkpoint { upload_bytes: 64 }
            );
            step.stage_to_host(
                &host,
                ResidentTransferLimits {
                    device_inputs: 63,
                    ..limits
                },
                inputs,
            )
        })
        .err()
        .unwrap();
    assert!(
        err.to_string().contains("64 new Device input bytes"),
        "{err}"
    );
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    target.kernel = Box::new(Driver::new(target.storage(), None));
    let ticket = reserve()?;
    let cancel = ticket.cancellation();
    let pending = {
        let data = [3u8; 16];
        let borrowed = HostTensorRef::new(Float32, &[4], &data)?;
        let first = cpu.stage(ticket, &[])?;
        let original = first.inspect()?["feature"]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?
            .as_ptr();
        first.with_fixed(
            &mut target,
            &[link],
            StateInputs::ScopedHost(&[("bias", borrowed)]),
            |step, inputs| {
                assert_eq!(inputs.len(), 2);
                assert_eq!(inputs[0].data.0, data.as_ptr().cast());
                assert_eq!(inputs[1].data.0, original.cast());
                step.submit_to_host(&host, limits, inputs)
            },
        )?
    };
    cancel.cancel();
    let retry = reserve()?;
    assert!(pending.finish().is_err());
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    // One ordinary result may feed multiple distinct ports without copies.
    let result = cpu
        .stage(retry, &[])?
        .with_fixed(
            &mut target,
            &[
                link,
                TensorLink {
                    input: "bias",
                    ..link
                },
            ],
            &[],
            |step, inputs| {
                assert_eq!(inputs[0].data.0, inputs[1].data.0);
                step.stage_to_host(&host, limits, inputs)
            },
        )?
        .publish()?;
    assert_eq!(result.state.version().epoch(), 1);
    assert_eq!(
        result.outputs["left"].as_tensor().unwrap().to_vec_f32(),
        [0.; 4]
    );
    Ok(())
}

#[test]
fn invalid_fixed_links_abort_before_dispatch_and_preserve_the_writer() -> Result<()> {
    let owner = BundleOwner::new();
    let (mut cpu, mut target) = linked_pair(&owner)?;
    let host = HostTensorAllocator::standalone();
    let head = initial(&owner)?;
    let old = head.pin()?;
    let saved = old.host_checkpoint(&host, 32)?;
    let good = host.from_raw(Float32, vec![4], &[3; 16])?;
    let short = host.from_raw(Float32, vec![3], &[3; 12])?;
    let integer = host.from_raw(nxrt_ir::DataType::Int32, vec![4], &[3; 16])?;
    let link = TensorLink {
        output: "feature",
        input: "frame",
    };
    for (links, feeds, reason) in [
        (
            vec![TensorLink {
                output: "a_next",
                ..link
            }],
            vec![("bias", &good)],
            "cannot link output",
        ),
        (vec![link], vec![], "missing fixed input"),
        (vec![link], vec![("frame", &good)], "duplicate fixed input"),
        (
            vec![link, link],
            vec![("bias", &good)],
            "duplicate fixed input",
        ),
        (
            vec![link],
            vec![("bias", &good), ("a", &good)],
            "unknown fixed tensor input",
        ),
        (vec![link], vec![("bias", &short)], "got Float32 [3]"),
        (vec![link], vec![("bias", &integer)], "got Int32 [4]"),
    ] {
        let ticket = head.reserve(old.version())?;
        let receipt = ticket.receipt();
        let err = cpu
            .stage_from_fixed(ticket, &saved, &[])?
            .with_fixed(&mut target, &links, &feeds, |_, _| -> Result<()> {
                panic!("invalid input reached dispatch")
            })
            .unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    }
    Ok(())
}

#[test]
fn fixed_links_recheck_host_backing_after_checkpoint_upload() -> Result<()> {
    let owner = BundleOwner::new();
    let (mut cpu, mut target) = linked_pair(&owner)?;
    let host = HostTensorAllocator::standalone();
    let head = initial(&owner)?.pin()?.host_checkpoint(&host, 32)?.fork();
    let old = head.pin()?;
    let (provider, _, _, _) = crate::host_tensor_tests::fixture(1 << 20);
    let allocator = HostTensorAllocator::new(provider)?;
    let link = TensorLink {
        output: "feature",
        input: "frame",
    };
    let limits = ResidentTransferLimits {
        host_staging: 64,
        device_inputs: 64,
    };
    for asynchronous in [false, true] {
        let bias = allocator.prepare_retained_host_cache(host.zeros(Float32, vec![4])?, 4096)?;
        let backing = bias
            .borrow_host()?
            .retained_backing()
            .expect("registered CPU owner")
            .retain();
        target.kernel = Box::new(Driver::new(
            target.storage(),
            Some(Box::new(move || {
                backing.invalidate_completion();
                Ok(())
            })),
        ));
        let err = cpu
            .stage(head.reserve(old.version())?, &[])?
            .with_fixed(&mut target, &[link], &[("bias", &bias)], |step, inputs| {
                if asynchronous {
                    step.submit_to_host(&host, limits, inputs)?.finish()
                } else {
                    step.stage_to_host(&host, limits, inputs)
                }
            })
            .err()
            .unwrap();
        assert!(
            err.to_string()
                .contains("input #0 lost its completion proof"),
            "{err}"
        );
        assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    }
    Ok(())
}
