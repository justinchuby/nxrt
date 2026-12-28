//! Native Host recovery keeps the old device writer until commit.
use super::*;
use crate::{
    ExecutionProviderOrder,
    state::{
        BoundInvocation, InvocationSession, ResidentTransfer, ResidentTransferLimits, SlotBinding,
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
