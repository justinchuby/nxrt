use super::*;

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn opaque_fp16_fields_share_one_publication() -> Result<()> {
    use fp16_pair::{fill, out, view};
    use half::f16;
    use nxrt_ep_api::state_region::FeedbackAvailability;
    use nxrt_ir::DataType::Float16;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let source = fp16_pair::graph("Add")?;
    let books = crate::feedback::funding_tests::Books::new(nxrt_memory_api::DeviceKey::HOST);
    let mut ep =
        crate::AneExecutionProvider::default().with_feedback_funding(books.funding.clone())?;
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default())?;
    let mut capacity = nxrt_ep_api::state_region::FeedbackCapacity {
        banks: 2,
        lanes: 1,
        // The logical tuple fits. The mandatory surfaces do not.
        max_buffer_bytes: 4096,
    };
    use nxrt_session::state::{FixedBundleProgram, FixedBundleUpload};
    let upload = FixedBundleUpload::KeepHost { max_bytes: 64 };
    let cpu = nxrt_ep_cpu::CpuExecutionProvider::new()?;
    let owner = nxrt_session::state::BundleOwner::new();
    let bindings = [nxrt_session::state::FixedBundleBinding {
        input: "prior",
        slot: "pair",
        owner: &owner,
    }];
    let declined = FixedBundleProgram::select(&source, &[&cpu, &ep], capacity, &bindings)?;
    assert!(declined.program.is_none());
    assert_eq!(declined.declines.len(), 2);
    assert!(declined.declines[1].reason.contains("budget"));
    books.check(0);
    capacity.max_buffer_bytes = 1 << 20;
    let mut plan = FixedBundleProgram::select(&source, &[&ep], capacity, &bindings)?
        .program
        .unwrap();
    assert_eq!(plan.storage().state_bytes, 64);
    let prepared = plan.prepared().expect("reusable ANE projection");
    let storage = plan.storage();
    let bank = storage.bank_bytes / storage.banks;
    let total = storage.bank_bytes + storage.staging_bytes;
    books.check(total);
    let head =
        nxrt_session::state::StateHandle::new(plan.seed(&[view(&fill(1.)), view(&fill(4.))])?);
    let abandoned = plan.submit(head.pin()?.get(), &[view(&fill(3.))])?;
    assert!(abandoned.wait_timeout(std::time::Duration::from_secs(5)));
    abandoned.discard()?;
    let mut y = fill(0.);
    let (mut a, mut b) = (fill(0.), fill(0.));
    for (expected, before) in [(9., (1., 4.)), (14., (3., 7.))] {
        let ticket = head.reserve(&head.version()?)?;
        let candidate = plan
            .submit(ticket.base().get(), &[view(&fill(2.))])?
            .finish(&mut [out(&mut y)])?;
        head.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b), (fill(before.0), fill(before.1)));
        ticket.publish(candidate)?;
        assert_eq!(y, fill(expected));
    }
    assert_eq!(head.version()?.epoch(), 2);
    drop(plan);
    books.check(bank);
    head.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(5.), fill(12.)));

    use nxrt_session::{
        ExecutionProviderOrder, HostTensorAllocator,
        state::{InvocationSession, SlotBinding, StateConflict},
    };
    use std::sync::Arc;
    let cpu = Arc::new(cpu);
    let host = HostTensorAllocator::new(cpu.clone())?;
    let old = head.pin()?;
    assert!(old.host_standby().is_none());
    assert!(old.host_checkpoint(&host, 63).is_err());
    let cut = old.host_checkpoint(&host, 64)?;
    // With a single old pin, the last bank of the replacement plan is
    // one byte too expensive. Unwind all partial grants, then retry.
    books.limit(bank + total - 1);
    let refused = FixedBundleProgram::select(&source, &[&ep], capacity, &bindings)
        .err()
        .unwrap();
    assert!(refused.to_string().contains("cannot reserve"), "{refused}");
    books.check(bank);
    let refused = prepared.bind(capacity, &bindings).err().unwrap();
    assert!(refused.to_string().contains("cannot reserve"), "{refused}");
    books.check(bank);
    books.limit(bank + total);
    drop(ep);
    let mut next = prepared.bind(capacity, &bindings)?;
    let slots = |free_banks, free_lanes| {
        Some(FeedbackAvailability {
            free_banks,
            free_lanes,
        })
    };
    assert_eq!(next.availability()?, slots(2, 1));
    assert!(next.submit(old.get(), &[view(&fill(2.))]).is_err());
    books.check(bank + total);
    println!("feedback bytes: {storage:?}, overlap={}", bank + total);
    assert!(
        next.take_over_checkpoint(&head, &cut, FixedBundleUpload::KeepHost { max_bytes: 63 })
            .is_err()
    );
    assert_eq!(head.version()?, *old.version());
    // One bank belongs to an unrelated request. The other already
    // contains the exact recovery cut. A fresh upload cannot fit.
    let neighbor = next.seed(&[view(&fill(3.)), view(&fill(-2.))])?;
    assert_eq!(next.availability()?, slots(1, 1));
    // A Host upload would consume the only bank needed by the successor.
    // The original program is gone. Use its pinned bank directly.
    let shared = next.try_share(&old)?.expect("same compiled projection");
    assert_eq!(shared.version(), old.version());
    assert_eq!(next.availability()?, slots(1, 1));
    let staged = next.stage(shared.get(), &[view(&fill(2.))], &mut [out(&mut y)])?;
    assert_eq!(y, fill(21.));
    drop(staged);
    let pending = next.submit(shared.get(), &[view(&fill(2.))])?;
    drop(shared);
    assert_eq!(next.availability()?, slots(0, 0));
    let successor = pending.finish(&mut [out(&mut y)])?;
    successor.read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (fill(7.), fill(19.), fill(21.)));
    assert_eq!(head.version()?, *old.version());
    drop(successor);
    assert_eq!(next.availability()?, slots(1, 1));
    books.check(bank + total);
    let replica = next.replicate(&cut, upload)?;
    assert_eq!(next.availability()?, slots(0, 1));
    assert!(next.try_share(&old)?.is_some());
    assert_eq!(next.availability()?, slots(0, 1));
    let busy = next
        .take_over_checkpoint(&head, &cut, upload)
        .err()
        .unwrap();
    assert!(busy.to_string().contains("pinned"), "{busy}");
    assert_eq!(head.version()?, *cut.version());
    let moved = next.take_over_replica(&head, &replica)?;
    assert_eq!(next.availability()?, slots(0, 1));
    assert!(std::ptr::eq(moved.pin()?.get(), replica.get()));
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(moved.version()?, *old.version());
    moved.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(5.), fill(12.)));

    // No second readback. Continue from the same cut on a normal Host
    // invocation and upload its successor into the resident program.
    let host_head = cut.take_over_fixed(&moved)?;
    assert_eq!(moved.version(), Err(StateConflict::Revoked));
    // A Host round trip at the same epoch can reuse that very bank.
    let resumed = next.take_over_replica(&host_head, &replica)?;
    assert_eq!(host_head.version(), Err(StateConflict::Revoked));
    assert!(std::ptr::eq(resumed.pin()?.get(), replica.get()));
    let host_head = cut.take_over_fixed(&resumed)?;
    neighbor.read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(3.), fill(-2.)));
    books.check(bank + total);
    drop((neighbor, replica));
    assert_eq!(next.availability()?, slots(2, 1));
    let graph = source.graph();
    let name = |id| graph.value(id).name.as_deref().unwrap();
    let input = name(graph.inputs()[0]);
    let output = name(graph.outputs()[0]);
    let mut invocation = InvocationSession::new(
        graph.clone(),
        Arc::new(nxrt_loader::WeightStore::new()),
        ExecutionProviderOrder::new(cpu),
        &[("prior", owner.clone())],
    )?
    .bind_slots(&[SlotBinding {
        input: "prior",
        slot: "pair",
        successor: Some("next"),
    }])?;
    let x = host.from_raw(Float16, vec![1, 16], bytemuck::cast_slice(&fill(2.)))?;
    // Feed the ordinary ANE output and both successor fields to the CPU
    // graph without binding a caller buffer or publishing an intermediate.
    {
        use nxrt_session::state::{ResidentTransferLimits, TensorLink};
        let branch = cut.fork();
        let base = branch.pin()?;
        assert_eq!(next.host_return_bytes()?, 96);
        let limits = ResidentTransferLimits {
            host_staging: 96,
            device_inputs: 64,
        };
        let ticket = branch.reserve(base.version())?;
        let receipt = ticket.receipt();
        let submitted =
            next.plan_step_from_host(ticket)?
                .submit_to_host(&host, limits, &[view(&fill(2.))])?;
        assert_eq!(next.availability()?, slots(0, 0));
        let staged = submitted.finish()?;
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(
            staged.inspect()?[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(21.))
        );
        let final_step = staged.then(&mut invocation, &[TensorLink { output, input }], &[])?;
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let result = final_step.publish()?;
        assert_eq!(result.state.version().epoch(), 1);
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(68.))
        );
        let fields = result.state.get().get("pair")?.export_fields()?;
        assert_eq!(fields.len(), 2);
        for ((_, tensor), expected) in fields.iter().zip([28., 47.]) {
            assert_eq!(
                tensor.try_as_host_bytes()?,
                bytemuck::cast_slice::<_, u8>(&fill(expected))
            );
        }
        assert_eq!(host_head.version()?, *cut.version());
        books.check(bank + total);
    }
    // Direct link: only the initial seed, first input and final result
    // cross the Host boundary. Both producer leases survive until retirement.
    {
        use crate::feedback::funding_tests::take_traffic;
        use nxrt_session::state::{ResidentTransferLimits, TensorLink};
        books.limit(bank + total * 2);
        let mut peer = prepared.bind(capacity, &bindings)?;
        let branch = cut.fork();
        let base = branch.pin()?;
        let start = |next: &mut FixedBundleProgram| -> Result<_> {
            let ticket = branch.reserve(base.version())?;
            let receipt = ticket.receipt();
            let first = next.plan_step_from_host(ticket)?.submit(
                &host,
                ResidentTransferLimits {
                    host_staging: 0,
                    device_inputs: 64,
                },
                &[view(&fill(2.))],
            )?;
            Ok((first, receipt))
        };
        let links = [TensorLink { output, input }];
        // The producer occupies this instance's only lane. Staging just
        // the ordinary frame must release it before the second dispatch.
        // Across funding domains the bank also needs an exact bridge.
        let other = crate::feedback::funding_tests::Books::new(nxrt_memory_api::DeviceKey::HOST);
        let mut other_ep =
            crate::AneExecutionProvider::default().with_feedback_funding(other.funding.clone())?;
        nxrt_ep_api::ExecutionProvider::initialize(&mut other_ep, &Default::default())?;
        let mut independent =
            FixedBundleProgram::select(&source, &[&other_ep], capacity, &bindings)?
                .program
                .unwrap();
        other.check(total);
        let held = independent.seed(&[view(&fill(1.)), view(&fill(4.))])?;
        let (first, receipt) = start(&mut next)?;
        take_traffic();
        let err = first
            .then_with_fallback(
                &mut independent,
                &links,
                &host,
                ResidentTransferLimits {
                    host_staging: 96,
                    device_inputs: 96,
                },
            )
            .err()
            .unwrap();
        assert!(err.to_string().contains("2 free banks"), "{err}");
        assert!(receipt.outcome().is_some());
        assert_eq!(take_traffic(), Default::default());
        drop(held);

        for (shared, bytes) in [(true, 32), (false, 96)] {
            for (host_staging, device_inputs) in
                [(bytes - 1, bytes), (bytes, bytes - 1), (bytes, bytes)]
            {
                let (first, receipt) = start(&mut next)?;
                take_traffic();
                let target = if shared { &mut next } else { &mut independent };
                let linked = first.then_with_fallback(
                    target,
                    &links,
                    &host,
                    ResidentTransferLimits {
                        host_staging,
                        device_inputs,
                    },
                );
                let copies = take_traffic();
                if host_staging < bytes || device_inputs < bytes {
                    let err = linked.err().unwrap();
                    assert!(
                        err.to_string()
                            .contains(&format!("{bytes} Host staging bytes")),
                        "{err}"
                    );
                    assert_eq!(copies, Default::default());
                    assert!(receipt.outcome().is_some());
                } else {
                    let (second, cost) = linked?;
                    let state = if shared { 0 } else { 64 };
                    assert_eq!(
                        (copies.seed, copies.read, copies.input, copies.output),
                        (state, state, 32, 32)
                    );
                    assert_eq!(
                        (
                            cost.shared_bytes,
                            cost.readback_bytes,
                            cost.upload_bytes,
                            cost.peak_staging_bytes
                        ),
                        (64 - state, bytes, bytes, bytes)
                    );
                    let ready = second.finish(&mut [out(&mut y)])?;
                    assert!(receipt.outcome().is_none());
                    assert_eq!(y, fill(68.));
                    drop(ready);
                }
                assert_eq!(next.availability()?, slots(2, 1));
                assert_eq!(independent.availability()?, slots(2, 1));
                assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
            }
        }
        drop(independent);
        other.check(0);
        let (first, receipt) = start(&mut next)?;
        let second = first.then_resident(&mut peer, &links)?;
        let drain = second
            .cancel_into_drain()
            .unwrap_or_else(|_| panic!("expected movable ANE drain"));
        assert!(receipt.outcome().is_some());
        assert_eq!(next.availability()?, slots(1, 0));
        assert_eq!(peer.availability()?, slots(1, 0));
        drain.wait()?;
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(peer.availability()?, slots(2, 1));
        // Reject the final output budget without reading anything,
        // release both programs and retry from the unchanged Host pin.
        let (first, receipt) = start(&mut next)?;
        let second = first.then_resident(&mut peer, &links)?;
        take_traffic();
        let err = second.finish_named(&host, 31).err().unwrap();
        assert!(err.to_string().contains("32 Host bytes"), "{err}");
        assert_eq!(take_traffic(), Default::default());
        assert!(receipt.outcome().is_some());
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(peer.availability()?, slots(2, 1));
        take_traffic();
        let (first, receipt) = start(&mut next)?;
        let (second, cost) =
            first.then_with_fallback(&mut peer, &links, &host, Default::default())?;
        assert_eq!(
            (
                cost.shared_bytes,
                cost.readback_bytes,
                cost.upload_bytes,
                cost.peak_staging_bytes
            ),
            (96, 0, 0, 0)
        );
        assert_eq!(next.availability()?, slots(1, 0));
        assert_eq!(peer.availability()?, slots(1, 0));
        let final_step = second.finish_named(&host, 32)?;
        let copied = take_traffic();
        assert_eq!(
            (copied.seed, copied.read, copied.input, copied.output),
            (64, 0, 32, 32)
        );
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(peer.availability()?, slots(1, 1));
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let final_step = final_step.with_host_standby(&host, 64)?;
        assert_eq!(take_traffic().read, 64);
        drop(peer);
        let (writer, result) = final_step.publish_to_fixed()?;
        assert_eq!(result.state.version().epoch(), 1);
        assert_eq!(branch.version(), Err(StateConflict::Revoked));
        result.state.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b), (fill(28.), fill(47.)));
        assert_eq!(result.outputs.len(), 1);
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(68.))
        );
        // Drop the last device state owner before resuming on CPU. The
        // committed result supplies the exact next input and recovery cut.
        let standby = result.state.host_standby().unwrap();
        let resumed = standby.take_over_fixed(&writer)?;
        drop((writer, result.state));
        books.check(bank + total);
        take_traffic();
        let frame = result.outputs[output].as_tensor().unwrap();
        let resumed = invocation
            .stage(resumed.reserve(standby.version())?, &[(input, frame)])?
            .publish()?;
        assert_eq!(resumed.state.version().epoch(), 2);
        assert_eq!(
            resumed.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(211.))
        );
        assert_eq!(take_traffic(), Default::default());
        books.check(bank + total);
        books.limit(bank + total);
    }
    // Transfer only the ordinary result between two fixed instances.
    // A state round trip cannot fit either edge's allowance.
    {
        use crate::feedback::funding_tests::take_traffic;
        use nxrt_session::state::{ResidentTransfer, ResidentTransferLimits, TensorLink};
        books.limit(bank + total * 2);
        let mut peer = prepared.bind(capacity, &bindings)?;
        let branch = cut.fork();
        let base = branch.pin()?;
        let ticket = branch.reserve(base.version())?;
        let receipt = ticket.receipt();
        assert_eq!(next.host_output_bytes()?, 32);
        take_traffic();
        let first = next
            .plan_step_from_host(ticket)?
            .submit_for_link(
                &host,
                ResidentTransferLimits {
                    host_staging: 32,
                    device_inputs: 64,
                },
                &[view(&fill(2.))],
            )?
            .finish()?;
        let copied = take_traffic();
        assert_eq!(
            (copied.seed, copied.read, copied.input, copied.output),
            (64, 0, 32, 32)
        );
        assert_eq!(next.availability()?, slots(1, 1));
        let second = first.with_fixed(
            &mut peer,
            &[TensorLink { output, input }],
            &[],
            |step, inputs| -> Result<_> {
                let ResidentTransfer::Mixed(cost) = step.transfer() else {
                    panic!("expected the ANE bank and a linked frame")
                };
                assert_eq!(
                    (
                        cost.shared_bytes,
                        cost.readback_bytes,
                        cost.upload_bytes,
                        cost.peak_staging_bytes
                    ),
                    (64, 0, 32, 0)
                );
                Ok(step.submit(
                    &host,
                    ResidentTransferLimits {
                        host_staging: 0,
                        device_inputs: 32,
                    },
                    inputs,
                )?)
            },
        )?;
        // The peer's outstanding submission must keep the borrowed bank
        // after the intermediate result and Host views have dropped.
        assert_eq!(next.availability()?, slots(1, 1));
        assert_eq!(peer.availability()?, slots(1, 0));
        let final_step = second.finish(&mut [out(&mut y)])?;
        let copied = take_traffic();
        assert_eq!(
            (copied.seed, copied.read, copied.input, copied.output),
            (0, 0, 32, 32)
        );
        assert_eq!(next.availability()?, slots(2, 1));
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let (writer, result) = final_step.publish_to_fixed()?;
        assert_eq!(result.version().epoch(), 1);
        result.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b, y), (fill(28.), fill(47.), fill(68.)));
        drop((writer, result, peer));
        books.check(bank + total);
        books.limit(bank + total);
    }
    // Link ordinary tensors both ways. The ANE submission must own every
    // in-flight input after the CPU result and scoped views go away.
    {
        use nxrt_session::state::{ResidentTransfer, ResidentTransferLimits, TensorLink};
        let branch = cut.fork();
        let base = branch.pin()?;
        let ticket = branch.reserve(base.version())?;
        let receipt = ticket.receipt();
        let links = [TensorLink { output, input }];
        let first = invocation.stage(ticket, &[(input, &x)])?;
        let pending = first.with_fixed(&mut next, &links, &[], |step, inputs| -> Result<_> {
            assert_eq!(
                step.transfer(),
                ResidentTransfer::Checkpoint { upload_bytes: 96 }
            );
            Ok(step.submit_to_host(
                &host,
                ResidentTransferLimits {
                    host_staging: 96,
                    device_inputs: 96,
                },
                inputs,
            )?)
        })?;
        assert_eq!(next.availability()?, slots(0, 0));
        let encoded = pending.finish()?;
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(
            encoded.inspect()?[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(68.))
        );
        let final_step = encoded.then(&mut invocation, &links, &[])?;
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let result = final_step.publish()?;
        assert_eq!(result.state.version().epoch(), 1);
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(211.))
        );
        let fields = result.state.get().get("pair")?.export_fields()?;
        assert_eq!(fields.len(), 2);
        for ((_, tensor), expected) in fields.iter().zip([96., 143.]) {
            assert_eq!(
                tensor.try_as_host_bytes()?,
                bytemuck::cast_slice::<_, u8>(&fill(expected))
            );
        }
        books.check(bank + total);
    }
    // A CPU → ANE → ANE → CPU chain on a fork uses a single Host
    // reservation. The upload and both device results remain private.
    {
        use nxrt_session::state::{ResidentTransfer, ResidentTransferLimits, WriteOutcome};
        let branch = cut.fork();
        let base = branch.pin()?;
        let ticket = branch.reserve(base.version())?;
        let receipt = ticket.receipt();
        let stage = invocation
            .stage(ticket, &[(input, &x)])?
            .plan_fixed(&mut next)?;
        assert_eq!(
            stage.transfer(),
            ResidentTransfer::Checkpoint { upload_bytes: 64 }
        );
        let pending = stage.submit(
            &host,
            ResidentTransferLimits {
                host_staging: 0,
                device_inputs: 64,
            },
            &[view(&fill(2.))],
        )?;
        assert_eq!(next.availability()?, slots(0, 0));
        let first = pending.finish(&mut [out(&mut y)])?;
        assert_eq!(y, fill(30.));
        assert_eq!(next.availability()?, slots(1, 1));
        let stage = first.plan_fixed(&mut next)?;
        assert_eq!(stage.transfer(), ResidentTransfer::Shared { bytes: 64 });
        let last = stage.stage(
            &host,
            Default::default(),
            &[view(&fill(2.))],
            &mut [out(&mut y)],
        )?;
        assert_eq!(y, fill(41.));
        let pending = last
            .into_host(&host, 64)?
            .then(&mut invocation, &[], &[(input, &x)])?;
        assert_eq!(next.availability()?, slots(2, 1));
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let result = pending.publish()?;
        assert_eq!(result.state.version().epoch(), 1);
        assert_eq!(
            receipt.outcome(),
            Some(&WriteOutcome::Published(branch.version()?))
        );
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(54.))
        );
        assert_eq!(host_head.version()?, *cut.version());
        books.check(bank + total);
    }
    let result = invocation.run(host_head.reserve(cut.version())?, &[(input, &x)])?;
    assert_eq!(
        result.outputs[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(21.))
    );
    assert_eq!(result.state.version().epoch(), 3);
    let restored = next.take_over_host(&host_head, &result.state, upload)?;
    assert!(std::ptr::eq(
        restored.pin()?.host_standby().unwrap().get(),
        result.state.get()
    ));
    assert_eq!(host_head.version(), Err(StateConflict::Revoked));
    assert_eq!(restored.version()?, *result.state.version());
    assert!(cut.take_over_fixed(&restored).is_err());
    let ticket = restored.reserve(result.state.version())?;
    let candidate = next.stage(ticket.base().get(), &[view(&fill(2.))], &mut [out(&mut y)])?;
    assert_eq!(
        ticket
            .publish(candidate.with_host_standby(&host, 64)?)?
            .epoch(),
        4
    );
    assert_eq!(y, fill(30.));
    old.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(5.), fill(12.)));
    let cancelled = restored.reserve(&restored.version()?)?;
    let pending = next.submit(cancelled.base().get(), &[view(&fill(9.))])?;
    drop(cancelled);
    let drain = pending
        .try_into_drain()
        .unwrap_or_else(|_| panic!("ANE refused drain transfer"));
    // A different caller can recover the published pair from the head,
    // even without the original writer's receipt or another device read.
    let standby = restored.pin()?.host_standby().unwrap();
    assert_eq!(next.availability()?, slots(0, 0));
    // Even with all device resources busy, Host can stage from standby.
    // A late cancellation leaves the ANE writer and its checkpoint live.
    let retry = restored.reserve(standby.version())?;
    let cancel = retry.cancellation();
    let trial = invocation.stage_from_fixed(retry, &standby, &[(input, &x)])?;
    assert_eq!(
        trial.inspect()?[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(41.))
    );
    cancel.cancel();
    assert!(matches!(
        trial.publish_to_host(),
        Err(nxrt_session::SessionError::StateConflict(
            StateConflict::Cancelled
        ))
    ));
    assert_eq!(restored.version()?, *standby.version());
    assert_eq!(next.availability()?, slots(0, 0));
    // Export a separate Host cut while the cancelled submission still
    // holds the lane. Its CPU branch can advance without a free bank.
    let fresh = restored.pin()?.host_checkpoint(&host, 64)?;
    assert_eq!(fresh.version(), standby.version());
    assert!(!std::ptr::eq(fresh.get(), standby.get()));
    let (branch, point) = fresh.fork_for_promotion();
    let chosen = invocation.run(branch.reserve(&branch.version()?)?, &[(input, &x)])?;
    // CPU execution is independent of the cancelled result, but uploading
    // the selected cut must wait for a bank even after logical cancellation.
    let busy = next.replicate(&chosen.state, upload).err().unwrap();
    assert!(busy.to_string().contains("pinned"), "{busy}");
    // A sibling parent can instead continue on CPU immediately. Neither
    // the drain nor the original parent's bank has to be released.
    let sibling = restored.pin()?.fork();
    let (child, fork) = sibling.pin()?.host_standby().unwrap().fork_for_promotion();
    let cpu = invocation.run(child.reserve(&child.version()?)?, &[(input, &x)])?;
    let (on_host, accepted) = sibling
        .reserve(fork.parent())?
        .promote_to_host(&fork, &cpu.state)?;
    assert_eq!(sibling.version(), Err(StateConflict::Revoked));
    assert!(std::ptr::eq(accepted.get(), cpu.state.get()));
    assert_eq!(next.availability()?, slots(0, 0));
    assert_eq!(restored.version()?.epoch(), 4);
    std::thread::spawn(move || drain.wait().map_err(Box::new))
        .join()
        .unwrap()?;
    assert_eq!(next.availability()?, slots(1, 1));
    {
        // Only the child's upload fits. Reuse it as the parent's new bank.
        let (child, fork) = accepted.fork_for_promotion();
        let bank = next.replicate(&child.pin()?, upload)?;
        assert_eq!(next.availability()?, slots(0, 1));
        let (device, committed) = on_host
            .reserve(fork.parent())?
            .promote_to_fixed(&fork, &bank)?;
        assert_eq!(on_host.version(), Err(StateConflict::Revoked));
        assert_eq!(device.version()?.epoch(), 2);
        assert!(std::ptr::eq(committed.get(), bank.get()));
        committed.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b), (fill(11.), fill(39.)));
        assert_eq!(next.availability()?, slots(0, 1));
    }
    assert_eq!(next.availability()?, slots(1, 1));
    let replica = next.replicate(&chosen.state, upload)?;
    assert_eq!(next.availability()?, slots(0, 1));
    assert_eq!(replica.version(), &branch.version()?);
    assert_eq!(restored.version()?, *standby.version());
    replica.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(11.), fill(39.)));
    let winner = restored
        .reserve(point.parent())?
        .promote(&point, &replica)?;
    assert_eq!(winner.version().epoch(), 5);
    let copy = winner.host_standby().unwrap();
    assert_eq!(copy.version(), winner.version());
    assert!(std::ptr::eq(copy.get(), chosen.state.get()));
    assert!(chosen.state.take_over_fixed(&restored).is_err());
    assert!(standby.take_over_fixed(&restored).is_err());
    drop((replica, winner));
    let ticket = restored.reserve(copy.version())?;
    let receipt = ticket.receipt();
    let staged = invocation.stage_from_fixed(ticket, &copy, &[(input, &x)])?;
    assert_eq!(restored.version()?, *copy.version());
    assert!(receipt.outcome().is_none());
    let (cpu_head, resumed) = staged.publish_to_host()?;
    assert_eq!(restored.version(), Err(StateConflict::Revoked));
    assert_eq!(cpu_head.version()?, *resumed.state.version());
    assert_eq!(
        receipt.outcome(),
        Some(&nxrt_session::state::WriteOutcome::Published(
            cpu_head.version()?
        ))
    );
    assert_eq!(resumed.state.version().epoch(), 6);
    assert_eq!(
        chosen.outputs[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(41.))
    );
    assert_eq!(
        resumed.outputs[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(54.))
    );
    // Return to ANE without a visible upload-only step. Keep the epoch-6
    // Host pin readable and check both fields at the first device commit.
    let ticket = cpu_head.reserve(resumed.state.version())?;
    let pending = next.plan_step_from_host(ticket)?.submit(
        &host,
        nxrt_session::state::ResidentTransferLimits {
            host_staging: 0,
            device_inputs: 64,
        },
        &[view(&fill(2.))],
    )?;
    let ready = pending
        .finish(&mut [out(&mut y)])?
        .with_host_standby(&host, 64)?;
    assert_eq!(cpu_head.version()?, *resumed.state.version());
    let (device, pin) = ready.publish_to_fixed()?;
    assert_eq!(cpu_head.version(), Err(StateConflict::Revoked));
    assert_eq!(device.version()?.epoch(), 7);
    assert_eq!(pin.host_standby().unwrap().version(), pin.version());
    pin.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (fill(15.), fill(67.), fill(69.)));
    // Recompute from Host epoch 2 while an outstanding device operation
    // holds both banks and the lane. Never publish the intermediate rewind.
    let pending = next.submit(pin.get(), &[view(&fill(9.))])?;
    let drain = pending
        .try_into_drain()
        .unwrap_or_else(|_| panic!("expected movable ANE drain"));
    assert_eq!(next.availability()?, slots(0, 0));
    assert!(cut.take_over_fixed(&device).is_err());
    let (replay, point) = device.fork_for_replay(pin.version(), &cut)?;
    assert_eq!(point.source_epoch(), 2);
    assert_eq!(point.parent().epoch(), 7);
    let first = invocation.run(replay.reserve(&replay.version()?)?, &[(input, &x)])?;
    let second = invocation.run(replay.reserve(first.state.version())?, &[(input, &x)])?;
    for (step, expected) in [(&first, 21.), (&second, 30.)] {
        assert_eq!(
            step.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
    }
    assert_eq!(device.version()?, *pin.version());
    let (recovered, selected) = device
        .reserve(point.parent())?
        .promote_to_host(&point, &second.state)?;
    assert_eq!(device.version(), Err(StateConflict::Revoked));
    assert_eq!(selected.version().epoch(), 8);
    assert!(std::ptr::eq(selected.get(), second.state.get()));
    let resumed = invocation.run(recovered.reserve(selected.version())?, &[(input, &x)])?;
    assert_eq!(
        resumed.outputs[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(41.))
    );
    assert_eq!(next.availability()?, slots(0, 0));
    drain.wait()?;
    assert_eq!(next.availability()?, slots(1, 1));
    drop((device, pin));
    // Only the in-flight reader now pins the original instance's bank.
    // Cancellation releases no funding until the drain retires.
    let shared = next.try_share(&old)?.unwrap();
    let pending = next.submit(shared.get(), &[view(&fill(3.))])?;
    drop((old, shared));
    let drain = pending
        .try_into_drain()
        .unwrap_or_else(|_| panic!("expected movable ANE drain"));
    books.check(bank + total);
    assert_eq!(next.availability()?, slots(1, 0));
    drain.wait()?;
    books.check(total);
    assert_eq!(next.availability()?, slots(2, 1));

    // Transfer alone must preserve field bits even when the compute
    // program would change them. Do not run a forward on these values.
    let bits = std::array::from_fn(|i| [0x8000, 0x7e55, 0x0001, 0x7c00][i % 4]);
    let payload = bits.map(f16::from_bits);
    let exact =
        nxrt_session::state::StateHandle::new(next.seed(&[view(&payload), view(&fill(-1.))])?);
    // A complete Host cut must fit alongside every live IOSurface.
    let memory = books.checkpoint_memory()?;
    let resources =
        nxrt_ep_cpu::CpuMemoryResources::default().with_buffer_memory(memory.clone())?;
    let bounded = HostTensorAllocator::new(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)?,
    ))?;
    books.limit(total + 63);
    let err = exact
        .pin()?
        .host_checkpoint(&bounded, 64)
        .err()
        .expect("second field must fail");
    assert!(
        matches!(
            err,
            nxrt_session::SessionError::CheckpointAllocation { index: 1, .. }
        ),
        "{err}"
    );
    books.check(total);
    books.limit(total + 64);
    let checkpoint = exact.pin()?.host_checkpoint(&bounded, 64)?;
    books.check(total + 64);
    let rebound = next.take_over_checkpoint(&exact, &checkpoint, upload)?;
    rebound.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!(a.map(f16::to_bits), bits);
    assert_eq!(b, fill(-1.));
    drop(next);
    drop(checkpoint);
    books.check(bank + 64);
    drop(rebound);
    memory.trim_idle(u64::MAX)?;
    books.check(0);
    // Keep just the compiled projection. Rebind with a fresh request
    // owner, two staging lanes and a separate bank per private result.
    let larger = 3 * bank + 2 * storage.staging_bytes;
    books.limit(larger);
    capacity.banks = 3;
    capacity.lanes = 2;
    capacity.max_buffer_bytes = larger - 1;
    assert!(prepared.bind(capacity, &bindings).is_err());
    books.check(0);
    capacity.max_buffer_bytes = larger;
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let owner = nxrt_session::state::BundleOwner::new();
                let mut fresh = prepared
                    .bind(
                        capacity,
                        &[nxrt_session::state::FixedBundleBinding {
                            input: "prior",
                            slot: "independent",
                            owner: &owner,
                        }],
                    )
                    .unwrap();
                books.check(larger);
                let initial = fresh.seed(&[view(&fill(8.)), view(&fill(11.))]).unwrap();
                let first = fresh.submit(&initial, &[view(&fill(2.))]).unwrap();
                let second = fresh.submit(&initial, &[view(&fill(3.))]).unwrap();
                drop(fresh);
                let mut y = fill(0.);
                second.finish(&mut [out(&mut y)]).unwrap();
                assert_eq!(y, fill(25.));
                first.finish(&mut [out(&mut y)]).unwrap();
                assert_eq!(y, fill(23.));
                books.check(bank);
            })
            .join()
            .unwrap();
    });
    books.check(0);
    drop(prepared);
    Ok(())
}
