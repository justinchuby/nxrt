use super::*;

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_image_group_norm_reduces_across_channels_and_pixels() {
    let graph = image_group_norm();
    let input: Vec<f32> = (0..192)
        .map(|i| (i % 48) as f32 - 24. + (i / 48) as f32 * 2.)
        .collect();
    let out = run_native_policy(graph, &[&input], None, GroupNorm::Half);
    let std = ((48f32.powi(2) - 1.) / 12. + 1e-5).sqrt();
    for (i, actual) in out[0].iter().enumerate() {
        let normalized = ((i % 48) as f32 - 23.5) / std;
        let expected = if i % 48 < 24 {
            normalized
        } else {
            normalized * 2. + 1.
        };
        assert!(
            (actual - expected).abs() < 0.01,
            "pixel {i}: {actual} vs {expected}"
        );
    }
}

#[test]
fn short_group_mean_correction_requires_reduced_statistics() {
    for (shape, expected) in [([1, 8, 4, 4], true), ([1, 8, 4, 6], false)] {
        let mut g = image_group_norm_shape(shape);
        let id = g.value(g.outputs()[0]).producer().unwrap();
        let corrected = |g: &Graph| {
            let p = GroupNorm::Half.plan(g).unwrap();
            p.graph
                .program(&p.outputs, &[Float32])
                .unwrap()
                .operations()
                .iter()
                .any(|op| op == "reduce_mean")
        };
        assert_eq!(corrected(&g), expected);
        g.node_mut(id)
            .attributes_mut()
            .insert("stash_type".into(), Attribute::Int(10));
        assert!(!corrected(&g));
    }
}

#[test]
fn group_norm_precision_is_opt_in_and_preserves_explicit_stash() {
    let mut g = image_group_norm();
    let shape = [1, 8, 4, 6];
    let y = g.outputs()[0];
    let id = g.value(y).producer().unwrap();
    assert!(plan(&g).is_err());
    for mode in [GroupNorm::Half, GroupNorm::Scaled] {
        let result = mode.plan(&g).unwrap();
        assert_eq!(result.outputs[0].shape(), shape);
        assert!(g.node(id).attr("stash_type").is_none());
    }
    for stash in [1, 10, 11] {
        g.node_mut(id)
            .attributes_mut()
            .insert("stash_type".into(), Attribute::Int(stash));
        for mode in [GroupNorm::Half, GroupNorm::Scaled] {
            assert_eq!(mode.plan(&g).is_ok(), stash == 10);
            assert_eq!(g.node(id).attr("stash_type").unwrap().as_int(), Some(stash));
        }
    }
}

#[test]
fn invalid_compiler_policy_is_rejected_before_probing_ane() {
    use nxrt_ep_api::{EpConfig, ExecutionProvider};
    let mut provider = crate::AneExecutionProvider::default();
    for (key, setting) in [
        ("allow_fp16_group_norm", "1"),
        ("stabilize_rms", "1"),
        ("stabilize_short_norm", "1"),
        ("stabilize_short_norm", "extended"),
        ("stabilize_attention", "1"),
    ] {
        let config = EpConfig {
            options: [(key.into(), setting.into())].into(),
        };
        assert!(
            provider
                .initialize(&config)
                .unwrap_err()
                .to_string()
                .contains("requires ep.ane.allow_fp16_compute")
        );
    }
    let conflict = EpConfig {
        options: [
            ("require_cached_model".into(), "1".into()),
            ("share_loaded_program".into(), "1".into()),
        ]
        .into(),
    };
    assert!(
        provider
            .initialize(&conflict)
            .unwrap_err()
            .to_string()
            .contains("cannot both be enabled")
    );
    for key in [
        "stabilize_rms",
        "stabilize_short_norm",
        "stabilize_attention",
        "allow_fp16_compute",
        "allow_fp16_group_norm",
        "require_cached_model",
        "share_loaded_program",
    ] {
        let config = EpConfig {
            options: [(key.into(), "true".into())].into(),
        };
        let error = provider.initialize(&config).unwrap_err().to_string();
        assert!(
            error.contains(&format!("ep.ane.{key} to 0"))
                && error.contains(if key == "stabilize_short_norm" {
                    "extended"
                } else {
                    "or 1"
                }),
            "{error}"
        );
    }
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn resident_history_and_linear_attention_match_host_feedback() -> Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    use nxrt_session::{
        HostTensorAllocator,
        state::{BundleOwner, FixedBundleBinding, FixedBundleUpload, StateHandle},
    };
    let host = HostTensorAllocator::new(std::sync::Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::new()?,
    ))?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let ep = crate::AneExecutionProvider {
        allow_fp16_compute: true,
        ..Default::default()
    };
    for (g, slot) in [(causal_history(true), 1), (recurrence(1, "gated_delta"), 3)] {
        let layout = |&id| {
            let d = dims(&g, id).unwrap();
            let s = compute_contiguous_strides(&d).unwrap();
            (d, s)
        };
        let inputs = g.inputs().iter().map(layout).collect::<Vec<_>>();
        let outputs = g.outputs().iter().map(layout).collect::<Vec<_>>();
        let source = bundle_source(g.clone(), &[(slot, 1)])?;
        let disabled = crate::AneExecutionProvider::default();
        let owner = BundleOwner::new();
        let choice = nxrt_session::state::FixedBundleProgram::select(
            &source,
            &[&disabled, &ep],
            nxrt_ep_api::state_region::FeedbackCapacity {
                banks: 2,
                lanes: 1,
                max_buffer_bytes: 1 << 20,
            },
            &[FixedBundleBinding {
                input: "prior",
                slot: "history",
                owner: &owner,
            }],
        )?;
        assert_eq!(choice.declines.len(), 1);
        assert!(choice.declines[0].reason.contains("FP16"));
        let mut plan = choice.program.unwrap();
        assert_eq!(plan.provider(), "ane");
        let mut data = inputs
            .iter()
            .map(|(d, _)| vec![0f32; d.iter().product()])
            .collect::<Vec<_>>();
        data[slot].fill(0.125);
        let mut state = plan.seed(&[TensorView::new(
            DevicePtr(data[slot].as_ptr().cast()),
            DataType::Float32,
            &inputs[slot].0,
            &inputs[slot].1,
            DeviceId::cpu(),
        )])?;
        let mut y = vec![0f32; outputs[0].0.iter().product()];
        for step in 0..8 {
            for (i, values) in data.iter_mut().enumerate().filter(|(i, _)| *i != slot) {
                for (j, v) in values.iter_mut().enumerate() {
                    *v = (((j * 7 + i * 5 + step * 3) % 19) as f32 - 9.) / 32.;
                }
            }
            let views = inputs
                .iter()
                .zip(&data)
                .enumerate()
                .filter(|(i, _)| *i != slot)
                .map(|(_, ((d, s), x))| {
                    TensorView::new(
                        DevicePtr(x.as_ptr().cast()),
                        DataType::Float32,
                        d,
                        s,
                        DeviceId::cpu(),
                    )
                })
                .collect::<Vec<_>>();
            let dst = TensorMut::new(
                DevicePtrMut(y.as_mut_ptr().cast()),
                DataType::Float32,
                &outputs[0].0,
                &outputs[0].1,
                DeviceId::cpu(),
            );
            state = plan.stage(&state, &views, &mut [dst])?;
            // The independent host path explicitly reads and feeds back every step.
            let [expected, successor]: [Vec<f32>; 2] = run_native(
                g.clone(),
                &data.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            )
            .try_into()
            .unwrap();
            assert_eq!(y, expected);
            data[slot] = successor;
        }
        let mut history = vec![0f32; data[slot].len()];
        state.read(&mut [TensorMut::new(
            DevicePtrMut(history.as_mut_ptr().cast()),
            DataType::Float32,
            &outputs[1].0,
            &outputs[1].1,
            DeviceId::cpu(),
        )])?;
        assert_eq!(history, data[slot]);
        println!("state={:?} {:?}", inputs[slot].0, plan.storage());
        drop(state);

        // FP16 arithmetic permission does not authorize narrowing a checkpoint.
        let bits = [0x8000_0000u32, 0x7fc0_2345, 1, 0x7f80_0000];
        let payload = bits
            .into_iter()
            .cycle()
            .take(history.len())
            .collect::<Vec<_>>();
        let head = StateHandle::new(plan.seed(&[TensorView::new(
            DevicePtr(payload.as_ptr().cast()),
            DataType::Float32,
            &inputs[slot].0,
            &inputs[slot].1,
            DeviceId::cpu(),
        )])?);
        let limit = plan.storage().state_bytes;
        let cut = head.pin()?.host_checkpoint(&host, limit)?;
        let moved = plan.take_over_checkpoint(
            &head,
            &cut,
            FixedBundleUpload::DeviceOnly { max_bytes: limit },
        )?;
        moved.pin()?.get().read(&mut [TensorMut::new(
            DevicePtrMut(history.as_mut_ptr().cast()),
            DataType::Float32,
            &outputs[1].0,
            &outputs[1].1,
            DeviceId::cpu(),
        )])?;
        assert_eq!(bytemuck::cast_slice::<_, u32>(&history), payload);
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn reordered_slots_borrow_original_surfaces_with_one_free_bank() -> Result<()> {
    use crate::feedback::funding_tests::Books;
    use fp16_pair::{fill, out, view};
    use nxrt_ep_api::state_region::FeedbackCapacity;
    use nxrt_ir::state::{self, BundleField, BundleSpec};
    use nxrt_memory_api::DeviceKey;
    use nxrt_session::state::{
        BundleOwner, FixedBundleBinding, FixedBundleProgram, ResidentTransfer, StateHandle,
    };

    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let mut g = Graph::new();
    g.ir_version = Some(14);
    g.set_opset_import("", 29);
    g.set_opset_import(state::DOMAIN, state::VERSION);
    let dtype = DataType::Float16;
    let shape = static_shape([1, 16]);
    let spec = BundleSpec {
        schema: "accumulator.v1".into(),
        fields: vec![BundleField {
            name: "x".into(),
            dtype,
            shape: shape.clone(),
        }],
    };
    let delta = g.create_named_value("delta", dtype, shape.clone());
    g.add_input(delta);
    for (input, op) in [("first", "Add"), ("second", "Mul")] {
        let [prior, next] = [input.to_owned(), format!("{input}_next")].map(|name| {
            let id = g.create_named_value(name, dtype, vec![]);
            g.value_mut(id)
                .set_declared_type(Some(state::bundle_type()));
            id
        });
        g.add_input(prior);
        g.add_output(next);
        let [x, y] = std::array::from_fn(|_| g.create_value(dtype, shape.clone()));
        g.insert_node(Node::new(
            NodeId(0),
            op,
            vec![Some(x), Some(delta)],
            vec![y],
        ));
        for node in [
            Node::new(NodeId(0), "StateRead", vec![Some(prior)], vec![x]),
            Node::new(
                NodeId(0),
                "StateReplace",
                vec![Some(prior), Some(y)],
                vec![next],
            ),
        ] {
            let mut node = node.with_domain(state::DOMAIN);
            node.attributes.extend(spec.attributes());
            g.insert_node(node);
        }
    }
    let graph = state::NativeStateGraph::new(g, &[])?;
    let books = Books::new(DeviceKey::HOST);
    let mut ep =
        crate::AneExecutionProvider::default().with_feedback_funding(books.funding.clone())?;
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default())?;
    let capacity = FeedbackCapacity {
        banks: 2,
        lanes: 1,
        max_buffer_bytes: 1 << 20,
    };
    let owners = [BundleOwner::new(), BundleOwner::new()];
    let a = FixedBundleBinding {
        input: "first",
        slot: "left",
        owner: &owners[0],
    };
    let b = FixedBundleBinding {
        input: "second",
        slot: "right",
        owner: &owners[1],
    };
    let mut source = FixedBundleProgram::select(&graph, &[&ep], capacity, &[a, b])?
        .program
        .unwrap();
    let prepared = source.prepared().unwrap();
    let mut target = prepared.bind(
        capacity,
        &[
            FixedBundleBinding {
                input: "first",
                ..b
            },
            FixedBundleBinding {
                input: "second",
                ..a
            },
        ],
    )?;
    let head = StateHandle::new(source.seed(&[view(&fill(3.)), view(&fill(7.))])?);
    let old = head.pin()?;
    let shared = target.try_share(&old)?.expect("two reordered slots");
    let read = |pin: &nxrt_session::state::VersionPin<nxrt_session::state::FixedBundleVersion>| -> Result<_> {
        let (mut x, mut y) = (fill(0.), fill(0.));
        pin.get().read(&mut [out(&mut x), out(&mut y)])?;
        Ok((x, y))
    };
    assert_eq!(read(&shared)?, (fill(7.), fill(3.)));
    let back = source.try_share(&shared)?.unwrap();
    assert_eq!(read(&back)?, (fill(3.), fill(7.)));
    drop((shared, back, source));
    let neighbor = target.seed(&[view(&fill(0.)), view(&fill(0.))])?;
    assert_eq!(target.availability()?.unwrap().free_banks, 1);
    let host = nxrt_session::HostTensorAllocator::standalone();
    let step = target.plan_step(head.reserve(old.version())?)?;
    assert_eq!(step.transfer(), ResidentTransfer::Shared { bytes: 64 });
    let pending = step.submit(&host, Default::default(), &[view(&fill(2.))])?;
    // A different receiver replaces the bank's cached peer while the
    // first submission still owns its mapped request. Drop both programs
    // and finish in reverse order with different input permutations.
    {
        let mut sibling = prepared.bind(capacity, &[a, b])?;
        let branch = old.fork();
        let second = sibling
            .plan_step(branch.reserve(&branch.version()?)?)?
            .submit(&host, Default::default(), &[view(&fill(4.))])?;
        drop((target, sibling));
        let independent = second.finish(&mut [])?.publish()?;
        assert_eq!(read(&independent)?, (fill(7.), fill(28.)));
    }
    let committed = pending.finish(&mut [])?.publish()?;
    assert_eq!(read(&committed)?, (fill(9.), fill(6.)));
    assert_eq!(read(&old)?, (fill(3.), fill(7.)));
    let mut resumed = prepared.bind(capacity, &[a, b])?;
    let step = resumed.plan_step(head.reserve(committed.version())?)?;
    assert_eq!(step.transfer(), ResidentTransfer::Shared { bytes: 64 });
    let next = step
        .stage(&host, Default::default(), &[view(&fill(2.))], &mut [])?
        .publish()?;
    assert_eq!(read(&next)?, (fill(8.), fill(18.)));
    drop((next, committed, head, old, neighbor, resumed));
    books.check(0);
    Ok(())
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn fixed_banks_cross_compiled_transitions_under_one_authority() -> Result<()> {
    use crate::feedback::funding_tests::Books;
    use fp16_pair::{fill, graph, out, view};
    use nxrt_ep_api::state_region::FeedbackCapacity;
    use nxrt_memory_api::DeviceKey;
    use nxrt_session::state::{
        BundleOwner, FixedBundleBinding, FixedBundleProgram, FixedBundleUpload, ResidentTransfer,
        ResidentTransferLimits, StateConflict, StateHandle,
    };
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let owner = BundleOwner::new();
    let bindings = [FixedBundleBinding {
        input: "prior",
        slot: "pair",
        owner: &owner,
    }];
    let compile = |op, books: &Books| -> Result<FixedBundleProgram> {
        let mut ep =
            crate::AneExecutionProvider::default().with_feedback_funding(books.funding.clone())?;
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default())?;
        let capacity = FeedbackCapacity {
            banks: 2,
            lanes: 1,
            max_buffer_bytes: 1 << 20,
        };
        Ok(
            FixedBundleProgram::select(&graph(op)?, &[&ep], capacity, &bindings)?
                .program
                .unwrap(),
        )
    };
    let books = Books::new(DeviceKey::HOST);
    let mut add = compile("Add", &books)?;
    let mut mul = compile("Mul", &books)?;
    let total = [add.storage(), mul.storage()]
        .iter()
        .map(|s| s.bank_bytes + s.staging_bytes)
        .sum();
    books.limit(total);
    let head = StateHandle::new(add.seed(&[view(&fill(1.)), view(&fill(4.))])?);
    let mut y = fill(0.);
    let ticket = head.reserve(&head.version()?)?;
    let seed = add.stage(ticket.base().get(), &[view(&fill(2.))], &mut [out(&mut y)])?;
    ticket.publish(seed)?;
    assert_eq!(y, fill(9.));
    let old = head.pin()?;
    // Even an identical consumer has to respect physical funding isolation.
    let other = Books::new(DeviceKey::HOST);
    let mut isolated = compile("Mul", &other)?;
    let free = isolated.availability()?;
    assert!(isolated.try_share(&old)?.is_none());
    assert_eq!(isolated.availability()?, free);
    let allocator = nxrt_session::HostTensorAllocator::standalone();
    let host = old.host_checkpoint(&allocator, 64)?;
    let copied = isolated.replicate(&host, FixedBundleUpload::DeviceOnly { max_bytes: 64 })?;
    let mut expected_y = fill(0.);
    let reference = isolated.stage(
        copied.get(),
        &[view(&fill(2.))],
        &mut [out(&mut expected_y)],
    )?;
    let (mut expected_a, mut expected_b) = (fill(0.), fill(0.));
    reference.read(&mut [out(&mut expected_a), out(&mut expected_b)])?;
    assert_eq!(
        (expected_a, expected_b, expected_y),
        (fill(5.), fill(35.), fill(37.))
    );
    drop(reference);
    let limits = ResidentTransferLimits {
        host_staging: 64,
        device_inputs: 64,
    };
    let ticket = head.reserve(old.version())?;
    let step = isolated.plan_step(ticket)?;
    assert_eq!(
        step.transfer(),
        ResidentTransfer::ViaHost {
            bytes_per_direction: 64,
            peak_staging_bytes: 64
        }
    );
    let busy = step
        .stage(&allocator, limits, &[view(&fill(2.))], &mut [out(&mut y)])
        .err()
        .unwrap();
    assert!(busy.to_string().contains("2 free banks"), "{busy}");
    // The independent copy already occupies the input bank. Only the
    // successor needs space. No upload or Host staging is admitted.
    let ticket = head.reserve(old.version())?;
    let cancel = ticket.cancellation();
    let recover = isolated.plan_step_from_replica(ticket, &copied)?;
    assert_eq!(recover.transfer(), ResidentTransfer::Shared { bytes: 64 });
    let pending = recover.submit(&allocator, Default::default(), &[view(&fill(2.))])?;
    drop(copied);
    let ready = pending.finish(&mut [out(&mut y)])?;
    assert_eq!(y, expected_y);
    cancel.cancel();
    assert!(matches!(
        ready.publish(),
        Err(nxrt_session::SessionError::StateConflict(
            StateConflict::Cancelled
        ))
    ));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    assert_eq!(isolated.availability()?, free);
    // Retry after capacity returns. Discarding the completed destination
    // step must leave the old program and writer usable.
    let private = isolated.plan_step(head.reserve(old.version())?)?.stage(
        &allocator,
        limits,
        &[view(&fill(2.))],
        &mut [out(&mut y)],
    )?;
    assert_eq!(y, expected_y);
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    drop((private, isolated));
    other.check(0);
    // A caller that distrusts the old bank can bypass an otherwise
    // compatible sharing path. Commit one independent fork from Host.
    let branch = old.fork();
    let initial = branch.pin()?;
    let saved = initial.host_checkpoint(&allocator, 64)?;
    let recover = mul.plan_step_from_checkpoint(branch.reserve(initial.version())?, &saved)?;
    assert_eq!(
        recover.transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 64 }
    );
    let candidate = recover.stage(
        &allocator,
        ResidentTransferLimits {
            host_staging: 0,
            device_inputs: 64,
        },
        &[view(&fill(2.))],
        &mut [out(&mut y)],
    )?;
    assert!(std::ptr::eq(branch.pin()?.get(), initial.get()));
    let commit = candidate.publish()?;
    let (mut a, mut b) = (fill(0.), fill(0.));
    commit.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (expected_a, expected_b, expected_y));
    assert_eq!(commit.version().epoch(), 1);
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    drop((commit, saved, initial, branch));
    // The target has room for one successor but no additional input.
    let neighbor = mul.seed(&[view(&fill(0.)), view(&fill(1.))])?;
    assert_eq!(mul.availability()?.unwrap().free_banks, 1);
    // Finish a real asynchronous write before the caller cancels. A
    // retry must replace the output and state together using the sole
    // free bank, without reading the old ordinary output as an input.
    {
        let branch = old.fork();
        let initial = branch.pin()?;
        let limits = ResidentTransferLimits {
            host_staging: 32,
            device_inputs: 0,
        };
        let mut outputs = [allocator.zeros(nxrt_ir::DataType::Float16, vec![1, 16])?];
        let ticket = branch.reserve(initial.version())?;
        let cancel = ticket.cancellation();
        let ready = mul
            .plan_step(ticket)?
            .submit_preserving(&allocator, limits, &[view(&fill(3.))], &mut outputs)?
            .finish()?;
        cancel.cancel();
        assert!(matches!(
            ready.publish(),
            Err(nxrt_session::SessionError::StateConflict(
                StateConflict::Cancelled
            ))
        ));
        assert!(std::ptr::eq(branch.pin()?.get(), initial.get()));
        assert_eq!(outputs[0].try_as_host_bytes()?, &[0; 32]);
        let committed = mul
            .plan_step(branch.reserve(initial.version())?)?
            .stage_preserving(&allocator, limits, &[view(&fill(2.))], &mut outputs)?
            .publish()?;
        committed.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b), (expected_a, expected_b));
        assert_eq!(
            outputs[0].try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&expected_y)
        );
    }
    assert_eq!(mul.availability()?.unwrap().free_banks, 1);
    let ticket = head.reserve(old.version())?;
    let receipt = ticket.receipt();
    let discarded =
        mul.plan_step(ticket)?
            .submit(&allocator, Default::default(), &[view(&fill(3.))])?;
    let drain = discarded
        .cancel_into_drain()
        .ok()
        .expect("movable ANE wait");
    assert_eq!(
        receipt.outcome(),
        Some(&nxrt_session::state::WriteOutcome::Aborted)
    );
    let ticket = head.reserve(old.version())?;
    drain.wait()?;
    let cancel = ticket.cancellation();
    let step = mul.plan_step(ticket)?;
    assert_eq!(step.transfer(), ResidentTransfer::Shared { bytes: 64 });
    let cancelled = step.submit(&allocator, Default::default(), &[view(&fill(3.))])?;
    cancel.cancel();
    let ticket = head.reserve(old.version())?;
    // A replacement owns this epoch before the old submission retires.
    y = fill(-1.);
    assert!(matches!(
        cancelled.finish(&mut [out(&mut y)]),
        Err(nxrt_session::SessionError::StateConflict(
            StateConflict::Cancelled
        ))
    ));
    assert_eq!(y, fill(-1.));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let pending =
        mul.plan_step(ticket)?
            .submit(&allocator, Default::default(), &[view(&fill(2.))])?;
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    pending.finish(&mut [out(&mut y)])?.publish()?;
    let (mut a, mut b) = (fill(0.), fill(0.));
    head.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (expected_a, expected_b, expected_y));
    assert_eq!(head.version()?.epoch(), 2);
    let back = add.try_share(&head.pin()?)?.expect("reverse direction");
    let resumed = add.take_over_replica(&head, &back)?;
    drop((back, neighbor));
    let ticket = resumed.reserve(&resumed.version()?)?;
    let next = add.stage(ticket.base().get(), &[view(&fill(1.))], &mut [out(&mut y)])?;
    assert_eq!(ticket.publish(next)?.epoch(), 3);
    resumed.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (fill(6.), fill(41.), fill(42.)));
    old.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(3.), fill(7.)));
    books.check(total);
    drop((old, resumed, add, mul));
    books.check(0);
    Ok(())
}
