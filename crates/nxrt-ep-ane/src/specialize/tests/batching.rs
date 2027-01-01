use super::*;

#[test]
fn private_batch_views_require_an_invariant_leading_axis() {
    let valid = [0, 2, 1, 3, 4];
    assert!(build(&batch_views(&valid, 2)).is_ok());
    assert!(build(&batch_views(&valid, 0)).is_err());
    assert!(build(&batch_views(&[4, 2, 1, 3, 0], 2)).is_err());
    assert!(build(&batch_views(&[0, 2, 1, 1, 4], 2)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_private_batch_views_remap_split_and_concat_axes() {
    let x = std::array::from_fn::<_, 12, _>(|i| (i * i) as f32);
    let out = run_native(batch_views(&[0, 2, 1, 3, 4], -3), &[&x]);
    for (row, y) in out[0].chunks_exact(4).enumerate() {
        let a = x[6 + 2 * row] - x[2 * row];
        let b = x[7 + 2 * row] - x[2 * row + 1];
        assert_eq!(y, [a, b, -a, -b]);
    }
}

#[test]
fn prefix_scatter_requires_fixed_batch_offsets() {
    assert!(build(&prefix_scatter(1024, 1).0).is_err());
    let (mut g, offsets) = prefix_scatter(4, 3);
    assert!(build(&g).is_ok());
    g.add_input(offsets);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_prefix_scatter_sums_repeated_rows() {
    for (width, channels) in [(4, 3), (4, 16), (7, 5), (1, 4), (16, 32), (256, 64)] {
        let (g, _) = prefix_scatter(width, channels);
        let mut mask = vec![0u8; width * 2];
        for i in (1..width).step_by(2) {
            mask[i] = 1;
        }
        let x: Vec<_> = (0..width * 2 * channels)
            .map(|i| (i % 7 + 1) as f32)
            .collect();
        let mut expected = vec![0.; x.len()];
        for b in 0..2 {
            let mut row = b * width;
            for i in b * width..(b + 1) * width {
                for j in 0..channels {
                    expected[row * channels + j] += x[i * channels + j];
                }
                row += mask[i] as usize;
            }
        }
        let out = run_native_inputs(g, &[&x], Some(&mask));
        assert_eq!(out[0], expected, "{width}x{channels}");
    }
}

#[test]
fn prefix_scatter_matches_all_short_masks_without_hardware() {
    let (g, _) = prefix_scatter(4, 1);
    let plan = build(&g).unwrap();
    let rows = plan
        .inputs
        .values()
        .find_map(|(_, transform)| match transform {
            Some(Transform::PrefixRows(rows, _)) => Some(rows),
            _ => None,
        })
        .unwrap();
    for bits in 0..256 {
        let mask = (0..8).map(|i| ((bits >> i) & 1) as u8).collect::<Vec<_>>();
        let mut expected = [0; 8];
        let mut values = [1, 2, 3, 4, 5, 6, 7, 8, 0];
        for base in [0, 4] {
            let mut dst = base;
            for i in base..base + 4 {
                expected[dst] += values[i];
                dst += mask[i] as usize;
            }
        }
        for level in 0..=rows.levels() {
            let before = values;
            for (i, id) in mask.iter().map(rows.selector(level, &mask)).enumerate() {
                let v = before[id as usize];
                values[i] = if level == rows.levels() {
                    v
                } else {
                    values[i] + v
                };
            }
        }
        assert_eq!(values[..8], expected, "{bits:08b}");
    }
}

#[test]
fn boolean_mask_can_be_padded_after_widening() {
    let mut g = cast_visibility();
    let value = g.inputs()[0];
    let feed = g.create_value(DataType::Bool, static_shape([2, 2]));
    g.set_inputs(vec![feed]);
    feed_cast(&mut g, feed, value);
    let p = build(&g).unwrap();
    let visibility = p
        .inputs
        .values()
        .find_map(|(_, t)| match t {
            Some(Transform::Mask(m)) => Some(m),
            _ => None,
        })
        .unwrap();
    let mut out = [0.; 10];
    assert_eq!(visibility.dtype(), DataType::Bool);
    visibility.write(&[0, 1, 1, 0], &mut out).unwrap();
    assert_eq!(out, [1., 0., 1., 1., 1., 1., 1., 0., 1., 1.]);
}

#[test]
fn sorted_mass_borrows_a_static_window_without_changing_ports() {
    let (mut g, _, _) = sorted_mass_graph(3, 4);
    let bits = g
        .nodes()
        .values()
        .find(|n| n.op_type == "And")
        .unwrap()
        .inputs()[1]
        .unwrap();
    g.set_initializer(
        bits,
        WeightRef::Unresolved {
            dtype: DataType::Bool,
            dims: vec![1, 1, 1, 1, 1, 4],
        },
    );
    g.add_input(bits);
    let check = |bytes: &[u8]| borrowed_plan(&g, &HashMap::from([(bits, bytes)]));
    assert_eq!(check(&[1, 0, 0, 0]).unwrap().inputs.len(), 1);
    assert!(check(&[1, 0, 0]).is_err());
    assert!(matches!(
        g.initializer(bits),
        Some(WeightRef::Unresolved { .. })
    ));
}

#[test]
fn sorted_mass_requires_private_full_permutation_and_valid_mean() {
    for axis in [-2, 3] {
        let (mut g, ids, sum) = sorted_mass_graph(axis, 4);
        plan(&g).unwrap();
        for id in [ids, sum] {
            g.add_output(id);
            assert!(plan(&g).is_err());
            g.remove_output(2);
        }
        let node = g.value(sum).producer().unwrap();
        g.node_mut(node)
            .attributes_mut()
            .insert("reverse".into(), Attribute::Int(1));
        assert!(plan(&g).is_err());
    }
    assert!(plan(&sorted_mass_graph(-2, 3).0).is_err());
    assert!(plan(&sorted_mass_graph(-1, 4).0).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_sorted_mass_resolves_ties_by_original_column() {
    let scores = [
        1f32, 2., 3., 4., -1., -2., -3., -4., 4., 0., 2., 2., 0., 0., 0., 0.,
    ];
    let outputs = run_native(sorted_mass_graph(-2, 4).0, &[&scores]);
    let unit = 1. / (1. + 2. * std::f32::consts::E + std::f32::consts::E.powi(2));
    let prefix = (1. + std::f32::consts::E) * unit;
    let expected = [
        0.25,
        0.5,
        0.75,
        1.,
        1.,
        unit,
        prefix,
        1. - unit * std::f32::consts::E.powi(2),
    ];
    for (i, e) in expected.into_iter().enumerate() {
        assert!((outputs[0][i] - e).abs() < 0.002, "mass {i}: {outputs:?}");
        let selected = if i % 4 == 0 || e >= 0.5 { e } else { 0. };
        assert!(
            (outputs[1][i] - selected).abs() < 0.002,
            "mask {i}: {outputs:?}"
        );
    }
}

#[test]
fn expert_slots_require_matching_private_indices() {
    let (mut g, pos, order) = expert_slots(2);
    plan(&g).unwrap();
    g.add_output(pos);
    assert!(plan(&g).is_err());
    g.remove_output(1);
    let mut shared = g.clone();
    let external = op(
        &mut shared,
        "Cast",
        &[pos],
        &[1],
        &[("to", Attribute::Int(1))],
    );
    shared.add_output(external);
    assert!(plan(&shared).is_err());
    let mut wrong = g.clone();
    let div = wrong
        .nodes()
        .values()
        .find(|n| n.op_type == "Div")
        .unwrap()
        .id();
    let divisor = weight(&mut wrong, DataType::Int64, &[], &[1i64]);
    wrong.replace_input(div, 1, Some(divisor));
    assert!(plan(&wrong).is_err());
    let concat = g.value(order).producer().unwrap();
    g.replace_input(concat, 1, Some(pos));
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_expert_slots_keep_token_and_choice_order() {
    let x = [-1f32, 0., 1., 2., -2., 0.5, 1.5, -0.5];
    for k in [1, 2] {
        for (scores, expected_ids) in [
            ([0., 2., 3., 0., 3., 2.], [[2, 1], [1, 2]]),
            ([3., 3., 1., 4., 2., 1.], [[0, 1], [0, 1]]),
        ] {
            let outputs = run_native(expert_slots(k).0, &[&x, &scores]);
            for (i, &actual) in outputs[0].iter().enumerate() {
                let token = i / (k * 4);
                let choice = (i / 4) % k;
                let factor = (expected_ids[token][choice] + 1) as f32;
                let v = x[token * 4 + i % 4];
                let expected = factor * 0.5 * v * v / (1. + (-v).exp());
                assert!(
                    (actual - expected).abs() < 0.006,
                    "k={k} lane {i}: {actual} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn routing_requires_private_exact_indices_and_static_k() {
    assert!(build(&routed_rows(6, 3).0).is_ok());
    assert!(build(&routed_rows(5, 3).0).is_err());
    assert!(build(&routed_rows(6, -3).0).is_err());
    assert!(build(&routed_rows(2049, 3).0).is_err());
    let (mut g, k, _) = routed_rows(6, 3);
    g.add_input(k);
    assert!(build(&g).is_err());
    let (mut g, _, i) = routed_rows(6, 3);
    g.add_output(i);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_routing_preserves_ties_batch_offsets_and_repeated_updates() {
    let scores = [3., 3., 2., 4., 2., 1., 1., 2., 5., 1., 6., 6.];
    let table = [1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
    let out = run_native(routed_rows(6, 3).0, &[&scores, &table]);
    assert_eq!(out[0], [3., 4., 5., 6.]);
    assert_eq!(out[1], [1., 2., 1., 2., 11., 12., 9., 10.]);
    assert_eq!(out[2], [3., 6., 3., 4., 5., 6., 7., 8., 18., 20., 22., 24.]);
    assert_eq!(out[3], [7., 7., 5., 6.]);
    assert_eq!(out[4], [3., 6., 4., 8., 15., 20., 18., 24.]);
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn fixed_invocation_reuses_only_exact_snapshots_across_private_frames() -> Result<()> {
    use crate::feedback::funding_tests::{Books, take_traffic};
    use fp16_pair::fill;
    use nxrt_ep_api::state_region::FeedbackCapacity;
    use nxrt_session::{
        ExecutionProviderOrder, HostTensorAllocator, SessionResources,
        state::{BundleOwner, InvocationSession, ResidentTransferLimits, SlotBinding, StateSlots},
    };
    use std::sync::Arc;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let books = Books::new(nxrt_memory_api::DeviceKey::HOST);
    let mut ep =
        crate::AneExecutionProvider::default().with_feedback_funding(books.funding.clone())?;
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default())?;
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?);
    let host = HostTensorAllocator::new(cpu.clone())?;
    let resources =
        SessionResources::from(ExecutionProviderOrder::new(Arc::new(ep)).then(cpu.clone()));
    let source = fp16_pair::graph("Add")?;
    let g = source.graph();
    let input = g.value(g.inputs()[0]).name.as_deref().unwrap();
    let output = g.value(g.outputs()[0]).name.as_deref().unwrap();
    let owner = BundleOwner::new();
    let open = |resources: SessionResources| -> Result<_> {
        Ok(InvocationSession::new(
            g.clone(),
            Arc::new(nxrt_loader::WeightStore::new()),
            resources,
            &[("prior", owner.clone())],
        )?)
    };
    let configure = |allocation, host_staging, device_inputs| {
        resources.clone().fixed_bundle_feedback(
            allocation,
            FeedbackCapacity {
                banks: 2,
                lanes: 1,
                max_buffer_bytes: 1 << 20,
            },
            ResidentTransferLimits {
                host_staging,
                device_inputs,
            },
            host.clone(),
        )
    };
    use nxrt_session::state::FixedPoolAllocation::{Eager, OnDemand, Scoped};
    let profile = |h, d| configure(Eager, h, d);
    for limits in [
        profile(95, 96),
        profile(96, 95),
        configure(OnDemand, 95, 96),
        configure(OnDemand, 96, 95),
    ] {
        let err = open(limits).err().unwrap();
        assert!(
            err.to_string()
                .contains("96 Host staging bytes and 96 new Device input bytes"),
            "{err}"
        );
        books.check(0);
    }
    let session = open(profile(96, 96))?;
    assert!(!session.has_tensor_projection());
    assert_eq!(session.fixed_feedback().unwrap().state_bytes, 64);
    let tensor = |n| {
        host.from_raw(
            DataType::Float16,
            vec![1, 16],
            bytemuck::cast_slice(&fill(n)),
        )
    };
    let seed = session.initial_fields(
        "prior",
        vec![("field_2", tensor(1.)?), ("field_0", tensor(4.)?)],
    )?;
    let binding = [SlotBinding {
        input: "prior",
        slot: "pair",
        successor: Some("next"),
    }];
    let mut call = session.bind_slots(&binding)?;
    let head = StateSlots::start(&[("pair", seed)])?;
    let x = tensor(2.)?;
    let first = head.version()?;
    take_traffic();
    // The first candidate is abandoned after the whole forward.
    drop(call.stage(head.reserve(&first)?, &[(input, &x)])?);
    assert_eq!(head.version()?, first);
    assert_eq!(take_traffic().seed, 64);
    for (expected, upload) in [(9., 64), (14., 0)] {
        let result = call.run(head.reserve(&head.version()?)?, &[(input, &x)])?;
        let traffic = take_traffic();
        assert_eq!(
            (traffic.seed, traffic.input, traffic.output, traffic.read),
            (upload, 32, 32, 64)
        );
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
    }
    let mut frame = Arc::new(head.pin()?.get().clone());
    let fork = frame.clone();
    call.apply(&mut frame, &[(input, &x)])?;
    assert_eq!(take_traffic().seed, 0);
    let mut restored = fork;
    let result = call.apply(&mut restored, &[(input, &x)])?;
    assert_eq!(take_traffic().seed, 64);
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(21.))
    );
    // The two banks can alternate indefinitely. Only ordinary results
    // cross to Host until the outer writer requests the whole cut.
    use nxrt_session::state::SlotFrame;
    let mut calls = std::collections::BTreeMap::from([("cell".to_owned(), call)]);
    let mut frame = SlotFrame::new(&mut calls, restored.clone());
    for expected in [30., 41., 54.] {
        let (next, outputs) = frame.apply("cell", &[(input, &x)])?;
        let traffic = take_traffic();
        assert_eq!(
            (traffic.seed, traffic.input, traffic.output, traffic.read),
            (0, 32, 32, 0)
        );
        assert_eq!(
            outputs[output].as_tensor().unwrap().try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
        frame = next;
    }
    let mut final_cut = frame.finish()?;
    assert_eq!(take_traffic().read, 64);
    // Different compiled graphs, same logical group and funding. The
    // receiver borrows both surfaces until its forward has completed.
    let mul = fp16_pair::graph("Mul")?;
    let peer = InvocationSession::new(
        mul.graph().clone(),
        Arc::new(nxrt_loader::WeightStore::new()),
        profile(96, 96),
        &[("prior", owner.clone())],
    )?
    .bind_slots(&binding)?;
    calls.insert("peer".into(), peer);
    take_traffic();
    let mut cross = SlotFrame::new(&mut calls, final_cut.clone());
    for (name, expected) in [("cell", 69.), ("peer", 1141.), ("cell", 1160.)] {
        let (next, outputs) = cross.apply(name, &[(input, &x)])?;
        let traffic = take_traffic();
        assert_eq!(
            (traffic.seed, traffic.input, traffic.output, traffic.read),
            (0, 32, 32, 0)
        );
        assert_eq!(
            outputs[output].as_tensor().unwrap().try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
        cross = next;
    }
    let cross_cut = cross.finish()?;
    assert_eq!(take_traffic().read, 64);
    // Start each new frame on the other program. The old local bank
    // on cell is still alive but is not the input to the second frame.
    let delta = tensor(-18.)?;
    let (peer_frame, result) =
        SlotFrame::new(&mut calls, cross_cut).apply("peer", &[(input, &delta)])?;
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(1140.))
    );
    let peer_cut = peer_frame.finish()?;
    let traffic = take_traffic();
    assert_eq!(
        (traffic.seed, traffic.input, traffic.output, traffic.read),
        (0, 32, 32, 64)
    );
    let (abandoned, result) =
        SlotFrame::new(&mut calls, peer_cut.clone()).apply("cell", &[(input, &x)])?;
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(1163.))
    );
    drop(abandoned);
    let traffic = take_traffic();
    assert_eq!((traffic.seed, traffic.read), (0, 0));

    // Release the execution instances and their grants, keeping only
    // compiled programs. The last Host cut needs no further readback.
    let size = |name: &str| {
        let pool = calls[name]
            .session()
            .fixed_feedback()
            .unwrap()
            .resident
            .unwrap();
        pool.bank_bytes + pool.staging_bytes
    };
    let one = size("cell");
    let both = one + size("peer");
    books.check(both);
    for call in calls.values_mut() {
        assert!(call.park_fixed_feedback().is_some());
        assert!(call.park_fixed_feedback().is_none());
    }
    books.check(0);
    books.limit(one - 1);
    let err = SlotFrame::new(&mut calls, peer_cut.clone())
        .apply("cell", &[(input, &x)])
        .err()
        .unwrap();
    assert!(err.to_string().contains("bind fixed feedback"), "{err}");
    books.check(0);
    let traffic = take_traffic();
    assert_eq!(
        (traffic.seed, traffic.input, traffic.output, traffic.read),
        (0, 0, 0, 0)
    );

    books.limit(one);
    let (resumed, result) = SlotFrame::new(&mut calls, peer_cut).apply("cell", &[(input, &x)])?;
    let cut = resumed.finish()?;
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(1163.))
    );
    let traffic = take_traffic();
    assert_eq!(
        (traffic.seed, traffic.input, traffic.output, traffic.read),
        (64, 32, 32, 64)
    );
    books.check(one);
    // The restored peer can still borrow the exact bank.
    books.limit(both);
    let delta = tensor(-2.)?;
    let (resumed, result) = SlotFrame::new(&mut calls, cut).apply("peer", &[(input, &delta)])?;
    resumed.finish()?;
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(1159.))
    );
    let traffic = take_traffic();
    assert_eq!((traffic.seed, traffic.read), (0, 64));
    books.check(both);
    eprintln!("fixed feedback grants: both={both}, parked=0, one={one}");
    drop(calls);
    books.check(0);
    // Prepare two graphs while even one lane is unaffordable. Failure on
    // the first real use leaves both compiled factories ready for retry.
    books.limit(1);
    let pair = |policy| -> Result<_> {
        let lazy = configure(policy, 96, 96);
        let add = open(lazy.clone())?.bind_slots(&binding)?;
        let multiply = InvocationSession::new(
            mul.graph().clone(),
            Arc::new(nxrt_loader::WeightStore::new()),
            lazy,
            &[("prior", owner.clone())],
        )?
        .bind_slots(&binding)?;
        Ok(std::collections::BTreeMap::from([
            ("add".to_owned(), add),
            ("multiply".to_owned(), multiply),
        ]))
    };
    let mut waiting = pair(OnDemand)?;
    for call in waiting.values_mut() {
        let status = call.session().fixed_feedback().unwrap();
        assert_eq!(status.state_bytes, 64);
        assert!(status.resident.is_none());
        assert!(call.park_fixed_feedback().is_none());
    }
    books.check(0);
    take_traffic();
    let denied = SlotFrame::new(&mut waiting, final_cut.clone())
        .apply("add", &[(input, &x)])
        .err()
        .unwrap();
    assert!(
        denied.to_string().contains("bind fixed feedback"),
        "{denied}"
    );
    books.check(0);
    let traffic = take_traffic();
    assert_eq!(
        (traffic.seed, traffic.input, traffic.output, traffic.read),
        (0, 0, 0, 0)
    );
    assert!(
        waiting
            .values()
            .all(|call| call.session().fixed_feedback().unwrap().resident.is_none())
    );
    books.limit(one);
    let (frame, out) =
        SlotFrame::new(&mut waiting, final_cut.clone()).apply("add", &[(input, &x)])?;
    assert_eq!(
        out[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(69.))
    );
    frame.finish()?;
    assert_eq!(take_traffic().seed, 64);
    books.check(one);
    assert!(
        waiting["add"]
            .session()
            .fixed_feedback()
            .unwrap()
            .resident
            .is_some()
    );
    assert!(
        waiting["multiply"]
            .session()
            .fixed_feedback()
            .unwrap()
            .resident
            .is_none()
    );
    assert!(
        waiting
            .get_mut("add")
            .unwrap()
            .park_fixed_feedback()
            .is_some()
    );
    books.check(0);
    drop(waiting);

    // Repeat the direct chain with room for just one pool. A scoped
    // instance lives through consecutive calls but never across a switch.
    let mut scoped = pair(Scoped)?;
    books.check(0);
    take_traffic();
    let (frame, _) = SlotFrame::new(&mut scoped, final_cut.clone()).apply("add", &[(input, &x)])?;
    books.check(one);
    let (frame, _) = frame.apply("add", &[(input, &x)])?;
    books.check(one);
    drop(frame);
    books.check(0);
    let traffic = take_traffic();
    assert_eq!((traffic.seed, traffic.read), (64, 0));

    let mut frame = SlotFrame::new(&mut scoped, final_cut.clone());
    for (name, expected, read) in [("add", 69., 0), ("multiply", 1141., 64), ("add", 1160., 64)] {
        let (next, outputs) = frame.apply(name, &[(input, &x)])?;
        books.check(one);
        let traffic = take_traffic();
        assert_eq!(
            (traffic.seed, traffic.input, traffic.output, traffic.read),
            (64, 32, 32, read)
        );
        assert_eq!(
            outputs[output].as_tensor().unwrap().try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
        frame = next;
    }
    frame.finish()?;
    assert_eq!(take_traffic().read, 64);
    books.check(0);
    let mut single = final_cut.clone();
    scoped
        .get_mut("add")
        .unwrap()
        .apply(&mut single, &[(input, &x)])?;
    books.check(0);
    drop(scoped);
    let mut sibling = open(ExecutionProviderOrder::new(cpu).into())?.bind_slots(&binding)?;
    let resumed = sibling.apply(&mut restored, &[(input, &x)])?;
    assert_eq!(
        resumed[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(30.))
    );
    let resumed = sibling.apply(&mut final_cut, &[(input, &x)])?;
    assert_eq!(
        resumed[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(69.))
    );
    Ok(())
}
