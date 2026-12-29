//! Storage-only appends and explicit projection boundaries.
use super::*;
use nxrt_ir::Attribute;
use nxrt_mobius::state::{BundleField, BundleSpec};
use nxrt_session::state::SlotRecovery;
use nxrt_session::{HostTensorAllocator, state::BundleOwner};

fn writer(owner: &BundleOwner, expose: bool) -> anyhow::Result<InvocationSession> {
    field_writer(owner, expose, 1, false)
}

fn field_writer(
    owner: &BundleOwner,
    expose: bool,
    axis: usize,
    dynamic: bool,
) -> anyhow::Result<InvocationSession> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 32,
    });
    let p = g.symbol("previous")?;
    let n = g.symbol("count")?;
    let other = if dynamic {
        g.symbol("other")?
    } else {
        2.into()
    };
    let shape = |length| {
        if axis == 1 {
            vec![other, length]
        } else {
            vec![length, other]
        }
    };
    let prior = g.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.frames.v1".into(),
            fields: vec![BundleField {
                name: "frames".into(),
                dtype: DataType::Float32,
                shape: shape(p),
            }],
        },
    )?;
    let step = g.input("x", DataType::Float32, shape(n))?;
    let mut op = g.ops();
    let old = prior.read(&mut op)?.remove(0);
    let all = op.onnx(
        "Concat",
        &[(&old).into(), (&step).into()],
        &[("axis", Attribute::Int(axis.try_into()?))],
    )?;
    g.bundle_append_output("next", &prior, axis, &all)?;
    if expose {
        g.output("all", &all)?;
    }
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    Ok(InvocationSession::new(
        graph,
        weights,
        cpu()?,
        &[("prior", owner.clone())],
    )?)
}

fn frames(value: &StateValue) -> anyhow::Result<Vec<f32>> {
    let fields = value.export_fields()?;
    assert_eq!(fields[0].0, "frames");
    let t = &fields[0].1;
    assert_eq!(t.shape, [2, value.export_bytes()? / 8]);
    Ok(t.to_vec_f32())
}

#[test]
fn immutable_segments_cross_writers_and_materialize_in_lane_order() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let mut first = writer(&owner, false)?;
    assert!(!first.has_tensor_projection());
    let seed = first.initial_fields(
        "prior",
        vec![("frames", Tensor::from_f32(&[2, 1], &[1., 10.])?)],
    )?;
    let mut chunk = Tensor::from_f32(&[2, 2], &[2., 3., 20., 30.])?;
    let out = first.invoke(
        StateInputs::ScopedHost(&[("x", chunk.borrow_host()?)]),
        &[("prior", &seed)],
    )?;
    let base = out.state("next")?.clone();
    chunk.overwrite_bytes(&[0; 16])?;
    drop(first);
    let (allocator, _, memory) = staging_allocator(24)?;
    let held = allocator.zeros(DataType::Float32, vec![1])?;
    assert!(base.export_fields_in(&allocator).is_err());
    drop(held);
    memory.trim_idle(u64::MAX)?;
    let exported = base.export_fields_in(&allocator)?;
    assert!(Arc::ptr_eq(
        exported[0].1.host_tensor_allocator()?.provider(),
        allocator.provider()
    ));
    assert_eq!(exported[0].1.to_vec_f32(), [1., 2., 3., 10., 20., 30.]);
    let mut next = writer(&owner, false)?;
    let mut projected = writer(&owner, true)?;
    assert!(projected.has_tensor_projection());
    let empty = Tensor::zeros(DataType::Float32, vec![2, 0])?;
    let bad = Tensor::zeros(DataType::Float32, vec![1, 1])?;
    assert!(next.invoke(&[("x", &bad)], &[("prior", &base)]).is_err());
    for a in [4., -4.] {
        let row = Tensor::from_f32(&[2, 1], &[a, 10. * a])?;
        let branch = next.invoke(&[("x", &row)], &[("prior", &base)])?;
        let value = branch.state("next")?;
        use nxrt_session::state::StateStorageUsage;
        let usage = StateStorageUsage::measure([&seed, &base, value])?;
        let prior = StateStorageUsage::measure_retention([value], [&seed, &base])?;
        assert_eq!(prior.combined, usage);
        assert_eq!(prior.additional_bytes(), 0);
        let suffix = StateStorageUsage::measure_retention([&seed, &base], [value])?;
        assert_eq!(suffix.combined, usage);
        assert_eq!(
            (suffix.additional_units(), suffix.additional_bytes()),
            (1, 8)
        );
        assert_eq!((usage.logical_bytes, usage.unique_bytes), (64, 32));
        assert_eq!((usage.unique_units, usage.shared_units), (3, 2));
        assert_eq!((usage.shared_bytes, usage.saved_bytes()), (24, 32));
        let expected = [1., 2., 3., a, 10., 20., 30., 10. * a];
        assert_eq!(frames(value)?, expected);
        let noop = next.invoke(&[("x", &empty)], &[("prior", value)])?;
        assert_eq!(frames(noop.state("next")?)?, expected);
        let result = projected.invoke(&[("x", &row)], &[("prior", &base)])?;
        assert_eq!(result.tensor("all")?.to_vec_f32(), expected);
        assert_eq!(frames(result.state("next")?)?, expected);
        let target = writer(&BundleOwner::new(), false)?.shared_state_input("prior")?;
        let migration = target.plan_migration(value)?.unwrap();
        assert_eq!(migration.payload_bytes(), 32);
        let migrated = migration.stage(&HostTensorAllocator::standalone())?;
        target.validate(&migrated)?;
        assert_eq!(frames(&migrated)?, expected);
    }
    assert_eq!(frames(&seed)?, [1., 10.]);
    assert_eq!(frames(&base)?, [1., 2., 3., 10., 20., 30.]);
    Ok(())
}

#[test]
fn append_cost_is_independent_of_prefix_and_cancellation_discards_only_the_tail()
-> anyhow::Result<()> {
    let session = writer(&BundleOwner::new(), false)?;
    let prior = session.empty("prior")?;
    let mut writer = session.bind_slots(&[binding("carry", "prior", Some("next"))])?;
    let n = 32768;
    let prefix = Tensor::from_f32(&[2, n], &vec![3.; 2 * n])?;
    let step = Tensor::from_f32(&[2, 1], &[4., 5.])?;
    let head = StateSlots::start(&[("carry", prior)])?;
    let initial = head.pin()?;
    let start = writer.run(head.reserve(initial.version())?, &[("x", &prefix)])?;
    let reserve = || head.reserve(start.state.version());
    let ticket = reserve()?;
    let cancel = ticket.cancellation();
    let pending = writer.stage(ticket, &[("x", &step)])?;
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(pending.publish().is_err());
    let ticket = reserve()?;
    let (result, [total, largest]) = allocation_observer::requested_bytes(|| {
        writer
            .run(ticket, &[("x", &step)])
            .map_err(anyhow::Error::from)
    });
    let result = result?;
    assert!(
        total < n,
        "allocated {total} bytes, largest request {largest}, for an 8-byte step"
    );
    let updated = result.state.get().get("carry")?;
    assert_eq!(updated.export_bytes()?, 8 * (n + 1));
    assert_eq!(start.state.get().get("carry")?.export_bytes()?, 8 * n);
    let actual = frames(updated)?;
    assert_eq!(actual[n], 4.);
    assert_eq!(actual[2 * n + 1], 5.);
    head.reserve(result.state.version())?
        .restore(&start.state)?;
    assert_eq!(head.pin()?.get().get("carry")?.export_bytes()?, 8 * n);
    Ok(())
}

#[test]
fn checkpoint_streams_segmented_fields_in_dense_lane_order() -> anyhow::Result<()> {
    for axis in [0, 1] {
        let mut stream = field_writer(&BundleOwner::new(), false, axis, false)?;
        let mut value = stream.empty("prior")?;
        let mut empty = Vec::new();
        value.write_bundle_fields(&mut empty)?;
        assert!(empty.is_empty());

        let step_shape = if axis == 0 { [1, 2] } else { [2, 1] };
        let seed = Tensor::from_f32(&step_shape, &[-1., -2.])?;
        value = stream.initial_fields("prior", vec![("frames", seed)])?;

        // Use uneven steps and distinct lane contents across several runs.
        for index in 0..389 {
            let count = 1 + index % 3;
            let shape = if axis == 0 { [count, 2] } else { [2, count] };
            let data = (0..count * 2)
                .map(|i| (10 * index + i) as f32)
                .collect::<Vec<_>>();
            let step = Tensor::from_f32(&shape, &data)?;
            let result = stream.invoke(&[("x", &step)], &[("prior", &value)])?;
            value = result.state("next")?.clone();
        }
        let fields = value.export_fields()?;
        let expected = fields[0].1.try_as_host_bytes()?;
        let mut wire = vec![0; expected.len()];
        let error = value
            .write_bundle_fields(&mut &mut wire[..expected.len() - 1])
            .unwrap_err();
        assert!(error.to_string().contains("frames"), "{error}");
        let (result, [total, largest]) = allocation_observer::requested_bytes(|| {
            value
                .write_bundle_fields(&mut wire.as_mut_slice())
                .map_err(anyhow::Error::from)
        });
        result?;
        assert!(
            total < expected.len() / 4,
            "allocated {total} bytes, largest {largest}"
        );
        assert_eq!(wire, expected);

        // Keep the bare graph example in WORKFLOW_CHECKPOINTS.md executable.
        use std::io::Seek;
        let mut destination = field_writer(&BundleOwner::new(), false, axis, false)?;
        let allocator = HostTensorAllocator::standalone();
        let history = value;
        let step = Tensor::from_f32(&step_shape, &[99., -99.])?;
        let feeds = [("x", &step)];
        let input = destination.shared_state_input("prior")?;
        let shapes = history.field_shapes()?;
        input.check_bundle_shapes(&shapes)?;
        let mut file = tempfile::tempfile()?;
        history.write_bundle_fields(&mut file)?;
        file.rewind()?;
        let restored = input.read_bundle_fields(&shapes, &allocator, &mut file)?;
        let result = destination.invoke(&feeds, &[("prior", &restored)])?;

        assert_eq!(
            restored.export_fields()?[0].1.try_as_host_bytes()?,
            expected
        );
        let uninterrupted = stream.invoke(&feeds, &[("prior", &history)])?;
        let mut resumed = Vec::new();
        result.state("next")?.write_bundle_fields(&mut resumed)?;
        assert_eq!(
            resumed,
            uninterrupted.state("next")?.export_fields()?[0]
                .1
                .try_as_host_bytes()?
        );
    }
    Ok(())
}

#[test]
fn every_segment_boundary_resumes_without_extra_snapshots() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let bind = || {
        writer(&owner, false)?
            .bind_slots(&[binding("data", "prior", Some("next"))])
            .map_err(anyhow::Error::from)
    };
    let mut storage = bind()?;
    let mut sibling = bind()?;
    let empty = Tensor::zeros(DataType::Float32, vec![2, 0])?;
    let first = Tensor::from_f32(&[2, 1], &[1., 10.])?;
    let pair = Tensor::from_f32(&[2, 2], &[2., 3., 20., 30.])?;
    let last = Tensor::from_f32(&[2, 1], &[4., 40.])?;
    let resume = Tensor::from_f32(&[2, 1], &[9., 90.])?;
    let lengths = [0, 1, 3, 3, 4, 6];
    for (index, rows) in lengths.into_iter().enumerate() {
        let head = StateSlots::start(&[("data", storage.session().empty("prior")?)])?;
        let mut proposal = storage
            .stage(head.reserve(&head.version()?)?, &[("x", &empty)])?
            .retain(lengths.len().try_into()?)
            .limit_snapshots(0)?;
        for x in [&first, &pair, &empty, &last, &pair] {
            proposal = proposal.advance(&mut storage, &[("x", x)])?;
        }
        let cut = (index + 1).try_into()?;
        assert_eq!(proposal.retained_snapshots(), 0);
        assert_eq!(
            proposal.recovery(cut, "data")?,
            match rows {
                0 | 6 => SlotRecovery::Retained,
                _ => SlotRecovery::ExactPrefix { rows },
            }
        );
        let saved = proposal.publish(cut)?;
        let mut lane = [1., 2., 3., 4., 2., 3.][..rows].to_vec();
        let both = |lane: &[f32]| {
            lane.iter()
                .copied()
                .chain(lane.iter().map(|x| x * 10.))
                .collect::<Vec<_>>()
        };
        let expected = both(&lane);
        let next = sibling.run(head.reserve(saved.state.version())?, &[("x", &resume)])?;
        lane.push(9.);
        assert_eq!(frames(next.state.get().get("data")?)?, both(&lane));
        assert_eq!(frames(saved.state.get().get("data")?)?, expected);
    }
    Ok(())
}

#[test]
fn tensor_projection_ends_the_chain_and_charges_one_anchor() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let mut storage =
        writer(&owner, false)?.bind_slots(&[binding("data", "prior", Some("next"))])?;
    let mut visible =
        writer(&owner, true)?.bind_slots(&[binding("data", "prior", Some("next"))])?;
    let head = StateSlots::start(&[("data", storage.session().empty("prior")?)])?;
    let base = head.version()?;
    let n = 32768;
    let prefix = Tensor::from_f32(&[2, n], &vec![3.; 2 * n])?;
    let step = Tensor::from_f32(&[2, 1], &[4., 5.])?;
    let args = [("x", &step)];
    for limit in [0, 1] {
        let proposal = storage
            .stage(head.reserve(&base)?, &[("x", &prefix)])?
            .retain(5.try_into()?)
            .limit_snapshots(limit)?
            .advance(&mut storage, &args)?
            .advance(&mut storage, &args)?;
        let projected = proposal.advance(&mut visible, &args);
        if limit == 0 {
            let error = projected.err().expect("projection needs a pin");
            assert!(error.to_string().contains("snapshot limit 0"));
            assert_eq!(head.version()?, base);
            continue;
        }
        let proposal = projected?.advance(&mut storage, &args)?;
        assert_eq!(proposal.retained_snapshots(), 1);
        assert_eq!(
            proposal.recovery(3.try_into()?, "data")?,
            SlotRecovery::Retained
        );
        let cut = 2.try_into()?;
        assert_eq!(
            proposal.recovery(cut, "data")?,
            SlotRecovery::ExactPrefix { rows: n + 1 }
        );
        // Turn 3 stops being selectable but its payload is still the
        // only anchor for turn 2. Turn 4 can use a prefix of the tip.
        let proposal = proposal.retain_steps(|s| s.get() == 2 || s.get() == 4)?;
        let cost = proposal.slot_retention()?.additional_bytes();
        assert!(cost > 0);
        assert_eq!(proposal.earliest_retained_within(cost - 1)?.get(), 4);
        assert_eq!(proposal.earliest_retained_within(cost)?, cut);
        assert_eq!(proposal.retained_snapshots(), 1);
        let (result, [total, largest]) = allocation_observer::requested_bytes(|| {
            proposal.publish(cut).map_err(anyhow::Error::from)
        });
        let saved = result?;
        assert!(
            total < n,
            "allocated {total} bytes, largest request {largest}"
        );
        let actual = frames(saved.state.get().get("data")?)?;
        assert_eq!(actual.len(), 2 * (n + 1));
        assert_eq!([actual[n], actual[2 * n + 1]], [4., 5.]);
    }
    Ok(())
}

#[test]
fn interior_cuts_detach_only_accepted_columns_across_projections() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let mut storage =
        writer(&owner, false)?.bind_slots(&[binding("data", "prior", Some("next"))])?;
    let mut visible =
        writer(&owner, true)?.bind_slots(&[binding("data", "prior", Some("next"))])?;
    let head = StateSlots::start(&[("data", storage.session().empty("prior")?)])?;
    let empty = Tensor::zeros(DataType::Float32, vec![2, 0])?;
    let base = head.version()?;
    assert!(
        storage
            .stage_append_chunk(head.reserve(&base)?, &[("x", &empty)])
            .is_err()
    );
    let mut expected = [Vec::new(), Vec::new()];
    for (writer, a) in [(&mut storage, 1.), (&mut visible, 3.)] {
        for b in [a, a + 1.] {
            let old = head.pin()?;
            let input = Tensor::from_f32(&[2, 3], &[b, -8., -9., b * 10., -80., -90.])?;
            let staged = writer.stage_append_chunk(
                head.reserve(old.version())?,
                StateInputs::ScopedHost(&[("x", input.borrow_host()?)]),
            )?;
            drop(input);
            assert_eq!(staged.rows().get(), 3);
            let saved = staged.publish(NonZeroUsize::MIN)?;
            assert_eq!(frames(old.get().get("data")?)?, expected.concat());
            expected[0].push(b);
            expected[1].push(b * 10.);
            assert_eq!(frames(saved.get().get("data")?)?, expected.concat());
        }
    }
    let n = 32768;
    let large = Tensor::zeros(DataType::Float32, vec![2, n])?;
    let start = storage.run(head.reserve(&head.version()?)?, &[("x", &large)])?;
    let staged =
        storage.stage_append_chunk(head.reserve(start.state.version())?, &[("x", &large)])?;
    let (saved, [total, largest]) = allocation_observer::requested_bytes(|| {
        staged
            .publish(NonZeroUsize::MIN)
            .map_err(anyhow::Error::from)
    });
    let saved = saved?;
    assert!(
        total < n,
        "requested {total} bytes to retain 8 bytes, largest {largest}"
    );
    assert_eq!(saved.get().get("data")?.export_bytes()?, (n + 5) * 8);
    Ok(())
}

#[test]
fn changing_append_axis_rebases_only_the_accepted_rectangle() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let columns = field_writer(&owner, false, 1, true)?;
    let rows = field_writer(&owner, false, 0, true)?;
    let seed = columns.initial_fields(
        "prior",
        vec![("frames", Tensor::from_f32(&[2, 1], &[1., 3.])?)],
    )?;
    let head = StateSlots::start(&[("data", seed)])?;
    let ports = [binding("data", "prior", Some("next"))];
    let mut cols = columns.bind_slots(&ports)?;
    let mut rows = rows.bind_slots(&ports)?;
    let x = Tensor::from_f32(&[2, 2], &[2., -1., 4., -2.])?;
    let first = cols
        .stage_append_chunk(head.reserve(&head.version()?)?, &[("x", &x)])?
        .publish(NonZeroUsize::MIN)?;
    let y = Tensor::from_f32(&[2, 2], &[5., 6., -3., -4.])?;
    let second = rows
        .stage_append_chunk(head.reserve(first.version())?, &[("x", &y)])?
        .publish(NonZeroUsize::MIN)?;
    assert_eq!(frames(first.get().get("data")?)?, [1., 2., 3., 4.]);
    let value = second.get().get("data")?.export_fields()?;
    assert_eq!(value[0].1.shape, [3, 2]);
    assert_eq!(value[0].1.to_vec_f32(), [1., 2., 3., 4., 5., 6.]);
    Ok(())
}

#[test]
fn long_segment_chains_release_on_a_small_stack_and_preserve_a_shared_cut() -> anyhow::Result<()> {
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| -> anyhow::Result<()> {
            let mut writer = writer(&BundleOwner::new(), false)?;
            let step = Tensor::from_f32(&[2, 1], &[1., 2.])?;
            let append =
                |writer: &mut InvocationSession, prior: &StateValue| -> anyhow::Result<_> {
                    Ok(writer
                        .invoke(&[("x", &step)], &[("prior", prior)])?
                        .state("next")?
                        .clone())
                };
            let mut state = writer.empty("prior")?;
            for _ in 0..3 {
                state = append(&mut writer, &state)?;
            }
            let cut = state.clone();
            for _ in 0..4096 {
                state = append(&mut writer, &state)?;
            }
            assert_eq!(state.export_bytes()?, 4099 * 8);
            drop(state);
            assert_eq!(frames(&cut)?, [1., 1., 1., 2., 2., 2.]);
            Ok(())
        })?
        .join()
        .expect("stream worker")
}
