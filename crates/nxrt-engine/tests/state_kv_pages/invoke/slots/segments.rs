//! Storage-only appends and explicit projection boundaries.
use super::*;
use nxrt_ir::Attribute;
use nxrt_mobius::state::{BundleField, BundleSpec};
use nxrt_session::{HostTensorAllocator, state::BundleOwner};

fn writer(owner: &BundleOwner, expose: bool) -> anyhow::Result<InvocationSession> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 32,
    });
    let p = g.symbol("previous")?;
    let n = g.symbol("count")?;
    let prior = g.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.frames.v1".into(),
            fields: vec![BundleField {
                name: "frames".into(),
                dtype: DataType::Float32,
                shape: vec![2.into(), p],
            }],
        },
    )?;
    let step = g.input("x", DataType::Float32, vec![2.into(), n])?;
    let mut op = g.ops();
    let old = prior.read(&mut op)?.remove(0);
    let all = op.onnx(
        "Concat",
        &[(&old).into(), (&step).into()],
        &[("axis", Attribute::Int(1))],
    )?;
    g.bundle_append_output("next", &prior, 1, &all)?;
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
