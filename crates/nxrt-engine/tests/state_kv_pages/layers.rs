//! KV -> ordinary recurrent graph -> different-width KV, under one writer.
use super::*;
use nxrt_engine::native_decode::{PagedBundle, PagedKvStore, PagedLayerStep, PagedLayers};
use nxrt_ir::{Graph, Node, NodeId, static_shape};
use nxrt_kv::LayerTensorConfig;
use nxrt_session::{
    DevicePreference, SharedWeightGroup,
    state::{
        FeedbackSession, GraphStateBinding, StateConflict, StateExtent, TensorSlot, TensorState,
        TensorStateSpec, VersionPin, WriteOutcome,
    },
};

fn store(pages: usize, scratch_pages: usize) -> anyhow::Result<PagedKvStore> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};
    let layers = vec![
        LayerTensorConfig::new(1, 2),
        LayerTensorConfig::with_widths(1, 2, 3),
    ];
    let bytes = ((pages + scratch_pages) * 2 * (4 + 5) * size_of::<f32>()) as u64;
    let governor = LedgerGovernor::new(LeaseLedger::new(0, bytes, 0));
    PagedKvStore::new(PagedKvCache::new_leased(
        2,
        KvDType::F32,
        layers,
        pages,
        &governor,
        Tier::Host,
        HolderId::new(1),
    )?)
}

#[path = "layers/sparse.rs"]
mod sparse;

fn stack(pool: &PagedKvStore, encoding: StateEncoding) -> anyhow::Result<PagedLayers> {
    stack_with_capacity(pool, encoding, 16)
}

pub(super) fn stack_with_capacity(
    pool: &PagedKvStore,
    encoding: StateEncoding,
    capacity: usize,
) -> anyhow::Result<PagedLayers> {
    let cpu = CpuExecutionProvider::new()?;
    let program = |dv| -> anyhow::Result<_> {
        let graph = fixture_with_geometry(encoding, capacity, dv)?;
        let feedback = graph
            .opset_import(nxrt_ir::state::DOMAIN)
            .is_none()
            .then(|| nxrt_ir::state::KvFeedback {
                past: graph.inputs()[..2].try_into().unwrap(),
                present: graph.outputs()[2..].try_into().unwrap(),
                capacity: capacity.try_into().unwrap(),
            });
        let proof = KvRowRegion::probe(&graph, feedback)
            .map_err(anyhow::Error::msg)?
            .unwrap();
        Ok(StateProgram::select(proof, &[&cpu])?.program.unwrap())
    };
    pool.bind_layers(vec![program(2)?, program(3)?])
}

fn recurrent(
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    label: &str,
) -> anyhow::Result<FeedbackSession> {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [old, delta, next] = ["old", "delta", "next"]
        .map(|name| g.create_named_value(name, DataType::Float32, static_shape([2])));
    g.add_input(old);
    g.add_input(delta);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(old), Some(delta)],
        vec![next],
    ));
    g.add_output(next);
    let session = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .weight_sharing_group(group)
        .weight_sharing_profile_name(label)
        .model_graph(g, Arc::new(nxrt_loader::WeightStore::new()))
        .build()?;
    Ok(session.bind_state(
        spec,
        &[GraphStateBinding {
            slot: "h",
            input: "old",
            output: "next",
        }],
    )?)
}

pub(super) fn read(
    step: &mut PagedLayerStep<'_>,
    layer: usize,
    value: &[f32],
) -> anyhow::Result<Vec<f32>> {
    let contexts = step.run(
        layer,
        KvRowInputs::unmasked(&[
            ("q", &[0.; 4]),
            ("q2", &[0.; 4]),
            ("k", &[1., 2.]),
            ("v", value),
        ]),
    )?;
    assert_eq!(contexts[0], contexts[1]);
    Ok(contexts.into_iter().next().unwrap())
}

fn advance(
    session: &mut FeedbackSession,
    step: &mut PagedLayerStep<'_>,
    base: &TensorState,
    x: f32,
) -> anyhow::Result<(TensorState, Vec<f32>)> {
    let context = read(step, 0, &[x, -x])?;
    let delta = Tensor::from_f32(&[2], &context[..2])?;
    let staged = session.stage(base, &[("delta", &delta)])?;
    let h = staged.state.get("h").unwrap().to_vec_f32();
    let output = read(step, 1, &[h[0], h[1], x])?;
    Ok((staged.state, output))
}

fn check(pin: &VersionPin<PagedBundle<TensorState>>, xs: &[f32]) -> anyhow::Result<()> {
    let bundle = pin.get();
    let kv = bundle.export()?;
    assert_eq!(bundle.rows(), xs.len());
    assert_eq!(kv.sequence_len, xs.len());
    assert_eq!(kv.layers.len(), 2);
    for layer in &kv.layers {
        assert_eq!(layer.key, [1., 2.].repeat(xs.len()));
    }
    assert_eq!(
        kv.layers[0].value,
        xs.iter().flat_map(|&x| [x, -x]).collect::<Vec<_>>()
    );
    let mut h = 0.;
    let mut v = Vec::new();
    for (i, &x) in xs.iter().enumerate() {
        h += xs[..=i].iter().sum::<f32>() / (i + 1) as f32;
        v.extend([h, -h, x]);
    }
    assert_eq!(kv.layers[1].value, v);
    assert_eq!(bundle.carry().get("h").unwrap().to_vec_f32(), [h, -h]);
    Ok(())
}

#[test]
fn hybrid_siblings_accept_a_joint_cut_fork_cancel_and_restore() -> anyhow::Result<()> {
    let pool = store(10, 2)?;
    let first = stack(&pool, StateEncoding::Portable)?;
    let second = stack(&pool, StateEncoding::ExperimentalV1)?;
    let group = SharedWeightGroup::new("hybrid");
    let spec = TensorStateSpec::new(
        &group,
        vec![TensorSlot {
            name: "h".into(),
            dtype: DataType::Float32,
            shape: vec![StateExtent::Fixed(2)],
        }],
    )?;
    let mut a = recurrent(&group, &spec, "prefill")?;
    let mut b = recurrent(&group, &spec, "decode")?;
    let head = first.start(spec.initial(vec![("h", Tensor::from_f32(&[2], &[0., 0.])?)])?)?;
    let seed = first
        .stage(head.reserve(&head.version()?)?, &[2.], |step, base, &x| {
            advance(&mut a, step, base, x)
        })?
        .publish_prefix(NonZeroUsize::MIN)?;
    drop((a, first));
    // Both KV layers share the tail page. The recurrent carry lives outside it.
    let cost = seed.get().kv_fork_cost(2.try_into()?)?;
    assert_eq!(cost.cow_bytes(), 2 * (4 + 5) * 4);
    assert_eq!(cost.private_bytes(), 2 * cost.cow_bytes());
    assert!(cost.require_no_full_copy().is_err());
    let fork = seed.fork();
    let pending = second.stage(
        head.reserve(seed.version())?,
        &[6., 10., 14.],
        |step, base, &x| {
            assert_eq!(head.pin()?.get().rows(), 1);
            advance(&mut b, step, base, x)
        },
    )?;
    check(&head.pin()?, &[2.])?;
    assert_eq!(pending.outputs().len(), 3);
    assert_eq!(pending.outputs()[2], [10., -10., 8., 10., -10., 8.]);
    assert_eq!(
        pending.bytes_read(),
        (2 + 3 + 4) * 2 * 2 * (4 + 5) * size_of::<f32>()
    );
    let accepted = pending.publish_prefix(NonZeroUsize::new(2).unwrap())?;
    check(&accepted, &[2., 6., 10.])?;
    assert_eq!(accepted.version().epoch(), seed.version().epoch() + 1);
    // A feedback binding failure between the layers must undo the first write.
    let counts = pool.live_page_counts()?;
    let error = second
        .stage(head.reserve(accepted.version())?, &[()], |step, base, _| {
            let context = read(step, 0, &[-2., 2.])?;
            let delta = Tensor::from_f32(&[2], &context[..2])?;
            let feedback = b.stage(base, &[("old", &delta)])?;
            Ok((feedback.state, ()))
        })
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("bound to a state slot"));
    assert_eq!(pool.live_page_counts()?, counts);
    check(&head.pin()?, &[2., 6., 10.])?;
    let ticket = head.reserve(accepted.version())?;
    let cancel = ticket.cancellation();
    let staged = second.stage(ticket, &[-2.], |step, base, &x| {
        advance(&mut b, step, base, x)
    })?;
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(staged.publish_prefix(NonZeroUsize::MIN).is_err());
    check(&head.pin()?, &[2., 6., 10.])?;
    let next = second
        .stage(
            head.reserve(accepted.version())?,
            &[-2.],
            |step, base, &x| advance(&mut b, step, base, x),
        )?
        .publish_prefix(NonZeroUsize::MIN)?;
    check(&next, &[2., 6., 10., -2.])?;
    let other = second
        .stage(fork.reserve(&fork.version()?)?, &[14.], |step, base, &x| {
            advance(&mut b, step, base, x)
        })?
        .publish_prefix(NonZeroUsize::MIN)?;
    check(&other, &[2., 14.])?;
    head.reserve(next.version())?.restore(&seed)?;
    check(&head.pin()?, &[2.])?;
    check(&next, &[2., 6., 10., -2.])?;
    assert!(matches!(
        head.reserve(seed.version()),
        Err(StateConflict::Stale { .. })
    ));
    drop((head, seed, fork, other, accepted, next));
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn late_layer_failure_or_incomplete_stack_cannot_publish_any_group() -> anyhow::Result<()> {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let pool = store(4, 2)?;
    let good = stack(&pool, StateEncoding::Portable)?;
    let graph = fixture_with_geometry(StateEncoding::ExperimentalV1, 16, 3)?;
    let failing = pool.bind_layers(vec![
        super::versions::program(StateEncoding::Portable)?,
        super::negotiation::fail_after_append(&graph)?,
    ])?;
    assert!(pool.bind_layers(vec![]).is_err());
    let head = good.start(0u32)?;
    let run = |step: &mut PagedLayerStep<'_>, carry: &u32, _: &()| {
        read(step, 0, &[1., 2.])?;
        read(step, 1, &[3., 4., 5.])?;
        Ok((*carry + 1, ()))
    };
    let seed = good
        .stage(head.reserve(&head.version()?)?, &[()], run)?
        .publish_prefix(NonZeroUsize::MIN)?;
    let before = seed.get().export()?;
    let reserve = || head.reserve(seed.version()).unwrap();
    let check = || -> anyhow::Result<()> {
        let pin = head.pin()?;
        assert_eq!(pin.version(), seed.version());
        assert_eq!(*pin.get().carry(), 1);
        assert_eq!(pin.get().export()?, before);
        assert_eq!(pool.live_page_counts()?, (1, 0));
        Ok(())
    };
    let error = failing.stage(reserve(), &[()], run).err().unwrap();
    assert!(format!("{error:#}").contains("injected dispatch failure"));
    check()?;
    // Even suppressing a provider failure after the last append cannot seal a token.
    let result = failing.stage(reserve(), &[()], |step, _, _| {
        read(step, 0, &[1., 2.])?;
        assert!(read(step, 1, &[3., 4., 5.]).is_err());
        Ok((42, ()))
    });
    assert!(result.is_err());
    check()?;
    let missing = good.stage(reserve(), &[()], |step, _, _| {
        read(step, 0, &[1., 2.])?;
        Ok((42, ()))
    });
    assert!(missing.is_err());
    check()?;
    let reversed = good.stage(reserve(), &[()], |step, _, _| {
        read(step, 1, &[3., 4., 5.])?;
        Ok((42, ()))
    });
    assert!(reversed.is_err());
    let late = good.stage(reserve(), &[(), ()], |step, base, input| {
        let value = run(step, base, input)?;
        anyhow::ensure!(step.position() < 2, "injected downstream failure");
        Ok(value)
    });
    assert!(late.is_err());
    check()?;
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            good.stage(reserve(), &[()], |step, base, input| {
                let value = run(step, base, input)?;
                assert_ne!(step.position(), 1, "injected unwind");
                Ok(value)
            })
        }))
        .is_err()
    );
    check()?;
    let invalid = good
        .stage(reserve(), &[()], run)?
        .publish_prefix(2.try_into()?);
    assert!(invalid.is_err());
    let other = stack(&store(4, 2)?, StateEncoding::Portable)?;
    let foreign = other.stage(reserve(), &[()], run).err().unwrap();
    assert_eq!(
        foreign.downcast_ref::<StateConflict>(),
        Some(&StateConflict::Foreign)
    );
    check()?;
    let ticket = reserve();
    let cancel = ticket.cancellation();
    let aborted = good.stage(ticket, &[()], |step, _, _| {
        read(step, 0, &[1., 2.])?;
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        read(step, 1, &[3., 4., 5.])?;
        Ok((42, ()))
    });
    assert_eq!(
        aborted.err().unwrap().downcast_ref::<StateConflict>(),
        Some(&StateConflict::Cancelled)
    );
    check()?;
    let retry = good
        .stage(reserve(), &[()], run)?
        .publish_prefix(NonZeroUsize::MIN)?;
    assert_eq!(*retry.get().carry(), 2);
    assert_eq!(retry.get().rows(), 2);
    Ok(())
}

#[test]
fn late_pool_exhaustion_releases_the_whole_chunk() -> anyhow::Result<()> {
    let pool = store(1, 0)?;
    let layers = stack(&pool, StateEncoding::Portable)?;
    let head = layers.start(())?;
    let version = head.version()?;
    let run = |step: &mut PagedLayerStep<'_>, _: &(), _: &()| {
        read(step, 0, &[1., 2.])?;
        read(step, 1, &[1., 2., 3.])?;
        Ok(((), ()))
    };
    let error = layers
        .stage(head.reserve(&version)?, &[(); 3], run)
        .err()
        .unwrap();
    assert!(matches!(
        error.downcast_ref::<nxrt_kv::KvError>(),
        Some(nxrt_kv::KvError::OutOfMemory { .. })
    ));
    assert_eq!(pool.live_page_counts()?, (0, 0));
    let pin = layers
        .stage(head.reserve(&version)?, &[(); 2], run)?
        .publish_prefix(2.try_into()?)?;
    assert_eq!(pin.get().rows(), 2);
    assert_eq!(pool.live_page_counts()?, (1, 0));
    Ok(())
}

#[path = "layers/sampling.rs"]
mod sampling;

#[path = "layers/receipts.rs"]
mod receipts;
