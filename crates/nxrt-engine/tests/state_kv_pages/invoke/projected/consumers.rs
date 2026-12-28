//! Exercise tensor consumers around an opaque, page-backed invocation.
use super::*;
use nxrt_ir::state::KvRowOperand;
use nxrt_session::state::{SlotBinding, StateSlots, WriteOutcome};

fn open(readout: Readout, owner: KvOwner) -> anyhow::Result<InvocationSession> {
    let (g, weights) = reload(readout)?;
    Ok(InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("history", owner)],
    )?)
}

#[test]
fn shared_producers_and_public_context_reach_the_output_stage_once() -> anyhow::Result<()> {
    let (g, _) = reload(Readout::Logits)?;
    let input = NativeKvInput {
        input: g.inputs()[0],
        capacity: 8.try_into()?,
    };
    let admitted = NativeStateGraph::new(g, &[input]).map_err(anyhow::Error::msg)?;
    let plan = admitted
        .partition_kv_rows()
        .expect("two closed tensor stages");
    assert_eq!(plan.waves.len(), 1);
    let prefix = plan.waves[0].projections.as_ref().unwrap();
    let tail = plan.consumers.unwrap();
    assert!(!uses_state_domain(&tail.materialize()?));
    assert_eq!(
        tail.nodes().len() + prefix.nodes().len() + plan.regions[0].0.nodes().len(),
        admitted.graph().num_nodes()
    );
    assert_eq!(tail.outputs().len(), 2);
    assert_eq!(tail.inputs.len(), 5);
    let values = tail
        .inputs
        .iter()
        .filter_map(|op| match op {
            KvRowOperand::Computed(id) => Some(*id),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(values.len(), 3);
    assert_eq!(
        values
            .iter()
            .filter(|id| prefix.outputs().contains(id))
            .count(),
        1
    );
    assert!(tail.inputs.contains(&KvRowOperand::Feed("hidden".into())));
    assert!(tail.inputs.contains(&KvRowOperand::Feed("index".into())));
    assert_eq!(
        tail.initializers()
            .iter()
            .filter(|id| prefix.initializers().contains(id))
            .count(),
        1
    );
    Ok(())
}

#[test]
fn tied_weights_span_row_stages_and_lazy_fallback_without_granting_history() -> anyhow::Result<()> {
    let group = nxrt_session::SharedWeightGroup::new("siblings");
    let resources = nxrt_session::SessionResources::from(cpu()?).weight_sharing_group(&group);
    let open = |owner| -> anyhow::Result<_> {
        // Independent loads ensure reuse does not rely on graph or store identity.
        let (graph, weights) = reload(Readout::Logits)?;
        Ok(InvocationSession::new(
            graph,
            weights,
            resources.clone(),
            &[("history", owner)],
        )?)
    };
    let mut rows = open(KvOwner::with_store(
        8.try_into()?,
        Arc::new(StoreCounts::default()).observe(pool(12)?),
    ))?;
    // The only [4, 3] matrix is tied between the query and readout.
    let matrix = group
        .shared_weight_ids()
        .into_iter()
        .find(|&id| group.weight_record(id).unwrap().dims == [4, 3])
        .expect("query projection");
    let refs = || group.weight_record(matrix).unwrap().ref_count;
    assert_eq!(refs(), 2);
    assert!(!rows.has_tensor_projection());
    let sibling = open(KvOwner::dense(8.try_into()?))?;
    assert_eq!(refs(), 3);
    let foreign = sibling.empty("history")?;
    drop(sibling);
    assert_eq!(refs(), 2);

    let own = rows.empty("history")?;
    let x = Tensor::from_f32(&[1, 2, 3], &[1., 2., 3., 4., 5., 6.])?;
    let mask = visible(2, 0)?;
    let index = Tensor::from_i64(&[], &[0])?;
    let feeds = [("hidden", &x), ("index", &index), ("visible", &mask)];
    assert!(rows.invoke(&feeds, &[("history", &foreign)]).is_err());
    assert!(!rows.has_tensor_projection());
    for _ in 0..2 {
        let out = rows.invoke(&feeds, &[("history", &own)])?;
        assert_eq!(out.state("extended")?.history()?.length, 2);
        assert!(rows.has_tensor_projection());
        assert_eq!(refs(), 3);
    }
    drop(rows);
    assert_eq!(group.stats().active_sessions, 0);
    assert_eq!(group.stats().unique_weights, 0);
    Ok(())
}

#[test]
fn logits_and_next_state_match_whole_tensor_execution() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let mut direct = open(
        Readout::Logits,
        KvOwner::with_store(8.try_into()?, counts.observe(pool(12)?)),
    )?;
    let mut dense = open(Readout::Logits, KvOwner::dense(8.try_into()?))?;
    assert!(direct.row_provider().is_some());
    let mut past = direct.empty("history")?;
    let mut control = dense.empty("history")?;
    for (step, xs) in [
        &[1., 2., 3.][..],
        &[-2., 1., 0.],
        &[0., 1., 0., 1., -1., -3.],
        &[2., 3., -4.],
    ]
    .into_iter()
    .enumerate()
    {
        let t = xs.len() / 3;
        let x = Tensor::from_f32(&[1, t, 3], xs)?;
        let mask = visible(t, past.history()?.length)?;
        let index = Tensor::from_i64(&[], &[step as i64])?;
        let args = [("index", &index), ("visible", &mask), ("hidden", &x)];
        let (i, e, a) = counts.calls();
        let actual = direct.invoke(&args, &[("history", &past)])?;
        let want = dense.invoke(&args, &[("history", &control)])?;
        assert_eq!(
            counts.calls(),
            if t == 1 {
                (i, e, a + 1)
            } else {
                (i + 1, e + 1, a)
            }
        );
        assert_eq!(direct.has_tensor_projection(), step >= 2);
        for name in ["global", "logits", "score"] {
            let y = actual.tensor(name)?;
            let z = want.tensor(name)?;
            assert_eq!(y.shape, z.shape);
            for (v, w) in y.to_vec_f32().into_iter().zip(z.to_vec_f32()) {
                assert!((v - w).abs() < 3e-5, "{name} step {step}, {v} vs {w}");
            }
        }
        for (values, score) in actual
            .tensor("logits")?
            .to_vec_f32()
            .chunks_exact(4)
            .zip(actual.tensor("score")?.to_vec_f32())
        {
            assert_eq!(values[step], score);
        }
        past = actual.state("extended")?.clone();
        control = want.state("extended")?.clone();
        for (v, w) in past.export()?.iter().zip(control.export()?) {
            assert_eq!(v.as_bytes(), w.as_bytes());
        }
    }
    Ok(())
}

#[test]
fn late_tensor_error_releases_private_append_and_allows_retry() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let store = pool(4)?;
    check_failed_append(
        counts.clone(),
        counts.observe(store.clone()),
        || store.invocation_bytes_read(),
        || {
            assert_eq!(store.live_page_counts()?, (0, 0));
            Ok(())
        },
    )
}

#[test]
fn contiguous_retry_reuses_the_tail_after_a_late_failure() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let (store, books) = contiguous(8, 128);
    check_failed_append(
        counts.clone(),
        counts.observe(store.clone()),
        || store.invocation_bytes_read(),
        || {
            assert_eq!(books.used(Tier::Host), 128);
            Ok(())
        },
    )?;
    assert_eq!(store.fork_bytes_copied(), 0);
    assert_eq!(books.used(Tier::Host), 0);
    Ok(())
}

fn check_failed_append(
    counts: Arc<StoreCounts>,
    observed: Arc<dyn nxrt_session::state::KvRowStore>,
    reads: impl Fn() -> u64,
    after_failure: impl Fn() -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let s = open(
        Readout::Logits,
        KvOwner::with_store(8.try_into()?, observed),
    )?;
    let head = StateSlots::start(&[("kv", s.empty("history")?)])?;
    let mut bound = s.bind_slots(&[SlotBinding {
        slot: "kv",
        input: "history",
        successor: Some("extended"),
    }])?;
    let base = head.pin()?;
    let x = Tensor::from_f32(&[1, 1, 3], &[1., 2., 3.])?;
    let mask = visible(1, 0)?;
    for index in [4, 1] {
        let ticket = head.reserve(base.version())?;
        let receipt = ticket.receipt();
        let which = Tensor::from_i64(&[], &[index])?;
        let before = reads();
        let attempt = bound.run(
            ticket,
            &[("hidden", &x), ("visible", &mask), ("index", &which)],
        );
        // A failed downstream Gather cannot undo completed row borrows.
        assert_eq!(reads() - before, 2 * 2 * (2 + 2) * 4);
        if index == 4 {
            let err = attempt.err().expect("invalid Gather index");
            assert!(err.to_string().contains("out of range"), "{err:#}");
            assert_eq!(counts.calls(), (1, 0, 1));
            after_failure()?;
            assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
            assert_eq!(head.version()?, *base.version());
        } else {
            let step = attempt?;
            assert_eq!(step.state.get().get("kv")?.history()?.length, 1);
            assert_eq!(
                step.outputs["score"].as_tensor().unwrap().to_vec_f32(),
                [step.outputs["logits"].as_tensor().unwrap().to_vec_f32()[1]]
            );
            assert_eq!(counts.calls(), (1, 0, 2));
        }
        assert!(!bound.session().has_tensor_projection());
    }
    Ok(())
}

#[test]
fn consumers_cannot_advance_an_implicit_rng() -> anyhow::Result<()> {
    let err = open(
        Readout::ImplicitRandom,
        KvOwner::with_store(8.try_into()?, Arc::new(pool(4)?)),
    )
    .err()
    .expect("private row dispatch requires explicit state");
    assert!(err.to_string().contains("implicit node state"), "{err:#}");
    Ok(())
}

#[test]
fn separate_tensor_stages_must_agree_on_shared_dimensions() -> anyhow::Result<()> {
    // The mask and the Gather indices share a length, but neither of
    // their individual programs sees both values.
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let history = g.kv_state_input("history")?;
    let l = g.symbol("length")?;
    let t = g.symbol("tokens")?;
    let shape = vec![1.into(), 1.into(), t, 2.into()];
    let q = g.input("q", DataType::Float32, shape.clone())?;
    let k = g.input("k", DataType::Float32, shape.clone())?;
    let v = g.input("v", DataType::Float32, shape)?;
    let m = g.input("mask", DataType::Bool, vec![1.into(), 1.into(), t, l])?;
    let indices = g.input("indices", DataType::Int64, vec![l])?;
    let mut op = g.ops();
    let next = history.append(&mut op, &k, &v)?;
    let y = next.attention(&mut op, &q, Some(&m))?;
    let selected = op.onnx(
        "Gather",
        &[(&y).into(), (&indices).into()],
        &[("axis", nxrt_ir::Attribute::Int(3))],
    )?;
    g.output("selected", &selected)?;
    g.kv_state_output("next", &next)?;
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(4)?));
    let mut s = InvocationSession::new(
        g.finish()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[("history", owner)],
    )?;
    assert!(s.row_provider().is_some());
    let past = s.empty("history")?;
    let row = Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?;
    let mask = visible(1, 0)?;
    let mut run = |ids: &Tensor| -> anyhow::Result<_> {
        Ok(s.invoke(
            &[
                ("k", &row),
                ("v", &row),
                ("q", &row),
                ("mask", &mask),
                ("indices", ids),
            ],
            &[("history", &past)],
        )?)
    };
    let err = run(&Tensor::from_i64(&[2], &[0, 1])?).err().unwrap();
    assert!(err.to_string().contains("indices"), "{err:#}");
    let err = run(&Tensor::from_i64(&[], &[0])?).err().unwrap();
    assert!(err.to_string().contains("rank"), "{err:#}");
    assert_eq!(counts.calls(), (1, 0, 0));
    let valid = run(&Tensor::from_i64(&[1], &[1])?)?;
    assert_eq!(valid.tensor("selected")?.to_vec_f32(), [4.]);
    assert_eq!(counts.calls(), (1, 0, 1));
    Ok(())
}
