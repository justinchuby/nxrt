//! Residuals cross dispatch boundaries. The three versions commit together.
use super::*;
use nxrt_ir::{
    TensorData,
    state::{NativeKvInput, NativeStateGraph},
};
use nxrt_mobius::functional::{WeightOrientation, linear};
use nxrt_session::state::{SlotBinding, StateSlots, WriteOutcome};

fn reload(read_back: bool) -> anyhow::Result<(Graph, Arc<nxrt_loader::WeightStore>)> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 128,
        max_inline_bytes: 4096,
    });
    let c = g.kv_state_input("c")?;
    let b = g.kv_state_input("b")?;
    let a = g.kv_state_input("a")?;
    let t = g.symbol("tokens")?;
    let l = g.symbol("length")?;
    let mut x = g.input("hidden", DataType::Float32, vec![1.into(), t, 3.into()])?;
    let mask = g.input("visible", DataType::Bool, vec![1.into(), 1.into(), t, l])?;
    let mut op = g.ops();
    let mut weight = |dims: &[usize], data: &[f32]| {
        op.constant(&TensorData::from_raw(
            DataType::Float32,
            dims.to_vec(),
            data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ))
    };
    let wq = weight(&[4, 3], &[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., -1., 0.])?;
    let wk = weight(&[3, 2], &[1., 0., 0., 1., 0., -1.])?;
    let wv = weight(&[2, 3], &[0., 1., 0., -1., 0., 2.])?;
    let mut layers = Vec::new();
    for history in [a, b, c] {
        let mut project = |w, orientation, heads| {
            let z = linear(&mut op, &x, w, None, orientation)?;
            let split = op.reshape_to(&z, &[0, 0, heads, 2])?;
            op.transpose(&split, &[0, 2, 1, 3])
        };
        let q = project(&wq, WeightOrientation::OutputInput, 2)?;
        let k = project(&wk, WeightOrientation::InputOutput, 1)?;
        let v = project(&wv, WeightOrientation::OutputInput, 1)?;
        let next = history.append(&mut op, &k, &v)?;
        let context = next.attention(&mut op, &q, Some(&mask))?;
        let merged = op.transpose(&context, &[0, 2, 1, 3])?;
        let merged = op.reshape_to(&merged, &[0, 0, 4])?;
        let y = linear(&mut op, &merged, &wq, None, WeightOrientation::InputOutput)?;
        x = op.add(&x, &y)?;
        layers.push((next, context, q));
    }
    let logits = linear(&mut op, &x, &wq, None, WeightOrientation::OutputInput)?;
    if read_back {
        // Query C depends on the first read of A via B. A single row
        // kernel cannot consume that query while also producing its input.
        let extra = layers[0].0.attention(&mut op, &layers[2].2, None)?;
        g.output("extra", &extra)?;
    }
    g.kv_state_output("b_out", &layers[1].0)?;
    g.output("logits", &logits)?;
    g.kv_state_output("c_out", &layers[2].0)?;
    g.output("tap", &layers[0].1)?;
    g.kv_state_output("a_out", &layers[0].0)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes_with_weights(
        &bytes,
        ".",
        &Default::default(),
    )?)
}

fn open(ab: KvOwner, c: KvOwner) -> anyhow::Result<InvocationSession> {
    let (g, weights) = reload(false)?;
    Ok(InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("b", ab.clone()), ("c", c), ("a", ab)],
    )?)
}

#[test]
fn dispatch_order_and_last_use_follow_tensor_edges() -> anyhow::Result<()> {
    let (mut g, _) = reload(false)?;
    let roots = g.inputs()[..3]
        .iter()
        .map(|&input| NativeKvInput {
            input,
            capacity: 8.try_into().unwrap(),
        })
        .collect::<Vec<_>>();
    let graph = NativeStateGraph::new(g.clone(), &roots).map_err(anyhow::Error::msg)?;
    let part = graph
        .partition_kv_rows()
        .expect("three dependent histories");
    assert_eq!(part.waves.len(), 3);
    let mut nodes = part.consumers.as_ref().unwrap().graph.num_nodes();
    for (index, wave) in part.waves.iter().enumerate() {
        assert_eq!(wave.regions, index..index + 1);
        let (region, wire) = &part.regions[index];
        assert_eq!(wire.history, roots[2 - index].input);
        let stage = &wave.projections.as_ref().unwrap().graph;
        nodes += stage.num_nodes() + region.nodes().len();
        for (_, id) in &wire.projections {
            assert!(wave.release.contains(id));
        }
        assert!(!wave.release.contains(&part.regions[0].1.contexts[0]));
    }
    assert_eq!(nodes, g.num_nodes());
    // The intermediate hidden input is also the next residual connection.
    let second = &part.waves[1].projections.as_ref().unwrap().graph;
    let third = &part.waves[2].projections.as_ref().unwrap().graph;
    let skip = second
        .outputs()
        .iter()
        .find(|id| third.inputs().contains(id))
        .unwrap();
    assert!(!part.waves[1].release.contains(skip));
    assert!(part.waves[2].release.contains(skip));
    assert!(
        part.waves[2]
            .release
            .contains(&part.regions[1].1.contexts[0])
    );

    // Stale inferred shapes cannot stand in for the real permutation.
    let tap = part.regions[0].1.contexts[0];
    let transpose = g.consumers(tap)[0];
    g.node_mut(transpose)
        .attributes_mut()
        .insert("perm".into(), nxrt_ir::Attribute::Ints(vec![0, 1, 2, 3]));
    assert!(NativeStateGraph::new(g, &roots).is_err());
    Ok(())
}

#[test]
fn grouping_readers_can_introduce_a_cycle_in_an_acyclic_graph() -> anyhow::Result<()> {
    let (g, weights) = reload(true)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(pool(8)?));
    let mut session = InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("a", owner.clone()), ("b", owner.clone()), ("c", owner)],
    )?;
    assert!(session.row_provider().is_none());
    let x = Tensor::from_f32(&[1, 1, 3], &[1., 2., 3.])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 1], &[1])?;
    let [a, b, c] = [
        session.empty("a")?,
        session.empty("b")?,
        session.empty("c")?,
    ];
    let result = session.invoke(
        &[("hidden", &x), ("visible", &mask)],
        &[("a", &a), ("b", &b), ("c", &c)],
    )?;
    assert_eq!(
        result.tensor("tap")?.to_vec_f32(),
        result.tensor("extra")?.to_vec_f32()
    );
    Ok(())
}

#[test]
fn dependent_rows_and_chunks_match_dense_across_calls() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(16)?));
    let dense = KvOwner::dense(8.try_into()?);
    let mut direct = open(owner.clone(), owner)?;
    let mut control = open(dense.clone(), dense)?;
    assert!(direct.row_provider().is_some());
    let initial = |s: &InvocationSession| -> anyhow::Result<_> {
        Ok([s.empty("a")?, s.empty("b")?, s.empty("c")?])
    };
    let mut past = initial(&direct)?;
    let mut oracle = initial(&control)?;
    for (step, t) in [1, 1, 2, 1].into_iter().enumerate() {
        let length = past[0].history()?.length + t;
        let x = Tensor::from_f32(&[1, t, 3], &[step as f32, 2., 3., -1., 1., 4.][..t * 3])?;
        // Single rows revisit the preceding position, including the last
        // element of the tensor chunk. Select one key for exact comparisons.
        let visible = length.saturating_sub(if t == 1 { 2 } else { 1 });
        let mask = Tensor::from_raw(
            DataType::Bool,
            vec![1, 1, t, length],
            &(0..t * length)
                .map(|i| u8::from(i % length == visible))
                .collect::<Vec<_>>(),
        )?;
        let run = |s: &mut InvocationSession, [a, b, c]: &[StateValue; 3]| -> anyhow::Result<_> {
            Ok(s.invoke(
                &[("visible", &mask), ("hidden", &x)],
                &[("c", c), ("a", a), ("b", b)],
            )?)
        };
        let (i, e, a) = counts.calls();
        let actual = run(&mut direct, &past)?;
        assert_eq!(
            counts.calls(),
            if t == 1 {
                (i, e, a + 3)
            } else {
                (i + 3, e + 3, a)
            }
        );
        let expected = run(&mut control, &oracle)?;
        for name in ["logits", "tap"] {
            let y = actual.tensor(name)?;
            let want = expected.tensor(name)?;
            assert_eq!(y.shape, want.shape);
            assert_eq!(y.to_vec_f32(), want.to_vec_f32());
        }
        for (index, name) in ["a_out", "b_out", "c_out"].into_iter().enumerate() {
            past[index] = actual.state(name)?.clone();
            oracle[index] = expected.state(name)?.clone();
            assert_eq!(past[index].history()?.length, length);
            for (x, v) in past[index].export()?.iter().zip(oracle[index].export()?) {
                assert_eq!(x.to_vec_f32(), v.to_vec_f32());
            }
        }
    }
    Ok(())
}

#[test]
fn last_store_failure_releases_all_private_layers_without_retry() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let first = pool(8)?;
    let last = one_page()?;
    let session = open(
        KvOwner::with_store(8.try_into()?, counts.observe(first.clone())),
        KvOwner::with_store(8.try_into()?, counts.observe(last.clone())),
    )?;
    assert!(session.row_provider().is_some());
    let head = StateSlots::start(&[
        ("a", session.empty("a")?),
        ("c", session.empty("c")?),
        ("b", session.empty("b")?),
    ])?;
    let mut bound = session.bind_slots(&[("c", "c_out"), ("a", "a_out"), ("b", "b_out")].map(
        |(name, out)| SlotBinding {
            slot: name,
            input: name,
            successor: Some(out),
        },
    ))?;
    let x = Tensor::from_f32(&[1, 1, 3], &[1., 2., 3.])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 1], &[1])?;
    let base = bound
        .run(
            head.reserve(&head.version()?)?,
            &[("hidden", &x), ("visible", &mask)],
        )?
        .state;
    let live = (first.live_page_counts()?, last.live_page_counts()?);
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 2], &[0, 1])?;
    let ticket = head.reserve(base.version())?;
    let receipt = ticket.receipt();
    let err = bound
        .stage(ticket, &[("hidden", &x), ("visible", &mask)])
        .err()
        .expect("last store has no spare private page");
    assert!(err.to_string().contains("paged KV"), "{err}");
    assert_eq!(counts.calls(), (3, 0, 6));
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(head.version()?, *base.version());
    assert_eq!((first.live_page_counts()?, last.live_page_counts()?), live);
    assert!(!bound.session().has_tensor_projection());
    for name in ["a", "b", "c"] {
        assert_eq!(base.get().get(name)?.history()?.length, 1);
    }
    Ok(())
}
