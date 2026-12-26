//! Read an encoder bank, the incoming decoder history and its successor.
//! Each reader must observe its own length, regardless of graph order.
use super::*;
use nxrt_ir::state::{NativeKvInput, NativeStateGraph};
use nxrt_session::state::{SlotBinding, StateSlots, TensorKvBinding};

fn graph() -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let bank = g.kv_state_input("source")?;
    let past = g.kv_state_input("target")?;
    let t = g.symbol("rows")?;
    let shape = vec![1.into(), 1.into(), t, 2.into()];
    let k = g.input("k", DataType::Float32, shape.clone())?;
    let v = g.input("v", DataType::Float32, shape)?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), t, 2.into()],
    )?;
    let visible = g.input(
        "visible",
        DataType::Bool,
        vec![1.into(), 1.into(), t, 3.into()],
    )?;
    let mut op = g.ops();
    let next = past.append(&mut op, &k, &v)?;
    let new = next.attention(&mut op, &q, None)?;
    let cross = bank.attention(&mut op, &q, Some(&visible))?;
    let old = past.attention(&mut op, &q, None)?;
    g.output("cross", &cross)?;
    g.output("old", &old)?;
    g.kv_state_output("next", &next)?;
    g.output("new", &new)?;
    Ok(g.finish()?)
}

fn open(source: KvOwner, target: KvOwner, paired: bool) -> anyhow::Result<InvocationSession> {
    let g = graph()?;
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    if !paired {
        return Ok(InvocationSession::new(
            g,
            weights,
            cpu()?,
            &[("source", source), ("target", target)],
        )?);
    }
    let (a, b, c) = (g.inputs()[0], g.inputs()[1], g.outputs()[2]);
    let flat = NativeStateGraph::new(
        g,
        &[
            NativeKvInput {
                input: a,
                capacity: source.capacity(),
            },
            NativeKvInput {
                input: b,
                capacity: target.capacity(),
            },
        ],
    )
    .and_then(|n| n.lower())
    .map_err(anyhow::Error::msg)?;
    Ok(InvocationSession::from_tensor_kv(
        flat.graph,
        weights,
        cpu()?,
        &[
            TensorKvBinding {
                input: "target",
                past: flat.kv_ports[&b],
                present: Some(("next", flat.kv_ports[&c])),
                owner: target,
            },
            TensorKvBinding {
                input: "source",
                past: flat.kv_ports[&a],
                present: None,
                owner: source,
            },
        ],
    )?)
}

#[test]
fn a_chunk_reads_both_parent_and_successor_with_distinct_mask_rows() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let source = KvOwner::with_store(3.try_into()?, counts.observe(pool(2)?));
    let target = KvOwner::with_store(5.try_into()?, counts.observe(pool(4)?));
    let mut native = open(source.clone(), target.clone(), false)?;
    let mut paired = open(source, target, true)?;
    let bank = native.initial(
        "source",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?,
            Tensor::from_f32(&[1, 1, 3, 2], &[1., 2., 3., 4., 5., 6.])?,
        ],
    )?;
    let prior = native.initial(
        "target",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?,
            Tensor::from_f32(&[1, 1, 1, 2], &[2., 4.])?,
        ],
    )?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 2, 2])?;
    let k = Tensor::zeros(DataType::Float32, vec![1, 1, 2, 2])?;
    let v = Tensor::from_f32(&[1, 1, 2, 2], &[8., 10., 14., 16.])?;
    let masks = Tensor::from_raw(DataType::Bool, vec![1, 1, 2, 3], &[0, 0, 1, 1, 1, 0])?;
    for s in [&mut native, &mut paired] {
        let result = s.invoke(
            &[("q", &q), ("k", &k), ("v", &v), ("visible", &masks)],
            &[("source", &bank), ("target", &prior)],
        )?;
        assert!(!s.has_tensor_projection());
        for (name, expected) in [
            ("cross", [5., 6., 2., 3.]),
            ("old", [2., 4., 2., 4.]),
            ("new", [8., 10., 8., 10.]),
        ] {
            let tensor = result.tensor(name)?;
            assert_eq!(tensor.shape, [1, 2, 2, 2]);
            for (actual, want) in tensor.to_vec_f32().iter().zip(expected.repeat(2)) {
                assert!((actual - want).abs() < 2e-5, "{name}: {actual} vs {want}");
            }
        }
    }
    assert_eq!(counts.calls(), (2, 0, 2));
    assert_eq!(counts.reads(), 4);
    Ok(())
}

#[test]
fn immutable_bank_survives_a_private_append_and_rollback() -> anyhow::Result<()> {
    // The source is at capacity and occupies every available page.
    let pool_source = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(1, 2, 3)],
        2,
    ))?;
    let counts = Arc::new(StoreCounts::default());
    let source = KvOwner::with_store(3.try_into()?, counts.observe(pool_source.clone()));
    let target = KvOwner::with_store(6.try_into()?, counts.observe(pool(8)?));
    let native = open(source.clone(), target.clone(), false)?;
    let paired = open(source, target, true)?;
    let bank = native.initial(
        "source",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?,
            Tensor::from_f32(&[1, 1, 3, 3], &[1., 2., 3., 99., 99., 99., 3., 4., 5.])?,
        ],
    )?;
    let prior = native.initial(
        "target",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?,
            Tensor::from_f32(&[1, 1, 1, 2], &[2., 4.])?,
        ],
    )?;
    let head = StateSlots::start(&[("encoder", bank), ("decoder", prior)])?;
    let base = head.pin()?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let k = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    let v = Tensor::from_f32(&k.shape, &[6., 10.])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 3], &[1, 0, 1])?;
    let hidden = Tensor::zeros(DataType::Bool, mask.shape.clone())?;
    for session in [native, paired] {
        assert!(session.row_provider().is_some());
        let mut bound = session.bind_slots(&[
            SlotBinding {
                slot: "encoder",
                input: "source",
                successor: None,
            },
            SlotBinding {
                slot: "decoder",
                input: "target",
                successor: Some("next"),
            },
        ])?;
        let branch = base.fork();
        let version = branch.version()?;
        let mut run = |m: &Tensor| -> anyhow::Result<_> {
            Ok(bound.stage(
                branch.reserve(&version)?,
                &[("q", &q), ("k", &k), ("v", &v), ("visible", m)],
            )?)
        };
        let (i, e, a) = counts.calls();
        let reads = counts.reads();
        assert!(run(&hidden).is_err());
        assert_eq!(counts.calls(), (i, e, a));
        assert_eq!(counts.reads(), reads);
        let pending = run(&mask)?;
        let outputs = pending.inspect()?;
        assert_eq!(outputs["old"].to_vec_f32(), [2., 4., 2., 4.]);
        assert_eq!(outputs["new"].to_vec_f32(), [4., 7., 4., 7.]);
        assert_eq!(outputs["cross"].to_vec_f32(), [2., 3., 4., 2., 3., 4.]);
        drop(pending);
        assert_eq!(branch.version()?, version);
        assert_eq!(counts.calls(), (i, e, a + 1));
        assert_eq!(counts.reads(), reads + 2);
        let committed = run(&mask)?.publish()?;
        assert_eq!(committed.state.get().get("decoder")?.history()?.length, 2);
        assert_eq!(committed.state.get().get("encoder")?.history()?.length, 3);
        assert_eq!(counts.calls(), (i, e, a + 2));
        assert_eq!(counts.reads(), reads + 4);
        assert_eq!(pool_source.live_page_counts()?, (2, 0));
        assert!(!bound.session().has_tensor_projection());
    }
    assert_eq!(base.get().get("decoder")?.history()?.length, 1);
    Ok(())
}

#[test]
fn sibling_appends_share_only_the_immutable_prefix() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 6,
        max_inline_bytes: 0,
    });
    let root = g.kv_state_input("kv_tensor_0")?;
    let [k, x, y, q] = ["k", "x", "y", "q"].map(|name| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), 1.into(), 1.into(), 2.into()],
        )
        .unwrap()
    });
    let mut op = g.ops();
    let left = root.append(&mut op, &k, &x)?;
    let right = root.append(&mut op, &k, &y)?;
    let r = right.attention(&mut op, &q, None)?;
    let l = left.attention(&mut op, &q, None)?;
    g.kv_state_output("left", &left)?;
    g.output("r", &r)?;
    g.output("l", &l)?;
    g.kv_state_output("right", &right)?;
    let counts = Arc::new(StoreCounts::default());
    let store = pool(3)?;
    let owner = KvOwner::with_store(2.try_into()?, counts.observe(store.clone()));
    let mut s = session(g.finish()?, cpu()?, &owner)?;
    assert!(s.row_provider().is_some());
    let row = |v| Tensor::from_f32(&[1, 1, 1, 2], &[v, v]);
    let parent = s.initial("kv_tensor_0", [row(0.)?, row(2.)?])?;
    let result = s.invoke(
        &[
            ("q", &row(0.)?),
            ("k", &row(1.)?),
            ("x", &row(4.)?),
            ("y", &row(8.)?),
        ],
        &[("kv_tensor_0", &parent)],
    )?;
    assert_eq!(counts.calls(), (1, 0, 2));
    assert_eq!(result.tensor("r")?.to_vec_f32(), [5., 5.]);
    assert_eq!(result.tensor("l")?.to_vec_f32(), [3., 3.]);
    assert_eq!(
        result.state("right")?.export()?[1].to_vec_f32(),
        [2., 2., 8., 8.]
    );
    assert_eq!(
        result.state("left")?.export()?[1].to_vec_f32(),
        [2., 2., 4., 4.]
    );
    assert_eq!(parent.export()?[1].to_vec_f32(), [2., 2.]);
    drop(result);
    assert_eq!(store.live_page_counts()?, (1, 0));
    Ok(())
}
