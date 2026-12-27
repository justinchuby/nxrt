//! A full fixed bank is a version, not a mutable session buffer.
use super::*;
use nxrt_ir::state::IndexedMode;
use nxrt_metadata::StateAliasing;

fn bank(mode: Option<IndexedMode>, owner: KvOwner, tap: bool) -> anyhow::Result<InvocationSession> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 16,
        max_inline_bytes: 256,
    });
    let spec = KvSpec {
        batch: 1.into(),
        heads: 2.try_into()?,
        key_width: 1.try_into()?,
        value_width: 2.try_into()?,
        capacity: 8.try_into()?,
    };
    let storage = match mode {
        Some(IndexedMode::Circular) => spec.circular_slots(),
        _ => spec.into(),
    };
    let past = g.indexed_kv_input("history", 0, storage, StateAliasing::Forbidden)?;
    let t = g.symbol("rows")?;
    let k = g.input(
        "k",
        DataType::Float32,
        vec![1.into(), 2.into(), t, 1.into()],
    )?;
    let v = g.input(
        "v",
        DataType::Float32,
        vec![1.into(), 2.into(), t, 2.into()],
    )?;
    let shape = if mode.is_some() {
        vec![1.into()]
    } else {
        vec![1.into(), t]
    };
    let slots = g.input("slots", DataType::Int64, shape)?;
    let next = if mode.is_some() {
        g.ops().kv_indexed_update(&past, &k, &v, &slots)?
    } else {
        g.ops().kv_indexed_update_positions(&past, &k, &v, &slots)?
    };
    g.kv_output(&past, &next)?;
    let graph = g.finish_component()?.into_parts().0;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
    let mut graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let present: [_; 2] = graph.outputs().try_into().unwrap();
    let binding = TensorKvBinding {
        input: "bank",
        past: graph.inputs()[..2].try_into().unwrap(),
        present: Some(("next", present)),
        owner,
    };
    graph.set_outputs(vec![present[1], present[0]]);
    if tap {
        let id = graph.create_named_value("tap", DataType::Float32, static_shape([1, 2, 8, 1]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(present[0])],
            vec![id],
        ));
        graph.add_output(id);
    }
    open(graph, binding)
}

fn pages(n: usize) -> anyhow::Result<(PagedKvStore, KvOwner)> {
    let pool = limited_pool(n, nxrt_kv::LayerTensorConfig::with_widths(2, 1, 2))?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(pool.clone()));
    Ok((pool, owner))
}

fn data(count: usize, start: usize) -> anyhow::Result<[Tensor; 2]> {
    let lane = |width| {
        let values = (start..start + 2 * count * width)
            .map(|n| n as f32)
            .collect::<Vec<_>>();
        Tensor::from_f32(&[1, 2, count, width], &values)
    };
    Ok([lane(1)?, lane(2)?])
}

#[test]
fn guarded_writes_match_dense_and_detach_each_page_once() -> anyhow::Result<()> {
    for (mode, slots, detached) in [
        (None, Tensor::from_i64(&[1, 2], &[-1, 6])?, 1),
        (Some(IndexedMode::Linear), Tensor::from_i64(&[1], &[3])?, 2),
        (
            Some(IndexedMode::Circular),
            Tensor::from_i64(&[1], &[i64::MAX])?,
            2,
        ),
    ] {
        let (pool, owner) = pages(4 + detached)?;
        let mut paged = bank(mode, owner, false)?;
        let mut dense = bank(mode, KvOwner::dense(8.try_into()?), false)?;
        assert!(!paged.has_tensor_projection());
        assert!(dense.has_tensor_projection());
        let old = paged.initial("bank", data(8, 0)?)?;
        let reference = dense.initial("bank", data(8, 0)?)?;
        let [k, v] = data(2, 100)?;
        let inputs = [("k", &k), ("v", &v), ("slots", &slots)];
        let actual = paged.invoke(&inputs, &[("bank", &old)])?;
        let expected = dense.invoke(&inputs, &[("bank", &reference)])?;
        assert_eq!(pool.live_page_counts()?, (4 + detached, 4 - detached));
        for (a, b) in [
            (actual.state("next")?, expected.state("next")?),
            (&old, &reference),
        ] {
            for (got, want) in a.export()?.into_iter().zip(b.export()?) {
                assert_eq!(got.shape, want.shape);
                assert_eq!(got.to_vec_f32(), want.to_vec_f32());
            }
        }
        drop((paged, old));
        assert_eq!(pool.live_page_counts()?, (4, 0));
        drop(actual);
        assert_eq!(pool.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn fixed_branch_releases_partial_writes_and_cancelled_candidates() -> anyhow::Result<()> {
    // The parent fills four pages. Only one page can detach at a time.
    let (pool, owner) = pages(5)?;
    let s = bank(None, owner, false)?;
    let original = s.initial("bank", data(8, 0)?)?;
    let root = StateSlots::start(&[("history", original)])?;
    let pin = root.pin()?;
    let branch = pin.fork();
    let version = branch.version()?;
    let mut bound = s.bind_slots(&[SlotBinding {
        slot: "history",
        input: "bank",
        successor: Some("next"),
    }])?;
    let [k, v] = data(2, 100)?;
    let mut stage = |indices: &[i64]| -> anyhow::Result<_> {
        let slots = Tensor::from_i64(&[1, 2], indices)?;
        Ok(bound.stage(
            branch.reserve(&version)?,
            &[("k", &k), ("v", &v), ("slots", &slots)],
        )?)
    };
    for (slots, reason) in [
        ([-1, 7], "repeats slot"),
        ([2, 8], "outside"),
        ([1, 2], "page"),
    ] {
        let err = stage(&slots).err().expect("invalid or over-budget write");
        assert!(format!("{err:#}").contains(reason), "{slots:?}: {err:#}");
        assert_eq!(pool.live_page_counts()?, (4, 0));
        assert_eq!(branch.version()?, version);
    }
    drop(stage(&[2, 3])?);
    assert_eq!(pool.live_page_counts()?, (4, 0));
    let slots = Tensor::from_i64(&[1, 2], &[2, 3])?;
    let feeds = [("k", &k), ("v", &v), ("slots", &slots)];
    let ticket = branch.reserve(&version)?;
    let cancel = ticket.cancellation();
    let pending = bound.stage(ticket, &feeds)?;
    assert_eq!(pool.live_page_counts()?, (5, 3));
    cancel.cancel();
    assert!(pending.publish().is_err());
    assert_eq!(pool.live_page_counts()?, (4, 0));
    let next = bound.stage(branch.reserve(&version)?, &feeds)?.publish()?;
    assert_eq!(pool.live_page_counts()?, (5, 3));
    let edited = next.state.get().get("history")?.export()?;
    assert_eq!(&edited[0].to_vec_f32()[..5], &[0., 1., 100., 101., 4.]);
    assert_eq!(root.version()?, *pin.version());
    for (got, want) in pin
        .get()
        .get("history")?
        .export()?
        .into_iter()
        .zip(data(8, 0)?)
    {
        assert_eq!(got.to_vec_f32(), want.to_vec_f32());
    }
    Ok(())
}

#[test]
fn an_observable_scatter_consumer_keeps_tensor_execution() -> anyhow::Result<()> {
    let (_, owner) = pages(8)?;
    let mut s = bank(None, owner, true)?;
    assert!(s.has_tensor_projection());
    let old = s.initial("bank", data(8, 0)?)?;
    let [k, v] = data(1, 100)?;
    let slots = Tensor::from_i64(&[1, 1], &[3])?;
    let out = s.invoke(
        &[("k", &k), ("v", &v), ("slots", &slots)],
        &[("bank", &old)],
    )?;
    assert_eq!(out.tensor("tap")?.to_vec_f32()[3], 100.);
    Ok(())
}

#[test]
fn failure_in_a_second_bank_releases_both_private_versions() -> anyhow::Result<()> {
    let (a, owner_a) = pages(5)?;
    let (b, owner_b) = pages(5)?;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [k, v] = [("k", 1), ("v", 2)].map(|(name, width)| {
        let id = g.create_named_value(name, DataType::Float32, static_shape([1, 2, 2, width]));
        g.add_input(id);
        id
    });
    let mut pair = |input: &'static str, output: &'static str, owner| {
        let start =
            g.create_named_value(format!("start_{input}"), DataType::Int64, static_shape([1]));
        g.add_input(start);
        let [(pk, nk), (pv, nv)] = [("key", 1, k), ("value", 2, v)].map(|(lane, width, step)| {
            let shape = static_shape([1, 2, 8, width]);
            let past =
                g.create_named_value(format!("{input}_{lane}"), DataType::Float32, shape.clone());
            let next = g.create_named_value(format!("{output}_{lane}"), DataType::Float32, shape);
            g.add_input(past);
            g.insert_node(Node::new(
                NodeId(0),
                "TensorScatter",
                vec![Some(past), Some(step), Some(start)],
                vec![next],
            ));
            (past, next)
        });
        (
            TensorKvBinding {
                input,
                past: [pk, pv],
                present: Some((output, [nk, nv])),
                owner,
            },
            [nk, nv],
        )
    };
    let (ba, [ak, av]) = pair("a", "next_a", owner_a);
    let (bb, [bk, bv]) = pair("b", "next_b", owner_b);
    g.set_outputs(vec![bk, av, ak, bv]);
    let s = InvocationSession::from_tensor_kv(
        g,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[ba, bb],
    )?;
    assert!(!s.has_tensor_projection());
    let root = StateSlots::start(&[
        ("a", s.initial("a", data(8, 0)?)?),
        ("b", s.initial("b", data(8, 50)?)?),
    ])?;
    let mut bound = s.bind_slots(&[
        SlotBinding {
            slot: "a",
            input: "a",
            successor: Some("next_a"),
        },
        SlotBinding {
            slot: "b",
            input: "b",
            successor: Some("next_b"),
        },
    ])?;
    let pin = root.pin()?;
    let [k, v] = data(2, 100)?;
    let second = Tensor::from_i64(&[1], &[2])?;
    let mut stage = |start: i64| -> anyhow::Result<_> {
        let first = Tensor::from_i64(&[1], &[start])?;
        Ok(bound.stage(
            root.reserve(pin.version())?,
            &[
                ("k", &k),
                ("v", &v),
                ("start_a", &first),
                ("start_b", &second),
            ],
        )?)
    };
    // Output b fits. Writing a across a page boundary must undo both.
    let err = stage(3).err().expect("second bank needs two pages");
    assert!(format!("{err:#}").contains("page"), "{err:#}");
    assert_eq!(root.version()?, *pin.version());
    for pool in [&a, &b] {
        assert_eq!(pool.live_page_counts()?, (4, 0));
    }
    let next = stage(0)?.publish()?;
    for pool in [&a, &b] {
        assert_eq!(pool.live_page_counts()?, (5, 3));
    }
    let key = |name: &str| -> anyhow::Result<_> {
        Ok(next.state.get().get(name)?.export()?[0].to_vec_f32())
    };
    assert_eq!(&key("a")?[..4], &[100., 101., 2., 3.]);
    assert_eq!(&key("b")?[..4], &[50., 51., 100., 101.]);
    Ok(())
}
