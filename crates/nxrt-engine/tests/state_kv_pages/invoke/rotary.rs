//! Indexed, partial rotations have an independent table and explicit positions.
use super::*;
use nxrt_ir::{Attribute, TensorData};
use nxrt_mobius::builder::Value;

fn indexed(adjacent: bool) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 128,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let t = g.symbol("time")?;
    let dims = vec![1.into(), 1.into(), t, 6.into()];
    let q = g.input("q", DataType::Float32, dims.clone())?;
    let k = g.input("k", DataType::Float32, dims.clone())?;
    let v = g.input("v", DataType::Float32, dims)?;
    let pos = g.input("positions", DataType::Int64, vec![1.into(), t])?;
    let mut op = g.ops();
    let table = |data: [f32; 4]| {
        TensorData::from_raw(
            DataType::Float32,
            vec![2, 2],
            data.into_iter().flat_map(f32::to_le_bytes).collect(),
        )
    };
    let cos = op.constant(&table([1., 1., 0., 0.]))?;
    let sin = op.constant(&table([0., 0., 1., 1.]))?;
    let mut rotate = |x: &Value| {
        op.onnx(
            "RotaryEmbedding",
            &[x.into(), (&cos).into(), (&sin).into(), (&pos).into()],
            &[
                ("rotary_embedding_dim", Attribute::Int(4)),
                ("interleaved", Attribute::Int(i64::from(adjacent))),
            ],
        )
    };
    let q = rotate(&q)?;
    let k = rotate(&k)?;
    let next = history.append(&mut op, &k, &v)?;
    let context = next.attention(&mut op, &q, None)?;
    g.kv_state_output("next", &next)?;
    g.output("context", &context)?;
    Ok(g.finish()?)
}

#[test]
fn position_is_independent_of_history_and_invalid_lookup_cannot_append() -> anyhow::Result<()> {
    for (adjacent, rotated) in [
        (true, [-2., 1., -4., 3., 5., 6.]),
        (false, [-3., -4., 1., 2., 5., 6.]),
    ] {
        let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
            2,
            KvDType::F32,
            vec![nxrt_kv::LayerTensorConfig::with_widths(1, 6, 6)],
            8,
        ))?;
        let counts = Arc::new(StoreCounts::default());
        let owner = KvOwner::with_store(8.try_into()?, counts.observe(store.clone()));
        let mut s = session(indexed(adjacent)?, cpu()?, &owner)?;
        assert!(s.row_provider().is_some());
        let input = [1., 2., 3., 4., 5., 6.];
        let k = Tensor::from_f32(&[1, 1, 1, 6], &input)?;
        let v = Tensor::from_f32(&[1, 1, 1, 6], &[6., 5., 4., 3., 2., 1.])?;
        let run =
            |s: &mut InvocationSession, past: &StateValue, pos: &Tensor| -> anyhow::Result<_> {
                Ok(s.invoke(
                    &[("q", &k), ("k", &k), ("v", &v), ("positions", pos)],
                    &[("kv_tensor_0", past)],
                )?)
            };
        let empty = s.empty("kv_tensor_0")?;
        let first = run(&mut s, &empty, &Tensor::from_i64(&[1, 1], &[1])?)?;
        let past = first.state("next")?;
        assert_eq!(counts.calls(), (1, 0, 1));
        let before = store.live_page_counts()?;
        let err = run(&mut s, past, &Tensor::from_i64(&[1, 1], &[2])?)
            .err()
            .unwrap();
        assert!(format!("{err:#}").contains("position 2"), "{err:#}");
        assert!(run(&mut s, past, &Tensor::from_i64(&[1, 1, 1], &[0])?).is_err());
        assert_eq!(counts.calls(), (1, 0, 1));
        assert_eq!(store.live_page_counts()?, before);
        let second = run(&mut s, past, &Tensor::from_i64(&[1, 1], &[0])?)?;
        assert_eq!(counts.calls(), (1, 0, 2));
        assert!(!s.has_tensor_projection());
        let [keys, values] = second.state("next")?.export()?;
        assert_eq!(keys.to_vec_f32(), [rotated, input].concat());
        assert_eq!(values.to_vec_f32(), v.to_vec_f32().repeat(2));
        assert_eq!(past.export()?[0].to_vec_f32(), rotated);
    }
    Ok(())
}

#[test]
fn reject_zero_heads_before_building_phase_nodes() -> anyhow::Result<()> {
    use nxrt_mobius::models::dense::{Rotary, RotaryLayout};
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 0,
        max_inline_bytes: 0,
    });
    let q = g.input("q", DataType::Float32, vec![1.into(), 1.into(), 2.into()])?;
    let pos = g.input("positions", DataType::Int64, vec![1.into(), 1.into()])?;
    let rope = Rotary::new(2, 10000., 1., RotaryLayout::SplitHalves, None, 1.)?;
    for (a, b) in [(0, 1), (1, 0)] {
        let err = rope
            .rotate_pair(&mut g.ops(), &pos, (&q, a), (&q, b))
            .err()
            .unwrap();
        assert!(err.to_string().contains("rotary head count"), "{err}");
    }
    Ok(())
}

fn phase_graph(computed: bool) -> anyhow::Result<Graph> {
    use nxrt_mobius::models::dense::{Rotary, RotaryLayout};
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 20,
        max_inline_bytes: 512,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let t = g.symbol("time")?;
    let dims = vec![1.into(), 1.into(), t, 6.into()];
    let k = g.input("k", DataType::Float32, dims.clone())?;
    let v = g.input("v", DataType::Float32, dims)?;
    let k = if computed {
        let pos = g.input("positions", DataType::Int64, vec![1.into(), t])?;
        let rope = Rotary::new(4, 10000., 2., RotaryLayout::AdjacentPairs, None, 0.5)?;
        rope.rotate_pair(&mut g.ops(), &pos, (&k, 1), (&k, 1))?.1
    } else {
        let dims = vec![1.into(), t, 2.into()];
        let cos = g.input("cos", DataType::Float32, dims.clone())?;
        let sin = g.input("sin", DataType::Float32, dims)?;
        g.ops().onnx(
            "RotaryEmbedding",
            &[(&k).into(), (&cos).into(), (&sin).into()],
            &[("rotary_embedding_dim", Attribute::Int(4))],
        )?
    };
    let next = history.append(&mut g.ops(), &k, &v)?;
    g.kv_state_output("next", &next)?;
    Ok(g.finish()?)
}

#[test]
fn indexed_rotation_needs_immutable_tables_for_interior_cuts() -> anyhow::Result<()> {
    use nxrt_ir::state::{NativeKvInput, NativeStateGraph};

    // A public table can supply the first key from an arbitrary later
    // row. Equal dimensions do not give the table a prefix contract.
    for index in [1, 2] {
        let mut graph = indexed(false)?;
        let table = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "RotaryEmbedding")
            .unwrap()
            .inputs()[index]
            .unwrap();
        graph.remove_initializer(table).unwrap();
        graph.add_input(table);
        let input = NativeKvInput {
            input: graph.inputs()[0],
            capacity: 8.try_into()?,
        };
        let admitted = NativeStateGraph::new(graph, &[input]).map_err(anyhow::Error::msg)?;
        assert!(
            admitted
                .plan()
                .kv()
                .unwrap()
                .prefix_appends()
                .next()
                .is_none()
        );
    }
    Ok(())
}

#[test]
fn rotary_prefix_matches_short_execution_and_checks_every_phase_feed() -> anyhow::Result<()> {
    use nxrt_session::state::{SlotBinding, StateSlots};
    let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(1, 6, 6)],
        16,
    ))?;
    for (graph, phases) in [
        (indexed(true)?, "indexed"),
        (indexed(false)?, "indexed"),
        (phase_graph(true)?, "computed"),
        (phase_graph(false)?, "public"),
    ] {
        let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
        let mut writer = session(graph, cpu()?, &owner)?.bind_slots(&[SlotBinding {
            slot: "rows",
            input: "kv_tensor_0",
            successor: Some("next"),
        }])?;
        let root = StateSlots::start(&[("rows", writer.session().empty("kv_tensor_0")?)])?.pin()?;
        let data = (1..=24).map(|i| i as f32).collect::<Vec<_>>();
        let rows = |n| Tensor::from_f32(&[1, 1, n, 6], &data[..6 * n]);
        let pos = |n| Tensor::from_i64(&[1, n], &[1, 0, 1, 1][..n]);
        let cos = |n| Tensor::from_f32(&[1, n, 2], &[0., 0., 1., 1., 0., 0., 0., 0.][..2 * n]);
        let sin = |n| Tensor::from_f32(&[1, n, 2], &[1., 1., 0., 0., 1., 1., 1., 1.][..2 * n]);
        let feeds = |n, phase_n| -> anyhow::Result<Vec<(&'static str, Tensor)>> {
            let mut feeds = vec![("k", rows(n)?), ("v", rows(n)?)];
            if phases == "indexed" {
                feeds.push(("q", rows(n)?));
            }
            if phases == "public" {
                feeds.extend([("cos", cos(n)?), ("sin", sin(phase_n)?)]);
            } else {
                feeds.push(("positions", pos(phase_n)?));
            }
            Ok(feeds)
        };
        fn borrow<'a>(xs: &'a [(&'static str, Tensor)]) -> Vec<(&'static str, &'a Tensor)> {
            xs.iter().map(|(k, v)| (*k, v)).collect()
        }
        let head = root.fork();
        let base = head.version()?;
        let err = writer
            .stage_append_chunk(head.reserve(&base)?, borrow(&feeds(4, 1)?).as_slice())
            .err()
            .unwrap();
        assert!(err.to_string().contains("synchronized"), "{err}");
        assert_eq!(head.version()?, base);
        assert_eq!(store.live_page_counts()?, (0, 0));
        for accepted in 1..=4usize {
            let head = root.fork();
            let reference = root.fork();
            let candidate = writer.stage_append_chunk(
                head.reserve(&head.version()?)?,
                borrow(&feeds(4, 4)?).as_slice(),
            )?;
            let chosen = candidate.publish(accepted.try_into()?)?;
            let short = writer.run(
                reference.reserve(&reference.version()?)?,
                borrow(&feeds(accepted, accepted)?).as_slice(),
            )?;
            for (a, b) in chosen
                .get()
                .get("rows")?
                .export()?
                .iter()
                .zip(short.state.get().get("rows")?.export()?)
            {
                assert_eq!(a.shape, b.shape);
                assert_eq!(a.as_bytes(), b.as_bytes(), "{phases} at {accepted}");
            }
        }
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn a_phase_mixing_future_rows_only_disables_interior_cuts() -> anyhow::Result<()> {
    use nxrt_session::state::{SlotBinding, StateSlots};
    let mut graph = phase_graph(true)?;
    let node = graph
        .nodes()
        .values()
        .find(|node| node.op_type == "Sin")
        .unwrap()
        .id();
    graph.node_mut(node).set_op_type("Softmax");
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(1));
    let mut writer =
        session(graph, cpu()?, &KvOwner::dense(8.try_into()?))?.bind_slots(&[SlotBinding {
            slot: "rows",
            input: "kv_tensor_0",
            successor: Some("next"),
        }])?;
    let head = StateSlots::start(&[("rows", writer.session().empty("kv_tensor_0")?)])?;
    let initial = head.pin()?;
    let run = |writer: &mut nxrt_session::state::BoundInvocation, last| -> anyhow::Result<_> {
        let branch = initial.fork();
        let base = branch.version()?;
        let keys = Tensor::from_f32(&[1, 1, 2, 6], &[1.; 12])?;
        let pos = Tensor::from_i64(&[1, 2], &[0, last])?;
        let feeds = [("k", &keys), ("v", &keys), ("positions", &pos)];
        let err = writer
            .stage_append_chunk(branch.reserve(&base)?, &feeds)
            .err()
            .unwrap();
        assert!(err.to_string().contains("row-local"), "{err}");
        let whole = writer.run(branch.reserve(&base)?, &feeds)?;
        Ok(whole.state.get().get("rows")?.export()?[0].to_vec_f32()[0])
    };
    // Changing just the last position alters the first rotated key.
    assert_ne!(run(&mut writer, 0)?, run(&mut writer, 4)?);
    Ok(())
}
