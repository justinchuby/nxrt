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
