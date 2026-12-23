//! The existing causal paged GQA is equivalent to a full read only for the
//! single new row, no window, equal key/value widths and default scale.
use nxrt_engine::native_decode::{PagedGqaConfig, paged_gqa_decode_step};
use nxrt_ir::DataType;
use nxrt_kv::{KvCacheOps, KvDType, LayerKv, PageTensorConfig, PagedKvCache};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits},
    state::{KvSpec, StateEncoding},
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor, state::StateSession};
use std::{num::NonZeroUsize, sync::Arc};

fn standard_decomposition() -> anyhow::Result<StateSession> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let p = g.symbol("prefix")?;
    let two = NonZeroUsize::new(2).unwrap();
    let past = g.kv_input(
        "kv",
        0,
        KvSpec {
            batch: 1.into(),
            heads: NonZeroUsize::MIN,
            key_width: two,
            value_width: two,
            capacity: NonZeroUsize::new(16).unwrap(),
        },
        p,
    )?;
    let mut input = |name, h: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), h.into(), 1.into(), 2.into()],
        )
    };
    let q = input("q", 2)?;
    let k = input("k", 1)?;
    let v = input("v", 1)?;
    let next = g.ops().kv_append(&past, &k, &v)?;
    let y = g.ops().kv_attention(&q, &next, None)?;
    g.output("context", &y)?;
    g.kv_output(&past, &next)?;
    let (graph, _) = g
        .finish_component_with_encoding(StateEncoding::ExperimentalV1)?
        .into_parts();
    Ok(InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_state_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))?)
}

#[test]
fn staged_page_forks_match_typed_kv_before_at_and_after_a_boundary() -> anyhow::Result<()> {
    let mut oracle = standard_decomposition()?;
    let cfg = PagedGqaConfig {
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 2,
        scale: std::f32::consts::FRAC_1_SQRT_2,
        softcap: None,
        local_window: 0,
    };
    let q = [0.75, -1.25, 0.25, 0.5];
    let query = Tensor::from_f32(&[1, 2, 1, 2], &q)?;
    for p in [3, 4, 5] {
        let mut cache = PagedKvCache::new_with_tensor_config(
            PageTensorConfig {
                num_layers: 1,
                num_kv_heads: 1,
                head_dim: 2,
                page_size: 4,
                dtype: KvDType::F32,
            },
            12,
        );
        let root = cache.create_sequence();
        for i in 0..p {
            let x = i as f32 / 4.;
            cache.append_token_kv(
                root,
                &[LayerKv {
                    key: &[x, 1. - x],
                    value: &[x + 1., -x],
                }],
            )?;
        }
        let saved = cache.materialize_sequence(root)?;
        let key = Tensor::from_f32(&[1, 1, p, 2], &saved.layers[0].key)?;
        let value = Tensor::from_f32(&[1, 1, p, 2], &saved.layers[0].value)?;
        let pages = cache.page_table.get_sequence(root).unwrap().to_vec();
        let a = cache.fork(root, p)?;
        let b = cache.fork(root, p)?;
        for (branch, x) in [(a, 1.5), (b, -0.5)] {
            assert_eq!(cache.page_table.get_sequence(branch).unwrap(), pages);
            let k = [x, -x];
            let v = [x + 2., x - 3.];
            let dk = Tensor::from_f32(&[1, 1, 1, 2], &k)?;
            let dv = Tensor::from_f32(&[1, 1, 1, 2], &v)?;
            let expected = oracle.run(&[
                ("past_key_values.0.key", &key),
                ("past_key_values.0.value", &value),
                ("q", &query),
                ("k", &dk),
                ("v", &dv),
            ])?;
            let mut out = [0.; 4];
            paged_gqa_decode_step(&mut cache, branch, &cfg, &q, &k, &v, 1, p, &mut out)?;
            for (actual, want) in out.iter().zip(expected[0].to_vec_f32()) {
                assert!((actual - want).abs() < 2e-5, "P={p}: {actual} vs {want}");
            }
            let result = cache.materialize_sequence(branch)?;
            assert_eq!(result.layers[0].key, expected[1].to_vec_f32());
            assert_eq!(result.layers[0].value, expected[2].to_vec_f32());
            let ids = cache.page_table.get_sequence(branch).unwrap();
            assert_eq!(&ids[..p / 4], &pages[..p / 4]);
            if p % 4 != 0 {
                assert_ne!(ids[p / 4], pages[p / 4]);
            }
        }
        // Fail after staging A. Both the retained parent and B survive.
        cache.remove(a)?;
        assert_eq!(cache.len(b)?, p + 1);
        assert_eq!(cache.page_table.get_sequence(root).unwrap(), pages);
        let parent = cache.materialize_sequence(root)?;
        assert_eq!(parent.layers[0].key, saved.layers[0].key);
        assert_eq!(parent.layers[0].value, saved.layers[0].value);
        cache.remove(root)?;
        let remaining = cache.materialize_sequence(b)?;
        assert_eq!(&remaining.layers[0].key[2 * p..], &[-0.5, 0.5]);
        cache.remove(b)?;
    }
    Ok(())
}
