//! One padding row serves every query and head. Float masks carry additive
//! terms after score capping. Verify both against independent scalar scores.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility};

fn graph(dtype: DataType) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), 3.into(), 2.into()],
    )?;
    let mask = g.input("mask", dtype, vec![1.into(), 1.into(), 1.into(), 4.into()])?;
    let options = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            left: Some(2),
            right: None,
        },
        scale: Some(0.25),
        softcap: Some(0.7),
    };
    let capped = past.attention_with_options(&mut g.ops(), &q, options, Some(&mask))?;
    let plain = past.attention(&mut g.ops(), &q, Some(&mask))?;
    g.output("capped", &capped)?;
    g.output("plain", &plain)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn one_padding_row_serves_distinct_readers_without_expansion() -> anyhow::Result<()> {
    for keep in [[1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 0, 0], [0; 4]] {
        compare(DataType::Bool, keep)?;
    }
    Ok(())
}

#[test]
fn compact_additive_bias_survives_tensor_fallback_after_softcap() -> anyhow::Result<()> {
    compare(DataType::Float32, [1; 4])
}

fn compare(dtype: DataType, keep: [u8; 4]) -> anyhow::Result<()> {
    let graph = graph(dtype)?;
    let compact = dtype == DataType::Bool;
    let counts = StoreCounts::chunks();
    let cap = 8.try_into()?;
    let bias = [0.1, -0.3, 0.8, -0.2];
    let mask = if compact {
        Tensor::from_raw(dtype, vec![1, 1, 1, 4], &keep)?
    } else {
        Tensor::from_f32(&[1, 1, 1, 4], &bias)?
    };
    let q = Tensor::from_f32(
        &[1, 2, 3, 2],
        &[1., 0., 1., 0., 1., 0., -1., 0., -1., 0., -1., 0.],
    )?;
    let keys = [-8., 2., 3., 7.];
    for (paged, owner) in [
        (true, KvOwner::with_store(cap, counts.observe(pool(4)?))),
        (false, KvOwner::dense(cap)),
    ] {
        let mut s = session(graph.clone(), cpu()?, &owner)?;
        let history = s.initial(
            "kv_tensor_0",
            [
                Tensor::from_f32(&[1, 1, 4, 2], &keys.map(|k| [k, 0.]).concat())?,
                Tensor::from_f32(&[1, 1, 4, 2], &[0., 1., 1., 1., 2., 1., 3., 1.])?,
            ],
        )?;
        let out = s.invoke(&[("q", &q), ("mask", &mask)], &[("kv_tensor_0", &history)])?;
        assert_eq!(s.has_tensor_projection(), !paged || !compact);
        for name in ["capped", "plain"] {
            let capped = name == "capped";
            let values = out.tensor(name)?.to_vec_f32();
            assert_eq!(values.len(), 12);
            for (i, pair) in values.chunks_exact(2).enumerate() {
                let mut sum = 0.;
                let mut weight = 0.;
                let position = 1 + i % 3;
                for (j, k) in keys.iter().enumerate() {
                    if (compact && keep[j] == 0) || (capped && (j > position || j + 2 < position)) {
                        continue;
                    }
                    let dot = if i < 3 { *k } else { -*k };
                    let score = if capped {
                        0.7 * (dot * 0.25 / 0.7).tanh()
                    } else {
                        dot / 2f32.sqrt()
                    };
                    let w = (score + if compact { 0. } else { bias[j] }).exp();
                    sum += j as f32 * w;
                    weight += w;
                }
                if weight == 0. {
                    assert_eq!(pair, [0., 0.]);
                    continue;
                }
                assert!(
                    (pair[0] - sum / weight).abs() < 2e-5 && (pair[1] - 1.).abs() < 2e-5,
                    "{name} row {i} paged={paged}: {pair:?} vs {}",
                    sum / weight
                );
            }
        }
    }
    assert_eq!(counts.exported_bytes(), if compact { 0 } else { 64 });
    Ok(())
}
