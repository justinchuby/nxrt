//! External lengths belong to the reader, not the stored version.
use super::*;
use nxrt_ir::state::KvScoreMode;
use nxrt_mobius::builder::KvAttentionInputs;

fn model(batch: usize, scores: bool) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![batch.into(), 1.into(), 2.into(), 2.into()],
    )?;
    let valid = g.input("valid", DataType::Int64, vec![batch.into()])?;
    let keep = g.input("keep", DataType::Bool, vec![4.into()])?;
    let plain = KvAttentionInputs {
        mask: None,
        valid_lengths: Some(&valid),
    };
    let masked = KvAttentionInputs {
        mask: Some(&keep),
        ..plain
    };
    let options = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            left: Some(1),
            right: None,
        },
        ..Default::default()
    };
    let mean = past.attention(&mut g.ops(), &q, plain)?;
    g.output("mean", &mean)?;
    if scores {
        let [y, p] = past.attention_with_scores(
            &mut g.ops(),
            &q,
            options,
            masked,
            KvScoreMode::Probabilities,
        )?;
        g.output("local", &y)?;
        g.output("p", &p)?;
    } else {
        let y = past.attention_with_options(&mut g.ops(), &q, options, masked)?;
        g.output("local", &y)?;
    }
    let full = past.attention(&mut g.ops(), &q, None)?;
    g.output("full", &full)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn lengths_survive_an_empty_mask_slot_and_do_not_shorten_other_reads() -> anyhow::Result<()> {
    let graph = model(1, false)?;
    let counts = StoreCounts::chunks();
    let cap = 8.try_into()?;
    let owner = KvOwner::with_store(cap, counts.observe(pool(6)?));
    let q = Tensor::zeros(DataType::Float32, vec![1, 1, 2, 2])?;
    let keep = Tensor::from_raw(DataType::Bool, vec![4], &[1, 0, 1, 1])?;
    for (paged, mut s) in [
        (true, session(graph.clone(), cpu()?, &owner)?),
        (false, session(graph.clone(), cpu()?, &KvOwner::dense(cap))?),
        (true, projected(graph, owner)?),
    ] {
        let prior = s.initial(
            "kv_tensor_0",
            [
                Tensor::zeros(DataType::Float32, vec![1, 1, 4, 2])?,
                Tensor::from_f32(&[1, 1, 4, 2], &[1., 0., 3., 0., 5., 0., 7., 0.])?,
            ],
        )?;
        for n in [3, 5, 0, -1, 1, 4] {
            let valid = Tensor::from_i64(&[1], &[n])?;
            let result = s.invoke(
                &[("q", &q), ("keep", &keep), ("valid", &valid)],
                &[("kv_tensor_0", &prior)],
            );
            let (mean, local) = match n {
                0 => (0., [0., 0.]),
                1 => (1., [0., 1.]),
                3 => (3., [1., 5.]),
                4 => (4., [5., 6.]),
                _ => {
                    let err = result.err().expect("outside the observed four keys");
                    assert!(format!("{err:#}").contains("nonpad_kv_seqlen"), "{err:#}");
                    continue;
                }
            };
            let out = result?;
            assert_eq!(s.has_tensor_projection(), !paged);
            assert_eq!(out.tensor("full")?.to_vec_f32(), [4., 0., 4., 0.]);
            assert_eq!(
                out.tensor("local")?.to_vec_f32(),
                [local[0], 0., local[1], 0.]
            );
            for value in out.tensor("mean")?.to_vec_f32().chunks_exact(2) {
                assert!((value[0] - mean).abs() < 1e-6 && value[1] == 0.);
            }
        }
    }
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn a_short_read_does_not_trim_the_appended_version() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let shape = vec![1.into(), 1.into(), 1.into(), 2.into()];
    let q = g.input("q", DataType::Float32, shape.clone())?;
    let v = g.input("v", DataType::Float32, shape)?;
    let valid = g.input("valid", DataType::Int64, vec![1.into()])?;
    let next = past.append(&mut g.ops(), &q, &v)?;
    let y = next.attention(
        &mut g.ops(),
        &q,
        KvAttentionInputs {
            mask: None,
            valid_lengths: Some(&valid),
        },
    )?;
    g.output("y", &y)?;
    g.kv_state_output("next", &next)?;
    let graph = g.finish()?;
    let cap = 8.try_into()?;
    let counts = StoreCounts::chunks();
    let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    for owner in [
        KvOwner::dense(cap),
        KvOwner::with_store(cap, counts.observe(pool(6)?)),
    ] {
        let mut s = session(graph.clone(), cpu()?, &owner)?;
        let mut history = s.initial(
            "kv_tensor_0",
            [q.clone(), Tensor::from_f32(&[1, 1, 1, 2], &[3., 0.])?],
        )?;
        // A capacity of eight cannot authorize a read of three before
        // the second append. Then expose the row hidden by the first call.
        for (value, length, expected) in [(9., 3, None), (6., 1, Some(3.)), (12., 3, Some(7.))] {
            let valid = Tensor::from_i64(&[1], &[length])?;
            let v = Tensor::from_f32(&[1, 1, 1, 2], &[value, 0.])?;
            let result = s.invoke(
                &[("q", &q), ("v", &v), ("valid", &valid)],
                &[("kv_tensor_0", &history)],
            );
            let Some(expected) = expected else {
                let err = result.err().expect("observed version has only two keys");
                assert!(format!("{err:#}").contains("nonpad_kv_seqlen"), "{err:#}");
                continue;
            };
            let out = result?;
            assert!((out.tensor("y")?.to_vec_f32()[0] - expected).abs() < 1e-6);
            history = out.state("next")?.clone();
        }
        assert_eq!(history.history()?.length, 3);
    }
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn public_scores_keep_the_full_key_axis_with_ragged_lengths() -> anyhow::Result<()> {
    let graph = model(2, true)?;
    let owner = KvOwner::dense(8.try_into()?);
    let q = Tensor::zeros(DataType::Float32, vec![2, 1, 2, 2])?;
    let keep = Tensor::from_raw(DataType::Bool, vec![4], &[1, 0, 1, 1])?;
    let valid = Tensor::from_i64(&[2], &[1, 4])?;
    for mut s in [
        session(graph.clone(), cpu()?, &owner)?,
        projected(graph, owner)?,
    ] {
        let prior = s.initial(
            "kv_tensor_0",
            [
                Tensor::zeros(DataType::Float32, vec![2, 1, 4, 2])?,
                Tensor::from_f32(&[2, 1, 4, 2], &[1., 0., 3., 0., 5., 0., 7., 0.].repeat(2))?,
            ],
        )?;
        let out = s.invoke(
            &[("q", &q), ("keep", &keep), ("valid", &valid)],
            &[("kv_tensor_0", &prior)],
        )?;
        assert_eq!(
            out.tensor("local")?.to_vec_f32(),
            [0., 0., 1., 0., 5., 0., 6., 0.]
        );
        assert_eq!(out.tensor("p")?.shape, [2, 1, 2, 4]);
        assert_eq!(
            out.tensor("p")?.to_vec_f32(),
            [
                0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0.5, 0.5,
            ]
        );
    }
    Ok(())
}
