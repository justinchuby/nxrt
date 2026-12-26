//! Coordinates are attached to chronological keys. Never reorder or evict KV.
use super::*;
use nxrt_ir::{
    Attribute,
    state::{KvScoreKind, NativeKvInput, NativeStateGraph},
};
use nxrt_mobius::{
    builder::Module,
    nn::{PositionBiasInputs, PositionCausalMask, PrefixWindowMask},
};

fn model(kind: KvScoreKind) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 48,
        max_inline_bytes: 512,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let u = g.symbol("rows")?;
    let p = g.symbol("previous")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), u, 2.into()],
    )?;
    let old = g.input("old", DataType::Int32, vec![1.into(), p])?;
    let step = g.input("step", DataType::Int32, vec![1.into(), u])?;
    let mut op = g.ops();
    let all = op.onnx(
        "Concat",
        &[(&old).into(), (&step).into()],
        &[("axis", Attribute::Int(1))],
    )?;
    let positions = PositionBiasInputs {
        query_positions: step,
        key_positions: all.clone(),
    };
    let mask = match kind {
        KvScoreKind::PrefixWindow => PrefixWindowMask::new(2, 3)?.batched(&mut op, positions)?,
        _ => PositionCausalMask::new(
            (kind == KvScoreKind::PositionDistance).then(|| vec![0., 0.25]),
        )?
        .forward(&mut op, positions)?
        .into_value(),
    };
    let y = past.attention(&mut op, &q, Some(&mask))?;
    g.output("out", &y)?;
    g.output("all", &all)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

fn coords(x: &[i32]) -> anyhow::Result<Tensor> {
    Ok(Tensor::from_raw(
        DataType::Int32,
        vec![1, x.len()],
        &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
    )?)
}

#[test]
fn position_rules_borrow_chronological_coordinates_without_a_score_matrix() -> anyhow::Result<()> {
    let cap = 16.try_into()?;
    for kind in [
        KvScoreKind::PositionOrder,
        KvScoreKind::PositionDistance,
        KvScoreKind::PrefixWindow,
    ] {
        let graph = model(kind)?;
        let root = NativeKvInput {
            input: graph.inputs()[0],
            capacity: cap,
        };
        let plan = NativeStateGraph::new(graph.clone(), &[root]).map_err(anyhow::Error::msg)?;
        let part = plan.partition_kv_rows().expect("compact position rule");
        // The only tensor work is producing the same INT32 feedback
        // that the caller retains. No per-reader cast or predicate stage.
        let stage = part.waves[0].projections.as_ref().unwrap();
        assert_eq!(stage.nodes().len(), 1);
        assert_eq!(graph.node(stage.nodes()[0]).op_type, "Concat");
        assert_eq!(stage.outputs(), &graph.outputs()[1..]);
        assert!(part.consumers.is_none());
        let region = &part.regions[0].0;
        assert_eq!(region.mask_inputs(), 1);
        assert_eq!(region.reader_options().next().unwrap().score, Some(kind));
        let counts = StoreCounts::chunks();
        let owner = KvOwner::with_store(cap, counts.observe(pool(16)?));
        for (paged, mut s) in [
            (true, session(graph.clone(), cpu()?, &owner)?),
            (false, session(graph.clone(), cpu()?, &KvOwner::dense(cap))?),
            (true, projected(graph, owner)?),
        ] {
            let keys = [i32::MIN, 0, 5, 9, 6, 9, 2, i32::MAX];
            let values = (0..8).flat_map(|i| [i as f32, 1.]).collect::<Vec<_>>();
            let prefix = s.initial(
                "kv_tensor_0",
                [
                    Tensor::zeros(DataType::Float32, vec![1, 1, 8, 2])?,
                    Tensor::from_f32(&[1, 1, 8, 2], &values)?,
                ],
            )?;
            for start in [0, 3, 7] {
                let u = keys.len() - start;
                let q = Tensor::zeros(DataType::Float32, vec![1, 2, u, 2])?;
                let step = coords(&keys[start..])?;
                let states = [("kv_tensor_0", &prefix)];
                for n in [start + 1, start.saturating_sub(1)] {
                    if n != start {
                        assert!(
                            s.invoke(
                                &[("q", &q), ("old", &coords(&keys[..n])?), ("step", &step)],
                                &states
                            )
                            .is_err()
                        );
                    }
                }
                let out = s.invoke(
                    &[
                        ("q", &q),
                        ("old", &coords(&keys[..start])?),
                        ("step", &step),
                    ],
                    &states,
                )?;
                assert_eq!(s.has_tensor_projection(), !paged);
                assert_eq!(out.tensor("all")?.as_bytes(), coords(&keys)?.as_bytes());
                let y = out.tensor("out")?.to_vec_f32();
                assert_eq!(y.len(), 4 * u);
                for (i, pair) in y.chunks_exact(2).enumerate() {
                    let query = keys[start + i % u];
                    let mut sum = 0.;
                    let mut total = 0.;
                    for (j, &key) in keys.iter().enumerate() {
                        let distance = query.abs_diff(key);
                        if key > query
                            || (kind == KvScoreKind::PrefixWindow && key >= 2 && distance >= 3)
                        {
                            continue;
                        }
                        let w = if kind == KvScoreKind::PositionDistance && i >= u {
                            (-(distance as f32) * 0.25).exp()
                        } else {
                            1.
                        };
                        sum += w * j as f32;
                        total += w;
                    }
                    assert!(
                        (pair[0] - sum / total).abs() < 1e-5 && (pair[1] - 1.).abs() < 1e-5,
                        "{kind:?} {i} got {pair:?}, expected {}",
                        sum / total
                    );
                }
            }
        }
        assert_eq!(counts.exported_bytes(), 0);
    }
    Ok(())
}

// Shape equality alone cannot establish where the coordinates came from.
#[test]
fn position_proof_requires_the_query_input_as_the_exact_suffix() -> anyhow::Result<()> {
    let graph = model(KvScoreKind::PositionOrder)?;
    let root = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 16.try_into()?,
    };
    let concat = graph
        .nodes()
        .iter()
        .find(|(_, n)| n.op_type == "Concat")
        .unwrap()
        .0;
    let [Some(old), Some(step)] = *graph.node(concat).inputs() else {
        unreachable!()
    };
    let mut reversed = graph.clone();
    reversed.replace_input(concat, 0, Some(step));
    reversed.replace_input(concat, 1, Some(old));
    assert!(NativeStateGraph::new(reversed, &[root]).is_err());

    let mut swapped = graph;
    let cmp = swapped
        .nodes()
        .iter()
        .find(|(_, n)| n.op_type == "LessOrEqual")
        .unwrap()
        .0;
    let [Some(k), Some(q)] = *swapped.node(cmp).inputs() else {
        unreachable!()
    };
    swapped.replace_input(cmp, 0, Some(q));
    swapped.replace_input(cmp, 1, Some(k));
    assert!(NativeStateGraph::new(swapped, &[root]).is_err());
    Ok(())
}
