//! Coordinates are attached to chronological keys. Never reorder or evict KV.
use super::*;
use nxrt_ir::{
    Attribute,
    state::{KvPositionRule, KvScoreKind, NativeKvInput, NativeStateGraph},
};
use nxrt_mobius::{
    builder::Module,
    nn::{PositionBiasInputs, PositionCausalMask, PrefixWindowMask},
};

fn model(kind: KvPositionRule<()>, padding: bool) -> anyhow::Result<Graph> {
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
    let keep = if padding {
        let l = g.symbol("length")?;
        let valid = g.input("valid", DataType::Int64, vec![1.into(), l])?;
        Some(g.ops().kv_padding(&valid)?)
    } else {
        None
    };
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
        KvPositionRule::Prefix { prefix, width } => {
            let local = PrefixWindowMask::new(prefix.try_into()?, width.try_into()?)?
                .batched(&mut op, positions)?;
            match keep {
                Some(keep) => op.onnx("And", &[(&keep).into(), (&local).into()], &[])?,
                None => local,
            }
        }
        _ => {
            let mask = PositionCausalMask::new(
                matches!(kind, KvPositionRule::Distance(_)).then(|| vec![0., 0.25]),
            )?
            .forward(&mut op, positions)?;
            match keep {
                Some(keep) => mask.intersect(&mut op, keep)?,
                None => mask,
            }
            .into_value()
        }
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
    for kind in [
        KvPositionRule::Causal,
        KvPositionRule::Distance(()),
        KvPositionRule::Prefix {
            prefix: 2,
            width: 3,
        },
    ] {
        for (padding, split) in [(true, false), (false, false), (false, true)] {
            check_reader(kind, padding, split)?;
        }
    }
    Ok(())
}

fn check_reader(kind: KvPositionRule<()>, padding: bool, split: bool) -> anyhow::Result<()> {
    let cap = 16.try_into()?;
    let mut graph = model(kind, padding)?;
    if split {
        assert_eq!(split_broadcasts(&mut graph), 2);
    }
    let root = NativeKvInput {
        input: graph.inputs()[0],
        capacity: cap,
    };
    let plan = NativeStateGraph::new(graph.clone(), &[root]).map_err(anyhow::Error::msg)?;
    let part = plan.partition_kv_rows().expect("compact position rule");
    // Retain only the coordinate concat and optional linear padding projection.
    let stage = part.waves[0].projections.as_ref().unwrap();
    let mut nodes = stage
        .nodes()
        .iter()
        .map(|&id| graph.node(id).op_type.as_str())
        .collect::<Vec<_>>();
    nodes.sort_unstable();
    if padding {
        assert_eq!(nodes, ["Cast", "Concat", "Unsqueeze"]);
    } else {
        assert_eq!(nodes, ["Concat"]);
        assert_eq!(stage.outputs(), &graph.outputs()[1..]);
    }
    assert!(part.consumers.is_none());
    let region = &part.regions[0].0;
    assert_eq!(region.mask_inputs(), 1 + usize::from(padding));
    assert_eq!(
        region.reader_options().next().unwrap().score,
        Some(KvScoreKind::Positions {
            rule: kind,
            masked: padding,
            shared_heads: !matches!(kind, KvPositionRule::Distance(_)),
        })
    );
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
            let run =
                |s: &mut InvocationSession, old: &Tensor, valid: &Tensor| -> anyhow::Result<_> {
                    let mut feeds = vec![("q", &q), ("old", old), ("step", &step)];
                    if padding {
                        feeds.push(("valid", valid));
                    }
                    Ok(s.invoke(&feeds, &states)?)
                };
            let old = coords(&keys[..start])?;
            let all = Tensor::from_i64(&[1, 8], &[1; 8])?;
            assert!(run(&mut s, &coords(&keys[..start + 1])?, &all).is_err());
            if start != 0 {
                assert!(run(&mut s, &coords(&keys[..start - 1])?, &all).is_err());
            }
            if padding {
                for len in [1, 7, 9] {
                    let wrong = Tensor::from_i64(&[1, len], &vec![1; len])?;
                    assert!(run(&mut s, &old, &wrong).is_err());
                }
            }
            let cases = [[0, 1, 0, 1, 1, 0, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1], [0; 8]];
            for &valid in if padding { &cases[..] } else { &[[1; 8]][..] } {
                let out = run(&mut s, &old, &Tensor::from_i64(&[1, 8], &valid)?)?;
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
                            || valid[j] == 0
                            || (matches!(kind, KvPositionRule::Prefix { .. })
                                && key >= 2
                                && distance >= 3)
                        {
                            continue;
                        }
                        let w = if matches!(kind, KvPositionRule::Distance(_)) && i >= u {
                            (-(distance as f32) * 0.25).exp()
                        } else {
                            1.
                        };
                        sum += w * j as f32;
                        total += w;
                    }
                    if total == 0. {
                        assert_eq!(pair, [0., 0.]);
                        continue;
                    }
                    assert!(
                        (pair[0] - sum / total).abs() < 1e-5 && (pair[1] - 1.).abs() < 1e-5,
                        "{kind:?} {i} got {pair:?}, expected {}",
                        sum / total
                    );
                }
            }
        }
    }
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

// Shape equality alone cannot establish where the coordinates came from.
#[test]
fn position_proof_requires_the_query_input_as_the_exact_suffix() -> anyhow::Result<()> {
    let graph = model(KvPositionRule::Causal, false)?;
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

#[test]
fn finite_outer_fill_is_not_position_padding() -> anyhow::Result<()> {
    let mut graph = model(KvPositionRule::Distance(()), true)?;
    let root = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 16.try_into()?,
    };
    // Leave the inner coordinate selector untouched. A finite outer fill
    // can restore softmax mass even to a causally excluded key.
    let mask = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "KVAttention")
        .unwrap()
        .inputs()[2]
        .unwrap();
    let outer = graph.value(mask).producer().unwrap();
    let fill = graph.create_named_value("finite", DataType::Float32, vec![]);
    graph.set_initializer(
        fill,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![],
            (-1e4f32).to_le_bytes().to_vec(),
        ))),
    );
    graph.replace_input(outer, 2, Some(fill));
    let Err(reason) = NativeStateGraph::new(graph, &[root]) else {
        anyhow::bail!("a finite fill was mistaken for a key exclusion")
    };
    assert!(reason.contains("KVAttention bias"), "{reason}");
    Ok(())
}

#[test]
fn long_padded_distance_borrows_pages_for_a_whole_chunk() -> anyhow::Result<()> {
    const L: usize = 32_768;
    const U: usize = 128;
    let counts = StoreCounts::chunks();
    let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        128,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(1, 2, 2)],
        L / 128,
    ))?;
    let owner = KvOwner::with_store(L.try_into()?, counts.observe(store));
    let graph = model(KvPositionRule::Distance(()), true)?;
    let mut s = session(graph, cpu()?, &owner)?;
    let mut values = vec![0.; 2 * L];
    values[2 * L - 2..].copy_from_slice(&[3., 7.]);
    let prefix = s.initial(
        "kv_tensor_0",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, L, 2])?,
            Tensor::from_f32(&[1, 1, L, 2], &values)?,
        ],
    )?;
    // Tied coordinates make the very last key visible to every query.
    // Only that key passes padding, even though it follows earlier queries.
    let mut keep = vec![0; L];
    keep[L - 1] = 1;
    let out = s.invoke(
        &[
            ("q", &Tensor::zeros(DataType::Float32, vec![1, 2, U, 2])?),
            ("old", &coords(&vec![4; L - U])?),
            ("step", &coords(&[4; U])?),
            ("valid", &Tensor::from_i64(&[1, L], &keep)?),
        ],
        &[("kv_tensor_0", &prefix)],
    )?;
    assert_eq!(out.tensor("out")?.to_vec_f32(), [3., 7.].repeat(2 * U));
    assert_eq!(out.tensor("all")?.shape, [1, L]);
    assert!(!s.has_tensor_projection());
    assert_eq!(counts.reads(), 1);
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}
