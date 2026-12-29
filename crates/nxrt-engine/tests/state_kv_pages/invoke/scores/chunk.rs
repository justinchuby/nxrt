//! Chronological membership uses logical key indices, independent of storage pages.
use super::*;
use nxrt_ir::state::{KvIndexRule, KvMaskKeys, KvScoreKind, NativeKvInput, NativeStateGraph};
use nxrt_mobius::nn::ChunkedAttentionMask;

#[derive(Clone, Copy, PartialEq)]
enum Visibility {
    All,
    Padding,
    Vector,
}

fn model(visibility: Visibility, causal: bool, rule: KvIndexRule) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 40,
        max_inline_bytes: 512,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let u = g.symbol("query")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), u, 2.into()],
    )?;
    let keep = if visibility != Visibility::All {
        let l = g.symbol("length")?;
        Some(if visibility == Visibility::Vector {
            g.input("valid", DataType::Bool, vec![l])?
        } else {
            let valid = g.input("valid", DataType::Int64, vec![1.into(), l])?;
            g.ops().kv_padding(&valid)?
        })
    } else {
        None
    };
    let predicate = match rule {
        KvIndexRule::SameChunk { size } => ChunkedAttentionMask::new(size.get())?
            .same_chunk_for_history(&mut g.ops(), &q, &past, keep.as_ref())?,
        KvIndexRule::BidirectionalPrefix { length } => {
            nxrt_mobius::nn::prefix_lm_mask(&mut g.ops(), &q, &past, length, keep.as_ref())?
        }
    };
    for (name, mask) in [("local", Some(&predicate)), ("global", None)] {
        let options = KvAttentionOptions {
            visibility: KvVisibility {
                causal,
                ..Default::default()
            },
            ..Default::default()
        };
        let y = past.attention_with_options(&mut g.ops(), &q, options, mask)?;
        g.output(name, &y)?;
    }
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn chunked_and_global_readers_share_untrimmed_pages() -> anyhow::Result<()> {
    compare(KvIndexRule::SameChunk {
        size: 3.try_into()?,
    })
}

#[test]
fn bidirectional_prefix_and_global_readers_share_untrimmed_pages() -> anyhow::Result<()> {
    for length in [0, 4, 15] {
        compare(KvIndexRule::BidirectionalPrefix { length })?;
    }
    Ok(())
}

fn compare(rule: KvIndexRule) -> anyhow::Result<()> {
    let cap = 16.try_into()?;
    for (visibility, causal, split) in [Visibility::All, Visibility::Padding, Visibility::Vector]
        .into_iter()
        .flat_map(|v| [(v, true, false), (v, false, false)])
        .chain([(Visibility::Padding, false, true)])
    {
        let mut graph = model(visibility, causal, rule)?;
        if split {
            // Both the padding row and the query/key predicate are split.
            assert_eq!(split_broadcasts(&mut graph), 2);
        }
        // Input order in commutative predicates can change during export.
        if visibility == Visibility::Vector {
            let nodes: Vec<_> = graph
                .nodes()
                .iter()
                .filter(|(_, n)| matches!(n.op_type.as_str(), "And" | "Or" | "Equal"))
                .map(|(id, n)| (id, n.inputs()[0], n.inputs()[1]))
                .collect();
            for (id, a, b) in nodes {
                graph.replace_input(id, 0, b);
                graph.replace_input(id, 1, a);
            }
        }
        let padding = visibility != Visibility::All;
        let root = NativeKvInput {
            input: graph.inputs()[0],
            capacity: cap,
        };
        let plan = NativeStateGraph::new(graph.clone(), &[root]).map_err(anyhow::Error::msg)?;
        let part = plan.partition_kv_rows().expect("compact chunk rule");
        let region = &part.regions[0].0;
        assert_eq!(region.mask_inputs(), usize::from(padding));
        let kind = if causal && matches!(rule, KvIndexRule::BidirectionalPrefix { .. }) {
            padding.then_some(KvScoreKind::Visibility {
                shared_heads: true,
                keys: KvMaskKeys::Full,
            })
        } else {
            Some(KvScoreKind::Indices {
                rule,
                masked: padding,
                shared_heads: true,
            })
        };
        // Independent readers can be scheduled in either order. Check the
        // actual public context wired to each kernel result.
        let outputs = &part.regions[0].1.outputs;
        assert_eq!(outputs.len(), 2);
        assert_ne!(outputs[0], outputs[1]);
        assert_eq!(region.readers(), 2);
        for (&output, reader) in outputs.iter().zip(region.reader_options()) {
            let masked = output == graph.outputs()[0];
            assert!(masked || output == graph.outputs()[1]);
            assert_eq!(reader.score, if masked { kind } else { None });
        }
        let counts = StoreCounts::chunks();
        let owner = KvOwner::with_store(cap, counts.observe(pool(16)?));
        for (paged, mut s) in [
            (true, session(graph.clone(), cpu()?, &owner)?),
            (false, session(graph.clone(), cpu()?, &KvOwner::dense(cap))?),
            (true, projected(graph, owner)?),
        ] {
            for (len, rows) in [(8usize, 7usize), (10, 1), (9, 3), (2, 6)] {
                let values = (0..len).flat_map(|i| [i as f32, 1.]).collect::<Vec<_>>();
                let prefix = s.initial(
                    "kv_tensor_0",
                    [
                        Tensor::zeros(DataType::Float32, vec![1, 1, len, 2])?,
                        Tensor::from_f32(&[1, 1, len, 2], &values)?,
                    ],
                )?;
                let q = Tensor::zeros(DataType::Float32, vec![1, 2, rows, 2])?;
                let visible = |j: usize| !padding || !matches!(j, 1 | 3 | 4 | 7);
                let validity = |n| {
                    if visibility == Visibility::Vector {
                        Tensor::from_raw(
                            DataType::Bool,
                            vec![n],
                            &(0..n).map(|j| u8::from(visible(j))).collect::<Vec<_>>(),
                        )
                    } else {
                        Tensor::from_i64(
                            &[1, n],
                            &(0..n).map(|j| i64::from(visible(j))).collect::<Vec<_>>(),
                        )
                    }
                };
                let valid = validity(len)?;
                let mut feeds = vec![("q", &q)];
                if padding {
                    let short = validity(len - 1)?;
                    assert!(
                        s.invoke(&[("q", &q), ("valid", &short)], &[("kv_tensor_0", &prefix)])
                            .is_err()
                    );
                    feeds.push(("valid", &valid));
                }
                let out = s.invoke(&feeds, &[("kv_tensor_0", &prefix)])?;
                assert_eq!(s.has_tensor_projection(), !paged);
                for (name, local) in [("local", true), ("global", false)] {
                    let y = out.tensor(name)?;
                    assert_eq!(y.shape, [1, 2, rows, 2]);
                    for (i, pair) in y.to_vec_f32().chunks_exact(2).enumerate() {
                        let q = len as i64 - rows as i64 + (i % rows) as i64;
                        let keys = (0..len).filter(|&j| {
                            let selected = match rule {
                                KvIndexRule::SameChunk { size } => {
                                    j as i64 / size.get() as i64 == q / size.get() as i64
                                }
                                KvIndexRule::BidirectionalPrefix { length } => {
                                    j < length || j as i64 <= q
                                }
                            };
                            (!causal || j as i64 <= q) && (!local || (selected && visible(j)))
                        });
                        let mut n = 0;
                        let mut sum = 0;
                        for j in keys {
                            n += 1;
                            sum += j;
                        }
                        if n == 0 {
                            assert_eq!(pair, [0., 0.]);
                        } else {
                            assert!(
                                (pair[0] - sum as f32 / n as f32).abs() < 1e-5
                                    && (pair[1] - 1.).abs() < 1e-5,
                                "{name} at {q} got {pair:?}"
                            );
                        }
                    }
                }
                assert_eq!(prefix.history()?.length, len);
            }
        }
        assert_eq!(counts.exported_bytes(), 0);
    }
    Ok(())
}

#[test]
fn chunk_proof_requires_exact_lengths_and_equal_divisors() -> anyhow::Result<()> {
    let g = model(
        Visibility::All,
        true,
        KvIndexRule::SameChunk {
            size: 3.try_into()?,
        },
    )?;
    let root = NativeKvInput {
        input: g.inputs()[0],
        capacity: 16.try_into()?,
    };
    for (name, index) in [("Sub", 1), ("Div", 1)] {
        let mut bad = g.clone();
        let id = bad
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == name)
            .unwrap()
            .0;
        let input = if name == "Sub" {
            bad.node(id).inputs()[0]
        } else {
            bad.nodes()
                .values()
                .find(|n| n.op_type == "Range")
                .unwrap()
                .inputs()[2]
        };
        bad.replace_input(id, index, input);
        assert!(NativeStateGraph::new(bad, &[root]).is_err());
    }
    Ok(())
}

#[test]
fn prefix_proof_requires_the_same_indices_and_exact_comparison() -> anyhow::Result<()> {
    let g = model(
        Visibility::All,
        false,
        KvIndexRule::BidirectionalPrefix { length: 4 },
    )?;
    let root = NativeKvInput {
        input: g.inputs()[0],
        capacity: 16.try_into()?,
    };
    for (op, slot) in [("Less", 0), ("LessOrEqual", 1), ("Or", 1), ("Sub", 1)] {
        let mut bad = g.clone();
        let id = bad.nodes().iter().find(|(_, n)| n.op_type == op).unwrap().0;
        let input = bad.node(id).inputs()[1 - slot];
        bad.replace_input(id, slot, input);
        assert!(
            NativeStateGraph::new(bad, &[root]).is_err(),
            "{op} at {slot}"
        );
    }
    Ok(())
}

#[test]
fn prefix_boundary_uses_a_padding_row_without_allocating_a_32k_grid() -> anyhow::Result<()> {
    check_prefix_grid(false)?;
    check_prefix_grid(true)
}

fn check_prefix_grid(split: bool) -> anyhow::Result<()> {
    const L: usize = 32768;
    const U: usize = 32;
    const P: usize = L - U / 2;
    let mut graph = model(
        Visibility::Vector,
        false,
        KvIndexRule::BidirectionalPrefix { length: P },
    )?;
    if split {
        assert_eq!(split_broadcasts(&mut graph), 1);
    }
    let pages = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        128,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(1, 2, 2)],
        L / 128,
    ))?;
    let owner = KvOwner::with_store(L.try_into()?, Arc::new(pages));
    let mut s = session(graph, cpu()?, &owner)?;
    let mut values = vec![0.; L * 2];
    values[(P - 1) * 2] = 2.;
    values[P * 2] = 6.;
    let history = s.initial(
        "kv_tensor_0",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, L, 2])?,
            Tensor::from_f32(&[1, 1, L, 2], &values)?,
        ],
    )?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, U, 2])?;
    let mut keep = vec![0; L];
    keep[P - 1..=P].fill(1);
    let valid = Tensor::from_raw(DataType::Bool, vec![L], &keep)?;
    let (result, [total, largest]) = allocation_observer::requested_bytes(|| {
        s.invoke(
            &[("q", &q), ("valid", &valid)],
            &[("kv_tensor_0", &history)],
        )
        .map_err(anyhow::Error::from)
    });
    let out = result?;
    assert!(!s.has_tensor_projection());
    assert!(total < U * L, "requested {total} bytes, largest {largest}");
    for (row, pair) in out
        .tensor("local")?
        .to_vec_f32()
        .chunks_exact(2)
        .enumerate()
    {
        let expected = if row % U < U / 2 { 2. } else { 4. };
        assert_eq!(pair, [expected, 0.]);
    }
    Ok(())
}

#[test]
fn scalar_gathers_preserve_compact_chunk_indices() -> anyhow::Result<()> {
    use nxrt_ir::{TensorData, WeightRef, static_shape};
    let rule = KvIndexRule::SameChunk {
        size: 3.try_into()?,
    };
    let mut g = model(Visibility::All, true, rule)?;
    let root = NativeKvInput {
        input: g.inputs()[0],
        capacity: 16.try_into()?,
    };
    // Select the sole element of each Shape slice as a scalar Range bound.
    let index = g.create_named_value("last", DataType::Int32, static_shape([]));
    g.set_initializer(
        index,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int32,
            vec![],
            (-1i32).to_le_bytes().to_vec(),
        ))),
    );
    let limits = g
        .nodes()
        .iter()
        .filter_map(|(id, n)| (n.op_type == "Squeeze").then_some(id))
        .collect::<Vec<_>>();
    assert_eq!(limits.len(), 2);
    for id in limits {
        let axis = g.replace_input(id, 1, Some(index)).unwrap();
        g.node_mut(id).set_op_type("Gather");
        if g.num_uses(axis) == 0 {
            g.remove_initializer(axis);
        }
    }
    let plan = NativeStateGraph::new(g.clone(), &[root]).map_err(anyhow::Error::msg)?;
    let part = plan.partition_kv_rows().expect("compact chunk rule");
    assert!(
        part.regions[0]
            .0
            .reader_options()
            .any(|r| matches!(r.score, Some(KvScoreKind::Indices {rule: got, ..}) if got == rule))
    );
    g.add_input(index);
    assert!(NativeStateGraph::new(g, &[root]).is_err());
    Ok(())
}
