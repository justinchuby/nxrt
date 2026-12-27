//! Several query positions share one history and one block table row.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility, NativeKvInput, NativeStateGraph};

#[derive(Clone, Copy, Debug)]
enum Score {
    Plain,
    Padding,
    Bias,
    Chunk,
    RepeatKeep,
    RepeatBias,
}

fn bank(score: Score, fixed: Option<usize>, rules: &[KvVisibility]) -> anyhow::Result<KvRowRegion> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 40,
        max_inline_bytes: 512,
    });
    let source = g.kv_state_input("source")?;
    let width = match fixed {
        Some(n) => n.into(),
        None => g.symbol("queries")?,
    };
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), width, 2.into()],
    )?;
    let n = g.symbol("keys")?;
    let mask = match score {
        Score::Plain => None,
        Score::Chunk => Some(
            nxrt_mobius::nn::ChunkedAttentionMask::new(16)?.same_chunk_for_history(
                &mut g.ops(),
                &q,
                &source,
                None,
            )?,
        ),
        Score::RepeatKeep | Score::RepeatBias => {
            let dtype = if matches!(score, Score::RepeatKeep) {
                DataType::Bool
            } else {
                DataType::Float32
            };
            let input = g.input("scalar", dtype, vec![2.into(), width, 1.into()])?;
            Some(live_score_grid(&mut g, &source, &q, &input)?)
        }
        Score::Padding => Some(g.input("keep", DataType::Bool, vec![n])?),
        Score::Bias => Some(g.input(
            "bias",
            DataType::Float32,
            vec![1.into(), 2.into(), width, n],
        )?),
    };
    for (i, &visibility) in rules.iter().enumerate() {
        let options = KvAttentionOptions {
            visibility,
            scale: Some(1.),
            softcap: None,
        };
        let y = source.attention_with_options(&mut g.ops(), &q, options, mask.as_ref())?;
        g.output(&format!("y{i}"), &y)?;
    }
    let graph = g.finish()?;
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 32768.try_into()?,
    };
    if fixed.is_none() && matches!(score, Score::Plain | Score::Padding | Score::Bias) {
        return Ok(KvRowRegion::native(&graph, input)
            .map_err(anyhow::Error::msg)?
            .expect("dynamic bank"));
    }
    let graph = NativeStateGraph::new(graph, &[input]).map_err(anyhow::Error::msg)?;
    let mut regions = graph.partition_kv_rows().expect("fixed bank").regions;
    assert_eq!(regions.len(), 1);
    Ok(regions.pop().unwrap().0)
}

#[test]
fn grouped_bank_keeps_one_table_and_compact_padding() -> anyhow::Result<()> {
    exercise(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_grouped_bank_keeps_one_table_and_compact_padding() -> anyhow::Result<()> {
    exercise(Some(metal()?))
}

fn exercise(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    append(&cpu, &head, 1.)?;
    let short = append(&cpu, &head, 2.)?;
    for i in 3..17 {
        append(&cpu, &head, i as f32)?;
    }
    let long = append(&cpu, &head, 17.)?;
    let layout = ReplicaLayout {
        queries: 8,
        ..LAYOUT
    };
    let placement = || match &plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let rules = [
        KvVisibility::default(),
        KvVisibility {
            causal: true,
            left: Some(1),
            right: None,
        },
    ];
    let q: Vec<_> = (0..8).flat_map(|i| [(i as f32 - 4.) / 16., 0.]).collect();
    let inputs = [("q", q.as_slice())];
    let keep = [1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1];
    let biases = [2, 17].map(|n| {
        (0..8 * n)
            .map(|i| ((i * 3) % 11) as f32 * 0.125)
            .collect::<Vec<_>>()
    });
    let scalar = [1u8, 0, 1, 0, 0, 1, 1, 1];
    let repeated = scalar.map(|v| if v == 1 { 0.25 } else { f32::NEG_INFINITY });
    for score in [
        Score::Plain,
        Score::Padding,
        Score::Bias,
        Score::Chunk,
        Score::RepeatKeep,
        Score::RepeatBias,
    ] {
        let masks: [Vec<_>; 2] = std::array::from_fn(|i| {
            let n = [2, 17][i];
            match score {
                Score::Plain | Score::Chunk => vec![],
                Score::RepeatKeep => vec![("scalar", KvRowMask::Boolean([1, 2, 4, 1], &scalar))],
                Score::RepeatBias => vec![("scalar", KvRowMask::Additive([1, 2, 4, 1], &repeated))],
                Score::Padding => vec![("keep", KvRowMask::padding(&keep[..n]))],
                Score::Bias => vec![("bias", KvRowMask::Additive([1, 2, 4, n], &biases[i]))],
            }
        });
        let batch = [short.get(), long.get()].map(|h| {
            let i = usize::from(h.rows() == 17);
            (
                h,
                KvRowInputs {
                    rows: &inputs,
                    masks: &masks[i],
                },
            )
        });
        for bound in [false, true] {
            let region = bank(score, bound.then_some(4), &rules)?;
            let mut reader = if bound {
                store.compile_bound_rows(layout, region, placement(), 4096, false)?
            } else {
                store
                    .host_replica(layout, &HostTensorAllocator::standalone())?
                    .compile_rows(region, placement())?
            };
            if plugin.is_some() {
                assert!(
                    reader.graph().num_nodes() > 0
                        && reader.graph().nodes().values().all(is_plugin_fused_node)
                );
            }
            let (outputs, writes) = reader.read(&batch)?;
            assert_eq!(writes.kv_bytes, 19 * 16);
            assert_eq!(outputs.len(), 2);
            for (i, contexts) in outputs.iter().enumerate() {
                let n = batch[i].0.rows();
                assert_eq!(contexts.len(), 2);
                for (local, context) in contexts.iter().enumerate() {
                    assert_eq!(context.len(), 16);
                    for lane in 0..8 {
                        // The first two causal queries in the short bank
                        // precede key zero and must return exactly zero.
                        let pos = n as i32 - 4 + (lane % 4) as i32;
                        let mut total = 0.;
                        let mut weighted = 0.;
                        for (k, &visible) in keep.iter().take(n).enumerate() {
                            if local == 1 && !(pos - 1..=pos).contains(&(k as i32)) {
                                continue;
                            }
                            if matches!(score, Score::Chunk) && (k as i32 / 16 != pos / 16) {
                                continue;
                            }
                            if matches!(score, Score::RepeatKeep | Score::RepeatBias)
                                && scalar[lane] == 0
                            {
                                continue;
                            }
                            if matches!(score, Score::Padding) && visible == 0 {
                                continue;
                            }
                            let bias = if matches!(score, Score::Bias) {
                                biases[i][lane * n + k]
                            } else {
                                0.
                            };
                            let value = (k + 1) as f64;
                            let weight = (f64::from(q[lane * 2]) * value + f64::from(bias)).exp();
                            total += weight;
                            weighted += weight * value;
                        }
                        let expected = if total == 0. {
                            0.
                        } else {
                            (weighted / total) as f32
                        };
                        let got = &context[lane * 2..][..2];
                        if total == 0. {
                            assert_eq!(got, [0., 0.]);
                        }
                        assert!(
                            (got[0] - expected).abs() < 3e-5 && (got[1] + expected).abs() < 3e-5,
                            "{score:?} bound={bound} bank={i} reader={local} lane={lane} {got:?} vs {expected}"
                        );
                    }
                }
            }
            if bound {
                let ports = reader
                    .binding_transfers()
                    .collect::<std::collections::HashMap<_, _>>();
                assert_eq!(ports["lengths"].host_upload_bytes, 16);
                assert_eq!(ports["blocks"].host_upload_bytes, 16);
                assert_eq!(ports["q"].host_upload_bytes, 2 * 2 * 4 * 2 * 4);
                assert!(!ports.contains_key("mask1"));
                match score {
                    Score::Plain => assert!(!ports.contains_key("mask")),
                    Score::Chunk => assert_eq!(ports["mask"].host_upload_bytes, 2 * 4 * 32),
                    Score::Padding => assert_eq!(ports["mask"].host_upload_bytes, 2 * 32),
                    Score::RepeatKeep => {
                        assert_eq!(ports["mask"].host_upload_bytes, 2 * 2 * 4)
                    }
                    Score::RepeatBias => assert_eq!(ports["mask"].host_upload_bytes, 2 * 2 * 4 * 4),
                    Score::Bias => {
                        assert_eq!(ports["mask"].host_upload_bytes, 2 * 2 * 4 * 32 * 4)
                    }
                }
            }
        }
    }
    Ok(())
}

// Reuse the aligned 32K fixture. Only the last value is [17, -17].
pub(super) fn long_bank(
    store: &PagedKvStore,
    pin: &PagedHistory,
    plugin: Option<Arc<PluginExecutionProvider>>,
) -> anyhow::Result<()> {
    let n = pin.rows();
    assert_eq!(n, 32768);
    for (queries, local, score) in [
        (1, false, Score::Padding),
        (18, false, Score::Padding),
        (18, true, Score::Padding),
        (1, false, Score::RepeatKeep),
        (18, false, Score::RepeatKeep),
        (18, false, Score::RepeatBias),
    ] {
        let q = [("q", &[0.; 18 * 2 * 2][..queries * 4])];
        let layout = ReplicaLayout {
            blocks: n / 16,
            blocks_per_sequence: n / 16,
            queries,
            batch: 1,
        };
        let rule = KvVisibility {
            causal: local,
            left: local.then_some(0),
            right: None,
        };
        // Even a zero-left window needs up to three pages when the
        // earliest of 18 queries falls on the last key of its page.
        let pages = if local { 3 } else { n / 16 };
        // One complete mask row already hides every unused key. A
        // multi-query bank also needs live lengths for row alignment.
        let repeated = !matches!(score, Score::Padding);
        let length_bytes = if queries == 1 && !repeated { 0 } else { 8 };
        let mask_bytes = match score {
            Score::RepeatKeep => queries * 2,
            Score::RepeatBias => queries * 2 * 4,
            _ => pages * 16,
        };
        let budget = pages * (16 * 16 + 4) + mask_bytes + length_bytes + queries * 2 * 2 * 4 * 2;
        let compile = |limit| {
            store.compile_bound_rows(
                layout,
                bank(score, repeated.then_some(queries), &[rule])?,
                match &plugin {
                    Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
                    None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
                },
                limit,
                false,
            )
        };
        let error = compile(budget - 1).err().expect("one byte short");
        assert!(error.to_string().contains("binding bytes"), "{error:#}");
        let mut reader = compile(budget)?;
        if plugin.is_some() {
            assert!(
                reader.graph().num_nodes() > 0
                    && reader.graph().nodes().values().all(is_plugin_fused_node)
            );
        }
        let mut keep = vec![u8::from(local); n];
        keep[n - 1] = 1;
        let visible = (0..queries * 2)
            .map(|i| u8::from(i % 5 != 0))
            .collect::<Vec<_>>();
        let bias = visible
            .iter()
            .map(|&v| if v == 0 { f32::NEG_INFINITY } else { 0.25 })
            .collect::<Vec<_>>();
        let shape = [1, 2, queries, 1];
        let masks = [match score {
            Score::RepeatKeep => ("scalar", KvRowMask::Boolean(shape, &visible)),
            Score::RepeatBias => ("scalar", KvRowMask::Additive(shape, &bias)),
            _ => ("keep", KvRowMask::padding(&keep)),
        }];
        let feeds = KvRowInputs {
            rows: &q,
            masks: &masks,
        };
        let (result, writes) = reader.read(&[(pin, feeds)])?;
        assert_eq!(writes.pages, if local { 2 } else { pages });
        assert_eq!(result[0][0].len(), 2 * queries * 2);
        for (i, v) in result[0][0].chunks_exact(2).enumerate() {
            let x = if repeated {
                f32::from(visible[i]) * (1. + 16. / n as f32)
            } else if local && i % queries != queries - 1 {
                1.
            } else {
                17.
            };
            assert_eq!(v, [x, -x]);
        }
        let stats = reader
            .binding_transfers()
            .collect::<std::collections::HashMap<_, _>>();
        assert_eq!(stats["mask"].host_upload_bytes, mask_bytes as u64);
        if length_bytes == 0 {
            assert!(!stats.contains_key("lengths"));
        } else {
            assert_eq!(stats["lengths"].host_upload_bytes, 8);
        }
        assert_eq!(stats["blocks"].host_upload_bytes, (pages * 4) as u64);
    }
    Ok(())
}

#[test]
fn reject_incompatible_query_groups_before_allocating() -> anyhow::Result<()> {
    let (store, _) = setup()?;
    let compile = |count, region| {
        store
            .compile_bound_rows(
                ReplicaLayout {
                    queries: count,
                    ..LAYOUT
                },
                region,
                InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
                0,
                false,
            )
            .err()
            .expect("invalid layout")
    };
    let rules = [KvVisibility::default()];
    for count in [0, 3, usize::MAX] {
        let err = compile(count, bank(Score::Plain, None, &rules)?);
        assert!(err.to_string().contains("divisible by batch"), "{err:#}");
    }
    let err = compile(8, bank(Score::Plain, Some(3), &rules)?);
    assert!(
        err.to_string().contains("requires query width 3"),
        "{err:#}"
    );
    // Checking only the largest static extent would accept this region.
    // Each history gets four queries in this particular replica layout.
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("bank")?;
    for (name, width) in [("long", 4usize), ("short", 1)] {
        let q = g.input(
            name,
            DataType::Float32,
            vec![1.into(), 2.into(), width.into(), 2.into()],
        )?;
        let y = past.attention(&mut g.ops(), &q, None)?;
        g.output(&format!("{name}_out"), &y)?;
    }
    let graph = g.finish()?;
    let bank = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 32768.try_into()?,
    };
    let graph = NativeStateGraph::new(graph, &[bank]).map_err(anyhow::Error::msg)?;
    let mut regions = graph
        .partition_kv_rows()
        .expect("valid independent readers")
        .regions;
    assert_eq!(regions.len(), 1);
    let err = compile(8, regions.pop().unwrap().0);
    assert!(
        err.to_string().contains("requires query width 1"),
        "{err:#}"
    );
    let err = compile(8, super::region()?);
    assert!(
        err.to_string().contains("one table row per query"),
        "{err:#}"
    );
    Ok(())
}
