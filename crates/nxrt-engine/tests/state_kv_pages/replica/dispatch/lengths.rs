//! Two flattened queries read different live prefixes of the same frozen fork.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility, NativeKvInput};

enum Scores {
    Plain,
    Explicit { shared_bias: bool },
    SameChunk,
}

fn region_with(
    left: [Option<i64>; 2],
    scale: [f32; 2],
    caps: [Option<f32>; 2],
    scores: Scores,
) -> anyhow::Result<KvRowRegion> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 40,
        max_inline_bytes: 512,
    });
    let past = g.kv_state_input("history")?;
    let mut row = |name, heads: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), heads.into(), 1.into(), 2.into()],
        )
    };
    let q = row("q", 2)?;
    let k = row("k", 1)?;
    let v = row("v", 1)?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    let length = g.symbol("length")?;
    for i in 0..2 {
        let rule = KvAttentionOptions {
            visibility: KvVisibility {
                causal: true,
                left: left[i],
                right: None,
            },
            scale: Some(scale[i]),
            softcap: caps[i],
        };
        let mask = match scores {
            Scores::Plain => None,
            Scores::SameChunk if i == 1 => None,
            Scores::SameChunk => Some(
                nxrt_mobius::nn::ChunkedAttentionMask::new(3)?.same_chunk_for_history(
                    &mut g.ops(),
                    &q,
                    &next,
                    None,
                )?,
            ),
            Scores::Explicit { shared_bias } => {
                let (name, dtype) = [("keep", DataType::Bool), ("bias", DataType::Float32)][i];
                let heads = if i == 1 && shared_bias {
                    1.into()
                } else {
                    g.symbol(name)?
                };
                Some(g.input(name, dtype, vec![1.into(), heads, 1.into(), length])?)
            }
        };
        let y = next.attention_with_options(&mut g.ops(), &q, rule, mask.as_ref())?;
        g.output(&format!("y{i}"), &y)?;
    }
    g.kv_state_output("next", &next)?;
    let graph = g.finish()?;
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 64.try_into()?,
    };
    if matches!(scores, Scores::SameChunk) {
        // Computed rules use the invocation proof for their helper nodes.
        let plan =
            nxrt_ir::state::NativeStateGraph::new(graph, &[input]).map_err(anyhow::Error::msg)?;
        let mut partition = plan.partition_kv_rows().expect("same-chunk reader");
        assert_eq!(partition.regions.len(), 1);
        return Ok(partition.regions.pop().unwrap().0);
    }
    Ok(KvRowRegion::native(&graph, input)
        .map_err(anyhow::Error::msg)?
        .expect("two aligned readers"))
}

fn check(
    plugin: Option<Arc<PluginExecutionProvider>>,
    left: [Option<i64>; 2],
    scales: [f32; 2],
    caps: [Option<f32>; 2],
    bound: bool,
) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let original = append(&cpu, &head, 1.)?;
    let region = region_with(left, scales, caps, Scores::Plain)?;
    let placement = match &plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let distinct = left[0] != left[1] || scales[0] != scales[1] || caps[0] != caps[1];
    let mut reader = if bound {
        // Two pools, block table, shared lengths, one Q and one or two outputs.
        let limit = 768 + 16 + 16 + 32 + if distinct { 64 } else { 32 };
        store.compile_bound_rows(LAYOUT, region, placement, limit, false)?
    } else {
        store
            .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
            .compile_rows(region, placement)?
    };
    if plugin.is_some() {
        assert!(
            reader.graph().num_nodes() > 0
                && reader.graph().nodes().values().all(is_plugin_fused_node)
        );
    }
    let rows = [3., 9.].map(|x| [x, 1.]);
    let values = [3., 9.].map(|x| [x, -x]);
    let feeds: [_; 2] = std::array::from_fn(|i| {
        [
            ("q", &[0., 0., 1., 0.][..]),
            ("k", &rows[i]),
            ("v", &values[i]),
        ]
    });
    let (chunks, _) = reader.stage_chunks([(
        reserve(&head),
        feeds.each_ref().map(|r| KvRowInputs::unmasked(r)),
    )])?;
    assert_eq!(&head.version()?, original.version());
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].contexts().len(), 2);
    for (i, contexts) in chunks[0].contexts().iter().enumerate() {
        assert_eq!(contexts.len(), 2);
        let history = &[1f32, 3., 9.][..i + 2];
        for (index, context) in contexts.iter().enumerate() {
            let start = left[index].map_or(0, |n| (i + 1).saturating_sub(n as usize));
            let visible = &history[start..];
            let weight = |v: f32| {
                let score = v * scales[index];
                caps[index]
                    .map_or(score, |cap| cap * (score / cap).tanh())
                    .exp()
            };
            let x = visible.iter().sum::<f32>() / visible.len() as f32;
            let y = visible.iter().map(|&v| v * weight(v)).sum::<f32>()
                / visible.iter().map(|&v| weight(v)).sum::<f32>();
            assert_eq!(context.len(), 4);
            for (actual, expected) in context.iter().zip([x, -x, y, -y]) {
                assert!(
                    (actual - expected).abs() < 3e-5,
                    "row {i}, reader {index}: {context:?} vs {x}, {y}"
                );
            }
        }
    }
    // Two readers share one INT64 per position even across different windows.
    let stats = reader
        .binding_transfers()
        .collect::<std::collections::HashMap<_, _>>();
    if !bound {
        assert!(stats.is_empty());
    } else {
        assert_eq!(stats["lengths"].host_upload_bytes, 2 * 8);
        assert!(!stats.contains_key("mask"));
        if distinct {
            assert_eq!(stats["q"].host_upload_bytes, 32);
            assert!(!stats.contains_key("q1"));
            assert_eq!(stats["context1"].host_download_bytes, 32);
        } else {
            assert_eq!(stats["q"].host_upload_bytes, 64);
            assert!(!stats.contains_key("context1"));
        }
    }
    Ok(())
}

#[test]
fn compact_prefixes_and_distinct_windows_preserve_scores() -> anyhow::Result<()> {
    exercise_policies(None)
}

fn exercise_policies(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    for bound in [false, true] {
        for (left, scales, caps) in [
            ([Some(1); 2], [0.25; 2], [Some(1.); 2]),
            ([Some(1), Some(0)], [0.25; 2], [Some(1.); 2]),
            ([None; 2], [0.25, 0.5], [Some(1.), None]),
            ([None, Some(1)], [0.25, 0.5], [None, Some(2.)]),
        ] {
            check(plugin.clone(), left, scales, caps, bound)?;
        }
    }
    Ok(())
}

#[test]
fn computed_rules_decline_before_replica_allocation() -> anyhow::Result<()> {
    let (store, _) = setup()?;
    let region = region_with([None; 2], [1.; 2], [None; 2], Scores::SameChunk)?;
    let error = store
        .compile_bound_rows(LAYOUT, region, InferenceSession::builder(), 0, false)
        .err()
        .expect("no lowering for computed rules in this bridge");
    let message = error.to_string();
    assert!(
        message.contains("SameChunk") && message.contains("InvocationSession"),
        "{message}"
    );
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn per_head_visibility_and_bias_match_sequential_attention() -> anyhow::Result<()> {
    exercise_scores(None)
}

fn exercise_scores(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let prefix = append(&cpu, &head, 1.)?;
    let placement = || match &plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let rows = [3., 9.].map(|x| [x, 1.]);
    let values = [3., 9.].map(|x| [x, -x]);
    let inputs: [_; 2] = std::array::from_fn(|i| {
        [
            ("q", &[0., 0., 1., 0.][..]),
            ("k", &rows[i]),
            ("v", &values[i]),
        ]
    });
    for shared_bias in [true, false] {
        let region = || {
            region_with(
                [None, Some(1)],
                [0.25, 0.5],
                [None, Some(1.)],
                Scores::Explicit { shared_bias },
            )
        };
        let reference = store.bind(
            StateProgram::select(region()?, &[&CpuExecutionProvider::new()?])?
                .program
                .unwrap(),
        );
        // Pools, table, shared Q, two contexts, Boolean and FP32 bindings.
        let bias_heads = if shared_bias { 1 } else { 2 };
        let limit = 768 + 16 + 32 + 64 + 2 * 32 * (2 + 4 * bias_heads);
        let err = store
            .compile_bound_rows(LAYOUT, region()?, placement(), limit - 1, false)
            .err()
            .expect("budget must cover the head axis and element width");
        assert!(
            format!("{err:#}").contains(&format!("{limit} binding bytes")),
            "{err:#}"
        );
        for bound in [false, true] {
            let mut reader = if bound {
                store.compile_bound_rows(LAYOUT, region()?, placement(), limit, false)?
            } else {
                store
                    .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
                    .compile_rows(region()?, placement())?
            };
            if plugin.is_some() {
                assert!(
                    reader.graph().num_nodes() > 0
                        && reader.graph().nodes().values().all(is_plugin_fused_node)
                );
            }
            let hidden = f32::NEG_INFINITY;
            for flip in [false, true] {
                // Alternate between broadcast and per-head operands on
                // the same bindings. The last head can be fully hidden.
                let h = if flip { 1 } else { 2 };
                let n = if flip { 2 } else { 1 };
                let b = if shared_bias { 1 } else { n };
                let bias = [100., -0.5, 0.7, 0., hidden, hidden];
                let masks = [
                    [
                        (
                            "keep",
                            KvRowMask::Boolean([1, h, 1, 2], &[1, 0, 0, 1][..2 * h]),
                        ),
                        ("bias", KvRowMask::Additive([1, 1, 1, 2], &[0.5, -1.])),
                    ],
                    [
                        (
                            "keep",
                            KvRowMask::Boolean([1, n, 1, 3], &[1, 0, 1, 0, 0, 0][..3 * n]),
                        ),
                        ("bias", KvRowMask::Additive([1, b, 1, 3], &bias[..3 * b])),
                    ],
                ];
                let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
                    rows: &inputs[i],
                    masks: &masks[i],
                });
                let branch = prefix.fork();
                let (chunks, _) = reader.stage_chunks([(reserve(&head), feeds)])?;
                assert_eq!(chunks[0].contexts().len(), 2);
                for (actual, feed) in chunks[0].contexts().iter().zip(feeds) {
                    let expected = reference.stage(reserve(&branch), feed)?.publish()?.contexts;
                    assert_eq!(actual.len(), 2);
                    for (got, want) in actual.iter().zip(expected) {
                        assert_eq!(got.len(), 4);
                        assert!(
                            got.iter().zip(&want).all(|(x, y)| (x - y).abs() < 3e-5),
                            "{got:?} vs {want:?}"
                        );
                    }
                }
                assert_eq!(&head.version()?, prefix.version());
            }
            if bound {
                let stats = reader
                    .binding_transfers()
                    .collect::<std::collections::HashMap<_, _>>();
                assert!(!stats.contains_key("lengths"));
                assert_eq!(stats["mask"].host_upload_bytes, 2 * 2 * 32 * 2);
                assert_eq!(
                    stats["mask1"].host_upload_bytes,
                    2 * 2 * 32 * 4 * bias_heads as u64
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_per_head_visibility_and_bias_match_sequential_attention() -> anyhow::Result<()> {
    exercise_scores(Some(metal()?))
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_compact_prefixes_preserve_window_and_scores() -> anyhow::Result<()> {
    exercise_policies(Some(metal()?))
}
