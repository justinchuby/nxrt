//! Two flattened queries read different live prefixes of the same frozen fork.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility, NativeKvInput};

const EDGE: usize = 32 * 1024;

#[test]
fn replica_declines_independent_reader_lengths_before_allocating_bindings() -> anyhow::Result<()> {
    let (store, _) = setup()?;
    let g = fixture_with_length()?;
    let region = KvRowRegion::probe(&g, fixture_binding(&g, 16)).unwrap();
    let err = store
        .compile_bound_rows(LAYOUT, region, InferenceSession::builder(), 1, false)
        .err()
        .expect("independent valid lengths");
    assert!(format!("{err:#}").contains("nonpad_kv_seqlen"), "{err:#}");
    Ok(())
}

#[derive(Clone, Copy)]
enum Scores {
    Plain,
    Rows {
        dtype: DataType,
        distinct: bool,
    },
    Explicit {
        shared_bias: bool,
    },
    Chunks {
        size: usize,
        global: bool,
        holes: bool,
    },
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
    let mut operands = Vec::new();
    if let Scores::Rows { dtype, distinct } = scores {
        for name in ["a", "b"].into_iter().take(1 + usize::from(distinct)) {
            operands.push(g.input(name, dtype, vec![length])?);
        }
    }
    let chunk = if let Scores::Chunks { size, holes, .. } = scores {
        let keep = if holes {
            Some(g.input(
                "keep",
                DataType::Bool,
                vec![1.into(), 2.into(), 1.into(), length],
            )?)
        } else {
            None
        };
        Some(
            nxrt_mobius::nn::ChunkedAttentionMask::new(size)?.same_chunk_for_history(
                &mut g.ops(),
                &q,
                &next,
                keep.as_ref(),
            )?,
        )
    } else {
        None
    };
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
            Scores::Rows { distinct, .. } => Some(operands[if distinct { i } else { 0 }].clone()),
            Scores::Chunks { global: true, .. } if i == 1 => None,
            Scores::Chunks { .. } => chunk.clone(),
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
        capacity: (EDGE + 2).try_into()?,
    };
    if matches!(scores, Scores::Chunks { .. }) {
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
    assert_eq!(reader.runs_per_batch(), 1);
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
        assert_eq!(stats["q"].host_upload_bytes, 32);
        assert!(!stats.contains_key("q1"));
        if distinct {
            assert_eq!(stats["context1"].host_download_bytes, 32);
        } else {
            assert!(!stats.contains_key("context1"));
            assert_eq!(stats["context"].host_download_bytes, 32);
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
fn two_slots_span_a_32k_boundary() -> anyhow::Result<()> {
    boundary(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_reads_committed_32k_bank() -> anyhow::Result<()> {
    boundary(Some(metal()?))
}

fn boundary(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    use nxrt_engine::native_decode::PagedChunk;
    let store = PagedKvStore::new(PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 16,
            dtype: KvDType::F32,
        },
        EDGE / 16 + 2,
    ))?;
    let seed = region_with([Some(0); 2], [1.; 2], [None; 2], Scores::Plain)?;
    let session = store.bind(
        StateProgram::select(seed, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    );
    let head = store.start()?;
    let row = [
        ("q", &[0.; 4][..]),
        ("k", &[0.; 2][..]),
        ("v", &[1., -1.][..]),
    ];
    let pin = session
        .bind_batch(&[PagedChunk {
            handle: &head,
            expected: &head.version()?,
            steps: &vec![KvRowInputs::unmasked(&row); EDGE - 1],
        }])?
        .stage()?
        .pop()
        .unwrap()
        .staged?
        .publish_prefix((EDGE - 1).try_into()?)?;
    let region = region_with(
        [None, Some(1)],
        [1.; 2],
        [None; 2],
        Scores::Chunks {
            size: 16,
            global: false,
            holes: false,
        },
    )?;
    let mut reader = store.compile_bound_rows(
        ReplicaLayout {
            blocks: EDGE / 16 + 2,
            blocks_per_sequence: EDGE / 16 + 1,
            ..LAYOUT
        },
        region,
        InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
        632,
        false,
    )?;
    let values = [[17., -17.], [7., -7.]];
    let rows = values.each_ref().map(|v| [row[0], row[1], ("v", &v[..])]);
    let (mut staged, writes) = reader.stage_chunks([(
        reserve(&head),
        rows.each_ref().map(|r| KvRowInputs::unmasked(r)),
    )])?;
    let pending = staged.pop().unwrap();
    assert_eq!(writes.pages, 2);
    assert_eq!(writes.kv_bytes, 17 * 16);
    // Uniform scores. The last query of a chunk sees 16 or 2 keys.
    // The next query sees only itself despite sharing the final fork.
    let both = |x: f32| vec![x, -x, x, -x];
    assert_eq!(
        pending.contexts(),
        &[vec![both(2.), both(9.)], vec![both(7.), both(7.)]]
    );
    let accepted = pending.publish_prefix(1.try_into()?)?;
    assert_eq!(accepted.get().rows(), EDGE);
    assert_eq!(pin.get().rows(), EDGE - 1);
    assert_eq!(store.live_page_counts()?, (EDGE / 16 + 1, EDGE / 16 - 1));
    drop(pin);

    // A global sibling still needs the entire prefix. Measure the upload
    // against two independent graph inputs fed the exact same bias bytes.
    let biases = [EDGE + 1, EDGE + 2].map(|n| {
        let mut bias = vec![f32::NEG_INFINITY; n];
        bias[0] = 0.;
        bias[n - 1] = 0.;
        bias
    });
    let masks = biases.each_ref().map(|b| {
        let mask = KvRowMask::Additive([1, 1, 1, b.len()], b);
        [("a", mask), ("b", mask)]
    });
    for distinct in [true, false] {
        let input_count = 1 + usize::from(distinct);
        let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
            rows: &rows[i],
            masks: &masks[i][..input_count],
        });
        let region = region_with(
            [Some(0), None],
            [0.25, 0.5],
            [None; 2],
            Scores::Rows {
                dtype: DataType::Float32,
                distinct,
            },
        )?;
        let mut reader = store.compile_bound_rows(
            ReplicaLayout {
                blocks: EDGE / 16 + 1,
                blocks_per_sequence: EDGE / 16 + 1,
                ..LAYOUT
            },
            region,
            InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
            2 * 1024 * 1024,
            false,
        )?;
        let (pending, _) = reader.stage_chunks([(reserve(&head), feeds)])?;
        assert_eq!(
            pending[0].contexts(),
            &[vec![both(17.), both(9.)], vec![both(7.), both(4.)]]
        );
        let mut mask_bytes = 0;
        let mut lengths = 0;
        for (name, stats) in reader.binding_transfers() {
            if name.starts_with("mask") {
                mask_bytes += stats.host_upload_bytes;
            } else if name == "lengths" {
                lengths += stats.host_upload_bytes;
            }
        }
        assert_eq!(mask_bytes, (input_count * 2 * (EDGE + 16) * 4) as u64);
        assert_eq!(lengths, if distinct { 0 } else { 16 });
    }
    super::groups::long_bank(&store, accepted.get(), plugin)?;
    assert_eq!(&head.version()?, accepted.version());
    Ok(())
}

#[test]
fn projected_pages_preserve_logical_history() -> anyhow::Result<()> {
    projected_pages(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_projected_pages_preserve_logical_history() -> anyhow::Result<()> {
    projected_pages(Some(metal()?))
}

fn projected_pages(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for token in 1..=31 {
        append(&cpu, &head, token as f32)?;
    }
    let prefix = head.pin()?;
    let placement = || match &plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let rows = [32., 33.].map(|x| [x, 1.]);
    let values = [32., 33.].map(|x| [x, -x]);
    let inputs: [_; 2] =
        std::array::from_fn(|i| [("q", &[0.; 4][..]), ("k", &rows[i]), ("v", &values[i])]);
    // On each head, give the old pages and the two live pages different
    // patterns. The second head of the last query is fully masked.
    let keeps = [32, 33].map(|n| {
        let mut bits = vec![0; n * 2];
        bits[n - 1] = 1;
        bits[2 * n - 2] = 1;
        bits
    });
    let biases = [32, 33].map(|n| {
        let mut values = vec![f32::NEG_INFINITY; n];
        values[n - 1] = 0.;
        values
    });
    let masks: [_; 2] = std::array::from_fn(|i| {
        [
            ("keep", KvRowMask::Boolean([1, 2, 1, 32 + i], &keeps[i])),
            ("bias", KvRowMask::Additive([1, 1, 1, 32 + i], &biases[i])),
        ]
    });
    // Both queries share one final history but need different slices.
    // A global sibling must retain the first page, even for aligned chunks.
    for (scores, left, width, mask_count) in [
        (Scores::Plain, [Some(2), Some(0)], 2, 0),
        (
            Scores::Chunks {
                size: 16,
                global: false,
                holes: false,
            },
            [None, Some(1)],
            1,
            0,
        ),
        (
            Scores::Chunks {
                size: 3,
                global: false,
                holes: false,
            },
            [None, Some(1)],
            2,
            0,
        ),
        (
            Scores::Chunks {
                size: 16,
                global: false,
                holes: true,
            },
            [None, Some(1)],
            1,
            1,
        ),
        (
            Scores::Chunks {
                size: 16,
                global: true,
                holes: false,
            },
            [None; 2],
            3,
            0,
        ),
        (
            Scores::Explicit { shared_bias: true },
            [Some(2), Some(0)],
            2,
            2,
        ),
    ] {
        let region = || region_with(left, [1., 0.5], [None; 2], scores);
        let reference = store.bind(
            StateProgram::select(region()?, &[&CpuExecutionProvider::new()?])?
                .program
                .unwrap(),
        );
        let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
            rows: &inputs[i],
            masks: &masks[i][..mask_count],
        });
        let layout = ReplicaLayout {
            blocks: width.max(2),
            blocks_per_sequence: width,
            ..LAYOUT
        };
        for bound in [false, true] {
            let mut reader = if bound {
                // A large caller ceiling must not reserve full-capacity masks
                // or page pools for a provably bounded reader.
                let ceiling = if width == 3 {
                    layout
                } else {
                    ReplicaLayout {
                        blocks: 2048,
                        blocks_per_sequence: 2048,
                        ..LAYOUT
                    }
                };
                let limit = if width == 1 && mask_count == 0 {
                    632
                } else {
                    2048
                };
                store.compile_bound_rows(ceiling, region()?, placement(), limit, false)?
            } else {
                store
                    .host_replica(layout, &HostTensorAllocator::standalone())?
                    .compile_rows(region()?, placement())?
            };
            let head = prefix.fork();
            let branch = prefix.fork();
            let (mut chunks, writes) = reader.stage_chunks([(reserve(&head), feeds)])?;
            let chunk = chunks.pop().unwrap();
            assert_eq!(writes.pages, width.max(2));
            let copied = if width == 3 { 33 } else { 17 };
            assert_eq!(writes.kv_bytes, copied * 16);
            for (actual, feed) in chunk.contexts().iter().zip(feeds) {
                let expected = reference.stage(reserve(&branch), feed)?.publish()?.contexts;
                assert_eq!(actual.len(), 2);
                for (got, want) in actual.iter().zip(expected) {
                    assert_eq!(got.len(), 4);
                    assert!(
                        got.iter().zip(&want).all(|(x, y)| (x - y).abs() < 5e-5),
                        "{got:?} vs {want:?}"
                    );
                }
            }
            if bound {
                let stats = reader
                    .binding_transfers()
                    .collect::<std::collections::HashMap<_, _>>();
                if width == 1 && mask_count == 0 {
                    assert_eq!(stats["lengths"].host_upload_bytes, 16);
                    assert!(!stats.contains_key("mask"));
                }
                if matches!(scores, Scores::Chunks { global: false, .. })
                    && (width > 1 || mask_count > 0)
                {
                    assert_eq!(stats["lengths"].host_upload_bytes, 16);
                    assert!(stats.contains_key("mask"));
                    assert!(!stats.contains_key("mask1"));
                }
                if width == 2 && mask_count == 2 {
                    assert_eq!(stats["mask"].host_upload_bytes, 2 * 2 * 32);
                    assert_eq!(stats["mask1"].host_upload_bytes, 2 * 32 * 4);
                }
                if width == 3 {
                    assert_eq!(stats["mask"].host_upload_bytes, 2 * 48);
                    assert_eq!(stats["lengths"].host_upload_bytes, 16);
                }
            }
            let accepted = chunk.publish_prefix(1.try_into()?)?;
            assert_eq!(accepted.get().rows(), 32);
            let full = accepted.get().export()?;
            assert_eq!(full.layers[0].value[0], 1.);
            assert_eq!(full.layers[0].value[62], 32.);
            assert_eq!(prefix.get().rows(), 31);
        }
    }
    let mut reader = store.compile_bound_rows(
        LAYOUT,
        region_with([Some(1), None], [1.; 2], [None; 2], Scores::Plain)?,
        placement(),
        2048,
        false,
    )?;
    let before = store.live_page_counts()?;
    let err = reader
        .stage_chunks([(
            reserve(&head),
            inputs.each_ref().map(|r| KvRowInputs::unmasked(r)),
        )])
        .err()
        .expect("global sibling needs three pages");
    assert!(
        err.to_string().contains("increase blocks_per_sequence"),
        "{err:#}"
    );
    assert_eq!(store.live_page_counts()?, before);
    Ok(())
}

#[test]
fn score_edges_share_only_equivalent_staging() -> anyhow::Result<()> {
    exercise_shared(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_shared_scores_match_sequential_attention() -> anyhow::Result<()> {
    exercise_shared(Some(metal()?))
}

fn exercise_shared(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let prefix = append(&cpu, &head, 1.)?;
    let rows = [3., 9.].map(|x| [x, 1.]);
    let values = [3., 9.].map(|x| [x, -x]);
    let inputs: [_; 2] = std::array::from_fn(|i| {
        [
            ("q", &[0., 0., 1., 0.][..]),
            ("k", &rows[i]),
            ("v", &values[i]),
        ]
    });
    // One score input can feed two different windows in either order.
    // Serial readers reuse a scratch slot, but must refresh different rows.
    for (left, serial, distinct) in [
        ([Some(0), None], false, false),
        ([None, Some(1)], false, false),
        ([None; 2], false, false),
        ([None; 2], true, false),
        ([Some(0), None], true, false),
        ([None; 2], true, true),
        ([None; 2], false, true),
    ] {
        for dtype in [DataType::Bool, DataType::Float32] {
            let scores = Scores::Rows { dtype, distinct };
            let scales = if serial { [0.25; 2] } else { [0.25, 0.5] };
            let region = || region_with(left, scales, [Some(0.8); 2], scores);
            let reference = store.bind(
                StateProgram::select(region()?, &[&CpuExecutionProvider::new()?])?
                    .program
                    .unwrap(),
            );
            let left_differs = left[0] != left[1];
            let lengths = !serial && !distinct && left_differs;
            let row_bytes = 2 * 32 * if dtype == DataType::Bool { 1 } else { 4 };
            let ports = 1 + usize::from(distinct && !serial);
            let budget = 768
                + 16
                + 32
                + 32 * if serial { 1 } else { 2 }
                + 16 * usize::from(lengths)
                + row_bytes * ports;
            let placement = || match &plugin {
                Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
                None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
            };
            let shared_windows = serial && !distinct && left_differs;
            // Exactly enough space for the second context and two lengths,
            // one byte below that threshold, and the original serial budget.
            let extra = if shared_windows {
                &[0, 47, 48][..]
            } else {
                &[0][..]
            };
            for limit in std::iter::once(None).chain(extra.iter().map(|n| Some(budget + n))) {
                let combined = shared_windows && limit.is_none_or(|n| n == budget + 48);
                let mut reader = if let Some(limit) = limit {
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
                for flip in [false, true] {
                    let make = |n, alternate| {
                        let shape = [1, 1, 1, n];
                        match (dtype, alternate) {
                            (DataType::Bool, false) => KvRowMask::Boolean(shape, &[1, 0, 1][..n]),
                            (DataType::Bool, true) => KvRowMask::Boolean(shape, &[0, 1, 0][..n]),
                            (_, false) => {
                                KvRowMask::Additive(shape, &[1., f32::NEG_INFINITY, 0.][..n])
                            }
                            (_, true) => KvRowMask::Additive(shape, &[-1., 0.5, -2.][..n]),
                        }
                    };
                    let masks = [2, 3].map(|n| [("a", make(n, flip)), ("b", make(n, !flip))]);
                    let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
                        rows: &inputs[i],
                        masks: &masks[i][..1 + usize::from(distinct)],
                    });
                    let branch = prefix.fork();
                    let (chunks, _) = reader.stage_chunks([(reserve(&head), feeds)])?;
                    for (actual, feed) in chunks[0].contexts().iter().zip(feeds) {
                        let expected = reference.stage(reserve(&branch), feed)?.publish()?.contexts;
                        assert_eq!(actual.len(), 2);
                        for (got, want) in actual.iter().zip(expected) {
                            assert!(
                                got.iter().zip(&want).all(|(x, y)| (x - y).abs() < 3e-5),
                                "{dtype:?} {left:?} serial={serial} distinct={distinct}: {got:?} vs {want:?}"
                            );
                        }
                    }
                }
                let runs = if serial && (distinct || left_differs) && !combined {
                    2
                } else {
                    1
                };
                assert_eq!(reader.runs_per_batch(), runs);
                if limit.is_some() {
                    let stats = reader
                        .binding_transfers()
                        .collect::<std::collections::HashMap<_, _>>();
                    assert_eq!(stats["q"].host_upload_bytes, 64);
                    assert_eq!(stats.contains_key("lengths"), lengths || combined);
                    let masks: Vec<_> = stats
                        .iter()
                        .filter(|(k, _)| k.starts_with("mask"))
                        .collect();
                    assert_eq!(masks.len(), ports);
                    let transfers = 1 + usize::from(distinct || shared_windows && !combined);
                    assert_eq!(
                        masks.iter().map(|(_, v)| v.host_upload_bytes).sum::<u64>(),
                        (2 * transfers * row_bytes) as u64
                    );
                }
            }
        }
    }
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
