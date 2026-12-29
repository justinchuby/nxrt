//! Several query positions share one history and one block table row.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility, NativeKvInput, NativeStateGraph};

#[derive(Clone, Copy, Debug)]
enum Score {
    Plain,
    Padding,
    Bias,
    Chunk(usize),
    Prefix,
    PaddedPrefix,
    RepeatKeep,
    RepeatBias,
}

fn bank(score: Score, fixed: Option<usize>, rules: &[KvVisibility]) -> anyhow::Result<KvRowRegion> {
    build_bank(score, fixed, rules, None)
}

// The optional chunk validity operand has two heads and either one
// static query row or the same query extent as Q.
fn build_bank(
    score: Score,
    fixed: Option<usize>,
    rules: &[KvVisibility],
    shared: Option<bool>,
) -> anyhow::Result<KvRowRegion> {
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
        Score::Prefix | Score::PaddedPrefix => {
            let keep = matches!(score, Score::PaddedPrefix)
                .then(|| g.input("keep", DataType::Bool, vec![n]))
                .transpose()?;
            Some(nxrt_mobius::nn::prefix_lm_mask(
                &mut g.ops(),
                &q,
                &source,
                15,
                keep.as_ref(),
            )?)
        }
        Score::Chunk(size) => {
            let keep = shared
                .map(|broadcast| {
                    g.input(
                        "keep",
                        DataType::Bool,
                        vec![
                            1.into(),
                            2.into(),
                            if broadcast { 1.into() } else { width },
                            n,
                        ],
                    )
                })
                .transpose()?;
            Some(
                nxrt_mobius::nn::ChunkedAttentionMask::new(size)?.same_chunk_for_history(
                    &mut g.ops(),
                    &q,
                    &source,
                    keep.as_ref(),
                )?,
            )
        }
        Score::RepeatKeep | Score::RepeatBias => {
            let dtype = if matches!(score, Score::RepeatKeep) {
                DataType::Bool
            } else {
                DataType::Float32
            };
            let input = g.input("scalar", dtype, vec![2.into(), width, 1.into()])?;
            Some(source.broadcast_mask(&mut g.ops(), &q, &input)?)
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
fn compact_padding_skips_only_fully_hidden_pages_and_rechecks_every_read() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..49 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = append(&cpu, &head, 49.)?;
    let dense = ReplicaLayout {
        batch: 1,
        queries: 2,
        blocks: 4,
        blocks_per_sequence: 4,
    };
    let small = ReplicaLayout {
        blocks: 2,
        blocks_per_sequence: 2,
        ..dense
    };
    let plan = || bank(Score::Padding, Some(2), &[KvVisibility::default()]);
    let mut reference = boundary_reader(&store, None, dense, plan()?, 4096)?;
    let q = [("q", &[0.; 8][..])];
    for mut reader in [
        boundary_reader(&store, None, small, plan()?, 4096)?,
        store
            .host_replica(small, &HostTensorAllocator::standalone())?
            .compile_rows(
                plan()?,
                InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
            )?,
    ] {
        for keys in [&[0, 15, 48][..], &[17, 36], &[48], &[], &[0, 15, 48]] {
            let mut keep = [0; 49];
            for &key in keys {
                keep[key] = 1;
            }
            let masks = [("keep", KvRowMask::padding(&keep))];
            let batch = [(
                pin.get(),
                KvRowInputs {
                    rows: &q,
                    masks: &masks,
                },
            )];
            let (out, writes) = reader.read(&batch)?;
            assert_eq!(out.contexts, reference.read(&batch)?.0.contexts);
            if keys.len() == 3 {
                assert_eq!(writes.kv_bytes, 17 * 16);
            }
            let all = [("keep", KvRowMask::padding(&[1; 49]))];
            let err = reader
                .read(&[(
                    pin.get(),
                    KvRowInputs {
                        rows: &q,
                        masks: &all,
                    },
                )])
                .unwrap_err();
            assert!(err.to_string().contains("blocks_per_sequence"), "{err:#}");
            assert_eq!(reader.read(&batch)?.1, ReplicaWrites::default());
        }
    }
    Ok(())
}

#[test]
fn compact_windows_intersect_each_query_before_counting_pages() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=49 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let layout = |pages| ReplicaLayout {
        blocks: pages,
        blocks_per_sequence: pages,
        queries: 2,
        batch: 1,
    };
    let window = KvVisibility {
        causal: true,
        left: Some(16),
        right: None,
    };
    let plan = || bank(Score::Bias, Some(2), &[window]);
    let mut narrow = boundary_reader(&store, None, layout(2), plan()?, 4096)?;
    let mut full = boundary_reader(&store, None, layout(4), plan()?, 4096)?;
    // Key 31 is inside query zero's window, but only query one requests
    // it. Neither actually reads it, so the page at 16 can be skipped.
    let runs: [&[std::ops::Range<usize>]; 4] = [&[32..33, 47..48], &[31..32, 48..49], &[], &[]];
    let shape = [1, 2, 2, 49];
    let mask = nxrt_ir::state::KvRangeMask::new(DataType::Float32, shape, &runs)
        .map_err(anyhow::Error::msg)?;
    let mut bias = [f32::NEG_INFINITY; 4 * 49];
    for key in [32, 47, 49 + 31, 49 + 48] {
        bias[key] = 0.;
    }
    let rows = [("q", &[0.; 8][..])];
    for value in [KvRowMask::Ranges(mask), KvRowMask::Additive(shape, &bias)] {
        let masks = [("bias", value)];
        let batch = [(
            pin.get(),
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        )];
        let (out, writes) = narrow.read(&batch)?;
        assert_eq!(out, full.read(&batch)?.0);
        assert_eq!(out.contexts[0][0], [40.5, -40.5, 49., -49., 0., 0., 0., 0.]);
        assert_eq!(
            writes.kv_bytes,
            if matches!(value, KvRowMask::Ranges(_)) {
                17 * 16
            } else {
                0
            }
        );
    }
    bias[31] = 0.;
    let masks = [("bias", KvRowMask::Additive(shape, &bias))];
    let err = narrow
        .read(&[(
            pin.get(),
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        )])
        .unwrap_err();
    assert!(
        err.to_string().contains("more than 2 visible pages"),
        "{err:#}"
    );
    Ok(())
}

#[test]
fn compact_windows_preserve_query_alignment_or_keep_the_full_lane() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let history = |base: f32| -> anyhow::Result<_> {
        let head = store.start()?;
        for i in 1..49 {
            append(&cpu, &head, base + i as f32)?;
        }
        append(&cpu, &head, base + 49.)
    };
    let pin = history(0.)?;
    let other = history(100.)?;
    let causal = KvVisibility {
        causal: true,
        ..Default::default()
    };
    let plan = || bank(Score::Padding, Some(2), &[KvVisibility::default(), causal]);
    let layout = |batch, blocks, columns| ReplicaLayout {
        batch,
        queries: 2 * batch,
        blocks,
        blocks_per_sequence: columns,
    };
    let mut reader = boundary_reader(&store, None, layout(1, 2, 2), plan()?, 4096)?;
    let mut full = boundary_reader(&store, None, layout(1, 4, 4), plan()?, 4096)?;
    let rows = [("q", &[0.; 8][..])];
    let hidden = [("keep", KvRowMask::padding(&[0; 49]))];
    let empty = [(
        pin.get(),
        KvRowInputs {
            rows: &rows,
            masks: &hidden,
        },
    )];
    let (zero, writes) = reader.read(&empty)?;
    assert_eq!(zero, full.read(&empty)?.0);
    assert_eq!(writes.kv_bytes, 0);

    // Keeping the last page preserves the boundary between the two queries.
    let runs: [&[std::ops::Range<usize>]; 1] = [&[0..1, 48..49]];
    let mask = nxrt_ir::state::KvRangeMask::new(DataType::Bool, [1, 1, 1, 49], &runs)
        .map_err(anyhow::Error::msg)?;
    let masks = [("keep", KvRowMask::Ranges(mask))];
    let sparse = (
        pin.get(),
        KvRowInputs {
            rows: &rows,
            masks: &masks,
        },
    );
    let (out, writes) = reader.read(&[sparse])?;
    assert_eq!(out, full.read(&[sparse])?.0);
    assert_eq!(writes.kv_bytes, 17 * 16);
    assert_eq!(out.contexts[0][0], [25., -25.].repeat(4));
    assert_eq!(out.contexts[0][1], [1., -1., 25., -25.].repeat(2));

    // If only the first page remains, causal query zero would lose key
    // 15 even though it is visible in both logical query rows.
    let mut keep = [0; 49];
    keep[15] = 1;
    let tail_gap = [("keep", KvRowMask::padding(&keep))];
    let shifted = (
        other.get(),
        KvRowInputs {
            rows: &rows,
            masks: &tail_gap,
        },
    );
    let error = reader.read(&[shifted]).unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("blocks_per_sequence") && message.contains("shifts reader 1 query 0"),
        "{message}"
    );
    assert_eq!(reader.read(&[sparse])?.1, ReplicaWrites::default());

    // The table has four columns per lane but the pool has only six
    // pages. Keep all four for the unsafe lane, compact just its sibling.
    let expected = full.read(&[shifted])?.0;
    assert_eq!(expected.contexts[0][1], [116., -116.].repeat(4));
    let mut batch = boundary_reader(&store, None, layout(2, 6, 4), plan()?, 8192)?;
    let (both, writes) = batch.read(&[sparse, shifted])?;
    assert_eq!(writes.pages, 6);
    assert_eq!(
        both.contexts,
        [out.contexts[0].clone(), expected.contexts[0].clone()]
    );
    let (swapped, writes) = batch.read(&[shifted, sparse])?;
    assert_eq!(writes.kv_bytes, 0);
    assert_eq!(
        swapped.contexts,
        [expected.contexts[0].clone(), out.contexts[0].clone()]
    );
    Ok(())
}

#[test]
fn mixed_reads_fit_the_pool_after_page_deduplication_and_masking() -> anyhow::Result<()> {
    mixed_reads(Score::Padding)?;
    mixed_reads(Score::Bias)
}

fn mixed_reads(score: Score) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let history = |base: f32| -> anyhow::Result<_> {
        let head = store.start()?;
        for i in 1..49 {
            append(&cpu, &head, base + i as f32)?;
        }
        append(&cpu, &head, base + 49.)
    };
    let first = history(0.)?;
    let second = history(100.)?;
    let layout = ReplicaLayout {
        batch: 2,
        queries: 2,
        blocks: 6,
        blocks_per_sequence: 4,
    };
    let plan = || bank(score, Some(1), &[KvVisibility::default()]);
    let q = [("q", &[0.; 4][..])];
    let mut keep = [0; 49];
    keep[1] = 1;
    keep[48] = 1;
    let mut three = keep;
    three[16] = 1;
    let additive = |mask: [u8; 49]| {
        let row = mask.map(|x| if x == 0 { f32::NEG_INFINITY } else { 0. });
        [row, row]
    };
    let biases = [keep, [1; 49], three].map(additive);
    let [sparse, all, masks] = match score {
        Score::Bias => biases.each_ref().map(|data| {
            [(
                "bias",
                KvRowMask::Additive([1, 2, 1, 49], data.as_flattened()),
            )]
        }),
        _ => [&keep, &[1; 49], &three].map(|row| [("keep", KvRowMask::padding(row))]),
    };
    let draft = (
        first.get(),
        KvRowInputs {
            rows: &q,
            masks: &sparse,
        },
    );
    let full = (
        first.get(),
        KvRowInputs {
            rows: &q,
            masks: &all,
        },
    );
    let verify = (second.get(), full.1);
    let mut reference = boundary_reader(
        &store,
        None,
        ReplicaLayout {
            blocks: 8,
            ..layout
        },
        plan()?,
        8192,
    )?;
    let expected = reference.read(&[draft, verify])?.0.contexts;
    assert_eq!(expected[0][0], [25.5, -25.5, 25.5, -25.5]);
    for mut reader in [
        boundary_reader(&store, None, layout, plan()?, 8192)?,
        store
            .host_replica(layout, &HostTensorAllocator::standalone())?
            .compile_rows(
                plan()?,
                InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
            )?,
    ] {
        // Both histories fit a single table row. Together they need eight
        // pages unless the two completely hidden pages are excluded.
        let (out, writes) = reader.read(&[draft, verify])?;
        assert_eq!(out.contexts, expected);
        assert_eq!((writes.pages, writes.kv_bytes), (6, (17 + 49) * 16));
        let uploaded = |reader: &nxrt_engine::native_decode::ReplicaRowSession| {
            reader
                .binding_transfers()
                .map(|(_, t)| t.host_upload_bytes)
                .sum::<u64>()
        };
        let before = uploaded(&reader);
        // Reject both an incompressible batch and one still too large
        // after dropping one page, before touching the existing replica.
        let partial = (
            first.get(),
            KvRowInputs {
                rows: &q,
                masks: &masks,
            },
        );
        for lane in [full, partial] {
            let err = reader.read(&[lane, verify]).unwrap_err();
            assert!(err.to_string().contains("7 distinct pages"), "{err:#}");
            assert_eq!(uploaded(&reader), before);
        }
        assert_eq!(reader.read(&[draft, verify])?.1, ReplicaWrites::default());
        let (reordered, writes) = reader.read(&[verify, draft])?;
        assert_eq!(
            reordered.contexts,
            [expected[1].clone(), expected[0].clone()]
        );
        assert_eq!((writes.kv_bytes, writes.cleared_bytes), (0, 0));
        // One history supplied twice needs only four pages, even with
        // different masks. Both lanes must still observe their own mask.
        let (shared, writes) = reader.read(&[draft, full])?;
        assert_eq!(shared.contexts, reference.read(&[draft, full])?.0.contexts);
        assert_eq!(writes.kv_bytes, 32 * 16);
    }
    Ok(())
}

#[test]
fn sparse_and_full_siblings_share_residency_but_not_table_width() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..49 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = append(&cpu, &head, 49.)?;
    let full = ReplicaLayout {
        batch: 1,
        queries: 1,
        blocks: 4,
        blocks_per_sequence: 4,
    };
    let small = ReplicaLayout {
        blocks_per_sequence: 2,
        ..full
    };
    let group = store
        .host_replica(full, &HostTensorAllocator::standalone())?
        .into_reader_group();
    let compile = |layout, score| {
        group.compile_rows(
            layout,
            bank(score, Some(1), &[KvVisibility::default()])?,
            InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
        )
    };
    for invalid in [
        ReplicaLayout { blocks: 2, ..small },
        ReplicaLayout {
            blocks_per_sequence: 5,
            ..full
        },
    ] {
        let err = compile(invalid, Score::Padding).err().unwrap();
        assert!(err.to_string().contains("shared 4 blocks"), "{err:#}");
    }
    let mut draft = compile(small, Score::Padding)?;
    let mut middle = compile(
        ReplicaLayout {
            blocks_per_sequence: 3,
            ..full
        },
        Score::Padding,
    )?;
    let mut verify = compile(full, Score::Plain)?;
    let mut cold = boundary_reader(
        &store,
        None,
        full,
        bank(Score::Plain, Some(1), &[KvVisibility::default()])?,
        4096,
    )?;
    drop(group);
    let q = [("q", &[0.; 4][..])];
    let mut keep = [0; 49];
    keep[1] = 1;
    keep[48] = 1;
    let mask = [("keep", KvRowMask::padding(&keep))];
    let sparse = [(
        pin.get(),
        KvRowInputs {
            rows: &q,
            masks: &mask,
        },
    )];
    let all = [(pin.get(), KvRowInputs::unmasked(&q))];
    let expected = cold.read(&all)?.0.contexts;
    for round in 0..2 {
        let (prediction, draft_writes) = draft.read(&sparse)?;
        let (actual, verify_writes) = verify.read(&all)?;
        assert_eq!(prediction.contexts[0][0], [25.5, -25.5, 25.5, -25.5]);
        assert_eq!(actual.contexts, expected);
        if round == 0 {
            assert_eq!(draft_writes.kv_bytes, 17 * 16);
            assert_eq!(verify_writes.kv_bytes, 32 * 16);
        } else {
            assert_eq!(draft_writes, ReplicaWrites::default());
            assert_eq!(verify_writes, ReplicaWrites::default());
        }
    }
    // Same batch size as the draft, different table width. The padding
    // index (slot zero) points at a page hidden by this mask.
    let mut tail = [0; 49];
    tail[48] = 1;
    let tail_mask = [("keep", KvRowMask::padding(&tail))];
    let (out, writes) = middle.read(&[(
        pin.get(),
        KvRowInputs {
            rows: &q,
            masks: &tail_mask,
        },
    )])?;
    assert_eq!(out.contexts[0][0], [49., -49., 49., -49.]);
    assert_eq!(writes.cleared_bytes, 16 * 16);
    let (again, writes) = verify.read(&all)?;
    assert_eq!(writes.kv_bytes, 16 * 16);
    assert_eq!(again.contexts, expected);
    // The first history is still pinned. A different request has no
    // right to keep its unused pages in the projected tensor.
    let other = append(&cpu, &store.start()?, 101.)?;
    let visible = [("keep", KvRowMask::padding(&[1]))];
    let (out, writes) = draft.read(&[(
        other.get(),
        KvRowInputs {
            rows: &q,
            masks: &visible,
        },
    )])?;
    assert_eq!(out.contexts[0][0], [101., -101., 101., -101.]);
    assert_eq!(writes.cleared_bytes, 48 * 16);
    let (again, writes) = verify.read(&all)?;
    assert_eq!(writes.kv_bytes, 49 * 16);
    assert_eq!(again.contexts, expected);
    assert_eq!(head.version()?, *pin.version());
    Ok(())
}

#[test]
fn padding_sharing_requires_a_static_singleton_query_axis() -> anyhow::Result<()> {
    use nxrt_ir::state::KvScoreRows;
    for fixed in [None, Some(4)] {
        for shared in [false, true] {
            let region = build_bank(
                Score::Chunk(7),
                fixed,
                &[KvVisibility::default()],
                Some(shared),
            )?;
            assert_eq!(
                region.reader_options().next().unwrap().score_rows,
                if shared {
                    KvScoreRows::SharedVisibility
                } else {
                    KvScoreRows::PerQuery
                }
            );
        }
    }
    Ok(())
}

#[test]
fn only_drop_prefix_when_all_consumers_exclude_future_keys() -> anyhow::Result<()> {
    let right = |n| KvVisibility {
        right: Some(n),
        ..Default::default()
    };
    for score in [Score::Prefix, Score::PaddedPrefix] {
        let compact = bank(score, Some(4), &[right(0)])?;
        let reader = compact.reader_options().next().unwrap();
        assert_eq!(reader.score_rows, nxrt_ir::state::KvScoreRows::Shared);
        assert_eq!(reader.score.is_some(), matches!(score, Score::PaddedPrefix));
        for pair in [[right(0), right(1)], [right(1), right(0)]] {
            let mixed = bank(score, Some(4), &pair)?;
            let sources = mixed.reader_score_sources().collect::<Vec<_>>();
            assert!(sources[0].is_some());
            assert_eq!(sources[0], sources[1]);
            assert!(
                mixed
                    .reader_options()
                    .all(|r| r.score_rows != nxrt_ir::state::KvScoreRows::Shared)
            );
        }
    }
    Ok(())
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
        KvVisibility {
            causal: false,
            left: Some(1),
            right: Some(1),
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
        Score::Chunk(16),
        Score::Prefix,
        Score::PaddedPrefix,
        Score::RepeatKeep,
        Score::RepeatBias,
    ] {
        let masks: [Vec<_>; 2] = std::array::from_fn(|i| {
            let n = [2, 17][i];
            match score {
                Score::Plain | Score::Chunk(_) | Score::Prefix => vec![],
                Score::RepeatKeep => vec![("scalar", KvRowMask::Boolean([1, 2, 4, 1], &scalar))],
                Score::RepeatBias => vec![("scalar", KvRowMask::Additive([1, 2, 4, 1], &repeated))],
                Score::Padding | Score::PaddedPrefix => {
                    vec![("keep", KvRowMask::padding(&keep[..n]))]
                }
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
            let (batch_outputs, writes) = reader.read(&batch)?;
            let outputs = batch_outputs.contexts;
            assert_eq!(writes.kv_bytes, 19 * 16);
            assert_eq!(outputs.len(), 2);
            for (i, contexts) in outputs.iter().enumerate() {
                let n = batch[i].0.rows();
                assert_eq!(contexts.len(), rules.len());
                for (local, context) in contexts.iter().enumerate() {
                    assert_eq!(context.len(), 16);
                    for lane in 0..8 {
                        // The first two causal queries in the short bank
                        // precede key zero and must return exactly zero.
                        let pos = n as i32 - 4 + (lane % 4) as i32;
                        let mut total = 0.;
                        let mut weighted = 0.;
                        for (k, &visible) in keep.iter().take(n).enumerate() {
                            // Both bounded readers start at the same key.
                            // Lookahead can expose key zero even at position -1.
                            if local != 0 {
                                let last = pos + i32::from(local == 2);
                                if !(pos - 1..=last).contains(&(k as i32)) {
                                    continue;
                                }
                            }
                            if matches!(score, Score::Prefix | Score::PaddedPrefix)
                                && k >= 15
                                && k as i32 > pos
                            {
                                continue;
                            }
                            if let Score::Chunk(size) = score
                                && k as i32 / size as i32 != pos / size as i32
                            {
                                continue;
                            }
                            if matches!(score, Score::RepeatKeep | Score::RepeatBias)
                                && scalar[lane] == 0
                            {
                                continue;
                            }
                            if matches!(score, Score::Padding | Score::PaddedPrefix) && visible == 0
                            {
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
                assert!(!ports.contains_key("mask1") && !ports.contains_key("mask2"));
                match score {
                    Score::Plain => assert!(!ports.contains_key("mask")),
                    Score::Prefix => {
                        assert_eq!(ports["ends"].host_upload_bytes, 2 * 4 * 4);
                        assert!(!ports.contains_key("mask"));
                    }
                    Score::Chunk(_) => {
                        assert!(!ports.contains_key("mask"));
                        assert_eq!(ports["bounds"].host_upload_bytes, 2 * 4 * 8);
                    }
                    Score::PaddedPrefix => {
                        assert!(!ports.contains_key("mask"));
                        assert_eq!(ports["padding"].host_upload_bytes, 2 * 32);
                        assert_eq!(ports["ends"].host_upload_bytes, 2 * 4 * 4);
                    }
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
    plugin: Option<&Arc<PluginExecutionProvider>>,
) -> anyhow::Result<()> {
    let n = pin.rows();
    assert_eq!(n, 32768);
    for (queries, local, score) in [
        (1, false, Score::Padding),
        (1, false, Score::Prefix),
        (18, false, Score::Prefix),
        // Cross an unaligned boundary eight keys before the live end.
        (18, false, Score::Chunk(n - 8)),
        (18, true, Score::Prefix),
        (18, true, Score::PaddedPrefix),
        (18, false, Score::PaddedPrefix),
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
            right: matches!(score, Score::PaddedPrefix).then_some(0),
        };
        // Even a zero-left window needs up to three pages when the
        // earliest of 18 queries falls on the last key of its page.
        let pages = if local { 3 } else { n / 16 };
        // One complete mask row already hides every unused key. A
        // multi-query bank also needs live lengths for row alignment.
        let repeated = matches!(score, Score::RepeatKeep | Score::RepeatBias);
        let prefix = matches!(score, Score::Prefix);
        let chunk = matches!(score, Score::Chunk(_));
        let length_bytes = if queries == 1 && !repeated && !prefix {
            0
        } else {
            8
        };
        let mask_bytes = match score {
            Score::Prefix => {
                if queries > 1 && !local {
                    queries * 4
                } else {
                    0
                }
            }
            Score::Chunk(_) => queries * 8,
            Score::RepeatKeep => queries * 2,
            Score::RepeatBias => queries * 2 * 4,
            _ => pages * 16,
        };
        let budget = pages * (16 * 16 + 4) + mask_bytes + length_bytes + queries * 2 * 2 * 4 * 2;
        let compile = |limit| {
            boundary_reader(
                store,
                plugin,
                layout,
                bank(score, repeated.then_some(queries), &[rule])?,
                limit,
            )
        };
        let error = compile(budget - 1).err().expect("one byte short");
        assert!(error.to_string().contains("binding bytes"), "{error:#}");
        let mut reader = compile(budget)?;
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
            masks: if prefix || chunk { &[] } else { &masks },
        };
        let (batch_outputs, writes) = reader.read(&[(pin, feeds)])?;
        let result = batch_outputs.contexts;
        assert_eq!(writes.pages, if local { 2 } else { pages });
        assert_eq!(result[0][0].len(), 2 * queries * 2);
        for (i, v) in result[0][0].chunks_exact(2).enumerate() {
            let x = if let Score::Chunk(size) = score {
                if n - queries + i % queries < size {
                    1.
                } else {
                    1. + 16. / (n - size) as f32
                }
            } else if prefix {
                if i % queries != queries - 1 {
                    1.
                } else if local {
                    17.
                } else {
                    1. + 16. / n as f32
                }
            } else if repeated {
                f32::from(visible[i]) * (1. + 16. / n as f32)
            } else if matches!(score, Score::PaddedPrefix) && !local && i % queries != queries - 1 {
                // Only the final key survives padding. It is still in the future.
                0.
            } else if local && i % queries != queries - 1 {
                1.
            } else {
                17.
            };
            if (prefix && !local && i % queries != queries - 1) || (chunk && x == 1.) {
                // The uniform denominator is no longer a power of two.
                // Summing 32753 copies of 1/32753 in FP32 gives 0.999664.
                // Including the final 17 would instead give 1 + 16/32768.
                assert!(
                    (v[0] - x).abs() < 0.00035 && (v[1] + x).abs() < 0.00035,
                    "query {i}: {v:?}"
                );
            } else {
                assert_eq!(v, [x, -x]);
            }
        }
        let stats = reader
            .binding_transfers()
            .collect::<std::collections::HashMap<_, _>>();
        if chunk {
            assert!(!stats.contains_key("mask"));
            assert_eq!(stats["bounds"].host_upload_bytes, mask_bytes as u64);
        } else if prefix {
            assert!(!stats.contains_key("mask"));
            if queries > 1 && !local {
                assert_eq!(stats["ends"].host_upload_bytes, mask_bytes as u64);
            } else {
                assert!(!stats.contains_key("ends"));
            }
        } else {
            assert_eq!(stats["mask"].host_upload_bytes, mask_bytes as u64);
        }
        if length_bytes == 0 {
            assert!(!stats.contains_key("lengths"));
        } else {
            assert_eq!(stats["lengths"].host_upload_bytes, 8);
        }
        assert_eq!(stats["blocks"].host_upload_bytes, (pages * 4) as u64);
    }
    sparse_bias_updates(store, pin, plugin)?;
    padded_chunks(store, pin, plugin)
}

// A gap of two full query strides separates two point edits on one head.
// The third edit touches the last edit across the head boundary.
fn sparse_bias_updates(
    store: &PagedKvStore,
    pin: &PagedHistory,
    plugin: Option<&Arc<PluginExecutionProvider>>,
) -> anyhow::Result<()> {
    let n = pin.rows();
    let layout = ReplicaLayout {
        blocks: n / 16,
        blocks_per_sequence: n / 16,
        queries: 3,
        batch: 1,
    };
    let mut reader = boundary_reader(
        store,
        plugin,
        layout,
        bank(Score::Bias, Some(3), &[KvVisibility::default()])?,
        2 * 1024 * 1024,
    )?;
    // Same logical 32K inputs, but only two pages plus the table,
    // projected scores, one length, queries and contexts fit the grant.
    let mut narrow = boundary_reader(
        store,
        plugin,
        ReplicaLayout {
            blocks: 2,
            blocks_per_sequence: 2,
            ..layout
        },
        bank(Score::Bias, Some(3), &[KvVisibility::default()])?,
        2 * (16 * 16 + 4) + 6 * 32 * 4 + 8 + 3 * 32,
    )?;
    let mut uploaded = 0;
    let mut bias = vec![f32::NEG_INFINITY; 6 * n];
    for row in bias.chunks_exact_mut(n) {
        row[n - 1] = 0.;
    }
    for pass in 0..3 {
        if pass == 1 {
            bias[n - 1] = f32::NEG_INFINITY;
            bias[3 * n - 1] = f32::NEG_INFINITY;
            bias[3 * n] = 0.;
        }
        let inputs = KvRowInputs {
            rows: &[("q", &[0.; 12])],
            masks: &[("bias", KvRowMask::Additive([1, 2, 3, n], &bias))],
        };
        let (result, writes) = reader.read(&[(pin, inputs)])?;
        // Bind the sparse reader without materializing any 32K score row.
        let last = n - 1..n;
        let tail = std::slice::from_ref(&last);
        let ends = [0..1, last.clone()];
        let mut ranges = [tail; 6];
        if pass > 0 {
            ranges[0] = &[];
            ranges[2] = &[];
            ranges[3] = &ends;
        }
        let mask = nxrt_ir::state::KvRangeMask::new(DataType::Float32, [1, 2, 3, n], &ranges)
            .map_err(anyhow::Error::msg)?;
        let sparse = KvRowInputs {
            rows: inputs.rows,
            masks: &[("bias", KvRowMask::Ranges(mask))],
        };
        let (projected, changes) = narrow.read(&[(pin, sparse)])?;
        assert_eq!(projected.contexts, result.contexts);
        let (dense, unchanged) = narrow.read(&[(pin, inputs)])?;
        assert_eq!(unchanged, ReplicaWrites::default());
        assert_eq!(dense, projected);
        let bytes = narrow
            .binding_transfers()
            .find(|(name, _)| *name == "mask")
            .unwrap()
            .1
            .host_upload_bytes;
        match pass {
            0 => {
                assert_eq!(changes.kv_bytes, 16 * 16);
                assert_eq!(bytes, 6 * 32 * 4);
            }
            1 => {
                // The tail moves to column two. Only the first page is new.
                assert_eq!(changes.kv_bytes, 16 * 16);
                assert!(bytes > uploaded);
            }
            _ => {
                assert_eq!(changes, ReplicaWrites::default());
                assert_eq!(bytes, uploaded);
            }
        }
        uploaded = bytes;
        let expected = if pass == 0 {
            [17.; 6]
        } else {
            [0., 17., 0., 9., 17., 17.]
        };
        assert_eq!(
            result.contexts[0][0].as_slice(),
            expected.map(|x| [x, -x]).as_flattened()
        );
        if pass > 0 {
            assert_eq!(writes, ReplicaWrites::default());
        }
        let stats = reader
            .binding_transfers()
            .find(|(name, _)| *name == "mask")
            .unwrap()
            .1;
        let edits = u64::from(pass > 0);
        assert_eq!(stats.host_upload_bytes, (6 * n * 4) as u64 + 12 * edits);
        assert_eq!(stats.host_upload_calls, 1 + 2 * edits);
    }
    Ok(())
}

// Each head has a different set of holes. Swap them on the second
// bind with unchanged KV, including a completely hidden early chunk.
fn padded_chunks(
    store: &PagedKvStore,
    pin: &PagedHistory,
    plugin: Option<&Arc<PluginExecutionProvider>>,
) -> anyhow::Result<()> {
    let n = pin.rows();
    let queries = 18;
    let pages = n / 16;
    let layout = ReplicaLayout {
        blocks: pages,
        blocks_per_sequence: pages,
        queries,
        batch: 1,
    };
    let rule = KvVisibility::default();
    let padding = 2 * n;
    let bounds = queries * 8;
    let budget = pages * (16 * 16 + 4) + 8 + queries * 2 * 2 * 4 * 2 + padding + bounds;
    let compile = |limit| {
        boundary_reader(
            store,
            plugin,
            layout,
            build_bank(Score::Chunk(n - 8), Some(queries), &[rule], Some(true))?,
            limit,
        )
    };
    let err = compile(budget - 1).err().expect("one byte short");
    assert!(err.to_string().contains("binding bytes"), "{err:#}");
    let mut reader = compile(budget)?;
    let mut keep = vec![0u8; padding];
    // Head 0 sees an isolated early key, then two keys averaging 9.
    // Head 1 sees only the very last key, with value 17.
    for k in [n - 9, n - 6, n - 1, 2 * n - 1] {
        keep[k] = 1;
    }
    let q = vec![0.; queries * 4];
    for (iteration, swap) in [0, 1, 1].into_iter().enumerate() {
        let feeds = KvRowInputs {
            rows: &[("q", &q)],
            masks: &[("keep", KvRowMask::Boolean([1, 2, 1, n], &keep))],
        };
        let (batch_outputs, writes) = reader.read(&[(pin, feeds)])?;
        let result = batch_outputs.contexts;
        assert_eq!(writes.pages, if iteration == 0 { pages } else { 0 });
        assert_eq!(result[0][0].len(), queries * 4);
        for (i, v) in result[0][0].chunks_exact(2).enumerate() {
            let head = (i / queries) ^ swap;
            let last = i % queries >= queries - 8;
            let want = [[1., 9.], [0., 17.]][head][usize::from(last)];
            assert_eq!(v, [want, -want], "head {head}, query {i}, bind {swap}");
        }
        if iteration == 0 {
            keep.rotate_left(n);
        }
    }
    let stats = reader
        .binding_transfers()
        .collect::<std::collections::HashMap<_, _>>();
    assert_eq!(stats["bounds"].host_upload_bytes, (3 * bounds) as u64);
    // Per head only keys n-9 through n-6 need refreshing. The final
    // identical read must not write the padding binding again.
    assert_eq!(stats["padding"].host_upload_bytes, (padding + 8) as u64);
    assert_eq!(stats["padding"].host_upload_calls, 3);
    assert!(!stats.contains_key("mask"));
    Ok(())
}

#[test]
fn partial_mask_upload_requires_full_rebind() -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let (store, cpu) = setup()?;
    let head = store.start()?;
    append(&cpu, &head, 1.)?;
    let pin = append(&cpu, &head, 3.)?;
    let version = head.version()?;
    let armed = Arc::new(AtomicBool::new(false));
    let ep = super::super::super::negotiation::fail_upload_after_copy(
        armed.clone(),
        Some(2 * 16 * 4 + 4),
    )?;
    let mut reader = store.compile_bound_rows(
        ReplicaLayout {
            blocks: 1,
            blocks_per_sequence: 1,
            batch: 2,
            queries: 2,
        },
        bank(Score::Bias, None, &[KvVisibility::default()])?,
        InferenceSession::builder().execution_provider(ep),
        1024,
        false,
    )?;
    let both = [0.; 4];
    let rows = [("q", &[0.; 4][..])];
    let mut read = |bias: &[f32]| {
        let masks = [&both[..], bias].map(|b| [("bias", KvRowMask::Additive([1, 2, 1, 2], b))]);
        reader.read(
            &masks
                .each_ref()
                .map(|masks| (pin.get(), KvRowInputs { rows: &rows, masks })),
        )
    };
    assert_eq!(read(&both)?.0.contexts[0][0], [2., -2., 2., -2.]);
    // Leave lane zero clean. Fail after the first edit in lane one,
    // before the second head has caught up with its Host mirror.
    let split = [0., f32::NEG_INFINITY, f32::NEG_INFINITY, 0.];
    armed.store(true, Ordering::Relaxed);
    let err = read(&split).expect_err("partial mask upload");
    assert!(
        format!("{err:#}").contains("injected failure after ranged upload"),
        "{err:#}"
    );
    let (retry, writes) = read(&split)?;
    assert_eq!(writes.pages, 0);
    assert_eq!(retry.contexts[0][0], [2., -2., 2., -2.]);
    assert_eq!(retry.contexts[1][0], [1., -1., 3., -3.]);
    for _ in 0..2 {
        assert_eq!(read(&both)?.0.contexts[1][0], [2., -2., 2., -2.]);
    }
    assert_eq!(head.version()?, version);
    let stats = reader
        .binding_transfers()
        .collect::<std::collections::HashMap<_, _>>();
    // Two full uploads and two separate FP32 edits on the next change.
    assert_eq!(stats["mask"].host_upload_bytes, 2 * 2 * 2 * 16 * 4 + 8);
    assert_eq!(stats["mask"].host_upload_calls, 4);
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
    let err = compile(6, mixed_bank(false)?);
    assert!(
        err.to_string().contains("requires query width 4"),
        "{err:#}"
    );
    let err = compile(8, super::region()?);
    assert!(
        err.to_string().contains("one table row per query"),
        "{err:#}"
    );
    Ok(())
}

fn mixed_graph(symbolic: bool) -> anyhow::Result<(Graph, NativeKvInput)> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("bank")?;
    let length = g.symbol("keys")?;
    // Neither declaration states that the query axis broadcasts.
    // Sharing one mask across unequal widths forces that axis to one.
    let mask_rows = g.symbol("mask_rows")?;
    let keep = g.input("keep", DataType::Bool, vec![mask_rows, length])?;
    let wide = if symbolic {
        g.symbol("queries")?
    } else {
        4.into()
    };
    for (name, width) in [("short", 1.into()), ("long", wide)] {
        let q = g.input(
            name,
            DataType::Float32,
            vec![1.into(), 2.into(), width, 2.into()],
        )?;
        let mut options = KvAttentionOptions::default();
        options.visibility.causal = true;
        let y = past.attention_with_options(&mut g.ops(), &q, options, Some(&keep))?;
        g.output(&format!("{name}_out"), &y)?;
    }
    let graph = g.finish()?;
    let bank = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 64.try_into()?,
    };
    Ok((graph, bank))
}

#[test]
fn symbolic_mask_keeps_exact_constraints_from_other_ports() -> anyhow::Result<()> {
    // The two readers require a shared singleton mask row. Giving that
    // symbol to the long context as well would require it to equal four.
    let (mut graph, bank) = mixed_graph(false)?;
    let axis = graph.value(graph.inputs()[1]).tensor_shape().unwrap()[0];
    let output = graph.outputs()[1];
    let mut shape = graph.value(output).tensor_shape().unwrap().clone();
    shape[2] = axis;
    graph.value_mut(output).set_shape(shape);
    let err = NativeStateGraph::new(graph, &[bank])
        .err()
        .expect("contradictory mask axis");
    assert!(err.contains("cannot broadcast extent 4"), "{err}");
    Ok(())
}

fn mixed_bank(symbolic: bool) -> anyhow::Result<KvRowRegion> {
    let (graph, bank) = mixed_graph(symbolic)?;
    let graph = NativeStateGraph::new(graph, &[bank]).map_err(anyhow::Error::msg)?;
    let mut regions = graph
        .partition_kv_rows()
        .expect("valid independent readers")
        .regions;
    assert_eq!(regions.len(), 1);
    Ok(regions.pop().unwrap().0)
}

#[test]
fn different_query_widths_share_pages_and_padding() -> anyhow::Result<()> {
    exercise_mixed(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_different_query_widths_share_pages_and_padding() -> anyhow::Result<()> {
    exercise_mixed(Some(metal()?))
}

fn exercise_mixed(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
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
    // One K/V pool, one table, one length vector, one padding row per
    // history and exactly five Q and context rows per history and head.
    let limit = 3 * 16 * 16 + 2 * 2 * 4 + 2 * 8 + 2 * 32 + 2 * 2 * 5 * 2 * 4 * 2;
    let err = store
        .compile_bound_rows(layout, mixed_bank(false)?, placement(), limit - 1, false)
        .err()
        .expect("one byte short");
    assert!(
        format!("{err:#}").contains(&format!("{limit} binding bytes")),
        "{err:#}"
    );
    let rows = [("short", &[0.; 4][..]), ("long", &[0.; 16][..])];
    let mut keep = [1; 17];
    keep[1] = 0;
    let masks = [2, 17].map(|n| [("keep", KvRowMask::padding(&keep[..n]))]);
    let batch = [short.get(), long.get()].map(|h| {
        (
            h,
            KvRowInputs {
                rows: &rows,
                masks: &masks[usize::from(h.rows() == 17)],
            },
        )
    });
    for bound in [true, false] {
        let mut reader = if bound {
            store.compile_bound_rows(layout, mixed_bank(false)?, placement(), limit, false)?
        } else {
            store
                .host_replica(layout, &HostTensorAllocator::standalone())?
                .compile_rows(mixed_bank(true)?, placement())?
        };
        assert_eq!(reader.runs_per_batch(), 1);
        if plugin.is_some() {
            assert!(
                reader.graph().num_nodes() > 0
                    && reader.graph().nodes().values().all(is_plugin_fused_node)
            );
        }
        for round in 0..2 {
            let (batch_outputs, writes) = reader.read(&batch)?;
            let out = batch_outputs.contexts;
            assert_eq!(writes.kv_bytes, if round == 0 { 19 * 16 } else { 0 });
            assert_eq!(writes.pages, if round == 0 { 3 } else { 0 });
            assert_eq!(out.len(), 2);
            for (contexts, length) in out.iter().zip([2usize, 17]) {
                assert_eq!(contexts.len(), 2);
                for (ctx, n) in contexts.iter().zip([1, 4]) {
                    assert_eq!(ctx.len(), 2 * n * 2);
                    for (i, xy) in ctx.chunks_exact(2).enumerate() {
                        let end = (length + i % n + 1).saturating_sub(n);
                        let visible = (1..=end).filter(|&k| k != 2);
                        let avg =
                            visible.clone().sum::<usize>() as f32 / visible.count().max(1) as f32;
                        assert!(
                            (xy[0] - avg).abs() < 2e-5 && (xy[1] + avg).abs() < 2e-5,
                            "length {length}, rows {n}, i {i}, {xy:?} vs {avg}"
                        );
                    }
                }
            }
            if round == 0 {
                let mut bad = batch;
                let wrong = [("short", &[0.; 16][..]), ("long", &[0.; 4][..])];
                bad[1].1.rows = &wrong;
                assert!(reader.read(&bad).is_err());
                // Four mask rows fit the long reader only. A failed bind
                // must leave the previous resident pages intact.
                let mut bad = batch;
                let words = keep.repeat(4);
                let grid = [("keep", KvRowMask::Boolean([1, 1, 4, 17], &words))];
                bad[1].1.masks = &grid;
                assert!(reader.read(&bad).is_err());
            }
        }
        if bound {
            let stats = reader
                .binding_transfers()
                .collect::<std::collections::HashMap<_, _>>();
            assert_eq!(stats["mask"].host_upload_bytes, 2 * 32);
            assert!(!stats.contains_key("mask1"));
            for (name, output, n) in [("q", "context", 1), ("q1", "context1", 4)] {
                assert_eq!(stats[name].host_upload_bytes, 2 * 2 * 2 * n * 2 * 4);
                assert_eq!(stats[output].host_download_bytes, 2 * 2 * 2 * n * 2 * 4);
            }
        }
    }
    Ok(())
}
