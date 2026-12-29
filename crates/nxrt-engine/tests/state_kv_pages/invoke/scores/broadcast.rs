//! Preserve the compact score operand across a private Expand or Where.
use super::*;
use nxrt_mobius::builder::Input;

fn expand(g: &mut GraphBuilder, mask: Value) -> anyhow::Result<Value> {
    Ok(g.ops()
        .onnx("Expand", &[(&mask).into(), Input::Ints(&[1, 2, 3, 4])], &[])?)
}

fn select(g: &mut GraphBuilder, mask: Value) -> anyhow::Result<Value> {
    Ok(g.ops().onnx(
        "Where",
        &[
            (&mask).into(),
            Input::F32(0.),
            Input::F32(f32::NEG_INFINITY),
        ],
        &[],
    )?)
}

#[test]
fn scalar_selection_and_expansion_borrow_the_original_value() -> anyhow::Result<()> {
    let selected = with_mask(DataType::Bool, 2, None, 0, select)?;
    check_broadcast(selected, DataType::Bool, 0)?;
    for dtype in [DataType::Bool, DataType::Float32] {
        let expanded = with_mask(dtype, 2, None, 0, |g, mask| {
            Ok(g.ops()
                .onnx("Expand", &[(&mask).into(), Input::Ints(&[1, 2, 2, 4])], &[])?)
        })?;
        check_broadcast(expanded, dtype, 0)?;
    }
    Ok(())
}

#[test]
fn private_broadcasts_read_only_the_original_score_row() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvScoreKind, NativeKvInput, NativeStateGraph};
    for dtype in [DataType::Float32, DataType::Bool, DataType::Int64] {
        let build = |f: fn(&mut GraphBuilder, Value) -> anyhow::Result<Value>| {
            with_mask(dtype, 3, Some([1, 1]), 4, f)
        };
        let mut graphs = vec![build(expand)?];
        if dtype != DataType::Float32 {
            graphs.push(build(select)?);
            graphs.push(build(|g, keep| {
                let mask = expand(g, keep)?;
                select(g, mask)
            })?);
            graphs.push(build(|g, keep| {
                let bias = select(g, keep)?;
                expand(g, bias)
            })?);
        }
        for graph in graphs {
            let input = NativeKvInput {
                input: graph.inputs()[0],
                capacity: 8.try_into()?,
            };
            let admitted =
                NativeStateGraph::new(graph.clone(), &[input]).map_err(anyhow::Error::msg)?;
            let part = admitted.partition_kv_rows().expect("private score region");
            let (region, wiring) = &part.regions[0];
            assert_eq!(region.mask_inputs(), 1);
            assert_eq!(
                wiring.projections.len(),
                usize::from(dtype == DataType::Int64)
            );
            assert_eq!(region.reader_options().count(), 2);
            for reader in region.reader_options() {
                assert_eq!(reader.score_rows, nxrt_ir::state::KvScoreRows::Shared);
                let kind = if dtype == DataType::Float32 {
                    KvScoreKind::Additive {
                        shared_heads: true,
                        keys: nxrt_ir::state::KvMaskKeys::Full,
                    }
                } else {
                    KvScoreKind::Visibility {
                        shared_heads: true,
                        keys: nxrt_ir::state::KvMaskKeys::Full,
                    }
                };
                assert_eq!(reader.score, Some(kind));
            }
            compare_graph(graph.clone(), dtype, [1, 0, 1, 1])?;
            if dtype != DataType::Float32 {
                compare_graph(graph, dtype, [0; 4])?;
            }
        }
    }
    Ok(())
}

#[test]
fn long_history_does_not_allocate_the_broadcast_or_selected_grid() -> anyhow::Result<()> {
    for source in [Grid::Literal, Grid::Key, Grid::Value] {
        check_long_history(source)?;
    }
    Ok(())
}

enum Grid {
    Literal,
    Key,
    Value,
}

fn check_long_history(source: Grid) -> anyhow::Result<()> {
    const L: usize = 32 * 1024;
    const H: usize = 4;
    const U: usize = 16;
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 7,
        max_inline_bytes: 40,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), H.into(), U.into(), 2.into()],
    )?;
    let keys = g.symbol("live_keys")?;
    let mask = g.input("mask", DataType::Bool, vec![keys])?;
    let live = !matches!(source, Grid::Literal);
    let grid = if live {
        history.broadcast_mask(&mut g.ops(), &q, &mask)?
    } else {
        g.ops().onnx(
            "Expand",
            &[(&mask).into(), Input::Ints(&[1, H as i64, U as i64, 1])],
            &[],
        )?
    };
    let bias = select(&mut g, grid)?;
    let context = history.attention(&mut g.ops(), &q, Some(&bias))?;
    g.output("context", &context)?;
    let mut graph = g.finish()?;
    if matches!(source, Grid::Value) {
        use_value_extent(&mut graph);
    }
    // A symbolic width must keep space for both the singleton below
    // and the full binding on the same admitted graph.
    {
        use nxrt_ir::state::{KvMaskKeys, KvScoreKind, NativeKvInput, NativeStateGraph};
        let input = NativeKvInput {
            input: graph.inputs()[0],
            capacity: L.try_into()?,
        };
        let admitted =
            NativeStateGraph::new(graph.clone(), &[input]).map_err(anyhow::Error::msg)?;
        let part = admitted.partition_kv_rows().expect("private score region");
        let score = part.regions[0].0.reader_options().next().unwrap().score;
        assert!(
            matches!(score, Some(KvScoreKind::Visibility { keys, .. }) if keys ==
            if live { KvMaskKeys::FullOrSingleton } else { KvMaskKeys::Full })
        );
    }
    let q = Tensor::zeros(DataType::Float32, vec![1, H, U, 2])?;
    let mut keep = vec![0; L];
    keep[L - 1] = 1;
    let mask = Tensor::from_raw(DataType::Bool, vec![L], &keep)?;
    let mut v = vec![0.; L * 2];
    v[L * 2 - 1] = 7.;
    let (store, _books) = contiguous(L, (L * 16) as u64);
    let pages = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        128,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(1, 2, 2)],
        L / 128,
    ))?;
    for owner in [
        store.owner(),
        KvOwner::with_store(L.try_into()?, Arc::new(pages)),
    ] {
        let mut session = session(graph.clone(), cpu()?, &owner)?;
        let history = session.initial(
            "kv_tensor_0",
            [
                Tensor::zeros(DataType::Float32, vec![1, 1, L, 2])?,
                Tensor::from_f32(&[1, 1, L, 2], &v)?,
            ],
        )?;
        // A live target repeats one key, never two. For the literal
        // target ending in one even the singleton must fail.
        let n = if live { 2 } else { 1 };
        let short = Tensor::from_raw(DataType::Bool, vec![n], &[1, 1][..n])?;
        let err = session
            .invoke(&[("mask", &short), ("q", &q)], &[("kv_tensor_0", &history)])
            .err()
            .expect("exact key coverage");
        assert!(format!("{err:#}").contains("32768"), "{err:#}");
        for _ in 0..2 {
            let (out, [total, largest]) = allocation_observer::requested_bytes(|| {
                session
                    .invoke(&[("mask", &mask), ("q", &q)], &[("kv_tensor_0", &history)])
                    .map_err(anyhow::Error::from)
            });
            let out = out?;
            assert!(!session.has_tensor_projection());
            assert_eq!(out.tensor("context")?.to_vec_f32(), [0., 7.].repeat(H * U));
            // Includes all Rust allocations on the caller thread. Even the
            // Boolean intermediate alone would need H * U * L bytes.
            assert!(
                total < H * U * L,
                "requested {total} bytes, largest {largest}"
            );
        }
    }
    Ok(())
}

#[test]
fn visibility_proof_rejects_changed_constants_and_preserves_observed_bias() -> anyhow::Result<()> {
    use nxrt_ir::state::{NativeKvInput, NativeStateGraph};
    let graph = with_mask(DataType::Bool, 3, Some([1, 1]), 1, |g, mask| {
        let grid = expand(g, mask)?;
        let bias = select(g, grid)?;
        g.output("bias", &bias)?;
        Ok(bias)
    })?;
    let root = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 8.try_into()?,
    };
    let admitted = NativeStateGraph::new(graph.clone(), &[root]).map_err(anyhow::Error::msg)?;
    assert!(admitted.partition_kv_rows().is_none());
    let owner = KvOwner::with_store(root.capacity, Arc::new(pool(4)?));
    let mut s = session(graph.clone(), cpu()?, &owner)?;
    let history = s.initial(
        "kv_tensor_0",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 4, 2])?,
            Tensor::zeros(DataType::Float32, vec![1, 1, 4, 2])?,
        ],
    )?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 3, 2])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![4], &[1, 0, 1, 0])?;
    let out = s.invoke(&[("q", &q), ("mask", &mask)], &[("kv_tensor_0", &history)])?;
    assert_eq!(
        out.tensor("bias")?.to_vec_f32(),
        [0., f32::NEG_INFINITY].repeat(12)
    );
    let input = |op: &str, index: usize| {
        graph
            .nodes()
            .values()
            .find(|n| n.op_type == op)
            .unwrap()
            .inputs()[index]
            .unwrap()
    };
    for (index, value) in [(1, 1f32), (2, -1e4f32)] {
        let mut changed = graph.clone();
        changed.set_initializer(
            input("Where", index),
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![],
                value.to_le_bytes().to_vec(),
            ))),
        );
        assert!(NativeStateGraph::new(changed, &[root]).is_err());
    }
    // A conflicting key length cannot broadcast to the declared target.
    let mut changed = graph.clone();
    changed
        .value_mut(input("Expand", 0))
        .set_tensor_facts(DataType::Bool, vec![nxrt_ir::Dim::Static(2)]);
    assert!(NativeStateGraph::new(changed, &[root]).is_err());
    Ok(())
}

fn live_readers(dtype: DataType) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 12,
        max_inline_bytes: 32,
    });
    let state = g.kv_state_input("kv_tensor_0")?;
    let rows = g.symbol("rows")?;
    let keys = g.symbol("stored_keys")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), rows, 2.into()],
    )?;
    let mask = g.input("mask", dtype, vec![1.into(), 2.into(), rows, keys])?;
    let grid = state.broadcast_mask(&mut g.ops(), &q, &mask)?;
    let scores = if dtype == DataType::Bool {
        select(&mut g, grid)?
    } else {
        grid
    };
    let [ctx, masked] = state.attention_with_scores(
        &mut g.ops(),
        &q,
        KvAttentionOptions::default(),
        Some(&scores),
        nxrt_ir::state::KvScoreMode::Masked,
    )?;
    let z = g.ops().onnx(
        "ReduceLogSumExp",
        &[(&masked).into(), Input::Ints(&[-1])],
        &[("keepdims", nxrt_ir::Attribute::Int(1))],
    )?;
    g.output("out", &ctx)?;
    g.output("z", &z)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn value_based_grid_survives_native_and_tensor_execution() -> anyhow::Result<()> {
    check_live_grid(true)
}

#[test]
fn live_grid_tracks_both_dynamic_axes_without_materializing_keys() -> anyhow::Result<()> {
    check_live_grid(false)
}

fn check_live_grid(from_value: bool) -> anyhow::Result<()> {
    for dtype in [DataType::Bool, DataType::Float32] {
        let mut graph = live_readers(dtype)?;
        if from_value {
            use_value_extent(&mut graph);
        }
        let cap = 8.try_into()?;
        let counts = StoreCounts::chunks();
        let owner = KvOwner::with_store(cap, counts.observe(pool(12)?));
        let (store, _books) = contiguous(8, 128);
        for (direct, mut s) in [
            (true, session(graph.clone(), cpu()?, &owner)?),
            (true, session(graph.clone(), cpu()?, &store.owner())?),
            (false, session(graph.clone(), cpu()?, &KvOwner::dense(cap))?),
            (true, projected(graph, owner)?),
        ] {
            for (u, l) in [(2, 4), (3, 5)] {
                let q = Tensor::zeros(DataType::Float32, vec![1, 2, u, 2])?;
                let values = (0..l).flat_map(|i| [i as f32, 1.]).collect::<Vec<_>>();
                let h = s.initial(
                    "kv_tensor_0",
                    [
                        Tensor::zeros(DataType::Float32, vec![1, 1, l, 2])?,
                        Tensor::from_f32(&[1, 1, l, 2], &values)?,
                    ],
                )?;
                let bad = Tensor::zeros(dtype, vec![1, 2, u, 2])?;
                assert!(
                    s.invoke(&[("q", &q), ("mask", &bad)], &[("kv_tensor_0", &h)])
                        .is_err()
                );
                for width in [1, l] {
                    let keep = (0..2 * u * width)
                        .map(|i| u8::from((i / width) % 2 == 0 && (width == 1 || i % width == 0)))
                        .collect::<Vec<_>>();
                    let mask = match dtype {
                        DataType::Bool => Tensor::from_raw(dtype, vec![1, 2, u, width], &keep)?,
                        _ => Tensor::from_f32(
                            &[1, 2, u, width],
                            &keep
                                .iter()
                                .map(|&v| if v == 1 { 0.25 } else { f32::NEG_INFINITY })
                                .collect::<Vec<_>>(),
                        )?,
                    };
                    let out = s.invoke(&[("q", &q), ("mask", &mask)], &[("kv_tensor_0", &h)])?;
                    assert_eq!(!s.has_tensor_projection(), direct);
                    // A uniform additive term cancels in the context, but
                    // remains observable through the masked log normalizer.
                    let bias = if dtype == DataType::Float32 { 0.25 } else { 0. };
                    let expected = bias + if width == 1 { (l as f32).ln() } else { 0. };
                    let z = out.tensor("z")?.to_vec_f32();
                    assert_eq!(z.len(), 2 * u);
                    for pair in z.chunks_exact(2) {
                        assert!((pair[0] - expected).abs() < 2e-6, "{pair:?} vs {expected}");
                        assert_eq!(pair[1], f32::NEG_INFINITY);
                    }
                    let mean = if width == 1 { (l - 1) as f32 / 2. } else { 0. };
                    assert_eq!(
                        out.tensor("out")?.to_vec_f32(),
                        [mean, 1., 0., 0.].repeat(u)
                    );
                }
            }
        }
        assert_eq!(counts.exported_bytes(), 0);
    }
    Ok(())
}

#[test]
fn a_grid_must_read_the_exact_query_and_version() -> anyhow::Result<()> {
    for wrong_query in [false, true] {
        let mut g = GraphBuilder::new(Limits {
            max_nodes: 10,
            max_inline_bytes: 32,
        });
        let first = g.kv_state_input("first")?;
        let second = g.kv_state_input("second")?;
        let dims = vec![1.into(), 2.into(), 3.into(), 2.into()];
        let q = g.input("q", DataType::Float32, dims.clone())?;
        let other = g.input("other", DataType::Float32, dims)?;
        let input = g.input("keep", DataType::Bool, vec![1.into()])?;
        let (source, axes) = if wrong_query {
            (&first, &other)
        } else {
            (&second, &q)
        };
        let grid = source.broadcast_mask(&mut g.ops(), axes, &input)?;
        let ctx = first.attention(&mut g.ops(), &q, Some(&grid))?;
        let other_ctx = second.attention(&mut g.ops(), &other, None)?;
        g.output("a", &ctx)?;
        g.output("b", &other_ctx)?;
        let err = g.finish().expect_err("sibling shape").to_string();
        assert!(err.contains("KVAttention mask"), "{err}");
    }
    Ok(())
}

#[test]
fn literal_expand_can_repeat_a_single_key() -> anyhow::Result<()> {
    for dtype in [DataType::Bool, DataType::Float32] {
        let mut g = GraphBuilder::new(Limits {
            max_nodes: 2,
            max_inline_bytes: 32,
        });
        let source = g.kv_state_input("kv_tensor_0")?;
        let q = g.input(
            "q",
            DataType::Float32,
            vec![1.into(), 2.into(), 3.into(), 2.into()],
        )?;
        let mask = g.input("mask", dtype, vec![1.into()])?;
        let expanded = expand(&mut g, mask)?;
        let y = source.attention(&mut g.ops(), &q, Some(&expanded))?;
        g.output("plain", &y)?;
        let graph = g.finish()?;
        let cap = 8.try_into()?;
        let owner = KvOwner::with_store(cap, Arc::new(pool(4)?));
        for (direct, mut s) in [
            (true, session(graph.clone(), cpu()?, &owner)?),
            (false, session(graph.clone(), cpu()?, &KvOwner::dense(cap))?),
            (true, projected(graph, owner)?),
        ] {
            let history = s.initial(
                "kv_tensor_0",
                [
                    Tensor::zeros(DataType::Float32, vec![1, 1, 4, 2])?,
                    Tensor::from_f32(&[1, 1, 4, 2], &[1., 0., 2., 0., 3., 0., 4., 0.])?,
                ],
            )?;
            let q = Tensor::zeros(DataType::Float32, vec![1, 2, 3, 2])?;
            let mask = if dtype == DataType::Bool {
                Tensor::from_raw(dtype, vec![1], &[1])?
            } else {
                Tensor::from_f32(&[1], &[0.25])?
            };
            let out = s.invoke(&[("q", &q), ("mask", &mask)], &[("kv_tensor_0", &history)])?;
            assert_eq!(out.tensor("plain")?.to_vec_f32(), [2.5, 0.].repeat(6));
            assert_eq!(!s.has_tensor_projection(), direct);
        }
    }
    Ok(())
}

#[test]
fn a_sibling_reader_cannot_inherit_key_repetition() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let state = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), 2.into(), 2.into()],
    )?;
    let length = g.symbol("length")?;
    let keep = g.input("keep", DataType::Bool, vec![length])?;
    let grid = state.broadcast_mask(&mut g.ops(), &q, &keep)?;
    let expanded = state.attention(&mut g.ops(), &q, Some(&grid))?;
    let strict = state.attention(&mut g.ops(), &q, Some(&keep))?;
    g.output("expanded", &expanded)?;
    g.output("strict", &strict)?;
    let graph = g.finish()?;
    let (store, _books) = contiguous(8, 128);
    let mut s = session(graph, cpu()?, &store.owner())?;
    let h = s.initial(
        "kv_tensor_0",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 4, 2])?,
            Tensor::from_f32(&[1, 1, 4, 2], &[1., 0., 2., 0., 3., 0., 4., 0.])?,
        ],
    )?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 2, 2])?;
    let mut run = |bytes: &[u8]| -> anyhow::Result<InvocationOutputs> {
        let mask = Tensor::from_raw(DataType::Bool, vec![bytes.len()], bytes)?;
        Ok(s.invoke(&[("q", &q), ("keep", &mask)], &[("kv_tensor_0", &h)])?)
    };
    assert!(run(&[1]).is_err());
    assert_eq!(store.invocation_bytes_read(), 0);
    let out = run(&[0, 0, 1, 0])?;
    for name in ["expanded", "strict"] {
        assert_eq!(out.tensor(name)?.to_vec_f32(), [3., 0.].repeat(4));
    }
    assert!(!s.has_tensor_projection());
    Ok(())
}

#[test]
fn singleton_annotation_cannot_shrink_the_dynamic_grid() -> anyhow::Result<()> {
    use nxrt_ir::state::{NativeKvInput, NativeStateGraph};
    for op in ["Where", "Expand"] {
        let mut graph = live_readers(DataType::Bool)?;
        let id = graph
            .nodes()
            .values()
            .find(|n| n.op_type == op)
            .unwrap()
            .outputs()[0]
            .unwrap();
        let mut shape = graph.value(id).tensor_shape().unwrap().clone();
        shape[1] = nxrt_ir::Dim::Static(1);
        let dtype = graph.value(id).tensor_dtype().unwrap();
        graph.value_mut(id).set_tensor_facts(dtype, shape);
        let root = NativeKvInput {
            input: graph.inputs()[0],
            capacity: 8.try_into()?,
        };
        let err = NativeStateGraph::new(graph, &[root])
            .err()
            .expect("misdeclared grid");
        assert!(err.contains("axis 1") && err.contains("extent 2"), "{err}");
    }
    Ok(())
}
