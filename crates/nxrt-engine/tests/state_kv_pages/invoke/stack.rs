//! Residuals cross dispatch boundaries. The three versions commit together.
use super::*;
use nxrt_ir::{
    TensorData,
    state::{NativeKvInput, NativeStateGraph},
};
use nxrt_mobius::functional::{WeightOrientation, linear};
use nxrt_session::state::{SlotBinding, StateSlots, WriteOutcome};

#[path = "stack/embedded.rs"]
mod embedded;

enum Edges {
    Sequential,
    MixedBias,
    MaskedBias,
    Sinks,
    Padding(DataType),
    ReadBack,
    Join,
    Embedded(DataType),
    PackedRotary,
    Causal { open_middle: bool },
    HeadMajorRotary,
}

fn stack(edges: Edges, extra: usize) -> anyhow::Result<(Graph, Arc<nxrt_loader::WeightStore>)> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 128 + 32 * extra,
        max_inline_bytes: 4096 + 128 * extra,
    });
    let mut more = Vec::new();
    for i in (0..extra).rev() {
        more.push(g.kv_state_input(&format!("more_{i}"))?);
    }
    let c = g.kv_state_input("c")?;
    let b = g.kv_state_input("b")?;
    let a = g.kv_state_input("a")?;
    let t = g.symbol("tokens")?;
    let l = g.symbol("length")?;
    let rotary = if matches!(
        edges,
        Edges::PackedRotary | Edges::HeadMajorRotary | Edges::Causal { .. }
    ) {
        use nxrt_mobius::models::dense::{Rotary, RotaryLayout};
        let positions = g.input("positions", DataType::Int64, vec![1.into(), t])?;
        let rope = Rotary::new(2, 10000., 1., RotaryLayout::SplitHalves, None, 1.)?;
        Some((rope, positions))
    } else {
        None
    };
    let input = match edges {
        Edges::PackedRotary | Edges::HeadMajorRotary | Edges::Causal { .. } => {
            g.input("indices", DataType::Int64, vec![1.into(), t])?
        }
        Edges::Embedded(dtype) => g.input("indices", dtype, vec![1.into(), t])?,
        _ => g.input("hidden", DataType::Float32, vec![1.into(), t, 3.into()])?,
    };
    let mask = if matches!(edges, Edges::Causal { .. }) {
        None
    } else if let Edges::Padding(dtype) = edges {
        let valid = g.input("visible", dtype, vec![1.into(), l])?;
        Some(g.ops().kv_padding(&valid)?)
    } else {
        Some(g.input("visible", DataType::Bool, vec![1.into(), 1.into(), t, l])?)
    };
    let mut op = g.ops();
    let mut weight = |dims: &[usize], data: &[f32]| {
        op.constant(&TensorData::from_raw(
            DataType::Float32,
            dims.to_vec(),
            data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ))
    };
    let wq = weight(&[4, 3], &[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., -1., 0.])?;
    let wk = weight(&[3, 2], &[1., 0., 0., 1., 0., -1.])?;
    let wv = weight(&[2, 3], &[0., 1., 0., -1., 0., 2.])?;
    let scale = (matches!(edges, Edges::Embedded(_)) || rotary.is_some())
        .then(|| weight(&[3], &[1., 0.5, 0.25]))
        .transpose()?;
    let mut x = if scale.is_some() {
        nxrt_mobius::functional::embedding(&mut op, &wq, &input)?
    } else {
        input
    };
    let mut layers = Vec::new();
    let mut branch = None;
    for history in [a, b, c].into_iter().chain(more.into_iter().rev()) {
        let normalized = scale
            .as_ref()
            .map(|s| nxrt_mobius::functional::rms_norm(&mut op, &x, s, -1, 1e-5))
            .transpose()?;
        let input = normalized.as_ref().unwrap_or(&x);
        let mut q = linear(&mut op, input, &wq, None, WeightOrientation::OutputInput)?;
        let mut k = linear(&mut op, input, &wk, None, WeightOrientation::InputOutput)?;
        let v = linear(&mut op, input, &wv, None, WeightOrientation::OutputInput)?;
        if let Some((rope, positions)) = &rotary
            && matches!(edges, Edges::PackedRotary | Edges::Causal { .. })
        {
            (q, k) = rope.rotate_pair(&mut op, positions, (&q, 2), (&k, 1))?;
        }
        let mut split = |x: &nxrt_mobius::builder::Value, heads| {
            let split = op.reshape_to(x, &[0, 0, heads, 2])?;
            op.transpose(&split, &[0, 2, 1, 3])
        };
        q = split(&q, 2)?;
        k = split(&k, 1)?;
        let v = split(&v, 1)?;
        if let Some((rope, positions)) = &rotary
            && matches!(edges, Edges::HeadMajorRotary)
        {
            (q, k) = rope.rotate_pair(&mut op, positions, (&q, 2), (&k, 1))?;
        }
        let next = history.append(&mut op, &k, &v)?;
        let context = if let Edges::Causal { open_middle } = edges {
            use nxrt_ir::state::{KvAttentionOptions, KvVisibility};
            let options = KvAttentionOptions {
                visibility: KvVisibility {
                    causal: !open_middle || layers.len() != 1,
                    ..Default::default()
                },
                ..Default::default()
            };
            next.attention_with_options(&mut op, &q, options, None)?
        } else if matches!(edges, Edges::MixedBias) && layers.len() != 1 {
            use nxrt_ir::state::{KvAttentionOptions, KvVisibility};
            let bias = nxrt_mobius::nn::LinearDistanceBias::new(vec![-0.25, 0.5])?
                .for_history(&mut op, &next)?;
            let options = KvAttentionOptions {
                visibility: KvVisibility {
                    causal: true,
                    ..Default::default()
                },
                ..Default::default()
            };
            next.attention_with_options(&mut op, &q, options, Some(&bias))?
        } else if matches!(edges, Edges::Sinks | Edges::Padding(_) | Edges::MaskedBias) {
            use nxrt_ir::{Attribute, state::KvScoreMode};
            use nxrt_mobius::builder::Input;
            let mask = mask.as_ref().unwrap();
            let scores_mask = if matches!(edges, Edges::MaskedBias) {
                let bias = nxrt_mobius::nn::LinearDistanceBias::new(vec![-0.25, 0.5])?
                    .for_history(&mut op, &next)?;
                nxrt_mobius::nn::PositionMaskValue::restrict_bias(&mut op, bias, Some(mask))?
            } else {
                mask.clone()
            };
            let [y, scores] = next.attention_with_scores(
                &mut op,
                &q,
                Default::default(),
                Some(&scores_mask),
                KvScoreMode::Masked,
            )?;
            let lse = op.onnx(
                "ReduceLogSumExp",
                &[(&scores).into(), Input::Ints(&[-1])],
                &[("keepdims", Attribute::Int(1))],
            )?;
            let sinks = op.constant(&TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [0.5f32, -0.5]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ))?;
            let sinks = op.reshape_to(&sinks, &[1, 2, 1, 1])?;
            let delta = op.sub(&lse, &sinks)?;
            let gate = op.unary("Sigmoid", &delta)?;
            op.mul(&y, &gate)?
        } else {
            next.attention(&mut op, &q, mask.as_ref())?
        };
        let merged = op.transpose(&context, &[0, 2, 1, 3])?;
        let merged = op.reshape_to(&merged, &[0, 0, 4])?;
        let y = linear(&mut op, &merged, &wq, None, WeightOrientation::InputOutput)?;
        let residual = op.add(&x, &y)?;
        if let Some(scale) = &scale {
            x = embedded::feed_forward(&mut op, &residual, &wq, scale)?;
        } else if matches!(edges, Edges::Join) && layers.is_empty() {
            branch = Some(residual);
        } else if let Some(left) = branch.take() {
            let sum = op.add(&left, &residual)?;
            x = op.add(&sum, &sum)?;
        } else {
            x = residual;
        }
        layers.push((next, context, q));
    }
    let logits = linear(&mut op, &x, &wq, None, WeightOrientation::OutputInput)?;
    if matches!(edges, Edges::ReadBack) {
        // Query C depends on the first read of A via B. A single row
        // kernel cannot consume that query while also producing its input.
        let extra = layers[0].0.attention(&mut op, &layers[2].2, None)?;
        g.output("extra", &extra)?;
    }
    for (i, (next, _, _)) in layers.iter().skip(3).enumerate() {
        g.kv_state_output(&format!("more_out_{i}"), next)?;
    }
    g.kv_state_output("b_out", &layers[1].0)?;
    g.output("logits", &logits)?;
    g.kv_state_output("c_out", &layers[2].0)?;
    g.output("tap", &layers[0].1)?;
    g.kv_state_output("a_out", &layers[0].0)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes_with_weights(
        &bytes,
        ".",
        &Default::default(),
    )?)
}

fn open(ab: KvOwner, c: KvOwner) -> anyhow::Result<InvocationSession> {
    let (g, weights) = stack(Edges::Sequential, 0)?;
    Ok(InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("b", ab.clone()), ("c", c), ("a", ab)],
    )?)
}

#[test]
fn dispatch_order_and_last_use_follow_tensor_edges() -> anyhow::Result<()> {
    let (mut g, _) = stack(Edges::Sequential, 0)?;
    let roots = g.inputs()[..3]
        .iter()
        .map(|&input| NativeKvInput {
            input,
            capacity: 8.try_into().unwrap(),
        })
        .collect::<Vec<_>>();
    let graph = NativeStateGraph::new(g.clone(), &roots).map_err(anyhow::Error::msg)?;
    let part = graph
        .partition_kv_rows()
        .expect("three dependent histories");
    assert_eq!(part.waves.len(), 3);
    let mut nodes = part.consumers.as_ref().unwrap().nodes().len();
    for (index, wave) in part.waves.iter().enumerate() {
        assert_eq!(wave.regions, index..index + 1);
        let (region, wire) = &part.regions[index];
        assert_eq!(wire.history, roots[2 - index].input);
        let stage = wave.projections.as_ref().unwrap();
        nodes += stage.nodes().len() + region.nodes().len();
        for (_, id) in &wire.projections {
            assert!(wave.release.contains(id));
        }
        assert!(!wave.release.contains(&part.regions[0].1.outputs[0]));
    }
    assert_eq!(nodes, g.num_nodes());
    // The intermediate hidden input is also the next residual connection.
    let second = part.waves[1].projections.as_ref().unwrap();
    let third = part.waves[2].projections.as_ref().unwrap();
    let skip = second
        .outputs()
        .iter()
        .find(|id| third.input_ids().contains(id))
        .unwrap();
    assert!(!part.waves[1].release.contains(skip));
    assert!(part.waves[2].release.contains(skip));
    assert!(
        part.waves[2]
            .release
            .contains(&part.regions[1].1.outputs[0])
    );

    // Stale inferred shapes cannot stand in for the real permutation.
    let tap = part.regions[0].1.outputs[0];
    let transpose = g.consumers(tap)[0];
    g.node_mut(transpose)
        .attributes_mut()
        .insert("perm".into(), nxrt_ir::Attribute::Ints(vec![0, 1, 2, 3]));
    assert!(NativeStateGraph::new(g, &roots).is_err());
    Ok(())
}

#[test]
fn grouping_readers_can_introduce_a_cycle_in_an_acyclic_graph() -> anyhow::Result<()> {
    let (g, weights) = stack(Edges::ReadBack, 0)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(pool(8)?));
    let mut session = InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("a", owner.clone()), ("b", owner.clone()), ("c", owner)],
    )?;
    assert!(session.row_provider().is_none());
    let x = Tensor::from_f32(&[1, 1, 3], &[1., 2., 3.])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 1], &[1])?;
    let [a, b, c] = [
        session.empty("a")?,
        session.empty("b")?,
        session.empty("c")?,
    ];
    let result = session.invoke(
        &[("hidden", &x), ("visible", &mask)],
        &[("a", &a), ("b", &b), ("c", &c)],
    )?;
    assert_eq!(
        result.tensor("tap")?.to_vec_f32(),
        result.tensor("extra")?.to_vec_f32()
    );
    Ok(())
}

#[test]
fn two_biased_layers_around_a_masked_layer_keep_history_in_pages() -> anyhow::Result<()> {
    compare_scored_layers(Edges::MixedBias)
}

#[test]
fn sink_gates_feed_the_next_layers_projections_without_exporting_history() -> anyhow::Result<()> {
    compare_scored_layers(Edges::Sinks)
}

#[test]
fn shared_visibility_with_version_local_bias_and_normalizers_stays_paged() -> anyhow::Result<()> {
    compare_scored_layers(Edges::MaskedBias)
}

#[test]
fn padding_is_shared_until_the_last_reader_and_rejects_a_forged_cast() -> anyhow::Result<()> {
    let (mut g, _) = stack(Edges::Padding(DataType::Int64), 0)?;
    let roots = g.inputs()[..3]
        .iter()
        .map(|&input| NativeKvInput {
            input,
            capacity: 8.try_into().unwrap(),
        })
        .collect::<Vec<_>>();
    let graph = NativeStateGraph::new(g.clone(), &roots).map_err(anyhow::Error::msg)?;
    let part = graph.partition_kv_rows().expect("paged stack");
    let mask = g
        .nodes()
        .values()
        .find(|n| n.op_type == "KVAttention")
        .unwrap()
        .inputs()[2]
        .unwrap();
    let expand = g.node(g.value(mask).producer().unwrap());
    let cast = g.value(expand.inputs()[0].unwrap()).producer().unwrap();
    assert_eq!(part.waves.len(), 3);
    for (i, wave) in part.waves.iter().enumerate() {
        let stage = wave.projections.as_ref().unwrap();
        assert_eq!(stage.nodes().contains(&cast), i == 0);
        assert_eq!(stage.outputs().contains(&mask), i == 0);
        assert_eq!(wave.release.contains(&mask), i == 2);
    }
    g.node_mut(cast).attributes_mut().insert(
        "to".into(),
        nxrt_ir::Attribute::Int(i64::from(DataType::Float32.to_onnx())),
    );
    assert!(NativeStateGraph::new(g, &roots).is_err());
    Ok(())
}

#[test]
fn shared_padding_matches_explicit_masks_across_prefill_and_decode() -> anyhow::Result<()> {
    for dtype in [DataType::Int64, DataType::Bool, DataType::Int32] {
        compare_scored_layers(Edges::Padding(dtype))?;
    }
    Ok(())
}

fn compare_scored_layers(edges: Edges) -> anyhow::Result<()> {
    let padding = match edges {
        Edges::Padding(dtype) => Some(dtype),
        _ => None,
    };
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(16)?));
    let (graph, weights) = stack(edges, 0)?;
    let session = |owner: KvOwner| -> anyhow::Result<_> {
        Ok(InvocationSession::new(
            graph.clone(),
            weights.clone(),
            cpu()?,
            &[("b", owner.clone()), ("a", owner.clone()), ("c", owner)],
        )?)
    };
    let mut direct = session(owner)?;
    let dense = KvOwner::dense(8.try_into()?);
    let mut control = if padding.is_some() {
        let (g, w) = stack(Edges::Sinks, 0)?;
        InvocationSession::new(
            g,
            w,
            cpu()?,
            &[("a", dense.clone()), ("b", dense.clone()), ("c", dense)],
        )?
    } else {
        session(dense)?
    };
    assert!(direct.row_provider().is_some());
    let initial = |s: &InvocationSession| -> anyhow::Result<_> {
        Ok([s.empty("a")?, s.empty("b")?, s.empty("c")?])
    };
    let mut past = initial(&direct)?;
    let mut oracle = initial(&control)?;
    for (t, length) in [(2, 2), (1, 3)] {
        let x = Tensor::from_f32(&[1, t, 3], &[0., 2., 3., -1., 1., 4.][..t * 3])?;
        let data: &[u8] = if padding.is_some() {
            &[0, 1, 0, 1]
        } else {
            &[1, 0, 1, 1]
        };
        let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, t, length], &data[..t * length])?;
        let projected = match padding {
            Some(DataType::Int64) => Tensor::from_i64(&[1, length], &[0, -3, 0][..length])?,
            Some(DataType::Int32) => Tensor::from_raw(
                DataType::Int32,
                vec![1, length],
                &[0i32, 2, 0]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>()[..4 * length],
            )?,
            Some(_) => Tensor::from_raw(DataType::Bool, vec![1, length], &data[..length])?,
            None => mask.clone(),
        };
        let run = |s: &mut InvocationSession,
                   [a, b, c]: &mut [StateValue; 3],
                   mask: &Tensor|
         -> anyhow::Result<_> {
            let y = s.invoke(
                &[("visible", mask), ("hidden", &x)],
                &[("c", c), ("a", a), ("b", b)],
            )?;
            *a = y.state("a_out")?.clone();
            *b = y.state("b_out")?.clone();
            *c = y.state("c_out")?.clone();
            Ok(y)
        };
        if padding == Some(DataType::Int64) {
            let short = Tensor::from_i64(&[1, 1], &[1])?;
            assert!(run(&mut direct, &mut past, &short).is_err());
        } else if padding == Some(DataType::Bool) {
            let invalid = Tensor::from_raw(DataType::Bool, vec![1, length], &[0, 2, 0][..length])?;
            let Err(err) = run(&mut direct, &mut past, &invalid) else {
                panic!("noncanonical Boolean padding reached the reader");
            };
            assert!(err.to_string().contains("0 or 1"), "{err}");
        }
        let actual = run(&mut direct, &mut past, &projected)?;
        let expected = run(&mut control, &mut oracle, &mask)?;
        for name in ["tap", "logits"] {
            let y = actual.tensor(name)?;
            let want = expected.tensor(name)?;
            assert_eq!(y.shape, want.shape);
            for (x, y) in y.to_vec_f32().into_iter().zip(want.to_vec_f32()) {
                assert!((x - y).abs() < 2e-5 * (1. + y.abs()), "{name}: {x} vs {y}");
            }
        }
        for state in &past {
            assert_eq!(state.history()?.length, length);
        }
    }
    assert_eq!(counts.calls(), (3, 0, 6));
    Ok(())
}

#[test]
fn dependent_rows_and_chunks_match_dense_across_calls() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(16)?));
    let dense = KvOwner::dense(8.try_into()?);
    let mut direct = open(owner.clone(), owner)?;
    let mut control = open(dense.clone(), dense)?;
    assert!(direct.row_provider().is_some());
    let initial = |s: &InvocationSession| -> anyhow::Result<_> {
        Ok([s.empty("a")?, s.empty("b")?, s.empty("c")?])
    };
    let mut past = initial(&direct)?;
    let mut oracle = initial(&control)?;
    for (step, t) in [1, 1, 2, 1].into_iter().enumerate() {
        let length = past[0].history()?.length + t;
        let x = Tensor::from_f32(&[1, t, 3], &[step as f32, 2., 3., -1., 1., 4.][..t * 3])?;
        // Single rows revisit the preceding position, including the last
        // element of the tensor chunk. Select one key for exact comparisons.
        let visible = length.saturating_sub(if t == 1 { 2 } else { 1 });
        let mask = Tensor::from_raw(
            DataType::Bool,
            vec![1, 1, t, length],
            &(0..t * length)
                .map(|i| u8::from(i % length == visible))
                .collect::<Vec<_>>(),
        )?;
        let run = |s: &mut InvocationSession, [a, b, c]: &[StateValue; 3]| -> anyhow::Result<_> {
            Ok(s.invoke(
                &[("visible", &mask), ("hidden", &x)],
                &[("c", c), ("a", a), ("b", b)],
            )?)
        };
        let (i, e, a) = counts.calls();
        let actual = run(&mut direct, &past)?;
        assert_eq!(
            counts.calls(),
            if t == 1 {
                (i, e, a + 3)
            } else {
                (i + 3, e + 3, a)
            }
        );
        let expected = run(&mut control, &oracle)?;
        for name in ["logits", "tap"] {
            let y = actual.tensor(name)?;
            let want = expected.tensor(name)?;
            assert_eq!(y.shape, want.shape);
            assert_eq!(y.to_vec_f32(), want.to_vec_f32());
        }
        for (index, name) in ["a_out", "b_out", "c_out"].into_iter().enumerate() {
            past[index] = actual.state(name)?.clone();
            oracle[index] = expected.state(name)?.clone();
            assert_eq!(past[index].history()?.length, length);
            for (x, v) in past[index].export()?.iter().zip(oracle[index].export()?) {
                assert_eq!(x.to_vec_f32(), v.to_vec_f32());
            }
        }
    }
    Ok(())
}

#[test]
fn last_store_failure_releases_all_private_layers_without_retry() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let first = pool(8)?;
    let last = one_row_pool()?;
    let session = open(
        KvOwner::with_store(8.try_into()?, counts.observe(first.clone())),
        KvOwner::with_store(8.try_into()?, counts.observe(last.clone())),
    )?;
    assert!(session.row_provider().is_some());
    let head = StateSlots::start(&[
        ("a", session.empty("a")?),
        ("c", session.empty("c")?),
        ("b", session.empty("b")?),
    ])?;
    let mut bound = session.bind_slots(&[("c", "c_out"), ("a", "a_out"), ("b", "b_out")].map(
        |(name, out)| SlotBinding {
            slot: name,
            input: name,
            successor: Some(out),
        },
    ))?;
    let x = Tensor::from_f32(&[1, 1, 3], &[1., 2., 3.])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 1], &[1])?;
    // Only the first layer is row-local. Later K/V producers read a
    // context that can see future rows even though they preserve T.
    let chunk = Tensor::zeros(DataType::Float32, vec![1, 2, 3])?;
    let all = Tensor::from_raw(DataType::Bool, vec![1, 1, 2, 2], &[1; 4])?;
    let base = head.version()?;
    let before = counts.calls();
    let error = bound
        .stage_append_chunk(
            head.reserve(&base)?,
            &[("hidden", &chunk), ("visible", &all)],
        )
        .err()
        .expect("a shape proof must not authorize a cut");
    assert!(error.to_string().contains("row-local"), "{error}");
    assert_eq!(head.version()?, base);
    assert_eq!(counts.calls(), before);
    let base = bound
        .run(
            head.reserve(&head.version()?)?,
            &[("hidden", &x), ("visible", &mask)],
        )?
        .state;
    let live = (first.live_page_counts()?, last.live_page_counts()?);
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 2], &[0, 1])?;
    let ticket = head.reserve(base.version())?;
    let receipt = ticket.receipt();
    let err = bound
        .stage(ticket, &[("hidden", &x), ("visible", &mask)])
        .err()
        .expect("last store has no spare private page");
    assert!(err.to_string().contains("paged KV"), "{err}");
    assert_eq!(counts.calls(), (3, 0, 6));
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(head.version()?, *base.version());
    assert_eq!((first.live_page_counts()?, last.live_page_counts()?), live);
    assert!(!bound.session().has_tensor_projection());
    for name in ["a", "b", "c"] {
        assert_eq!(base.get().get(name)?.history()?.length, 1);
    }
    Ok(())
}

#[test]
fn compact_stages_scale_with_live_values_and_share_the_original_weights() -> anyhow::Result<()> {
    use nxrt_ir::WeightRef;
    let mut slots = Vec::new();
    for depth in [3, 6, 33] {
        let (g, _weights) = stack(Edges::Sequential, depth - 3)?;
        let roots = g.inputs()[..depth]
            .iter()
            .map(|&input| NativeKvInput {
                input,
                capacity: 8.try_into().unwrap(),
            })
            .collect::<Vec<_>>();
        let admitted = NativeStateGraph::new(g, &roots).map_err(anyhow::Error::msg)?;
        let src = admitted.graph();
        let plan = admitted.partition_kv_rows().expect("dependent histories");
        assert_eq!(plan.waves.len(), depth);
        let mut total = 0;
        let mut remapped = false;
        for stage in plan
            .waves
            .iter()
            .map(|w| w.projections.as_ref().unwrap())
            .chain(plan.consumers.iter())
        {
            let local = stage.materialize()?;
            assert_eq!(local.nodes().capacity(), stage.nodes().len());
            assert_eq!(local.values().capacity(), local.values().len());
            total += local.nodes().capacity() + local.values().capacity();
            assert_eq!(local.inputs().len(), stage.input_ids().len());
            assert_eq!(local.outputs().len(), stage.outputs().len());
            for (&old, &new) in stage
                .input_ids()
                .iter()
                .chain(stage.outputs())
                .zip(local.inputs().iter().chain(local.outputs()))
            {
                remapped |= old != new;
                assert_eq!(src.value(old).name, local.value(new).name);
                assert_eq!(
                    src.value(old).tensor_shape(),
                    local.value(new).tensor_shape()
                );
                assert_eq!(src.value(old).declared_type, local.value(new).declared_type);
            }
            assert_eq!(local.initializers().len(), stage.initializers().len());
            for &id in stage.initializers() {
                let WeightRef::Inline(original) = src.initializer(id).unwrap() else {
                    panic!("inline fixture")
                };
                assert!(
                    local
                        .initializers()
                        .values()
                        .any(|w| matches!(w,WeightRef::Inline(t) if Arc::ptr_eq(t,original)))
                );
            }
        }
        assert!(remapped);
        slots.push(total);
    }
    // Repeating the same block ten times adds ten times as many slots.
    assert_eq!(slots[2] - slots[0], 10 * (slots[1] - slots[0]), "{slots:?}");
    Ok(())
}

#[test]
fn independent_branches_join_before_a_shared_projection() -> anyhow::Result<()> {
    let (g, _) = stack(Edges::Join, 0)?;
    let roots = g.inputs()[..3]
        .iter()
        .map(|&input| NativeKvInput {
            input,
            capacity: 8.try_into().unwrap(),
        })
        .collect::<Vec<_>>();
    let graph = NativeStateGraph::new(g, &roots).map_err(anyhow::Error::msg)?;
    let plan = graph.partition_kv_rows().expect("two branches and a join");
    assert_eq!(plan.waves.len(), 2);
    assert_eq!(plan.waves[0].regions, 0..2);
    assert_eq!(plan.waves[1].regions, 2..3);
    let join = plan.waves[1].projections.as_ref().unwrap();
    for (_, wire) in &plan.regions[..2] {
        assert!(join.input_ids().contains(&wire.outputs[0]));
    }
    assert_eq!(plan.regions[2].1.history, roots[0].input);
    join.materialize()?;
    Ok(())
}
