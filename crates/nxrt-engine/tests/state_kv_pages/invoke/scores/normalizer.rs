//! Use the actual masked-score reduction from a learned attention sink.
//! The gate remains ordinary graph code and can consume the same result as a caller.
use super::*;
use nxrt_ir::{Attribute, state::KvScoreMode};
use nxrt_mobius::builder::Input;

fn model(mode: KvScoreMode, axis: i64, expose: bool) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 16,
        max_inline_bytes: 128,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let l = g.symbol("length")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), 3.into(), 2.into()],
    )?;
    let sink = g.input(
        "sink",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into(), 1.into()],
    )?;
    let mask = g.input(
        "visible",
        DataType::Bool,
        vec![1.into(), 1.into(), 3.into(), l],
    )?;
    let mut op = g.ops();
    let options = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            left: Some(2),
            right: None,
        },
        scale: Some(0.25),
        softcap: Some(1.5),
    };
    let [y, scores] = history.attention_with_scores(&mut op, &q, options, Some(&mask), mode)?;
    let z = op.onnx(
        "ReduceLogSumExp",
        &[(&scores).into(), Input::Ints(&[axis])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let plain = history.attention(&mut op, &q, None)?;
    if axis == -1 || axis == 3 {
        let diff = op.sub(&z, &sink)?;
        let gate = op.unary("Sigmoid", &diff)?;
        let result = op.mul(&y, &gate)?;
        g.output("gated", &result)?;
    }
    // Public order differs from dispatch order.
    g.output("plain", &plain)?;
    g.output("z", &z)?;
    g.output("y", &y)?;
    if expose {
        g.output("scores", &scores)?;
    }
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn sink_gate_and_public_reduction_share_the_softmax_work() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let cap = 8.try_into()?;
    let owner = KvOwner::with_store(cap, counts.observe(pool(8)?));
    let graph = model(KvScoreMode::Masked, -1, false)?;
    let q = Tensor::from_f32(
        &[1, 2, 3, 2],
        &[1., 0., 1., 0., 1., 0., -1., 0., -1., 0., -1., 0.],
    )?;
    let sink = Tensor::from_f32(&[1, 2, 1, 1], &[-1., 1.])?;
    let mut sessions = [
        session(graph.clone(), cpu()?, &KvOwner::dense(cap))?,
        session(graph.clone(), cpu()?, &owner)?,
        projected(graph, owner)?,
    ];
    for length in [4, 6] {
        let hidden = (0..3 * length)
            .map(|i| u8::from(i / length != 1 && i % length != 2))
            .collect::<Vec<_>>();
        let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 3, length], &hidden)?;
        let pair = |f: fn(usize) -> [f32; 2]| {
            Tensor::from_f32(
                &[1, 1, length, 2],
                &(0..length).flat_map(f).collect::<Vec<_>>(),
            )
        };
        let mut results = Vec::new();
        for (index, s) in sessions.iter_mut().enumerate() {
            let state = s.initial(
                "kv_tensor_0",
                [pair(|i| [i as f32 * 4., 0.])?, pair(|i| [i as f32, 1.])?],
            )?;
            results.push(s.invoke(
                &[("visible", &mask), ("q", &q), ("sink", &sink)],
                &[("kv_tensor_0", &state)],
            )?);
            assert_eq!(s.has_tensor_projection(), index == 0, "session {index}");
        }
        for name in ["z", "y", "gated", "plain"] {
            let expected = results[0].tensor(name)?;
            for result in &results[1..] {
                let got = result.tensor(name)?;
                assert_eq!(got.shape, expected.shape);
                for (a, b) in got.to_vec_f32().into_iter().zip(expected.to_vec_f32()) {
                    assert!(
                        a == b || (a - b).abs() < 2e-5,
                        "{name} length {length}: {a} vs {b}"
                    );
                }
            }
        }
        let z = results[1].tensor("z")?;
        assert_eq!(z.shape, [1, 2, 3, 1]);
        let gated = results[1].tensor("gated")?.to_vec_f32();
        for (i, actual) in z.to_vec_f32().into_iter().enumerate() {
            let end = length - 2 + i % 3;
            let sign = if i < 3 { 1f64 } else { -1. };
            let mut sum = 0.;
            let mut weighted = 0.;
            for j in end.saturating_sub(3)..end {
                if hidden[i % 3 * length + j] == 0 {
                    continue;
                }
                let weight = (1.5 * (sign * j as f64 / 1.5).tanh()).exp();
                weighted += weight * j as f64;
                sum += weight;
            }
            if sum == 0. {
                assert_eq!(actual, f32::NEG_INFINITY);
            } else {
                assert!((f64::from(actual) - sum.ln()).abs() < 2e-5);
            }
            let denom = sum + (-sign).exp();
            assert!((f64::from(gated[2 * i]) - weighted / denom).abs() < 2e-5);
            assert!((f64::from(gated[2 * i + 1]) - sum / denom).abs() < 2e-5);
        }
    }
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn cpu_tensor_normalizer_elides_only_private_masked_scores() -> anyhow::Result<()> {
    use nxrt_ir::state::{NativeKvInput, lower_kv};
    const L: usize = 32768;
    const H: usize = 4;
    const U: usize = 16;
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 6,
        max_inline_bytes: 32,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), H.into(), U.into(), 2.into()],
    )?;
    let len = g.symbol("keys")?;
    let keep = g.input("keep", DataType::Bool, vec![len])?;
    let [y, scores] = history.attention_with_scores(
        &mut g.ops(),
        &q,
        KvAttentionOptions {
            visibility: KvVisibility {
                causal: true,
                ..Default::default()
            },
            scale: Some(0.25),
            softcap: Some(1.5),
        },
        Some(&keep),
        KvScoreMode::Masked,
    )?;
    let z = g.ops().onnx(
        "ReduceLogSumExp",
        &[(&scores).into(), Input::Ints(&[-1])],
        &[],
    )?;
    g.output("y", &y)?;
    g.output("z", &z)?;
    let source = g.finish()?;
    let input = NativeKvInput {
        input: source.inputs()[0],
        capacity: L.try_into()?,
    };
    let flat = lower_kv(source, &[input])
        .map_err(anyhow::Error::msg)?
        .graph;
    let names: Vec<_> = flat.inputs()[..2]
        .iter()
        .map(|&id| flat.value(id).name.clone().unwrap())
        .collect();
    let mut observed = flat.clone();
    let raw = observed
        .nodes()
        .values()
        .find(|n| n.op_type == "Attention")
        .unwrap()
        .outputs()[3]
        .unwrap();
    observed.add_output(raw);
    let mut reference = InferenceSession::from_graph(observed)?;
    let mut fused = InferenceSession::from_graph(flat)?;
    let has_reduction = |s: &InferenceSession| {
        s.graph()
            .nodes()
            .values()
            .any(|n| n.op_type == nxrt_ir::storage_attention::WITH_LOG_NORMALIZER)
    };
    assert!(!has_reduction(&reference));
    assert!(has_reduction(&fused));
    let q = Tensor::from_f32(
        &[1, H, U, 2],
        &(0..H * U).flat_map(|i| [i as f32, -1.]).collect::<Vec<_>>(),
    )?;
    for length in [U, L] {
        let k = Tensor::from_f32(
            &[1, 1, length, 2],
            &(0..length)
                .flat_map(|i| [(i % 7) as f32, 2.])
                .collect::<Vec<_>>(),
        )?;
        let v = Tensor::from_f32(
            &[1, 1, length, 1],
            &(0..length).map(|i| (i % 3) as f32).collect::<Vec<_>>(),
        )?;
        let mut mask = vec![0; length];
        mask[length - U + 1..].fill(1);
        let keep = Tensor::from_raw(DataType::Bool, vec![length], &mask)?;
        let feeds = [
            (names[0].as_str(), &k),
            (names[1].as_str(), &v),
            ("q", &q),
            ("keep", &keep),
        ];
        let expected = reference.run(&feeds)?;
        assert_eq!(expected[2].shape, [1, H, U, length]);
        let (result, [total, largest]) =
            allocation_observer::requested_bytes(|| fused.run(&feeds).map_err(anyhow::Error::from));
        let actual = result?;
        assert_eq!(actual[1].shape, [1, H, U, 1]);
        assert_eq!(actual[1].to_vec_f32()[0], f32::NEG_INFINITY);
        for i in 0..2 {
            assert_eq!(actual[i].to_vec_f32(), expected[i].to_vec_f32());
        }
        if length == L {
            assert!(
                total < H * U * L * 4,
                "requested {total}, largest {largest}"
            );
        }
    }
    Ok(())
}

#[test]
fn a_normalizer_requires_only_masked_scores_and_the_exact_key_axis() -> anyhow::Result<()> {
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(pool(4)?));
    for (mode, axis, expose, accepted) in [
        (KvScoreMode::Masked, 3, false, true),
        (KvScoreMode::Masked, 1, false, false),
        (KvScoreMode::Masked, -1, true, false),
        (KvScoreMode::Raw, -1, false, false),
        (KvScoreMode::Capped, -1, false, false),
        (KvScoreMode::Probabilities, -1, false, false),
    ] {
        let g = model(mode, axis, expose)?;
        for s in [
            session(g.clone(), cpu()?, &owner)?,
            projected(g, owner.clone())?,
        ] {
            assert_eq!(
                s.row_provider().is_some(),
                accepted,
                "{mode:?} axis {axis} expose {expose}"
            );
        }
    }
    Ok(())
}

#[test]
fn long_read_returns_one_normalizer_per_row_and_validates_ep_completion() -> anyhow::Result<()> {
    use nxrt_ep_api::state_region::{KvRowDispatch, KvRowReader, StateRegion};
    use nxrt_ir::state::{KvHistory, NativeKvInput, NativeStateGraph};
    use std::sync::atomic::{AtomicUsize, Ordering};
    const LENGTH: usize = 8192;
    #[derive(Default)]
    struct Bank {
        keys: AtomicUsize,
        values: AtomicUsize,
    }
    impl KvRowReader for Bank {
        fn key(&self, _: usize, _: usize) -> nxrt_ep_api::Result<&[f32]> {
            self.keys.fetch_add(1, Ordering::Relaxed);
            Ok(&[1000., 0.])
        }
        fn value(&self, _: usize, _: usize) -> nxrt_ep_api::Result<&[f32]> {
            self.values.fetch_add(1, Ordering::Relaxed);
            Ok(&[1., 2.])
        }
    }
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 3,
        max_inline_bytes: 128,
    });
    let history = g.kv_state_input("kv")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), 3.into(), 2.into()],
    )?;
    let [y, scores] = history.attention_with_scores(
        &mut g.ops(),
        &q,
        KvAttentionOptions {
            scale: Some(1.),
            ..Default::default()
        },
        None,
        KvScoreMode::Masked,
    )?;
    let z = g.ops().onnx(
        "ReduceLogSumExp",
        &[(&scores).into(), Input::Ints(&[3])],
        &[],
    )?;
    g.output("z", &z)?;
    g.output("y", &y)?;
    let g = g.finish()?;
    let input = NativeKvInput {
        input: g.inputs()[0],
        capacity: LENGTH.try_into()?,
    };
    let admitted = NativeStateGraph::new(g, &[input]).map_err(anyhow::Error::msg)?;
    let mut partition = admitted.partition_kv_rows().expect("one read");
    let (region, _) = partition.regions.pop().unwrap();
    assert!(region.reader_options().next().unwrap().log_normalizer);
    let cpu = CpuExecutionProvider::new()?;
    let program = StateProgram::select(region, &[&cpu])?.program.unwrap();
    let rows = program
        .region()
        .bind_chunk(
            KvHistory {
                batch: 1,
                heads: 1,
                length: LENGTH,
                key_width: 2,
                value_width: 2,
            },
            3.try_into()?,
            KvRowInputs::unmasked(&[("q", &[1.; 12])]),
        )
        .map_err(anyhow::Error::msg)?;
    let bank = Bank::default();
    let mut result = program.dispatch(KvRowDispatch::for_read(&rows, &bank))?;
    assert_eq!(bank.keys.load(Ordering::Relaxed), 6 * LENGTH);
    assert_eq!(bank.values.load(Ordering::Relaxed), 6 * LENGTH);
    assert_eq!(result[0], [1., 2.].repeat(6));
    assert_eq!(result[1], vec![1000. + (LENGTH as f32).ln(); 6]);
    let mut call = KvRowDispatch::for_read(&rows, &bank);
    call.acquire()?;
    result[1].pop();
    assert!(KvRowRegion::validate_completion(&call, &result).is_err());
    result.pop();
    assert!(KvRowRegion::validate_completion(&call, &result).is_err());
    Ok(())
}

#[test]
fn causal_readers_share_one_padding_row_but_align_their_own_queries() -> anyhow::Result<()> {
    causal_readers(2, false)
}

#[test]
fn different_query_heads_align_masks_and_normalizers() -> anyhow::Result<()> {
    causal_readers(4, true)
}

fn causal_readers(heads: usize, symbolic_mask: bool) -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 128,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let short = g.input(
        "short",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into(), 2.into()],
    )?;
    let long = g.input(
        "long",
        DataType::Float32,
        vec![1.into(), heads.into(), 3.into(), 2.into()],
    )?;
    // Both readers accept a singleton at run time. A projected mask
    // expanded for the short reader cannot be reused for the long one.
    let mask_heads = if symbolic_mask {
        g.symbol("mask_heads")?
    } else {
        1.into()
    };
    let mask = g.input(
        "keep",
        DataType::Bool,
        vec![1.into(), mask_heads, 1.into(), 4.into()],
    )?;
    let mut options = KvAttentionOptions::default();
    options.visibility.causal = true;
    let mut ops = g.ops();
    let one = history.attention_with_options(&mut ops, &short, options, Some(&mask))?;
    let [many, scores] = history.attention_with_scores(
        &mut ops,
        &long,
        options,
        Some(&mask),
        KvScoreMode::Masked,
    )?;
    let z = ops.onnx(
        "ReduceLogSumExp",
        &[(&scores).into(), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    g.output("z", &z)?;
    g.output("many", &many)?;
    g.output("one", &one)?;
    let graph = g.finish()?;
    let calls = StoreCounts::chunks();
    let cap = 4.try_into()?;
    let owner = KvOwner::with_store(cap, calls.observe(pool(4)?));
    let short = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let long = Tensor::zeros(DataType::Float32, vec![1, heads, 3, 2])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 4], &[1, 0, 1, 1])?;
    for (index, mut s) in [
        session(graph.clone(), cpu()?, &KvOwner::dense(cap))?,
        session(graph.clone(), cpu()?, &owner)?,
        projected(graph, owner)?,
    ]
    .into_iter()
    .enumerate()
    {
        let state = s.initial(
            "kv_tensor_0",
            [
                Tensor::zeros(DataType::Float32, vec![1, 1, 4, 2])?,
                Tensor::from_f32(&[1, 1, 4, 2], &[2., 2., 4., 4., 6., 6., 12., 12.])?,
            ],
        )?;
        let result = s.invoke(
            &[("long", &long), ("keep", &mask), ("short", &short)],
            &[("kv_tensor_0", &state)],
        )?;
        assert_eq!(s.has_tensor_projection(), index == 0, "session {index}");
        let last = 20f32 / 3.;
        for (name, h, n, width, expected) in [
            ("one", 2, 1, 2, vec![last; 4]),
            (
                "many",
                heads,
                3,
                2,
                [2., 2., 4., 4., last, last].repeat(heads),
            ),
            ("z", heads, 3, 1, [0., 2f32.ln(), 3f32.ln()].repeat(heads)),
        ] {
            let y = result.tensor(name)?;
            assert_eq!(y.shape, [1, h, n, width]);
            for (a, b) in y.to_vec_f32().into_iter().zip(expected) {
                assert!((a - b).abs() < 2e-5, "session {index} {name}: {a} vs {b}");
            }
        }
    }
    assert_eq!(calls.calls(), (2, 0, 0));
    assert_eq!(calls.reads(), 2);
    Ok(())
}
