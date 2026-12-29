use super::*;
use nxrt_ir::state::KvVisibility;

#[test]
fn fixed_prefix_slices_one_bank_with_independent_score_operands() -> Result<()> {
    for rank in [0, 2, 3, 4] {
        check_fixed_prefix(rank)?;
    }
    Ok(())
}

fn check_fixed_prefix(rank: usize) -> Result<()> {
    use nxrt_ir::state::lower_fixed_attention_prefix;
    let mut g = builder();
    let cache = g.indexed_kv_input("kv", 0, spec(), StateAliasing::Forbidden)?;
    let t = g.symbol("tokens")?;
    let rows = vec![1.into(), 1.into(), t, 1.into()];
    let q = g.input("q", DataType::Float32, rows.clone())?;
    let k = g.input("k", DataType::Float32, rows.clone())?;
    let v = g.input("v", DataType::Float32, rows)?;
    let pos = g.input("pos", DataType::Int64, vec![1.into(), t])?;
    let keep = g.input("keep", DataType::Bool, vec![1.into(), 8.into()])?;
    let bias = g.input(
        "bias",
        DataType::Float32,
        [1.into(), 1.into(), t, 8.into()][4 - rank..].to_vec(),
    )?;
    let mut op = g.ops();
    let start = op.onnx(
        "Gather",
        &[(&pos).into(), Input::I64(0)],
        &[("axis", Attribute::Int(1))],
    )?;
    let count = op.onnx(
        "Shape",
        &[(&pos).into()],
        &[("start", Attribute::Int(1)), ("end", Attribute::Int(2))],
    )?;
    let end = op.add(&start, &count)?;
    let next = op.kv_indexed_update(&cache, &k, &v, &start)?;
    let padding = op.kv_padding(&keep)?;
    let mut read = |left, mask| {
        op.kv_indexed_attention(
            &q,
            &next,
            IndexedKvRead::Prefix {
                valid_lengths: &end,
                options: KvAttentionOptions {
                    visibility: KvVisibility {
                        causal: true,
                        left,
                        right: None,
                    },
                    ..Default::default()
                },
            },
            mask,
        )
    };
    let all = read(None, None)?;
    let holes = read(None, Some(&padding))?;
    let local = read(Some(1), Some(&padding))?;
    let biased = read(None, Some(&bias))?;
    for (name, y) in [
        ("all", all),
        ("holes", holes),
        ("local", local),
        ("biased", biased),
    ] {
        g.output(name, &y)?;
    }
    g.kv_output(&cache, &next)?;
    let full = g.finish_component()?.into_parts().0;
    let mut malformed = full.clone();
    let last = malformed
        .nodes()
        .values()
        .find(|n| {
            n.op_type == "Attention"
                && n.inputs()[3].is_some_and(|id| malformed.value(id).dtype() == DataType::Float32)
        })
        .unwrap();
    let operand = last.inputs()[3].unwrap();
    malformed
        .value_mut(operand)
        .set_tensor_facts(DataType::Float32, vec![1.into(), 1.into(), t, 7.into()]);
    assert!(
        lower_fixed_attention_prefix(&mut malformed, 8)
            .unwrap_err()
            .contains("capacity 8")
    );
    assert_eq!(malformed.num_nodes(), full.num_nodes());
    for node in full.nodes().values() {
        assert_eq!(malformed.node(node.id()).inputs(), node.inputs());
    }
    let mut bounded = full.clone();
    lower_fixed_attention_prefix(&mut bounded, 8).unwrap();
    // Slice K, V and the shared key mask. A scalar bias has no key axis.
    assert_eq!(
        bounded
            .nodes()
            .values()
            .filter(|n| n.op_type == "Slice")
            .count(),
        3 + usize::from(rank != 0)
    );
    let run = |graph| {
        let bank = [1, 1, 8, 1];
        let rows = [1, 1, 2, 1];
        let mut scores = [0.; 16];
        scores[..8].fill(f32::NEG_INFINITY);
        scores[8] = f32::NEG_INFINITY;
        session(graph)
            .run(&[
                ("past_state.0.key", &float(&bank, &[0.; 8])),
                (
                    "past_state.0.value",
                    &float(&bank, &[2., 99., 99., 99., 99., 99., 99., 99.]),
                ),
                ("q", &float(&rows, &[0.; 2])),
                ("k", &float(&rows, &[1., 2.])),
                ("v", &float(&rows, &[4., 6.])),
                ("pos", &int(&[1, 2], &[1, 2])),
                (
                    "keep",
                    &Tensor::from_raw(DataType::Bool, vec![1, 8], &[1, 0, 1, 1, 1, 1, 1, 1])
                        .unwrap(),
                ),
                (
                    "bias",
                    &float(
                        &[1, 1, 2, 8][4 - rank..],
                        if rank == 0 { &scores[..1] } else { &scores },
                    ),
                ),
            ])
            .unwrap()
            .into_iter()
            .map(|v| v.to_vec_f32())
            .collect::<Vec<_>>()
    };
    let actual = run(bounded);
    assert_eq!(actual, run(full));
    assert_eq!(actual[0], [3., 4.]);
    assert_eq!(actual[1], [2., 4.]);
    assert_eq!(actual[2], [2., 6.]);
    assert_eq!(actual[3], [0., if rank == 0 { 0. } else { 5. }]);
    assert_eq!(actual[5], [2., 4., 6., 99., 99., 99., 99., 99.]);
    Ok(())
}

// Both storage layouts consume the same chronological inputs. A full write
// rotates the ring by a different amount for each lane.
fn indexed(circular: bool, rank: usize) -> Result<Vec<Vec<f32>>> {
    let mut g = builder();
    let spec = KvSpec {
        batch: 2.into(),
        capacity: nz(4),
        ..spec()
    };
    let storage = if circular {
        spec.circular_slots()
    } else {
        spec.into()
    };
    let cache = g.indexed_kv_input("kv", 0, storage, StateAliasing::Forbidden)?;
    let time = g.symbol("queries")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![2.into(), 2.into(), time, 1.into()],
    )?;
    let row = vec![2.into(), 1.into(), 4.into(), 1.into()];
    let k = g.input("k", DataType::Float32, row.clone())?;
    let v = g.input("v", DataType::Float32, row)?;
    let start = g.input("start", DataType::Int64, vec![2.into()])?;
    let valid = g.input("valid", DataType::Int64, vec![2.into()])?;
    let bias = g.input(
        "bias",
        DataType::Float32,
        [1.into(), 2.into(), 1.into(), 4.into()][4 - rank..].to_vec(),
    )?;
    let keep = g.input(
        "keep",
        DataType::Bool,
        vec![2.into(), 1.into(), 1.into(), 4.into()],
    )?;
    let mut op = g.ops();
    let next = op.kv_indexed_update(&cache, &k, &v, &start)?;
    let read = |visibility| {
        let options = KvAttentionOptions {
            visibility,
            scale: Some(0.5),
            softcap: Some(2.),
        };
        if circular {
            IndexedKvRead::Circular {
                oldest: &start,
                valid_lengths: &valid,
                options,
            }
        } else {
            IndexedKvRead::Prefix {
                valid_lengths: &valid,
                options,
            }
        }
    };
    let local = KvVisibility {
        causal: true,
        left: Some(1),
        right: Some(1),
    };
    let y = op.kv_indexed_attention(&q, &next, read(local), Some(&bias))?;
    let padded = op.kv_indexed_attention(&q, &next, read(Default::default()), Some(&keep))?;
    let future = op.kv_indexed_attention(
        &q,
        &next,
        read(KvVisibility {
            left: Some(0),
            right: Some(1),
            causal: false,
        }),
        None,
    )?;
    let wide = op.kv_indexed_attention(
        &q,
        &next,
        read(KvVisibility {
            left: Some(i64::MAX),
            right: Some(i64::MAX),
            causal: false,
        }),
        Some(&keep),
    )?;
    g.output("local", &y)?;
    g.output("padded", &padded)?;
    g.output("future", &future)?;
    g.output("wide", &wide)?;
    g.kv_output(&cache, &next)?;
    let artifact = g.finish_component()?;
    let graph = artifact.graph();
    let gather: Vec<_> = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "GatherElements")
        .collect();
    crate::quality::assert_clean(graph);
    // The padded and wide readers share the same rotation of keep.
    assert_eq!(gather.len(), usize::from(circular));
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Gather")
            .count(),
        usize::from(circular && rank != 0)
    );
    assert!(!graph.nodes().values().any(|n| n.op_type == "Expand"));
    for rotate in gather {
        // A full per-query visibility grid must not leak into the gather.
        assert_eq!(
            graph.value(rotate.inputs()[0].unwrap()).shape()[2],
            Dim::Static(1)
        );
    }
    let mut s = session(artifact.into_parts().0);
    let bank = [2, 1, 4, 1];
    let outputs = s
        .run(&[
            ("past_state.0.key", &float(&bank, &[90.; 8])),
            ("past_state.0.value", &float(&bank, &[90.; 8])),
            ("q", &float(&[2, 2, 2, 1], &[1.; 8])),
            ("k", &float(&bank, &[1., 2., 3., 90., 1., 2., 3., 4.])),
            ("v", &float(&bank, &[1., 2., 3., 90., 1., 2., 3., 4.])),
            (
                "start",
                &int(&[2], if circular { &[3, 1] } else { &[0, 0] }),
            ),
            ("valid", &int(&[2], &[3, 4])),
            (
                "bias",
                &float(
                    &[1, 2, 1, 4][4 - rank..],
                    if rank == 0 {
                        &[0.5]
                    } else {
                        &[0., 0., 0., 0., 0., 1., f32::NEG_INFINITY, 0.]
                    },
                ),
            ),
            (
                "keep",
                &Tensor::from_raw(DataType::Bool, vec![2, 1, 1, 4], &[0, 1, 0, 1, 0, 0, 0, 0])
                    .unwrap(),
            ),
        ])
        .unwrap();
    assert_eq!(outputs[1].to_vec_f32(), outputs[3].to_vec_f32());
    Ok(outputs[..3].iter().map(Tensor::to_vec_f32).collect())
}

#[test]
fn indexed_readers_keep_logical_bias_windows_and_padding_across_wrap() -> Result<()> {
    let pair = |a: f32, b: f32, bias: f32| {
        let score = |k: f32| 2. * (k / 4.).tanh();
        let x = score(a).exp();
        let y = (score(b) + bias).exp();
        (a * x + b * y) / (x + y)
    };
    let a = pair(1., 2., 0.);
    let b = pair(2., 3., 0.);
    let c = pair(3., 4., 0.);
    let biased = pair(1., 2., 1.);
    for circular in [false, true] {
        let scalar = indexed(circular, 0)?;
        for (got, want) in scalar[0].iter().zip([a, b, a, b, b, c, b, c]) {
            assert!(
                (got - want).abs() < 1e-5,
                "circular={circular} got {got}, expected {want}"
            );
        }
        let actual = indexed(circular, 4)?;
        assert_eq!(actual, indexed(circular, 3)?);
        for (got, want) in actual.iter().zip([
            [a, b, biased, 2., b, c, 2., 4.],
            [2., 2., 2., 2., 0., 0., 0., 0.],
            [b, 3., b, 3., c, 4., c, 4.],
        ]) {
            assert_eq!(got.len(), want.len());
            for (x, y) in got.iter().zip(want) {
                assert!(
                    (x - y).abs() < 1e-5,
                    "circular={circular} got {got:?}, expected {want:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn append_and_immutable_readers_align_unequal_sequences_and_validate_bias() -> Result<()> {
    let mut g = builder();
    let past = g.symbol("past")?;
    let cache = g.kv_input("decoder", 0, spec(), past)?;
    let shape = vec![1.into(), 1.into(), past, 1.into()];
    let key = g.input("encoder_k", DataType::Float32, shape.clone())?;
    let value = g.input("encoder_v", DataType::Float32, shape)?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 1.into(), 2.into(), 1.into()],
    )?;
    let bias = g.input(
        "bias",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into(), past],
    )?;
    let mut op = g.ops();
    let bank = op.read_only_kv(&key, &value)?;
    let options = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            left: Some(1),
            right: None,
        },
        ..Default::default()
    };
    let old = op.kv_attention_with_options(&q, &cache, options, Some(&bias))?;
    let cross = op.kv_cross_attention_with_options(&q, &bank, options, Some(&bias))?;
    let next = op.kv_append(&cache, &q, &q)?;
    g.output("old", &old)?;
    g.output("cross", &cross)?;
    g.kv_output(&cache, &next)?;
    let artifact = g.finish_component()?;
    let mut bindings = artifact.kv_feedback()?;
    let graph = artifact.graph();
    bindings.push(nxrt_ir::state::KvBinding {
        past: graph.inputs()[2..4].try_into().unwrap(),
        present: None,
        capacity: nz(8),
    });
    let plan = nxrt_ir::state::recognize_kv(graph, &bindings).unwrap();
    assert_eq!(plan.operations().iter().filter(|op| matches!(op, nxrt_ir::state::KvOp::Attention{ options: actual,.. } if *actual==options)).count(),2);
    let mut guarded = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_kv_graph(graph.clone(), Arc::new(WeightStore::new()), &bindings)
        .unwrap();
    let mut plain = session(artifact.into_parts().0);
    // The first case starts at key 1. The second starts before the
    // history, so its first row must be fully hidden.
    for (values, expected) in [(&[1., 2., 4., 8.][..], [3., 6.]), (&[7.][..], [0., 7.])] {
        let n = values.len();
        let keys = float(&[1, 1, n, 1], &vec![0.; n]);
        let vals = float(&[1, 1, n, 1], values);
        let q = float(&[1, 1, 2, 1], &[1., 1.]);
        let bias = float(&[1, 1, 1, n], &vec![0.; n]);
        let inputs = [
            ("past_key_values.0.key", &keys),
            ("past_key_values.0.value", &vals),
            ("encoder_k", &keys),
            ("encoder_v", &vals),
            ("q", &q),
            ("bias", &bias),
        ];
        for out in [guarded.run(&inputs).unwrap(), plain.run(&inputs).unwrap()] {
            for result in &out[..2] {
                assert_eq!(result.to_vec_f32(), expected);
            }
        }
    }
    Ok(())
}

#[test]
fn reject_short_key_axis_wrong_heads_and_integer_score_masks() -> Result<()> {
    let mut g = builder();
    let keys = g.input(
        "keys",
        DataType::Float32,
        vec![1.into(), 1.into(), 4.into(), 1.into()],
    )?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), 3.into(), 1.into()],
    )?;
    let bank = g.ops().read_only_kv(&keys, &keys)?;
    for (name, dtype, dims) in [
        ("short", DataType::Bool, [1usize, 1, 3, 1]),
        ("wrong_heads", DataType::Float32, [1, 3, 1, 4]),
        ("integer", DataType::Int64, [1, 1, 1, 4]),
        ("wrong_rows", DataType::Bool, [1, 1, 2, 4]),
    ] {
        let mask = g.input(name, dtype, dims.map(Dim::Static).to_vec())?;
        let error = g
            .ops()
            .kv_cross_attention(&q, &bank, Some(&mask))
            .unwrap_err()
            .to_string();
        assert!(error.contains("exact key length"), "{error}");
    }
    Ok(())
}
