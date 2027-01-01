use super::*;

#[test]
fn window_attention_checks_opset_geometry_and_half_positions() {
    plan(&window_attention(25, 4, 4, 1, 2, false)).unwrap();
    plan(&window_attention(29, 2050, 2050, 1, 2, false)).unwrap();
    plan(&window_attention(29, 4096, 4096, 64, -1, true)).unwrap();
    plan(&window_attention(29, 4096, 4096, -1, -1, true)).unwrap();
    plan(&window_attention(29, 2050, 2050, -1, 2, false)).unwrap();
    for graph in [
        window_attention(24, 4, 4, 1, 2, false),
        window_attention(29, 4, 4, -2, 2, false),
        window_attention(29, 4, 5, 1, 2, false),
        window_attention(29, 2050, 2051, -1, 2, false),
    ] {
        assert!(plan(&graph).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_causal_attention_shares_scaled_keys_across_query_tiles() {
    // Only the first key of the second tile contributes. The two query
    // heads assign opposite logits to it, including in the one-row tail.
    let n = 1025;
    let mut query = vec![0.; n * 16];
    for row in query.chunks_exact_mut(16) {
        row[0] = 1.;
        row[8] = -1.;
    }
    let mut key = vec![0.; n * 8];
    key[64 * 8] = 8.;
    let mut value = vec![0.; n * 8];
    value[64 * 8..65 * 8].fill(1.);
    let g = window_attention(29, n, n, -1, -1, true);
    let out = run_native(g, &[&query, &key, &value]);
    for (pos, row) in out[0].chunks_exact(16).enumerate() {
        for (head, sign) in row.chunks_exact(8).zip([1., -1.]) {
            let mass = (sign * 8f32.sqrt()).exp();
            let expected = if pos < 64 {
                0.
            } else {
                mass / (pos as f32 + mass)
            };
            assert!(
                head.iter().all(|x| (x - expected).abs() < 0.0005),
                "{pos}: {head:?} vs {expected}"
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_window_attention_rebases_across_half_position_boundary() {
    // An asymmetric window crosses tile boundaries and the FP16 integer
    // limit. The final two queries form a short tile with a clipped halo.
    let n = 2050;
    let values: Vec<_> = (0..n).map(|i| (i % 13) as f32).collect();
    let v: Vec<_> = values.iter().flat_map(|&x| [x; 8]).collect();
    let g = window_attention(29, n, n, 1, 2, false);
    let out = run_native(g, &[&vec![0.; n * 16], &vec![0.; n * 8], &v]);
    assert_eq!(out[0].len(), n * 16);
    for (pos, row) in out[0].chunks_exact(16).enumerate() {
        let visible = &values[pos.saturating_sub(1)..(pos + 3).min(n)];
        let mean = visible.iter().sum::<f32>() / visible.len() as f32;
        assert!(
            row.iter().all(|x| (x - mean).abs() < 0.01),
            "row {pos}: {row:?} vs {mean}"
        );
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_window_attention_clips_packed_grouped_heads() {
    let values: Vec<_> = [1., 2., 4., 8.].into_iter().flat_map(|x| [x; 8]).collect();
    for (right, causal, expected) in [
        (2, false, [7. / 3., 3.75, 14. / 3., 6.]),
        (-1, true, [1., 1.5, 3., 6.]),
        (0, false, [1., 1.5, 3., 6.]),
    ] {
        let g = window_attention(29, 4, 4, 1, right, causal);
        let out = run_native(g, &[&[0.; 64], &[0.; 32], &values]);
        assert_eq!(out[0].len(), 64);
        for (row, mean) in out[0].chunks_exact(16).zip(expected) {
            assert!(
                row.iter().all(|v| (v - mean).abs() < 0.01),
                "{row:?} vs {mean}"
            );
        }
    }
}

#[test]
fn static_rotary_and_grouped_attention_check_contracts() {
    for packed in [true, false] {
        for adjacent in [true, false] {
            let mut g = rotary_graph(adjacent, packed, 1);
            let p = plan(&g).unwrap();
            let program = p.graph.program(&p.outputs, &[Float32]).unwrap();
            assert_eq!(program.feed_tensors().len(), 1);
            assert!(!program.mil().unwrap().text.contains("gather("));
            g.node_mut(NodeId(2))
                .attributes_mut()
                .insert("rotary_embedding_dim".into(), Attribute::Int(9));
            assert!(plan(&g).is_err());
            assert!(plan(&rotary_graph(adjacent, packed, 3)).is_err());
        }
    }
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = cross_attention(dtype);
        let p = plan(&g).unwrap();
        assert_eq!(
            p.graph
                .program(&p.outputs, &[Float32])
                .unwrap()
                .feed_tensors()
                .len(),
            1
        );
        g.node_mut(NodeId(1))
            .attributes_mut()
            .insert("softcap".into(), Attribute::Float(1.));
        assert!(plan(&g).is_err());
        let mut g = cross_attention(dtype);
        g.add_input(g.node(NodeId(1)).inputs()[1].unwrap());
        assert!(plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_rotary_and_grouped_attention_match_reference() {
    let data = (0..128).map(|i| i as f32 / 128.).collect::<Vec<_>>();
    for packed in [true, false] {
        for adjacent in [true, false] {
            let out = run_native(rotary_graph(adjacent, packed, 1), &[&data]);
            for (i, &v) in out[0].iter().enumerate() {
                let pos = if packed { i / 32 } else { i / 16 % 4 };
                let lane = i % 16;
                let expected = if lane >= 8 || pos == 1 {
                    data[i]
                } else if pos == 3 {
                    -data[i]
                } else {
                    let step = if adjacent { 1 } else { 4 };
                    if lane & step == 0 {
                        -data[i + step]
                    } else {
                        data[i - step]
                    }
                };
                assert_eq!(v, expected, "packed={packed} adjacent={adjacent} index={i}");
            }
        }
    }
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let out = run_native(cross_attention(dtype), &[&[0.5; 256]]);
        for (i, &v) in out[0].iter().enumerate() {
            let j = (i % 64) / 32 * 16 + i % 16;
            assert!(
                (v - (j as f32 / 32. + 3.5 / 8.)).abs() < 0.002,
                "index={i} got {v}"
            );
        }
    }
}

#[test]
fn recurrence_checks_shapes_and_gates() {
    for mode in ["linear", "gated", "delta", "gated_delta"] {
        for seq in [1, 32, 65] {
            let mut g = recurrence(seq, mode);
            let p = plan(&g).unwrap();
            assert_eq!(p.outputs[0].shape(), [1, seq, 16]);
            assert_eq!(p.outputs[1].shape(), [1, 2, 16, 8]);
            g.node_mut(NodeId(0)).attributes_mut().insert(
                "update_rule".into(),
                Attribute::String(if mode == "linear" {
                    b"delta".to_vec()
                } else {
                    b"linear".to_vec()
                }),
            );
            assert!(plan(&g).is_err());
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_recurrence_matches_token_updates() {
    for (mode, seq) in [
        ("gated_delta", 69),
        ("linear", 32),
        ("gated", 33),
        ("delta", 17),
        ("delta", 64),
        ("gated_delta", 1),
    ] {
        let g = recurrence(seq, mode);
        let sample = |n: usize, salt: usize| {
            (0..n)
                .map(|i| (((i * 17 + salt * 3 + i / 7) % 37) as f32 - 18.) / 64.)
                .collect::<Vec<_>>()
        };
        let q = sample(seq * 32, 1);
        // Repeated unit keys make a power-series triangular solve overflow in FP16.
        let k = if seq == 64 {
            vec![0.25; seq * 32]
        } else {
            sample(seq * 32, 2)
        };
        let v = sample(seq * 16, 3);
        let past = sample(256, 4);
        let mut inputs = vec![&q[..], &k[..], &v[..], &past[..]];
        let decay: Vec<_> = (0..seq * 2).map(|i| -((i % 5) as f32) / 32.).collect();
        let beta: Vec<_> = (0..seq * 2)
            .map(|i| {
                if seq == 64 {
                    1.
                } else {
                    (i % 7 + 1) as f32 / 8.
                }
            })
            .collect();
        if mode.contains("gated") {
            inputs.push(&decay);
        }
        if mode.contains("delta") {
            inputs.push(&beta);
        }
        let actual = run_native(g, &inputs);
        let mut state = past;
        let mut y = vec![0f32; seq * 16];
        for t in 0..seq * 2 {
            let s = &mut state[(t % 2) * 128..][..128];
            if mode.contains("gated") {
                for z in s.iter_mut() {
                    *z *= decay[t].exp();
                }
            }
            for j in 0..8 {
                let mut u = v[t * 8 + j];
                if mode.contains("delta") {
                    for i in 0..16 {
                        u -= s[i * 8 + j] * k[t * 16 + i];
                    }
                    u *= beta[t];
                }
                for i in 0..16 {
                    s[i * 8 + j] += k[t * 16 + i] * u;
                    y[t * 8 + j] += q[t * 16 + i] * s[i * 8 + j] * 0.25;
                }
            }
        }
        for (idx, expected) in [y, state].iter().enumerate() {
            let max = expected
                .iter()
                .zip(&actual[idx])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                actual[idx].iter().all(|x| x.is_finite()) && max < 0.001,
                "{mode} {seq} output {idx} max {max}"
            );
        }
    }
}

#[test]
fn recurrence_optional_state_and_invalid_heads() {
    let mut g = recurrence(17, "gated_delta");
    g.replace_input(NodeId(0), 3, None);
    g.remove_input(3);
    g.set_outputs(vec![g.outputs()[0]]);
    assert!(plan(&g).is_ok());
    g.node_mut(NodeId(0))
        .attributes_mut()
        .insert("q_num_heads".into(), Attribute::Int(4));
    assert!(plan(&g).is_err());
}

#[test]
fn reverse_requires_full_permutation() {
    assert!(plan(&reverse_softplus(&[3, 2, 1, 0])).is_ok());
    let p = plan(&reverse_softplus(&[3, 2, 1, 1])).unwrap();
    let program = p
        .graph
        .program(&p.outputs, &[ane::DataType::Float16])
        .unwrap();
    assert!(!program.mil().unwrap().text.contains("reverse("));
    assert!(plan(&reverse_softplus(&[3, 2, 1, 4])).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_reverse_softplus() {
    let out = run_native(reverse_softplus(&[3, 2, 1, 0]), &[&[-12., 0., 2., 13.]]);
    for (x, y) in [13f32, 2., 0., -12.].into_iter().zip(&out[0]) {
        assert!((x.exp().ln_1p() - y).abs() < 0.003);
    }
}

#[test]
fn plugin_precision_requires_opt_in_and_preserves_boundary_slots() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let replaced = weight(&mut g, DataType::Int64, &[2], &[1i64, 16]);
    let input = g.create_value(DataType::Float32, static_shape([1, 16]));
    g.set_inputs(vec![replaced, input]);
    let y = op(&mut g, "Sigmoid", &[input], &[1, 16], &[]);
    g.set_outputs(vec![y]);
    let provider = crate::AneExecutionProvider {
        allow_fp16_compute: true,
        ..Default::default()
    };
    for materialize in [false, true] {
        assert!(
            crate::AneExecutionProvider::default()
                .partition_plan(&g, &Default::default(), materialize)
                .is_err()
        );
        let (plan, dtype) = provider
            .partition_plan(&g, &Default::default(), materialize)
            .unwrap();
        assert_eq!(dtype, DataType::Float32);
        assert_eq!(plan.inputs.len(), 1);
        assert_eq!(plan.inputs.values().next().unwrap().0, 1);
    }
    // An overridable shape that still feeds a node cannot be frozen.
    let z = op(&mut g, "Reshape", &[y, replaced], &[1, 16], &[]);
    g.set_outputs(vec![z]);
    assert!(
        provider
            .partition_plan(&g, &Default::default(), false)
            .is_err()
    );
}

#[test]
fn borrowed_filters_keep_their_callback_lifetime_and_original_slots() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [16, 16, 1, 1];
    let f = DataType::Float32;
    let w = g.create_value(f, static_shape(shape));
    let x = g.create_value(f, static_shape([1, 16, 2, 2]));
    g.set_initializer(
        w,
        WeightRef::Unresolved {
            dtype: f,
            dims: shape.to_vec(),
        },
    );
    g.set_inputs(vec![w, x]);
    let y = op(&mut g, "Conv", &[x, w], &[1, 16, 2, 2], &[]);
    g.set_outputs(vec![y]);
    assert!(plan(&g).is_err());
    let compiled = {
        let data = vec![0.125f32; 256];
        let bytes = bytemuck::cast_slice(&data);
        assert!(borrowed_plan(&g, &HashMap::from([(w, &bytes[..1023])])).is_err());
        let weights = HashMap::from([(w, bytes)]);
        let source = Source {
            graph: &g,
            ports: g.inputs(),
            weights: Some(&weights),
            materialize: true,
        };
        // A caller-overridable graph input remains a runtime input until
        // the adapter certifies it as a constant on the private graph.
        assert!(constant(&source, w, f).is_err());
        borrowed_plan(&g, &weights).unwrap()
    };
    assert_eq!(compiled.inputs.len(), 1);
    assert_eq!(compiled.inputs.values().next().unwrap().0, 1);
    assert_eq!(compiled.outputs[0].shape(), [1, 16, 2, 2]);
    assert_eq!(g.inputs(), [w, x]);
    assert!(!g.is_constant_initializer(w));
    assert!(plan(&g).is_err());
}

#[test]
fn static_shape_program_is_folded_only_on_the_private_partition() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let dims = [1, 16, 2, 2];
    let x = g.create_value(DataType::Float32, static_shape(dims));
    g.add_input(x);
    let shape = g.create_value(DataType::Int64, static_shape([4]));
    g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![shape]));
    let y = op(&mut g, "Reshape", &[x, shape], &dims, &[]);
    let z = op(&mut g, "Sigmoid", &[y], &dims, &[]);
    g.add_output(z);
    let batch = nxrt_ir::Dim::Symbolic(g.intern_symbol("output_batch"));
    g.value_mut(z).set_dim(0, batch);
    let plan = borrowed_plan(&g, &HashMap::new()).unwrap();
    assert_eq!(plan.outputs[0].shape(), dims);
    assert_eq!(plan.output_shapes, [dims]);
    assert_eq!(g.value(z).shape()[0], batch);
    assert_eq!(g.num_nodes(), 3);
    assert!(g.value(shape).producer().is_some());
    assert!(g.initializer(shape).is_none());
}

#[test]
fn scaled_residual_requires_closed_uses_and_private_weights() {
    let (mut g, first, weights) = residual_norm(false, 8);
    let plan = |g: &Graph, mode| {
        let policy = GroupNorm::parse(Some(mode)).unwrap();
        range::RangePlan::new(&Source::from(g), policy, &HashMap::new())
    };
    assert!(plan(&g, "1").weights.is_empty());
    let range = |g: &Graph| plan(g, "scaled");
    let selected = range(&g);
    // The second filter consumes a scaled input and must not scale twice.
    assert_eq!(
        selected.weights,
        [weights[0], weights[1], weights[3], weights[4], weights[5]].into()
    );
    GroupNorm::Scaled.plan(&g).unwrap();
    let id = g.value(g.outputs()[0]).producer().unwrap();
    let adjusted = selected.adjust(&g, g.node(id)).unwrap();
    assert_eq!(
        adjusted.attr("epsilon").unwrap().as_float(),
        Some(f16::from_bits(1).to_f32())
    );
    assert!(g.node(id).attr("epsilon").is_none());
    let mut exposed = g.clone();
    exposed.add_output(first);
    assert!(range(&exposed).weights.is_empty());
    assert!(range(&residual_norm(true, 8).0).weights.is_empty());
    let mut side = g.clone();
    let x = side.inputs()[0];
    let add = op(&mut side, "Add", &[first, x], &[1, 1, 4, 8], &[]);
    side.add_output(add);
    assert!(range(&side).weights.is_empty());
    g.node_mut(id)
        .attributes_mut()
        .insert("epsilon".into(), Attribute::Float(0.25));
    let adjusted = range(&g).adjust(&g, g.node(id)).unwrap();
    assert_eq!(
        adjusted.attr("epsilon").unwrap().as_float(),
        Some(0.25 / 4096.)
    );
    g.node_mut(id)
        .attributes_mut()
        .insert("epsilon".into(), Attribute::Float(0.));
    assert!(range(&g).weights.is_empty());
    g.node_mut(id)
        .attributes_mut()
        .insert("epsilon".into(), Attribute::Float(1e-12));
    assert!(range(&g).weights.is_empty());
    g.node_mut(id).attributes_mut().remove("epsilon");
    g.node_mut(id)
        .attributes_mut()
        .insert("stash_type".into(), Attribute::Int(10));
    assert!(range(&g).weights.is_empty());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scaled_residual_preserves_above_half_range() {
    let (g, _, _) = residual_norm(false, 8);
    let x: Vec<f32> = (0..32).map(|i| 128. + (i % 4) as f32).collect();
    let constant = run_native_policy(g.clone(), &[&[128.; 32]], None, GroupNorm::Scaled);
    assert!(constant[0].iter().all(|&y| y == 0.), "{constant:?}");
    let out = run_native_policy(g, &[&x], None, GroupNorm::Scaled);
    for (i, &y) in out[0].iter().enumerate() {
        let expected = ((i % 4) as f32 - 1.5) / 1.25f32.sqrt();
        assert!(
            (y - expected).abs() < 0.06,
            "{i} got {y} expected {expected}"
        );
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scaled_spatial_residual_matches_fp32_at_large_magnitudes() {
    // Exercise spatial statistics beyond the small-group centering path.
    // The two branches sum to 1152*x + 1024, peaking above 480,000.
    let (g, _, _) = residual_norm(false, 64);
    let x: Vec<f32> = (0..256).map(|i| (i % 8) as f32 * 120. - 420.).collect();
    let policy = GroupNorm::parse(Some("scaled")).unwrap();
    let out = run_native_policy(g, &[&x], None, policy);
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    for (&actual, &value) in out[0].iter().zip(&x) {
        let expected = value / rms;
        assert!((actual - expected).abs() < 0.005, "{actual} vs {expected}");
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_short_group_norm_preserves_small_differences_on_large_offsets() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [2, 4, 1, 2];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let gain = weight(&mut g, DataType::Float32, &[4], &[1f32; 4]);
    let bias = weight(&mut g, DataType::Float32, &[4], &[0f32; 4]);
    let y = op(
        &mut g,
        "GroupNormalization",
        &[x, gain, bias],
        &shape,
        &[("num_groups", Attribute::Int(4))],
    );
    g.add_output(y);
    // Every input is exactly representable in FP16. The midpoint need not be.
    let values = [
        2048.,
        2050.,
        -2048.,
        -2050.,
        10.,
        10.,
        1.,
        1. + 1. / 1024.,
        16.,
        16.015625,
        32.,
        32.03125,
        64.,
        64.0625,
        128.,
        128.125,
    ];
    let out = run_native_policy(g, &[&values], None, GroupNorm::Half);
    for (group, pair) in values.chunks_exact(2).enumerate() {
        let half_delta = (pair[1] - pair[0]) * 0.5;
        let z = half_delta / (half_delta * half_delta + 1e-5).sqrt();
        for (lane, expected) in [-z, z].into_iter().enumerate() {
            let actual = out[0][group * 2 + lane];
            assert!(
                (actual - expected).abs() < 0.005,
                "group {group} lane {lane}: {actual} vs {expected}, {out:?}"
            );
        }
    }
}
