use super::*;

#[test]
fn cropped_projection_tables_require_matching_private_views() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let (mut g, table, _) = cropped_positions(dtype);
        let p = plan(&g).unwrap();
        assert_eq!(
            p.graph
                .program(&p.outputs, &[Float32])
                .unwrap()
                .feed_tensors()
                .len(),
            1
        );
        g.add_input(table);
        assert!(plan(&g).is_err());
        let (mut g, _, view) = cropped_positions(dtype);
        g.value_mut(view).set_dtype(DataType::Float32);
        assert!(plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_cropped_projection_tables_preserve_row_offsets() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let out = run_native(cropped_positions(dtype).0, &[&[0.5; 16]]);
        for (i, &v) in out[0].iter().enumerate() {
            assert_eq!(v, i as f32 + 8.5);
        }
    }
}

#[test]
fn mixed_projection_requires_private_finite_parameters() {
    for dtype in [DataType::BFloat16, DataType::Float16] {
        let mut g = mixed_projection(dtype, 1.);
        let p = plan(&g).unwrap();
        let program = p.graph.program(&p.outputs, &[Float32]).unwrap();
        assert_eq!(program.feed_tensors().len(), 1);
        let mil = program.mil().unwrap();
        assert_eq!(mil.text.matches("linear(").count(), 2);
        assert!(!mil.text.contains("transpose("));
        assert!(mil.text.contains("rsqrt("));
        let w = g.node(NodeId(2)).inputs()[1].unwrap();
        g.add_input(w);
        assert!(plan(&g).is_err());
        let mut g = mixed_projection(dtype, 1.);
        g.add_output(g.node(NodeId(3)).outputs()[0].unwrap());
        assert!(plan(&g).is_err());
        let error = plan(&mixed_projection(dtype, 1e10))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("finite FP16"), "{error}");
        let mut g = mixed_projection(dtype, 1.);
        g.node_mut(NodeId(2))
            .attributes_mut()
            .insert("alpha".into(), Attribute::Float(0.5));
        assert!(plan(&g).is_err());
    }
    let mut g = mixed_projection(DataType::BFloat16, 1.);
    g.node_mut(NodeId(0))
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(1));
    assert!(plan(&g).is_err());
}

#[test]
fn causal_state_checks_dilation_and_live_history() {
    for past in [true, false] {
        let mut g = causal_history(past);
        let p = plan(&g).unwrap();
        assert_eq!(p.outputs[1].shape(), [1, 8, 4]);
        g.node_mut(NodeId(0))
            .attributes_mut()
            .insert("dilation".into(), Attribute::Int(1));
        assert!(plan(&g).is_err());
    }
}

#[test]
fn attention_value_scaling_requires_opt_in_and_a_long_visible_span() {
    for (g, eligible) in [
        (window_attention(29, 1024, 1024, -1, -1, true), true),
        (window_attention(29, 2048, 2048, 64, 64, false), false),
        (window_attention(29, 4096, 4096, -1, -1, false), true),
        (prefix_attention_shape(&[4096], false, 2, 4096), false),
    ] {
        for stabilize_attention in [false, true] {
            let policy = Normalization {
                stabilize_attention,
                ..Default::default()
            };
            let p = policy.plan(&g).unwrap();
            let program = p.graph.program(&p.outputs, &[Float32]).unwrap();
            assert_eq!(
                program.operations().iter().any(|op| op == "reduce_max"),
                eligible && stabilize_attention
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_long_attention_preserves_small_products_and_large_heads() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let (rows, keys, width) = (1024, 4096, 32);
    let [q, k, v] = [rows, keys, keys].map(|n| {
        let id = g.create_value(DataType::Float32, static_shape([1, 2, n, width]));
        g.add_input(id);
        id
    });
    let out = op(&mut g, "Attention", &[q, k, v], &[1, 2, rows, width], &[]);
    g.add_output(out);
    // The first head has many small weighted terms. The second head
    // would overflow if its values were lifted by the same factor.
    let query: Vec<_> = (0..width)
        .map(|i| ((i * 19 % 251) as f32 - 125.) / 128.)
        .collect();
    let q = query.repeat(2 * rows);
    let k: Vec<_> = (0..2 * keys * width)
        .map(|i| ((i * 19 % 251) as f32 - 125.) / 128.)
        .collect();
    let mut v = k.clone();
    v[keys * width..].fill(-4096.);
    let policy = Normalization {
        stabilize_attention: true,
        ..Default::default()
    };
    let y = run_native_policy(g, &[&q, &k, &v], None, policy);
    let (small, large) = y[0].split_at(rows * width);
    assert!(large.iter().all(|x| (x + 4096.).abs() < 16.));
    let mut sum = vec![0.; width];
    let mut mass = 0.;
    for row in k[..keys * width].chunks_exact(width) {
        let dot = row.iter().zip(&query).map(|(x, q)| x * q).sum::<f32>();
        let weight = (dot / (width as f32).sqrt()).exp();
        mass += weight;
        for (acc, x) in sum.iter_mut().zip(row) {
            *acc += weight * x;
        }
    }
    for (x, acc) in small.iter().zip(sum.iter().cycle()) {
        assert!((x - acc / mass).abs() < 0.0015, "{x} vs {}", acc / mass);
    }
}

#[test]
fn wide_grouped_attention_preserves_head_width() {
    for width in [256, 512] {
        let p = plan(&wide_grouped_attention(width)).unwrap();
        assert_eq!(p.outputs[0].shape(), [1, 4, 8, width]);
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_wide_grouped_attention_uses_last_lane_and_full_width_scale() {
    for width in [256, 512] {
        // Only the final lane contributes to QK. Alternate query signs
        // within each group and give each KV head a distinct value pattern.
        let mut q = vec![0.; 4 * 8 * width];
        let mut k = vec![0.; 2 * 8 * width];
        let mut v = k.clone();
        for (i, row) in q.chunks_exact_mut(width).enumerate() {
            row[width - 1] = if i / 8 % 2 == 0 { 4. } else { -4. };
        }
        for i in 0..16 {
            if i % 8 < 4 {
                k[(i + 1) * width - 1] = 4.;
                v[i * width..(i + 1) * width].fill(if i < 8 { 1. } else { -1. });
            }
        }
        let out = run_native(wide_grouped_attention(width), &[&q, &k, &v]);
        assert_eq!(out[0].len(), q.len());
        for (head, values) in out[0].chunks_exact(8 * width).enumerate() {
            let sign = if head % 2 == 0 { 1. } else { -1. };
            let mass = 1. / (1. + (-sign * 16. / (width as f32).sqrt()).exp());
            let expected = if head < 2 { mass } else { -mass };
            for &actual in values {
                assert!(
                    (actual - expected).abs() < 0.002,
                    "width={width} head={head}: {actual} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn two_key_attention_widens_only_the_softmax_domain() {
    for keys in [2, 3] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let shape = [24, 2, 2, 8];
        let [q, k, v] = [shape, [24, 2, keys, 8], [24, 2, keys, 8]].map(|dims| {
            let id = g.create_value(DataType::Float32, static_shape(dims));
            g.add_input(id);
            id
        });
        let out = op(&mut g, "Attention", &[q, k, v], &shape, &[]);
        g.add_output(out);
        let p = plan(&g).unwrap();
        assert_eq!(p.outputs[0].shape(), shape);
        let program = p.graph.program(&p.outputs, &[Float32]).unwrap();
        let mil = program.mil().unwrap();
        assert_eq!(mil.text.contains("concat("), keys == 2);
        assert_eq!(mil.text.contains("slice_by_size("), keys == 2);
    }
}

#[test]
fn boolean_visibility_requires_predicate_consumers() {
    let mut g = visibility_graph(DataType::Bool);
    plan(&g).unwrap();
    let attn = g.value(g.outputs()[0]).producer().unwrap();
    let mask = g.node(attn).inputs()[3].unwrap();
    g.node_mut(attn)
        .attributes_mut()
        .insert("is_causal".into(), Attribute::Int(1));
    assert!(plan(&g).is_err());
    g.node_mut(attn).attributes_mut().clear();
    g.add_output(mask);
    assert!(plan(&g).is_err());
}

#[test]
fn additive_bias_requires_noncausal_attention() {
    let mut g = visibility_graph(DataType::Float32);
    plan(&g).unwrap();
    let id = g.value(g.outputs()[0]).producer().unwrap();
    g.node_mut(id)
        .attributes_mut()
        .insert("is_causal".into(), Attribute::Int(1));
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_additive_bias_keeps_finite_scores_and_excludes_negative_infinity() {
    let neg = f32::NEG_INFINITY;
    let bias = [0., std::f32::consts::LN_2, neg, neg, neg, neg];
    let v: Vec<_> = [1., 4., 16.].into_iter().flat_map(|x| [x; 8]).collect();
    let out = run_native(
        visibility_graph(DataType::Float32),
        &[&[0.; 32], &[0.; 24], &v, &bias],
    );
    for head in out[0].chunks_exact(16) {
        assert!(head[..8].iter().all(|&v| (v - 3.).abs() < 0.01), "{head:?}");
        assert_eq!(head[8..], [0.; 8]);
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_boolean_visibility_zeroes_all_hidden_rows() {
    let mut g = visibility_graph(DataType::Bool);
    let attn = g.value(g.outputs()[0]).producer().unwrap();
    let mask = g.node(attn).inputs()[3].unwrap();
    let yes = weight(&mut g, DataType::Float32, &[1, 1, 2, 3], &[2f32; 6]);
    let no = weight(&mut g, DataType::Float32, &[1], &[-1f32]);
    let w = op(&mut g, "Where", &[mask, yes, no], &[1, 1, 2, 3], &[]);
    g.add_output(w);
    let values = [[2.; 8], [8.; 8], [4.; 8]].concat();
    let out = run_native_inputs(
        g,
        &[&[0.; 32], &[0.; 24], &values],
        Some(&[1, 0, 1, 0, 0, 0]),
    );
    for head in out[0].chunks_exact(16) {
        assert!(head[..8].iter().all(|&v| (v - 3.).abs() < 0.01), "{head:?}");
        assert_eq!(head[8..], [0.; 8]);
    }
    assert_eq!(out[1], [2., -1., 2., -1., -1., -1.]);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_projection_and_history_match_reference() {
    let x = (0..32)
        .map(|i| if i < 8 { 0. } else { (i as f32 - 16.) / 16. })
        .collect::<Vec<_>>();
    for dtype in [DataType::BFloat16, DataType::Float16] {
        let out = run_native(mixed_projection(dtype, 1.), &[&x]);
        for (row, actual) in x.chunks(8).zip(out[0].chunks(8)) {
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / 8. + 1e-6).sqrt();
            for (i, &v) in actual.iter().enumerate() {
                let expected = row[(i + 2) % 8] / rms + 0.25;
                assert!((v - expected).abs() < 0.005, "{v} vs {expected}");
            }
        }
    }
    for past in [false, true] {
        let previous = [0.25f32, -0.25, 0.5, -0.5].repeat(8);
        let mut args = vec![&x[..16]];
        if past {
            args.push(&previous);
        }
        let out = run_native(causal_history(past), &args);
        for (i, &v) in out[0].iter().enumerate() {
            let j = i / 2 * 4 + i % 2;
            let z = x[i] * 0.25
                + if past {
                    previous[j] + previous[j + 2] * 0.5
                } else {
                    0.
                };
            assert!(
                (v - z / (1. + (-z).exp())).abs() < 0.003,
                "{v} vs input {z}"
            );
            assert_eq!(out[1][j], if past { previous[j + 2] } else { 0. });
            assert_eq!(out[1][j + 2], x[i]);
        }
    }
}

#[test]
fn right_alignment_requires_complete_static_key_lengths() {
    for expand in [false, true] {
        let mut g = prefix_attention(&[4, 4], expand);
        let p = plan(&g).unwrap();
        assert_eq!(p.inputs.len(), 3);
        let attn = g.value(g.outputs()[0]).producer().unwrap();
        let length = input(g.node(attn), 6).unwrap();
        if expand {
            g.add_output(length);
        } else {
            g.add_input(length);
        }
        assert!(plan(&g).is_err());
        assert!(plan(&prefix_attention(&[3, 4], expand)).is_err());
    }
    assert!(plan(&prefix_attention(&[4, 3], false)).is_err());
    let mut g = prefix_attention(&[4], false);
    g.set_opset_import("", 23);
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_prefix_attention_places_the_last_query_at_the_last_key() {
    // Uniform scores expose the first three values to row zero and all
    // four values to row one. Distinct batches catch mask or value aliasing.
    let values = [1., 2., 3., 10., 5., 6., 7., 14.]
        .into_iter()
        .flat_map(|v| [v; 8])
        .collect::<Vec<_>>();
    for expand in [false, true] {
        let y = run_native(
            prefix_attention(&[4, 4], expand),
            &[&[0.; 32], &[0.; 64], &values],
        );
        for (row, mean) in y[0].chunks_exact(8).zip([2., 4., 6., 8.]) {
            assert!(
                row.iter().all(|v| (v - mean).abs() < 0.01),
                "{row:?} vs {mean}"
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_prefix_attention_distinguishes_adjacent_long_positions() {
    // Positions 4095 and 4096 collide in FP16. Only the final query
    // can see the last key, whose value makes its contribution visible.
    let keys = 4097;
    for queries in [2, 1025] {
        let g = prefix_attention_shape(&[keys as i64], false, queries, keys);
        let mut values = vec![0.; keys * 8];
        values[(keys - 1) * 8..].fill(4096.);
        let y = run_native(g, &[&vec![0.; queries * 8], &vec![0.; keys * 8], &values]);
        assert_eq!(y[0].len(), queries * 8);
        let (earlier, last) = y[0].split_at((queries - 1) * 8);
        assert!(earlier.iter().all(|&x| x == 0.));
        assert!(last.iter().all(|x| (x - 1.).abs() < 0.01), "{last:?}");
    }
}
