use super::*;

#[test]
fn filter_transforms_require_immutable_sources() {
    plan(&widened_temporal_filter()).unwrap();
    for reverse in [true, false] {
        let (mut g, scale, row) = transformed_filters(reverse);
        plan(&g).unwrap();
        g.add_input(if reverse { scale } else { row });
        assert!(plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_filter_transforms_preserve_rows_and_taps() {
    let input = &[1., 2., 3., 4.];
    assert_eq!(
        run_native(widened_temporal_filter(), &[input])[0],
        [2., 3.5, 5.]
    );
    assert_eq!(
        run_native(transformed_filters(true).0, &[input])[0],
        [-2., -4., -6., -8., -2., -4., -6., -8.]
    );
    let g = sequence_pad(&[1, 2, 1, 2], &[0, 1, 0, 0, 0, 1, 0, 0], &[1, 4, 1, 2]);
    assert_eq!(
        run_native(g, &[input])[0],
        [-1., -1., 1., 2., 3., 4., -1., -1.]
    );
}

#[test]
fn norm_comparisons_stay_private() {
    for kind in ["Less", "LessOrEqual", "Greater", "GreaterOrEqual"] {
        let (mut g, pred) = norm_selector(kind, false);
        plan(&g).unwrap();
        g.add_output(pred);
        assert!(plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_norm_comparisons_preserve_ties() {
    for (kind, tie, above, below) in [
        ("Less", 5., 10., 100.),
        ("Greater", 5., 100., 10.),
        ("LessOrEqual", 25., 10., 100.),
        ("GreaterOrEqual", 25., 100., 10.),
    ] {
        for reverse in [false, true] {
            for (input, expected) in [
                ([3., 4.], tie),
                ([6., 8.], if reverse { below } else { above }),
            ] {
                let output = run_native(norm_selector(kind, reverse).0, &[&input]);
                assert_eq!(output[0], [expected], "{kind} {reverse} {input:?}");
                let selected_square = matches!(expected, 25. | 100.);
                assert_eq!(
                    output[1],
                    [f32::from(selected_square)],
                    "{kind} {reverse} {input:?}"
                );
            }
        }
    }
}

#[test]
fn reciprocal_requires_standard_unary_signature() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 4, 1]));
    g.add_input(x);
    let y = op(&mut g, "Reciprocal", &[x], &[1, 4, 1], &[]);
    g.add_output(y);
    plan(&g).unwrap();
    g.node_mut(NodeId(0))
        .attributes_mut()
        .insert("epsilon".into(), Attribute::Float(0.1));
    assert!(plan(&g).is_err());
}

#[test]
fn normalized_filters_pack_only_complete_immutable_rows() {
    for stride in [1, 2, 3] {
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let (g, ids) = normalized_audio_filter(stride, dtype, &[-1, 1]);
            let p = plan(&g).unwrap();
            let program = p
                .graph
                .program(&p.outputs, &[ane::DataType::Float16])
                .unwrap();
            assert!(!program.mil().unwrap().text.contains("reduce_sum"));
            for id in ids {
                let mut changed = g.clone();
                changed.add_input(id);
                assert!(plan(&changed).is_err());
            }
        }
        for axes in [&[2, 2][..], &[1], &[0, 1]] {
            assert!(plan(&normalized_audio_filter(stride, DataType::Float32, axes).0).is_err());
        }
    }
    assert!(plan(&normalized_audio_filter(4, DataType::Float32, &[1, 2]).0).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_normalized_filters_preserve_channels_phases_and_crop() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let graph = |stride| normalized_audio_filter(stride, dtype, &[1, 2]).0;
        let out = run_native(graph(1), &[&[1., 2., 3., 4., 5., 6., 7., 8.]]);
        assert_eq!(out[0], [23., 30., 37., -52., -66., -80.]);
        let out = run_native(graph(3), &[&[1., 2., 3., 1.]]);
        assert_eq!(out[0], [0.5, 6.5, -3.5, -17.5, 0.5]);
    }
}

#[test]
fn scalar_feeds_preserve_runtime_operands() {
    let (mut g, divisor) = integer_ratio_graph();
    let transformed = |g: &Graph| {
        build(g)
            .unwrap()
            .inputs
            .values()
            .any(|(_, t)| matches!(t, Some(Transform::IntegerRatio(_))))
    };
    assert!(transformed(&g));
    g.add_input(divisor);
    assert!(!transformed(&g));
    let (mut g, shape) = scalar_predicate_graph();
    plan(&g).unwrap();
    g.add_input(shape);
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scalar_feeds_normalize_large_coordinates_and_select_rows() {
    for (n, expected) in [
        (1_323_000i64, [1., 2.]),
        (-88_200, [0., 0.]),
        (4_410_000, [2., 4.]),
    ] {
        let out = run_native_inputs(integer_ratio_graph().0, &[], Some(&n.to_ne_bytes()));
        assert_eq!(out[0], expected);
    }
    let x = [1., 2., 3., 4.];
    for flag in [0, 1] {
        let out = run_native_inputs(scalar_predicate_graph().0, &[&x], Some(&[flag]));
        assert_eq!(out[0], if flag == 0 { [0., 0., 3., 4.] } else { x });
    }
}

#[test]
fn projection_admission_skips_pointwise_weights_and_channel_bias() {
    let bytes = |g: &Graph, materialize| {
        let p = Normalization::default()
            .partition_plan(g, &HashMap::new(), materialize)
            .unwrap();
        p.graph
            .program(&p.outputs, &[Float32])
            .unwrap()
            .constant_bytes()
    };
    for (g, params) in [
        (projected_scores(1, true, false), 8 * 8 + 8),
        (projected_scores(2, true, true), 8 * 8 + 8),
        (packed_scores(2, 0), 8 * 8 + 8),
        (head_projection(false), 16 * 16 + 16),
        (transposed_activation_graph(true, 4), 3 * 4 + 4),
    ] {
        assert_eq!(bytes(&g, true), bytes(&g, false) + 2 * params);
    }
}

#[test]
fn pointwise_admission_still_checks_bias_and_matrix_range() {
    for slot in [1, 2] {
        let mut g = transposed_activation_graph(false, 4);
        let node = g.node(g.value(g.outputs()[0]).producer().unwrap());
        let param = node.inputs()[slot].unwrap();
        let shape = dims(&g, param).unwrap();
        let values = vec![-65520f32; shape.iter().product()];
        g.set_initializer(
            param,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    shape,
                    bytemuck::cast_slice(&values).to_vec(),
                )
                .into(),
            ),
        );
        for materialize in [false, true] {
            assert!(
                Normalization::default()
                    .partition_plan(&g, &HashMap::new(), materialize)
                    .is_err()
            );
        }
    }
}

#[test]
fn packed_attention_keeps_batched_projections_explicit() {
    for batch in [1, 2] {
        for slot in 0..3 {
            let p = plan(&packed_scores(batch, slot)).unwrap();
            let mil = p
                .graph
                .program(&p.outputs, &[Float32])
                .unwrap()
                .mil()
                .unwrap();
            assert_eq!(
                mil.text.contains("conv("),
                batch > 1,
                "batch {batch} slot {slot}"
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_packed_attention_preserves_projected_values_per_batch() {
    let x = (0..80)
        .map(|i| (i % 8 + i / 40 * 8) as f32)
        .collect::<Vec<_>>();
    let out = run_native(packed_scores(2, 2), &[&x, &[0.; 80]]);
    for (i, &y) in out[0].iter().enumerate() {
        let expected = x[i / 8 * 8 + 7 - i % 8] + 0.5;
        assert!((y - expected).abs() < 0.02, "{i}: {y} vs {expected}");
    }
}

#[test]
fn only_batched_head_splits_need_explicit_projection_layout() {
    for bias in [false, true] {
        for (batch, heads) in [(1, true), (2, false), (2, true)] {
            let p = build(&projected_scores(batch, bias, heads)).unwrap();
            let mil = p
                .graph
                .program(&p.outputs, &[Float32])
                .unwrap()
                .mil()
                .unwrap();
            assert_eq!(
                mil.text.contains("conv("),
                batch > 1 && heads,
                "{}",
                mil.text
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_batched_head_scores_preserve_each_prompt() {
    let x = (0..80)
        .map(|i| ((i * 7) % 19) as f32 / 8.)
        .collect::<Vec<_>>();
    for bias in [false, true] {
        let y = run_native(projected_scores(2, bias, true), &[&x]);
        for (i, &actual) in y[0].iter().enumerate() {
            let at = |s: usize, c: usize| {
                x[(i / 50 * 5 + s) * 8 + 7 - (i / 25 % 2 * 4 + c)] + if bias { 0.5 } else { 0. }
            };
            let expected = (0..4).map(|c| at(i / 5 % 5, c) * at(i % 5, c)).sum::<f32>();
            assert!(
                (actual - expected).abs() < 0.02,
                "score {i}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn fp16_checkpoint_scan_matches_every_encoding_and_unaligned_tail() {
    let mut data = [0u8; 99];
    for bits in 0..=u16::MAX {
        let offset = 1 + 2 * (bits as usize % 49);
        data[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
        assert_eq!(
            projection::finite_fp16(&data[1..]),
            f16::from_bits(bits).is_finite(),
            "{bits:#x}"
        );
        data[offset..offset + 2].fill(0);
    }
    assert!(!projection::finite_fp16(&data));
}

#[test]
fn volume_convolution_checks_temporal_geometry() {
    for (t, k, s, front) in VOLUME_CONV_CASES {
        let mut g = temporal_conv_graph(t, k, s, front);
        build(&g).unwrap();
        let id = g.value(g.outputs()[0]).producer().unwrap();
        for (key, a) in [
            ("strides", vec![2, 1, 1]),
            ("pads", vec![0, 0, 0, 1, 0, 0]),
            ("dilations", vec![2, 1, 1]),
        ] {
            let mut invalid = g.clone();
            invalid
                .node_mut(id)
                .attributes_mut()
                .insert(key.into(), Attribute::Ints(a));
            assert!(build(&invalid).is_err());
        }
        let w = g.node(id).inputs()[1].unwrap();
        g.add_input(w);
        assert!(build(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_volume_convolution_preserves_taps_and_frame_edges() {
    for (t, k, s, front) in VOLUME_CONV_CASES {
        let data: Vec<_> = (1..=2 * t * 12).map(|v| v as f32).collect();
        let mut expected = Vec::new();
        for c in 0..3 {
            for frame in 0..=t + front - k {
                for row in 0..3 {
                    for col in 0usize..4 {
                        let column = (col + c % s).checked_sub(s / 2).filter(|&x| x < 4);
                        let Some(source) = (frame + c % k).checked_sub(front) else {
                            expected.push(c as f32);
                            continue;
                        };
                        let plane = (c % 2) * t + source;
                        expected
                            .push(c as f32 + column.map_or(0., |x| data[plane * 12 + row * 4 + x]));
                    }
                }
            }
        }
        let actual = run_native(temporal_conv_graph(t, k, s, front), &[&data]);
        assert_eq!(actual[0], expected, "frames={t} kt={k} spatial={s}");
    }
}

#[test]
fn volume_norm_requires_retained_channel_axis() {
    for axis in [1, -4] {
        build(&volume_norm_graph(axis, 1)).unwrap();
    }
    for (axis, keep) in [(2, 1), (3, 1), (1, 0), (1, 2)] {
        assert!(build(&volume_norm_graph(axis, keep)).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_volume_norm_keeps_frames_and_pixels_independent() {
    let data: Vec<_> = (0..72).map(|i| (i as f32 - 32.) / 8.).collect();
    let y = run_native(volume_norm_graph(-4, 1), &[&data]);
    assert_eq!(y[0].len(), 36);
    for (i, &actual) in y[0].iter().enumerate() {
        let a = data[i];
        let b = data[i + 36] + 1.;
        let expected = (a * a + b * b + (a + 2.) * (a + 2.)).sqrt();
        assert!(
            (actual - expected).abs() <= 0.002 * expected,
            "pixel {i}: {actual} vs {expected}"
        );
    }
}

#[test]
fn volume_unit_vector_requires_sub_half_floor() {
    build(&channel_unit_graph(1e-12)).unwrap();
    for f in [0., -1., 0.1] {
        assert!(build(&channel_unit_graph(f)).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_volume_norm_scales_before_squaring() {
    let data: Vec<_> = (0..72).map(|i| (i as f32 - 32.) * 32.).collect();
    let y = run_native(channel_unit_graph(1e-12), &[&data]);
    for i in 0..36 {
        let v = [data[i], data[i + 36] + 1., data[i] + 2.];
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for (c, x) in v.into_iter().enumerate() {
            assert!((y[0][36 * c + i] - [1., -1., 0.5][c] * x / norm).abs() < 0.003);
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_volume_norm_handles_zero_vectors_on_spatial_frames() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 1, 2]));
    g.add_input(x);
    let axis = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let norm = op(&mut g, "ReduceL2", &[x, axis], &[1, 1, 1, 2], &[]);
    let eps = weight(&mut g, DataType::Float32, &[], &[1e-12f32]);
    let denom = op(&mut g, "Max", &[norm, eps], &[1, 1, 1, 2], &[]);
    let unit = op(&mut g, "Div", &[x, denom], &[1, 2, 1, 2], &[]);
    g.add_output(unit);
    let y = run_native(g, &[&[0., 3., 0., -4.]]);
    assert_eq!(y[0].len(), 4);
    for (&a, b) in y[0].iter().zip([0., 0.6, 0., -0.8]) {
        assert!((a - b).abs() < 0.002, "{a} vs {b}");
    }
}

#[test]
fn temporal_phase_permutation_preserves_packed_concat_layout() {
    build(&temporal_phase_graph()).unwrap();
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_volume_phase_order_after_packed_concat() {
    let data: Vec<_> = (0..96).map(|i| i as f32).collect();
    let result = run_native(temporal_phase_graph(), &[&data]);
    assert_eq!(result[0].len(), 288);
    for c in 0..3 {
        for t in 0..4 {
            let src = (t % 2) * 6 + c * 2 + t / 2;
            for p in 0..12 {
                let a = result[0][(c * 8 + 4 + t) * 12 + p];
                let channel = src / 4;
                let b =
                    (data[(channel % 2 * 4 + src % 4) * 12 + p] + channel as f32).clamp(5., 85.);
                assert_eq!(a, b, "channel {c} frame {t} pixel {p}");
            }
        }
    }
}

#[test]
fn volume_sampling_requires_exact_indices_and_spatial_axes() {
    let mut ids: Vec<_> = (0..33).map(|i| (i + 1) / 2).collect();
    let mut g = volume_sampling_graph(17, &ids);
    build(&g).unwrap();
    let resize = g.value(g.outputs()[0]).producer().unwrap();
    g.node_mut(resize)
        .attributes_mut()
        .insert("axes".into(), Attribute::Ints(vec![2, 4]));
    assert!(build(&g).is_err());
    ids[30] = 17;
    assert!(build(&volume_sampling_graph(17, &ids)).is_err());
    assert!(build(&volume_sampling_graph(3, &[0, 2, 1, 0])).is_ok());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_volume_sampling_preserves_temporal_and_spatial_order() {
    for (frames, indices) in [
        (3, vec![0, 2, 1, 0]),
        (17, (0..33).map(|i| (i + 1) / 2).collect()),
        (18, (0..36).map(|i| i / 2).collect()),
    ] {
        let data: Vec<_> = (0..2 * frames * 12).map(|i| i as f32).collect();
        let result = run_native(volume_sampling_graph(frames, &indices), &[&data]);
        let mut expected = Vec::new();
        for c in 0..3 {
            for &t in &indices {
                for row in 0..6 {
                    for col in 0..8 {
                        let plane = (c % 2) * frames + t as usize;
                        expected.push(data[plane * 12 + (row / 2) * 4 + col / 2] + c as f32);
                    }
                }
            }
        }
        assert_eq!(result[0], expected);
    }
}

#[test]
fn volume_normalization_requires_opt_in() {
    let g = singleton_volume();
    assert!(build(&g).is_err());
    GroupNorm::Half.plan(&g).unwrap();
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_volume_normalization_repeats_only_time() {
    let data: Vec<_> = (1..=24).map(|i| i as f32).collect();
    let result = run_native_policy(singleton_volume(), &[&data], None, GroupNorm::Half);
    let repeated: Vec<_> = data
        .chunks_exact(12)
        .flat_map(|plane| plane.repeat(3))
        .collect();
    let reference = run_native(volume_conv_graph(3, 3, 3), &[&repeated]);
    assert_eq!(result[0].len(), 36);
    for (plane, actual) in reference[0]
        .chunks_exact(12)
        .zip(result[0].chunks_exact(12))
    {
        let mean = plane.iter().sum::<f32>() / 12.;
        let variance = plane.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 12.;
        for (&v, &y) in plane.iter().zip(actual) {
            let expected = (v - mean) / (variance + 1e-5).sqrt();
            assert!((y - expected).abs() < 0.01, "{y} vs {expected}");
        }
    }
}

#[test]
fn widened_matrix_gather_requires_immutable_weights_and_valid_rows() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let (mut g, table) = widened_matrix_gather(dtype, 1);
        plan(&g).unwrap();
        g.add_input(table);
        assert!(plan(&g).is_err());
        for invalid in [-4, 3] {
            assert!(plan(&widened_matrix_gather(dtype, invalid).0).is_err());
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_widened_matrix_gather_preserves_bias_rows() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let y = run_native(widened_matrix_gather(dtype, 1).0, &[&[1.; 16]]);
        assert_eq!(
            y[0],
            [
                9., 10., 11., 12., 1., 2., 3., 4., 1., 2., 3., 4., 5., 6., 7., 8.
            ]
        );
    }
}

#[test]
fn volume_blend_requires_matching_frame_count() {
    build(&volume_blend_graph(3)).unwrap();
    assert!(build(&volume_blend_graph(2)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_volume_blend_distinguishes_frames_from_channels() {
    let data: Vec<_> = (0..72).map(|i| i as f32 / 8.).collect();
    let out = run_native(volume_blend_graph(3), &[&data]);
    assert_eq!(out[0].len(), 108);
    for (c, gain) in [1., 2., 4.].into_iter().enumerate() {
        for (t, alpha) in [0., 0.25, 0.75].into_iter().enumerate() {
            for p in 0..12 {
                let x = data[(c % 2 * 3 + t) * 12 + p] + c as f32;
                assert_eq!(
                    out[0][(c * 3 + t) * 12 + p],
                    x - gain * (1. - alpha),
                    "channel {c} frame {t} pixel {p}"
                );
            }
        }
    }
}
