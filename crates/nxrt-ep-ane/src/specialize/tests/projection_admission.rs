use super::*;

#[test]
fn fixed_rows_and_video_crops_validate_before_lowering() {
    for dt in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let p = plan(&row_projection(dt, -1)).unwrap();
        assert_eq!(p.inputs.len(), 1);
        assert!(plan(&row_projection(dt, 2)).is_err());
    }
    plan(&interval_rows([1, -2])).unwrap();
    for ids in [[1, 1], [2, 1], [0, 2], [3, 4]] {
        assert!(plan(&interval_rows(ids)).is_err());
    }
    plan(&padded_video_crop(1)).unwrap();
    assert!(plan(&padded_video_crop(2)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_fixed_rows_and_video_crops_preserve_values() {
    for dt in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let y = run_native(row_projection(dt, -1), &[&[1., 2., 3., 4., 5., 6., 7., 8.]]);
        assert_eq!(y[0], [2., 4., 6., 8., 6., 8., 10., 12.]);
    }
    let data = (0..32).map(|i| i as f32).collect::<Vec<_>>();
    let out = run_native(interval_rows([1, -2]), &[&data, &[1.; 16]]);
    let mut expected = data.clone();
    for lane in &mut expected[8..24] {
        *lane += 1.;
    }
    assert_eq!(out[0], expected);
    assert_eq!(out[1], expected[8..24]);
    let y = run_native(padded_video_crop(1), &[&data[..24]]);
    for (i, row) in y[0].chunks_exact(3).enumerate() {
        assert_eq!(row, [0., data[i * 3], data[i * 3 + 1]]);
    }
}

#[test]
fn gemm_packs_widened_immutable_weights_only() {
    for dt in [DataType::Float16, DataType::BFloat16] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 16]));
        g.add_input(x);
        let raw = weight(&mut g, dt, &[16, 8], &[0x3800u16; 128]);
        let w = op(
            &mut g,
            "Cast",
            &[raw],
            &[16, 8],
            &[("to", Attribute::Int(1))],
        );
        let y = op(&mut g, "Gemm", &[x, w], &[1, 8], &[]);
        g.set_outputs(vec![y]);
        plan(&g).unwrap();
        g.add_input(raw);
        assert!(plan(&g).is_err());
    }
}

#[test]
fn projection_admission_checks_borrowed_weights_without_packing_the_matrix() {
    for dtype in [DataType::Float16, DataType::BFloat16, DataType::Float32] {
        for transposed in [false, true] {
            check_projection_admission(dtype, transposed);
        }
    }
}

#[test]
fn packed_constants_preserve_half_bits_and_validate_lengths() {
    let values = (0..=u16::MAX)
        .map(f16::from_bits)
        .filter(|v| v.is_finite())
        .collect::<Vec<_>>();
    let bytes = packed_bytes(&[values.len()], values.iter().map(|v| v.to_f32())).unwrap();
    assert_eq!(&*bytes, bytemuck::cast_slice::<_, u8>(&values));
    let graph = Builder::new();
    lower::shared_source(&graph, &[values.len()], Some(bytes.clone())).unwrap();
    assert_eq!(std::sync::Arc::strong_count(&bytes), 2);
    drop(graph);
    assert_eq!(std::sync::Arc::strong_count(&bytes), 1);
    // Exercise both early termination and excess values without size hints.
    for len in [1, 3] {
        assert!(packed_bytes(&[2], std::iter::repeat_n(1., len).filter(|_| true)).is_err());
    }
    assert!(packed_bytes(&[2], [1.].into_iter()).is_err());
    assert!(packed_bytes(&[2], std::iter::repeat(1.)).is_err());
    assert!(packed_bytes(&[usize::MAX], std::iter::empty()).is_err());
    for v in [f32::INFINITY, f32::NAN, -65536.] {
        assert!(packed_bytes(&[33], std::iter::repeat_n(1., 32).chain([v])).is_err());
    }
}

#[test]
fn borrowed_projections_pack_unaligned_fp32_without_skipping_validation() {
    for kind in ["Gemm", "MatMul"] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let f = DataType::Float32;
        let x = g.create_value(f, static_shape([1, 16]));
        g.add_input(x);
        let w = g.create_value(f, static_shape([16, 8]));
        g.set_initializer(
            w,
            WeightRef::Unresolved {
                dtype: f,
                dims: vec![16, 8],
            },
        );
        let y = op(&mut g, kind, &[x, w], &[1, 8], &[]);
        g.set_outputs(vec![y]);
        let mut data = vec![0u8];
        data.extend_from_slice(bytemuck::cast_slice(&[0.125f32; 128]));
        borrowed_plan(&g, &HashMap::from([(w, &data[1..])])).unwrap();
        data[1..5].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(borrowed_plan(&g, &HashMap::from([(w, &data[1..])])).is_err());
    }
}

#[test]
fn convolution_accepts_exact_widening_of_static_filter_and_bias() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 16, 4, 4]));
    g.add_input(x);
    let raw = weight(&mut g, DataType::Float16, &[8, 16, 1, 1], &[0x3800u16; 128]);
    let b = weight(&mut g, DataType::Float16, &[8], &[0u16; 8]);
    let cast = [("to", Attribute::Int(1))];
    let w = op(&mut g, "Cast", &[raw], &[8, 16, 1, 1], &cast);
    let bias = op(&mut g, "Cast", &[b], &[8], &cast);
    let y = op(&mut g, "Conv", &[x, w, bias], &[1, 8, 4, 4], &[]);
    g.set_outputs(vec![y]);
    plan(&g).unwrap();
    g.add_input(b);
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_widened_gemm_preserves_weight_order() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 16]));
    g.add_input(x);
    let mut weights = [0u16; 128];
    for i in 0..8 {
        weights[8 * (i + 2) + i] = f16::ONE.to_bits();
    }
    let raw = weight(&mut g, DataType::Float16, &[16, 2, 4], &weights);
    let w = op(
        &mut g,
        "Cast",
        &[raw],
        &[16, 2, 4],
        &[("to", Attribute::Int(1))],
    );
    let shape = weight(&mut g, DataType::Int64, &[2], &[16i64, 8]);
    let w = op(&mut g, "Reshape", &[w, shape], &[16, 8], &[]);
    let y = op(&mut g, "Gemm", &[x, w], &[1, 8], &[]);
    g.set_outputs(vec![y]);
    let data = (0..16).map(|i| i as f32).collect::<Vec<_>>();
    let out = run_native(g.clone(), &[&data]);
    assert_eq!(out[0], data[2..10]);
    g.add_input(shape);
    assert!(build(&g).is_err());
}

#[test]
fn row_norm_requires_a_positive_half_epsilon() {
    for kind in [
        "LayerNormalization",
        "InstanceNormalization",
        "RMSNormalization",
    ] {
        let mut g = if kind == "RMSNormalization" {
            rms_graph(&[], 1., 8, 1e-5)
        } else {
            row_norm(kind, 3, 8)
        };
        let id = g.value(g.outputs()[0]).producer().unwrap();
        for (eps, valid) in [
            (1e-12, false),
            (2.0_f32.powi(-25), false),
            (f16::from_bits(1).to_f32(), true),
            (1e-5, true),
        ] {
            g.node_mut(id)
                .attributes_mut()
                .insert("epsilon".into(), Attribute::Float(eps));
            for stabilize in [false, true] {
                let policy = Normalization {
                    row_norm: if stabilize {
                        RowNorm::Extended
                    } else {
                        RowNorm::Native
                    },
                    stabilize_rms: stabilize,
                    ..Default::default()
                };
                assert_eq!(policy.plan(&g).is_ok(), valid, "{kind} epsilon={eps}");
            }
        }
    }
}

#[test]
fn short_row_norm_lifts_only_lossy_epsilon_within_the_extent_limit() {
    for (width, epsilon, policy, expected) in [
        (32, 1e-6, RowNorm::Extended, 256.),
        (33, 1e-6, RowNorm::Short, 1.),
        (8192, 1e-6, RowNorm::Extended, 256.),
        (8193, 1e-6, RowNorm::Extended, 1.),
        (32, 1e-6, RowNorm::Native, 1.),
        (32, 1e-4, RowNorm::Extended, 1.),
        (32, 2.0f32.powi(-20), RowNorm::Extended, 1.),
    ] {
        let b = Builder::new();
        let x = b.placeholder([1, 2, width], Float32).unwrap();
        let (_, adjusted) = stabilize_norm(&b, &x, &[-1], epsilon, policy).unwrap();
        assert_eq!(adjusted, epsilon * expected);
    }
}

#[test]
fn short_row_norm_extends_mean_recovery_only_for_lossy_epsilon() {
    for kind in ["LayerNormalization", "InstanceNormalization"] {
        for (width, eps, expected) in [
            (32, 1e-4, 1),
            (33, 1e-4, 0),
            (512, 1e-6, 1),
            (8193, 1e-6, 0),
        ] {
            let policy = Normalization {
                row_norm: RowNorm::Extended,
                ..Default::default()
            };
            let mut g = row_norm(kind, 3, width);
            let id = g.value(g.outputs()[0]).producer().unwrap();
            g.node_mut(id)
                .attributes_mut()
                .insert("epsilon".into(), Attribute::Float(eps));
            let p = policy.plan(&g).unwrap();
            let program = p.graph.program(&p.outputs, &[Float32]).unwrap();
            let ops = program.operations();
            assert_eq!(
                ops.iter().filter(|op| *op == "reduce_min").count(),
                expected
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_wide_row_norm_keeps_small_variance_and_large_spans() {
    for width in [64, 256, 512, 8192] {
        let pairs = [
            (1., 1. + 1. / 1024.),
            (-2., -2. + 1. / 1024.),
            (2048., 2050.),
            (-65504., 65504.),
            (123., 123.),
            (0., 2048.),
        ];
        let data = pairs
            .iter()
            .flat_map(|&(lo, hi)| [lo, hi].into_iter().cycle().take(width))
            .collect::<Vec<f32>>();
        for kind in ["LayerNormalization", "InstanceNormalization"] {
            let out = run_native_policy(
                row_norm(kind, pairs.len(), width),
                &[&data],
                None,
                Normalization {
                    row_norm: RowNorm::Extended,
                    ..Default::default()
                },
            );
            for ((lo, hi), row) in pairs.into_iter().zip(out[0].chunks_exact(width)) {
                let half_span = (hi - lo) * 0.5;
                let delta = 0.5 * half_span / (half_span * half_span + 1e-6).sqrt();
                for (index, y) in row.iter().enumerate() {
                    let expected = 0.125 + if index % 2 == 0 { -delta } else { delta };
                    let tolerance = if half_span < 0.001 { 0.0005 } else { 0.003 };
                    assert!(
                        (expected - y).abs() < tolerance,
                        "{kind} width {width} ({lo}, {hi}) lane {index}: {expected} vs {y}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_row_norm_broadcasts_scale_and_recovers_small_differences() {
    let data = (0..160)
        .map(|i| match i / 16 {
            3 => 2048. + (i % 2) as f32 * 2.,
            4 => -16. - (i % 2) as f32 / 64.,
            5 => {
                if i % 16 == 0 {
                    -65504.
                } else {
                    65504.
                }
            }
            6 => 1. + (i % 2) as f32 / 1024.,
            7 => (i % 2) as f32 / 512.,
            8 => (i % 2) as f32 * 2047.,
            9 => (i % 2) as f32 * 2048.,
            _ => ((i * 7) % 17) as f32 / 16. + (i / 16) as f32,
        })
        .collect::<Vec<_>>();
    for kind in ["LayerNormalization", "InstanceNormalization"] {
        for (policy, rows) in [(RowNorm::Native, 3), (RowNorm::Short, 10)] {
            let data = &data[..rows * 16];
            let out = run_native_policy(
                row_norm(kind, rows, 16),
                &[data],
                None,
                Normalization {
                    row_norm: policy,
                    ..Default::default()
                },
            );
            for (row, result) in data.chunks_exact(16).zip(out[0].chunks_exact(16)) {
                let mean = row.iter().sum::<f32>() / 16.;
                let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 16.;
                for (v, y) in row.iter().zip(result) {
                    let expected = 0.5 * (v - mean) / (var + 1e-6).sqrt() + 0.125;
                    assert!(
                        (expected - y).abs() < if var <= 1e-6 { 0.0005 } else { 0.003 },
                        "{kind} {row:?}: {expected} vs {y}"
                    );
                }
            }
        }
    }
}

#[test]
fn reduced_channel_bias_requires_matching_types() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let shape = [1, 4, 8];
        let x = g.create_value(DataType::Float32, static_shape(shape));
        g.add_input(x);
        let x = op(
            &mut g,
            "Cast",
            &[x],
            &shape,
            &[("to", Attribute::Int(dtype.to_onnx().into()))],
        );
        let w = weight(&mut g, dtype, &[8, 8], &[half_bits(dtype, 0.125); 64]);
        let b = weight(&mut g, dtype, &[8], &[half_bits(dtype, 0.5); 8]);
        let product = op(&mut g, "Gemm", &[x, w], &shape, &[]);
        let sum = op(&mut g, "Add", &[product, b], &shape, &[]);
        for id in [x, product, sum] {
            g.value_mut(id).set_dtype(dtype);
        }
        let y = op(&mut g, "Cast", &[sum], &shape, &[("to", Attribute::Int(1))]);
        g.add_output(y);
        let matched = |g: &Graph| {
            let n = producer(g, sum, "Add").unwrap();
            matches!(
                Region::detect(&Source::from(g), n).unwrap(),
                Some(Region::BiasedProjection { .. })
            )
        };
        assert!(matched(&g));
        plan(&g).unwrap();
        g.value_mut(sum).set_dtype(DataType::Float32);
        assert!(!matched(&g));
        assert!(plan(&g).is_err());
    }
}

#[test]
fn channel_bias_requires_private_product_and_immutable_vector() {
    let matched = |g: &Graph| {
        let n = producer(g, g.outputs()[0], "Add").unwrap();
        matches!(
            Region::detect(&Source::from(g), n).unwrap(),
            Some(Region::BiasedProjection { .. })
        )
    };
    for (reverse, dtype) in bias_cases() {
        let (mut g, p, bias) = biased_projection(reverse, 16, dtype);
        assert!(matched(&g));
        plan(&g).unwrap();
        assert_eq!(producer(&g, p, "Gemm").unwrap().inputs().len(), 2);
        g.add_output(p);
        assert!(!matched(&g));
        g.remove_output(1);
        g.add_input(bias);
        assert!(!matched(&g));
    }
    assert!(!matched(&biased_projection(false, 1, DataType::Float32).0));
    let (mut g, p, _) = biased_projection(false, 16, DataType::Float32);
    let y = op(&mut g, "Identity", &[p], &[1, 3, 16], &[]);
    g.add_output(y);
    assert!(!matched(&g));
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_channel_bias_preserves_each_projection_lane() {
    let x = (0..48).map(|i| (i as f32 - 24.) / 8.).collect::<Vec<_>>();
    let expected = (0..48)
        .map(|i| x[i / 16 * 16 + (i + 3) % 16] * 0.5 + (i % 16) as f32 / 32.)
        .collect::<Vec<_>>();
    for (reverse, dtype) in bias_cases() {
        let y = run_native(biased_projection(reverse, 16, dtype).0, &[&x]);
        assert_eq!(y[0], expected);
    }
}

#[test]
fn projection_admission_checks_the_scaled_bias_before_rounding() {
    let (mut g, projected) = projected_residual();
    let sum = producer(&g, projected, "Add").unwrap();
    let bias = sum
        .input_values()
        .find(|&v| g.is_constant_initializer(v))
        .unwrap();
    let cutoff = 65520f32 / range::SCALE;
    for (value, valid) in [(cutoff.next_down(), true), (cutoff, false)] {
        g.set_initializer(
            bias,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![16],
                    bytemuck::cast_slice(&[value; 16]).to_vec(),
                )
                .into(),
            ),
        );
        for materialize in [false, true] {
            let plan = Normalization::from(GroupNorm::Scaled).partition_plan(
                &g,
                &HashMap::new(),
                materialize,
            );
            assert_eq!(
                plan.is_ok(),
                valid,
                "bias={value}, materialize={materialize}"
            );
        }
    }
}

#[test]
fn residual_projection_requires_private_result() {
    let (mut g, v) = projected_residual();
    let scale = |g: &Graph| {
        let src = Source::from(g);
        let region = Region::detect(&src, producer(g, v, "Add").unwrap())
            .unwrap()
            .unwrap();
        range::RangePlan::new(&src, GroupNorm::Scaled, &[(v, region)].into()).projection_scale(v)
    };
    GroupNorm::Scaled.plan(&g).unwrap();
    assert_eq!(scale(&g), range::SCALE);
    g.add_output(v);
    assert_eq!(scale(&g), 1.);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scaled_projection_matches_unscaled_residual() {
    let x = (0..48).map(|i| (i as f32 - 24.) / 8.).collect::<Vec<_>>();
    let data: [&[f32]; 2] = [&x, &[1., -2., 3.]];
    let (g, _) = projected_residual();
    let reference = run_native_policy(g.clone(), &data, None, GroupNorm::Half);
    let result = run_native_policy(g, &data, None, GroupNorm::Scaled);
    for (actual, expected) in result[0].iter().zip(&reference[0]) {
        assert!((actual - expected).abs() < 0.005, "{actual} vs {expected}");
    }
}

#[test]
fn immutable_phase_requires_fixed_coordinates() {
    for runtime in [true, false] {
        let graph = fixed_angles(runtime);
        let g = Source::from(&graph);
        let b = Builder::new();
        for n in g
            .nodes()
            .values()
            .filter(|n| matches!(n.op_type.as_str(), "Sin" | "Cos"))
        {
            assert_eq!(
                fourier::fixed(&g, &b, n, n.outputs()[0].unwrap())
                    .transpose()
                    .unwrap()
                    .is_some(),
                !runtime
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_immutable_phase_preserves_large_positions() {
    let out = run_native(fixed_angles(false), &[&[0.; 6]]);
    for (i, p) in [0f32, 17000., 31000.].into_iter().enumerate() {
        for (j, f) in [1., 0.099999994].into_iter().enumerate() {
            let (s, c) = (p * f).sin_cos();
            for (row, expected) in out.iter().zip([s, c]) {
                assert!(
                    (row[i * 2 + j] - expected).abs() < 0.001,
                    "{row:?} vs {expected}"
                );
            }
        }
    }
}
