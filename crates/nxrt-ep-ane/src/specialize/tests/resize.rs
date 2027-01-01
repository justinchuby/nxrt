use super::*;

#[test]
fn transposed_activation_does_not_match_an_ordinary_linear() {
    for trans_b in [false, true] {
        let mut g = transposed_activation_graph(trans_b, 4);
        plan(&g).unwrap();
        let id = g.value(g.outputs()[0]).producer().unwrap();
        assert_eq!(nxrt_ir::gemm::linear_trans_b(&g, g.node(id)), None);
        g.node_mut(id)
            .attributes_mut()
            .insert("transA".into(), Attribute::Int(2));
        assert!(plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_transposed_activation_preserves_batch_and_channel_order() {
    let data = (0..30).map(|i| i as f32).collect::<Vec<_>>();
    for trans_b in [false, true] {
        for n in [1, 4] {
            let y = run_native(transposed_activation_graph(trans_b, n), &[&data]);
            assert_eq!(y[0].len(), 10 * n);
            for (i, &value) in y[0].iter().enumerate() {
                let index = i / n / 5 * 15 + (i % n % 3) * 5 + i / n % 5;
                assert_eq!(
                    value,
                    data[index] + 0.5,
                    "lane {i}, n={n}, transB={trans_b}"
                );
            }
        }
    }
}

#[test]
fn projected_heads_accept_both_weight_orders() {
    for trans_b in [false, true] {
        plan(&head_projection(trans_b)).unwrap();
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_head_projection_preserves_each_lane() {
    let x = (0..128).map(|i| i as f32 / 32.).collect::<Vec<_>>();
    let d = (0..16).map(|i| (1 << (i % 4)) as f32).collect::<Vec<_>>();
    for trans_b in [false, true] {
        let y = run_native(head_projection(trans_b), &[&x, &d]);
        for (i, &actual) in y[0].iter().enumerate() {
            let c = (i + 3) % 16;
            let row = c / 8 * 8 + i / 16;
            let expected = x[row * 8 + c % 8] * 0.5 / d[row] + 0.25;
            assert_eq!(actual, expected, "lane {i}");
        }
    }
}

#[test]
fn patch_filter_requires_immutable_rows_and_shape() {
    for last in [false, true] {
        for half in [false, true] {
            let (mut g, raw, _) = patch_filter(last, half);
            let p = plan(&g).unwrap();
            let program = p
                .graph
                .program(&p.outputs, &[ane::DataType::Float16])
                .unwrap();
            let mil = program.mil().unwrap();
            assert!(mil.text.contains("conv("));
            assert!(!mil.text.contains("transpose("));
            assert!(!mil.text.contains("reshape("));
            g.add_input(raw);
            assert!(plan(&g).is_err());
            let (mut g, _, target) = patch_filter(last, half);
            g.add_input(target);
            assert!(plan(&g).is_err());
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_patch_filter_keeps_spatial_and_channel_order() {
    let x = (0..48).map(|i| (i % 5) as f32).collect::<Vec<_>>();
    for last in [false, true] {
        for half in [false, true] {
            let (g, _, _) = patch_filter(last, half);
            let y = run_native(g, &[&x]);
            assert_eq!(y[0].len(), 8);
            for (i, &actual) in y[0].iter().enumerate() {
                let mut expected = 0.;
                for c in 0..2 {
                    for tap in 0..6 {
                        let w = 12 * (i / 4) + if last { tap * 2 + c } else { c * 6 + tap };
                        let pixel = c * 24 + i / 2 % 2 * 12 + i % 2 * 3 + tap / 3 * 6 + tap % 3;
                        expected += x[pixel] * w as f32 / 32.;
                    }
                }
                assert_eq!(
                    actual, expected,
                    "output {i}, channels_last={last}, half={half}"
                );
            }
        }
    }
}

#[test]
fn integer_views_require_explicit_conversion_on_every_branch() {
    let mut g = integer_views();
    assert_eq!(build(&g).unwrap().inputs.len(), 1);
    let x = g.inputs()[0];
    let bad = op(&mut g, "Neg", &[x], &[2, 3], &[]);
    g.add_output(bad);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_integer_views_preserve_order_and_nonzero_signs() {
    let data = [-2i64, 0, 1, 0, 9, -8];
    let y = run_native_inputs(integer_views(), &[], Some(bytemuck::cast_slice(&data)));
    assert_eq!(y[0], [2., 0., -1., 0., -9., 8.]);
    assert_eq!(y[1], [1., 0., 1., 1., 0., 1., 0., 1., 1., 0., 1., 1.]);
}

#[test]
fn omitted_reduction_axes_span_the_batch_unless_noop() {
    for kind in [
        "ReduceMax",
        "ReduceMin",
        "ReduceMean",
        "ReduceSum",
        "ReduceL2",
        "ReduceSumSquare",
    ] {
        let p = plan(&all_axes(kind, 0)).unwrap();
        assert_eq!(p.outputs[0].shape(), [1, 1, 1]);
        let noop = plan(&all_axes(kind, 1));
        if matches!(kind, "ReduceL2" | "ReduceSumSquare") {
            assert!(noop.is_err());
        } else {
            assert_eq!(noop.unwrap().outputs[0].shape(), [2, 2, 2]);
        }
        assert!(plan(&all_axes(kind, 2)).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_all_axes_include_the_second_batch() {
    let x = [-4., -3., -2., -1., 1., 2., 3., 8.];
    for (kind, expected) in [
        ("ReduceMax", 8.),
        ("ReduceMin", -4.),
        ("ReduceSum", 4.),
        ("ReduceMean", 0.5),
    ] {
        let y = run_native(all_axes(kind, 0), &[&x]);
        assert_eq!(y[0], [expected], "{kind}");
    }
}

#[test]
fn spatial_norm_checks_axis_metadata() {
    for keep in [true, false] {
        let (mut g, axis) = spatial_norm(&[1, -2], keep);
        plan(&g).unwrap();
        g.add_input(axis);
        assert!(plan(&g).is_err());
        for axes in [[1, -3], [1, 4], [1, 3]] {
            assert!(plan(&spatial_norm(&axes, keep).0).is_err());
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_spatial_norm_preserves_batch_and_feature_axes() {
    let x = [3., 0., -5., 0., 0., 12., -4., 0., 0., 0., 0., 0.];
    for keep in [true, false] {
        let y = run_native(spatial_norm(&[1, -2], keep).0, &[&x]);
        assert_eq!(y[0], [5., 0., 13.]);
        assert_eq!(y[1], [25., 0., 169.]);
    }
}

#[test]
fn asymmetric_resize_crops_only_an_exact_trailing_sample() {
    for size in [[5, 9], [6, 9], [8, 5], [3, 14], [8, 14], [11, 19]] {
        let plan = plan(&skip_resize(size)).unwrap();
        assert_eq!(&plan.outputs[0].shape()[2..], &size);
    }
    for size in [[4, 9], [5, 8], [2, 10], [14, 5]] {
        assert!(plan(&skip_resize(size)).is_err());
    }
    let mut g = skip_resize([5, 9]);
    let id = g.value(g.outputs()[0]).producer().unwrap();
    g.node_mut(id).attributes_mut().insert(
        "coordinate_transformation_mode".into(),
        Attribute::String(b"half_pixel".to_vec()),
    );
    g.node_mut(id).attributes_mut().remove("nearest_mode");
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_resize_odd_skip_matches_asymmetric_floor() {
    let data: Vec<_> = (0..30).map(|x| x as f32).collect();
    for [h, w] in [[5, 9], [6, 9], [8, 5], [3, 14], [8, 14], [11, 19]] {
        let out = run_native(skip_resize([h, w]), &[&data]);
        for (i, &actual) in out[0].iter().enumerate() {
            let (c, y, x) = (i / (h * w), i / w % h, i % w);
            assert_eq!(actual, data[c * 15 + (y * 3 / h) * 5 + x * 5 / w]);
        }
    }
}

#[test]
fn spatial_resize_follows_declared_axis_order() {
    for scales in [true, false] {
        for axes in [&[3, 2][..], &[-1, -2]] {
            plan(&spatial_resize(axes, scales)).unwrap();
        }
        for axes in [&[2, 3][..], &[3, -1], &[4, 2], &[3, 1], &[2]] {
            assert!(plan(&spatial_resize(axes, scales)).is_err());
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_spatial_resize_aligns_corners() {
    let x = [0., 2., 4., 10., 12., 14.];
    let y = run_native(spatial_resize(&[-1, -2], false), &[&x]);
    assert_eq!(
        y[0],
        [
            0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14.
        ]
    );
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_embedding_indices_preserve_row_order() {
    for shape in [&[4][..], &[2, 2]] {
        let y = run_native_inputs(
            embedding_graph(shape, 2048),
            &[],
            Some(bytemuck::cast_slice(&[1025i64, -1, 1025, -2048])),
        );
        let expected = [1025, 2047, 1025, 0]
            .into_iter()
            .flat_map(|row| (0..8).map(move |j| ((row * 8 + j) % 251) as f32))
            .collect::<Vec<_>>();
        assert_eq!(y[0], expected);
    }
}

#[test]
fn embedding_indices_require_one_shared_row_domain() {
    let mut g = embedding_graph(&[2, 2], 16);
    let ids = g.inputs()[0];
    let p = plan(&g).unwrap();
    assert!(
        p.inputs
            .values()
            .any(|(_, t)| matches!(t, Some(Transform::Indices(16))))
    );
    let other = weight(&mut g, DataType::Float32, &[8, 2], &[0f32; 16]);
    let y = op(&mut g, "Gather", &[other, ids], &[2, 2, 2], &[]);
    g.add_output(y);
    assert!(plan(&g).is_err());
    assert!(plan(&embedding_graph(&[1], 2049)).is_err());
}

#[test]
fn embedding_indices_reject_out_of_range_before_narrowing() {
    for index in [i64::MIN, -17, 16, 65536, i64::MAX] {
        let lanes = [0i64, index];
        assert!(crate::checked_indices(bytemuck::cast_slice(&lanes), 16).is_err());
    }
    assert!(crate::checked_indices(&[0; 7], 16).is_err());
    assert!(crate::checked_indices(bytemuck::cast_slice(&[-16i64, 15]), 16).is_ok());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_embedding_indices_cover_every_admitted_row() {
    let ids = (0i64..2048).rev().collect::<Vec<_>>();
    let output = run_native_inputs(
        embedding_graph(&[2048], 2048),
        &[],
        Some(bytemuck::cast_slice(&ids)),
    );
    assert_eq!(output[0].len(), 2048 * 8);
    for (i, row) in ids.into_iter().enumerate() {
        for j in 0..8 {
            assert_eq!(
                output[0][i * 8 + j],
                ((row as usize * 8 + j) % 251) as f32,
                "row {row} lane {j}"
            );
        }
    }
}

#[test]
fn mixed_ports_require_opt_in_and_uniform_half_outputs() {
    let mut g = mixed_surface_graph(false);
    let provider = crate::AneExecutionProvider {
        allow_fp16_compute: true,
        ..Default::default()
    };
    let weights = Default::default();
    assert!(
        crate::AneExecutionProvider::default()
            .partition_plan(&g, &weights, false)
            .is_err()
    );
    assert!(plan(&g).is_err());
    let (p, dtype) = provider.partition_plan(&g, &weights, false).unwrap();
    assert_eq!(dtype, DataType::Float16);
    assert_eq!(p.inputs.len(), 2);
    // MIL computes in FP16. Check physical feed types before the input cast.
    let program = p
        .graph
        .program(&p.outputs, &[ane::DataType::Float16])
        .unwrap();
    assert_eq!(program.inputs().len(), 2);
    for (tensor, (_, _, surface)) in program.feed_tensors().iter().zip(program.inputs()) {
        let slot = p.inputs[tensor].0;
        assert_eq!(
            *surface,
            crate::surface_dtype(g.value(g.inputs()[slot]).dtype())
        );
    }
    let t = g.inputs()[1];
    let extra = op(&mut g, "Relu", &[t], &[1, 16], &[]);
    g.set_outputs(vec![g.outputs()[0], extra]);
    assert!(provider.partition_plan(&g, &weights, false).is_err());
}

#[test]
fn dynamic_half_outputs_bind_both_input_types_and_reject_mixed_outputs() {
    use nxrt_ep_api::{ExecutionProvider, Kernel, TensorMetadata};
    let mut g = mixed_surface_graph(true);
    let provider = crate::AneExecutionProvider {
        allow_fp16_compute: true,
        ..Default::default()
    };
    let weights = Default::default();
    assert!(!crate::AneExecutionProvider::default().borrow_partition_initializers(&g));
    assert!(provider.borrow_partition_initializers(&g));
    assert!(plan(&g).is_err());
    let (_, dtype) = provider.partition_plan(&g, &weights, false).unwrap();
    assert_eq!(dtype, DataType::Float16);
    let kernel = crate::dynamic::Dynamic::new(&g, &weights, &provider);
    let resolve = |a, b| {
        kernel.resolve_output_shapes(&[
            TensorMetadata::new(DataType::Float16, &[a, 16], true),
            TensorMetadata::new(DataType::Float32, &[b, 16], true),
        ])
    };
    assert!(resolve(3, 4).is_err());
    for n in [3, 7, 3] {
        assert_eq!(resolve(n, n).unwrap(), Some(vec![vec![n, 16]]));
    }
    g.set_outputs(vec![g.outputs()[0], g.inputs()[1]]);
    assert!(!provider.borrow_partition_initializers(&g));
    assert!(provider.partition_plan(&g, &weights, false).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_mixed_ports_preserve_f16_output() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView};
    use nxrt_ir::DeviceId;

    let provider = crate::AneExecutionProvider {
        allow_fp16_compute: true,
        ..Default::default()
    };
    for dynamic in [false, true] {
        let g = mixed_surface_graph(dynamic);
        let k = provider
            .compile_claimed_partition(&g, &Default::default())
            .unwrap()
            .unwrap();
        let rows = if dynamic { 7 } else { 1 };
        for (n, delta) in [(1, 0.5_f32), (rows, -1.5), (1, 2.)] {
            let x = vec![f16::from_f32(1.); n * 16];
            let t = vec![delta; n * 16];
            let mut y = vec![f16::ZERO; n * 16];
            let shape = [n, 16];
            let inputs = [
                TensorView::new(
                    DevicePtr(x.as_ptr().cast()),
                    DataType::Float16,
                    &shape,
                    &[16, 1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(t.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &[16, 1],
                    DeviceId::cpu(),
                ),
            ];
            if dynamic && n == 7 {
                let mut wrong = vec![0f32; n * 16];
                let mut output = TensorMut::new(
                    DevicePtrMut(wrong.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &[16, 1],
                    DeviceId::cpu(),
                );
                assert!(
                    k.execute(&inputs, std::slice::from_mut(&mut output))
                        .is_err()
                );
                assert_eq!(wrong, vec![0.; n * 16]);
            }
            k.execute(
                &inputs,
                &mut [TensorMut::new(
                    DevicePtrMut(y.as_mut_ptr().cast()),
                    DataType::Float16,
                    &shape,
                    &[16, 1],
                    DeviceId::cpu(),
                )],
            )
            .unwrap();
            assert_eq!(y, vec![f16::from_f32(2. * (1. + delta)); n * 16]);
        }
    }
}
