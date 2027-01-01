use super::*;

#[test]
fn cast_visibility_keeps_fp32_nonzero_semantics() {
    let g = cast_visibility();
    let plan = build(&g).unwrap();
    let m = plan
        .inputs
        .values()
        .find_map(|(_, t)| {
            if let Some(Transform::Mask(m)) = t {
                Some(m)
            } else {
                None
            }
        })
        .unwrap();
    let bytes = bytemuck::cast_slice(&[0f32, -1e-30, f32::NAN, -0.]);
    let mut dst = [0.; 10];
    m.write(bytes, &mut dst).unwrap();
    assert_eq!(dst, [1., 0., 1., 1., 1., 1., 1., 0., 1., 1.]);
    assert!(m.write(bytes, &mut dst[..9]).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_cast_visibility_fills_both_edges() {
    let out = run_native(cast_visibility(), &[&[0., -1e-30, f32::NAN, -0.]]);
    assert_eq!(out[0], [2., -1., 2., 2., 2., 2., 2., -1., 2., 2.]);
}

#[test]
fn pad_selected_axes_validate_metadata_and_mask_layout() {
    let g = sequence_pad(&[2, 3, 4], &[1, 3], &[2, 7, 4]);
    plan(&with_pad_axes(g.clone(), &[-2], true)).unwrap();
    let mut narrow = g.clone();
    let axis = weight(&mut narrow, DataType::Int32, &[1], &[-2_i32]);
    let node = narrow.node(NodeId(0)).clone();
    let mut inputs = node.inputs().to_vec();
    inputs.push(Some(axis));
    narrow.replace_node(NodeId(0), node.with_inputs(inputs));
    plan(&narrow).unwrap();
    for axes in [vec![0], vec![3], vec![1, -2], vec![-1]] {
        assert!(plan(&with_pad_axes(g.clone(), &axes, false)).is_err());
    }
    let mut mask = cast_visibility();
    let pads = weight(&mut mask, DataType::Int64, &[2], &[1_i64, 2]);
    let n = mask.node(NodeId(0)).clone();
    let mut args = n.inputs().to_vec();
    args[1] = Some(pads);
    mask.replace_node(NodeId(0), n.with_inputs(args));
    let mask = with_pad_axes(mask, &[-1], false);
    let mut edge = mask.clone();
    edge.node_mut(NodeId(0))
        .attributes_mut()
        .insert("mode".into(), Attribute::String(b"edge".to_vec()));
    assert!(plan(&edge).is_err());
    let plan = plan(&mask).unwrap();
    assert!(
        plan.inputs
            .values()
            .any(|input| matches!(input, (0, Some(Transform::Mask(_)))))
    );
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_edge_pad_replicates_selected_axes() {
    let mut g = sequence_pad(&[2, 3], &[2, 1, 1, 0], &[3, 6]);
    g.node_mut(NodeId(0))
        .attributes_mut()
        .insert("mode".into(), Attribute::String(b"edge".to_vec()));
    let g = with_pad_axes(g, &[-1, 0], true);
    let actual = run_native(g, &[&[1., 2., 3., 4., 5., 6.]]);
    assert_eq!(
        actual[0],
        [
            1., 1., 1., 2., 3., 3., 1., 1., 1., 2., 3., 3., 4., 4., 4., 5., 6., 6.
        ]
    );
}

#[test]
fn constant_pad_checks_logical_axes_and_rank() {
    for g in [
        sequence_pad(&[4], &[1, 2], &[7]),
        sequence_pad(&[3, 4], &[1, 2, 0, 1], &[4, 7]),
        sequence_pad(&[2, 3, 4], &[0, 1, 2, 0, 0, 1], &[2, 4, 7]),
    ] {
        plan(&g).unwrap();
    }
    for g in [
        sequence_pad(&[2, 2, 3, 4], &[1, 0, 0, 0, 0, 0, 0, 0], &[3, 2, 3, 4]),
        sequence_pad(&[2, 3, 4], &[0, 0, 0, 0, 0, 1], &[2, 3, 4]),
        sequence_pad(&[2, 3, 4], &[0, 0, 0, 1], &[2, 3, 5]),
        sequence_pad(&[2, 3, 4], &[0, 0, -1, 0, 0, 1], &[2, 3, 4]),
    ] {
        assert!(plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_sequence_pad_preserves_batch_and_nonzero_fill() {
    let data = (0..24).map(|i| i as f32).collect::<Vec<_>>();
    let mut expected = vec![-1f32; 56];
    for (i, row) in data.chunks_exact(4).enumerate() {
        let start = (i / 3 * 4 + i % 3 + 1) * 7 + 2;
        expected[start..start + 4].copy_from_slice(row);
    }
    let g = sequence_pad(&[2, 3, 4], &[0, 1, 2, 0, 0, 1], &[2, 4, 7]);
    assert_eq!(run_native(g, &[&data])[0], expected);
    let g = sequence_pad(&[2, 3, 4], &[2, 1, 1, 0], &[2, 4, 7]);
    assert_eq!(
        run_native(with_pad_axes(g, &[-1, 1], false), &[&data])[0],
        expected
    );
    let g = sequence_pad(&[2, 3, 4], &[1, 0], &[2, 4, 4]);
    let mut padded = vec![0.; 32];
    padded[4..16].copy_from_slice(&data[..12]);
    padded[20..].copy_from_slice(&data[12..]);
    assert_eq!(
        run_native(with_pad_axes(g, &[1], true), &[&data])[0],
        padded
    );
}

#[test]
fn rms_downscaling_respects_the_epsilon_error_budget() {
    use super::super::projection::rms_scale_bounds;
    assert_eq!(rms_scale_bounds(24, 1e-6), (1024., 0.25));
    assert_eq!(rms_scale_bounds(4096, 1e-6), (2048., 1.));
    let epsilon = 1. / (256. * 1024.);
    assert_eq!(rms_scale_bounds(1024, epsilon), (1024., 0.25));
    assert_eq!(rms_scale_bounds(1025, epsilon), (2048., 1.));
}

#[test]
fn rms_lift_requires_lossy_epsilon_and_bounded_width() {
    for (width, epsilon, eligible) in [
        (512, 1e-6, true),
        (8192, 1e-6, true),
        (8193, 1e-6, false),
        (8, 1e-4, false),
        (8, 2.0f32.powi(-20), false),
    ] {
        let g = rms_graph(&[], 1., width, epsilon);
        for stabilize_rms in [false, true] {
            let policy = Normalization {
                stabilize_rms,
                ..Default::default()
            };
            let p = policy.plan(&g).unwrap();
            let program = p.graph.program(&p.outputs, &[Float32]).unwrap();
            assert_eq!(
                program.operations().iter().any(|op| op == "reduce_max"),
                eligible && stabilize_rms
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_rms_lift_preserves_tiny_and_extreme_rows() {
    for width in [8, 16, 24, 64, 512] {
        let mut data = Vec::new();
        for peak in [0., 1. / 2048., 1. / 1024., 2048., -2050., 65504.] {
            data.extend([peak, -peak, peak * 0.5, 0.].repeat(width / 4));
        }
        check_stabilized_rms(width, &data);
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_rms_large_activations_keep_the_inverse_in_range() {
    for width in [8, 16, 24, 64, 1024] {
        // Exercise the scale transition and mixed signs near FP16 maximum.
        let mut data = Vec::new();
        for peak in [1023., 1024., 1025., -1025., -2048.] {
            data.extend([peak, -peak, peak * 0.5, 0.].repeat(width / 4));
        }
        data.extend((0..width).map(|i| {
            let v = ((i * 44 + 13) % 63) as f32 - 31.;
            half::f16::from_f32(65504. * v / 32.).to_f32()
        }));
        check_stabilized_rms(width, &data);
    }
}

#[test]
fn rms_scalar_and_feature_scale_checks() {
    for shape in [&[][..], &[8]] {
        plan(&scaled_rms(shape, 1.)).unwrap();
        plan(&scaled_rms(shape, -0.5)).unwrap();
    }
    for shape in [&[3][..], &[2, 8]] {
        assert!(plan(&scaled_rms(shape, 1.)).is_err());
    }
    assert!(plan(&scaled_rms(&[], f32::INFINITY)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_rms_scalar_matches_last_axis_reference() {
    let data = (0..48).map(|i| (i as f32 - 20.) / 16.).collect::<Vec<_>>();
    for scale in [1., -0.5] {
        let out = run_native(scaled_rms(&[], scale), &[&data]);
        for (x, y) in data.chunks_exact(8).zip(out[0].chunks_exact(8)) {
            let rms = (x.iter().map(|v| v * v).sum::<f32>() / 8. + 1e-6).sqrt();
            for (&v, &actual) in x.iter().zip(y) {
                assert!((v / rms * scale - actual).abs() < 0.003);
            }
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_rms_handles_extreme_and_ordinary_rows_together() {
    let data: Vec<f32> = [0., 0.001, 0.5, 256., 1024., 65504.]
        .into_iter()
        .flat_map(|v| [v, -v, v * 0.5, -v * 0.25, 0., 0., 0., 0.])
        .collect();
    let out = run_native(scaled_rms(&[8], -0.5), &[&data]);
    for (x, y) in data.chunks_exact(8).zip(out[0].chunks_exact(8)) {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / 8. + 1e-6).sqrt();
        for (&v, &actual) in x.iter().zip(y) {
            let expected = -0.5 * v / rms;
            assert!(
                (actual - expected).abs() < 0.005,
                "{x:?}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn video_results_keep_five_logical_axes_and_validate_permutations() {
    for swap in [false, true] {
        let mut g = video_output_view(swap);
        let p = plan(&g).unwrap();
        let y = g.outputs()[0];
        assert_eq!(p.output_shapes, [dims(&g, y).unwrap()]);
        assert_eq!(
            p.outputs[0].shape(),
            if swap { [2, 2, 12, 8] } else { [2, 3, 8, 8] }
        );
        if swap {
            let n = g.value(y).producer().unwrap();
            g.node_mut(n)
                .attributes_mut()
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3, 3]));
        } else {
            let z = op(&mut g, "Relu", &[y], &[2, 3, 2, 4, 8], &[]);
            g.add_output(z);
        }
        assert!(plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_video_results_preserve_frame_and_channel_order() {
    let data = (0..384).map(|i| i as f32).collect::<Vec<_>>();
    assert_eq!(run_native(video_output_view(false), &[&data])[0], data);
    let mut expected = Vec::new();
    for b in 0..2 {
        for c in 0..2 {
            for t in 0..3 {
                let start = ((b * 3 + t) * 2 + c) * 32;
                expected.extend_from_slice(&data[start..start + 32]);
            }
        }
    }
    assert_eq!(run_native(video_output_view(true), &[&data])[0], expected);
}

#[test]
fn video_views_require_a_singleton_batch_and_nonbatch_concat() {
    plan(&frame_groups(1)).unwrap();
    assert!(plan(&frame_groups(2)).is_err());
    plan(&video_mask(-4)).unwrap();
    assert!(plan(&video_mask(0)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_video_views_preserve_frame_groups_and_mask_planes() {
    let input = (0..64).map(|v| v as f32).collect::<Vec<_>>();
    let groups = run_native(frame_groups(1), &[&input]);
    for (output, (start, count)) in groups.iter().zip([(0, 1), (1, 3)]) {
        for (i, &v) in output.iter().enumerate() {
            let frame = start + (i / 8) % count;
            let channel = i / (8 * count);
            assert_eq!(v, input[frame * 16 + channel * 8 + i % 8]);
        }
    }
    let mask = &input[48..56];
    let y = run_native(video_mask(-4), &[&input[..48], mask]);
    assert_eq!(&y[0][..48], &input[..48]);
    assert_eq!(y[0][48..], mask.repeat(3));
}

#[test]
fn dense_patch_views_keep_the_logical_output_shape() {
    let g = reference_patches();
    let p = plan(&g).unwrap();
    assert_eq!(p.output_shapes, [vec![1, 2, 3, 2, 2, 3]]);
    assert_eq!(p.outputs[0].shape(), [2, 3, 4, 3]);
    assert_eq!(p.inputs.keys().next().unwrap().shape(), [2, 3, 16, 6]);
    assert!(dense_video_shape(&[1, 2, 3, i32::MAX as usize, 2, 1]).is_none());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_video_patch_reference_views_preserve_flat_order() {
    let data: Vec<_> = (0..2 * 3 * 4 * 4 * 6).map(|i| i as f32).collect();
    assert_eq!(
        run_native(reference_patches(), &[&data]),
        run_native(video_patch_graph(2, false), &[&data])
    );
}

#[test]
fn video_patch_validates_edge_and_constant_padding() {
    for mode in ["edge", "constant"] {
        let mut g = padded_patch(mode, &VIDEO_PADS);
        build(&g).unwrap();
        let pad = g.nodes().values().find(|n| n.op_type == "Pad").unwrap();
        g.add_input(pad.inputs()[1].unwrap());
        assert!(build(&g).is_err());
    }
    for index in [0, 1, 2, 3, 4] {
        let mut pads = VIDEO_PADS;
        pads[index] += 1;
        assert!(build(&padded_patch("edge", &pads)).is_err());
    }
    assert!(build(&padded_patch("reflect", &VIDEO_PADS)).is_err());
    let mut cropped = VIDEO_PADS;
    cropped[4] = -1;
    cropped[9] = 4;
    assert!(build(&padded_patch("edge", &cropped)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_video_patch_pads_each_frame_and_clamps_time() {
    let data: Vec<_> = (0..2 * 3 * 2 * 3 * 3).map(|i| i as f32 + 1.).collect();
    for mode in ["edge", "constant"] {
        let mut expanded = Vec::new();
        for plane in data.chunks_exact(18) {
            for t in 0usize..4 {
                for h in 0usize..4 {
                    for w in 0usize..6 {
                        let inside = (1..=2).contains(&t) && h > 0 && (1..=3).contains(&w);
                        expanded.push(if inside || mode == "edge" {
                            plane[(t.clamp(1, 2) - 1) * 9 + h.saturating_sub(1) * 3 + w.clamp(1, 3)
                                - 1]
                        } else {
                            0.
                        });
                    }
                }
            }
        }
        let expected = run_native(video_patch_graph(2, false), &[&expanded]);
        let actual = run_native(padded_patch(mode, &VIDEO_PADS), &[&data]);
        assert_eq!(actual, expected, "{mode}");
    }
}

#[test]
fn video_patch_requires_complete_immutable_nonoverlapping_blocks() {
    for kt in [1, 2, 4] {
        for frames_first in [false, true] {
            let g = video_patch_graph(kt, frames_first);
            assert!(build(&g).is_ok());
        }
    }
    for (key, attr) in [
        ("strides", Attribute::Ints(vec![1, 2, 2])),
        ("pads", Attribute::Ints(vec![1; 6])),
        ("group", Attribute::Int(2)),
    ] {
        let mut g = video_patch_graph(2, false);
        let conv = g
            .nodes()
            .values()
            .find(|n| n.op_type == "Conv")
            .unwrap()
            .id();
        g.node_mut(conv).attributes_mut().insert(key.into(), attr);
        assert!(build(&g).is_err());
    }
    for slot in [0, 1] {
        let mut g = video_patch_graph(1, true);
        let view = g
            .nodes()
            .values()
            .find(|n| {
                n.op_type == "Reshape"
                    && g.value(n.outputs()[0].unwrap())
                        .tensor_shape()
                        .unwrap()
                        .len()
                        == 5
            })
            .unwrap();
        g.add_input(view.inputs()[slot].unwrap());
        assert!(build(&g).is_err());
    }
    let mut g = video_patch_graph(2, false);
    let conv = g.nodes().values().find(|n| n.op_type == "Conv").unwrap();
    let filter = conv.inputs()[1].unwrap();
    g.add_input(filter);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_video_patch_preserves_filter_and_frame_order() {
    let data: Vec<_> = (0..2 * 3 * 4 * 4 * 6).map(|i| i as f32).collect();
    for kt in [1, 2, 4] {
        for frames_first in [false, true] {
            let mut expected = Vec::new();
            for n in 0..2 {
                for c in 0..3 {
                    for t in 0..4 / kt {
                        let frame = t * kt + c % kt;
                        let plane = n * 12
                            + if frames_first {
                                frame * 3 + c
                            } else {
                                c * 4 + frame
                            };
                        for h in 0..2 {
                            for w in 0..3 {
                                let at = (plane * 4 + 2 * h + c / 2) * 6 + 2 * w + c % 2;
                                expected.push(data[at] + c as f32);
                            }
                        }
                    }
                }
            }
            let actual = run_native(video_patch_graph(kt, frames_first), &[&data]);
            assert_eq!(actual[0], expected, "kt={kt} frames_first={frames_first}");
        }
    }
}

#[test]
fn transposed_projection_rejects_an_unrepresentable_folded_batch() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [65536, 32768, 1, 1];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let w = weight(&mut g, DataType::Float32, &[1, 1], &[1f32]);
    let y = op(
        &mut g,
        "Gemm",
        &[x, w],
        &shape,
        &[("transA", Attribute::Int(1))],
    );
    g.add_output(y);
    for materialize in [false, true] {
        assert!(
            Normalization::default()
                .partition_plan(&g, &HashMap::new(), materialize)
                .is_err()
        );
    }
}
