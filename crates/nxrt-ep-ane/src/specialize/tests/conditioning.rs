use super::*;

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_fourier_scales_singleton_before_frequency_multiply() {
    let outputs = run_native(fourier_graph(false, Some(false)), &[&[0.43]]);
    for (i, w) in [0.94537, 0.5002, -0.24433].into_iter().enumerate() {
        let (s, c) = (0.43f32 * 1000. * w).sin_cos();
        for (row, a, b) in [(&outputs[0], s, c), (&outputs[1], c, s)] {
            assert!((row[i] + a).abs() < 0.001 && (row[i + 3] + b).abs() < 0.001);
        }
    }
}

#[test]
fn fourier_features_require_immutable_frequencies() {
    for runtime in [false, true] {
        let plan = build(&fourier_pair(runtime)).unwrap();
        assert_eq!(
            plan.inputs.values().filter(|(_, f)| f.is_some()).count(),
            if runtime { 0 } else { 2 }
        );
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn fourier_features_preserve_phase_and_distinct_bindings() {
    use crate::{AneProgramCache, Invocation};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    use std::{num::NonZeroUsize, sync::Arc};
    let graph = Arc::new(fourier_pair(false));
    let mut cache = AneProgramCache::default();
    let program = cache
        .prepare(&graph, NonZeroUsize::new(2).unwrap())
        .unwrap();
    for x in [999.125f32, 0.0, -812.25] {
        let inputs = [TensorView::new(
            DevicePtr(std::ptr::from_ref(&x).cast()),
            DataType::Float32,
            &[1],
            &[1],
            DeviceId::cpu(),
        )];
        let mut data = [[[f32::NAN; 6]; 2]; 2];
        let mut outputs = data.each_mut().map(|lane| {
            lane.each_mut().map(|row| {
                TensorMut::new(
                    DevicePtrMut(row.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[1, 6],
                    &[6, 1],
                    DeviceId::cpu(),
                )
            })
        });
        let mut jobs = outputs.each_mut().map(|outputs| Invocation {
            inputs: &inputs,
            outputs,
        });
        program.execute(&mut jobs).unwrap();
        for lane in data {
            for (i, w) in [0.94537, 0.5002, -0.24433].into_iter().enumerate() {
                let (s, c) = (x * w).sin_cos();
                for (row, first, last) in [(lane[0], s, c), (lane[1], c, s)] {
                    assert!((row[i] + first).abs() < 0.001 && (row[i + 3] + last).abs() < 0.001);
                }
            }
        }
    }
}

#[test]
fn channels_last_filter_packs_once_without_mil_transpose() {
    let order: Vec<_> = lower::filter_indices([2, 2, 1, 3], false).collect();
    assert_eq!(order, [0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11]);
    for dtype in [DataType::Float16, DataType::Float32] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(dtype, static_shape([1, 2, 4, 5]));
        let data: Vec<_> = (0..12).map(|x| x as f32).collect();
        let raw = if dtype == DataType::Float16 {
            let half: Vec<_> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            weight(&mut g, dtype, &[2, 1, 3, 2], &half)
        } else {
            weight(&mut g, dtype, &[2, 1, 3, 2], &data)
        };
        let view = g.create_value(dtype, static_shape([2, 2, 1, 3]));
        let y = g.create_value(dtype, static_shape([1, 2, 4, 3]));
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        let mut t = Node::new(NodeId(0), "Transpose", vec![Some(raw)], vec![view]);
        t.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 3, 1, 2]));
        g.insert_node(t);
        g.insert_node(Node::new(
            NodeId(0),
            "Conv",
            vec![Some(x), Some(view)],
            vec![y],
        ));
        let compile = |g: &Graph| {
            if dtype == DataType::Float16 {
                lower::plan(g, true)
            } else {
                plan(g)
            }
        };
        if dtype == DataType::Float16 {
            lower::plan(&g, false).unwrap();
        }
        let p = compile(&g).unwrap();
        let program = p
            .graph
            .program(&p.outputs, &[ane::DataType::Float16])
            .unwrap();
        assert_eq!(program.feed_tensors().len(), 1);
        let mil = program.mil().unwrap();
        assert!(!mil.text.contains("transpose("), "{}", mil.text);
        assert!(mil.text.contains("conv("), "{}", mil.text);
        g.add_input(raw);
        assert!(compile(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn channels_last_filter_matches_ane_output() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let dtype = DataType::Float32;
    let src = [1, 4, 8, 10];
    let dst = [1, 8, 7, 8];
    let x = g.create_value(dtype, static_shape(src));
    let data: Vec<_> = (0..320).map(|i| ((i * 3 % 17) as f32 - 8.) / 8.).collect();
    let weights: Vec<_> = (0..192).map(|i| ((i * 7 % 13) as f32 - 6.) / 8.).collect();
    let raw = weight(&mut g, dtype, &[8, 2, 3, 4], &weights);
    let w = op(
        &mut g,
        "Transpose",
        &[raw],
        &[8, 4, 2, 3],
        &[("perm", Attribute::Ints(vec![0, 3, 1, 2]))],
    );
    let y = op(&mut g, "Conv", &[x, w], &dst, &[]);
    g.set_inputs(vec![x]);
    g.set_outputs(vec![y]);
    let kernel = crate::AneExecutionProvider::default()
        .compile_fp32_with_fp16_compute(&g)
        .unwrap();
    let mut out = vec![0f32; 448];
    let xs = compute_contiguous_strides(&src).unwrap();
    let ys = compute_contiguous_strides(&dst).unwrap();
    let x = TensorView::new(
        DevicePtr(data.as_ptr().cast()),
        dtype,
        &src,
        &xs,
        DeviceId::cpu(),
    );
    let y = TensorMut::new(
        DevicePtrMut(out.as_mut_ptr().cast()),
        dtype,
        &dst,
        &ys,
        DeviceId::cpu(),
    );
    kernel.execute(&[x], &mut [y]).unwrap();
    for o in 0..8 {
        for row in 0..7 {
            for col in 0..8 {
                let mut sum = 0.;
                for dy in 0..2 {
                    for dx in 0..3 {
                        for i in 0..4 {
                            sum += data[(i * 8 + row + dy) * 10 + col + dx]
                                * weights[((o * 2 + dy) * 3 + dx) * 4 + i];
                        }
                    }
                }
                assert_eq!(out[(o * 7 + row) * 8 + col], sum);
            }
        }
    }
}

#[test]
fn unbatched_spatial_shuffle_checks_the_removed_axis() {
    for axis in [0i64, -4, 1] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([3, 16, 24]));
        g.add_input(x);
        let batch = weight(&mut g, DataType::Int64, &[1], &[0i64]);
        let batched = op(&mut g, "Unsqueeze", &[x, batch], &[1, 3, 16, 24], &[]);
        let packed = op(
            &mut g,
            "SpaceToDepth",
            &[batched],
            &[1, 12, 8, 12],
            &[
                ("blocksize", Attribute::Int(2)),
                ("mode", Attribute::String(b"CRD".to_vec())),
            ],
        );
        let remove = weight(&mut g, DataType::Int64, &[1], &[axis]);
        let y = op(&mut g, "Squeeze", &[packed, remove], &[12, 8, 12], &[]);
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), axis != 1, "axis {axis}");
    }
}

#[test]
fn constant_upsampling_weights_stay_in_mil() {
    let order: Vec<_> = lower::filter_indices([2, 3, 1, 2], true).collect();
    assert_eq!(order, [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]);
    for case in [Temporal, Spatial, Width] {
        let mut g = upsample_graph(case);
        let p = plan(&g).unwrap();
        let program = p
            .graph
            .program(&p.outputs, &[ane::DataType::Float16])
            .unwrap();
        let mil = program.mil().unwrap();
        assert_eq!(program.feed_tensors().len(), 1);
        if case == Width {
            assert!(!mil.text.contains("conv_transpose("));
            assert!(mil.text.contains("conv("));
        } else {
            assert!(mil.text.contains("conv_transpose("));
            assert!(
                !mil.text
                    .replace("conv_transpose(", "")
                    .contains("transpose(")
            );
        }
        let weight = g.node(NodeId(0)).inputs()[1].unwrap();
        g.add_input(weight);
        assert!(plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_constant_upsampling_matches_scatter() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    for case in [Temporal, Spatial, Width] {
        let g = upsample_graph(case);
        let kernel = crate::AneExecutionProvider::default()
            .compile_fp32_with_fp16_compute(&g)
            .unwrap();
        let data: Vec<_> = (0..64).map(|i| ((i % 11) as f32 - 5.) / 8.).collect();
        let shape = dims(&g, g.outputs()[0]).unwrap();
        let mut out = vec![0f32; shape.iter().product()];
        let strides = compute_contiguous_strides(&shape).unwrap();
        let input = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &[1, 4, 16],
            &[64, 16, 1],
            DeviceId::cpu(),
        );
        let output = TensorMut::new(
            DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        kernel.execute(&[input], &mut [output]).unwrap();
        let mut expected = vec![0.125f32; out.len()];
        for c in 0..4 {
            for i in 0..16 {
                for o in 0..8 {
                    for k in 0..if case == Width { 24 } else { 4 } {
                        let (dst, w) = if case == Temporal {
                            let j = i * 2 + k;
                            if !(1..=32).contains(&j) {
                                continue;
                            }
                            (o * 32 + j - 1, (c * 8 + o) * 4 + k)
                        } else if case == Width {
                            let y = i / 4 + k / 8;
                            let x = i % 4 * 4 + k % 8;
                            if !(1..=4).contains(&y) || !(2..18).contains(&x) {
                                continue;
                            }
                            (o * 64 + (y - 1) * 16 + x - 2, (o * 24 + k) * 4 + c)
                        } else {
                            (
                                o * 64 + ((i / 4) * 2 + k / 2) * 8 + (i % 4) * 2 + k % 2,
                                (o * 4 + k) * 4 + c,
                            )
                        };
                        expected[dst] += data[c * 16 + i] * ((w % 13) as f32 - 6.) / 8.;
                    }
                }
            }
        }
        for (i, (x, y)) in out.iter().zip(expected).enumerate() {
            assert_eq!(*x, y, "{case:?} at {i}");
        }
    }
}

#[test]
fn wide_transpose_accumulates_ragged_channel_tiles() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let x = g.create_value(f, static_shape([1, 1025, 2, 2]));
    g.add_input(x);
    let w = weight(&mut g, f, &[1025, 2, 4, 4], &vec![0.125f32; 1025 * 32]);
    let bias = weight(&mut g, f, &[2], &[1f32, 2.]);
    let y = op(
        &mut g,
        "ConvTranspose",
        &[x, w, bias],
        &[1, 2, 6, 6],
        &[("strides", Attribute::Ints(vec![2, 2]))],
    );
    g.add_output(y);
    let p = plan(&g).unwrap();
    let program = p
        .graph
        .program(&p.outputs, &[ane::DataType::Float16])
        .unwrap();
    let mil = program.mil().unwrap();
    assert_eq!(mil.text.matches("conv_transpose(").count(), 3);
    assert_eq!(mil.text.matches("bias =").count(), 1);
    g.add_input(bias);
    assert!(plan(&g).is_err());
}

#[test]
fn spatial_pad_and_static_split_validate_attributes() {
    for (top, count, valid) in [(1, 2, true), (-1, 2, false), (1, 3, false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let f = DataType::Float32;
        let x = g.create_value(f, static_shape([1, 4, 8, 8]));
        g.add_input(x);
        let pads = weight(
            &mut g,
            DataType::Int64,
            &[8],
            &[0i64, 0, top, 2, 0, 0, 3, 4],
        );
        let value = weight(&mut g, f, &[], &[0.25f32]);
        let shape = [1, 4, (11 + top) as usize, 14];
        let y = op(&mut g, "Pad", &[x, pads, value], &shape, &[]);
        let outputs = [0, 1].map(|_| g.create_value(f, static_shape([1, 2, shape[2], 14])));
        let mut split = Node::new(NodeId(0), "Split", vec![Some(y)], outputs.to_vec());
        split.attributes.insert("axis".into(), Attribute::Int(1));
        split
            .attributes
            .insert("num_outputs".into(), Attribute::Int(count));
        g.insert_node(split);
        for v in outputs {
            g.add_output(v);
        }
        assert_eq!(plan(&g).is_ok(), valid);
    }
}

#[test]
fn half_temporal_filters_stay_constant_and_reject_unsafe_strides() {
    for stride in [2, 4] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let f = DataType::Float16;
        let x = g.create_value(f, static_shape([1, 2, 4]));
        g.add_input(x);
        let w = weight(&mut g, f, &[2, 4, 4], &[f16::ONE.to_bits(); 32]);
        let y = g.create_value(f, static_shape([1, 4, 3 * stride + 4]));
        let mut n = Node::new(NodeId(0), "ConvTranspose", vec![Some(x), Some(w)], vec![y]);
        n.attributes
            .insert("strides".into(), Attribute::Ints(vec![stride as i64]));
        g.insert_node(n);
        g.add_output(y);
        for materialize in [false, true] {
            assert_eq!(lower::plan(&g, materialize).is_ok(), stride == 2);
        }
    }
}

#[test]
fn cropped_bands_match_direct_frame_scatter() {
    for (frames, kernel, hop) in [
        (1, 11, 4),
        (7, 13, 5),
        (5, 3, 6),
        (11, 32, 8),
        (12, 4096, 480),
    ] {
        let mut full = vec![0; (frames - 1) * hop + kernel];
        for i in 0..frames {
            for j in 0..kernel {
                full[i * hop + j] += 1 + i * kernel + j;
            }
        }
        for start in [0, 1, hop - 1, hop, kernel / 2] {
            let rows = (full.len() - start) / hop;
            if rows == 0 {
                continue;
            }
            let mut actual = vec![0; rows * hop];
            for band in vision::bands(frames, kernel, hop, start, rows).unwrap() {
                let [src, col] = band.origin;
                let [count, width] = band.size;
                let [top, bottom, left, right] = band.padding;
                assert_eq!((top + bottom + count, left + right + width), (rows, hop));
                for i in 0..count {
                    for j in 0..width {
                        actual[(i + top) * hop + j + left] += 1 + (src + i) * kernel + col + j;
                    }
                }
            }
            assert_eq!(actual, full[start..start + rows * hop]);
        }
    }
}

#[test]
fn time_tiles_require_a_safe_consumer_and_static_crop() {
    let mut g = cropped_wave();
    let p = plan(&g).unwrap();
    assert_eq!(p.outputs[0].shape(), [1, 1, 16, 4]);
    let crop = g.node(NodeId(2)).inputs()[0].unwrap();
    let axis = weight(&mut g, DataType::Int64, &[1], &[2i64]);
    let invalid = op(&mut g, "ReduceSum", &[crop, axis], &[1, 1, 1], &[]);
    g.set_outputs(vec![invalid]);
    assert!(plan(&g).is_err());
    let mut g = cropped_wave();
    let start = g.node(NodeId(1)).inputs()[1].unwrap();
    g.add_input(start);
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_overlap_add_preserves_logical_output() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    let g = cropped_wave();
    let k = crate::AneExecutionProvider::default()
        .compile_fp32_with_fp16_compute(&g)
        .unwrap();
    let data: Vec<_> = (0..32).map(|i| ((i % 9) as f32 - 4.) / 8.).collect();
    let mut actual = [0f32; 64];
    let input = TensorView::new(
        DevicePtr(data.as_ptr().cast()),
        DataType::Float32,
        &[1, 2, 16],
        &[32, 16, 1],
        DeviceId::cpu(),
    );
    let output = TensorMut::new(
        DevicePtrMut(actual.as_mut_ptr().cast()),
        DataType::Float32,
        &[1, 1, 64],
        &[64, 64, 1],
        DeviceId::cpu(),
    );
    k.execute(&[input], &mut [output]).unwrap();
    let mut expected = [0.125f32; 73];
    for c in 0..2 {
        for i in 0..16 {
            for j in 0..13 {
                expected[i * 4 + j] += data[c * 16 + i] * (((c * 13 + j) % 7) as f32 - 3.) / 8.;
            }
        }
    }
    assert_eq!(actual, expected[6..70]);
}
