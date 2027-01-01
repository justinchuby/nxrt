use super::*;

#[test]
fn batched_products_keep_the_head_split_before_transpose() {
    for (batch, rows) in [(1, 4), (2, 4), (2, 1)] {
        let (g, keys) = key_product(batch, rows, 9);
        let tr = producer(&g, keys, "Transpose").unwrap();
        assert_eq!(
            matches!(
                Region::detect(&Source::from(&g), tr).unwrap(),
                Some(Region::TransposeChannels(_))
            ),
            batch == 1
        );
        plan(&g).unwrap();
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_batched_key_products_preserve_heads_and_samples() {
    for (rows, width) in [(4, 9), (8, 8)] {
        let x = (0..2 * rows * 16)
            .map(|i| (i as f32 - 5.) / 16.)
            .collect::<Vec<_>>();
        let mut v = vec![0.; 4 * rows * width];
        for (bank, values) in v.chunks_mut(rows * width).enumerate() {
            for col in 0..width {
                values[((bank + col) % rows) * width + col] = 1.;
            }
        }
        let y = run_native(key_product(2, rows, width).0, &[&x, &v]);
        for (i, &actual) in y[0].iter().enumerate() {
            let bank = i / (8 * width);
            let row = (bank + i % width) % rows;
            let channel = (bank % 2) * 8 + i / width % 8;
            let expected = x[(bank / 2 * rows + row) * 16 + channel].max(0.);
            assert_eq!(actual, expected, "rows={rows}, index={i}");
        }
    }
}

#[test]
fn transpose_channels_keeps_shared_views_and_checks_permutation() {
    let mut g = projected_keys(32, 3, 8);
    let scale = producer(&g, g.outputs()[0], "Mul").unwrap();
    let t = input(scale, 0).unwrap();
    let tr = producer(&g, t, "Transpose").unwrap();
    let view = input(tr, 0).unwrap();
    assert!(matches!(
        Region::detect(&Source::from(&g), tr).unwrap(),
        Some(Region::TransposeChannels(_))
    ));
    g.add_output(view);
    build(&g).unwrap();
    g.node_mut(g.value(t).producer().unwrap())
        .attributes_mut()
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn projected_key_layout_matches_scalar_oracle_without_exposing_intermediates() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    for (rows, heads, width) in [(128, 4, 16), (4096, 8, 40)] {
        let c = heads * width;
        let g = projected_keys(rows, heads, width);
        let kernel = crate::AneExecutionProvider::default()
            .compile_fp32_with_fp16_compute(&g)
            .unwrap();
        let data = (0..rows * c)
            .map(|i| ((i * 53 + i / 17) % 239) as f32 / 128. - 1.)
            .collect::<Vec<_>>();
        let mut out = vec![0f32; data.len()];
        let src = [1, rows, c];
        let dst = [1, heads, width, rows];
        let xs = compute_contiguous_strides(&src).unwrap();
        let ys = compute_contiguous_strides(&dst).unwrap();
        let x = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &src,
            &xs,
            DeviceId::cpu(),
        );
        let y = TensorMut::new(
            DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &dst,
            &ys,
            DeviceId::cpu(),
        );
        kernel.execute(&[x], &mut [y]).unwrap();
        for (i, v) in out.into_iter().enumerate() {
            let expected = data[(i % rows) * c + c - 1 - i / rows] * 0.5;
            assert!(
                (v - expected).abs() < 1e-3,
                "element {i} got {v}, expected {expected}"
            );
        }
    }
}

#[test]
fn tile_only_private_last_axis_attention() {
    for (rows, axis, expose, tiled) in [
        (4096, -1, false, true),
        (4097, 3, false, true),
        (4096, -1, true, false),
        (4096, 2, false, false),
        (16, -1, false, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [q, k, v] = [[1, 8, rows, 40], [1, 8, 40, 4096], [1, 8, 4096, 64]].map(|shape| {
            let id = g.create_value(DataType::Float32, static_shape(shape));
            g.add_input(id);
            id
        });
        let shape = [1, 8, rows, 4096];
        let scores = op(&mut g, "MatMul", &[q, k], &shape, &[]);
        let p = op(
            &mut g,
            "Softmax",
            &[scores],
            &shape,
            &[("axis", Attribute::Int(axis))],
        );
        let y = op(&mut g, "MatMul", &[p, v], &[1, 8, rows, 64], &[]);
        g.add_output(y);
        if expose {
            g.add_output(p);
        }
        let r = Region::detect(&Source::from(&g), producer(&g, y, "MatMul").unwrap()).unwrap();
        assert_eq!(
            matches!(r,Some(Region::QueryTiles{inputs,tile}) if inputs==[q,k,v] && tile<rows && rows.div_ceil(tile)<=64),
            tiled
        );
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn cached_replicas_preserve_order_across_waves() {
    use crate::{AneProgramCache, Invocation};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    use std::{num::NonZeroUsize, sync::Arc};
    let mut cache = AneProgramCache::default();
    let graph = Arc::new(projected_keys(128, 4, 16));
    let primary = cache
        .prepare(&graph, NonZeroUsize::MIN)
        .unwrap()
        .primary_output_address();
    let shape = [1, 128, 64];
    let dst = [1, 4, 16, 128];
    let xs = compute_contiguous_strides(&shape).unwrap();
    let ys = compute_contiguous_strides(&dst).unwrap();
    for (count, spacing) in [(1, 0), (2, 0), (2, 250), (1, 0), (usize::MAX, 0)] {
        let count = NonZeroUsize::new(count).unwrap();
        let slots = cache.prepare(&graph, count).unwrap().concurrency();
        assert_eq!(slots, count.min(crate::engine_count().unwrap()).get());
        let program = cache.prepare(&graph.clone(), count).unwrap();
        assert_eq!(program.primary_output_address(), primary);
        let data = [2f32, 4., 6.].map(|x| vec![x; 8192]);
        let mut out = [(); 5].map(|_| vec![f32::NAN; 8192]);
        let inputs = [&data[0], &data[0], &data[1], &data[2], &data[0]].map(|x| {
            [TensorView::new(
                DevicePtr(x.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &xs,
                DeviceId::cpu(),
            )]
        });
        let mut outputs = out.each_mut().map(|y| {
            [TensorMut::new(
                DevicePtrMut(y.as_mut_ptr().cast()),
                DataType::Float32,
                &dst,
                &ys,
                DeviceId::cpu(),
            )]
        });
        let mut jobs = inputs
            .iter()
            .zip(&mut outputs)
            .map(|(inputs, outputs)| Invocation { inputs, outputs })
            .collect::<Vec<_>>();
        if spacing == 0 {
            // The first pair shares one view. The second pair needs private
            // surfaces and the final singleton must still use lane zero.
            assert_eq!(program.input_surface_count(), 1);
            program.execute(&mut jobs[..2]).unwrap();
            assert_eq!(program.input_surface_count(), 1);
            program.execute(&mut jobs[2..]).unwrap();
            assert_eq!(program.input_surface_count(), slots);
        } else {
            program
                .execute_staggered(&mut jobs, std::time::Duration::from_micros(spacing))
                .unwrap();
        }
        for (y, expected) in out.iter().zip([1., 1., 2., 3., 1.]) {
            assert!(y.iter().all(|&x| x == expected));
        }
        assert!(cache.prepare(&Arc::new(Graph::new()), count).is_err());
        assert_eq!(cache.prepare(&graph, count).unwrap().concurrency(), slots);
    }
    let replacement = Arc::new(projected_keys(128, 4, 16));
    cache.prepare(&replacement, NonZeroUsize::MIN).unwrap();
    assert_eq!(Arc::strong_count(&graph), 1);
    assert_eq!(Arc::strong_count(&replacement), 2);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn uneven_query_tiles_keep_full_softmax_reduction() {
    check_attention_tiles(1, 4097);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn head_tiles_preserve_independent_keys_and_values() {
    check_attention_tiles(2, 3072);
}

#[test]
fn fourier_scales_phase_after_frequency() {
    for reverse in [false, true] {
        let mut g = fourier_scales(false, Some(!reverse), 2, false, Some(reverse));
        let plan = build(&g).unwrap();
        let mut count = 0;
        for (_, binding) in plan.inputs.values() {
            let Some(Transform::Fourier(f)) = binding else {
                continue;
            };
            let mut dst = [0.; 6];
            f.write(0.43123, &mut dst);
            for (i, w) in [0.94537, 0.5002, -0.24433].into_iter().enumerate() {
                let (s, c) = (0.43123f32 * 1000. * w * std::f32::consts::TAU).sin_cos();
                assert!([(s, c), (c, s)].contains(&(dst[i], dst[i + 3])));
            }
            count += 1;
        }
        assert_eq!(count, 2);
        let sin = g.nodes().values().find(|n| n.op_type == "Sin").unwrap();
        let phase = sin.input_values().next().unwrap();
        let tau = g
            .node(g.value(phase).producer().unwrap())
            .input_values()
            .find(|&id| g.is_constant_initializer(id))
            .unwrap();
        g.add_input(tau);
        assert!(build(&g).unwrap().inputs.values().all(|(_, t)| t.is_none()));
    }
}

#[test]
fn borrowed_fourier_restores_both_coordinate_slots() {
    let mut g = fourier_rows(true, Some(false), 2, true);
    let [left, right, bank] = *g.inputs() else {
        panic!("expected two coordinates and a frequency bank")
    };
    g.set_initializer(
        bank,
        WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims: vec![1, 3],
        },
    );
    let data = [0.94537f32, 0.5002, -0.24433];
    let weights = HashMap::from([(bank, bytemuck::cast_slice(&data))]);
    for (inputs, expected) in [
        ([left, bank, right], (0, Some(2))),
        ([bank, right, left], (2, Some(1))),
    ] {
        g.set_inputs(inputs.to_vec());
        let plan = borrowed_plan(&g, &weights).unwrap();
        let bindings = plan
            .inputs
            .values()
            .filter_map(|(slot, t)| match t {
                Some(Transform::Fourier(f)) => Some((*slot, f.subtract)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(bindings, vec![expected; 2]);
    }
}

#[test]
fn batched_fourier_tracks_both_coordinate_inputs() {
    for delta in [false, true] {
        let g = fourier_rows(false, Some(false), 2, delta);
        let plan = build(&g).unwrap();
        let slots = plan
            .inputs
            .values()
            .filter_map(|(slot, t)| match t {
                Some(Transform::Fourier(f)) => Some((*slot, f.subtract)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(slots, vec![(0, delta.then_some(1)); 2]);
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_batched_fourier_recomputes_when_only_subtrahend_changes() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    let g = fourier_rows(false, Some(true), 2, true);
    let mut k = crate::AneExecutionProvider::default()
        .compile_fp32_with_fp16_compute(&g)
        .unwrap();
    k.set_constant_inputs(&[true, false]);
    let lhs = [0.43f32, 0.72];
    for rhs in [[0.43f32, 0.15], [0.19, 0.72]] {
        let inputs = [&lhs, &rhs].map(|x| {
            TensorView::new(
                DevicePtr(x.as_ptr().cast()),
                DataType::Float32,
                &[2],
                &[1],
                DeviceId::cpu(),
            )
        });
        let mut data = [[f32::NAN; 12]; 2];
        let mut outputs = data.each_mut().map(|x| {
            TensorMut::new(
                DevicePtrMut(x.as_mut_ptr().cast()),
                DataType::Float32,
                &[2, 6],
                &[6, 1],
                DeviceId::cpu(),
            )
        });
        k.execute(&inputs, &mut outputs).unwrap();
        for row in 0..2 {
            for (j, f) in [0.94537f32, 0.5002, -0.24433].into_iter().enumerate() {
                let (sin, cos) = ((lhs[row] - rhs[row]) * 1000. * f).sin_cos();
                for (out, expected) in data.iter().zip([[sin, cos], [cos, sin]]) {
                    for (half, x) in expected.into_iter().enumerate() {
                        assert!((out[row * 6 + half * 3 + j] + x).abs() < 0.002);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn replica_fourier_shares_only_matching_coordinate_pairs() {
    use crate::{AneProgramCache, Invocation};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    use std::{num::NonZeroUsize, sync::Arc};

    let graph = Arc::new(fourier_rows(false, Some(true), 2, true));
    let mut cache = AneProgramCache::default();
    let program = cache
        .prepare(&graph, NonZeroUsize::new(2).unwrap())
        .unwrap();
    let lhs = [0.43f32, 0.72];
    let rhs = [0.43f32, 0.19, 0.15, 0.72];
    // Same coordinate columns, then different offsets into the same allocation,
    // then shared again after the second lane has acquired private surfaces.
    for (offset, private) in [(0, false), (1, true), (0, true)] {
        let inputs = [0, offset].map(|i| {
            [
                TensorView::new(
                    DevicePtr(lhs.as_ptr().cast()),
                    DataType::Float32,
                    &[2],
                    &[1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(rhs.as_ptr().cast()),
                    DataType::Float32,
                    &[2],
                    &[2],
                    DeviceId::cpu(),
                )
                .with_byte_offset(i * 4),
            ]
        });
        let mut data = [[[f32::NAN; 12]; 2]; 2];
        let mut outputs = data.each_mut().map(|lane| {
            lane.each_mut().map(|x| {
                TensorMut::new(
                    DevicePtrMut(x.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[2, 6],
                    &[6, 1],
                    DeviceId::cpu(),
                )
            })
        });
        let mut jobs = inputs
            .iter()
            .zip(&mut outputs)
            .map(|(inputs, outputs)| Invocation { inputs, outputs })
            .collect::<Vec<_>>();
        program.execute(&mut jobs).unwrap();
        for (lane, i) in data.iter().zip([0, offset]) {
            for row in 0..2 {
                let (sin, cos) = ((lhs[row] - rhs[row * 2 + i]) * 1000. * 0.94537).sin_cos();
                assert!((lane[0][row * 6] + sin).abs() < 0.002);
                assert!((lane[1][row * 6] + cos).abs() < 0.002);
            }
        }
        let lanes = if private { program.concurrency() } else { 1 };
        assert_eq!(program.input_surface_count(), 2 * lanes);
    }
}

#[test]
fn fourier_cannot_skip_a_nonzero_test() {
    let mut g = fourier_pair(false);
    let coord = g.inputs()[0];
    let input = g.create_value(DataType::Int64, static_shape([1]));
    let mask = g.create_value(DataType::Bool, static_shape([1]));
    g.set_inputs(vec![input]);
    for (x, y, to) in [(input, mask, 9), (mask, coord, 1)] {
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
        cast.attributes.insert("to".into(), Attribute::Int(to));
        g.insert_node(cast);
    }
    let plan = build(&g).unwrap();
    assert!(plan.inputs.values().all(|(_, t)| t.is_none()));
}

#[test]
fn fourier_scaling_preserves_order_and_rejects_runtime_factors() {
    for reverse in [false, true] {
        let mut g = fourier_graph(false, Some(reverse));
        let plan = build(&g).unwrap();
        let mut count = 0;
        for (slot, f) in plan.inputs.values() {
            let Some(Transform::Fourier(f)) = f else {
                continue;
            };
            assert_eq!(*slot, 0);
            let mut dst = [0.; 6];
            f.write(0.43123, &mut dst);
            let (sin, cos) = (0.43123f32 * 1000. * 0.94537).sin_cos();
            assert!([(sin, cos), (cos, sin)].contains(&(dst[0], dst[3])));
            count += 1;
        }
        assert_eq!(count, 2);
        let scale = g
            .nodes()
            .values()
            .find(|n| n.op_type == "Mul" && n.input_values().any(|v| v == g.inputs()[0]))
            .unwrap()
            .input_values()
            .find(|&v| v != g.inputs()[0])
            .unwrap();
        g.add_input(scale);
        for node in g.nodes().values().filter(|n| n.op_type == "Concat") {
            assert!(
                Fourier::detect(
                    &Source::from(&g),
                    node,
                    node.output_values().next().unwrap()
                )
                .is_none()
            );
        }
    }
}
