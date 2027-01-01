use super::*;

#[test]
fn packed_nearest_checks_dtype_and_shape_controls() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = packed_nearest_graph(dtype);
        assert!(admits_source(&g));
        let resize = g.value(g.outputs()[0]).producer().unwrap();
        g.node_mut(resize)
            .attributes_mut()
            .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![2]));
        assert!(!admits_source(&g));
    }
    assert!(!admits_source(&packed_nearest_graph(DataType::Int32)));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_packed_nearest_preserves_bits_across_rows() -> anyhow::Result<()> {
    let data = [
        0x8000u16, 0, 1, 0x7c01, 0x7fc2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let out = run_typed_metal(&packed_nearest_graph(dtype), &[&data], dtype, 0xdead)?;
        assert_eq!(
            out,
            data.into_iter().flat_map(|v| [v; 3]).collect::<Vec<_>>()
        );
    }
    Ok(())
}

pub(in super::super) fn group_graph(dtype: DataType, shape: &[usize], eps: f32) -> Graph {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, y] =
        std::array::from_fn(|_| g.create_value(dtype, static_shape(shape.iter().copied())));
    let [scale, bias] = std::array::from_fn(|_| g.create_value(dtype, static_shape([4])));
    let mut norm = Node::new(
        NodeId(0),
        "GroupNormalization",
        vec![Some(x), Some(scale), Some(bias)],
        vec![y],
    );
    norm.attributes
        .insert("num_groups".into(), Attribute::Int(2));
    norm.attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    g.insert_node(norm);
    g.set_inputs(vec![x, scale, bias]);
    g.set_outputs(vec![y]);
    g
}

pub(super) fn doubled_graph(channels: usize, width: usize, dtype: DataType) -> Graph {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, up, w, y] = [
        [2, channels, 3, width],
        [2, channels, 6, 2 * width],
        [32, channels, 3, 3],
        [2, 32, 6, 2 * width],
    ]
    .map(|shape| g.create_value(dtype, static_shape(shape)));
    let scales = g.create_value(DataType::Float32, static_shape([2]));
    g.set_initializer(
        scales,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [2f32; 2].into_iter().flat_map(f32::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let mut resize = Node::new(
        NodeId(0),
        "Resize",
        vec![Some(x), None, Some(scales)],
        vec![up],
    );
    resize
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![-1, 2]));
    for (k, v) in [
        ("coordinate_transformation_mode", "asymmetric"),
        ("nearest_mode", "floor"),
    ] {
        resize
            .attributes
            .insert(k.into(), Attribute::String(v.into()));
    }
    g.insert_node(resize);
    let mut conv = Node::new(NodeId(1), "Conv", vec![Some(up), Some(w)], vec![y]);
    conv.attributes
        .insert("pads".into(), Attribute::Ints(vec![1; 4]));
    g.insert_node(conv);
    g.set_inputs(vec![x, w]);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn doubled_resize_requires_private_exact_sampling() {
    let matched = |g: &Graph| {
        let n = g.node(NodeId(0));
        doubled_conv(g, n, n.outputs()[0].unwrap())
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for channels in [12, 32] {
            let source = doubled_graph(channels, 12, dtype);
            let conv = source.node(matched(&source).unwrap());
            let mut call =
                fixed::spatial::Spatial::conv(&source, conv, None, Some(source.inputs()[0]));
            assert_eq!(fixed::select(&source, &call).is_some(), channels == 32);
            call.attributes
                .insert("pads".into(), nxrt_ir::Attribute::Ints(vec![0; 4]));
            assert!(fixed::select(&source, &call).is_none());
        }
    }
    let mut g = doubled_graph(32, 12, DataType::Float32);
    assert_eq!(matched(&g), Some(NodeId(1)));
    assert!(matched(&doubled_graph(32, 11, DataType::Float32)).is_none());
    for (key, val) in [
        ("mode", "linear"),
        ("coordinate_transformation_mode", "half_pixel"),
        ("nearest_mode", "ceil"),
    ] {
        let mut other = g.clone();
        other
            .node_mut(NodeId(0))
            .attributes_mut()
            .insert(key.into(), nxrt_ir::Attribute::String(val.into()));
        assert!(matched(&other).is_none());
    }
    let up = g.node(NodeId(0)).outputs()[0].unwrap();
    let mut shared = g.clone();
    let side = shared.create_value(DataType::Float32, nxrt_ir::static_shape([2, 32, 6, 24]));
    shared.insert_node(Node::new(NodeId(2), "Neg", vec![Some(up)], vec![side]));
    shared.add_output(side);
    assert!(matched(&shared).is_none());
    let mut scaled = g.clone();
    let scales = scaled.node(NodeId(0)).inputs()[2].unwrap();
    scaled.set_initializer(
        scales,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [2.01f32, 2.]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    assert!(matched(&scaled).is_none());
    g.add_output(up);
    assert!(matched(&g).is_none());
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_doubled_resize_checks_halos_and_fallback() -> anyhow::Result<()> {
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let device = {
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        Device::open_device(backend.primitive_api.clone(), 0)?
    };
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    {
        // A serialized call retains the logical FP32 filter and its Cast.
        // Replay must bind the raw half port without rediscovering the region.
        let mut mixed = doubled_graph(32, 12, DataType::Float32);
        let x = mixed.inputs()[0];
        let w = mixed.inputs()[1];
        let raw = mixed.create_value(DataType::BFloat16, nxrt_ir::static_shape([32, 32, 3, 3]));
        mixed.set_inputs(vec![x, raw]);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(raw)], vec![w]);
        cast.attributes.insert(
            "to".into(),
            nxrt_ir::Attribute::Int(DataType::Float32.to_onnx().into()),
        );
        mixed.insert_node(cast);
        let activations = (0..2 * 32 * 3 * 12)
            .flat_map(|i| ((i % 7) as f32 / 8.).to_le_bytes())
            .collect::<Vec<_>>();
        let weights = (0..32 * 32 * 9)
            .flat_map(|i| {
                half::bf16::from_f32(((i % 5) as f32 - 2.) / 16.)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect::<Vec<_>>();
        crate::drift::graph::replay::planned_with_inputs(
            mixed,
            "ResizeConv",
            &[&activations, &weights],
        )?;
    }
    // Every tap, partial tiles, multiple batches, and a filter that
    // cannot take the direct path. Preserve low FP32 bits and skip
    // padded Inf products in the border repair.
    for (channels, dtype) in [
        (32, DataType::Float32),
        (12, DataType::Float32),
        (32, DataType::Float16),
        (32, DataType::BFloat16),
        (12, DataType::Float16),
    ] {
        let g = doubled_graph(channels, 12, dtype);
        #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
        let g = {
            let mut info = device.info()?;
            let program = plan::discover(&g, &info, true, &[], device.api())?;
            let planned = program.program.graph();
            let calls = |graph: &Graph| {
                graph
                    .nodes()
                    .values()
                    .filter(|n| n.op_type == "ResizeConv")
                    .count()
            };
            assert_eq!(calls(planned), usize::from(channels == 32));
            info.max_workgroup_bytes = 0;
            assert_eq!(
                calls(
                    plan::discover(&g, &info, true, &[], device.api())?
                        .program
                        .graph()
                ),
                0
            );
            if channels != 32 {
                assert_eq!(planned.num_nodes(), 2);
                g
            } else if dtype == DataType::Float32 {
                crate::drift::graph::replay::planned(g, "ResizeConv")?
            } else {
                let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(planned))?;
                drop(program);
                drop(g);
                let reloaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
                assert!(plan::lowered(&reloaded, true)?.is_some());
                assert!(dense_filter_port(&reloaded, reloaded.inputs()[1]).is_none());
                reloaded
            }
        };
        let gain = if dtype == DataType::Float32 {
            1. + 1. / 8192.
        } else {
            1.
        };
        let x = (0..2 * channels * 36)
            .map(|i| ((i % 71) + 1) as f32)
            .collect::<Vec<_>>();
        let mut w = vec![0.; 32 * channels * 9];
        for c in 0..32 {
            w[(c * channels + c % channels) * 9 + c % 9] =
                if c == 0 { f32::INFINITY } else { gain };
        }
        let result = if dtype == DataType::Float32 {
            run_static_metal(&g, &[&x, &w])?
        } else {
            let bits = |&v: &f32| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    half::bf16::from_f32(v).to_bits()
                }
            };
            let packed = [
                x.iter().map(bits).collect::<Vec<_>>(),
                w.iter().map(bits).collect::<Vec<_>>(),
            ];
            run_typed_metal(&g, &[&packed[0], &packed[1]], dtype, 0xdead)?
                .into_iter()
                .map(|v| {
                    if dtype == DataType::Float16 {
                        half::f16::from_bits(v).to_f32()
                    } else {
                        half::bf16::from_bits(v).to_f32()
                    }
                })
                .collect()
        };
        assert_eq!(result.len(), 2 * 32 * 6 * 24);
        for (i, actual) in result.into_iter().enumerate() {
            let b = i / (32 * 6 * 24);
            let c = i / (6 * 24) % 32;
            let row = (i / 24 % 6 + c % 9 / 3).wrapping_sub(1);
            let col = (i % 24 + c % 3).wrapping_sub(1);
            let base = (b * channels + c % channels) * 36;
            let expected = if row >= 6 || col >= 24 {
                0.
            } else if c == 0 {
                f32::INFINITY
            } else {
                x[base + row / 2 * 12 + col / 2] * gain
            };
            assert_eq!(actual, expected, "channels={channels}, index={i}");
        }
    }
    Ok(())
}

fn grouped_resize_graph(input: &[usize], output: &[usize]) -> Graph {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut g = group_graph(DataType::Float32, input, 1e-5);
    let y = g.outputs()[0];
    let z = g.create_value(DataType::Float32, static_shape(input.iter().copied()));
    let out = g.create_value(DataType::Float32, static_shape(output.iter().copied()));
    let sizes = g.create_value(DataType::Int64, static_shape([2]));
    g.set_initializer(
        sizes,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [9i64, 2].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    g.insert_node(Node::new(NodeId(1), "Tanh", vec![Some(y)], vec![z]));
    let mut resize = Node::new(
        NodeId(2),
        "Resize",
        vec![Some(z), None, None, Some(sizes)],
        vec![out],
    );
    resize.attributes.insert(
        "axes".into(),
        Attribute::Ints(vec![-1, input.len() as i64 - 2]),
    );
    g.insert_node(resize);
    g.set_outputs(vec![out]);
    g
}

fn bilinear_graph(dtype: DataType, coord: &str) -> Graph {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(dtype, static_shape([2, 2, 2, 3]));
    let y = g.create_value(dtype, static_shape([2, 2, 3, 5]));
    let sizes = g.create_value(DataType::Int64, static_shape([2]));
    g.set_initializer(
        sizes,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [5i64, 3].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let mut node = Node::new(
        NodeId(0),
        "Resize",
        vec![Some(x), None, None, Some(sizes)],
        vec![y],
    );
    node.attributes
        .insert("axes".into(), Attribute::Ints(vec![-1, 2]));
    for (key, val) in [
        ("mode", "linear"),
        ("coordinate_transformation_mode", coord),
    ] {
        node.attributes
            .insert(key.into(), Attribute::String(val.into()));
    }
    g.insert_node(node);
    g.add_input(x);
    g.add_output(y);
    g
}

#[test]
fn linear_resize_graph_requires_supported_sampling() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let mut g = bilinear_graph(dtype, "align_corners");
        let mut leading = bilinear_graph(dtype, "align_corners");
        leading
            .node_mut(NodeId(0))
            .attributes_mut()
            .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![1, 2]));
        assert!(!admits_source(&leading));
        assert!(admits_source(&g));
        g.node_mut(NodeId(0))
            .attributes_mut()
            .insert("antialias".into(), nxrt_ir::Attribute::Int(1));
        assert!(!admits_source(&g));
        assert!(!admits_source(&bilinear_graph(dtype, "tf_crop_and_resize")));
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_linear_resize_graph_interpolates_both_axes() -> anyhow::Result<()> {
    let input = (0..24).map(|i| i as f32).collect::<Vec<_>>();
    let expected = (0..60)
        .map(|i| ((i / 15) * 6) as f32 + (i / 5 % 3) as f32 * 1.5 + (i % 5) as f32 * 0.5)
        .collect::<Vec<_>>();
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let g = bilinear_graph(dtype, "align_corners");
        if dtype == DataType::Float32 {
            assert_eq!(run_static_metal(&g, &[&input])?, expected);
        } else {
            let pack = |values: &[f32]| {
                values
                    .iter()
                    .map(|&x| {
                        if dtype == DataType::Float16 {
                            half::f16::from_f32(x).to_bits()
                        } else {
                            half::bf16::from_f32(x).to_bits()
                        }
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                run_typed_metal(&g, &[&pack(&input)], dtype, 0xdead)?,
                pack(&expected)
            );
        }
    }
    let out = run_static_metal(&bilinear_graph(DataType::Float32, "half_pixel"), &[&input])?;
    for (i, &v) in out.iter().enumerate() {
        let col = ((i % 5) as f32 * 0.6 - 0.2).clamp(0., 2.);
        assert!((v - (i / 15 * 6) as f32 - (i / 5 % 3) as f32 * 1.5 - col).abs() < 4e-6);
    }
    Ok(())
}

#[test]
fn grouped_resize_checks_precision_and_axis_order() {
    use nxrt_ir::Attribute;
    let mut g = grouped_resize_graph(&[2, 4, 1, 3], &[2, 4, 2, 9]);
    assert!(admits_source(&grouped_resize_graph(
        &[2, 4, 1, 1, 3],
        &[2, 4, 1, 2, 9]
    )));
    assert!(!admits_source(&grouped_resize_graph(
        &[2, 4, 2, 1, 3],
        &[2, 4, 2, 2, 9]
    )));
    assert!(!admits_source(&grouped_resize_graph(
        &[1, 4, 2, 1, 3],
        &[1, 4, 1, 2, 9]
    )));
    assert!(admits_source(&g));
    let resize = g.value(g.outputs()[0]).producer().unwrap();
    assert_eq!(resize_axes(g.node(resize), 29, 4), Some(vec![3, 2]));
    assert_eq!(resize_axes(g.node(resize), 17, 4), None);
    g.node_mut(resize)
        .attributes_mut()
        .insert("axes".into(), Attribute::Ints(vec![2, -2]));
    assert!(!admits_source(&g));
    let mut g = grouped_resize_graph(&[2, 4, 1, 3], &[2, 4, 2, 9]);
    let norm = g
        .nodes()
        .values()
        .find(|n| n.op_type == "GroupNormalization")
        .unwrap()
        .id();
    for (key, value) in [("stash_type", 10), ("num_groups", 3)] {
        g.node_mut(norm)
            .attributes_mut()
            .insert(key.into(), Attribute::Int(value));
        assert!(!admits_source(&g));
        g.node_mut(norm).attributes_mut().remove(key);
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_grouped_resize_preserves_batches_and_affine_channels() -> anyhow::Result<()> {
    let data = (0..24).map(|i| i as f32 - 12.).collect::<Vec<_>>();
    let gain = [1., -0.5, 2., 0.25];
    let bias = [0., 1., -1., 0.25];
    let out = run_static_metal(
        &grouped_resize_graph(&[2, 4, 1, 3], &[2, 4, 2, 9]),
        &[&data, &gain, &bias],
    )?;
    let clip = run_static_metal(
        &grouped_resize_graph(&[2, 4, 1, 1, 3], &[2, 4, 1, 2, 9]),
        &[&data, &gain, &bias],
    )?;
    assert_eq!(clip, out);
    assert_eq!(out.len(), 144);
    for (i, &actual) in out.iter().enumerate() {
        let channel = i / 18 % 4;
        let col = (i % 9) / 3 + 3 * (channel % 2);
        let normalized = (col as f32 - 2.5) / (35f32 / 12. + 1e-5).sqrt();
        let expected = (normalized * gain[channel] + bias[channel]).tanh();
        assert!(
            (actual - expected).abs() < 2e-5,
            "{i}: {actual} vs {expected}"
        );
    }
    Ok(())
}
