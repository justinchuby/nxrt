use super::*;

#[test]
fn grouped_channel_layouts_are_admitted() {
    for shape in [&[2, 4, 8][..], &[2, 4, 2, 4], &[2, 4, 2, 2, 2]] {
        assert!(admits_source(&group_graph(DataType::Float32, shape, 0.25)));
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_group_affine_uses_centered_statistics_per_batch_and_group() -> anyhow::Result<()> {
    let gain = [1.3f32, -0.7, 2.5, 0.1];
    let bias = [-0.2, 0.5, 1.5, 0.8];
    let offsets = [8192., -8192., 4096., -4096.];
    let mut data = Vec::new();
    let mut expected = Vec::new();
    for (row, offset) in offsets.into_iter().enumerate() {
        let d = (row + 1) as f32;
        for (side, delta) in [-d, d].into_iter().enumerate() {
            let channel = row % 2 * 2 + side;
            data.extend([offset + delta; 8]);
            let normalized = delta * (d * d + 0.25).sqrt().recip();
            expected.extend([normalized * gain[channel] + bias[channel]; 8]);
        }
    }
    for shape in [&[2, 4, 8][..], &[2, 4, 2, 4], &[2, 4, 2, 2, 2]] {
        let actual = run_static_metal(
            &group_graph(DataType::Float32, shape, 0.25),
            &[&data, &gain, &bias],
        )?;
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - e).abs() < 2e-5, "{shape:?} index {i}: {a} vs {e}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_packed_group_retains_small_variance_at_large_offsets() -> anyhow::Result<()> {
    for (dtype, step) in [(DataType::Float16, 1.), (DataType::BFloat16, 8.)] {
        let bits = |v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(v).to_bits()
            } else {
                half::bf16::from_f32(v).to_bits()
            }
        };
        // One ULP above the common value in the first group. Raw moments
        // round away part or all of the variance, even in FP32.
        let width = 64;
        let graph = group_graph(dtype, &[1, 4, width / 2], 0.0625);
        let mut data = vec![bits(1024.); width * 2];
        data[0] = bits(1024. + step);
        let out = run_typed_metal(
            &graph,
            &[&data, &[bits(1.); 4], &[bits(0.); 4]],
            dtype,
            0xdead,
        )?;
        assert_eq!(out.len(), data.len());
        let delta = step / width as f32;
        let std = (delta * (step - delta) + 0.0625).sqrt();
        for (i, &value) in out.iter().enumerate() {
            let expected = if i == 0 {
                (step - delta) / std
            } else if i < width {
                -delta / std
            } else {
                0.
            };
            assert_eq!(value, bits(expected), "{dtype:?} at {i}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_bfloat_filter_preserves_float_activations() -> anyhow::Result<()> {
    for shape in [
        [1, 32, 8, 8],
        [1, 64, 4, 64],
        [1, 128, 3, 65],
        [2, 32, 5, 64],
        [4, 32, 3, 96],
    ] {
        check_bfloat_filter(shape, false)?;
        check_bfloat_filter(shape, true)?;
    }
    Ok(())
}

#[test]
fn filter_window_stays_inside_the_certified_backing() {
    assert_eq!(filter_window(&(6..38), 52), Some(4..52));
    assert_eq!(filter_window(&(2..18), 32), Some(0..32));
    for (range, size) in [
        (6..38, 51),
        (0..16, 32),
        (1..17, 32),
        (2..2, 32),
        (2..10, 32),
        (4..20, 34),
        (usize::MAX - 17..usize::MAX - 1, usize::MAX),
    ] {
        assert_eq!(filter_window(&range, size), None);
    }
}

#[test]
fn fusion_reuses_half_filter_and_bias_only_for_compatible_consumers() {
    use nxrt_ir::{Attribute, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let mut cast = |shape: nxrt_ir::Shape| {
        let raw = graph.create_value(DataType::Float16, shape.clone());
        let value = graph.create_value(DataType::Float32, shape);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(raw)], vec![value]);
        node.attributes.insert(
            "to".into(),
            Attribute::Int(DataType::Float32.to_onnx().into()),
        );
        graph.insert_node(node);
        (raw, value)
    };
    let (weight, w) = cast(static_shape([4, 4, 1, 1]));
    let (bias, b) = cast(static_shape([4]));
    let x = graph.create_value(DataType::Float32, static_shape([1, 4, 8, 8]));
    graph.set_inputs(vec![x, weight, bias]);
    let mut y = x;
    for _ in 0..2 {
        let next = graph.create_value(DataType::Float32, static_shape([1, 4, 8, 8]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Conv",
            vec![Some(y), Some(w), Some(b)],
            vec![next],
        ));
        y = next;
    }
    graph.set_outputs(vec![y]);
    assert!(private_half_filter(&graph, weight));
    assert!(!private_half_filter(&graph, bias));
    graph.add_output(weight);
    assert!(!private_half_filter(&graph, weight));
    graph.set_outputs(vec![y]);
    let sources = half_conv_weight_casts(&graph);
    assert_eq!(sources.get(&w), Some(&weight));
    assert_eq!(sources.get(&b), Some(&bias));

    // An unrelated consumer still needs the wide filter. Both convolutions
    // must then keep their FP32 bias too.
    let exposed = graph.create_value(DataType::Float32, static_shape([4, 4, 1, 1]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(w)],
        vec![exposed],
    ));
    graph.set_outputs(vec![y, exposed]);
    assert!(half_conv_weight_casts(&graph).is_empty());
    assert!(!private_half_filter(&graph, weight));
}

fn check_bfloat_filter(shape: [usize; 4], shifted: bool) -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, static_shape};
    let strides = nxrt_ir::compute_contiguous_strides(&shape)?;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let channels = shape[1];
    let filter = [channels, channels, 3, 3];
    let filter_strides = nxrt_ir::compute_contiguous_strides(&filter)?;
    let x = g.create_value(DataType::Float32, static_shape(shape));
    let raw = g.create_value(DataType::BFloat16, static_shape(filter));
    let w = g.create_value(DataType::Float32, static_shape(filter));
    let y = g.create_value(DataType::Float32, static_shape(shape));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(raw)], vec![w]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(DataType::Float32.to_onnx().into()),
    );
    g.insert_node(cast);
    let mut conv = Node::new(NodeId(1), "Conv", vec![Some(x), Some(w)], vec![y]);
    conv.attributes
        .insert("pads".into(), Attribute::Ints(vec![1; 4]));
    g.insert_node(conv);
    g.set_inputs(vec![x, raw]);
    g.set_outputs(vec![y]);
    assert_eq!(half_conv_weight_casts(&g).get(&w), Some(&raw));

    let path =
        std::env::var_os(crate::BACKEND_PATH).ok_or_else(|| anyhow::anyhow!("select Metal"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    // Reuse a profile compiled for a shifted mapping with plain host
    // bytes. Its fallback must initialize both ends of the padded port.
    let kernel: Box<dyn Kernel> = if shifted {
        let device = Device::open_device(backend.primitive_api.clone(), 0)?;
        let kernel = prepare_with_filters(
            device,
            &g,
            crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
            &[],
            None,
            &|slot| slot == 1,
        )?;
        assert!(kernel.staged_inputs[1]);
        Box::new(kernel)
    } else {
        prepare(backend.primitive_api.clone(), &g)?
    };
    // Identity filter. The increment disappears when rounded to BF16.
    let input = (0..shape.iter().product::<usize>())
        .map(|i| 1.0f32 + (i % 503) as f32 / 512.0)
        .collect::<Vec<_>>();
    let mut weights = vec![0u16; channels * channels * 9];
    for c in 0..channels {
        weights[(c * channels + c) * 9 + 4] = 0x3f80;
    }
    let mut out = vec![0f32; input.len()];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(input.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(weights.as_ptr().cast()),
                DataType::BFloat16,
                &filter,
                &filter_strides,
                DeviceId::cpu(),
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )],
    )?;
    for (actual, expected) in out.iter().zip(input) {
        assert_eq!(*actual, expected);
    }
    Ok(())
}

#[test]
fn gated_rms_provider_preserves_observable_views_and_checks_layout() {
    use nxrt_ir::static_shape;
    for flat in [true, false] {
        let (mut g, transposed) = grouped_gate_graph(flat);
        let x = g.inputs()[1];
        let scale = g.create_value(DataType::Float32, static_shape([8]));
        g.add_input(scale);
        let rms = g.create_value(DataType::Float32, static_shape([1, 1, 6, 8]));
        let mul = g.value(g.outputs()[0]).producer().unwrap();
        g.replace_input(mul, 1, Some(rms));
        g.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(scale)],
            vec![rms],
        ));
        let rewrite = |graph: &mut Graph| {
            FuseGatedRms.run(graph, &PassContext::new()).unwrap();
            graph.validate().unwrap();
        };
        let mut exposed = g.clone();
        exposed.add_output(rms);
        rewrite(&mut exposed);
        assert_eq!(exposed.num_nodes(), g.num_nodes());
        let mut shared = g.clone();
        shared.add_output(transposed);
        rewrite(&mut shared);
        assert!(shared.value(transposed).producer().is_some());
        assert!(shared.outputs().contains(&transposed));
        rewrite(&mut g);
        assert_eq!(g.num_nodes(), 1);
        let id = g.nodes().keys().next().unwrap();
        assert!(standalone_graph_op(&g, g.node(id)));
        let Some(fixed::Kernel::Gated(op)) = fixed::select(&g, g.node(id)) else {
            panic!("expected gated RMS")
        };
        for bad in [
            fixed::GatedNorm { groups: 3, ..op },
            fixed::GatedNorm { offset: -4, ..op },
            fixed::GatedNorm {
                epsilon: f32::NAN,
                ..op
            },
            fixed::GatedNorm {
                groups: i64::MAX,
                ..op
            },
        ] {
            assert!(bad.layout(&g).is_none());
        }
        g.value_mut(op.gate)
            .set_layout(nxrt_ir::TensorLayout::strided(vec![48, 48, 8, 16, 1]));
        assert!(!standalone_graph_op(&g, g.node(id)));
    }
}

/// The in-process session may select standalone kernels for these small
/// graphs. Test the compiler directly so a missing hit cannot pass.
#[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_spatial_source_ablation() -> anyhow::Result<()> {
    use crate::fusion::Rules;
    use nxrt_optimizer::ablation::Ablation;
    let path =
        std::env::var_os(crate::BACKEND_PATH).expect("select the native Drift Metal backend");
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    for (graph, rule) in [
        (
            doubled_graph(32, 12, DataType::Float32),
            Rules::DriftResizeConv,
        ),
        (
            filter_view_graph(true, 2, 3).0,
            Rules::DriftChannelsLastFilter,
        ),
        (
            filter_view_graph(false, 2, 3).0,
            Rules::DriftChannelsLastFilter,
        ),
        (
            group::activated(&[2, 4, 16, 32], 1.).0,
            Rules::DriftGroupSwish,
        ),
    ] {
        let data: Vec<Vec<f32>> = graph
            .inputs()
            .iter()
            .map(|&id| {
                let len = logical_shape(&graph, id).unwrap().iter().product::<usize>();
                (0..len).map(|i| ((i % 19) as f32 - 9.) / 16.).collect()
            })
            .collect();
        let feeds = data.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let run = |policy: Ablation, enabled: bool| -> anyhow::Result<_> {
            let mut api = backend.primitive_api.clone();
            let policy = policy.observed();
            api.ablation = policy.clone();
            let out = run_on_api(api, &graph, &feeds, DataType::Float32, f32::NAN)?;
            let counts = policy.snapshot().remove(&rule).unwrap_or_default();
            assert_eq!(
                (counts.changed, counts.skipped),
                (usize::from(enabled), usize::from(!enabled)),
                "{:?}",
                rule.key()
            );
            let plans = policy.partitions();
            assert_eq!(plans.len(), 1);
            Ok((out, plans))
        };
        let (on, a) = run(Ablation::default(), true)?;
        let (off, b) = run(Ablation::default().without_exact([rule.clone()]), false)?;
        assert_ne!(a, b, "{:?}", rule.key());
        assert_eq!(on.len(), off.len());
        for (i, (x, y)) in on.iter().zip(off).enumerate() {
            assert!(
                (x - y).abs() <= 1e-5,
                "{:?} output {i}: {x} vs {y}",
                rule.key()
            );
        }
    }
    Ok(())
}
