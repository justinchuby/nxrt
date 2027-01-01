use super::*;

#[test]
fn frame_projection_checks_every_index_and_never_rewrites_the_source() {
    let (mut g, ids) = frames(&[0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7]);
    let plan = build(&g).unwrap();
    assert_eq!(plan.outputs[0].shape(), [1, 3, 2]);
    assert_eq!(g.num_nodes(), 6);
    assert_eq!(
        plan.graph
            .program(&plan.outputs, &[Float32])
            .unwrap()
            .feed_tensors()
            .len(),
        1
    );
    g.add_input(ids);
    assert!(
        build(&g)
            .err()
            .unwrap()
            .to_string()
            .contains("INT64 feed reaches Gather input 1")
    );
    let (g, _) = frames(&[0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 5, 7]);
    assert!(build(&g).err().unwrap().to_string().contains("consecutive"));
}

#[test]
fn grouped_projection_checks_axes_and_retains_other_consumers() {
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 3, 8]));
    g.add_input(x);
    let w = weight(&mut g, DataType::Float32, &[8, 12], &[0.25f32; 96]);
    let y = op(&mut g, "MatMul", &[x, w], &[1, 2, 3, 12], &[]);
    let dims = weight(&mut g, DataType::Int64, &[5], &[1i64, 2, 3, 4, 3]);
    let r = op(&mut g, "Reshape", &[y, dims], &[1, 2, 3, 4, 3], &[]);
    let axes = weight(&mut g, DataType::Int64, &[2], &[1i64, 2]);
    let z = op(
        &mut g,
        "ReduceMax",
        &[r, axes],
        &[1, 4, 3],
        &[("keepdims", Attribute::Int(0))],
    );
    g.add_output(z);
    g.add_output(y);
    let plan = build(&g).unwrap();
    assert_eq!(plan.outputs[0].shape(), [1, 4, 3]);
    assert_eq!(plan.outputs[1].shape(), [1, 2, 3, 12]);
    g.add_input(w);
    assert!(build(&g).err().unwrap().to_string().contains("immutable"));
}

#[test]
fn one_sided_spectrum_requires_an_identity_frame_bank() {
    let plan = build(&spectrum(true)).unwrap();
    assert_eq!(plan.outputs[0].shape(), [1, 4, 3]);
    assert_eq!(
        plan.graph
            .program(&plan.outputs, &[Float32])
            .unwrap()
            .feed_tensors()
            .len(),
        1
    );
    assert!(
        build(&spectrum(false))
            .err()
            .unwrap()
            .to_string()
            .contains("identity frames")
    );
}

#[test]
fn spatial_inference_uses_one_runtime_feed_and_rejects_overrides() {
    let mut g = Graph::new();
    g.set_opset_import("", 8);
    let x = g.create_value(DataType::Float32, static_shape([1, 16, 8, 8]));
    g.add_input(x);
    let scale = weight(&mut g, DataType::Float32, &[16], &[1f32; 16]);
    let offset = weight(&mut g, DataType::Float32, &[16], &[0f32; 16]);
    let y = op(
        &mut g,
        "BatchNormalization",
        &[x, scale, offset, offset, scale],
        &[1, 16, 8, 8],
        &[("spatial", Attribute::Int(1))],
    );
    let y = op(
        &mut g,
        "MaxPool",
        &[y],
        &[1, 16, 4, 4],
        &[
            ("kernel_shape", Attribute::Ints(vec![3, 3])),
            ("strides", Attribute::Ints(vec![2, 2])),
            ("pads", Attribute::Ints(vec![1, 1, 1, 1])),
        ],
    );
    let y = op(
        &mut g,
        "Dropout",
        &[y],
        &[1, 16, 4, 4],
        &[("ratio", Attribute::Float(0.5))],
    );
    let y = op(&mut g, "GlobalAveragePool", &[y], &[1, 16, 1, 1], &[]);
    let y = op(&mut g, "Flatten", &[y], &[1, 16], &[]);
    let w = weight(&mut g, DataType::Float32, &[16, 16], &[1f32; 256]);
    let y = op(
        &mut g,
        "Gemm",
        &[y, w, offset],
        &[1, 16],
        &[("transB", Attribute::Int(1))],
    );
    g.add_output(y);
    let plan = build(&g).unwrap();
    assert_eq!(plan.outputs[0].shape(), [1, 16]);
    assert_eq!(
        plan.graph
            .program(&plan.outputs, &[Float32])
            .unwrap()
            .feed_tensors()
            .len(),
        1
    );
    g.node_mut(NodeId(0))
        .attributes_mut()
        .insert("spatial".into(), Attribute::Int(0));
    assert!(build(&g).is_err());
    g.node_mut(NodeId(0))
        .attributes_mut()
        .insert("spatial".into(), Attribute::Int(1));
    g.add_input(scale);
    assert!(build(&g).err().unwrap().to_string().contains("immutable"));
}

#[test]
fn dropout_checks_the_effective_revision() {
    let mut g = Graph::new();
    let x = g.create_value(DataType::Float32, static_shape([1, 16]));
    g.add_input(x);
    let y = op(&mut g, "Dropout", &[x], &[1, 16], &[]);
    g.add_output(y);
    g.set_opset_import("", 6);
    assert!(build(&g).is_err());
    g.set_opset_import("", 29);
    assert!(build(&g).is_ok());
}

#[test]
fn upgraded_dropout_checks_ratio_and_excludes_training() {
    for (ratio, training, ok) in [
        (0.5f32, false, true),
        (1., false, false),
        (0.2, true, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 16]));
        g.add_input(x);
        let r = weight(&mut g, DataType::Float32, &[], &[ratio]);
        let mut args = vec![x, r];
        if training {
            args.push(weight(&mut g, DataType::Bool, &[], &[1u8]));
        }
        let y = op(&mut g, "Dropout", &args, &[1, 16], &[]);
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), ok);
        g.add_input(r);
        assert!(build(&g).is_err());
    }
}

#[test]
fn mobile_channel_gate_keeps_spatial_axes_and_checks_revision() {
    let mut g = Graph::new();
    let shape = [1, 16, 7, 9];
    let pooled = [1, 16, 1, 1];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let y = op(&mut g, "HardSwish", &[x], &shape, &[]);
    let mean = op(&mut g, "GlobalAveragePool", &[y], &pooled, &[]);
    let gate = op(
        &mut g,
        "HardSigmoid",
        &[mean],
        &pooled,
        &[
            ("alpha", Attribute::Float(1. / 6.)),
            ("beta", Attribute::Float(0.5)),
        ],
    );
    let z = op(&mut g, "Mul", &[y, gate], &shape, &[]);
    g.add_output(z);
    for version in [18, 22, 29] {
        g.set_opset_import("", version);
        let p = build(&g).unwrap();
        assert_eq!(p.outputs[0].shape(), shape);
        assert_eq!(
            p.graph
                .program(&p.outputs, &[Float32])
                .unwrap()
                .feed_tensors()
                .len(),
            1
        );
    }
    for version in [13, 30] {
        g.set_opset_import("", version);
        assert!(build(&g).is_err());
    }
}

#[test]
fn global_pooling_requires_spatial_axes() {
    for kind in ["GlobalMaxPool", "GlobalAveragePool"] {
        let mut g = Graph::new();
        g.set_opset_import("", 18);
        let x = g.create_value(DataType::Float32, static_shape([1, 8]));
        g.add_input(x);
        let y = op(&mut g, kind, &[x], &[1, 8], &[]);
        g.add_output(y);
        assert!(build(&g).is_err());
    }
}

#[test]
fn upgraded_spectrum_reads_the_converted_axis_instead_of_guessing() {
    let mut g = spectrum(true);
    let report = onnx_std::VersionConverter::for_runtime()
        .convert_graph(&mut g, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    assert_eq!(g.opset_import(""), Some(29));
    use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
    nxrt_optimizer::ConstantFolding
        .run(&mut g, &PassContext::new())
        .unwrap();
    let (id, dft) = g.nodes().iter().find(|(_, n)| n.op_type == "DFT").unwrap();
    assert!(dft.attr("axis").is_none());
    let axis = input(dft, 2).unwrap();
    assert_eq!(ints(&Source::from(&g), axis).unwrap(), [-2]);
    assert_eq!(build(&g).unwrap().outputs[0].shape(), [1, 4, 3]);
    g.node_mut(id)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(-2));
    assert!(build(&g).err().unwrap().to_string().contains("axis input"));
    g.node_mut(id).attributes_mut().remove("axis");
    g.add_input(axis);
    assert!(build(&g).is_err());
}

#[test]
fn clip_only_embeds_finite_immutable_scalar_bounds() {
    for (lo, hi, valid) in [
        (0f32, 6., true),
        (-1., 2., true),
        (2., 1., false),
        (0., f32::INFINITY, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 16]));
        g.add_input(x);
        let a = weight(&mut g, DataType::Float32, &[], &[lo]);
        let b = weight(&mut g, DataType::Float32, &[], &[hi]);
        let y = op(&mut g, "Clip", &[x, a, b], &[1, 16], &[]);
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_input(a);
        assert!(build(&g).is_err());
    }
}

#[test]
fn packed_head_slices_preserve_order_and_reject_escaping_rank_five_outputs() {
    for (order, rows, cols) in [(vec![2, 0, 3, 1, 4], 7, 8), (vec![2, 0, 3, 4, 1], 8, 7)] {
        use nxrt_ir::Attribute::{Int, Ints};
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([2, 7, 48]));
        g.add_input(x);
        let shape = weight(&mut g, DataType::Int64, &[5], &[2i64, 7, 2, 3, 8]);
        let view = op(&mut g, "Reshape", &[x, shape], &[2, 7, 2, 3, 8], &[]);
        let transposed = op(
            &mut g,
            "Transpose",
            &[view],
            &[2, 2, 3, rows, cols],
            &[("perm", Ints(order))],
        );
        let sizes = weight(&mut g, DataType::Int64, &[2], &[1i64, 1]);
        let outputs =
            [0, 1].map(|_| g.create_value(DataType::Float32, static_shape([1, 2, 3, rows, cols])));
        let mut split = Node::new(
            NodeId(0),
            "Split",
            vec![Some(transposed), Some(sizes)],
            outputs.to_vec(),
        );
        split.attributes.insert("axis".into(), Int(0));
        let id = g.insert_node(split);
        let axes = weight(&mut g, DataType::Int64, &[1], &[0i64]);
        for index in [1, 0] {
            let y = op(
                &mut g,
                "Squeeze",
                &[outputs[index], axes],
                &[2, 3, rows, cols],
                &[],
            );
            g.add_output(y);
            let n = producer(&g, y, "Squeeze").unwrap();
            assert!(
                matches!(Region::detect(&Source::from(&g),n).unwrap(),Some(Region::ProjectionSlice{index:i,..}) if i==index)
            );
        }
        let p = build(&g).unwrap();
        assert_eq!(p.outputs.len(), 2);
        assert_eq!(
            p.graph
                .program(&p.outputs, &[Float32; 2])
                .unwrap()
                .feed_tensors()
                .len(),
            1
        );
        g.node_mut(id)
            .attributes_mut()
            .insert("axis".into(), Int(1));
        assert!(build(&g).is_err());
        g.node_mut(id)
            .attributes_mut()
            .insert("axis".into(), Int(0));
        g.add_output(outputs[0]);
        assert!(build(&g).is_err());
    }
}

#[test]
fn resize_binds_static_geometry_and_rejects_incompatible_sampling() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 4, 6, 9]));
    g.add_input(x);
    let roi = weight(&mut g, DataType::Float32, &[0], &[] as &[f32]);
    let sizes = weight(&mut g, DataType::Int64, &[4], &[1i64, 4, 12, 18]);
    let y = op(
        &mut g,
        "Resize",
        &[x, roi, roi, sizes],
        &[1, 4, 12, 18],
        &[("mode", Attribute::String(b"linear".to_vec()))],
    );
    g.add_output(y);
    let id = g.value(y).producer().unwrap();
    assert!(build(&g).is_ok());
    g.node_mut(id)
        .attributes_mut()
        .insert("mode".into(), Attribute::String(b"nearest".to_vec()));
    g.set_node_inputs(id, vec![Some(x), None, None, Some(sizes)]);
    assert!(build(&g).is_ok());
    g.node_mut(id)
        .attributes_mut()
        .insert("nearest_mode".into(), Attribute::String(b"ceil".to_vec()));
    assert!(build(&g).is_err());
    g.node_mut(id).attributes_mut().remove("nearest_mode");
    g.add_input(sizes);
    assert!(build(&g).is_err());
}

#[test]
fn expand_and_scalar_gather_require_static_compatible_operands() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, 8]));
    g.add_input(x);
    let shape = weight(&mut g, DataType::Int64, &[3], &[1i64, 3, 8]);
    let expanded = op(&mut g, "Expand", &[x, shape], &[1, 3, 8], &[]);
    let index = weight(&mut g, DataType::Int64, &[], &[-1i64]);
    let y = op(
        &mut g,
        "Gather",
        &[expanded, index],
        &[1, 8],
        &[("axis", Attribute::Int(1))],
    );
    g.add_output(y);
    assert_eq!(build(&g).unwrap().outputs[0].shape(), [1, 8]);
    g.add_input(index);
    assert!(build(&g).is_err());
}

#[test]
fn slice_clips_signed_bounds_and_checks_static_strides() {
    for (axes, steps, valid) in [
        ([-1i64, 1], [-2i64, 3], true),
        ([-1, 2], [-2, 3], false),
        ([-1, 1], [0, 3], false),
        ([-1, 1], [-1, 3], false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 6, 16]));
        g.add_input(x);
        let [start, end, axes, step] = [[-1, -20], [i64::MIN, i64::MAX], axes, steps]
            .map(|v| weight(&mut g, DataType::Int64, &[2], &v));
        let y = op(
            &mut g,
            "Slice",
            &[x, start, end, axes, step],
            &[1, 2, 8],
            &[],
        );
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_input(step);
        assert!(build(&g).is_err());
    }
}

#[test]
fn split_preserves_live_section_order_and_checks_extents() {
    for (sections, valid) in [([3i64, 5], true), ([5, 3], false), ([3, 4], false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 8, 16]));
        g.add_input(x);
        let sizes = weight(&mut g, DataType::Int64, &[2], &sections);
        let outputs = [3, 5].map(|c| g.create_value(DataType::Float32, static_shape([1, c, 16])));
        let mut split = Node::new(
            NodeId(0),
            "Split",
            vec![Some(x), Some(sizes)],
            outputs.to_vec(),
        );
        split.attributes.insert("axis".into(), Attribute::Int(-2));
        g.insert_node(split);
        g.add_output(outputs[1]);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_output(outputs[0]);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_input(sizes);
        assert!(build(&g).is_err());
    }
}

#[test]
fn reduced_temporal_gate_requires_static_filter_and_matching_arithmetic() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let (mut g, raw, gate) = reduced_temporal_gate(dtype);
        let plan = plan(&g).unwrap();
        assert_eq!(plan.inputs.len(), 1);
        let mut dynamic = g.clone();
        dynamic.add_input(raw);
        assert!(build(&dynamic).is_err());
        g.value_mut(gate).set_dtype(DataType::Float32);
        assert!(build(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_reduced_temporal_gate_preserves_batch_frame_and_channel_order() {
    let input: Vec<_> = (0..64).map(|i| i as f32 - 32.).collect();
    let expected: Vec<_> = (0..64)
        .map(|i| input[i] + (input[i ^ 8] - input[i]) * 0.25)
        .collect();
    for dtype in [DataType::Float16, DataType::BFloat16] {
        assert_eq!(
            run_native(reduced_temporal_gate(dtype).0, &[&input])[0],
            expected
        );
    }
}

#[test]
fn reduced_video_requires_private_casts_and_group_norm_opt_in() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = reduced_video(dtype);
        assert!(plan(&g).is_err());
        let p = GroupNorm::Half.plan(&g).unwrap();
        assert_eq!(p.inputs.keys().next().unwrap().shape(), [1, 2, 6, 4]);
        let inner = input(producer(&g, g.outputs()[0], "Cast").unwrap(), 0).unwrap();
        g.add_output(inner);
        assert!(GroupNorm::Half.plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_reduced_video_preserves_each_frame_and_channel() {
    let data: Vec<_> = (0..48)
        .map(|i| (i % 8) as f32 * (1 + i / 8) as f32)
        .collect();
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let out = run_native_policy(reduced_video(dtype), &[&data], None, GroupNorm::Half);
        for t in 0..3 {
            let indices = (0..16).map(|i| i / 8 * 24 + t * 8 + i % 8);
            let mean = indices.clone().map(|i| data[i]).sum::<f32>() / 16.;
            let variance = indices
                .clone()
                .map(|i| (data[i] - mean).powi(2))
                .sum::<f32>()
                / 16.;
            for i in indices {
                let z = (data[i] - mean) / (variance + 1e-5).sqrt();
                let expected = z / (1. + (-z).exp());
                assert!(
                    (out[0][i] - expected).abs() < 0.01,
                    "{dtype:?} lane {i}: {} vs {expected}",
                    out[0][i]
                );
            }
        }
    }
}
