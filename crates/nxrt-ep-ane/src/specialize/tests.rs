use super::*;
use nxrt_ir::TensorData;
use nxrt_ir::{Attribute, NodeId, static_shape};

fn weight<T: bytemuck::Pod>(
    g: &mut Graph,
    dtype: DataType,
    shape: &[usize],
    data: &[T],
) -> ValueId {
    let id = g.create_value(dtype, static_shape(shape.iter().copied()));
    g.set_initializer(
        id,
        WeightRef::Inline(
            TensorData::from_raw(dtype, shape.to_vec(), bytemuck::cast_slice(data).to_vec()).into(),
        ),
    );
    id
}
fn op(
    g: &mut Graph,
    kind: &str,
    args: &[ValueId],
    shape: &[usize],
    attrs: &[(&str, Attribute)],
) -> ValueId {
    let y = g.create_value(DataType::Float32, static_shape(shape.iter().copied()));
    let mut n = Node::new(
        NodeId(0),
        kind,
        args.iter().copied().map(Some).collect(),
        vec![y],
    );
    for (name, a) in attrs {
        n.attributes.insert((*name).into(), a.clone());
    }
    g.insert_node(n);
    y
}

fn frames(offsets: &[i64]) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_value(DataType::Float32, static_shape([1, 16]));
    g.add_input(x);
    let groups = weight(&mut g, DataType::Int64, &[3], &[1i64, 8, 2]);
    let split = op(&mut g, "Reshape", &[x, groups], &[1, 8, 2], &[]);
    let ids = weight(&mut g, DataType::Int64, &[3, 4], offsets);
    let gathered = op(
        &mut g,
        "Gather",
        &[split, ids],
        &[1, 3, 4, 2],
        &[("axis", Attribute::Int(1))],
    );
    let flat = weight(&mut g, DataType::Int64, &[3], &[1i64, 3, 8]);
    let samples = op(&mut g, "Reshape", &[gathered, flat], &[1, 3, 8], &[]);
    let window = weight(&mut g, DataType::Float32, &[8], &[1f32; 8]);
    let windowed = op(&mut g, "Mul", &[samples, window], &[1, 3, 8], &[]);
    let basis = weight(&mut g, DataType::Float32, &[8, 5], &[0.25f32; 40]);
    let bins = op(&mut g, "MatMul", &[windowed, basis], &[1, 3, 5], &[]);
    let projection = weight(&mut g, DataType::Float32, &[5, 2], &[0.1f32; 10]);
    let result = op(&mut g, "MatMul", &[bins, projection], &[1, 3, 2], &[]);
    g.add_output(result);
    (g, ids)
}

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

fn spectrum(identity: bool) -> Graph {
    use nxrt_ir::Attribute::{Int, Ints};
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_value(DataType::Float32, static_shape([1, 16]));
    g.add_input(x);
    let reshape = |g: &mut Graph, x, shape: &[usize]| {
        let data = shape.iter().map(|&d| d as i64).collect::<Vec<_>>();
        let id = weight(g, DataType::Int64, &[shape.len()], &data);
        op(g, "Reshape", &[x, id], shape, &[])
    };
    let input = reshape(&mut g, x, &[1, 1, 16, 1]);
    let mut bank = [0f32; 64];
    for i in 0..8 {
        bank[9 * i] = 1.;
    }
    if !identity {
        bank[5] = 0.5;
    }
    let kernel = weight(&mut g, DataType::Float32, &[8, 1, 8, 1], &bank);
    let frames = op(
        &mut g,
        "Conv",
        &[input, kernel],
        &[1, 8, 4, 1],
        &[
            ("strides", Ints(vec![4, 1])),
            ("pads", Ints(vec![2, 0, 2, 0])),
        ],
    );
    let tr = op(
        &mut g,
        "Transpose",
        &[frames],
        &[1, 4, 1, 8],
        &[("perm", Ints(vec![0, 2, 3, 1]))],
    );
    let samples = reshape(&mut g, tr, &[1, 4, 8]);
    let window = weight(&mut g, DataType::Float32, &[1, 1, 8], &[0.125f32; 8]);
    let y = op(&mut g, "Mul", &[window, samples], &[1, 4, 8], &[]);
    let pads = weight(&mut g, DataType::Int64, &[6], &[0i64, 0, 0, 0, 0, 8]);
    let padded = op(&mut g, "Pad", &[y, pads], &[1, 4, 16], &[]);
    let real = reshape(&mut g, padded, &[1, 4, 16, 1]);
    let len = weight(&mut g, DataType::Int64, &[], &[16i64]);
    let pairs = op(
        &mut g,
        "DFT",
        &[real, len],
        &[1, 4, 9, 2],
        &[("axis", Int(-2)), ("onesided", Int(1))],
    );
    let axes = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let mag = op(
        &mut g,
        "ReduceL2",
        &[pairs, axes],
        &[1, 4, 9],
        &[("keepdims", Int(0))],
    );
    let matrix = weight(&mut g, DataType::Float32, &[9, 3], &[0.1f32; 27]);
    let bands = op(&mut g, "MatMul", &[mag, matrix], &[1, 4, 3], &[]);
    let floor = weight(&mut g, DataType::Float32, &[], &[1e-5f32]);
    let clipped = op(&mut g, "Max", &[bands, floor], &[1, 4, 3], &[]);
    let log = op(&mut g, "Log", &[clipped], &[1, 4, 3], &[]);
    g.add_output(log);
    g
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

fn reduced_temporal_gate(dtype: DataType) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [2, 2, 2, 2, 4];
    let flat = [4, 2, 2, 4];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let input = op(
        &mut g,
        "Cast",
        &[x],
        &shape,
        &[("to", Attribute::Int(dtype.to_onnx().into()))],
    );
    let dims = weight(&mut g, DataType::Int64, &[4], &[4i64, 2, 2, 4]);
    let rows = op(&mut g, "Reshape", &[input, dims], &flat, &[]);
    let one = half_bits(dtype, 1.);
    let raw = weight(&mut g, dtype, &[2, 2, 1, 1, 1], &[0u16, one, one, 0]);
    let kernel = weight(&mut g, DataType::Int64, &[4], &[2i64, 2, 1, 1]);
    let filter = op(&mut g, "Reshape", &[raw, kernel], &[2, 2, 1, 1], &[]);
    let projected = op(&mut g, "Conv", &[rows, filter], &flat, &[]);
    let diff = op(&mut g, "Sub", &[projected, rows], &flat, &[]);
    let scale = weight(&mut g, dtype, &[1], &[half_bits(dtype, 0.25)]);
    let gate = op(&mut g, "Mul", &[diff, scale], &flat, &[]);
    let result = op(&mut g, "Add", &[rows, gate], &flat, &[]);
    for v in [input, rows, filter, projected, diff, gate, result] {
        g.value_mut(v).set_dtype(dtype);
    }
    let y = op(
        &mut g,
        "Cast",
        &[result],
        &flat,
        &[("to", Attribute::Int(1))],
    );
    g.add_output(y);
    (g, raw, gate)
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

fn reduced_video(dtype: DataType) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let video = [1, 2, 3, 2, 4];
    let frames = [1, 3, 2, 2, 4];
    let flat = [3, 2, 2, 4];
    let x = g.create_value(DataType::Float32, static_shape(video));
    g.add_input(x);
    let shape = weight(&mut g, DataType::Int64, &[4], &[3i64, 2, 2, 4]);
    let restore = weight(&mut g, DataType::Int64, &[5], &[1i64, 3, 2, 2, 4]);
    let one = half_bits(dtype, 1.);
    let filter = weight(&mut g, dtype, &[2, 2, 1, 1], &[one, 0, 0, one]);
    let gain = weight(&mut g, dtype, &[2], &[one; 2]);
    let bias = weight(&mut g, dtype, &[2], &[0u16; 2]);
    let swap = [("perm", Attribute::Ints(vec![0, 2, 1, 3, 4]))];
    let mut layer = |kind: &str, args: &[ValueId], shape: &[usize], attrs: &[(&str, Attribute)]| {
        let y = op(&mut g, kind, args, shape, attrs);
        g.value_mut(y).set_dtype(dtype);
        y
    };
    let x = layer(
        "Cast",
        &[x],
        &video,
        &[("to", Attribute::Int(dtype.to_onnx().into()))],
    );
    let x = layer("Transpose", &[x], &frames, &swap);
    let x = layer("Reshape", &[x, shape], &flat, &[]);
    let x = layer("Conv", &[x, filter], &flat, &[]);
    let x = layer(
        "GroupNormalization",
        &[x, gain, bias],
        &flat,
        &[("num_groups", Attribute::Int(1))],
    );
    let x = layer("Swish", &[x], &flat, &[]);
    let x = layer("Reshape", &[x, restore], &frames, &[]);
    let x = layer("Transpose", &[x], &video, &swap);
    let y = op(&mut g, "Cast", &[x], &video, &[("to", Attribute::Int(1))]);
    g.add_output(y);
    g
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

fn video_input_view(swap: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 3, 2, 4, 8]));
    g.add_input(x);
    let input = if swap {
        op(
            &mut g,
            "Transpose",
            &[x],
            &[2, 2, 3, 4, 8],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3, 4]))],
        )
    } else {
        x
    };
    let dims = weight(&mut g, DataType::Int64, &[4], &[4i64, 3, 4, 8]);
    let view = op(&mut g, "Reshape", &[input, dims], &[4, 3, 4, 8], &[]);
    let y = op(&mut g, "Relu", &[view], &[4, 3, 4, 8], &[]);
    g.add_output(y);
    g
}

#[test]
fn video_input_keeps_logical_geometry_private() {
    for swap in [false, true] {
        let mut g = video_input_view(swap);
        let plan = build(&g).unwrap();
        assert_eq!(plan.inputs.keys().next().unwrap().shape(), [2, 3, 8, 8]);
        let x = g.inputs()[0];
        let z = op(&mut g, "Relu", &[x], &[2, 3, 2, 4, 8], &[]);
        g.add_output(z);
        assert!(build(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_video_input_keeps_frame_order() {
    let data: Vec<_> = (0..384).map(|i| i as f32).collect();
    let mut expected = Vec::new();
    for b in 0..2 {
        for t in 0..2 {
            for c in 0..3 {
                let start = ((b * 3 + c) * 2 + t) * 32;
                expected.extend_from_slice(&data[start..start + 32]);
            }
        }
    }
    assert_eq!(run_native(video_input_view(true), &[&data])[0], expected);
    assert_eq!(run_native(video_input_view(false), &[&data])[0], data);
}

fn shuffle_view<const R: usize, const I: usize, const O: usize>(
    input: [usize; I],
    axes: [usize; R],
    perm: [i64; R],
    output: [usize; O],
) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape(input));
    g.add_input(x);
    let shape = weight(&mut g, DataType::Int64, &[R], &axes.map(|n| n as i64));
    let raw = op(&mut g, "Reshape", &[x, shape], &axes, &[]);
    let transposed = op(
        &mut g,
        "Transpose",
        &[raw],
        &perm.map(|i| axes[i as usize]),
        &[("perm", Attribute::Ints(perm.into()))],
    );
    let target = weight(&mut g, DataType::Int64, &[O], &output.map(|n| n as i64));
    let y = op(&mut g, "Reshape", &[transposed, target], &output, &[]);
    g.add_output(y);
    g
}

fn spatial_shuffle(n: usize, c: usize, h: usize, w: usize, block: usize, down: bool) -> Graph {
    let dense = [n, c, h * block, w * block];
    let packed = [n, c * block * block, h, w];
    if down {
        shuffle_view(
            dense,
            [n, c, h, block, w, block],
            [0, 1, 3, 5, 2, 4],
            packed,
        )
    } else {
        shuffle_view(
            packed,
            [n, c, block, block, h, w],
            [0, 1, 4, 2, 5, 3],
            dense,
        )
    }
}

fn spatial_tokens(n: usize, c: usize, h: usize, w: usize, b: usize, down: bool) -> Graph {
    let image = [n, c, h * b, w * b];
    let patches = [n, h * w, b * b * c];
    if down {
        shuffle_view(image, [n, c, h, b, w, b], [0, 2, 4, 3, 5, 1], patches)
    } else {
        shuffle_view(patches, [n, h, w, b, b, c], [0, 5, 1, 3, 2, 4], image)
    }
}

fn video_tokens(n: usize, c: usize, h: usize, w: usize, b: usize, down: bool) -> Graph {
    let t = 4;
    let image = [n, c, t * h * b, w * b];
    let patches = [n, t * h * w, b * b * c];
    if down {
        shuffle_view(
            image,
            [n, c, t, 1, h, b, w, b],
            [0, 2, 4, 6, 3, 5, 7, 1],
            patches,
        )
    } else {
        shuffle_view(
            patches,
            [n, t, h, w, 1, b, b, c],
            [0, 7, 1, 4, 2, 5, 3, 6],
            image,
        )
    }
}

#[test]
fn spatial_views_choose_shuffles_only_for_large_square_pairs() {
    for (g, expected) in [
        (shuffled_frames(), Some("depth_to_space")),
        (split_frames([2, 3, 2, 64, 100]), None),
        (
            spatial_shuffle(2, 4, 32, 64, 2, false),
            Some("pixel_shuffle"),
        ),
        (
            spatial_shuffle(2, 4, 32, 64, 2, true),
            Some("space_to_depth"),
        ),
        (
            spatial_tokens(2, 4, 32, 64, 2, true),
            Some("space_to_depth"),
        ),
        (
            spatial_tokens(2, 4, 32, 64, 2, false),
            Some("depth_to_space"),
        ),
        (video_tokens(2, 4, 32, 64, 2, false), Some("depth_to_space")),
        (video_tokens(2, 4, 32, 64, 2, true), Some("space_to_depth")),
        (spatial_tokens(1, 4, 32, 48, 2, false), None),
        (spatial_tokens(1, 4, 64, 64, 3, false), None),
        (
            shuffle_view(
                [1, 4, 128, 128],
                [1, 4, 64, 2, 64, 2],
                [0, 2, 4, 5, 3, 1],
                [1, 64, 64, 16],
            ),
            None,
        ),
    ] {
        let p = plan(&g).unwrap();
        let program = p.graph.program(&p.outputs, &[Float32]).unwrap();
        let ops = program.operations();
        let shuffles = ops
            .iter()
            .filter(|op| {
                matches!(
                    op.as_str(),
                    "pixel_shuffle" | "space_to_depth" | "depth_to_space"
                )
            })
            .map(|s| s.as_str())
            .collect::<Vec<_>>();
        assert_eq!(shuffles, expected.as_slice(), "{ops:?}");
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_spatial_shuffle_preserves_pixel_and_channel_order() {
    for (n, c, h, w, b) in [
        (2, 4, 32, 64, 2),
        (1, 4, 32, 48, 2),
        (1, 16, 33, 35, 2),
        (1, 1, 128, 128, 2),
        (1, 3, 64, 96, 2),
    ] {
        for frames in [0, 1, 4] {
            let t = frames.max(1);
            let image = (0..n * c * t * h * w * b * b)
                .map(|i| (i % 2039) as f32)
                .collect::<Vec<_>>();
            let mut packed = vec![0.; image.len()];
            for (i, &value) in image.iter().enumerate() {
                let x = i % (w * b);
                let y = i / (w * b) % (h * b);
                let plane = i / (w * b * h * b);
                let frame = plane % t;
                let channel = plane / t % c;
                let batch = plane / (t * c);
                let tile = (y / b) * w + x / b;
                let phase = (y % b) * b + x % b;
                let index = if frames > 0 {
                    (((batch * t + frame) * h * w + tile) * b * b + phase) * c + channel
                } else {
                    (plane * b * b + phase) * h * w + tile
                };
                packed[index] = value;
            }
            if frames == 4 {
                let alternate = shuffle_view(
                    [n, t * h * w, b * b * c],
                    [n, t, h, w, b, b, 1, c],
                    [0, 7, 1, 6, 2, 4, 3, 5],
                    [n, c, t * h * b, w * b],
                );
                let out = run_native(alternate, &[&packed]);
                assert!(out[0] == image, "temporal axis after spatial axes");
            }
            let graph = match frames {
                0 => spatial_shuffle,
                1 => spatial_tokens,
                _ => video_tokens,
            };
            for (down, source, expected) in [(true, &image, &packed), (false, &packed, &image)] {
                let out = run_native(graph(n, c, h, w, b, down), &[source]);
                assert_eq!(out[0].len(), expected.len());
                for (i, (a, e)) in out[0].iter().zip(expected).enumerate() {
                    assert_eq!(a, e, "frames={frames} down={down} index={i}");
                }
            }
        }
    }
}

fn shuffled_frames() -> Graph {
    split_frames([2, 3, 2, 80, 80])
}

fn split_frames([n, t, c, h, w]: [usize; 5]) -> Graph {
    let mut g = spatial_tokens(6, 2, 40, 40, 2, false);
    let frames = g.outputs()[0];
    let dims = weight(
        &mut g,
        DataType::Int64,
        &[5],
        &[n, t, c, h, w].map(|v| v as i64),
    );
    let split = op(&mut g, "Reshape", &[frames, dims], &[n, t, c, h, w], &[]);
    let output = op(
        &mut g,
        "Transpose",
        &[split],
        &[n, c, t, h, w],
        &[("perm", Attribute::Ints(vec![0, 2, 1, 3, 4]))],
    );
    g.set_outputs(vec![output]);
    g
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_reassembled_frames_restore_channels_after_spatial_shuffle() {
    let data = (0..6 * 40 * 40 * 8)
        .map(|i| (i % 2039) as f32)
        .collect::<Vec<_>>();
    let actual = run_native(shuffled_frames(), &[&data]);
    for (i, &value) in actual[0].iter().enumerate() {
        let x = i % 80;
        let y = i / 80 % 80;
        let plane = i / 6400;
        let c = plane / 3 % 2;
        let frame = plane / 6 * 3 + plane % 3;
        let tile = (frame * 40 + y / 2) * 40 + x / 2;
        let phase = y % 2 * 2 + x % 2;
        assert_eq!(value, data[(tile * 4 + phase) * 2 + c], "index {i}");
    }
}

#[test]
fn high_rank_shuffle_requires_a_valid_internal_permutation() {
    for (perm, valid) in [(vec![0, 3, 1, 4, 2], true), (vec![0, 3, 1, 1, 2], false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 6, 4, 2]));
        g.add_input(x);
        let shape = weight(&mut g, DataType::Int64, &[5], &[1i64, 2, 3, 4, 2]);
        let view = op(&mut g, "Reshape", &[x, shape], &[1, 2, 3, 4, 2], &[]);
        let t = op(
            &mut g,
            "Transpose",
            &[view],
            &[1, 4, 2, 2, 3],
            &[("perm", Attribute::Ints(perm))],
        );
        let flat = weight(&mut g, DataType::Int64, &[3], &[1i64, 4, 12]);
        let y = op(&mut g, "Reshape", &[t, flat], &[1, 4, 12], &[]);
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_output(t);
        assert!(build(&g).is_err());
    }
}

#[test]
fn instance_norm_checks_channel_affine_and_epsilon() {
    for (count, eps, valid) in [
        (2, 1e-5, true),
        (1, 1e-5, false),
        (2, 0., false),
        (2, f32::NAN, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 2, 16]));
        g.add_input(x);
        let scale = weight(&mut g, DataType::Float32, &[count], &vec![1f32; count]);
        let bias = weight(&mut g, DataType::Float32, &[2], &[0f32; 2]);
        let y = op(
            &mut g,
            "InstanceNormalization",
            &[x, scale, bias],
            &[1, 2, 16],
            &[("epsilon", Attribute::Float(eps))],
        );
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
    }
}

#[test]
fn constant_matrix_gather_resolves_negative_indices_and_checks_bounds() {
    for (last, valid) in [(-4i64, true), (4, false), (-5, false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([2, 2, 2]));
        g.add_input(x);
        let table = weight(&mut g, DataType::Float32, &[2, 4], &[1f32; 8]);
        let ids = weight(&mut g, DataType::Int64, &[2, 2], &[0, 1, -1, last]);
        let bias = op(
            &mut g,
            "Gather",
            &[table, ids],
            &[2, 2, 2],
            &[("axis", Attribute::Int(-1))],
        );
        let y = op(&mut g, "Add", &[x, bias], &[2, 2, 2], &[]);
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_input(table);
        assert!(build(&g).is_err());
    }
}

#[test]
fn flattened_batch_norm_requires_immutable_statistics_through_identity() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 4, 8]));
    g.add_input(x);
    let flat = op(
        &mut g,
        "Flatten",
        &[x],
        &[4, 8],
        &[("axis", Attribute::Int(-1))],
    );
    let zero = weight(&mut g, DataType::Float32, &[8], &[0f32; 8]);
    let one = weight(&mut g, DataType::Float32, &[8], &[1f32; 8]);
    let var = weight(&mut g, DataType::Float32, &[8], &[2f32; 8]);
    let alias = op(&mut g, "Identity", &[var], &[8], &[]);
    let y = op(
        &mut g,
        "BatchNormalization",
        &[flat, one, zero, zero, alias],
        &[4, 8],
        &[],
    );
    g.add_output(y);
    build(&g).unwrap();
    g.add_input(var);
    assert!(build(&g).is_err());
}

#[test]
fn unit_vector_fusion_requires_same_source_and_exact_l2_geometry() {
    for (power, axis, same, valid) in [
        (2f32, -1i64, true, true),
        (3., -1, true, false),
        (2., 1, true, false),
        (2., -1, false, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let shape = [1, 4, 16];
        let x = g.create_value(DataType::Float32, static_shape(shape));
        g.add_input(x);
        let a = op(&mut g, "Abs", &[x], &shape, &[]);
        let exp = weight(&mut g, DataType::Float32, &[], &[power]);
        let s = op(&mut g, "Pow", &[a, exp], &shape, &[]);
        let axes = weight(&mut g, DataType::Int64, &[1], &[axis]);
        let r = op(&mut g, "ReduceSum", &[s, axes], &[1, 4, 1], &[]);
        let half = weight(&mut g, DataType::Float32, &[], &[0.5f32]);
        let root = op(&mut g, "Pow", &[r, half], &[1, 4, 1], &[]);
        let eps = weight(&mut g, DataType::Float32, &[], &[1e-12f32]);
        let c = op(&mut g, "Clip", &[root, eps], &[1, 4, 1], &[]);
        let target = weight(&mut g, DataType::Int64, &[3], &[1i64, 4, 16]);
        let d = op(&mut g, "Expand", &[c, target], &shape, &[]);
        let y = op(&mut g, "Div", &[if same { x } else { a }, d], &shape, &[]);
        g.add_output(y);
        assert_eq!(
            matches!(
                Region::detect(&Source::from(&g), producer(&g, y, "Div").unwrap()).unwrap(),
                Some(Region::UnitVector(_, -1))
            ),
            valid
        );
        assert_eq!(build(&g).is_ok(), valid);
        g.add_input(eps);
        assert!(build(&g).is_err());
    }
}

fn channel_bias_graph(second_start: i64) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 12, 5]));
    g.add_input(x);
    let size = weight(&mut g, DataType::Int64, &[5], &[2i64, 2, 2, 3, 5]);
    let view = op(&mut g, "Reshape", &[x, size], &[2, 2, 2, 3, 5], &[]);
    let axis = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let mut parts = Vec::new();
    for (start, end, width, dim) in [(0, 2, 2, 1), (second_start, 5, 3, 3)] {
        let [a, b] = [start, end].map(|k| weight(&mut g, DataType::Int64, &[1], &[k]));
        let shape = [2, 2, 2, 3, width];
        let data = op(&mut g, "Slice", &[view, a, b, axis], &shape, &[]);
        let mut bias_shape = [1, 1, 1, 1, width];
        bias_shape[dim] = shape[dim];
        let values: Vec<_> = (0..shape[dim] * width).map(|k| k as f32 + 1.).collect();
        let bias = weight(&mut g, DataType::Float32, &bias_shape, &values);
        let pair = if dim == 1 { [data, bias] } else { [bias, data] };
        parts.push(op(&mut g, "Add", &pair, &shape, &[]));
    }
    let cat = op(
        &mut g,
        "Concat",
        &parts,
        &[2, 2, 2, 3, 5],
        &[("axis", Attribute::Int(-1))],
    );
    let flat = weight(&mut g, DataType::Int64, &[3], &[2i64, 12, 5]);
    let y = op(&mut g, "Reshape", &[cat, flat], &[2, 12, 5], &[]);
    g.add_output(y);
    (g, parts[0])
}
#[test]
fn channel_bias_requires_complete_ordered_slices() {
    let (mut g, part) = channel_bias_graph(2);
    build(&g).unwrap();
    let bias = g.node(g.value(part).producer().unwrap()).inputs()[1].unwrap();
    g.add_input(bias);
    assert!(build(&g).is_err());
    for start in [1, 3] {
        assert!(build(&channel_bias_graph(start).0).is_err());
    }
}
#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_channel_bias_keeps_each_axis_and_batch() {
    let (g, _) = channel_bias_graph(2);
    let x: Vec<_> = (0..120).map(|v| v as f32).collect();
    let y = run_native(g, &[&x]);
    for (i, &v) in y[0].iter().enumerate() {
        let token = i / 5 % 12;
        let c = i % 5;
        let k = if c < 2 {
            token / 6 * 2 + c
        } else {
            token % 3 * 3 + c - 2
        };
        assert_eq!(v, x[i] + (k + 1) as f32, "element {i}");
    }
}

#[test]
fn stack_keeps_both_trigonometric_sources_live() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [1, 2, 4, 8];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let axis = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let pair = ["Sin", "Cos"].map(|kind| {
        let trig = op(&mut g, kind, &[x], &shape, &[]);
        op(&mut g, "Unsqueeze", &[trig, axis], &[1, 2, 4, 8, 1], &[])
    });
    let cat = op(
        &mut g,
        "Concat",
        &pair,
        &[1, 2, 4, 8, 2],
        &[("axis", Attribute::Int(4))],
    );
    let flat = weight(&mut g, DataType::Int64, &[4], &[1i64, 2, 4, 16]);
    let y = op(&mut g, "Reshape", &[cat, flat], &[1, 2, 4, 16], &[]);
    g.add_output(y);
    build(&g).unwrap();
    g.add_output(pair[1]);
    assert!(build(&g).is_err());
}

#[test]
fn one_sided_clip_rank_expansion_and_tile_validate_constants() {
    for (repeat, valid) in [(2i64, true), (0, false), (3, false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([2, 1]));
        g.add_input(x);
        let lo = weight(&mut g, DataType::Float32, &[], &[-1f32]);
        let hi = weight(&mut g, DataType::Float32, &[], &[0.5f32]);
        let a = op(&mut g, "Clip", &[x, lo], &[2, 1], &[]);
        let c = op(&mut g, "Clip", &[a, lo, hi], &[2, 1], &[]);
        g.set_node_inputs(
            g.value(c).producer().unwrap(),
            vec![Some(a), None, Some(hi)],
        );
        let shape = weight(&mut g, DataType::Int64, &[3], &[2i64, 2, 1]);
        let e = op(&mut g, "Expand", &[c, shape], &[2, 2, 1], &[]);
        let reps = weight(&mut g, DataType::Int64, &[3], &[1i64, repeat, 3]);
        let y = op(&mut g, "Tile", &[e, reps], &[2, 4, 3], &[]);
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
        g.add_input(hi);
        assert!(build(&g).is_err());
    }
}

#[test]
fn singleton_promotion_proves_every_consumer_before_cast() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Int64, static_shape([1]));
    g.add_input(x);
    let repeats = weight(&mut g, DataType::Int64, &[1], &[2i64]);
    let expanded = g.create_value(DataType::Int64, static_shape([2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(x), Some(repeats)],
        vec![expanded],
    ));
    let axis = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let column = g.create_value(DataType::Int64, static_shape([2, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(expanded), Some(axis)],
        vec![column],
    ));
    let cast = op(
        &mut g,
        "Cast",
        &[column],
        &[2, 1],
        &[("to", Attribute::Int(1))],
    );
    let y = op(&mut g, "Cos", &[cast], &[2, 1], &[]);
    g.add_output(y);
    let plan = build(&g).unwrap();
    assert_eq!(plan.inputs.len(), 1);
    let mut escaped = g.clone();
    escaped.add_output(column);
    assert!(build(&escaped).is_err());
    let bad = op(&mut g, "Add", &[x, cast], &[2, 1], &[]);
    g.add_output(bad);
    assert!(build(&g).is_err());
}

#[test]
fn grouped_view_preserves_spatial_dimension_and_checks_affine() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 8, 128, 128]));
    g.add_input(x);
    let shape = weight(&mut g, DataType::Int64, &[3], &[1i64, 4, -1]);
    let view = op(&mut g, "Reshape", &[x, shape], &[1, 4, 32768], &[]);
    let scale = weight(&mut g, DataType::Float32, &[4], &[1f32; 4]);
    let bias = weight(&mut g, DataType::Float32, &[4], &[0f32; 4]);
    let norm = op(
        &mut g,
        "InstanceNormalization",
        &[view, scale, bias],
        &[1, 4, 32768],
        &[],
    );
    let restore = weight(&mut g, DataType::Int64, &[4], &[1i64, 8, 128, 128]);
    let y = op(&mut g, "Reshape", &[norm, restore], &[1, 8, 128, 128], &[]);
    g.add_output(y);
    assert!(matches!(
        Region::detect(&Source::from(&g), producer(&g, y, "Reshape").unwrap()).unwrap(),
        Some(Region::GroupView { groups: 4, .. })
    ));
    build(&g).unwrap();
    g.add_input(bias);
    assert!(build(&g).is_err());
}

#[test]
fn explicit_float_stash_matches_default_and_rejects_other_types() {
    for (stash, valid) in [(1, true), (10, false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([1, 8, 16]));
        g.add_input(x);
        let scale = weight(&mut g, DataType::Float32, &[16], &[1f32; 16]);
        let y = op(
            &mut g,
            "LayerNormalization",
            &[x, scale],
            &[1, 8, 16],
            &[
                ("axis", Attribute::Int(-1)),
                ("stash_type", Attribute::Int(stash)),
            ],
        );
        g.add_output(y);
        assert_eq!(build(&g).is_ok(), valid);
    }
}

fn projected_keys(rows: usize, heads: usize, width: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let c = heads * width;
    let x = g.create_value(DataType::Float32, static_shape([1, rows, c]));
    g.add_input(x);
    let mut w = vec![0f32; c * c];
    for i in 0..c {
        w[i * c + c - 1 - i] = 1.;
    }
    let weight_id = weight(&mut g, DataType::Float32, &[c, c], &w);
    let k = op(&mut g, "MatMul", &[x, weight_id], &[1, rows, c], &[]);
    let shape = weight(
        &mut g,
        DataType::Int64,
        &[4],
        &[1, rows as i64, heads as i64, width as i64],
    );
    let split = op(
        &mut g,
        "Reshape",
        &[k, shape],
        &[1, rows, heads, width],
        &[],
    );
    let t = op(
        &mut g,
        "Transpose",
        &[split],
        &[1, heads, width, rows],
        &[("perm", Attribute::Ints(vec![0, 2, 3, 1]))],
    );
    let scale = weight(&mut g, DataType::Float32, &[], &[0.5f32]);
    let y = op(&mut g, "Mul", &[t, scale], &[1, heads, width, rows], &[]);
    g.add_output(y);
    g
}

fn key_product(batch: usize, rows: usize, width: usize) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([batch, rows, 16]));
    let v = g.create_value(DataType::Float32, static_shape([batch, 2, rows, width]));
    g.set_inputs(vec![x, v]);
    let k = op(&mut g, "Relu", &[x], &[batch, rows, 16], &[]);
    let shape = weight(
        &mut g,
        DataType::Int64,
        &[4],
        &[batch as i64, rows as i64, 2, 8],
    );
    let heads = op(&mut g, "Reshape", &[k, shape], &[batch, rows, 2, 8], &[]);
    let keys = op(
        &mut g,
        "Transpose",
        &[heads],
        &[batch, 2, 8, rows],
        &[("perm", Attribute::Ints(vec![0, 2, 3, 1]))],
    );
    let y = op(&mut g, "MatMul", &[keys, v], &[batch, 2, 8, width], &[]);
    g.add_output(y);
    (g, keys)
}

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

fn check_attention_tiles(heads: usize, rows: usize) {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shapes = [
        [1, heads, rows, 16],
        [1, heads, 16, 4096],
        [1, heads, 4096, 16],
    ];
    let [q, k, v] = shapes.map(|shape| {
        let id = g.create_value(DataType::Float32, static_shape(shape));
        g.add_input(id);
        id
    });
    let scores = op(&mut g, "MatMul", &[q, k], &[1, heads, rows, 4096], &[]);
    let p = op(&mut g, "Softmax", &[scores], &[1, heads, rows, 4096], &[]);
    let y = op(&mut g, "MatMul", &[p, v], &shapes[0], &[]);
    g.add_output(y);
    let kernel = crate::AneExecutionProvider::default()
        .compile_fp32_with_fp16_compute(&g)
        .unwrap();
    // Two equal groups have scores x and -x. Concentrate each group's
    // values at an endpoint to isolate the softmax axis and tile order
    // from rounding in long FP16 sums. The weighted result is tanh(x).
    let mut data = shapes.map(|s| vec![0f32; s.iter().product()]);
    for i in 0..heads * rows {
        data[0][i * 16] = (i % 17) as f32 / 8. - 1.;
    }
    for h in 0..heads {
        let sign = if h.is_multiple_of(2) { 1. } else { -1. };
        let offset = h * 16 * 4096;
        data[1][offset..offset + 2048].fill(sign);
        data[1][offset + 2048..offset + 4096].fill(-sign);
        let scale = 2048. / (h + 1) as f32;
        data[2][offset..offset + 16].fill(scale);
        data[2][offset + 4095 * 16..offset + 4096 * 16].fill(-scale);
    }
    let strides = shapes.map(|s| compute_contiguous_strides(&s).unwrap());
    let inputs = [0, 1, 2].map(|i| {
        TensorView::new(
            DevicePtr(data[i].as_ptr().cast()),
            DataType::Float32,
            &shapes[i],
            &strides[i],
            DeviceId::cpu(),
        )
    });
    let mut output = vec![f32::NAN; data[0].len()];
    let dst = TensorMut::new(
        DevicePtrMut(output.as_mut_ptr().cast()),
        DataType::Float32,
        &shapes[0],
        &strides[0],
        DeviceId::cpu(),
    );
    kernel.execute(&inputs, &mut [dst]).unwrap();
    for (i, row) in output.chunks_exact(16).enumerate() {
        let h = i / rows;
        let sign = if h.is_multiple_of(2) { 1. } else { -1. };
        let expected = sign * data[0][16 * i].tanh() / (h + 1) as f32;
        assert!(
            row.iter().all(|&x| (x - expected).abs() < 0.003),
            "row {i} expected {expected}, got {row:?}"
        );
    }
}

fn fourier_pair(runtime_weight: bool) -> Graph {
    fourier_graph(runtime_weight, None)
}

fn fourier_graph(runtime_weight: bool, scaled: Option<bool>) -> Graph {
    fourier_rows(runtime_weight, scaled, 1, false)
}

fn fourier_rows(runtime_weight: bool, scaled: Option<bool>, rows: usize, delta: bool) -> Graph {
    fourier_scales(runtime_weight, scaled, rows, delta, None)
}

fn fourier_scales(
    runtime_weight: bool,
    scaled: Option<bool>,
    rows: usize,
    delta: bool,
    post: Option<bool>,
) -> Graph {
    fourier_coordinates(
        runtime_weight,
        scaled,
        rows,
        delta,
        post,
        CoordinateSuffix::None,
    )
}

enum CoordinateSuffix {
    None,
    Concat(f32),
    Pad([i64; 2], Option<f32>),
}

fn fourier_coordinates(
    runtime_weight: bool,
    scaled: Option<bool>,
    rows: usize,
    delta: bool,
    post: Option<bool>,
    suffix: CoordinateSuffix,
) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([rows]));
    g.add_input(x);
    let x = if delta {
        let second = g.create_value(DataType::Float32, static_shape([rows]));
        g.add_input(second);
        op(&mut g, "Sub", &[x, second], &[rows], &[])
    } else {
        x
    };
    let x = if let Some(reverse) = scaled {
        let scale = weight(&mut g, DataType::Float32, &[], &[1000f32]);
        let args = if reverse { [scale, x] } else { [x, scale] };
        op(&mut g, "Mul", &args, &[rows], &[])
    } else {
        x
    };
    let (x, rows) = match suffix {
        CoordinateSuffix::None => (x, rows),
        CoordinateSuffix::Concat(fill) => {
            let fixed = weight(&mut g, DataType::Float32, &[1], &[fill]);
            (
                op(
                    &mut g,
                    "Concat",
                    &[x, fixed],
                    &[rows + 1],
                    &[("axis", Attribute::Int(0))],
                ),
                rows + 1,
            )
        }
        CoordinateSuffix::Pad(widths, fill) => {
            let pads = weight(&mut g, DataType::Int64, &[2], &widths);
            let mut args = vec![x, pads];
            if let Some(v) = fill {
                args.push(weight(&mut g, DataType::Float32, &[], &[v]));
            }
            let rows = rows + widths.iter().sum::<i64>() as usize;
            (op(&mut g, "Pad", &args, &[rows], &[]), rows)
        }
    };
    let axes = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let row = op(&mut g, "Unsqueeze", &[x, axes], &[rows, 1], &[]);
    let frequencies = weight(
        &mut g,
        DataType::Float32,
        &[1, 3],
        &[0.94537f32, 0.5002, -0.24433],
    );
    if runtime_weight {
        g.add_input(frequencies);
    }
    let phase = op(&mut g, "Mul", &[row, frequencies], &[rows, 3], &[]);
    let phase = if let Some(reverse) = post {
        let tau = weight(&mut g, DataType::Float32, &[], &[std::f32::consts::TAU]);
        let args = if reverse { [tau, phase] } else { [phase, tau] };
        op(&mut g, "Mul", &args, &[rows, 3], &[])
    } else {
        phase
    };
    let [s, c] = ["Sin", "Cos"].map(|kind| op(&mut g, kind, &[phase], &[rows, 3], &[]));
    for pair in [[s, c], [c, s]] {
        let features = op(
            &mut g,
            "Concat",
            &pair,
            &[rows, 6],
            &[("axis", Attribute::Int(-1))],
        );
        let y = op(&mut g, "Neg", &[features], &[rows, 6], &[]);
        g.add_output(y);
    }
    g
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Upsample {
    Temporal,
    Spatial,
    Width,
}
use Upsample::{Spatial, Temporal, Width};

fn upsample_graph(case: Upsample) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let x = g.create_value(f, static_shape([1, 4, 16]));
    g.add_input(x);
    let identity: Vec<_> = (0..16)
        .map(|i| if i % 5 == 0 { 1f32 } else { 0. })
        .collect();
    let projection = weight(&mut g, f, &[4, 4, 1], &identity);
    let h = op(
        &mut g,
        "Conv",
        &[x, projection],
        &[1, 4, 16],
        &[("kernel_shape", Attribute::Ints(vec![1]))],
    );
    let taps = if case == Width { 24 } else { 4 };
    let values: Vec<_> = (0..32 * taps)
        .map(|i| ((i % 13) as f32 - 6.) / 8.)
        .collect();
    let bias = weight(&mut g, f, &[8], &[0.125f32; 8]);
    let y = if case == Temporal {
        let w = weight(&mut g, f, &[4, 8, 4], &values);
        op(
            &mut g,
            "ConvTranspose",
            &[h, w, bias],
            &[1, 8, 32],
            &[
                ("pads", Attribute::Ints(vec![1, 1])),
                ("strides", Attribute::Ints(vec![2])),
                ("kernel_shape", Attribute::Ints(vec![4])),
            ],
        )
    } else {
        let shape = weight(&mut g, DataType::Int64, &[4], &[1i64, 4, 4, 4]);
        let spatial = op(&mut g, "Reshape", &[h, shape], &[1, 4, 4, 4], &[]);
        let (h, w, strides, pads, out) = if case == Width {
            (3, 8, vec![1, 4], vec![1, 2, 1, 2], [1, 8, 4, 16])
        } else {
            (2, 2, vec![2, 2], vec![0; 4], [1, 8, 8, 8])
        };
        let raw = weight(&mut g, f, &[8, h, w, 4], &values);
        let w = op(
            &mut g,
            "Transpose",
            &[raw],
            &[4, 8, h, w],
            &[("perm", Attribute::Ints(vec![3, 0, 1, 2]))],
        );
        op(
            &mut g,
            "ConvTranspose",
            &[spatial, w, bias],
            &out,
            &[
                ("strides", Attribute::Ints(strides)),
                ("pads", Attribute::Ints(pads)),
            ],
        )
    };
    g.add_output(y);
    g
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

fn cropped_wave() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let x = g.create_value(f, static_shape([1, 2, 16]));
    g.add_input(x);
    let coeff: Vec<_> = (0..26).map(|i| ((i % 7) as f32 - 3.) / 8.).collect();
    let w = weight(&mut g, f, &[2, 1, 13], &coeff);
    let y = op(
        &mut g,
        "ConvTranspose",
        &[x, w],
        &[1, 1, 73],
        &[("strides", Attribute::Ints(vec![4]))],
    );
    let [start, end, axis] = [6i64, 70, 2].map(|v| weight(&mut g, DataType::Int64, &[1], &[v]));
    let crop = op(&mut g, "Slice", &[y, start, end, axis], &[1, 1, 64], &[]);
    let bias = weight(&mut g, f, &[], &[0.125f32]);
    let out = op(&mut g, "Add", &[crop, bias], &[1, 1, 64], &[]);
    g.add_output(out);
    g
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

fn half_bits(dtype: DataType, value: f32) -> u16 {
    match dtype {
        DataType::Float16 => f16::from_f32(value).to_bits(),
        DataType::BFloat16 => half::bf16::from_f32(value).to_bits(),
        _ => panic!("expected FP16 or BF16"),
    }
}

fn mixed_projection(dtype: DataType, coefficient: f32) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let x = g.create_value(f, static_shape([1, 4, 8]));
    g.add_input(x);
    let scale = weight(&mut g, f, &[8], &[1f32; 8]);
    let x = op(
        &mut g,
        "RMSNormalization",
        &[x, scale],
        &[1, 4, 8],
        &[("epsilon", Attribute::Float(1e-6))],
    );
    let mut h = g.create_value(dtype, static_shape([1, 4, 8]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![h]);
    cast.attributes
        .insert("to".into(), Attribute::Int(dtype.to_onnx().into()));
    g.insert_node(cast);
    let encode = |v| half_bits(dtype, v);
    for (k, out, trans) in [(8, 16, false), (16, 8, true)] {
        let mut data = vec![0u16; out * k];
        for j in 0..out {
            let i = (j + 1) % k;
            data[if trans { j * k + i } else { i * out + j }] = encode(coefficient);
        }
        let w = weight(
            &mut g,
            dtype,
            &if trans { [out, k] } else { [k, out] },
            &data,
        );
        let bias = weight(&mut g, dtype, &[out], &vec![encode(0.125); out]);
        let y = g.create_value(dtype, static_shape([1, 4, out]));
        let mut gemm = Node::new(
            NodeId(0),
            "Gemm",
            vec![Some(h), Some(w), Some(bias)],
            vec![y],
        );
        gemm.attributes
            .insert("transB".into(), Attribute::Int(trans.into()));
        g.insert_node(gemm);
        h = y;
    }
    let y = op(
        &mut g,
        "Cast",
        &[h],
        &[1, 4, 8],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(y);
    g
}

fn causal_history(past: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let x = g.create_value(f, static_shape([1, 8, 2]));
    g.add_input(x);
    let w = weight(&mut g, f, &[8, 1, 3], &[1f32, 0.5, 0.25].repeat(8));
    let mut inputs = vec![Some(x), Some(w)];
    if past {
        let prev = g.create_value(f, static_shape([1, 8, 4]));
        g.add_input(prev);
        inputs.extend([None, Some(prev)]);
    }
    let y = g.create_value(f, static_shape([1, 8, 2]));
    let state = g.create_value(f, static_shape([1, 8, 4]));
    let mut n = Node::new(NodeId(0), "CausalConvWithState", inputs, vec![y, state]);
    n.attributes.insert("dilation".into(), Attribute::Int(2));
    n.attributes
        .insert("activation".into(), Attribute::String(b"silu".to_vec()));
    g.insert_node(n);
    g.set_outputs(vec![y, state]);
    g
}

fn cropped_positions(dtype: DataType) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 8]));
    g.add_input(x);
    let values = (0..32)
        .map(|i| half_bits(dtype, i as f32))
        .collect::<Vec<_>>();
    let table = weight(&mut g, dtype, &[4, 8], &values);
    let shape = weight(&mut g, DataType::Int64, &[3], &[1i64, 4, 8]);
    let view = op(&mut g, "Reshape", &[table, shape], &[1, 4, 8], &[]);
    let start = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let end = weight(&mut g, DataType::Int64, &[1], &[3i64]);
    let crop = op(&mut g, "Slice", &[view, start, end, start], &[1, 2, 8], &[]);
    let input = op(
        &mut g,
        "Cast",
        &[x],
        &[1, 2, 8],
        &[("to", Attribute::Int(dtype.to_onnx().into()))],
    );
    let sum = op(&mut g, "Add", &[input, crop], &[1, 2, 8], &[]);
    for id in [view, crop, input, sum] {
        g.value_mut(id).set_dtype(dtype);
    }
    let y = op(
        &mut g,
        "Cast",
        &[sum],
        &[1, 2, 8],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(y);
    (g, table, view)
}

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

fn visibility_graph(dtype: DataType) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let q = g.create_value(DataType::Float32, static_shape([1, 2, 2, 8]));
    let [k, v] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 1, 3, 8])));
    let raw = g.create_value(dtype, static_shape([1, 2, 3]));
    g.set_inputs(vec![q, k, v, raw]);
    let axes = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let mask = g.create_value(dtype, static_shape([1, 1, 2, 3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(raw), Some(axes)],
        vec![mask],
    ));
    let y = op(&mut g, "Attention", &[q, k, v, mask], &[1, 2, 2, 8], &[]);
    g.add_output(y);
    g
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

fn wide_grouped_attention(width: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [q, k, v] = [4, 2, 2].map(|heads| {
        let id = g.create_value(DataType::Float32, static_shape([1, heads, 8, width]));
        g.add_input(id);
        id
    });
    let out = op(&mut g, "Attention", &[q, k, v], &[1, 4, 8, width], &[]);
    g.add_output(out);
    g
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

fn run_native(g: Graph, data: &[&[f32]]) -> Vec<Vec<f32>> {
    run_native_inputs(g, data, None)
}

fn run_native_inputs(g: Graph, data: &[&[f32]], typed: Option<&[u8]>) -> Vec<Vec<f32>> {
    run_native_policy(g, data, typed, GroupNorm::Strict)
}
impl From<GroupNorm> for Normalization {
    fn from(group: GroupNorm) -> Self {
        Self {
            group,
            ..Default::default()
        }
    }
}
impl GroupNorm {
    fn plan(self, g: &Graph) -> nxrt_ep_api::Result<lower::Plan> {
        Normalization::from(self).plan(g)
    }
}
fn run_native_policy(
    g: Graph,
    data: &[&[f32]],
    typed: Option<&[u8]>,
    normalization: impl Into<Normalization>,
) -> Vec<Vec<f32>> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    assert_eq!(data.len() + usize::from(typed.is_some()), g.inputs().len());
    let k = crate::AneExecutionProvider {
        allow_fp16_compute: true,
        normalization: normalization.into(),
        ..Default::default()
    }
    .compile_fp32_with_fp16_compute(&g)
    .unwrap();
    let layout = |&id| {
        let d = dims(&g, id).unwrap();
        let s = compute_contiguous_strides(&d).unwrap();
        (d, s)
    };
    let feeds = g.inputs().iter().map(layout).collect::<Vec<_>>();
    let dst = g.outputs().iter().map(layout).collect::<Vec<_>>();
    let mut inputs = feeds
        .iter()
        .zip(data)
        .map(|((d, s), x)| {
            assert_eq!(d.iter().product::<usize>(), x.len());
            TensorView::new(
                DevicePtr(x.as_ptr().cast()),
                DataType::Float32,
                d,
                s,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    if let Some(bytes) = typed {
        let dtype = g.value(*g.inputs().last().unwrap()).dtype();
        let (d, s) = feeds.last().unwrap();
        assert_eq!(d.iter().product::<usize>() * dtype.byte_size(), bytes.len());
        inputs.push(TensorView::new(
            DevicePtr(bytes.as_ptr().cast()),
            dtype,
            d,
            s,
            DeviceId::cpu(),
        ));
    }
    let mut out = dst
        .iter()
        .map(|(d, _)| vec![0f32; d.iter().product()])
        .collect::<Vec<_>>();
    let mut outputs = dst
        .iter()
        .zip(&mut out)
        .map(|((d, s), x)| {
            TensorMut::new(
                DevicePtrMut(x.as_mut_ptr().cast()),
                DataType::Float32,
                d,
                s,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    k.execute(&inputs, &mut outputs).unwrap();
    out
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

fn rotary_graph(adjacent: bool, packed: bool, first: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = if packed {
        vec![1, 4, 32]
    } else {
        vec![1, 2, 4, 16]
    };
    let f = DataType::Float32;
    let x = g.create_value(f, static_shape(shape.iter().copied()));
    g.add_input(x);
    let positions = weight(&mut g, DataType::Int64, &[1, 4], &[first, 0, 1, -1]);
    let [cos, sin] = [[1., 0., -1.], [0., 1., 0.]].map(|rows: [f32; 3]| {
        let data = rows.into_iter().flat_map(|v| [v; 4]).collect::<Vec<_>>();
        let table = weight(&mut g, f, &[3, 4], &data);
        op(&mut g, "Gather", &[table, positions], &[1, 4, 4], &[])
    });
    let out = op(
        &mut g,
        "RotaryEmbedding",
        &[x, cos, sin],
        &shape,
        &[
            ("num_heads", Attribute::Int(if packed { 2 } else { 0 })),
            ("rotary_embedding_dim", Attribute::Int(8)),
            ("interleaved", Attribute::Int(adjacent.into())),
        ],
    );
    g.add_output(out);
    g
}

fn prefix_attention(lengths: &[i64], expand: bool) -> Graph {
    prefix_attention_shape(lengths, expand, 2, 4)
}

fn prefix_attention_shape(lengths: &[i64], expand: bool, queries: usize, keys: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let batch = lengths.len();
    let [q, k, v] = [queries, keys, keys].map(|rows| {
        let x = g.create_value(DataType::Float32, static_shape([batch, 1, rows, 8]));
        g.add_input(x);
        x
    });
    let ids = if expand {
        let scalar = weight(&mut g, DataType::Int64, &[], &lengths[..1]);
        let shape = weight(&mut g, DataType::Int64, &[1], &[batch as i64]);
        let y = op(&mut g, "Expand", &[scalar, shape], &[batch], &[]);
        g.value_mut(y).set_dtype(DataType::Int64);
        y
    } else {
        weight(&mut g, DataType::Int64, &[batch], lengths)
    };
    let out = g.create_value(DataType::Float32, static_shape([batch, 1, queries, 8]));
    let mut n = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, None, None, Some(ids)],
        vec![out],
    );
    n.attributes.insert("is_causal".into(), Attribute::Int(1));
    g.insert_node(n);
    g.add_output(out);
    g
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

fn window_attention(
    version: u64,
    len: usize,
    keys: usize,
    left: i64,
    right: i64,
    causal: bool,
) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", version);
    let args = [[1, len, 16], [1, keys, 8], [1, keys, 8]].map(|dims| {
        let id = g.create_value(DataType::Float32, static_shape(dims));
        g.add_input(id);
        id
    });
    let mut attrs = vec![
        ("q_num_heads", Attribute::Int(2)),
        ("kv_num_heads", Attribute::Int(1)),
        ("left_window_size", Attribute::Int(left)),
        ("right_window_size", Attribute::Int(right)),
    ];
    if causal {
        attrs.push(("is_causal", Attribute::Int(1)));
    }
    let y = op(&mut g, "Attention", &args, &[1, len, 16], &attrs);
    g.add_output(y);
    g
}

#[test]
fn window_attention_checks_opset_geometry_and_half_positions() {
    plan(&window_attention(25, 4, 4, 1, 2, false)).unwrap();
    plan(&window_attention(29, 2050, 2050, 1, 2, false)).unwrap();
    plan(&window_attention(29, 4096, 4096, 64, -1, true)).unwrap();
    plan(&window_attention(29, 4096, 4096, -1, -1, true)).unwrap();
    plan(&window_attention(29, 2050, 2050, -1, 2, false)).unwrap();
    for graph in [
        window_attention(24, 4, 4, 1, 2, false),
        window_attention(29, 4, 4, -2, 2, false),
        window_attention(29, 4, 5, 1, 2, false),
        window_attention(29, 2050, 2051, -1, 2, false),
    ] {
        assert!(plan(&graph).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_causal_attention_shares_scaled_keys_across_query_tiles() {
    // Only the first key of the second tile contributes. The two query
    // heads assign opposite logits to it, including in the one-row tail.
    let n = 1025;
    let mut query = vec![0.; n * 16];
    for row in query.chunks_exact_mut(16) {
        row[0] = 1.;
        row[8] = -1.;
    }
    let mut key = vec![0.; n * 8];
    key[64 * 8] = 8.;
    let mut value = vec![0.; n * 8];
    value[64 * 8..65 * 8].fill(1.);
    let g = window_attention(29, n, n, -1, -1, true);
    let out = run_native(g, &[&query, &key, &value]);
    for (pos, row) in out[0].chunks_exact(16).enumerate() {
        for (head, sign) in row.chunks_exact(8).zip([1., -1.]) {
            let mass = (sign * 8f32.sqrt()).exp();
            let expected = if pos < 64 {
                0.
            } else {
                mass / (pos as f32 + mass)
            };
            assert!(
                head.iter().all(|x| (x - expected).abs() < 0.0005),
                "{pos}: {head:?} vs {expected}"
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_window_attention_rebases_across_half_position_boundary() {
    // An asymmetric window crosses tile boundaries and the FP16 integer
    // limit. The final two queries form a short tile with a clipped halo.
    let n = 2050;
    let values: Vec<_> = (0..n).map(|i| (i % 13) as f32).collect();
    let v: Vec<_> = values.iter().flat_map(|&x| [x; 8]).collect();
    let g = window_attention(29, n, n, 1, 2, false);
    let out = run_native(g, &[&vec![0.; n * 16], &vec![0.; n * 8], &v]);
    assert_eq!(out[0].len(), n * 16);
    for (pos, row) in out[0].chunks_exact(16).enumerate() {
        let visible = &values[pos.saturating_sub(1)..(pos + 3).min(n)];
        let mean = visible.iter().sum::<f32>() / visible.len() as f32;
        assert!(
            row.iter().all(|x| (x - mean).abs() < 0.01),
            "row {pos}: {row:?} vs {mean}"
        );
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_window_attention_clips_packed_grouped_heads() {
    let values: Vec<_> = [1., 2., 4., 8.].into_iter().flat_map(|x| [x; 8]).collect();
    for (right, causal, expected) in [
        (2, false, [7. / 3., 3.75, 14. / 3., 6.]),
        (-1, true, [1., 1.5, 3., 6.]),
        (0, false, [1., 1.5, 3., 6.]),
    ] {
        let g = window_attention(29, 4, 4, 1, right, causal);
        let out = run_native(g, &[&[0.; 64], &[0.; 32], &values]);
        assert_eq!(out[0].len(), 64);
        for (row, mean) in out[0].chunks_exact(16).zip(expected) {
            assert!(
                row.iter().all(|v| (v - mean).abs() < 0.01),
                "{row:?} vs {mean}"
            );
        }
    }
}

fn cross_attention(dtype: DataType) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 4, 64]));
    g.add_input(x);
    let q = g.create_value(dtype, static_shape([1, 4, 64]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![q]);
    cast.attributes
        .insert("to".into(), Attribute::Int(dtype.to_onnx().into()));
    g.insert_node(cast);
    let encode = |v| half_bits(dtype, v);
    let k = weight(&mut g, dtype, &[1, 8, 32], &[0u16; 256]);
    let values = (0..256)
        .map(|j| encode((j % 32) as f32 / 32. + (j / 32) as f32 / 8.))
        .collect::<Vec<_>>();
    let v = weight(&mut g, dtype, &[1, 8, 32], &values);
    let y = g.create_value(dtype, static_shape([1, 4, 64]));
    let mut n = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![y],
    );
    n.attributes.insert("q_num_heads".into(), Attribute::Int(4));
    n.attributes
        .insert("kv_num_heads".into(), Attribute::Int(2));
    n.attributes.insert("softcap".into(), Attribute::Float(0.));
    g.insert_node(n);
    let out = op(
        &mut g,
        "Cast",
        &[y],
        &[1, 4, 64],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(out);
    g
}

#[test]
fn static_rotary_and_grouped_attention_check_contracts() {
    for packed in [true, false] {
        for adjacent in [true, false] {
            let mut g = rotary_graph(adjacent, packed, 1);
            let p = plan(&g).unwrap();
            let program = p.graph.program(&p.outputs, &[Float32]).unwrap();
            assert_eq!(program.feed_tensors().len(), 1);
            assert!(!program.mil().unwrap().text.contains("gather("));
            g.node_mut(NodeId(2))
                .attributes_mut()
                .insert("rotary_embedding_dim".into(), Attribute::Int(9));
            assert!(plan(&g).is_err());
            assert!(plan(&rotary_graph(adjacent, packed, 3)).is_err());
        }
    }
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = cross_attention(dtype);
        let p = plan(&g).unwrap();
        assert_eq!(
            p.graph
                .program(&p.outputs, &[Float32])
                .unwrap()
                .feed_tensors()
                .len(),
            1
        );
        g.node_mut(NodeId(1))
            .attributes_mut()
            .insert("softcap".into(), Attribute::Float(1.));
        assert!(plan(&g).is_err());
        let mut g = cross_attention(dtype);
        g.add_input(g.node(NodeId(1)).inputs()[1].unwrap());
        assert!(plan(&g).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_rotary_and_grouped_attention_match_reference() {
    let data = (0..128).map(|i| i as f32 / 128.).collect::<Vec<_>>();
    for packed in [true, false] {
        for adjacent in [true, false] {
            let out = run_native(rotary_graph(adjacent, packed, 1), &[&data]);
            for (i, &v) in out[0].iter().enumerate() {
                let pos = if packed { i / 32 } else { i / 16 % 4 };
                let lane = i % 16;
                let expected = if lane >= 8 || pos == 1 {
                    data[i]
                } else if pos == 3 {
                    -data[i]
                } else {
                    let step = if adjacent { 1 } else { 4 };
                    if lane & step == 0 {
                        -data[i + step]
                    } else {
                        data[i - step]
                    }
                };
                assert_eq!(v, expected, "packed={packed} adjacent={adjacent} index={i}");
            }
        }
    }
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let out = run_native(cross_attention(dtype), &[&[0.5; 256]]);
        for (i, &v) in out[0].iter().enumerate() {
            let j = (i % 64) / 32 * 16 + i % 16;
            assert!(
                (v - (j as f32 / 32. + 3.5 / 8.)).abs() < 0.002,
                "index={i} got {v}"
            );
        }
    }
}

fn recurrence(seq: usize, mode: &str) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let mut inputs = Vec::new();
    for (i, shape) in [
        vec![1, seq, 32],
        vec![1, seq, 32],
        vec![1, seq, 16],
        vec![1, 2, 16, 8],
        vec![1, seq, 2],
        vec![1, seq, 2],
    ]
    .into_iter()
    .enumerate()
    {
        if (i == 4 && !mode.contains("gated")) || (i == 5 && !mode.contains("delta")) {
            inputs.push(None);
            continue;
        }
        let v = g.create_value(f, static_shape(shape));
        g.add_input(v);
        inputs.push(Some(v));
    }
    let y = g.create_value(f, static_shape([1, seq, 16]));
    let state = g.create_value(f, static_shape([1, 2, 16, 8]));
    let mut n = Node::new(NodeId(0), "LinearAttention", inputs, vec![y, state]);
    for key in ["q_num_heads", "kv_num_heads"] {
        n.attributes.insert(key.into(), Attribute::Int(2));
    }
    n.attributes.insert(
        "update_rule".into(),
        Attribute::String(mode.as_bytes().to_vec()),
    );
    g.insert_node(n);
    g.set_outputs(vec![y, state]);
    g
}

#[test]
fn recurrence_checks_shapes_and_gates() {
    for mode in ["linear", "gated", "delta", "gated_delta"] {
        for seq in [1, 32, 65] {
            let mut g = recurrence(seq, mode);
            let p = plan(&g).unwrap();
            assert_eq!(p.outputs[0].shape(), [1, seq, 16]);
            assert_eq!(p.outputs[1].shape(), [1, 2, 16, 8]);
            g.node_mut(NodeId(0)).attributes_mut().insert(
                "update_rule".into(),
                Attribute::String(if mode == "linear" {
                    b"delta".to_vec()
                } else {
                    b"linear".to_vec()
                }),
            );
            assert!(plan(&g).is_err());
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_recurrence_matches_token_updates() {
    for (mode, seq) in [
        ("gated_delta", 69),
        ("linear", 32),
        ("gated", 33),
        ("delta", 17),
        ("delta", 64),
        ("gated_delta", 1),
    ] {
        let g = recurrence(seq, mode);
        let sample = |n: usize, salt: usize| {
            (0..n)
                .map(|i| (((i * 17 + salt * 3 + i / 7) % 37) as f32 - 18.) / 64.)
                .collect::<Vec<_>>()
        };
        let q = sample(seq * 32, 1);
        // Repeated unit keys make a power-series triangular solve overflow in FP16.
        let k = if seq == 64 {
            vec![0.25; seq * 32]
        } else {
            sample(seq * 32, 2)
        };
        let v = sample(seq * 16, 3);
        let past = sample(256, 4);
        let mut inputs = vec![&q[..], &k[..], &v[..], &past[..]];
        let decay: Vec<_> = (0..seq * 2).map(|i| -((i % 5) as f32) / 32.).collect();
        let beta: Vec<_> = (0..seq * 2)
            .map(|i| {
                if seq == 64 {
                    1.
                } else {
                    (i % 7 + 1) as f32 / 8.
                }
            })
            .collect();
        if mode.contains("gated") {
            inputs.push(&decay);
        }
        if mode.contains("delta") {
            inputs.push(&beta);
        }
        let actual = run_native(g, &inputs);
        let mut state = past;
        let mut y = vec![0f32; seq * 16];
        for t in 0..seq * 2 {
            let s = &mut state[(t % 2) * 128..][..128];
            if mode.contains("gated") {
                for z in s.iter_mut() {
                    *z *= decay[t].exp();
                }
            }
            for j in 0..8 {
                let mut u = v[t * 8 + j];
                if mode.contains("delta") {
                    for i in 0..16 {
                        u -= s[i * 8 + j] * k[t * 16 + i];
                    }
                    u *= beta[t];
                }
                for i in 0..16 {
                    s[i * 8 + j] += k[t * 16 + i] * u;
                    y[t * 8 + j] += q[t * 16 + i] * s[i * 8 + j] * 0.25;
                }
            }
        }
        for (idx, expected) in [y, state].iter().enumerate() {
            let max = expected
                .iter()
                .zip(&actual[idx])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                actual[idx].iter().all(|x| x.is_finite()) && max < 0.001,
                "{mode} {seq} output {idx} max {max}"
            );
        }
    }
}

#[test]
fn recurrence_optional_state_and_invalid_heads() {
    let mut g = recurrence(17, "gated_delta");
    g.replace_input(NodeId(0), 3, None);
    g.remove_input(3);
    g.set_outputs(vec![g.outputs()[0]]);
    assert!(plan(&g).is_ok());
    g.node_mut(NodeId(0))
        .attributes_mut()
        .insert("q_num_heads".into(), Attribute::Int(4));
    assert!(plan(&g).is_err());
}

fn reverse_softplus(indices: &[i64]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 4]));
    g.add_input(x);
    let idx = weight(&mut g, DataType::Int64, &[4], indices);
    let y = op(
        &mut g,
        "Gather",
        &[x, idx],
        &[1, 4],
        &[("axis", Attribute::Int(-1))],
    );
    let z = op(&mut g, "Softplus", &[y], &[1, 4], &[]);
    g.set_outputs(vec![z]);
    g
}
#[test]
fn reverse_requires_full_permutation() {
    assert!(plan(&reverse_softplus(&[3, 2, 1, 0])).is_ok());
    let p = plan(&reverse_softplus(&[3, 2, 1, 1])).unwrap();
    let program = p
        .graph
        .program(&p.outputs, &[ane::DataType::Float16])
        .unwrap();
    assert!(!program.mil().unwrap().text.contains("reverse("));
    assert!(plan(&reverse_softplus(&[3, 2, 1, 4])).is_err());
}
#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_reverse_softplus() {
    let out = run_native(reverse_softplus(&[3, 2, 1, 0]), &[&[-12., 0., 2., 13.]]);
    for (x, y) in [13f32, 2., 0., -12.].into_iter().zip(&out[0]) {
        assert!((x.exp().ln_1p() - y).abs() < 0.003);
    }
}

#[test]
fn plugin_precision_requires_opt_in_and_preserves_boundary_slots() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let replaced = weight(&mut g, DataType::Int64, &[2], &[1i64, 16]);
    let input = g.create_value(DataType::Float32, static_shape([1, 16]));
    g.set_inputs(vec![replaced, input]);
    let y = op(&mut g, "Sigmoid", &[input], &[1, 16], &[]);
    g.set_outputs(vec![y]);
    let provider = crate::AneExecutionProvider {
        allow_fp16_compute: true,
        ..Default::default()
    };
    for materialize in [false, true] {
        assert!(
            crate::AneExecutionProvider::default()
                .partition_plan(&g, &Default::default(), materialize)
                .is_err()
        );
        let (plan, dtype) = provider
            .partition_plan(&g, &Default::default(), materialize)
            .unwrap();
        assert_eq!(dtype, DataType::Float32);
        assert_eq!(plan.inputs.len(), 1);
        assert_eq!(plan.inputs.values().next().unwrap().0, 1);
    }
    // An overridable shape that still feeds a node cannot be frozen.
    let z = op(&mut g, "Reshape", &[y, replaced], &[1, 16], &[]);
    g.set_outputs(vec![z]);
    assert!(
        provider
            .partition_plan(&g, &Default::default(), false)
            .is_err()
    );
}

#[test]
fn borrowed_filters_keep_their_callback_lifetime_and_original_slots() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [16, 16, 1, 1];
    let f = DataType::Float32;
    let w = g.create_value(f, static_shape(shape));
    let x = g.create_value(f, static_shape([1, 16, 2, 2]));
    g.set_initializer(
        w,
        WeightRef::Unresolved {
            dtype: f,
            dims: shape.to_vec(),
        },
    );
    g.set_inputs(vec![w, x]);
    let y = op(&mut g, "Conv", &[x, w], &[1, 16, 2, 2], &[]);
    g.set_outputs(vec![y]);
    assert!(plan(&g).is_err());
    let compiled = {
        let data = vec![0.125f32; 256];
        let bytes = bytemuck::cast_slice(&data);
        assert!(borrowed_plan(&g, &HashMap::from([(w, &bytes[..1023])])).is_err());
        let weights = HashMap::from([(w, bytes)]);
        let source = Source {
            graph: &g,
            ports: g.inputs(),
            weights: Some(&weights),
            materialize: true,
        };
        // A caller-overridable graph input remains a runtime input until
        // the adapter certifies it as a constant on the private graph.
        assert!(constant(&source, w, f).is_err());
        borrowed_plan(&g, &weights).unwrap()
    };
    assert_eq!(compiled.inputs.len(), 1);
    assert_eq!(compiled.inputs.values().next().unwrap().0, 1);
    assert_eq!(compiled.outputs[0].shape(), [1, 16, 2, 2]);
    assert_eq!(g.inputs(), [w, x]);
    assert!(!g.is_constant_initializer(w));
    assert!(plan(&g).is_err());
}

#[test]
fn static_shape_program_is_folded_only_on_the_private_partition() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let dims = [1, 16, 2, 2];
    let x = g.create_value(DataType::Float32, static_shape(dims));
    g.add_input(x);
    let shape = g.create_value(DataType::Int64, static_shape([4]));
    g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![shape]));
    let y = op(&mut g, "Reshape", &[x, shape], &dims, &[]);
    let z = op(&mut g, "Sigmoid", &[y], &dims, &[]);
    g.add_output(z);
    let batch = nxrt_ir::Dim::Symbolic(g.intern_symbol("output_batch"));
    g.value_mut(z).set_dim(0, batch);
    let plan = borrowed_plan(&g, &HashMap::new()).unwrap();
    assert_eq!(plan.outputs[0].shape(), dims);
    assert_eq!(plan.output_shapes, [dims]);
    assert_eq!(g.value(z).shape()[0], batch);
    assert_eq!(g.num_nodes(), 3);
    assert!(g.value(shape).producer().is_some());
    assert!(g.initializer(shape).is_none());
}

fn residual_norm(shared: bool, width: usize) -> (Graph, ValueId, Vec<ValueId>) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [1, 1, 4, width];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let mut weights = vec![];
    let mut conv = |g: &mut Graph, x, factor: f32, offset: f32| {
        let w = weight(g, DataType::Float32, &[1, 1, 1, 1], &[factor]);
        let b = weight(g, DataType::Float32, &[1], &[offset]);
        weights.extend([w, b]);
        op(g, "Conv", &[x, w, b], &shape, &[])
    };
    let first = conv(&mut g, x, 512., 256.);
    let next = conv(&mut g, first, 2., 1024.);
    let other = conv(&mut g, x, 128., -512.);
    let sum = op(&mut g, "Add", &[next, other], &shape, &[]);
    let scale = if shared {
        weights[1]
    } else {
        weight(&mut g, DataType::Float32, &[1], &[1f32])
    };
    let bias = weight(&mut g, DataType::Float32, &[1], &[0f32]);
    let y = op(
        &mut g,
        "GroupNormalization",
        &[sum, scale, bias],
        &shape,
        &[("num_groups", Attribute::Int(1))],
    );
    g.add_output(y);
    (g, first, weights)
}

#[test]
fn scaled_residual_requires_closed_uses_and_private_weights() {
    let (mut g, first, weights) = residual_norm(false, 8);
    let plan = |g: &Graph, mode| {
        let policy = GroupNorm::parse(Some(mode)).unwrap();
        range::RangePlan::new(&Source::from(g), policy, &HashMap::new())
    };
    assert!(plan(&g, "1").weights.is_empty());
    let range = |g: &Graph| plan(g, "scaled");
    let selected = range(&g);
    // The second filter consumes a scaled input and must not scale twice.
    assert_eq!(
        selected.weights,
        [weights[0], weights[1], weights[3], weights[4], weights[5]].into()
    );
    GroupNorm::Scaled.plan(&g).unwrap();
    let id = g.value(g.outputs()[0]).producer().unwrap();
    let adjusted = selected.adjust(&g, g.node(id)).unwrap();
    assert_eq!(
        adjusted.attr("epsilon").unwrap().as_float(),
        Some(f16::from_bits(1).to_f32())
    );
    assert!(g.node(id).attr("epsilon").is_none());
    let mut exposed = g.clone();
    exposed.add_output(first);
    assert!(range(&exposed).weights.is_empty());
    assert!(range(&residual_norm(true, 8).0).weights.is_empty());
    let mut side = g.clone();
    let x = side.inputs()[0];
    let add = op(&mut side, "Add", &[first, x], &[1, 1, 4, 8], &[]);
    side.add_output(add);
    assert!(range(&side).weights.is_empty());
    g.node_mut(id)
        .attributes_mut()
        .insert("epsilon".into(), Attribute::Float(0.25));
    let adjusted = range(&g).adjust(&g, g.node(id)).unwrap();
    assert_eq!(
        adjusted.attr("epsilon").unwrap().as_float(),
        Some(0.25 / 4096.)
    );
    g.node_mut(id)
        .attributes_mut()
        .insert("epsilon".into(), Attribute::Float(0.));
    assert!(range(&g).weights.is_empty());
    g.node_mut(id)
        .attributes_mut()
        .insert("epsilon".into(), Attribute::Float(1e-12));
    assert!(range(&g).weights.is_empty());
    g.node_mut(id).attributes_mut().remove("epsilon");
    g.node_mut(id)
        .attributes_mut()
        .insert("stash_type".into(), Attribute::Int(10));
    assert!(range(&g).weights.is_empty());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scaled_residual_preserves_above_half_range() {
    let (g, _, _) = residual_norm(false, 8);
    let x: Vec<f32> = (0..32).map(|i| 128. + (i % 4) as f32).collect();
    let constant = run_native_policy(g.clone(), &[&[128.; 32]], None, GroupNorm::Scaled);
    assert!(constant[0].iter().all(|&y| y == 0.), "{constant:?}");
    let out = run_native_policy(g, &[&x], None, GroupNorm::Scaled);
    for (i, &y) in out[0].iter().enumerate() {
        let expected = ((i % 4) as f32 - 1.5) / 1.25f32.sqrt();
        assert!(
            (y - expected).abs() < 0.06,
            "{i} got {y} expected {expected}"
        );
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scaled_spatial_residual_matches_fp32_at_large_magnitudes() {
    // Exercise spatial statistics beyond the small-group centering path.
    // The two branches sum to 1152*x + 1024, peaking above 480,000.
    let (g, _, _) = residual_norm(false, 64);
    let x: Vec<f32> = (0..256).map(|i| (i % 8) as f32 * 120. - 420.).collect();
    let policy = GroupNorm::parse(Some("scaled")).unwrap();
    let out = run_native_policy(g, &[&x], None, policy);
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    for (&actual, &value) in out[0].iter().zip(&x) {
        let expected = value / rms;
        assert!((actual - expected).abs() < 0.005, "{actual} vs {expected}");
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_short_group_norm_preserves_small_differences_on_large_offsets() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [2, 4, 1, 2];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let gain = weight(&mut g, DataType::Float32, &[4], &[1f32; 4]);
    let bias = weight(&mut g, DataType::Float32, &[4], &[0f32; 4]);
    let y = op(
        &mut g,
        "GroupNormalization",
        &[x, gain, bias],
        &shape,
        &[("num_groups", Attribute::Int(4))],
    );
    g.add_output(y);
    // Every input is exactly representable in FP16. The midpoint need not be.
    let values = [
        2048.,
        2050.,
        -2048.,
        -2050.,
        10.,
        10.,
        1.,
        1. + 1. / 1024.,
        16.,
        16.015625,
        32.,
        32.03125,
        64.,
        64.0625,
        128.,
        128.125,
    ];
    let out = run_native_policy(g, &[&values], None, GroupNorm::Half);
    for (group, pair) in values.chunks_exact(2).enumerate() {
        let half_delta = (pair[1] - pair[0]) * 0.5;
        let z = half_delta / (half_delta * half_delta + 1e-5).sqrt();
        for (lane, expected) in [-z, z].into_iter().enumerate() {
            let actual = out[0][group * 2 + lane];
            assert!(
                (actual - expected).abs() < 0.005,
                "group {group} lane {lane}: {actual} vs {expected}, {out:?}"
            );
        }
    }
}

fn image_group_norm() -> Graph {
    image_group_norm_shape([1, 8, 4, 6])
}

fn image_group_norm_shape(shape: [usize; 4]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let scale = weight(
        &mut g,
        DataType::Float32,
        &[8],
        &[1f32, 2., 1., 2., 1., 2., 1., 2.],
    );
    let bias = weight(
        &mut g,
        DataType::Float32,
        &[8],
        &[0f32, 1., 0., 1., 0., 1., 0., 1.],
    );
    let y = op(
        &mut g,
        "GroupNormalization",
        &[x, scale, bias],
        &shape,
        &[("num_groups", Attribute::Int(4))],
    );
    g.add_output(y);
    g
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_image_group_norm_reduces_across_channels_and_pixels() {
    let graph = image_group_norm();
    let input: Vec<f32> = (0..192)
        .map(|i| (i % 48) as f32 - 24. + (i / 48) as f32 * 2.)
        .collect();
    let out = run_native_policy(graph, &[&input], None, GroupNorm::Half);
    let std = ((48f32.powi(2) - 1.) / 12. + 1e-5).sqrt();
    for (i, actual) in out[0].iter().enumerate() {
        let normalized = ((i % 48) as f32 - 23.5) / std;
        let expected = if i % 48 < 24 {
            normalized
        } else {
            normalized * 2. + 1.
        };
        assert!(
            (actual - expected).abs() < 0.01,
            "pixel {i}: {actual} vs {expected}"
        );
    }
}

#[test]
fn short_group_mean_correction_requires_reduced_statistics() {
    for (shape, expected) in [([1, 8, 4, 4], true), ([1, 8, 4, 6], false)] {
        let mut g = image_group_norm_shape(shape);
        let id = g.value(g.outputs()[0]).producer().unwrap();
        let corrected = |g: &Graph| {
            let p = GroupNorm::Half.plan(g).unwrap();
            p.graph
                .program(&p.outputs, &[Float32])
                .unwrap()
                .operations()
                .iter()
                .any(|op| op == "reduce_mean")
        };
        assert_eq!(corrected(&g), expected);
        g.node_mut(id)
            .attributes_mut()
            .insert("stash_type".into(), Attribute::Int(10));
        assert!(!corrected(&g));
    }
}

#[test]
fn group_norm_precision_is_opt_in_and_preserves_explicit_stash() {
    let mut g = image_group_norm();
    let shape = [1, 8, 4, 6];
    let y = g.outputs()[0];
    let id = g.value(y).producer().unwrap();
    assert!(plan(&g).is_err());
    for mode in [GroupNorm::Half, GroupNorm::Scaled] {
        let result = mode.plan(&g).unwrap();
        assert_eq!(result.outputs[0].shape(), shape);
        assert!(g.node(id).attr("stash_type").is_none());
    }
    for stash in [1, 10, 11] {
        g.node_mut(id)
            .attributes_mut()
            .insert("stash_type".into(), Attribute::Int(stash));
        for mode in [GroupNorm::Half, GroupNorm::Scaled] {
            assert_eq!(mode.plan(&g).is_ok(), stash == 10);
            assert_eq!(g.node(id).attr("stash_type").unwrap().as_int(), Some(stash));
        }
    }
}

#[test]
fn invalid_compiler_policy_is_rejected_before_probing_ane() {
    use nxrt_ep_api::{EpConfig, ExecutionProvider};
    let mut provider = crate::AneExecutionProvider::default();
    for (key, setting) in [
        ("allow_fp16_group_norm", "1"),
        ("stabilize_rms", "1"),
        ("stabilize_short_norm", "1"),
        ("stabilize_short_norm", "extended"),
        ("stabilize_attention", "1"),
    ] {
        let config = EpConfig {
            options: [(key.into(), setting.into())].into(),
        };
        assert!(
            provider
                .initialize(&config)
                .unwrap_err()
                .to_string()
                .contains("requires ep.ane.allow_fp16_compute")
        );
    }
    let conflict = EpConfig {
        options: [
            ("require_cached_model".into(), "1".into()),
            ("share_loaded_program".into(), "1".into()),
        ]
        .into(),
    };
    assert!(
        provider
            .initialize(&conflict)
            .unwrap_err()
            .to_string()
            .contains("cannot both be enabled")
    );
    for key in [
        "stabilize_rms",
        "stabilize_short_norm",
        "stabilize_attention",
        "allow_fp16_compute",
        "allow_fp16_group_norm",
        "require_cached_model",
        "share_loaded_program",
    ] {
        let config = EpConfig {
            options: [(key.into(), "true".into())].into(),
        };
        let error = provider.initialize(&config).unwrap_err().to_string();
        assert!(
            error.contains(&format!("ep.ane.{key} to 0"))
                && error.contains(if key == "stabilize_short_norm" {
                    "extended"
                } else {
                    "or 1"
                }),
            "{error}"
        );
    }
}

// Lift the reference's state tensors into one opaque input and successor.
// Only the test author knows the original tensor slots.
fn bundle_source(
    mut g: Graph,
    links: &[(usize, usize)],
) -> Result<nxrt_ir::state::NativeStateGraph> {
    use nxrt_ir::state::{self, BundleField, BundleSpec};
    g.ir_version = Some(14);
    g.set_opset_import(state::DOMAIN, state::VERSION);
    let [prior, next] = ["prior", "next"].map(|name| {
        let id = g.create_named_value(name, DataType::Float32, vec![]);
        g.value_mut(id)
            .set_declared_type(Some(state::bundle_type()));
        id
    });
    let mut read = Vec::new();
    let mut write = vec![Some(prior)];
    let mut fields = Vec::new();
    for &(i, o) in links {
        let id = g.inputs()[i];
        read.push(id);
        write.push(Some(g.outputs()[o]));
        fields.push(BundleField {
            name: format!("field_{i}"),
            dtype: g.value(id).dtype(),
            shape: g.value(id).tensor_shape().unwrap().clone(),
        });
    }
    let spec = BundleSpec {
        schema: "history.v1".into(),
        fields,
    };
    g.retain_inputs(|id| !read.contains(&id));
    g.retain_outputs(|id| !write.contains(&Some(id)));
    for id in g
        .inputs()
        .iter()
        .chain(g.outputs())
        .copied()
        .collect::<Vec<_>>()
    {
        g.value_mut(id).set_name(Some(format!("tensor_{id:?}")));
    }
    g.add_input(prior);
    g.add_output(next);
    for node in [
        Node::new(NodeId(0), "StateRead", vec![Some(prior)], read),
        Node::new(NodeId(0), "StateReplace", write, vec![next]),
    ] {
        let mut node = node.with_domain(state::DOMAIN);
        node.attributes.extend(spec.attributes());
        g.insert_node(node);
    }
    Ok(state::NativeStateGraph::new(g, &[])?)
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn resident_history_and_linear_attention_match_host_feedback() -> Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    use nxrt_session::{
        HostTensorAllocator,
        state::{BundleOwner, FixedBundleBinding, FixedBundleUpload, StateHandle},
    };
    let host = HostTensorAllocator::new(std::sync::Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::new()?,
    ))?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let ep = crate::AneExecutionProvider {
        allow_fp16_compute: true,
        ..Default::default()
    };
    for (g, slot) in [(causal_history(true), 1), (recurrence(1, "gated_delta"), 3)] {
        let layout = |&id| {
            let d = dims(&g, id).unwrap();
            let s = compute_contiguous_strides(&d).unwrap();
            (d, s)
        };
        let inputs = g.inputs().iter().map(layout).collect::<Vec<_>>();
        let outputs = g.outputs().iter().map(layout).collect::<Vec<_>>();
        let source = bundle_source(g.clone(), &[(slot, 1)])?;
        let disabled = crate::AneExecutionProvider::default();
        let owner = BundleOwner::new();
        let choice = nxrt_session::state::FixedBundleProgram::select(
            &source,
            &[&disabled, &ep],
            nxrt_ep_api::state_region::FeedbackCapacity {
                banks: 2,
                lanes: 1,
                max_buffer_bytes: 1 << 20,
            },
            &[FixedBundleBinding {
                input: "prior",
                slot: "history",
                owner: &owner,
            }],
        )?;
        assert_eq!(choice.declines.len(), 1);
        assert!(choice.declines[0].reason.contains("FP16"));
        let mut plan = choice.program.unwrap();
        assert_eq!(plan.provider(), "ane");
        let mut data = inputs
            .iter()
            .map(|(d, _)| vec![0f32; d.iter().product()])
            .collect::<Vec<_>>();
        data[slot].fill(0.125);
        let mut state = plan.seed(&[TensorView::new(
            DevicePtr(data[slot].as_ptr().cast()),
            DataType::Float32,
            &inputs[slot].0,
            &inputs[slot].1,
            DeviceId::cpu(),
        )])?;
        let mut y = vec![0f32; outputs[0].0.iter().product()];
        for step in 0..8 {
            for (i, values) in data.iter_mut().enumerate().filter(|(i, _)| *i != slot) {
                for (j, v) in values.iter_mut().enumerate() {
                    *v = (((j * 7 + i * 5 + step * 3) % 19) as f32 - 9.) / 32.;
                }
            }
            let views = inputs
                .iter()
                .zip(&data)
                .enumerate()
                .filter(|(i, _)| *i != slot)
                .map(|(_, ((d, s), x))| {
                    TensorView::new(
                        DevicePtr(x.as_ptr().cast()),
                        DataType::Float32,
                        d,
                        s,
                        DeviceId::cpu(),
                    )
                })
                .collect::<Vec<_>>();
            let dst = TensorMut::new(
                DevicePtrMut(y.as_mut_ptr().cast()),
                DataType::Float32,
                &outputs[0].0,
                &outputs[0].1,
                DeviceId::cpu(),
            );
            state = plan.stage(&state, &views, &mut [dst])?;
            // The independent host path explicitly reads and feeds back every step.
            let [expected, successor]: [Vec<f32>; 2] = run_native(
                g.clone(),
                &data.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            )
            .try_into()
            .unwrap();
            assert_eq!(y, expected);
            data[slot] = successor;
        }
        let mut history = vec![0f32; data[slot].len()];
        state.read(&mut [TensorMut::new(
            DevicePtrMut(history.as_mut_ptr().cast()),
            DataType::Float32,
            &outputs[1].0,
            &outputs[1].1,
            DeviceId::cpu(),
        )])?;
        assert_eq!(history, data[slot]);
        println!("state={:?} {:?}", inputs[slot].0, plan.storage());
        drop(state);

        // FP16 arithmetic permission does not authorize narrowing a checkpoint.
        let bits = [0x8000_0000u32, 0x7fc0_2345, 1, 0x7f80_0000];
        let payload = bits
            .into_iter()
            .cycle()
            .take(history.len())
            .collect::<Vec<_>>();
        let head = StateHandle::new(plan.seed(&[TensorView::new(
            DevicePtr(payload.as_ptr().cast()),
            DataType::Float32,
            &inputs[slot].0,
            &inputs[slot].1,
            DeviceId::cpu(),
        )])?);
        let limit = plan.storage().state_bytes;
        let cut = head.pin()?.host_checkpoint(&host, limit)?;
        let moved = plan.take_over_checkpoint(
            &head,
            &cut,
            FixedBundleUpload::DeviceOnly { max_bytes: limit },
        )?;
        moved.pin()?.get().read(&mut [TensorMut::new(
            DevicePtrMut(history.as_mut_ptr().cast()),
            DataType::Float32,
            &outputs[1].0,
            &outputs[1].1,
            DeviceId::cpu(),
        )])?;
        assert_eq!(bytemuck::cast_slice::<_, u32>(&history), payload);
    }
    Ok(())
}

mod handoff;

mod fp16_pair {
    use super::*;
    use half::f16;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType::Float16, DeviceId};
    pub(super) fn graph(update: &str) -> Result<nxrt_ir::state::NativeStateGraph> {
        shaped(update, &[1, 16])
    }
    pub(super) fn shaped(
        update: &str,
        shape: &[usize],
    ) -> Result<nxrt_ir::state::NativeStateGraph> {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, a, b, c, d, y] =
            std::array::from_fn(|_| g.create_value(Float16, static_shape(shape.iter().copied())));
        g.set_inputs(vec![b, x, a]);
        g.set_outputs(vec![c, y, d]);
        for (op, left, right, out) in [("Add", x, a, c), (update, c, b, d), ("Add", x, d, y)] {
            g.insert_node(Node::new(
                NodeId(0),
                op,
                vec![Some(left), Some(right)],
                vec![out],
            ));
        }
        bundle_source(g, &[(2, 0), (0, 2)])
    }
    pub(super) fn view(v: &[f16; 16]) -> TensorView<'_> {
        TensorView::new(
            DevicePtr(v.as_ptr().cast()),
            Float16,
            &[1, 16],
            &[16, 1],
            DeviceId::cpu(),
        )
    }
    pub(super) fn out(v: &mut [f16; 16]) -> TensorMut<'_> {
        TensorMut::new(
            DevicePtrMut(v.as_mut_ptr().cast()),
            Float16,
            &[1, 16],
            &[16, 1],
            DeviceId::cpu(),
        )
    }
    pub(super) fn fill(v: f32) -> [f16; 16] {
        [f16::from_f32(v); 16]
    }
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn reordered_slots_borrow_original_surfaces_with_one_free_bank() -> Result<()> {
    use crate::feedback::funding_tests::Books;
    use fp16_pair::{fill, out, view};
    use nxrt_ep_api::state_region::FeedbackCapacity;
    use nxrt_ir::state::{self, BundleField, BundleSpec};
    use nxrt_memory_api::DeviceKey;
    use nxrt_session::state::{
        BundleOwner, FixedBundleBinding, FixedBundleProgram, ResidentTransfer, StateHandle,
    };

    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let mut g = Graph::new();
    g.ir_version = Some(14);
    g.set_opset_import("", 29);
    g.set_opset_import(state::DOMAIN, state::VERSION);
    let dtype = DataType::Float16;
    let shape = static_shape([1, 16]);
    let spec = BundleSpec {
        schema: "accumulator.v1".into(),
        fields: vec![BundleField {
            name: "x".into(),
            dtype,
            shape: shape.clone(),
        }],
    };
    let delta = g.create_named_value("delta", dtype, shape.clone());
    g.add_input(delta);
    for (input, op) in [("first", "Add"), ("second", "Mul")] {
        let [prior, next] = [input.to_owned(), format!("{input}_next")].map(|name| {
            let id = g.create_named_value(name, dtype, vec![]);
            g.value_mut(id)
                .set_declared_type(Some(state::bundle_type()));
            id
        });
        g.add_input(prior);
        g.add_output(next);
        let [x, y] = std::array::from_fn(|_| g.create_value(dtype, shape.clone()));
        g.insert_node(Node::new(
            NodeId(0),
            op,
            vec![Some(x), Some(delta)],
            vec![y],
        ));
        for node in [
            Node::new(NodeId(0), "StateRead", vec![Some(prior)], vec![x]),
            Node::new(
                NodeId(0),
                "StateReplace",
                vec![Some(prior), Some(y)],
                vec![next],
            ),
        ] {
            let mut node = node.with_domain(state::DOMAIN);
            node.attributes.extend(spec.attributes());
            g.insert_node(node);
        }
    }
    let graph = state::NativeStateGraph::new(g, &[])?;
    let books = Books::new(DeviceKey::HOST);
    let mut ep =
        crate::AneExecutionProvider::default().with_feedback_funding(books.funding.clone())?;
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default())?;
    let capacity = FeedbackCapacity {
        banks: 2,
        lanes: 1,
        max_buffer_bytes: 1 << 20,
    };
    let owners = [BundleOwner::new(), BundleOwner::new()];
    let a = FixedBundleBinding {
        input: "first",
        slot: "left",
        owner: &owners[0],
    };
    let b = FixedBundleBinding {
        input: "second",
        slot: "right",
        owner: &owners[1],
    };
    let mut source = FixedBundleProgram::select(&graph, &[&ep], capacity, &[a, b])?
        .program
        .unwrap();
    let prepared = source.prepared().unwrap();
    let mut target = prepared.bind(
        capacity,
        &[
            FixedBundleBinding {
                input: "first",
                ..b
            },
            FixedBundleBinding {
                input: "second",
                ..a
            },
        ],
    )?;
    let head = StateHandle::new(source.seed(&[view(&fill(3.)), view(&fill(7.))])?);
    let old = head.pin()?;
    let shared = target.try_share(&old)?.expect("two reordered slots");
    let read = |pin: &nxrt_session::state::VersionPin<nxrt_session::state::FixedBundleVersion>| -> Result<_> {
        let (mut x, mut y) = (fill(0.), fill(0.));
        pin.get().read(&mut [out(&mut x), out(&mut y)])?;
        Ok((x, y))
    };
    assert_eq!(read(&shared)?, (fill(7.), fill(3.)));
    let back = source.try_share(&shared)?.unwrap();
    assert_eq!(read(&back)?, (fill(3.), fill(7.)));
    drop((shared, back, source));
    let neighbor = target.seed(&[view(&fill(0.)), view(&fill(0.))])?;
    assert_eq!(target.availability()?.unwrap().free_banks, 1);
    let host = nxrt_session::HostTensorAllocator::standalone();
    let step = target.plan_step(head.reserve(old.version())?)?;
    assert_eq!(step.transfer(), ResidentTransfer::Shared { bytes: 64 });
    let pending = step.submit(&host, Default::default(), &[view(&fill(2.))])?;
    // A different receiver replaces the bank's cached peer while the
    // first submission still owns its mapped request. Drop both programs
    // and finish in reverse order with different input permutations.
    {
        let mut sibling = prepared.bind(capacity, &[a, b])?;
        let branch = old.fork();
        let second = sibling
            .plan_step(branch.reserve(&branch.version()?)?)?
            .submit(&host, Default::default(), &[view(&fill(4.))])?;
        drop((target, sibling));
        let independent = second.finish(&mut [])?.publish()?;
        assert_eq!(read(&independent)?, (fill(7.), fill(28.)));
    }
    let committed = pending.finish(&mut [])?.publish()?;
    assert_eq!(read(&committed)?, (fill(9.), fill(6.)));
    assert_eq!(read(&old)?, (fill(3.), fill(7.)));
    let mut resumed = prepared.bind(capacity, &[a, b])?;
    let step = resumed.plan_step(head.reserve(committed.version())?)?;
    assert_eq!(step.transfer(), ResidentTransfer::Shared { bytes: 64 });
    let next = step
        .stage(&host, Default::default(), &[view(&fill(2.))], &mut [])?
        .publish()?;
    assert_eq!(read(&next)?, (fill(8.), fill(18.)));
    drop((next, committed, head, old, neighbor, resumed));
    books.check(0);
    Ok(())
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn fixed_banks_cross_compiled_transitions_under_one_authority() -> Result<()> {
    use crate::feedback::funding_tests::Books;
    use fp16_pair::{fill, graph, out, view};
    use nxrt_ep_api::state_region::FeedbackCapacity;
    use nxrt_memory_api::DeviceKey;
    use nxrt_session::state::{
        BundleOwner, FixedBundleBinding, FixedBundleProgram, FixedBundleUpload, ResidentTransfer,
        ResidentTransferLimits, StateConflict, StateHandle,
    };
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let owner = BundleOwner::new();
    let bindings = [FixedBundleBinding {
        input: "prior",
        slot: "pair",
        owner: &owner,
    }];
    let compile = |op, books: &Books| -> Result<FixedBundleProgram> {
        let mut ep =
            crate::AneExecutionProvider::default().with_feedback_funding(books.funding.clone())?;
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default())?;
        let capacity = FeedbackCapacity {
            banks: 2,
            lanes: 1,
            max_buffer_bytes: 1 << 20,
        };
        Ok(
            FixedBundleProgram::select(&graph(op)?, &[&ep], capacity, &bindings)?
                .program
                .unwrap(),
        )
    };
    let books = Books::new(DeviceKey::HOST);
    let mut add = compile("Add", &books)?;
    let mut mul = compile("Mul", &books)?;
    let total = [add.storage(), mul.storage()]
        .iter()
        .map(|s| s.bank_bytes + s.staging_bytes)
        .sum();
    books.limit(total);
    let head = StateHandle::new(add.seed(&[view(&fill(1.)), view(&fill(4.))])?);
    let mut y = fill(0.);
    let ticket = head.reserve(&head.version()?)?;
    let seed = add.stage(ticket.base().get(), &[view(&fill(2.))], &mut [out(&mut y)])?;
    ticket.publish(seed)?;
    assert_eq!(y, fill(9.));
    let old = head.pin()?;
    // Even an identical consumer has to respect physical funding isolation.
    let other = Books::new(DeviceKey::HOST);
    let mut isolated = compile("Mul", &other)?;
    let free = isolated.availability()?;
    assert!(isolated.try_share(&old)?.is_none());
    assert_eq!(isolated.availability()?, free);
    let allocator = nxrt_session::HostTensorAllocator::standalone();
    let host = old.host_checkpoint(&allocator, 64)?;
    let copied = isolated.replicate(&host, FixedBundleUpload::DeviceOnly { max_bytes: 64 })?;
    let mut expected_y = fill(0.);
    let reference = isolated.stage(
        copied.get(),
        &[view(&fill(2.))],
        &mut [out(&mut expected_y)],
    )?;
    let (mut expected_a, mut expected_b) = (fill(0.), fill(0.));
    reference.read(&mut [out(&mut expected_a), out(&mut expected_b)])?;
    assert_eq!(
        (expected_a, expected_b, expected_y),
        (fill(5.), fill(35.), fill(37.))
    );
    drop(reference);
    let limits = ResidentTransferLimits {
        host_staging: 64,
        device_inputs: 64,
    };
    let ticket = head.reserve(old.version())?;
    let step = isolated.plan_step(ticket)?;
    assert_eq!(
        step.transfer(),
        ResidentTransfer::ViaHost {
            bytes_per_direction: 64,
            peak_staging_bytes: 64
        }
    );
    let busy = step
        .stage(&allocator, limits, &[view(&fill(2.))], &mut [out(&mut y)])
        .err()
        .unwrap();
    assert!(busy.to_string().contains("2 free banks"), "{busy}");
    // The independent copy already occupies the input bank. Only the
    // successor needs space. No upload or Host staging is admitted.
    let ticket = head.reserve(old.version())?;
    let cancel = ticket.cancellation();
    let recover = isolated.plan_step_from_replica(ticket, &copied)?;
    assert_eq!(recover.transfer(), ResidentTransfer::Shared { bytes: 64 });
    let pending = recover.submit(&allocator, Default::default(), &[view(&fill(2.))])?;
    drop(copied);
    let ready = pending.finish(&mut [out(&mut y)])?;
    assert_eq!(y, expected_y);
    cancel.cancel();
    assert!(matches!(
        ready.publish(),
        Err(nxrt_session::SessionError::StateConflict(
            StateConflict::Cancelled
        ))
    ));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    assert_eq!(isolated.availability()?, free);
    // Retry after capacity returns. Discarding the completed destination
    // step must leave the old program and writer usable.
    let private = isolated.plan_step(head.reserve(old.version())?)?.stage(
        &allocator,
        limits,
        &[view(&fill(2.))],
        &mut [out(&mut y)],
    )?;
    assert_eq!(y, expected_y);
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    drop((private, isolated));
    other.check(0);
    // A caller that distrusts the old bank can bypass an otherwise
    // compatible sharing path. Commit one independent fork from Host.
    let branch = old.fork();
    let initial = branch.pin()?;
    let saved = initial.host_checkpoint(&allocator, 64)?;
    let recover = mul.plan_step_from_checkpoint(branch.reserve(initial.version())?, &saved)?;
    assert_eq!(
        recover.transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 64 }
    );
    let candidate = recover.stage(
        &allocator,
        ResidentTransferLimits {
            host_staging: 0,
            device_inputs: 64,
        },
        &[view(&fill(2.))],
        &mut [out(&mut y)],
    )?;
    assert!(std::ptr::eq(branch.pin()?.get(), initial.get()));
    let commit = candidate.publish()?;
    let (mut a, mut b) = (fill(0.), fill(0.));
    commit.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (expected_a, expected_b, expected_y));
    assert_eq!(commit.version().epoch(), 1);
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    drop((commit, saved, initial, branch));
    // The target has room for one successor but no additional input.
    let neighbor = mul.seed(&[view(&fill(0.)), view(&fill(1.))])?;
    assert_eq!(mul.availability()?.unwrap().free_banks, 1);
    // Finish a real asynchronous write before the caller cancels. A
    // retry must replace the output and state together using the sole
    // free bank, without reading the old ordinary output as an input.
    {
        let branch = old.fork();
        let initial = branch.pin()?;
        let limits = ResidentTransferLimits {
            host_staging: 32,
            device_inputs: 0,
        };
        let mut outputs = [allocator.zeros(nxrt_ir::DataType::Float16, vec![1, 16])?];
        let ticket = branch.reserve(initial.version())?;
        let cancel = ticket.cancellation();
        let ready = mul
            .plan_step(ticket)?
            .submit_preserving(&allocator, limits, &[view(&fill(3.))], &mut outputs)?
            .finish()?;
        cancel.cancel();
        assert!(matches!(
            ready.publish(),
            Err(nxrt_session::SessionError::StateConflict(
                StateConflict::Cancelled
            ))
        ));
        assert!(std::ptr::eq(branch.pin()?.get(), initial.get()));
        assert_eq!(outputs[0].try_as_host_bytes()?, &[0; 32]);
        let committed = mul
            .plan_step(branch.reserve(initial.version())?)?
            .stage_preserving(&allocator, limits, &[view(&fill(2.))], &mut outputs)?
            .publish()?;
        committed.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b), (expected_a, expected_b));
        assert_eq!(
            outputs[0].try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&expected_y)
        );
    }
    assert_eq!(mul.availability()?.unwrap().free_banks, 1);
    let ticket = head.reserve(old.version())?;
    let receipt = ticket.receipt();
    let discarded =
        mul.plan_step(ticket)?
            .submit(&allocator, Default::default(), &[view(&fill(3.))])?;
    let drain = discarded
        .cancel_into_drain()
        .ok()
        .expect("movable ANE wait");
    assert_eq!(
        receipt.outcome(),
        Some(&nxrt_session::state::WriteOutcome::Aborted)
    );
    let ticket = head.reserve(old.version())?;
    drain.wait()?;
    let cancel = ticket.cancellation();
    let step = mul.plan_step(ticket)?;
    assert_eq!(step.transfer(), ResidentTransfer::Shared { bytes: 64 });
    let cancelled = step.submit(&allocator, Default::default(), &[view(&fill(3.))])?;
    cancel.cancel();
    let ticket = head.reserve(old.version())?;
    // A replacement owns this epoch before the old submission retires.
    y = fill(-1.);
    assert!(matches!(
        cancelled.finish(&mut [out(&mut y)]),
        Err(nxrt_session::SessionError::StateConflict(
            StateConflict::Cancelled
        ))
    ));
    assert_eq!(y, fill(-1.));
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    let pending =
        mul.plan_step(ticket)?
            .submit(&allocator, Default::default(), &[view(&fill(2.))])?;
    assert!(std::ptr::eq(head.pin()?.get(), old.get()));
    pending.finish(&mut [out(&mut y)])?.publish()?;
    let (mut a, mut b) = (fill(0.), fill(0.));
    head.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (expected_a, expected_b, expected_y));
    assert_eq!(head.version()?.epoch(), 2);
    let back = add.try_share(&head.pin()?)?.expect("reverse direction");
    let resumed = add.take_over_replica(&head, &back)?;
    drop((back, neighbor));
    let ticket = resumed.reserve(&resumed.version()?)?;
    let next = add.stage(ticket.base().get(), &[view(&fill(1.))], &mut [out(&mut y)])?;
    assert_eq!(ticket.publish(next)?.epoch(), 3);
    resumed.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (fill(6.), fill(41.), fill(42.)));
    old.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(3.), fill(7.)));
    books.check(total);
    drop((old, resumed, add, mul));
    books.check(0);
    Ok(())
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn opaque_fp16_fields_share_one_publication() -> Result<()> {
    use fp16_pair::{fill, out, view};
    use half::f16;
    use nxrt_ep_api::state_region::FeedbackAvailability;
    use nxrt_ir::DataType::Float16;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let source = fp16_pair::graph("Add")?;
    let books = crate::feedback::funding_tests::Books::new(nxrt_memory_api::DeviceKey::HOST);
    let mut ep =
        crate::AneExecutionProvider::default().with_feedback_funding(books.funding.clone())?;
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default())?;
    let mut capacity = nxrt_ep_api::state_region::FeedbackCapacity {
        banks: 2,
        lanes: 1,
        // The logical tuple fits. The mandatory surfaces do not.
        max_buffer_bytes: 4096,
    };
    use nxrt_session::state::{FixedBundleProgram, FixedBundleUpload};
    let upload = FixedBundleUpload::KeepHost { max_bytes: 64 };
    let cpu = nxrt_ep_cpu::CpuExecutionProvider::new()?;
    let owner = nxrt_session::state::BundleOwner::new();
    let bindings = [nxrt_session::state::FixedBundleBinding {
        input: "prior",
        slot: "pair",
        owner: &owner,
    }];
    let declined = FixedBundleProgram::select(&source, &[&cpu, &ep], capacity, &bindings)?;
    assert!(declined.program.is_none());
    assert_eq!(declined.declines.len(), 2);
    assert!(declined.declines[1].reason.contains("budget"));
    books.check(0);
    capacity.max_buffer_bytes = 1 << 20;
    let mut plan = FixedBundleProgram::select(&source, &[&ep], capacity, &bindings)?
        .program
        .unwrap();
    assert_eq!(plan.storage().state_bytes, 64);
    let prepared = plan.prepared().expect("reusable ANE projection");
    let storage = plan.storage();
    let bank = storage.bank_bytes / storage.banks;
    let total = storage.bank_bytes + storage.staging_bytes;
    books.check(total);
    let head =
        nxrt_session::state::StateHandle::new(plan.seed(&[view(&fill(1.)), view(&fill(4.))])?);
    let abandoned = plan.submit(head.pin()?.get(), &[view(&fill(3.))])?;
    assert!(abandoned.wait_timeout(std::time::Duration::from_secs(5)));
    abandoned.discard()?;
    let mut y = fill(0.);
    let (mut a, mut b) = (fill(0.), fill(0.));
    for (expected, before) in [(9., (1., 4.)), (14., (3., 7.))] {
        let ticket = head.reserve(&head.version()?)?;
        let candidate = plan
            .submit(ticket.base().get(), &[view(&fill(2.))])?
            .finish(&mut [out(&mut y)])?;
        head.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b), (fill(before.0), fill(before.1)));
        ticket.publish(candidate)?;
        assert_eq!(y, fill(expected));
    }
    assert_eq!(head.version()?.epoch(), 2);
    drop(plan);
    books.check(bank);
    head.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(5.), fill(12.)));

    use nxrt_session::{
        ExecutionProviderOrder, HostTensorAllocator,
        state::{InvocationSession, SlotBinding, StateConflict},
    };
    use std::sync::Arc;
    let cpu = Arc::new(cpu);
    let host = HostTensorAllocator::new(cpu.clone())?;
    let old = head.pin()?;
    assert!(old.host_standby().is_none());
    assert!(old.host_checkpoint(&host, 63).is_err());
    let cut = old.host_checkpoint(&host, 64)?;
    // With a single old pin, the last bank of the replacement plan is
    // one byte too expensive. Unwind all partial grants, then retry.
    books.limit(bank + total - 1);
    let refused = FixedBundleProgram::select(&source, &[&ep], capacity, &bindings)
        .err()
        .unwrap();
    assert!(refused.to_string().contains("cannot reserve"), "{refused}");
    books.check(bank);
    let refused = prepared.bind(capacity, &bindings).err().unwrap();
    assert!(refused.to_string().contains("cannot reserve"), "{refused}");
    books.check(bank);
    books.limit(bank + total);
    drop(ep);
    let mut next = prepared.bind(capacity, &bindings)?;
    let slots = |free_banks, free_lanes| {
        Some(FeedbackAvailability {
            free_banks,
            free_lanes,
        })
    };
    assert_eq!(next.availability()?, slots(2, 1));
    assert!(next.submit(old.get(), &[view(&fill(2.))]).is_err());
    books.check(bank + total);
    println!("feedback bytes: {storage:?}, overlap={}", bank + total);
    assert!(
        next.take_over_checkpoint(&head, &cut, FixedBundleUpload::KeepHost { max_bytes: 63 })
            .is_err()
    );
    assert_eq!(head.version()?, *old.version());
    // One bank belongs to an unrelated request. The other already
    // contains the exact recovery cut. A fresh upload cannot fit.
    let neighbor = next.seed(&[view(&fill(3.)), view(&fill(-2.))])?;
    assert_eq!(next.availability()?, slots(1, 1));
    // A Host upload would consume the only bank needed by the successor.
    // The original program is gone. Use its pinned bank directly.
    let shared = next.try_share(&old)?.expect("same compiled projection");
    assert_eq!(shared.version(), old.version());
    assert_eq!(next.availability()?, slots(1, 1));
    let staged = next.stage(shared.get(), &[view(&fill(2.))], &mut [out(&mut y)])?;
    assert_eq!(y, fill(21.));
    drop(staged);
    let pending = next.submit(shared.get(), &[view(&fill(2.))])?;
    drop(shared);
    assert_eq!(next.availability()?, slots(0, 0));
    let successor = pending.finish(&mut [out(&mut y)])?;
    successor.read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (fill(7.), fill(19.), fill(21.)));
    assert_eq!(head.version()?, *old.version());
    drop(successor);
    assert_eq!(next.availability()?, slots(1, 1));
    books.check(bank + total);
    let replica = next.replicate(&cut, upload)?;
    assert_eq!(next.availability()?, slots(0, 1));
    assert!(next.try_share(&old)?.is_some());
    assert_eq!(next.availability()?, slots(0, 1));
    let busy = next
        .take_over_checkpoint(&head, &cut, upload)
        .err()
        .unwrap();
    assert!(busy.to_string().contains("pinned"), "{busy}");
    assert_eq!(head.version()?, *cut.version());
    let moved = next.take_over_replica(&head, &replica)?;
    assert_eq!(next.availability()?, slots(0, 1));
    assert!(std::ptr::eq(moved.pin()?.get(), replica.get()));
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(moved.version()?, *old.version());
    moved.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(5.), fill(12.)));

    // No second readback. Continue from the same cut on a normal Host
    // invocation and upload its successor into the resident program.
    let host_head = cut.take_over_fixed(&moved)?;
    assert_eq!(moved.version(), Err(StateConflict::Revoked));
    // A Host round trip at the same epoch can reuse that very bank.
    let resumed = next.take_over_replica(&host_head, &replica)?;
    assert_eq!(host_head.version(), Err(StateConflict::Revoked));
    assert!(std::ptr::eq(resumed.pin()?.get(), replica.get()));
    let host_head = cut.take_over_fixed(&resumed)?;
    neighbor.read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(3.), fill(-2.)));
    books.check(bank + total);
    drop((neighbor, replica));
    assert_eq!(next.availability()?, slots(2, 1));
    let graph = source.graph();
    let name = |id| graph.value(id).name.as_deref().unwrap();
    let input = name(graph.inputs()[0]);
    let output = name(graph.outputs()[0]);
    let mut invocation = InvocationSession::new(
        graph.clone(),
        Arc::new(nxrt_loader::WeightStore::new()),
        ExecutionProviderOrder::new(cpu),
        &[("prior", owner.clone())],
    )?
    .bind_slots(&[SlotBinding {
        input: "prior",
        slot: "pair",
        successor: Some("next"),
    }])?;
    let x = host.from_raw(Float16, vec![1, 16], bytemuck::cast_slice(&fill(2.)))?;
    // Feed the ordinary ANE output and both successor fields to the CPU
    // graph without binding a caller buffer or publishing an intermediate.
    {
        use nxrt_session::state::{ResidentTransferLimits, TensorLink};
        let branch = cut.fork();
        let base = branch.pin()?;
        assert_eq!(next.host_return_bytes()?, 96);
        let limits = ResidentTransferLimits {
            host_staging: 96,
            device_inputs: 64,
        };
        let ticket = branch.reserve(base.version())?;
        let receipt = ticket.receipt();
        let submitted =
            next.plan_step_from_host(ticket)?
                .submit_to_host(&host, limits, &[view(&fill(2.))])?;
        assert_eq!(next.availability()?, slots(0, 0));
        let staged = submitted.finish()?;
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(
            staged.inspect()?[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(21.))
        );
        let final_step = staged.then(&mut invocation, &[TensorLink { output, input }], &[])?;
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let result = final_step.publish()?;
        assert_eq!(result.state.version().epoch(), 1);
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(68.))
        );
        let fields = result.state.get().get("pair")?.export_fields()?;
        assert_eq!(fields.len(), 2);
        for ((_, tensor), expected) in fields.iter().zip([28., 47.]) {
            assert_eq!(
                tensor.try_as_host_bytes()?,
                bytemuck::cast_slice::<_, u8>(&fill(expected))
            );
        }
        assert_eq!(host_head.version()?, *cut.version());
        books.check(bank + total);
    }
    // Direct link: only the initial seed, first input and final result
    // cross the Host boundary. Both producer leases survive until retirement.
    {
        use crate::feedback::funding_tests::take_traffic;
        use nxrt_session::state::{ResidentTransferLimits, TensorLink};
        books.limit(bank + total * 2);
        let mut peer = prepared.bind(capacity, &bindings)?;
        let branch = cut.fork();
        let base = branch.pin()?;
        let start = |next: &mut FixedBundleProgram| -> Result<_> {
            let ticket = branch.reserve(base.version())?;
            let receipt = ticket.receipt();
            let first = next.plan_step_from_host(ticket)?.submit(
                &host,
                ResidentTransferLimits {
                    host_staging: 0,
                    device_inputs: 64,
                },
                &[view(&fill(2.))],
            )?;
            Ok((first, receipt))
        };
        let links = [TensorLink { output, input }];
        // The producer occupies this instance's only lane. Staging just
        // the ordinary frame must release it before the second dispatch.
        // Across funding domains the bank also needs an exact bridge.
        let other = crate::feedback::funding_tests::Books::new(nxrt_memory_api::DeviceKey::HOST);
        let mut other_ep =
            crate::AneExecutionProvider::default().with_feedback_funding(other.funding.clone())?;
        nxrt_ep_api::ExecutionProvider::initialize(&mut other_ep, &Default::default())?;
        let mut independent =
            FixedBundleProgram::select(&source, &[&other_ep], capacity, &bindings)?
                .program
                .unwrap();
        other.check(total);
        let held = independent.seed(&[view(&fill(1.)), view(&fill(4.))])?;
        let (first, receipt) = start(&mut next)?;
        take_traffic();
        let err = first
            .then_with_fallback(
                &mut independent,
                &links,
                &host,
                ResidentTransferLimits {
                    host_staging: 96,
                    device_inputs: 96,
                },
            )
            .err()
            .unwrap();
        assert!(err.to_string().contains("2 free banks"), "{err}");
        assert!(receipt.outcome().is_some());
        assert_eq!(take_traffic(), Default::default());
        drop(held);

        for (shared, bytes) in [(true, 32), (false, 96)] {
            for (host_staging, device_inputs) in
                [(bytes - 1, bytes), (bytes, bytes - 1), (bytes, bytes)]
            {
                let (first, receipt) = start(&mut next)?;
                take_traffic();
                let target = if shared { &mut next } else { &mut independent };
                let linked = first.then_with_fallback(
                    target,
                    &links,
                    &host,
                    ResidentTransferLimits {
                        host_staging,
                        device_inputs,
                    },
                );
                let copies = take_traffic();
                if host_staging < bytes || device_inputs < bytes {
                    let err = linked.err().unwrap();
                    assert!(
                        err.to_string()
                            .contains(&format!("{bytes} Host staging bytes")),
                        "{err}"
                    );
                    assert_eq!(copies, Default::default());
                    assert!(receipt.outcome().is_some());
                } else {
                    let (second, cost) = linked?;
                    let state = if shared { 0 } else { 64 };
                    assert_eq!(
                        (copies.seed, copies.read, copies.input, copies.output),
                        (state, state, 32, 32)
                    );
                    assert_eq!(
                        (
                            cost.shared_bytes,
                            cost.readback_bytes,
                            cost.upload_bytes,
                            cost.peak_staging_bytes
                        ),
                        (64 - state, bytes, bytes, bytes)
                    );
                    let ready = second.finish(&mut [out(&mut y)])?;
                    assert!(receipt.outcome().is_none());
                    assert_eq!(y, fill(68.));
                    drop(ready);
                }
                assert_eq!(next.availability()?, slots(2, 1));
                assert_eq!(independent.availability()?, slots(2, 1));
                assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
            }
        }
        drop(independent);
        other.check(0);
        let (first, receipt) = start(&mut next)?;
        let second = first.then_resident(&mut peer, &links)?;
        let drain = second
            .cancel_into_drain()
            .unwrap_or_else(|_| panic!("expected movable ANE drain"));
        assert!(receipt.outcome().is_some());
        assert_eq!(next.availability()?, slots(1, 0));
        assert_eq!(peer.availability()?, slots(1, 0));
        drain.wait()?;
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(peer.availability()?, slots(2, 1));
        // Reject the final output budget without reading anything,
        // release both programs and retry from the unchanged Host pin.
        let (first, receipt) = start(&mut next)?;
        let second = first.then_resident(&mut peer, &links)?;
        take_traffic();
        let err = second.finish_named(&host, 31).err().unwrap();
        assert!(err.to_string().contains("32 Host bytes"), "{err}");
        assert_eq!(take_traffic(), Default::default());
        assert!(receipt.outcome().is_some());
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(peer.availability()?, slots(2, 1));
        take_traffic();
        let (first, receipt) = start(&mut next)?;
        let (second, cost) =
            first.then_with_fallback(&mut peer, &links, &host, Default::default())?;
        assert_eq!(
            (
                cost.shared_bytes,
                cost.readback_bytes,
                cost.upload_bytes,
                cost.peak_staging_bytes
            ),
            (96, 0, 0, 0)
        );
        assert_eq!(next.availability()?, slots(1, 0));
        assert_eq!(peer.availability()?, slots(1, 0));
        let final_step = second.finish_named(&host, 32)?;
        let copied = take_traffic();
        assert_eq!(
            (copied.seed, copied.read, copied.input, copied.output),
            (64, 0, 32, 32)
        );
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(peer.availability()?, slots(1, 1));
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let final_step = final_step.with_host_standby(&host, 64)?;
        assert_eq!(take_traffic().read, 64);
        drop(peer);
        let (writer, result) = final_step.publish_to_fixed()?;
        assert_eq!(result.state.version().epoch(), 1);
        assert_eq!(branch.version(), Err(StateConflict::Revoked));
        result.state.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b), (fill(28.), fill(47.)));
        assert_eq!(result.outputs.len(), 1);
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(68.))
        );
        // Drop the last device state owner before resuming on CPU. The
        // committed result supplies the exact next input and recovery cut.
        let standby = result.state.host_standby().unwrap();
        let resumed = standby.take_over_fixed(&writer)?;
        drop((writer, result.state));
        books.check(bank + total);
        take_traffic();
        let frame = result.outputs[output].as_tensor().unwrap();
        let resumed = invocation
            .stage(resumed.reserve(standby.version())?, &[(input, frame)])?
            .publish()?;
        assert_eq!(resumed.state.version().epoch(), 2);
        assert_eq!(
            resumed.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(211.))
        );
        assert_eq!(take_traffic(), Default::default());
        books.check(bank + total);
        books.limit(bank + total);
    }
    // Transfer only the ordinary result between two fixed instances.
    // A state round trip cannot fit either edge's allowance.
    {
        use crate::feedback::funding_tests::take_traffic;
        use nxrt_session::state::{ResidentTransfer, ResidentTransferLimits, TensorLink};
        books.limit(bank + total * 2);
        let mut peer = prepared.bind(capacity, &bindings)?;
        let branch = cut.fork();
        let base = branch.pin()?;
        let ticket = branch.reserve(base.version())?;
        let receipt = ticket.receipt();
        assert_eq!(next.host_output_bytes()?, 32);
        take_traffic();
        let first = next
            .plan_step_from_host(ticket)?
            .submit_for_link(
                &host,
                ResidentTransferLimits {
                    host_staging: 32,
                    device_inputs: 64,
                },
                &[view(&fill(2.))],
            )?
            .finish()?;
        let copied = take_traffic();
        assert_eq!(
            (copied.seed, copied.read, copied.input, copied.output),
            (64, 0, 32, 32)
        );
        assert_eq!(next.availability()?, slots(1, 1));
        let second = first.with_fixed(
            &mut peer,
            &[TensorLink { output, input }],
            &[],
            |step, inputs| -> Result<_> {
                let ResidentTransfer::Mixed(cost) = step.transfer() else {
                    panic!("expected the ANE bank and a linked frame")
                };
                assert_eq!(
                    (
                        cost.shared_bytes,
                        cost.readback_bytes,
                        cost.upload_bytes,
                        cost.peak_staging_bytes
                    ),
                    (64, 0, 32, 0)
                );
                Ok(step.submit(
                    &host,
                    ResidentTransferLimits {
                        host_staging: 0,
                        device_inputs: 32,
                    },
                    inputs,
                )?)
            },
        )?;
        // The peer's outstanding submission must keep the borrowed bank
        // after the intermediate result and Host views have dropped.
        assert_eq!(next.availability()?, slots(1, 1));
        assert_eq!(peer.availability()?, slots(1, 0));
        let final_step = second.finish(&mut [out(&mut y)])?;
        let copied = take_traffic();
        assert_eq!(
            (copied.seed, copied.read, copied.input, copied.output),
            (0, 0, 32, 32)
        );
        assert_eq!(next.availability()?, slots(2, 1));
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let (writer, result) = final_step.publish_to_fixed()?;
        assert_eq!(result.version().epoch(), 1);
        result.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b, y), (fill(28.), fill(47.), fill(68.)));
        drop((writer, result, peer));
        books.check(bank + total);
        books.limit(bank + total);
    }
    // Link ordinary tensors both ways. The ANE submission must own every
    // in-flight input after the CPU result and scoped views go away.
    {
        use nxrt_session::state::{ResidentTransfer, ResidentTransferLimits, TensorLink};
        let branch = cut.fork();
        let base = branch.pin()?;
        let ticket = branch.reserve(base.version())?;
        let receipt = ticket.receipt();
        let links = [TensorLink { output, input }];
        let first = invocation.stage(ticket, &[(input, &x)])?;
        let pending = first.with_fixed(&mut next, &links, &[], |step, inputs| -> Result<_> {
            assert_eq!(
                step.transfer(),
                ResidentTransfer::Checkpoint { upload_bytes: 96 }
            );
            Ok(step.submit_to_host(
                &host,
                ResidentTransferLimits {
                    host_staging: 96,
                    device_inputs: 96,
                },
                inputs,
            )?)
        })?;
        assert_eq!(next.availability()?, slots(0, 0));
        let encoded = pending.finish()?;
        assert_eq!(next.availability()?, slots(2, 1));
        assert_eq!(
            encoded.inspect()?[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(68.))
        );
        let final_step = encoded.then(&mut invocation, &links, &[])?;
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let result = final_step.publish()?;
        assert_eq!(result.state.version().epoch(), 1);
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(211.))
        );
        let fields = result.state.get().get("pair")?.export_fields()?;
        assert_eq!(fields.len(), 2);
        for ((_, tensor), expected) in fields.iter().zip([96., 143.]) {
            assert_eq!(
                tensor.try_as_host_bytes()?,
                bytemuck::cast_slice::<_, u8>(&fill(expected))
            );
        }
        books.check(bank + total);
    }
    // A CPU → ANE → ANE → CPU chain on a fork uses a single Host
    // reservation. The upload and both device results remain private.
    {
        use nxrt_session::state::{ResidentTransfer, ResidentTransferLimits, WriteOutcome};
        let branch = cut.fork();
        let base = branch.pin()?;
        let ticket = branch.reserve(base.version())?;
        let receipt = ticket.receipt();
        let stage = invocation
            .stage(ticket, &[(input, &x)])?
            .plan_fixed(&mut next)?;
        assert_eq!(
            stage.transfer(),
            ResidentTransfer::Checkpoint { upload_bytes: 64 }
        );
        let pending = stage.submit(
            &host,
            ResidentTransferLimits {
                host_staging: 0,
                device_inputs: 64,
            },
            &[view(&fill(2.))],
        )?;
        assert_eq!(next.availability()?, slots(0, 0));
        let first = pending.finish(&mut [out(&mut y)])?;
        assert_eq!(y, fill(30.));
        assert_eq!(next.availability()?, slots(1, 1));
        let stage = first.plan_fixed(&mut next)?;
        assert_eq!(stage.transfer(), ResidentTransfer::Shared { bytes: 64 });
        let last = stage.stage(
            &host,
            Default::default(),
            &[view(&fill(2.))],
            &mut [out(&mut y)],
        )?;
        assert_eq!(y, fill(41.));
        let pending = last
            .into_host(&host, 64)?
            .then(&mut invocation, &[], &[(input, &x)])?;
        assert_eq!(next.availability()?, slots(2, 1));
        assert!(receipt.outcome().is_none());
        assert!(std::ptr::eq(base.get(), branch.pin()?.get()));
        let result = pending.publish()?;
        assert_eq!(result.state.version().epoch(), 1);
        assert_eq!(
            receipt.outcome(),
            Some(&WriteOutcome::Published(branch.version()?))
        );
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(54.))
        );
        assert_eq!(host_head.version()?, *cut.version());
        books.check(bank + total);
    }
    let result = invocation.run(host_head.reserve(cut.version())?, &[(input, &x)])?;
    assert_eq!(
        result.outputs[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(21.))
    );
    assert_eq!(result.state.version().epoch(), 3);
    let restored = next.take_over_host(&host_head, &result.state, upload)?;
    assert!(std::ptr::eq(
        restored.pin()?.host_standby().unwrap().get(),
        result.state.get()
    ));
    assert_eq!(host_head.version(), Err(StateConflict::Revoked));
    assert_eq!(restored.version()?, *result.state.version());
    assert!(cut.take_over_fixed(&restored).is_err());
    let ticket = restored.reserve(result.state.version())?;
    let candidate = next.stage(ticket.base().get(), &[view(&fill(2.))], &mut [out(&mut y)])?;
    assert_eq!(
        ticket
            .publish(candidate.with_host_standby(&host, 64)?)?
            .epoch(),
        4
    );
    assert_eq!(y, fill(30.));
    old.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(5.), fill(12.)));
    let cancelled = restored.reserve(&restored.version()?)?;
    let pending = next.submit(cancelled.base().get(), &[view(&fill(9.))])?;
    drop(cancelled);
    let drain = pending
        .try_into_drain()
        .unwrap_or_else(|_| panic!("ANE refused drain transfer"));
    // A different caller can recover the published pair from the head,
    // even without the original writer's receipt or another device read.
    let standby = restored.pin()?.host_standby().unwrap();
    assert_eq!(next.availability()?, slots(0, 0));
    // Even with all device resources busy, Host can stage from standby.
    // A late cancellation leaves the ANE writer and its checkpoint live.
    let retry = restored.reserve(standby.version())?;
    let cancel = retry.cancellation();
    let trial = invocation.stage_from_fixed(retry, &standby, &[(input, &x)])?;
    assert_eq!(
        trial.inspect()?[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(41.))
    );
    cancel.cancel();
    assert!(matches!(
        trial.publish_to_host(),
        Err(nxrt_session::SessionError::StateConflict(
            StateConflict::Cancelled
        ))
    ));
    assert_eq!(restored.version()?, *standby.version());
    assert_eq!(next.availability()?, slots(0, 0));
    // Export a separate Host cut while the cancelled submission still
    // holds the lane. Its CPU branch can advance without a free bank.
    let fresh = restored.pin()?.host_checkpoint(&host, 64)?;
    assert_eq!(fresh.version(), standby.version());
    assert!(!std::ptr::eq(fresh.get(), standby.get()));
    let (branch, point) = fresh.fork_for_promotion();
    let chosen = invocation.run(branch.reserve(&branch.version()?)?, &[(input, &x)])?;
    // CPU execution is independent of the cancelled result, but uploading
    // the selected cut must wait for a bank even after logical cancellation.
    let busy = next.replicate(&chosen.state, upload).err().unwrap();
    assert!(busy.to_string().contains("pinned"), "{busy}");
    // A sibling parent can instead continue on CPU immediately. Neither
    // the drain nor the original parent's bank has to be released.
    let sibling = restored.pin()?.fork();
    let (child, fork) = sibling.pin()?.host_standby().unwrap().fork_for_promotion();
    let cpu = invocation.run(child.reserve(&child.version()?)?, &[(input, &x)])?;
    let (on_host, accepted) = sibling
        .reserve(fork.parent())?
        .promote_to_host(&fork, &cpu.state)?;
    assert_eq!(sibling.version(), Err(StateConflict::Revoked));
    assert!(std::ptr::eq(accepted.get(), cpu.state.get()));
    assert_eq!(next.availability()?, slots(0, 0));
    assert_eq!(restored.version()?.epoch(), 4);
    std::thread::spawn(move || drain.wait().map_err(Box::new))
        .join()
        .unwrap()?;
    assert_eq!(next.availability()?, slots(1, 1));
    {
        // Only the child's upload fits. Reuse it as the parent's new bank.
        let (child, fork) = accepted.fork_for_promotion();
        let bank = next.replicate(&child.pin()?, upload)?;
        assert_eq!(next.availability()?, slots(0, 1));
        let (device, committed) = on_host
            .reserve(fork.parent())?
            .promote_to_fixed(&fork, &bank)?;
        assert_eq!(on_host.version(), Err(StateConflict::Revoked));
        assert_eq!(device.version()?.epoch(), 2);
        assert!(std::ptr::eq(committed.get(), bank.get()));
        committed.get().read(&mut [out(&mut a), out(&mut b)])?;
        assert_eq!((a, b), (fill(11.), fill(39.)));
        assert_eq!(next.availability()?, slots(0, 1));
    }
    assert_eq!(next.availability()?, slots(1, 1));
    let replica = next.replicate(&chosen.state, upload)?;
    assert_eq!(next.availability()?, slots(0, 1));
    assert_eq!(replica.version(), &branch.version()?);
    assert_eq!(restored.version()?, *standby.version());
    replica.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b), (fill(11.), fill(39.)));
    let winner = restored
        .reserve(point.parent())?
        .promote(&point, &replica)?;
    assert_eq!(winner.version().epoch(), 5);
    let copy = winner.host_standby().unwrap();
    assert_eq!(copy.version(), winner.version());
    assert!(std::ptr::eq(copy.get(), chosen.state.get()));
    assert!(chosen.state.take_over_fixed(&restored).is_err());
    assert!(standby.take_over_fixed(&restored).is_err());
    drop((replica, winner));
    let ticket = restored.reserve(copy.version())?;
    let receipt = ticket.receipt();
    let staged = invocation.stage_from_fixed(ticket, &copy, &[(input, &x)])?;
    assert_eq!(restored.version()?, *copy.version());
    assert!(receipt.outcome().is_none());
    let (cpu_head, resumed) = staged.publish_to_host()?;
    assert_eq!(restored.version(), Err(StateConflict::Revoked));
    assert_eq!(cpu_head.version()?, *resumed.state.version());
    assert_eq!(
        receipt.outcome(),
        Some(&nxrt_session::state::WriteOutcome::Published(
            cpu_head.version()?
        ))
    );
    assert_eq!(resumed.state.version().epoch(), 6);
    assert_eq!(
        chosen.outputs[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(41.))
    );
    assert_eq!(
        resumed.outputs[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(54.))
    );
    // Return to ANE without a visible upload-only step. Keep the epoch-6
    // Host pin readable and check both fields at the first device commit.
    let ticket = cpu_head.reserve(resumed.state.version())?;
    let pending = next.plan_step_from_host(ticket)?.submit(
        &host,
        nxrt_session::state::ResidentTransferLimits {
            host_staging: 0,
            device_inputs: 64,
        },
        &[view(&fill(2.))],
    )?;
    let ready = pending
        .finish(&mut [out(&mut y)])?
        .with_host_standby(&host, 64)?;
    assert_eq!(cpu_head.version()?, *resumed.state.version());
    let (device, pin) = ready.publish_to_fixed()?;
    assert_eq!(cpu_head.version(), Err(StateConflict::Revoked));
    assert_eq!(device.version()?.epoch(), 7);
    assert_eq!(pin.host_standby().unwrap().version(), pin.version());
    pin.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!((a, b, y), (fill(15.), fill(67.), fill(69.)));
    // Recompute from Host epoch 2 while an outstanding device operation
    // holds both banks and the lane. Never publish the intermediate rewind.
    let pending = next.submit(pin.get(), &[view(&fill(9.))])?;
    let drain = pending
        .try_into_drain()
        .unwrap_or_else(|_| panic!("expected movable ANE drain"));
    assert_eq!(next.availability()?, slots(0, 0));
    assert!(cut.take_over_fixed(&device).is_err());
    let (replay, point) = device.fork_for_replay(pin.version(), &cut)?;
    assert_eq!(point.source_epoch(), 2);
    assert_eq!(point.parent().epoch(), 7);
    let first = invocation.run(replay.reserve(&replay.version()?)?, &[(input, &x)])?;
    let second = invocation.run(replay.reserve(first.state.version())?, &[(input, &x)])?;
    for (step, expected) in [(&first, 21.), (&second, 30.)] {
        assert_eq!(
            step.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
    }
    assert_eq!(device.version()?, *pin.version());
    let (recovered, selected) = device
        .reserve(point.parent())?
        .promote_to_host(&point, &second.state)?;
    assert_eq!(device.version(), Err(StateConflict::Revoked));
    assert_eq!(selected.version().epoch(), 8);
    assert!(std::ptr::eq(selected.get(), second.state.get()));
    let resumed = invocation.run(recovered.reserve(selected.version())?, &[(input, &x)])?;
    assert_eq!(
        resumed.outputs[output]
            .as_tensor()
            .unwrap()
            .try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(41.))
    );
    assert_eq!(next.availability()?, slots(0, 0));
    drain.wait()?;
    assert_eq!(next.availability()?, slots(1, 1));
    drop((device, pin));
    // Only the in-flight reader now pins the original instance's bank.
    // Cancellation releases no funding until the drain retires.
    let shared = next.try_share(&old)?.unwrap();
    let pending = next.submit(shared.get(), &[view(&fill(3.))])?;
    drop((old, shared));
    let drain = pending
        .try_into_drain()
        .unwrap_or_else(|_| panic!("expected movable ANE drain"));
    books.check(bank + total);
    assert_eq!(next.availability()?, slots(1, 0));
    drain.wait()?;
    books.check(total);
    assert_eq!(next.availability()?, slots(2, 1));

    // Transfer alone must preserve field bits even when the compute
    // program would change them. Do not run a forward on these values.
    let bits = std::array::from_fn(|i| [0x8000, 0x7e55, 0x0001, 0x7c00][i % 4]);
    let payload = bits.map(f16::from_bits);
    let exact =
        nxrt_session::state::StateHandle::new(next.seed(&[view(&payload), view(&fill(-1.))])?);
    // A complete Host cut must fit alongside every live IOSurface.
    let memory = books.checkpoint_memory()?;
    let resources =
        nxrt_ep_cpu::CpuMemoryResources::default().with_buffer_memory(memory.clone())?;
    let bounded = HostTensorAllocator::new(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)?,
    ))?;
    books.limit(total + 63);
    let err = exact
        .pin()?
        .host_checkpoint(&bounded, 64)
        .err()
        .expect("second field must fail");
    assert!(
        matches!(
            err,
            nxrt_session::SessionError::CheckpointAllocation { index: 1, .. }
        ),
        "{err}"
    );
    books.check(total);
    books.limit(total + 64);
    let checkpoint = exact.pin()?.host_checkpoint(&bounded, 64)?;
    books.check(total + 64);
    let rebound = next.take_over_checkpoint(&exact, &checkpoint, upload)?;
    rebound.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert_eq!(a.map(f16::to_bits), bits);
    assert_eq!(b, fill(-1.));
    drop(next);
    drop(checkpoint);
    books.check(bank + 64);
    drop(rebound);
    memory.trim_idle(u64::MAX)?;
    books.check(0);
    // Keep just the compiled projection. Rebind with a fresh request
    // owner, two staging lanes and a separate bank per private result.
    let larger = 3 * bank + 2 * storage.staging_bytes;
    books.limit(larger);
    capacity.banks = 3;
    capacity.lanes = 2;
    capacity.max_buffer_bytes = larger - 1;
    assert!(prepared.bind(capacity, &bindings).is_err());
    books.check(0);
    capacity.max_buffer_bytes = larger;
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let owner = nxrt_session::state::BundleOwner::new();
                let mut fresh = prepared
                    .bind(
                        capacity,
                        &[nxrt_session::state::FixedBundleBinding {
                            input: "prior",
                            slot: "independent",
                            owner: &owner,
                        }],
                    )
                    .unwrap();
                books.check(larger);
                let initial = fresh.seed(&[view(&fill(8.)), view(&fill(11.))]).unwrap();
                let first = fresh.submit(&initial, &[view(&fill(2.))]).unwrap();
                let second = fresh.submit(&initial, &[view(&fill(3.))]).unwrap();
                drop(fresh);
                let mut y = fill(0.);
                second.finish(&mut [out(&mut y)]).unwrap();
                assert_eq!(y, fill(25.));
                first.finish(&mut [out(&mut y)]).unwrap();
                assert_eq!(y, fill(23.));
                books.check(bank);
            })
            .join()
            .unwrap();
    });
    books.check(0);
    drop(prepared);
    Ok(())
}

fn row_projection(dt: DataType, index: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let id = weight(&mut g, DataType::Int64, &[1], &[index]);
    let mut selected = |width, data: Vec<f32>| {
        let table = if dt == DataType::Float32 {
            weight(&mut g, dt, &[2, width], &data)
        } else {
            let values = data.iter().map(|&x| half_bits(dt, x)).collect::<Vec<_>>();
            weight(&mut g, dt, &[2, width], &values)
        };
        if dt == DataType::Float32 {
            op(&mut g, "Gather", &[table, id], &[1, width], &[])
        } else {
            widened_embedding(&mut g, table, id, &[1, width]).1
        }
    };
    let w = selected(
        16,
        (0..32).map(|i| f32::from(i >= 16 && i % 5 == 1)).collect(),
    );
    let bias = selected(4, vec![0., 0., 0., 0., 1., 2., 3., 4.]);
    let shape = weight(&mut g, DataType::Int64, &[2], &[4i64, 4]);
    let matrix = op(&mut g, "Reshape", &[w, shape], &[4, 4], &[]);
    let y = op(&mut g, "Gemm", &[x, matrix, bias], &[2, 4], &[]);
    g.add_output(y);
    g
}

fn interval_rows(indices: [i64; 2]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([4, 2, 4]));
    let updates = g.create_value(DataType::Float32, static_shape([2, 2, 4]));
    g.set_inputs(vec![x, updates]);
    let ids = weight(&mut g, DataType::Int64, &[2, 1], &indices);
    let y = op(
        &mut g,
        "ScatterND",
        &[x, ids, updates],
        &[4, 2, 4],
        &[("reduction", Attribute::String(b"add".to_vec()))],
    );
    let z = op(&mut g, "GatherND", &[y, ids], &[2, 2, 4], &[]);
    g.set_outputs(vec![y, z]);
    g
}

fn padded_video_crop(step: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 2, 2, 3]));
    g.add_input(x);
    let pads = weight(
        &mut g,
        DataType::Int64,
        &[10],
        &[0i64, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    );
    let padded = op(&mut g, "Pad", &[x, pads], &[1, 2, 2, 2, 4], &[]);
    let start = weight(&mut g, DataType::Int64, &[1], &[0i64]);
    let end = weight(&mut g, DataType::Int64, &[1], &[3i64]);
    let axis = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let steps = weight(&mut g, DataType::Int64, &[1], &[step]);
    let y = op(
        &mut g,
        "Slice",
        &[padded, start, end, axis, steps],
        &[1, 2, 2, 2, 3],
        &[],
    );
    g.add_output(y);
    g
}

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

fn check_projection_admission(dtype: DataType, transposed: bool) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 16]));
    g.add_input(x);
    let shape = if transposed { [8, 16] } else { [16, 8] };
    let raw = g.create_value(dtype, static_shape(shape));
    g.set_initializer(
        raw,
        WeightRef::Unresolved {
            dtype,
            dims: shape.to_vec(),
        },
    );
    let w = if dtype == DataType::Float32 {
        raw
    } else {
        op(&mut g, "Cast", &[raw], &shape, &[("to", Attribute::Int(1))])
    };
    let y = op(
        &mut g,
        "Gemm",
        &[x, w],
        &[1, 8],
        &[("transB", Attribute::Int(transposed.into()))],
    );
    let z = op(&mut g, "Relu", &[y], &[1, 8], &[]);
    g.set_outputs(vec![z]);
    let build = |data: &[u8], materialize| {
        Normalization::default().partition_plan(&g, &HashMap::from([(raw, data)]), materialize)
    };
    let mut bytes = vec![0u8; 1 + 128 * dtype.byte_size()];
    let constant_bytes = |materialize| {
        let plan = build(&bytes[1..], materialize).unwrap();
        plan.graph
            .program(&plan.outputs, &[Float32])
            .unwrap()
            .constant_bytes()
    };
    assert_eq!(constant_bytes(false), 0);
    assert_eq!(constant_bytes(true), 256);
    let last = &mut bytes[1 + 127 * dtype.byte_size()..];
    match dtype {
        DataType::Float16 => last.copy_from_slice(&f16::INFINITY.to_le_bytes()),
        DataType::BFloat16 => last.copy_from_slice(&half::bf16::from_f32(-65536.).to_le_bytes()),
        DataType::Float32 => last.copy_from_slice(&65520f32.to_le_bytes()),
        _ => unreachable!(),
    }
    for materialize in [false, true] {
        assert!(build(&bytes[1..], materialize).is_err());
        assert!(build(&bytes[2..], materialize).is_err());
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

fn row_norm(kind: &str, rows: usize, width: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [1, rows, width];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let (gain, offset) = if kind == "LayerNormalization" {
        (1, width)
    } else {
        (rows, rows)
    };
    let scale = weight(&mut g, DataType::Float32, &[gain], &vec![0.5f32; gain]);
    let bias = weight(
        &mut g,
        DataType::Float32,
        &[offset],
        &vec![0.125f32; offset],
    );
    let y = op(
        &mut g,
        kind,
        &[x, scale, bias],
        &shape,
        &[("epsilon", Attribute::Float(1e-6))],
    );
    g.set_outputs(vec![y]);
    g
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

fn bias_cases() -> impl Iterator<Item = (bool, DataType)> {
    [false, true]
        .into_iter()
        .flat_map(|r| [DataType::Float32, DataType::Float16, DataType::BFloat16].map(|d| (r, d)))
}

fn biased_projection(reverse: bool, channels: usize, dtype: DataType) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 3, 16]));
    g.add_input(x);
    let mut data = [0f32; 256];
    for i in 0..16 {
        data[i * 16 + (i + 3) % 16] = 0.5;
    }
    let w = weight(&mut g, DataType::Float32, &[16, 16], &data);
    let product = op(
        &mut g,
        "Gemm",
        &[x, w],
        &[1, 3, 16],
        &[("transB", Attribute::Int(1))],
    );
    let offsets = (0..channels).map(|i| i as f32 / 32.).collect::<Vec<_>>();
    let (raw, bias) = if dtype == DataType::Float32 {
        let raw = weight(&mut g, dtype, &[channels], &offsets);
        (raw, raw)
    } else {
        let data = offsets
            .into_iter()
            .map(|v| half_bits(dtype, v))
            .collect::<Vec<_>>();
        let raw = weight(&mut g, dtype, &[channels], &data);
        let bias = op(
            &mut g,
            "Cast",
            &[raw],
            &[channels],
            &[("to", Attribute::Int(1))],
        );
        (raw, bias)
    };
    let args = if reverse {
        [bias, product]
    } else {
        [product, bias]
    };
    let out = op(&mut g, "Add", &args, &[1, 3, 16], &[]);
    g.set_outputs(vec![out]);
    (g, product, raw)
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

fn projected_residual() -> (Graph, ValueId) {
    let (mut g, _, _) = biased_projection(true, 16, DataType::Float32);
    let projected = g.outputs()[0];
    g.remove_output(0);
    let t = op(
        &mut g,
        "Transpose",
        &[projected],
        &[1, 16, 3],
        &[("perm", Attribute::Ints(vec![0, 2, 1]))],
    );
    let shape = [1, 16, 1, 3];
    let sizes = weight(&mut g, DataType::Int64, &[4], &[1i64, 16, 1, 3]);
    let view = op(&mut g, "Reshape", &[t, sizes], &shape, &[]);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, 1, 3]));
    g.add_input(x);
    let w = weight(&mut g, DataType::Float32, &[16, 1, 1, 1], &[1f32; 16]);
    let skip = op(&mut g, "Conv", &[x, w], &shape, &[]);
    let sum = op(&mut g, "Add", &[view, skip], &shape, &[]);
    let scale = weight(&mut g, DataType::Float32, &[16], &[1f32; 16]);
    let bias = weight(&mut g, DataType::Float32, &[16], &[0f32; 16]);
    let y = op(
        &mut g,
        "GroupNormalization",
        &[sum, scale, bias],
        &shape,
        &[("num_groups", Attribute::Int(1))],
    );
    g.add_output(y);
    (g, projected)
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

fn fixed_angles(runtime: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([3, 2]));
    g.add_input(x);
    let ids = weight(&mut g, DataType::Float32, &[3], &[0f32, 17000., 31000.]);
    if runtime {
        g.add_input(ids);
    }
    let axis = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let rows = op(&mut g, "Unsqueeze", &[ids, axis], &[3, 1], &[]);
    let w = weight(&mut g, DataType::Float32, &[2], &[1f32, 0.099999994]);
    let phase = op(&mut g, "Mul", &[w, rows], &[3, 2], &[]);
    for name in ["Sin", "Cos"] {
        let t = op(&mut g, name, &[phase], &[3, 2], &[]);
        let y = op(&mut g, "Add", &[x, t], &[3, 2], &[]);
        g.add_output(y);
    }
    g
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

fn cast_visibility() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 2]));
    g.add_input(x);
    let pads = weight(&mut g, DataType::Int64, &[4], &[0i64, 1, 0, 2]);
    let fill = weight(&mut g, DataType::Float32, &[], &[1f32]);
    let padded = op(&mut g, "Pad", &[x, pads, fill], &[2, 5], &[]);
    let m = g.create_value(DataType::Bool, static_shape([2, 5]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(padded)], vec![m]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Bool.to_onnx().into()));
    g.insert_node(cast);
    let a = weight(&mut g, DataType::Float32, &[2, 5], &[2f32; 10]);
    let b = weight(&mut g, DataType::Float32, &[1], &[-1f32]);
    let y = op(&mut g, "Where", &[m, a, b], &[2, 5], &[]);
    g.add_output(y);
    g
}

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

fn sequence_pad(shape: &[usize], pads: &[i64], target: &[usize]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape(shape.iter().copied()));
    g.add_input(x);
    let widths = weight(&mut g, DataType::Int64, &[pads.len()], pads);
    let value = weight(&mut g, DataType::Float32, &[], &[-1f32]);
    let y = op(&mut g, "Pad", &[x, widths, value], target, &[]);
    g.add_output(y);
    g
}

fn with_pad_axes(mut g: Graph, axes: &[i64], default_fill: bool) -> Graph {
    let id = g
        .nodes()
        .values()
        .find(|n| n.op_type == "Pad")
        .unwrap()
        .id();
    let mut ports = g.node(id).inputs().to_vec();
    if default_fill {
        ports[2] = None;
    }
    let axes = weight(&mut g, DataType::Int64, &[axes.len()], axes);
    ports.push(Some(axes));
    g.replace_node(id, g.node(id).clone().with_inputs(ports));
    g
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

fn scaled_rms(shape: &[usize], scale: f32) -> Graph {
    rms_graph(shape, scale, 8, 1e-6)
}

fn rms_graph(shape: &[usize], scale: f32, width: usize, epsilon: f32) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 3, width]));
    g.add_input(x);
    let s = weight(
        &mut g,
        DataType::Float32,
        shape,
        &vec![scale; shape.iter().product()],
    );
    let y = op(
        &mut g,
        "RMSNormalization",
        &[x, s],
        &[2, 3, width],
        &[("epsilon", Attribute::Float(epsilon))],
    );
    g.add_output(y);
    g
}

#[test]
fn rms_downscaling_respects_the_epsilon_error_budget() {
    use super::projection::rms_scale_bounds;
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

fn check_stabilized_rms(width: usize, data: &[f32]) {
    let out = run_native_policy(
        rms_graph(&[width], -0.5, width, 1e-6),
        &[data],
        None,
        Normalization {
            stabilize_rms: true,
            ..Default::default()
        },
    );
    assert_eq!(out[0].len(), data.len());
    for (x, y) in data.chunks_exact(width).zip(out[0].chunks_exact(width)) {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / width as f32 + 1e-6).sqrt();
        for (&v, &actual) in x.iter().zip(y) {
            let expected = -0.5 * v / rms;
            assert!(
                (actual - expected).abs() < 0.001,
                "width={width} v={v}: {actual} vs {expected}"
            );
        }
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

fn video_output_view(transpose: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([6, 2, 4, 8]));
    g.add_input(x);
    let x = op(&mut g, "Relu", &[x], &[6, 2, 4, 8], &[]);
    let shape = weight(&mut g, DataType::Int64, &[5], &[2i64, 3, 2, 4, 8]);
    let mut y = op(&mut g, "Reshape", &[x, shape], &[2, 3, 2, 4, 8], &[]);
    if transpose {
        y = op(
            &mut g,
            "Transpose",
            &[y],
            &[2, 2, 3, 4, 8],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3, 4]))],
        );
    }
    g.add_output(y);
    g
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

fn frame_groups(batch: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let x = g.create_value(f, static_shape([batch, 4, 2, 2, 4]));
    g.add_input(x);
    let t = op(
        &mut g,
        "Transpose",
        &[x],
        &[batch, 2, 4, 2, 4],
        &[("perm", Attribute::Ints(vec![0, 2, 1, 3, 4]))],
    );
    let sizes = weight(&mut g, DataType::Int64, &[2], &[1i64, 3]);
    let parts = [1, 3].map(|frames| g.create_value(f, static_shape([batch, 2, frames, 2, 4])));
    let mut split = Node::new(
        NodeId(0),
        "Split",
        vec![Some(t), Some(sizes)],
        parts.to_vec(),
    );
    split.attributes.insert("axis".into(), Attribute::Int(2));
    g.insert_node(split);
    let filter = weight(&mut g, f, &[2, 2, 1, 1, 1], &[1f32, 0., 0., 1.]);
    for (data, frames) in parts.into_iter().zip([1, 3]) {
        let y = op(
            &mut g,
            "Conv",
            &[data, filter],
            &[batch, 2, frames, 2, 4],
            &[("strides", Attribute::Ints(vec![1, 1, 1]))],
        );
        let dims = weight(&mut g, DataType::Int64, &[3], &[batch as i64, 2, -1]);
        let z = op(&mut g, "Reshape", &[y, dims], &[batch, 2, frames * 8], &[]);
        g.add_output(z);
    }
    g
}

fn video_mask(axis: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let x = g.create_value(f, static_shape([1, 2, 3, 2, 4]));
    let mask = g.create_value(f, static_shape([1, 1, 2, 4]));
    g.set_inputs(vec![x, mask]);
    let axes = weight(&mut g, DataType::Int64, &[1], &[2i64]);
    let m = op(&mut g, "Unsqueeze", &[mask, axes], &[1, 1, 1, 2, 4], &[]);
    let shape = weight(&mut g, DataType::Int64, &[5], &[1i64, 1, 3, 2, 4]);
    let m = op(&mut g, "Expand", &[m, shape], &[1, 1, 3, 2, 4], &[]);
    let y = op(
        &mut g,
        "Concat",
        &[x, m],
        &[1, 3, 3, 2, 4],
        &[("axis", Attribute::Int(axis))],
    );
    let shape = weight(&mut g, DataType::Int64, &[3], &[3i64, 3, 8]);
    let z = op(&mut g, "Reshape", &[y, shape], &[3, 3, 8], &[]);
    g.add_output(z);
    g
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

fn video_patch_graph(kt: usize, frames_first: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = if frames_first {
        [2, 4, 3, 4, 6]
    } else {
        [2, 3, 4, 4, 6]
    };
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let data = if frames_first {
        op(
            &mut g,
            "Transpose",
            &[x],
            &[2, 3, 4, 4, 6],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3, 4]))],
        )
    } else {
        x
    };
    // Select distinct channel, temporal and spatial taps for each output.
    let mut filters = vec![0f32; 3 * 3 * kt * 4];
    for o in 0..3 {
        filters[((o * 3 + o) * kt + o % kt) * 4 + o] = 1.;
    }
    let w = if frames_first && kt == 1 {
        let raw = weight(&mut g, DataType::Float32, &[3, 3, 2, 2], &filters);
        let shape = weight(&mut g, DataType::Int64, &[5], &[3i64, 3, 1, 2, 2]);
        op(&mut g, "Reshape", &[raw, shape], &[3, 3, 1, 2, 2], &[])
    } else {
        weight(&mut g, DataType::Float32, &[3, 3, kt, 2, 2], &filters)
    };
    let bias = weight(&mut g, DataType::Float32, &[3], &[0f32, 1., 2.]);
    let y = op(
        &mut g,
        "Conv",
        &[data, w, bias],
        &[2, 3, 4 / kt, 2, 3],
        &[("strides", Attribute::Ints(vec![kt as i64, 2, 2]))],
    );
    let dims = weight(&mut g, DataType::Int64, &[3], &[2i64, 3, -1]);
    let out = op(&mut g, "Reshape", &[y, dims], &[2, 3, 24 / kt], &[]);
    g.add_output(out);
    g
}

fn reference_patches() -> Graph {
    let mut g = video_patch_graph(2, false);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 3, 4, 4, 6]));
    let conv = g
        .nodes()
        .values()
        .find(|n| n.op_type == "Conv")
        .unwrap()
        .id();
    g.set_inputs(vec![x]);
    let shape = weight(&mut g, DataType::Int64, &[5], &[2i64, 3, 4, 4, 6]);
    let packed = op(&mut g, "Reshape", &[x, shape], &[2, 3, 4, 4, 6], &[]);
    g.replace_input(conv, 0, Some(packed));
    let patches = g.outputs()[0];
    let shape = weight(&mut g, DataType::Int64, &[6], &[1i64, 2, 3, 2, 2, 3]);
    let y = op(
        &mut g,
        "Reshape",
        &[patches, shape],
        &[1, 2, 3, 2, 2, 3],
        &[],
    );
    g.set_outputs(vec![y]);
    g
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

fn padded_patch(mode: &str, pads: &[i64]) -> Graph {
    let mut g = video_patch_graph(2, false);
    let padded = g.inputs()[0];
    let src = g.create_value(DataType::Float32, static_shape([2, 3, 2, 3, 3]));
    g.set_inputs(vec![src]);
    let sizes = weight(&mut g, DataType::Int64, &[pads.len()], pads);
    let mut pad = Node::new(NodeId(0), "Pad", vec![Some(src), Some(sizes)], vec![padded]);
    pad.attributes
        .insert("mode".into(), Attribute::String(mode.as_bytes().to_vec()));
    g.insert_node(pad);
    g
}

const VIDEO_PADS: [i64; 10] = [0, 0, 1, 1, 1, 0, 0, 1, 0, 2];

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

fn transposed_activation_graph(trans_b: bool, n: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 3, 5]));
    g.add_input(x);
    let shape = if trans_b { [n, 3] } else { [3, n] };
    let weights = (0..n * 3)
        .map(|i| {
            let (k, c) = if trans_b {
                (i % 3, i / 3)
            } else {
                (i / n, i % n)
            };
            if k == c % 3 { 1. } else { 0. }
        })
        .collect::<Vec<f32>>();
    let w = weight(&mut g, DataType::Float32, &shape, &weights);
    let bias = weight(&mut g, DataType::Float32, &[n], &vec![0.5f32; n]);
    let y = op(
        &mut g,
        "Gemm",
        &[x, w, bias],
        &[2, 5, n],
        &[
            ("transA", Attribute::Int(1)),
            ("transB", Attribute::Int(trans_b.into())),
        ],
    );
    g.add_output(y);
    g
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

fn head_projection(trans_b: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 8, 8]));
    let d = g.create_value(DataType::Float32, static_shape([1, 2, 8, 1]));
    g.add_input(x);
    g.add_input(d);
    let y = op(&mut g, "Div", &[x, d], &[1, 2, 8, 8], &[]);
    let y = op(
        &mut g,
        "Transpose",
        &[y],
        &[1, 8, 2, 8],
        &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    );
    let shape = weight(&mut g, DataType::Int64, &[3], &[1i64, 8, 16]);
    let y = op(&mut g, "Reshape", &[y, shape], &[1, 8, 16], &[]);
    let mut data = [0f32; 256];
    for i in 0..16 {
        let j = (i + 3) % 16;
        data[if trans_b { i * 16 + j } else { j * 16 + i }] = 0.5;
    }
    let w = weight(&mut g, DataType::Float32, &[16, 16], &data);
    let y = op(
        &mut g,
        "Gemm",
        &[y, w],
        &[1, 8, 16],
        &[("transB", Attribute::Int(i64::from(trans_b)))],
    );
    let bias = weight(&mut g, DataType::Float32, &[16], &[0.25f32; 16]);
    let y = op(&mut g, "Add", &[y, bias], &[1, 8, 16], &[]);
    g.add_output(y);
    g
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

fn patch_filter(last: bool, half: bool) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 4, 6]));
    g.add_input(x);
    let values = (0..24).map(|i| i as f32 / 32.).collect::<Vec<_>>();
    let (raw, w) = if half {
        let bits = values
            .iter()
            .map(|&v| f16::from_f32(v).to_bits())
            .collect::<Vec<_>>();
        let raw = weight(&mut g, DataType::Float16, &[2, 12], &bits);
        (
            raw,
            op(
                &mut g,
                "Cast",
                &[raw],
                &[2, 12],
                &[("to", Attribute::Int(1))],
            ),
        )
    } else {
        let raw = weight(&mut g, DataType::Float32, &[2, 12], &values);
        (raw, raw)
    };
    let shape = if last { [2, 2, 3, 2] } else { [2, 2, 2, 3] };
    let target = weight(&mut g, DataType::Int64, &[4], &shape.map(|i| i as i64));
    let w = op(&mut g, "Reshape", &[w, target], &shape, &[]);
    let w = if last {
        op(
            &mut g,
            "Transpose",
            &[w],
            &[2, 2, 2, 3],
            &[("perm", Attribute::Ints(vec![0, 3, 1, 2]))],
        )
    } else {
        w
    };
    let y = op(
        &mut g,
        "Conv",
        &[x, w],
        &[1, 2, 2, 2],
        &[("strides", Attribute::Ints(vec![2, 3]))],
    );
    g.add_output(y);
    (g, raw, target)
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

fn integer_views() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Int64, static_shape([2, 3]));
    g.add_input(x);
    let axis = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let view = g.create_value(DataType::Int64, static_shape([2, 1, 3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(x), Some(axis)],
        vec![view],
    ));
    let f = op(
        &mut g,
        "Cast",
        &[view],
        &[2, 1, 3],
        &[("to", Attribute::Int(1))],
    );
    let y = op(&mut g, "Neg", &[f], &[2, 1, 3], &[]);
    g.add_output(y);
    let joined = g.create_value(DataType::Int64, static_shape([2, 6]));
    let mut concat = Node::new(NodeId(0), "Concat", vec![Some(x), Some(x)], vec![joined]);
    concat.attributes.insert("axis".into(), Attribute::Int(1));
    g.insert_node(concat);
    let mask = g.create_value(DataType::Bool, static_shape([2, 6]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(joined)], vec![mask]);
    cast.attributes.insert("to".into(), Attribute::Int(9));
    g.insert_node(cast);
    let visible = op(
        &mut g,
        "Cast",
        &[mask],
        &[2, 6],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(visible);
    g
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

fn spatial_norm(axes: &[i64], keep: bool) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 2, 3]));
    g.add_input(x);
    let axis = weight(&mut g, DataType::Int64, &[axes.len()], axes);
    let target: &[usize] = if keep { &[1, 1, 1, 3] } else { &[1, 3] };
    for kind in ["ReduceL2", "ReduceSumSquare"] {
        let y = op(
            &mut g,
            kind,
            &[x, axis],
            target,
            &[("keepdims", Attribute::Int(i64::from(keep)))],
        );
        g.add_output(y);
    }
    (g, axis)
}

fn all_axes(kind: &str, noop: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [2, 2, 2];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let y = op(
        &mut g,
        kind,
        &[x],
        if noop == 1 { &shape } else { &[1; 3] },
        &[("noop_with_empty_axes", Attribute::Int(noop))],
    );
    g.add_output(y);
    g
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

fn skip_resize(target: [usize; 2]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 3, 5]));
    g.add_input(x);
    let sizes = weight(
        &mut g,
        DataType::Int64,
        &[2],
        &[target[1] as i64, target[0] as i64],
    );
    let y = g.create_value(
        DataType::Float32,
        static_shape([1, 2, target[0], target[1]]),
    );
    let mut n = Node::new(
        NodeId(0),
        "Resize",
        vec![Some(x), None, None, Some(sizes)],
        vec![y],
    );
    n.attributes
        .insert("axes".into(), Attribute::Ints(vec![-1, -2]));
    n.attributes.insert(
        "coordinate_transformation_mode".into(),
        Attribute::String(b"asymmetric".to_vec()),
    );
    n.attributes
        .insert("nearest_mode".into(), Attribute::String(b"floor".to_vec()));
    g.insert_node(n);
    g.add_output(y);
    g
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

fn spatial_resize(axes: &[i64], scales: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, 2, 3]));
    g.add_input(x);
    let (ports, shape) = if scales {
        let scales = weight(&mut g, DataType::Float32, &[2], &[3f32, 2.]);
        (vec![Some(x), None, Some(scales)], [1, 1, 4, 9])
    } else {
        let sizes = weight(&mut g, DataType::Int64, &[2], &[5i64, 3]);
        (vec![Some(x), None, None, Some(sizes)], [1, 1, 3, 5])
    };
    let y = g.create_value(DataType::Float32, static_shape(shape));
    let mut n = Node::new(NodeId(0), "Resize", ports, vec![y]);
    n.attributes
        .insert("axes".into(), Attribute::Ints(axes.to_vec()));
    n.attributes
        .insert("mode".into(), Attribute::String(b"linear".to_vec()));
    n.attributes.insert(
        "coordinate_transformation_mode".into(),
        Attribute::String(b"align_corners".to_vec()),
    );
    g.insert_node(n);
    g.add_output(y);
    g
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

fn embedding_graph(shape: &[usize], rows: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let ids = g.create_value(DataType::Int64, static_shape(shape.iter().copied()));
    g.add_input(ids);
    let table = weight(
        &mut g,
        DataType::Float32,
        &[rows, 8],
        &(0..rows * 8).map(|i| (i % 251) as f32).collect::<Vec<_>>(),
    );
    let mut target = shape.to_vec();
    target.push(8);
    let y = op(&mut g, "Gather", &[table, ids], &target, &[]);
    g.add_output(y);
    g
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

fn mixed_surface_graph(dynamic: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let mut shape = static_shape([1, 16]);
    if dynamic {
        shape[0] = nxrt_ir::Dim::Symbolic(g.intern_symbol("tokens"));
    }
    let [x, narrow, sum, y] =
        std::array::from_fn(|_| g.create_value(DataType::Float16, shape.clone()));
    let t = g.create_value(DataType::Float32, shape);
    g.set_inputs(vec![x, t]);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(t)], vec![narrow]);
    cast.attributes.insert("to".into(), Attribute::Int(10));
    g.insert_node(cast);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(narrow)],
        vec![sum],
    ));
    let w = weight(
        &mut g,
        DataType::Float16,
        &[1, 16],
        &[f16::from_f32(2.); 16],
    );
    g.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(sum), Some(w)],
        vec![y],
    ));
    g.set_outputs(vec![y]);
    g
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

fn widened_embedding(
    g: &mut Graph,
    table: ValueId,
    ids: ValueId,
    shape: &[usize],
) -> (ValueId, ValueId) {
    let f = g.value(table).dtype();
    let selected = g.create_value(f, static_shape(shape.iter().copied()));
    g.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(table), Some(ids)],
        vec![selected],
    ));
    let wide = op(
        g,
        "Cast",
        &[selected],
        shape,
        &[("to", Attribute::Int(DataType::Float32.to_onnx().into()))],
    );

    (selected, wide)
}

#[test]
fn constant_half_positions_support_negative_indices_before_widening() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        let table = weight(&mut g, dtype, &[3, 4], &[half_bits(dtype, 1.); 12]);
        let ids = weight(&mut g, DataType::Int64, &[2], &[-1i64, 0]);
        let (_, wide) = widened_embedding(&mut g, table, ids, &[2, 4]);
        let y = op(&mut g, "Add", &[x, wide], &[2, 4], &[]);
        g.add_output(y);
        plan(&g).unwrap();
    }
}

#[test]
fn borrowed_embedding_preserves_slots_and_requires_a_private_widening() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let f = dtype;
        let table = g.create_value(f, static_shape([4099, 8]));
        g.set_initializer(
            table,
            WeightRef::Unresolved {
                dtype: f,
                dims: vec![4099, 8],
            },
        );
        let ids = g.create_value(DataType::Int64, static_shape([2, 2]));
        g.set_inputs(vec![table, ids]);
        let shape = [2, 2, 8];
        let (selected, wide) = widened_embedding(&mut g, table, ids, &shape);
        let y = op(&mut g, "Add", &[wide, wide], &shape, &[]);
        g.add_output(y);
        let bytes = vec![0u8; 4099 * 8 * 2];
        let weights = HashMap::from([(table, bytes.as_slice())]);
        let p = borrowed_plan(&g, &weights).unwrap();
        assert!(p.inputs.values().any(|(slot, t)| *slot == 1
            && matches!(
                t,
                Some(Transform::Embedding {
                    dtype: actual,
                    table: 0,
                    rows: 4099,
                    width: 8
                }) if *actual == dtype
            )));
        assert!(borrowed_plan(&g, &HashMap::from([(table, &bytes[1..])])).is_err());
        assert!(plan(&g).is_err());
        g.add_output(selected);
        assert!(borrowed_plan(&g, &weights).is_err());
    }
}

#[test]
fn borrowed_float_embedding_stages_only_selected_rows_above_native_gather_limit() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let table = g.create_value(f, static_shape([4099, 8]));
    g.set_initializer(
        table,
        WeightRef::Unresolved {
            dtype: f,
            dims: vec![4099, 8],
        },
    );
    let ids = g.create_value(DataType::Int64, static_shape([2, 2]));
    g.set_inputs(vec![table, ids]);
    let shape = [2, 2, 8];
    let selected = op(&mut g, "Gather", &[table, ids], &shape, &[]);
    let y = op(&mut g, "Add", &[selected, selected], &shape, &[]);
    g.add_output(y);
    let values = (0..4099 * 8).map(|n| n as f32 + 0.125).collect::<Vec<_>>();
    let data = bytemuck::cast_slice(&values);
    let plan = borrowed_plan(&g, &HashMap::from([(table, data)])).unwrap();
    assert!(plan.inputs.values().any(|(slot, t)| *slot == 1
        && matches!(
            t,
            Some(Transform::Embedding {
                dtype: DataType::Float32,
                table: 0,
                rows: 4099,
                width: 8
            })
        )));
    // A second, private consumer may pool the first matching row.
    let marker = weight(&mut g, DataType::Int64, &[], &[2049i64]);
    let mask = g.create_value(DataType::Bool, static_shape([2, 2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(ids), Some(marker)],
        vec![mask],
    ));
    let scores = g.create_value(DataType::Int64, static_shape([2, 2]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(mask)], vec![scores]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(DataType::Int64.to_onnx().into()),
    );
    g.insert_node(cast);
    let index = g.create_value(DataType::Int64, static_shape([2, 1]));
    let mut arg = Node::new(NodeId(0), "ArgMax", vec![Some(scores)], vec![index]);
    arg.attributes.insert("axis".into(), Attribute::Int(1));
    g.insert_node(arg);
    let pooled = op(
        &mut g,
        "GatherND",
        &[y, index],
        &[2, 8],
        &[("batch_dims", Attribute::Int(1))],
    );
    g.add_output(pooled);
    let weights = HashMap::from([(table, data)]);
    let plan = borrowed_plan(&g, &weights).unwrap();
    assert!(plan.inputs.values().any(|(slot, t)| *slot == 1
        && matches!(
            t,
            Some(Transform::RowSelector {
                target: Some(2049),
                last: false
            })
        )));
    g.add_output(scores);
    assert!(borrowed_plan(&g, &weights).is_err());
    let mut dst = [0f32; 32];
    let ids = bytemuck::cast_slice(&[2049i64, 2050, -1, -4099]);
    assert!(crate::copy_embedding_rows(DataType::Float16, ids, data, [4099, 8], &mut dst).is_err());
    crate::copy_embedding_rows(f, ids, data, [4099, 8], &mut dst).unwrap();
    for (actual, row) in dst.chunks_exact(8).zip([2049, 2050, 4098, 0]) {
        assert_eq!(actual, &values[row * 8..row * 8 + 8]);
    }
}

#[test]
fn equality_selector_compares_exact_ids_and_preserves_argmax_ties() {
    // 2048 and 2049 alias in FP16. Missing targets produce all-zero scores.
    let ids = [2048i64, 2049, -1, 2049, 3000].map(i64::to_ne_bytes);
    for (last, matched, missing) in [(false, 1, 0), (true, 3, 4)] {
        assert_eq!(crate::select_row(&ids, last, Some(2049)), matched);
        assert_eq!(crate::select_row(&ids, last, Some(3001)), missing);
        assert_eq!(crate::select_row(&ids, last, Some(-1)), 2);
        assert_eq!(crate::select_row(&ids, last, None), 4);
    }
}

#[test]
fn staged_embedding_checks_all_indices_before_writing_and_keeps_large_ids_exact() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let values = (0..4099 * 8)
            .map(|i| half_bits(dtype, (i % 251) as f32))
            .collect::<Vec<_>>();
        let bytes = bytemuck::cast_slice(&values);
        let mut dst = [0f32; 32];
        for invalid in [4099i64, -4100, i64::MIN] {
            assert!(
                crate::copy_embedding_rows(
                    dtype,
                    bytemuck::cast_slice(&[2049, 2050, -1, invalid]),
                    bytes,
                    [4099, 8],
                    &mut dst
                )
                .is_err()
            );
            assert_eq!(dst, [0.; 32]);
        }
        crate::copy_embedding_rows(
            dtype,
            bytemuck::cast_slice(&[2049i64, 2050, -1, -4099]),
            bytes,
            [4099, 8],
            &mut dst,
        )
        .unwrap();
        for (out, row) in dst.chunks_exact(8).zip([2049, 2050, 4098, 0]) {
            for (i, &x) in out.iter().enumerate() {
                assert_eq!(x, ((row * 8 + i) % 251) as f32);
            }
        }
    }
}

fn selected_embedding(last: bool, width: usize) -> Graph {
    let mut g = embedding_graph(&[2, 4], 16);
    let data = g.create_value(DataType::Float32, static_shape([2, 4, width]));
    let ids = g.inputs()[0];
    g.set_inputs(vec![data, ids]);
    let index = g.create_value(DataType::Int64, static_shape([2, 1]));
    let mut arg = Node::new(NodeId(0), "ArgMax", vec![Some(ids)], vec![index]);
    arg.attributes.insert("axis".into(), Attribute::Int(-1));
    arg.attributes
        .insert("select_last_index".into(), Attribute::Int(i64::from(last)));
    g.insert_node(arg);
    let selected = op(
        &mut g,
        "GatherND",
        &[data, index],
        &[2, width],
        &[("batch_dims", Attribute::Int(1))],
    );
    g.add_output(selected);
    g
}

#[test]
fn embedding_row_selection_is_private_and_batch_aligned() {
    let mut g = selected_embedding(false, 259);
    let p = plan(&g).unwrap();
    assert!(p.inputs.values().any(|(slot, t)| *slot == 1
        && matches!(
            t,
            Some(Transform::RowSelector {
                last: false,
                target: None
            })
        )));
    let gather = g.value(g.outputs()[1]).producer().unwrap();
    let index = g.node(gather).inputs()[1].unwrap();
    g.node_mut(gather).attributes_mut().clear();
    assert!(plan(&g).is_err());
    g.node_mut(gather)
        .attributes_mut()
        .insert("batch_dims".into(), Attribute::Int(1));
    g.add_output(index);
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_embedding_row_selection_compares_signed_ids_before_normalizing() {
    for width in [8, 259] {
        let data = (0..8 * width).map(|i| (i % 251) as f32).collect::<Vec<_>>();
        let ids = [-1i64, 3, 3, 1, 1, -1, 2, 2];
        for (last, rows) in [(false, [1, 6]), (true, [2, 7])] {
            let y = run_native_inputs(
                selected_embedding(last, width),
                &[&data],
                Some(bytemuck::cast_slice(&ids)),
            );
            assert_eq!(y[0][0], 120.);
            assert_eq!(
                y[1],
                rows.into_iter()
                    .flat_map(|r| data[r * width..r * width + width].iter().copied())
                    .collect::<Vec<_>>()
            );
        }
    }
}

fn masked_logits() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let scores = g.create_value(DataType::Float32, static_shape([1, 2, 2, 4]));
    let valid = g.create_value(DataType::Bool, static_shape([1, 1, 1, 4]));
    g.set_inputs(vec![scores, valid]);
    let triangle = weight(
        &mut g,
        DataType::Bool,
        &[1, 1, 2, 4],
        &[1u8, 0, 0, 0, 1, 1, 1, 0],
    );
    let mask = g.create_value(DataType::Bool, static_shape([1, 1, 2, 4]));
    g.insert_node(Node::new(
        NodeId(0),
        "And",
        vec![Some(valid), Some(triangle)],
        vec![mask],
    ));
    let yes = weight(&mut g, DataType::Float32, &[], &[0f32]);
    let no = weight(&mut g, DataType::Float32, &[], &[f32::MIN]);
    let bias = op(&mut g, "Where", &[mask, yes, no], &[1, 1, 2, 4], &[]);
    let x = op(&mut g, "Add", &[bias, scores], &[1, 2, 2, 4], &[]);
    let out = op(
        &mut g,
        "Softmax",
        &[x],
        &[1, 2, 2, 4],
        &[("axis", Attribute::Int(-1))],
    );
    g.add_output(out);
    g
}

#[test]
fn finite_mask_fusion_requires_private_bias_and_key_axis() {
    let mut g = masked_logits();
    plan(&g).unwrap();
    let sm = g.value(g.outputs()[0]).producer().unwrap();
    g.node_mut(sm)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(1));
    assert!(plan(&g).is_err());
    g.node_mut(sm).attributes_mut().clear();
    let add = g.value(g.node(sm).inputs()[0].unwrap()).producer().unwrap();
    g.add_output(g.node(add).inputs()[0].unwrap());
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_finite_mask_fusion_preserves_uniform_empty_rows() {
    let scores = [1., 2., 3., 4., 9., 0., 0., 7.].repeat(2);
    let y = run_native_inputs(masked_logits(), &[&scores], Some(&[0, 1, 1, 1]));
    for head in y[0].chunks_exact(8) {
        for (&v, want) in head.iter().zip([0.25, 0.25, 0.25, 0.25, 0., 0.5, 0.5, 0.]) {
            assert!((v - want).abs() < 0.002, "{head:?}");
        }
    }
}

fn schedule_lookup() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let data = g.create_value(DataType::Float32, static_shape([3, 4]));
    let idx = g.create_value(DataType::Int64, static_shape([]));
    g.set_inputs(vec![data, idx]);
    let row = op(&mut g, "Gather", &[data, idx], &[4], &[]);
    let c = weight(&mut g, DataType::Int64, &[], &[2i64]);
    let scalar = op(&mut g, "Gather", &[row, c], &[], &[]);
    let y = op(&mut g, "Mul", &[row, scalar], &[4], &[]);
    g.add_output(y);
    g
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scalar_gather_preserves_negative_rows() {
    let data = (0..12).map(|i| i as f32).collect::<Vec<_>>();
    let y = run_native_inputs(schedule_lookup(), &[&data], Some(&(-2i64).to_ne_bytes()));
    assert_eq!(y[0], [24., 30., 36., 42.]);
}

fn batch_split_scale() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 4, 3, 5]));
    let scale = g.create_value(DataType::Float32, static_shape([]));
    g.set_inputs(vec![x, scale]);
    let [a, b] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 4, 3, 5])));
    let mut split = Node::new(NodeId(0), "Split", vec![Some(x)], vec![a, b]);
    split
        .attributes
        .insert("num_outputs".into(), Attribute::Int(2));
    g.insert_node(split);
    let diff = op(&mut g, "Sub", &[b, a], &[1, 4, 3, 5], &[]);
    let scaled = op(&mut g, "Mul", &[diff, scale], &[1, 4, 3, 5], &[]);
    let y = op(&mut g, "Add", &[a, scaled], &[1, 4, 3, 5], &[]);
    g.add_output(y);
    g
}

#[test]
fn scalar_gather_and_batch_split_plan() {
    plan(&schedule_lookup()).unwrap();
    plan(&batch_split_scale()).unwrap();
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_batch_split_scale_keeps_channel_order() {
    let data = (0..120).map(|i| i as f32).collect::<Vec<_>>();
    let y = run_native(batch_split_scale(), &[&data, &[0.5]]);
    assert_eq!(y[0], &data[30..90]);
}

#[test]
fn constant_matrix_gather_accepts_vector_positions() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let table = weight(&mut g, DataType::Float32, &[3, 4], &[1f32; 12]);
    let ids = weight(&mut g, DataType::Int64, &[2], &[-1i64, 0]);
    let rows = op(&mut g, "Gather", &[table, ids], &[2, 4], &[]);
    let y = op(&mut g, "Add", &[x, rows], &[2, 4], &[]);
    g.add_output(y);
    plan(&g).unwrap();
}

fn infinite_attention_bias(hidden: f32) -> Graph {
    let mut g = visibility_graph(DataType::Bool);
    let attn = g.value(g.outputs()[0]).producer().unwrap();
    let mask = g.node(attn).inputs()[3].unwrap();
    let bias = weight(
        &mut g,
        DataType::Float32,
        &[1, 1, 2, 3],
        &[0f32, 1., 0., 0., 0., 0.],
    );
    let blocked = weight(&mut g, DataType::Float32, &[], &[hidden]);
    let selected = op(&mut g, "Where", &[mask, bias, blocked], &[1, 1, 2, 3], &[]);
    g.replace_input(attn, 3, Some(selected));
    g
}

#[test]
fn infinite_attention_bias_does_not_narrow_a_finite_sentinel() {
    plan(&infinite_attention_bias(f32::NEG_INFINITY)).unwrap();
    assert!(plan(&infinite_attention_bias(f32::MIN)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_infinite_attention_bias_keeps_hidden_rows_zero() {
    let values = [[2.; 8], [8.; 8], [4.; 8]].concat();
    let out = run_native_inputs(
        infinite_attention_bias(f32::NEG_INFINITY),
        &[&[0.; 32], &[0.; 24], &values],
        Some(&[1, 1, 0, 0, 0, 0]),
    );
    let e = std::f32::consts::E;
    for head in out[0].chunks_exact(16) {
        let expected = (2. + 8. * e) / (1. + e);
        assert!(
            head[..8].iter().all(|v| (v - expected).abs() < 0.01),
            "{head:?}"
        );
        assert_eq!(head[8..], [0.; 8]);
    }
}

fn fixed_gather(indices: &[i64]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([3, 1, 7]));
    g.add_input(x);
    let idx = weight(&mut g, DataType::Int64, &[indices.len()], indices);
    let y = op(
        &mut g,
        "Gather",
        &[x, idx],
        &[indices.len(), 1, 7],
        &[("axis", Attribute::Int(-3))],
    );
    g.add_output(y);
    g
}
#[test]
fn borrowed_index_table_folds_without_changing_the_partition_abi() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let table = g.create_value(DataType::Int64, static_shape([257]));
    g.set_initializer(
        table,
        WeightRef::Unresolved {
            dtype: DataType::Int64,
            dims: vec![257],
        },
    );
    g.add_input(table);
    let x = g.create_value(DataType::Float32, static_shape([3, 1, 7]));
    g.add_input(x);
    let offsets = weight(&mut g, DataType::Int64, &[3], &[-1i64, 0, 1]);
    let idx = g.create_value(DataType::Int64, static_shape([3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(table), Some(offsets)],
        vec![idx],
    ));
    let y = op(&mut g, "Gather", &[x, idx], &[3, 1, 7], &[]);
    g.add_output(y);
    let mut data = [0i64; 257];
    data[256] = 2;
    let check = |bytes: &[u8]| borrowed_plan(&g, &HashMap::from([(table, bytes)]));
    let plan = check(bytemuck::cast_slice(&data)).unwrap();
    assert_eq!(plan.inputs.len(), 1);
    assert_eq!(plan.inputs.values().next().unwrap().0, 1);
    assert!(matches!(
        g.initializer(table),
        Some(WeightRef::Unresolved { .. })
    ));
    assert!(check(bytemuck::cast_slice(&data[..256])).is_err());
    data[256] = 3;
    assert!(check(bytemuck::cast_slice(&data)).is_err());
}

#[test]
fn fixed_gather_bounds_runs_and_checks_indices() {
    plan(&fixed_gather(&[1, 2, -3, 1])).unwrap();
    assert!(plan(&fixed_gather(&[-4])).is_err());
    assert!(plan(&fixed_gather(&[1; 17])).is_err());
    plan(&fixed_gather(&[0, 1, 2].repeat(8))).unwrap();
}
#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_fixed_gather_preserves_run_order_and_duplicates() {
    let data = (0..21).map(|i| i as f32).collect::<Vec<_>>();
    let y = run_native(fixed_gather(&[1, 2, -3, 1]), &[&data]);
    assert_eq!(y[0], [&data[7..], &data[..14]].concat());
}

fn scalar_visibility(index: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let feed = g.create_value(DataType::Float32, static_shape([2]));
    g.add_input(feed);
    let i = weight(&mut g, DataType::Int64, &[], &[index]);
    let t = op(&mut g, "Gather", &[feed, i], &[], &[]);
    let limit = weight(&mut g, DataType::Float32, &[], &[1f32]);
    let flag = g.create_value(DataType::Bool, static_shape([]));
    g.insert_node(Node::new(
        NodeId(0),
        "Less",
        vec![Some(t), Some(limit)],
        vec![flag],
    ));
    let a = weight(&mut g, DataType::Float32, &[1, 4], &[2f32; 4]);
    let b = weight(&mut g, DataType::Float32, &[1, 4], &[-1f32; 4]);
    let y = op(&mut g, "Where", &[flag, a, b], &[1, 4], &[]);
    g.add_output(y);
    g
}

#[test]
fn scalar_visibility_compares_before_narrowing() {
    let g = scalar_visibility(-1);
    let plan = borrowed_plan(&g, &HashMap::new()).unwrap();
    let mask = plan
        .inputs
        .values()
        .find_map(|(_, transform)| match transform {
            Some(Transform::Mask(mask)) => Some(mask),
            _ => None,
        })
        .unwrap();
    for (value, expected) in [
        (1f32.next_down(), 1.),
        (1., 0.),
        (1f32.next_up(), 0.),
        (f32::NAN, 0.),
    ] {
        let mut dst = [-1.];
        mask.write(bytemuck::cast_slice(&[0f32, value]), &mut dst)
            .unwrap();
        assert_eq!(dst, [expected]);
    }
    assert!(mask.write(&[0; 4], &mut [0.]).is_err());
    for bad in [-3, 2] {
        assert!(build(&scalar_visibility(bad)).is_err());
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_scalar_visibility_selects_on_full_precision() {
    for (value, expected) in [(1f32.next_down(), 2.), (1., -1.)] {
        assert_eq!(
            run_native(scalar_visibility(-1), &[&[1., value]])[0],
            [expected; 4]
        );
    }
}

fn causal_visibility() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([3, 3]));
    g.add_input(x);
    let positions = weight(&mut g, DataType::Int64, &[3], &[2048i64, 2049, 2050]);
    let axes = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let column = g.create_value(DataType::Int64, static_shape([3, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(positions), Some(axes)],
        vec![column],
    ));
    let pred = g.create_value(DataType::Bool, static_shape([3, 3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(positions), Some(column)],
        vec![pred],
    ));
    let zero = weight(&mut g, DataType::Float32, &[1], &[0f32]);
    let y = op(&mut g, "Where", &[pred, x, zero], &[3, 3], &[]);
    g.add_output(y);
    g
}
#[test]
fn causal_visibility_folds_privately() {
    let g = causal_visibility();
    assert_eq!(borrowed_plan(&g, &HashMap::new()).unwrap().inputs.len(), 1);
    assert_eq!(g.num_nodes(), 3);
}
#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_causal_visibility_preserves_integer_order() {
    assert_eq!(
        run_native(causal_visibility(), &[&[1.; 9]])[0],
        [0., 1., 1., 0., 0., 1., 0., 0., 0.]
    );
}
fn group_visibility(len: usize, reverse: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let ids = g.create_value(DataType::Int64, static_shape([2, len]));
    g.add_input(ids);
    let mut pair = [(1i64, [2, 1, len]), (-1, [2, len, 1])].map(|(axis, shape)| {
        let axes = weight(&mut g, DataType::Int64, &[1], &[axis]);
        let v = op(&mut g, "Unsqueeze", &[ids, axes], &shape, &[]);
        g.value_mut(v).set_dtype(DataType::Int64);
        v
    });
    if reverse {
        pair.reverse();
    }
    let pred = op(&mut g, "Equal", &pair, &[2, len, len], &[]);
    g.value_mut(pred).set_dtype(DataType::Bool);
    let out = op(
        &mut g,
        "Cast",
        &[pred],
        &[2, len, len],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(out);
    g
}

#[test]
fn group_visibility_uses_one_exact_code_per_token() {
    let g = group_visibility(4096, false);
    let plan = build(&g).unwrap();
    let mask = plan
        .inputs
        .iter()
        .find_map(|(port, (_, t))| match t {
            Some(Transform::Mask(m)) => {
                assert_eq!(port.shape(), [2, 4096]);
                Some(m)
            }
            _ => None,
        })
        .unwrap();
    let ids: Vec<i64> = (0..4096)
        .map(|n| i64::MAX - n)
        .chain(std::iter::repeat_n(i64::MIN, 4096))
        .collect();
    let mut dst = vec![0f32; 8192];
    let bytes = bytemuck::cast_slice(&ids);
    assert!(mask.write(&bytes[1..], &mut dst).is_err());
    mask.write(bytes, &mut dst).unwrap();
    let codes: HashSet<_> = dst[..4096]
        .iter()
        .map(|&x| f16::from_f32(x).to_bits())
        .collect();
    assert_eq!(codes.len(), 4096);
    assert!(dst[4096..].iter().all(|&x| x == dst[4096]));
    assert!(build(&group_visibility(4097, false)).is_err());
    let mut g = group_visibility(3, false);
    let other = g.create_value(DataType::Int64, static_shape([2, 3]));
    g.add_input(other);
    let u = g.uses(g.inputs()[0])[0].0;
    g.replace_input(u, 0, Some(other));
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_group_visibility_compares_full_width_labels() {
    let ids = [i64::MAX, i64::MAX - 1, i64::MAX, i64::MIN, 0, 0];
    for reverse in [false, true] {
        let y = run_native_inputs(
            group_visibility(3, reverse),
            &[],
            Some(bytemuck::cast_slice(&ids)),
        );
        assert_eq!(
            y[0],
            [
                1., 0., 1., 0., 1., 0., 1., 0., 1., 1., 0., 0., 0., 1., 1., 0., 1., 1.
            ]
        );
    }
}

fn integer_gather() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Int64, static_shape([2, 3]));
    g.add_input(x);
    let indices = weight(&mut g, DataType::Int64, &[4], &[-1i64, 0, 1, 1]);
    let y = op(
        &mut g,
        "Gather",
        &[x, indices],
        &[2, 4],
        &[("axis", Attribute::Int(-1))],
    );
    g.value_mut(y).set_dtype(DataType::Int64);
    let z = op(&mut g, "Cast", &[y], &[2, 4], &[("to", Attribute::Int(1))]);
    g.add_output(z);
    g
}
#[test]
fn integer_gather_promotes_only_fixed_selections() {
    let mut g = integer_gather();
    build(&g).unwrap();
    let gather = g.node(g.uses(g.inputs()[0])[0].0);
    let idx = gather.inputs()[1].unwrap();
    g.add_input(idx);
    assert!(build(&g).is_err());
}
#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_integer_gather_keeps_duplicates() {
    let x = [4i64, 8, 16, -1, -2, -3];
    let y = run_native_inputs(integer_gather(), &[], Some(bytemuck::cast_slice(&x)));
    assert_eq!(y[0], [16., 4., 8., 8., -3., -1., -2., -2.]);
}

#[test]
fn fourier_suffix_requires_fixed_coordinates() {
    let mut g = fourier_coordinates(
        false,
        Some(false),
        2,
        false,
        None,
        CoordinateSuffix::Concat(0.375),
    );
    let count = |g: &Graph| {
        build(g)
            .unwrap()
            .inputs
            .values()
            .filter(|(_, t)| matches!(t, Some(Transform::Fourier(_))))
            .count()
    };
    assert_eq!(count(&g), 2);
    for (pads, expected) in [([0, 1], 2), ([0, 2], 2), ([1, 0], 0), ([1, 1], 0)] {
        let mut padded = fourier_coordinates(
            false,
            Some(false),
            2,
            false,
            None,
            CoordinateSuffix::Pad(pads, None),
        );
        assert_eq!(count(&padded), expected);
        let id = padded
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "Pad")
            .unwrap()
            .0;
        padded
            .node_mut(id)
            .attributes_mut()
            .insert("mode".into(), Attribute::String(b"edge".to_vec()));
        assert_eq!(count(&padded), 0);
    }
    let fixed = g
        .nodes()
        .values()
        .find(|n| n.op_type == "Concat" && n.attr("axis").unwrap().as_int() == Some(0))
        .unwrap()
        .inputs()[1]
        .unwrap();
    g.add_input(fixed);
    assert_eq!(count(&g), 0);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_fourier_suffix_bypasses_live_scale() {
    for (suffix, fill) in [
        (CoordinateSuffix::Concat(0.375), 0.375),
        (CoordinateSuffix::Pad([0, 1], None), 0.),
        (CoordinateSuffix::Pad([0, 1], Some(0.375)), 0.375),
    ] {
        let g = fourier_coordinates(false, Some(true), 2, false, None, suffix);
        let outputs = run_native(g, &[&[0.431, 0.731]]);
        for (j, x) in [0.431f32 * 1000., 0.731 * 1000., fill]
            .into_iter()
            .enumerate()
        {
            for (i, w) in [0.94537, 0.5002, -0.24433].into_iter().enumerate() {
                let (s, c) = (x * w).sin_cos();
                let k = j * 6 + i;
                for (row, a, b) in [(&outputs[0], s, c), (&outputs[1], c, s)] {
                    assert!((row[k] + a).abs() < 0.001 && (row[k + 3] + b).abs() < 0.001);
                }
            }
        }
    }
}

fn summed_mask() -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 3]));
    g.add_input(x);
    let axis = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let sum = op(&mut g, "ReduceSum", &[x, axis], &[2, 1], &[]);
    let idx = op(
        &mut g,
        "Cast",
        &[sum],
        &[2, 1],
        &[("to", Attribute::Int(7))],
    );
    g.value_mut(idx).set_dtype(DataType::Int64);
    (g, x, idx)
}

fn prefix_visibility(columns: [i64; 3], fill: f32) -> Graph {
    let (mut g, _, idx) = summed_mask();
    let table = weight(&mut g, DataType::Int64, &[4], &[i64::MIN, 1, 2, i64::MAX]);
    let count = op(&mut g, "Gather", &[table, idx], &[2, 1], &[]);
    g.value_mut(count).set_dtype(DataType::Int64);
    let ids = weight(&mut g, DataType::Int64, &[3], &columns);
    let mask = op(&mut g, "Less", &[ids, count], &[2, 3], &[]);
    let one = weight(&mut g, DataType::Float32, &[], &[fill]);
    let shape = weight(&mut g, DataType::Int64, &[2], &[2i64, 2]);
    let tail = op(&mut g, "Expand", &[one, shape], &[2, 2], &[]);
    let extra = op(
        &mut g,
        "Cast",
        &[tail],
        &[2, 2],
        &[("to", Attribute::Int(9))],
    );
    let combined = op(
        &mut g,
        "Concat",
        &[mask, extra],
        &[2, 5],
        &[("axis", Attribute::Int(1))],
    );
    for v in [mask, extra, combined] {
        g.value_mut(v).set_dtype(DataType::Bool);
    }
    let y = op(
        &mut g,
        "Cast",
        &[combined],
        &[2, 5],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(y);
    g
}

#[test]
fn prefix_visibility_requires_private_indices_and_binary_segments() {
    let mut g = prefix_visibility([0, 1, 2], 1.);
    let plan = build(&g).unwrap();
    let mask = plan
        .inputs
        .values()
        .find_map(|(_, t)| match t {
            Some(Transform::Mask(m)) => Some(m),
            _ => None,
        })
        .unwrap();
    let mut dst = [-1.; 6];
    mask.write(bytemuck::cast_slice(&[0f32, 0., 0., -1., 0., 0.]), &mut dst)
        .unwrap();
    assert_eq!(dst, [0., 0., 0., 1., 1., 1.]);
    for invalid in [4f32, -5., f32::NAN] {
        assert!(
            mask.write(bytemuck::cast_slice(&[invalid; 6]), &mut dst)
                .is_err()
        );
    }
    let index = g
        .nodes()
        .values()
        .find(|n| n.op_type == "Gather")
        .unwrap()
        .inputs()[1]
        .unwrap();
    let leak = op(
        &mut g,
        "Cast",
        &[index],
        &[2, 1],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(leak);
    assert!(build(&g).is_err());
    assert!(build(&prefix_visibility([0, 2, 1], 1.)).is_err());
    assert!(build(&prefix_visibility([0, 1, 2], 0.5)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_prefix_visibility_sums_before_narrowing() {
    let out = run_native(
        prefix_visibility([0, 1, 2], 1.),
        &[&[1., 0.9999, 0., 1., 1., 1.]],
    );
    assert_eq!(out[0], [1., 0., 0., 1., 1., 1., 1., 1., 1., 1.]);
}

fn repeated_scale() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let values: Vec<_> = (0..24).map(|i| (i as f32 - 10.) / 32.).collect();
    let scale = weight(&mut g, DataType::Float32, &[24], &values);
    for (rows, kind) in [(3, "Mul"), (6, "Mul"), (1, "Add")] {
        let shape = [2, rows, 24];
        let x = g.create_value(DataType::Float32, static_shape(shape));
        g.add_input(x);
        let out = op(&mut g, kind, &[x, scale], &shape, &[]);
        g.add_output(out);
    }
    g
}

#[test]
fn repeated_scale_uses_distinct_mil_constants_with_one_payload() {
    let p = plan(&repeated_scale()).unwrap();
    let mil = p
        .graph
        .program(&p.outputs, &[Float32; 3])
        .unwrap()
        .mil()
        .unwrap();
    assert_eq!(mil.text.matches(" = const(").count(), 3);
    assert_eq!(u32::from_le_bytes(mil.weights[..4].try_into().unwrap()), 1);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_repeated_scale_preserves_each_channel() {
    let out = run_native(repeated_scale(), &[&[2.; 144], &[3.; 288], &[1.; 48]]);
    for (i, values) in out.iter().enumerate() {
        for (j, &actual) in values.iter().enumerate() {
            let scale = ((j % 24) as f32 - 10.) / 32.;
            assert_eq!(actual, [2. * scale, 3. * scale, 1. + scale][i]);
        }
    }
}

fn shared_patch_filter() -> (Graph, ValueId) {
    let (mut g, _, _) = patch_filter(false, true);
    let conv = g.node(g.value(g.outputs()[0]).producer().unwrap());
    let filter = conv.inputs()[1].unwrap();
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 2, 3]));
    g.add_input(x);
    let y = op(
        &mut g,
        "Conv",
        &[x, filter],
        &[1, 2, 1, 1],
        &[("strides", Attribute::Ints(vec![2, 3]))],
    );
    g.add_output(y);
    (g, filter)
}

#[test]
fn shared_patch_filter_only_accepts_filter_consumers() {
    let (mut g, filter) = shared_patch_filter();
    let p = plan(&g).unwrap();
    let mil = p
        .graph
        .program(&p.outputs, &[Float32; 2])
        .unwrap()
        .mil()
        .unwrap();
    assert_eq!(mil.text.matches(" = conv(").count(), 2);
    assert_eq!(mil.text.matches(" = const(").count(), 1);
    assert!(!mil.text.contains("reshape("));
    let leaked = op(&mut g, "Neg", &[filter], &[2, 2, 2, 3], &[]);
    g.add_output(leaked);
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_shared_patch_filter_preserves_both_planes() {
    let (g, _) = shared_patch_filter();
    let out = run_native(g, &[&[1.; 48], &[2.; 12]]);
    for (i, y) in out.iter().enumerate() {
        for (channel, values) in y.chunks_exact(y.len() / 2).enumerate() {
            let expected = (66 + 144 * channel) as f32 / 32. * (i + 1) as f32;
            assert!(values.iter().all(|&v| v == expected));
        }
    }
}

fn coordinate_bank(start: i64, pad: bool) -> Graph {
    coordinate_rows(start, pad, 3)
}

fn coordinate_rows(start: i64, pad: bool, tokens: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let src = g.create_value(DataType::Float32, static_shape([2, 3, tokens]));
    g.add_input(src);
    let first = weight(&mut g, DataType::Int64, &[1], &[start]);
    let end = weight(&mut g, DataType::Int64, &[1], &[start + 2]);
    let axis = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let x = op(
        &mut g,
        "Slice",
        &[src, first, end, axis],
        &[2, 2, tokens],
        &[],
    );
    let base = weight(&mut g, DataType::Float32, &[1, 2, 1], &[12f32, 20.]);
    let x = op(&mut g, "Div", &[x, base], &[2, 2, tokens], &[]);
    let x = op(
        &mut g,
        "Transpose",
        &[x],
        &[2, tokens, 2],
        &[("perm", Attribute::Ints(vec![0, 2, 1]))],
    );
    let two = weight(&mut g, DataType::Float32, &[], &[2f32]);
    let one = weight(&mut g, DataType::Float32, &[], &[1f32]);
    let x = op(&mut g, "Mul", &[x, two], &[2, tokens, 2], &[]);
    let x = op(&mut g, "Sub", &[x, one], &[2, tokens, 2], &[]);
    let axis = weight(&mut g, DataType::Int64, &[1], &[2i64]);
    let x = op(&mut g, "Unsqueeze", &[x, axis], &[2, tokens, 1, 2], &[]);
    let freq = weight(&mut g, DataType::Float32, &[2, 1], &[1.57f32, 15707.963]);
    let x = op(&mut g, "Mul", &[x, freq], &[2, tokens, 2, 2], &[]);
    let shape = weight(&mut g, DataType::Int64, &[3], &[2i64, tokens as i64, 4]);
    let x = op(&mut g, "Reshape", &[x, shape], &[2, tokens, 4], &[]);
    let width = if pad { 5 } else { 4 };
    let x = if pad {
        let pads = weight(&mut g, DataType::Int64, &[6], &[0i64, 0, 1, 0, 0, 0]);
        op(&mut g, "Pad", &[x, pads], &[2, tokens, width], &[])
    } else {
        x
    };
    for kind in ["Sin", "Cos"] {
        let y = op(&mut g, kind, &[x], &[2, tokens, width], &[]);
        let z = op(&mut g, "Neg", &[y], &[2, tokens, width], &[]);
        g.add_output(z);
    }
    g
}

#[test]
fn coordinate_bank_tiles_only_complete_rows() {
    for (tokens, expected) in [
        (1024, Some(vec![16384])),
        (1025, None),
        (2048, Some(vec![256, 128])),
    ] {
        let plan = build(&coordinate_rows(0, false, tokens)).unwrap();
        let shape = plan.inputs.iter().find_map(|(port, (_, transform))| {
            matches!(transform, Some(Transform::Coordinates(_))).then(|| port.shape().to_vec())
        });
        assert_eq!(shape, expected);
    }
}

#[test]
fn coordinate_bank_key_tracks_content_and_failed_writes() {
    let key = crate::CoordinateKey::default();
    let mut bytes = [1, 2, 3, 4];
    key.stage(&bytes, || Ok(())).unwrap();
    key.stage(&bytes, || panic!("repeated write")).unwrap();
    bytes[3] = 5;
    assert!(
        key.stage(&bytes, || Err(crate::error("incomplete")))
            .is_err()
    );
    bytes[3] = 4;
    let mut wrote = false;
    key.stage(&bytes, || {
        wrote = true;
        Ok(())
    })
    .unwrap();
    assert!(wrote);

    let large = vec![0; 256 * 1024 + 1];
    key.stage(&large, || Ok(())).unwrap();
    assert!(key.stage(&large, || Err(crate::error("uncached"))).is_err());
}

#[test]
fn coordinate_bank_reuses_only_matching_axes_within_a_batch() {
    let plan = build(&coordinate_bank(0, true)).unwrap();
    let bank = plan
        .inputs
        .values()
        .find_map(|(_, t)| match t {
            Some(Transform::Coordinates(bank)) => Some(bank),
            _ => None,
        })
        .unwrap();
    let input = [
        1f32, 1., 3., 4., 5., 5., 0., 0., 0., 3., 2., 2., 6., 6., 7., 0., 0., 0.,
    ];
    let mut table = [f32::NAN; 60];
    bank.write(bytemuck::cast_slice(&input), &mut table)
        .unwrap();
    for (i, row) in table[..30].chunks_exact(5).enumerate() {
        let c = &table[30 + i * 5..][..5];
        assert_eq!((row[0], c[0]), (0., 1.));
        for j in 0..4 {
            let axis = j % 2;
            let value = input[i / 3 * 9 + axis * 3 + i % 3];
            let angle = (value / [12., 20.][axis] * 2. - 1.) * [1.57f32, 15707.963][j / 2];
            assert_eq!((row[j + 1], c[j + 1]), angle.sin_cos());
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_tiled_coordinate_bank() {
    let tokens = 2048;
    let data = (0..6 * tokens)
        .map(|i| {
            let t = i % tokens;
            let p = if (i / tokens) % 3 == 0 {
                t / 64
            } else {
                t % 64
            };
            (p as f32 + 0.123 + (i / (3 * tokens)) as f32) * 0.031
        })
        .collect::<Vec<_>>();
    let out = run_native(coordinate_rows(0, false, tokens), &[&data]);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].len(), tokens * 8);
    assert_eq!(out[1].len(), tokens * 8);
    for (i, (&s, &c)) in out[0].iter().zip(&out[1]).enumerate() {
        let axis = i % 2;
        let x = data[(i / (tokens * 4) * 3 + axis) * tokens + i / 4 % tokens];
        let angle = (x / [12., 20.][axis] * 2. - 1.) * [1.57f32, 15707.963][i / 2 % 2];
        assert!((s + angle.sin()).abs() < 0.001);
        assert!((c + angle.cos()).abs() < 0.001);
    }
}

#[test]
fn coordinate_bank_requires_leading_axes_and_immutable_divisors() {
    for pad in [true, false] {
        let mut g = coordinate_bank(0, pad);
        let plan = build(&g).unwrap();
        let banks = plan
            .inputs
            .iter()
            .filter_map(|(port, (_, transform))| match transform {
                Some(Transform::Coordinates(bank)) => Some((port, bank)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(banks.len(), 1);
        for (port, bank) in banks {
            assert_eq!(port.shape(), [if pad { 60 } else { 48 }]);
            assert!(bank.write(&[], &mut [0.; 24]).is_err());
        }
        let divisor = g
            .nodes()
            .values()
            .find(|n| n.op_type == "Div")
            .unwrap()
            .inputs()[1]
            .unwrap();
        g.add_input(divisor);
        for graph in [g, coordinate_bank(1, pad)] {
            if let Ok(plan) = build(&graph) {
                assert!(
                    !plan
                        .inputs
                        .values()
                        .any(|(_, t)| matches!(t, Some(Transform::Coordinates(_))))
                );
            }
        }
    }
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_coordinate_bank_preserves_axis_order_and_large_phases() {
    let input: Vec<f32> = (0..18).map(|i| 0.1 + i as f32 * 0.031).collect();
    for pad in [false, true] {
        let out = run_native(coordinate_bank(0, pad), &[&input]);
        let mut phases = Vec::new();
        for batch in input.chunks_exact(9) {
            for token in 0..3 {
                if pad {
                    phases.push(0.);
                }
                for f in [1.57f32, 15707.963] {
                    phases.push((batch[token] / 12. * 2. - 1.) * f);
                    phases.push((batch[token + 3] / 20. * 2. - 1.) * f);
                }
            }
        }
        assert_eq!(out[0].len(), phases.len());
        for (i, p) in phases.iter().enumerate() {
            assert!((out[0][i] + p.sin()).abs() < 0.001);
            assert!((out[1][i] + p.cos()).abs() < 0.001);
        }
    }
}

fn offset_tables(second_rows: usize) -> (Graph, ValueId) {
    let (mut g, x, idx) = summed_mask();
    let pred = op(&mut g, "Cast", &[x], &[2, 3], &[("to", Attribute::Int(9))]);
    g.value_mut(pred).set_dtype(DataType::Bool);
    let columns = weight(&mut g, DataType::Int64, &[3], &[0i64, 1, 2]);
    let offsets = op(&mut g, "Sub", &[columns, idx], &[2, 3], &[]);
    g.value_mut(offsets).set_dtype(DataType::Int64);
    let hidden = weight(&mut g, DataType::Int64, &[], &[-1i64]);
    let ids = op(&mut g, "Where", &[pred, offsets, hidden], &[2, 3], &[]);
    g.value_mut(ids).set_dtype(DataType::Int64);
    for (i, rows) in [5, second_rows].into_iter().enumerate() {
        let data = (0..rows * 4)
            .map(|j| (j + 32 * i) as f32)
            .collect::<Vec<_>>();
        let table = weight(&mut g, DataType::Float32, &[1, rows, 4], &data);
        let shape = weight(&mut g, DataType::Int64, &[2], &[rows as i64, 4]);
        let matrix = op(&mut g, "Reshape", &[table, shape], &[rows, 4], &[]);
        let y = op(&mut g, "Gather", &[matrix, ids], &[2, 3, 4], &[]);
        g.add_output(y);
    }
    (g, ids)
}

#[test]
fn offset_tables_require_one_private_row_domain() {
    let (mut g, ids) = offset_tables(5);
    let p = build(&g).unwrap();
    let offsets = p
        .inputs
        .values()
        .filter_map(|(_, t)| match t {
            Some(Transform::Offsets(o)) => Some(o),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(offsets.len(), 1);
    let buf = ane::TensorData::from_slice(&[0u16; 6], [2, 3]).unwrap();
    let mask = [1f32, 0.9999, 0., 1., 1., 1.];
    offsets[0].write(bytemuck::cast_slice(&mask), &buf).unwrap();
    assert_eq!(&*buf.read::<u16>().unwrap(), &[4, 0, 4, 2, 3, 4]);
    for x in [10f32, f32::INFINITY, f32::NAN] {
        assert!(
            offsets[0]
                .write(bytemuck::cast_slice(&[x; 6]), &buf)
                .is_err()
        );
    }
    let escaped = op(
        &mut g,
        "Cast",
        &[ids],
        &[2, 3],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(escaped);
    assert!(build(&g).is_err());
    assert!(build(&offset_tables(6).0).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_offset_tables_share_indices_without_rounding() {
    let out = run_native(offset_tables(5).0, &[&[1., 0.9999, 0., 1., 1., 1.]]);
    for (i, actual) in out.iter().enumerate() {
        let expected = [4, 0, 4, 2, 3, 4]
            .into_iter()
            .flat_map(|r| (0..4).map(move |j| (i * 32 + 4 * r + j) as f32))
            .collect::<Vec<_>>();
        assert_eq!(actual, &expected);
    }
}

fn length_visibility() -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let lengths = g.create_value(DataType::Int64, static_shape([2]));
    g.add_input(lengths);
    let axis = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let limit = op(&mut g, "Unsqueeze", &[lengths, axis], &[2, 1], &[]);
    g.value_mut(limit).set_dtype(DataType::Int64);
    let ids = weight(&mut g, DataType::Int64, &[4], &[-1i64, 0, 2048, 2049]);
    let mask = op(&mut g, "Less", &[ids, limit], &[2, 4], &[]);
    g.value_mut(mask).set_dtype(DataType::Bool);
    let y = op(
        &mut g,
        "Cast",
        &[mask],
        &[2, 4],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(y);
    let choose = weight(&mut g, DataType::Bool, &[4], &[1u8, 0, 0, 1]);
    let selected = op(&mut g, "Where", &[choose, limit, ids], &[2, 4], &[]);
    g.value_mut(selected).set_dtype(DataType::Int64);
    let tail = weight(&mut g, DataType::Int64, &[2, 1], &[7i64, 8]);
    let positions = op(
        &mut g,
        "Concat",
        &[selected, tail],
        &[2, 5],
        &[("axis", Attribute::Int(-1))],
    );
    g.value_mut(positions).set_dtype(DataType::Int64);
    let z = op(
        &mut g,
        "Cast",
        &[positions],
        &[2, 5],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(z);
    (g, ids, selected)
}

#[test]
fn length_visibility_compares_before_cast_and_rejects_integer_math() {
    let (mut g, ids, selected) = length_visibility();
    let p = build(&g).unwrap();
    let mask = p
        .inputs
        .values()
        .find_map(|(_, t)| match t {
            Some(Transform::Mask(m)) => Some(m),
            _ => None,
        })
        .unwrap();
    let mut out = [0.; 8];
    mask.write(bytemuck::cast_slice(&[2049i64, 0]), &mut out)
        .unwrap();
    assert_eq!(out, [1., 1., 1., 0., 1., 0., 0., 0.]);
    mask.write(bytemuck::cast_slice(&[i64::MIN, i64::MAX]), &mut out)
        .unwrap();
    assert_eq!(out, [0., 0., 0., 0., 1., 1., 1., 1.]);
    let sum = op(&mut g, "Add", &[selected, ids], &[2, 4], &[]);
    g.value_mut(sum).set_dtype(DataType::Int64);
    let leaked = op(
        &mut g,
        "Cast",
        &[sum],
        &[2, 4],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(leaked);
    assert!(build(&g).is_err());
    let (mut g, ids, _) = length_visibility();
    g.add_input(ids);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_length_visibility_separates_predicates_and_positions() {
    let y = run_native_inputs(
        length_visibility().0,
        &[],
        Some(bytemuck::cast_slice(&[2049i64, 0])),
    );
    assert_eq!(y[0], [1., 1., 1., 0., 1., 0., 0., 0.]);
    // The position output is FP16 compute. The Less predicate above must
    // still distinguish 2048 from 2049 before any narrowing.
    // 2049 is exactly halfway between adjacent FP16 values.
    let rounded = y[1][0];
    assert!(rounded == 2048. || rounded == 2050.);
    assert_eq!(
        y[1],
        [rounded, 0., 2048., rounded, 7., 0., 0., 2048., 0., 8.]
    );
}

fn round_trip_cast(rows: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([rows, 1024]));
    g.add_input(x);
    let x = op(&mut g, "Identity", &[x], &[rows, 1024], &[]);
    let t = op(
        &mut g,
        "Cast",
        &[x],
        &[rows, 1024],
        &[("to", Attribute::Int(16))],
    );
    g.value_mut(t).set_dtype(DataType::BFloat16);
    let y = op(
        &mut g,
        "Cast",
        &[t],
        &[rows, 1024],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(y);
    g
}

#[test]
fn bf16_round_trip_requires_private_computed_activations() {
    let mut g = round_trip_cast(1);
    let p = build(&g).unwrap();
    let mil = p
        .graph
        .program(&p.outputs, &[Float32])
        .unwrap()
        .mil()
        .unwrap();
    assert!(mil.text.contains("floor("));
    let mid = g.node(NodeId(1)).outputs()[0].unwrap();
    g.add_output(mid);
    assert!(build(&g).is_err());

    let mut g = round_trip_cast(1);
    let x = g.inputs()[0];
    let cast = g.node(NodeId(1)).clone();
    g.replace_node(NodeId(1), cast.with_inputs(vec![Some(x)]));
    assert!(build(&g).is_err());

    let mut g = fourier_pair(false);
    let coord = g.inputs()[0];
    let input = g.create_value(DataType::Float32, static_shape([1]));
    g.set_inputs(vec![input]);
    let computed = op(&mut g, "Identity", &[input], &[1], &[]);
    let narrow = g.create_value(DataType::BFloat16, static_shape([1]));
    for (x, y, to) in [(computed, narrow, 16), (narrow, coord, 1)] {
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
        cast.attributes.insert("to".into(), Attribute::Int(to));
        g.insert_node(cast);
    }
    let plan = build(&g).unwrap();
    assert!(plan.inputs.values().all(|(_, t)| t.is_none()));
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_bf16_round_trip() {
    let data = (0..0x7c00)
        .flat_map(|i| [-1., 1.].map(|sign| sign * half::f16::from_bits(i).to_f32()))
        .collect::<Vec<_>>();
    let y = run_native(round_trip_cast(data.len() / 1024), &[&data]);
    for (&a, &v) in data.iter().zip(&y[0]) {
        let wanted = half::f16::from_f32(half::bf16::from_f32(a).to_f32()).to_f32();
        assert_eq!(v, wanted, "{a}");
    }
}

fn feed_cast(g: &mut Graph, x: ValueId, y: ValueId) {
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(g.value(y).dtype().to_onnx().into()),
    );
    g.insert_node(cast);
}

fn truncated_coordinates(fourier: bool) -> (Graph, ValueId) {
    let mut g = if fourier {
        fourier_rows(false, Some(false), 4, false)
    } else {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let coord = g.create_value(DataType::Float32, static_shape([4]));
        g.add_input(coord);
        let neg = op(&mut g, "Neg", &[coord], &[4], &[]);
        g.add_output(neg);
        g
    };
    let coord = g.inputs()[0];
    let input = g.create_value(DataType::Float32, static_shape([4]));
    g.set_inputs(vec![input]);
    let integer = g.create_value(DataType::Int64, static_shape([4]));
    feed_cast(&mut g, input, integer);
    feed_cast(&mut g, integer, coord);
    let neg = op(&mut g, "Neg", &[input], &[4], &[]);
    g.add_output(neg);
    (g, integer)
}

#[test]
fn truncate_before_fourier_scaling_only_on_private_branch() {
    let (mut g, integer) = truncated_coordinates(true);
    let p = build(&g).unwrap();
    assert!(p.inputs.values().any(|(slot, t)| *slot == 0 && t.is_none()));
    let mut count = 0;
    for (_, transform) in p.inputs.values() {
        if let Some(Transform::Fourier(f)) = transform {
            for (val, expected) in [(1.99999, 1f32), (-1.99999, -1.), (-0.99999, 0.)] {
                let mut dst = [0.; 6];
                f.write(val, &mut dst);
                let (s, c) = (expected * 1000. * 0.94537).sin_cos();
                assert!([(s, c), (c, s)].contains(&(dst[0], dst[3])));
            }
            count += 1;
        }
    }
    assert_eq!(count, 2);
    g.add_output(integer);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_truncation_does_not_round_or_change_siblings() {
    let (g, _) = truncated_coordinates(false);
    let out = run_native(g, &[&[1.99999, -1.99999, -0.99999, 2.5]]);
    assert_eq!(out[0], [-1., 1., 0., -2.]);
    assert_eq!(out[1], [-2., 2., 1., -2.5]);
}

fn lifted_mask() -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 2]));
    g.add_input(x);
    let axes = weight(&mut g, DataType::Int64, &[2], &[1i64, -2]);
    let shape = [2, 1, 1, 2];
    let view = op(&mut g, "Unsqueeze", &[x, axes], &shape, &[]);
    let m = g.create_value(DataType::Bool, static_shape(shape));
    feed_cast(&mut g, view, m);
    let a = weight(&mut g, DataType::Float32, &shape, &[2f32; 4]);
    let b = weight(&mut g, DataType::Float32, &[1], &[-1f32]);
    let y = op(&mut g, "Where", &[m, a, b], &shape, &[]);
    g.add_output(y);
    (g, axes)
}

#[test]
fn lifted_visibility_requires_fixed_axes() {
    let (mut g, axes) = lifted_mask();
    assert!(
        build(&g)
            .unwrap()
            .inputs
            .values()
            .any(|(_, t)| matches!(t, Some(Transform::Mask(_))))
    );
    g.add_input(axes);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_lifted_visibility_keeps_tiny_nonzero() {
    let out = run_native(lifted_mask().0, &[&[0., -1e-30, 1e-30, -0.]]);
    assert_eq!(out[0], [-1., 2., 2., -1.]);
}

fn gathered_filter(last: i64) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 3, 2]));
    g.add_input(x);
    let w = weight(
        &mut g,
        DataType::Float32,
        &[2, 2, 2],
        &[1f32, 2., 3., 4., 5., 6., 7., 8.],
    );
    let ids = weight(&mut g, DataType::Int64, &[3], &[-1i64, 0, last]);
    let taps = op(
        &mut g,
        "Gather",
        &[w, ids],
        &[2, 2, 3],
        &[("axis", Attribute::Int(-1))],
    );
    let axis = weight(&mut g, DataType::Int64, &[1], &[3i64]);
    let filter = op(&mut g, "Unsqueeze", &[taps, axis], &[2, 2, 3, 1], &[]);
    let y = op(&mut g, "Conv", &[x, filter], &[1, 2, 1, 2], &[]);
    g.add_output(y);
    (g, ids)
}

#[test]
fn gathered_filter_is_one_constant_and_requires_fixed_valid_taps() {
    let (mut g, ids) = gathered_filter(1);
    let p = build(&g).unwrap();
    let mil = p
        .graph
        .program(&p.outputs, &[Float32])
        .unwrap()
        .mil()
        .unwrap();
    assert_eq!(mil.text.matches(" = const(").count(), 1);
    assert!(!mil.text.contains("gather(") && !mil.text.contains("reshape("));
    g.add_input(ids);
    assert!(build(&g).is_err());
    assert!(build(&gathered_filter(2).0).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_gathered_filter_keeps_repeated_negative_taps() {
    let out = run_native(
        gathered_filter(1).0,
        &[&[1., 0., 0., 1., 2., 0., 0., 1., 1., 0., 0., 2.]],
    );
    assert_eq!(out[0], [9., 13., 25., 29.]);
}

fn batch_views(perm: &[i64], join: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 3, 2]));
    g.add_input(x);
    let axes = weight(&mut g, DataType::Int64, &[2], &[0i64, 4]);
    let expanded = op(&mut g, "Unsqueeze", &[x, axes], &[1, 2, 3, 2, 1], &[]);
    let t = op(
        &mut g,
        "Transpose",
        &[expanded],
        &[1, 3, 2, 2, 1],
        &[("perm", Attribute::Ints(perm.to_vec()))],
    );
    let sizes = weight(&mut g, DataType::Int64, &[2], &[1i64, 1]);
    let outputs = [0, 1].map(|_| g.create_value(DataType::Float32, static_shape([1, 3, 1, 2, 1])));
    let mut split = Node::new(
        NodeId(0),
        "Split",
        vec![Some(t), Some(sizes)],
        outputs.to_vec(),
    );
    split.attributes.insert("axis".into(), Attribute::Int(-3));
    g.insert_node(split);
    let joined = op(
        &mut g,
        "Concat",
        &[outputs[1], outputs[0]],
        &[1, 3, 2, 2, 1],
        &[("axis", Attribute::Int(join))],
    );
    let sum = op(&mut g, "Sub", &[joined, t], &[1, 3, 2, 2, 1], &[]);
    let shape = weight(&mut g, DataType::Int64, &[2], &[3i64, 4]);
    let y = op(&mut g, "Reshape", &[sum, shape], &[3, 4], &[]);
    g.add_output(y);
    g
}

#[test]
fn private_batch_views_require_an_invariant_leading_axis() {
    let valid = [0, 2, 1, 3, 4];
    assert!(build(&batch_views(&valid, 2)).is_ok());
    assert!(build(&batch_views(&valid, 0)).is_err());
    assert!(build(&batch_views(&[4, 2, 1, 3, 0], 2)).is_err());
    assert!(build(&batch_views(&[0, 2, 1, 1, 4], 2)).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_private_batch_views_remap_split_and_concat_axes() {
    let x = std::array::from_fn::<_, 12, _>(|i| (i * i) as f32);
    let out = run_native(batch_views(&[0, 2, 1, 3, 4], -3), &[&x]);
    for (row, y) in out[0].chunks_exact(4).enumerate() {
        let a = x[6 + 2 * row] - x[2 * row];
        let b = x[7 + 2 * row] - x[2 * row + 1];
        assert_eq!(y, [a, b, -a, -b]);
    }
}

fn prefix_scatter(width: usize, channels: usize) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let count = 2 * width;
    let updates = g.create_value(DataType::Float32, static_shape([count, channels]));
    let mask = g.create_value(DataType::Bool, static_shape([2, width]));
    g.set_inputs(vec![updates, mask]);
    let src = g.create_value(DataType::Float32, static_shape([2, width]));
    feed_cast(&mut g, mask, src);
    let cast = g.create_value(DataType::Int64, static_shape([2, width]));
    feed_cast(&mut g, src, cast);
    let axis = weight(&mut g, DataType::Int64, &[], &[1i64]);
    let axis_vec = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let batch = weight(&mut g, DataType::Int64, &[2], &[0i64, width as i64]);
    let shape = weight(&mut g, DataType::Int64, &[3], &[2i64, 1, 1]);
    let flat = weight(&mut g, DataType::Int64, &[2], &[count as i64, 1]);
    let size = weight(
        &mut g,
        DataType::Int64,
        &[2],
        &[count as i64, channels as i64],
    );
    let mut integer = |kind: &str, args: &[ValueId], dims: &[usize]| {
        let y = g.create_value(DataType::Int64, static_shape(dims.iter().copied()));
        let mut n = Node::new(
            NodeId(0),
            kind,
            args.iter().copied().map(Some).collect(),
            vec![y],
        );
        if kind == "CumSum" {
            n.attributes.insert("exclusive".into(), Attribute::Int(1));
        }
        g.insert_node(n);
        y
    };
    let sum = integer("CumSum", &[cast, axis], &[2, width]);
    let lifted = integer("Unsqueeze", &[sum, axis_vec], &[2, 1, width]);
    let offsets = integer("Reshape", &[batch, shape], &[2, 1, 1]);
    let dest = integer("Add", &[lifted, offsets], &[2, 1, width]);
    let ids = integer("Reshape", &[dest, flat], &[count, 1]);
    let zero = op(&mut g, "ConstantOfShape", &[size], &[count, channels], &[]);
    let y = op(
        &mut g,
        "ScatterND",
        &[zero, ids, updates],
        &[count, channels],
        &[("reduction", Attribute::String(b"add".to_vec()))],
    );
    g.add_output(y);
    (g, batch)
}

#[test]
fn prefix_scatter_requires_fixed_batch_offsets() {
    assert!(build(&prefix_scatter(1024, 1).0).is_err());
    let (mut g, offsets) = prefix_scatter(4, 3);
    assert!(build(&g).is_ok());
    g.add_input(offsets);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_prefix_scatter_sums_repeated_rows() {
    for (width, channels) in [(4, 3), (4, 16), (7, 5), (1, 4), (16, 32), (256, 64)] {
        let (g, _) = prefix_scatter(width, channels);
        let mut mask = vec![0u8; width * 2];
        for i in (1..width).step_by(2) {
            mask[i] = 1;
        }
        let x: Vec<_> = (0..width * 2 * channels)
            .map(|i| (i % 7 + 1) as f32)
            .collect();
        let mut expected = vec![0.; x.len()];
        for b in 0..2 {
            let mut row = b * width;
            for i in b * width..(b + 1) * width {
                for j in 0..channels {
                    expected[row * channels + j] += x[i * channels + j];
                }
                row += mask[i] as usize;
            }
        }
        let out = run_native_inputs(g, &[&x], Some(&mask));
        assert_eq!(out[0], expected, "{width}x{channels}");
    }
}

#[test]
fn prefix_scatter_matches_all_short_masks_without_hardware() {
    let (g, _) = prefix_scatter(4, 1);
    let plan = build(&g).unwrap();
    let rows = plan
        .inputs
        .values()
        .find_map(|(_, transform)| match transform {
            Some(Transform::PrefixRows(rows, _)) => Some(rows),
            _ => None,
        })
        .unwrap();
    for bits in 0..256 {
        let mask = (0..8).map(|i| ((bits >> i) & 1) as u8).collect::<Vec<_>>();
        let mut expected = [0; 8];
        let mut values = [1, 2, 3, 4, 5, 6, 7, 8, 0];
        for base in [0, 4] {
            let mut dst = base;
            for i in base..base + 4 {
                expected[dst] += values[i];
                dst += mask[i] as usize;
            }
        }
        for level in 0..=rows.levels() {
            let before = values;
            for (i, id) in mask.iter().map(rows.selector(level, &mask)).enumerate() {
                let v = before[id as usize];
                values[i] = if level == rows.levels() {
                    v
                } else {
                    values[i] + v
                };
            }
        }
        assert_eq!(values[..8], expected, "{bits:08b}");
    }
}

#[test]
fn boolean_mask_can_be_padded_after_widening() {
    let mut g = cast_visibility();
    let value = g.inputs()[0];
    let feed = g.create_value(DataType::Bool, static_shape([2, 2]));
    g.set_inputs(vec![feed]);
    feed_cast(&mut g, feed, value);
    let p = build(&g).unwrap();
    let visibility = p
        .inputs
        .values()
        .find_map(|(_, t)| match t {
            Some(Transform::Mask(m)) => Some(m),
            _ => None,
        })
        .unwrap();
    let mut out = [0.; 10];
    assert_eq!(visibility.dtype(), DataType::Bool);
    visibility.write(&[0, 1, 1, 0], &mut out).unwrap();
    assert_eq!(out, [1., 0., 1., 1., 1., 1., 1., 0., 1., 1.]);
}

fn sorted_mass_graph(axis: i64, k: i64) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [1, 2, 1, 4];
    let x = g.create_value(DataType::Float32, static_shape([2, 2, 4]));
    g.add_input(x);
    let view = weight(&mut g, DataType::Int64, &[5], &[1i64, 2, 1, 2, 4]);
    let x = op(&mut g, "Reshape", &[x, view], &[1, 2, 1, 2, 4], &[]);
    let axes = weight(&mut g, DataType::Int64, &[1], &[axis]);
    let x = op(
        &mut g,
        "ReduceMean",
        &[x, axes],
        &shape,
        &[("keepdims", Attribute::Int(0))],
    );
    let x = op(&mut g, "Softmax", &[x], &shape, &[]);
    let count = weight(&mut g, DataType::Int64, &[1], &[k]);
    let sorted = g.create_value(DataType::Float32, static_shape(shape));
    let ids = g.create_value(DataType::Int64, static_shape(shape));
    let mut top = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(x), Some(count)],
        vec![sorted, ids],
    );
    top.attributes.insert("largest".into(), Attribute::Int(0));
    g.insert_node(top);
    let last = weight(&mut g, DataType::Int64, &[], &[-1i64]);
    let sum = op(&mut g, "CumSum", &[sorted, last], &shape, &[]);
    let mass = op(
        &mut g,
        "ScatterElements",
        &[x, ids, sum],
        &shape,
        &[("axis", Attribute::Int(-1))],
    );
    let cutoff = weight(&mut g, DataType::Float32, &[], &[0.5f32]);
    let keep = op(&mut g, "GreaterOrEqual", &[mass, cutoff], &shape, &[]);
    let ones = weight(&mut g, DataType::Bool, &[1; 6], &[1u8]);
    let bits = weight(&mut g, DataType::Bool, &[1, 1, 1, 1, 1, 4], &[1u8, 0, 0, 0]);
    let window = op(&mut g, "And", &[ones, bits], &[1, 1, 1, 1, 1, 4], &[]);
    let flat = weight(&mut g, DataType::Int64, &[1], &[4i64]);
    let mask = op(&mut g, "Reshape", &[window, flat], &[4], &[]);
    let visible = op(&mut g, "Or", &[keep, mask], &shape, &[]);
    for id in [keep, window, mask, visible] {
        g.value_mut(id).set_dtype(DataType::Bool);
    }
    let zero = weight(&mut g, DataType::Float32, &[], &[0f32]);
    let y = op(&mut g, "Where", &[visible, mass, zero], &shape, &[]);
    g.set_outputs(vec![mass, y]);
    (g, ids, sum)
}

#[test]
fn sorted_mass_borrows_a_static_window_without_changing_ports() {
    let (mut g, _, _) = sorted_mass_graph(3, 4);
    let bits = g
        .nodes()
        .values()
        .find(|n| n.op_type == "And")
        .unwrap()
        .inputs()[1]
        .unwrap();
    g.set_initializer(
        bits,
        WeightRef::Unresolved {
            dtype: DataType::Bool,
            dims: vec![1, 1, 1, 1, 1, 4],
        },
    );
    g.add_input(bits);
    let check = |bytes: &[u8]| borrowed_plan(&g, &HashMap::from([(bits, bytes)]));
    assert_eq!(check(&[1, 0, 0, 0]).unwrap().inputs.len(), 1);
    assert!(check(&[1, 0, 0]).is_err());
    assert!(matches!(
        g.initializer(bits),
        Some(WeightRef::Unresolved { .. })
    ));
}

#[test]
fn sorted_mass_requires_private_full_permutation_and_valid_mean() {
    for axis in [-2, 3] {
        let (mut g, ids, sum) = sorted_mass_graph(axis, 4);
        plan(&g).unwrap();
        for id in [ids, sum] {
            g.add_output(id);
            assert!(plan(&g).is_err());
            g.remove_output(2);
        }
        let node = g.value(sum).producer().unwrap();
        g.node_mut(node)
            .attributes_mut()
            .insert("reverse".into(), Attribute::Int(1));
        assert!(plan(&g).is_err());
    }
    assert!(plan(&sorted_mass_graph(-2, 3).0).is_err());
    assert!(plan(&sorted_mass_graph(-1, 4).0).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_sorted_mass_resolves_ties_by_original_column() {
    let scores = [
        1f32, 2., 3., 4., -1., -2., -3., -4., 4., 0., 2., 2., 0., 0., 0., 0.,
    ];
    let outputs = run_native(sorted_mass_graph(-2, 4).0, &[&scores]);
    let unit = 1. / (1. + 2. * std::f32::consts::E + std::f32::consts::E.powi(2));
    let prefix = (1. + std::f32::consts::E) * unit;
    let expected = [
        0.25,
        0.5,
        0.75,
        1.,
        1.,
        unit,
        prefix,
        1. - unit * std::f32::consts::E.powi(2),
    ];
    for (i, e) in expected.into_iter().enumerate() {
        assert!((outputs[0][i] - e).abs() < 0.002, "mass {i}: {outputs:?}");
        let selected = if i % 4 == 0 || e >= 0.5 { e } else { 0. };
        assert!(
            (outputs[1][i] - selected).abs() < 0.002,
            "mask {i}: {outputs:?}"
        );
    }
}

fn expert_slots(k: usize) -> (Graph, ValueId, ValueId) {
    use DataType::{Bool, Float32, Int64};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(Float32, static_shape([2, 4]));
    let scores = g.create_value(Float32, static_shape([2, 3]));
    g.set_inputs(vec![x, scores]);
    let zero = weight(&mut g, Int64, &[1], &[0i64]);
    let one = weight(&mut g, Int64, &[1], &[1i64]);
    let count = weight(&mut g, Int64, &[1], &[k as i64]);
    let v = g.create_value(Float32, static_shape([2, k]));
    let ids = g.create_value(Int64, static_shape([2, k]));
    g.insert_node(Node::new(
        NodeId(0),
        "TopK",
        vec![Some(scores), Some(count)],
        vec![v, ids],
    ));
    let flat = weight(&mut g, Int64, &[1], &[-1i64]);
    let ids = op(&mut g, "Reshape", &[ids, flat], &[2 * k], &[]);
    g.value_mut(ids).set_dtype(Int64);
    let mut positions = vec![];
    let mut updates = vec![];
    for i in 0..3 {
        let len = nxrt_ir::Dim::Symbolic(g.intern_symbol(&format!("routed_{i}")));
        let index = weight(&mut g, Int64, &[], &[i as i64]);
        let eq = op(&mut g, "Equal", &[ids, index], &[2 * k], &[]);
        let nz = op(&mut g, "NonZero", &[eq], &[1, 1], &[]);
        g.value_mut(nz).set_dim(1, len);
        let slots = op(&mut g, "Squeeze", &[nz, zero], &[1], &[]);
        let tokens = op(&mut g, "Div", &[slots, count], &[1], &[]);
        let rows = op(&mut g, "Gather", &[x, tokens], &[1, 4], &[]);
        let data = op(&mut g, "Unsqueeze", &[rows, one], &[1, 1, 4], &[]);
        let size = op(&mut g, "Shape", &[slots], &[1], &[]);
        let used = op(&mut g, "Greater", &[size, zero], &[1], &[]);
        let active = op(&mut g, "Cast", &[used], &[1], &[("to", Attribute::Int(7))]);
        for id in [nz, slots, tokens, size, active] {
            g.value_mut(id).set_dtype(Int64);
        }
        for id in [eq, used] {
            g.value_mut(id).set_dtype(Bool);
        }
        let project = |g: &mut Graph, source, factor| {
            let mut values = [0f32; 16];
            for j in 0..4 {
                values[5 * j] = factor;
            }
            let w = weight(g, Float32, &[4, 4], &values);
            let bank = op(g, "Unsqueeze", &[w, zero], &[1, 4, 4], &[]);
            let view = op(g, "Slice", &[bank, zero, active, zero], &[1, 4, 4], &[]);
            let matrix = op(
                g,
                "Transpose",
                &[view],
                &[1, 4, 4],
                &[("perm", Attribute::Ints(vec![0, 2, 1]))],
            );
            let y = op(g, "MatMul", &[source, matrix], &[1, 1, 4], &[]);
            g.value_mut(y).set_dim(0, len);
            y
        };
        let gate = project(&mut g, data, 1.);
        let up = project(&mut g, data, 0.5);
        let product = op(&mut g, "SwiGLU", &[gate, up], &[1, 1, 4], &[]);
        let down = project(&mut g, product, (i + 1) as f32);
        let y = op(&mut g, "Squeeze", &[down, one], &[1, 4], &[]);
        for id in [slots, tokens, rows, data, product, y] {
            g.value_mut(id).set_dim(0, len);
        }
        positions.push(slots);
        updates.push(y);
    }
    let axis = [("axis", Attribute::Int(0))];
    let order = op(&mut g, "Concat", &positions, &[2 * k], &axis);
    let indices = op(&mut g, "Unsqueeze", &[order, one], &[2 * k, 1], &[]);
    for id in [order, indices] {
        g.value_mut(id).set_dtype(Int64);
    }
    let data = op(&mut g, "Concat", &updates, &[2 * k, 4], &axis);
    let base = weight(&mut g, Float32, &[2 * k, 4], &vec![10f32; 8 * k]);
    let out = op(
        &mut g,
        "ScatterND",
        &[base, indices, data],
        &[2 * k, 4],
        &[],
    );
    g.add_output(out);
    (g, positions[0], order)
}

#[test]
fn expert_slots_require_matching_private_indices() {
    let (mut g, pos, order) = expert_slots(2);
    plan(&g).unwrap();
    g.add_output(pos);
    assert!(plan(&g).is_err());
    g.remove_output(1);
    let mut shared = g.clone();
    let external = op(
        &mut shared,
        "Cast",
        &[pos],
        &[1],
        &[("to", Attribute::Int(1))],
    );
    shared.add_output(external);
    assert!(plan(&shared).is_err());
    let mut wrong = g.clone();
    let div = wrong
        .nodes()
        .values()
        .find(|n| n.op_type == "Div")
        .unwrap()
        .id();
    let divisor = weight(&mut wrong, DataType::Int64, &[], &[1i64]);
    wrong.replace_input(div, 1, Some(divisor));
    assert!(plan(&wrong).is_err());
    let concat = g.value(order).producer().unwrap();
    g.replace_input(concat, 1, Some(pos));
    assert!(plan(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_expert_slots_keep_token_and_choice_order() {
    let x = [-1f32, 0., 1., 2., -2., 0.5, 1.5, -0.5];
    for k in [1, 2] {
        for (scores, expected_ids) in [
            ([0., 2., 3., 0., 3., 2.], [[2, 1], [1, 2]]),
            ([3., 3., 1., 4., 2., 1.], [[0, 1], [0, 1]]),
        ] {
            let outputs = run_native(expert_slots(k).0, &[&x, &scores]);
            for (i, &actual) in outputs[0].iter().enumerate() {
                let token = i / (k * 4);
                let choice = (i / 4) % k;
                let factor = (expected_ids[token][choice] + 1) as f32;
                let v = x[token * 4 + i % 4];
                let expected = factor * 0.5 * v * v / (1. + (-v).exp());
                assert!(
                    (actual - expected).abs() < 0.006,
                    "k={k} lane {i}: {actual} vs {expected}"
                );
            }
        }
    }
}

fn routed_rows(rows: usize, step: i64) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let scores = g.create_value(DataType::Float32, static_shape([2, 2, 3]));
    let table = g.create_value(DataType::Float32, static_shape([rows, 2]));
    g.set_inputs(vec![scores, table]);
    let k = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let v = g.create_value(DataType::Float32, static_shape([2, 2, 1]));
    let i = g.create_value(DataType::Int64, static_shape([2, 2, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        "TopK",
        vec![Some(scores), Some(k)],
        vec![v, i],
    ));
    let range = [0, step * 2, step].map(|s| weight(&mut g, DataType::Int64, &[], &[s]));
    let shape = weight(&mut g, DataType::Int64, &[3], &[2i64, 1, 1]);
    let flat = weight(&mut g, DataType::Int64, &[1], &[4i64]);
    let column = weight(&mut g, DataType::Int64, &[2], &[4i64, 1]);
    let mut int = |kind: &str, args: &[ValueId], shape: &[usize]| {
        let y = g.create_value(DataType::Int64, static_shape(shape.iter().copied()));
        g.insert_node(Node::new(
            NodeId(0),
            kind,
            args.iter().copied().map(Some).collect(),
            vec![y],
        ));
        y
    };
    let offsets = int("Range", &range, &[2]);
    let offsets = int("Reshape", &[offsets, shape], &[2, 1, 1]);
    let ids = int("Add", &[i, offsets], &[2, 2, 1]);
    let index = int("Reshape", &[ids, flat], &[4]);
    let dest = int("Reshape", &[ids, column], &[4, 1]);
    let selected = op(&mut g, "Gather", &[table, index], &[4, 2], &[]);
    let sum = op(
        &mut g,
        "ScatterND",
        &[table, dest, selected],
        &[rows, 2],
        &[("reduction", Attribute::String(b"add".to_vec()))],
    );
    let size = weight(&mut g, DataType::Int64, &[1], &[rows as i64]);
    let zero = op(&mut g, "ConstantOfShape", &[size], &[rows], &[]);
    let updates = op(&mut g, "Reshape", &[v, flat], &[4], &[]);
    let totals = op(
        &mut g,
        "ScatterND",
        &[zero, dest, updates],
        &[rows],
        &[("reduction", Attribute::String(b"add".to_vec()))],
    );
    let gathered = op(&mut g, "Gather", &[totals, index], &[4], &[]);
    let matrices = weight(&mut g, DataType::Float32, &[2, 1, 2], &[1f32, 2., 3., 4.]);
    let projected = op(&mut g, "MatMul", &[v, matrices], &[2, 2, 2], &[]);
    g.add_output(v);
    g.add_output(selected);
    g.add_output(sum);
    g.add_output(gathered);
    g.add_output(projected);
    (g, k, i)
}

#[test]
fn routing_requires_private_exact_indices_and_static_k() {
    assert!(build(&routed_rows(6, 3).0).is_ok());
    assert!(build(&routed_rows(5, 3).0).is_err());
    assert!(build(&routed_rows(6, -3).0).is_err());
    assert!(build(&routed_rows(2049, 3).0).is_err());
    let (mut g, k, _) = routed_rows(6, 3);
    g.add_input(k);
    assert!(build(&g).is_err());
    let (mut g, _, i) = routed_rows(6, 3);
    g.add_output(i);
    assert!(build(&g).is_err());
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn native_routing_preserves_ties_batch_offsets_and_repeated_updates() {
    let scores = [3., 3., 2., 4., 2., 1., 1., 2., 5., 1., 6., 6.];
    let table = [1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
    let out = run_native(routed_rows(6, 3).0, &[&scores, &table]);
    assert_eq!(out[0], [3., 4., 5., 6.]);
    assert_eq!(out[1], [1., 2., 1., 2., 11., 12., 9., 10.]);
    assert_eq!(out[2], [3., 6., 3., 4., 5., 6., 7., 8., 18., 20., 22., 24.]);
    assert_eq!(out[3], [7., 7., 5., 6.]);
    assert_eq!(out[4], [3., 6., 4., 8., 15., 20., 18., 24.]);
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn fixed_invocation_reuses_only_exact_snapshots_across_private_frames() -> Result<()> {
    use crate::feedback::funding_tests::{Books, take_traffic};
    use fp16_pair::fill;
    use nxrt_ep_api::state_region::FeedbackCapacity;
    use nxrt_session::{
        ExecutionProviderOrder, HostTensorAllocator, SessionResources,
        state::{BundleOwner, InvocationSession, ResidentTransferLimits, SlotBinding, StateSlots},
    };
    use std::sync::Arc;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let books = Books::new(nxrt_memory_api::DeviceKey::HOST);
    let mut ep =
        crate::AneExecutionProvider::default().with_feedback_funding(books.funding.clone())?;
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default())?;
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?);
    let host = HostTensorAllocator::new(cpu.clone())?;
    let resources =
        SessionResources::from(ExecutionProviderOrder::new(Arc::new(ep)).then(cpu.clone()));
    let source = fp16_pair::graph("Add")?;
    let g = source.graph();
    let input = g.value(g.inputs()[0]).name.as_deref().unwrap();
    let output = g.value(g.outputs()[0]).name.as_deref().unwrap();
    let owner = BundleOwner::new();
    let open = |resources: SessionResources| -> Result<_> {
        Ok(InvocationSession::new(
            g.clone(),
            Arc::new(nxrt_loader::WeightStore::new()),
            resources,
            &[("prior", owner.clone())],
        )?)
    };
    let configure = |allocation, host_staging, device_inputs| {
        resources.clone().fixed_bundle_feedback(
            allocation,
            FeedbackCapacity {
                banks: 2,
                lanes: 1,
                max_buffer_bytes: 1 << 20,
            },
            ResidentTransferLimits {
                host_staging,
                device_inputs,
            },
            host.clone(),
        )
    };
    use nxrt_session::state::FixedPoolAllocation::{Eager, OnDemand, Scoped};
    let profile = |h, d| configure(Eager, h, d);
    for limits in [
        profile(95, 96),
        profile(96, 95),
        configure(OnDemand, 95, 96),
        configure(OnDemand, 96, 95),
    ] {
        let err = open(limits).err().unwrap();
        assert!(
            err.to_string()
                .contains("96 Host staging bytes and 96 new Device input bytes"),
            "{err}"
        );
        books.check(0);
    }
    let session = open(profile(96, 96))?;
    assert!(!session.has_tensor_projection());
    assert_eq!(session.fixed_feedback().unwrap().state_bytes, 64);
    let tensor = |n| {
        host.from_raw(
            DataType::Float16,
            vec![1, 16],
            bytemuck::cast_slice(&fill(n)),
        )
    };
    let seed = session.initial_fields(
        "prior",
        vec![("field_2", tensor(1.)?), ("field_0", tensor(4.)?)],
    )?;
    let binding = [SlotBinding {
        input: "prior",
        slot: "pair",
        successor: Some("next"),
    }];
    let mut call = session.bind_slots(&binding)?;
    let head = StateSlots::start(&[("pair", seed)])?;
    let x = tensor(2.)?;
    let first = head.version()?;
    take_traffic();
    // The first candidate is abandoned after the whole forward.
    drop(call.stage(head.reserve(&first)?, &[(input, &x)])?);
    assert_eq!(head.version()?, first);
    assert_eq!(take_traffic().seed, 64);
    for (expected, upload) in [(9., 64), (14., 0)] {
        let result = call.run(head.reserve(&head.version()?)?, &[(input, &x)])?;
        let traffic = take_traffic();
        assert_eq!(
            (traffic.seed, traffic.input, traffic.output, traffic.read),
            (upload, 32, 32, 64)
        );
        assert_eq!(
            result.outputs[output]
                .as_tensor()
                .unwrap()
                .try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
    }
    let mut frame = Arc::new(head.pin()?.get().clone());
    let fork = frame.clone();
    call.apply(&mut frame, &[(input, &x)])?;
    assert_eq!(take_traffic().seed, 0);
    let mut restored = fork;
    let result = call.apply(&mut restored, &[(input, &x)])?;
    assert_eq!(take_traffic().seed, 64);
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(21.))
    );
    // The two banks can alternate indefinitely. Only ordinary results
    // cross to Host until the outer writer requests the whole cut.
    use nxrt_session::state::SlotFrame;
    let mut calls = std::collections::BTreeMap::from([("cell".to_owned(), call)]);
    let mut frame = SlotFrame::new(&mut calls, restored.clone());
    for expected in [30., 41., 54.] {
        let (next, outputs) = frame.apply("cell", &[(input, &x)])?;
        let traffic = take_traffic();
        assert_eq!(
            (traffic.seed, traffic.input, traffic.output, traffic.read),
            (0, 32, 32, 0)
        );
        assert_eq!(
            outputs[output].as_tensor().unwrap().try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
        frame = next;
    }
    let mut final_cut = frame.finish()?;
    assert_eq!(take_traffic().read, 64);
    // Different compiled graphs, same logical group and funding. The
    // receiver borrows both surfaces until its forward has completed.
    let mul = fp16_pair::graph("Mul")?;
    let peer = InvocationSession::new(
        mul.graph().clone(),
        Arc::new(nxrt_loader::WeightStore::new()),
        profile(96, 96),
        &[("prior", owner.clone())],
    )?
    .bind_slots(&binding)?;
    calls.insert("peer".into(), peer);
    take_traffic();
    let mut cross = SlotFrame::new(&mut calls, final_cut.clone());
    for (name, expected) in [("cell", 69.), ("peer", 1141.), ("cell", 1160.)] {
        let (next, outputs) = cross.apply(name, &[(input, &x)])?;
        let traffic = take_traffic();
        assert_eq!(
            (traffic.seed, traffic.input, traffic.output, traffic.read),
            (0, 32, 32, 0)
        );
        assert_eq!(
            outputs[output].as_tensor().unwrap().try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
        cross = next;
    }
    let cross_cut = cross.finish()?;
    assert_eq!(take_traffic().read, 64);
    // Start each new frame on the other program. The old local bank
    // on cell is still alive but is not the input to the second frame.
    let delta = tensor(-18.)?;
    let (peer_frame, result) =
        SlotFrame::new(&mut calls, cross_cut).apply("peer", &[(input, &delta)])?;
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(1140.))
    );
    let peer_cut = peer_frame.finish()?;
    let traffic = take_traffic();
    assert_eq!(
        (traffic.seed, traffic.input, traffic.output, traffic.read),
        (0, 32, 32, 64)
    );
    let (abandoned, result) =
        SlotFrame::new(&mut calls, peer_cut.clone()).apply("cell", &[(input, &x)])?;
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(1163.))
    );
    drop(abandoned);
    let traffic = take_traffic();
    assert_eq!((traffic.seed, traffic.read), (0, 0));

    // Release the execution instances and their grants, keeping only
    // compiled programs. The last Host cut needs no further readback.
    let size = |name: &str| {
        let pool = calls[name]
            .session()
            .fixed_feedback()
            .unwrap()
            .resident
            .unwrap();
        pool.bank_bytes + pool.staging_bytes
    };
    let one = size("cell");
    let both = one + size("peer");
    books.check(both);
    for call in calls.values_mut() {
        assert!(call.park_fixed_feedback().is_some());
        assert!(call.park_fixed_feedback().is_none());
    }
    books.check(0);
    books.limit(one - 1);
    let err = SlotFrame::new(&mut calls, peer_cut.clone())
        .apply("cell", &[(input, &x)])
        .err()
        .unwrap();
    assert!(err.to_string().contains("bind fixed feedback"), "{err}");
    books.check(0);
    let traffic = take_traffic();
    assert_eq!(
        (traffic.seed, traffic.input, traffic.output, traffic.read),
        (0, 0, 0, 0)
    );

    books.limit(one);
    let (resumed, result) = SlotFrame::new(&mut calls, peer_cut).apply("cell", &[(input, &x)])?;
    let cut = resumed.finish()?;
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(1163.))
    );
    let traffic = take_traffic();
    assert_eq!(
        (traffic.seed, traffic.input, traffic.output, traffic.read),
        (64, 32, 32, 64)
    );
    books.check(one);
    // The restored peer can still borrow the exact bank.
    books.limit(both);
    let delta = tensor(-2.)?;
    let (resumed, result) = SlotFrame::new(&mut calls, cut).apply("peer", &[(input, &delta)])?;
    resumed.finish()?;
    assert_eq!(
        result[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(1159.))
    );
    let traffic = take_traffic();
    assert_eq!((traffic.seed, traffic.read), (0, 64));
    books.check(both);
    eprintln!("fixed feedback grants: both={both}, parked=0, one={one}");
    drop(calls);
    books.check(0);
    // Prepare two graphs while even one lane is unaffordable. Failure on
    // the first real use leaves both compiled factories ready for retry.
    books.limit(1);
    let pair = |policy| -> Result<_> {
        let lazy = configure(policy, 96, 96);
        let add = open(lazy.clone())?.bind_slots(&binding)?;
        let multiply = InvocationSession::new(
            mul.graph().clone(),
            Arc::new(nxrt_loader::WeightStore::new()),
            lazy,
            &[("prior", owner.clone())],
        )?
        .bind_slots(&binding)?;
        Ok(std::collections::BTreeMap::from([
            ("add".to_owned(), add),
            ("multiply".to_owned(), multiply),
        ]))
    };
    let mut waiting = pair(OnDemand)?;
    for call in waiting.values_mut() {
        let status = call.session().fixed_feedback().unwrap();
        assert_eq!(status.state_bytes, 64);
        assert!(status.resident.is_none());
        assert!(call.park_fixed_feedback().is_none());
    }
    books.check(0);
    take_traffic();
    let denied = SlotFrame::new(&mut waiting, final_cut.clone())
        .apply("add", &[(input, &x)])
        .err()
        .unwrap();
    assert!(
        denied.to_string().contains("bind fixed feedback"),
        "{denied}"
    );
    books.check(0);
    let traffic = take_traffic();
    assert_eq!(
        (traffic.seed, traffic.input, traffic.output, traffic.read),
        (0, 0, 0, 0)
    );
    assert!(
        waiting
            .values()
            .all(|call| call.session().fixed_feedback().unwrap().resident.is_none())
    );
    books.limit(one);
    let (frame, out) =
        SlotFrame::new(&mut waiting, final_cut.clone()).apply("add", &[(input, &x)])?;
    assert_eq!(
        out[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(69.))
    );
    frame.finish()?;
    assert_eq!(take_traffic().seed, 64);
    books.check(one);
    assert!(
        waiting["add"]
            .session()
            .fixed_feedback()
            .unwrap()
            .resident
            .is_some()
    );
    assert!(
        waiting["multiply"]
            .session()
            .fixed_feedback()
            .unwrap()
            .resident
            .is_none()
    );
    assert!(
        waiting
            .get_mut("add")
            .unwrap()
            .park_fixed_feedback()
            .is_some()
    );
    books.check(0);
    drop(waiting);

    // Repeat the direct chain with room for just one pool. A scoped
    // instance lives through consecutive calls but never across a switch.
    let mut scoped = pair(Scoped)?;
    books.check(0);
    take_traffic();
    let (frame, _) = SlotFrame::new(&mut scoped, final_cut.clone()).apply("add", &[(input, &x)])?;
    books.check(one);
    let (frame, _) = frame.apply("add", &[(input, &x)])?;
    books.check(one);
    drop(frame);
    books.check(0);
    let traffic = take_traffic();
    assert_eq!((traffic.seed, traffic.read), (64, 0));

    let mut frame = SlotFrame::new(&mut scoped, final_cut.clone());
    for (name, expected, read) in [("add", 69., 0), ("multiply", 1141., 64), ("add", 1160., 64)] {
        let (next, outputs) = frame.apply(name, &[(input, &x)])?;
        books.check(one);
        let traffic = take_traffic();
        assert_eq!(
            (traffic.seed, traffic.input, traffic.output, traffic.read),
            (64, 32, 32, read)
        );
        assert_eq!(
            outputs[output].as_tensor().unwrap().try_as_host_bytes()?,
            bytemuck::cast_slice::<_, u8>(&fill(expected))
        );
        frame = next;
    }
    frame.finish()?;
    assert_eq!(take_traffic().read, 64);
    books.check(0);
    let mut single = final_cut.clone();
    scoped
        .get_mut("add")
        .unwrap()
        .apply(&mut single, &[(input, &x)])?;
    books.check(0);
    drop(scoped);
    let mut sibling = open(ExecutionProviderOrder::new(cpu).into())?.bind_slots(&binding)?;
    let resumed = sibling.apply(&mut restored, &[(input, &x)])?;
    assert_eq!(
        resumed[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(30.))
    );
    let resumed = sibling.apply(&mut final_cut, &[(input, &x)])?;
    assert_eq!(
        resumed[output].as_tensor().unwrap().try_as_host_bytes()?,
        bytemuck::cast_slice::<_, u8>(&fill(69.))
    );
    Ok(())
}

fn transformed_filters(reverse: bool) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, 2, 2]));
    g.add_input(x);
    let raw = weight(&mut g, DataType::Float16, &[1; 4], &[0x3800u16]);
    let w = op(
        &mut g,
        "Cast",
        &[raw],
        &[1; 4],
        &[("to", Attribute::Int(1))],
    );
    let scale = weight(&mut g, DataType::Float32, &[], &[4f32]);
    let args = if reverse { [scale, w] } else { [w, scale] };
    let scaled = op(&mut g, "Mul", &args, &[1; 4], &[]);
    let a = op(&mut g, "Conv", &[x, scaled], &[1, 1, 2, 2], &[]);
    let row = weight(&mut g, DataType::Float32, &[1; 4], &[-1f32]);
    let shape = weight(&mut g, DataType::Int64, &[4], &[2i64, 1, 1, 1]);
    let expanded = op(&mut g, "Expand", &[row, shape], &[2, 1, 1, 1], &[]);
    let y = op(&mut g, "Conv", &[a, expanded], &[1, 2, 2, 2], &[]);
    g.add_output(y);
    (g, scale, row)
}

fn widened_temporal_filter() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, 4]));
    g.add_input(x);
    let raw = weight(&mut g, DataType::Float16, &[1, 1, 2], &[0x3c00u16, 0x3800]);
    let w = op(
        &mut g,
        "Cast",
        &[raw],
        &[1, 1, 2],
        &[("to", Attribute::Int(1))],
    );
    let y = op(&mut g, "Conv", &[x, w], &[1, 1, 3], &[]);
    g.add_output(y);
    g
}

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

fn norm_selector(kind: &str, reverse: bool) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2]));
    g.add_input(x);
    let norm = op(&mut g, "ReduceL2", &[x], &[1, 1], &[]);
    let threshold = weight(&mut g, DataType::Float32, &[1, 1], &[5f32]);
    let pred = g.create_value(DataType::Bool, static_shape([1, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        kind,
        if reverse {
            vec![Some(threshold), Some(norm)]
        } else {
            vec![Some(norm), Some(threshold)]
        },
        vec![pred],
    ));
    let square = op(&mut g, "ReduceSumSquare", &[x], &[1, 1], &[]);
    let y = op(&mut g, "Where", &[pred, square, norm], &[1, 1], &[]);
    g.add_output(y);
    let mask = op(
        &mut g,
        "Cast",
        &[pred],
        &[1, 1],
        &[("to", Attribute::Int(DataType::Float32.to_onnx().into()))],
    );
    g.add_output(mask);
    (g, pred)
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

fn normalized_audio_filter(
    stride: usize,
    storage: DataType,
    axes: &[i64],
) -> (Graph, [ValueId; 3]) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let transpose = stride > 1;
    let n = if transpose { 2 } else { 8 };
    let x = g.create_value(f, static_shape([1, if transpose { 2 } else { 1 }, n]));
    g.add_input(x);
    let mut parameter = |shape: &[usize], values: &[f32]| {
        let raw = match storage {
            DataType::Float16 => weight(
                &mut g,
                storage,
                shape,
                &values
                    .iter()
                    .map(|&v| f16::from_f32(v).to_bits())
                    .collect::<Vec<_>>(),
            ),
            DataType::BFloat16 => weight(
                &mut g,
                storage,
                shape,
                &values
                    .iter()
                    .map(|&v| half::bf16::from_f32(v).to_bits())
                    .collect::<Vec<_>>(),
            ),
            _ => weight(&mut g, storage, shape, values),
        };
        let value = if storage == f {
            raw
        } else {
            op(&mut g, "Cast", &[raw], shape, &[("to", Attribute::Int(1))])
        };
        (raw, value)
    };
    let shape = [2, 1, 6];
    let (v, w) = parameter(&shape, &[3., 0., 0., 0., 4., 0., 0., 4., 0., 0., 0., 3.]);
    let (gain, magnitude) = parameter(&[2, 1, 1], &[5., -10.]);
    let ax = weight(&mut g, DataType::Int64, &[axes.len()], axes);
    let norm = op(&mut g, "ReduceL2", &[w, ax], &[2, 1, 1], &[]);
    let scale = op(&mut g, "Div", &[magnitude, norm], &[2, 1, 1], &[]);
    let args = if transpose { [scale, w] } else { [w, scale] };
    let filter = op(&mut g, "Mul", &args, &shape, &[]);
    let y = if transpose {
        let bias = weight(&mut g, f, &[1], &[0.5f32]);
        op(
            &mut g,
            "ConvTranspose",
            &[x, filter, bias],
            &[1, 1, stride + 2],
            &[
                ("strides", Attribute::Ints(vec![stride as i64])),
                ("pads", Attribute::Ints(vec![2, 2])),
            ],
        )
    } else {
        op(&mut g, "Conv", &[x, filter], &[1, 2, 3], &[])
    };
    g.add_output(y);
    (g, [v, gain, ax])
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

fn integer_ratio_graph() -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let count = g.create_value(DataType::Int64, static_shape([]));
    g.add_input(count);
    let x = op(&mut g, "Cast", &[count], &[], &[("to", Attribute::Int(1))]);
    let divisor = weight(&mut g, DataType::Float32, &[], &[44100f32]);
    let ratio = op(&mut g, "Div", &[x, divisor], &[], &[]);
    let min = weight(&mut g, DataType::Float32, &[], &[0f32]);
    let max = weight(&mut g, DataType::Float32, &[], &[60f32]);
    let clipped = op(&mut g, "Clip", &[ratio, min, max], &[], &[]);
    let unit = op(&mut g, "Div", &[clipped, max], &[], &[]);
    let v = weight(&mut g, DataType::Float32, &[2], &[2f32, 4.]);
    let y = op(&mut g, "Mul", &[v, unit], &[2], &[]);
    g.add_output(y);
    (g, divisor)
}

fn scalar_predicate_graph() -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let input = g.create_value(DataType::Float32, static_shape([2, 2]));
    let flag = g.create_value(DataType::Bool, static_shape([]));
    g.set_inputs(vec![input, flag]);
    let rows = weight(&mut g, DataType::Bool, &[2], &[0u8, 1]);
    let keep = g.create_value(DataType::Bool, static_shape([2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Or",
        vec![Some(flag), Some(rows)],
        vec![keep],
    ));
    let shape = weight(&mut g, DataType::Int64, &[2], &[2i64, 1]);
    let mask = g.create_value(DataType::Bool, static_shape([2, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(keep), Some(shape)],
        vec![mask],
    ));
    let zero = weight(&mut g, DataType::Float32, &[], &[0f32]);
    let y = op(&mut g, "Where", &[mask, input, zero], &[2, 2], &[]);
    g.add_output(y);
    (g, shape)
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

fn projected_scores(batch: usize, bias: bool, heads: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [batch, 5, 8];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let mut data = [0f32; 64];
    for i in 0..8 {
        data[i * 8 + 7 - i] = 1.;
    }
    let w = weight(&mut g, DataType::Float32, &[8, 8], &data);
    let y = op(
        &mut g,
        "Gemm",
        &[x, w],
        &shape,
        &[("transB", Attribute::Int(1))],
    );
    let y = if bias {
        let b = weight(&mut g, DataType::Float32, &[8], &[0.5f32; 8]);
        op(&mut g, "Add", &[y, b], &shape, &[])
    } else {
        y
    };
    if !heads {
        g.add_output(y);
        return g;
    }
    let dims = weight(&mut g, DataType::Int64, &[4], &[batch as i64, 5, 2, 4]);
    let y = op(&mut g, "Reshape", &[y, dims], &[batch, 5, 2, 4], &[]);
    let q = op(
        &mut g,
        "Transpose",
        &[y],
        &[batch, 2, 5, 4],
        &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    );
    let k = op(
        &mut g,
        "Transpose",
        &[q],
        &[batch, 2, 4, 5],
        &[("perm", Attribute::Ints(vec![0, 1, 3, 2]))],
    );
    let scores = op(&mut g, "MatMul", &[q, k], &[batch, 2, 5, 5], &[]);
    g.add_output(scores);
    g
}

fn packed_scores(batch: usize, slot: usize) -> Graph {
    let mut g = projected_scores(batch, true, false);
    let projected = g.outputs()[0];
    g.remove_output(0);
    let shape = [batch, 5, 8];
    let other = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(other);
    let mut args = [other; 3];
    args[slot] = projected;
    let y = op(
        &mut g,
        "Attention",
        &args,
        &shape,
        &[
            ("q_num_heads", Attribute::Int(2)),
            ("kv_num_heads", Attribute::Int(2)),
        ],
    );
    g.add_output(y);
    g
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

fn volume_conv_graph(t: usize, k: usize, spatial: usize) -> Graph {
    temporal_conv_graph(t, k, spatial, 0)
}

fn temporal_conv_graph(t: usize, k: usize, spatial: usize, front: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, t, 3, 4]));
    g.add_input(x);
    let mut data = vec![0f32; 3 * 2 * k * spatial * spatial];
    for out in 0..3 {
        let channel = out % 2;
        let tap = out % k;
        data[(((out * 2 + channel) * k + tap) * spatial + spatial / 2) * spatial + out % spatial] =
            1.;
    }
    let w = weight(
        &mut g,
        DataType::Float32,
        &[3, 2, k, spatial, spatial],
        &data,
    );
    let bias = weight(&mut g, DataType::Float32, &[3], &[0f32, 1., 2.]);
    let p = (spatial / 2) as i64;
    let out = op(
        &mut g,
        "Conv",
        &[x, w, bias],
        &[1, 3, t + front - k + 1, 3, 4],
        &[("pads", Attribute::Ints(vec![front as i64, p, p, 0, p, p]))],
    );
    g.add_output(out);
    g
}

const VOLUME_CONV_CASES: [(usize, usize, usize, usize); 7] = [
    (3, 3, 3, 0),
    (5, 3, 3, 0),
    (4, 1, 1, 0),
    (4, 2, 1, 0),
    (1, 3, 3, 2),
    (2, 3, 1, 2),
    (5, 3, 3, 2),
];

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

fn volume_norm_graph(axis: i64, keep: i64) -> Graph {
    let mut g = volume_conv_graph(3, 1, 1);
    let x = g.outputs()[0];
    let axes = weight(&mut g, DataType::Int64, &[1], &[axis]);
    let norm = op(
        &mut g,
        "ReduceL2",
        &[x, axes],
        &[1, 1, 3, 3, 4],
        &[("keepdims", Attribute::Int(keep))],
    );
    g.set_outputs(vec![norm]);
    g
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

fn channel_unit_graph(floor: f32) -> Graph {
    let mut g = volume_norm_graph(1, 1);
    let norm = g.outputs()[0];
    let x = g.node(g.value(norm).producer().unwrap()).inputs()[0].unwrap();
    let eps = weight(&mut g, DataType::Float32, &[], &[floor]);
    let denom = op(&mut g, "Max", &[norm, eps], &[1, 1, 3, 3, 4], &[]);
    let unit = op(&mut g, "Div", &[x, denom], &[1, 3, 3, 3, 4], &[]);
    let scale = weight(&mut g, DataType::Float32, &[], &[2f32]);
    let scaled = op(&mut g, "Mul", &[unit, scale], &[1, 3, 3, 3, 4], &[]);
    let gamma = weight(
        &mut g,
        DataType::Float32,
        &[3, 1, 1, 1],
        &[0.5f32, -0.5, 0.25],
    );
    let gain = op(&mut g, "Mul", &[scaled, gamma], &[1, 3, 3, 3, 4], &[]);
    g.set_outputs(vec![gain]);
    g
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

fn temporal_phase_graph() -> Graph {
    let mut g = volume_conv_graph(4, 1, 1);
    let x = g.outputs()[0];
    let split = weight(&mut g, DataType::Int64, &[5], &[2i64, 3, 2, 3, 4]);
    let y = op(&mut g, "Reshape", &[x, split], &[2, 3, 2, 3, 4], &[]);
    let y = op(
        &mut g,
        "Transpose",
        &[y],
        &[3, 2, 2, 3, 4],
        &[("perm", Attribute::Ints(vec![1, 2, 0, 3, 4]))],
    );
    let join = weight(&mut g, DataType::Int64, &[5], &[1i64, 3, 4, 3, 4]);
    let y = op(&mut g, "Reshape", &[y, join], &[1, 3, 4, 3, 4], &[]);
    let z = op(
        &mut g,
        "Concat",
        &[x, y],
        &[1, 3, 8, 3, 4],
        &[("axis", Attribute::Int(2))],
    );
    let floor = weight(&mut g, DataType::Float32, &[], &[5f32]);
    let ceiling = weight(&mut g, DataType::Float32, &[], &[85f32]);
    let z = op(&mut g, "Clip", &[z, floor, ceiling], &[1, 3, 8, 3, 4], &[]);
    g.set_outputs(vec![z]);
    g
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

fn volume_sampling_graph(frames: usize, indices: &[i64]) -> Graph {
    let mut g = volume_conv_graph(frames, 1, 1);
    let x = g.outputs()[0];
    let len = indices.len();
    let ids = weight(&mut g, DataType::Int64, &[len], indices);
    let y = op(
        &mut g,
        "Gather",
        &[x, ids],
        &[1, 3, len, 3, 4],
        &[("axis", Attribute::Int(2))],
    );
    let scales = weight(&mut g, DataType::Float32, &[2], &[2f32, 2.]);
    let out = g.create_value(DataType::Float32, static_shape([1, 3, len, 6, 8]));
    let mut resize = Node::new(
        NodeId(0),
        "Resize",
        vec![Some(y), None, Some(scales)],
        vec![out],
    );
    resize
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![3, 4]));
    resize.attributes.insert(
        "coordinate_transformation_mode".into(),
        Attribute::String(b"asymmetric".to_vec()),
    );
    resize
        .attributes
        .insert("nearest_mode".into(), Attribute::String(b"floor".to_vec()));
    g.insert_node(resize);
    g.set_outputs(vec![out]);
    g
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

fn singleton_volume() -> Graph {
    let mut g = volume_conv_graph(3, 3, 3);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 1, 3, 4]));
    g.set_inputs(vec![x]);
    let widths = weight(
        &mut g,
        DataType::Int64,
        &[10],
        &[0i64, 0, 2, 0, 0, 0, 0, 0, 0, 0],
    );
    let padded = op(
        &mut g,
        "Pad",
        &[x, widths],
        &[1, 2, 3, 3, 4],
        &[("mode", Attribute::String(b"edge".to_vec()))],
    );
    let y = g.outputs()[0];
    g.replace_input(g.value(y).producer().unwrap(), 0, Some(padded));
    let scale = weight(&mut g, DataType::Float32, &[3], &[1f32; 3]);
    let bias = weight(&mut g, DataType::Float32, &[3], &[0f32; 3]);
    let normalized = op(
        &mut g,
        "GroupNormalization",
        &[y, scale, bias],
        &[1, 3, 1, 3, 4],
        &[("num_groups", Attribute::Int(3))],
    );
    g.set_outputs(vec![normalized]);
    g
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

fn widened_matrix_gather(dtype: DataType, last: i64) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 2, 4]));
    g.add_input(x);
    let values = (0..12)
        .map(|v| half_bits(dtype, v as f32))
        .collect::<Vec<_>>();
    let table = weight(&mut g, dtype, &[3, 4], &values);
    let wide = op(
        &mut g,
        "Cast",
        &[table],
        &[3, 4],
        &[("to", Attribute::Int(DataType::Float32.to_onnx().into()))],
    );
    let ids = weight(&mut g, DataType::Int64, &[2, 2], &[-1, 0, 0, last]);
    let bias = op(&mut g, "Gather", &[wide, ids], &[2, 2, 4], &[]);
    let y = op(&mut g, "Add", &[x, bias], &[2, 2, 4], &[]);
    g.add_output(y);
    (g, table)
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

fn volume_blend_graph(count: usize) -> Graph {
    let mut g = volume_conv_graph(3, 1, 1);
    let x = g.outputs()[0];
    let shape = [1, 3, 3, 3, 4];
    let channels = weight(&mut g, DataType::Float32, &[3, 1, 1, 1], &[1f32, 2., 4.]);
    let offset = op(&mut g, "Sub", &[x, channels], &shape, &[]);
    let delta = op(&mut g, "Sub", &[x, offset], &shape, &[]);
    let coeff = weight(
        &mut g,
        DataType::Float32,
        &[count, 1, 1],
        &[0f32, 0.25, 0.75][..count],
    );
    let weighted = op(&mut g, "Mul", &[delta, coeff], &shape, &[]);
    let output = op(&mut g, "Add", &[offset, weighted], &shape, &[]);
    g.set_outputs(vec![output]);
    g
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
