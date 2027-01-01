use super::*;

pub(super) fn interval_rows(indices: [i64; 2]) -> Graph {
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

pub(super) fn padded_video_crop(step: i64) -> Graph {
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

pub(super) fn check_projection_admission(dtype: DataType, transposed: bool) {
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

pub(super) fn row_norm(kind: &str, rows: usize, width: usize) -> Graph {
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

pub(super) fn bias_cases() -> impl Iterator<Item = (bool, DataType)> {
    [false, true]
        .into_iter()
        .flat_map(|r| [DataType::Float32, DataType::Float16, DataType::BFloat16].map(|d| (r, d)))
}

pub(super) fn biased_projection(
    reverse: bool,
    channels: usize,
    dtype: DataType,
) -> (Graph, ValueId, ValueId) {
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

pub(super) fn projected_residual() -> (Graph, ValueId) {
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

pub(super) fn fixed_angles(runtime: bool) -> Graph {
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

pub(super) fn cast_visibility() -> Graph {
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

pub(super) fn sequence_pad(shape: &[usize], pads: &[i64], target: &[usize]) -> Graph {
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

pub(super) fn with_pad_axes(mut g: Graph, axes: &[i64], default_fill: bool) -> Graph {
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

pub(super) fn scaled_rms(shape: &[usize], scale: f32) -> Graph {
    rms_graph(shape, scale, 8, 1e-6)
}

pub(super) fn rms_graph(shape: &[usize], scale: f32, width: usize, epsilon: f32) -> Graph {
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

pub(super) fn check_stabilized_rms(width: usize, data: &[f32]) {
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

pub(super) fn video_output_view(transpose: bool) -> Graph {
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

pub(super) fn frame_groups(batch: usize) -> Graph {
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

pub(super) fn video_mask(axis: i64) -> Graph {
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

pub(super) fn video_patch_graph(kt: usize, frames_first: bool) -> Graph {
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

pub(super) fn reference_patches() -> Graph {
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

pub(super) fn padded_patch(mode: &str, pads: &[i64]) -> Graph {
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

pub(super) const VIDEO_PADS: [i64; 10] = [0, 0, 1, 1, 1, 0, 0, 1, 0, 2];

pub(super) fn transposed_activation_graph(trans_b: bool, n: usize) -> Graph {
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

pub(super) fn head_projection(trans_b: bool) -> Graph {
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

pub(super) fn patch_filter(last: bool, half: bool) -> (Graph, ValueId, ValueId) {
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

pub(super) fn integer_views() -> Graph {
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

pub(super) fn spatial_norm(axes: &[i64], keep: bool) -> (Graph, ValueId) {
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

pub(super) fn all_axes(kind: &str, noop: i64) -> Graph {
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

pub(super) fn skip_resize(target: [usize; 2]) -> Graph {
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

pub(super) fn spatial_resize(axes: &[i64], scales: bool) -> Graph {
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
