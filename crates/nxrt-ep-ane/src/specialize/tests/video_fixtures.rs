use super::*;

pub(super) fn frames(offsets: &[i64]) -> (Graph, ValueId) {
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

pub(super) fn spectrum(identity: bool) -> Graph {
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

pub(super) fn reduced_temporal_gate(dtype: DataType) -> (Graph, ValueId, ValueId) {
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

pub(super) fn reduced_video(dtype: DataType) -> Graph {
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

pub(super) fn video_input_view(swap: bool) -> Graph {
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

pub(super) fn shuffle_view<const R: usize, const I: usize, const O: usize>(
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

pub(super) fn spatial_shuffle(
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    block: usize,
    down: bool,
) -> Graph {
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

pub(super) fn spatial_tokens(
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    b: usize,
    down: bool,
) -> Graph {
    let image = [n, c, h * b, w * b];
    let patches = [n, h * w, b * b * c];
    if down {
        shuffle_view(image, [n, c, h, b, w, b], [0, 2, 4, 3, 5, 1], patches)
    } else {
        shuffle_view(patches, [n, h, w, b, b, c], [0, 5, 1, 3, 2, 4], image)
    }
}

pub(super) fn video_tokens(n: usize, c: usize, h: usize, w: usize, b: usize, down: bool) -> Graph {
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

pub(super) fn shuffled_frames() -> Graph {
    split_frames([2, 3, 2, 80, 80])
}

pub(super) fn split_frames([n, t, c, h, w]: [usize; 5]) -> Graph {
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

pub(super) fn channel_bias_graph(second_start: i64) -> (Graph, ValueId) {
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

pub(super) fn projected_keys(rows: usize, heads: usize, width: usize) -> Graph {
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

pub(super) fn key_product(batch: usize, rows: usize, width: usize) -> (Graph, ValueId) {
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

pub(super) fn check_attention_tiles(heads: usize, rows: usize) {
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
