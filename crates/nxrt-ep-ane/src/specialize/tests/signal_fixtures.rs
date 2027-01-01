use super::*;

pub(super) fn fourier_pair(runtime_weight: bool) -> Graph {
    fourier_graph(runtime_weight, None)
}

pub(super) fn fourier_graph(runtime_weight: bool, scaled: Option<bool>) -> Graph {
    fourier_rows(runtime_weight, scaled, 1, false)
}

pub(super) fn fourier_rows(
    runtime_weight: bool,
    scaled: Option<bool>,
    rows: usize,
    delta: bool,
) -> Graph {
    fourier_scales(runtime_weight, scaled, rows, delta, None)
}

pub(super) fn fourier_scales(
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

pub(super) enum CoordinateSuffix {
    None,
    Concat(f32),
    Pad([i64; 2], Option<f32>),
}

pub(super) fn fourier_coordinates(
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Upsample {
    Temporal,
    Spatial,
    Width,
}

pub(super) fn upsample_graph(case: Upsample) -> Graph {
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

pub(super) fn cropped_wave() -> Graph {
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

pub(super) fn half_bits(dtype: DataType, value: f32) -> u16 {
    match dtype {
        DataType::Float16 => f16::from_f32(value).to_bits(),
        DataType::BFloat16 => half::bf16::from_f32(value).to_bits(),
        _ => panic!("expected FP16 or BF16"),
    }
}

pub(super) fn mixed_projection(dtype: DataType, coefficient: f32) -> Graph {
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

pub(super) fn causal_history(past: bool) -> Graph {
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

pub(super) fn cropped_positions(dtype: DataType) -> (Graph, ValueId, ValueId) {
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
