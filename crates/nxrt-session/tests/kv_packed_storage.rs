//! Packed Q4_1 K/V storage on the standard Attention state boundary.
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, ai_ggml::packed_rows::PackedRows,
    dequantize_packed::Format,
};
use nxrt_session::{
    InferenceSession, Tensor,
    kv_storage::{CachePort, CacheStorage, specialize},
};

const WIDTH: usize = 64;
const Q_HEADS: usize = 2;

fn floats(tensor: &Tensor) -> Vec<f32> {
    tensor
        .as_bytes()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn hex(bytes: &str) -> Vec<u8> {
    (0..bytes.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&bytes[i..i + 2], 16).unwrap())
        .collect()
}

fn codec_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let rows = Dim::Symbolic(graph.intern_symbol("rows"));
    let x = graph.create_named_value("x", DataType::Float32, vec![rows, Dim::Static(WIDTH)]);
    graph.add_input(x);
    let codec = PackedRows::new(Format::Q4_1, WIDTH).unwrap();
    let encoded = codec.encode(&mut graph, x);
    let decoded = codec.decode(&mut graph, encoded);
    for (value, name) in [(encoded, "bytes"), (decoded, "decoded")] {
        graph.value_mut(value).set_name(Some(name.into()));
        graph.add_output(value);
    }
    graph
}

/// llama.cpp e09483cc quantize_row_q4_1_ref / dequantize_row_q4_1 goldens.
#[test]
fn q4_1_rows_match_ggml_reference_bytes_and_values() {
    let ramp: Vec<f32> = (0..64).map(|i| -2.25 + 0.1875 * i as f32).collect();
    let two = [
        -3.125, 0.9375, 5., 0., 4.0625, -0.9375, 3.125, -1.875, 2.1875, -2.8125, 1.25, 5.3125,
        0.3125, 4.375, -0.625, 3.4375, -1.5625, 2.5, -2.5, 1.5625, 5.625, 0.625, 4.6875, -0.3125,
        3.75, -1.25, 2.8125, -2.1875, 1.875, -3.125, 0.9375, 5., 8.5, 12.21875, 15.9375, 19.65625,
        6.90625, 10.625, 14.34375, 18.0625, 5.3125, 9.03125, 12.75, 16.46875, 20.1875, 7.4375,
        11.15625, 14.875, 18.59375, 5.84375, 9.5625, 13.28125, 17., 20.71875, 7.96875, 11.6875,
        15.40625, 19.125, 6.375, 10.09375, 13.8125, 17.53125, 4.78125, 8.5,
    ];
    let input: Vec<f32> = [vec![-1.25; 64], ramp, two.to_vec()].concat();
    let expected = [
        "000000bd00000000000000000000000000000000000000bd00000000000000000000000000000000",
        "333680c080809191a2a2b3b3c4c4d5d5e6e6f7f73336804380809191a2a2b3b3c4c4d5d5e6e6f7f7",
        "ab3840c230a71e85fc64db52c931a82e960d74eb403cc844d4175b8ec2f6397da1e4285b9fc3064a",
    ]
    .concat();
    let mut session = InferenceSession::from_graph(codec_graph()).unwrap();
    let x = Tensor::from_f32(&[3, WIDTH], &input).unwrap();
    let out = session.run(&[("x", &x)]).unwrap();
    assert_eq!(out[0].dtype, DataType::Uint8);
    assert_eq!(out[0].shape, [3, 40]);
    assert_eq!(out[0].as_bytes(), hex(&expected));
    let decoded = floats(&out[1]);
    assert_eq!(out[1].shape, [3, WIDTH]);
    assert!(decoded[..64].iter().all(|&v| v == -1.25));
    // Reference values are printed with nine significant digits.
    for (lane, value) in [
        (65, "-2.25"),
        (66, "-1.86254883"),
        (127, "9.56176758"),
        (128, "-3.125"),
        (129, "0.959472656"),
        (160, "9.03125"),
        (191, "9.03125"),
    ] {
        assert_eq!(decoded[lane], value.parse::<f32>().unwrap(), "lane {lane}");
    }
    let bad = Tensor::from_f32(&[1, WIDTH], &[f32::NAN; WIDTH]).unwrap();
    assert!(
        session.run(&[("x", &bad)]).is_err(),
        "NaN rows must not be stored"
    );
}

struct Step {
    graph: Graph,
}

/// One causal GQA step: rank-3 projections, BNSH past/present state.
fn step(packed_value: bool) -> Step {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let s = Dim::Symbolic(graph.intern_symbol("tokens"));
    let p = Dim::Symbolic(graph.intern_symbol("past"));
    let t = Dim::Symbolic(graph.intern_symbol("total"));
    let input = |graph: &mut Graph, name: &str, shape: Vec<Dim>| {
        let value = graph.create_named_value(name, DataType::Float32, shape);
        graph.add_input(value);
        value
    };
    let q = input(&mut graph, "q", vec![1.into(), s, (Q_HEADS * WIDTH).into()]);
    let k = input(&mut graph, "k", vec![1.into(), s, WIDTH.into()]);
    let v = input(&mut graph, "v", vec![1.into(), s, WIDTH.into()]);
    let state = vec![1.into(), 1.into(), p, WIDTH.into()];
    let pk = input(&mut graph, "past_key", state.clone());
    let pv = input(&mut graph, "past_value", state);
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![1.into(), s, (Q_HEADS * WIDTH).into()],
    );
    let present = vec![1.into(), 1.into(), t, WIDTH.into()];
    let ck = graph.create_named_value("present_key", DataType::Float32, present.clone());
    let cv = graph.create_named_value("present_value", DataType::Float32, present);
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![y, ck, cv],
    );
    node.attributes
        .insert("is_causal".into(), Attribute::Int(1));
    node.attributes
        .insert("q_num_heads".into(), Attribute::Int(Q_HEADS as i64));
    node.attributes
        .insert("kv_num_heads".into(), Attribute::Int(1));
    graph.insert_node(node);
    for value in [y, ck, cv] {
        graph.add_output(value);
    }
    specialize(
        &mut graph,
        [
            CachePort {
                input: Some("past_key"),
                output: Some("present_key"),
                storage: CacheStorage::Packed(Format::Q4_1),
            },
            CachePort {
                input: Some("past_value"),
                output: Some("present_value"),
                storage: if packed_value {
                    CacheStorage::Packed(Format::Q4_1)
                } else {
                    CacheStorage::Scalar(DataType::Float16)
                },
            },
        ],
    )
    .unwrap();
    Step { graph }
}

fn data(rows: usize, width: usize, salt: f32) -> Vec<f32> {
    (0..rows * width)
        .map(|i| ((i as f32 * 0.37 + salt).sin() * 2.5) + (i % 7) as f32 * 0.03)
        .collect()
}

fn run(
    session: &mut InferenceSession,
    range: std::ops::Range<usize>,
    past: (Tensor, Tensor),
) -> (Vec<f32>, Tensor, Tensor) {
    let rows = range.len();
    let slice = |all: Vec<f32>, width: usize| all[range.start * width..range.end * width].to_vec();
    let q = Tensor::from_f32(
        &[1, rows, Q_HEADS * WIDTH],
        &slice(data(6, Q_HEADS * WIDTH, 0.1), Q_HEADS * WIDTH),
    )
    .unwrap();
    let k = Tensor::from_f32(&[1, rows, WIDTH], &slice(data(6, WIDTH, 0.7), WIDTH)).unwrap();
    let v = Tensor::from_f32(&[1, rows, WIDTH], &slice(data(6, WIDTH, 1.3), WIDTH)).unwrap();
    let mut out = session
        .run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("past_key", &past.0),
            ("past_value", &past.1),
        ])
        .unwrap()
        .into_iter();
    (
        floats(&out.next().unwrap()),
        out.next().unwrap(),
        out.next().unwrap(),
    )
}

fn empty(dtype: DataType, width: usize) -> Tensor {
    Tensor::from_raw(dtype, vec![1, 1, 0, width], &[]).unwrap()
}

// Different query lengths can change FP32 reduction order. Only attention
// outputs have a rounding allowance. Stored rows must remain byte-exact.
fn assert_attention_matches(actual: &[f32], expected: &[f32], packed_value: bool) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 8.0 * f32::EPSILON * b.abs().max(1.0);
        assert!(
            b.is_finite() && (a - b).abs() <= tolerance,
            "packed_value={packed_value}, attention output {index}: {a} vs {b} exceeds {tolerance}"
        );
    }
}

#[test]
fn packed_and_mixed_state_match_across_prefill_chunks_and_store_exact_rows() {
    for packed_value in [false, true] {
        let Step { graph } = step(packed_value);
        let (value_dtype, value_width) = if packed_value {
            (DataType::Uint8, 40)
        } else {
            (DataType::Float16, WIDTH)
        };
        let past = graph
            .inputs()
            .iter()
            .map(|&id| graph.value(id))
            .find(|value| value.name.as_deref() == Some("past_key"))
            .unwrap();
        assert_eq!(past.dtype(), DataType::Uint8);
        assert_eq!(past.shape()[3], Dim::Static(40));
        let mut session = InferenceSession::from_graph(graph).unwrap();
        let empty_past = || (empty(DataType::Uint8, 40), empty(value_dtype, value_width));

        let (whole, key, value) = run(&mut session, 0..6, empty_past());
        assert_eq!(key.shape, [1, 1, 6, 40]);
        assert_eq!(value.dtype, value_dtype);

        let (first, k1, v1) = run(&mut session, 0..2, empty_past());
        let (second, k2, v2) = run(&mut session, 2..5, (k1, v1));
        let (third, k3, v3) = run(&mut session, 5..6, (k2, v2));
        let chunked = [first, second, third].concat();
        assert_attention_matches(&chunked, &whole, packed_value);
        assert_eq!(k3.as_bytes(), key.as_bytes());
        assert_eq!(v3.as_bytes(), value.as_bytes());

        // The stored history is exactly the GGML encoding of each new row.
        let mut codec = InferenceSession::from_graph(codec_graph()).unwrap();
        let rows = Tensor::from_f32(&[6, WIDTH], &data(6, WIDTH, 0.7)).unwrap();
        let encoded = codec.run(&[("x", &rows)]).unwrap();
        assert_eq!(key.as_bytes(), encoded[0].as_bytes());

        // Rewind: replaying from a truncated prefix reproduces the tail.
        let prefix =
            Tensor::from_raw(DataType::Uint8, vec![1, 1, 2, 40], &key.as_bytes()[..80]).unwrap();
        let value_bytes = value_width * value_dtype.byte_size();
        let value_prefix = Tensor::from_raw(
            value_dtype,
            vec![1, 1, 2, value_width],
            &value.as_bytes()[..2 * value_bytes],
        )
        .unwrap();
        let (tail, replay_key, replay_value) = run(&mut session, 2..6, (prefix, value_prefix));
        assert_attention_matches(&tail, &whole[2 * Q_HEADS * WIDTH..], packed_value);
        assert_eq!(replay_key.as_bytes(), key.as_bytes());
        assert_eq!(replay_value.as_bytes(), value.as_bytes());
    }
}

#[test]
fn packed_storage_rejects_unsupported_boundaries_with_guidance() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let p = Dim::Symbolic(graph.intern_symbol("past"));
    let past = graph.create_named_value(
        "past",
        DataType::Float32,
        vec![1.into(), 1.into(), p, WIDTH.into()],
    );
    let current = graph.create_named_value(
        "current",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into(), WIDTH.into()],
    );
    graph.add_input(past);
    graph.add_input(current);
    let present: ValueId = graph.create_named_value("present", DataType::Float32, Vec::new());
    let mut concat = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past), Some(current)],
        vec![present],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(concat);
    graph.add_output(present);
    for (input, output, reason) in [
        (
            Some("past"),
            None,
            "needs both its past input and present output",
        ),
        (Some("past"), Some("present"), "one standard ONNX Attention"),
    ] {
        let error = specialize(
            &mut graph.clone(),
            [CachePort {
                input,
                output,
                storage: CacheStorage::Packed(Format::Q4_1),
            }],
        )
        .unwrap_err();
        assert!(
            error.contains(reason) && error.contains("floating-point"),
            "{error}"
        );
    }
    assert!(
        PackedRows::new(Format::Q4_1, 48)
            .unwrap_err()
            .contains("divisible by 32")
    );
    assert!(
        PackedRows::new(Format::Q8_0, 64)
            .unwrap_err()
            .contains("q4_1")
    );
}
