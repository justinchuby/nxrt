//! End-to-end numerical parity and pre-EP lowering verification for
//! [`nxrt_optimizer::MicrosoftDomainLowering`].
//!
//! Compare both session entry points against outputs recorded with the
//! direct CPU executor at ca7e21eb2, or independent mathematical references.
//! Also verify the portable pipeline before any provider fuses its candidate.
//! Also verifies negative guards (used `inv_std_var` on
//! `SimplifiedLayerNormalization` / `SkipSimplifiedLayerNormalization`, inverse
//! GQA `LinearAttention`, non-unit `scale` on `RotaryEmbedding`) and
//! single-opset `EPContext` export compatibility (`allow_opset_bump = false`).

use std::collections::HashMap;

use half::f16;
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, Shape, ValueId, graph_rewrite::PassContext,
    static_shape,
};
use nxrt_loader::{Model, encode_model};
use nxrt_optimizer::{run_passes, standard_fusion_passes};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};

const MICROSOFT_DOMAIN: &str = "com.microsoft";

fn contrib_node(
    op_type: &str,
    inputs: Vec<Option<ValueId>>,
    outputs: Vec<Option<ValueId>>,
    attrs: HashMap<String, Attribute>,
) -> Node {
    let mut node = Node::new_with_output_slots(NodeId(0), op_type, inputs, outputs);
    node.set_domain(MICROSOFT_DOMAIN);
    node.attributes = attrs;
    node
}

fn count_msft(graph: &Graph) -> usize {
    graph
        .nodes()
        .values()
        .filter(|n| n.domain() == MICROSOFT_DOMAIN)
        .count()
}

fn tensor_f16(shape: &[usize], vals: &[f32]) -> Tensor {
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    Tensor::from_raw(DataType::Float16, shape.to_vec(), &bytes).expect("build f16 tensor")
}

fn tensor_f64(shape: &[usize], vals: &[f64]) -> Tensor {
    let bytes: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
    Tensor::from_raw(DataType::Float64, shape.to_vec(), &bytes).expect("build f64 tensor")
}

#[test]
fn symbolic_fp64_gelu_bias_checks_its_runtime_width() {
    let dtype = DataType::Float64;
    for (op, negative, positive) in [
        ("BiasGelu", -0.15865525393145707, 0.8413447460685429),
        ("FastGelu", -0.15880800939172324, 0.8411919906082768),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 20);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);
        let batch = graph.intern_symbol("B");
        let hidden = graph.intern_symbol("H");
        let width = graph.intern_symbol("W");
        let x = graph.create_named_value("x", dtype, vec![batch.into(), hidden.into()]);
        let b = graph.create_named_value("b", dtype, vec![width.into()]);
        let y = graph.create_named_value("y", dtype, vec![batch.into(), hidden.into()]);
        graph.add_input(x);
        graph.add_input(b);
        graph.add_output(y);
        graph.insert_node(contrib_node(
            op,
            vec![Some(x), Some(b)],
            vec![Some(y)],
            HashMap::new(),
        ));
        let mut session = InferenceSession::builder()
            .model_graph(graph, std::sync::Arc::new(nxrt_loader::WeightStore::new()))
            .device(DevicePreference::Cpu)
            .build()
            .unwrap_or_else(|err| panic!("lower {op} with symbolic FP64 bias: {err}"));
        assert_eq!(count_msft(session.graph()), 0);

        let x = tensor_f64(&[2, 3], &[-1.5, 0.25, 2.0, 0.5, 0.25, 0.0]);
        let b = tensor_f64(&[3], &[0.5, -0.25, -1.0]);
        let got = session.run(&[("x", &x), ("b", &b)]).unwrap();
        let want = tensor_f64(&[2, 3], &[negative, 0.0, positive, positive, 0.0, negative]);
        assert_close(op, &got, &[want], 1e-14);

        let broadcastable_but_wrong = tensor_f64(&[1], &[0.5]);
        assert!(
            session
                .run(&[("x", &x), ("b", &broadcastable_but_wrong)])
                .is_err(),
            "{op} must reject a length-1 bias rather than broadcasting it"
        );
    }
}

fn to_f64_vec(t: &Tensor) -> Vec<f64> {
    match t.dtype {
        DataType::Float32 => t.to_vec_f32().into_iter().map(f64::from).collect(),
        DataType::Float64 => t
            .as_bytes()
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        DataType::Float16 => t
            .as_bytes()
            .chunks_exact(2)
            .map(|c| f64::from(f16::from_le_bytes([c[0], c[1]]).to_f32()))
            .collect(),
        other => panic!("unexpected output dtype {other:?}"),
    }
}

fn assert_close(label: &str, actual: &[Tensor], expected: &[Tensor], atol: f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: output count");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.shape, e.shape, "{label}[{i}]: shape mismatch");
        assert_eq!(a.dtype, e.dtype, "{label}[{i}]: dtype mismatch");
        let av = to_f64_vec(a);
        let ev = to_f64_vec(e);
        let max_diff = av
            .iter()
            .zip(&ev)
            .fold(0.0f64, |m, (&x, &y)| m.max((x - y).abs()));
        assert!(
            max_diff <= atol,
            "{label}[{i}]: max_abs_diff={max_diff:.3e} > atol={atol:.3e}\nactual={av:?}\nexpected={ev:?}"
        );
    }
}

// One row per output, in model order. Keep references independent of
// both the importer and the current provider's graph rewrites.
fn reference_outputs(label: &str) -> Vec<Tensor> {
    include_str!("support/microsoft_lowering.txt")
        .lines()
        .filter_map(|line| {
            let mut fields = line.split('|');
            if fields.next()? != label {
                return None;
            }
            let dtype = fields.next().unwrap();
            let shape: Vec<usize> = fields
                .next()
                .unwrap()
                .split(',')
                .map(|v| v.parse().unwrap())
                .collect();
            let mut data = fields.next().unwrap().split(',');
            Some(match dtype {
                "f32" => Tensor::from_f32(
                    &shape,
                    &data
                        .by_ref()
                        .map(|v| v.parse().unwrap())
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
                "f64" => tensor_f64(
                    &shape,
                    &data.map(|v| v.parse().unwrap()).collect::<Vec<_>>(),
                ),
                _ => panic!("unknown reference dtype {dtype}"),
            })
        })
        .collect()
}

fn assert_lowering_parity(
    label: &str,
    graph: Graph,
    feeds: &[(&str, &Tensor)],
    expect_zero_msft_in_session: bool,
    atol: f64,
) {
    // 1. Standalone pipeline must leave ZERO com.microsoft nodes.
    let mut pre_ep = graph.clone();
    run_passes(&mut pre_ep, &standard_fusion_passes(), &PassContext::new())
        .unwrap_or_else(|e| panic!("{label}: portable passes failed: {e}"));
    assert_eq!(
        count_msft(&pre_ep),
        0,
        "{label}: expected 0 com.microsoft nodes after portable lowering, got {}",
        count_msft(&pre_ep)
    );

    let bytes = encode_model(&Model::new(&graph)).expect("encode ONNX bytes");

    let expected = reference_outputs(label);
    assert!(!expected.is_empty(), "missing CPU reference for {label}");

    // 3. Lowered via model_bytes.
    let mut lowered_bytes = InferenceSession::builder()
        .model_bytes(bytes)
        .build()
        .unwrap_or_else(|e| panic!("{label}: build lowered bytes session failed: {e}"));
    if expect_zero_msft_in_session {
        assert_eq!(
            count_msft(lowered_bytes.graph()),
            0,
            "{label}: expected 0 com.microsoft nodes in lowered bytes session"
        );
    }
    let actual_bytes = lowered_bytes
        .run(feeds)
        .unwrap_or_else(|e| panic!("{label}: run lowered bytes failed: {e}"));
    assert_close(&format!("{label} (bytes)"), &actual_bytes, &expected, atol);

    // 4. Lowered via from_graph.
    let mut lowered_graph = InferenceSession::from_graph(graph)
        .unwrap_or_else(|e| panic!("{label}: build lowered graph session failed: {e}"));
    if expect_zero_msft_in_session {
        assert_eq!(
            count_msft(lowered_graph.graph()),
            0,
            "{label}: expected 0 com.microsoft nodes in lowered graph session"
        );
    }
    let actual_graph = lowered_graph
        .run(feeds)
        .unwrap_or_else(|e| panic!("{label}: run lowered graph failed: {e}"));
    assert_close(&format!("{label} (graph)"), &actual_graph, &expected, atol);
}

#[test]
fn parity_activations_gelu_fastgelu_biasgelu_quickgelu_silu() {
    let x_vals = [-2.5f32, -1.0, -0.25, 0.0, 0.5, 1.25, 2.0, 3.0];
    let b_vals = [0.2f32, -0.4, 0.1, 0.75];
    let x_t = Tensor::from_f32(&[2, 4], &x_vals).unwrap();
    let b_t = Tensor::from_f32(&[4], &b_vals).unwrap();

    // 1. com.microsoft::Gelu -> ai.onnx::Gelu(approximate="none")
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        g.add_output(y);
        g.insert_node(contrib_node(
            "Gelu",
            vec![Some(x)],
            vec![Some(y)],
            HashMap::new(),
        ));
        assert_lowering_parity("Gelu", g, &[("x", &x_t)], true, 0.0);
    }

    // 2. com.microsoft::FastGelu (1-input) -> ai.onnx::Gelu(approximate="tanh")
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        g.add_output(y);
        g.insert_node(contrib_node(
            "FastGelu",
            vec![Some(x)],
            vec![Some(y)],
            HashMap::new(),
        ));
        assert_lowering_parity("FastGelu(no-bias)", g, &[("x", &x_t)], true, 1e-6);
    }

    // 3. com.microsoft::FastGelu (with bias) -> Add + ai.onnx::Gelu(approximate="tanh")
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let b = g.create_named_value("b", DataType::Float32, static_shape([4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        g.add_input(b);
        g.add_output(y);
        g.insert_node(contrib_node(
            "FastGelu",
            vec![Some(x), Some(b)],
            vec![Some(y)],
            HashMap::new(),
        ));
        assert_lowering_parity(
            "FastGelu(with-bias)",
            g,
            &[("x", &x_t), ("b", &b_t)],
            true,
            1e-6,
        );
    }

    // 4. com.microsoft::BiasGelu -> Add + ai.onnx::Gelu(approximate="none")
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let b = g.create_named_value("b", DataType::Float32, static_shape([4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        g.add_input(b);
        g.add_output(y);
        g.insert_node(contrib_node(
            "BiasGelu",
            vec![Some(x), Some(b)],
            vec![Some(y)],
            HashMap::new(),
        ));
        assert_lowering_parity("BiasGelu", g, &[("x", &x_t), ("b", &b_t)], true, 1e-6);
    }

    // 5. com.microsoft::Silu -> ai.onnx::Swish(alpha=1.0)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        g.add_output(y);
        g.insert_node(contrib_node(
            "Silu",
            vec![Some(x)],
            vec![Some(y)],
            HashMap::new(),
        ));
        assert_lowering_parity("Silu", g, &[("x", &x_t)], true, 1e-6);
    }
}

#[test]
fn parity_norms_layernorm_simplified_skip_and_skip_simplified() {
    let x_vals = [1.0f32, 2.0, 3.0, 4.0, -1.5, 0.5, 2.5, -0.5];
    let skip_vals = [0.5f32, -1.0, 1.0, 0.0, 1.0, 0.0, -1.0, 2.0];
    let gamma_vals = [1.0f32, 2.0, 0.5, 1.5];
    let beta_vals = [0.1f32, -0.2, 0.3, -0.4];
    let bias_vals = [0.25f32, 0.0, -0.5, 1.0];

    let x_t = Tensor::from_f32(&[2, 4], &x_vals).unwrap();
    let skip_t = Tensor::from_f32(&[2, 4], &skip_vals).unwrap();
    let gamma_t = Tensor::from_f32(&[4], &gamma_vals).unwrap();
    let beta_t = Tensor::from_f32(&[4], &beta_vals).unwrap();
    let bias_t = Tensor::from_f32(&[4], &bias_vals).unwrap();

    // 1. com.microsoft::LayerNormalization -> ai.onnx::LayerNormalization
    {
        let mut g = Graph::new();
        g.set_opset_import("", 14);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let s = g.create_named_value("s", DataType::Float32, static_shape([4]));
        let b = g.create_named_value("b", DataType::Float32, static_shape([4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        let m = g.create_named_value("m", DataType::Float32, static_shape([2, 1]));
        let iv = g.create_named_value("iv", DataType::Float32, static_shape([2, 1]));
        for v in [x, s, b] {
            g.add_input(v);
        }
        for v in [y, m, iv] {
            g.add_output(v);
        }
        let mut attrs = HashMap::new();
        attrs.insert("epsilon".into(), Attribute::Float(1e-5));
        g.insert_node(contrib_node(
            "LayerNormalization",
            vec![Some(x), Some(s), Some(b)],
            vec![Some(y), Some(m), Some(iv)],
            attrs,
        ));
        assert_lowering_parity(
            "LayerNormalization",
            g,
            &[("x", &x_t), ("s", &gamma_t), ("b", &beta_t)],
            true,
            1e-6,
        );
    }

    // 2. com.microsoft::SimplifiedLayerNormalization (1 output) -> ai.onnx::RMSNormalization
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let s = g.create_named_value("s", DataType::Float32, static_shape([4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        g.add_input(s);
        g.add_output(y);
        let mut attrs = HashMap::new();
        attrs.insert("epsilon".into(), Attribute::Float(1e-6));
        g.insert_node(contrib_node(
            "SimplifiedLayerNormalization",
            vec![Some(x), Some(s)],
            vec![Some(y)],
            attrs,
        ));
        assert_lowering_parity(
            "SimplifiedLayerNormalization",
            g,
            &[("x", &x_t), ("s", &gamma_t)],
            true,
            1e-6,
        );
    }

    // 3. com.microsoft::SkipLayerNormalization (with explicit epsilon, beta, bias, mean, inv, sum)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 14);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let skip = g.create_named_value("skip", DataType::Float32, static_shape([2, 4]));
        let gamma = g.create_named_value("gamma", DataType::Float32, static_shape([4]));
        let beta = g.create_named_value("beta", DataType::Float32, static_shape([4]));
        let bias = g.create_named_value("bias", DataType::Float32, static_shape([4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        let m = g.create_named_value("m", DataType::Float32, static_shape([2, 1]));
        let iv = g.create_named_value("iv", DataType::Float32, static_shape([2, 1]));
        let sum = g.create_named_value("sum", DataType::Float32, static_shape([2, 4]));
        for v in [x, skip, gamma, beta, bias] {
            g.add_input(v);
        }
        for v in [y, m, iv, sum] {
            g.add_output(v);
        }
        let mut attrs = HashMap::new();
        attrs.insert("epsilon".into(), Attribute::Float(1e-5));
        g.insert_node(contrib_node(
            "SkipLayerNormalization",
            vec![Some(x), Some(skip), Some(gamma), Some(beta), Some(bias)],
            vec![Some(y), Some(m), Some(iv), Some(sum)],
            attrs,
        ));
        assert_lowering_parity(
            "SkipLayerNormalization",
            g,
            &[
                ("x", &x_t),
                ("skip", &skip_t),
                ("gamma", &gamma_t),
                ("beta", &beta_t),
                ("bias", &bias_t),
            ],
            true,
            1e-5,
        );
    }

    // 4. com.microsoft::SkipSimplifiedLayerNormalization (with bias and residual sum output)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let skip = g.create_named_value("skip", DataType::Float32, static_shape([2, 4]));
        let gamma = g.create_named_value("gamma", DataType::Float32, static_shape([4]));
        let bias = g.create_named_value("bias", DataType::Float32, static_shape([4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        let sum = g.create_named_value("sum", DataType::Float32, static_shape([2, 4]));
        for v in [x, skip, gamma, bias] {
            g.add_input(v);
        }
        g.add_output(y);
        g.add_output(sum);
        let mut attrs = HashMap::new();
        attrs.insert("epsilon".into(), Attribute::Float(1e-5));
        g.insert_node(contrib_node(
            "SkipSimplifiedLayerNormalization",
            vec![Some(x), Some(skip), Some(gamma), Some(bias)],
            vec![Some(y), None, None, Some(sum)],
            attrs,
        ));
        assert_lowering_parity(
            "SkipSimplifiedLayerNormalization",
            g,
            &[
                ("x", &x_t),
                ("skip", &skip_t),
                ("gamma", &gamma_t),
                ("bias", &bias_t),
            ],
            true,
            1e-5,
        );
    }
}

#[test]
fn parity_rotary_embedding_and_linear_attention() {
    // 1. com.microsoft::RotaryEmbedding -> ai.onnx::RotaryEmbedding (input reorder + attrs)
    for interleaved in [0i64, 1] {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3, 4]));
        let pos = g.create_named_value("pos", DataType::Int64, static_shape([1, 3]));
        let cos = g.create_named_value("cos", DataType::Float32, static_shape([8, 2]));
        let sin = g.create_named_value("sin", DataType::Float32, static_shape([8, 2]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 2, 3, 4]));
        for v in [x, pos, cos, sin] {
            g.add_input(v);
        }
        g.add_output(y);
        let mut attrs = HashMap::new();
        attrs.insert("interleaved".into(), Attribute::Int(interleaved));
        attrs.insert("scale".into(), Attribute::Float(1.0));
        g.insert_node(contrib_node(
            "RotaryEmbedding",
            vec![Some(x), Some(pos), Some(cos), Some(sin)],
            vec![Some(y)],
            attrs,
        ));

        let x_data: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.25).collect();
        let pos_data = [0i64, 2, 5];
        let cos_data: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.3).cos()).collect();
        let sin_data: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.3).sin()).collect();
        let x_t = Tensor::from_f32(&[1, 2, 3, 4], &x_data).unwrap();
        let pos_t = Tensor::from_i64(&[1, 3], &pos_data).unwrap();
        let cos_t = Tensor::from_f32(&[8, 2], &cos_data).unwrap();
        let sin_t = Tensor::from_f32(&[8, 2], &sin_data).unwrap();
        assert_lowering_parity(
            &format!("RotaryEmbedding(interleaved={interleaved})"),
            g,
            &[
                ("x", &x_t),
                ("pos", &pos_t),
                ("cos", &cos_t),
                ("sin", &sin_t),
            ],
            true,
            1e-6,
        );
    }

    // 2. com.microsoft::LinearAttention -> ai.onnx::LinearAttention (opset 29)
    let q_t = Tensor::from_f32(
        &[1, 2, 8],
        &(0..16).map(|i| (i as f32) * 0.1 - 0.5).collect::<Vec<_>>(),
    )
    .unwrap();
    let k_t = Tensor::from_f32(
        &[1, 2, 4],
        &(0..8).map(|i| (i as f32) * 0.15 - 0.3).collect::<Vec<_>>(),
    )
    .unwrap();
    let v_t = Tensor::from_f32(
        &[1, 2, 4],
        &(0..8).map(|i| (i as f32) * 0.2 - 0.4).collect::<Vec<_>>(),
    )
    .unwrap();
    let past_t = Tensor::from_f32(&[1, 2, 2, 2], &[0.1; 8]).unwrap();
    let decay_t = Tensor::from_f32(&[1, 2, 2], &[-0.2, -0.3, -0.1, -0.4]).unwrap();
    let beta_t = Tensor::from_f32(&[1, 2, 2], &[0.5, 0.7, 0.6, 0.8]).unwrap();

    for rule in ["linear", "gated", "delta", "gated_delta"] {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 8]));
        let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 4]));
        let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 4]));
        let past = g.create_named_value("past", DataType::Float32, static_shape([1, 2, 2, 2]));
        let mut inputs = vec![Some(q), Some(k), Some(v), Some(past)];
        let mut feeds: Vec<(&str, &Tensor)> =
            vec![("q", &q_t), ("k", &k_t), ("v", &v_t), ("past", &past_t)];
        for val in [q, k, v, past] {
            g.add_input(val);
        }
        let has_decay = matches!(rule, "gated" | "gated_delta");
        let has_beta = matches!(rule, "delta" | "gated_delta");
        if has_decay {
            let decay = g.create_named_value("decay", DataType::Float32, static_shape([1, 2, 2]));
            g.add_input(decay);
            inputs.push(Some(decay));
            feeds.push(("decay", &decay_t));
        } else if has_beta {
            inputs.push(None);
        }
        if has_beta {
            let beta = g.create_named_value("beta", DataType::Float32, static_shape([1, 2, 2]));
            g.add_input(beta);
            inputs.push(Some(beta));
            feeds.push(("beta", &beta_t));
        }
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 2, 8]));
        let present =
            g.create_named_value("present", DataType::Float32, static_shape([1, 2, 2, 2]));
        g.add_output(y);
        g.add_output(present);
        let mut attrs = HashMap::new();
        attrs.insert("q_num_heads".into(), Attribute::Int(4));
        attrs.insert("kv_num_heads".into(), Attribute::Int(2));
        attrs.insert("update_rule".into(), Attribute::String(rule.into()));
        g.insert_node(contrib_node(
            "LinearAttention",
            inputs,
            vec![Some(y), Some(present)],
            attrs,
        ));
        assert_lowering_parity(&format!("LinearAttention({rule})"), g, &feeds, true, 1e-6);
    }
}

#[test]
fn parity_fused_matmul_bias_fused_gemm_and_inverse() {
    let a_t = Tensor::from_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b_t = Tensor::from_f32(&[3, 2], &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]).unwrap();
    let bias_t = Tensor::from_f32(&[2], &[0.5, 1.0]).unwrap();

    // 1. com.microsoft::FusedMatMulBias -> pre-EP MatMul + Add (CPU EP re-fuses cleanly!)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let a = g.create_named_value("a", DataType::Float32, static_shape([2, 3]));
        let b = g.create_named_value("b", DataType::Float32, static_shape([3, 2]));
        let bias = g.create_named_value("bias", DataType::Float32, static_shape([2]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 2]));
        for v in [a, b, bias] {
            g.add_input(v);
        }
        g.add_output(y);
        g.insert_node(contrib_node(
            "FusedMatMulBias",
            vec![Some(a), Some(b), Some(bias)],
            vec![Some(y)],
            HashMap::new(),
        ));
        // Pre-EP asserts 0 com.microsoft nodes; CPU EP re-fuses MatMul+Add in its own custom pass.
        assert_lowering_parity(
            "FusedMatMulBias",
            g,
            &[("a", &a_t), ("b", &b_t), ("bias", &bias_t)],
            false,
            1e-6,
        );
    }

    // 2. com.microsoft::FusedGemm -> pre-EP MatMul + Add + Relu (CPU EP re-fuses cleanly!)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let a = g.create_named_value("a", DataType::Float32, static_shape([2, 3]));
        let b = g.create_named_value("b", DataType::Float32, static_shape([3, 2]));
        let bias = g.create_named_value("bias", DataType::Float32, static_shape([2]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 2]));
        for v in [a, b, bias] {
            g.add_input(v);
        }
        g.add_output(y);
        g.insert_node(contrib_node(
            "FusedGemm",
            vec![Some(a), Some(b), Some(bias)],
            vec![Some(y)],
            HashMap::new(),
        ));
        assert_lowering_parity(
            "FusedGemm",
            g,
            &[("a", &a_t), ("b", &b_t), ("bias", &bias_t)],
            false,
            1e-6,
        );
    }

    // 3. com.microsoft::Inverse -> pkg.torch.aten::linalg_inv (opset 1)
    {
        let mut g = Graph::new();
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float64, static_shape([2, 2, 2]));
        let y = g.create_named_value("y", DataType::Float64, static_shape([2, 2, 2]));
        g.add_input(x);
        g.add_output(y);
        g.insert_node(contrib_node(
            "Inverse",
            vec![Some(x)],
            vec![Some(y)],
            HashMap::new(),
        ));
        let x_t = tensor_f64(&[2, 2, 2], &[0.0, 2.0, 4.0, 1.0, 2.0, 1.0, 5.0, 3.0]);
        assert_lowering_parity("Inverse", g, &[("x", &x_t)], true, 1e-12);
    }
}

/// Ops without a legacy CPU kernel (`BiasAdd`, `ScaledSiLU`, `FusedMatMul`)
/// become directly executable on CPU once lowered to standard ONNX before EP
/// handoff. Verify zero `com.microsoft` nodes and exact numerical agreement
/// against independent mathematical references.
#[test]
fn parity_newly_executable_bias_add_scaled_silu_and_fused_matmul() {
    // 1. com.microsoft::BiasAdd -> Add(Add(X, bias), skip)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 14);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3]));
        let bias = g.create_named_value("bias", DataType::Float32, static_shape([3]));
        let skip = g.create_named_value("skip", DataType::Float32, static_shape([1, 2, 3]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 2, 3]));
        for v in [x, bias, skip] {
            g.add_input(v);
        }
        g.add_output(y);
        g.insert_node(contrib_node(
            "BiasAdd",
            vec![Some(x), Some(bias), Some(skip)],
            vec![Some(y)],
            HashMap::new(),
        ));
        let mut session = InferenceSession::from_graph(g).unwrap();
        assert_eq!(count_msft(session.graph()), 0);
        let x_t = Tensor::from_f32(&[1, 2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let bias_t = Tensor::from_f32(&[3], &[0.5, -1.0, 2.0]).unwrap();
        let skip_t = Tensor::from_f32(&[1, 2, 3], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]).unwrap();
        let out = session
            .run(&[("x", &x_t), ("bias", &bias_t), ("skip", &skip_t)])
            .unwrap();
        let expected = Tensor::from_f32(&[1, 2, 3], &[11.5, 21.0, 35.0, 44.5, 54.0, 68.0]).unwrap();
        assert_close("BiasAdd", &out, &[expected], 1e-6);
    }

    // 2. com.microsoft::ScaledSiLU (runtime FP32 scale onto FP16 X, and attr alpha on FP32 X)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float16, static_shape([4]));
        let scale = g.create_named_value("scale", DataType::Float32, Shape::new());
        let y = g.create_named_value("y", DataType::Float16, static_shape([4]));
        g.add_input(x);
        g.add_input(scale);
        g.add_output(y);
        g.insert_node(contrib_node(
            "ScaledSiLU",
            vec![Some(x), Some(scale)],
            vec![Some(y)],
            HashMap::new(),
        ));
        let mut session = InferenceSession::from_graph(g).unwrap();
        assert_eq!(count_msft(session.graph()), 0);
        let vals = [-2.0f32, -0.5, 0.5, 2.0];
        let s = 1.5f32;
        let x_t = tensor_f16(&[4], &vals);
        let s_t = Tensor::from_f32(&[], &[s]).unwrap();
        let out = session.run(&[("x", &x_t), ("scale", &s_t)]).unwrap();
        let expected_vals: Vec<f32> = vals
            .iter()
            .map(|&v| {
                let z = v * s;
                z / (1.0 + (-z).exp())
            })
            .collect();
        let expected = tensor_f16(&[4], &expected_vals);
        assert_close("ScaledSiLU(runtime-scale-fp16)", &out, &[expected], 1e-2);
    }

    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([4]));
        g.add_input(x);
        g.add_output(y);
        let mut attrs = HashMap::new();
        attrs.insert("alpha".into(), Attribute::Float(1.75));
        g.insert_node(contrib_node(
            "ScaledSiLU",
            vec![Some(x)],
            vec![Some(y)],
            attrs,
        ));
        let mut session = InferenceSession::from_graph(g).unwrap();
        assert_eq!(count_msft(session.graph()), 0);
        let vals = [-2.0f32, -0.5, 0.5, 2.0];
        let x_t = Tensor::from_f32(&[4], &vals).unwrap();
        let out = session.run(&[("x", &x_t)]).unwrap();
        let expected_vals: Vec<f32> = vals
            .iter()
            .map(|&v| {
                let z = v * 1.75;
                z / (1.0 + (-z).exp())
            })
            .collect();
        let expected = Tensor::from_f32(&[4], &expected_vals).unwrap();
        assert_close("ScaledSiLU(attr-alpha)", &out, &[expected], 1e-6);
    }

    // 3. com.microsoft::FusedMatMul (transB=1, alpha=0.5) -> Transpose + MatMul + Mul
    {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let a = g.create_named_value("a", DataType::Float32, static_shape([2, 3]));
        let b = g.create_named_value("b", DataType::Float32, static_shape([2, 3]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 2]));
        g.add_input(a);
        g.add_input(b);
        g.add_output(y);
        let mut attrs = HashMap::new();
        attrs.insert("transB".into(), Attribute::Int(1));
        attrs.insert("alpha".into(), Attribute::Float(0.5));
        g.insert_node(contrib_node(
            "FusedMatMul",
            vec![Some(a), Some(b)],
            vec![Some(y)],
            attrs,
        ));
        let mut session = InferenceSession::from_graph(g).unwrap();
        assert_eq!(count_msft(session.graph()), 0);
        // A = [[1,2,3],[4,5,6]], B = [[1,0,1],[0,1,1]], B^T = [[1,0],[0,1],[1,1]]
        // A @ B^T = [[4,5],[10,11]], * 0.5 = [[2.0, 2.5], [5.0, 5.5]]
        let a_t = Tensor::from_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b_t = Tensor::from_f32(&[2, 3], &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0]).unwrap();
        let out = session.run(&[("a", &a_t), ("b", &b_t)]).unwrap();
        let expected = Tensor::from_f32(&[2, 2], &[2.0, 2.5, 5.0, 5.5]).unwrap();
        assert_close("FusedMatMul(transB+alpha)", &out, &[expected], 1e-6);
    }
}

#[test]
fn inverse_gqa_repeats_each_query_for_its_contiguous_state_group() {
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    g.set_opset_import(MICROSOFT_DOMAIN, 1);
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 4]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 8]));
    let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 8]));
    let y = g.create_named_value("y", DataType::Float32, static_shape([1, 2, 8]));
    let s = g.create_named_value("s", DataType::Float32, static_shape([1, 4, 2, 2]));
    for val in [q, k, v] {
        g.add_input(val);
    }
    g.add_output(y);
    g.add_output(s);
    let mut attrs = HashMap::new();
    attrs.insert("q_num_heads".into(), Attribute::Int(2));
    attrs.insert("kv_num_heads".into(), Attribute::Int(4));
    attrs.insert("update_rule".into(), Attribute::String("linear".into()));
    g.insert_node(contrib_node(
        "LinearAttention",
        vec![Some(q), Some(k), Some(v)],
        vec![Some(y), Some(s)],
        attrs,
    ));

    let mut session = InferenceSession::from_graph(g).unwrap();
    assert_eq!(count_msft(session.graph()), 0);
    let q_t = Tensor::from_f32(&[1, 2, 4], &[1., 1., 2., 2., 1., 1., 2., 2.]).unwrap();
    let k_t = Tensor::from_f32(&[1, 2, 8], &[0.25; 16]).unwrap();
    let v_t = Tensor::from_f32(&[1, 2, 8], &[1.0; 16]).unwrap();
    let out = session
        .run(&[("q", &q_t), ("k", &k_t), ("v", &v_t)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 2, 8]);
    assert_eq!(out[1].shape, [1, 4, 2, 2]);
    for (i, actual) in out[0].to_vec_f32().into_iter().enumerate() {
        let expected = (1 + i / 8) as f32 * (1 + (i % 8) / 4) as f32 * 0.5 / 2f32.sqrt();
        assert!(
            (actual - expected).abs() < 1e-6,
            "index {i} got {actual}, expected {expected}"
        );
    }
}

#[test]
fn ep_context_export_preserves_single_opset_on_opset17_contrib_silu() {
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    g.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    let r = g.create_value(DataType::Float32, static_shape([2, 4]));
    let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    g.add_output(y);
    g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![r]));
    g.insert_node(contrib_node(
        "Silu",
        vec![Some(r)],
        vec![Some(y)],
        HashMap::new(),
    ));

    let bytes = encode_model(&Model::new(&g)).expect("encode opset-17 contrib Silu model");
    let temp = std::env::temp_dir().join(format!(
        "nxrt_epctx_opset17_msft_silu_{}.onnx",
        std::process::id()
    ));
    let temp_str = temp.to_string_lossy().into_owned();

    let session = InferenceSession::builder()
        .model_bytes(bytes)
        .option("ep.context_enable", "1")
        .option("ep.context_file_path", &temp_str)
        .build()
        .expect("build session with ep.context_enable=1");

    // The provider's required conversion yields one opset, so export has no mixed node versions.
    assert_eq!(session.graph().opset_imports().get("").copied(), Some(29));
    let exported = session
        .export_ep_context(std::path::Path::new("model.onnx"), &[])
        .expect("export_ep_context must succeed without mixed node versions");
    assert_eq!(exported, temp);
    assert!(temp.exists());
    let _ = std::fs::remove_file(&temp);
}

#[test]
fn fp16_skip_norms_preserve_fp32_intermediate_residual_precision() {
    // FP16 X=[2048, 2048], skip=[1, 0], bias=[-2048, -2048]:
    // In FP16, 2048 + 1 rounds back to 2048, giving sum=[0, 0].
    // Legacy FP32 accumulation produces sum=[1, 0], which must be preserved.
    let x_t = tensor_f16(&[1, 2], &[2048.0, 2048.0]);
    let skip_t = tensor_f16(&[1, 2], &[1.0, 0.0]);
    let gamma_t = tensor_f16(&[2], &[1.0, 1.0]);
    let beta_t = tensor_f16(&[2], &[0.0, 0.0]);
    let bias_t = tensor_f16(&[2], &[-2048.0, -2048.0]);

    for (op_name, has_beta) in [
        ("SkipLayerNormalization", true),
        ("SkipSimplifiedLayerNormalization", false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 23);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, 2]));
        let skip = g.create_named_value("skip", DataType::Float16, static_shape([1, 2]));
        let gamma = g.create_named_value("gamma", DataType::Float16, static_shape([2]));
        let bias = g.create_named_value("bias", DataType::Float16, static_shape([2]));
        let y = g.create_named_value("y", DataType::Float16, static_shape([1, 2]));
        let sum = g.create_named_value("sum", DataType::Float16, static_shape([1, 2]));
        let mut inputs = vec![Some(x), Some(skip), Some(gamma)];
        let mut feeds: Vec<(&str, &Tensor)> =
            vec![("x", &x_t), ("skip", &skip_t), ("gamma", &gamma_t)];
        for v in [x, skip, gamma] {
            g.add_input(v);
        }
        if has_beta {
            let beta = g.create_named_value("beta", DataType::Float16, static_shape([2]));
            g.add_input(beta);
            inputs.push(Some(beta));
            feeds.push(("beta", &beta_t));
        }
        g.add_input(bias);
        inputs.push(Some(bias));
        feeds.push(("bias", &bias_t));
        g.add_output(y);
        g.add_output(sum);
        let mut attrs = HashMap::new();
        attrs.insert("epsilon".into(), Attribute::Float(1e-5));
        g.insert_node(contrib_node(
            op_name,
            inputs,
            vec![Some(y), None, None, Some(sum)],
            attrs,
        ));

        let mut session = InferenceSession::from_graph(g).unwrap();
        let out = session.run(&feeds).unwrap();
        assert_eq!(
            to_f64_vec(&out[1]),
            vec![1.0, 0.0],
            "{op_name}: FP16 residual sum must preserve FP32 accumulation precision"
        );
    }
}

#[test]
fn scaled_silu_fp16_preserves_exact_fp32_scale_product_bits() {
    // Bitwise contract: FP16 X=5.625, FP32 scale=1.70183 -> round_f16(5.625 * 1.70183) = 9.5703125
    // -> Swish(9.5703125) = 9.5703125 (0x48c9), NOT 9.578125 (0x48ca) from pre-rounding scale to f16.
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    g.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = g.create_named_value("x", DataType::Float16, static_shape([1]));
    let scale = g.create_named_value("scale", DataType::Float32, Shape::new());
    let y = g.create_named_value("y", DataType::Float16, static_shape([1]));
    g.add_input(x);
    g.add_input(scale);
    g.add_output(y);
    g.insert_node(contrib_node(
        "ScaledSiLU",
        vec![Some(x), Some(scale)],
        vec![Some(y)],
        HashMap::new(),
    ));

    let mut session = InferenceSession::from_graph(g).unwrap();
    assert_eq!(count_msft(session.graph()), 0);
    let x_t = tensor_f16(&[1], &[5.625]);
    let s_t = Tensor::from_f32(&[], &[1.70183]).unwrap();
    let out = session.run(&[("x", &x_t), ("scale", &s_t)]).unwrap();
    let want = tensor_f16(&[1], &[9.5703125]);
    assert_eq!(out[0].as_bytes(), want.as_bytes());
}

#[test]
fn quick_gelu_lowers_and_preserves_neg_inf_semantics_across_all_alphas() {
    // QuickGelu returns 0.0 at X = -inf across all alphas, while standard ONNX
    // Swish evaluates `-inf * 0 = NaN` (alpha > 0) or `-inf` (alpha <= 0).
    let vals = [f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -1.0, 0.0, 1.0];
    let x_t = Tensor::from_f32(&[6], &vals).unwrap();

    for alpha in [1.702f32, 0.0f32, -1.0f32] {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([6]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([6]));
        g.add_input(x);
        g.add_output(y);
        let mut attrs = HashMap::new();
        attrs.insert("alpha".into(), Attribute::Float(alpha));
        g.insert_node(contrib_node(
            "QuickGelu",
            vec![Some(x)],
            vec![Some(y)],
            attrs,
        ));

        let bytes = encode_model(&Model::new(&g)).unwrap();
        let mut opt = InferenceSession::builder()
            .model_bytes(bytes)
            .build()
            .unwrap();
        assert_eq!(count_msft(opt.graph()), 0);
        let actual = opt.run(&[("x", &x_t)]).unwrap();
        for (x, y) in vals.into_iter().zip(actual[0].to_vec_f32()) {
            let expected = if x == f32::NEG_INFINITY {
                0.
            } else {
                x / (1. + (-alpha * x).exp())
            };
            assert!(
                y.to_bits() == expected.to_bits()
                    || (y.is_nan() && expected.is_nan())
                    || (y - expected).abs() < 1e-6,
                "alpha={alpha}, x={x}, got {y}, expected {expected}"
            );
        }
    }
}

#[test]
fn simplified_norm_stash_type_10_does_not_overflow_fp32_inputs() {
    // FP32 [256, 256]: 256^2 = 65536 overflows FP16 (max 65504) if lowered to
    // standard RMSNormalization(stash_type=10). Legacy CPU SimplifiedLayerNormalization
    // ignores stash_type=10 and accumulates in FP32, producing finite [1.0, 1.0].
    let mut g = Graph::new();
    g.set_opset_import("", 23);
    g.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2]));
    let s = g.create_named_value("s", DataType::Float32, static_shape([2]));
    let y = g.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    g.add_input(x);
    g.add_input(s);
    g.add_output(y);
    let mut attrs = HashMap::new();
    attrs.insert("stash_type".into(), Attribute::Int(10));
    g.insert_node(contrib_node(
        "SimplifiedLayerNormalization",
        vec![Some(x), Some(s)],
        vec![Some(y)],
        attrs,
    ));

    let mut session = InferenceSession::from_graph(g).unwrap();
    assert_eq!(count_msft(session.graph()), 0);
    let x_t = Tensor::from_f32(&[1, 2], &[256.0, 256.0]).unwrap();
    let s_t = Tensor::from_f32(&[2], &[1.0, 1.0]).unwrap();
    let out = session.run(&[("x", &x_t), ("s", &s_t)]).unwrap();
    let vals = out[0].to_vec_f32();
    assert!(
        vals.iter().all(|v| v.is_finite() && (v - 1.0).abs() < 1e-4),
        "{vals:?}"
    );
}

#[test]
fn packed_keys_are_grouped_by_contiguous_state_heads() {
    for query in [1, 2, 4] {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let q = g.create_named_value("q", DataType::Float32, static_shape([1, 1, query]));
        let k = g.create_named_value("k", DataType::Float32, static_shape([1, 1, 2]));
        let v = g.create_named_value("v", DataType::Float32, static_shape([1, 1, 4]));
        let past = g.create_named_value("past", DataType::Float32, static_shape([1, 4, 1, 1]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 1, 4]));
        let state = g.create_named_value("state", DataType::Float32, static_shape([1, 4, 1, 1]));
        for val in [q, k, v, past] {
            g.add_input(val);
        }
        g.add_output(y);
        g.add_output(state);
        g.insert_node(contrib_node(
            "LinearAttention",
            vec![Some(q), Some(k), Some(v), Some(past)],
            vec![Some(y), Some(state)],
            HashMap::from([
                ("q_num_heads".into(), Attribute::Int(query as i64)),
                ("kv_num_heads".into(), Attribute::Int(4)),
                ("update_rule".into(), Attribute::String("linear".into())),
            ]),
        ));
        let mut session = InferenceSession::from_graph(g).unwrap();
        assert_eq!(count_msft(session.graph()), 0);
        if query == 2 {
            assert!(
                !session
                    .graph()
                    .nodes()
                    .iter()
                    .any(|(_, n)| n.op_type == "Tile")
            );
        }
        let q = Tensor::from_f32(&[1, 1, query], &vec![1.; query]).unwrap();
        let k = Tensor::from_f32(&[1, 1, 2], &[2., 3.]).unwrap();
        let v = Tensor::from_f32(&[1, 1, 4], &[1.; 4]).unwrap();
        let past = Tensor::from_f32(&[1, 4, 1, 1], &[0.; 4]).unwrap();
        let outputs = session
            .run(&[("q", &q), ("k", &k), ("v", &v), ("past", &past)])
            .unwrap();
        assert_eq!(outputs.len(), 2);
        for output in outputs {
            assert_eq!(to_f64_vec(&output), [2., 2., 3., 3.]);
        }
    }
}

#[test]
fn linear_attention_v_num_heads_mismatch_preserves_legacy_state_geometry() {
    // Legacy com.microsoft::LinearAttention ignores positive v_num_heads != kv_num_heads
    // (keeping state head count == kv_num_heads = 2), whereas opset-29 would change
    // state head count to v_num_heads = 4. Drop the ignored field before converting.
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    g.set_opset_import(MICROSOFT_DOMAIN, 1);
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 4]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 4]));
    let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 4]));
    let past = g.create_named_value("past", DataType::Float32, static_shape([1, 2, 2, 2]));
    let y = g.create_named_value("y", DataType::Float32, static_shape([1, 2, 4]));
    let present = g.create_named_value("present", DataType::Float32, static_shape([1, 2, 2, 2]));
    for val in [q, k, v, past] {
        g.add_input(val);
    }
    g.add_output(y);
    g.add_output(present);
    let mut attrs = HashMap::new();
    attrs.insert("q_num_heads".into(), Attribute::Int(2));
    attrs.insert("kv_num_heads".into(), Attribute::Int(2));
    attrs.insert("v_num_heads".into(), Attribute::Int(4));
    attrs.insert("update_rule".into(), Attribute::String("linear".into()));
    g.insert_node(contrib_node(
        "LinearAttention",
        vec![Some(q), Some(k), Some(v), Some(past)],
        vec![Some(y), Some(present)],
        attrs,
    ));

    let q_t =
        Tensor::from_f32(&[1, 2, 4], &[0.5, -0.25, 0.75, 0.1, -0.5, 0.25, 0.3, -0.2]).unwrap();
    let k_t = Tensor::from_f32(&[1, 2, 4], &[0.2, 0.4, -0.3, 0.6, 0.1, -0.5, 0.2, 0.3]).unwrap();
    let v_t = Tensor::from_f32(&[1, 2, 4], &[1.0, 2.0, -1.0, 0.5, 0.25, -0.75, 1.5, -0.5]).unwrap();
    let past_t =
        Tensor::from_f32(&[1, 2, 2, 2], &[0.1, 0.2, 0.3, 0.4, -0.1, -0.2, 0.5, 0.6]).unwrap();
    let feeds = [("q", &q_t), ("k", &k_t), ("v", &v_t), ("past", &past_t)];

    let mut control = g.clone();
    control
        .nodes_mut()
        .next()
        .unwrap()
        .attributes_mut()
        .remove("v_num_heads");
    let expected = InferenceSession::from_graph(control)
        .unwrap()
        .run(&feeds)
        .unwrap();
    let mut opt = InferenceSession::from_graph(g).unwrap();
    assert_eq!(count_msft(opt.graph()), 0);
    let actual = opt.run(&feeds).unwrap();
    assert_close("LinearAttention(v_num_heads!=kv)", &actual, &expected, 1e-6);
}

#[test]
fn imported_attention_preserves_key_order_mask_and_scale() {
    for transposed in [0, 1] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let mut input = |name: &str, shape: [usize; 2]| {
            let x = g.create_named_value(name, DataType::Float32, static_shape(shape));
            g.add_input(x);
            x
        };
        let q = input("q", [1, 2]);
        let k = input("k", if transposed == 1 { [2, 3] } else { [3, 2] });
        let v = input("v", [3, 1]);
        let m = input("m", [1, 3]);
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 1]));
        g.add_output(y);
        g.insert_node(contrib_node(
            "FusedAttention",
            vec![Some(q), Some(k), Some(v), Some(m)],
            vec![Some(y)],
            HashMap::from([
                ("scale".into(), Attribute::Float(0.5)),
                ("k_transposed".into(), Attribute::Int(transposed)),
            ]),
        ));
        let mut session = InferenceSession::from_graph(g).unwrap();
        assert_eq!(count_msft(session.graph()), 0);
        let q = Tensor::from_f32(&[1, 2], &[1., 2.]).unwrap();
        let k = if transposed == 1 {
            Tensor::from_f32(&[2, 3], &[2., 0., 2., 0., 2., 2.])
        } else {
            Tensor::from_f32(&[3, 2], &[2., 0., 0., 2., 2., 2.])
        }
        .unwrap();
        let v = Tensor::from_f32(&[3, 1], &[1., 4., 7.]).unwrap();
        let m = Tensor::from_f32(&[1, 3], &[0., -1., -2.]).unwrap();
        let result = session
            .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &m)])
            .unwrap();
        // Scores [1,2,3] become uniform only after the mask.
        assert!((result[0].to_vec_f32()[0] - 4.).abs() < 1e-6);
    }
}

#[test]
fn residual_rms_exposes_zero_mean_inverse_and_sum_separately() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2]));
    let skip = g.create_named_value("skip", DataType::Float32, static_shape([1, 2]));
    let scale = g.create_named_value("scale", DataType::Float32, static_shape([2]));
    for input in [x, skip, scale] {
        g.add_input(input);
    }
    let outputs = [("y", 2), ("zero", 1), ("inv", 1), ("sum", 2)].map(|(name, width)| {
        let v = g.create_named_value(name, DataType::Float32, static_shape([1, width]));
        g.add_output(v);
        Some(v)
    });
    g.insert_node(contrib_node(
        "SkipSimplifiedLayerNormalization",
        vec![Some(x), Some(skip), Some(scale)],
        outputs.to_vec(),
        HashMap::from([("epsilon".into(), Attribute::Float(0.))]),
    ));
    let mut s = InferenceSession::from_graph(g).unwrap();
    assert_eq!(count_msft(s.graph()), 0);
    let x = Tensor::from_f32(&[1, 2], &[1., 3.]).unwrap();
    let skip = Tensor::from_f32(&[1, 2], &[1., -1.]).unwrap();
    let scale = Tensor::from_f32(&[2], &[2., 3.]).unwrap();
    let got = s
        .run(&[("x", &x), ("skip", &skip), ("scale", &scale)])
        .unwrap();
    for (t, want) in got
        .iter()
        .zip([vec![2., 3.], vec![0.], vec![0.5], vec![2., 2.]])
    {
        assert_eq!(t.to_vec_f32(), want);
    }
    assert_eq!(got.len(), 4);
}

#[test]
fn packed_embedding_only_decodes_selected_rows() {
    use nxrt_ir::graph_rewrite::OptimizationPass;
    for bits in [2usize, 4, 8] {
        for explicit in [true, false] {
            let mut g = Graph::new();
            g.set_opset_import("", 18);
            g.set_opset_import(MICROSOFT_DOMAIN, 1);
            let cols = 36 * bits / 8;
            let zcols = (3 * bits).div_ceil(8);
            let data = g.create_named_value("data", DataType::Uint8, static_shape([2, cols]));
            let indices = g.create_named_value("indices", DataType::Int64, static_shape([2]));
            let scale = g.create_named_value("scale", DataType::Float32, static_shape([2, 3]));
            let mut inputs = vec![data, indices, scale];
            if explicit {
                inputs.push(g.create_named_value("zp", DataType::Uint8, static_shape([2, zcols])))
            }
            for &v in &inputs {
                g.add_input(v);
            }
            let y = g.create_named_value("y", DataType::Float32, static_shape([2, 36]));
            g.add_output(y);
            g.insert_node(contrib_node(
                "GatherBlockQuantized",
                inputs.into_iter().map(Some).collect(),
                vec![Some(y)],
                HashMap::from([
                    ("bits".into(), Attribute::Int(bits as i64)),
                    ("block_size".into(), Attribute::Int(16)),
                ]),
            ));
            let mut portable = g.clone();
            nxrt_optimizer::MicrosoftDomainLowering::new()
                .run(&mut portable, &PassContext::new())
                .unwrap();
            assert!(portable.nodes().values().all(Node::is_default_domain));
            let codes = portable
                .nodes()
                .values()
                .find(|n| n.op_type == "DequantizeLinear")
                .unwrap()
                .inputs()[0]
                .unwrap();
            // A visible intermediate must prevent consuming the whole region.
            portable.add_output(codes);
            let raw: Vec<_> = (0..2 * cols).map(|j| (j * 23 + 11) as u8).collect();
            let data = Tensor::from_raw(DataType::Uint8, vec![2, cols], &raw).unwrap();
            let indices = Tensor::from_i64(&[2], &[-1, 0]).unwrap();
            let scales = [1., 2., 3., 4., 5., 6.];
            let scale = Tensor::from_f32(&[2, 3], &scales).unwrap();
            let zeros: Vec<_> = (0..2 * zcols).map(|j| (j * 31 + 9) as u8).collect();
            let zp = Tensor::from_raw(DataType::Uint8, vec![2, zcols], &zeros).unwrap();
            let mut feeds = vec![("data", &data), ("indices", &indices), ("scale", &scale)];
            if explicit {
                feeds.push(("zp", &zp))
            }
            let extract = |bytes: &[u8], idx: usize| {
                ((bytes[idx * bits / 8] >> (idx * bits % 8)) as usize & ((1 << bits) - 1)) as f32
            };
            let want: Vec<_> = (0..72)
                .map(|j| {
                    let row = 1 - j / 36;
                    let col = j % 36;
                    let zero = if explicit {
                        extract(&zeros[row * zcols..], col / 16)
                    } else {
                        (1 << (bits - 1)) as f32
                    };
                    (extract(&raw[row * cols..], col) - zero) * scales[row * 3 + col / 16]
                })
                .collect();
            for (graph, fused) in [(portable, false), (g, true)] {
                let mut session = InferenceSession::from_graph(graph).unwrap();
                let ops: Vec<_> = session
                    .graph()
                    .nodes()
                    .values()
                    .map(|n| n.op_type.as_str())
                    .collect();
                assert_eq!(
                    ops.contains(&"BlockwiseEmbedding"),
                    fused,
                    "{ops:?} bits={bits} explicit={explicit}"
                );
                assert_eq!(session.run(&feeds).unwrap()[0].to_vec_f32(), want);
            }
        }
    }
}

#[test]
fn packed_projection_preserves_tail_groups_and_bias_rounding() {
    use nxrt_ir::graph_rewrite::OptimizationPass;
    // K=19 leaves thirteen garbage codes after each row. Explicit indices
    // reverse scale groups and the unused padded indices must be ignored.
    for (bits, indexed, narrow) in [
        (2usize, false, false),
        (4, true, false),
        (8, false, true),
        (4, false, true),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let ty = if narrow {
            DataType::Float16
        } else {
            DataType::Float32
        };
        let a = g.create_named_value("a", ty, static_shape([1, 19]));
        let w = g.create_named_value("w", DataType::Uint8, static_shape([2, 2, 2 * bits]));
        let s = g.create_named_value("s", ty, static_shape([4]));
        let zcols = (2 * bits).div_ceil(8);
        let z = g.create_named_value("z", DataType::Uint8, static_shape([2 * zcols]));
        let i = indexed.then(|| g.create_named_value("i", DataType::Int32, static_shape([32])));
        let bias = g.create_named_value("b", ty, static_shape([2]));
        let args = vec![Some(a), Some(w), Some(s), Some(z), i, Some(bias)];
        for &v in args.iter().flatten() {
            g.add_input(v)
        }
        let y = g.create_named_value("y", ty, static_shape([1, 2]));
        g.add_output(y);
        g.insert_node(contrib_node(
            "MatMulNBits",
            args,
            vec![Some(y)],
            HashMap::from([
                ("K".into(), Attribute::Int(19)),
                ("N".into(), Attribute::Int(2)),
                ("block_size".into(), Attribute::Int(16)),
                ("bits".into(), Attribute::Int(bits as i64)),
            ]),
        ));
        let mut standard = g.clone();
        nxrt_optimizer::MicrosoftDomainLowering::new()
            .run(&mut standard, &PassContext::new())
            .unwrap();
        assert!(standard.nodes().values().all(Node::is_default_domain));
        let weight = standard
            .nodes()
            .values()
            .find(|p| p.op_type == "DequantizeLinear")
            .unwrap()
            .outputs()[0]
            .unwrap();
        standard.add_output(weight);
        let floats = |shape: &[usize], values: &[f32]| {
            if narrow {
                tensor_f16(shape, values)
            } else {
                Tensor::from_f32(shape, values).unwrap()
            }
        };
        let a = floats(&[1, 19], &[0.25; 19]);
        let bytes: Vec<_> = (0..8 * bits).map(|i| (17 * i + 1) as u8).collect();
        let w = Tensor::from_raw(DataType::Uint8, vec![2, 2, 2 * bits], &bytes).unwrap();
        let zeros: Vec<_> = (0..2 * zcols).map(|i| (23 * i + 2) as u8).collect();
        let z = Tensor::from_raw(DataType::Uint8, vec![2 * zcols], &zeros).unwrap();
        let scales = [0.5, 0.25, 0.125, 0.0625];
        let s = floats(&[4], &scales);
        let b = floats(&[2], &[0.5, -1.]);
        let indices: Vec<_> = (0..32)
            .flat_map(|j| (if j >= 19 { -1i32 } else { 1 - j / 16 }).to_le_bytes())
            .collect();
        let i = Tensor::from_raw(DataType::Int32, vec![32], &indices).unwrap();
        let mut feeds = vec![("a", &a), ("w", &w), ("s", &s), ("z", &z), ("b", &b)];
        if indexed {
            feeds.push(("i", &i))
        }
        let code = |data: &[u8], j: usize| {
            ((data[j * bits / 8] >> (j * bits % 8)) as usize & ((1 << bits) - 1)) as f32
        };
        let want = [0, 1].map(|r| {
            (0..19)
                .map(|j| {
                    let group = if indexed { 1 - j / 16 } else { j / 16 };
                    0.25 * (code(&bytes, r * 32 + j) - code(&zeros[r * zcols..], group))
                        * scales[r * 2 + group]
                })
                .sum::<f32>()
                + [0.5, -1.][r]
        });
        for (graph, fused) in [(standard, false), (g, true)] {
            let mut session = InferenceSession::from_graph(graph).unwrap();
            let ops: Vec<_> = session
                .graph()
                .nodes()
                .values()
                .map(|p| (p.domain(), p.op_type.as_str()))
                .collect();
            assert_eq!(
                ops.contains(&if narrow {
                    (nxrt_ir::RUNTIME_DOMAIN, "MatMulNBits")
                } else {
                    ("pkg.nxrt._private.cpu", "MatMulNBitsBias")
                }),
                fused,
                "{bits} {ops:?}"
            );
            let outputs = session.run(&feeds).unwrap();
            assert_close(
                "packed projection",
                &outputs[..1],
                &[floats(&[1, 2], &want)],
                0.,
            );
        }
    }
}

#[test]
fn packed_attention_preserves_segment_boundaries() {
    use nxrt_ir::graph_rewrite::OptimizationPass;
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    g.set_opset_import(MICROSOFT_DOMAIN, 1);
    let [q, k, v] = ["q", "k", "v"]
        .map(|name| g.create_named_value(name, DataType::Float32, static_shape([4, 2])));
    let offsets = g.create_named_value("offset", DataType::Int32, static_shape([3, 3]));
    let cumulative = g.create_named_value("cu", DataType::Int32, static_shape([4]));
    for input in [q, k, v, offsets, cumulative] {
        g.add_input(input)
    }
    let y = g.create_named_value("y", DataType::Float32, static_shape([4, 2]));
    g.add_output(y);
    g.insert_node(contrib_node(
        "PackedMultiHeadAttention",
        vec![
            Some(q),
            Some(k),
            Some(v),
            None,
            Some(offsets),
            Some(cumulative),
        ],
        vec![Some(y)],
        HashMap::from([("num_heads".into(), Attribute::Int(2))]),
    ));
    let mut standard = g.clone();
    nxrt_optimizer::MicrosoftDomainLowering::new()
        .run(&mut standard, &PassContext::new())
        .unwrap();
    assert!(standard.nodes().values().all(Node::is_default_domain));
    let mask = standard
        .nodes()
        .values()
        .find(|n| n.op_type == "Equal")
        .unwrap()
        .outputs()[0]
        .unwrap();
    standard.add_output(mask);
    let q = Tensor::from_f32(&[4, 2], &[0.; 8]).unwrap();
    let v = Tensor::from_f32(&[4, 2], &[1., 10., 3., 30., 5., 50., 7., 70.]).unwrap();
    let offsets = Tensor::from_raw(DataType::Int32, vec![3, 3], &[0; 36]).unwrap();
    for (graph, fused) in [(standard, false), (g, true)] {
        let mut session = InferenceSession::from_graph(graph).unwrap();
        let ops: Vec<_> = session
            .graph()
            .nodes()
            .values()
            .map(|p| p.op_type.as_str())
            .collect();
        assert_eq!(ops.contains(&"PackedVarlenAttention"), fused, "{ops:?}");
        for (bounds, want) in [
            ([0i32, 2, 2, 4], [2., 20., 2., 20., 6., 60., 6., 60.]),
            ([0, 1, 3, 4], [1., 10., 4., 40., 4., 40., 7., 70.]),
        ] {
            let cu = Tensor::from_raw(
                DataType::Int32,
                vec![4],
                &bounds
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let got = session
                .run(&[
                    ("q", &q),
                    ("k", &q),
                    ("v", &v),
                    ("offset", &offsets),
                    ("cu", &cu),
                ])
                .unwrap();
            assert_eq!(got[0].to_vec_f32(), want);
        }
    }
}

#[test]
fn dense_attention_keeps_bias_padding_and_present_planes() {
    for projected in [false, true] {
        let mut g = Graph::new();
        g.set_opset_import("", 18);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let mut make = |name: &str, ty, dims: &[usize]| {
            let v = g.create_named_value(name, ty, static_shape(dims.iter().copied()));
            g.add_input(v);
            Some(v)
        };
        let x = make("x", DataType::Float32, &[1, 2, 1]);
        let b = make("b", DataType::Float32, &[3]);
        let mask = make("mask", DataType::Int32, &[1, 3]);
        let (op, inputs) = if projected {
            let w = make("w", DataType::Float32, &[1, 3]);
            let past = make("past", DataType::Float32, &[2, 1, 1, 1, 1]);
            ("Attention", vec![x, w, b, mask, past])
        } else {
            let k = make("k", DataType::Float32, &[1, 2, 1]);
            let v = make("v", DataType::Float32, &[1, 2, 1]);
            let pk = make("pk", DataType::Float32, &[1, 1, 1, 1]);
            let pv = make("pv", DataType::Float32, &[1, 1, 1, 1]);
            ("MultiHeadAttention", vec![x, k, v, b, mask, None, pk, pv])
        };
        let mut out = |name: &str, dims: &[usize]| {
            let v =
                g.create_named_value(name, DataType::Float32, static_shape(dims.iter().copied()));
            g.add_output(v);
            Some(v)
        };
        let y = out("y", &[1, 2, 1]);
        let outputs = if projected {
            vec![y, out("present", &[2, 1, 1, 3, 1])]
        } else {
            vec![y, out("key", &[1, 1, 3, 1]), out("value", &[1, 1, 3, 1])]
        };
        g.insert_node(contrib_node(
            op,
            inputs,
            outputs,
            HashMap::from([
                ("num_heads".into(), Attribute::Int(1)),
                ("unidirectional".into(), Attribute::Int(1)),
            ]),
        ));
        let x = Tensor::from_f32(&[1, 2, 1], &[2., 6.]).unwrap();
        let k = Tensor::from_f32(&[1, 2, 1], &[0., 0.]).unwrap();
        let w = Tensor::from_f32(&[1, 3], &[1., 0., 1.]).unwrap();
        let bias = Tensor::from_f32(&[3], &[0., 0., 1.]).unwrap();
        let mask = Tensor::from_raw(
            DataType::Int32,
            vec![1, 3],
            &[1i32, 0, 1]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let past = Tensor::from_f32(&[2, 1, 1, 1, 1], &[0., 1.]).unwrap();
        let pk = Tensor::from_f32(&[1, 1, 1, 1], &[0.]).unwrap();
        let pv = Tensor::from_f32(&[1, 1, 1, 1], &[1.]).unwrap();
        let mut feeds = vec![("x", &x), ("b", &bias), ("mask", &mask)];
        if projected {
            feeds.extend([("w", &w), ("past", &past)])
        } else {
            feeds.extend([("k", &k), ("v", &x), ("pk", &pk), ("pv", &pv)])
        }
        let mut session = InferenceSession::from_graph(g).unwrap();
        assert_eq!(count_msft(session.graph()), 0);
        let got = session.run(&feeds).unwrap();
        assert_eq!(got[0].to_vec_f32(), [1., 4.]);
        assert_eq!(
            got[1..]
                .iter()
                .flat_map(Tensor::to_vec_f32)
                .collect::<Vec<_>>(),
            [0., 0., 0., 1., 3., 7.]
        );
    }
}

#[test]
fn routed_banks_select_before_unpack_and_preserve_ties() {
    use DataType::{Float32, Uint8};
    use nxrt_ir::graph_rewrite::OptimizationPass;
    for bits in [0usize, 4, 8, 2, 1] {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let mut args = Vec::new();
        let mut inputs = Vec::new();
        let mut add = |name, t: Tensor| {
            let id = g.create_named_value(name, t.dtype, static_shape(t.shape.iter().copied()));
            g.add_input(id);
            inputs.push((name, t));
            args.push(Some(id));
        };
        add("x", Tensor::from_f32(&[2, 16], &[1.; 32]).unwrap());
        add(
            "r",
            Tensor::from_f32(&[2, 3], &[1., 1., 1., 0., 1., 1.]).unwrap(),
        );
        for (w, s) in [("a", "sa"), ("b", "sb")] {
            if bits == 0 {
                let data: Vec<_> = (0..768).map(|i| -((1 + i / 256) as f32) / 16.).collect();
                add(w, Tensor::from_f32(&[3, 16, 16], &data).unwrap());
            } else {
                add(
                    w,
                    Tensor::from_raw(Uint8, vec![3, 16, 2 * bits], &vec![0; 96 * bits]).unwrap(),
                );
                let data: Vec<_> = (0..48)
                    .map(|i| (1 + i / 16) as f32 / (16 * (1 << (bits - 1))) as f32)
                    .collect();
                add(s, Tensor::from_f32(&[3, 16, 1], &data).unwrap());
            }
        }
        args.insert(if bits == 0 { 3 } else { 4 }, None);
        let mut attrs = HashMap::from([
            (
                "activation_type".into(),
                Attribute::String(b"identity".to_vec()),
            ),
            ("k".into(), Attribute::Int(2)),
            ("normalize_routing_weights".into(), Attribute::Int(1)),
        ]);
        if bits != 0 {
            attrs.insert("block_size".into(), Attribute::Int(16));
            attrs.insert("expert_weight_bits".into(), Attribute::Int(bits as i64));
        }
        let y = g.create_named_value("y", Float32, static_shape([2, 16]));
        g.add_output(y);
        let expert = g.insert_node(contrib_node(
            if bits == 0 { "MoE" } else { "QMoE" },
            args,
            vec![Some(y)],
            attrs,
        ));
        if bits == 4 {
            let mut opaque = g.clone();
            opaque
                .node_mut(expert)
                .attributes_mut()
                .insert("weights_prepacked".into(), Attribute::Int(1));
            nxrt_optimizer::MicrosoftDomainLowering::new()
                .run(&mut opaque, &PassContext::new())
                .unwrap();
            assert_eq!(
                count_msft(&opaque),
                1,
                "provider-packed bytes have no portable layout"
            );
            g.node_mut(expert)
                .attributes_mut()
                .insert("weights_prepacked".into(), Attribute::Int(0));
        }
        let mut standard = g.clone();
        nxrt_optimizer::MicrosoftDomainLowering::new()
            .run(&mut standard, &PassContext::new())
            .unwrap();
        assert!(standard.nodes().values().all(Node::is_default_domain));
        for unpack in standard.nodes().values().filter(|p| p.op_type == "Unpack") {
            let producer = standard
                .value(unpack.inputs()[0].unwrap())
                .producer()
                .unwrap();
            assert_eq!(standard.node(producer).op_type, "Gather");
        }
        let ids = standard
            .nodes()
            .values()
            .find(|p| p.op_type == "TopK")
            .unwrap()
            .outputs()[1]
            .unwrap();
        standard.add_output(ids);
        let feeds: Vec<_> = inputs.iter().map(|(name, t)| (*name, t)).collect();
        for (graph, fused) in [(standard, false), (g, true)] {
            let mut session = InferenceSession::from_graph(graph).unwrap();
            let ops: Vec<_> = session
                .graph()
                .nodes()
                .values()
                .map(|p| p.op_type.as_str())
                .collect();
            assert_eq!(
                ops.contains(&if bits == 0 {
                    "SelectedExperts"
                } else {
                    "SelectedQuantizedExperts"
                }),
                fused,
                "{bits} {ops:?}"
            );
            let outputs = session.run(&feeds).unwrap();
            let want = Tensor::from_f32(&[2, 16], &[[2.5; 16], [6.5; 16]].concat()).unwrap();
            assert_close("routed experts", &outputs[..1], &[want], 0.);
        }
    }
}

#[test]
fn packed_grouped_attention_preserves_sinks_and_declines_visible_scores() {
    use nxrt_ir::graph_rewrite::OptimizationPass;
    let mut g = Graph::new();
    g.set_opset_import("", 21);
    g.set_opset_import(MICROSOFT_DOMAIN, 1);
    let mut arg = |name, ty, dims: &[usize]| {
        let x = g.create_named_value(name, ty, static_shape(dims.iter().copied()));
        g.add_input(x);
        x
    };
    let x = arg("x", DataType::Float32, &[1, 2, 8]);
    let lengths = arg("lengths", DataType::Int32, &[1]);
    let total = arg("total", DataType::Int32, &[]);
    let sink = arg("sink", DataType::Float32, &[2]);
    let y = g.create_named_value("y", DataType::Float32, static_shape([1, 2, 4]));
    g.add_output(y);
    let mut args = vec![None; 12];
    args[0] = Some(x);
    args[5] = Some(lengths);
    args[6] = Some(total);
    args[11] = Some(sink);
    g.insert_node(contrib_node(
        "GroupQueryAttention",
        args,
        vec![Some(y)],
        HashMap::from([
            ("num_heads".into(), Attribute::Int(2)),
            ("kv_num_heads".into(), Attribute::Int(1)),
            ("local_window_size".into(), Attribute::Int(1)),
        ]),
    ));
    let mut standard = g.clone();
    nxrt_optimizer::MicrosoftDomainLowering::new()
        .run(&mut standard, &PassContext::new())
        .unwrap();
    assert!(standard.nodes().values().all(Node::is_default_domain));
    let scores = standard
        .nodes()
        .values()
        .find(|n| n.op_type == "Attention")
        .unwrap()
        .inputs()[3]
        .unwrap();
    standard.add_output(scores);
    let x = Tensor::from_f32(
        &[1, 2, 8],
        &[
            0., 0., 0., 0., 0., 0., 2., 4., 0., 0., 0., 0., 0., 0., 6., 8.,
        ],
    )
    .unwrap();
    let lengths = Tensor::from_raw(DataType::Int32, vec![1], &1i32.to_le_bytes()).unwrap();
    let total = Tensor::from_raw(DataType::Int32, vec![], &2i32.to_le_bytes()).unwrap();
    let sink = Tensor::from_f32(&[2], &[0., 3f32.ln()]).unwrap();
    for (graph, fused) in [(standard, false), (g, true)] {
        let mut session = InferenceSession::from_graph(graph).unwrap();
        let ops: Vec<_> = session
            .graph()
            .nodes()
            .values()
            .map(|n| n.op_type.as_str())
            .collect();
        assert_eq!(ops.contains(&"GroupQueryAttention"), fused, "{ops:?}");
        let out = session
            .run(&[
                ("x", &x),
                ("lengths", &lengths),
                ("total", &total),
                ("sink", &sink),
            ])
            .unwrap();
        let want = Tensor::from_f32(&[1, 2, 4], &[1., 2., 0.5, 1., 3., 4., 1.5, 2.]).unwrap();
        assert_close("one token window with sink", &out[..1], &[want], 1e-6);
    }
}

#[test]
fn legacy_ops_in_control_flow_bodies_use_the_same_ingress() {
    let mut branch = Graph::new();
    branch.set_opset_import("", 17);
    branch.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = branch.create_named_value("captured", DataType::Float32, static_shape([1]));
    let y = branch.create_named_value("activated", DataType::Float32, static_shape([1]));
    branch.insert_node(contrib_node(
        "Silu",
        vec![Some(x)],
        vec![Some(y)],
        HashMap::new(),
    ));
    branch.add_output(y);
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);
    let c = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("captured", DataType::Float32, static_shape([1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    graph.add_input(c);
    graph.add_input(x);
    graph.add_output(y);
    let id = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(c)], vec![y]));
    graph.set_subgraph(id, "then_branch", branch.clone());
    graph.set_subgraph(id, "else_branch", branch);
    let mut session = InferenceSession::from_graph(graph).unwrap();
    assert_eq!(session.graph().subgraphs().len(), 2);
    for body in session.graph().subgraphs().values() {
        assert_eq!(count_msft(body), 0);
    }
    let x = Tensor::from_f32(&[1], &[1.]).unwrap();
    for bit in [0, 1] {
        let cond = Tensor::from_raw(DataType::Bool, vec![], &[bit]).unwrap();
        let out = session.run(&[("cond", &cond), ("captured", &x)]).unwrap();
        assert_close(
            "captured activation",
            &out,
            &[Tensor::from_f32(&[1], &[1. / (1. + (-1f32).exp())]).unwrap()],
            1e-6,
        );
    }
}
