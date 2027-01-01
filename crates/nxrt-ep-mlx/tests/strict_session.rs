//! Load the actual plugin in Native. A partial CPU plan fails the fixture.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use anyhow::{Context, ensure};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{DataType, Dim, Graph, Node, NodeId, static_shape};
use nxrt_session::{
    InferenceSession, PluginExecutionProvider, Tensor,
    plugin_interop::{NativePluginSpec, PluginPlacement},
};
use std::sync::Arc;

fn session(graph: Graph) -> anyhow::Result<InferenceSession> {
    strict_session(graph, false)
}

fn strict_session(graph: Graph, preserve_opset: bool) -> anyhow::Result<InferenceSession> {
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .context("set NXRT_MLX_PLUGIN_PATH to the built libnxrt_ep_mlx.dylib")?;
    let spec = NativePluginSpec::host(
        library.into(),
        None,
        "mlx",
        "mlx",
        Default::default(),
        PluginPlacement::Exclusive,
    )?;
    let provider = PluginExecutionProvider::new(spec, Arc::new(CpuExecutionProvider::new()?))?;
    let session = InferenceSession::builder()
        .option("ep.context_enable", if preserve_opset { "1" } else { "0" })
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(Arc::new(provider))
        .build()?;
    // Routed plans retain source nodes. Inspect the prepared executor for
    // every region, including sessions without a separate placement report.
    let count = session
        .heterogeneous_plan()
        .map_or(1, |plan| plan.partitions.len());
    ensure!(count > 0, "expected a nonempty MLX plan");
    for i in 0..count {
        let region = session
            .execution_region(i)
            .context("missing execution region")?;
        ensure!(
            region.provider == "mlx" && region.source_nodes != Some(0),
            "expected only MLX partitions, region {i} ran on {}",
            region.provider
        );
    }
    Ok(session)
}

#[test]
#[ignore = "requires a built MLX dylib and Metal GPU"]
fn matmul_relu_rebinds_inputs_across_shapes() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let rows = Dim::Symbolic(graph.intern_symbol("rows"));
    let x = graph.create_named_value("x", DataType::Float32, vec![rows, Dim::Static(3)]);
    let w = graph.create_named_value("w", DataType::Float32, static_shape([3, 2]));
    let product =
        graph.create_named_value("product", DataType::Float32, vec![rows, Dim::Static(2)]);
    let y = graph.create_named_value("y", DataType::Float32, vec![rows, Dim::Static(2)]);
    graph.add_input(x);
    graph.add_input(w);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![product],
    ));
    graph.insert_node(Node::new(NodeId(1), "Relu", vec![Some(product)], vec![y]));
    graph.add_output(y);
    let mut session = session(graph)?;
    for (rows, factor) in [(3, 1.0f32), (1, -2.), (1, 2.), (5, -1.), (3, 0.5)] {
        let values: Vec<_> = (0..rows * 3).map(|i| i as f32 - 2.).collect();
        let x = Tensor::from_f32(&[rows, 3], &values)?;
        let w = Tensor::from_f32(&[3, 2], &[factor, -1., 2., 0., -1., factor])?;
        let actual = session.run(&[("x", &x), ("w", &w)])?;
        let expected: Vec<_> = values
            .chunks_exact(3)
            .flat_map(|r| {
                [
                    (r[0] * factor + 2. * r[1] - r[2]).max(0.),
                    (r[2] * factor - r[0]).max(0.),
                ]
            })
            .collect();
        assert_eq!(actual[0].shape, [rows, 2]);
        assert_eq!(actual[0].to_vec_f32(), expected);
    }
    Ok(())
}

#[cfg(feature = "image-decoder")]
#[test]
#[ignore = "requires a built MLX dylib and Metal GPU"]
fn shared_image_decode_publishes_actual_shape() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 20);
    let length = Dim::Symbolic(graph.intern_symbol("length"));
    let h = Dim::Symbolic(graph.intern_symbol("h"));
    let w = Dim::Symbolic(graph.intern_symbol("w"));
    let input = graph.create_named_value("encoded", DataType::Uint8, vec![length]);
    let output = graph.create_named_value("image", DataType::Uint8, vec![h, w, Dim::Static(3)]);
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "ImageDecoder",
        vec![Some(input)],
        vec![output],
    ));
    let mut session = session(graph)?;
    for (bytes, shape, expected) in [
        (
            b"P6\n2 1\n255\n\x01\x02\x03\x04\x05\x06".as_slice(),
            [1, 2, 3],
            &[1, 2, 3, 4, 5, 6][..],
        ),
        (b"invalid", [0, 0, 3], &[][..]),
        (b"P6\n1 1\n255\n\x04\x05\x06", [1, 1, 3], &[4, 5, 6][..]),
    ] {
        let encoded = Tensor::from_raw(DataType::Uint8, vec![bytes.len()], bytes)?;
        let actual = session.run(&[("encoded", &encoded)])?;
        assert_eq!(actual[0].shape, shape);
        assert_eq!(actual[0].as_bytes(), expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires a built MLX dylib and Metal GPU"]
fn private_conversion_and_fusion_keep_weight_and_output_slots() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, TensorData, WeightRef};
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3]));
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([3]));
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([3]));
    let gate = graph.create_named_value("gate", DataType::Float32, static_shape([3]));
    let activation = graph.create_named_value("activation", DataType::Float32, static_shape([3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 1]));
    graph.add_input(x);
    graph.set_initializer(
        bias,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![3],
            [1f32, -2., 3.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ))),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![sum],
    ));
    graph.insert_node(Node::new(NodeId(1), "Sigmoid", vec![Some(sum)], vec![gate]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Mul",
        vec![Some(sum), Some(gate)],
        vec![activation],
    ));
    let mut expand = Node::new(NodeId(3), "Unsqueeze", vec![Some(activation)], vec![y]);
    expand
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![1]));
    graph.insert_node(expand);
    graph.add_output(y);
    graph.add_output(sum);

    let mut session = session(graph)?;
    for values in [[-2f32, 2., -1.], [1., -1., 4.]] {
        let input = Tensor::from_f32(&[3], &values)?;
        let actual = session.run(&[("x", &input)])?;
        let expected = [values[0] + 1., values[1] - 2., values[2] + 3.];
        assert_eq!(actual[1].to_vec_f32(), expected);
        assert_eq!(actual[0].shape, [3, 1]);
        for (value, x) in actual[0].to_vec_f32().into_iter().zip(expected) {
            assert!((value - x / (1. + (-x).exp())).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built MLX dylib and Metal GPU"]
fn lookup4_reloads_without_decoder_or_source_graph() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, TensorData, WeightRef};
    use nxrt_loader::{Model, encode_model, load_model_ir_bytes};
    const DOMAIN: &str = "pkg.nxrt._private.mlx";
    let book = std::array::from_fn::<_, 16, _>(|i| (i as f32 - 7.) * 0.12345);
    // Non-square and padded, with the high and low nibbles deliberately different.
    let packed = [0x12, 0xa4, 0x56, 0xf8, 0x90, 0xbc, 0xde, 0x37];
    let scales = [0.531f32, -0.875];
    for transpose in [false, true] {
        for round in [0, 10, 16] {
            let (k, n) = if transpose { (5, 3) } else { (3, 5) };
            let bytes = {
                let mut g = Graph::new();
                g.set_opset_import("", 29);
                g.set_opset_import(DOMAIN, 1);
                let x = g.create_named_value("x", DataType::Float32, static_shape([k, k]));
                let y = g.create_named_value("y", DataType::Float32, static_shape([k, n]));
                g.add_input(x);
                g.add_output(y);
                let mut init = |name: &str, dtype, count, data| {
                    let id = g.create_named_value(name, dtype, static_shape([count]));
                    g.set_initializer(
                        id,
                        WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, vec![count], data))),
                    );
                    id
                };
                let p = init("bytes", DataType::Uint8, 8, packed.to_vec());
                let s = init(
                    "scale",
                    DataType::Float32,
                    2,
                    scales.into_iter().flat_map(f32::to_le_bytes).collect(),
                );
                let mut op = Node::new(
                    NodeId(0),
                    "Lookup4MatMul",
                    vec![Some(x), Some(p), Some(s)],
                    vec![y],
                )
                .with_domain(DOMAIN);
                for (name, value) in [
                    ("rows", 3),
                    ("cols", 5),
                    ("block_size", 8),
                    ("transB", i64::from(transpose)),
                    ("round_to", round),
                ] {
                    op.attributes.insert(name.into(), Attribute::Int(value));
                }
                op.attributes.insert(
                    "codebook_bits".into(),
                    Attribute::Ints(book.map(|v| i64::from(v.to_bits())).to_vec()),
                );
                g.insert_node(op);
                encode_model(&Model::new(&g))?
            };
            let graph = load_model_ir_bytes(&bytes, &Default::default())?;
            drop(bytes);
            ensure!(graph.num_nodes() == 1, "unexpected decoder in lookup graph");
            let mut run = session(graph)?;
            let values: Vec<_> = (0..k * k).map(|i| f32::from(i / k == i % k)).collect();
            let x = Tensor::from_f32(&[k, k], &values)?;
            let y = run.run(&[("x", &x)])?;
            assert_eq!(y[0].shape, [k, n]);
            let actual = y[0].to_vec_f32();
            for (i, &v) in actual.iter().enumerate() {
                let flat = if transpose { (i % n) * k + i / n } else { i };
                let code = if flat % 2 == 0 {
                    packed[flat / 2] >> 4
                } else {
                    packed[flat / 2] & 15
                };
                let value = book[code as usize] * scales[flat / 8];
                let expected = match round {
                    10 => half::f16::from_f32(value).to_f32(),
                    16 => half::bf16::from_f32(value).to_f32(),
                    _ => value,
                };
                assert_eq!(
                    v, expected,
                    "element {i}, transB={transpose}, round_to={round}"
                );
            }
        }
    }
    Ok(())
}

#[path = "weight_cases/blocks.rs"]
mod blocks;
#[path = "weight_cases/export.rs"]
mod export;
mod weight_cases;

#[test]
#[ignore = "requires a built MLX dylib and Metal GPU"]
fn encoded_consumers_reload_without_weight_producers() -> anyhow::Result<()> {
    use nxrt_loader::{Model, encode_model, load_model_ir_bytes};
    for (op, bank) in weight_cases::cases() {
        let bytes = encode_model(&Model::new(&weight_cases::graph(op, true, bank)))?;
        let graph = load_model_ir_bytes(&bytes, &Default::default())?;
        drop(bytes);
        assert_eq!(graph.num_nodes(), 1);
        let mut run = session(graph).with_context(|| format!("reload {op} {bank:?}"))?;
        let input = export::input(op, bank)?;
        let y = run
            .run(&[("x", &input)])
            .with_context(|| format!("execute {op} {bank:?}"))?;
        let expected = weight_cases::expected(op, bank)?;
        assert_eq!(y[0].to_vec_f32(), expected, "{op} {bank:?}");
        // Give nxrt-bench the matching unfused graph, never the private call.
        if let Some(dir) = std::env::var_os("NXRT_MLX_ABLATION_FIXTURES") {
            export::source(&std::path::PathBuf::from(dir), op, bank, &input)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built MLX dylib and Metal GPU"]
fn reloaded_grouped_qdq_checks_live_routes_before_every_launch() -> anyhow::Result<()> {
    use nxrt_loader::{Model, encode_model, load_model_ir_bytes};
    let op = "QdqGroupedMatMul";
    for bank in [
        weight_cases::Bank::Qdq(DataType::Int8),
        weight_cases::Bank::Qdq(DataType::Uint8),
    ] {
        let bytes = {
            let mut graph = weight_cases::graph(op, true, bank);
            let ids = graph.node(NodeId(0)).inputs()[6].unwrap();
            graph.remove_initializer(ids).unwrap();
            graph.add_input(ids);
            encode_model(&Model::new(&graph))?
        };
        let mut run = session(load_model_ir_bytes(&bytes, &Default::default())?)?;
        let x = export::input(op, bank)?;
        let mut launch = |ids: [i64; 2]| -> anyhow::Result<Vec<f32>> {
            let ids = Tensor::from_i64(&[1, 2], &ids)?;
            let outputs = run.run(&[("x", &x), ("ids", &ids)])?;
            Ok(outputs[0].to_vec_f32())
        };
        let expected = weight_cases::expected(op, bank)?;
        assert_eq!(launch([1, 0])?, expected);
        for bad in [[0, -1], [2, 0]] {
            let err = launch(bad).unwrap_err();
            assert!(format!("{err:#}").contains("group_indices"), "{err:#}");
            assert_eq!(launch([0, 0])?, expected[32..].repeat(2));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built MLX dylib and Metal GPU"]
fn encoded_consumers_decline_invalid_private_contracts() {
    use nxrt_ir::Attribute::{Int, Ints};
    // These are source semantics. Selecting the Metal reader and silently
    // computing FP32 would change an explicitly requested integer dot product.
    for (arithmetic, version) in [("float32", 1), ("q8_0", 2), ("q8_k", 3), ("float32", 2)] {
        let mut g = weight_cases::graph(
            "PackedGemm",
            false,
            weight_cases::Bank::Gguf(nxrt_ir::dequantize_packed::Format::Q8_0),
        );
        let mut dq = g.node_mut(NodeId(0));
        dq.attributes_mut().insert(
            "activation_arithmetic".into(),
            nxrt_ir::Attribute::String(arithmetic.into()),
        );
        dq.attributes_mut()
            .insert("block_layout_version".into(), Int(version));
        assert_eq!(session(g).is_ok(), version == 1, "{arithmetic} v{version}");
    }
    for (op, key, value) in [
        ("PackedMatMul", "weight_views", Ints(vec![2, 32, 32, 0, 0])),
        ("PackedGemm", "weight_shape", Ints(vec![31, 32])),
        ("PackedGroupedMatMul", "device_routes", Int(1)),
        ("PackedGather", "axis", Int(1)),
        ("PackedConv", "group", Int(2)),
        ("QdqMatMul", "weight_transposed", Int(3)),
        ("QdqGemm", "w_axis", Ints(vec![1])),
        ("QdqGroupedMatMul", "weight_transposed", Int(1)),
    ] {
        let bank = if op.starts_with("Packed") {
            weight_cases::Bank::Gguf(nxrt_ir::dequantize_packed::Format::Q8_0)
        } else {
            weight_cases::Bank::Qdq(DataType::Int8)
        };
        let mut graph = weight_cases::graph(op, true, bank);
        graph
            .node_mut(NodeId(0))
            .attributes_mut()
            .insert(key.into(), value);
        assert!(
            session(graph).is_err(),
            "unexpected admission for {op}.{key}"
        );
    }
}

#[test]
#[ignore = "requires a built MLX dylib and Metal GPU"]
fn private_projection_does_not_drop_extra_rounding() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 32]));
    let w = graph.create_named_value("w", DataType::Uint8, static_shape([2, 1, 16]));
    let s = graph.create_named_value("s", DataType::Float32, static_shape([2, 1]));
    for input in [x, w, s] {
        graph.add_input(input);
    }
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(x), Some(w), Some(s)],
        vec![y],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in [("K", 32), ("N", 2), ("bits", 4), ("block_size", 32)] {
        node.attributes
            .insert(name.into(), nxrt_ir::Attribute::Int(value));
    }
    let id = graph.insert_node(node);
    graph.add_output(y);
    let mut plain = session(graph.clone())?;
    let a = Tensor::from_f32(&[1, 32], &[1.; 32])?;
    let b = Tensor::from_raw(DataType::Uint8, vec![2, 1, 16], &[0x99; 32])?;
    let scales = Tensor::from_f32(&[2, 1], &[0.5, 0.25])?;
    assert_eq!(
        plain.run(&[("x", &a), ("w", &b), ("s", &scales)])?[0].to_vec_f32(),
        [16., 8.]
    );
    graph.node_mut(id).attributes_mut().insert(
        nxrt_optimizer::quantized_matmul::ROUND_AFFINE_WEIGHTS.into(),
        nxrt_ir::Attribute::Int(1),
    );
    let error = session(graph)
        .err()
        .context("MLX silently dropped affine rounding")?;
    ensure!(
        matches!(error.downcast_ref::<nxrt_session::SessionError>(),
            Some(nxrt_session::SessionError::Optimize(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined {provider, ..})) if provider == "mlx"),
        "unexpected rejection: {error:#}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built MLX dylib and Metal GPU"]
fn cross_attention_refreshes_v_with_fixed_k() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    // Existing decoder ingress. Standard Attention currently executes eagerly on MLX.
    graph.set_opset_import("com.microsoft", 1);
    let mut input = |name: &str, shape| {
        let id = graph.create_named_value(name, DataType::Float32, shape);
        graph.add_input(id);
        id
    };
    let q = input("q", static_shape([1, 1, 32]));
    let pk = input("past_key", static_shape([1, 1, 1, 32]));
    let pv = input("past_value", static_shape([1, 1, 1, 32]));
    let k = input("encoder_key", static_shape([1, 2, 32]));
    let v = input("encoder_value", static_shape([1, 2, 32]));
    let h = graph.create_named_value("h", DataType::Float32, static_shape([1, 1, 32]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, 32]));
    for (id, inputs, output) in [
        (
            0,
            vec![
                Some(q),
                Some(q),
                Some(q),
                None,
                None,
                None,
                Some(pk),
                Some(pv),
            ],
            h,
        ),
        (1, vec![Some(h), Some(k), Some(v)], y),
    ] {
        let mut node = Node::new(NodeId(id), "MultiHeadAttention", inputs, vec![output])
            .with_domain("com.microsoft");
        node.attributes
            .insert("num_heads".into(), nxrt_ir::Attribute::Int(1));
        graph.insert_node(node);
    }
    graph.add_output(y);
    // Export preparation preserves the original opset. Ordinary ingestion
    // lowers this graph to eager standard Attention before plugin handoff.
    let mut session = strict_session(graph, true)?;
    let query = Tensor::from_f32(&[1, 1, 32], &[0.; 32])?;
    let past = Tensor::from_f32(&[1, 1, 1, 32], &[0.; 32])?;
    let keys = Tensor::from_f32(&[1, 2, 32], &[0.; 64])?;
    // Uniform scores make the result the mean of the two live V rows.
    for value in [2., -4., -4., 6.] {
        let mut data = [0.; 64];
        data[32..].fill(value);
        let values = Tensor::from_f32(&[1, 2, 32], &data)?;
        let out = session.run(&[
            ("q", &query),
            ("past_key", &past),
            ("past_value", &past),
            ("encoder_key", &keys),
            ("encoder_value", &values),
        ])?;
        assert_eq!(out[0].to_vec_f32(), vec![value * 0.5; 32]);
    }
    Ok(())
}
