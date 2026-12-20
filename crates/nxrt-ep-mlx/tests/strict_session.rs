//! Load the actual plugin in Native. A partial CPU plan fails the fixture.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use anyhow::{Context, ensure};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{DataType, Dim, Graph, Node, NodeId, static_shape};
use nxrt_session::{
    InferenceSession, PluginExecutionProvider, Tensor,
    plugin_interop::{HostPluginPlacement, NativePluginSpec},
};
use std::sync::Arc;

fn session(graph: Graph) -> anyhow::Result<InferenceSession> {
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .context("set NXRT_MLX_PLUGIN_PATH to the built libnxrt_ep_mlx.dylib")?;
    let spec = NativePluginSpec::host(
        library.into(),
        None,
        "mlx",
        "mlx",
        Default::default(),
        HostPluginPlacement::Exclusive,
    )?;
    let provider = PluginExecutionProvider::new(spec, Arc::new(CpuExecutionProvider::new()?))?;
    let session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(Arc::new(provider))
        .option("optimization", "none")
        .build()?;
    let nodes = session.graph().nodes();
    ensure!(
        !nodes.is_empty() && nodes.values().all(nxrt_ep_api::abi::is_plugin_fused_node),
        "expected only MLX partitions"
    );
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
