use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, static_shape};
use nxrt_session::Tensor;

pub fn fixtures() -> [(Graph, Tensor, Vec<u8>); 2] {
    [empty_labels(), constant_forest()]
}

fn empty_labels() -> (Graph, Tensor, Vec<u8>) {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 4);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([2, 1, 3]));
    let y = graph.create_named_value("y", DataType::Float64, static_shape([2, 1, 3]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let fallback = 0x7ff8_0000_0000_1234u64.to_le_bytes();
    let mut label = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
    label.set_domain("ai.onnx.ml");
    for (name, len, bytes) in [
        ("keys_tensor", 0, vec![]),
        ("values_tensor", 0, vec![]),
        ("default_tensor", 1, fallback.to_vec()),
    ] {
        label.attributes.insert(
            name.into(),
            Attribute::Tensor(TensorData::from_raw(DataType::Float64, vec![len], bytes)),
        );
    }
    graph.insert_node(label);
    let input = Tensor::from_raw(
        DataType::Float64,
        vec![2, 1, 3],
        &[
            -0.0,
            f64::MIN_POSITIVE,
            f64::NEG_INFINITY,
            f64::NAN,
            1.0,
            f64::INFINITY,
        ]
        .map(f64::to_le_bytes)
        .concat(),
    )
    .unwrap();
    (graph, input, fallback.repeat(6))
}

fn constant_forest() -> (Graph, Tensor, Vec<u8>) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut tree = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    tree.attributes
        .insert("n_targets".into(), Attribute::Int(2));
    for (name, data) in [
        ("nodes_treeids", vec![0, 1]),
        ("nodes_nodeids", vec![0; 2]),
        ("nodes_featureids", vec![0; 2]),
        ("nodes_truenodeids", vec![0; 2]),
        ("nodes_falsenodeids", vec![0; 2]),
        ("target_treeids", vec![0, 0, 1, 1]),
        ("target_nodeids", vec![0; 4]),
        ("target_ids", vec![0, 1, 0, 1]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    tree.attributes.extend([
        (
            "nodes_modes".into(),
            Attribute::Strings(vec![b"LEAF".to_vec(); 2]),
        ),
        ("nodes_values".into(), Attribute::Floats(vec![0.0; 2])),
        (
            "target_weights".into(),
            Attribute::Floats(vec![1.25, -3.75, 0.75, 2.75]),
        ),
    ]);
    graph.insert_node(tree);
    let input =
        Tensor::from_f32(&[3, 2], &[0.0, f32::NAN, f32::INFINITY, -20.0, 0.5, -3.0]).unwrap();
    let expected = [2.0f32, -1.0].map(f32::to_le_bytes).concat().repeat(3);
    (graph, input, expected)
}
