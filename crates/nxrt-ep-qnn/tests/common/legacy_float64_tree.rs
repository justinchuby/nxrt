use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, static_shape};
use nxrt_session::Tensor;

pub fn legacy_float64_tree() -> (Graph, Tensor) {
    let threshold = 1.0f64.next_up();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 1]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut tree = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0, 0, 0, 1]),
        ("nodes_nodeids", vec![0, 1, 2, 0]),
        ("nodes_featureids", vec![0, 0, 0, 0]),
        ("nodes_truenodeids", vec![1, 0, 0, 0]),
        ("nodes_falsenodeids", vec![2, 0, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0, 0]),
        ("target_treeids", vec![0, 0, 1]),
        ("target_nodeids", vec![1, 2, 0]),
        ("target_ids", vec![0, 0, 0]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    for (name, values) in [
        ("nodes_values_as_tensor", &[threshold, 0.0, 0.0, 0.0][..]),
        ("target_weights_as_tensor", &[16_777_217.5, 3.0, 4.0][..]),
        ("base_values_as_tensor", &[0.25][..]),
    ] {
        tree.attributes.insert(
            name.into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float64,
                vec![values.len()],
                values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            )),
        );
    }
    tree.attributes.extend([
        ("n_targets".into(), Attribute::Int(1)),
        (
            "aggregate_function".into(),
            Attribute::String("AVERAGE".into()),
        ),
        (
            "nodes_modes".into(),
            Attribute::Strings(
                ["BRANCH_LEQ", "LEAF", "LEAF", "LEAF"]
                    .map(|s| s.as_bytes().to_vec())
                    .into(),
            ),
        ),
    ]);
    graph.insert_node(tree);
    let input = Tensor::from_raw(
        DataType::Float64,
        vec![3, 1],
        &[threshold, threshold.next_up(), f64::NAN]
            .map(f64::to_le_bytes)
            .concat(),
    )
    .unwrap();
    (graph, input)
}

pub const EXPECTED_SCORES: [f32; 3] = [8_388_611.0, 3.75, 8_388_611.0];
