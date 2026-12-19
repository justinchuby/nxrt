use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, static_shape};
use nxrt_session::Tensor;

pub fn average_fixture(dtype: DataType) -> (Graph, Tensor, Vec<u8>) {
    let (tiny, rounded_third) = match dtype {
        DataType::Float16 => (
            half::f16::from_bits(1).to_f64(),
            half::f16::from_f64(1.0 / 3.0).to_f64(),
        ),
        DataType::Float32 => (f64::from(f32::from_bits(1)), f64::from(1.0f32 / 3.0)),
        _ => panic!("unsupported fixture dtype {dtype:?}"),
    };
    let bytes = |values: &[f64]| -> Vec<u8> {
        if dtype == DataType::Float16 {
            values
                .iter()
                .flat_map(|&x| half::f16::from_f64(x).to_le_bytes())
                .collect()
        } else {
            values
                .iter()
                .flat_map(|&x| (x as f32).to_le_bytes())
                .collect()
        }
    };
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 5);
    let x = graph.create_named_value("x", dtype, static_shape([3, 1]));
    let y = graph.create_named_value("y", dtype, static_shape([3, 2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("tree_roots", vec![0, 1, 2]),
        ("nodes_featureids", vec![0; 3]),
        ("nodes_truenodeids", vec![0, 2, 4]),
        ("nodes_falsenodeids", vec![1, 3, 4]),
        ("nodes_trueleafs", vec![1; 3]),
        ("nodes_falseleafs", vec![1; 3]),
        ("nodes_missing_value_tracks_true", vec![1, 1, 0]),
        ("leaf_targetids", vec![0, 0, 0, 1, 1]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    tree.attributes
        .insert("n_targets".into(), Attribute::Int(2));
    tree.attributes
        .insert("aggregate_function".into(), Attribute::Int(0));
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![3], vec![0; 3])),
    );
    for (name, values) in [
        ("nodes_splits", &[0.0; 3][..]),
        ("leaf_weights", &[1.0, -tiny, -1.0, 3.0, 3.0][..]),
    ] {
        tree.attributes.insert(
            name.into(),
            Attribute::Tensor(TensorData::from_raw(
                dtype,
                vec![values.len()],
                bytes(values),
            )),
        );
    }
    graph.insert_node(tree);
    let features = Tensor::from_raw(dtype, vec![3, 1], &bytes(&[-1.0, 1.0, f64::NAN])).unwrap();
    // Narrowing the vote -1/3 before the second addition incorrectly produces zero.
    let residual = rounded_third - 1.0f64 / 3.0;
    let scores = bytes(&[residual, 1.0, -0.0, 2.0, residual, 1.0]);
    (graph, features, scores)
}
