use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, static_shape};
use nxrt_session::Tensor;

pub fn int32_lookup() -> (Graph, Tensor, Vec<u8>) {
    let bytes = |values: &[i32]| {
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let keys: Vec<_> = (-64..64).chain([16_777_217, i32::MIN, 17]).collect();
    let values: Vec<_> = (0..128)
        .map(|i| i32::MAX - i)
        .chain([-17, i32::MIN + 7, 16_777_217])
        .collect();
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 4);
    let shape = static_shape([2, 1, 3]);
    let x = graph.create_named_value("x", DataType::Int32, shape.clone());
    let y = graph.create_named_value("y", DataType::Int32, shape);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("keys_tensor", keys.as_slice()),
        ("values_tensor", values.as_slice()),
        ("default_tensor", &[-19]),
    ] {
        node.attributes.insert(
            name.into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Int32,
                vec![data.len()],
                bytes(data),
            )),
        );
    }
    graph.insert_node(node);
    let input = Tensor::from_raw(
        DataType::Int32,
        vec![2, 1, 3],
        &bytes(&[-64, 63, 17, 16_777_216, 16_777_217, i32::MIN]),
    )
    .unwrap();
    let expected = bytes(&[i32::MAX, i32::MAX - 127, 16_777_217, -19, -17, i32::MIN + 7]);
    (graph, input, expected)
}
