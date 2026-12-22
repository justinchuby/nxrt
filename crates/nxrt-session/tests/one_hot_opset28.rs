use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
#[path = "support/cpu_claim.rs"]
mod cpu_claim;

use nxrt_session::{InferenceSession, Tensor};

fn one_hot_graph(opset: u64, dtype: DataType) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), opset);
    let indices = graph.create_named_value("indices", DataType::Int64, static_shape([2, 3]));
    let depth = graph.create_named_value("depth", DataType::Int64, static_shape([]));
    let values = graph.create_named_value("values", dtype, static_shape([2]));
    let output = graph.create_named_value("output", dtype, static_shape([2, 3, 3]));
    for input in [indices, depth, values] {
        graph.add_input(input);
    }
    let mut node = Node::new(
        NodeId(0),
        "OneHot",
        vec![Some(indices), Some(depth), Some(values)],
        vec![output],
    );
    node.attributes.insert("axis".into(), Attribute::Int(-2));
    graph.insert_node(node);
    graph.add_output(output);
    graph
}

fn run_cpu(opset: u64, values: &Tensor) -> Tensor {
    let mut session = InferenceSession::from_graph(one_hot_graph(opset, values.dtype)).unwrap();
    let indices = Tensor::from_i64(&[2, 3], &[-3, -1, 3, -4, 1, 0]).unwrap();
    let depth = Tensor::from_i64(&[], &[3]).unwrap();
    session
        .run(&[("indices", &indices), ("depth", &depth), ("values", values)])
        .unwrap()
        .pop()
        .unwrap()
}

#[test]
fn one_hot_opset28_cpu_bf16_exact_reference() {
    // Signed zero and a NaN payload must be copied unchanged.
    const OFF: u16 = 0x8000;
    const ON: u16 = 0x7fc5;
    let bytes = [OFF, ON].map(u16::to_ne_bytes).concat();
    let values = Tensor::from_raw(DataType::BFloat16, vec![2], &bytes).unwrap();
    for opset in [11, 27, 28] {
        let output = run_cpu(opset, &values);
        let expected = [
            ON, OFF, OFF, OFF, OFF, OFF, OFF, ON, OFF, // first indices row
            OFF, OFF, ON, OFF, ON, OFF, OFF, OFF, OFF, // second indices row
        ];
        assert_eq!(output.dtype, DataType::BFloat16);
        assert_eq!(output.shape, [2, 3, 3]);
        assert_eq!(output.as_bytes(), expected.map(u16::to_ne_bytes).concat());
    }
}

#[test]
fn one_hot_cpu_declines_bf16_before_opset28() {
    for opset in [9, 11, 27] {
        let error = cpu_claim::first_decline(&one_hot_graph(opset, DataType::BFloat16))
            .expect("legacy OneHot must decline BF16");
        assert!(error.contains("OneHot"), "{error}");
        assert!(error.contains("'values'"), "{error}");
        assert!(error.contains("BFloat16"), "{error}");
        assert!(error.contains("OneHot-28"), "{error}");
    }
}

#[test]
fn one_hot_cpu_opset9_has_no_upgrade_and_opset11_wraps_negative_indices() {
    // Negative indices changed meaning at opset 11 and no adapter preserves
    // the old reading, so the provider's required conversion refuses it.
    let error = InferenceSession::from_graph(one_hot_graph(9, DataType::Float32))
        .err()
        .expect("OneHot-9 cannot be converted without changing its meaning")
        .to_string();
    assert!(error.contains("cpu_ep"), "{error}");
    assert!(
        error.contains("OneHot changed semantics at opset 11"),
        "{error}"
    );

    let values = Tensor::from_f32(&[2], &[0.0, 1.0]).unwrap();
    let first_row = [1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let second_row = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let bytes = [first_row, second_row]
        .concat()
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    assert_eq!(run_cpu(11, &values).as_bytes(), bytes);
}
