use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, static_shape};
use nxrt_session::Tensor;

#[derive(Clone, Copy)]
pub enum LegacyScores {
    Average,
    Softmax,
}

pub fn legacy_float64_tree(scores: LegacyScores) -> (Graph, Tensor, Vec<f32>) {
    let softmax = matches!(scores, LegacyScores::Softmax);
    let targets = if softmax { 2 } else { 1 };
    let threshold = 1.0f64.next_up();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, targets]));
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
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    let (weights, base, expected) = if softmax {
        let large = (1_u64 << 53) as f64;
        let p = 1.0 / (1.0 + 2.5f32.exp());
        tree.attributes.extend([
            (
                "target_treeids".into(),
                Attribute::Ints(vec![0, 0, 0, 0, 1, 1]),
            ),
            (
                "target_nodeids".into(),
                Attribute::Ints(vec![1, 1, 2, 2, 0, 0]),
            ),
            ("target_ids".into(), Attribute::Ints(vec![0, 1, 0, 1, 0, 1])),
            ("post_transform".into(), Attribute::String("SOFTMAX".into())),
        ]);
        (
            vec![large, large.next_up(), 0.0, 2.0, 0.0, 0.0],
            vec![0.0, 0.5],
            vec![0.5, 0.5, p, 1.0 - p, 0.5, 0.5],
        )
    } else {
        tree.attributes.extend([
            ("target_treeids".into(), Attribute::Ints(vec![0, 0, 1])),
            ("target_nodeids".into(), Attribute::Ints(vec![1, 2, 0])),
            ("target_ids".into(), Attribute::Ints(vec![0, 0, 0])),
            (
                "aggregate_function".into(),
                Attribute::String("AVERAGE".into()),
            ),
        ]);
        (
            vec![16_777_217.5, 3.0, 4.0],
            vec![0.25],
            vec![8_388_611.0, 3.75, 8_388_611.0],
        )
    };
    for (name, values) in [
        ("nodes_values_as_tensor", &[threshold, 0.0, 0.0, 0.0][..]),
        ("target_weights_as_tensor", &weights),
        ("base_values_as_tensor", &base),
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
        ("n_targets".into(), Attribute::Int(targets as i64)),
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
    (graph, input, expected)
}

pub fn check_scores(scores: LegacyScores, output: &Tensor, expected: &[f32]) {
    assert_eq!(output.dtype, DataType::Float32);
    assert_eq!(output.shape, [3, expected.len() / 3]);
    let tolerance = match scores {
        LegacyScores::Average => 0,
        LegacyScores::Softmax => 2,
    };
    for (got, &want) in output.to_vec_f32().into_iter().zip(expected) {
        assert!(
            got.to_bits().abs_diff(want.to_bits()) <= tolerance,
            "{got} != {want}"
        );
    }
}
