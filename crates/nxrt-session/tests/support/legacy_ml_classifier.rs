use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, static_shape};
use nxrt_session::{InferenceSession, Tensor};

pub fn check_converted_classifier(
    mut build: impl FnMut(Graph) -> Result<InferenceSession, Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([3, 1]));
    let labels = graph.create_named_value("labels", DataType::Int64, static_shape([3]));
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([3, 3]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![labels, scores]);
    let mut tree = Node::new(
        NodeId(0),
        "TreeEnsembleClassifier",
        vec![Some(x)],
        vec![labels, scores],
    );
    tree.set_domain("ai.onnx.ml");
    let classes = [i64::MAX - 3, i64::MIN + 5, 19];
    for (key, values) in [
        ("nodes_treeids", vec![0; 3]),
        ("nodes_nodeids", vec![0, 1, 2]),
        ("nodes_featureids", vec![0; 3]),
        ("nodes_truenodeids", vec![1, 0, 0]),
        ("nodes_falsenodeids", vec![2, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0]),
        ("class_treeids", vec![0; 6]),
        ("class_nodeids", vec![1, 1, 1, 2, 2, 2]),
        ("class_ids", vec![0, 1, 2, 0, 1, 2]),
        ("classlabels_int64s", classes.to_vec()),
    ] {
        tree.attributes.insert(key.into(), Attribute::Ints(values));
    }
    let threshold = 1.0f64.next_up();
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Strings(
            ["BRANCH_LEQ", "LEAF", "LEAF"]
                .map(|s| s.as_bytes().to_vec())
                .into(),
        ),
    );
    for (attribute, values) in [
        ("nodes_values_as_tensor", &[threshold, 0.0, 0.0][..]),
        (
            "class_weights_as_tensor",
            &[0.25, 0.5, 0.25, 0.5, 0.25, 0.5][..],
        ),
    ] {
        tree.attributes.insert(
            attribute.into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float64,
                vec![values.len()],
                values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            )),
        );
    }
    let tree = graph.insert_node(tree);
    let x = Tensor::from_raw(
        DataType::Float64,
        vec![3, 1],
        &[threshold, threshold.next_up(), f64::NAN]
            .map(f64::to_le_bytes)
            .concat(),
    )?;
    let logits = [[0.25f32, 0.5, 0.25], [0.5, 0.25, 0.5], [0.25, 0.5, 0.25]];
    for kind in ["NONE", "LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT"] {
        let mut graph = graph.clone();
        graph
            .node_mut(tree)
            .attributes_mut()
            .insert("post_transform".into(), Attribute::String(kind.into()));
        let mut session = build(graph)?;
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        let result = session.run(&[("x", &x)])?;
        assert_eq!(result[0].to_vec_i64(), [classes[1], classes[0], classes[1]]);
        assert_eq!(result[1].shape, [3, 3]);
        let scores = result[1].to_vec_f32();
        if kind == "NONE" {
            assert_eq!(scores, logits.concat());
        } else {
            let expected = match kind {
                "PROBIT" => {
                    let q = -0.674_574_2;
                    [[q, 0.0, q], [0.0, q, 0.0], [q, 0.0, q]]
                }
                "LOGISTIC" => logits.map(|row| row.map(|value| 1.0 / (1.0 + (-value).exp()))),
                _ => logits.map(|row| {
                    let max = row.into_iter().fold(f32::NEG_INFINITY, f32::max);
                    let terms = row.map(|value| (value - max).exp());
                    let sum: f32 = terms.into_iter().sum();
                    terms.map(|value| value / sum)
                }),
            };
            for (got, want) in scores.into_iter().zip(expected.into_iter().flatten()) {
                assert!((got - want).abs() <= 1e-6, "{kind}: {got} != {want}");
            }
        }
    }
    graph.value_mut(scores).set_shape(static_shape([3, 2]));
    let classes = [classes[0], classes[1]];
    for (transform, weights, rows) in [
        ("NONE", [0.5f64, 0.75], [[0.5f32, 0.5], [0.25, 0.75]]),
        (
            "LOGISTIC",
            [-0.25, 0.75],
            [[0.562_176_5, 0.437_823_5], [0.320_821_3, 0.679_178_7]],
        ),
    ] {
        let mut graph = graph.clone();
        graph.node_mut(tree).attributes_mut().extend([
            ("class_treeids".into(), Attribute::Ints(vec![0; 2])),
            ("class_nodeids".into(), Attribute::Ints(vec![1, 2])),
            ("class_ids".into(), Attribute::Ints(vec![0; 2])),
            (
                "classlabels_int64s".into(),
                Attribute::Ints(classes.to_vec()),
            ),
            (
                "class_weights_as_tensor".into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float64,
                    vec![2],
                    weights.map(f64::to_le_bytes).concat(),
                )),
            ),
            ("post_transform".into(), Attribute::String(transform.into())),
        ]);
        let mut session = build(graph)?;
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        let result = session.run(&[("x", &x)])?;
        assert_eq!(result[0].to_vec_i64(), [classes[0], classes[1], classes[0]]);
        assert_eq!(result[1].shape, [3, 2]);
        let expected = [rows[0], rows[1], rows[0]].into_iter().flatten();
        for (got, want) in result[1].to_vec_f32().into_iter().zip(expected) {
            assert!(
                (got - want).abs() <= 1e-6,
                "binary {transform}: {got} != {want}"
            );
        }
    }
    Ok(())
}
