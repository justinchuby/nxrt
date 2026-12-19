use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, static_shape};
use nxrt_session::Tensor;

#[derive(Clone, Copy)]
pub enum LegacyScores {
    Average,
    Softmax,
    Logistic,
    SoftmaxZero,
    Probit,
}

impl LegacyScores {
    pub const ALL: [Self; 5] = [
        Self::Average,
        Self::Softmax,
        Self::Logistic,
        Self::SoftmaxZero,
        Self::Probit,
    ];
}

pub fn legacy_float64_tree(scores: LegacyScores) -> (Graph, Tensor, Vec<f32>) {
    let targets = match scores {
        LegacyScores::Average => 1,
        LegacyScores::Softmax | LegacyScores::Logistic | LegacyScores::Probit => 2,
        LegacyScores::SoftmaxZero => 3,
    };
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
    let (weights, base, expected) = if targets > 1 {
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
        ]);
        if matches!(scores, LegacyScores::Softmax) {
            let large = (1_u64 << 53) as f64;
            let p = 1.0 / (1.0 + 2.5f32.exp());
            tree.attributes
                .insert("post_transform".into(), Attribute::String("SOFTMAX".into()));
            (
                vec![large, large.next_up(), 0.0, 2.0, 0.0, 0.0],
                vec![0.0, 0.5],
                vec![0.5, 0.5, p, 1.0 - p, 0.5, 0.5],
            )
        } else if matches!(scores, LegacyScores::Logistic) {
            let large = (1_u64 << 25) as f64;
            tree.attributes.insert(
                "post_transform".into(),
                Attribute::String("LOGISTIC".into()),
            );
            (
                vec![large, -large, large + 31.0, -large - 28.0, 0.0, 0.0],
                vec![-large - 32.0, large + 30.0],
                vec![
                    0.0,
                    1.0,
                    1.0 - 1.0 / (1.0 + (-1.0f32).exp()),
                    1.0 / (1.0 + (-2.0f32).exp()),
                    0.0,
                    1.0,
                ],
            )
        } else if matches!(scores, LegacyScores::Probit) {
            tree.attributes
                .insert("post_transform".into(), Attribute::String("PROBIT".into()));
            (
                vec![f64::from(0.5f32.next_up()), 0.25, 0.5, 0.75, 0.0, 0.0],
                vec![],
                vec![0.0, -0.674_574_2, 0.0, 0.674_574_2, 0.0, -0.674_574_2],
            )
        } else {
            let large = f64::from(1u32 << 24);
            let p = 1.0 / (1.0 + 1.125f32.exp());
            tree.attributes.insert(
                "post_transform".into(),
                Attribute::String("SOFTMAX_ZERO".into()),
            );
            (
                vec![large, large + 1.0, 16.0, 17.125, 0.0, 0.0],
                vec![],
                vec![0.5, 0.5, 0.0, p, 1.0 - p, 0.0, 0.5, 0.5, 0.0],
            )
        }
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
        if values.is_empty() {
            continue;
        }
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
        LegacyScores::Softmax | LegacyScores::Logistic | LegacyScores::SoftmaxZero => 2,
        LegacyScores::Probit => 8,
    };
    for (got, &want) in output.to_vec_f32().into_iter().zip(expected) {
        let tolerance = if want == 0.0 || want == 1.0 {
            0
        } else {
            tolerance
        };
        assert!(
            got.to_bits().abs_diff(want.to_bits()) <= tolerance,
            "{got} != {want}"
        );
    }
}

#[derive(Clone, Copy)]
pub enum ClassifierScores {
    Binary(&'static str),
    Multiclass(&'static str),
}

impl ClassifierScores {
    pub const ALL: [Self; 7] = [
        Self::Binary("NONE"),
        Self::Binary("LOGISTIC"),
        Self::Multiclass("NONE"),
        Self::Multiclass("LOGISTIC"),
        Self::Multiclass("SOFTMAX"),
        Self::Multiclass("SOFTMAX_ZERO"),
        Self::Multiclass("PROBIT"),
    ];

    fn transform(self) -> &'static str {
        match self {
            Self::Binary(kind) | Self::Multiclass(kind) => kind,
        }
    }

    fn classes(self) -> usize {
        match self {
            Self::Binary(_) => 2,
            Self::Multiclass(_) => 3,
        }
    }
}

pub fn legacy_float64_classifier(case: ClassifierScores) -> (Graph, Tensor) {
    let classes = case.classes();
    let transform = case.transform();
    let (ids, weights, base): (Vec<i64>, &[f64], &[f64]) = match case {
        ClassifierScores::Binary("LOGISTIC") => (vec![0; 2], &[-0.25, 0.75], &[]),
        ClassifierScores::Binary(_) => (vec![0; 2], &[0.5, 0.75], &[]),
        ClassifierScores::Multiclass("PROBIT") => (
            vec![0, 1, 2, 0, 1, 2],
            &[0.25, 0.5, 0.25, 0.75, 0.25, 0.75],
            &[0.0, 0.25, 0.0],
        ),
        ClassifierScores::Multiclass(_) => (
            vec![0, 1, 2, 0, 1, 2],
            &[0.25, 0.5, 0.25, 0.5, 0.25, 0.5],
            &[0.125, 0.25, 0.125],
        ),
    };
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([3, 1]));
    let labels = graph.create_named_value("labels", DataType::Int64, static_shape([3]));
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([3, classes]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![labels, scores]);
    let mut tree = Node::new(
        NodeId(0),
        "TreeEnsembleClassifier",
        vec![Some(x)],
        vec![labels, scores],
    );
    tree.set_domain("ai.onnx.ml");
    tree.attributes
        .insert("post_transform".into(), Attribute::String(transform.into()));
    for (name, data) in [
        ("nodes_treeids", vec![0; 3]),
        ("nodes_nodeids", vec![0, 1, 2]),
        ("nodes_featureids", vec![0; 3]),
        ("nodes_truenodeids", vec![1, 0, 0]),
        ("nodes_falsenodeids", vec![2, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0]),
        ("class_treeids", vec![0; ids.len()]),
        (
            "class_nodeids",
            [vec![1; ids.len() / 2], vec![2; ids.len() / 2]].concat(),
        ),
        ("class_ids", ids),
        (
            "classlabels_int64s",
            [i64::MAX - 3, i64::MIN + 5, 19][..classes].to_vec(),
        ),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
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
    for (name, data) in [
        ("nodes_values_as_tensor", &[threshold, 0.0, 0.0][..]),
        ("class_weights_as_tensor", weights),
        ("base_values_as_tensor", base),
    ] {
        if data.is_empty() {
            continue;
        }
        tree.attributes.insert(
            name.into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float64,
                vec![data.len()],
                data.iter().flat_map(|x| x.to_le_bytes()).collect(),
            )),
        );
    }
    graph.insert_node(tree);
    let x = Tensor::from_raw(
        DataType::Float64,
        vec![3, 1],
        &[threshold, threshold.next_up(), f64::NAN]
            .map(f64::to_le_bytes)
            .concat(),
    )
    .unwrap();
    (graph, x)
}

pub fn check_classifier(case: ClassifierScores, outputs: &[Tensor]) {
    let transform = case.transform();
    assert_eq!(outputs[1].shape, [3, case.classes()]);
    let scores = outputs[1].to_vec_f32();
    if let ClassifierScores::Binary(_) = case {
        assert_eq!(
            outputs[0].to_vec_i64(),
            [i64::MAX - 3, i64::MIN + 5, i64::MAX - 3]
        );
        let [left, right] = if transform == "LOGISTIC" {
            [[0.562_176_5, 0.437_823_5], [0.320_821_3, 0.679_178_7]]
        } else {
            [[0.5, 0.5], [0.25, 0.75]]
        };
        for (got, want) in scores
            .into_iter()
            .zip([left, right, left].into_iter().flatten())
        {
            assert!(
                (got - want).abs() <= 1e-6,
                "binary {transform}: {got} != {want}"
            );
        }
        return;
    }
    assert_eq!(
        outputs[0].to_vec_i64(),
        [i64::MIN + 5, i64::MAX - 3, i64::MIN + 5]
    );
    let rows = [
        [0.375f32, 0.75, 0.375],
        [0.625, 0.5, 0.625],
        [0.375, 0.75, 0.375],
    ];
    if transform == "NONE" {
        assert_eq!(scores, rows.concat());
        return;
    }
    let expected = match transform {
        "PROBIT" => {
            let q = 0.674_574_2;
            [[-q, q, -q], [q, 0.0, q], [-q, q, -q]]
        }
        "LOGISTIC" => rows.map(|row| row.map(|x| 1.0 / (1.0 + (-x).exp()))),
        _ => rows.map(|row| {
            let max = row.into_iter().fold(f32::NEG_INFINITY, f32::max);
            let terms = row.map(|x| (x - max).exp());
            let sum: f32 = terms.into_iter().sum();
            terms.map(|term| term / sum)
        }),
    };
    for (got, want) in scores.into_iter().zip(expected.into_iter().flatten()) {
        assert!((got - want).abs() <= 1e-6, "{transform}: {got} != {want}");
    }
}
