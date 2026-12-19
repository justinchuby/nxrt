use half::f16;
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, static_shape};
use nxrt_session::{InferenceSession, Tensor};

pub fn check_half_tree(
    mut build: impl FnMut(Graph) -> Result<InferenceSession, Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = |values: &[f16]| {
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 5);
    let x = graph.create_named_value("x", DataType::Float16, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float16, static_shape([3, 2]));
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
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![3], vec![0; 3])),
    );
    tree.attributes.insert(
        "nodes_splits".into(),
        Attribute::Tensor(TensorData::from_raw(
            DataType::Float16,
            vec![3],
            bytes(&[f16::ZERO; 3]),
        )),
    );
    let tree = graph.insert_node(tree);
    let input = Tensor::from_raw(
        DataType::Float16,
        vec![3, 1],
        &bytes(&[f16::NEG_ONE, f16::ONE, f16::NAN]),
    )?;
    let residual = f16::from_f64(f16::from_f64(1.0 / 3.0).to_f64() - 1.0 / 3.0);
    let average = [
        residual,
        f16::ONE,
        f16::NEG_ZERO,
        f16::from_f32(2.0),
        residual,
        f16::ONE,
    ];
    let softmax = [
        0.554_687_5f32,
        0.445_556_64,
        0.554_687_5,
        0.445_556_64,
        0.554_687_5,
        0.445_556_64,
    ]
    .map(f16::from_f32);
    for (aggregate, transform, votes, expected) in [
        (
            0,
            0,
            [1.0, -f16::from_bits(1).to_f32(), -1.0, 3.0, 3.0],
            average,
        ),
        // A half-rounded exponential would lower the first probability by one ulp.
        (1, 1, [1.0, 0.0, -1.0, 0.0, -0.21875], softmax),
        (1, 3, [0.0; 5], [f16::NAN; 6]),
    ] {
        let mut graph = graph.clone();
        graph.node_mut(tree).attributes_mut().extend([
            ("aggregate_function".into(), Attribute::Int(aggregate)),
            ("post_transform".into(), Attribute::Int(transform)),
            (
                "leaf_weights".into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float16,
                    vec![5],
                    bytes(&votes.map(f16::from_f32)),
                )),
            ),
        ]);
        let mut session = build(graph)?;
        assert!(session.execution_provider_fallback_report().is_none());
        let outputs = session.run(&[("x", &input)])?;
        assert_eq!(outputs[0].dtype, DataType::Float16);
        assert_eq!(outputs[0].shape, [3, 2]);
        for (pair, want) in outputs[0].as_bytes().chunks_exact(2).zip(expected) {
            let got = f16::from_le_bytes(pair.try_into().unwrap());
            assert!(
                got.to_bits() == want.to_bits() || (want.is_nan() && got.is_nan()),
                "aggregate={aggregate}, transform={transform}: {got} != {want}"
            );
        }
    }
    Ok(())
}
