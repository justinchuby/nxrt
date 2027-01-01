use super::*;

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_host_maps_bridge_exclusive_qnn_tensor_partitions() {
    use nxrt_ir::onnx::{TypeProto, type_proto};
    use nxrt_session::map_sequence::{MapKeys, MapValue, MapValues};
    use nxrt_session::{InferenceSession, Tensor};

    let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
    let provider = Arc::new(QnnExecutionProvider::with_shared_context(
        QnnSharedContext::new(runtime).unwrap(),
        None,
    ));
    let build = |graph| {
        InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(provider.clone())
            .build()
            .unwrap()
    };
    let check_plan = |session: &InferenceSession, map_op| {
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 2);
        assert!(nodes.values().any(|node| node.op_type == map_op));
        assert_eq!(
            nodes
                .values()
                .filter(|node| crate::compiled_qnn_backend(node) == Some(QnnBackendKind::Gpu))
                .count(),
            1
        );
    };
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = add_val(&mut graph, "x", DataType::Float32, &[2, 1]);
    let labels = add_val(&mut graph, "labels", DataType::Int64, &[2]);
    let scores = add_val(&mut graph, "scores", DataType::Float32, &[2, 2]);
    let maps = add_val(&mut graph, "maps", DataType::Undefined, &[]);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![labels, maps]);
    let mut classifier = Node::new(
        NodeId(0),
        "LinearClassifier",
        vec![Some(x)],
        vec![labels, scores],
    );
    classifier.set_domain("ai.onnx.ml");
    classifier.attributes.extend([
        ("coefficients".into(), Attribute::Floats(vec![1.0, -1.0])),
        ("intercepts".into(), Attribute::Floats(vec![0.0, 0.0])),
        ("classlabels_ints".into(), Attribute::Ints(vec![42, -7])),
    ]);
    graph.insert_node(classifier);
    let mut zip = Node::new(NodeId(0), "ZipMap", vec![Some(scores)], vec![maps]);
    zip.set_domain("ai.onnx.ml");
    zip.attributes
        .insert("classlabels_int64s".into(), Attribute::Ints(vec![42, -7]));
    graph.insert_node(zip);
    let mut classified = build(graph);
    check_plan(&classified, "ZipMap");
    let input = Tensor::from_f32(&[2, 1], &[2.0, -3.0]).unwrap();
    let output = classified.run_outputs(&[("x", &input)]).unwrap();
    assert_eq!(output[0].as_tensor().unwrap().to_vec_i64(), [42, -7]);
    let maps = output[1].as_map_sequence().unwrap();
    assert!(matches!(maps.keys(), MapKeys::Int64(keys) if keys == &[-7, 42]));
    assert_eq!(maps.values_at(0), Some([-2.0, 2.0].as_slice()));
    assert_eq!(maps.values_at(1), Some([3.0, -3.0].as_slice()));

    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    graph.set_opset_import("ai.onnx.ml", 1);
    let map = add_val(&mut graph, "map", DataType::Undefined, &[]);
    graph.value_mut(map).set_declared_type(Some(TypeProto {
        value: Some(type_proto::Value::MapType(Box::new(type_proto::Map {
            key_type: DataType::Int64.to_onnx(),
            value_type: Some(Box::new(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: DataType::Float32.to_onnx(),
                    shape: None,
                })),
                ..Default::default()
            })),
        }))),
        ..Default::default()
    }));
    let values = add_val(&mut graph, "values", DataType::Float32, &[1, 2]);
    let output = add_val(&mut graph, "output", DataType::Float32, &[1, 2]);
    graph.set_inputs(vec![map]);
    graph.set_outputs(vec![output]);
    let mut cast = Node::new(NodeId(0), "CastMap", vec![Some(map)], vec![values]);
    cast.set_domain("ai.onnx.ml");
    graph.insert_node(cast);
    add_op(&mut graph, "Relu", vec![Some(values)], vec![Some(output)]);
    let mut rectified = build(graph);
    check_plan(&rectified, "CastMap");
    let map = MapValue::from_entries(
        MapKeys::Int64(vec![42, -7]),
        MapValues::Float32(vec![5.0, -4.0].into()),
    )
    .unwrap();
    let result = rectified
        .run_outputs_with_maps(&[], &[("map", &map)])
        .unwrap();
    assert_eq!(result[0].as_tensor().unwrap().to_vec_f32(), [0.0, 5.0]);
    assert_eq!(telemetry.lock().unwrap().graphs_executed, 2);
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_svm_direct_classifier_uses_legacy_binary_threshold_before_post_transform() {
    use nxrt_session::{InferenceSession, Tensor};

    let class0 = i64::MAX - 1;
    let class1 = i64::MIN + 7;
    let x = Tensor::from_f32(&[3, 1], &[0.0, 0.25, -1.0]).unwrap();
    for (second_weight, bias, probability_attrs, winners) in [
        (0.0, 0.25, false, [class0, class1, class1]),
        (-1.0, 0.0, false, [class0, class1, class1]),
        (0.0, 0.25, true, [class0, class0, class1]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let features = add_val(&mut graph, "x", DataType::Float32, &[3, 1]);
        let labels = add_val(&mut graph, "labels", DataType::Int64, &[3]);
        let scores = add_val(&mut graph, "scores", DataType::Float32, &[3, 2]);
        graph.set_inputs(vec![features]);
        graph.set_outputs(vec![labels, scores]);
        let mut node = Node::new(
            NodeId(0),
            "SVMClassifier",
            vec![Some(features)],
            vec![labels, scores],
        );
        node.set_domain("ai.onnx.ml");
        node.attributes.extend([
            (
                "coefficients".into(),
                Attribute::Floats(vec![1.0, second_weight]),
            ),
            ("rho".into(), Attribute::Floats(vec![bias])),
            (
                "classlabels_ints".into(),
                Attribute::Ints(vec![class0, class1]),
            ),
            (
                "post_transform".into(),
                Attribute::String("LOGISTIC".into()),
            ),
        ]);
        if probability_attrs {
            node.attributes
                .insert("prob_a".into(), Attribute::Floats(vec![1.0]));
            node.attributes
                .insert("prob_b".into(), Attribute::Floats(vec![0.0]));
        }
        graph.insert_node(node);
        let mut cpu = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .build()
            .unwrap();
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut qnn = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
        let nodes = qnn.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let actual = qnn.run(&[("x", &x)]).unwrap();
        let expected = cpu.run(&[("x", &x)]).unwrap();
        assert_eq!(actual[0].shape, [3]);
        assert_eq!(actual[1].shape, [3, 2]);
        assert_eq!(actual[0].as_bytes(), winners.map(i64::to_le_bytes).concat());
        assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
        for (actual, expected) in actual[1]
            .to_vec_f32()
            .into_iter()
            .zip(expected[1].to_vec_f32())
        {
            assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
        }
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_svm_linear_support_votes_preserve_margin_precision_and_first_tie() {
    use nxrt_session::{InferenceSession, Tensor};

    let all_labels = [i64::MAX - 1, i64::MIN + 7, (1 << 60) + 1, -77];
    let huge = 2.0f32.powi(60);
    for (counts, weights, expected_labels, expected_scores) in [
        (
            vec![1, 2],
            vec![huge, -huge, 1.0],
            vec![all_labels[0], all_labels[1], all_labels[1]],
            vec![-1.0, 1.0, 1.0, -1.0, -0.0, 0.0],
        ),
        (
            vec![1, 2, 0],
            vec![16_777_216.0, 1.0, -16_777_216.0, -1.0, 2.0, 0.0],
            vec![all_labels[0], all_labels[0], all_labels[2]],
            vec![1.0, -1.0, 2.0, -1.0, 1.0, -2.0, 0.0, 0.0, 0.0],
        ),
        (
            vec![1, 2, 0, 0],
            vec![
                16_777_216.0,
                1.0,
                -16_777_216.0,
                -1.0,
                2.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            vec![all_labels[3]; 3],
            vec![
                1.0, -1.0, 0.0, 2.0, 0.0, 0.0, -1.0, 1.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0,
            ],
        ),
    ] {
        let classes = counts.len();
        let pair_count = classes * (classes - 1) / 2;
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Float32, &[3, 1]);
        let labels = add_val(&mut graph, "labels", DataType::Int64, &[3]);
        let scores = add_val(
            &mut graph,
            "scores",
            DataType::Float32,
            &[3, expected_scores.len() / 3],
        );
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![labels, scores]);
        let mut node = Node::new(
            NodeId(0),
            "SVMClassifier",
            vec![Some(x)],
            vec![labels, scores],
        );
        node.set_domain("ai.onnx.ml");
        node.attributes.extend([
            (
                "classlabels_ints".into(),
                Attribute::Ints(all_labels[..classes].to_vec()),
            ),
            ("vectors_per_class".into(), Attribute::Ints(counts)),
            ("support_vectors".into(), Attribute::Floats(vec![1.0; 3])),
            ("coefficients".into(), Attribute::Floats(weights)),
            ("rho".into(), Attribute::Floats(vec![0.0; pair_count])),
        ]);
        graph.insert_node(node);
        if classes == 2 {
            let config = QnnConfig::gpu();
            let policy = MockPolicy {
                backend_id: config.backend.expected_backend_id(),
                reject_float64_outputs: true,
                ..Default::default()
            };
            let (without_float64, _) = mock_runtime_with_policy(config, policy);
            let error = crate::lowering::lower_graph_candidates(&without_float64, &graph, None)
                .into_values()
                .next()
                .unwrap()
                .expect_err("Adreno voting must decline when validation rejects Float64 output");
            assert!(error.to_string().contains("Cast"), "{error}");
        }
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(Arc::clone(&runtime)).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let input = Tensor::from_f32(&[3, 1], &[1.0, -1.0, 0.0]).unwrap();
        let actual = session.run(&[("x", &input)]).unwrap();
        assert_eq!(actual[0].to_vec_i64(), expected_labels);
        assert_eq!(actual[1].to_vec_f32(), expected_scores);
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_svm_binary_calibration_keeps_raw_votes_and_reference_probabilities() {
    use nxrt_session::{InferenceSession, Tensor};

    let names = [i64::MAX - 3, i64::MIN + 7];
    let rows = [
        f32::NEG_INFINITY,
        -10.0,
        -0.01,
        0.0,
        0.01,
        1.0,
        f32::INFINITY,
        f32::NAN,
    ];
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = add_val(&mut graph, "x", DataType::Float32, &[rows.len(), 1]);
    let labels = add_val(&mut graph, "labels", DataType::Int64, &[rows.len()]);
    let scores = add_val(&mut graph, "scores", DataType::Float32, &[rows.len(), 2]);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![labels, scores]);
    let mut node = Node::new(
        NodeId(0),
        "SVMClassifier",
        vec![Some(x)],
        vec![labels, scores],
    );
    node.set_domain("ai.onnx.ml");
    node.attributes.extend([
        ("classlabels_ints".into(), Attribute::Ints(names.to_vec())),
        ("vectors_per_class".into(), Attribute::Ints(vec![1, 1])),
        ("support_vectors".into(), Attribute::Floats(vec![1.0, -1.0])),
        ("coefficients".into(), Attribute::Floats(vec![1.0, -1.0])),
        ("rho".into(), Attribute::Floats(vec![0.0])),
        ("prob_a".into(), Attribute::Floats(vec![1.0])),
        ("prob_b".into(), Attribute::Floats(vec![0.005])),
    ]);
    graph.insert_node(node);
    let input = Tensor::from_f32(&[rows.len(), 1], &rows).unwrap();
    let expected = InferenceSession::builder()
        .model_graph(graph.clone(), Default::default())
        .build()
        .unwrap()
        .run(&[("x", &input)])
        .unwrap();
    let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
    let mut qnn = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime).unwrap(),
            None,
        )))
        .build()
        .unwrap();
    assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(qnn.execution_provider_fallback_report().is_none());
    let nodes = qnn.graph().nodes();
    assert_eq!(nodes.len(), 1);
    assert_eq!(
        crate::compiled_qnn_backend(nodes.values().next().unwrap()),
        Some(QnnBackendKind::Gpu)
    );
    let result = qnn.run(&[("x", &input)]).unwrap();
    assert_eq!(result[0].as_bytes(), expected[0].as_bytes());
    let actual_scores = result[1].to_vec_f32();
    let expected_scores = expected[1].to_vec_f32();
    assert_eq!(actual_scores.len(), expected_scores.len());
    for (pair, (&got, &expected)) in actual_scores.iter().zip(&expected_scores).enumerate() {
        assert!(
            got.to_bits() == expected.to_bits() || (got.is_nan() && expected.is_nan()),
            "score {pair}: {got} != {expected}"
        );
    }
    assert_eq!(result[0].to_vec_i64()[5], names[0]);
    assert!(
        actual_scores[10] < actual_scores[11],
        "probability must not select the label"
    );
    assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_svm_multiclass_calibration_matches_reference_and_bounds_the_unroll() {
    use nxrt_session::{InferenceSession, Tensor};

    let all_labels = [i64::MAX - 3, i64::MIN + 7, (1 << 62) + 11, 42, -17, -55, 33];
    let rows = [-128.0, -0.5, 0.0, 0.75, 128.0, f32::NAN];
    for classes in [3, 4, 5, 6, 7] {
        let pairs = classes * (classes - 1) / 2;
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Float32, &[rows.len(), 1]);
        let y = add_val(&mut graph, "labels", DataType::Int64, &[rows.len()]);
        let z = add_val(
            &mut graph,
            "scores",
            DataType::Float32,
            &[rows.len(), classes],
        );
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y, z]);
        let mut node = Node::new(NodeId(0), "SVMClassifier", vec![Some(x)], vec![y, z]);
        node.set_domain("ai.onnx.ml");
        let mut counts = vec![1; classes];
        counts[1] = 0;
        let coefficient = |i| ((i % 7) as f32 - 3.0) * 0.25;
        node.attributes.extend([
            (
                "classlabels_ints".into(),
                Attribute::Ints(all_labels[..classes].to_vec()),
            ),
            ("vectors_per_class".into(), Attribute::Ints(counts)),
            (
                "support_vectors".into(),
                Attribute::Floats([-2.0, 1.0, 0.5, -1.0, -4.0, 1.25][..classes - 1].to_vec()),
            ),
            (
                "coefficients".into(),
                Attribute::Floats((0..(classes - 1).pow(2)).map(coefficient).collect()),
            ),
            (
                "rho".into(),
                Attribute::Floats((0..pairs).map(|i| (i as f32 - 1.0) * 0.125).collect()),
            ),
            (
                "prob_a".into(),
                Attribute::Floats((0..pairs).map(|i| [-1.0, 0.5, 0.0][i % 3]).collect()),
            ),
            (
                "prob_b".into(),
                Attribute::Floats((0..pairs).map(|i| i as f32 * -0.125).collect()),
            ),
        ]);
        graph.insert_node(node);
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        if classes == 7 {
            let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
                .into_values()
                .next()
                .unwrap()
                .expect_err("coupling beyond the graph budget must be declined before compilation");
            assert!(
                error.to_string().contains("unrolled graph budget"),
                "{error}"
            );
            continue;
        }
        let input = Tensor::from_f32(&[rows.len(), 1], &rows).unwrap();
        let expected = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .build()
            .unwrap()
            .run(&[("x", &input)])
            .unwrap();
        let mut qnn = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(qnn.execution_provider_fallback_report().is_none());
        let nodes = qnn.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let actual = qnn.run(&[("x", &input)]).unwrap();
        assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
        assert_eq!(actual[1].shape, expected[1].shape);
        for (index, (got, want)) in actual[1]
            .to_vec_f32()
            .into_iter()
            .zip(expected[1].to_vec_f32())
            .enumerate()
        {
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "{classes} classes, probability {index}: {got} != {want}"
            );
        }
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_svm_nonlinear_support_responses_match_the_cpu_reference() {
    use nxrt_session::{InferenceSession, Tensor};

    let labels = [i64::MAX - 1, i64::MIN + 7];
    let integers = |values: [i32; 3]| {
        Tensor::from_raw(
            DataType::Int32,
            vec![3, 1],
            &values.map(i32::to_le_bytes).concat(),
        )
        .unwrap()
    };
    for (kind, input, vectors, parameters, rho) in [
        (
            "RBF",
            integers([16_777_217, 16_777_218, 16_777_215]),
            vec![16_777_216.0, 16_777_216.0],
            vec![0.5, 0.0, 0.0],
            -0.75,
        ),
        (
            "RBF",
            Tensor::from_raw(
                DataType::Float64,
                vec![3, 1],
                &[16_777_217.0f64, 16_777_218.0, 16_777_215.0]
                    .map(f64::to_le_bytes)
                    .concat(),
            )
            .unwrap(),
            vec![16_777_216.0, 16_777_216.0],
            vec![0.5, 0.0, 0.0],
            -0.75,
        ),
        (
            "RBF",
            Tensor::from_f32(&[3, 1], &[0.0, 1.0, 2.0]).unwrap(),
            vec![0.0, 1.0],
            vec![0.5, 0.0, 0.0],
            -0.75,
        ),
        (
            "POLY",
            integers([0, 1, 2]),
            vec![1.0, -1.0],
            vec![0.5, 0.25, 3.0],
            -0.5,
        ),
        (
            "SIGMOID",
            Tensor::from_f32(&[3, 1], &[-2.5, 0.0, 3.0]).unwrap(),
            vec![1.0, 2.0],
            vec![0.25, 0.5, 0.0],
            -0.25,
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", input.dtype, &[3, 1]);
        let y = add_val(&mut graph, "labels", DataType::Int64, &[3]);
        let z = add_val(&mut graph, "scores", DataType::Float32, &[3, 2]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y, z]);
        let mut node = Node::new(NodeId(0), "SVMClassifier", vec![Some(x)], vec![y, z]);
        node.set_domain("ai.onnx.ml");
        node.attributes.extend([
            ("classlabels_ints".into(), Attribute::Ints(labels.to_vec())),
            ("support_vectors".into(), Attribute::Floats(vectors)),
            ("vectors_per_class".into(), Attribute::Ints(vec![1, 1])),
            ("coefficients".into(), Attribute::Floats(vec![1.0, 0.0])),
            ("rho".into(), Attribute::Floats(vec![rho])),
            ("kernel_type".into(), Attribute::String(kind.into())),
            ("kernel_params".into(), Attribute::Floats(parameters)),
        ]);
        graph.insert_node(node);
        let expected = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .build()
            .unwrap()
            .run(&[("x", &input)])
            .unwrap();
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        assert!(session.execution_provider_fallback_report().is_none());
        let actual = session.run(&[("x", &input)]).unwrap();
        if kind == "RBF" && input.dtype == DataType::Float64 {
            assert_eq!(actual[0].to_vec_i64(), [labels[0], labels[1], labels[1]]);
        }
        assert_eq!(actual[0].as_bytes(), expected[0].as_bytes(), "{kind}");
        assert_eq!(actual[1].as_bytes(), expected[1].as_bytes(), "{kind}");
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}
