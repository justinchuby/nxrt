use super::*;

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_constant_results_stay_in_the_qnn_partition() {
    use nxrt_session::InferenceSession;

    for (graph, input, expected) in super::super::constant_ml::fixtures() {
        let shape = nxrt_ir::as_static_shape(graph.value(graph.outputs()[0]).shape()).unwrap();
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
        assert!(session.execution_provider_fallback_report().is_none());
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].shape, shape);
        assert_eq!(output[0].as_bytes(), expected);
        let observed = telemetry.lock().unwrap();
        assert_eq!(
            observed.ops_added.iter().filter(|op| *op == "Tile").count(),
            1
        );
        assert_eq!(observed.graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_tree_regressor_converts_and_runs_without_fp32_narrowing_on_qnn_gpu() {
    use nxrt_session::{InferenceSession, Tensor};

    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = add_val(&mut graph, "x", DataType::Float32, &[3, 2]);
    let y = add_val(&mut graph, "y", DataType::Float32, &[3, 2]);
    graph.add_input(x);
    graph.add_output(y);
    let mut tree = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0, 0, 0, 1]),
        ("nodes_nodeids", vec![0, 3, 4, 0]),
        ("nodes_featureids", vec![1, 0, 0, 0]),
        ("nodes_truenodeids", vec![3, 0, 0, 0]),
        ("nodes_falsenodeids", vec![4, 0, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0, 0]),
        ("target_treeids", vec![0, 0, 1]),
        ("target_nodeids", vec![3, 4, 0]),
        ("target_ids", vec![0, 1, 1]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    tree.attributes
        .insert("n_targets".into(), Attribute::Int(2));
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Strings(
            ["BRANCH_LEQ", "LEAF", "LEAF", "LEAF"]
                .map(|s| s.as_bytes().to_vec())
                .into(),
        ),
    );
    tree.attributes.insert(
        "nodes_values".into(),
        Attribute::Floats(vec![0.5, 0.0, 0.0, 0.0]),
    );
    tree.attributes.insert(
        "target_weights".into(),
        Attribute::Floats(vec![-2.0, 4.0, 1.0]),
    );
    let id = graph.insert_node(tree);
    let next = f32::from_bits(0.5f32.to_bits() + 1);
    let input = Tensor::from_f32(&[3, 2], &[9.0, 0.5, -9.0, next, 0.0, f32::NAN]).unwrap();
    for (config, accepted, softmax) in [
        (QnnConfig::gpu(), true, false),
        (QnnConfig::gpu(), true, true),
        (
            QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
            false,
            true,
        ),
        (QnnConfig::htp(), false, true),
    ] {
        let (runtime, telemetry) = mock_runtime(config, false, false, false);
        let provider = QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime).unwrap(),
            None,
        );
        let mut graph = graph.clone();
        if softmax {
            graph.node_mut(id).attributes_mut().insert(
                "post_transform".into(),
                Attribute::String(b"SOFTMAX".to_vec()),
            );
        }
        let session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(provider))
            .build();
        if !accepted {
            let error = session
                .err()
                .expect("tree precision downgrade must be declined");
            assert!(
                error.to_string().contains("TreeEnsembleRegressor"),
                "{error}"
            );
            continue;
        }
        let mut session = session.unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let partition = session.graph().nodes().values().next().unwrap();
        assert_eq!(
            crate::compiled_qnn_backend(partition),
            Some(QnnBackendKind::Gpu)
        );
        let result = session.run(&[("x", &input)]).unwrap();
        let scores = result[0].to_vec_f32();
        if softmax {
            assert_eq!(scores.len(), 6);
            for (row, gap) in scores.chunks_exact(2).zip([3.0f32, 5.0, 3.0]) {
                let lhs = 1.0 / (1.0 + gap.exp());
                assert!((row[0] - lhs).abs() <= 1.0e-6);
                assert!((row[0] + row[1] - 1.0).abs() <= 1.0e-6);
            }
        } else {
            assert_eq!(scores, [-2.0, 1.0, 0.0, 5.0, -2.0, 1.0]);
        }
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_legacy_float64_tree_average_and_score_transforms_stay_in_qnn() {
    use super::super::legacy_float64_tree::{LegacyScores, check_scores, legacy_float64_tree};
    use nxrt_session::InferenceSession;

    for scores in LegacyScores::ALL {
        let (graph, input, expected) = legacy_float64_tree(scores);
        for config in [
            QnnConfig::htp(),
            QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
            QnnConfig::gpu(),
        ] {
            let wide = config.backend == QnnBackendKind::Gpu
                && config.gpu.precision == GpuPrecision::UserProvided;
            let (runtime, telemetry) = mock_runtime(config, false, false, false);
            let session = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build();
            if !wide {
                let error = session.err().expect("explicit wide precision is required");
                assert!(
                    error.to_string().contains("TreeEnsembleRegressor"),
                    "{error}"
                );
                continue;
            }
            let mut session = session.unwrap();
            assert_eq!(session.graph().opset_import(""), Some(29));
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(session.execution_provider_fallback_report().is_none());
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let output = session.run(&[("x", &input)]).unwrap();
            check_scores(scores, &output[0], &expected);
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_legacy_float64_classifier_stays_in_qnn_with_exact_labels() {
    use super::super::legacy_float64_tree::{
        ClassifierScores, check_classifier, legacy_float64_classifier,
    };
    use nxrt_session::InferenceSession;

    for case in ClassifierScores::ALL {
        let (graph, input) = legacy_float64_classifier(case);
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
        assert!(session.execution_provider_fallback_report().is_none());
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        check_classifier(case, &session.run(&[("x", &input)]).unwrap());
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_float64_tree_score_transforms_match_cpu_without_narrowing() {
    use nxrt_session::{InferenceSession, Tensor};

    let cutoff = nxrt_ep_ops::score_transform::SOFTMAX_ZERO_EPSILON;
    let high = (1_i64 << 53) as f64;
    for (transform, weights) in [
        (1, [high, f64::INFINITY, high.next_up(), 1.0]),
        (2, [-120.0, f64::NEG_INFINITY, 0.5, 120.0]),
        (3, [cutoff.next_up(), 0.0, cutoff, -cutoff]),
        (4, [0.5f64.next_down(), 0.0, 1.0e-80, 1.0f64.next_down()]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 5);
        let x = add_val(&mut graph, "x", DataType::Float64, &[2, 1]);
        let y = add_val(&mut graph, "y", DataType::Float64, &[2, 2]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
        tree.set_domain("ai.onnx.ml");
        for (name, data) in [
            ("tree_roots", vec![0, 1]),
            ("nodes_featureids", vec![0, 0]),
            ("nodes_truenodeids", vec![0, 2]),
            ("nodes_falsenodeids", vec![1, 3]),
            ("nodes_trueleafs", vec![1, 1]),
            ("nodes_falseleafs", vec![1, 1]),
            ("leaf_targetids", vec![0, 0, 1, 1]),
        ] {
            tree.attributes.insert(name.into(), Attribute::Ints(data));
        }
        tree.attributes.extend([
            ("n_targets".into(), Attribute::Int(2)),
            ("post_transform".into(), Attribute::Int(transform)),
            (
                "nodes_modes".into(),
                Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![2], vec![0; 2])),
            ),
        ]);
        for (name, data) in [
            ("nodes_splits", &[0.0f64; 2][..]),
            ("leaf_weights", weights.as_slice()),
        ] {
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
        let input = Tensor::from_raw(
            DataType::Float64,
            vec![2, 1],
            &[-1.0f64, 1.0].map(f64::to_le_bytes).concat(),
        )
        .unwrap();
        let cpu = InferenceSession::builder()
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
        let partition = session.graph().nodes().values().next().unwrap();
        assert_eq!(
            crate::compiled_qnn_backend(partition),
            Some(QnnBackendKind::Gpu)
        );
        assert!(session.execution_provider_fallback_report().is_none());
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].dtype, DataType::Float64);
        assert_eq!(output[0].shape, [2, 2]);
        for (got, want) in output[0]
            .as_bytes()
            .chunks_exact(8)
            .zip(cpu[0].as_bytes().chunks_exact(8))
        {
            let got = f64::from_le_bytes(got.try_into().unwrap());
            let want = f64::from_le_bytes(want.try_into().unwrap());
            assert!(
                got.to_bits() == want.to_bits()
                    || (got.is_nan() && want.is_nan())
                    || (want.is_finite()
                        && want != 0.0
                        && (got - want).abs() <= 2e-14 * want.abs()),
                "Float64 tree transform {transform}: {got} != {want}"
            );
        }
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_tree_probit_keeps_small_quantiles_and_probability_edges_on_qnn() {
    use nxrt_session::{InferenceSession, Tensor};

    for (dtype, config) in [
        (DataType::Float32, QnnConfig::gpu()),
        (DataType::Float16, QnnConfig::htp()),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 5);
        let x = add_val(&mut graph, "x", dtype, &[2, 1]);
        let y = add_val(&mut graph, "y", dtype, &[2, 3]);
        graph.add_input(x);
        graph.add_output(y);
        let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
        tree.set_domain("ai.onnx.ml");
        tree.attributes
            .insert("n_targets".into(), Attribute::Int(3));
        tree.attributes
            .insert("post_transform".into(), Attribute::Int(4));
        for (name, data) in [
            ("tree_roots", vec![0, 1, 2]),
            ("nodes_featureids", vec![0; 3]),
            ("nodes_truenodeids", vec![0, 2, 4]),
            ("nodes_falsenodeids", vec![1, 3, 5]),
            ("nodes_trueleafs", vec![1; 3]),
            ("nodes_falseleafs", vec![1; 3]),
            ("leaf_targetids", vec![0, 0, 1, 1, 2, 2]),
        ] {
            tree.attributes.insert(name.into(), Attribute::Ints(data));
        }
        tree.attributes.insert(
            "nodes_modes".into(),
            Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![3], vec![0; 3])),
        );
        let bytes = |data: &[f32]| {
            if dtype == DataType::Float16 {
                data.iter()
                    .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                    .collect::<Vec<_>>()
            } else {
                data.iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            }
        };
        let near_center = half::f16::from_bits(half::f16::from_f32(0.5).to_bits() + 1).to_f32();
        let tail = half::f16::from_bits(2).to_f32();
        for (name, data) in [
            ("nodes_splits", &[0.0f32; 3][..]),
            (
                "leaf_weights",
                &[near_center, tail, 0.0, 1.0, -0.5, 0.25][..],
            ),
        ] {
            tree.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(dtype, vec![data.len()], bytes(data))),
            );
        }
        graph.insert_node(tree);
        let backend = config.backend;
        let (runtime, telemetry) = mock_runtime(config, false, false, false);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        let partition = session.graph().nodes().values().next().unwrap();
        assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
        let input = Tensor::from_raw(dtype, vec![2, 1], &bytes(&[-1.0, 1.0])).unwrap();
        let output = session.run(&[("x", &input)]).unwrap();
        let scores: Vec<_> = if dtype == DataType::Float16 {
            output[0]
                .as_bytes()
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                .collect()
        } else {
            output[0].to_vec_f32()
        };
        assert_eq!(scores.len(), 6);
        let reference = |x| nxrt_ep_ops::score_transform::probit(f64::from(x)) as f32;
        assert!(
            (scores[0] - reference(near_center)).abs() <= 1e-5,
            "{dtype:?}: {scores:?}"
        );
        assert_eq!(scores[1], f32::NEG_INFINITY);
        assert!(scores[2].is_nan());
        assert!(
            (scores[3] - reference(tail)).abs() <= 0.01,
            "{dtype:?}: {scores:?}"
        );
        assert_eq!(scores[4], f32::INFINITY);
        assert!(
            (scores[5] - reference(0.25)).abs() <= 0.001,
            "{dtype:?}: {scores:?}"
        );
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_tree_softmax_zero_distinguishes_masked_rows_and_individual_scores() {
    use nxrt_session::{InferenceSession, Tensor};

    for (dtype, config) in [
        (DataType::Float32, QnnConfig::gpu()),
        (DataType::Float16, QnnConfig::htp()),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 5);
        let x = add_val(&mut graph, "x", dtype, &[4, 1]);
        let y = add_val(&mut graph, "y", dtype, &[4, 3]);
        graph.add_input(x);
        graph.add_output(y);
        let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
        tree.set_domain("ai.onnx.ml");
        tree.attributes
            .insert("n_targets".into(), Attribute::Int(3));
        tree.attributes
            .insert("post_transform".into(), Attribute::Int(3));
        for (name, data) in [
            ("tree_roots", vec![0, 3]),
            ("nodes_featureids", vec![0, 0, 0, 0]),
            ("nodes_truenodeids", vec![1, 0, 2, 4]),
            ("nodes_falsenodeids", vec![2, 1, 3, 1]),
            ("nodes_trueleafs", vec![0, 1, 1, 1]),
            ("nodes_falseleafs", vec![0, 1, 1, 1]),
            ("leaf_targetids", vec![0, 0, 0, 0, 1]),
        ] {
            tree.attributes.insert(name.into(), Attribute::Ints(data));
        }
        tree.attributes.insert(
            "nodes_modes".into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Uint8,
                vec![4],
                vec![0, 1, 0, 1],
            )),
        );
        let bytes = |data: &[f32]| {
            if dtype == DataType::Float16 {
                data.iter()
                    .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                    .collect::<Vec<_>>()
            } else {
                data.iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            }
        };
        for (name, data) in [
            ("nodes_splits", &[0.0f32, 0.0, 1.0, 0.0][..]),
            (
                "leaf_weights",
                &[
                    -1000.0,
                    0.0,
                    f32::NAN,
                    half::f16::from_bits(2).to_f32(),
                    -1001.0,
                ][..],
            ),
        ] {
            tree.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(dtype, vec![data.len()], bytes(data))),
            );
        }
        graph.insert_node(tree);
        let backend = config.backend;
        let (runtime, telemetry) = mock_runtime(config, false, false, false);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        let partition = session.graph().nodes().values().next().unwrap();
        assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
        let input = Tensor::from_raw(dtype, vec![4, 1], &bytes(&[-1.0, 0.0, 1.0, 2.0])).unwrap();
        let output = session.run(&[("x", &input)]).unwrap();
        let scores: Vec<_> = if dtype == DataType::Float16 {
            output[0]
                .as_bytes()
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                .collect()
        } else {
            output[0].to_vec_f32()
        };
        assert_eq!(scores.len(), 12);
        assert!(
            (scores[0] - 0.731_058_6).abs() <= 0.0005,
            "{dtype:?}: {scores:?}"
        );
        assert!((scores[0] + scores[1] - 1.0).abs() <= 0.0005);
        assert_eq!(scores[2], 0.0);
        assert!(
            scores[3..9].iter().all(|x| x.is_nan()),
            "{dtype:?}: {scores:?}"
        );
        assert_eq!(scores[9..], [1.0, 0.0, 0.0]);
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}
