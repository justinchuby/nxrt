use super::*;

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_classifiers_round_wide_features_once_before_projection_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    let wide_keys = (1_i64 << 60) + (1_i64 << 36) + 1;
    let slightly_above_midpoint = f64::from_bits((1.0f64 + 2.0f64.powi(-24)).to_bits() + 1);
    for (dtype, bytes, scale) in [
        (
            DataType::Int64,
            [wide_keys, -wide_keys].map(i64::to_le_bytes).concat(),
            2.0f32.powi(-60),
        ),
        (
            DataType::Float64,
            [slightly_above_midpoint, -slightly_above_midpoint]
                .map(f64::to_le_bytes)
                .concat(),
            1.0,
        ),
    ] {
        for op in ["LinearClassifier", "SVMClassifier"] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", dtype, &[2, 1]);
            let y = add_val(&mut graph, "labels", DataType::Int64, &[2]);
            let z = add_val(&mut graph, "scores", DataType::Float32, &[2, 2]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y, z]);
            let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y, z]);
            node.set_domain("ai.onnx.ml");
            node.attributes.extend([
                (
                    "classlabels_ints".into(),
                    Attribute::Ints(vec![i64::MAX - 1, i64::MIN + 7]),
                ),
                ("coefficients".into(), Attribute::Floats(vec![scale, 0.0])),
            ]);
            if op == "LinearClassifier" {
                node.attributes
                    .insert("intercepts".into(), Attribute::Floats(vec![0.0, 0.0]));
            } else {
                node.attributes
                    .insert("rho".into(), Attribute::Floats(vec![0.0]));
            }
            graph.insert_node(node);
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
            assert_eq!(
                crate::compiled_qnn_backend(session.graph().nodes().values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let x = Tensor::from_raw(dtype, vec![2, 1], &bytes).unwrap();
            let outputs = session.run(&[("x", &x)]).unwrap();
            let rounded = 1.0f32.next_up();
            assert_eq!(
                outputs[1].to_vec_f32(),
                [rounded, 0.0, -rounded, 0.0],
                "{op} {dtype:?}"
            );
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_float64_softmax_preserves_wide_logits_mask_cutoff_and_invalid_rows() {
    use nxrt_session::{InferenceSession, Tensor};

    let cutoff = nxrt_ep_ops::score_transform::SOFTMAX_ZERO_EPSILON;
    for (transform, width, values, coefficients, bias) in [
        (
            "SOFTMAX",
            1,
            vec![2.0f64.powi(30), -2.0f64.powi(30)],
            vec![1.0, 1.0, 0.0],
            vec![0.0, 1.0, 0.0],
        ),
        (
            "SOFTMAX_ZERO",
            3,
            vec![
                -1000.0,
                -1001.0,
                cutoff,
                -1000.0,
                -1001.0,
                cutoff.next_up(),
                0.0,
                -0.0,
                cutoff,
            ],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            vec![0.0; 3],
        ),
        (
            "SOFTMAX",
            1,
            vec![1.0],
            vec![1.0, 1.0, 0.0],
            vec![0.0, f32::NAN, 1.0],
        ),
        (
            "SOFTMAX_ZERO",
            1,
            vec![1.0],
            vec![1.0, 1.0, 0.0],
            vec![0.0, f32::INFINITY, 0.0],
        ),
    ] {
        let rows = values.len() / width;
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Float64, &[rows, width]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[rows, 3]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "LinearRegressor", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.extend([
            ("targets".into(), Attribute::Int(3)),
            ("coefficients".into(), Attribute::Floats(coefficients)),
            ("intercepts".into(), Attribute::Floats(bias)),
            ("post_transform".into(), Attribute::String(transform.into())),
        ]);
        graph.insert_node(node);
        let bytes: Vec<_> = values.into_iter().flat_map(f64::to_le_bytes).collect();
        let input = Tensor::from_raw(DataType::Float64, vec![rows, width], &bytes).unwrap();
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
        assert_eq!(
            crate::compiled_qnn_backend(qnn.graph().nodes().values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let actual = qnn.run(&[("x", &input)]).unwrap();
        assert_eq!(actual[0].shape, expected[0].shape);
        for (got, want) in actual[0]
            .to_vec_f32()
            .into_iter()
            .zip(expected[0].to_vec_f32())
        {
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "{transform}: {got} != {want}"
            );
        }
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_regression_converts_and_runs_without_narrowing_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    let make_graph = |op,
                      dtype,
                      input_shape: &[usize],
                      output_shape: &[usize],
                      attributes: Vec<(&str, Attribute)>| {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let input = add_val(&mut graph, "x", dtype, input_shape);
        let output = add_val(&mut graph, "y", DataType::Float32, output_shape);
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
        node.set_domain("ai.onnx.ml");
        node.attributes.extend(
            attributes
                .into_iter()
                .map(|(name, attr)| (name.into(), attr)),
        );
        graph.insert_node(node);
        graph
    };
    let run = |graph, input: Tensor| {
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
        let partition = session.graph().nodes().values().next().unwrap();
        assert_eq!(
            crate::compiled_qnn_backend(partition),
            Some(QnnBackendKind::Gpu)
        );
        let values = session.run(&[("x", &input)]).unwrap()[0].to_vec_f32();
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        values
    };

    let normalized = make_graph(
        "LinearRegressor",
        DataType::Float32,
        &[2, 1],
        &[2, 3],
        vec![
            (
                "coefficients",
                Attribute::Floats(vec![-1000.0, -1001.0, 0.0]),
            ),
            ("targets", Attribute::Int(3)),
            ("post_transform", Attribute::String("SOFTMAX_ZERO".into())),
        ],
    );
    for config in [
        QnnConfig::htp(),
        QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
    ] {
        let (runtime, _) = mock_runtime(config, false, false, false);
        let lowering_error = crate::lowering::lower_graph_candidates(&runtime, &normalized, None)
            .into_values()
            .next()
            .unwrap()
            .expect_err("reduced-precision lowerings must decline Float32 regression");
        assert!(
            lowering_error
                .to_string()
                .contains("user-provided precision"),
            "{lowering_error}"
        );
        let error = InferenceSession::builder()
            .model_graph(normalized.clone(), Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .err()
            .expect("Float32 regression cannot silently narrow to FP16");
        assert!(error.to_string().contains("LinearRegressor"), "{error}");
    }
    let scores = run(normalized, Tensor::from_f32(&[2, 1], &[1.0, 0.0]).unwrap());
    assert!((scores[0] - 0.731_058_6).abs() <= 1e-6);
    assert!((scores[1] - 0.268_941_4).abs() <= 1e-6);
    assert_eq!(scores[2], 0.0);
    assert!(scores[3..].iter().all(|score| score.is_nan()));

    let affine = make_graph(
        "LinearRegressor",
        DataType::Int32,
        &[2],
        &[1, 2],
        vec![
            ("coefficients", Attribute::Floats(vec![1.0, -1.0, 2.0, 1.0])),
            ("intercepts", Attribute::Floats(vec![0.5, -1.0])),
            ("targets", Attribute::Int(2)),
        ],
    );
    let bytes = [1i32, 2].map(i32::to_le_bytes).concat();
    assert_eq!(
        run(
            affine,
            Tensor::from_raw(DataType::Int32, vec![2], &bytes).unwrap()
        ),
        [-0.5, 3.0],
    );

    let svm = make_graph(
        "SVMRegressor",
        DataType::Float32,
        &[3, 1],
        &[3, 1],
        vec![
            ("coefficients", Attribute::Floats(vec![1.0])),
            ("rho", Attribute::Floats(vec![0.0])),
            ("one_class", Attribute::Int(1)),
            ("post_transform", Attribute::String("LOGISTIC".into())),
        ],
    );
    assert_eq!(
        run(svm, Tensor::from_f32(&[3, 1], &[-1.0, 0.0, 1.0]).unwrap()),
        [-1.0, -1.0, 1.0],
    );

    let wide = (1_i64 << 60) + (1_i64 << 36) + 1;
    for op in ["LinearRegressor", "SVMRegressor"] {
        let mut attrs = vec![("coefficients", Attribute::Floats(vec![2.0f32.powi(-60)]))];
        if op == "SVMRegressor" {
            attrs.push(("rho", Attribute::Floats(vec![0.0])));
        }
        let graph = make_graph(op, DataType::Int64, &[2, 1], &[2, 1], attrs);
        let bytes = [wide, -wide].map(i64::to_le_bytes).concat();
        let scores = run(
            graph,
            Tensor::from_raw(DataType::Int64, vec![2, 1], &bytes).unwrap(),
        );
        assert_eq!(scores, [1.0f32.next_up(), -1.0f32.next_up()], "{op}");
    }
    let doubles = |shape, values: &[f64]| {
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Float64, shape, &bytes).unwrap()
    };
    let huge = 2.0f64.powi(200);
    let linear = make_graph(
        "LinearRegressor",
        DataType::Float64,
        &[3],
        &[1, 1],
        vec![
            ("coefficients", Attribute::Floats(vec![1.0, -1.0, 1.0])),
            ("intercepts", Attribute::Floats(vec![0.5])),
        ],
    );
    let linear_id = linear.nodes().values().next().unwrap().id();
    let mut logistic = linear.clone();
    logistic.node_mut(linear_id).attributes_mut().insert(
        "post_transform".into(),
        Attribute::String("LOGISTIC".into()),
    );
    assert_eq!(
        run(logistic, doubles(vec![3], &[huge, huge, 1.0])),
        [(1.0 / (1.0 + (-1.5f64).exp())) as f32]
    );
    assert_eq!(run(linear, doubles(vec![3], &[huge, huge, 1.0])), [1.5]);
    let linear_svm = make_graph(
        "SVMRegressor",
        DataType::Float64,
        &[2, 1],
        &[2, 1],
        vec![
            ("coefficients", Attribute::Floats(vec![1.0, -1.0])),
            ("support_vectors", Attribute::Floats(vec![1.0, 1.0])),
            ("n_supports", Attribute::Int(2)),
            ("rho", Attribute::Floats(vec![0.5])),
        ],
    );
    assert_eq!(
        run(linear_svm, doubles(vec![2, 1], &[huge, -huge])),
        [0.5, 0.5]
    );
    let threshold = make_graph(
        "SVMRegressor",
        DataType::Float64,
        &[3, 1],
        &[3, 1],
        vec![
            ("coefficients", Attribute::Floats(vec![1.0])),
            ("rho", Attribute::Floats(vec![0.0])),
            ("one_class", Attribute::Int(1)),
        ],
    );
    let tiny = 2.0f64.powi(-160);
    assert_eq!(
        run(threshold, doubles(vec![3, 1], &[-tiny, 0.0, tiny])),
        [-1.0, -1.0, 1.0]
    );
    for (kind, shape, features, supports, transform, one_class) in [
        (
            "RBF",
            [3, 1],
            vec![16_777_217.0, 16_777_216.0, 16_777_218.0],
            vec![16_777_216.0; 2],
            "NONE",
            true,
        ),
        (
            "POLY",
            [2, 2],
            vec![16_777_217.0, 16_777_216.0, 16_777_216.0, 16_777_217.0],
            vec![1.0, -1.0, 0.0, 0.0],
            "NONE",
            false,
        ),
        (
            "SIGMOID",
            [2, 2],
            vec![16_777_217.0, 16_777_216.0, 16_777_216.0, 16_777_217.0],
            vec![1.0, -1.0, 0.0, 0.0],
            "LOGISTIC",
            false,
        ),
    ] {
        let graph = make_graph(
            "SVMRegressor",
            DataType::Float64,
            &shape,
            &[shape[0], 1],
            vec![
                ("coefficients", Attribute::Floats(vec![1.0, 0.0])),
                ("support_vectors", Attribute::Floats(supports)),
                ("n_supports", Attribute::Int(2)),
                ("rho", Attribute::Floats(vec![-0.75])),
                ("kernel_type", Attribute::String(kind.into())),
                ("kernel_params", Attribute::Floats(vec![0.5, 0.25, 3.0])),
                ("post_transform", Attribute::String(transform.into())),
                ("one_class", Attribute::Int(i64::from(one_class))),
            ],
        );
        let input = doubles(shape.to_vec(), &features);
        let expected = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .build()
            .unwrap()
            .run(&[("x", &input)])
            .unwrap()[0]
            .to_vec_f32();
        assert_eq!(run(graph, input), expected, "{kind} {transform}");
    }

    for (kind, input_shape, values, vectors, one_class) in [
        (
            "LINEAR",
            &[2, 2][..],
            &[0.25, 2.0, -2.0, 0.25][..],
            [1.0, -2.0, 2.0, 1.0],
            false,
        ),
        (
            "POLY",
            &[2][..],
            &[-1.0, 0.5][..],
            [1.0, -2.0, 2.0, 1.0],
            false,
        ),
        (
            "RBF",
            &[2, 2][..],
            &[8193.0, 8192.0, 8192.0, 8192.0][..],
            [8192.0, 8192.0, 8194.0, 8192.0],
            false,
        ),
        (
            "SIGMOID",
            &[2][..],
            &[0.5, 1.0][..],
            [1.0, -2.0, 2.0, 1.0],
            false,
        ),
        (
            "SIGMOID",
            &[2, 2][..],
            &[0.5, 1.0, -1.0, 0.5][..],
            [1.0, -2.0, 2.0, 1.0],
            true,
        ),
    ] {
        let graph = make_graph(
            "SVMRegressor",
            DataType::Float32,
            input_shape,
            &[values.len() / 2, 1],
            vec![
                ("coefficients", Attribute::Floats(vec![1.0, -0.5])),
                ("rho", Attribute::Floats(vec![0.125])),
                ("support_vectors", Attribute::Floats(vectors.to_vec())),
                ("n_supports", Attribute::Int(2)),
                ("kernel_type", Attribute::String(kind.into())),
                ("kernel_params", Attribute::Floats(vec![0.5, -0.25, 3.0])),
                ("one_class", Attribute::Int(i64::from(one_class))),
            ],
        );
        let mut cpu = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .build()
            .unwrap();
        let input = Tensor::from_f32(input_shape, values).unwrap();
        let expected = cpu.run(&[("x", &input)]).unwrap()[0].to_vec_f32();
        let actual = run(graph, input);
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "{kind}: {actual} != {expected}"
            );
        }
    }

    let oversized = make_graph(
        "SVMRegressor",
        DataType::Float32,
        &[1 << 20, 32],
        &[1 << 20, 1],
        vec![
            ("coefficients", Attribute::Floats(vec![1.0; 32])),
            ("rho", Attribute::Floats(vec![0.0])),
            ("support_vectors", Attribute::Floats(vec![0.0; 32 * 32])),
            ("n_supports", Attribute::Int(32)),
            ("kernel_type", Attribute::String("RBF".into())),
            ("kernel_params", Attribute::Floats(vec![1.0, 0.0, 0.0])),
        ],
    );
    let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
    let error = crate::lowering::lower_graph_candidates(&runtime, &oversized, None)
        .into_values()
        .next()
        .unwrap()
        .expect_err("the RBF expansion exceeds QNN's support-response buffer capacity");
    assert!(
        error
            .to_string()
            .contains("32-bit support-response buffers"),
        "{error}"
    );
}
