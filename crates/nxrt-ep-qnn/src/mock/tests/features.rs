use super::*;

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_feature_extractor_lowers_flat_indices_without_numeric_rounding() {
    use nxrt_session::{InferenceSession, Tensor};

    let make_graph =
        |dtype, data_shape: &[usize], output_shape: &[usize], indices: Option<[i64; 4]>| {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", dtype, data_shape);
            let index_id = add_val(&mut graph, "indices", DataType::Int64, &[2, 2]);
            let y = add_val(&mut graph, "y", dtype, output_shape);
            graph.add_input(x);
            if let Some(indices) = indices {
                let bytes = indices.map(i64::to_le_bytes).concat();
                set_inline_init(&mut graph, index_id, DataType::Int64, vec![2, 2], bytes);
            } else {
                graph.add_input(index_id);
            }
            graph.add_output(y);
            let mut node = Node::new(
                NodeId(0),
                "ArrayFeatureExtractor",
                vec![Some(x), Some(index_id)],
                vec![y],
            );
            node.set_domain("ai.onnx.ml");
            graph.insert_node(node);
            graph
        };
    let run = |graph, config: QnnConfig, input: Tensor, expected: &[u8]| {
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
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let partition = session.graph().nodes().values().next().unwrap();
        assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].as_bytes(), expected);
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    };

    let ints = [i32::MIN, 16_777_217, i32::MAX];
    let input = Tensor::from_raw(
        DataType::Int32,
        vec![3],
        &ints.map(i32::to_le_bytes).concat(),
    )
    .unwrap();
    let expected = [ints[2], ints[0], ints[2], ints[1]]
        .map(i32::to_le_bytes)
        .concat();
    let indices = [2, 0, 2, 1];
    for config in [QnnConfig::htp(), QnnConfig::gpu()] {
        run(
            make_graph(DataType::Int32, &[3], &[1, 4], Some(indices)),
            config,
            input.clone(),
            &expected,
        );
    }

    let wide = [i64::MIN + 7, (1 << 60) + 1, i64::MAX];
    let wide_graph = make_graph(DataType::Int64, &[3], &[1, 4], Some(indices));
    let input = Tensor::from_raw(
        DataType::Int64,
        vec![3],
        &wide.map(i64::to_le_bytes).concat(),
    )
    .unwrap();
    let expected = [wide[2], wide[0], wide[2], wide[1]]
        .map(i64::to_le_bytes)
        .concat();
    run(
        wide_graph.clone(),
        QnnConfig::gpu(),
        input.clone(),
        &expected,
    );
    let bits = [
        (-0.0f64).to_bits(),
        1.0f64.next_up().to_bits(),
        0x7ff8_0000_0000_0042,
    ];
    let float_graph = make_graph(DataType::Float64, &[3], &[1, 4], Some(indices));
    let float_input = Tensor::from_raw(
        DataType::Float64,
        vec![3],
        &bits.map(u64::to_le_bytes).concat(),
    )
    .unwrap();
    let float_expected = [bits[2], bits[0], bits[2], bits[1]]
        .map(u64::to_le_bytes)
        .concat();
    run(float_graph, QnnConfig::gpu(), float_input, &float_expected);

    let graph = make_graph(DataType::Int64, &[3], &[1, 4], None);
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
    for invalid in [-1, 3, 1_i64 << 32, i64::MIN] {
        let bytes = [2, invalid, 2, 1].map(i64::to_le_bytes).concat();
        let indices = Tensor::from_raw(DataType::Int64, vec![2, 2], &bytes).unwrap();
        let error = session
            .run(&[("x", &input), ("indices", &indices)])
            .unwrap_err();
        assert!(error.to_string().contains("outside 0..3"), "{error}");
    }
    let bytes = indices.map(i64::to_le_bytes).concat();
    let indices_input = Tensor::from_raw(DataType::Int64, vec![2, 2], &bytes).unwrap();
    let output = session
        .run(&[("x", &input), ("indices", &indices_input)])
        .unwrap();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].as_bytes(), expected);
    assert_eq!(telemetry.lock().unwrap().graphs_executed, 5);

    let bits = [
        0x8000_0000u32,
        1.0f32.to_bits(),
        0x7fc0_0042,
        2.0f32.to_bits(),
        3.0f32.to_bits(),
        0x7fc0_0081,
    ];
    let float_graph = make_graph(DataType::Float32, &[2, 3], &[2, 4], Some(indices));
    let expected = [
        bits[2], bits[0], bits[2], bits[1], bits[5], bits[3], bits[5], bits[4],
    ]
    .map(u32::to_le_bytes)
    .concat();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![2, 3],
        &bits.map(u32::to_le_bytes).concat(),
    )
    .unwrap();
    run(float_graph.clone(), QnnConfig::gpu(), input, &expected);

    for (config, graph, message) in [
        (QnnConfig::htp(), float_graph, "preserves the input bits"),
        (QnnConfig::htp(), wide_graph, "preserves the input bits"),
        (
            QnnConfig::htp(),
            make_graph(DataType::Int32, &[3], &[1, 4], Some([2, -1, 2, 1])),
            "indices[1]=-1",
        ),
        (
            QnnConfig::htp(),
            make_graph(DataType::Int32, &[3], &[1, 4], None),
            "runtime index validation",
        ),
    ] {
        let (runtime, _) = mock_runtime(config, false, false, false);
        let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
            .into_values()
            .next()
            .unwrap()
            .expect_err("unsafe feature gather must not be lowered");
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn group_norm_converts_and_runs_with_stash_precision_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    for (opset, dtype, stash, expected) in [
        (18, DataType::Float16, None, [0.25, 0.25]),
        (21, DataType::Float16, None, [-0.75, 0.25]),
        (21, DataType::Float32, Some(10), [0.25, -0.75]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", opset);
        let affine = if opset == 18 { 1 } else { 2 };
        let x = add_val(&mut graph, "x", dtype, &[1, 2, 1]);
        let scale = add_val(&mut graph, "scale", dtype, &[affine]);
        let bias = add_val(&mut graph, "bias", dtype, &[affine]);
        let y = add_val(&mut graph, "y", dtype, &[1, 2, 1]);
        graph.set_inputs(vec![x, scale, bias]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(scale), Some(bias)],
            vec![y],
        );
        node.attributes
            .insert("num_groups".into(), Attribute::Int(1));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.75));
        if let Some(stash) = stash {
            node.attributes
                .insert("stash_type".into(), Attribute::Int(stash));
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
        assert_eq!(qnn.graph().opset_import(""), Some(29));
        let nodes = qnn.graph().nodes();
        assert!(!nodes.is_empty());
        assert!(
            nodes
                .values()
                .all(|node| crate::compiled_qnn_backend(node) == Some(QnnBackendKind::Gpu))
        );
        let encode = |values: &[f32]| -> Vec<u8> {
            if dtype == DataType::Float16 {
                values
                    .iter()
                    .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                    .collect()
            } else {
                values.iter().flat_map(|x| x.to_le_bytes()).collect()
            }
        };
        let x = Tensor::from_raw(dtype, vec![1, 2, 1], &encode(&[0.0, 300.0])).unwrap();
        let scale = Tensor::from_raw(dtype, vec![affine], &encode(&[1.0, 1.0][..affine])).unwrap();
        let bias =
            Tensor::from_raw(dtype, vec![affine], &encode(&[0.25, -0.75][..affine])).unwrap();
        let feeds = [("x", &x), ("scale", &scale), ("bias", &bias)];
        let output = qnn.run(&feeds).unwrap();
        assert_eq!(
            output[0].as_bytes(),
            encode(&expected),
            "{dtype:?} stash={stash:?}"
        );
        assert_eq!(output[0].as_bytes(), cpu.run(&feeds).unwrap()[0].as_bytes());
        assert!(telemetry.lock().unwrap().graphs_executed > 0);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn static_gather_indices_preserve_negative_indexing_when_narrowed() {
    use crate::lowering::{LoweredTensor, lower_standard_node};

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = add_val(&mut graph, "x", DataType::Float32, &[3]);
    let indices = add_val(&mut graph, "indices", DataType::Int64, &[2]);
    let y = add_val(&mut graph, "y", DataType::Float32, &[2]);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let node = Node::new(NodeId(0), "Gather", vec![Some(x), Some(indices)], vec![y]);
    let set_indices = |graph: &mut Graph, values: [i64; 2]| {
        set_inline_init(
            graph,
            indices,
            DataType::Int64,
            vec![2],
            values.map(i64::to_le_bytes).concat(),
        );
    };
    let lower = |graph: &Graph| lower_standard_node(&QnnConfig::gpu(), graph, &node, None);
    set_indices(&mut graph, [-1, 0]);
    let unit = lower(&graph).unwrap();
    let LoweredTensor::StaticConstant {
        data_type, bytes, ..
    } = &unit.ops[0].inputs[1]
    else {
        panic!("expected immutable, normalized Gather indices");
    };
    assert_eq!(*data_type, QNN_DATATYPE_INT_32);
    assert_eq!(bytes, &[2i32, 0].map(i32::to_le_bytes).concat());

    set_indices(&mut graph, [0, i64::MIN]);
    let error = lower(&graph).expect_err("invalid immutable index");
    assert!(
        error.to_string().contains("out of range for axis dim 3"),
        "{error}"
    );

    graph.add_input(indices);
    let unit = lower(&graph).unwrap();
    assert!(unit.ops.iter().flat_map(|op| &op.inputs).any(|tensor| {
            matches!(tensor, LoweredTensor::OnnxValue { value_id, data_type: QNN_DATATYPE_INT_64, .. } if *value_id == indices)
        }));
    assert_eq!(
        unit.ops.last().unwrap().inputs[1].data_type(),
        QNN_DATATYPE_INT_32
    );
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn gather_validates_runtime_int64_indices_and_wraps_negatives_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let data = add_val(&mut graph, "data", DataType::Int32, &[2, 3]);
    let index = add_val(&mut graph, "indices", DataType::Int64, &[2, 2]);
    let output = add_val(&mut graph, "output", DataType::Int32, &[2, 2, 2]);
    graph.set_inputs(vec![data, index]);
    graph.set_outputs(vec![output]);
    let mut node = Node::new(
        NodeId(0),
        "Gather",
        vec![Some(data), Some(index)],
        vec![output],
    );
    node.attributes.insert("axis".into(), Attribute::Int(-1));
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
    assert_eq!(session.graph().opset_import(""), Some(29));
    assert!(session.execution_provider_fallback_report().is_none());
    let nodes = session.graph().nodes();
    assert_eq!(nodes.len(), 1);
    assert_eq!(
        crate::compiled_qnn_backend(nodes.values().next().unwrap()),
        Some(QnnBackendKind::Gpu)
    );
    let data = Tensor::from_raw(
        DataType::Int32,
        vec![2, 3],
        &[16_777_217, 1, i32::MIN, 2, 3, i32::MAX]
            .map(i32::to_le_bytes)
            .concat(),
    )
    .unwrap();
    let index = |values: [i64; 4]| {
        Tensor::from_raw(
            DataType::Int64,
            vec![2, 2],
            &values.map(i64::to_le_bytes).concat(),
        )
        .unwrap()
    };
    for invalid in [-4, 3, i64::MIN, i64::MAX, 1_i64 << 32] {
        let indices = index([-3, invalid, -1, 2]);
        let err = session
            .run(&[("data", &data), ("indices", &indices)])
            .unwrap_err();
        assert!(err.to_string().contains("outside -3..3"), "{err}");
    }
    let indices = index([-3, 0, -1, 2]);
    let out = session
        .run(&[("data", &data), ("indices", &indices)])
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].shape, [2, 2, 2]);
    assert_eq!(
        out[0].as_bytes(),
        [
            16_777_217,
            16_777_217,
            i32::MIN,
            i32::MIN,
            2,
            2,
            i32::MAX,
            i32::MAX
        ]
        .map(i32::to_le_bytes)
        .concat()
    );
    assert_eq!(telemetry.lock().unwrap().graphs_executed, 6);
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_linear_classifier_keeps_exact_labels_and_ordered_winners_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    let make_graph = |transform, intercepts: Vec<f32>, one_margin| {
        let class_labels = if one_margin {
            vec![i64::MAX, i64::MAX - 1]
        } else {
            vec![i64::MAX, i64::MAX - 1, i64::MIN + 7]
        };
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Int32, &[3, 2]);
        let labels = add_val(&mut graph, "labels", DataType::Int64, &[3]);
        let scores = add_val(
            &mut graph,
            "scores",
            DataType::Float32,
            &[3, class_labels.len()],
        );
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![labels, scores]);
        let mut node = Node::new(
            NodeId(0),
            "LinearClassifier",
            vec![Some(x)],
            vec![labels, scores],
        );
        node.set_domain("ai.onnx.ml");
        for (name, value) in [
            (
                "coefficients",
                Attribute::Floats(if one_margin {
                    vec![1.0, 0.0]
                } else {
                    vec![1.0, 0.0, 1.0, 1.0, -1.0, 0.0]
                }),
            ),
            ("intercepts", Attribute::Floats(intercepts)),
            ("classlabels_ints", Attribute::Ints(class_labels)),
            ("post_transform", Attribute::String(transform)),
        ] {
            node.attributes.insert(name.into(), value);
        }
        graph.insert_node(node);
        graph
    };
    let x = Tensor::from_raw(
        DataType::Int32,
        vec![3, 2],
        &[2, 0, 0, 2, -1, 0].map(i32::to_le_bytes).concat(),
    )
    .unwrap();
    for (transform, intercepts, one_margin, winners) in [
        (
            "SOFTMAX",
            vec![0.0, 0.0, 0.0],
            false,
            [i64::MAX, i64::MAX - 1, i64::MIN + 7],
        ),
        (
            "NONE",
            vec![0.0, f32::NAN, 1.0],
            false,
            [i64::MAX, i64::MIN + 7, i64::MIN + 7],
        ),
        ("NONE", vec![f32::NAN, 0.0, 0.0], false, [i64::MAX; 3]),
        ("SOFTMAX", vec![], true, [i64::MAX - 1, i64::MAX, i64::MAX]),
        (
            "LOGISTIC",
            vec![0.0],
            true,
            [i64::MAX - 1, i64::MAX, i64::MAX],
        ),
    ] {
        let graph = make_graph(transform.into(), intercepts, one_margin);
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
        assert_eq!(actual[1].shape, [3, if one_margin { 2 } else { 3 }]);
        assert_eq!(actual[0].as_bytes(), winners.map(i64::to_le_bytes).concat());
        assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
        for (actual, expected) in actual[1]
            .to_vec_f32()
            .into_iter()
            .zip(expected[1].to_vec_f32())
        {
            assert!(
                (actual - expected).abs() <= 1e-6 || (actual.is_nan() && expected.is_nan()),
                "{actual} != {expected}"
            );
        }
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }

    let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
    let graph = make_graph("PROBIT".into(), vec![], true);
    let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
        .into_values()
        .next()
        .unwrap()
        .expect_err("one-margin PROBIT has no supported score layout");
    assert!(error.to_string().contains("one-margin PROBIT"), "{error}");
}
