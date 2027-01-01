use super::*;

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_float64_probit_preserves_center_tails_and_endpoints_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    let values = [
        f64::NAN,
        -0.5,
        -0.0,
        f64::from_bits(1),
        1.0e-20,
        0.001,
        0.5f64.next_down(),
        0.5,
        0.5f64.next_up(),
        1.0f64.next_down(),
        1.0,
        1.0f64.next_up(),
    ];
    let [rows, width] = [values.len(), 1];
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = add_val(&mut graph, "x", DataType::Float64, &[rows, width]);
    let y = add_val(&mut graph, "y", DataType::Float32, &[rows, width]);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut node = Node::new(NodeId(0), "LinearRegressor", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    node.attributes.extend([
        ("coefficients".into(), Attribute::Floats(vec![1.0])),
        ("post_transform".into(), Attribute::String("PROBIT".into())),
    ]);
    graph.insert_node(node);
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
    let x = Tensor::from_raw(
        DataType::Float64,
        vec![rows, width],
        &values.map(f64::to_le_bytes).concat(),
    )
    .unwrap();
    let actual = qnn.run(&[("x", &x)]).unwrap()[0].to_vec_f32();
    assert_eq!(actual.len(), values.len());
    for (probability, got) in values.into_iter().zip(actual) {
        let want = nxrt_ep_ops::score_transform::probit(probability) as f32;
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "PROBIT({probability:?}) = {got:?}, expected {want:?}"
        );
    }
    assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_label_encoder_preserves_packed_labels_and_safe_float_keys_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    let make_graph =
        |key_dtype, value_dtype, keys: &[u8], values: &[u8], default: &[u8], entries| {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 4);
            let x = add_val(&mut graph, "x", key_dtype, &[6]);
            let y = add_val(&mut graph, "y", value_dtype, &[6]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
            node.set_domain("ai.onnx.ml");
            for (name, dtype, bytes, count) in [
                ("keys_tensor", key_dtype, keys, entries),
                ("values_tensor", value_dtype, values, entries),
                ("default_tensor", value_dtype, default, 1),
            ] {
                node.attributes.insert(
                    name.into(),
                    Attribute::Tensor(TensorData::from_raw(dtype, vec![count], bytes.to_vec())),
                );
            }
            graph.insert_node(node);
            graph
        };
    let run = |graph, dtype, bytes: &[u8]| {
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
        let input = Tensor::from_raw(dtype, vec![6], bytes).unwrap();
        let result = session.run(&[("x", &input)]).unwrap();
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        result[0].as_bytes().to_vec()
    };

    let labels = [0x8000_0000u32, 0x7fc0_0042, 0x7f7f_ffff];
    let fallback = 1.25f32.to_bits();
    let graph = make_graph(
        DataType::Int16,
        DataType::Float32,
        &[i16::MIN, -1, i16::MAX].map(i16::to_le_bytes).concat(),
        &labels.map(u32::to_le_bytes).concat(),
        &fallback.to_le_bytes(),
        3,
    );
    let x = [i16::MIN, -1, 0, i16::MAX, 1, i16::MIN]
        .map(i16::to_le_bytes)
        .concat();
    let expected = [
        labels[0], labels[1], fallback, labels[2], fallback, labels[0],
    ];
    assert_eq!(
        run(graph, DataType::Int16, &x),
        expected.map(u32::to_le_bytes).concat()
    );

    let key = [1.0f32, 1.0f32.next_up(), f32::NAN, f32::NEG_INFINITY];
    let values = [1i16, -4, i16::MIN, i16::MAX];
    let fallback = -31i16;
    let floats = [
        key[0],
        key[1],
        f32::from_bits(1),
        f32::from_bits(0xffc0_0042),
        key[3],
        -0.0,
    ];
    let graph = make_graph(
        DataType::Float32,
        DataType::Int16,
        &key.map(f32::to_le_bytes).concat(),
        &values.map(i16::to_le_bytes).concat(),
        &fallback.to_le_bytes(),
        4,
    );
    let actual = run(
        graph,
        DataType::Float32,
        &floats.map(f32::to_le_bytes).concat(),
    );
    assert_eq!(
        actual,
        [
            values[0], values[1], fallback, values[2], values[3], fallback
        ]
        .map(i16::to_le_bytes)
        .concat()
    );

    let keys = [1.0, 1.0f64.next_up(), f64::NAN, f64::NEG_INFINITY];
    let values = [
        (-0.0f64).to_bits(),
        1.0f64.next_up().to_bits(),
        0xfff8_0000_0000_0042,
        f64::MAX.to_bits(),
    ];
    let wide_fallback = 1u64;
    let wide_graph = make_graph(
        DataType::Float64,
        DataType::Float64,
        &keys.map(f64::to_le_bytes).concat(),
        &values.map(u64::to_le_bytes).concat(),
        &wide_fallback.to_le_bytes(),
        keys.len(),
    );
    let x = [
        keys[0],
        keys[1],
        f64::from_bits(1),
        f64::from_bits(0xfff8_0000_0042_0000),
        keys[3],
        -0.0,
    ];
    assert_eq!(
        run(
            wide_graph,
            DataType::Float64,
            &x.map(f64::to_le_bytes).concat()
        ),
        [
            values[0],
            values[1],
            wide_fallback,
            values[2],
            values[3],
            wide_fallback
        ]
        .map(u64::to_le_bytes)
        .concat()
    );
    let many_keys: Vec<_> = keys
        .into_iter()
        .chain((2..36).map(f64::from))
        .chain([f64::from_bits(0xfff8_0000_0000_0007)])
        .collect();
    let many_values: Vec<_> = values
        .into_iter()
        .chain((2..36).map(|x| (-f64::from(x)).to_bits()))
        .chain([0x7ff8_0000_0000_1234])
        .collect();
    let wide_graph = make_graph(
        DataType::Float64,
        DataType::Float64,
        &many_keys
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>(),
        &many_values
            .iter()
            .copied()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>(),
        &wide_fallback.to_le_bytes(),
        many_values.len(),
    );
    let result = run(
        wide_graph,
        DataType::Float64,
        &x.map(f64::to_le_bytes).concat(),
    );
    assert_eq!(
        result,
        [
            values[0],
            values[1],
            wide_fallback,
            0x7ff8_0000_0000_1234,
            values[3],
            wide_fallback
        ]
        .map(u64::to_le_bytes)
        .concat()
    );

    for (dtype, unsafe_key) in [
        (DataType::Float32, 0.0f32.to_le_bytes().to_vec()),
        (DataType::Float32, f32::from_bits(1).to_le_bytes().to_vec()),
        (DataType::Float64, (-0.0f64).to_le_bytes().to_vec()),
        (DataType::Float64, f64::from_bits(1).to_le_bytes().to_vec()),
    ] {
        let mut graph = make_graph(
            dtype,
            DataType::Int16,
            &unsafe_key,
            &1i16.to_le_bytes(),
            &(-31i16).to_le_bytes(),
            1,
        );
        graph.set_opset_import("ai.onnx.ml", 5);
        let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
            .into_values()
            .next()
            .unwrap()
            .expect_err("unsafe float lookup keys");
        assert!(error.to_string().contains("zero or subnormal"), "{error}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_label_encoder_preserves_wide_integer_keys_and_values_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    let wide_keys = [i64::MAX, 0, 1 << 32, i64::MIN];
    let wide_inputs = [i64::MAX, 0, 1 << 32, i64::MIN, i64::MAX - 1, -(1 << 32)];
    let wide_values = [i64::MIN + 7, i64::MAX, i64::MAX - 1, -(1 << 60) + 1];
    let narrow_values = [-17, 0, 16_777_217, i64::from(i32::MIN)];
    let encode = |dtype: DataType, values: &[i64]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes().into_iter().take(dtype.byte_size()))
            .collect()
    };
    for (opset, key_dtype, value_dtype, keys, values, input, default, expected) in [
        (
            2,
            DataType::Int64,
            DataType::Int64,
            wide_keys,
            wide_values,
            wide_inputs,
            i64::MIN,
            [
                wide_values[0],
                wide_values[1],
                wide_values[2],
                wide_values[3],
                i64::MIN,
                i64::MIN,
            ],
        ),
        (
            4,
            DataType::Int32,
            DataType::Int64,
            [-1, 0, 1, 16_777_217],
            wide_values,
            [-1, 0, 16_777_216, 1, 16_777_217, i64::from(i32::MAX)],
            i64::MIN,
            [
                wide_values[0],
                wide_values[1],
                i64::MIN,
                wide_values[2],
                wide_values[3],
                i64::MIN,
            ],
        ),
        (
            4,
            DataType::Int64,
            DataType::Int32,
            wide_keys,
            narrow_values,
            wide_inputs,
            -91,
            [
                narrow_values[0],
                narrow_values[1],
                narrow_values[2],
                narrow_values[3],
                -91,
                -91,
            ],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", opset);
        let x = add_val(&mut graph, "x", key_dtype, &[2, 3]);
        let y = add_val(&mut graph, "y", value_dtype, &[2, 3]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        if opset == 2 {
            node.attributes
                .insert("keys_int64s".into(), Attribute::Ints(keys.to_vec()));
            node.attributes
                .insert("values_int64s".into(), Attribute::Ints(values.to_vec()));
            node.attributes
                .insert("default_int64".into(), Attribute::Int(default));
        } else {
            for (attr, dtype, values) in [
                ("keys_tensor", key_dtype, &keys[..]),
                ("values_tensor", value_dtype, &values[..]),
                (
                    "default_tensor",
                    value_dtype,
                    std::slice::from_ref(&default),
                ),
            ] {
                node.attributes.insert(
                    attr.into(),
                    Attribute::Tensor(TensorData::from_raw(
                        dtype,
                        vec![values.len()],
                        encode(dtype, values),
                    )),
                );
            }
        }
        graph.insert_node(node);
        let (htp, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        let mut candidate = graph.clone();
        candidate.set_opset_import("ai.onnx.ml", 5);
        let declined = crate::lowering::lower_graph_candidates(&htp, &candidate, None)
            .into_values()
            .next()
            .unwrap();
        assert!(
            declined
                .expect_err("HTP must not narrow Int64")
                .to_string()
                .contains("Int64 on Adreno")
        );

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
        let x = Tensor::from_raw(key_dtype, vec![2, 3], &encode(key_dtype, &input)).unwrap();
        let output = session.run(&[("x", &x)]).unwrap();
        assert_eq!(output[0].dtype, value_dtype);
        assert_eq!(output[0].as_bytes(), encode(value_dtype, &expected));
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_label_encoder_converts_and_executes_exact_int32_on_qnn() {
    use nxrt_session::{InferenceSession, Tensor};

    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 4);
    let x = add_val(&mut graph, "x", DataType::Int32, &[2, 2]);
    let y = add_val(&mut graph, "y", DataType::Int32, &[2, 2]);
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    for (name, values) in [
        ("keys_tensor", vec![i32::MIN, 16_777_217, i32::MIN]),
        ("values_tensor", vec![1, i32::MAX, i32::MIN + 7]),
        ("default_tensor", vec![-19]),
    ] {
        node.attributes.insert(
            name.into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Int32,
                vec![values.len()],
                values.into_iter().flat_map(i32::to_le_bytes).collect(),
            )),
        );
    }

    graph.insert_node(node);
    let bytes = |values: [i32; 4]| {
        values
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let input = Tensor::from_raw(
        DataType::Int32,
        vec![2, 2],
        &bytes([16_777_216, 16_777_217, i32::MIN, 0]),
    )
    .unwrap();
    for config in [QnnConfig::htp(), QnnConfig::gpu()] {
        let backend = config.backend;
        let (runtime, telemetry) = mock_runtime(config, false, false, false);
        let provider = QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime).unwrap(),
            None,
        );
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .execution_provider(Arc::new(provider))
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let partition = session.graph().nodes().values().next().unwrap();
        assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
        let result = session.run(&[("x", &input)]).unwrap();
        assert_eq!(
            result[0].as_bytes(),
            bytes([-19, i32::MAX, i32::MIN + 7, -19])
        );
        let observed = telemetry.lock().unwrap();
        assert_eq!(
            observed.ops_added,
            [
                "ElementWiseEqual",
                "ElementWiseSelect",
                "ElementWiseEqual",
                "ElementWiseSelect"
            ]
        );
        assert_eq!(observed.graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_label_encoder_vectorizes_large_tables_and_binds_the_scratch_budget() {
    use nxrt_session::InferenceSession;

    let (graph, input, expected) = super::super::large_label_encoder::int32_lookup();
    for config in [QnnConfig::htp(), QnnConfig::gpu()] {
        let backend = config.backend;
        let (runtime, telemetry) = mock_runtime(config, false, false, false);

        let mut over_budget = graph.clone();
        over_budget.set_opset_import("ai.onnx.ml", 5);
        for value in [graph.inputs()[0], graph.outputs()[0]] {
            over_budget
                .value_mut(value)
                .set_shape(nxrt_ir::static_shape([8192, 2]));
        }
        let error = crate::lowering::lower_graph_candidates(&runtime, &over_budget, None)
            .into_values()
            .next()
            .unwrap()
            .expect_err("oversized compare matrix must decline before allocation");
        assert!(error.to_string().contains("QNN lookup budget"), "{error}");

        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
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
            Some(backend)
        );
        let result = session.run(&[("x", &input)]).unwrap();
        assert_eq!(result[0].shape, [2, 1, 3]);
        assert_eq!(result[0].as_bytes(), expected);
        let observed = telemetry.lock().unwrap();
        assert_eq!(
            observed.ops_added,
            [
                "Reshape",
                "ElementWiseEqual",
                "ElementWiseSelect",
                "ReduceMax",
                "Reshape",
                "Gather"
            ]
        );
        assert_eq!(observed.graphs_executed, 1);
    }
}
