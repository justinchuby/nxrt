use super::*;

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_one_hot_converts_with_exact_integer_keys_and_full_category_width() {
    use nxrt_session::{InferenceSession, Tensor};

    let make_graph = |dtype, shape: &[usize], categories: &[i64], zeros| {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", dtype, shape);
        let mut output_shape = shape.to_vec();
        output_shape.push(categories.len());
        let y = add_val(&mut graph, "y", DataType::Float32, &output_shape);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("cats_int64s".into(), Attribute::Ints(categories.to_vec()));
        node.attributes
            .insert("zeros".into(), Attribute::Int(zeros));
        graph.insert_node(node);
        (graph, output_shape)
    };
    let categories = [
        16_777_217,
        i64::from(i32::MIN),
        16_777_217,
        i64::from(i32::MAX),
        i64::from(i32::MAX) + 1,
        0,
        i64::MIN,
    ];
    let keys = [16_777_217, 16_777_216, i32::MIN, i32::MAX, 0, -1].map(i64::from);
    let columns = [Some(2), None, Some(1), Some(3), Some(5), None];
    for (dtype, shape, categories, keys, columns) in [
        (
            DataType::Int32,
            &[2, 3][..],
            &categories[..],
            &keys[..],
            &columns[..],
        ),
        (
            DataType::Int32,
            &[2][..],
            &[0][..],
            &keys[4..],
            &[Some(0), None][..],
        ),
        (
            DataType::Int64,
            &[2, 3][..],
            &[i64::MAX, i64::MIN, i64::MAX, -1, 0][..],
            &[i64::MAX, i64::MAX - 1, i64::MIN, -1, 0, 1 << 32][..],
            &[Some(2), None, Some(1), Some(3), Some(4), None][..],
        ),
    ] {
        let (graph, output_shape) = make_graph(dtype, shape, categories, 1);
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
        let bytes: Vec<_> = keys
            .iter()
            .flat_map(|key| key.to_le_bytes().into_iter().take(dtype.byte_size()))
            .collect();
        let x = Tensor::from_raw(dtype, shape.to_vec(), &bytes).unwrap();
        let output = session.run(&[("x", &x)]).unwrap();
        assert_eq!(output[0].shape, output_shape);
        let mut expected = vec![0.0; keys.len() * categories.len()];
        for (row, column) in columns.iter().enumerate() {
            if let Some(column) = column {
                expected[row * categories.len() + column] = 1.0;
            }
        }
        assert_eq!(output[0].to_vec_f32(), expected);
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }

    for (config, zeros, reason) in [
        (QnnConfig::htp(), 0, "requires Adreno"),
        (
            QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
            1,
            "user-provided precision",
        ),
    ] {
        let (graph, _) = make_graph(DataType::Int32, &[2, 3], &categories, zeros);
        let (runtime, _) = mock_runtime(config, false, false, false);
        let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
            .into_values()
            .next()
            .unwrap()
            .expect_err("QNN must decline unsupported one-hot contracts");
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_one_hot_strict_categories_are_checked_inside_qnn_partitions() {
    use nxrt_session::{InferenceSession, Tensor};

    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = add_val(&mut graph, "x", DataType::Int64, &[2]);
    let encoded = add_val(&mut graph, "encoded", DataType::Float32, &[2, 3]);
    let y = add_val(&mut graph, "y", DataType::Float32, &[2, 3]);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![encoded]);
    node.set_domain("ai.onnx.ml");
    node.attributes.insert(
        "cats_int64s".into(),
        Attribute::Ints(vec![i64::MAX, i64::MIN, i64::MAX]),
    );
    node.attributes.insert("zeros".into(), Attribute::Int(0));
    graph.insert_node(node);
    add_op(&mut graph, "Relu", vec![Some(encoded)], vec![Some(y)]);
    let valid = [i64::MIN, i64::MAX].map(i64::to_le_bytes).concat();
    let unknown = [i64::MIN, i64::MAX - 1].map(i64::to_le_bytes).concat();
    let expected = [0.0f32, 1.0, 0.0, 0.0, 0.0, 1.0];
    let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
    let shared = QnnSharedContext::new(Arc::clone(&runtime)).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph(graph.clone(), Default::default())
        .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
            Arc::clone(&shared),
            None,
        )))
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    let nodes = session.graph().nodes();
    assert_eq!(
        nodes.len(),
        1,
        "Relu must consume the internal one-hot tensor"
    );
    assert_eq!(
        crate::compiled_qnn_backend(nodes.values().next().unwrap()),
        Some(QnnBackendKind::Gpu)
    );
    let ok = Tensor::from_raw(DataType::Int64, vec![2], &valid).unwrap();
    let bad = Tensor::from_raw(DataType::Int64, vec![2], &unknown).unwrap();
    let err = session.run(&[("x", &bad)]).unwrap_err().to_string();
    assert!(
        err.contains("zeros=0 received an unknown category"),
        "{err}"
    );
    let outputs = session.run(&[("x", &ok)]).unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].to_vec_f32(), expected);
    assert_eq!(telemetry.lock().unwrap().graphs_executed, 2);

    let parts = partition_graph(&shared, &graph, None, false).unwrap();
    let kernel =
        compile_partition(&shared, &graph, None, &parts[0], "strict_categories".into()).unwrap();
    assert_eq!(kernel.output_specs().len(), 2);
    // The binary contains two graphs. Restore the named one and run
    // its private validation output before passing data to a new op.
    let ep = Arc::new(QnnExecutionProvider::with_shared_context(
        Arc::clone(&shared),
        None,
    ));
    let mut replay =
        context_replay::wrapper(&graph, kernel.graph_name(), &ep.save_context().unwrap());
    let input = replay.outputs()[0];
    let output = add_val(&mut replay, "negated", DataType::Float32, &[2, 3]);
    add_op(&mut replay, "Neg", vec![Some(input)], vec![Some(output)]);
    replay.set_outputs(vec![output]);
    let mut restored_session = InferenceSession::builder()
        .model_graph(replay, Default::default())
        .execution_provider(ep)
        .build()
        .unwrap();
    let err = restored_session
        .run(&[("x", &bad)])
        .unwrap_err()
        .to_string();
    assert!(err.contains("unknown category"), "{err}");
    let y = restored_session.run(&[("x", &ok)]).unwrap();
    assert_eq!(y.len(), 1);
    assert_eq!(
        y[0].to_vec_f32(),
        expected.iter().map(|v| -*v).collect::<Vec<_>>()
    );

    let context = shared.serialize_binary().unwrap();
    let restored = QnnSharedContext::from_binary(runtime, &context).unwrap();
    let kernel = QnnCompiledGraphKernel::new(
        restored,
        kernel.graph_name().into(),
        kernel.input_specs().to_vec(),
        kernel.output_specs().to_vec(),
    )
    .unwrap();
    let mut output = [0; 24];
    let err = kernel
        .execute_raw(&[&unknown], &mut [&mut output])
        .unwrap_err();
    assert!(err.to_string().contains("unknown category"), "{err}");
    kernel.execute_raw(&[&valid], &mut [&mut output]).unwrap();
    assert_eq!(output.as_slice(), expected.map(f32::to_le_bytes).concat());
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_one_hot_float32_truncates_without_saturating_or_rounding_the_keys() {
    use nxrt_session::{InferenceSession, Tensor};

    let edge = -(i64::MIN as f32);
    let categories = vec![
        i64::MAX,
        i64::MIN,
        edge.next_down() as i64,
        0,
        -1,
        1,
        1,
        16_777_217,
        16_777_216,
    ];
    let width = categories.len();
    let values = [
        edge,
        -edge,
        edge.next_down(),
        (-edge).next_down(),
        16_777_216.,
        16_777_218.,
        (-1.0f32).next_up(),
        -1.999,
        1.0f32.next_down(),
        1.999,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        (-2.0f32).next_up(),
    ];
    let columns = [
        None,
        Some(1),
        Some(2),
        None,
        Some(8),
        None,
        Some(3),
        Some(4),
        Some(3),
        Some(6),
        Some(3),
        None,
        None,
        None,
        Some(3),
        Some(4),
    ];
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = add_val(&mut graph, "x", DataType::Float32, &[4, 4]);
    let y = add_val(&mut graph, "y", DataType::Float32, &[4, 4, width]);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    node.attributes
        .insert("cats_int64s".into(), Attribute::Ints(categories));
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
    let nodes = session.graph().nodes();
    assert_eq!(nodes.len(), 1);
    assert_eq!(
        crate::compiled_qnn_backend(nodes.values().next().unwrap()),
        Some(QnnBackendKind::Gpu)
    );
    let x = Tensor::from_raw(
        DataType::Float32,
        vec![4, 4],
        &values.map(f32::to_le_bytes).concat(),
    )
    .unwrap();
    let output = session.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].shape, [4, 4, width]);
    let mut expected = vec![0.0; values.len() * width];
    for (row, column) in columns.into_iter().enumerate() {
        if let Some(column) = column {
            expected[row * width + column] = 1.0;
        }
    }
    assert_eq!(output[0].to_vec_f32(), expected);
    assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_one_hot_float64_preserves_wide_boundaries_and_strict_unknown_status() {
    use nxrt_session::{InferenceSession, Tensor};

    let edge = -(i64::MIN as f64);
    let precision_edge = (1_i64 << 53) as f64;
    let categories = vec![i64::MIN, i64::MAX, (1 << 53) + 1, 1 << 53, -1, 0, -1];
    let width = categories.len();
    let valid = [
        -edge,
        precision_edge,
        (-1.0f64).next_up(),
        (-1.0f64).next_down(),
        -0.0,
        f64::from_bits(1),
    ];
    let invalid = [
        edge,
        precision_edge,
        (-edge).next_down(),
        (-1.0f64).next_down(),
        f64::NAN,
        f64::INFINITY,
    ];
    let tensor = |values: [f64; 6]| {
        Tensor::from_raw(
            DataType::Float64,
            vec![2, 3],
            &values.map(f64::to_le_bytes).concat(),
        )
        .unwrap()
    };
    let expected = |columns: [Option<usize>; 6]| {
        let mut rows = vec![0.0; 6 * width];
        for (row, column) in columns.into_iter().enumerate() {
            if let Some(column) = column {
                rows[row * width + column] = 1.0;
            }
        }
        rows
    };
    for zeros in [0, 1] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Float64, &[2, 3]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[2, 3, width]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.extend([
            ("cats_int64s".into(), Attribute::Ints(categories.clone())),
            ("zeros".into(), Attribute::Int(zeros)),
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
        let unknown = qnn.run(&[("x", &tensor(invalid))]);
        if zeros == 0 {
            let error = unknown.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("zeros=0 received an unknown category"),
                "{error}"
            );
        } else {
            assert_eq!(
                unknown.unwrap()[0].to_vec_f32(),
                expected([None, Some(3), None, Some(6), None, None])
            );
        }
        let known = qnn.run(&[("x", &tensor(valid))]).unwrap();
        assert_eq!(known[0].shape, [2, 3, width]);
        assert_eq!(
            known[0].to_vec_f32(),
            expected([Some(0), Some(3), Some(5), Some(6), Some(5), Some(5)])
        );
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 2);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_feature_vectorizer_assembles_declared_blocks_in_float32_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    let make_graph = |dtype, shapes: &[&[usize]], widths: &[i64], output_shape: &[usize]| {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let inputs: Vec<_> = shapes
            .iter()
            .enumerate()
            .map(|(i, shape)| {
                let id = add_val(&mut graph, &format!("x{i}"), dtype, shape);
                graph.add_input(id);
                Some(id)
            })
            .collect();
        let output = add_val(&mut graph, "y", DataType::Float32, output_shape);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "FeatureVectorizer", inputs, vec![output]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("inputdimensions".into(), Attribute::Ints(widths.to_vec()));
        graph.insert_node(node);
        graph
    };
    let run = |graph, inputs: &[(&str, &Tensor)]| {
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
        let output = session.run(inputs).unwrap();
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        output
    };

    let integer_graph = make_graph(
        DataType::Int32,
        &[&[2, 3], &[2, 1], &[2, 2]],
        &[2, 3, 2],
        &[2, 7],
    );
    let raw_i32 = |shape, values: &[i32]| {
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Int32, shape, &bytes).unwrap()
    };
    let a = raw_i32(vec![2, 3], &[16_777_217, -2, 999, 4, 5, 998]);
    let b = raw_i32(vec![2, 1], &[7, 8]);
    let c = raw_i32(vec![2, 2], &[10, 11, 12, 13]);
    let output = run(integer_graph.clone(), &[("x0", &a), ("x1", &b), ("x2", &c)]);
    assert_eq!(
        output[0].to_vec_f32(),
        [
            16_777_216.,
            -2.,
            7.,
            0.,
            0.,
            10.,
            11.,
            4.,
            5.,
            8.,
            0.,
            0.,
            12.,
            13.,
        ]
    );
    let wide_graph = make_graph(DataType::Int64, &[&[1, 3], &[1, 1]], &[2, 2], &[1, 4]);
    let midpoint = (1_i64 << 60) + (1_i64 << 36);
    let wide_tensor = |shape, values: &[i64]| {
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Int64, shape, &bytes).unwrap()
    };
    let a = wide_tensor(vec![1, 3], &[midpoint + 1, midpoint, 999]);
    let b = wide_tensor(vec![1, 1], &[i64::MIN + 1]);
    let output = run(wide_graph, &[("x0", &a), ("x1", &b)]);
    assert_eq!(
        output[0].to_vec_f32(),
        [
            ((1_i64 << 60) + (1_i64 << 37)) as f32,
            (1_i64 << 60) as f32,
            i64::MIN as f32,
            0.0,
        ]
    );
    let wide_float_graph = make_graph(DataType::Float64, &[&[3], &[1]], &[2, 2], &[1, 4]);
    let midpoint = 1.0 + 2.0f64.powi(-24);
    let wide_float = |values: &[f64]| {
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Float64, vec![values.len()], &bytes).unwrap()
    };
    let a = wide_float(&[midpoint.next_up(), midpoint, f64::NAN]);
    let b = wide_float(&[-2.0f64.powi(-160)]);
    let output = run(wide_float_graph, &[("x0", &a), ("x1", &b)]);
    assert_eq!(
        output[0].as_bytes(),
        [1.0f32.next_up(), 1.0, -0.0, 0.0]
            .map(f32::to_le_bytes)
            .concat()
    );
    for config in [
        QnnConfig::htp(),
        QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
    ] {
        let (runtime, _) = mock_runtime(config, false, false, false);
        let error = crate::lowering::lower_graph_candidates(&runtime, &integer_graph, None)
            .into_values()
            .next()
            .unwrap()
            .expect_err("FeatureVectorizer must not implicitly narrow");
        assert!(
            error.to_string().contains("user-provided precision"),
            "{error}"
        );
    }

    let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
    let shared = QnnSharedContext::new(runtime).unwrap();
    let parts = partition_graph(&shared, &integer_graph, None, false).unwrap();
    assert_eq!(parts.len(), 1);
    let _compiled = compile_partition(
        &shared,
        &integer_graph,
        None,
        &parts[0],
        "feature_blocks".into(),
    )
    .unwrap();
    let saved = QnnExecutionProvider::with_shared_context(shared, None)
        .save_context()
        .unwrap();
    let (_, _, graphs) = decode_mock_binary(&saved.data).unwrap();
    let ops = &graphs
        .iter()
        .find(|(name, _, _)| name == "feature_blocks")
        .unwrap()
        .2;
    assert!(
        ops.iter()
            .any(|op| op.op_type == "StridedSlice" && op.slice_ranges == [0, 2, 1, 0, 2, 1])
    );
    assert!(ops.iter().any(|op| op.op_type == "Pad"
        && op.pad_scheme == Some(QNN_OP_PAD_SCHEME_CONSTANT)
        && op.pad_amount == [0, 0, 0, 2]
        && op.pad_value.to_bits() == 0));
    assert!(ops.iter().any(|op| op.op_type == "Concat" && op.axis == 1));

    let bits = [0x8000_0000u32, 0x7fc0_0023, 0x3f80_0000];
    let a = Tensor::from_raw(
        DataType::Float32,
        vec![2],
        &bits[..2]
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let b = Tensor::from_raw(DataType::Float32, vec![1, 1], &bits[2].to_le_bytes()).unwrap();
    let graph = make_graph(DataType::Float32, &[&[2], &[1, 1]], &[2, 2], &[1, 4]);
    let output = run(graph, &[("x0", &a), ("x1", &b)]);
    assert_eq!(output[0].shape, [1, 4]);
    assert_eq!(
        output[0].as_bytes(),
        [bits[0], bits[1], bits[2], 0]
            .map(u32::to_le_bytes)
            .concat()
    );
}
