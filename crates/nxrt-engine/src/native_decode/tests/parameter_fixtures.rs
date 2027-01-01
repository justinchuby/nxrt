use super::*;

pub(super) fn request_static_decoder() -> NativeDecodeSession {
    request_static_decoder_from(tiny_decoder(false), &tiny_decoder_io(), false)
}

pub(super) fn request_static_decoder_from(
    session: InferenceSession,
    io: &DecoderAbi,
    expose_features: bool,
) -> NativeDecodeSession {
    let mut graph = session.graph().clone();
    let logits = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("logits"))
        .unwrap();
    let producer = graph.value(logits).producer().unwrap();
    let original = graph.create_value(DataType::Float32, graph.value(logits).shape().to_vec());
    let out_idx = graph
        .node(producer)
        .outputs()
        .iter()
        .position(|output| *output == Some(logits))
        .unwrap();
    graph.replace_output(producer, out_idx, Some(original));
    let conditioning =
        graph.create_named_value("explicit.conditioning", DataType::Float32, static_shape([]));
    graph.add_input(conditioning);
    // Conditioning changes the actual KV payload, and continuation logits
    // observe that history. This detects stale conditioning via numeric output,
    // not only via the adapter's cursor metadata.
    let kv_outputs = io.kv_outputs.as_ref().unwrap();
    let present_key = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some(kv_outputs[0].as_str()))
        .unwrap();
    let concat = graph.value(present_key).producer().unwrap();
    let current = graph.node(concat).inputs()[1].unwrap();
    let conditioned_current =
        graph.create_value(DataType::Float32, graph.value(current).shape().to_vec());
    insert_op(
        &mut graph,
        "Add",
        vec![current, conditioning],
        conditioned_current,
        &[],
    );
    for output in graph.outputs().to_vec() {
        if graph
            .value(output)
            .name
            .as_deref()
            .is_some_and(|name| kv_outputs.iter().any(|output| output == name))
        {
            let producer = graph.value(output).producer().unwrap();
            let mut node = graph.node(producer).clone();
            assert_eq!(node.op_type, "Concat");
            node.set_input(1, Some(conditioned_current));
            graph.replace_node(producer, node);
        }
    }
    let past_key = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| {
            graph.value(id).name.as_deref() == Some(io.kv_inputs.as_ref().unwrap()[0].as_str())
        })
        .unwrap();
    let history_sum = graph.create_value(DataType::Float32, static_shape([]));
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![past_key],
        history_sum,
        &[("keepdims", Attribute::Int(0))],
    );
    let conditioned_logits =
        graph.create_value(DataType::Float32, graph.value(logits).shape().to_vec());
    insert_op(
        &mut graph,
        "Add",
        vec![original, conditioning],
        conditioned_logits,
        &[],
    );
    insert_op(
        &mut graph,
        "Add",
        vec![conditioned_logits, history_sum],
        logits,
        &[],
    );
    if expose_features {
        let features = graph.create_named_value(
            "checkpoint_features",
            DataType::Float32,
            graph.value(logits).shape().to_vec(),
        );
        insert_op(&mut graph, "Identity", vec![logits], features, &[]);
        graph.add_output(features);
    }
    let mut native =
        NativeDecodeSession::from_session_with_io(InferenceSession::from_graph(graph).unwrap(), io)
            .unwrap();
    if expose_features {
        native.conditioning_outputs = Arc::from(["checkpoint_features".to_string()]);
    }
    // One live map, two retained boundaries, and their staged restore/forward
    // copies coexist in these request-conditioning fixtures.
    let state_scope = native.fixture_state_scope(6).unwrap();
    native.bind_semantic_payload_scope(state_scope).unwrap();
    native
}

pub(super) fn static_scalar(value: f32) -> NativeRequestInputValues {
    NativeRequestInputValues::new(vec![(
        "explicit.conditioning".into(),
        Tensor::from_f32(&[], &[value]).unwrap(),
    )])
}

pub(super) fn request_static_default_decoder() -> NativeDecodeSession {
    let original = request_static_decoder();
    let mut graph = original.session.graph().clone();
    drop(original);
    let input = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("explicit.conditioning"))
        .unwrap();
    graph.set_initializer(
        input,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            0_f32.to_le_bytes().to_vec(),
        ))),
    );
    let mut native = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(graph).unwrap(),
        &tiny_decoder_io(),
    )
    .unwrap();
    // One live map, two retained boundaries, and their staged restore/forward
    // copies coexist in these request-conditioning fixtures.
    let state_scope = native.fixture_state_scope(6).unwrap();
    native.bind_semantic_payload_scope(state_scope).unwrap();
    native
}

pub(super) fn automatic_parameter_decoder(
    stored_axes: &str,
    dtype: DataType,
    base: [f32; 4],
    provider: Option<Arc<dyn nxrt_ep_api::ExecutionProvider>>,
) -> NativeDecodeSession {
    use nxrt_ir::parameter_overlay::plan_parameter_overlays;
    let original = request_static_decoder();
    let mut graph = original.session.graph().clone();
    drop(original);
    let logits = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("logits"))
        .unwrap();
    let producer = graph.value(logits).producer().unwrap();
    let scalar = graph.create_value(DataType::Float32, graph.value(logits).shape().to_vec());
    let out_idx = graph
        .node(producer)
        .outputs()
        .iter()
        .position(|output| *output == Some(logits))
        .unwrap();
    graph.replace_output(producer, out_idx, Some(scalar));
    let two = graph.create_named_value("source.literal.two", DataType::Float32, static_shape([]));
    graph.set_initializer(
        two,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            2f32.to_le_bytes().to_vec(),
        ))),
    );
    let second = graph.create_value(DataType::Float32, graph.value(scalar).shape().to_vec());
    insert_op(&mut graph, "Mul", vec![scalar, two], second, &[]);
    let mut shape = graph.value(logits).shape().to_vec();
    *shape.last_mut().unwrap() = Dim::Static(2);
    graph.value_mut(logits).set_shape(shape.clone());
    let activation = graph.create_value(DataType::Float32, shape);
    insert_op(
        &mut graph,
        "Concat",
        vec![scalar, second],
        activation,
        &[("axis", Attribute::Int(2))],
    );
    let weight = graph.create_named_value("opaque.saved.matrix", dtype, static_shape([2, 2]));
    let values: [f32; 4] = if stored_axes == "out_in" {
        [base[0], base[2], base[1], base[3]]
    } else {
        base
    };
    graph.set_initializer(
        weight,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            vec![2, 2],
            if dtype == DataType::Float64 {
                values
                    .iter()
                    .flat_map(|v| f64::from(*v).to_le_bytes())
                    .collect()
            } else {
                tensor::f32_slice_to_dtype_bytes(dtype, &values).unwrap()
            },
        ))),
    );
    graph
        .value_mut(weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "explicit.source.axes".into(),
            value: stored_axes.into(),
        });
    graph
        .value_mut(weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "export.original.parameter".into(),
            value: "模块.投影.weight".into(),
        });
    let projection_weight = if stored_axes == "out_in" {
        let transposed = graph.create_value(dtype, static_shape([2, 2]));
        insert_op(
            &mut graph,
            "Transpose",
            vec![weight],
            transposed,
            &[("perm", Attribute::Ints(vec![1, 0]))],
        );
        transposed
    } else {
        weight
    };
    let activation = if dtype == DataType::Float32 {
        activation
    } else {
        let cast = graph.create_value(dtype, graph.value(activation).shape().to_vec());
        insert_op(
            &mut graph,
            "Cast",
            vec![activation],
            cast,
            &[("to", Attribute::Int(dtype as i64))],
        );
        cast
    };
    let projected = if dtype == DataType::Float32 {
        logits
    } else {
        graph.create_value(dtype, graph.value(logits).shape().to_vec())
    };
    insert_op(
        &mut graph,
        "MatMul",
        vec![activation, projection_weight],
        projected,
        &[],
    );
    if projected != logits {
        insert_op(
            &mut graph,
            "Cast",
            vec![projected],
            logits,
            &[("to", Attribute::Int(DataType::Float32 as i64))],
        );
    }

    let (graph, ports) = plan_parameter_overlays(graph, &["opaque.saved.matrix".into()])
        .unwrap()
        .lower()
        .unwrap()
        .into_parts();
    let session = if let Some(provider) = provider {
        InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            provider,
            None,
        )
        .unwrap()
    } else {
        InferenceSession::from_graph(graph).unwrap()
    };
    let mut native =
        NativeDecodeSession::from_session_with_io(session, &tiny_decoder_io()).unwrap();
    native.parameter_inputs = ports;
    native
}

pub(super) fn automatic_two_parameter_decoder(
    second_identity: &str,
    stored_axes: &str,
    dtype: DataType,
    base: [f32; 4],
    provider: Option<Arc<dyn nxrt_ep_api::ExecutionProvider>>,
) -> NativeDecodeSession {
    use nxrt_ir::parameter_overlay::plan_parameter_overlays;
    let original = request_static_decoder();
    let mut graph = original.session.graph().clone();
    drop(original);
    let logits = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("logits"))
        .unwrap();
    let producer = graph.value(logits).producer().unwrap();
    let scalar = graph.create_value(DataType::Float32, graph.value(logits).shape().to_vec());
    let out_idx = graph
        .node(producer)
        .outputs()
        .iter()
        .position(|output| *output == Some(logits))
        .unwrap();
    graph.replace_output(producer, out_idx, Some(scalar));
    let two = graph.create_named_value("source.literal.two", DataType::Float32, static_shape([]));
    graph.set_initializer(
        two,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            2f32.to_le_bytes().to_vec(),
        ))),
    );
    let second = graph.create_value(DataType::Float32, graph.value(scalar).shape().to_vec());
    insert_op(&mut graph, "Mul", vec![scalar, two], second, &[]);
    let mut shape = graph.value(logits).shape().to_vec();
    *shape.last_mut().unwrap() = Dim::Static(2);
    graph.value_mut(logits).set_shape(shape.clone());
    let activation = graph.create_value(DataType::Float32, shape);
    insert_op(
        &mut graph,
        "Concat",
        vec![scalar, second],
        activation,
        &[("axis", Attribute::Int(2))],
    );
    let weight = graph.create_named_value("opaque.saved.matrix", dtype, static_shape([2, 2]));
    let values: [f32; 4] = if stored_axes == "out_in" {
        [base[0], base[2], base[1], base[3]]
    } else {
        base
    };
    graph.set_initializer(
        weight,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            vec![2, 2],
            if dtype == DataType::Float64 {
                values
                    .iter()
                    .flat_map(|v| f64::from(*v).to_le_bytes())
                    .collect()
            } else {
                tensor::f32_slice_to_dtype_bytes(dtype, &values).unwrap()
            },
        ))),
    );
    graph
        .value_mut(weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "explicit.source.axes".into(),
            value: stored_axes.into(),
        });
    graph
        .value_mut(weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "export.original.parameter".into(),
            value: "模块.投影.weight".into(),
        });
    let projection_weight = if stored_axes == "out_in" {
        let transposed = graph.create_value(dtype, static_shape([2, 2]));
        insert_op(
            &mut graph,
            "Transpose",
            vec![weight],
            transposed,
            &[("perm", Attribute::Ints(vec![1, 0]))],
        );
        transposed
    } else {
        weight
    };
    let activation = if dtype == DataType::Float32 {
        activation
    } else {
        let cast = graph.create_value(dtype, graph.value(activation).shape().to_vec());
        insert_op(
            &mut graph,
            "Cast",
            vec![activation],
            cast,
            &[("to", Attribute::Int(dtype as i64))],
        );
        cast
    };
    let projected = if dtype == DataType::Float32 {
        logits
    } else {
        graph.create_value(dtype, graph.value(logits).shape().to_vec())
    };
    insert_op(
        &mut graph,
        "MatMul",
        vec![activation, projection_weight],
        projected,
        &[],
    );
    if projected != logits {
        insert_op(
            &mut graph,
            "Cast",
            vec![projected],
            logits,
            &[("to", Attribute::Int(DataType::Float32 as i64))],
        );
    }

    // The second physical target is an ordinary identity projection with its
    // own retained source provenance. Both targets execute in the same graph.
    let first_output = graph.create_value(dtype, graph.value(projected).shape().to_vec());
    let producer = graph.value(projected).producer().unwrap();
    let out_idx = graph
        .node(producer)
        .outputs()
        .iter()
        .position(|output| *output == Some(projected))
        .unwrap();
    graph.replace_output(producer, out_idx, Some(first_output));
    let second_weight =
        graph.create_named_value("second.opaque.matrix", dtype, static_shape([2, 2]));
    graph.set_initializer(
        second_weight,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            vec![2, 2],
            tensor::f32_slice_to_dtype_bytes(dtype, &[1., 0., 0., 1.]).unwrap(),
        ))),
    );
    graph
        .value_mut(second_weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "export.original.parameter".into(),
            value: second_identity.into(),
        });
    graph
        .value_mut(second_weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "explicit.source.axes".into(),
            value: "in_out".into(),
        });
    insert_op(
        &mut graph,
        "MatMul",
        vec![first_output, second_weight],
        projected,
        &[],
    );
    let (graph, ports) = plan_parameter_overlays(
        graph,
        &["opaque.saved.matrix".into(), "second.opaque.matrix".into()],
    )
    .unwrap()
    .lower()
    .unwrap()
    .into_parts();
    let session = if let Some(provider) = provider {
        InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            provider,
            None,
        )
        .unwrap()
    } else {
        InferenceSession::from_graph(graph).unwrap()
    };
    let mut native =
        NativeDecodeSession::from_session_with_io(session, &tiny_decoder_io()).unwrap();
    native.parameter_inputs = ports;
    native
}
