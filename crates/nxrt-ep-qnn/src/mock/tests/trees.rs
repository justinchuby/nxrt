use super::*;

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_tree_aggregation_preserves_sparse_targets_and_rounding_on_qnn() {
    use nxrt_session::{InferenceSession, Tensor};

    for (dtype, config, extreme) in [
        (DataType::Float16, QnnConfig::htp(), half::f16::MAX.to_f32()),
        (DataType::Float32, QnnConfig::gpu(), f32::MAX),
    ] {
        let encode = |values: &[f32]| -> Vec<u8> {
            if dtype == DataType::Float16 {
                values
                    .iter()
                    .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                    .collect()
            } else {
                values.iter().flat_map(|v| v.to_le_bytes()).collect()
            }
        };
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 5);
        let x = add_val(&mut graph, "x", dtype, &[2, 1]);
        let y = add_val(&mut graph, "y", dtype, &[2, 2]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
        tree.set_domain("ai.onnx.ml");
        tree.attributes
            .insert("n_targets".into(), Attribute::Int(2));
        for (name, data) in [
            ("tree_roots", vec![0, 1, 2]),
            ("nodes_featureids", vec![0, 0, 0]),
            ("nodes_truenodeids", vec![0, 2, 3]),
            ("nodes_falsenodeids", vec![1, 2, 4]),
            ("nodes_trueleafs", vec![1; 3]),
            ("nodes_falseleafs", vec![1; 3]),
            ("leaf_targetids", vec![0, 0, 0, 1, 1]),
        ] {
            tree.attributes.insert(name.into(), Attribute::Ints(data));
        }
        tree.attributes.insert(
            "nodes_modes".into(),
            Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![3], vec![0; 3])),
        );
        for (name, values) in [
            ("nodes_splits", &[0.0, 0.0, 0.0][..]),
            ("leaf_weights", &[-0.0, 2.0, 0.0, f32::NAN, -3.0][..]),
        ] {
            tree.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(
                    dtype,
                    vec![values.len()],
                    encode(values),
                )),
            );
        }
        let id = graph.insert_node(tree);
        let x = Tensor::from_raw(dtype, vec![2, 1], &encode(&[-1.0, 1.0])).unwrap();
        for (aggregate, expected) in [
            (0, [0.0, -2.0, 0.5, -1.5]),
            (2, [-0.0, extreme, 0.0, -3.0]),
            (3, [-0.0, -extreme, 2.0, -3.0]),
        ] {
            let mut graph = graph.clone();
            graph
                .node_mut(id)
                .attributes_mut()
                .insert("aggregate_function".into(), Attribute::Int(aggregate));
            if aggregate == 0 {
                let mut tree = graph.node_mut(id);
                tree.attributes_mut()
                    .insert("tree_roots".into(), Attribute::Ints(vec![0, 1, 2, 2]));
                tree.attributes_mut().insert(
                    "leaf_weights".into(),
                    Attribute::Tensor(TensorData::from_raw(
                        dtype,
                        vec![5],
                        encode(&[-0.0, 2.0, 0.0, -4.0, -3.0]),
                    )),
                );
            }
            let mut cpu = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap();
            let (runtime, telemetry) = mock_runtime(config.clone(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(config.backend),
            );
            let output = session.run(&[("x", &x)]).unwrap();
            assert_eq!(
                output[0].as_bytes(),
                encode(&expected),
                "{aggregate} {dtype:?}"
            );
            assert_eq!(
                output[0].as_bytes(),
                cpu.run(&[("x", &x)]).unwrap()[0].as_bytes()
            );
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_tree_average_keeps_wide_votes_and_rounds_each_root_on_adreno() {
    use nxrt_session::InferenceSession;

    for dtype in [DataType::Float16, DataType::Float32] {
        let (graph, input, expected) = super::super::tree_average::average_fixture(dtype);
        let mut cpu = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .device(nxrt_session::DevicePreference::Cpu)
            .build()
            .unwrap();
        assert_eq!(cpu.run(&[("x", &input)]).unwrap()[0].as_bytes(), expected);
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert!(session.execution_provider_fallback_report().is_none());
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].shape, [3, 2]);
        assert_eq!(output[0].as_bytes(), expected, "{dtype:?}");
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_tree_ensemble_routes_membership_and_missing_in_fp16_on_qnn_htp() {
    use nxrt_session::{InferenceSession, Tensor};

    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 5);
    let x = add_val(&mut graph, "x", DataType::Float16, &[4, 1]);
    let y = add_val(&mut graph, "y", DataType::Float16, &[4, 1]);
    graph.add_input(x);
    graph.add_output(y);
    let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    tree.attributes
        .insert("n_targets".into(), Attribute::Int(1));
    for (name, data) in [
        ("tree_roots", vec![0]),
        ("nodes_featureids", vec![0]),
        ("nodes_truenodeids", vec![0]),
        ("nodes_falsenodeids", vec![1]),
        ("nodes_trueleafs", vec![1]),
        ("nodes_falseleafs", vec![1]),
        ("nodes_missing_value_tracks_true", vec![1]),
        ("leaf_targetids", vec![0, 0]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![1], vec![6])),
    );
    let bytes = |values: &[f32]| {
        values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    for (name, data) in [
        ("nodes_splits", &[f32::NAN][..]),
        ("membership_values", &[0.0, 4.0, f32::NAN][..]),
        ("leaf_weights", &[5.0, -3.0][..]),
    ] {
        tree.attributes.insert(
            name.into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float16,
                vec![data.len()],
                bytes(data),
            )),
        );
    }
    let id = graph.insert_node(tree);
    let (runtime, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
    let provider = Arc::new(QnnExecutionProvider::with_shared_context(
        QnnSharedContext::new(runtime).unwrap(),
        None,
    ));
    let input = Tensor::from_raw(
        DataType::Float16,
        vec![4, 1],
        &bytes(&[-0.0, 1.0, 4.0, f32::NAN]),
    )
    .unwrap();
    for transform in [0, 1, 2] {
        let mut graph = graph.clone();
        graph
            .node_mut(id)
            .attributes_mut()
            .insert("post_transform".into(), Attribute::Int(transform));
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(provider.clone())
            .build()
            .unwrap();
        let partition = session.graph().nodes().values().next().unwrap();
        assert_eq!(
            crate::compiled_qnn_backend(partition),
            Some(QnnBackendKind::Htp)
        );
        let result = session.run(&[("x", &input)]).unwrap();
        let expected = [5.0f32, -3.0, 5.0, 5.0].map(|s| match transform {
            1 => 1.0,
            2 => 1.0 / (1.0 + (-s).exp()),
            _ => s,
        });
        assert_eq!(result[0].as_bytes(), bytes(&expected));
    }
    assert_eq!(telemetry.lock().unwrap().graphs_executed, 3);
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn legacy_add_converts_and_executes_on_exclusive_qnn_backends() {
    use nxrt_session::{InferenceSession, Tensor};

    let mut graph = Graph::new();
    graph.set_opset_import("", 6);
    let x = add_val(&mut graph, "x", DataType::Float32, &[2, 2]);
    let bias = add_f32_initializer(&mut graph, "bias", &[2], &[1.0, -2.0]);
    let y = add_val(&mut graph, "y", DataType::Float32, &[2, 2]);
    graph.add_input(x);
    graph.add_output(y);
    let add = add_op(&mut graph, "Add", vec![Some(x), Some(bias)], vec![Some(y)]);
    graph
        .node_mut(add)
        .attributes_mut()
        .insert("broadcast".into(), Attribute::Int(1));
    let input = Tensor::from_f32(&[2, 2], &[3.0, 4.0, -5.0, 6.0]).unwrap();

    for config in [QnnConfig::htp(), QnnConfig::gpu()] {
        let backend = config.backend;
        let (runtime, telemetry) = mock_runtime(config, false, false, false);
        let ep = QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime).unwrap(),
            None,
        );
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .execution_provider(Arc::new(ep))
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import(""), Some(29));
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(backend)
        );
        let result = session.run(&[("x", &input)]).unwrap();
        assert_eq!(result[0].to_vec_f32(), [4.0, 2.0, -4.0, 4.0]);
        let observed = telemetry.lock().unwrap();
        assert_eq!(observed.ops_added, ["ElementWiseAdd"]);
        assert_eq!(observed.graphs_finalized, 1, "preflight must not compile");
        assert_eq!(observed.graphs_executed, 1);
    }
}

#[test]
fn broadcast_uses_vector_encoding_only_for_immutable_scalar_inputs() {
    use crate::lowering::{LoweredTensor, lower_standard_node};

    let mut graph = Graph::new();
    graph.ensure_opset_import("", 29);
    let x = add_val(&mut graph, "x", DataType::Float32, &[2, 3]);
    let bias = add_f32_initializer(&mut graph, "bias", &[], &[2.0]);
    let y = add_val(&mut graph, "y", DataType::Float32, &[2, 3]);
    let add = add_op(&mut graph, "Add", vec![Some(x), Some(bias)], vec![Some(y)]);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);

    let lower = |graph: &Graph| {
        lower_standard_node(&QnnConfig::htp(), graph, graph.node(add), None).unwrap()
    };
    assert!(matches!(
        &lower(&graph).ops[0].inputs[1],
        LoweredTensor::StaticConstant { dims, bytes, .. }
            if dims == &[1] && bytes.as_slice() == 2.0f32.to_le_bytes()
    ));
    graph.add_input(bias);
    assert!(matches!(
        &lower(&graph).ops[0].inputs[1],
        LoweredTensor::OnnxValue { value_id, dims, .. }
            if *value_id == bias && dims.is_empty()
    ));
}

#[test]
fn preserve_float32_keeps_fp16_partitions_and_declines_float32() {
    let config = QnnConfig::htp()
        .with_htp(|htp| htp.precision = crate::config::HtpPrecision::PreserveFloat32);
    let (runtime, _) = mock_runtime(config, false, false, false);
    let shared = QnnSharedContext::new(runtime).unwrap();
    for dtype in [DataType::Float16, DataType::Float32] {
        let mut graph = Graph::new();
        graph.ensure_opset_import("", 29);
        let x = add_val(&mut graph, "x", dtype, &[2, 3]);
        let y = add_val(&mut graph, "y", dtype, &[2, 3]);
        add_op(&mut graph, "Sigmoid", vec![Some(x)], vec![Some(y)]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        if dtype == DataType::Float32 {
            assert!(
                partition_graph(&shared, &graph, None, true)
                    .unwrap()
                    .is_empty()
            );
            let err = partition_graph(&shared, &graph, None, false).unwrap_err();
            assert!(err.to_string().contains("PreserveFloat32"), "{err}");
        } else {
            let parts = partition_graph(&shared, &graph, None, false).unwrap();
            assert_eq!(parts.len(), 1);
            assert_eq!(parts[0].node_ids.len(), 1);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession with CPU thread pool")]
fn preserve_float32_keeps_the_cpu_weight_program() {
    use crate::config::HtpPrecision;

    let mut graph = Graph::new();
    graph.ensure_opset_import("", 29);
    let x = add_val(&mut graph, "x", DataType::Float32, &[4]);
    let w = add_f32_initializer(&mut graph, "w", &[4], &[1.0, -2.0, 4.0, -8.0]);
    let weight = (0..4).fold(w, |input, index| {
        let output = add_val(
            &mut graph,
            &format!("weight_{index}"),
            DataType::Float32,
            &[4],
        );
        add_op(
            &mut graph,
            "Reciprocal",
            vec![Some(input)],
            vec![Some(output)],
        );
        output
    });
    let sum = add_val(&mut graph, "sum", DataType::Float32, &[4]);
    let output = add_val(&mut graph, "output", DataType::Float32, &[4]);
    add_op(
        &mut graph,
        "Add",
        vec![Some(x), Some(weight)],
        vec![Some(sum)],
    );
    add_op(
        &mut graph,
        "Mul",
        vec![Some(sum), Some(x)],
        vec![Some(output)],
    );
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![output]);
    let x = nxrt_session::Tensor::from_f32(&[4], &[2.0; 4]).unwrap();

    for (precision, gpu_first, shared) in [
        (HtpPrecision::Default, false, false),
        (HtpPrecision::Default, false, true),
        (HtpPrecision::PreserveFloat32, false, false),
        (HtpPrecision::PreserveFloat32, true, false),
    ] {
        let config = QnnConfig::htp().with_htp(|htp| htp.precision = precision);
        let (runtime, htp_telemetry) = mock_runtime(config, false, false, false);
        let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
        let htp = QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime).unwrap(),
            None,
        )
        .with_host_fallback(cpu)
        .unwrap();
        let provider = if gpu_first {
            let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
            QnnExecutionProvider::with_shared_context(QnnSharedContext::new(runtime).unwrap(), None)
                .with_host_fallback(Arc::new(htp))
                .unwrap()
        } else {
            htp
        };
        let mut candidate = graph.clone();
        if shared {
            // The same derived weight also feeds an unclaimed CPU reader.
            let extra = add_val(&mut candidate, "extra", DataType::Float32, &[4]);
            add_op(
                &mut candidate,
                "Reciprocal",
                vec![Some(weight)],
                vec![Some(extra)],
            );
            candidate.set_outputs(vec![output, extra]);
        }
        let mut session = nxrt_session::SessionBuilder::new()
            .execution_provider(Arc::new(provider))
            .model_graph(candidate, Arc::new(nxrt_loader::WeightStore::default()))
            .build()
            .unwrap();
        let kept = session
            .graph()
            .nodes()
            .values()
            .filter(|node| node.op_type == "Reciprocal")
            .count();
        let preserve = precision == HtpPrecision::PreserveFloat32;
        assert_eq!(
            kept,
            if shared {
                5
            } else if preserve {
                4
            } else {
                0
            },
            "{precision:?}, gpu_first={gpu_first}"
        );
        let outputs = session.run(&[("x", &x)]).unwrap();
        if shared {
            assert_eq!(outputs[1].to_vec_f32(), [1.0, -0.5, 0.25, -0.125]);
        }
        assert_eq!(outputs[0].to_vec_f32(), [6.0, 0.0, 12.0, -12.0]);
        assert_eq!(
            htp_telemetry.lock().unwrap().graphs_executed,
            usize::from(!preserve)
        );
    }
}

#[test]
fn htp_lifecycle_burst_dcvs_and_graceful_teardown() {
    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
    assert!(rt.has_htp_perf_vote());
    assert_eq!(rt.build_id(), Some("qairt-mock-2.53.0"));
    {
        let t = tel.lock().unwrap();
        assert_eq!(t.backend_created, 1);
        assert_eq!(t.device_created, 1);
        assert_eq!(t.perf_power_config_created, 1);
        assert_eq!(t.perf_power_config_set, 1);
        let dcvs = t.last_dcvs_v3.expect("burst DCVS v3 voted");
        assert_eq!(
            dcvs.busVoltageCornerTarget,
            crate::ffi::DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER
        );
        assert_eq!(
            dcvs.coreVoltageCornerTarget,
            crate::ffi::DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER
        );
        assert_eq!(dcvs.sleepDisable, 1);
        assert_eq!(t.last_rpc_polling_time, Some(9999));
    }

    let ctx = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
    assert_eq!(tel.lock().unwrap().htp_weight_sharing_flag_seen, Some(true));

    // Register and deregister a mock ION memory handle (`QnnMem_register` / `deRegister`).
    let mem = unsafe {
        RegisteredQnnMem::register_ion(
            Arc::clone(&rt),
            ctx.raw_context_handle(),
            vec![1, 16],
            QNN_DATATYPE_FLOAT_32,
            7,
            None,
        )
    }
    .unwrap();
    assert_eq!(tel.lock().unwrap().mem_registered, 1);
    drop(mem);
    assert_eq!(tel.lock().unwrap().mem_deregistered, 1);

    // Drop context before runtime -> clean teardown order.
    drop(ctx);
    assert_eq!(tel.lock().unwrap().context_freed, 1);
    drop(rt);
    let t = tel.lock().unwrap();
    assert_eq!(t.perf_power_config_destroyed, 1);
    assert_eq!(t.device_freed, 1);
    assert_eq!(t.backend_freed, 1);
}
