use super::*;

#[test]
fn producer_backed_initializer_defaults_never_freeze_runtime_operands() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([1, 5]));
    graph.add_input(x);
    let scale = graph.create_named_value("scale", DataType::Float64, static_shape([1]));
    graph.set_initializer(
        scale,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float64,
                vec![1],
                2.0f64.to_le_bytes().to_vec(),
            )
            .into(),
        ),
    );
    let a = graph.create_named_value("a", DataType::Float64, static_shape([1, 5]));
    graph.set_initializer(
        a,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float64,
                vec![1, 5],
                [0u8; 8].repeat(5),
            )
            .into(),
        ),
    );
    let b = graph.create_named_value("b", DataType::Float64, static_shape([5, 7]));
    graph.set_initializer(
        b,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float64,
                vec![5, 7],
                [1.0f64.to_le_bytes(); 35].concat(),
            )
            .into(),
        ),
    );
    let y = graph.create_named_value("y", DataType::Float64, static_shape([1, 7]));
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(x), Some(scale)],
        vec![a],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for (value, want) in [(1.0f64, 10.0f64), (2.0, 20.0)] {
        let input = Tensor::from_raw(
            DataType::Float64,
            vec![1, 5],
            &[value.to_le_bytes(); 5].concat(),
        )
        .unwrap();
        let outputs = executor.run(&[("x", &input)]).unwrap();
        assert_eq!(
            outputs[0].as_bytes(),
            [want.to_le_bytes(); 7].concat(),
            "producer-backed default storage must not become a cached immutable operand"
        );
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn symbolic_cpu_session_prepares_constants_at_load_with_own_retention_policy() {
    for admitted in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let batch = graph.create_symbol(None);
        let x = graph.create_named_value(
            "x",
            DataType::Float32,
            vec![Dim::Symbolic(batch), Dim::Static(5)],
        );
        let b = graph.create_named_value("b", DataType::Float16, static_shape([5, 7]));
        let y = graph.create_named_value(
            "y",
            DataType::Float32,
            vec![Dim::Symbolic(batch), Dim::Static(7)],
        );
        graph.set_initializer(
            b,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float16,
                    vec![5, 7],
                    [0u8, 0x3c].repeat(35),
                )
                .into(),
            ),
        );
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(b)],
            vec![y],
        ));
        let cpu = CpuExecutionProvider::initialized_with_resources(
            nxrt_ep_cpu::CpuMemoryResources::default()
                .with_cache_retention(nxrt_ep_cpu::CpuCacheRetention::new(admitted)),
        )
        .unwrap();
        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            Arc::new(cpu),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        assert!(executor.has_symbols);
        assert_eq!(
            executor.cache.stats().entries,
            0,
            "activation specialization must still wait for the request"
        );
        assert_eq!(
            executor.cache.constant_states.len(),
            usize::from(admitted),
            "constant warming must already obey this provider's verdict at load"
        );
        for rows in [1usize, 2, 1] {
            let input = Tensor::from_f32(&[rows, 5], &vec![1.; rows * 5]).unwrap();
            let output = executor.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].to_vec_f32(), vec![5.; rows * 7]);
            assert_eq!(executor.cache.constant_states.len(), usize::from(admitted));
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn static_constant_preparation_never_caches_producer_backed_initializer_defaults() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 5]));
    let source = graph.create_named_value("source", DataType::Float16, static_shape([5, 7]));
    let b = graph.create_named_value("b", DataType::Float16, static_shape([5, 7]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 7]));
    for (value, bits) in [(source, [0u8, 0x3c]), (b, [0u8, 0x34])] {
        graph.set_initializer(
            value,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float16,
                    vec![5, 7],
                    bits.repeat(35),
                )
                .into(),
            ),
        );
    }
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(source)],
        vec![b],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(x), Some(b)],
        vec![y],
    ));
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(executor.cache.constant_states.is_empty());
    let input = Tensor::from_f32(&[1, 5], &[1.; 5]).unwrap();
    let actual = executor.run(&[("x", &input)]).unwrap();
    assert_eq!(
        actual[0].to_vec_f32(),
        vec![5.; 7],
        "Identity must replace the defaults before MatMul; warming the writable default would return stale rows"
    );
}

#[test]
fn configured_cpu_fallback_is_used_and_non_cpu_fallback_is_rejected() {
    let make_graph = || {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);
        let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        graph
    };
    let cuda: Arc<dyn ExecutionProvider> = Arc::new(
        WeightDeliveryEp::with_device(
            false,
            Arc::new(std::sync::Mutex::new(Vec::new())),
            nxrt_ir::DeviceId::cuda(0),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        )
        .with_candidate_recovery(),
    );
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            nxrt_ep_cpu::CpuMemoryResources::default()
                .with_cache_retention(nxrt_ep_cpu::CpuCacheRetention::new(false)),
        )
        .unwrap(),
    );
    let mut exec = crate::session_build::build_with_policy(
        make_graph(),
        Arc::new(WeightStore::new()),
        Arc::clone(&cuda),
        false,
        false,
        Some(Arc::clone(&cpu)),
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(
        Arc::ptr_eq(&exec.ep, &cpu),
        "fallback must use the exact configured provider and its resources"
    );
    assert!(Arc::ptr_eq(exec.fallback_ep.as_ref().unwrap(), &cpu));
    let input = Tensor::from_f32(&[1], &[-3.0]).unwrap();
    let result = exec.run(&[("x", &input)]).unwrap();
    assert_eq!(result[0].to_vec_f32(), vec![0.0]);
    let mut child = test_child_executor(
        "configured-fallback-child",
        make_graph(),
        exec.graph.opset_imports().clone(),
        Arc::clone(&cuda),
        Some(Arc::clone(&cpu)),
    )
    .unwrap();
    let child_output = child.run(&[&input], &HashMap::new()).unwrap();
    assert_eq!(child_output[0].to_vec_f32(), vec![0.0]);
    assert!(Arc::ptr_eq(&child.compiled[0].direct().ep, &cpu));
    assert!(Arc::ptr_eq(
        child.compiled[0].direct().fallback_ep.as_ref().unwrap(),
        &cpu
    ));
    let error = crate::session_build::build_with_policy(
        make_graph(),
        Arc::new(WeightStore::new()),
        Arc::clone(&cuda),
        false,
        false,
        Some(cuda),
        None,
        &Default::default(),
    )
    .err()
    .unwrap();
    assert!(matches!(
        error,
        RuntimeError::InvalidFallbackProvider { .. }
    ));
    let message = error.to_string();
    assert!(
        message.contains("fallback_execution_provider") && message.contains("CPU provider"),
        "{message}"
    );
}

#[test]
fn cuda_decline_warns_and_falls_back_to_cpu_unless_strict() {
    let graph = || {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Static(1)]);
        let output = graph.create_named_value("output", DataType::Float32, vec![Dim::Static(1)]);
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![output],
        ));
        graph
    };
    let cuda_ep = || {
        Arc::new(
            WeightDeliveryEp::with_device(
                false,
                Arc::new(std::sync::Mutex::new(Vec::new())),
                nxrt_ir::DeviceId::cuda(0),
                Arc::new(AtomicUsize::new(0)),
                Arc::new(AtomicUsize::new(0)),
            )
            .with_candidate_recovery(),
        ) as Arc<dyn ExecutionProvider>
    };

    let exec = crate::session_build::build_with_cuda_requirement(
        graph(),
        Arc::new(WeightStore::new()),
        cuda_ep(),
        false,
        None,
        &Default::default(),
    )
    .expect("default CUDA decline must use the CPU fallback");
    assert_eq!(exec.device_id().device_type, DeviceType::Cpu);
    let report = exec
        .execution_provider_fallback_report()
        .expect("fallback must remain observable");
    assert_eq!(report.assigned_node_count, 1);
    assert_eq!(report.assigned_ops, ["ai.onnx::Relu"]);
    assert_eq!(report.declines.len(), 1);
    assert_eq!(report.declines[0].op_type, "Relu");
    assert!(report.declines[0].reason.contains("intentionally declines"));

    let strict = crate::session_build::build_with_cuda_requirement(
        graph(),
        Arc::new(WeightStore::new()),
        cuda_ep(),
        true,
        None,
        &Default::default(),
    )
    .err()
    .expect("strict CUDA must reject CPU fallback");
    assert!(
        strict
            .to_string()
            .contains("SessionRuntimePolicy::require_cuda"),
        "{strict}"
    );
}
