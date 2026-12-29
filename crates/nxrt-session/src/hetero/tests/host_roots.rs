use super::*;

#[test]
fn ordered_host_root_uses_next_candidate_after_decline_but_not_after_failure() {
    let graph = build_chain(&["Relu"]);
    for (legacy_wins, failure) in [
        (false, None),
        (false, Some("accepted ordered Host root failed to compile")),
        (true, None),
    ] {
        let probes: [_; 3] = std::array::from_fn(|_| Arc::new(AtomicUsize::new(0)));
        let mut first = if legacy_wins {
            AcceleratorEp::claim_only(vec!["Relu"])
        } else {
            AcceleratorEp::new(vec!["Neg"])
        };
        let first_device = first.device_id();
        first.host_root_probes = Some(probes[0].clone());
        let mut second = AcceleratorEp::new(vec!["Relu"]);
        second.device = DeviceId::cpu();
        second.host_root_probes = Some(probes[1].clone());
        second.host_root_failure = failure;
        second.must_not_probe.push("Relu");
        let second: Arc<dyn ExecutionProvider> = Arc::new(second);
        let mut last = AcceleratorEp::new(vec!["Relu"]);
        last.host_root_probes = Some(probes[2].clone());
        last.must_not_probe.push("Relu");
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(first))
                    .then(second.clone())
                    .then(Arc::new(last)),
            )
            .build();
        if let Some(reason) = failure {
            let Err(error) = result else {
                panic!("an accepted Host root failure must not try another provider");
            };
            assert!(error.to_string().contains(reason), "{error}");
        } else {
            let mut session = result.unwrap();
            assert_eq!(session.exec.adopted_native_host_program(), !legacy_wins);
            assert_eq!(
                Arc::ptr_eq(session.exec.allocation_provider(), &second),
                !legacy_wins
            );
            assert_eq!(
                session.device_id(),
                if legacy_wins {
                    first_device
                } else {
                    DeviceId::cpu()
                }
            );
            let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [0., 2., 0., 4.]
            );
        }
        assert_eq!(
            probes.map(|probe| probe.load(Ordering::Relaxed)),
            [1, usize::from(!legacy_wins), 0],
        );
    }
}

#[test]
fn ordered_host_root_does_not_bypass_the_candidates_port_or_device_contract() {
    for mutable_default in [false, true] {
        let mut graph = build_chain(&["Relu"]);
        let probes = Arc::new(AtomicUsize::new(0));
        let mut candidate = AcceleratorEp::new(vec!["Relu"]);
        candidate.host_root_probes = Some(probes.clone());
        if mutable_default {
            graph.set_initializer(graph.inputs()[0], inline_f32(&[4], &[1.; 4]));
            candidate.device = DeviceId::cpu();
            candidate.reject_initializer_defaults = true;
        }
        let Err(error) = crate::InferenceSession::builder()
            .model_graph(graph, weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(candidate)).then(cpu_slot(1).provider),
            )
            .build()
        else {
            panic!("an ordered Host root must respect the selected candidate's admission");
        };
        let reason = if mutable_default {
            "does not declare overridable initializer input support"
        } else {
            "offered a Host root on"
        };
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(
            probes.load(Ordering::Relaxed),
            usize::from(!mutable_default)
        );
    }
}

#[test]
fn malformed_authored_cpu_root_keeps_the_ordinary_operator_diagnostic() {
    let mut graph = build_chain(&["Relu"]);
    graph.insert_node(Node::new(
        NodeId(0),
        "UnregisteredFixtureOp",
        vec![Some(graph.inputs()[0])],
        vec![ValueId(u32::MAX)],
    ));
    let error = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .build()
        .err()
        .expect("malformed source cannot be adopted as a root program");
    assert!(
        matches!(&error, SessionError::UnsupportedOp { op_type, .. } if op_type == "UnregisteredFixtureOp"),
        "{error}"
    );
}

#[test]
fn authored_cpu_root_preserves_optional_ml_versions() {
    let mut graph = build_chain(&["Abs"]);
    graph.set_opset_import("", 13);
    graph.set_opset_import("ai.onnx.ml", 1);
    let y = graph.create_named_value("scaled", DataType::Float32, static_shape([4]));
    let mut scaler = Node::new(NodeId(0), "Scaler", vec![Some(graph.outputs()[0])], vec![y]);
    scaler.set_domain("ai.onnx.ml");
    scaler
        .attributes
        .insert("scale".into(), Attribute::Floats(vec![2.]));
    graph.insert_node(scaler);
    graph.set_outputs(vec![y]);
    {
        let ml_opset = 5;
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .build()
            .unwrap();
        assert!(session.exec.adopted_native_host_program());
        assert_eq!(session.graph().opset_import(""), Some(29));
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(ml_opset));
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [2., 4., 6., 8.]
        );
    }
}

#[test]
fn automatic_memory_cpu_compiles_complete_roots_without_changing_defaults() {
    let mut graph = Graph::new();
    graph.ir_version = Some(8);
    graph.set_opset_import("", 13);
    let n = graph.intern_symbol("rows");
    let [x, weight, sum] = ["x", "weight", "sum"]
        .map(|name| graph.create_named_value(name, DataType::Float32, vec![n.into()]));
    graph.set_inputs(vec![x, weight]);
    graph.add_output(sum);
    graph.set_initializer(weight, inline_f32(&[2], &[2., 3.]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(weight)],
        vec![sum],
    ));
    let mut split = graph.clone();
    let neg = split.create_named_value("neg", DataType::Float32, vec![n.into()]);
    split.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![neg]));
    split.add_output(neg);
    let mut forwarding = graph.clone();
    let constant = forwarding.create_named_value("constant", DataType::Float32, static_shape([1]));
    forwarding.set_initializer(constant, inline_f32(&[1], &[11.]));
    forwarding.set_outputs(vec![x, sum, weight, constant]);

    let short = Tensor::from_f32(&[2], &[0., 1.]).unwrap();
    let long = Tensor::from_f32(&[3], &[4., 5., 6.]).unwrap();
    let override_weight = Tensor::from_f32(&[3], &[1., 10., 100.]).unwrap();
    let cpu_builder = || crate::InferenceSession::builder().device(crate::DevicePreference::Cpu);
    for (graph, forwards) in [(graph, false), (split, false), (forwarding, true)] {
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
        let weights = Arc::new(nxrt_loader::WeightStore::new());
        let bound = cpu_builder()
            .model_graph(graph.clone(), weights.clone())
            .build()
            .unwrap();
        assert!(Arc::ptr_eq(bound.initializer_store(), &weights));
        let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
        let configured = crate::InferenceSession::from_graph_with_provider(
            graph.clone(),
            weights.clone(),
            Path::new("."),
            cpu.clone(),
            None,
        )
        .unwrap();
        fn linked_cpu(provider: &dyn ExecutionProvider) -> &CpuExecutionProvider {
            provider
                .as_any()
                .and_then(|provider| provider.downcast_ref::<CpuExecutionProvider>())
                .unwrap()
        }
        let configured_from_bytes = cpu_builder()
            .model_bytes(bytes.clone())
            .execution_provider(cpu.clone())
            .build()
            .unwrap();
        let with_fallback = |fallback| {
            crate::InferenceSession::from_graph_with_provider(
                graph.clone(),
                weights.clone(),
                Path::new("."),
                cpu.clone(),
                Some(fallback),
            )
            .unwrap()
        };
        let mut same_fallback = with_fallback(cpu.clone());
        let mut separate_fallback =
            with_fallback(crate::session_build::auto_detect_cpu_ep().unwrap());
        // Both selected paths may share the frozen source, even though only
        // the identical fallback allowed complete root adoption.
        for parent in [&mut same_fallback, &mut separate_fallback] {
            parent.enable_verify_sibling().unwrap();
            let verify = parent.verify_exec.as_mut().unwrap();
            assert!(std::ptr::eq(verify.graph(), parent.exec.graph()));
            assert_eq!(
                verify.adopted_native_host_program(),
                parent.exec.adopted_native_host_program()
            );
            let outputs = verify
                .run(&[("x", &long), ("weight", &override_weight)])
                .unwrap();
            assert_eq!(outputs[usize::from(forwards)].to_vec_f32(), [5., 15., 106.]);
            let defaults = parent.run(&[("x", &short)]).unwrap();
            assert_eq!(defaults[usize::from(forwards)].to_vec_f32(), [2., 4.]);
            let outputs = parent
                .verify_exec
                .as_mut()
                .unwrap()
                .run(&[("x", &short)])
                .unwrap();
            assert_eq!(outputs[usize::from(forwards)].to_vec_f32(), [2., 4.]);
        }
        assert!(Arc::ptr_eq(same_fallback.exec.allocation_provider(), &cpu));
        let uninitialized = Arc::new(CpuExecutionProvider::new().unwrap());
        let uninitialized_direct = crate::InferenceSession::from_graph_with_provider(
            graph.clone(),
            weights,
            Path::new("."),
            uninitialized.clone(),
            None,
        )
        .unwrap();
        assert!(
            linked_cpu(configured.exec.memory_owner())
                .shares_host_allocation_context(linked_cpu(cpu.as_ref()))
        );
        assert!(
            linked_cpu(configured_from_bytes.exec.memory_owner())
                .shares_host_allocation_context(linked_cpu(cpu.as_ref()))
        );
        let modes = [
            (crate::InferenceSession::from_graph(graph).unwrap(), true),
            (
                cpu_builder().model_bytes(bytes.clone()).build().unwrap(),
                true,
            ),
            (bound, true),
            (configured, true),
            (configured_from_bytes, true),
            (same_fallback, true),
            (separate_fallback, false),
            (uninitialized_direct, false),
            (
                cpu_builder()
                    .model_bytes(bytes)
                    .execution_provider(uninitialized)
                    .build()
                    .unwrap(),
                false,
            ),
        ];
        for (mut session, expected_root) in modes {
            assert_eq!(session.exec.adopted_native_host_program(), expected_root);
            let defaults = [("x", &short)];
            let overridden = [("x", &long), ("weight", &override_weight)];
            for (inputs, expected_sum, expected_weight) in [
                (defaults.as_slice(), &[2., 4.][..], &[2., 3.][..]),
                (overridden.as_slice(), &[5., 15., 106.], &[1., 10., 100.]),
                (defaults.as_slice(), &[2., 4.], &[2., 3.]),
            ] {
                let outputs = session.run(inputs).unwrap();
                assert_eq!(outputs[usize::from(forwards)].to_vec_f32(), expected_sum,);
                if forwards {
                    assert_eq!(outputs.len(), 4);
                    assert_eq!(outputs[0].to_vec_f32(), inputs[0].1.to_vec_f32());
                    assert_eq!(outputs[2].to_vec_f32(), expected_weight);
                    assert_eq!(outputs[3].to_vec_f32(), [11.]);
                }
            }
        }
    }
}

#[test]
fn automatic_cpu_root_rebinds_unknown_rank_without_changing_initializer_defaults() {
    let mut graph = Graph::new();
    graph.ir_version = Some(8);
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, vec![]);
    let y = graph.create_named_value("y", DataType::Float32, vec![]);
    graph.value_mut(x).clear_shape();
    graph.value_mut(y).clear_shape();
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.set_initializer(x, inline_f32(&[2], &[2., -3.]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));

    let mut session = crate::InferenceSession::from_graph(graph).unwrap();
    assert!(session.exec.adopted_native_host_program());
    let original = session.run(&[]).unwrap();
    assert_eq!(original[0].shape, [2]);
    let override_input = Tensor::from_f32(&[1, 2], &[-4., 5.]).unwrap();
    let changed = session.run(&[("x", &override_input)]).unwrap();
    assert_eq!(changed[0].shape, [1, 2]);
    assert_eq!(changed[0].to_vec_f32(), [4., -5.]);
    let restored = session.run(&[]).unwrap();
    assert_eq!(restored[0].shape, [2]);
    assert_eq!(restored[0].to_vec_f32(), [-2., 3.]);
    assert_eq!(original[0].to_vec_f32(), [-2., 3.]);
    assert_eq!(changed[0].to_vec_f32(), [4., -5.]);
}

#[test]
fn automatic_file_cpu_prefers_one_owned_region_without_losing_alias_bindings() {
    struct Models(std::path::PathBuf);
    impl Drop for Models {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.0.join("whole.onnx"));
            let _ = std::fs::remove_file(self.0.join("split.onnx"));
            let _ = std::fs::remove_file(self.0.join("managed.onnx"));
            let _ = std::fs::remove_file(self.0.join("string_ports.onnx"));
            let _ = std::fs::remove_file(self.0.join("dynamic.onnx"));
            let _ = std::fs::remove_file(self.0.join("dynamic_split.onnx"));
            let _ = std::fs::remove_dir(&self.0);
        }
    }

    let dir = Models(std::env::temp_dir().join(format!(
        "nxrt-default-host-region-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )));
    std::fs::create_dir(&dir.0).unwrap();
    let whole = dir.0.join("whole.onnx");
    let split = dir.0.join("split.onnx");
    let managed = dir.0.join("managed.onnx");
    let string_ports = dir.0.join("string_ports.onnx");
    let dynamic = dir.0.join("dynamic.onnx");
    let dynamic_split = dir.0.join("dynamic_split.onnx");
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let neg = graph.create_named_value("neg", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![neg]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(neg)], vec![y]));
    nxrt_loader::write_model(&nxrt_loader::Model::new(&graph), &whole).unwrap();
    let extra = graph.create_named_value("extra", DataType::Float32, static_shape([2]));
    let abs = graph.create_named_value("abs", DataType::Float32, static_shape([2]));
    graph.add_input(extra);
    graph.set_outputs(vec![abs, y]);
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(extra)], vec![abs]));
    nxrt_loader::write_model(&nxrt_loader::Model::new(&graph), &split).unwrap();
    let mut labels = Graph::new();
    labels.set_opset_import("", 29);
    labels.set_opset_import("ai.onnx.ml", 1);
    let input = labels.create_named_value("input", DataType::Int64, static_shape([2]));
    let text = labels.create_named_value("text", DataType::String, static_shape([2]));
    let output = labels.create_named_value("output", DataType::Int64, static_shape([2]));
    labels.add_input(input);
    labels.add_output(output);
    for (from, to) in [(input, text), (text, output)] {
        let mut mapper = Node::new(NodeId(0), "CategoryMapper", vec![Some(from)], vec![to]);
        mapper.set_domain("ai.onnx.ml");
        mapper
            .attributes
            .insert("cats_int64s".into(), nxrt_ir::Attribute::Ints(vec![1, 2]));
        mapper.attributes.insert(
            "cats_strings".into(),
            nxrt_ir::Attribute::Strings(vec![b"one".to_vec(), b"two".to_vec()]),
        );
        labels.insert_node(mapper);
    }
    nxrt_loader::write_model(&nxrt_loader::Model::new(&labels), &managed).unwrap();
    let mut strings = Graph::new();
    strings.ir_version = Some(8);
    strings.set_opset_import("", 20);
    let input = strings.create_named_value("text", DataType::String, static_shape([2]));
    let output = strings.create_named_value("joined", DataType::String, static_shape([2]));
    strings.add_input(input);
    strings.add_output(output);
    strings.set_initializer(
        input,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
            name: Some("text".into()),
            dtype: DataType::String,
            dims: vec![2],
            data: Vec::new().into(),
            strings: vec![b"red".to_vec(), b"blue".to_vec()].into(),
        })),
    );
    strings.insert_node(Node::new(
        NodeId(0),
        "StringConcat",
        vec![Some(input), Some(input)],
        vec![output],
    ));
    nxrt_loader::write_model(&nxrt_loader::Model::new(&strings), &string_ports).unwrap();
    let mut symbolic = Graph::new();
    symbolic.ir_version = Some(8);
    symbolic.set_opset_import("", 29);
    let rows = symbolic.intern_symbol("rows");
    let [x, weight, sum] = ["x", "weight", "sum"]
        .map(|name| symbolic.create_named_value(name, DataType::Float32, vec![rows.into()]));
    symbolic.set_inputs(vec![x, weight]);
    symbolic.add_output(sum);
    symbolic.set_initializer(
        weight,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [2_f32, 3.].into_iter().flat_map(f32::to_le_bytes).collect(),
        ))),
    );
    symbolic.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(weight)],
        vec![sum],
    ));
    nxrt_loader::write_model(&nxrt_loader::Model::new(&symbolic), &dynamic).unwrap();
    let extra = symbolic.create_named_value("extra", DataType::Float32, vec![rows.into()]);
    symbolic.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![extra]));
    symbolic.add_output(extra);
    nxrt_loader::write_model(&nxrt_loader::Model::new(&symbolic), &dynamic_split).unwrap();

    let mut selected = crate::InferenceSession::builder()
        .model(&whole)
        .build()
        .unwrap();
    assert_eq!(selected.graph().num_nodes(), 2);
    assert!(selected.exec.adopted_native_host_program());
    assert!(nxrt_loader::encode_model(&nxrt_loader::Model::new(selected.graph())).is_ok());
    selected.set_release_dead_values(true);
    let mut state = Tensor::from_f32(&[2, 2], &[1., -2., 3., -4.]).unwrap();
    let alias = crate::ExternalTensorBinding::alias_host("x", "y", &mut state);
    // SAFETY: this exclusive Host tensor stays live through the synchronous
    // CPU call, which must read x before publishing y to the same storage.
    let (outputs, _) = unsafe {
        selected.run_with_external_tensor_bindings(crate::RegionInputs::Tensors(&[]), &mut [alias])
    }
    .unwrap();
    assert!(outputs[0].is_none());
    assert_eq!(state.to_vec_f32(), [0., 2., 0., 4.]);

    let mut padded = selected
        .allocate_device_binding_fixed_strides("", "y", DataType::Float32, vec![2, 3], vec![2, 2])
        .unwrap();
    let initialized: Vec<_> = [91_f32, 91., 79., 91., 91., 83.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    padded.write_bytes(0, &initialized).unwrap();
    assert!(selected.enable_verify_sibling().unwrap());
    let input = Tensor::from_f32(&[2, 2], &[-1., 2., -3., 4.]).unwrap();
    let outputs = selected
        .bound_program(crate::ProgramTarget::Verify)
        .unwrap()
        .run(
            crate::RegionInputs::Tensors(&[("x", &input)]),
            std::slice::from_mut(&mut padded),
        )
        .unwrap();
    assert!(outputs[0].is_none());
    let physical: Vec<_> = padded
        .read_bytes()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(physical, [1., 0., 79., 3., 0., 83.]);

    let custom = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_graph_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
            weights(),
            OnnxLoadLimits::default(),
        )));
    for session in [
        crate::InferenceSession::builder()
            .model(&whole)
            .execution_provider(Arc::new(custom))
            .build()
            .unwrap(),
        crate::InferenceSession::builder()
            .model(&whole)
            .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
            .cpu_fallback_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
            .build()
            .unwrap(),
        crate::InferenceSession::builder()
            .model(&whole)
            .option("ep.context_enable", "1")
            .build()
            .unwrap(),
    ] {
        assert!(!session.exec.adopted_native_host_program());
    }
    let mut split = crate::InferenceSession::builder()
        .model(&split)
        .build()
        .unwrap();
    assert!(split.exec.adopted_native_host_program());
    let extra = Tensor::from_f32(&[2], &[-5., 6.]).unwrap();
    let outputs = split.run(&[("extra", &extra), ("x", &input)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [5., 6.]);
    assert_eq!(outputs[1].to_vec_f32(), [1., 0., 3., 0.]);
    let mut managed = crate::InferenceSession::builder()
        .model(managed)
        .build()
        .unwrap();
    assert!(managed.exec.adopted_native_host_program());
    let input = Tensor::from_i64(&[2], &[1, 2]).unwrap();
    assert_eq!(
        managed.run(&[("input", &input)]).unwrap()[0].to_vec_i64(),
        [1, 2]
    );
    let mut strings = crate::InferenceSession::builder()
        .model(&string_ports)
        .build()
        .unwrap();
    let mut ordinary_strings = crate::InferenceSession::builder()
        .model(&string_ports)
        .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .cpu_fallback_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .build()
        .unwrap();
    assert!(strings.exec.adopted_native_host_program());
    assert!(!ordinary_strings.exec.adopted_native_host_program());
    let first = strings.run(&[]).unwrap().pop().unwrap();
    let text = Tensor::from_strings(vec![2], vec!["".into(), "violet".into()]).unwrap();
    let borrowed = [("text", &text)];
    for (feeds, expected) in [
        (borrowed.as_slice(), ["", "violetviolet"]),
        (&[][..], ["redred", "blueblue"]),
    ] {
        let actual = strings.run(feeds).unwrap();
        let reference = ordinary_strings.run(feeds).unwrap();
        assert_eq!(actual[0].as_strings().unwrap(), expected);
        assert_eq!(actual[0].as_strings(), reference[0].as_strings());
    }
    assert_eq!(first.as_strings().unwrap(), ["redred", "blueblue"]);

    let short = Tensor::from_f32(&[2], &[0., 1.]).unwrap();
    let long = Tensor::from_f32(&[3], &[4., 5., 6.]).unwrap();
    let replacement = Tensor::from_f32(&[3], &[1., 10., 100.]).unwrap();
    for model in [dynamic, dynamic_split] {
        let mut dynamic = crate::InferenceSession::builder()
            .model(model)
            .build()
            .unwrap();
        assert!(dynamic.exec.adopted_native_host_program());
        assert_eq!(dynamic.graph().overridable_initializer_inputs().count(), 1);
        let retained = dynamic.run(&[("x", &short)]).unwrap();
        assert_eq!(retained[0].to_vec_f32(), [2., 4.]);
        let updated = dynamic
            .run(&[("x", &long), ("weight", &replacement)])
            .unwrap();
        assert_eq!(updated[0].to_vec_f32(), [5., 15., 106.]);
        assert!(matches!(
            dynamic.run(&[("x", &long)]),
            Err(SessionError::SymbolConflict { symbol, first: 3, second: 2 }) if symbol == "rows"
        ));
        assert_eq!(
            dynamic.run(&[("x", &short)]).unwrap()[0].to_vec_f32(),
            [2., 4.]
        );
        assert_eq!(retained[0].to_vec_f32(), [2., 4.]);
    }
}

#[test]
fn automatic_file_cpu_preserves_portable_random_state() {
    struct ModelFile(std::path::PathBuf);
    impl Drop for ModelFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let path = ModelFile(std::env::temp_dir().join(format!(
        "nxrt-default-host-random-{}-{}.onnx",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )));
    let mut graph = Graph::new();
    graph.set_opset_import("", 22);
    let rows = graph.intern_symbol("rows");
    let [x, sample] = ["x", "sample"]
        .map(|name| graph.create_named_value(name, DataType::Float32, vec![rows.into()]));
    graph.add_input(x);
    graph.add_output(sample);
    let mut random = Node::new(NodeId(0), "RandomUniformLike", vec![Some(x)], vec![sample]);
    random
        .attributes
        .insert("seed".into(), nxrt_ir::Attribute::Float(42.0));
    graph.insert_node(random);
    nxrt_loader::write_model(&nxrt_loader::Model::new(&graph), &path.0).unwrap();
    let mut adopted = crate::InferenceSession::builder()
        .model(&path.0)
        .build()
        .unwrap();
    let mut ordinary = crate::InferenceSession::builder()
        .model(&path.0)
        .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .cpu_fallback_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .build()
        .unwrap();
    assert!(adopted.exec.adopted_native_host_program());
    assert!(!ordinary.exec.adopted_native_host_program());
    let capture = |session: &mut crate::InferenceSession| {
        let mut states = Vec::new();
        session
            .visit_node_execution_states(|path, state| {
                let mut payload = vec![0; state.portable_len()];
                state.write_portable(&mut payload)?;
                states.push((path.clone(), state.portable_schema(), payload));
                Ok(())
            })
            .unwrap();
        assert_eq!(states.len(), 1);
        states.pop().unwrap()
    };
    let run = |session: &mut crate::InferenceSession, len| {
        let input = Tensor::from_f32(&[len], &vec![0.; len]).unwrap();
        session.run(&[("x", &input)]).unwrap()
    };
    let initial = capture(&mut adopted);
    assert!(
        adopted
            .exec
            .single()
            .unwrap()
            .require_stateless_inventory()
            .is_err()
    );
    assert!(
        ordinary
            .exec
            .single()
            .unwrap()
            .require_stateless_inventory()
            .is_err()
    );
    assert_eq!(initial, capture(&mut ordinary));
    assert_byte_identical(&run(&mut adopted, 2), &run(&mut ordinary, 2));
    let advanced = capture(&mut ordinary);
    assert_eq!(advanced, capture(&mut adopted));
    let expected = run(&mut ordinary, 5);
    assert_byte_identical(&run(&mut adopted, 5), &expected);

    adopted
        .visit_node_execution_states(|path, state| {
            assert_eq!(path, &advanced.0);
            assert_eq!(state.portable_schema(), advanced.1);
            state.restore_portable(&advanced.2)?;
            Ok(())
        })
        .unwrap();
    assert_byte_identical(&run(&mut adopted, 5), &expected);
    for session in [&adopted, &ordinary] {
        let mut codecs = Vec::new();
        session
            .visit_initial_node_execution_states(|path, state| {
                let mut payload = vec![0; state.portable_len()];
                state.write_portable(&mut payload)?;
                codecs.push((path.clone(), state.portable_schema(), payload));
                Ok(())
            })
            .unwrap();
        assert_eq!(codecs, std::slice::from_ref(&initial));
    }
    assert_eq!(capture(&mut adopted), capture(&mut ordinary));
}

#[test]
fn automatic_file_cpu_preserves_nested_portable_state() {
    struct ModelFile(std::path::PathBuf);
    impl Drop for ModelFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let path = ModelFile(std::env::temp_dir().join(format!(
        "nxrt-default-host-nested-{}-{}.onnx",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )));
    let mut graph = Graph::new();
    graph.set_opset_import("", 22);
    let rows = graph.intern_symbol("rows");
    let x = graph.create_named_value("x", DataType::Float32, vec![rows.into()]);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let sample = graph.create_named_value("sample", DataType::Float32, vec![rows.into()]);
    graph.set_inputs(vec![x, condition]);
    graph.add_output(sample);
    let branch = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![sample],
    ));
    for (name, seed) in [("then_branch", 42.), ("else_branch", 7.)] {
        let mut body = Graph::new();
        let rows = body.intern_symbol("rows");
        let x = body.create_named_value("x", DataType::Float32, vec![rows.into()]);
        let result = body.create_named_value("result", DataType::Float32, vec![rows.into()]);
        let mut random = Node::new(NodeId(0), "RandomUniformLike", vec![Some(x)], vec![result]);
        random
            .attributes
            .insert("seed".into(), nxrt_ir::Attribute::Float(seed));
        body.insert_node(random);
        body.add_output(result);
        graph.set_subgraph(branch, name, body);
    }
    nxrt_loader::write_model(&nxrt_loader::Model::new(&graph), &path.0).unwrap();
    let mut adopted = crate::InferenceSession::builder()
        .model(&path.0)
        .build()
        .unwrap();
    let mut ordinary = crate::InferenceSession::builder()
        .model(&path.0)
        .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .cpu_fallback_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
        .build()
        .unwrap();
    assert!(adopted.exec.adopted_native_host_program());
    assert!(!ordinary.exec.adopted_native_host_program());

    let snapshot = |session: &mut crate::InferenceSession| {
        let mut states = Vec::new();
        session
            .visit_node_execution_states(|path, state| {
                let mut payload = vec![0; state.portable_len()];
                state.write_portable(&mut payload)?;
                states.push((path.clone(), state.portable_schema(), payload));
                Ok(())
            })
            .unwrap();
        assert_eq!(states.len(), 2);
        states
    };
    let run = |session: &mut crate::InferenceSession, choice, len| {
        let x = Tensor::from_f32(&[len], &vec![0.; len]).unwrap();
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(choice)]).unwrap();
        session
            .run(&[("x", &x), ("condition", &condition)])
            .unwrap()
    };
    let initial = snapshot(&mut ordinary);
    for session in [&mut adopted, &mut ordinary] {
        let Err(error) = session.execution_lanes_with_verify() else {
            panic!("nested random state must prevent speculative verification");
        };
        assert!(error.to_string().contains("implicit node state"), "{error}");
        assert!(!session.verify_sibling_ready());
        assert_eq!(snapshot(session), initial);
    }
    assert_byte_identical(&run(&mut adopted, true, 2), &run(&mut ordinary, true, 2));
    let saved = snapshot(&mut ordinary);
    assert_eq!(snapshot(&mut adopted), saved);
    let turns = [(true, 5), (false, 7), (true, 2)];
    let expected: Vec<_> = turns
        .into_iter()
        .map(|(choice, len)| {
            let expected = run(&mut ordinary, choice, len);
            assert_byte_identical(&run(&mut adopted, choice, len), &expected);
            assert_eq!(snapshot(&mut adopted), snapshot(&mut ordinary));
            expected
        })
        .collect();
    adopted
        .visit_node_execution_states(|path, state| {
            let (_, schema, bytes) = saved
                .iter()
                .find(|(saved_path, _, _)| saved_path == path)
                .unwrap();
            assert_eq!(state.portable_schema(), *schema);
            state.restore_portable(bytes)?;
            Ok(())
        })
        .unwrap();
    for ((choice, len), expected) in turns.into_iter().zip(&expected) {
        assert_byte_identical(&run(&mut adopted, choice, len), expected);
    }
    assert_eq!(snapshot(&mut adopted), snapshot(&mut ordinary));
}

#[test]
fn compile_only_cpu_rejects_malformed_artifacts_before_declining_the_owner() {
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    for (name, op) in [("a", "Abs"), ("b", "Neg")] {
        let input = graph.create_named_value(name, DataType::Float32, static_shape([2]));
        let output = graph.create_value(DataType::Float32, static_shape([2]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
    }
    let selected = prepared_cpu_graph(graph, cpu.as_ref(), &weights, None);
    let provider_order = crate::ExecutionProviderOrder::new(linked_compile_only_cpu(
        &weights,
        OnnxLoadLimits::default(),
    ))
    .then(cpu);
    for missing in [false, true] {
        let mut malformed = selected.clone();
        let nodes: Vec<_> = malformed.nodes().keys().collect();
        if missing {
            for id in nodes {
                let old = malformed.node(id);
                let mut stripped = Node::new(
                    id,
                    old.op_type.clone(),
                    old.inputs().to_vec(),
                    old.output_values().collect(),
                );
                stripped.set_domain(old.domain());
                stripped.version = old.version;
                malformed.replace_node(id, stripped);
            }
        } else {
            let id = *nodes.last().unwrap();
            let mut changed = malformed.node(id).clone();
            changed.set_inputs(vec![]);
            malformed.replace_node(id, changed);
        }
        let Err(error) = crate::InferenceSession::builder()
            .model_graph(malformed, weights.clone())
            .execution_providers(provider_order.clone())
            .build()
        else {
            panic!("a malformed CPU artifact cannot enter ordered placement");
        };
        assert!(
            matches!(
                &error,
                SessionError::Optimize(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderOperationFailed { .. }
                )
            ),
            "{error}"
        );
        let expected = if missing {
            "no in-process artifact"
        } else {
            "original ordered ports"
        };
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn selected_linked_cpu_rebinds_data_dependent_numeric_outputs() {
    use nxrt_ep_api::resources::ExecutionResources;
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};

    let weights = weights();
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, books.clone()).unwrap())
        .unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(memory)
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                Default::default(),
            ))),
    );
    let resources = Arc::new(
        ExecutionResources::new(cpu.resource_domain().unwrap().clone(), Vec::new()).unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([6]));
    let active = graph.create_named_value("active", DataType::Float32, static_shape([6]));
    let mask = graph.create_named_value("mask", DataType::Bool, static_shape([6]));
    let count = graph.intern_symbol("count");
    let filtered = graph.create_named_value(
        "filtered",
        DataType::Float32,
        vec![nxrt_ir::Dim::Symbolic(count)],
    );
    let size = graph.create_named_value("size", DataType::Int64, static_shape([]));
    graph.add_input(x);
    graph.add_input(mask);
    graph.set_outputs(vec![filtered, size]);
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![active]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Compress",
        vec![Some(active), Some(mask)],
        vec![filtered],
    ));
    let size_node = graph.insert_node(Node::new(
        NodeId(0),
        "Size",
        vec![Some(filtered)],
        vec![size],
    ));

    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let mixed = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None).unwrap();
    assert_eq!(
        mixed
            .into_iter()
            .flat_map(|claim| claim.node_ids)
            .collect::<Vec<_>>(),
        [relu, size_node],
        "mixed execution only offers caller-sized regions"
    );

    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights)
        .execution_provider(cpu.clone())
        .execution_resources(resources)
        .build()
        .unwrap();
    assert!(selected.heterogeneous_placement_report().is_none());
    assert_eq!(selected.graph().nodes().len(), 3);
    for node in selected.graph().nodes().values() {
        assert!(node.requires_runtime_artifact());
        let body = cpu.get_kernel(node, &[], 1).unwrap();
        assert_eq!(
            body.has_kernel_sized_outputs(),
            node.output_values().any(|id| id == filtered)
        );
    }

    let cases: [([u8; 6], &[f32]); 4] = [
        ([0, 1, 1, 1, 0, 1], &[2., 3., 4., 6.]),
        ([0; 6], &[]),
        ([1, 0, 0, 0, 0, 1], &[0., 6.]),
        ([1; 6], &[0., 2., 3., 4., 0., 6.]),
    ];
    let x = Tensor::from_f32(&[6], &[-1., 2., 3., 4., -5., 6.]).unwrap();
    for (selection, expected) in cases {
        let mask = Tensor::from_raw(DataType::Bool, vec![6], &selection).unwrap();
        let feeds = [("x", &x), ("mask", &mask)];
        let actual = selected.run(&feeds).unwrap();
        assert_eq!(actual[0].shape, [expected.len()]);
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_eq!(actual[1].to_vec_i64(), [expected.len() as i64]);
        assert_byte_identical(&actual, &reference(&graph, &feeds));
    }
    drop(selected);
    drop(cpu);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn selected_linked_cpu_preserves_kernel_owned_mode_when_shape_resolution_succeeds() {
    for lengths in [&[0][..], &[2, 5, 0][..]] {
        let weights = weights();
        let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let shape = if lengths.len() == 1 {
            static_shape([0])
        } else {
            vec![nxrt_ir::Dim::Symbolic(graph.intern_symbol("length"))]
        };
        let x = graph.create_named_value("x", DataType::Float32, shape.clone());
        let y = graph.create_named_value("y", DataType::Float32, shape);
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));
        let mut selected = crate::InferenceSession::builder()
            .model_graph(graph, weights)
            .execution_provider(cpu.clone())
            .build()
            .unwrap();
        let node = selected.graph().nodes().values().next().unwrap();
        assert!(
            cpu.get_kernel(node, &[], 1)
                .unwrap()
                .has_kernel_sized_outputs()
        );
        for &len in lengths {
            let input = Tensor::from_f32(&[len], &vec![2.; len]).unwrap();
            let actual = selected.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].shape, [len]);
            assert_eq!(actual[0].to_vec_f32(), vec![-2.; len]);
        }
    }
}

#[test]
fn private_if_calls_keep_one_source_offer_and_expand_only_in_the_compiler() {
    let graph = private_if_with_calls();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let build = || crate::InferenceSession::builder().model_graph(graph.clone(), weights.clone());
    let mut root = build().build().unwrap();
    assert!(root.exec.adopted_native_host_program());
    assert!(!nxrt_executor::contains_model_function_calls(root.graph()));
    // Force the ordered candidates to prove an unscoped source offer
    // after their executor-local whole-graph probes decline.
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(caller_bound_compiler(&weights, limits)),
    );
    let mut first = AcceleratorEp::new(Vec::new());
    first.host_model_paths = Some(ModelPathLog::default());
    first.host_offers = Some(Vec::new());
    first.compiled_regions_only = true;
    first.legacy_optimizer_decline = Some("fixture needs a complete control-flow offer");
    let first = Arc::new(first);
    let order = crate::ExecutionProviderOrder::new(first.clone()).then(cpu.clone());
    let mut sole = build().execution_provider(cpu).build().unwrap();
    let before = PORTABLE_HOST_SOURCE_AUDITS.get();
    let mut ordered = build().execution_providers(order.clone()).build().unwrap();
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), before + 1);
    assert_eq!(
        first
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .len(),
        1
    );
    let mut controlled = build()
        .execution_providers(order)
        .placement_control(PlacementControl::new())
        .build()
        .unwrap();
    for (session, ep) in [
        (&mut sole, EpId(0)),
        (&mut ordered, EpId(1)),
        (&mut controlled, EpId(1)),
    ] {
        let plan = &session
            .exec
            .routing()
            .expect("the offer owns both branches")
            .program
            .plan;
        assert!(plan.is_compiled_host_cover());
        assert_eq!(plan.partitions.len(), 1);
        assert_eq!(plan.partitions[0].ep, ep);
        assert_eq!(plan.partitions[0].nodes, graph.topological_order().unwrap());
        assert!(plan.transfers.is_empty());
        let source = plan.legalized_graph.as_deref().unwrap();
        assert!(nxrt_executor::contains_model_function_calls(source));
        assert_eq!(source.subgraphs().len(), 2);
        for (flag, input, expected) in [
            (1, [-1., 2., -3., 4.], [1., 0., 10., 0.]),
            (0, [2., 6., 1., -8.], [-3., -3., -11., 0.]),
        ] {
            let x = Tensor::from_f32(&[4], &input).unwrap();
            let condition = Tensor::from_raw(DataType::Bool, vec![], &[flag]).unwrap();
            let feeds = [("x", &x), ("condition", &condition)];
            assert_eq!(root.run(&feeds).unwrap()[0].to_vec_f32(), expected);
            assert_eq!(session.run(&feeds).unwrap()[0].to_vec_f32(), expected);
        }
    }
}

#[test]
fn private_if_calls_charge_both_branches_before_querying_an_issuer() {
    let graph = private_if_with_calls();
    let weights = weights();
    // The source and a copy of the catalog in each branch fit. Expanding
    // both calls against the same session budget must still fail.
    let catalog: usize = graph
        .model_functions
        .values()
        .map(|f| f.body.num_nodes())
        .sum();
    let source_nodes = graph.num_nodes()
        + catalog
        + graph
            .subgraphs()
            .values()
            .map(|g| g.num_nodes() + catalog)
            .sum::<usize>();
    let limits = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(source_nodes).unwrap(),
        ..Default::default()
    };
    nxrt_loader::function_inline::IrFunctionExpansionBudget::new(&limits)
        .graph(&graph, 0)
        .unwrap();
    let mut peer = grouped_host_compiler(&graph, &[]);
    peer.host_work_failure = Some("never price an over-budget program");
    let peer = Arc::new(peer);
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: peer.clone(),
    }];
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let whole = SourceRegionClaim::from_membership(&view, &nodes, |_| true);
    for result in [
        plan_with_host_region_discovery(&graph, &providers, &weights, &limits),
        plan_with_selected_host_regions(
            &graph,
            &providers,
            vec![(EpId(0), whole)],
            &weights,
            None,
            &limits,
        ),
    ] {
        let error = result.expect_err("private expansion exceeds the caller's budget");
        assert!(
            matches!(
                &error,
                SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                    limit: "expanded_nodes",
                    ..
                })
            ),
            "{error}"
        );
    }
    let order = crate::ExecutionProviderOrder::new(peer.clone())
        .then(linked_compile_only_cpu(&weights, Default::default()));
    for control in [
        PlacementControl::new(),
        PlacementControl::new().require_exclusive(EpId(0)),
    ] {
        let error = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .placement_control(control)
            .load_limits(limits)
            .build()
            .err()
            .expect("the caller's expansion budget must govern every candidate");
        assert!(
            matches!(
                &error,
                SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                    limit: "expanded_nodes",
                    ..
                })
            ),
            "{error}"
        );
    }
    assert!(
        peer.host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
    assert!(peer.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn private_if_calls_decline_graph_valued_functions_in_inherited_catalogs() {
    let mut graph = private_if_with_calls();
    let function = graph
        .model_functions
        .get_mut(&ModelFunctionKey::new(
            "custom.domain",
            "InnerFusedAddRelu",
            "",
        ))
        .unwrap();
    let body = &mut function.body;
    let [add, relu] = body.topological_order().unwrap().try_into().unwrap();
    let sum = body.node(add).outputs()[0].unwrap();
    let output = body.outputs()[0];
    body.remove_node(relu);
    let condition = body.create_named_value("test", DataType::Bool, static_shape([]));
    body.set_initializer(
        condition,
        WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Bool,
            vec![],
            vec![1],
        ))),
    );
    let owner = body.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for branch in ["then_branch", "else_branch"] {
        let mut child = Graph::new();
        child.set_opset_import("", 17);
        let x = child.create_named_value(
            body.value(sum).name.clone().unwrap(),
            DataType::Float32,
            static_shape([4]),
        );
        let y = child.create_named_value("result", DataType::Float32, static_shape([4]));
        child.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        child.add_output(y);
        body.set_subgraph(owner, branch, child);
    }
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let offers = HostRegionOffers::query(
        &graph,
        weights,
        None,
        vec![EpCandidate::from_provider(EpId(0), cpu)],
        &limits,
    )
    .unwrap();
    assert!(offers.offers().is_empty());
}

#[test]
fn closed_host_covers_keep_unused_symbolic_inputs_at_ingress() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let query = |graph: &Graph| {
        HostRegionOffers::query(
            graph,
            weights.clone(),
            None,
            vec![EpCandidate::from_provider(EpId(0), cpu.clone())],
            &limits,
        )
    };
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    for mut graph in [build_chain(&["Relu"]), fixed_private_if_graph()] {
        let rows = graph.intern_symbol("unused_rows");
        let unused = graph.create_named_value("unused", DataType::Float32, vec![rows.into()]);
        graph.add_input(unused);
        let snapshot = query(&graph).expect("unused symbolic inputs must not block Host offers");
        let selected = snapshot
            .search(PlacementCostModel::new(), PlacementControl::new(), |_| {
                Ok(true)
            })
            .unwrap();
        let [region] = selected.plan().partitions.as_slice() else {
            panic!("expected one compiled Host region");
        };
        assert!(!region.inputs.contains(&unused));
        let mut session = selected.into_session().unwrap();
        let mut inputs = vec![("x", &input)];
        if !graph.subgraphs().is_empty() {
            inputs.push(("condition", &condition));
        }
        assert!(
            session
                .run(&inputs)
                .unwrap_err()
                .to_string()
                .contains("missing required graph input 'unused'")
        );
        for rows in [2, 3] {
            let extra = Tensor::from_f32(&[rows], &vec![7.; rows]).unwrap();
            let mut invocation = inputs.clone();
            invocation.push(("unused", &extra));
            assert_eq!(
                session.run(&invocation).unwrap()[0].to_vec_f32(),
                [0., 2., 0., 4.]
            );
        }

        if graph.subgraphs().is_empty() {
            graph.add_output(unused);
        } else {
            let body = graph.subgraph_values_mut().next().unwrap();
            let captured = body
                .values()
                .iter()
                .find(|(_, value)| value.name.as_deref() == Some("captured"))
                .map(|(id, _)| id)
                .unwrap();
            body.value_mut(captured).set_name(Some("unused".into()));
            assert!(
                graph
                    .captured_inputs_by_node()
                    .values()
                    .any(|ids| ids.contains(&unused))
            );
        }
        assert!(
            matches!(
                query(&graph),
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                    if placement_summary.contains("unused")
            ),
            "lexical reads and forwarded outputs still require fixed ports"
        );
    }
}

#[test]
fn host_ingress_cannot_skip_a_symbol_shared_with_a_region_result() {
    let mut graph = build_chain(&["Relu", "Neg"]);
    let first = graph.topological_order().unwrap()[0];
    let internal = graph.node(first).output_values().next().unwrap();
    let internal_rows = graph.intern_symbol("internal_rows");
    let independent_rows = graph.intern_symbol("independent_rows");
    graph
        .value_mut(internal)
        .set_shape(vec![internal_rows.into()]);
    let unused =
        graph.create_named_value("unused", DataType::Float32, vec![independent_rows.into()]);
    graph.add_input(unused);
    assert!(graph.consumers(unused).is_empty());
    let providers = [cpu_slot(0)];
    let limits = OnnxLoadLimits::default();
    validate_source_for_host_regions(&graph, &providers, &limits).unwrap();

    graph
        .value_mut(unused)
        .set_shape(vec![internal_rows.into()]);
    assert!(matches!(
        validate_source_for_host_regions(&graph, &providers, &limits),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("unused")
    ));
}
