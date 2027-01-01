use super::*;

#[test]
fn full_qdq_uint16_preserves_quantized_residual_flow_without_fp32_round_trips() {
    let mut g = Graph::new();
    g.ensure_opset_import("", 21);

    let x = add_val(&mut g, "x", DataType::Float32, &[1, 4]);
    let scale = add_f32_initializer(&mut g, "s", &[], &[1.0 / 32767.0]);
    let zp_bytes = 32768u16.to_le_bytes().to_vec();
    let zp = add_val(&mut g, "zp", DataType::Uint16, &[]);
    set_inline_init(&mut g, zp, DataType::Uint16, vec![], zp_bytes);

    // Branch 1: Q -> DQ(x)
    let xq = add_val(&mut g, "xq", DataType::Uint16, &[1, 4]);
    let xdq = add_val(&mut g, "xdq", DataType::Float32, &[1, 4]);
    add_op(
        &mut g,
        "QuantizeLinear",
        vec![Some(x), Some(scale), Some(zp)],
        vec![Some(xq)],
    );
    add_op(
        &mut g,
        "DequantizeLinear",
        vec![Some(xq), Some(scale), Some(zp)],
        vec![Some(xdq)],
    );

    // Branch 2: Q -> DQ(x2)
    let x2 = add_val(&mut g, "x2", DataType::Float32, &[1, 4]);
    let x2q = add_val(&mut g, "x2q", DataType::Uint16, &[1, 4]);
    let x2dq = add_val(&mut g, "x2dq", DataType::Float32, &[1, 4]);
    add_op(
        &mut g,
        "QuantizeLinear",
        vec![Some(x2), Some(scale), Some(zp)],
        vec![Some(x2q)],
    );
    add_op(
        &mut g,
        "DequantizeLinear",
        vec![Some(x2q), Some(scale), Some(zp)],
        vec![Some(x2dq)],
    );

    // Residual Add -> Q -> DQ
    let sum_fp = add_val(&mut g, "sum_fp", DataType::Float32, &[1, 4]);
    let sum_q = add_val(&mut g, "sum_q", DataType::Uint16, &[1, 4]);
    let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);
    add_op(
        &mut g,
        "Add",
        vec![Some(xdq), Some(x2dq)],
        vec![Some(sum_fp)],
    );
    add_op(
        &mut g,
        "QuantizeLinear",
        vec![Some(sum_fp), Some(scale), Some(zp)],
        vec![Some(sum_q)],
    );
    add_op(
        &mut g,
        "DequantizeLinear",
        vec![Some(sum_q), Some(scale), Some(zp)],
        vec![Some(y)],
    );

    g.set_inputs(vec![x, x2]);
    g.set_outputs(vec![y]);

    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
    let ctx = QnnSharedContext::new(rt).unwrap();
    let parts = partition_graph(&ctx, &g, None, false).unwrap();
    let _k = compile_partition(&ctx, &g, None, &parts[0], "qdq_res".into()).unwrap();

    // Notice: ONLY the 2 boundary `Quantize`s, 1 quantized `ElementWiseAdd`, and 1
    // boundary `Dequantize` are emitted — the interior DQ+DQ+Q FP32 round-trip is GONE!
    let ops = tel.lock().unwrap().ops_added.clone();
    assert_eq!(
        ops,
        vec!["Quantize", "Quantize", "ElementWiseAdd", "Dequantize"]
    );
}

#[test]
fn standard_opset23_attention_gqa_decomposes_cleanly_without_ms_gqa() {
    let mut g = Graph::new();
    g.ensure_opset_import("", 23);

    let q = add_val(&mut g, "q", DataType::Float16, &[1, 4, 2, 8]);
    let k = add_val(&mut g, "k", DataType::Float16, &[1, 2, 2, 8]);
    let v = add_val(&mut g, "v", DataType::Float16, &[1, 2, 2, 8]);
    let pk = add_val(&mut g, "pk", DataType::Float16, &[1, 2, 4, 8]);
    let pv = add_val(&mut g, "pv", DataType::Float16, &[1, 2, 4, 8]);
    let out = add_val(&mut g, "out", DataType::Float16, &[1, 4, 2, 8]);
    let pres_k = add_val(&mut g, "pres_k", DataType::Float16, &[1, 2, 6, 8]);
    let pres_v = add_val(&mut g, "pres_v", DataType::Float16, &[1, 2, 6, 8]);

    let mut attn = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![out, pres_k, pres_v],
    );
    attn.attributes
        .insert("is_causal".into(), Attribute::Int(1));
    g.insert_node(attn);
    g.set_inputs(vec![q, k, v, pk, pv]);
    g.set_outputs(vec![out, pres_k, pres_v]);

    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
    let ctx = QnnSharedContext::new(rt).unwrap();
    let parts = partition_graph(&ctx, &g, None, false).unwrap();
    let _k = compile_partition(&ctx, &g, None, &parts[0], "attn".into()).unwrap();

    let ops = tel.lock().unwrap().ops_added.clone();
    assert!(ops.contains(&"Concat".to_string()));
    assert!(
        !ops.contains(&"Tile".to_string()),
        "zero-copy 4-D broadcast GQA must not emit Tile copies: {ops:?}"
    );
    assert!(ops.contains(&"Reshape".to_string()));
    assert!(ops.contains(&"Softmax".to_string()));
    assert_eq!(ops.iter().filter(|o| o.as_str() == "MatMul").count(), 2);
}

#[test]
fn convex_partitioning_splits_around_backend_rejected_op() {
    // Add -> Relu (rejected by mock) -> Mul: must produce 2 acyclic QNN partitions!
    let mut g = Graph::new();
    g.ensure_opset_import("", 21);
    let a = add_val(&mut g, "a", DataType::Float32, &[1, 4]);
    let b = add_val(&mut g, "b", DataType::Float32, &[1, 4]);
    let c = add_val(&mut g, "c", DataType::Float32, &[1, 4]);
    let t1 = add_val(&mut g, "t1", DataType::Float32, &[1, 4]);
    let t2 = add_val(&mut g, "t2", DataType::Float32, &[1, 4]);
    let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);

    add_op(&mut g, "Add", vec![Some(a), Some(b)], vec![Some(t1)]);
    add_op(&mut g, "Relu", vec![Some(t1)], vec![Some(t2)]);
    add_op(&mut g, "Mul", vec![Some(t2), Some(c)], vec![Some(y)]);
    g.set_inputs(vec![a, b, c]);
    g.set_outputs(vec![y]);

    let (rt, _) = mock_runtime(QnnConfig::htp(), false, true, false);
    let ctx = QnnSharedContext::new(rt).unwrap();
    let parts = partition_graph(&ctx, &g, None, true).unwrap();
    assert_eq!(
        parts.len(),
        2,
        "must split into 2 convex partitions around Relu"
    );
    assert_eq!(parts[0].node_ids.len(), 1);
    assert_eq!(parts[1].node_ids.len(), 1);
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ep_context_sessions_replay_their_own_binary_without_recompiling() {
    use nxrt_session::{CompiledPartition, InferenceSession, Tensor};
    let (runtime, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
    let base = QnnSharedContext::new(Arc::clone(&runtime)).unwrap();
    let consumer = Arc::new(QnnExecutionProvider::with_shared_context(
        Arc::clone(&base),
        None,
    ));
    let dir = std::env::temp_dir().join(format!("nxrt-qnn-replay-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut sessions = Vec::new();
    for (mode, scale) in [("0", 2.0), ("1", 3.0)] {
        let graph = build_linear_graph(1, 2, 2, &[scale, 0.0, 0.0, scale], &[1.0, 2.0]);
        let ep = Arc::new(QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(Arc::clone(&runtime)).unwrap(),
            Some("same_name"),
        ));
        let session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(ep.clone())
            .option("ep.context_enable", "1")
            .option("ep.context_embed_mode", mode)
            .build()
            .unwrap();
        let node = session.graph().nodes().values().next().unwrap();
        assert!(crate::is_qnn_fused_node(node));
        let path = session
            .export_ep_context(
                &dir.join(format!("graph-{mode}.onnx")),
                &[CompiledPartition {
                    ep: ep.as_ref(),
                    partition_name: "same_name".into(),
                    covered_nodes: vec![node.id()],
                }],
            )
            .unwrap();
        drop(session);
        drop(ep);
        if mode == "1" {
            let pristine = nxrt_loader::load_model(&path, &Default::default()).unwrap();
            for field in ["partition_name", "input", "output"] {
                let mut bad = pristine.clone();
                let id = bad.nodes().values().next().unwrap().id();
                let x = bad.inputs()[0];
                let y = bad.outputs()[0];
                match field {
                    "partition_name" => {
                        bad.node_mut(id).attributes_mut().insert(
                            "partition_name".into(),
                            Attribute::String(b"missing_graph".to_vec()),
                        );
                    }
                    "input" => bad.value_mut(x).set_shape(static_shape([1, 2, 1])),
                    _ => bad.value_mut(y).set_dtype(DataType::Int32),
                }
                let err = InferenceSession::builder()
                    .model_graph(bad, Default::default())
                    .execution_provider(consumer.clone())
                    .build()
                    .err()
                    .expect("reject a changed boundary")
                    .to_string();
                assert!(err.contains(field) && err.contains("same_name"), "{err}");
                assert_eq!(telemetry.lock().unwrap().contexts_from_binary, 1);
            }
        }
        let replay = InferenceSession::builder()
            .model(&path)
            .execution_provider(consumer.clone())
            .build()
            .unwrap();
        assert!(
            replay
                .graph()
                .nodes()
                .values()
                .all(crate::is_qnn_fused_node)
        );
        sessions.push((replay, scale));
    }
    assert!(Arc::ptr_eq(&base, &consumer.shared_context().unwrap()));
    let x = Tensor::from_f32(&[1, 1, 2], &[4., 7.]).unwrap();
    for _ in 0..2 {
        for (session, scale) in &mut sessions {
            let y = session.run(&[("x", &x)]).unwrap();
            let expected =
                Tensor::from_f32(&[1, 1, 2], &[4. * *scale + 1., 7. * *scale + 2.]).unwrap();
            assert_eq!(y[0].as_bytes(), expected.as_bytes());
        }
    }
    // Export must follow the first graph's pin, even after the second
    // model with the same partition name has run on the same provider.
    let graph = sessions[0].0.graph();
    let id = graph.nodes().values().next().unwrap().id();
    let err = consumer
        .save_partition_context(graph, &[id], "missing")
        .unwrap_err();
    assert!(err.to_string().contains("qnn_graph_name"));
    let saved = consumer
        .save_partition_context(graph, &[id], "same_name")
        .unwrap();
    let info = runtime.inspect_context_binary(&saved.data).unwrap();
    assert_eq!(info.graph_names, ["same_name"]);
    let shared = QnnSharedContext::from_binary(runtime, &saved.data).unwrap();
    let info = info.graphs.into_iter().next().unwrap();
    let kernel = QnnCompiledGraphKernel::new(shared, info.name, info.inputs, info.outputs).unwrap();
    let mut output = [0u8; 8];
    kernel
        .execute_raw(&[x.as_bytes()], &mut [&mut output])
        .unwrap();
    assert_eq!(
        output.as_slice(),
        [9f32, 16.].map(f32::to_le_bytes).concat()
    );
    let stats = telemetry.lock().unwrap();
    assert_eq!(stats.graphs_finalized, 2);
    assert_eq!(stats.contexts_from_binary, 3);
    assert_eq!(stats.graphs_executed, 5);
    drop(stats);
    drop(sessions);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn shared_binary_feedback_keeps_publication_and_weights_separate() {
    use nxrt_session::state::{
        GraphStateBinding, StateConflict, StateExtent, TensorSlot, TensorStateSpec, WriteOutcome,
    };
    use nxrt_session::{InferenceSession, SharedWeightGroup, Tensor};
    let (runtime, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
    let stats = || telemetry.lock().unwrap().clone();
    let compile = |scale| {
        let ctx = QnnSharedContext::new(runtime.clone()).unwrap();
        let graph = build_linear_graph(1, 2, 2, &[scale, 0., 0., scale], &[1., -1.]);
        let parts = partition_graph(&ctx, &graph, None, false).unwrap();
        for name in ["first", "next"] {
            compile_partition(&ctx, &graph, None, &parts[0], name.into()).unwrap();
        }
        let ep = QnnExecutionProvider::with_shared_context(ctx, None);
        let binary = ep.save_context().unwrap();
        (
            context_replay::wrapper(&graph, "first", &binary),
            context_replay::wrapper(&graph, "next", &binary),
            graph,
        )
    };
    let (first, next, source) = compile(2.);
    let (other, _, _) = compile(3.);
    let compiled = stats().graphs_finalized;
    let group = SharedWeightGroup::new("feedback");
    let owner = Arc::new(QnnExecutionProvider::with_shared_context(
        QnnSharedContext::new(runtime.clone()).unwrap(),
        None,
    ));
    let spec = TensorStateSpec::new(
        &group,
        vec![TensorSlot {
            name: "history".into(),
            dtype: DataType::Float32,
            shape: [1, 1, 2].map(StateExtent::Fixed).into(),
        }],
    )
    .unwrap();
    let bind = |wrapper: &Graph, ep: Arc<QnnExecutionProvider>, original: Option<&Graph>| {
        let builder = InferenceSession::builder()
            .execution_provider(ep)
            .weight_sharing_group(&group);
        match original {
            Some(graph) => {
                let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(wrapper)).unwrap();
                builder
                    .model_graph(graph.clone(), Default::default())
                    .build_with_embedded_ep_context(&bytes, None)
            }
            None => builder
                .model_graph(wrapper.clone(), Default::default())
                .build(),
        }
        .unwrap()
        .bind_state(
            &spec,
            &[GraphStateBinding {
                slot: "history",
                input: "x",
                output: "y",
            }],
        )
        .unwrap()
    };
    let mut a = bind(&first, owner.clone(), None);
    let mut b = bind(
        &next,
        Arc::new(QnnExecutionProvider::new(QnnConfig::htp())),
        Some(&source),
    );
    let mut c = bind(&first, owner.clone(), Some(&source));
    assert_eq!(stats().graphs_finalized, compiled);
    assert_eq!(stats().contexts_from_binary, 1);
    assert_eq!(stats().graphs_retrieved, 2);
    let mut different = bind(&other, owner.clone(), None);
    assert_eq!(stats().contexts_from_binary, 2);
    assert_eq!(group.stats().ep_shared_contexts, 3);

    let head = spec
        .start(vec![(
            "history",
            Tensor::from_f32(&[1, 1, 2], &[1., 4.]).unwrap(),
        )])
        .unwrap();
    let initial = head.pin().unwrap();
    let fork = initial.fork();
    let first_step = a
        .run(head.reserve(initial.version()).unwrap(), &[])
        .unwrap();
    assert_eq!(
        first_step.state.get().get("history").unwrap().to_vec_f32(),
        [3., 7.]
    );
    drop(a);
    let ticket = head.reserve(first_step.state.version()).unwrap();
    let candidate = b.stage(ticket.base().get(), &[]).unwrap();
    assert_eq!(
        candidate.state.get("history").unwrap().to_vec_f32(),
        [7., 13.]
    );
    assert_eq!(ticket.cancellation().cancel(), WriteOutcome::Aborted);
    assert_eq!(
        ticket.publish(candidate.state),
        Err(StateConflict::Cancelled)
    );
    assert_eq!(&head.version().unwrap(), first_step.state.version());
    let retry = b
        .run(head.reserve(first_step.state.version()).unwrap(), &[])
        .unwrap();
    assert_eq!(
        retry.state.get().get("history").unwrap().to_vec_f32(),
        [7., 13.]
    );
    let branch = c
        .run(fork.reserve(&fork.version().unwrap()).unwrap(), &[])
        .unwrap();
    assert_eq!(
        branch.state.get().get("history").unwrap().to_vec_f32(),
        [3., 7.]
    );
    let last = different
        .run(fork.reserve(branch.state.version()).unwrap(), &[])
        .unwrap();
    assert_eq!(
        last.state.get().get("history").unwrap().to_vec_f32(),
        [10., 20.]
    );
    assert_eq!(initial.get().get("history").unwrap().to_vec_f32(), [1., 4.]);
    let freed = stats().context_freed;
    drop((b, c));
    assert_eq!(stats().context_freed, freed + 1);
    assert_eq!(group.stats().ep_shared_contexts, 2);
    drop(different);
    assert_eq!(group.stats().ep_shared_contexts, 1);
    // The provider stays attached but cannot keep a dead binary resident.
    drop(bind(&first, owner.clone(), None));
    assert_eq!(stats().contexts_from_binary, 3);
}

#[test]
fn shared_binary_feedback_requires_matching_owner_target_and_static_tensors() {
    let (rt, telemetry) = mock_runtime(
        QnnConfig::htp().with_htp(|h| h.weight_sharing_enabled = true),
        false,
        false,
        false,
    );
    let loads = || telemetry.lock().unwrap().contexts_from_binary;
    let shared = QnnSharedContext::new(rt.clone()).unwrap();
    let graph = build_linear_graph(1, 2, 2, &[2., 0., 0., 2.], &[1., -1.]);
    let parts = partition_graph(&shared, &graph, None, false).unwrap();
    compile_partition(&shared, &graph, None, &parts[0], "step".into()).unwrap();
    let ep = QnnExecutionProvider::with_shared_context(shared, None);
    let mut binary = ep.save_context().unwrap();
    let model = context_replay::wrapper(&graph, "step", &binary);
    binary.covered_nodes = vec![model.nodes().values().next().unwrap().id()];
    let group = nxrt_ep_api::SharedWeightGroup::new("same");
    ep.attach_shared_weight_group(&group).unwrap();
    let session = group.attach_session("live");
    let foreign = nxrt_ep_api::SharedWeightGroup::new("same").attach_session("live");
    let _live = ep.bind_context(&model, &binary, Some(&session)).unwrap();
    assert!(ep.bind_context(&model, &binary, Some(&foreign)).is_err());
    let version = std::mem::replace(&mut binary.ep_version, "wrong".into());
    assert!(ep.bind_context(&model, &binary, Some(&session)).is_err());
    binary.ep_version = version;
    assert_eq!(loads(), 1);
    ep.bind_context(&model, &binary, None).unwrap();
    let target = std::mem::take(&mut binary.device_fingerprint);
    ep.bind_context(&model, &binary, Some(&session)).unwrap();
    binary.device_fingerprint = target;
    assert_eq!(loads(), 3);

    // Change only the first context tensor role in the mock wire format.
    let mut cursor = Cursor {
        buf: &binary.data,
        pos: MOCK_BIN_MAGIC.len(),
    };
    cursor.read_u32().unwrap(); // backend
    assert!(cursor.read_u32().unwrap() > 0);
    cursor.read_u32().unwrap(); // tensor ID
    cursor.read_str().unwrap(); // tensor name
    let offset = cursor.pos;
    assert_eq!(cursor.read_u32(), Some(QNN_TENSOR_TYPE_STATIC));
    binary.data.to_mut()[offset..offset + 4]
        .copy_from_slice(&QNN_TENSOR_TYPE_UPDATEABLE_STATIC.to_le_bytes());
    assert!(
        !rt.inspect_context_binary(&binary.data)
            .unwrap()
            .supports_shared_replay
    );
    for _ in 0..2 {
        ep.bind_context(&model, &binary, Some(&session)).unwrap();
    }
    assert_eq!(loads(), 5);
    assert_eq!(group.stats().ep_shared_contexts, 2);
}
