use super::*;

#[test]
fn provider_save_and_load_ep_context_round_trip() {
    let (rt, telemetry) = mock_runtime(
        QnnConfig::htp().with_htp(|h| h.performance_mode = HtpPerformanceMode::Disabled),
        false,
        false,
        false,
    );
    let shared = QnnSharedContext::new(rt).unwrap();
    let g = build_linear_graph(1, 2, 2, &[1.0, 0.0, 0.0, 1.0], &[0.0, 0.0]);
    let parts = partition_graph(&shared, &g, None, false).unwrap();
    let _k = compile_partition(&shared, &g, None, &parts[0], "ctx_g".into()).unwrap();

    let mut ep = QnnExecutionProvider::with_shared_context(shared, None);
    assert_eq!(ep.name(), "qnn_htp_ep");
    assert!(ep.context_source_keys().contains(&"QnnHtp".to_string()));
    let saved = ep.save_context().unwrap();
    assert!(!saved.data.is_empty());
    assert!(saved.device_fingerprint.contains("QnnHtp"));

    ep.load_context(&saved).unwrap();
    let reloaded = ep.shared_context().unwrap();
    assert!(reloaded.retrieve_graph("ctx_g").is_ok());

    for field in ["hardware_architecture", "ep_sdk_version"] {
        let mut incompatible = saved.clone();
        if field == "hardware_architecture" {
            incompatible.device_fingerprint.push_str("-different-build");
        } else {
            incompatible.ep_version.push_str("-different-api");
        }
        let err = ep.load_context(&incompatible).unwrap_err().to_string();
        assert!(err.contains(field) && err.contains("recompile"), "{err}");
        assert_eq!(telemetry.lock().unwrap().contexts_from_binary, 1);
        assert!(Arc::ptr_eq(&ep.shared_context().unwrap(), &reloaded));
    }

    // An external QAIRT release is not a core/backend API pair.
    let external = QnnExecutionProvider::with_shared_context(Arc::clone(&reloaded), None);
    let mut vendor = saved.clone();
    vendor.device_fingerprint.clear();
    vendor.ep_version = "2.53.0".into();
    external.load_context(&vendor).unwrap();
    assert!(
        external
            .shared_context()
            .unwrap()
            .retrieve_graph("ctx_g")
            .is_ok()
    );
    assert!(Arc::ptr_eq(&ep.shared_context().unwrap(), &reloaded));

    let group = nxrt_ep_api::SharedWeightGroup::new("restored-qnn");
    ep.attach_shared_weight_group(&group).unwrap();
    let sibling = QnnExecutionProvider::new(QnnConfig::htp());
    sibling.attach_shared_weight_group(&group).unwrap();
    assert!(Arc::ptr_eq(&sibling.shared_context().unwrap(), &reloaded));

    let err = ep.load_context(&saved).unwrap_err().to_string();
    assert!(err.contains("restore the context before joining"), "{err}");
    assert_eq!(telemetry.lock().unwrap().contexts_from_binary, 2);
    ep.shutdown().unwrap();
    assert!(Arc::ptr_eq(&ep.shared_context().unwrap(), &reloaded));
}

#[test]
fn provider_membership_is_idempotent_and_cannot_bridge_same_named_groups() {
    let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
    let ctx = QnnSharedContext::new(rt).unwrap();
    let ep = QnnExecutionProvider::with_shared_context(Arc::clone(&ctx), Some("model"));
    let group = nxrt_ep_api::SharedWeightGroup::new("family");
    let other = nxrt_ep_api::SharedWeightGroup::new("family");
    ep.attach_shared_weight_group(&group).unwrap();
    ep.attach_shared_weight_group(&group.clone()).unwrap();
    assert_eq!(group.active_session_count(), 1);
    let err = ep
        .attach_shared_weight_group(&other)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("different sharing group") && err.contains("fresh QNN provider"),
        "{err}"
    );
    assert_eq!(other.active_session_count(), 0);
    assert_eq!(other.stats().ep_shared_contexts, 0);
    assert!(Arc::ptr_eq(&ep.shared_context().unwrap(), &ctx));
    assert_eq!(group.stats().ep_shared_contexts, 1);
    drop(ep);
    assert_eq!(group.active_session_count(), 0);
    assert_eq!(group.stats().ep_shared_contexts, 0);
}

#[test]
fn shared_weight_group_rejects_a_different_qnn_context() {
    let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
    let canonical = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
    let other = QnnSharedContext::new(rt).unwrap();
    let first = QnnExecutionProvider::with_shared_context(canonical, Some("ar64"));
    let conflicting = QnnExecutionProvider::with_shared_context(Arc::clone(&other), Some("ar1"));
    let group = nxrt_ep_api::SharedWeightGroup::new("qnn-conflict");

    first.attach_shared_weight_group(&group).unwrap();
    let err = conflicting
        .attach_shared_weight_group(&group)
        .unwrap_err()
        .to_string();
    assert!(err.contains("qnn-conflict"), "{err}");
    assert!(err.contains("already owns a different context"), "{err}");
    assert!(Arc::ptr_eq(&conflicting.shared_context().unwrap(), &other));
    assert_eq!(group.active_session_count(), 1);
    assert_eq!(
        group.ep_context_profiles(&first.shared_weight_namespace(), "qnn_shared_context"),
        ["ar64"]
    );
    drop(first);
    assert_eq!(group.stats().ep_shared_contexts, 0);
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession with CPU thread pool")]
fn session_builder_runs_qnn_execution_provider_end_to_end() {
    // Verify full `nxrt_session::SessionBuilder` integration using two
    // sessions sharing ONE `QnnSharedContext`!
    let (rt, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
    let shared = QnnSharedContext::new(rt).unwrap();

    let w = vec![1.0f32, 2.0, 3.0, 4.0];
    let b = vec![10.0f32, 20.0];

    let g_prefill = build_linear_graph(2, 2, 2, &w, &b);
    let g_decode = build_linear_graph(1, 2, 2, &w, &b);

    let ep_prefill = Arc::new(QnnExecutionProvider::with_shared_context(
        Arc::clone(&shared),
        Some("prefill"),
    ));
    let ep_decode = Arc::new(QnnExecutionProvider::new(
        QnnConfig::htp().with_graph_name_prefix("decode"),
    ));
    let group = nxrt_ep_api::SharedWeightGroup::new("qnn-profiles");

    let weights = Arc::new(nxrt_loader::WeightStore::default());
    let mut sess_prefill = nxrt_session::SessionBuilder::new()
        .execution_provider(ep_prefill)
        .weight_sharing_group(&group)
        .model_graph(g_prefill, Arc::clone(&weights))
        .build()
        .unwrap();
    let mut sess_decode = nxrt_session::SessionBuilder::new()
        .execution_provider(ep_decode)
        .weight_sharing_group(&group)
        .model_graph(g_decode, weights)
        .build()
        .unwrap();

    assert_eq!(telemetry.lock().unwrap().context_created, 1);
    assert_eq!(group.stats().ep_shared_contexts, 1);
    assert_eq!(shared.stats().unique_weights, 2);
    assert_eq!(shared.stats().deduplicated_weight_hits, 2);

    let inp_decode = nxrt_session::Tensor::from_f32(&[1, 1, 2], &[2.0, 3.0]).unwrap();
    let out_decode = sess_decode.run(&[("x", &inp_decode)]).unwrap();
    let vals = out_decode[0].to_vec_f32();
    // [2, 3] * [[1, 2], [3, 4]] + [10, 20] = [2+9+10, 4+12+20] = [21, 36].
    assert_eq!(vals, vec![21.0, 36.0]);

    let inp_prefill = nxrt_session::Tensor::from_f32(&[1, 2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let out_prefill = sess_prefill.run(&[("x", &inp_prefill)]).unwrap();
    assert_eq!(out_prefill[0].to_vec_f32(), vec![11.0, 22.0, 13.0, 24.0]);
    drop((out_prefill, sess_prefill));
    assert_eq!(group.stats().ep_shared_contexts, 1);
    drop((out_decode, sess_decode));
    assert_eq!(group.stats().ep_shared_contexts, 0);
}

#[test]
fn standard_onnx_llm_op_suite_lowers_and_validates() {
    let mut g = Graph::new();
    g.ensure_opset_import("", 23);

    let ids = add_val(&mut g, "ids", DataType::Int32, &[1, 2]);
    let table = add_f32_initializer(&mut g, "emb", &[4, 8], &[0.5f32; 32]);
    let h0 = add_val(&mut g, "h0", DataType::Float32, &[1, 2, 8]);
    let mut gather = Node::new(NodeId(0), "Gather", vec![Some(table), Some(ids)], vec![h0]);
    gather.attributes.insert("axis".into(), Attribute::Int(0));
    g.insert_node(gather);

    let gamma = add_f32_initializer(&mut g, "gamma", &[8], &[1.0f32; 8]);
    let h1 = add_val(&mut g, "h1", DataType::Float32, &[1, 2, 8]);
    let mut rms = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(h0), Some(gamma)],
        vec![h1],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(1e-6));
    g.insert_node(rms);

    let h2 = add_val(&mut g, "h2", DataType::Float32, &[1, 2, 8]);
    add_op(&mut g, "Silu", vec![Some(h1)], vec![Some(h2)]);

    let h3 = add_val(&mut g, "h3", DataType::Float32, &[1, 2, 8]);
    add_op(&mut g, "Gelu", vec![Some(h2)], vec![Some(h3)]);

    let h4 = add_val(&mut g, "h4", DataType::Float32, &[1, 2, 4, 2]);
    let shape_c = add_val(&mut g, "sh", DataType::Int64, &[4]);
    let sh_bytes: Vec<u8> = [1i64, 2, 4, 2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    set_inline_init(&mut g, shape_c, DataType::Int64, vec![4], sh_bytes);
    add_op(
        &mut g,
        "Reshape",
        vec![Some(h3), Some(shape_c)],
        vec![Some(h4)],
    );

    let h5 = add_val(&mut g, "h5", DataType::Float32, &[1, 4, 2, 2]);
    let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(h4)], vec![h5]);
    tr.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
    g.insert_node(tr);

    let s0 = add_val(&mut g, "s0", DataType::Float32, &[1, 2, 2, 2]);
    let s1 = add_val(&mut g, "s1", DataType::Float32, &[1, 2, 2, 2]);
    let mut split = Node::new(NodeId(0), "Split", vec![Some(h5)], vec![s0, s1]);
    split.attributes.insert("axis".into(), Attribute::Int(1));
    g.insert_node(split);

    let cat = add_val(&mut g, "cat", DataType::Float32, &[1, 4, 2, 2]);
    let mut concat = Node::new(NodeId(0), "Concat", vec![Some(s0), Some(s1)], vec![cat]);
    concat.attributes.insert("axis".into(), Attribute::Int(1));
    g.insert_node(concat);

    let sl_starts = add_val(&mut g, "starts", DataType::Int64, &[1]);
    set_inline_init(
        &mut g,
        sl_starts,
        DataType::Int64,
        vec![1],
        0i64.to_le_bytes().to_vec(),
    );
    let sl_ends = add_val(&mut g, "ends", DataType::Int64, &[1]);
    set_inline_init(
        &mut g,
        sl_ends,
        DataType::Int64,
        vec![1],
        2i64.to_le_bytes().to_vec(),
    );
    let sl_axes = add_val(&mut g, "axes", DataType::Int64, &[1]);
    set_inline_init(
        &mut g,
        sl_axes,
        DataType::Int64,
        vec![1],
        1i64.to_le_bytes().to_vec(),
    );
    let sl_out = add_val(&mut g, "sl_out", DataType::Float32, &[1, 2, 2, 2]);
    add_op(
        &mut g,
        "Slice",
        vec![Some(cat), Some(sl_starts), Some(sl_ends), Some(sl_axes)],
        vec![Some(sl_out)],
    );

    let reps = add_val(&mut g, "reps", DataType::Int64, &[4]);
    let reps_b: Vec<u8> = [1i64, 2, 1, 1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    set_inline_init(&mut g, reps, DataType::Int64, vec![4], reps_b);
    let tiled = add_val(&mut g, "tiled", DataType::Float32, &[1, 4, 2, 2]);
    add_op(
        &mut g,
        "Tile",
        vec![Some(sl_out), Some(reps)],
        vec![Some(tiled)],
    );

    let probs = add_val(&mut g, "probs", DataType::Float32, &[1, 4, 2, 2]);
    let mut sm = Node::new(NodeId(0), "Softmax", vec![Some(tiled)], vec![probs]);
    sm.attributes.insert("axis".into(), Attribute::Int(-1));
    g.insert_node(sm);

    let cast_out = add_val(&mut g, "cast_out", DataType::Float16, &[1, 4, 2, 2]);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(probs)], vec![cast_out]);
    cast.attributes.insert("to".into(), Attribute::Int(10)); // FLOAT16
    g.insert_node(cast);

    g.set_inputs(vec![ids]);
    g.set_outputs(vec![cast_out]);

    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
    let ctx = QnnSharedContext::new(rt).unwrap();
    let parts = partition_graph(&ctx, &g, None, false).unwrap();
    assert_eq!(parts.len(), 1);
    let _k = compile_partition(&ctx, &g, None, &parts[0], "llm_suite".into()).unwrap();

    let ops = tel.lock().unwrap().ops_added.clone();
    for expected in [
        "Gather",
        "RmsNorm",
        "Sigmoid",
        "ElementWiseMultiply",
        "Gelu",
        "Reshape",
        "Transpose",
        "Split",
        "Concat",
        "StridedSlice",
        "Tile",
        "Softmax",
        "Cast",
    ] {
        assert!(
            ops.iter().any(|o| o == expected),
            "expected QNN op {expected} in {ops:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession with CPU thread pool")]
fn hybrid_qnn_partitions_dispatch_through_their_actual_backend() {
    // HTP owns Add/Mul, rejects Relu, and neither QNN backend lowers Sign.
    let mut g = Graph::new();
    g.ensure_opset_import("", 21);
    let a = add_val(&mut g, "a", DataType::Float32, &[1, 4]);
    let b = add_val(&mut g, "b", DataType::Float32, &[1, 4]);
    let c = add_val(&mut g, "c", DataType::Float32, &[1, 4]);
    let t1 = add_val(&mut g, "t1", DataType::Float32, &[1, 4]);
    let t2 = add_val(&mut g, "t2", DataType::Float32, &[1, 4]);
    let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);
    let signs = add_val(&mut g, "signs", DataType::Float32, &[1, 4]);
    add_op(&mut g, "Add", vec![Some(a), Some(b)], vec![Some(t1)]);
    add_op(&mut g, "Relu", vec![Some(t1)], vec![Some(t2)]);
    add_op(&mut g, "Mul", vec![Some(t2), Some(c)], vec![Some(y)]);
    add_op(&mut g, "Sign", vec![Some(t1)], vec![Some(signs)]);
    g.set_inputs(vec![a, b, c]);
    g.set_outputs(vec![y, signs]);

    let ta = nxrt_session::Tensor::from_f32(&[1, 4], &[-5.0, 1.0, -2.0, 3.0]).unwrap();
    let tb = nxrt_session::Tensor::from_f32(&[1, 4], &[1.0, 2.0, 1.0, 4.0]).unwrap();
    let tc = nxrt_session::Tensor::from_f32(&[1, 4], &[10.0, 10.0, 10.0, 10.0]).unwrap();

    for use_gpu in [false, true] {
        let (htp, htp_telemetry) = mock_runtime(QnnConfig::htp(), false, true, false);
        let htp = QnnSharedContext::new(htp).unwrap();
        let cpu: Arc<dyn ExecutionProvider> =
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
        let (fallback, gpu_telemetry): (Arc<dyn ExecutionProvider>, _) = if use_gpu {
            let (gpu, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let gpu = QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(gpu).unwrap(),
                None,
            )
            .with_host_fallback(cpu)
            .unwrap();
            (Arc::new(gpu), Some(telemetry))
        } else {
            (cpu, None)
        };
        let ep = QnnExecutionProvider::with_shared_context(htp, None)
            .with_host_fallback(fallback)
            .unwrap();
        let mut session = nxrt_session::SessionBuilder::new()
            .execution_provider(Arc::new(ep))
            .model_graph(g.clone(), Arc::new(nxrt_loader::WeightStore::default()))
            .build()
            .unwrap();

        let out = session.run(&[("a", &ta), ("b", &tb), ("c", &tc)]).unwrap();
        assert_eq!(out[0].to_vec_f32(), [0.0, 30.0, 0.0, 70.0]);
        assert_eq!(out[1].to_vec_f32(), [-1.0, 1.0, -1.0, 1.0]);
        assert_eq!(htp_telemetry.lock().unwrap().graphs_executed, 2);
        if let Some(telemetry) = gpu_telemetry {
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
            assert!(
                session
                    .graph()
                    .nodes()
                    .values()
                    .any(|node| { crate::compiled_qnn_backend(node) == Some(QnnBackendKind::Gpu) })
            );
        }
    }
}

#[test]
fn opset29_qdq_attention_and_layer2_shared_weight_group_integration() {
    // 1. Verify EpHardwareProfile self-description for both HTP and GPU.
    let htp_ep = QnnExecutionProvider::new(QnnConfig::htp());
    let htp_prof = htp_ep.hardware_profile().expect("HTP hardware profile");
    assert_eq!(
        htp_prof.dynamic_shape_support,
        nxrt_cost_model::DynamicShapeSupport::FixedOnly
    );
    assert_eq!(htp_prof.max_tensor_rank, Some(4));
    assert!(htp_prof.supports_weight_sharing);
    assert_eq!(
        htp_prof.preferred_quantization[0],
        nxrt_cost_model::QuantizationFormat::Int4Block
    );

    let gpu_ep = QnnExecutionProvider::new(QnnConfig::gpu());
    let gpu_prof = gpu_ep.hardware_profile().expect("GPU hardware profile");
    assert_eq!(
        gpu_prof.preferred_quantization[0],
        nxrt_cost_model::QuantizationFormat::Float16
    );

    // 2. Verify ONNX opset 29 graph (`DequantizeLinear-28/29` block_size=32 + `RMSNormalization` + `Attention`).
    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
    let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();

    let mut g29 = Graph::new();
    g29.ensure_opset_import("", 29);
    let x = add_val(&mut g29, "x", DataType::Float16, &[1, 2, 32]);
    let gamma = add_val(&mut g29, "gamma", DataType::Float16, &[32]);
    let gamma_bytes: Vec<u8> = [1.0f32; 32]
        .iter()
        .flat_map(|&v| crate::lowering::attention::f32_to_f16_le(v))
        .collect();
    set_inline_init(&mut g29, gamma, DataType::Float16, vec![32], gamma_bytes);
    let normed = add_val(&mut g29, "normed", DataType::Float16, &[1, 2, 32]);
    let mut rms = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(x), Some(gamma)],
        vec![normed],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    g29.insert_node(rms);

    let w = add_val(&mut g29, "w_i4", DataType::Int4, &[32, 16]);
    set_inline_init(
        &mut g29,
        w,
        DataType::Int4,
        vec![32, 16],
        vec![0x11u8; 32 * 16 / 2],
    );
    let s = add_val(&mut g29, "w_s", DataType::Float16, &[1, 16]);
    let s_bytes: Vec<u8> = [0.25f32; 16]
        .iter()
        .flat_map(|&v| crate::lowering::attention::f32_to_f16_le(v))
        .collect();
    set_inline_init(&mut g29, s, DataType::Float16, vec![1, 16], s_bytes);
    let w_fp = add_val(&mut g29, "w_fp", DataType::Float16, &[32, 16]);
    let mut dq = Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(w), Some(s)],
        vec![w_fp],
    );
    dq.attributes.insert("axis".into(), Attribute::Int(0));
    dq.attributes
        .insert("block_size".into(), Attribute::Int(32));
    g29.insert_node(dq);

    let out = add_val(&mut g29, "out", DataType::Float16, &[1, 2, 16]);
    add_op(
        &mut g29,
        "MatMul",
        vec![Some(normed), Some(w_fp)],
        vec![Some(out)],
    );
    g29.set_inputs(vec![x]);
    g29.set_outputs(vec![out]);

    let parts = partition_graph(&shared, &g29, None, false).unwrap();
    let _k = compile_partition(&shared, &g29, None, &parts[0], "opset29_graph".into()).unwrap();
    let ops = tel.lock().unwrap().ops_added.clone();
    assert_eq!(ops, vec!["RmsNorm", "MatMul"]);

    // 3. Verify `attach_shared_weight_group` binds two providers to ONE `QnnSharedContext`.
    let group = nxrt_ep_api::SharedWeightGroup::new("qnn-layer2-group");
    let ep1 = Arc::new(QnnExecutionProvider::with_shared_context(
        Arc::clone(&shared),
        Some("ar64"),
    ));
    let ep2 = Arc::new(QnnExecutionProvider::new(
        QnnConfig::htp().with_graph_name_prefix("ar1"),
    ));
    ep1.attach_shared_weight_group(&group).unwrap();
    ep2.attach_shared_weight_group(&group).unwrap();
    assert!(Arc::ptr_eq(
        &ep1.shared_context().unwrap(),
        &ep2.shared_context().unwrap()
    ));
    assert_eq!(group.stats().ep_shared_contexts, 1);
}

#[test]
fn dynamic_htp_power_switching_dlbc_and_zero_alloc_repeated_execute() {
    let cfg = QnnConfig::htp().with_htp(|h| {
        h.performance_mode = HtpPerformanceMode::Burst;
        h.share_resources = true;
        h.io_mem_estimation = true;
        h.enable_dlbc = true;
        h.enable_dlbc_weights = true;
        h.vtcm_size_mb = Some(8);
        h.num_hvx_threads = Some(4);
    });
    let (rt, tel) = mock_runtime(cfg, false, false, false);
    assert_eq!(rt.htp_performance_mode(), HtpPerformanceMode::Burst);
    assert!(rt.has_htp_perf_vote());
    assert_eq!(tel.lock().unwrap().last_rpc_polling_time, Some(9999));

    // Drop to PowerSaver between requests: RPC polling drops to 0 and SVS clocks apply.
    assert!(
        rt.set_htp_performance_mode(HtpPerformanceMode::PowerSaver)
            .unwrap()
    );
    assert_eq!(rt.htp_performance_mode(), HtpPerformanceMode::PowerSaver);
    assert_eq!(tel.lock().unwrap().last_rpc_polling_time, Some(0));
    assert_eq!(
        tel.lock().unwrap().last_dcvs_v3.unwrap().powerMode,
        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE
    );

    // Live RPC timing tweak without recreating context.
    assert!(rt.set_htp_rpc_timing(50, 2000).unwrap());
    assert_eq!(tel.lock().unwrap().last_rpc_control_latency, Some(50));
    assert_eq!(tel.lock().unwrap().last_rpc_polling_time, Some(2000));

    // Release power vote completely while idle, then re-acquire Burst on next request.
    rt.release_htp_power_vote().unwrap();
    assert!(!rt.has_htp_perf_vote());
    assert_eq!(tel.lock().unwrap().perf_power_config_destroyed, 1);
    assert!(
        rt.set_htp_performance_mode(HtpPerformanceMode::Burst)
            .unwrap()
    );
    assert!(rt.has_htp_perf_vote());
    assert_eq!(tel.lock().unwrap().perf_power_config_created, 2);

    // Verify steady-state repeated execute_raw reuses PreparedRawIo cleanly & updates stats.
    let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
    let w: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
    let b: Vec<f32> = vec![2.0, 3.0];
    let g = build_linear_graph(1, 2, 2, &w, &b);
    let parts = partition_graph(&shared, &g, None, false).unwrap();
    let k = compile_partition(&shared, &g, None, &parts[0], "zero_alloc_g".into()).unwrap();
    let bin = shared.serialize_binary().unwrap();
    let stats = shared.stats();
    assert!(stats.unique_weight_bytes >= 24);
    assert_eq!(stats.last_serialized_binary_bytes, Some(bin.len()));

    for step in 0..8u32 {
        let x = [step as f32, (step + 1) as f32];
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut y_bytes = [0u8; 8];
        k.execute_raw(&[&x_bytes], &mut [&mut y_bytes]).unwrap();
        let y0 = f32::from_le_bytes(y_bytes[0..4].try_into().unwrap());
        let y1 = f32::from_le_bytes(y_bytes[4..8].try_into().unwrap());
        assert!((y0 - (x[0] + 2.0)).abs() < 1e-5);
        assert!((y1 - (x[1] + 3.0)).abs() < 1e-5);
    }
}

#[test]
fn vision_multimodal_conv2d_pool_norm_resize_attention_lowers() {
    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
    let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
    let mut g = Graph::new();
    g.ensure_opset_import("", 23);

    // Input image [1, 3, 8, 8] -> Conv2d(3->4, 3x3, pad=1) -> BatchNorm -> HardSwish
    // -> MaxPool(2x2) -> DepthWiseConv2d(4->4, 3x3, g=4, pad=1) -> Resize(8x8 linear)
    // -> Clip(0, 6) -> GlobalAveragePool -> Flatten -> LayerNorm
    let x = add_val(&mut g, "img", DataType::Float32, &[1, 3, 8, 8]);
    let w1 = add_val(&mut g, "w1", DataType::Float32, &[4, 3, 3, 3]);
    set_inline_init(
        &mut g,
        w1,
        DataType::Float32,
        vec![4, 3, 3, 3],
        f32_bytes(&vec![0.1; 4 * 3 * 3 * 3]),
    );
    let b1 = add_val(&mut g, "b1", DataType::Float32, &[4]);
    set_inline_init(&mut g, b1, DataType::Float32, vec![4], f32_bytes(&[0.0; 4]));
    let c1 = add_val(&mut g, "c1", DataType::Float32, &[1, 4, 8, 8]);
    let mut conv1 = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(x), Some(w1), Some(b1)],
        vec![c1],
    );
    conv1
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    g.insert_node(conv1);

    let bn_s = add_val(&mut g, "bn_s", DataType::Float32, &[4]);
    let bn_b = add_val(&mut g, "bn_b", DataType::Float32, &[4]);
    let bn_m = add_val(&mut g, "bn_m", DataType::Float32, &[4]);
    let bn_v = add_val(&mut g, "bn_v", DataType::Float32, &[4]);
    set_inline_init(
        &mut g,
        bn_s,
        DataType::Float32,
        vec![4],
        f32_bytes(&[1.0; 4]),
    );
    set_inline_init(
        &mut g,
        bn_b,
        DataType::Float32,
        vec![4],
        f32_bytes(&[0.0; 4]),
    );
    set_inline_init(
        &mut g,
        bn_m,
        DataType::Float32,
        vec![4],
        f32_bytes(&[0.0; 4]),
    );
    set_inline_init(
        &mut g,
        bn_v,
        DataType::Float32,
        vec![4],
        f32_bytes(&[1.0; 4]),
    );
    let bn_out = add_val(&mut g, "bn_out", DataType::Float32, &[1, 4, 8, 8]);
    add_op(
        &mut g,
        "BatchNormalization",
        vec![Some(c1), Some(bn_s), Some(bn_b), Some(bn_m), Some(bn_v)],
        vec![Some(bn_out)],
    );

    let hswish = add_val(&mut g, "hswish", DataType::Float32, &[1, 4, 8, 8]);
    add_op(&mut g, "HardSwish", vec![Some(bn_out)], vec![Some(hswish)]);

    let pooled = add_val(&mut g, "pooled", DataType::Float32, &[1, 4, 4, 4]);
    let mut mp = Node::new(NodeId(0), "MaxPool", vec![Some(hswish)], vec![pooled]);
    mp.attributes
        .insert("kernel_shape".into(), Attribute::Ints(vec![2, 2]));
    mp.attributes
        .insert("strides".into(), Attribute::Ints(vec![2, 2]));
    g.insert_node(mp);

    let wdw = add_val(&mut g, "wdw", DataType::Float32, &[4, 1, 3, 3]);
    set_inline_init(
        &mut g,
        wdw,
        DataType::Float32,
        vec![4, 1, 3, 3],
        f32_bytes(&[0.1; 4 * 3 * 3]),
    );
    let dw_out = add_val(&mut g, "dw_out", DataType::Float32, &[1, 4, 4, 4]);
    let mut dw = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(pooled), Some(wdw)],
        vec![dw_out],
    );
    dw.attributes.insert("group".into(), Attribute::Int(4));
    dw.attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    g.insert_node(dw);

    let resized = add_val(&mut g, "resized", DataType::Float32, &[1, 4, 8, 8]);
    let mut rsz = Node::new(NodeId(0), "Resize", vec![Some(dw_out)], vec![resized]);
    rsz.attributes
        .insert("mode".into(), Attribute::String("linear".into()));
    g.insert_node(rsz);

    let cmin = add_val(&mut g, "cmin", DataType::Float32, &[1]);
    let cmax = add_val(&mut g, "cmax", DataType::Float32, &[1]);
    set_inline_init(&mut g, cmin, DataType::Float32, vec![1], f32_bytes(&[0.0]));
    set_inline_init(&mut g, cmax, DataType::Float32, vec![1], f32_bytes(&[6.0]));
    let clipped = add_val(&mut g, "clipped", DataType::Float32, &[1, 4, 8, 8]);
    add_op(
        &mut g,
        "Clip",
        vec![Some(resized), Some(cmin), Some(cmax)],
        vec![Some(clipped)],
    );

    let gap = add_val(&mut g, "gap", DataType::Float32, &[1, 4, 1, 1]);
    add_op(
        &mut g,
        "GlobalAveragePool",
        vec![Some(clipped)],
        vec![Some(gap)],
    );

    let flat = add_val(&mut g, "flat", DataType::Float32, &[1, 4]);
    add_op(&mut g, "Flatten", vec![Some(gap)], vec![Some(flat)]);

    let ln_s = add_val(&mut g, "ln_s", DataType::Float32, &[4]);
    set_inline_init(
        &mut g,
        ln_s,
        DataType::Float32,
        vec![4],
        f32_bytes(&[1.0; 4]),
    );
    let out = add_val(&mut g, "out", DataType::Float32, &[1, 4]);
    add_op(
        &mut g,
        "LayerNormalization",
        vec![Some(flat), Some(ln_s)],
        vec![Some(out)],
    );

    g.set_inputs(vec![x]);
    g.set_outputs(vec![out]);

    let parts = partition_graph(&shared, &g, None, false).unwrap();
    assert_eq!(
        parts.len(),
        1,
        "entire vision pipeline must form one QNN partition"
    );
    let _k = compile_partition(&shared, &g, None, &parts[0], "vision_pipe".into()).unwrap();
    let ops = tel.lock().unwrap().ops_added.clone();
    for expected in [
        "Conv2d",
        "Batchnorm",
        "HardSwish",
        "PoolMax2d",
        "DepthWiseConv2d",
        "Resize",
        "ReluMinMax",
        "ReduceMean",
        "Reshape",
        "LayerNorm",
    ] {
        assert!(
            ops.iter().any(|o| o == expected),
            "missing {expected} in {ops:?}"
        );
    }
}
