use super::*;

#[test]
fn gpu_config_sets_perf_hint_and_precision_without_htp_perf_vote() {
    let cfg = QnnConfig::gpu().with_gpu(|g| g.precision = GpuPrecision::Float16);
    let (rt, tel) = mock_runtime(cfg, false, false, false);
    assert!(!rt.has_htp_perf_vote());
    let ctx = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
    assert_eq!(
        tel.lock().unwrap().gpu_perf_hint_seen,
        Some(QNN_GPU_CONTEXT_PERF_HINT_HIGH)
    );
    let _gh = ctx.create_graph("gpu_fp16").unwrap();
    assert_eq!(
        tel.lock().unwrap().gpu_precision_seen,
        Some(QNN_GPU_PRECISION_FP16)
    );
}

#[test]
#[cfg_attr(miri, ignore = "exercises OS dynamic library loader (dlopen)")]
fn missing_library_degrades_gracefully_with_actionable_error() {
    let cfg = QnnConfig::htp().with_backend_library("/nonexistent/path/QnnHtp_missing.so");
    let err = QnnRuntime::new(cfg).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("QnnHtp"), "error should name backend: {msg}");
    assert!(
        msg.contains("QnnConfig::with_backend_library"),
        "error should explain how to configure path: {msg}"
    );
}

#[test]
fn rejects_microsoft_contrib_ops_with_actionable_message() {
    let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
    let ctx = QnnSharedContext::new(rt).unwrap();

    for op_name in ["MatMulNBits", "GroupQueryAttention"] {
        let mut g = Graph::new();
        g.ensure_opset_import("com.microsoft", 1);
        let x = add_val(&mut g, "x", DataType::Float32, &[1, 4]);
        let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);
        let mut node = Node::new(NodeId(0), op_name, vec![Some(x)], vec![y]);
        node.set_domain("com.microsoft");
        g.insert_node(node);
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);

        let err = partition_graph(&ctx, &g, None, false).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(op_name), "missing op name: {msg}");
        assert!(
            msg.contains("standard ONNX"),
            "missing standard ONNX remediation: {msg}"
        );
    }
}

#[test]
fn unsupported_context_weight_returns_backing_once() {
    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, true);
    let shared = QnnSharedContext::new(rt).unwrap();
    let register = |weight: f32| {
        shared
            .register_weight(
                QNN_DATATYPE_FLOAT_32,
                &[1],
                &QuantEncoding::None,
                &weight.to_le_bytes(),
            )
            .unwrap()
    };

    let (first, backing) = register(1.0);
    assert!(
        tel.lock()
            .unwrap()
            .unsupported_context_weight_buffer
            .take()
            .is_some(),
        "expected the mock QNN call to reject the first weight"
    );
    assert!(!first.is_context_tensor);
    assert_eq!(
        backing
            .expect("rejection must return the prepared backing, regardless of allocator reuse")
            .id(),
        0
    );

    let (next, backing) = register(2.0);
    assert_ne!(next.weight_id, first.weight_id);
    assert!(!next.is_context_tensor);
    assert!(
        backing.is_none(),
        "a disabled probe must not return backing"
    );

    let (hit, backing) = register(1.0);
    assert_eq!(hit.weight_id, first.weight_id);
    assert!(backing.is_none(), "a cache hit must not return backing");
    assert!(
        tel.lock()
            .unwrap()
            .unsupported_context_weight_buffer
            .is_none()
    );
}

#[test]
fn unsupported_context_weight_reuses_backing_in_graph() {
    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, true);
    let shared = QnnSharedContext::new(rt).unwrap();
    let compile = |rows, name: &str| {
        let graph = build_linear_graph(rows, 2, 2, &[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0]);
        let parts = partition_graph(&shared, &graph, None, false).unwrap();
        compile_partition(&shared, &graph, None, &parts[0], name.into()).unwrap()
    };
    let decode = compile(1, "local_decode");
    let prefill = compile(2, "local_prefill");
    {
        let telemetry = tel.lock().unwrap();
        assert_eq!(telemetry.context_tensors_created, 0);
        let rejected = telemetry
            .unsupported_context_weight_buffer
            .expect("expected a real rejected context-tensor registration");
        assert_ne!(rejected, 0);
        assert_eq!(telemetry.first_graph_weight_buffer, Some(rejected));
    }
    assert_eq!(shared.stats().unique_weights, 2);
    assert_eq!(shared.stats().deduplicated_weight_hits, 2);
    assert_eq!(shared.unique_weight_bytes(), 6 * size_of::<f32>());

    for (kernel, rows) in [(decode, 1), (prefill, 2)] {
        let x = [2.0f32, 3.0].repeat(rows);
        let input: Vec<_> = x.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut output = vec![0xFF; input.len()];
        kernel.execute_raw(&[&input], &mut [&mut output]).unwrap();
        let result: Vec<_> = output
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(result, [21.0, 36.0].repeat(rows));
    }
}

#[test]
fn cross_session_shared_context_deduplicates_weights_and_round_trips_single_bin() {
    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
    let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();

    // Identical weight matrix W (4x3) and bias B (3) shared across two independent
    // sessions: AR-4 prefill and AR-1 decode!
    let w_vals: Vec<f32> = (1..=12).map(|v| v as f32 * 0.25).collect();
    let b_vals = vec![0.5f32, -0.5, 1.0];

    let g_prefill = build_linear_graph(4, 4, 3, &w_vals, &b_vals);
    let g_decode = build_linear_graph(1, 4, 3, &w_vals, &b_vals);

    let p_prefill = partition_graph(&shared, &g_prefill, None, false).unwrap();
    let k_prefill = compile_partition(
        &shared,
        &g_prefill,
        None,
        &p_prefill[0],
        "ar4_prefill".into(),
    )
    .unwrap();

    let p_decode = partition_graph(&shared, &g_decode, None, false).unwrap();
    let k_decode =
        compile_partition(&shared, &g_decode, None, &p_decode[0], "ar1_decode".into()).unwrap();

    // Verify cross-session deduplication: W + B = 2 unique weights registered ONCE,
    // reused TWICE by decode with exact byte savings!
    let stats = shared.stats();
    assert_eq!(stats.unique_weights, 2);
    assert_eq!(stats.deduplicated_weight_hits, 2);
    assert_eq!(
        stats.deduplicated_bytes_saved,
        ((w_vals.len() + b_vals.len()) * 4) as u64
    );
    assert_eq!(stats.graphs_compiled, 2);
    assert_eq!(tel.lock().unwrap().context_tensors_created, 2);
    assert_eq!(tel.lock().unwrap().htp_opt_level_seen, Some(3.0));

    // Execute prefill & decode on the live shared context.
    let x_decode = [1.0f32, 2.0, 3.0, 4.0];
    let x_decode_bytes: Vec<u8> = x_decode.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut y_decode_bytes = vec![0u8; 3 * 4];
    k_decode
        .execute_raw(&[&x_decode_bytes], &mut [&mut y_decode_bytes])
        .unwrap();
    let y_live: Vec<f32> = y_decode_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    // Expected: y[j] = sum_k x[k]*W[k,j] + b[j].
    let mut expected = [0.0f32; 3];
    for j in 0..3 {
        let mut acc = b_vals[j];
        for k in 0..4 {
            acc += x_decode[k] * w_vals[k * 3 + j];
        }
        expected[j] = acc;
    }
    for (a, b) in y_live.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-5, "live mismatch: {a} vs {b}");
    }

    // Serialize BOTH graphs + ONE shared weight bank into ONE single `.bin`!
    let bin = shared.serialize_binary().unwrap();
    assert!(!bin.is_empty());

    // Inspect `.bin` via QnnSystemContext!
    let meta = shared.inspect_binary(&bin).unwrap();
    assert_eq!(meta.backend_id, QNN_BACKEND_ID_HTP);
    assert_eq!(meta.num_context_tensors, 2);
    assert_eq!(meta.graph_names, vec!["ar1_decode", "ar4_prefill"]);

    // Reload `.bin` into a brand-new `QnnSharedContext` and run BOTH graphs!
    let reloaded = QnnSharedContext::from_binary(Arc::clone(&rt), &bin).unwrap();

    let k_decode_reloaded = QnnCompiledGraphKernel::new(
        Arc::clone(&reloaded),
        "ar1_decode".into(),
        k_decode.input_specs().to_vec(),
        k_decode.output_specs().to_vec(),
    )
    .unwrap();
    let mut y_reloaded_bytes = vec![0u8; 3 * 4];
    k_decode_reloaded
        .execute_raw(&[&x_decode_bytes], &mut [&mut y_reloaded_bytes])
        .unwrap();
    let y_reloaded: Vec<f32> = y_reloaded_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(y_live, y_reloaded);

    let k_prefill_reloaded = QnnCompiledGraphKernel::new(
        Arc::clone(&reloaded),
        "ar4_prefill".into(),
        k_prefill.input_specs().to_vec(),
        k_prefill.output_specs().to_vec(),
    )
    .unwrap();
    let x_prefill_bytes: Vec<u8> = (0..16).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let mut y_prefill_bytes = vec![0u8; 12 * 4];
    k_prefill_reloaded
        .execute_raw(&[&x_prefill_bytes], &mut [&mut y_prefill_bytes])
        .unwrap();
    assert_eq!(reloaded.stats().graphs_retrieved, 2);
}

#[test]
fn qdq_int4_block32_fuses_directly_on_htp_and_falls_back_to_dq_matmul_on_gpu() {
    // Build pure standard ONNX opset 21 `DequantizeLinear(INT4, axis=0, block_size=32) -> MatMul`.
    let k = 32usize;
    let n = 4usize;
    let mut g = Graph::new();
    g.ensure_opset_import("", 21);

    let x = add_val(&mut g, "x", DataType::Float32, &[1, k]);
    // Pack K*N = 128 signed 4-bit weights (alternating +1 and +2).
    let mut packed = vec![0u8; (k * n).div_ceil(2)];
    for idx in 0..(k * n) {
        let v: u8 = if idx % 2 == 0 { 1 } else { 2 };
        if idx % 2 == 0 {
            packed[idx / 2] |= v & 0x0F;
        } else {
            packed[idx / 2] |= (v & 0x0F) << 4;
        }
    }
    let w = add_val(&mut g, "w_int4", DataType::Int4, &[k, n]);
    set_inline_init(&mut g, w, DataType::Int4, vec![k, n], packed);

    let scales = vec![0.5f32; n]; // [K/32=1, N=4]
    let s = add_f32_initializer(&mut g, "w_scale", &[1, n], &scales);
    let dq_out = add_val(&mut g, "w_fp", DataType::Float32, &[k, n]);
    let mut dq_node = Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(w), Some(s)],
        vec![dq_out],
    );
    dq_node.attributes.insert("axis".into(), Attribute::Int(0));
    dq_node
        .attributes
        .insert("block_size".into(), Attribute::Int(32));
    g.insert_node(dq_node);

    let y = add_val(&mut g, "y", DataType::Float32, &[1, n]);
    add_op(&mut g, "MatMul", vec![Some(x), Some(dq_out)], vec![Some(y)]);
    g.set_inputs(vec![x]);
    g.set_outputs(vec![y]);

    // 1. HTP accepts fused quantized-weight MatMul directly -> single QNN `MatMul` op!
    let config = QnnConfig::htp();
    #[cfg(feature = "fusion-ablation")]
    let config = QnnConfig {
        ablation: config.ablation.observed(),
        ..config
    };
    #[cfg(feature = "fusion-ablation")]
    let report = config.ablation.clone();
    let (rt_htp, tel_htp) = mock_runtime(config, false, false, false);
    let ctx_htp = QnnSharedContext::new(rt_htp).unwrap();
    let parts_htp = partition_graph(&ctx_htp, &g, None, false).unwrap();
    assert_eq!(parts_htp.len(), 1);
    #[cfg(feature = "fusion-ablation")]
    {
        assert!(report.partitions().is_empty());
        assert_eq!(
            report.snapshot()[&crate::fusion::Rules::QnnQdqMatMul].changed,
            0
        );
    }
    let k_htp = compile_partition(&ctx_htp, &g, None, &parts_htp[0], "htp_qdq".into()).unwrap();
    #[cfg(feature = "fusion-ablation")]
    {
        assert_eq!(report.partitions(), vec![vec!["MatMul".to_string()]]);
        assert_eq!(
            report.snapshot()[&crate::fusion::Rules::QnnQdqMatMul].changed,
            1
        );
    }
    assert_eq!(tel_htp.lock().unwrap().ops_added, vec!["MatMul"]);

    // Execute and verify exact dequantized dot product!
    // Each column j has 32 elements of value (if j%2==0 { 1 } else { 2 }) * 0.5
    // (since k*n is row-major with n=4 even, col j has constant nibble!).
    let x_bytes: Vec<u8> = vec![1.0f32; k]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut y_bytes = vec![0u8; n * 4];
    k_htp.execute_raw(&[&x_bytes], &mut [&mut y_bytes]).unwrap();
    let y_vals: Vec<f32> = y_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(y_vals, [16.0, 32.0, 16.0, 32.0]);
    drop((k_htp, parts_htp, ctx_htp, tel_htp));
    #[cfg(feature = "fusion-ablation")]
    {
        drop(report);
        let mut config = QnnConfig::htp();
        config.ablation = config
            .ablation
            .without_exact([crate::fusion::Rules::QnnQdqMatMul])
            .observed();
        let disabled = config.ablation.clone();
        let (rt, _) = mock_runtime(config, false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let control = partition_graph(&ctx, &g, None, false).unwrap();
        assert_eq!(control.len(), 1);
        let kernel = compile_partition(&ctx, &g, None, &control[0], "disabled".into()).unwrap();
        assert_eq!(disabled.partitions(), vec![vec!["Dequantize", "MatMul"]]);
        let counts = &disabled.snapshot()[&crate::fusion::Rules::QnnQdqMatMul];
        assert_eq!(
            (counts.proposals, counts.skipped, counts.changed),
            (1, 1, 0)
        );
        let mut result = vec![0xee; n * 4];
        kernel.execute_raw(&[&x_bytes], &mut [&mut result]).unwrap();
        assert_eq!(result, y_bytes);
    }

    let model = {
        let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        assert_eq!(crate::lowering::rewrite_qdq(&rt, &mut g, None).unwrap(), 1);
        assert_eq!(
            g.nodes().values().next().unwrap().op_type,
            "QdqWeightMatMul"
        );
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap()
    };
    drop(g);
    let g = nxrt_loader::load_model_ir_bytes(&model, &Default::default()).unwrap();
    drop(model);
    let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
    let ctx = QnnSharedContext::new(rt).unwrap();
    let parts = partition_graph(&ctx, &g, None, false).unwrap();
    let kernel = compile_partition(&ctx, &g, None, &parts[0], "reloaded".into()).unwrap();
    let mut replay = vec![0u8; n * 4];
    kernel.execute_raw(&[&x_bytes], &mut [&mut replay]).unwrap();
    assert_eq!(y_bytes, replay);
    // 2. GPU mock rejecting direct INT4 MatMul -> dynamic fallback to `Dequantize -> MatMul`!
    let (rt_gpu, tel_gpu) = mock_runtime(QnnConfig::gpu(), true, false, false);
    let ctx_gpu = QnnSharedContext::new(rt_gpu).unwrap();
    let parts_gpu = partition_graph(&ctx_gpu, &g, None, false).unwrap();
    let k_gpu = compile_partition(&ctx_gpu, &g, None, &parts_gpu[0], "gpu_qdq".into()).unwrap();
    let mut gpu_output = vec![0xee; n * 4];
    k_gpu
        .execute_raw(&[&x_bytes], &mut [&mut gpu_output])
        .unwrap();
    assert_eq!(gpu_output, y_bytes);
    assert_eq!(
        tel_gpu.lock().unwrap().ops_added,
        vec!["Dequantize", "MatMul"]
    );
    drop((g, parts, ctx, k_gpu, parts_gpu, ctx_gpu));
    check_htp_binary("QdqWeightMatMul", kernel, |cached| {
        let mut restored = vec![0xee; n * 4];
        cached
            .execute_raw(&[&x_bytes], &mut [&mut restored])
            .unwrap();
        assert_eq!(restored, y_bytes);
    });
}

#[cfg(feature = "fusion-ablation")]
#[test]
fn qdq_regions_report_only_finalized_units() {
    use crate::fusion::Rules as R;
    use nxrt_optimizer::ablation::Ablation;

    let cases = [
        ("Split", R::QnnQdqSplit),
        ("Add", R::QnnQdqBinary),
        ("Sub", R::QnnQdqBinary),
        ("Mul", R::QnnQdqBinary),
        ("MatMul", R::QnnQdqActivationMatMul),
        ("Sigmoid", R::QnnQdqUnary),
        ("Gelu", R::QnnQdqUnary),
        ("Softmax", R::QnnQdqUnary),
        ("Transpose", R::QnnQdqUnary),
        ("Bias", R::QnnQdqBias),
        ("Concat", R::QnnQdqConcat),
        ("Reshape", R::QnnQdqReshape),
        ("Relu", R::QnnQdqUnary),
    ];
    // The block-32 test exercises the weight parent itself. Every
    // other optional site must have a concrete source graph here.
    for entry in R::RULES {
        if entry.optional() && *entry != R::QnnQdqMatMul {
            assert!(
                cases
                    .iter()
                    .any(|(_, rule)| entry == rule || entry.key() == rule.family()),
                "missing executable QNN control for {entry:?}"
            );
        }
    }
    for (op, rule) in cases {
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);
        let scale = add_f32_initializer(&mut g, "s", &[], &[0.25]);
        let zp = add_val(&mut g, "zp", DataType::Uint16, &[]);
        set_inline_init(
            &mut g,
            zp,
            DataType::Uint16,
            vec![],
            128u16.to_le_bytes().to_vec(),
        );
        let mut inputs = Vec::new();
        let mut args = Vec::new();
        for name in if matches!(op, "Add" | "Sub" | "Mul" | "MatMul" | "Concat") {
            &["a", "b"][..]
        } else {
            &["a"][..]
        } {
            let x = add_val(&mut g, name, DataType::Uint16, &[2, 2]);
            let f = add_val(&mut g, &format!("{name}_fp"), DataType::Float32, &[2, 2]);
            add_op(
                &mut g,
                "DequantizeLinear",
                vec![Some(x), Some(scale), Some(zp)],
                vec![Some(f)],
            );
            inputs.push(x);
            args.push(Some(f));
        }
        let dims = match op {
            "Reshape" => {
                let shape = add_val(&mut g, "shape", DataType::Int64, &[2]);
                set_inline_init(
                    &mut g,
                    shape,
                    DataType::Int64,
                    vec![2],
                    [1i64, 4].into_iter().flat_map(i64::to_le_bytes).collect(),
                );
                args.push(Some(shape));
                [1, 4]
            }
            "Bias" => {
                args.push(Some(add_f32_initializer(&mut g, "bias", &[2], &[0.5, 1.0])));
                [2, 2]
            }
            "Split" => [2, 1],
            "Concat" => [4, 2],
            _ => [2, 2],
        };
        let count = if op == "Split" { 2 } else { 1 };
        let floats: Vec<_> = (0..count)
            .map(|i| add_val(&mut g, &format!("f{i}"), DataType::Float32, &dims))
            .collect();
        let id = add_op(
            &mut g,
            if op == "Bias" { "Add" } else { op },
            args,
            floats.iter().copied().map(Some).collect(),
        );
        if op == "Concat" {
            g.node_mut(id)
                .attributes_mut()
                .insert("axis".into(), Attribute::Int(0));
        }
        if op == "Split" {
            g.node_mut(id)
                .attributes_mut()
                .insert("axis".into(), Attribute::Int(-1));
            g.node_mut(id)
                .attributes_mut()
                .insert("num_outputs".into(), Attribute::Int(2));
        }
        let mut outputs = Vec::new();
        for (i, f) in floats.into_iter().enumerate() {
            let y = add_val(&mut g, &format!("y{i}"), DataType::Uint16, &dims);
            add_op(
                &mut g,
                "QuantizeLinear",
                vec![Some(f), Some(scale), Some(zp)],
                vec![Some(y)],
            );
            outputs.push(y);
        }
        g.set_inputs(inputs);
        g.set_outputs(outputs);
        // Compare actual encoded output against hand-computed codes for
        // [[1,-1],[2,0]] and [[2,1],[0,1]], scale 1/4 and zero point 128.
        let expected: &[u16] = match op {
            "Add" => &[140, 128, 136, 132],
            "Sub" => &[124, 120, 136, 124],
            "Mul" => &[136, 124, 128, 128],
            "MatMul" => &[136, 128, 144, 136],
            "Relu" => &[132, 128, 136, 128],
            "Sigmoid" => &[131, 129, 132, 130],
            "Softmax" => &[132, 128, 132, 128],
            "Bias" => &[134, 128, 138, 132],
            "Concat" => &[132, 124, 136, 128, 136, 132, 128, 132],
            "Reshape" => &[132, 124, 136, 128],
            "Transpose" => &[132, 136, 124, 128],
            "Split" => &[132, 136, 124, 128],
            "Gelu" => &[131, 127, 136, 128],
            _ => unreachable!(),
        };
        let check_codes = |kernel: &QnnCompiledGraphKernel| {
            let encode = |a: &[u16]| a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
            let x = encode(&[132, 124, 136, 128]);
            let b = encode(&[136, 132, 128, 132]);
            let args = kernel
                .input_specs()
                .iter()
                .map(|s| match s.onnx_name.as_str() {
                    "a" => x.as_slice(),
                    "b" => b.as_slice(),
                    _ => panic!("unexpected runtime input"),
                })
                .collect::<Vec<_>>();
            let mut actual = kernel
                .output_specs()
                .iter()
                .map(|s| vec![0xee; s.byte_len])
                .collect::<Vec<_>>();
            assert_eq!(actual.len(), if op == "Split" { 2 } else { 1 });
            let mut slots = actual.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>();
            kernel.execute_raw(&args, &mut slots).unwrap();
            assert_eq!(actual.concat(), encode(expected), "{op}");
        };
        let signature = |unit: &crate::lowering::LoweredUnit| {
            unit.ops
                .iter()
                .map(|op| {
                    let describe = |t: &crate::lowering::LoweredTensor| {
                        (t.data_type(), t.dims().to_vec(), t.quant().clone())
                    };
                    (
                        op.qnn_op_type,
                        op.params.clone(),
                        op.inputs.iter().map(describe).collect::<Vec<_>>(),
                        op.outputs.iter().map(describe).collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>()
        };
        // Retain only ordinary vendor parameter values for comparison.
        let mut active_signature = None;
        let mut policies = vec![
            Ablation::default(),
            Ablation::default().without_exact([rule.clone()]),
        ];
        if rule.family() != rule.key() {
            let parent = R::RULES.iter().find(|r| r.key() == rule.family()).unwrap();
            policies.push(Ablation::default().without([parent.clone()]));
        }
        for (arm, policy) in policies.into_iter().enumerate() {
            let disabled = arm != 0;
            let mut config = QnnConfig::htp();
            let report = policy.observed();
            config.ablation = report.clone();
            let (rt, _) = mock_runtime(config, false, false, false);
            let ctx = QnnSharedContext::new(rt).unwrap();
            let parts = partition_graph(&ctx, &g, None, false).unwrap();
            let snapshot = report.snapshot();
            let counts = snapshot
                .get(&rule)
                .unwrap_or_else(|| panic!("missing {op}: {snapshot:?}"));
            assert_eq!(
                (counts.proposals, counts.skipped, counts.changed),
                (1, usize::from(disabled), 0),
                "{op}"
            );
            assert_eq!(parts.len(), 1, "{op}");
            let part = &parts[0];
            assert_eq!(part.output_values, g.outputs());
            assert_eq!(part.node_ids.len(), g.num_nodes(), "{op}");
            let vendor_op = match op {
                "Add" | "Bias" => "ElementWiseAdd",
                "Sub" => "ElementWiseSubtract",
                "Mul" => "ElementWiseMultiply",
                other => other,
            };
            if disabled {
                assert!(
                    part.units.iter().all(|u| u.consumed_nodes.len() == 1),
                    "{op}"
                );
                let kernel = compile_partition(&ctx, &g, None, part, "disabled".into()).unwrap();
                let mut path = vec!["Dequantize"; g.inputs().len()];
                path.push(vendor_op);
                path.extend(vec!["Quantize"; count]);
                assert_eq!(report.partitions(), vec![path], "{op}");
                assert_eq!(report.snapshot()[&rule].changed, 0);
                check_codes(&kernel);
                continue;
            }
            assert_eq!(part.units.len(), 1, "{op}");
            active_signature = Some(signature(&part.units[0]));
            let mut bad = part.clone();
            let mut conflict = bad.units[0].ops[0].inputs[0].clone();
            let crate::lowering::LoweredTensor::OnnxValue { quant, .. } = &mut conflict else {
                unreachable!()
            };
            *quant = crate::shared_context::QuantEncoding::ScaleOffset {
                scale: 0.125,
                offset: 0,
            };
            bad.units[0].ops[0].inputs.push(conflict);
            assert!(compile_partition(&ctx, &g, None, &bad, "bad".into()).is_err());
            assert_eq!(report.snapshot()[&rule].changed, 0);
            let kernel = compile_partition(&ctx, &g, None, part, "ok".into()).unwrap();
            check_codes(&kernel);
            assert_eq!(report.partitions(), vec![vec![vendor_op]], "{op}");
            assert_eq!(report.snapshot()[&rule].changed, 1);
        }
        // Encode from a separate arena and reload with a fresh context
        // and the corresponding source rewrite disabled.
        let bytes = {
            let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
            if op == "Reshape" {
                let mut dynamic = g.clone();
                let shape = g.node(id).inputs()[1].unwrap();
                dynamic.remove_initializer(shape);
                dynamic.add_input(shape);
                assert_eq!(
                    crate::lowering::rewrite_qdq(&rt, &mut dynamic, None).unwrap(),
                    0
                );
            }
            if op == "Relu" {
                let mut fanout = g.clone();
                let input = g.node(id).inputs()[0].unwrap();
                let f = add_val(&mut fanout, "other_fp", DataType::Float32, &dims);
                let y = add_val(&mut fanout, "other_y", DataType::Uint16, &dims);
                add_op(&mut fanout, "Sigmoid", vec![Some(input)], vec![Some(f)]);
                add_op(
                    &mut fanout,
                    "QuantizeLinear",
                    vec![Some(f), Some(scale), Some(zp)],
                    vec![Some(y)],
                );
                fanout.add_output(y);
                let mut exposed = fanout.clone();
                exposed.add_output(input);
                for (mut graph, expected) in [(fanout, 2), (exposed, 3)] {
                    assert_eq!(
                        crate::lowering::rewrite_qdq(&rt, &mut graph, None).unwrap(),
                        2
                    );
                    assert_eq!(graph.nodes().len(), expected);
                    graph.validate().unwrap();
                }
            }
            let mut lowered = g.clone();
            assert_eq!(
                crate::lowering::rewrite_qdq(&rt, &mut lowered, None).unwrap(),
                1,
                "{op}"
            );
            assert_eq!(lowered.nodes().len(), 1, "{op}");
            let n = lowered.nodes().values().next().unwrap();
            assert_eq!(n.domain(), "pkg.nxrt._private.qnn");
            assert!(!n.has_runtime_artifact());
            assert_eq!(n.op_type, format!("Qdq{op}"));
            nxrt_loader::encode_model(&nxrt_loader::Model::new(&lowered)).unwrap()
        };
        if op == "Split" {
            let first = g.outputs()[0];
            let second = g.outputs()[1];
            let read = add_val(&mut g, "read", DataType::Uint16, &dims);
            let reader = add_op(&mut g, "Identity", vec![Some(first)], vec![Some(read)]);
            let captures = g.captured_inputs_by_node();
            let mut order = g.topological_order_with_captured_inputs(&captures).unwrap();
            let last = g.value(second).producer().unwrap();
            order.retain(|n| *n != reader && *n != last);
            order.extend([reader, last]);
            let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
            let plan =
                crate::lowering::lower_graph_candidates_in_order(&rt, &g, None, &order, &captures);
            assert!(
                plan.selected.is_empty(),
                "Split cannot publish its first output after its reader"
            );
        }
        drop(g);
        let mut replay = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
        let mut config = QnnConfig::htp();
        config.ablation = config.ablation.without_exact([rule.clone()]).observed();
        let report = config.ablation.clone();
        let (rt, _) = mock_runtime(config, false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &replay, None, false).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].units.len(), 1);
        assert_eq!(parts[0].output_values, replay.outputs());
        let kernel = compile_partition(&ctx, &replay, None, &parts[0], "reload".into()).unwrap();
        drop(bytes);
        assert_eq!(
            active_signature.unwrap(),
            signature(&parts[0].units[0]),
            "{op}"
        );
        check_codes(&kernel);
        assert!(
            report
                .snapshot()
                .get(&rule)
                .is_none_or(|s| s.proposals == 0 && s.changed == 0)
        );
        let mut bad_scale = replay.clone();
        let node = bad_scale.nodes().values().next().unwrap();
        let scale_id = node.inputs()[1].unwrap();
        set_inline_init(
            &mut bad_scale,
            scale_id,
            DataType::Float32,
            vec![],
            f32::NAN.to_le_bytes().to_vec(),
        );
        assert!(partition_graph(&ctx, &bad_scale, None, false).is_err());
        let id = replay.nodes().keys().next().unwrap();
        let data = replay.node(id).inputs()[0].unwrap();
        replay
            .value_mut(data)
            .set_layout(nxrt_ir::TensorLayout::strided(vec![0, 0]));
        assert!(partition_graph(&ctx, &replay, None, false).is_err());
        replay
            .value_mut(data)
            .set_layout(nxrt_ir::TensorLayout::contiguous());
        replay
            .node_mut(id)
            .attributes_mut()
            .insert("axes".into(), Attribute::Ints(vec![]));
        assert!(partition_graph(&ctx, &replay, None, false).is_err());

        // Restore with only the binary and owned I/O metadata. No source
        // graph, compiler state, vendor context or kernel can be reused.
        drop((parts, replay, bad_scale, ctx, report));
        check_htp_binary(op, kernel, check_codes);
    }
}
