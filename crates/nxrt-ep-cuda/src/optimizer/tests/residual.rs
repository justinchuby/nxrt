use super::*;

#[test]
fn folds_beta_sigmoid_and_decay_softplus_into_linear_attention() {
    // Depends on the gating fusion being enabled by default, so serialise
    // against `opt_out_env_preserves_exported_gate_chains`, which disables it.
    let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
    for trailing_cast in [false, true] {
        let mut graph = gated_delta_la_graph(4, trailing_cast);
        let a = value_id_by_name(&graph, "a");
        let raw = value_id_by_name(&graph, "raw");
        let dt_bias = value_id_by_name(&graph, "dt_bias");
        let neg_exp_a = value_id_by_name(&graph, "neg_exp_A");

        CudaLinearAttentionGatingFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // Every folded elementwise node is gone.
        for op in ["Sigmoid", "Softplus", "Add", "Mul", "Cast"] {
            assert!(
                graph.nodes().values().all(|n| n.op_type != op),
                "{op} must be folded away (trailing_cast={trailing_cast})"
            );
        }

        let la = graph
            .nodes()
            .values()
            .find(|n| n.op_type == gates::OP)
            .unwrap();
        assert_eq!(la.attr(gates::BETA).and_then(Attribute::as_int), Some(1));
        assert_eq!(la.attr(gates::DECAY).and_then(Attribute::as_int), Some(1));
        // beta slot rewired onto the pre-Sigmoid value; decay slot onto `a`;
        // dt_bias / neg_exp_A appended as trailing operands.
        assert_eq!(la.inputs()[5], Some(raw));
        assert_eq!(la.inputs()[4], Some(a));
        assert_eq!(la.inputs().len(), 8);
        assert_eq!(la.inputs()[6], Some(dt_bias));
        assert_eq!(la.inputs()[7], Some(neg_exp_a));
    }
}

#[test]
fn folds_gates_into_standard_domain_linear_attention() {
    // GGUF imports and opset-29 exports emit the standard-domain op.
    let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
    for past in [true, false] {
        let mut graph = gated_delta_la_graph_ext(4, false, true);
        graph.set_opset_import("", 29);
        let id = graph.value(graph.outputs()[0]).producer().unwrap();
        let mut source = graph.node(id).clone();
        source.set_domain("");
        source.version = Some(29);
        // Two Q/K heads of width two feed four recurrent heads of width one.
        for (key, count) in [("q_num_heads", 2), ("kv_num_heads", 2), ("v_num_heads", 4)] {
            source.attributes.insert(key.into(), Attribute::Int(count));
        }
        let b = Dim::Symbolic(graph.create_symbol(Some("batch".into())));
        let seq = Dim::Symbolic(graph.create_symbol(Some("time".into())));
        for mut v in graph.values_mut() {
            match v.shape().len() {
                3 => v.set_shape(vec![b, seq, Dim::Static(4)]),
                4 => {
                    v.set_shape(vec![b, Dim::Static(4), Dim::Static(2), Dim::Static(1)]);
                    if past {
                        v.set_dtype(DataType::Float16)
                    }
                }
                _ => {}
            }
        }
        if !past {
            source.set_input(3, None);
        }
        graph.replace_node(id, source);
        let mut ort = graph.clone();
        CudaLinearAttentionGatingFusion(CudaRewriteTarget::OrtPlugin)
            .run(&mut ort, &PassContext::new())
            .unwrap();
        let checkpoint = ort.node(id);
        assert_eq!(checkpoint.op_type, "LinearAttention");
        assert!(checkpoint.attr(gates::BETA).is_none());
        let flags = gates::Gates::read(checkpoint);
        assert_eq!(
            flags,
            gates::Gates {
                beta: true,
                decay: true,
                log: true
            }
        );
        drop(ort);
        CudaLinearAttentionGatingFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let graph = reload(graph);
        let call = node_producing(&graph, graph.outputs()[0]);
        assert_eq!(call.domain(), CUDA_DOMAIN);
        assert_eq!(call.op_type, gates::OP);
        assert_eq!(call.inputs()[3].is_some(), past);
        assert_eq!(gates::Gates::read(call), flags);
        assert!(StandaloneCudaRewrite::needs_sizing(&graph, call).unwrap());
        let mut bad = call.clone();
        bad.attributes
            .insert("standard_opset".into(), Attribute::Int(28));
        assert!(!StandaloneCudaRewrite::matches(&bad));
        let mut bad = call.clone();
        bad.attributes.remove(gates::DECAY);
        assert!(!StandaloneCudaRewrite::matches(&bad));
        let mut bad = call.clone();
        bad.set_input(7, None);
        assert!(!StandaloneCudaRewrite::matches(&bad));
        let mut public = call.clone();
        public.set_domain("");
        public.op_type = "LinearAttention".into();
        public.attributes.insert(
            "com.microsoft.cuda_fuse_beta_sigmoid".into(),
            Attribute::Int(1),
        );
        assert_eq!(gates::Gates::read(&public), gates::Gates::default());
        let id = call.id();
        let present = graph.outputs()[1];
        let mut wrong = graph;
        wrong.value_mut(present).set_dtype(DataType::BFloat16);
        assert!(!StandaloneCudaRewrite::selected(&wrong, wrong.node(id)));
    }
}

#[test]
fn gate_fold_keeps_shared_gate_values_and_serializable_graphs() {
    let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
    let count =
        |graph: &Graph, op: &str| graph.nodes().values().filter(|n| n.op_type == op).count();
    // EP context export keeps the exported gate chains.
    let mut graph = gated_delta_la_graph(4, false);
    CudaLinearAttentionGatingFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new().with_serializable_graph())
        .unwrap();
    assert_eq!(
        (count(&graph, "Sigmoid"), count(&graph, "Softplus")),
        (1, 1)
    );

    // A Sigmoid that also feeds the decay slot must keep its producer.
    let mut graph = gated_delta_la_graph(4, false);
    let (la_id, mut la) = graph
        .nodes()
        .iter()
        .find(|(_, n)| n.op_type == "LinearAttention")
        .map(|(id, n)| (id, n.clone()))
        .unwrap();
    let beta = la.inputs()[5];
    la.set_input(4, beta);
    graph.replace_node(la_id, la);
    CudaLinearAttentionGatingFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(count(&graph, "Sigmoid"), 1);
    graph.validate().unwrap();
}

#[test]
fn folds_neg_exp_a_log_chain_into_linear_attention() {
    // Depends on the gating fusion default; serialise against the opt-out test.
    let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
    for trailing_cast in [false, true] {
        let mut graph = gated_delta_la_graph_ext(4, trailing_cast, true);
        let a = value_id_by_name(&graph, "a");
        let dt_bias = value_id_by_name(&graph, "dt_bias");
        let a_log = value_id_by_name(&graph, "A_log");

        CudaLinearAttentionGatingFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // The whole decay chain, including the `Exp`/`Neg` constant ops, is
        // folded into the kernel.
        for op in ["Sigmoid", "Softplus", "Add", "Mul", "Cast", "Exp", "Neg"] {
            assert!(
                graph.nodes().values().all(|n| n.op_type != op),
                "{op} must be folded away (trailing_cast={trailing_cast})"
            );
        }

        let la = graph
            .nodes()
            .values()
            .find(|n| n.op_type == gates::OP)
            .unwrap();
        assert_eq!(la.attr(gates::DECAY).and_then(Attribute::as_int), Some(1));
        // The new marker signals the kernel to compute `-exp(A_log)` inline.
        assert_eq!(la.attr(gates::LOG).and_then(Attribute::as_int), Some(1));
        // The neg_exp_A slot now carries the raw `A_log` initializer.
        assert_eq!(la.inputs()[4], Some(a));
        assert_eq!(la.inputs().len(), 8);
        assert_eq!(la.inputs()[6], Some(dt_bias));
        assert_eq!(la.inputs()[7], Some(a_log));
    }
}

#[test]
fn precomputed_neg_exp_a_initializer_does_not_set_neg_exp_marker() {
    // When the exporter already provides `neg_exp_A` as an initializer, the
    // decay fold fires but the inline `Neg(Exp)` marker must stay absent.
    // This asserts the gating fusion's *default* (enabled) behaviour, so it
    // must hold the env lock to serialise against the opt-out test that
    // disables the fusion process-wide.
    let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
    let mut graph = gated_delta_la_graph(4, false);
    CudaLinearAttentionGatingFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let la = graph
        .nodes()
        .values()
        .find(|n| n.op_type == gates::OP)
        .unwrap();
    assert_eq!(la.attr(gates::DECAY).and_then(Attribute::as_int), Some(1));
    assert!(la.attr(gates::LOG).is_none());
}

#[test]
fn leaves_beta_gate_when_it_escapes_to_a_second_consumer() {
    // Depends on the gating fusion default; serialise against the opt-out test.
    let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
    let mut graph = gated_delta_la_graph(4, false);
    // A second consumer of `beta` means the Sigmoid output escapes, so the
    // beta gate must be left exactly as exported; decay still folds.
    let beta = value_id_by_name(&graph, "beta");
    let sink = value(&mut graph, "beta_sink", DataType::Float32, 4);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(beta)], vec![sink]));
    graph.add_output(sink);

    CudaLinearAttentionGatingFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert!(
        graph.nodes().values().any(|n| n.op_type == "Sigmoid"),
        "the escaping beta Sigmoid is preserved"
    );
    let la = graph
        .nodes()
        .values()
        .find(|n| n.op_type == gates::OP)
        .unwrap();
    assert!(la.attr(gates::BETA).is_none());
    // Decay still folds independently.
    assert_eq!(la.attr(gates::DECAY).and_then(Attribute::as_int), Some(1));
    assert_eq!(la.inputs().len(), 8);
}

#[test]
fn opt_out_env_preserves_exported_gate_chains() {
    let mut graph = gated_delta_la_graph(4, true);
    // Holds the process-global env lock for the whole set→run→restore window,
    // so no concurrent test observes the disable flag; the guard restores the
    // prior value on drop.
    let _env = EnvVarGuard::with_var(LINEAR_ATTENTION_GATING_DISABLE_ENV, "1");
    let result = CudaLinearAttentionGatingFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new());
    result.unwrap();
    for op in ["Sigmoid", "Softplus", "Add", "Mul", "Cast"] {
        assert!(
            graph.nodes().values().any(|n| n.op_type == op),
            "opt-out preserves the standalone {op}"
        );
    }
    let la = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "LinearAttention")
        .unwrap();
    assert!(la.attr(gates::BETA).is_none());
    assert!(la.attr(gates::DECAY).is_none());
    assert_eq!(la.inputs().len(), 6);
}

#[test]
fn folds_bias_for_asymmetrically_quantized_weights() {
    // The folded bias is an output-side epilogue, so it is orthogonal to how
    // the weights were dequantized: a zero-points input must not block it.
    // Requiring exactly the A/B/scales form silently excluded every
    // asymmetrically-quantized model — on qwen2.5-0.5B that left 72 QKV bias
    // `Add`s as separate kernels at ~24% of decode time.
    let (mut graph, zp) = qkv_bias_graph_with_extra_input(DataType::Float16, 1152, 3);

    CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(graph.num_nodes(), 1, "the Add must be folded away");
    let fused = graph.nodes().values().next().expect("fused node");
    assert!(ProjectionArithmetic::read(fused).post);
    assert_eq!(
        fused.inputs()[3],
        Some(zp),
        "zero-points must survive the fold"
    );
    assert!(fused.inputs()[5].is_some(), "bias must be wired at index 5");
    assert!(graph.validate().is_ok());
}

#[test]
fn does_not_fold_bias_when_a_group_index_is_present() {
    // The fused entry does not thread a group index through, so that form
    // must still decline — the widened gate must not have become "anything
    // goes".
    let (mut graph, _gidx) = qkv_bias_graph_with_extra_input(DataType::Float16, 1152, 4);

    CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(graph.num_nodes(), 2, "a group index must block the fold");
}

#[test]
fn cuda_skip_rmsnorm_fuses_standard_add_and_rms_normalization() {
    let _guard = EnvVarGuard::with_var(SKIP_RMSNORM_FUSION_ENABLE_ENV, "1");
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let a = graph.create_named_value("a", DataType::BFloat16, static_shape([1, 4, 16]));
    let b = graph.create_named_value("b", DataType::BFloat16, static_shape([1, 4, 16]));
    let gamma = graph.create_named_value("gamma", DataType::BFloat16, static_shape([16]));
    let sum = graph.create_named_value("sum", DataType::BFloat16, static_shape([1, 4, 16]));
    let norm = graph.create_named_value("norm", DataType::BFloat16, static_shape([1, 4, 16]));
    let out = graph.create_named_value("out", DataType::BFloat16, static_shape([1, 4, 16]));
    for v in [a, b, gamma] {
        graph.add_input(v);
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    let mut rms = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(sum), Some(gamma)],
        vec![norm],
    );
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(1e-6));
    graph.insert_node(rms);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(norm), Some(sum)],
        vec![out],
    ));
    graph.add_output(out);

    CudaSkipRmsNormFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.domain() == MICROSOFT_DOMAIN
                && n.op_type == "SkipSimplifiedLayerNormalization")
            .count(),
        1,
        "standard Add -> RMSNormalization must fuse into SkipSimplifiedLayerNormalization"
    );
    assert!(
        graph
            .nodes()
            .values()
            .all(|n| n.op_type != "RMSNormalization"),
        "standalone RMSNormalization must be deleted"
    );
    assert_eq!(graph.num_nodes(), 2, "fused skip norm + trailing Add");
}

#[test]
fn cuda_skip_rmsnorm_matmul_fusion_recovers_standard_add_rms_normalization() {
    let hidden = RMSNORM_FUSION_MIN_HIDDEN;
    let n_blocks = hidden / 32;
    let blob = 16usize;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    let x = graph.create_named_value("x", DataType::Float16, static_shape([1, 1, hidden]));
    let residual =
        graph.create_named_value("residual", DataType::Float16, static_shape([1, 1, hidden]));
    let gamma = graph.create_named_value("gamma", DataType::Float16, static_shape([hidden]));
    for v in [x, residual, gamma] {
        graph.add_input(v);
    }

    let make_weights = |g: &mut Graph, tag: &str| {
        let b = g.create_named_value(
            format!("{tag}_b"),
            DataType::Uint8,
            static_shape([hidden, n_blocks, blob]),
        );
        let s = g.create_named_value(
            format!("{tag}_s"),
            DataType::Float16,
            static_shape([hidden, n_blocks]),
        );
        g.set_initializer(
            b,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Uint8,
                    vec![hidden, n_blocks, blob],
                    vec![0u8; hidden * n_blocks * blob],
                )
                .into(),
            ),
        );
        g.set_initializer(
            s,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float16,
                    vec![hidden, n_blocks],
                    vec![0u8; hidden * n_blocks * 2],
                )
                .into(),
            ),
        );
        (b, s)
    };

    let (b1, s1) = make_weights(&mut graph, "pre");
    let (b2, s2) = make_weights(&mut graph, "post");
    let pre_out =
        graph.create_named_value("pre_out", DataType::Float16, static_shape([1, 1, hidden]));
    let mut pre = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(x), Some(b1), Some(s1)],
        vec![pre_out],
    );
    pre.set_domain(MICROSOFT_DOMAIN);
    pre.attributes
        .insert("K".into(), Attribute::Int(hidden as i64));
    pre.attributes
        .insert("N".into(), Attribute::Int(hidden as i64));
    pre.attributes.insert("bits".into(), Attribute::Int(4));
    pre.attributes
        .insert("block_size".into(), Attribute::Int(32));
    graph.insert_node(pre);

    let sum = graph.create_named_value("sum", DataType::Float16, static_shape([1, 1, hidden]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(pre_out), Some(residual)],
        vec![sum],
    ));

    let norm = graph.create_named_value("norm", DataType::Float16, static_shape([1, 1, hidden]));
    let mut rms = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(sum), Some(gamma)],
        vec![norm],
    );
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(1e-5));
    graph.insert_node(rms);

    let post_out =
        graph.create_named_value("post_out", DataType::Float16, static_shape([1, 1, hidden]));
    let mut post = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(norm), Some(b2), Some(s2)],
        vec![post_out],
    );
    post.set_domain(MICROSOFT_DOMAIN);
    post.attributes
        .insert("K".into(), Attribute::Int(hidden as i64));
    post.attributes
        .insert("N".into(), Attribute::Int(hidden as i64));
    post.attributes.insert("bits".into(), Attribute::Int(4));
    post.attributes
        .insert("block_size".into(), Attribute::Int(32));
    graph.insert_node(post);
    graph.add_output(post_out);

    CudaSkipRmsNormMatMulFusion::for_device(None)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(
        graph.num_nodes(),
        2,
        "both Add and RMSNormalization must fold into preceding/following MatMulNBits"
    );
    assert!(graph.nodes().values().all(|n| n.op_type == "MatMulNBits"));
    assert!(
        graph
            .nodes()
            .values()
            .any(|n| ProjectionArithmetic::read(n).epsilon.is_some())
    );
}

#[test]
#[ignore = "host preparation timing, run under the shared benchmark queue"]
fn time_epilogue_selection() {
    let _guard = EnvVarGuard::with_var(FUSED_GEMM_FUSION_ENABLE_ENV, "1");
    for count in [16, 64] {
        let mut source = Graph::new();
        source.set_opset_import("", 20);
        let matrix = static_shape([2, 4]);
        let mut x = source.create_value(DataType::Float32, matrix.clone());
        let w = source.create_value(DataType::Float32, static_shape([4, 4]));
        let b = source.create_value(DataType::Float32, static_shape([4]));
        for v in [x, w, b] {
            source.add_input(v);
        }
        let mut slots = vec![];
        for _ in 0..count {
            for (index, (name, other)) in [
                ("MatMul", Some(w)),
                ("Add", Some(b)),
                ("Relu", None),
                ("MatMul", Some(w)),
                ("Add", Some(b)),
                ("Add", Some(b)),
                ("Gelu", None),
            ]
            .into_iter()
            .enumerate()
            {
                let y = source.create_value(DataType::Float32, matrix.clone());
                let inputs = std::iter::once(x).chain(other).map(Some).collect();
                let id = source.insert_node(Node::new(NodeId(0), name, inputs, vec![y]));
                if matches!(index, 2 | 4 | 6) {
                    slots.push((id, y));
                }
                x = y;
            }
        }
        source.add_output(x);
        source.validate().unwrap();
        let mut times = vec![];
        for _ in 0..5 {
            let mut g = source.clone();
            let ctx = PassContext::new();
            let start = std::time::Instant::now();
            CudaFusedGemmFusion(CudaRewriteTarget::Standalone)
                .run(&mut g, &ctx)
                .unwrap();
            CudaBiasGeluFusion(CudaRewriteTarget::Standalone)
                .run(&mut g, &ctx)
                .unwrap();
            times.push(start.elapsed());
            assert_eq!(g.num_nodes(), count * 3);
            for &(id, y) in &slots {
                assert_eq!(g.value(y).producer(), Some(id));
                assert!(StandaloneCudaRewrite::selected(&g, g.node(id)));
            }
            g.validate().unwrap();
        }
        times.sort();
        eprintln!(
            "{count} blocks, {} calls, median {:?}",
            slots.len(),
            times[2]
        );
    }
}

#[test]
fn cuda_epilogues_recover_standard_subgraphs_in_both_execution_surfaces() {
    let mut graph = epilogue_graph();
    let [a, b1, bias1, b2, bias2, bias3, r1, s2] =
        ["a", "b1", "bias1", "b2", "bias2", "bias3", "r1", "s2"]
            .map(|name| value_id_by_name(&graph, name));
    let gelu_outputs = graph.outputs().to_vec();
    // Off by default so capturable 2-D MatMul chains keep CUDA graph capture.
    // Hold the process-global env lock while checking the default-off path so
    // concurrent tests enabling `FUSED_GEMM_FUSION_ENABLE_ENV` cannot race.
    let mut guard = EnvVarGuard::without_var(FUSED_GEMM_FUSION_ENABLE_ENV);
    CudaFusedGemmFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 9, "CudaFusedGemmFusion must be opt-in");
    assert!(!graph.opset_imports().contains_key(CUDA_DOMAIN));

    guard.set(FUSED_GEMM_FUSION_ENABLE_ENV, "1");
    let mut portable = graph.clone();
    let export_context = PassContext::new().with_serializable_graph();
    CudaFusedGemmFusion(CudaRewriteTarget::Standalone)
        .run(&mut portable, &export_context)
        .unwrap();
    CudaBiasGeluFusion(CudaRewriteTarget::Standalone)
        .run(&mut portable, &export_context)
        .unwrap();
    assert_eq!(portable.num_nodes(), 9);
    assert!(!portable.opset_imports().contains_key(CUDA_DOMAIN));
    for (target, domain, excluded_domain) in [
        (CudaRewriteTarget::Standalone, CUDA_DOMAIN, MICROSOFT_DOMAIN),
        (CudaRewriteTarget::OrtPlugin, MICROSOFT_DOMAIN, CUDA_DOMAIN),
    ] {
        let mut graph = graph.clone();
        for pass in cuda_optimization_passes(None, target)
            .into_iter()
            .filter(|pass| matches!(pass.name(), "CudaFusedGemmFusion" | "CudaBiasGeluFusion"))
        {
            pass.run(&mut graph, &PassContext::new()).unwrap();
        }
        assert_eq!(graph.num_nodes(), 4);
        assert!(!graph.opset_imports().contains_key(excluded_domain));
        for (output, op, inputs) in [
            (r1, "FusedGemm", vec![a, b1, bias1]),
            (s2, "FusedMatMulBias", vec![r1, b2, bias2]),
            (gelu_outputs[0], "BiasGelu", vec![s2, bias3]),
            (gelu_outputs[1], "FastGelu", vec![s2, bias3]),
        ] {
            let node = graph.node(graph.value(output).producer().unwrap());
            assert_eq!((node.domain(), node.op_type.as_str()), (domain, op));
            assert_eq!(graph.effective_opset(node), Some(1));
            assert!(node.input_values().eq(inputs));
            assert!(node.attributes.is_empty());
            assert_eq!(
                StandaloneCudaRewrite::matches(node),
                matches!(target, CudaRewriteTarget::Standalone)
            );
        }
        graph.validate().unwrap();
    }
}

#[test]
fn epilogues_preserve_slots_and_decline_unsafe_neighbors() {
    let _guard = EnvVarGuard::with_var(FUSED_GEMM_FUSION_ENABLE_ENV, "1");
    for target in [CudaRewriteTarget::Standalone, CudaRewriteTarget::OrtPlugin] {
        let mut g = epilogue_graph();
        let relu = g.value(value_id_by_name(&g, "r1")).producer().unwrap();
        let sum = g.node(relu).inputs()[0].unwrap();
        let add = g.value(sum).producer().unwrap();
        // The long chain cannot hide this output. Its shorter prefix can fuse.
        g.add_output(sum);
        let [bad, good] = [0, 1].map(|i| g.value(g.outputs()[i]).producer().unwrap());
        g.node_mut(bad)
            .attributes_mut()
            .insert("approximate".into(), Attribute::Int(0));
        let ctx = PassContext::new();
        CudaFusedGemmFusion(target).run(&mut g, &ctx).unwrap();
        CudaBiasGeluFusion(target).run(&mut g, &ctx).unwrap();
        assert_eq!(g.node(relu).op_type, "Relu");
        assert_eq!(g.node(add).op_type, "FusedMatMulBias");
        assert_eq!(g.value(sum).producer(), Some(add));
        assert_eq!(g.node(bad).op_type, "Gelu");
        assert_eq!(g.node(good).op_type, "FastGelu");
        assert_eq!(
            g.node(good).has_runtime_artifact(),
            matches!(target, CudaRewriteTarget::OrtPlugin)
        );
        g.validate().unwrap();

        let mut incompatible = epilogue_graph();
        incompatible.set_opset_import(target.domain(), 2);
        CudaFusedGemmFusion(target)
            .run(&mut incompatible, &ctx)
            .unwrap();
        CudaBiasGeluFusion(target)
            .run(&mut incompatible, &ctx)
            .unwrap();
        assert_eq!(incompatible.num_nodes(), 9);
        assert_eq!(incompatible.opset_import(target.domain()), Some(2));
    }
}

#[test]
fn cuda_fused_gemm_declines_narrow_fp16_and_bf16() {
    let _guard = EnvVarGuard::with_var(FUSED_GEMM_FUSION_ENABLE_ENV, "1");
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let a = graph.create_named_value("a", dtype, static_shape([2, 3]));
        let b = graph.create_named_value("b", dtype, static_shape([3, 4]));
        let bias = graph.create_named_value("bias", dtype, static_shape([4]));
        let mm = graph.create_value(dtype, static_shape([2, 4]));
        let y = graph.create_named_value("y", dtype, static_shape([2, 4]));
        for v in [a, b, bias] {
            graph.add_input(v);
        }
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a), Some(b)],
            vec![mm],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(mm), Some(bias)],
            vec![y],
        ));
        graph.add_output(y);

        CudaFusedGemmFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph.num_nodes(),
            2,
            "{dtype:?} MatMul+Add must stay unfused to preserve intermediate rounding"
        );
    }
}

#[test]
fn cuda_skip_rmsnorm_declines_2d_scale_and_fp32_output() {
    let _guard = EnvVarGuard::with_var(SKIP_RMSNORM_FUSION_ENABLE_ENV, "1");
    for (gamma_shape, out_dtype, label) in [
        (
            vec![Dim::Static(1), Dim::Static(16)],
            DataType::BFloat16,
            "2D [1,16] scale",
        ),
        (vec![Dim::Static(16)], DataType::Float32, "FP32 norm output"),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        let a = graph.create_named_value("a", DataType::BFloat16, static_shape([1, 4, 16]));
        let b = graph.create_named_value("b", DataType::BFloat16, static_shape([1, 4, 16]));
        let gamma = graph.create_named_value("gamma", out_dtype, gamma_shape);
        let sum = graph.create_named_value("sum", DataType::BFloat16, static_shape([1, 4, 16]));
        let norm = graph.create_named_value("norm", out_dtype, static_shape([1, 4, 16]));
        let out = graph.create_named_value("out", out_dtype, static_shape([1, 4, 16]));
        for v in [a, b, gamma] {
            graph.add_input(v);
        }
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![sum],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(sum), Some(gamma)],
            vec![norm],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(norm)],
            vec![out],
        ));
        graph.add_output(out);

        CudaSkipRmsNormFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.op_type == "RMSNormalization"),
            "{label} must NOT fuse into SkipSimplifiedLayerNormalization"
        );
    }
}

#[test]
fn cuda_skip_rmsnorm_matmul_fusion_declines_captured_value_and_non_slot0_consumer() {
    let hidden = RMSNORM_FUSION_MIN_HIDDEN;
    let n_blocks = hidden / 32;
    let blob = 16usize;

    let build_base = || {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);
        let cond = graph.create_named_value("cond", DataType::Bool, Vec::new());
        let x = graph.create_named_value("x", DataType::Float16, static_shape([1, 1, hidden]));
        let residual =
            graph.create_named_value("residual", DataType::Float16, static_shape([1, 1, hidden]));
        let gamma = graph.create_named_value("gamma", DataType::Float16, static_shape([hidden]));
        for v in [cond, x, residual, gamma] {
            graph.add_input(v);
        }
        let mk_w = |g: &mut Graph, tag: &str| {
            let b = g.create_named_value(
                format!("{tag}_b"),
                DataType::Uint8,
                static_shape([hidden, n_blocks, blob]),
            );
            let s = g.create_named_value(
                format!("{tag}_s"),
                DataType::Float16,
                static_shape([hidden, n_blocks]),
            );
            g.set_initializer(
                b,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Uint8,
                        vec![hidden, n_blocks, blob],
                        vec![0u8; hidden * n_blocks * blob],
                    )
                    .into(),
                ),
            );
            g.set_initializer(
                s,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Float16,
                        vec![hidden, n_blocks],
                        vec![0u8; hidden * n_blocks * 2],
                    )
                    .into(),
                ),
            );
            (b, s)
        };
        let (b1, s1) = mk_w(&mut graph, "pre");
        let (b2, s2) = mk_w(&mut graph, "post");
        let pre_out =
            graph.create_named_value("pre_out", DataType::Float16, static_shape([1, 1, hidden]));
        let mut pre = Node::new(
            NodeId(0),
            "MatMulNBits",
            vec![Some(x), Some(b1), Some(s1)],
            vec![pre_out],
        );
        pre.set_domain(MICROSOFT_DOMAIN);
        pre.attributes
            .insert("K".into(), Attribute::Int(hidden as i64));
        pre.attributes
            .insert("N".into(), Attribute::Int(hidden as i64));
        pre.attributes.insert("bits".into(), Attribute::Int(4));
        pre.attributes
            .insert("block_size".into(), Attribute::Int(32));
        graph.insert_node(pre);

        let sum = graph.create_named_value("sum", DataType::Float16, static_shape([1, 1, hidden]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(pre_out), Some(residual)],
            vec![sum],
        ));
        let norm =
            graph.create_named_value("norm", DataType::Float16, static_shape([1, 1, hidden]));
        graph.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(sum), Some(gamma)],
            vec![norm],
        ));
        (graph, cond, x, norm, b2, s2)
    };

    // Case 1: `sum` is lexically captured by an `If` branch -> decline fusion.
    {
        let (mut graph, cond, _x, norm, b2, s2) = build_base();
        let post_out =
            graph.create_named_value("post_out", DataType::Float16, static_shape([1, 1, hidden]));
        let mut post = Node::new(
            NodeId(0),
            "MatMulNBits",
            vec![Some(norm), Some(b2), Some(s2)],
            vec![post_out],
        );
        post.set_domain(MICROSOFT_DOMAIN);
        post.attributes
            .insert("K".into(), Attribute::Int(hidden as i64));
        post.attributes
            .insert("N".into(), Attribute::Int(hidden as i64));
        post.attributes.insert("bits".into(), Attribute::Int(4));
        post.attributes
            .insert("block_size".into(), Attribute::Int(32));
        graph.insert_node(post);

        let mut branch = Graph::new();
        branch.set_opset_import(String::new(), 23);
        let cap = branch.create_named_value("sum", DataType::Float16, static_shape([1, 1, hidden]));
        let bout =
            branch.create_named_value("bout", DataType::Float16, static_shape([1, 1, hidden]));
        branch.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(cap)],
            vec![bout],
        ));
        branch.add_output(bout);
        let if_out =
            graph.create_named_value("if_out", DataType::Float16, static_shape([1, 1, hidden]));
        let if_id = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![if_out]));
        graph.set_subgraph(if_id, "then_branch", branch.clone());
        graph.set_subgraph(if_id, "else_branch", branch);
        graph.add_output(post_out);
        graph.add_output(if_out);

        CudaSkipRmsNormMatMulFusion::for_device(None)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.op_type == "RMSNormalization"),
            "captured residual sum must block FP16 RMS-to-MatMulNBits fusion"
        );
    }

    // Case 2: `norm` feeds MatMulNBits in slot 5 (bias) instead of slot 0 -> decline fusion.
    {
        let (mut graph, _cond, x, norm, b2, s2) = build_base();
        let post_out =
            graph.create_named_value("post_out", DataType::Float16, static_shape([1, 1, hidden]));
        let mut post = Node::new(
            NodeId(0),
            "MatMulNBits",
            vec![Some(x), Some(b2), Some(s2), None, None, Some(norm)],
            vec![post_out],
        );
        post.set_domain(MICROSOFT_DOMAIN);
        post.attributes
            .insert("K".into(), Attribute::Int(hidden as i64));
        post.attributes
            .insert("N".into(), Attribute::Int(hidden as i64));
        post.attributes.insert("bits".into(), Attribute::Int(4));
        post.attributes
            .insert("block_size".into(), Attribute::Int(32));
        graph.insert_node(post);
        graph.add_output(post_out);

        CudaSkipRmsNormMatMulFusion::for_device(None)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.op_type == "RMSNormalization"),
            "MatMulNBits consuming norm in bias slot 5 (not slot 0) must block fusion"
        );
    }
}
