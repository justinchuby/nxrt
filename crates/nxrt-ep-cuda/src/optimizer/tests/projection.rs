use super::*;

/// Compare the same host rewrite pipeline across revisions. Exclude
/// source creation, serialization, and all device work from this timer.
#[test]
#[ignore = "host preparation timing, run via tq with --nocapture"]
fn bench_cuda_activation_stages() {
    for count in [1, 32, 128] {
        let mut source = Graph::new();
        source.set_opset_import("", 29);
        source.set_opset_import(MICROSOFT_DOMAIN, 1);
        let dtype = DataType::Float16;
        let x = value(&mut source, "x", dtype, 96);
        source.add_input(x);
        for i in 0..count {
            let gate = projection(&mut source, &format!("gate{i}"), x, 96, 16);
            let up = projection(&mut source, &format!("up{i}"), x, 96, 16);
            let mut y = gate;
            for (op, rhs) in [("Sigmoid", None), ("Mul", Some(gate)), ("Mul", Some(up))] {
                let z = source.create_value(dtype, static_shape([1, 16]));
                let mut inputs = vec![Some(y)];
                if rhs.is_some() {
                    inputs.push(rhs);
                }
                source.insert_node(Node::new(NodeId(0), op, inputs, vec![z]));
                y = z;
            }
            source.add_output(y);
        }
        let target = CudaRewriteTarget::Standalone;
        let passes: [&dyn OptimizationPass; 3] = [
            &CudaSiluFusion(target),
            &CudaSwiGluFusion(target),
            &CudaGateUpSwiGluFusion(target),
        ];
        let mut samples = Vec::new();
        for _ in 0..6 {
            let mut g = source.clone();
            let ctx = PassContext::new();
            let start = std::time::Instant::now();
            for pass in passes {
                pass.run(&mut g, &ctx).unwrap();
            }
            samples.push(start.elapsed().as_micros());
            assert_eq!(g.outputs(), source.outputs());
            assert_eq!(g.num_nodes(), count);
            assert!(
                g.nodes()
                    .values()
                    .all(|n| native_pair(n) && round_sigmoid(n))
            );
            g.validate().unwrap();
        }
        samples.remove(0);
        samples.sort_unstable();
        println!(
            "chains={count} median_us={} samples_us={samples:?}",
            samples[2]
        );
    }
}

#[test]
fn gate_up_pass_chains_after_swiglu_fusion() {
    let mut graph = decomposed_gate_up_graph();
    let mut ort = graph.clone();
    for pass in cuda_optimization_passes(None, CudaRewriteTarget::OrtPlugin) {
        pass.run(&mut ort, &PassContext::new()).unwrap();
    }
    assert_eq!(ort.num_nodes(), 1);
    let artifact = ProjectionArithmetic::read(ort.nodes().values().next().unwrap());
    assert!(artifact.pair && artifact.round_sigmoid);

    for pass in cuda_optimization_passes(None, CudaRewriteTarget::Standalone) {
        pass.run(&mut graph, &PassContext::new()).unwrap();
    }

    assert_eq!(graph.num_nodes(), 1);
    let fused = graph.nodes().values().next().unwrap();
    assert!(native_pair(fused));
    assert!(round_sigmoid(fused));
    let graph = reload(graph);
    let fused = graph.nodes().values().next().unwrap();
    assert!(StandaloneCudaRewrite::selected(&graph, fused));
    assert!(round_sigmoid(fused));
    assert!(graph.validate().is_ok());
}

#[test]
fn skip_rmsnorm_requires_single_output_contrib_projections() {
    for (output, extra_output) in [
        ("pre_out", false),
        ("post_out", false),
        ("pre_out", true),
        ("post_out", true),
    ] {
        let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
        let value = value_id_by_name(&graph, output);
        let producer = graph.value(value).producer().unwrap();
        let mut node = graph.node(producer).clone();
        if extra_output {
            let extra = graph.create_value(DataType::Float16, vec![]);
            node.push_output(Some(extra));
        } else {
            node.set_domain("other");
        }
        graph.replace_node(producer, node);

        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert!(
            graph
                .nodes()
                .values()
                .any(|node| { node.op_type == "SkipSimplifiedLayerNormalization" })
        );
        assert!(graph.nodes().values().all(|node| {
            !ProjectionArithmetic::read(node).epsilon.is_some()
                && !ProjectionArithmetic::read(node).post
        }));
        graph.validate().unwrap();
    }
}

#[test]
fn folds_skip_rmsnorm_into_neighbouring_gemvs() {
    // Hidden at the size floor, following K(1280) <= N(1536): general variant.
    let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
    let pre_out = value_id_by_name(&graph, "pre_out");
    let residual = value_id_by_name(&graph, "residual");
    let gamma = value_id_by_name(&graph, "gamma");

    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // The standalone norm launch is gone.
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
        "the SkipSimplifiedLayerNormalization must be deleted"
    );

    // Preceding GEMV now folds the residual into its bias slot (post-round).
    let preceding = node_producing(&graph, pre_out);
    assert_eq!(preceding.op_type, "MatMulNBits");
    assert!(ProjectionArithmetic::read(preceding).post);
    assert_eq!(preceding.inputs().len(), 6);
    assert_eq!(preceding.inputs()[5], Some(residual), "residual at slot 5");
    assert!(preceding.inputs()[3].is_none() && preceding.inputs()[4].is_none());

    // Following GEMV carries the norm prologue: gamma at slot 6, markers set,
    // and its activation input is now the preceding residual sum.
    let post_out = value_id_by_name(&graph, "post_out");
    let following = node_producing(&graph, post_out);
    assert_eq!(
        following.inputs()[0],
        Some(pre_out),
        "activation is residual sum"
    );
    assert_eq!(following.inputs().get(6).copied().flatten(), Some(gamma));
    assert!(ProjectionArithmetic::read(following).epsilon.is_some());
    assert_eq!(
        ProjectionArithmetic::read(following).epsilon,
        Some(9.999_999e-7)
    );

    // The residual-sum consumer (Identity) is rewired onto the preceding GEMV.
    let identity = graph
        .nodes()
        .values()
        .find(|node| node.op_type == "Identity")
        .unwrap();
    assert_eq!(identity.inputs()[0], Some(pre_out));

    assert!(graph.validate().is_ok());
}

#[test]
fn cuda_passes_leave_sealed_silu_residual_fanout_bound_to_its_producer() {
    let hidden = RMSNORM_FUSION_MIN_HIDDEN;
    let mut graph = skip_rms_graph(hidden, hidden + 256);
    let sum = value_id_by_name(&graph, "sum");
    let sigmoid = value(&mut graph, "sigmoid", DataType::Float16, hidden);
    let y = value(&mut graph, "silu", DataType::Float16, hidden);
    graph.insert_node(Node::new(
        NodeId(0),
        "Sigmoid",
        vec![Some(sum)],
        vec![sigmoid],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(sum), Some(sigmoid)],
        vec![y],
    ));
    graph.add_output(y);
    let ctx = PassContext::new();

    let mut primitive = graph.clone();
    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut primitive, &ctx)
        .unwrap();
    assert!(
        primitive
            .nodes()
            .values()
            .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
        "fixture must be eligible to fold before SiLU is sealed"
    );

    for pass in cuda_optimization_passes(None, CudaRewriteTarget::Standalone) {
        pass.run(&mut graph, &ctx).unwrap();
    }
    let silu = node_producing(&graph, y);
    assert_eq!(silu.inputs(), [Some(sum)]);
    assert!(StandaloneCudaRewrite::matches(silu));
    assert_eq!(
        node_producing(&graph, sum).op_type,
        "SkipSimplifiedLayerNormalization"
    );
    graph.validate().unwrap();
}

#[test]
fn folds_skip_rmsnorm_into_int8_neighbouring_gemvs() {
    // Phi's qkv/down are int8 (bits == 8), block-32, fp16 scales. The fused
    // GEMV family implements the one-byte-per-weight int8 dequant, so the
    // skip-rmsnorm fold must fire on int8 exactly as on int4 — keyed off the
    // `bits` attribute, never a model name.
    let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
    set_matmul_attr(&mut graph, "bits", 8);
    let pre_out = value_id_by_name(&graph, "pre_out");
    let gamma = value_id_by_name(&graph, "gamma");

    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
        "int8 skip-rmsnorm must fuse just like int4"
    );
    let preceding = node_producing(&graph, pre_out);
    assert!(ProjectionArithmetic::read(preceding).post);
    let post_out = value_id_by_name(&graph, "post_out");
    let following = node_producing(&graph, post_out);
    assert_eq!(following.inputs().get(6).copied().flatten(), Some(gamma));
    assert!(ProjectionArithmetic::read(following).epsilon.is_some());
    assert!(graph.validate().is_ok());
}

#[test]
fn leaves_skip_rmsnorm_when_hidden_not_multiple_of_128() {
    // 1288 % 128 != 0 → warp_half4 byte-identity does not hold, so no fusion.
    // Kept above the size floor so the `% 128` check is the sole reason.
    let mut graph = skip_rms_graph(1288, RMSNORM_FUSION_MIN_HIDDEN + 256);
    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
        "an unaligned hidden size must keep the standalone norm"
    );
}

#[test]
fn leaves_skip_rmsnorm_when_following_is_down_variant() {
    // Following K(1280) > N(1152): the tall-skinny down variant has no
    // prologue. Hidden is at the floor so the down variant is the sole reason.
    let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN - 128);
    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
        "a down-variant following GEMV must block the fusion"
    );
}

#[test]
fn leaves_skip_rmsnorm_with_norm_bias() {
    // A norm bias (4th input) breaks the no-bias warp_half4 contract. Hidden
    // is at the floor so the bias is the sole reason the fusion declines.
    let hidden = RMSNORM_FUSION_MIN_HIDDEN;
    let mut graph = skip_rms_graph(hidden, hidden + 256);
    let bias = vec1d(&mut graph, "norm_bias", DataType::Float16, hidden);
    graph.set_initializer(
        bias,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float16, vec![hidden], vec![0u8; hidden * 2]).into(),
        ),
    );
    let skip_id = graph
        .nodes()
        .iter()
        .find_map(|(id, n)| (n.op_type == "SkipSimplifiedLayerNormalization").then_some(id))
        .unwrap();
    let mut skip = graph.node(skip_id).clone();
    skip.push_input(Some(bias));
    graph.replace_node(skip_id, skip);

    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
        "a norm bias must block the fusion"
    );
}

#[test]
fn leaves_skip_rmsnorm_when_preceding_gemv_shared() {
    // A second consumer of the preceding GEMV output means the residual
    // epilogue would drop an observable value; the fusion must decline.
    let hidden = RMSNORM_FUSION_MIN_HIDDEN;
    let mut graph = skip_rms_graph(hidden, hidden + 256);
    let pre_out = value_id_by_name(&graph, "pre_out");
    let sink = value(&mut graph, "pre_sink", DataType::Float16, hidden);
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(pre_out)], vec![sink]));
    graph.add_output(sink);

    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
        "a shared preceding GEMV must block the fusion"
    );
}

#[test]
fn leaves_skip_rmsnorm_when_broadcast_skip() {
    // A broadcast (non-dense) skip term is not covered by warp_half4.
    let hidden = RMSNORM_FUSION_MIN_HIDDEN;
    let mut graph = skip_rms_graph(hidden, hidden + 256);
    let residual = value_id_by_name(&graph, "residual");
    graph
        .value_mut(residual)
        .set_shape(vec![Dim::Static(1), Dim::Static(1)]);

    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
        "a broadcast skip must block the fusion"
    );
}

#[test]
fn folds_skip_rmsnorm_with_symbolic_batch_and_sequence_dims() {
    // Regression: the real decode graph carries symbolic batch/sequence dims
    // ([batch, sequence, hidden]); only the hidden dim is static. The fusion
    // must still fire — an earlier version required the whole shape static
    // and silently never matched in production.
    let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
    let batch = graph.create_symbol(Some("batch".into()));
    let sequence = graph.create_symbol(Some("sequence".into()));
    let symbolic = vec![
        Dim::Symbolic(batch),
        Dim::Symbolic(sequence),
        Dim::Static(RMSNORM_FUSION_MIN_HIDDEN),
    ];
    // Retype every hidden-width activation edge to the symbolic 3-D shape.
    for name in ["pre_out", "residual", "normalized", "sum"] {
        let id = value_id_by_name(&graph, name);
        graph.value_mut(id).set_shape(symbolic.clone());
    }

    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
        "symbolic batch/sequence dims must not block the fusion"
    );
    let post_out = value_id_by_name(&graph, "post_out");
    let following = node_producing(&graph, post_out);
    assert!(ProjectionArithmetic::read(following).epsilon.is_some());
    assert!(graph.validate().is_ok());
}

#[test]
fn native_projection_reloads_ordered_stores_and_rechecks_slots() {
    let k = RMSNORM_FUSION_MIN_HIDDEN;
    let n = k + 256;
    let mut g = skip_rms_graph(k, n);
    let mid = g.remove_output(0);
    let bias = vec1d(&mut g, "projection_bias", DataType::Float16, n);
    g.set_initializer(
        bias,
        WeightRef::Inline(TensorData::from_raw(DataType::Float16, vec![n], vec![0; n * 2]).into()),
    );
    let y = value(&mut g, "biased", DataType::Float16, n);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(mid), Some(bias)],
        vec![y],
    ));
    g.add_output(y);
    for pass in cuda_optimization_passes(None, CudaRewriteTarget::Standalone) {
        pass.run(&mut g, &PassContext::new()).unwrap();
    }
    let g = reload(g);
    let call = node_producing(&g, g.outputs()[1]);
    assert!(StandaloneCudaRewrite::selected(&g, call));
    assert_eq!(
        ProjectionArithmetic::read(call),
        ProjectionArithmetic {
            post: true,
            epsilon: Some(9.999_999e-7),
            ..Default::default()
        }
    );
    let pre = node_producing(&g, call.inputs()[0].unwrap());
    assert!(StandaloneCudaRewrite::selected(&g, pre));
    assert_eq!(
        ProjectionArithmetic::read(pre),
        ProjectionArithmetic {
            post: true,
            ..Default::default()
        }
    );
    for slot in [4, 5, 6] {
        let mut bad = call.clone();
        bad.set_input(slot, if slot == 4 { call.inputs()[5] } else { None });
        assert!(StandaloneCudaRewrite::candidate(&g, &bad).is_none());
    }
    let mut bad = call.clone();
    bad.attributes
        .insert("epsilon".into(), Attribute::Float(f32::NAN));
    assert!(StandaloneCudaRewrite::candidate(&g, &bad).is_none());
    let mut ordinary = pre.clone();
    ordinary.set_domain(MICROSOFT_DOMAIN);
    ordinary.op_type = "MatMulNBits".into();
    for key in [
        "_cuda_matmul_nbits_folded_bias",
        "_cuda_matmul_nbits_rmsnorm_prologue",
        "_cuda_gate_up_swiglu",
    ] {
        ordinary.attributes.insert(key.into(), Attribute::Int(1));
    }
    assert_eq!(
        ProjectionArithmetic::read(&ordinary),
        ProjectionArithmetic::default()
    );
}

#[test]
fn skip_rmsnorm_fires_through_full_cuda_pass_list() {
    // End-to-end through the registered CUDA passes: the fusion is the last
    // pass and must fire on the eligible chain.
    let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
    for pass in cuda_optimization_passes(None, CudaRewriteTarget::Standalone) {
        pass.run(&mut graph, &PassContext::new()).unwrap();
    }
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
        "the fusion must fire through the full pass list"
    );
    assert!(graph.validate().is_ok());
}

#[test]
fn gate_leaves_skip_rmsnorm_below_hidden_floor() {
    // One reduction chunk (128) below the size floor: an otherwise fully
    // fusable chain, blocked solely because the projected benefit is negative
    // for such a small hidden (the serial prologue recompute dominates the
    // ~free graph-captured standalone launch it would remove).
    let hidden = RMSNORM_FUSION_MIN_HIDDEN - RMSNORM_FUSION_WARP_HALF4_MULTIPLE;
    let mut graph = skip_rms_graph(hidden, hidden + 256);
    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
        "a hidden below the size floor must keep the standalone norm"
    );
}

#[test]
fn gate_folds_skip_rmsnorm_at_hidden_floor() {
    // Exactly at the floor the same chain fuses, proving the boundary is the
    // only thing the smaller case tripped (not any structural mismatch).
    let hidden = RMSNORM_FUSION_MIN_HIDDEN;
    let mut graph = skip_rms_graph(hidden, hidden + 256);
    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
        "a hidden at the size floor must fuse"
    );
    assert!(graph.validate().is_ok());
}

#[test]
fn derived_min_hidden_reproduces_h200_anchor_and_scales_with_sm_count() {
    // The one calibrated point reproduces itself exactly (round-nearest).
    assert_eq!(
        derived_min_hidden(RMSNORM_FUSION_ANCHOR_SM_COUNT),
        RMSNORM_FUSION_MIN_HIDDEN,
        "the H200 anchor (132 SM) must map back to its calibrated 1280 floor"
    );
    // RTX 4060 laptop: 24 SM -> round(10 * 24 / 132) = 2 chunks = 256. This is
    // a *corroboration*, not a fit: the slope came only from the H200 anchor,
    // and 256 <= 896 predicts the measured neutral-to-faster hidden-896 fold.
    assert_eq!(derived_min_hidden(24), 256);
    // Monotonic in SM count, and never below one 128-wide chunk.
    assert!(derived_min_hidden(1) >= RMSNORM_FUSION_WARP_HALF4_MULTIPLE);
    assert_eq!(derived_min_hidden(0), RMSNORM_FUSION_WARP_HALF4_MULTIPLE);
    assert!(derived_min_hidden(264) > derived_min_hidden(132));
    // Every derived floor is a whole 128 chunk (the fold only fires on those).
    for sm in [1u32, 8, 24, 60, 132, 200, 264] {
        assert_eq!(
            derived_min_hidden(sm) % RMSNORM_FUSION_WARP_HALF4_MULTIPLE,
            0
        );
    }
}

#[test]
fn fusion_benefit_gate_is_device_derived() {
    let h200 = CudaDeviceCapabilities::for_test((9, 0), 132, 0);
    let rtx4060 = CudaDeviceCapabilities::for_test((8, 9), 24, 0);
    // Hidden 896 (== qwen 0.5B, granite-1B MoE is 1024): below the H200 floor
    // (1280) but above the RTX 4060 floor (256), so the two devices disagree —
    // exactly the batch/device split #1421 is about.
    assert!(!fusion_benefit_is_positive(896, 1, 896, Some(h200)));
    assert!(fusion_benefit_is_positive(896, 1, 896, Some(rtx4060)));
    // Device unknown falls back to the H200-calibrated global constant, so the
    // historical behavior (and every existing unit test) is preserved.
    assert!(!fusion_benefit_is_positive(896, 1, 896, None));
    assert!(fusion_benefit_is_positive(
        RMSNORM_FUSION_MIN_HIDDEN,
        1,
        0,
        None
    ));
}

#[test]
fn device_aware_gate_folds_small_hidden_on_consumer_gpu() {
    // A fully fusable hidden-896 chain that the H200 floor (and the None
    // fallback) keep unfused, but a 24-SM consumer GPU folds — capturing the
    // M>=2 structural win on the exact small models (#1421). The fold changes
    // the fp16 reduction order (not bit-identical; see the struct docs).
    let hidden = 896;
    let rtx4060 = CudaDeviceCapabilities::for_test((8, 9), 24, 0);

    let mut folded = skip_rms_graph(hidden, hidden + 256);
    CudaSkipRmsNormMatMulFusion::for_device(Some(rtx4060))
        .run(&mut folded, &PassContext::new())
        .unwrap();
    assert!(
        folded
            .nodes()
            .values()
            .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
        "a 24-SM device must fold hidden 896 (floor 256)"
    );
    assert!(folded.validate().is_ok());

    let mut kept = skip_rms_graph(hidden, hidden + 256);
    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut kept, &PassContext::new())
        .unwrap();
    assert!(
        kept.nodes()
            .values()
            .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
        "device-unknown (H200 fallback) must keep the standalone norm at 896"
    );
}

#[test]
fn folds_skip_rmsnorm_into_gate_up_swiglu_node() {
    // Hidden at the size floor, intermediate > hidden so the paired gate/up
    // node keeps the general scales_f16 entry (K <= N).
    let hidden = RMSNORM_FUSION_MIN_HIDDEN;
    let intermediate = hidden * 2;
    let mut graph = post_attention_swiglu_graph(hidden, intermediate);

    for pass in cuda_optimization_passes(None, CudaRewriteTarget::Standalone) {
        pass.run(&mut graph, &PassContext::new()).unwrap();
    }

    // Norm is gone and gate/up are collapsed into one SwiGLU node.
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
        "the standalone norm must be folded away"
    );
    let swiglu = graph
        .nodes()
        .values()
        .find(|node| native_pair(node))
        .expect("a fused gate/up SwiGLU node must exist");

    let pre_out = value_id_by_name(&graph, "pre_out");
    let gamma = value_id_by_name(&graph, "gamma");
    // The SwiGLU node now carries the RMS prologue: activation is the
    // residual sum, gamma lands at slot 5 (after [x, W_gate, Sg, W_up, Su]),
    // and the prologue markers are set. A single reduction now serves both
    // projections.
    assert_eq!(
        swiglu.inputs()[0],
        Some(pre_out),
        "activation is the preceding residual sum"
    );
    assert_eq!(swiglu.inputs().len(), 6, "gamma appended at slot 5");
    assert_eq!(swiglu.inputs().get(5).copied().flatten(), Some(gamma));
    assert!(StandaloneCudaRewrite::selected(&graph, swiglu));
    assert_eq!(
        swiglu.attr("epsilon").and_then(Attribute::as_float),
        Some(9.999_999e-7)
    );
    assert!(graph.validate().is_ok());
}

#[test]
fn gate_up_swiglu_node_stays_unfused_below_hidden_floor() {
    // The same fan-out-2 chain, one reduction chunk below the floor: the
    // SwiGLU node must keep the standalone norm (benefit is negative for a
    // tiny hidden even though a single fused reduction would serve both).
    let hidden = RMSNORM_FUSION_MIN_HIDDEN - RMSNORM_FUSION_WARP_HALF4_MULTIPLE;
    let intermediate = hidden * 2;
    let mut graph = post_attention_swiglu_graph(hidden, intermediate);

    for pass in cuda_optimization_passes(None, CudaRewriteTarget::Standalone) {
        pass.run(&mut graph, &PassContext::new()).unwrap();
    }

    assert!(
        graph
            .nodes()
            .values()
            .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
        "below the floor the standalone norm must survive"
    );
    let swiglu = graph
        .nodes()
        .values()
        .find(|node| native_pair(node))
        .expect("the gate/up pair still fuses on its own");
    assert!(
        swiglu.attr("epsilon").is_none(),
        "the SwiGLU node must not carry an RMS prologue below the floor"
    );
}

#[test]
fn folds_chained_blocks_sharing_residual_sum() {
    // Two chained decoder blocks: block 0's norm residual sum feeds block 1's
    // norm as its skip/residual. Both norms are independently fusable, and
    // applying block 0's fold rewires+GCs the shared sum value — so block 1's
    // fold must resolve its (now-redirected) residual instead of referencing
    // the deleted value. This is the graph shape that dangled before the
    // redirect map. Every value stays live and both norms fold.
    let hidden = RMSNORM_FUSION_MIN_HIDDEN;
    let following_n = hidden + 256;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    // The residual stream entering block 0.
    let res_in = value(&mut graph, "res_in", DataType::Float16, hidden);
    graph.add_input(res_in);

    let gamma0 = vec1d(&mut graph, "gamma0", DataType::Float16, hidden);
    let gamma1 = vec1d(&mut graph, "gamma1", DataType::Float16, hidden);
    for g in [gamma0, gamma1] {
        graph.set_initializer(
            g,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![hidden], vec![0u8; hidden * 2]).into(),
            ),
        );
    }

    // Block 0: preceding GEMV → SkipSLN(input, skip=res_in) → following GEMV.
    let x0 = value(&mut graph, "x0", DataType::Float16, hidden + 128);
    graph.add_input(x0);
    let pre0 = projection(&mut graph, "pre0", x0, hidden + 128, hidden);
    let norm0 = value(&mut graph, "norm0", DataType::Float16, hidden);
    let mean0 = graph.create_value(DataType::Float32, Vec::new());
    let inv0 = graph.create_value(DataType::Float32, Vec::new());
    let sum0 = value(&mut graph, "sum0", DataType::Float16, hidden);
    let mut skip0 = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(pre0), Some(res_in), Some(gamma0)],
        vec![norm0, mean0, inv0, sum0],
    );
    skip0.set_domain(MICROSOFT_DOMAIN);
    skip0
        .attributes
        .insert("epsilon".into(), Attribute::Float(1e-6));
    graph.insert_node(skip0);
    let post0 = projection(&mut graph, "post0", norm0, hidden, following_n);
    graph.add_output(post0);

    // Block 1: preceding GEMV → SkipSLN(input, skip=sum0) → following GEMV.
    // Block 1's preceding consumes its own activation so block 0's normalized
    // output keeps fan-out 1; only the residual sum (sum0) is shared.
    let x1 = value(&mut graph, "x1", DataType::Float16, hidden + 128);
    graph.add_input(x1);
    let pre1 = projection(&mut graph, "pre1", x1, hidden + 128, hidden);
    let norm1 = value(&mut graph, "norm1", DataType::Float16, hidden);
    let mean1 = graph.create_value(DataType::Float32, Vec::new());
    let inv1 = graph.create_value(DataType::Float32, Vec::new());
    let sum1 = value(&mut graph, "sum1", DataType::Float16, hidden);
    let mut skip1 = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(pre1), Some(sum0), Some(gamma1)],
        vec![norm1, mean1, inv1, sum1],
    );
    skip1.set_domain(MICROSOFT_DOMAIN);
    skip1
        .attributes
        .insert("epsilon".into(), Attribute::Float(1e-6));
    graph.insert_node(skip1);
    let post1 = projection(&mut graph, "post1", norm1, hidden, following_n);
    graph.add_output(post1);
    // Keep block 1's residual sum live via an Identity sink (not a graph
    // output, which the fusion intentionally refuses to fold).
    let sum1_sink = value(&mut graph, "sum1_sink", DataType::Float16, hidden);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(sum1)],
        vec![sum1_sink],
    ));
    graph.add_output(sum1_sink);

    CudaSkipRmsNormMatMulFusion::default()
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // Both norms fold and the graph stays structurally valid.
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
        "both chained norms must fold"
    );
    assert!(
        graph.validate().is_ok(),
        "no dangling shared residual value"
    );

    // Block 1's preceding GEMV folds the *redirected* residual: sum0 became
    // block 0's preceding output (pre0_out), so pre1 must fold pre0_out.
    let pre0_out = value_id_by_name(&graph, "pre0_out");
    let pre1_out = value_id_by_name(&graph, "pre1_out");
    let pre1_node = node_producing(&graph, pre1_out);
    assert_eq!(
        pre1_node.inputs().get(5).copied().flatten(),
        Some(pre0_out),
        "block 1 folds the redirected residual (block 0's preceding output)"
    );
}
