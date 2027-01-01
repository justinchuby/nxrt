use super::*;

#[test]
fn folds_qkv_bias_into_matmul_nbits() {
    let mut graph = qkv_bias_graph(DataType::Float16, 1152, true);
    CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(graph.num_nodes(), 1, "the Add must be folded away");
    let fused = graph.nodes().values().next().unwrap();
    assert_eq!(fused.op_type, "MatMulNBits");
    assert!(ProjectionArithmetic::read(fused).post);
    assert_eq!(fused.inputs().len(), 6, "bias occupies input slot 5");
    assert!(fused.inputs()[3].is_none() && fused.inputs()[4].is_none());
    assert!(fused.inputs()[5].is_some(), "bias must be wired at index 5");
    // The fused node's single output is still the (sole) graph output and
    // inherits the folded Add output's name so output binding is stable.
    let out = fused.outputs()[0].unwrap();
    assert_eq!(graph.outputs(), vec![out]);
    assert_eq!(graph.value(out).name.as_deref(), Some("out"));
    assert!(graph.validate().is_ok());
}

#[cfg(feature = "fusion-ablation")]
#[test]
fn cuda_post_bias_respects_ablation() {
    use nxrt_optimizer::ablation::Ablation;
    for target in [CudaRewriteTarget::Standalone, CudaRewriteTarget::OrtPlugin] {
        let mut g = qkv_bias_graph(DataType::BFloat16, 32, true);
        CudaMatMulNBitsBiasFusion(target)
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(node_producing(&g, g.outputs()[0]).op_type, "Add");
    }
    let rule = crate::fusion::Rules::CudaMatMulNBitsBiasFusion;
    for enabled in [false, true] {
        let mut graph = qkv_bias_graph(DataType::Float16, 32, true);
        let result = graph.outputs()[0];
        let mut policy = Ablation::default()
            .observed()
            .with_registry(crate::fusion::Rules::RULES);
        if !enabled {
            policy = policy.without_exact([rule.clone()]);
        }
        let mut passes = cuda_optimization_passes(None, CudaRewriteTarget::Standalone);
        policy.register(&mut passes);
        for pass in passes
            .into_iter()
            .filter(|p| p.name() == "CudaMatMulNBitsBiasFusion")
        {
            pass.run(&mut graph, &PassContext::new()).unwrap();
        }
        let counts = &policy.snapshot()[&rule];
        assert_eq!(
            (counts.changed, counts.skipped),
            (usize::from(enabled), usize::from(!enabled))
        );
        assert_eq!(graph.outputs(), [result]);
        let n = graph.node(graph.value(result).producer().unwrap());
        assert_eq!(StandaloneCudaRewrite::selected(&graph, n), enabled);
    }
}

#[test]
fn respects_overridable_bias() {
    let mut graph = qkv_bias_graph(DataType::Float16, 32, true);
    let bias = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "Add")
        .unwrap()
        .inputs()[1]
        .unwrap();
    graph.add_input(bias);
    CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(graph.nodes().values().any(|n| n.op_type == "Add"));
}

#[test]
fn does_not_fold_non_initializer_bias() {
    let mut graph = qkv_bias_graph(DataType::Float16, 1152, false);
    CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 2, "a runtime bias must not be folded");
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| !ProjectionArithmetic::read(node).post)
    );
}

#[test]
fn does_not_fold_wrong_shape_bias() {
    let mut graph = qkv_bias_graph(DataType::Float16, 1152, true);
    // Retype the bias initializer value to a 2-D shape so it no longer
    // matches the `[N]` epilogue contract.
    let bias = graph
        .values()
        .iter()
        .find_map(|(id, v)| (v.name.as_deref() == Some("bias")).then_some(id))
        .unwrap();
    graph
        .value_mut(bias)
        .set_shape(vec![Dim::Static(2), Dim::Static(1152)]);
    CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 2, "a non-[N] bias must not be folded");
}

#[test]
fn does_not_fold_when_matmul_output_is_shared() {
    let mut graph = qkv_bias_graph(DataType::Float16, 1152, true);
    // Add a second consumer of the MatMulNBits output so the GEMV result
    // escapes beyond the Add; folding would drop that observable value.
    let mm_out = graph
        .values()
        .iter()
        .find_map(|(id, v)| (v.name.as_deref() == Some("mm_out")).then_some(id))
        .unwrap();
    let sink = value(&mut graph, "sink", DataType::Float16, 1152);
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(mm_out)], vec![sink]));
    graph.add_output(sink);
    CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| !ProjectionArithmetic::read(node).post),
        "a shared GEMV output must not be folded"
    );
}

#[test]
fn fuses_paired_gate_up_swiglu_for_bfloat16_projections() {
    // #1528: every BFloat16 decode model was held on the unfused two-GEMV +
    // `swish` + `mul` path because the gate demanded Float16. `run_bf16`
    // stages the dynamic operands into an fp16 arena and caches slots 2/4 —
    // which exist only for this fusion — so BFloat16 reaches the very same
    // paired kernel and must fuse exactly like Float16 does.
    let mut graph = gate_up_graph_dtype(QWEN_GATE_UP_K, QWEN_GATE_UP_N, DataType::BFloat16);
    CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(
        graph.num_nodes(),
        1,
        "a BFloat16 gate/up pair must collapse into one node just like fp16"
    );
    let fused = graph.nodes().values().next().unwrap();
    assert_eq!(fused.op_type, "MatMulNBits");
    assert!(
        ProjectionArithmetic::read(fused).pair,
        "the BFloat16 pair must select the paired kernel"
    );
}

#[test]
fn does_not_fuse_gate_up_with_mismatched_activation_and_scale_dtypes() {
    // Widening the gate to accept BFloat16 must not widen it to accept a
    // *mixed* pair: the paired kernel has one fixed device signature, and
    // `run_bf16` stages on the strength of a single uniform dtype.
    let mut graph = gate_up_graph_dtype(QWEN_GATE_UP_K, QWEN_GATE_UP_N, DataType::BFloat16);
    let scales = graph
        .nodes()
        .values()
        .find(|node| node.op_type == "MatMulNBits")
        .and_then(|node| node.inputs()[2])
        .expect("the projection carries a scales input");
    graph.value_mut(scales).set_dtype(DataType::Float16);
    CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    asserts_not_fused(&graph);
}

#[test]
fn native_swiglu_projections_require_unit_alpha() {
    for (alpha, expected) in [(1., 1), (1.702, 3)] {
        let mut graph = standard_gate_up(QWEN_GATE_UP_K, QWEN_GATE_UP_N, DataType::Float16);
        let id = graph.value(graph.outputs()[0]).producer().unwrap();
        let mut node = graph.node_mut(id);
        node.attributes_mut()
            .insert("alpha".into(), Attribute::Float(alpha));
        CudaGateUpSwiGluFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), expected);
    }
}

#[test]
fn fuses_paired_gate_up_swiglu() {
    let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, true);
    CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(
        graph.num_nodes(),
        1,
        "both projections and the Mul collapse into one node"
    );
    let fused = graph.nodes().values().next().unwrap();
    assert_eq!(fused.op_type, "MatMulNBits");
    assert_eq!(fused.domain(), MICROSOFT_DOMAIN);
    assert!(ProjectionArithmetic::read(fused).pair);
    assert!(
        silu_mul(fused).is_none(),
        "the silu_mul marker must not leak onto the fused MatMulNBits"
    );
    assert_eq!(
        fused.inputs().len(),
        5,
        "inputs are [x, W_gate, scales_gate, W_up, scales_up]"
    );
    assert!(fused.inputs().iter().all(Option::is_some));
    assert_eq!(
        fused.attr("N").and_then(Attribute::as_int),
        Some(QWEN_GATE_UP_N as i64)
    );
    // The fused node keeps the Mul's output value, so downstream binding is
    // stable.
    let out = fused.outputs()[0].unwrap();
    assert_eq!(graph.outputs(), vec![out]);
    assert_eq!(graph.value(out).name.as_deref(), Some("output"));
    assert!(graph.validate().is_ok());
}

#[test]
fn fuses_paired_gate_up_swiglu_for_non_qwen_shapes() {
    // Genericity proof: the identical structural + capability gate must fire
    // on architectures with dimensions unrelated to Qwen, because it never
    // looks at K/N magnitudes — only block-32/4-bit/fp16 compatibility and
    // the paired op/topology.
    for (k, n) in NON_QWEN_GATE_UP_SHAPES {
        let mut graph = gate_up_graph(k, n, true);
        CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(
            graph.num_nodes(),
            1,
            "gate/up SwiGLU must fuse for non-Qwen shape K={k}, N={n}"
        );
        let fused = graph.nodes().values().next().unwrap();
        assert!(
            ProjectionArithmetic::read(fused).pair,
            "paired kernel missing for K={k}, N={n}"
        );
        assert_eq!(fused.attr("N").and_then(Attribute::as_int), Some(n as i64));
        assert!(graph.validate().is_ok());
    }
}

#[test]
fn does_not_fuse_when_activation_differs() {
    let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, false);
    CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(
        graph.num_nodes(),
        3,
        "projections on different activations must not be paired"
    );
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| !ProjectionArithmetic::read(node).pair)
    );
}

#[test]
fn does_not_fuse_incompatible_block_size() {
    // Correct structure but block_size != 32: the paired kernel's `lane>>2`
    // scale indexing only maps for block-32 quantization.
    let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, true);
    set_matmul_attr(&mut graph, "block_size", 64);
    CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    asserts_not_fused(&graph);
}

#[test]
fn does_not_fuse_incompatible_bits() {
    // Correct structure but bits != 4: the paired kernel unpacks 4-bit
    // nibbles only.
    let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, true);
    set_matmul_attr(&mut graph, "bits", 8);
    CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    asserts_not_fused(&graph);
}

#[test]
fn does_not_fuse_non_fp16_projection() {
    // fp32 activation/scales/output: the paired kernel is fp16-only.
    let mut graph = gate_up_graph_dtype(QWEN_GATE_UP_K, QWEN_GATE_UP_N, DataType::Float32);
    CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    asserts_not_fused(&graph);
}

#[test]
fn does_not_fuse_mismatched_output_width() {
    // Structurally impossible pairing: gate.N != up.N. Paired projections
    // feeding one elementwise Mul must share output width.
    let mut graph = gate_up_graph_asymmetric(QWEN_GATE_UP_K, QWEN_GATE_UP_N, QWEN_GATE_UP_N / 2);
    CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    // The mismatched-width Mul is not even a valid SwiGLU pairing, so the
    // three nodes are untouched.
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| !ProjectionArithmetic::read(node).pair)
    );
}

#[test]
fn does_not_fuse_untagged_mul() {
    let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, true);
    let mul_id = replace_checkpoint_mul(&mut graph, "Mul");
    for attr in ["_cuda_silu_mul", "_cuda_decomposed_silu", ROUND_SIGMOID] {
        graph
            .node_mut(mul_id)
            .attributes_mut()
            .insert(attr.into(), Attribute::Int(1));
    }
    assert_eq!(silu_mul(graph.node(mul_id)), None);
    CudaGateUpSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 3, "an untagged Mul must not be fused");
}

#[test]
fn native_swiglu_preserves_asymmetric_ports_and_layout() {
    for dtype in DECOMPOSED_SILU_DTYPES {
        let mut graph = standard_gate_up(96, 16, dtype);
        let ids = graph
            .nodes()
            .iter()
            .filter_map(|(id, n)| (n.op_type == "MatMulNBits").then_some(id))
            .collect::<Vec<_>>();
        for (i, id) in ids.into_iter().enumerate() {
            let zp = vec1d(&mut graph, &format!("zp{i}"), DataType::Uint8, 32);
            graph.set_initializer(
                zp,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Uint8, vec![32], vec![0; 32]).into(),
                ),
            );
            let mut n = graph.node(id).clone();
            n.push_input(Some(zp));
            graph.replace_node(id, n);
        }
        CudaGateUpSwiGluFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let mut dynamic = graph.clone();
        let rows = dynamic.intern_symbol("rows");
        let x = dynamic.inputs()[0];
        let y = dynamic.outputs()[0];
        dynamic
            .value_mut(x)
            .set_shape(vec![rows.into(), Dim::Static(96)]);
        dynamic
            .value_mut(y)
            .set_shape(vec![rows.into(), Dim::Static(16)]);
        let dynamic = reload(dynamic);
        let call = dynamic.nodes().values().next().unwrap();
        assert!(StandaloneCudaRewrite::needs_sizing(&dynamic, call).unwrap());
        let mut graph = reload(graph);
        let n = graph.nodes().values().next().unwrap();
        assert_eq!(n.inputs().len(), 8);
        assert_eq!(n.inputs()[5], None);
        assert!(!round_sigmoid(n));
        assert!(StandaloneCudaRewrite::selected(&graph, n));
        let id = n.id();
        let mut corrupt = graph.clone();
        corrupt.replace_input(id, 6, None);
        assert!(!StandaloneCudaRewrite::selected(&corrupt, corrupt.node(id)));
        let weight = n.inputs()[1].unwrap();
        let mut truncated = graph.clone();
        truncated.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Uint8, vec![16, 3, 16], vec![0]).into(),
            ),
        );
        assert!(!StandaloneCudaRewrite::selected(
            &truncated,
            truncated.node(id)
        ));
        graph.add_input(weight);
        assert!(!StandaloneCudaRewrite::selected(&graph, graph.node(id)));
    }
}
