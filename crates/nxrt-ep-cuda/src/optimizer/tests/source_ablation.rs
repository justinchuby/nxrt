//! Exercise each CUDA graph pass in isolation. This proves changes to
//! serialized graphs and kernel admission, never GPU execution or latency.
use super::*;
use crate::fusion::Rules;
use nxrt_optimizer::ablation::{Ablation, Fusion};
use std::collections::BTreeSet;

fn storage_attention() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = static_shape([1, 1, 4, 64]);
    let q = g.create_named_value("q", DataType::Float32, shape.clone());
    g.add_input(q);
    let mut inputs = vec![Some(q)];
    for name in ["k", "v"] {
        let x = g.create_named_value(name, DataType::Float16, shape.clone());
        g.add_input(x);
        let wide = g.create_value(DataType::Float32, shape.clone());
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![wide]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        g.insert_node(cast);
        inputs.push(Some(wide));
    }
    let lengths = g.create_named_value("lengths", DataType::Int64, static_shape([1]));
    g.add_input(lengths);
    inputs.extend([None, None, None, Some(lengths)]);
    let y = g.create_named_value("out", DataType::Float32, shape);
    g.insert_node(Node::new(NodeId(0), "Attention", inputs, vec![y]));
    g.add_output(y);
    g
}

fn residual() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [a, b, sum, norm, out] =
        ["a", "b", "sum", "norm", "out"].map(|name| value(&mut g, name, DataType::Float32, 128));
    g.add_input(a);
    g.add_input(b);
    let gamma = vec1d(&mut g, "gamma", DataType::Float32, 128);
    g.set_initializer(
        gamma,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![128], 1f32.to_le_bytes().repeat(128))
                .into(),
        ),
    );
    for (op, x, y, z) in [
        ("Add", a, b, sum),
        ("RMSNormalization", sum, gamma, norm),
        ("Add", sum, norm, out),
    ] {
        g.insert_node(Node::new(NodeId(0), op, vec![Some(x), Some(y)], vec![z]));
    }
    g.add_output(out);
    g
}

fn ops(g: &Graph) -> Vec<(String, String)> {
    let mut result: Vec<_> = g
        .nodes()
        .values()
        .map(|n| (n.domain().to_owned(), n.op_type.clone()))
        .collect();
    result.sort();
    result
}

fn check(rule: Fusion, source: Graph, native: usize) {
    let name = rule.key().1;
    let before = ops(&source);
    for requested_off in [false, true] {
        let enabled = !requested_off || !rule.optional();
        let mut graph = source.clone();
        let mut policy = Ablation::default().observed().with_registry(Rules::RULES);
        if requested_off {
            policy = policy.without_exact([rule.clone()]);
        }
        let mut passes = cuda_optimization_passes(None, CudaRewriteTarget::Standalone);
        let mut expected_passes: Vec<_> = passes.iter().map(|p| p.name().to_owned()).collect();
        assert_eq!(
            expected_passes
                .iter()
                .filter(|p| p.as_str() == name)
                .count(),
            1,
            "{name} registration"
        );
        if !enabled {
            expected_passes.retain(|p| p != name);
        }
        policy.register(&mut passes);
        assert_eq!(
            passes.iter().map(|p| p.name()).collect::<Vec<_>>(),
            expected_passes,
            "{name} changed another registration"
        );
        passes.retain(|p| p.name() == name);
        for pass in passes {
            pass.run(&mut graph, &PassContext::new())
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
        let stats = policy.snapshot();
        let c = &stats[&rule];
        assert_eq!(
            (c.changed, c.skipped),
            (usize::from(enabled), usize::from(!enabled)),
            "{name}"
        );
        assert_eq!(graph.outputs(), source.outputs(), "{name} output order");
        assert_eq!(graph.inputs(), source.inputs(), "{name} input order");
        let expected = ops(&graph);
        assert_eq!(expected != before, enabled, "{name} structural change");
        let fresh = reload(graph);
        assert_eq!(ops(&fresh), expected, "{name} serialized operators");
        fresh
            .validate()
            .unwrap_or_else(|e| panic!("{name} invalid replay: {e:?}"));
        for (original, replayed) in [
            (source.inputs(), fresh.inputs()),
            (source.outputs(), fresh.outputs()),
        ] {
            assert_eq!(original.len(), replayed.len(), "{name} arity");
            for (&a, &b) in original.iter().zip(replayed) {
                let (a, b) = (source.value(a), fresh.value(b));
                if let Some(port) = a.name.as_deref().filter(|s| !s.is_empty()) {
                    assert_eq!(b.name.as_deref(), Some(port), "{name} name");
                }
                assert_eq!(a.dtype(), b.dtype(), "{name} dtype");
                assert_eq!(a.shape(), b.shape(), "{name} shape");
            }
        }
        let selected = fresh
            .nodes()
            .values()
            .filter(|n| StandaloneCudaRewrite::selected(&fresh, n))
            .count();
        assert_eq!(
            selected,
            if enabled { native } else { 0 },
            "{name} native selections"
        );
    }
}

#[test]
fn cuda_graph_passes_respect_policy_and_reload() {
    let mut env = EnvVarGuard::acquire();
    for name in [
        SKIP_RMSNORM_FUSION_ENABLE_ENV,
        QKV_FUSION_ENABLE_ENV,
        FUSED_GEMM_FUSION_ENABLE_ENV,
        "NXRT_CUDA_ENABLE_F32_RESIDUAL_RMS_FUSION",
    ] {
        env.set(name, "1");
    }
    for name in [
        LINEAR_ATTENTION_GATING_DISABLE_ENV,
        CONST_CAST_FOLD_DISABLE_ENV,
        IDENTITY_CAST_FOLD_DISABLE_ENV,
    ] {
        env.unset(name);
    }
    let mut covered = BTreeSet::new();
    let mut probe = |rule: Fusion, source: Graph, native| {
        assert!(covered.insert(rule.clone()));
        if [
            Rules::CudaGateUpSwiGluFusion,
            Rules::CudaMatMulNBitsBiasFusion,
            Rules::CudaSkipRmsNormMatMulFusion,
            Rules::CudaQkvProjectionFusion,
        ]
        .contains(&rule)
        {
            let mut private = source.clone();
            private_projections(&mut private, 1);
            check(rule.clone(), private, native);
        }
        check(rule, source, native);
    };
    use super::super::half_weight_matmul_tests::{graph_with, matmul_of_transposed_cast};
    probe(
        Rules::CudaHalfWeightMatMulFusion,
        graph_with(
            DataType::Float16,
            matmul_of_transposed_cast(Some(vec![1, 0])),
        ),
        1,
    );
    probe(
        Rules::CudaSiluFusion,
        decomposed_swiglu_glue_graph(DataType::Float16),
        1,
    );
    probe(
        Rules::CudaRsqrtFusion,
        rsqrt_glue_graph(DataType::Float16).0,
        1,
    );
    probe(
        Rules::CudaL2NormalizeFusion,
        l2_square_glue_graph(128, None).0,
        1,
    );
    probe(Rules::CudaSwiGluFusion, swish_swiglu_graph(None), 1);
    probe(
        Rules::CudaGateUpSwiGluFusion,
        standard_gate_up(64, 16, DataType::Float16),
        1,
    );
    probe(
        Rules::CudaSkipRmsNormFusion,
        bf16_skip_seam_graph(128, DataType::BFloat16),
        1,
    );
    probe(Rules::CudaFp32ResidualRmsFusion, residual(), 1);
    probe(Rules::CudaFusedGemmFusion, epilogue_graph(), 2);
    probe(Rules::CudaBiasGeluFusion, epilogue_graph(), 2);
    probe(Rules::CudaStorageAttentionFusion, storage_attention(), 0);
    probe(
        Rules::CudaLinearAttentionGatingFusion,
        gated_delta_la_graph(4, true),
        1,
    );
    // Additional input form for the same cleanup registration.
    check(
        Rules::CudaDropNormalizationCasts,
        cast_wrapped_rms_norm_graph_bf16(128).0,
        1,
    );
    probe(
        Rules::CudaDropNormalizationCasts,
        cast_wrapped_skip_norm_graph(128).0,
        0,
    );
    probe(
        Rules::CudaFoldConstantTranspose,
        const_transpose_graph(3, 4, Some(vec![1, 0])).0,
        0,
    );
    probe(
        Rules::CudaFoldConstantCast,
        const_cast_graph(6, DataType::BFloat16, vec![0; 12], DataType::Float32).0,
        0,
    );
    probe(Rules::CudaDropIdentityCast, identity_cast_graph(), 0);
    probe(
        Rules::CudaMatMulNBitsBiasFusion,
        qkv_bias_graph(DataType::Float16, 32, true),
        1,
    );
    probe(
        Rules::CudaSkipRmsNormMatMulFusion,
        skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256),
        2,
    );
    probe(
        Rules::CudaQkvProjectionFusion,
        qkv_graph(64, 8, 4, 4, true).graph,
        0,
    );
    probe(
        Rules::CudaOnDeviceConstantSelect,
        longrope_if_graph(vec![4, 2], vec![2, 2], 2, true).0,
        0,
    );
    let (mut packed, _) = super::super::gguf_packed_arithmetic_tests::packed_mul_mat(
        nxrt_ir::dequantize_packed::Format::Q4K,
    );
    nxrt_ir::packed_arithmetic::ArithmeticPreference::Q8.stamp_model_metadata(&mut packed);
    probe(Rules::CudaGgufPackedArithmetic, packed, 0);
    // Fixed-pair attention uses closed replacements, tested separately
    // by recorded_profiles_select_from_wire_and_recheck_ports.
    let registered = Rules::RULES
        .iter()
        .filter(|r| r.key().0 == "cuda" && **r != Rules::CudaFixedPairRecordedAttention)
        .cloned()
        .collect::<BTreeSet<_>>();
    assert_eq!(covered, registered);
    assert_eq!(covered.iter().filter(|r| r.optional()).count(), 15);
}
