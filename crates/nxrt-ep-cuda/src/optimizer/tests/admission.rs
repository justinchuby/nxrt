use super::*;

#[test]
fn reversed_masked_affine_moe_is_not_admitted_by_cuda_optimizer() {
    let passes = cuda_optimization_passes(None, CudaRewriteTarget::Standalone);
    assert!(
        passes
            .iter()
            .any(|pass| pass.name() == "QuantizedGroupedFusion")
    );
    // The current CUDA QMoE would pick different ties, normalize over a
    // different set of logits, and multiply inactive contributions.
    assert!(!passes.iter().any(|pass| pass.name() == "RoutedMoeFusion"));
    assert!(
        !passes
            .iter()
            .any(|pass| pass.name() == "SoftmaxFirstMoeFusion")
    );
}

#[test]
fn folds_bf16_residual_add_norm_into_skip_node() {
    // The fold is opt-in, and this test asserts BOTH the default (flag unset)
    // and the enabled path. It holds the env lock for its whole body and
    // toggles the flag through the guard, which restores the prior value on
    // drop, so it never races a concurrent reader of the default.
    let mut env = EnvVarGuard::acquire();
    env.unset(SKIP_RMSNORM_FUSION_ENABLE_ENV);
    for gamma_dtype in [DataType::BFloat16, DataType::Float32] {
        let mut graph = bf16_skip_seam_graph(6656, gamma_dtype);
        let a = value_id_by_name(&graph, "a");
        let b = value_id_by_name(&graph, "b");
        let gamma = value_id_by_name(&graph, "gamma");
        let sum = value_id_by_name(&graph, "sum");
        let normalized = value_id_by_name(&graph, "normalized");

        let pass = CudaSkipRmsNormFusion(CudaRewriteTarget::Standalone);
        pass.run(&mut graph, &PassContext::new()).unwrap();

        // The fold is opt-in; without the flag the seam is left intact.
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.op_type == "SimplifiedLayerNormalization"),
            "default (flag unset) leaves the standalone norm (gamma={gamma_dtype:?})"
        );

        env.set(SKIP_RMSNORM_FUSION_ENABLE_ENV, "1");
        let mut portable = graph.clone();
        pass.run(&mut portable, &PassContext::new().with_serializable_graph())
            .unwrap();
        assert_eq!(portable.num_nodes(), graph.num_nodes());
        assert!(!portable.opset_imports().contains_key(CUDA_DOMAIN));
        let result = pass.run(&mut graph, &PassContext::new());
        env.unset(SKIP_RMSNORM_FUSION_ENABLE_ENV);
        result.unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.op_type != "SimplifiedLayerNormalization"),
            "the standalone norm must be deleted (gamma={gamma_dtype:?})"
        );
        let skip_nodes: Vec<&Node> = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "SkipSimplifiedLayerNormalization")
            .collect();
        assert_eq!(
            skip_nodes.len(),
            1,
            "exactly one skip node (gamma={gamma_dtype:?})"
        );
        let skip = skip_nodes[0];
        assert_eq!(skip.domain(), CUDA_DOMAIN);
        assert!(StandaloneCudaRewrite::matches(skip));
        assert_eq!(StandaloneCudaRewrite::epsilon(skip), Some(9.999_999e-7));
        let mut altered = skip.clone();
        altered
            .attributes
            .insert("epsilon".into(), Attribute::Float(f32::NAN));
        assert!(StandaloneCudaRewrite::validate(&altered).is_err());
        assert_eq!(
            skip.inputs(),
            vec![Some(a), Some(b), Some(gamma)],
            "skip inputs = [a, b, gamma] (gamma={gamma_dtype:?})"
        );
        // Output[0] = normalized (reused), output[3] = residual sum (reused).
        assert_eq!(skip.outputs()[0], Some(normalized));
        assert_eq!(skip.outputs()[3], Some(sum));
        assert_eq!(skip.outputs().len(), 4);

        // The residual sum is now produced by the skip node and still feeds
        // the next block's residual add.
        assert_eq!(graph.value(sum).producer(), Some(skip.id()));
        let sum_consumers = graph.consumers(sum);
        assert_eq!(sum_consumers.len(), 1);
        assert_eq!(graph.node(sum_consumers[0]).op_type, "Add");

        // No standalone residual Add feeding the (now gone) norm remains for
        // that seam: only the *next* block's Add survives.
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Add")
                .count(),
            1,
            "only the next-block residual Add remains (gamma={gamma_dtype:?})"
        );
    }
}

#[test]
fn skip_rmsnorm_fusion_skips_fp16_seam() {
    // fp16 activations are NOT byte-exact under the bf16 fused kernel, so the
    // pass must leave the fp16 seam untouched.
    let mut graph = bf16_skip_seam_graph(6656, DataType::Float16);
    // Retype the activations to fp16.
    for name in ["a", "b", "sum", "normalized", "out", "next_res", "next_sum"] {
        let id = value_id_by_name(&graph, name);
        graph.value_mut(id).set_dtype(DataType::Float16);
    }
    // Enabled via the guard, which holds the env lock for the set→run→restore
    // window and returns the flag to its prior value on drop.
    let _env = EnvVarGuard::with_var(SKIP_RMSNORM_FUSION_ENABLE_ENV, "1");
    let result =
        CudaSkipRmsNormFusion(CudaRewriteTarget::Standalone).run(&mut graph, &PassContext::new());
    result.unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .any(|n| n.op_type == "SimplifiedLayerNormalization"),
        "fp16 seam must be left for CudaSkipRmsNormMatMulFusion, not folded here"
    );
    assert!(
        graph
            .nodes()
            .values()
            .all(|n| n.op_type != "SkipSimplifiedLayerNormalization"),
    );
}

#[test]
fn fuses_standard_domain_swish_as_the_swiglu_gate() {
    // #1528: `Swish` with a default (or explicit unit) alpha is exactly
    // SiLU, so it must fuse like the contrib spelling. Matching only
    // `com.microsoft.Silu` left these models running a standalone `swish`
    // kernel per layer and, because `CudaGateUpSwiGluFusion` keys off the
    // call this pass writes, also blocked the paired gate/up GEMV.
    for alpha in [None, Some(1.0)] {
        let mut graph = swish_swiglu_graph(alpha);
        CudaSwiGluFusion(CudaRewriteTarget::OrtPlugin)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 1, "alpha={alpha:?}");
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "Mul");
        assert_eq!(silu_mul(fused), Some(false), "alpha={alpha:?}");
        assert!(graph.validate().is_ok());
    }
}

#[test]
fn leaves_non_unit_alpha_swish_unfused() {
    // `Swish(x) = x * sigmoid(alpha * x)`; only alpha == 1 is SiLU, and the
    // fused kernel hard-codes that. Anything else must stay separate rather
    // than silently computing a different activation.
    let mut graph = swish_swiglu_graph(Some(1.702));
    CudaSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(graph.num_nodes(), 2);
    assert!(graph.nodes().values().all(|node| silu_mul(node).is_none()));
}

#[test]
fn fuses_equal_shape_silu_mul() {
    let mut graph = swiglu_graph(DataType::Float16, 7, 7);
    CudaSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(graph.num_nodes(), 1);
    let fused = graph.nodes().values().next().unwrap();
    assert_eq!(fused.op_type, "Mul");
    assert_eq!(silu_mul(fused), Some(false));
    assert_eq!(fused.inputs().len(), 2);
    assert!(graph.validate().is_ok());
}

#[test]
fn leaves_broadcast_silu_mul_separate() {
    let mut graph = swiglu_graph(DataType::Float16, 7, 1);
    CudaSwiGluFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(graph.num_nodes(), 2);
    assert!(graph.nodes().values().all(|node| silu_mul(node).is_none()));
}

#[test]
fn decomposed_silu_recovers_swiglu_in_both_execution_surfaces() {
    for dtype in DECOMPOSED_SILU_DTYPES {
        for target in [CudaRewriteTarget::Standalone, CudaRewriteTarget::OrtPlugin] {
            let mut graph = decomposed_swiglu_glue_graph(dtype);
            CudaSiluFusion(target)
                .run(&mut graph, &PassContext::new())
                .unwrap();
            if matches!(target, CudaRewriteTarget::OrtPlugin) {
                let silu = graph
                    .nodes()
                    .values()
                    .find(|n| n.op_type == "Silu")
                    .unwrap();
                assert_eq!(silu.domain(), MICROSOFT_DOMAIN);
                assert!(silu.attributes.is_empty());
                assert!(silu.runtime_artifact::<OrtDecomposedSilu>().is_some());
                assert!(!graph.opset_imports().contains_key(CUDA_DOMAIN));
            }
            CudaSwiGluFusion(target)
                .run(&mut graph, &PassContext::new())
                .unwrap();

            assert_eq!(graph.num_nodes(), 1, "Sigmoid + inner Mul must be removed");
            let fused = graph.nodes().values().next().unwrap();

            assert_eq!(
                fused.inputs(),
                graph.inputs().iter().copied().map(Some).collect::<Vec<_>>()
            );
            if matches!(target, CudaRewriteTarget::Standalone) {
                assert_eq!(fused.op_type, SILU_MUL_OP);
                assert!(round_sigmoid(fused));
                assert!(StandaloneCudaRewrite::selected(&graph, fused));
            } else {
                assert_eq!(fused.op_type, "Mul");
                assert_eq!(silu_mul(fused), Some(true));
                assert!(fused.attributes.is_empty());
            }
            graph.validate().unwrap();
        }
    }
}

#[test]
fn decomposed_silu_stays_private_when_exposed_as_output() {
    for (index, dtype) in DECOMPOSED_SILU_DTYPES.into_iter().enumerate() {
        let mut graph = decomposed_swiglu_glue_graph(dtype);
        let outer = graph.value(graph.outputs()[0]).producer().unwrap();
        let silu = graph.node(outer).inputs()[0].unwrap();
        let inner = graph.value(silu).producer().unwrap();
        if index == 1 {
            let mut node = graph.node(inner).clone();
            node.set_inputs(node.inputs().iter().copied().rev().collect());
            graph.replace_node(inner, node);
        }
        graph.add_output(silu);
        CudaSiluFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        CudaSwiGluFusion(CudaRewriteTarget::OrtPlugin)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 2);
        assert!(!graph.opset_imports().contains_key(MICROSOFT_DOMAIN));
        let node = graph.node(inner);
        assert_eq!(
            (node.domain(), node.op_type.as_str()),
            (CUDA_DOMAIN, DECOMPOSED_SILU_OP)
        );
        assert_eq!(graph.effective_opset(node), Some(1));
        assert_eq!(node.inputs(), [Some(graph.inputs()[0])]);
        assert_eq!(node.outputs(), [Some(silu)]);
        assert!(node.attributes.is_empty());
        assert!(StandaloneCudaRewrite::matches(node));
        let mut retagged = node.clone();
        retagged.op_type = "OtherOp".into();
        assert!(StandaloneCudaRewrite::validate(&retagged).is_err());
        assert_eq!(graph.value(silu).dtype(), dtype);
        graph.validate().unwrap();
    }
}

#[test]
fn decomposed_silu_keeps_narrow_stores_in_portable_graphs() {
    let mut graph = decomposed_swiglu_glue_graph(DataType::Float16);
    CudaSiluFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new().with_serializable_graph())
        .unwrap();
    assert_eq!(graph.num_nodes(), 3);
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| { node.is_default_domain() && !node.has_runtime_artifact() })
    );
    graph.validate().unwrap();
}

#[test]
fn decomposed_swiglu_reloads_at_both_native_boundaries() {
    let mut graph = decomposed_swiglu_glue_graph(DataType::Float16);
    CudaSiluFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let pass = CudaSwiGluFusion(CudaRewriteTarget::Standalone);
    pass.run(&mut graph, &PassContext::new().with_serializable_graph())
        .unwrap();
    assert_eq!(graph.num_nodes(), 2);
    let mut graph = reload(graph);
    let silu = graph
        .nodes()
        .values()
        .find(|n| n.domain() == CUDA_DOMAIN)
        .unwrap();
    assert!(StandaloneCudaRewrite::selected(&graph, silu));
    pass.run(&mut graph, &PassContext::new()).unwrap();
    let graph = reload(graph);
    let node = graph.nodes().values().next().unwrap();
    assert_eq!(node.op_type, SILU_MUL_OP);
    assert!(round_sigmoid(node));
    assert!(StandaloneCudaRewrite::selected(&graph, node));
}

#[test]
fn identity_cast_folding_retains_a_sealed_decomposed_silu_binding() {
    let _env = EnvVarGuard::without_var(IDENTITY_CAST_FOLD_DISABLE_ENV);
    let mut graph = decomposed_swiglu_glue_graph(DataType::Float16);
    let x = graph.inputs()[0];
    let shape = graph.value(x).shape().to_vec();
    let cast = graph.create_value(DataType::Float16, shape);
    graph.replace_all_uses(x, cast);
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![cast]);
    node.attributes
        .insert("to".into(), Attribute::Int(DataType::Float16 as i64));
    graph.insert_node(node);
    CudaSiluFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    CudaDropIdentityCast
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let silu = graph
        .nodes()
        .values()
        .find(|node| node.domain() == CUDA_DOMAIN)
        .unwrap();
    assert_eq!(silu.inputs(), [Some(cast)]);
    assert!(StandaloneCudaRewrite::matches(silu));
    graph.validate().unwrap();
}

#[test]
fn decomposed_silu_keeps_an_escaping_sigmoid_unfused() {
    for expose_output in [false, true] {
        let mut graph = decomposed_swiglu_glue_graph(DataType::Float16);
        let sigmoid = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "Sigmoid")
            .unwrap()
            .outputs()[0]
            .unwrap();
        if expose_output {
            graph.add_output(sigmoid);
        } else {
            let outer = graph.value(graph.outputs()[0]).producer().unwrap();
            let mut mul = graph.node(outer).clone();
            mul.set_inputs(vec![mul.inputs()[0], Some(sigmoid)]);
            graph.replace_node(outer, mul);
        }
        CudaSiluFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 3);
        assert!(!graph.opset_imports().contains_key(CUDA_DOMAIN));
        graph.validate().unwrap();
    }
}

#[test]
fn leaves_fp32_decomposed_swiglu_glue_separate() {
    let mut graph = decomposed_swiglu_glue_graph(DataType::Float32);
    CudaSiluFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // No fp32 decomposed-SiLU kernel: the Sigmoid must not lower to Silu.
    assert_eq!(graph.num_nodes(), 3);
    assert!(
        !graph.opset_imports().contains_key(CUDA_DOMAIN),
        "fp32 has no byte-exact decomposed SiLU kernel; must stay unfused"
    );
}

#[test]
fn fuses_fp16_reciprocal_of_sqrt() {
    let (mut graph, denom, _root) = rsqrt_glue_graph(DataType::Float16);
    CudaRsqrtFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // Sqrt removed; Reciprocal retagged and rewired to the pre-sqrt value.
    assert_eq!(graph.num_nodes(), 3, "Sqrt must be removed");
    assert!(
        graph.nodes().values().all(|n| n.op_type != "Sqrt"),
        "Sqrt node must be gone"
    );
    let recip = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "Reciprocal")
        .expect("Reciprocal must remain");
    assert!(
        recip.is_default_domain(),
        "node stays a standard Reciprocal"
    );
    assert!(recip.runtime_artifact::<OrtRsqrt>().is_some());
    // Reciprocal now reads the pre-Sqrt value ("denom"), not the Sqrt output.
    assert_eq!(recip.inputs()[0], Some(denom));
    assert!(graph.validate().is_ok());
}

#[test]
fn does_not_fuse_sqrt_with_extra_consumer() {
    // Sqrt output feeds both the Reciprocal *and* a second consumer, so the
    // Sqrt value escapes the pair and must not be removed.
    let (mut graph, _denom, root) = rsqrt_glue_graph(DataType::Float16);
    let sink = value(&mut graph, "sink", DataType::Float16, 5);
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(root)], vec![sink]));
    graph.add_output(sink);

    CudaRsqrtFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph.nodes().values().any(|n| n.op_type == "Sqrt"),
        "Sqrt with a second consumer must be preserved"
    );
    assert!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Reciprocal")
            .all(|n| n.runtime_artifact::<OrtRsqrt>().is_none()),
        "Reciprocal must not be retagged when Sqrt escapes"
    );
}

#[test]
fn fuses_l2_normalize_into_lpnormalization() {
    let (mut graph, _sq, _nrm) = l2_norm_glue_graph(DataType::BFloat16, 8);
    let x = value_id_by_name(&graph, "x");
    let output = value_id_by_name(&graph, "output");
    CudaL2NormalizeFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // ReduceSumSquare and Sqrt are gone; a single LpNormalization remains.
    assert_eq!(
        graph.num_nodes(),
        1,
        "only the fused LpNormalization remains"
    );
    assert!(
        graph
            .nodes()
            .values()
            .all(|n| n.op_type != "ReduceSumSquare" && n.op_type != "Sqrt"),
        "ReduceSumSquare and Sqrt must be removed"
    );
    let lp = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "LpNormalization")
        .expect("Div must be rewritten to LpNormalization");
    assert!(
        lp.is_default_domain(),
        "LpNormalization stays default domain"
    );
    assert_eq!(
        lp.version, None,
        "optimizer-created LpNormalization inherits the graph opset"
    );
    assert_eq!(
        lp.inputs(),
        vec![Some(x)],
        "reads the pre-norm activation x"
    );
    assert_eq!(
        lp.outputs(),
        vec![Some(output)],
        "keeps the Div output value"
    );
    assert_eq!(
        lp.attr("p").and_then(Attribute::as_int),
        Some(2),
        "L2 norm ⇒ p = 2"
    );
    assert_eq!(
        lp.attr("axis").and_then(Attribute::as_int),
        Some(-1),
        "axis carried over from the ReduceSumSquare axes"
    );
    let artifact = lp.runtime_artifact::<OrtL2>().unwrap();
    assert!(!artifact.square_rounded && artifact.epsilon.is_none());
    assert!(graph.validate().is_ok());
}

#[test]
fn rounding_chains_reload_without_source_or_checkpoint() {
    for (mut graph, op, square, eps) in [
        (rsqrt_glue_graph(DataType::Float16).0, RSQRT_OP, None, None),
        (
            l2_norm_glue_graph(DataType::BFloat16, 512).0,
            L2_OP,
            Some(0),
            None,
        ),
        (l2_square_glue_graph(256, None).0, L2_OP, Some(1), None),
        (
            l2_square_glue_graph(64, Some((0f32.to_le_bytes().to_vec(), true))).0,
            L2_OP,
            Some(1),
            Some(0.),
        ),
        (
            l2_square_glue_graph(128, Some((1e-6f32.to_le_bytes().to_vec(), false))).0,
            L2_OP,
            Some(1),
            Some(1e-6),
        ),
    ] {
        let target = CudaRewriteTarget::Standalone;
        CudaRsqrtFusion(target)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        CudaL2NormalizeFusion(target)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let graph = reload(graph);
        let n = graph
            .nodes()
            .values()
            .find(|n| n.domain() == CUDA_DOMAIN)
            .unwrap();
        assert_eq!(n.op_type, op);
        assert_eq!(n.attr("round_square").and_then(Attribute::as_int), square);
        assert_eq!(n.attr("epsilon").and_then(Attribute::as_float), eps);
        assert!(StandaloneCudaRewrite::selected(&graph, n));
        if op == L2_OP {
            let mut bad = n.clone();
            bad.attributes.insert("axis".into(), Attribute::Int(2));
            assert!(!StandaloneCudaRewrite::accepts(
                &bad,
                &[static_shape([1, 128])],
                &[DataType::Float32]
            ));
            if square == Some(1) {
                assert!(!StandaloneCudaRewrite::accepts(
                    n,
                    &[static_shape([1, 257])],
                    &[DataType::Float32]
                ));
            }
            bad.attributes
                .insert("epsilon".into(), Attribute::Float(f32::NAN));
            assert!(StandaloneCudaRewrite::validate(&bad).is_err());
        }
    }
}

#[test]
fn rounding_chains_preserve_portable_export_and_size_symbolic_rows() {
    for target in [CudaRewriteTarget::Standalone, CudaRewriteTarget::OrtPlugin] {
        for (mut graph, pass) in [
            (
                rsqrt_glue_graph(DataType::BFloat16).0,
                Box::new(CudaRsqrtFusion(target)) as Box<dyn OptimizationPass>,
            ),
            (
                l2_square_glue_graph(128, None).0,
                Box::new(CudaL2NormalizeFusion(target)),
            ),
        ] {
            let before = graph.num_nodes();
            pass.run(&mut graph, &PassContext::new().with_serializable_graph())
                .unwrap();
            assert_eq!(reload(graph.clone()).num_nodes(), before);
            let batch = graph.create_symbol(Some("batch".into()));
            let ids: Vec<_> = graph.values().keys().collect();
            for id in ids {
                let mut shape = graph.value(id).shape().to_vec();
                if shape.len() == 2 {
                    shape[0] = Dim::Symbolic(batch);
                    graph.value_mut(id).set_shape(shape);
                }
            }
            pass.run(&mut graph, &PassContext::new()).unwrap();
            assert!(graph.num_nodes() < before);
            if matches!(target, CudaRewriteTarget::Standalone) {
                let loaded = reload(graph);
                let call = loaded
                    .nodes()
                    .values()
                    .find(|n| n.domain() == CUDA_DOMAIN)
                    .unwrap();
                assert!(StandaloneCudaRewrite::needs_sizing(&loaded, call).unwrap());
            } else {
                assert!(graph.nodes().values().any(|n| n.has_runtime_artifact()));
            }
        }
    }
}

#[test]
fn rounding_chains_keep_overridable_literals_and_escaping_values() {
    for name in ["eps", "axes", "sum"] {
        let (mut graph, _) =
            l2_square_glue_graph(128, Some((1e-6f32.to_le_bytes().to_vec(), false)));
        let v = value_id_by_name(&graph, name);
        if name == "sum" {
            graph.add_output(v);
        } else {
            graph.add_input(v);
        }
        let before = graph.num_nodes();
        for target in [CudaRewriteTarget::Standalone, CudaRewriteTarget::OrtPlugin] {
            let mut g = graph.clone();
            CudaL2NormalizeFusion(target)
                .run(&mut g, &PassContext::new())
                .unwrap();
            assert_eq!(g.num_nodes(), before, "{name}");
            assert!(g.opset_import(CUDA_DOMAIN).is_none());
        }
    }
}

#[test]
fn fuses_mul_square_l2_normalize_with_and_without_epsilon() {
    let eps = 1.0e-6f32.to_le_bytes().to_vec();
    for epsilon in [None, Some((eps.clone(), false)), Some((eps.clone(), true))] {
        let with_eps = epsilon.is_some();
        let (mut graph, _) = l2_square_glue_graph(128, epsilon);
        let x = value_id_by_name(&graph, "x");
        CudaL2NormalizeFusion(CudaRewriteTarget::OrtPlugin)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(
            graph.num_nodes(),
            1,
            "only the fused LpNormalization remains"
        );
        let lp = graph.nodes().values().next().unwrap();
        assert_eq!(lp.op_type, "LpNormalization");
        assert_eq!(lp.inputs(), vec![Some(x)]);
        assert_eq!(lp.attr("axis").and_then(Attribute::as_int), Some(-1));
        let artifact = lp.runtime_artifact::<OrtL2>().unwrap();
        assert!(artifact.square_rounded);
        assert_eq!(artifact.epsilon, with_eps.then_some(1.0e-6));
        assert!(graph.validate().is_ok());
    }
}
