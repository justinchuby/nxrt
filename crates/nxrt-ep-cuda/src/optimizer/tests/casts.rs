use super::*;

#[test]
fn normalization_cast_fold_preserves_visible_ports_and_captures() {
    for (name, dtype, remaining) in [
        ("in0", DataType::Float32, 1),
        ("norm_out", DataType::Float32, 4),
        ("normalized", DataType::Float16, 0),
    ] {
        let (mut graph, ..) = cast_wrapped_skip_norm_graph(128);
        let captured = value_id_by_name(&graph, name);
        let cond = graph.create_named_value("cond", DataType::Bool, vec![]);
        graph.add_input(cond);
        let mut branch = Graph::new();
        branch.set_opset_import("", 17);
        let cap = value(&mut branch, name, dtype, 128);
        let result = value(&mut branch, "result", dtype, 128);
        branch.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(cap)],
            vec![result],
        ));
        branch.add_output(result);
        let out = value(&mut graph, "branch", dtype, 128);
        let id = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![out]));
        graph.set_subgraph(id, "then_branch", branch.clone());
        graph.set_subgraph(id, "else_branch", branch);
        graph.add_output(out);
        let outputs = graph.outputs().to_vec();
        CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.outputs(), outputs);
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Cast")
                .count(),
            remaining,
            "{name}"
        );
        assert!(graph.captured_inputs_by_node()[&id].contains(&captured));
        assert!(graph.value(captured).producer().is_some());
        let fresh = reload(graph);
        for (port, expected) in fresh
            .outputs()
            .iter()
            .zip(["normalized", "residual_out", "branch"])
        {
            assert_eq!(fresh.value(*port).name.as_deref(), Some(expected));
        }
        assert_eq!(fresh.value(value_id_by_name(&fresh, name)).dtype(), dtype);
    }
}

#[test]
fn normalization_cast_fold_coalesces_only_unexposed_duplicate_casts() {
    for visible in [false, true] {
        let (mut graph, ..) = cast_wrapped_skip_norm_graph(128);
        let norm = value_id_by_name(&graph, "norm_out");
        let extra = cast_node(&mut graph, "extra", norm, DataType::Float16, 128);
        let last = if visible {
            extra
        } else {
            let out = value(&mut graph, "last", DataType::Float16, 128);
            graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(extra)], vec![out]));
            out
        };
        graph.add_output(last);
        let outputs = graph.outputs().to_vec();
        CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.outputs(), outputs);
        if visible {
            assert_eq!(node_producing(&graph, extra).op_type, "Cast");
        } else {
            assert_eq!(node_producing(&graph, last).inputs(), [Some(outputs[0])]);
        }
        graph.validate().unwrap();
    }
}

#[test]
fn drops_casts_around_fp32_wrapped_skip_norm() {
    let hidden = 128;
    let (mut graph, residual, mm, gamma) = cast_wrapped_skip_norm_graph(hidden);

    CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // Every wrapping Cast is gone.
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Cast")
            .count(),
        0,
        "all cast wrappers must be removed"
    );

    // The norm now reads its fp16 activations directly and keeps fp32 gamma.
    let skip = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "SkipSimplifiedLayerNormalization")
        .expect("norm node retained");
    assert_eq!(
        skip.inputs(),
        vec![Some(residual), Some(mm), Some(gamma)],
        "activation inputs rewired to fp16 sources; gamma untouched"
    );
    // Its consumed float outputs are retyped to fp16, matching the inputs.
    for out in skip.output_values() {
        assert_eq!(graph.value(out).dtype(), DataType::Float16);
    }
    // The fp32 gamma weight is preserved (kernel upcasts it internally).
    assert_eq!(graph.value(gamma).dtype(), DataType::Float32);
    // Graph outputs are now the norm's fp16 outputs.
    assert_eq!(graph.outputs().len(), 2);
    for &out in graph.outputs() {
        assert_eq!(graph.value(out).dtype(), DataType::Float16);
    }
    assert!(graph.validate().is_ok());
}

#[test]
fn leaves_native_fp16_skip_norm_untouched() {
    // A norm already exported in fp16 (no cast wrappers, like Qwen2.5) must
    // be left byte-for-byte unchanged.
    let hidden = 128;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);
    let residual = value(&mut graph, "residual", DataType::Float16, hidden);
    let mm = value(&mut graph, "mm", DataType::Float16, hidden);
    graph.add_input(residual);
    graph.add_input(mm);
    let gamma = vec1d(&mut graph, "gamma", DataType::Float16, hidden);
    graph.set_initializer(
        gamma,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float16, vec![hidden], vec![0u8; hidden * 2]).into(),
        ),
    );
    let norm_out = value(&mut graph, "norm_out", DataType::Float16, hidden);
    let mut skip = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(residual), Some(mm), Some(gamma)],
        vec![norm_out],
    );
    skip.set_domain(MICROSOFT_DOMAIN);
    graph.insert_node(skip);
    graph.add_output(norm_out);

    let before = graph.nodes().len();
    CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(graph.nodes().len(), before, "no nodes added or removed");
    let skip = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "SkipSimplifiedLayerNormalization")
        .expect("norm retained");
    assert_eq!(skip.inputs(), vec![Some(residual), Some(mm), Some(gamma)]);
    assert_eq!(graph.value(norm_out).dtype(), DataType::Float16);
}

#[test]
fn norm_cast_fold_fires_through_full_cuda_pass_list() {
    // End-to-end through the registered CUDA passes: the cast-drop pass runs
    // and removes every wrapper, leaving the norm in fp16-native form.
    let (mut graph, ..) = cast_wrapped_skip_norm_graph(128);
    for pass in cuda_optimization_passes(None, CudaRewriteTarget::Standalone) {
        pass.run(&mut graph, &PassContext::new()).unwrap();
    }
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Cast")
            .count(),
        0,
        "cast wrappers must be gone after the full pass list"
    );
    assert!(graph.validate().is_ok());
}

#[test]
fn leaves_cast_wrapped_norm_with_fp32_consumer_intact() {
    // A cast-wrapped norm whose fp32 result also feeds a genuine fp32
    // consumer (not a `Cast(-> fp16)`) is a real fp32 boundary: retyping the
    // output to fp16 would silently change that consumer's input dtype, so
    // the pass must leave the whole norm — casts and all — as exported.
    let hidden = 128;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    let residual = value(&mut graph, "residual", DataType::Float16, hidden);
    let mm = value(&mut graph, "mm", DataType::Float16, hidden);
    graph.add_input(residual);
    graph.add_input(mm);
    let gamma = vec1d(&mut graph, "gamma", DataType::Float32, hidden);
    graph.set_initializer(
        gamma,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4]).into(),
        ),
    );

    let in0 = cast_node(&mut graph, "in0", residual, DataType::Float32, hidden);
    let in1 = cast_node(&mut graph, "in1", mm, DataType::Float32, hidden);
    let norm_out = value(&mut graph, "norm_out", DataType::Float32, hidden);
    let mut skip = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(in0), Some(in1), Some(gamma)],
        vec![norm_out],
    );
    skip.set_domain(MICROSOFT_DOMAIN);
    graph.insert_node(skip);

    // Consumer A: the usual `Cast(-> fp16)` back to the residual stream.
    let normalized = cast_node(
        &mut graph,
        "normalized",
        norm_out,
        DataType::Float16,
        hidden,
    );
    graph.add_output(normalized);
    // Consumer B: a genuine fp32 sink — the boundary that blocks folding.
    let fp32_kept = value(&mut graph, "fp32_kept", DataType::Float32, hidden);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(norm_out)],
        vec![fp32_kept],
    ));
    graph.add_output(fp32_kept);

    let casts_before = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "Cast")
        .count();
    CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // Nothing folded: both input casts survive, the norm still reads them,
    // and its output stays fp32 for the fp32 consumer.
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Cast")
            .count(),
        casts_before,
        "a fp32 boundary consumer must block the fold"
    );
    let skip = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "SkipSimplifiedLayerNormalization")
        .expect("norm retained");
    assert_eq!(skip.inputs(), vec![Some(in0), Some(in1), Some(gamma)]);
    assert_eq!(graph.value(norm_out).dtype(), DataType::Float32);
    assert!(graph.validate().is_ok());
}

#[test]
fn folds_norms_sharing_an_input_cast() {
    // Two norms consume the *same* fp16 -> fp32 input `Cast`. Folding the
    // first rewires it off the shared cast but must not delete that cast
    // while the second norm still consumes it; folding the second then
    // orphans and removes it. Both norms end up reading the pre-cast fp16
    // source and no `Cast` survives, with the graph structurally valid.
    let hidden = 128;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    let x = value(&mut graph, "x", DataType::Float16, hidden);
    let res_a = value(&mut graph, "res_a", DataType::Float16, hidden);
    let res_b = value(&mut graph, "res_b", DataType::Float16, hidden);
    graph.add_input(x);
    graph.add_input(res_a);
    graph.add_input(res_b);

    let gamma_a = vec1d(&mut graph, "gamma_a", DataType::Float32, hidden);
    let gamma_b = vec1d(&mut graph, "gamma_b", DataType::Float32, hidden);
    for g in [gamma_a, gamma_b] {
        graph.set_initializer(
            g,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4]).into(),
            ),
        );
    }

    // The single shared input cast, consumed by both norms' input slot 0.
    let shared = cast_node(&mut graph, "shared", x, DataType::Float32, hidden);
    let skip_a_in = cast_node(&mut graph, "skip_a_in", res_a, DataType::Float32, hidden);
    let skip_b_in = cast_node(&mut graph, "skip_b_in", res_b, DataType::Float32, hidden);

    let norm_a = value(&mut graph, "norm_a", DataType::Float32, hidden);
    let mut skip_a = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(shared), Some(skip_a_in), Some(gamma_a)],
        vec![norm_a],
    );
    skip_a.set_domain(MICROSOFT_DOMAIN);
    graph.insert_node(skip_a);

    let norm_b = value(&mut graph, "norm_b", DataType::Float32, hidden);
    let mut skip_b = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(shared), Some(skip_b_in), Some(gamma_b)],
        vec![norm_b],
    );
    skip_b.set_domain(MICROSOFT_DOMAIN);
    graph.insert_node(skip_b);

    let out_a = cast_node(&mut graph, "out_a", norm_a, DataType::Float16, hidden);
    let out_b = cast_node(&mut graph, "out_b", norm_b, DataType::Float16, hidden);
    graph.add_output(out_a);
    graph.add_output(out_b);

    CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // Both norms fold: every Cast (shared input, per-norm inputs, outputs)
    // is gone and each norm now reads the pre-cast fp16 sources directly.
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Cast")
            .count(),
        0,
        "the shared input cast and all wrappers must be removed once unused"
    );
    let norms: Vec<_> = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "SkipSimplifiedLayerNormalization")
        .collect();
    assert_eq!(norms.len(), 2, "both norms retained");
    for norm in norms {
        assert_eq!(
            norm.inputs()[0],
            Some(x),
            "both norms read the shared pre-cast fp16 source"
        );
    }
    assert_eq!(graph.outputs(), [out_a, out_b]);
    for id in [out_a, out_b] {
        assert_eq!(graph.value(id).dtype(), DataType::Float16);
        assert_eq!(
            node_producing(&graph, id).op_type,
            "SkipSimplifiedLayerNormalization"
        );
    }
    assert!(graph.validate().is_ok());
}

#[test]
fn narrow_rms_preserves_portable_and_incompatible_graphs() {
    let pass = CudaDropNormalizationCasts(CudaRewriteTarget::Standalone);
    let (source, _, scale) = cast_wrapped_rms_norm_graph_bf16(128);
    let mut portable = source.clone();
    pass.run(&mut portable, &PassContext::new().with_serializable_graph())
        .unwrap();
    assert!(portable.opset_import(CUDA_DOMAIN).is_none());
    let mut conflict = source.clone();
    conflict.set_opset_import(CUDA_DOMAIN, 2);
    let mut wrong_scale = source.clone();
    wrong_scale
        .value_mut(scale)
        .set_shape(static_shape([2, 64]));
    pass.run(&mut conflict, &PassContext::new()).unwrap();
    pass.run(&mut wrong_scale, &PassContext::new()).unwrap();
    for graph in [portable, conflict, wrong_scale] {
        assert_eq!(graph.num_nodes(), source.num_nodes());
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.op_type == "RMSNormalization")
        );
    }
}

#[test]
fn narrow_rms_round_trip_keeps_residual_fusion() {
    let mut env = EnvVarGuard::acquire();
    env.set(SKIP_RMSNORM_FUSION_ENABLE_ENV, "1");
    let mut graph = bf16_skip_seam_graph(128, DataType::Float32);
    let id = graph
        .nodes()
        .iter()
        .find(|(_, n)| n.op_type == "SimplifiedLayerNormalization")
        .unwrap()
        .0;
    graph.node_mut(id).set_domain(CUDA_DOMAIN);
    graph.ensure_opset_import(CUDA_DOMAIN, 1);
    let mut graph = reload(graph);
    CudaSkipRmsNormFusion(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .any(|n| n.op_type == "SkipSimplifiedLayerNormalization"
                && StandaloneCudaRewrite::selected(&graph, n))
    );
}

#[test]
fn drops_casts_around_fp32_wrapped_bf16_rms_norm() {
    let hidden = 128;
    let (mut graph, x_bf16, scale) = cast_wrapped_rms_norm_graph_bf16(hidden);

    CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // Every wrapping Cast is gone.
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Cast")
            .count(),
        0,
        "all bf16 cast wrappers must be removed"
    );

    // The narrowed `RMSNormalization` is rewritten to the identical-arithmetic
    // `SimplifiedLayerNormalization` (whose output follows `X`, not the scale),
    // so re-running shape inference keeps the bf16 output instead of clobbering
    // it back to the f32 scale dtype.
    assert!(
        graph
            .nodes()
            .values()
            .all(|n| n.op_type != "RMSNormalization"),
        "narrowed RMSNormalization must be converted to SimplifiedLayerNormalization"
    );
    let rms = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "SimplifiedLayerNormalization")
        .expect("converted norm node retained");
    assert!(is_narrow_rms(&graph, rms));
    let loaded = reload(graph.clone());
    let call = loaded.nodes().values().next().unwrap();
    assert!(is_narrow_rms(&loaded, call));
    let mut invalid = call.clone();
    invalid
        .attributes
        .insert("epsilon".into(), Attribute::Float(f32::NAN));
    assert!(StandaloneCudaRewrite::validate(&invalid).is_err());
    assert_eq!(
        rms.inputs(),
        vec![Some(x_bf16), Some(scale)],
        "activation input rewired to bf16 source; scale untouched"
    );
    // Its consumed float output is retyped to bf16, matching the input.
    assert_eq!(
        graph.value(rms.outputs()[0].unwrap()).dtype(),
        DataType::BFloat16
    );
    // The fp32 scale weight is preserved (kernel upcasts activation, applies
    // fp32 scale).
    assert_eq!(graph.value(scale).dtype(), DataType::Float32);
    // Graph output is now the norm's bf16 output.
    assert_eq!(graph.outputs().len(), 1);
    assert_eq!(graph.value(graph.outputs()[0]).dtype(), DataType::BFloat16);
    assert!(graph.validate().is_ok());

    // Re-running shape inference (as the session does after optimization) must
    // preserve the bf16 output — the whole point of the op conversion.
    let registry = nxrt_shape_inference::InferenceRegistry::default_registry();
    let opsets = graph.opset_imports().clone();
    registry
        .infer_graph(
            &mut graph,
            &opsets,
            nxrt_shape_inference::MergePolicy::Permissive,
        )
        .unwrap();
    let rms_out = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "SimplifiedLayerNormalization")
        .expect("converted norm retained after inference")
        .outputs()[0]
        .unwrap();
    assert_eq!(
        graph.value(rms_out).dtype(),
        DataType::BFloat16,
        "re-inference must keep the narrow (bf16) output, not the f32 scale dtype"
    );
}

#[test]
fn preserves_casts_around_alternate_stash_rms_norm() {
    let hidden = 128;
    let (mut graph, _, _) = cast_wrapped_rms_norm_graph_bf16(hidden);
    let mut rms = graph
        .nodes_mut()
        .find(|node| node.op_type == "RMSNormalization")
        .expect("RMSNormalization node exists");
    rms.attributes_mut()
        .insert("stash_type".into(), Attribute::Int(16));

    CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Cast")
            .count(),
        2,
        "removing casts would change BFLOAT16 stage-one arithmetic"
    );
    assert!(
        graph
            .nodes()
            .values()
            .any(|node| node.op_type == "RMSNormalization"),
        "alternate-stash RMSNormalization must not be rewritten to the default-stash synonym"
    );
}

#[test]
fn leaves_native_bf16_rms_norm_untouched() {
    // A bf16 `RMSNormalization` already exported without cast wrappers must
    // be left byte-for-byte unchanged.
    let hidden = 128;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = value(&mut graph, "x", DataType::BFloat16, hidden);
    graph.add_input(x);
    let scale = vec1d(&mut graph, "scale", DataType::BFloat16, hidden);
    graph.set_initializer(
        scale,
        WeightRef::Inline(
            TensorData::from_raw(DataType::BFloat16, vec![hidden], vec![0u8; hidden * 2]).into(),
        ),
    );
    let norm_out = value(&mut graph, "norm_out", DataType::BFloat16, hidden);
    let mut rms = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![norm_out],
    );
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(1e-6));
    graph.insert_node(rms);
    graph.add_output(norm_out);

    let before = graph.nodes().len();
    CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(graph.nodes().len(), before, "no nodes added or removed");
    let rms = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "RMSNormalization")
        .expect("norm retained");
    assert_eq!(rms.inputs(), vec![Some(x), Some(scale)]);
    assert_eq!(graph.value(norm_out).dtype(), DataType::BFloat16);
}

#[test]
fn leaves_mixed_narrow_dtype_norm_untouched() {
    // A norm whose two activation inputs are cast from *different* narrow
    // dtypes (one fp16, one bf16) is malformed for a single-dtype fold and
    // must be left exactly as exported.
    let hidden = 128;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    let a = value(&mut graph, "a", DataType::Float16, hidden);
    let b = value(&mut graph, "b", DataType::BFloat16, hidden);
    graph.add_input(a);
    graph.add_input(b);
    let gamma = vec1d(&mut graph, "gamma", DataType::Float32, hidden);
    graph.set_initializer(
        gamma,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4]).into(),
        ),
    );

    let in0 = cast_node(&mut graph, "in0", a, DataType::Float32, hidden);
    let in1 = cast_node(&mut graph, "in1", b, DataType::Float32, hidden);
    let norm_out = value(&mut graph, "norm_out", DataType::Float32, hidden);
    let mut skip = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(in0), Some(in1), Some(gamma)],
        vec![norm_out],
    );
    skip.set_domain(MICROSOFT_DOMAIN);
    graph.insert_node(skip);
    let normalized = cast_node(
        &mut graph,
        "normalized",
        norm_out,
        DataType::Float16,
        hidden,
    );
    graph.add_output(normalized);

    let casts_before = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "Cast")
        .count();
    CudaDropNormalizationCasts(CudaRewriteTarget::Standalone)
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Cast")
            .count(),
        casts_before,
        "a mixed fp16/bf16 activation norm must not be folded"
    );
    assert_eq!(graph.value(norm_out).dtype(), DataType::Float32);
    assert!(graph.validate().is_ok());
}
