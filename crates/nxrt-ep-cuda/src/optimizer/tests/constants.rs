use super::*;

#[test]
fn lowers_differing_shape_longrope_if_to_padded_where() {
    // then (predicate-true / long) = [4,2], else (false / short) = [2,2],
    // threshold = 2 == short leading dim.
    let (mut graph, cos, sin) = longrope_if_graph(vec![4, 2], vec![2, 2], 2, true);
    CudaOnDeviceConstantSelect
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert!(
        graph.nodes().values().all(|n| n.op_type != "If"),
        "the host If must be gone"
    );
    assert!(graph.subgraphs().is_empty(), "If subgraphs must be removed");
    let wheres = where_nodes(&graph);
    assert_eq!(wheres.len(), 2, "one Where per If output");

    // Both cache outputs now have the long shape and are Where-produced.
    assert_eq!(graph.value(cos).shape(), static_shape([4, 2]));
    assert_eq!(graph.value(sin).shape(), static_shape([4, 2]));

    for &w in &wheres {
        let node = graph.node(w);
        // cond wired to input 0; x/y are constant initializers.
        let x = node.inputs()[1].unwrap();
        let y = node.inputs()[2].unwrap();
        let x_bytes = match graph.initializers().get(&x).unwrap() {
            WeightRef::Inline(t) => &t.data,
            _ => panic!("x must be inline"),
        };
        let y_bytes = match graph.initializers().get(&y).unwrap() {
            WeightRef::Inline(t) => &t.data,
            _ => panic!("y must be inline"),
        };
        let (then_sentinel, else_sentinel) = match node.outputs()[0] {
            Some(output) if output == cos => (THEN_COS_SENTINEL, ELSE_COS_SENTINEL),
            Some(output) if output == sin => (THEN_SIN_SENTINEL, ELSE_SIN_SENTINEL),
            output => panic!("unexpected Where output {output:?}"),
        };
        assert_eq!(
            x_bytes.len(),
            4 * 2 * 2,
            "then const is the full long table"
        );
        assert_eq!(
            y_bytes.len(),
            4 * 2 * 2,
            "else const padded to the long shape"
        );
        assert_eq!(
            x_bytes.as_slice(),
            fp16_bytes(4, 2, then_sentinel).as_slice(),
            "x must carry the predicate-true branch values"
        );
        // First 2 rows preserved from the short table; the appended 2 rows are
        // zeros (provably never indexed when the predicate is false).
        assert_eq!(
            &y_bytes[..2 * 2 * 2],
            fp16_bytes(2, 2, else_sentinel),
            "y must carry the predicate-false branch values"
        );
        assert!(
            y_bytes[2 * 2 * 2..].iter().all(|&b| b == 0),
            "appended rows are zero padding"
        );
    }
    assert!(graph.validate().is_ok());
}

#[test]
fn lowers_equal_shape_if_without_threshold() {
    // Equal-shaped branches: no Greater / threshold tie required.
    let (mut graph, _cos, _sin) = longrope_if_graph(vec![3, 2], vec![3, 2], 0, false);
    CudaOnDeviceConstantSelect
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(graph.nodes().values().all(|n| n.op_type != "If"));
    let wheres = where_nodes(&graph);
    assert_eq!(wheres.len(), 2);
    for &w in &wheres {
        let node = graph.node(w);
        let y = node.inputs()[2].unwrap();
        let y_bytes = match graph.initializers().get(&y).unwrap() {
            WeightRef::Inline(t) => &t.data,
            _ => panic!(),
        };
        assert_eq!(y_bytes.len(), 3 * 2 * 2, "no padding for equal shapes");
    }
    assert!(graph.validate().is_ok());
}

#[test]
fn skips_if_with_non_constant_branch() {
    let (mut graph, _cos, _sin) = longrope_if_graph(vec![4, 2], vec![2, 2], 2, true);
    // Corrupt the then branch: replace one Constant with an Add so the branch
    // is no longer a pure constant selection.
    let key = (
        graph
            .nodes()
            .iter()
            .find_map(|(id, n)| (n.op_type == "If").then_some(id))
            .unwrap(),
        "then_branch".into(),
    );
    let branch = graph.subgraph_mut(key.0, &key.1).unwrap();
    let victim = branch
        .nodes()
        .iter()
        .find_map(|(id, n)| (n.op_type == "Constant").then_some(id))
        .unwrap();
    branch.node_mut(victim).set_op_type("Add");

    CudaOnDeviceConstantSelect
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph.nodes().values().any(|n| n.op_type == "If"),
        "a non-constant branch must not be rewritten"
    );
    assert!(where_nodes(&graph).is_empty());
}

#[test]
fn skips_padded_if_when_threshold_mismatches_short_table() {
    // else leading dim (2) != threshold (3): padded rows are not provably
    // unread, so the rewrite must not fire.
    let (mut graph, _cos, _sin) = longrope_if_graph(vec![4, 2], vec![2, 2], 3, true);
    CudaOnDeviceConstantSelect
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(graph.nodes().values().any(|n| n.op_type == "If"));
    assert!(where_nodes(&graph).is_empty());
}

#[test]
fn skips_padded_if_without_greater_predicate() {
    // Differing shapes but the predicate is a plain bool input (no threshold
    // tie available): must not rewrite.
    let (mut graph, _cos, _sin) = longrope_if_graph(vec![4, 2], vec![2, 2], 2, false);
    CudaOnDeviceConstantSelect
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(graph.nodes().values().any(|n| n.op_type == "If"));
    assert!(where_nodes(&graph).is_empty());
}

#[test]
fn skips_if_when_true_branch_is_smaller() {
    // then (predicate-true) smaller than else: selecting the padded true
    // branch on a long sequence could read appended rows — must not rewrite.
    let (mut graph, _cos, _sin) = longrope_if_graph(vec![2, 2], vec![4, 2], 2, true);
    CudaOnDeviceConstantSelect
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(graph.nodes().values().any(|n| n.op_type == "If"));
    assert!(where_nodes(&graph).is_empty());
}

#[test]
fn fuses_qkv_projections_into_one_matmul_and_split() {
    let mut g = qkv_graph(64, 8, 4, 4, true);
    let (q_out, k_out, v_out) = (g.q_out, g.k_out, g.v_out);
    CudaQkvProjectionFusion
        .fuse_all(&mut g.graph, &PassContext::new())
        .unwrap();

    let matmuls: Vec<_> = g
        .graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "MatMulNBits")
        .collect();
    assert_eq!(matmuls.len(), 1, "three projections collapse to one GEMV");
    let fused = matmuls[0];
    assert_eq!(fused.attr("N").and_then(Attribute::as_int), Some(16));
    assert_eq!(fused.attr("K").and_then(Attribute::as_int), Some(64));
    assert_eq!(
        fused.input_values().count(),
        4,
        "activation+weight+scales+zp"
    );

    let splits: Vec<_> = g
        .graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "Split")
        .collect();
    assert_eq!(splits.len(), 1);
    let split = splits[0];
    assert_eq!(
        split.attr("split").and_then(Attribute::as_ints),
        Some([8i64, 4, 4].as_slice())
    );
    assert_eq!(split.attr("axis").and_then(Attribute::as_int), Some(1));
    // Split re-attaches the original consumer edges.
    assert_eq!(split.outputs(), vec![Some(q_out), Some(k_out), Some(v_out)]);

    // Fused weight bytes are the byte concatenation of Q||K||V weights.
    let fused_weight = fused.inputs()[1].unwrap();
    let bytes = inline_bytes(&g.graph, fused_weight);
    let n_blocks = 2usize;
    let blob = 16usize;
    assert_eq!(bytes.len(), 16 * n_blocks * blob);
    assert!(bytes[..8 * n_blocks * blob].iter().all(|&b| b == 0x11));
    assert!(
        bytes[8 * n_blocks * blob..12 * n_blocks * blob]
            .iter()
            .all(|&b| b == 0x22)
    );
    assert!(bytes[12 * n_blocks * blob..].iter().all(|&b| b == 0x33));

    // The original per-projection weight initializers are retired.
    for old in [g.q_weight, g.k_weight, g.v_weight] {
        assert!(!g.graph.initializers().contains_key(&old));
    }

    g.graph.validate().unwrap();
}

#[test]
fn fuses_symmetric_qkv_without_zero_points() {
    let mut g = qkv_graph(32, 6, 2, 2, false);
    CudaQkvProjectionFusion
        .fuse_all(&mut g.graph, &PassContext::new())
        .unwrap();
    let fused = g
        .graph
        .nodes()
        .values()
        .find(|n| n.op_type == "MatMulNBits")
        .unwrap();
    assert_eq!(fused.attr("N").and_then(Attribute::as_int), Some(10));
    assert_eq!(fused.input_values().count(), 3, "no zero-point slot");
    g.graph.validate().unwrap();
}

#[test]
fn does_not_fuse_when_activations_differ() {
    let mut g = qkv_graph(64, 8, 4, 4, true);
    // Repoint K's projection at a different activation.
    let other = g.graph.create_named_value(
        "other",
        DataType::BFloat16,
        vec![Dim::Static(1), Dim::Static(64)],
    );
    g.graph.add_input(other);
    let k_mm = g.graph.value(g.k_out).producer().unwrap();
    g.graph.replace_input(k_mm, 0, Some(other));

    CudaQkvProjectionFusion
        .fuse_all(&mut g.graph, &PassContext::new())
        .unwrap();
    let matmuls = g
        .graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "MatMulNBits")
        .count();
    assert_eq!(matmuls, 3, "mismatched activation leaves projections split");
}

#[test]
fn qkv_fusion_is_opt_in_and_disabled_by_default() {
    // The pass must not fire unless the opt-in env flag is set, so the
    // default release binary keeps the three separate GEMVs (no regression).
    // Holds the env lock for the whole body and toggles the flag through the
    // guard, which restores the prior value on drop.
    let mut env = EnvVarGuard::acquire();
    let mut g = qkv_graph(64, 8, 4, 4, true);
    env.unset(QKV_FUSION_ENABLE_ENV);
    CudaQkvProjectionFusion
        .run(&mut g.graph, &PassContext::new())
        .unwrap();
    let unfused = g
        .graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "MatMulNBits")
        .count();
    assert_eq!(
        unfused, 3,
        "default (flag unset) leaves projections unfused"
    );

    // With the flag set, `run` performs the fusion.
    env.set(QKV_FUSION_ENABLE_ENV, "1");
    let result = CudaQkvProjectionFusion.run(&mut g.graph, &PassContext::new());
    result.unwrap();
    let fused = g
        .graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "MatMulNBits")
        .count();
    assert_eq!(fused, 1, "opt-in flag enables the fusion");
}

/// `x -> Cast(f32->f32) -> y -> Relu -> out`: the identity cast is removed
/// and `Relu` is rewired directly onto `x`, leaving a byte-identical graph.
#[test]
fn drops_identity_cast_and_rewires_consumer() {
    // Default-reader of the identity-cast disable flag; serialise against the
    // opt-out test that sets it.
    let _env = EnvVarGuard::without_var(IDENTITY_CAST_FOLD_DISABLE_ENV);
    let mut g = identity_cast_graph();
    let x = g.inputs()[0];
    assert_eq!(
        g.nodes().values().filter(|n| n.op_type == "Cast").count(),
        1
    );
    CudaDropIdentityCast
        .run(&mut g, &PassContext::new())
        .unwrap();

    assert_eq!(
        g.nodes().values().filter(|n| n.op_type == "Cast").count(),
        0,
        "identity cast removed"
    );
    let relu = g.nodes().values().find(|n| n.op_type == "Relu").unwrap();
    assert!(
        relu.input_values().any(|v| v == x),
        "consumer rewired onto the pre-cast value"
    );
    assert!(g.validate().is_ok());
}

/// A genuine dtype change (`f32 -> f16`) is a real conversion, not an
/// identity, so the pass must leave it untouched.
#[test]
fn keeps_narrowing_cast() {
    // Default-reader of the identity-cast disable flag; serialise against the
    // opt-out test that sets it.
    let _env = EnvVarGuard::without_var(IDENTITY_CAST_FOLD_DISABLE_ENV);
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let x = value(&mut g, "x", DataType::Float32, 4);
    g.add_input(x);
    let y = cast_node(&mut g, "y", x, DataType::Float16, 4);
    g.add_output(y);

    CudaDropIdentityCast
        .run(&mut g, &PassContext::new())
        .unwrap();
    assert_eq!(
        g.nodes().values().filter(|n| n.op_type == "Cast").count(),
        1,
        "narrowing cast preserved"
    );
}

/// An identity cast that feeds a graph output slot is preserved so the
/// runtime's output binding (by value id) is never disturbed.
#[test]
fn keeps_identity_cast_feeding_graph_output() {
    // Default-reader of the identity-cast disable flag; serialise against the
    // opt-out test that sets it.
    let _env = EnvVarGuard::without_var(IDENTITY_CAST_FOLD_DISABLE_ENV);
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let x = value(&mut g, "x", DataType::Float32, 4);
    g.add_input(x);
    let y = cast_node(&mut g, "y", x, DataType::Float32, 4);
    g.add_output(y);

    CudaDropIdentityCast
        .run(&mut g, &PassContext::new())
        .unwrap();
    assert_eq!(
        g.nodes().values().filter(|n| n.op_type == "Cast").count(),
        1,
        "graph-output cast preserved"
    );
}

/// The opt-out env restores the exported identity casts for A/B / rollback.
#[test]
fn opt_out_env_preserves_identity_cast() {
    let _env = EnvVarGuard::with_var(IDENTITY_CAST_FOLD_DISABLE_ENV, "1");
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let x = value(&mut g, "x", DataType::Float32, 4);
    g.add_input(x);
    let y = cast_node(&mut g, "y", x, DataType::Float32, 4);
    let out = value(&mut g, "out", DataType::Float32, 4);
    g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![out]));
    g.add_output(out);

    let result = CudaDropIdentityCast.run(&mut g, &PassContext::new());
    result.unwrap();
    assert_eq!(
        g.nodes().values().filter(|n| n.op_type == "Cast").count(),
        1,
        "opt-out preserves the identity cast"
    );
}
