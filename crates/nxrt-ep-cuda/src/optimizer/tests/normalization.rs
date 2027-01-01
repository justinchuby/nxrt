use super::*;

#[test]
fn mul_square_l2_normalize_is_left_unfused_when_not_provably_faithful() {
    // An escaping sum, a non-scalar epsilon, and a reduced axis longer than
    // the 256-lane tree (whose unfused f32 route may use cuDNN).
    let eps = 1.0e-6f32.to_le_bytes().to_vec();
    let (mut escaping, sum) = l2_square_glue_graph(128, Some((eps.clone(), false)));
    let sink = value(&mut escaping, "sink", DataType::Float32, 1);
    escaping.insert_node(Node::new(NodeId(0), "Neg", vec![Some(sum)], vec![sink]));
    escaping.add_output(sink);
    let pair: Vec<u8> = [1.0e-6f32, 2.0e-6]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (non_scalar, _) = l2_square_glue_graph(128, Some((pair, false)));
    let (long_axis, _) = l2_square_glue_graph(512, Some((eps.clone(), false)));
    // A one-element epsilon of rank 3 would broadcast the rank-2 output.
    let (mut high_rank, _) = l2_square_glue_graph(128, Some((eps.clone(), false)));
    let eps_value = value_id_by_name(&high_rank, "eps");
    high_rank.set_initializer(
        eps_value,
        WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![1, 1, 1], eps).into()),
    );
    // Omitted axes with noop_with_empty_axes=1 make ReduceSum an identity.
    let (mut identity, _) = l2_square_glue_graph(128, None);
    let reduce_id = identity
        .nodes()
        .iter()
        .find(|(_, n)| n.op_type == "ReduceSum")
        .map(|(id, _)| id)
        .unwrap();
    let mut reduce = identity.node(reduce_id).clone();
    reduce.set_inputs(vec![reduce.inputs()[0]]);
    reduce
        .attributes
        .insert("noop_with_empty_axes".into(), Attribute::Int(1));
    identity.replace_node(reduce_id, reduce);
    for (label, mut graph) in [
        ("escaping sum", escaping),
        ("non-scalar epsilon", non_scalar),
        ("axis > 256", long_axis),
        ("higher-rank epsilon", high_rank),
        ("identity reduce", identity),
    ] {
        let before = graph.num_nodes();
        CudaL2NormalizeFusion(CudaRewriteTarget::OrtPlugin)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), before, "{label} must stay unfused");
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.op_type != "LpNormalization"),
            "{label} must stay unfused"
        );
    }
}

#[test]
fn l2_normalize_derives_axis_from_shapes_without_axes_attr() {
    // No `axes` attribute or input: the pass must derive the single reduced
    // axis from the input/output static shapes (the dim reduced to 1).
    let (mut graph, _sq, _nrm) = l2_norm_glue_graph(DataType::BFloat16, 8);
    let rss_id = graph
        .nodes()
        .iter()
        .find(|(_, n)| n.op_type == "ReduceSumSquare")
        .map(|(id, _)| id)
        .unwrap();
    // Strip the axes attribute, forcing the shape-difference fallback.
    let mut rss = graph.node(rss_id).clone();
    rss.attributes.remove("axes");
    graph.replace_node(rss_id, rss);

    CudaL2NormalizeFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let lp = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "LpNormalization")
        .expect("shape-derived axis must still fuse");
    assert_eq!(
        lp.attr("axis").and_then(Attribute::as_int),
        Some(1),
        "reduced axis (dim 1 → 1) derived from shapes"
    );
}

#[test]
fn does_not_fuse_l2_when_norm_escapes() {
    // The Sqrt output (‖x‖₂) also feeds a second consumer, so it escapes the
    // L2-normalize shape and the chain must be left intact.
    let (mut graph, _sq, nrm) = l2_norm_glue_graph(DataType::BFloat16, 8);
    let sink = value(&mut graph, "sink", DataType::BFloat16, 1);
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(nrm)], vec![sink]));
    graph.add_output(sink);

    CudaL2NormalizeFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .any(|n| n.op_type == "ReduceSumSquare")
            && graph.nodes().values().any(|n| n.op_type == "Sqrt")
            && graph.nodes().values().any(|n| n.op_type == "Div"),
        "an escaping norm must leave the ReduceSumSquare/Sqrt/Div chain intact"
    );
    assert!(
        graph
            .nodes()
            .values()
            .all(|n| n.op_type != "LpNormalization"),
        "no fusion when the norm escapes"
    );
}

#[test]
fn does_not_fuse_l2_with_mismatched_div_numerator() {
    // Div's numerator differs from the ReduceSumSquare input: this is a plain
    // division, not an L2 normalize, and must not be rewritten.
    let (mut graph, _sq, _nrm) = l2_norm_glue_graph(DataType::BFloat16, 8);
    let other = value(&mut graph, "other", DataType::BFloat16, 8);
    graph.add_input(other);
    let div_id = graph
        .nodes()
        .iter()
        .find(|(_, n)| n.op_type == "Div")
        .map(|(id, _)| id)
        .unwrap();
    let mut div = graph.node(div_id).clone();
    div.set_input(0, Some(other)); // divide a *different* tensor by ‖x‖₂
    graph.replace_node(div_id, div);

    CudaL2NormalizeFusion(CudaRewriteTarget::OrtPlugin)
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .all(|n| n.op_type != "LpNormalization"),
        "Div numerator ≠ ReduceSumSquare input ⇒ not an L2 normalize"
    );
}

#[test]
fn folds_constant_transpose_into_initializer() {
    let (mut graph, transposed) = const_transpose_graph(3, 4, Some(vec![1, 0]));
    assert!(graph.value(transposed).producer().is_some());

    CudaFoldConstantTranspose
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "Transpose")
    );
    let value = graph.value(transposed);
    assert!(value.producer().is_none());
    assert_eq!(static_shape_of(&graph, transposed), vec![4, 3]);
    let WeightRef::Inline(tensor) = graph.initializers().get(&transposed).unwrap() else {
        panic!("expected inline initializer");
    };
    assert_eq!(tensor.dims, vec![4, 3]);
    // Original element (r, c) held r*4 + c; after transpose the [4, 3] tensor
    // at flat index c*3 + r must equal r*4 + c.
    for r in 0..3usize {
        for c in 0..4usize {
            assert_eq!(f16_at(&tensor.data, c * 3 + r), (r * 4 + c) as f32);
        }
    }
    assert!(graph.validate().is_ok());
}

#[test]
fn folds_constant_transpose_default_perm() {
    // No perm attribute → ONNX default (reverse axes), i.e. [1, 0] for 2-D.
    let (mut graph, transposed) = const_transpose_graph(2, 5, None);
    CudaFoldConstantTranspose
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "Transpose")
    );
    assert_eq!(static_shape_of(&graph, transposed), vec![5, 2]);
}

#[test]
fn folds_constant_cast_bf16_to_f32_byte_identical() {
    // Asserts the fold fires by default; serialise against the disable-env test.
    let _env = EnvVarGuard::without_var(CONST_CAST_FOLD_DISABLE_ENV);
    // bf16 → f32 widening is exact. Element i holds bf16(i * 1.5).
    let n = 6usize;
    let mut bytes = Vec::with_capacity(n * 2);
    let mut expected = Vec::with_capacity(n);
    for i in 0..n {
        let v = half::bf16::from_f32(i as f32 * 1.5);
        bytes.extend_from_slice(&v.to_le_bytes());
        expected.push(v.to_f32());
    }
    let (mut graph, cast_out) = const_cast_graph(n, DataType::BFloat16, bytes, DataType::Float32);
    assert!(graph.value(cast_out).producer().is_some());

    CudaFoldConstantCast
        .run(&mut graph, &PassContext::new())
        .unwrap();

    // Cast node gone; the value is now a producer-less f32 initializer.
    assert!(graph.nodes().values().all(|node| node.op_type != "Cast"));
    assert!(graph.value(cast_out).producer().is_none());
    assert_eq!(graph.value(cast_out).dtype(), DataType::Float32);
    let WeightRef::Inline(tensor) = graph.initializers().get(&cast_out).unwrap() else {
        panic!("expected inline initializer");
    };
    assert_eq!(tensor.dims, vec![n]);
    for (i, want) in expected.iter().enumerate() {
        let got = f32::from_le_bytes([
            tensor.data[i * 4],
            tensor.data[i * 4 + 1],
            tensor.data[i * 4 + 2],
            tensor.data[i * 4 + 3],
        ]);
        assert_eq!(got, *want, "element {i}");
    }
    assert!(graph.validate().is_ok());
}

#[test]
fn folds_constant_cast_f32_to_bf16_round_to_nearest_even() {
    // Asserts the fold fires by default; serialise against the disable-env test.
    let _env = EnvVarGuard::without_var(CONST_CAST_FOLD_DISABLE_ENV);
    // f32 → bf16 narrowing must match the kernel's round-to-nearest-even
    // (`half::bf16::from_f32`).
    let values = [0.0f32, 1.0, 1.5, -2.75, std::f32::consts::PI, 65_504.0];
    let mut bytes = Vec::new();
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let (mut graph, cast_out) =
        const_cast_graph(values.len(), DataType::Float32, bytes, DataType::BFloat16);

    CudaFoldConstantCast
        .run(&mut graph, &PassContext::new())
        .unwrap();

    let WeightRef::Inline(tensor) = graph.initializers().get(&cast_out).unwrap() else {
        panic!("expected inline initializer");
    };
    for (i, v) in values.iter().enumerate() {
        let got = half::bf16::from_le_bytes([tensor.data[i * 2], tensor.data[i * 2 + 1]]);
        assert_eq!(got, half::bf16::from_f32(*v), "element {i}");
    }
    assert!(graph.validate().is_ok());
}

#[test]
fn leaves_cast_of_non_constant() {
    let _env = EnvVarGuard::without_var(CONST_CAST_FOLD_DISABLE_ENV);
    // A Cast whose input is a graph input (not an initializer) is left alone.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::BFloat16, vec![Dim::Static(4)]);
    graph.add_input(x);
    let cast_out = graph.create_named_value("cast_out", DataType::Float32, vec![Dim::Static(4)]);
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![cast_out]);
    node.attributes.insert(
        "to".into(),
        Attribute::Int(DataType::Float32.to_onnx() as i64),
    );
    graph.insert_node(node);
    graph.add_output(cast_out);

    CudaFoldConstantCast
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Cast")
            .count(),
        1
    );
}

#[test]
fn leaves_sub_byte_constant_cast() {
    let _env = EnvVarGuard::without_var(CONST_CAST_FOLD_DISABLE_ENV);
    // An int4-packed constant must not be folded by the byte-wise path.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let weight = graph.create_named_value("weight", DataType::Int4, vec![Dim::Static(4)]);
    graph.set_initializer(
        weight,
        WeightRef::Inline(TensorData::from_raw(DataType::Int4, vec![4], vec![0x21, 0x43]).into()),
    );
    let cast_out = graph.create_named_value("cast_out", DataType::Float32, vec![Dim::Static(4)]);
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(weight)], vec![cast_out]);
    node.attributes.insert(
        "to".into(),
        Attribute::Int(DataType::Float32.to_onnx() as i64),
    );
    graph.insert_node(node);
    graph.add_output(cast_out);

    CudaFoldConstantCast
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Cast")
            .count(),
        1
    );
}

#[test]
fn const_cast_fold_respects_disable_env() {
    let n = 4usize;
    let mut bytes = Vec::new();
    for i in 0..n {
        bytes.extend_from_slice(&half::bf16::from_f32(i as f32).to_le_bytes());
    }
    let (mut graph, _cast_out) = const_cast_graph(n, DataType::BFloat16, bytes, DataType::Float32);
    let _env = EnvVarGuard::with_var(CONST_CAST_FOLD_DISABLE_ENV, "1");
    let result = CudaFoldConstantCast.run(&mut graph, &PassContext::new());
    result.unwrap();
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Cast")
            .count(),
        1
    );
}

#[test]
fn leaves_transpose_of_non_constant() {
    // A Transpose whose input is a graph input (not an initializer) must not
    // be folded — its bytes are only known at run time.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input =
        graph.create_named_value("x", DataType::Float16, vec![Dim::Static(3), Dim::Static(4)]);
    graph.add_input(input);
    let out =
        graph.create_named_value("y", DataType::Float16, vec![Dim::Static(4), Dim::Static(3)]);
    let mut node = Node::new(NodeId(0), "Transpose", vec![Some(input)], vec![out]);
    node.attributes
        .insert("perm".into(), Attribute::Ints(vec![1, 0]));
    graph.insert_node(node);
    graph.add_output(out);

    CudaFoldConstantTranspose
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Transpose")
            .count(),
        1
    );
    assert!(!graph.initializers().contains_key(&out));
}

#[test]
fn leaves_sub_byte_constant_transpose() {
    // Sub-byte packed weights cannot be byte-permuted; the pass must skip
    // them rather than emit a wrong constant.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let weight =
        graph.create_named_value("w", DataType::Int4, vec![Dim::Static(4), Dim::Static(4)]);
    graph.set_initializer(
        weight,
        WeightRef::Inline(TensorData::from_raw(DataType::Int4, vec![4, 4], vec![0u8; 8]).into()),
    );
    let out = graph.create_named_value("wt", DataType::Int4, vec![Dim::Static(4), Dim::Static(4)]);
    let mut node = Node::new(NodeId(0), "Transpose", vec![Some(weight)], vec![out]);
    node.attributes
        .insert("perm".into(), Attribute::Ints(vec![1, 0]));
    graph.insert_node(node);
    let consumer_out =
        graph.create_named_value("o", DataType::Int4, vec![Dim::Static(4), Dim::Static(4)]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(out)],
        vec![consumer_out],
    ));
    graph.add_output(consumer_out);

    CudaFoldConstantTranspose
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Transpose")
            .count(),
        1,
        "sub-byte Transpose must be left intact"
    );
}

#[test]
fn folds_rank3_constant_transpose() {
    // Generic over rank: permute a [2, 3, 4] fp16 constant with perm [2, 0, 1].
    let (rows, mid, cols) = (2usize, 3usize, 4usize);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let weight = graph.create_named_value(
        "w",
        DataType::Float16,
        vec![Dim::Static(rows), Dim::Static(mid), Dim::Static(cols)],
    );
    let mut bytes = Vec::new();
    for i in 0..rows * mid * cols {
        bytes.extend_from_slice(&half::f16::from_f32(i as f32).to_le_bytes());
    }
    graph.set_initializer(
        weight,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float16, vec![rows, mid, cols], bytes).into(),
        ),
    );
    let out = graph.create_named_value(
        "wt",
        DataType::Float16,
        vec![Dim::Static(cols), Dim::Static(rows), Dim::Static(mid)],
    );
    let mut node = Node::new(NodeId(0), "Transpose", vec![Some(weight)], vec![out]);
    node.attributes
        .insert("perm".into(), Attribute::Ints(vec![2, 0, 1]));
    graph.insert_node(node);
    let consumer_out = graph.create_named_value(
        "o",
        DataType::Float16,
        vec![Dim::Static(cols), Dim::Static(rows), Dim::Static(mid)],
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(out)],
        vec![consumer_out],
    ));

    CudaFoldConstantTranspose
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let WeightRef::Inline(tensor) = graph.initializers().get(&out).unwrap() else {
        panic!("expected inline initializer");
    };
    assert_eq!(tensor.dims, vec![cols, rows, mid]);
    // out[c, r, m] == in[r, m, c] == r*(mid*cols) + m*cols + c
    for c in 0..cols {
        for r in 0..rows {
            for m in 0..mid {
                let out_flat = (c * rows + r) * mid + m;
                let expected = (r * mid + m) * cols + c;
                assert_eq!(f16_at(&tensor.data, out_flat), expected as f32);
            }
        }
    }
}

#[test]
fn native_projection_rewrites_preserve_private_revision_and_reject_unknown_versions() {
    for revision in [1, 2] {
        let mut bias = qkv_bias_graph(DataType::Float16, 1152, true);
        private_projections(&mut bias, revision);
        let mut rounded = bias.clone();
        let id = rounded
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "MatMulNBits")
            .unwrap()
            .0;
        rounded.node_mut(id).attributes_mut().insert(
            nxrt_optimizer::quantized_matmul::ROUND_AFFINE_WEIGHTS.into(),
            Attribute::Int(1),
        );
        CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
            .run(&mut rounded, &PassContext::new())
            .unwrap();
        assert_eq!(rounded.num_nodes(), 2);
        let mut portable = bias.clone();
        CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
            .run(&mut portable, &PassContext::new().with_serializable_graph())
            .unwrap();
        assert_eq!(portable.num_nodes(), 2);
        CudaMatMulNBitsBiasFusion(CudaRewriteTarget::OrtPlugin)
            .run(&mut bias, &PassContext::new())
            .unwrap();
        assert_eq!(bias.num_nodes(), if revision == 1 { 1 } else { 2 });
        let projection = bias
            .nodes()
            .values()
            .find(|n| n.op_type == "MatMulNBits")
            .unwrap();
        assert_eq!(projection.domain(), nxrt_ir::RUNTIME_DOMAIN);
        assert_eq!(
            projection.inputs().get(5).is_some_and(Option::is_some),
            revision == 1
        );

        let mut pair = standard_gate_up(128, 128, DataType::Float16);
        private_projections(&mut pair, revision);
        CudaGateUpSwiGluFusion(CudaRewriteTarget::Standalone)
            .run(&mut pair, &PassContext::new())
            .unwrap();
        assert_eq!(pair.nodes().values().any(native_pair), revision == 1);

        let mut rms = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
        private_projections(&mut rms, revision);
        let mut portable = rms.clone();
        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut portable, &PassContext::new().with_serializable_graph())
            .unwrap();
        assert_eq!(portable.num_nodes(), rms.num_nodes());
        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut rms, &PassContext::new())
            .unwrap();
        assert_eq!(
            rms.nodes()
                .values()
                .any(|n| ProjectionArithmetic::read(n).epsilon.is_some()),
            revision == 1
        );

        let mut qkv = qkv_graph(64, 8, 4, 4, true).graph;
        private_projections(&mut qkv, revision);
        CudaQkvProjectionFusion
            .fuse_all(&mut qkv, &PassContext::new())
            .unwrap();
        let projections: Vec<_> = qkv
            .nodes()
            .values()
            .filter(|n| n.op_type == "MatMulNBits")
            .collect();
        assert_eq!(projections.len(), if revision == 1 { 1 } else { 3 });
        assert!(
            projections
                .iter()
                .all(|n| n.domain() == nxrt_ir::RUNTIME_DOMAIN)
        );
    }
}
