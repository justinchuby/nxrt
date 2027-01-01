use super::*;

#[test]
fn folds_reshape_beyond_shape_fold_bound() {
    // Reshape/Transpose must fold at weight scale, well past MAX_FOLD_ELEMS
    // (the bound reserved for shape-computation-sized Add/Sub/Mul/Concat).
    let numel = MAX_FOLD_ELEMS * 4;
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let data = raw_const_init(&mut g, "x", DataType::Uint8, vec![numel], vec![0u8; numel]);
    let shape = const_init(&mut g, "shape", vec![2], &[2, (numel / 2) as i64]);
    let out = g.create_named_value("out", DataType::Uint8, static_shape([2, numel / 2]));
    g.insert_node(ints_attr_node(
        "Reshape",
        vec![Some(data), Some(shape)],
        vec![out],
    ));
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    let t = inline_const(&g, out).expect("large Reshape must still fold");
    assert_eq!(t.dims, vec![2, numel / 2]);
}

#[test]
fn mapped_conv_filter_folds_only_with_immutable_resolved_bytes() {
    struct Source;
    impl nxrt_ir::graph_rewrite::InitializerResolver for Source {
        fn bytes<'a>(&'a self, _: &'a WeightRef) -> Option<&'a [u8]> {
            Some(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        }
    }
    let ctx = PassContext::new().with_initializer_resolver(std::sync::Arc::new(Source));
    for (op, perm, shape, expected) in [
        (
            "Conv",
            vec![0, 3, 1, 2],
            [1, 2, 1, 3],
            vec![0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11],
        ),
        (
            "ConvTranspose",
            vec![3, 0, 1, 2],
            [2, 1, 1, 3],
            vec![0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11],
        ),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let dt = DataType::BFloat16;
        let raw = g.create_value(dt, static_shape([1, 1, 3, 2]));
        g.set_initializer(
            raw,
            WeightRef::External {
                path: "filters.bin".into(),
                offset: 72,
                length: 12,
                dtype: dt,
                dims: vec![1, 1, 3, 2],
            },
        );
        let view = g.create_value(dt, static_shape(shape));
        let mut t = ints_attr_node("Transpose", vec![Some(raw)], vec![view]);
        t.attributes.insert("perm".into(), Attribute::Ints(perm));
        g.insert_node(t);
        let x = g.create_value(dt, static_shape([1, 2, 1, 3]));
        g.add_input(x);
        let y = g.create_value(
            dt,
            static_shape([1, 1, 1, if op == "Conv" { 1 } else { 5 }]),
        );
        g.insert_node(ints_attr_node(op, vec![Some(x), Some(view)], vec![y]));
        g.add_output(y);
        let mut overridden = g.clone();
        overridden.add_input(raw);
        ConvFilterFolding.run(&mut overridden, &ctx).unwrap();
        assert_eq!(overridden.num_nodes(), 2);
        ConvFilterFolding.run(&mut g, &PassContext::new()).unwrap();
        assert_eq!(g.num_nodes(), 2);
        ConvFilterFolding.run(&mut g, &ctx).unwrap();
        assert_eq!(g.num_nodes(), 1);
        assert_eq!(inline_const(&g, view).unwrap().data, expected);
        g.validate().unwrap();
    }
}

#[test]
fn folds_transpose_permutes_bytes() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    // 2x3 tensor: rows [0,1,2] and [3,4,5]; perm=[1,0] transposes to
    // 3x2: [0,3, 1,4, 2,5].
    let data = raw_const_init(
        &mut g,
        "x",
        DataType::Uint8,
        vec![2, 3],
        vec![0, 1, 2, 3, 4, 5],
    );
    let out = g.create_named_value("out", DataType::Uint8, static_shape([3, 2]));
    let mut node = ints_attr_node("Transpose", vec![Some(data)], vec![out]);
    node.attributes
        .insert("perm".into(), Attribute::Ints(vec![1, 0]));
    g.insert_node(node);
    g.add_output(out);

    let original = g.clone();
    let source = inline_const(&original, data).unwrap();
    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    let t = inline_const(&g, out).expect("Transpose folded to initializer");
    assert_eq!(t.dims, vec![3, 2]);
    assert_eq!(t.data, vec![0, 3, 1, 4, 2, 5]);
    assert_eq!(source.data, vec![0, 1, 2, 3, 4, 5]);
    assert_ne!(
        t.data.as_ptr(),
        source.data.as_ptr(),
        "physical reordering requires a fresh immutable payload"
    );
}

#[test]
fn folds_concat_along_axis_zero() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let a = const_init(&mut g, "a", vec![2], &[1, 2]);
    let b = const_init(&mut g, "b", vec![3], &[3, 4, 5]);
    let out = g.create_named_value("out", DataType::Int64, static_shape([5]));
    let mut node = ints_attr_node("Concat", vec![Some(a), Some(b)], vec![out]);
    node.attributes.insert("axis".into(), Attribute::Int(0));
    g.insert_node(node);
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    let t = inline_const(&g, out).expect("Concat folded to initializer");
    assert_eq!(read_i64(t).unwrap(), vec![1, 2, 3, 4, 5]);
}

#[test]
fn folds_gate_up_interleave_chain_to_a_literal_initializer() {
    // Mirrors mobius's `_interleave_gate_up_rows`: reorder fc1 gate/up
    // rows from HF-concatenated `[E, 2*inter, ...]` layout to QMoE's
    // interleaved `[g_0, u_0, g_1, u_1, ...]` layout, entirely at
    // constant-fold time (relying on Shape(start=2)+Concat+Reshape+
    // Transpose+Concat+Reshape all folding into one literal initializer).
    let num_experts = 2usize;
    let half = 2usize;
    let fc1_out = 2 * half;
    let trailing = 3usize;
    let numel = num_experts * fc1_out * trailing;

    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let tensor = raw_const_init(
        &mut g,
        "fc1_experts_weights",
        DataType::Uint8,
        vec![num_experts, fc1_out, trailing],
        (0u8..numel as u8).collect(),
    );

    let trailing_shape = g.create_named_value("trailing", DataType::Int64, static_shape([1]));
    let mut shape_node = ints_attr_node("Shape", vec![Some(tensor)], vec![trailing_shape]);
    shape_node
        .attributes
        .insert("start".into(), Attribute::Int(2));
    g.insert_node(shape_node);

    let split_const = g.create_named_value("split_const", DataType::Int64, static_shape([3]));
    let mut split_const_node = ints_attr_node("Constant", vec![], vec![split_const]);
    split_const_node.attributes.insert(
        "value_ints".into(),
        Attribute::Ints(vec![num_experts as i64, 2, half as i64]),
    );
    g.insert_node(split_const_node);

    let split_shape = g.create_named_value("split_shape", DataType::Int64, static_shape([4]));
    let mut split_concat = ints_attr_node(
        "Concat",
        vec![Some(split_const), Some(trailing_shape)],
        vec![split_shape],
    );
    split_concat
        .attributes
        .insert("axis".into(), Attribute::Int(0));
    g.insert_node(split_concat);

    let reshaped = g.create_named_value(
        "reshaped",
        DataType::Uint8,
        static_shape([num_experts, 2, half, trailing]),
    );
    g.insert_node(ints_attr_node(
        "Reshape",
        vec![Some(tensor), Some(split_shape)],
        vec![reshaped],
    ));

    let transposed = g.create_named_value(
        "transposed",
        DataType::Uint8,
        static_shape([num_experts, half, 2, trailing]),
    );
    let mut transpose_node = ints_attr_node("Transpose", vec![Some(reshaped)], vec![transposed]);
    transpose_node
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
    g.insert_node(transpose_node);

    let merge_const = g.create_named_value("merge_const", DataType::Int64, static_shape([2]));
    let mut merge_const_node = ints_attr_node("Constant", vec![], vec![merge_const]);
    merge_const_node.attributes.insert(
        "value_ints".into(),
        Attribute::Ints(vec![num_experts as i64, fc1_out as i64]),
    );
    g.insert_node(merge_const_node);

    let merge_shape = g.create_named_value("merge_shape", DataType::Int64, static_shape([3]));
    let mut merge_concat = ints_attr_node(
        "Concat",
        vec![Some(merge_const), Some(trailing_shape)],
        vec![merge_shape],
    );
    merge_concat
        .attributes
        .insert("axis".into(), Attribute::Int(0));
    g.insert_node(merge_concat);

    let result = g.create_named_value(
        "result",
        DataType::Uint8,
        static_shape([num_experts, fc1_out, trailing]),
    );
    g.insert_node(ints_attr_node(
        "Reshape",
        vec![Some(transposed), Some(merge_shape)],
        vec![result],
    ));
    g.add_output(result);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    DeadNodeElimination
        .run(&mut g, &PassContext::new())
        .unwrap();

    assert_eq!(
        g.num_nodes(),
        0,
        "the entire interleave chain must fold to a literal initializer"
    );
    let t = inline_const(&g, result).expect("result must be a literal initializer");
    assert_eq!(t.dims, vec![num_experts, fc1_out, trailing]);
    // Expert 0 rows: g0=[0,1,2] g1=[3,4,5] u0=[6,7,8] u1=[9,10,11].
    // Expert 1 rows: g0=[12,13,14] g1=[15,16,17] u0=[18,19,20] u1=[21,22,23].
    // Interleaved as [g0,u0,g1,u1] per expert.
    assert_eq!(
        t.data.as_slice(),
        vec![
            0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11, //
            12, 13, 14, 18, 19, 20, 15, 16, 17, 21, 22, 23,
        ]
    );
    assert!(g.validate().is_ok());
}
