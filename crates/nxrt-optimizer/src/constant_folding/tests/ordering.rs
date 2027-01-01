use super::*;

#[test]
fn seeded_dags_are_byte_identical_to_ascending_fixpoint() {
    for seed in 0..32 {
        let base = seeded_dag(seed, 96);
        assert!(base.validate().is_ok(), "seed {seed}");
        let mut reference = base.clone();
        let mut worklist = base;
        run_reference_ascending_fixpoint(&mut reference);
        ConstantFolding
            .run(&mut worklist, &PassContext::new())
            .unwrap();
        assert_eq!(serialized(&worklist), serialized(&reference), "seed {seed}");
    }
}

#[test]
fn folds_add_of_two_const_inputs() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let a = const_init(&mut g, "a", vec![3], &[1, 2, 3]);
    let b = const_init(&mut g, "b", vec![3], &[10, 20, 30]);
    let out = g.create_named_value("out", DataType::Int64, static_shape([3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![out],
    ));
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();

    assert_eq!(g.num_nodes(), 0, "Add should be folded away");
    let t = inline_const(&g, out).expect("out is now an initializer");
    assert_eq!(read_i64(t).unwrap(), vec![11, 22, 33]);
    assert!(g.validate().is_ok());
}

#[test]
fn initializer_input_default_is_not_folded_as_an_immutable_operand() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let a = const_init(&mut graph, "a", vec![1], &[1]);
    let b = const_init(&mut graph, "b", vec![1], &[2]);
    graph.add_input(a);
    let out = graph.create_named_value("out", DataType::Int64, static_shape([1]));
    let root = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![out],
    ));
    graph.add_output(out);
    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(graph.try_node(root).is_some());
    assert!(!graph.initializers().contains_key(&out));
    assert!(graph.inputs().contains(&a));
}

#[test]
fn folds_sub_and_mul() {
    for (op, expect) in [("Sub", vec![9, 18, 27]), ("Mul", vec![10, 40, 90])] {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let a = const_init(&mut g, "a", vec![3], &[10, 20, 30]);
        let b = const_init(&mut g, "b", vec![3], &[1, 2, 3]);
        let out = g.create_named_value("out", DataType::Int64, static_shape([3]));
        g.insert_node(Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![out]));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        let t = inline_const(&g, out).unwrap();
        assert_eq!(read_i64(t).unwrap(), expect, "op {op}");
    }
}

#[test]
fn does_not_fold_when_one_input_is_non_const() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let a = const_init(&mut g, "a", vec![3], &[1, 2, 3]);
    // `b` is a graph input, not a constant.
    let b = g.create_named_value("b", DataType::Int64, static_shape([3]));
    g.add_input(b);
    let out = g.create_named_value("out", DataType::Int64, static_shape([3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![out],
    ));
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert_eq!(g.num_nodes(), 1, "must not fold with a non-const input");
    assert!(inline_const(&g, out).is_none());
    assert!(g.validate().is_ok());
}

#[test]
fn does_not_fold_mismatched_shapes() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let a = const_init(&mut g, "a", vec![3], &[1, 2, 3]);
    let b = const_init(&mut g, "b", vec![2], &[10, 20]);
    let out = g.create_named_value("out", DataType::Int64, static_shape([3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![out],
    ));
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert_eq!(g.num_nodes(), 1, "incompatible shapes must stay unfurled");
}

#[test]
fn does_not_fold_overflow() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let a = const_init(&mut g, "a", vec![1], &[i64::MAX]);
    let b = const_init(&mut g, "b", vec![1], &[1]);
    let out = g.create_named_value("out", DataType::Int64, static_shape([1]));
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![out],
    ));
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert_eq!(g.num_nodes(), 1, "overflow must abort the fold");
}

#[test]
fn folds_scalar_float_constant_preserving_signed_zero() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let out = g.create_named_value("c", DataType::Float32, static_shape([]));
    let mut node = Node::new(NodeId(0), "Constant", vec![], vec![out]);
    node.attributes
        .insert("value_float".into(), Attribute::Float(-0.0));
    g.insert_node(node);
    let sink = g.create_named_value("sink", DataType::Float32, static_shape([]));
    g.insert_node(Node::new(NodeId(0), "Sin", vec![Some(out)], vec![sink]));
    g.add_output(sink);
    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    let t = inline_const(&g, out).unwrap();
    assert!(t.dims.is_empty());
    assert_eq!(t.dtype, DataType::Float32);
    assert_eq!(&t.data[..], &(-0.0f32).to_le_bytes());
}

#[test]
fn folds_constant_node_to_initializer() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let out = g.create_named_value("c", DataType::Int64, static_shape([2]));
    let mut node = Node::new(NodeId(0), "Constant", vec![], vec![out]);
    node.attributes.insert(
        "value".into(),
        Attribute::Tensor(int64_tensor(vec![2], &[7, 8])),
    );
    g.insert_node(node);
    // Keep `out` alive with a consumer.
    let sink = g.create_named_value("sink", DataType::Int64, static_shape([2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(out)],
        vec![sink],
    ));
    g.add_output(sink);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert!(g.try_node(NodeId(0)).is_none(), "Constant folded away");
    let t = inline_const(&g, out).unwrap();
    assert_eq!(read_i64(t).unwrap(), vec![7, 8]);
    assert!(g.validate().is_ok());
}

#[test]
fn folds_shape_of_static_input() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
    g.add_input(x);
    let out = g.create_named_value("s", DataType::Int64, static_shape([3]));
    g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![out]));
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    let t = inline_const(&g, out).expect("Shape folded to initializer");
    assert_eq!(read_i64(t).unwrap(), vec![2, 3, 4]);
    assert!(g.validate().is_ok());
}

#[test]
fn folds_transitively_to_fixpoint() {
    // Constant c1, Constant c2, then Add(c1, c2) -> out. All should fold.
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);

    let c1 = g.create_named_value("c1", DataType::Int64, static_shape([2]));
    let mut n1 = Node::new(NodeId(0), "Constant", vec![], vec![c1]);
    n1.attributes.insert(
        "value".into(),
        Attribute::Tensor(int64_tensor(vec![2], &[1, 2])),
    );
    g.insert_node(n1);

    let c2 = g.create_named_value("c2", DataType::Int64, static_shape([2]));
    let mut n2 = Node::new(NodeId(0), "Constant", vec![], vec![c2]);
    n2.attributes.insert(
        "value".into(),
        Attribute::Tensor(int64_tensor(vec![2], &[3, 4])),
    );
    g.insert_node(n2);

    let out = g.create_named_value("out", DataType::Int64, static_shape([2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(c1), Some(c2)],
        vec![out],
    ));
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert_eq!(g.num_nodes(), 0, "both constants and the Add fold away");
    let t = inline_const(&g, out).unwrap();
    assert_eq!(read_i64(t).unwrap(), vec![4, 6]);
    assert!(g.validate().is_ok());
}

#[test]
fn reverse_node_id_chain_matches_forward_order() {
    let (mut forward, forward_out) = constant_chain(64, false);
    let (mut reverse, reverse_out) = constant_chain(64, true);

    let reverse_ids = reverse.topological_order().unwrap();
    assert!(
        reverse_ids.windows(2).all(|ids| ids[0].0 > ids[1].0),
        "test graph must have reverse dependency NodeIds"
    );

    ConstantFolding
        .run(&mut forward, &PassContext::new())
        .unwrap();
    ConstantFolding
        .run(&mut reverse, &PassContext::new())
        .unwrap();

    assert_eq!(forward.num_nodes(), 0);
    assert_eq!(reverse.num_nodes(), 0);
    assert_eq!(
        inline_const(&forward, forward_out),
        inline_const(&reverse, reverse_out)
    );
    assert_eq!(
        read_i64(inline_const(&reverse, reverse_out).unwrap()),
        Some(vec![64])
    );
    assert!(forward.validate().is_ok());
    assert!(reverse.validate().is_ok());
}

#[test]
fn does_not_fold_float_binary() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let mk = |g: &mut Graph, name: &str| {
        let v = g.create_named_value(name, DataType::Float32, static_shape([2]));
        g.set_initializer(
            v,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![2], vec![0u8; 8]).into(),
            ),
        );
        v
    };
    let a = mk(&mut g, "a");
    let b = mk(&mut g, "b");
    let out = g.create_named_value("out", DataType::Float32, static_shape([2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(a), Some(b)],
        vec![out],
    ));
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert_eq!(g.num_nodes(), 1, "float folding is out of scope in v1");
}

#[test]
fn folds_reshape_with_literal_shape() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let data = raw_const_init(&mut g, "x", DataType::Uint8, vec![2, 3], (0u8..6).collect());
    let shape = const_init(&mut g, "shape", vec![1], &[6]);
    let out = g.create_named_value("out", DataType::Uint8, static_shape([6]));
    g.insert_node(ints_attr_node(
        "Reshape",
        vec![Some(data), Some(shape)],
        vec![out],
    ));
    g.add_output(out);

    let original = g.clone();
    let source = inline_const(&original, data).unwrap();
    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    let t = inline_const(&g, out).expect("Reshape folded to initializer");
    assert_eq!(
        t.data.as_ptr(),
        inline_const(&g, data).unwrap().data.as_ptr()
    );
    assert_eq!(t.dims, vec![6]);
    assert_eq!(t.data, (0u8..6).collect::<Vec<_>>());
    assert_eq!(
        t.data.as_ptr(),
        source.data.as_ptr(),
        "metadata-only reshape must share physical bytes"
    );
    assert_eq!(source.dims, vec![2, 3]);
    assert!(g.validate().is_ok());
}

#[test]
fn folds_reshape_with_inferred_dim() {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let data = raw_const_init(&mut g, "x", DataType::Uint8, vec![2, 3], (0u8..6).collect());
    let shape = const_init(&mut g, "shape", vec![2], &[3, -1]);
    let out = g.create_named_value("out", DataType::Uint8, static_shape([3, 2]));
    g.insert_node(ints_attr_node(
        "Reshape",
        vec![Some(data), Some(shape)],
        vec![out],
    ));
    g.add_output(out);

    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    let t = inline_const(&g, out).expect("Reshape folded to initializer");
    assert_eq!(t.dims, vec![3, 2]);
    assert_eq!(t.data.as_slice(), (0u8..6).collect::<Vec<_>>());
}
