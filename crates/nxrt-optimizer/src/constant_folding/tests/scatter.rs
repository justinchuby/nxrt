use super::*;

#[test]
fn removes_full_scatter_overwrite_and_preserves_update_value() {
    let (mut graph, scattered, updates, scatter) =
        scatter_case(&[2, 2], Some(&[0, 0, 0, 1, 1, 0, 1, 1]));
    let out = graph.create_named_value("out_abs", DataType::Float32, static_shape([2, 2]));
    let consumer = graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(scattered)],
        vec![out],
    ));
    graph.add_output(out);
    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(graph.try_node(scatter).is_none());
    assert_eq!(graph.node(consumer).inputs(), [Some(updates)]);
    assert!(graph.validate().is_ok());
}

#[test]
fn full_empty_scatter_preserves_public_output_identity() {
    let (mut graph, out, updates, scatter) = scatter_case(&[0, 2], Some(&[]));
    graph.add_output(out);
    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.node(scatter).op_type, "Identity");
    assert_eq!(graph.node(scatter).inputs(), [Some(updates)]);
    assert_eq!(graph.outputs(), [out]);
    assert_eq!(graph.value(out).name.as_deref(), Some("out"));
    assert_eq!(graph.value(out).shape(), static_shape([0, 2]));
    assert!(graph.validate().is_ok());
}

#[test]
fn retains_scatter_without_exact_overwrite_proof() {
    let (graph, _, _, scatter) = scatter_case(&[2, 2], Some(&[0, 0, 0, 1, 1, 0, 1, 0]));
    assert!(
        !scatter_overwrite_is_proven(&graph, scatter),
        "duplicated index leaves an uncovered coordinate"
    );

    let (mut graph, output, updates, scatter) = scatter_case(&[2], Some(&[0, 1]));
    graph
        .node_mut(scatter)
        .attributes_mut()
        .insert("reduction".into(), Attribute::String(b"add".to_vec()));
    assert!(!scatter_overwrite_is_proven(&graph, scatter));
    graph.node_mut(scatter).attributes_mut().clear();
    graph.value_mut(output).set_dtype(DataType::Float64);
    assert!(!scatter_overwrite_is_proven(&graph, scatter));
    graph.value_mut(output).set_dtype(DataType::Float32);
    graph.value_mut(updates).set_shape(static_shape([1, 2]));
    assert!(!scatter_overwrite_is_proven(&graph, scatter));
}

#[test]
fn proves_wide_scatter_overwrite_from_constant_coordinate_columns() {
    for width in [32, 128, 256] {
        let (mut graph, scatter, concat, indices) = scatter_coordinate_columns(width);
        assert!(fold_concat(&graph, graph.node(concat)).is_none());
        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.node(scatter).op_type, "Identity");
        assert!(!graph.initializers().contains_key(&indices));
        DeadNodeElimination
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(graph.try_node(concat).is_none());
        assert!(graph.validate().is_ok());
    }
}

#[test]
fn declines_incorrect_or_over_budget_coordinate_columns() {
    let (mut graph, scatter, concat, _) = scatter_coordinate_columns(32);
    let mut budget = 4095;
    assert!(full_scatter_overwrite(&graph, graph.node(scatter), &mut budget).is_none());
    let wrong = graph.node(concat).inputs()[3];
    graph.replace_input(concat, 2, wrong);
    assert!(!scatter_overwrite_is_proven(&graph, scatter));
}

#[test]
fn folds_dense_static_mask_primitives_without_relaxing_integer_arithmetic() {
    for extent in [128, 256] {
        check_dense_static_mask_primitives(extent);
    }
}

#[test]
fn dense_folding_stops_at_per_pass_budget_and_keeps_small_folds() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let dense_shape = const_init(&mut graph, "dense_shape", vec![2], &[256, 256]);
    let too_large = const_init(&mut graph, "oversized_shape", vec![2], &[512, 1025]);
    let small_shape = const_init(&mut graph, "small_shape", vec![2], &[2, 2]);
    let output = |graph: &mut Graph, name, shape, dims| {
        let out = graph.create_named_value(name, DataType::Float32, dims);
        graph.insert_node(Node::new(
            NodeId(0),
            "ConstantOfShape",
            vec![Some(shape)],
            vec![out],
        ));
        graph.add_output(out);
        out
    };
    let oversized = output(
        &mut graph,
        "oversized",
        too_large,
        static_shape([512, 1025]),
    );
    let dense_count = DENSE_FOLD_PASS_ELEMS / (256 * 256);
    let outputs: Vec<_> = (0..=dense_count)
        .map(|_| output(&mut graph, "", dense_shape, static_shape([256, 256])))
        .collect();
    let small = output(&mut graph, "small", small_shape, static_shape([2, 2]));

    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(inline_const(&graph, oversized).is_none());
    assert!(
        outputs[..dense_count]
            .iter()
            .all(|&out| inline_const(&graph, out).is_some())
    );
    assert!(inline_const(&graph, outputs[dense_count]).is_none());
    assert!(inline_const(&graph, small).is_some());
}

#[test]
fn dead_dense_folds_leave_budget_for_live_outputs() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let shape = const_init(&mut graph, "shape", vec![2], &[256, 256]);
    let mut add_fill = || {
        let output = graph.create_value(DataType::Float32, static_shape([256, 256]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "ConstantOfShape",
            vec![Some(shape)],
            vec![output],
        ));
        (node, output)
    };
    let dead: Vec<_> = (0..DENSE_FOLD_PASS_ELEMS / (256 * 256))
        .map(|_| add_fill().0)
        .collect();
    let (_, live) = add_fill();
    graph.add_output(live);

    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(inline_const(&graph, live).is_some());
    assert!(dead.into_iter().all(|node| graph.try_node(node).is_some()));
    assert!(graph.validate().is_ok());
}

#[test]
fn dense_unsqueeze_views_share_storage_without_spending_fold_budget() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let base = const_init(&mut graph, "base", vec![256, 256], &vec![7; 256 * 256]);
    let axes = const_init(&mut graph, "axes", vec![1], &[2]);
    let views: Vec<_> = (0..=DENSE_FOLD_PASS_ELEMS / (256 * 256))
        .map(|_| {
            let view = graph.create_value(DataType::Int64, static_shape([256, 256, 1]));
            graph.insert_node(Node::new(
                NodeId(0),
                "Unsqueeze",
                vec![Some(base), Some(axes)],
                vec![view],
            ));
            graph.add_output(view);
            view
        })
        .collect();
    let shape = const_init(&mut graph, "shape", vec![2], &[256, 256]);
    let filled = graph.create_value(DataType::Float32, static_shape([256, 256]));
    graph.insert_node(Node::new(
        NodeId(0),
        "ConstantOfShape",
        vec![Some(shape)],
        vec![filled],
    ));
    graph.add_output(filled);

    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let base = inline_const(&graph, base).unwrap();
    for view in views {
        let view = inline_const(&graph, view).unwrap();
        assert!(view.data.shares_owner_with(&base.data));
    }
    assert!(inline_const(&graph, filled).is_some());
    assert!(graph.validate().is_ok());
}

#[test]
fn ascending_wave_folds_constant_add_before_shape_consumer() {
    let (base, out) = schedule_sensitive_chain();
    let mut reference = base.clone();
    let mut worklist = base;
    run_reference_ascending_fixpoint(&mut reference);
    ConstantFolding
        .run(&mut worklist, &PassContext::new())
        .unwrap();

    assert_eq!(worklist.num_nodes(), 0, "Constant, Add, and Shape fold");
    assert!(!worklist.nodes().values().any(|node| node.op_type == "Add"));
    assert_eq!(
        read_i64(inline_const(&worklist, out).unwrap()),
        Some(vec![1])
    );
    assert_eq!(serialized(&worklist), serialized(&reference));
    assert!(worklist.validate().is_ok());
}

#[test]
fn ascending_wave_leaves_lower_dead_producer_unfolded() {
    let mut base = Graph::new();
    base.set_opset_import(String::new(), 17);
    let init = const_init(&mut base, "init", vec![1], &[2]);
    let a = base.create_named_value("a", DataType::Int64, static_shape([1]));
    let b = base.create_named_value("b", DataType::Int64, static_shape([1]));
    let out = base.create_named_value("out", DataType::Int64, static_shape([1]));

    base.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(init)],
        vec![b],
    ));
    base.insert_node(Node::new(NodeId(0), "Shape", vec![Some(b)], vec![out]));
    let mut constant = Node::new(NodeId(0), "Constant", vec![], vec![a]);
    constant.attributes.insert(
        "value".into(),
        Attribute::Tensor(int64_tensor(vec![1], &[3])),
    );
    base.insert_node(constant);
    base.add_output(out);

    let mut reference = base.clone();
    let mut worklist = base;
    run_reference_ascending_fixpoint(&mut reference);
    ConstantFolding
        .run(&mut worklist, &PassContext::new())
        .unwrap();

    assert_eq!(worklist.num_nodes(), 1);
    assert_eq!(worklist.nodes().values().next().unwrap().op_type, "Add");
    assert!(inline_const(&worklist, b).is_none());
    assert_eq!(serialized(&worklist), serialized(&reference));
    assert!(worklist.validate().is_ok());
}
