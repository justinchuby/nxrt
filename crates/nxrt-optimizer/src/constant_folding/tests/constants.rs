use super::*;

#[test]
fn folds_static_shape_gather_unsqueeze_chain() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3, 7]));
    graph.add_input(x);
    let shape = graph.create_named_value("shape", DataType::Int64, static_shape([3]));
    let index = const_init(&mut graph, "last", vec![], &[-1]);
    let axes = const_init(&mut graph, "axes", vec![1], &[-1]);
    let one = const_init(&mut graph, "one", vec![1], &[1]);
    let two = const_init(&mut graph, "two", vec![], &[2]);
    let alias = graph.create_value(DataType::Int64, static_shape([1]));
    let block_count = graph.create_value(DataType::Int64, vec![]);
    let minimum = const_init(&mut graph, "minimum", vec![1], &[4]);
    let clamped = graph.create_value(DataType::Int64, static_shape([1]));
    let scalar = graph.create_value(DataType::Int64, vec![]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Squeeze",
        vec![Some(minimum), Some(axes)],
        vec![scalar],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(one)],
        vec![alias],
    ));
    let dim = graph.create_named_value("dim", DataType::Int64, vec![]);
    let vector = graph.create_named_value("vector", DataType::Int64, static_shape([1]));
    let output = graph.create_named_value("output", DataType::Int64, static_shape([2]));
    graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![shape]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(shape), Some(index)],
        vec![dim],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Div",
        vec![Some(dim), Some(two)],
        vec![block_count],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(block_count), Some(axes)],
        vec![vector],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Max",
        vec![Some(vector), Some(scalar)],
        vec![clamped],
    ));
    let mut concat = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(alias), Some(clamped)],
        vec![output],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(0));
    graph.insert_node(concat);
    graph.add_output(output);

    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 0);
    let result = inline_const(&graph, output).expect("shape chain folded");
    assert_eq!(result.dims, [2]);
    assert_eq!(read_i64(result), Some(vec![1, 4]));
    assert!(graph.validate().is_ok());
}

#[test]
fn gather_preserves_int32_data_and_index_shape() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let make_i32 = |graph: &mut Graph, name: &str, shape: Vec<usize>, values: &[i32]| {
        let id = graph.create_named_value(name, DataType::Int32, static_shape(shape.clone()));
        let data = values
            .iter()
            .flat_map(|&value| value.to_le_bytes())
            .collect();
        graph.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(DataType::Int32, shape, data).into()),
        );
        id
    };
    let data = make_i32(&mut graph, "data", vec![3], &[5, -20, 30]);
    let indices = make_i32(&mut graph, "indices", vec![2, 1], &[-3, -1]);
    let bad_indices = const_init(&mut graph, "bad_indices", vec![1], &[-4]);
    let out = graph.create_named_value("out", DataType::Int32, static_shape([2, 1]));
    let mut node = Node::new(
        NodeId(0),
        "Gather",
        vec![Some(data), Some(indices)],
        vec![out],
    );
    node.attributes.insert("axis".into(), Attribute::Int(-1));
    let result = fold_gather(&graph, &node).expect("Gather should fold");
    assert_eq!(result.dtype, DataType::Int32);
    assert_eq!(result.dims, [2, 1]);
    assert_eq!(read_i32(&result), Some(vec![5, 30]));

    node.set_input(1, Some(bad_indices));
    assert!(
        fold_gather(&graph, &node).is_none(),
        "invalid signed index must remain a runtime error"
    );
}

#[test]
fn unsqueeze_validates_output_axes_and_opset_signature() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let data = const_init(&mut graph, "data", vec![2], &[50, -12]);
    let axes = const_init(&mut graph, "axes", vec![2], &[-1, 0]);
    let repeated = const_init(&mut graph, "repeated", vec![2], &[0, -3]);
    let out = graph.create_named_value("out", DataType::Int64, static_shape([1, 2, 1]));
    let mut node = Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(data), Some(axes)],
        vec![out],
    );
    let result = fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).expect("Unsqueeze should fold");
    assert_eq!(result.dims, [1, 2, 1]);
    assert_eq!(read_i64(&result), Some(vec![50, -12]));

    node.set_input(1, Some(repeated));
    assert!(fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).is_none());
    let trimmed = node.inputs()[..node.inputs().len() - 1].to_vec();
    node.set_inputs(trimmed);
    node.attributes
        .insert("axes".into(), Attribute::Ints(vec![-1, 0]));
    assert!(
        fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).is_none(),
        "opset 17 requires axes input"
    );
    graph.set_opset_import(String::new(), 12);
    assert_eq!(
        fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).unwrap().dims,
        [1, 2, 1]
    );
    graph.set_opset_import(String::new(), 10);
    assert!(
        fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).is_none(),
        "opset 10 axes must be nonnegative"
    );
}

#[test]
fn folds_sliced_position_extent_into_fill() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let data = const_init(&mut graph, "positions", vec![1, 4], &[0, 1, 2, 3]);
    let start = const_init(&mut graph, "start", vec![1], &[1]);
    let end = const_init(&mut graph, "end", vec![1], &[i64::MAX]);
    let axis = const_init(&mut graph, "axis", vec![1], &[-1]);
    let sliced = graph.create_value(DataType::Int64, static_shape([1, 3]));
    let extent = graph.create_value(DataType::Int64, static_shape([1]));
    let fill = graph.create_value(DataType::Float32, static_shape([3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Slice",
        vec![Some(data), Some(start), Some(end), Some(axis)],
        vec![sliced],
    ));
    let mut max = Node::new(NodeId(0), "ReduceMax", vec![Some(sliced)], vec![extent]);
    max.attributes.insert("keepdims".into(), Attribute::Int(0));
    graph.insert_node(max);
    graph.add_output(sliced);
    graph.add_output(extent);
    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(
        read_i64(inline_const(&graph, sliced).unwrap()).unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        read_i64(inline_const(&graph, extent).unwrap()).unwrap(),
        [3]
    );
    let axes = const_init(&mut graph, "insert", vec![1], &[0]);
    let shape = graph.create_value(DataType::Int64, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(extent), Some(axes)],
        vec![shape],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "ConstantOfShape",
        vec![Some(shape)],
        vec![fill],
    ));
    graph.add_output(fill);
    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let fill = inline_const(&graph, fill).unwrap();
    assert_eq!(fill.dims, [3]);
    assert_eq!(fill.data.as_ref(), &[0; 12]);
}

#[test]
fn full_integer_extrema_keep_shape_and_exact_values() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let data = const_init(&mut graph, "indices", vec![1, 3], &[i64::MIN, 4, i64::MAX]);
    let output = graph.create_named_value("result", DataType::Int64, static_shape([1, 1]));
    let mut node = Node::new(NodeId(0), "ReduceMax", vec![Some(data)], vec![output]);
    let maximum = fold_full_integer_extremum(&graph, &node).unwrap();
    assert_eq!(maximum.dims, [1, 1]);
    assert_eq!(read_i64(&maximum), Some(vec![i64::MAX]));
    node.op_type = "ReduceMin".into();
    node.attributes.insert("keepdims".into(), Attribute::Int(0));
    let minimum = fold_full_integer_extremum(&graph, &node).unwrap();
    assert!(minimum.dims.is_empty());
    assert_eq!(read_i64(&minimum), Some(vec![i64::MIN]));
    node.attributes
        .insert("noop_with_empty_axes".into(), Attribute::Int(1));
    assert!(fold_full_integer_extremum(&graph, &node).is_none());
}

#[test]
fn range_folds_signed_values_and_respects_work_bound() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let high = const_init(&mut graph, "high", vec![], &[i64::MAX]);
    let low = const_init(&mut graph, "low", vec![], &[i64::MIN]);
    let step = const_init(&mut graph, "step", vec![], &[i64::MIN]);
    let positive = const_init(&mut graph, "positive", vec![], &[1]);
    let zero = const_init(&mut graph, "zero", vec![], &[0]);
    let out = graph.create_named_value("out", DataType::Int64, static_shape([2]));
    let mut node = Node::new(
        NodeId(0),
        "Range",
        vec![Some(high), Some(low), Some(step)],
        vec![out],
    );
    let result = fold_range(&graph, &node).expect("bounded decreasing range");
    assert_eq!(result.dims, [2]);
    assert_eq!(read_i64(&result), Some(vec![i64::MAX, -1]));

    node.set_input(2, Some(positive));
    assert_eq!(fold_range(&graph, &node).unwrap().dims, [0]);
    let mut swapped = node.inputs().to_vec();
    swapped.swap(0, 1);
    node.set_inputs(swapped);
    assert!(
        fold_range(&graph, &node).is_none(),
        "oversize range must not allocate"
    );
    node.set_input(2, Some(zero));
    assert!(
        fold_range(&graph, &node).is_none(),
        "zero delta must remain an error"
    );
}

#[test]
fn folds_integer_shape_select_cone() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = const_init(&mut graph, "input", vec![3], &[-1, 4, 7]);
    let negative_one = const_init(&mut graph, "negative_one", vec![], &[-1]);
    let shape = const_init(&mut graph, "shape", vec![1], &[3]);
    let comparison = graph.create_named_value("comparison", DataType::Bool, static_shape([3]));
    let ones = graph.create_named_value("ones", DataType::Int64, static_shape([3]));
    let output = graph.create_named_value("output", DataType::Int64, static_shape([3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(input), Some(negative_one)],
        vec![comparison],
    ));
    let mut fill = Node::new(NodeId(0), "ConstantOfShape", vec![Some(shape)], vec![ones]);
    fill.attributes.insert(
        "value".into(),
        Attribute::Tensor(int64_tensor(vec![1], &[1])),
    );
    graph.insert_node(fill);
    graph.insert_node(Node::new(
        NodeId(0),
        "Where",
        vec![Some(comparison), Some(ones), Some(input)],
        vec![output],
    ));
    graph.add_output(output);

    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 0);
    let folded = inline_const(&graph, output).unwrap();
    assert_eq!(folded.dims, [3]);
    assert_eq!(read_i64(folded).unwrap(), [1, 4, 7]);
    assert!(graph.validate().is_ok());
}

#[test]
fn fp32_cumsum_only_folds_bounded_exact_integer_scans() {
    for (last, valid) in [
        (2f32, true),
        (0.5, false),
        (-0.0, false),
        (f32::NAN, false),
        (16777216., false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let data = raw_const_init(
            &mut g,
            "data",
            DataType::Float32,
            vec![2, 2],
            [1f32, 2., -3., last]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        );
        let axis = const_init(&mut g, "axis", vec![], &[0]);
        let out = g.create_value(DataType::Float32, static_shape([2, 2]));
        let mut node = Node::new(NodeId(0), "CumSum", vec![Some(data), Some(axis)], vec![out]);
        assert!(fold_cumsum(&g, &node, 3).is_none());
        let result = fold_cumsum(&g, &node, 4);
        assert_eq!(result.is_some(), valid);
        if valid {
            assert_eq!(
                result.unwrap().data.as_ref(),
                [1f32, 2., -2., 4.]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>()
                    .as_slice()
            );
            node.attributes
                .insert("exclusive".into(), Attribute::Int(1));
            node.attributes.insert("reverse".into(), Attribute::Int(1));
            assert_eq!(
                fold_cumsum(&g, &node, 4).unwrap().data.as_ref(),
                [-3f32, 2., 0., 0.]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>()
                    .as_slice()
            );
            g.add_input(data);
            assert!(fold_cumsum(&g, &node, 4).is_none());
        }
    }
}

#[test]
fn folds_static_segment_start_table() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let increments = const_init(&mut graph, "increments", vec![2, 3], &[0, 1, 0, 1, 0, 1]);
    let markers = const_init(&mut graph, "markers", vec![2, 3], &[0, 7, 0, 4, 0, 9]);
    let empty = const_init(&mut graph, "empty", vec![2, 3], &[0; 6]);
    let axis = const_init(&mut graph, "axis", vec![], &[-1]);
    let ordinal = graph.create_named_value("ordinal", DataType::Int64, static_shape([2, 3]));
    let table = graph.create_named_value("table", DataType::Int64, static_shape([2, 3]));
    let starts = graph.create_named_value("starts", DataType::Int64, static_shape([2, 3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "CumSum",
        vec![Some(increments), Some(axis)],
        vec![ordinal],
    ));
    let mut scatter = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(empty), Some(ordinal), Some(markers)],
        vec![table],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(-1));
    scatter
        .attributes
        .insert("reduction".into(), Attribute::String(b"add".to_vec()));
    graph.insert_node(scatter);
    let mut gather = Node::new(
        NodeId(0),
        "GatherElements",
        vec![Some(table), Some(ordinal)],
        vec![starts],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(gather);
    graph.add_output(starts);

    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 0);
    assert_eq!(
        read_i64(inline_const(&graph, starts).unwrap()).unwrap(),
        [0, 7, 7, 4, 4, 9]
    );
    assert!(graph.validate().is_ok());
}

#[test]
fn folds_scatter_range_updates() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let indices = const_init(&mut graph, "indices", vec![4], &[-1, 0, 1, 2]);
    let zero = const_init(&mut graph, "zero", vec![], &[0]);
    let length = const_init(&mut graph, "length", vec![2, 1], &[1, 2]);
    let lower = graph.create_named_value("lower", DataType::Bool, static_shape([4]));
    let upper = graph.create_named_value("upper", DataType::Bool, static_shape([2, 4]));
    let valid = graph.create_named_value("valid", DataType::Bool, static_shape([2, 4]));
    let updates = graph.create_named_value("updates", DataType::Int64, static_shape([2, 4]));
    for (op, inputs, result) in [
        ("GreaterOrEqual", [indices, zero], lower),
        ("Less", [indices, length], upper),
        ("And", [lower, upper], valid),
    ] {
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            inputs.map(Some).to_vec(),
            vec![result],
        ));
    }
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(valid)], vec![updates]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Int64.to_onnx())),
    );
    graph.insert_node(cast);
    graph.add_output(updates);

    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 0);
    let result = inline_const(&graph, updates).unwrap();
    assert_eq!(result.dims, [2, 4]);
    assert_eq!(read_i64(result).unwrap(), [0, 1, 0, 0, 0, 1, 1, 0]);
    assert!(graph.validate().is_ok());
}

#[test]
fn inclusive_integer_mask_keeps_ties_and_adjacent_large_coordinates() {
    for opset in [11, 12, 29] {
        let mut g = Graph::new();
        g.set_opset_import("", opset);
        let keys = const_init(&mut g, "keys", vec![3], &[i64::MIN, i64::MAX - 1, i64::MAX]);
        let queries = const_init(&mut g, "queries", vec![2, 1], &[i64::MIN, i64::MAX - 1]);
        let mask = g.create_value(DataType::Bool, static_shape([2, 3]));
        g.insert_node(Node::new(
            NodeId(0),
            "LessOrEqual",
            vec![Some(keys), Some(queries)],
            vec![mask],
        ));
        g.add_output(mask);
        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        if opset < 12 {
            assert_eq!(g.num_nodes(), 1);
        } else {
            assert_eq!(g.num_nodes(), 0);
            let mask = inline_const(&g, mask).unwrap();
            assert_eq!(mask.dtype, DataType::Bool);
            assert_eq!(mask.dims, [2, 3]);
            assert_eq!(&mask.data[..], &[1, 0, 0, 1, 1, 0]);
        }
    }
}

#[test]
fn folds_broadcast_integer_comparison_and_selection() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let keys = const_init(&mut graph, "keys", vec![3], &[0, 1, 2]);
    let queries = const_init(&mut graph, "queries", vec![2, 1], &[0, 1]);
    let column_values = const_init(&mut graph, "column_values", vec![3], &[3, 4, 5]);
    let fill = const_init(&mut graph, "fill", vec![], &[99]);
    let mask = graph.create_named_value("mask", DataType::Bool, static_shape([2, 3]));
    let output = graph.create_named_value("output", DataType::Int64, static_shape([2, 3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(keys), Some(queries)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Where",
        vec![Some(mask), Some(fill), Some(column_values)],
        vec![output],
    ));
    graph.add_output(mask);
    graph.add_output(output);

    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 0);
    let mask = inline_const(&graph, mask).unwrap();
    assert_eq!(mask.dtype, DataType::Bool);
    assert_eq!(&mask.data[..], &[0, 1, 1, 0, 0, 1]);
    let output = inline_const(&graph, output).unwrap();
    assert_eq!(output.dims, [2, 3]);
    assert_eq!(read_i64(output).unwrap(), [3, 99, 99, 3, 4, 99]);
}
