use super::*;

#[test]
fn static_indices_preserve_rounding_and_only_fold_private_immutable_coordinates() {
    let values = [1., 2., 3., 4., 8.].repeat(300);
    let (mut g, source, ids) = log_indices(&values);
    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert!(inline_const(&g, ids).is_none());
    for public in [source, ids] {
        let mut copy = g.clone();
        if public == source {
            copy.add_input(source)
        } else {
            copy.add_output(ids)
        }
        ConstantFolding::fold_static_indices(&mut copy);
        assert!(inline_const(&copy, ids).is_none());
    }
    ConstantFolding::fold_static_indices(&mut g);
    assert_eq!(
        read_dense_int(inline_const(&g, ids).unwrap(), values.len()).unwrap(),
        [0, 2, 2, 3, 4].repeat(300)
    );
    g.validate().unwrap();
}

#[test]
fn dense_coordinate_tables_remain_scoped_to_index_consumers() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let positions = (0..77).collect::<Vec<i64>>();
    let cols = const_init(&mut g, "cols", vec![77], &positions);
    let rows = const_init(&mut g, "rows", vec![77, 1], &positions);
    let delta = g.create_value(DataType::Int64, static_shape([77, 77]));
    let absolute = g.create_value(DataType::Int64, static_shape([77, 77]));
    let other = g.create_value(DataType::Int64, static_shape([77, 77]));
    for output in [delta, other] {
        g.insert_node(Node::new(
            NodeId(0),
            "Sub",
            vec![Some(cols), Some(rows)],
            vec![output],
        ));
    }
    g.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(delta)],
        vec![absolute],
    ));
    let data = g.create_value(DataType::Float32, static_shape([77]));
    g.add_input(data);
    let out = g.create_value(DataType::Float32, static_shape([77, 77]));
    g.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(data), Some(absolute)],
        vec![out],
    ));
    g.add_output(out);
    ConstantFolding::fold_static_indices(&mut g);
    let v = read_dense_int(inline_const(&g, absolute).unwrap(), 77 * 77).unwrap();
    assert!(
        v.iter()
            .enumerate()
            .all(|(i, &d)| d == (i / 77).abs_diff(i % 77) as i64)
    );
    assert!(inline_const(&g, other).is_none());
}

#[test]
fn dense_index_lookup_keeps_signed_offsets_and_obeys_budget() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let table = const_init(&mut g, "table", vec![3], &[1, 2, 0]);
    let ids = const_init(&mut g, "offsets", vec![120, 120], &[-1, 0, 1].repeat(4800));
    let buckets = g.create_value(DataType::Int64, static_shape([120, 120]));
    let lookup = Node::new(
        NodeId(0),
        "Gather",
        vec![Some(table), Some(ids)],
        vec![buckets],
    );
    assert!(fold_gather(&g, &lookup).is_none());
    assert!(fold_index_table(&g, &lookup, 120 * 120 - 1).is_none());
    g.insert_node(lookup);
    let values = g.create_value(DataType::Float32, static_shape([3]));
    g.add_input(values);
    let y = g.create_value(DataType::Float32, static_shape([120, 120]));
    g.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(values), Some(buckets)],
        vec![y],
    ));
    g.add_output(y);
    ConstantFolding::fold_static_indices(&mut g);
    assert_eq!(
        read_dense_int(inline_const(&g, buckets).unwrap(), 120 * 120).unwrap(),
        [0, 1, 2].repeat(4800)
    );
    g.validate().unwrap();
}

#[test]
fn static_indices_decline_invalid_log_ambiguous_rounding_and_exhausted_budget() {
    for x in [0., -1., f32::INFINITY, f32::NAN, 2. * std::f32::consts::E] {
        let (mut g, _, ids) = log_indices(&[x]);
        ConstantFolding::fold_static_indices(&mut g);
        assert!(inline_const(&g, ids).is_none(), "{x}");
    }
    let (g, _, ids) = log_indices(&[2., 4.]);
    let cast = g.node(g.value(ids).producer().unwrap());
    assert!(static_indices(&g, cast, &mut 1).is_none());
    assert!(static_indices(&g, cast, &mut 10).is_none());
    let add = g.value(cast.inputs()[0].unwrap()).producer().unwrap();
    let mut g = g;
    let huge = g.create_value(DataType::Float32, vec![]);
    let bytes = (i64::MAX as f32).to_le_bytes().to_vec();
    g.set_initializer(
        huge,
        WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![], bytes).into()),
    );
    g.replace_input(add, 1, Some(huge));
    ConstantFolding::fold_static_indices(&mut g);
    assert!(inline_const(&g, ids).is_none());
}

#[test]
fn absolute_integer_distances_fold_without_wrapping() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let keys = const_init(&mut g, "keys", vec![3], &[0, 1, 2]);
    let queries = const_init(&mut g, "queries", vec![2, 1], &[0, 1]);
    let relative = g.create_value(DataType::Int64, static_shape([2, 3]));
    let distance = g.create_value(DataType::Int64, static_shape([2, 3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Sub",
        vec![Some(keys), Some(queries)],
        vec![relative],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(relative)],
        vec![distance],
    ));
    g.add_output(distance);
    let min = const_init(&mut g, "min", vec![1], &[i64::MIN]);
    let overflow = g.create_value(DataType::Int64, static_shape([1]));
    g.insert_node(Node::new(NodeId(0), "Abs", vec![Some(min)], vec![overflow]));
    g.add_output(overflow);
    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert_eq!(
        read_i64(inline_const(&g, distance).unwrap()).unwrap(),
        [0, 1, 2, 1, 0, 1]
    );
    assert!(inline_const(&g, overflow).is_none());
    assert_eq!(g.num_nodes(), 1);
}

#[test]
fn folds_patch_padding_with_signed_remainders_and_checked_negation() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let lengths = const_init(&mut g, "lengths", vec![3], &[7, 8, -7]);
    let step = const_init(&mut g, "step", vec![], &[4]);
    let neg = g.create_value(DataType::Int64, static_shape([3]));
    let out = g.create_value(DataType::Int64, static_shape([3]));
    g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(lengths)], vec![neg]));
    let mut rem = Node::new(NodeId(0), "Mod", vec![Some(neg), Some(step)], vec![out]);
    g.insert_node(rem.clone());
    g.add_output(out);
    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert_eq!(read_i64(inline_const(&g, out).unwrap()).unwrap(), [1, 0, 3]);
    rem.set_input(0, Some(lengths));
    let fold = |g: &Graph, n: &Node| read_i64(&fold_binary_int(g, n, MAX_FOLD_ELEMS)?);
    let reverse = const_init(&mut g, "reverse", vec![], &[-4]);
    rem.set_input(1, Some(reverse));
    rem.attributes.insert("fmod".into(), Attribute::Int(0));
    assert_eq!(fold(&g, &rem).unwrap(), [-1, 0, -3]);
    rem.attributes.insert("fmod".into(), Attribute::Int(1));
    assert_eq!(fold(&g, &rem).unwrap(), [3, 0, -3]);
    rem.attributes.insert("fmod".into(), Attribute::Int(2));
    assert!(fold(&g, &rem).is_none());
    rem.attributes.clear();
    g.set_opset_import("", 9);
    assert!(fold(&g, &rem).is_none());
    g.set_opset_import("", 29);
    let zero = const_init(&mut g, "zero", vec![], &[0]);
    rem.set_input(1, Some(zero));
    assert!(fold(&g, &rem).is_none());
    let min = const_init(&mut g, "min", vec![], &[i64::MIN]);
    let overflow = g.create_value(DataType::Int64, vec![]);
    g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(min)], vec![overflow]));
    g.add_output(overflow);
    ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
    assert!(inline_const(&g, overflow).is_none());
}

#[test]
fn folds_integer_scalar_arithmetic_only_with_required_opset_and_no_overflow() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let scalar = const_init(&mut graph, "scalar", vec![], &[10]);
    let vector = const_init(&mut graph, "vector", vec![2], &[2, 8]);
    let too_large = const_init(&mut graph, "too_large", vec![], &[i64::MAX]);
    let out = graph.create_named_value("out", DataType::Int64, static_shape([2]));
    let mut node = Node::new(
        NodeId(0),
        "Sub",
        vec![Some(scalar), Some(vector)],
        vec![out],
    );
    assert_eq!(
        read_i64(&fold_binary_int(&graph, &node, MAX_FOLD_ELEMS).unwrap()).unwrap(),
        [8, 2]
    );
    graph.set_opset_import(String::new(), 6);
    assert!(
        fold_binary_int(&graph, &node, MAX_FOLD_ELEMS).is_none(),
        "legacy broadcast needs its own schema handling"
    );
    graph.set_opset_import(String::new(), 17);
    node.op_type = "Mul".into();
    node.set_input(0, Some(too_large));
    assert!(fold_binary_int(&graph, &node, MAX_FOLD_ELEMS).is_none());
}

#[test]
fn constant_of_shape_preserves_fp32_fill_bits_and_declines_invalid_or_large_shapes() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let shape = const_init(&mut graph, "shape", vec![2], &[2, 3]);
    let oversized = const_init(
        &mut graph,
        "oversized",
        vec![1],
        &[MAX_FOLD_ELEMS as i64 + 1],
    );
    let negative = const_init(&mut graph, "negative", vec![1], &[-1]);
    let empty = const_init(&mut graph, "empty", vec![0], &[]);
    let out = graph.create_named_value("out", DataType::Float32, static_shape([2, 3]));
    let fill = (-f32::MAX).to_le_bytes();
    let mut node = Node::new(NodeId(0), "ConstantOfShape", vec![Some(shape)], vec![out]);
    node.attributes.insert(
        "value".into(),
        Attribute::Tensor(TensorData::from_raw(
            DataType::Float32,
            vec![1],
            fill.to_vec(),
        )),
    );
    let folded = fold_constant_of_shape(&graph, &node, MAX_FOLD_ELEMS).unwrap();
    assert_eq!(folded.dtype, DataType::Float32);
    assert_eq!(folded.dims, [2, 3]);
    assert_eq!(&folded.data[..], fill.repeat(6));
    node.set_input(0, Some(oversized));
    assert!(fold_constant_of_shape(&graph, &node, MAX_FOLD_ELEMS).is_none());
    node.set_input(0, Some(negative));
    assert!(fold_constant_of_shape(&graph, &node, MAX_FOLD_ELEMS).is_none());
    node.set_input(0, Some(empty));
    let folded = fold_constant_of_shape(&graph, &node, MAX_FOLD_ELEMS).unwrap();
    assert!(folded.dims.is_empty());
    assert_eq!(&folded.data[..], fill);
}

#[test]
fn folds_integer_slice_and_multidirectional_expand() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let data = const_init(&mut graph, "data", vec![5], &[0, 1, 2, 3, 4]);
    let starts = const_init(&mut graph, "starts", vec![1], &[-1]);
    let ends = const_init(&mut graph, "ends", vec![1], &[i64::MIN]);
    let steps = const_init(&mut graph, "steps", vec![1], &[-2]);
    let shape = const_init(&mut graph, "shape", vec![2], &[2, 1]);
    let sliced = graph.create_named_value("sliced", DataType::Int64, static_shape([3]));
    let output = graph.create_named_value("output", DataType::Int64, static_shape([2, 3]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Slice",
        vec![Some(data), Some(starts), Some(ends), None, Some(steps)],
        vec![sliced],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(sliced), Some(shape)],
        vec![output],
    ));
    graph.add_output(output);
    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert_eq!(graph.num_nodes(), 0);
    let output = inline_const(&graph, output).unwrap();
    assert_eq!(output.dims, [2, 3]);
    assert_eq!(read_i64(output).unwrap(), [4, 2, 0, 4, 2, 0]);
    assert!(graph.validate().is_ok());
}

#[test]
fn declines_invalid_slice_step_and_unbounded_integer_expand() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let data = const_init(&mut graph, "data", vec![1], &[42]);
    let starts = const_init(&mut graph, "starts", vec![1], &[0]);
    let ends = const_init(&mut graph, "ends", vec![1], &[1]);
    let steps = const_init(&mut graph, "steps", vec![1], &[0]);
    let output = graph.create_named_value("output", DataType::Int64, static_shape([1]));
    let slice = Node::new(
        NodeId(0),
        "Slice",
        vec![Some(data), Some(starts), Some(ends), None, Some(steps)],
        vec![output],
    );
    assert!(fold_slice(&graph, &slice).is_none());

    let shape = const_init(&mut graph, "shape", vec![1], &[MAX_FOLD_ELEMS as i64 + 1]);
    let expand = Node::new(
        NodeId(0),
        "Expand",
        vec![Some(data), Some(shape)],
        vec![output],
    );
    assert!(fold_expand(&graph, &expand, MAX_FOLD_ELEMS).is_none());
}

#[test]
fn folds_bounded_shape_casts_without_freezing_overrides() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = const_init(&mut g, "shape", vec![2], &[-4, 16777217]);
    let y = g.create_value(DataType::Float32, static_shape([2]));
    let mut n = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
    n.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Float32.to_onnx())),
    );
    let t = fold_integer_cast(&g, &n, MAX_FOLD_ELEMS).unwrap();
    assert_eq!(read_vec_le::<f32>(&t.data).unwrap(), [-4., 16777216.]);
    assert!(fold_integer_cast(&g, &n, 1).is_none());
    n.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Int64.to_onnx())),
    );
    assert_eq!(
        read_i64(&fold_integer_cast(&g, &n, MAX_FOLD_ELEMS).unwrap()).unwrap(),
        [-4, 16777217]
    );
    g.add_input(x);
    assert!(fold_integer_cast(&g, &n, MAX_FOLD_ELEMS).is_none());
}

#[test]
fn folds_bool_cast_to_exact_fp32_zero_and_one() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let condition = raw_const_init(
        &mut graph,
        "condition",
        DataType::Bool,
        vec![3],
        vec![0, 1, 0],
    );
    let malformed = raw_const_init(&mut graph, "malformed", DataType::Bool, vec![1], vec![2]);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(condition)], vec![output]);
    node.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Float32.to_onnx())),
    );
    let folded = fold_integer_cast(&graph, &node, MAX_FOLD_ELEMS).unwrap();
    assert_eq!(folded.dtype, DataType::Float32);
    assert_eq!(folded.dims, [3]);
    assert_eq!(read_vec_le::<f32>(&folded.data).unwrap(), [0.0, 1.0, 0.0]);
    node.set_input(0, Some(malformed));
    assert!(fold_integer_cast(&graph, &node, MAX_FOLD_ELEMS).is_none());
}

#[test]
fn folds_batched_trilu_without_arithmetic_on_selected_bits() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let payload: [u32; 8] = [0x80000000, 0x7fc00007, 0xff800000, 0x7f800000, 1, 2, 3, 4];
    let bits = payload.into_iter().flat_map(u32::to_le_bytes).collect();
    let input = raw_const_init(&mut graph, "input", DataType::Float32, vec![2, 2, 2], bits);
    let lower = const_init(&mut graph, "k", vec![], &[-1]);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([2, 2, 2]));
    let mut trilu = Node::new(NodeId(0), "Trilu", vec![Some(input)], vec![output]);
    let upper = fold_trilu(&graph, &trilu, MAX_FOLD_ELEMS).unwrap();
    assert_eq!(upper.dims, [2, 2, 2]);
    assert_eq!(
        upper.data,
        [payload[0], payload[1], 0, payload[3], 1, 2, 0, 4]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );

    trilu.push_input(Some(lower));
    trilu.attributes.insert("upper".into(), Attribute::Int(0));
    let lower = fold_trilu(&graph, &trilu, MAX_FOLD_ELEMS).unwrap();
    assert_eq!(
        lower.data,
        [0, 0, payload[2], 0, 0, 0, 3, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

#[test]
fn does_not_fold_shape_of_unknown_rank_overridable_initializer() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    // Unknown-rank overridable initializer: placeholder shape is `&[]` but
    // `tensor_shape()` is `None` (shape unknown).
    let x = graph.create_named_value("x", DataType::Float32, vec![]);
    graph.value_mut(x).clear_shape();
    graph.add_input(x);
    graph.set_initializer(
        x,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![2, 3], vec![0u8; 24]).into(),
        ),
    );
    let shape_out = graph.create_named_value("shape_out", DataType::Int64, vec![]);
    graph.value_mut(shape_out).clear_shape();
    graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(x)],
        vec![shape_out],
    ));
    graph.add_output(shape_out);

    assert!(graph.value(x).tensor_shape().is_none());
    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();

    assert_eq!(
        graph.num_nodes(),
        1,
        "Shape on an unknown-rank input must NOT fold to a 0-element tensor"
    );
    assert!(inline_const(&graph, shape_out).is_none());
}
