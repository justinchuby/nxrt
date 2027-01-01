use super::*;

pub(super) fn embedding_graph(shape: &[usize], rows: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let ids = g.create_value(DataType::Int64, static_shape(shape.iter().copied()));
    g.add_input(ids);
    let table = weight(
        &mut g,
        DataType::Float32,
        &[rows, 8],
        &(0..rows * 8).map(|i| (i % 251) as f32).collect::<Vec<_>>(),
    );
    let mut target = shape.to_vec();
    target.push(8);
    let y = op(&mut g, "Gather", &[table, ids], &target, &[]);
    g.add_output(y);
    g
}

pub(super) fn mixed_surface_graph(dynamic: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let mut shape = static_shape([1, 16]);
    if dynamic {
        shape[0] = nxrt_ir::Dim::Symbolic(g.intern_symbol("tokens"));
    }
    let [x, narrow, sum, y] =
        std::array::from_fn(|_| g.create_value(DataType::Float16, shape.clone()));
    let t = g.create_value(DataType::Float32, shape);
    g.set_inputs(vec![x, t]);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(t)], vec![narrow]);
    cast.attributes.insert("to".into(), Attribute::Int(10));
    g.insert_node(cast);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(narrow)],
        vec![sum],
    ));
    let w = weight(
        &mut g,
        DataType::Float16,
        &[1, 16],
        &[f16::from_f32(2.); 16],
    );
    g.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(sum), Some(w)],
        vec![y],
    ));
    g.set_outputs(vec![y]);
    g
}

pub(super) fn widened_embedding(
    g: &mut Graph,
    table: ValueId,
    ids: ValueId,
    shape: &[usize],
) -> (ValueId, ValueId) {
    let f = g.value(table).dtype();
    let selected = g.create_value(f, static_shape(shape.iter().copied()));
    g.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(table), Some(ids)],
        vec![selected],
    ));
    let wide = op(
        g,
        "Cast",
        &[selected],
        shape,
        &[("to", Attribute::Int(DataType::Float32.to_onnx().into()))],
    );

    (selected, wide)
}

pub(super) fn selected_embedding(last: bool, width: usize) -> Graph {
    let mut g = embedding_graph(&[2, 4], 16);
    let data = g.create_value(DataType::Float32, static_shape([2, 4, width]));
    let ids = g.inputs()[0];
    g.set_inputs(vec![data, ids]);
    let index = g.create_value(DataType::Int64, static_shape([2, 1]));
    let mut arg = Node::new(NodeId(0), "ArgMax", vec![Some(ids)], vec![index]);
    arg.attributes.insert("axis".into(), Attribute::Int(-1));
    arg.attributes
        .insert("select_last_index".into(), Attribute::Int(i64::from(last)));
    g.insert_node(arg);
    let selected = op(
        &mut g,
        "GatherND",
        &[data, index],
        &[2, width],
        &[("batch_dims", Attribute::Int(1))],
    );
    g.add_output(selected);
    g
}

pub(super) fn masked_logits() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let scores = g.create_value(DataType::Float32, static_shape([1, 2, 2, 4]));
    let valid = g.create_value(DataType::Bool, static_shape([1, 1, 1, 4]));
    g.set_inputs(vec![scores, valid]);
    let triangle = weight(
        &mut g,
        DataType::Bool,
        &[1, 1, 2, 4],
        &[1u8, 0, 0, 0, 1, 1, 1, 0],
    );
    let mask = g.create_value(DataType::Bool, static_shape([1, 1, 2, 4]));
    g.insert_node(Node::new(
        NodeId(0),
        "And",
        vec![Some(valid), Some(triangle)],
        vec![mask],
    ));
    let yes = weight(&mut g, DataType::Float32, &[], &[0f32]);
    let no = weight(&mut g, DataType::Float32, &[], &[f32::MIN]);
    let bias = op(&mut g, "Where", &[mask, yes, no], &[1, 1, 2, 4], &[]);
    let x = op(&mut g, "Add", &[bias, scores], &[1, 2, 2, 4], &[]);
    let out = op(
        &mut g,
        "Softmax",
        &[x],
        &[1, 2, 2, 4],
        &[("axis", Attribute::Int(-1))],
    );
    g.add_output(out);
    g
}

pub(super) fn schedule_lookup() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let data = g.create_value(DataType::Float32, static_shape([3, 4]));
    let idx = g.create_value(DataType::Int64, static_shape([]));
    g.set_inputs(vec![data, idx]);
    let row = op(&mut g, "Gather", &[data, idx], &[4], &[]);
    let c = weight(&mut g, DataType::Int64, &[], &[2i64]);
    let scalar = op(&mut g, "Gather", &[row, c], &[], &[]);
    let y = op(&mut g, "Mul", &[row, scalar], &[4], &[]);
    g.add_output(y);
    g
}

pub(super) fn batch_split_scale() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 4, 3, 5]));
    let scale = g.create_value(DataType::Float32, static_shape([]));
    g.set_inputs(vec![x, scale]);
    let [a, b] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 4, 3, 5])));
    let mut split = Node::new(NodeId(0), "Split", vec![Some(x)], vec![a, b]);
    split
        .attributes
        .insert("num_outputs".into(), Attribute::Int(2));
    g.insert_node(split);
    let diff = op(&mut g, "Sub", &[b, a], &[1, 4, 3, 5], &[]);
    let scaled = op(&mut g, "Mul", &[diff, scale], &[1, 4, 3, 5], &[]);
    let y = op(&mut g, "Add", &[a, scaled], &[1, 4, 3, 5], &[]);
    g.add_output(y);
    g
}

pub(super) fn infinite_attention_bias(hidden: f32) -> Graph {
    let mut g = visibility_graph(DataType::Bool);
    let attn = g.value(g.outputs()[0]).producer().unwrap();
    let mask = g.node(attn).inputs()[3].unwrap();
    let bias = weight(
        &mut g,
        DataType::Float32,
        &[1, 1, 2, 3],
        &[0f32, 1., 0., 0., 0., 0.],
    );
    let blocked = weight(&mut g, DataType::Float32, &[], &[hidden]);
    let selected = op(&mut g, "Where", &[mask, bias, blocked], &[1, 1, 2, 3], &[]);
    g.replace_input(attn, 3, Some(selected));
    g
}

pub(super) fn fixed_gather(indices: &[i64]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([3, 1, 7]));
    g.add_input(x);
    let idx = weight(&mut g, DataType::Int64, &[indices.len()], indices);
    let y = op(
        &mut g,
        "Gather",
        &[x, idx],
        &[indices.len(), 1, 7],
        &[("axis", Attribute::Int(-3))],
    );
    g.add_output(y);
    g
}

pub(super) fn scalar_visibility(index: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let feed = g.create_value(DataType::Float32, static_shape([2]));
    g.add_input(feed);
    let i = weight(&mut g, DataType::Int64, &[], &[index]);
    let t = op(&mut g, "Gather", &[feed, i], &[], &[]);
    let limit = weight(&mut g, DataType::Float32, &[], &[1f32]);
    let flag = g.create_value(DataType::Bool, static_shape([]));
    g.insert_node(Node::new(
        NodeId(0),
        "Less",
        vec![Some(t), Some(limit)],
        vec![flag],
    ));
    let a = weight(&mut g, DataType::Float32, &[1, 4], &[2f32; 4]);
    let b = weight(&mut g, DataType::Float32, &[1, 4], &[-1f32; 4]);
    let y = op(&mut g, "Where", &[flag, a, b], &[1, 4], &[]);
    g.add_output(y);
    g
}

pub(super) fn causal_visibility() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([3, 3]));
    g.add_input(x);
    let positions = weight(&mut g, DataType::Int64, &[3], &[2048i64, 2049, 2050]);
    let axes = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let column = g.create_value(DataType::Int64, static_shape([3, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(positions), Some(axes)],
        vec![column],
    ));
    let pred = g.create_value(DataType::Bool, static_shape([3, 3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(positions), Some(column)],
        vec![pred],
    ));
    let zero = weight(&mut g, DataType::Float32, &[1], &[0f32]);
    let y = op(&mut g, "Where", &[pred, x, zero], &[3, 3], &[]);
    g.add_output(y);
    g
}

pub(super) fn group_visibility(len: usize, reverse: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let ids = g.create_value(DataType::Int64, static_shape([2, len]));
    g.add_input(ids);
    let mut pair = [(1i64, [2, 1, len]), (-1, [2, len, 1])].map(|(axis, shape)| {
        let axes = weight(&mut g, DataType::Int64, &[1], &[axis]);
        let v = op(&mut g, "Unsqueeze", &[ids, axes], &shape, &[]);
        g.value_mut(v).set_dtype(DataType::Int64);
        v
    });
    if reverse {
        pair.reverse();
    }
    let pred = op(&mut g, "Equal", &pair, &[2, len, len], &[]);
    g.value_mut(pred).set_dtype(DataType::Bool);
    let out = op(
        &mut g,
        "Cast",
        &[pred],
        &[2, len, len],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(out);
    g
}

pub(super) fn integer_gather() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Int64, static_shape([2, 3]));
    g.add_input(x);
    let indices = weight(&mut g, DataType::Int64, &[4], &[-1i64, 0, 1, 1]);
    let y = op(
        &mut g,
        "Gather",
        &[x, indices],
        &[2, 4],
        &[("axis", Attribute::Int(-1))],
    );
    g.value_mut(y).set_dtype(DataType::Int64);
    let z = op(&mut g, "Cast", &[y], &[2, 4], &[("to", Attribute::Int(1))]);
    g.add_output(z);
    g
}

pub(super) fn summed_mask() -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 3]));
    g.add_input(x);
    let axis = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let sum = op(&mut g, "ReduceSum", &[x, axis], &[2, 1], &[]);
    let idx = op(
        &mut g,
        "Cast",
        &[sum],
        &[2, 1],
        &[("to", Attribute::Int(7))],
    );
    g.value_mut(idx).set_dtype(DataType::Int64);
    (g, x, idx)
}

pub(super) fn prefix_visibility(columns: [i64; 3], fill: f32) -> Graph {
    let (mut g, _, idx) = summed_mask();
    let table = weight(&mut g, DataType::Int64, &[4], &[i64::MIN, 1, 2, i64::MAX]);
    let count = op(&mut g, "Gather", &[table, idx], &[2, 1], &[]);
    g.value_mut(count).set_dtype(DataType::Int64);
    let ids = weight(&mut g, DataType::Int64, &[3], &columns);
    let mask = op(&mut g, "Less", &[ids, count], &[2, 3], &[]);
    let one = weight(&mut g, DataType::Float32, &[], &[fill]);
    let shape = weight(&mut g, DataType::Int64, &[2], &[2i64, 2]);
    let tail = op(&mut g, "Expand", &[one, shape], &[2, 2], &[]);
    let extra = op(
        &mut g,
        "Cast",
        &[tail],
        &[2, 2],
        &[("to", Attribute::Int(9))],
    );
    let combined = op(
        &mut g,
        "Concat",
        &[mask, extra],
        &[2, 5],
        &[("axis", Attribute::Int(1))],
    );
    for v in [mask, extra, combined] {
        g.value_mut(v).set_dtype(DataType::Bool);
    }
    let y = op(
        &mut g,
        "Cast",
        &[combined],
        &[2, 5],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(y);
    g
}

pub(super) fn repeated_scale() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let values: Vec<_> = (0..24).map(|i| (i as f32 - 10.) / 32.).collect();
    let scale = weight(&mut g, DataType::Float32, &[24], &values);
    for (rows, kind) in [(3, "Mul"), (6, "Mul"), (1, "Add")] {
        let shape = [2, rows, 24];
        let x = g.create_value(DataType::Float32, static_shape(shape));
        g.add_input(x);
        let out = op(&mut g, kind, &[x, scale], &shape, &[]);
        g.add_output(out);
    }
    g
}

pub(super) fn shared_patch_filter() -> (Graph, ValueId) {
    let (mut g, _, _) = patch_filter(false, true);
    let conv = g.node(g.value(g.outputs()[0]).producer().unwrap());
    let filter = conv.inputs()[1].unwrap();
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 2, 3]));
    g.add_input(x);
    let y = op(
        &mut g,
        "Conv",
        &[x, filter],
        &[1, 2, 1, 1],
        &[("strides", Attribute::Ints(vec![2, 3]))],
    );
    g.add_output(y);
    (g, filter)
}

pub(super) fn coordinate_bank(start: i64, pad: bool) -> Graph {
    coordinate_rows(start, pad, 3)
}

pub(super) fn coordinate_rows(start: i64, pad: bool, tokens: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let src = g.create_value(DataType::Float32, static_shape([2, 3, tokens]));
    g.add_input(src);
    let first = weight(&mut g, DataType::Int64, &[1], &[start]);
    let end = weight(&mut g, DataType::Int64, &[1], &[start + 2]);
    let axis = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let x = op(
        &mut g,
        "Slice",
        &[src, first, end, axis],
        &[2, 2, tokens],
        &[],
    );
    let base = weight(&mut g, DataType::Float32, &[1, 2, 1], &[12f32, 20.]);
    let x = op(&mut g, "Div", &[x, base], &[2, 2, tokens], &[]);
    let x = op(
        &mut g,
        "Transpose",
        &[x],
        &[2, tokens, 2],
        &[("perm", Attribute::Ints(vec![0, 2, 1]))],
    );
    let two = weight(&mut g, DataType::Float32, &[], &[2f32]);
    let one = weight(&mut g, DataType::Float32, &[], &[1f32]);
    let x = op(&mut g, "Mul", &[x, two], &[2, tokens, 2], &[]);
    let x = op(&mut g, "Sub", &[x, one], &[2, tokens, 2], &[]);
    let axis = weight(&mut g, DataType::Int64, &[1], &[2i64]);
    let x = op(&mut g, "Unsqueeze", &[x, axis], &[2, tokens, 1, 2], &[]);
    let freq = weight(&mut g, DataType::Float32, &[2, 1], &[1.57f32, 15707.963]);
    let x = op(&mut g, "Mul", &[x, freq], &[2, tokens, 2, 2], &[]);
    let shape = weight(&mut g, DataType::Int64, &[3], &[2i64, tokens as i64, 4]);
    let x = op(&mut g, "Reshape", &[x, shape], &[2, tokens, 4], &[]);
    let width = if pad { 5 } else { 4 };
    let x = if pad {
        let pads = weight(&mut g, DataType::Int64, &[6], &[0i64, 0, 1, 0, 0, 0]);
        op(&mut g, "Pad", &[x, pads], &[2, tokens, width], &[])
    } else {
        x
    };
    for kind in ["Sin", "Cos"] {
        let y = op(&mut g, kind, &[x], &[2, tokens, width], &[]);
        let z = op(&mut g, "Neg", &[y], &[2, tokens, width], &[]);
        g.add_output(z);
    }
    g
}

pub(super) fn offset_tables(second_rows: usize) -> (Graph, ValueId) {
    let (mut g, x, idx) = summed_mask();
    let pred = op(&mut g, "Cast", &[x], &[2, 3], &[("to", Attribute::Int(9))]);
    g.value_mut(pred).set_dtype(DataType::Bool);
    let columns = weight(&mut g, DataType::Int64, &[3], &[0i64, 1, 2]);
    let offsets = op(&mut g, "Sub", &[columns, idx], &[2, 3], &[]);
    g.value_mut(offsets).set_dtype(DataType::Int64);
    let hidden = weight(&mut g, DataType::Int64, &[], &[-1i64]);
    let ids = op(&mut g, "Where", &[pred, offsets, hidden], &[2, 3], &[]);
    g.value_mut(ids).set_dtype(DataType::Int64);
    for (i, rows) in [5, second_rows].into_iter().enumerate() {
        let data = (0..rows * 4)
            .map(|j| (j + 32 * i) as f32)
            .collect::<Vec<_>>();
        let table = weight(&mut g, DataType::Float32, &[1, rows, 4], &data);
        let shape = weight(&mut g, DataType::Int64, &[2], &[rows as i64, 4]);
        let matrix = op(&mut g, "Reshape", &[table, shape], &[rows, 4], &[]);
        let y = op(&mut g, "Gather", &[matrix, ids], &[2, 3, 4], &[]);
        g.add_output(y);
    }
    (g, ids)
}

pub(super) fn length_visibility() -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let lengths = g.create_value(DataType::Int64, static_shape([2]));
    g.add_input(lengths);
    let axis = weight(&mut g, DataType::Int64, &[1], &[-1i64]);
    let limit = op(&mut g, "Unsqueeze", &[lengths, axis], &[2, 1], &[]);
    g.value_mut(limit).set_dtype(DataType::Int64);
    let ids = weight(&mut g, DataType::Int64, &[4], &[-1i64, 0, 2048, 2049]);
    let mask = op(&mut g, "Less", &[ids, limit], &[2, 4], &[]);
    g.value_mut(mask).set_dtype(DataType::Bool);
    let y = op(
        &mut g,
        "Cast",
        &[mask],
        &[2, 4],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(y);
    let choose = weight(&mut g, DataType::Bool, &[4], &[1u8, 0, 0, 1]);
    let selected = op(&mut g, "Where", &[choose, limit, ids], &[2, 4], &[]);
    g.value_mut(selected).set_dtype(DataType::Int64);
    let tail = weight(&mut g, DataType::Int64, &[2, 1], &[7i64, 8]);
    let positions = op(
        &mut g,
        "Concat",
        &[selected, tail],
        &[2, 5],
        &[("axis", Attribute::Int(-1))],
    );
    g.value_mut(positions).set_dtype(DataType::Int64);
    let z = op(
        &mut g,
        "Cast",
        &[positions],
        &[2, 5],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(z);
    (g, ids, selected)
}

pub(super) fn round_trip_cast(rows: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([rows, 1024]));
    g.add_input(x);
    let x = op(&mut g, "Identity", &[x], &[rows, 1024], &[]);
    let t = op(
        &mut g,
        "Cast",
        &[x],
        &[rows, 1024],
        &[("to", Attribute::Int(16))],
    );
    g.value_mut(t).set_dtype(DataType::BFloat16);
    let y = op(
        &mut g,
        "Cast",
        &[t],
        &[rows, 1024],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(y);
    g
}

pub(super) fn feed_cast(g: &mut Graph, x: ValueId, y: ValueId) {
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(g.value(y).dtype().to_onnx().into()),
    );
    g.insert_node(cast);
}

pub(super) fn truncated_coordinates(fourier: bool) -> (Graph, ValueId) {
    let mut g = if fourier {
        fourier_rows(false, Some(false), 4, false)
    } else {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let coord = g.create_value(DataType::Float32, static_shape([4]));
        g.add_input(coord);
        let neg = op(&mut g, "Neg", &[coord], &[4], &[]);
        g.add_output(neg);
        g
    };
    let coord = g.inputs()[0];
    let input = g.create_value(DataType::Float32, static_shape([4]));
    g.set_inputs(vec![input]);
    let integer = g.create_value(DataType::Int64, static_shape([4]));
    feed_cast(&mut g, input, integer);
    feed_cast(&mut g, integer, coord);
    let neg = op(&mut g, "Neg", &[input], &[4], &[]);
    g.add_output(neg);
    (g, integer)
}
