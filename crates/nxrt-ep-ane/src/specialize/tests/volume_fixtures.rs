use super::*;

pub(super) fn lifted_mask() -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 2]));
    g.add_input(x);
    let axes = weight(&mut g, DataType::Int64, &[2], &[1i64, -2]);
    let shape = [2, 1, 1, 2];
    let view = op(&mut g, "Unsqueeze", &[x, axes], &shape, &[]);
    let m = g.create_value(DataType::Bool, static_shape(shape));
    feed_cast(&mut g, view, m);
    let a = weight(&mut g, DataType::Float32, &shape, &[2f32; 4]);
    let b = weight(&mut g, DataType::Float32, &[1], &[-1f32]);
    let y = op(&mut g, "Where", &[m, a, b], &shape, &[]);
    g.add_output(y);
    (g, axes)
}

pub(super) fn gathered_filter(last: i64) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 3, 2]));
    g.add_input(x);
    let w = weight(
        &mut g,
        DataType::Float32,
        &[2, 2, 2],
        &[1f32, 2., 3., 4., 5., 6., 7., 8.],
    );
    let ids = weight(&mut g, DataType::Int64, &[3], &[-1i64, 0, last]);
    let taps = op(
        &mut g,
        "Gather",
        &[w, ids],
        &[2, 2, 3],
        &[("axis", Attribute::Int(-1))],
    );
    let axis = weight(&mut g, DataType::Int64, &[1], &[3i64]);
    let filter = op(&mut g, "Unsqueeze", &[taps, axis], &[2, 2, 3, 1], &[]);
    let y = op(&mut g, "Conv", &[x, filter], &[1, 2, 1, 2], &[]);
    g.add_output(y);
    (g, ids)
}

pub(super) fn batch_views(perm: &[i64], join: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 3, 2]));
    g.add_input(x);
    let axes = weight(&mut g, DataType::Int64, &[2], &[0i64, 4]);
    let expanded = op(&mut g, "Unsqueeze", &[x, axes], &[1, 2, 3, 2, 1], &[]);
    let t = op(
        &mut g,
        "Transpose",
        &[expanded],
        &[1, 3, 2, 2, 1],
        &[("perm", Attribute::Ints(perm.to_vec()))],
    );
    let sizes = weight(&mut g, DataType::Int64, &[2], &[1i64, 1]);
    let outputs = [0, 1].map(|_| g.create_value(DataType::Float32, static_shape([1, 3, 1, 2, 1])));
    let mut split = Node::new(
        NodeId(0),
        "Split",
        vec![Some(t), Some(sizes)],
        outputs.to_vec(),
    );
    split.attributes.insert("axis".into(), Attribute::Int(-3));
    g.insert_node(split);
    let joined = op(
        &mut g,
        "Concat",
        &[outputs[1], outputs[0]],
        &[1, 3, 2, 2, 1],
        &[("axis", Attribute::Int(join))],
    );
    let sum = op(&mut g, "Sub", &[joined, t], &[1, 3, 2, 2, 1], &[]);
    let shape = weight(&mut g, DataType::Int64, &[2], &[3i64, 4]);
    let y = op(&mut g, "Reshape", &[sum, shape], &[3, 4], &[]);
    g.add_output(y);
    g
}

pub(super) fn prefix_scatter(width: usize, channels: usize) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let count = 2 * width;
    let updates = g.create_value(DataType::Float32, static_shape([count, channels]));
    let mask = g.create_value(DataType::Bool, static_shape([2, width]));
    g.set_inputs(vec![updates, mask]);
    let src = g.create_value(DataType::Float32, static_shape([2, width]));
    feed_cast(&mut g, mask, src);
    let cast = g.create_value(DataType::Int64, static_shape([2, width]));
    feed_cast(&mut g, src, cast);
    let axis = weight(&mut g, DataType::Int64, &[], &[1i64]);
    let axis_vec = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let batch = weight(&mut g, DataType::Int64, &[2], &[0i64, width as i64]);
    let shape = weight(&mut g, DataType::Int64, &[3], &[2i64, 1, 1]);
    let flat = weight(&mut g, DataType::Int64, &[2], &[count as i64, 1]);
    let size = weight(
        &mut g,
        DataType::Int64,
        &[2],
        &[count as i64, channels as i64],
    );
    let mut integer = |kind: &str, args: &[ValueId], dims: &[usize]| {
        let y = g.create_value(DataType::Int64, static_shape(dims.iter().copied()));
        let mut n = Node::new(
            NodeId(0),
            kind,
            args.iter().copied().map(Some).collect(),
            vec![y],
        );
        if kind == "CumSum" {
            n.attributes.insert("exclusive".into(), Attribute::Int(1));
        }
        g.insert_node(n);
        y
    };
    let sum = integer("CumSum", &[cast, axis], &[2, width]);
    let lifted = integer("Unsqueeze", &[sum, axis_vec], &[2, 1, width]);
    let offsets = integer("Reshape", &[batch, shape], &[2, 1, 1]);
    let dest = integer("Add", &[lifted, offsets], &[2, 1, width]);
    let ids = integer("Reshape", &[dest, flat], &[count, 1]);
    let zero = op(&mut g, "ConstantOfShape", &[size], &[count, channels], &[]);
    let y = op(
        &mut g,
        "ScatterND",
        &[zero, ids, updates],
        &[count, channels],
        &[("reduction", Attribute::String(b"add".to_vec()))],
    );
    g.add_output(y);
    (g, batch)
}

pub(super) fn sorted_mass_graph(axis: i64, k: i64) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [1, 2, 1, 4];
    let x = g.create_value(DataType::Float32, static_shape([2, 2, 4]));
    g.add_input(x);
    let view = weight(&mut g, DataType::Int64, &[5], &[1i64, 2, 1, 2, 4]);
    let x = op(&mut g, "Reshape", &[x, view], &[1, 2, 1, 2, 4], &[]);
    let axes = weight(&mut g, DataType::Int64, &[1], &[axis]);
    let x = op(
        &mut g,
        "ReduceMean",
        &[x, axes],
        &shape,
        &[("keepdims", Attribute::Int(0))],
    );
    let x = op(&mut g, "Softmax", &[x], &shape, &[]);
    let count = weight(&mut g, DataType::Int64, &[1], &[k]);
    let sorted = g.create_value(DataType::Float32, static_shape(shape));
    let ids = g.create_value(DataType::Int64, static_shape(shape));
    let mut top = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(x), Some(count)],
        vec![sorted, ids],
    );
    top.attributes.insert("largest".into(), Attribute::Int(0));
    g.insert_node(top);
    let last = weight(&mut g, DataType::Int64, &[], &[-1i64]);
    let sum = op(&mut g, "CumSum", &[sorted, last], &shape, &[]);
    let mass = op(
        &mut g,
        "ScatterElements",
        &[x, ids, sum],
        &shape,
        &[("axis", Attribute::Int(-1))],
    );
    let cutoff = weight(&mut g, DataType::Float32, &[], &[0.5f32]);
    let keep = op(&mut g, "GreaterOrEqual", &[mass, cutoff], &shape, &[]);
    let ones = weight(&mut g, DataType::Bool, &[1; 6], &[1u8]);
    let bits = weight(&mut g, DataType::Bool, &[1, 1, 1, 1, 1, 4], &[1u8, 0, 0, 0]);
    let window = op(&mut g, "And", &[ones, bits], &[1, 1, 1, 1, 1, 4], &[]);
    let flat = weight(&mut g, DataType::Int64, &[1], &[4i64]);
    let mask = op(&mut g, "Reshape", &[window, flat], &[4], &[]);
    let visible = op(&mut g, "Or", &[keep, mask], &shape, &[]);
    for id in [keep, window, mask, visible] {
        g.value_mut(id).set_dtype(DataType::Bool);
    }
    let zero = weight(&mut g, DataType::Float32, &[], &[0f32]);
    let y = op(&mut g, "Where", &[visible, mass, zero], &shape, &[]);
    g.set_outputs(vec![mass, y]);
    (g, ids, sum)
}

pub(super) fn expert_slots(k: usize) -> (Graph, ValueId, ValueId) {
    use DataType::{Bool, Float32, Int64};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(Float32, static_shape([2, 4]));
    let scores = g.create_value(Float32, static_shape([2, 3]));
    g.set_inputs(vec![x, scores]);
    let zero = weight(&mut g, Int64, &[1], &[0i64]);
    let one = weight(&mut g, Int64, &[1], &[1i64]);
    let count = weight(&mut g, Int64, &[1], &[k as i64]);
    let v = g.create_value(Float32, static_shape([2, k]));
    let ids = g.create_value(Int64, static_shape([2, k]));
    g.insert_node(Node::new(
        NodeId(0),
        "TopK",
        vec![Some(scores), Some(count)],
        vec![v, ids],
    ));
    let flat = weight(&mut g, Int64, &[1], &[-1i64]);
    let ids = op(&mut g, "Reshape", &[ids, flat], &[2 * k], &[]);
    g.value_mut(ids).set_dtype(Int64);
    let mut positions = vec![];
    let mut updates = vec![];
    for i in 0..3 {
        let len = nxrt_ir::Dim::Symbolic(g.intern_symbol(&format!("routed_{i}")));
        let index = weight(&mut g, Int64, &[], &[i as i64]);
        let eq = op(&mut g, "Equal", &[ids, index], &[2 * k], &[]);
        let nz = op(&mut g, "NonZero", &[eq], &[1, 1], &[]);
        g.value_mut(nz).set_dim(1, len);
        let slots = op(&mut g, "Squeeze", &[nz, zero], &[1], &[]);
        let tokens = op(&mut g, "Div", &[slots, count], &[1], &[]);
        let rows = op(&mut g, "Gather", &[x, tokens], &[1, 4], &[]);
        let data = op(&mut g, "Unsqueeze", &[rows, one], &[1, 1, 4], &[]);
        let size = op(&mut g, "Shape", &[slots], &[1], &[]);
        let used = op(&mut g, "Greater", &[size, zero], &[1], &[]);
        let active = op(&mut g, "Cast", &[used], &[1], &[("to", Attribute::Int(7))]);
        for id in [nz, slots, tokens, size, active] {
            g.value_mut(id).set_dtype(Int64);
        }
        for id in [eq, used] {
            g.value_mut(id).set_dtype(Bool);
        }
        let project = |g: &mut Graph, source, factor| {
            let mut values = [0f32; 16];
            for j in 0..4 {
                values[5 * j] = factor;
            }
            let w = weight(g, Float32, &[4, 4], &values);
            let bank = op(g, "Unsqueeze", &[w, zero], &[1, 4, 4], &[]);
            let view = op(g, "Slice", &[bank, zero, active, zero], &[1, 4, 4], &[]);
            let matrix = op(
                g,
                "Transpose",
                &[view],
                &[1, 4, 4],
                &[("perm", Attribute::Ints(vec![0, 2, 1]))],
            );
            let y = op(g, "MatMul", &[source, matrix], &[1, 1, 4], &[]);
            g.value_mut(y).set_dim(0, len);
            y
        };
        let gate = project(&mut g, data, 1.);
        let up = project(&mut g, data, 0.5);
        let product = op(&mut g, "SwiGLU", &[gate, up], &[1, 1, 4], &[]);
        let down = project(&mut g, product, (i + 1) as f32);
        let y = op(&mut g, "Squeeze", &[down, one], &[1, 4], &[]);
        for id in [slots, tokens, rows, data, product, y] {
            g.value_mut(id).set_dim(0, len);
        }
        positions.push(slots);
        updates.push(y);
    }
    let axis = [("axis", Attribute::Int(0))];
    let order = op(&mut g, "Concat", &positions, &[2 * k], &axis);
    let indices = op(&mut g, "Unsqueeze", &[order, one], &[2 * k, 1], &[]);
    for id in [order, indices] {
        g.value_mut(id).set_dtype(Int64);
    }
    let data = op(&mut g, "Concat", &updates, &[2 * k, 4], &axis);
    let base = weight(&mut g, Float32, &[2 * k, 4], &vec![10f32; 8 * k]);
    let out = op(
        &mut g,
        "ScatterND",
        &[base, indices, data],
        &[2 * k, 4],
        &[],
    );
    g.add_output(out);
    (g, positions[0], order)
}

pub(super) fn routed_rows(rows: usize, step: i64) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let scores = g.create_value(DataType::Float32, static_shape([2, 2, 3]));
    let table = g.create_value(DataType::Float32, static_shape([rows, 2]));
    g.set_inputs(vec![scores, table]);
    let k = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let v = g.create_value(DataType::Float32, static_shape([2, 2, 1]));
    let i = g.create_value(DataType::Int64, static_shape([2, 2, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        "TopK",
        vec![Some(scores), Some(k)],
        vec![v, i],
    ));
    let range = [0, step * 2, step].map(|s| weight(&mut g, DataType::Int64, &[], &[s]));
    let shape = weight(&mut g, DataType::Int64, &[3], &[2i64, 1, 1]);
    let flat = weight(&mut g, DataType::Int64, &[1], &[4i64]);
    let column = weight(&mut g, DataType::Int64, &[2], &[4i64, 1]);
    let mut int = |kind: &str, args: &[ValueId], shape: &[usize]| {
        let y = g.create_value(DataType::Int64, static_shape(shape.iter().copied()));
        g.insert_node(Node::new(
            NodeId(0),
            kind,
            args.iter().copied().map(Some).collect(),
            vec![y],
        ));
        y
    };
    let offsets = int("Range", &range, &[2]);
    let offsets = int("Reshape", &[offsets, shape], &[2, 1, 1]);
    let ids = int("Add", &[i, offsets], &[2, 2, 1]);
    let index = int("Reshape", &[ids, flat], &[4]);
    let dest = int("Reshape", &[ids, column], &[4, 1]);
    let selected = op(&mut g, "Gather", &[table, index], &[4, 2], &[]);
    let sum = op(
        &mut g,
        "ScatterND",
        &[table, dest, selected],
        &[rows, 2],
        &[("reduction", Attribute::String(b"add".to_vec()))],
    );
    let size = weight(&mut g, DataType::Int64, &[1], &[rows as i64]);
    let zero = op(&mut g, "ConstantOfShape", &[size], &[rows], &[]);
    let updates = op(&mut g, "Reshape", &[v, flat], &[4], &[]);
    let totals = op(
        &mut g,
        "ScatterND",
        &[zero, dest, updates],
        &[rows],
        &[("reduction", Attribute::String(b"add".to_vec()))],
    );
    let gathered = op(&mut g, "Gather", &[totals, index], &[4], &[]);
    let matrices = weight(&mut g, DataType::Float32, &[2, 1, 2], &[1f32, 2., 3., 4.]);
    let projected = op(&mut g, "MatMul", &[v, matrices], &[2, 2, 2], &[]);
    g.add_output(v);
    g.add_output(selected);
    g.add_output(sum);
    g.add_output(gathered);
    g.add_output(projected);
    (g, k, i)
}

pub(super) fn transformed_filters(reverse: bool) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, 2, 2]));
    g.add_input(x);
    let raw = weight(&mut g, DataType::Float16, &[1; 4], &[0x3800u16]);
    let w = op(
        &mut g,
        "Cast",
        &[raw],
        &[1; 4],
        &[("to", Attribute::Int(1))],
    );
    let scale = weight(&mut g, DataType::Float32, &[], &[4f32]);
    let args = if reverse { [scale, w] } else { [w, scale] };
    let scaled = op(&mut g, "Mul", &args, &[1; 4], &[]);
    let a = op(&mut g, "Conv", &[x, scaled], &[1, 1, 2, 2], &[]);
    let row = weight(&mut g, DataType::Float32, &[1; 4], &[-1f32]);
    let shape = weight(&mut g, DataType::Int64, &[4], &[2i64, 1, 1, 1]);
    let expanded = op(&mut g, "Expand", &[row, shape], &[2, 1, 1, 1], &[]);
    let y = op(&mut g, "Conv", &[a, expanded], &[1, 2, 2, 2], &[]);
    g.add_output(y);
    (g, scale, row)
}

pub(super) fn widened_temporal_filter() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, 4]));
    g.add_input(x);
    let raw = weight(&mut g, DataType::Float16, &[1, 1, 2], &[0x3c00u16, 0x3800]);
    let w = op(
        &mut g,
        "Cast",
        &[raw],
        &[1, 1, 2],
        &[("to", Attribute::Int(1))],
    );
    let y = op(&mut g, "Conv", &[x, w], &[1, 1, 3], &[]);
    g.add_output(y);
    g
}

pub(super) fn norm_selector(kind: &str, reverse: bool) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2]));
    g.add_input(x);
    let norm = op(&mut g, "ReduceL2", &[x], &[1, 1], &[]);
    let threshold = weight(&mut g, DataType::Float32, &[1, 1], &[5f32]);
    let pred = g.create_value(DataType::Bool, static_shape([1, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        kind,
        if reverse {
            vec![Some(threshold), Some(norm)]
        } else {
            vec![Some(norm), Some(threshold)]
        },
        vec![pred],
    ));
    let square = op(&mut g, "ReduceSumSquare", &[x], &[1, 1], &[]);
    let y = op(&mut g, "Where", &[pred, square, norm], &[1, 1], &[]);
    g.add_output(y);
    let mask = op(
        &mut g,
        "Cast",
        &[pred],
        &[1, 1],
        &[("to", Attribute::Int(DataType::Float32.to_onnx().into()))],
    );
    g.add_output(mask);
    (g, pred)
}

pub(super) fn normalized_audio_filter(
    stride: usize,
    storage: DataType,
    axes: &[i64],
) -> (Graph, [ValueId; 3]) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let transpose = stride > 1;
    let n = if transpose { 2 } else { 8 };
    let x = g.create_value(f, static_shape([1, if transpose { 2 } else { 1 }, n]));
    g.add_input(x);
    let mut parameter = |shape: &[usize], values: &[f32]| {
        let raw = match storage {
            DataType::Float16 => weight(
                &mut g,
                storage,
                shape,
                &values
                    .iter()
                    .map(|&v| f16::from_f32(v).to_bits())
                    .collect::<Vec<_>>(),
            ),
            DataType::BFloat16 => weight(
                &mut g,
                storage,
                shape,
                &values
                    .iter()
                    .map(|&v| half::bf16::from_f32(v).to_bits())
                    .collect::<Vec<_>>(),
            ),
            _ => weight(&mut g, storage, shape, values),
        };
        let value = if storage == f {
            raw
        } else {
            op(&mut g, "Cast", &[raw], shape, &[("to", Attribute::Int(1))])
        };
        (raw, value)
    };
    let shape = [2, 1, 6];
    let (v, w) = parameter(&shape, &[3., 0., 0., 0., 4., 0., 0., 4., 0., 0., 0., 3.]);
    let (gain, magnitude) = parameter(&[2, 1, 1], &[5., -10.]);
    let ax = weight(&mut g, DataType::Int64, &[axes.len()], axes);
    let norm = op(&mut g, "ReduceL2", &[w, ax], &[2, 1, 1], &[]);
    let scale = op(&mut g, "Div", &[magnitude, norm], &[2, 1, 1], &[]);
    let args = if transpose { [scale, w] } else { [w, scale] };
    let filter = op(&mut g, "Mul", &args, &shape, &[]);
    let y = if transpose {
        let bias = weight(&mut g, f, &[1], &[0.5f32]);
        op(
            &mut g,
            "ConvTranspose",
            &[x, filter, bias],
            &[1, 1, stride + 2],
            &[
                ("strides", Attribute::Ints(vec![stride as i64])),
                ("pads", Attribute::Ints(vec![2, 2])),
            ],
        )
    } else {
        op(&mut g, "Conv", &[x, filter], &[1, 2, 3], &[])
    };
    g.add_output(y);
    (g, [v, gain, ax])
}

pub(super) fn integer_ratio_graph() -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let count = g.create_value(DataType::Int64, static_shape([]));
    g.add_input(count);
    let x = op(&mut g, "Cast", &[count], &[], &[("to", Attribute::Int(1))]);
    let divisor = weight(&mut g, DataType::Float32, &[], &[44100f32]);
    let ratio = op(&mut g, "Div", &[x, divisor], &[], &[]);
    let min = weight(&mut g, DataType::Float32, &[], &[0f32]);
    let max = weight(&mut g, DataType::Float32, &[], &[60f32]);
    let clipped = op(&mut g, "Clip", &[ratio, min, max], &[], &[]);
    let unit = op(&mut g, "Div", &[clipped, max], &[], &[]);
    let v = weight(&mut g, DataType::Float32, &[2], &[2f32, 4.]);
    let y = op(&mut g, "Mul", &[v, unit], &[2], &[]);
    g.add_output(y);
    (g, divisor)
}

pub(super) fn scalar_predicate_graph() -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let input = g.create_value(DataType::Float32, static_shape([2, 2]));
    let flag = g.create_value(DataType::Bool, static_shape([]));
    g.set_inputs(vec![input, flag]);
    let rows = weight(&mut g, DataType::Bool, &[2], &[0u8, 1]);
    let keep = g.create_value(DataType::Bool, static_shape([2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Or",
        vec![Some(flag), Some(rows)],
        vec![keep],
    ));
    let shape = weight(&mut g, DataType::Int64, &[2], &[2i64, 1]);
    let mask = g.create_value(DataType::Bool, static_shape([2, 1]));
    g.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(keep), Some(shape)],
        vec![mask],
    ));
    let zero = weight(&mut g, DataType::Float32, &[], &[0f32]);
    let y = op(&mut g, "Where", &[mask, input, zero], &[2, 2], &[]);
    g.add_output(y);
    (g, shape)
}

pub(super) fn projected_scores(batch: usize, bias: bool, heads: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [batch, 5, 8];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let mut data = [0f32; 64];
    for i in 0..8 {
        data[i * 8 + 7 - i] = 1.;
    }
    let w = weight(&mut g, DataType::Float32, &[8, 8], &data);
    let y = op(
        &mut g,
        "Gemm",
        &[x, w],
        &shape,
        &[("transB", Attribute::Int(1))],
    );
    let y = if bias {
        let b = weight(&mut g, DataType::Float32, &[8], &[0.5f32; 8]);
        op(&mut g, "Add", &[y, b], &shape, &[])
    } else {
        y
    };
    if !heads {
        g.add_output(y);
        return g;
    }
    let dims = weight(&mut g, DataType::Int64, &[4], &[batch as i64, 5, 2, 4]);
    let y = op(&mut g, "Reshape", &[y, dims], &[batch, 5, 2, 4], &[]);
    let q = op(
        &mut g,
        "Transpose",
        &[y],
        &[batch, 2, 5, 4],
        &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    );
    let k = op(
        &mut g,
        "Transpose",
        &[q],
        &[batch, 2, 4, 5],
        &[("perm", Attribute::Ints(vec![0, 1, 3, 2]))],
    );
    let scores = op(&mut g, "MatMul", &[q, k], &[batch, 2, 5, 5], &[]);
    g.add_output(scores);
    g
}

pub(super) fn packed_scores(batch: usize, slot: usize) -> Graph {
    let mut g = projected_scores(batch, true, false);
    let projected = g.outputs()[0];
    g.remove_output(0);
    let shape = [batch, 5, 8];
    let other = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(other);
    let mut args = [other; 3];
    args[slot] = projected;
    let y = op(
        &mut g,
        "Attention",
        &args,
        &shape,
        &[
            ("q_num_heads", Attribute::Int(2)),
            ("kv_num_heads", Attribute::Int(2)),
        ],
    );
    g.add_output(y);
    g
}

pub(super) fn volume_conv_graph(t: usize, k: usize, spatial: usize) -> Graph {
    temporal_conv_graph(t, k, spatial, 0)
}

pub(super) fn temporal_conv_graph(t: usize, k: usize, spatial: usize, front: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, t, 3, 4]));
    g.add_input(x);
    let mut data = vec![0f32; 3 * 2 * k * spatial * spatial];
    for out in 0..3 {
        let channel = out % 2;
        let tap = out % k;
        data[(((out * 2 + channel) * k + tap) * spatial + spatial / 2) * spatial + out % spatial] =
            1.;
    }
    let w = weight(
        &mut g,
        DataType::Float32,
        &[3, 2, k, spatial, spatial],
        &data,
    );
    let bias = weight(&mut g, DataType::Float32, &[3], &[0f32, 1., 2.]);
    let p = (spatial / 2) as i64;
    let out = op(
        &mut g,
        "Conv",
        &[x, w, bias],
        &[1, 3, t + front - k + 1, 3, 4],
        &[("pads", Attribute::Ints(vec![front as i64, p, p, 0, p, p]))],
    );
    g.add_output(out);
    g
}

pub(super) const VOLUME_CONV_CASES: [(usize, usize, usize, usize); 7] = [
    (3, 3, 3, 0),
    (5, 3, 3, 0),
    (4, 1, 1, 0),
    (4, 2, 1, 0),
    (1, 3, 3, 2),
    (2, 3, 1, 2),
    (5, 3, 3, 2),
];

pub(super) fn volume_norm_graph(axis: i64, keep: i64) -> Graph {
    let mut g = volume_conv_graph(3, 1, 1);
    let x = g.outputs()[0];
    let axes = weight(&mut g, DataType::Int64, &[1], &[axis]);
    let norm = op(
        &mut g,
        "ReduceL2",
        &[x, axes],
        &[1, 1, 3, 3, 4],
        &[("keepdims", Attribute::Int(keep))],
    );
    g.set_outputs(vec![norm]);
    g
}

pub(super) fn channel_unit_graph(floor: f32) -> Graph {
    let mut g = volume_norm_graph(1, 1);
    let norm = g.outputs()[0];
    let x = g.node(g.value(norm).producer().unwrap()).inputs()[0].unwrap();
    let eps = weight(&mut g, DataType::Float32, &[], &[floor]);
    let denom = op(&mut g, "Max", &[norm, eps], &[1, 1, 3, 3, 4], &[]);
    let unit = op(&mut g, "Div", &[x, denom], &[1, 3, 3, 3, 4], &[]);
    let scale = weight(&mut g, DataType::Float32, &[], &[2f32]);
    let scaled = op(&mut g, "Mul", &[unit, scale], &[1, 3, 3, 3, 4], &[]);
    let gamma = weight(
        &mut g,
        DataType::Float32,
        &[3, 1, 1, 1],
        &[0.5f32, -0.5, 0.25],
    );
    let gain = op(&mut g, "Mul", &[scaled, gamma], &[1, 3, 3, 3, 4], &[]);
    g.set_outputs(vec![gain]);
    g
}

pub(super) fn temporal_phase_graph() -> Graph {
    let mut g = volume_conv_graph(4, 1, 1);
    let x = g.outputs()[0];
    let split = weight(&mut g, DataType::Int64, &[5], &[2i64, 3, 2, 3, 4]);
    let y = op(&mut g, "Reshape", &[x, split], &[2, 3, 2, 3, 4], &[]);
    let y = op(
        &mut g,
        "Transpose",
        &[y],
        &[3, 2, 2, 3, 4],
        &[("perm", Attribute::Ints(vec![1, 2, 0, 3, 4]))],
    );
    let join = weight(&mut g, DataType::Int64, &[5], &[1i64, 3, 4, 3, 4]);
    let y = op(&mut g, "Reshape", &[y, join], &[1, 3, 4, 3, 4], &[]);
    let z = op(
        &mut g,
        "Concat",
        &[x, y],
        &[1, 3, 8, 3, 4],
        &[("axis", Attribute::Int(2))],
    );
    let floor = weight(&mut g, DataType::Float32, &[], &[5f32]);
    let ceiling = weight(&mut g, DataType::Float32, &[], &[85f32]);
    let z = op(&mut g, "Clip", &[z, floor, ceiling], &[1, 3, 8, 3, 4], &[]);
    g.set_outputs(vec![z]);
    g
}

pub(super) fn volume_sampling_graph(frames: usize, indices: &[i64]) -> Graph {
    let mut g = volume_conv_graph(frames, 1, 1);
    let x = g.outputs()[0];
    let len = indices.len();
    let ids = weight(&mut g, DataType::Int64, &[len], indices);
    let y = op(
        &mut g,
        "Gather",
        &[x, ids],
        &[1, 3, len, 3, 4],
        &[("axis", Attribute::Int(2))],
    );
    let scales = weight(&mut g, DataType::Float32, &[2], &[2f32, 2.]);
    let out = g.create_value(DataType::Float32, static_shape([1, 3, len, 6, 8]));
    let mut resize = Node::new(
        NodeId(0),
        "Resize",
        vec![Some(y), None, Some(scales)],
        vec![out],
    );
    resize
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![3, 4]));
    resize.attributes.insert(
        "coordinate_transformation_mode".into(),
        Attribute::String(b"asymmetric".to_vec()),
    );
    resize
        .attributes
        .insert("nearest_mode".into(), Attribute::String(b"floor".to_vec()));
    g.insert_node(resize);
    g.set_outputs(vec![out]);
    g
}

pub(super) fn singleton_volume() -> Graph {
    let mut g = volume_conv_graph(3, 3, 3);
    let x = g.create_value(DataType::Float32, static_shape([1, 2, 1, 3, 4]));
    g.set_inputs(vec![x]);
    let widths = weight(
        &mut g,
        DataType::Int64,
        &[10],
        &[0i64, 0, 2, 0, 0, 0, 0, 0, 0, 0],
    );
    let padded = op(
        &mut g,
        "Pad",
        &[x, widths],
        &[1, 2, 3, 3, 4],
        &[("mode", Attribute::String(b"edge".to_vec()))],
    );
    let y = g.outputs()[0];
    g.replace_input(g.value(y).producer().unwrap(), 0, Some(padded));
    let scale = weight(&mut g, DataType::Float32, &[3], &[1f32; 3]);
    let bias = weight(&mut g, DataType::Float32, &[3], &[0f32; 3]);
    let normalized = op(
        &mut g,
        "GroupNormalization",
        &[y, scale, bias],
        &[1, 3, 1, 3, 4],
        &[("num_groups", Attribute::Int(3))],
    );
    g.set_outputs(vec![normalized]);
    g
}

pub(super) fn widened_matrix_gather(dtype: DataType, last: i64) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 2, 4]));
    g.add_input(x);
    let values = (0..12)
        .map(|v| half_bits(dtype, v as f32))
        .collect::<Vec<_>>();
    let table = weight(&mut g, dtype, &[3, 4], &values);
    let wide = op(
        &mut g,
        "Cast",
        &[table],
        &[3, 4],
        &[("to", Attribute::Int(DataType::Float32.to_onnx().into()))],
    );
    let ids = weight(&mut g, DataType::Int64, &[2, 2], &[-1, 0, 0, last]);
    let bias = op(&mut g, "Gather", &[wide, ids], &[2, 2, 4], &[]);
    let y = op(&mut g, "Add", &[x, bias], &[2, 2, 4], &[]);
    g.add_output(y);
    (g, table)
}

pub(super) fn volume_blend_graph(count: usize) -> Graph {
    let mut g = volume_conv_graph(3, 1, 1);
    let x = g.outputs()[0];
    let shape = [1, 3, 3, 3, 4];
    let channels = weight(&mut g, DataType::Float32, &[3, 1, 1, 1], &[1f32, 2., 4.]);
    let offset = op(&mut g, "Sub", &[x, channels], &shape, &[]);
    let delta = op(&mut g, "Sub", &[x, offset], &shape, &[]);
    let coeff = weight(
        &mut g,
        DataType::Float32,
        &[count, 1, 1],
        &[0f32, 0.25, 0.75][..count],
    );
    let weighted = op(&mut g, "Mul", &[delta, coeff], &shape, &[]);
    let output = op(&mut g, "Add", &[offset, weighted], &shape, &[]);
    g.set_outputs(vec![output]);
    g
}
