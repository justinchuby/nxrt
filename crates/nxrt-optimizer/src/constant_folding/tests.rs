use super::*;
use crate::DeadNodeElimination;
use nxrt_ir::{Node, NodeId};
use nxrt_loader::{Model, encode_model};

fn int64_tensor(dims: Vec<usize>, vals: &[i64]) -> TensorData {
    let mut data = Vec::new();
    for &v in vals {
        data.extend_from_slice(&v.to_le_bytes());
    }
    TensorData::from_raw(DataType::Int64, dims, data)
}

fn const_init(graph: &mut Graph, name: &str, dims: Vec<usize>, vals: &[i64]) -> ValueId {
    let shape = static_shape(dims.clone());
    let v = graph.create_named_value(name, DataType::Int64, shape);
    graph.set_initializer(v, WeightRef::Inline(int64_tensor(dims, vals).into()));
    v
}

fn log_indices(values: &[f32]) -> (Graph, ValueId, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let mut literal = |shape: Vec<usize>, v: &[f32]| {
        let id = g.create_value(DataType::Float32, static_shape(shape.clone()));
        let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(DataType::Float32, shape, bytes).into()),
        );
        id
    };
    let source = literal(vec![values.len()], values);
    let two = literal(vec![], &[2.]);
    let mut x = source;
    for (op, rhs) in [
        ("Div", true),
        ("Log", false),
        ("Mul", true),
        ("Floor", false),
        ("Add", true),
    ] {
        let y = g.create_value(DataType::Float32, static_shape([values.len()]));
        let mut args = vec![Some(x)];
        if rhs {
            args.push(Some(two));
        }
        g.insert_node(Node::new(NodeId(0), op, args, vec![y]));
        x = y;
    }
    let ids = g.create_value(DataType::Int64, static_shape([values.len()]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![ids]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(DataType::Int64.to_onnx().into()),
    );
    g.insert_node(cast);
    let matrix = g.create_value(DataType::Float32, static_shape([16, 8]));
    let selected = g.create_value(DataType::Float32, static_shape([values.len(), 8]));
    g.add_input(matrix);
    g.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(matrix), Some(ids)],
        vec![selected],
    ));
    g.add_output(selected);
    (g, source, ids)
}

fn scatter_case(dims: &[usize], coordinates: Option<&[i64]>) -> (Graph, ValueId, ValueId, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let data = graph.create_named_value(
        "data",
        DataType::Float32,
        static_shape(dims.iter().copied()),
    );
    let updates = graph.create_named_value(
        "updates",
        DataType::Float32,
        static_shape(dims.iter().copied()),
    );
    let out =
        graph.create_named_value("out", DataType::Float32, static_shape(dims.iter().copied()));
    let indices = coordinates.map(|coordinates| {
        const_init(
            &mut graph,
            "indices",
            dims.iter().copied().chain([dims.len()]).collect(),
            coordinates,
        )
    });
    graph.add_input(data);
    graph.add_input(updates);
    let scatter = graph.insert_node(Node::new(
        NodeId(0),
        "ScatterND",
        vec![Some(data), indices, Some(updates)],
        vec![out],
    ));
    (graph, out, updates, scatter)
}

fn scatter_overwrite_is_proven(graph: &Graph, scatter: NodeId) -> bool {
    let mut budget = MAX_SCATTER_COLUMN_CHECKS;
    full_scatter_overwrite(graph, graph.node(scatter), &mut budget).is_some()
}

fn scatter_coordinate_columns(width: usize) -> (Graph, NodeId, NodeId, ValueId) {
    let shape = [1, 1, width, width];
    let (mut graph, output, _, scatter) = scatter_case(&shape, None);
    let elements = width * width;
    let zero = vec![0; elements];
    let rows: Vec<_> = (0..elements).map(|row| (row / width) as i64).collect();
    let columns: Vec<_> = (0..elements).map(|row| (row % width) as i64).collect();
    let column_shape = vec![1, 1, width, width, 1];
    let zero = const_init(&mut graph, "zero", column_shape.clone(), &zero);
    let rows = const_init(&mut graph, "rows", column_shape.clone(), &rows);
    let columns = const_init(&mut graph, "columns", column_shape, &columns);
    let indices = graph.create_named_value(
        "grid",
        DataType::Int64,
        static_shape([1, 1, width, width, 4]),
    );
    let mut concat = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(zero), Some(zero), Some(rows), Some(columns)],
        vec![indices],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(-1));
    let concat = graph.insert_node(concat);
    graph.replace_input(scatter, 1, Some(indices));
    graph.add_output(output);
    (graph, scatter, concat, indices)
}

fn check_dense_static_mask_primitives(extent: usize) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let shape = const_init(
        &mut graph,
        "shape",
        vec![2],
        &[extent as i64, extent as i64],
    );
    let axes = const_init(&mut graph, "axes", vec![1], &[-1]);
    let axis_values: Vec<_> = (0..extent as i64).collect();
    let row = const_init(&mut graph, "row", vec![extent, 1], &axis_values);
    let column = const_init(&mut graph, "column", vec![extent], &axis_values);
    let add = |graph: &mut Graph, op, inputs: &[ValueId], dims, dtype| {
        let out = graph.create_named_value(op, dtype, dims);
        let node = Node::new(
            NodeId(0),
            op,
            inputs.iter().copied().map(Some).collect(),
            vec![out],
        );
        (graph.insert_node(node), out)
    };
    let (_, fill) = add(
        &mut graph,
        "ConstantOfShape",
        &[shape],
        static_shape([extent, extent]),
        DataType::Float32,
    );
    let (_, trilu) = add(
        &mut graph,
        "Trilu",
        &[fill],
        static_shape([extent, extent]),
        DataType::Float32,
    );
    let (_, condition) = add(
        &mut graph,
        "Greater",
        &[row, column],
        static_shape([extent, extent]),
        DataType::Bool,
    );
    let (cast_node, cast) = add(
        &mut graph,
        "Cast",
        &[condition],
        static_shape([extent, extent]),
        DataType::Float32,
    );
    graph.node_mut(cast_node).attributes_mut().insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Float32.to_onnx())),
    );
    let (_, expand) = add(
        &mut graph,
        "Expand",
        &[row, shape],
        static_shape([extent, extent]),
        DataType::Int64,
    );
    let (_, unsqueeze) = add(
        &mut graph,
        "Unsqueeze",
        &[expand, axes],
        static_shape([extent, extent, 1]),
        DataType::Int64,
    );
    let (arithmetic, sum) = add(
        &mut graph,
        "Add",
        &[row, column],
        static_shape([extent, extent]),
        DataType::Int64,
    );
    for output in [trilu, cast, unsqueeze, sum] {
        graph.add_output(output);
    }

    ConstantFolding
        .run(&mut graph, &PassContext::new())
        .unwrap();
    assert!(graph.try_node(arithmetic).is_some());
    let triangular = inline_const(&graph, trilu).unwrap();
    assert_eq!(triangular.data.len(), extent * extent * 4);
    let mask = read_vec_le::<f32>(&inline_const(&graph, cast).unwrap().data).unwrap();
    assert_eq!(&mask[extent - 1..extent + 2], &[0.0, 1.0, 0.0]);
    let coordinates = read_i64(inline_const(&graph, unsqueeze).unwrap()).unwrap();
    assert_eq!(&coordinates[extent - 1..extent + 2], &[0, 1, 1]);
    assert!(graph.validate().is_ok());
}

fn run_reference_ascending_fixpoint(graph: &mut Graph) {
    loop {
        let mut changed = false;
        let node_ids: Vec<NodeId> = graph.nodes().keys().collect();
        for nid in node_ids {
            if !graph.nodes().contains(nid) {
                continue;
            }
            let node = graph.node(nid).clone();
            if !matches!(node.domain(), "" | "ai.onnx") || node.outputs().len() != 1 {
                continue;
            }
            let Some(out) = node.outputs()[0] else {
                continue;
            };
            let folded = fold_node(graph, &node, &mut 0);
            let Some(tensor) = folded else { continue };
            let needed = graph.outputs().contains(&out)
                || graph.try_value(out).is_some_and(|_| graph.has_uses(out));
            if !needed {
                continue;
            }

            graph.remove_node(nid);
            if graph.try_value(out).is_some() {
                let dims = tensor.dims.clone();
                let dtype = tensor.dtype;
                let mut v = graph.value_mut(out);
                v.set_dtype(dtype);
                v.set_shape(static_shape(dims));
                graph.set_initializer(out, WeightRef::Inline(tensor.into()));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn serialized(graph: &Graph) -> Vec<u8> {
    encode_model(&Model::new(graph)).expect("serialize graph")
}

fn schedule_sensitive_chain() -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let init = const_init(&mut g, "init", vec![1], &[2]);
    let a = g.create_named_value("a", DataType::Int64, static_shape([1]));
    let b = g.create_named_value("b", DataType::Int64, static_shape([1]));
    let out = g.create_named_value("out", DataType::Int64, static_shape([1]));

    let mut constant = Node::new(NodeId(0), "Constant", vec![], vec![a]);
    constant.attributes.insert(
        "value".into(),
        Attribute::Tensor(int64_tensor(vec![1], &[3])),
    );
    g.insert_node(constant);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(init)],
        vec![b],
    ));
    g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(b)], vec![out]));
    g.add_output(out);
    (g, out)
}

fn seeded_dag(mut seed: u64, nodes: usize) -> Graph {
    fn next(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *seed
    }

    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let init = const_init(&mut g, "init", vec![1], &[1]);
    let values: Vec<ValueId> = (0..nodes)
        .map(|i| g.create_named_value(format!("v{i}"), DataType::Int64, static_shape([1])))
        .collect();
    let mut definitions = Vec::with_capacity(nodes);
    for i in 0..nodes {
        let mut node = if i == 0 || next(&mut seed).is_multiple_of(4) {
            let mut constant = Node::new(NodeId(0), "Constant", vec![], vec![values[i]]);
            constant.attributes.insert(
                "value".into(),
                Attribute::Tensor(int64_tensor(vec![1], &[(next(&mut seed) % 8) as i64])),
            );
            constant
        } else if next(&mut seed).is_multiple_of(3) {
            let input = values[(next(&mut seed) as usize) % i];
            Node::new(NodeId(0), "Shape", vec![Some(input)], vec![values[i]])
        } else {
            let pick_input = |seed: &mut u64| {
                if next(seed).is_multiple_of(4) {
                    init
                } else {
                    values[(next(seed) as usize) % i]
                }
            };
            Node::new(
                NodeId(0),
                "Add",
                vec![Some(pick_input(&mut seed)), Some(pick_input(&mut seed))],
                vec![values[i]],
            )
        };
        node.name = format!("node_{i}");
        definitions.push(node);
    }

    let mut order: Vec<usize> = (0..nodes).collect();
    for i in (1..nodes).rev() {
        order.swap(i, (next(&mut seed) as usize) % (i + 1));
    }
    for index in order {
        g.insert_node(definitions[index].clone());
    }
    for (i, &value) in values.iter().enumerate() {
        if i + 1 == nodes || (i > nodes / 2 && next(&mut seed).is_multiple_of(11)) {
            g.add_output(value);
        }
    }
    g
}

fn constant_chain(nodes: usize, reverse_node_ids: bool) -> (Graph, ValueId) {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let zero = const_init(&mut g, "zero", vec![1], &[0]);
    let one = const_init(&mut g, "one", vec![1], &[1]);
    let mut values = Vec::with_capacity(nodes + 1);
    values.push(zero);
    for _ in 0..nodes {
        values.push(g.create_value(DataType::Int64, static_shape([1])));
    }

    if reverse_node_ids {
        for i in (1..=nodes).rev() {
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(values[i - 1]), Some(one)],
                vec![values[i]],
            ));
        }
    } else {
        for i in 1..=nodes {
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(values[i - 1]), Some(one)],
                vec![values[i]],
            ));
        }
    }

    let out = values[nodes];
    g.add_output(out);
    (g, out)
}

fn raw_const_init(
    graph: &mut Graph,
    name: &str,
    dtype: DataType,
    dims: Vec<usize>,
    data: Vec<u8>,
) -> ValueId {
    let shape = static_shape(dims.clone());
    let v = graph.create_named_value(name, dtype, shape);
    graph.set_initializer(
        v,
        WeightRef::Inline(TensorData::from_raw(dtype, dims, data).into()),
    );
    v
}

fn ints_attr_node(op_type: &str, inputs: Vec<Option<ValueId>>, outputs: Vec<ValueId>) -> Node {
    Node::new(NodeId(0), op_type, inputs, outputs)
}

mod concat;
mod constants;
mod indices;
mod ordering;
mod scatter;
