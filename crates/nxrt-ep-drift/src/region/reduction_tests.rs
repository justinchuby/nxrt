use super::*;
use nxrt_ir::{TensorData, WeightRef, static_shape};

#[test]
fn compact_selection_stays_on_host_unless_connected_to_more_work() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let a = g.create_value(DataType::Float32, static_shape([2, 1]));
    let b = g.create_value(DataType::Float32, static_shape([1, 3]));
    let test = g.create_value(DataType::Bool, static_shape([2, 3]));
    let result = g.create_value(DataType::Float32, static_shape([2, 3]));
    g.add_input(a);
    g.add_input(b);
    g.add_output(result);
    g.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(a), Some(b)],
        vec![test],
    ));
    g.insert_node(Node::new(
        NodeId(1),
        "Where",
        vec![Some(test), Some(a), Some(b)],
        vec![result],
    ));
    FuseCompareSelect.run(&mut g, &PassContext::new()).unwrap();
    assert_eq!(g.num_nodes(), 2);
    let extra = g.create_value(DataType::Float32, static_shape([2, 3]));
    g.add_output(extra);
    g.insert_node(Node::new(
        NodeId(2),
        "Relu",
        vec![Some(result)],
        vec![extra],
    ));
    crate::drift::rewrite::controlled(&FuseCompareSelect, &mut g);
    assert_eq!(
        g.node(g.value(result).producer().unwrap()).op_type,
        COMPARE_SELECT
    );
}

#[test]
fn region_header_uses_imported_revision_and_closed_attribute_set() {
    let mut n = Node::new(NodeId(0), OP, vec![], vec![]);
    n.set_domain(DOMAIN);
    for key in ["instructions", "output_slots"] {
        assert!(!is_region(&n, 1));
        n.attributes.insert(key.into(), Attribute::Ints(vec![0]));
    }
    assert!(is_region(&n, 1));
    assert!(!is_region(&n, 2));
    n.overload = "other".into();
    assert!(!is_region(&n, 1));
    n.overload = "".into();
    n.attributes
        .insert("cast_imports".into(), Attribute::Int(1));
    assert!(!is_region(&n, 1));
    n.attributes.remove("cast_imports");
    n.attributes
        .insert("unknown".into(), Attribute::Ints(vec![1]));
    assert!(!is_region(&n, 1));
}

#[test]
fn channel_mean_consumes_only_proven_constant_axes() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let data = graph.create_named_value("data", DataType::Float32, static_shape([2, 3]));
    let axes = graph.create_named_value("axes", DataType::Int64, static_shape([1]));
    let output = graph.create_named_value("mean", DataType::Float32, static_shape([2, 1]));
    graph.add_input(data);
    graph.add_output(output);
    let id = graph.insert_node(Node::new(
        NodeId(0),
        "ReduceMean",
        vec![Some(data), Some(axes)],
        vec![output],
    ));
    let literal = |axis: i64| {
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            axis.to_le_bytes().to_vec(),
        )))
    };
    graph.set_initializer(axes, literal(-1));
    let mean = instruction(&graph, graph.node(id)).unwrap();
    assert_eq!(mean.op, MEAN);
    assert_eq!(mean.arity(), 1);
    graph.set_initializer(axes, literal(0));
    graph.value_mut(output).set_shape(static_shape([1, 3]));
    assert!(instruction(&graph, graph.node(id)).is_none());
    graph.value_mut(output).set_shape(static_shape([2, 1]));
    graph.set_initializer(axes, literal(-1));
    graph.add_input(axes);
    assert!(instruction(&graph, graph.node(id)).is_none());
}
