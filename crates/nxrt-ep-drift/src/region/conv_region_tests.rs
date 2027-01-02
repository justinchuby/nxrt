use super::*;
use nxrt_ir::static_shape;

fn graph(bias: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4, 8, 9]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([6, 2, 3, 3]));
    graph.add_input(x);
    graph.add_input(w);
    let mut inputs = vec![Some(x), Some(w)];
    if bias {
        let b = graph.create_named_value("b", DataType::Float32, static_shape([6]));
        graph.add_input(b);
        inputs.push(Some(b));
    }
    let c = graph.create_named_value("c", DataType::Float32, static_shape([2, 6, 8, 9]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 6, 8, 9]));
    let mut conv = Node::new(NodeId(0), "Conv", inputs, vec![c]);
    conv.attributes.insert("group".into(), Attribute::Int(2));
    conv.attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    graph.insert_node(conv);
    graph.insert_node(Node::new(NodeId(1), "Relu", vec![Some(c)], vec![y]));
    graph.add_output(c);
    graph.add_output(y);
    graph
}

#[test]
fn convolution_region_expands_bias_and_preserves_published_slots() {
    for bias in [false, true] {
        let mut graph = graph(bias);
        FuseRegions.run(&mut graph, &PassContext::new()).unwrap();
        assert_eq!(graph.num_nodes(), 1);
        let region = graph.nodes().values().next().unwrap();
        assert!(is_region(region, 1));
        let records = region.attr("instructions").unwrap().as_ints().unwrap();
        assert_eq!(records.len() / RECORD_WORDS, if bias { 4 } else { 2 });
        assert_eq!(records[0], 42);
        if bias {
            assert_eq!(records[RECORD_WORDS], i64::from(RESHAPE));
            assert_eq!(records[2 * RECORD_WORDS], i64::from(ADD_CODE));
        }
        let inputs = region.inputs().len() as i64;
        let conv = inputs + if bias { 2 } else { 0 };
        assert_eq!(
            region.attr("output_slots").unwrap().as_ints().unwrap(),
            &[conv, conv + 1]
        );
    }
}

#[test]
fn malformed_convolution_keeps_the_standalone_boundary() {
    let mut graph = graph(true);
    graph
        .node_mut(NodeId(0))
        .attributes_mut()
        .insert("group".into(), Attribute::Int(3));
    assert!(instruction(&graph, graph.node(NodeId(0))).is_none());
    FuseRegions.run(&mut graph, &PassContext::new()).unwrap();
    assert_eq!(graph.num_nodes(), 2);
}

#[test]
fn swish_keeps_convolution_chains_in_one_region() {
    let mut graph = graph(true);
    let mut activation = graph.node_mut(NodeId(1));
    activation.set_op_type("Swish");
    FuseRegions.run(&mut graph, &PassContext::new()).unwrap();
    assert_eq!(graph.num_nodes(), 1);
    let region = graph.nodes().values().next().unwrap();
    let records = region.attr("instructions").unwrap().as_ints().unwrap();
    assert_eq!(records.len() / RECORD_WORDS, 5);
    assert_eq!(records[3 * RECORD_WORDS], 7);
    assert_eq!(records[4 * RECORD_WORDS], i64::from(super::super::MUL_CODE));
    let inputs = region.inputs().len() as i64;
    assert_eq!(
        &records[4 * RECORD_WORDS + 1..4 * RECORD_WORDS + 3],
        &[inputs + 2, inputs + 3]
    );
    assert_eq!(
        region.attr("output_slots").unwrap().as_ints().unwrap(),
        &[inputs + 2, inputs + 4]
    );
}

#[test]
fn scaled_swish_retains_its_standalone_boundary() {
    let mut graph = graph(false);
    let mut activation = graph.node_mut(NodeId(1));
    activation.set_op_type("Swish");
    activation
        .attributes_mut()
        .insert("alpha".into(), Attribute::Float(0.5));
    assert!(instruction(&graph, graph.node(NodeId(1))).is_none());
    FuseRegions.run(&mut graph, &PassContext::new()).unwrap();
    assert_eq!(graph.num_nodes(), 2);
}
