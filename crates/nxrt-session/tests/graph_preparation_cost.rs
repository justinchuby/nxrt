//! Cold preparation and warm native execution on the same legacy source.
//! Run the release binary under tq. Timing has no CI pass threshold.
use nxrt_ir::{DataType, Graph, Node, NodeId, static_shape};
use nxrt_session::{InferenceSession, Tensor};
use std::time::Instant;

#[test]
#[ignore = "release measurement, serialize with tq"]
fn legacy_chain() {
    let mut g = Graph::new();
    g.set_opset_import("", 11);
    let mut x = g.create_named_value("x", DataType::Float32, static_shape([1, 16, 16]));
    g.add_input(x);
    for i in 0..64 {
        let y = g.create_named_value(
            format!("y{i}"),
            DataType::Float32,
            static_shape([1, 16, 16]),
        );
        let op = if i % 16 == 15 { "Softmax" } else { "Relu" };
        g.insert_node(Node::new(NodeId(0), op, vec![Some(x)], vec![y]));
        x = y;
    }
    g.add_output(x);
    let data = Tensor::from_f32(&[1, 16, 16], &[1.; 256]).unwrap();
    let mut builds = Vec::new();
    let mut runs = Vec::new();
    let mut nodes = 0;
    for i in 0..35 {
        let graph = g.clone();
        let start = Instant::now();
        let mut session = InferenceSession::from_graph(graph).unwrap();
        let build = start.elapsed();
        nodes = session.graph().num_nodes();
        let output = session.run(&[("x", &data)]).unwrap();
        assert_eq!(output[0].to_vec_f32(), vec![1. / 256.; 256]);
        let start = Instant::now();
        for _ in 0..20 {
            std::hint::black_box(session.run(&[("x", &data)]).unwrap());
        }
        if i >= 5 {
            runs.push(start.elapsed() / 20);
            builds.push(build);
        }
    }
    runs.sort();
    builds.sort();
    println!(
        "nodes={nodes} build_median={:?} run_median={:?}",
        builds[15], runs[15]
    );
}
