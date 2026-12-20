use super::*;
use nxrt_ir::{DataType, NodeId, onnx::attribute_proto::AttributeType, static_shape};

fn example(op: &str, inputs: usize) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let values = (0..inputs)
        .map(|i| {
            let v = graph.create_named_value(format!("x{i}"), DataType::Float32, static_shape([0]));
            graph.add_input(v);
            Some(v)
        })
        .collect();
    let y = graph.create_named_value("y", DataType::Float32, static_shape([0]));
    graph.add_output(y);
    let id = graph.insert_node(Node::new(NodeId(0), op, values, vec![y]));
    (graph, id)
}

#[test]
fn omitted_or_explicitly_empty_clip_slots_converge() {
    for count in 1..=3 {
        let (mut g, id) = example("Clip", 1);
        let x = g.node(id).inputs()[0];
        let mut slots = vec![x];
        slots.resize(count, None);
        g.set_node_inputs(id, slots);
        assert_eq!(Canonicalization::ALL.apply(&mut g), usize::from(count < 3));
        assert_eq!(g.node(id).inputs(), &[x, None, None]);
        assert_eq!(Canonicalization::ALL.apply(&mut g), 0);
        g.validate().unwrap();
    }
    let (mut g, id) = example("Clip", 2);
    let [x, max] = *g.node(id).inputs() else {
        unreachable!()
    };
    g.set_node_inputs(id, vec![x, None, max]);
    assert_eq!(Canonicalization::ALL.apply(&mut g), 0);
    assert_eq!(g.node(id).inputs(), &[x, None, max]);
}

#[test]
fn independently_pad_attention_ports_without_inferring_scale() {
    let (mut g, id) = example("Attention", 3);
    let y = g.node(id).outputs()[0];
    assert_eq!(Canonicalization::default().apply(&mut g), 0);
    Canonicalization {
        outputs: true,
        ..Default::default()
    }
    .apply(&mut g);
    assert_eq!(g.node(id).outputs(), &[y, None, None, None]);
    assert_eq!(g.node(id).inputs().len(), 3);
    assert!(g.node(id).attributes.is_empty());
    Canonicalization::ALL.apply(&mut g);
    assert_eq!(g.node(id).inputs().len(), 7);
    assert!(g.node(id).attr("scale").is_none());
    assert!(matches!(
        g.node(id).attr("is_causal"),
        Some(Attribute::Int(0))
    ));
    g.validate().unwrap();
}

#[test]
fn literal_defaults_preserve_explicit_values_and_formal_bindings() {
    let (mut g, id) = example("Gemm", 2);
    g.node_mut(id)
        .attributes_mut()
        .insert("alpha".into(), Attribute::Float(2.0));
    g.node_mut(id).attributes_mut().insert(
        "transB".into(),
        Attribute::Ref {
            name: "t".into(),
            kind: AttributeType::Int,
        },
    );
    assert_eq!(Canonicalization::ALL.apply(&mut g), 1);
    let n = g.node(id);
    assert!(matches!(n.attr("alpha"), Some(Attribute::Float(2.0))));
    assert!(matches!(n.attr("beta"), Some(Attribute::Float(1.0))));
    assert!(matches!(n.attr("transA"), Some(Attribute::Int(0))));
    assert!(matches!(n.attr("transB"), Some(Attribute::Ref { .. })));
    assert_eq!(n.inputs().len(), 3);
    assert_eq!(Canonicalization::ALL.apply(&mut g), 0);
}

#[test]
fn resolve_local_revisions_and_skip_unknown_or_variadic_signatures() {
    for (version, axis) in [(12, 1), (13, -1)] {
        let (mut g, id) = example("Softmax", 1);
        g.node_mut(id).set_version(Some(version));
        Canonicalization::ALL.apply(&mut g);
        assert_eq!(
            g.node(id).attr("axis").and_then(Attribute::as_int),
            Some(axis)
        );
    }
    for (op, n) in [("Sum", 5), ("Future", 2), ("Clip", 0)] {
        let (mut g, id) = example(op, n);
        assert_eq!(Canonicalization::ALL.apply(&mut g), 0);
        assert_eq!(g.node(id).inputs().len(), n);
    }
    let (mut g, id) = example("Clip", 1);
    g.set_opset_import("custom", 29);
    g.node_mut(id).set_domain("custom");
    assert_eq!(Canonicalization::ALL.apply(&mut g), 0);
    g.node_mut(id).set_domain("");
    g.node_mut(id).set_version(Some(30));
    assert_eq!(Canonicalization::ALL.apply(&mut g), 0);
}
