use super::*;

#[test]
fn ratio4_topk_ties_prefer_lower_record_index() {
    let selected = select_ratio4_topk(
        &[0.0; 128],
        &[1.0],
        &[0.25; 256],
        [1, 1, 1, 128],
        2,
        7,
        2,
        64,
    )
    .unwrap();
    assert_eq!(selected, vec![0, 1]);
}

#[test]
fn public_v1_rejects_phase1_reference_arity() {
    let mut graph = Graph::new();
    let output = graph.create_named_value("Y", DataType::Float32, static_shape([1, 1, 2, 2]));
    let mut node = Node::new(NodeId(0), OP, vec![None; 4], vec![output]);
    node.attributes
        .insert("num_heads".into(), Attribute::Int(2));
    node.attributes.insert("head_dim".into(), Attribute::Int(2));
    node.attributes
        .insert("compression_ratio".into(), Attribute::Int(128));

    let shapes = vec![vec![]; 4];
    let message = CompressedSparseAttentionFactory
        .create(&node, &shapes)
        .err()
        .unwrap()
        .to_string();
    assert!(message.contains("frozen v1 requires 11..=20 positional inputs"));
}
