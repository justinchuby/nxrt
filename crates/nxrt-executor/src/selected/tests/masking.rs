use super::*;

#[test]
fn freeze_safe_mask_symbols_empty_for_non_freeze_safe_masks() {
    // GLM-5.2's indexer mixes the mask into a logical-width score via `Add` (not
    // an additive-mask-builder op), so the cone is NOT decode-freeze-safe and no
    // symbol is collected — the mask keeps exposing its logical length every step
    // and its symbol must never be pinned into capture.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sym = Dim::Symbolic;
    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let sh = |b, s| vec![sym(b), sym(s)];
    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh(batch, seq));
    graph.add_input(mask);
    let score = graph.create_named_value("indexer_score", DataType::Float32, sh(batch, seq));
    let cast = graph.create_named_value("cast", DataType::Float32, sh(batch, seq));
    graph.insert_node(Node::new(NodeId(0), "Cast", vec![Some(mask)], vec![cast]));
    let add = graph.create_named_value("add", DataType::Float32, sh(batch, seq));
    graph.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(cast), Some(score)],
        vec![add],
    ));
    graph.add_output(add);
    assert!(
        !mask_binding_feeds_additive_causal_builder(&graph, mask),
        "the GLM indexer Add cone must NOT be decode-freeze-safe"
    );
    assert!(
        collect_freeze_safe_mask_symbols(&graph).is_empty(),
        "a non-freeze-safe mask must contribute no pinned symbols"
    );
}

#[test]
fn mask_binding_that_is_graph_output_is_rejected() {
    use nxrt_ir::static_shape;
    // The mask binding itself is ALSO a graph output while feeding the builder to
    // a capacity-form Attention. Freezing it to physical width would leak the
    // padded `max_len` into the output escape, so the root must be rejected too.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);
    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let q = graph.create_named_value("q", DataType::Float32, sh());
    let bool_mask = graph.create_named_value("attn_mask_bool", DataType::Bool, sh());
    graph.insert_node(Node::new(
        NodeId(0),
        "Cast",
        vec![Some(mask)],
        vec![bool_mask],
    ));
    let attn = graph.create_named_value("attn", DataType::Float32, sh());
    graph.insert_node(capacity_form_attention(1, q, bool_mask, attn));
    graph.add_output(attn);
    // The mask binding escapes as a graph output as well.
    graph.add_output(mask);
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a mask binding that is itself a graph output must not be padded-safe"
    );
}
