use super::*;

// FAIL-SAFE (Step 2), part 2 — the structural win. An inference-minted symbol
// with NO recorded provenance (here a permissive-broadcast degrade of two
// unequal static extents `[batch,4] (+) [batch,5]`, standing in for any
// data-dependent `NonZero`/`Range`/`Slice` fresh dim) is UNTRACEABLE. The
// DENYLIST admits it (not proven growing ⇒ capturable) — the latent
// silent-corruption hole. The FAIL-SAFE classifier disqualifies it (unknown ⇒
// eager ⇒ safe), structurally eliminating the whole "unrecorded lineage site"
// bug class without a per-site whack-a-mole fix.
#[test]
fn failsafe_untraceable_minted_symbol_is_eager_but_denylist_admits_it() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);

    let a = graph.create_named_value("a", DataType::Float32, vec![sym(batch), st(4)]);
    let b = graph.create_named_value("b", DataType::Float32, vec![sym(batch), st(5)]);
    graph.add_input(a);
    graph.add_input(b);
    // Permissive broadcast of unequal, non-1 static extents mints an honest
    // "unknown" fresh symbol with no provenance (context.rs `broadcast_dim`).
    let added = graph.create_named_value("added", DataType::Float32, Shape::new());
    let add = Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![added]);
    graph.insert_node(add);

    let sig_out = graph.create_named_value("sig_out", DataType::Float32, Shape::new());
    let consumer = Node::new(NodeId(1), "Sigmoid", vec![Some(added)], vec![sig_out]);
    graph.insert_node(consumer.clone());
    graph.add_output(sig_out);

    let registry = InferenceRegistry::default_registry();
    let opsets = graph.opset_imports().clone();
    registry
        .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
        .expect("inference must succeed");

    let unknown = match graph
        .try_value(added)
        .and_then(|v| v.shape().get(1).copied())
    {
        Some(Dim::Symbolic(s)) => s,
        other => panic!("Add output last dim must be an unknown minted symbol, got {other:?}"),
    };
    assert!(
        unknown.0
            >= graph
                .inference_symbol_floor
                .expect("inference sets the floor"),
        "the degrade symbol must be inference-minted (id above the floor)"
    );

    // DENYLIST: not growing, no provenance ⇒ capturable (the latent hole).
    let denylist = compute_capture_growing_symbols(&graph);
    assert!(
        !denylist.contains(&unknown),
        "the denylist does not disqualify an untraceable minted symbol, got {denylist:?}"
    );
    assert!(
        node_capture_seq_independent(&graph, &consumer, &denylist),
        "under the denylist the consumer of an untraceable symbol is (unsafely) capturable"
    );

    // FAIL-SAFE: untraceable minted symbol ⇒ disqualifying ⇒ consumer EAGER.
    let not_pinned = compute_not_pinned_symbols(&graph);
    assert!(
        not_pinned.contains(&unknown),
        "the fail-safe classifier must disqualify an untraceable minted symbol, got {not_pinned:?}"
    );
    assert!(
        !node_capture_seq_independent(&graph, &consumer, &not_pinned),
        "under fail-safe the consumer of an untraceable symbol must stay EAGER"
    );
}

// Finding 2 (coverage of CompressedSparseAttention): CSA mints a growing
// cache-record symbol from `total_sequence_length` on `outputs[1]`/`[3]`
// (`[query[0], records, width]`). The `attention_kv_cache_slots` CSA entry
// collects that symbol as GROWING, so any pointwise op consuming a CSA cache
// tensor stays EAGER on the denylist — closing the finding-2 gap that the old
// 3-op collector left open.
#[test]
fn csa_cache_record_symbol_keeps_consuming_ops_eager() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let records = graph.create_symbol(None); // total_sequence_length-derived

    let embeds = graph.create_named_value(
        "inputs_embeds",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    graph.add_input(embeds);
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(32000)],
    );
    graph.add_output(logits);

    // CSA output[1] cache record: `[query[0], records, width]`, penultimate =
    // records (the growing total-sequence-length-derived axis).
    let attn_out = graph.create_named_value(
        "csa_attn",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    let cache_out = graph.create_named_value(
        "csa_cache",
        DataType::Float32,
        vec![sym(batch), sym(records), st(64)],
    );
    let mut csa = Node::new(
        NodeId(0),
        "CompressedSparseAttention",
        vec![Some(embeds)],
        vec![attn_out, cache_out],
    );
    csa.set_domain("pkg.nxrt._private");
    graph.insert_node(csa);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&records),
        "the CSA total_sequence_length-derived cache-record symbol must be GROWING, got {growing:?}"
    );

    // A pointwise op consuming the CSA cache tensor stays eager.
    let cache_pointwise = graph.create_named_value(
        "csa_cache_pointwise",
        DataType::Float32,
        vec![sym(batch), sym(records), st(64)],
    );
    let cache_op = Node::new(
        NodeId(1),
        "Relu",
        vec![Some(cache_out)],
        vec![cache_pointwise],
    );
    assert!(
        !node_capture_seq_independent(&graph, &cache_op, &growing),
        "an op consuming a CSA cache-record tensor must stay eager"
    );
}

// Finding 2 (CSA ratio-4 output 5 `selections`): the dynamic ratio-4 variant
// mints a fresh, growing `selections` symbol on the LAST axis of output 5
// (`[query[0], index_heads, query_seq, selections]`,
// custom_ops.rs::compressed_sparse_attention). The penultimate scan that covers
// outputs 1/3 would miss it, so `KvCacheSlots::last_axis_outputs` collects the
// trailing axis of output 5. A pointwise op consuming that `selections`-shaped
// value must therefore stay EAGER.
#[test]
fn csa_output5_selections_symbol_keeps_consuming_ops_eager() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let records = graph.create_symbol(None); // total_sequence_length-derived
    let selections = graph.create_symbol(None); // output-5 last axis (fresh, growing)

    let embeds = graph.create_named_value(
        "inputs_embeds",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    graph.add_input(embeds);
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(32000)],
    );
    graph.add_output(logits);

    // Six ratio-4 outputs. Output 0 = attention; outputs 1/3 = cache records
    // (penultimate `records`); outputs 2/4 = static compressor tensors; output 5
    // = `[query[0], index_heads, query_seq, selections]` (selections on LAST
    // axis). Only `records` and `selections` are growing.
    let out0 = graph.create_named_value(
        "csa_attn",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    let out1 = graph.create_named_value(
        "csa_cache",
        DataType::Float32,
        vec![sym(batch), sym(records), st(64)],
    );
    let out2 = graph.create_named_value(
        "csa_comp",
        DataType::Float32,
        vec![sym(batch), st(8), st(2), st(128)],
    );
    let out3 = graph.create_named_value(
        "csa_index",
        DataType::Uint8,
        vec![sym(batch), sym(records), st(8)],
    );
    let out4 = graph.create_named_value(
        "csa_index_comp",
        DataType::Float32,
        vec![sym(batch), st(8), st(2), st(64)],
    );
    let out5 = graph.create_named_value(
        "csa_selections",
        DataType::Int32,
        vec![sym(batch), st(8), sym(seq), sym(selections)],
    );
    let mut csa = Node::new(
        NodeId(0),
        "CompressedSparseAttention",
        vec![Some(embeds)],
        vec![out0, out1, out2, out3, out4, out5],
    );
    csa.set_domain("pkg.nxrt._private");
    graph.insert_node(csa);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&selections),
        "the CSA output-5 last-axis `selections` symbol must be GROWING, got {growing:?}"
    );
    assert!(
        growing.contains(&records),
        "the CSA output-1/3 penultimate `records` symbol must be GROWING, got {growing:?}"
    );

    // A pointwise op consuming the CSA `selections`-shaped output stays eager.
    let sel_pointwise = graph.create_named_value(
        "csa_selections_pointwise",
        DataType::Int32,
        vec![sym(batch), st(8), sym(seq), sym(selections)],
    );
    let sel_op = Node::new(NodeId(1), "Sign", vec![Some(out5)], vec![sel_pointwise]);
    assert!(
        !node_capture_seq_independent(&graph, &sel_op, &growing),
        "an op consuming the CSA output-5 `selections` axis must stay eager"
    );
}

// Finding 2 (generic declared-KV-I/O coverage): even without any recognized
// attention op, a model that declares a `present…` rank-4 KV output boundary
// tensor (`[batch, kv_heads, present_seq, head_dim]`) has its growing sequence
// symbol collected by the generic scan, so a pointwise op sized by it stays
// eager. This is what makes finding-2 robust against unrecognized attention
// variants without minting a per-op entry.
#[test]
fn generic_declared_present_kv_output_is_collected_as_growing() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let present_seq = graph.create_symbol(None);

    // Declared `present.0.key` KV output with a rank-4 layout and a symbolic
    // penultimate (sequence) axis — the ONNX GenAI KV-cache contract.
    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        vec![sym(batch), st(4), sym(present_seq), st(64)],
    );
    graph.add_output(present_key);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.contains(&present_seq),
        "a declared present.* rank-4 KV output's sequence symbol must be GROWING, got {growing:?}"
    );

    let out = graph.create_named_value(
        "kv_sized_out",
        DataType::Float32,
        vec![sym(batch), sym(present_seq), st(64)],
    );
    let op = Node::new(NodeId(0), "Sigmoid", vec![Some(present_key)], vec![out]);
    assert!(
        !node_capture_seq_independent(&graph, &op, &growing),
        "an op sized by a declared present.* KV sequence symbol must stay eager"
    );
}

#[test]
fn explicitly_varying_extent_guards_opaque_ports_without_legacy_names() {
    let mut graph = Graph::new();
    let width = graph.intern_symbol("width");
    let input = graph.create_named_value(
        "state_buffer",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(width)],
    );
    graph.add_input(input);
    let output = graph.create_named_value(
        "result",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(width)],
    );
    let reader = Node::new(NodeId(0), "Identity", vec![Some(input)], vec![output]);
    let before = compute_capture_growing_symbols(&graph);
    assert!(node_capture_seq_independent(&graph, &reader, &before));

    graph.declare_varying_boundary_extent("state_buffer", 1);
    let after = compute_capture_growing_symbols(&graph);
    assert!(after.contains(&width));
    assert!(!node_capture_seq_independent(&graph, &reader, &after));
    assert!(
        !compute_capture_growing_symbols_excluding(&graph, &HashSet::from([width]))
            .contains(&width)
    );
}

#[test]
fn varying_output_extent_disqualifies_its_final_derived_symbol() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let width = graph.intern_symbol("width");
    let input = graph.create_named_value(
        "state_buffer",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(width), Dim::Static(3)],
    );
    let output = graph.create_named_value("result", DataType::Float32, Shape::new());
    graph.value_mut(output).clear_shape();
    graph.add_input(input);
    graph.add_output(output);
    let flatten = graph.insert_node(Node::new(
        NodeId(0),
        "Flatten",
        vec![Some(input)],
        vec![output],
    ));
    let infer = |graph: &mut Graph| {
        let opsets = graph.opset_imports().clone();
        InferenceRegistry::default_registry()
            .infer_graph(graph, &opsets, MergePolicy::Permissive)
            .unwrap();
        let [Dim::Static(2), Dim::Symbolic(derived)] = graph.value(output).shape() else {
            panic!("Flatten must infer [2, width * 3]");
        };
        *derived
    };
    let original = infer(&mut graph);
    graph.declare_varying_boundary_extent("result", 1);
    let mut prepared = graph.clone();
    let current = infer(&mut prepared);
    assert_ne!(original, current, "re-inference must replace the symbol");

    let growing = compute_capture_growing_symbols(&prepared);
    assert_eq!(growing, HashSet::from([current]));
    assert!(!node_capture_seq_independent(
        &prepared,
        prepared.node(flatten),
        &growing
    ));
}

#[test]
fn logical_boundary_append_marks_its_axis_without_cache_names_or_rank_four() {
    for (legacy_names, appended_extent) in [(false, 1), (false, 0), (true, 1), (true, 0)] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let channels = graph.intern_symbol("channels");
        let old_extent = graph.intern_symbol("old_extent");
        let new_extent = graph.intern_symbol("new_extent");
        let shape = |tail| {
            if legacy_names {
                vec![
                    Dim::Static(1),
                    Dim::Static(1),
                    Dim::Symbolic(channels),
                    tail,
                ]
            } else {
                vec![Dim::Symbolic(channels), tail]
            }
        };
        let input = graph.create_named_value(
            if legacy_names { "past.0.key" } else { "buffer" },
            DataType::Float32,
            shape(Dim::Symbolic(old_extent)),
        );
        let append = graph.create_named_value(
            "frame",
            DataType::Float32,
            shape(Dim::Static(appended_extent)),
        );
        let output = graph.create_named_value(
            if legacy_names {
                "present.0.key"
            } else {
                "updated"
            },
            DataType::Float32,
            shape(Dim::Symbolic(new_extent)),
        );
        graph.add_input(input);
        graph.add_input(append);
        graph.add_output(output);
        let mut concat = Node::new(
            NodeId(0),
            "Concat",
            vec![Some(input), Some(append)],
            vec![output],
        );
        concat.attributes.insert("axis".into(), Attribute::Int(-1));
        graph.insert_node(concat);

        let growing = compute_capture_growing_symbols(&graph);
        assert_eq!(growing.contains(&old_extent), appended_extent != 0);
        assert_eq!(growing.contains(&new_extent), appended_extent != 0);
        assert!(!growing.contains(&channels));
    }
}

#[test]
fn fixed_offset_append_is_not_treated_as_opaque_named_growth() {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let capacity = graph.intern_symbol("capacity");
    let shape = vec![
        Dim::Static(1),
        Dim::Static(1),
        Dim::Symbolic(capacity),
        Dim::Static(4),
    ];
    let input = graph.create_named_value("past.0.key", DataType::Float32, shape.clone());
    let output = graph.create_named_value("present.0.key", DataType::Float32, shape);
    let frame = graph.create_named_value("frame", DataType::Float32, static_shape([1, 1, 1, 4]));
    let position = graph.create_named_value("position", DataType::Int64, static_shape([1, 1]));
    for value in [input, frame, position] {
        graph.add_input(value);
    }
    graph.add_output(output);
    let mut append = Node::new(
        NodeId(0),
        KV_CAPACITY_APPEND_OP,
        vec![Some(input), Some(frame), Some(position)],
        vec![output],
    );
    append.set_domain(KV_CAPACITY_APPEND_DOMAIN);
    graph.insert_node(append);
    assert!(!compute_capture_growing_symbols(&graph).contains(&capacity));
}

#[test]
fn fixed_append_total_does_not_hide_an_opaque_variable_prefix() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let prefix = graph.intern_symbol("prefix");
    let suffix = graph.intern_symbol("suffix");
    let shape = |extent| vec![Dim::Static(1), Dim::Static(1), extent, Dim::Static(4)];
    let past = graph.create_named_value(
        "past.0.key",
        DataType::Float32,
        shape(Dim::Symbolic(prefix)),
    );
    let frame = graph.create_named_value("frame", DataType::Float32, shape(Dim::Symbolic(suffix)));
    let present =
        graph.create_named_value("present.0.key", DataType::Float32, shape(Dim::Static(16)));
    graph.add_input(past);
    graph.add_input(frame);
    graph.add_output(present);
    let mut append = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past), Some(frame)],
        vec![present],
    );
    append.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(append);

    assert!(compute_capture_growing_symbols(&graph).contains(&prefix));
}

#[test]
fn classified_append_does_not_hide_the_opaque_use_of_a_shared_state_input() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("test.state", 1);
    let sequence = graph.intern_symbol("sequence");
    let width = graph.intern_symbol("width");
    let next_width = graph.intern_symbol("next_width");
    let opaque_sequence = graph.intern_symbol("opaque_sequence");
    let shape = |sequence, width| vec![Dim::Static(1), Dim::Static(1), sequence, width];
    let past = graph.create_named_value(
        "past.0.key",
        DataType::Float32,
        shape(Dim::Symbolic(sequence), Dim::Symbolic(width)),
    );
    let frame = graph.create_named_value(
        "frame",
        DataType::Float32,
        shape(Dim::Symbolic(sequence), Dim::Static(1)),
    );
    let expanded = graph.create_named_value(
        "wider",
        DataType::Float32,
        shape(Dim::Symbolic(sequence), Dim::Symbolic(next_width)),
    );
    let present = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        shape(Dim::Symbolic(opaque_sequence), Dim::Symbolic(width)),
    );
    graph.add_input(past);
    graph.add_input(frame);
    graph.add_output(expanded);
    graph.add_output(present);
    let mut append = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past), Some(frame)],
        vec![expanded],
    );
    append.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(append);
    let mut lexical_graph = graph.clone();
    let mut opaque = Node::new(NodeId(0), "StateUpdate", vec![Some(past)], vec![present]);
    opaque.set_domain("test.state");
    graph.insert_node(opaque);

    let cond = lexical_graph.create_named_value("condition", DataType::Bool, static_shape([]));
    lexical_graph.add_input(cond);
    let owner =
        lexical_graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![present]));
    let mut body = Graph::new();
    body.set_opset_import("test.state", 1);
    let branch_prefix = Dim::Symbolic(body.intern_symbol("branch_prefix"));
    let branch_present = Dim::Symbolic(body.intern_symbol("branch_present"));
    let branch_width = Dim::Symbolic(body.intern_symbol("branch_width"));
    let branch_input = body.create_named_value(
        "past.0.key",
        DataType::Float32,
        shape(branch_prefix, branch_width),
    );
    let branch_output = body.create_named_value(
        "branch_result",
        DataType::Float32,
        shape(branch_present, branch_width),
    );
    let mut update = Node::new(
        NodeId(0),
        "StateUpdate",
        vec![Some(branch_input)],
        vec![branch_output],
    );
    update.set_domain("test.state");
    body.insert_node(update);
    body.add_output(branch_output);
    lexical_graph.set_subgraph(owner, "then_branch", body.clone());
    lexical_graph.set_subgraph(owner, "else_branch", body);
    assert_eq!(lexical_graph.value(past).consumers().len(), 1);
    assert_eq!(lexical_graph.captured_inputs_by_node()[&owner], [past]);

    let expected = HashSet::from([sequence, width, next_width, opaque_sequence]);
    assert_eq!(compute_capture_growing_symbols(&graph), expected);
    assert_eq!(compute_capture_growing_symbols(&lexical_graph), expected);
}

// Design tradeoff of the growing DENYLIST (the accepted fallback): a benign
// FRESH symbol — one warm-decode-seeded from a data-dependent extent, neither
// batch/query-seq nor on a KV sequence axis — is NOT in the growing set, so an op
// carrying it stays CAPTURABLE. This is deliberate and load-bearing: a pinned
// ALLOWLIST would keep all such ops eager and dissolve the 154→34 collapse. Only
// a genuinely growing dim disqualifies an op.
#[test]
fn benign_fresh_symbol_is_not_growing_and_stays_capturable() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let fresh = graph.create_symbol(None); // warm-seeded data-dependent extent

    let embeds = graph.create_named_value(
        "inputs_embeds",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(512)],
    );
    graph.add_input(embeds);
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(32000)],
    );
    graph.add_output(logits);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        !growing.contains(&fresh),
        "a fresh non-KV symbol must NOT be growing, got {growing:?}"
    );

    let out = graph.create_named_value(
        "fresh_out",
        DataType::Float32,
        vec![sym(batch), sym(fresh), st(128)],
    );
    let op = Node::new(NodeId(0), "Sigmoid", vec![Some(embeds)], vec![out]);
    assert!(
        node_capture_seq_independent(&graph, &op, &growing),
        "an op carrying only a benign fresh (non-growing) symbol must stay capturable"
    );
}

// A recurrent-state cache (GatedDeltaNet conv/recurrent state) has a STATIC
// penultimate axis, so it must NOT contribute a growing symbol — the whole point
// that lets GDN pointwise ops become capture-eligible. A pure-recurrent graph
// with no attention KV cache yields an empty growing set (broaden all), which is
// correct: nothing grows step-to-step.
#[test]
fn recurrent_state_shapes_contribute_no_growing_symbols() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let batch = graph.create_symbol(None);
    let sym = Dim::Symbolic;
    let st = Dim::Static;

    // A fixed-capacity recurrent conv state: penultimate axis is STATIC.
    let conv_state = graph.create_named_value(
        "conv_state",
        DataType::Float32,
        vec![sym(batch), st(16), st(4), st(128)],
    );
    let q = graph.create_named_value("q", DataType::Float32, vec![sym(batch), st(1), st(512)]);
    // A default-domain `Attention` node with the recurrent state at input 4:
    // because its penultimate axis is static, no growing symbol is collected.
    let attention = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(q), Some(q), Some(q), Some(conv_state)],
        vec![],
    );
    graph.insert_node(attention);

    let growing = compute_capture_growing_symbols(&graph);
    assert!(
        growing.is_empty(),
        "a static-penultimate recurrent state must contribute no growing symbols, got {growing:?}"
    );
}
