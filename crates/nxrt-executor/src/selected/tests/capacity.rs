use super::*;

#[test]
fn only_capacity_aware_inputs_keep_physical_capacity() {
    let shape = Node::new(NodeId(0), "Shape", vec![], vec![]);
    let reduce_sum = Node::new(NodeId(1), "ReduceSum", vec![], vec![]);
    let cumsum = Node::new(NodeId(2), "CumSum", vec![], vec![]);
    let unsqueeze = Node::new(NodeId(3), "Unsqueeze", vec![], vec![]);

    assert!(kernel_input_uses_padded_capacity(&shape, 0));
    assert!(kernel_input_uses_padded_capacity(&reduce_sum, 0));
    assert!(!kernel_input_uses_padded_capacity(&cumsum, 0));
    assert!(!kernel_input_uses_padded_capacity(&unsqueeze, 0));
    assert!(!kernel_input_uses_padded_capacity(&shape, 1));

    // GLM-5.2's `indexer` attention branch consumes the attention mask
    // through elementwise arithmetic (a `Cast`→`Add` that combines a
    // logical-width indexer score with the mask). Such a consumer is NOT
    // padded-capacity-safe: it must observe the logical valid length, or the
    // padded physical capacity (`max_len`) leaks into the `Add` and fails to
    // broadcast against the logical-width score. Because it is not in the
    // Shape/ReduceSum allowlist, the binding is forced to expose its logical
    // prefix — which is exactly what fixes the GLM-5.2 decode broadcast bug.
    let indexer_add = Node::new(NodeId(4), "Add", vec![], vec![]);
    let indexer_cast = Node::new(NodeId(5), "Cast", vec![], vec![]);
    assert!(!kernel_input_uses_padded_capacity(&indexer_add, 0));
    assert!(!kernel_input_uses_padded_capacity(&indexer_cast, 0));
}

/// A decline is only actionable if it names the consumer that caused it.
/// `describe_non_padded_consumer` is the single place that formats that name,
/// and it is derived from the same allowlist as the predicate so the two cannot
/// drift apart.
#[test]
fn non_padded_consumers_are_named_for_attribution() {
    let mut cast = Node::new(NodeId(0), "Cast", vec![], vec![]);
    cast.name = "model/Cast_node_5".to_string();
    assert_eq!(
        describe_non_padded_consumer(&cast, 0).as_deref(),
        Some("model/Cast_node_5(Cast)[input 0]")
    );

    // A capacity-safe consumer is not an offender and must not be reported,
    // otherwise every model would look like it had a blocker.
    let shape = Node::new(NodeId(1), "Shape", vec![], vec![]);
    assert_eq!(describe_non_padded_consumer(&shape, 0), None);

    // Non-zero slots are outside the allowlist regardless of op type, and an
    // unnamed node still has to produce a usable message.
    let unnamed = Node::new(NodeId(2), "Shape", vec![], vec![]);
    assert_eq!(
        describe_non_padded_consumer(&unnamed, 1).as_deref(),
        Some("<unnamed>(Shape)[input 1]")
    );
}

#[test]
fn capacity_form_attention_mask_input_classifier() {
    // The mask slot (input 3) of a capacity-form `Attention` is a valid frozen-mask
    // leaf in both the non-causal and causal form (the frozen additive mask carries
    // the valid length on-device either way); a non-mask slot is not, and neither is
    // a masked `Attention` that lacks the KV cache bindings.
    let q = ValueId(0);
    let capacity = capacity_form_attention(0, q, q, q);
    assert!(is_capacity_form_attention_mask_input(&capacity, 3));
    assert!(!is_capacity_form_attention_mask_input(&capacity, 0));
    assert!(!is_capacity_form_attention_mask_input(&capacity, 4));

    // The private storage-precision lowering keeps the same positional
    // contract, so its retained narrow K/V binds at physical capacity too.
    let mut storage = capacity_form_attention(4, q, q, q);
    storage.op_type = nxrt_ir::storage_attention::OP.into();
    storage.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    assert!(kernel_input_uses_physical_capacity(&storage, 4));
    assert!(is_capacity_form_attention_mask_input(&storage, 3));
    storage.set_domain("com.example");
    assert!(!kernel_input_uses_physical_capacity(&storage, 4));

    let mut causal = capacity_form_attention(1, q, q, q);
    causal
        .attributes
        .insert("is_causal".into(), Attribute::Int(1));
    assert!(
        is_capacity_form_attention_mask_input(&causal, 3),
        "a frozen causal additive mask carries the valid length at its last-row frontier, \
         so the causal capacity-form Attention is a valid frozen-mask leaf"
    );
    causal
        .attributes
        .insert("left_window_size".into(), Attribute::Int(-1));
    assert!(is_capacity_form_attention_mask_input(&causal, 3));
    causal
        .attributes
        .insert("left_window_size".into(), Attribute::Int(128));
    assert!(kernel_input_uses_physical_capacity(&causal, 4));
    assert!(is_capacity_form_attention_mask_input(&causal, 3));
    causal
        .attributes
        .insert("right_window_size".into(), Attribute::Int(0));
    assert!(!kernel_input_uses_physical_capacity(&causal, 4));
    assert!(!is_capacity_form_attention_mask_input(&causal, 3));

    // A live `qk_matmul_output` (4th output, e.g. attention sinks) must stay
    // on logical past extents so its score width matches shape inference.
    let with_qk_out = Node::new(
        NodeId(3),
        "Attention",
        vec![Some(q), Some(q), Some(q), Some(q), Some(q), Some(q)],
        vec![q, q, q, q],
    );
    assert!(!kernel_input_uses_physical_capacity(&with_qk_out, 4));
    assert!(!is_capacity_form_attention_mask_input(&with_qk_out, 3));

    // A masked `Attention` with no past KV bindings (inputs 4/5 absent) is not a
    // capacity-form leaf regardless of causality.
    let mask_only = Node::new(
        NodeId(2),
        "Attention",
        vec![Some(q), Some(q), Some(q), Some(q)],
        vec![q],
    );
    assert!(!is_capacity_form_attention_mask_input(&mask_only, 3));
}

#[test]
fn vestigial_window_mask_builder_routes_to_padded_capacity() {
    // The full additive-mask builder (prefix-sensitive CumSum/Unsqueeze included)
    // terminating at capacity-form `Attention` inputs is padded-capacity-safe: the
    // frozen physical-width mask yields a byte-identical additive bias.
    let (graph, mask) = v2lite_mask_builder_graph();
    assert!(
        mask_binding_feeds_capacity_form_attention(&graph, mask),
        "vestigial-window additive-mask builder → capacity-form Attention must route padded-safe"
    );
}

#[test]
fn deepseek_shape_feeding_slice_window_keeps_logical_width() {
    use nxrt_ir::static_shape;
    // DeepSeek-V2-Lite's HF-style causal-mask builder reads `Shape(attention_mask)`
    // and feeds it into `Sub`→`Slice` query-position arithmetic:
    //   Slice(CumSum(mask), start = Shape(mask) - q_seq, end = Shape(mask)).
    // `Shape` returns the *physical* padded width, so freezing the mask to
    // capacity selects query positions [max_len-q_seq .. max_len) instead of
    // [0 .. q_seq), producing a non-causal mask and incoherent decode. When the
    // `Shape` output is consumed like this the binding MUST keep exposing its
    // logical valid length (regression guard for the CUDA-EP coherence fix).
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sh = || static_shape([1]);

    let mask = graph.create_named_value("attention_mask", DataType::Int64, sh());
    graph.add_input(mask);
    let q = graph.create_named_value("q", DataType::Float32, sh());

    // Physical-extent read that is *consumed* by the window arithmetic.
    let shp = graph.create_named_value("shp", DataType::Int64, sh());
    graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(mask)], vec![shp]));
    let start = graph.create_named_value("start", DataType::Int64, sh());
    graph.insert_node(Node::new(NodeId(1), "Sub", vec![Some(shp)], vec![start]));

    // Causal branch: CumSum → Slice(start .. Shape) → Unsqueeze → GreaterOrEqual.
    let cumsum = graph.create_named_value("cumsum", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(2),
        "CumSum",
        vec![Some(mask)],
        vec![cumsum],
    ));
    let sliced = graph.create_named_value("sliced", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(cumsum), Some(start), Some(shp)],
        vec![sliced],
    ));
    let unsq0 = graph.create_named_value("unsq0", DataType::Int64, sh());
    graph.insert_node(Node::new(
        NodeId(4),
        "Unsqueeze",
        vec![Some(sliced)],
        vec![unsq0],
    ));
    let ge = graph.create_named_value("ge", DataType::Bool, sh());
    graph.insert_node(Node::new(
        NodeId(5),
        "GreaterOrEqual",
        vec![Some(unsq0)],
        vec![ge],
    ));
    let where_o = graph.create_named_value("where", DataType::Float32, sh());
    graph.insert_node(Node::new(NodeId(6), "Where", vec![Some(ge)], vec![where_o]));
    let mask_bias = graph.create_named_value("mask_bias", DataType::Float32, sh());
    graph.insert_node(Node::new(
        NodeId(7),
        "Unsqueeze",
        vec![Some(where_o)],
        vec![mask_bias],
    ));
    let attn = graph.create_named_value("attn", DataType::Float32, sh());
    graph.insert_node(capacity_form_attention(8, q, mask_bias, attn));
    graph.add_output(attn);

    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "DeepSeek Shape(mask)→Sub→Slice window arithmetic must keep logical width"
    );
}

/// HY-MT1.5's builder broadcasts the mask with `Expand`, whose target shape
/// carries the mask length axis from `Shape(mask)` itself. Freezing is then a
/// uniform substitution — the mask is expanded to exactly its own frozen width —
/// so the binding is decode-freeze-safe and the decode step may capture.
///
/// Static freezing is still refused, because `Shape(mask)` is *consumed*: the
/// multi-token prefill window needs the logical length. Only the weaker
/// decode-time predicate holds.
#[test]
fn expand_with_mask_derived_target_is_decode_freeze_safe() {
    let (graph, mask) = expand_mask_builder_graph(true);
    assert!(
        mask_binding_feeds_additive_causal_builder(&graph, mask),
        "an Expand whose target length axis comes from Shape(mask) must be decode-freeze-safe"
    );
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "a consumed Shape(mask) must still refuse *static* freezing"
    );
}

/// The same builder, but the `Expand` target sources the length axis from
/// somewhere the substitution does not reach. A mask frozen to `max_len` could
/// not broadcast against a target still carrying the logical length, so this
/// must be refused under both policies.
#[test]
fn expand_with_foreign_target_is_rejected() {
    let (graph, mask) = expand_mask_builder_graph(false);
    assert!(
        !mask_binding_feeds_additive_causal_builder(&graph, mask),
        "an Expand target not derived from Shape(mask) must not be freeze-safe"
    );
    assert!(
        !mask_binding_feeds_capacity_form_attention(&graph, mask),
        "an Expand target not derived from Shape(mask) must not be statically freezable"
    );
}

#[test]
fn precomputed_input_binding_shape_policies_match_mask_and_kv_alias_semantics() {
    let make_runnable = |mut graph: Graph| {
        graph.set_opset_import(String::new(), 23);
        let free: Vec<ValueId> = graph
            .values()
            .iter()
            .filter_map(|(vid, val)| {
                (val.producer().is_none()
                    && !graph.inputs().contains(&vid)
                    && !graph.initializers().contains_key(&vid))
                .then_some(vid)
            })
            .collect();
        for vid in free {
            graph.add_input(vid);
        }
        build_main_exec(graph)
    };

    // 1) Decode-freeze-safe-only mask (`Shape(mask)` consumed by `Expand`).
    let (decode_safe_graph, decode_safe_mask) = expand_mask_builder_graph(true);
    let exec_decode_safe = make_runnable(decode_safe_graph);
    assert_eq!(
        exec_decode_safe
            .input_binding_shape_policies
            .get(&decode_safe_mask),
        Some(&InputBindingShapePolicy {
            uses_physical_capacity: false,
            requires_physical_capacity: false,
            uses_padded_capacity: false,
            decode_freeze_safe_mask: true,
        })
    );
    let mut mask_buf = vec![0i64; 8];
    let spec = crate::tensor::ExternalMemorySpec::input(
        "attention_mask",
        None::<&str>,
        DataType::Int64,
        vec![1, 8],
        vec![1, 4],
        mask_buf.as_mut_ptr().cast(),
        mask_buf.len() * std::mem::size_of::<i64>(),
    );
    // SAFETY: `mask_buf` outlives `binding` and matches the declared shape/alignment.
    let binding = unsafe { exec_decode_safe.device_binding_from_external_memory(spec) }.unwrap();
    assert!(binding.exposes_logical_input_shape());
    assert!(binding.mask_decode_freeze_safe());

    // 2) Disqualified mask (`Expand` target from foreign input).
    let (foreign_graph, foreign_mask) = expand_mask_builder_graph(false);
    let exec_foreign = make_runnable(foreign_graph);
    assert_eq!(
        exec_foreign.input_binding_shape_policies.get(&foreign_mask),
        Some(&InputBindingShapePolicy {
            uses_physical_capacity: false,
            requires_physical_capacity: false,
            uses_padded_capacity: false,
            decode_freeze_safe_mask: false,
        })
    );
    let spec_foreign = crate::tensor::ExternalMemorySpec::input(
        "attention_mask",
        None::<&str>,
        DataType::Int64,
        vec![1, 8],
        vec![1, 4],
        mask_buf.as_mut_ptr().cast(),
        mask_buf.len() * std::mem::size_of::<i64>(),
    );
    // SAFETY: `mask_buf` outlives `binding_foreign`.
    let binding_foreign =
        unsafe { exec_foreign.device_binding_from_external_memory(spec_foreign) }.unwrap();
    assert!(binding_foreign.exposes_logical_input_shape());
    assert!(!binding_foreign.mask_decode_freeze_safe());

    // 3) Static padded-safe mask + KV alias input (`binds_output = true`).
    let mut kv_graph = Graph::new();
    kv_graph.set_opset_import(String::new(), 23);
    let mask = kv_graph.create_named_value("attention_mask", DataType::Int64, static_shape([1, 8]));
    let q = kv_graph.create_named_value("q", DataType::Float32, static_shape([1, 1, 1, 4]));
    let past_k =
        kv_graph.create_named_value("past_k", DataType::Float32, static_shape([1, 1, 8, 4]));
    let idx = kv_graph.create_named_value("idx", DataType::Int64, static_shape([1, 1, 1, 4]));
    let upd = kv_graph.create_named_value("upd", DataType::Float32, static_shape([1, 1, 1, 4]));
    for id in [mask, q, past_k, idx, upd] {
        kv_graph.add_input(id);
    }
    let present_k =
        kv_graph.create_named_value("present_k", DataType::Float32, static_shape([1, 1, 8, 4]));
    let mut scatter = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(past_k), Some(idx), Some(upd)],
        vec![present_k],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    kv_graph.insert_node(scatter);
    let mask_bool = kv_graph.create_value(DataType::Bool, static_shape([1, 8]));
    let mut cast = Node::new(NodeId(1), "Cast", vec![Some(mask)], vec![mask_bool]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Bool as i64));
    kv_graph.insert_node(cast);
    let attn_out = kv_graph.create_value(DataType::Float32, static_shape([1, 1, 1, 4]));
    kv_graph.insert_node(capacity_form_attention(2, q, mask_bool, attn_out));
    kv_graph.add_output(present_k);
    kv_graph.add_output(attn_out);

    let exec_kv = build_main_exec(kv_graph);
    assert_eq!(
        exec_kv.input_binding_shape_policies.get(&mask),
        Some(&InputBindingShapePolicy {
            uses_physical_capacity: false,
            requires_physical_capacity: false,
            uses_padded_capacity: true,
            decode_freeze_safe_mask: true,
        })
    );
    assert_eq!(
        exec_kv.input_binding_shape_policies.get(&past_k),
        Some(&InputBindingShapePolicy {
            uses_physical_capacity: false,
            requires_physical_capacity: false,
            uses_padded_capacity: false,
            decode_freeze_safe_mask: false,
        })
    );
    let mut kv_buf = vec![0f32; 32];
    let spec_kv = crate::tensor::ExternalMemorySpec::input(
        "past_k",
        Some("present_k"),
        DataType::Float32,
        vec![1, 1, 8, 4],
        vec![1, 1, 8, 4],
        kv_buf.as_mut_ptr().cast(),
        kv_buf.len() * std::mem::size_of::<f32>(),
    );
    // SAFETY: `kv_buf` outlives `kv_binding`.
    let kv_binding = unsafe { exec_kv.device_binding_from_external_memory(spec_kv) }.unwrap();
    assert!(kv_binding.exposes_logical_input_shape());
    assert!(!kv_binding.mask_decode_freeze_safe());
    assert!(!exec_kv.binding_consumers_use_physical_capacity(past_k));
    assert!(exec_kv.binding_consumers_use_padded_capacity(mask));
    assert!(exec_kv.binding_mask_is_decode_freeze_safe(mask));
    // Unrecognized input name defaults safely to `(false, false)`.
    let spec_unknown = crate::tensor::ExternalMemorySpec::input(
        "nonexistent_input",
        None::<&str>,
        DataType::Float32,
        vec![1, 4],
        vec![1, 4],
        kv_buf.as_mut_ptr().cast(),
        4 * std::mem::size_of::<f32>(),
    );
    // SAFETY: `kv_buf` outlives `unknown_binding`.
    let unknown_binding =
        unsafe { exec_kv.device_binding_from_external_memory(spec_unknown) }.unwrap();
    assert!(!unknown_binding.exposes_logical_input_shape());
    assert!(!unknown_binding.mask_decode_freeze_safe());
}

#[test]
fn shared_symbolic_kv_dim_downgrades_physical_capacity_when_any_peer_exposes_logical_extent() {
    use nxrt_ir::{Dim, SymbolId, static_shape};

    let build_graph = |with_sliding_peer: bool| {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 25);
        let batch = SymbolId(10);
        let past_tokens = SymbolId(11);
        let kv_shape = vec![
            Dim::Symbolic(batch),
            Dim::Static(1),
            Dim::Symbolic(past_tokens),
            Dim::Static(4),
        ];
        let q = g.create_named_value("q", DataType::Float32, static_shape([1, 1, 1, 4]));
        let mask = g.create_named_value("mask", DataType::Bool, static_shape([1, 8]));
        let full_k = g.create_named_value("full_k", DataType::Float32, kv_shape.clone());
        let full_v = g.create_named_value("full_v", DataType::Float32, kv_shape.clone());
        let peer_k = g.create_named_value("peer_k", DataType::Float32, kv_shape.clone());
        let peer_v = g.create_named_value("peer_v", DataType::Float32, kv_shape);
        for id in [q, mask, full_k, full_v, peer_k, peer_v] {
            g.add_input(id);
        }

        let out_full = g.create_value(DataType::Float32, static_shape([1, 1, 1, 4]));
        let out_full_k = g.create_value(DataType::Float32, static_shape([1, 1, 8, 4]));
        let out_full_v =
            g.create_named_value("out_full_v", DataType::Float32, static_shape([1, 1, 8, 4]));
        g.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![
                Some(q),
                Some(q),
                Some(q),
                Some(mask),
                Some(full_k),
                Some(full_v),
            ],
            vec![out_full, out_full_k, out_full_v],
        ));

        let out_peer = g.create_value(DataType::Float32, static_shape([1, 1, 1, 4]));
        let out_peer_k = g.create_value(DataType::Float32, static_shape([1, 1, 8, 4]));
        let out_peer_v = g.create_value(DataType::Float32, static_shape([1, 1, 8, 4]));
        let mut peer_attn = Node::new(
            NodeId(1),
            "Attention",
            vec![
                Some(q),
                Some(q),
                Some(q),
                Some(mask),
                Some(peer_k),
                Some(peer_v),
            ],
            vec![out_peer, out_peer_k, out_peer_v],
        );
        if with_sliding_peer {
            peer_attn
                .attributes
                .insert("left_window_size".into(), Attribute::Int(128));
        }
        g.insert_node(peer_attn);
        g.add_output(out_full);
        g.add_output(out_full_v);
        g.add_output(out_peer);

        let exec = build_main_exec(g);
        (exec, full_k, full_v, peer_k, peer_v)
    };

    // Control: when both peers use physical capacity, `past_tokens` binds
    // uniformly to physical capacity.
    let (exec_uniform, full_k, full_v, peer_k, peer_v) = build_graph(false);
    for vid in [full_k, full_v, peer_k, peer_v] {
        assert!(exec_uniform.binding_consumers_use_physical_capacity(vid));
    }

    // Mixed full + sliding-window attention (e.g. Gemma-3): sliding-window KV
    // exposes logical extent, so full-attention KV sharing `past_tokens` must
    // downgrade to logical extent too instead of triggering `SymbolConflict`.
    {
        let (exec_mixed, full_k, full_v, peer_k, peer_v) = build_graph(true);
        for vid in [full_k, full_v, peer_k, peer_v] {
            assert!(
                !exec_mixed.binding_consumers_use_physical_capacity(vid),
                "input {vid:?} sharing logical-only past_tokens must not bind physical capacity"
            );
        }
    }
    // Even when all peers statically support physical capacity on output-aliasing
    // bindings (`exec_uniform`), binding one peer input-only (`exposes_logical == true`)
    // and another output-aliasing (`exposes_logical == false`) with `logical < physical`
    // must reconcile the shared `past_tokens` symbol to logical extent at bind time
    // instead of failing `bind_symbols` with `SymbolConflict`.
    let mut exec_mixed_mode = exec_uniform;
    let full_k_binding = exec_mixed_mode
        .allocate_device_binding(
            "full_k".into(),
            None,
            DataType::Float32,
            vec![1, 1, 8, 4],
            vec![1, 1, 3, 4],
        )
        .unwrap();
    let full_v_binding = exec_mixed_mode
        .allocate_device_binding(
            "full_v".into(),
            Some("out_full_v".into()),
            DataType::Float32,
            vec![1, 1, 8, 4],
            vec![1, 1, 3, 4],
        )
        .unwrap();
    assert!(full_k_binding.exposes_logical_input_shape());
    assert!(!full_v_binding.exposes_logical_input_shape());
    let mut mixed_bindings = [full_k_binding, full_v_binding];
    let scope = BindingScope::persistent(
        &mut exec_mixed_mode,
        &mut mixed_bindings,
        PortGeometry::Current,
    )
    .unwrap();
    let bound = scope
        .executor
        .bind_symbols::<&Tensor>(&[], &scope.bindings)
        .unwrap();
    assert_eq!(bound.get(&SymbolId(11)), Some(&3));
    drop(scope);
    let ((), allocations) = count_host_allocations(|| {
        for _ in 0..8 {
            let scope = BindingScope::persistent(
                &mut exec_mixed_mode,
                &mut mixed_bindings,
                PortGeometry::Current,
            )
            .unwrap();
            assert_eq!(scope.bindings.inputs[&full_v].shape, [1, 1, 3, 4]);
        }
    });
    assert_eq!(allocations, 0);

    // Reuse the same table while projecting each owner in turn. The local
    // input IDs change, and stale entries must never supply a symbol.
    let [logical, physical] = &mut mixed_bindings;
    let mut check =
        |direct: &mut DeviceIoBinding, projected: RegionBinding<'_>, ids: [ValueId; 2]| {
            let mut projection = [projected];
            let mut scope = BindingScope::device(
                &mut exec_mixed_mode,
                std::slice::from_mut(direct),
                &mut projection,
                PortMode::Scoped(None),
            )
            .unwrap();
            scope.bindings.finish_ports();
            assert_eq!(scope.bindings.inputs.len(), 2);
            for id in ids {
                assert_eq!(scope.bindings.inputs[&id].shape, [1, 1, 3, 4]);
            }
        };
    check(
        physical,
        RegionBinding::new(logical, Some("peer_k".into()), None).unwrap(),
        [peer_k, full_v],
    );
    check(
        logical,
        RegionBinding::new(physical, Some("peer_v".into()), Some("out_full_v".into())).unwrap(),
        [full_k, peer_v],
    );
    let scope = BindingScope::persistent(
        &mut exec_mixed_mode,
        std::slice::from_mut(physical),
        PortGeometry::Current,
    )
    .unwrap();
    assert_eq!(scope.bindings.inputs[&full_v].shape, [1, 1, 8, 4]);
}
