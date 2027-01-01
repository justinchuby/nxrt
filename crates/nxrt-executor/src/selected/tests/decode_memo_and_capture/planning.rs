use super::*;

// An unresolved dim that IS a recognized context/sequence axis resolves to the
// physically-allocated KV capacity (the extent bound to another growing symbol
// this prepare call) — the #1020 fix. Mirrors `v_model.Unsqueeze_16`: an MLA
// value-path sequence symbol shape inference never unified with the KV axis.
#[test]
fn prepare_workspace_binds_unresolved_context_axis_to_kv_capacity() {
    let mut graph = minimal_workspace_graph();
    let kv_seq = graph.create_symbol(Some("total_seq".into()));
    let v_seq = graph.create_symbol(Some("v_seq".into()));
    let v = graph.create_named_value(
        "v_model.Unsqueeze_16",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(16),
            Dim::Symbolic(v_seq),
            Dim::Static(128),
        ],
    );
    let mut exec = workspace_executor(graph);
    exec.capture_growing_symbols.extend([kv_seq, v_seq]);
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    // Only the KV axis is bound (to physical capacity 2048); `v_seq` is unbound.
    let mut symbols = HashMap::new();
    symbols.insert(kv_seq, 2048usize);
    let node = Node::new(NodeId(40), "Attention", vec![Some(v)], vec![]);
    let resolved = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(40),
            &node,
            3,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .expect("a context/sequence axis must resolve to its bounded extent");
    match resolved {
        PlannedInputShape::Bounded { dims, applied } => {
            assert_eq!(dims, vec![1, 16, 2048, 128]);
            assert_eq!(applied, vec![(2, v_seq, AxisBound::KvCapacity(2048))]);
        }
        other => panic!("expected a bounded over-reservation, got {other:?}"),
    }
}

// A context/sequence axis whose model-declared maximum EXCEEDS the currently
// bound KV capacity is reserved against the LARGER of the two, so a bounded
// reservation can never under-reserve (the corruption class #945/#947 warns of).
#[test]
fn prepare_workspace_context_axis_never_under_reserves_below_declared_max() {
    let mut graph = minimal_workspace_graph();
    let kv_seq = graph.create_symbol(Some("total_seq".into()));
    let v_seq = graph.create_symbol(Some("v_seq".into()));
    graph.symbol_constraints.get_mut(&v_seq).unwrap().max = Some(8192);
    let v = graph.create_named_value(
        "v",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Symbolic(v_seq), Dim::Static(16)],
    );
    let mut exec = workspace_executor(graph);
    exec.capture_growing_symbols.extend([kv_seq, v_seq]);
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    let mut symbols = HashMap::new();
    symbols.insert(kv_seq, 2048usize);
    let node = Node::new(NodeId(1), "Attention", vec![Some(v)], vec![]);
    let resolved = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(1),
            &node,
            0,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    match resolved {
        PlannedInputShape::Bounded { dims, applied } => {
            assert_eq!(dims, vec![1, 8192, 16]);
            assert_eq!(applied, vec![(1, v_seq, AxisBound::KvCapacity(8192))]);
        }
        other => panic!("expected a bounded over-reservation, got {other:?}"),
    }
}

// An unresolved dim that carries its own configured maximum (a declared
// `max_seq_len`-style ceiling) but is not a growing symbol is reserved against
// that maximum.
#[test]
fn prepare_workspace_binds_unresolved_axis_to_configured_max() {
    let mut graph = minimal_workspace_graph();
    let seq = graph.create_symbol(Some("seq_len".into()));
    graph.symbol_constraints.get_mut(&seq).unwrap().max = Some(4096);
    let v = graph.create_named_value(
        "bounded_value",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(seq), Dim::Static(64)],
    );
    let mut exec = workspace_executor(graph);
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    let symbols = HashMap::new();
    let node = Node::new(NodeId(9), "Attention", vec![Some(v)], vec![]);
    let resolved = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(9),
            &node,
            1,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    match resolved {
        PlannedInputShape::Bounded { dims, applied } => {
            assert_eq!(dims, vec![2, 4096, 64]);
            assert_eq!(applied, vec![(1, seq, AxisBound::ConfiguredMax(4096))]);
        }
        other => panic!("expected a bounded over-reservation, got {other:?}"),
    }
}

// A dim that is unresolved for any OTHER reason — neither a known
// context/sequence axis nor an axis with a configured maximum — must keep
// failing. Reserving against a guess there would silently under-reserve.
#[test]
fn prepare_workspace_defers_unresolved_unbounded_axis() {
    let mut graph = minimal_workspace_graph();
    let mystery = graph.create_symbol(Some("data_dependent".into()));
    let v = graph.create_named_value(
        "mystery_value",
        DataType::Float32,
        vec![Dim::Static(4), Dim::Symbolic(mystery)],
    );
    let mut exec = workspace_executor(graph);
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    let symbols = HashMap::new();
    let node = Node::new(NodeId(7), "Attention", vec![Some(v)], vec![]);
    let planned = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(7),
            &node,
            0,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    let PlannedInputShape::Deferred(msg) = planned else {
        panic!("unbounded dimensions must remain explicitly deferred");
    };
    assert!(
        msg.contains("genuinely unknown"),
        "the error must name the unbounded-guess hazard, got: {msg}"
    );
    assert!(
        msg.contains("data_dependent"),
        "the error must name the unresolved symbol, got: {msg}"
    );
}

// Regression guard: a fully-resolvable input still resolves EXACTLY (never via a
// bound), so graphs that already resolved keep byte-identical reservations.
#[test]
fn prepare_workspace_exact_resolution_is_unchanged() {
    let mut graph = minimal_workspace_graph();
    let seq = graph.create_symbol(Some("seq".into()));
    let v = graph.create_named_value(
        "exact_value",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Symbolic(seq), Dim::Static(8)],
    );
    let mut exec = workspace_executor(graph);
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    let mut symbols = HashMap::new();
    symbols.insert(seq, 12usize);
    let node = Node::new(NodeId(3), "Attention", vec![Some(v)], vec![]);
    let resolved = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(3),
            &node,
            0,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert_eq!(resolved, PlannedInputShape::Exact(vec![1, 12, 8]));
    assert_eq!(resolved.dims(), Some(&[1, 12, 8][..]));
}

// DeepSeek-V2-Lite's MoE gate flattens `[batch, sequence, hidden]` through
// `Reshape([-1, hidden]) -> Cast -> MatMul`. The loader shape for the flattened
// value is a derived symbol (`batch * sequence`) that is not directly bound as a
// graph input, but the producer chain is statically shape-deterministic for the
// current run. Prepare-only planning must recover that exact runtime extent
// instead of falling back to a huge max-sequence reservation or rejecting it as
// data-dependent.
#[test]
fn prepare_workspace_resolves_reshape_flatten_chain_exactly() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let batch = graph.create_symbol(Some("batch".into()));
    let seq = graph.create_symbol(Some("sequence_len".into()));
    let flat = graph.create_symbol(Some("batch_times_sequence".into()));
    let x = graph.create_named_value(
        "hidden",
        DataType::Float32,
        vec![Dim::Symbolic(batch), Dim::Symbolic(seq), Dim::Static(2048)],
    );
    graph.add_input(x);
    let shape = graph.create_named_value("reshape_shape", DataType::Int64, static_shape([2]));
    let mut constant = Node::new(NodeId(0), "Constant", vec![], vec![shape]);
    constant
        .attributes
        .insert("value_ints".into(), Attribute::Ints(vec![-1, 2048]));
    graph.insert_node(constant);
    let reshaped = graph.create_named_value(
        "v_model.layers.1.mlp.moe.Reshape_78",
        DataType::Float32,
        vec![Dim::Symbolic(flat), Dim::Static(2048)],
    );
    graph.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(x), Some(shape)],
        vec![reshaped],
    ));
    let cast = graph.create_named_value(
        "v_model.layers.1.mlp.moe.Cast_79",
        DataType::Float32,
        vec![Dim::Symbolic(flat), Dim::Static(2048)],
    );
    graph.insert_node(Node::new(
        NodeId(2),
        "Cast",
        vec![Some(reshaped)],
        vec![cast],
    ));
    let weight =
        graph.create_named_value("gate.weight", DataType::Float32, static_shape([2048, 64]));
    graph.add_input(weight);
    let out = graph.create_named_value(
        "gate",
        DataType::Float32,
        vec![Dim::Symbolic(flat), Dim::Static(64)],
    );
    graph.add_output(out);
    let matmul = Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(cast), Some(weight)],
        vec![out],
    );
    graph.insert_node(matmul.clone());

    let mut exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    exec.value_shapes
        .insert(cast, exec.graph.value(cast).tensor_shape().cloned());
    let mut symbols = HashMap::new();
    symbols.insert(batch, 1);
    symbols.insert(seq, 5);

    let resolved = exec
        .resolve_workspace_input_shape(
            cast,
            &symbols,
            NodeId(3),
            &matmul,
            0,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert_eq!(resolved, PlannedInputShape::Exact(vec![5, 2048]));
}

/// A borrowed input buffer must never escape into cross-run sequence storage.
///
/// `read_seq_element` promotes a value's buffer into a `TensorBackingOwner` that
/// `restore_shared_buffers` reinstates on the *next* run. A zero-copy input
/// alias is only valid for the run that created it, so promoting the alias
/// would leave `buffers[input]` pointing at a caller tensor that has already
/// been dropped — and the next `copy_from_host` would write through it.
///
/// Falsifier: delete the `is_borrowed` branch in `read_seq_element` and this
/// test fails on the `!is_borrowed()` assertion (and, with a differently
/// aligned second input, aborts inside the allocator).
#[test]
fn sequence_promotion_never_retains_a_borrowed_input_alias() {
    use nxrt_ir::{TensorData, WeightRef, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let zero = graph.create_named_value("zero", DataType::Int64, static_shape([]));
    graph.set_initializer(
        zero,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let seq = graph.create_value(DataType::Float32, static_shape([]));
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceConstruct",
        vec![Some(input)],
        vec![seq],
    ));
    let at = graph.create_value(DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(1),
        "SequenceAt",
        vec![Some(seq), Some(zero)],
        vec![at],
    ));
    graph.add_output(at);

    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let vid = executor.input_ports.index["input"];
    let first = Tensor::from_f32(&[2], &[1.0, 2.0]).unwrap();
    let first_ptr = first.as_bytes().as_ptr() as usize;
    assert_eq!(
        executor.run(&[("input", &first)]).unwrap()[0].to_vec_f32(),
        vec![1.0, 2.0]
    );
    drop(first);

    let installed = &executor.buffers[&vid];
    assert!(
        !installed.is_borrowed(),
        "input buffer is still a borrowed alias after the run that borrowed it"
    );
    assert_ne!(
        installed.as_ptr() as usize,
        first_ptr,
        "input buffer still points at the (now dropped) caller tensor"
    );

    // A second run must read the new tensor, not stale storage, and must not
    // write through any retained alias.
    let second = Tensor::from_f32(&[2], &[3.0, 4.0]).unwrap();
    assert_eq!(
        executor.run(&[("input", &second)]).unwrap()[0].to_vec_f32(),
        vec![3.0, 4.0]
    );
    assert!(!executor.buffers[&vid].is_borrowed());
    assert!(executor.parked_input_buffers.is_empty());
}

#[test]
fn consumed_attention_present_resolves_to_bound_physical_capacity() {
    use nxrt_ir::DeviceId;

    // A shared-KV layer consumes present_k. Its eager input shape must be the
    // bound physical capacity, as capture seeds it, so the eager warmup and
    // the capture share one kernel instance.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let sym = Dim::Symbolic;
    let st = Dim::Static;
    let batch = graph.create_symbol(Some("batch".into()));
    let past_seq = graph.create_symbol(Some("past_seq".into()));
    let total_seq = graph.create_symbol(Some("total_seq".into()));
    let present_seq = graph.create_symbol(None);
    let current = |graph: &mut Graph, name: &str| {
        graph.create_named_value(name, DataType::Float32, vec![sym(batch), st(2), st(1), st(4)])
    };
    let (q, k, v) = (current(&mut graph, "q"), current(&mut graph, "k"), current(&mut graph, "v"));
    let mask = graph.create_named_value(
        "attn_mask",
        DataType::Bool,
        vec![sym(batch), st(1), st(1), sym(total_seq)],
    );
    let past = |graph: &mut Graph, name: &str| {
        graph.create_named_value(name, DataType::Float32, vec![sym(batch), st(2), sym(past_seq), st(4)])
    };
    let (past_k, past_v) = (past(&mut graph, "past_k"), past(&mut graph, "past_v"));
    for input in [q, k, v, mask, past_k, past_v] {
        graph.add_input(input);
    }
    let y = current(&mut graph, "y");
    let present = |graph: &mut Graph, name: &str| {
        graph.create_named_value(name, DataType::Float32, vec![sym(batch), st(2), sym(present_seq), st(4)])
    };
    let (present_k, present_v) = (present(&mut graph, "present_k"), present(&mut graph, "present_v"));
    let shared = present(&mut graph, "shared");
    for output in [y, present_k, present_v, shared] {
        graph.add_output(output);
    }
    let mut attn = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask), Some(past_k), Some(past_v)],
        vec![y, present_k, present_v],
    );
    attn.attributes.insert("is_causal".into(), Attribute::Int(1));
    graph.insert_node(attn);
    graph.insert_node(Node::new(NodeId(1), "Relu", vec![Some(present_k)], vec![shared]));
    let mut exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let capacity = vec![1, 2, 16, 4];
    let bound = |ptr, accepts_subshape| ExternalValue {
        backing_source: None,
        dtype: DataType::Float32,
        shape: capacity.clone(),
        accepts_subshape,
        strides: None,
        fixed_stride_shape: None,
        ptr,
        len: 16 * 2 * 4 * 4,
        alignment: 64,
        device: DeviceId::new(DeviceType::Cpu, 0),
    };
    let mut external = ExternalBindings::default();
    external.inputs.insert(past_k, bound(0x1000, false));
    external.inputs.insert(past_v, bound(0x2000, false));
    external.outputs.insert(present_k, bound(0x1000, true));
    external.outputs.insert(present_v, bound(0x2000, true));

    let position = |op: &str| {
        exec.plan
            .iter()
            .position(|step| exec.graph.node(step.node_id).op_type == op)
            .unwrap()
    };
    let (attention, relu) = (position("Attention"), position("Relu"));
    let input_shapes = vec![
        vec![1, 2, 1, 4],
        vec![1, 2, 1, 4],
        vec![1, 2, 1, 4],
        vec![1, 1, 1, 17],
        capacity.clone(),
        capacity.clone(),
    ];
    let record = |exec: &mut Executor, logical: &[usize]| {
        let mut resolved = FastMap::default();
        resolved.insert(y, vec![1, 2, 1, 4]);
        resolved.insert(present_k, logical.to_vec());
        resolved.insert(present_v, logical.to_vec());
        let step = &exec.plan[attention];
        let shapes = exec
            .resolve_node_outputs(
                Vec::new(),
                step.node_id,
                &step.inputs,
                &step.outputs,
                &step.input_dtypes,
                &input_shapes,
                &mut resolved,
                &external,
            )
            .unwrap();
        assert_eq!(shapes[1], capacity);
        let mut bound = FastMap::default();
        crate::selected::dispatch::record_bound_present_input_shapes(
            &exec.graph,
            exec.graph.node(step.node_id),
            &step.outputs,
            &shapes,
            &resolved,
            &mut bound,
        );
        assert_eq!(resolved[&present_k], logical, "memoized shapes stay inferred");
        exec.bound_present_input_shapes = bound;
        exec.refill_input_shapes(relu, &resolved);
        exec.scratch_input_shapes[0].clone()
    };
    // `past + current` over a capacity-bound past over-counts by one row; the
    // consumer reads the bound buffer and must see its physical extent.
    assert_eq!(record(&mut exec, &[1, 2, 17, 4]), capacity);
    assert!(!exec.bound_present_input_shapes.contains_key(&present_v), "terminal present is not recorded");
    // A logical extent inside a larger bound buffer stays authoritative.
    assert_eq!(record(&mut exec, &[1, 2, 3, 4]), vec![1, 2, 3, 4]);
    assert!(exec.bound_present_input_shapes.is_empty());
}

#[test]
fn capacity_kv_output_shapes_seed_only_for_pinned_capacity_attention() {
    use nxrt_ir::DeviceId;

    let build_attention_graph = |with_mask: bool| {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);

        let sym = Dim::Symbolic;
        let st = Dim::Static;
        let batch = graph.create_symbol(Some("batch".into()));
        let past_seq = graph.create_symbol(Some("past_seq".into()));
        let total_seq = graph.create_symbol(Some("total_seq".into()));
        let present_seq = graph.create_symbol(None);

        let q = graph.create_named_value("q", DataType::Float32, vec![sym(batch), st(2), st(1), st(4)]);
        let k = graph.create_named_value("k", DataType::Float32, vec![sym(batch), st(2), st(1), st(4)]);
        let v = graph.create_named_value("v", DataType::Float32, vec![sym(batch), st(2), st(1), st(4)]);
        let mask = with_mask.then(|| {
            let m = graph.create_named_value(
                "attn_mask",
                DataType::Bool,
                vec![sym(batch), st(1), st(1), sym(total_seq)],
            );
            graph.add_input(m);
            m
        });
        let past_k = graph.create_named_value(
            "past_k",
            DataType::Float32,
            vec![sym(batch), st(2), sym(past_seq), st(4)],
        );
        let past_v = graph.create_named_value(
            "past_v",
            DataType::Float32,
            vec![sym(batch), st(2), sym(past_seq), st(4)],
        );
        for &inp in &[q, k, v, past_k, past_v] {
            graph.add_input(inp);
        }

        let out_y = graph.create_named_value("y", DataType::Float32, vec![sym(batch), st(2), st(1), st(4)]);
        let present_k = graph.create_named_value(
            "present_k",
            DataType::Float32,
            vec![sym(batch), st(2), sym(present_seq), st(4)],
        );
        let present_v = graph.create_named_value(
            "present_v",
            DataType::Float32,
            vec![sym(batch), st(2), sym(present_seq), st(4)],
        );
        for &out in &[out_y, present_k, present_v] {
            graph.add_output(out);
        }

        let mut attn = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), mask, Some(past_k), Some(past_v)],
            vec![out_y, present_k, present_v],
        );
        attn.attributes.insert("is_causal".into(), Attribute::Int(1));
        graph.insert_node(attn);
        (graph, past_k, past_v, present_k, present_v)
    };

    let make_ext_val = |shape: Vec<usize>, ptr: usize| ExternalValue {
        backing_source: None,
        dtype: DataType::Float32,
        shape,
        accepts_subshape: true,
        strides: None,
        fixed_stride_shape: None,
        ptr,
        len: 2 * 16 * 4 * 4,
        alignment: 64,
        device: DeviceId::new(DeviceType::Cpu, 0),
    };

    // Masked (capacity-form) Attention: unseeded before pinning and unseeded
    // without matched past-KV external bindings; seeded to physical capacity
    // once KV symbols are pinned and both past/present KV buffers match.
    let (graph, past_k, past_v, present_k, present_v) = build_attention_graph(true);
    let mut exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let mut external = ExternalBindings::default();
    let cap_shape = vec![1, 2, 16, 4];
    external
        .outputs
        .insert(present_k, make_ext_val(cap_shape.clone(), 0x1000));
    external
        .outputs
        .insert(present_v, make_ext_val(cap_shape.clone(), 0x1400));

    let mut resolved = FastMap::default();
    exec.seed_capacity_kv_output_shapes(&mut resolved, &external);
    assert!(
        !resolved.contains_key(&present_k) && !resolved.contains_key(&present_v),
        "growing-KV Attention must not seed present_k/present_v before pinning"
    );

    assert!(exec.pin_fixed_capacity_kv_capture_symbols() > 0);
    exec.seed_capacity_kv_output_shapes(&mut resolved, &external);
    assert!(
        !resolved.contains_key(&present_k) && !resolved.contains_key(&present_v),
        "Attention must not seed present_k/present_v without matching external past_k/past_v bindings"
    );

    // The native decoder binds physical-capacity past KV exactly.
    let exact = |ptr| ExternalValue {
        accepts_subshape: false,
        ..make_ext_val(cap_shape.clone(), ptr)
    };
    external.inputs.insert(past_k, exact(0x1000));
    external.inputs.insert(past_v, exact(0x1400));
    exec.seed_capacity_kv_output_shapes(&mut resolved, &external);
    assert_eq!(resolved.get(&present_k), Some(&cap_shape));
    assert_eq!(resolved.get(&present_v), Some(&cap_shape));
    resolved.clear();

    external
        .inputs
        .insert(past_k, make_ext_val(cap_shape.clone(), 0x1000));
    external
        .inputs
        .insert(past_v, make_ext_val(cap_shape.clone(), 0x1400));
    exec.seed_capacity_kv_output_shapes(&mut resolved, &external);
    assert_eq!(resolved.get(&present_k), Some(&cap_shape));
    assert_eq!(resolved.get(&present_v), Some(&cap_shape));

    // Mask-less Attention is growing-KV, never capacity-form: must stay unseeded.
    let (maskless_graph, mpk, mpv, mk, mv) = build_attention_graph(false);
    let mut maskless_exec = crate::session_build::build(
        maskless_graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(maskless_exec.pin_fixed_capacity_kv_capture_symbols(), 0);
    let mut maskless_resolved = FastMap::default();
    let mut maskless_ext = ExternalBindings::default();
    maskless_ext
        .inputs
        .insert(mpk, make_ext_val(cap_shape.clone(), 0x2000));
    maskless_ext
        .inputs
        .insert(mpv, make_ext_val(cap_shape.clone(), 0x2400));
    maskless_ext
        .outputs
        .insert(mk, make_ext_val(cap_shape.clone(), 0x2000));
    maskless_ext
        .outputs
        .insert(mv, make_ext_val(cap_shape.clone(), 0x2400));
    maskless_exec.seed_capacity_kv_output_shapes(&mut maskless_resolved, &maskless_ext);
    assert!(
        !maskless_resolved.contains_key(&mk) && !maskless_resolved.contains_key(&mv),
        "mask-less growing Attention must never seed physical capacity shapes"
    );
}
