use super::*;

#[test]
fn input_writeback_rows_are_checked_sorted_and_coalesced() {
    let ranges = input_writeback_ranges(&[3, 4, 2, 8], 2, 1, &[9, 2, 1, 2]).unwrap();
    assert_eq!(ranges, vec![32..96, 288..320]);
    assert_eq!(
        input_writeback_ranges(&[2, 3], 4, 0, &[1]).unwrap(),
        vec![12..24]
    );
    assert!(
        input_writeback_ranges(&[3, 4, 2, 8], 2, 1, &[])
            .unwrap()
            .is_empty()
    );
    assert!(input_writeback_ranges(&[3, 4, 2, 8], 2, 1, &[12]).is_err());
    assert!(input_writeback_ranges(&[3, 4], 2, 2, &[0]).is_err());
    assert!(input_writeback_ranges(&[3, -1], 2, 0, &[0]).is_err());
    assert!(input_writeback_ranges(&[i64::MAX, 4], 8, 0, &[0]).is_err());
}

fn empty_context(plan: &mut Plan) -> TranslationContext<'_> {
    TranslationContext::new(
        plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        mlxsys::mlx_stream {
            ctx: std::ptr::null_mut(),
        },
        &crate::resources::OperationResources::UNMANAGED,
    )
}

#[test]
fn empty_scan_template_restores_scope_on_success_and_error() {
    let mut plan = Plan::new(vec![]);
    let mut ctx = empty_context(&mut plan);
    let mut body = SubgraphDesc {
        local_initializer_names: Vec::new(),
        attr_name: "body".into(),
        input_names: vec![],
        output_names: vec![],
        nodes: vec![],
    };
    assert!(ctx.run_empty_scan_template(&body, &[]).is_ok());
    assert!(!ctx.empty_scan_template());
    body.input_names.push("missing".into());
    assert!(ctx.run_empty_scan_template(&body, &[]).is_err());
    assert!(!ctx.empty_scan_template());
    ctx.empty_scan_template = true;
    assert!(ctx.run_empty_scan_template(&body, &[]).is_err());
    assert!(ctx.empty_scan_template());
    body.input_names.clear();
    assert!(ctx.run_empty_scan_template(&body, &[]).is_ok());
    assert!(ctx.empty_scan_template());
}

#[test]
fn owned_initializer_cache_keys_preserve_storage_identity() {
    let mut first = ctx_input("cos", 0);
    let data = std::sync::Arc::new(crate::host_bytes::HostBytes::from(vec![0u8; 4]));
    first.source = Src::Initializer;
    first.init = Some(InitData {
        data: data.as_ptr().cast(),
        shape: vec![1],
        dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        count: 1,
        owned: Some(data),
    });
    assert_eq!(first.cache_key(), first.clone().cache_key());
    assert_ne!(first.cache_key(), ctx_input("cos", 0).cache_key());
    let mut second = first.clone();
    let data = std::sync::Arc::new(crate::host_bytes::HostBytes::from(vec![0u8; 4]));
    second.init.as_mut().unwrap().data = data.as_ptr().cast();
    second.init.as_mut().unwrap().owned = Some(data);
    assert_ne!(first.cache_key(), second.cache_key());
}

fn input(name: &str) -> TensorRef {
    TensorRef {
        name: name.to_string(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    }
}

fn ctx_input(name: &str, ctx_index: usize) -> TensorRef {
    TensorRef {
        name: name.to_string(),
        source: Src::CtxInput,
        ctx_index,
        constant: false,
        shape_const: false,
        init: None,
    }
}

fn output(name: &str) -> OutRef {
    OutRef {
        name: name.to_string(),
        external: false,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    }
}

fn node(op_type: &str, inputs: &[&str], output_name: &str) -> NodeDesc {
    let mut node = NodeDesc::new(
        op_type.to_string(),
        String::new(),
        29,
        crate::registry::CompileShapeSafety::Shapeless,
    );
    node.inputs = inputs.iter().map(|name| input(name)).collect();
    node.outputs = vec![output(output_name)];
    node
}

fn optimized_whisper_nodes(hidden_size: i64) -> Vec<NodeDesc> {
    let mut nodes = vec![
        node("Add", &["start", "length"], "limit"),
        node("Range", &["start", "limit", "step"], "range"),
        node("Unsqueeze", &["range", "axes"], "positions"),
        node("Concat", &["one", "batch"], "repeats"),
        node("Tile", &["positions", "repeats"], "tiled"),
        node("MultiHeadAttention", &["q", "k", "v"], "attention"),
    ];
    let mut vocab = node("MatMulNBits", &["hidden", "w", "s", "z"], "logits");
    vocab.ints.insert("bits".to_string(), 8);
    vocab.ints.insert("K".to_string(), hidden_size);
    vocab.ints.insert("N".to_string(), 51_865);
    nodes.push(vocab);
    while nodes.len() <= 32 {
        let index = nodes.len();
        nodes.push(node("Add", &["a", "b"], &format!("filler_{index}")));
    }
    nodes
}

#[test]
fn optimized_decoder_position_graph_gets_dedicated_stream() {
    let tiny = Plan::new(optimized_whisper_nodes(384));
    assert!(!tiny.native_attention_decode);
    assert!(tiny.dedicated_decode_stream);

    let base = Plan::new(optimized_whisper_nodes(512));
    assert!(!base.native_attention_decode);
    assert!(base.dedicated_decode_stream);

    let mut ambiguous = optimized_whisper_nodes(384);
    ambiguous.push(node("Range", &["x", "y", "z"], "another_range"));
    assert!(!Plan::new(ambiguous).dedicated_decode_stream);

    let no_attention = optimized_whisper_nodes(384)
        .into_iter()
        .filter(|node| node.op_type != "MultiHeadAttention")
        .collect();
    assert!(!Plan::new(no_attention).dedicated_decode_stream);

    let mut native_attention = optimized_whisper_nodes(384);
    native_attention
        .iter_mut()
        .find(|node| node.op_type == "MultiHeadAttention")
        .unwrap()
        .op_type = "Attention".to_string();
    assert!(Plan::new(native_attention).dedicated_decode_stream);
}

#[test]
fn stable_cross_inputs_require_a_boundary_kv_pair() {
    let mut cross = node("MultiHeadAttention", &["q", "k", "v"], "attention");
    cross.inputs[1] = ctx_input("k", 4);
    cross.inputs[2] = ctx_input("v", 5);
    let mut self_attention = node(
        "MultiHeadAttention",
        &["q", "k", "v", "bias", "mask", "rel", "past_k", "past_v"],
        "self_attention",
    );
    self_attention.inputs[6] = ctx_input("past_k", 6);
    self_attention.inputs[7] = ctx_input("past_v", 7);
    assert_eq!(
        Plan::new(vec![self_attention, cross]).stable_cross_ctx_indices,
        vec![4, 5]
    );

    let mut partial = node("MultiHeadAttention", &["q", "k", "v"], "attention");
    partial.inputs[1] = ctx_input("k", 4);
    assert!(Plan::new(vec![partial]).stable_cross_ctx_indices.is_empty());

    let mut native = node("Attention", &["q", "k", "v"], "attention");
    native.inputs[1] = ctx_input("k", 8);
    native.inputs[2] = ctx_input("v", 9);
    let mut native_self = node(
        "Attention",
        &["q", "k", "v", "mask", "past_k", "past_v"],
        "self_attention",
    );
    native_self.inputs[4] = ctx_input("past_k", 10);
    native_self.inputs[5] = ctx_input("past_v", 11);
    assert_eq!(
        Plan::new(vec![native_self, native]).stable_cross_ctx_indices,
        vec![8, 9]
    );

    let mut contrib = node("Attention", &["q", "w", "bias"], "attention");
    contrib.domain = "com.microsoft".to_string();
    contrib.inputs[1] = ctx_input("w", 8);
    contrib.inputs[2] = ctx_input("bias", 9);
    assert!(Plan::new(vec![contrib]).stable_cross_ctx_indices.is_empty());
}

#[test]
fn active_shadow_run_copies_unregistered_inputs_and_separates_unowned_wrappers() {
    use crate::shadow::{CompiledClusterBoundary, RootGraphProposal, ShadowPipeline};
    use std::collections::{HashMap, HashSet};

    let shadow = ShadowPipeline::new();
    let mut counts = HashMap::new();
    counts.insert("mid".to_string(), 1);
    shadow.record_root_graph(RootGraphProposal {
        all_claimed: true,
        cluster_count: 2,
        total_nodes: 2,
        has_subgraphs: false,
        root_outputs: HashSet::from(["out".to_string()]),
        consumer_cluster_counts: counts,
    });
    let c0_in = HashMap::from([("in".to_string(), 0)]);
    let c0_out = HashMap::from([("mid".to_string(), 0)]);
    let c1_in = HashMap::from([("mid".to_string(), 0)]);
    let c1_out = HashMap::from([("out".to_string(), 0)]);
    shadow.confirm_compiled(
        &[
            CompiledClusterBoundary {
                ctx_input_names: &c0_in,
                ctx_output_names: &c0_out,
                raw_node_count: 1,
            },
            CompiledClusterBoundary {
                ctx_input_names: &c1_in,
                ctx_output_names: &c1_out,
                raw_node_count: 1,
            },
        ],
        false,
    );
    shadow.on_run_start().unwrap();

    // Even if a plan disables shadow emission (e.g. `narrow_shared_kv`), an active shadowed
    // run must copy unregistered host inputs (>4 KiB) into MLX-owned storage (`input_arena`),
    // never borrowing unowned caller pointers into quarantine.
    let large = vec![3.0f32; 4096];
    let mut plan = Plan::new(vec![]);
    plan.narrow_shared_kv = true;
    let mut ctx = empty_context(&mut plan).with_shadow(&shadow);
    let raw = ctx.keep_runtime_input(
        large.as_ptr().cast(),
        &[4096],
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    );
    assert_eq!(ctx.input_arena.len(), 1);
    assert!(ctx.unowned_input_arena.is_empty());
    assert!(!std::ptr::eq(
        unsafe { mlxsys::mlx_array_data_uint8(raw).cast() },
        large.as_ptr()
    ));
    shadow.on_run_end().unwrap();

    // Outside an active shadowed run, any zero-copy `Array::from_data_managed` wrapper is kept
    // in `unowned_input_arena` (never `input_arena`) so quarantine never retains unowned views.
    let mut unshadowed_plan = Plan::new(vec![]);
    let mut unshadowed_ctx = empty_context(&mut unshadowed_plan);
    let raw2 = unshadowed_ctx.keep_runtime_input(
        large.as_ptr().cast(),
        &[4096],
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    );
    let aliased = std::ptr::eq(
        unsafe { mlxsys::mlx_array_data_uint8(raw2).cast() },
        large.as_ptr(),
    );
    if aliased {
        assert!(unshadowed_ctx.input_arena.is_empty());
        assert_eq!(unshadowed_ctx.unowned_input_arena.len(), 1);
    } else {
        assert_eq!(unshadowed_ctx.input_arena.len(), 1);
        assert!(unshadowed_ctx.unowned_input_arena.is_empty());
    }
}

#[test]
fn paged_attention_keeps_large_inputs_zero_copy_when_shadow_is_active() {
    use crate::shadow::{CompiledClusterBoundary, RootGraphProposal, ShadowPipeline};

    let mut plan = Plan::new(vec![node("PagedAttention", &["q", "k", "v"], "out")]);
    assert!(plan.has_paged_attention);

    let shadow = ShadowPipeline::new();
    let mut consumer_cluster_counts = HashMap::new();
    consumer_cluster_counts.insert("h".to_string(), 1);
    shadow.record_root_graph(RootGraphProposal {
        all_claimed: true,
        cluster_count: 2,
        total_nodes: 2,
        has_subgraphs: false,
        root_outputs: ["y".to_string()].into_iter().collect(),
        consumer_cluster_counts,
    });
    let c0_in = HashMap::from([("x".to_string(), 0)]);
    let c0_out = HashMap::from([("h".to_string(), 0)]);
    let c1_in = HashMap::from([("h".to_string(), 0)]);
    let c1_out = HashMap::from([("y".to_string(), 0)]);
    shadow.confirm_compiled(
        &[
            CompiledClusterBoundary {
                ctx_input_names: &c0_in,
                ctx_output_names: &c0_out,
                raw_node_count: 1,
            },
            CompiledClusterBoundary {
                ctx_input_names: &c1_in,
                ctx_output_names: &c1_out,
                raw_node_count: 1,
            },
        ],
        false,
    );
    shadow.on_run_start().unwrap();
    assert!(shadow.is_run_active());

    // Even while cross-partition shadow is active for sibling partitions,
    // a PagedAttention partition executes synchronously and keeps large
    // caller KV cache inputs zero-copy in unowned_input_arena.
    let large = vec![1.0f32; 4096];
    let mut ctx = empty_context(&mut plan).with_shadow(&shadow);
    assert!(!ctx.must_own_unregistered_inputs());
    assert!(!ctx.can_shadow_emit_inputs());
    let raw = ctx.keep_runtime_input(
        large.as_ptr().cast(),
        &[4096],
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    );
    let aliased = std::ptr::eq(
        unsafe { mlxsys::mlx_array_data_uint8(raw).cast() },
        large.as_ptr(),
    );
    if aliased {
        assert!(ctx.input_arena.is_empty());
        assert_eq!(ctx.unowned_input_arena.len(), 1);
    }
    shadow.on_run_end().unwrap();
}

#[test]
fn mid_graph_failed_eval_verifies_unowned_sync_and_drains_arenas() {
    let mut plan = Plan::new(vec![]);
    let large = vec![3.0f32; 4096];
    let gpu = crate::mlx::Stream::new_default_gpu();
    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        gpu.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );
    let raw = ctx.keep_runtime_input(
        large.as_ptr().cast(),
        &[4096],
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    );
    let aliased = std::ptr::eq(
        unsafe { mlxsys::mlx_array_data_uint8(raw).cast() },
        large.as_ptr(),
    );
    let mut eval_handles = VectorArray::new();
    eval_handles.append(raw);
    let stream = ctx.stream;
    if aliased {
        assert_eq!(ctx.unowned_input_arena.len(), 1);
        // Fault-injected sync failure with unowned caller buffers bound must fail the sync check.
        let err = crate::shadow::check_unowned_sync_streams(
            stream,
            false,
            ctx.unowned_input_arena.len(),
            "mid-graph contiguous evaluation",
        )
        .expect_err("failed sync with bound unowned inputs must trigger abort guard");
        assert!(err.contains("mid-graph contiguous evaluation"));
    }
    // Live stream synchronization drains both arenas safely before caller memory drops.
    ctx.handle_failed_eval(stream, eval_handles, "mid-graph contiguous evaluation");
    assert!(ctx.unowned_input_arena.is_empty());
    assert!(ctx.input_arena.is_empty());
    drop(ctx);
    drop(large);
}

#[test]
fn registered_wrap_borrow_blocks_aliased_output_from_skipping_sync() {
    let mut plan = Plan::new(vec![]);
    let gpu = crate::mlx::Stream::new_default_gpu();
    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        gpu.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );
    let backing = vec![7.0f32; 4096];
    let aliased = Array::from_data_managed(
        backing.as_ptr().cast(),
        &[4096],
        mlxsys::mlx_dtype__MLX_FLOAT32,
    );
    let owned = Array::from_data(
        backing.as_ptr().cast(),
        &[4096],
        mlxsys::mlx_dtype__MLX_FLOAT32,
    );
    let raw = ctx.retain_registered_input_wrap(
        backing.as_ptr().cast(),
        &[4096],
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        aliased.retained().expect("retain aliased"),
    );
    assert_eq!(ctx.unowned_input_arena.len(), 1);

    let mut outs_aliased = VectorArray::new();
    outs_aliased.append(raw);
    assert!(
        !outputs_disjoint_from_unowned(
            &outs_aliased,
            1,
            &ctx.unowned_borrowed_ranges,
            ctx.unowned_borrow_unknown_len,
        ),
        "output aliasing a registered caller-backed wrap must not bypass stream sync"
    );

    let mut outs_owned = VectorArray::new();
    outs_owned.append(owned.as_raw());
    assert!(
        outputs_disjoint_from_unowned(
            &outs_owned,
            1,
            &ctx.unowned_borrowed_ranges,
            ctx.unowned_borrow_unknown_len,
        ),
        "distinct MLX-owned output should remain disjoint from caller-backed wrap"
    );

    // Unrepresentable shape byte length must conservatively force stream sync.
    ctx.retain_registered_input_wrap(
        backing.as_ptr().cast(),
        &[-1],
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        aliased.retained().expect("retain aliased unknown len"),
    );
    assert!(
        !outputs_disjoint_from_unowned(
            &outs_owned,
            1,
            &ctx.unowned_borrowed_ranges,
            ctx.unowned_borrow_unknown_len,
        ),
        "unknown borrow length must conservatively force stream sync"
    );
    drop(outs_aliased);
    drop(outs_owned);
    drop(aliased);
    drop(owned);
    drop(ctx);
    drop(backing);
}
