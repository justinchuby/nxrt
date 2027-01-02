use super::*;

#[test]
fn dft_device_axis_is_symbolic_and_never_dereferenced() {
    let data = vec![0.0f32; 48];
    let x = f32_data(&[1, 8, 6, 1], &[48, 6, 1, 1], &data);
    let absent_length = TensorView::absent(DataType::Int64);
    let device_axis = TensorView::new(
        DevicePtr(std::ptr::dangling::<i64>().cast()),
        DataType::Int64,
        &[],
        &[],
        DeviceId::cuda(0),
    );
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "DFT",
        vec![Some(nxrt_ir::ValueId(0)), None, Some(nxrt_ir::ValueId(2))],
        vec![nxrt_ir::ValueId(3)],
    );
    node.version = Some(20);
    node.attributes
        .insert("onesided".into(), nxrt_ir::Attribute::Int(1));
    assert_eq!(
        infer_shared_node(&node, &[x, absent_length, device_axis]),
        SharedShapeResult::SymbolicOrUnknown
    );
    let strategy = ShapeInference::for_node(
        &node,
        &[vec![Some(1), Some(8), Some(6), Some(1)], vec![], vec![]],
        1,
    );
    let error = infer(&strategy, &[x, absent_length, device_axis]).unwrap_err();
    assert!(error.contains("host cannot read"), "{error}");
}

#[test]
fn dft_real_input_produces_a_complex_last_dim() {
    // [batch=2, signal=8, real=1] -> [2, 8, 2]. The last dim must become 2
    // even though the input is real; a rule that copied it through would
    // answer 1 and the kernel would reject the buffer.
    let buf = vec![0.0f32; 16];
    let x = f32_data(&[2, 8, 1], &[8, 1, 1], &buf);
    assert_eq!(
        infer(
            &ShapeInference::Dft {
                inverse: false,
                onesided: false,
                axis_attr: Some(1),
                default_axis: 1,
            },
            &[x]
        )
        .unwrap(),
        vec![vec![2, 8, 2]]
    );
}

#[test]
fn dft_onesided_halves_the_signal_axis() {
    // n=8 -> 8/2+1 = 5. This is the whole point of `onesided`, and a rule
    // that ignored the attribute would answer 8.
    let buf = vec![0.0f32; 16];
    let x = f32_data(&[2, 8, 1], &[8, 1, 1], &buf);
    assert_eq!(
        infer(
            &ShapeInference::Dft {
                inverse: false,
                onesided: true,
                axis_attr: Some(1),
                default_axis: 1,
            },
            &[x]
        )
        .unwrap(),
        vec![vec![2, 5, 2]]
    );
}

#[test]
fn dft_length_input_overrides_the_signal_extent() {
    // dft_length=4 against a signal of 8: the output follows the request,
    // not the input extent.
    let buf = vec![0.0f32; 16];
    let x = f32_data(&[2, 8, 1], &[8, 1, 1], &buf);
    let n = [4i64];
    let len = i64_scalar(&n, &[1], &[1]);
    assert_eq!(
        infer(
            &ShapeInference::Dft {
                inverse: false,
                onesided: false,
                axis_attr: Some(1),
                default_axis: 1,
            },
            &[x, len]
        )
        .unwrap(),
        vec![vec![2, 4, 2]]
    );
}

#[test]
fn dft_opset20_reads_the_axis_from_input_two() {
    // The axis input must win over the attribute. Attribute says 1, input
    // says 0 — a rule that ignored the input would resize the wrong axis.
    let buf = vec![0.0f32; 12];
    let x = f32_data(&[3, 4, 1], &[4, 1, 1], &buf);
    let no_len = TensorView::absent(DataType::Int64);
    let a = [0i64];
    let axis_in = i64_scalar(&a, &[1], &[1]);
    assert_eq!(
        infer(
            &ShapeInference::Dft {
                inverse: false,
                onesided: true,
                axis_attr: Some(1),
                default_axis: 1,
            },
            &[x, no_len, axis_in]
        )
        .unwrap(),
        // axis 0 of extent 3, onesided -> 3/2+1 = 2
        vec![vec![2, 4, 2]]
    );
}

#[test]
fn dft_real_inverse_shared_and_fallback_shapes_are_full_and_real() {
    let buf = [0f32; 12];
    let x = f32_data(&[2, 3, 2], &[6, 2, 1], &buf);
    let strategy = ShapeInference::Dft {
        inverse: true,
        onesided: true,
        axis_attr: None,
        default_axis: -2,
    };
    assert_eq!(
        infer(&strategy, std::slice::from_ref(&x)).unwrap(),
        vec![vec![2, 4, 1]]
    );
    let length = [5i64];
    let len = i64_scalar(&length, &[], &[]);
    assert_eq!(infer(&strategy, &[x, len]).unwrap(), vec![vec![2, 5, 1]]);
    for version in [17, 20] {
        let mut node = Node::new(
            nxrt_ir::NodeId(0),
            "DFT",
            vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
            vec![nxrt_ir::ValueId(2)],
        );
        node.version = Some(version);
        node.attributes
            .insert("inverse".into(), nxrt_ir::Attribute::Int(1));
        node.attributes
            .insert("onesided".into(), nxrt_ir::Attribute::Int(1));
        if version < 20 {
            node.attributes
                .insert("axis".into(), nxrt_ir::Attribute::Int(-2));
        }
        let shared = ShapeInference::for_node(&node, &[vec![Some(2), Some(3), Some(2)], vec![]], 1);
        assert_eq!(infer(&shared, &[x, len]).unwrap(), vec![vec![2, 5, 1]]);
    }
}

#[test]
fn dft_refuses_the_complex_dim_as_the_signal_axis() {
    let buf = vec![0.0f32; 16];
    let x = f32_data(&[2, 8, 1], &[8, 1, 1], &buf);
    let err = infer(
        &ShapeInference::Dft {
            inverse: false,
            onesided: false,
            axis_attr: Some(-1),
            default_axis: 1,
        },
        &[x],
    )
    .unwrap_err();
    assert!(
        err.contains("complex component"),
        "error should name the reason: {err}"
    );
}

#[test]
fn compress_axis_extent_is_the_condition_popcount() {
    // 3x4, compress along axis 1 keeping columns 0 and 2.
    let buf = vec![0.0f32; 12];
    let data = f32_data(&[3, 4], &[4, 1], &buf);
    let bits = [1u8, 0, 1, 0];
    let cond = bool_condition(&bits, &[4], &[1]);
    assert_eq!(
        infer(&ShapeInference::Compress { axis: Some(1) }, &[data, cond]).unwrap(),
        vec![vec![3, 2]]
    );
}

#[test]
fn compress_without_axis_flattens_first() {
    // No axis: the input is flattened, so the output is 1-D of the popcount.
    let buf = vec![0.0f32; 6];
    let data = f32_data(&[2, 3], &[3, 1], &buf);
    let bits = [1u8, 1, 0, 1, 0, 0];
    let cond = bool_condition(&bits, &[6], &[1]);
    assert_eq!(
        infer(&ShapeInference::Compress { axis: None }, &[data, cond]).unwrap(),
        vec![vec![3]]
    );
}

#[test]
fn compress_ignores_condition_entries_past_the_axis() {
    // The spec selects over the overlap: a condition longer than the axis
    // does not invent rows. Picking a *true* entry past the end is what
    // makes this discriminating — a rule that counted the whole condition
    // would answer 3 here instead of 2.
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3], &[1], &buf);
    let bits = [1u8, 0, 1, 1, 1];
    let cond = bool_condition(&bits, &[5], &[1]);
    assert_eq!(
        infer(&ShapeInference::Compress { axis: Some(0) }, &[data, cond]).unwrap(),
        vec![vec![2]]
    );
}

#[test]
fn compress_honours_a_non_unit_condition_stride() {
    // A strided view must not be read as packed bytes. Every other element
    // is true, so a packed read would answer 1 where the truth is 2.
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3], &[1], &buf);
    let bits = [1u8, 0, 1, 0, 1];
    let cond = bool_condition(&bits, &[3], &[2]);
    assert_eq!(
        infer(&ShapeInference::Compress { axis: Some(0) }, &[data, cond]).unwrap(),
        vec![vec![3]]
    );
}

#[test]
fn compress_refuses_a_device_resident_condition() {
    // The host cannot dereference device memory. Erroring names the reason;
    // reading through the pointer would be undefined behaviour and sizing
    // the output from a guess would be silently wrong.
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3], &[1], &buf);
    let bits = [1u8, 0, 1];
    let cond = TensorView::new(
        DevicePtr(bits.as_ptr() as *mut std::ffi::c_void),
        DataType::Bool,
        &[3],
        &[1],
        nxrt_ir::DeviceId::cuda(0),
    );
    let err = infer(&ShapeInference::Compress { axis: Some(0) }, &[data, cond]).unwrap_err();
    assert!(
        err.contains("host cannot read"),
        "error should name the device restriction: {err}"
    );
}

// ── AttentionStd (ai.onnx::Attention, opset 23+) ──────────────────────────

#[test]
fn attention_std_rank4_single_output_uses_value_head_size() {
    // Q/K:[B,Hq,Sq,Dqk], V:[B,Hkv,Skv,Dv] with Dv != Dqk. Y carries Dv.
    let q = [2usize, 4, 8, 32];
    let v = [2usize, 4, 8, 16];
    let st4 = [0i64, 0, 0, 0];
    let s = ShapeInference::AttentionStd {
        q_num_heads: 0,
        kv_num_heads: 0,
        num_outputs: 1,
    };
    let res = infer(&s, &[view(&q, &st4), view(&q, &st4), view(&v, &st4)]).unwrap();
    assert_eq!(res, vec![vec![2, 4, 8, 16]]);
}

#[test]
fn attention_std_rank4_present_outputs_fold_in_past() {
    // Three outputs: Y, present_key, present_value. past_key seq=5 → total 13.
    let q = [1usize, 8, 3, 64];
    let v = [1usize, 2, 8, 64];
    let past = [1usize, 2, 5, 64];
    let st4 = [0i64, 0, 0, 0];
    let s = ShapeInference::AttentionStd {
        q_num_heads: 0,
        kv_num_heads: 0,
        num_outputs: 3,
    };
    let inputs = [
        view(&q, &st4),    // Q
        view(&q, &st4),    // K
        view(&v, &st4),    // V
        view(&q, &st4),    // attn_mask (shape unused here)
        view(&past, &st4), // past_key
    ];
    let res = infer(&s, &inputs).unwrap();
    assert_eq!(
        res,
        vec![
            vec![1, 8, 3, 64],  // Y
            vec![1, 2, 13, 64], // present_key: kv_heads=2, total_seq=13
            vec![1, 2, 13, 64], // present_value
        ]
    );
}

#[test]
fn attention_std_rank3_splits_hidden_by_heads() {
    // Q:[B,Sq,Hq*Dqk]=[2,8,128] (q_num_heads=4 → Dqk=32),
    // V:[B,Skv,Hkv*Dv]=[2,8,64] (kv_num_heads=4 → Dv=16).
    // Y:[B,Sq,Hq*Dv] = [2,8,64].
    let q = [2usize, 8, 128];
    let v = [2usize, 8, 64];
    let st3 = [0i64, 0, 0];
    let s = ShapeInference::AttentionStd {
        q_num_heads: 4,
        kv_num_heads: 4,
        num_outputs: 1,
    };
    let res = infer(&s, &[view(&q, &st3), view(&q, &st3), view(&v, &st3)]).unwrap();
    assert_eq!(res, vec![vec![2, 8, 64]]);
}

#[test]
fn attention_for_node_routes_each_domain_to_its_own_rule() {
    use nxrt_ir::{Node, NodeId};
    // Default-domain Attention is the opset-23 signature.
    let node = Node::new(NodeId(0), "Attention", Vec::new(), Vec::new());
    assert!(matches!(
        ShapeInference::for_node(&node, &[], 1),
        ShapeInference::AttentionStd { .. }
    ));
    // `com.microsoft::Attention` is a different operator -- its input is
    // unprojected and the fused weight sets the output width -- so it must
    // not fall into the opset-23 arm. It used to be `Declined` instead,
    // which silently handed every node to ORT's CPU EP; it now has its own
    // rule, and `plugin_ort_e2e`'s `msft_attention_assignment_f32` fixture
    // is the end-to-end falsifier for that.
    let mut contrib = Node::new(NodeId(0), "Attention", Vec::new(), Vec::new());
    contrib.set_domain("com.microsoft");
    assert!(matches!(
        ShapeInference::for_node(&contrib, &[], 1),
        ShapeInference::MsftAttention { .. }
    ));
}

// ── for_node: fail-closed fallback ────────────────────────────────────────

#[test]
fn for_node_unknown_returns_declined() {
    use nxrt_ir::{Node, NodeId};
    let node = Node::new(NodeId(0), "SomeCompletelyUnknownOp", Vec::new(), Vec::new());
    match ShapeInference::for_node(&node, &[], 1) {
        ShapeInference::Declined { op_type, .. } => {
            assert_eq!(op_type, "SomeCompletelyUnknownOp");
        }
        other => panic!("expected Declined, got {other:?}"),
    }
}

#[test]
fn declined_infer_gives_actionable_error() {
    let s = ShapeInference::Declined {
        op_type: "FooBar".into(),
        domain: "some.domain".into(),
        reason: DeclineReason::Unmodelled,
    };
    let err = infer(&s, &[]).unwrap_err();
    assert!(err.contains("FooBar"), "error should mention op: {err}");
    assert!(
        err.contains("some.domain"),
        "error should mention domain: {err}"
    );
    assert!(err.contains("for_node"), "error should suggest fix: {err}");
}

// ── ElementwiseBroadcast ──────────────────────────────────────────────────

#[test]
fn elementwise_broadcast_same_shape() {
    let s = [2usize, 3];
    let st = [3i64, 1];
    let v1 = view(&s, &st);
    let v2 = view(&s, &st);
    let res = infer(&ShapeInference::ElementwiseBroadcast, &[v1, v2]).unwrap();
    assert_eq!(res, vec![vec![2, 3]]);
}

#[test]
fn elementwise_broadcast_numpy_rules() {
    // [3,1] × [1,4] → [3,4]
    let s1 = [3usize, 1];
    let st1 = [1i64, 1];
    let s2 = [1usize, 4];
    let st2 = [4i64, 1];
    let res = infer(
        &ShapeInference::ElementwiseBroadcast,
        &[view(&s1, &st1), view(&s2, &st2)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn elementwise_broadcast_scalar_and_vector() {
    // [] × [5] → [5]
    let s_scalar: [usize; 0] = [];
    let st_scalar: [i64; 0] = [];
    let s_vec = [5usize];
    let st_vec = [1i64];
    let res = infer(
        &ShapeInference::ElementwiseBroadcast,
        &[view(&s_scalar, &st_scalar), view(&s_vec, &st_vec)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![5]]);
}

#[test]
fn elementwise_broadcast_no_inputs_is_error() {
    let res = infer(&ShapeInference::ElementwiseBroadcast, &[]);
    assert!(res.is_err());
}

// ── SameAsInput ───────────────────────────────────────────────────────────

#[test]
fn same_as_input_roundtrip() {
    let s = [2usize, 3];
    let st = [3i64, 1];
    let res = infer(&ShapeInference::SameAsInput(0), &[view(&s, &st)]).unwrap();
    assert_eq!(res, vec![vec![2, 3]]);
}

#[test]
fn same_as_input_oob_is_error() {
    let s = [4usize];
    let st = [1i64];
    let res = infer(&ShapeInference::SameAsInput(5), &[view(&s, &st)]);
    assert!(res.is_err());
    let msg = res.unwrap_err();
    assert!(msg.contains("SameAsInput(5)"), "{msg}");
}

#[test]
fn same_as_input_multi_output() {
    let s = [2usize, 3];
    let st = [3i64, 1];
    let res = infer(
        &ShapeInference::SameAsInputMultiOutput { idx: 0, count: 3 },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res.len(), 3);
    assert!(res.iter().all(|r| r == &vec![2, 3]));
}

// ── MatMul ────────────────────────────────────────────────────────────────

#[test]
fn matmul_2d() {
    let a = [3usize, 4];
    let b = [4usize, 5];
    let at = [4i64, 1];
    let bt = [5i64, 1];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![3, 5]]);
}

#[test]
fn matmul_batched() {
    let a = [2usize, 3, 4];
    let b = [2usize, 4, 5];
    let at = [12i64, 4, 1];
    let bt = [20i64, 5, 1];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![2, 3, 5]]);
}

#[test]
fn matmul_batch_broadcast() {
    // [1, 3, 4] × [2, 4, 5] → [2, 3, 5]
    let a = [1usize, 3, 4];
    let b = [2usize, 4, 5];
    let at = [12i64, 4, 1];
    let bt = [20i64, 5, 1];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![2, 3, 5]]);
}

#[test]
fn matmul_broadcast_preserves_empty_batches_and_promotes_vectors() {
    let batch = view(&[0, 2, 3], &[6, 3, 1]);
    let matrix = view(&[3, 4], &[4, 1]);
    let output = infer(&ShapeInference::MatMul, &[batch, matrix]).unwrap();
    assert_eq!(output, [vec![0, 2, 4]]);

    let vector = view(&[3], &[1]);
    let batch = view(&[2, 3, 4], &[12, 4, 1]);
    let output = infer(&ShapeInference::MatMul, &[vector, batch]).unwrap();
    assert_eq!(output, [vec![2, 4]]);
}

#[test]
fn matmul_1d_vector_dot() {
    let a = [4usize];
    let b = [4usize];
    let at = [1i64];
    let bt = [1i64];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![] as Vec<usize>]); // scalar output
}

#[test]
fn matmul_matvec() {
    // [M, K] × [K] → [M]
    let a = [3usize, 4];
    let b = [4usize];
    let at = [4i64, 1];
    let bt = [1i64];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![3]]);
}

// ── Gemm ─────────────────────────────────────────────────────────────────

#[test]
fn gemm_no_transpose() {
    let a = [3usize, 4];
    let b = [4usize, 5];
    let at = [4i64, 1];
    let bt = [5i64, 1];
    let res = infer(
        &ShapeInference::Gemm {
            trans_a: false,
            trans_b: false,
            nd: false,
        },
        &[view(&a, &at), view(&b, &bt)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 5]]);
}

#[test]
fn gemm_trans_b() {
    // A=[3,4], B=[5,4], transB → output [3,5]
    let a = [3usize, 4];
    let b = [5usize, 4];
    let at = [4i64, 1];
    let bt = [4i64, 1];
    let res = infer(
        &ShapeInference::Gemm {
            trans_a: false,
            trans_b: true,
            nd: false,
        },
        &[view(&a, &at), view(&b, &bt)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 5]]);
}

// ── Concat ────────────────────────────────────────────────────────────────

#[test]
fn ranked_symbolic_append_strategy_resolves_empty_and_growing_past() {
    use nxrt_ir::Dim;

    let mut graph = nxrt_ir::Graph::new();
    let past = graph.intern_symbol("past");
    let present = graph.intern_symbol("present");
    let input = graph.create_named_value("past", DataType::Float32, vec![Dim::Symbolic(past)]);
    let append = graph.create_named_value("append", DataType::Float32, nxrt_ir::static_shape([1]));
    let output =
        graph.create_named_value("present", DataType::Float32, vec![Dim::Symbolic(present)]);
    let mut node = bare_node("Concat");
    node.set_inputs(vec![Some(input), Some(append)]);
    node.set_outputs(vec![Some(output)]);
    let strategy =
        ShapeInference::for_graph_node(&node, &graph, None, &[vec![None], vec![Some(1)]], 1);
    for extent in [0, 1, 2] {
        let past_shape = [extent];
        let inputs = [view(&past_shape, &[1]), view(&[1], &[1])];
        assert_paths_agree(&strategy, &inputs);
        assert_eq!(infer(&strategy, &inputs).unwrap(), vec![vec![extent + 1]]);
    }
}

#[test]
fn concat_axis0() {
    let s1 = [2usize, 3];
    let st1 = [3i64, 1];
    let s2 = [4usize, 3];
    let st2 = [3i64, 1];
    let res = infer(
        &ShapeInference::Concat { axis: 0 },
        &[view(&s1, &st1), view(&s2, &st2)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![6, 3]]);
}

#[test]
fn concat_axis1() {
    let s1 = [2usize, 3];
    let st1 = [3i64, 1];
    let s2 = [2usize, 5];
    let st2 = [5i64, 1];
    let res = infer(
        &ShapeInference::Concat { axis: 1 },
        &[view(&s1, &st1), view(&s2, &st2)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 8]]);
}

#[test]
fn concat_negative_axis() {
    // axis=-1 for rank-2 = axis=1
    let s1 = [2usize, 3];
    let st1 = [3i64, 1];
    let s2 = [2usize, 4];
    let st2 = [4i64, 1];
    let res = infer(
        &ShapeInference::Concat { axis: -1 },
        &[view(&s1, &st1), view(&s2, &st2)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 7]]);
}

// ── Transpose ────────────────────────────────────────────────────────────

#[test]
fn transpose_default_reverses() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(&ShapeInference::Transpose { perm: None }, &[view(&s, &st)]).unwrap();
    assert_eq!(res, vec![vec![4, 3, 2]]);
}

#[test]
fn runtime_shape_reshape_reads_logical_integer_elements() {
    let input = view(&[2, 3, 4], &[12, 4, 1]);
    let values = [99i64, 6, 99, 4];
    let mut shape = i64_view(&values, &[2], &[2]);
    shape.byte_offset = std::mem::size_of::<i64>();
    let rule = ShapeInference::ReshapeData { allowzero: false };
    assert_eq!(infer(&rule, &[input, shape]).unwrap(), vec![vec![6, 4]]);
    assert_paths_agree(&rule, &[input, shape]);

    let reversed = [4i64, 6];
    let mut shape = i64_view(&reversed, &[2], &[-1]);
    shape.byte_offset = std::mem::size_of::<i64>();
    assert_eq!(infer(&rule, &[input, shape]).unwrap(), vec![vec![6, 4]]);
}

#[test]
fn runtime_shape_integer_readers_validate_layout_and_empty_values() {
    let read = super::super::shape_inference::read_i64_vec;
    let scalar = super::super::shape_inference::read_scalar_i64;
    let empty = typed_view(DataType::Int64, &[0], &[1]);
    assert_eq!(read(&empty, "test").unwrap(), Vec::<i64>::new());
    let rule = ShapeInference::ReshapeData { allowzero: false };
    assert_eq!(
        infer(&rule, &[view(&[1], &[1]), empty]).unwrap(),
        vec![Vec::<usize>::new()]
    );
    assert_paths_agree(&rule, &[view(&[1], &[1]), empty]);
    assert!(read(&typed_view(DataType::Float32, &[0], &[1]), "test").is_err());
    assert!(read(&typed_view(DataType::Int64, &[1, 1], &[1, 1]), "test").is_err());
    assert!(
        scalar(
            &typed_view(DataType::Int64, &[usize::MAX, 2], &[0, 0]),
            "test"
        )
        .is_err()
    );

    let values = [7i64];
    let repeated = i64_view(&values, &[3], &[0]);
    assert_eq!(read(&repeated, "test").unwrap(), vec![7; 3]);
    let impossible_stride = i64_view(&values, &[2], &[i64::MAX]);
    assert!(read(&impossible_stride, "test").is_err());
    let mut impossible_offset = i64_view(&values, &[1], &[1]);
    impossible_offset.byte_offset = usize::MAX;
    assert!(scalar(&impossible_offset, "test").is_err());

    let mut bytes = [0u8; 17];
    bytes[1..9].copy_from_slice(&6i64.to_ne_bytes());
    bytes[9..17].copy_from_slice(&4i64.to_ne_bytes());
    let unaligned = TensorView::new(
        DevicePtr(bytes.as_ptr().cast()),
        DataType::Int64,
        &[2],
        &[1],
        DeviceId::cpu(),
    )
    .with_byte_offset(1);
    assert_eq!(read(&unaligned, "test").unwrap(), vec![6, 4]);
    assert_eq!(
        infer(&rule, &[view(&[24], &[1]), unaligned]).unwrap(),
        vec![vec![6, 4]]
    );
    let int32 = [99i32, -2, 99, 5];
    let int32_view = TensorView::new(
        DevicePtr(int32.as_ptr().cast()),
        DataType::Int32,
        &[2],
        &[2],
        DeviceId::cpu(),
    )
    .with_byte_offset(4);
    assert_eq!(read(&int32_view, "test").unwrap(), vec![-2, 5]);
    let scalar_view = TensorView::new(
        DevicePtr(bytes.as_ptr().cast()),
        DataType::Int64,
        &[],
        &[],
        DeviceId::cpu(),
    )
    .with_byte_offset(1);
    assert_eq!(scalar(&scalar_view, "test").unwrap(), 6);
}
