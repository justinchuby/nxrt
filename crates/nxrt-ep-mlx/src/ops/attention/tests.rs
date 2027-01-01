use super::{
    GQA_BIAS_COMPILE_REASON, GQA_SLIDING_COMPILE_REASON, GQA_UNSUPPORTED_COMPILE_REASON,
    attention_mask_dimension_is_compatible, elide_paged_sdpa_mask,
    group_query_attention_compile_shape_safety_for, mlx_softmax_precision, pad_short_sdpa_head,
    paged_sdpa, use_fp16_paged_sdpa,
};
use crate::engine::{Plan, TranslationContext};
use crate::mlx::{Array, Stream, VectorArray};
use crate::registry::CompileShapeSafety;
use crate::sys::mlx;

#[test]
fn short_head_padding_policy() {
    assert!(pad_short_sdpa_head(
        &[1, 8, 4096, 40],
        &[1, 8, 4096, 40],
        &[1, 8, 4096, 40]
    ));
    assert!(pad_short_sdpa_head(
        &[1, 8, 4096, 40],
        &[1, 2, 4096, 40],
        &[1, 2, 4096, 40]
    ));
    for (q, k, v) in [
        ([1, 8, 4096, 40], [1, 8, 77, 40], [1, 8, 77, 40]),
        ([1, 8, 1024, 80], [1, 8, 1024, 80], [1, 8, 1024, 80]),
        ([1, 8, 256, 160], [1, 8, 256, 160], [1, 8, 256, 160]),
        ([0, 8, 4096, 40], [0, 8, 4096, 40], [0, 8, 4096, 40]),
        ([1, 8, 4096, 40], [1, 8, 4096, 40], [1, 8, 4096, 32]),
    ] {
        assert!(!pad_short_sdpa_head(&q, &k, &v));
    }
}

#[test]
fn group_query_attention_compile_shape_safety_matrix() {
    assert_eq!(
        group_query_attention_compile_shape_safety_for(true, false, false),
        CompileShapeSafety::Shapeless,
        "claimable slice-free 7-input GQA must remain shapeless"
    );
    assert_eq!(
        group_query_attention_compile_shape_safety_for(true, false, false),
        CompileShapeSafety::Shapeless,
        "claimable slice-free 9-input GQA must remain shapeless"
    );
    assert_eq!(
        group_query_attention_compile_shape_safety_for(true, false, true),
        CompileShapeSafety::EagerOnly {
            reason: GQA_BIAS_COMPILE_REASON
        },
        "11-input attention-bias GQA must never regain shapeless classification"
    );
    assert_eq!(
        group_query_attention_compile_shape_safety_for(true, true, false),
        CompileShapeSafety::EagerOnly {
            reason: GQA_SLIDING_COMPILE_REASON
        },
        "sliding-window GQA must never regain shapeless classification"
    );
    assert_eq!(
        group_query_attention_compile_shape_safety_for(false, false, false),
        CompileShapeSafety::EagerOnly {
            reason: GQA_UNSUPPORTED_COMPILE_REASON
        },
        "invalid or unsupported GQA forms must never be classified shapeless"
    );
}

#[test]
fn attention_v25_softmax_precision_rejects_double_without_claiming_it() {
    assert_eq!(
        mlx_softmax_precision(Some(1)),
        Some(mlx::mlx_dtype__MLX_FLOAT32)
    );
    assert_eq!(
        mlx_softmax_precision(Some(10)),
        Some(mlx::mlx_dtype__MLX_FLOAT16)
    );
    assert_eq!(
        mlx_softmax_precision(Some(16)),
        Some(mlx::mlx_dtype__MLX_BFLOAT16)
    );
    assert_eq!(
        mlx_softmax_precision(Some(11)),
        None,
        "MLX EP has no GPU fp64 Attention path, so the v25 DOUBLE request must be declined"
    );
}

#[test]
fn attention_v25_short_key_mask_is_accepted_but_other_axes_must_broadcast() {
    // ORT 1.29 cannot execute the v25 schema, so this directly pins the schema-only claim
    // rule rather than pretending the v24 kernel implements the newer short-mask contract.
    assert!(attention_mask_dimension_is_compatible(3, 4, true));
    assert!(!attention_mask_dimension_is_compatible(3, 4, false));
    assert!(!attention_mask_dimension_is_compatible(5, 4, true));
}

#[test]
fn paged_sdpa_fp16_and_mask_elision_policy() {
    assert!(use_fp16_paged_sdpa(1, 512, 128, true, -1));
    assert!(use_fp16_paged_sdpa(1, 512, 256, true, -1));
    assert!(!use_fp16_paged_sdpa(1, 1024, 128, true, -1));
    assert!(use_fp16_paged_sdpa(2064, 2064, 128, false, -1));
    assert!(!use_fp16_paged_sdpa(2064, 2064, 256, false, -1));
    assert!(!use_fp16_paged_sdpa(8, 2064, 128, false, -1));
    assert!(!use_fp16_paged_sdpa(32, 2064, 128, true, -1));
    assert!(!use_fp16_paged_sdpa(32, 2064, 128, false, 512));

    assert!(elide_paged_sdpa_mask(8, false, -1, false));
    assert!(elide_paged_sdpa_mask(2064, false, -1, true));
    assert!(!elide_paged_sdpa_mask(8, false, 256, false));
    assert!(!elide_paged_sdpa_mask(8, true, -1, false));
    assert!(elide_paged_sdpa_mask(1, true, -1, true));
}

#[test]
fn quantized_paged_attention_gather_enforces_causal_mask() {
    use super::paged_attention_op;
    use crate::engine::{NodeDesc, OutRef, Src, TensorRef};
    crate::mlx::install_error_handler();
    let stream = Stream::new_default_gpu();
    let (num_heads, kv_heads, head, block_size, nq, past) = (2i32, 2i32, 16i32, 4i32, 4i32, 2i32);
    let hidden = (num_heads * head) as usize;
    let out_ref = |name: &str| OutRef {
        name: name.to_string(),
        external: false,
        ctx_index: 0,
        otype: crate::sys::ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    };
    let iref = |name: &str| TensorRef {
        name: name.to_string(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };

    let run = |future_value_scale: f32| -> Vec<f32> {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let q_f32: Vec<f32> = (0..(nq as usize * hidden))
            .map(|i| (((i * 13 + 3) % 17) as f32 - 8.0) * 0.05)
            .collect();
        let k_f32: Vec<f32> = (0..(nq as usize * hidden))
            .map(|i| {
                let row = i / hidden;
                let base = (((i * 11 + 5) % 19) as f32 - 9.0) * 0.05;
                if row >= 2 { base * 4.0 } else { base }
            })
            .collect();
        let v_f32: Vec<f32> = (0..(nq as usize * hidden))
            .map(|i| {
                let row = i / hidden;
                let base = (((i * 7 + 1) % 15) as f32 - 7.0) * 0.05;
                if row >= 2 {
                    base * future_value_scale
                } else {
                    base
                }
            })
            .collect();
        // Pre-populate 2 blocks x 4 slots x 2 heads x 16 dims INT8 cache (past = 2 tokens).
        let cache_len = (2 * block_size * kv_heads * head) as usize;
        let kcache_i8: Vec<i8> = (0..cache_len)
            .map(|i| ((i * 5 + 3) % 21) as i8 - 10)
            .collect();
        let vcache_i8: Vec<i8> = (0..cache_len)
            .map(|i| ((i * 3 + 7) % 19) as i8 - 9)
            .collect();
        let cum_i32 = [0i32, nq];
        let past_i32 = [past];
        let bt_i32 = [0i32, 1i32];
        let scale_f32 = [0.05f32];

        let q = ctx.keep(Array::from_data(
            q_f32.as_ptr().cast(),
            &[nq, num_heads * head],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let k = ctx.keep(Array::from_data(
            k_f32.as_ptr().cast(),
            &[nq, kv_heads * head],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let v = ctx.keep(Array::from_data(
            v_f32.as_ptr().cast(),
            &[nq, kv_heads * head],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let kc = ctx.keep(Array::from_data(
            kcache_i8.as_ptr().cast(),
            &[2, block_size, kv_heads, head],
            mlx::mlx_dtype__MLX_INT8,
        ));
        let vc = ctx.keep(Array::from_data(
            vcache_i8.as_ptr().cast(),
            &[2, block_size, kv_heads, head],
            mlx::mlx_dtype__MLX_INT8,
        ));
        let cum = ctx.keep(Array::from_data(
            cum_i32.as_ptr().cast(),
            &[2],
            mlx::mlx_dtype__MLX_INT32,
        ));
        let past_arr = ctx.keep(Array::from_data(
            past_i32.as_ptr().cast(),
            &[1],
            mlx::mlx_dtype__MLX_INT32,
        ));
        let bt = ctx.keep(Array::from_data(
            bt_i32.as_ptr().cast(),
            &[1, 2],
            mlx::mlx_dtype__MLX_INT32,
        ));
        let ks = ctx.keep(Array::from_data(
            scale_f32.as_ptr().cast(),
            &[1],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let vs = ctx.keep(Array::from_data(
            scale_f32.as_ptr().cast(),
            &[1],
            mlx::mlx_dtype__MLX_FLOAT32,
        ));

        for (nm, arr) in [
            ("q", q),
            ("k", k),
            ("v", v),
            ("kc", kc),
            ("vc", vc),
            ("cum", cum),
            ("past", past_arr),
            ("bt", bt),
            ("ks", ks),
            ("vs", vs),
        ] {
            ctx.bind(&out_ref(nm), arr);
        }
        let mut ints = std::collections::HashMap::new();
        ints.insert("num_heads".to_string(), num_heads as i64);
        ints.insert("kv_num_heads".to_string(), kv_heads as i64);
        let mut strings = std::collections::HashMap::new();
        strings.insert("k_quant_type".to_string(), "PER_TENSOR".to_string());
        strings.insert("v_quant_type".to_string(), "PER_TENSOR".to_string());
        strings.insert("k_cache_dtype".to_string(), "int8".to_string());
        strings.insert("v_cache_dtype".to_string(), "int8".to_string());
        let node = NodeDesc {
            node_id: 0,
            op_type: "PagedAttention".to_string(),
            domain: "com.microsoft".to_string(),
            name: "pa_quant_causal".to_string(),
            since_version: 1,
            inputs: vec![
                iref("q"),
                iref("k"),
                iref("v"),
                iref("kc"),
                iref("vc"),
                iref("cum"),
                iref("past"),
                iref("bt"),
                TensorRef::absent(),
                TensorRef::absent(),
                TensorRef::absent(),
                TensorRef::absent(),
                TensorRef::absent(),
                TensorRef::absent(),
                iref("ks"),
                iref("vs"),
            ],
            outputs: vec![out_ref("out"), out_ref("pkc"), out_ref("pvc")],
            ints,
            floats: std::collections::HashMap::new(),
            int_arrays: std::collections::HashMap::new(),
            float_arrays: std::collections::HashMap::new(),
            strings,
            string_arrays: std::collections::HashMap::new(),
            tensors: std::collections::HashMap::new(),
            subgraphs: Vec::new(),
            compile_shape_safety: crate::registry::CompileShapeSafety::ShapeKeyedOnly {
                reason: "test",
            },
            qdq: None,
            #[cfg(feature = "fusion-ablation")]
            lookup_rewrite: false,
            packed_weight: None,
            binding: None,
            gdn_updates_cols: None,
        };
        paged_attention_op(&mut ctx, &node).unwrap();
        let out = ctx.resolve(&iref("out")).unwrap();
        let mut outs = VectorArray::new();
        outs.append(out);
        crate::mlx::eval(&outs).unwrap();
        let slice = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_float32(out), nq as usize * hidden)
        };
        slice.to_vec()
    };

    let out_a = run(1.0);
    let out_b = run(-25.0);
    // Query rows 0 and 1 must not attend to future tokens (rows 2 and 3).
    for row in 0..2 {
        for c in 0..hidden {
            let idx = row * hidden + c;
            assert!(
                (out_a[idx] - out_b[idx]).abs() <= 1e-6,
                "quantized PagedAttention leaked future token values into query row {row} col {c}: {} vs {}",
                out_a[idx],
                out_b[idx]
            );
        }
    }
    // Query row 3 DOES attend to rows 2 and 3, so changing future V must change row 3.
    let row3_diff: f32 = (0..hidden)
        .map(|c| (out_a[3 * hidden + c] - out_b[3 * hidden + c]).abs())
        .fold(0.0f32, f32::max);
    assert!(
        row3_diff > 1e-2,
        "expected future query row 3 to reflect modified V values, max_diff={row3_diff}"
    );
}

#[test]
fn rotary_validation_tracks_reshaped_boundary_input_when_plan_nodes_taken() {
    use super::validate_rotary_positions;
    use crate::engine::{NodeDesc, OutRef, Src, SubgraphDesc, TensorRef};
    crate::mlx::install_error_handler();
    let stream = Stream::new_default_cpu();
    let out_ref = |name: &str| OutRef {
        name: name.to_string(),
        external: false,
        ctx_index: 0,
        otype: crate::sys::ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    };
    let pos_boundary = TensorRef {
        name: "pos_in".to_string(),
        source: Src::CtxInput,
        ctx_index: 7,
        constant: false,
        shape_const: false,
        init: None,
    };
    let pos_reshaped = TensorRef {
        name: "pos_reshaped".to_string(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };
    let reshape_node = NodeDesc {
        node_id: 0,
        op_type: "Reshape".to_string(),
        domain: String::new(),
        name: "reshape_pos".to_string(),
        since_version: 14,
        inputs: vec![pos_boundary.clone()],
        outputs: vec![out_ref("pos_reshaped")],
        ints: std::collections::HashMap::new(),
        floats: std::collections::HashMap::new(),
        int_arrays: std::collections::HashMap::new(),
        float_arrays: std::collections::HashMap::new(),
        strings: std::collections::HashMap::new(),
        string_arrays: std::collections::HashMap::new(),
        tensors: std::collections::HashMap::new(),
        subgraphs: Vec::new(),
        compile_shape_safety: crate::registry::CompileShapeSafety::Shapeless,
        qdq: None,
        #[cfg(feature = "fusion-ablation")]
        lookup_rewrite: false,
        packed_weight: None,
        binding: None,
        gdn_updates_cols: None,
    };
    let mut plan = Plan::new(vec![reshape_node]);
    // Simulate eager `Plan::execute()` temporarily taking `plan.nodes`.
    let taken = std::mem::take(&mut plan.nodes);
    assert!(plan.nodes.is_empty());

    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );
    assert_eq!(
        ctx.reshaped_boundary_input("pos_reshaped")
            .map(|r| (r.source, r.ctx_index)),
        Some((Src::CtxInput, 7))
    );

    // Pre-mark `(ctx_index=7, rows=16, span=1)` as already validated and confirm
    // `validate_rotary_positions` short-circuits via `reshaped_boundary_input` even with
    // `plan.nodes` empty and `ort_api` null (would fail if it tried to re-read `pos_in`).
    let x = ctx.keep(Array::from_data(
        [0.0f32; 8].as_ptr().cast(),
        &[1, 2, 4],
        mlx::mlx_dtype__MLX_FLOAT32,
    ));
    let cos = ctx.keep(Array::from_data(
        [1.0f32; 32].as_ptr().cast(),
        &[16, 2],
        mlx::mlx_dtype__MLX_FLOAT32,
    ));
    let pos = ctx.keep(Array::from_data(
        [0i64, 1i64].as_ptr().cast(),
        &[1, 2],
        mlx::mlx_dtype__MLX_INT64,
    ));
    ctx.bind(&out_ref("x"), x);
    ctx.bind(&out_ref("cos"), cos);
    ctx.bind(&out_ref("pos_reshaped"), pos);
    ctx.mark_rotary_bounds_validated(7, 16, 1);

    let iref = |name: &str| TensorRef {
        name: name.to_string(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };
    let rope_node = NodeDesc {
        node_id: 1,
        op_type: "RotaryEmbedding".to_string(),
        domain: "com.microsoft".to_string(),
        name: "rope_test".to_string(),
        since_version: 1,
        inputs: vec![iref("x"), pos_reshaped.clone(), iref("cos"), iref("cos")],
        outputs: vec![out_ref("y")],
        ints: std::collections::HashMap::new(),
        floats: std::collections::HashMap::new(),
        int_arrays: std::collections::HashMap::new(),
        float_arrays: std::collections::HashMap::new(),
        strings: std::collections::HashMap::new(),
        string_arrays: std::collections::HashMap::new(),
        tensors: std::collections::HashMap::new(),
        subgraphs: Vec::new(),
        compile_shape_safety: crate::registry::CompileShapeSafety::Shapeless,
        qdq: None,
        #[cfg(feature = "fusion-ablation")]
        lookup_rewrite: false,
        packed_weight: None,
        binding: None,
        gdn_updates_cols: None,
    };
    validate_rotary_positions(&mut ctx, &rope_node).unwrap();

    // Confirm `run_subgraph` restores `subgraph_depth` even when the body errors, so
    // top-level `reshaped_boundary_input` remains intact afterward.
    let failing_sg = SubgraphDesc {
        local_initializer_names: Vec::new(),
        attr_name: "body".to_string(),
        input_names: vec!["pos_reshaped".to_string()],
        output_names: vec!["missing_output".to_string()],
        nodes: Vec::new(),
    };
    assert!(ctx.run_subgraph(&failing_sg, &[pos]).is_err());
    assert_eq!(
        ctx.reshaped_boundary_input("pos_reshaped")
            .map(|r| r.ctx_index),
        Some(7)
    );
    drop(ctx);
    plan.nodes = taken;
}

#[test]
fn paged_sdpa_noncausal_fp16_steel_matches_fp32_on_gpu() {
    crate::mlx::install_error_handler();
    let stream = Stream::new_default_gpu();
    let (h, nq, kv, d) = (8i32, 32i32, 1024i32, 128i32);
    let q_f32: Vec<f32> = (0..(h * nq * d) as usize)
        .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.02)
        .collect();
    let k_f32: Vec<f32> = (0..(h * kv * d) as usize)
        .map(|i| (((i * 19 + 5) % 83) as f32 - 41.0) * 0.02)
        .collect();
    let v_f32: Vec<f32> = (0..(h * kv * d) as usize)
        .map(|i| (((i * 23 + 3) % 79) as f32 - 39.0) * 0.02)
        .collect();
    let scale = 1.0f32 / (d as f32).sqrt();

    let mut plan = Plan::new(Vec::new());
    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );
    let q = ctx.keep(Array::from_data(
        q_f32.as_ptr().cast(),
        &[1, h, nq, d],
        mlx::mlx_dtype__MLX_FLOAT32,
    ));
    let k = ctx.keep(Array::from_data(
        k_f32.as_ptr().cast(),
        &[1, h, kv, d],
        mlx::mlx_dtype__MLX_FLOAT32,
    ));
    let v = ctx.keep(Array::from_data(
        v_f32.as_ptr().cast(),
        &[1, h, kv, d],
        mlx::mlx_dtype__MLX_FLOAT32,
    ));
    let q16 = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
    let k16 = ctx.astype(k, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
    let v16 = ctx.astype(v, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
    let q32 = ctx.astype(q16, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
    let k32 = ctx.astype(k16, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
    let v32 = ctx.astype(v16, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
    let zero_mask = ctx
        .zeros(&[1, 1, nq, kv], mlx::mlx_dtype__MLX_FLOAT32)
        .unwrap();

    let ref_o = paged_sdpa(&mut ctx, q32, k32, v32, scale, Some(zero_mask), None, 0.0).unwrap();
    let fp16_o = paged_sdpa(&mut ctx, q16, k16, v16, scale, None, None, 0.0).unwrap();
    let fp16_o32 = ctx.astype(fp16_o, mlx::mlx_dtype__MLX_FLOAT32).unwrap();

    let mut outs = VectorArray::new();
    outs.append(ref_o);
    outs.append(fp16_o32);
    crate::mlx::eval(&outs).unwrap();

    let n = (h * nq * d) as usize;
    let ref_s = unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(ref_o), n) };
    let got_s = unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(fp16_o32), n) };
    let mut max_err = 0.0f32;
    for i in 0..n {
        max_err = max_err.max((ref_s[i] - got_s[i]).abs());
    }
    assert!(
        max_err <= 1e-3,
        "non-causal FP16 Steel SDPA drifted from FP32 reference: max_err={max_err}"
    );
}
