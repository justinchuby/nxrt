use super::*;

/// The standard Attention lowering handles windows, nonpad masks and optional logits.
pub(super) fn attention_claim(node: &NodeView) -> ClaimResult {
    let qd = match check_qkv_float(node) {
        Some(qd) => qd,
        None => deny!("Q/K/output must use one MLX float T1 and V must use an MLX float T2"),
    };
    let vd = match dtype_of(node, 2) {
        Some(vd) => vd,
        None => deny!("V lacks tensor type/shape info"),
    };
    let qshape = match node.input_info(0) {
        Some(i) => i.shape,
        None => deny!("Q lacks tensor type/shape info"),
    };
    let kshape = match node.input_info(1) {
        Some(i) => i.shape,
        None => deny!("K lacks tensor type/shape info"),
    };
    let vshape = match node.input_info(2) {
        Some(i) => i.shape,
        None => deny!("V lacks tensor type/shape info"),
    };
    let rank = qshape.len();
    require!(
        rank == 3 || rank == 4,
        "Q must have rank 3 or 4, got rank {}",
        rank
    );
    require!(
        kshape.len() == rank && vshape.len() == rank,
        "Q, K, and V must have equal rank, got {}, {}, {}",
        rank,
        kshape.len(),
        vshape.len()
    );

    let (qh, kvh, b, q_len, k_len) = if rank == 3 {
        let qh = node.int_attr("q_num_heads", 0);
        let kvh = node.int_attr("kv_num_heads", 0);
        require!(
            qh > 0 && kvh > 0,
            "q_num_heads and kv_num_heads must be positive, got {} and {}",
            qh,
            kvh
        );
        require!(
            qshape[2] > 0 && qshape[0] != 0,
            "Q hidden dimension must be static and positive (batch/seq may be dynamic), got shape {:?}",
            qshape
        );
        require!(
            kshape[2] > 0 && vshape[2] > 0,
            "K and V hidden dimensions must be static and positive, got {:?} and {:?}",
            kshape,
            vshape
        );
        require!(
            qshape[2] % qh == 0 && kshape[2] % kvh == 0 && vshape[2] % kvh == 0,
            "hidden dimensions Q/K/V ({}/{}/{}) must divide evenly by head counts {}/{}",
            qshape[2],
            kshape[2],
            vshape[2],
            qh,
            kvh
        );
        require!(
            qshape[0] < 0 || kshape[0] < 0 || qshape[0] == kshape[0],
            "Q and K batch dimensions must match"
        );
        require!(
            qshape[0] < 0 || vshape[0] < 0 || qshape[0] == vshape[0],
            "Q and V batch dimensions must match"
        );
        require!(
            qshape[2] / qh == kshape[2] / kvh,
            "Q and K head sizes must match"
        );
        (qh, kvh, qshape[0], qshape[1], kshape[1])
    } else {
        let qh = qshape[1];
        let kvh = kshape[1];
        require!(
            qh > 0 && kvh > 0,
            "Q and K head dimensions must be positive, got {} and {}",
            qh,
            kvh
        );
        require!(
            qshape[0] < 0 || kshape[0] < 0 || qshape[0] == kshape[0],
            "Q and K batch dimensions must match"
        );
        require!(
            qshape[0] < 0 || vshape[0] < 0 || qshape[0] == vshape[0],
            "Q and V batch dimensions must match"
        );
        require!(
            qshape[3] > 0 && kshape[3] > 0 && qshape[3] == kshape[3],
            "Q and K head sizes must match and be positive"
        );
        require!(
            kshape[1] == vshape[1] && kshape[2] == vshape[2],
            "K and V head and sequence dimensions must match"
        );
        require!(
            !node.has_attr("q_num_heads") && !node.has_attr("kv_num_heads"),
            "q_num_heads and kv_num_heads must be absent for rank-4 inputs"
        );
        (qh, kvh, qshape[0], qshape[2], kshape[2])
    };
    require!(
        qh % kvh == 0,
        "Q head count {} must be a multiple of KV head count {}",
        qh,
        kvh
    );
    require!(
        check_mask(node, 3),
        "attention mask must be bool or an MLX float dtype"
    );
    let total_k_len = if node.input_present(4) {
        match node.input_info(4) {
            Some(past) if past.shape.len() == 4 && past.shape[2] >= 0 && k_len >= 0 => {
                past.shape[2] + k_len
            }
            _ => -1,
        }
    } else {
        k_len
    };
    require!(
        attention_mask_is_broadcastable(node, 3, b, qh, q_len, total_k_len),
        "attention mask must be broadcastable to [batch,q_heads,q_sequence,total_kv_sequence] \
         (short final dimensions are not representable without MLX Pad)"
    );
    require!(
        check_kv_cache(node, 4, 5, qd, vd),
        "past/present K/V must be paired and use their respective T1/T2 dtypes"
    );
    require!(
        !node.input_present(6) || (!node.input_present(4) && !node.output_present(1)),
        "nonpad_kv_seqlen cannot be combined with past or present cache tensors"
    );
    if node.input_present(6) {
        let nonpad = match node.input_info(6) {
            Some(info) => info,
            None => deny!("nonpad_kv_seqlen lacks tensor type/shape info"),
        };
        require!(
            nonpad.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                && nonpad.shape.len() == 1
                && (b < 0 || nonpad.shape[0] < 0 || nonpad.shape[0] == b),
            "nonpad_kv_seqlen must be int64 [batch]"
        );
    }
    require!(
        supported_softmax_precision(node),
        "softmax_precision must be an MLX GPU float type (FLOAT=1, FLOAT16=10, or BFLOAT16=16); DOUBLE=11 is unsupported"
    );
    for name in ["left_window_size", "right_window_size"] {
        require!(
            node.int_attr(name, -1) >= -1,
            "{name} must be -1 or nonnegative"
        );
    }
    if node.output_present(3) {
        let qk = match node.output_info(3) {
            Some(info) => info,
            None => deny!("qk_matmul_output lacks tensor type/shape info"),
        };
        require!(
            qk.dtype == qd
                && qk.shape.len() == 4
                && (b < 0 || qk.shape[0] < 0 || qk.shape[0] == b)
                && (qk.shape[1] < 0 || qk.shape[1] == qh)
                && (qk.shape[2] < 0 || q_len < 0 || qk.shape[2] == q_len)
                && (qk.shape[3] < 0 || total_k_len < 0 || qk.shape[3] == total_k_len),
            "qk_matmul_output must be T1 [batch,q_heads,q_sequence,total_kv_sequence]"
        );
    }
    Ok(())
}

/// MultiHeadAttention (com.microsoft). Separate 3D Q/K/V + optional projection bias.
pub(super) fn ms_attention_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() >= 3 && node.num_outputs() >= 1,
        "expects at least 3 inputs and 1 output"
    );
    let (x, w, bias, out) = match (
        node.input_info(0),
        node.input_info(1),
        node.input_info(2),
        node.output_info(0),
    ) {
        (Some(x), Some(w), Some(b), Some(o)) => (x, w, b, o),
        _ => deny!("input, QKV weight/bias, or output lacks tensor type/shape info"),
    };
    require!(
        is_mlx_float(x.dtype)
            && x.dtype == w.dtype
            && w.dtype == bias.dtype
            && bias.dtype == out.dtype,
        "input, QKV weight/bias, and output must share one MLX float dtype"
    );
    require!(
        x.shape.len() == 3 && x.shape[2] > 0,
        "input must be rank 3 with a static positive hidden dimension, got {:?}",
        x.shape
    );
    let d = x.shape[2];
    require!(
        w.shape == [d, 3 * d] && bias.shape == [3 * d],
        "QKV weight/bias must have shapes [{d},{}] and [{}], got {:?} and {:?}",
        3 * d,
        3 * d,
        w.shape,
        bias.shape
    );
    let h = node.int_attr("num_heads", 0);
    require!(
        h > 0 && d % h == 0,
        "hidden dimension must divide num_heads"
    );
    require!(
        node.int_attr("unidirectional", 0) == 0,
        "unidirectional attention is unsupported"
    );
    require!(
        node.int_attr("do_rotary", 0) == 0,
        "fused rotary attention is unsupported"
    );
    for i in 3..node.num_inputs() {
        require!(!node.input_present(i), "optional input {i} is unsupported");
    }
    for i in 1..node.num_outputs() {
        require!(
            !node.output_present(i),
            "optional output {i} is unsupported"
        );
    }
    Ok(())
}

/// MultiHeadAttention (com.microsoft). Separate 3D Q/K/V + optional projection bias.
pub(super) fn multihead_attention_claim(node: &NodeView) -> ClaimResult {
    let h = node.int_attr("num_heads", 0);
    require!(h > 0, "num_heads must be positive, got {}", h);
    let qd = match check_qkv_float(node) {
        Some(qd) => qd,
        None => deny!("Q, K, V, and output 0 must be present and share one MLX float dtype"),
    };
    let qshape = match node.input_info(0) {
        Some(i) => i.shape,
        None => deny!("Q lacks tensor type/shape info"),
    };
    let kshape = match node.input_info(1) {
        Some(i) => i.shape,
        None => deny!("K lacks tensor type/shape info"),
    };
    let vshape = match node.input_info(2) {
        Some(i) => i.shape,
        None => deny!("V lacks tensor type/shape info"),
    };
    require!(
        qshape.len() == 3
            && matches!(kshape.len(), 3 | 4)
            && matches!(vshape.len(), 3 | 4)
            && kshape.len() == vshape.len(),
        "Q must be rank 3 and K/V matching rank 3 or 4, got ranks {}, {}, {}",
        qshape.len(),
        kshape.len(),
        vshape.len()
    );
    require!(
        qshape[2] > 0,
        "Q hidden dimension must be static and positive"
    );
    let dk = if kshape.len() == 3 {
        kshape[2]
    } else {
        require!(
            kshape[1] == h && kshape[3] > 0,
            "rank-4 K must be [B,num_heads,L,head_size], got {:?}",
            kshape
        );
        h * kshape[3]
    };
    let dv = if vshape.len() == 3 {
        vshape[2]
    } else {
        require!(
            vshape[1] == h && vshape[3] > 0,
            "rank-4 V must be [B,num_heads,L,head_size], got {:?}",
            vshape
        );
        h * vshape[3]
    };
    require!(
        qshape[2] % h == 0 && dk % h == 0 && dv % h == 0,
        "Q/K/V hidden dimensions ({}/{}/{}) must divide evenly by num_heads {}",
        qshape[2],
        dk,
        dv,
        h
    );
    if node.int_attr("unidirectional", 0) != 0 && !node.input_present(6) {
        let k_len = if kshape.len() == 3 {
            kshape[1]
        } else {
            kshape[2]
        };
        let v_len = if vshape.len() == 3 {
            vshape[1]
        } else {
            vshape[2]
        };
        require!(
            qshape[1] > 0 && qshape[1] == k_len && qshape[1] == v_len,
            "unidirectional MHA without past requires equal static Q/K/V sequence lengths"
        );
    }
    if node.input_present(3) {
        let (bd, bshape) = match node.input_info(3) {
            Some(i) => (i.dtype, i.shape),
            None => deny!("projection bias lacks tensor type/shape info"),
        };
        require!(
            bd == qd && bshape.len() == 1 && bshape[0] == qshape[2] + dk + dv,
            "projection bias must be a 1D {} tensor of length {}, got {} shape {:?}",
            crate::registry::ort_dtype_name(qd),
            qshape[2] + dk + dv,
            crate::registry::ort_dtype_name(bd),
            bshape
        );
    }
    for i in [4usize, 5, 8, 9] {
        require!(
            !node.input_present(i),
            "optional input {} is unsupported",
            i
        );
    }
    require!(
        node.input_present(6) == node.input_present(7),
        "past key/value must be paired"
    );
    if node.input_present(6) {
        let (pk, pv) = match (node.input_info(6), node.input_info(7)) {
            (Some(pk), Some(pv)) => (pk, pv),
            _ => deny!("past key/value lack tensor type/shape info"),
        };
        require!(
            pk.dtype == qd
                && pv.dtype == qd
                && pk.shape.len() == 4
                && pv.shape.len() == 4
                && pk.shape[1] == h
                && pv.shape[1] == h
                && pk.shape[3] == dk / h
                && pv.shape[3] == dv / h,
            "past key/value must be rank-4 cache tensors matching Q/K/V dtype and heads"
        );
    }
    require!(
        node.output_present(1) == node.output_present(2),
        "present key/value outputs must be paired"
    );
    require!(
        !(node.output_present(3) && node.int_attr("unidirectional", 0) != 0),
        "qk output with unidirectional attention is unsupported"
    );
    Ok(())
}

/// PackedMultiHeadAttention (com.microsoft). Separate packed Q/K/V without projection or attention
/// bias. Runtime cumulative sequence lengths partition the token-major rows into independent
/// sequences; output remains in the same packed order.
pub(super) fn packed_multihead_attention_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() >= 6 && node.num_outputs() >= 1,
        "expects at least 6 inputs and 1 output"
    );
    let (q, k, v, token_offset, cumulative, output) = match (
        node.input_info(0),
        node.input_info(1),
        node.input_info(2),
        node.input_info(4),
        node.input_info(5),
        node.output_info(0),
    ) {
        (Some(q), Some(k), Some(v), Some(t), Some(c), Some(o)) => (q, k, v, t, c, o),
        _ => deny!("Q/K/V, packing metadata, or output lacks tensor type/shape info"),
    };
    require!(
        is_mlx_float(q.dtype)
            && q.dtype == k.dtype
            && k.dtype == v.dtype
            && v.dtype == output.dtype,
        "Q/K/V and output must share one MLX float dtype"
    );
    require!(
        q.shape.len() == 2 && k.shape == q.shape && v.shape.len() == 2,
        "separate Q/K/V must be token-major rank-2 tensors"
    );
    require!(
        q.shape[1] > 0 && v.shape[1] > 0,
        "Q/K/V hidden dimensions must be static and positive"
    );
    let num_heads = node.int_attr("num_heads", 0);
    require!(
        num_heads > 0 && q.shape[1] % num_heads == 0 && v.shape[1] % num_heads == 0,
        "Q/K/V hidden dimensions must divide num_heads"
    );
    require!(
        token_offset.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
            && token_offset.shape.len() == 2,
        "token_offset must be rank-2 int32"
    );
    require!(
        cumulative.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 && cumulative.shape.len() == 1,
        "cumulative_sequence_length must be rank-1 int32"
    );
    require!(
        !node.input_present(3),
        "QKV projection bias is not supported"
    );
    require!(
        node.num_inputs() < 7 || !node.input_present(6),
        "attention_bias is not supported"
    );
    Ok(())
}

/// RotaryEmbedding (ai.onnx opset 23 / com.microsoft). Float 3D (B,S,H*hd)+num_heads or 4D input;
/// [B,S] gather, [1] offset (com.microsoft), or (ai.onnx only) absent pos with [B,S,half] cache.
pub(super) fn rotary_embedding_claim(node: &NodeView) -> ClaimResult {
    require!(node.num_outputs() > 0, "requires at least 1 output");
    let ms = node.domain() == "com.microsoft";
    let ci = if ms { 2 } else { 1 };
    let si = if ms { 3 } else { 2 };
    let pi = if ms { 1 } else { 3 };
    let min_inputs = if ms { 4 } else { 3 };
    require!(
        node.num_inputs() >= min_inputs,
        "expects at least {} inputs, got {}",
        min_inputs,
        node.num_inputs()
    );
    let (xd, xshape) = match node.input_info(0) {
        Some(i) => (i.dtype, i.shape),
        None => deny!("input lacks tensor type/shape info"),
    };
    let (cd, cshape) = match node.input_info(ci) {
        Some(i) => (i.dtype, i.shape),
        None => deny!("cos cache lacks tensor type/shape info"),
    };
    require!(node.input_present(si), "sin cache input is required");
    let sd = match dtype_of(node, si) {
        Some(t) => t,
        None => deny!("sin cache lacks tensor type/shape info"),
    };
    let od = match node.output_info(0) {
        Some(o) => o.dtype,
        None => deny!("output lacks tensor type/shape info"),
    };
    require!(
        is_mlx_float(xd) && cd == xd && sd == xd && od == xd,
        "input, cos cache, sin cache, and output must share one MLX float dtype, got {}, {}, {}, {}",
        crate::registry::ort_dtype_name(xd),
        crate::registry::ort_dtype_name(cd),
        crate::registry::ort_dtype_name(sd),
        crate::registry::ort_dtype_name(od)
    );
    let rank = xshape.len();
    if rank == 3 {
        let nh = node.int_attr("num_heads", 0);
        require!(
            ms || nh > 0,
            "standard rank-3 RotaryEmbedding requires num_heads"
        );
        if nh > 0 {
            require!(
                xshape[2] > 0 && xshape[2] % nh == 0,
                "rank-3 input hidden dimension {} must divide evenly by positive num_heads {}",
                xshape[2],
                nh
            );
        } else {
            // num_heads=0 (Gemma3n form): infer head size from the cos cache. Only the full-head
            // rotary case (rotary_embedding_dim=0) lets us derive head_size = 2 * cos_last_dim.
            let red = node.int_attr("rotary_embedding_dim", 0);
            require!(
                red == 0,
                "rank-3 RotaryEmbedding with num_heads=0 needs rotary_embedding_dim=0 (full-head \
                 rotary) to infer the head size; got rotary_embedding_dim={red}"
            );
            let half = cshape.last().copied().unwrap_or(0);
            let head = 2 * half;
            require!(
                head > 0 && xshape[2] > 0 && xshape[2] % head == 0,
                "rank-3 input hidden dimension {} must divide evenly by the inferred head size {} \
                 (2 × cos-cache last dim); num_heads=0",
                xshape[2],
                head
            );
        }
    } else {
        require!(rank == 4, "input must have rank 3 or 4, got rank {}", rank);
    }
    require!(
        node.input_info(si).is_some_and(|s| s.shape == cshape),
        "cos/sin cache shapes must match"
    );
    let half = cshape.last().copied().unwrap_or(0);
    let nh = node.int_attr("num_heads", 0);
    let head = if rank == 4 {
        xshape[3]
    } else if nh > 0 {
        xshape[2] / nh
    } else {
        2 * half
    };
    let rotary_dim = node.int_attr("rotary_embedding_dim", 0);
    require!(
        half > 0
            && (head < 0 || (head % 2 == 0 && 2 * half <= head))
            && (rotary_dim == 0 || rotary_dim == 2 * half),
        "rotary cache width must match an even rotary dimension within the head"
    );
    let has_pos = node.input_present(pi);
    require!(
        !ms || has_pos,
        "com.microsoft RotaryEmbedding requires position_ids"
    );
    if has_pos {
        let (pd, pshape) = match node.input_info(pi) {
            Some(i) => (i.dtype, i.shape),
            None => deny!("position_ids lacks tensor type/shape info"),
        };
        require!(
            pd == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                || (ms && pd == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
            "position_ids must have int32 or int64 dtype, got {}",
            crate::registry::ort_dtype_name(pd)
        );
        let gather = pshape.len() == 2;
        let offset = ms && pshape.len() == 1 && pshape[0] == 1;
        require!(
            gather || offset,
            "position_ids must be [B,S] or, for com.microsoft, [1], got shape {:?}",
            pshape
        );
        require!(
            cshape.len() == 2,
            "gather/offset cos cache must have rank 2, got shape {:?}",
            cshape
        );
        if gather {
            let seq_axis = if rank == 4 { 2 } else { 1 };
            require!(
                (pshape[0] < 0 || xshape[0] < 0 || pshape[0] == xshape[0])
                    && (pshape[1] < 0 || xshape[seq_axis] < 0 || pshape[1] == xshape[seq_axis]),
                "position_ids must match input batch and sequence dimensions"
            );
        }
    } else {
        require!(
            cshape.len() == 3,
            "absent-position cos cache must have rank 3, got shape {:?}",
            cshape
        );
        let seq_axis = if rank == 4 { 2 } else { 1 };
        require!(
            (cshape[0] < 0 || xshape[0] < 0 || cshape[0] == xshape[0])
                && (cshape[1] < 0 || xshape[seq_axis] < 0 || cshape[1] == xshape[seq_axis]),
            "per-position caches must match input batch and sequence dimensions"
        );
    }
    Ok(())
}

pub(super) fn mrotary_embedding_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 4 && node.num_outputs() == 1,
        "MRotaryEmbedding expects 4 inputs and 1 output"
    );
    let (x, pos, cos, sin, out) = match (
        node.input_info(0),
        node.input_info(1),
        node.input_info(2),
        node.input_info(3),
        node.output_info(0),
    ) {
        (Some(x), Some(pos), Some(cos), Some(sin), Some(out)) => (x, pos, cos, sin, out),
        _ => deny!("MRotaryEmbedding requires typed input/output tensors"),
    };
    require!(
        is_mlx_float(x.dtype)
            && cos.dtype == x.dtype
            && sin.dtype == x.dtype
            && out.dtype == x.dtype,
        "input, caches, and output must share one MLX float dtype"
    );
    require!(
        (x.shape.len() == 3 || x.shape.len() == 4)
            && x.shape.iter().all(|&d| d != 0)
            && *x.shape.last().unwrap() > 0
            && out.shape.len() == x.shape.len()
            && out
                .shape
                .iter()
                .zip(&x.shape)
                .all(|(&a, &b)| a < 0 || b < 0 || a == b),
        "input/output must have compatible nonempty rank-3/rank-4 shapes and static positive width"
    );
    let (b, s, hd) = if x.shape.len() == 4 {
        (x.shape[0], x.shape[2], x.shape[3])
    } else {
        let nh = node.int_attr("num_heads", 0);
        require!(
            nh > 0 && x.shape[2] % nh == 0,
            "rank-3 input requires positive num_heads dividing hidden_size"
        );
        (x.shape[0], x.shape[1], x.shape[2] / nh)
    };
    require!(
        pos.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
            && pos.shape.len() == 3
            && pos
                .shape
                .iter()
                .zip([3, b, s])
                .all(|(&a, b)| a < 0 || b < 0 || a == b),
        "position_ids must be int64 [3,B,S]"
    );
    require!(
        cos.shape.len() == 2 && sin.shape == cos.shape && cos.shape[1] > 0,
        "cos/sin caches must have equal static rank-2 shapes"
    );
    let rot = node.int_attr("rotary_embedding_dim", 0);
    require!(
        rot == 0 || node.int_attr("num_heads", 0) > 0,
        "num_heads must be positive when rotary_embedding_dim is specified"
    );
    let effective_rot = if rot == 0 { hd } else { rot };
    require!(
        effective_rot > 0
            && effective_rot % 2 == 0
            && effective_rot <= hd
            && cos.shape[1] == effective_rot / 2,
        "rotary dimension and cache width are inconsistent with head_size"
    );
    let (present, sections) = node.ints_attr("mrope_section");
    require!(
        present
            && sections.len() == 3
            && sections.iter().all(|&v| v >= 0)
            && sections.iter().sum::<i64>() == effective_rot / 2,
        "mrope_section must contain 3 non-negative values summing to rotary_dim/2"
    );
    require!(
        matches!(node.int_attr("mrope_layout", 0), 0 | 1),
        "mrope_layout must be 0 or 1"
    );
    Ok(())
}

pub(super) fn shapeless(
    registry: &mut OpRegistry,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
) {
    registry.register_shapeless(OpRegistration {
        semantic_state: crate::registry::SemanticState::Unknown,
        domain: crate::registry::OpDomain::Other("com.microsoft"),
        op_type,
        handler,
        claim,
    });
}

pub(super) fn shape_keyed(
    registry: &mut OpRegistry,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
    reason: &'static str,
) {
    registry.register_shape_keyed(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Unknown,
            domain: crate::registry::OpDomain::Other("com.microsoft"),
            op_type,
            handler,
            claim,
        },
        reason,
    );
}

// ---- PagedAttention (com.microsoft) ------------------------------------------------------------
// Block-paged KV-cache attention with packed var-length batches (vLLM-style continuous batching).
// ORT ships this CUDA-only (no CPU kernel), so the MLX EP claiming it is the only way such a model
// runs on Apple Silicon. This is an EAGER, data-dependent op: the packing boundaries
// (cumulative_sequence_length), per-sequence past lengths (past_seqlens) and the physical block map
// (block_table) are runtime INT32 tensors, read host-side each forward. For each sequence we gather
// its cached K/V from the scattered physical blocks, append the new (optionally RoPE'd) K/V, run a
// GQA SDPA in fp32, and pack the outputs back. Causality is optional; RoPE uses exact cache rows.
// SEPARATE packed QKV, softcap, and left windows compose on this eager path.

/// Read host integer metadata directly; evaluate MLX only for graph-produced values.
pub(super) fn read_int_input(
    ctx: &mut TranslationContext,
    r: &crate::engine::TensorRef,
) -> Result<Vec<i64>, MlxError> {
    if matches!(r.source, Src::Initializer | Src::CtxInput) {
        return ctx.read_ints(r);
    }
    let a = ctx.resolve(r)?;
    let a = ctx.astype(a, mlx::mlx_dtype__MLX_INT64)?;
    let a = ctx.contiguous_eval(a)?;
    let sh = ctx.shape_of(a);
    let n: usize = sh.iter().map(|&d| d as usize).product();
    if n == 0 {
        return Ok(Vec::new());
    }
    let p = unsafe { mlx::mlx_array_data_int64(a) };
    if p.is_null() {
        return Err("Attention: evaluated integer metadata has no host data".to_string());
    }
    Ok(unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
}

/// Build a 1-D int32 MLX array from concrete host indices (physical block ids for a `take`).
pub(super) fn i32_host_array(ctx: &mut TranslationContext, data: &[i32]) -> mlx::mlx_array {
    ctx.keep(Array::from_data(
        data.as_ptr() as *const c_void,
        &[data.len() as i32],
        mlx::mlx_dtype__MLX_INT32,
    ))
}

/// Repeat each of `kv` heads `g` times along the head axis of a `[1, kv, s, hd]` tensor, yielding
/// `[1, kv*g, s, hd]` — the GQA broadcast (output head e reads kv head e/g), matching np.repeat.
pub(super) fn gqa_repeat_heads(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    kv: i32,
    g: i32,
    s: i32,
    hd: i32,
) -> Result<mlx::mlx_array, MlxError> {
    if g == 1 {
        return Ok(x);
    }
    let r = ctx.reshape(x, &[1, kv, 1, s, hd])?;
    let bshape = [1, kv, g, s, hd];
    let b = ctx.emit(|res, st| unsafe {
        mlx::mlx_broadcast_to(res, r, bshape.as_ptr(), bshape.len(), st)
    })?;
    ctx.reshape(b, &[1, kv * g, s, hd])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn paged_sdpa(
    ctx: &mut TranslationContext,
    q: mlx::mlx_array,
    k: mlx::mlx_array,
    v: mlx::mlx_array,
    scale: f32,
    mask: Option<mlx::mlx_array>,
    head_sink: Option<mlx::mlx_array>,
    softcap: f32,
) -> Result<mlx::mlx_array, MlxError> {
    if head_sink.is_none() && softcap == 0.0 {
        return match mask {
            Some(mask) => sdpa(ctx, q, k, v, scale, b"array\0", mask),
            None => sdpa(ctx, q, k, v, scale, b"\0", empty_array()),
        };
    }
    let scores = capped_attention_logits(ctx, q, k, scale, softcap)?;
    let scores = match mask {
        Some(mask) => ctx.add(scores, mask)?,
        None => scores,
    };
    let probs = attention_probs_with_sink(ctx, scores, head_sink)?;
    ctx.matmul(probs, v)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rope_with_offset(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    head_size: i32,
    rotary_dim: i32,
    rotary_offset: i32,
    interleaved: bool,
    position_offset: i32,
    cos: mlx::mlx_array,
    sin: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let seq = ctx.shape_of(x)[2];
    let half = rotary_dim / 2;
    let cos = cos_sin_row(ctx, cos, position_offset, seq, half)?;
    let sin = cos_sin_row(ctx, sin, position_offset, seq, half)?;
    if rotary_offset == 0 {
        return gqa_rope(ctx, x, cos, sin, half, interleaved);
    }
    let shape = ctx.shape_of(x);
    let prefix = slice(
        ctx,
        x,
        &[0, 0, 0, 0],
        &[shape[0], shape[1], shape[2], rotary_offset],
    )?;
    let middle = slice(
        ctx,
        x,
        &[0, 0, 0, rotary_offset],
        &[shape[0], shape[1], shape[2], rotary_offset + rotary_dim],
    )?;
    let middle = gqa_rope(ctx, middle, cos, sin, half, interleaved)?;
    let mut out = concat2(ctx, prefix, middle, 3)?;
    if rotary_offset + rotary_dim < head_size {
        let suffix = slice(
            ctx,
            x,
            &[0, 0, 0, rotary_offset + rotary_dim],
            &[shape[0], shape[1], shape[2], head_size],
        )?;
        out = concat2(ctx, out, suffix, 3)?;
    }
    Ok(out)
}
