use super::*;

/// Dequantize a symmetric int4/int8 expert-weight tensor [E, N, ceil(K/pack)] to a dense [E, N, K]
/// MLX array in `comp_dt`. Faithful to ORT's `DequantizeBlock`: value = (q - 2^(bits-1)) * scale,
/// where the nibble/byte for column c is at packed index c/pack with shift (c%pack)*bits, and each
/// scale spans `block_size` columns along K (column-wise = one scale per row when block_size==0).
#[allow(clippy::too_many_arguments)] // full expert-weight geometry (E/N/K/bits/block) + ctx/indices
pub(super) fn qmoe_dequant(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    widx: usize,
    sidx: usize,
    e: i64,
    nrows: i64,
    k: i64,
    bits: i64,
    block_size: i64,
    comp_dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    let pack = 8 / bits;
    if block_size > 0 && k % block_size != 0 {
        return Err(format!(
            "QMoE: K={k} not divisible by block_size={block_size}"
        ));
    }
    let blocks = if block_size > 0 { k / block_size } else { 1 };
    let block = if block_size > 0 { block_size } else { k };
    let rows = (e * nrows) as i32;
    let packed_k = (k + pack - 1) / pack;
    let wp = ctx.resolve(&n.inputs[widx])?;
    let w2d = ctx.reshape(wp, &[rows, packed_k as i32])?;
    let q = if bits == 4 {
        let un = unpack_nibbles(ctx, w2d)?; // [rows, 2*ceil(K/2)]
        let cols = ctx.shape_of(un)[1];
        if cols != k as i32 {
            ctx.slice(un, &[0, 0], &[rows, k as i32])?
        } else {
            un
        }
    } else {
        w2d // 8-bit: one byte per value, already [rows, K]
    };
    let qf = ctx.astype(q, comp_dt)?;
    let zpv = f32(ctx, (1i64 << (bits - 1)) as f32);
    let zp = ctx.astype(zpv, comp_dt)?;
    let centered = sub(ctx, qf, zp)?;
    let scales = ctx.resolve(&n.inputs[sidx])?;
    let sc2d = ctx.reshape(scales, &[rows, blocks as i32])?;
    let sc2d = ctx.astype(sc2d, comp_dt)?;
    let sc_full = broadcast_blocks(ctx, sc2d, rows, blocks as i32, block as i32)?;
    let deq = mul(ctx, centered, sc_full)?;
    ctx.reshape(deq, &[e as i32, nrows as i32, k as i32])
}

/// SwiGLU on interleaved gate/linear halves (matches ORT `ApplySwiGLUActivation`):
/// g = min(gate, limit); l = clamp(linear, -limit, limit); out = g*sigmoid(alpha*g) * (l + beta).
/// The clamp (limit=+inf), the alpha scale (alpha=1) and the beta shift (beta=0) are identities in
/// the standard SwiGLU form, so we skip those dispatches — fewer eager kernels, same result.
pub(super) fn qmoe_swiglu(
    ctx: &mut TranslationContext,
    gate: mlx::mlx_array,
    linear: mlx::mlx_array,
    alpha: f32,
    beta: f32,
    limit: f32,
    comp_dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    let (g, l) = if limit.is_finite() {
        let lim_v = f32(ctx, limit);
        let lim = ctx.astype(lim_v, comp_dt)?;
        let neglim_v = f32(ctx, -limit);
        let neglim = ctx.astype(neglim_v, comp_dt)?;
        let g = ctx.binary(mlx::mlx_minimum, gate, lim)?;
        let l = ctx.emit(|res, s| unsafe { mlx::mlx_clip(res, linear, neglim, lim, s) })?;
        (g, l)
    } else {
        (gate, linear)
    };
    let ag = if alpha != 1.0 {
        let alpha_v = f32(ctx, alpha);
        let alpha_c = ctx.astype(alpha_v, comp_dt)?;
        mul(ctx, g, alpha_c)?
    } else {
        g
    };
    let sig = ctx.unary(mlx::mlx_sigmoid, ag)?;
    let swish = mul(ctx, g, sig)?;
    let lb = if beta != 0.0 {
        let beta_v = f32(ctx, beta);
        let beta_c = ctx.astype(beta_v, comp_dt)?;
        add(ctx, l, beta_c)?
    } else {
        l
    };
    mul(ctx, swish, lb)
}

/// Elementwise activation for the non-SwiGLU forms (matches ORT `ApplyActivation`).
pub(super) fn qmoe_activation(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    act: &str,
    comp_dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    match act {
        "relu" => {
            let z_v = f32(ctx, 0.0);
            let z = ctx.astype(z_v, comp_dt)?;
            ctx.binary(mlx::mlx_maximum, x, z)
        }
        "silu" => {
            let s = ctx.unary(mlx::mlx_sigmoid, x)?;
            mul(ctx, x, s)
        }
        "gelu" => {
            // 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))
            let c0_v = f32(ctx, 0.044715);
            let c0 = ctx.astype(c0_v, comp_dt)?;
            let x2 = mul(ctx, x, x)?;
            let x3 = mul(ctx, x2, x)?;
            let cx3 = mul(ctx, x3, c0)?;
            let inner = add(ctx, x, cx3)?;
            let s_v = f32(ctx, 0.797_884_6);
            let s = ctx.astype(s_v, comp_dt)?;
            let scaled = mul(ctx, inner, s)?;
            let th = ctx.unary(mlx::mlx_tanh, scaled)?;
            let one_v = f32(ctx, 1.0);
            let one = ctx.astype(one_v, comp_dt)?;
            let onep = add(ctx, th, one)?;
            let half_v = f32(ctx, 0.5);
            let half = ctx.astype(half_v, comp_dt)?;
            let hx = mul(ctx, x, half)?;
            mul(ctx, hx, onep)
        }
        "identity" => Ok(x),
        other => Err(format!("QMoE: unsupported activation {other}")),
    }
}

pub(super) fn qmoe_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let k_top = *n.ints.get("k").unwrap_or(&1) as i32;
    let bits = *n.ints.get("expert_weight_bits").unwrap_or(&4);
    let bits1 = n
        .ints
        .get("fc1_expert_weight_bits")
        .copied()
        .unwrap_or(bits);
    let bits2 = n
        .ints
        .get("fc2_expert_weight_bits")
        .copied()
        .unwrap_or(bits);
    let block_size = *n.ints.get("block_size").unwrap_or(&0);
    let fusion = *n.ints.get("swiglu_fusion").unwrap_or(&0);
    let act = n
        .strings
        .get("activation_type")
        .cloned()
        .unwrap_or_else(|| "relu".to_string());
    let alpha = *n.floats.get("activation_alpha").unwrap_or(&1.0);
    let beta = *n.floats.get("activation_beta").unwrap_or(&0.0);
    let limit = n
        .floats
        .get("swiglu_limit")
        .copied()
        .unwrap_or(f32::INFINITY);
    let x = ctx.resolve(&n.inputs[QMOE_IN_INPUT])?;
    let out_dt = ctx.dtype_of(x);
    let comp_dt = compute_float_dtype(out_dt);
    let xs = ctx.shape_of(x);
    if xs.is_empty() {
        return Err("QMoE: input must have rank >= 1".to_string());
    }
    let hidden = *xs.last().unwrap() as i64;
    let mut t: i64 = 1;
    for &d in &xs[..xs.len() - 1] {
        t *= d as i64;
    }

    // Expert dimensions from the (static) fc1 weight shape [E, F*I, H/pack].
    let w1_arr = ctx.resolve(&n.inputs[QMOE_IN_FC1_W])?;
    let w1s = ctx.shape_of(w1_arr);
    if w1s.len() != 3 {
        return Err("QMoE: fc1_experts_weights must be rank 3".to_string());
    }
    let e = w1s[0] as i64;
    let fi = w1s[1] as i64;
    let f = if fusion > 0 { 2 } else { 1 };
    if fi % f != 0 {
        return Err("QMoE: fc1 out features not divisible by fusion size".to_string());
    }
    let inter = fi / f;

    // ORT CPU orders (logit, expert-index) pairs descending, including ties.
    let router = ctx.resolve(&n.inputs[QMOE_IN_ROUTER])?;
    let router = ctx.reshape(router, &[t as i32, e as i32])?;
    let router_f = ctx.astype(router, mlx::mlx_dtype__MLX_FLOAT32)?;
    let indices = ctx.arange(0.0, e as f64, 1.0, mlx::mlx_dtype__MLX_INT32)?;
    let sentinel = ctx.scalar_i32(-1);
    let neg_inf = f32(ctx, f32::NEG_INFINITY);
    let zeros = ctx.zeros_like(router_f)?;
    let mut mask = ctx.binary(mlx::mlx_less, zeros, zeros)?;
    for _ in 0..k_top {
        let remaining = ctx.where_(mask, neg_inf, router_f)?;
        let maximum =
            ctx.emit(|res, s| unsafe { mlx::mlx_max_axis(res, remaining, 1, true, s) })?;
        let equal = ctx.binary(mlx::mlx_equal, remaining, maximum)?;
        let not_selected = ctx.unary(mlx::mlx_logical_not, mask)?;
        let eligible = ctx.binary(mlx::mlx_logical_and, equal, not_selected)?;
        let candidates = ctx.where_(eligible, indices, sentinel)?;
        let chosen =
            ctx.emit(|res, s| unsafe { mlx::mlx_max_axis(res, candidates, 1, true, s) })?;
        let selected = ctx.binary(mlx::mlx_equal, indices, chosen)?;
        mask = ctx.binary(mlx::mlx_logical_or, mask, selected)?;
    }
    let masked = ctx.where_(mask, router_f, neg_inf)?;
    let gate_f = ctx.softmax_axis(masked, 1)?; // [T, E] f32
    let gate = ctx.astype(gate_f, comp_dt)?;

    // Dequantize experts to dense [E, F*I, H] and [E, H, I].
    let w1 = qmoe_dequant(
        ctx,
        n,
        QMOE_IN_FC1_W,
        QMOE_IN_FC1_S,
        e,
        fi,
        hidden,
        bits1,
        block_size,
        comp_dt,
    )?;
    let w2 = qmoe_dequant(
        ctx,
        n,
        QMOE_IN_FC2_W,
        QMOE_IN_FC2_S,
        e,
        hidden,
        inter,
        bits2,
        block_size,
        comp_dt,
    )?;

    // FC1: C1[e,t,:] = X[t,:] @ W1[e]^T  ->  [E, T, F*I].
    let xc = ctx.astype(x, comp_dt)?;
    let x2 = ctx.reshape(xc, &[t as i32, hidden as i32])?;
    let x_e = ctx.expand_dims(x2, 0)?; // [1, T, H]
    let bshape = [e as i32, t as i32, hidden as i32];
    let x_b = ctx.emit(|res, s| unsafe {
        mlx::mlx_broadcast_to(res, x_e, bshape.as_ptr(), bshape.len(), s)
    })?;
    let x_b = ctx.contiguous(x_b)?;
    let w1t = ctx.transpose(w1, &[0, 2, 1])?; // [E, H, F*I]
    let mut c1 = ctx.matmul(x_b, w1t)?; // [E, T, F*I]
    if present(n, QMOE_IN_FC1_B) {
        let b1 = ctx.resolve(&n.inputs[QMOE_IN_FC1_B])?;
        let b1 = ctx.astype(b1, comp_dt)?;
        let b1 = ctx.reshape(b1, &[e as i32, 1, fi as i32])?;
        c1 = add(ctx, c1, b1)?;
    }

    // Activation -> A2 [E, T, I].
    let a2 = if act == "swiglu" {
        let c1r = ctx.reshape(c1, &[e as i32, t as i32, inter as i32, 2])?;
        let gate_p = ctx.slice(c1r, &[0, 0, 0, 0], &[e as i32, t as i32, inter as i32, 1])?;
        let lin_p = ctx.slice(c1r, &[0, 0, 0, 1], &[e as i32, t as i32, inter as i32, 2])?;
        let gate_p = ctx.reshape(gate_p, &[e as i32, t as i32, inter as i32])?;
        let lin_p = ctx.reshape(lin_p, &[e as i32, t as i32, inter as i32])?;
        qmoe_swiglu(ctx, gate_p, lin_p, alpha, beta, limit, comp_dt)?
    } else {
        qmoe_activation(ctx, c1, &act, comp_dt)?
    };

    // FC2: C2[e,t,:] = A2[e,t,:] @ W2[e]^T  ->  [E, T, H].
    let w2t = ctx.transpose(w2, &[0, 2, 1])?; // [E, I, H]
    let mut c2 = ctx.matmul(a2, w2t)?; // [E, T, H]
    if present(n, QMOE_IN_FC2_B) {
        let b2 = ctx.resolve(&n.inputs[QMOE_IN_FC2_B])?;
        let b2 = ctx.astype(b2, comp_dt)?;
        let b2 = ctx.reshape(b2, &[e as i32, 1, hidden as i32])?;
        c2 = add(ctx, c2, b2)?;
    }

    // Weighted sum over experts: out[t,:] = sum_e gate[t,e] * C2[e,t,:].
    let gate_t = ctx.transpose(gate, &[1, 0])?; // [E, T]
    let gate_e = ctx.reshape(gate_t, &[e as i32, t as i32, 1])?;
    let mask_t = ctx.transpose(mask, &[1, 0])?;
    let mask_e = ctx.reshape(mask_t, &[e as i32, t as i32, 1])?;
    let zero = ctx.scalar_f32(0.0);
    let zero = ctx.astype(zero, comp_dt)?;
    let c2 = ctx.where_(mask_e, c2, zero)?;
    let weighted = mul(ctx, c2, gate_e)?; // [E, T, H]
    let out_e = ctx.emit(|res, s| unsafe { mlx::mlx_sum_axis(res, weighted, 0, false, s) })?; // [T, H]
    let out = ctx.astype(out_e, out_dt)?;
    let out = ctx.reshape(out, &xs)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn qmoe_claim(node: &NodeView) -> ClaimResult {
    let ninputs = node.num_inputs();
    require!(
        ninputs >= 7,
        "QMoE expects at least 7 inputs (input, router, fc1_w, fc1_s, fc1_b, fc2_w, fc2_s), got {}",
        ninputs
    );
    let out_dt = match node.output_info(0) {
        Some(o) if is_mlx_float(o.dtype) => o.dtype,
        Some(o) => deny!(
            "output must have an MLX float dtype, got {}",
            crate::registry::ort_dtype_name(o.dtype)
        ),
        None => deny!("output lacks tensor type/shape info"),
    };
    match node.input_info(QMOE_IN_INPUT) {
        Some(i) => require!(
            i.dtype == out_dt,
            "input dtype must match output dtype {}",
            crate::registry::ort_dtype_name(out_dt)
        ),
        None => deny!("input lacks tensor type/shape info"),
    }
    let qt = node.string_attr("quant_type", "int");
    require!(
        qt == "int",
        "only quant_type='int' is supported (got {:?})",
        qt
    );
    require!(
        node.int_attr("weights_prepacked", -1) != 1,
        "weights_prepacked=1 uses an EP-specific layout and is unsupported"
    );
    let bits = node.int_attr("expert_weight_bits", 4);
    require!(
        bits == 4 || bits == 8,
        "expert_weight_bits must be 4 or 8 (got {bits})"
    );
    let bits1 = node.int_attr("fc1_expert_weight_bits", bits);
    let bits2 = node.int_attr("fc2_expert_weight_bits", bits);
    require!(
        matches!(bits1, 4 | 8) && matches!(bits2, 4 | 8),
        "effective fc1/fc2 expert weight bits must be 4 or 8"
    );
    require!(
        node.input_present(QMOE_IN_FC1_W) && node.input_present(QMOE_IN_FC2_W),
        "requires fc1/fc2 expert weights"
    );
    require!(
        node.input_present(QMOE_IN_FC1_S) && node.input_present(QMOE_IN_FC2_S),
        "int quant requires fc1/fc2 scales"
    );
    require!(
        !node.input_present(QMOE_IN_FC3_W),
        "fc3 experts (non-fused gated MLP) not supported"
    );
    require!(
        !node.input_present(QMOE_IN_FC1_ZP) && !node.input_present(QMOE_IN_FC2_ZP),
        "asymmetric quantization (zero_points) not supported"
    );
    require!(
        !node.input_present(QMOE_IN_ROUTER_W),
        "router_weights (decoupled select/aggregate routing) not supported"
    );
    require!(
        node.int_attr("use_sparse_mixer", 0) != 1,
        "sparse mixer routing not supported"
    );
    let act = node.string_attr("activation_type", "relu");
    require!(
        matches!(
            act.as_str(),
            "swiglu" | "silu" | "gelu" | "relu" | "identity"
        ),
        "unsupported activation_type {:?}",
        act
    );
    let fusion = node.int_attr("swiglu_fusion", 0);
    require!(
        fusion == 0 || node.int_attr("fc3_expert_weight_bits", bits) == bits1,
        "fused fc3_expert_weight_bits must equal effective fc1_expert_weight_bits"
    );
    if act == "swiglu" {
        require!(
            fusion == 1,
            "SwiGLU requires swiglu_fusion=1 (interleaved), got {fusion}"
        );
    } else {
        require!(
            fusion == 0,
            "swiglu_fusion is only valid with activation_type=swiglu"
        );
    }
    let k_top = node.int_attr("k", 1);
    require!(k_top >= 1, "k must be >= 1 (got {k_top})");
    // fc1 weights must be a static rank-3 [E, F*I, H/pack] tensor, and k <= num_experts.
    match node.input_info(QMOE_IN_FC1_W) {
        Some(w) => {
            require!(
                w.shape.len() == 3 && w.shape.iter().all(|&d| d > 0),
                "fc1_experts_weights must be a static rank-3 tensor, got shape {:?}",
                w.shape
            );
            require!(
                k_top <= w.shape[0],
                "k={k_top} exceeds num_experts={}",
                w.shape[0]
            );
        }
        None => deny!("fc1_experts_weights lacks tensor type/shape info"),
    }
    let input = node.input_info(QMOE_IN_INPUT).unwrap();
    let w1 = node.input_info(QMOE_IN_FC1_W).unwrap();
    require!(
        matches!(input.shape.len(), 2 | 3) && input.shape.last().is_some_and(|&d| d > 0),
        "input must have rank 2 or 3 and a positive static hidden size"
    );
    let hidden = *input.shape.last().unwrap();
    let experts = w1.shape[0];
    let fi = w1.shape[1];
    let factor = if fusion > 0 { 2 } else { 1 };
    require!(
        fi % factor == 0,
        "fc1 output size must divide the fusion factor"
    );
    let inter = fi / factor;
    require!(
        hidden % (8 / bits1) == 0 && inter % (8 / bits2) == 0,
        "expert weight rows must be byte-aligned"
    );
    let block = node.int_attr("block_size", 0);
    require!(
        block == 0
            || (block >= 16
                && (block as u64).is_power_of_two()
                && hidden % block == 0
                && inter % block == 0),
        "block_size must be zero or a power of two >=16 dividing hidden and intermediate sizes"
    );
    for (weight_idx, scale_idx, bias_idx, rows, cols, width) in [
        (
            QMOE_IN_FC1_W,
            QMOE_IN_FC1_S,
            QMOE_IN_FC1_B,
            fi,
            hidden,
            bits1,
        ),
        (
            QMOE_IN_FC2_W,
            QMOE_IN_FC2_S,
            QMOE_IN_FC2_B,
            hidden,
            inter,
            bits2,
        ),
    ] {
        let w = match node.input_info(weight_idx) {
            Some(w) => w,
            None => deny!("expert weight tensor is missing"),
        };
        require!(
            is_uint8(w.dtype) && w.shape == [experts, rows, cols * width / 8],
            "expert weight dtype/shape disagrees with effective projection bits"
        );
        let s = match node.input_info(scale_idx) {
            Some(s) => s,
            None => deny!("expert scales tensor is missing"),
        };
        let scale_shape = if block == 0 {
            vec![experts, rows]
        } else {
            vec![experts, rows, cols / block]
        };
        require!(
            is_mlx_float(s.dtype) && s.shape == scale_shape,
            "expert scales must be MLX float tensors matching projection geometry"
        );
        if let Some(bias) = node.input_info(bias_idx) {
            require!(
                bias.dtype == out_dt && bias.shape == [experts, rows],
                "expert bias must match activation dtype and projection geometry"
            );
        }
    }
    let router = match node.input_info(QMOE_IN_ROUTER) {
        Some(router) => router,
        None => deny!("router tensor is missing"),
    };
    let flat_tokens = input.shape[..input.shape.len() - 1]
        .iter()
        .try_fold(1i64, |a, &d| if d < 0 { None } else { a.checked_mul(d) });
    require!(
        router.dtype == out_dt
            && router.shape.len() == 2
            && router.shape[1] == experts
            && (router.shape[0] < 0 || flat_tokens.is_none_or(|t| router.shape[0] == t)),
        "router must match activation dtype and have one expert-logit row per token"
    );
    Ok(())
}
