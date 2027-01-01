use super::*;

/// Convert an ONNX boolean attention mask (`true = attend`) to the additive representation used
/// by the composed Attention path.
pub(super) fn mask_as_additive(
    ctx: &mut TranslationContext,
    mask: mlx::mlx_array,
    dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    if ctx.dtype_of(mask) != mlx::mlx_dtype__MLX_BOOL {
        return ctx.astype(mask, dt);
    }
    let zero = ctx.scalar_f32(0.0);
    let zero = ctx.astype(zero, dt)?;
    let neg = ctx.scalar_f32(f32::NEG_INFINITY);
    let neg = ctx.astype(neg, dt)?;
    ctx.where_(mask, zero, neg)
}

/// Materialize a schema-broadcastable attention mask to score shape. ONNX permits a short final
/// key axis and defines its missing suffix as `-inf`; MLX broadcast alone cannot express that pad.
pub(super) fn attention_mask_to_score_shape(
    ctx: &mut TranslationContext,
    mask: mlx::mlx_array,
    b: i32,
    h: i32,
    q_len: i32,
    k_len: i32,
    dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    let mask = mask_as_additive(ctx, mask, dt)?;
    let mask_shape = ctx.shape_of(mask);
    let width = match mask_shape.last().copied() {
        None | Some(1) => k_len,
        Some(width) => width,
    };
    if width > k_len {
        return Err(format!(
            "Attention: attn_mask key dimension {width} exceeds total key sequence length {k_len}"
        ));
    }
    let shape = [b, h, q_len, width];
    let mask = ctx.emit(|res, st| unsafe {
        mlx::mlx_broadcast_to(res, mask, shape.as_ptr(), shape.len(), st)
    })?;
    if width == k_len {
        return Ok(mask);
    }
    let tail = ctx.zeros(&[b, h, q_len, k_len - width], dt)?;
    let neg = ctx.scalar_f32(f32::NEG_INFINITY);
    let neg = ctx.astype(neg, dt)?;
    let tail = add(ctx, tail, neg)?;
    concat2(ctx, mask, tail, 3)
}

/// Repeat grouped K/V heads for the composed Attention path. The fast SDPA path keeps native GQA;
/// only softcap/QK-output forms need this materialization.
pub(super) fn gqa_repeat_heads_batched(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    b: i32,
    kv: i32,
    groups: i32,
    s: i32,
    hd: i32,
) -> Result<mlx::mlx_array, MlxError> {
    if groups == 1 {
        return Ok(x);
    }
    let r = ctx.reshape(x, &[b, kv, 1, s, hd])?;
    let shape = [b, kv, groups, s, hd];
    let expanded = ctx.emit(|res, st| unsafe {
        mlx::mlx_broadcast_to(res, r, shape.as_ptr(), shape.len(), st)
    })?;
    ctx.reshape(expanded, &[b, kv * groups, s, hd])
}

/// Build the v25 Attention additive overlay for causal/window/nonpad contracts. `None` means
/// neither the op nor its caller needs a mask, preserving the fused SDPA route.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_overlay_mask(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    b: i32,
    q_len: i32,
    k_len: i32,
    past_len: i32,
    dt: mlx::mlx_dtype,
    mask: Option<mlx::mlx_array>,
) -> Result<Option<mlx::mlx_array>, MlxError> {
    let causal = attr_int(n, "is_causal", 0) != 0;
    let left = attr_int(n, "left_window_size", -1) as i32;
    let right = attr_int(n, "right_window_size", -1) as i32;
    let nonpad = present(n, 6);
    if !causal && left < 0 && right < 0 && !nonpad {
        return mask.map(|m| mask_as_additive(ctx, m, dt)).transpose();
    }

    let i32t = mlx::mlx_dtype__MLX_INT32;
    let key = ctx.arange(0.0, k_len as f64, 1.0, i32t)?;
    let key = ctx.reshape(key, &[1, 1, 1, k_len])?;
    let query = ctx.arange(0.0, q_len as f64, 1.0, i32t)?;
    let query = ctx.reshape(query, &[1, 1, q_len, 1])?;
    let query = if nonpad {
        let lengths = ctx.resolve(&n.inputs[6])?;
        let lengths = ctx.astype(lengths, i32t)?;
        let q_len = ctx.scalar_f32(q_len as f32);
        let q_len = ctx.astype(q_len, i32t)?;
        let offset = sub(ctx, lengths, q_len)?;
        let offset = ctx.reshape(offset, &[b, 1, 1, 1])?;
        add(ctx, query, offset)?
    } else if past_len != 0 {
        let past_len = ctx.scalar_f32(past_len as f32);
        let past_len = ctx.astype(past_len, i32t)?;
        add(ctx, query, past_len)?
    } else {
        query
    };

    let mut allowed = if causal {
        ctx.less_equal(key, query)?
    } else {
        ctx.binary(mlx::mlx_equal, key, key)?
    };
    if left >= 0 {
        let left = ctx.scalar_f32(left as f32);
        let left = ctx.astype(left, i32t)?;
        let left_limit = sub(ctx, query, left)?;
        let within_left = ctx.less_equal(left_limit, key)?;
        allowed = ctx.binary(mlx::mlx_logical_and, allowed, within_left)?;
    }
    if right >= 0 {
        let right = ctx.scalar_f32(right as f32);
        let right = ctx.astype(right, i32t)?;
        let right_limit = add(ctx, query, right)?;
        let within_right = ctx.less_equal(key, right_limit)?;
        allowed = ctx.binary(mlx::mlx_logical_and, allowed, within_right)?;
    }
    if nonpad {
        let lengths = ctx.resolve(&n.inputs[6])?;
        let lengths = ctx.astype(lengths, i32t)?;
        let lengths = ctx.reshape(lengths, &[b, 1, 1, 1])?;
        let valid_key = ctx.binary(mlx::mlx_less, key, lengths)?;
        allowed = ctx.binary(mlx::mlx_logical_and, allowed, valid_key)?;
    }
    let zero = ctx.scalar_f32(0.0);
    let zero = ctx.astype(zero, dt)?;
    let neg = ctx.scalar_f32(f32::NEG_INFINITY);
    let neg = ctx.astype(neg, dt)?;
    let mut overlay = ctx.where_(allowed, zero, neg)?;
    if let Some(mask) = mask {
        let mask = mask_as_additive(ctx, mask, dt)?;
        overlay = add(ctx, overlay, mask)?;
    }
    Ok(Some(overlay))
}

pub(super) fn attention_softmax(
    ctx: &mut TranslationContext,
    scores: mlx::mlx_array,
    precision: mlx::mlx_dtype,
    output_dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    let scores = ctx.astype(scores, precision)?;
    let probs = ctx.softmax_axis(scores, 3)?;
    ctx.astype(probs, output_dt)
}

pub(super) fn attention_zero_fully_masked_rows(
    ctx: &mut TranslationContext,
    values: mlx::mlx_array,
    additive_mask: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let row_max = if ctx.shape_of(additive_mask).is_empty() {
        additive_mask
    } else {
        ctx.emit(|res, st| unsafe { mlx::mlx_max_axis(res, additive_mask, -1, true, st) })?
    };
    let neg = ctx.scalar_f32(f32::NEG_INFINITY);
    let neg = ctx.astype(neg, ctx.dtype_of(additive_mask))?;
    let all_masked = ctx.binary(mlx::mlx_equal, row_max, neg)?;
    let zero = ctx.scalar_f32(0.0);
    let zero = ctx.astype(zero, ctx.dtype_of(values))?;
    // Decide on the bias, not on possibly NaN logits/output. Select, rather than multiply,
    // so empty rows become zero without clearing NaNs from rows with attendable keys.
    ctx.where_(all_masked, zero, values)
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit attention tensors and head/cache geometry"
)]
pub(super) fn attention_qk_output_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    q: mlx::mlx_array,
    k: mlx::mlx_array,
    v: mlx::mlx_array,
    b: i32,
    qh: i32,
    kvh: i32,
    q_len: i32,
    k_len: i32,
    q_hd: i32,
    v_hd: i32,
    past_len: i32,
    dt: mlx::mlx_dtype,
    mask: Option<mlx::mlx_array>,
) -> Result<mlx::mlx_array, MlxError> {
    let groups = qh / kvh;
    let k = gqa_repeat_heads_batched(ctx, k, b, kvh, groups, k_len, q_hd)?;
    let kt = ctx.transpose(k, &[0, 1, 3, 2])?;
    let scale = ctx.scalar_f32(attr_scale(n, q_hd).sqrt());
    let scale = ctx.astype(scale, dt)?;
    let q = mul(ctx, q, scale)?;
    let kt = mul(ctx, kt, scale)?;
    let raw = ctx.matmul(q, kt)?;
    let softcap = n.floats.get("softcap").copied().unwrap_or(0.0);
    let capped = if softcap == 0.0 {
        raw
    } else {
        let cap = ctx.scalar_f32(softcap);
        let cap = ctx.astype(cap, dt)?;
        let scaled = ctx.binary(mlx::mlx_divide, raw, cap)?;
        let tanh = ctx.unary(mlx::mlx_tanh, scaled)?;
        mul(ctx, tanh, cap)?
    };
    let mask = mask
        .map(|mask| attention_mask_to_score_shape(ctx, mask, b, qh, q_len, k_len, dt))
        .transpose()?;
    let overlay = attention_overlay_mask(ctx, n, b, q_len, k_len, past_len, dt, mask)?;
    let biased = match overlay {
        Some(overlay) => add(ctx, capped, overlay)?,
        None => capped,
    };
    let precision = mlx_softmax_precision(n.ints.get("softmax_precision").copied()).unwrap_or(dt);
    let mut probs = attention_softmax(ctx, biased, precision, dt)?;
    if let Some(overlay) = overlay {
        probs = attention_zero_fully_masked_rows(ctx, probs, overlay)?;
    }

    if n.outputs.len() > 3 && !n.outputs[3].name.is_empty() {
        let mode = attr_int(n, "qk_matmul_output_mode", 0);
        let output = match mode {
            1 => capped,
            2 => biased,
            3 => probs,
            _ => raw,
        };
        ctx.bind(&n.outputs[3], output);
    }
    let v = gqa_repeat_heads_batched(ctx, v, b, kvh, groups, k_len, v_hd)?;
    let probs_for_v = ctx.astype(probs, ctx.dtype_of(v))?;
    let out = ctx.matmul(probs_for_v, v)?;
    let out = ctx.astype(out, dt)?;
    match overlay {
        // Zero probabilities alone do not guarantee zero Y when V contains NaN or infinity.
        Some(overlay) => attention_zero_fully_masked_rows(ctx, out, overlay),
        None => Ok(out),
    }
}
