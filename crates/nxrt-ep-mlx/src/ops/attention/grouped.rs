use super::*;

// ---- GroupQueryAttention composed RoPE ---------------------------------------------------------

/// Rotate-half (non-interleaved) or interleaved rotary over the first 2*half head dims of x [B,H,S,hd].
/// cos/sin are the exact per-position rows [S, half], broadcast over B and the head axis.
pub(super) fn gqa_rope(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    cos: mlx::mlx_array,
    sin: mlx::mlx_array,
    half: i32,
    interleaved: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let xs = ctx.shape_of(x); // [B,H,S,hd]
    let (b, h, s, hd) = (xs[0], xs[1], xs[2], xs[3]);
    let rot = 2 * half;
    let rotated = if !interleaved {
        let x1 = slice(ctx, x, &[0, 0, 0, 0], &[b, h, s, half])?;
        let x2 = slice(ctx, x, &[0, 0, 0, half], &[b, h, s, rot])?;
        let x1c = mul(ctx, x1, cos)?;
        let x2s = mul(ctx, x2, sin)?;
        let o1 = sub(ctx, x1c, x2s)?;
        let x2c = mul(ctx, x2, cos)?;
        let x1s = mul(ctx, x1, sin)?;
        let o2 = add(ctx, x2c, x1s)?;
        concat2(ctx, o1, o2, 3)?
    } else {
        let sl = slice(ctx, x, &[0, 0, 0, 0], &[b, h, s, rot])?;
        let xr = ctx.reshape(sl, &[b, h, s, half, 2])?;
        let xe = slice(ctx, xr, &[0, 0, 0, 0, 0], &[b, h, s, half, 1])?;
        let xo = slice(ctx, xr, &[0, 0, 0, 0, 1], &[b, h, s, half, 2])?;
        let c = ctx.reshape(cos, &[b, 1, s, half, 1])?;
        let sn = ctx.reshape(sin, &[b, 1, s, half, 1])?;
        let xe = ctx.reshape(xe, &[b, h, s, half, 1])?;
        let xo = ctx.reshape(xo, &[b, h, s, half, 1])?;
        let xec = mul(ctx, xe, c)?;
        let xosn = mul(ctx, xo, sn)?;
        let oe = sub(ctx, xec, xosn)?;
        let xoc = mul(ctx, xo, c)?;
        let xesn = mul(ctx, xe, sn)?;
        let oo = add(ctx, xoc, xesn)?;
        let cat = concat2(ctx, oe, oo, 4)?;
        ctx.reshape(cat, &[b, h, s, rot])?
    };
    if rot == hd {
        return Ok(rotated);
    }
    let tail = slice(ctx, x, &[0, 0, 0, rot], &[b, h, s, hd])?;
    concat2(ctx, rotated, tail, 3)
}

/// New eager forms combine rotary terms before rounding back to activation storage.
pub(super) fn gqa_rope_f32(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    cos: mlx::mlx_array,
    sin: mlx::mlx_array,
    half: i32,
    interleaved: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let dt = ctx.dtype_of(x);
    let x = ctx.astype(x, mlx::mlx_dtype__MLX_FLOAT32)?;
    let cos = ctx.astype(cos, mlx::mlx_dtype__MLX_FLOAT32)?;
    let sin = ctx.astype(sin, mlx::mlx_dtype__MLX_FLOAT32)?;
    let out = gqa_rope(ctx, x, cos, sin, half, interleaved)?;
    ctx.astype(out, dt)
}

/// Slice the cos/sin cache rows for positions [past, past+S) -> [S, half] (eager static slice).
pub(super) fn cos_sin_row(
    ctx: &mut TranslationContext,
    cache: mlx::mlx_array,
    past: i32,
    seq: i32,
    half: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let shape = ctx.shape_of(cache);
    if shape.len() != 2 || past < 0 || seq < 0 || past > shape[0] - seq || half > shape[1] {
        return Err("RotaryEmbedding: requested positions exceed the supplied cache".to_string());
    }
    slice(ctx, cache, &[past, 0], &[past + seq, half])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gqa_rotary_rows(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    cos: mlx::mlx_array,
    sin: mlx::mlx_array,
    batch: i32,
    member: i32,
    seq: i32,
    past: i32,
    total: i64,
) -> Result<(mlx::mlx_array, mlx::mlx_array), MlxError> {
    let half = ctx.shape_of(cos)[1];
    if !present(n, 9) {
        return Ok((
            cos_sin_row(ctx, cos, past, seq, half)?,
            cos_sin_row(ctx, sin, past, seq, half)?,
        ));
    }
    let pos = ctx.resolve(&n.inputs[9])?;
    let shape = ctx.shape_of(pos);
    if shape.len() != 2 || shape[0] != batch || shape[1] < seq {
        return Err("GroupQueryAttention: position_ids must be int64 [batch,>=sequence]".into());
    }
    let positions = read_int_input(ctx, &n.inputs[9])?;
    let rows = ctx.shape_of(cos)[0].min(ctx.shape_of(sin)[0]) as i64;
    // ORT 1.31 uses format 0 on the first prompt: only the first supplied ID is an offset.
    // Later calls use the first B*S flattened IDs, even when the supplied second axis exceeds S.
    let indices: Vec<i64> = if total == seq as i64 {
        let offset = positions[0];
        if offset < 0 || offset > rows - seq as i64 {
            return Err("GroupQueryAttention: position_ids exceed the supplied cache".into());
        }
        (offset..offset + seq as i64).collect()
    } else {
        let start = member as usize * seq as usize;
        positions[start..start + seq as usize].to_vec()
    };
    if indices.iter().any(|&p| p < 0 || p >= rows) {
        return Err("GroupQueryAttention: position_ids exceed the supplied cache".into());
    }
    let indices: Vec<i32> = indices.into_iter().map(|p| p as i32).collect();
    let indices = i32_host_array(ctx, &indices);
    let cr = ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, cos, indices, 0, st) })?;
    let sr = ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, sin, indices, 0, st) })?;
    Ok((cr, sr))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gqa_batched(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    q: mlx::mlx_array,
    k: mlx::mlx_array,
    v: mlx::mlx_array,
    past_k: mlx::mlx_array,
    past_v: mlx::mlx_array,
    scale: f32,
) -> Result<(), MlxError> {
    let qs = ctx.shape_of(q);
    let ks = ctx.shape_of(k);
    let (batch, heads, seq, head) = (qs[0], qs[1], qs[2], qs[3]);
    let kv_heads = ks[1];
    let new_seq = ks[2];
    let cap = ctx.shape_of(past_k)[2];
    let kquant = if present(n, 3) {
        QuantizedCache::resolve(ctx, n, 0, false, kv_heads, head)?
    } else {
        None
    };
    let vquant = if present(n, 4) {
        QuantizedCache::resolve(ctx, n, 1, false, kv_heads, head)?
    } else {
        None
    };
    let cache_head = kquant.map_or(head, |q| q.width);
    let cache_dt = ctx.dtype_of(past_k);
    let lengths = read_int_input(ctx, &n.inputs[5])?;
    let total = read_int_input(ctx, &n.inputs[6])?;
    if lengths.len() != batch as usize
        || total.len() != 1
        || total[0] <= 0
        || total[0] > i32::MAX as i64
        || lengths
            .iter()
            .any(|&n| n < 0 || n >= total[0] || (total[0] != seq as i64 && n + 1 < seq as i64))
        || lengths.iter().max().copied() != Some(total[0] - 1)
    {
        return Err(
            "GroupQueryAttention: invalid per-batch or maximum sequence lengths".to_string(),
        );
    }
    let capacity = cap.max(total[0] as i32);
    let causal = attr_int(n, "causal", 1) != 0;
    let window = attr_int(n, "local_window_size", -1) as i32;
    let rotary = if attr_int(n, "do_rotary", 0) != 0 {
        Some((ctx.resolve(&n.inputs[7])?, ctx.resolve(&n.inputs[8])?))
    } else {
        None
    };
    let bias = if present(n, 10) {
        let bias = ctx.resolve(&n.inputs[10])?;
        let bs = ctx.shape_of(bias);
        if bs.len() != 4
            || (bs[0] != 1 && bs[0] != batch)
            || (bs[1] != 1 && bs[1] != heads)
            || bs[2] != seq
            || bs[3] != total[0] as i32
        {
            return Err(
                "GroupQueryAttention: attention_bias must broadcast to [batch,heads,sequence,total]"
                    .to_string(),
            );
        }
        Some(bias)
    } else {
        None
    };
    let mut outputs = VectorArray::new();
    let mut keys = VectorArray::new();
    let mut values = VectorArray::new();
    let mut diagnostics = VectorArray::new();
    for b in 0..batch {
        let length = lengths[b as usize] as i32 + 1;
        let query_past = (length - seq).max(0);
        let past = if new_seq == 0 { length } else { query_past };
        let new_rows = if new_seq == 0 { 0 } else { length - past };
        if past > cap || (!present(n, 3) && past != 0) {
            return Err(
                "GroupQueryAttention: sequence length exceeds available past cache".to_string(),
            );
        }
        let mut qb = slice(ctx, q, &[b, 0, 0, 0], &[b + 1, heads, seq, head])?;
        let mut kb = slice(ctx, k, &[b, 0, 0, 0], &[b + 1, kv_heads, new_seq, head])?;
        let vb = slice(ctx, v, &[b, 0, 0, 0], &[b + 1, kv_heads, new_rows, head])?;
        if let Some((cos, sin)) = rotary {
            let half = ctx.shape_of(cos)[1];
            let (cr, sr) = gqa_rotary_rows(ctx, n, cos, sin, batch, b, seq, query_past, total[0])?;
            let interleaved = attr_int(n, "rotary_interleaved", 0) != 0;
            let rotate = if present(n, 9) || new_seq == 0 {
                gqa_rope_f32
            } else {
                gqa_rope
            };
            qb = rotate(ctx, qb, cr, sr, half, interleaved)?;
            if new_seq != 0 {
                kb = rotate(ctx, kb, cr, sr, half, interleaved)?;
            }
        }
        let kb = slice(ctx, kb, &[0, 0, 0, 0], &[1, kv_heads, new_rows, head])?;
        let pk = slice(
            ctx,
            past_k,
            &[b, 0, 0, 0],
            &[b + 1, kv_heads, cap, cache_head],
        )?;
        let pv = slice(
            ctx,
            past_v,
            &[b, 0, 0, 0],
            &[b + 1, kv_heads, cap, cache_head],
        )?;
        let old_k = slice(ctx, pk, &[0, 0, 0, 0], &[1, kv_heads, past, cache_head])?;
        let old_v = slice(ctx, pv, &[0, 0, 0, 0], &[1, kv_heads, past, cache_head])?;
        let kb = if let Some(quant) = kquant {
            quant.encode(ctx, kb)?
        } else {
            kb
        };
        let vb = if let Some(quant) = vquant {
            quant.encode(ctx, vb)?
        } else {
            vb
        };
        let stored_k = concat2(ctx, old_k, kb, 2)?;
        let stored_v = concat2(ctx, old_v, vb, 2)?;
        let ak = if let Some(quant) = kquant {
            quant.decode(ctx, stored_k, head)?
        } else {
            stored_k
        };
        let av = if let Some(quant) = vquant {
            quant.decode(ctx, stored_v, head)?
        } else {
            stored_v
        };
        let dt = ctx.dtype_of(qb);
        let mut mask = if window > 0 {
            causal_window_mask(ctx, seq, length, query_past, window, dt)?
        } else if causal {
            causal_mask_topleft(ctx, seq, length, query_past, dt)?
        } else {
            ctx.zeros(&[seq, length], dt)?
        };
        let visibility = mask;
        let mut logits = if gqa_composed(n) {
            let q32 = ctx.astype(qb, mlx::mlx_dtype__MLX_FLOAT32)?;
            let k32 = ctx.astype(ak, mlx::mlx_dtype__MLX_FLOAT32)?;
            let k32 = gqa_repeat_heads(ctx, k32, kv_heads, heads / kv_heads, length, head)?;
            Some(capped_attention_logits(
                ctx,
                q32,
                k32,
                scale,
                n.floats.get("softcap").copied().unwrap_or(0.0),
            )?)
        } else {
            None
        };
        if let Some(bias) = bias {
            let bs = ctx.shape_of(bias);
            let bi = if bs[0] == 1 { 0 } else { b };
            let bias = slice(ctx, bias, &[bi, 0, 0, 0], &[bi + 1, bs[1], seq, length])?;
            if let Some(scores) = logits {
                let bias = ctx.astype(bias, mlx::mlx_dtype__MLX_FLOAT32)?;
                logits = Some(add(ctx, scores, bias)?);
            } else {
                mask = add(ctx, mask, bias)?;
            }
        }
        let out = if let Some(logits) = logits {
            let mask = ctx.astype(visibility, mlx::mlx_dtype__MLX_FLOAT32)?;
            let zero = ctx.scalar_f32(0.0);
            let visible = ctx.binary(mlx::mlx_equal, mask, zero)?;
            let neg = ctx.scalar_f32(f32::NEG_INFINITY);
            let scores = ctx.where_(visible, logits, neg)?;
            let sink = if present(n, 11) {
                Some(ctx.resolve(&n.inputs[11])?)
            } else if attr_int(n, "smooth_softmax", 0) == 1 {
                Some(ctx.zeros(&[heads], mlx::mlx_dtype__MLX_FLOAT32)?)
            } else {
                None
            };
            let probs = attention_probs_with_sink(ctx, scores, sink)?;
            let mode = attr_int(n, "qk_output", 0);
            if mode != 0 {
                let diagnostic = if mode == 1 {
                    ctx.where_(visible, logits, zero)?
                } else {
                    probs
                };
                let diagnostic = ctx.astype(diagnostic, dt)?;
                let padding = total[0] as i32 - length;
                let diagnostic = if padding > 0 {
                    let zero = ctx.zeros(&[1, heads, seq, padding], dt)?;
                    concat2(ctx, diagnostic, zero, 3)?
                } else {
                    diagnostic
                };
                diagnostics.append(diagnostic);
            }
            let v32 = ctx.astype(av, mlx::mlx_dtype__MLX_FLOAT32)?;
            let v32 = gqa_repeat_heads(ctx, v32, kv_heads, heads / kv_heads, length, head)?;
            let out = ctx.matmul(probs, v32)?;
            ctx.astype(out, dt)?
        } else {
            sdpa(ctx, qb, ak, av, scale, b"array\0", mask)?
        };
        outputs.append(out);
        let tail_len = capacity - length;
        let tail_k = if length < cap {
            slice(ctx, pk, &[0, 0, length, 0], &[1, kv_heads, cap, cache_head])?
        } else {
            quantized_cache_zeros(ctx, &[1, kv_heads, tail_len, cache_head], cache_dt)?
        };
        let tail_v = if length < cap {
            slice(ctx, pv, &[0, 0, length, 0], &[1, kv_heads, cap, cache_head])?
        } else {
            quantized_cache_zeros(ctx, &[1, kv_heads, tail_len, cache_head], cache_dt)?
        };
        let pk = if new_seq == 0 {
            pk
        } else {
            concat2(ctx, stored_k, tail_k, 2)?
        };
        let pv = if new_seq == 0 {
            pv
        } else {
            concat2(ctx, stored_v, tail_v, 2)?
        };
        // A growing ragged cache can require padding beyond its original capacity.
        let pad = capacity - ctx.shape_of(pk)[2];
        if pad > 0 {
            let zeros = quantized_cache_zeros(ctx, &[1, kv_heads, pad, cache_head], cache_dt)?;
            keys.append(concat2(ctx, pk, zeros, 2)?);
            values.append(concat2(ctx, pv, zeros, 2)?);
        } else {
            keys.append(pk);
            values.append(pv);
        }
    }
    let out =
        ctx.emit(|res, st| unsafe { mlx::mlx_concatenate_axis(res, outputs.as_raw(), 0, st) })?;
    let out = ctx.transpose(out, &[0, 2, 1, 3])?;
    let out = ctx.reshape(out, &[batch, seq, heads * head])?;
    ctx.bind(&n.outputs[0], out);
    if attr_int(n, "qk_output", 0) != 0 {
        let out = ctx.emit(|res, st| unsafe {
            mlx::mlx_concatenate_axis(res, diagnostics.as_raw(), 0, st)
        })?;
        ctx.bind(&n.outputs[3], out);
    }
    for (index, arrays) in [(1, keys), (2, values)] {
        if n.outputs.get(index).is_some_and(|o| !o.name.is_empty()) {
            let out = ctx.emit(|res, st| unsafe {
                mlx::mlx_concatenate_axis(res, arrays.as_raw(), 0, st)
            })?;
            ctx.bind(&n.outputs[index], out);
        }
    }
    Ok(())
}

/// Compiled-decode RoPE: rotate-half via a `[hd,hd]` matmul (no Slice) with FULL-width cos/sin rows
/// (`[1,1,S,hd]`, each half duplicated) fed as closure inputs. `out = x*cos + (x @ M)*sin`, matching
/// standard non-interleaved RoPE. Eligibility guarantees `rot == hd == 2*half`, so there is no
/// pass-through tail. Everything is cast to `x`'s dtype so the result dtype matches the eager path.
pub(super) fn gqa_rope_matmul(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    cos_full: mlx::mlx_array,
    sin_full: mlx::mlx_array,
    hd: i32,
    half: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let dt = ctx.dtype_of(x);
    let m = ctx.rotate_half_matrix(hd, half)?;
    let m = ctx.astype(m, dt)?;
    let cos_c = ctx.astype(cos_full, dt)?;
    let sin_c = ctx.astype(sin_full, dt)?;
    let xrot = ctx.matmul(x, m)?; // rotate_half(x)
    let xc = mul(ctx, x, cos_c)?;
    let xs = mul(ctx, xrot, sin_c)?;
    add(ctx, xc, xs)
}

/// Compiled-decode shared-buffer KV update + masked SDPA. `valid_past` is DATA (recovered from the
/// in-graph `total_sequence_length` = input[6], minus S), so the new K/V are written in place with a
/// dynamic slice-update at that offset and attention runs over the whole `cap` buffer under a
/// static-shape additive mask (buffer tail beyond `valid_past+S` masked to -inf; causal within the
/// valid prefix). Every op is statically shaped, so the shapeless compiled closure can carry it.
/// Returns `(present_k, present_v, attn)` with present at the full `[B,kv,cap,hd]` capacity.
#[allow(clippy::too_many_arguments)]
pub(super) fn gqa_shared_compiled(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    past_k: mlx::mlx_array,
    past_v: mlx::mlx_array,
    kh: mlx::mlx_array,
    vh: mlx::mlx_array,
    qh: mlx::mlx_array,
    s: i32,
    cap: i32,
    scale: f32,
) -> Result<(mlx::mlx_array, mlx::mlx_array, mlx::mlx_array), MlxError> {
    let i32t = mlx::mlx_dtype__MLX_INT32;
    // valid_past is fed as a live [1] int32 closure input (appended after the synth RoPE rows) so it
    // advances every decode step. Resolving the in-graph total_sequence_length here instead would let
    // shapeless compile freeze it at trace time (baking Shape(attention_mask) as a constant), which
    // pins the write offset + mask and corrupts generation. Fall back defensively if unavailable.
    let vp = match ctx.shared_valid_past() {
        Some(a) => a,
        None => {
            let ts = ctx.resolve(&n.inputs[6])?;
            let ts = ctx.astype(ts, i32t)?;
            let ts = ctx.reshape(ts, &[1])?;
            let s_scalar = ctx.scalar_i32(s);
            let s_scalar = ctx.reshape(s_scalar, &[1])?;
            ctx.sub(ts, s_scalar)?
        }
    }; // [1] valid_past

    // In-place write of the S new rows at axis-2 offset valid_past; present keeps the full capacity.
    let present_k = ctx.slice_update_dynamic(past_k, kh, vp, &[2])?;
    let present_v = ctx.slice_update_dynamic(past_v, vh, vp, &[2])?;

    // Additive causal mask [1,1,S,cap]: key j attends query i iff j <= valid_past + i.
    let key_pos = ctx.arange(0.0, cap as f64, 1.0, i32t)?; // [cap]
    let key_pos = ctx.reshape(key_pos, &[1, cap])?; // [1,cap]
    let q_off = ctx.arange(0.0, s as f64, 1.0, i32t)?; // [S]
    let q_pos = ctx.add(vp, q_off)?; // [S] (valid_past + i, broadcast [1]+[S])
    let q_pos = ctx.reshape(q_pos, &[s, 1])?; // [S,1]
    let allow = ctx.less_equal(key_pos, q_pos)?; // [S,cap] bool
    let dt = ctx.dtype_of(qh);
    let zero = ctx.scalar_f32(0.0);
    let zero = ctx.astype(zero, dt)?;
    let neg = ctx.scalar_f32(f32::NEG_INFINITY);
    let neg = ctx.astype(neg, dt)?;
    let mask = ctx.where_(allow, zero, neg)?; // [S,cap]
    let mask = ctx.reshape(mask, &[1, 1, s, cap])?;

    let attn = sdpa(ctx, qh, present_k, present_v, scale, b"array\0", mask)?;
    Ok((present_k, present_v, attn))
}

/// Write the S new rows `new` at axis-2 offset `valid_past` of a shared `[B,kv,cap,hd]` buffer and
/// return `(present, attend)`, where `attend` covers the valid prefix `[0, valid_past+S)`. With
/// `narrow`, present is only that prefix (copy-out restores the capacity), avoiding a whole-buffer
/// rewrite of non-donatable ORT memory each step.
pub(super) fn shared_kv_write(
    ctx: &mut TranslationContext,
    past: mlx::mlx_array,
    new: mlx::mlx_array,
    valid_past: i32,
    narrow: bool,
) -> Result<(mlx::mlx_array, mlx::mlx_array), MlxError> {
    let shape = ctx.shape_of(past);
    let (b, kv, head) = (shape[0], shape[1], shape[3]);
    let s = ctx.shape_of(new)[2];
    if narrow {
        let present = if valid_past == 0 {
            ctx.contiguous(new)?
        } else {
            let prefix = slice(ctx, past, &[0, 0, 0, 0], &[b, kv, valid_past, head])?;
            concat2(ctx, prefix, new, 2)?
        };
        return Ok((present, present));
    }
    let start = [0, 0, valid_past, 0];
    let stop = [b, kv, valid_past + s, head];
    let present = ctx.slice_update(past, new, &start, &stop)?;
    let attend = slice(ctx, present, &[0, 0, 0, 0], &stop)?;
    Ok((present, attend))
}

pub(super) fn group_query_attention_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let num_heads = attr_int(n, "num_heads", 0) as i32;
    let kv_heads = attr_int(n, "kv_num_heads", 0) as i32;
    let interleaved = attr_int(n, "rotary_interleaved", 0) != 0;
    let do_rotary = attr_int(n, "do_rotary", 0) != 0;
    let sliding = attr_int(n, "sliding_window_cache", 0) != 0;
    let local_window = attr_int(n, "local_window_size", -1) as i32;

    let packed_qkv = n.inputs[1].source == Src::Absent && n.inputs[2].source == Src::Absent;
    let (q, k, v) = if packed_qkv {
        let packed = ctx.resolve(&n.inputs[0])?; // [B,S,(num+2*kv)*hd]
        let shape = ctx.shape_of(packed);
        let (b, s, hidden) = (shape[0], shape[1], shape[2]);
        let total_heads = num_heads + 2 * kv_heads;
        if total_heads <= 0 || hidden % total_heads != 0 {
            return Err(
                "GroupQueryAttention: packed QKV hidden size is not divisible by total heads"
                    .to_string(),
            );
        }
        let head = hidden / total_heads;
        let grouped = ctx.reshape(packed, &[b, s, total_heads, head])?;
        let q_indices = ctx.arange(0.0, num_heads as f64, 1.0, mlx::mlx_dtype__MLX_INT32)?;
        let k_indices = ctx.arange(
            num_heads as f64,
            (num_heads + kv_heads) as f64,
            1.0,
            mlx::mlx_dtype__MLX_INT32,
        )?;
        let v_indices = ctx.arange(
            (num_heads + kv_heads) as f64,
            total_heads as f64,
            1.0,
            mlx::mlx_dtype__MLX_INT32,
        )?;
        let q = ctx.emit(|res, stream| unsafe {
            mlx::mlx_take_axis(res, grouped, q_indices, 2, stream)
        })?;
        let k = ctx.emit(|res, stream| unsafe {
            mlx::mlx_take_axis(res, grouped, k_indices, 2, stream)
        })?;
        let v = ctx.emit(|res, stream| unsafe {
            mlx::mlx_take_axis(res, grouped, v_indices, 2, stream)
        })?;
        (
            ctx.reshape(q, &[b, s, num_heads * head])?,
            ctx.reshape(k, &[b, s, kv_heads * head])?,
            ctx.reshape(v, &[b, s, kv_heads * head])?,
        )
    } else {
        (
            ctx.resolve(&n.inputs[0])?, // [B,S,num*hd]
            ctx.resolve(&n.inputs[1])?, // [B,S,kv*hd]
            ctx.resolve(&n.inputs[2])?, // [B,S,kv*hd]
        )
    };
    let qs = ctx.shape_of(q);
    let (b, s) = (qs[0], qs[1]);
    let lengths = ctx.resolve(&n.inputs[5])?;
    let lengths_shape = ctx.shape_of(lengths);
    let length_count = lengths_shape
        .iter()
        .try_fold(1i64, |count, &dim| count.checked_mul(i64::from(dim)));
    if lengths_shape.is_empty()
        || length_count != Some(i64::from(b))
        || lengths_shape.iter().any(|&dim| dim != 1 && dim != b)
    {
        return Err(format!(
            "GroupQueryAttention: seqlens_k shape {lengths_shape:?} must contain {b} elements \
             with dimensions equal to 1 or batch; reshape it to [{b}]"
        ));
    }
    let ks = ctx.shape_of(k);
    let vs = ctx.shape_of(v);
    let new_seq = ks[1];
    if ks != vs || ks[0] != b || (new_seq != s && (new_seq != 0 || !present(n, 3) || sliding)) {
        return Err("GroupQueryAttention: K/V must match Q sequence or be empty with paired non-sliding past".into());
    }
    let head = qs[2] / num_heads;
    let (past_k, past_v) = if present(n, 3) {
        (ctx.resolve(&n.inputs[3])?, ctx.resolve(&n.inputs[4])?)
    } else {
        let dt = ctx.dtype_of(q);
        let empty = ctx.zeros(&[b, kv_heads, 0, head], dt)?;
        (empty, empty)
    };
    // Sequence capacity of the past-KV cache (its axis-2 length). In the growing (ZeroCopyRebind)
    // contract this equals the number of valid past keys; in the fixed-capacity shared-buffer
    // contract it is the runtime-owned max length and exceeds the valid past.
    let cap = ctx.shape_of(past_k)[2];
    let kquant = if present(n, 3) {
        QuantizedCache::resolve(ctx, n, 0, false, kv_heads, head)?
    } else {
        None
    };
    let vquant = if present(n, 4) {
        QuantizedCache::resolve(ctx, n, 1, false, kv_heads, head)?
    } else {
        None
    };
    let cache_head = kquant.map_or(head, |q| q.width);

    // Recover how many past keys are actually valid and whether the runtime handed us a max-length
    // shared buffer to write in place. `total_sequence_length` (input[6], int32 scalar) counts the
    // valid keys after this step (= valid_past + S), so `valid_past = total_sequence_length[0] - S`.
    // Shared-buffer mode is exactly `cap > valid_past` (past_k is a max-length buffer). The compiled
    // decode trace cannot eval mid-graph, so it takes the mode from the once-detected plan flag
    // (`ctx.shared_kv()`) and drives the in-place write with a DATA offset instead (see below).
    let (shared_buffer, valid_past) = if sliding {
        (true, 0)
    } else if ctx.rope_dynamic() {
        // valid_past (int) is unused on the shapeless compiled DECODE path: RoPE uses the pre-sliced
        // synth rows and the KV write/mask use a data offset derived from total_sequence_length. On
        // the shape-keyed compiled PREFILL path valid_past IS static (known per shape key), so use it
        // to narrow the attention to the valid prefix below.
        if ctx.compiled_shape_keyed() {
            (ctx.shared_kv(), ctx.compiled_valid_past())
        } else {
            (ctx.shared_kv(), cap)
        }
    } else {
        let ts = ctx.resolve(&n.inputs[6])?;
        let total = ctx.read_scalar_i64(ts)?;
        if total < 0 || total > i32::MAX as i64 {
            return Err(
                "GroupQueryAttention: total_sequence_length is outside int32 range".to_string(),
            );
        }
        let total = total as i32;
        let vp = total - new_seq;
        if b == 1 && present(n, 3) {
            let lengths = read_int_input(ctx, &n.inputs[5])?;
            if lengths != [total as i64 - 1] || vp < 0 || vp > cap {
                return Err(
                    "GroupQueryAttention: inconsistent sequence lengths or cache capacity"
                        .to_string(),
                );
            }
        }
        (cap > vp, vp)
    };
    // RoPE positions for the new Q/K rows run [valid_past, valid_past+S). In growing mode this is the
    // past length exactly as before (bit-for-bit); in shared-buffer mode it must be valid_past, NOT
    // the buffer capacity.
    let past = valid_past;
    // Plan-wide guard (`Plan::narrow_shared_kv`) ensures every past/present use tolerates a
    // valid-prefix present; copy-out writes it back into the full-capacity ORT buffer.
    let narrow_kv = shared_buffer
        && !sliding
        && ctx.narrow_shared_kv()
        && n.inputs[3].source == Src::CtxInput
        && kquant.is_none()
        && vquant.is_none();

    let scale = attr_scale(n, head);

    let mut qh = split_heads(ctx, q, b, s, num_heads, head)?;
    let mut kh = split_heads(ctx, k, b, new_seq, kv_heads, head)?;
    let vh = split_heads(ctx, v, b, new_seq, kv_heads, head)?;

    if present(n, 14) {
        let q_weight = ctx.resolve(&n.inputs[14])?;
        let k_weight = ctx.resolve(&n.inputs[15])?;
        let eps = n.floats.get("qk_norm_epsilon").copied().unwrap_or(1e-6);
        qh = ctx.emit(|res, st| unsafe { mlx::mlx_fast_rms_norm(res, qh, q_weight, eps, st) })?;
        if new_seq != 0 {
            kh =
                ctx.emit(|res, st| unsafe { mlx::mlx_fast_rms_norm(res, kh, k_weight, eps, st) })?;
        }
    }

    if !sliding
        && (b != 1
            || !present(n, 3)
            || attr_int(n, "causal", 1) == 0
            || (local_window >= 0 && !(local_window > 0 && ctx.rope_dynamic()))
            || gqa_composed(n)
            || (do_rotary && present(n, 9))
            || new_seq == 0)
    {
        if narrow_kv && ctx.shapeless_compile() {
            return Err("GroupQueryAttention: the batched path needs the full K/V capacity, not the valid prefix fed to compiled decode; using eager".into());
        }
        return gqa_batched(ctx, n, qh, kh, vh, past_k, past_v, scale);
    }

    if do_rotary && !sliding {
        let cos = ctx.resolve(&n.inputs[7])?; // [max_seq, rot/2]
        let sin = ctx.resolve(&n.inputs[8])?;
        let half = ctx.shape_of(cos)[1]; // rot/2
        if ctx.rope_dynamic() {
            // Compiled-decode trace: the position offset is DATA (the cos/sin rows arrive as
            // pre-sliced closure inputs), and rotate-half is a [hd,hd] matmul so the shapeless graph
            // carries no Slice. Eligibility (checked before compiling) guarantees rot == head_dim.
            // The matmul rotate-half matrix is non-interleaved only; an interleaved model errors here
            // so the trace fails and the plan falls back to the eager path (never miscomputed).
            if interleaved {
                return Err(
                    "MLX: compiled-decode RoPE does not support rotary_interleaved (falls back to eager)"
                        .to_string(),
                );
            }
            let cos_full = ctx.rope_row_full(&n.inputs[7].name, s, half)?; // [1,1,S,2*half]
            let sin_full = ctx.rope_row_full(&n.inputs[8].name, s, half)?;
            qh = gqa_rope_matmul(ctx, qh, cos_full, sin_full, head, half)?;
            kh = gqa_rope_matmul(ctx, kh, cos_full, sin_full, head, half)?;
        } else {
            let cr = cos_sin_row(ctx, cos, past, s, half)?;
            let sr = cos_sin_row(ctx, sin, past, s, half)?;
            qh = gqa_rope(ctx, qh, cr, sr, half, interleaved)?;
            kh = gqa_rope(ctx, kh, cr, sr, half, interleaved)?;
            ctx.mark_composed(
                "GroupQueryAttention RoPE consumes the supplied cache values exactly",
            );
        }
    }

    // Append the new K/V to the cache. Three contracts:
    //   * Shared-buffer, EAGER: write the S new rows in place at [valid_past, valid_past+S) of the
    //     [B,kv,cap,hd] buffer via slice_update, emit present at the FULL cap shape (matches ORT's
    //     pre-bound shared output), and attend over the valid prefix [0, valid_past+S) so causal
    //     alignment places the S queries at their true positions [valid_past, valid_past+S).
    //   * Shared-buffer, COMPILED PREFILL (shape-keyed): valid_past + S are static for the shape key,
    //     so narrow exactly like the eager path — write the S new rows in place at
    //     [valid_past, valid_past+S), then attend over only the valid prefix [0, valid_past+S) under a
    //     causal SDPA (STATIC slices, no full-cap mask). This drops the compute-bound full-capacity
    //     attention that made prefill-compile a TTFT regression while staying byte-identical to eager.
    //   * Shared-buffer, COMPILED DECODE (shapeless): valid_past is DATA (total_sequence_length - S),
    //     so the write is a slice_update_dynamic at that offset and attention uses a static-shape
    //     additive mask over the whole cap buffer (the tail beyond valid_past+S masked to -inf).
    //     Keeping every op statically shaped lets the shapeless compiled closure express it.
    //   * Growing: concat past+new along the sequence axis (unchanged legacy behavior).
    let (present_k, present_v, attn) = if sliding {
        let seqlens = read_int_input(ctx, &n.inputs[5])?;
        let total = read_int_input(ctx, &n.inputs[6])?;
        if seqlens.len() != b as usize
            || total.len() != 1
            || total[0] <= 0
            || seqlens
                .iter()
                .any(|&v| v < 0 || v >= total[0] || v + 1 < s as i64)
            || seqlens.iter().max().copied() != Some(total[0] - 1)
        {
            return Err("GroupQueryAttention: invalid sliding sequence lengths".to_string());
        }
        let bias = if present(n, 10) {
            let bias = ctx.resolve(&n.inputs[10])?;
            let shape = ctx.shape_of(bias);
            if shape.len() != 4
                || (shape[0] != 1 && shape[0] != b)
                || (shape[1] != 1 && shape[1] != num_heads)
                || shape[2] != s
                || shape[3] as i64 != total[0]
            {
                return Err("GroupQueryAttention: sliding attention_bias requires absolute total_sequence_length columns".into());
            }
            Some(bias)
        } else {
            None
        };
        if local_window <= 0 || cap < local_window {
            return Err(
                "GroupQueryAttention: sliding cache requires 0 < local_window_size <= capacity"
                    .to_string(),
            );
        }
        let gap = cap - local_window + 1;
        let cache_end = |length: i64| -> i32 {
            if length <= cap as i64 {
                length as i32
            } else {
                let overflow = length - cap as i64;
                let reclaimed = gap as i64 * ((overflow + gap as i64 - 1) / gap as i64);
                (length - reclaimed) as i32
            }
        };
        let mut geometry = Vec::with_capacity(b as usize);
        let mut use_staging = false;
        for &seqlen in &seqlens {
            let p = (seqlen + 1 - s as i64).max(0);
            let before = cache_end(p);
            let after = cache_end(p + s as i64);
            let kept = after - s;
            let required = p.min((local_window - 1) as i64) as i32;
            use_staging |= kept < required;
            geometry.push((p as i32, before, after, before - kept));
        }

        let rope_data = if do_rotary {
            let cos = ctx.resolve(&n.inputs[7])?;
            let sin = ctx.resolve(&n.inputs[8])?;
            let half = ctx.shape_of(cos)[1];
            Some((cos, sin, half))
        } else {
            None
        };

        let mut present_keys = VectorArray::new();
        let mut present_values = VectorArray::new();
        let mut attn_batches = VectorArray::new();
        for batch_index in 0..b {
            let (absolute_past, end_before, end_after, seed_offset) =
                geometry[batch_index as usize];
            let mut qb = slice(
                ctx,
                qh,
                &[batch_index, 0, 0, 0],
                &[batch_index + 1, num_heads, s, head],
            )?;
            let mut kb = slice(
                ctx,
                kh,
                &[batch_index, 0, 0, 0],
                &[batch_index + 1, kv_heads, s, head],
            )?;
            let vb = slice(
                ctx,
                vh,
                &[batch_index, 0, 0, 0],
                &[batch_index + 1, kv_heads, s, head],
            )?;
            if let Some((cos, sin, half)) = rope_data {
                let (cr, sr) =
                    gqa_rotary_rows(ctx, n, cos, sin, b, batch_index, s, absolute_past, total[0])?;
                let rotate = if present(n, 9) || bias.is_some() {
                    gqa_rope_f32
                } else {
                    gqa_rope
                };
                qb = rotate(ctx, qb, cr, sr, half, interleaved)?;
                kb = rotate(ctx, kb, cr, sr, half, interleaved)?;
            }

            let past_kb = slice(
                ctx,
                past_k,
                &[batch_index, 0, 0, 0],
                &[batch_index + 1, kv_heads, cap, cache_head],
            )?;
            let past_vb = slice(
                ctx,
                past_v,
                &[batch_index, 0, 0, 0],
                &[batch_index + 1, kv_heads, cap, cache_head],
            )?;
            let seed_start = if use_staging { 0 } else { seed_offset };
            let seed_k = slice(
                ctx,
                past_kb,
                &[0, 0, seed_start, 0],
                &[1, kv_heads, end_before, cache_head],
            )?;
            let seed_v = slice(
                ctx,
                past_vb,
                &[0, 0, seed_start, 0],
                &[1, kv_heads, end_before, cache_head],
            )?;
            let kb = if let Some(quant) = kquant {
                quant.encode(ctx, kb)?
            } else {
                kb
            };
            let vb = if let Some(quant) = vquant {
                quant.encode(ctx, vb)?
            } else {
                vb
            };
            let stored_k = concat2(ctx, seed_k, kb, 2)?;
            let stored_v = concat2(ctx, seed_v, vb, 2)?;
            let work_k = if let Some(quant) = kquant {
                quant.decode(ctx, stored_k, head)?
            } else {
                stored_k
            };
            let work_v = if let Some(quant) = vquant {
                quant.decode(ctx, stored_v, head)?
            } else {
                stored_v
            };
            let seed_rows = end_before - seed_start;
            let k_len = seed_rows + s;
            let mask =
                causal_window_mask(ctx, s, k_len, seed_rows, local_window, ctx.dtype_of(qb))?;
            let mask = ctx.reshape(mask, &[1, 1, s, k_len])?;
            let bias = if let Some(bias) = bias {
                let shape = ctx.shape_of(bias);
                let bi = if shape[0] == 1 { 0 } else { batch_index };
                let origin = absolute_past - end_before + seed_start;
                Some(slice(
                    ctx,
                    bias,
                    &[bi, 0, 0, origin],
                    &[bi + 1, shape[1], s, origin + k_len],
                )?)
            } else {
                None
            };
            let ab = if gqa_composed(n) || bias.is_some() {
                let sink = if present(n, 11) {
                    Some(ctx.resolve(&n.inputs[11])?)
                } else if attr_int(n, "smooth_softmax", 0) == 1 {
                    Some(ctx.zeros(&[num_heads], mlx::mlx_dtype__MLX_FLOAT32)?)
                } else {
                    None
                };
                let dt = ctx.dtype_of(qb);
                let qb = ctx.astype(qb, mlx::mlx_dtype__MLX_FLOAT32)?;
                let k32 = ctx.astype(work_k, mlx::mlx_dtype__MLX_FLOAT32)?;
                let v32 = ctx.astype(work_v, mlx::mlx_dtype__MLX_FLOAT32)?;
                let k32 = gqa_repeat_heads(ctx, k32, kv_heads, num_heads / kv_heads, k_len, head)?;
                let v32 = gqa_repeat_heads(ctx, v32, kv_heads, num_heads / kv_heads, k_len, head)?;
                let mask = ctx.astype(mask, mlx::mlx_dtype__MLX_FLOAT32)?;
                let mut scores = capped_attention_logits(
                    ctx,
                    qb,
                    k32,
                    scale,
                    n.floats.get("softcap").copied().unwrap_or(0.0),
                )?;
                if let Some(bias) = bias {
                    let bias = ctx.astype(bias, mlx::mlx_dtype__MLX_FLOAT32)?;
                    scores = ctx.add(scores, bias)?;
                }
                let zero = ctx.scalar_f32(0.0);
                let visible = ctx.binary(mlx::mlx_equal, mask, zero)?;
                let neg = ctx.scalar_f32(f32::NEG_INFINITY);
                let scores = ctx.where_(visible, scores, neg)?;
                let probs = attention_probs_with_sink(ctx, scores, sink)?;
                let out = ctx.matmul(probs, v32)?;
                ctx.astype(out, dt)?
            } else {
                sdpa(ctx, qb, work_k, work_v, scale, b"array\0", mask)?
            };

            let write_start = if use_staging { seed_offset } else { 0 };
            let write_k = slice(
                ctx,
                stored_k,
                &[0, 0, write_start, 0],
                &[1, kv_heads, k_len, cache_head],
            )?;
            let write_v = slice(
                ctx,
                stored_v,
                &[0, 0, write_start, 0],
                &[1, kv_heads, k_len, cache_head],
            )?;
            let (pk, pv) = if end_after < cap {
                let kdt = ctx.dtype_of(past_kb);
                let vdt = ctx.dtype_of(past_vb);
                let tail_k =
                    quantized_cache_zeros(ctx, &[1, kv_heads, cap - end_after, cache_head], kdt)?;
                let tail_v =
                    quantized_cache_zeros(ctx, &[1, kv_heads, cap - end_after, cache_head], vdt)?;
                (
                    concat2(ctx, write_k, tail_k, 2)?,
                    concat2(ctx, write_v, tail_v, 2)?,
                )
            } else {
                (write_k, write_v)
            };
            present_keys.append(pk);
            present_values.append(pv);
            attn_batches.append(ab);
        }
        let pk = ctx.emit(|res, st| unsafe {
            mlx::mlx_concatenate_axis(res, present_keys.as_raw(), 0, st)
        })?;
        let pv = ctx.emit(|res, st| unsafe {
            mlx::mlx_concatenate_axis(res, present_values.as_raw(), 0, st)
        })?;
        let a = ctx.emit(|res, st| unsafe {
            mlx::mlx_concatenate_axis(res, attn_batches.as_raw(), 0, st)
        })?;
        (pk, pv, a)
    } else if shared_buffer && ctx.rope_dynamic() && narrow_kv && ctx.shapeless_compile() {
        // Compiled decode: the closure receives past K/V already narrowed to the valid prefix
        // (see `compiled::kv_prefix_input`), so the shapeless trace appends like a growing cache.
        // The single query attends every key, so no mask is needed; a causal mask would bake the
        // trace-time key length into MLX's composed SDPA fallback and mask new keys on replay.
        // Present holds only the new rows (copy-out writes them after the aliased past), so the
        // appended prefix stays a per-layer transient rather than a live closure output.
        if s != 1 {
            return Err(format!(
                "GroupQueryAttention: compiled valid-prefix decode expects one query token, got {s}; using eager"
            ));
        }
        let attn = if decode_attention_eligible(ctx, qh, past_k, past_v, kh, vh)? {
            decode_attention(ctx, qh, past_k, past_v, kh, vh, scale)?
        } else {
            let ak = concat2(ctx, past_k, kh, 2)?;
            let av = concat2(ctx, past_v, vh, 2)?;
            sdpa(ctx, qh, ak, av, scale, b"\0", empty_array())?
        };
        // Copy-out reads present as dense rows after earlier outputs were written, so it must
        // neither alias borrowed input storage nor keep a broadcast layout. MLX `Copy` and
        // `Contiguous` may share the source buffer; an exact multiply by one cannot donate a
        // borrowed input, and `contiguous` then densifies a broadcast result.
        let one = ctx.scalar_f32(1.0);
        let one = ctx.astype(one, ctx.dtype_of(kh))?;
        let owned = |ctx: &mut TranslationContext, a| {
            let a = ctx.emit(|res, st| unsafe { mlx::mlx_multiply(res, a, one, st) })?;
            ctx.emit(|res, st| unsafe { mlx::mlx_contiguous(res, a, false, st) })
        };
        let kh = owned(ctx, kh)?;
        let vh = owned(ctx, vh)?;
        (kh, vh, attn)
    } else if shared_buffer && ctx.rope_dynamic() && ctx.compiled_shape_keyed() {
        let (pk, ak) = shared_kv_write(ctx, past_k, kh, valid_past, narrow_kv)?;
        let (pv, av) = shared_kv_write(ctx, past_v, vh, valid_past, narrow_kv)?;
        let attn = sdpa(ctx, qh, ak, av, scale, b"causal\0", empty_array())?;
        (pk, pv, attn)
    } else if shared_buffer && ctx.rope_dynamic() {
        gqa_shared_compiled(ctx, n, past_k, past_v, kh, vh, qh, s, cap, scale)?
    } else if shared_buffer {
        let (pk, ak) = shared_kv_write(ctx, past_k, kh, valid_past, narrow_kv)?;
        let (pv, av) = shared_kv_write(ctx, past_v, vh, valid_past, narrow_kv)?;
        let vp1 = valid_past + s;
        let attn = gqa_eager_sdpa(ctx, n, qh, ak, av, scale, s, valid_past, vp1)?;
        (pk, pv, attn)
    } else {
        let pk = concat2(ctx, past_k, kh, 2)?;
        let pv = concat2(ctx, past_v, vh, 2)?;
        let attn = gqa_eager_sdpa(ctx, n, qh, pk, pv, scale, s, valid_past, valid_past + s)?;
        (pk, pv, attn)
    };

    // [B,H,S,hd] -> [B,S,H*hd].
    let t = ctx.transpose(attn, &[0, 2, 1, 3])?;
    let out = ctx.reshape(t, &[b, s, num_heads * head])?;
    // Prefill feeds this tensor into multiple large projections. Materialize the head-major
    // transpose once so each downstream quantized GEMM does not independently traverse the
    // strided SDPA view.
    let out = if ctx.shape_keyed_compile() {
        ctx.contiguous(out)?
    } else {
        out
    };

    ctx.bind(&n.outputs[0], out);
    if n.outputs.len() >= 2 {
        ctx.bind(&n.outputs[1], present_k);
    }
    if n.outputs.len() >= 3 {
        ctx.bind(&n.outputs[2], present_v);
    }
    // Shared-buffer `present` aliases `past` in ORT memory, so copy-out only needs the S new rows
    // written this step at axis-2 offset `valid_past`. Register the delta so the boundary copy-out
    // is O(new-tokens) instead of O(capacity). (No-op for the growing path, which never sets
    // `shared_buffer`, keeping its full copy-out bit-for-bit unchanged.)
    if shared_buffer && !sliding {
        let full_len = if narrow_kv { i64::from(cap) } else { 0 };
        if n.outputs.len() >= 2 {
            ctx.record_kv_present(
                &n.outputs[1].name,
                valid_past as i64,
                s as i64,
                n.inputs[3].ctx_index,
                full_len,
            );
        }
        if n.outputs.len() >= 3 {
            ctx.record_kv_present(
                &n.outputs[2].name,
                valid_past as i64,
                s as i64,
                n.inputs[4].ctx_index,
                full_len,
            );
        }
    }
    Ok(())
}
