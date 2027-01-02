//! Attention op handlers: the scaled-dot-product-attention family mapping onto the MLX fast SDPA
//! primitive. Faithful port of the C++ `ops/attention.cc` + `ops/attention_ext.cc`:
//!
//!   * GroupQueryAttention (com.microsoft) — separate Q/K/V, in-op RoPE + KV-cache append + causal
//!     SDPA, softcap/sinks and optional before/after-softmax diagnostics. Decode-critical.
//!   * Attention (ai.onnx opset 23-28) — MHA / GQA / MQA, 3D (B,S,H*hd) or 4D (B,H,S,hd),
//!     optional attn_mask, nonpad lengths, causal/window masks, logit soft-cap, QK outputs, and
//!     in-op past/present KV concat.
//!   * Attention (com.microsoft) — fused QKV projection followed by MHA.
//!   * MultiHeadAttention (com.microsoft)  — separate Q/K/V with optional projection bias,
//!     unidirectional (causal), custom scale.
//!   * RotaryEmbedding (ai.onnx opset 23 & com.microsoft) — standalone RoPE (rotate-half or
//!     interleaved, partial rotation), consuming exact supplied cos/sin cache values.
//!
//! Every op honors the resolved input dtype (fp32/fp16/bf16). GQA head broadcast (q_num_heads a
//! multiple of kv_num_heads) is handled inside MLX SDPA, so K/V are passed with their own head count.
//! Compiled decoder RoPE receives exact cache rows as data; ragged/local/bidirectional GQA and
//! PagedAttention read live sequence geometry on the eager path.

use std::os::raw::{c_char, c_void};

use super::kv_cache::{self, QuantizedCache};
use crate::engine::{MlxError, NodeDesc, Src, TranslationContext};
use crate::mlx::{Array, VectorArray};
use crate::registry::{
    ClaimResult, CompileShapeSafety, NodeView, OpRegistration, OpRegistry, is_mlx_float,
};
use crate::sys::mlx;
use crate::sys::ort;
use crate::{deny, require};

// ---- small local MLX helpers -------------------------------------------------------------------

#[inline]
fn empty_array() -> mlx::mlx_array {
    mlx::mlx_array_ {
        ctx: std::ptr::null_mut(),
    }
}

fn mul(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_multiply, a, b)
}
fn add(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_add, a, b)
}
fn sub(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_subtract, a, b)
}

fn quantized_cache_zeros(
    ctx: &mut TranslationContext,
    shape: &[i32],
    dtype: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    let zero = ctx.zeros(shape, dtype)?;
    if dtype == mlx::mlx_dtype__MLX_UINT8 {
        let bias = ctx.scalar_i32(0x88);
        let bias = ctx.astype(bias, dtype)?;
        ctx.add(zero, bias)
    } else {
        Ok(zero)
    }
}

fn capped_attention_logits(
    ctx: &mut TranslationContext,
    q: mlx::mlx_array,
    k: mlx::mlx_array,
    scale: f32,
    softcap: f32,
) -> Result<mlx::mlx_array, MlxError> {
    let kt = ctx.transpose(k, &[0, 1, 3, 2])?;
    let scores = ctx.matmul(q, kt)?;
    let scale = ctx.scalar_f32(scale);
    let scores = ctx.mul(scores, scale)?;
    if softcap <= 0.0 {
        return Ok(scores);
    }
    let cap = ctx.scalar_f32(softcap);
    let scores = ctx.binary(mlx::mlx_divide, scores, cap)?;
    let scores = ctx.unary(mlx::mlx_tanh, scores)?;
    ctx.mul(scores, cap)
}

/// A sink contributes only to the denominator, never to the returned key probabilities.
fn attention_probs_with_sink(
    ctx: &mut TranslationContext,
    scores: mlx::mlx_array,
    sink: Option<mlx::mlx_array>,
) -> Result<mlx::mlx_array, MlxError> {
    let Some(sink) = sink else {
        return ctx.softmax_axis(scores, 3);
    };
    let shape = ctx.shape_of(scores);
    let sink = ctx.astype(sink, ctx.dtype_of(scores))?;
    let sink = ctx.reshape(sink, &[1, shape[1], 1, 1])?;
    let target = [shape[0], shape[1], shape[2], 1];
    let sink = ctx.emit(|res, st| unsafe {
        mlx::mlx_broadcast_to(res, sink, target.as_ptr(), target.len(), st)
    })?;
    let logits = concat2(ctx, scores, sink, 3)?;
    let probs = ctx.softmax_axis(logits, 3)?;
    slice(ctx, probs, &[0, 0, 0, 0], &shape)
}

fn gqa_composed(n: &NodeDesc) -> bool {
    attr_int(n, "kv_cache_bit_width", 0) != 0
        || n.floats.get("softcap").copied().unwrap_or(0.0) > 0.0
        || attr_int(n, "qk_output", 0) != 0
        || attr_int(n, "smooth_softmax", 0) == 1
        || present(n, 11)
}

/// A non-sliding GQA whose batch-1 shared-buffer path attends with a plain causal SDPA, so it may
/// read and rebuild only the valid K/V prefix (see `Plan::narrow_shared_kv`).
pub(crate) fn gqa_kv_prefix_supported(n: &NodeDesc) -> bool {
    attr_int(n, "causal", 1) != 0
        && attr_int(n, "local_window_size", -1) != 0
        && !gqa_composed(n)
        && !(attr_int(n, "do_rotary", 0) != 0 && present(n, 9))
        && !present(n, 10)
}

/// A row-major slice [start, stop) with unit stride over all axes.
fn slice(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    start: &[i32],
    stop: &[i32],
) -> Result<mlx::mlx_array, MlxError> {
    let stride = vec![1i32; start.len()];
    ctx.emit(|res, s| unsafe {
        mlx::mlx_slice(
            res,
            a,
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            stride.as_ptr(),
            stride.len(),
            s,
        )
    })
}

fn take_1d_range(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    start: i32,
    stop: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let idx = ctx.arange(start as f64, stop as f64, 1.0, mlx::mlx_dtype__MLX_INT32)?;
    ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, a, idx, 0, s) })
}

/// Concatenate two arrays along `axis`.
fn concat2(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
    axis: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let mut vec = VectorArray::new();
    vec.append(a);
    vec.append(b);
    ctx.emit(|res, s| unsafe { mlx::mlx_concatenate_axis(res, vec.as_raw(), axis, s) })
}

/// Padding short heads enables MLX's tiled full-attention kernel. Keep small score
/// matrices on the existing path: the extra padding allocations outweigh their savings.
fn pad_short_sdpa_head(q: &[i32], k: &[i32], v: &[i32]) -> bool {
    if q.len() != 4
        || k.len() != 4
        || v.len() != 4
        || !(32..64).contains(&q[3])
        || k[3] != q[3]
        || v[3] != q[3]
        || q.iter().chain(k).chain(v).any(|&d| d <= 0)
    {
        return false;
    }
    // At least 16M score elements (64 MiB in FP32); use checked arithmetic for shapes.
    [q[0], q[1], q[2], k[2]]
        .into_iter()
        .try_fold(1u64, |size, dim| size.checked_mul(dim as u64))
        .is_some_and(|elements| elements >= 16 * 1024 * 1024)
}

fn pad_head(ctx: &mut TranslationContext, x: mlx::mlx_array) -> Result<mlx::mlx_array, MlxError> {
    let width = ctx.shape_of(x)[3];
    let zero = ctx.scalar_f32(0.0);
    let zero = ctx.astype(zero, ctx.dtype_of(x))?;
    ctx.emit(|out, stream| unsafe {
        mlx::mlx_pad(
            out,
            x,
            [3].as_ptr(),
            1,
            [0].as_ptr(),
            1,
            [64 - width].as_ptr(),
            1,
            zero,
            c"constant".as_ptr(),
            stream,
        )
    })
}

/// Run MLX fast SDPA. `mask_mode` is a NUL-terminated byte string ("", "causal", or "array");
/// `mask` is used only for "array".
fn sdpa(
    ctx: &mut TranslationContext,
    q: mlx::mlx_array,
    k: mlx::mlx_array,
    v: mlx::mlx_array,
    scale: f32,
    mask_mode: &[u8],
    mask: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let mask = if mask_mode == b"array\0" && ctx.shapeless_compile() {
        // MLX SDPA otherwise inserts a one-input Broadcast whose target captures the first KV
        // length. Materialize the full [B,H,Q,K] mask through a two-input broadcast so shapeless
        // decode can infer the changed K extent from live inputs on every call.
        let q_zeros = ctx.zeros_like(q)?;
        let head_template =
            ctx.emit(|res, s| unsafe { mlx::mlx_sum_axis(res, q_zeros, 3, true, s) })?;
        if ctx.dtype_of(mask) == mlx::mlx_dtype__MLX_BOOL {
            let head_template = ctx.astype(head_template, mlx::mlx_dtype__MLX_BOOL)?;
            ctx.binary(mlx::mlx_logical_or, mask, head_template)?
        } else {
            ctx.add(mask, head_template)?
        }
    } else {
        mask
    };
    let original_shape = ctx.shape_of(q);
    // Pad and Slice do not infer live output shapes in shapeless compilation.
    let padded = !ctx.shapeless_compile()
        && pad_short_sdpa_head(&original_shape, &ctx.shape_of(k), &ctx.shape_of(v));
    let (q, k, v) = if padded {
        (pad_head(ctx, q)?, pad_head(ctx, k)?, pad_head(ctx, v)?)
    } else {
        (q, k, v)
    };
    let mode = mask_mode.as_ptr() as *const c_char;
    ctx.mark_fast("mlx_fast_scaled_dot_product_attention");
    let output = ctx.emit(|res, s| unsafe {
        mlx::mlx_fast_scaled_dot_product_attention(
            res,
            q,
            k,
            v,
            scale,
            -1,
            mode,
            mask,
            empty_array(),
            false,
            s,
        )
    })?;
    if padded {
        slice(ctx, output, &[0, 0, 0, 0], &original_shape)
    } else {
        Ok(output)
    }
}

/// Whether single-query attention over `past ++ new row` can run as the fused kernel in
/// shapeless.rs instead of concatenating the whole past prefix every token.
fn decode_attention_eligible(
    ctx: &TranslationContext,
    q: mlx::mlx_array,
    past_k: mlx::mlx_array,
    past_v: mlx::mlx_array,
    k: mlx::mlx_array,
    v: mlx::mlx_array,
) -> Result<bool, MlxError> {
    let (qs, ks) = (ctx.shape_of(q), ctx.shape_of(past_k));
    let dtype = ctx.dtype_of(q);
    let (head, groups) = (qs[3], qs[1] / ks[1].max(1));
    Ok(qs[2] == 1
        && ks[1] > 0
        && qs[1] % ks[1] == 0
        && head % 32 == 0
        && head <= 256
        && groups * head <= 2048
        && matches!(
            dtype,
            mlx::mlx_dtype__MLX_FLOAT16
                | mlx::mlx_dtype__MLX_BFLOAT16
                | mlx::mlx_dtype__MLX_FLOAT32
        )
        && [past_k, past_v, k, v]
            .iter()
            .all(|&a| ctx.dtype_of(a) == dtype)
        && !std::env::var_os("ONNXRUNTIME_EP_MLX_NO_DECODE_ATTENTION")
            .is_some_and(|value| value != "0" && !value.is_empty())
        && crate::mlx::metal::is_gpu(ctx)?)
}

fn decode_attention(
    ctx: &mut TranslationContext,
    q: mlx::mlx_array,
    past_k: mlx::mlx_array,
    past_v: mlx::mlx_array,
    k: mlx::mlx_array,
    v: mlx::mlx_array,
    scale: f32,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.mark_fast("onnxruntime_mlx_decode_attention");
    super::shapeless::attention(ctx,[q,past_k,past_v,k,v],scale)
        .map_err(|e|format!("GroupQueryAttention: fused decode attention failed ({e}); set ONNXRUNTIME_EP_MLX_NO_DECODE_ATTENTION=1 to concatenate K/V and use MLX SDPA instead"))
}

/// Dispatch SDPA over the (mutually exclusive) causal / array-mask / no-mask cases.
// The dispatch needs all kernel inputs to preserve the separate mask cases.
#[allow(clippy::too_many_arguments)]
fn sdpa_dispatch(
    ctx: &mut TranslationContext,
    q: mlx::mlx_array,
    k: mlx::mlx_array,
    v: mlx::mlx_array,
    scale: f32,
    causal: bool,
    mask: Option<mlx::mlx_array>,
    compute_dtype: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    if causal {
        return sdpa(ctx, q, k, v, scale, b"causal\0", empty_array());
    }
    if let Some(mut m) = mask {
        // Bool masks stay bool (True = attend); float additive masks cast to the compute dtype.
        if ctx.dtype_of(m) != mlx::mlx_dtype__MLX_BOOL {
            m = ctx.astype(m, compute_dtype)?;
        }
        return sdpa(ctx, q, k, v, scale, b"array\0", m);
    }
    sdpa(ctx, q, k, v, scale, b"\0", empty_array())
}

/// Build an ONNX-semantics causal additive mask `[q_len, k_len]` for SDPA.
///
/// ONNX `Attention` `is_causal` masks query `i` against key `j` iff `j > past_seq + i`
/// (`onnx/reference/ops/op_attention.py::_apply_causal`), i.e. an upper-left alignment where the
/// first `past_seq` keys are always visible and the causal triangle starts at the new-key region.
/// MLX's built-in `"causal"` mode instead uses a lower-right alignment (`j <= i + (k_len - q_len)`),
/// which only matches ONNX when `past_seq == k_len - q_len`. For the non-square no-past case
/// (`k_len > q_len`, `past_seq == 0`) the two disagree, so we build the additive mask explicitly.
fn causal_mask_topleft(
    ctx: &mut TranslationContext,
    q_len: i32,
    k_len: i32,
    past_seq: i32,
    dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    let i32t = mlx::mlx_dtype__MLX_INT32;
    let key_pos = ctx.arange(0.0, k_len as f64, 1.0, i32t)?; // [k_len]
    let key_pos = ctx.reshape(key_pos, &[1, k_len])?; // [1,k_len]
    let q_pos = ctx.arange(past_seq as f64, (past_seq + q_len) as f64, 1.0, i32t)?; // [q_len]
    let q_pos = ctx.reshape(q_pos, &[q_len, 1])?; // [q_len,1]
    let allow = ctx.less_equal(key_pos, q_pos)?; // [q_len,k_len] bool
    let zero = ctx.scalar_f32(0.0);
    let zero = ctx.astype(zero, dt)?;
    let neg = ctx.scalar_f32(f32::NEG_INFINITY);
    let neg = ctx.astype(neg, dt)?;
    ctx.where_(allow, zero, neg)
}

fn causal_window_mask(
    ctx: &mut TranslationContext,
    q_len: i32,
    k_len: i32,
    past_seq: i32,
    window: i32,
    dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    let i32t = mlx::mlx_dtype__MLX_INT32;
    let key_pos = ctx.arange(0.0, k_len as f64, 1.0, i32t)?;
    let key_pos = ctx.reshape(key_pos, &[1, k_len])?;
    let q_pos = ctx.arange(past_seq as f64, (past_seq + q_len) as f64, 1.0, i32t)?;
    let q_pos = ctx.reshape(q_pos, &[q_len, 1])?;
    let upper = ctx.less_equal(key_pos, q_pos)?;
    let lower_pos = ctx.arange(
        (past_seq - window + 1) as f64,
        (past_seq + q_len - window + 1) as f64,
        1.0,
        i32t,
    )?;
    // Right-padded GQA query rows use the last live key as their window endpoint.
    let last_lower = ctx.scalar_i32(k_len - window);
    let lower_pos = ctx.binary(mlx::mlx_minimum, lower_pos, last_lower)?;
    let lower_pos = ctx.reshape(lower_pos, &[q_len, 1])?;
    let lower = ctx.less_equal(lower_pos, key_pos)?;
    let allow = ctx.binary(mlx::mlx_logical_and, upper, lower)?;
    let zero = ctx.scalar_f32(0.0);
    let zero = ctx.astype(zero, dt)?;
    let neg = ctx.scalar_f32(f32::NEG_INFINITY);
    let neg = ctx.astype(neg, dt)?;
    ctx.where_(allow, zero, neg)
}

/// GQA eager SDPA over the attended keys `[0, k_len)`, with the queries at positions
/// `[valid_past, valid_past+S)`. Without an `attention_bias` this is plain causal SDPA (bit-for-bit
/// the legacy behavior). With the 11-input Gemma3n `attention_bias` (input 10, `[B,1,S,total]`
/// additive mask encoding the causal + sliding-window mask), we fold it into an array mask:
/// `mask = causal_topleft[q_len,k_len] + attention_bias[..,:k_len]`. Adding the causal triangle is
/// idempotent where the bias already masks (−inf + finite = −inf) and supplies causality where it
/// doesn't; the sliding window is carried entirely by the bias.
#[allow(clippy::too_many_arguments)]
fn gqa_eager_sdpa(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    qh: mlx::mlx_array,
    ak: mlx::mlx_array,
    av: mlx::mlx_array,
    scale: f32,
    q_len: i32,
    valid_past: i32,
    k_len: i32,
) -> Result<mlx::mlx_array, MlxError> {
    if present(n, 10) {
        let dt = ctx.dtype_of(qh);
        let bias = ctx.resolve(&n.inputs[10])?; // [B,1,S,total]
        let bs = ctx.shape_of(bias);
        let bias = slice(ctx, bias, &[0, 0, 0, 0], &[bs[0], bs[1], q_len, k_len])?;
        let causal = causal_mask_topleft(ctx, q_len, k_len, valid_past, dt)?; // [q_len,k_len]
        let mask = add(ctx, causal, bias)?; // -> [B,1,S,k_len]
        return sdpa(ctx, qh, ak, av, scale, b"array\0", mask);
    }
    sdpa(ctx, qh, ak, av, scale, b"causal\0", empty_array())
}

/// [B,S,H*hd] -> [B,H,S,hd] (head-major split then transpose).
fn split_heads(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    b: i32,
    s: i32,
    h: i32,
    hd: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let r = ctx.reshape(x, &[b, s, h, hd])?;
    ctx.transpose(r, &[0, 2, 1, 3])
}

fn present(n: &NodeDesc, i: usize) -> bool {
    i < n.inputs.len() && n.inputs[i].source != Src::Absent
}

fn attr_int(n: &NodeDesc, name: &str, default: i64) -> i64 {
    n.ints.get(name).copied().unwrap_or(default)
}

fn attr_scale(n: &NodeDesc, hd: i32) -> f32 {
    match n.floats.get("scale") {
        Some(&s) if s != 0.0 => s,
        _ => 1.0 / (hd as f32).sqrt(),
    }
}

mod grouped;
use grouped::*;

mod masking;
use masking::*;

// ---- Attention (ai.onnx) -----------------------------------------------------------------------

fn attention_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let q_in = ctx.resolve(&n.inputs[0])?;
    let k_in = ctx.resolve(&n.inputs[1])?;
    let v_in = ctx.resolve(&n.inputs[2])?;
    let dt = ctx.dtype_of(q_in);

    let qs = ctx.shape_of(q_in);
    let is3d = qs.len() == 3;
    let b = qs[0];

    let (qh, kvh, s, hd_q, hd_v, qh4, kh4, vh4) = if is3d {
        let qh = attr_int(n, "q_num_heads", 0) as i32;
        let kvh = attr_int(n, "kv_num_heads", 0) as i32;
        let s = qs[1];
        let ks = ctx.shape_of(k_in);
        let vs = ctx.shape_of(v_in);
        let hd_q = qs[2] / qh;
        let hd_k = ks[2] / kvh;
        let hd_v = vs[2] / kvh;
        let qh4 = split_heads(ctx, q_in, b, s, qh, hd_q)?;
        let kh4 = split_heads(ctx, k_in, b, ks[1], kvh, hd_k)?;
        let vh4 = split_heads(ctx, v_in, b, vs[1], kvh, hd_v)?;
        (qh, kvh, s, hd_q, hd_v, qh4, kh4, vh4)
    } else {
        let qh = qs[1];
        let kvh = ctx.shape_of(k_in)[1];
        let s = qs[2];
        let hd_q = qs[3];
        let hd_v = ctx.shape_of(v_in)[3];
        (qh, kvh, s, hd_q, hd_v, q_in, k_in, v_in)
    };

    let has_past = present(n, 4) && present(n, 5);
    let (present_k, present_v) = if has_past {
        let pk = ctx.resolve(&n.inputs[4])?;
        let pv = ctx.resolve(&n.inputs[5])?;
        (concat2(ctx, pk, kh4, 2)?, concat2(ctx, pv, vh4, 2)?)
    } else {
        (kh4, vh4)
    };

    let mask = if present(n, 3) {
        Some(ctx.resolve(&n.inputs[3])?)
    } else {
        None
    };

    let k_len = ctx.shape_of(present_k)[2];
    let past_len = k_len - ctx.shape_of(kh4)[2];
    let attn = attention_qk_output_op(
        ctx, n, qh4, present_k, present_v, b, qh, kvh, s, k_len, hd_q, hd_v, past_len, dt, mask,
    )?;

    if is3d {
        // [B,qh,S,hd_v] -> [B,S,qh*hd_v].
        let t = ctx.transpose(attn, &[0, 2, 1, 3])?;
        let out = ctx.reshape(t, &[b, s, qh * hd_v])?;
        ctx.bind(&n.outputs[0], out);
    } else {
        ctx.bind(&n.outputs[0], attn); // already [B,qh,S,hd_v]
    }
    if n.outputs.len() >= 2 && !n.outputs[1].name.is_empty() {
        ctx.bind(&n.outputs[1], present_k);
    }
    if n.outputs.len() >= 3 && !n.outputs[2].name.is_empty() {
        ctx.bind(&n.outputs[2], present_v);
    }
    Ok(())
}

// ---- MultiHeadAttention (com.microsoft) --------------------------------------------------------

fn ms_attention_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let h = attr_int(n, "num_heads", 0) as i32;
    let x = ctx.resolve(&n.inputs[0])?;
    let w = ctx.resolve(&n.inputs[1])?;
    let bias = ctx.resolve(&n.inputs[2])?;
    let xs = ctx.shape_of(x);
    let (b, s, d) = (xs[0], xs[1], xs[2]);

    let qkv = ctx.matmul(x, w)?;
    let qkv = add(ctx, qkv, bias)?;
    let q = slice(ctx, qkv, &[0, 0, 0], &[b, s, d])?;
    let k = slice(ctx, qkv, &[0, 0, d], &[b, s, 2 * d])?;
    let v = slice(ctx, qkv, &[0, 0, 2 * d], &[b, s, 3 * d])?;
    let hd = d / h;
    let q4 = split_heads(ctx, q, b, s, h, hd)?;
    let k4 = split_heads(ctx, k, b, s, h, hd)?;
    let v4 = split_heads(ctx, v, b, s, h, hd)?;
    let scale = attr_scale(n, hd);
    let attn = sdpa_dispatch(ctx, q4, k4, v4, scale, false, None, ctx.dtype_of(q4))?;
    let t = ctx.transpose(attn, &[0, 2, 1, 3])?;
    let out = ctx.reshape(t, &[b, s, d])?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

fn multihead_attention_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let h = attr_int(n, "num_heads", 0) as i32;
    let mut q_in = ctx.resolve(&n.inputs[0])?;
    let mut k_in = ctx.resolve(&n.inputs[1])?;
    let mut v_in = ctx.resolve(&n.inputs[2])?;

    let qs = ctx.shape_of(q_in);
    let ks = ctx.shape_of(k_in);
    let vs = ctx.shape_of(v_in);
    let (b, s, dq) = (qs[0], qs[1], qs[2]);
    let (lk, dk, hd_k) = if ks.len() == 3 {
        (ks[1], ks[2], ks[2] / h)
    } else {
        (ks[2], ks[1] * ks[3], ks[3])
    };
    let (lv, dv, hd_v) = if vs.len() == 3 {
        (vs[1], vs[2], vs[2] / h)
    } else {
        (vs[2], vs[1] * vs[3], vs[3])
    };
    let hd_q = dq / h;

    if present(n, 3) {
        let bias = ctx.resolve(&n.inputs[3])?; // 1D [Dq+Dk+Dv]
        // `mlx_compile(..., shapeless=true)` cannot infer Slice output shapes, even for a constant
        // 1-D bias. Take with a fixed-size index array preserves the same result and is traceable.
        let qb = take_1d_range(ctx, bias, 0, dq)?;
        let qb = ctx.reshape(qb, &[1, 1, dq])?;
        q_in = add(ctx, q_in, qb)?;
        if ks.len() == 3 {
            let kb = take_1d_range(ctx, bias, dq, dq + dk)?;
            let kb = ctx.reshape(kb, &[1, 1, dk])?;
            k_in = add(ctx, k_in, kb)?;
            let vb = take_1d_range(ctx, bias, dq + dk, dq + dk + dv)?;
            let vb = ctx.reshape(vb, &[1, 1, dv])?;
            v_in = add(ctx, v_in, vb)?;
        }
    }

    let qh4 = split_heads(ctx, q_in, b, s, h, hd_q)?;
    let kh4 = if ks.len() == 3 {
        split_heads(ctx, k_in, b, lk, h, hd_k)?
    } else {
        k_in
    };
    let vh4 = if vs.len() == 3 {
        split_heads(ctx, v_in, b, lv, h, hd_v)?
    } else {
        v_in
    };

    let has_past = present(n, 6) && present(n, 7);
    let (present_k, present_v) = if has_past {
        let pk = ctx.resolve(&n.inputs[6])?;
        let pv = ctx.resolve(&n.inputs[7])?;
        (concat2(ctx, pk, kh4, 2)?, concat2(ctx, pv, vh4, 2)?)
    } else {
        (kh4, vh4)
    };

    let scale = attr_scale(n, hd_q);
    let causal = attr_int(n, "unidirectional", 0) != 0;
    let dt = ctx.dtype_of(qh4);

    let emit_qk = n.outputs.len() > 3 && !n.outputs[3].name.is_empty();
    let attn = if emit_qk {
        let kt = ctx.transpose(present_k, &[0, 1, 3, 2])?;
        let scores = ctx.matmul(qh4, kt)?;
        let scale_v = ctx.scalar_f32(scale);
        let scale_v = ctx.astype(scale_v, dt)?;
        let scores = mul(ctx, scores, scale_v)?;
        if emit_qk {
            ctx.bind(&n.outputs[3], scores);
        }
        let probs = ctx.softmax_axis(scores, 3)?;
        ctx.matmul(probs, present_v)?
    } else {
        sdpa_dispatch(ctx, qh4, present_k, present_v, scale, causal, None, dt)?
    };

    // [B,H,S,hd_v] -> [B,S,H*hd_v].
    let t = ctx.transpose(attn, &[0, 2, 1, 3])?;
    let out = ctx.reshape(t, &[b, s, h * hd_v])?;
    ctx.bind(&n.outputs[0], out);
    if n.outputs.len() > 1 && !n.outputs[1].name.is_empty() {
        ctx.bind(&n.outputs[1], present_k);
    }
    if n.outputs.len() > 2 && !n.outputs[2].name.is_empty() {
        ctx.bind(&n.outputs[2], present_v);
    }
    Ok(())
}

// ---- PackedMultiHeadAttention (com.microsoft) --------------------------------------------------

fn packed_multihead_attention_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let num_heads = attr_int(n, "num_heads", 0) as i32;
    let q = ctx.resolve(&n.inputs[0])?;
    let k = ctx.resolve(&n.inputs[1])?;
    let v = ctx.resolve(&n.inputs[2])?;
    let qs = ctx.shape_of(q);
    let vs = ctx.shape_of(v);
    let token_count = qs[0];
    let hidden = qs[1];
    let v_hidden = vs[1];
    let head = hidden / num_heads;
    let v_head = v_hidden / num_heads;
    let scale = attr_scale(n, head);
    let out_dt = ctx.dtype_of(q);

    // The packed rows are already in output order. token_offset describes their positions in the
    // padded source tensor, but no restore-padding step is part of this op's output contract.
    let cumulative = read_int_input(ctx, &n.inputs[5])?;
    if cumulative.len() < 2 || cumulative[0] != 0 {
        return Err(
            "PackedMultiHeadAttention: cumulative_sequence_length must start at zero".to_string(),
        );
    }
    if cumulative.last().copied() != Some(token_count as i64) {
        return Err(
            "PackedMultiHeadAttention: cumulative_sequence_length must end at token_count"
                .to_string(),
        );
    }

    let mut outputs = Vec::with_capacity(cumulative.len() - 1);
    for pair in cumulative.windows(2) {
        let start = pair[0] as i32;
        let end = pair[1] as i32;
        let seq = end - start;
        if seq <= 0 {
            continue;
        }
        let qb = slice(ctx, q, &[start, 0], &[end, hidden])?;
        let kb = slice(ctx, k, &[start, 0], &[end, hidden])?;
        let vb = slice(ctx, v, &[start, 0], &[end, v_hidden])?;
        let qb = ctx.reshape(qb, &[1, seq, hidden])?;
        let kb = ctx.reshape(kb, &[1, seq, hidden])?;
        let vb = ctx.reshape(vb, &[1, seq, v_hidden])?;
        let qh = split_heads(ctx, qb, 1, seq, num_heads, head)?;
        let kh = split_heads(ctx, kb, 1, seq, num_heads, head)?;
        let vh = split_heads(ctx, vb, 1, seq, num_heads, v_head)?;
        let out = sdpa_dispatch(ctx, qh, kh, vh, scale, false, None, out_dt)?;
        let out = ctx.transpose(out, &[0, 2, 1, 3])?;
        outputs.push(ctx.reshape(out, &[seq, v_hidden])?);
    }

    let output = match outputs.len() {
        0 => slice(ctx, v, &[0, 0], &[0, v_hidden])?,
        1 => outputs[0],
        _ => {
            let mut arrays = VectorArray::new();
            for output in &outputs {
                arrays.append(*output);
            }
            ctx.emit(|res, stream| unsafe {
                mlx::mlx_concatenate_axis(res, arrays.as_raw(), 0, stream)
            })?
        }
    };
    ctx.bind(&n.outputs[0], output);
    Ok(())
}

// ---- RotaryEmbedding (ai.onnx opset 23 / com.microsoft) ----------------------------------------

/// Apply RoPE over the first rot (= 2*half) head dims of x4 [B,N,S,hd]; cos4/sin4 are [Bc,1,S,half]
/// (Bc == B for per-position gather, 1 for the offset/absent forms) and broadcast over the head axis.
fn rope_apply(
    ctx: &mut TranslationContext,
    x4: mlx::mlx_array,
    cos4: mlx::mlx_array,
    sin4: mlx::mlx_array,
    half: i32,
    interleaved: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let xs = ctx.shape_of(x4); // [B,N,S,hd]
    let (b, nh, s, hd) = (xs[0], xs[1], xs[2], xs[3]);
    let rot = 2 * half;
    if ctx.rope_dynamic() && !interleaved && rot == hd {
        let cos_full = concat2(ctx, cos4, cos4, 3)?;
        let sin_full = concat2(ctx, sin4, sin4, 3)?;
        return gqa_rope_matmul(ctx, x4, cos_full, sin_full, hd, half);
    }
    if ctx.shapeless_compile() {
        return Err(format!(
            "RotaryEmbedding: shapeless replay supports only full-head non-interleaved rotation \
             (head size {hd}, rotary dim {rot}, interleaved {interleaved}); use eager execution"
        ));
    }
    let rotated = if !interleaved {
        let x1 = slice(ctx, x4, &[0, 0, 0, 0], &[b, nh, s, half])?;
        let x2 = slice(ctx, x4, &[0, 0, 0, half], &[b, nh, s, rot])?;
        let x1c = mul(ctx, x1, cos4)?;
        let x2s = mul(ctx, x2, sin4)?;
        let o1 = sub(ctx, x1c, x2s)?;
        let x1s = mul(ctx, x1, sin4)?;
        let x2c = mul(ctx, x2, cos4)?;
        let o2 = add(ctx, x1s, x2c)?;
        concat2(ctx, o1, o2, 3)?
    } else {
        let bc = ctx.shape_of(cos4)[0];
        let sl = slice(ctx, x4, &[0, 0, 0, 0], &[b, nh, s, rot])?;
        let xr = ctx.reshape(sl, &[b, nh, s, half, 2])?;
        let xe = slice(ctx, xr, &[0, 0, 0, 0, 0], &[b, nh, s, half, 1])?; // even lanes (x1)
        let xo = slice(ctx, xr, &[0, 0, 0, 0, 1], &[b, nh, s, half, 2])?; // odd lanes (x2)
        let c = ctx.reshape(cos4, &[bc, 1, s, half, 1])?;
        let sn = ctx.reshape(sin4, &[bc, 1, s, half, 1])?;
        let xec = mul(ctx, xe, c)?;
        let xosn = mul(ctx, xo, sn)?;
        let oe = sub(ctx, xec, xosn)?; // real -> even lanes
        let xesn = mul(ctx, xe, sn)?;
        let xoc = mul(ctx, xo, c)?;
        let oo = add(ctx, xesn, xoc)?; // imag -> odd lanes
        let cat = concat2(ctx, oe, oo, 4)?;
        ctx.reshape(cat, &[b, nh, s, rot])?
    };
    if rot == hd {
        return Ok(rotated);
    }
    let tail = slice(ctx, x4, &[0, 0, 0, rot], &[b, nh, s, hd])?;
    concat2(ctx, rotated, tail, 3)
}

/// Build a [Bc,1,S,half] cos/sin tensor (broadcastable over heads) from a cos/sin cache. pos_rank < 0
/// = absent position_ids (cache is already [B,S,half]); pos_rank == 2 = per-position gather
/// (position_ids [B,S], Bc == B); otherwise the offset form (position_ids [1], positions offset+[0,S),
/// Bc == 1).
fn gather_cache(
    ctx: &mut TranslationContext,
    cache: mlx::mlx_array,
    pos: Option<mlx::mlx_array>,
    pos_rank: i32,
    s: i32,
) -> Result<mlx::mlx_array, MlxError> {
    if pos_rank < 0 {
        let cs = ctx.shape_of(cache); // [B,S,half]
        return ctx.reshape(cache, &[cs[0], 1, cs[1], cs[2]]);
    }
    let half = ctx.shape_of(cache)[1]; // cache: [max_seq, half]
    let pos = pos.expect("position_ids present when pos_rank >= 0");
    let (idx, bc) = if pos_rank == 2 {
        let idx = ctx.astype(pos, mlx::mlx_dtype__MLX_INT32)?; // [B,S]
        let bc = ctx.shape_of(pos)[0];
        (idx, bc)
    } else {
        let off = ctx.astype(pos, mlx::mlx_dtype__MLX_INT32)?; // [1]
        let ar = ctx.emit(|res, st| unsafe {
            mlx::mlx_arange(res, 0.0, s as f64, 1.0, mlx::mlx_dtype__MLX_INT32, st)
        })?; // [S]
        let idx = add(ctx, off, ar)?; // [S] = offset + [0,S)
        (idx, 1)
    };
    let g = ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, cache, idx, 0, st) })?; // [B,S,half] or [S,half]
    ctx.reshape(g, &[bc, 1, s, half])
}

fn rotary_position_slots(n: &NodeDesc) -> Option<(usize, usize)> {
    match (n.domain.as_str(), n.op_type.as_str()) {
        ("com.microsoft", "RotaryEmbedding" | "MRotaryEmbedding") => Some((1, 2)),
        ("" | "ai.onnx", "RotaryEmbedding") => Some((3, 1)),
        _ => None,
    }
}

pub(crate) fn needs_rotary_position_validation(n: &NodeDesc) -> bool {
    rotary_position_slots(n).is_some_and(|(pi, _)| present(n, pi))
        || n.subgraphs
            .iter()
            .any(|g| g.nodes.iter().any(needs_rotary_position_validation))
}

fn validate_rotary_positions(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let Some((pi, ci)) = rotary_position_slots(n) else {
        return Ok(());
    };
    if !present(n, pi) {
        return Ok(());
    }
    let cache = ctx.resolve(&n.inputs[ci])?;
    let rows = ctx.shape_of(cache)[0] as i64;
    let pos = ctx.resolve(&n.inputs[pi])?;
    let offset = ctx.ndim(pos) == 1;
    let span = if offset {
        let x = ctx.resolve(&n.inputs[0])?;
        let shape = ctx.shape_of(x);
        shape[if shape.len() == 4 { 2 } else { 1 }] as i64
    } else {
        1
    };
    let boundary_source = (n.inputs[pi].source == Src::Intermediate)
        .then(|| ctx.reshaped_boundary_input(&n.inputs[pi].name).cloned())
        .flatten();
    let source = boundary_source.as_ref().unwrap_or(&n.inputs[pi]);
    if source.source == Src::CtxInput && ctx.rotary_bounds_validated(source.ctx_index, rows, span) {
        return Ok(());
    }
    let values = read_int_input(ctx, source)?;
    if values.iter().any(|&value| value < 0 || value > rows - span) {
        return Err("RotaryEmbedding: position_ids exceed the supplied cache".to_string());
    }
    if source.source == Src::CtxInput {
        ctx.mark_rotary_bounds_validated(source.ctx_index, rows, span);
    }
    Ok(())
}

/// Boundary positions are checked before every compiled apply, not only on the first trace.
/// In-plan positions are accepted only as a value-preserving reshape of a live boundary input,
/// whose values are then checked against the cache: the live RoPE input's sequence rows for a
/// rank-1 offset, one row per gathered position otherwise.
pub(crate) fn validate_compiled_rotary_positions(
    ctx: &mut TranslationContext,
    nodes: &[NodeDesc],
    plan_nodes: &[NodeDesc],
) -> Result<bool, MlxError> {
    for n in nodes {
        if n.subgraphs
            .iter()
            .any(|g| g.nodes.iter().any(needs_rotary_position_validation))
        {
            return Ok(false);
        }
        let Some((pi, ci)) = rotary_position_slots(n) else {
            continue;
        };
        if !present(n, pi) {
            continue;
        }
        if n.inputs[ci].source == Src::Intermediate {
            return Ok(false);
        }
        if n.inputs[pi].source == Src::Intermediate {
            let producer = matches!(n.op_type.as_str(), "RotaryEmbedding" | "MRotaryEmbedding")
                .then(|| {
                    plan_nodes
                        .iter()
                        .find(|p| p.outputs.iter().any(|o| o.name == n.inputs[pi].name))
                })
                .flatten();
            let source =
                producer.and_then(|_| reshaped_boundary_input(plan_nodes, &n.inputs[pi].name));
            let (Some(producer), Some(source)) = (producer, source) else {
                return Ok(false);
            };
            // MRotaryEmbedding always requires rank-3 [3, batch, seq] gathered positions (span=1).
            // For RotaryEmbedding, rank-1 positions are one offset covering the live sequence rows;
            // higher ranks gather one row per position.
            let span = if n.op_type == "MRotaryEmbedding" {
                1
            } else {
                match reshaped_rank(ctx, producer, source)? {
                    Some(rank) if rank >= 2 => 1,
                    Some(1) if n.inputs[0].source == Src::CtxInput => {
                        let x = ctx.resolve(&n.inputs[0])?;
                        let shape = ctx.shape_of(x);
                        i64::from(shape[if shape.len() == 4 { 2 } else { 1 }])
                    }
                    _ => return Ok(false),
                }
            };
            let cache = ctx.resolve(&n.inputs[ci])?;
            let rows = ctx.shape_of(cache)[0] as i64;
            if source.source == Src::CtxInput
                && ctx.rotary_bounds_validated(source.ctx_index, rows, span)
            {
                continue;
            }
            let values = read_int_input(ctx, source)?;
            if values.iter().any(|&value| value < 0 || value > rows - span) {
                return Err("RotaryEmbedding: position_ids exceed the supplied cache".to_string());
            }
            if source.source == Src::CtxInput {
                ctx.mark_rotary_bounds_validated(source.ctx_index, rows, span);
            }
            continue;
        }
        let pos = ctx.resolve(&n.inputs[pi])?;
        if ctx.ndim(pos) == 1 && n.inputs[0].source == Src::Intermediate {
            return Ok(false);
        }
        validate_rotary_positions(ctx, n)?;
    }
    Ok(true)
}

/// Live rank of a value-preserving reshape of `source`, when its target rank is fixed.
fn reshaped_rank(
    ctx: &mut TranslationContext,
    producer: &NodeDesc,
    source: &crate::engine::TensorRef,
) -> Result<Option<usize>, MlxError> {
    let resolved = ctx.resolve(source)?;
    let shape = ctx.shape_of(resolved);
    let constant = |i: usize| {
        producer
            .inputs
            .get(i)
            .filter(|r| r.is_constant_initializer())
    };
    let axes = |ctx: &mut TranslationContext| -> Result<Option<usize>, MlxError> {
        Ok(match (producer.int_arrays.get("axes"), constant(1)) {
            (Some(axes), _) => Some(axes.len()),
            (None, Some(axes)) => Some(read_int_input(ctx, axes)?.len()),
            (None, None) => None,
        })
    };
    Ok(match producer.op_type.as_str() {
        "Identity" => Some(shape.len()),
        "Flatten" => Some(2),
        "Reshape" => match constant(1) {
            Some(target) => Some(read_int_input(ctx, target)?.len()),
            None => None,
        },
        "Unsqueeze" => axes(ctx)?.map(|count| shape.len() + count),
        "Squeeze" => match axes(ctx)? {
            Some(count) => Some(shape.len().saturating_sub(count)),
            // Only omitted axes squeeze every unit dimension; unreadable explicit axes are unknown.
            None if !producer.int_arrays.contains_key("axes") && !present(producer, 1) => {
                Some(shape.iter().filter(|&&d| d != 1).count())
            }
            None => None,
        },
        _ => None,
    })
}

pub(crate) fn reshaped_boundary_input<'a>(
    nodes: &'a [NodeDesc],
    name: &str,
) -> Option<&'a crate::engine::TensorRef> {
    let producer = nodes
        .iter()
        .find(|p| p.outputs.iter().any(|o| o.name == name))?;
    (matches!(producer.domain.as_str(), "" | "ai.onnx")
        && matches!(
            producer.op_type.as_str(),
            "Reshape" | "Squeeze" | "Unsqueeze" | "Flatten" | "Identity"
        ))
    .then(|| producer.inputs.first())
    .flatten()
    .filter(|input| input.source == Src::CtxInput)
}

/// Full-head, non-interleaved RoPE over a position-gathered cache traces without MLX Slice.
fn rotary_embedding_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    let ms = node.domain() == "com.microsoft";
    let (pi, ci) = if ms { (1, 2) } else { (3, 1) };
    let half = node
        .input_info(ci)
        .filter(|cache| cache.shape.len() == 2)
        .and_then(|cache| cache.shape.last().copied())
        .filter(|&half| half > 0);
    let head = node.input_info(0).and_then(|x| match x.shape.as_slice() {
        [_, _, _, head] => Some(*head),
        [_, _, hidden] => match node.int_attr("num_heads", 0) {
            0 => half
                .map(|half| 2 * half)
                .filter(|&head| *hidden > 0 && hidden % head == 0),
            heads if heads > 0 && *hidden > 0 && hidden % heads == 0 => Some(hidden / heads),
            _ => None,
        },
        _ => None,
    });
    let rotary_dim = node.int_attr("rotary_embedding_dim", 0);
    if node.int_attr("interleaved", 0) == 0
        && node.input_present(pi)
        && half.is_some_and(|half| {
            head == Some(2 * half) && (rotary_dim == 0 || rotary_dim == 2 * half)
        })
    {
        CompileShapeSafety::Shapeless
    } else {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_SLICE_SHAPE_REASON,
        }
    }
}

fn rotary_embedding_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    if !ctx.shape_keyed_compile() && !ctx.shapeless_compile() {
        validate_rotary_positions(ctx, n)?;
    }
    let ms = n.domain == "com.microsoft";
    let ci = if ms { 2 } else { 1 };
    let si = if ms { 3 } else { 2 };
    let pi = if ms { 1 } else { 3 };
    let interleaved = attr_int(n, "interleaved", 0) != 0;

    let x = ctx.resolve(&n.inputs[0])?;
    let xs = ctx.shape_of(x);
    let rank = xs.len();

    let cos_cache = ctx.resolve(&n.inputs[ci])?;
    let sin_cache = ctx.resolve(&n.inputs[si])?;

    let (b, nh, s, hd, x4) = if rank == 4 {
        (xs[0], xs[1], xs[2], xs[3], x)
    } else {
        let b = xs[0];
        let s = xs[1];
        let nh_attr = attr_int(n, "num_heads", 0) as i32;
        // num_heads=0 (Gemma3n form): infer the head size from the cos cache. With
        // rotary_embedding_dim=0 (full-head rotary) head_size = 2 * cos_cache_last_dim, so
        // num_heads = hidden / head_size.
        let hd = if nh_attr > 0 {
            xs[2] / nh_attr
        } else {
            let cos_shape = ctx.shape_of(cos_cache);
            2 * cos_shape[cos_shape.len() - 1]
        };
        let nh = xs[2] / hd;
        let r = ctx.reshape(x, &[b, s, nh, hd])?;
        let x4 = ctx.transpose(r, &[0, 2, 1, 3])?; // [B,N,S,hd]
        (b, nh, s, hd, x4)
    };

    let has_pos = present(n, pi);
    let pos_rank = if has_pos {
        let p = ctx.resolve(&n.inputs[pi])?;
        ctx.ndim(p) as i32
    } else {
        -1
    };
    let pos = if has_pos {
        Some(ctx.resolve(&n.inputs[pi])?)
    } else {
        None
    };
    let cos4 = gather_cache(ctx, cos_cache, pos, pos_rank, s)?;
    let sin4 = gather_cache(ctx, sin_cache, pos, pos_rank, s)?;
    let half = ctx.shape_of(cos4)[3];
    let out4 = rope_apply(ctx, x4, cos4, sin4, half, interleaved)?;
    ctx.mark_composed("RotaryEmbedding gathers the supplied cache values exactly");

    if rank == 4 {
        ctx.bind(&n.outputs[0], out4); // already [B,N,S,hd]
    } else {
        let t = ctx.transpose(out4, &[0, 2, 1, 3])?;
        let out = ctx.reshape(t, &[b, s, nh * hd])?;
        ctx.bind(&n.outputs[0], out);
    }
    Ok(())
}

fn mrotary_embedding_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    if !ctx.shape_keyed_compile() && !ctx.shapeless_compile() {
        validate_rotary_positions(ctx, n)?;
    }
    let x = ctx.resolve(&n.inputs[0])?;
    let pos = ctx.resolve(&n.inputs[1])?;
    let cos_cache = ctx.resolve(&n.inputs[2])?;
    let sin_cache = ctx.resolve(&n.inputs[3])?;
    let xs = ctx.shape_of(x);
    let rank = xs.len();
    let sequence_axis = if rank == 4 { 2 } else { 1 };
    if ctx.shape_of(pos) != [3, xs[0], xs[sequence_axis]] {
        return Err(
            "MRotaryEmbedding: position_ids must have shape [3,batch,sequence] matching input"
                .into(),
        );
    }
    let (b, nh, s, hd, x4) = if rank == 4 {
        (xs[0], xs[1], xs[2], xs[3], x)
    } else {
        let nh = attr_int(n, "num_heads", 0) as i32;
        let hd = xs[2] / nh;
        let reshaped = ctx.reshape(x, &[xs[0], xs[1], nh, hd])?;
        (
            xs[0],
            nh,
            xs[1],
            hd,
            ctx.transpose(reshaped, &[0, 2, 1, 3])?,
        )
    };
    let half = ctx.shape_of(cos_cache)[1];
    let sections = n
        .int_arrays
        .get("mrope_section")
        .ok_or("MRotaryEmbedding: mrope_section is required")?;
    let layout = attr_int(n, "mrope_layout", 0);

    let mut assignment = vec![0usize; half as usize];
    if layout == 0 {
        let mut col = 0usize;
        for (stream, &width) in sections.iter().enumerate() {
            for _ in 0..width {
                assignment[col] = stream;
                col += 1;
            }
        }
    } else {
        for (stream, &width) in sections.iter().enumerate().take(3).skip(1) {
            let stop = width * 3;
            let mut col = stream as i64;
            while col < stop && col < half as i64 {
                assignment[col as usize] = stream;
                col += 3;
            }
        }
    }

    let linear_gather = ctx.shape_of(cos_cache)[0].checked_mul(half).is_some();
    let (cos_rows, sin_rows) = if linear_gather {
        let key = format!("{}#mrope_columns", n.outputs[0].name);
        let columns = match ctx.cache_get(&key) {
            Some(array) => array,
            None => {
                let values: Vec<i32> = (0..half).collect();
                ctx.build_cached(key, crate::resources::Class::Session, |_| {
                    Ok(Array::from_data(
                        values.as_ptr().cast(),
                        &[half],
                        mlx::mlx_dtype__MLX_INT32,
                    ))
                })?
            }
        };
        let key = format!("{}#mrope_streams", n.outputs[0].name);
        let streams = match ctx.cache_get(&key) {
            Some(array) => array,
            None => {
                let values: Vec<i32> = assignment.iter().map(|&stream| stream as i32).collect();
                ctx.build_cached(key, crate::resources::Class::Session, |_| {
                    Ok(Array::from_data(
                        values.as_ptr().cast(),
                        &[half],
                        mlx::mlx_dtype__MLX_INT32,
                    ))
                })?
            }
        };
        let pos = ctx.astype(pos, mlx::mlx_dtype__MLX_INT32)?;
        let selected =
            ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, pos, streams, 0, st) })?;
        let selected = ctx.transpose(selected, &[1, 2, 0])?;
        let width = ctx.scalar_i32(half);
        // Each column reads its assigned position stream, not a complete cache row.
        let indices = ctx.mul(selected, width)?;
        let indices = ctx.add(indices, columns)?;
        let cos_flat = ctx.reshape(cos_cache, &[-1])?;
        let sin_flat = ctx.reshape(sin_cache, &[-1])?;
        let cos =
            ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, cos_flat, indices, 0, st) })?;
        let sin =
            ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, sin_flat, indices, 0, st) })?;
        ctx.mark_fast("mrope_column_gather");
        (cos, sin)
    } else {
        let mut cos_streams = Vec::with_capacity(3);
        let mut sin_streams = Vec::with_capacity(3);
        for stream in 0..3 {
            let ids = slice(ctx, pos, &[stream, 0, 0], &[stream + 1, b, s])?;
            let ids = ctx.squeeze(ids, 0)?;
            let ids = ctx.astype(ids, mlx::mlx_dtype__MLX_INT32)?;
            cos_streams.push(
                ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, cos_cache, ids, 0, st) })?,
            );
            sin_streams.push(
                ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, sin_cache, ids, 0, st) })?,
            );
        }
        let combine = |ctx: &mut TranslationContext,
                       streams: &[mlx::mlx_array]|
         -> Result<mlx::mlx_array, MlxError> {
            let mut out = slice(ctx, streams[assignment[0]], &[0, 0, 0], &[b, s, 1])?;
            for col in 1..half {
                let selected = slice(
                    ctx,
                    streams[assignment[col as usize]],
                    &[0, 0, col],
                    &[b, s, col + 1],
                )?;
                out = concat2(ctx, out, selected, 2)?;
            }
            Ok(out)
        };
        (combine(ctx, &cos_streams)?, combine(ctx, &sin_streams)?)
    };
    let scaled = |ctx: &mut TranslationContext, mut out: mlx::mlx_array| {
        let scale = n.floats.get("scale").copied().unwrap_or(1.0);
        if scale != 1.0 {
            let dtype = ctx.dtype_of(out);
            out = ctx.astype(out, mlx::mlx_dtype__MLX_FLOAT32)?;
            let scalar = ctx.scalar_f32(scale);
            out = ctx.mul(out, scalar)?;
            out = ctx.astype(out, dtype)?;
        }
        ctx.reshape(out, &[b, 1, s, half])
    };
    let cos4 = scaled(ctx, cos_rows)?;
    let sin4 = scaled(ctx, sin_rows)?;
    let interleaved = attr_int(n, "interleaved", 0) != 0;
    let out4 = rope_apply(ctx, x4, cos4, sin4, half, interleaved)?;
    if rank == 4 {
        ctx.bind(&n.outputs[0], out4);
    } else {
        let out = ctx.transpose(out4, &[0, 2, 1, 3])?;
        let out = ctx.reshape(out, &[b, s, nh * hd])?;
        ctx.bind(&n.outputs[0], out);
    }
    Ok(())
}

// ---- claim predicates --------------------------------------------------------------------------

fn dtype_of(node: &NodeView, i: usize) -> Option<ort::ONNXTensorElementDataType> {
    node.input_info(i).map(|s| s.dtype)
}

fn is_int32(t: ort::ONNXTensorElementDataType) -> bool {
    t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
}

fn gqa_seqlens_shape_compatible(shape: &[i64], batch: i64) -> bool {
    if shape.is_empty() {
        return false;
    }
    let mut non_singleton = shape.iter().copied().filter(|&dim| dim != 1);
    match (non_singleton.next(), non_singleton.next()) {
        (None, _) => batch < 0 || batch == 1,
        (Some(dim), None) => dim < 0 || batch < 0 || dim == batch,
        _ => false,
    }
}

/// GroupQueryAttention (com.microsoft): separate-QKV decode/prefill layout. Three accepted layouts:
///   * 7-input (q, k, v, past_k, past_v, seqlens_k, total_seq) — external/no RoPE decoder.
///   * 9-input (q, k, v, past_k, past_v, seqlens_k, total_seq, cos, sin) — in-op RoPE decoder.
///   * 11-input (…, seqlens_k, total_seq, cos, sin, position_ids, attention_bias) — optional custom
///     rotary IDs and additive bias. IDs are ignored when rotary is external (`do_rotary=0`).
///     All floating inputs/outputs share one dtype; seqlens_k / total_sequence_length are int32.
fn group_query_attention_claim(node: &NodeView) -> ClaimResult {
    require!(
        (1..=4).contains(&node.num_outputs()),
        "requires 1 to 4 outputs"
    );
    require!(
        node.output_present(1) == node.output_present(2),
        "present_key and present_value must both be provided or both omitted"
    );
    let sliding = node.int_attr("sliding_window_cache", 0) != 0;
    require!(
        matches!(node.int_attr("causal", 1), 0 | 1),
        "causal must be 0 or 1"
    );
    let window = node.int_attr("local_window_size", -1);
    require!(
        window == -1 || window > 0,
        "local_window_size must be -1 or positive"
    );
    require!(
        node.int_attr("causal", 1) != 0 || window == -1,
        "bidirectional GroupQueryAttention requires local_window_size=-1"
    );
    require!(
        node.input_present(3) == node.input_present(4),
        "past_key and past_value must be provided together"
    );
    let out_type = match node.output_info(0) {
        Some(o) if is_mlx_float(o.dtype) => o.dtype,
        Some(o) => deny!(
            "output must have an MLX float dtype, got {}",
            crate::registry::ort_dtype_name(o.dtype)
        ),
        None => deny!("output lacks tensor type/shape info"),
    };
    let ninputs = node.num_inputs();
    require!(
        (7..=16).contains(&ninputs),
        "expects 7 required inputs plus optional rotary/bias/QK-norm inputs, got {}",
        ninputs
    );
    // External-rotary exports may omit cos/sin even when later position/bias inputs are present.
    let has_bias = node.input_present(10);
    let do_rotary = node.int_attr("do_rotary", 0) != 0;
    require!(
        ninputs != 7 || !do_rotary,
        "7-input GroupQueryAttention requires do_rotary=0 because cos/sin caches are absent"
    );
    if sliding {
        require!(
            node.int_attr("local_window_size", -1) > 0,
            "sliding_window_cache=1 requires local_window_size > 0"
        );
        require!(
            node.output_present(1) && node.output_present(2),
            "sliding_window_cache requires present key/value outputs"
        );
        let window = node.int_attr("local_window_size", -1);
        require!(
            node.input_info(3)
                .is_some_and(|v| v.shape.len() == 4 && v.shape[2] >= window),
            "sliding-window key cache capacity must be at least local_window_size"
        );
        require!(
            node.input_info(4)
                .is_some_and(|v| v.shape.len() == 4 && v.shape[2] >= window),
            "sliding-window value cache capacity must be at least local_window_size"
        );
    }
    let packed_qkv = node.input_present(0) && !node.input_present(1) && !node.input_present(2);
    require!(
        packed_qkv || (node.input_present(0) && node.input_present(1) && node.input_present(2)),
        "Q/K/V must be either all separate or packed in input 0 with inputs 1 and 2 absent"
    );
    // All used floating inputs share the output dtype; unused external-rotary caches are ignored.
    let mut float_idx = if packed_qkv {
        vec![0usize]
    } else {
        vec![0usize, 1, 2]
    };
    let quantized = node
        .input_info(3)
        .is_some_and(|v| kv_cache::integer_cache(v.dtype));
    if node.input_present(3) && !quantized {
        float_idx.extend([3, 4]);
    }
    if do_rotary {
        float_idx.extend([7, 8]);
    }
    if has_bias {
        float_idx.push(10);
    }
    if node.input_present(14) {
        float_idx.extend([14, 15]);
    }
    for idx in float_idx {
        let dtype = match dtype_of(node, idx) {
            Some(dtype) => dtype,
            None => deny!("input {} lacks tensor type/shape info", idx),
        };
        require!(
            dtype == out_type,
            "input {} must have output dtype {}, got {}",
            idx,
            crate::registry::ort_dtype_name(out_type),
            crate::registry::ort_dtype_name(dtype)
        );
    }
    for idx in 1..node.num_outputs().min(3) {
        if !node.output_present(idx) {
            continue;
        }
        let dtype = match node.output_info(idx) {
            Some(o) => o.dtype,
            None => deny!("output {} lacks tensor type/shape info", idx),
        };
        require!(
            dtype == node.input_info(idx + 2).map_or(out_type, |v| v.dtype),
            "output {} must retain its cache dtype (activation dtype {}), got {}",
            idx,
            crate::registry::ort_dtype_name(out_type),
            crate::registry::ort_dtype_name(dtype)
        );
    }
    for idx in [5, 6] {
        let dtype = match dtype_of(node, idx) {
            Some(dtype) => dtype,
            None => deny!("input {} lacks tensor type/shape info", idx),
        };
        require!(
            is_int32(dtype),
            "input {} must have int32 dtype, got {}",
            idx,
            crate::registry::ort_dtype_name(dtype)
        );
    }
    // 11-input variant: attention_bias (input 10) is an additive [B,1,S,total] mask folded into the
    // SDPA scores. Require it present, sharing the output float dtype, and rank 4. position_ids
    // (input 9) is ignored when do_rotary=0, so it may be present or absent.
    if has_bias {
        let bias = match node.input_info(10) {
            Some(info) => info,
            None => deny!("attention_bias (input 10) lacks tensor type/shape info"),
        };
        require!(
            bias.dtype == out_type,
            "attention_bias (input 10) must have output dtype {}, got {}",
            crate::registry::ort_dtype_name(out_type),
            crate::registry::ort_dtype_name(bias.dtype)
        );
        require!(
            bias.shape.len() == 4,
            "attention_bias (input 10) must have rank 4, got rank {}",
            bias.shape.len()
        );
    }
    let nh = node.int_attr("num_heads", 0);
    let kvh = node.int_attr("kv_num_heads", 0);
    require!(
        nh > 0 && kvh > 0 && nh % kvh == 0,
        "num_heads ({}) must be a positive multiple of kv_num_heads ({})",
        nh,
        kvh
    );
    let q = node.input_info(0).unwrap();
    require!(
        q.shape.len() == 3 && q.shape[2] > 0,
        "query must have rank 3 and a positive static hidden size"
    );
    let total_heads = if packed_qkv { nh + 2 * kvh } else { nh };
    require!(
        q.shape[2] % total_heads == 0,
        "query hidden size must match head count"
    );
    let head = q.shape[2] / total_heads;
    kv_cache::claim(node, false, out_type, kvh, head)?;
    let bits = node.int_attr("kv_cache_bit_width", 0);
    require!(
        bits != 4 || head % 2 == 0,
        "GQA packed INT4 requires an even logical head size (pinned CheckPast byte geometry)"
    );
    require!(
        !sliding || bits == 0 || head % if bits == 4 { 32 } else { 16 } == 0,
        "sliding integer cache rows must satisfy pinned 16-byte alignment"
    );
    let cache_head = if node.int_attr("kv_cache_bit_width", 0) == 4 {
        (head + 1) / 2
    } else {
        head
    };
    if has_bias {
        let bias = node.input_info(10).unwrap();
        require!(
            (bias.shape[0] < 0
                || bias.shape[0] == 1
                || q.shape[0] < 0
                || bias.shape[0] == q.shape[0])
                && (bias.shape[1] < 0 || bias.shape[1] == 1 || bias.shape[1] == nh)
                && (bias.shape[2] < 0 || q.shape[1] < 0 || bias.shape[2] == q.shape[1]),
            "attention_bias must broadcast to [batch,num_heads,sequence_length,total_sequence_length]"
        );
    }
    if !packed_qkv {
        for idx in [1, 2] {
            let kv = node.input_info(idx).unwrap();
            require!(
                kv.shape.len() == 3
                    && kv.shape[2] == kvh * head
                    && (kv.shape[0] < 0 || q.shape[0] < 0 || kv.shape[0] == q.shape[0])
                    && (kv.shape[1] < 0
                        || q.shape[1] < 0
                        || kv.shape[1] == q.shape[1]
                        || (kv.shape[1] == 0 && node.input_present(3) && !sliding)),
                "key/value must match query batch, sequence length and KV head geometry"
            );
        }
        require!(
            node.input_info(1).unwrap().shape == node.input_info(2).unwrap().shape,
            "key/value shapes must match"
        );
    }
    for idx in [3, 4] {
        if let Some(cache) = node.input_info(idx) {
            require!(
                cache.shape.len() == 4
                    && cache.shape[1] == kvh
                    && cache.shape[3] == cache_head
                    && (cache.shape[0] < 0 || q.shape[0] < 0 || cache.shape[0] == q.shape[0]),
                "past cache must be [batch,kv_num_heads,capacity,stored_head_size]"
            );
        }
    }
    if node.input_present(3) {
        require!(
            node.input_info(3).unwrap().shape == node.input_info(4).unwrap().shape,
            "past key/value cache shapes must match"
        );
    }
    let seqlens = node.input_info(5);
    require!(
        seqlens
            .as_ref()
            .is_some_and(|v| gqa_seqlens_shape_compatible(&v.shape, q.shape[0])),
        "seqlens_k must be [batch] or have one batch dimension and singleton dimensions"
    );
    require!(
        node.input_info(6)
            .is_some_and(|v| v.shape.is_empty() || v.shape == [1]),
        "total_sequence_length must be scalar or [1]"
    );
    if do_rotary {
        let cos = node.input_info(7).unwrap();
        let sin = node.input_info(8).unwrap();
        require!(
            cos.shape.len() == 2
                && cos.shape == sin.shape
                && cos.shape[1] > 0
                && 2 * cos.shape[1] <= head,
            "rotary caches must have matching [positions,rotary_dim/2] shapes within the head"
        );
    }
    if packed_qkv {
        let packed = match node.input_info(0) {
            Some(info) => info,
            None => deny!("packed QKV input lacks tensor type/shape info"),
        };
        require!(
            packed.shape.len() == 3,
            "packed QKV input must have rank 3, got rank {}",
            packed.shape.len()
        );
        let hidden = packed.shape[2];
        let total_heads = nh + 2 * kvh;
        require!(
            hidden > 0 && hidden % total_heads == 0,
            "packed QKV hidden size ({}) must be divisible by total heads ({})",
            hidden,
            total_heads
        );
    }
    if node.input_present(9) && do_rotary {
        require!(
            node.input_info(9)
                .is_some_and(|v| v.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                    && v.shape.len() == 2
                    && (v.shape[0] < 0 || q.shape[0] < 0 || v.shape[0] == q.shape[0])
                    && (v.shape[1] < 0 || q.shape[1] < 0 || v.shape[1] >= q.shape[1])),
            "position_ids must be int64 [batch,>=sequence_length]"
        );
    }
    if node.input_present(11) {
        require!(
            node.input_info(11)
                .is_some_and(|v| v.dtype == out_type && v.shape == [nh]),
            "head_sink must be [num_heads] in activation dtype"
        );
    }
    require!(
        node.input_present(14) == node.input_present(15),
        "q_norm_weight and k_norm_weight must be provided together"
    );
    if node.input_present(14) {
        let q = node.input_info(0).unwrap();
        let head = if packed_qkv {
            q.shape[2] / (nh + 2 * kvh)
        } else {
            require!(
                q.shape.len() == 3 && q.shape[2] > 0 && q.shape[2] % nh == 0,
                "query hidden size must be divisible by num_heads"
            );
            q.shape[2] / nh
        };
        for idx in [14usize, 15] {
            let weight = node.input_info(idx).unwrap();
            require!(
                weight.shape == [head],
                "Q/K norm weight {} must have shape [head_size={head}]",
                idx
            );
        }
    }
    require!(
        matches!(node.int_attr("smooth_softmax", 0), -1..=1),
        "smooth_softmax must be -1 (schema default), 0 or 1"
    );
    let qk = node.int_attr("qk_output", 0);
    require!(
        matches!(qk, 0..=2) && (qk != 0) == node.output_present(3),
        "qk_output must be 0, 1 or 2 and enabled exactly when output_qk is present"
    );
    require!(
        !sliding || qk == 0,
        "sliding_window_cache with QK diagnostics is unsupported"
    );
    if qk != 0 {
        require!(
            node.output_info(3).is_some_and(|v| v.dtype == out_type
                && v.shape.len() == 4
                && (v.shape[0] < 0 || q.shape[0] < 0 || v.shape[0] == q.shape[0])
                && (v.shape[1] < 0 || v.shape[1] == nh)
                && (v.shape[2] < 0 || q.shape[1] < 0 || v.shape[2] == q.shape[1])),
            "output_qk must be [batch,num_heads,sequence_length,total_sequence_length] in activation dtype"
        );
    }
    require!(
        node.float_attr("softcap", 0.0).is_finite() && node.float_attr("softcap", 0.0) >= 0.0,
        "softcap must be finite and non-negative"
    );
    Ok(())
}

const GQA_UNSUPPORTED_COMPILE_REASON: &str =
    "GroupQueryAttention form is not accepted by the lowering claim predicate";
const GQA_SLIDING_COMPILE_REASON: &str =
    "sliding-window GroupQueryAttention emits MLX Slice and is not compile-eligible";
const GQA_BIAS_COMPILE_REASON: &str =
    "attention-bias GroupQueryAttention emits MLX Slice and its bias semantics are eager-only";
const ATTENTION_COMPOSED_COMPILE_REASON: &str =
    "Attention v24/v25 logits or dynamic mask form uses composed MLX operations and is eager-only";

fn group_query_attention_compile_shape_safety_for(
    claimable: bool,
    sliding: bool,
    has_bias: bool,
) -> CompileShapeSafety {
    if !claimable {
        CompileShapeSafety::EagerOnly {
            reason: GQA_UNSUPPORTED_COMPILE_REASON,
        }
    } else if sliding {
        CompileShapeSafety::EagerOnly {
            reason: GQA_SLIDING_COMPILE_REASON,
        }
    } else if has_bias {
        CompileShapeSafety::EagerOnly {
            reason: GQA_BIAS_COMPILE_REASON,
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

fn group_query_attention_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    if node.int_attr("kv_cache_bit_width", 0) != 0 {
        return CompileShapeSafety::EagerOnly {
            reason: "integer KV cache quantization uses live eager scales and byte-preserving writes",
        };
    }
    if (node.int_attr("do_rotary", 0) != 0 && node.input_present(9))
        || node
            .input_info(1)
            .is_some_and(|k| k.shape.get(1) == Some(&0))
    {
        return CompileShapeSafety::EagerOnly {
            reason: "custom rotary IDs and read-only empty-KV GQA use live eager geometry",
        };
    }
    if node.float_attr("softcap", 0.0) > 0.0
        || node.int_attr("qk_output", 0) != 0
        || node.int_attr("smooth_softmax", 0) == 1
        || node.input_present(11)
    {
        return CompileShapeSafety::EagerOnly {
            reason: "composed GQA logits, diagnostics and sinks use live eager geometry",
        };
    }
    // A symbolic batch and an unsaturated local window are admitted only because compiled replay
    // checks the live batch is 1 and the window covers every key (see `compiled_gqa_geometry`).
    if node
        .input_info(0)
        .is_none_or(|q| q.shape.first().is_none_or(|&b| b != 1 && b >= 0))
        || !node.input_present(3)
        || node.int_attr("causal", 1) == 0
    {
        return CompileShapeSafety::EagerOnly {
            reason: "per-batch sequence lengths and bidirectional GQA use live eager geometry",
        };
    }
    group_query_attention_compile_shape_safety_for(
        group_query_attention_claim(node).is_ok(),
        node.int_attr("sliding_window_cache", 0) != 0,
        node.input_present(10),
    )
}

/// Q/K and output 0 use Attention's T1; V is T2 and may be a different MLX float dtype.
fn check_qkv_float(node: &NodeView) -> Option<ort::ONNXTensorElementDataType> {
    if node.num_inputs() < 3 || node.num_outputs() == 0 {
        return None;
    }
    let qd = dtype_of(node, 0)?;
    if !node.input_present(1) || !node.input_present(2) {
        return None;
    }
    let kd = dtype_of(node, 1)?;
    let vd = dtype_of(node, 2)?;
    let od = node.output_info(0)?.dtype;
    if is_mlx_float(qd) && kd == qd && is_mlx_float(vd) && od == qd {
        Some(qd)
    } else {
        None
    }
}

/// A past/present pair must be used together and preserve Attention's separate T1/T2 dtype rules.
fn check_kv_cache(
    node: &NodeView,
    past_k: usize,
    past_v: usize,
    qd: ort::ONNXTensorElementDataType,
    vd: ort::ONNXTensorElementDataType,
) -> bool {
    let pk = node.input_present(past_k);
    let pv = node.input_present(past_v);
    if pk != pv {
        return false;
    }
    if pk {
        match (dtype_of(node, past_k), dtype_of(node, past_v)) {
            (Some(a), Some(b)) if a == qd && b == vd => {}
            _ => return false,
        }
    }
    if node.output_present(1) != node.output_present(2) {
        return false;
    }
    if node.output_present(1)
        && !matches!(
            (node.output_info(1), node.output_info(2)),
            (Some(k), Some(v)) if k.dtype == qd && v.dtype == vd
        )
    {
        return false;
    }
    true
}

/// An attn/attention_bias mask must be bool or an MLX-supported float dtype.
///
/// A mask alongside `is_causal` is accepted: ONNX applies both, and both reduce
/// to one additive array, so the two are folded together before dispatch (see
/// the explicit mask). This is the same trick `gqa_eager_sdpa` already
/// uses for Gemma3n's `attention_bias`.
///
/// Declining the combination instead is expensive out of proportion to the op:
/// exported decoders routinely emit `is_causal` *and* a padding mask, so every
/// attention node in the model falls back to CPU and the graph is cut into a
/// fused subgraph per layer.
fn check_mask(node: &NodeView, mask_idx: usize) -> bool {
    if !node.input_present(mask_idx) {
        return true;
    }
    match dtype_of(node, mask_idx) {
        Some(md) => md == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL || is_mlx_float(md),
        None => false,
    }
}

fn attention_mask_is_broadcastable(
    node: &NodeView,
    mask_idx: usize,
    b: i64,
    h: i64,
    q: i64,
    k: i64,
) -> bool {
    let Some(mask) = node.input_info(mask_idx) else {
        return !node.input_present(mask_idx);
    };
    if mask.shape.len() > 4 {
        return false;
    }
    let target = [b, h, q, k];
    let skip = target.len() - mask.shape.len();
    mask.shape.iter().enumerate().all(|(i, &dim)| {
        attention_mask_dimension_is_compatible(dim, target[skip + i], skip + i == 3)
    })
}

fn attention_mask_dimension_is_compatible(dim: i64, target: i64, key_axis: bool) -> bool {
    dim < 0 || dim == 1 || target < 0 || dim == target || (key_axis && dim >= 0 && dim < target)
}

fn supported_softmax_precision(node: &NodeView) -> bool {
    !node.has_attr("softmax_precision")
        || mlx_softmax_precision(Some(node.int_attr("softmax_precision", 0))).is_some()
}

fn mlx_softmax_precision(precision: Option<i64>) -> Option<mlx::mlx_dtype> {
    match precision {
        None => None,
        Some(1) => Some(mlx::mlx_dtype__MLX_FLOAT32),
        Some(10) => Some(mlx::mlx_dtype__MLX_FLOAT16),
        Some(16) => Some(mlx::mlx_dtype__MLX_BFLOAT16),
        _ => None,
    }
}

mod admission;
use admission::*;

mod paged;
use paged::*;

pub fn register_attention(registry: &mut OpRegistry) {
    shape_keyed(
        registry,
        "PagedAttention",
        paged_attention_op,
        paged_attention_claim,
        "emits MLX Slice and Scatter, which lack Primitive::output_shapes in MLX 0.32.2",
    );
    // Non-sliding, no-bias GQA uses the slice-free compiled decode route. Sliding-window and
    // attention-bias forms emit Slice and remain eager; unsupported forms are conservative too.
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Unknown,
            domain: crate::registry::OpDomain::named("com.microsoft"),
            op_type: "GroupQueryAttention",
            handler: group_query_attention_op,
            claim: group_query_attention_claim,
        },
        group_query_attention_compile_shape_safety,
    );
    registry.register_eager(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Unknown,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "Attention",
            handler: attention_op,
            claim: attention_claim,
        },
        ATTENTION_COMPOSED_COMPILE_REASON,
    );
    shape_keyed(
        registry,
        "Attention",
        ms_attention_op,
        ms_attention_claim,
        crate::registry::MLX_SLICE_SHAPE_REASON,
    );
    shapeless(
        registry,
        "MultiHeadAttention",
        multihead_attention_op,
        multihead_attention_claim,
    );
    shape_keyed(
        registry,
        "PackedMultiHeadAttention",
        packed_multihead_attention_op,
        packed_multihead_attention_claim,
        crate::registry::MLX_SLICE_SHAPE_REASON,
    );
    // RotaryEmbedding: ai.onnx entered at opset 23; com.microsoft is version-insensitive.
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "RotaryEmbedding",
            handler: rotary_embedding_op,
            claim: rotary_embedding_claim,
        },
        rotary_embedding_compile_shape_safety,
    );
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::named("com.microsoft"),
            op_type: "RotaryEmbedding",
            handler: rotary_embedding_op,
            claim: rotary_embedding_claim,
        },
        rotary_embedding_compile_shape_safety,
    );
    registry.register_shape_keyed(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::named("com.microsoft"),
            op_type: "MRotaryEmbedding",
            handler: mrotary_embedding_op,
            claim: mrotary_embedding_claim,
        },
        crate::registry::MLX_SLICE_SHAPE_REASON,
    );
}

fn use_fp16_paged_sdpa(nq: i32, visible_total: i32, head: i32, causal: bool, window: i32) -> bool {
    (nq == 1 && visible_total < 1024 && matches!(head, 64 | 96 | 128 | 256))
        || (nq > 8 && !causal && window <= 0 && matches!(head, 64 | 96 | 128))
}

fn elide_paged_sdpa_mask(nq: i32, causal: bool, window: i32, fp16: bool) -> bool {
    window <= 0 && (!causal || (fp16 && nq == 1))
}

#[cfg(test)]
mod tests;
