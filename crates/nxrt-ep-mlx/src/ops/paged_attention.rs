//! Direct paged-cache vector attention, preserving MLX's FP32 reduction order.
// Adapted from MLX v0.32.4, mlx/backend/metal/kernels/sdpa_vector.h.
//
// Copyright (c) 2024 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#[cfg(test)]
use std::cell::Cell;
use std::ffi::CStr;
use std::sync::OnceLock;

#[cfg(test)]
thread_local! {
    static TEST_INT8_GATHER_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    static TEST_INT8_NAX_DECODE_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    static TEST_INT8_NAX_PREFILL_DISPATCHES: Cell<usize> = const { Cell::new(0) };
}

use crate::engine::{MlxError, TranslationContext};
use crate::mlx::VectorArray;
use crate::sys::mlx;

const VECTOR_BODY: &str = include_str!("../metal/paged_attention/vector_body.metal");

const VECTOR_REDUCE: &str = include_str!("../metal/paged_attention/vector_reduce.metal");

const VECTOR_PARTIALS: &str = include_str!("../metal/paged_attention/vector_partials.metal");

const PARTIALS_REDUCE: &str = include_str!("../metal/paged_attention/partials_reduce.metal");

fn architecture(ctx: &TranslationContext) -> Result<u8, MlxError> {
    static ARCHITECTURE: OnceLock<Result<u8, MlxError>> = OnceLock::new();
    ARCHITECTURE
        .get_or_init(|| {
            let mut device = unsafe { mlx::mlx_device_new() };
            let mut info = unsafe { mlx::mlx_device_info_new() };
            let mut value = std::ptr::null();
            let mut rc = unsafe { mlx::mlx_stream_get_device(&mut device, ctx.stream()) };
            if rc == 0 {
                rc = unsafe { mlx::mlx_device_info_get(&mut info, device) };
            }
            if rc == 0 {
                rc = unsafe {
                    mlx::mlx_device_info_get_string(&mut value, info, c"architecture".as_ptr())
                };
            }
            let result = if rc == 0 && !value.is_null() {
                unsafe { CStr::from_ptr(value) }
                    .to_bytes()
                    .last()
                    .copied()
                    .ok_or_else(|| "PagedAttention: empty GPU architecture; verify MLX device support".into())
            } else {
                Err(format!(
                    "PagedAttention: cannot read GPU architecture (status {rc}); verify MLX device support"
                ))
            };
            unsafe {
                mlx::mlx_device_info_free(info);
                mlx::mlx_device_free(device);
            }
            result
        })
        .clone()
}

fn partitions(architecture: u8, length: i32, queries: i32) -> i32 {
    // Match the FP32 dense fallback, whose KV heads have already been repeated.
    match architecture {
        b's' if length >= 1024 => {
            if queries > 8 && length <= 4096 {
                32
            } else if length <= 1024 || queries <= 4 {
                64
            } else if length <= 8192 {
                128
            } else if length <= 32768 {
                256
            } else if length <= 65536 {
                512
            } else {
                1024
            }
        }
        b'd' if length >= 1024 => {
            if queries <= 2 && length > 8192 {
                256
            } else if queries >= 6 && (16384..65536).contains(&length) {
                512
            } else if queries >= 6 && length >= 65536 {
                1024
            } else {
                128
            }
        }
        _ => 0,
    }
}

pub(super) fn gpu_stream(ctx: &TranslationContext) -> Result<bool, MlxError> {
    ctx.is_gpu_stream()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn vector(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array; 7],
    heads: i32,
    kv_heads: i32,
    head: i32,
    block: i32,
    max_blocks: i32,
    batch: i32,
    queries: i32,
    length: i32,
    causal: bool,
    window: i32,
    scale: f32,
) -> Result<mlx::mlx_array, MlxError> {
    let effective_len = if window > 0 {
        length.min(window.saturating_add(queries - 1))
    } else {
        length
    };
    let partitions = if effective_len < 1024 {
        0
    } else {
        partitions(architecture(ctx)?, effective_len, queries)
    };
    let two_pass = partitions > 0;
    let templates = [
        (c"H", heads),
        (c"KV", kv_heads),
        (c"D", head),
        (c"BLOCK", block),
        (c"CAUSAL", i32::from(causal)),
        (c"WINDOW", window.max(0)),
        (c"TWO_PASS", i32::from(two_pass)),
        (c"PARTITIONS", if two_pass { partitions } else { 32 }),
        (c"SCALE_BITS", scale.to_bits() as i32),
    ];
    let names = [
        "query",
        "keys",
        "values",
        "table",
        "new_key",
        "new_value",
        "position",
    ];
    let shape = vec![1, heads, queries, head];
    let mut specs = vec![("output", shape.clone(), mlx::mlx_dtype__MLX_FLOAT16)];
    if two_pass {
        specs = vec![
            (
                "output",
                vec![heads, queries, partitions, head],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_sums",
                vec![heads, queries, partitions],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_maxima",
                vec![heads, queries, partitions],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
        ];
    }
    static VECTOR_TWO_PASS_SRC: OnceLock<String> = OnceLock::new();
    static VECTOR_ONE_PASS_SRC: OnceLock<String> = OnceLock::new();
    let source = if two_pass {
        VECTOR_TWO_PASS_SRC.get_or_init(|| format!("{VECTOR_BODY}{VECTOR_PARTIALS}"))
    } else {
        VECTOR_ONE_PASS_SRC.get_or_init(|| format!("{VECTOR_BODY}{VECTOR_REDUCE}"))
    };
    let results = dispatch(
        ctx,
        c"onnxrt_mlx_paged_vector",
        source,
        &names,
        arrays,
        &templates,
        &specs,
        [
            heads * if two_pass { 32 } else { 1024 },
            queries,
            if two_pass { partitions } else { 1 },
        ],
        [
            if two_pass { 32 } else { 1024 },
            if two_pass { queries } else { 1 },
            1,
        ],
    )?;
    if !two_pass {
        return Ok(results[0]);
    }
    let reduce_inputs = [results[0], results[1], results[2], arrays[6]];
    let reduced = dispatch(
        ctx,
        c"onnxrt_mlx_paged_vector_reduce",
        PARTIALS_REDUCE,
        &["partials", "sums", "maxima", "position"],
        &reduce_inputs,
        &templates,
        &[("output", shape, mlx::mlx_dtype__MLX_FLOAT16)],
        [heads * 1024, queries, 1],
        [1024, 1, 1],
    )?;
    let _ = (max_blocks, batch);
    Ok(reduced[0])
}

const INT8_DF_HEADER: &str = include_str!("../metal/paged_attention/int8_df_header.metal");

const INT8_PARTIALS_REDUCE: &str =
    include_str!("../metal/paged_attention/int8_partials_reduce.metal");

const INT8_SDPA_POST: &str = include_str!("../metal/paged_attention/int8_sdpa_post.metal");

const INT8_GATHER: &str =
    include_str!("../metal/paged_attention/paged_attention_int8_gather.metal");
const INT8_DECODE: &str =
    include_str!("../metal/paged_attention/paged_attention_int8_decode.metal");
const INT8_HEAD: i32 = 256;
const INT8_HEADS: i32 = 24;
const INT8_KV_HEADS: i32 = 4;
const INT8_BLOCK: i32 = 256;
const INT8_PREFILL_TILED_THRESHOLD: i32 = 2048;

mod nax;

/// Return true when the active stream is a GPU with Metal 4.0 NAX support compiled in.
pub(super) fn supports_metal4_nax(ctx: &TranslationContext) -> bool {
    if !gpu_stream(ctx).unwrap_or(false) {
        return false;
    }
    static NAX_SUPPORTED: OnceLock<bool> = OnceLock::new();
    *NAX_SUPPORTED.get_or_init(|| crate::mlx::primitive::device_supports_nax(ctx.stream()))
}

fn prepare_nax_inputs(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array; 9],
    scatter_inplace: bool,
) -> Result<[mlx::mlx_array; 9], MlxError> {
    let mut inputs = *arrays;
    for i in [0, 3, 4, 5, 6, 7, 8] {
        inputs[i] = ctx.contiguous(inputs[i])?;
    }
    if !scatter_inplace {
        // Preserve zero-copy pointer identity on K/V cache buffers when scattering in place.
        inputs[1] = ctx.contiguous(inputs[1])?;
        inputs[2] = ctx.contiguous(inputs[2])?;
    }
    Ok(inputs)
}

fn int8_nax_decode_parts(length: i32) -> i32 {
    if let Ok(value) = std::env::var("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS")
        && let Ok(parsed) = value.parse::<i32>()
        && (1..=64).contains(&parsed)
    {
        return parsed;
    }
    if length <= 1024 {
        5
    } else if length <= 32768 {
        10
    } else if length <= 163840 {
        20
    } else {
        40
    }
}

fn int8_nax_prefill_enabled() -> bool {
    !matches!(
        std::env::var("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX")
            .ok()
            .as_deref(),
        Some("0") | Some("gather")
    )
}

fn try_inspect_materialized_f32_scales<T>(
    ctx: &TranslationContext,
    arr: mlx::mlx_array,
    expected: usize,
    predicate: impl FnOnce(&[f32]) -> T,
) -> Option<T> {
    if ctx.dtype_of(arr) != mlx::mlx_dtype__MLX_FLOAT32
        || unsafe { mlx::mlx_array_size(arr) } != expected
    {
        return None;
    }
    let mut available = false;
    let mut row_contiguous = false;
    if unsafe { mlx::_mlx_array_is_available(&mut available, arr) } != 0
        || !available
        || unsafe { mlx::_mlx_array_is_row_contiguous(&mut row_contiguous, arr) } != 0
        || !row_contiguous
    {
        return None;
    }
    let ptr = unsafe { mlx::mlx_array_data_float32(arr) };
    if ptr.is_null() {
        return None;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, expected) };
    Some(predicate(slice))
}

fn inspect_materialized_f32_scales(
    ctx: &TranslationContext,
    arr: mlx::mlx_array,
    expected: usize,
    predicate: impl FnOnce(&[f32]) -> bool,
) -> bool {
    try_inspect_materialized_f32_scales(ctx, arr, expected, predicate).unwrap_or(false)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Int8NaxScaleMode {
    Unsafe,
    Fast,
    ExactPv,
    FastConditional,
}

/// Classify FP32 INT8 scale tensors for Metal 4 NAX:
/// - `Unsafe`: wrong dtype/size, or materialized non-finite/extreme `key_scales` (per-KV-head
///   dynamic range exceeding `1024x`) — routes to the compensated portable kernel.
/// - `Fast`: materialized finite `value_scales` with `|value_scales| <= 1.0` (runs the NAX
///   hot path with tile-wise 48-bit compensated PV and 2-pass `t_prob_lo` tensor-op PV when
///   `|value_scales| > 0.004`, and zero overlay overhead).
/// - `ExactPv`: materialized non-finite or `|value_scales| > 1.0` (routes inside the NAX
///   primitive to the compensated double-float PV path while preserving in-place GPU scatter).
/// - `FastConditional`: lazy/non-contiguous `value_scales` (runs the NAX hot path and lets
///   the GPU prescale kernel trigger the exact DF overlay only for rows with `|vs| > 1.0` or
///   non-finite scales, without a host sync).
fn int8_scales_nax_mode(
    ctx: &TranslationContext,
    key_scales: mlx::mlx_array,
    value_scales: mlx::mlx_array,
    scale: f32,
) -> Int8NaxScaleMode {
    const MIN_NAX_KEY_SCALE: f32 = 1e-30;
    const MAX_NAX_KEY_SCALE: f32 = 1e30;
    const MIN_FAST_KEY_SCALE: f32 = 1e-12;
    const MAX_FAST_KEY_SCALE: f32 = 1e12;
    const MAX_HEAD_SCALE_RATIO: f32 = 1024.0;
    const MIN_FAST_SCALE: f32 = 1e-12;
    const MAX_FAST_SCALE: f32 = 1e12;
    const MAX_FAST_KEY_SCALE_PRODUCT: f32 = 64.0;
    const MIN_FAST_VALUE_SCALE: f32 = 1e-30;
    const MAX_FAST_VALUE_SCALE: f32 = 1.0;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum KeyState {
        Unsafe,
        Conditional,
        Fast,
    }
    let head = INT8_HEAD as usize;
    let expected = (INT8_KV_HEADS as usize) * head;
    if ctx.dtype_of(key_scales) != mlx::mlx_dtype__MLX_FLOAT32
        || ctx.dtype_of(value_scales) != mlx::mlx_dtype__MLX_FLOAT32
        || unsafe { mlx::mlx_array_size(key_scales) } != expected
        || unsafe { mlx::mlx_array_size(value_scales) } != expected
    {
        return Int8NaxScaleMode::Unsafe;
    }
    let scale_fast = scale.is_finite()
        && scale > 0.0
        && !scale.is_subnormal()
        && (MIN_FAST_SCALE..=MAX_FAST_SCALE).contains(&scale);
    let key_state = try_inspect_materialized_f32_scales(ctx, key_scales, expected, |slice| {
        let mut all_fast = scale_fast;
        for kh_scales in slice.chunks_exact(head) {
            let mut min_nz = f32::INFINITY;
            let mut max_abs = 0.0f32;
            for &s in kh_scales {
                if !s.is_finite() || s.is_subnormal() {
                    return KeyState::Unsafe;
                }
                let a = s.abs();
                if a > 0.0 {
                    if !(MIN_NAX_KEY_SCALE..=MAX_NAX_KEY_SCALE).contains(&a) {
                        return KeyState::Unsafe;
                    }
                    if !(MIN_FAST_KEY_SCALE..=MAX_FAST_KEY_SCALE).contains(&a) {
                        all_fast = false;
                    }
                    min_nz = min_nz.min(a);
                    max_abs = max_abs.max(a);
                }
            }
            if max_abs > 0.0 {
                if max_abs > min_nz * MAX_HEAD_SCALE_RATIO {
                    return KeyState::Unsafe;
                }
                if all_fast && max_abs * scale > MAX_FAST_KEY_SCALE_PRODUCT {
                    all_fast = false;
                }
            }
        }
        if all_fast {
            KeyState::Fast
        } else {
            KeyState::Conditional
        }
    });
    if key_state == Some(KeyState::Unsafe) {
        return Int8NaxScaleMode::Unsafe;
    }
    let value_state = try_inspect_materialized_f32_scales(ctx, value_scales, expected, |slice| {
        slice.iter().all(|&s| {
            s.is_finite()
                && !s.is_subnormal()
                && (s == 0.0 || (MIN_FAST_VALUE_SCALE..=MAX_FAST_VALUE_SCALE).contains(&s.abs()))
        })
    });
    match (key_state, value_state) {
        (Some(KeyState::Fast), Some(true)) => Int8NaxScaleMode::Fast,
        (_, Some(false)) => Int8NaxScaleMode::ExactPv,
        _ => Int8NaxScaleMode::FastConditional,
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e: u32 = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x03FF) << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Return true when `INT8_GATHER` + MLX FP32 SDPA + `INT8_SDPA_POST` can execute without
/// intermediate FP32 key-dequantization overflow/underflow, cross-channel QK cancellation,
/// deep-sink probability underflow, or `0 * inf` value-scale corruption. When `query` is lazy
/// or non-contiguous, `INT8_SDPA_POST` enforces the same per-row L1/finiteness guard on GPU.
fn int8_gather_sdpa_safe(
    ctx: &TranslationContext,
    query: mlx::mlx_array,
    key_scales: mlx::mlx_array,
    value_scales: mlx::mlx_array,
    scale: f32,
) -> bool {
    const MIN_SAFE_SCALE: f32 = 1e-10;
    const MAX_SAFE_SCALE: f32 = 1e10;
    const MAX_HEAD_SCALE_RATIO: f32 = 1024.0;
    const MIN_SAFE_VALUE_SCALE: f32 = 1e-30;
    const MAX_SAFE_VALUE_SCALE: f32 = 0.5;
    const MAX_SAFE_QUERY: f32 = 1e10;
    const MIN_SAFE_PROD: f32 = 1e-35;
    const MAX_SAFE_ROW_L1: f32 = 2048.0;
    const MAX_SAFE_L1_VS: f32 = 256.0;
    if !scale.is_finite()
        || (scale != 0.0 && !(MIN_SAFE_SCALE..=MAX_SAFE_SCALE).contains(&scale.abs()))
    {
        return false;
    }
    let head = INT8_HEAD as usize;
    let kv_heads = INT8_KV_HEADS as usize;
    let expected = kv_heads * head;
    let mut max_vs = [0.0f32; INT8_KV_HEADS as usize];
    let value_ok = inspect_materialized_f32_scales(ctx, value_scales, expected, |slice| {
        for (kh, vs_head) in slice.chunks_exact(head).enumerate() {
            let mut m = 0.0f32;
            for &s in vs_head {
                if !s.is_finite()
                    || s.is_subnormal()
                    || (s != 0.0 && s.abs() < MIN_SAFE_VALUE_SCALE)
                    || s.abs() > MAX_SAFE_VALUE_SCALE
                {
                    return false;
                }
                m = m.max(s.abs());
            }
            max_vs[kh] = m;
        }
        true
    });
    if !value_ok {
        return false;
    }
    let mut ks_buf = [0.0f32; (INT8_KV_HEADS * INT8_HEAD) as usize];
    let key_ok = inspect_materialized_f32_scales(ctx, key_scales, expected, |slice| {
        for kh_scales in slice.chunks_exact(head) {
            let mut min_nz = f32::INFINITY;
            let mut max_abs = 0.0f32;
            for &s in kh_scales {
                if !s.is_finite() {
                    return false;
                }
                let a = s.abs();
                if a > 0.0 {
                    if !(MIN_SAFE_SCALE..=MAX_SAFE_SCALE).contains(&a) {
                        return false;
                    }
                    min_nz = min_nz.min(a);
                    max_abs = max_abs.max(a);
                }
            }
            if max_abs > 0.0 && max_abs > min_nz * MAX_HEAD_SCALE_RATIO {
                return false;
            }
        }
        ks_buf.copy_from_slice(slice);
        true
    });
    if !key_ok {
        return false;
    }

    let mut available = false;
    let mut row_contiguous = false;
    if unsafe { mlx::_mlx_array_is_available(&mut available, query) } != 0
        || !available
        || unsafe { mlx::_mlx_array_is_row_contiguous(&mut row_contiguous, query) } != 0
        || !row_contiguous
    {
        return true;
    }
    let heads = INT8_HEADS as usize;
    let gqa = heads / kv_heads;
    let q_size = unsafe { mlx::mlx_array_size(query) };
    if q_size == 0 || !q_size.is_multiple_of(heads * head) {
        return false;
    }
    let nq = q_size / (heads * head);
    let q_dtype = ctx.dtype_of(query);
    let check_rows = |read_q: &dyn Fn(usize) -> f32| -> bool {
        for h in 0..heads {
            let kh = h / gqa;
            let ks_row = &ks_buf[kh * head..(kh + 1) * head];
            let mvs = max_vs[kh];
            for r in 0..nq {
                let row_off = (h * nq + r) * head;
                let mut row_l1 = 0.0f32;
                for (d, &ks) in ks_row.iter().enumerate() {
                    let qv = read_q(row_off + d);
                    if !qv.is_finite() || qv.is_subnormal() || qv.abs() > MAX_SAFE_QUERY {
                        return false;
                    }
                    let prod = (qv * ks) * scale;
                    if !prod.is_finite() || prod.is_subnormal() {
                        return false;
                    }
                    if qv != 0.0 && ks != 0.0 && scale != 0.0 && prod.abs() < MIN_SAFE_PROD {
                        return false;
                    }
                    row_l1 += prod.abs();
                }
                let l1_score = 127.0 * row_l1;
                if !l1_score.is_finite()
                    || l1_score > MAX_SAFE_ROW_L1
                    || l1_score * mvs > MAX_SAFE_L1_VS
                {
                    return false;
                }
            }
        }
        true
    };
    if q_dtype == mlx::mlx_dtype__MLX_FLOAT32 {
        let ptr = unsafe { mlx::mlx_array_data_float32(query) };
        if ptr.is_null() {
            return false;
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr, q_size) };
        check_rows(&|i| slice[i])
    } else if q_dtype == mlx::mlx_dtype__MLX_FLOAT16 {
        let ptr = unsafe { mlx::mlx_array_data_uint8(query) };
        if ptr.is_null() {
            return false;
        }
        let raw = unsafe { std::slice::from_raw_parts(ptr, q_size * 2) };
        check_rows(&|i| f16_bits_to_f32(u16::from_ne_bytes([raw[2 * i], raw[2 * i + 1]])))
    } else if q_dtype == mlx::mlx_dtype__MLX_BFLOAT16 {
        let ptr = unsafe { mlx::mlx_array_data_uint8(query) };
        if ptr.is_null() {
            return false;
        }
        let raw = unsafe { std::slice::from_raw_parts(ptr, q_size * 2) };
        check_rows(&|i| {
            f32::from_bits(u32::from(u16::from_ne_bytes([raw[2 * i], raw[2 * i + 1]])) << 16)
        })
    } else {
        false
    }
}

/// Direct paged INT8 attention for Qwen3.8 head geometry (`H=24, KV=4, D=256, BLOCK=256`).
///
/// Returns `(output, scattered_on_gpu)`:
/// - On Metal 4.0 NAX GPUs (M5+), dispatches the AOT-compiled NAX decode (`queries <= 8`) or
///   NAX prefill (`queries > 8, length >= 2048`) primitive, optionally scattering the newly
///   quantized INT8 KV rows into the unified-memory cache in place on the GPU.
/// - Otherwise falls back to the portable Metal 3.x INT8 decode or INT8 gather + fused SDPA
///   path (`scattered_on_gpu == false`).
pub(super) fn int8_attention(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array; 9],
    queries: i32,
    length: i32,
    scale: f32,
    scatter_inplace: bool,
) -> Result<(mlx::mlx_array, bool), MlxError> {
    let names = [
        "query",
        "keys",
        "values",
        "table",
        "new_key",
        "new_value",
        "position",
        "key_scales",
        "value_scales",
    ];
    let query_is_f16 = ctx.dtype_of(arrays[0]) == mlx::mlx_dtype__MLX_FLOAT16;
    let nax_mode = if query_is_f16 {
        int8_scales_nax_mode(ctx, arrays[7], arrays[8], scale)
    } else {
        Int8NaxScaleMode::Unsafe
    };
    if queries > 8 {
        if length >= INT8_PREFILL_TILED_THRESHOLD
            && supports_metal4_nax(ctx)
            && int8_nax_prefill_enabled()
            && nax_mode != Int8NaxScaleMode::Unsafe
        {
            let inputs = prepare_nax_inputs(ctx, arrays, scatter_inplace)?;
            let [out] = crate::mlx::primitive::apply(
                nax::Attention {
                    scale,
                    scatter: scatter_inplace,
                    mode: nax_mode,
                    partitions: None,
                    stats: false,
                },
                ctx.stream(),
                &inputs,
            )
            .map_err(|e| {
                format!("PagedAttention: INT8 NAX prefill failed at length {length}: {e}")
            })?;
            #[cfg(test)]
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(|c| c.set(c.get() + 1));
            return Ok((ctx.keep(out), scatter_inplace));
        }
        if int8_gather_sdpa_safe(ctx, arrays[0], arrays[7], arrays[8], scale) {
            #[cfg(test)]
            TEST_INT8_GATHER_DISPATCHES.with(|c| c.set(c.get() + 1));
            // Run the gather + SDPA fallback in FP32 and apply `value_scales` (plus a per-row
            // exact DF guard for lazy cancelling/extreme queries) in a single post-SDPA kernel.
            let gathered = dispatch(
                ctx,
                c"onnxrt_mlx_int8_paged_gather",
                INT8_GATHER,
                &names[1..8],
                &arrays[1..8],
                &[(c"LENGTH", length)],
                &[
                    (
                        "out_key",
                        vec![1, INT8_KV_HEADS, length, INT8_HEAD],
                        mlx::mlx_dtype__MLX_FLOAT32,
                    ),
                    (
                        "out_value",
                        vec![1, INT8_KV_HEADS, length, INT8_HEAD],
                        mlx::mlx_dtype__MLX_FLOAT32,
                    ),
                ],
                [INT8_HEAD * INT8_KV_HEADS, length, 1],
                [256, 1, 1],
            )?;
            let query_sdpa = ctx.astype(arrays[0], mlx::mlx_dtype__MLX_FLOAT32)?;
            let empty = mlx::mlx_array_ {
                ctx: std::ptr::null_mut(),
            };
            let force_fused = length >= INT8_PREFILL_TILED_THRESHOLD;
            let out = ctx.emit(|res, st| unsafe {
                mlx::mlx_fast_scaled_dot_product_attention(
                    res,
                    query_sdpa,
                    gathered[0],
                    gathered[1],
                    scale,
                    -1,
                    c"causal".as_ptr(),
                    empty,
                    empty,
                    force_fused,
                    st,
                )
            })?;
            let post_inputs = [
                out, arrays[0], arrays[1], arrays[2], arrays[3], arrays[4], arrays[5], arrays[6],
                arrays[7], arrays[8], arrays[6],
            ];
            let post = dispatch_with_header(
                ctx,
                c"onnxrt_mlx_int8_paged_sdpa_post",
                INT8_SDPA_POST,
                INT8_DF_HEADER,
                &[
                    "sdpa_out",
                    "query",
                    "keys",
                    "values",
                    "table",
                    "new_key",
                    "new_value",
                    "position",
                    "key_scales",
                    "value_scales",
                    "need_kulisch",
                ],
                &post_inputs,
                &[
                    (c"NQ", queries),
                    (c"SCALE_BITS", scale.to_bits() as i32),
                    (c"OVERLAY_MODE", 0),
                ],
                &[(
                    "output",
                    vec![1, INT8_HEADS, queries, INT8_HEAD],
                    ctx.dtype_of(arrays[0]),
                )],
                [INT8_HEADS * 32, queries, 1],
                [32, 1, 1],
            )?;
            return Ok((post[0], false));
        }
    } else {
        let nax_decode_enabled = supports_metal4_nax(ctx)
            && !std::env::var_os("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX").is_some_and(|v| v == "0")
            && nax_mode != Int8NaxScaleMode::Unsafe;
        if nax_decode_enabled {
            let inputs = prepare_nax_inputs(ctx, arrays, scatter_inplace)?;
            let parts = int8_nax_decode_parts(length);
            let [out] = crate::mlx::primitive::apply(
                nax::Attention {
                    scale,
                    scatter: scatter_inplace,
                    mode: nax_mode,
                    partitions: Some(parts),
                    stats: false,
                },
                ctx.stream(),
                &inputs,
            )
            .map_err(|e| {
                format!("PagedAttention: INT8 NAX decode failed at length {length}: {e}")
            })?;
            #[cfg(test)]
            TEST_INT8_NAX_DECODE_DISPATCHES.with(|c| c.set(c.get() + 1));
            return Ok((ctx.keep(out), scatter_inplace));
        }
    }

    let parts = if queries > 8 {
        let bytes_per_part =
            3usize * (INT8_HEADS as usize) * (queries as usize) * (INT8_HEAD as usize) * 4;
        let max_parts = ((32 * 1024 * 1024) / bytes_per_part.max(1)).clamp(1, 64) as i32;
        max_parts.min(((length + INT8_BLOCK - 1) / INT8_BLOCK).max(1))
    } else if length <= 16384 {
        128
    } else if length <= 65536 {
        256
    } else {
        512
    };
    let tg_rows = queries.min(8);
    let grid_y = ((queries + tg_rows - 1) / tg_rows) * tg_rows;
    let templates = [
        (c"NQ", queries),
        (c"TG_ROWS", tg_rows),
        (c"PARTITIONS", parts),
        (c"SCALE_BITS", scale.to_bits() as i32),
    ];
    let partials = dispatch_with_header(
        ctx,
        c"onnxrt_mlx_int8_paged_decode",
        INT8_DECODE,
        INT8_DF_HEADER,
        &names,
        arrays,
        &templates,
        &[
            (
                "output",
                vec![INT8_HEADS, queries, parts, INT8_HEAD],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "output_lo",
                vec![INT8_HEADS, queries, parts, INT8_HEAD],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "output_exp",
                vec![INT8_HEADS, queries, parts, INT8_HEAD],
                mlx::mlx_dtype__MLX_INT32,
            ),
            (
                "partial_sums",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_sums_lo",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_sums_exp",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_INT32,
            ),
            (
                "partial_maxima",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_maxima_lo",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_maxima_exp",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_INT32,
            ),
            (
                "partial_minima",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_minima_lo",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_FLOAT32,
            ),
            (
                "partial_minima_exp",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_INT32,
            ),
            (
                "partial_maxima_acc",
                vec![INT8_HEADS, queries, parts, 20],
                mlx::mlx_dtype__MLX_UINT32,
            ),
            (
                "partial_minima_acc",
                vec![INT8_HEADS, queries, parts, 20],
                mlx::mlx_dtype__MLX_UINT32,
            ),
            (
                "partial_cancelled",
                vec![INT8_HEADS, queries, parts],
                mlx::mlx_dtype__MLX_UINT8,
            ),
        ],
        [INT8_HEADS / 2 * 32, grid_y, parts],
        [32, tg_rows, 1],
    )?;
    let reduce_inputs = [
        partials[0],
        partials[1],
        partials[2],
        partials[3],
        partials[4],
        partials[5],
        partials[6],
        partials[7],
        partials[8],
        partials[9],
        partials[10],
        partials[11],
        partials[12],
        partials[13],
        partials[14],
        arrays[8],
    ];
    let reduced = dispatch_with_header(
        ctx,
        c"onnxrt_mlx_int8_paged_decode_reduce",
        INT8_PARTIALS_REDUCE,
        INT8_DF_HEADER,
        &[
            "partials",
            "partials_lo",
            "partials_exp",
            "sums",
            "sums_lo",
            "sums_exp",
            "maxima",
            "maxima_lo",
            "maxima_exp",
            "minima",
            "minima_lo",
            "minima_exp",
            "maxima_acc",
            "minima_acc",
            "partial_cancelled",
            "value_scales",
        ],
        &reduce_inputs,
        &[
            (c"D", INT8_HEAD),
            (c"H", INT8_HEADS),
            (c"KV", INT8_KV_HEADS),
            (c"NQ", queries),
            (c"PARTITIONS", parts),
            (c"SCALE_BITS", scale.to_bits() as i32),
        ],
        &[
            (
                "output",
                vec![1, INT8_HEADS, queries, INT8_HEAD],
                ctx.dtype_of(arrays[0]),
            ),
            (
                "need_kulisch",
                vec![INT8_HEADS, queries],
                mlx::mlx_dtype__MLX_UINT8,
            ),
        ],
        [INT8_HEADS * INT8_HEAD, queries, 1],
        [INT8_HEAD, 1, 1],
    )?;
    let overlay_inputs = [
        reduced[0], arrays[0], arrays[1], arrays[2], arrays[3], arrays[4], arrays[5], arrays[6],
        arrays[7], arrays[8], reduced[1],
    ];
    let overlay = dispatch_with_header(
        ctx,
        c"onnxrt_mlx_int8_paged_sdpa_post",
        INT8_SDPA_POST,
        INT8_DF_HEADER,
        &[
            "sdpa_out",
            "query",
            "keys",
            "values",
            "table",
            "new_key",
            "new_value",
            "position",
            "key_scales",
            "value_scales",
            "need_kulisch",
        ],
        &overlay_inputs,
        &[
            (c"NQ", queries),
            (c"SCALE_BITS", scale.to_bits() as i32),
            (c"OVERLAY_MODE", 1),
        ],
        &[(
            "output",
            vec![1, INT8_HEADS, queries, INT8_HEAD],
            ctx.dtype_of(arrays[0]),
        )],
        [INT8_HEADS * 32, queries, 1],
        [32, 1, 1],
    )?;
    Ok((overlay[0], false))
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    ctx: &mut TranslationContext,
    name: &CStr,
    source: &str,
    input_names: &[&str],
    arrays: &[mlx::mlx_array],
    templates: &[(&CStr, i32)],
    specs: &[(&str, Vec<i32>, mlx::mlx_dtype)],
    grid: [i32; 3],
    group: [i32; 3],
) -> Result<Vec<mlx::mlx_array>, MlxError> {
    dispatch_with_header(
        ctx,
        name,
        source,
        "",
        input_names,
        arrays,
        templates,
        specs,
        grid,
        group,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_with_header(
    ctx: &mut TranslationContext,
    name: &CStr,
    source: &str,
    header: &str,
    input_names: &[&str],
    arrays: &[mlx::mlx_array],
    templates: &[(&CStr, i32)],
    specs: &[(&str, Vec<i32>, mlx::mlx_dtype)],
    grid: [i32; 3],
    group: [i32; 3],
) -> Result<Vec<mlx::mlx_array>, MlxError> {
    let output_names = specs.iter().map(|spec| spec.0).collect::<Vec<_>>();
    let kernel = crate::mlx::metal::cached_fast_metal_kernel(
        name,
        input_names,
        &output_names,
        source,
        header,
        true,
        false,
    )?;
    let config = unsafe { mlx::mlx_fast_metal_kernel_config_new() };
    let mut rc = unsafe {
        mlx::mlx_fast_metal_kernel_config_add_template_arg_dtype(config, c"T".as_ptr(), specs[0].2)
    };
    for &(name, value) in templates {
        rc |= unsafe {
            mlx::mlx_fast_metal_kernel_config_add_template_arg_int(config, name.as_ptr(), value)
        };
    }
    for (_, shape, dtype) in specs {
        rc |= unsafe {
            mlx::mlx_fast_metal_kernel_config_add_output_arg(
                config,
                shape.as_ptr(),
                shape.len(),
                *dtype,
            )
        };
    }
    rc |= unsafe { mlx::mlx_fast_metal_kernel_config_set_grid(config, grid[0], grid[1], grid[2]) };
    rc |= unsafe {
        mlx::mlx_fast_metal_kernel_config_set_thread_group(config, group[0], group[1], group[2])
    };
    let mut input = VectorArray::new();
    for &array in arrays {
        input.append(array);
    }
    let mut result = VectorArray::new();
    if rc == 0 {
        rc = unsafe {
            mlx::mlx_fast_metal_kernel_apply(
                result.as_mut_ptr(),
                kernel,
                input.as_raw(),
                config,
                ctx.stream(),
            )
        };
    }
    unsafe {
        mlx::mlx_fast_metal_kernel_config_free(config);
    }
    if rc != 0 || result.size() != specs.len() {
        return Err(format!(
            "PagedAttention: direct Metal dispatch failed (status {rc}); verify GPU limits and cache geometry"
        ));
    }
    Ok((0..specs.len()).map(|i| ctx.keep(result.get(i))).collect())
}

#[cfg(test)]
mod tests;
