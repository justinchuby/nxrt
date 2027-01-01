use super::*;

pub(super) fn gemv_nk(
    activation: &[f32],
    weight_nk: &[f32],
    result: &mut [f32],
    k: usize,
    n: usize,
) {
    debug_assert_eq!(activation.len(), k);
    debug_assert_eq!(weight_nk.len(), n * k);
    debug_assert_eq!(result.len(), n);
    let compute = |output_start: usize, outputs: &mut [f32]| {
        let weights = &weight_nk[output_start * k..(output_start + outputs.len()) * k];
        for (output, weight) in outputs.iter_mut().zip(weights.chunks_exact(k)) {
            *output = dot_f32(activation, weight);
        }
    };
    let chunk = output_chunk_len(n, k);
    if chunk < n {
        parallel_output_rows(result, k, compute);
    } else {
        compute(0, result);
    }
}

/// Multiply-accumulate two `f32` slices.
///
/// Sixteen independent accumulators, for the same reason [`dot_u8_f32`] has
/// them: `f32` addition is not associative, so a plain `iter().map().sum()`
/// forces LLVM to keep one serial accumulator. The loop then cannot vectorize
/// and issues one FMA per FMA *latency* instead of one per issue slot, which is
/// an order of magnitude off. This is the whole cost of the production-default
/// int4 decode GEMV -- measured 5.3x-9.9x on llama/qwen projection shapes, at
/// identical memory traffic. Before this, that path achieved 3.8-4.0 GB/s
/// against a ~31-36 GB/s per-CCX ceiling: it was never bandwidth-bound, it was
/// waiting on a dependency chain.
///
/// Reassociating the sum is a change in rounding, not in precision class: the
/// compute type stays `f32` throughout, no operand is quantized, and the
/// pairwise-shaped partial sums are *more* accurate than the serial chain they
/// replace, not less. That is the same trade [`dot_u8_f32`] already makes on
/// the `accuracy_level = 0` 8-bit decode route.
#[inline]
pub(super) fn dot_f32(activation: &[f32], weight: &[f32]) -> f32 {
    debug_assert_eq!(weight.len(), activation.len());
    const LANES: usize = 16;
    let mut acc = [0.0f32; LANES];
    let (weight_chunks, weight_tail) = weight.as_chunks::<LANES>();
    let (activation_chunks, activation_tail) = activation.as_chunks::<LANES>();
    for (w, a) in weight_chunks.iter().zip(activation_chunks) {
        for lane in 0..LANES {
            acc[lane] += w[lane] * a[lane];
        }
    }
    let mut tail = 0.0f32;
    for (w, a) in weight_tail.iter().zip(activation_tail) {
        tail += *w * *a;
    }
    tail + acc.iter().sum::<f32>()
}

/// Multiply-accumulate a `u8` weight slice against an `f32` activation slice.
///
/// Uses sixteen independent accumulators so LLVM can vectorize the widening
/// `u8 -> f32` FMA (a plain `iter().map().sum()` keeps a single serial `f32`
/// reduction chain and stays scalar, which dominates 8-bit decode).
#[inline]
pub(super) fn dot_u8_f32(weight: &[u8], activation: &[f32]) -> f32 {
    debug_assert_eq!(weight.len(), activation.len());
    const LANES: usize = 16;
    let mut acc = [0.0f32; LANES];
    let (weight_chunks, weight_tail) = weight.as_chunks::<LANES>();
    let (activation_chunks, activation_tail) = activation.as_chunks::<LANES>();
    for (w, a) in weight_chunks.iter().zip(activation_chunks) {
        for lane in 0..LANES {
            acc[lane] += w[lane] as f32 * a[lane];
        }
    }
    let mut tail = 0.0f32;
    for (w, a) in weight_tail.iter().zip(activation_tail) {
        tail += *w as f32 * *a;
    }
    tail + acc.iter().sum::<f32>()
}

/// 8-bit decode GEMV that dequantizes a dense `u8` `[N, K]` weight on the fly.
///
/// Computes, for each output row, `sum_block scale * (w . a) - (scale*zp) *
/// sum(a)`, which is algebraically the dequantized `sum((w - zp) * scale * a)`
/// but keeps the weight at one byte per element (4x less memory traffic than a
/// fully expanded `f32` weight) and the activations in `f32` (full precision).
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_nk_u8(
    activation: &[f32],
    values: &[u8],
    scales: &[f32],
    scaled_zero_points: &[f32],
    result: &mut [f32],
    k: usize,
    n: usize,
    block_size: usize,
) {
    debug_assert_eq!(activation.len(), k);
    debug_assert_eq!(values.len(), n * k);
    debug_assert_eq!(result.len(), n);
    let k_blocks = k.div_ceil(block_size);
    debug_assert_eq!(scales.len(), n * k_blocks);
    debug_assert_eq!(scaled_zero_points.len(), n * k_blocks);
    // Per-block activation sums are shared across every output row, so compute
    // them once rather than N times inside the row loop.
    let mut block_activation_sums = vec![0.0f32; k_blocks];
    for (block, sum) in block_activation_sums.iter_mut().enumerate() {
        let start = block * block_size;
        let end = (start + block_size).min(k);
        *sum = activation[start..end].iter().sum();
    }
    let compute = |output_start: usize, outputs: &mut [f32]| {
        for (index, output) in outputs.iter_mut().enumerate() {
            let row = output_start + index;
            let weights = &values[row * k..row * k + k];
            let scale_row = &scales[row * k_blocks..row * k_blocks + k_blocks];
            let zp_row = &scaled_zero_points[row * k_blocks..row * k_blocks + k_blocks];
            let mut acc = 0.0f32;
            for block in 0..k_blocks {
                let start = block * block_size;
                let end = (start + block_size).min(k);
                let dot = dot_u8_f32(&weights[start..end], &activation[start..end]);
                acc += scale_row[block] * dot - zp_row[block] * block_activation_sums[block];
            }
            *output = acc;
        }
    };
    let chunk = output_chunk_len(n, k);
    if chunk < n {
        parallel_output_rows(result, k, compute);
    } else {
        compute(0, result);
    }
}

/// Whether the model has opted out of full-precision activations.
///
/// ONNX's `accuracy_level` on `MatMulNBits` names the *compute* type:
/// `0` (unset) and `1` mean fp32, `2` fp16, `3` bf16, `4` int8. Anything that
/// quantizes the activation before reducing is therefore only legal at `>= 2`;
/// at `0`/`1` the kernel owes the caller an fp32 reduction.
///
/// The int8 SDOT routes above already gate on `accuracy_level == 4`. The
/// int16-activation GEMV is more accurate than those but still short of fp32,
/// so it lands at `>= 2` rather than being unconditional.
///
/// To be precise about *why* `>= 2` and not `== 4`: the justification is not
/// "int16 is at least as accurate as the fp16 that level 2 names". It is not,
/// necessarily -- int16 here is per-block *fixed point* whose scale is set by
/// the block maximum, so for a block with one outlier it can resolve the small
/// values worse than fp16's floating point would. The justification is that
/// levels 2/3/4 are the levels at which the model has explicitly given up fp32,
/// and int16 is strictly more accurate than the int8 that level 4 already
/// permits. Level 0/1 is where the guarantee actually matters, and there the
/// answer is unambiguous: fp32.
///
/// # Why this is not a free 12%
///
/// Measured on this repo's A/B harness, `MatMulNBits` bits=8, block_size=32,
/// M=1, 8 threads, versus ONNX Runtime 1.27 on the same host (max absolute
/// deviation from a float64 oracle over the whole output row):
///
/// | K=N  | int16 act | fp32 act | ORT   | int16 speed |
/// |------|-----------|----------|-------|-------------|
/// | 1024 | 1.9e-3    | 2.3e-5   | --    | +6.5%       |
/// | 3584 | 6.0e-3    | 1.1e-4   | 1.2e-4| +12%        |
/// | 4096 | 6.4e-3    | 9.2e-5   | --    | +18%        |
///
/// The fp32-activation path tracks ORT's own error almost exactly; the int16
/// path is ~55x worse and fails the harness's default f32 parity gate
/// (`1e-4 + 1e-3 * |y|`) on every one of those shapes. Buying 6-18% with 55x
/// of the output's accuracy is not a trade this kernel may make on a model's
/// behalf when the model asked for fp32 -- especially at M=1 decode, where the
/// consumer is an argmax over near-ties (the same failure mode that makes
/// ORT's int8 path flip qwen3's token 1479 -> 3988).
///
/// The fp32 path is still 4.3x faster than ORT at K=N=3584, so gating this
/// costs no *honest* win.
pub(super) fn reduced_precision_activation_allowed(accuracy_level: i64) -> bool {
    accuracy_level >= 2
}

/// Quantize one K-block of `f32` activations to symmetric int16 with a single
/// per-block scale, returning that scale.
///
/// int16 (15 usable magnitude bits per block) preserves qwen3's massive
/// activation channels far better than int8 (7 bits), which is what keeps the
/// correct fp32 token. The scale is `amax / 32767`; a block of all zeros maps to
/// scale 0 and all-zero codes.
pub(super) fn quantize_block_i16(activation: &[f32], out: &mut [i16]) -> f32 {
    debug_assert_eq!(activation.len(), out.len());
    crate::kernels::simd_quant::quantize_block_i16(activation, out)
}

/// Activation quantization granularity (elements per int16 scale) for the 8-bit
/// int16-activation decode path. 32 nests inside typical 128-element weight
/// blocks and confines massive activation channels to narrow groups.
pub(super) const ACTIVATION_QUANT_GROUP: usize = 32;

/// 8-bit decode GEMV with an int16-quantized activation (fast path).
///
/// Quantizes the activation to int16 in groups of [`activation_quant_group`]
/// (nested inside each weight block), then for each output row/block computes
/// `weight_scale * sum_group act_scale * (w_i16 . a_i16) - (weight_scale*zp) *
/// sum(a)`. The `w . a` term uses a SIMD grouped block dot ([`block_dot_u8_i16`],
/// one horizontal reduction per weight block); the zero-point term keeps the
/// exact `f32` block activation sum, so only the weight*activation product
/// carries int16 rounding (well within the fp32 token's margin). Algebraically
/// the same affine dequant as [`gemv_nk_u8`], with int16 activations.
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_nk_u8_i16(
    activation: &[f32],
    values: &[u8],
    scales: &[f32],
    scaled_zero_points: &[f32],
    result: &mut [f32],
    k: usize,
    n: usize,
    block_size: usize,
) {
    debug_assert_eq!(activation.len(), k);
    debug_assert_eq!(values.len(), n * k);
    debug_assert_eq!(result.len(), n);
    let k_blocks = k.div_ceil(block_size);
    debug_assert_eq!(scales.len(), n * k_blocks);
    debug_assert_eq!(scaled_zero_points.len(), n * k_blocks);
    let group = ACTIVATION_QUANT_GROUP.min(block_size.max(1));
    let k_groups = k.div_ceil(group);

    // Quantize the activation once (shared across every output row): per-group
    // int16 codes + scales for the product term, plus the exact f32 per-block
    // sum for the zero-point term.
    let mut quantized = vec![0i16; k];
    let mut group_scales = vec![0.0f32; k_groups];
    let mut block_activation_sums = vec![0.0f32; k_blocks];
    // These index parallel activation and output arrays by the shared group.
    #[allow(clippy::needless_range_loop)]
    for grp in 0..k_groups {
        let start = grp * group;
        let end = (start + group).min(k);
        group_scales[grp] = quantize_block_i16(&activation[start..end], &mut quantized[start..end]);
    }
    // These index parallel activation and output arrays by the shared block.
    #[allow(clippy::needless_range_loop)]
    for block in 0..k_blocks {
        let start = block * block_size;
        let end = (start + block_size).min(k);
        block_activation_sums[block] = activation[start..end].iter().sum();
    }

    let compute = |output_start: usize, outputs: &mut [f32]| {
        for (index, output) in outputs.iter_mut().enumerate() {
            let row = output_start + index;
            let weights = &values[row * k..row * k + k];
            let scale_row = &scales[row * k_blocks..row * k_blocks + k_blocks];
            let zp_row = &scaled_zero_points[row * k_blocks..row * k_blocks + k_blocks];
            let mut acc = 0.0f32;
            for block in 0..k_blocks {
                let block_start = block * block_size;
                let block_end = (block_start + block_size).min(k);
                let first_group = block_start / group;
                let last_group = (block_end - 1) / group;
                let block_partial = block_dot_u8_i16(
                    &weights[block_start..block_end],
                    &quantized[block_start..block_end],
                    &group_scales[first_group..=last_group],
                    group,
                );
                acc +=
                    scale_row[block] * block_partial - zp_row[block] * block_activation_sums[block];
            }
            *output = acc;
        }
    };
    let chunk = output_chunk_len(n, k);
    if chunk < n {
        parallel_output_rows(result, k, compute);
    } else {
        compute(0, result);
    }
}

/// Weighted sum over activation-quant groups of a single weight block:
/// `sum_group group_scale * (w_u8 . a_i16)`.
///
/// The caller multiplies the result by the block's weight scale (constant across
/// the block) and applies the zero-point term. Each group carries its own int16
/// activation scale (finer than the weight block to confine massive-activation
/// coarsening), but the products accumulate into a single running sum with **one**
/// horizontal reduction per block -- so a fine group costs only an extra cheap
/// vector scale-add, not an extra reduction.
#[inline]
pub(super) fn block_dot_u8_i16(
    weights: &[u8],
    activation: &[i16],
    group_scales: &[f32],
    group: usize,
) -> f32 {
    debug_assert_eq!(weights.len(), activation.len());
    #[cfg(target_arch = "x86_64")]
    {
        if have_avx512bw() {
            // SAFETY: have_avx512bw confirmed AVX-512BW/F support at runtime.
            return unsafe { block_dot_u8_i16_avx512bw(weights, activation, group_scales, group) };
        }
        if have_avx2() {
            // SAFETY: have_avx2 confirmed AVX2 support at runtime.
            return unsafe { block_dot_u8_i16_avx2(weights, activation, group_scales, group) };
        }
    }
    block_dot_u8_i16_baseline(weights, activation, group_scales, group)
}

pub(super) fn block_dot_u8_i16_baseline(
    weights: &[u8],
    activation: &[i16],
    group_scales: &[f32],
    group: usize,
) -> f32 {
    let mut acc = 0.0f32;
    for (group_index, chunk) in weights.chunks(group).enumerate() {
        let start = group_index * group;
        let dot =
            super::super::integer_simd::dot_u8_i16(chunk, &activation[start..start + chunk.len()]);
        acc += group_scales[group_index] * dot as f32;
    }
    acc
}

/// AVX2 grouped block dot: `u8 x i16 -> i32` via `_mm256_madd_epi16`, converted
/// to f32 and scaled per group into one f32x8 accumulator (single reduction).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn block_dot_u8_i16_avx2(
    weights: &[u8],
    activation: &[i16],
    group_scales: &[f32],
    group: usize,
) -> f32 {
    use std::arch::x86_64::*;

    let len = weights.len();
    let mut acc = _mm256_setzero_ps();
    let mut scalar_tail = 0.0f32;
    let mut position = 0usize;
    let mut group_index = 0usize;
    while position < len {
        let group_end = (position + group).min(len);
        let group_scale = group_scales[group_index];
        let mut group_acc = _mm256_setzero_si256();
        let mut inner = position;
        while inner + 16 <= group_end {
            // SAFETY: inner + 16 <= group_end <= len; loadu permits unaligned loads.
            let weight_bytes = unsafe { _mm_loadu_si128(weights.as_ptr().add(inner).cast()) };
            let weight_i16 = _mm256_cvtepu8_epi16(weight_bytes);
            // SAFETY: 16 i16 = 32 bytes within the equal-length activation slice.
            let activation_i16 =
                unsafe { _mm256_loadu_si256(activation.as_ptr().add(inner).cast()) };
            group_acc = _mm256_add_epi32(group_acc, _mm256_madd_epi16(weight_i16, activation_i16));
            inner += 16;
        }
        // Scale this group's partial into the block f32 accumulator (mul+add,
        // mirroring the int4 path -- no FMA feature dependency).
        acc = _mm256_add_ps(
            acc,
            _mm256_mul_ps(_mm256_cvtepi32_ps(group_acc), _mm256_set1_ps(group_scale)),
        );
        // Non-multiple-of-16 remainder (only the final partial K block/group).
        if inner < group_end {
            let dot = dot_u8_i16_scalar(&weights[inner..group_end], &activation[inner..group_end]);
            scalar_tail += group_scale * dot as f32;
        }
        position = group_end;
        group_index += 1;
    }
    horizontal_sum_f32_256(acc) + scalar_tail
}

/// AVX-512BW grouped block dot: `u8 x i16 -> i32` via `_mm512_madd_epi16` over
/// 32 int16 lanes per step, converted to f32 and scaled per group into one
/// f32x16 accumulator (single reduction per block). Mirrors the AVX2 path's
/// structure exactly -- one running f32 accumulator, one horizontal reduction,
/// same group=32 int16 quantization -- so it keeps the fp32-correct argmax the
/// int16 activation path exists to protect, at double the vector width. A
/// 16-wide (`_mm256_madd_epi16`) step then scalar handle non-multiple-of-32
/// group tails.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub(super) unsafe fn block_dot_u8_i16_avx512bw(
    weights: &[u8],
    activation: &[i16],
    group_scales: &[f32],
    group: usize,
) -> f32 {
    use std::arch::x86_64::*;

    let len = weights.len();
    let mut acc = _mm512_setzero_ps();
    let mut scalar_tail = 0.0f32;
    let mut position = 0usize;
    let mut group_index = 0usize;
    while position < len {
        let group_end = (position + group).min(len);
        let group_scale = group_scales[group_index];
        let mut group_acc = _mm512_setzero_si512();
        let mut inner = position;
        while inner + 32 <= group_end {
            // SAFETY: inner + 32 <= group_end <= len; loadu permits unaligned loads.
            let weight_bytes = unsafe { _mm256_loadu_si256(weights.as_ptr().add(inner).cast()) };
            let weight_i16 = _mm512_cvtepu8_epi16(weight_bytes);
            // SAFETY: 32 i16 = 64 bytes within the equal-length activation slice.
            let activation_i16 =
                unsafe { _mm512_loadu_si512(activation.as_ptr().add(inner).cast()) };
            group_acc = _mm512_add_epi32(group_acc, _mm512_madd_epi16(weight_i16, activation_i16));
            inner += 32;
        }
        // Fold this group's partial into the block f32 accumulator (mul+add,
        // matching the AVX2/scalar structure -- no FMA feature dependency).
        acc = _mm512_add_ps(
            acc,
            _mm512_mul_ps(_mm512_cvtepi32_ps(group_acc), _mm512_set1_ps(group_scale)),
        );
        // 16-wide AVX2 step for a 16..31 int16 remainder, then a scalar tail.
        if inner + 16 <= group_end {
            // SAFETY: inner + 16 <= group_end <= len; loadu permits unaligned loads.
            let weight_bytes = unsafe { _mm_loadu_si128(weights.as_ptr().add(inner).cast()) };
            let weight_i16 = _mm256_cvtepu8_epi16(weight_bytes);
            // SAFETY: 16 i16 = 32 bytes within the equal-length activation slice.
            let activation_i16 =
                unsafe { _mm256_loadu_si256(activation.as_ptr().add(inner).cast()) };
            let partial = _mm256_madd_epi16(weight_i16, activation_i16);
            let dot = horizontal_sum_256(partial);
            scalar_tail += group_scale * dot as f32;
            inner += 16;
        }
        if inner < group_end {
            let dot = dot_u8_i16_scalar(&weights[inner..group_end], &activation[inner..group_end]);
            scalar_tail += group_scale * dot as f32;
        }
        position = group_end;
        group_index += 1;
    }
    horizontal_sum_f32_512(acc) + scalar_tail
}

/// Horizontal sum of a 16-lane f32 vector.
#[cfg(target_arch = "x86_64")]
pub(super) fn horizontal_sum_f32_512(value: std::arch::x86_64::__m512) -> f32 {
    // SAFETY: __m512 and [f32; 16] are both 64-byte plain-data values.
    let lanes: [f32; 16] = unsafe { std::mem::transmute(value) };
    lanes.into_iter().sum()
}

/// accumulating in `i32`. Backs the scalar remainder of the grouped block dot.
///
/// A block is at most `block_size` (<= a few hundred) elements with weights in
/// `0..=255` and activations in `-32767..=32767`, so the widest partial sum
/// (`block_size * 255 * 32767`) stays well inside `i32`.
#[cfg(target_arch = "x86_64")]
pub(super) fn dot_u8_i16_scalar(weight: &[u8], activation: &[i16]) -> i32 {
    debug_assert_eq!(weight.len(), activation.len());
    weight
        .iter()
        .zip(activation)
        .map(|(&w, &a)| w as i32 * a as i32)
        .sum()
}

/// Runtime AVX2 detection cached for the int16 decode dot product.
#[cfg(target_arch = "x86_64")]
pub(super) fn have_avx2() -> bool {
    static AVX2: OnceLock<bool> = OnceLock::new();
    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Runtime AVX-512BW/F detection cached for the 512-bit int16 decode dot.
#[cfg(target_arch = "x86_64")]
pub(super) fn have_avx512bw() -> bool {
    static AVX512BW: OnceLock<bool> = OnceLock::new();
    *AVX512BW.get_or_init(crate::isa::avx512bw)
}

pub(super) const MIN_PARALLEL_DOT_PRODUCTS_PER_TASK: usize = 32 * 1024;

pub(super) const MIN_PARALLEL_DOT_PRODUCTS_PER_THREAD: usize = 8 * 1024;

pub(super) const MANY_THREAD_DOT_PRODUCTS_PER_THREAD: usize = 64 * 1024;

pub(super) const MIN_OUTPUTS_PER_TASK: usize = 16;

pub(super) const MANY_THREAD_CUTOFF: usize = 48;
