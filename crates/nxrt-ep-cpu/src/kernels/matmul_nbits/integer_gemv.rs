use super::*;

/// Packed-nibble int4 GEMV/short-GEMM driver.
///
/// Mirrors [`int8_matmul`]'s structure -- one quantized activation per row,
/// column-parallel when the pool has workers the rows do not use -- but the
/// weight is the untouched ONNX packed tensor.
pub(super) fn int4_nibble_matmul(
    activations: &[f32],
    weight: &PackedNBitsView<'_>,
    result: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    block_size: usize,
) {
    let k_blocks = k.div_ceil(block_size);
    let padded_k = k_blocks * block_size;
    debug_assert_eq!(weight.values.len(), n * k_blocks * (block_size / 2));
    debug_assert_eq!(weight.scales.len(), n * k_blocks);

    if m == 1 {
        let prepared = int4_nibble::NibbleActivation::new(activations, padded_k, block_size);
        int4_nibble_row(
            &prepared, weight, result, k_blocks, block_size, padded_k, true,
        );
    } else {
        let parallel_columns =
            m < rayon::current_num_threads() && output_chunk_len(n, padded_k) < n;
        result
            .par_chunks_mut(n)
            .zip(activations.par_chunks_exact(k))
            .for_each(|(output, activation)| {
                let prepared = int4_nibble::NibbleActivation::new(activation, padded_k, block_size);
                int4_nibble_row(
                    &prepared,
                    weight,
                    output,
                    k_blocks,
                    block_size,
                    padded_k,
                    parallel_columns,
                );
            });
    }
}

pub(super) fn int4_nibble_row(
    prepared: &int4_nibble::NibbleActivation,
    weight: &PackedNBitsView<'_>,
    result: &mut [f32],
    k_blocks: usize,
    block_size: usize,
    padded_k: usize,
    parallel: bool,
) {
    let compute = |output_start: usize, outputs: &mut [f32]| {
        let outputs_len = outputs.len();
        int4_nibble::nibble_outputs(
            prepared,
            weight.values,
            weight.scales,
            weight.zero_points,
            output_start..output_start + outputs_len,
            outputs,
            k_blocks,
            block_size,
        );
    };
    if parallel && output_chunk_len(result.len(), padded_k) < result.len() {
        parallel_output_rows(result, padded_k, compute);
    } else {
        compute(0, result);
    }
}

pub(super) fn int8_matmul(
    activations: &[f32],
    weight: &Int8Weight,
    result: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    block_size: usize,
    dot_kernel: DotKernel,
) {
    let k_blocks = k.div_ceil(block_size);
    let padded_k = k_blocks * block_size;
    debug_assert_eq!(weight.values.len(), n * padded_k);
    debug_assert_eq!(weight.scales.len(), n * k_blocks);
    debug_assert_eq!(weight.block_sums.len(), n * k_blocks);

    if m == 1 {
        let (activation, activation_scales) =
            quantize_activation(activations, padded_k, block_size);
        int8_row(
            &activation,
            &activation_scales,
            weight,
            result,
            k_blocks,
            padded_k,
            block_size,
            dot_kernel,
            true,
        );
    } else {
        let parallel_columns =
            m < rayon::current_num_threads() && output_chunk_len(n, padded_k) < n;
        result
            .par_chunks_mut(n)
            .zip(activations.par_chunks_exact(k))
            .for_each(|(output, activation)| {
                let (activation, activation_scales) =
                    quantize_activation(activation, padded_k, block_size);
                int8_row(
                    &activation,
                    &activation_scales,
                    weight,
                    output,
                    k_blocks,
                    padded_k,
                    block_size,
                    dot_kernel,
                    parallel_columns,
                );
            });
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn int8_row(
    activation: &[u8],
    activation_scales: &[f32],
    weight: &Int8Weight,
    result: &mut [f32],
    k_blocks: usize,
    padded_k: usize,
    block_size: usize,
    dot_kernel: DotKernel,
    parallel: bool,
) {
    let compute = |output_start: usize, outputs: &mut [f32]| {
        for (offset, output) in outputs.iter_mut().enumerate() {
            let output_index = output_start + offset;
            let mut value = 0.0f32;
            let weight_row = &weight.values[output_index * padded_k..(output_index + 1) * padded_k];
            let block_sums =
                &weight.block_sums[output_index * k_blocks..(output_index + 1) * k_blocks];
            let weight_scales =
                &weight.scales[output_index * k_blocks..(output_index + 1) * k_blocks];
            for (block, &activation_scale) in activation_scales.iter().enumerate() {
                let start = block * block_size;
                let end = start + block_size;
                let unsigned_dot =
                    dot_u8_i8(&activation[start..end], &weight_row[start..end], dot_kernel);
                let signed_dot = unsigned_dot - 128 * block_sums[block];
                value += signed_dot as f32 * (activation_scale * weight_scales[block]);
            }
            *output = value;
        }
    };

    let chunk = output_chunk_len(result.len(), padded_k);
    if parallel && chunk < result.len() {
        parallel_output_rows(result, padded_k, compute);
    } else {
        compute(0, result);
    }
}

pub(super) fn dot_u8_i8(activation: &[u8], weight: &[i8], _kernel: DotKernel) -> i32 {
    debug_assert_eq!(activation.len(), weight.len());
    // Never issue an instruction this CPU does not implement, whatever the
    // caller asked for. See `DotKernel::clamped_to_host`.
    let _kernel = _kernel.clamped_to_host();
    #[cfg(target_arch = "x86_64")]
    {
        match _kernel {
            DotKernel::Avx2 => {
                // SAFETY: `clamped_to_host` confirmed AVX2 via CPUID.
                return unsafe { dot_u8_i8_avx2(activation, weight) };
            }
            DotKernel::AvxVnni => {
                // SAFETY: `clamped_to_host` confirmed AVX2+AVX-VNNI via CPUID.
                return unsafe { dot_u8_i8_avxvnni(activation, weight) };
            }
            DotKernel::Avx512Vnni => {
                // SAFETY: `clamped_to_host` confirmed AVX512F/BW/VNNI/VL via CPUID.
                return unsafe { dot_u8_i8_avx512vnni(activation, weight) };
            }
            DotKernel::Scalar => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match _kernel {
            DotKernel::Neon | DotKernel::NeonDot => {
                // SAFETY: NEON/AdvSIMD is baseline on aarch64; the `i8mm` fast
                // path inside is runtime-gated by `is_aarch64_feature_detected!`.
                return unsafe { dot_u8_i8_neon(activation, weight) };
            }
            DotKernel::Scalar => {}
        }
    }
    let mut sum = 0;
    let mut i = 0;
    while i + 16 <= activation.len() {
        let signed: [i16; 16] = std::array::from_fn(|j| weight[i + j] as i16);
        sum += super::super::integer_simd::dot_u8_i16(&activation[i..i + 16], &signed);
        i += 16;
    }
    sum + dot_u8_i8_scalar(&activation[i..], &weight[i..])
}

pub(super) fn dot_u8_i8_scalar(activation: &[u8], weight: &[i8]) -> i32 {
    activation
        .iter()
        .zip(weight)
        .map(|(&activation, &weight)| activation as i32 * weight as i32)
        .sum()
}

/// AVX2 (256-bit, **no** VNNI) exact `u8 x i8` dot for the pre-VNNI installed
/// base. Correctness is the hard part: `_mm256_maddubs_epi16` forms
/// `a0*b0 + a1*b1` per i16 lane with **signed saturation** to i16, and with
/// `a in [0,255]`, `b in [-128,127]` a two-product partial sum spans
/// `[-65280, +64770]`, which overflows i16 and saturates — diverging from the
/// scalar reference. To stay bit-exact we instead widen each 8-bit lane to
/// 16-bit (u8 zero-extends via `cvtepu8`, i8 sign-extends via `cvtepi8`) and use
/// `_mm256_madd_epi16`, which forms the same adjacent-pair products directly in
/// **32-bit** lanes with no saturating intermediate. Each product magnitude is
/// <= 32640 and a lane sum <= 65280, so the i32 accumulation never overflows and
/// equals the scalar i32 reduction exactly. Throughput is 16 elements/iter
/// (half of VNNI's 32) but still several times faster than scalar.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_u8_i8_avx2(activation: &[u8], weight: &[i8]) -> i32 {
    use std::arch::x86_64::*;

    let len = activation.len();
    let vector_len = len / 16 * 16;
    let mut accumulator = _mm256_setzero_si256();
    for index in (0..vector_len).step_by(16) {
        // SAFETY: index + 16 <= len over equal-length slices; loadu allows unaligned.
        let a8 = unsafe { _mm_loadu_si128(activation.as_ptr().add(index).cast()) };
        // SAFETY: index + 16 <= len over equal-length slices; loadu allows unaligned.
        let b8 = unsafe { _mm_loadu_si128(weight.as_ptr().add(index).cast()) };
        // Widen to 16-bit lanes so products stay exact (no saturating i16
        // maddubs intermediate): u8 zero-extends, i8 sign-extends.
        let a16 = _mm256_cvtepu8_epi16(a8);
        let b16 = _mm256_cvtepi8_epi16(b8);
        // madd_epi16 forms exact adjacent-pair products in i32 lanes.
        accumulator = _mm256_add_epi32(accumulator, _mm256_madd_epi16(a16, b16));
    }
    horizontal_sum_256(accumulator)
        + dot_u8_i8_scalar(&activation[vector_len..], &weight[vector_len..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni")]
pub(super) unsafe fn dot_u8_i8_avxvnni(activation: &[u8], weight: &[i8]) -> i32 {
    use std::arch::x86_64::*;

    let vector_len = activation.len() / 32 * 32;
    let mut accumulator = _mm256_setzero_si256();
    for index in (0..vector_len).step_by(32) {
        // SAFETY: index is within equal-length slices and loadu permits unaligned pointers.
        let a = unsafe { _mm256_loadu_si256(activation.as_ptr().add(index).cast()) };
        // SAFETY: index is within equal-length slices and loadu permits unaligned pointers.
        let b = unsafe { _mm256_loadu_si256(weight.as_ptr().add(index).cast()) };
        accumulator = _mm256_dpbusd_avx_epi32(accumulator, a, b);
    }
    horizontal_sum_256(accumulator)
        + dot_u8_i8_scalar(&activation[vector_len..], &weight[vector_len..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512vnni,avx512vl")]
pub(super) unsafe fn dot_u8_i8_avx512vnni(activation: &[u8], weight: &[i8]) -> i32 {
    use std::arch::x86_64::*;

    let len = activation.len();
    let wide_len = len / 64 * 64;
    let mut wide = _mm512_setzero_si512();
    for index in (0..wide_len).step_by(64) {
        // SAFETY: index + 64 <= len over equal-length slices; loadu allows unaligned.
        let a = unsafe { _mm512_loadu_si512(activation.as_ptr().add(index).cast()) };
        // SAFETY: index + 64 <= len over equal-length slices; loadu allows unaligned.
        let b = unsafe { _mm512_loadu_si512(weight.as_ptr().add(index).cast()) };
        wide = _mm512_dpbusd_epi32(wide, a, b);
    }
    let mut sum = _mm512_reduce_add_epi32(wide);

    // 256-bit VNNI remainder for a trailing 32-byte chunk, then scalar tail.
    let mut index = wide_len;
    if index + 32 <= len {
        // SAFETY: index + 32 <= len over equal-length slices; loadu allows unaligned.
        let a = unsafe { _mm256_loadu_si256(activation.as_ptr().add(index).cast()) };
        // SAFETY: index + 32 <= len over equal-length slices; loadu allows unaligned.
        let b = unsafe { _mm256_loadu_si256(weight.as_ptr().add(index).cast()) };
        sum += horizontal_sum_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), a, b));
        index += 32;
    }
    sum + dot_u8_i8_scalar(&activation[index..], &weight[index..])
}

#[cfg(target_arch = "x86_64")]
pub(super) fn horizontal_sum_256(value: std::arch::x86_64::__m256i) -> i32 {
    // SAFETY: __m256i and [i32; 8] are both 32-byte plain-data values.
    let lanes: [i32; 8] = unsafe { std::mem::transmute(value) };
    lanes.into_iter().sum()
}

/// ARM NEON exact `u8 x i8` dot for aarch64. Uses the widen-`vmlal` baseline,
/// which relies only on stable baseline AdvSIMD intrinsics (present on every
/// aarch64 CPU) and produces the same i32 sum as `dot_u8_i8_scalar` bit-for-bit.
///
/// A `dotprod`/`i8mm` fast path (`vusdotq_s32`) is intentionally NOT used: the
/// exact unsigned x signed primitive `vusdotq_s32` is still gated behind the
/// unstable `stdarch_neon_i8mm` feature on the stable toolchain, so it cannot be
/// called without nightly. The widen-`vmlal` baseline already replaces the slow
/// scalar fallback with wide SIMD on all ARM hardware; a `dotprod`/`i8mm` fast
/// path can be layered on later once the intrinsic stabilizes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_u8_i8_neon(activation: &[u8], weight: &[i8]) -> i32 {
    use std::arch::aarch64::*;

    let len = activation.len();
    let vector_len = len / 16 * 16;
    let mut accumulator = vdupq_n_s32(0);
    for index in (0..vector_len).step_by(16) {
        // SAFETY: index + 16 <= len over equal-length slices; loads are unaligned.
        let a = unsafe { vld1q_u8(activation.as_ptr().add(index)) };
        // SAFETY: index + 16 <= len over equal-length slices; loads are unaligned.
        let b = unsafe { vld1q_s8(weight.as_ptr().add(index)) };
        // Widen u8 -> i16 (zero-extend) and i8 -> i16 (sign-extend) for both
        // halves. Reinterpret the widened-unsigned lanes as signed i16: values
        // are <= 255 so they stay non-negative and the products are exact.
        let a_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(a)));
        let a_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(a)));
        let b_lo = vmovl_s8(vget_low_s8(b));
        let b_hi = vmovl_s8(vget_high_s8(b));
        // vmlal_s16 forms exact i32 products from the i16 halves and adds them
        // into the i32 accumulator (no saturating intermediate). With
        // `a in [0,255]`, `b in [-128,127]` each product magnitude is <= 32640,
        // so the i32 accumulation matches the scalar reduction exactly.
        accumulator = vmlal_s16(accumulator, vget_low_s16(a_lo), vget_low_s16(b_lo));
        accumulator = vmlal_s16(accumulator, vget_high_s16(a_lo), vget_high_s16(b_lo));
        accumulator = vmlal_s16(accumulator, vget_low_s16(a_hi), vget_low_s16(b_hi));
        accumulator = vmlal_s16(accumulator, vget_high_s16(a_hi), vget_high_s16(b_hi));
    }
    vaddvq_s32(accumulator) + dot_u8_i8_scalar(&activation[vector_len..], &weight[vector_len..])
}
