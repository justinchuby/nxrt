use super::*;

/// Compute one int4 output row (`m=1` decode). For the SIMD kernels
/// (`AvxVnni`/`Avx512Vnni`) `activation` MUST be in the deinterleaved layout of
/// [`deinterleave_activation_int4`]; the `Scalar` kernel takes natural order.
/// `act_sum8` is the precomputed per-block activation zero-point correction
/// (see [`activation_block_sums8`]); it is consumed only by the AVX-512 kernel
/// and may be empty for the others. [`int4_matmul_m1`] selects the right layout
/// and precomputation for the chosen kernel.
pub(super) fn int4_dot_row(
    activation: &[i8],
    packed_weight: &[u8],
    scales: &[f32],
    activation_scales: &[f32],
    act_sum8: &[i32],
    block_size: usize,
    _kernel: DotKernel,
) -> f32 {
    // This dispatcher cannot clamp: the caller has already laid the activation
    // out for `_kernel` specifically, so answering with a different kernel would
    // decode the wrong layout. `uses_vnni_int4_direct` -- the only gate that
    // routes anything here -- already requires `is_runnable_here`, so an
    // unrunnable kernel never reaches this function; assert that rather than
    // leave it to provenance. This is a per-row check on a K-length dot: a
    // cached relaxed load and a bit test.
    debug_assert!(
        _kernel.is_runnable_here(),
        "int4_dot_row reached with a kernel this host cannot execute"
    );
    #[cfg(target_arch = "x86_64")]
    {
        match _kernel {
            // Avx2 never reaches int4_matmul_m1 (gated to the int8 route by
            // `uses_vnni_int4_direct`); if it ever did, `use_simd` is false so
            // the activation is in natural order and the scalar reference below
            // is the correct decode.
            DotKernel::Avx2 => {}
            DotKernel::AvxVnni => {
                // SAFETY: selected_dot_kernel checked AVX2 and AVX-VNNI.
                return unsafe {
                    int4_dot_row_avxvnni(activation, packed_weight, scales, activation_scales)
                };
            }
            DotKernel::Avx512Vnni => {
                // SAFETY: selected_dot_kernel checked AVX2, AVX512-VNNI, and AVX512VL.
                return unsafe {
                    int4_dot_row_avx512vnni(
                        activation,
                        packed_weight,
                        scales,
                        activation_scales,
                        act_sum8,
                    )
                };
            }
            DotKernel::Scalar => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(_kernel, DotKernel::NeonDot) {
            // SAFETY: selected_dot_kernel checked FEAT_DotProd and the caller
            // provides block_size as a multiple of 32.
            return unsafe {
                int4_dot_row_neon_dot(
                    activation,
                    packed_weight,
                    scales,
                    activation_scales,
                    block_size,
                )
            };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = act_sum8;
    int4_dot_row_scalar_block(
        activation,
        packed_weight,
        scales,
        activation_scales,
        block_size,
    )
}

#[allow(dead_code)]
pub(super) fn int4_dot_row_scalar(
    activation: &[i8],
    packed_weight: &[u8],
    scales: &[f32],
    activation_scales: &[f32],
) -> f32 {
    int4_dot_row_scalar_block(activation, packed_weight, scales, activation_scales, 32)
}

pub(super) fn int4_dot_row_scalar_block(
    activation: &[i8],
    packed_weight: &[u8],
    scales: &[f32],
    activation_scales: &[f32],
    block_size: usize,
) -> f32 {
    debug_assert_eq!(activation.len(), scales.len() * block_size);
    debug_assert_eq!(packed_weight.len(), scales.len() * (block_size / 2));
    debug_assert_eq!(activation_scales.len(), scales.len());
    let mut value = 0.0f32;
    for (block, &scale) in scales.iter().enumerate() {
        let activation = &activation[block * block_size..(block + 1) * block_size];
        let packed = &packed_weight[block * (block_size / 2)..(block + 1) * (block_size / 2)];
        let mut dot = 0i32;
        for (pair, &byte) in packed.iter().enumerate() {
            dot += activation[pair * 2] as i32 * (i32::from(byte & 0x0f) - 8);
            dot += activation[pair * 2 + 1] as i32 * (i32::from(byte >> 4) - 8);
        }
        value += dot as f32 * (scale * activation_scales[block]);
    }
    value
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn int4_dot_row_neon_dot(
    activation: &[i8],
    packed_weight: &[u8],
    scales: &[f32],
    activation_scales: &[f32],
    block_size: usize,
) -> f32 {
    use std::arch::aarch64::*;

    debug_assert!(block_size.is_multiple_of(32));
    debug_assert_eq!(activation.len(), scales.len() * block_size);
    debug_assert_eq!(packed_weight.len(), scales.len() * (block_size / 2));
    debug_assert_eq!(activation_scales.len(), scales.len());

    let low_mask = vdupq_n_u8(0x0f);
    let zp = vdupq_n_s8(8);
    let mut value = 0.0f32;
    for (block, &scale) in scales.iter().enumerate() {
        let mut block_acc = vdupq_n_s32(0);
        let activation_base = block * block_size;
        let packed_base = block * (block_size / 2);
        for sub in 0..(block_size / 32) {
            // SAFETY: slice lengths are validated above; each sub-block owns
            // 16 packed bytes and 32 activation bytes.
            let packed_ptr = unsafe { packed_weight.as_ptr().add(packed_base + sub * 16) };
            let act_ptr = unsafe { activation.as_ptr().add(activation_base + sub * 32) };

            // SAFETY: pointers above are in bounds for one vector load.
            let packed = unsafe { vld1q_u8(packed_ptr) };
            let low = vandq_u8(packed, low_mask);
            let high = vshrq_n_u8::<4>(packed);
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(low, high)), zp);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(low, high)), zp);
            // SAFETY: pointers above are in bounds for two vector loads.
            let a0 = unsafe { vld1q_s8(act_ptr) };
            let a1 = unsafe { vld1q_s8(act_ptr.add(16)) };
            block_acc = unsafe { sdot_i8x16(block_acc, a0, w0) };
            block_acc = unsafe { sdot_i8x16(block_acc, a1, w1) };
        }
        let block_dot = vaddvq_s32(block_acc);
        value += block_dot as f32 * (scale * activation_scales[block]);
    }
    value
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn sdot_i8x16(
    acc: std::arch::aarch64::int32x4_t,
    lhs: std::arch::aarch64::int8x16_t,
    rhs: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    let mut out = acc;
    // SAFETY: `sdot` is available because callers are `target_feature =
    // "dotprod"` and runtime-gated by `is_aarch64_feature_detected!("dotprod")`.
    unsafe {
        std::arch::asm!(
            "sdot {out:v}.4s, {lhs:v}.16b, {rhs:v}.16b",
            out = inout(vreg) out,
            lhs = in(vreg) lhs,
            rhs = in(vreg) rhs,
            options(nostack, nomem, preserves_flags)
        );
    }
    out
}

/// 256-bit VNNI int4 block dot. `activation` MUST be in the deinterleaved
/// layout produced by [`deinterleave_activation_int4`] (per 32-wide block: the
/// 16 even-index activations, then the 16 odd-index ones). That lets the weight
/// unpack keep the low nibbles (natural weights `2i`) in lanes 0..16 and the
/// high nibbles (`2i+1`) in lanes 16..32 without an `unpacklo/unpackhi`
/// deinterleave per block: the matching activation permutation is done once per
/// matmul instead of once per output row. The numeric result is bit-identical
/// to the natural-order kernel (same integer products, same reduction order).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn int4_dot_row_avxvnni(
    activation: &[i8],
    packed_weight: &[u8],
    scales: &[f32],
    activation_scales: &[f32],
) -> f32 {
    use std::arch::x86_64::*;

    // Two independent f32 accumulators break the loop-carried `add_ps` latency
    // chain (mirrors the 512-bit kernel); the two partials are summed at the end.
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let low_mask = _mm_set1_epi8(0x0f);
    let zero_point = _mm256_set1_epi8(8);
    let block_scaled = |block: usize| -> __m256 {
        // SAFETY: each scale corresponds to 32 activation bytes and 16 packed bytes.
        let packed = unsafe { _mm_loadu_si128(packed_weight.as_ptr().add(block * 16).cast()) };
        let low = _mm_and_si128(packed, low_mask);
        let high = _mm_and_si128(_mm_srli_epi16(packed, 4), low_mask);
        // Low nibbles (weights 2i) stay in lanes 0..16, high nibbles (2i+1) in
        // lanes 16..32; the deinterleaved activation load below matches this.
        let weight = _mm256_sub_epi8(_mm256_set_m128i(high, low), zero_point);
        // SAFETY: each block has 32 activation bytes, including zero padding.
        let activation = unsafe { _mm256_loadu_si256(activation.as_ptr().add(block * 32).cast()) };
        let absolute_weight = _mm256_sign_epi8(weight, weight);
        let signed_activation = _mm256_sign_epi8(activation, weight);
        let dot =
            _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), absolute_weight, signed_activation);
        let block_scale = scales[block] * activation_scales[block];
        _mm256_mul_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(block_scale))
    };
    let block_count = scales.len();
    let mut block = 0usize;
    while block + 2 <= block_count {
        acc0 = _mm256_add_ps(acc0, block_scaled(block));
        acc1 = _mm256_add_ps(acc1, block_scaled(block + 1));
        block += 2;
    }
    if block < block_count {
        acc0 = _mm256_add_ps(acc0, block_scaled(block));
    }
    horizontal_sum_f32_256(_mm256_add_ps(acc0, acc1))
}

/// 512-bit VNNI int4 block dot. Each int4 block is 32 int8 activations / 16
/// packed nibbles, so two blocks (64 weights) are fused into one 512-bit
/// `_mm512_dpbusd_epi32`. Rather than the 256-bit path's `sign_epi8` trick
/// (unavailable at 512-bit), the raw *unsigned* nibbles (0..15) drive `dpbusd`
/// directly and the `-8` zero-point is corrected once per pair via a second
/// `dpbusd` against all-ones (the exact per-lane activation sum) shifted left by
/// 3: `sum((nibble-8)*a) = sum(nibble*a) - 8*sum(a)`.
///
/// `activation` MUST be in the deinterleaved layout produced by
/// [`deinterleave_activation_int4`]: per 32-wide block the 16 even-index
/// activations then the 16 odd-index ones. This removes the per-block
/// `unpacklo/unpackhi` nibble deinterleave that dominated the (unpack-bound)
/// int4 decode. Instead the weights stay in low-then-high nibble order and the
/// two blocks of a pair are unpacked from a single 32-byte `_mm256_loadu_si256`
/// with one `_mm512_permutex2var_epi64` that assembles the four 128-bit halves
/// `[b0_low, b0_high, b1_low, b1_high]` — matching the deinterleaved activation
/// load — replacing four `unpack` + two cross-lane inserts per pair. The
/// activation permutation is amortized once per matmul over all N output rows.
///
/// The 16 int32 lanes split into the even block (0..8) and odd block (8..16); a
/// per-lane scale vector folds both into one f32x16 accumulator with a single
/// horizontal reduction. An odd trailing block uses the same unsigned-nibble
/// scheme at 256-bit. Each block's dot is an exact integer inside f32's 2^24
/// range; the result is bit-identical to the natural-order kernel (same integer
/// products and reduction order) and matches the scalar reference to a few ULP
/// (only the cross-block f32 accumulation order differs, as before).
/// Scaled f32x16 contribution of one *pair* of int4 blocks (`b0`, `b0+1`) for
/// the 512-bit VNNI kernel: the exact integer dot of each block (unsigned nibble
/// `dpbusd` minus the `8*sum(act)` zero-point correction) converted to f32 and
/// multiplied by its combined `weight_scale * activation_scale`. Lanes 0..8 hold
/// block `b0`, lanes 8..16 hold block `b0+1`. Factored out so [`int4_dot_row_avx512vnni`]
/// can run several of these into independent accumulators, breaking the
/// loop-carried `add_ps` latency chain (the reduction was latency-bound, not
/// throughput-bound). The integer products are identical to the inlined form; only
/// the cross-pair f32 accumulation order differs, exactly as before.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni,avx512vl")]
#[inline]
pub(super) unsafe fn int4_pair_scaled_avx512(
    activation: &[i8],
    packed_weight: &[u8],
    scales: &[f32],
    activation_scales: &[f32],
    act_sum8: &[i32],
    b0: usize,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;

    let low_mask256 = _mm256_set1_epi8(0x0f);
    // Assemble weight512 128-bit lanes [b0_low, b0_high, b1_low, b1_high] from
    // low256=[b0_low,b1_low] (64-bit words 0,1,2,3) and high256=[b0_high,b1_high]
    // (words 0,1,2,3 selected as 8..11). Index order is lane0..lane7.
    let perm_idx = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    let b1 = b0 + 1;
    // SAFETY: two contiguous blocks own 32 packed bytes.
    let packed = unsafe { _mm256_loadu_si256(packed_weight.as_ptr().add(b0 * 16).cast()) };
    let low = _mm256_and_si256(packed, low_mask256);
    let high = _mm256_and_si256(_mm256_srli_epi16(packed, 4), low_mask256);
    let weight = _mm512_permutex2var_epi64(
        _mm512_castsi256_si512(low),
        perm_idx,
        _mm512_castsi256_si512(high),
    );
    // SAFETY: two contiguous deinterleaved blocks own 64 activation bytes
    // (including zero padding).
    let act = unsafe { _mm512_loadu_si512(activation.as_ptr().add(b0 * 32).cast()) };
    let wdot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), weight, act);
    // The `8*sum(act)` zero-point correction is activation-only and identical for
    // every N column, so it was precomputed once (already `<< 3`) in the exact
    // `dpbusd(ones, act)` lane layout — load it instead of issuing a second
    // `dpbusd` per column. Integer result is unchanged. Lanes 0..8 = block b0,
    // lanes 8..16 = block b1 (16 contiguous i32 starting at `b0 * 8`).
    // SAFETY: `act_sum8` has 8 lanes per block; the pair owns 16 in range.
    let asum8 = unsafe { _mm512_loadu_si512(act_sum8.as_ptr().add(b0 * 8).cast()) };
    let dot = _mm512_sub_epi32(wdot, asum8);
    let s0 = scales[b0] * activation_scales[b0];
    let s1 = scales[b1] * activation_scales[b1];
    // Lanes 0..8 carry block b0's scale, lanes 8..16 carry block b1's.
    let scale_vec = _mm512_set_ps(
        s1, s1, s1, s1, s1, s1, s1, s1, s0, s0, s0, s0, s0, s0, s0, s0,
    );
    _mm512_mul_ps(_mm512_cvtepi32_ps(dot), scale_vec)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni,avx512vl")]
pub(super) unsafe fn int4_dot_row_avx512vnni(
    activation: &[i8],
    packed_weight: &[u8],
    scales: &[f32],
    activation_scales: &[f32],
    act_sum8: &[i32],
) -> f32 {
    use std::arch::x86_64::*;

    let low_mask = _mm_set1_epi8(0x0f);

    // Unsigned nibble weights (0..15) for one block in low-then-high layout
    // (`lanes 0..16 = low(byte b)`, `lanes 16..32 = high(byte b)`), matching the
    // deinterleaved activation load. Used for the odd trailing block; the main
    // loop unpacks two blocks at once. The `-8` zero point is applied afterwards.
    let block_weight = |block: usize| -> __m256i {
        // SAFETY: each block owns 16 packed bytes.
        let packed = unsafe { _mm_loadu_si128(packed_weight.as_ptr().add(block * 16).cast()) };
        let low = _mm_and_si128(packed, low_mask);
        let high = _mm_and_si128(_mm_srli_epi16(packed, 4), low_mask);
        _mm256_set_m128i(high, low)
    };

    let block_count = scales.len();

    // Fuse two blocks per 512-bit `dpbusd`; defer reduction to one final pass.
    // Four independent f32 accumulators break the loop-carried `add_ps`
    // dependency chain: with a single accumulator each block's `add_ps` waited on
    // the previous one (~4-cycle latency x block_count), leaving the `dpbusd`
    // per pair — the actual work — stalled on the reduction. Rotating four chains
    // (unroll-by-4 over pairs) lets the out-of-order engine keep the VNNI ports
    // busy; the four partials are summed once at the end. Software-prefetch the
    // pair four iterations ahead so the streamed weight bytes are resident. The
    // per-column zero-point `dpbusd` is gone — its `8*sum(act)` correction is
    // precomputed once per matmul in `act_sum8` — so each pair now issues a
    // single `dpbusd` (weight·act), halving the hot-loop VNNI-port pressure.
    let pairs = block_count / 2;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut pair = 0usize;
    while pair + 4 <= pairs {
        // SAFETY: prefetch is a hint; an out-of-bounds address is harmless.
        unsafe {
            _mm_prefetch(
                packed_weight.as_ptr().add((pair + 4) * 2 * 16).cast(),
                _MM_HINT_T0,
            );
        }
        // SAFETY: each pair index is < block_count/2, so its blocks are in range.
        acc0 = _mm512_add_ps(acc0, unsafe {
            int4_pair_scaled_avx512(
                activation,
                packed_weight,
                scales,
                activation_scales,
                act_sum8,
                pair * 2,
            )
        });
        acc1 = _mm512_add_ps(acc1, unsafe {
            int4_pair_scaled_avx512(
                activation,
                packed_weight,
                scales,
                activation_scales,
                act_sum8,
                (pair + 1) * 2,
            )
        });
        acc2 = _mm512_add_ps(acc2, unsafe {
            int4_pair_scaled_avx512(
                activation,
                packed_weight,
                scales,
                activation_scales,
                act_sum8,
                (pair + 2) * 2,
            )
        });
        acc3 = _mm512_add_ps(acc3, unsafe {
            int4_pair_scaled_avx512(
                activation,
                packed_weight,
                scales,
                activation_scales,
                act_sum8,
                (pair + 3) * 2,
            )
        });
        pair += 4;
    }
    while pair < pairs {
        // SAFETY: pair < block_count/2.
        acc0 = _mm512_add_ps(acc0, unsafe {
            int4_pair_scaled_avx512(
                activation,
                packed_weight,
                scales,
                activation_scales,
                act_sum8,
                pair * 2,
            )
        });
        pair += 1;
    }
    let accumulator = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));

    let mut value = _mm512_reduce_add_ps(accumulator);

    // Odd trailing block via the same unsigned-nibble scheme at 256-bit. Its
    // zero-point correction is likewise the precomputed `act_sum8` (8 lanes for
    // this block), so no second `dpbusd` is issued here either.
    if block_count % 2 == 1 {
        let block = block_count - 1;
        let weight = block_weight(block);
        // SAFETY: the final block owns 32 activation bytes (incl. padding).
        let act = unsafe { _mm256_loadu_si256(activation.as_ptr().add(block * 32).cast()) };
        let wdot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), weight, act);
        // SAFETY: the final block owns 8 precomputed sum lanes at `block * 8`.
        let asum8 = unsafe { _mm256_loadu_si256(act_sum8.as_ptr().add(block * 8).cast()) };
        let dot = _mm256_sub_epi32(wdot, asum8);
        let block_scale = scales[block] * activation_scales[block];
        let scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(block_scale));
        value += horizontal_sum_f32_256(scaled);
    }

    value
}

#[cfg(target_arch = "x86_64")]
pub(super) fn horizontal_sum_f32_256(value: std::arch::x86_64::__m256) -> f32 {
    // SAFETY: __m256 and [f32; 8] are both 32-byte plain-data values.
    let lanes: [f32; 8] = unsafe { std::mem::transmute(value) };
    lanes.into_iter().sum()
}
