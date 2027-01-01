use super::*;

/// Structural borrowed int4 matmul for prefill (issue #1117). Reads the *same*
/// zero-copy mmap int4 layout as [`borrowed_affine_int4_matmul`] with no
/// resident packed buffer, but replaces that path's two per-token overheads:
///
/// 1. The row-serial path runs one fork-join (`parallel_output_rows`) *per
///    activation row*, so an `m`-token prefill pays `m` fork/join barriers.
///    Here there is a single fork-join over disjoint column strips for the
///    whole prefill.
/// 2. The row-serial path re-allocates the per-block `activation_sums` `Vec`
///    inside its per-row loop. Here it is hoisted to one allocation of
///    `m * block_count` floats, independent of the weight size.
///
/// It is also **row-blocked** (see [`PREFILL_ROW_BLOCK`] and
/// [`borrowed_int4_rowblock_avx2`]), which is what makes it more than a
/// fork-join fix. This was originally left out as
/// "a separate, so-far-unproven change tracked as a follow-up to #1117 -- on
/// the 0.5B model the reuse effect sat within run-to-run noise, so it is kept
/// out of this change until it clears the baseline spread on a large model."
/// That caveat was exactly right: the 0.5B QKV weight is 3 MiB and lives in L3
/// across the whole prefill, so there is nothing for reuse to save. The
/// llama3-8b QKV weight is 12.58 MiB, and there the effect is not subtle --
/// re-reading it per row was the entire reason that cell sat ~10x behind ORT
/// with time scaling *linearly* in `m` (0.890 / 0.859 / 0.851 ms per row at
/// `m` = 1 / 8 / 128, the signature of zero row reuse).
///
/// Each output element is computed with the identical float sequence as the
/// row-serial path (via [`borrowed_int4_output_element`]); the loop nest only
/// changes *when* an element is computed, never *how*, so results stay
/// byte-identical. Parallelism is over disjoint column strips, mirroring the
/// column-strip GEMM in `accelerate_gemm`.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
pub(super) fn borrowed_affine_int4_matmul_prefill(
    activations: &[f32],
    packed: &[u8],
    scales: BorrowedScales<'_>,
    zero_points: Option<&[u8]>,
    bias: Option<&[f32]>,
    result: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    block_size: usize,
    dot_kernel: DotKernel,
) {
    debug_assert_eq!(activations.len(), m * k);
    debug_assert_eq!(result.len(), m * n);
    // The route only reaches here on an AVX2-capable host, which is the
    // precondition [`borrowed_int4_rowblock_avx2`] relies on. `dot_kernel` is
    // no longer read for dispatch (the row-blocked kernel replaces the
    // per-element one outright), so assert the contract that made that legal
    // rather than silently ignoring the argument.
    debug_assert!(
        !matches!(dot_kernel, DotKernel::Scalar),
        "the blocked int4 prefill requires an AVX2 host; the caller must not \
         route a Scalar dot kernel here"
    );
    let _ = dot_kernel;
    let bits = 4usize;
    let layout = NBitsLayout { bits, block_size };
    let block_count = k.div_ceil(block_size);
    let packed_row_size = block_count * layout.packed_block_size();
    let zero_point_row_size = layout.zero_point_row_size(block_count);

    // Per-block activation sums, computed once for every row. The row-serial
    // path re-allocated this `Vec` inside its per-row loop (issue #1117); here
    // it is one allocation of `m * block_count` floats, independent of the
    // weight size, so it never scales with N or the packed bytes.
    let mut activation_sums = vec![0.0f32; m * block_count];
    for (row, sums) in activation_sums.chunks_exact_mut(block_count).enumerate() {
        let activation = &activations[row * k..(row + 1) * k];
        for (sum, blk) in sums.iter_mut().zip(activation.chunks(block_size)) {
            *sum = blk.iter().sum::<f32>();
        }
    }

    // Parallelise over disjoint column ranges (mirrors the column-strip GEMM in
    // `accelerate_gemm`) with a single fork-join for the whole prefill, instead
    // of the row-serial path's `m` per-row fork-joins.
    //
    // SAFETY (raw pointer send): a task writes only `result[i * n + j]` for `j`
    // in its own half-open column range and `i` in `0..m`; disjoint column
    // ranges never overlap. `par_chunks_mut` cannot partition a row-major
    // matrix by columns, hence the raw pointer, exactly as in
    // `accelerate_gemm`'s column strips.
    let result_ptr = result.as_mut_ptr() as usize;
    let run_columns = |j0: usize, j1: usize| {
        let result_base = result_ptr as *mut f32;
        // Columns outer, a tile of rows inner. The tile is what buys the
        // win: `borrowed_int4_rowblock_avx2` decodes a K block's nibbles once
        // and drives all `PREFILL_ROW_BLOCK` rows through the decoded vectors,
        // where the row-serial path re-decoded the whole weight for every row.
        // Decode is >80% of this kernel's instruction stream, so amortising it
        // is worth far more than anything the fork-join structure can buy.
        for j in j0..j1 {
            let packed_row = &packed[j * packed_row_size..(j + 1) * packed_row_size];
            let zp_row =
                zero_points.map(|zp| &zp[j * zero_point_row_size..(j + 1) * zero_point_row_size]);
            let bias_value = bias.map_or(0.0, |values| values[j]);
            let mut row = 0usize;
            while row < m {
                let rows = (m - row).min(PREFILL_ROW_BLOCK);
                let mut out_buf = [0.0f32; PREFILL_ROW_BLOCK];
                // SAFETY: the caller's route guarantees an AVX2+FMA host (the
                // same guard `borrowed_int4_nblock4_avx2` relies on); every
                // slice below is bounds-checked by construction and the tile
                // never runs past `m`.
                unsafe {
                    borrowed_int4_rowblock_avx2(
                        &activations[row * k..(row + rows) * k],
                        &activation_sums[row * block_count..(row + rows) * block_count],
                        rows,
                        packed_row,
                        &scales,
                        j * block_count,
                        zp_row,
                        bias_value,
                        layout,
                        block_count,
                        block_size,
                        k,
                        &mut out_buf[..rows],
                    );
                }
                for (r, value) in out_buf[..rows].iter().enumerate() {
                    // SAFETY: `row + r < m` and `j < n`, so the index is inside
                    // `m * n`; this task owns column `j` exclusively.
                    unsafe {
                        *result_base.add((row + r) * n + j) = *value;
                    }
                }
                row += rows;
            }
        }
    };

    let wide = rayon::current_num_threads().max(1);
    let lanes = crate::task_runtime::width().max(1);
    let macs = m.saturating_mul(n).saturating_mul(k);
    if prefill_fan_out(macs, lanes, wide) == PrefillFanOut::TaskRuntime {
        crate::task_runtime::for_each_range(n, prefill_column_grain(m, k, n), run_columns);
        return;
    }
    let strip = n.div_ceil(wide).max(1);
    let num_strips = n.div_ceil(strip);
    if num_strips <= 1 || wide <= 1 {
        run_columns(0, n);
    } else {
        (0..num_strips).into_par_iter().for_each(|t| {
            let j0 = t * strip;
            if j0 < n {
                run_columns(j0, (j0 + strip).min(n));
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn borrowed_affine_int4_matmul(
    activations: &[f32],
    packed: &[u8],
    scales: BorrowedScales<'_>,
    zero_points: Option<&[u8]>,
    bias: Option<&[f32]>,
    result: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    block_size: usize,
    dot_kernel: DotKernel,
) {
    debug_assert_eq!(activations.len(), m * k);
    debug_assert_eq!(result.len(), m * n);
    // Precision contract: this helper is reached only from the
    // `accuracy_level == 0` borrowed int4 route, i.e. ONNX CompFp32. Every
    // path below therefore has to keep the activations in f32. It must never
    // dispatch an int8-activation kernel (`quantize_activation_signed` /
    // `quantize_activation_qai8dxp`) -- that is CompInt8, and delivering it
    // where CompFp32 was requested costs ~1e-3 relative error. An `aarch64`
    // `m == 1, block_size == 32` NEON-SDOT diversion used to sit here and did
    // exactly that; it was removed rather than gated, because acc0 is its only
    // caller and so it had no semantically valid use.
    //
    // `dot_kernel` drives the `x86_64` AVX2/AVX-512 f32 fast path below, which
    // keeps full precision (`_mm512_fmadd_ps`). On other targets it is unused,
    // so discard it there to avoid an unused-variable error under `-D warnings`.
    #[cfg(not(target_arch = "x86_64"))]
    let _ = dot_kernel;
    let bits = 4usize;
    let layout = NBitsLayout { bits, block_size };
    let block_count = k.div_ceil(block_size);
    let packed_row_size = block_count * layout.packed_block_size();
    let zero_point_row_size = layout.zero_point_row_size(block_count);
    for (activation, output_row) in activations.chunks_exact(k).zip(result.chunks_exact_mut(n)) {
        let activation_sums = activation
            .chunks(block_size)
            .map(|block| block.iter().sum::<f32>())
            .collect::<Vec<_>>();
        let compute = |output_start: usize, outputs: &mut [f32]| {
            for (offset, output) in outputs.iter_mut().enumerate() {
                let output_index = output_start + offset;
                let packed_row =
                    &packed[output_index * packed_row_size..(output_index + 1) * packed_row_size];
                let zp_row = zero_points.map(|zp| {
                    &zp[output_index * zero_point_row_size
                        ..(output_index + 1) * zero_point_row_size]
                });
                let bias_value = bias.map_or(0.0, |values| values[output_index]);
                *output = borrowed_int4_output_element(
                    activation,
                    &activation_sums,
                    packed_row,
                    zp_row,
                    &scales,
                    output_index * block_count,
                    bias_value,
                    layout,
                    block_count,
                    block_size,
                    k,
                    dot_kernel,
                );
            }
        };
        parallel_output_rows_repeated(output_row, k, m, compute);
    }
}

/// Compute one borrowed int4 block dot product on x86 (#994).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn borrowed_int4_block_dot_x86(
    activation: &[f32],
    packed: &[u8],
    dot_kernel: DotKernel,
) -> Option<f32> {
    debug_assert_eq!(activation.len() % 32, 0);
    debug_assert_eq!(packed.len(), activation.len() / 2);
    // Both arms consume the *same* natural-order activation, so unlike
    // `int4_dot_row` this dispatcher is layout-agnostic and a clamp is directly
    // correct: an unrunnable request is answered by the host's own kernel (or
    // by `None`, the scalar reference) instead of faulting.
    match dot_kernel.clamped_to_host() {
        // AVX-512F is a superset of AVX2; `Avx512Vnni` is selected only after
        // `avx512f` was runtime-detected. Use the 512-bit f32 kernel.
        DotKernel::Avx512Vnni => {
            // SAFETY: selected_dot_kernel confirmed AVX2 + AVX-512F for this
            // host, and the length invariants above hold.
            Some(unsafe { borrowed_int4_block_dot_avx512(activation, packed) })
        }
        // Both plain AVX2 and AVX-VNNI hosts have AVX2 + FMA3 (FMA3 shipped
        // with the first AVX2 cores); the borrowed path is f32, so VNNI's
        // integer dot does not apply — the AVX2 f32 kernel serves both.
        DotKernel::Avx2 | DotKernel::AvxVnni => {
            // SAFETY: selected_dot_kernel confirmed AVX2 for this host, which
            // implies FMA3, and the length invariants above hold.
            Some(unsafe { borrowed_int4_block_dot_avx2(activation, packed) })
        }
        DotKernel::Scalar => None,
    }
}

/// AVX2 + FMA int4 block dot for the borrowed path. Unpacks the packed nibbles
/// into the natural `w[2i]=lo(byte i)`, `w[2i+1]=hi(byte i)` order, widens them
/// to f32, and accumulates `activation[j] * w[j]` over the block. Processes the
/// block in 32-lane chunks (16 packed bytes each) into a single 256-bit
/// accumulator, so blocks larger than 32 (e.g. block-128) also vectorise.
///
/// The horizontal reduction reorders the additions relative to the scalar
/// loop, so the f32 result can differ from the scalar reference by a few ULP;
/// it is not a bit-identical transform. Callers rely on argmax stability, not
/// on bit-identity (see the borrowed-path parity tests).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn borrowed_int4_block_dot_avx2(activation: &[f32], packed: &[u8]) -> f32 {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    let chunks = activation.len() / 32;
    for chunk in 0..chunks {
        // SAFETY: `packed.len() == activation.len() / 2`, so 16 bytes per chunk
        // are in bounds; loadu permits unaligned pointers.
        let bytes = unsafe { _mm_loadu_si128(packed.as_ptr().add(chunk * 16).cast()) };
        let low = _mm_and_si128(bytes, mask);
        let high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        // Interleave low/high nibbles byte-wise to reproduce the scalar order
        // w0=lo(b0), w1=hi(b0), w2=lo(b1), ...
        let inter_lo = _mm_unpacklo_epi8(low, high); // weights 0..=15
        let inter_hi = _mm_unpackhi_epi8(low, high); // weights 16..=31
        let base = chunk * 32;
        // Four groups of 8 weights: zero-extend u8 -> i32 -> f32, fmadd with the
        // matching 8 activations.
        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(inter_lo));
        // SAFETY: base + 32 <= activation.len(); loadu permits unaligned.
        let a0 = unsafe { _mm256_loadu_ps(activation.as_ptr().add(base)) };
        acc = _mm256_fmadd_ps(a0, w0, acc);

        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(inter_lo, 8)));
        // SAFETY: base + 32 <= activation.len(); loadu permits unaligned.
        let a1 = unsafe { _mm256_loadu_ps(activation.as_ptr().add(base + 8)) };
        acc = _mm256_fmadd_ps(a1, w1, acc);

        let w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(inter_hi));
        // SAFETY: base + 32 <= activation.len(); loadu permits unaligned.
        let a2 = unsafe { _mm256_loadu_ps(activation.as_ptr().add(base + 16)) };
        acc = _mm256_fmadd_ps(a2, w2, acc);

        let w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(inter_hi, 8)));
        // SAFETY: base + 32 <= activation.len(); loadu permits unaligned.
        let a3 = unsafe { _mm256_loadu_ps(activation.as_ptr().add(base + 24)) };
        acc = _mm256_fmadd_ps(a3, w3, acc);
    }
    // Horizontal sum of the 8 f32 lanes.
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let sum4 = _mm_add_ps(lo, hi);
    let sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
    let sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 0x55));
    _mm_cvtss_f32(sum1)
}

/// AVX-512F int4 block dot for the borrowed path. Same math and unpack as
/// [`borrowed_int4_block_dot_avx2`], but widens 16 nibbles at a time into a
/// 512-bit f32 accumulator. Selected only on hosts where `selected_dot_kernel`
/// detected AVX-512F. Cannot be exercised on AVX2-only hardware; kept behind the
/// runtime `Avx512Vnni` dispatch so AVX2-only builds never call it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
pub(super) unsafe fn borrowed_int4_block_dot_avx512(activation: &[f32], packed: &[u8]) -> f32 {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0f);
    let mut acc = _mm512_setzero_ps();
    let chunks = activation.len() / 32;
    for chunk in 0..chunks {
        // SAFETY: `packed.len() == activation.len() / 2`, so 16 bytes per chunk
        // are in bounds; loadu permits unaligned pointers.
        let bytes = unsafe { _mm_loadu_si128(packed.as_ptr().add(chunk * 16).cast()) };
        let low = _mm_and_si128(bytes, mask);
        let high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        let inter_lo = _mm_unpacklo_epi8(low, high); // weights 0..=15
        let inter_hi = _mm_unpackhi_epi8(low, high); // weights 16..=31
        let base = chunk * 32;
        // 16 nibbles per half -> 16 i32 -> 16 f32.
        let w_lo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(inter_lo));
        let w_hi = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(inter_hi));
        // SAFETY: base + 32 <= activation.len(); loadu permits unaligned.
        let a_lo = unsafe { _mm512_loadu_ps(activation.as_ptr().add(base)) };
        // SAFETY: base + 32 <= activation.len(); loadu permits unaligned.
        let a_hi = unsafe { _mm512_loadu_ps(activation.as_ptr().add(base + 16)) };
        acc = _mm512_fmadd_ps(a_lo, w_lo, acc);
        acc = _mm512_fmadd_ps(a_hi, w_hi, acc);
    }
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn affine_int4_block32_dot_neon(activation: &[f32], packed: &[u8]) -> f32 {
    use std::arch::aarch64::*;

    debug_assert_eq!(activation.len(), 32);
    debug_assert_eq!(packed.len(), 16);
    let bytes = unsafe { vld1q_u8(packed.as_ptr()) };
    let low = vandq_u8(bytes, vdupq_n_u8(0x0f));
    let high = vshrq_n_u8::<4>(bytes);
    let values = [vzip1q_u8(low, high), vzip2q_u8(low, high)];
    let mut acc = vdupq_n_f32(0.0);
    for (half_index, values) in values.into_iter().enumerate() {
        let lo16 = vmovl_u8(vget_low_u8(values));
        let hi16 = vmovl_high_u8(values);
        let groups = [
            vmovl_u16(vget_low_u16(lo16)),
            vmovl_high_u16(lo16),
            vmovl_u16(vget_low_u16(hi16)),
            vmovl_high_u16(hi16),
        ];
        for (group_index, values) in groups.into_iter().enumerate() {
            let weights = vcvtq_f32_u32(values);
            let activation_offset = half_index * 16 + group_index * 4;
            let acts = unsafe { vld1q_f32(activation.as_ptr().add(activation_offset)) };
            acc = vmlaq_f32(acc, acts, weights);
        }
    }
    vaddvq_f32(acc)
}

/// Deinterleave int8 activations for the SIMD int4 kernels. Within each
/// 32-wide K-block, emit the 16 even-index activations (`act[2i]`, which pair
/// with the packed low nibbles / natural weights `2i`) followed by the 16
/// odd-index activations (`act[2i+1]`, pairing with the high nibbles / weights
/// `2i+1`). Done once per matmul, this lets [`int4_dot_row_avxvnni`] and
/// [`int4_dot_row_avx512vnni`] skip the per-block `unpacklo/unpackhi` nibble
/// deinterleave (the int4-decode bottleneck) — the weights stay in
/// low-then-high order and the matching activation permutation is amortized
/// over every N output row. The scalar reference keeps the natural layout.
pub(super) fn deinterleave_activation_int4(activation: &[i8]) -> Vec<i8> {
    debug_assert_eq!(activation.len() % 32, 0);
    let mut out = vec![0i8; activation.len()];
    for (block_in, block_out) in activation
        .as_chunks::<32>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<32>().0.iter_mut())
    {
        for i in 0..16 {
            block_out[i] = block_in[2 * i];
            block_out[16 + i] = block_in[2 * i + 1];
        }
    }
    out
}

/// Precompute the int4 zero-point correction `8 * sum(activation)` per K-block
/// in the exact per-lane layout of `_mm512_dpbusd_epi32(0, ones, act)`: each
/// 32-byte deinterleaved block yields 8 int32 lanes, lane `j` being the sum of
/// the four activation bytes `act[block*32 + 4j .. +4]`, left-shifted by 3 (the
/// `* 8` zero-point factor). Because it depends only on the activation, it is
/// identical across every N output column, so [`int4_dot_row_avx512vnni`] loads
/// it instead of recomputing a second `vpdpbusd` per column. The scalar sum
/// matches the VNNI integer arithmetic exactly (four `i8` addends per lane), so
/// the decode stays bit-identical.
pub(super) fn activation_block_sums8(activation: &[i8], k_blocks: usize) -> Vec<i32> {
    debug_assert!(activation.len() >= k_blocks * 32);
    let mut sums = vec![0i32; k_blocks * 8];
    for block in 0..k_blocks {
        let base = block * 32;
        for lane in 0..8 {
            let o = base + lane * 4;
            let sum = activation[o] as i32
                + activation[o + 1] as i32
                + activation[o + 2] as i32
                + activation[o + 3] as i32;
            sums[block * 8 + lane] = sum << 3;
        }
    }
    sums
}
