use super::*;

/// Borrow the optional zero-point tensor for the zero-copy borrowed paths.
///
/// Returns `Some(None)` for a symmetric model (no zero_points input) — the
/// borrowed kernel then uses the implicit midpoint `1 << (bits - 1)`. Returns
/// `Some(Some(zp))` when an asymmetric uint8 zero_points input is present and
/// host-contiguous. Returns `None` only when a zero_points input exists but
/// cannot be borrowed in place, so the caller must fall through to another
/// path. Gating on this (rather than on "a zero_points input happens to exist")
/// is what lets symmetric weights take the borrowed path instead of the
/// resident f32 cache.
///
/// The bytes are handed back unpacked, so the *caller* owns the bit-width
/// convention: 4-bit reads a nibble per block, 8-bit a whole byte.
pub(super) fn borrow_optional_packed_zero_points<'a>(
    zero_points: Option<&TensorView<'a>>,
) -> Option<Option<&'a [u8]>> {
    match zero_points {
        None => Some(None),
        Some(view) => contiguous_host_slice::<u8>(view).map(Some),
    }
}

pub(super) fn contiguous_host_slice<'a, T: crate::dtype::NumericElem>(
    view: &TensorView<'a>,
) -> Option<&'a [T]> {
    let geometry =
        crate::strided::validate_host_storage::<T>("MatMulNBits", "borrowed operand", view).ok()?;
    if geometry.elements() == 0 {
        return Some(&[]);
    }
    if !crate::dtype::can_borrow_dense::<T>(view) {
        return None;
    }
    // SAFETY: descriptor validation proves typed Host geometry/addressability;
    // the dense-borrow predicate proves alignment and contiguity. The executor
    // guarantees valid initialized backing for the view's data lifetime.
    Some(unsafe { std::slice::from_raw_parts(view.data_ptr::<T>(), geometry.elements()) })
}

/// Exact logical payload size after widening scales, with an upper bound for
/// first-touch source/destination overlap. Check arithmetic before allocating.
pub(super) fn nbits_preparation_bytes(
    packed: &TensorView,
    scales: &TensorView,
    zero_points: Option<&TensorView>,
    placed: bool,
) -> Result<(usize, usize)> {
    let overflow = || {
        error(
            "compact NBits preparation byte count overflows usize; use addressable operand shapes",
        )
    };
    for (name, view, valid_dtype) in [
        ("B", packed, packed.dtype == DataType::Uint8),
        (
            "scales",
            scales,
            matches!(
                scales.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ),
        ),
    ]
    .into_iter()
    .chain(zero_points.map(|view| ("zero_points", view, view.dtype == DataType::Uint8)))
    {
        if !view.device.is_host_accessible() {
            return Err(error(format!(
                "compact NBits {name} must be Host-accessible, got {:?}; explicitly transfer it before CPU execution",
                view.device
            )));
        }
        if !valid_dtype {
            return Err(error(format!(
                "compact NBits {name} has unsupported dtype {:?}; use Uint8 packed/zero-point bytes and Float32, Float16 or BFloat16 scales",
                view.dtype
            )));
        }
    }
    let elements = |view: &TensorView| -> Result<usize> {
        view.validate()?;
        view.shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim).ok_or_else(overflow))
    };
    let mut bytes = elements(packed)?;
    bytes = bytes
        .checked_add(elements(scales)?.checked_mul(4).ok_or_else(overflow)?)
        .ok_or_else(overflow)?;
    if let Some(points) = zero_points {
        bytes = bytes.checked_add(elements(points)?).ok_or_else(overflow)?;
    }
    // Portable widening can briefly keep gathered half values and f32 output.
    // ISA bulk conversions may need less; reserve a valid bound on every host.
    let widen_extra = if scales.dtype == DataType::Float32 {
        0
    } else {
        elements(scales)?.checked_mul(2).ok_or_else(overflow)?
    };
    let peak = bytes.checked_add(widen_extra).ok_or_else(overflow)?.max(
        bytes
            .checked_mul(if placed { 2 } else { 1 })
            .ok_or_else(overflow)?,
    );
    Ok((bytes, peak))
}

/// Every operand must already have the dtype and contiguous host layout
/// consumed by the compact kernels. Half scales and strided inputs are prepared
/// together instead, so constant conversion is still amortized across calls.
pub(super) fn borrow_nbits_wire<'a>(
    packed: &TensorView<'a>,
    scales: &TensorView<'a>,
    zero_points: Option<&TensorView<'a>>,
) -> Option<PackedNBitsView<'a>> {
    if packed.dtype != DataType::Uint8
        || scales.dtype != DataType::Float32
        || zero_points.is_some_and(|points| points.dtype != DataType::Uint8)
    {
        return None;
    }
    Some(PackedNBitsView {
        values: contiguous_host_slice(packed)?,
        scales: contiguous_host_slice(scales)?,
        zero_points: borrow_optional_packed_zero_points(zero_points)?,
    })
}

pub(super) fn borrowed_scales<'a>(view: &TensorView<'a>) -> Option<BorrowedScales<'a>> {
    match view.dtype {
        DataType::Float32 => contiguous_host_slice(view).map(BorrowedScales::F32),
        DataType::Float16 => contiguous_host_slice(view).map(BorrowedScales::F16),
        DataType::BFloat16 => contiguous_host_slice(view).map(BorrowedScales::Bf16),
        _ => None,
    }
}

/// The register-blocked ("N-blocked") borrowed int4 decode
/// kernel that absorbs MLAS SQNBit CompFp32's activation-reuse locality without
/// a resident packed copy.
///
/// It shipped default *off* in #1104 "until the win is measured", and then the
/// measurement never happened, so `accuracy_level = 0` — the production
/// default — kept taking the per-column path for the whole time this kernel
/// sat in the tree. Route counters instrumented from operator entry through
/// the kernel confirm it: at `accuracy_level = 0` every call reached the
/// borrowed guard and every one of them went to `borrowed_affine_int4_matmul`,
/// with `nblock = 0`.
///
/// Measured on the decode A/B (`int4_decode_loop_ab`, `accuracy_level = 0`,
/// block 32, min of 6 interleaved reps, pinned to physical cores):
///
/// | route | t=1 | t=4 | vs per-column |
/// |---|---|---|---|
/// | per-column (previous default) | 56.528 | 28.518 | 1.00x |
/// | N-blocked, group of 1 | 55.156 | 27.861 | 1.02x |
/// | N-blocked, group of 2 | 47.679 | 23.885 | 1.19x |
/// | N-blocked, group of 4 | 38.114 | 19.238 | **1.48x** |
///
/// The group-of-1 row is the attribution, and it rules out the explanation
/// the structure suggests. Restructuring the reduction — keeping the scale in
/// a vector accumulator and reducing once per column instead of once per
/// 32-weight block — is worth **1.02x, i.e. nothing measurable**, even though
/// the per-column path's hreduce (`extractf128`/`movehl`/`shuffle`, each
/// dependent on the last) sits on the critical path every four FMAs. The
/// block loop has enough independent work across blocks for the out-of-order
/// engine to hide it.
///
/// The win is entirely the **four-column activation reuse**: 1.45x from group
/// 1 to group 4. At `m == 1` each activation vector is loaded once and fed to
/// four columns' FMAs, so the load count per useful FMA drops 4x. That also
/// matches #1104's independently measured 1.46x end-to-end on a 14B model.
/// Register-blocked borrowed int4 matmul. Reads the *same* zero-copy mmap int4
/// layout as [`borrowed_affine_int4_matmul`] (no repack, no resident copy), but
/// processes up to four output columns together with four independent f32
/// accumulators, loading each activation vector once and reusing it across the
/// group. This mirrors MLAS SQNBit CompFp32's M==1 `NCols4` register blocking
/// (`sqnbitgemm_kernel_avx2.cpp`), whose activation reuse and single
/// end-of-column horizontal reduction are the two locality wins that do not
/// depend on its prepacked buffer.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
pub(super) fn borrowed_affine_int4_matmul_nblock(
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
) {
    debug_assert_eq!(activations.len(), m * k);
    debug_assert_eq!(result.len(), m * n);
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
            let mut group_start = 0usize;
            while group_start < outputs.len() {
                let group = (outputs.len() - group_start).min(4);
                let mut packed_rows: [&[u8]; 4] = [&[] as &[u8]; 4];
                let mut scale_bases = [0usize; 4];
                let mut zp_rows: [Option<&[u8]>; 4] = [None; 4];
                let mut biases = [0.0f32; 4];
                for j in 0..group {
                    let output_index = output_start + group_start + j;
                    packed_rows[j] = &packed
                        [output_index * packed_row_size..(output_index + 1) * packed_row_size];
                    scale_bases[j] = output_index * block_count;
                    zp_rows[j] = zero_points.map(|zp| {
                        &zp[output_index * zero_point_row_size
                            ..(output_index + 1) * zero_point_row_size]
                    });
                    biases[j] = bias.map_or(0.0, |values| values[output_index]);
                }
                let mut out_buf = [0.0f32; 4];
                // SAFETY: this function is only reached when `selected_dot_kernel`
                // reported an AVX2-capable host (see the route in `compute`), so
                // AVX2+FMA are available; every slice passed is bounds-checked
                // above and the block loop never reads past `k`.
                unsafe {
                    borrowed_int4_nblock4_avx2(
                        activation,
                        &activation_sums,
                        &packed_rows[..group],
                        &scales,
                        &scale_bases[..group],
                        &zp_rows[..group],
                        &biases[..group],
                        layout,
                        block_count,
                        block_size,
                        k,
                        &mut out_buf[..group],
                    );
                }
                outputs[group_start..group_start + group].copy_from_slice(&out_buf[..group]);
                group_start += group;
            }
        };
        parallel_output_rows_repeated(output_row, k, m, compute);
    }
}

/// AVX2 + FMA register-blocked int4 kernel for up to four output columns.
///
/// For each K block it loads the block's activation vectors once and reuses
/// them across every column in the group (MLAS's activation-reuse trick), folds
/// the per-block scale into a running f32 accumulator via a single FMA, and
/// carries the zero-point affine correction in scalar. A single horizontal
/// reduction per column at the very end replaces the per-block reduction the
/// per-column path pays. The nibble unpack is byte-for-byte the same as
/// [`borrowed_int4_block_dot_avx2`], so results differ from that path only by
/// f32 summation reassociation (a few ULP), never in nibble decode.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn borrowed_int4_nblock4_avx2(
    activation: &[f32],
    activation_sums: &[f32],
    packed_rows: &[&[u8]],
    scales: &BorrowedScales<'_>,
    scale_bases: &[usize],
    zp_rows: &[Option<&[u8]>],
    biases: &[f32],
    layout: NBitsLayout,
    block_count: usize,
    block_size: usize,
    k: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        layout.bits, 4,
        "int4_zero_point() below hard-codes the 4-bit pack; a wider layout \
         would need the generic NBitsLayout::zero_point"
    );

    use std::arch::x86_64::*;

    let group = packed_rows.len();
    let mask = _mm_set1_epi8(0x0f);
    let packed_block_size = layout.packed_block_size();
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut correction = [0.0f32; 4];
    let mut extra = [0.0f32; 4];
    for block in 0..block_count {
        let depth_start = block * block_size;
        let valid = k.saturating_sub(depth_start).min(block_size);
        if valid != block_size || !block_size.is_multiple_of(32) {
            // Ragged or non-32-multiple tail block: scalar, matching the
            // per-column path's scalar fallback exactly.
            for c in 0..group {
                let block_values =
                    &packed_rows[c][block * packed_block_size..(block + 1) * packed_block_size];
                let scale = scales.get(scale_bases[c] + block);
                let zero_point = int4_zero_point(zp_rows[c], block) as f32;
                let mut dot = 0.0f32;
                for (byte_index, &byte) in block_values.iter().enumerate() {
                    let within = byte_index * 2;
                    if within < valid {
                        dot += activation[depth_start + within] * (byte & 0x0f) as f32;
                    }
                    if within + 1 < valid {
                        dot += activation[depth_start + within + 1] * (byte >> 4) as f32;
                    }
                }
                extra[c] += dot * scale;
                correction[c] += scale * zero_point * activation_sums[block];
            }
            continue;
        }
        let chunks = block_size / 32;
        let mut blk = [_mm256_setzero_ps(); 4];
        for chunk in 0..chunks {
            let base = depth_start + chunk * 32;
            // SAFETY: `valid == block_size` and `base + 32 <= k`, so all four
            // 8-lane loads stay within the activation row.
            let a0 = unsafe { _mm256_loadu_ps(activation.as_ptr().add(base)) };
            let a1 = unsafe { _mm256_loadu_ps(activation.as_ptr().add(base + 8)) };
            let a2 = unsafe { _mm256_loadu_ps(activation.as_ptr().add(base + 16)) };
            let a3 = unsafe { _mm256_loadu_ps(activation.as_ptr().add(base + 24)) };
            for c in 0..group {
                // SAFETY: 16 packed bytes per 32-lane chunk are in bounds for
                // this column's block slice; loadu permits unaligned pointers.
                let bytes = unsafe {
                    _mm_loadu_si128(
                        packed_rows[c]
                            .as_ptr()
                            .add(block * packed_block_size + chunk * 16)
                            .cast(),
                    )
                };
                let low = _mm_and_si128(bytes, mask);
                let high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
                let inter_lo = _mm_unpacklo_epi8(low, high);
                let inter_hi = _mm_unpackhi_epi8(low, high);
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(inter_lo));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(inter_lo, 8)));
                let w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(inter_hi));
                let w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(inter_hi, 8)));
                blk[c] = _mm256_fmadd_ps(a0, w0, blk[c]);
                blk[c] = _mm256_fmadd_ps(a1, w1, blk[c]);
                blk[c] = _mm256_fmadd_ps(a2, w2, blk[c]);
                blk[c] = _mm256_fmadd_ps(a3, w3, blk[c]);
            }
        }
        for c in 0..group {
            let scale = scales.get(scale_bases[c] + block);
            let zero_point = int4_zero_point(zp_rows[c], block) as f32;
            acc[c] = _mm256_fmadd_ps(blk[c], _mm256_set1_ps(scale), acc[c]);
            correction[c] += scale * zero_point * activation_sums[block];
        }
    }
    for c in 0..group {
        let vector = acc[c];
        let lo = _mm256_castps256_ps128(vector);
        let hi = _mm256_extractf128_ps(vector, 1);
        let sum4 = _mm_add_ps(lo, hi);
        let sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
        let sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 0x55));
        out[c] = biases[c] + _mm_cvtss_f32(sum1) + extra[c] - correction[c];
    }
}

/// Compute one int4 borrowed-path output element `result[row][col]`.
///
/// This is the exact per-output float sequence the row-serial
/// [`borrowed_affine_int4_matmul`] ran inline, factored out so the structural
/// prefill path ([`borrowed_affine_int4_matmul_prefill`]) computes each
/// `(row, column)` pair with the *identical* reduction. Changing the fork-join
/// structure never touches a single element's own accumulation, so the two
/// paths are byte-identical (issue #1117).
///
/// `scale_base` is `output_index * block_count`; `activation` and
/// `activation_sums` are the slices for this element's row.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn borrowed_int4_output_element(
    activation: &[f32],
    activation_sums: &[f32],
    packed_row: &[u8],
    zp_row: Option<&[u8]>,
    scales: &BorrowedScales<'_>,
    scale_base: usize,
    bias_value: f32,
    layout: NBitsLayout,
    block_count: usize,
    block_size: usize,
    k: usize,
    dot_kernel: DotKernel,
) -> f32 {
    debug_assert_eq!(
        layout.bits, 4,
        "int4_zero_point() below hard-codes the 4-bit pack; a wider layout \
         would need the generic NBitsLayout::zero_point"
    );
    // On non-x86 targets `dot_kernel` drives no fast path; discard it to keep
    // `-D warnings` happy, mirroring `borrowed_affine_int4_matmul`.
    #[cfg(not(target_arch = "x86_64"))]
    let _ = dot_kernel;
    let mut sum = bias_value;
    for block in 0..block_count {
        let depth_start = block * block_size;
        let valid = k.saturating_sub(depth_start).min(block_size);
        let block_values = &packed_row
            [block * layout.packed_block_size()..(block + 1) * layout.packed_block_size()];
        let scale = scales.get(scale_base + block);
        let zero_point = int4_zero_point(zp_row, block) as f32;
        let mut dot;
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        if valid == 32 && block_size == 32 {
            // SAFETY: AArch64 guarantees NEON, and both slices contain one full block.
            dot = unsafe {
                affine_int4_block32_dot_neon(
                    &activation[depth_start..depth_start + 32],
                    block_values,
                )
            };
            sum += (dot - activation_sums[block] * zero_point) * scale;
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if valid == block_size && valid.is_multiple_of(32) {
            // Vectorised int4 unpack + f32 FMA for the x86 borrowed path
            // (issue #994). Falls through to the scalar loop when the host has
            // no AVX2 (`DotKernel::Scalar`), so correctness never depends on the
            // fast path existing.
            if let Some(vec_dot) = borrowed_int4_block_dot_x86(
                &activation[depth_start..depth_start + valid],
                block_values,
                dot_kernel,
            ) {
                sum += (vec_dot - activation_sums[block] * zero_point) * scale;
                continue;
            }
        }
        dot = 0.0;
        for (byte_index, &byte) in block_values.iter().enumerate() {
            let within = byte_index * 2;
            if within < valid {
                dot += activation[depth_start + within] * (byte & 0x0f) as f32;
            }
            if within + 1 < valid {
                dot += activation[depth_start + within + 1] * (byte >> 4) as f32;
            }
        }
        sum += (dot - activation_sums[block] * zero_point) * scale;
    }
    sum
}

/// Row count from which the fused-dequant GEBP prefill (#1117) takes over from
/// the borrowed column-blocked kernel for a weight too large to stay in L2.
///
/// Below this the pack is not amortized: the borrowed kernel re-decodes each
/// packed byte per row block but never materializes an f32 panel, so at small
/// `m` its total work is genuinely lower — the panels only pay off once enough
/// rows reuse them.
///
/// This threshold has now been re-derived three times, because it is a
/// property of the two kernels either side of it and the GEBP keeps moving. It
/// was tuned at `4` against the *row-serial* borrowed kernel; #1356 replaced
/// that with the column-blocked one, which amortizes its re-decode over a block
/// of rows, so #1431 raised it to `12`; #1556 vectorized the pack and it fell
/// to `5`. Cutting the pack's remaining fixed cost by a further 1.53x moves it
/// again.
///
/// Measured at `4096x11008` over 5 interleaved reps, GEBP against the
/// column-blocked route, with the gate forced
/// to 1 so both routes run at every `m`:
///
/// | m | column-blocked | GEBP | GEBP / row |
/// |---|---|---|---|
/// | 1 | 2.094 ms | 1.787 ms | 0.853x |
/// | 2 | 1.798 ms | 1.768 ms | 0.983x |
/// | 3 | 1.944 ms | 1.798 ms | 0.925x |
/// | 4 | 2.271 ms | 1.774 ms | 0.781x |
/// | 5 | 3.747 ms | 1.802 ms | 0.481x |
///
/// GEBP is now ahead at every `m` on this shape, so the crossover has fallen
/// off the bottom of the sweep. The value is set to `3` rather than `1`
/// deliberately: `m = 2` is a 1.7% difference, inside the noise, and `m = 1` is
/// decode, which has its own dedicated route and should not be re-pointed on
/// the strength of a prefill bench. `3` is the smallest `m` with a margin
/// worth acting on.
#[cfg(target_arch = "x86_64")]
pub(super) const INT4_PREFILL_GEBP_MIN_ROWS: usize = 3;

/// Row threshold for weights small enough to stay resident in L2, where the
/// column-blocked kernel's re-decode is nearly free and the GEBP pack takes
/// longer to pay off.
///
/// Re-derived alongside [`INT4_PREFILL_GEBP_MIN_ROWS`] each time the pack
/// changes: `24`, then `12`, and now `6`. At `2048x2048` (2.1 MB packed) over
/// 5 interleaved reps the column-blocked route still wins below the crossover,
/// which is why this regime keeps a real threshold where the non-resident one
/// has effectively lost its:
///
/// | m | column-blocked | GEBP | GEBP / row |
/// |---|---|---|---|
/// | 2 | 0.2020 ms | 0.3690 ms | 1.827x |
/// | 4 | 0.2680 ms | 0.3660 ms | 1.366x |
/// | 6 | 0.4150 ms | 0.3830 ms | 0.923x |
/// | 8 | 0.5030 ms | 0.4810 ms | 0.956x |
/// | 12 | 0.6800 ms | 0.4890 ms | 0.719x |
#[cfg(target_arch = "x86_64")]
pub(super) const INT4_PREFILL_GEBP_MIN_ROWS_L2_RESIDENT: usize = 6;

/// Packed-weight size above which the column-blocked kernel can no longer keep
/// the weight in cache between rows. Sits between the two measured regimes:
/// qwen3-0.6B QKV packs to 1.0 MB and stays with the column-blocked route
/// until `m = 6`; llama3-8B QKV (12.6 MB) and MLP (29.4 MB) prefer the GEBP
/// from `m = 3`. The two regimes have converged as the pack got cheaper, but
/// they have not met.
#[cfg(target_arch = "x86_64")]
pub(super) const INT4_PREFILL_GEBP_L2_RESIDENT_BYTES: usize = 4 << 20;

/// Crossover for a weight whose block size the column-blocked kernels cannot
/// take.
///
/// [`borrowed_affine_int4_matmul_prefill`] and
/// [`borrowed_affine_int4_matmul_nblock`] both require 32-element blocks. For
/// the ONNX-minimum block size of 16 the GEBP prefill is the only vectorised
/// route there is, and everything below it is a scalar per-block dot running on
/// the narrow decode pool. That asymmetry cuts the other way from the
/// 32-element case: below this threshold the fallback is not a rival kernel to
/// be beaten, it is `borrowed_affine_int4_matmul` doing per-block scalar work,
/// so the threshold should sit as low as the surrounding invariants allow.
///
/// It had never been re-measured, because the `int4_prefill_route_ab` bench
/// pinned `block_size` to 32 and so could not reach this branch at all (the
/// same defect that hid the 8-bit control until `PROBE_BITS` arrived in
/// #1558). Measured with `PROBE_BLOCK=16`, native-alone, steady phase, median
/// of five interleaved reps, as GEBP's speedup over the per-block dot:
///
/// | m | 2048x2048 | 4096x11008 |
/// |---|---|---|
/// | 1 | 2.51x | 4.62x |
/// | 2 | **4.06x** | **8.96x** |
/// | 3 | 6.81x | 14.6x |
/// | 4 | 10.4x | 18.1x |
/// | 6 | 13.2x | 30.1x |
/// | 8 | 13.8x | 30.6x |
///
/// GEBP is ahead at every `m` on both shapes, and by a margin that grows
/// linearly because the dot arm's cost is linear in `m` (9.4 -> 76.9 ms on the
/// large shape) while GEBP's is flat (~2 ms, the pack). The old value of 4 was
/// therefore giving up 8.96x at `m = 2` and 14.6x at `m = 3`. Unlike the
/// 32-element gates this one needs no residency split: both shapes agree.
///
/// Set to 1: decode goes through GEBP too. This gate is *only* reachable at
/// `block_size = 16`. `MatMulNBits` rejects any block size that is not a power
/// of two `>= 16`, and the only such size that is not a multiple of 32 is 16
/// itself, so "unblocked" names exactly one shape.
///
/// The value was 2 while the `m = 1` evidence was a single-op prefill bench
/// that could not see per-token pool contention. Re-measured with a decode-loop
/// A/B (`int4_decode_loop_ab`, llama3-8B projection chain, `m = 1`, each token
/// inside one `with_decode_pool_scope` exactly as `native_decode/cpu.rs` drives
/// a single-token forward), aggregate tokens/s, steady phase, mean of three
/// interleaved reps:
///
/// | sessions | GEBP | scalar dot | speedup | GEBP p90 | dot p90 |
/// |---|---|---|---|---|---|
/// | 1 | 97.3 | 30.6 | 3.2x | 10.3 ms | 29.7 ms |
/// | 2 | 111.5 | 32.3 | 3.5x | 18.4 ms | 30.9 ms |
/// | 4 | 122.8 | 29.7 | 4.1x | 35.7 ms | 233.3 ms |
///
/// The contention objection inverted: the advantage *grows* with session count
/// and the tail improves 6.5x, because the arm this replaces is a scalar
/// per-block dot with no vectorized route at all.
///
/// The same measurement says the opposite for every block size a column-blocked
/// kernel accepts, which is why [`INT4_PREFILL_GEBP_MIN_ROWS`] and
/// [`INT4_PREFILL_GEBP_MIN_ROWS_L2_RESIDENT`] stay above 1: at `m = 1` GEBP is
/// 9% slower at block 32, 1.8x slower at 64 and 2.1x slower at 128.
#[cfg(target_arch = "x86_64")]
pub(super) const INT4_PREFILL_GEBP_MIN_ROWS_UNBLOCKED: usize = 1;

/// The `m` at which the fused-dequant GEBP overtakes the column-blocked
/// borrowed kernel for this node's weight.
///
/// The crossover is not a single row count: it depends on whether the packed
/// weight stays cache-resident across rows. Re-measured on a 32-core AVX2 host
/// against the **vectorized** pack, native-alone, steady phase, median of five
/// interleaved reps, as GEBP's speedup over the column-blocked kernel:
///
/// | m | 2048x2048 (2.1 MB, L2-resident) | 4096x11008 (22.5 MB) |
/// |---|---|---|
/// | 4 | 0.54x | 0.98x |
/// | 5 | 0.89x | **1.48x** |
/// | 6 | 0.89x | 1.52x |
/// | 8 | 0.86x | 1.49x |
/// | 12 | **1.19x** | 2.21x |
/// | 16 | 1.38x | 2.60x |
///
/// After the pack's remaining fixed cost fell a further 1.53x, the
/// large-weight crossover fell off the bottom of the sweep -- GEBP is ahead at
/// every `m >= 1` there -- while the L2-resident one sits between 4 and 6. The
/// sequence for the pair is (12, 24) against the scalar pack, (5, 12) against
/// the vectorized one, and (3, 6) now.
///
/// The split is still load bearing, and by more than before: a flat `3` would
/// hand the small shape a 1.37x regression at `m = 4` and 1.83x at `m = 2`; a
/// flat `6` would give up 1.08x-2.08x on the large shape at `m = 3..5`.
///
/// The `int4_prefill_route_ab` sweep used `PROBE_M_LIST=1,2,3,4,5,6,8,12`.
///
/// Both regimes were measured on `block_size = 32` weights, which is also the
/// smallest block the kernels that win below the crossover can take; see
/// [`INT4_PREFILL_GEBP_MIN_ROWS_UNBLOCKED`] for the ones that cannot.
#[cfg(target_arch = "x86_64")]
pub(super) fn int4_prefill_gebp_min_rows(packed_weight_bytes: usize, block_size: usize) -> usize {
    if !block_size.is_multiple_of(32) {
        INT4_PREFILL_GEBP_MIN_ROWS_UNBLOCKED
    } else if packed_weight_bytes > INT4_PREFILL_GEBP_L2_RESIDENT_BYTES {
        INT4_PREFILL_GEBP_MIN_ROWS
    } else {
        INT4_PREFILL_GEBP_MIN_ROWS_L2_RESIDENT
    }
}

/// Minimum row count for the fused 8-bit prefill route.
#[cfg(target_arch = "x86_64")]
pub(super) const INT8_PREFILL_GEBP_MIN_ROWS: usize = 2;

/// Activation rows a single [`borrowed_int4_rowblock_avx2`] call accumulates at
/// once.
///
/// The int4 inner loop is dominated by *nibble decode*, not by arithmetic. Per
/// 32-lane chunk of one column it costs one 16-byte load, two `and`s, a shift,
/// two `unpack`s and eight widen/convert instructions — about 18 — to feed just
/// four FMAs. So better than 80% of the instruction stream is unpacking, and
/// the row-serial and `NCols4` kernels both pay all of it again for every
/// activation row.
///
/// The decoded block is identical for every row, so hoisting the row loop
/// *inside* the unpack amortises those 18 instructions over `4 x ROWS` FMAs
/// instead of 4. The instruction budget per 32 MACs goes from ~22 to ~8.5.
///
/// Four is what the register file allows, and what the sweep picks. The chunk
/// loop holds the decoded block (`w0..w3`, 4 `ymm`), a per-row in-block
/// accumulator (`ROWS`) and the activation vectors it loads for the row it is
/// on (4) — 12 of the 16 architectural `ymm` at `ROWS = 4`, leaving the per-row
/// cross-block accumulators to live across the much colder block boundary.
/// `ROWS = 8` needs 20 and spills.
///
/// Measured at 32 threads, native-alone, ms (`ROWS = 2` is uniformly worst and
/// is dropped from the table; on the target cell it reads 3.514):
///
/// | cell | `ROWS = 4` | `ROWS = 8` |
/// |---|---|---|
/// | `llama3_8b_qkv_t8`   |   2.277 |   2.279 |
/// | `llama3_8b_qkv_t128` |  26.697 |  23.201 |
/// | `llama3_8b_qkv_t512` |  90.942 |  92.268 |
/// | `llama3_8b_mlp_t8`   |   5.524 |   5.107 |
/// | `llama3_8b_mlp_t128` |  52.886 |  54.392 |
/// | `llama3_8b_mlp_t512` | 216.386 | 225.152 |
/// | `qwen3_0p6b_qkv_t8`   |  0.325 |   0.275 |
/// | `qwen3_0p6b_qkv_t128` |  4.480 |   4.829 |
/// | `qwen3_0p6b_qkv_t512` | 10.526 |  13.786 |
/// | `qwen3_0p6b_mlp_t8`   |  0.578 |   0.577 |
/// | `qwen3_0p6b_mlp_t128` |  5.047 |   6.510 |
/// | `qwen3_0p6b_mlp_t512` | 20.372 |  24.868 |
///
/// 4 takes eight of the twelve cells. 8 takes three `t8` cells (by up to 1.18x
/// on `qwen3_0p6b_qkv_t8`) and one wide one, `llama3_8b_qkv_t128`, by 1.15x —
/// which the register-pressure argument does not predict and I cannot explain.
/// 4's wins are the larger ones (up to 1.31x on `qwen3_0p6b_qkv_t512`) and
/// cover every other wide prefill. Since a `t8` tile at `ROWS = 8` is a single
/// tile with no remainder, that is 8's most favourable possible shape and it
/// still does not carry the table. 4 it is.
#[cfg(target_arch = "x86_64")]
pub(super) const PREFILL_ROW_BLOCK: usize = 4;

/// AVX2 + FMA int4 kernel for one output column and up to
/// [`PREFILL_ROW_BLOCK`] activation rows.
///
/// Decodes each K block's nibbles **once** and drives every row in the tile
/// through the decoded vectors, which is the whole point (see
/// [`PREFILL_ROW_BLOCK`]). Within a row this is instruction-for-instruction the
/// single-column case of [`borrowed_int4_nblock4_avx2`]: the same unpack, the
/// same per-block `blk`, the same `acc = fma(blk, scale, acc)` fold, the same
/// scalar affine `correction`, and one horizontal reduction per row at the end.
/// A `rows == 1` call is therefore bit-identical to
/// `borrowed_int4_nblock4_avx2` with `group == 1`, which
/// `rowblock_matches_nblock_for_a_single_row` asserts, and results differ from
/// the per-element path only by the f32 reassociation that kernel already
/// documents — never in nibble decode.
///
/// `activations` and `activation_sums` are the tile's rows only; `out` is one
/// value per row of the tile.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn borrowed_int4_rowblock_avx2(
    activations: &[f32],
    activation_sums: &[f32],
    rows: usize,
    packed_row: &[u8],
    scales: &BorrowedScales<'_>,
    scale_base: usize,
    zp_row: Option<&[u8]>,
    bias_value: f32,
    layout: NBitsLayout,
    block_count: usize,
    block_size: usize,
    k: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        layout.bits, 4,
        "int4_zero_point() below hard-codes the 4-bit pack; a wider layout \
         would need the generic NBitsLayout::zero_point"
    );

    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0f);
    let packed_block_size = layout.packed_block_size();
    let mut acc = [_mm256_setzero_ps(); PREFILL_ROW_BLOCK];
    let mut correction = [0.0f32; PREFILL_ROW_BLOCK];
    let mut extra = [0.0f32; PREFILL_ROW_BLOCK];

    for block in 0..block_count {
        let depth_start = block * block_size;
        let valid = k.saturating_sub(depth_start).min(block_size);
        let scale = scales.get(scale_base + block);
        let zero_point = int4_zero_point(zp_row, block) as f32;
        let block_values = &packed_row[block * packed_block_size..(block + 1) * packed_block_size];

        if valid != block_size || !block_size.is_multiple_of(32) {
            // Ragged or non-32-multiple tail block: scalar, matching the
            // per-column and `NCols4` paths' scalar fallback exactly.
            for r in 0..rows {
                let activation = &activations[r * k..(r + 1) * k];
                let mut dot = 0.0f32;
                for (byte_index, &byte) in block_values.iter().enumerate() {
                    let within = byte_index * 2;
                    if within < valid {
                        dot += activation[depth_start + within] * (byte & 0x0f) as f32;
                    }
                    if within + 1 < valid {
                        dot += activation[depth_start + within + 1] * (byte >> 4) as f32;
                    }
                }
                extra[r] += dot * scale;
                correction[r] += scale * zero_point * activation_sums[r * block_count + block];
            }
            continue;
        }

        let mut blk = [_mm256_setzero_ps(); PREFILL_ROW_BLOCK];
        for chunk in 0..block_size / 32 {
            // SAFETY: 16 packed bytes per 32-lane chunk are in bounds for this
            // column's block slice; loadu permits unaligned pointers.
            let bytes = unsafe { _mm_loadu_si128(block_values.as_ptr().add(chunk * 16).cast()) };
            let low = _mm_and_si128(bytes, mask);
            let high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            let inter_lo = _mm_unpacklo_epi8(low, high);
            let inter_hi = _mm_unpackhi_epi8(low, high);
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(inter_lo));
            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(inter_lo, 8)));
            let w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(inter_hi));
            let w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(inter_hi, 8)));

            let base = depth_start + chunk * 32;
            for (r, blk_r) in blk.iter_mut().enumerate().take(rows) {
                // SAFETY: `base + 32 <= k` because this is a full block, and
                // row `r` of the tile spans `r * k .. (r + 1) * k`.
                let a = unsafe { activations.as_ptr().add(r * k + base) };
                *blk_r = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(a) }, w0, *blk_r);
                *blk_r = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(a.add(8)) }, w1, *blk_r);
                *blk_r = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(a.add(16)) }, w2, *blk_r);
                *blk_r = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(a.add(24)) }, w3, *blk_r);
            }
        }

        let scale_vector = _mm256_set1_ps(scale);
        for r in 0..rows {
            acc[r] = _mm256_fmadd_ps(blk[r], scale_vector, acc[r]);
            correction[r] += scale * zero_point * activation_sums[r * block_count + block];
        }
    }

    for (r, out_r) in out.iter_mut().enumerate().take(rows) {
        let vector = acc[r];
        let lo = _mm256_castps256_ps128(vector);
        let hi = _mm256_extractf128_ps(vector, 1);
        let sum4 = _mm_add_ps(lo, hi);
        let sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
        let sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 0x55));
        *out_r = bias_value + _mm_cvtss_f32(sum1) + extra[r] - correction[r];
    }
}
