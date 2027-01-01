use super::*;

pub(super) fn decode_mxfp4_base(block: &[u8], output: &mut [f32]) {
    if block[0] == 255 {
        return decode_mxfp4_block(block, output);
    }
    super::super::dequantize_packed::decode_nibbles::<16>(
        &block[1..],
        output,
        decode_e8m0_scale(block[0]) * 0.5,
        &E2M1_DOUBLED,
    );
}

pub(super) fn decode_mxfp4_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), MXFP4_BLOCK_BYTES);
    debug_assert_eq!(output.len(), MXFP4_QK);
    let scale = decode_e8m0_scale(block[0]);
    for j in 0..16 {
        let packed = block[1 + j];
        output[j] = decode_mxfp4_value(packed, scale);
        output[j + 16] = decode_mxfp4_value(packed >> 4, scale);
    }
}

pub(super) fn decode_mxfp4_value(code: u8, scale: f32) -> f32 {
    let value = decode_e2m1(code);
    if value == 0.0 { 0.0 } else { value * scale }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
pub(super) fn e8m0_half_scale(exponent: u8) -> f32 {
    decode_e8m0_scale(exponent) * 0.5
}

#[inline(always)]
pub(super) fn f16_le_to_f32(b0: u8, b1: u8) -> f32 {
    let value = half::f16::from_le_bytes([b0, b1]);
    #[cfg(miri)]
    {
        value.to_f32_const()
    }
    #[cfg(not(miri))]
    {
        value.to_f32()
    }
}

pub(super) fn decode_iq4_nl_block<const REFERENCE: bool>(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_NL_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ4_NL_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    if !REFERENCE {
        super::super::dequantize_packed::decode_nibbles::<16>(
            &block[2..],
            output,
            scale,
            &IQ4_NL_CODEBOOK,
        );
        return;
    }
    for j in 0..16 {
        let packed = block[2 + j];
        output[j] = scale * IQ4_NL_CODEBOOK[(packed & 0x0f) as usize] as f32;
        output[j + 16] = scale * IQ4_NL_CODEBOOK[(packed >> 4) as usize] as f32;
    }
}

pub(super) fn decode_iq4_xs_block<const REFERENCE: bool>(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_XS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let quants = &block[8..];
    for subblock in 0..8 {
        let low = (scales_l[subblock / 2] >> (4 * (subblock % 2))) & 0x0f;
        let high = ((scales_h >> (2 * subblock)) & 0x03) as u8;
        let subscale = scale * f32::from((low | (high << 4)) as i8 - 32);
        let output = &mut output[subblock * 32..][..32];
        let quants = &quants[subblock * 16..][..16];
        if !REFERENCE {
            super::super::dequantize_packed::decode_nibbles::<16>(
                quants,
                output,
                subscale,
                &IQ4_NL_CODEBOOK,
            );
            continue;
        }
        for j in 0..16 {
            output[j] = subscale * IQ4_NL_CODEBOOK[(quants[j] & 0x0f) as usize] as f32;
            output[j + 16] = subscale * IQ4_NL_CODEBOOK[(quants[j] >> 4) as usize] as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) fn decode_mxfp4_block_avx2_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after AVX2 detection.
    unsafe { decode_mxfp4_block_avx2(block, output) }
}

#[cfg(target_arch = "x86_64")]
pub(super) fn decode_iq4_nl_block_avx2_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after AVX2 detection.
    unsafe { decode_iq4_nl_block_avx2(block, output) }
}

#[cfg(target_arch = "x86_64")]
pub(super) fn decode_iq4_xs_block_avx2_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after AVX2 detection.
    unsafe { decode_iq4_xs_block_avx2(block, output) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode_mxfp4_block_avx2(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), MXFP4_BLOCK_BYTES);
    debug_assert_eq!(output.len(), MXFP4_QK);
    if block[0] == 0xff {
        // Preserve `0.0 * NaN -> 0.0` semantics from `decode_mxfp4_value`.
        decode_mxfp4_block(block, output);
        return;
    }
    let half_scale = e8m0_half_scale(block[0]);
    // SAFETY: the block and output lengths above cover the 16-byte load and 32 outputs.
    unsafe {
        decode_nibbles_scaled_avx2(&block[1..], &E2M1_DOUBLED, half_scale, output);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode_iq4_nl_block_avx2(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_NL_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ4_NL_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    // SAFETY: the block and output lengths above cover the 16-byte load and 32 outputs.
    unsafe {
        decode_nibbles_scaled_avx2(&block[2..], &IQ4_NL_CODEBOOK, scale, output);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode_iq4_xs_block_avx2(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_XS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let quants = &block[8..];
    for subblock in 0..8 {
        let low = (scales_l[subblock / 2] >> (4 * (subblock % 2))) & 0x0f;
        let high = ((scales_h >> (2 * subblock)) & 0x03) as u8;
        let subscale = scale * f32::from((low | (high << 4)) as i8 - 32);
        // SAFETY: each subblock owns 16 packed bytes and 32 decoded outputs.
        unsafe {
            decode_nibbles_scaled_avx2(
                &quants[subblock * 16..][..16],
                &IQ4_NL_CODEBOOK,
                subscale,
                &mut output[subblock * 32..][..32],
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode_nibbles_scaled_avx2(
    packed: &[u8],
    codebook: &[i8; 16],
    scale: f32,
    output: &mut [f32],
) {
    use std::arch::x86_64::*;

    debug_assert!(packed.len() >= 16);
    debug_assert!(output.len() >= 32);
    // SAFETY: callers provide at least 16 packed bytes and 32 output elements.
    let (low_values, high_values) = unsafe {
        let bytes = _mm_loadu_si128(packed.as_ptr().cast());
        let mask = _mm_set1_epi8(0x0f);
        let low_indices = _mm_and_si128(bytes, mask);
        let high_indices = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        let table = _mm_loadu_si128(codebook.as_ptr().cast());
        (
            _mm_shuffle_epi8(table, low_indices),
            _mm_shuffle_epi8(table, high_indices),
        )
    };
    let scale = _mm256_set1_ps(scale);
    // SAFETY: each store writes eight elements inside the validated output slice.
    unsafe {
        let low0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low_values));
        let low1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(low_values)));
        let high0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high_values));
        let high1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(high_values)));
        _mm256_storeu_ps(output.as_mut_ptr(), _mm256_mul_ps(low0, scale));
        _mm256_storeu_ps(output.as_mut_ptr().add(8), _mm256_mul_ps(low1, scale));
        _mm256_storeu_ps(output.as_mut_ptr().add(16), _mm256_mul_ps(high0, scale));
        _mm256_storeu_ps(output.as_mut_ptr().add(24), _mm256_mul_ps(high1, scale));
    }
    #[cfg(all(test, debug_assertions))]
    nxrt_quantization::dequantize_packed_conformance::record_vector_lanes(32);
}

#[cfg(target_arch = "aarch64")]
pub(super) fn decode_mxfp4_block_neon_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after NEON detection.
    unsafe { decode_mxfp4_block_neon(block, output) }
}

#[cfg(target_arch = "aarch64")]
pub(super) fn decode_iq4_nl_block_neon_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after NEON detection.
    unsafe { decode_iq4_nl_block_neon(block, output) }
}

#[cfg(target_arch = "aarch64")]
pub(super) fn decode_iq4_xs_block_neon_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder selects this wrapper only after NEON detection.
    unsafe { decode_iq4_xs_block_neon(block, output) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_mxfp4_block_neon(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), MXFP4_BLOCK_BYTES);
    debug_assert_eq!(output.len(), MXFP4_QK);
    if block[0] == 0xff {
        // Preserve `0.0 * NaN -> 0.0` semantics from `decode_mxfp4_value`.
        decode_mxfp4_block(block, output);
        return;
    }
    let half_scale = e8m0_half_scale(block[0]);
    // SAFETY: the block and output lengths above cover the 16-byte load and 32 outputs.
    unsafe {
        decode_nibbles_scaled_neon(&block[1..], &E2M1_DOUBLED, half_scale, output);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_iq4_nl_block_neon(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_NL_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ4_NL_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    // SAFETY: the block and output lengths above cover the 16-byte load and 32 outputs.
    unsafe {
        decode_nibbles_scaled_neon(&block[2..], &IQ4_NL_CODEBOOK, scale, output);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_iq4_xs_block_neon(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ4_XS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = f16_le_to_f32(block[0], block[1]);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let quants = &block[8..];
    for subblock in 0..8 {
        let low = (scales_l[subblock / 2] >> (4 * (subblock % 2))) & 0x0f;
        let high = ((scales_h >> (2 * subblock)) & 0x03) as u8;
        let subscale = scale * f32::from((low | (high << 4)) as i8 - 32);
        // SAFETY: each subblock owns 16 packed bytes and 32 decoded outputs.
        unsafe {
            decode_nibbles_scaled_neon(
                &quants[subblock * 16..][..16],
                &IQ4_NL_CODEBOOK,
                subscale,
                &mut output[subblock * 32..][..32],
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_nibbles_scaled_neon(
    packed: &[u8],
    codebook: &[i8; 16],
    scale: f32,
    output: &mut [f32],
) {
    use std::arch::aarch64::*;

    debug_assert!(packed.len() >= 16);
    debug_assert!(output.len() >= 32);
    // SAFETY: callers provide at least 16 packed bytes and 32 output elements.
    unsafe {
        let bytes = vld1q_u8(packed.as_ptr());
        let mask = vdupq_n_u8(0x0f);
        let low_indices = vandq_u8(bytes, mask);
        let high_indices = vshrq_n_u8::<4>(bytes);
        let table = vld1q_s8(codebook.as_ptr());
        let low_i8 = vqtbl1q_s8(table, low_indices);
        let high_i8 = vqtbl1q_s8(table, high_indices);
        let vscale = vdupq_n_f32(scale);

        let dst = output.as_mut_ptr();
        let lo01 = vmovl_s8(vget_low_s8(low_i8));
        let lo23 = vmovl_high_s8(low_i8);
        let hi01 = vmovl_s8(vget_low_s8(high_i8));
        let hi23 = vmovl_high_s8(high_i8);

        vst1q_f32(
            dst,
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo01))), vscale),
        );
        vst1q_f32(
            dst.add(4),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo01)), vscale),
        );
        vst1q_f32(
            dst.add(8),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo23))), vscale),
        );
        vst1q_f32(
            dst.add(12),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo23)), vscale),
        );
        vst1q_f32(
            dst.add(16),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi01))), vscale),
        );
        vst1q_f32(
            dst.add(20),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi01)), vscale),
        );
        vst1q_f32(
            dst.add(24),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi23))), vscale),
        );
        vst1q_f32(
            dst.add(28),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi23)), vscale),
        );
    }
    #[cfg(all(test, debug_assertions))]
    nxrt_quantization::dequantize_packed_conformance::record_vector_lanes(32);
}

#[cfg(target_arch = "aarch64")]
pub(super) fn decode_iq3_s_neon_dispatch(block: &[u8], output: &mut [f32]) {
    // SAFETY: BlockFormat::decoder checks NEON before selecting this decoder.
    unsafe { decode_iq3_s_neon(block, output) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_iq3_s_neon(block: &[u8], output: &mut [f32]) {
    use std::arch::aarch64::*;
    assert_eq!(block.len(), IQ3_S_BLOCK_BYTES);
    assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let bits = vcreate_u8(0x8040201008040201);
    for group in 0..8 {
        let nibble = (block[106 + group / 2] >> (4 * (group % 2))) & 15;
        let delta = vdupq_n_f32(scale * f32::from(1 + 2 * nibble));
        let high = block[66 + group];
        for pair in 0..4 {
            let offset = group * 8 + pair * 2;
            let grid = |i: usize| {
                let index = usize::from(block[2 + offset + i])
                    | (usize::from((high >> (pair * 2 + i)) & 1) << 8);
                u64::from(IQ3S_GRID[index])
            };
            let magnitudes = vcreate_u8(grid(0) | (grid(1) << 32));
            let signs = vtst_u8(vdup_n_u8(block[74 + offset / 2]), bits);
            // Apply signs to the small integer magnitudes before widening.
            let signed = vmovl_s8(vreinterpret_s8_u8(vsub_u8(
                veor_u8(magnitudes, signs),
                signs,
            )));
            let lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(signed)));
            let hi = vcvtq_f32_s32(vmovl_high_s16(signed));
            // SAFETY: each pair fills eight consecutive lanes in the checked 256-lane output.
            unsafe {
                let dst = output.as_mut_ptr().add(4 * offset);
                vst1q_f32(dst, vmulq_f32(delta, lo));
                vst1q_f32(dst.add(4), vmulq_f32(delta, hi));
            }
        }
    }
    #[cfg(all(test, debug_assertions))]
    nxrt_quantization::dequantize_packed_conformance::record_vector_lanes(256);
}

/// Both IQ2 and IQ3 store eight positive, signed-byte-sized magnitudes
/// per sign mask. Expand signs before widening so a whole group can be
/// converted together. This also handles IQ3
/// groups assembled from two independent four-lane dictionary entries.
#[inline(always)]
pub(super) fn signed_grid<const REFERENCE: bool>(
    grid: u64,
    signs: u8,
    scale: f32,
    out: &mut [f32],
) {
    let out = &mut out[..8];
    let mags = grid.to_le_bytes();
    if !REFERENCE {
        let codes = std::array::from_fn(|i| {
            let mask = 0u8.wrapping_sub((signs >> i) & 1);
            (mags[i] ^ mask).wrapping_sub(mask) as i8
        });
        nxrt_quantization::Reconstruction::Scale(scale)
            .write(codes, out.try_into().expect("eight IQ lanes"));
        return;
    }
    for i in 0..8 {
        let mask = 0u8.wrapping_sub((signs >> i) & 1);
        let signed = (mags[i] ^ mask).wrapping_sub(mask) as i8;
        out[i] = scale * f32::from(signed);
    }
}

#[inline(always)]
pub(super) fn offset_grid<const REFERENCE: bool>(
    grid: u64,
    delta: f32,
    scale: f32,
    out: &mut [f32],
) {
    if !REFERENCE {
        nxrt_quantization::Reconstruction::Offset(scale, delta).write(
            grid.to_le_bytes().map(|x| x as i8),
            (&mut out[..8]).try_into().expect("eight IQ lanes"),
        );
        return;
    }
    for (y, q) in out[..8].iter_mut().zip(grid.to_le_bytes()) {
        *y = scale * (f32::from(q as i8) + delta);
    }
}

pub(super) fn decode_iq3_s_block<const REFERENCE: bool>(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ3_S_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..66];
    let high_bits = &block[66..74];
    let signs = &block[74..106];
    let scales = &block[106..110];

    for group64 in 0..4 {
        let packed_scale = scales[group64];
        for half in 0..2 {
            let subscale = scale * f32::from(1 + 2 * ((packed_scale >> (4 * half)) & 0x0f));
            let qh = high_bits[group64 * 2 + half];
            let quant_base = group64 * 16 + half * 8;
            let sign_base = group64 * 8 + half * 4;
            let output_base = group64 * 64 + half * 32;
            for vector in 0..4 {
                let index0 = usize::from(quants[quant_base + 2 * vector])
                    | (usize::from((qh >> (2 * vector)) & 1) << 8);
                let index1 = usize::from(quants[quant_base + 2 * vector + 1])
                    | (usize::from((qh >> (2 * vector + 1)) & 1) << 8);
                let grid0 = IQ3S_GRID[index0];
                let grid1 = IQ3S_GRID[index1];
                let sign_mask = signs[sign_base + vector];
                let vector_base = output_base + vector * 8;
                signed_grid::<REFERENCE>(
                    u64::from(grid0) | (u64::from(grid1) << 32),
                    sign_mask,
                    subscale,
                    &mut output[vector_base..],
                );
            }
        }
    }
}

pub(super) fn decode_iq3_xxs_block<const REFERENCE: bool>(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ3_XXS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..66];
    let scales_and_signs = &block[66..98];

    for group32 in 0..8 {
        let metadata_base = group32 * 4;
        let metadata = u32::from_le_bytes([
            scales_and_signs[metadata_base],
            scales_and_signs[metadata_base + 1],
            scales_and_signs[metadata_base + 2],
            scales_and_signs[metadata_base + 3],
        ]);
        let subscale = scale * (0.5 + (metadata >> 28) as f32) * 0.5;
        let quant_base = group32 * 8;
        for vector in 0..4 {
            let sign_mask = IQ2XS_SIGNS[((metadata >> (7 * vector)) & 127) as usize];
            let grid0 = IQ3XXS_GRID[quants[quant_base + 2 * vector] as usize];
            let grid1 = IQ3XXS_GRID[quants[quant_base + 2 * vector + 1] as usize];
            let output_base = group32 * 32 + vector * 8;
            signed_grid::<REFERENCE>(
                u64::from(grid0) | (u64::from(grid1) << 32),
                sign_mask,
                subscale,
                &mut output[output_base..],
            );
        }
    }
}

pub(super) fn decode_iq2_s_block<const REFERENCE: bool>(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ2_S_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..34];
    let signs = &block[34..66];
    let high_bits = &block[66..74];
    let scales = &block[74..82];

    for (group32, &packed_scale) in scales.iter().enumerate() {
        let qh = high_bits[group32];
        for vector in 0..4 {
            let subscale =
                scale * (0.5 + ((packed_scale >> (4 * (vector / 2))) & 0x0f) as f32) * 0.25;
            let index = usize::from(quants[group32 * 4 + vector])
                | (usize::from((qh >> (2 * vector)) & 0x03) << 8);
            let grid = IQ2S_GRID[index];
            let sign_mask = signs[group32 * 4 + vector];
            let output_base = group32 * 32 + vector * 8;
            signed_grid::<REFERENCE>(grid, sign_mask, subscale, &mut output[output_base..]);
        }
    }
}

pub(super) fn decode_iq2_xs_block<const REFERENCE: bool>(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ2_XS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..66];
    let scales = &block[66..74];

    for (group32, &packed_scale) in scales.iter().enumerate() {
        for vector in 0..4 {
            let quant_base = group32 * 8 + vector * 2;
            let quant = u16::from_le_bytes([quants[quant_base], quants[quant_base + 1]]);
            let subscale =
                scale * (0.5 + ((packed_scale >> (4 * (vector / 2))) & 0x0f) as f32) * 0.25;
            let grid = IQ2XS_GRID[usize::from(quant & 511)];
            let sign_mask = IQ2XS_SIGNS[usize::from(quant >> 9)];
            let output_base = group32 * 32 + vector * 8;
            signed_grid::<REFERENCE>(grid, sign_mask, subscale, &mut output[output_base..]);
        }
    }
}

pub(super) fn decode_iq2_xxs_block<const REFERENCE: bool>(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ2_XXS_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    for group32 in 0..8 {
        let base = 2 + group32 * 8;
        let metadata = u32::from_le_bytes([
            block[base + 4],
            block[base + 5],
            block[base + 6],
            block[base + 7],
        ]);
        let subscale = scale * (0.5 + (metadata >> 28) as f32) * 0.25;
        for vector in 0..4 {
            let grid = IQ2XXS_GRID[block[base + vector] as usize];
            let sign_mask = IQ2XS_SIGNS[((metadata >> (7 * vector)) & 127) as usize];
            let output_base = group32 * 32 + vector * 8;
            signed_grid::<REFERENCE>(grid, sign_mask, subscale, &mut output[output_base..]);
        }
    }
}

pub(super) fn decode_iq1_s_block<const REFERENCE: bool>(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ1_S_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let quants = &block[2..34];
    let high_bits = &block[34..50];

    for group32 in 0..8 {
        let high_base = group32 * 2;
        let qh = u16::from_le_bytes([high_bits[high_base], high_bits[high_base + 1]]);
        let subscale = scale * f32::from(2 * ((qh >> 12) & 7) + 1);
        let delta = if qh & 0x8000 != 0 {
            -IQ1_S_DELTA
        } else {
            IQ1_S_DELTA
        };
        for vector in 0..4 {
            let index = usize::from(quants[group32 * 4 + vector])
                | (usize::from((qh >> (3 * vector)) & 7) << 8);
            let grid = IQ1S_GRID[index];
            let output_base = group32 * 32 + vector * 8;
            offset_grid::<REFERENCE>(grid, delta, subscale, &mut output[output_base..]);
        }
    }
}

pub(super) fn decode_iq1_m_block<const REFERENCE: bool>(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), IQ1_M_BLOCK_BYTES);
    debug_assert_eq!(output.len(), IQ_SUPER_QK);
    let quants = &block[..32];
    let high_bits = &block[32..48];
    let scales = &block[48..56];
    let packed_scales = [
        u16::from_le_bytes([scales[0], scales[1]]),
        u16::from_le_bytes([scales[2], scales[3]]),
        u16::from_le_bytes([scales[4], scales[5]]),
        u16::from_le_bytes([scales[6], scales[7]]),
    ];
    let scale_bits = (packed_scales[0] >> 12)
        | ((packed_scales[1] >> 8) & 0x00f0)
        | ((packed_scales[2] >> 4) & 0x0f00)
        | (packed_scales[3] & 0xf000);
    let scale = half::f16::from_bits(scale_bits).to_f32();

    for group32 in 0..8 {
        let packed_scale = packed_scales[group32 / 2];
        let scale_shift = 6 * (group32 % 2);
        let subscale1 = scale * f32::from(2 * ((packed_scale >> scale_shift) & 7) + 1);
        let subscale2 = scale * f32::from(2 * ((packed_scale >> (scale_shift + 3)) & 7) + 1);
        for vector in 0..4 {
            let qh = high_bits[group32 * 2 + vector / 2];
            let high_shift = 4 * (vector % 2);
            let index = usize::from(quants[group32 * 4 + vector])
                | (usize::from((qh >> high_shift) & 7) << 8);
            let delta = if qh & (0x08 << high_shift) != 0 {
                -IQ1_M_DELTA
            } else {
                IQ1_M_DELTA
            };
            let subscale = if vector < 2 { subscale1 } else { subscale2 };
            let grid = IQ1S_GRID[index];
            let output_base = group32 * 32 + vector * 8;
            offset_grid::<REFERENCE>(grid, delta, subscale, &mut output[output_base..]);
        }
    }
}

pub(super) fn decode_q2_k_block(block: &[u8], output: &mut [f32]) {
    nxrt_quantization::dequantize_gguf_block(
        nxrt_ir::dequantize_packed::Format::Q2K,
        block,
        output,
    )
    .expect("validated canonical K-format block and output widths");
}

pub(super) fn decode_q3_k_block(block: &[u8], output: &mut [f32]) {
    nxrt_quantization::dequantize_gguf_block(
        nxrt_ir::dequantize_packed::Format::Q3K,
        block,
        output,
    )
    .expect("validated canonical K-format block and output widths");
}

pub(super) fn decode_q5_k_block(block: &[u8], output: &mut [f32]) {
    nxrt_quantization::dequantize_gguf_block(
        nxrt_ir::dequantize_packed::Format::Q5K,
        block,
        output,
    )
    .expect("validated canonical K-format block and output widths");
}

pub(super) fn decode_q6_k_block(block: &[u8], output: &mut [f32]) {
    nxrt_quantization::dequantize_gguf_block(
        nxrt_ir::dequantize_packed::Format::Q6K,
        block,
        output,
    )
    .expect("validated canonical K-format block and output widths");
}
