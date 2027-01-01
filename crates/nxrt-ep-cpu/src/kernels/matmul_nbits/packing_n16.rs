use super::*;

#[cfg(test)]
pub(super) fn prepack_n16_sdot_from_bytes(
    packed: &[u8],
    scales: Vec<f32>,
    zero_points: Option<&[u8]>,
    n: usize,
    k: usize,
    bits: usize,
    block_size: usize,
) -> PackedN16SdotWeight {
    debug_assert!(matches!(bits, 4 | 8));
    debug_assert!(block_size.is_multiple_of(N16_SDOT_K_GROUP));
    let k_blocks = k.div_ceil(block_size);
    let packed_block_size = block_size * bits / 8;
    let groups_per_block = block_size / N16_SDOT_K_GROUP;
    let tile_count = n.div_ceil(N16_SDOT_OUTPUTS);
    let tile_stride = k_blocks * groups_per_block * N16_SDOT_OUTPUTS * N16_SDOT_K_GROUP;
    let zero_point_row_size = (k_blocks * bits).div_ceil(8);
    let midpoint = 1i16 << (bits - 1);
    let mut values = vec![0i8; tile_count * tile_stride];
    let mut zero_point_offsets = vec![0i16; n * k_blocks];

    for output in 0..n {
        let tile = output / N16_SDOT_OUTPUTS;
        let lane = output % N16_SDOT_OUTPUTS;
        for block in 0..k_blocks {
            let zero_point = zero_points.map_or(midpoint as u8, |points| {
                unpack_nbits(
                    &points[output * zero_point_row_size
                        ..output * zero_point_row_size + zero_point_row_size],
                    block,
                    bits,
                )
            });
            zero_point_offsets[output * k_blocks + block] = midpoint - zero_point as i16;
            for group in 0..groups_per_block {
                for kk in 0..N16_SDOT_K_GROUP {
                    let within_block = group * N16_SDOT_K_GROUP + kk;
                    let depth = block * block_size + within_block;
                    let centered = if depth < k {
                        let block_start = (output * k_blocks + block) * packed_block_size;
                        let q = unpack_nbits(
                            &packed[block_start..block_start + packed_block_size],
                            within_block,
                            bits,
                        );
                        q as i16 - midpoint
                    } else {
                        0
                    };
                    let index = tile * tile_stride
                        + (block * groups_per_block + group) * N16_SDOT_OUTPUTS * N16_SDOT_K_GROUP
                        + lane * N16_SDOT_K_GROUP
                        + kk;
                    values[index] = centered as i8;
                }
            }
        }
    }

    PackedN16SdotWeight {
        values,
        scales,
        zero_point_offsets,
    }
}

#[cfg(test)]
#[inline]
pub(super) fn unpack_nbits(packed: &[u8], index: usize, bits: usize) -> u8 {
    if bits == 8 {
        packed[index]
    } else {
        let values_per_byte = 8 / bits;
        let mask = (1u8 << bits) - 1;
        (packed[index / values_per_byte] >> ((index % values_per_byte) * bits)) & mask
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn n16_sdot_matmul_m1(
    activation: &[f32],
    weight: &PackedN16SdotWeight,
    result: &mut [f32],
    k: usize,
    n: usize,
    block_size: usize,
    dot_kernel: DotKernel,
) {
    debug_assert!(block_size.is_multiple_of(N16_SDOT_K_GROUP));
    let k_blocks = k.div_ceil(block_size);
    let padded_k = k_blocks * block_size;
    let groups_per_block = block_size / N16_SDOT_K_GROUP;
    debug_assert_eq!(activation.len(), k);
    debug_assert_eq!(weight.scales.len(), n * k_blocks);
    debug_assert_eq!(weight.zero_point_offsets.len(), n * k_blocks);
    debug_assert_eq!(result.len(), n);

    let (activation, activation_scales) =
        quantize_activation_signed(activation, padded_k, block_size);
    let activation_sums = activation_signed_block_sums(&activation, k_blocks, block_size);
    #[cfg(test)]
    N16_SDOT_M1_TEST_CALLS.fetch_add(1, Ordering::Relaxed);

    let compute = |output_start: usize, outputs: &mut [f32]| {
        #[cfg(target_arch = "aarch64")]
        if matches!(dot_kernel, DotKernel::NeonDot) {
            // SAFETY: `DotKernel::NeonDot` is selected only after runtime dotprod
            // detection; the prepack layout is validated by the debug assertions.
            unsafe {
                n16_sdot_matmul_m1_neon_dot(
                    &activation,
                    &activation_scales,
                    &activation_sums,
                    weight,
                    output_start,
                    outputs,
                    n,
                    k_blocks,
                    groups_per_block,
                );
            }
            return;
        }

        let _ = dot_kernel;
        n16_sdot_matmul_m1_scalar(
            &activation,
            &activation_scales,
            &activation_sums,
            weight,
            output_start,
            outputs,
            k_blocks,
            groups_per_block,
        );
    };
    parallel_n16_output_rows(result, padded_k, compute);
}

#[cfg(test)]
pub(super) fn parallel_n16_output_rows<F>(result: &mut [f32], k: usize, compute: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if let Some(spmd) = spmd_decode_active() {
        spmd.dispatch_output_rows_indexed(result, N16_SDOT_OUTPUTS, &|_, start, outputs| {
            compute(start, outputs)
        });
        return;
    }
    if let Some(numa) = numa_decode_active() {
        numa.dispatch_output_rows(result, k, &compute);
        return;
    }
    let chunk = output_chunk_len(result.len(), k);
    let chunk = if chunk < result.len() {
        chunk.div_ceil(N16_SDOT_OUTPUTS) * N16_SDOT_OUTPUTS
    } else {
        chunk
    };
    if chunk < result.len() {
        result
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(chunk_index, outputs)| compute(chunk_index * chunk, outputs));
    } else {
        compute(0, result);
    }
}

#[cfg(test)]
pub(super) fn activation_signed_block_sums(
    activation: &[i8],
    k_blocks: usize,
    block_size: usize,
) -> Vec<i32> {
    let mut sums = vec![0i32; k_blocks];
    for (block, sum) in sums.iter_mut().enumerate() {
        let start = block * block_size;
        let end = start + block_size;
        *sum = activation[start..end]
            .iter()
            .map(|&value| value as i32)
            .sum();
    }
    sums
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn n16_sdot_matmul_m1_scalar(
    activation: &[i8],
    activation_scales: &[f32],
    activation_sums: &[i32],
    weight: &PackedN16SdotWeight,
    output_start: usize,
    result: &mut [f32],
    k_blocks: usize,
    groups_per_block: usize,
) {
    for (offset, output_value) in result.iter_mut().enumerate() {
        let output = output_start + offset;
        *output_value = n16_sdot_int4_output_scalar(
            activation,
            activation_scales,
            activation_sums,
            weight,
            output,
            k_blocks,
            groups_per_block,
        );
    }
}

#[cfg(test)]
pub(super) fn n16_sdot_int4_output_scalar(
    activation: &[i8],
    activation_scales: &[f32],
    activation_sums: &[i32],
    weight: &PackedN16SdotWeight,
    output: usize,
    k_blocks: usize,
    groups_per_block: usize,
) -> f32 {
    let tile_stride = k_blocks * groups_per_block * N16_SDOT_OUTPUTS * N16_SDOT_K_GROUP;
    let tile = output / N16_SDOT_OUTPUTS;
    let lane = output % N16_SDOT_OUTPUTS;
    let mut total = 0.0f32;
    for block in 0..k_blocks {
        let mut dot =
            weight.zero_point_offsets[output * k_blocks + block] as i32 * activation_sums[block];
        for group in 0..groups_per_block {
            let base = tile * tile_stride
                + (block * groups_per_block + group) * N16_SDOT_OUTPUTS * N16_SDOT_K_GROUP
                + lane * N16_SDOT_K_GROUP;
            let activation_base =
                block * groups_per_block * N16_SDOT_K_GROUP + group * N16_SDOT_K_GROUP;
            for kk in 0..N16_SDOT_K_GROUP {
                dot += weight.values[base + kk] as i32 * activation[activation_base + kk] as i32;
            }
        }
        total += dot as f32 * (weight.scales[output * k_blocks + block] * activation_scales[block]);
    }
    total
}

#[cfg(test)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(super) fn n16_sdot_u8_i16_matmul_m1(
    activation: &[f32],
    weight: &PackedN16SdotWeight,
    result: &mut [f32],
    k: usize,
    n: usize,
    block_size: usize,
    dot_kernel: DotKernel,
) {
    debug_assert_eq!(block_size, 128);
    let k_blocks = k.div_ceil(block_size);
    let k_groups_32 = k.div_ceil(32);
    debug_assert_eq!(activation.len(), k);
    debug_assert_eq!(weight.scales.len(), n * k_blocks);
    debug_assert_eq!(weight.zero_point_offsets.len(), n * k_blocks);
    debug_assert_eq!(result.len(), n);

    let mut quantized = vec![0i16; k];
    let mut group_scales = vec![0.0f32; k_groups_32];
    let mut group_sums = vec![0i32; k_groups_32];
    let mut block_activation_sums = vec![0.0f32; k_blocks];
    for group in 0..k_groups_32 {
        let start = group * 32;
        let end = (start + 32).min(k);
        group_scales[group] =
            quantize_block_i16(&activation[start..end], &mut quantized[start..end]);
        group_sums[group] = quantized[start..end]
            .iter()
            .map(|&value| value as i32)
            .sum();
    }
    for block in 0..k_blocks {
        let start = block * block_size;
        let end = (start + block_size).min(k);
        block_activation_sums[block] = activation[start..end].iter().sum();
    }
    #[cfg(test)]
    N16_SDOT_M1_TEST_CALLS.fetch_add(1, Ordering::Relaxed);

    let compute = |output_start: usize, outputs: &mut [f32]| {
        #[cfg(target_arch = "aarch64")]
        if matches!(dot_kernel, DotKernel::NeonDot) {
            // SAFETY: `DotKernel::NeonDot` is selected only after runtime dotprod
            // detection; block/group sizes are fixed by the guards above.
            unsafe {
                n16_sdot_u8_i16_matmul_m1_neon_dot(
                    &quantized,
                    &group_scales,
                    &group_sums,
                    &block_activation_sums,
                    weight,
                    output_start,
                    outputs,
                    n,
                    k_blocks,
                );
            }
            return;
        }

        let _ = dot_kernel;
        n16_sdot_u8_i16_matmul_m1_scalar(
            &quantized,
            &group_scales,
            &group_sums,
            &block_activation_sums,
            weight,
            output_start,
            outputs,
            k_blocks,
        );
    };
    parallel_n16_output_rows(result, k, compute);
}

#[cfg(test)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(super) fn n16_sdot_u8_i16_matmul_m1_scalar(
    activation: &[i16],
    group_scales: &[f32],
    group_sums: &[i32],
    block_activation_sums: &[f32],
    weight: &PackedN16SdotWeight,
    output_start: usize,
    result: &mut [f32],
    k_blocks: usize,
) {
    for (offset, output_value) in result.iter_mut().enumerate() {
        let output = output_start + offset;
        *output_value = n16_sdot_bits8_output_scalar(
            activation,
            group_scales,
            group_sums,
            block_activation_sums,
            weight,
            output,
            k_blocks,
        );
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(super) fn n16_sdot_bits8_output_scalar(
    activation: &[i16],
    group_scales: &[f32],
    group_sums: &[i32],
    block_activation_sums: &[f32],
    weight: &PackedN16SdotWeight,
    output: usize,
    k_blocks: usize,
) -> f32 {
    let groups_per_block = 4usize;
    let groups_per_block_4 = 32 / N16_SDOT_K_GROUP;
    let tile_stride = k_blocks * 128 / N16_SDOT_K_GROUP * N16_SDOT_OUTPUTS * N16_SDOT_K_GROUP;
    let tile = output / N16_SDOT_OUTPUTS;
    let lane = output % N16_SDOT_OUTPUTS;
    let mut total = 0.0f32;
    for (block, &block_sum) in block_activation_sums.iter().enumerate().take(k_blocks) {
        let mut product = 0.0f32;
        for group_in_block in 0..groups_per_block {
            let group = block * groups_per_block + group_in_block;
            let mut centered_dot = 0i32;
            for sub in 0..groups_per_block_4 {
                let group4 = group_in_block * groups_per_block_4 + sub;
                let base = tile * tile_stride
                    + (block * 128 / N16_SDOT_K_GROUP + group4)
                        * N16_SDOT_OUTPUTS
                        * N16_SDOT_K_GROUP
                    + lane * N16_SDOT_K_GROUP;
                let activation_base = group * 32 + sub * N16_SDOT_K_GROUP;
                for kk in 0..N16_SDOT_K_GROUP {
                    if activation_base + kk < activation.len() {
                        centered_dot += weight.values[base + kk] as i32
                            * activation[activation_base + kk] as i32;
                    }
                }
            }
            let q_dot = centered_dot + 128 * group_sums[group];
            product += group_scales[group] * q_dot as f32;
        }
        let scale = weight.scales[output * k_blocks + block];
        let zero_point = 128i32 - weight.zero_point_offsets[output * k_blocks + block] as i32;
        total += scale * product - scale * zero_point as f32 * block_sum;
    }
    total
}

#[cfg(all(test, target_arch = "aarch64"))]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn n16_sdot_matmul_m1_neon_dot(
    activation: &[i8],
    activation_scales: &[f32],
    activation_sums: &[i32],
    weight: &PackedN16SdotWeight,
    output_start: usize,
    result: &mut [f32],
    n: usize,
    k_blocks: usize,
    groups_per_block: usize,
) {
    let mut offset = 0usize;
    while offset < result.len() {
        let output = output_start + offset;
        if output.is_multiple_of(4) && output + 4 <= n && offset + 4 <= result.len() {
            let out = unsafe {
                n16_sdot_int4_quad_neon(
                    activation,
                    activation_scales,
                    activation_sums,
                    weight,
                    output,
                    k_blocks,
                    groups_per_block,
                )
            };
            result[offset..offset + 4].copy_from_slice(&out);
            offset += 4;
        } else {
            result[offset] = n16_sdot_int4_output_scalar(
                activation,
                activation_scales,
                activation_sums,
                weight,
                output,
                k_blocks,
                groups_per_block,
            );
            offset += 1;
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn n16_sdot_int4_quad_neon(
    activation: &[i8],
    activation_scales: &[f32],
    activation_sums: &[i32],
    weight: &PackedN16SdotWeight,
    output_start: usize,
    k_blocks: usize,
    groups_per_block: usize,
) -> [f32; 4] {
    use std::arch::aarch64::*;

    debug_assert!(output_start.is_multiple_of(4));
    let tile_stride = k_blocks * groups_per_block * N16_SDOT_OUTPUTS * N16_SDOT_K_GROUP;
    let tile = output_start / N16_SDOT_OUTPUTS;
    let quad = (output_start % N16_SDOT_OUTPUTS) / 4;
    let mut acc_f32 = vdupq_n_f32(0.0);
    for block in 0..k_blocks {
        let mut acc_i32 = vdupq_n_s32(0);
        for group in 0..groups_per_block {
            let activation_base =
                block * groups_per_block * N16_SDOT_K_GROUP + group * N16_SDOT_K_GROUP;
            let word = u32::from_le_bytes([
                activation[activation_base] as u8,
                activation[activation_base + 1] as u8,
                activation[activation_base + 2] as u8,
                activation[activation_base + 3] as u8,
            ]);
            let act = vreinterpretq_s8_u32(vdupq_n_u32(word));
            let weight_base = tile * tile_stride
                + (block * groups_per_block + group) * N16_SDOT_OUTPUTS * N16_SDOT_K_GROUP
                + quad * 4 * N16_SDOT_K_GROUP;
            let weights = unsafe { vld1q_s8(weight.values.as_ptr().add(weight_base)) };
            acc_i32 = unsafe { sdot_i8x16(acc_i32, act, weights) };
        }
        let mut correction = [0i32; 4];
        let mut scale = [0.0f32; 4];
        for lane in 0..4 {
            let output = output_start + lane;
            correction[lane] = weight.zero_point_offsets[output * k_blocks + block] as i32
                * activation_sums[block];
            scale[lane] = weight.scales[output * k_blocks + block];
        }
        let corr = unsafe { vld1q_s32(correction.as_ptr()) };
        let block_i32 = vaddq_s32(acc_i32, corr);
        let block_f32 = vcvtq_f32_s32(block_i32);
        let scales = vmulq_n_f32(
            unsafe { vld1q_f32(scale.as_ptr()) },
            activation_scales[block],
        );
        acc_f32 = vaddq_f32(acc_f32, vmulq_f32(block_f32, scales));
    }
    let mut out = [0.0f32; 4];
    unsafe { vst1q_f32(out.as_mut_ptr(), acc_f32) };
    out
}

#[cfg(all(test, target_arch = "aarch64"))]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(super) unsafe fn n16_sdot_u8_i16_matmul_m1_neon_dot(
    activation: &[i16],
    group_scales: &[f32],
    group_sums: &[i32],
    block_activation_sums: &[f32],
    weight: &PackedN16SdotWeight,
    output_start: usize,
    result: &mut [f32],
    n: usize,
    k_blocks: usize,
) {
    let mut offset = 0usize;
    while offset < result.len() {
        let output = output_start + offset;
        if output.is_multiple_of(4) && output + 4 <= n && offset + 4 <= result.len() {
            let out = unsafe {
                n16_sdot_bits8_quad_neon(
                    activation,
                    group_scales,
                    group_sums,
                    block_activation_sums,
                    weight,
                    output,
                    k_blocks,
                )
            };
            result[offset..offset + 4].copy_from_slice(&out);
            offset += 4;
        } else {
            result[offset] = n16_sdot_bits8_output_scalar(
                activation,
                group_scales,
                group_sums,
                block_activation_sums,
                weight,
                output,
                k_blocks,
            );
            offset += 1;
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(super) unsafe fn n16_sdot_bits8_quad_neon(
    activation: &[i16],
    group_scales: &[f32],
    group_sums: &[i32],
    block_activation_sums: &[f32],
    weight: &PackedN16SdotWeight,
    output_start: usize,
    k_blocks: usize,
) -> [f32; 4] {
    use std::arch::aarch64::*;

    debug_assert!(output_start.is_multiple_of(4));
    let groups_per_block = 4usize;
    let groups_per_block_4 = 32 / N16_SDOT_K_GROUP;
    let tile_stride = k_blocks * 128 / N16_SDOT_K_GROUP * N16_SDOT_OUTPUTS * N16_SDOT_K_GROUP;
    let tile = output_start / N16_SDOT_OUTPUTS;
    let quad = (output_start % N16_SDOT_OUTPUTS) / 4;
    let mut total = vdupq_n_f32(0.0);
    for block in 0..k_blocks {
        let mut product = vdupq_n_f32(0.0);
        for group_in_block in 0..groups_per_block {
            let group = block * groups_per_block + group_in_block;
            let mut acc_hi = vdupq_n_s32(0);
            let mut acc_lo = vdupq_n_s32(0);
            for sub in 0..groups_per_block_4 {
                let group4 = group_in_block * groups_per_block_4 + sub;
                let activation_base = group * 32 + sub * N16_SDOT_K_GROUP;
                let mut hi_bytes = [0i8; 4];
                let mut lo_bytes = [0i8; 4];
                for kk in 0..N16_SDOT_K_GROUP {
                    let value = activation.get(activation_base + kk).copied().unwrap_or(0);
                    let hi = value.div_euclid(256) as i8;
                    let lo_center = (value - i16::from(hi) * 256 - 128) as i8;
                    hi_bytes[kk] = hi;
                    lo_bytes[kk] = lo_center;
                }
                let hi_word = u32::from_le_bytes([
                    hi_bytes[0] as u8,
                    hi_bytes[1] as u8,
                    hi_bytes[2] as u8,
                    hi_bytes[3] as u8,
                ]);
                let lo_word = u32::from_le_bytes([
                    lo_bytes[0] as u8,
                    lo_bytes[1] as u8,
                    lo_bytes[2] as u8,
                    lo_bytes[3] as u8,
                ]);
                let hi_vec = vreinterpretq_s8_u32(vdupq_n_u32(hi_word));
                let lo_vec = vreinterpretq_s8_u32(vdupq_n_u32(lo_word));
                let weight_base = tile * tile_stride
                    + (block * 128 / N16_SDOT_K_GROUP + group4)
                        * N16_SDOT_OUTPUTS
                        * N16_SDOT_K_GROUP
                    + quad * 4 * N16_SDOT_K_GROUP;
                let weights = unsafe { vld1q_s8(weight.values.as_ptr().add(weight_base)) };
                acc_hi = unsafe { sdot_i8x16(acc_hi, hi_vec, weights) };
                acc_lo = unsafe { sdot_i8x16(acc_lo, lo_vec, weights) };
            }
            let q_dot = vaddq_s32(
                vaddq_s32(acc_lo, vmulq_n_s32(acc_hi, 256)),
                vdupq_n_s32(128 * group_sums[group]),
            );
            product = vaddq_f32(
                product,
                vmulq_n_f32(vcvtq_f32_s32(q_dot), group_scales[group]),
            );
        }
        let mut scales = [0.0f32; 4];
        let mut zero_points = [0.0f32; 4];
        for lane in 0..4 {
            let output = output_start + lane;
            scales[lane] = weight.scales[output * k_blocks + block];
            zero_points[lane] =
                (128i32 - weight.zero_point_offsets[output * k_blocks + block] as i32) as f32;
        }
        let scale_vec = unsafe { vld1q_f32(scales.as_ptr()) };
        let zp_vec = unsafe { vld1q_f32(zero_points.as_ptr()) };
        let block_sum = vdupq_n_f32(block_activation_sums[block]);
        let contribution = vsubq_f32(product, vmulq_f32(zp_vec, block_sum));
        total = vaddq_f32(total, vmulq_f32(scale_vec, contribution));
    }
    let mut out = [0.0f32; 4];
    unsafe { vst1q_f32(out.as_mut_ptr(), total) };
    out
}
