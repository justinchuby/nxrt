use super::*;

pub(super) fn prepack_kai_sdot_from_bytes(
    packed: &[u8],
    scales: Vec<f32>,
    zero_points: Option<&[u8]>,
    n: usize,
    k: usize,
    bits: usize,
    block_size: usize,
) -> PackedKaiSdotWeight {
    debug_assert!(matches!(bits, 4 | 8));
    debug_assert!(block_size.is_multiple_of(KAI_SDOT_K_GROUP));
    let layout = NBitsLayout { bits, block_size };
    let k_blocks = k.div_ceil(block_size);
    let groups_per_block = block_size / KAI_SDOT_K_GROUP;
    let payload = if bits == 4 { 2 } else { KAI_SDOT_K_GROUP };
    let tile_count = n.div_ceil(KAI_SDOT_OUTPUTS);
    let group_stride = KAI_SDOT_OUTPUTS * payload;
    let tile_stride = k_blocks * groups_per_block * group_stride;
    let packed_block_size = layout.packed_block_size();
    let zero_point_row_size = layout.zero_point_row_size(k_blocks);
    let midpoint = 1i16 << (bits - 1);
    let mut values = vec![0u8; tile_count * tile_stride];
    let meta_stride = k_blocks * KAI_SDOT_OUTPUTS;
    let mut packed_scales = vec![0.0f32; tile_count * meta_stride];
    let mut rhs_sums = vec![0i32; tile_count * meta_stride];
    let mut zero_point_offsets = vec![0i16; tile_count * meta_stride];

    for output in 0..n {
        let tile = output / KAI_SDOT_OUTPUTS;
        let lane = output % KAI_SDOT_OUTPUTS;
        for block in 0..k_blocks {
            let meta = tile * meta_stride + block * KAI_SDOT_OUTPUTS + lane;
            let zero_point = zero_points.map_or(midpoint as u8, |points| {
                layout.zero_point(
                    Some(
                        &points[output * zero_point_row_size
                            ..output * zero_point_row_size + zero_point_row_size],
                    ),
                    block,
                )
            });
            packed_scales[meta] = scales[output * k_blocks + block];
            zero_point_offsets[meta] = midpoint - zero_point as i16;
            let mut sum = 0i32;
            for group in 0..groups_per_block {
                let base = tile * tile_stride
                    + (block * groups_per_block + group) * group_stride
                    + lane * payload;
                let mut centered_group = [0i8; KAI_SDOT_K_GROUP];
                for (kk, centered_slot) in centered_group.iter_mut().enumerate() {
                    let within_block = group * KAI_SDOT_K_GROUP + kk;
                    let depth = block * block_size + within_block;
                    let centered = if depth < k {
                        let block_start = (output * k_blocks + block) * packed_block_size;
                        let q = layout.unpack(
                            &packed[block_start..block_start + packed_block_size],
                            within_block,
                        );
                        q as i16 - midpoint
                    } else {
                        0
                    };
                    *centered_slot = centered as i8;
                    sum += centered as i32;
                }
                if bits == 4 {
                    values[base] = ((centered_group[0] + 8) as u8 & 0x0f)
                        | (((centered_group[1] + 8) as u8 & 0x0f) << 4);
                    values[base + 1] = ((centered_group[2] + 8) as u8 & 0x0f)
                        | (((centered_group[3] + 8) as u8 & 0x0f) << 4);
                } else {
                    for (kk, centered) in centered_group.iter().enumerate() {
                        values[base + kk] = *centered as u8;
                    }
                }
            }
            rhs_sums[meta] = sum;
        }
    }

    PackedKaiSdotWeight {
        bits,
        values,
        scales: packed_scales,
        rhs_sums,
        zero_point_offsets,
    }
}

pub(super) struct Qai8dxpActivation {
    pub(super) values: Vec<i8>,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(super) group_words: Vec<u32>,
    pub(super) scale: f32,
    pub(super) zero_point: i32,
    pub(super) block_sums: Vec<i32>,
    pub(super) block_counts: Vec<i32>,
}

pub(super) fn quantize_activation_qai8dxp(
    activation: &[f32],
    padded_k: usize,
    block_size: usize,
) -> Qai8dxpActivation {
    let k_blocks = padded_k / block_size;
    let mut min = 0.0f32;
    let mut max = 0.0f32;
    for &value in activation {
        min = min.min(value);
        max = max.max(value);
    }
    let qmin = i8::MIN as f32;
    let qmax = i8::MAX as f32;
    let qscale = if min == max {
        1.0
    } else {
        (qmax - qmin) / (max - min)
    };
    let scale = if qscale == 0.0 { 1.0 } else { 1.0 / qscale };
    let zero_from_min = qmin - min * qscale;
    let zero_from_max = qmax - max * qscale;
    let zero_point = if zero_from_min + zero_from_max > 0.0 {
        zero_from_min
    } else {
        zero_from_max
    }
    .round()
    .clamp(qmin, qmax) as i32;
    let mut values = vec![zero_point as i8; padded_k];
    let mut block_sums = vec![0i32; k_blocks];
    let mut block_counts = vec![0i32; k_blocks];
    for (idx, &value) in activation.iter().enumerate() {
        let q = (value * qscale).round() as i32 + zero_point;
        let q = q.clamp(i8::MIN as i32, i8::MAX as i32);
        values[idx] = q as i8;
        let block = idx / block_size;
        block_sums[block] += q;
        block_counts[block] += 1;
    }
    let group_words = values
        .as_chunks::<KAI_SDOT_K_GROUP>()
        .0
        .iter()
        .map(|group| {
            u32::from_le_bytes([
                group[0] as u8,
                group[1] as u8,
                group[2] as u8,
                group[3] as u8,
            ])
        })
        .collect();
    Qai8dxpActivation {
        values,
        group_words,
        scale,
        zero_point,
        block_sums,
        block_counts,
    }
}

pub(super) fn kai_sdot_matmul_m1(
    activation: &[f32],
    weight: &PackedKaiSdotWeight,
    result: &mut [f32],
    k: usize,
    n: usize,
    block_size: usize,
    dot_kernel: DotKernel,
) {
    debug_assert!(matches!(weight.bits, 4 | 8));
    debug_assert!(block_size.is_multiple_of(KAI_SDOT_K_GROUP));
    let k_blocks = k.div_ceil(block_size);
    let padded_k = k_blocks * block_size;
    let packed_meta_len = n.div_ceil(KAI_SDOT_OUTPUTS) * k_blocks * KAI_SDOT_OUTPUTS;
    debug_assert_eq!(activation.len(), k);
    debug_assert_eq!(weight.scales.len(), packed_meta_len);
    debug_assert_eq!(weight.rhs_sums.len(), packed_meta_len);
    debug_assert_eq!(weight.zero_point_offsets.len(), packed_meta_len);
    debug_assert_eq!(result.len(), n);

    let activation = quantize_activation_qai8dxp(activation, padded_k, block_size);
    #[cfg(test)]
    KAI_SDOT_M1_TEST_CALLS.fetch_add(1, Ordering::Relaxed);

    let compute = |output_start: usize, outputs: &mut [f32]| {
        #[cfg(target_arch = "aarch64")]
        if matches!(dot_kernel, DotKernel::NeonDot) {
            // SAFETY: `DotKernel::NeonDot` is selected only after runtime dotprod
            // detection; the prepack layout is validated by debug assertions.
            unsafe {
                kai_sdot_matmul_m1_neon_dot(
                    &activation,
                    weight,
                    output_start,
                    outputs,
                    n,
                    k_blocks,
                    block_size,
                );
            }
            return;
        }

        let _ = dot_kernel;
        kai_sdot_matmul_m1_scalar(
            &activation,
            weight,
            output_start,
            outputs,
            k_blocks,
            block_size,
        );
    };
    parallel_kai_output_rows(result, padded_k, compute);
}

pub(super) fn parallel_kai_output_rows<F>(result: &mut [f32], k: usize, compute: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if let Some(spmd) = spmd_decode_active() {
        spmd.dispatch_output_rows_indexed(result, KAI_SDOT_OUTPUTS, &|_, start, outputs| {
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
        chunk.div_ceil(KAI_SDOT_OUTPUTS) * KAI_SDOT_OUTPUTS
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

pub(super) fn kai_group_payload(bits: usize) -> usize {
    if bits == 4 { 2 } else { KAI_SDOT_K_GROUP }
}

#[inline]
pub(super) fn kai_meta_index(output: usize, block: usize, k_blocks: usize) -> usize {
    let tile = output / KAI_SDOT_OUTPUTS;
    let lane = output % KAI_SDOT_OUTPUTS;
    tile * k_blocks * KAI_SDOT_OUTPUTS + block * KAI_SDOT_OUTPUTS + lane
}

pub(super) fn kai_centered_weight(
    weight: &PackedKaiSdotWeight,
    output: usize,
    block: usize,
    group: usize,
    kk: usize,
    k_blocks: usize,
    groups_per_block: usize,
) -> i32 {
    let payload = kai_group_payload(weight.bits);
    let group_stride = KAI_SDOT_OUTPUTS * payload;
    let tile_stride = k_blocks * groups_per_block * group_stride;
    let tile = output / KAI_SDOT_OUTPUTS;
    let lane = output % KAI_SDOT_OUTPUTS;
    let base =
        tile * tile_stride + (block * groups_per_block + group) * group_stride + lane * payload;
    if weight.bits == 4 {
        let byte = weight.values[base + kk / 2];
        let q = if kk.is_multiple_of(2) {
            byte & 0x0f
        } else {
            byte >> 4
        };
        q as i32 - 8
    } else {
        weight.values[base + kk] as i8 as i32
    }
}

pub(super) fn kai_sdot_matmul_m1_scalar(
    activation: &Qai8dxpActivation,
    weight: &PackedKaiSdotWeight,
    output_start: usize,
    result: &mut [f32],
    k_blocks: usize,
    block_size: usize,
) {
    let groups_per_block = block_size / KAI_SDOT_K_GROUP;
    for (offset, output_value) in result.iter_mut().enumerate() {
        let output = output_start + offset;
        let mut total = 0.0f32;
        for block in 0..k_blocks {
            let mut acc = 0i32;
            for group in 0..groups_per_block {
                let activation_base = block * block_size + group * KAI_SDOT_K_GROUP;
                for kk in 0..KAI_SDOT_K_GROUP {
                    let a = activation.values[activation_base + kk] as i32;
                    let w = kai_centered_weight(
                        weight,
                        output,
                        block,
                        group,
                        kk,
                        k_blocks,
                        groups_per_block,
                    );
                    acc += a * w;
                }
            }
            let idx = kai_meta_index(output, block, k_blocks);
            let correction = kai_qai8_correction(
                activation,
                weight.rhs_sums[idx],
                weight.zero_point_offsets[idx] as i32,
                block,
            );
            total += (acc + correction) as f32 * (activation.scale * weight.scales[idx]);
        }
        *output_value = total;
    }
}

#[inline]
pub(super) fn kai_qai8_correction(
    activation: &Qai8dxpActivation,
    rhs_sum: i32,
    zp_offset: i32,
    block: usize,
) -> i32 {
    let a_zp = activation.zero_point;
    -a_zp * rhs_sum
        + zp_offset * (activation.block_sums[block] - a_zp * activation.block_counts[block])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn kai_sdot_matmul_m1_neon_dot(
    activation: &Qai8dxpActivation,
    weight: &PackedKaiSdotWeight,
    output_start: usize,
    result: &mut [f32],
    n: usize,
    k_blocks: usize,
    block_size: usize,
) {
    let mut offset = 0usize;
    while offset < result.len() {
        let output = output_start + offset;
        if output.is_multiple_of(KAI_SDOT_OUTPUTS)
            && output + KAI_SDOT_OUTPUTS <= n
            && offset + KAI_SDOT_OUTPUTS <= result.len()
        {
            let out =
                unsafe { kai_sdot_tile_neon(activation, weight, output, k_blocks, block_size) };
            result[offset..offset + KAI_SDOT_OUTPUTS].copy_from_slice(&out);
            offset += KAI_SDOT_OUTPUTS;
        } else {
            kai_sdot_matmul_m1_scalar(
                activation,
                weight,
                output,
                &mut result[offset..offset + 1],
                k_blocks,
                block_size,
            );
            offset += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn kai_sdot_tile_neon(
    activation: &Qai8dxpActivation,
    weight: &PackedKaiSdotWeight,
    output_start: usize,
    k_blocks: usize,
    block_size: usize,
) -> [f32; KAI_SDOT_OUTPUTS] {
    use std::arch::aarch64::*;

    let groups_per_block = block_size / KAI_SDOT_K_GROUP;
    let payload = kai_group_payload(weight.bits);
    let group_stride = KAI_SDOT_OUTPUTS * payload;
    let tile_stride = k_blocks * groups_per_block * group_stride;
    let tile = output_start / KAI_SDOT_OUTPUTS;
    let meta_tile_base = tile * k_blocks * KAI_SDOT_OUTPUTS;
    let mut total0 = vdupq_n_f32(0.0);
    let mut total1 = vdupq_n_f32(0.0);
    let mut total2 = vdupq_n_f32(0.0);
    let mut total3 = vdupq_n_f32(0.0);
    for block in 0..k_blocks {
        let mut acc0_even = vdupq_n_s32(0);
        let mut acc1_even = vdupq_n_s32(0);
        let mut acc2_even = vdupq_n_s32(0);
        let mut acc3_even = vdupq_n_s32(0);
        let mut acc0_odd = vdupq_n_s32(0);
        let mut acc1_odd = vdupq_n_s32(0);
        let mut acc2_odd = vdupq_n_s32(0);
        let mut acc3_odd = vdupq_n_s32(0);
        for group in 0..groups_per_block {
            let word = activation.group_words[block * groups_per_block + group];
            let act = vreinterpretq_s8_u32(vdupq_n_u32(word));
            let weight_base =
                tile * tile_stride + (block * groups_per_block + group) * group_stride;
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            {
                let ahead = if weight.bits == 4 { 16 } else { 8 };
                if group + ahead < groups_per_block {
                    let prefetch_base = tile * tile_stride
                        + (block * groups_per_block + group + ahead) * group_stride;
                    unsafe {
                        kai_prefetch_l1(weight.values.as_ptr().wrapping_add(prefetch_base));
                    }
                }
            }
            let (acc0, acc1, acc2, acc3) = if group.is_multiple_of(2) {
                (
                    &mut acc0_even,
                    &mut acc1_even,
                    &mut acc2_even,
                    &mut acc3_even,
                )
            } else {
                (&mut acc0_odd, &mut acc1_odd, &mut acc2_odd, &mut acc3_odd)
            };
            if weight.bits == 4 {
                let packed0 = unsafe { vld1q_u8(weight.values.as_ptr().add(weight_base)) };
                let low0 = vandq_u8(packed0, vdupq_n_u8(0x0f));
                let high0 = vshrq_n_u8::<4>(packed0);
                let w0 = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(low0, high0)), vdupq_n_s8(8));
                let w1 = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(low0, high0)), vdupq_n_s8(8));
                let packed1 = unsafe { vld1q_u8(weight.values.as_ptr().add(weight_base + 16)) };
                let low1 = vandq_u8(packed1, vdupq_n_u8(0x0f));
                let high1 = vshrq_n_u8::<4>(packed1);
                let w2 = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(low1, high1)), vdupq_n_s8(8));
                let w3 = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(low1, high1)), vdupq_n_s8(8));
                *acc0 = unsafe { sdot_i8x16(*acc0, act, w0) };
                *acc1 = unsafe { sdot_i8x16(*acc1, act, w1) };
                *acc2 = unsafe { sdot_i8x16(*acc2, act, w2) };
                *acc3 = unsafe { sdot_i8x16(*acc3, act, w3) };
            } else {
                let ptr = unsafe { weight.values.as_ptr().add(weight_base) as *const i8 };
                let w0 = unsafe { vld1q_s8(ptr) };
                let w1 = unsafe { vld1q_s8(ptr.add(16)) };
                let w2 = unsafe { vld1q_s8(ptr.add(32)) };
                let w3 = unsafe { vld1q_s8(ptr.add(48)) };
                *acc0 = unsafe { sdot_i8x16(*acc0, act, w0) };
                *acc1 = unsafe { sdot_i8x16(*acc1, act, w1) };
                *acc2 = unsafe { sdot_i8x16(*acc2, act, w2) };
                *acc3 = unsafe { sdot_i8x16(*acc3, act, w3) };
            }
        }
        let acc0 = vaddq_s32(acc0_even, acc0_odd);
        let acc1 = vaddq_s32(acc1_even, acc1_odd);
        let acc2 = vaddq_s32(acc2_even, acc2_odd);
        let acc3 = vaddq_s32(acc3_even, acc3_odd);
        let meta = meta_tile_base + block * KAI_SDOT_OUTPUTS;
        let rhs = unsafe { weight.rhs_sums.as_ptr().add(meta) };
        let zp = unsafe { weight.zero_point_offsets.as_ptr().add(meta) };
        let scale = unsafe { weight.scales.as_ptr().add(meta) };
        let centered_activation_sum =
            activation.block_sums[block] - activation.zero_point * activation.block_counts[block];
        let corr0 = unsafe {
            kai_qai8_correction_vec_neon(
                activation.zero_point,
                centered_activation_sum,
                vld1q_s32(rhs),
                vmovl_s16(vld1_s16(zp)),
            )
        };
        let corr1 = unsafe {
            kai_qai8_correction_vec_neon(
                activation.zero_point,
                centered_activation_sum,
                vld1q_s32(rhs.add(4)),
                vmovl_s16(vld1_s16(zp.add(4))),
            )
        };
        let corr2 = unsafe {
            kai_qai8_correction_vec_neon(
                activation.zero_point,
                centered_activation_sum,
                vld1q_s32(rhs.add(8)),
                vmovl_s16(vld1_s16(zp.add(8))),
            )
        };
        let corr3 = unsafe {
            kai_qai8_correction_vec_neon(
                activation.zero_point,
                centered_activation_sum,
                vld1q_s32(rhs.add(12)),
                vmovl_s16(vld1_s16(zp.add(12))),
            )
        };
        total0 = unsafe { kai_accumulate_block_neon(acc0, corr0, scale, activation.scale, total0) };
        total1 = unsafe {
            kai_accumulate_block_neon(acc1, corr1, scale.add(4), activation.scale, total1)
        };
        total2 = unsafe {
            kai_accumulate_block_neon(acc2, corr2, scale.add(8), activation.scale, total2)
        };
        total3 = unsafe {
            kai_accumulate_block_neon(acc3, corr3, scale.add(12), activation.scale, total3)
        };
    }
    let mut out = [0.0f32; KAI_SDOT_OUTPUTS];
    unsafe {
        vst1q_f32(out.as_mut_ptr(), total0);
        vst1q_f32(out.as_mut_ptr().add(4), total1);
        vst1q_f32(out.as_mut_ptr().add(8), total2);
        vst1q_f32(out.as_mut_ptr().add(12), total3);
    };
    out
}

#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "macos", target_os = "ios"))
))]
#[inline(always)]
pub(super) unsafe fn kai_prefetch_l1(ptr: *const u8) {
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn kai_qai8_correction_vec_neon(
    activation_zero_point: i32,
    centered_activation_sum: i32,
    rhs_sum: std::arch::aarch64::int32x4_t,
    zero_point_offset: std::arch::aarch64::int32x4_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;

    vaddq_s32(
        vmulq_n_s32(rhs_sum, -activation_zero_point),
        vmulq_n_s32(zero_point_offset, centered_activation_sum),
    )
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn kai_accumulate_block_neon(
    acc: std::arch::aarch64::int32x4_t,
    correction: std::arch::aarch64::int32x4_t,
    scale: *const f32,
    activation_scale: f32,
    total: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;

    let block_i32 = vaddq_s32(acc, correction);
    let block_f32 = vcvtq_f32_s32(block_i32);
    let scale = vmulq_n_f32(unsafe { vld1q_f32(scale) }, activation_scale);
    vaddq_f32(total, vmulq_f32(block_f32, scale))
}
