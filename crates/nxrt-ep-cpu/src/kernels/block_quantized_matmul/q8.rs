use super::*;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
pub(super) unsafe fn dot_q8_0_4rows_neon_fp16(
    packed: *const u8,
    row_stride: usize,
    x: *const f32,
    blocks: usize,
    out: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let p0 = packed;
    let p1 = unsafe { packed.add(row_stride) };
    let p2 = unsafe { packed.add(row_stride * 2) };
    let p3 = unsafe { packed.add(row_stride * 3) };
    let mut acc = vdupq_n_f32(0.0);
    unsafe {
        for b in 0..blocks {
            let xb = x.add(b * 32);
            let x0 = vld1q_f32(xb);
            let x1 = vld1q_f32(xb.add(4));
            let x2 = vld1q_f32(xb.add(8));
            let x3 = vld1q_f32(xb.add(12));
            let x4 = vld1q_f32(xb.add(16));
            let x5 = vld1q_f32(xb.add(20));
            let x6 = vld1q_f32(xb.add(24));
            let x7 = vld1q_f32(xb.add(28));
            let boff = b * Q8_0_BLOCK_BYTES;
            let bp0 = p0.add(boff);
            let bp1 = p1.add(boff);
            let bp2 = p2.add(boff);
            let bp3 = p3.add(boff);
            let raw_scales = [
                u16::from_le_bytes([*bp0, *bp0.add(1)]),
                u16::from_le_bytes([*bp1, *bp1.add(1)]),
                u16::from_le_bytes([*bp2, *bp2.add(1)]),
                u16::from_le_bytes([*bp3, *bp3.add(1)]),
            ];
            let scales = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(raw_scales.as_ptr())));
            macro_rules! dot_row_vec {
                ($bp:expr) => {{
                    let q_lo = vld1q_s8($bp.add(2).cast::<i8>());
                    let q_hi = vld1q_s8($bp.add(18).cast::<i8>());
                    let s01 = vmovl_s8(vget_low_s8(q_lo));
                    let s23 = vmovl_high_s8(q_lo);
                    let s45 = vmovl_s8(vget_low_s8(q_hi));
                    let s67 = vmovl_high_s8(q_hi);
                    let mut d0 = vmulq_f32(x0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s01))));
                    let mut d1 = vmulq_f32(x1, vcvtq_f32_s32(vmovl_high_s16(s01)));
                    let mut d2 = vmulq_f32(x2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s23))));
                    let mut d3 = vmulq_f32(x3, vcvtq_f32_s32(vmovl_high_s16(s23)));
                    d0 = vfmaq_f32(d0, x4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s45))));
                    d1 = vfmaq_f32(d1, x5, vcvtq_f32_s32(vmovl_high_s16(s45)));
                    d2 = vfmaq_f32(d2, x6, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s67))));
                    d3 = vfmaq_f32(d3, x7, vcvtq_f32_s32(vmovl_high_s16(s67)));
                    vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3))
                }};
            }
            let r0 = dot_row_vec!(bp0);
            let r1 = dot_row_vec!(bp1);
            let r2 = dot_row_vec!(bp2);
            let r3 = dot_row_vec!(bp3);
            let dots = vpaddq_f32(vpaddq_f32(r0, r1), vpaddq_f32(r2, r3));
            acc = vfmaq_f32(acc, scales, dots);
        }
        vst1q_f32(out.as_mut_ptr(), acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_q8_0_4rows_neon(
    packed: *const u8,
    row_stride: usize,
    x: *const f32,
    blocks: usize,
    out: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let p0 = packed;
    let p1 = unsafe { packed.add(row_stride) };
    let p2 = unsafe { packed.add(row_stride * 2) };
    let p3 = unsafe { packed.add(row_stride * 3) };
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    unsafe {
        for b in 0..blocks {
            let xb = x.add(b * 32);
            let x0 = vld1q_f32(xb);
            let x1 = vld1q_f32(xb.add(4));
            let x2 = vld1q_f32(xb.add(8));
            let x3 = vld1q_f32(xb.add(12));
            let x4 = vld1q_f32(xb.add(16));
            let x5 = vld1q_f32(xb.add(20));
            let x6 = vld1q_f32(xb.add(24));
            let x7 = vld1q_f32(xb.add(28));
            let boff = b * Q8_0_BLOCK_BYTES;
            macro_rules! accum_row {
                ($ptr:expr, $acc:expr) => {{
                    let bp = $ptr.add(boff);
                    let scale = half::f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
                    let q_lo = vld1q_s8(bp.add(2).cast::<i8>());
                    let q_hi = vld1q_s8(bp.add(18).cast::<i8>());
                    let s01 = vmovl_s8(vget_low_s8(q_lo));
                    let s23 = vmovl_high_s8(q_lo);
                    let s45 = vmovl_s8(vget_low_s8(q_hi));
                    let s67 = vmovl_high_s8(q_hi);
                    let mut d0 = vmulq_f32(x0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s01))));
                    let mut d1 = vmulq_f32(x1, vcvtq_f32_s32(vmovl_high_s16(s01)));
                    let mut d2 = vmulq_f32(x2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s23))));
                    let mut d3 = vmulq_f32(x3, vcvtq_f32_s32(vmovl_high_s16(s23)));
                    d0 = vfmaq_f32(d0, x4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s45))));
                    d1 = vfmaq_f32(d1, x5, vcvtq_f32_s32(vmovl_high_s16(s45)));
                    d2 = vfmaq_f32(d2, x6, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s67))));
                    d3 = vfmaq_f32(d3, x7, vcvtq_f32_s32(vmovl_high_s16(s67)));
                    let sum = vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
                    $acc = scale.mul_add(sum, $acc);
                }};
            }
            accum_row!(p0, a0);
            accum_row!(p1, a1);
            accum_row!(p2, a2);
            accum_row!(p3, a3);
        }
    }
    out[0] = a0;
    out[1] = a1;
    out[2] = a2;
    out[3] = a3;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_q8_0_1row_neon(packed: *const u8, x: *const f32, blocks: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = 0.0f32;
    unsafe {
        for b in 0..blocks {
            let xb = x.add(b * 32);
            let bp = packed.add(b * Q8_0_BLOCK_BYTES);
            let scale = half::f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
            let q_lo = vld1q_s8(bp.add(2).cast::<i8>());
            let q_hi = vld1q_s8(bp.add(18).cast::<i8>());
            let s01 = vmovl_s8(vget_low_s8(q_lo));
            let s23 = vmovl_high_s8(q_lo);
            let s45 = vmovl_s8(vget_low_s8(q_hi));
            let s67 = vmovl_high_s8(q_hi);
            let mut d0 = vmulq_f32(vld1q_f32(xb), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s01))));
            let mut d1 = vmulq_f32(vld1q_f32(xb.add(4)), vcvtq_f32_s32(vmovl_high_s16(s01)));
            let mut d2 = vmulq_f32(
                vld1q_f32(xb.add(8)),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(s23))),
            );
            let mut d3 = vmulq_f32(vld1q_f32(xb.add(12)), vcvtq_f32_s32(vmovl_high_s16(s23)));
            d0 = vfmaq_f32(
                d0,
                vld1q_f32(xb.add(16)),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(s45))),
            );
            d1 = vfmaq_f32(
                d1,
                vld1q_f32(xb.add(20)),
                vcvtq_f32_s32(vmovl_high_s16(s45)),
            );
            d2 = vfmaq_f32(
                d2,
                vld1q_f32(xb.add(24)),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(s67))),
            );
            d3 = vfmaq_f32(
                d3,
                vld1q_f32(xb.add(28)),
                vcvtq_f32_s32(vmovl_high_s16(s67)),
            );
            let sum = vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
            acc = scale.mul_add(sum, acc);
        }
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn pack_q8_0_scale_bits(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
) -> std::arch::aarch64::uint16x4_t {
    use std::arch::aarch64::*;
    // SAFETY: Each block starts with an unaligned little-endian FP16 scale.
    unsafe {
        let s0 = u64::from(u16::from_le(p0.cast::<u16>().read_unaligned()));
        let s1 = u64::from(u16::from_le(p1.cast::<u16>().read_unaligned()));
        let s2 = u64::from(u16::from_le(p2.cast::<u16>().read_unaligned()));
        let s3 = u64::from(u16::from_le(p3.cast::<u16>().read_unaligned()));
        vreinterpret_u16_u64(vdup_n_u64(s0 | (s1 << 16) | (s2 << 32) | (s3 << 48)))
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16,dotprod")]
pub(super) unsafe fn dot_q8_0_8rows_neon_sdot_fp16(
    packed: *const u8,
    row_stride: usize,
    x_scales: *const f32,
    x_hi: *const i8,
    x_lo: *const i8,
    blocks: usize,
    has_next_tile: bool,
    out_a: &mut [f32; 4],
    out_b: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let p0 = packed;
    let p1 = unsafe { packed.add(row_stride) };
    let p2 = unsafe { packed.add(row_stride * 2) };
    let p3 = unsafe { packed.add(row_stride * 3) };
    let p4 = unsafe { packed.add(row_stride * 4) };
    let p5 = unsafe { packed.add(row_stride * 5) };
    let p6 = unsafe { packed.add(row_stride * 6) };
    let p7 = unsafe { packed.add(row_stride * 7) };
    let mut acc_a0 = vdupq_n_f32(0.0);
    let mut acc_b0 = vdupq_n_f32(0.0);
    let mut acc_a1 = vdupq_n_f32(0.0);
    let mut acc_b1 = vdupq_n_f32(0.0);
    let zero = vdupq_n_s32(0);
    macro_rules! step_block {
        ($b:expr, $acc_a:expr, $acc_b:expr) => {{
            let xoff = $b * 32;
            let xh0 = vld1q_s8(x_hi.add(xoff));
            let xh1 = vld1q_s8(x_hi.add(xoff + 16));
            let xl0 = vld1q_s8(x_lo.add(xoff));
            let xl1 = vld1q_s8(x_lo.add(xoff + 16));
            let xs = *x_scales.add($b);
            let boff = $b * Q8_0_BLOCK_BYTES;

            let bp0 = p0.add(boff);
            let bp1 = p1.add(boff);
            let bp2 = p2.add(boff);
            let bp3 = p3.add(boff);
            let bp4 = p4.add(boff);
            let bp5 = p5.add(boff);
            let bp6 = p6.add(boff);
            let bp7 = p7.add(boff);

            let u_a = pack_q8_0_scale_bits(bp0, bp1, bp2, bp3);
            let u_b = pack_q8_0_scale_bits(bp4, bp5, bp6, bp7);
            let sc_a = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(u_a)), xs);
            let sc_b = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(u_b)), xs);

            macro_rules! dot_4rows_sdot {
                ($r0:expr, $r1:expr, $r2:expr, $r3:expr) => {{
                    let q0a = vld1q_s8($r0.add(2).cast::<i8>());
                    let q0b = vld1q_s8($r0.add(18).cast::<i8>());
                    let q1a = vld1q_s8($r1.add(2).cast::<i8>());
                    let q1b = vld1q_s8($r1.add(18).cast::<i8>());
                    let q2a = vld1q_s8($r2.add(2).cast::<i8>());
                    let q2b = vld1q_s8($r2.add(18).cast::<i8>());
                    let q3a = vld1q_s8($r3.add(2).cast::<i8>());
                    let q3b = vld1q_s8($r3.add(18).cast::<i8>());
                    let h0 = vdotq_s32(vdotq_s32(zero, q0a, xh0), q0b, xh1);
                    let h1 = vdotq_s32(vdotq_s32(zero, q1a, xh0), q1b, xh1);
                    let h2 = vdotq_s32(vdotq_s32(zero, q2a, xh0), q2b, xh1);
                    let h3 = vdotq_s32(vdotq_s32(zero, q3a, xh0), q3b, xh1);
                    let hi4 = vpaddq_s32(vpaddq_s32(h0, h1), vpaddq_s32(h2, h3));
                    let l0 = vdotq_s32(vdotq_s32(zero, q0a, xl0), q0b, xl1);
                    let l1 = vdotq_s32(vdotq_s32(zero, q1a, xl0), q1b, xl1);
                    let l2 = vdotq_s32(vdotq_s32(zero, q2a, xl0), q2b, xl1);
                    let l3 = vdotq_s32(vdotq_s32(zero, q3a, xl0), q3b, xl1);
                    let lo4 = vpaddq_s32(vpaddq_s32(l0, l1), vpaddq_s32(l2, l3));
                    vaddq_s32(vshlq_n_s32::<8>(hi4), lo4)
                }};
            }
            let dots_a = dot_4rows_sdot!(bp0, bp1, bp2, bp3);
            $acc_a = vfmaq_f32($acc_a, sc_a, vcvtq_f32_s32(dots_a));

            let dots_b = dot_4rows_sdot!(bp4, bp5, bp6, bp7);
            $acc_b = vfmaq_f32($acc_b, sc_b, vcvtq_f32_s32(dots_b));
        }};
    }
    unsafe {
        let mut b = 0usize;
        while b + 2 <= blocks {
            if b + 8 < blocks {
                let pf = (b + 8) * Q8_0_BLOCK_BYTES;
                std::arch::asm!(
                    "prfm pldl1strm, [{p0}]",
                    "prfm pldl1strm, [{p1}]",
                    "prfm pldl1strm, [{p2}]",
                    "prfm pldl1strm, [{p3}]",
                    "prfm pldl1strm, [{p4}]",
                    "prfm pldl1strm, [{p5}]",
                    "prfm pldl1strm, [{p6}]",
                    "prfm pldl1strm, [{p7}]",
                    p0 = in(reg) p0.add(pf),
                    p1 = in(reg) p1.add(pf),
                    p2 = in(reg) p2.add(pf),
                    p3 = in(reg) p3.add(pf),
                    p4 = in(reg) p4.add(pf),
                    p5 = in(reg) p5.add(pf),
                    p6 = in(reg) p6.add(pf),
                    p7 = in(reg) p7.add(pf),
                    options(nostack, readonly, preserves_flags),
                );
            } else if has_next_tile && blocks >= 8 {
                let pf = 8 * row_stride + (b + 8 - blocks) * Q8_0_BLOCK_BYTES;
                std::arch::asm!(
                    "prfm pldl1strm, [{p0}]",
                    "prfm pldl1strm, [{p1}]",
                    "prfm pldl1strm, [{p2}]",
                    "prfm pldl1strm, [{p3}]",
                    "prfm pldl1strm, [{p4}]",
                    "prfm pldl1strm, [{p5}]",
                    "prfm pldl1strm, [{p6}]",
                    "prfm pldl1strm, [{p7}]",
                    p0 = in(reg) p0.add(pf),
                    p1 = in(reg) p1.add(pf),
                    p2 = in(reg) p2.add(pf),
                    p3 = in(reg) p3.add(pf),
                    p4 = in(reg) p4.add(pf),
                    p5 = in(reg) p5.add(pf),
                    p6 = in(reg) p6.add(pf),
                    p7 = in(reg) p7.add(pf),
                    options(nostack, readonly, preserves_flags),
                );
            }
            step_block!(b, acc_a0, acc_b0);
            step_block!(b + 1, acc_a1, acc_b1);
            b += 2;
        }
        if b < blocks {
            step_block!(b, acc_a0, acc_b0);
        }
        vst1q_f32(out_a.as_mut_ptr(), vaddq_f32(acc_a0, acc_a1));
        vst1q_f32(out_b.as_mut_ptr(), vaddq_f32(acc_b0, acc_b1));
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16,dotprod")]
pub(super) unsafe fn dot_q8_0_4rows_neon_sdot_fp16(
    packed: *const u8,
    row_stride: usize,
    x_scales: *const f32,
    x_hi: *const i8,
    x_lo: *const i8,
    blocks: usize,
    out: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let p0 = packed;
    let p1 = unsafe { packed.add(row_stride) };
    let p2 = unsafe { packed.add(row_stride * 2) };
    let p3 = unsafe { packed.add(row_stride * 3) };
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let zero = vdupq_n_s32(0);
    macro_rules! step_block4 {
        ($b:expr, $acc:expr) => {{
            let xoff = $b * 32;
            let xh0 = vld1q_s8(x_hi.add(xoff));
            let xh1 = vld1q_s8(x_hi.add(xoff + 16));
            let xl0 = vld1q_s8(x_lo.add(xoff));
            let xl1 = vld1q_s8(x_lo.add(xoff + 16));
            let xs = *x_scales.add($b);
            let boff = $b * Q8_0_BLOCK_BYTES;
            let bp0 = p0.add(boff);
            let bp1 = p1.add(boff);
            let bp2 = p2.add(boff);
            let bp3 = p3.add(boff);
            let u = pack_q8_0_scale_bits(bp0, bp1, bp2, bp3);
            let scales = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(u)), xs);
            let q0a = vld1q_s8(bp0.add(2).cast::<i8>());
            let q0b = vld1q_s8(bp0.add(18).cast::<i8>());
            let q1a = vld1q_s8(bp1.add(2).cast::<i8>());
            let q1b = vld1q_s8(bp1.add(18).cast::<i8>());
            let q2a = vld1q_s8(bp2.add(2).cast::<i8>());
            let q2b = vld1q_s8(bp2.add(18).cast::<i8>());
            let q3a = vld1q_s8(bp3.add(2).cast::<i8>());
            let q3b = vld1q_s8(bp3.add(18).cast::<i8>());
            let h0 = vdotq_s32(vdotq_s32(zero, q0a, xh0), q0b, xh1);
            let h1 = vdotq_s32(vdotq_s32(zero, q1a, xh0), q1b, xh1);
            let h2 = vdotq_s32(vdotq_s32(zero, q2a, xh0), q2b, xh1);
            let h3 = vdotq_s32(vdotq_s32(zero, q3a, xh0), q3b, xh1);
            let hi4 = vpaddq_s32(vpaddq_s32(h0, h1), vpaddq_s32(h2, h3));
            let l0 = vdotq_s32(vdotq_s32(zero, q0a, xl0), q0b, xl1);
            let l1 = vdotq_s32(vdotq_s32(zero, q1a, xl0), q1b, xl1);
            let l2 = vdotq_s32(vdotq_s32(zero, q2a, xl0), q2b, xl1);
            let l3 = vdotq_s32(vdotq_s32(zero, q3a, xl0), q3b, xl1);
            let lo4 = vpaddq_s32(vpaddq_s32(l0, l1), vpaddq_s32(l2, l3));
            let dots = vaddq_s32(vshlq_n_s32::<8>(hi4), lo4);
            $acc = vfmaq_f32($acc, scales, vcvtq_f32_s32(dots));
        }};
    }
    unsafe {
        let mut b = 0usize;
        while b + 2 <= blocks {
            if b + 8 < blocks {
                let pf = (b + 8) * Q8_0_BLOCK_BYTES;
                std::arch::asm!(
                    "prfm pldl1strm, [{p0}]",
                    "prfm pldl1strm, [{p1}]",
                    "prfm pldl1strm, [{p2}]",
                    "prfm pldl1strm, [{p3}]",
                    p0 = in(reg) p0.add(pf),
                    p1 = in(reg) p1.add(pf),
                    p2 = in(reg) p2.add(pf),
                    p3 = in(reg) p3.add(pf),
                    options(nostack, readonly, preserves_flags),
                );
            }
            step_block4!(b, acc0);
            step_block4!(b + 1, acc1);
            b += 2;
        }
        if b < blocks {
            step_block4!(b, acc0);
        }
        vst1q_f32(out.as_mut_ptr(), vaddq_f32(acc0, acc1));
    }
}

/// Constant FP32 Q8 banks of this size bypass dense expansion. Keep
/// source fusion preference and both projection executors in agreement.
#[cfg(target_arch = "aarch64")]
pub(crate) fn direct_q8_bank(format: BlockFormat, k: usize, n: usize) -> bool {
    k.saturating_mul(n) >= 16 * 1024 && uses_q8_0_f32_neon(format, k)
}

#[cfg(target_arch = "aarch64")]
pub(in super::super) fn uses_q8_0_f32_neon(format: BlockFormat, k: usize) -> bool {
    matches!(
        format,
        BlockFormat::Q8_0 | BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q8_0)
    ) && k.is_multiple_of(Q8_0_QK)
        && std::arch::is_aarch64_feature_detected!("neon")
}

#[cfg(target_arch = "aarch64")]
pub(in super::super) unsafe fn project_q8_0_f32_neon(
    packed: &[u8],
    activations: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    const STACK_BLOCKS: usize = 512; // covers k <= 16384 with zero heap allocs
    let blocks = k / Q8_0_QK;
    let row_stride = blocks * Q8_0_BLOCK_BYTES;
    let threads = crate::kernels::decoded_projection::active_projection_pool_width().max(1);
    let has_fp16 = crate::isa::neon_fp16();
    let has_dotprod = crate::isa::neon_fp16_dotprod();
    let chunk_cols = n.div_ceil(threads * 4).next_multiple_of(8).clamp(16, 256);
    let parallel = n.saturating_mul(k) >= 32 * 1024
        && threads > 1
        && crate::task_runtime::caller_has_standard_fp_mode()
        && !crate::task_runtime::in_task();
    if rows >= 2 && has_dotprod && n >= 16 {
        // Multi-token prefill: losslessly pack all activation rows once, then run a
        // single parallel pass over 32-column (128-byte cache-line-aligned) tiles
        // keeping 8 Q8_0 weight rows (~17–70 KiB) L1D-hot across every token.
        let mut xs_all = vec![0.0f32; rows * blocks];
        let mut xh_all = vec![0i8; rows * blocks * Q8_0_QK];
        let mut xl_all = vec![0i8; rows * blocks * Q8_0_QK];
        let mut exact_rows = 0;
        for r in 0..rows {
            let x = &activations[r * k..(r + 1) * k];
            if super::super::exact_split::pack(
                x,
                &mut xs_all[r * blocks..(r + 1) * blocks],
                &mut xh_all[r * blocks * Q8_0_QK..(r + 1) * blocks * Q8_0_QK],
                &mut xl_all[r * blocks * Q8_0_QK..(r + 1) * blocks * Q8_0_QK],
            ) {
                exact_rows += 1;
            }
        }
        // Keep a single dispatch for full-precision prefill too. A mixed
        // batch uses the per-row selector below to match individual calls.
        if exact_rows == 0 || exact_rows == rows {
            #[derive(Clone, Copy)]
            struct SyncMutPtr(*mut f32);
            // SAFETY: workers write strictly disjoint column tiles `col_start..col_end`
            // within each output row `r * n`.
            unsafe impl Send for SyncMutPtr {}
            unsafe impl Sync for SyncMutPtr {}

            let out_ptr = SyncMutPtr(output.as_mut_ptr());
            let tile_cols = 32usize; // 128 B output alignment = 1 Apple Silicon cache line
            let num_tiles = n.div_ceil(tile_cols);
            let tiled_rows = rows / q8_0_neon_prefill::ROWS * q8_0_neon_prefill::ROWS;
            let run_tile = |tile: usize| {
                let col_start = tile * tile_cols;
                let take = (n - col_start).min(tile_cols);
                let full8 = take / 8 * 8;
                let full4 = take / 4 * 4;
                let mut tmp_a = [0.0f32; 4];
                let mut tmp_b = [0.0f32; 4];
                let out_base = out_ptr;
                let write4 = |r: usize, col: usize, values: &[f32; 4]| {
                    // SAFETY: The tile owns these four columns of row r.
                    unsafe {
                        let dst = out_base.0.add(r * n + col);
                        if let Some(b) = bias {
                            for i in 0..4 {
                                *dst.add(i) = values[i] + b[col + i];
                            }
                        } else {
                            std::ptr::copy_nonoverlapping(values.as_ptr(), dst, 4);
                        }
                    }
                };
                if exact_rows == 0 {
                    // Share the same four weight rows across all tokens, with
                    // the same FP32 accumulation order as single-row decode.
                    for local in (0..full4).step_by(4) {
                        let col = col_start + local;
                        for r in 0..rows {
                            // SAFETY: dotprod admission includes FP16. Each tile
                            // has four complete weight rows and a full input row.
                            unsafe {
                                dot_q8_0_4rows_neon_fp16(
                                    packed.as_ptr().add(col * row_stride),
                                    row_stride,
                                    activations.as_ptr().add(r * k),
                                    blocks,
                                    &mut tmp_a,
                                );
                            }
                            write4(r, col, &tmp_a);
                        }
                    }
                } else {
                    if tiled_rows != 0 {
                        for local in (0..full4).step_by(4) {
                            let col = col_start + local;
                            let weights = &packed[col * row_stride..(col + 4) * row_stride];
                            for r in (0..tiled_rows).step_by(q8_0_neon_prefill::ROWS) {
                                let end = r + q8_0_neon_prefill::ROWS;
                                // SAFETY: fp16+dotprod was detected and these are complete tiles.
                                let tile = unsafe {
                                    q8_0_neon_prefill::project_tile(
                                        weights,
                                        row_stride,
                                        &xs_all[r * blocks..end * blocks],
                                        &xh_all[r * k..end * k],
                                        &xl_all[r * k..end * k],
                                        blocks,
                                    )
                                };
                                for (offset, row) in tile.iter().enumerate() {
                                    write4(r + offset, col, row);
                                }
                            }
                        }
                    }
                    for local in (0..full8).step_by(8) {
                        let col = col_start + local;
                        let w_ptr = unsafe { packed.as_ptr().add(col * row_stride) };
                        for r in tiled_rows..rows {
                            unsafe {
                                dot_q8_0_8rows_neon_sdot_fp16(
                                    w_ptr,
                                    row_stride,
                                    xs_all.as_ptr().add(r * blocks),
                                    xh_all.as_ptr().add(r * blocks * Q8_0_QK),
                                    xl_all.as_ptr().add(r * blocks * Q8_0_QK),
                                    blocks,
                                    false,
                                    &mut tmp_a,
                                    &mut tmp_b,
                                );
                            }
                            write4(r, col, &tmp_a);
                            write4(r, col + 4, &tmp_b);
                        }
                    }
                    if full4 > full8 {
                        let col = col_start + full8;
                        let w_ptr = unsafe { packed.as_ptr().add(col * row_stride) };
                        for r in tiled_rows..rows {
                            unsafe {
                                dot_q8_0_4rows_neon_sdot_fp16(
                                    w_ptr,
                                    row_stride,
                                    xs_all.as_ptr().add(r * blocks),
                                    xh_all.as_ptr().add(r * blocks * Q8_0_QK),
                                    xl_all.as_ptr().add(r * blocks * Q8_0_QK),
                                    blocks,
                                    &mut tmp_a,
                                );
                            }
                            write4(r, col, &tmp_a);
                        }
                    }
                }
                for offset in full4..take {
                    let col = col_start + offset;
                    let w_ptr = unsafe { packed.as_ptr().add(col * row_stride) };
                    let b_val = bias.map_or(0.0, |b| b[col]);
                    for r in 0..rows {
                        unsafe {
                            let val =
                                dot_q8_0_1row_neon(w_ptr, activations.as_ptr().add(r * k), blocks);
                            *out_base.0.add(r * n + col) = val + b_val;
                        }
                    }
                }
            };
            if parallel && num_tiles > 1 {
                if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                    (0..num_tiles).into_par_iter().for_each(run_tile);
                } else {
                    crate::task_runtime::for_each_range(num_tiles, 1, |start, end| {
                        for tile in start..end {
                            run_tile(tile);
                        }
                    });
                }
            } else {
                for tile in 0..num_tiles {
                    run_tile(tile);
                }
            }
            return;
        }
    }
    let mut stack_scales = [0.0f32; STACK_BLOCKS];
    let mut stack_hi = [0i8; STACK_BLOCKS * 32];
    let mut stack_lo = [0i8; STACK_BLOCKS * 32];
    let mut heap_scales = Vec::new();
    let mut heap_hi = Vec::new();
    let mut heap_lo = Vec::new();
    if has_dotprod && n >= 16 && blocks > STACK_BLOCKS {
        heap_scales.resize(blocks, 0.0f32);
        heap_hi.resize(blocks * 32, 0i8);
        heap_lo.resize(blocks * 32, 0i8);
    }
    for r in 0..rows {
        let x = &activations[r * k..(r + 1) * k];
        let y = &mut output[r * n..(r + 1) * n];
        let (xs_buf, xh_buf, xl_buf): (&mut [f32], &mut [i8], &mut [i8]) = if blocks <= STACK_BLOCKS
        {
            (
                &mut stack_scales[..blocks],
                &mut stack_hi[..blocks * 32],
                &mut stack_lo[..blocks * 32],
            )
        } else {
            (&mut heap_scales, &mut heap_hi, &mut heap_lo)
        };
        // Never round FP32 activations to make them eligible for SDOT.
        let use_sdot =
            has_dotprod && n >= 16 && super::super::exact_split::pack(x, xs_buf, xh_buf, xl_buf);
        let xs_slice: &[f32] = xs_buf;
        let xh_slice: &[i8] = xh_buf;
        let xl_slice: &[i8] = xl_buf;
        let compute_chunk = |col_start: usize, dst: &mut [f32]| {
            if use_sdot {
                let full8 = dst.len() / 8 * 8;
                let full4 = dst.len() / 4 * 4;
                let mut tmp_a = [0.0f32; 4];
                let mut tmp_b = [0.0f32; 4];
                for local in (0..full8).step_by(8) {
                    let col = col_start + local;
                    // SAFETY: col + 7 < n, packed has length n * row_stride, and dotprod+fp16 detected.
                    unsafe {
                        dot_q8_0_8rows_neon_sdot_fp16(
                            packed.as_ptr().add(col * row_stride),
                            row_stride,
                            xs_slice.as_ptr(),
                            xh_slice.as_ptr(),
                            xl_slice.as_ptr(),
                            blocks,
                            local + 8 < full8,
                            &mut tmp_a,
                            &mut tmp_b,
                        );
                    }
                    if let Some(b) = bias {
                        for i in 0..4 {
                            dst[local + i] = tmp_a[i] + b[col + i];
                            dst[local + 4 + i] = tmp_b[i] + b[col + 4 + i];
                        }
                    } else {
                        dst[local..local + 4].copy_from_slice(&tmp_a);
                        dst[local + 4..local + 8].copy_from_slice(&tmp_b);
                    }
                }
                if full4 > full8 {
                    let col = col_start + full8;
                    // SAFETY: col + 3 < n, packed has length n * row_stride, and dotprod+fp16 detected.
                    unsafe {
                        dot_q8_0_4rows_neon_sdot_fp16(
                            packed.as_ptr().add(col * row_stride),
                            row_stride,
                            xs_slice.as_ptr(),
                            xh_slice.as_ptr(),
                            xl_slice.as_ptr(),
                            blocks,
                            &mut tmp_a,
                        );
                    }
                    if let Some(b) = bias {
                        for i in 0..4 {
                            dst[full8 + i] = tmp_a[i] + b[col + i];
                        }
                    } else {
                        dst[full8..full8 + 4].copy_from_slice(&tmp_a);
                    }
                }
                for (offset, slot) in dst[full4..].iter_mut().enumerate() {
                    let col = col_start + full4 + offset;
                    let val = unsafe {
                        dot_q8_0_1row_neon(
                            packed.as_ptr().add(col * row_stride),
                            x.as_ptr(),
                            blocks,
                        )
                    };
                    *slot = val + bias.map_or(0.0, |b| b[col]);
                }
                return;
            }
            let full = dst.len() / 4 * 4;
            let mut tmp = [0.0f32; 4];
            for local in (0..full).step_by(4) {
                let col = col_start + local;
                // SAFETY: col + 3 < n and packed has length n * row_stride.
                unsafe {
                    if has_fp16 {
                        dot_q8_0_4rows_neon_fp16(
                            packed.as_ptr().add(col * row_stride),
                            row_stride,
                            x.as_ptr(),
                            blocks,
                            &mut tmp,
                        );
                    } else {
                        dot_q8_0_4rows_neon(
                            packed.as_ptr().add(col * row_stride),
                            row_stride,
                            x.as_ptr(),
                            blocks,
                            &mut tmp,
                        );
                    }
                }
                if let Some(b) = bias {
                    for i in 0..4 {
                        dst[local + i] = tmp[i] + b[col + i];
                    }
                } else {
                    dst[local..local + 4].copy_from_slice(&tmp);
                }
            }
            for (offset, slot) in dst[full..].iter_mut().enumerate() {
                let col = col_start + full + offset;
                // SAFETY: col < n and packed has length n * row_stride.
                let val = unsafe {
                    dot_q8_0_1row_neon(packed.as_ptr().add(col * row_stride), x.as_ptr(), blocks)
                };
                *slot = val + bias.map_or(0.0, |b| b[col]);
            }
        };
        if parallel {
            // Split strictly on 8-column boundaries so every interior chunk
            // takes the same SDOT8 path as serial execution (no thread-count-
            // dependent SDOT8/SDOT4 rounding drift).
            let aligned = (y.len() / 8) * 8;
            let (y_aligned, y_tail) = y.split_at_mut(aligned);
            if !y_aligned.is_empty() {
                if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                    y_aligned
                        .par_chunks_mut(chunk_cols)
                        .enumerate()
                        .for_each(|(chunk, dst)| compute_chunk(chunk * chunk_cols, dst));
                } else {
                    let min_groups = (chunk_cols / 8).max(1);
                    crate::task_runtime::chunk_runs_mut(
                        y_aligned,
                        8,
                        min_groups,
                        |first_group, dst| compute_chunk(first_group * 8, dst),
                    );
                }
            }
            if !y_tail.is_empty() {
                compute_chunk(aligned, y_tail);
            }
        } else {
            compute_chunk(0, y);
        }
    }
}

pub(super) fn decode_q8_0_block(block: &[u8], output: &mut [f32]) {
    debug_assert_eq!(block.len(), Q8_0_BLOCK_BYTES);
    debug_assert_eq!(output.len(), Q8_0_QK);
    let source = block.try_into().expect("validated Q8_0 block byte width");
    nxrt_quantization::dequantize_q8_0_block(
        source,
        output.try_into().expect("validated Q8_0 output width"),
    );
}
