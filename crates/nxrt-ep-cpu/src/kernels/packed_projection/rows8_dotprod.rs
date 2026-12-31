//! Q4_K and Q5_K share the same interleaved low nibbles. Each SDOT lane
//! accumulates four consecutive K values for one of four output columns.
use super::{
    q5_k_rows8::{Q5_K_ROWS8_BYTES, QH_OFFSET},
    q8_k::{
        Q4_K_ROWS8_BYTES, ROWS8_MINS, ROWS8_QUANTS, ROWS8_SCALES, activation_blocks,
        activation_scale, activation_sum,
    },
    rows8_common::Rows8Kernels,
};
use nxrt_quantization::q8_k::Q8KBlock;
use std::arch::aarch64::*;

pub(super) fn select<const FIVE: bool>() -> Option<Rows8Kernels> {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return None;
    }
    Some(Rows8Kernels {
        // SAFETY: both entry points are returned only on dotprod hardware.
        rows8: |w, a| unsafe { project::<FIVE, 1>(w, [a])[0] },
        rows16: None,
        // SAFETY: same runtime feature check as above.
        gemm4: Some(|w, a| unsafe { project::<FIVE, 4>(w, a) }),
        gemm8: None,
    })
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn project<const FIVE: bool, const M: usize>(
    weights: &[u8],
    input: [&[u8]; M],
) -> [[f32; 8]; M] {
    let size = if FIVE {
        Q5_K_ROWS8_BYTES
    } else {
        Q4_K_ROWS8_BYTES
    };
    let rows = input.map(activation_blocks);
    let mut out = [[vdupq_n_f32(0.); 2]; M];
    let zero = vdupq_n_s32(0);
    let mask = vdupq_n_u8(15);
    // SAFETY: chunks_exact guarantees the complete header and 32 groups of
    // 32 bytes. Only Q5 reads the extra 64 four-byte high-bit masks. Each
    // activation block has 256 codes and 16 signed partial sums.
    unsafe {
        for (b, w) in weights.chunks_exact(size).enumerate() {
            let a = rows.map(|r| &r[b]);
            let codes = a.map(|row| Q8KBlock::from_array(row).codes());
            let mut scaled = [[zero; 2]; M];
            let mut mins = [[zero; 2]; M];
            for pair in 0..4 {
                let mut dots = [[[zero; 2]; 2]; M];
                for t in 0..8 {
                    for half in [0, 1] {
                        let q = vld1q_u8(
                            w.as_ptr()
                                .add(ROWS8_QUANTS + (pair * 8 + t) * 32 + half * 16),
                        );
                        let mut digits = [vandq_u8(q, mask), vshrq_n_u8::<4>(q)];
                        for (part, digit) in digits.iter_mut().enumerate() {
                            let sub = pair * 2 + part;
                            if FIVE {
                                let off = QH_OFFSET + (sub * 8 + t) * 4 + half * 2;
                                let bits = vreinterpretq_u8_u16(vdupq_n_u16(u16::from_le_bytes([
                                    w[off],
                                    w[off + 1],
                                ])));
                                let spread = vuzp1q_u8(bits, bits);
                                let high = vuzp2q_u8(bits, bits);
                                let bytes = vcombine_u8(vget_low_u8(spread), vget_low_u8(high));
                                let flags = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201));
                                *digit = vorrq_u8(
                                    *digit,
                                    vandq_u8(vtstq_u8(bytes, flags), vdupq_n_u8(16)),
                                );
                            }
                            for r in 0..M {
                                let ptr = codes[r].as_ptr().add(sub * 32 + t * 4);
                                let x = vreinterpretq_s8_s32(vdupq_n_s32(
                                    ptr.cast::<i32>().read_unaligned(),
                                ));
                                dots[r][part][half] =
                                    vdotq_s32(dots[r][part][half], vreinterpretq_s8_u8(*digit), x);
                            }
                        }
                    }
                }
                for part in [0, 1] {
                    let sub = pair * 2 + part;
                    let expand = |offset: usize| {
                        let v = vmovl_u8(vld1_u8(w.as_ptr().add(offset + sub * 8)));
                        [
                            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v))),
                            vreinterpretq_s32_u32(vmovl_high_u16(v)),
                        ]
                    };
                    let sc = expand(ROWS8_SCALES);
                    let mn = expand(ROWS8_MINS);
                    for r in 0..M {
                        let sum = activation_sum(a[r], sub * 2) + activation_sum(a[r], sub * 2 + 1);
                        for h in [0, 1] {
                            scaled[r][h] = vmlaq_s32(scaled[r][h], sc[h], dots[r][part][h]);
                            mins[r][h] = vmlaq_n_s32(mins[r][h], mn[h], sum);
                        }
                    }
                }
            }
            for h in [0, 1] {
                let d = vreinterpretq_f32_u8(vld1q_u8(w.as_ptr().add(h * 16)));
                let dm = vreinterpretq_f32_u8(vld1q_u8(w.as_ptr().add(32 + h * 16)));
                for r in 0..M {
                    let scale = activation_scale(a[r]);
                    let product = vmulq_f32(vmulq_n_f32(d, scale), vcvtq_f32_s32(scaled[r][h]));
                    let correction = vmulq_f32(vmulq_n_f32(dm, scale), vcvtq_f32_s32(mins[r][h]));
                    out[r][h] = vaddq_f32(out[r][h], vsubq_f32(product, correction));
                }
            }
        }
        out.map(|row| std::mem::transmute::<[float32x4_t; 2], [f32; 8]>(row))
    }
}

#[test]
fn rows8_dotprod_matches_scalar_for_decode_and_four_row_tiles() {
    use super::{
        q5_k_rows8::q5_k_rows8_baseline,
        q8_k::{ACTIVATION_BYTES, q4_k_rows8_baseline, quantize_row},
    };
    fn check<const FIVE: bool>(size: usize, scalar: fn(&[u8], &[u8]) -> [f32; 8]) {
        let Some(kernels) = select::<FIVE>() else {
            return;
        };
        let mut state = 0x87654321u32;
        let mut weights = vec![0; 3 * size];
        for block in weights.chunks_exact_mut(size) {
            for x in block.iter_mut() {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                *x = state as u8;
            }
            for (i, f) in block[..64].chunks_exact_mut(4).enumerate() {
                f.copy_from_slice(&((i as f32 - 6.) * 0.00037).to_le_bytes());
            }
            for x in &mut block[ROWS8_SCALES..ROWS8_QUANTS] {
                *x &= 63;
            }
        }
        let rows: [_; 4] = std::array::from_fn(|i| {
            let mut row = [0; 3 * ACTIVATION_BYTES];
            let data: Vec<_> = (0..768)
                .map(|k| ((k * 37 + i * 19) % 103) as f32 - 50.)
                .collect();
            quantize_row(i, &data, &mut row).unwrap();
            row
        });
        let input = rows.each_ref().map(|row| row.as_slice());
        let expected = input.map(|a| scalar(&weights, a).map(f32::to_bits));
        assert_eq!(
            input.map(|a| (kernels.rows8)(&weights, a).map(f32::to_bits)),
            expected
        );
        assert_eq!(
            kernels.gemm4.unwrap()(&weights, input).map(|r| r.map(f32::to_bits)),
            expected
        );
    }
    check::<false>(Q4_K_ROWS8_BYTES, q4_k_rows8_baseline);
    check::<true>(Q5_K_ROWS8_BYTES, q5_k_rows8_baseline);
}

pub(super) fn select_q6() -> Option<Rows8Kernels> {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return None;
    }
    Some(Rows8Kernels {
        // SAFETY: both entries require the dotprod feature checked above.
        rows8: |w, a| unsafe { project_q6::<1>(w, [a])[0] },
        rows16: None,
        // SAFETY: same runtime gate as rows8.
        gemm4: Some(|w, a| unsafe { project_q6::<4>(w, a) }),
        gemm8: None,
    })
}

/// The high plane supplies two bits for each of four 32-value groups.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn q6_digits(l0: uint8x16_t, l1: uint8x16_t, hi: uint8x16_t) -> [int8x16_t; 4] {
    let low = vdupq_n_u8(15);
    let high = vdupq_n_u8(48);
    [
        (vandq_u8(l0, low), vshlq_n_u8::<4>(hi)),
        (vandq_u8(l1, low), vshlq_n_u8::<2>(hi)),
        (vshrq_n_u8::<4>(l0), hi),
        (vshrq_n_u8::<4>(l1), vshrq_n_u8::<2>(hi)),
    ]
    .map(|(lo, hi)| vreinterpretq_s8_u8(vorrq_u8(lo, vandq_u8(hi, high))))
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn project_q6<const M: usize>(weights: &[u8], input: [&[u8]; M]) -> [[f32; 8]; M] {
    use super::q6_k_rows8::{Q6_K_ROWS8_BYTES, QH_OFFSET, QL_OFFSET};
    let rows = input.map(activation_blocks);
    let mut out = [[vdupq_n_f32(0.); 2]; M];
    let zero = vdupq_n_s32(0);
    // SAFETY: each complete group contains 32 scale bytes, 16 sets of
    // eight signed scales and 32/16 vectors of 32 bytes in QL/QH.
    // The largest code read is bytes 252..256 of a checked Q8_K block.
    unsafe {
        for (b, w) in weights.chunks_exact(Q6_K_ROWS8_BYTES).enumerate() {
            let a = rows.map(|r| &r[b]);
            let codes = a.map(|row| Q8KBlock::from_array(row).codes());
            for h in [0, 1] {
                let mut scaled = [zero; M];
                for half in [0, 1] {
                    for g in 0..2 {
                        let mut dots = [[zero; 4]; M];
                        for t in 4 * g..4 * g + 4 {
                            let off = 32 * t + 16 * h;
                            let ql = w.as_ptr().add(QL_OFFSET + half * 512 + off);
                            let l0 = vld1q_u8(ql);
                            let l1 = vld1q_u8(ql.add(256));
                            let hi = vld1q_u8(w.as_ptr().add(QH_OFFSET + half * 256 + off));
                            for (p, q) in q6_digits(l0, l1, hi).into_iter().enumerate() {
                                for r in 0..M {
                                    let ptr = codes[r].as_ptr().add(128 * half + 32 * p + 4 * t);
                                    let x = vreinterpretq_s8_s32(vdupq_n_s32(
                                        ptr.cast::<i32>().read_unaligned(),
                                    ));
                                    dots[r][p] = vdotq_s32(dots[r][p], q, x);
                                }
                            }
                        }
                        for p in [0, 1, 2, 3] {
                            let sub = 8 * half + 2 * p + g;
                            let sc = vmovl_s8(vld1_s8(w.as_ptr().add(32 + 8 * sub).cast()));
                            let sc = if h == 0 {
                                vmovl_s16(vget_low_s16(sc))
                            } else {
                                vmovl_high_s16(sc)
                            };
                            for r in 0..M {
                                let offset = vdupq_n_s32(activation_sum(a[r], sub) << 5);
                                scaled[r] = vmlaq_s32(scaled[r], sc, vsubq_s32(dots[r][p], offset));
                            }
                        }
                    }
                }
                let d = vreinterpretq_f32_u8(vld1q_u8(w.as_ptr().add(16 * h)));
                for r in 0..M {
                    let prod = vmulq_f32(
                        vmulq_n_f32(d, activation_scale(a[r])),
                        vcvtq_f32_s32(scaled[r]),
                    );
                    out[r][h] = vaddq_f32(out[r][h], prod);
                }
            }
        }
        out.map(|row| std::mem::transmute::<[float32x4_t; 2], [f32; 8]>(row))
    }
}
