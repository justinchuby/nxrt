//! Original Q2_K and Q5_K against Q8_K. Each PMADDUBSW pair is bounded by
//! 2 * 31 * 128, so signed saturation cannot change the integer dot.
use super::*;
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn lane(bytes: &[u8], at: usize) -> __m128i {
    debug_assert!(at + 16 <= bytes.len());
    // SAFETY: callers select complete 16-byte lanes in a wire block.
    unsafe { _mm_loadu_si128(bytes.as_ptr().add(at).cast()) }
}

#[target_feature(enable = "ssse3")]
unsafe fn row<const BLOCK: usize>(weights: &[u8], activations: &[u8]) -> f32 {
    const { assert!(BLOCK == Q2_K_BYTES || BLOCK == Q5_K_BYTES) };
    let mut result = 0.;
    for (w, a) in weights
        .chunks_exact(BLOCK)
        .zip(activation_blocks(activations))
    {
        let mut acc = _mm_setzero_si128();
        let mut minimum = 0;
        if BLOCK == Q2_K_BYTES {
            for (group, &sm) in w[..16].iter().enumerate() {
                let pos = 16 + (group / 8) * 32 + (group % 2) * 16;
                // SAFETY: weight bytes 16..80 and 16 consecutive activation lanes.
                let packed = unsafe { lane(w, pos) };
                let codes = unsafe { lane(a, CODES_OFFSET + group * 16) };
                let shift = _mm_cvtsi32_si128(group as i32 & 6);
                let q = _mm_and_si128(_mm_srl_epi16(packed, shift), _mm_set1_epi8(3));
                let pairs = _mm_maddubs_epi16(q, codes);
                acc = _mm_add_epi32(
                    acc,
                    _mm_madd_epi16(pairs, _mm_set1_epi16(i16::from(sm & 15))),
                );
                minimum += i32::from(sm >> 4) * activation_sum(a, group);
            }
        } else {
            let (scales, mins) = q4_k_scales(w);
            minimum = q4_k_minimum_sum(a, &mins);
            for half in [0, 16] {
                // SAFETY: two high-bit lanes at 16..48. Each pair consumes
                // 32 low-bit bytes at 48..176 and 64 activation codes.
                let mut bits = unsafe { lane(w, 16 + half) };
                for pair in 0..4 {
                    let packed = unsafe { lane(w, 48 + 32 * pair + half) };
                    for (sub, q) in [packed, _mm_srli_epi16::<4>(packed)]
                        .into_iter()
                        .enumerate()
                    {
                        let group = 2 * pair + sub;
                        let codes = unsafe { lane(a, CODES_OFFSET + 32 * group + half) };
                        let high = _mm_slli_epi16::<4>(_mm_and_si128(bits, _mm_set1_epi8(1)));
                        bits = _mm_srli_epi16::<1>(bits);
                        let q = _mm_or_si128(_mm_and_si128(q, _mm_set1_epi8(15)), high);
                        let pairs = _mm_maddubs_epi16(q, codes);
                        let scale = _mm_set1_epi16(i16::from(scales[group]));
                        acc = _mm_add_epi32(acc, _mm_madd_epi16(pairs, scale));
                    }
                }
            }
        }
        let sum = _mm_hadd_epi32(acc, acc);
        let scaled = _mm_cvtsi128_si32(_mm_hadd_epi32(sum, sum));
        result += if BLOCK == Q2_K_BYTES {
            let d = activation_scale(a);
            (d * f16(w, 80)) * scaled as f32 - (d * f16(w, 82)) * minimum as f32
        } else {
            q4_k_combine(w, a, scaled, minimum)
        };
    }
    result
}

fn dispatch<const BLOCK: usize>(weights: &[u8], activations: &[u8]) -> f32 {
    // SAFETY: the only dispatch sites check SSSE3 before returning this function.
    unsafe { row::<BLOCK>(weights, activations) }
}

type RowDot = fn(&[u8], &[u8]) -> f32;

pub(super) fn for_format(format: KFormat) -> Option<(RowDot, TileDot)> {
    if !std::arch::is_x86_feature_detected!("ssse3") {
        return None;
    }
    match format {
        KFormat::Q2K => Some((dispatch::<Q2_K_BYTES>, |w, a| {
            w.map(|row| dispatch::<Q2_K_BYTES>(row, a))
        })),
        KFormat::Q5K => Some((dispatch::<Q5_K_BYTES>, |w, a| {
            w.map(|row| dispatch::<Q5_K_BYTES>(row, a))
        })),
        _ => None,
    }
}
