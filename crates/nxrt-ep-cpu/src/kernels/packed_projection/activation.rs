//! Sixteen activation codes, with independent rounding rules for Q8_K
//! (nearest even) and Q8_0 (nearest, ties away from zero). The caller has
//! checked finiteness and selected a scale that maps into [-127, 127].
#[inline(always)]
pub(super) fn encode16<const K: bool>(
    values: &[f32; 16],
    inverse: f32,
    codes: &mut [u8; 16],
) -> i16 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled. Four full vectors cover the input, and the
    // destination has space for one 16-byte store.
    unsafe {
        use std::arch::aarch64::*;
        let convert = |i| {
            let x = vmulq_n_f32(vld1q_f32(values.as_ptr().add(i)), inverse);
            vmovn_s32(if K {
                vcvtnq_s32_f32(x)
            } else {
                vcvtaq_s32_f32(x)
            })
        };
        let lo = vmovn_s16(vcombine_s16(convert(0), convert(4)));
        let hi = vmovn_s16(vcombine_s16(convert(8), convert(12)));
        let bytes = vcombine_s8(lo, hi);
        vst1q_s8(codes.as_mut_ptr().cast(), bytes);
        vaddlvq_s8(bytes)
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ))]
    // SAFETY: SSE2 is enabled. All accesses are unaligned and stay inside the arrays.
    unsafe {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        let convert = |i| {
            let x = _mm_mul_ps(_mm_loadu_ps(values.as_ptr().add(i)), _mm_set1_ps(inverse));
            if K {
                let magic = _mm_set1_ps(12_582_912.);
                _mm_sub_epi32(
                    _mm_castps_si128(_mm_add_ps(x, magic)),
                    _mm_castps_si128(magic),
                )
            } else {
                let bias = _mm_or_ps(
                    _mm_and_ps(x, _mm_set1_ps(-0.)),
                    _mm_set1_ps(f32::from_bits(0x3eff_ffff)),
                );
                _mm_cvttps_epi32(_mm_add_ps(x, bias))
            }
        };
        let lo = _mm_packs_epi32(convert(0), convert(4));
        let hi = _mm_packs_epi32(convert(8), convert(12));
        _mm_storeu_si128(codes.as_mut_ptr().cast(), _mm_packs_epi16(lo, hi));
        let mut sums = _mm_add_epi16(lo, hi);
        sums = _mm_add_epi16(sums, _mm_srli_si128::<8>(sums));
        sums = _mm_add_epi16(sums, _mm_srli_si128::<4>(sums));
        sums = _mm_add_epi16(sums, _mm_srli_si128::<2>(sums));
        _mm_cvtsi128_si32(sums) as i16
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        )
    )))]
    {
        #[cfg(feature = "scalar-fallback")]
        {
            let mut sum = 0;
            for (code, &value) in codes.iter_mut().zip(values) {
                let x = value * inverse;
                let q = if K { x.round_ties_even() } else { x.round() } as i8;
                *code = q as u8;
                sum += i16::from(q);
            }
            sum
        }
        #[cfg(not(feature = "scalar-fallback"))]
        compile_error!(
            "Q8 activation conversion requires NEON or SSE2. Enable nxrt-ep-cpu/scalar-fallback for portable builds."
        );
    }
}

#[test]
fn every_signed_halfway_boundary_matches_both_wire_formats() {
    for n in -127..127 {
        let tie = n as f32 + 0.5;
        let src = std::array::from_fn(|i| [tie.next_down(), tie, tie.next_up(), -tie][i % 4]);
        let mut codes = [0; 16];
        let sum = encode16::<true>(&src, 1., &mut codes);
        let expected = src.map(|v| v.round_ties_even() as i8);
        assert_eq!(codes, expected.map(|x| x as u8));
        assert_eq!(sum, expected.into_iter().map(i16::from).sum::<i16>());
        encode16::<false>(&src, 1., &mut codes);
        assert_eq!(codes, src.map(|v| v.round() as i8 as u8));
    }
}
