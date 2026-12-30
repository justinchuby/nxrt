//! Four independent signed byte dots. Widen pair sums to i32 before
//! addition so even two (-128 * -128) products cannot overflow.
#[inline(always)]
pub(super) fn dots(w: [i8; 16], a: [i8; 16]) -> [i32; 4] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled for this target. Each array contains 16 bytes.
    unsafe {
        use std::arch::aarch64::*;
        let w = vld1q_s8(w.as_ptr());
        let a = vld1q_s8(a.as_ptr());
        let lo = vmull_s8(vget_low_s8(w), vget_low_s8(a));
        let hi = vmull_high_s8(w, a);
        let mut out = [0; 4];
        vst1q_s32(
            out.as_mut_ptr(),
            vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi)),
        );
        out
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    // SAFETY: SSE2 is enabled for this target. All loads and stores are
    // unaligned and cover exactly one array.
    unsafe {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        let w = _mm_loadu_si128(w.as_ptr().cast());
        let a = _mm_loadu_si128(a.as_ptr().cast());
        let sw = _mm_cmpgt_epi8(_mm_setzero_si128(), w);
        let sa = _mm_cmpgt_epi8(_mm_setzero_si128(), a);
        let lo = _mm_madd_epi16(_mm_unpacklo_epi8(w, sw), _mm_unpacklo_epi8(a, sa));
        let hi = _mm_madd_epi16(_mm_unpackhi_epi8(w, sw), _mm_unpackhi_epi8(a, sa));
        let even = _mm_shuffle_ps::<0x88>(_mm_castsi128_ps(lo), _mm_castsi128_ps(hi));
        let odd = _mm_shuffle_ps::<0xdd>(_mm_castsi128_ps(lo), _mm_castsi128_ps(hi));
        let mut out = [0; 4];
        _mm_storeu_si128(
            out.as_mut_ptr().cast(),
            _mm_add_epi32(_mm_castps_si128(even), _mm_castps_si128(odd)),
        );
        out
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
            reference(w, a)
        }
        #[cfg(not(feature = "scalar-fallback"))]
        compile_error!(
            "nxrt-ep-cpu packed integer dots require NEON or SSE2. Enable nxrt-ep-cpu/scalar-fallback for portable builds."
        );
    }
}

#[cfg(any(
    test,
    all(
        feature = "scalar-fallback",
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(
                any(target_arch = "x86", target_arch = "x86_64"),
                target_feature = "sse2"
            )
        ))
    )
))]
fn reference(w: [i8; 16], a: [i8; 16]) -> [i32; 4] {
    core::array::from_fn(|i| {
        (4 * i..4 * i + 4)
            .map(|j| i32::from(w[j]) * i32::from(a[j]))
            .sum()
    })
}

#[inline(always)]
pub(super) fn dot(w: [i8; 16], a: &[i8]) -> i32 {
    dots(w, a[..16].try_into().unwrap()).into_iter().sum()
}

#[inline(always)]
pub(super) fn accumulate8(dst: &mut [i32; 8], a: &[i8], weight: impl Fn(usize) -> i8) {
    let act = core::array::from_fn(|i| a[i % 4]);
    for half in 0..2 {
        let d = dots(core::array::from_fn(|i| weight(16 * half + i)), act);
        for i in 0..4 {
            dst[4 * half + i] += d[i];
        }
    }
}

#[test]
fn full_signed_range() {
    for x in i8::MIN..=i8::MAX {
        let w = core::array::from_fn(|i| x.wrapping_add((i * 17) as i8));
        let a = core::array::from_fn(|i| x.wrapping_sub((i * 7) as i8));
        assert_eq!(dots(w, a), reference(w, a));
    }
    assert_eq!(dots([-128; 16], [-128; 16]), [65536; 4]);
}

/// MatMulNBits. Keep the unsigned operand unsigned and use a widening
/// multiply so neither a high bit nor a saturating pair add loses data.
#[inline]
pub(super) fn dot_u8_i16(w: &[u8], a: &[i16]) -> i32 {
    assert_eq!(w.len(), a.len());
    let sum: i32;
    let i: usize;
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        )
    )))]
    {
        sum = 0;
        i = 0;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled. Both slices have at least eight elements per load.
    unsafe {
        use std::arch::aarch64::*;
        let mut offset = 0;
        let mut acc = vdupq_n_s32(0);
        while offset + 8 <= w.len() {
            let x = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(w.as_ptr().add(offset))));
            let y = vld1q_s16(a.as_ptr().add(offset));
            acc = vmlal_s16(acc, vget_low_s16(x), vget_low_s16(y));
            acc = vmlal_high_s16(acc, x, y);
            offset += 8;
        }
        i = offset;
        sum = vaddvq_s32(acc);
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ))]
    // SAFETY: SSE2 is enabled. Loads cover eight bytes and eight i16s.
    unsafe {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        let mut offset = 0;
        let mut acc = _mm_setzero_si128();
        while offset + 8 <= w.len() {
            let x = _mm_unpacklo_epi8(
                _mm_loadl_epi64(w.as_ptr().add(offset).cast()),
                _mm_setzero_si128(),
            );
            let y = _mm_loadu_si128(a.as_ptr().add(offset).cast());
            acc = _mm_add_epi32(acc, _mm_madd_epi16(x, y));
            offset += 8;
        }
        let mut values = [0i32; 4];
        _mm_storeu_si128(values.as_mut_ptr().cast(), acc);
        i = offset;
        sum = values.into_iter().sum();
    }
    sum + w[i..]
        .iter()
        .zip(&a[i..])
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum::<i32>()
}

#[test]
fn unsigned_weights_with_signed_extrema_and_tails() {
    for n in 0..=65 {
        let w: Vec<_> = (0..n).map(|i| 255 - i as u8).collect();
        let a: Vec<_> = (0..n)
            .map(|i| if i % 3 == 0 { i16::MIN } else { i16::MAX })
            .collect();
        let expected: i32 = w
            .iter()
            .zip(&a)
            .map(|(&x, &y)| i32::from(x) * i32::from(y))
            .sum();
        assert_eq!(dot_u8_i16(&w, &a), expected);
    }
}
