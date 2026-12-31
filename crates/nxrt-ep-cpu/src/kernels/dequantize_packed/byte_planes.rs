//! Packed signs and FP8 require bitwise reconstruction. Multiplying a
//! negative NaN by -1 need not flip its sign, so Q1 uses XOR explicitly.
#[inline]
pub(super) fn signs(bits: u8, d: u32, out: &mut [f32; 8]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled. Both stores cover four of the eight lanes.
    unsafe {
        use std::arch::aarch64::*;
        let mask = vceqz_u8(vand_u8(vdup_n_u8(bits), vcreate_u8(0x8040201008040201)));
        let wide = vmovl_u8(mask);
        let lanes =
            |q| vreinterpretq_f32_u32(veorq_u32(vdupq_n_u32(d), vshlq_n_u32::<31>(vmovl_u16(q))));
        vst1q_f32(out.as_mut_ptr(), lanes(vget_low_u16(wide)));
        vst1q_f32(out.as_mut_ptr().add(4), lanes(vget_high_u16(wide)));
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ))]
    // SAFETY: SSE2 is enabled. Both stores are unaligned and in bounds.
    unsafe {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        let masks = _mm_setr_epi32(1, 2, 4, 8);
        for (j, dst) in out.chunks_exact_mut(4).enumerate() {
            let x = _mm_set1_epi32(i32::from(bits) >> (4 * j));
            let neg = _mm_cmpeq_epi32(_mm_and_si128(x, masks), _mm_setzero_si128());
            _mm_storeu_si128(
                dst.as_mut_ptr().cast(),
                _mm_xor_si128(_mm_set1_epi32(d as i32), _mm_slli_epi32::<31>(neg)),
            );
        }
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        )
    )))]
    for (i, v) in out.iter_mut().enumerate() {
        *v = f32::from_bits(d ^ (u32::from((!bits >> i) & 1) << 31));
    }
    #[cfg(all(test, debug_assertions))]
    if nxrt_quantization::Reconstruction::VECTORIZED {
        nxrt_quantization::dequantize_packed_conformance::record_vector_lanes(8);
    }
}

/// Rebase normal exponents from 7 to 127. Subnormals are integral multiples
/// of 2^-9. Restore the sign bit even for zero, and canonicalize both NaNs.
#[inline]
pub(super) fn fp8(src: &[u8], dst: &mut [f32]) -> usize {
    assert_eq!(src.len(), dst.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled. Each iteration reads eight bytes and writes eight floats.
    unsafe {
        use std::arch::aarch64::*;
        let convert = |q| {
            let mag = vandq_u32(q, vdupq_n_u32(127));
            let normal = vaddq_u32(vshlq_n_u32::<20>(mag), vdupq_n_u32(120 << 23));
            let sub = vreinterpretq_u32_f32(vcvtq_n_f32_u32::<9>(mag));
            let val = vbslq_u32(vcltq_u32(mag, vdupq_n_u32(8)), sub, normal);
            let signed = vorrq_u32(val, vshlq_n_u32::<24>(vandq_u32(q, vdupq_n_u32(128))));
            vreinterpretq_f32_u32(vbslq_u32(
                vceqq_u32(mag, vdupq_n_u32(127)),
                vdupq_n_u32(f32::NAN.to_bits()),
                signed,
            ))
        };
        for (q, out) in src.chunks_exact(8).zip(dst.chunks_exact_mut(8)) {
            let x = vmovl_u8(vld1_u8(q.as_ptr()));
            vst1q_f32(out.as_mut_ptr(), convert(vmovl_u16(vget_low_u16(x))));
            vst1q_f32(out.as_mut_ptr().add(4), convert(vmovl_high_u16(x)));
        }
        #[cfg(all(test, debug_assertions))]
        nxrt_quantization::dequantize_packed_conformance::record_vector_lanes(src.len() / 8 * 8);
        src.len() / 8 * 8
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ))]
    // SAFETY: SSE2 is enabled. Each iteration reads eight bytes and writes eight floats.
    unsafe {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let select = |mask, a, b| _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
        let convert = |q| {
            let mag = _mm_and_si128(q, _mm_set1_epi32(127));
            let normal = _mm_add_epi32(_mm_slli_epi32::<20>(mag), _mm_set1_epi32(120 << 23));
            let sub = _mm_castps_si128(_mm_mul_ps(_mm_cvtepi32_ps(mag), _mm_set1_ps(1. / 512.)));
            let val = select(_mm_cmplt_epi32(mag, _mm_set1_epi32(8)), sub, normal);
            let signed = _mm_or_si128(
                val,
                _mm_slli_epi32::<24>(_mm_and_si128(q, _mm_set1_epi32(128))),
            );
            select(
                _mm_cmpeq_epi32(mag, _mm_set1_epi32(127)),
                _mm_set1_epi32(f32::NAN.to_bits() as i32),
                signed,
            )
        };
        for (q, out) in src.chunks_exact(8).zip(dst.chunks_exact_mut(8)) {
            let x = _mm_unpacklo_epi8(_mm_loadl_epi64(q.as_ptr().cast()), zero);
            _mm_storeu_si128(
                out.as_mut_ptr().cast(),
                convert(_mm_unpacklo_epi16(x, zero)),
            );
            _mm_storeu_si128(
                out.as_mut_ptr().add(4).cast(),
                convert(_mm_unpackhi_epi16(x, zero)),
            );
        }
        #[cfg(all(test, debug_assertions))]
        nxrt_quantization::dequantize_packed_conformance::record_vector_lanes(src.len() / 8 * 8);
        src.len() / 8 * 8
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        )
    )))]
    {
        0
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(super) mod neon {
    use std::arch::aarch64::*;
    use std::mem::MaybeUninit;

    #[inline(always)]
    fn scaled(q: int8x16_t, d: f32, dst: &mut [f32]) {
        assert_eq!(dst.len(), 16);
        // SAFETY: NEON is enabled, each store writes four elements in the validated slice.
        unsafe {
            for (v, out) in [vmovl_s8(vget_low_s8(q)), vmovl_high_s8(q)]
                .into_iter()
                .zip(dst.chunks_exact_mut(8))
            {
                vst1q_f32(
                    out.as_mut_ptr(),
                    vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), d),
                );
                vst1q_f32(
                    out.as_mut_ptr().add(4),
                    vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v)), d),
                );
            }
        }
        #[cfg(all(test, debug_assertions))]
        nxrt_quantization::dequantize_packed_conformance::record_vector_lanes(16);
    }

    #[inline]
    pub(in super::super) fn q8(src: &[u8], d: f32, dst: &mut [f32]) {
        debug_assert_eq!(src.len(), dst.len());
        debug_assert!(src.len().is_multiple_of(16));
        for (bytes, out) in src.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
            // SAFETY: NEON is enabled and the chunk contains 16 signed codes.
            scaled(unsafe { vld1q_s8(bytes.as_ptr().cast()) }, d, out);
        }
    }

    pub(in super::super) fn q2(src: &[u8], d: f32, dst: &mut [f32]) {
        assert_eq!(src.len(), 16);
        assert_eq!(dst.len(), 64);
        // SAFETY: NEON is enabled and every vector load covers exactly 16 bytes.
        unsafe {
            let q = vld1q_u8(src.as_ptr());
            let offsets = vld1q_u8([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3].as_ptr());
            let shifts =
                vld1q_s8([0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6].as_ptr());
            for (i, out) in dst.chunks_exact_mut(16).enumerate() {
                let bytes = vqtbl1q_u8(q, vaddq_u8(offsets, vdupq_n_u8((4 * i) as u8)));
                let codes = vandq_u8(vshlq_u8(bytes, shifts), vdupq_n_u8(3));
                scaled(vreinterpretq_s8_u8(vsubq_u8(codes, vdupq_n_u8(1))), d, out);
            }
        }
    }

    pub(in super::super) fn ternary(src: &[u8], d: f32, dst: &mut [f32]) {
        assert!(src.len() == 16 || src.len() == 32);
        assert_eq!(dst.len(), 5 * src.len());
        // SAFETY: NEON is enabled. Each input group contains sixteen bytes.
        unsafe {
            for (index, chunk) in src.chunks_exact(16).enumerate() {
                let mut x = vld1q_u8(chunk.as_ptr());
                for plane in dst.chunks_exact_mut(src.len()) {
                    // floor(3*x/256) - 1 changes at 86 and 171. A true
                    // comparison yields 0xff, so the difference is -1, 0 or 1.
                    let codes = vsubq_u8(vcltq_u8(x, vdupq_n_u8(86)), vcgeq_u8(x, vdupq_n_u8(171)));
                    scaled(
                        vreinterpretq_s8_u8(codes),
                        d,
                        &mut plane[index * 16..][..16],
                    );
                    x = vmulq_u8(x, vdupq_n_u8(3));
                }
            }
        }
    }

    #[cfg(target_endian = "little")]
    pub(in super::super) fn fp8_bf16(src: &[u8], dst: &mut [MaybeUninit<u8>]) -> usize {
        assert_eq!(dst.len(), src.len() * 2);
        // SAFETY: NEON is enabled. One complete 16-byte input produces 32
        // interleaved output bytes, including for unaligned destinations.
        unsafe {
            // BF16 represents every finite E4M3 value exactly. For magnitudes
            // 0..7 tabulate the normalized representation of m * 2^-9.
            let sub_lo = vcombine_u8(vcreate_u8(0x60402000c0800000), vdup_n_u8(0));
            let sub_hi = vcombine_u8(vcreate_u8(0x3c3c3c3c3b3b3b00), vdup_n_u8(0));
            for (q, out) in src.chunks_exact(16).zip(dst.chunks_exact_mut(32)) {
                let bits = vld1q_u8(q.as_ptr());
                let mag = vandq_u8(bits, vdupq_n_u8(127));
                let tiny = vcltq_u8(mag, vdupq_n_u8(8));
                let nan = vceqq_u8(mag, vdupq_n_u8(127));
                let lo = vbslq_u8(tiny, vqtbl1q_u8(sub_lo, mag), vshlq_n_u8::<4>(mag));
                let hi = vbslq_u8(
                    tiny,
                    vqtbl1q_u8(sub_hi, mag),
                    vaddq_u8(vshrq_n_u8::<4>(mag), vdupq_n_u8(60)),
                );
                let hi = vorrq_u8(hi, vandq_u8(bits, vdupq_n_u8(128)));
                let result = uint8x16x2_t(
                    vbslq_u8(nan, vdupq_n_u8(0xc0), lo),
                    vbslq_u8(nan, vdupq_n_u8(0x7f), hi),
                );
                vst2q_u8(out.as_mut_ptr().cast(), result);
            }
        }
        let done = src.len() / 16 * 16;
        #[cfg(all(test, debug_assertions))]
        nxrt_quantization::dequantize_packed_conformance::record_vector_lanes(done);
        done
    }
}
