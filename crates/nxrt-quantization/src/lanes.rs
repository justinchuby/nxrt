//! Eight signed codes share one set of reconstruction parameters. Keep
//! multiply, add and subtract distinct: contracting them changes GGUF bits.
#[derive(Clone, Copy)]
pub enum Reconstruction {
    Scale(f32),
    Affine(f32, f32),
    Minimum(f32, f32),
    Offset(f32, f32),
}

impl Reconstruction {
    /// Whether the shared eight-lane primitive has a native implementation.
    pub const VECTORIZED: bool = cfg!(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        )
    ));

    #[inline(always)]
    pub fn write(self, codes: [i8; 8], dst: &mut [f32; 8]) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: NEON is enabled, and the arrays cover one byte load and two float stores.
        unsafe {
            use std::arch::aarch64::*;
            let q = vmovl_s8(vld1_s8(codes.as_ptr()));
            let convert = |q| {
                let x = vcvtq_f32_s32(q);
                match self {
                    Self::Scale(d) => vmulq_n_f32(x, d),
                    Self::Affine(d, m) => vaddq_f32(vmulq_n_f32(x, d), vdupq_n_f32(m)),
                    Self::Minimum(d, m) => vsubq_f32(vmulq_n_f32(x, d), vdupq_n_f32(m)),
                    Self::Offset(d, m) => vmulq_n_f32(vaddq_f32(x, vdupq_n_f32(m)), d),
                }
            };
            vst1q_f32(dst.as_mut_ptr(), convert(vmovl_s16(vget_low_s16(q))));
            vst1q_f32(dst.as_mut_ptr().add(4), convert(vmovl_high_s16(q)));
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        ))]
        // SAFETY: SSE2 is enabled. All accesses are unaligned and within the arrays.
        unsafe {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::*;
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::*;
            let x = _mm_loadl_epi64(codes.as_ptr().cast());
            let q = _mm_unpacklo_epi8(x, _mm_cmpgt_epi8(_mm_setzero_si128(), x));
            let sign = _mm_srai_epi16::<15>(q);
            let convert = |q| {
                let x = _mm_cvtepi32_ps(q);
                match self {
                    Self::Scale(d) => _mm_mul_ps(x, _mm_set1_ps(d)),
                    Self::Affine(d, m) => _mm_add_ps(_mm_mul_ps(x, _mm_set1_ps(d)), _mm_set1_ps(m)),
                    Self::Minimum(d, m) => {
                        _mm_sub_ps(_mm_mul_ps(x, _mm_set1_ps(d)), _mm_set1_ps(m))
                    }
                    Self::Offset(d, m) => _mm_mul_ps(_mm_add_ps(x, _mm_set1_ps(m)), _mm_set1_ps(d)),
                }
            };
            _mm_storeu_ps(dst.as_mut_ptr(), convert(_mm_unpacklo_epi16(q, sign)));
            _mm_storeu_ps(
                dst.as_mut_ptr().add(4),
                convert(_mm_unpackhi_epi16(q, sign)),
            );
        }
        #[cfg(all(feature = "test-conformance", debug_assertions))]
        if Self::VECTORIZED {
            crate::dequantize_packed_conformance::record_vector_lanes(8);
        }
        // Loaders also use the canonical codec without linking the CPU EP.
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(
                any(target_arch = "x86", target_arch = "x86_64"),
                target_feature = "sse2"
            )
        )))]
        {
            *dst = codes.map(|q| self.reference(q));
        }
    }

    #[cfg(any(
        test,
        not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(
                any(target_arch = "x86", target_arch = "x86_64"),
                target_feature = "sse2"
            )
        ))
    ))]
    fn reference(self, q: i8) -> f32 {
        let q = f32::from(q);
        match self {
            Self::Scale(d) => d * q,
            Self::Affine(d, m) => d * q + m,
            Self::Minimum(d, m) => d * q - m,
            Self::Offset(d, m) => d * (q + m),
        }
    }
}

#[test]
fn all_signed_codes_preserve_rounding_and_zero_sign() {
    use Reconstruction::*;
    for d in [0., -0., 0.1234567, -31.0125, f32::from_bits(1), f32::MAX] {
        for op in [
            Scale(d),
            Affine(d, -0.75),
            Minimum(d, -0.),
            Offset(d, 0.125),
        ] {
            for i in (0..256).step_by(8) {
                let codes = std::array::from_fn(|j| (i + j) as i8);
                let mut actual = [0.; 8];
                op.write(codes, &mut actual);
                assert_eq!(
                    actual.map(f32::to_bits),
                    codes.map(|q| op.reference(q).to_bits())
                );
            }
        }
    }
}
