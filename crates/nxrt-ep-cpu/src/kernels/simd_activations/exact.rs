//! Baseline vector implementations for pointwise operations with no
//! approximation budget. Scalar arithmetic is confined to the final 0–3 lanes.
#[derive(Clone, Copy)]
pub(super) enum Op {
    Sqrt,
    Neg,
    Abs,
    Reciprocal,
    Floor,
    Ceil,
    Round,
    Sign,
    Softsign,
    LeakyRelu(f32),
    HardSigmoid(f32, f32),
    HardSwish,
    ThresholdedRelu(f32),
}

impl Op {
    #[inline(always)]
    pub(super) fn apply(self, input: &[f32], output: &mut [f32]) -> usize {
        assert_eq!(input.len(), output.len());
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: NEON is enabled and both slices contain four full lanes per iteration.
        unsafe {
            use std::arch::aarch64::*;
            let zero = vdupq_n_f32(0.);
            let one = vdupq_n_f32(1.);
            for (src, dst) in input.chunks_exact(4).zip(output.chunks_exact_mut(4)) {
                let x = vld1q_f32(src.as_ptr());
                let clamp_affine = |a, b| {
                    let y = vaddq_f32(vmulq_n_f32(x, a), vdupq_n_f32(b));
                    vbslq_f32(
                        vcltq_f32(y, zero),
                        zero,
                        vbslq_f32(vcgtq_f32(y, one), one, y),
                    )
                };
                let y = match self {
                    Self::Sqrt => vsqrtq_f32(x),
                    Self::Neg => vnegq_f32(x),
                    Self::Abs => vabsq_f32(x),
                    Self::Reciprocal => vdivq_f32(one, x),
                    Self::Floor => vrndmq_f32(x),
                    Self::Ceil => vrndpq_f32(x),
                    Self::Round => vrndnq_f32(x),
                    Self::Sign => {
                        let sign = vbslq_f32(vcltq_f32(x, zero), vnegq_f32(one), one);
                        vbslq_f32(
                            vceqq_f32(x, x),
                            vbslq_f32(vceqq_f32(x, zero), zero, sign),
                            x,
                        )
                    }
                    Self::Softsign => vdivq_f32(x, vaddq_f32(one, vabsq_f32(x))),
                    Self::LeakyRelu(a) => vbslq_f32(vcltq_f32(x, zero), vmulq_n_f32(x, a), x),
                    Self::ThresholdedRelu(a) => vbslq_f32(vcgtq_f32(x, vdupq_n_f32(a)), x, zero),
                    Self::HardSigmoid(a, b) => clamp_affine(a, b),
                    Self::HardSwish => vmulq_f32(x, clamp_affine(1. / 6., 0.5)),
                };
                vst1q_f32(dst.as_mut_ptr(), y);
            }
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        ))]
        // SAFETY: SSE2 is enabled. Loads and stores are unaligned and cover full chunks.
        unsafe {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::*;
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::*;
            let zero = _mm_setzero_ps();
            let one = _mm_set1_ps(1.);
            let sign = _mm_set1_ps(-0.);
            let select = |mask, a, b| _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b));
            for (src, dst) in input.chunks_exact(4).zip(output.chunks_exact_mut(4)) {
                let x = _mm_loadu_ps(src.as_ptr());
                let clamp_affine = |a, b| {
                    let y = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(a), x), _mm_set1_ps(b));
                    _mm_max_ps(zero, _mm_min_ps(one, y))
                };
                let y = match self {
                    Self::Sqrt => _mm_sqrt_ps(x),
                    Self::Neg => _mm_xor_ps(x, sign),
                    Self::Abs => _mm_andnot_ps(sign, x),
                    Self::Reciprocal => _mm_div_ps(one, x),
                    Self::Floor | Self::Ceil | Self::Round => {
                        // Large finite f32 values are already integers. Truncate
                        // only small magnitudes and restore the sign even at zero.
                        let mag = _mm_andnot_ps(sign, x);
                        let small = _mm_cmplt_ps(mag, _mm_set1_ps(8388608.));
                        let abs = _mm_and_ps(mag, small);
                        let integral = _mm_cvttps_epi32(abs);
                        let base = _mm_cvtepi32_ps(integral);
                        let rem = _mm_sub_ps(abs, base);
                        let increment = match self {
                            Self::Floor => {
                                _mm_and_ps(_mm_cmplt_ps(x, zero), _mm_cmpgt_ps(rem, zero))
                            }
                            Self::Ceil => {
                                _mm_and_ps(_mm_cmpgt_ps(x, zero), _mm_cmpgt_ps(rem, zero))
                            }
                            _ => {
                                let half = _mm_set1_ps(0.5);
                                let odd = _mm_castsi128_ps(_mm_cmpeq_epi32(
                                    _mm_and_si128(integral, _mm_set1_epi32(1)),
                                    _mm_set1_epi32(1),
                                ));
                                _mm_or_ps(
                                    _mm_cmpgt_ps(rem, half),
                                    _mm_and_ps(_mm_cmpeq_ps(rem, half), odd),
                                )
                            }
                        };
                        let rounded = _mm_add_ps(base, _mm_and_ps(increment, one));
                        select(small, _mm_or_ps(rounded, _mm_and_ps(x, sign)), x)
                    }
                    Self::Sign => {
                        let s = _mm_or_ps(one, _mm_and_ps(x, sign));
                        select(
                            _mm_cmpunord_ps(x, x),
                            x,
                            _mm_andnot_ps(_mm_cmpeq_ps(x, zero), s),
                        )
                    }
                    Self::Softsign => _mm_div_ps(x, _mm_add_ps(one, _mm_andnot_ps(sign, x))),
                    Self::LeakyRelu(a) => {
                        select(_mm_cmplt_ps(x, zero), _mm_mul_ps(_mm_set1_ps(a), x), x)
                    }
                    Self::ThresholdedRelu(a) => _mm_and_ps(_mm_cmpgt_ps(x, _mm_set1_ps(a)), x),
                    Self::HardSigmoid(a, b) => clamp_affine(a, b),
                    Self::HardSwish => _mm_mul_ps(x, clamp_affine(1. / 6., 0.5)),
                };
                _mm_storeu_ps(dst.as_mut_ptr(), y);
            }
        }
        input.len() / 4 * 4
    }
}

#[test]
fn baseline_exact_vectors_match_scalar_at_boundaries() {
    use super::*;
    use Op::*;
    let mut input = vec![
        0.,
        -0.,
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::from_bits(1),
        -f32::from_bits(1),
        -8388608.,
        8388609.,
        f32::MAX,
        f32::MIN,
        0.01,
    ];
    for n in -128..128 {
        let x = n as f32 + 0.5;
        input.extend([x.next_down(), x, x.next_up(), n as f32]);
    }
    let mut out = vec![0.; input.len()];
    for op in [
        Sqrt,
        Neg,
        Abs,
        Reciprocal,
        Floor,
        Ceil,
        Round,
        Sign,
        Softsign,
        LeakyRelu(0.2),
        HardSwish,
        HardSigmoid(0.2, 0.5),
        ThresholdedRelu(-0.5),
    ] {
        assert_eq!(op.apply(&input, &mut out), input.len());
        for (&x, &got) in input.iter().zip(&out) {
            let want = match op {
                Sqrt => x.sqrt(),
                Neg => -x,
                Abs => x.abs(),
                Reciprocal => 1. / x,
                Floor => x.floor(),
                Ceil => x.ceil(),
                Round => x.round_ties_even(),
                Sign => sign_scalar(x),
                Softsign => softsign_scalar(x),
                LeakyRelu(a) => leaky_relu_scalar(x, a),
                HardSigmoid(a, b) => hard_sigmoid_scalar(x, a, b),
                HardSwish => hard_swish_scalar(x),
                ThresholdedRelu(a) => thresholded_relu_scalar(x, a),
            };
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "input {x}, got {got}, expected {want}"
            );
        }
    }
}
