//! SSE2 operations used by the shared four-lane activation polynomials.
//! Only the operations used here are defined. In particular the reduction
//! takes a comparison mask and the rounding input is bounded and nonnegative.
use arch::*;
pub(super) use arch::{
    __m128 as float32x4_t, __m128i as uint32x4_t, _mm_add_epi32 as vaddq_s32,
    _mm_add_ps as vaddq_f32, _mm_and_si128 as vandq_s32, _mm_and_si128 as vandq_u32,
    _mm_castps_si128 as vreinterpretq_s32_f32, _mm_castps_si128 as vreinterpretq_u32_f32,
    _mm_castsi128_ps as vreinterpretq_f32_s32, _mm_castsi128_ps as vreinterpretq_f32_u32,
    _mm_cvtepi32_ps as vcvtq_f32_s32, _mm_cvttps_epi32 as vcvtq_s32_f32, _mm_div_ps as vdivq_f32,
    _mm_loadu_ps as vld1q_f32, _mm_mul_ps as vmulq_f32, _mm_or_si128 as vorrq_u32,
    _mm_set1_epi32 as vdupq_n_s32, _mm_set1_ps as vdupq_n_f32, _mm_slli_epi32 as vshlq_n_s32,
    _mm_slli_epi32 as vshlq_n_u32, _mm_srli_epi32 as vshrq_n_u32, _mm_storeu_ps as vst1q_f32,
    _mm_sub_epi32 as vsubq_s32, _mm_sub_ps as vsubq_f32, _mm_xor_si128 as veorq_u32,
};
#[cfg(target_arch = "x86")]
use std::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as arch;

macro_rules! op {
    ($name:ident($($x:ident: $ty:ty),*) -> $out:ty, $expr:expr) => {
        #[inline]
        #[target_feature(enable="sse2")]
        pub(super) fn $name($($x:$ty),*) -> $out { $expr }
    }
}
type F = __m128;
type I = __m128i;

op!(vdupq_n_u32(x: u32) -> I, _mm_set1_epi32(x as i32));
op!(vreinterpretq_s32_u32(x: I) -> I, x);
op!(vreinterpretq_u32_s32(x: I) -> I, x);
op!(vmvnq_u32(x: I) -> I, _mm_xor_si128(x, _mm_set1_epi32(-1)));
op!(vabsq_f32(x: F) -> F, _mm_andnot_ps(_mm_set1_ps(-0.0), x));
op!(vnegq_f32(x: F) -> F, _mm_xor_ps(x, _mm_set1_ps(-0.0)));
op!(
    vmulq_n_f32(x: F, y: f32) -> F,
    _mm_mul_ps(x, _mm_set1_ps(y))
);
// SSE min/max return the second operand for unordered comparisons.
// Clamp bounds are finite. Keep the data operand (including NaN).
op!(vminq_f32(x: F, b: F) -> F, _mm_min_ps(b, x));
op!(vmaxq_f32(x: F, b: F) -> F, _mm_max_ps(b, x));
op!(
    vceqq_f32(x: F, y: F) -> I,
    _mm_castps_si128(_mm_cmpeq_ps(x, y))
);
op!(
    vcgeq_f32(x: F, y: F) -> I,
    _mm_castps_si128(_mm_cmpge_ps(x, y))
);
op!(
    vcgtq_f32(x: F, y: F) -> I,
    _mm_castps_si128(_mm_cmpgt_ps(x, y))
);
op!(
    vcleq_f32(x: F, y: F) -> I,
    _mm_castps_si128(_mm_cmple_ps(x, y))
);
op!(
    vcltq_f32(x: F, y: F) -> I,
    _mm_castps_si128(_mm_cmplt_ps(x, y))
);
op!(
    vtstq_s32(x: I, y: I) -> I,
    vmvnq_u32(_mm_cmpeq_epi32(_mm_and_si128(x, y), _mm_setzero_si128()))
);
op!(
    vminvq_u32(x: I) -> u32,
    u32::from(_mm_movemask_ps(_mm_castsi128_ps(x)) == 15)
);
op!(vbslq_f32(mask: I, x: F, y: F) -> F, {
    let m = _mm_castsi128_ps(mask);
    _mm_or_ps(_mm_and_ps(m, x), _mm_andnot_ps(m, y))
});
op!(
    select_i(m: I, x: I, y: I) -> I,
    _mm_or_si128(_mm_and_si128(m, x), _mm_andnot_si128(m, y))
);
op!(
    vminq_s32(x: I, y: I) -> I,
    select_i(_mm_cmpgt_epi32(x, y), y, x)
);
op!(
    vmaxq_s32(x: I, y: I) -> I,
    select_i(_mm_cmpgt_epi32(x, y), x, y)
);
op!(vrndnq_f32(x: F) -> F, _mm_cvtepi32_ps(_mm_cvtps_epi32(x)));
op!(lane_zero(x: F) -> f32, _mm_cvtss_f32(x));
// Polynomial steps round twice on this ISA. Widen cancellation-sensitive
// range reduction to keep all 48 product bits until after subtraction.
op!(
    mul_add(a: F, b: F, c: F) -> F,
    _mm_add_ps(a, _mm_mul_ps(b, c))
);
op!(mul_sub(a: F, b: F, c: F) -> F, {
    let reduce = |a, b, c| {
        _mm_cvtpd_ps(_mm_sub_pd(
            _mm_cvtps_pd(a),
            _mm_mul_pd(_mm_cvtps_pd(b), _mm_cvtps_pd(c)),
        ))
    };
    let hi = |x| _mm_movehl_ps(x, x);
    _mm_movelh_ps(reduce(a, b, c), reduce(hi(a), hi(b), hi(c)))
});

// CELU compares with zero. Select the numeric operand on unordered
// comparisons and +0 on ties in max, including max(+0, -0).
op!(vmaxnmq_f32(zero: F, x: F) -> F, _mm_max_ps(x, zero));
op!(vminnmq_f32(zero: F, x: F) -> F, _mm_min_ps(x, zero));
