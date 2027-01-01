use super::{GELU_B, GELU_C, erf_c, exp_c, log_c, logistic_c, tanh_c};
use core::arch::x86_64::*;

/// `[-1; 7] ++ [0; 8]`. Loading 8 lanes at offset `7 - rem` yields a mask
    /// with exactly `rem` active lanes for `rem` in `1..=7`.
    #[rustfmt::skip]
    static MASK_TABLE: [i32; 15] = [
        -1, -1, -1, -1, -1, -1, -1,
        0, 0, 0, 0, 0, 0, 0, 0,
    ];

/// Mask selecting the low `rem` lanes. `rem` must be in `1..=7`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tail_mask(rem: usize) -> __m256i {
    debug_assert!((1..=7).contains(&rem));
    // SAFETY: `7 - rem` is in `0..=6`, so the 8-lane read stays inside the
    // 15-element table.
    unsafe { _mm256_loadu_si256(MASK_TABLE.as_ptr().add(7 - rem).cast()) }
}

/// MLAS's NaN-preserving two-step clamp. `maxps`/`minps` return their
/// *second* operand when either input is NaN, so passing the value second
/// lets NaN through.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn clamp_nan_preserving(v: __m256, lower: f32, upper: f32) -> __m256 {
    let v = _mm256_max_ps(_mm256_set1_ps(lower), v);
    _mm256_min_ps(_mm256_set1_ps(upper), v)
}

/// `tanh` over 8 lanes, following `MlasTanhKernel` but saturating to `±1`
/// outside `[-9, 9]` instead of returning the polynomial at the clamp
/// point.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn tanh_ps(x: __m256) -> __m256 {
    unsafe {
        let v = clamp_nan_preserving(x, tanh_c::LOWER, tanh_c::UPPER);
        let v2 = _mm256_mul_ps(v, v);

        let mut p = _mm256_fmadd_ps(
            v2,
            _mm256_set1_ps(tanh_c::ALPHA_13),
            _mm256_set1_ps(tanh_c::ALPHA_11),
        );
        p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_9));
        p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_7));
        p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_5));
        p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_3));
        p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(tanh_c::ALPHA_1));
        p = _mm256_mul_ps(p, v);

        let mut q = _mm256_fmadd_ps(
            v2,
            _mm256_set1_ps(tanh_c::BETA_6),
            _mm256_set1_ps(tanh_c::BETA_4),
        );
        q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(tanh_c::BETA_2));
        q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(tanh_c::BETA_0));

        // The rational overshoots `tanh`'s mathematical range. Sweeping
        // every f32 in `[8, 9]` through this exact FMA evaluation order,
        // `p/q` exceeds `1.0` for 57 437 of them, spanning
        // `[8.127431, 8.999997]` and peaking at `1.0000002` near
        // `|x| = 8.4755`. ORT ships the overshoot — ORT 1.28.0 CPU
        // `Tanh(8.442762)` returns `1.0000001` — and downstream code is
        // entitled to assume `|tanh| <= 1`, so we pin to `[-1, 1]`. This
        // is a deliberate, measured divergence from ORT in favour of the
        // mathematical range. (The counts are FMA-specific: the same
        // constants evaluated without fusion overshoot on only 26 503
        // points over `[8.052297, 8.999964]`.)
        // The `[-1, 1]` clamp is also the saturation. Because the input was
        // already clamped to `[-9, 9]`, the largest argument the rational
        // ever sees is `±9` — and there `p` and `q` come out bit-equal
        // (`0x3fcd33e9`), so `p/q` is *exactly* `±1.0` and the clamp,
        // being inclusive, returns it unchanged. The margin is equality,
        // not slack: the overshoot to `1.0000001` happens strictly inside
        // the range, near `|v| = 8.9999971`, and is what the clamp is
        // actually for. So every `|x| >= 9` — up to and including `±Inf` —
        // already leaves here as exactly `±1` without a separate
        // saturation step, and `NaN` survives because `maxps`/`minps`
        // return their second operand on an unordered compare.
        // `saturation_blend_is_redundant_exhaustively` proves this over
        // all 1 047 527 424 finite `f32` with `|x| >= 9`, under the
        // default rounding mode (the property also holds under the other
        // three, but only round-to-nearest is exercised in CI).
        clamp_nan_preserving(_mm256_div_ps(p, q), -1.0, 1.0)
    }
}

/// `sigmoid` over 8 lanes, following `MlasLogisticKernel` but saturating
/// to `0` / `1` outside `[-18, 18]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sigmoid_ps(x: __m256) -> __m256 {
    unsafe {
        let v = clamp_nan_preserving(x, logistic_c::LOWER, logistic_c::UPPER);
        let v2 = _mm256_mul_ps(v, v);

        let mut p = _mm256_fmadd_ps(
            v2,
            _mm256_set1_ps(logistic_c::ALPHA_9),
            _mm256_set1_ps(logistic_c::ALPHA_7),
        );
        p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(logistic_c::ALPHA_5));
        p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(logistic_c::ALPHA_3));
        p = _mm256_fmadd_ps(p, v2, _mm256_set1_ps(logistic_c::ALPHA_1));
        p = _mm256_mul_ps(p, v);

        let mut q = _mm256_fmadd_ps(
            v2,
            _mm256_set1_ps(logistic_c::BETA_10),
            _mm256_set1_ps(logistic_c::BETA_8),
        );
        q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(logistic_c::BETA_6));
        q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(logistic_c::BETA_4));
        q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(logistic_c::BETA_2));
        q = _mm256_fmadd_ps(q, v2, _mm256_set1_ps(logistic_c::BETA_0));

        let poly = _mm256_add_ps(_mm256_div_ps(p, q), _mm256_set1_ps(0.5));

        // As in `tanh_ps`, the `[0, 1]` clamp is also the saturation. The
        // rational only ever sees `±18`: at `+18` it gives exactly `1.0`,
        // which the inclusive clamp passes through, and at `-18` it gives
        // `-5.96e-8`, which the clamp pulls to `0.0`. Either way `|x| >=
        // 18` and `±Inf` leave here saturated without a separate step.
        // `saturation_blend_is_redundant_exhaustively` proves this over
        // all 1 039 138 816 finite `f32` with `|x| >= 18`.
        clamp_nan_preserving(poly, 0.0, 1.0)
    }
}

/// `0.5·x·(1 + tanh(B·(x + C·x³)))` over 8 lanes.
///
/// `x = -Inf` is pinned to `0` to match the scalar kernel: the natural
/// evaluation gives `0.5·(-Inf)·(1 - 1) = NaN`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn tanh_gelu_ps(x: __m256) -> __m256 {
    unsafe {
        let x2 = _mm256_mul_ps(x, x);
        // B·x + B·C·x³, arranged so a single fma covers the cubic term.
        let inner = _mm256_mul_ps(
            _mm256_set1_ps(GELU_B),
            _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(GELU_C), x2), x, x),
        );
        let t = tanh_ps(inner);
        let y = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_set1_ps(0.5), x),
            _mm256_add_ps(_mm256_set1_ps(1.0), t),
        );
        // Blending against zero is an `andnot` of the compare mask, which
        // is one uop where `vblendvps` is two on Zen. The mask is all-ones
        // or all-zeros, so the two are exactly equivalent here.
        let neg_inf = _mm256_cmp_ps(x, _mm256_set1_ps(f32::NEG_INFINITY), _CMP_EQ_OQ);
        _mm256_andnot_ps(neg_inf, y)
    }
}

/// `x·sigmoid(alpha·x)` over 8 lanes, with `x = -Inf` pinned to `0`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn quick_gelu_ps(x: __m256, alpha: __m256) -> __m256 {
    unsafe {
        let s = sigmoid_ps(_mm256_mul_ps(alpha, x));
        let y = _mm256_mul_ps(x, s);
        // Blending against zero is an `andnot` of the compare mask, which
        // is one uop where `vblendvps` is two on Zen. The mask is all-ones
        // or all-zeros, so the two are exactly equivalent here.
        let neg_inf = _mm256_cmp_ps(x, _mm256_set1_ps(f32::NEG_INFINITY), _CMP_EQ_OQ);
        _mm256_andnot_ps(neg_inf, y)
    }
}

/// `erf` over 8 lanes, following `MlasErfKernel` step for step.
///
/// Both branches are evaluated for every lane and merged with `or`, which
/// is what MLAS does: the inactive branch is forced to `+0.0` — the small
/// branch by `andnot(split, ..)`, the big branch because zeroing its input
/// collapses the polynomial to `1 - exp(-0) = 0` — so the `or` acts as a
/// select. Being branch-free is why this beats a scalar `libm::erf` by far
/// more than the 8× the SIMD width alone would give.
///
/// The sign is stripped up front (`erf` is odd) and re-applied at the end
/// with an `or`, so `erf(-0.0) = -0.0` and a negative `NaN` stays negative.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn erf_ps(x: __m256) -> __m256 {
    unsafe {
        let neg_zero = _mm256_set1_ps(-0.0);
        let sign = _mm256_and_ps(x, neg_zero);
        // `minps` returns its *second* operand when either is NaN, so a
        // NaN input survives the clamp — matching MLAS's operand order.
        let abs = _mm256_min_ps(
            _mm256_set1_ps(erf_c::UPPER_ABS_RANGE),
            _mm256_andnot_ps(neg_zero, x),
        );
        let sq = _mm256_mul_ps(abs, abs);

        // |x| <= 0.921875: erf(x) = |x|·(1 + P(x²)).
        let mut small = _mm256_fmadd_ps(
            _mm256_set1_ps(erf_c::SMALL_P0),
            sq,
            _mm256_set1_ps(erf_c::SMALL_P1),
        );
        small = _mm256_fmadd_ps(small, sq, _mm256_set1_ps(erf_c::SMALL_P2));
        small = _mm256_fmadd_ps(small, sq, _mm256_set1_ps(erf_c::SMALL_P3));
        small = _mm256_fmadd_ps(small, sq, _mm256_set1_ps(erf_c::SMALL_P4));
        small = _mm256_fmadd_ps(small, sq, _mm256_set1_ps(erf_c::SMALL_P5_MINUS_ONE));
        small = _mm256_fmadd_ps(small, abs, abs);

        // Ordered `>`, so a NaN lane is *false* here and therefore keeps
        // the small branch, whose polynomial already produced that NaN.
        let split = _mm256_cmp_ps(abs, _mm256_set1_ps(erf_c::SPLIT_BOUNDARY), _CMP_GT_OQ);
        let small = _mm256_andnot_ps(split, small);

        // |x| > 0.921875: erf(x) = 1 - exp(-R(|x|)).
        //
        // `R` is a degree-6 polynomial, evaluated by Estrin's scheme rather
        // than Horner's. Horner is six dependent FMAs deep; Estrin splits it
        // as `a^3 * (c0 a^3 + c1 a^2 + c2 a + c3) + (c4 a^2 + c5 a + c6)`,
        // whose halves evaluate independently, and is three deep for two
        // extra multiplies. See the note on [`erf_ps`] for why depth is what
        // costs here.
        let abs = _mm256_and_ps(split, abs);
        let sq_abs = _mm256_mul_ps(abs, abs);
        let cube_abs = _mm256_mul_ps(sq_abs, abs);
        let hi = _mm256_fmadd_ps(
            _mm256_set1_ps(erf_c::BIG_P0),
            abs,
            _mm256_set1_ps(erf_c::BIG_P1),
        );
        let hi_lo = _mm256_fmadd_ps(
            _mm256_set1_ps(erf_c::BIG_P2),
            abs,
            _mm256_set1_ps(erf_c::BIG_P3),
        );
        let hi = _mm256_fmadd_ps(hi, sq_abs, hi_lo);
        let lo = _mm256_fmadd_ps(
            _mm256_set1_ps(erf_c::BIG_P4),
            abs,
            _mm256_set1_ps(erf_c::BIG_P5),
        );
        let lo = _mm256_fmadd_ps(lo, abs, _mm256_set1_ps(erf_c::BIG_P6_MINUS_ONE));
        let big = _mm256_fmadd_ps(hi, cube_abs, lo);
        let big = _mm256_fmadd_ps(big, abs, abs);

        let neg_big = _mm256_max_ps(
            _mm256_set1_ps(erf_c::EXP_LOWER_RANGE),
            _mm256_xor_ps(big, neg_zero),
        );
        let y = _mm256_sub_ps(_mm256_set1_ps(1.0), exp_ps(neg_big));

        _mm256_or_ps(_mm256_or_ps(small, y), sign)
    }
}

/// `exp` over 8 lanes for arguments already clamped to
/// `[EXP_LOWER_RANGE, 0]`, using `MlasErfConstants`' `exp` parameters.
///
/// Range-reduces `x = k·ln2 + f` with `k` obtained by the add-then-subtract
/// round-to-integer trick, evaluates a degree-6 polynomial on `f`, then
/// scales by `2^k` built directly in the exponent field. Only the `erf` big
/// branch calls this, so it deliberately does *not* handle overflow, `Inf`
/// or `NaN`: those lanes are masked off before they reach it.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps(x: __m256) -> __m256 {
    unsafe {
        let magic = _mm256_set1_ps(erf_c::EXP_C);
        let k = _mm256_fmadd_ps(_mm256_set1_ps(erf_c::EXP_LOG2_RECIPROCAL), x, magic);
        let k = _mm256_sub_ps(k, magic);

        let mut f = _mm256_fmadd_ps(k, _mm256_set1_ps(erf_c::EXP_LOG2_HI), x);
        f = _mm256_fmadd_ps(k, _mm256_set1_ps(erf_c::EXP_LOG2_LO), f);

        // Estrin again: three deep instead of six, for two extra
        // multiplies. This chain sits on `erf`'s critical path, behind the
        // big-branch polynomial, so its depth is what the whole kernel waits
        // on.
        let sq_f = _mm256_mul_ps(f, f);
        let cube_f = _mm256_mul_ps(sq_f, f);
        let hi = _mm256_fmadd_ps(
            _mm256_set1_ps(erf_c::EXP_P0),
            f,
            _mm256_set1_ps(erf_c::EXP_P1),
        );
        let hi_lo = _mm256_fmadd_ps(
            _mm256_set1_ps(erf_c::EXP_P2),
            f,
            _mm256_set1_ps(erf_c::EXP_P3),
        );
        let hi = _mm256_fmadd_ps(hi, sq_f, hi_lo);
        let lo = _mm256_fmadd_ps(
            _mm256_set1_ps(erf_c::EXP_P4),
            f,
            _mm256_set1_ps(erf_c::EXP_P5),
        );
        let lo = _mm256_fmadd_ps(lo, f, _mm256_set1_ps(erf_c::EXP_P6));
        let p = _mm256_fmadd_ps(hi, cube_f, lo);

        _mm256_mul_ps(p, power_of_2_ps(k))
    }
}

/// Full-range `exp` over 8 lanes: a port of `MlasComputeExpVector`.
///
/// Unlike [`exp_ps`], which the `erf` big branch calls with arguments that
/// are already clamped to `[-88.376, 0]`, this covers the entire `f32`
/// line. Two differences buy that:
///
/// * `2^m` is reconstructed in **two** pieces (XNNPACK's refinement). One
///   exponent field cannot express the full `[-150, 128]` range a
///   general-purpose `exp` needs, so the biased exponent is split into a
///   clamped `normal` part and an `overflow` remainder, and the two are
///   applied at different points in the Horner chain. This is what lets
///   subnormal results come out right instead of flushing early.
/// # `NaN` survives without a mask, and the clamp's operand order is why
///
/// The reconstruction reinterprets `biased` as an integer, and for a `NaN`
/// argument that integer is meaningless — so it is worth being explicit
/// about why a `NaN` cannot come out finite. `MINPS`/`MAXPS` return their
/// **second** operand when either input is unordered. Both clamp steps put
/// the value being clamped second (`min(UPPER, x)`, then `max(LOWER, v)`),
/// so a `NaN` argument passes through the clamp unchanged; the first
/// polynomial `fmadd(P0, v, P1)` then carries it into `p`, and every later
/// step multiplies or adds `p`, so the `NaN` reaches the result. It holds
/// for every payload and both signs, quiet and signalling alike, because
/// `NaN * anything` is `NaN` — including `NaN * 0` and `NaN * Inf`, the two
/// values the integer path can produce.
///
/// **The operand order in the clamp is therefore load-bearing.** Rewriting
/// `min(UPPER, x)` as `min(x, UPPER)` would silently replace every `NaN`
/// with `UPPER_RANGE` and turn `exp(NaN)` into `+Inf`.
/// [`exp_tests::nan_propagates_instead_of_becoming_finite`] pins this.
///
/// An explicit `_CMP_UNORD_Q` compare plus `blendv` was measured as the
/// alternative and cost about 10% of throughput at 256 K elements for no
/// behavioural difference.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn exp_full_ps(x: __m256) -> __m256 {
    let mut v = _mm256_min_ps(_mm256_set1_ps(exp_c::UPPER_RANGE), x);
    v = _mm256_max_ps(_mm256_set1_ps(exp_c::LOWER_RANGE), v);

    let bias = _mm256_set1_ps(exp_c::ROUNDING_BIAS);
    let biased = _mm256_fmadd_ps(v, _mm256_set1_ps(exp_c::LOG2_RECIPROCAL), bias);
    let m = _mm256_sub_ps(biased, bias);

    v = _mm256_fmadd_ps(m, _mm256_set1_ps(exp_c::LOG2_HIGH), v);
    v = _mm256_fmadd_ps(m, _mm256_set1_ps(exp_c::LOG2_LOW), v);

    let max_exp = _mm256_set1_epi32(exp_c::MAXIMUM_EXPONENT);
    let min_exp = _mm256_set1_epi32(exp_c::MINIMUM_EXPONENT);
    let raw = _mm256_slli_epi32::<23>(_mm256_castps_si256(biased));
    let normal = _mm256_max_epi32(_mm256_min_epi32(raw, max_exp), min_exp);
    let overflow = _mm256_add_epi32(_mm256_sub_epi32(raw, normal), max_exp);
    let normal = _mm256_add_epi32(normal, max_exp);
    let overflow = _mm256_castsi256_ps(overflow);
    let normal = _mm256_castsi256_ps(normal);

    let mut p = _mm256_set1_ps(exp_c::P0);
    p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P1));
    p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P2));
    p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P3));
    p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P4));
    p = _mm256_fmadd_ps(p, v, _mm256_set1_ps(exp_c::P56));

    v = _mm256_mul_ps(v, overflow);
    p = _mm256_fmadd_ps(p, v, overflow);
    p = _mm256_mul_ps(p, normal);

    p
}

/// `ln(x)` for eight lanes, the Cephes decomposition.
///
/// `x = m * 2^e` with `m` folded into `[sqrt(0.5), sqrt(2))`, then
/// `ln x = ln m + e ln 2`, with `ln m` from a degree-8 polynomial in
/// `f = m - 1`. `ln 2` is split `HI + LO` so `e * HI` is exact.
///
/// Denormals are handled rather than flushed: they carry no usable exponent
/// field, so they are pre-scaled by `2^25` and `25` is taken back off the
/// recovered exponent. That keeps the whole subnormal range accurate
/// instead of returning `-Inf` for it.
///
/// Every IEEE special is restored by a final blend, because the bit
/// surgery in the middle destroys them:
///
/// | input | result |
/// |---|---|
/// | `+Inf` | `+Inf` |
/// | `±0` | `-Inf` |
/// | `x < 0` | `NaN` |
/// | `NaN` | that same `NaN`, payload intact |
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn log_ps(x: __m256) -> __m256 {
    let zero = _mm256_setzero_ps();

    // Denormals (and only denormals: the compare is ordered, so NaN
    // and negatives answer false, and they are overwritten at the end
    // anyway) get scaled into the normal range first.
    let is_denorm = _mm256_and_ps(
        _mm256_cmp_ps(x, _mm256_set1_ps(f32::MIN_POSITIVE), _CMP_LT_OQ),
        _mm256_cmp_ps(x, zero, _CMP_GT_OQ),
    );
    let scale = _mm256_blendv_ps(
        _mm256_set1_ps(1.0),
        _mm256_set1_ps(log_c::DENORM_SCALE),
        is_denorm,
    );
    let scaled = _mm256_mul_ps(x, scale);
    let exp_fix = _mm256_and_ps(is_denorm, _mm256_set1_ps(log_c::DENORM_EXP));

    let bits = _mm256_castps_si256(scaled);
    // 126, not 127: the mantissa below is forced into [0.5, 1) rather than
    // [1, 2), so `x == m * 2^(field - 126)`. Using the usual 127 bias here
    // costs exactly one `ln 2` and is invisible near `x = 1`, which is why
    // it has to be caught at the top of the range (`ln(f32::MAX)`).
    let raw_exp = _mm256_sub_epi32(_mm256_srli_epi32::<23>(bits), _mm256_set1_epi32(126));
    let mut e = _mm256_sub_ps(_mm256_cvtepi32_ps(raw_exp), exp_fix);

    // Mantissa into [0.5, 1): keep the fraction field, force the
    // exponent field to 126.
    let m = _mm256_or_ps(
        _mm256_and_ps(
            scaled,
            _mm256_castsi256_ps(_mm256_set1_epi32(0x807f_ffffu32 as i32)),
        ),
        _mm256_set1_ps(0.5),
    );

    // Fold to [sqrt(0.5), sqrt(2)): below the split point, double the
    // mantissa and borrow one from the exponent.
    let lt = _mm256_cmp_ps(m, _mm256_set1_ps(log_c::SQRT_HALF), _CMP_LT_OQ);
    e = _mm256_sub_ps(e, _mm256_and_ps(lt, _mm256_set1_ps(1.0)));
    let f = _mm256_sub_ps(_mm256_add_ps(m, _mm256_and_ps(lt, m)), _mm256_set1_ps(1.0));

    let z = _mm256_mul_ps(f, f);
    let mut poly = _mm256_set1_ps(log_c::P0);
    poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P1));
    poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P2));
    poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P3));
    poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P4));
    poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P5));
    poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P6));
    poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P7));
    poly = _mm256_fmadd_ps(poly, f, _mm256_set1_ps(log_c::P8));
    poly = _mm256_mul_ps(poly, _mm256_mul_ps(f, z));

    poly = _mm256_fmadd_ps(e, _mm256_set1_ps(log_c::LN2_LO), poly);
    poly = _mm256_fnmadd_ps(z, _mm256_set1_ps(0.5), poly);
    let mut r = _mm256_add_ps(f, poly);
    r = _mm256_fmadd_ps(e, _mm256_set1_ps(log_c::LN2_HI), r);

    // Specials, innermost first.
    let nan = _mm256_set1_ps(f32::NAN);
    r = _mm256_blendv_ps(
        r,
        _mm256_set1_ps(f32::INFINITY),
        _mm256_cmp_ps(x, _mm256_set1_ps(f32::INFINITY), _CMP_EQ_OQ),
    );
    // `-0.0 < 0.0` is false in IEEE, so both zeros land here and both
    // give `-Inf`, which is what `f32::ln` does.
    r = _mm256_blendv_ps(
        r,
        _mm256_set1_ps(f32::NEG_INFINITY),
        _mm256_cmp_ps(x, zero, _CMP_EQ_OQ),
    );
    r = _mm256_blendv_ps(r, nan, _mm256_cmp_ps(x, zero, _CMP_LT_OQ));
    // Pass the original through so the payload survives.
    _mm256_blendv_ps(r, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q))
}

/// `LeakyRelu(x) = x` for `x >= 0`, `alpha * x` below it.
///
/// One ordered compare and one blend. NaN answers false to `x < 0` and is
/// passed through as itself; `-0.0` also answers false and keeps its sign,
/// matching the scalar's `x >= 0` identity branch.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn leaky_relu_ps(x: __m256, alpha: __m256) -> __m256 {
    let below = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    _mm256_blendv_ps(x, _mm256_mul_ps(alpha, x), below)
}

/// `HardSigmoid(x) = max(0, min(1, alpha * x + beta))`.
///
/// The operand order of both clamps is load-bearing: `minps a, b` and
/// `maxps a, b` return `b` whenever either operand is unordered, so the
/// value has to be the *second* operand for NaN to survive. Written the
/// other way round this returns `1` then `0` for a NaN input, silently.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn hard_sigmoid_ps(x: __m256, alpha: __m256, beta: __m256) -> __m256 {
    // Use separate mul + add rather than FMA so cancellation matches the
    // scalar `alpha * x + beta` rounding across the SIMD dispatch threshold.
    let t = _mm256_add_ps(_mm256_mul_ps(alpha, x), beta);
    let capped = _mm256_min_ps(_mm256_set1_ps(1.0), t);
    _mm256_max_ps(_mm256_setzero_ps(), capped)
}

/// `ThresholdedRelu(x) = x` for `x > alpha`, `0` otherwise.
///
/// NaN answers false to the ordered `>` and is therefore *not* passed
/// through: it becomes `0`, exactly as the scalar's `if x > alpha` does.
/// This is the one activation in this file where dropping NaN is the
/// correct answer rather than a bug, because the comparison, not the
/// arithmetic, decides the output.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn thresholded_relu_ps(x: __m256, alpha: __m256) -> __m256 {
    let keep = _mm256_cmp_ps(x, alpha, _CMP_GT_OQ);
    _mm256_and_ps(x, keep)
}

/// `Selu(x) = gamma * x` for `x > 0`, `gamma * alpha * (e^x - 1)` otherwise.
///
/// The compare is `x <= 0` and ordered, which is ONNX's `x > 0` inverted:
/// both zeros take the exponential branch and come out `+0`, matching ORT
/// (see `selu_scalar`), while NaN answers false and is passed through the
/// identity branch as `gamma * NaN`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn selu_ps(x: __m256, alpha: __m256, gamma: __m256) -> __m256 {
    // SAFETY: `#[target_feature(enable = "avx2,fma")]` on this function is
    // the same guarantee `exp_full_ps` asks for.
    let ex = unsafe { exp_full_ps(x) };
    let neg = _mm256_mul_ps(alpha, _mm256_sub_ps(ex, _mm256_set1_ps(1.0)));
    let below = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LE_OQ);
    _mm256_mul_ps(gamma, _mm256_blendv_ps(x, neg, below))
}

/// `Elu(x) = x` for `x >= 0`, `alpha * (e^x - 1)` below it.
///
/// `alpha` arrives pre-splatted; it is a node attribute, so it is
/// broadcast once per call rather than once per block.
///
/// The compare is `x < 0` and ordered, which settles all three awkward
/// inputs at once: NaN answers false and is passed through as itself,
/// `-0.0` answers false and stays `-0.0` (matching the scalar's `x >= 0`),
/// and `-Inf` answers true and lands on `alpha * (0 - 1) = -alpha`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn elu_ps(x: __m256, alpha: __m256) -> __m256 {
    // SAFETY: `#[target_feature(enable = "avx2,fma")]` on this function is
    // the same guarantee `exp_full_ps` asks for.
    let ex = unsafe { exp_full_ps(x) };
    let neg = _mm256_mul_ps(alpha, _mm256_sub_ps(ex, _mm256_set1_ps(1.0)));
    let below = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    _mm256_blendv_ps(x, neg, below)
}

/// `Celu(x) = max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
///
/// Evaluated exactly as ONNX writes it. `alpha` is reciprocated once by the
/// caller so the per-element cost is a multiply rather than a divide.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn celu_ps(x: __m256, alpha: __m256, inv_alpha: __m256) -> __m256 {
    unsafe {
        let zero = _mm256_setzero_ps();
        let e = exp_full_ps(_mm256_mul_ps(x, inv_alpha));
        let neg = _mm256_mul_ps(alpha, _mm256_sub_ps(e, _mm256_set1_ps(1.0)));
        // MAXPS and MINPS select the second operand on NaN or ties.
        // Keep x second to propagate NaN. Keep +0 second on the
        // negative half so -0 from both terms cannot survive the sum.
        _mm256_add_ps(_mm256_max_ps(zero, x), _mm256_min_ps(neg, zero))
    }
}

/// `Softplus(x) = max(x, 0) + log1p(exp(-|x|))` using the Sterbenz/Kahan
/// cancellation-free `log1p(u) = (s == 1) ? u : log(s) * (u / (s - 1))`
/// identity for `u = exp(-|x|) in [0, 1]`. Substitutes `1.0` for zero
/// divisors before dividing so finite inputs never raise `FE_DIVBYZERO`
/// or `FE_INVALID`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn softplus_ps(x: __m256) -> __m256 {
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let neg_abs = _mm256_or_ps(x, _mm256_set1_ps(-0.0));
    // SAFETY: `avx2,fma` enabled by function attribute.
    let u = unsafe { exp_full_ps(neg_abs) };
    let s = _mm256_add_ps(one, u);
    let d = _mm256_sub_ps(s, one);
    let d_is_zero = _mm256_cmp_ps(d, zero, _CMP_EQ_OQ);
    let safe_d = _mm256_blendv_ps(d, one, d_is_zero);
    // SAFETY: `avx2,fma` enabled by function attribute.
    let log_s = unsafe { log_ps(s) };
    let ratio = _mm256_mul_ps(log_s, _mm256_div_ps(u, safe_d));
    let lp = _mm256_blendv_ps(ratio, u, d_is_zero);
    // Operand order is load-bearing: `maxps(0, x)` returns `x` when `x` is NaN.
    let pos = _mm256_max_ps(zero, x);
    _mm256_add_ps(pos, lp)
}

/// `Mish(x) = x * tanh(softplus(x))`, expressed directly in terms of
/// `e = exp(-|x|) in [0, 1]` so subnormal negative tails (`x = -100`) do
/// not flush prematurely inside `tanh_ps`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn mish_ps(x: __m256) -> __m256 {
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let neg_abs = _mm256_or_ps(x, _mm256_set1_ps(-0.0));
    // SAFETY: `avx2,fma` enabled by function attribute.
    let e = unsafe { exp_full_ps(neg_abs) };
    let u = _mm256_mul_ps(e, _mm256_add_ps(two, e));
    let den_neg = _mm256_add_ps(two, u);

    let num_pos = _mm256_fmadd_ps(two, e, one);
    let den_pos = _mm256_fmadd_ps(two, _mm256_mul_ps(e, e), num_pos);

    let is_neg = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
    let num = _mm256_blendv_ps(num_pos, u, is_neg);
    let den = _mm256_blendv_ps(den_pos, den_neg, is_neg);
    _mm256_mul_ps(x, _mm256_div_ps(num, den))
}

/// `2^k` for integer-valued `k`, built by biasing and shifting into the
/// exponent field (`MlasPowerOf2Float32x4`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn power_of_2_ps(k: __m256) -> __m256 {
    let e = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127));
    _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e))
}

/// `0.5·x·(1 + erf(x/√2))` over 8 lanes.
///
/// `x = -Inf` is pinned to `0` for the same reason as [`tanh_gelu_ps`]:
/// the natural evaluation is `0.5·(-Inf)·(1 - 1) = NaN`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn erf_gelu_ps(x: __m256) -> __m256 {
    unsafe {
        let e = erf_ps(_mm256_mul_ps(x, _mm256_set1_ps(super::FRAC_1_SQRT_2_F32)));
        let y = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_set1_ps(0.5), x),
            _mm256_add_ps(_mm256_set1_ps(1.0), e),
        );
        // Blending against zero is an `andnot` of the compare mask, which
        // is one uop where `vblendvps` is two on Zen. The mask is all-ones
        // or all-zeros, so the two are exactly equivalent here.
        let neg_inf = _mm256_cmp_ps(x, _mm256_set1_ps(f32::NEG_INFINITY), _CMP_EQ_OQ);
        _mm256_andnot_ps(neg_inf, y)
    }
}

/// 8-lane AVX2+FMA `sin` (`IS_COS = false`) or `cos` (`IS_COS = true`)
/// using 4-part Cody-Waite `pi/2` reduction on `|x| <= 8192` and exact
/// scalar repair for out-of-range or non-finite lanes.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn trig_slice<const IS_COS: bool>(input: &[f32], output: &mut [f32]) {
    use super::trig_c;
    assert_eq!(
        input.len(),
        output.len(),
        "AVX2 trig input/output lengths must match"
    );
    let len = input.len();
    if len == 0 {
        return;
    }
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff_u32 as i32));
    let sign_bit = _mm256_set1_ps(-0.0);
    let limit = _mm256_set1_ps(trig_c::RANGE_LIMIT);
    let inv_pio2 = _mm256_set1_ps(trig_c::FRAC_2_PI);
    let c1 = _mm256_set1_ps(trig_c::PIO2_1);
    let c2 = _mm256_set1_ps(trig_c::PIO2_2);
    let c3 = _mm256_set1_ps(trig_c::PIO2_3);
    let c4 = _mm256_set1_ps(trig_c::PIO2_4);
    let s1 = _mm256_set1_ps(trig_c::S1);
    let s2 = _mm256_set1_ps(trig_c::S2);
    let s3 = _mm256_set1_ps(trig_c::S3);
    let cp1 = _mm256_set1_ps(trig_c::C1);
    let cp2 = _mm256_set1_ps(trig_c::C2);
    let cp3 = _mm256_set1_ps(trig_c::C3);
    let neg_half = _mm256_set1_ps(-0.5);
    let one = _mm256_set1_ps(1.0);
    let one_i = _mm256_set1_epi32(1);
    let two_i = _mm256_set1_epi32(2);

    let mut i = 0usize;
    while i < len {
        let rem = len - i;
        let (x, live_mask) = if rem >= 8 {
            // SAFETY: `rem >= 8` proves 8 initialized elements at `input[i..]`.
            (unsafe { _mm256_loadu_ps(input.as_ptr().add(i)) }, 0xffu32)
        } else {
            let mut lanes = [0.0f32; 8];
            lanes[..rem].copy_from_slice(&input[i..]);
            // SAFETY: stack buffer has 8 initialized elements.
            (
                unsafe { _mm256_loadu_ps(lanes.as_ptr()) },
                (1u32 << rem) - 1,
            )
        };

        let abs_x = _mm256_and_ps(x, abs_mask);
        let in_range = _mm256_cmp_ps(abs_x, limit, _CMP_LE_OQ);
        let repair_mask = ((_mm256_movemask_ps(in_range) as u32) ^ 0xff) & live_mask;

        let safe_abs = _mm256_and_ps(in_range, abs_x);
        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(safe_abs, inv_pio2),
        );
        let q = _mm256_cvtps_epi32(k);
        let mut r = _mm256_fnmadd_ps(k, c1, safe_abs);
        r = _mm256_fnmadd_ps(k, c2, r);
        r = _mm256_fnmadd_ps(k, c3, r);
        r = _mm256_fnmadd_ps(k, c4, r);

        let r2 = _mm256_mul_ps(r, r);
        let s_poly = _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, s3, s2), s1);
        let sin_r = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), s_poly, r);

        let c_poly = _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, cp3, cp2), cp1);
        let cos_r = _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, c_poly, neg_half), one);

        let q_eff = if IS_COS {
            _mm256_add_epi32(q, one_i)
        } else {
            q
        };
        let use_cos = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(q_eff));
        let mag = _mm256_blendv_ps(sin_r, cos_r, use_cos);
        let neg_mask = _mm256_castsi256_ps(_mm256_slli_epi32::<30>(_mm256_and_si256(q_eff, two_i)));
        let y = if IS_COS {
            _mm256_xor_ps(mag, neg_mask)
        } else {
            let x_sign = _mm256_and_ps(x, sign_bit);
            _mm256_xor_ps(mag, _mm256_xor_ps(neg_mask, x_sign))
        };

        if rem >= 8 {
            // SAFETY: `rem >= 8` proves 8 writable elements at `output[i..]`.
            unsafe { _mm256_storeu_ps(output.as_mut_ptr().add(i), y) };
        } else {
            let mut lanes = [0.0f32; 8];
            // SAFETY: stack buffer has 8 elements; only live prefix is copied.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), y) };
            output[i..].copy_from_slice(&lanes[..rem]);
        }

        if repair_mask != 0 {
            let mut m = repair_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                let v = input[i + lane];
                output[i + lane] = if IS_COS { v.cos() } else { v.sin() };
                m &= m - 1;
            }
        }
        i += 8;
    }
}

/// Like [`map_ps`], but adds a `width`-element bias row to each `width`-element
/// slab of the input before applying `kernel`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn map_bias_ps(
    input: &[f32],
    bias: &[f32],
    width: usize,
    output: &mut [f32],
    kernel: impl Fn(__m256) -> __m256,
) {
    unsafe {
        let bptr = bias.as_ptr();
        // `chunks`, not `chunks_exact`: a tensor that is not a whole number
        // of rows must still get every element written. ONNX broadcasts the
        // bias as `bias[i % width]`, so a short final row consumes the
        // matching prefix of the bias — which is what the shorter row length
        // produces here.
        for (row_in, row_out) in input.chunks(width).zip(output.chunks_mut(width)) {
            let len = row_in.len();
            let body = len & !7;
            let rem = len - body;
            let src = row_in.as_ptr();
            let dst = row_out.as_mut_ptr();
            let mut i = 0;
            while i < body {
                let v = _mm256_add_ps(_mm256_loadu_ps(src.add(i)), _mm256_loadu_ps(bptr.add(i)));
                _mm256_storeu_ps(dst.add(i), kernel(v));
                i += 8;
            }
            if rem != 0 {
                let mask = tail_mask(rem);
                let v = _mm256_add_ps(
                    _mm256_maskload_ps(src.add(body), mask),
                    _mm256_maskload_ps(bptr.add(body), mask),
                );
                _mm256_maskstore_ps(dst.add(body), mask, kernel(v));
            }
        }
    }
}

/// Apply an 8-lane kernel across a slice. The `< 8` remainder is processed
/// through the *same* kernel via a masked load/store, so every element of
/// the output — tail included — is computed identically.
///
/// The `target_feature` is load-bearing, not decoration. LLVM will not
/// inline a callee that requires a feature its caller lacks — a *strict*
/// superset; equal feature sets inline fine, which is the whole point of
/// putting `avx2,fma` back here. Without it the `kernel` closures — which
/// are all `avx2,fma` — cannot be inlined into this loop. Today that is masked:
/// every caller is itself `avx2,fma`, so `map_ps` gets inlined *upwards*
/// into the caller first and the closure folds in afterwards. That is a
/// property of the current inlining decision, not a guarantee. Grow this
/// function past the inline threshold and the closure becomes a real call
/// per 8 elements, which for a kernel like `erf_ps` would also force all
/// of its constants to be re-materialised on every call.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn map_ps(input: &[f32], output: &mut [f32], kernel: impl Fn(__m256) -> __m256) {
    assert_eq!(
        input.len(),
        output.len(),
        "AVX2 activation input/output lengths must match"
    );
    unsafe {
        let n = input.len();
        let src = input.as_ptr();
        let dst = output.as_mut_ptr();
        let body = n & !7;
        let mut i = 0;
        while i < body {
            _mm256_storeu_ps(dst.add(i), kernel(_mm256_loadu_ps(src.add(i))));
            i += 8;
        }
        let rem = n - body;
        if rem != 0 {
            let mask = tail_mask(rem);
            let v = _mm256_maskload_ps(src.add(body), mask);
            _mm256_maskstore_ps(dst.add(body), mask, kernel(v));
        }
    }
}
