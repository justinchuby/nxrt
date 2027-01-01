use super::*;
use std::arch::x86_64::*;

/// `tanh_ps` as it was written before the blends were removed.
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_ps_with_blend(x: __m256) -> __m256 {
    unsafe {
        let poly = avx2::tanh_ps(x);
        let above = _mm256_cmp_ps(x, _mm256_set1_ps(tanh_c::UPPER), _CMP_GT_OQ);
        let below = _mm256_cmp_ps(x, _mm256_set1_ps(tanh_c::LOWER), _CMP_LT_OQ);
        let r = _mm256_blendv_ps(poly, _mm256_set1_ps(1.0), above);
        _mm256_blendv_ps(r, _mm256_set1_ps(-1.0), below)
    }
}

/// `sigmoid_ps` as it was written before the blends were removed.
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_ps_with_blend(x: __m256) -> __m256 {
    unsafe {
        let poly = avx2::sigmoid_ps(x);
        let above = _mm256_cmp_ps(x, _mm256_set1_ps(logistic_c::UPPER), _CMP_GT_OQ);
        let below = _mm256_cmp_ps(x, _mm256_set1_ps(logistic_c::LOWER), _CMP_LT_OQ);
        let r = _mm256_blendv_ps(poly, _mm256_set1_ps(1.0), above);
        _mm256_blendv_ps(r, _mm256_set1_ps(0.0), below)
    }
}

/// Runs both forms over one vector of inputs and returns the two results.
#[target_feature(enable = "avx2,fma")]
unsafe fn pair(
    lean: unsafe fn(__m256) -> __m256,
    reference: unsafe fn(__m256) -> __m256,
    input: &[f32; 8],
) -> ([f32; 8], [f32; 8]) {
    unsafe {
        let v = _mm256_loadu_ps(input.as_ptr());
        let mut a = [0.0f32; 8];
        let mut b = [0.0f32; 8];
        _mm256_storeu_ps(a.as_mut_ptr(), lean(v));
        _mm256_storeu_ps(b.as_mut_ptr(), reference(v));
        (a, b)
    }
}

fn assert_same(
    lean: unsafe fn(__m256) -> __m256,
    reference: unsafe fn(__m256) -> __m256,
    input: &[f32; 8],
    what: &str,
) {
    let (a, b) = unsafe { pair(lean, reference, input) };
    for i in 0..8 {
        assert_eq!(
            a[i].to_bits(),
            b[i].to_bits(),
            "{what}({:e}): without blend {:e} ({:08x}), with blend {:e} ({:08x})",
            input[i],
            a[i],
            a[i].to_bits(),
            b[i],
            b[i].to_bits(),
        );
    }
}

/// Walks every `f32` in `[lo, hi]` by ULP, eight at a time, plus the
/// negation of each.
fn sweep(
    lean: unsafe fn(__m256) -> __m256,
    reference: unsafe fn(__m256) -> __m256,
    lo: f32,
    hi: f32,
    what: &str,
) -> u64 {
    let (mut bits, end) = (lo.to_bits(), hi.to_bits());
    let mut seen = 0u64;
    while bits <= end {
        let mut pos = [0.0f32; 8];
        let mut neg = [0.0f32; 8];
        for slot in 0..8 {
            let b = (bits + slot as u32).min(end);
            pos[slot] = f32::from_bits(b);
            neg[slot] = -pos[slot];
        }
        assert_same(lean, reference, &pos, what);
        assert_same(lean, reference, &neg, what);
        seen += 8;
        bits += 8;
    }
    seen
}

fn avx2() -> bool {
    crate::isa::avx2_fma()
}

#[test]
fn tanh_saturation_blend_is_redundant_near_the_boundary() {
    if !avx2() {
        return;
    }
    // Dense over the decade above the clamp, where an overshoot would show.
    let n = sweep(avx2::tanh_ps, tanh_ps_with_blend, 9.0, 128.0, "tanh");
    assert!(n > 32_000_000, "sweep covered only {n} values");
}

#[test]
fn sigmoid_saturation_blend_is_redundant_near_the_boundary() {
    if !avx2() {
        return;
    }
    let n = sweep(
        avx2::sigmoid_ps,
        sigmoid_ps_with_blend,
        18.0,
        256.0,
        "sigmoid",
    );
    assert!(n > 20_000_000, "sweep covered only {n} values");
}

#[test]
fn saturation_blend_is_redundant_for_special_values() {
    if !avx2() {
        return;
    }
    let specials = [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        // A signalling NaN and a non-canonical quiet payload: `blendv`
        // looked at the sign bit and `andnot` looks at every bit, so the
        // substitution is only safe if these pass through untouched too.
        f32::from_bits(0x7F80_0001),
        f32::from_bits(0xFFC0_DEAD),
        f32::MAX,
        f32::MIN,
    ];
    assert_same(avx2::tanh_ps, tanh_ps_with_blend, &specials, "tanh");
    assert_same(
        avx2::sigmoid_ps,
        sigmoid_ps_with_blend,
        &specials,
        "sigmoid",
    );

    // Exactly at, and one ULP either side of, both clamp boundaries.
    for &edge in &[tanh_c::LOWER, tanh_c::UPPER] {
        let e = edge.to_bits();
        let around = [
            f32::from_bits(e - 2),
            f32::from_bits(e - 1),
            edge,
            f32::from_bits(e + 1),
            f32::from_bits(e + 2),
            edge,
            edge,
            edge,
        ];
        assert_same(avx2::tanh_ps, tanh_ps_with_blend, &around, "tanh");
    }
    for &edge in &[logistic_c::LOWER, logistic_c::UPPER] {
        let e = edge.to_bits();
        let around = [
            f32::from_bits(e - 2),
            f32::from_bits(e - 1),
            edge,
            f32::from_bits(e + 1),
            f32::from_bits(e + 2),
            edge,
            edge,
            edge,
        ];
        assert_same(avx2::sigmoid_ps, sigmoid_ps_with_blend, &around, "sigmoid");
    }
}

/// The complete proof: every finite `f32` past the clamp, both signs.
/// 1 047 527 424 values for `tanh` and 1 039 138 816 for `sigmoid`, which
/// is minutes in an unoptimised test build, so it is not run by default.
#[test]
#[ignore = "exhaustive; run with --ignored"]
fn saturation_blend_is_redundant_exhaustively() {
    if !avx2() {
        return;
    }
    sweep(avx2::tanh_ps, tanh_ps_with_blend, 9.0, f32::MAX, "tanh");
    sweep(
        avx2::sigmoid_ps,
        sigmoid_ps_with_blend,
        18.0,
        f32::MAX,
        "sigmoid",
    );
}
