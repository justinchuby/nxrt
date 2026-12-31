//! Reversible activation packing for FP32 projections on Arm SDOT.
//! Explicit Q8 arithmetic has its own quantizers and never uses this path.

/// Encode 32-value groups as scale * (256 * hi + lo). A power-of-two
/// scale keeps the reconstruction exact. Reject the entire row if even
/// one element would need rounding. Callers discard partial writes on
/// rejection and pass the original FP32 slice to the floating-point dot.
pub(super) fn pack(x: &[f32], scales: &mut [f32], high: &mut [i8], low: &mut [i8]) -> bool {
    if scales.len().checked_mul(32) != Some(x.len())
        || high.len() != x.len()
        || low.len() != x.len()
    {
        return false;
    }
    for (((src, hi), lo), scale) in x
        .chunks_exact(32)
        .zip(high.chunks_exact_mut(32))
        .zip(low.chunks_exact_mut(32))
        .zip(scales)
    {
        let peak = src.iter().map(|v| v.abs().to_bits()).max().unwrap();
        if peak == 0 {
            if src.iter().any(|v| v.is_sign_negative()) {
                return false;
            }
            *scale = 0.;
            hi.fill(0);
            lo.fill(0);
            continue;
        }
        // Put the largest magnitude in [8192, 16384). Both signed
        // digits then fit and the inverse scale is a normal FP32 value.
        let exponent = peak >> 23;
        if !(14..255).contains(&exponent) {
            return false;
        }
        *scale = f32::from_bits((exponent - 13) << 23);
        let inverse = f32::from_bits((254 - (exponent - 13)) << 23);
        for ((&value, h), l) in src.iter().zip(hi).zip(lo) {
            let code = (value * inverse) as i32;
            if (code as f32 * *scale).to_bits() != value.to_bits() {
                return false;
            }
            let upper = (code + 128) >> 8;
            *h = upper as i8;
            *l = (code - upper * 256) as i8;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_digits_preserve_the_row_or_decline_the_entire_projection() {
        let mut x = [0.; 64];
        for (v, code) in x.iter_mut().zip([-16383, -129, -128, 127, 128, 16383]) {
            *v = code as f32 / 128.;
        }
        let (mut scales, mut high, mut low) = ([1.; 2], [1; 64], [1; 64]);
        assert!(pack(&x, &mut scales, &mut high, &mut low));
        for i in 0..64 {
            let code = 256 * i32::from(high[i]) + i32::from(low[i]);
            assert_eq!(code as f32 * scales[i / 32], x[i]);
        }
        x[32] = 1.;
        for v in [f32::from_bits(1), 1. / 3., f32::INFINITY, f32::NAN] {
            x[63] = v;
            assert!(!pack(&x, &mut scales, &mut high, &mut low));
        }
        assert!(!pack(&x[..31], &mut scales, &mut high, &mut low));
    }
}
