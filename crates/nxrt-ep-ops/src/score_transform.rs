//! Portable ONNX ML score transforms.

pub const PROBIT_SHADER: &str = include_str!("score_transform/probit.h");

/// Approximate the inverse standard-normal CDF using the ONNX ML inverse-erf
/// approximation. Preserve the mathematical endpoint and invalid-input values.
pub fn probit(probability: f64) -> f64 {
    if !(0.0..=1.0).contains(&probability) {
        return f64::NAN;
    }
    if probability == 0.0 {
        return f64::NEG_INFINITY;
    }
    if probability == 1.0 {
        return f64::INFINITY;
    }
    let z = 2.0 * probability - 1.0;
    let square = z * z;
    let logarithm = if square < 0.0001 {
        -square * (1.0 + 0.5 * square)
    } else if square < 0.25 {
        (1.0 - square).ln()
    } else {
        // Avoid rounding z to -1 in the lower tail.
        (4.0 * probability * (1.0 - probability)).ln()
    };
    const A: f64 = 0.147;
    let v = 2.0 / (std::f64::consts::PI * A) + 0.5 * logarithm;
    let offset = -logarithm / A;
    let root = (v * v + offset).sqrt();
    let square = if v >= 0.0 {
        offset / (root + v)
    } else {
        root - v
    };
    (2.0 * square).sqrt().copysign(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probit_handles_endpoints_and_remains_resolved_in_both_probability_tails() {
        assert_eq!(probit(-0.0), f64::NEG_INFINITY);
        assert_eq!(probit(1.0), f64::INFINITY);
        for value in [-0.01, 1.01, f64::NAN] {
            assert!(probit(value).is_nan(), "{value}");
        }
        assert_eq!(probit(0.5), 0.0);
        assert!(probit(0.5f64.next_down()) < 0.0);
        assert!(probit(0.5f64.next_up()) > 0.0);
        for (probability, reference, tolerance) in [
            (1e-20, -9.262_340_09, 0.02),
            (1e-6, -4.753_424_31, 0.006),
            (0.25, -0.674_489_75, 0.0001),
            (0.975, 1.959_963_98, 0.001),
        ] {
            let actual = probit(probability);
            assert!(
                (actual - reference).abs() <= tolerance,
                "{probability}: {actual}"
            );
        }
    }
}
