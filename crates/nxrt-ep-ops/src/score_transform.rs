//! Portable ONNX ML score transforms.

#[cfg(test)]
mod probit_plan_tests;

pub const PROBIT_SHADER: &str = include_str!("score_transform/probit.h");
pub const SOFTMAX_ZERO_EPSILON: f64 = 1.0e-7;
pub const SVM_MIN_PAIR_PROBABILITY: f32 = 1.0e-7;
pub const SVM_COUPLING_TOLERANCE: f32 = 0.005;
pub const SVM_COUPLING_MIN_ITERATIONS: usize = 100;

/// Greatest FP16 value that is still in the masked interval.
pub fn softmax_zero_f16_cutoff() -> half::f16 {
    let rounded = half::f16::from_f64(SOFTMAX_ZERO_EPSILON);
    if rounded.to_f64() > SOFTMAX_ZERO_EPSILON {
        half::f16::from_bits(rounded.to_bits() - 1)
    } else {
        rounded
    }
}

pub(crate) fn softmax(scores: &mut [f64], zero_cutoff: Option<f64>) {
    let masked = |value: f64| zero_cutoff.is_some_and(|cutoff| value.abs() <= cutoff);
    let max = scores
        .iter()
        .copied()
        .filter(|&value| !masked(value))
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for score in scores.iter_mut() {
        *score = if masked(*score) {
            0.0
        } else {
            (*score - max).exp()
        };
        sum += *score;
    }
    for score in scores {
        *score /= sum;
    }
}

pub(crate) fn logistic(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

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
    fn masked_softmax_uses_only_active_scores_for_the_stabilizing_maximum() {
        let cutoff = Some(SOFTMAX_ZERO_EPSILON);
        let mut scores = [-1000.0, -1001.0, 0.0, SOFTMAX_ZERO_EPSILON];
        softmax(&mut scores, cutoff);
        assert!((scores[0] - 0.731_058_578_630_004_9).abs() < 1e-14);
        assert!((scores[0] + scores[1] - 1.0).abs() < 1e-14);
        assert_eq!(&scores[2..], &[0.0, 0.0]);

        for mut invalid in [[0.0, -0.0, SOFTMAX_ZERO_EPSILON], [1.0, 0.0, f64::NAN]] {
            softmax(&mut invalid, cutoff);
            assert!(invalid.into_iter().all(f64::is_nan));
        }
    }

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
