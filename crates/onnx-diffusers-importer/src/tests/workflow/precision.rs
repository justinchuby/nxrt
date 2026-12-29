//! Strict fixture comparisons. Diagnose the FP16 output grid only on failure.
use std::fmt::Arguments;

/// Keep numerical mismatches across all cases of one workflow. Shape,
/// execution and structural failures still stop the test immediately.
#[derive(Default)]
pub(super) struct References {
    vectors: usize,
    failures: Vec<String>,
}

impl References {
    #[track_caller]
    pub(super) fn compare(
        &mut self,
        actual: &[f32],
        reference: &[f32],
        atol: f32,
        case: Arguments<'_>,
    ) {
        self.check(actual, reference, |a, r| (a - r).abs() < atol, case);
    }

    #[track_caller]
    pub(super) fn check(
        &mut self,
        actual: &[f32],
        reference: &[f32],
        passes: impl Fn(f32, f32) -> bool,
        case: Arguments<'_>,
    ) {
        assert_eq!(actual.len(), reference.len(), "{case}: output length");
        assert!(!actual.is_empty(), "{case}: empty reference");
        self.vectors += 1;
        if let Some(i) = actual
            .iter()
            .zip(reference)
            .position(|(&a, &r)| !passes(a, r))
        {
            let mut report = diagnose(actual, reference, passes);
            report["case"] = case.to_string().into();
            report["vector"] = self.vectors.into();
            eprintln!("inventory precision: {report}");
            self.failures.push(format!(
                "{case} index {i}: {} vs {}",
                actual[i], reference[i]
            ));
        }
    }

    pub(super) fn finish(self) -> anyhow::Result<()> {
        anyhow::ensure!(self.vectors > 0, "no reference vectors compared");
        anyhow::ensure!(
            self.failures.is_empty(),
            "{} of {} reference vectors failed\n{}",
            self.failures.len(),
            self.vectors,
            self.failures.join("\n")
        );
        Ok(())
    }
}

fn diagnose(
    actual: &[f32],
    reference: &[f32],
    passes: impl Fn(f32, f32) -> bool,
) -> serde_json::Value {
    use nxrt_ep_cpu::dtype::{narrow_f16_slice_into, widen_f16_slice_into};

    let mut bits = vec![0; reference.len()];
    let mut rounded = vec![0.; reference.len()];
    narrow_f16_slice_into(reference, &mut bits);
    widen_f16_slice_into(&bits, &mut rounded);
    let mut floor_misses = 0;
    let mut reachable_misses = 0;
    let mut unreachable_misses = 0;
    let mut beyond_floor = 0;
    let mut nonfinite = 0;
    let mut failures = 0;
    let mut error = 0.;
    let mut floor = 0.;
    let mut worst = None;
    let mut maximum = 0.;
    for (i, ((&a, &r), h)) in actual.iter().zip(reference).zip(rounded).enumerate() {
        let missed = !passes(a, r);
        failures += usize::from(missed);
        if !r.is_finite() || !a.is_finite() {
            nonfinite += 1;
            continue;
        }
        // The nearest finite endpoint is still a valid candidate when
        // conversion rounds a finite reference to infinity. Ties have
        // the same absolute error, independent of the rounding direction.
        let h = h.clamp(-65504., 65504.);
        let diff = (f64::from(a) - f64::from(r)).abs();
        let best = (f64::from(h) - f64::from(r)).abs();
        let reachable = passes(h, r);
        floor_misses += usize::from(!reachable);
        reachable_misses += usize::from(missed && reachable);
        unreachable_misses += usize::from(missed && !reachable);
        beyond_floor += usize::from(diff > best);
        error += diff;
        floor += best;
        if worst.is_none() || diff > maximum {
            maximum = diff;
            worst = Some(i);
        }
    }
    let finite = actual.len() - nonfinite;
    serde_json::json!({
        "count": actual.len(), "failures": failures, "nonfinite": nonfinite,
        "fp16_floor_misses": floor_misses,
        "misses_within_fp16_reach": reachable_misses,
        "misses_outside_fp16_reach": unreachable_misses,
        "beyond_fp16_floor": beyond_floor,
        "mae": (finite > 0).then(|| error / finite as f64),
        "fp16_floor_mae": (finite > 0).then(|| floor / finite as f64),
        "max_error": (finite > 0).then_some(maximum),
        "worst_index": worst,
    })
}

#[test]
fn distinguish_rounding_ties_and_excess_error() {
    let r = diagnose(
        &[2050., 2048., 0., 65504., f32::NAN],
        &[2049., 2050., 0., 70000., 1.],
        |a, r| (a - r).abs() < 1.,
    );
    assert_eq!(r["failures"], 4);
    assert_eq!(r["nonfinite"], 1);
    assert_eq!(r["fp16_floor_misses"], 2);
    assert_eq!(r["beyond_fp16_floor"], 1);
    assert_eq!(r["misses_within_fp16_reach"], 1);
    assert_eq!(r["misses_outside_fp16_reach"], 2);
    assert_eq!(r["worst_index"], 3);
    assert_eq!(r["fp16_floor_mae"], 4497. / 4.);
    assert_eq!(r["mae"], 4499. / 4.);
    let r = diagnose(&[f32::INFINITY], &[0.], |a, r| (a - r).abs() < 1.);
    assert!(r["mae"].is_null());
    // A later FP32 workflow operation can return an off-grid value.
    let r = diagnose(&[2049.], &[2049.], |a, r| (a - r).abs() < 1.);
    assert_eq!(r["fp16_floor_misses"], 1);
    assert_eq!(r["misses_outside_fp16_reach"], 0);
}

#[test]
fn later_cases_cannot_hide_a_strict_failure() {
    let mut comparisons = References::default();
    comparisons.compare(&[2048.], &[2049.], 1., format_args!("tie"));
    comparisons.compare(&[1.], &[1.], 1e-5, format_args!("pass"));
    comparisons.compare(&[0.], &[1.], 1e-5, format_args!("last"));
    let message = comparisons.finish().unwrap_err().to_string();
    assert!(message.contains("2 of 3"));
    assert!(message.contains("tie index 0"));
    assert!(message.contains("last index 0"));
    assert!(References::default().finish().is_err());
}

#[test]
#[should_panic(expected = "output length")]
fn missing_tail_is_not_silently_zipped() {
    References::default().compare(&[1.], &[1., 2.], 1e-5, format_args!("tail"));
}
