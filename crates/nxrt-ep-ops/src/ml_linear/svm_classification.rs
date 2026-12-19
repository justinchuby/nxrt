use std::ops::Range;

use nxrt_ep_api::Result;
use nxrt_ir::{
    linear_regressor::Transform,
    svm_classifier::{Attributes, OP},
};

use super::{SupportKernel, dot, first_max, invalid, logistic, round, transform};
use crate::score_transform::{
    SVM_COUPLING_MIN_ITERATIONS, SVM_COUPLING_TOLERANCE, SVM_MIN_PAIR_PROBABILITY,
};

pub(super) struct SvmClassifier {
    basis: Basis,
}

enum Basis {
    Direct {
        bias: f32,
        weights_nonnegative: bool,
        has_probability_attributes: bool,
    },
    Pairwise(Pairwise),
}

struct Pairwise {
    kernel: SupportKernel,
    ranges: Vec<Range<usize>>,
    supports: usize,
    rho: Vec<f32>,
    calibration: Vec<[f32; 2]>,
}

#[derive(Default)]
pub(super) struct Scratch {
    responses: Vec<f32>,
    margins: Vec<f32>,
    votes: Vec<usize>,
    q: Vec<f32>,
    qp: Vec<f32>,
    probabilities: Vec<f32>,
}

fn scratch_vec<T: Clone + Default>(len: usize) -> Result<Vec<T>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(|error| {
        invalid(OP, format_args!(
            "cannot reserve workspace for {len} entries; reduce model classes or support vectors: {error}"
        ))
    })?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

impl SvmClassifier {
    pub(super) fn new(attrs: Attributes<'_>) -> Self {
        let basis = if attrs.supports == 0 {
            Basis::Direct {
                bias: attrs.rho[0],
                weights_nonnegative: attrs.coefficients.iter().all(|&weight| weight >= 0.0),
                has_probability_attributes: attrs.probability.is_some(),
            }
        } else {
            let mut start = 0;
            let ranges = attrs
                .vectors_per_class
                .iter()
                .map(|&count| {
                    let end = start + usize::try_from(count).expect("validated support count");
                    let range = start..end;
                    start = end;
                    range
                })
                .collect();
            Basis::Pairwise(Pairwise {
                kernel: SupportKernel {
                    vectors: attrs.support_vectors.to_vec(),
                    kind: attrs.kind,
                    parameters: attrs.parameters,
                },
                ranges,
                supports: attrs.supports,
                rho: attrs.rho.to_vec(),
                calibration: attrs.probability.map_or_else(Vec::new, |p| {
                    p.a.iter().zip(p.b).map(|(&a, &b)| [a, b]).collect()
                }),
            })
        };
        Self { basis }
    }

    pub(super) fn scratch(&self) -> Result<Scratch> {
        let Basis::Pairwise(model) = &self.basis else {
            return Ok(Scratch::default());
        };
        let classes = model.ranges.len();
        let (q, qp, probabilities) = if model.calibration.is_empty() {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let cells = classes.checked_mul(classes).ok_or_else(|| {
                invalid(
                    OP,
                    "probability workspace size overflows; reduce the number of classes",
                )
            })?;
            (
                scratch_vec(cells)?,
                scratch_vec(classes)?,
                scratch_vec(classes)?,
            )
        };
        Ok(Scratch {
            responses: scratch_vec(model.supports)?,
            margins: scratch_vec(model.rho.len())?,
            votes: scratch_vec(classes)?,
            q,
            qp,
            probabilities,
        })
    }

    pub(super) fn evaluate(
        &self,
        sample: &[f64],
        weights: &[f32],
        scores: &mut [f64],
        post: Transform,
        scratch: &mut Scratch,
    ) -> usize {
        match &self.basis {
            Basis::Direct {
                bias,
                weights_nonnegative,
                has_probability_attributes,
            } => {
                let features = sample.len();
                for (i, score) in scores.iter_mut().enumerate() {
                    let row = &weights[i * features..(i + 1) * features];
                    *score = round::<false>(dot::<false>(sample, row) + f64::from(*bias));
                }
                let best = first_max(scores);
                // Legacy probability attributes suppress the binary threshold even for direct scores.
                let force_second = scores.len() == 2
                    && !has_probability_attributes
                    && if *weights_nonnegative {
                        scores[best] >= 0.5
                    } else {
                        scores[best] > 0.0
                    };
                let class = if force_second { 1 } else { best };
                transform(scores, post, false);
                class
            }
            Basis::Pairwise(model) => model.evaluate(sample, weights, scores, post, scratch),
        }
    }
}

impl Pairwise {
    fn evaluate(
        &self,
        sample: &[f64],
        weights: &[f32],
        scores: &mut [f64],
        post: Transform,
        scratch: &mut Scratch,
    ) -> usize {
        for (index, response) in scratch.responses.iter_mut().enumerate() {
            *response = self.kernel.response::<false>(sample, index) as f32;
        }
        scratch.votes.fill(0);
        let mut pair = 0;
        for (i, left) in self.ranges.iter().enumerate() {
            for (j, right) in self.ranges.iter().enumerate().skip(i + 1) {
                let accumulate = |sum, row: usize, range: &Range<usize>| {
                    range.clone().fold(sum, |sum, k| {
                        sum + f64::from(weights[row * self.supports + k] * scratch.responses[k])
                    })
                };
                // A pair uses row j-1 for class i's supports and row i for class j's.
                let margin =
                    accumulate(accumulate(0.0, j - 1, left), i, right) + f64::from(self.rho[pair]);
                scratch.margins[pair] = margin as f32;
                scratch.votes[if margin > 0.0 { i } else { j }] += 1;
                pair += 1;
            }
        }
        let class = (1..self.ranges.len()).fold(0, |best, i| {
            if scratch.votes[i] > scratch.votes[best] {
                i
            } else {
                best
            }
        });
        if !self.calibration.is_empty() {
            self.calibrate(scores, scratch);
            transform(scores, post, false);
        } else if let [margin] = scratch.margins[..] {
            let margin = f64::from(margin);
            // Legacy one-margin scores are expanded by the transform, not transformed again.
            let values = match post {
                Transform::None => [-margin, margin],
                Transform::Logistic => [logistic(-margin), logistic(margin)],
                Transform::Softmax | Transform::SoftmaxZero => {
                    [round::<false>(1.0 - margin), margin]
                }
                Transform::Probit => {
                    unreachable!("uncalibrated one-margin PROBIT is rejected at admission")
                }
            };
            scores.copy_from_slice(&values);
        } else {
            for (score, &margin) in scores.iter_mut().zip(&scratch.margins) {
                *score = f64::from(margin);
            }
            transform(scores, post, false);
        }
        class
    }

    fn calibrate(&self, scores: &mut [f64], scratch: &mut Scratch) {
        let classes = self.ranges.len();
        let (q, qp, p) = (&mut scratch.q, &mut scratch.qp, &mut scratch.probabilities);
        q.fill(0.0);
        let mut pair = 0;
        for i in 0..classes {
            for j in i + 1..classes {
                let [a, b] = self.calibration[pair];
                let r = (logistic(-f64::from(a * scratch.margins[pair] + b)) as f32)
                    .clamp(SVM_MIN_PAIR_PROBABILITY, 1.0 - SVM_MIN_PAIR_PROBABILITY);
                if r.is_nan() {
                    scores.fill(f64::NAN);
                    return;
                }
                let reverse = 1.0 - r;
                q[i * classes + i] += reverse * reverse;
                q[j * classes + j] += r * r;
                q[i * classes + j] = -r * reverse;
                q[j * classes + i] = -r * reverse;
                pair += 1;
            }
        }
        // Pairwise coupling: iterate on the simplex as in the legacy SVM ABI.
        p.fill(1.0 / classes as f32);
        let tolerance = SVM_COUPLING_TOLERANCE / classes as f32;
        for _ in 0..SVM_COUPLING_MIN_ITERATIONS.max(classes) {
            for (qi, row) in qp.iter_mut().zip(q.chunks_exact(classes)) {
                *qi = row.iter().zip(p.iter()).map(|(&qij, &pj)| qij * pj).sum();
            }
            let mut pqp: f32 = p.iter().zip(qp.iter()).map(|(&pi, &qi)| pi * qi).sum();
            if qp.iter().all(|&qi| (qi - pqp).abs() < tolerance) {
                break;
            }
            for i in 0..classes {
                let diagonal = q[i * classes + i];
                let diff = (pqp - qp[i]) / diagonal;
                let scale = 1.0 + diff;
                p[i] += diff;
                pqp = (pqp + diff * (diff * diagonal + 2.0 * qp[i])) / (scale * scale);
                for j in 0..classes {
                    qp[j] = (qp[j] + diff * q[i * classes + j]) / scale;
                    p[j] /= scale;
                }
            }
        }
        for (score, &probability) in scores.iter_mut().zip(p.iter()) {
            *score = f64::from(probability);
        }
    }
}
