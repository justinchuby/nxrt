//! SVM probability coupling expressed as bounded QNN tensor operations.

use nxrt_ep_ops::score_transform::{
    SVM_COUPLING_MIN_ITERATIONS, SVM_COUPLING_TOLERANCE, SVM_MIN_PAIR_PROBABILITY,
};
use nxrt_ir::svm_classifier::Calibration;

use super::{LoweredTensor, QnnParamSpec, ScoreOps, pairwise::wide_constant};
use crate::ffi::{QNN_DATATYPE_FLOAT_32 as F32, QNN_DATATYPE_FLOAT_64 as F64};

pub(super) fn validate(classes: usize, batch: u32) -> Result<(), String> {
    // Qp and the sequential updates are quadratic in the class count. Bound
    // both compiled graph size and per-invocation work before unrolling.
    const MAX_CALIBRATION_OPS: usize = 16_384;
    const MAX_BATCHED_OPS: usize = 2_097_152;
    const MAX_ROWS: u32 = 256;
    let ops = SVM_COUPLING_MIN_ITERATIONS.max(classes) * classes * (5 * classes + 16);
    if ops > MAX_CALIBRATION_OPS {
        return Err(format!(
            "{classes}-class QNN probability coupling exceeds the unrolled graph budget; reduce the class count or use a provider with a native coupling kernel"
        ));
    }
    if batch > MAX_ROWS || ops.saturating_mul(batch as usize) > MAX_BATCHED_OPS {
        return Err(format!(
            "probability coupling for {batch} rows and {classes} classes exceeds the QNN work budget; reduce batch size"
        ));
    }
    Ok(())
}

pub(super) fn couple(
    lower: &mut ScoreOps<'_>,
    margins: &[LoweredTensor],
    classes: usize,
    calibration: Calibration<'_>,
) -> LoweredTensor {
    let zero = constant(lower, "coupling_zero", 0.0);
    let half = constant(lower, "coupling_uniform", 0.5);
    let one = constant(lower, "coupling_one", 1.0);
    let two = constant(lower, "coupling_two", 2.0);
    let tolerance = constant(
        lower,
        "coupling_tolerance",
        SVM_COUPLING_TOLERANCE / classes as f32,
    );
    let minimum = constant(lower, "coupling_minimum", SVM_MIN_PAIR_PROBABILITY);
    let maximum = constant(lower, "coupling_maximum", 1.0 - SVM_MIN_PAIR_PROBABILITY);
    let mut invalid = zero.clone();
    let mut q = vec![vec![zero.clone(); classes]; classes];
    let mut pair = 0;
    for i in 0..classes {
        for j in i + 1..classes {
            let probability =
                pair_probability(lower, margins[pair].clone(), calibration, pair, &zero);
            let is_nan = lower.compare(
                "ElementWiseNotEqual",
                probability.clone(),
                probability.clone(),
            );
            invalid = select(lower, is_nan.clone(), &one, &invalid);
            let below = lower.compare("ElementWiseLess", probability.clone(), minimum.clone());
            let clipped = select(lower, below, &minimum, &probability);
            let above = lower.compare("ElementWiseGreater", clipped.clone(), maximum.clone());
            let clipped = select(lower, above, &maximum, &clipped);
            let r = select(lower, is_nan, &half, &clipped);
            let reverse = op(lower, "ElementWiseSubtract", &one, &r);
            let reverse_square = op(lower, "ElementWiseMultiply", &reverse, &reverse);
            let square = op(lower, "ElementWiseMultiply", &r, &r);
            q[i][i] = op(lower, "ElementWiseAdd", &q[i][i], &reverse_square);
            q[j][j] = op(lower, "ElementWiseAdd", &q[j][j], &square);
            let negative_r = op(lower, "ElementWiseSubtract", &zero, &r);
            let cross = op(lower, "ElementWiseMultiply", &negative_r, &reverse);
            q[i][j] = cross.clone();
            q[j][i] = cross;
            pair += 1;
        }
    }

    let uniform = constant(lower, "coupling_seed", 1.0 / classes as f32);
    let mut p = vec![uniform; classes];
    let mut active = one.clone();
    for _ in 0..SVM_COUPLING_MIN_ITERATIONS.max(classes) {
        let mut qp: Vec<_> = q.iter().map(|row| dot(lower, row, &p)).collect();
        let mut pqp = dot(lower, &p, &qp);

        // Freeze a row once every residual passes the reference's strict test.
        let mut next_active = zero.clone();
        for qi in &qp {
            let done = converged(lower, qi, &pqp, &tolerance);
            next_active = select(lower, done, &next_active, &active);
        }
        active = next_active;
        let update = lower.compare("ElementWiseGreater", active.clone(), zero.clone());

        let mut next = p.clone();
        for (i, row) in q.iter().enumerate() {
            let diff = delta(lower, &pqp, &qp[i], &row[i]);
            let scale = op(lower, "ElementWiseAdd", &one, &diff);
            next[i] = op(lower, "ElementWiseAdd", &next[i], &diff);
            // Qp is recomputed at the start of the next round. Only the
            // coordinates still to be visited in this round need updating.
            if i + 1 < classes {
                let term = op(lower, "ElementWiseMultiply", &diff, &row[i]);
                let twice_qi = op(lower, "ElementWiseMultiply", &two, &qp[i]);
                let term = op(lower, "ElementWiseAdd", &term, &twice_qi);
                let term = op(lower, "ElementWiseMultiply", &diff, &term);
                let numerator = op(lower, "ElementWiseAdd", &pqp, &term);
                let denominator = op(lower, "ElementWiseMultiply", &scale, &scale);
                pqp = op(lower, "ElementWiseDivide", &numerator, &denominator);
                for (j, qj) in qp.iter_mut().enumerate().skip(i + 1) {
                    let term = op(lower, "ElementWiseMultiply", &diff, &row[j]);
                    let numerator = op(lower, "ElementWiseAdd", qj, &term);
                    *qj = op(lower, "ElementWiseDivide", &numerator, &scale);
                }
            }
            for value in &mut next {
                *value = op(lower, "ElementWiseDivide", value, &scale);
            }
        }
        for (value, next_value) in p.iter_mut().zip(next) {
            *value = select(lower, update.clone(), &next_value, value);
        }
    }

    let nan = constant(lower, "coupling_nan", f32::NAN);
    let invalid = lower.compare("ElementWiseGreater", invalid, zero);
    let probabilities = p
        .iter()
        .map(|value| select(lower, invalid.clone(), &nan, value))
        .collect();
    lower.internal_op(
        "Concat",
        probabilities,
        F32,
        classes as u32,
        vec![QnnParamSpec::ScalarU32 {
            name: "axis",
            value: 1,
        }],
    )
}

fn pair_probability(
    lower: &mut ScoreOps<'_>,
    margin: LoweredTensor,
    calibration: Calibration<'_>,
    pair: usize,
    zero: &LoweredTensor,
) -> LoweredTensor {
    let a = constant(
        lower,
        &format!("probability_slope_{pair}"),
        calibration.a[pair],
    );
    let b = constant(
        lower,
        &format!("probability_bias_{pair}"),
        calibration.b[pair],
    );
    let equation = op(lower, "ElementWiseMultiply", &a, &margin);
    let equation = op(lower, "ElementWiseAdd", &equation, &b);
    let nonpositive = lower.compare("ElementWiseLessEqual", equation.clone(), zero.clone());
    let argument = lower.internal_op("Cast", vec![equation], F64, 1, Vec::new());
    let magnitude = lower.internal_op("ElementWiseAbs", vec![argument], F64, 1, Vec::new());
    let one = wide_constant(lower, "probability_wide_one", 1.0);
    let minus_one = wide_constant(lower, "probability_wide_minus_one", -1.0);
    let neg = lower.internal_op(
        "ElementWiseMultiply",
        vec![magnitude, minus_one],
        F64,
        1,
        Vec::new(),
    );
    let exp = lower.internal_op("ElementWiseExp", vec![neg], F64, 1, Vec::new());
    let denominator = lower.internal_op(
        "ElementWiseAdd",
        vec![one.clone(), exp.clone()],
        F64,
        1,
        Vec::new(),
    );
    let direct = lower.internal_op(
        "ElementWiseDivide",
        vec![one, denominator.clone()],
        F64,
        1,
        Vec::new(),
    );
    let scaled = lower.internal_op(
        "ElementWiseDivide",
        vec![exp, denominator],
        F64,
        1,
        Vec::new(),
    );
    let direct = lower.internal_op("Cast", vec![direct], F32, 1, Vec::new());
    let scaled = lower.internal_op("Cast", vec![scaled], F32, 1, Vec::new());
    select(lower, nonpositive, &direct, &scaled)
}

fn converged(
    lower: &mut ScoreOps<'_>,
    qp: &LoweredTensor,
    pqp: &LoweredTensor,
    tolerance: &LoweredTensor,
) -> LoweredTensor {
    let residual = op(lower, "ElementWiseSubtract", qp, pqp);
    let absolute = lower.internal_op("ElementWiseAbs", vec![residual], F32, 1, Vec::new());
    lower.compare("ElementWiseLess", absolute, tolerance.clone())
}

fn delta(
    lower: &mut ScoreOps<'_>,
    pqp: &LoweredTensor,
    qp: &LoweredTensor,
    diagonal: &LoweredTensor,
) -> LoweredTensor {
    let numerator = op(lower, "ElementWiseSubtract", pqp, qp);
    op(lower, "ElementWiseDivide", &numerator, diagonal)
}

fn dot(lower: &mut ScoreOps<'_>, lhs: &[LoweredTensor], rhs: &[LoweredTensor]) -> LoweredTensor {
    let mut terms = lhs.iter().zip(rhs);
    let (a, b) = terms.next().expect("nonempty class geometry");
    let first = op(lower, "ElementWiseMultiply", a, b);
    terms.fold(first, |sum, (a, b)| {
        let term = op(lower, "ElementWiseMultiply", a, b);
        op(lower, "ElementWiseAdd", &sum, &term)
    })
}

fn op(
    lower: &mut ScoreOps<'_>,
    kind: &'static str,
    lhs: &LoweredTensor,
    rhs: &LoweredTensor,
) -> LoweredTensor {
    lower.internal_op(kind, vec![lhs.clone(), rhs.clone()], F32, 1, Vec::new())
}

fn select(
    lower: &mut ScoreOps<'_>,
    mask: LoweredTensor,
    yes: &LoweredTensor,
    no: &LoweredTensor,
) -> LoweredTensor {
    lower.internal_op(
        "ElementWiseSelect",
        vec![mask, yes.clone(), no.clone()],
        F32,
        1,
        Vec::new(),
    )
}

fn constant(lower: &ScoreOps<'_>, name: &str, value: f32) -> LoweredTensor {
    lower.constant(name.into(), 1, [f64::from(value)])
}
