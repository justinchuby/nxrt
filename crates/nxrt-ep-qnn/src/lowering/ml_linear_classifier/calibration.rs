//! Binary SVM probability coupling expressed as bounded QNN tensor operations.

use nxrt_ep_ops::score_transform::{
    SVM_COUPLING_MIN_ITERATIONS, SVM_COUPLING_TOLERANCE, SVM_MIN_PAIR_PROBABILITY,
};
use nxrt_ir::svm_classifier::Calibration;

use super::{LoweredTensor, QnnParamSpec, ScoreOps, pairwise::wide_constant};
use crate::ffi::{QNN_DATATYPE_FLOAT_32 as F32, QNN_DATATYPE_FLOAT_64 as F64};

pub(super) fn binary(
    lower: &mut ScoreOps<'_>,
    margin: LoweredTensor,
    calibration: Calibration<'_>,
) -> LoweredTensor {
    let zero = constant(lower, "coupling_zero", 0.0);
    let half = constant(lower, "coupling_uniform", 0.5);
    let one = constant(lower, "coupling_one", 1.0);
    let two = constant(lower, "coupling_two", 2.0);
    let tolerance = constant(lower, "coupling_tolerance", SVM_COUPLING_TOLERANCE / 2.0);
    let probability = pair_probability(lower, margin, calibration, &zero);
    let invalid = lower.compare(
        "ElementWiseNotEqual",
        probability.clone(),
        probability.clone(),
    );
    let minimum = constant(lower, "coupling_minimum", SVM_MIN_PAIR_PROBABILITY);
    let maximum = constant(lower, "coupling_maximum", 1.0 - SVM_MIN_PAIR_PROBABILITY);
    let below = lower.compare("ElementWiseLess", probability.clone(), minimum.clone());
    let clipped = select(lower, below, &minimum, &probability);
    let above = lower.compare("ElementWiseGreater", clipped.clone(), maximum.clone());
    let clipped = select(lower, above, &maximum, &clipped);
    let r = select(lower, invalid.clone(), &half, &clipped);
    let reverse = op(lower, "ElementWiseSubtract", &one, &r);
    let q00 = op(lower, "ElementWiseMultiply", &reverse, &reverse);
    let q11 = op(lower, "ElementWiseMultiply", &r, &r);
    let negative_r = op(lower, "ElementWiseSubtract", &zero, &r);
    let q01 = op(lower, "ElementWiseMultiply", &negative_r, &reverse);

    let mut p0 = half.clone();
    let mut p1 = half;
    let mut active = one.clone();
    for _ in 0..SVM_COUPLING_MIN_ITERATIONS {
        let qp0 = dot2(lower, [&q00, &q01], [&p0, &p1]);
        let qp1 = dot2(lower, [&q01, &q11], [&p0, &p1]);
        let pqp = dot2(lower, [&p0, &p1], [&qp0, &qp1]);

        // Freeze a row once both residuals pass the reference's strict test.
        let converged0 = converged(lower, &qp0, &pqp, &tolerance);
        let converged1 = converged(lower, &qp1, &pqp, &tolerance);
        let both_done = select(lower, converged0, &zero, &active);
        active = select(lower, converged1, &both_done, &active);
        let update = lower.compare("ElementWiseGreater", active.clone(), zero.clone());

        let diff0 = delta(lower, &pqp, &qp0, &q00);
        let scale0 = op(lower, "ElementWiseAdd", &one, &diff0);
        let p0_adjusted = op(lower, "ElementWiseAdd", &p0, &diff0);
        let p0_adjusted = op(lower, "ElementWiseDivide", &p0_adjusted, &scale0);
        let p1_adjusted = op(lower, "ElementWiseDivide", &p1, &scale0);
        let qp1_adjusted = op(lower, "ElementWiseMultiply", &diff0, &q01);
        let qp1_adjusted = op(lower, "ElementWiseAdd", &qp1, &qp1_adjusted);
        let qp1_adjusted = op(lower, "ElementWiseDivide", &qp1_adjusted, &scale0);
        let term = op(lower, "ElementWiseMultiply", &diff0, &q00);
        let twice_qp0 = op(lower, "ElementWiseMultiply", &two, &qp0);
        let term = op(lower, "ElementWiseAdd", &term, &twice_qp0);
        let term = op(lower, "ElementWiseMultiply", &diff0, &term);
        let numerator = op(lower, "ElementWiseAdd", &pqp, &term);
        let denominator = op(lower, "ElementWiseMultiply", &scale0, &scale0);
        let pqp_adjusted = op(lower, "ElementWiseDivide", &numerator, &denominator);

        let diff1 = delta(lower, &pqp_adjusted, &qp1_adjusted, &q11);
        let scale1 = op(lower, "ElementWiseAdd", &one, &diff1);
        let next0 = op(lower, "ElementWiseDivide", &p0_adjusted, &scale1);
        let p1_adjusted = op(lower, "ElementWiseAdd", &p1_adjusted, &diff1);
        let next1 = op(lower, "ElementWiseDivide", &p1_adjusted, &scale1);
        p0 = select(lower, update.clone(), &next0, &p0);
        p1 = select(lower, update, &next1, &p1);
    }

    let nan = constant(lower, "coupling_nan", f32::NAN);
    let p0 = select(lower, invalid.clone(), &nan, &p0);
    let p1 = select(lower, invalid, &nan, &p1);
    lower.internal_op(
        "Concat",
        vec![p0, p1],
        F32,
        2,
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
    zero: &LoweredTensor,
) -> LoweredTensor {
    let a = constant(lower, "probability_slope", calibration.a[0]);
    let b = constant(lower, "probability_bias", calibration.b[0]);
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

fn dot2(
    lower: &mut ScoreOps<'_>,
    [a, b]: [&LoweredTensor; 2],
    [x, y]: [&LoweredTensor; 2],
) -> LoweredTensor {
    let left = op(lower, "ElementWiseMultiply", a, x);
    let right = op(lower, "ElementWiseMultiply", b, y);
    op(lower, "ElementWiseAdd", &left, &right)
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
