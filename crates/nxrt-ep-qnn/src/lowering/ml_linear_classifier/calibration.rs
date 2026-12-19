//! SVM probability coupling expressed as bounded QNN tensor operations.

use nxrt_ep_ops::score_transform::{
    SVM_COUPLING_MIN_ITERATIONS, SVM_COUPLING_TOLERANCE, SVM_MIN_PAIR_PROBABILITY,
};
use nxrt_ir::svm_classifier::Calibration;

use super::{
    LoweredTensor, QnnParamSpec, ScoreOps, gather_axis, index_constant, pairwise::wide_constant,
};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_32 as F32, QNN_DATATYPE_FLOAT_64 as F64,
    QNN_DATATYPE_INT_32,
};
use crate::shared_context::QuantEncoding;

pub(super) fn validate(classes: usize, batch: u32) -> Result<(), String> {
    // Vector stages grow linearly in graph size per round even though their
    // per-row arithmetic is quadratic in the number of classes.
    const MAX_CALIBRATION_OPS: usize = 16_384;
    const MAX_BATCHED_WORK: usize = 3_145_728;
    const MAX_ROWS: u32 = 256;
    let rounds = SVM_COUPLING_MIN_ITERATIONS.max(classes);
    let pairs = classes * (classes - 1) / 2;
    let ops = rounds * (24 * classes + 8) + 32 * pairs;
    if ops > MAX_CALIBRATION_OPS {
        return Err(format!(
            "{classes}-class QNN probability coupling exceeds the unrolled graph budget; reduce the class count or use a provider with a native coupling kernel"
        ));
    }
    let work_per_row = rounds * classes * (8 * classes + 20);
    if batch > MAX_ROWS || work_per_row.saturating_mul(batch as usize) > MAX_BATCHED_WORK {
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

    let width = classes as u32;
    let diagonal: Vec<_> = q
        .iter()
        .enumerate()
        .map(|(i, row)| row[i].clone())
        .collect();
    let q: Vec<_> = q
        .into_iter()
        .map(|row| {
            lower.internal_op(
                "Concat",
                row,
                F32,
                width,
                vec![QnnParamSpec::ScalarU32 {
                    name: "axis",
                    value: 1,
                }],
            )
        })
        .collect();
    let mask_columns = LoweredTensor::StaticConstant {
        name: lower.name("coupling_class_columns"),
        data_type: QNN_DATATYPE_INT_32,
        dims: vec![1, width],
        quant: QuantEncoding::None,
        bytes: (0..classes as i32).flat_map(i32::to_le_bytes).collect(),
    };
    let masks: Vec<_> = (0..classes as i32)
        .map(|i| {
            let mask = lower.internal_shaped(QNN_DATATYPE_BOOL_8, vec![1, width]);
            let index = index_constant(lower, i, vec![1, 1]);
            lower.emit(
                "ElementWiseEqual",
                vec![mask_columns.clone(), index],
                mask.clone(),
                Vec::new(),
            );
            mask
        })
        .collect();
    let invalid = lower.compare("ElementWiseGreater", invalid, zero.clone());
    let uniform = f64::from(1.0f32 / classes as f32);
    let uniform = lower.constant("coupling_seed".into(), width, vec![uniform; classes]);
    // Bind the uniform initial vector to each batch row using an existing mask.
    let mut p = select(lower, invalid.clone(), &uniform, &uniform);
    let mut active = one.clone();
    for _ in 0..SVM_COUPLING_MIN_ITERATIONS.max(classes) {
        // Q is symmetric. Each term updates all Qp columns in parallel, in
        // the same left-to-right order as each scalar reference dot product.
        let mut qp = q
            .iter()
            .enumerate()
            .map(|(i, row)| (i as i32, row))
            .fold(None, |sum, (i, row)| {
                let pi = column(lower, &p, i);
                let term = op(lower, "ElementWiseMultiply", row, &pi);
                Some(match sum {
                    Some(sum) => op(lower, "ElementWiseAdd", &sum, &term),
                    None => term,
                })
            })
            .expect("nonempty class geometry");
        let products = op(lower, "ElementWiseMultiply", &p, &qp);
        let mut pqp = column(lower, &products, 0);
        for i in 1..classes as i32 {
            let term = column(lower, &products, i);
            pqp = op(lower, "ElementWiseAdd", &pqp, &term);
        }

        // Freeze a row once every residual passes the reference's strict test.
        let residual = op(lower, "ElementWiseSubtract", &qp, &pqp);
        let absolute = lower.internal_op("ElementWiseAbs", vec![residual], F32, width, Vec::new());
        let within_tolerance = lower.internal_op(
            "ElementWiseLess",
            vec![absolute, tolerance.clone()],
            QNN_DATATYPE_BOOL_8,
            width,
            Vec::new(),
        );
        let unfinished = select(lower, within_tolerance, &zero, &one);
        let unfinished = lower.internal_op(
            "ReduceMax",
            vec![unfinished],
            F32,
            1,
            crate::lowering::ml_scores::reduce_axis(1),
        );
        active = op(lower, "ElementWiseMultiply", &active, &unfinished);
        let update = lower.compare("ElementWiseGreater", active.clone(), zero.clone());

        let mut next = p.clone();
        for (i, ((row, diagonal), mask)) in q.iter().zip(&diagonal).zip(&masks).enumerate() {
            let qi = column(lower, &qp, i as i32);
            let numerator = op(lower, "ElementWiseSubtract", &pqp, &qi);
            let diff = op(lower, "ElementWiseDivide", &numerator, diagonal);
            let scale = op(lower, "ElementWiseAdd", &one, &diff);
            let adjusted = op(lower, "ElementWiseAdd", &next, &diff);
            let updated = select(lower, mask.clone(), &adjusted, &next);
            next = op(lower, "ElementWiseDivide", &updated, &scale);
            if i + 1 < classes {
                let term = op(lower, "ElementWiseMultiply", &diff, diagonal);
                let twice_qi = op(lower, "ElementWiseMultiply", &two, &qi);
                let term = op(lower, "ElementWiseAdd", &term, &twice_qi);
                let term = op(lower, "ElementWiseMultiply", &diff, &term);
                let numerator = op(lower, "ElementWiseAdd", &pqp, &term);
                let denominator = op(lower, "ElementWiseMultiply", &scale, &scale);
                pqp = op(lower, "ElementWiseDivide", &numerator, &denominator);
                let term = op(lower, "ElementWiseMultiply", &diff, row);
                let numerator = op(lower, "ElementWiseAdd", &qp, &term);
                qp = op(lower, "ElementWiseDivide", &numerator, &scale);
            }
        }
        p = select(lower, update, &next, &p);
    }

    let nan = constant(lower, "coupling_nan", f32::NAN);
    select(lower, invalid, &nan, &p)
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

fn column(lower: &mut ScoreOps<'_>, input: &LoweredTensor, i: i32) -> LoweredTensor {
    let index = index_constant(lower, i, vec![1]);
    lower.internal_op("Gather", vec![input.clone(), index], F32, 1, gather_axis(1))
}

fn op(
    lower: &mut ScoreOps<'_>,
    kind: &'static str,
    lhs: &LoweredTensor,
    rhs: &LoweredTensor,
) -> LoweredTensor {
    let columns = lhs.dims()[1].max(rhs.dims()[1]);
    lower.internal_op(
        kind,
        vec![lhs.clone(), rhs.clone()],
        F32,
        columns,
        Vec::new(),
    )
}

fn select(
    lower: &mut ScoreOps<'_>,
    mask: LoweredTensor,
    yes: &LoweredTensor,
    no: &LoweredTensor,
) -> LoweredTensor {
    let columns = mask.dims()[1].max(yes.dims()[1]).max(no.dims()[1]);
    lower.internal_op(
        "ElementWiseSelect",
        vec![mask, yes.clone(), no.clone()],
        F32,
        columns,
        Vec::new(),
    )
}

fn constant(lower: &ScoreOps<'_>, name: &str, value: f32) -> LoweredTensor {
    lower.constant(name.into(), 1, [f64::from(value)])
}
