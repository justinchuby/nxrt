//! Ordered support-vector classification on QNN.

use nxrt_ep_ops::ml_linear::validate_svm_classifier_transform;
use nxrt_ir::{svm_classifier::Attributes, svm_regressor::KernelKind};

use super::super::ml_linear::{ordered_support_responses, wide_table};
use super::{
    Decision, LoweredTensor, QnnParamSpec, ScoreLayout, ScoreOps, binary_index, calibration,
    first_max, gather_axis, index_constant,
};
use crate::ffi::{QNN_DATATYPE_FLOAT_32 as F32, QNN_DATATYPE_FLOAT_64 as F64};

pub(super) fn validate(model: &Attributes<'_>, width: u32, batch: u32) -> Result<(), String> {
    validate_svm_classifier_transform(model).map_err(|error| error.to_string())?;
    if model.probability.is_some() {
        calibration::validate(model.classes(), batch)?;
    }
    if width as usize != model.features {
        return Err(format!(
            "bind rows with {} features to match the support vectors, got {width}",
            model.features
        ));
    }
    let terms = model.supports.saturating_mul(model.classes() - 1);
    // Each term expands into separately rounded graph operations.
    const MAX_UNROLLED_TERMS: usize = 512;
    if terms
        .saturating_add(model.rho.len())
        .saturating_add(model.features)
        > MAX_UNROLLED_TERMS
    {
        return Err(format!(
            "ordered QNN SVM voting expands beyond {MAX_UNROLLED_TERMS} terms; reduce feature, support, or class count, or use a provider with a native voting kernel"
        ));
    }
    let response_bytes = match model.kind {
        KernelKind::Linear => 4,
        _ => 8,
    };
    if batch
        .checked_mul(model.supports as u32)
        .and_then(|n| n.checked_mul(response_bytes))
        .is_none()
    {
        return Err("reduce batch size or support count to fit QNN's response buffer".into());
    }
    Ok(())
}

pub(super) fn project(
    lower: &mut ScoreOps<'_>,
    x: LoweredTensor,
    model: &Attributes<'_>,
    batch: u32,
) -> (LoweredTensor, LoweredTensor, ScoreLayout) {
    let responses = ordered_support_responses(
        lower,
        x,
        model.support_vectors,
        model.supports as u32,
        model.kind,
        model.parameters,
    );
    let responses: Vec<_> = (0..model.supports)
        .map(|column| gather_column(lower, &responses, column))
        .collect();
    let zero = lower.constant("vote_zero".into(), 1, [0.0]);
    let one = lower.constant("vote_one".into(), 1, [1.0]);
    let wide_zero = wide_table(lower, "margin_zero", 1, [0.0]);
    let mut ranges = Vec::with_capacity(model.classes());
    let mut start = 0;
    for &count in model.vectors_per_class {
        let next = start + count as usize;
        ranges.push(start..next);
        start = next;
    }
    let empty_seed = (ranges.iter().filter(|range| range.is_empty()).count() > 1).then(|| {
        // Broadcast the zero seed to all batch rows for pairs with no responses.
        let rows = lower.compare("ElementWiseEqual", responses[0].clone(), zero.clone());
        let rows = lower.internal_op(
            "ElementWiseSelect",
            vec![rows, zero.clone(), zero.clone()],
            F32,
            1,
            Vec::new(),
        );
        lower.internal_op("Cast", vec![rows], F64, 1, Vec::new())
    });
    let mut margins = Vec::with_capacity(model.rho.len());
    let mut votes = vec![zero.clone(); model.classes()];
    for (first, left) in ranges.iter().enumerate() {
        for (second, right) in ranges.iter().enumerate().skip(first + 1) {
            let pair = margins.len();
            let mut margin = if left.is_empty() && right.is_empty() {
                empty_seed.as_ref().expect("two empty ranges").clone()
            } else {
                wide_zero.clone()
            };
            for (row, range) in [(second - 1, left), (first, right)] {
                for support in range.clone() {
                    let weight = model.coefficients[row * model.supports + support];
                    let weight = lower.constant(
                        format!("pair_{pair}_weight_{support}"),
                        1,
                        [f64::from(weight)],
                    );
                    let product = lower.internal_op(
                        "ElementWiseMultiply",
                        vec![responses[support].clone(), weight],
                        F32,
                        1,
                        Vec::new(),
                    );
                    let term = lower.internal_op("Cast", vec![product], F64, 1, Vec::new());
                    margin =
                        lower.internal_op("ElementWiseAdd", vec![margin, term], F64, 1, Vec::new());
                }
            }
            let rho = wide_table(
                lower,
                &format!("pair_{pair}_rho"),
                1,
                [f64::from(model.rho[pair])],
            );
            margin = lower.internal_op("ElementWiseAdd", vec![margin, rho], F64, 1, Vec::new());
            let first_wins = lower.compare("ElementWiseGreater", margin.clone(), wide_zero.clone());
            let score = lower.internal_op("Cast", vec![margin], F32, 1, Vec::new());
            if model.classes() == 2 && model.probability.is_none() {
                let index = binary_index(lower, first_wins, batch, true);
                return (index, score, ScoreLayout::Margin { svm: true });
            }
            margins.push(score);
            for (class, yes, no) in [(first, &one, &zero), (second, &zero, &one)] {
                let vote = lower.internal_op(
                    "ElementWiseSelect",
                    vec![first_wins.clone(), yes.clone(), no.clone()],
                    F32,
                    1,
                    Vec::new(),
                );
                votes[class] = lower.internal_op(
                    "ElementWiseAdd",
                    vec![votes[class].clone(), vote],
                    F32,
                    1,
                    Vec::new(),
                );
            }
        }
    }
    let votes = lower.internal_op("Concat", votes, F32, model.classes() as u32, concat_axis());
    let index = first_max(
        lower,
        votes,
        model.classes() as i32,
        batch,
        Decision::Ordered,
    );
    let scores = if let Some(parameters) = model.probability {
        calibration::couple(lower, &margins, model.classes(), parameters)
    } else {
        lower.internal_op(
            "Concat",
            margins,
            F32,
            model.score_count as u32,
            concat_axis(),
        )
    };
    (index, scores, ScoreLayout::Complete)
}

fn gather_column(lower: &mut ScoreOps<'_>, input: &LoweredTensor, column: usize) -> LoweredTensor {
    let index = index_constant(lower, column as i32, vec![1]);
    lower.internal_op("Gather", vec![input.clone(), index], F32, 1, gather_axis(1))
}

fn concat_axis() -> Vec<QnnParamSpec> {
    vec![QnnParamSpec::ScalarU32 {
        name: "axis",
        value: 1,
    }]
}
