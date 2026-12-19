//! Ordered support-vector classification on QNN.

use nxrt_ep_ops::ml_linear::validate_svm_classifier_transform;
use nxrt_ir::{svm_classifier::Attributes, svm_regressor::KernelKind};

use super::{
    Decision, LoweredTensor, QnnParamSpec, ScoreLayout, ScoreOps, binary_index, calibration,
    first_max, gather_axis, index_constant,
};
use crate::ffi::{QNN_DATATYPE_FLOAT_32 as F32, QNN_DATATYPE_FLOAT_64 as F64};
use crate::shared_context::QuantEncoding;

pub(super) fn validate(model: &Attributes<'_>, width: u32, batch: u32) -> Result<(), String> {
    validate_svm_classifier_transform(model).map_err(|error| error.to_string())?;
    if model.probability.is_some() {
        if model.classes() != 2 {
            return Err("QNN probability calibration supports two classes; select another provider for multiclass coupling".into());
        }
        const MAX_CALIBRATED_ROWS: u32 = 256;
        if batch > MAX_CALIBRATED_ROWS {
            return Err(format!(
                "QNN probability calibration is limited to {MAX_CALIBRATED_ROWS} rows; reduce the batch or use a provider with a native coupling kernel"
            ));
        }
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
    let responses = ordered_responses(lower, x, model);
    let responses: Vec<_> = (0..model.supports)
        .map(|column| gather_column(lower, &responses, column))
        .collect();
    let zero = lower.constant("vote_zero".into(), 1, [0.0]);
    let one = lower.constant("vote_one".into(), 1, [1.0]);
    let wide_zero = wide_constant(lower, "margin_zero", 0.0);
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
            let rho = wide_constant(lower, &format!("pair_{pair}_rho"), model.rho[pair]);
            margin = lower.internal_op("ElementWiseAdd", vec![margin, rho], F64, 1, Vec::new());
            let first_wins = lower.compare("ElementWiseGreater", margin.clone(), wide_zero.clone());
            let score = lower.internal_op("Cast", vec![margin], F32, 1, Vec::new());
            if model.classes() == 2 {
                let index = binary_index(lower, first_wins, batch, true);
                if let Some(parameters) = model.probability {
                    return (
                        index,
                        calibration::binary(lower, score, parameters),
                        ScoreLayout::Complete,
                    );
                }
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
    let scores = lower.internal_op(
        "Concat",
        margins,
        F32,
        model.score_count as u32,
        concat_axis(),
    );
    (index, scores, ScoreLayout::Complete)
}

fn ordered_responses(
    lower: &mut ScoreOps<'_>,
    x: LoweredTensor,
    model: &Attributes<'_>,
) -> LoweredTensor {
    let supports = model.supports as u32;
    let rbf = matches!(model.kind, KernelKind::Rbf);
    let mut sum = lower.constant("response_seed".into(), 1, [if rbf { 0.0 } else { -0.0 }]);
    for column in 0..model.features {
        let feature = gather_column(lower, &x, column);
        let coefficients = lower.constant(
            format!("support_feature_{column}"),
            supports,
            model
                .support_vectors
                .chunks_exact(model.features)
                .map(|row| f64::from(row[column])),
        );
        let factors = if rbf {
            let delta = lower.internal_op(
                "ElementWiseSubtract",
                vec![feature, coefficients],
                F32,
                supports,
                Vec::new(),
            );
            vec![delta.clone(), delta]
        } else {
            vec![feature, coefficients]
        };
        let product = lower.internal_op("ElementWiseMultiply", factors, F32, supports, Vec::new());
        sum = lower.internal_op(
            "ElementWiseAdd",
            vec![sum, product],
            F32,
            supports,
            Vec::new(),
        );
    }
    evaluate_response(lower, sum, model)
}

fn evaluate_response(
    lower: &mut ScoreOps<'_>,
    sum: LoweredTensor,
    model: &Attributes<'_>,
) -> LoweredTensor {
    let [gamma, offset, degree] = model.parameters;
    let supports = model.supports as u32;
    if matches!(model.kind, KernelKind::Linear) {
        return sum;
    }
    let gamma = if matches!(model.kind, KernelKind::Rbf) {
        -gamma
    } else {
        gamma
    };
    let gamma = lower.constant("response_gamma".into(), 1, [f64::from(gamma)]);
    let scaled = lower.internal_op(
        "ElementWiseMultiply",
        vec![sum, gamma],
        F32,
        supports,
        Vec::new(),
    );
    let argument = if matches!(model.kind, KernelKind::Rbf) {
        scaled
    } else {
        let offset = lower.constant("response_offset".into(), 1, [f64::from(offset)]);
        lower.internal_op(
            "ElementWiseAdd",
            vec![scaled, offset],
            F32,
            supports,
            Vec::new(),
        )
    };
    let argument = lower.internal_op("Cast", vec![argument], F64, supports, Vec::new());
    let (operation, operands) = match model.kind {
        KernelKind::Rbf => ("ElementWiseExp", vec![argument]),
        KernelKind::Polynomial => (
            "ElementWisePower",
            vec![argument, wide_constant(lower, "response_degree", degree)],
        ),
        KernelKind::Sigmoid => ("Tanh", vec![argument]),
        KernelKind::Linear => unreachable!("linear response returns the dot product"),
    };
    // The reference evaluates the nonlinear function on the rounded Float32
    // argument in double precision, then rounds the response back to Float32.
    let response = lower.internal_op(operation, operands, F64, supports, Vec::new());
    lower.internal_op("Cast", vec![response], F32, supports, Vec::new())
}

fn gather_column(lower: &mut ScoreOps<'_>, input: &LoweredTensor, column: usize) -> LoweredTensor {
    let index = index_constant(lower, column as i32, vec![1]);
    lower.internal_op("Gather", vec![input.clone(), index], F32, 1, gather_axis(1))
}

pub(super) fn wide_constant(lower: &ScoreOps<'_>, name: &str, value: f32) -> LoweredTensor {
    LoweredTensor::StaticConstant {
        name: lower.name(name),
        data_type: F64,
        dims: vec![1, 1],
        quant: QuantEncoding::None,
        bytes: f64::from(value).to_le_bytes().to_vec(),
    }
}

fn concat_axis() -> Vec<QnnParamSpec> {
    vec![QnnParamSpec::ScalarU32 {
        name: "axis",
        value: 1,
    }]
}
