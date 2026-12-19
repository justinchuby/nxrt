//! Lower ONNX ML classifiers without narrowing integer labels.

use nxrt_ir::{
    DataType, Graph, Node, linear_classifier, linear_classifier::Labels,
    linear_regressor::Transform, svm_classifier,
};

use super::{
    LoweredTensor, LoweredUnit, QnnParamSpec,
    ml_linear::{fits_f32_buffer, projection, static_table},
    ml_scores::ScoreOps,
    require_static_dims,
};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_32, QNN_DATATYPE_INT_64};
use crate::runtime::QnnRuntime;
use crate::shared_context::QuantEncoding;

pub(super) fn matches(node: &Node) -> bool {
    node.domain() == linear_classifier::DOMAIN
        && matches!(
            node.op_type.as_str(),
            linear_classifier::OP | svm_classifier::OP
        )
}

#[derive(Clone, Copy)]
enum Decision {
    Ordered,
    Threshold {
        comparison: &'static str,
        value: f64,
    },
    Margin,
}

struct Classification<'a> {
    labels: Labels<'a>,
    weights: &'a [f32],
    biases: Option<&'a [f32]>,
    scored: usize,
    transform: Transform,
    decision: Decision,
}

impl<'a> Classification<'a> {
    fn parse(node: &'a Node, width: usize) -> std::result::Result<Self, String> {
        if node.op_type == svm_classifier::OP {
            let attrs = svm_classifier::Attributes::parse(node)?;
            if attrs.supports != 0 {
                return Err("QNN supports direct SVMClassifier coefficients only; choose a provider supporting support-vector voting and its accumulation precision".into());
            }
            let decision = if attrs.classes() == 2 && attrs.probability.is_none() {
                if attrs.coefficients.iter().all(|&weight| weight >= 0.0) {
                    Decision::Threshold {
                        comparison: "ElementWiseGreaterEqual",
                        value: 0.5,
                    }
                } else {
                    Decision::Threshold {
                        comparison: "ElementWiseGreater",
                        value: 0.0,
                    }
                }
            } else {
                Decision::Ordered
            };
            Ok(Self {
                labels: attrs.labels,
                weights: attrs.coefficients,
                biases: Some(&attrs.rho[..1]),
                scored: attrs.classes(),
                transform: attrs.transform,
                decision,
            })
        } else {
            let attrs = linear_classifier::Attributes::parse(node)?;
            let scored = attrs.scored_classes.unwrap_or(
                if attrs.classes() == 2 && attrs.coefficients.len() == width {
                    1
                } else {
                    attrs.classes()
                },
            );
            if scored == 1 && matches!(attrs.transform, Transform::Probit) {
                return Err("one-margin PROBIT is undefined; supply two explicit score rows or select a compatible score transform".into());
            }
            Ok(Self {
                labels: attrs.labels,
                weights: attrs.coefficients,
                biases: attrs.intercepts,
                scored,
                transform: attrs.transform,
                decision: if scored == 1 {
                    Decision::Margin
                } else {
                    Decision::Ordered
                },
            })
        }
    }
}

pub(super) fn lower(runtime: &QnnRuntime, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let backend = runtime.backend();
    let unsupported = |reason: String| QnnError::UnsupportedOp {
        backend,
        node: node.name.clone(),
        op_type: node.op_type.clone(),
        domain: node.domain().into(),
        reason,
    };
    if !matches!(graph.effective_opset(node), Some(1..=5)) || !node.overload.is_empty() {
        return Err(unsupported(
            "use a standard ML classifier schema under ML import 1 through 5".into(),
        ));
    }
    if backend != QnnBackendKind::Gpu
        || runtime.config().gpu.precision != GpuPrecision::UserProvided
    {
        return Err(unsupported(
            "Float32 classification requires Adreno in user-provided precision mode; choose that mode or another provider".into(),
        ));
    }
    let ([Some(input)], [Some(label_output), Some(score_output)]) = (node.inputs(), node.outputs())
    else {
        return Err(unsupported("bind features, labels, and scores".into()));
    };
    let input_dims = require_static_dims(backend, graph, *input)?;
    let (batch, width) = match *input_dims.as_slice() {
        [width] => (1, width),
        [batch, width] => (batch, width),
        _ => {
            return Err(unsupported(format!(
                "bind a static [features] or [batch, features] tensor, got {input_dims:?}"
            )));
        }
    };
    let attrs = Classification::parse(node, width as usize).map_err(unsupported)?;
    let Labels::Ints(labels) = attrs.labels else {
        return Err(unsupported(
            "use Int64 class labels or a provider supporting managed strings".into(),
        ));
    };
    // The ordered winner scan expands into a fixed number of operations per class.
    const MAX_CLASSES: usize = 32;
    if labels.len() > MAX_CLASSES {
        return Err(unsupported(format!(
            "QNN ordered classification supports up to {MAX_CLASSES} classes, got {}; choose another provider for larger class tables",
            labels.len()
        )));
    }
    let classes = labels.len() as u32;
    let scored = attrs.scored;
    if batch == 0
        || width == 0
        || (scored != labels.len() && !(classes == 2 && scored == 1))
        || (width as usize).checked_mul(scored) != Some(attrs.weights.len())
    {
        return Err(unsupported(format!(
            "bind nonempty feature rows and {width} coefficients per score row; supply one row per class or one margin for two classes"
        )));
    }
    let scored = scored as u32;
    let x_dtype = match graph.value(*input).dtype() {
        DataType::Float32 => QNN_DATATYPE_FLOAT_32,
        DataType::Int32 => QNN_DATATYPE_INT_32,
        dtype => {
            return Err(unsupported(format!(
                "Adreno classification supports Float32 or Int32 features, got {dtype:?}; choose another provider for that input dtype"
            )));
        }
    };
    let label_dims = require_static_dims(backend, graph, *label_output)?;
    let score_dims = require_static_dims(backend, graph, *score_output)?;
    if graph.value(*label_output).dtype() != DataType::Int64
        || graph.value(*score_output).dtype() != DataType::Float32
        || label_dims != [batch]
        || score_dims != [batch, classes]
    {
        return Err(unsupported(format!(
            "bind Int64 [{batch}] labels and Float32 [{batch}, {classes}] scores"
        )));
    }
    if !fits_f32_buffer(&input_dims)
        || !fits_f32_buffer(&score_dims)
        || batch.checked_mul(8).is_none()
    {
        return Err(unsupported(
            "reduce the batch, features, or classes to fit QNN's 32-bit I/O buffers".into(),
        ));
    }

    let f32_dtype = QNN_DATATYPE_FLOAT_32;
    let mut lower = ScoreOps::new(node, backend, "ml_classifier", f32_dtype, batch, classes);
    let mut x = LoweredTensor::OnnxValue {
        value_id: *input,
        data_type: x_dtype,
        dims: input_dims,
        quant: QuantEncoding::None,
    };
    if x_dtype == QNN_DATATYPE_INT_32 {
        let cast = lower.internal_shaped(f32_dtype, x.dims().to_vec());
        lower.emit("Cast", vec![x], cast.clone(), Vec::new());
        x = cast;
    }
    if x.dims().len() == 1 {
        x = lower.internal_op("Reshape", vec![x], f32_dtype, width, Vec::new());
    }
    let weights = static_table(
        &lower,
        "weights",
        vec![scored, width],
        attrs.weights,
        &unsupported,
    )?;
    let mut scores = lower.internal(f32_dtype, batch, scored);
    projection(&mut lower, x, weights, scores.clone());
    if let Some(bias) = attrs.biases {
        let bias = lower.constant(
            "bias".into(),
            bias.len() as u32,
            bias.iter().map(|&v| f64::from(v)),
        );
        scores = lower.internal_op(
            "ElementWiseAdd",
            vec![scores, bias],
            f32_dtype,
            scored,
            Vec::new(),
        );
    }

    let margin_zero =
        matches!(attrs.decision, Decision::Margin).then(|| lower.constant("zero".into(), 1, [0.0]));
    let index = if let Some(zero) = &margin_zero {
        let positive = lower.compare("ElementWiseGreater", scores.clone(), zero.clone());
        let one = index_constant(&lower, 1, vec![1, 1]);
        let zero = index_constant(&lower, 0, vec![1, 1]);
        let column = lower.internal_op(
            "ElementWiseSelect",
            vec![positive, one, zero],
            QNN_DATATYPE_INT_32,
            1,
            Vec::new(),
        );
        flatten_indices(&mut lower, column, batch)
    } else {
        first_max(
            &mut lower,
            scores.clone(),
            classes as i32,
            batch,
            attrs.decision,
        )
    };
    let table = LoweredTensor::StaticConstant {
        name: lower.name("labels"),
        data_type: QNN_DATATYPE_INT_64,
        dims: vec![classes],
        quant: QuantEncoding::None,
        bytes: labels
            .iter()
            .flat_map(|label| label.to_le_bytes())
            .collect(),
    };
    let labels = LoweredTensor::OnnxValue {
        value_id: *label_output,
        data_type: QNN_DATATYPE_INT_64,
        dims: label_dims,
        quant: QuantEncoding::None,
    };
    lower.emit("Gather", vec![table, index], labels, gather_axis(0));
    let output = LoweredTensor::OnnxValue {
        value_id: *score_output,
        data_type: f32_dtype,
        dims: score_dims,
        quant: QuantEncoding::None,
    };
    if let Some(zero) = margin_zero {
        let logistic = matches!(attrs.transform, Transform::Logistic);
        let lhs = if logistic {
            zero
        } else {
            lower.constant("complement".into(), 1, [1.0])
        };
        let left = lower.internal_op(
            "ElementWiseSubtract",
            vec![lhs, scores.clone()],
            f32_dtype,
            1,
            Vec::new(),
        );
        let pair = if logistic {
            lower.internal(f32_dtype, batch, classes)
        } else {
            output.clone()
        };
        lower.emit(
            "Concat",
            vec![left, scores],
            pair.clone(),
            vec![QnnParamSpec::ScalarU32 {
                name: "axis",
                value: 1,
            }],
        );
        if logistic {
            lower.transform(Transform::Logistic, pair, output)?;
        }
    } else if matches!(attrs.transform, Transform::None) {
        lower.emit("Reshape", vec![scores], output, Vec::new());
    } else {
        lower.transform(attrs.transform, scores, output)?;
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: lower.ops,
    })
}

fn gather_axis(value: i32) -> Vec<QnnParamSpec> {
    vec![QnnParamSpec::ScalarI32 {
        name: "axis",
        value,
    }]
}

fn first_max(
    lower: &mut ScoreOps<'_>,
    scores: LoweredTensor,
    classes: i32,
    batch: u32,
    decision: Decision,
) -> LoweredTensor {
    let f32_dtype = QNN_DATATYPE_FLOAT_32;
    let i32_dtype = QNN_DATATYPE_INT_32;
    let mut best_index = index_constant(lower, 0, vec![1, 1]);
    let first = index_constant(lower, 0, vec![1]);
    let mut best_score = lower.internal_op(
        "Gather",
        vec![scores.clone(), first],
        f32_dtype,
        1,
        gather_axis(1),
    );
    // Strict ordered comparison keeps the first tie and ignores later NaN scores.
    for column in 1..classes {
        let index = index_constant(lower, column, vec![1]);
        let score = lower.internal_op(
            "Gather",
            vec![scores.clone(), index],
            f32_dtype,
            1,
            gather_axis(1),
        );
        let better = lower.compare("ElementWiseGreater", score.clone(), best_score.clone());
        if column + 1 < classes || matches!(decision, Decision::Threshold { .. }) {
            best_score = lower.internal_op(
                "ElementWiseSelect",
                vec![better.clone(), score, best_score],
                f32_dtype,
                1,
                Vec::new(),
            );
        }
        let index = index_constant(lower, column, vec![1, 1]);
        best_index = lower.internal_op(
            "ElementWiseSelect",
            vec![better, index, best_index],
            i32_dtype,
            1,
            Vec::new(),
        );
    }
    if let Decision::Threshold { comparison, value } = decision {
        let threshold = lower.constant("label_threshold".into(), 1, [value]);
        let force_second = lower.compare(comparison, best_score, threshold);
        let second = index_constant(lower, 1, vec![1, 1]);
        best_index = lower.internal_op(
            "ElementWiseSelect",
            vec![force_second, second, best_index],
            i32_dtype,
            1,
            Vec::new(),
        );
    }
    flatten_indices(lower, best_index, batch)
}

fn flatten_indices(lower: &mut ScoreOps<'_>, index: LoweredTensor, batch: u32) -> LoweredTensor {
    let flat = lower.internal_shaped(QNN_DATATYPE_INT_32, vec![batch]);
    lower.emit("Reshape", vec![index], flat.clone(), Vec::new());
    flat
}

fn index_constant(lower: &ScoreOps<'_>, index: i32, dims: Vec<u32>) -> LoweredTensor {
    LoweredTensor::StaticConstant {
        name: lower.name(&format!("column_{index}_rank{}", dims.len())),
        data_type: QNN_DATATYPE_INT_32,
        dims,
        quant: QuantEncoding::None,
        bytes: index.to_le_bytes().to_vec(),
    }
}
