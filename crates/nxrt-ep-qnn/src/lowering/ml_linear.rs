//! Static QNN lowering for FP32 regression projections.

use nxrt_ir::{
    DataType, Graph, Node,
    linear_regressor::{self, Transform},
    svm_regressor::{self, KernelKind},
};

use super::{LoweredTensor, LoweredUnit, QnnParamSpec, ml_scores::ScoreOps, require_static_dims};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_FLOAT_64, QNN_DATATYPE_INT_32,
    QNN_DATATYPE_INT_64, Qnn_DataType_t,
};
use crate::runtime::QnnRuntime;
use crate::shared_context::QuantEncoding;

pub(super) fn matches(node: &Node) -> bool {
    node.domain() == linear_regressor::DOMAIN
        && matches!(
            node.op_type.as_str(),
            linear_regressor::OP | svm_regressor::OP
        )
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
            "use the standard ML regression schema under ML import 1 through 5".into(),
        ));
    }
    if backend != QnnBackendKind::Gpu
        || runtime.config().gpu.precision != GpuPrecision::UserProvided
    {
        return Err(unsupported(
            "Float32 regression requires Adreno in user-provided precision mode; choose that mode or a provider preserving Float32".into(),
        ));
    }
    let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return Err(unsupported(
            "bind one numeric feature input and one Float32 output".into(),
        ));
    };
    let input_dtype = graph.value(*input).dtype();
    let data_type = match input_dtype {
        DataType::Float32 => QNN_DATATYPE_FLOAT_32,
        DataType::Float64 => QNN_DATATYPE_FLOAT_64,
        DataType::Int32 => QNN_DATATYPE_INT_32,
        DataType::Int64 => QNN_DATATYPE_INT_64,
        dtype => {
            return Err(unsupported(format!(
                "Adreno regression supports Float32, Int32, Int64, or supported Float64 features, got {dtype:?}; choose a provider supporting that input precision"
            )));
        }
    };
    let svm_bias;
    let (weights, bias, features, targets, transform, one_class, support) =
        if node.op_type == svm_regressor::OP {
            let attrs = svm_regressor::Attributes::parse(node).map_err(unsupported)?;
            svm_bias = [attrs.rho];
            (
                attrs.coefficients,
                Some(svm_bias.as_slice()),
                attrs.features,
                1,
                attrs.transform,
                attrs.one_class,
                (attrs.supports != 0).then_some(attrs),
            )
        } else {
            let attrs = linear_regressor::Attributes::parse(node).map_err(unsupported)?;
            (
                attrs.coefficients,
                attrs.intercepts,
                attrs.features,
                attrs.targets,
                attrs.transform,
                false,
                None,
            )
        };
    let dims = require_static_dims(backend, graph, *input)?;
    let (batch, width) = match *dims.as_slice() {
        [width] => (1, width),
        [batch, width] => (batch, width),
        _ => {
            return Err(unsupported(format!(
                "bind a static [features] or [batch, features] tensor, got {dims:?}"
            )));
        }
    };
    let targets = u32::try_from(targets)
        .map_err(|_| unsupported("reduce the target count to fit a QNN tensor extent".into()))?;
    let output_dims = require_static_dims(backend, graph, *output)?;
    if batch == 0
        || width == 0
        || width as usize != features
        || output_dims != [batch, targets]
        || graph.value(*output).dtype() != DataType::Float32
    {
        return Err(unsupported(format!(
            "bind nonempty rows with {features} features and a Float32 [{batch}, {targets}] output, got input {dims:?} and output {:?} {output_dims:?}",
            graph.value(*output).dtype(),
        )));
    }
    if !fits_buffer(&[batch, width], input_dtype.byte_size()) || !fits_f32_buffer(&output_dims) {
        return Err(unsupported(
            "reduce the batch, features, or targets to fit QNN's 32-bit I/O buffers".into(),
        ));
    }
    let mut lower = ScoreOps::new(
        node,
        backend,
        "regression",
        QNN_DATATYPE_FLOAT_32,
        batch,
        targets,
    );
    let mut x = LoweredTensor::OnnxValue {
        value_id: *input,
        data_type,
        dims,
        quant: QuantEncoding::None,
    };
    let y = LoweredTensor::OnnxValue {
        value_id: *output,
        data_type: QNN_DATATYPE_FLOAT_32,
        dims: output_dims,
        quant: QuantEncoding::None,
    };
    if matches!(data_type, QNN_DATATYPE_INT_32 | QNN_DATATYPE_INT_64) {
        let converted = lower.internal_shaped(QNN_DATATYPE_FLOAT_32, x.dims().to_vec());
        lower.emit("Cast", vec![x], converted.clone(), Vec::new());
        x = converted;
    }
    if x.dims().len() == 1 {
        let dtype = x.data_type();
        x = lower.internal_op("Reshape", vec![x], dtype, width, Vec::new());
    }
    if data_type == QNN_DATATYPE_FLOAT_64 {
        let supports = support.as_ref().map_or(0, |model| model.supports);
        let reduction =
            if !one_class && matches!(transform, Transform::Softmax | Transform::SoftmaxZero) {
                targets as usize
            } else {
                0
            };
        const MAX_ORDERED_TERMS: usize = 512;
        if features.saturating_add(supports).saturating_add(reduction) > MAX_ORDERED_TERMS
            || !fits_buffer(&[batch, targets.max(supports as u32)], 8)
        {
            return Err(unsupported(format!(
                "Float64 regression exceeds the {MAX_ORDERED_TERMS}-term or 32-bit buffer limit; reduce the projection size or choose a provider with a native Float64 kernel"
            )));
        }
        let (source, seed) = if let Some(model) = support {
            (
                ordered_support_responses(
                    &mut lower,
                    x,
                    model.support_vectors,
                    model.supports as u32,
                    model.kind,
                    model.parameters,
                ),
                0.0,
            )
        } else {
            (x, -0.0)
        };
        let sum = ordered_dot(
            &mut lower,
            source,
            weights,
            targets,
            "wide_projection",
            seed,
        );
        let bias = match bias {
            Some(values) => wide_table(
                &lower,
                "projection_bias",
                targets,
                values.iter().map(|&v| f64::from(v)),
            ),
            None => wide_table(&lower, "projection_bias", 1, [0.0]),
        };
        let score = lower.internal_op(
            "ElementWiseAdd",
            vec![sum, bias],
            QNN_DATATYPE_FLOAT_64,
            targets,
            Vec::new(),
        );
        if one_class {
            let zero = wide_table(&lower, "zero", 1, [0.0]);
            let positive = lower.compare("ElementWiseGreater", score, zero);
            let one = lower.constant("one".into(), 1, [1.0]);
            let minus_one = lower.constant("minus_one".into(), 1, [-1.0]);
            lower.emit(
                "ElementWiseSelect",
                vec![positive, one, minus_one],
                y,
                Vec::new(),
            );
        } else if matches!(transform, Transform::Logistic) {
            let values = wide_logistic_to_f32(&mut lower, score, false);
            lower.emit("Reshape", vec![values], y, Vec::new());
        } else if matches!(transform, Transform::Softmax | Transform::SoftmaxZero) {
            wide_softmax(
                &mut lower,
                score,
                y,
                matches!(transform, Transform::SoftmaxZero),
            );
        } else if matches!(transform, Transform::Probit) {
            lower.wide_probit(score, y)?;
        } else {
            lower.emit("Cast", vec![score], y, Vec::new());
        }
        return Ok(LoweredUnit {
            consumed_nodes: vec![node.id()],
            ops: lower.ops,
        });
    }
    let (x, projection_width) = if let Some(support) = support {
        let count = u32::try_from(support.supports)
            .map_err(|_| unsupported("reduce n_supports to fit a QNN extent".into()))?;
        let mut response_shape = vec![batch, count];
        if matches!(support.kind, KernelKind::Rbf) {
            response_shape.push(width);
        }
        if !fits_f32_buffer(&response_shape) {
            return Err(unsupported(
                "reduce the batch, n_supports, or feature width to fit QNN's 32-bit support-response buffers".into(),
            ));
        }
        (
            svm_responses(&mut lower, x, &support, batch, count, width, &unsupported)?,
            count,
        )
    } else {
        (x, width)
    };
    let weights = static_table(
        &lower,
        "weights",
        vec![targets, projection_width],
        weights,
        &unsupported,
    )?;
    let needs_post = one_class || !matches!(transform, Transform::None);
    let mut score = if needs_post || bias.is_some() {
        lower.internal(QNN_DATATYPE_FLOAT_32, batch, targets)
    } else {
        y.clone()
    };
    projection(&mut lower, x, weights, score.clone());
    if let Some(bias) = bias {
        let constant = lower.constant("bias".into(), targets, bias.iter().map(|&x| f64::from(x)));
        let biased = if needs_post {
            lower.internal(QNN_DATATYPE_FLOAT_32, batch, targets)
        } else {
            y.clone()
        };
        lower.emit(
            "ElementWiseAdd",
            vec![score, constant],
            biased.clone(),
            Vec::new(),
        );
        score = biased;
    }
    if one_class {
        let zero = lower.constant("zero".into(), 1, [0.0]);
        let one = lower.constant("one".into(), 1, [1.0]);
        let minus_one = lower.constant("minus_one".into(), 1, [-1.0]);
        let positive = lower.compare("ElementWiseGreater", score, zero);
        lower.emit(
            "ElementWiseSelect",
            vec![positive, one, minus_one],
            y,
            Vec::new(),
        );
    } else {
        lower.transform(transform, score, y)?;
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: lower.ops,
    })
}

pub(super) fn fits_f32_buffer(shape: &[u32]) -> bool {
    fits_buffer(shape, size_of::<f32>())
}

pub(super) fn fits_buffer(shape: &[u32], element_bytes: usize) -> bool {
    let Ok(bytes) = u32::try_from(element_bytes) else {
        return false;
    };
    shape
        .iter()
        .try_fold(bytes, |n, &dim| n.checked_mul(dim))
        .is_some()
}

pub(super) fn ordered_dot(
    lower: &mut ScoreOps<'_>,
    x: LoweredTensor,
    weights: &[f32],
    columns: u32,
    name: &str,
    seed: f64,
) -> LoweredTensor {
    ordered_reduction(
        lower,
        x,
        weights,
        columns,
        name,
        OrderedReduction::Dot(seed),
    )
}

enum OrderedReduction {
    Dot(f64),
    SquaredDistance,
}

fn ordered_reduction(
    lower: &mut ScoreOps<'_>,
    x: LoweredTensor,
    weights: &[f32],
    columns: u32,
    name: &str,
    reduction: OrderedReduction,
) -> LoweredTensor {
    let dtype = x.data_type();
    let seed = match reduction {
        OrderedReduction::Dot(seed) => seed,
        OrderedReduction::SquaredDistance => 0.0,
    };
    let features = x.dims()[1] as usize;
    let mut sum = projection_constant(lower, dtype, format!("{name}_seed"), 1, [seed]);
    for column in 0..features {
        let indices = LoweredTensor::StaticConstant {
            name: lower.name(&format!("{name}_index_{column}")),
            data_type: QNN_DATATYPE_INT_32,
            dims: vec![1],
            quant: QuantEncoding::None,
            bytes: (column as i32).to_le_bytes().to_vec(),
        };
        let feature = lower.internal_op(
            "Gather",
            vec![x.clone(), indices],
            dtype,
            1,
            vec![QnnParamSpec::ScalarI32 {
                name: "axis",
                value: 1,
            }],
        );
        let vector = projection_constant(
            lower,
            dtype,
            format!("{name}_feature_{column}"),
            columns,
            weights
                .chunks_exact(features)
                .map(|row| f64::from(row[column])),
        );
        let factors = match reduction {
            OrderedReduction::Dot(_) => vec![feature, vector],
            OrderedReduction::SquaredDistance => {
                let delta = lower.internal_op(
                    "ElementWiseSubtract",
                    vec![feature, vector],
                    dtype,
                    columns,
                    Vec::new(),
                );
                vec![delta.clone(), delta]
            }
        };
        let product = lower.internal_op("ElementWiseMultiply", factors, dtype, columns, Vec::new());
        sum = lower.internal_op(
            "ElementWiseAdd",
            vec![sum, product],
            dtype,
            columns,
            Vec::new(),
        );
    }
    sum
}

pub(super) fn ordered_support_responses(
    lower: &mut ScoreOps<'_>,
    x: LoweredTensor,
    vectors: &[f32],
    supports: u32,
    kind: KernelKind,
    parameters: [f32; 3],
) -> LoweredTensor {
    let dtype = x.data_type();
    let rbf = matches!(kind, KernelKind::Rbf);
    let reduction = if rbf {
        OrderedReduction::SquaredDistance
    } else {
        OrderedReduction::Dot(-0.0)
    };
    let sum = ordered_reduction(lower, x, vectors, supports, "support_responses", reduction);
    if matches!(kind, KernelKind::Linear) {
        return sum;
    }
    let [gamma, offset, degree] = parameters.map(f64::from);
    let gamma = projection_constant(
        lower,
        dtype,
        "response_gamma".into(),
        1,
        [if rbf { -gamma } else { gamma }],
    );
    let scaled = lower.internal_op(
        "ElementWiseMultiply",
        vec![sum, gamma],
        dtype,
        supports,
        Vec::new(),
    );
    let argument = if rbf {
        scaled
    } else {
        let offset = projection_constant(lower, dtype, "response_offset".into(), 1, [offset]);
        lower.internal_op(
            "ElementWiseAdd",
            vec![scaled, offset],
            dtype,
            supports,
            Vec::new(),
        )
    };
    // Both reference profiles evaluate the nonlinear function in Float64.
    // Only the Float32 profile rounds its argument and response to Float32.
    let argument = if dtype == QNN_DATATYPE_FLOAT_32 {
        lower.internal_op(
            "Cast",
            vec![argument],
            QNN_DATATYPE_FLOAT_64,
            supports,
            Vec::new(),
        )
    } else {
        argument
    };
    let (operation, operands) = match kind {
        KernelKind::Rbf => ("ElementWiseExp", vec![argument]),
        KernelKind::Polynomial => (
            "ElementWisePower",
            vec![argument, wide_table(lower, "response_degree", 1, [degree])],
        ),
        KernelKind::Sigmoid => ("Tanh", vec![argument]),
        KernelKind::Linear => unreachable!("linear response returns the dot product"),
    };
    let result = lower.internal_op(
        operation,
        operands,
        QNN_DATATYPE_FLOAT_64,
        supports,
        Vec::new(),
    );
    if dtype == QNN_DATATYPE_FLOAT_32 {
        lower.internal_op("Cast", vec![result], dtype, supports, Vec::new())
    } else {
        result
    }
}

pub(super) fn wide_logistic_to_f32(
    lower: &mut ScoreOps<'_>,
    value: LoweredTensor,
    negate_input: bool,
) -> LoweredTensor {
    wide_logistic(lower, value, negate_input, QNN_DATATYPE_FLOAT_32)
}

pub(super) fn wide_logistic(
    lower: &mut ScoreOps<'_>,
    value: LoweredTensor,
    negate_input: bool,
    output_type: Qnn_DataType_t,
) -> LoweredTensor {
    let wide = QNN_DATATYPE_FLOAT_64;
    let columns = value.dims()[1];
    let zero = wide_table(lower, "logistic_zero", 1, [0.0]);
    let one = wide_table(lower, "logistic_one", 1, [1.0]);
    let minus_one = wide_table(lower, "logistic_minus_one", 1, [-1.0]);
    let comparison = if negate_input {
        "ElementWiseLessEqual"
    } else {
        "ElementWiseGreaterEqual"
    };
    let nonnegative = lower.internal_op(
        comparison,
        vec![value.clone(), zero],
        QNN_DATATYPE_BOOL_8,
        columns,
        Vec::new(),
    );
    let absolute = lower.internal_op("ElementWiseAbs", vec![value], wide, columns, Vec::new());
    let negative = lower.internal_op(
        "ElementWiseMultiply",
        vec![absolute, minus_one],
        wide,
        columns,
        Vec::new(),
    );
    let exp = lower.internal_op("ElementWiseExp", vec![negative], wide, columns, Vec::new());
    let denominator = lower.internal_op(
        "ElementWiseAdd",
        vec![one.clone(), exp.clone()],
        wide,
        columns,
        Vec::new(),
    );
    let upper = lower.internal_op(
        "ElementWiseDivide",
        vec![one, denominator.clone()],
        wide,
        columns,
        Vec::new(),
    );
    let lower_half = lower.internal_op(
        "ElementWiseDivide",
        vec![exp, denominator],
        wide,
        columns,
        Vec::new(),
    );
    let (upper, lower_half) = if output_type == wide {
        (upper, lower_half)
    } else {
        (
            lower.internal_op("Cast", vec![upper], output_type, columns, Vec::new()),
            lower.internal_op("Cast", vec![lower_half], output_type, columns, Vec::new()),
        )
    };
    lower.internal_op(
        "ElementWiseSelect",
        vec![nonnegative, upper, lower_half],
        output_type,
        columns,
        Vec::new(),
    )
}

pub(super) fn wide_softmax(
    lower: &mut ScoreOps<'_>,
    score: LoweredTensor,
    output: LoweredTensor,
    mask_zero: bool,
) {
    let columns = score.dims()[1];
    let wide = QNN_DATATYPE_FLOAT_64;
    let inf = wide_table(lower, "wide_softmax_inf", 1, [f64::INFINITY]);
    let zero = wide_table(lower, "wide_softmax_zero", 1, [0.0]);
    let logits = if mask_zero {
        let epsilon = wide_table(
            lower,
            "wide_softmax_cutoff",
            1,
            [nxrt_ep_ops::score_transform::SOFTMAX_ZERO_EPSILON],
        );
        let abs = lower.internal_op(
            "ElementWiseAbs",
            vec![score.clone()],
            wide,
            columns,
            Vec::new(),
        );
        let masked = lower.internal_op(
            "ElementWiseLessEqual",
            vec![abs, epsilon],
            QNN_DATATYPE_BOOL_8,
            columns,
            Vec::new(),
        );
        let neg_inf = wide_table(lower, "wide_softmax_masked", 1, [f64::NEG_INFINITY]);
        lower.internal_op(
            "ElementWiseSelect",
            vec![masked, neg_inf, score.clone()],
            wide,
            columns,
            Vec::new(),
        )
    } else {
        score.clone()
    };

    // A row containing NaN, +Inf, or no finite active score yields all NaNs.
    // Mark NaNs explicitly so the result does not depend on QAIRT's ReduceMax NaN policy.
    let nan_mask = lower.internal_op(
        "ElementWiseNotEqual",
        vec![score.clone(), score],
        QNN_DATATYPE_BOOL_8,
        columns,
        Vec::new(),
    );
    let for_maximum = lower.internal_op(
        "ElementWiseSelect",
        vec![nan_mask, inf.clone(), logits.clone()],
        wide,
        columns,
        Vec::new(),
    );
    let max = lower.internal_op(
        "ReduceMax",
        vec![for_maximum],
        wide,
        1,
        super::ml_scores::reduce_axis(1),
    );
    let max_abs = lower.internal_op("ElementWiseAbs", vec![max.clone()], wide, 1, Vec::new());
    let valid = lower.compare("ElementWiseLess", max_abs, inf);
    let max = lower.internal_op(
        "ElementWiseSelect",
        vec![valid.clone(), max, zero.clone()],
        wide,
        1,
        Vec::new(),
    );
    let logits = lower.internal_op(
        "ElementWiseSelect",
        vec![valid.clone(), logits, zero],
        wide,
        columns,
        Vec::new(),
    );
    let shifted = lower.internal_op(
        "ElementWiseSubtract",
        vec![logits, max],
        wide,
        columns,
        Vec::new(),
    );
    let terms = lower.internal_op("ElementWiseExp", vec![shifted], wide, columns, Vec::new());
    let mut denominator = None;
    for column in 0..columns {
        let index = LoweredTensor::StaticConstant {
            name: lower.name(&format!("wide_softmax_column_{column}")),
            data_type: QNN_DATATYPE_INT_32,
            dims: vec![1],
            quant: QuantEncoding::None,
            bytes: (column as i32).to_le_bytes().to_vec(),
        };
        let term = lower.internal_op(
            "Gather",
            vec![terms.clone(), index],
            wide,
            1,
            vec![QnnParamSpec::ScalarI32 {
                name: "axis",
                value: 1,
            }],
        );
        denominator = Some(match denominator {
            Some(sum) => lower.internal_op("ElementWiseAdd", vec![sum, term], wide, 1, Vec::new()),
            None => term,
        });
    }
    let normalized = lower.internal_op(
        "ElementWiseDivide",
        vec![terms, denominator.expect("nonempty regression targets")],
        wide,
        columns,
        Vec::new(),
    );
    let (normalized, nan) = if output.data_type() == wide {
        (
            normalized,
            wide_table(lower, "wide_softmax_invalid", 1, [f64::NAN]),
        )
    } else {
        (
            lower.internal_op(
                "Cast",
                vec![normalized],
                output.data_type(),
                columns,
                Vec::new(),
            ),
            lower.constant("wide_softmax_invalid".into(), 1, [f64::NAN]),
        )
    };
    lower.emit(
        "ElementWiseSelect",
        vec![valid, normalized, nan],
        output,
        Vec::new(),
    );
}

fn projection_constant(
    lower: &ScoreOps<'_>,
    dtype: Qnn_DataType_t,
    name: String,
    columns: u32,
    values: impl IntoIterator<Item = f64>,
) -> LoweredTensor {
    if dtype == QNN_DATATYPE_FLOAT_64 {
        wide_table(lower, &name, columns, values)
    } else {
        lower.constant(name, columns, values)
    }
}

pub(super) fn wide_table(
    lower: &ScoreOps<'_>,
    name: &str,
    columns: u32,
    values: impl IntoIterator<Item = f64>,
) -> LoweredTensor {
    LoweredTensor::StaticConstant {
        name: lower.name(name),
        data_type: QNN_DATATYPE_FLOAT_64,
        dims: vec![1, columns],
        quant: QuantEncoding::None,
        bytes: values.into_iter().flat_map(f64::to_le_bytes).collect(),
    }
}

pub(super) fn static_table(
    lower: &ScoreOps<'_>,
    name: &str,
    dims: Vec<u32>,
    values: &[f32],
    unsupported: &impl Fn(String) -> QnnError,
) -> Result<LoweredTensor> {
    let bytes = values
        .len()
        .checked_mul(size_of::<f32>())
        .filter(|&bytes| u32::try_from(bytes).is_ok())
        .ok_or_else(|| unsupported(format!("reduce {name} to fit QNN's 32-bit buffer size")))?;
    let mut table = Vec::new();
    table.try_reserve_exact(bytes).map_err(|error| {
        unsupported(format!(
            "cannot stage {bytes} bytes for {name}; reduce its size: {error}"
        ))
    })?;
    table.extend(values.iter().flat_map(|x| x.to_le_bytes()));
    Ok(LoweredTensor::StaticConstant {
        name: lower.name(name),
        data_type: QNN_DATATYPE_FLOAT_32,
        dims,
        quant: QuantEncoding::None,
        bytes: table,
    })
}

pub(super) fn projection(
    lower: &mut ScoreOps<'_>,
    x: LoweredTensor,
    table: LoweredTensor,
    y: LoweredTensor,
) {
    lower.emit(
        "MatMul",
        vec![x, table],
        y,
        vec![
            QnnParamSpec::ScalarBool {
                name: "transpose_in0",
                value: false,
            },
            QnnParamSpec::ScalarBool {
                name: "transpose_in1",
                value: true,
            },
        ],
    );
}

fn svm_responses(
    lower: &mut ScoreOps<'_>,
    x: LoweredTensor,
    support: &svm_regressor::Attributes<'_>,
    batch: u32,
    count: u32,
    width: u32,
    unsupported: &impl Fn(String) -> QnnError,
) -> Result<LoweredTensor> {
    let dtype = QNN_DATATYPE_FLOAT_32;
    let [gamma, offset, degree] = support.parameters.map(f64::from);
    if matches!(support.kind, KernelKind::Rbf) {
        let rows = lower.internal_shaped(dtype, vec![batch, 1, width]);
        lower.emit("Reshape", vec![x], rows.clone(), Vec::new());
        let vectors = static_table(
            lower,
            "support_vectors",
            vec![1, count, width],
            support.support_vectors,
            unsupported,
        )?;
        let delta = lower.internal_shaped(dtype, vec![batch, count, width]);
        lower.emit(
            "ElementWiseSubtract",
            vec![rows, vectors],
            delta.clone(),
            Vec::new(),
        );
        let squared = lower.internal_shaped(dtype, vec![batch, count, width]);
        lower.emit(
            "ElementWiseMultiply",
            vec![delta.clone(), delta],
            squared.clone(),
            Vec::new(),
        );
        let distance = lower.internal_op(
            "ReduceSum",
            vec![squared],
            dtype,
            count,
            vec![
                QnnParamSpec::TensorU32 {
                    name: "axes",
                    dims: vec![1],
                    values: vec![2],
                },
                QnnParamSpec::ScalarBool {
                    name: "keep_dims",
                    value: false,
                },
            ],
        );
        let neg_gamma = lower.constant("neg_gamma".into(), 1, [-gamma]);
        let exponent = lower.internal_op(
            "ElementWiseMultiply",
            vec![distance, neg_gamma],
            dtype,
            count,
            Vec::new(),
        );
        return Ok(lower.internal_op("ElementWiseExp", vec![exponent], dtype, count, Vec::new()));
    }

    let vectors = static_table(
        lower,
        "support_vectors",
        vec![count, width],
        support.support_vectors,
        unsupported,
    )?;
    let dots = lower.internal(dtype, batch, count);
    projection(lower, x, vectors, dots.clone());
    if matches!(support.kind, KernelKind::Linear) {
        return Ok(dots);
    }
    let gamma = lower.constant("gamma".into(), 1, [gamma]);
    let offset = lower.constant("offset".into(), 1, [offset]);
    let scaled = lower.internal_op(
        "ElementWiseMultiply",
        vec![dots, gamma],
        dtype,
        count,
        Vec::new(),
    );
    let base = lower.internal_op(
        "ElementWiseAdd",
        vec![scaled, offset],
        dtype,
        count,
        Vec::new(),
    );
    Ok(if matches!(support.kind, KernelKind::Polynomial) {
        let degree = lower.constant("degree".into(), 1, [degree]);
        lower.internal_op(
            "ElementWisePower",
            vec![base, degree],
            dtype,
            count,
            Vec::new(),
        )
    } else {
        lower.internal_op("Tanh", vec![base], dtype, count, Vec::new())
    })
}
