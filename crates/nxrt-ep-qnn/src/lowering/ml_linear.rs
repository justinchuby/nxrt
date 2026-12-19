//! Static QNN lowering for FP32 regression projections.

use nxrt_ir::{
    DataType, Graph, Node,
    linear_regressor::{self, Transform},
    svm_regressor::{self, KernelKind},
};

use super::{LoweredTensor, LoweredUnit, QnnParamSpec, ml_scores::ScoreOps, require_static_dims};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_32};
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
    let data_type = match graph.value(*input).dtype() {
        DataType::Float32 => QNN_DATATYPE_FLOAT_32,
        DataType::Int32 => QNN_DATATYPE_INT_32,
        dtype => {
            return Err(unsupported(format!(
                "Adreno regression supports Float32 or Int32 features, got {dtype:?}; choose a provider supporting that input precision"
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
    if !fits_f32_buffer(&[batch, width]) || !fits_f32_buffer(&output_dims) {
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
    if data_type == QNN_DATATYPE_INT_32 {
        let converted = lower.internal_shaped(QNN_DATATYPE_FLOAT_32, x.dims().to_vec());
        lower.emit("Cast", vec![x], converted.clone(), Vec::new());
        x = converted;
    }
    if x.dims().len() == 1 {
        x = lower.internal_op("Reshape", vec![x], QNN_DATATYPE_FLOAT_32, width, Vec::new());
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

    fn fits_f32_buffer(shape: &[u32]) -> bool {
        shape
            .iter()
            .try_fold(4u32, |n, &dim| n.checked_mul(dim))
            .is_some()
    }

    fn static_table(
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

    fn projection(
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
            return Ok(lower.internal_op(
                "ElementWiseExp",
                vec![exponent],
                dtype,
                count,
                Vec::new(),
            ));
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
