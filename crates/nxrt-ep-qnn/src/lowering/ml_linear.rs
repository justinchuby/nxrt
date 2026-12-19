//! Static QNN lowering for FP32 regression projections.

use nxrt_ir::{
    DataType, Graph, Node,
    linear_regressor::{self, Transform},
    svm_regressor,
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
    let (weights, bias, features, targets, transform, one_class) = if node.op_type
        == svm_regressor::OP
    {
        let attrs = svm_regressor::Attributes::parse(node).map_err(unsupported)?;
        if attrs.supports != 0 {
            return Err(unsupported("Adreno regression currently accepts direct SVM coefficients only; use a provider supporting support-vector kernels".into()));
        }
        svm_bias = [attrs.rho];
        (
            attrs.coefficients,
            Some(svm_bias.as_slice()),
            attrs.features,
            1,
            attrs.transform,
            attrs.one_class,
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
    let bytes = weights
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| unsupported("reduce the projection size to fit the weight buffer".into()))?;
    let mut table = Vec::new();
    table.try_reserve_exact(bytes).map_err(|error| {
        unsupported(format!(
            "cannot stage {bytes} weight bytes; reduce projection size: {error}"
        ))
    })?;
    table.extend(weights.iter().flat_map(|x| x.to_le_bytes()));
    let weights = LoweredTensor::StaticConstant {
        name: lower.name("weights"),
        data_type: QNN_DATATYPE_FLOAT_32,
        dims: vec![targets, width],
        quant: QuantEncoding::None,
        bytes: table,
    };
    let needs_post = one_class || !matches!(transform, Transform::None);
    let mut score = if needs_post || bias.is_some() {
        lower.internal(QNN_DATATYPE_FLOAT_32, batch, targets)
    } else {
        y.clone()
    };
    lower.emit(
        "MatMul",
        vec![x, weights],
        score.clone(),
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
