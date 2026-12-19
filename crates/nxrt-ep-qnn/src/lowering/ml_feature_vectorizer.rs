//! Lower independently sized feature blocks to static QNN movement operations.

use nxrt_ep_ops::ml_features::device::read_vectorizer;
use nxrt_ir::{DataType, Graph, Node};

use super::{LoweredTensor, LoweredUnit, QnnParamSpec, ml_scores::ScoreOps, require_static_dims};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_FLOAT_64, QNN_DATATYPE_INT_32, QNN_DATATYPE_INT_64,
    QNN_OP_PAD_SCHEME_CONSTANT,
};
use crate::runtime::QnnRuntime;
use crate::shared_context::QuantEncoding;

pub(super) fn lower(runtime: &QnnRuntime, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let backend = runtime.backend();
    let unsupported = |reason: String| QnnError::UnsupportedOp {
        backend,
        node: node.name.clone(),
        op_type: node.op_type.clone(),
        domain: node.domain().into(),
        reason,
    };
    let widths = read_vectorizer(node, graph.effective_opset(node).unwrap_or(0))
        .map_err(|error| unsupported(error.to_string()))?;
    if backend != QnnBackendKind::Gpu
        || runtime.config().gpu.precision != GpuPrecision::UserProvided
    {
        return Err(unsupported("Float32 feature assembly requires Adreno in user-provided precision mode; choose that mode or a provider preserving Float32".into()));
    }
    let [Some(output)] = node.outputs() else {
        return Err(unsupported("bind one Float32 output".into()));
    };
    let inputs: Vec<_> = node.inputs().iter().copied().flatten().collect();
    let shapes: Vec<_> = inputs
        .iter()
        .map(|&id| graph.value(id).shape().to_vec())
        .collect();
    let dtypes: Vec<_> = inputs.iter().map(|&id| graph.value(id).dtype()).collect();
    widths
        .admit(&shapes, &dtypes)
        .map_err(|error| unsupported(error.to_string()))?;
    let data_type = match dtypes[0] {
        DataType::Float32 => QNN_DATATYPE_FLOAT_32,
        DataType::Float64 => QNN_DATATYPE_FLOAT_64,
        DataType::Int32 => QNN_DATATYPE_INT_32,
        DataType::Int64 => QNN_DATATYPE_INT_64,
        dtype => {
            return Err(unsupported(format!(
                "Adreno FeatureVectorizer requires Float32, Float64, Int32, or Int64 input, got {dtype:?}; choose a provider supporting that input dtype"
            )));
        }
    };
    let dims = inputs
        .iter()
        .map(|&id| require_static_dims(backend, graph, id))
        .collect::<Result<Vec<_>>>()?;
    let rows = if dims[0].len() == 1 { 1 } else { dims[0][0] };
    let total = u32::try_from(widths.output()).map_err(|_| {
        unsupported("reduce inputdimensions so the total feature width fits a QNN extent".into())
    })?;
    let output_dims = require_static_dims(backend, graph, *output)?;
    if rows == 0
        || graph.value(*output).dtype() != DataType::Float32
        || output_dims != [rows, total]
    {
        return Err(unsupported(format!(
            "bind a nonempty Float32 [{rows}, {total}] output with matching input rows"
        )));
    }
    let input_bytes = dtypes[0].byte_size() as u32;
    if rows
        .checked_mul(total)
        .and_then(|n| n.checked_mul(4))
        .is_none()
        || dims.iter().any(|dims| {
            dims.iter()
                .try_fold(input_bytes, |bytes, &dim| bytes.checked_mul(dim))
                .is_none()
        })
    {
        return Err(unsupported(
            "reduce the batch or feature widths to fit QNN's 32-bit feature buffers".into(),
        ));
    }
    let mut lower = ScoreOps::new(
        node,
        backend,
        "feature_vectorizer",
        QNN_DATATYPE_FLOAT_32,
        rows,
        total,
    );
    let output = LoweredTensor::OnnxValue {
        value_id: *output,
        data_type: QNN_DATATYPE_FLOAT_32,
        dims: output_dims,
        quant: QuantEncoding::None,
    };
    let mut blocks = Vec::with_capacity(inputs.len());
    for ((id, dims), &capacity) in inputs.into_iter().zip(dims).zip(widths.capacities()) {
        let actual = *dims.last().expect("feature rank validated");
        let capacity = u32::try_from(capacity)
            .map_err(|_| unsupported("reduce inputdimensions to fit a QNN extent".into()))?;
        let mut input = LoweredTensor::OnnxValue {
            value_id: id,
            data_type,
            dims,
            quant: QuantEncoding::None,
        };
        if data_type != QNN_DATATYPE_FLOAT_32 {
            let cast = lower.internal_shaped(QNN_DATATYPE_FLOAT_32, input.dims().to_vec());
            lower.emit("Cast", vec![input], cast.clone(), Vec::new());
            input = cast;
        }
        if input.dims().len() == 1 {
            input = lower.internal_op(
                "Reshape",
                vec![input],
                QNN_DATATYPE_FLOAT_32,
                actual,
                Vec::new(),
            );
        }
        if actual > capacity {
            let range = [rows, capacity].map(i32::try_from);
            let [Ok(rows_i32), Ok(cols_i32)] = range else {
                return Err(unsupported(
                    "truncation ranges must fit QNN's signed 32-bit slice parameters".into(),
                ));
            };
            input = lower.internal_op(
                "StridedSlice",
                vec![input],
                QNN_DATATYPE_FLOAT_32,
                capacity,
                vec![
                    QnnParamSpec::TensorI32 {
                        name: "ranges",
                        dims: vec![2, 3],
                        values: vec![0, rows_i32, 1, 0, cols_i32, 1],
                    },
                    QnnParamSpec::ScalarU32 {
                        name: "begin_mask",
                        value: 0,
                    },
                    QnnParamSpec::ScalarU32 {
                        name: "end_mask",
                        value: 0,
                    },
                    QnnParamSpec::ScalarU32 {
                        name: "shrink_axes",
                        value: 0,
                    },
                ],
            );
        } else if actual < capacity {
            input = lower.internal_op(
                "Pad",
                vec![input],
                QNN_DATATYPE_FLOAT_32,
                capacity,
                vec![
                    QnnParamSpec::ScalarU32 {
                        name: "scheme",
                        value: QNN_OP_PAD_SCHEME_CONSTANT,
                    },
                    QnnParamSpec::TensorU32 {
                        name: "pad_amount",
                        dims: vec![2, 2],
                        values: vec![0, 0, 0, capacity - actual],
                    },
                    QnnParamSpec::ScalarF32 {
                        name: "pad_constant_value",
                        value: 0.0,
                    },
                ],
            );
        }
        blocks.push(input);
    }
    if let [only] = blocks.as_slice() {
        if let Some(last) = lower.ops.last_mut()
            && last.outputs.as_slice() == std::slice::from_ref(only)
        {
            last.outputs[0] = output;
        } else {
            lower.emit("Reshape", blocks, output, Vec::new());
        }
    } else {
        lower.emit(
            "Concat",
            blocks,
            output,
            vec![QnnParamSpec::ScalarU32 {
                name: "axis",
                value: 1,
            }],
        );
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: lower.ops,
    })
}
