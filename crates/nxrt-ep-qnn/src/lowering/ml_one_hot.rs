//! Lower exact numeric one-hot membership to broadcast QNN comparisons.

use nxrt_ep_ops::one_hot_encoder::device::{NumericSpec, float32_truncation_bounds};
use nxrt_ir::{DataType, Graph, Node};

use super::{
    LoweredTensor, LoweredUnit, QnnParamSpec, RuntimeCheck, ml_scores::ScoreOps,
    require_static_dims,
};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_32, QNN_DATATYPE_INT_64,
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
    let spec = NumericSpec::parse(node, graph.effective_opset(node).unwrap_or(0))
        .map_err(|error| unsupported(error.to_string()))?;
    let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return Err(unsupported("bind one input and one Float32 output".into()));
    };
    let dtype = graph.value(*input).dtype();
    let data_type = match dtype {
        DataType::Int32 => QNN_DATATYPE_INT_32,
        DataType::Int64 => QNN_DATATYPE_INT_64,
        DataType::Float32 => QNN_DATATYPE_FLOAT_32,
        _ => {
            return Err(unsupported(format!(
                "exact QNN OneHotEncoder comparisons support Int32, Int64, and Float32 inputs, got {dtype:?}; choose a provider supporting that dtype"
            )));
        }
    };
    if backend != QnnBackendKind::Gpu
        || runtime.config().gpu.precision != GpuPrecision::UserProvided
    {
        return Err(unsupported(
            "exact comparison with Float32 output requires Adreno in user-provided precision mode; choose that mode or another provider".into(),
        ));
    }

    let input_dims = require_static_dims(backend, graph, *input)?;
    let output_dims = require_static_dims(backend, graph, *output)?;
    let width = u32::try_from(spec.width())
        .map_err(|_| unsupported("reduce the category count to fit a QNN extent".into()))?;
    if input_dims.is_empty()
        || input_dims.contains(&0)
        || output_dims.split_last() != Some((&width, input_dims.as_slice()))
        || graph.value(*output).dtype() != DataType::Float32
    {
        return Err(unsupported(
            "bind a nonempty static input and a Float32 output shaped as the input plus the category count".into(),
        ));
    }
    let input_bytes = dtype.byte_size() as u32;
    let rows = input_dims
        .iter()
        .try_fold(1u32, |n, &dim| n.checked_mul(dim))
        .filter(|&n| {
            n.checked_mul(input_bytes).is_some()
                && width.checked_mul(input_bytes).is_some()
                && n.checked_mul(width)
                    .and_then(|n| n.checked_mul(4))
                    .is_some()
        })
        .ok_or_else(|| {
            unsupported(
                "reduce the input or category count to fit QNN's 32-bit buffer sizes".into(),
            )
        })?;

    let mut lower = ScoreOps::new(node, backend, "one_hot", QNN_DATATYPE_FLOAT_32, rows, width);
    let x = LoweredTensor::OnnxValue {
        value_id: *input,
        data_type,
        dims: input_dims,
        quant: QuantEncoding::None,
    };
    let x = if x.dims() == [rows, 1] {
        x
    } else {
        lower.internal_op("Reshape", vec![x], data_type, 1, Vec::new())
    };
    let zero = lower.constant("zero".into(), 1, [0.0]);
    let (matches, active) = if matches!(dtype, DataType::Int32 | DataType::Int64) {
        let mut keys = vec![0; width as usize * input_bytes as usize];
        let mut active = vec![0.0; width as usize];
        // Earlier duplicates and unreachable keys retain zero-valued columns.
        for (key, index) in spec.winning_columns() {
            let lane = &mut keys[index * input_bytes as usize..(index + 1) * input_bytes as usize];
            if dtype == DataType::Int64 {
                lane.copy_from_slice(&key.to_le_bytes());
            } else if let Ok(key) = i32::try_from(key) {
                lane.copy_from_slice(&key.to_le_bytes());
            } else {
                continue;
            }
            active[index] = 1.0;
        }
        let keys = LoweredTensor::StaticConstant {
            name: lower.name("keys"),
            data_type,
            dims: vec![1, width],
            quant: QuantEncoding::None,
            bytes: keys,
        };
        let equal = lower.internal_op(
            "ElementWiseEqual",
            vec![x, keys],
            QNN_DATATYPE_BOOL_8,
            width,
            Vec::new(),
        );
        (equal, lower.constant("active".into(), width, active))
    } else {
        // Reversed bounds make inactive columns impossible to match, including at zero.
        let mut lo = vec![1.0; width as usize];
        let mut hi = vec![-1.0; width as usize];
        for (key, index) in spec.winning_columns() {
            if let Some((low, high)) = float32_truncation_bounds(key) {
                lo[index] = f64::from(low);
                hi[index] = f64::from(high);
            }
        }
        let lo = lower.constant("lower".into(), width, lo);
        let hi = lower.constant("upper".into(), width, hi);
        let above = lower.internal_op(
            "ElementWiseGreaterEqual",
            vec![x.clone(), lo],
            QNN_DATATYPE_BOOL_8,
            width,
            Vec::new(),
        );
        let below = lower.internal_op(
            "ElementWiseLessEqual",
            vec![x, hi],
            QNN_DATATYPE_BOOL_8,
            width,
            Vec::new(),
        );
        let one = lower.constant("one".into(), 1, [1.0]);
        let active = lower.internal_op(
            "ElementWiseSelect",
            vec![below, one, zero.clone()],
            QNN_DATATYPE_FLOAT_32,
            width,
            Vec::new(),
        );
        (above, active)
    };
    let output = LoweredTensor::OnnxValue {
        value_id: *output,
        data_type: QNN_DATATYPE_FLOAT_32,
        dims: output_dims,
        quant: QuantEncoding::None,
    };
    let select = vec![matches, active, zero.clone()];
    if spec.requires_status() {
        let matrix = lower.internal_op(
            "ElementWiseSelect",
            select,
            QNN_DATATYPE_FLOAT_32,
            width,
            Vec::new(),
        );
        let hits = lower.internal_op(
            "ReduceMax",
            vec![matrix.clone()],
            QNN_DATATYPE_FLOAT_32,
            1,
            reduce_axis(1),
        );
        let missing = lower.compare("ElementWiseEqual", hits, zero.clone());
        let one = lower.constant("unknown".into(), 1, [1.0]);
        let flags = lower.internal_op(
            "ElementWiseSelect",
            vec![missing, one, zero],
            QNN_DATATYPE_FLOAT_32,
            1,
            Vec::new(),
        );
        lower.emit(
            "ReduceMax",
            vec![flags],
            LoweredTensor::RuntimeStatus {
                node: node.id(),
                check: RuntimeCheck::OneHotUnknown,
            },
            reduce_axis(0),
        );
        lower.emit("Reshape", vec![matrix], output, Vec::new());
    } else if output.dims() == [rows, width] {
        lower.emit("ElementWiseSelect", select, output, Vec::new());
    } else {
        let matrix = lower.internal_op(
            "ElementWiseSelect",
            select,
            QNN_DATATYPE_FLOAT_32,
            width,
            Vec::new(),
        );
        lower.emit("Reshape", vec![matrix], output, Vec::new());
    }

    fn reduce_axis(axis: u32) -> Vec<QnnParamSpec> {
        vec![
            QnnParamSpec::TensorU32 {
                name: "axes",
                dims: vec![1],
                values: vec![axis],
            },
            QnnParamSpec::ScalarBool {
                name: "keep_dims",
                value: true,
            },
        ]
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: lower.ops,
    })
}
