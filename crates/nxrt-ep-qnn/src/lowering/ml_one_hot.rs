//! Lower exact integer one-hot membership to a broadcast QNN comparison.

use nxrt_ep_ops::one_hot_encoder::device::NumericSpec;
use nxrt_ir::{DataType, Graph, Node};

use super::{LoweredTensor, LoweredUnit, ml_scores::ScoreOps, require_static_dims};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_32};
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
    if spec.requires_status() {
        return Err(unsupported(
            "zeros=0 requires runtime reporting of unknown categories; use a provider that reports category errors".into(),
        ));
    }
    let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return Err(unsupported(
            "bind one Int32 input and one Float32 output".into(),
        ));
    };
    if graph.value(*input).dtype() != DataType::Int32 {
        return Err(unsupported(
            "exact QNN OneHotEncoder comparisons require Int32 keys; use a provider supporting the input dtype".into(),
        ));
    }
    if backend != QnnBackendKind::Gpu
        || runtime.config().gpu.precision != GpuPrecision::UserProvided
    {
        return Err(unsupported(
            "Int32 comparison with Float32 output requires Adreno in user-provided precision mode; choose that mode or another provider".into(),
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
            "bind a nonempty static Int32 input and a Float32 output shaped as the input plus the category count".into(),
        ));
    }
    let rows = input_dims
        .iter()
        .try_fold(1u32, |n, &dim| n.checked_mul(dim))
        .filter(|&n| {
            n.checked_mul(width)
                .and_then(|n| n.checked_mul(4))
                .is_some()
        })
        .ok_or_else(|| {
            unsupported(
                "reduce the input or category count to fit QNN's 32-bit buffer sizes".into(),
            )
        })?;

    let mut lower = ScoreOps::new(node, backend, "one_hot", QNN_DATATYPE_FLOAT_32, rows, width);
    let mut keys = vec![0i32; width as usize];
    let mut active = vec![0.0; width as usize];
    // Columns that cannot match (earlier duplicates or non-Int32 keys) always emit zero.
    for (key, index) in spec.winning_columns() {
        if let Ok(key) = i32::try_from(key) {
            keys[index] = key;
            active[index] = 1.0;
        }
    }
    let keys = LoweredTensor::StaticConstant {
        name: lower.name("keys"),
        data_type: QNN_DATATYPE_INT_32,
        dims: vec![1, width],
        quant: QuantEncoding::None,
        bytes: keys.into_iter().flat_map(i32::to_le_bytes).collect(),
    };
    let active = lower.constant("active".into(), width, active);
    let zero = lower.constant("zero".into(), 1, [0.0]);
    let x = LoweredTensor::OnnxValue {
        value_id: *input,
        data_type: QNN_DATATYPE_INT_32,
        dims: input_dims,
        quant: QuantEncoding::None,
    };
    let x = if x.dims() == [rows, 1] {
        x
    } else {
        lower.internal_op("Reshape", vec![x], QNN_DATATYPE_INT_32, 1, Vec::new())
    };
    let matches = lower.internal_op(
        "ElementWiseEqual",
        vec![x, keys],
        QNN_DATATYPE_BOOL_8,
        width,
        Vec::new(),
    );
    let output = LoweredTensor::OnnxValue {
        value_id: *output,
        data_type: QNN_DATATYPE_FLOAT_32,
        dims: output_dims,
        quant: QuantEncoding::None,
    };
    let select = vec![matches, active, zero];
    if output.dims() == [rows, width] {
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
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: lower.ops,
    })
}
