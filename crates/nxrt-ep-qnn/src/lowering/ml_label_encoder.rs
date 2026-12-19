//! Static numeric lookup lowered into QNN comparisons and selections.

use nxrt_ep_ops::label_encoder::NumericTable;
use nxrt_ir::{DataType, Graph, Node};

use super::{LoweredQnnOp, LoweredTensor, LoweredUnit, require_static_dims};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_FLOAT_64, QNN_DATATYPE_INT_16,
    QNN_DATATYPE_INT_32, QNN_DATATYPE_INT_64,
};
use crate::runtime::QnnRuntime;
use crate::shared_context::QuantEncoding;

pub(super) fn matches(node: &Node) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == "LabelEncoder"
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
    let version = graph.effective_opset(node).unwrap_or(0);
    if !(4..=5).contains(&version) || !node.overload.is_empty() {
        return Err(unsupported(
            "requires a standard ML LabelEncoder at opset 4 or 5; run version conversion".into(),
        ));
    }
    let table =
        NumericTable::parse(node, version).map_err(|error| unsupported(error.to_string()))?;
    let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return Err(unsupported("bind one numeric input and output".into()));
    };
    let adreno = backend == QnnBackendKind::Gpu;
    let preserve_float = adreno && runtime.config().gpu.precision == GpuPrecision::UserProvided;
    let supported_dtype = |dtype| match dtype {
        DataType::Int32 => Ok(QNN_DATATYPE_INT_32),
        DataType::Int16 if adreno => Ok(QNN_DATATYPE_INT_16),
        DataType::Int64 if adreno => Ok(QNN_DATATYPE_INT_64),
        DataType::Float32 if preserve_float => Ok(QNN_DATATYPE_FLOAT_32),
        DataType::Float64 if preserve_float => Ok(QNN_DATATYPE_FLOAT_64),
        _ => Err(unsupported(format!(
            "QNN LabelEncoder supports Int32 keys and values, Int16/Int64 on Adreno, and Float32/Float64 on Adreno in user-provided precision mode; choose a provider or precision mode supporting {dtype:?}"
        ))),
    };
    let key_type = supported_dtype(table.key_dtype)?;
    let value_type = supported_dtype(table.output_dtype)?;
    let float_key_range = match table.key_dtype {
        DataType::Float32 => Some((0x7fff_ffff, u64::from(f32::MIN_POSITIVE.to_bits()))),
        DataType::Float64 => Some((0x7fff_ffff_ffff_ffff, f64::MIN_POSITIVE.to_bits())),
        _ => None,
    };
    if let Some((magnitude_mask, first_normal)) = float_key_range {
        if !table.canonical_float {
            return Err(unsupported(format!(
                "bitwise {:?} keys require a provider with raw-bit comparison",
                table.key_dtype
            )));
        }
        // A backend can flush subnormals before floating-point comparison.
        // A flushed input cannot create a hit when neither type of small key is present.
        if table
            .rows
            .iter()
            .any(|&(key, _)| key & magnitude_mask < first_normal)
        {
            return Err(unsupported(format!(
                "{:?} keys contain zero or subnormal values; use a provider with raw-bit numeric lookup to distinguish them without flushing",
                table.key_dtype
            )));
        }
    }
    if graph.value(*input).dtype() != table.key_dtype
        || graph.value(*output).dtype() != table.output_dtype
    {
        return Err(unsupported(
            "bind input and output types that match their LabelEncoder key and value tables".into(),
        ));
    }
    // Each entry expands into two QNN operations. Bound this path to small
    // categorical dictionaries; large dictionaries need indexed table support.
    const MAX_ENTRIES: usize = 32;
    if !(1..=MAX_ENTRIES).contains(&table.rows.len()) {
        return Err(unsupported(format!(
            "QNN comparison-based lookup requires 1..={MAX_ENTRIES} distinct keys, got {}; use an indexed-table provider",
            table.rows.len()
        )));
    }
    let dims = require_static_dims(backend, graph, *input)?;
    if dims.is_empty() || dims.contains(&0) || dims != require_static_dims(backend, graph, *output)?
    {
        return Err(unsupported("requires equal nonempty static input/output shapes; specialize the graph or use a dynamic provider".into()));
    }
    let width = table
        .key_dtype
        .byte_size()
        .max(table.output_dtype.byte_size()) as u32;
    if dims
        .iter()
        .try_fold(width, |n, &dim| n.checked_mul(dim))
        .is_none()
    {
        return Err(unsupported(
            "reduce the input shape to fit QNN's 32-bit lookup buffers".into(),
        ));
    }
    let name = |suffix: &str| format!("qnn_{}_label_{suffix}", node.id().0);
    let constant = |suffix: &str, value: u64, data_type, bytes| LoweredTensor::StaticConstant {
        name: name(suffix),
        data_type,
        dims: vec![1; dims.len()],
        quant: QuantEncoding::None,
        bytes: value.to_le_bytes()[..bytes].to_vec(),
    };
    let input = LoweredTensor::OnnxValue {
        value_id: *input,
        data_type: key_type,
        dims: dims.clone(),
        quant: QuantEncoding::None,
    };
    let internal = |suffix: &str, data_type| LoweredTensor::Internal {
        name: name(suffix),
        data_type,
        dims: dims.clone(),
        quant: QuantEncoding::None,
    };
    let gather_values = value_type != QNN_DATATYPE_INT_32;
    let output = LoweredTensor::OnnxValue {
        value_id: *output,
        data_type: value_type,
        dims: dims.clone(),
        quant: QuantEncoding::None,
    };
    let mut previous = constant(
        "default",
        if gather_values { 0 } else { table.fallback },
        QNN_DATATYPE_INT_32,
        4,
    );
    let mut ops = Vec::with_capacity(table.rows.len() * 2 + usize::from(gather_values));
    let last = table.rows.len() - 1;
    for (i, &(key, value)) in table.rows.iter().enumerate() {
        let equal = internal(&format!("mask_{i}"), QNN_DATATYPE_BOOL_8);
        let selected = if i == last && !gather_values {
            output.clone()
        } else {
            internal(&format!("result_{i}"), QNN_DATATYPE_INT_32)
        };
        let is_nan_key = match table.key_dtype {
            DataType::Float32 => f32::from_bits(key as u32).is_nan(),
            DataType::Float64 => f64::from_bits(key).is_nan(),
            _ => false,
        };
        let rhs = if is_nan_key {
            input.clone()
        } else {
            constant(
                &format!("key_{i}"),
                key,
                key_type,
                table.key_dtype.byte_size(),
            )
        };
        ops.push(LoweredQnnOp {
            name: name(&format!("equal_{i}")),
            qnn_op_type: if is_nan_key {
                "ElementWiseNotEqual"
            } else {
                "ElementWiseEqual"
            },
            params: Vec::new(),
            inputs: vec![input.clone(), rhs],
            outputs: vec![equal.clone()],
        });
        ops.push(LoweredQnnOp {
            name: name(&format!("select_{i}")),
            qnn_op_type: "ElementWiseSelect",
            params: Vec::new(),
            inputs: vec![
                equal,
                constant(
                    &format!("value_{i}"),
                    if gather_values { i as u64 + 1 } else { value },
                    QNN_DATATYPE_INT_32,
                    4,
                ),
                previous,
            ],
            outputs: vec![selected.clone()],
        });
        previous = selected;
    }
    if gather_values {
        // Select an Int32 row number; Gather preserves the original value bits.
        let values = LoweredTensor::StaticConstant {
            name: name("values"),
            data_type: value_type,
            dims: vec![table.rows.len() as u32 + 1],
            quant: QuantEncoding::None,
            bytes: std::iter::once(table.fallback)
                .chain(table.rows.iter().map(|&(_, value)| value))
                .flat_map(|value| {
                    value
                        .to_le_bytes()
                        .into_iter()
                        .take(table.output_dtype.byte_size())
                })
                .collect(),
        };
        ops.push(LoweredQnnOp {
            name: name("gather_values"),
            qnn_op_type: "Gather",
            params: vec![super::QnnParamSpec::ScalarI32 {
                name: "axis",
                value: 0,
            }],
            inputs: vec![values, previous],
            outputs: vec![output],
        });
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}
