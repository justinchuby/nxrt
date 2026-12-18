//! An exact integer lookup lowered into QNN comparisons and selections.

use nxrt_ep_ops::label_encoder::NumericTable;
use nxrt_ir::{DataType, Graph, Node};

use super::{LoweredQnnOp, LoweredTensor, LoweredUnit, require_static_dims};
use crate::config::QnnBackendKind;
use crate::error::{QnnError, Result};
use crate::ffi::{QNN_DATATYPE_BOOL_8, QNN_DATATYPE_INT_32};
use crate::shared_context::QuantEncoding;

pub(super) fn lower(backend: QnnBackendKind, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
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
    if [
        table.key_dtype,
        table.output_dtype,
        graph.value(*input).dtype(),
        graph.value(*output).dtype(),
    ] != [DataType::Int32; 4]
    {
        return Err(unsupported(
            "QNN lookup requires INT32 input, keys, values and output; select a provider supporting other lookup dtypes"
                .into(),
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
    let name = |suffix: &str| format!("qnn_{}_label_{suffix}", node.id().0);
    let constant = |suffix: &str, value: u64| LoweredTensor::StaticConstant {
        name: name(suffix),
        data_type: QNN_DATATYPE_INT_32,
        dims: vec![1; dims.len()],
        quant: QuantEncoding::None,
        bytes: (value as u32).to_le_bytes().to_vec(),
    };
    let input = LoweredTensor::OnnxValue {
        value_id: *input,
        data_type: QNN_DATATYPE_INT_32,
        dims: dims.clone(),
        quant: QuantEncoding::None,
    };
    let internal = |suffix: &str, data_type| LoweredTensor::Internal {
        name: name(suffix),
        data_type,
        dims: dims.clone(),
        quant: QuantEncoding::None,
    };
    let mut previous = constant("default", table.fallback);
    let mut ops = Vec::with_capacity(table.rows.len() * 2);
    let last = table.rows.len() - 1;
    for (i, (key, value)) in table.rows.into_iter().enumerate() {
        let equal = internal(&format!("mask_{i}"), QNN_DATATYPE_BOOL_8);
        let selected = if i == last {
            LoweredTensor::OnnxValue {
                value_id: *output,
                data_type: QNN_DATATYPE_INT_32,
                dims: dims.clone(),
                quant: QuantEncoding::None,
            }
        } else {
            internal(&format!("result_{i}"), QNN_DATATYPE_INT_32)
        };
        ops.push(LoweredQnnOp {
            name: name(&format!("equal_{i}")),
            qnn_op_type: "ElementWiseEqual",
            params: Vec::new(),
            inputs: vec![input.clone(), constant(&format!("key_{i}"), key)],
            outputs: vec![equal.clone()],
        });
        ops.push(LoweredQnnOp {
            name: name(&format!("select_{i}")),
            qnn_op_type: "ElementWiseSelect",
            params: Vec::new(),
            inputs: vec![equal, constant(&format!("value_{i}"), value), previous],
            outputs: vec![selected.clone()],
        });
        previous = selected;
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}
