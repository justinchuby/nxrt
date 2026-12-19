//! Lower ArrayFeatureExtractor when the selected features are proven at compile time.

use nxrt_ep_ops::ml_features::{Extraction, checked_feature_indices, device::check_extractor};
use nxrt_ir::graph_rewrite::InitializerResolver;
use nxrt_ir::{DataType, Graph, Node, checked_expected_bytes};

use super::{
    LoweredQnnOp, LoweredTensor, LoweredUnit, QnnParamSpec, read_initializer_bytes,
    require_static_dims,
};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_32, QNN_DATATYPE_INT_64};
use crate::runtime::QnnRuntime;
use crate::shared_context::QuantEncoding;

pub(super) fn lower(
    runtime: &QnnRuntime,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let backend = runtime.backend();
    let unsupported = |reason: String| QnnError::UnsupportedOp {
        backend,
        node: node.name.clone(),
        op_type: node.op_type.clone(),
        domain: node.domain().into(),
        reason,
    };
    check_extractor(node, graph.effective_opset(node).unwrap_or(0))
        .map_err(|error| unsupported(error.to_string()))?;
    let ([Some(data), Some(indices)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return Err(unsupported(
            "bind data, constant Int64 indices, and one output".into(),
        ));
    };
    let dtype = graph.value(*data).dtype();
    let data_type = match dtype {
        DataType::Int32 => QNN_DATATYPE_INT_32,
        DataType::Float32 | DataType::Int64
            if backend == QnnBackendKind::Gpu
                && runtime.config().gpu.precision == GpuPrecision::UserProvided =>
        {
            if dtype == DataType::Int64 {
                QNN_DATATYPE_INT_64
            } else {
                QNN_DATATYPE_FLOAT_32
            }
        }
        _ => {
            return Err(unsupported(format!(
                "QNN supports Int32 feature data or Float32/Int64 on Adreno in user-provided precision mode; choose a provider that preserves the input bits for {dtype:?}"
            )));
        }
    };
    if graph.value(*indices).dtype() != DataType::Int64 || !graph.is_constant_initializer(*indices)
    {
        return Err(unsupported(
            "bind immutable Int64 indices so QNN can prove their bounds at compile time; choose a provider with runtime index validation for dynamic indices".into(),
        ));
    }
    let index_dims: Vec<_> = require_static_dims(backend, graph, *indices)?
        .into_iter()
        .map(|n| n as usize)
        .collect();
    let raw = read_initializer_bytes(graph, *indices, resolver).ok_or_else(|| {
        unsupported("resolve the constant feature index initializer before QNN compilation".into())
    })?;
    if checked_expected_bytes(DataType::Int64, &index_dims) != Some(raw.len()) {
        return Err(unsupported(
            "provide one Int64 value per element of the constant index tensor".into(),
        ));
    }
    let selected = raw.len() / size_of::<i64>();
    let data_dims = require_static_dims(backend, graph, *data)?;
    let output_dims = require_static_dims(backend, graph, *output)?;
    let input_shape: Vec<_> = data_dims.iter().map(|&n| n as usize).collect();
    let extraction =
        Extraction::new(&input_shape, selected).map_err(|error| unsupported(error.to_string()))?;
    if graph.value(*output).dtype() != dtype
        || !output_dims
            .iter()
            .map(|&n| n as usize)
            .eq(extraction.output_shape.iter().copied())
    {
        return Err(unsupported(format!(
            "bind {dtype:?} output with shape {:?}, got {:?} {output_dims:?}",
            extraction.output_shape,
            graph.value(*output).dtype()
        )));
    }
    let indices = checked_feature_indices(
        raw.chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().expect("8 byte chunk"))),
        extraction.features,
    )
    .map_err(|error| unsupported(error.to_string()))?;
    if data_dims.contains(&0) || selected == 0 {
        return Err(unsupported("QNN feature extraction requires nonempty data and indices; use a provider supporting empty tensors".into()));
    }
    if [&data_dims, &output_dims].into_iter().any(|dims| {
        dims.iter()
            .try_fold(dtype.byte_size() as u32, |n, &dim| n.checked_mul(dim))
            .is_none()
    }) {
        return Err(unsupported(
            "reduce the feature input or selection to fit QNN's 32-bit buffer sizes".into(),
        ));
    }
    let selected = u32::try_from(selected)
        .map_err(|_| unsupported("reduce the number of indices to fit a QNN extent".into()))?;
    let mut index_bytes = Vec::new();
    index_bytes
        .try_reserve_exact(raw.len() / 2)
        .map_err(|error| {
            unsupported(format!(
                "cannot encode the QNN index table; reduce the number of indices: {error}"
            ))
        })?;
    for index in indices {
        let index = i32::try_from(index).map_err(|_| {
            unsupported(format!(
                "feature index {index} exceeds QNN's Int32 Gather range"
            ))
        })?;
        index_bytes.extend_from_slice(&index.to_le_bytes());
    }
    let axis = i32::try_from(data_dims.len() - 1)
        .map_err(|_| unsupported("feature axis exceeds QNN's Gather axis range".into()))?;
    let prefix = format!("qnn_{}_ml_extract", node.id().0);
    let rank_one = data_dims.len() == 1;
    let onnx = |value_id, dims| LoweredTensor::OnnxValue {
        value_id,
        data_type,
        dims,
        quant: QuantEncoding::None,
    };
    let output = onnx(*output, output_dims);
    let gathered = if rank_one {
        LoweredTensor::Internal {
            name: format!("{prefix}_flat"),
            data_type,
            dims: vec![selected],
            quant: QuantEncoding::None,
        }
    } else {
        output.clone()
    };
    let mut ops = vec![LoweredQnnOp {
        name: format!("{prefix}_gather"),
        qnn_op_type: "Gather",
        inputs: vec![
            onnx(*data, data_dims),
            LoweredTensor::StaticConstant {
                name: format!("{prefix}_indices"),
                data_type: QNN_DATATYPE_INT_32,
                dims: vec![selected],
                quant: QuantEncoding::None,
                bytes: index_bytes,
            },
        ],
        outputs: vec![gathered.clone()],
        params: vec![QnnParamSpec::ScalarI32 {
            name: "axis",
            value: axis,
        }],
    }];
    if rank_one {
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_add_sample_axis"),
            qnn_op_type: "Reshape",
            inputs: vec![gathered],
            outputs: vec![output],
            params: Vec::new(),
        });
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}
