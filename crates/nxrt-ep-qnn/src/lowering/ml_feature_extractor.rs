//! Static QNN Gather geometry with compile-time or device-checked feature indices.

use nxrt_ep_ops::ml_features::{Extraction, checked_feature_indices, device::check_extractor};
use nxrt_ir::graph_rewrite::InitializerResolver;
use nxrt_ir::{DataType, Graph, Node, checked_expected_bytes};

use super::{
    LoweredQnnOp, LoweredTensor, LoweredUnit, QnnParamSpec, RuntimeCheck, ml_scores::ScoreOps,
    read_initializer_bytes, require_static_dims,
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
            "bind data, Int64 indices, and one output".into(),
        ));
    };
    let dtype = graph.value(*data).dtype();
    let adreno = backend == QnnBackendKind::Gpu
        && runtime.config().gpu.precision == GpuPrecision::UserProvided;
    let data_type = match dtype {
        DataType::Int32 => QNN_DATATYPE_INT_32,
        DataType::Float32 | DataType::Int64 if adreno => {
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
    if graph.value(*indices).dtype() != DataType::Int64 {
        return Err(unsupported("bind Int64 feature indices".into()));
    }
    let constant_indices = graph.is_constant_initializer(*indices);
    if !constant_indices && !adreno {
        return Err(unsupported(
            "runtime index validation requires Adreno in user-provided precision mode; choose that mode or supply immutable Int64 indices".into(),
        ));
    }
    let index_dims = require_static_dims(backend, graph, *indices)?;
    let index_shape: Vec<_> = index_dims.iter().map(|&n| n as usize).collect();
    let index_bytes = checked_expected_bytes(DataType::Int64, &index_shape).ok_or_else(|| {
        unsupported("reduce the index shape to fit QNN's addressable buffer size".into())
    })?;
    let selected = index_bytes / size_of::<i64>();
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
    let (indices, mut ops) = if constant_indices {
        let raw = read_initializer_bytes(graph, *indices, resolver).ok_or_else(|| {
            unsupported(
                "resolve the constant feature index initializer before QNN compilation".into(),
            )
        })?;
        if raw.len() != index_bytes {
            return Err(unsupported(
                "provide one Int64 value per element of the constant index tensor".into(),
            ));
        }
        let bytes = constant_index_bytes(raw, extraction.features, &unsupported)?;
        (
            LoweredTensor::StaticConstant {
                name: format!("{prefix}_indices"),
                data_type: QNN_DATATYPE_INT_32,
                dims: vec![selected],
                quant: QuantEncoding::None,
                bytes,
            },
            Vec::new(),
        )
    } else {
        let features = i32::try_from(extraction.features).map_err(|_| {
            unsupported("reduce the feature width to fit QNN's Int32 Gather range".into())
        })?;
        if u32::try_from(index_bytes).is_err() {
            return Err(unsupported(
                "reduce the index shape to fit QNN's 32-bit input buffer size".into(),
            ));
        }
        runtime_indices(
            node,
            backend,
            LoweredTensor::OnnxValue {
                value_id: *indices,
                data_type: QNN_DATATYPE_INT_64,
                dims: index_dims,
                quant: QuantEncoding::None,
            },
            selected,
            features,
        )
    };
    ops.push(LoweredQnnOp {
        name: format!("{prefix}_gather"),
        qnn_op_type: "Gather",
        inputs: vec![onnx(*data, data_dims), indices],
        outputs: vec![gathered.clone()],
        params: vec![QnnParamSpec::ScalarI32 {
            name: "axis",
            value: axis,
        }],
    });
    if rank_one {
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_add_sample_axis"),
            qnn_op_type: "Reshape",
            inputs: vec![gathered],
            outputs: vec![output],
            params: Vec::new(),
        });
    }

    fn constant_index_bytes(
        raw: &[u8],
        features: usize,
        unsupported: &impl Fn(String) -> QnnError,
    ) -> Result<Vec<u8>> {
        let indices = checked_feature_indices(
            raw.chunks_exact(8)
                .map(|bytes| i64::from_le_bytes(bytes.try_into().expect("8 byte chunk"))),
            features,
        )
        .map_err(|error| unsupported(error.to_string()))?;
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
        Ok(index_bytes)
    }

    fn runtime_indices(
        node: &Node,
        backend: QnnBackendKind,
        indices: LoweredTensor,
        selected: u32,
        features: i32,
    ) -> (LoweredTensor, Vec<LoweredQnnOp>) {
        let wide = QNN_DATATYPE_INT_64;
        let narrow = QNN_DATATYPE_INT_32;
        let mut lower = ScoreOps::new(
            node,
            backend,
            "ml_checked_index",
            QNN_DATATYPE_FLOAT_32,
            selected,
            1,
        );
        let constant = |name, value: i64| LoweredTensor::StaticConstant {
            name: lower.name(name),
            data_type: wide,
            dims: vec![1, 1],
            quant: QuantEncoding::None,
            bytes: value.to_le_bytes().to_vec(),
        };
        let zero = constant("zero", 0);
        let bound = constant("bound", i64::from(features));
        let flat = if indices.dims() == [selected, 1] {
            indices
        } else {
            lower.internal_op("Reshape", vec![indices], wide, 1, Vec::new())
        };
        let below = lower.compare("ElementWiseLess", flat.clone(), zero.clone());
        let above = lower.compare("ElementWiseGreaterEqual", flat.clone(), bound);
        // Replace both invalid ranges before the narrowing cast or the Gather can run.
        let safe_lower = lower.internal_op(
            "ElementWiseSelect",
            vec![below, zero.clone(), flat.clone()],
            wide,
            1,
            Vec::new(),
        );
        let safe = lower.internal_op(
            "ElementWiseSelect",
            vec![above, zero, safe_lower],
            wide,
            1,
            Vec::new(),
        );
        let invalid = lower.compare("ElementWiseNotEqual", flat, safe.clone());
        lower.reject_if_any(
            invalid,
            RuntimeCheck::FeatureIndexOutOfBounds {
                features: features as u32,
            },
        );
        let indices = lower.internal_op("Cast", vec![safe], narrow, 1, Vec::new());
        let gather_indices = lower.internal_shaped(narrow, vec![selected]);
        lower.emit("Reshape", vec![indices], gather_indices.clone(), Vec::new());
        (gather_indices, lower.ops)
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}
