//! Static GroupNormalization with separate statistic and affine precision.

use nxrt_ep_ops::group_normalization::declared_stash_type;
use nxrt_ir::{DataType, Graph, Node};

use super::{LoweredTensor, LoweredUnit, QnnParamSpec, ml_scores::ScoreOps, require_static_dims};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_32};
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
    let opset = graph.effective_opset(node).unwrap_or(0);
    if !(18..=29).contains(&opset)
        || !node.overload.is_empty()
        || node.attributes.keys().any(|key| {
            !matches!(key.as_str(), "num_groups" | "epsilon")
                && !(opset >= 21 && key == "stash_type")
        })
    {
        return Err(unsupported(
            "use the standard GroupNormalization schema at opset 18 through 29".into(),
        ));
    }
    if backend != QnnBackendKind::Gpu
        || runtime.config().gpu.precision != GpuPrecision::UserProvided
    {
        return Err(unsupported("GroupNormalization requires Adreno in user-provided precision mode; choose that mode or a provider preserving the declared stash and affine precision".into()));
    }
    let ([Some(x), Some(scale), Some(bias)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return Err(unsupported("bind X, scale, bias and one output".into()));
    };
    let dtype = graph.value(*x).dtype();
    let data_type = match dtype {
        DataType::Float32 => QNN_DATATYPE_FLOAT_32,
        DataType::Float16 => QNN_DATATYPE_FLOAT_16,
        _ => {
            return Err(unsupported(format!(
                "Adreno GroupNormalization needs Float16 or Float32 tensors, got {dtype:?}"
            )));
        }
    };
    if [*scale, *bias, *y]
        .into_iter()
        .any(|id| graph.value(id).dtype() != dtype)
    {
        return Err(unsupported(format!(
            "bind scale, bias and Y with the same {dtype:?} type as X"
        )));
    }
    let stash = match declared_stash_type(node, opset).map_err(unsupported)? {
        None => data_type,
        Some(1) => QNN_DATATYPE_FLOAT_32,
        Some(10) => QNN_DATATYPE_FLOAT_16,
        Some(stash) => {
            return Err(unsupported(format!(
                "stash_type={stash} is not implemented on Adreno; use FLOAT (1), FLOAT16 (10), or another provider"
            )));
        }
    };
    let groups = node
        .attr("num_groups")
        .and_then(|a| a.as_int())
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n != 0)
        .ok_or_else(|| unsupported("set num_groups to a positive QNN extent".into()))?;
    let epsilon = match node.attr("epsilon") {
        None => 1e-5,
        Some(attr) => attr
            .as_float()
            .ok_or_else(|| unsupported("set epsilon as a FLOAT attribute".into()))?,
    };
    let dims = require_static_dims(backend, graph, *x)?;
    let [batch, channels, spatial @ ..] = dims.as_slice() else {
        return Err(unsupported(
            "bind X with static batch, channel and spatial axes".into(),
        ));
    };
    let per_channel = opset >= 21;
    let affine_channels = if per_channel { *channels } else { groups };
    if spatial.is_empty()
        || dims.contains(&0)
        || !channels.is_multiple_of(groups)
        || require_static_dims(backend, graph, *y)? != dims
        || require_static_dims(backend, graph, *scale)? != [affine_channels]
        || require_static_dims(backend, graph, *bias)? != [affine_channels]
    {
        return Err(unsupported(format!(
            "bind nonempty X with channels divisible by {groups}, Y shaped like X, and scale/bias vectors of length {affine_channels}"
        )));
    }
    let Some(spatial) = spatial.iter().try_fold(1u32, |n, &dim| n.checked_mul(dim)) else {
        return Err(unsupported(
            "flattened spatial extent exceeds QNN limits; reduce the input shape".into(),
        ));
    };
    let stash_bytes = if stash == QNN_DATATYPE_FLOAT_32 { 4 } else { 2 };
    if batch
        .checked_mul(*channels)
        .and_then(|n| n.checked_mul(spatial))
        .and_then(|n| n.checked_mul(stash_bytes.max(dtype.byte_size() as u32)))
        .is_none()
    {
        return Err(unsupported(
            "reduce the input shape to fit QNN's 32-bit data and stash buffers".into(),
        ));
    }
    let group_shape = vec![*batch, groups, (*channels / groups) * spatial];
    let stat_shape = vec![*batch, groups, 1];
    let affine_shape = vec![
        *batch,
        affine_channels,
        (*channels / affine_channels) * spatial,
    ];
    let mut lower = ScoreOps::new(node, backend, "group_norm", stash, *batch, groups);
    let tensor = |value_id, dims| LoweredTensor::OnnxValue {
        value_id,
        data_type,
        dims,
        quant: QuantEncoding::None,
    };
    let x = tensor(*x, dims.clone());
    let scale = tensor(*scale, vec![affine_channels]);
    let bias = tensor(*bias, vec![affine_channels]);
    let output = tensor(*y, dims);
    let mut stage = |op, inputs: Vec<LoweredTensor>, dt, shape: &[u32], params| {
        let output = lower.internal_shaped(dt, shape.to_vec());
        lower.emit(op, inputs, output.clone(), params);
        output
    };
    let grouped = stage("Reshape", vec![x], data_type, &group_shape, Vec::new());
    let grouped = if stash == data_type {
        grouped
    } else {
        stage("Cast", vec![grouped], stash, &group_shape, Vec::new())
    };
    let reduction_axis = || {
        vec![
            QnnParamSpec::TensorU32 {
                name: "axes",
                dims: vec![1],
                values: vec![2],
            },
            QnnParamSpec::ScalarBool {
                name: "keep_dims",
                value: true,
            },
        ]
    };
    let mean = stage(
        "ReduceMean",
        vec![grouped.clone()],
        stash,
        &stat_shape,
        reduction_axis(),
    );
    let centered = stage(
        "ElementWiseSubtract",
        vec![grouped.clone(), mean.clone()],
        stash,
        &group_shape,
        Vec::new(),
    );
    let variance = if stash == QNN_DATATYPE_FLOAT_16 {
        // Stage boundaries retain HALF rounding, including the two square terms.
        let squares = stage(
            "ElementWiseMultiply",
            vec![grouped.clone(), grouped],
            stash,
            &group_shape,
            Vec::new(),
        );
        let mean_of_squares = stage(
            "ReduceMean",
            vec![squares],
            stash,
            &stat_shape,
            reduction_axis(),
        );
        let square_of_mean = stage(
            "ElementWiseMultiply",
            vec![mean.clone(), mean],
            stash,
            &stat_shape,
            Vec::new(),
        );
        stage(
            "ElementWiseSubtract",
            vec![mean_of_squares, square_of_mean],
            stash,
            &stat_shape,
            Vec::new(),
        )
    } else {
        let squares = stage(
            "ElementWiseMultiply",
            vec![centered.clone(), centered.clone()],
            stash,
            &group_shape,
            Vec::new(),
        );
        stage(
            "ReduceMean",
            vec![squares],
            stash,
            &stat_shape,
            reduction_axis(),
        )
    };
    let epsilon = LoweredTensor::StaticConstant {
        name: format!("qnn_{}_group_norm_epsilon", node.id().0),
        data_type: stash,
        dims: vec![1, 1, 1],
        quant: QuantEncoding::None,
        bytes: if stash == QNN_DATATYPE_FLOAT_16 {
            half::f16::from_f32(epsilon).to_le_bytes().to_vec()
        } else {
            epsilon.to_le_bytes().to_vec()
        },
    };
    let stabilized = stage(
        "ElementWiseAdd",
        vec![variance, epsilon],
        stash,
        &stat_shape,
        Vec::new(),
    );
    let std = stage(
        "ElementWiseSquareRoot",
        vec![stabilized],
        stash,
        &stat_shape,
        Vec::new(),
    );
    let normalized = stage(
        "ElementWiseDivide",
        vec![centered, std],
        stash,
        &group_shape,
        Vec::new(),
    );
    let normalized = if stash == data_type {
        normalized
    } else {
        stage(
            "Cast",
            vec![normalized],
            data_type,
            &group_shape,
            Vec::new(),
        )
    };
    let normalized = stage(
        "Reshape",
        vec![normalized],
        data_type,
        &affine_shape,
        Vec::new(),
    );
    let param_shape = [1, affine_channels, 1];
    let scale = stage("Reshape", vec![scale], data_type, &param_shape, Vec::new());
    let bias = stage("Reshape", vec![bias], data_type, &param_shape, Vec::new());
    let scaled = stage(
        "ElementWiseMultiply",
        vec![normalized, scale],
        data_type,
        &affine_shape,
        Vec::new(),
    );
    let shifted = stage(
        "ElementWiseAdd",
        vec![scaled, bias],
        data_type,
        &affine_shape,
        Vec::new(),
    );
    lower.emit("Reshape", vec![shifted], output, Vec::new());
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: lower.ops,
    })
}
