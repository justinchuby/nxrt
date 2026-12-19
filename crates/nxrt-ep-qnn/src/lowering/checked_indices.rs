//! Validate Int64 indices on device before issuing an Int32 QNN Gather.

use nxrt_ir::Node;

use super::{LoweredQnnOp, LoweredTensor, RuntimeCheck, ml_scores::ScoreOps};
use crate::config::QnnBackendKind;
use crate::error::{QnnError, Result};
use crate::ffi::{QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_32, QNN_DATATYPE_INT_64};
use crate::shared_context::QuantEncoding;

pub(super) enum IndexContract {
    FeatureAxis,
    Gather,
}

pub(super) fn lower(
    backend: QnnBackendKind,
    node: &Node,
    indices: LoweredTensor,
    extent: u32,
    contract: IndexContract,
) -> Result<(LoweredTensor, Vec<LoweredQnnOp>)> {
    let unsupported = |reason: &str| QnnError::UnsupportedOp {
        backend,
        node: node.name.clone(),
        op_type: node.op_type.clone(),
        domain: node.domain().into(),
        reason: reason.into(),
    };
    let extent = i32::try_from(extent)
        .ok()
        .filter(|&value| value > 0)
        .ok_or_else(|| {
            unsupported("bind a nonempty index axis whose extent fits the QNN Int32 Gather range")
        })?;
    let selected = indices
        .dims()
        .iter()
        .try_fold(8u32, |bytes, &dim| bytes.checked_mul(dim))
        .map(|bytes| bytes / 8)
        .filter(|&count| count > 0)
        .ok_or_else(|| {
            unsupported("bind nonempty Int64 indices within QNN's 32-bit buffer size")
        })?;
    let wide = QNN_DATATYPE_INT_64;
    let narrow = QNN_DATATYPE_INT_32;
    let (lower_bound, result_dims, check) = match contract {
        IndexContract::FeatureAxis => (
            0,
            vec![selected],
            RuntimeCheck::FeatureIndexOutOfBounds {
                features: extent as u32,
            },
        ),
        IndexContract::Gather => (
            -i64::from(extent),
            indices.dims().to_vec(),
            RuntimeCheck::GatherIndexOutOfBounds {
                extent: extent as u32,
            },
        ),
    };

    let mut lower = ScoreOps::new(
        node,
        backend,
        "checked_index",
        QNN_DATATYPE_FLOAT_32,
        selected,
        1,
    );
    let constant = |name, data_type, bytes| LoweredTensor::StaticConstant {
        name: lower.name(name),
        data_type,
        dims: vec![1, 1],
        quant: QuantEncoding::None,
        bytes,
    };
    let zero = constant("zero", wide, 0_i64.to_le_bytes().to_vec());
    let lo = if lower_bound == 0 {
        zero.clone()
    } else {
        constant("lower_bound", wide, lower_bound.to_le_bytes().to_vec())
    };
    let hi = constant(
        "upper_bound",
        wide,
        i64::from(extent).to_le_bytes().to_vec(),
    );
    let wrapping_offsets = matches!(contract, IndexContract::Gather).then(|| {
        (
            constant("wrap_extent", narrow, extent.to_le_bytes().to_vec()),
            constant("no_wrap", narrow, 0_i32.to_le_bytes().to_vec()),
        )
    });
    let flat = if indices.dims() == [selected, 1] {
        indices
    } else {
        lower.internal_op("Reshape", vec![indices], wide, 1, Vec::new())
    };
    let below = lower.compare("ElementWiseLess", flat.clone(), lo);
    let above = lower.compare("ElementWiseGreaterEqual", flat.clone(), hi);
    // Neither Gather nor the narrowing cast ever sees an invalid index.
    let safe_lower = lower.internal_op(
        "ElementWiseSelect",
        vec![below, zero.clone(), flat.clone()],
        wide,
        1,
        Vec::new(),
    );
    let safe = lower.internal_op(
        "ElementWiseSelect",
        vec![above, zero.clone(), safe_lower],
        wide,
        1,
        Vec::new(),
    );
    let invalid = lower.compare("ElementWiseNotEqual", flat, safe.clone());
    lower.reject_if_any(invalid, check);
    let mut indices = lower.internal_op("Cast", vec![safe.clone()], narrow, 1, Vec::new());
    if let Some((extent, zero_offset)) = wrapping_offsets {
        let negative = lower.compare("ElementWiseLess", safe, zero);
        let offset = lower.internal_op(
            "ElementWiseSelect",
            vec![negative, extent, zero_offset],
            narrow,
            1,
            Vec::new(),
        );
        indices = lower.internal_op(
            "ElementWiseAdd",
            vec![indices, offset],
            narrow,
            1,
            Vec::new(),
        );
    }
    if indices.dims() != result_dims {
        let reshaped = lower.internal_shaped(narrow, result_dims);
        lower.emit("Reshape", vec![indices], reshaped.clone(), Vec::new());
        indices = reshaped;
    }
    Ok((indices, lower.ops))
}
