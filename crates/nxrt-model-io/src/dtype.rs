//! The canonical ONNX dtype lives in IR. Workflow storage explicitly admits
//! its existing fixed-width subset; having an enum variant does not add support.
use crate::{ModelIoError, Result};
pub use nxrt_ir::DataType;
pub fn require_workflow_dtype(dtype: DataType) -> Result<()> {
    if matches!(
        dtype,
        DataType::Float32
            | DataType::Float16
            | DataType::BFloat16
            | DataType::Float8E4M3FN
            | DataType::Float8E5M2
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::Uint8
            | DataType::Uint16
            | DataType::Uint32
            | DataType::Uint64
            | DataType::Bool
    ) {
        Ok(())
    } else {
        Err(ModelIoError::InvalidArgument(format!(
            "workflow tensor storage does not support {dtype:?}; use a supported fixed-width workflow tensor type or an explicit backend conversion"
        )))
    }
}

/// Resolve the actual numeric Value carrier independently of tensor geometry.
/// Shared by runtime validation and opt-in portable participant admission.
pub fn workflow_value_dtype(name: &str, dtype: &str) -> Result<DataType> {
    Ok(match dtype {
        "float32" | "fp32" => DataType::Float32,
        "float16" | "fp16" => DataType::Float16,
        "bfloat16" | "bf16" => DataType::BFloat16,
        // FP8 state and activations are ordinary 1-byte ORT tensors. Whether a
        // kernel can COMPUTE on them is an execution-provider question answered
        // at binding time; refusing to carry the value here would turn a
        // capability gap into a false schema error.
        "float8_e4m3fn" | "fp8_e4m3fn" | "float8_e4m3" | "fp8_e4m3" => DataType::Float8E4M3FN,
        "float8_e5m2" | "fp8_e5m2" => DataType::Float8E5M2,
        "int64" => DataType::Int64,
        "int32" => DataType::Int32,
        "int16" => DataType::Int16,
        "int8" => DataType::Int8,
        "uint64" => DataType::Uint64,
        "uint32" => DataType::Uint32,
        "uint16" => DataType::Uint16,
        "uint8" => DataType::Uint8,
        "bool" => DataType::Bool,
        dtype => {
            return Err(ModelIoError::InvalidArgument(format!(
                "workflow value '{name}' uses unsupported dtype '{dtype}'; use an explicitly supported numeric Value ABI dtype or implement its complete carrier"
            )));
        }
    })
}
