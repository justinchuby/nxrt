use nxrt_ep_api::{EpError, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId};

/// Check shape-preserving kernel bindings before either provider launches.
pub(crate) fn validate_unary(
    op: &str,
    input: &TensorView<'_>,
    output: &mut TensorMut<'_>,
    device: DeviceId,
    input_dtype: DataType,
    output_dtype: DataType,
) -> Result<usize> {
    if input.shape != output.shape {
        return Err(EpError::KernelFailed(format!(
            "{op}: bind contiguous {input_dtype:?} input and {output_dtype:?} output with the same shape on {device:?}"
        )));
    }
    validate_bindings(op, input, output, device, input_dtype, output_dtype)
}

/// Check device storage and typed views independently of the output shape rule.
pub(crate) fn validate_bindings(
    op: &str,
    input: &TensorView<'_>,
    output: &mut TensorMut<'_>,
    device: DeviceId,
    input_dtype: DataType,
    output_dtype: DataType,
) -> Result<usize> {
    let error = |detail| EpError::KernelFailed(format!("{op}: {detail}"));
    let in_width = input_dtype.byte_size();
    let out_width = output_dtype.byte_size();
    if !matches!(in_width, 2 | 4 | 8)
        || !matches!(out_width, 2 | 4 | 8)
        || input.is_absent()
        || output.is_absent()
        || input.device != device
        || output.device != device
        || input.dtype != input_dtype
        || output.dtype != output_dtype
        || !input.is_contiguous()
        || !output.is_contiguous()
    {
        return Err(EpError::KernelFailed(format!(
            "{op}: bind contiguous {input_dtype:?} input and {output_dtype:?} output on {device:?}"
        )));
    }
    let elements = input.validate()?;
    let out_elements = output.validate()?;
    let src = input.data_ptr::<u8>().addr();
    let dst = output.data_ptr_mut::<u8>().addr();
    let overlap = elements != 0
        && out_elements != 0
        && if src <= dst {
            dst - src < input.byte_size()
        } else {
            src - dst < output.byte_size()
        };
    if overlap
        || (elements != 0 && !src.is_multiple_of(in_width))
        || (out_elements != 0 && !dst.is_multiple_of(out_width))
    {
        return Err(error(
            "bind disjoint, element-aligned input and output storage",
        ));
    }
    Ok(elements)
}
