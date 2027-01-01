use super::*;

pub(super) fn kernel_failure_status(
    error: nxrt_ep_api::EpError,
    input_rejected: &mut bool,
) -> ort::OrtStatusPtr {
    *input_rejected = matches!(error, nxrt_ep_api::EpError::InvalidTensorData { .. });
    let message = format!("Compute: kernel execution failed: {error}");
    if *input_rejected {
        crate::status::invalid_arg_status(&message)
    } else {
        fail_status(&message)
    }
}

pub(super) fn run_kernel_sized(
    exported: &ExportedComputeInfo,
    kernel: &dyn Kernel,
    inputs: &[TensorView<'_>],
    requested_outputs: &[bool],
    declared_dtypes: &[DataType],
    context: &str,
    workspace: Option<WorkspaceView>,
) -> Result<Vec<Option<KernelSizedOutput>>, String> {
    if kernel.kernel_sized_output_policy() != KernelSizedOutputPolicy::HostOwned {
        return Err(format!(
            "{context}: host-owned kernel-sized dispatch received policy {:?}",
            kernel.kernel_sized_output_policy()
        ));
    }
    if !exported.host_accessible || exported.device_staging.is_some() {
        return Err(format!(
            "{context}: kernel-sized outputs are host-only, but this EP uses device-resident \
             tensors; place this node on a host EP (implicit D2H payload copies are not allowed)"
        ));
    }
    if let Some((slot, input)) = inputs
        .iter()
        .enumerate()
        .find(|(_, input)| !input.is_absent() && !input.device.is_host_accessible())
    {
        return Err(format!(
            "{context}: kernel-sized outputs are host-only, but input slot {slot} is on {:?}; \
             place this node on a host EP",
            input.device
        ));
    }
    if !kernel.has_kernel_sized_outputs() {
        return Err(format!(
            "{context}: shape strategy requires kernel-sized outputs, but the kernel did not opt in"
        ));
    }
    if requested_outputs.len() != declared_dtypes.len() {
        return Err(format!(
            "{context}: output metadata mismatch: {} requested slots but {} declared dtypes",
            requested_outputs.len(),
            declared_dtypes.len()
        ));
    }

    let outputs = kernel
        .execute_kernel_sized(
            inputs,
            requested_outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
        )
        .map_err(|error| format!("{context}: kernel-sized execution failed: {error}"))?;
    validate_kernel_sized_outputs(&outputs, requested_outputs, declared_dtypes, context)?;
    Ok(outputs)
}

pub(super) fn run_device_kernel_sized(
    kernel: &dyn Kernel,
    inputs: &[TensorView<'_>],
    requested_outputs: &[bool],
    declared_dtypes: &[DataType],
    workspace: Option<WorkspaceView>,
    context: &str,
) -> Result<Vec<Option<KernelSizedOutputMetadata>>, String> {
    if !kernel.has_kernel_sized_outputs()
        || kernel.kernel_sized_output_policy() != KernelSizedOutputPolicy::DeviceWorkspace
    {
        return Err(format!(
            "{context}: device-workspace shape strategy requires an explicitly opted-in device \
             policy"
        ));
    }
    if requested_outputs.len() != declared_dtypes.len() {
        return Err(format!(
            "{context}: output metadata mismatch: {} requested slots but {} declared dtypes",
            requested_outputs.len(),
            declared_dtypes.len()
        ));
    }
    let outputs = kernel
        .prepare_kernel_sized_device(
            inputs,
            requested_outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
        )
        .map_err(|error| format!("{context}: device metadata phase failed: {error}"))?;
    validate_kernel_sized_metadata(&outputs, requested_outputs, declared_dtypes, context)?;
    Ok(outputs)
}

pub(super) fn validate_kernel_sized_metadata(
    outputs: &[Option<KernelSizedOutputMetadata>],
    requested_outputs: &[bool],
    declared_dtypes: &[DataType],
    context: &str,
) -> Result<(), String> {
    if outputs.len() != requested_outputs.len() {
        return Err(format!(
            "{context}: kernel-sized metadata count mismatch: kernel returned {}, node has {} slots",
            outputs.len(),
            requested_outputs.len()
        ));
    }
    for (slot, ((output, &requested), &declared_dtype)) in outputs
        .iter()
        .zip(requested_outputs)
        .zip(declared_dtypes)
        .enumerate()
    {
        match (requested, output) {
            (false, None) => continue,
            (false, Some(_)) => {
                return Err(format!(
                    "{context}: absent output slot {slot} unexpectedly returned device metadata"
                ));
            }
            (true, None) => {
                return Err(format!(
                    "{context}: present output slot {slot} returned no device metadata"
                ));
            }
            (true, Some(output)) => {
                if output.dtype != declared_dtype {
                    return Err(format!(
                        "{context}: kernel-sized output slot {slot} returned dtype {:?}, but the \
                         graph declares {:?}",
                        output.dtype, declared_dtype
                    ));
                }
                if output.dtype == DataType::Undefined || output.dtype.byte_size() == 0 {
                    return Err(format!(
                        "{context}: kernel-sized output slot {slot} has unsupported dtype {:?}",
                        output.dtype
                    ));
                }
                output.shape.iter().try_fold(1usize, |product, &extent| {
                    if extent > i64::MAX as usize {
                        return Err(format!(
                            "{context}: kernel-sized output slot {slot} extent {extent} exceeds \
                             ORT's i64 shape range"
                        ));
                    }
                    product.checked_mul(extent).ok_or_else(|| {
                        format!(
                            "{context}: kernel-sized output slot {slot} shape {:?} overflows usize",
                            output.shape
                        )
                    })
                })?;
            }
        }
    }
    Ok(())
}

pub(super) fn materialize_kernel_sized(
    output: &mut crate::kernel_ctx::OwnedOutput,
    value: &KernelSizedOutput,
    slot: usize,
) -> Result<(), String> {
    if output.dtype != value.dtype || output.shape.as_slice() != value.shape.as_slice() {
        return Err(format!(
            "kernel-sized output slot {slot} allocation mismatch: ORT returned {:?}{:?}, \
             requested {:?}{:?}",
            output.dtype, output.shape, value.dtype, value.shape
        ));
    }
    if !value.bytes.is_empty() {
        if output.data_ptr.is_null() {
            return Err(format!(
                "kernel-sized output slot {slot} allocation returned a null data pointer for {} \
                 bytes",
                value.bytes.len()
            ));
        }
        // SAFETY: validation proved the source byte length equals the complete
        // tensor byte length, and ORT allocated that exact shape and dtype.
        unsafe {
            std::ptr::copy_nonoverlapping(
                value.bytes.as_ptr(),
                output.data_ptr.cast::<u8>(),
                value.bytes.len(),
            );
        }
    }
    #[cfg(test)]
    KERNEL_SIZED_MATERIALIZATION_COPIES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}
