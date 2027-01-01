use super::*;

pub(super) fn checked_tensor_storage_bytes(
    shape: &[i64],
    dtype: ort::ONNXTensorElementDataType,
) -> Option<usize> {
    let count = shape.iter().try_fold(1usize, |acc, &d| {
        usize::try_from(d).ok().and_then(|dim| acc.checked_mul(dim))
    })?;
    nxrt_ir::DataType::from_onnx(dtype as i32)?.checked_storage_bytes(count)
}

pub(crate) fn checked_i32_tensor_storage_bytes(shape: &[i32], dtype: u32) -> Option<usize> {
    let count = shape.iter().try_fold(1usize, |acc, &d| {
        usize::try_from(d).ok().and_then(|dim| acc.checked_mul(dim))
    })?;
    nxrt_ir::DataType::from_onnx(dtype as i32)?.checked_storage_bytes(count)
}

/// Read a ctx input's `(data ptr, shape, dtype)` directly from the kernel context (no
/// `TranslationContext` needed — used by the compiled-decode path).
pub(crate) fn ort_status(
    api: &ort::OrtApi,
    status: *mut ort::OrtStatus,
    operation: &str,
) -> Result<(), MlxError> {
    if status.is_null() {
        return Ok(());
    }
    unsafe {
        let detail = std::ffi::CStr::from_ptr((api.GetErrorMessage.unwrap())(status))
            .to_string_lossy()
            .into_owned();
        (api.ReleaseStatus.unwrap())(status);
        Err(format!("MLX: {operation} failed: {detail}"))
    }
}

pub(crate) fn read_ort_tensor_metadata(
    api: &ort::OrtApi,
    value: *const ort::OrtValue,
) -> Result<(Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
    unsafe {
        let mut info = std::ptr::null_mut();
        let result = ort_status(
            api,
            (api.GetTensorTypeAndShape.unwrap())(value, &mut info),
            "GetTensorTypeAndShape",
        )
        .and_then(|()| {
            if info.is_null() {
                return Err("MLX: ORT returned null tensor metadata".into());
            }
            let mut rank = 0;
            ort_status(
                api,
                (api.GetDimensionsCount.unwrap())(info, &mut rank),
                "GetDimensionsCount",
            )?;
            let mut shape = vec![0; rank];
            ort_status(
                api,
                (api.GetDimensions.unwrap())(info, shape.as_mut_ptr(), rank),
                "GetDimensions",
            )?;
            let mut dtype = 0;
            ort_status(
                api,
                (api.GetTensorElementType.unwrap())(info, &mut dtype),
                "GetTensorElementType",
            )?;
            Ok((shape, dtype))
        });
        if !info.is_null() {
            (api.ReleaseTensorTypeAndShapeInfo.unwrap())(info);
        }
        result
    }
}

pub(super) fn read_ort_tensor_raw(
    api: &ort::OrtApi,
    value: *const ort::OrtValue,
) -> Result<(*const c_void, Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
    let (shape, dtype) = read_ort_tensor_metadata(api, value)?;
    if let Some(data) = crate::device::host_data(api, value)? {
        return Ok((data, shape, dtype));
    }
    let mut data = std::ptr::null();
    ort_status(
        api,
        unsafe { (api.GetTensorData.unwrap())(value, &mut data) },
        "GetTensorData",
    )?;
    if !shape.contains(&0) && data.is_null() {
        return Err("MLX: ORT returned null data for a nonempty tensor".into());
    }
    Ok((data, shape, dtype))
}

pub(crate) fn read_ctx_input_value(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    index: usize,
) -> Result<*const ort::OrtValue, MlxError> {
    unsafe {
        let api = &*ort_api;
        let mut val: *const ort::OrtValue = std::ptr::null();
        ort_status(
            api,
            (api.KernelContext_GetInput.unwrap())(kctx, index, &mut val),
            "KernelContext_GetInput",
        )?;
        if val.is_null() {
            return Err(format!(
                "MLX: KernelContext_GetInput({index}) returned no value"
            ));
        }
        Ok(val)
    }
}

pub(crate) fn read_ctx_input_metadata(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    index: usize,
) -> Result<(Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
    let value = read_ctx_input_value(ort_api, kctx, index)?;
    read_ort_tensor_metadata(unsafe { &*ort_api }, value)
}

pub(crate) fn publish_device_output(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    output: &OutRef,
    array: &Array,
) -> Result<bool, MlxError> {
    if !crate::device::enabled() {
        return Ok(false);
    }
    let api = unsafe { &*ort_api };
    let shape = array.shape();
    let mut value = std::ptr::null_mut();
    ort_status(
        api,
        unsafe {
            (api.KernelContext_GetOutput.unwrap())(
                kctx,
                output.ctx_index,
                shape.as_ptr(),
                shape.len(),
                &mut value,
            )
        },
        "KernelContext_GetOutput for device tensor",
    )?;
    if value.is_null() {
        return Err("MLX: ORT returned no requested device output; check output bindings".into());
    }
    crate::device::assign(api, value, array)
}

pub(crate) fn read_ctx_input_raw(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    index: usize,
) -> Result<(*const c_void, Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
    let value = read_ctx_input_value(ort_api, kctx, index)?;
    read_ort_tensor_raw(unsafe { &*ort_api }, value)
}

/// Allocate the ORT output tensor matching `arr`'s shape and return its mutable host pointer,
/// shape, and byte length without evaluating `arr` or copying data yet.
pub(crate) fn prepare_ort_output_buffer(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    o: &OutRef,
    arr: &Array,
) -> Result<(*mut c_void, Vec<i64>, usize), MlxError> {
    let shape = arr.shape();
    let count: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|dim| acc.checked_mul(dim))
        })
        .ok_or_else(|| {
            format!(
                "MLX: output {} shape {shape:?} overflows element count",
                o.name
            )
        })?;
    let byte_len = count.checked_mul(arr.itemsize()).ok_or_else(|| {
        format!(
            "MLX: output {} shape {shape:?} overflows byte length",
            o.name
        )
    })?;
    let dst = host_output_pointer(ort_api, kctx, o.ctx_index, &shape, byte_len)?;
    Ok((dst, shape, byte_len))
}

pub(crate) fn host_output_pointer(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    index: usize,
    shape: &[i64],
    byte_len: usize,
) -> Result<*mut c_void, MlxError> {
    unsafe {
        let api = &*ort_api;
        let mut out: *mut ort::OrtValue = std::ptr::null_mut();
        ort_status(
            api,
            (api.KernelContext_GetOutput.unwrap())(
                kctx,
                index,
                shape.as_ptr(),
                shape.len(),
                &mut out,
            ),
            "KernelContext_GetOutput",
        )?;
        if out.is_null() {
            return Err(format!(
                "MLX: KernelContext_GetOutput({index}) returned null"
            ));
        }
        let mut dst: *mut c_void = std::ptr::null_mut();
        ort_status(
            api,
            (api.GetTensorMutableData.unwrap())(out, &mut dst),
            "GetTensorMutableData",
        )?;
        if byte_len > 0 && dst.is_null() {
            return Err(format!(
                "MLX: GetTensorMutableData({index}) returned null for {byte_len}-byte output"
            ));
        }
        Ok(dst)
    }
}
