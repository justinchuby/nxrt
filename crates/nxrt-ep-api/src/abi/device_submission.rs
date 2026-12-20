//! Private Native proof of an active, fenced Device submission.

use std::{ffi::c_void, num::NonZeroUsize, ptr};

use nxrt_ort_sys as ort;

use super::host::{HostKernelContext, status_error};

pub(super) const API_NAME: &[u8] = b"nxrt.device_submission";
pub(super) const API_VERSION: u32 = 1;

#[repr(C)]
struct DeviceSubmissionApi {
    size: u32,
    version: u32,
    active_stream:
        unsafe extern "C" fn(*const ort::OrtKernelContext, *mut usize) -> ort::OrtStatusPtr,
}

static API: DeviceSubmissionApi = DeviceSubmissionApi {
    size: size_of::<DeviceSubmissionApi>() as u32,
    version: API_VERSION,
    active_stream,
};

pub(super) fn api_ptr() -> *const c_void {
    ptr::from_ref(&API).cast()
}

unsafe extern "C" fn active_stream(
    context: *const ort::OrtKernelContext,
    out: *mut usize,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error(
            "Device submission query requires the current Compute context and a writable stream result",
        );
    }
    // SAFETY: Only the host that issued this callback's context may service it.
    let context = unsafe { &*context.cast::<HostKernelContext<'_>>() };
    let stream = context
        .stream
        .as_ref()
        .filter(|_| context.device_submission_active && context.device_scratch.is_some())
        .and_then(|stream| {
            // SAFETY: The invocation retains the validated adapter stream.
            unsafe { (*stream.raw).GetHandle.map(|get| get(stream.raw).addr()) }
        })
        .unwrap_or(0);
    unsafe { out.write(stream) };
    if stream == 0 {
        return status_error(
            "no active fenced Native Device submission owns this Compute context; use the opted-in strict Device runtime",
        );
    }
    ptr::null_mut()
}

/// Query only inside the issuing Compute call. The host owns its State and
/// the bound input, scratch and output allocations through stream completion
/// or quarantines them together. The returned stream is not an owned lease.
///
/// # Safety
/// `context` must be the live callback context from `api`; do not retain the
/// handle as proof for another submission.
#[doc(hidden)]
pub unsafe fn certified_stream(
    api: &ort::OrtApi,
    context: *const ort::OrtKernelContext,
) -> Result<NonZeroUsize, String> {
    let unsupported = || {
        "aggregate recording requires the Native Device submission capability; use a matching Native host and strict Device profile".to_owned()
    };
    let query = api.GetExecutionProviderApi.ok_or_else(unsupported)?;
    let release = api.ReleaseStatus.ok_or_else(unsupported)?;
    let mut table = ptr::null();
    let status = unsafe { query(c"nxrt.device_submission".as_ptr(), API_VERSION, &mut table) };
    if !status.is_null() {
        unsafe { release(status) };
        return Err(unsupported());
    }

    if table.is_null() {
        return Err(unsupported());
    }
    let api = table.cast::<DeviceSubmissionApi>();
    // Read the header before accessing a callback from the versioned table.
    let size = unsafe { ptr::addr_of!((*api).size).read() };
    let version = unsafe { ptr::addr_of!((*api).version).read() };
    if size < size_of::<DeviceSubmissionApi>() as u32 || version != API_VERSION {
        return Err(unsupported());
    }
    let active_stream = unsafe { ptr::addr_of!((*api).active_stream).read() };
    let mut stream = 0;
    let status = unsafe { active_stream(context, &mut stream) };
    if !status.is_null() {
        unsafe { release(status) };
        return Err("aggregate recording requires this active Native Device submission to own its stream and scratch until completion; use the strict Device invocation".into());
    }
    NonZeroUsize::new(stream)
        .ok_or_else(|| "Native Device submission returned a null stream; use a stream-aware strict Device factory".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_ordinary_host_context_and_missing_capability() {
        let context = HostKernelContext::new(&[], &mut []).unwrap();
        let raw = ptr::from_ref(&context).cast();
        let host = unsafe { &*super::super::host::ort_api() };
        let error = unsafe { certified_stream(host, raw) }.unwrap_err();
        assert!(
            error.contains("this active Native Device submission"),
            "{error}"
        );
        let error = unsafe { certified_stream(&ort::OrtApi::default(), raw) }.unwrap_err();
        assert!(
            error.contains("Native Device submission capability"),
            "{error}"
        );
    }
}
