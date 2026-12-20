//! Cold declaration for Drift plans whose mutable model state is explicit.

use nxrt_ep_api::abi::semantic_state::{
    SemanticState, SemanticStateApiV1 as SemanticStateApi, respond_query,
};
use nxrt_ep_plugin::{compute::ExportedComputeInfo, nxrt_api::OrtNodeComputeInfo};
use std::ffi::c_char;

static API: SemanticStateApi = SemanticStateApi::new(query);

unsafe extern "C" fn query(
    info: *const OrtNodeComputeInfo,
    kind: *mut u32,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    // SAFETY: the caller supplies the live Compile result and writable outputs.
    unsafe {
        respond_query(kind, error, capacity, || {
            let info = ExportedComputeInfo::from_callback(info).ok_or_else(|| {
                "Drift semantic query requires a live compute-info from this plugin".to_owned()
            })?;
            let has_untracked_state = info.entries.iter().any(|entry| {
                let kernel = entry.kernel.as_ref().as_any();
                kernel.is::<super::random::RandomKernel>()
                    || kernel.is::<super::sampler::SamplingKernel>()
                    || kernel.is::<super::paged_attention::PagedAttention>()
            });
            if has_untracked_state {
                Ok((
                    SemanticState::Unknown,
                    "Drift partition retains hidden random, sampling or attention state".into(),
                ))
            } else {
                Ok((SemanticState::Stateless, String::new()))
            }
        })
    }
}

/// # Safety
/// Output pointers must satisfy the NXRT semantic-state ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_semantic_state_api(
    version: u32,
    out: *mut *const SemanticStateApi,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe { API.respond(version, out, error, capacity) }
}

/// Cold query declared by `nxrt-ep-api/include/nxrt_host_alias.h`:
/// return 1 when the compiled partition can safely update `[slot, slot + rows)`
/// on `axis` in place when `input` and `output` share an exclusive Host buffer.
///
/// # Safety
/// `info` must be a live compute-info from this plugin image and the C strings
/// must be valid NUL-terminated UTF-8 for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_host_alias_v1(
    info: *const OrtNodeComputeInfo,
    input: *const c_char,
    output: *const c_char,
    slot: *const c_char,
    axis: u32,
    rows: u32,
) -> i32 {
    if info.is_null() || input.is_null() || output.is_null() || slot.is_null() {
        return 0;
    }
    // SAFETY: the ABI supplies valid NUL-terminated strings and live compute-info.
    let (Ok(input), Ok(output), Ok(slot)) = (
        unsafe { std::ffi::CStr::from_ptr(input) }.to_str(),
        unsafe { std::ffi::CStr::from_ptr(output) }.to_str(),
        unsafe { std::ffi::CStr::from_ptr(slot) }.to_str(),
    ) else {
        return 0;
    };
    let Some(info) = (unsafe { ExportedComputeInfo::from_callback(info) }) else {
        return 0;
    };
    if info.entries.len() != 1 {
        return 0;
    }
    let Some(symbolic) = info.entries[0]
        .kernel
        .as_ref()
        .as_any()
        .downcast_ref::<crate::drift::graph::SymbolicGraph>()
    else {
        return 0;
    };
    i32::from(symbolic.supports_host_alias(input, output, slot, axis, rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_compute_record_never_authorizes_state_reuse() {
        let info = OrtNodeComputeInfo {
            ort_version_supported: nxrt_ep_plugin::nxrt_api::ORT_API_VERSION,
            CreateState: None,
            Compute: None,
            ReleaseState: None,
        };
        let mut kind = 1;
        let mut error = [0; 64];
        // SAFETY: a live base record without this image's callbacks.
        unsafe {
            assert_ne!(query(&info, &mut kind, error.as_mut_ptr(), error.len()), 0);
            assert_eq!(kind, 0);
            assert_ne!(error[0], 0);
            assert_eq!(
                nxrt_query_host_alias_v1(
                    &info,
                    c"in".as_ptr(),
                    c"out".as_ptr(),
                    c"slot".as_ptr(),
                    2,
                    1
                ),
                0
            );
        }
    }

    #[test]
    fn unsupported_version_clears_the_table_and_terminates_error_text() {
        let mut table: *const SemanticStateApi = &API;
        let mut error = [1; 16];
        // SAFETY: both outputs are live and error has the advertised capacity.
        let status =
            unsafe { nxrt_get_semantic_state_api(2, &mut table, error.as_mut_ptr(), error.len()) };
        assert_ne!(status, 0);
        assert!(table.is_null());
        assert_ne!(error[0], 0);
        assert_eq!(error[error.len() - 1], 0);
    }
}
