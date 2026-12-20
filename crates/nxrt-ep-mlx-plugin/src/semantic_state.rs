//! Cold declaration for the actual compiled MLX plan.
use nxrt_api::OrtNodeComputeInfo;
use nxrt_ep_api::abi::semantic_state::{SemanticStateApiV1 as SemanticStateApi, respond_query};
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
            crate::runtime::semantic_state(info)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn getter_requires_exact_version_and_bounds_its_failure_message() {
        let mut api = std::ptr::null();
        let mut error = [0x7f_i8; 9];
        assert_eq!(
            unsafe { nxrt_get_semantic_state_api(2, &mut api, error.as_mut_ptr(), 8) },
            -1
        );
        assert!(api.is_null());
        assert_eq!(error[7], 0);
        assert_eq!(error[8], 0x7f);
        assert_eq!(
            unsafe { nxrt_get_semantic_state_api(1, &mut api, error.as_mut_ptr(), error.len()) },
            0
        );
        assert!(std::ptr::eq(api, &API));
        let mut kind = 99;
        assert_eq!(
            unsafe { query(std::ptr::null(), &mut kind, error.as_mut_ptr(), error.len()) },
            -1
        );
        assert_eq!(kind, crate::registry::SemanticState::Unknown as u32);
        assert_eq!(
            unsafe {
                nxrt_get_semantic_state_api(1, std::ptr::null_mut(), std::ptr::null_mut(), 0)
            },
            -1
        );
    }
}
