use std::ffi::c_char;

use nxrt_ep_api::abi::extensions::write_c_error;
use nxrt_ep_api::abi::semantic_state::{STATE_UNKNOWN, STATELESS, SemanticStateApiV1};
use nxrt_ep_api::device_recording::ReplayStatePair;
use nxrt_ep_plugin::{compute::ExportedComputeInfo, nxrt_ort_sys::OrtNodeComputeInfo};

static API: SemanticStateApiV1 = SemanticStateApiV1::new(query);

/// # Safety
/// `info` must identify a live ComputeInfo compiled by this image, and both
/// output addresses must be writable. The query performs no device work.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_retained_device_v1(
    info: *const OrtNodeComputeInfo,
    requested: *const ReplayStatePair,
    requested_count: usize,
    scratch_input: *mut usize,
    scratch_divisor: *mut usize,
) -> u8 {
    std::panic::catch_unwind(|| {
        if info.is_null()
            || requested.is_null()
            || scratch_input.is_null()
            || scratch_divisor.is_null()
        {
            return 0;
        }
        // SAFETY: The Native host calls this on the exact compiled info from
        // this image, not a factory or another provider's artifact.
        let compiled = unsafe { &*info.cast::<ExportedComputeInfo>() };
        let Some(source) = compiled.replay_scratch_source() else {
            return 0;
        };
        let Some(divisor) =
            nxrt_ep_amdgpu::retained_mask_scratch_divisor(compiled.entries[0].kernel.as_ref())
        else {
            return 0;
        };
        let Some(pair_count) = (compiled.entries.len() - 1).checked_mul(2) else {
            return 0;
        };
        if pair_count == 0 || pair_count != requested_count {
            return 0;
        }
        // SAFETY: The Native caller supplies exactly this many initialized pairs.
        let mut requested: std::collections::HashSet<_> =
            unsafe { std::slice::from_raw_parts(requested, pair_count) }
                .iter()
                .copied()
                .collect();
        for (index, entry) in compiled.entries.iter().enumerate().skip(1) {
            let Some(ports) = nxrt_ep_amdgpu::retained_flash_state_pairs(entry.kernel.as_ref())
            else {
                return 0;
            };
            for (input, output) in ports {
                let Some((past, present)) = compiled.replay_boundary_pair(index, input, output)
                else {
                    return 0;
                };
                if !requested.remove(&ReplayStatePair { past, present }) {
                    return 0;
                }
            }
        }
        unsafe {
            scratch_input.write(source);
            scratch_divisor.write(divisor);
        }
        1
    })
    .unwrap_or(0)
}

unsafe extern "C" fn query(
    info: *const OrtNodeComputeInfo,
    kind: *mut u32,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    let outcome = std::panic::catch_unwind(|| {
        if info.is_null() || kind.is_null() {
            return Err(
                "AMD GPU semantic-state query needs a live compute-info and a writable kind",
            );
        }
        // SAFETY: The host passes a live ComputeInfo returned by this image's
        // shared adapter. This is a read of the actual compiled kernels.
        let info = unsafe { &*info.cast::<ExportedComputeInfo>() };
        let stateless = !info.entries.is_empty()
            && info
                .entries
                .iter()
                .all(|entry| nxrt_ep_amdgpu::is_stateless_kernel(entry.kernel.as_ref()));
        unsafe { kind.write(if stateless { STATELESS } else { STATE_UNKNOWN }) };
        Ok(())
    });
    let message = match outcome {
        Ok(Ok(())) => return 0,
        Ok(Err(message)) => message,
        Err(_) => "AMD GPU semantic-state query panicked",
    };
    unsafe { write_c_error(error, capacity, message) };
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_semantic_state_api(
    version: u32,
    out: *mut *const SemanticStateApiV1,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    // SAFETY: The caller provides writable slots according to the ABI.
    unsafe { API.respond(version, out, error, capacity) }
}
