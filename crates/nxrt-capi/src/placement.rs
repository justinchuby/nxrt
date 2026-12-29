//! Marshal built-in device requests and placement facts.
use super::{OrtErrorCode, OrtSession, OrtSessionOptions, OrtStatus, guard};
use nxrt_ir::{DeviceId, DeviceType};
use nxrt_session::{DevicePlacement, DeviceRequest};
use std::ffi::{CStr, c_char};

pub(super) struct Placement {
    pub route: DevicePlacement,
    pub(super) name: std::borrow::Cow<'static, str>,
}

impl Placement {
    pub(super) fn new(route: DevicePlacement) -> Self {
        Self {
            name: route.primary.device_type.trace_name(),
            route,
        }
    }
}

/// Prepared graph placement. Names and reasons are borrowed UTF-8 bytes.
/// Unavailable partition and transfer counts are -1. No timing opt-in required.
#[repr(C)]
pub struct NxrtSessionPlacement {
    /// First execution region or standalone session device. Check mixed before assuming coverage.
    pub device: *const u8,
    pub device_len: usize,
    pub device_index: u32,
    pub mixed: i32,
    pub regions: i64,
    pub transfers: i64,
    /// Local explanation, empty when no CPU fallback occurred. May contain private paths.
    pub fallback_reason: *const u8,
    pub fallback_reason_len: usize,
}

/// Request a canonical NXRT device type at ordinal zero. Allow CPU fallback
/// with 1, or require exclusive graph placement with 0. Omit for automatic.
/// Unrecognized names fail even when fallback is enabled.
///
/// # Safety
/// Provide exclusive options and a live, NUL-terminated UTF-8 device name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_set_session_device(
    options: *mut OrtSessionOptions,
    device: *const c_char,
    allow_cpu_fallback: i32,
) -> *mut OrtStatus {
    guard(|| {
        let invalid = |s: &str| (OrtErrorCode::InvalidArgument, s.to_owned());
        // SAFETY: caller supplies exclusive options and a terminated name.
        let options = unsafe { options.as_mut() }
            .ok_or_else(|| invalid("create options before selecting a device"))?;
        if device.is_null() {
            return Err(invalid("provide a device name such as cpu"));
        }
        // SAFETY: the caller supplies a live C string.
        let name = unsafe { CStr::from_ptr(device) }
            .to_str()
            .map_err(|_| invalid("use a UTF-8 device name"))?;
        let kind = DeviceType::from_trace_name(name)
            .filter(|kind| kind.trace_name() == name)
            .ok_or_else(|| {
                invalid(&format!(
                    "unknown device {name:?}; use a canonical name such as cpu, coreml or qnn"
                ))
            })?;
        let target = DeviceId::new(kind, 0);
        options.device = match allow_cpu_fallback {
            0 => DeviceRequest::Require(target),
            1 => DeviceRequest::Prefer(target),
            _ => return Err(invalid("allow_cpu_fallback must be 0 or 1")),
        };
        Ok(())
    })
}

/// Copy placement before the next session operation. Never export the raw fallback reason.
///
/// # Safety
/// Supply a live owner-thread session and a separate writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_session_placement(
    session: *const OrtSession,
    out: *mut NxrtSessionPlacement,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller guarantees live handles and writable output.
        let session = unsafe { session.as_ref() }.ok_or_else(|| {
            (
                OrtErrorCode::InvalidArgument,
                "open a session before querying placement".to_owned(),
            )
        })?;
        if out.is_null() {
            return Err((
                OrtErrorCode::InvalidArgument,
                "provide a placement output".to_owned(),
            ));
        }
        let placement = &session.placement;
        let route = &placement.route;
        let reason = route.cpu_fallback_reason.as_deref().unwrap_or_default();
        let count = |n: Option<usize>| n.and_then(|x| i64::try_from(x).ok()).unwrap_or(-1);
        // SAFETY: the caller supplies a writable disjoint slot.
        unsafe {
            out.write(NxrtSessionPlacement {
                device: placement.name.as_ptr(),
                device_len: placement.name.len(),
                device_index: route.primary.index,
                mixed: route.mixed.into(),
                regions: count(route.regions),
                transfers: count(route.transfers),
                fallback_reason: reason.as_ptr(),
                fallback_reason_len: reason.len(),
            });
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_requests_do_not_replace_a_valid_policy() {
        let mut options = OrtSessionOptions::default();
        // SAFETY: all C strings are static and options are borrowed exclusively.
        unsafe {
            assert!(nxrt_set_session_device(&mut options, c"qnn".as_ptr(), 0).is_null());
            for (name, flag) in [
                (c"qn".as_ptr(), 1),
                (c"cpu".as_ptr(), 2),
                (std::ptr::null(), 0),
            ] {
                let error = nxrt_set_session_device(&mut options, name, flag);
                assert!(!error.is_null());
                crate::nxrt_release_status(error);
                assert_eq!(
                    options.device,
                    DeviceRequest::Require(DeviceId::new(DeviceType::Qnn, 0))
                );
            }
        }
    }
}
