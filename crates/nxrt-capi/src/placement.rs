//! Marshal built-in device requests and placement facts.
use super::{OrtErrorCode, OrtSession, OrtSessionOptions, OrtStatus, guard};
use nxrt_ir::{DeviceId, DeviceType};
use nxrt_session::{DevicePlacement, DeviceRequest};
use std::ffi::{CStr, c_char};

pub(super) struct Placement {
    pub route: DevicePlacement,
    region_device: std::borrow::Cow<'static, str>,
    pub(super) name: std::borrow::Cow<'static, str>,
}

impl Placement {
    pub(super) fn new(route: DevicePlacement) -> Self {
        Self {
            region_device: Default::default(),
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
/// With fallback disabled the app-bundled Drift plugin also accepts
/// ml_drift:opengl_es on Android or ml_drift:metal on iOS. Unknown names fail.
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
        #[cfg(target_os = "android")]
        let bundled = ("ml_drift:opengl_es", DeviceRequest::RequireDriftGles);
        #[cfg(target_os = "ios")]
        let bundled = ("ml_drift:metal", DeviceRequest::RequireDriftMetal);
        #[cfg(any(target_os = "android", target_os = "ios"))]
        if name == bundled.0 {
            if allow_cpu_fallback != 0 {
                return Err(invalid("Bundled Drift requires exclusive placement"));
            }
            options.device = bundled.1;
            return Ok(());
        }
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

/// One provider assignment. Copy borrowed UTF-8 names before the next
/// session operation. A plugin may dispatch internally to another device.
#[repr(C)]
pub struct NxrtExecutionRegion {
    pub provider: *const u8,
    pub provider_len: usize,
    pub device: *const u8,
    pub device_len: usize,
    pub device_index: u32,
    /// Number of nodes before provider rewrites, or -1 without a source cover.
    pub source_nodes: i64,
}

/// Read prepared assignments in execution order. Use the regions count from
/// nxrt_session_placement. If it is -1, read index zero for the standalone
/// executor. A count of zero means there are no assignments.
///
/// # Safety
/// Supply an exclusive live owner-thread session and a separate writable output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_session_region(
    session: *mut OrtSession,
    index: usize,
    out: *mut NxrtExecutionRegion,
) -> *mut OrtStatus {
    guard(|| {
        let invalid = |s: &str| (OrtErrorCode::InvalidArgument, s.to_owned());
        // SAFETY: caller supplies an exclusive session and disjoint writable output.
        let session = unsafe { session.as_mut() }.ok_or_else(|| invalid("open a session first"))?;
        if out.is_null() {
            return Err(invalid("provide a region output"));
        }
        let region = session
            .inner
            .execution_region(index)
            .ok_or_else(|| invalid("region index outside the prepared execution plan"))?;
        session.placement.region_device = region.device.device_type.trace_name();
        let name = &session.placement.region_device;
        // SAFETY: output is writable and disjoint. Both names remain backed by the session.
        unsafe {
            out.write(NxrtExecutionRegion {
                provider: region.provider.as_ptr(),
                provider_len: region.provider.len(),
                device: name.as_ptr(),
                device_len: name.len(),
                device_index: region.device.index,
                source_nodes: region
                    .source_nodes
                    .and_then(|n| i64::try_from(n).ok())
                    .unwrap_or(-1),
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
