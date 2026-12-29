//! Optional host-controlled concurrency. Policy and OS signals stay with the host.
use super::{OrtErrorCode, OrtSessionOptions, OrtStatus, guard};
use nxrt_session::admission::{Admission, CallPermit};

/// Shared host grant. May be updated from any thread. Sessions retain their own references.
pub struct NxrtAdmission(pub(crate) Admission);

type Failure = (OrtErrorCode, String);

fn invalid() -> Failure {
    (
        OrtErrorCode::InvalidArgument,
        "provide a live admission handle and writable outputs".into(),
    )
}

pub(crate) fn enter(host: Option<&Admission>) -> Result<Option<CallPermit<'_>>, Failure> {
    host.map(Admission::try_enter).transpose().map_err(|counts| {
        (OrtErrorCode::Fail, format!(
            "Host admission denied ({} active, limit {}). Wait for a call to finish or ask the host to increase the limit.",
            counts.active, counts.limit
        ))
    })
}

/// Create a shared limit on concurrent session loads, state initialization and runs.
/// Zero pauses admission. Already admitted calls retain their permits.
/// # Safety
/// Provide an independent writable output slot. Release once with nxrt_release_admission.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_create_admission(
    limit: u32,
    out: *mut *mut NxrtAdmission,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller provides a writable slot.
        let out = unsafe { out.as_mut() }.ok_or_else(invalid)?;
        *out = std::ptr::null_mut();
        *out = Box::into_raw(Box::new(NxrtAdmission(Admission::new(limit))));
        Ok(())
    })
}

/// Update the grant without waiting for inference or revoking live inputs.
/// # Safety
/// Borrow a live handle through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_set_admission_limit(
    host: *const NxrtAdmission,
    limit: u32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller retains the handle.
        unsafe { host.as_ref() }
            .ok_or_else(invalid)?
            .0
            .set_limit(limit);
        Ok(())
    })
}

/// Snapshot admitted native calls. This does not measure queued work or resident memory.
/// # Safety
/// Borrow a live handle and two disjoint writable output slots through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_admission_snapshot(
    host: *const NxrtAdmission,
    limit: *mut u32,
    active: *mut u32,
) -> *mut OrtStatus {
    // SAFETY: caller retains handle and provides disjoint output slots.
    guard(|| unsafe {
        let counts = host.as_ref().ok_or_else(invalid)?.0.snapshot();
        *limit.as_mut().ok_or_else(invalid)? = counts.limit;
        *active.as_mut().ok_or_else(invalid)? = counts.active;
        Ok(())
    })
}

/// Attach the shared grant to subsequent loads and runs using these options.
/// # Safety
/// Borrow options exclusively and a live host through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_set_session_admission(
    options: *mut OrtSessionOptions,
    host: *const NxrtAdmission,
) -> *mut OrtStatus {
    // SAFETY: caller provides disjoint live handles.
    guard(|| unsafe {
        let options = options.as_mut().ok_or_else(invalid)?;
        options.admission = Some(host.as_ref().ok_or_else(invalid)?.0.clone());
        Ok(())
    })
}

/// Drop the host reference without changing grants retained by sessions.
/// # Safety
/// Pass null or an exclusively owned live handle exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_admission(host: *mut NxrtAdmission) {
    if !host.is_null() {
        // SAFETY: caller transfers unique ownership.
        drop(unsafe { Box::from_raw(host) });
    }
}
