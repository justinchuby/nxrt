//! Private Native proof of an active, fenced Device submission.

use std::{ffi::c_void, num::NonZeroUsize, ptr};

use nxrt_api as ort;

use super::host::{HostKernelContext, status_error};
use crate::device_recording::{ReplayIndexSeal, ReplayIndexSpec, ReplaySubmission};

pub(super) const API_NAME: &[u8] = b"nxrt.device_submission";
pub(super) const API_VERSION: u32 = 1;
pub(super) const REPLAY_VERSION: u32 = 2;
pub(super) const SCRATCH_VERSION: u32 = 3;
pub(super) const LOGICAL_INDEX_VERSION: u32 = 4;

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

#[repr(C)]
struct DeviceReplayApi {
    size: u32,
    version: u32,
    active_slot: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        *mut ReplaySubmission,
    ) -> ort::OrtStatusPtr,
}

static REPLAY_API: DeviceReplayApi = DeviceReplayApi {
    size: size_of::<DeviceReplayApi>() as u32,
    version: REPLAY_VERSION,
    active_slot,
};

type ScratchCallback = unsafe extern "C" fn(
    *const ort::OrtKernelContext,
    *const ort::OrtMemoryInfo,
    usize,
    i32,
    usize,
    *mut *mut c_void,
) -> ort::OrtStatusPtr;
type IndexCallback =
    unsafe extern "C" fn(*const ort::OrtKernelContext, ReplayIndexSeal, usize) -> u8;
type LogicalIndexCallback =
    unsafe extern "C" fn(*const ort::OrtKernelContext, ReplayIndexSpec, i64, usize, usize) -> u8;

#[derive(Clone, Copy)]
pub(super) struct ActiveIndexSeal {
    pub spec: ReplayIndexSpec,
    pub resolved: ReplayIndexSeal,
}

impl ActiveIndexSeal {
    fn matches_logical(self, spec: ReplayIndexSpec, extent: i64) -> bool {
        spec.output_axis().is_some() && self.spec == spec && self.resolved.rows == extent
    }
}

#[cfg(test)]
#[test]
fn logical_index_proof_rejects_stale_rows_and_equal_extent_foreign_sources() {
    let dtype = nxrt_ir::DataType::Int64.to_onnx();
    let current = ReplayIndexSpec::logical_output(3, dtype, 5, 1);
    let seal = ActiveIndexSeal {
        spec: current,
        resolved: ReplayIndexSeal {
            input: 3,
            onnx_dtype: dtype,
            rows: 2,
        },
    };
    assert!(seal.matches_logical(current, 2));
    assert!(!seal.matches_logical(current, 4));
    for wrong in [
        ReplayIndexSpec::fixed(seal.resolved),
        ReplayIndexSpec::logical_output(3, dtype, 4, 1),
        ReplayIndexSpec::logical_output(3, dtype, 5, 2),
        ReplayIndexSpec::logical_output(4, dtype, 5, 1),
    ] {
        assert!(!seal.matches_logical(wrong, 2));
    }
}

#[repr(C)]
struct DeviceReplayScratchApi {
    size: u32,
    version: u32,
    allocate: ScratchCallback,
    verify_index: IndexCallback,
}

static SCRATCH_API: DeviceReplayScratchApi = DeviceReplayScratchApi {
    size: size_of::<DeviceReplayScratchApi>() as u32,
    version: SCRATCH_VERSION,
    allocate: allocate_scratch,
    verify_index,
};

#[repr(C)]
struct DeviceLogicalIndexApi {
    size: u32,
    version: u32,
    verify: LogicalIndexCallback,
}

static LOGICAL_INDEX_API: DeviceLogicalIndexApi = DeviceLogicalIndexApi {
    size: size_of::<DeviceLogicalIndexApi>() as u32,
    version: LOGICAL_INDEX_VERSION,
    verify: verify_logical_index,
};

unsafe extern "C" fn verify_index(
    context: *const ort::OrtKernelContext,
    seal: ReplayIndexSeal,
    address: usize,
) -> u8 {
    if context.is_null() || address == 0 {
        return 0;
    }
    // SAFETY: Only the Native host services this call for its live context.
    let host = unsafe { &*context.cast::<HostKernelContext<'_>>() };
    u8::from(
        host.device_submission_active
            && host.device_replay.is_some()
            && host
                .device_index_seals
                .iter()
                .flatten()
                .any(|entry| entry.spec.fixed_seal() == Some(seal))
            && host.matches_sealed_index(seal.input, address),
    )
}

unsafe extern "C" fn verify_logical_index(
    context: *const ort::OrtKernelContext,
    spec: ReplayIndexSpec,
    extent: i64,
    indices: usize,
    data: usize,
) -> u8 {
    let Some((output, axis)) = spec.output_axis() else {
        return 0;
    };
    if context.is_null() || extent <= 0 || indices == 0 || data == 0 {
        return 0;
    }
    // SAFETY: Only the Native host services this call for its live context.
    let host = unsafe { &*context.cast::<HostKernelContext<'_>>() };
    u8::from(
        host.device_submission_active
            && host.device_replay.is_some()
            && host
                .device_index_seals
                .iter()
                .flatten()
                .any(|seal| seal.matches_logical(spec, extent))
            && host.matches_sealed_index(spec.input, indices)
            && host.matches_sealed_output(output, axis, extent, data),
    )
}

pub(super) fn api_ptr() -> *const c_void {
    ptr::from_ref(&API).cast()
}

pub(super) fn replay_api_ptr() -> *const c_void {
    ptr::from_ref(&REPLAY_API).cast()
}

pub(super) fn scratch_api_ptr() -> *const c_void {
    ptr::from_ref(&SCRATCH_API).cast()
}

pub(super) fn logical_index_api_ptr() -> *const c_void {
    ptr::from_ref(&LOGICAL_INDEX_API).cast()
}

unsafe extern "C" fn allocate_scratch(
    context: *const ort::OrtKernelContext,
    info: *const ort::OrtMemoryInfo,
    slot: usize,
    dtype: i32,
    bytes: usize,
    out: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return Err("retained scratch needs a writable allocation result".to_owned());
        }
        unsafe { out.write(ptr::null_mut()) };
        if context.is_null() || info.is_null() {
            return Err(
                "retained scratch needs a live Compute context and Device memory descriptor".into(),
            );
        }
        // SAFETY: Only the Native host services this call for its context.
        let host = unsafe { &*context.cast::<HostKernelContext<'_>>() };
        let scratch = host
            .device_scratch
            .as_ref()
            .filter(|_| host.device_submission_active && host.device_replay.is_some())
            .ok_or("retained scratch requires the active Native Device replay call")?;
        let mut scratch = scratch
            .try_borrow_mut()
            .map_err(|_| "retained scratch callback cannot be reentered")?;
        let address = scratch
            .allocate_replay(info, slot, dtype, bytes)
            .map_err(|error| error.to_string())?;
        unsafe { out.write(address) };
        Ok(())
    }));
    match result {
        Ok(Ok(())) => ptr::null_mut(),
        Ok(Err(error)) => status_error(&error),
        Err(_) => status_error(
            "retained scratch callback panicked; recreate the prepared Device recording",
        ),
    }
}

/// Scoped binding of the Native retained scratch capability.
pub struct ReplayScratchAllocator<'a> {
    api: &'a ort::OrtApi,
    context: *const ort::OrtKernelContext,
    allocate: ScratchCallback,
    verify_index: Option<IndexCallback>,
}

impl<'a> ReplayScratchAllocator<'a> {
    /// # Safety
    /// Use only with the live, certified retained Compute context from `api`
    /// and never extend its lifetime.
    pub unsafe fn discover(
        api: &'a ort::OrtApi,
        context: *const ort::OrtKernelContext,
    ) -> Result<Self, String> {
        let unsupported = || {
            "retained Device recording needs typed replay scratch support from the matching Native host".to_owned()
        };
        let (Some(query), Some(release)) = (api.GetExecutionProviderApi, api.ReleaseStatus) else {
            return Err(unsupported());
        };
        let mut table = ptr::null();
        let status = unsafe {
            query(
                c"nxrt.device_submission".as_ptr(),
                SCRATCH_VERSION,
                &mut table,
            )
        };
        if !status.is_null() {
            unsafe { release(status) };
            return Err(unsupported());
        }
        if table.is_null() {
            return Err(unsupported());
        }
        let table = table.cast::<DeviceReplayScratchApi>();
        let size = unsafe { ptr::addr_of!((*table).size).read() } as usize;
        if size < std::mem::offset_of!(DeviceReplayScratchApi, verify_index)
            || unsafe { ptr::addr_of!((*table).version).read() } != SCRATCH_VERSION
        {
            return Err(unsupported());
        }
        let allocate = unsafe { ptr::addr_of!((*table).allocate).read() };
        let verify_index = (size >= size_of::<DeviceReplayScratchApi>())
            .then(|| unsafe { ptr::addr_of!((*table).verify_index).read() });
        Ok(Self {
            api,
            context,
            allocate,
            verify_index,
        })
    }

    /// # Safety
    /// The context must still be active, and the address must come from the
    /// exact routed index operand, before any recording uses it.
    pub unsafe fn verify_index(&self, seal: ReplayIndexSeal, address: usize) -> bool {
        self.verify_index
            .is_some_and(|verify| unsafe { verify(self.context, seal, address) == 1 })
    }

    /// # Safety
    /// Both addresses come from the same live Compute's exact routed operands.
    /// The data output has already been acquired in this recording.
    pub unsafe fn verify_logical_index(
        &self,
        spec: ReplayIndexSpec,
        extent: i64,
        indices: usize,
        data: usize,
    ) -> bool {
        let (Some(query), Some(release)) =
            (self.api.GetExecutionProviderApi, self.api.ReleaseStatus)
        else {
            return false;
        };
        let mut table = ptr::null();
        let status = unsafe {
            query(
                c"nxrt.device_submission".as_ptr(),
                LOGICAL_INDEX_VERSION,
                &mut table,
            )
        };
        if !status.is_null() {
            unsafe { release(status) };
            return false;
        }
        if table.is_null() {
            return false;
        }
        let table = table.cast::<DeviceLogicalIndexApi>();
        if (unsafe { ptr::addr_of!((*table).size).read() } as usize)
            < size_of::<DeviceLogicalIndexApi>()
            || unsafe { ptr::addr_of!((*table).version).read() } != LOGICAL_INDEX_VERSION
        {
            return false;
        }
        let verify = unsafe { ptr::addr_of!((*table).verify).read() };
        unsafe { verify(self.context, spec, extent, indices, data) == 1 }
    }

    /// # Safety
    /// The memory descriptor must belong to the current Device context;
    /// only use the address through this call's owned recording.
    pub unsafe fn allocate(
        &self,
        info: *const ort::OrtMemoryInfo,
        slot: usize,
        dtype: i32,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        let mut address = ptr::null_mut();
        let status =
            unsafe { (self.allocate)(self.context, info, slot, dtype, bytes, &mut address) };
        if !status.is_null() {
            let info = self.api.GetErrorMessage.map(|get| unsafe { get(status) });
            let reason = info
                .filter(|info| !info.is_null())
                .map(|info| unsafe {
                    std::ffi::CStr::from_ptr(info)
                        .to_string_lossy()
                        .into_owned()
                })
                .unwrap_or_else(|| {
                    "Native did not return a scratch diagnostic; inspect compiled scratch bindings"
                        .into()
                });
            unsafe { self.api.ReleaseStatus.expect("checked scratch ABI")(status) };
            return Err(reason);
        }
        if address.is_null() {
            return Err(format!(
                "Native returned a null retained scratch slot {slot}; recreate the prepared Device recording"
            ));
        }
        Ok(address)
    }
}

unsafe extern "C" fn active_slot(
    context: *const ort::OrtKernelContext,
    out: *mut ReplaySubmission,
) -> ort::OrtStatusPtr {
    if context.is_null() || out.is_null() {
        return status_error(
            "retained Device submission query requires the current Compute context and a writable slot result",
        );
    }
    // SAFETY: Only the issuing Native host handles this opaque callback context.
    let host = unsafe { &*context.cast::<HostKernelContext<'_>>() };
    let mut binding = host
        .device_replay
        .filter(|_| host.device_submission_active)
        .unwrap_or_default();
    if binding.plan != 0 {
        let status = unsafe { active_stream(context, &mut binding.stream) };
        if !status.is_null() {
            return status;
        }
    }
    unsafe { out.write(binding) };
    ptr::null_mut()
}

/// Read the active retained slot from the issuing Native host. Absence
/// distinguishes an ordinary v1 invocation from an opted-in retained call.
///
/// # Safety
/// `context` must be the live callback context from `api`. Do not reuse the
/// returned value to authorize another Compute or a different plan.
pub unsafe fn certified_replay(
    api: &ort::OrtApi,
    context: *const ort::OrtKernelContext,
) -> Result<Option<ReplaySubmission>, String> {
    let (Some(query), Some(release)) = (api.GetExecutionProviderApi, api.ReleaseStatus) else {
        return Ok(None);
    };
    let mut table = ptr::null();
    let status = unsafe {
        query(
            c"nxrt.device_submission".as_ptr(),
            REPLAY_VERSION,
            &mut table,
        )
    };
    if !status.is_null() {
        unsafe { release(status) };
        return Ok(None);
    }
    if table.is_null() {
        return Err(
            "Native retained Device capability returned a null table; use a matching Native host"
                .into(),
        );
    }
    let table = table.cast::<DeviceReplayApi>();
    if (unsafe { ptr::addr_of!((*table).size).read() } as usize) < size_of::<DeviceReplayApi>()
        || unsafe { ptr::addr_of!((*table).version).read() } != REPLAY_VERSION
    {
        return Err("Native retained Device capability has an incompatible version; use a matching Native host".into());
    }
    let active_slot = unsafe { ptr::addr_of!((*table).active_slot).read() };
    let mut binding = ReplaySubmission::default();
    let status = unsafe { active_slot(context, &mut binding) };
    if !status.is_null() {
        unsafe { release(status) };
        return Err("Native could not certify the current retained Device slot and stream; recreate the plan".into());
    }
    match binding {
        binding if binding == ReplaySubmission::default() => Ok(None),
        binding
            if binding.stream != 0
                && binding.plan != 0
                && binding.slot != 0
                && binding.generation != 0 =>
        {
            Ok(Some(binding))
        }
        _ => Err(
            "Native returned an incomplete retained Device slot identity; recreate the plan".into(),
        ),
    }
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
        assert_eq!(unsafe { certified_replay(host, raw) }.unwrap(), None);
        assert_eq!(
            unsafe { certified_replay(&ort::OrtApi::default(), raw) }.unwrap(),
            None
        );
    }
}
