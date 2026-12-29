//! Optional bounded timing at the native session boundary. No process-wide tracing.
use super::{OrtErrorCode, OrtSession, OrtSessionOptions, OrtStatus, guard};
use std::time::Instant;

pub(super) struct Timing {
    load_ns: i64,
    runs: i64,
    total_ns: i64,
    last_ns: i64,
}

pub(super) fn nanos(start: Instant) -> i64 {
    start.elapsed().as_nanos().try_into().unwrap_or(i64::MAX)
}

impl Timing {
    pub(super) fn loaded(start: Instant) -> Box<Self> {
        let load_ns = nanos(start);
        Box::new(Self {
            load_ns,
            runs: 0,
            total_ns: 0,
            last_ns: -1,
        })
    }

    pub(super) fn record(&mut self, elapsed_ns: i64) {
        self.runs = self.runs.saturating_add(1);
        self.last_ns = elapsed_ns;
        self.total_ns = self.total_ns.saturating_add(elapsed_ns);
    }
}

/// Local counters for this session. Timings use monotonic nanoseconds and
/// saturate at INT64_MAX. A negative value denotes an unavailable measurement.
/// Cache counters reflect all executor activity, including failed executions.
#[repr(C)]
pub struct NxrtSessionDiagnostics {
    /// Borrowed UTF-8 session device type. Copy before the next session call.
    pub device: *const u8,
    pub device_len: usize,
    /// Time spent building this session, excluding SDK setup and download.
    pub load_ns: i64,
    /// Successful nxrt_run calls only. Times cover InferenceSession::run,
    /// excluding native argument validation and language bridge copies.
    pub runs: i64,
    pub last_run_ns: i64,
    pub total_run_ns: i64,
    pub cache_hits: i64,
    pub cache_misses: i64,
    pub prebind_hits: i64,
    /// Most recent complete activation plan, not process peak memory.
    pub planned_activation_bytes: i64,
    /// Nonzero for heterogeneous placement. Device alone does not prove coverage.
    pub mixed: i32,
    /// Nonzero when some or all graph work fell back to CPU.
    pub fallback: i32,
}

/// Enable local timing for sessions created with these options. Off by default.
///
/// # Safety
/// Supply a live, exclusively borrowed options handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_enable_session_diagnostics(
    options: *mut OrtSessionOptions,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller supplies an exclusive handle, null is rejected.
        let options = unsafe { options.as_mut() }.ok_or_else(|| {
            (
                OrtErrorCode::InvalidArgument,
                "create session options before enabling diagnostics".into(),
            )
        })?;
        options.diagnostics = true;
        Ok(())
    })
}

/// Tighten the default binary, text, expanded protobuf and inline tensor
/// byte limits independently to at most max_bytes. Repeated calls only
/// tighten limits. External mappings and execution allocations are separate.
///
/// # Safety
/// Supply a live, exclusively borrowed options handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_limit_model_load_bytes(
    options: *mut OrtSessionOptions,
    max_bytes: usize,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller supplies an exclusive handle, null is rejected.
        let options = unsafe { options.as_mut() }.ok_or_else(|| {
            (
                OrtErrorCode::InvalidArgument,
                "create session options before limiting model load".into(),
            )
        })?;
        let cap = std::num::NonZeroUsize::new(max_bytes).ok_or_else(|| {
            (
                OrtErrorCode::InvalidArgument,
                "max_bytes must be positive; omit the limit to keep loader defaults".into(),
            )
        })?;
        let limits = &mut options.load_limits;
        limits.binary_bytes = limits.binary_bytes.min(cap);
        limits.text_bytes = limits.text_bytes.min(cap);
        limits.inline_tensor_bytes = limits.inline_tensor_bytes.min(cap);
        Ok(())
    })
}

/// Enable activation planning on this diagnostic session only. Use a separate
/// session for timing because planning adds work to eligible eager runs.
/// Read planned_activation_bytes after running. A negative value means unknown.
/// Replay can retain an earlier estimate. Mixed plans have no joint estimate.
///
/// # Safety
/// Supply a live, exclusively borrowed owner-thread session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_enable_activation_memory_plan(
    session: *mut OrtSession,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller exclusively owns the live session. Null is rejected.
        let session = unsafe { session.as_mut() }.ok_or_else(|| {
            (
                OrtErrorCode::InvalidArgument,
                "open a session before enabling activation planning".into(),
            )
        })?;
        if session.timing.is_none() {
            return Err((OrtErrorCode::InvalidArgument, "enable session diagnostics before opening the session to read activation estimates".into()));
        }
        if !session.inner.enable_activation_memory_plan() {
            return Err((
                OrtErrorCode::NotImplemented,
                "activation planning requires a single direct executor".into(),
            ));
        }
        Ok(())
    })
}

/// Read session-local statistics without resetting them. Requires opt-in
/// before session creation. No paths, model data or graph names are returned.
///
/// # Safety
/// Supply a live owner-thread session and a separate, writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_session_diagnostics(
    session: *const OrtSession,
    out: *mut NxrtSessionDiagnostics,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller provides a live session and separate writable storage.
        let session = unsafe { session.as_ref() }.ok_or_else(|| {
            (
                OrtErrorCode::InvalidArgument,
                "open a session before reading diagnostics".into(),
            )
        })?;
        if out.is_null() {
            return Err((
                OrtErrorCode::InvalidArgument,
                "provide a writable diagnostics output".into(),
            ));
        }
        let timing = session.timing.as_ref().ok_or_else(|| (OrtErrorCode::InvalidArgument, "diagnostics disabled; call nxrt_enable_session_diagnostics before opening the session".into()))?;
        let cache = session.inner.cache_stats();
        let planned = session
            .inner
            .activation_memory_plan_stats()
            .filter(|p| p.complete)
            .and_then(|p| i64::try_from(p.peak_bytes).ok());
        let snapshot = NxrtSessionDiagnostics {
            device: session.placement.name.as_ptr(),
            device_len: session.placement.name.len(),
            load_ns: timing.load_ns,
            runs: timing.runs,
            last_run_ns: timing.last_ns,
            total_run_ns: timing.total_ns,
            cache_hits: cache.hits.try_into().unwrap_or(i64::MAX),
            cache_misses: cache.misses.try_into().unwrap_or(i64::MAX),
            prebind_hits: cache.prebind_hits.try_into().unwrap_or(i64::MAX),
            planned_activation_bytes: planned.unwrap_or(-1),
            mixed: session.placement.route.mixed.into(),
            fallback: session.placement.route.cpu_fallback_reason.is_some().into(),
        };
        // SAFETY: validated non-null output slot, writable by contract.
        unsafe { out.write(snapshot) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_is_opt_in_fixed_size_and_saturating() {
        assert!(!OrtSessionOptions::default().diagnostics);
        // Keep one optional allocation per enabled session and no owned history.
        assert_eq!(size_of::<Option<Box<Timing>>>(), size_of::<usize>());
        assert_eq!(size_of::<Timing>(), 4 * size_of::<i64>());
        assert!(!std::mem::needs_drop::<Timing>());
        let mut timing = Timing::loaded(Instant::now());
        assert_eq!((timing.runs, timing.total_ns, timing.last_ns), (0, 0, -1));
        for ns in 1..=10_000 {
            timing.record(ns);
        }
        assert_eq!(
            (timing.runs, timing.total_ns, timing.last_ns),
            (10_000, 50_005_000, 10_000)
        );
        timing.runs = i64::MAX;
        timing.record(i64::MAX);
        timing.record(17);
        assert_eq!(
            (timing.runs, timing.total_ns, timing.last_ns),
            (i64::MAX, i64::MAX, 17)
        );
    }

    #[test]
    fn limits_tighten_and_reject_zero() {
        let mut options = OrtSessionOptions::default();
        // SAFETY: exclusive options and owned status.
        unsafe {
            for cap in [256, 512] {
                assert!(nxrt_limit_model_load_bytes(&mut options, cap).is_null());
            }
            let error = nxrt_limit_model_load_bytes(&mut options, 0);
            assert!(!error.is_null());
            crate::nxrt_release_status(error);
        }
        let limits = options.load_limits;
        assert_eq!(limits.binary_bytes.get(), 256);
        assert_eq!(limits.text_bytes.get(), 256);
        assert_eq!(limits.inline_tensor_bytes.get(), 256);
    }
}
