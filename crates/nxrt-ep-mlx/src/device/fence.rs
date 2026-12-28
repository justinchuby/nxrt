//! A Native invocation can submit to several MLX queues. Retain the actual
//! execution streams until Flush, including any dedicated decode stream.
//! The handle is only a lookup key. Never dereference a handle from Compute.

use std::{cell::RefCell, collections::HashMap, ffi::c_void, ptr, sync::Arc};

use crate::mlx::{Stream, stream_equal, synchronize};
use crate::runtime::SessionQuarantine;
use crate::sys::{mlx, ort};

#[repr(C)]
struct Fence {
    base: ort::OrtSyncStreamImpl,
    api: *const ort::OrtApi,
    session: Arc<SessionQuarantine>,
}

struct Pending {
    session: Arc<SessionQuarantine>,
    queues: Vec<Stream>,
}

thread_local! {
    // Native streams and MLX arrays are both thread-affine.
    static LIVE: RefCell<HashMap<usize, Pending>> = RefCell::default();
}

pub(crate) fn create(
    api: *const ort::OrtApi,
    session: Arc<SessionQuarantine>,
) -> *mut ort::OrtSyncStreamImpl {
    let mut fence = Box::new(Fence {
        base: ort::OrtSyncStreamImpl {
            ort_version_supported: crate::factory::ORT_API_VERSION,
            Release: Some(release),
            GetHandle: Some(handle),
            CreateNotification: None,
            Flush: Some(flush),
            OnSessionRunEnd: None,
        },
        api,
        session: session.clone(),
    });
    let key = ptr::from_mut(&mut fence.base).addr();
    LIVE.with_borrow_mut(|live| {
        live.insert(
            key,
            Pending {
                session,
                queues: Vec::new(),
            },
        );
    });
    Box::into_raw(fence).cast()
}

unsafe extern "C" fn handle(raw: *mut ort::OrtSyncStreamImpl) -> *mut c_void {
    raw.cast()
}

unsafe extern "C" fn release(raw: *mut ort::OrtSyncStreamImpl) {
    let _ = LIVE.try_with(|live| live.borrow_mut().remove(&raw.addr()));
    // SAFETY: Native calls Release once on the creating thread after Flush.
    drop(unsafe { Box::from_raw(raw.cast::<Fence>()) });
}

pub(crate) unsafe fn record(
    api: &ort::OrtApi,
    context: *mut ort::OrtKernelContext,
    session: &Arc<SessionQuarantine>,
    execution: mlx::mlx_stream,
) -> Result<(), String> {
    let get = api
        .KernelContext_GetGPUComputeStream
        .ok_or("MLX needs KernelContext_GetGPUComputeStream for Native device outputs")?;
    let mut key = ptr::null_mut();
    super::check(
        api,
        unsafe { get(context, &mut key) },
        "KernelContext_GetGPUComputeStream",
    )?;
    LIVE.with_borrow_mut(|live| {
        let pending = live
            .get_mut(&key.addr())
            .filter(|p| Arc::ptr_eq(session, &p.session))
            .ok_or("MLX requires a live invocation stream on this session and thread")?;
        let queues = &mut pending.queues;
        if queues.is_empty() {
            // Input conversion and fallback can use either default.
            queues.push(Stream::new_default_cpu());
            queues.push(Stream::new_default_gpu());
        }
        if !queues.iter().any(|q| stream_equal(q.as_raw(), execution)) {
            queues.push(Stream::retained(execution)?);
        }
        Ok(())
    })
}

unsafe extern "C" fn flush(raw: *mut ort::OrtSyncStreamImpl) -> ort::OrtStatusPtr {
    unsafe { flush_with(raw, synchronize) }
}

unsafe fn flush_with(
    raw: *mut ort::OrtSyncStreamImpl,
    mut join: impl FnMut(mlx::mlx_stream) -> Result<(), String>,
) -> ort::OrtStatusPtr {
    // SAFETY: the host retains the stream and its API until Release.
    let fence = unsafe { &*raw.cast::<Fence>() };
    let status = unsafe {
        crate::guard_ffi_status(fence.api, "MLX Flush", || {
            let api = &*fence.api;
            let queues = LIVE.with_borrow_mut(|live| {
                live.get_mut(&raw.addr())
                    .map(|p| std::mem::take(&mut p.queues))
            });
            let Some(mut queues) = queues else {
                return super::status(api, "MLX Flush requires the stream owner thread".into());
            };
            // Attempt every join even after a failure. A quarantined session
            // may still have outstanding work, but cannot publish a successor.
            let mut failed = false;
            for queue in queues.drain(..) {
                failed |= join(queue.as_raw()).is_err();
            }
            // Reuse the allocation on the next submission without holding
            // the registry borrow while MLX waits for GPU callbacks.
            LIVE.with_borrow_mut(|live| {
                if let Some(pending) = live.get_mut(&raw.addr())
                    && pending.queues.is_empty()
                {
                    pending.queues = queues;
                }
            });
            if failed || fence.session.is_quarantined() {
                return super::status(
                    api,
                    "MLX Flush could not certify device completion; recreate the session".into(),
                );
            }
            ptr::null_mut()
        })
    };
    if !status.is_null() {
        fence.session.invalidate();
    }
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invocation_is_session_local_and_attempts_every_join_before_quarantine() {
        unsafe extern "C" fn get(
            ctx: *const ort::OrtKernelContext,
            out: *mut *mut c_void,
        ) -> ort::OrtStatusPtr {
            unsafe { *out = ctx.cast_mut().cast() };
            ptr::null_mut()
        }
        unsafe extern "C" fn error(
            _: ort::OrtErrorCode,
            _: *const std::ffi::c_char,
        ) -> ort::OrtStatusPtr {
            ptr::dangling_mut()
        }
        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.KernelContext_GetGPUComputeStream = Some(get);
        api.CreateStatus = Some(error);
        let session = Arc::new(SessionQuarantine::new());
        let other = Arc::new(SessionQuarantine::new());
        let raw = create(&api, session.clone());
        let sibling = create(&api, session.clone());
        let foreign = create(&api, other.clone());
        let decode = Stream::new_gpu();
        let mut calls = 0;
        // SAFETY: the stub context forwards only the lookup key. The API and
        // all three streams stay live through their last callback.
        unsafe {
            let ctx = handle(raw).cast();
            assert!(record(&api, ctx, &other, decode.as_raw()).is_err());
            for _ in 0..2 {
                record(&api, ctx, &session, decode.as_raw()).unwrap();
            }
            drop(decode);
            let failed = flush_with(raw, |_| {
                calls += 1;
                if calls == 1 {
                    Err("injected join error".into())
                } else {
                    Ok(())
                }
            });
            assert!(!failed.is_null());
            assert_eq!(calls, 3, "CPU, GPU and one retained decode queue");
            assert!(session.is_quarantined());
            assert!(!flush(sibling).is_null());
            assert!(flush(foreign).is_null());
            for stream in [raw, sibling, foreign] {
                release(stream);
            }
        }
        assert!(LIVE.with_borrow(|live| live.is_empty()));
    }
}
