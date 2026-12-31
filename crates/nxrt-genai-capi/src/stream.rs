//! One-shot, synchronous delivery for language bindings with an owner thread.
use super::{OgeEngine, build_request, clear_last_error, guard, set_last_error};
use nxrt_engine::{
    FinishReason, GenerateToken, GenerationControl, application::decoder::DecoderControl,
};
use std::{ffi::c_void, ops::ControlFlow, ptr};

/// The sole terminal outcome. Error details are available via oge_last_error.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OgeFinish {
    Error = 0,
    Cancelled = 1,
    MaxTokens = 2,
    Eos = 3,
    StopSequence = 4,
    Length = 5,
    IndentationLimit = 6,
    PredictionTimeLimit = 7,
    ToolCalls = 8,
    Other = 9,
}

impl From<FinishReason> for OgeFinish {
    fn from(reason: FinishReason) -> Self {
        match reason {
            FinishReason::MaxTokens => Self::MaxTokens,
            FinishReason::EosToken => Self::Eos,
            FinishReason::StopSequence { .. } => Self::StopSequence,
            FinishReason::Length => Self::Length,
            FinishReason::IndentationLimit => Self::IndentationLimit,
            FinishReason::PredictionTimeLimit => Self::PredictionTimeLimit,
            FinishReason::ToolCalls => Self::ToolCalls,
            _ => Self::Other,
        }
    }
}

/// Borrowed incremental UTF-8, possibly empty or containing NUL. Copy before
/// returning. Return zero to stop delivery, nonzero to accept another event.
/// Calls are serial and synchronous. Blocking applies backpressure.
pub type OgeTokenFn = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        token_id: u32,
        text: *const u8,
        text_len: usize,
    ) -> u8,
>;

/// A single-use cancellation handle independent of engine lifetime.
pub struct OgeGeneration(DecoderControl);

/// Allocate a fresh request for oge_engine_stream. Free with oge_generation_free.
/// # Safety
/// Use a live, idle engine on its owner thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oge_generation_new(engine: *const OgeEngine) -> *mut OgeGeneration {
    clear_last_error();
    guard("oge_generation_new", ptr::null_mut(), || {
        let Some(engine) = (unsafe { engine.as_ref() }) else {
            set_last_error("oge_generation_new: supply a loaded engine");
            return ptr::null_mut();
        };
        match DecoderControl::new(&engine.0, GenerationControl::new()) {
            Ok(control) => Box::into_raw(Box::new(OgeGeneration(control))),
            Err(error) => {
                set_last_error(format!("oge_generation_new: {error:#}"));
                ptr::null_mut()
            }
        }
    })
}

/// Request cancellation from any thread, even before streaming starts.
/// An in-flight callback may finish. Already committed output stays committed.
/// # Safety
/// The request must be null or live through this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oge_generation_cancel(request: *const OgeGeneration) {
    guard("oge_generation_cancel", (), || {
        if let Some(request) = unsafe { request.as_ref() } {
            request.0.cancel();
        }
    });
}

/// Release a request. Null-tolerant.
/// # Safety
/// Free once, after streaming and all cancellation calls have returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oge_generation_free(request: *mut OgeGeneration) {
    guard("oge_generation_free", (), || {
        if !request.is_null() {
            drop(unsafe { Box::from_raw(request) });
        }
    });
}

struct Sink {
    data: *mut c_void,
    callback: unsafe extern "C" fn(*mut c_void, u32, *const u8, usize) -> u8,
}

// SAFETY: The callback contract permits serial use on the generation thread.
// The engine only borrows this sink through the synchronous stream call.
unsafe impl Send for Sink {}

impl Sink {
    fn deliver(&mut self, token: GenerateToken) -> bool {
        let bytes = token.text.as_str().as_bytes();
        // SAFETY: The caller keeps the sink live. The token owns the borrowed text.
        unsafe { (self.callback)(self.data, token.token_id, bytes.as_ptr(), bytes.len()) != 0 }
    }
}

/// Run one independent text request on the engine owner thread. Native
/// streaming commits prefixes. Transactional workflows can defer delivery
/// until turn commit. Returns exactly one terminal outcome.
/// # Safety
/// Use an exclusively held live engine and a fresh request created for it.
/// Supply prompt_len readable UTF-8 bytes, a positive token limit and a
/// callback with user_data valid for serial use by the generation thread
/// through return. Never unwind, reenter or free the engine in the callback.
/// Cancellation is allowed, including from the callback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oge_engine_stream(
    engine: *mut OgeEngine,
    request: *const OgeGeneration,
    prompt: *const u8,
    prompt_len: usize,
    max_new_tokens: usize,
    callback: OgeTokenFn,
    user_data: *mut c_void,
) -> OgeFinish {
    // SAFETY: both public entry points require the same live buffers and handles.
    unsafe {
        stream(
            engine,
            request,
            prompt,
            prompt_len,
            max_new_tokens,
            callback,
            user_data,
            false,
        )
    }
}

/// Stream a complete JSON array of text messages using package.prompt_template.
/// Each message must contain only role (system, user or assistant) and content
/// (a string). Supply 1 to 4096 messages in at most 1 MiB of UTF-8.
/// # Safety
/// The engine, request, input bytes and callback obey oge_engine_stream's
/// lifetime, exclusivity and cancellation requirements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oge_engine_stream_chat(
    engine: *mut OgeEngine,
    request: *const OgeGeneration,
    prompt: *const u8,
    prompt_len: usize,
    max_new_tokens: usize,
    callback: OgeTokenFn,
    user_data: *mut c_void,
) -> OgeFinish {
    // SAFETY: both public entry points require the same live buffers and handles.
    unsafe {
        stream(
            engine,
            request,
            prompt,
            prompt_len,
            max_new_tokens,
            callback,
            user_data,
            true,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn stream(
    engine: *mut OgeEngine,
    request: *const OgeGeneration,
    prompt: *const u8,
    prompt_len: usize,
    max_new_tokens: usize,
    callback: OgeTokenFn,
    user_data: *mut c_void,
    chat: bool,
) -> OgeFinish {
    clear_last_error();
    guard("oge_engine_stream", OgeFinish::Error, || {
        let (Some(engine), Some(request), Some(callback)) = (
            unsafe { engine.as_mut() },
            unsafe { request.as_ref() },
            callback,
        ) else {
            set_last_error("oge_engine_stream: supply a live engine, request and token callback");
            return OgeFinish::Error;
        };
        if prompt.is_null() || prompt_len > isize::MAX as usize || max_new_tokens == 0 {
            set_last_error(
                "oge_engine_stream: supply a non-null prompt, valid byte length and positive max_new_tokens",
            );
            return OgeFinish::Error;
        }
        let prompt =
            match std::str::from_utf8(unsafe { std::slice::from_raw_parts(prompt, prompt_len) }) {
                Ok(text) => text,
                Err(error) => {
                    set_last_error(format!(
                        "oge_engine_stream: supply UTF-8 prompt bytes: {error}"
                    ));
                    return OgeFinish::Error;
                }
            };
        let mut sink = Sink {
            data: user_data,
            callback,
        };
        let result = request.0.deliver(
            &mut engine.0,
            |model| {
                if chat {
                    Ok(build_request(
                        model.text_chat_prompt(prompt)?,
                        max_new_tokens,
                    ))
                } else {
                    Ok(build_request(prompt, max_new_tokens))
                }
            },
            |token| {
                Ok(if sink.deliver(token) {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                })
            },
        );
        clear_last_error();
        match result {
            Ok(ControlFlow::Continue(reason)) => reason.into(),
            Ok(ControlFlow::Break(())) => OgeFinish::Cancelled,
            Err(error) => {
                set_last_error(format!("oge_engine_stream: {error:#}"));
                OgeFinish::Error
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_at_prefill_and_decode_boundaries_then_retry() {
        use crate::{oge_engine_free, oge_engine_load};
        use nxrt_engine::GenerationBoundary;
        use std::ffi::CString;
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        };
        use std::time::Duration;

        unsafe extern "C" fn receive(data: *mut c_void, id: u32, _: *const u8, _: usize) -> u8 {
            // SAFETY: synchronous callback into an exclusively borrowed vector.
            unsafe { (*data.cast::<Vec<u32>>()).push(id) };
            1
        }
        let path = CString::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm"
        ))
        .unwrap();
        // SAFETY: the engine stays on this thread. Each request outlives both
        // the synchronous stream and the scoped thread borrowing it to cancel.
        unsafe {
            let engine = oge_engine_load(path.as_ptr());
            assert!(!engine.is_null());
            let run = |request: &OgeGeneration| {
                let mut ids = Vec::<u32>::new();
                let finish = oge_engine_stream(
                    engine,
                    request,
                    b"a".as_ptr(),
                    1,
                    3,
                    Some(receive),
                    (&raw mut ids).cast(),
                );
                (finish, ids)
            };
            let complete = || {
                let request = oge_generation_new(engine);
                assert!(!request.is_null());
                let result = run(&*request);
                oge_generation_free(request);
                result
            };
            let expected = complete();
            assert_eq!(expected.0, OgeFinish::MaxTokens);
            assert_eq!(expected.1.len(), 3);
            for stop in [1, 2] {
                let (reached, wait) = mpsc::channel();
                let (resume, stopped) = mpsc::channel();
                let stopped = Mutex::new(stopped);
                let forwards = Arc::new(AtomicUsize::new(0));
                let observed = forwards.clone();
                let control = GenerationControl::new().with_checkpoint(move |boundary| {
                    if boundary == GenerationBoundary::AfterDecoderForward
                        && observed.fetch_add(1, Ordering::SeqCst) + 1 == stop
                    {
                        reached.send(())?;
                        stopped
                            .lock()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(10))?;
                    }
                    Ok(())
                });
                let request = oge_generation_new(engine);
                assert!(!request.is_null());
                assert!((*engine).0.has_native_decode_session());
                (*request).0 = DecoderControl::new(&(*engine).0, control).unwrap();
                let shared = &*request;
                let (finish, ids) = std::thread::scope(|scope| {
                    scope.spawn(move || {
                        wait.recv_timeout(Duration::from_secs(10)).unwrap();
                        oge_generation_cancel(shared);
                        resume.send(()).unwrap();
                    });
                    run(shared)
                });
                oge_generation_free(request);
                assert_eq!(finish, OgeFinish::Cancelled);
                assert_eq!(forwards.load(Ordering::SeqCst), stop);
                assert_eq!(ids, expected.1[..stop - 1]);
                assert_eq!(complete(), expected);
            }
            oge_engine_free(engine);
        }
    }

    #[test]
    fn text_history_uses_admitted_template_and_fails_closed() {
        use crate::{oge_engine_free, oge_engine_load, oge_last_error};
        use std::ffi::{CStr, CString};
        unsafe extern "C" fn receive(data: *mut c_void, id: u32, _: *const u8, _: usize) -> u8 {
            // SAFETY: synchronous callback with the caller's exclusive vector.
            unsafe { (*data.cast::<Vec<u32>>()).push(id) };
            1
        }
        for (path, packaged) in [
            (
                concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../mobile/native/generation.nxrtpackage"
                ),
                true,
            ),
            (
                concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/tiny-llm"),
                false,
            ),
        ] {
            let path = CString::new(path).unwrap();
            // SAFETY: handles are exclusively owned and each input and callback
            // context stays live until synchronous streaming completes.
            unsafe {
                let engine = oge_engine_load(path.as_ptr());
                assert!(!engine.is_null());
                for json in ["[]", r#"[{"role":"user","content":"hello"}]"#] {
                    let request = oge_generation_new(engine);
                    let mut ids = Vec::<u32>::new();
                    let finish = oge_engine_stream_chat(
                        engine,
                        request,
                        json.as_ptr(),
                        json.len(),
                        4,
                        Some(receive),
                        (&raw mut ids).cast(),
                    );
                    if packaged && json != "[]" {
                        if finish == OgeFinish::Error {
                            panic!("{:?}", CStr::from_ptr(oge_last_error()));
                        }
                        assert_eq!(finish, OgeFinish::Eos);
                        assert_eq!(ids, [4, 5]);
                    } else {
                        assert_eq!(finish, OgeFinish::Error);
                        assert!(ids.is_empty());
                        assert!(!oge_last_error().is_null());
                        if !packaged {
                            assert!(
                                CStr::from_ptr(oge_last_error())
                                    .to_string_lossy()
                                    .contains("package.prompt_template")
                            );
                        }
                    }
                    oge_generation_free(request);
                }
                oge_engine_free(engine);
            }
        }
    }
}
