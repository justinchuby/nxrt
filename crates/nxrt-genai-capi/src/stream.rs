//! One-shot, synchronous delivery for language bindings with an owner thread.
use super::{OgeEngine, build_request, clear_last_error, guard, set_last_error};
use nxrt_engine::pipeline::StreamingGenerationControl;
use nxrt_engine::{
    FinishReason, GenerateToken, GenerationCancelled, GenerationControl, ToolCallPolicy,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};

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
pub struct OgeGeneration {
    used: AtomicBool,
    stopped: AtomicBool,
    control: Control,
}

enum Control {
    Native(StreamingGenerationControl),
    Workflow(GenerationControl),
}

impl OgeGeneration {
    fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        match &self.control {
            Control::Native(control) => {
                control.cancel();
            }
            Control::Workflow(control) => {
                control.cancel();
            }
        }
    }
}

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
        let control = if engine.0.has_native_decode_session() {
            Control::Native(StreamingGenerationControl::new())
        } else {
            Control::Workflow(GenerationControl::new())
        };
        Box::into_raw(Box::new(OgeGeneration {
            used: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
            control,
        }))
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
            request.stop();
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

// A workflow can wrap a callback failure after the turn has committed.
// Mark just this transport signal. A concurrent model failure stays an error.
#[derive(Debug)]
struct StopDelivery;

impl std::fmt::Display for StopDelivery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("consumer stopped token delivery")
    }
}

impl std::error::Error for StopDelivery {}

fn cancelled(error: &anyhow::Error) -> bool {
    error.is::<GenerationCancelled>() || error.chain().any(|cause| cause.is::<StopDelivery>())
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
        if matches!(request.control, Control::Native(_)) != engine.0.has_native_decode_session()
            || request.used.swap(true, Ordering::AcqRel)
        {
            set_last_error(
                "oge_engine_stream: create a fresh request for this engine with oge_generation_new",
            );
            return OgeFinish::Error;
        }
        if request.stopped.load(Ordering::Acquire) {
            return OgeFinish::Cancelled;
        }
        let mut sink = Sink {
            data: user_data,
            callback,
        };
        let mut deliver = |token| {
            if request.stopped.load(Ordering::Acquire) || !sink.deliver(token) {
                request.stop();
                return Err(StopDelivery.into());
            }
            Ok(())
        };
        let input = if chat {
            match engine.0.text_chat_prompt(prompt) {
                Ok(ids) => build_request(ids, max_new_tokens),
                Err(error) => {
                    set_last_error(format!("oge_engine_stream_chat: {error:#}"));
                    return OgeFinish::Error;
                }
            }
        } else {
            build_request(prompt, max_new_tokens)
        };
        let result = match &request.control {
            Control::Native(control) => engine
                .0
                .generate_committed_stream_with_tool_policy_callbacks(
                    None,
                    input,
                    ToolCallPolicy::Disabled,
                    control.clone(),
                    None,
                    Some(&mut deliver),
                ),
            Control::Workflow(control) => engine.0.generate_with_control_callbacks(
                input,
                control.clone(),
                None,
                Some(&mut deliver),
            ),
        };
        clear_last_error();
        match result {
            Ok(_) if request.stopped.load(Ordering::Acquire) => OgeFinish::Cancelled,
            Ok(output) => output.finish_reason.into(),
            Err(error) if cancelled(&error) => OgeFinish::Cancelled,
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
        use std::sync::{Arc, Mutex, atomic::AtomicUsize, mpsc};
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
                assert!(matches!((*request).control, Control::Native(_)));
                (*request).control = Control::Native(control.into_streaming().unwrap());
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

    #[test]
    fn delivery_stop_survives_a_workflow_error_boundary() {
        #[derive(Debug)]
        struct DeliveryError(anyhow::Error);
        impl std::fmt::Display for DeliveryError {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("delivery failed after commit")
            }
        }
        impl std::error::Error for DeliveryError {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(self.0.as_ref())
            }
        }
        let wrap =
            |cause: anyhow::Error| anyhow::Error::new(DeliveryError(cause.context("token 0")));
        assert!(cancelled(&wrap(StopDelivery.into())));
        assert!(!cancelled(&wrap(anyhow::anyhow!(
            "consumer stopped token delivery"
        ))));
    }
}
