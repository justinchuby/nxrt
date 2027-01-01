//! Decoder ingress and foreign token selection on the Workflow model owner.
use super::{
    ModelState, NxrtModel, OrtStatus, create, failed, guard, inputs, invalid,
    stream::{NxrtStreamRun, Ports, Stream},
    text,
};
use nxrt_engine::{
    GenerateRequest, ProcessorContext, Sampler, TokenId,
    application::{
        decoder::{DecoderRunner, DecoderStream, ProgramTurn},
        transport::Limits,
    },
};
use std::{
    ffi::{c_char, c_void},
    path::PathBuf,
};

/// Open an independent decoder directory or managed text package on a worker.
/// Release the model with nxrt_release_workflow_model. This explicit decoder
/// binding has no inspected tensor descriptors.
/// # Safety
/// Borrow a UTF-8 path and writable output slot. Serialize model calls and release.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_open_decoder(
    path: *const c_char,
    out: *mut *mut NxrtModel,
) -> *mut OrtStatus {
    // SAFETY: the path and disjoint output are live for the call.
    unsafe {
        create(out, || {
            let path = PathBuf::from(text(path)?);
            let runner = DecoderRunner::open(&path, Default::default()).map_err(failed)?;
            Ok(NxrtModel {
                host: None,
                descriptors: "[]".into(),
                state: ModelState::Decoder(Box::new(runner)),
            })
        })
    }
}

/// Start an independent decoder turn. Supply raw UTF-8 (chat = 0) or a
/// complete JSON message array for the package template (chat = 1).
/// Use nxrt_text_next with a stream waiter. Output credit includes held steps.
/// # Safety
/// Borrow an idle decoder exclusively, length readable bytes and a disjoint
/// output slot until return. Release the run with nxrt_release_stream_run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_start_decoder(
    model: *mut NxrtModel,
    prompt: *const u8,
    length: usize,
    chat: i32,
    max_new_tokens: usize,
    items: usize,
    bytes: usize,
    out: *mut *mut NxrtStreamRun,
) -> *mut OrtStatus {
    // SAFETY: model, input and output borrows are live and disjoint.
    unsafe {
        create(out, || {
            let Some(NxrtModel {
                state: ModelState::Decoder(runner),
                ..
            }) = model.as_mut()
            else {
                return Err(invalid("open a decoder model before streaming"));
            };
            let output = Limits {
                items: std::num::NonZeroUsize::new(items)
                    .ok_or_else(|| invalid("set a positive decoder queue item limit"))?,
                bytes: std::num::NonZeroUsize::new(bytes)
                    .ok_or_else(|| invalid("set a positive decoder queue byte limit"))?,
            };
            if max_new_tokens == 0 {
                return Err(invalid("provide a positive max_new_tokens"));
            }
            let prompt = std::str::from_utf8(inputs(prompt, length)?)
                .map_err(|e| invalid(format!("supply valid UTF-8 prompt bytes: {e}")))?
                .to_owned();
            let chat = match chat {
                0 => false,
                1 => true,
                _ => return Err(invalid("set chat to 0 for raw text or 1 for messages")),
            };
            let runner = match runner.as_mut() {
                DecoderRunner::Program(owner) => {
                    let run = owner
                        .start(ProgramTurn {
                            prompt,
                            chat,
                            limit: max_new_tokens,
                            output,
                        })
                        .map_err(failed)?;
                    return Ok(NxrtStreamRun(Stream::ProgramTurn(Ports::new(run, 0))));
                }
                DecoderRunner::Engine(owner) => owner,
            };
            let mut request = if chat {
                GenerateRequest::new(
                    runner
                        .call(move |engine| engine.text_chat_prompt(&prompt))
                        .map_err(failed)?,
                )
            } else {
                GenerateRequest::new(prompt)
            };
            request.options.max_new_tokens = max_new_tokens;
            let run = runner
                .start(DecoderStream { request, output })
                .map_err(failed)?;
            Ok(NxrtStreamRun(Stream::Decoder(Ports::new(run, 0))))
        })
    }
}

/// Choose one valid vocabulary ID from the processed logits. Borrow both
/// arrays only for this invocation. The generated prefix excludes the prompt.
pub type NxrtSampleFn = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        logits: *const f32,
        logits_len: usize,
        generated: *const u32,
        generated_len: usize,
        step: usize,
    ) -> u32,
>;
pub type NxrtSamplerFreeFn = Option<unsafe extern "C" fn(user_data: *mut c_void)>;

#[repr(C)]
pub struct NxrtSamplerVTable {
    pub user_data: *mut c_void,
    pub sample: NxrtSampleFn,
    pub name: *const c_char,
    pub free: NxrtSamplerFreeFn,
}

pub struct NxrtSampler {
    data: *mut c_void,
    select: unsafe extern "C" fn(*mut c_void, *const f32, usize, *const u32, usize, usize) -> u32,
    name: String,
    free: NxrtSamplerFreeFn,
}

// SAFETY: creation requires callbacks and data transferable to the owner thread.
unsafe impl Send for NxrtSampler {}

impl Drop for NxrtSampler {
    fn drop(&mut self) {
        if let Some(free) = self.free {
            // SAFETY: the sole owner invokes the destructor exactly once.
            unsafe { free(self.data) };
        }
    }
}

impl Sampler for NxrtSampler {
    fn sample(
        &mut self,
        logits: &[f32],
        context: &ProcessorContext,
        _: &nxrt_engine::ProcessorAllocationScope,
    ) -> TokenId {
        // SAFETY: the slices live for this serial callback. Creation validated the function.
        unsafe {
            (self.select)(
                self.data,
                logits.as_ptr(),
                logits.len(),
                context.generated_tokens.as_ptr(),
                context.generated_tokens.len(),
                context.step,
            )
        }
    }
    fn name(&self) -> &str {
        &self.name
    }
}

/// Transfer user_data on success only. The optional name is copied.
/// # Safety
/// Provide a writable output and a valid sample callback. Callbacks must be
/// safe on the owner or releasing thread, never unwind, retain borrowed arrays
/// or reenter the model. Keep callbacks and data live through destruction.
/// A non-null name must point to a NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_create_sampler(
    table: NxrtSamplerVTable,
    out: *mut *mut NxrtSampler,
) -> *mut OrtStatus {
    // SAFETY: the output and optional name are borrowed as documented.
    unsafe {
        create(out, || {
            let select = table
                .sample
                .ok_or_else(|| invalid("provide a token selection callback"))?;
            let name = if table.name.is_null() {
                "foreign"
            } else {
                text(table.name)?
            };
            Ok(NxrtSampler {
                data: table.user_data,
                select,
                name: name.into(),
                free: table.free,
            })
        })
    }
}

/// # Safety
/// Release an unused sampler once or pass null. Generation consumes its sampler.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_sampler(sampler: *mut NxrtSampler) {
    if !sampler.is_null() {
        // SAFETY: the caller returns exclusive ownership.
        let _ = std::panic::catch_unwind(|| unsafe { drop(Box::from_raw(sampler)) });
    }
}

/// An independent UTF-8 result that can outlive the decoder.
pub struct NxrtGeneratedText(nxrt_engine::Utf8Text);

/// Collect one turn. A null sampler uses engine selection. A supplied sampler
/// is consumed even on failure, including invalid model, prompt or output.
/// # Safety
/// Exclusively borrow a decoder, a UTF-8 C string and disjoint output slot.
/// Transfer a fresh sampler or null. Release the result with nxrt_release_generated_text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_generate_decoder(
    model: *mut NxrtModel,
    prompt: *const c_char,
    max_new_tokens: usize,
    sampler: *mut NxrtSampler,
    out: *mut *mut NxrtGeneratedText,
) -> *mut OrtStatus {
    // SAFETY: take ownership before validating any other argument.
    let sampler = (!sampler.is_null()).then(|| unsafe { Box::from_raw(sampler) });
    // SAFETY: the caller grants the documented prompt, model and output borrows.
    unsafe {
        create(out, move || {
            let Some(NxrtModel {
                state: ModelState::Decoder(runner),
                ..
            }) = model.as_mut()
            else {
                return Err(invalid("open a decoder model before generating text"));
            };
            if max_new_tokens == 0 {
                return Err(invalid("provide a positive max_new_tokens"));
            }
            if prompt.is_null() {
                return Err(invalid("provide a UTF-8 decoder prompt"));
            }
            let prompt = text(prompt)?.to_owned();
            let runner = match runner.as_mut() {
                DecoderRunner::Program(owner) => {
                    return owner
                        .call(move |model| {
                            model
                                .generate(
                                    &prompt,
                                    max_new_tokens,
                                    sampler.map(|s| s as Box<dyn Sampler>),
                                )
                                .map(NxrtGeneratedText)
                        })
                        .map_err(failed);
                }
                DecoderRunner::Engine(owner) => owner,
            };
            let mut request = GenerateRequest::new(prompt);
            request.options.max_new_tokens = max_new_tokens;
            runner
                .call(move |engine| {
                    let result = match sampler {
                        Some(sampler) => engine.generate_with_sampler(request, sampler),
                        None => engine.generate(request),
                    }?;
                    Ok(NxrtGeneratedText(result.text))
                })
                .map_err(failed)
        })
    }
}

/// Borrow UTF-8 bytes, including any embedded NUL, until the result is released.
/// # Safety
/// Provide a live result and writable, disjoint byte pointer and length slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_generated_text_bytes(
    result: *const NxrtGeneratedText,
    bytes: *mut *const u8,
    len: *mut usize,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: the borrow and output slots are valid per contract.
        let (Some(result), Some(bytes), Some(len)) =
            (unsafe { (result.as_ref(), bytes.as_mut(), len.as_mut()) })
        else {
            return Err(invalid(
                "provide a generation result and byte pointer and length outputs",
            ));
        };
        *bytes = result.0.as_str().as_ptr();
        *len = result.0.as_str().len();
        Ok(())
    })
}

/// # Safety
/// Release an owned result once after reading it or pass null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_generated_text(result: *mut NxrtGeneratedText) {
    if !result.is_null() {
        // SAFETY: the caller returns exclusive ownership.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(result))
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        nxrt_get_error_message, nxrt_release_status, workflow::nxrt_release_workflow_model,
    };
    use std::{
        ffi::{CStr, CString},
        ptr,
    };

    unsafe fn failure(status: *mut OrtStatus) -> String {
        assert!(!status.is_null());
        // SAFETY: the test transfers one owned error and reads before release.
        unsafe {
            let message = CStr::from_ptr(nxrt_get_error_message(status))
                .to_string_lossy()
                .into_owned();
            nxrt_release_status(status);
            message
        }
    }

    unsafe fn sampler(table: NxrtSamplerVTable) -> *mut NxrtSampler {
        let mut handle = ptr::null_mut();
        // SAFETY: the test provides serial callbacks and live storage.
        assert!(unsafe { nxrt_create_sampler(table, &mut handle) }.is_null());
        assert!(!handle.is_null());
        handle
    }

    use std::sync::atomic::{AtomicUsize, Ordering};

    // A foreign "sampler" that always picks the last token id, exercised through
    // the real extern "C" callback path (no model needed).
    unsafe extern "C" fn last_token_sample(
        _user_data: *mut c_void,
        _logits: *const f32,
        logits_len: usize,
        _generated: *const u32,
        _generated_len: usize,
        _step: usize,
    ) -> u32 {
        (logits_len - 1) as u32
    }

    #[test]
    fn foreign_sampler_invokes_callback() {
        let vtable = NxrtSamplerVTable {
            user_data: ptr::null_mut(),
            sample: Some(last_token_sample),
            name: c"last_token".as_ptr(),
            free: None,
        };
        let mut sampler = unsafe { Box::from_raw(sampler(vtable)) };
        assert_eq!(sampler.name(), "last_token");

        let logits = [0.5_f32, 9.0, 0.1];
        let context = ProcessorContext::default();
        assert_eq!(
            sampler.sample(
                &logits,
                &context,
                &nxrt_engine::ProcessorAllocationScope::standalone(1024)
            ),
            2
        );
    }

    static FREE_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn counting_free(_user_data: *mut c_void) {
        FREE_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "C" fn zero_sample(
        _user_data: *mut c_void,
        _logits: *const f32,
        _logits_len: usize,
        _generated: *const u32,
        _generated_len: usize,
        _step: usize,
    ) -> u32 {
        0
    }

    #[test]
    fn free_callback_runs_exactly_once_on_drop() {
        FREE_CALLS.store(0, Ordering::SeqCst);
        let vtable = NxrtSamplerVTable {
            user_data: ptr::null_mut(),
            sample: Some(zero_sample),
            name: ptr::null(),
            free: Some(counting_free),
        };
        let sampler = unsafe { sampler(vtable) };
        assert!(!sampler.is_null());
        unsafe { nxrt_release_sampler(sampler) };
        assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn null_name_defaults_and_null_free_is_noop() {
        let vtable = NxrtSamplerVTable {
            user_data: ptr::null_mut(),
            sample: Some(zero_sample),
            name: ptr::null(),
            free: None,
        };
        let sampler = unsafe { Box::from_raw(sampler(vtable)) };
        assert_eq!(sampler.name(), "foreign");
        drop(sampler); // no free callback -> must not crash
    }

    #[test]
    fn missing_callback_retains_caller_ownership() {
        let mut handle = ptr::null_mut();
        let mut drops = 0u32;
        unsafe extern "C" fn release(context: *mut c_void) {
            // SAFETY: the test keeps this counter alive.
            unsafe { *context.cast::<u32>() += 1 };
        }
        let table = NxrtSamplerVTable {
            user_data: ptr::from_mut(&mut drops).cast(),
            sample: None,
            name: ptr::null(),
            free: Some(release),
        };
        // SAFETY: null callbacks must be rejected without taking ownership.
        unsafe {
            assert!(failure(nxrt_create_sampler(table, &mut handle)).contains("callback"));
            assert!(handle.is_null());
            nxrt_release_sampler(handle);
            nxrt_release_generated_text(ptr::null_mut());
        }
        assert_eq!(drops, 0);
    }

    #[test]
    fn native_generation_consumes_foreign_sampler_on_success_and_failure() {
        #[derive(Default)]
        struct Probe {
            calls: Vec<(usize, usize, usize)>,
            frees: usize,
            invalid: bool,
        }
        unsafe extern "C" fn choose(
            context: *mut c_void,
            _logits: *const f32,
            vocab: usize,
            _generated: *const u32,
            len: usize,
            step: usize,
        ) -> u32 {
            // SAFETY: The synchronous test holds the probe until destruction.
            let probe = unsafe { &mut *context.cast::<Probe>() };
            probe.calls.push((vocab, len, step));
            if probe.invalid && step == 1 {
                u32::MAX
            } else {
                17
            }
        }
        unsafe extern "C" fn release(context: *mut c_void) {
            // SAFETY: The probe outlives the consumed sampler.
            unsafe { (*context.cast::<Probe>()).frees += 1 };
        }
        let path = CString::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm"
        ))
        .unwrap();
        // SAFETY: The engine and prompt remain live through each call. Every
        // call takes a fresh sampler, and only non-null strings are read.
        unsafe {
            let mut engine = ptr::null_mut();
            let status = nxrt_open_decoder(path.as_ptr(), &mut engine);
            assert!(status.is_null(), "{}", failure(status));
            for invalid in [false, true, false] {
                let mut probe = Probe {
                    invalid,
                    ..Default::default()
                };
                let sampler = sampler(NxrtSamplerVTable {
                    user_data: std::ptr::from_mut(&mut probe).cast(),
                    sample: Some(choose),
                    name: c"probe".as_ptr(),
                    free: Some(release),
                });
                let mut text = ptr::null_mut();
                let status = nxrt_generate_decoder(engine, c"hi".as_ptr(), 2, sampler, &mut text);
                assert_eq!(probe.frees, 1);
                if invalid {
                    assert!(text.is_null());
                    assert!(failure(status).contains("vocabulary"));
                } else {
                    assert!(status.is_null(), "{}", failure(status));
                    let mut bytes = ptr::null();
                    let mut len = 0;
                    assert!(nxrt_generated_text_bytes(text, &mut bytes, &mut len).is_null());
                    let output =
                        std::str::from_utf8(std::slice::from_raw_parts(bytes, len)).unwrap();
                    assert_eq!(output.matches("tok17").count(), 2, "{output}");
                    nxrt_release_generated_text(text);
                }
                assert_eq!(probe.calls, [(32, 0, 0), (32, 1, 1)]);
            }
            nxrt_release_workflow_model(engine);
        }
    }
}
