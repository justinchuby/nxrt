//! Snapshot completion and append-only UTF-8 stream delivery.
use super::{
    ModelState, NxrtModel, OrtStatus, admission, create, failed, guard, invalid,
    stream::{NxrtStreamRun, Ports, Stream, Summary},
};
use nxrt_engine::{
    application::{
        StreamOutcome, StreamRequest, StreamRunner, TokenEvent, TokenPrompt, TokenRendering,
        TokenStream,
        completion::{Completion, Snapshot},
        decoder::{DecoderOutcome, DecoderToken},
        transport::{Delivery, Lease, Limits},
    },
    transcription::transducer::Step,
};
use std::{num::NonZeroUsize, ptr};

/// Prepare all declared completion programs on one owner.
/// # Safety
/// Exclusively borrow an inspected model on the owner thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_prepare_completion(model: *mut NxrtModel) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: owner grants exclusive access for preparation.
        let m = unsafe { model.as_mut() }
            .ok_or_else(|| invalid("inspect a completion package first"))?;
        let _permit = admission::enter(m.host.as_ref())?;
        if !matches!(m.state, ModelState::Inspected(_)) {
            return Err(invalid(
                "consumed inspection, inspect a new completion package",
            ));
        }
        if let ModelState::Inspected(inspection) =
            std::mem::replace(&mut m.state, ModelState::Failed)
        {
            m.state = ModelState::Completion(Box::new(
                StreamRunner::prepare(move || inspection.prepare_completion(), m.host.clone())
                    .map_err(failed)?,
            ));
        }
        Ok(())
    })
}

/// Start one independent completion with a fixed UTF-8 prompt.
/// Positive bounds for rendering a package-owned conversation template.
/// Optional tools_json is a NUL-terminated UTF-8 JSON tool declaration.
#[repr(C)]
pub struct NxrtChatOptions {
    pub max_rendered_bytes: usize,
    pub max_operations: u64,
    pub tools_json: *const std::ffi::c_char,
}

/// Supply a v3 generation interface on a prepared tensor program to receive
/// token events. Set render_text to 1 for generated UTF-8 replacement snapshots
/// or 2 to include the prompt. Use 0 for IDs only. Pass null and 0 on a prepared snapshot completion model.
/// Pass null chat for a raw prompt. With chat options, supply a named v3
/// interface and a UTF-8 JSON array of role/content messages in prompt.
/// Pass a UTF-8 JSON sampling object to replace the package policy for this
/// request, or zero sampling bytes to use the package policy. Include a seed
/// in the sampling object for reproducible categorical selection.
/// # Safety
/// Borrow the optional NUL-terminated UTF-8 interface name, chat options
/// and their strings, exclusive model and writable out slot. Prompt and
/// nonempty sampling buffers must be readable for their declared byte lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_start_completion(
    model: *mut NxrtModel,
    interface_name: *const std::ffi::c_char,
    chat: *const NxrtChatOptions,
    prompt: *const u8,
    length: usize,
    sampling: *const u8,
    sampling_len: usize,
    render_text: i32,
    max_prompt: usize,
    max_new: usize,
    items: usize,
    bytes: usize,
    out: *mut *mut NxrtStreamRun,
) -> *mut OrtStatus {
    // SAFETY: the caller grants exclusive access and valid input through return.
    unsafe {
        create(out, || {
            let m = model
                .as_mut()
                .ok_or_else(|| invalid("provide a prepared completion model"))?;
            if !chat.is_null() && interface_name.is_null() {
                return Err(invalid("select a named v3 generation interface for chat"));
            }
            if !matches!(render_text, 0..=2) || (render_text != 0 && interface_name.is_null()) {
                return Err(invalid(
                    "set render_text to 0 or, for a named generation interface, 1 or 2",
                ));
            }
            if prompt.is_null() || length == 0 || length > isize::MAX as usize {
                return Err(invalid("supply a nonempty UTF-8 prompt"));
            }
            let prompt = std::str::from_utf8(std::slice::from_raw_parts(prompt, length))
                .map_err(|e| invalid(format!("supply valid UTF-8 prompt bytes: {e}")))?;
            let selection = if sampling_len == 0 {
                Default::default()
            } else {
                if sampling.is_null() || sampling_len > isize::MAX as usize {
                    return Err(invalid("provide readable sampling policy bytes"));
                }
                nxrt_engine::pipeline::program::SelectionRequest::from_sampling_json(
                    std::slice::from_raw_parts(sampling, sampling_len),
                )
                .map_err(|e| invalid(format!("sampling: {e:#}")))?
            };
            let positive = |n, field: &str| {
                NonZeroUsize::new(n)
                    .ok_or_else(|| invalid(format!("completion {field} must be positive")))
            };
            let max_prompt_tokens = positive(max_prompt, "max_prompt")?;
            let max_new_tokens = positive(max_new, "max_new")?;
            let output = Limits {
                items: positive(items, "items")?,
                bytes: positive(bytes, "bytes")?,
            };
            let stream = match &mut m.state {
                ModelState::Resident(runner) if !interface_name.is_null() => {
                    let request = TokenStream {
                        rendering: match render_text {
                            1 => TokenRendering::Generated,
                            2 => TokenRendering::WithPrompt,
                            _ => TokenRendering::Ids,
                        },
                        interface: super::text(interface_name)?.to_owned(),
                        prompt: if let Some(chat) = chat.as_ref() {
                            let limits = nxrt_engine::application::TemplateLimits {
                                max_output_bytes: positive(
                                    chat.max_rendered_bytes,
                                    "max_rendered_bytes",
                                )?,
                                max_operations: std::num::NonZeroU64::new(chat.max_operations)
                                    .ok_or_else(|| {
                                        invalid("chat max_operations must be positive")
                                    })?,
                            };
                            let tools = if chat.tools_json.is_null() {
                                None
                            } else {
                                Some(super::text(chat.tools_json)?)
                            };
                            TokenPrompt::chat_json(prompt, tools, limits, max_prompt_tokens)
                                .map_err(|e| invalid(format!("chat: {e:#}")))?
                        } else {
                            TokenPrompt::Text {
                                prompt: prompt.to_owned(),
                                max_tokens: max_prompt_tokens,
                            }
                        },
                        limit: max_new_tokens.get(),
                        selection,
                        step: None,
                        output,
                    };
                    Stream::Tokens(Ports::new(runner.start_tokens(request).map_err(failed)?, 0))
                }
                ModelState::Prepared { unavailable, .. } if !interface_name.is_null() => {
                    let key = super::text(interface_name)?;
                    return Err(invalid(unavailable.get(key).cloned().unwrap_or_else(|| {
                        format!("generation interface {key:?} is not declared on this entry, select its owning logits program")
                    })));
                }
                ModelState::Completion(runner) if interface_name.is_null() => {
                    let request = Completion {
                        selection,
                        prompt: prompt.to_owned(),
                        max_prompt_tokens,
                        max_new_tokens,
                        output,
                    };
                    Stream::Completion(Ports::new(runner.start(request).map_err(failed)?, 0))
                }
                _ => {
                    return Err(invalid(
                        "select a declared generation interface on its prepared v3 tensor program, or omit the interface on a snapshot completion model",
                    ));
                }
            };
            Ok(NxrtStreamRun(stream))
        })
    }
}

pub struct NxrtTextStep(Text);
enum Text {
    Append(Lease<Step>),
    Replace(Lease<Snapshot>),
    Token(Lease<TokenEvent>),
    Decoder(Lease<DecoderToken>),
}

#[repr(C)]
#[derive(Default)]
pub enum NxrtFinish {
    #[default]
    None = 0,
    MaxTokens = 1,
    Eos = 2,
    StopSequence = 3,
    Length = 4,
    IndentationLimit = 5,
    PredictionTimeLimit = 6,
    ToolCalls = 7,
    Other = 8,
}

trait TextOutcome: Summary {
    fn finish(&self) -> NxrtFinish {
        NxrtFinish::None
    }
}
impl TextOutcome for StreamOutcome {}
impl TextOutcome for DecoderOutcome {
    fn finish(&self) -> NxrtFinish {
        use nxrt_engine::FinishReason;
        let Self::Finished(reason) = self else {
            return NxrtFinish::None;
        };
        match reason {
            FinishReason::MaxTokens => NxrtFinish::MaxTokens,
            FinishReason::EosToken => NxrtFinish::Eos,
            FinishReason::StopSequence { .. } => NxrtFinish::StopSequence,
            FinishReason::Length => NxrtFinish::Length,
            FinishReason::IndentationLimit => NxrtFinish::IndentationLimit,
            FinishReason::PredictionTimeLimit => NxrtFinish::PredictionTimeLimit,
            FinishReason::ToolCalls => NxrtFinish::ToolCalls,
            _ => NxrtFinish::Other,
        }
    }
}

#[repr(C)]
#[derive(Default)]
pub struct NxrtStepInfo {
    /// 1 appends a transducer delta. 2 replaces the complete decoded text.
    /// 3 delivers an ID, consumed rows and optional generated replacement text.
    /// 4 appends an incremental decoder fragment and delivers its token ID.
    pub operation: i32,
    /// Decoder terminal reason at status 2.
    pub finish: NxrtFinish,
    pub text: *const u8,
    pub text_len: usize,
    pub elapsed_ns: u64,
    /// Set on final padding steps of an append stream.
    pub flushing: i32,
    /// Replacement fields. Stop tokens leave the text unchanged.
    pub token: u32,
    pub stopped: i32,
    pub changed: i32,
    pub rows: usize,
    pub feedback_bytes: usize,
}
impl Text {
    fn info(&self) -> NxrtStepInfo {
        let (s, elapsed, mut info) = match self {
            Self::Decoder(v) => {
                return NxrtStepInfo {
                    operation: 4,
                    text: v.text.as_ptr(),
                    text_len: v.text.len(),
                    token: v.id,
                    ..Default::default()
                };
            }
            Self::Token(v) => {
                let text = v.text.as_deref().unwrap_or_default();
                return NxrtStepInfo {
                    operation: 3,
                    text: text.as_ptr(),
                    text_len: text.len(),
                    token: v.token,
                    stopped: i32::from(v.stopped),
                    rows: v.consumed,
                    elapsed_ns: v.elapsed.as_nanos().try_into().unwrap_or(u64::MAX),
                    feedback_bytes: v.feedback_bytes,
                    changed: i32::from(v.changed),
                    ..Default::default()
                };
            }
            Self::Append(v) => (
                &v.delta,
                v.elapsed,
                NxrtStepInfo {
                    operation: 1,
                    flushing: i32::from(v.flushing),
                    ..Default::default()
                },
            ),
            Self::Replace(v) => (
                &v.text,
                v.elapsed,
                NxrtStepInfo {
                    operation: 2,
                    token: v.token,
                    stopped: i32::from(v.stop),
                    changed: i32::from(v.changed),
                    rows: v.rows,
                    feedback_bytes: v.feedback_bytes,
                    ..Default::default()
                },
            ),
        };
        info.text = s.as_ptr();
        info.text_len = s.len();
        info.elapsed_ns = elapsed.as_nanos().try_into().unwrap_or(u64::MAX);
        info
    }
}

fn read<R: StreamRequest>(
    r: &Ports<R>,
    wrap: impl FnOnce(Lease<R::Output>) -> Text,
    out: &mut *mut NxrtTextStep,
    info: &mut NxrtStepInfo,
) -> Result<i32, super::Error>
where
    R::Outcome: TextOutcome,
{
    let mut reader = r
        .reader
        .try_lock()
        .map_err(|_| invalid("use one text reader"))?;
    Ok(match reader.try_next() {
        Delivery::Pending => 0,
        Delivery::End => 4,
        Delivery::Terminal(s) => {
            *info = NxrtStepInfo {
                finish: s.finish(),
                ..Default::default()
            };
            s.summary()?.0
        }
        Delivery::Publication(step) => {
            let lease = Box::new(NxrtTextStep(wrap(step)));
            *info = lease.0.info();
            *out = Box::into_raw(lease);
            1
        }
    })
}

/// Status 0 pending, 1 step, 2 completed, 3 cancelled, 4 end.
/// UTF-8 is valid until nxrt_release_text_step returns its queue credit.
/// # Safety
/// Borrow a live run with one reader and independent writable output slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_text_next(
    run: *const NxrtStreamRun,
    out: *mut *mut NxrtTextStep,
    info: *mut NxrtStepInfo,
    status: *mut i32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: independent live slots are borrowed for this call.
        let (Some(r), Some(out), Some(info), Some(status)) =
            (unsafe { (run.as_ref(), out.as_mut(), info.as_mut(), status.as_mut()) })
        else {
            return Err(invalid(
                "provide a live text run, step, info and status slots",
            ));
        };
        *out = ptr::null_mut();
        *status = match &r.0 {
            Stream::Transducer(p) => read(p, Text::Append, out, info)?,
            Stream::Decoder(p) => read(p, Text::Decoder, out, info)?,
            Stream::Tokens(p) => read(p, Text::Token, out, info)?,
            Stream::Completion(p) => read(p, Text::Replace, out, info)?,
            _ => {
                return Err(invalid(
                    "start a decoder, transducer or completion before reading text steps",
                ));
            }
        };
        Ok(())
    })
}

/// # Safety
/// Pass null or an owned text step exactly once after copying its text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_text_step(step: *mut NxrtTextStep) {
    if !step.is_null() {
        // SAFETY: ownership returns exactly once.
        drop(unsafe { Box::from_raw(step) });
    }
}
