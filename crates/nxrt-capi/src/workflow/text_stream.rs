//! Generation over a prepared tensor program and shared text stream delivery.
use super::{
    ModelState, NxrtModel, OrtStatus, create, failed, guard, invalid,
    stream::{NxrtStreamRun, Ports, Stream, Summary},
};
use nxrt_engine::{
    application::{
        StreamOutcome, StreamRequest, TokenEvent, TokenPrompt, TokenRendering, TokenStream,
        decoder::{DecoderOutcome, DecoderToken},
        transport::{Delivery, Lease, Limits},
    },
    transcription::transducer::Step,
};
use std::{num::NonZeroUsize, ptr};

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
/// or 2 to include the prompt. Use 0 for IDs only.
/// Set max_new to zero to validate and finish without executing a graph.
/// Pass null chat for a raw prompt. With chat options, supply a named v3
/// interface and a UTF-8 JSON array of role/content messages in prompt.
/// Pass a UTF-8 JSON sampling object to replace the package policy for this
/// request, or zero sampling bytes to use the package policy. Include a seed
/// in the sampling object for reproducible categorical selection.
/// # Safety
/// Borrow the NUL-terminated UTF-8 interface name, optional chat options
/// and their strings, exclusive model and writable out slot. Prompt and
/// nonempty sampling buffers must be readable for their declared byte lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_start_tokens(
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
    // SAFETY: same caller contract, with no attachment.
    unsafe {
        nxrt_start_tokens_with_image(
            model,
            interface_name,
            chat,
            ptr::null(),
            prompt,
            length,
            sampling,
            sampling_len,
            render_text,
            max_prompt,
            max_new,
            items,
            bytes,
            out,
        )
    }
}

/// Like nxrt_start_tokens, with optional oriented RGB pixels. A non-null
/// image requires chat options and exactly one user image part in the history.
/// The stream owns a copy until the turn ends.
/// # Safety
/// Same requirements as nxrt_start_tokens. Borrow the optional value through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_start_tokens_with_image(
    model: *mut NxrtModel,
    interface_name: *const std::ffi::c_char,
    chat: *const NxrtChatOptions,
    image: *const super::OrtValue,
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
                .ok_or_else(|| invalid("provide a prepared tensor program"))?;
            if !image.is_null() && chat.is_null() {
                return Err(invalid("supply chat options with an image"));
            }
            let key = super::text(interface_name)?;
            if key.is_empty() {
                return Err(invalid("select a named generation interface"));
            }
            let rendering = match render_text {
                0 => TokenRendering::Ids,
                1 => TokenRendering::Generated,
                2 => TokenRendering::WithPrompt,
                _ => return Err(invalid("set render_text to 0, 1 or 2")),
            };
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
            let output = Limits {
                items: positive(items, "items")?,
                bytes: positive(bytes, "bytes")?,
            };
            let stream = match &mut m.state {
                ModelState::Resident(runner) => {
                    let request = TokenStream {
                        rendering,
                        interface: key.to_owned(),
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
                            let mut request =
                                TokenPrompt::chat_json(prompt, tools, limits, max_prompt_tokens)
                                    .map_err(|e| invalid(format!("chat: {e:#}")))?;
                            if let Some(value) = image.as_ref() {
                                let TokenPrompt::Chat { image, .. } = &mut request else {
                                    return Err(invalid("supply chat messages with an image"));
                                };
                                let pixels =
                                    nxrt_engine::application::TensorPacket::copy(&value.inner)
                                        .map_err(failed)?
                                        .into_tensor();
                                *image = Some(std::sync::Arc::new(pixels));
                            }
                            request
                        } else {
                            TokenPrompt::Text {
                                prompt: prompt.to_owned(),
                                max_tokens: max_prompt_tokens,
                            }
                        },
                        limit: max_new,
                        selection,
                        step: None,
                        output,
                    };
                    Stream::Tokens(Ports::new(runner.start_tokens(request).map_err(failed)?, 0))
                }
                ModelState::Prepared { unavailable, .. } => {
                    return Err(invalid(unavailable.get(key).cloned().unwrap_or_else(|| {
                        format!("generation interface {key:?} is not declared on this entry, select its owning logits program")
                    })));
                }
                _ => {
                    return Err(invalid(
                        "select a declared generation interface on its prepared v3 tensor program",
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
    /// 1 appends a transducer delta.
    /// 3 delivers an ID, consumed rows and optional replacement text.
    /// 4 appends an incremental decoder fragment and delivers its token ID.
    pub operation: i32,
    /// Decoder terminal reason at status 2.
    pub finish: NxrtFinish,
    pub text: *const u8,
    pub text_len: usize,
    pub elapsed_ns: u64,
    /// Set on final padding steps of an append stream.
    pub flushing: i32,
    /// Token fields. Stop tokens leave the text unchanged.
    pub token: u32,
    pub stopped: i32,
    pub changed: i32,
    pub rows: usize,
    pub feedback_bytes: usize,
}
impl Text {
    fn info(&self) -> NxrtStepInfo {
        match self {
            Self::Decoder(v) => NxrtStepInfo {
                operation: 4,
                text: v.text.as_ptr(),
                text_len: v.text.len(),
                token: v.id,
                ..Default::default()
            },
            Self::Token(v) => {
                let text = v.text.as_deref().unwrap_or_default();
                NxrtStepInfo {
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
                }
            }
            Self::Append(v) => NxrtStepInfo {
                operation: 1,
                text: v.delta.as_ptr(),
                text_len: v.delta.len(),
                elapsed_ns: v.elapsed.as_nanos().try_into().unwrap_or(u64::MAX),
                flushing: i32::from(v.flushing),
                ..Default::default()
            },
        }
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
            Stream::ProgramTurn(p) => read(p, Text::Decoder, out, info)?,
            Stream::Tokens(p) => read(p, Text::Token, out, info)?,
            _ => {
                return Err(invalid(
                    "start a decoder, transducer or token stream before reading text steps",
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
