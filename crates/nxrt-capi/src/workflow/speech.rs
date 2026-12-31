//! Duplex transport for a prepared paired speech owner. No graph decisions
//! or decoding rules cross the boundary.
use super::{ModelState, NxrtModel, OrtStatus, admission, create, failed, guard, invalid, text};
use nxrt_engine::{
    application::transport::{self, Delivery, Epoch, Lease, Limits, Rejected},
    transcription::paired::{
        CaptionWindow, PcmPacket, SpeechControl, SpeechOutcome, SpeechOwner, SpeechRequest,
        SpeechStatus, Stop,
    },
};
use std::{ffi::c_char, num::NonZeroUsize, ptr, sync::Mutex};

pub struct NxrtSpeechRun {
    sender: Mutex<transport::Sender<PcmPacket, CaptionWindow, SpeechOutcome>>,
    reader: Mutex<transport::Reader<PcmPacket, CaptionWindow, SpeechOutcome>>,
    control: SpeechControl,
    input_limit: usize,
}

pub struct NxrtCaption(Lease<CaptionWindow>);
pub struct NxrtSpeechWait {
    control: SpeechControl,
    observed: Mutex<Epoch>,
}

#[repr(C)]
pub struct NxrtSpeechOptions {
    pub origin: u64,
    pub sample_rate: u32,
    pub language: *const c_char,
    pub mode: *const c_char,
    pub timing: i32,
    /// Set to one to convert continuous source PCM to the frontend rate.
    pub resample: i32,
    pub max_window_samples: usize,
    pub input_items: usize,
    pub input_bytes: usize,
    pub output_items: usize,
    pub output_bytes: usize,
}

#[repr(C)]
pub struct NxrtCaptionInfo {
    pub context_start: u64,
    pub coverage_start: u64,
    pub end: u64,
    pub sample_rate: u32,
    pub stop: i32,
    pub text: *const u8,
    pub text_len: usize,
    pub has_timing: i32,
    pub units: usize,
}

/// Consume the inspection and load a reusable paired speech owner.
/// # Safety
/// Exclusively borrow a live inspected model on its owner thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_prepare_speech(model: *mut NxrtModel) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: the owner grants exclusive access for preparation.
        let model = unsafe { model.as_mut() }
            .ok_or_else(|| invalid("inspect a package before preparing speech"))?;
        let _permit = admission::enter(model.host.as_ref())?;
        if !matches!(model.state, ModelState::Inspected(_)) {
            return Err(invalid("inspection consumed, inspect a new speech package"));
        }
        if let ModelState::Inspected(inspection) =
            std::mem::replace(&mut model.state, ModelState::Failed)
        {
            model.state = ModelState::Speech(Box::new(
                SpeechOwner::prepare(move || inspection.prepare_speech(), model.host.clone())
                    .map_err(failed)?,
            ));
        }
        Ok(())
    })
}

/// Start one exclusive windowed run before opening capture. Null language
/// selects automatic detection and null mode selects the package default.
/// # Safety
/// Exclusively borrow a prepared model on its owner thread. Borrow options
/// and optional UTF-8 strings through return. Provide an independent out slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_start_speech(
    model: *mut NxrtModel,
    options: *const NxrtSpeechOptions,
    out: *mut *mut NxrtSpeechRun,
) -> *mut OrtStatus {
    // SAFETY: live model, counted configuration and output by contract.
    unsafe {
        create(out, || {
            let m = model
                .as_mut()
                .ok_or_else(|| invalid("prepare a speech model before starting"))?;
            let ModelState::Speech(owner) = &mut m.state else {
                return Err(invalid(
                    "call nxrt_prepare_speech before starting a speech run",
                ));
            };
            let o = options
                .as_ref()
                .ok_or_else(|| invalid("provide speech options and queue limits"))?;
            let positive = |n, field: &str| {
                NonZeroUsize::new(n)
                    .ok_or_else(|| invalid(format!("speech {field} must be positive")))
            };
            let optional = |p: *const c_char| {
                if p.is_null() {
                    Ok(None)
                } else {
                    text(p).map(|s| Some(s.to_owned()))
                }
            };
            let request = SpeechRequest {
                origin: o.origin,
                sample_rate: o.sample_rate,
                language: optional(o.language)?,
                mode: optional(o.mode)?,
                timing: match o.timing {
                    0 => false,
                    1 => true,
                    _ => return Err(invalid("speech timing must be 0 or 1")),
                },
                resample: match o.resample {
                    0 => false,
                    1 => true,
                    _ => return Err(invalid("speech resample must be 0 or 1")),
                },
                max_window_samples: positive(o.max_window_samples, "max_window_samples")?,
                input: Limits {
                    items: positive(o.input_items, "input_items")?,
                    bytes: positive(o.input_bytes, "input_bytes")?,
                },
                output: Limits {
                    items: positive(o.output_items, "output_items")?,
                    bytes: positive(o.output_bytes, "output_bytes")?,
                },
            };
            let run = owner.start(request).map_err(failed)?;
            Ok(NxrtSpeechRun {
                sender: Mutex::new(run.input),
                reader: Mutex::new(run.output),
                control: run.control,
                input_limit: o.input_bytes,
            })
        })
    }
}

/// Nonblocking mono f32 send. Status 1 accepts a copy, 0 would block,
/// 2 means closed. Retry the same packet after credit on 0.
/// # Safety
/// Borrow a live run, count readable aligned samples and a writable status.
/// Use one ordered producer, which may run concurrently with the reader.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_speech_send(
    run: *const NxrtSpeechRun,
    offset: u64,
    samples: *const f32,
    count: usize,
    status: *mut i32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: slots and run are live for this call.
        let (r, status) = unsafe { (run.as_ref(), status.as_mut()) };
        let r = r.ok_or_else(|| invalid("start a speech run before sending"))?;
        let status = status.ok_or_else(|| invalid("provide a send status slot"))?;
        if samples.is_null()
            || count == 0
            || count > r.input_limit.min(isize::MAX as usize) / size_of::<f32>()
        {
            return Err(invalid(format!(
                "provide a nonempty PCM packet within {} bytes, received {count} samples",
                r.input_limit
            )));
        }
        let mut sender = r
            .sender
            .try_lock()
            .map_err(|_| invalid("serialize sends and finish on one speech producer"))?;
        // SAFETY: non-null, bounded input borrowed only while copying.
        let samples = unsafe { std::slice::from_raw_parts(samples, count) };
        *status = match sender.try_send(PcmPacket {
            offset,
            samples: samples.into(),
        }) {
            Ok(()) => 1,
            Err(Rejected::WouldBlock(_)) => 0,
            Err(Rejected::Closed(_)) => 2,
            Err(Rejected::Oversized { bytes, limit, .. }) => {
                return Err(invalid(format!(
                    "PCM packet uses {bytes} bytes, split to fit {limit} bytes"
                )));
            }
        };
        Ok(())
    })
}

/// Finish input once all accepted PCM has been sent. Repeated finish is safe.
/// # Safety
/// Borrow a live run and serialize with sends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_speech_finish(run: *const NxrtSpeechRun) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: run is borrowed through return.
        let r = unsafe { run.as_ref() }
            .ok_or_else(|| invalid("start speech before finishing input"))?;
        r.sender
            .try_lock()
            .map_err(|_| invalid("finish after the pending speech send"))?
            .finish();
        Ok(())
    })
}

/// Status 0 would block, 1 returns an owned caption, 2 completed,
/// 3 cancelled, 4 end after terminal. Failure returns an error after draining.
/// # Safety
/// Borrow one live run and disjoint writable slots. Use one reader.
/// Release each returned caption independently even after run release.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_speech_next(
    run: *const NxrtSpeechRun,
    out: *mut *mut NxrtCaption,
    status: *mut i32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: independent live pointers by contract.
        let (r, out, status) = unsafe { (run.as_ref(), out.as_mut(), status.as_mut()) };
        let r = r.ok_or_else(|| invalid("start speech before reading captions"))?;
        let out = out.ok_or_else(|| invalid("provide a caption output slot"))?;
        *out = ptr::null_mut();
        let status = status.ok_or_else(|| invalid("provide a caption status slot"))?;
        let mut reader = r
            .reader
            .try_lock()
            .map_err(|_| invalid("use a single caption reader"))?;
        *status = match reader.try_next() {
            Delivery::Pending => 0,
            Delivery::Publication(lease) => {
                *out = Box::into_raw(Box::new(NxrtCaption(lease)));
                1
            }
            Delivery::Terminal(outcome) => match &outcome.status {
                SpeechStatus::Completed => 2,
                SpeechStatus::Cancelled => 3,
                SpeechStatus::Failed(e) => return Err(failed(e)),
            },
            Delivery::End => 4,
        };
        Ok(())
    })
}

/// Read a caption's half-open source sample intervals and UTF-8 context
/// transcript. Stop 1 means end token, 2 no speech, 3 length limit.
/// # Safety
/// Borrow a live caption and writable output. Text expires with the caption.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_caption_info(
    caption: *const NxrtCaption,
    out: *mut NxrtCaptionInfo,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: borrowed caption and disjoint output by contract.
        let (caption, out) = unsafe { (caption.as_ref(), out.as_mut()) };
        let c = &caption.ok_or_else(|| invalid("provide a live caption"))?.0;
        let out = out.ok_or_else(|| invalid("provide a caption info slot"))?;
        *out = NxrtCaptionInfo {
            context_start: c.context.start,
            coverage_start: c.coverage.start,
            end: c.coverage.end,
            sample_rate: c.sample_rate,
            stop: match c.stop {
                Stop::End => 1,
                Stop::NoSpeech => 2,
                Stop::Length => 3,
                Stop::InvalidOutput => {
                    return Err(failed("invalid speech decoder output, restart recognition"));
                }
            },
            text: c.transcript.as_ptr(),
            text_len: c.transcript.len(),
            has_timing: i32::from(c.units.is_some()),
            units: c.units.as_ref().map_or(0, Vec::len),
        };
        Ok(())
    })
}

/// Read one aligned unit's text and absolute half-open sample interval.
/// # Safety
/// Borrow a live caption and disjoint writable outputs. Text expires with the caption.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_caption_unit(
    caption: *const NxrtCaption,
    index: usize,
    start: *mut u64,
    end: *mut u64,
    data: *mut *const u8,
    size: *mut usize,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: all outputs are writable for this call.
        unsafe {
            let c = caption
                .as_ref()
                .ok_or_else(|| invalid("provide a live caption"))?;
            let unit =
                c.0.units
                    .as_ref()
                    .and_then(|u| u.get(index))
                    .ok_or_else(|| {
                        invalid(format!(
                            "no caption unit {index}, request timing and check the unit count"
                        ))
                    })?;
            *start
                .as_mut()
                .ok_or_else(|| invalid("provide a unit start slot"))? = unit.samples.start;
            *end.as_mut()
                .ok_or_else(|| invalid("provide a unit end slot"))? = unit.samples.end;
            *data
                .as_mut()
                .ok_or_else(|| invalid("provide a unit data slot"))? = unit.text.as_ptr();
            *size
                .as_mut()
                .ok_or_else(|| invalid("provide a unit length slot"))? = unit.text.len();
        }
        Ok(())
    })
}

/// Create one independent wait and cancellation handle per task. It retains
/// the control state after run release. Create before the first attempt.
/// # Safety
/// Borrow a live run and writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_speech_waiter(
    run: *const NxrtSpeechRun,
    out: *mut *mut NxrtSpeechWait,
) -> *mut OrtStatus {
    // SAFETY: run and output live through return.
    unsafe {
        create(out, || {
            let control = run
                .as_ref()
                .ok_or_else(|| invalid("start a run before creating a waiter"))?
                .control
                .clone();
            Ok(NxrtSpeechWait {
                observed: Mutex::new(control.epoch()),
                control,
            })
        })
    }
}

/// Wait after would-block. Retry the operation on wake. Never hold the model
/// owner or a UI thread while waiting. Use a separate waiter per direction.
/// # Safety
/// Keep the waiter alive through return. Do not wait twice concurrently.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_speech_wait(wait: *const NxrtSpeechWait) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller retains the waiter during this call.
        let w = unsafe { wait.as_ref() }.ok_or_else(|| invalid("create a speech waiter first"))?;
        let mut observed = w
            .observed
            .try_lock()
            .map_err(|_| invalid("create a separate waiter for each task"))?;
        w.control.wait(*observed);
        *observed = w.control.epoch();
        Ok(())
    })
}

/// Request cancellation from any thread, including during a wait.
/// # Safety
/// Retain the waiter through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_speech_cancel(wait: *const NxrtSpeechWait) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller retains the waiter through return.
        unsafe { wait.as_ref() }
            .ok_or_else(|| invalid("create a speech waiter first"))?
            .control
            .cancel();
        Ok(())
    })
}

/// # Safety
/// Release one owned caption exactly once after reading its borrowed data.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_caption(caption: *mut NxrtCaption) {
    if !caption.is_null() {
        // SAFETY: ownership returns exactly once.
        drop(unsafe { Box::from_raw(caption) });
    }
}
/// # Safety
/// Release once after all in-flight calls on this waiter return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_speech_waiter(wait: *mut NxrtSpeechWait) {
    if !wait.is_null() {
        // SAFETY: ownership returns exactly once.
        drop(unsafe { Box::from_raw(wait) });
    }
}
/// Abandon delivery and wait for the owner to settle. Held captions remain valid.
/// # Safety
/// Release once after all calls on this run return. Independent waiters remain valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_speech_run(run: *mut NxrtSpeechRun) {
    if !run.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: ownership returns exactly once.
            let run = unsafe { Box::from_raw(run) };
            run.control.cancel();
            loop {
                let epoch = run.control.epoch();
                if run.control.outcome().is_some() {
                    break;
                }
                run.control.wait(epoch);
            }
        }));
    }
}

/// Read a summary without draining events. Status 0 pending, 2 completed,
/// 3 cancelled or 5 failed. On failure the error includes the worker cause.
/// A published end is an exclusive sample offset, never a resume checkpoint.
/// # Safety
/// Borrow a retained waiter and three writable, disjoint scalar slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_speech_outcome(
    wait: *const NxrtSpeechWait,
    status: *mut i32,
    has_end: *mut i32,
    end: *mut u64,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: live waiter and independent outputs through return.
        let (Some(wait), Some(status), Some(has_end), Some(end)) = (unsafe {
            (
                wait.as_ref(),
                status.as_mut(),
                has_end.as_mut(),
                end.as_mut(),
            )
        }) else {
            return Err(invalid(
                "provide a speech waiter and status, has_end and end slots",
            ));
        };
        let outcome = wait.control.outcome();
        let position = outcome.as_ref().and_then(|o| o.published_end);
        *has_end = i32::from(position.is_some());
        *end = position.unwrap_or_default();
        *status = match outcome.as_ref().map(|o| &o.status) {
            None => 0,
            Some(SpeechStatus::Completed) => 2,
            Some(SpeechStatus::Cancelled) => 3,
            Some(SpeechStatus::Failed(e)) => {
                *status = 5;
                return Err(failed(e));
            }
        };
        Ok(())
    })
}

/// Peaks include leased payloads. Blocked counts measure attempts, including
/// retries. Times are nanoseconds, or -1 when the interval was not observed.
#[repr(C)]
pub struct NxrtSpeechMetrics {
    pub input_peak_items: usize,
    pub input_peak_bytes: usize,
    pub input_accepted: u64,
    pub input_blocked: u64,
    pub output_peak_items: usize,
    pub output_peak_bytes: usize,
    pub output_accepted: u64,
    pub output_blocked: u64,
    pub first_publication_ns: i64,
    pub cancellation_to_outcome_ns: i64,
}

/// Snapshot the run without draining publications. A waiter retained across
/// run release can read the final metrics after the owner has settled.
/// # Safety
/// Borrow a live waiter and a disjoint writable metrics slot through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_speech_metrics(
    wait: *const NxrtSpeechWait,
    out: *mut NxrtSpeechMetrics,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller keeps both slots live and disjoint.
        let (Some(wait), Some(out)) = (unsafe { (wait.as_ref(), out.as_mut()) }) else {
            return Err(invalid("provide a speech waiter and a metrics slot"));
        };
        let m = wait.control.metrics();
        let nanos = |time: Option<std::time::Duration>| {
            time.map_or(-1, |d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
        };
        *out = NxrtSpeechMetrics {
            input_peak_items: m.input.peak_items,
            input_peak_bytes: m.input.peak_bytes,
            input_accepted: m.input.accepted,
            input_blocked: m.input.blocked_attempts,
            output_peak_items: m.output.peak_items,
            output_peak_bytes: m.output.peak_bytes,
            output_accepted: m.output.accepted,
            output_blocked: m.output.blocked_attempts,
            first_publication_ns: nanos(m.first_publication),
            cancellation_to_outcome_ns: nanos(m.cancellation_to_outcome),
        };
        Ok(())
    })
}
