//! Duplex transport for a prepared paired speech owner. No graph decisions
//! or decoding rules cross the boundary.
use super::stream::{NxrtStreamLimits, NxrtStreamRun, Ports, Stream};
use super::{ModelState, NxrtModel, OrtStatus, admission, create, failed, guard, invalid, text};
use nxrt_engine::{
    application::transport::{Delivery, Lease, Limits, Rejected},
    transcription::paired::{CaptionWindow, PcmPacket, SpeechRequest, SpeechStatus, Stop},
};
use nxrt_engine::{
    application::{StreamRequest, StreamRunner},
    transcription::transducer::Request,
};
use std::{ffi::c_char, num::NonZeroUsize, ptr};

pub struct NxrtCaption(Lease<CaptionWindow>);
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
    // SAFETY: same exclusive borrow, with no entry requested.
    unsafe { nxrt_prepare_speech_entry(model, ptr::null()) }
}

/// Prepare paired speech by public interface key. Null requests automatic resolution.
/// # Safety
/// Exclusively borrow an inspected model on the owner thread and borrow
/// a null or NUL-terminated UTF-8 entry through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_prepare_speech_entry(
    model: *mut NxrtModel,
    entry: *const c_char,
) -> *mut OrtStatus {
    guard(|| {
        let key = if entry.is_null() {
            None
        } else {
            // SAFETY: caller provides a live UTF-8 key through return.
            Some(unsafe { text(entry)? })
        };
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
            let selection = inspection
                .resolve(key, Some((nxrt_engine::transcription::paired::ID, 1)))
                .map_err(failed)?;
            model.state = ModelState::Speech(Box::new(
                StreamRunner::prepare(move || selection.prepare_speech(), model.host.clone())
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
    out: *mut *mut NxrtStreamRun,
) -> *mut OrtStatus {
    // SAFETY: live model, counted configuration and output by contract.
    unsafe {
        create(out, || {
            let m = model
                .as_mut()
                .ok_or_else(|| invalid("prepare a speech model before starting"))?;
            let ModelState::Speech(runner) = &mut m.state else {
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
            let run = runner.start(request).map_err(failed)?;
            Ok(NxrtStreamRun(Stream::Speech(Ports::new(
                run,
                o.input_bytes,
            ))))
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
    run: *const NxrtStreamRun,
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
        // SAFETY: both variants borrow the caller-provided PCM through return.
        match &r.0 {
            Stream::Speech(r) => unsafe { send(r, samples, count, offset, status) },
            Stream::Transducer(r) => unsafe { send(r, samples, count, offset, status) },
            _ => Err(invalid("start a PCM speech stream before sending samples")),
        }
    })
}
unsafe fn send<R: StreamRequest<Input = PcmPacket>>(
    r: &Ports<R>,
    samples: *const f32,
    count: usize,
    offset: u64,
    status: &mut i32,
) -> Result<(), super::Error> {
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
}
/// Status 0 would block, 1 returns an owned caption, 2 completed,
/// 3 cancelled, 4 end after terminal. Failure returns an error after draining.
/// # Safety
/// Borrow one live run and disjoint writable slots. Use one reader.
/// Release each returned caption independently even after run release.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_speech_next(
    run: *const NxrtStreamRun,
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
        let Stream::Speech(r) = &r.0 else {
            return Err(invalid("expected a speech stream, start speech first"));
        };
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

/// # Safety
/// Release one owned caption exactly once after reading its borrowed data.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_caption(caption: *mut NxrtCaption) {
    if !caption.is_null() {
        // SAFETY: ownership returns exactly once.
        drop(unsafe { Box::from_raw(caption) });
    }
}

/// Prepare the default transducer and all of its programs on one owner.
/// # Safety
/// Exclusively borrow an inspected model on the owner thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_prepare_transducer(model: *mut NxrtModel) -> *mut OrtStatus {
    // SAFETY: same exclusive borrow, with no entry requested.
    unsafe { nxrt_prepare_transducer_entry(model, ptr::null()) }
}

/// Prepare the transducer selected by its public interface key.
/// A null entry delegates default selection to the workflow resolver.
/// # Safety
/// Exclusively borrow an inspected model on the owner thread and borrow
/// a null or NUL-terminated UTF-8 entry through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_prepare_transducer_entry(
    model: *mut NxrtModel,
    entry: *const c_char,
) -> *mut OrtStatus {
    guard(|| {
        let key = if entry.is_null() {
            None
        } else {
            // SAFETY: caller provides a live UTF-8 key through return.
            Some(unsafe { text(entry)? })
        };
        // SAFETY: owner grants exclusive access for preparation.
        let m = unsafe { model.as_mut() }
            .ok_or_else(|| invalid("inspect a transducer package first"))?;
        let _permit = admission::enter(m.host.as_ref())?;
        if !matches!(m.state, ModelState::Inspected(_)) {
            return Err(invalid(
                "consumed inspection, inspect a new transducer package",
            ));
        }
        if let ModelState::Inspected(inspection) =
            std::mem::replace(&mut m.state, ModelState::Failed)
        {
            let selection = inspection
                .resolve(key, Some((nxrt_engine::transcription::transducer::ID, 1)))
                .map_err(failed)?;
            m.state = ModelState::Transducer(Box::new(
                StreamRunner::prepare(move || selection.prepare_transducer(), m.host.clone())
                    .map_err(failed)?,
            ));
        }
        Ok(())
    })
}

/// Start fresh at sample zero. A zero blank gap disables line breaks.
/// Send contiguous PCM with nxrt_speech_send and finish with nxrt_stream_finish.
/// # Safety
/// Exclusively borrow the prepared model and supply live limits and a writable output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_start_transducer(
    model: *mut NxrtModel,
    rate: u32,
    max_window: usize,
    blank_gap: usize,
    limits: *const NxrtStreamLimits,
    out: *mut *mut NxrtStreamRun,
) -> *mut OrtStatus {
    // SAFETY: all pointers borrowed through return.
    unsafe {
        create(out, || {
            let m = model
                .as_mut()
                .ok_or_else(|| invalid("provide a prepared transducer model"))?;
            let ModelState::Transducer(runner) = &mut m.state else {
                return Err(invalid("call nxrt_prepare_transducer before starting"));
            };
            let l = limits
                .as_ref()
                .ok_or_else(|| invalid("supply transducer queue limits"))?;
            let positive = |n, field: &str| {
                NonZeroUsize::new(n)
                    .ok_or_else(|| invalid(format!("transducer {field} must be positive")))
            };
            let run = runner
                .start(Request {
                    sample_rate: rate,
                    max_window_samples: positive(max_window, "max_window")?,
                    line_break_after: NonZeroUsize::new(blank_gap),
                    input: Limits {
                        items: positive(l.input_items, "input_items")?,
                        bytes: positive(l.input_bytes, "input_bytes")?,
                    },
                    output: Limits {
                        items: positive(l.output_items, "output_items")?,
                        bytes: positive(l.output_bytes, "output_bytes")?,
                    },
                })
                .map_err(failed)?;
            Ok(NxrtStreamRun(Stream::Transducer(Ports::new(
                run,
                l.input_bytes,
            ))))
        })
    }
}

/// One ordered mono PCM stream. Keep filter history until EOF.
pub struct NxrtResampler {
    filter: Option<nxrt_engine::pipeline::StreamingResampler>,
    block: Vec<f32>,
}

/// # Safety
/// Supply a writable handle slot. Serialize use and release.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_create_resampler(
    source: u32,
    target: u32,
    out: *mut *mut NxrtResampler,
) -> *mut OrtStatus {
    // SAFETY: the caller lends a writable slot.
    unsafe {
        create(out, || {
            let rate = |hz| {
                std::num::NonZeroU32::new(hz)
                    .filter(|v| (8000..=192000).contains(&v.get()))
                    .ok_or_else(|| invalid("supply PCM rates from 8000 to 192000 Hz"))
            };
            Ok(NxrtResampler {
                filter: Some(nxrt_engine::pipeline::StreamingResampler::new(
                    rate(source)?,
                    rate(target)?,
                )),
                block: Vec::new(),
            })
        })
    }
}

/// Pass up to 65536 samples. Zero inputs flushes once at normal EOF.
/// Copy the returned block before the next call or release. Discard on error.
/// # Safety
/// Supply a live exclusive stream, distinct writable output slots and count
/// readable aligned floats (null allowed at EOF), all disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_resample_pcm(
    stream: *mut NxrtResampler,
    samples: *const f32,
    count: usize,
    out: *mut *const f32,
    length: *mut usize,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: exclusive disjoint storage per contract.
        let (Some(stream), Some(out), Some(length)) =
            (unsafe { (stream.as_mut(), out.as_mut(), length.as_mut()) })
        else {
            return Err(invalid("supply a resampler and both output slots"));
        };
        let closed = || invalid("start a new PCM stream after EOF");
        stream.block = if count == 0 {
            stream.filter.take().ok_or_else(closed)?.finish()
        } else {
            if samples.is_null() || count > 65536 {
                return Err(invalid("supply up to 65536 samples per PCM block"));
            }
            // SAFETY: bounded count and caller-provided readable PCM.
            let pcm = unsafe { std::slice::from_raw_parts(samples, count) };
            stream.filter.as_mut().ok_or_else(closed)?.push(pcm)
        }
        .map_err(failed)?;
        *length = stream.block.len();
        *out = if stream.block.is_empty() {
            ptr::null()
        } else {
            stream.block.as_ptr()
        };
        Ok(())
    })
}

/// # Safety
/// Release once after all calls and borrows end. Null is accepted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_resampler(stream: *mut NxrtResampler) {
    if !stream.is_null() {
        // SAFETY: the caller returns the unique allocation.
        drop(unsafe { Box::from_raw(stream) });
    }
}
