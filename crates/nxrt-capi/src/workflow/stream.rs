//! One producer, one consumer and independent waiters for every stream.
use super::{
    Error, ModelState, NxrtModel, OrtStatus, OrtValue, admission, create, failed, guard, invalid,
    text,
};
use nxrt_engine::{
    application::{
        StreamOutcome, StreamRequest, StreamRun, StreamRunner, TensorChunk, TensorMap,
        TensorPacket, UploadRequest,
        transport::{self, Control, Delivery, Epoch, Limits, Rejected, RunMetrics},
    },
    transcription::paired::{SpeechOutcome, SpeechRequest, SpeechStatus},
};
use std::{
    ffi::c_char,
    ptr,
    sync::{Arc, Mutex},
};

pub(super) struct Ports<R: StreamRequest> {
    pub(super) sender: Mutex<transport::Sender<R::Input, R::Output, R::Outcome>>,
    pub(super) reader: Mutex<transport::Reader<R::Input, R::Output, R::Outcome>>,
    pub(super) control: Arc<Control<R::Input, R::Output, R::Outcome>>,
    pub(super) input_limit: usize,
}
impl<R: StreamRequest> Ports<R>
where
    R::Outcome: Summary,
{
    pub(super) fn new(run: StreamRun<R>, input_limit: usize) -> Self {
        Self {
            sender: Mutex::new(run.input),
            reader: Mutex::new(run.output),
            control: Arc::new(run.control),
            input_limit,
        }
    }
    fn finish(&self) -> Result<(), Error> {
        self.sender
            .try_lock()
            .map_err(|_| invalid("finish after the pending send"))?
            .finish();
        Ok(())
    }
}
pub struct NxrtStreamRun(pub(super) Stream);
pub(super) enum Stream {
    Speech(Ports<SpeechRequest>),
    ProgramTurn(Ports<nxrt_engine::application::decoder::ProgramTurn>),
    Decoder(Ports<nxrt_engine::application::decoder::DecoderStream>),
    Tokens(Ports<nxrt_engine::application::TokenStream>),
    Transducer(Ports<nxrt_engine::transcription::transducer::Request>),
    Preview(Ports<nxrt_engine::application::Preview>),
    Tensor(Ports<TensorMap>),
    Upload(Ports<UploadRequest>, usize),
}
impl NxrtStreamRun {
    fn shared(&self) -> Shared {
        match &self.0 {
            Stream::Preview(p) => p.control.clone(),
            Stream::Decoder(p) => p.control.clone(),
            Stream::ProgramTurn(p) => p.control.clone(),
            Stream::Tokens(p) => p.control.clone(),
            Stream::Transducer(p) => p.control.clone(),
            Stream::Speech(p) => p.control.clone(),
            Stream::Upload(p, _) => p.control.clone(),
            Stream::Tensor(p) => p.control.clone(),
        }
    }
}

type Shared = Arc<dyn Observer + Send + Sync>;
type Report = Result<(i32, Option<u64>), Error>;
pub(super) trait Summary {
    fn summary(&self) -> Report;
}
impl Summary for SpeechOutcome {
    fn summary(&self) -> Report {
        Ok((
            match &self.status {
                SpeechStatus::Completed => 2,
                SpeechStatus::Cancelled => 3,
                SpeechStatus::Failed(e) => return Err(failed(e)),
            },
            self.published_end,
        ))
    }
}
impl Summary for nxrt_engine::application::decoder::DecoderOutcome {
    fn summary(&self) -> Report {
        match self {
            Self::Finished(_) => Ok((2, None)),
            Self::Cancelled => Ok((3, None)),
            Self::Failed(e) => Err(failed(e)),
        }
    }
}
impl Summary for StreamOutcome {
    fn summary(&self) -> Report {
        Ok((
            match self {
                Self::Completed => 2,
                Self::Cancelled => 3,
                Self::Failed(e) => return Err(failed(e)),
            },
            None,
        ))
    }
}
trait Observer {
    fn epoch(&self) -> Epoch;
    fn wait(&self, epoch: Epoch);
    fn cancel(&self);
    fn metrics(&self) -> RunMetrics;
    fn settled(&self) -> bool;
    fn summary(&self) -> Report;
}
impl<I, O, S: Summary> Observer for Control<I, O, S> {
    fn epoch(&self) -> Epoch {
        self.epoch()
    }
    fn wait(&self, epoch: Epoch) {
        self.wait(epoch)
    }
    fn cancel(&self) {
        self.cancel()
    }
    fn metrics(&self) -> RunMetrics {
        self.metrics()
    }
    fn settled(&self) -> bool {
        self.outcome().is_some()
    }
    fn summary(&self) -> Report {
        self.outcome().map_or(Ok((0, None)), |s| s.summary())
    }
}

/// Finish input once all packets have been sent. Repeated finish is safe.
/// # Safety
/// Borrow a live run and serialize with sends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_stream_finish(run: *const NxrtStreamRun) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: run is borrowed through return.
        let r = unsafe { run.as_ref() }
            .ok_or_else(|| invalid("start a stream before finishing input"))?;
        match &r.0 {
            Stream::Preview(ports) => ports.finish(),
            Stream::Decoder(ports) => ports.finish(),
            Stream::ProgramTurn(ports) => ports.finish(),
            Stream::Tokens(ports) => ports.finish(),
            Stream::Transducer(ports) => ports.finish(),
            Stream::Speech(ports) => ports.finish(),
            Stream::Upload(ports, _) => ports.finish(),
            Stream::Tensor(ports) => ports.finish(),
        }
    })
}
pub struct NxrtStreamWait {
    control: Shared,
    observed: Mutex<Epoch>,
}

/// Create one independent wait and cancellation handle per task. It retains
/// the control state after run release. Create before the first attempt.
/// # Safety
/// Borrow a live run and writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_stream_waiter(
    run: *const NxrtStreamRun,
    out: *mut *mut NxrtStreamWait,
) -> *mut OrtStatus {
    // SAFETY: run and output live through return.
    unsafe {
        create(out, || {
            let control = run
                .as_ref()
                .ok_or_else(|| invalid("start a run before creating a waiter"))?
                .shared();
            Ok(NxrtStreamWait {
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
pub unsafe extern "C" fn nxrt_stream_wait(wait: *const NxrtStreamWait) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller retains the waiter during this call.
        let w = unsafe { wait.as_ref() }.ok_or_else(|| invalid("create a stream waiter first"))?;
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
pub unsafe extern "C" fn nxrt_stream_cancel(wait: *const NxrtStreamWait) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller retains the waiter through return.
        unsafe { wait.as_ref() }
            .ok_or_else(|| invalid("create a stream waiter first"))?
            .control
            .cancel();
        Ok(())
    })
}

/// # Safety
/// Release once after all in-flight calls on this waiter return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_stream_waiter(wait: *mut NxrtStreamWait) {
    if !wait.is_null() {
        // SAFETY: ownership returns exactly once.
        drop(unsafe { Box::from_raw(wait) });
    }
}
/// Abandon delivery and wait for the owner to settle. Held publications remain valid.
/// # Safety
/// Release once after all calls on this run return. Independent waiters remain valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_stream_run(run: *mut NxrtStreamRun) {
    if !run.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: ownership returns exactly once.
            let run = unsafe { Box::from_raw(run) };
            let control = run.shared();
            control.cancel();
            loop {
                let epoch = control.epoch();
                if control.settled() {
                    break;
                }
                control.wait(epoch);
            }
        }));
    }
}

/// Read a summary without draining events. Status 0 pending, 2 completed,
/// 3 cancelled or 5 failed. On failure the error includes the worker cause.
/// For speech a published end is an exclusive sample offset, never a resume checkpoint.
/// # Safety
/// Borrow a retained waiter and three writable, disjoint scalar slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_stream_outcome(
    wait: *const NxrtStreamWait,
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
                "provide a stream waiter and status, has_end and end slots",
            ));
        };
        *status = 5;
        *has_end = 0;
        *end = 0;
        let (code, position) = wait.control.summary()?;
        *has_end = i32::from(position.is_some());
        *end = position.unwrap_or_default();
        *status = code;
        Ok(())
    })
}

/// Peaks include leased payloads. Blocked counts measure attempts, including
/// retries. Times are nanoseconds, or -1 when the interval was not observed.
#[repr(C)]
pub struct NxrtStreamMetrics {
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
pub unsafe extern "C" fn nxrt_stream_metrics(
    wait: *const NxrtStreamWait,
    out: *mut NxrtStreamMetrics,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller keeps both slots live and disjoint.
        let (Some(wait), Some(out)) = (unsafe { (wait.as_ref(), out.as_mut()) }) else {
            return Err(invalid("provide a stream waiter and a metrics slot"));
        };
        let m = wait.control.metrics();
        let nanos = |time: Option<std::time::Duration>| {
            time.map_or(-1, |d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
        };
        *out = NxrtStreamMetrics {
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

/// Prepare a reusable tensor session. Mode 1 maps complete calls and mode 2 uploads chunks.
/// # Safety
/// Exclusively borrow the inspection on its owner thread. Entry is null
/// or a borrowed UTF-8 key through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_prepare_tensor_stream(
    model: *mut NxrtModel,
    entry: *const c_char,
    mode: i32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: exclusive inspection and optional borrowed name by contract.
        let m = unsafe { model.as_mut() }
            .ok_or_else(|| invalid("inspect a model before preparing a tensor stream"))?;
        // SAFETY: non-null entry is a live string through return.
        let entry = if entry.is_null() {
            None
        } else {
            Some(unsafe { text(entry) }?.to_owned())
        };
        if !matches!(mode, 1 | 2) {
            return Err(invalid("choose tensor stream mode 1 (map) or 2 (upload)"));
        }
        let _permit = admission::enter(m.host.as_ref())?;
        if !matches!(m.state, ModelState::Inspected(_)) {
            return Err(invalid("inspection consumed, inspect a new tensor model"));
        }
        if let ModelState::Inspected(inspected) =
            std::mem::replace(&mut m.state, ModelState::Failed)
        {
            let prepare = move || inspected.prepare_tensors(entry.as_deref());
            m.state = if mode == 1 {
                ModelState::TensorStream(Box::new(
                    StreamRunner::prepare(prepare, m.host.clone()).map_err(failed)?,
                ))
            } else {
                ModelState::Upload(Box::new(
                    StreamRunner::prepare(prepare, m.host.clone()).map_err(failed)?,
                ))
            };
        }
        Ok(())
    })
}

#[repr(C)]
pub struct NxrtStreamLimits {
    pub input_items: usize,
    pub input_bytes: usize,
    pub output_items: usize,
    pub output_bytes: usize,
}

/// Map each complete input tensor to one selected output in FIFO order.
/// # Safety
/// Exclusively borrow the prepared model on its owner thread. Supply live
/// UTF-8 names, limits and an independent writable output for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_start_tensor_stream(
    model: *mut NxrtModel,
    input: *const c_char,
    output: *const c_char,
    limits: *const NxrtStreamLimits,
    out: *mut *mut NxrtStreamRun,
) -> *mut OrtStatus {
    // SAFETY: all slots and strings are live through return.
    unsafe {
        create(out, || {
            let m = model
                .as_mut()
                .ok_or_else(|| invalid("supply a prepared tensor stream model"))?;
            let ModelState::TensorStream(runner) = &mut m.state else {
                return Err(invalid("call nxrt_prepare_tensor_stream before starting"));
            };
            let l = limits
                .as_ref()
                .ok_or_else(|| invalid("provide stream queue limits"))?;
            let positive = |n, field: &str| {
                std::num::NonZeroUsize::new(n)
                    .ok_or_else(|| invalid(format!("stream {field} must be positive")))
            };
            let run = runner
                .start(TensorMap {
                    input: text(input)?.to_owned(),
                    output: text(output)?.to_owned(),
                    incoming: Limits {
                        items: positive(l.input_items, "input_items")?,
                        bytes: positive(l.input_bytes, "input_bytes")?,
                    },
                    outgoing: Limits {
                        items: positive(l.output_items, "output_items")?,
                        bytes: positive(l.output_bytes, "output_bytes")?,
                    },
                })
                .map_err(failed)?;
            Ok(NxrtStreamRun(Stream::Tensor(Ports::new(
                run,
                l.input_bytes,
            ))))
        })
    }
}

/// Copy one complete tensor. Status 1 accepted, 0 retry after credit, 2 closed.
/// # Safety
/// Borrow a live run, input and writable status through return. Serialize sends and finish.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_stream_send_tensor(
    run: *const NxrtStreamRun,
    value: *const OrtValue,
    status: *mut i32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: borrowed handle and slots through return.
        let (Some(NxrtStreamRun(Stream::Tensor(r))), Some(t), Some(status)) =
            (unsafe { (run.as_ref(), value.as_ref(), status.as_mut()) })
        else {
            return Err(invalid(
                "provide a tensor stream, tensor and send status slot",
            ));
        };
        send_tensor(r, t, status, |packet| packet)
    })
}

fn send_tensor<R: StreamRequest>(
    r: &Ports<R>,
    t: &OrtValue,
    status: &mut i32,
    wrap: impl FnOnce(TensorPacket) -> R::Input,
) -> Result<(), Error> {
    let bytes = t.inner.try_as_host_bytes().map_err(failed)?.len();
    if bytes > r.input_limit {
        return Err(invalid(format!(
            "input needs {bytes} bytes, increase stream capacity from {}",
            r.input_limit
        )));
    }
    let mut sender = r
        .sender
        .try_lock()
        .map_err(|_| invalid("serialize tensor sends and finish"))?;
    *status = match sender.try_send(wrap(TensorPacket::copy(&t.inner).map_err(failed)?)) {
        Ok(()) => 1,
        Err(Rejected::WouldBlock(_)) => 0,
        Err(Rejected::Closed(_)) => 2,
        Err(Rejected::Oversized { bytes, limit, .. }) => {
            return Err(invalid(format!(
                "tensor needs {bytes} bytes, increase capacity from {limit}"
            )));
        }
    };
    Ok(())
}

/// Status 0 pending, 1 caller-owned tensor, 2 completed, 3 cancelled, 4 end.
/// Output queue credit returns on transfer. Release returned tensors normally.
/// # Safety
/// Borrow a live run and two disjoint writable slots. Use a single reader.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_stream_next_tensor(
    run: *const NxrtStreamRun,
    out: *mut *mut OrtValue,
    status: *mut i32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: borrowed run and writable slots by contract.
        let (Some(NxrtStreamRun(Stream::Tensor(r))), Some(out), Some(status)) =
            (unsafe { (run.as_ref(), out.as_mut(), status.as_mut()) })
        else {
            return Err(invalid("provide a tensor stream, output and status slots"));
        };
        *out = ptr::null_mut();
        let mut reader = r
            .reader
            .try_lock()
            .map_err(|_| invalid("use a single tensor reader"))?;
        *status = match reader.try_next() {
            Delivery::Pending => 0,
            Delivery::Publication(t) => {
                *out = Box::into_raw(Box::new(OrtValue {
                    inner: t.tensor().try_clone().map_err(failed)?,
                }));
                1
            }
            Delivery::Terminal(s) => s.summary()?.0,
            Delivery::End => 4,
        };
        Ok(())
    })
}

/// Upload one fixed-size data port and return one bundle after EOF.
/// Use positive staging and queue limits. Output items must equal one.
/// # Safety
/// Exclusively borrow a mode 2 model. Provide counted live fixed tensors,
/// UTF-8 input and output names, limits and an independent writable slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_start_upload(
    model: *mut NxrtModel,
    input: *const c_char,
    fixed: *const crate::state::NxrtTensorInput,
    count: usize,
    names: *const *const c_char,
    outputs: usize,
    staging_bytes: usize,
    limits: *const NxrtStreamLimits,
    out: *mut *mut NxrtStreamRun,
) -> *mut OrtStatus {
    // SAFETY: all input arrays and names live through return by contract.
    unsafe {
        create(out, || {
            let Some(NxrtModel {
                state: ModelState::Upload(runner),
                ..
            }) = model.as_mut()
            else {
                return Err(invalid("prepare a mode 2 upload model first"));
            };
            let limits = limits
                .as_ref()
                .ok_or_else(|| invalid("supply positive upload queue limits"))?;
            if limits.output_items != 1 {
                return Err(invalid("upload returns one bundle, set output_items to 1"));
            }
            let incoming = Limits {
                items: limits
                    .input_items
                    .try_into()
                    .map_err(|_| invalid("choose a positive input_items"))?,
                bytes: limits
                    .input_bytes
                    .try_into()
                    .map_err(|_| invalid("choose a positive input_bytes"))?,
            };
            let output_bytes = limits
                .output_bytes
                .try_into()
                .map_err(|_| invalid("choose a positive output_bytes"))?;
            let fixed = super::inputs(fixed, count)?
                .iter()
                .map(|f| {
                    let key = text(f.name)?.to_owned();
                    let t = f
                        .tensor
                        .as_ref()
                        .ok_or_else(|| invalid(format!("supply fixed input {key:?}")))?;
                    Ok((key, TensorPacket::copy(&t.inner).map_err(failed)?))
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let keys = super::inputs(names, outputs)?
                .iter()
                .map(|&p| text(p).map(str::to_owned))
                .collect::<Result<Vec<_>, Error>>()?;
            let run = runner
                .start(UploadRequest {
                    input: text(input)?.to_owned(),
                    fixed,
                    outputs: keys,
                    staging_bytes,
                    incoming,
                    output_bytes,
                })
                .map_err(failed)?;
            Ok(NxrtStreamRun(Stream::Upload(
                Ports::new(run, limits.input_bytes),
                outputs,
            )))
        })
    }
}

/// Send a contiguous rank-one chunk at a zero-based element offset.
/// Status 1 accepted, 0 retry after credit, 2 closed. Read the outcome for validation errors.
/// # Safety
/// Borrow live handles and a writable status through return. Serialize with finish.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_upload_send(
    run: *const NxrtStreamRun,
    offset: usize,
    value: *const OrtValue,
    status: *mut i32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: borrowed live slots through return.
        let (Some(NxrtStreamRun(Stream::Upload(r, _))), Some(t), Some(status)) =
            (unsafe { (run.as_ref(), value.as_ref(), status.as_mut()) })
        else {
            return Err(invalid("provide an upload stream, tensor and status slot"));
        };
        send_tensor(r, t, status, |packet| TensorChunk { offset, packet })
    })
}

/// Status 0 pending, 1 complete bundle in requested order, 2 completed,
/// 3 cancelled, 4 end. Release each returned value separately.
/// # Safety
/// One reader borrows the run, a writable array of count slots and a distinct status.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_upload_next(
    run: *const NxrtStreamRun,
    out: *mut *mut OrtValue,
    count: usize,
    status: *mut i32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: run and status are live through return.
        let (Some(NxrtStreamRun(Stream::Upload(r, n))), Some(status)) =
            (unsafe { (run.as_ref(), status.as_mut()) })
        else {
            return Err(invalid("provide an upload stream and status slot"));
        };
        if count != *n || out.is_null() {
            return Err(invalid(format!(
                "provide {n} upload output slots, got {count}"
            )));
        }
        // SAFETY: count matches the validated input name array and caller provides disjoint writable slots.
        let out = unsafe { std::slice::from_raw_parts_mut(out, count) };
        out.fill(ptr::null_mut());
        let mut reader = r
            .reader
            .try_lock()
            .map_err(|_| invalid("use a single upload reader"))?;
        *status = match reader.try_next() {
            Delivery::Pending => 0,
            Delivery::Publication(bundle) => {
                let values = bundle
                    .tensors()
                    .iter()
                    .map(|t| t.try_clone().map(|inner| Box::new(OrtValue { inner })))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(failed)?;
                for (slot, value) in out.iter_mut().zip(values) {
                    *slot = Box::into_raw(value);
                }
                1
            }
            Delivery::Terminal(s) => s.summary()?.0,
            Delivery::End => 4,
        };
        Ok(())
    })
}
