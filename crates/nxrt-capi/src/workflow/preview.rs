//! A preview lease pins output credit. Resolution bypasses the queue.
use super::{
    Error, ModelState, NxrtModel, OrtStatus, OrtValue, admission, create, failed, guard, inputs,
    invalid,
    publications::NxrtPublication,
    stream::{NxrtStreamRun, Ports, Stream, Summary},
    text,
};
use crate::state::NxrtTensorInput;
use nxrt_engine::{
    application::{
        Preview, PreviewOutcome, Revision, StreamRunner, TensorPacket,
        transport::{Delivery, Lease, Limits},
    },
    pipeline::{TurnAbortReason, TurnTransactionOutcome as Decision},
};
use std::{ffi::c_char, ptr};

impl Summary for PreviewOutcome {
    fn summary(&self) -> Result<(i32, Option<u64>), Error> {
        match &self.resolution {
            Some(Decision::Committed { .. }) => Ok((2, None)),
            Some(Decision::AbortToBaseline {
                reason: TurnAbortReason::Cancellation,
                ..
            }) => Ok((3, None)),
            _ => Err(self.error.as_ref().map(failed).unwrap_or_else(|| {
                failed("preview missing resolution, discard and reopen the model")
            })),
        }
    }
}

/// Prepare an entry that declares provisional revisions.
/// # Safety
/// Exclusively borrow the inspection on its owner thread. Entry is null or a live UTF-8 key.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_prepare_preview(
    model: *mut NxrtModel,
    entry: *const c_char,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: model is exclusively borrowed.
        let m = unsafe { model.as_mut() }
            .ok_or_else(|| invalid("inspect a model before preparing a preview"))?;
        // SAFETY: non-null entry is a live UTF-8 key.
        let entry = if entry.is_null() {
            None
        } else {
            Some(unsafe { text(entry) }?.to_owned())
        };
        let _permit = admission::enter(m.host.as_ref())?;
        if !matches!(m.state, ModelState::Inspected(_)) {
            return Err(invalid("inspection consumed, inspect a new preview model"));
        }
        if let ModelState::Inspected(inspected) =
            std::mem::replace(&mut m.state, ModelState::Failed)
        {
            let runner = StreamRunner::<Preview>::prepare(
                move || {
                    inspected
                        .resolve(entry.as_deref(), Some(("nxrt.publications", 1)))?
                        .prepare_preview()
                },
                m.host.clone(),
            )
            .map_err(failed)?;
            m.state = ModelState::Preview(Box::new(runner));
        }
        Ok(())
    })
}

/// Start with complete fixed arguments. Journal and output queue limits are independent.
/// # Safety
/// Exclusively borrow the prepared model on its owner thread. Provide counted live
/// tensor bindings with UTF-8 names and a disjoint writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_start_preview(
    model: *mut NxrtModel,
    feeds: *const NxrtTensorInput,
    count: usize,
    journal_items: usize,
    journal_bytes: usize,
    queue_items: usize,
    queue_bytes: usize,
    out: *mut *mut NxrtStreamRun,
) -> *mut OrtStatus {
    // SAFETY: exclusive handle, readable feeds and independent output through return.
    unsafe {
        create(out, || {
            let m = model
                .as_mut()
                .ok_or_else(|| invalid("provide a prepared preview model"))?;
            let ModelState::Preview(runner) = &mut m.state else {
                return Err(invalid("call nxrt_prepare_preview before starting"));
            };
            let limits = |items: usize, bytes: usize, field: &str| -> Result<Limits, Error> {
                Ok(Limits {
                    items: items
                        .try_into()
                        .map_err(|_| invalid(format!("choose a positive {field} item limit")))?,
                    bytes: bytes
                        .try_into()
                        .map_err(|_| invalid(format!("choose a positive {field} byte limit")))?,
                })
            };
            let journal = limits(journal_items, journal_bytes, "journal")?;
            let queue = limits(queue_items, queue_bytes, "queue")?;
            let args = inputs(feeds, count)?
                .iter()
                .map(|f| {
                    let name = text(f.name)?.to_owned();
                    let value = f
                        .tensor
                        .as_ref()
                        .ok_or_else(|| invalid(format!("supply a live tensor for {name:?}")))?;
                    Ok((name, TensorPacket::copy(&value.inner).map_err(failed)?))
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let run = runner
                .start(Preview {
                    inputs: args,
                    journal,
                    queue,
                })
                .map_err(failed)?;
            Ok(NxrtStreamRun(Stream::Preview(Ports::new(run, 0))))
        })
    }
}

pub struct NxrtPreviewLease(Lease<Revision>);

/// Status 0 pending, 1 revision, 2 terminal. On terminal read nxrt_preview_decision.
/// Names are borrowed from the lease. Release the payload separately with nxrt_release_value.
/// # Safety
/// Use one reader with a live run and three disjoint writable output slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_preview_next(
    run: *const NxrtStreamRun,
    lease: *mut *mut NxrtPreviewLease,
    out: *mut NxrtPublication,
    status: *mut i32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: disjoint borrowed slots by contract.
        let (Some(NxrtStreamRun(Stream::Preview(p))), Some(lease), Some(out), Some(status)) =
            (unsafe { (run.as_ref(), lease.as_mut(), out.as_mut(), status.as_mut()) })
        else {
            return Err(invalid(
                "provide a preview run, lease, publication and status slots",
            ));
        };
        *lease = ptr::null_mut();
        *out = NxrtPublication::default();
        let mut reader = p
            .reader
            .try_lock()
            .map_err(|_| invalid("use one preview reader"))?;
        *status = match reader.try_next() {
            Delivery::Pending => 0,
            Delivery::Publication(item) => {
                let r = Box::new(NxrtPreviewLease(item));
                let payload =
                    r.0.payload
                        .as_ref()
                        .map(|t| t.try_clone())
                        .transpose()
                        .map_err(failed)?;
                *out = NxrtPublication::revision(&r.0);
                if let Some(inner) = payload {
                    out.payload = Box::into_raw(Box::new(OrtValue { inner }));
                }
                *lease = Box::into_raw(r);
                1
            }
            Delivery::Terminal(_) | Delivery::End => 2,
        };
        Ok(())
    })
}

/// # Safety
/// Release a returned lease once after reading its borrowed names.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_preview_lease(lease: *mut NxrtPreviewLease) {
    if !lease.is_null() {
        // SAFETY: ownership transfers back once.
        drop(unsafe { Box::from_raw(lease) });
    }
}

/// Kind 0 pending, 1 committed, 2 aborted. Reason 1 execution, 2 cancellation,
/// 3 commit failure. For a failed operation retrieve the cause via nxrt_stream_outcome.
#[repr(C)]
#[derive(Default)]
pub struct NxrtDecision {
    pub kind: i32,
    pub reason: i32,
    pub transaction: u64,
    pub baseline: u64,
    pub streams: usize,
}
#[repr(C)]
pub struct NxrtBaselineCursor {
    pub output: *const u8,
    pub output_len: usize,
    pub stream: *const u8,
    pub stream_len: usize,
    pub head: u64,
    pub sequence: u64,
    pub lineage: u64,
    pub closed: i32,
}

/// Read the authoritative decision even after cancelling with an outstanding lease.
/// # Safety
/// Borrow a live preview run and disjoint writable decision slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_preview_decision(
    run: *const NxrtStreamRun,
    out: *mut NxrtDecision,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: live, disjoint slots by contract.
        let (Some(NxrtStreamRun(Stream::Preview(p))), Some(out)) =
            (unsafe { (run.as_ref(), out.as_mut()) })
        else {
            return Err(invalid("provide a preview run and decision slot"));
        };
        *out = NxrtDecision::default();
        let Some(t) = p.control.outcome() else {
            return Ok(());
        };
        let (transaction, baseline) = match &t.resolution {
            Some(Decision::Committed {
                transaction,
                baseline,
            }) => {
                out.kind = 1;
                (transaction, baseline)
            }
            Some(Decision::AbortToBaseline {
                transaction,
                baseline,
                reason,
                streams,
            }) => {
                out.kind = 2;
                out.reason = match reason {
                    TurnAbortReason::ExecutionFailure => 1,
                    TurnAbortReason::Cancellation => 2,
                    TurnAbortReason::CommitFailure => 3,
                };
                out.streams = streams.len();
                (transaction, baseline)
            }
            None => {
                return Err(t.error.as_ref().map(failed).unwrap_or_else(|| {
                    failed("missing preview decision, discard and reopen the model")
                }));
            }
        };
        out.transaction = transaction.0;
        out.baseline = baseline.0;
        Ok(())
    })
}

/// Read a zero-based rollback cursor. The run owns both names until release.
/// # Safety
/// Borrow a live preview run and independent writable cursor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_preview_cursor(
    run: *const NxrtStreamRun,
    index: usize,
    out: *mut NxrtBaselineCursor,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: live, disjoint slots by contract.
        let (Some(NxrtStreamRun(Stream::Preview(p))), Some(out)) =
            (unsafe { (run.as_ref(), out.as_mut()) })
        else {
            return Err(invalid("provide a preview run and cursor slot"));
        };
        let t = p
            .control
            .outcome()
            .ok_or_else(|| invalid("await a preview decision before reading rollback cursors"))?;
        let Some(Decision::AbortToBaseline { streams, .. }) = &t.resolution else {
            return Err(invalid("only aborted previews have rollback cursors"));
        };
        let c = streams.get(index).ok_or_else(|| {
            invalid(format!(
                "cursor {index} out of bounds, select below {}",
                streams.len()
            ))
        })?;
        *out = NxrtBaselineCursor {
            output: c.output.as_ptr(),
            output_len: c.output.len(),
            stream: c.stream.0.as_ptr(),
            stream_len: c.stream.0.len(),
            head: c.head,
            sequence: c.sequence,
            lineage: c.lineage,
            closed: i32::from(c.closed),
        };
        Ok(())
    })
}
