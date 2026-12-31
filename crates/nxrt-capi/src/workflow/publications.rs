//! Bounded, owner-thread access to a committed workflow journal.
use super::{
    ModelState, NxrtModel, OrtStatus, OrtValue, Tensor, admission, create, failed, guard, inputs,
    invalid, text,
};
use crate::state::NxrtTensorInput;
use nxrt_engine::{
    application::transport::Limits,
    pipeline::{
        OutputFinality, PipelineOutputs, TypedRevisionOperation as Op,
        WorkflowOutputPublication as Frame,
    },
};

pub struct NxrtJournal {
    outputs: PipelineOutputs,
    index: usize,
}

/// kind: 0 end, 1 materialized, 2 event, 3 revision v1, 4 commit.
/// operation: 0 none, 1 append, 2 replace, 3 retract, 4 finalize.
/// Sequence applies to events and revisions. Revision, lineage and base apply
/// to revisions. Transaction applies to revisions and commits, baseline to commits.
/// A provisional record is confirmed by the later commit in this same journal.
#[repr(C)]
#[derive(Default)]
pub struct NxrtPublication {
    pub kind: i32,
    pub operation: i32,
    pub provisional: i32,
    pub output: *const u8,
    pub output_len: usize,
    pub stream: *const u8,
    pub stream_len: usize,
    pub sequence: u64,
    pub revision: u64,
    pub lineage: u64,
    pub base: u64,
    pub transaction: u64,
    pub baseline: u64,
    pub payload: *mut OrtValue,
}

fn operation(op: Option<Op>) -> i32 {
    match op {
        None => 0,
        Some(Op::Append) => 1,
        Some(Op::Replace) => 2,
        Some(Op::Retract) => 3,
        Some(Op::Finalize) => 4,
    }
}

impl NxrtPublication {
    pub(super) fn revision<T>(r: &nxrt_engine::pipeline::TypedRevisionEnvelope<T>) -> Self {
        Self {
            kind: 3,
            operation: operation(Some(r.operation)),
            provisional: i32::from(r.finality == OutputFinality::Provisional),
            output: r.output.as_ptr(),
            output_len: r.output.len(),
            stream: r.stream.0.as_ptr(),
            stream_len: r.stream.0.len(),
            sequence: r.sequence.0,
            revision: r.revision.0,
            lineage: r.lineage.0,
            base: r.base.0,
            transaction: r.transaction.0,
            ..Self::default()
        }
    }
}

/// Run one independent nxrt.publications call with positive item and logical
/// tensor byte limits. Success returns the committed journal in emitted order.
/// # Safety
/// Exclusively borrow a prepared model, readable inputs with UTF-8 names and
/// live tensors and a writable out slot. Use and release on the owner thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_run_publications(
    model: *mut NxrtModel,
    feeds: *const NxrtTensorInput,
    count: usize,
    items: usize,
    bytes: usize,
    out: *mut *mut NxrtJournal,
) -> *mut OrtStatus {
    // SAFETY: exclusive model and valid input and output storage through return.
    unsafe {
        create(out, || {
            let model = model
                .as_mut()
                .ok_or_else(|| invalid("supply a live model"))?;
            let ModelState::Publications(program) = &mut model.state else {
                return Err(invalid(
                    "prepare nxrt.publications before opening a journal",
                ));
            };
            let limits = Limits {
                items: items
                    .try_into()
                    .map_err(|_| invalid("supply a positive publication count limit"))?,
                bytes: bytes
                    .try_into()
                    .map_err(|_| invalid("supply a positive journal byte limit"))?,
            };
            let _permit = admission::enter(model.host.as_ref())?;
            let args = inputs(feeds, count)?
                .iter()
                .map(|i| {
                    Ok((
                        text(i.name)?,
                        &i.tensor
                            .as_ref()
                            .ok_or_else(|| invalid("supply a live publication input tensor"))?
                            .inner,
                    ))
                })
                .collect::<Result<Vec<_>, super::Error>>()?;
            let outputs = program.run(&args, limits).map_err(failed)?;
            Ok(NxrtJournal { outputs, index: 0 })
        })
    }
}

/// Read one record. Output and stream are UTF-8 borrowed until journal release.
/// Each non-null payload is independently owned. Release it with nxrt_release_value.
/// At end, subsequent reads also return kind zero.
/// # Safety
/// Exclusively borrow a live journal and provide a disjoint writable record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_next_publication(
    journal: *mut NxrtJournal,
    out: *mut NxrtPublication,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: exclusive, disjoint storage by contract.
        let (journal, out) = unsafe { (journal.as_mut(), out.as_mut()) };
        let journal = journal.ok_or_else(|| invalid("open a journal before reading"))?;
        let out = out.ok_or_else(|| invalid("supply a publication slot"))?;
        *out = NxrtPublication::default();
        let Some(frame) = journal.outputs.publications().get(journal.index) else {
            return Ok(());
        };
        let (mut record, payload) = match frame {
            Frame::Materialized {
                output,
                operation: op,
                payload,
                finality,
            } => (
                NxrtPublication {
                    kind: 1,
                    stream: "".as_ptr(),
                    operation: operation(Some(*op)),
                    output: output.as_ptr(),
                    output_len: output.len(),
                    provisional: i32::from(*finality == OutputFinality::Provisional),
                    ..Default::default()
                },
                Some(payload),
            ),
            Frame::Event {
                output,
                stream,
                sequence,
                payload,
                finality,
            } => (
                NxrtPublication {
                    kind: 2,
                    sequence: sequence.0,
                    output: output.as_ptr(),
                    output_len: output.len(),
                    stream: stream.0.as_ptr(),
                    stream_len: stream.0.len(),
                    provisional: i32::from(*finality == OutputFinality::Provisional),
                    ..Default::default()
                },
                Some(payload),
            ),
            Frame::Revision(r) => (NxrtPublication::revision(r), r.payload.as_ref()),
            Frame::TransactionCommitted {
                transaction,
                baseline,
            } => (
                NxrtPublication {
                    kind: 4,
                    output: "".as_ptr(),
                    stream: "".as_ptr(),
                    transaction: transaction.0,
                    baseline: baseline.0,
                    ..Default::default()
                },
                None,
            ),
            Frame::AbortToBaseline { .. } => {
                return Err(failed(
                    "unexpected abort in a committed workflow journal, reopen the model",
                ));
            }
        };
        if let Some(value) = payload {
            let shape = value
                .shape()
                .iter()
                .map(|&n| usize::try_from(n))
                .collect::<Result<Vec<_>, _>>()
                .map_err(failed)?;
            let inner =
                Tensor::from_raw(value.dtype(), shape, value.as_raw_bytes().map_err(failed)?)
                    .map_err(failed)?;
            record.payload = Box::into_raw(Box::new(OrtValue { inner }));
        }
        *out = record;
        journal.index += 1;
        Ok(())
    })
}

/// # Safety
/// Transfer a live journal exactly once on its owner thread, or pass null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_journal(journal: *mut NxrtJournal) {
    if !journal.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: exclusive ownership transferred by caller.
            drop(unsafe { Box::from_raw(journal) })
        }));
    }
}
