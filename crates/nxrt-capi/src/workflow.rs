//! Optional managed workflow ABI. One worker owns a sequence and its tensors.
use super::state::{create, inputs, invalid, text};
use super::{OrtErrorCode, OrtSessionOptions, OrtStatus, OrtValue, admission, guard};
use nxrt_engine::managed::HostWorkflow;
use std::{ffi::c_char, num::NonZeroUsize, path::Path, ptr};

pub struct NxrtWorkflow {
    inner: HostWorkflow,
    host: Option<nxrt_session::admission::Admission>,
}

fn failed(e: impl std::fmt::Display) -> (OrtErrorCode, String) {
    (OrtErrorCode::Fail, format!("{e:#}"))
}

/// Open a CPU workflow directory or package. Null entry selects the root.
/// Set capacity to zero for ordinary directory execution. A positive slot
/// capacity, an explicit entry or an archive selects the managed loader
/// (one slot position by default).
/// Only admission and model load limits are taken from options.
/// Set feedback to 1 to retain matching application input/output names
/// between turns, initialized to zeros with empty symbolic dimensions.
/// # Safety
/// Borrow UTF-8 strings and optional options through return. Supply a writable
/// out slot. Serialize all use and release on the creating thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_create_workflow(
    path: *const c_char,
    entry: *const c_char,
    capacity: usize,
    feedback: i32,
    options: *const OrtSessionOptions,
    out: *mut *mut NxrtWorkflow,
) -> *mut OrtStatus {
    // SAFETY: pointers and optional arguments are borrowed for this call.
    unsafe {
        create(out, || {
            let options = options.as_ref();
            let host = options.and_then(|o| o.admission.clone());
            let limits = options.map(|o| o.load_limits).unwrap_or_default();
            let capacity = NonZeroUsize::new(capacity);
            let entry = if entry.is_null() {
                None
            } else {
                Some(text(entry)?)
            };
            let inner = {
                let _permit = admission::enter(host.as_ref())?;
                HostWorkflow::open(
                    Path::new(text(path)?),
                    entry,
                    capacity,
                    limits,
                    feedback != 0,
                )
                .map_err(failed)?
            };
            Ok(NxrtWorkflow { inner, host })
        })
    }
}

/// Execute one turn. Release each successful output with nxrt_release_value.
/// Reset after an execution failure before reusing a sequence.
/// # Safety
/// Borrow an exclusive live workflow, counted arrays of UTF-8 names and
/// tensor handles, and n_outputs disjoint writable slots through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_run_workflow(
    workflow: *mut NxrtWorkflow,
    input_names: *const *const c_char,
    input_values: *const *const OrtValue,
    n_inputs: usize,
    output_names: *const *const c_char,
    n_outputs: usize,
    out_values: *mut *mut OrtValue,
) -> *mut OrtStatus {
    guard(|| {
        if n_outputs == 0
            || n_outputs > isize::MAX as usize / size_of::<*mut OrtValue>()
            || out_values.is_null()
        {
            return Err(invalid("request at least one workflow output"));
        }
        // SAFETY: all arrays have the stated lengths and handles live through return.
        unsafe {
            let out = std::slice::from_raw_parts_mut(out_values, n_outputs);
            out.fill(ptr::null_mut());
            let w = workflow.as_mut().ok_or_else(|| invalid("null workflow"))?;
            let _permit = admission::enter(w.host.as_ref())?;
            let feeds = inputs(input_names, n_inputs)?
                .iter()
                .zip(inputs(input_values, n_inputs)?)
                .map(|(&key, &value)| {
                    Ok((
                        text(key)?,
                        &value
                            .as_ref()
                            .ok_or_else(|| invalid("null workflow input"))?
                            .inner,
                    ))
                })
                .collect::<Result<Vec<_>, (OrtErrorCode, String)>>()?;
            let names = inputs(output_names, n_outputs)?
                .iter()
                .map(|&s| text(s))
                .collect::<Result<Vec<_>, _>>()?;
            let results = w.inner.run(&feeds, &names).map_err(failed)?;
            for (slot, inner) in out.iter_mut().zip(results) {
                *slot = Box::into_raw(Box::new(OrtValue { inner }));
            }
        }
        Ok(())
    })
}

/// Begin a new sequence while retaining compiled graphs.
/// # Safety
/// Borrow an exclusive live workflow for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_reset_workflow(workflow: *mut NxrtWorkflow) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: exclusive live workflow by contract.
        let w = unsafe { workflow.as_mut() }.ok_or_else(|| invalid("null workflow"))?;
        let _permit = admission::enter(w.host.as_ref())?;
        w.inner.reset().map_err(failed)
    })
}

/// Read optional vocabulary size (zero when absent), EOS membership for token
/// and retained feedback payload size.
/// # Safety
/// Borrow the workflow and three writable scalar slots through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_workflow_info(
    workflow: *const NxrtWorkflow,
    token: i64,
    vocabulary: *mut usize,
    stop: *mut i32,
    bytes: *mut usize,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: live workflow and disjoint writable scalars by contract.
        unsafe {
            let w = workflow.as_ref().ok_or_else(|| invalid("null workflow"))?;
            let t = w.inner.tokenizer();
            *vocabulary
                .as_mut()
                .ok_or_else(|| invalid("null vocabulary"))? =
                t.and_then(|t| t.vocab_size).unwrap_or_default();
            *stop.as_mut().ok_or_else(|| invalid("null stop"))? = i32::from(
                t.and_then(|t| t.special_tokens.as_ref())
                    .is_some_and(|s| s.eos_token_id.iter().any(|&id| i64::from(id) == token)),
            );
            *bytes.as_mut().ok_or_else(|| invalid("null bytes"))? =
                w.inner.feedback_bytes().map_err(failed)?;
        }
        Ok(())
    })
}

/// # Safety
/// Pass null or a live workflow exactly once on its owning thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_workflow(workflow: *mut NxrtWorkflow) {
    if !workflow.is_null() {
        // SAFETY: unique ownership returned by nxrt_create_workflow.
        drop(unsafe { Box::from_raw(workflow) });
    }
}
