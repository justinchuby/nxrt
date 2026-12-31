//! Optional managed workflow ABI. One worker owns a sequence and its tensors.
pub mod completion;
pub mod decoder;
pub mod preview;
pub mod publications;
pub mod speech;
pub mod stream;
pub mod utterances;
use super::state::{create, inputs, invalid, text};
use super::{OrtErrorCode, OrtSessionOptions, OrtStatus, OrtValue, admission, guard};
use nxrt_engine::application::{
    FiniteModel, GenerationView, InspectedModel, PreviewModel, PublicationModel, StreamRunner,
    TensorModel, TensorPacket, completion::CompletionModel,
};
use nxrt_engine::managed::HostWorkflow;
use nxrt_engine::transcription::{paired::SpeechModel, transducer::Transducer};
use std::{ffi::c_char, num::NonZeroUsize, path::Path, ptr};

pub struct NxrtWorkflow {
    inner: HostWorkflow,
    host: Option<nxrt_session::admission::ConcurrencyLimiter>,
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
    // SAFETY: arrays and handle are borrowed as required by run_named.
    unsafe {
        run_named(
            workflow,
            ptr::null(),
            input_names,
            input_values,
            n_inputs,
            output_names,
            n_outputs,
            out_values,
        )
    }
}

type Error = (OrtErrorCode, String);
type Grant = nxrt_session::admission::ConcurrencyLimiter;
type Tensor = nxrt_session::Tensor;

trait NamedRun {
    fn admission(&self) -> Option<&Grant>;
    fn invoke(
        &mut self,
        projection: Option<&str>,
        feeds: &[(&str, &Tensor)],
        names: &[&str],
    ) -> Result<Vec<Tensor>, Error>;
}

impl NamedRun for NxrtWorkflow {
    fn admission(&self) -> Option<&Grant> {
        self.host.as_ref()
    }
    fn invoke(
        &mut self,
        projection: Option<&str>,
        feeds: &[(&str, &Tensor)],
        names: &[&str],
    ) -> Result<Vec<Tensor>, Error> {
        if projection.is_some() {
            return Err(invalid("select projections on a prepared tensor model"));
        }
        self.inner.run(feeds, names).map_err(failed)
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_named<T: NamedRun>(
    workflow: *mut T,
    projection: *const c_char,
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
            let w = workflow
                .as_mut()
                .ok_or_else(|| invalid("missing workflow handle, open a model before running"))?;
            let grant = w.admission().cloned();
            let _permit = admission::enter(grant.as_ref())?;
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
            let key = if projection.is_null() {
                None
            } else {
                Some(text(projection)?)
            };
            let results = w.invoke(key, &feeds, &names)?;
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

/// One owner-thread handle. Preparation consumes the inspection in place.
pub struct NxrtModel {
    host: Option<Grant>,
    descriptors: String,
    state: ModelState,
}
enum ModelState {
    Inspected(Box<InspectedModel>),
    Prepared {
        model: Box<FiniteModel>,
        unavailable: std::collections::BTreeMap<String, String>,
    },
    Resident(Box<StreamRunner<FiniteModel>>),
    Publications(Box<PublicationModel>),
    Preview(Box<StreamRunner<PreviewModel>>),
    Upload(Box<StreamRunner<TensorModel>>),
    TensorStream(Box<StreamRunner<TensorModel>>),
    Completion(Box<StreamRunner<CompletionModel>>),
    Decoder(Box<StreamRunner<nxrt_engine::Engine>>),
    Transducer(Box<StreamRunner<Transducer>>),
    Speech(Box<StreamRunner<SpeechModel>>),
    Failed,
}
impl NamedRun for NxrtModel {
    fn admission(&self) -> Option<&Grant> {
        // Resident calls acquire their single permit on the model owner.
        if matches!(self.state, ModelState::Resident(_)) {
            return None;
        }
        self.host.as_ref()
    }
    fn invoke(
        &mut self,
        projection: Option<&str>,
        feeds: &[(&str, &Tensor)],
        names: &[&str],
    ) -> Result<Vec<Tensor>, Error> {
        match &mut self.state {
            ModelState::Resident(worker) => {
                let inputs = feeds
                    .iter()
                    .map(|&(key, tensor)| TensorPacket::copy(tensor).map(|p| (key.to_owned(), p)))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(failed)?;
                let outputs = names.iter().map(|&key| key.to_owned()).collect();
                Ok(worker
                    .run_tensors(projection.map(str::to_owned), inputs, outputs)
                    .map_err(failed)?
                    .into_iter()
                    .map(TensorPacket::into_tensor)
                    .collect())
            }
            ModelState::Prepared { model, .. } => match projection {
                Some(key) => model.run_projection(key, feeds, names),
                None => model.run(feeds, names),
            }
            .map_err(failed),
            _ => Err(invalid(
                "prepare a finite tensor contract before running, inspect again after failed preparation",
            )),
        }
    }
}

/// Unverified archive directory facts. Declared bytes do not predict resident memory.
#[repr(C)]
pub struct NxrtPackagePreview {
    pub entries: usize,
    pub declared_bytes: u64,
    pub has_manifest: u8,
    pub metadata_documents: usize,
}

/// Inspect an exact archive suffix of at most 256 KiB. Load the complete
/// verified package before trusting these claims.
/// # Safety
/// Borrow len readable tail bytes and a disjoint writable out slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_preview_package(
    tail: *const u8,
    len: usize,
    total: u64,
    out: *mut NxrtPackagePreview,
) -> *mut OrtStatus {
    guard(|| {
        if !(1..=256 * 1024).contains(&len) || total < len as u64 {
            return Err(invalid(
                "provide a suffix of 1 to 262144 bytes within the package length",
            ));
        }
        // SAFETY: caller grants the stated input and disjoint output borrows.
        let (bytes, out) = unsafe { (inputs(tail, len)?, out.as_mut()) };
        let out = out.ok_or_else(|| invalid("provide a package preview output slot"))?;
        let p = nxrt_engine::PackagePreview::from_tail(bytes, total).map_err(failed)?;
        *out = NxrtPackagePreview {
            entries: p.entries,
            declared_bytes: p.declared_bytes,
            has_manifest: p.has_manifest.into(),
            metadata_documents: p.metadata_documents,
        };
        Ok(())
    })
}

/// Check a local package's default text generation entry without creating sessions.
/// # Safety
/// Borrow a NUL-terminated UTF-8 path for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_check_text_generation(path: *const c_char) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: the caller supplies a borrowed C string.
        let path = unsafe { text(path)? };
        InspectedModel::inspect(Path::new(path), Default::default())
            .and_then(InspectedModel::check_text_generation)
            .map_err(failed)
    })
}

/// Read bounded local workflow declarations without opening graphs or weights.
/// Resolve the session device request against the managed owner. Descriptors
/// expose strict exclusions, permitted fallback and workflow I/O estimates.
/// Omit exact v3 driver contracts (namespace.name@revision) during inspection
/// and preparation. Required omissions prevent preparation.
/// # Safety
/// Borrow disabled_count UTF-8 C strings (array may be null for zero).
/// Borrow a UTF-8 path and optional options and provide a writable out slot.
/// Serialize all use and release on the creating thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_inspect_workflow_model(
    path: *const c_char,
    options: *const OrtSessionOptions,
    disabled_drivers: *const *const c_char,
    disabled_count: usize,
    out: *mut *mut NxrtModel,
) -> *mut OrtStatus {
    // SAFETY: borrowed options, path and output meet the contracts above.
    unsafe {
        create(out, || {
            let options = options.as_ref();
            let host = options.and_then(|o| o.admission.clone());
            let _permit = admission::enter(host.as_ref())?;
            let config = nxrt_engine::EngineConfig {
                disabled_workflow_drivers: inputs(disabled_drivers, disabled_count)?
                    .iter()
                    .map(|&key| text(key).map(str::to_owned))
                    .collect::<Result<_, _>>()?,
                onnx_load_limits: options.map(|o| o.load_limits).unwrap_or_default(),
                ..Default::default()
            };
            let inspected = InspectedModel::inspect_for(
                Path::new(text(path)?),
                config,
                &Default::default(),
                options.map(|o| o.device).unwrap_or_default(),
            )
            .map_err(failed)?;
            let descriptors = inspected.describe_json().map_err(failed)?;
            drop(_permit);
            Ok(NxrtModel {
                host,
                descriptors,
                state: ModelState::Inspected(Box::new(inspected)),
            })
        })
    }
}

/// Borrow UTF-8 JSON descriptors through model release. The bytes are not NUL terminated.
/// # Safety
/// Provide a live model and disjoint writable data and size slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_workflow_model_descriptors(
    model: *const NxrtModel,
    data: *mut *const u8,
    size: *mut usize,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: all slots are valid and disjoint by contract.
        unsafe {
            let m = model
                .as_ref()
                .ok_or_else(|| invalid("inspect a model before reading descriptors"))?;
            let data = data
                .as_mut()
                .ok_or_else(|| invalid("provide a descriptor data slot"))?;
            let size = size
                .as_mut()
                .ok_or_else(|| invalid("provide a descriptor size slot"))?;
            *data = m.descriptors.as_ptr();
            *size = m.descriptors.len();
        }
        Ok(())
    })
}

/// Prepare a tensor input contract once. A null entry selects the compatible default.
/// Select nxrt.tensor, nxrt.projection, nxrt.publications or a finite task contract advertised during inspection.
/// On failure release the model and inspect again.
/// # Safety
/// Borrow an exclusive model, a UTF-8 contract ID and optional UTF-8 entry key through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_prepare_tensor_model(
    model: *mut NxrtModel,
    entry: *const c_char,
    contract: *const c_char,
    version: u32,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller provides a UTF-8 contract ID through return.
        let contract = unsafe { text(contract)? };
        // SAFETY: caller provides exclusive access and a valid optional key.
        let (m, key) = unsafe {
            (
                model
                    .as_mut()
                    .ok_or_else(|| invalid("inspect a model before preparation"))?,
                if entry.is_null() {
                    None
                } else {
                    Some(text(entry)?)
                },
            )
        };
        let _permit = admission::enter(m.host.as_ref())?;
        if !matches!(m.state, ModelState::Inspected(_)) {
            return Err(invalid(
                "model inspection already consumed, inspect again to select a new entry",
            ));
        }
        if let ModelState::Inspected(inspected) =
            std::mem::replace(&mut m.state, ModelState::Failed)
        {
            let selection = inspected
                .resolve(key, Some((contract, version)))
                .map_err(failed)?;
            m.state = if contract == "nxrt.publications" {
                ModelState::Publications(Box::new(
                    selection.prepare_publications().map_err(failed)?,
                ))
            } else if selection
                .descriptor()
                .generation
                .values()
                .any(|v| matches!(v, GenerationView::NeedsPreparation { .. }))
            {
                ModelState::Resident(Box::new(
                    StreamRunner::prepare(move || selection.prepare_finite(), m.host.clone())
                        .map_err(failed)?,
                ))
            } else {
                let unavailable = selection
                    .descriptor()
                    .generation
                    .iter()
                    .filter_map(|(key, view)| match view {
                        GenerationView::Unavailable { reason } => {
                            Some((key.clone(), reason.clone()))
                        }
                        GenerationView::NeedsPreparation { .. } => None,
                    })
                    .collect();
                ModelState::Prepared {
                    model: Box::new(selection.prepare_finite().map_err(failed)?),
                    unavailable,
                }
            };
        }
        Ok(())
    })
}

/// Execute an independent finite tensor call. Release each result with nxrt_release_value.
/// Null projection uses the prepared entry. A name selects a direct v3 projection
/// of that entry for this call, without reopening the package.
/// # Safety
/// Borrow an exclusive prepared model, an optional UTF-8 projection key, counted arrays of UTF-8 names and
/// live tensor handles, and n_outputs disjoint writable slots through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_run_tensor_model(
    workflow: *mut NxrtModel,
    projection: *const c_char,
    input_names: *const *const c_char,
    input_values: *const *const OrtValue,
    n_inputs: usize,
    output_names: *const *const c_char,
    n_outputs: usize,
    out_values: *mut *mut OrtValue,
) -> *mut OrtStatus {
    // SAFETY: arrays and handle are borrowed as required by run_named.
    unsafe {
        run_named(
            workflow,
            projection,
            input_names,
            input_values,
            n_inputs,
            output_names,
            n_outputs,
            out_values,
        )
    }
}

/// # Safety
/// Release a live model once on the owner thread after all calls finish, or pass null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_workflow_model(model: *mut NxrtModel) {
    if !model.is_null() {
        // SAFETY: ownership transfers back exactly once.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(model) })
        }));
    }
}
