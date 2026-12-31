//! Application-owned invocation. All admission, execution and sharing checks
//! belong to nxrt-session. Returning a candidate never advances the input.
use super::{OrtErrorCode, OrtStatus, OrtValue, guard, map_loader_error, session_err};
use nxrt_session::{
    ExecutionProviderOrder, SessionOutput,
    state::{InvocationSession, StateOwner, StateValue},
};
use std::{
    collections::HashMap,
    ffi::{CStr, c_char},
    num::NonZeroUsize,
    ptr,
};

pub struct NxrtStateOwner(StateOwner);
pub struct NxrtState(StateValue);
pub struct NxrtInvocation(
    InvocationSession,
    Option<nxrt_session::admission::ConcurrencyLimiter>,
);
pub struct NxrtResults {
    tensors: HashMap<String, SessionOutput>,
    states: HashMap<String, StateValue>,
}

#[repr(C)]
pub struct NxrtOwnerInput {
    pub name: *const c_char,
    pub owner: *const NxrtStateOwner,
}
#[repr(C)]
pub struct NxrtStateInput {
    pub name: *const c_char,
    pub state: *const NxrtState,
}
#[repr(C)]
pub struct NxrtTensorInput {
    pub name: *const c_char,
    pub tensor: *const OrtValue,
}

type Error = (OrtErrorCode, String);
fn load_source(
    path: &std::path::Path,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<(nxrt_ir::Graph, std::sync::Arc<nxrt_loader::WeightStore>), nxrt_loader::LoaderError> {
    #[cfg(feature = "package")]
    if nxrt_loader::archive::is_archive_path(path) {
        let (mut package, model) = nxrt_loader::archive::default_graph(path, limits)?;
        return package.source(&model, &[], limits);
    }
    nxrt_loader::load_model_ir_with_weights(path, limits)
}

pub(super) fn invalid(message: impl Into<String>) -> Error {
    (OrtErrorCode::InvalidArgument, message.into())
}

// All non-null arguments to these helpers must be valid for the call.
pub(super) unsafe fn text<'a>(s: *const c_char) -> Result<&'a str, Error> {
    if s.is_null() {
        return Err(invalid("missing name or path"));
    }
    // SAFETY: caller guarantees a live C string.
    unsafe { CStr::from_ptr(s) }
        .to_str()
        .map_err(|_| invalid("expected UTF-8"))
}
pub(super) unsafe fn inputs<'a, T>(p: *const T, n: usize) -> Result<&'a [T], Error> {
    if n == 0 {
        return Ok(&[]);
    }
    if p.is_null() || n > isize::MAX as usize / size_of::<T>() {
        return Err(invalid("provide a valid input array"));
    }
    // SAFETY: caller guarantees n initialized entries.
    Ok(unsafe { std::slice::from_raw_parts(p, n) })
}
pub(super) unsafe fn create<T>(
    out: *mut *mut T,
    build: impl FnOnce() -> Result<T, Error>,
) -> *mut OrtStatus {
    guard(|| {
        if out.is_null() {
            return Err(invalid("provide a handle output"));
        }
        // SAFETY: writable, independent slot, even if build fails.
        unsafe { out.write(ptr::null_mut()) };
        let value = Box::new(build()?);
        // SAFETY: transfer the only owning pointer on success.
        unsafe { out.write(Box::into_raw(value)) };
        Ok(())
    })
}

/// Create an independent Host sharing authority for a qualified opaque type.
/// Use pkg.nxrt.state and KVCache or TensorBundle. Provide a positive row
/// capacity (ignored for bundles). Reuse the owner to authorize handoff.
/// # Safety
/// Provide live strings and a separate writable output. Release with nxrt_release_state_owner.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_create_state_owner(
    domain: *const c_char,
    name: *const c_char,
    capacity: usize,
    out: *mut *mut NxrtStateOwner,
) -> *mut OrtStatus {
    // SAFETY: strings and output live through this call.
    unsafe {
        create(out, || {
            let rows = NonZeroUsize::new(capacity)
                .ok_or_else(|| invalid("provide a positive capacity"))?;
            StateOwner::host(text(domain)?, text(name)?, rows)
                .map(NxrtStateOwner)
                .map_err(session_err)
        })
    }
}

/// Open a Native CPU graph with explicit bindings, one per opaque input.
/// The invocation retains its own owner references. Zero max_bytes uses
/// loader defaults. Keep mapped model files immutable through last use.
/// # Safety
/// Provide a live path, count borrowed bindings with live names and owners,
/// an optional live admission handle and an independent writable output.
/// Release with nxrt_release_invocation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_create_invocation(
    path: *const c_char,
    max_bytes: usize,
    owners: *const NxrtOwnerInput,
    count: usize,
    host: *const super::admission::NxrtConcurrencyLimiter,
    out: *mut *mut NxrtInvocation,
) -> *mut OrtStatus {
    // SAFETY: arguments are borrowed for this call only.
    unsafe {
        create(out, || {
            let admission = host.as_ref().map(|host| &host.0);
            let _permit = super::admission::enter(admission)?;
            let mut bindings = Vec::new();
            for binding in inputs(owners, count)? {
                let owner = binding
                    .owner
                    .as_ref()
                    .ok_or_else(|| invalid("missing state owner"))?;
                bindings.push((text(binding.name)?, owner.0.clone()));
            }
            let (graph, weights) = load_source(
                text(path)?.as_ref(),
                &super::declarations::limits(max_bytes),
            )
            .map_err(|e| (map_loader_error(&e), e.to_string()))?;
            let providers = ExecutionProviderOrder::new(nxrt_session::cpu_allocator());
            InvocationSession::new(graph, weights, providers, &bindings)
                .map(|session| NxrtInvocation(session, admission.cloned()))
                .map_err(session_err)
        })
    }
}

/// Initialize a version when the graph proves an empty state is valid.
/// # Safety
/// Provide a live invocation, input name and separate writable output.
/// Release the independent pin with nxrt_release_state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_empty_state(
    session: *const NxrtInvocation,
    name: *const c_char,
    out: *mut *mut NxrtState,
) -> *mut OrtStatus {
    // SAFETY: session and name are borrowed through return.
    unsafe {
        create(out, || {
            let session = session
                .as_ref()
                .ok_or_else(|| invalid("missing invocation"))?;
            let _permit = super::admission::enter(session.1.as_ref())?;
            session
                .0
                .empty(text(name)?)
                .map(NxrtState)
                .map_err(session_err)
        })
    }
}

/// Copy named Host fields into a new fixed bundle. The input tensors remain caller-owned.
/// # Safety
/// Provide a live invocation, name, count borrowed named tensors and separate
/// writable output. Release the independent pin with nxrt_release_state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_initial_fields(
    session: *const NxrtInvocation,
    name: *const c_char,
    fields: *const NxrtTensorInput,
    count: usize,
    out: *mut *mut NxrtState,
) -> *mut OrtStatus {
    // SAFETY: names and tensors are borrowed through return.
    unsafe {
        create(out, || {
            let session = session
                .as_ref()
                .ok_or_else(|| invalid("missing invocation"))?;
            let _permit = super::admission::enter(session.1.as_ref())?;
            let mut values = Vec::new();
            for field in inputs(fields, count)? {
                let value = field
                    .tensor
                    .as_ref()
                    .ok_or_else(|| invalid("missing field tensor"))?;
                values.push((
                    text(field.name)?,
                    value
                        .inner
                        .try_clone()
                        .map_err(|e| invalid(e.to_string()))?,
                ));
            }
            session
                .0
                .initial_fields(text(name)?, values)
                .map(NxrtState)
                .map_err(session_err)
        })
    }
}

/// Execute synchronously without implicit feedback. Reuse the same input
/// version for independent branches. Discard results to abort publication.
/// # Safety
/// Borrow the invocation exclusively. Provide live named input arrays of the
/// stated lengths (nullable if empty) and an independent writable output.
/// Release the returned group with nxrt_release_results.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_invoke(
    session: *mut NxrtInvocation,
    tensors: *const NxrtTensorInput,
    n_tensors: usize,
    states: *const NxrtStateInput,
    n_states: usize,
    out: *mut *mut NxrtResults,
) -> *mut OrtStatus {
    // SAFETY: named values are borrowed through synchronous execution.
    unsafe {
        create(out, || {
            let session = session
                .as_mut()
                .ok_or_else(|| invalid("missing invocation"))?;
            let _permit = super::admission::enter(session.1.as_ref())?;
            let mut feeds = Vec::new();
            for input in inputs(tensors, n_tensors)? {
                let value = input
                    .tensor
                    .as_ref()
                    .ok_or_else(|| invalid("missing tensor input"))?;
                feeds.push((text(input.name)?, &value.inner));
            }
            let mut pins = Vec::new();
            for input in inputs(states, n_states)? {
                let pin = input
                    .state
                    .as_ref()
                    .ok_or_else(|| invalid("missing state input"))?;
                pins.push((text(input.name)?, &pin.0));
            }
            let (tensors, states) = session
                .0
                .invoke(&feeds, &pins)
                .map_err(session_err)?
                .into_parts();
            Ok(NxrtResults { tensors, states })
        })
    }
}

/// Take an ordinary tensor once. The tensor can outlive the group and invocation.
/// # Safety
/// Provide exclusive results, live name and separate writable output. Release with nxrt_release_value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_take_tensor(
    results: *mut NxrtResults,
    name: *const c_char,
    out: *mut *mut OrtValue,
) -> *mut OrtStatus {
    // SAFETY: exclusive results and borrowed string by contract.
    unsafe {
        create(out, || {
            let results = results.as_mut().ok_or_else(|| invalid("missing results"))?;
            let name = text(name)?;
            let inner = results
                .tensors
                .remove(name)
                .and_then(SessionOutput::into_tensor)
                .ok_or_else(|| invalid(format!("no remaining tensor output {name:?}")))?;
            Ok(OrtValue { inner })
        })
    }
}

/// Take an immutable successor once. The pin can outlive the group and invocation.
/// # Safety
/// Provide exclusive results, live name and separate writable output. Release with nxrt_release_state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_take_state(
    results: *mut NxrtResults,
    name: *const c_char,
    out: *mut *mut NxrtState,
) -> *mut OrtStatus {
    // SAFETY: exclusive results and borrowed string by contract.
    unsafe {
        create(out, || {
            let results = results.as_mut().ok_or_else(|| invalid("missing results"))?;
            let name = text(name)?;
            results
                .states
                .remove(name)
                .map(NxrtState)
                .ok_or_else(|| invalid(format!("no remaining state output {name:?}")))
        })
    }
}

/// Release all untaken outputs. Null is a no-op.
/// # Safety
/// Pass an exclusively owned live group or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_results(p: *mut NxrtResults) {
    // SAFETY: caller transfers sole ownership.
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) })
    }
}
/// # Safety
/// Pass an exclusively owned live state or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_state(p: *mut NxrtState) {
    // SAFETY: caller transfers sole ownership.
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) })
    }
}
/// # Safety
/// Pass an exclusively owned live owner or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_state_owner(p: *mut NxrtStateOwner) {
    // SAFETY: caller transfers sole ownership.
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) })
    }
}
/// # Safety
/// Pass an exclusively owned live invocation or null on its owner thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_invocation(p: *mut NxrtInvocation) {
    // SAFETY: caller transfers sole ownership.
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) })
    }
}

// Swift ARC can release a pin on a different worker from its creator.
// Invocation and result handles remain confined to their owner thread.
const _: () = {
    fn immutable<T: Send + Sync>() {}
    let _ = immutable::<NxrtState>;
    let _ = immutable::<NxrtStateOwner>;
};
