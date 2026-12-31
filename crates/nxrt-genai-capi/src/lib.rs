//! Owner-thread callback delivery for the mobile generation bindings.
//! The Workflow ABI owns decoder collection and foreign sampling.

mod stream;
pub use stream::*;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;

use nxrt_engine::{Engine, EngineConfig, GenerateOptions, GenerateRequest};

// ---------------------------------------------------------------------------
// Thread-local last-error
// ---------------------------------------------------------------------------

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(message: impl Into<String>) {
    let message = message.into();
    let cstring = CString::new(message).unwrap_or_else(|_| {
        CString::new("nxrt-genai-capi: error message contained an interior NUL").unwrap()
    });
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(cstring));
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
}

/// Borrow the most recent error message for the calling thread as a
/// NUL-terminated C string, or `NULL` if the last call on this thread succeeded.
///
/// The pointer is owned by the library and valid until the next fallible call on
/// the same thread. Do **not** free it.
///
/// # Safety
/// Trivially safe; returns a borrowed pointer or null.
#[unsafe(no_mangle)]
pub extern "C" fn oge_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(ptr::null(), |cstring| cstring.as_ptr())
    })
}

/// Run `body`, converting a panic into `on_panic` and recording an error.
fn guard<T>(context: &str, on_panic: T, body: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(value) => value,
        Err(_) => {
            set_last_error(format!(
                "{context}: panicked (recovered at the C ABI boundary)"
            ));
            on_panic
        }
    }
}

// ---------------------------------------------------------------------------
// Engine handle
// ---------------------------------------------------------------------------

/// Opaque handle to a loaded generation engine.
pub struct OgeEngine(Engine);

/// Load a model directory or managed .nxrtpackage default text workflow.
/// Returns null on failure (see
/// [`oge_last_error`]). Free with `oge_engine_free`.
///
/// # Safety
/// `model_dir` must be a valid NUL-terminated UTF-8 path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oge_engine_load(model_dir: *const c_char) -> *mut OgeEngine {
    clear_last_error();
    guard("oge_engine_load", ptr::null_mut(), || {
        if model_dir.is_null() {
            set_last_error("oge_engine_load: model_dir is null");
            return ptr::null_mut();
        }
        let dir = match unsafe { CStr::from_ptr(model_dir) }.to_str() {
            Ok(dir) => dir,
            Err(err) => {
                set_last_error(format!(
                    "oge_engine_load: model_dir is not valid UTF-8: {err}"
                ));
                return ptr::null_mut();
            }
        };
        match nxrt_engine::application::decoder::open_decoder(
            Path::new(dir),
            EngineConfig::default(),
        ) {
            Ok(engine) => Box::into_raw(Box::new(OgeEngine(engine))),
            Err(err) => {
                set_last_error(format!("oge_engine_load: {err:#}"));
                ptr::null_mut()
            }
        }
    })
}

/// Free an engine created by `oge_engine_load`. Null-tolerant.
///
/// # Safety
/// `engine` must be null or a pointer previously returned by `oge_engine_load`
/// and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oge_engine_free(engine: *mut OgeEngine) {
    if engine.is_null() {
        return;
    }
    guard("oge_engine_free", (), || {
        drop(unsafe { Box::from_raw(engine) });
    });
}

fn build_request(
    prompt: impl Into<nxrt_engine::GeneratePrompt>,
    max_new_tokens: usize,
) -> GenerateRequest {
    let mut request = GenerateRequest::new(prompt);
    if max_new_tokens > 0 {
        request.options = GenerateOptions {
            max_new_tokens,
            ..request.options
        };
    }
    request
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_error_roundtrips_and_release_accepts_null() {
        // SAFETY: both functions accept null and the error lives until the next call.
        unsafe {
            assert!(oge_engine_load(ptr::null()).is_null());
            let error = oge_last_error();
            assert!(!error.is_null());
            assert!(
                CStr::from_ptr(error)
                    .to_string_lossy()
                    .contains("model_dir")
            );
            oge_engine_free(ptr::null_mut());
        }
    }
}
