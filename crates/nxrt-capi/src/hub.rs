//! Optional transport-free bindings. Keep artifact admission and storage in nxrt-hub.
use super::{FfiResult, OrtErrorCode, OrtStatus, guard};
use nxrt_hub::{Artifact, HubLimits};
use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::ptr;

type Failure = (OrtErrorCode, String);

fn invalid(error: impl std::fmt::Display) -> Failure {
    (OrtErrorCode::InvalidArgument, format!("{error:#}"))
}

// SAFETY: caller supplies a live UTF-8 C string for the duration of the operation.
unsafe fn string<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, Failure> {
    if ptr.is_null() {
        return Err(invalid(format!("Hub {name} must not be null")));
    }
    // SAFETY: the exported function requires a NUL-terminated buffer.
    let value = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| invalid(format!("expected UTF-8 for Hub {name}: {e}")))?;
    if value.is_empty() {
        return Err(invalid(format!("provide a nonempty Hub {name}")));
    }
    Ok(value)
}

fn output(
    out: Option<&mut *mut c_char>,
    operation: impl FnOnce() -> Result<Vec<u8>, Failure>,
) -> FfiResult {
    let slot = out.ok_or_else(|| invalid("provide a writable Hub output pointer"))?;
    *slot = ptr::null_mut();
    *slot = CString::new(operation()?).map_err(invalid)?.into_raw();
    Ok(())
}

/// Construct a metadata URL without credentials.
///
/// # Safety
/// Inputs must be live C strings. The output must be a separate writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_metadata_url(
    repository: *const c_char,
    revision: *const c_char,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: borrowed strings and writable output are guaranteed by the caller.
    guard(|| unsafe {
        output(out.as_mut(), || {
            nxrt_hub::metadata_url(
                string(repository, "repository")?,
                string(revision, "revision")?,
            )
            .map(String::into_bytes)
            .map_err(invalid)
        })
    })
}

/// Resolve a bounded repository listing into an immutable descriptor.
///
/// # Safety
/// Inputs must be live C strings and a readable byte buffer of length `length`.
/// The output must be a separate writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_resolve(
    repository: *const c_char,
    revision: *const c_char,
    filename: *const c_char,
    listing: *const u8,
    length: usize,
    max_bytes: u64,
    max_files: usize,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: strings, buffer length and disjoint output are guaranteed by the caller.
    guard(|| unsafe {
        output(out.as_mut(), || {
            if listing.is_null() || length > nxrt_hub::INFO_BYTES {
                return Err(invalid(format!(
                    "provide a Hub listing of at most {} bytes",
                    nxrt_hub::INFO_BYTES
                )));
            }
            Artifact::resolve(
                string(repository, "repository")?,
                string(revision, "revision")?,
                string(filename, "filename")?,
                std::slice::from_raw_parts(listing, length),
                HubLimits {
                    bytes: max_bytes,
                    files: max_files,
                },
            )
            .and_then(|a| a.to_json())
            .map_err(invalid)
        })
    })
}

/// Inspect the disk budget for a fresh same-volume transfer and verified copy.
/// Pass a null available_bytes for an unknown budget. Returns UTF-8 JSON.
///
/// # Safety
/// Supply a live descriptor string, an optional readable u64 and a disjoint output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_inspect_install(
    descriptor: *const c_char,
    max_bytes: u64,
    available_bytes: *const u64,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: caller guarantees the lifetime and validity of all three pointers.
    guard(|| unsafe {
        output(out.as_mut(), || {
            Artifact::from_json(string(descriptor, "descriptor")?.as_bytes(), max_bytes)
                .and_then(|a| a.inspect_install(available_bytes.as_ref().copied()))
                .and_then(|r| r.to_json())
                .map_err(invalid)
        })
    })
}

/// Construct a download URL from a restored descriptor.
///
/// # Safety
/// The descriptor must be a live C string and out a separate writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_file_url(
    descriptor: *const c_char,
    max_bytes: u64,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: borrowed descriptor and writable output are guaranteed by the caller.
    guard(|| unsafe {
        output(out.as_mut(), || {
            let a = Artifact::from_json(string(descriptor, "descriptor")?.as_bytes(), max_bytes)
                .map_err(invalid)?;
            Ok(a.url().into_bytes())
        })
    })
}

/// Return the store basename for existence checks and removal. This does no I/O.
///
/// # Safety
/// The descriptor must be a live C string and out a separate writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_basename(
    descriptor: *const c_char,
    max_bytes: u64,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: borrowed descriptor and writable output are guaranteed by the caller.
    guard(|| unsafe {
        output(out.as_mut(), || {
            let a = Artifact::from_json(string(descriptor, "descriptor")?.as_bytes(), max_bytes)
                .map_err(invalid)?;
            Ok(a.path(Path::new("")).into_os_string().into_encoded_bytes())
        })
    })
}

fn local(
    descriptor: &str,
    max_bytes: u64,
    directory: &str,
    transfer: Option<&str>,
) -> Result<Vec<u8>, Failure> {
    let a = Artifact::from_json(descriptor.as_bytes(), max_bytes).map_err(invalid)?;
    let root = Path::new(directory);
    let path = if let Some(file) = transfer {
        let source = std::fs::File::open(file).map_err(|e| {
            (
                OrtErrorCode::NoSuchFile,
                format!("open Hub transfer {file:?}: {e}"),
            )
        })?;
        a.install(root, source)
    } else {
        a.open(root)
    }
    .map_err(|e| {
        (
            OrtErrorCode::Fail,
            format!("Hub store {directory:?}: {e:#}"),
        )
    })?;
    Ok(path
        .to_str()
        .ok_or_else(|| invalid("expected a UTF-8 Hub store path"))?
        .as_bytes()
        .to_vec())
}

/// Verify and publish a staged file.
///
/// # Safety
/// Inputs must be live C strings. The output must be a separate writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_install(
    descriptor: *const c_char,
    max_bytes: u64,
    directory: *const c_char,
    transfer: *const c_char,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: borrowed strings and writable output are guaranteed by the caller.
    guard(|| unsafe {
        output(out.as_mut(), || {
            local(
                string(descriptor, "descriptor")?,
                max_bytes,
                string(directory, "directory")?,
                Some(string(transfer, "transfer")?),
            )
        })
    })
}

/// Revalidate a local artifact without any network request.
///
/// # Safety
/// Inputs must be live C strings. The output must be a separate writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_open(
    descriptor: *const c_char,
    max_bytes: u64,
    directory: *const c_char,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: borrowed strings and writable output are guaranteed by the caller.
    guard(|| unsafe {
        output(out.as_mut(), || {
            local(
                string(descriptor, "descriptor")?,
                max_bytes,
                string(directory, "directory")?,
                None,
            )
        })
    })
}

/// Free an owned Hub result string.
///
/// # Safety
/// The pointer must be null or an unmodified string returned by this API, released exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_release_string(value: *mut c_char) {
    if !value.is_null() {
        // SAFETY: this consumes the output pointer from CString::into_raw exactly once.
        drop(unsafe { CString::from_raw(value) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_and_release() {
        let listing = br#"{"id":"org/test","sha":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","siblings":[{"rfilename":"test.onnx","size":3,"lfs":{"size":3,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}]}"#;
        let mut descriptor = ptr::null_mut();
        // SAFETY: each pointer refers to a live input or a separate output slot.
        unsafe {
            let status = nxrt_hub_resolve(
                c"org/test".as_ptr(),
                c"main".as_ptr(),
                c"test.onnx".as_ptr(),
                listing.as_ptr(),
                listing.len(),
                3,
                1,
                &mut descriptor,
            );
            assert!(status.is_null());
            assert!(!descriptor.is_null());
            let mut name = ptr::null_mut();
            assert!(nxrt_hub_basename(descriptor, 3, &mut name).is_null());
            assert!(CStr::from_ptr(name).to_bytes().ends_with(b".onnx"));
            nxrt_hub_release_string(name);
            nxrt_hub_release_string(descriptor);
            let status = nxrt_hub_file_url(ptr::null(), 3, &mut descriptor);
            assert!(!status.is_null());
            assert!(descriptor.is_null());
            crate::nxrt_release_status(status);
            nxrt_hub_release_string(descriptor);
        }
    }
}
