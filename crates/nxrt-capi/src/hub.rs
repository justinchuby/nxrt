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

/// Parse a public file page or download link into repository, revision and filename JSON.
/// No network access. Resolve the selection before installation.
///
/// # Safety
/// Input must be a live UTF-8 C string. Output must be a separate writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_parse_link(
    link: *const c_char,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: caller guarantees disjoint input and output for the duration of this call.
    guard(|| unsafe {
        output(out.as_mut(), || {
            nxrt_hub::FileLink::parse(string(link, "link")?)
                .and_then(|file| file.to_json())
                .map_err(invalid)
        })
    })
}

/// Build the public model search URL. Does not perform I/O.
///
/// # Safety
/// Query must be a live UTF-8 C string. Output must be a disjoint writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_search_url(
    query: *const c_char,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: caller guarantees the query and disjoint output slot.
    guard(|| unsafe {
        output(out.as_mut(), || {
            nxrt_hub::search_url(string(query, "query")?)
                .map(String::into_bytes)
                .map_err(invalid)
        })
    })
}

unsafe fn response<'a>(data: *const u8, length: usize, limit: usize) -> Result<&'a [u8], Failure> {
    if data.is_null() || length > limit {
        return Err(invalid(format!(
            "provide a Hub response of at most {limit} bytes"
        )));
    }
    // SAFETY: caller guarantees the buffer is live through use. Size checked above.
    Ok(unsafe { std::slice::from_raw_parts(data, length) })
}

/// Parse up to 256 KiB of public search results into pinned model summaries as JSON.
///
/// # Safety
/// Data must be readable for length bytes. Output must be a disjoint writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_search_results(
    data: *const u8,
    length: usize,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: caller guarantees the input buffer and disjoint output slot.
    guard(|| unsafe {
        output(out.as_mut(), || {
            nxrt_hub::search_results(response(data, length, nxrt_hub::SEARCH_BYTES)?)
                .map_err(invalid)
        })
    })
}

/// Validate up to 8 MiB of metadata and list the commit and sized files as JSON.
/// A missing digest means the file cannot be automatically installed.
///
/// # Safety
/// Strings and listing of length bytes must be readable through return.
/// Output must be a disjoint writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_browse(
    repository: *const c_char,
    revision: *const c_char,
    listing: *const u8,
    length: usize,
    max_files: usize,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: caller guarantees the inputs and disjoint output slot.
    guard(|| unsafe {
        output(out.as_mut(), || {
            nxrt_hub::browse(
                string(repository, "repository")?,
                string(revision, "revision")?,
                response(listing, length, nxrt_hub::INFO_BYTES)?,
                max_files,
            )
            .map_err(invalid)
        })
    })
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

/// Resolve an exact path to JSON with a descriptor string and publisher notice.
/// Use only the descriptor string with artifact functions. The notice includes
/// cardUrl, licenses and a nullable restricted flag. No payload is transferred.
///
/// # Safety
/// Inputs must be live C strings and a readable byte buffer of length `length`.
/// The output must be a separate writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_review(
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
            Artifact::review(
                string(repository, "repository")?,
                string(revision, "revision")?,
                string(filename, "filename")?,
                response(listing, length, nxrt_hub::INFO_BYTES)?,
                HubLimits {
                    bytes: max_bytes,
                    files: max_files,
                },
            )
            .map_err(invalid)
        })
    })
}

/// Plan all ONNX external tensor files relative to an already installed graph.
/// Pass its pinned listing. The total byte limit includes the graph. Returns
/// JSON with entry and files descriptors. Download files only after consent.
///
/// # Safety
/// Provide live C strings, a readable listing of length bytes and a disjoint
/// writable output. Keep the private directory immutable through return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_plan_external(
    descriptor: *const c_char,
    directory: *const c_char,
    listing: *const u8,
    length: usize,
    max_bytes: u64,
    max_files: usize,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: caller guarantees disjoint inputs and output through return.
    guard(|| unsafe {
        output(out.as_mut(), || {
            let entry =
                Artifact::from_json(string(descriptor, "descriptor")?.as_bytes(), max_bytes)
                    .map_err(invalid)?;
            let listing = response(listing, length, nxrt_hub::INFO_BYTES)?;
            let path = entry
                .open(Path::new(string(directory, "directory")?))
                .map_err(invalid)?;
            let requirements = nxrt_loader::read_external_files(
                path,
                &super::declarations::limits(entry.bytes().try_into().unwrap_or(usize::MAX)),
            )
            .map_err(|error| (super::map_loader_error(&error), error.to_string()))?;
            entry
                .group(
                    listing,
                    &requirements,
                    HubLimits {
                        bytes: max_bytes,
                        files: max_files,
                    },
                )
                .and_then(|group| group.to_json())
                .map_err(invalid)
        })
    })
}

/// Atomically assemble verified files in a fresh private root (publish=1),
/// or verify and reopen an existing assembly offline (publish=0).
/// The saved plan must be trusted by the application. Returns the graph path.
///
/// # Safety
/// Provide live C strings and a disjoint writable output. Use an exclusive
/// private root for publication. Keep files immutable through session use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_group_path(
    plan: *const c_char,
    directory: *const c_char,
    max_bytes: u64,
    max_files: usize,
    publish: u8,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: caller guarantees disjoint strings and output through return.
    guard(|| unsafe {
        output(out.as_mut(), || {
            let group = nxrt_hub::ArtifactGroup::from_json(
                string(plan, "group")?.as_bytes(),
                HubLimits {
                    bytes: max_bytes,
                    files: max_files,
                },
            )
            .map_err(invalid)?;
            let root = Path::new(string(directory, "directory")?);
            let path = match publish {
                0 => group.open(root),
                1 => group.publish(root),
                _ => return Err(invalid("use publish=1 to assemble or 0 to reopen")),
            }
            .map_err(|error| (OrtErrorCode::Fail, format!("Hub assembly: {error:#}")))?;
            Ok(path.into_os_string().into_encoded_bytes())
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

/// Exclusive, serialized download. Release after success, cancellation or failure.
pub struct NxrtHubTransfer(Option<nxrt_hub::Transfer>);

fn transfer_error(error: impl std::fmt::Display) -> Failure {
    (OrtErrorCode::Fail, format!("Hub transfer: {error:#}"))
}

impl NxrtHubTransfer {
    fn live(handle: Option<&mut Self>) -> Result<&mut nxrt_hub::Transfer, Failure> {
        handle
            .and_then(|t| t.0.as_mut())
            .ok_or_else(|| invalid("begin a new Hub transfer first"))
    }
}

/// Lock a partial download in a private cache. Request identity encoding and
/// bytes starting at offset. At the pinned length, skip HTTP and finish directly.
///
/// # Safety
/// Supply live C strings, a writable handle slot and a disjoint writable offset.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_transfer_begin(
    descriptor: *const c_char,
    max_bytes: u64,
    cache: *const c_char,
    out: *mut *mut NxrtHubTransfer,
    offset: *mut u64,
) -> *mut OrtStatus {
    // SAFETY: the caller guarantees readable strings and separate output slots.
    guard(|| unsafe {
        let out = out
            .as_mut()
            .ok_or_else(|| invalid("provide a Hub transfer output slot"))?;
        *out = ptr::null_mut();
        let offset = offset
            .as_mut()
            .ok_or_else(|| invalid("provide a Hub offset slot"))?;
        let artifact = Artifact::from_json(string(descriptor, "descriptor")?.as_bytes(), max_bytes)
            .map_err(invalid)?;
        let transfer = nxrt_hub::Transfer::begin(artifact, Path::new(string(cache, "cache")?))
            .map_err(transfer_error)?;
        *offset = transfer.offset();
        *out = Box::into_raw(Box::new(NxrtHubTransfer(Some(transfer))));
        Ok(())
    })
}

/// Validate the final HTTP status and Content-Range before writing any bytes.
/// A complete 200 response restarts the download at zero.
///
/// # Safety
/// Provide exclusive access to a live handle and a null or live C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_transfer_accept(
    transfer: *mut NxrtHubTransfer,
    status: u32,
    content_range: *const c_char,
) -> *mut OrtStatus {
    // SAFETY: the caller guarantees the exclusive handle and borrowed header.
    guard(|| unsafe {
        let range = if content_range.is_null() {
            None
        } else {
            Some(string(content_range, "Content-Range")?)
        };
        NxrtHubTransfer::live(transfer.as_mut())?
            .accept(status, range)
            .map_err(transfer_error)
    })
}

/// Append a nonempty response chunk. The input is borrowed until return.
///
/// # Safety
/// Provide exclusive access to a live handle and length readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_transfer_write(
    transfer: *mut NxrtHubTransfer,
    data: *const u8,
    length: usize,
) -> *mut OrtStatus {
    // SAFETY: caller guarantees the handle and byte span remain live and disjoint.
    guard(|| unsafe {
        if data.is_null() || length == 0 || length > isize::MAX as usize {
            return Err(invalid("provide a nonempty Hub transfer chunk"));
        }
        NxrtHubTransfer::live(transfer.as_mut())?
            .append(std::slice::from_raw_parts(data, length))
            .map_err(transfer_error)
    })
}

/// Verify and publish the complete download. Release the handle even on error.
///
/// # Safety
/// Provide exclusive access to a live handle, a live C string and a disjoint writable slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_transfer_finish(
    transfer: *mut NxrtHubTransfer,
    directory: *const c_char,
    out: *mut *mut c_char,
) -> *mut OrtStatus {
    // SAFETY: caller guarantees exclusive access and a valid directory string.
    guard(|| unsafe {
        output(out.as_mut(), || {
            let root = Path::new(string(directory, "directory")?);
            let t = transfer
                .as_mut()
                .and_then(|t| t.0.take())
                .ok_or_else(|| invalid("begin a new Hub transfer first"))?;
            let path = t.finish(root).map_err(transfer_error)?;
            Ok(path.into_os_string().into_encoded_bytes())
        })
    })
}

/// Pause an unfinished download or release a finished one.
///
/// # Safety
/// Provide null or a live, exclusively owned handle exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_hub_transfer_release(transfer: *mut NxrtHubTransfer) {
    if !transfer.is_null() {
        // SAFETY: the caller transfers ownership of the unique handle.
        drop(unsafe { Box::from_raw(transfer) });
    }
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
    fn review_and_release() {
        let listing = br#"{"id":"org/test","sha":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","siblings":[{"rfilename":"test.onnx","size":3,"lfs":{"size":3,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}]}"#;
        let mut descriptor = ptr::null_mut();
        // SAFETY: each pointer refers to a live input or a separate output slot.
        unsafe {
            let status = nxrt_hub_review(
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
            let review = CStr::from_ptr(descriptor).to_str().unwrap();
            assert!(review.contains(r#""descriptor":"{"#));
            assert!(review.contains("https://huggingface.co/org/test/blob/"));
            assert!(review.contains(r#""restricted":null"#));
            nxrt_hub_release_string(descriptor);
            let status = nxrt_hub_file_url(ptr::null(), 3, &mut descriptor);
            assert!(!status.is_null());
            assert!(descriptor.is_null());
            crate::nxrt_release_status(status);
            nxrt_hub_release_string(descriptor);
        }
    }
}
