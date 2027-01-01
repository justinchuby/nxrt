use super::*;

// The factory can fail before the shared EP helper stores the host API.
pub(super) unsafe fn factory_error(
    api_base: *const ort::OrtApiBase,
    error: &str,
) -> *mut ort::OrtStatus {
    // SAFETY: a non-null pointer to the API base and its returned table are
    // owned by the calling ORT host for the lifetime of the plugin.
    let create_status = unsafe {
        api_base
            .as_ref()
            .and_then(|base| base.GetApi)
            .and_then(|get| get(ort::ORT_API_VERSION).as_ref())
            .and_then(|api| api.CreateStatus)
    };
    let Some(create_status) = create_status else {
        return std::ptr::null_mut();
    };
    let message = std::ffi::CString::new(error.replace('\0', "")).expect("removed embedded NUL");
    // SAFETY: ORT copies the NUL-terminated diagnostic during the call.
    unsafe { create_status(ort::ORT_FAIL, message.as_ptr()) }
}

#[cfg(feature = "bundle-runtime")]
pub(super) fn bundled_backend(
    dir: Option<&Path>,
    expected: Option<&[u8]>,
) -> std::result::Result<PathBuf, String> {
    // iOS signs each dynamic library as a separate application framework.
    #[cfg(target_os = "ios")]
    if expected == Some(b"metal") {
        return Ok(PathBuf::from(
            "@executable_path/Frameworks/NXRTMetal.framework/NXRTMetal",
        ));
    }
    // Native libraries mapped directly from an APK have no filesystem
    // sibling to canonicalize. Retain sibling lookup for extracted plugins.
    #[cfg(target_os = "android")]
    if dir.is_none() && expected == Some(b"opengl_es") {
        return Ok(PathBuf::from("libnxrt_drift_opengl_es.so"));
    }
    let dir = dir.ok_or_else(|| {
        format!("Cannot locate the Drift plugin. Register its absolute path or set {BACKEND_PATH}")
    })?;
    // Registration names are supplied by the host. Only fixed filenames may
    // reach the loader, even for malformed or non-UTF-8 registrations.
    let candidates = ["metal", "opencl", "opengl_es", "webgpu"];
    let mut paths = candidates
        .iter()
        .filter(|name| expected.is_none_or(|id| id == name.as_bytes()))
        .map(|name| dir.join(libloading::library_filename(format!("nxrt_drift_{name}"))))
        .filter(|path| path.is_file());
    match (paths.next(), paths.next()) {
        (Some(path), None) => Ok(path),
        (Some(_), Some(_)) => Err(format!(
            "Multiple Drift backends in {}. Register ml_drift:<backend> or set {BACKEND_PATH}",
            dir.display()
        )),
        _ => Err(format!(
            "Missing Drift backend {} beside the plugin in {}. Install the matching runtime or set {BACKEND_PATH}",
            expected.map(String::from_utf8_lossy).unwrap_or_default(),
            dir.display()
        )),
    }
}

pub(super) fn selected_backend(
    registration: Option<&CStr>,
) -> std::result::Result<(PathBuf, Backend), String> {
    let expected = registration.and_then(|name| name.to_bytes().strip_prefix(b"ml_drift:"));
    let path = match std::env::var_os(BACKEND_PATH) {
        Some(path) => PathBuf::from(path),
        #[cfg(feature = "bundle-runtime")]
        None => bundled_backend(nxrt_ep_plugin::pin::plugin_directory().as_deref(), expected)?,
        #[cfg(not(feature = "bundle-runtime"))]
        None => return Err(format!("Set {BACKEND_PATH} or rebuild with bundle-runtime")),
    };
    let backend = matching_backend(&path, expected).map_err(|error| error.to_string())?;
    Ok((path, backend))
}

pub(super) fn matching_backend(path: &Path, expected: Option<&[u8]>) -> Result<Backend> {
    let backend = Backend::load(path)?;
    if let Some(expected) = expected
        && expected != backend.name.as_bytes()
    {
        return Err(EpError::EpLoadFailed {
            path: path.to_path_buf(),
            reason: format!(
                "Requested ML Drift backend '{}' but {} provides '{}'; select the matching library",
                String::from_utf8_lossy(expected),
                path.display(),
                backend.name,
            ),
        });
    }
    Ok(backend)
}

/// Explicit in-process provider for Rust callers, including typed state programs.
/// As in the plugin factory, the port device denotes Host memory. The named
/// ML Drift backend owns graph compilation and synchronous accelerator execution.
///
/// # Safety
/// `path` must identify a trusted native library implementing the ML Drift v5
/// ABI, including synchronous completion on failure and serialized handle use.
pub unsafe fn open_provider(
    path: &Path,
    expected_backend: &str,
) -> Result<Box<dyn ExecutionProvider>> {
    let backend = matching_backend(path, Some(expected_backend.as_bytes()))?;
    Ok(Box::new(DriftProvider::with_native_compiler(backend)?))
}

#[cfg(feature = "fusion-ablation")]
/// Open a private test provider with the same policy for graph compilation and passes.
/// # Safety
/// The same trusted runtime and completion requirements as [`open_provider`] apply.
pub unsafe fn open_provider_with_ablation(
    path: &Path,
    expected_backend: &str,
    policy: nxrt_optimizer::ablation::Ablation,
) -> Result<Box<dyn ExecutionProvider>> {
    let mut backend = matching_backend(path, Some(expected_backend.as_bytes()))?;
    backend.primitive_api.ablation = policy.with_registry(crate::fusion::Rules::RULES);
    Ok(Box::new(DriftProvider::with_native_compiler(backend)?))
}

/// # Safety
/// The caller provides a live protobuf buffer of `length` bytes for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_plugin_retain_model_function(
    function: *const u8,
    length: usize,
    opset: u64,
) -> u8 {
    if opset != 1 || function.is_null() || length == 0 || length > 16 * 1024 {
        return 0;
    }
    // SAFETY: the configured host guarantees a live readable protobuf buffer.
    let declaration = unsafe { std::slice::from_raw_parts(function, length) };
    nxrt_ir::onnax::classify_verified_serialized_function(declaration)
}

/// Unified versioned nxrt extension discovery table layered on top of ORT's EP ABI.
///
/// # Safety
/// `out` must point to a writable [`nxrt_ep_api::abi::extensions::NxrtEpExtensionsV1`]
/// whose leading `(struct_size, version)` header is initialized; when `error_buf`
/// is non-null, it must be writable for `error_capacity` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_query_extensions_v1(
    out: *mut nxrt_ep_api::abi::extensions::NxrtEpExtensionsV1,
    error_buf: *mut c_char,
    error_capacity: usize,
) -> i32 {
    use nxrt_ep_api::abi::extensions::{
        CAP_RETAIN_MODEL_FUNCTION_V1, CAP_SHARED_TENSOR_ALLOCATOR_V1, NxrtEpExtensionsV1,
        respond_extensions_v1,
    };
    let table = NxrtEpExtensionsV1 {
        capabilities: CAP_RETAIN_MODEL_FUNCTION_V1 | CAP_SHARED_TENSOR_ALLOCATOR_V1,
        retain_model_function: Some(nxrt_plugin_retain_model_function),
        get_shared_tensor_allocator: Some(shared_tensor::nxrt_get_shared_tensor_allocator),
        ..NxrtEpExtensionsV1::default()
    };
    #[cfg(feature = "fusion-ablation")]
    let table = NxrtEpExtensionsV1 {
        capabilities: table.capabilities | nxrt_ep_api::abi::extensions::CAP_FUSION_DIAGNOSTICS_V1,
        fusion_diagnostics: Some(fusion::query),
        ..table
    };
    // SAFETY: forwarded directly from caller contract.
    unsafe { respond_extensions_v1(out, error_buf, error_capacity, table) }
}

const _: nxrt_ep_api::abi::extensions::QueryEpExtensionsV1 = nxrt_ep_query_extensions_v1;

/// # Safety
/// All arguments must satisfy the ORT plugin C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CreateEpFactories(
    registration: *const c_char,
    api_base: *const ort::OrtApiBase,
    _logger: *const ort::OrtLogger,
    factories: *mut *mut ort::OrtEpFactory,
    capacity: usize,
    count: *mut usize,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(|| {
        // SAFETY: count and api_base are supplied by the ABI caller.
        if !count.is_null() {
            unsafe { *count = 0 };
        }
        // SAFETY: the ABI caller supplies a null registration or a live C string.
        let registration = unsafe { registration.as_ref().map(|_| CStr::from_ptr(registration)) };
        let provider = selected_backend(registration).and_then(|(_, backend)| {
            DriftProvider::with_native_compiler(backend).map_err(|error| error.to_string())
        });
        match provider {
            // Diagnostic sessions need independent policy and counters. Keep
            // the backend library and host allocator alive across instances.
            #[cfg(feature = "fusion-ablation")]
            Ok(provider) => unsafe {
                nxrt_ep_plugin::factory::create_ep_factories_with_device_support(
                    api_base,
                    factories,
                    capacity,
                    count,
                    move || {
                        Box::new(DriftProvider {
                            backend: Arc::clone(&provider.backend),
                            graph_compiler: provider.graph_compiler.clone(),
                            host_backing: Arc::clone(&provider.host_backing),
                            row_host: Arc::clone(&provider.row_host),
                            diagnostic: None,
                        })
                    },
                    Vec::new(),
                    nxrt_ep_plugin::device::DeviceSupport::cpu_only(),
                )
            },
            #[cfg(not(feature = "fusion-ablation"))]
            Ok(provider) => unsafe {
                nxrt_ep_plugin::factory::create_ep_factories_for_shared_ep(
                    api_base,
                    factories,
                    capacity,
                    count,
                    "ml_drift",
                    Arc::new(std::sync::Mutex::new(Box::new(provider))),
                    Vec::new(),
                    nxrt_ep_plugin::device::DeviceSupport::cpu_only(),
                    std::ptr::null_mut(),
                )
            },
            // SAFETY: api_base belongs to the ABI caller.
            Err(error) => unsafe { factory_error(api_base, &error) },
        }
    });
    // SAFETY: api_base belongs to the ABI caller.
    result.unwrap_or_else(|_| unsafe { factory_error(api_base, "ML Drift factory panicked") })
}

/// # Safety
/// The factory must be a live pointer returned by CreateEpFactories.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReleaseEpFactory(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus {
    std::panic::catch_unwind(|| unsafe { nxrt_ep_plugin::factory::release_ep_factory(factory) })
        .unwrap_or_else(|_| {
            nxrt_ep_plugin::panic_to_fail_status("ML Drift factory release panicked")
        })
}
