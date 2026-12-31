use std::ffi::{CStr, CString, c_char};
use std::ptr;
use std::sync::{Arc, Mutex};

use crate::AmdGpuExecutionProvider;
use nxrt_ep_api::ExecutionProvider;
use nxrt_ep_api::abi::extensions::{
    CAP_CREATE_CONFIGURED_FACTORY_V1, CAP_INDEPENDENT_COMPUTE_INFOS_V1,
    CAP_ORDERED_DEVICE_COMPUTE_V1, CAP_PROBE_DEVICE_MEMORY_V1,
    CAP_RETAIN_CONFIGURED_MODEL_FUNCTION_V1, CAP_RETAIN_MODEL_FUNCTION_V1, DeviceMemoryInfo,
    NxrtEpExtensionsV1, respond_extensions_v1, write_c_error,
};
use nxrt_ep_api::abi::{ForeignDeviceGovernor, GovernedDeviceV1};
use nxrt_ep_plugin::device::DeviceSupport;
use nxrt_ep_plugin::factory::{self, ExportedFactory};
use nxrt_ep_plugin::nxrt_api as ort;

// The shared outbound adapter caches the host API for the life of the image.
static BOUND_HOST: Mutex<Option<usize>> = Mutex::new(None);
const AMDGPU_PROVIDER_NAME: &str = "amdgpu_ep";
const AMDGPU_ORDINAL_OPTION: &str = "amdgpu.device_ordinal";
const MASKED_FLASH_GRAPH: &[u8] = b"amdgpu.masked_flash_graph";

fn library_directory() -> nxrt_ep_api::Result<std::path::PathBuf> {
    #[cfg(feature = "bundle-runtime")]
    {
        nxrt_ep_plugin::pin::plugin_directory()
            .map(|dir| dir.join("rocm/lib"))
            .ok_or_else(|| {
                nxrt_ep_api::EpError::KernelFailed(
                    "register the absolute AMD GPU plugin path with its rocm/lib runtime".into(),
                )
            })
    }
    #[cfg(not(feature = "bundle-runtime"))]
    Ok("/opt/rocm/lib".into())
}

unsafe fn query_api(api_base: *const ort::OrtApiBase, version: u32) -> *const ort::OrtApi {
    if api_base.is_null() {
        return ptr::null();
    }
    // SAFETY: Host factory callbacks receive a valid OrtApiBase.
    unsafe { (*api_base).GetApi }.map_or(ptr::null(), |get| unsafe { get(version) })
}

unsafe fn status(api_base: *const ort::OrtApiBase, text: &str) -> *mut ort::OrtStatus {
    // SAFETY: Use the calling host's API (including for version mismatch errors).
    let api = unsafe { query_api(api_base, 1) };
    let Some(create) = (!api.is_null())
        .then(|| unsafe { (*api).CreateStatus })
        .flatten()
    else {
        return ptr::null_mut();
    };
    let message = CString::new(text.replace('\0', "\\0")).unwrap_or_default();
    unsafe { create(ort::ORT_FAIL, message.as_ptr()) }
}

unsafe fn create_factory(
    api_base: *const ort::OrtApiBase,
    out: *mut *mut ort::OrtEpFactory,
    ordinal: u32,
    masked_flash_graph: Option<bool>,
    governor: Option<ForeignDeviceGovernor>,
) -> *mut ort::OrtStatus {
    let api = unsafe { query_api(api_base, ort::ORT_API_VERSION) };
    if api.is_null() {
        return unsafe {
            status(
                api_base,
                &format!(
                    "AMD GPU plugin requires ORT plugin ABI version {}; update the host runtime",
                    ort::ORT_API_VERSION
                ),
            )
        };
    }
    let mut bound = BOUND_HOST
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if bound.is_some_and(|host| host != api.addr()) {
        return unsafe {
            status(
                api_base,
                "AMD GPU plugin is bound to another OrtApi host; load it in a separate process",
            )
        };
    }
    let library_dir = match library_directory() {
        Ok(path) => path,
        Err(error) => return unsafe { status(api_base, &error.to_string()) },
    };
    let provider = match AmdGpuExecutionProvider::load(&library_dir, ordinal) {
        Ok(provider) => provider,
        Err(error) => return unsafe { status(api_base, &error.to_string()) },
    };
    let provider = if let Some(aggregate) = masked_flash_graph {
        // SAFETY: Only the explicitly selected Native configured Device
        // factory may request this profile; its host owns the bindings and
        // quarantines them on unconfirmed completion.
        unsafe { provider.with_masked_flash_graph(aggregate) }
    } else {
        provider
    };
    let is_governed = governor.is_some();
    let provider = if let Some(governor) = governor {
        match provider.with_governed_memory(governor) {
            Ok(provider) => provider,
            Err(error) => return unsafe { status(api_base, &error.to_string()) },
        }
    } else {
        provider
    };
    let stream = provider.native_stream_handle();
    let support = DeviceSupport::gpu("Rocm", provider.memory_vendor_id());
    let provider = Arc::new(Mutex::new(
        Box::new(provider) as Box<dyn ExecutionProvider + Send>
    ));
    let mut count = 0;
    // SAFETY: The factory retains the provider and therefore the exact HIP stream.
    let result = unsafe {
        factory::create_ep_factories_for_shared_ep(
            api_base,
            out,
            1,
            &mut count,
            AMDGPU_PROVIDER_NAME,
            provider,
            // Compile-only EP: GetCapability applies the core's exact
            // opset/dtype/layout contract, with no ORT kernel registry.
            Vec::new(),
            support,
            stream,
        )
    };
    if result.is_null() && count == 1 {
        // SAFETY: The shared adapter returned this exact ExportedFactory in slot zero.
        unsafe {
            let factory = &mut *(*out).cast::<ExportedFactory>();
            factory.bound_hardware_vendor = Some(c"AMD");
            if is_governed {
                factory.device_initializer_ownership =
                    factory::DeviceInitializerOwnership::Governed;
            } else {
                factory.device_initializer_ownership =
                    factory::DeviceInitializerOwnership::Provider;
                factory.device_initializer_rewrites = true;
                #[cfg(feature = "fusion-ablation")]
                {
                    factory.device_diagnostics = Some(&crate::fusion::DIAGNOSTICS);
                }
            }
        }
        *bound = Some(api.addr());
    }
    result
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn CreateEpFactories(
    _name: *const c_char,
    api_base: *const ort::OrtApiBase,
    _logger: *const ort::OrtLogger,
    out: *mut *mut ort::OrtEpFactory,
    max_factories: usize,
    count: *mut usize,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(|| unsafe {
        if !count.is_null() {
            *count = 0;
        }
        if count.is_null() || out.is_null() || max_factories == 0 {
            return status(
                api_base,
                "AMD GPU CreateEpFactories requires one writable factory slot and a count",
            );
        }
        *out = ptr::null_mut();
        let result = create_factory(api_base, out, 0, None, None);
        if result.is_null() && !(*out).is_null() {
            *count = 1;
        }
        result
    });
    result.unwrap_or_else(|_| unsafe {
        status(
            api_base,
            "AMD GPU factory creation panicked; no factory registered",
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReleaseEpFactory(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus {
    std::panic::catch_unwind(|| unsafe { factory::release_ep_factory(factory) }).unwrap_or_else(
        |_| nxrt_ep_plugin::status::fail_status("AMD GPU factory teardown panicked"),
    )
}

unsafe extern "C" fn create_configured(
    governed: *const GovernedDeviceV1,
    _name: *const c_char,
    api_base: *const ort::OrtApiBase,
    keys: *const *const c_char,
    values: *const *const c_char,
    count: usize,
    out: *mut *mut ort::OrtEpFactory,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(|| unsafe {
        if out.is_null() {
            return status(
                api_base,
                "AMD GPU configured factory requires a writable output slot",
            );
        }
        *out = ptr::null_mut();
        match parse_factory_options(keys, values, count) {
            Ok((ordinal, masked_flash_graph)) => {
                let governor = if governed.is_null() {
                    None
                } else {
                    let Some(governor) = ForeignDeviceGovernor::retain(governed) else {
                        return status(
                            api_base,
                            "AMD GPU governed factory needs a live host memory governor",
                        );
                    };
                    if masked_flash_graph.is_some()
                        || ordinal.is_some_and(|ordinal| ordinal != governor.ordinal())
                    {
                        return status(
                            api_base,
                            "AMD GPU governed factory requires the host-authorized ordinal and cannot select masked Flash recording; remove the conflicting factory options",
                        );
                    }
                    Some(governor)
                };
                let ordinal = ordinal
                    .or_else(|| governor.as_ref().map(ForeignDeviceGovernor::ordinal))
                    .unwrap_or(0);
                create_factory(api_base, out, ordinal, masked_flash_graph, governor)
            }
            Err(reason) => status(api_base, reason),
        }
    });
    result.unwrap_or_else(|_| unsafe {
        status(
            api_base,
            "AMD GPU configured factory creation panicked; no factory registered",
        )
    })
}

/// # Safety
/// Nonnull arrays must have `count` live pointers to NUL-terminated strings.
unsafe fn parse_factory_options(
    keys: *const *const c_char,
    values: *const *const c_char,
    count: usize,
) -> Result<(Option<u32>, Option<bool>), &'static str> {
    let mut ordinal = None;
    let mut masked_flash_graph = None;
    if count > 2 || (count != 0 && (keys.is_null() || values.is_null())) {
        return Err(
            "AMD GPU configured factory accepts amdgpu.device_ordinal and amdgpu.masked_flash_graph=1 or aggregate",
        );
    }
    for i in 0..count {
        // SAFETY: the configured-call ABI owns and borrows these arrays.
        let (key, value) = unsafe { (*keys.add(i), *values.add(i)) };
        if key.is_null() || value.is_null() {
            return Err("AMD GPU configured factory needs a nonnull option name and value");
        }
        // SAFETY: each nonnull caller string is live and terminated during this call.
        let (key, value) = unsafe { (CStr::from_ptr(key), CStr::from_ptr(value)) };
        match key.to_bytes() {
            key if key == AMDGPU_ORDINAL_OPTION.as_bytes() && ordinal.is_none() => {
                ordinal = Some(
                    value
                        .to_str()
                        .ok()
                        .and_then(|s| s.parse::<u32>().ok())
                        .ok_or(
                            "amdgpu.device_ordinal must be a nonnegative visible HIP GPU ordinal",
                        )?,
                );
            }
            MASKED_FLASH_GRAPH if masked_flash_graph.is_none() => {
                masked_flash_graph = Some(match value.to_bytes() {
                    b"1" => false,
                    b"aggregate" => true,
                    _ => {
                        return Err(
                            "amdgpu.masked_flash_graph requires 1 for region graphs or aggregate for a shared-mask partition",
                        );
                    }
                });
            }
            _ => {
                return Err(
                    "AMD GPU configured factory accepts amdgpu.device_ordinal and amdgpu.masked_flash_graph (1 or aggregate) once each",
                );
            }
        }
    }
    Ok((ordinal, masked_flash_graph))
}

unsafe extern "C" fn retain_model_function(function: *const u8, len: usize, opset: u64) -> u8 {
    if function.is_null() || len == 0 || len > 16 * 1024 {
        return 0;
    }
    std::panic::catch_unwind(|| {
        // SAFETY: Host supplies exactly `len` readable bytes for this call.
        let bytes = unsafe { std::slice::from_raw_parts(function, len) };
        crate::classify_packed_function(bytes, opset)
    })
    .unwrap_or(0)
}

unsafe extern "C" fn retain_configured_model_function(
    function: *const u8,
    len: usize,
    opset: u64,
    keys: *const *const c_char,
    values: *const *const c_char,
    count: usize,
) -> u8 {
    if function.is_null() || len == 0 || len > 16 * 1024 {
        return 0;
    }
    std::panic::catch_unwind(|| {
        // SAFETY: borrow only the canonical pre-factory pairs and function bytes.
        let Ok((_, masked_flash_graph)) = (unsafe { parse_factory_options(keys, values, count) })
        else {
            return 0;
        };
        let bytes = unsafe { std::slice::from_raw_parts(function, len) };
        crate::classify_packed_function_for_factory(bytes, opset, masked_flash_graph == Some(true))
    })
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_query_extensions_v1(
    out: *mut NxrtEpExtensionsV1,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    let table = NxrtEpExtensionsV1 {
        capabilities: CAP_CREATE_CONFIGURED_FACTORY_V1
            | CAP_INDEPENDENT_COMPUTE_INFOS_V1
            | CAP_ORDERED_DEVICE_COMPUTE_V1
            | CAP_PROBE_DEVICE_MEMORY_V1
            | CAP_RETAIN_MODEL_FUNCTION_V1
            | CAP_RETAIN_CONFIGURED_MODEL_FUNCTION_V1,
        create_configured_factory: Some(create_configured),
        retain_model_function: Some(retain_model_function),
        retain_configured_model_function: Some(retain_configured_model_function),
        independent_compute_infos: Some(independent_compute_infos),
        ordered_device_compute: Some(nxrt_ep_plugin::compute::ordered_device_compute),
        probe_device_memory: Some(probe_device_memory),
        ..NxrtEpExtensionsV1::default()
    };
    #[cfg(feature = "fusion-ablation")]
    let table = NxrtEpExtensionsV1 {
        capabilities: table.capabilities | nxrt_ep_api::abi::extensions::CAP_FUSION_DIAGNOSTICS_V1,
        fusion_diagnostics: Some(crate::fusion::query),
        ..table
    };
    // SAFETY: Caller supplies the versioned extension table header and error buffer.
    unsafe { respond_extensions_v1(out, error, capacity, table) }
}

extern "C" fn independent_compute_infos() -> u8 {
    // The Native adapter allocates and releases each Compile batch separately.
    1
}

unsafe extern "C" fn probe_device_memory(
    ordinal: u32,
    out: *mut DeviceMemoryInfo,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    if out.is_null() || !out.is_aligned() {
        unsafe { write_c_error(error, capacity, "pass an aligned DeviceMemoryInfo output") };
        return -1;
    }
    match std::panic::catch_unwind(|| {
        crate::hip::probe_device_memory(&library_directory()?.join("libamdhip64.so"), ordinal)
    }) {
        Ok(Ok(info)) => {
            // SAFETY: The host provides an aligned writable output for this call.
            unsafe { out.write(info) };
            0
        }
        Ok(Err(reason)) => {
            unsafe { write_c_error(error, capacity, &reason.to_string()) };
            -1
        }
        Err(_) => {
            unsafe {
                write_c_error(
                    error,
                    capacity,
                    "AMD GPU memory probe panicked; check the ROCm runtime installation",
                )
            };
            -1
        }
    }
}
