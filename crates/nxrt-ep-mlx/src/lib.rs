//! MLX EP for NXRT Native on Apple Silicon.
//! The registry translates each partition to MLX arrays for eager or compiled execution.
#![cfg(all(target_arch = "aarch64", target_os = "macos"))]

#[cfg(feature = "fusion-ablation")]
pub mod fusion;

#[cfg(test)]
#[path = "../tests/weight_cases/blocks.rs"]
mod blocks;
mod capability;
mod compiled;
#[cfg(feature = "completion-test-probe")]
mod completion_probe;
mod config;
mod device;
mod engine;
mod ep;
mod factory;
mod host_alias;
mod host_bytes;
mod input_wrap;
mod logging;
mod memory;
mod mlx;
mod ops;
mod ort_graph;
mod packed_schema;
mod partition;
mod plan_builder;
mod regional;
mod registry;
mod resources;
mod runtime;
mod semantic_state;
mod shadow;
mod shared_initializers;
mod sys;
mod trace;

use std::ffi::c_char;
use std::ptr;

use factory::MlxEpFactory;
use sys::ort;

/// Catch any panic at a C-ABI entry point so it can never unwind into ORT/MLX C++ (which is
/// undefined behavior) or abort the host process. On a caught panic this returns a non-null
/// `ORT_EP_FAIL` status, so the host can fail the call while preserving its placement policy. It ALSO logs the panic explicitly to
/// stderr (with the panic message), so an error is never silent even if the host app installed a
/// quiet/custom panic hook. `api` is the ORT API used to build the status; it must be non-null for
/// a status to be produced (all call sites derive it from a live factory/EP/session pointer).
pub(crate) unsafe fn guard_ffi_status(
    api: *const ort::OrtApi,
    what: &'static str,
    body: impl FnOnce() -> *mut ort::OrtStatus,
) -> *mut ort::OrtStatus {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(status) => status,
        Err(payload) => {
            let detail = panic_payload_message(&payload);
            // Never be silent on a caught panic — surface it on stderr regardless of the host's
            // panic hook, then hand ORT an error so it can recover on the CPU EP.
            log::error!(
                "caught a panic in {what}: {detail} — returning EP_FAIL; \
                 ORT will fall back to the CPU EP (host process protected)."
            );
            if api.is_null() {
                return ptr::null_mut();
            }
            let msg = std::ffi::CString::new(format!(
                "onnxruntime-mlx: recovered from a panic in {what}: {detail} (host protected); the operation failed"
            ))
            .unwrap_or_else(|_| {
                std::ffi::CString::new("onnxruntime-mlx: recovered from a panic").unwrap()
            });
            unsafe { ((*api).CreateStatus.unwrap())(ort::ORT_EP_FAIL, msg.as_ptr()) }
        }
    }
}

/// Best-effort human-readable message from a caught panic payload (the `Box<dyn Any>` from
/// `catch_unwind`). Rust panics carry either a `&'static str` or a `String`; anything else is rare.
pub(crate) fn panic_payload_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unrecoverable panic (non-string payload)".to_string()
    }
}

/// ORT resolves this symbol via `dlsym` when a session calls
/// `register_execution_provider_library`.
///
/// # Safety
/// Called by ORT with valid ABI pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CreateEpFactories(
    registration_name: *const c_char,
    ort_api_base: *const ort::OrtApiBase,
    _default_logger: *const ort::OrtLogger,
    factories: *mut *mut ort::OrtEpFactory,
    max_factories: usize,
    num_factories: *mut usize,
) -> *mut ort::OrtStatus {
    // Derive a status-capable API up front (outside the guard) so a caught panic can still be
    // reported: prefer the requested version, fall back to the legacy v1 API for the status.
    logging::init();
    let api_for_status = unsafe { status_api(ort_api_base) };
    unsafe {
        guard_ffi_status(api_for_status, "CreateEpFactories", || {
            CreateEpFactories_impl(
                registration_name,
                ort_api_base,
                None,
                factories,
                max_factories,
                num_factories,
            )
        })
    }
}

unsafe fn status_api(base: *const ort::OrtApiBase) -> *const ort::OrtApi {
    unsafe {
        let get_api = (*base).GetApi.unwrap();
        let api = get_api(factory::ORT_API_VERSION);
        if api.is_null() { get_api(1) } else { api }
    }
}

#[allow(non_snake_case)]
unsafe fn CreateEpFactories_impl(
    registration_name: *const c_char,
    ort_api_base: *const ort::OrtApiBase,
    governed: Option<nxrt_ep_api::abi::ForeignDeviceGovernor>,
    factories: *mut *mut ort::OrtEpFactory,
    max_factories: usize,
    num_factories: *mut usize,
) -> *mut ort::OrtStatus {
    unsafe {
        let api_base = &*ort_api_base;
        let get_api = api_base.GetApi.unwrap();
        let ort_api = get_api(factory::ORT_API_VERSION);
        if ort_api.is_null() {
            let legacy = get_api(1);
            return ((*legacy).CreateStatus.unwrap())(
                ort::ORT_INVALID_ARGUMENT,
                c"MLXExecutionProvider requires NXRT plugin ABI 32. Rebuild the plugin and host from the same checkout."
                    .as_ptr(),
            );
        }
        let ep_api = ((*ort_api).GetEpApi.unwrap())();

        if max_factories < 1 {
            return ((*ort_api).CreateStatus.unwrap())(
                ort::ORT_INVALID_ARGUMENT,
                c"MLXExecutionProvider needs room for one OrtEpFactory".as_ptr(),
            );
        }

        mlx::install_error_handler();
        let factory = match MlxEpFactory::new(registration_name, ort_api, ep_api, governed) {
            Ok(factory) => factory,
            Err(status) => return status,
        };
        *factories.add(0) = factory.as_ptr();
        *num_factories = 1;
        ptr::null_mut()
    }
}

/// Negotiate optional Native callbacks without changing the ORT entry points.
///
/// # Safety
/// The host supplies the initialized header and writable table and diagnostic
/// storage required by `respond_extensions_v1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_query_extensions_v1(
    out: *mut nxrt_ep_api::abi::extensions::NxrtEpExtensionsV1,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    use nxrt_ep_api::abi::extensions::{
        CAP_GOVERNED_FACTORY_V1, CAP_INDEPENDENT_COMPUTE_INFOS_V1, NxrtEpExtensionsV1,
        respond_extensions_v1,
    };
    // Device mode disables shadow forwarding before Compile. Each successful
    // batch then owns its plans and callbacks independently of later discovery,
    // failed compilation and release of another batch on the same EP.
    extern "C" fn independent() -> u8 {
        1
    }
    let table = if device::enabled() {
        NxrtEpExtensionsV1 {
            capabilities: CAP_GOVERNED_FACTORY_V1 | CAP_INDEPENDENT_COMPUTE_INFOS_V1,
            create_governed_factory: Some(create_governed_factory),
            independent_compute_infos: Some(independent),
            ..Default::default()
        }
    } else {
        NxrtEpExtensionsV1::default()
    };
    #[cfg(feature = "fusion-ablation")]
    let table = NxrtEpExtensionsV1 {
        capabilities: table.capabilities | nxrt_ep_api::abi::extensions::CAP_FUSION_DIAGNOSTICS_V1,
        fusion_diagnostics: Some(fusion::query),
        ..table
    };
    unsafe { respond_extensions_v1(out, error, capacity, table) }
}

unsafe extern "C" fn create_governed_factory(
    memory: *const nxrt_ep_api::abi::GovernedDeviceV1,
    registration_name: *const c_char,
    base: *const ort::OrtApiBase,
    out: *mut *mut ort::OrtEpFactory,
) -> *mut ort::OrtStatus {
    // SAFETY: Native supplies the same live OrtApiBase and output contract
    // as CreateEpFactories and lends the governor until this call returns.
    unsafe {
        let api = status_api(base);
        guard_ffi_status(api, "MLX governed factory", || {
            if out.is_null() {
                return device::status(
                    &*api,
                    "MLX governed factory requires a writable factory output".into(),
                );
            }
            *out = ptr::null_mut();
            logging::init();
            let Some(governor) = nxrt_ep_api::abi::ForeignDeviceGovernor::retain(memory) else {
                return device::status(
                    &*api,
                    "MLX requires a live Native device governor. Bind the authority for GPU 0"
                        .into(),
                );
            };
            if governor.ordinal() != 0 {
                return device::status(
                    &*api,
                    format!(
                        "MLX cannot bind governed GPU {}. Bind the Native memory authority for GPU 0",
                        governor.ordinal()
                    ),
                );
            }
            let mut count = 0;
            CreateEpFactories_impl(registration_name, base, Some(governor), out, 1, &mut count)
        })
    }
}

/// Free a factory returned through either the ORT or Native entry point.
///
/// # Safety
/// `factory` must have come from this image and still be live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReleaseEpFactory(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus {
    unsafe {
        factory::release_factory(factory);
    }
    ptr::null_mut()
}

/// Native arena factory export for nxrt's explicitly financed resource path.
///
/// # Safety
/// Outputs/error buffers must be writable for their declared sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_native_arena_factory(
    version: u32,
    out: *mut *const ort::NxrtNativeArenaFactory,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    unsafe { resources::arena::factory(version, out, error, error_capacity) }
}

#[cfg(test)]
mod ffi_tests {
    use std::ffi::c_char;
    use std::sync::LazyLock;

    use super::guard_ffi_status;
    use crate::factory::ORT_API_VERSION;
    use crate::sys::ort;

    unsafe extern "C" fn create_status(
        _code: ort::OrtErrorCode,
        _message: *const c_char,
    ) -> *mut ort::OrtStatus {
        std::ptr::NonNull::<ort::OrtStatus>::dangling().as_ptr()
    }

    #[test]
    fn ffi_guard_contains_panics_and_returns_failure_status() {
        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.CreateStatus = Some(create_status);
        let status = unsafe {
            guard_ffi_status(&api, "ffi_guard_contains_panics", || {
                panic!("intentional FFI containment test")
            })
        };
        assert!(!status.is_null());
    }

    unsafe extern "C" fn legacy_only_api(version: u32) -> *const ort::OrtApi {
        static API: LazyLock<ort::OrtApi> = LazyLock::new(|| {
            let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
            api.CreateStatus = Some(create_status);
            api
        });
        if version < ORT_API_VERSION {
            &*API
        } else {
            std::ptr::null()
        }
    }

    #[test]
    fn governed_registration_declines_missing_authority_without_publishing_a_factory() {
        let mut base: ort::OrtApiBase = unsafe { std::mem::zeroed() };
        base.GetApi = Some(legacy_only_api);
        let mut factory = std::ptr::dangling_mut();
        // SAFETY: this test host provides a status API and a writable output.
        let status = unsafe {
            super::create_governed_factory(std::ptr::null(), std::ptr::null(), &base, &mut factory)
        };
        assert!(!status.is_null());
        assert!(factory.is_null());
    }

    #[test]
    fn registration_rejects_runtime_without_target_abi() {
        let mut base: ort::OrtApiBase = unsafe { std::mem::zeroed() };
        base.GetApi = Some(legacy_only_api);
        let mut factory = std::ptr::null_mut();
        let mut count = 0;
        let status = unsafe {
            super::CreateEpFactories(
                c"MLXExecutionProvider".as_ptr(),
                &base,
                std::ptr::null(),
                &mut factory,
                1,
                &mut count,
            )
        };
        assert!(!status.is_null());
        assert!(factory.is_null());
        assert_eq!(count, 0);
    }
}
