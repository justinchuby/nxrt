use super::*;

// ─── GetKernelRegistry ──────────────────────────────────────────────────────

/// `GetKernelRegistry` callback: returns the EP's pre-built kernel registry.
///
/// ORT uses this for type-constraint metadata so f16/bf16 nodes are correctly
/// routed to our EP during `GetCapability`. The kernel registry coexists with
/// the compile-based path: ORT header line 1522 documents
/// `EpGraphSupportInfo_LookUpKernel` as "Used within OrtEp::GetCapability()".
pub(super) unsafe extern "C" fn ep_get_kernel_registry(
    ep: *mut ort::OrtEp,
    out_registry: *mut *const ort::OrtKernelRegistry,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ep.is_null() || out_registry.is_null() {
            return invalid_arg_status("GetKernelRegistry: null argument");
        }
        let exported = unsafe { &*(ep.cast::<ExportedEp>()) };
        match &exported.kernel_registry {
            Some(holder) => {
                unsafe { *out_registry = holder.ptr.cast_const() };
            }
            None => {
                unsafe { *out_registry = ptr::null() };
            }
        }
        ok_status()
    }));
    result.unwrap_or_else(|_| fail_status("GetKernelRegistry: internal panic"))
}

/// Build an ORT `OrtKernelRegistry` from a slice of [`KernelRegistryEntry`].
///
/// Outcome of building the ORT kernel registry, including any entry-level failures.
#[derive(Debug)]
pub struct RegistryBuildOutcome {
    pub registry: Option<OrtKernelRegistryHolder>,
    /// Diagnostic messages for entries that failed to register.
    pub failures: Vec<String>,
}

/// Requires the ORT host API to be set (called after `set_host_api`).
/// Returns `None` registry if the entries slice is empty or ORT API is unavailable.
/// Resolve the ORT schema type-constraint names and allowed dtypes to export
/// on `OrtKernelDefBuilder` for a registry entry.
///
/// Most standard operators constrain a single parameter `"T"`. Operators whose
/// ONNX schema declares separate named input/output constraints (such as the
/// window generators `T1` for integer `size` and `T2` for the output tensor)
/// must export those exact names so ORT's kernel type resolver can match them.
pub(super) fn ort_type_constraints_for_entry(
    entry: &KernelRegistryEntry,
) -> Vec<(&'static std::ffi::CStr, &'static [DataType])> {
    if entry.domain.is_empty()
        && matches!(
            entry.op_type,
            "HannWindow" | "HammingWindow" | "BlackmanWindow"
        )
    {
        let mut constraints = Vec::with_capacity(2);
        if let Some((_, size_dtypes)) = entry.input_dtype_constraints.iter().find(|(s, _)| *s == 0)
        {
            constraints.push((c"T1", *size_dtypes));
        }
        if let Some((_, out_dtypes)) = entry.output_dtype_constraints.iter().find(|(s, _)| *s == 0)
        {
            constraints.push((c"T2", *out_dtypes));
        } else if !entry.supported_dtypes.is_empty() {
            constraints.push((c"T2", entry.supported_dtypes));
        }
        return constraints;
    }
    if entry.supported_dtypes.is_empty() {
        Vec::new()
    } else {
        vec![(c"T", entry.supported_dtypes)]
    }
}

/// Any per-entry failures are reported in `failures` rather than silently swallowed.
///
/// The returned registry is valid for the EP's lifetime. ORT never frees it;
/// we free it in [`OrtKernelRegistryHolder::drop`].
pub fn build_ort_kernel_registry(
    entries: &[KernelRegistryEntry],
    ep_name: &str,
) -> RegistryBuildOutcome {
    if entries.is_empty() {
        return RegistryBuildOutcome {
            registry: None,
            failures: vec![],
        };
    }
    let api = crate::status::host_api();
    if api.is_null() {
        return RegistryBuildOutcome {
            registry: None,
            failures: vec!["host API not set".into()],
        };
    }
    let ep_api = unsafe {
        let get_ep_api = match (*api).GetEpApi {
            Some(f) => f,
            None => {
                return RegistryBuildOutcome {
                    registry: None,
                    failures: vec!["GetEpApi unavailable".into()],
                };
            }
        };
        get_ep_api()
    };
    if ep_api.is_null() {
        return RegistryBuildOutcome {
            registry: None,
            failures: vec!["EP API is null".into()],
        };
    }

    // Create the kernel registry.
    let create_registry = match unsafe { (*ep_api).CreateKernelRegistry } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["CreateKernelRegistry unavailable".into()],
            };
        }
    };
    let mut registry_ptr: *mut ort::OrtKernelRegistry = ptr::null_mut();
    let status = unsafe { create_registry(&mut registry_ptr) };
    if !status.is_null() || registry_ptr.is_null() {
        return RegistryBuildOutcome {
            registry: None,
            failures: vec!["CreateKernelRegistry call failed".into()],
        };
    }

    let create_builder = match unsafe { (*ep_api).CreateKernelDefBuilder } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["CreateKernelDefBuilder unavailable".into()],
            };
        }
    };
    let set_op_type = match unsafe { (*ep_api).KernelDefBuilder_SetOperatorType } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["SetOperatorType unavailable".into()],
            };
        }
    };
    let set_domain = match unsafe { (*ep_api).KernelDefBuilder_SetDomain } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["SetDomain unavailable".into()],
            };
        }
    };
    let set_since_version = match unsafe { (*ep_api).KernelDefBuilder_SetSinceVersion } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["SetSinceVersion unavailable".into()],
            };
        }
    };
    let set_ep = match unsafe { (*ep_api).KernelDefBuilder_SetExecutionProvider } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["SetExecutionProvider unavailable".into()],
            };
        }
    };
    let add_type_constraint = match unsafe { (*ep_api).KernelDefBuilder_AddTypeConstraint } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["AddTypeConstraint unavailable".into()],
            };
        }
    };
    let build_def = match unsafe { (*ep_api).KernelDefBuilder_Build } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["Build unavailable".into()],
            };
        }
    };
    let release_builder = match unsafe { (*ep_api).ReleaseKernelDefBuilder } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["ReleaseKernelDefBuilder unavailable".into()],
            };
        }
    };
    let add_kernel = match unsafe { (*ep_api).KernelRegistry_AddKernel } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["AddKernel unavailable".into()],
            };
        }
    };
    let release_def = match unsafe { (*ep_api).ReleaseKernelDef } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["ReleaseKernelDef unavailable".into()],
            };
        }
    };
    let get_tensor_data_type = match unsafe { (*ep_api).GetTensorDataType } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["GetTensorDataType unavailable".into()],
            };
        }
    };

    let ep_name_c = match std::ffi::CString::new(ep_name) {
        Ok(c) => c,
        Err(_) => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["invalid ep_name".into()],
            };
        }
    };

    let mut failures: Vec<String> = Vec::new();

    for entry in entries {
        // Validate version range.
        let end_version = ort_descriptor_end_version(entry);
        if end_version < entry.since_version || entry.since_version <= 0 {
            failures.push(format!(
                "{}/{}: invalid version range since={} end={}",
                entry.domain, entry.op_type, entry.since_version, end_version
            ));
            continue;
        }

        let op_c = match std::ffi::CString::new(entry.op_type) {
            Ok(c) => c,
            Err(_) => {
                failures.push(format!("{}: invalid op_type", entry.op_type));
                continue;
            }
        };
        let domain_c = match std::ffi::CString::new(entry.domain) {
            Ok(c) => c,
            Err(_) => {
                failures.push(format!("{}: invalid domain", entry.op_type));
                continue;
            }
        };

        let mut builder: *mut ort::OrtKernelDefBuilder = ptr::null_mut();
        let s = unsafe { create_builder(&mut builder) };
        if !s.is_null() || builder.is_null() {
            failures.push(format!(
                "{}/{}: CreateKernelDefBuilder failed",
                entry.domain, entry.op_type
            ));
            continue;
        }

        let s = unsafe { set_op_type(builder, op_c.as_ptr()) };
        if !s.is_null() {
            unsafe { release_builder(builder) };
            failures.push(format!(
                "{}/{}: SetOperatorType failed",
                entry.domain, entry.op_type
            ));
            continue;
        }
        let s = unsafe { set_domain(builder, domain_c.as_ptr()) };
        if !s.is_null() {
            unsafe { release_builder(builder) };
            failures.push(format!(
                "{}/{}: SetDomain failed",
                entry.domain, entry.op_type
            ));
            continue;
        }
        let s = unsafe { set_since_version(builder, entry.since_version, end_version) };
        if !s.is_null() {
            unsafe { release_builder(builder) };
            failures.push(format!(
                "{}/{}: SetSinceVersion({}, {}) failed",
                entry.domain, entry.op_type, entry.since_version, end_version
            ));
            continue;
        }
        let s = unsafe { set_ep(builder, ep_name_c.as_ptr()) };
        if !s.is_null() {
            unsafe { release_builder(builder) };
            failures.push(format!(
                "{}/{}: SetExecutionProvider failed",
                entry.domain, entry.op_type
            ));
            continue;
        }

        // Export ORT kernel type constraints matching the operator's ONNX schema.
        let type_constraints = ort_type_constraints_for_entry(entry);
        let mut constraint_failed = false;
        for (constraint_name, dtypes) in type_constraints {
            let mut ort_dtypes: Vec<*const ort::OrtDataType> = Vec::new();
            for &dtype in dtypes {
                let onnx_elem = dtype_to_onnx_tensor_elem(dtype);
                let mut dt_ptr: *const ort::OrtDataType = ptr::null();
                let s = unsafe { get_tensor_data_type(onnx_elem, &mut dt_ptr) };
                if s.is_null() && !dt_ptr.is_null() {
                    ort_dtypes.push(dt_ptr);
                }
            }
            if !ort_dtypes.is_empty() {
                let s = unsafe {
                    add_type_constraint(
                        builder,
                        constraint_name.as_ptr(),
                        ort_dtypes.as_ptr(),
                        ort_dtypes.len(),
                    )
                };
                if !s.is_null() {
                    unsafe { release_builder(builder) };
                    failures.push(format!(
                        "{}/{}: AddTypeConstraint({constraint_name:?}) failed",
                        entry.domain, entry.op_type
                    ));
                    constraint_failed = true;
                    break;
                }
            }
        }
        if constraint_failed {
            continue;
        }

        let mut kernel_def: *mut ort::OrtKernelDef = ptr::null_mut();
        let s = unsafe { build_def(builder, &mut kernel_def) };
        unsafe { release_builder(builder) };
        if !s.is_null() || kernel_def.is_null() {
            failures.push(format!(
                "{}/{}: KernelDefBuilder_Build failed",
                entry.domain, entry.op_type
            ));
            continue;
        }

        // Register with a no-op kernel create function. For compile-based EPs,
        // ORT should never call it (nodes go through Compile). If it IS called,
        // returning null kernel signals unsupported, which is safe.
        let s = unsafe {
            add_kernel(
                registry_ptr,
                kernel_def,
                Some(noop_kernel_create),
                ptr::null_mut(),
            )
        };
        unsafe { release_def(kernel_def) };
        if !s.is_null() {
            failures.push(format!(
                "{}/{}: AddKernel failed",
                entry.domain, entry.op_type
            ));
            continue;
        }
    }

    RegistryBuildOutcome {
        registry: Some(OrtKernelRegistryHolder { ptr: registry_ptr }),
        failures,
    }
}

/// No-op kernel create function. For compile-based EPs using a kernel registry
/// purely for type-constraint advertisement, ORT should never invoke this.
/// If it does (unexpected), return null kernel → ORT falls back.
pub(super) unsafe extern "C" fn noop_kernel_create(
    _state: *mut std::ffi::c_void,
    _info: *const ort::OrtKernelInfo,
    kernel_out: *mut *mut ort::OrtKernelImpl,
) -> *mut ort::OrtStatus {
    if !kernel_out.is_null() {
        unsafe { *kernel_out = ptr::null_mut() };
    }
    fail_status("kernel_create called on compile-based EP — unexpected; returning null kernel")
}

/// Map `DataType` to `ONNXTensorElementDataType` enum value.
pub(super) fn dtype_to_onnx_tensor_elem(dtype: DataType) -> ort::ONNXTensorElementDataType {
    // Both enums follow TensorProto.DataType, including packed and float8 types.
    dtype.to_onnx() as ort::ONNXTensorElementDataType
}
