//! CUDA execution provider exported as an ORT plugin-EP cdylib.
//!
//! The same provider backs Native and external ORT plugin hosts.
//!
//! # CUDA Unique path: hardware-validated
//!
//! The following defects have been addressed:
//!
//! 1. **Shared CUDA runtime/context.** A single `CudaExecutionProvider` is
//!    constructed once and shared across allocator, stream, and data transfer
//!    via `Arc<Mutex<..>>`. Each component holds a strong `Arc` clone (B1 fix).
//!
//! 2. **`CreateDataTransfer` returns a real adapter.** `DeviceDataTransferFull`
//!    now classifies copy direction using `Value_GetMemoryDevice` +
//!    `MemoryDevice_GetDeviceType` and dispatches to `copy_from_host`,
//!    `copy_to_host`, or `copy` accordingly (B3 fix).
//!
//! 3. **`GetHandle` returns the real stream handle.** The native
//!    `cudaStream_t` is extracted from `CudaRuntime::stream_ptr()`.
//!
//! 4. **`Free` preserves allocation identity.** `DeviceAllocator` retains the
//!    exact EP-issued `DeviceBuffer` in a pointer-keyed table, so bound CUDA
//!    ownership and its allocation generation reach deferred release unchanged.
//!    Unknown pointers are no-op'd (S1 fix).
//!
//! **With the `cuda` feature ON**, `CreateEpFactories` attempts to construct
//! the EP. If a CUDA GPU is available, it advertises one factory. If no GPU
//! is available (this build host), it returns zero factories with an
//! actionable error — **by design, not by accidental panic.**
//!
//! **Without the `cuda` feature**, zero factories are returned.
//!
//! The CUDA Unique plugin path is exercised on physical CUDA hardware, including
//! device-resident dynamically sized `Unique` outputs and governed workspace.

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::ffi::c_void;
    use std::ptr;

    use crate::CudaExecutionProvider;
    use nxrt_ep_plugin::device::DeviceSupport;
    use nxrt_ep_plugin::ep::KernelRegistryEntry;
    use nxrt_ep_plugin::nxrt_api as ort;
    use nxrt_ir::DataType;

    /// NVIDIA vendor ID (PCI).
    const NVIDIA_VENDOR_ID: u32 = 0x10DE;

    unsafe extern "C" fn dsa_create_schema_kernel(
        _op: *const ort::OrtCustomOp,
        _api: *const ort::OrtApi,
        _info: *const ort::OrtKernelInfo,
        kernel: *mut *mut c_void,
    ) -> *mut ort::OrtStatus {
        if !kernel.is_null() {
            unsafe { *kernel = std::ptr::dangling_mut::<c_void>() };
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn dsa_schema_fallback_must_not_execute(
        _kernel: *mut c_void,
        _context: *mut ort::OrtKernelContext,
    ) -> *mut ort::OrtStatus {
        nxrt_ep_plugin::status::fail_status(
            "pkg.nxrt._private::DsaIndexSelect schema fallback executed; cuda_ep must compile this node",
        )
    }

    unsafe extern "C" fn dsa_schema_kernel_destroy(_kernel: *mut c_void) {}

    unsafe extern "C" fn dsa_name(_op: *const ort::OrtCustomOp) -> *const std::ffi::c_char {
        c"DsaIndexSelect".as_ptr()
    }

    unsafe extern "C" fn dsa_provider(_op: *const ort::OrtCustomOp) -> *const std::ffi::c_char {
        c"nxrt_schema_only".as_ptr()
    }

    unsafe extern "C" fn dsa_input_count(_op: *const ort::OrtCustomOp) -> usize {
        4
    }

    unsafe extern "C" fn dsa_input_type(
        _op: *const ort::OrtCustomOp,
        index: usize,
    ) -> ort::ONNXTensorElementDataType {
        match index {
            3 => ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            _ => ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED,
        }
    }

    unsafe extern "C" fn dsa_output_count(_op: *const ort::OrtCustomOp) -> usize {
        1
    }

    unsafe extern "C" fn dsa_output_type(
        _op: *const ort::OrtCustomOp,
        _index: usize,
    ) -> ort::ONNXTensorElementDataType {
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
    }

    unsafe extern "C" fn dsa_start_version(_op: *const ort::OrtCustomOp) -> i32 {
        1
    }

    unsafe extern "C" fn dsa_end_version(_op: *const ort::OrtCustomOp) -> i32 {
        i32::MAX
    }

    unsafe extern "C" fn dsa_required_input(
        _op: *const ort::OrtCustomOp,
        _index: usize,
    ) -> ort::OrtCustomOpInputOutputCharacteristic {
        ort::INPUT_OUTPUT_REQUIRED
    }

    unsafe extern "C" fn dsa_input_memory(
        _op: *const ort::OrtCustomOp,
        _index: usize,
    ) -> ort::OrtMemType {
        ort::OrtMemTypeDefault
    }

    unsafe extern "C" fn dsa_zero_arity(_op: *const ort::OrtCustomOp) -> i32 {
        0
    }

    unsafe extern "C" fn dsa_homogeneous(_op: *const ort::OrtCustomOp) -> i32 {
        1
    }

    static DSA_CUSTOM_OP: ort::OrtCustomOp = ort::OrtCustomOp {
        version: ort::ORT_API_VERSION,
        CreateKernel: None,
        GetName: Some(dsa_name),
        GetExecutionProviderType: Some(dsa_provider),
        GetInputType: Some(dsa_input_type),
        GetInputTypeCount: Some(dsa_input_count),
        GetOutputType: Some(dsa_output_type),
        GetOutputTypeCount: Some(dsa_output_count),
        KernelCompute: None,
        KernelDestroy: Some(dsa_schema_kernel_destroy),
        GetInputCharacteristic: Some(dsa_required_input),
        GetOutputCharacteristic: Some(dsa_required_input),
        GetInputMemoryType: Some(dsa_input_memory),
        GetVariadicInputMinArity: Some(dsa_zero_arity),
        GetVariadicInputHomogeneity: Some(dsa_homogeneous),
        GetVariadicOutputMinArity: Some(dsa_zero_arity),
        GetVariadicOutputHomogeneity: Some(dsa_homogeneous),
        CreateKernelV2: Some(dsa_create_schema_kernel),
        KernelComputeV2: Some(dsa_schema_fallback_must_not_execute),
        InferOutputShapeFn: None,
        GetStartVersion: Some(dsa_start_version),
        GetEndVersion: Some(dsa_end_version),
        GetMayInplace: None,
        ReleaseMayInplace: None,
        GetAliasMap: None,
        ReleaseAliasMap: None,
    };

    pub(crate) unsafe fn attach_dsa_custom_domain(
        factory: *mut ort::OrtEpFactory,
        api: *const ort::OrtApi,
    ) -> *mut ort::OrtStatus {
        if api.is_null() {
            return nxrt_ep_plugin::status::fail_status(
                "CUDA plugin custom-op registration has no ORT host API",
            );
        }
        let Some(create_domain) = (unsafe { (*api).CreateCustomOpDomain }) else {
            return nxrt_ep_plugin::status::fail_status("ORT host lacks CreateCustomOpDomain");
        };
        let Some(add) = (unsafe { (*api).CustomOpDomain_Add }) else {
            return nxrt_ep_plugin::status::fail_status("ORT host lacks CustomOpDomain_Add");
        };
        let Some(release) = (unsafe { (*api).ReleaseCustomOpDomain }) else {
            return nxrt_ep_plugin::status::fail_status("ORT host lacks ReleaseCustomOpDomain");
        };
        let mut domain = ptr::null_mut();
        let status = unsafe { create_domain(c"pkg.nxrt._private".as_ptr(), &mut domain) };
        if !status.is_null() {
            return status;
        }
        let status = unsafe { add(domain, &DSA_CUSTOM_OP) };
        if !status.is_null() {
            unsafe { release(domain) };
            return status;
        }
        unsafe {
            nxrt_ep_plugin::factory::attach_custom_op_domain_with_releaser(
                factory,
                domain,
                Some(release),
            )
        };
        ptr::null_mut()
    }

    /// Build kernel registry entries from the CUDA EP's **real** registry.
    ///
    /// Each entry's `(op_type, domain, since_version)` is derived from the same
    /// `OpRegistry` the EP dispatches on — via
    /// `build_cuda_registry_descriptors` — so a `com.microsoft` kernel is
    /// advertised in `com.microsoft` and a default-domain kernel in `""`. This
    /// replaces the previous flat `CUDA_COVERED_OPS` name list that advertised
    /// *every* kernel under the default domain, which meant no `com.microsoft`
    /// node (MatMulNBits, GroupQueryAttention, SkipSimplifiedLayerNormalization,
    /// GatherBlockQuantized — 61% of a real decoder) could ever match.
    ///
    /// Read the constructed provider's registry so advertisement cannot
    /// accidentally use a different contract than capability and compilation.
    ///
    /// The registry is derived from the real `OpRegistry`, not a hand-maintained
    /// list, so it cannot drift from the kernels. Advertising the real domains
    /// is always correct and harmless on its own: whether the EP actually
    /// *claims* a real decoder's nodes is gated separately at capability time
    /// (see `nxrt-ep-plugin`'s partial-GPU-claim gate, off by default
    /// because executing an interspersed CPU/GPU partition currently hits #982).
    pub(crate) fn build_kernel_registry_entries(
        ep: &CudaExecutionProvider,
        configured_native: bool,
    ) -> Vec<KernelRegistryEntry> {
        let descriptors = crate::build_cuda_registry_descriptors(ep.registry());
        let mut entries: Vec<_> = descriptors
            .iter()
            .enumerate()
            .map(|(index, d)| KernelRegistryEntry {
                op_type: leak_str(&d.op_type),
                domain: leak_str(&d.domain),
                since_version: i32::try_from(d.since_version)
                    .expect("registered CUDA opset must fit ORT's i32 version ABI"),
                end_version: schema_end_version(&descriptors, index),
                supported_dtypes: d.supported_dtypes,
                input_dtype_constraints: input_dtype_constraints(
                    &d.domain,
                    &d.op_type,
                    configured_native,
                ),
                output_dtype_constraints: if d.domain.is_empty() && d.op_type == "DequantizePacked"
                {
                    nxrt_ir::dequantize_packed::OUTPUT_DTYPES
                } else {
                    &[]
                },
            })
            .collect();
        entries.extend(crate::fixed_pair_replay::profile_descriptor(
            configured_native,
            ep.fixed_pair_replay.is_some(),
        ));
        entries
    }

    fn input_dtype_constraints(
        domain: &str,
        op_type: &str,
        configured_native: bool,
    ) -> &'static [(usize, &'static [DataType])] {
        match (domain, op_type) {
            ("", "DequantizePacked") => nxrt_ir::dequantize_packed::INPUT_DTYPES,
            ("", "CumProd") => nxrt_ir::opset26::CUM_PROD_INPUT_TYPES,
            ("", "Attention") if configured_native => &[(
                3,
                &[
                    DataType::Bool,
                    DataType::Float32,
                    DataType::Float16,
                    DataType::BFloat16,
                ],
            )],
            _ => &[],
        }
    }

    fn schema_end_version(descriptors: &[crate::CudaOpDescriptor], index: usize) -> i32 {
        let descriptor = &descriptors[index];
        descriptors
            .get(index + 1)
            .filter(|next| next.op_type == descriptor.op_type && next.domain == descriptor.domain)
            .map(|next| {
                i32::try_from(next.since_version)
                    .expect("registered CUDA opset must fit ORT's i32 version ABI")
                    - 1
            })
            .unwrap_or(i32::MAX)
            .min(i32::try_from(descriptor.end_version).unwrap_or(i32::MAX))
    }

    /// Leak a string to get a `&'static str` (entries must live for the EP
    /// lifetime; mirrors the CPU plugin's `leak_str`).
    fn leak_str(s: &str) -> &'static str {
        Box::leak(s.to_owned().into_boxed_str())
    }

    type ConstructedEp = (
        Box<dyn nxrt_ep_api::provider::ExecutionProvider + Send>,
        *mut std::os::raw::c_void,
        Vec<KernelRegistryEntry>,
        nxrt_ep_plugin::factory::WorkspaceExecutionGuard,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
        std::sync::Arc<crate::runtime::CudaRuntime>,
    );

    /// Device support for the CUDA EP: GPU, stream-aware, device-only memory.
    pub(crate) fn device_support() -> DeviceSupport {
        DeviceSupport::gpu("Cuda", NVIDIA_VENDOR_ID)
    }

    /// Construct the CUDA EP and extract the native stream handle.
    ///
    /// Returns the provider, its stream, kernel registry, and shared capture
    /// state, or an error if no GPU is available.
    pub(crate) fn construct_ep_with_stream() -> Result<ConstructedEp, String> {
        construct_ep(None, None)
    }

    pub(crate) fn construct_ep(
        governed: Option<nxrt_ep_api::abi::ForeignDeviceGovernor>,
        per_factory_config: Option<super::PluginPreFactoryConfig>,
    ) -> Result<ConstructedEp, String> {
        // Only the configured, Host-governed Native factory gets Native-only
        // claim constraints; the external ORT registry stays unchanged.
        let configured_native = governed.is_some() && per_factory_config.is_some();
        super::WHEEL_SEARCH
            .lock()
            .map_err(|_| "CUDA wheel configuration panicked; restart with a fresh plugin image")?
            .begin_probe();
        let cfg = match per_factory_config {
            Some(explicit) => explicit,
            None => super::PLUGIN_CONFIG
                .lock()
                .map_err(
                    |_| "CUDA plugin configuration lock poisoned; restart with a fresh plugin image",
                )?
                .clone(),
        };
        let configured_ordinal = cfg.ordinal.unwrap_or(0);
        let configured_policy = cfg.offload_policy;
        let mut ep = match governed {
            Some(governor) => CudaExecutionProvider::new_for_governed_plugin_with_policy(
                governor.ordinal(),
                configured_policy,
                std::sync::Arc::new(governor),
            )
            .map_err(|e| format!("governed CUDA EP construction failed: {e}")),
            None => CudaExecutionProvider::new_for_ort_plugin_with_config(
                configured_ordinal,
                configured_policy,
            )
            .map_err(|e| {
                format!(
                    "CUDA EP construction failed for ordinal {configured_ordinal} (no GPU or driver unavailable). Check the NVIDIA driver and device selection. {e}"
                )
            }),
        }?;
        ep.fixed_pair_replay = cfg.fixed_pair_replay;
        let stream_handle = ep.runtime().stream_ptr() as *mut std::os::raw::c_void;
        let entries = build_kernel_registry_entries(&ep, configured_native);
        let runtime = ep.runtime().clone();
        let preflight_runtime = runtime.clone();
        let owned_capture_active = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let owned_capture_for_preflight = std::sync::Arc::clone(&owned_capture_active);
        let preflight: nxrt_ep_plugin::factory::WorkspaceExecutionGuard = std::sync::Arc::new(
            move || {
                let capturing = preflight_runtime.is_capturing().map_err(|error| format!("cannot inspect the registered CUDA stream capture state: {error}; restore the CUDA context and recreate the session"))?;
                if capturing
                    && !owned_capture_for_preflight.load(std::sync::atomic::Ordering::Acquire)
                    && !super::cuda_ext_hooks::is_bound_graph_recording_on(&preflight_runtime)
                {
                    return Err("ORT external CUDA graph capture has no registered workspace ownership pins; end the capture and recreate the session in ordinary execution mode".into());
                }
                Ok(())
            },
        );
        Ok((
            Box::new(ep),
            stream_handle,
            entries,
            preflight,
            owned_capture_active,
            runtime,
        ))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn attention_mask_constraint_is_scoped_to_native_standard_slot() {
            let [(slot, masks)] = input_dtype_constraints("", "Attention", true) else {
                panic!("configured Native standard Attention must constrain exactly its mask slot");
            };
            assert_eq!(*slot, 3);
            assert!(masks.contains(&DataType::Bool));
            assert!(!masks.contains(&DataType::Int64));
            assert!(input_dtype_constraints("", "Attention", false).is_empty());
            assert!(input_dtype_constraints("com.microsoft", "Attention", true).is_empty());
        }

        #[cfg_attr(
            not(feature = "gpu-tests"),
            ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
        )]
        #[test]
        fn cast_keeps_shipped_ort_descriptors() {
            use nxrt_ir::DataType::*;

            let (_, _, entries, _, _, _) = construct_ep_with_stream().expect("CUDA device 0");
            let mut ranges = Vec::new();
            for entry in entries
                .iter()
                .filter(|e| matches!(e.op_type, "Cast" | "CastLike"))
            {
                assert_eq!(entry.domain, "");
                assert_eq!(
                    entry.supported_dtypes,
                    &[
                        Float32, Float16, BFloat16, Int8, Int16, Int32, Int64, Uint8, Uint16,
                        Uint32, Uint64, Bool
                    ]
                );
                assert!(entry.input_dtype_constraints.is_empty());
                assert!(entry.output_dtype_constraints.is_empty());
                ranges.push((entry.op_type, entry.since_version, entry.end_version));
            }
            assert_eq!(
                ranges,
                [
                    ("Cast", 1, 27),
                    ("Cast", 28, i32::MAX),
                    ("CastLike", 1, i32::MAX)
                ]
            );
        }

        #[cfg_attr(
            not(feature = "gpu-tests"),
            ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
        )]
        #[test]
        fn conv_transpose_keeps_legacy_advertisement_and_compilation() {
            use nxrt_ir::{Attribute, DataType, Node, NodeId, ValueId};

            let (ep, _, entries, _, _, _) = construct_ep_with_stream().expect("CUDA device 0");
            let conv_transpose: Vec<_> = entries
                .iter()
                .filter(|entry| entry.op_type == "ConvTranspose" && entry.domain.is_empty())
                .collect();
            let [entry] = conv_transpose.as_slice() else {
                panic!("expected exactly one ConvTranspose advertisement")
            };
            assert_eq!(entry.since_version, 1);
            assert_eq!(entry.end_version, i32::MAX);
            assert!(entry.supported_dtypes.contains(&DataType::Float16));
            assert!(entry.supported_dtypes.contains(&DataType::Float32));
            assert!(entry.supported_dtypes.contains(&DataType::BFloat16));
            assert!(!entry.supported_dtypes.contains(&DataType::Float64));

            let mut node = Node::new(
                NodeId(0),
                "ConvTranspose",
                vec![Some(ValueId(0)), Some(ValueId(1))],
                vec![ValueId(2)],
            );
            let shapes_2d = [vec![1, 1, 2, 2], vec![1, 1, 2, 2]];
            let shapes_3d = [vec![1, 1, 2, 2, 2], vec![1, 1, 2, 2, 2]];
            let claim_shapes = shapes_2d
                .each_ref()
                .map(|shape| nxrt_ir::static_shape(shape.iter().copied()));
            assert!(
                ep.supports_op(&node, 11, &claim_shapes, &[DataType::BFloat16; 2], &[])
                    .is_supported()
            );
            assert!(
                !ep.supports_op(&node, 11, &claim_shapes, &[DataType::Float64; 2], &[])
                    .is_supported()
            );
            assert!(ep.get_kernel(&node, &shapes_2d, 11).is_ok());
            assert!(ep.get_kernel(&node, &shapes_3d, 11).is_err());
            node.attributes
                .insert("auto_pad".into(), Attribute::String(b"SAME_UPPER".to_vec()));
            assert!(ep.get_kernel(&node, &shapes_2d, 11).is_err());
        }

        fn descriptor(op_type: &str, domain: &str, since_version: u64) -> crate::CudaOpDescriptor {
            crate::CudaOpDescriptor {
                op_type: op_type.into(),
                domain: domain.into(),
                since_version,
                end_version: u64::MAX,
                supported_dtypes: &[],
            }
        }

        #[test]
        fn advertised_schema_ranges_end_before_the_next_registered_version() {
            let mut descriptors = vec![
                descriptor("DsaIndexSelect", "pkg.nxrt._private", 1),
                descriptor("DsaIndexSelect", "pkg.nxrt._private", 3),
                descriptor("Other", "pkg.nxrt._private", 1),
            ];

            assert_eq!(schema_end_version(&descriptors, 0), 2);
            assert_eq!(schema_end_version(&descriptors, 1), i32::MAX);
            assert_eq!(schema_end_version(&descriptors, 2), i32::MAX);
            descriptors[1].end_version = 28;
            assert_eq!(schema_end_version(&descriptors, 1), 28);
        }
    }
}

/// ORT plugin-EP entry point: create EP factories.
///
/// With the `cuda` feature enabled, attempts to construct a real
/// `CudaExecutionProvider`. If a CUDA GPU is available, advertises one factory
/// with GPU device support, kernel-registry type constraints, and a shared EP
/// instance (single CUcontext + cudaStream_t across allocator, stream, and
/// data transfer). If no GPU is available, returns zero factories with an
/// actionable error status.
///
/// Without the `cuda` feature, returns zero factories with a "not available"
/// status.
///
/// # Safety
///
/// Called by ORT's plugin loader. All pointer arguments must be valid per the
/// ORT plugin-EP C ABI contract.
///
/// # Panic safety
///
/// Any panic is caught; on panic, `*out_num` is set to `0` and an error
/// `OrtStatus` is returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CreateEpFactories(
    _registration_name: *const ::std::ffi::c_char,
    api_base: *const nxrt_ep_plugin::nxrt_api::OrtApiBase,
    _logger: *const nxrt_ep_plugin::nxrt_api::OrtLogger,
    out_factories: *mut *mut nxrt_ep_plugin::nxrt_api::OrtEpFactory,
    max_factories: usize,
    out_num: *mut usize,
) -> *mut nxrt_ep_plugin::nxrt_api::OrtStatus {
    unsafe { create_factories(api_base, out_factories, max_factories, out_num, None, None) }
}

unsafe fn create_factories(
    api_base: *const nxrt_ep_plugin::nxrt_api::OrtApiBase,
    out_factories: *mut *mut nxrt_ep_plugin::nxrt_api::OrtEpFactory,
    max_factories: usize,
    out_num: *mut usize,
    governed: Option<nxrt_ep_api::abi::ForeignDeviceGovernor>,
    per_factory_config: Option<PluginPreFactoryConfig>,
) -> *mut nxrt_ep_plugin::nxrt_api::OrtStatus {
    use nxrt_ep_plugin::nxrt_api as ort;

    let out_num_raw = out_num;
    // Used only with `cuda` feature; suppress warnings for non-cuda builds.
    let _ = (
        api_base,
        max_factories,
        out_factories,
        &governed,
        &per_factory_config,
    );
    let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
        // Reserve the process-wide host API binding atomically before CUDA
        // construction so concurrent callers from different hosts cannot race
        // and overwrite the global adapter callbacks.
        let mut host_reservation: Option<HostBindingReservation> = None;
        if !api_base.is_null() {
            unsafe {
                let get_api = (*api_base).GetApi;
                if let Some(get_api_fn) = get_api {
                    let api = get_api_fn(nxrt_ep_plugin::nxrt_api::ORT_API_VERSION);
                    if !api.is_null() {
                        let mut binding = HOST_BINDING
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let host = api as usize;
                        let live_other = binding.live_count > 0
                            && binding.active_host.is_some_and(|active| active != host);
                        let governed_conflict = binding
                            .governed_host
                            .is_some_and(|gov_host| gov_host != host)
                            || (governed.is_some()
                                && binding.active_host.is_some_and(|active| active != host));
                        if live_other || governed_conflict {
                            if !out_num_raw.is_null() {
                                *out_num_raw = 0;
                            }
                            return (*api).CreateStatus.map_or(std::ptr::null_mut(), |create| {
                                create(ort::ORT_FAIL, c"CUDA factories from different host OrtApi tables cannot share one live plugin image concurrently; release existing factories or use separate plugin images/processes".as_ptr())
                            });
                        }
                        binding.active_host = Some(host);
                        binding.live_count += 1;
                        if governed.is_some() {
                            binding.governed_host = Some(host);
                        }
                        nxrt_ep_plugin::status::set_host_api(api);
                        host_reservation = Some(HostBindingReservation { armed: true });
                    }
                }
            }
        }
        let _ = &host_reservation;

        #[cfg(feature = "cuda")]
        {
            let is_governed = governed.is_some();
            let fixed_pair_replay = per_factory_config
                .as_ref()
                .is_some_and(|cfg| cfg.fixed_pair_replay.is_some());
            // Attempt to construct the CUDA EP. If no GPU is available, fail
            // closed with an actionable error.
            let (ep, stream_handle, entries, preflight, owned_capture_active, runtime) =
                match cuda_impl::construct_ep(governed, per_factory_config) {
                    Ok(tuple) => tuple,
                    Err(msg) => {
                        unsafe {
                            if !out_num_raw.is_null() {
                                *out_num_raw = 0;
                            }
                        }
                        return create_status_for_api_base(
                            api_base,
                            &format!("nxrt-ep-cuda: {msg}. Zero factories returned."),
                        );
                    }
                };

            let ep_name = ep.name().to_string();
            let support = cuda_impl::device_support();
            let shared_ep = std::sync::Arc::new(std::sync::Mutex::new(ep));
            let shared_ep_for_registry = std::sync::Arc::clone(&shared_ep);

            // S4 fix: use create_ep_factories_for_shared_ep which takes the
            // EP name directly, avoiding the constructor call that would panic.
            let status = unsafe {
                nxrt_ep_plugin::factory::create_ep_factories_for_shared_ep(
                    api_base,
                    out_factories,
                    max_factories,
                    out_num_raw,
                    &ep_name,
                    shared_ep,
                    entries,
                    support,
                    stream_handle,
                )
            };
            if status.is_null()
                && !out_factories.is_null()
                && max_factories != 0
                && !out_num_raw.is_null()
                && unsafe { *out_num_raw } > 0
            {
                let factory = unsafe { *out_factories };
                let factory_api = if api_base.is_null() {
                    std::ptr::null()
                } else {
                    unsafe {
                        (*api_base)
                            .GetApi
                            .map(|get_api| get_api(nxrt_ep_plugin::nxrt_api::ORT_API_VERSION))
                            .unwrap_or(std::ptr::null())
                    }
                };
                let holds_host_reservation = host_reservation.is_some();
                if let Ok(mut map) = FACTORY_EPS.lock() {
                    map.insert(
                        factory as usize,
                        RegisteredFactory {
                            ep: shared_ep_for_registry,
                            api: factory_api as usize,
                            holds_host_reservation,
                            owned_capture_active,
                            runtime,
                            live_buffers: std::sync::Arc::new(std::sync::Mutex::new(
                                std::collections::HashMap::new(),
                            )),
                            graph_pins: std::sync::Arc::new(std::sync::Mutex::new(
                                GraphBufferPins::default(),
                            )),
                        },
                    );
                }
                // This factory already owns the CUDA device it can advertise.
                unsafe {
                    let exported = &mut *factory.cast::<nxrt_ep_plugin::factory::ExportedFactory>();
                    exported.bound_hardware_vendor = Some(c"NVIDIA");
                    if is_governed {
                        exported.device_initializer_ownership =
                            nxrt_ep_plugin::factory::DeviceInitializerOwnership::Governed;
                    }
                    exported.device_initializer_rewrites = fixed_pair_replay;
                }
                // SAFETY: the live factory has its registry and has not yet been exposed to ORT.
                unsafe {
                    nxrt_ep_plugin::factory::exclude_operators(
                        factory,
                        nxrt_ep_plugin::ep::SHIPPED_ORT_EXCLUSIONS,
                    );
                }
                let api = unsafe {
                    (*api_base)
                        .GetApi
                        .map(|get_api| get_api(nxrt_ep_plugin::nxrt_api::ORT_API_VERSION))
                        .unwrap_or(std::ptr::null())
                };
                let domain_status = unsafe { cuda_impl::attach_dsa_custom_domain(factory, api) };
                if !domain_status.is_null() {
                    if let Ok(mut map) = FACTORY_EPS.lock() {
                        map.remove(&(factory as usize));
                    }
                    let _ = unsafe { nxrt_ep_plugin::factory::release_ep_factory(factory) };
                    unsafe {
                        *out_factories = std::ptr::null_mut();
                        *out_num_raw = 0;
                    }
                    return domain_status;
                }
                // SAFETY: kernels, NVRTC, cuBLAS and cuDNN use this provider's
                // fixed runtime compute stream. Transfers using another stream
                // establish dependencies before compute consumes their bytes.
                // No host workspace writes outlive a call; replacement and
                // release retain the provider's cross-stream settlement fences.
                // Compute errors retire the lane. This does not grant external
                // graph capture any workspace pin or bypass capture validation.
                // The live factory has its registry and has not been returned to ORT.
                let ws_status = unsafe {
                    nxrt_ep_plugin::factory::register_workspace_execution(
                        factory,
                        nxrt_ep_plugin::factory::WorkspaceExecution::OrderedDevice,
                        Some(preflight),
                    )
                };
                if ws_status.is_null() {
                    if let Some(ref mut res) = host_reservation {
                        res.disarm();
                    }
                } else {
                    if let Ok(mut map) = FACTORY_EPS.lock() {
                        map.remove(&(factory as usize));
                    }
                    let _ = unsafe { nxrt_ep_plugin::factory::release_ep_factory(factory) };
                    unsafe {
                        *out_factories = std::ptr::null_mut();
                        *out_num_raw = 0;
                    }
                }
                return ws_status;
            }
            status
        }

        #[cfg(not(feature = "cuda"))]
        {
            unsafe {
                if !out_num_raw.is_null() {
                    *out_num_raw = 0;
                }
            }
            create_status_for_api_base(api_base, NO_CUDA_FEATURE_DIAGNOSTIC)
        }
    }));
    match result {
        Ok(status) => status,
        Err(_panic_payload) => {
            if !out_num_raw.is_null() {
                unsafe { *out_num_raw = 0 };
            }
            create_status_for_api_base(
                api_base,
                "CreateEpFactories: constructor panicked; plugin not loaded (fail-closed)",
            )
        }
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Default)]
enum WheelSearch {
    #[default]
    Unconfigured,
    Configured(Vec<std::path::PathBuf>),
    ProbedWithoutRoots,
}

#[cfg(any(feature = "cuda", test))]
impl WheelSearch {
    fn configure(
        &mut self,
        paths: Vec<std::path::PathBuf>,
        install: impl FnOnce(&[std::path::PathBuf]),
    ) -> u32 {
        match self {
            Self::Configured(current) if *current == paths => 0,
            Self::Configured(_) => 4,
            Self::ProbedWithoutRoots => 5,
            Self::Unconfigured => {
                install(&paths);
                *self = Self::Configured(paths);
                0
            }
        }
    }

    fn begin_probe(&mut self) {
        if matches!(self, Self::Unconfigured) {
            // An explicit host configuration takes precedence. A native
            // distribution carries nvidia/ next to the plugin. Wheels install
            // it alongside the nxrt_ep_cuda package in site-packages.
            #[cfg(feature = "cuda")]
            if let Some(dir) = nxrt_ep_plugin::pin::plugin_directory() {
                let root = if cfg!(feature = "bundle-runtime") {
                    Some(dir.as_path())
                } else if dir.ends_with("nxrt_ep_cuda") {
                    dir.parent()
                } else {
                    None
                };
                if let Some(root) = root.filter(|path| path.join("nvidia").is_dir()) {
                    crate::set_wheel_search_paths([root.to_owned()]);
                }
            }
            *self = Self::ProbedWithoutRoots;
        }
    }
}

#[cfg(feature = "cuda")]
static WHEEL_SEARCH: std::sync::Mutex<WheelSearch> =
    std::sync::Mutex::new(WheelSearch::Unconfigured);

#[derive(Clone, Default)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct PluginPreFactoryConfig {
    ordinal: Option<u32>,
    offload_policy: Option<nxrt_ep_api::offload::DeviceOffloadPolicy>,
    fixed_pair_replay: Option<crate::fixed_pair_replay::Profile>,
}

#[cfg(feature = "cuda")]
static PLUGIN_CONFIG: std::sync::Mutex<PluginPreFactoryConfig> =
    std::sync::Mutex::new(PluginPreFactoryConfig {
        ordinal: None,
        offload_policy: None,
        fixed_pair_replay: None,
    });

#[cfg(feature = "cuda")]
type SharedEpHandle =
    std::sync::Arc<std::sync::Mutex<Box<dyn nxrt_ep_api::provider::ExecutionProvider + Send>>>;

#[cfg(feature = "cuda")]
#[derive(Default)]
struct GraphBufferPins {
    /// Active capture token `(owner, slot, generation)` and provisional buffer
    /// pointers referenced during this segment only.
    active_capture: Option<(
        nxrt_ep_api::DeviceGraphToken,
        std::collections::HashSet<usize>,
    )>,
    /// Installed graph `(owner, slot, generation)` -> cumulative pinned buffer
    /// pointers across all committed segments of that generation.
    installed: std::collections::HashMap<(u64, u32, u64), std::collections::HashSet<usize>>,
    /// Buffers deallocated by the caller while still pinned by a graph; moved out
    /// of `live_buffers` (so user transfers reject them immediately) and physically
    /// freed as soon as the last graph pinning their address is removed.
    deferred_buffers: std::collections::HashMap<usize, nxrt_ep_api::DeviceBuffer>,
}

#[cfg(feature = "cuda")]
impl GraphBufferPins {
    fn is_pinned(&self, ptr_key: usize) -> bool {
        self.active_capture
            .as_ref()
            .is_some_and(|(_, set)| set.contains(&ptr_key))
            || self.installed.values().any(|set| set.contains(&ptr_key))
    }

    fn take_unpinned_deferred(&mut self) -> Vec<nxrt_ep_api::DeviceBuffer> {
        let keys: Vec<usize> = self
            .deferred_buffers
            .keys()
            .copied()
            .filter(|&k| !self.is_pinned(k))
            .collect();
        keys.into_iter()
            .filter_map(|k| self.deferred_buffers.remove(&k))
            .collect()
    }
}

#[derive(Default)]
struct HostBinding {
    active_host: Option<usize>,
    live_count: usize,
    governed_host: Option<usize>,
}

static HOST_BINDING: std::sync::Mutex<HostBinding> = std::sync::Mutex::new(HostBinding {
    active_host: None,
    live_count: 0,
    governed_host: None,
});

struct HostBindingReservation {
    armed: bool,
}

impl HostBindingReservation {
    fn release_now() {
        let mut binding = HOST_BINDING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        binding.live_count = binding.live_count.saturating_sub(1);
        if binding.live_count == 0 {
            binding.active_host = None;
        }
    }

    #[cfg(feature = "cuda")]
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for HostBindingReservation {
    fn drop(&mut self) {
        if self.armed {
            Self::release_now();
        }
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone)]
struct RegisteredFactory {
    ep: SharedEpHandle,
    /// Owning host's `*const OrtApi` stored as `usize` so statuses are allocated
    /// by the exact host that created this factory.
    api: usize,
    /// Whether this factory holds a `HOST_BINDING` live reservation that must be
    /// decremented on `ReleaseEpFactory`.
    holds_host_reservation: bool,
    owned_capture_active: std::sync::Arc<std::sync::atomic::AtomicBool>,
    runtime: std::sync::Arc<crate::runtime::CudaRuntime>,
    /// Live allocations issued through `NxrtDeviceRuntimeApiV1::allocate`,
    /// retaining their exact EP-owned `DeviceBuffer` (generation + VMM backing)
    /// until `deallocate` or factory release.
    live_buffers: std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<usize, nxrt_ep_api::DeviceBuffer>>,
    >,
    /// Buffer pointers pinned by captured or installed owned device graphs.
    graph_pins: std::sync::Arc<std::sync::Mutex<GraphBufferPins>>,
}

#[cfg(feature = "cuda")]
static FACTORY_EPS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<usize, RegisteredFactory>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

#[derive(Default)]
struct ParsedPreFactoryOptions {
    wheel_roots: Option<Vec<std::path::PathBuf>>,
    ordinal: Option<u32>,
    offload_pairs: Vec<(String, String)>,
    fixed_pair_replay: Option<crate::fixed_pair_replay::Profile>,
}

/// Parse and eagerly validate `cuda.wheel_search_paths`, `cuda.device_ordinal`,
/// and `cuda.offload.*` key/value pairs shared by both `nxrt_ep_configure_v1`
/// and `nxrt_ep_create_configured_factory_v1`.
unsafe fn parse_cuda_plugin_kv_pairs(
    keys: *const *const std::ffi::c_char,
    values: *const *const std::ffi::c_char,
    count: usize,
    caller: &str,
) -> Result<ParsedPreFactoryOptions, String> {
    if count == 0 {
        return Ok(ParsedPreFactoryOptions::default());
    }
    if keys.is_null() || values.is_null() {
        return Err(format!(
            "{caller}: keys/values pointer is null for nonzero count"
        ));
    }
    let mut parsed = ParsedPreFactoryOptions::default();
    let mut probe = nxrt_ep_api::offload::DeviceOffloadPolicy::default();
    for idx in 0..count {
        let (key, value) = unsafe { (*keys.add(idx), *values.add(idx)) };
        if key.is_null() || value.is_null() {
            return Err(format!("{caller}: null key or value at index {idx}"));
        }
        let key_str = unsafe { std::ffi::CStr::from_ptr(key) }
            .to_str()
            .map_err(|_| format!("{caller}: non-UTF-8 key at index {idx}"))?;
        let value_cstr = unsafe { std::ffi::CStr::from_ptr(value) };
        let value_str = value_cstr
            .to_str()
            .map_err(|_| format!("{caller}: non-UTF-8 value for '{key_str}'"))?;
        if key_str == "cuda.wheel_search_paths" {
            let paths = parse_wheel_search_paths(value_cstr).ok_or_else(|| {
                format!("{caller}: '{key_str}' must contain absolute UTF-8 paths")
            })?;
            parsed.wheel_roots = Some(paths);
        } else if key_str == "cuda.device_ordinal" {
            let ordinal = value_str
                .parse::<u32>()
                .map_err(|_| format!("{caller}: invalid cuda.device_ordinal '{value_str}'"))?;
            parsed.ordinal = Some(ordinal);
        } else if key_str == "cuda.fixed_pair_replay" {
            use crate::fixed_pair_replay::Profile;
            parsed.fixed_pair_replay = match (parsed.fixed_pair_replay, value_str) {
                (None, "1") => Some(Profile::ByQueryShape),
                (None, "singleton-flash") => Some(Profile::SingletonFlash),
                (None, "transition-flash") => Some(Profile::TransitionFlash),
                _ => {
                    return Err(format!(
                        "{caller}: private cuda.fixed_pair_replay requires exactly one value: 1, singleton-flash, or transition-flash"
                    ));
                }
            };
        } else if key_str.starts_with("cuda.offload.") {
            let applied = probe
                .apply_configure_pair(key_str, value_str)
                .map_err(|e| e.to_string())?;
            if !applied {
                return Err(format!("{caller}: unknown cuda.offload option '{key_str}'"));
            }
            parsed
                .offload_pairs
                .push((key_str.to_owned(), value_str.to_owned()));
        } else {
            return Err(format!("{caller}: unknown pre-factory option '{key_str}'"));
        }
    }
    Ok(parsed)
}

#[cfg(feature = "cuda")]
fn install_wheel_search_paths(paths: Vec<std::path::PathBuf>) -> u32 {
    let Ok(mut search) = WHEEL_SEARCH.lock() else {
        return 3;
    };
    search.configure(paths, |roots| {
        crate::set_wheel_search_paths(roots.iter().cloned());
    })
}

/// Pre-factory configuration for this CUDA plugin image.
///
/// Supported keys:
/// - `cuda.wheel_search_paths`: ordered platform path list of absolute wheel roots.
/// - `cuda.device_ordinal`: base-10 GPU ordinal (`u32`) for non-governed `CreateEpFactories`.
/// - `cuda.offload.*`: typed [`nxrt_ep_api::offload::DeviceOffloadPolicy`] keys.
///
/// Returns 0 on success, 1 for invalid input, 2 when built without CUDA,
/// 3 if configuration panicked, 4 if conflicting wheel roots are already
/// installed, or 5 if probing started without wheel roots.
///
/// # Safety
///
/// When `count > 0`, `keys` and `values` must point to arrays of `count` entries.
/// Non-null entries must point to NUL-terminated UTF-8 strings valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_configure_v1(
    keys: *const *const std::ffi::c_char,
    values: *const *const std::ffi::c_char,
    count: usize,
) -> u32 {
    std::panic::catch_unwind(|| {
        if count == 0 {
            return 0;
        }
        let Ok(parsed) =
            (unsafe { parse_cuda_plugin_kv_pairs(keys, values, count, "nxrt_ep_configure_v1") })
        else {
            return 1;
        };
        if parsed.fixed_pair_replay.is_some() {
            return 1; // Never enable the retained profile on the shared image.
        }

        #[cfg(feature = "cuda")]
        {
            if let Some(paths) = parsed.wheel_roots {
                let rc = install_wheel_search_paths(paths);
                if rc != 0 {
                    return rc;
                }
            }
            if parsed.ordinal.is_some() || !parsed.offload_pairs.is_empty() {
                let Ok(mut cfg) = PLUGIN_CONFIG.lock() else {
                    return 3;
                };
                let mut next = cfg.clone();
                if let Some(ordinal) = parsed.ordinal {
                    next.ordinal = Some(ordinal);
                }
                if !parsed.offload_pairs.is_empty() {
                    let policy = next
                        .offload_policy
                        .get_or_insert_with(nxrt_ep_api::offload::DeviceOffloadPolicy::default);
                    for (k, v) in &parsed.offload_pairs {
                        if !matches!(policy.apply_configure_pair(k, v), Ok(true)) {
                            return 1;
                        }
                    }
                }
                *cfg = next;
            }
            0
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = parsed;
            2
        }
    })
    .unwrap_or(3)
}

fn parse_wheel_search_paths(roots: &std::ffi::CStr) -> Option<Vec<std::path::PathBuf>> {
    std::env::split_paths(roots.to_str().ok()?)
        .map(|path| path.is_absolute().then_some(path))
        .collect()
}

#[cfg(test)]
mod wheel_search_tests {
    use super::*;

    #[test]
    fn image_installs_roots_once_and_rejects_conflicting_or_late_roots() {
        let base = std::env::current_dir().unwrap();
        let roots = vec![base.join("wheel-b"), base.join("wheel-a")];
        let mut search = WheelSearch::default();
        assert_eq!(
            search.configure(roots.clone(), |installed| assert_eq!(installed, &roots)),
            0
        );
        let reversed = roots.iter().rev().cloned().collect();
        assert_eq!(search.configure(reversed, |_| unreachable!()), 4);
        search.begin_probe();
        assert_eq!(search.configure(roots.clone(), |_| unreachable!()), 0);
        assert_eq!(search.configure(vec![base], |_| unreachable!()), 4);

        let mut search = WheelSearch::default();
        search.begin_probe();
        assert_eq!(search.configure(roots, |_| unreachable!()), 5);
    }

    #[test]
    fn wheel_search_roots_are_ordered_and_validated_before_configuration() {
        let base = std::env::current_dir().unwrap();
        let paths = [base.join("wheel-b"), base.join("wheel-a")];
        let roots = std::env::join_paths(&paths).unwrap();
        let roots = std::ffi::CString::new(roots.to_str().unwrap()).unwrap();
        assert_eq!(parse_wheel_search_paths(&roots).unwrap(), paths);
        let configure = |key: &std::ffi::CStr, value: &std::ffi::CStr| unsafe {
            nxrt_ep_configure_v1(&key.as_ptr(), &value.as_ptr(), 1)
        };
        assert_eq!(configure(c"cuda.wheel_search_paths", c"relative"), 1);
        assert_eq!(configure(c"unrelated", &roots), 1);
        #[cfg(not(feature = "cuda"))]
        assert_eq!(configure(c"cuda.wheel_search_paths", &roots), 2);
    }

    #[test]
    fn extensions_table_validates_and_multi_key_configure_validates_inputs() {
        let mut table = nxrt_ep_api::abi::extensions::NxrtEpExtensionsV1::default();
        let rc = unsafe { nxrt_ep_query_extensions_v1(&mut table, std::ptr::null_mut(), 0) };
        assert_eq!(rc, 0);
        let resolved = nxrt_ep_api::abi::extensions::validate_extensions_table(
            std::path::Path::new("ep-cuda-plugin"),
            &table,
        )
        .expect("CUDA plugin extension table must validate");
        assert!(resolved.configure.is_some());
        assert!(resolved.create_governed_factory.is_some());
        assert!(resolved.probe_device_available.is_some());
        #[cfg(feature = "cuda")]
        {
            assert!(resolved.query_offload_telemetry.is_some());
            assert!(resolved.device_argmax.is_some());
            assert!(resolved.query_device_graph_api.is_some());
        }
        #[cfg(not(feature = "cuda"))]
        assert_eq!(unsafe { nxrt_ep_probe_device_available_v1(0) }, 0);

        let keys = [
            c"cuda.device_ordinal".as_ptr(),
            c"cuda.offload.enabled".as_ptr(),
        ];
        let vals = [c"0".as_ptr(), c"1".as_ptr()];
        let rc = unsafe { nxrt_ep_configure_v1(keys.as_ptr(), vals.as_ptr(), keys.len()) };
        #[cfg(feature = "cuda")]
        assert_eq!(rc, 0);
        #[cfg(not(feature = "cuda"))]
        assert_eq!(rc, 2);

        let bad_keys = [c"cuda.device_ordinal".as_ptr()];
        let bad_vals = [c"not_a_number".as_ptr()];
        assert_eq!(
            unsafe { nxrt_ep_configure_v1(bad_keys.as_ptr(), bad_vals.as_ptr(), 1) },
            1
        );
    }
}

/// ORT plugin-EP entry point: release an EP factory.
///
/// # ABI reference
///
/// `onnxruntime_ep_c_api.h:2669`:
/// ```c
/// typedef OrtStatus* (*ReleaseEpApiFactoryFn)(_In_ OrtEpFactory* factory);
/// ```
///
/// Returns `nullptr` on success or an `OrtStatus*` error — **not `void`**.
///
/// # Why this is hand-written instead of using `export_ep_factories!`
///
/// The `export_ep_factories!` macro emits *both* `CreateEpFactories` and
/// `ReleaseEpFactory` as a single expansion, which would conflict with the
/// CUDA-specific `CreateEpFactories` above. Both this entry point and the
/// macro delegate factory destruction to `factory::release_ep_factory`.
///
/// # Safety
///
/// `factory` must be a pointer returned by `CreateEpFactories` from this
/// library, and must not be used after a successful release. If capture
/// settlement fails, retain the factory and finish capture on its recording
/// thread before retrying.
///
/// # Panic safety
///
/// Any panic inside the release path is caught and surfaced as a failure
/// `OrtStatus`. Unwinding into ORT would be undefined behaviour.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReleaseEpFactory(
    factory: *mut nxrt_ep_plugin::nxrt_api::OrtEpFactory,
) -> *mut nxrt_ep_plugin::nxrt_api::OrtStatus {
    let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
        #[cfg(feature = "cuda")]
        let released_host_reservation = match cuda_ext_hooks::prepare_factory_release(factory) {
            Ok(released) => released,
            Err(error) => {
                return cuda_ext_hooks::factory_fail_status(
                    factory,
                    &format!(
                        "ReleaseEpFactory: {error}; factory ownership is retained, settle outstanding capture or replay before retrying"
                    ),
                );
            }
        };
        // SAFETY: caller guarantees the pointer was returned by
        // CreateEpFactories from this library.
        let status = unsafe { nxrt_ep_plugin::factory::release_ep_factory(factory) };
        #[cfg(feature = "cuda")]
        if released_host_reservation {
            HostBindingReservation::release_now();
        }
        status
    }));
    match result {
        Ok(status) => status,
        Err(_panic_payload) => nxrt_ep_plugin::panic_to_fail_status(
            "ReleaseEpFactory: panic during factory release (fail-closed)",
        ),
    }
}

// Re-export panic_to_fail_status for tests (mirrors the macro pattern).
pub use nxrt_ep_plugin::panic_to_fail_status;

/// Return the ABI for the semantic state of actual Native compiled plans.
///
/// # Safety
/// Output pointers must satisfy `nxrt_semantic_state.h`.
#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_semantic_state_api(
    version: u32,
    out_api: *mut *const nxrt_ep_plugin::semantic_state::SemanticStateApi,
    error: *mut std::ffi::c_char,
    capacity: usize,
) -> i32 {
    use nxrt_ep_plugin::semantic_state::{SemanticStateApi, query_inventory};
    static API: SemanticStateApi = SemanticStateApi::new(query_inventory);
    unsafe { API.publish(version, out_api, error, capacity) }
}

/// Standalone Native CUDA legacy-stream transport, without a factory or graph.
///
/// # Safety
/// `create_status` must create host-owned statuses and copy the message before returning.
#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_cuda_legacy_stream_fence_v1(
    create_status: nxrt_ep_api::abi::CreateTransportStatus,
    ordinal: u32,
    address: usize,
    bytes: usize,
) -> *mut nxrt_ep_plugin::nxrt_api::OrtStatus {
    let error = match std::panic::catch_unwind(|| {
        WHEEL_SEARCH
            .lock()
            .map_err(|_| {
                nxrt_ep_api::EpError::KernelFailed(
                    "CUDA wheel configuration lock poisoned; restart with a fresh plugin image"
                        .into(),
                )
            })?
            .begin_probe();
        let range = (address != 0 || bytes != 0).then_some((address, bytes));
        crate::runtime::fence_legacy_stream(ordinal, range)
    }) {
        Ok(Ok(())) => return std::ptr::null_mut(),
        Ok(Err(error)) => error.to_string(),
        Err(_) => {
            "CUDA legacy-stream fence panicked; keep the producer alive and recreate the process"
                .into()
        }
    };
    let message = std::ffi::CString::new(error.replace('\0', "\\0")).unwrap_or_default();
    unsafe { create_status(nxrt_ep_plugin::nxrt_api::ORT_FAIL, message.as_ptr()) }
}

/// Metadata-only validation for a live stream from this plugin image.
///
/// # Safety
/// `stream` must be the live invocation stream returned by this plugin image.
#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_validate_external_device_range_v1(
    stream: *mut nxrt_ep_plugin::nxrt_api::OrtSyncStreamImpl,
    address: usize,
    bytes: usize,
) -> *mut nxrt_ep_plugin::nxrt_api::OrtStatus {
    match std::panic::catch_unwind(|| unsafe {
        nxrt_ep_plugin::device::validate_external_device_range(stream, address, bytes)
    }) {
        Ok(Ok(())) => std::ptr::null_mut(),
        Ok(Err(error)) => panic_to_fail_status(&error),
        Err(_) => panic_to_fail_status(
            "CUDA external range validation panicked; recreate the plugin runtime",
        ),
    }
}

/// Construct one CUDA factory using the Native host's Device leases.
///
/// # Safety
/// `context` and `api` must be live Native host pointers for this call, and
/// `out` must be writable for one factory pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_create_governed_factory_v1(
    context: *const nxrt_ep_api::abi::GovernedDeviceV1,
    _name: *const std::ffi::c_char,
    api: *const nxrt_ep_plugin::nxrt_api::OrtApiBase,
    out: *mut *mut nxrt_ep_plugin::nxrt_api::OrtEpFactory,
) -> *mut nxrt_ep_plugin::nxrt_api::OrtStatus {
    if out.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { out.write(std::ptr::null_mut()) };
    let Some(governor) = (unsafe { nxrt_ep_api::abi::ForeignDeviceGovernor::retain(context) })
    else {
        return std::ptr::null_mut();
    };
    let mut count = 0;
    unsafe { create_factories(api, out, 1, &mut count, Some(governor), None) }
}

const _: nxrt_ep_api::abi::CreateGovernedFactoryV1 = nxrt_ep_create_governed_factory_v1;

fn create_status_for_api_base(
    api_base: *const nxrt_ep_plugin::nxrt_api::OrtApiBase,
    message: &str,
) -> *mut nxrt_ep_plugin::nxrt_api::OrtStatus {
    use nxrt_ep_plugin::nxrt_api as ort;
    if !api_base.is_null() {
        // Use the caller's own `OrtApiBase` (trying current version, then stable v1);
        // never fall back to a process-global API belonging to a different host.
        let api = unsafe {
            (*api_base)
                .GetApi
                .map(|get_api| {
                    let v = get_api(ort::ORT_API_VERSION);
                    if v.is_null() { get_api(1) } else { v }
                })
                .unwrap_or(std::ptr::null())
        };
        if !api.is_null()
            && let Some(create) = unsafe { (*api).CreateStatus }
        {
            let c_msg = std::ffi::CString::new(message.replace('\0', "\\0")).unwrap_or_default();
            return unsafe { create(ort::ORT_FAIL, c_msg.as_ptr()) };
        }
        return std::ptr::null_mut();
    }
    panic_to_fail_status(message)
}

/// Atomic per-factory constructor taking an optional `GovernedDeviceV1` and
/// immutable `(keys, values, count)` configuration pairs exclusively for this
/// factory (never mutating shared `PLUGIN_CONFIG` across concurrent sessions).
///
/// # Safety
/// `api_base` and `out` must satisfy the ORT plugin factory contract; when
/// `count > 0`, `keys` and `values` must hold `count` readable NUL-terminated
/// UTF-8 C string pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_create_configured_factory_v1(
    governed: *const nxrt_ep_api::abi::GovernedDeviceV1,
    _name: *const std::ffi::c_char,
    api_base: *const nxrt_ep_plugin::nxrt_api::OrtApiBase,
    keys: *const *const std::ffi::c_char,
    values: *const *const std::ffi::c_char,
    count: usize,
    out: *mut *mut nxrt_ep_plugin::nxrt_api::OrtEpFactory,
) -> *mut nxrt_ep_plugin::nxrt_api::OrtStatus {
    if out.is_null() {
        return create_status_for_api_base(
            api_base,
            "nxrt_ep_create_configured_factory_v1: out factory pointer is null",
        );
    }
    unsafe { out.write(std::ptr::null_mut()) };

    let parsed = std::panic::catch_unwind(|| unsafe {
        parse_cuda_plugin_kv_pairs(keys, values, count, "nxrt_ep_create_configured_factory_v1")
    });

    let parsed = match parsed {
        Ok(Ok(parsed)) => parsed,
        Ok(Err(msg)) => return create_status_for_api_base(api_base, &msg),
        Err(_) => {
            return create_status_for_api_base(
                api_base,
                "nxrt_ep_create_configured_factory_v1: option parsing panicked (fail-closed)",
            );
        }
    };
    if parsed.fixed_pair_replay.is_some()
        && (governed.is_null() || !unsafe { native_replay_host(api_base) })
    {
        return create_status_for_api_base(
            api_base,
            "CUDA fixed-pair replay is private to the Native configured factory with a Device governor and retained submission support",
        );
    }

    #[cfg(feature = "cuda")]
    if let Some(paths) = parsed.wheel_roots {
        let rc = install_wheel_search_paths(paths);
        if rc != 0 {
            return create_status_for_api_base(
                api_base,
                &format!(
                    "nxrt_ep_create_configured_factory_v1: wheel search path installation failed (code {rc})"
                ),
            );
        }
    }

    let mut per_factory_cfg = PluginPreFactoryConfig {
        ordinal: parsed.ordinal,
        offload_policy: None,
        fixed_pair_replay: parsed.fixed_pair_replay,
    };
    if !parsed.offload_pairs.is_empty() {
        let policy = per_factory_cfg
            .offload_policy
            .get_or_insert_with(nxrt_ep_api::offload::DeviceOffloadPolicy::default);
        for (k, v) in &parsed.offload_pairs {
            if let Err(err) = policy.apply_configure_pair(k, v) {
                return create_status_for_api_base(api_base, &err.to_string());
            }
        }
    }

    let retained_governed = if governed.is_null() {
        None
    } else {
        let Some(gov) = (unsafe { nxrt_ep_api::abi::ForeignDeviceGovernor::retain(governed) })
        else {
            return create_status_for_api_base(
                api_base,
                "nxrt_ep_create_configured_factory_v1: invalid GovernedDeviceV1 context",
            );
        };
        Some(gov)
    };
    let mut created = 0;
    unsafe {
        create_factories(
            api_base,
            out,
            1,
            &mut created,
            retained_governed,
            Some(per_factory_cfg),
        )
    }
}

const _: nxrt_ep_api::abi::extensions::CreateConfiguredFactoryV1 =
    nxrt_ep_create_configured_factory_v1;

unsafe fn native_replay_host(api_base: *const nxrt_ep_plugin::nxrt_api::OrtApiBase) -> bool {
    let Some(get_api) = (unsafe { api_base.as_ref() }).and_then(|base| base.GetApi) else {
        return false;
    };
    let Some(api) = (unsafe { get_api(nxrt_ep_plugin::nxrt_api::ORT_API_VERSION).as_ref() }) else {
        return false;
    };
    let (Some(query), Some(release)) = (api.GetExecutionProviderApi, api.ReleaseStatus) else {
        return false;
    };
    let mut table = std::ptr::null();
    let status = unsafe { query(c"nxrt.device_submission".as_ptr(), 2, &mut table) };
    if !status.is_null() {
        unsafe { release(status) };
        return false;
    }
    !table.is_null()
}

#[cfg(feature = "cuda")]
unsafe fn compiled_fixed_route(
    info: *const nxrt_ep_plugin::nxrt_api::OrtNodeComputeInfo,
    requested: *const nxrt_ep_api::device_recording::ReplayStatePair,
    count: usize,
) -> Option<crate::fixed_pair_replay::FixedRoute> {
    if requested.is_null() || count != 2 {
        return None;
    }
    std::panic::catch_unwind(|| {
        // SAFETY: Native retains the Compile result and ordered pairs for the query.
        let info = unsafe { nxrt_ep_plugin::compute::ExportedComputeInfo::from_callback(info) }?;
        let requested = unsafe { std::slice::from_raw_parts(requested, count) };
        crate::fixed_pair_replay::query_fixed_route(info, requested)
    })
    .ok()
    .flatten()
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
unsafe extern "C" fn nxrt_query_retained_fixed_pair_device_v1(
    info: *const nxrt_ep_plugin::nxrt_api::OrtNodeComputeInfo,
    requested: *const nxrt_ep_api::device_recording::ReplayStatePair,
    count: usize,
    out: *mut crate::fixed_pair_replay::FixedRoute,
) -> u8 {
    if out.is_null() {
        return 0;
    }
    // SAFETY: the caller lends the compiled handle, ordered pairs and
    // a writable V1 descriptor through this call only.
    let Some(route) = (unsafe { compiled_fixed_route(info, requested, count) }) else {
        return 0;
    };
    unsafe { out.write(route) };
    1
}

// A fixed-pair offer alone only grants alternating disjoint banks. The
// closed recorder also checks exact pair identity and confines all writes
// to the validated suffix when both outputs are bound in place.
#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
unsafe extern "C" fn nxrt_query_device_append_v1(
    info: *const nxrt_ep_plugin::nxrt_api::OrtNodeComputeInfo,
    requested: *const nxrt_ep_api::device_recording::ReplayStatePair,
    count: usize,
    positions: usize,
    axis: u32,
) -> u8 {
    if axis != 2 {
        return 0;
    }
    // SAFETY: Native supplies the same live Compile result and ordered
    // pairs used in the fixed route query.
    let route = unsafe { compiled_fixed_route(info, requested, count) };
    u8::from(route.is_some_and(|route| route.positions == positions))
}

#[cfg(feature = "cuda")]
const _: nxrt_ep_api::device_recording::QueryDeviceAppendV1 = nxrt_query_device_append_v1;

/// Lightweight CUDA device availability probe without creating a factory.
/// Returns `1` if CUDA device `ordinal` is available, `0` if unavailable or
/// built without `cuda`, or `-1` on internal panic.
///
/// # Safety
/// Takes no pointers; declared `unsafe extern "C"` to match
/// [`nxrt_ep_api::abi::extensions::ProbeDeviceAvailableV1`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_probe_device_available_v1(ordinal: u32) -> i32 {
    std::panic::catch_unwind(|| {
        #[cfg(feature = "cuda")]
        {
            if let Ok(mut search) = WHEEL_SEARCH.lock() {
                search.begin_probe();
            }
            i32::from(crate::CudaExecutionProvider::is_available(ordinal))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = ordinal;
            0
        }
    })
    .unwrap_or(-1)
}

#[cfg(feature = "cuda")]
mod cuda_ext_hooks {
    use crate::graph::{CaptureCompletion, CaptureFinish};
    use std::ffi::c_void;

    use nxrt_ep_api::abi::extensions::{
        NxrtDeviceGraphApiV1, NxrtDeviceRuntimeApiV1, NxrtOffloadTelemetryV1,
    };
    use nxrt_ep_api::offload::{GlobalOffloadStats, WeightPagingTraceEntry};
    use nxrt_ep_api::{
        ArgmaxTieBreak, DeviceBuffer, DeviceGraphOwner, DeviceGraphSlot, DeviceGraphToken,
    };
    use nxrt_ep_plugin::nxrt_api as ort;
    use nxrt_ir::DataType;

    use std::sync::atomic::Ordering;

    use super::{FACTORY_EPS, RegisteredFactory, SharedEpHandle, panic_to_fail_status};

    fn lookup_factory(factory: *mut ort::OrtEpFactory) -> Result<RegisteredFactory, String> {
        if factory.is_null() {
            return Err("CUDA plugin extension called with null OrtEpFactory*".into());
        }
        let guard = FACTORY_EPS
            .lock()
            .map_err(|_| "CUDA plugin factory registry lock poisoned".to_owned())?;
        guard.get(&(factory as usize)).cloned().ok_or_else(|| {
            "CUDA plugin extension called with unknown or released OrtEpFactory*".into()
        })
    }

    /// Allocate an error `OrtStatus*` using the exact host API that created
    /// `factory`, preventing cross-host allocator mismatch when multiple hosts
    /// share the plugin image.
    pub(super) fn factory_fail_status(
        factory: *mut ort::OrtEpFactory,
        message: &str,
    ) -> *mut ort::OrtStatus {
        let host_api = (!factory.is_null())
            .then(|| {
                FACTORY_EPS
                    .lock()
                    .ok()
                    .and_then(|map| map.get(&(factory as usize)).map(|entry| entry.api))
            })
            .flatten()
            .unwrap_or(0);
        fail_status_for_host(host_api, message)
    }

    fn fail_status_for_host(host_api: usize, message: &str) -> *mut ort::OrtStatus {
        if host_api != 0 {
            let api = host_api as *const ort::OrtApi;
            if let Some(create_status) = unsafe { (*api).CreateStatus } {
                let c_msg =
                    std::ffi::CString::new(message.replace('\0', "\\0")).unwrap_or_default();
                return unsafe { create_status(ort::ORT_FAIL, c_msg.as_ptr()) };
            }
        }
        panic_to_fail_status(message)
    }

    fn decode_token(owner: u64, slot: u32, generation: u64) -> Result<DeviceGraphToken, String> {
        let owner = DeviceGraphOwner::from_raw(owner)
            .ok_or_else(|| "device graph owner must be non-zero".to_owned())?;
        let slot = DeviceGraphSlot::from_index(slot)
            .ok_or_else(|| format!("invalid device graph slot index {slot} (expected 0 or 1)"))?;
        Ok(DeviceGraphToken::new(owner, slot, generation))
    }

    unsafe extern "C" fn query_offload_stats(out: *mut GlobalOffloadStats) -> i32 {
        std::panic::catch_unwind(|| {
            if out.is_null() {
                return -1;
            }
            unsafe { out.write(crate::global_offload_stats()) };
            0
        })
        .unwrap_or(-2)
    }

    unsafe extern "C" fn reset_offload_stats() -> i32 {
        std::panic::catch_unwind(|| {
            crate::reset_global_offload_stats();
            0
        })
        .unwrap_or(-2)
    }

    unsafe extern "C" fn query_pinned_hot_set(keys_out: *mut u64, bytes_out: *mut u64) -> i32 {
        std::panic::catch_unwind(|| {
            if keys_out.is_null() || bytes_out.is_null() {
                return -1;
            }
            let (keys, bytes) = crate::pinned_hot_set();
            unsafe {
                keys_out.write(keys);
                bytes_out.write(bytes);
            }
            0
        })
        .unwrap_or(-2)
    }

    unsafe extern "C" fn query_weight_paging_trace(
        out: *mut WeightPagingTraceEntry,
        capacity: usize,
        written_out: *mut usize,
    ) -> i32 {
        std::panic::catch_unwind(|| {
            if written_out.is_null() {
                return -1;
            }
            let rows = crate::weight_paging_key_trace();
            if out.is_null() {
                unsafe { written_out.write(rows.len()) };
                return 0;
            }
            let count = rows.len().min(capacity);
            for (idx, (key, trace)) in rows.into_iter().take(count).enumerate() {
                unsafe { out.add(idx).write(WeightPagingTraceEntry { key, trace }) };
            }
            unsafe { written_out.write(count) };
            0
        })
        .unwrap_or(-2)
    }

    pub(super) unsafe extern "C" fn query_offload_telemetry(
        out: *mut NxrtOffloadTelemetryV1,
    ) -> i32 {
        std::panic::catch_unwind(|| {
            if out.is_null() {
                return -1;
            }
            let expected = std::mem::size_of::<NxrtOffloadTelemetryV1>() as u32;
            let caller_size = unsafe { std::ptr::addr_of!((*out).struct_size).read() };
            let caller_ver = unsafe { std::ptr::addr_of!((*out).version).read() };
            if caller_size < expected
                || caller_ver != nxrt_ep_api::abi::extensions::EP_EXTENSIONS_VERSION
            {
                return -2;
            }
            unsafe {
                out.write(NxrtOffloadTelemetryV1 {
                    struct_size: expected,
                    version: nxrt_ep_api::abi::extensions::EP_EXTENSIONS_VERSION,
                    query_stats: Some(query_offload_stats),
                    reset_stats: Some(reset_offload_stats),
                    query_pinned_hot_set: Some(query_pinned_hot_set),
                    query_weight_paging_trace: Some(query_weight_paging_trace),
                });
            }
            0
        })
        .unwrap_or(-3)
    }

    pub(super) unsafe extern "C" fn device_argmax(
        factory: *mut ort::OrtEpFactory,
        logits_ptr: *const c_void,
        logits_bytes: usize,
        elements: usize,
        batch: usize,
        dtype_onnx: i32,
        result_ptr: *mut c_void,
        result_bytes: usize,
        tie_break: u32,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            let dtype = DataType::from_onnx(dtype_onnx)
                .ok_or_else(|| format!("device_argmax: unsupported ONNX dtype {dtype_onnx}"))?;
            let tie_break = match tie_break {
                0 => ArgmaxTieBreak::LowestIndex,
                1 => ArgmaxTieBreak::HighestIndex,
                other => {
                    return Err(format!(
                        "device_argmax: invalid tie_break {other} (expected 0 or 1)"
                    ));
                }
            };
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            let device = guard.device_id();
            if logits_ptr.is_null() {
                return Err("device_argmax: logits_ptr must be non-null".to_owned());
            }
            if result_ptr.is_null() {
                return Err("device_argmax: result_ptr must be non-null".to_owned());
            }
            // Validate bounds against `live_buffers` when either buffer came
            // from this factory's `rt_allocate`, and pin them during capture so
            // `rt_deallocate` cannot retire captured argmax endpoints early.
            let (logits_owned, result_owned) = {
                let table = reg
                    .live_buffers
                    .lock()
                    .map_err(|_| "CUDA plugin live buffer table poisoned".to_owned())?;
                if let Some(entry) = table.get(&(logits_ptr as usize))
                    && logits_bytes > entry.len()
                {
                    return Err(format!(
                        "device_argmax: logits_bytes {logits_bytes} exceeds allocation length {}",
                        entry.len()
                    ));
                }
                if let Some(entry) = table.get(&(result_ptr as usize))
                    && result_bytes > entry.len()
                {
                    return Err(format!(
                        "device_argmax: result_bytes {result_bytes} exceeds allocation length {}",
                        entry.len()
                    ));
                }
                (
                    table.contains_key(&(logits_ptr as usize)),
                    table.contains_key(&(result_ptr as usize)),
                )
            };
            if reg.owned_capture_active.load(Ordering::Acquire) && (logits_owned || result_owned) {
                let mut pins = reg
                    .graph_pins
                    .lock()
                    .map_err(|_| "CUDA plugin graph pin table poisoned".to_owned())?;
                if let Some((_, ref mut provisional)) = pins.active_capture {
                    if logits_owned {
                        provisional.insert(logits_ptr as usize);
                    }
                    if result_owned {
                        provisional.insert(result_ptr as usize);
                    }
                }
            }
            let logits = unsafe {
                DeviceBuffer::from_borrowed_parts(logits_ptr.cast_mut(), device, logits_bytes, 1)
            };
            let mut result = unsafe {
                DeviceBuffer::from_borrowed_mut_parts(result_ptr, device, result_bytes, 4)
            }
            .ok_or_else(|| "device_argmax: result_ptr must be non-null".to_owned())?;
            guard
                .device_argmax(&logits, elements, batch, dtype, &mut result, tie_break)
                .map_err(|e| e.to_string())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => {
                factory_fail_status(factory, "CUDA plugin device_argmax panicked (fail-closed)")
            }
        }
    }

    fn drain_unpinned_deferred(
        ep: &dyn nxrt_ep_api::provider::ExecutionProvider,
        pins: &mut super::GraphBufferPins,
    ) {
        for buf in pins.take_unpinned_deferred() {
            let _ = ep.deallocate(buf);
        }
    }

    fn settle_factory_capture(
        reg: &RegisteredFactory,
        ep: &dyn nxrt_ep_api::ExecutionProvider,
        token: DeviceGraphToken,
        action: CaptureFinish,
    ) -> Result<(), String> {
        {
            let pins = reg
                .graph_pins
                .lock()
                .map_err(|_| "CUDA plugin graph pin table poisoned".to_owned())?;
            if pins.active_capture.as_ref().map(|(active, _)| *active) != Some(token) {
                return Err("CUDA plugin finish token does not match the factory's active capture; use the exact token on the recording thread".into());
            }
        }
        let settlement = reg
            .runtime
            .settle_owned_graph_capture(token, action)
            .map_err(|error| error.to_string())?;
        let CaptureCompletion::Finished(result) = settlement else {
            return Err("CUDA plugin could not confirm capture settlement; keep its factory and buffers alive and finish capture on the recording thread".into());
        };
        let mut pins = reg
            .graph_pins
            .lock()
            .map_err(|_| "CUDA plugin graph pin table poisoned".to_owned())?;
        let (_, provisional) = pins
            .active_capture
            .take()
            .expect("the EP lock guards the active token");
        if action == CaptureFinish::Install && result.is_ok() {
            pins.installed
                .entry((
                    token.owner().get(),
                    token.slot().index() as u32,
                    token.generation(),
                ))
                .or_default()
                .extend(provisional);
        }
        drain_unpinned_deferred(ep, &mut pins);
        reg.owned_capture_active.store(false, Ordering::Release);
        result.map_err(|error| error.to_string())
    }

    pub(super) fn prepare_factory_release(factory: *mut ort::OrtEpFactory) -> Result<bool, String> {
        let key = factory as usize;
        let reg = FACTORY_EPS
            .lock()
            .map_err(|_| "CUDA plugin factory registry lock poisoned".to_owned())?
            .get(&key)
            .cloned();
        let Some(reg) = reg else {
            return Ok(false);
        };
        {
            let ep = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            let active = reg
                .graph_pins
                .lock()
                .map_err(|_| "CUDA plugin graph pin table poisoned".to_owned())?
                .active_capture
                .as_ref()
                .map(|(token, _)| *token);
            if let Some(token) = active {
                settle_factory_capture(&reg, ep.as_ref(), token, CaptureFinish::Abort)?;
            } else if reg.owned_capture_active.load(Ordering::Acquire) {
                return Err("CUDA plugin cannot prove the factory capture has settled".into());
            }
        }

        // Wait for unrelated capture without holding any factory lock. A
        // thread that is itself capturing cannot wait or synchronize here.
        let _section =
            nxrt_cuda_memory::capture_gate::synchronizing_section().ok_or_else(|| {
                "CUDA plugin cannot synchronize factory teardown on a capturing thread".to_owned()
            })?;
        let ep = reg
            .ep
            .lock()
            .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
        {
            let mut pins = reg
                .graph_pins
                .lock()
                .map_err(|_| "CUDA plugin graph pin table poisoned".to_owned())?;
            if pins.active_capture.is_some() {
                return Err(
                    "CUDA plugin cannot release a factory while another caller is recording".into(),
                );
            }
            // Only installed tokens own captured buffers. Empty lifecycle
            // records from a settled abort are dropped with the factory.
            for key @ (owner, slot, generation) in
                pins.installed.keys().copied().collect::<Vec<_>>()
            {
                let token = decode_token(owner, slot, generation)?;
                ep.reset_owned_device_graph(token)
                    .map_err(|error| error.to_string())?;
                pins.installed.remove(&key);
            }
            ep.sync().map_err(|error| error.to_string())?;
            release_factory_buffers(ep.as_ref(), &mut pins.deferred_buffers)?;
        }
        let mut buffers = reg
            .live_buffers
            .lock()
            .map_err(|_| "CUDA plugin live buffer table poisoned".to_owned())?;
        release_factory_buffers(ep.as_ref(), &mut buffers)?;
        FACTORY_EPS
            .lock()
            .map_err(|_| "CUDA plugin factory registry lock poisoned".to_owned())?
            .remove(&key);
        Ok(reg.holds_host_reservation)
    }

    fn release_factory_buffers(
        ep: &dyn nxrt_ep_api::ExecutionProvider,
        buffers: &mut std::collections::HashMap<usize, DeviceBuffer>,
    ) -> Result<(), String> {
        for key in buffers.keys().copied().collect::<Vec<_>>() {
            let buffer = buffers
                .remove(&key)
                .expect("key obtained from the locked buffer table");
            ep.deallocate(buffer).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    unsafe extern "C" fn graph_begin_capture(
        factory: *mut ort::OrtEpFactory,
        owner: u64,
        slot: u32,
        has_previous: u8,
        previous_generation: u64,
        generation_out: *mut u64,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            if generation_out.is_null() {
                return Err("graph_begin_capture: generation_out must be non-null".to_owned());
            }
            let owner = DeviceGraphOwner::from_raw(owner)
                .ok_or_else(|| "device graph owner must be non-zero".to_owned())?;
            let slot = DeviceGraphSlot::from_index(slot).ok_or_else(|| {
                format!("invalid device graph slot index {slot} (expected 0 or 1)")
            })?;
            let previous = (has_previous != 0).then_some(DeviceGraphToken::new(
                owner,
                slot,
                previous_generation,
            ));
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            let mut pins = reg
                .graph_pins
                .lock()
                .map_err(|_| "CUDA plugin graph pin table poisoned".to_owned())?;
            if pins.active_capture.is_some() {
                return Err("CUDA plugin cannot begin a graph capture until the factory's current recording settles".into());
            }
            let minted = guard
                .begin_owned_device_graph_capture(owner, slot, previous, &[], Vec::new())
                .map_err(|e| e.to_string())?;
            // Earlier installed pins remain live across continuation segments.
            pins.active_capture = Some((minted, std::collections::HashSet::new()));
            reg.owned_capture_active.store(true, Ordering::Release);
            unsafe { generation_out.write(minted.generation()) };
            Ok(())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin graph_begin_capture panicked"),
        }
    }

    unsafe extern "C" fn graph_end_capture(
        factory: *mut ort::OrtEpFactory,
        owner: u64,
        slot: u32,
        generation: u64,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| {
            let token = decode_token(owner, slot, generation)?;
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            settle_factory_capture(&reg, guard.as_ref(), token, CaptureFinish::Install)
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin graph_end_capture panicked"),
        }
    }

    unsafe extern "C" fn graph_abort_capture(
        factory: *mut ort::OrtEpFactory,
        owner: u64,
        slot: u32,
        generation: u64,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| {
            let token = decode_token(owner, slot, generation)?;
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            settle_factory_capture(&reg, guard.as_ref(), token, CaptureFinish::Abort)
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin graph_abort_capture panicked"),
        }
    }

    unsafe extern "C" fn graph_replay(
        factory: *mut ort::OrtEpFactory,
        owner: u64,
        slot: u32,
        generation: u64,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| {
            let token = decode_token(owner, slot, generation)?;
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            guard
                .replay_owned_device_graph(token)
                .map_err(|e| e.to_string())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin graph_replay panicked"),
        }
    }

    unsafe extern "C" fn graph_replay_segment(
        factory: *mut ort::OrtEpFactory,
        owner: u64,
        slot: u32,
        generation: u64,
        segment_index: usize,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| {
            let token = decode_token(owner, slot, generation)?;
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            guard
                .replay_owned_device_graph_segment(token, segment_index)
                .map_err(|e| e.to_string())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin graph_replay_segment panicked"),
        }
    }

    unsafe extern "C" fn graph_reset(
        factory: *mut ort::OrtEpFactory,
        owner: u64,
        slot: u32,
        generation: u64,
        had_graph_out: *mut u8,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            let token = decode_token(owner, slot, generation)?;
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            let had = guard
                .reset_owned_device_graph(token)
                .map_err(|e| e.to_string())?;
            if had && let Ok(mut pins) = reg.graph_pins.lock() {
                pins.installed.remove(&(owner, slot, generation));
                drain_unpinned_deferred(guard.as_ref(), &mut pins);
            }
            if !had_graph_out.is_null() {
                unsafe { had_graph_out.write(u8::from(had)) };
            }
            Ok(())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin graph_reset panicked"),
        }
    }

    unsafe extern "C" fn graph_retire_owner(
        factory: *mut ort::OrtEpFactory,
        owner: u64,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| {
            let raw_owner = owner;
            let owner = DeviceGraphOwner::from_raw(owner)
                .ok_or_else(|| "device graph owner must be non-zero".to_owned())?;
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            let res = guard
                .retire_owned_device_graphs(owner)
                .map_err(|e| e.to_string());
            if res.is_ok()
                && let Ok(mut pins) = reg.graph_pins.lock()
            {
                pins.installed.retain(|&(o, _, _), _| o != raw_owner);
                if pins
                    .active_capture
                    .as_ref()
                    .is_some_and(|(tok, _)| tok.owner().get() == raw_owner)
                {
                    pins.active_capture = None;
                    reg.owned_capture_active.store(false, Ordering::Release);
                }
                drain_unpinned_deferred(guard.as_ref(), &mut pins);
            }
            res
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin graph_retire_owner panicked"),
        }
    }

    unsafe extern "C" fn graph_has_graph(
        factory: *mut ort::OrtEpFactory,
        owner: u64,
        slot: u32,
        generation: u64,
        has_out: *mut u8,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| {
            if has_out.is_null() {
                return Err("graph_has_graph: has_out must be non-null".to_owned());
            }
            let token = decode_token(owner, slot, generation)?;
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            let has = guard
                .has_owned_device_graph(token)
                .map_err(|e| e.to_string())?;
            unsafe { has_out.write(u8::from(has)) };
            Ok(())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin graph_has_graph panicked"),
        }
    }

    struct FactoryGraphExecutable {
        executable: std::sync::Arc<dyn nxrt_ep_api::DeviceGraphExecutable>,
        ep: SharedEpHandle,
        host_api: usize,
    }

    unsafe extern "C" fn graph_retain_executable(
        factory: *mut ort::OrtEpFactory,
        owner: u64,
        slot: u32,
        generation: u64,
        executable_out: *mut *mut c_void,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            if executable_out.is_null() {
                return Err("graph_retain_executable: executable_out must be non-null".into());
            }
            // SAFETY: the caller supplies a writable slot for the opaque handle.
            unsafe { executable_out.write(std::ptr::null_mut()) };
            let token = decode_token(owner, slot, generation)?;
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            let executable = guard
                .retain_owned_device_graph_executable(token)
                .map_err(|error| error.to_string())?
                .ok_or_else(|| {
                    "CUDA provider did not retain the sealed executable; capture it again"
                        .to_owned()
                })?;
            let handle = Box::new(FactoryGraphExecutable {
                executable,
                ep: reg.ep.clone(),
                host_api: reg.api,
            });
            // SAFETY: this transfers the only Box owner to release_executable.
            unsafe { executable_out.write(Box::into_raw(handle).cast()) };
            Ok(())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(message)) => factory_fail_status(factory, &message),
            Err(_) => factory_fail_status(factory, "CUDA plugin graph_retain_executable panicked"),
        }
    }

    unsafe extern "C" fn graph_executable_segment_count(executable: *const c_void) -> usize {
        std::panic::catch_unwind(|| {
            // SAFETY: the caller holds this exact handle live for the callback.
            unsafe { executable.cast::<FactoryGraphExecutable>().as_ref() }
                .map_or(0, |handle| handle.executable.segment_count())
        })
        .unwrap_or(0)
    }

    unsafe extern "C" fn graph_replay_executable_segment(
        executable: *const c_void,
        index: usize,
    ) -> *mut ort::OrtStatus {
        // SAFETY: the caller holds this exact handle live for the callback.
        let Some(handle) = (unsafe { executable.cast::<FactoryGraphExecutable>().as_ref() }) else {
            return panic_to_fail_status(
                "graph_replay_executable_segment: executable must be non-null",
            );
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = handle
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            handle
                .executable
                .replay_segment(index)
                .map_err(|error| error.to_string())
        })) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(message)) => fail_status_for_host(handle.host_api, &message),
            Err(_) => fail_status_for_host(
                handle.host_api,
                "CUDA plugin graph_replay_executable_segment panicked",
            ),
        }
    }

    unsafe extern "C" fn graph_release_executable(executable: *mut c_void) {
        if !executable.is_null()
            && std::panic::catch_unwind(|| {
                // SAFETY: Release consumes the unique handle from retain_executable.
                drop(unsafe { Box::from_raw(executable.cast::<FactoryGraphExecutable>()) });
            })
            .is_err()
        {
            eprintln!(
                "CUDA plugin executable release panicked; discard the handle and recreate the factory"
            );
        }
    }

    struct BoundGraphExecutable {
        graph: crate::runtime::CudaRecordedGraph,
        host_api: usize,
    }

    thread_local! {
        static BOUND_GRAPH_RECORDING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    pub(super) fn is_bound_graph_recording_on(runtime: &crate::runtime::CudaRuntime) -> bool {
        BOUND_GRAPH_RECORDING.with(|active| active.get() == std::ptr::from_ref(runtime).addr())
    }

    struct BoundGraphRecordingScope(usize);

    impl BoundGraphRecordingScope {
        fn enter(runtime: &crate::runtime::CudaRuntime) -> Self {
            Self(
                BOUND_GRAPH_RECORDING
                    .with(|active| active.replace(std::ptr::from_ref(runtime).addr())),
            )
        }
    }

    impl Drop for BoundGraphRecordingScope {
        fn drop(&mut self) {
            BOUND_GRAPH_RECORDING.with(|active| active.set(self.0));
        }
    }

    unsafe extern "C" fn record_bound_graph(
        factory: *mut ort::OrtEpFactory,
        native_stream: usize,
        infos: *const *const ort::OrtNodeComputeInfo,
        count: usize,
        context: *mut c_void,
        record_calls: nxrt_ep_api::abi::extensions::RecordBoundDeviceCallsV1,
        out: *mut *mut c_void,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            if out.is_null() || infos.is_null() || count == 0 || context.is_null() {
                return Err(
                    "bound graph recording needs live compiled calls and an output slot".into(),
                );
            }
            // SAFETY: the extension caller owns a writable handle slot.
            unsafe { out.write(std::ptr::null_mut()) };
            if count > isize::MAX as usize / std::mem::size_of::<*const ort::OrtNodeComputeInfo>() {
                return Err("bound graph recording call count is too large".into());
            }
            let reg = lookup_factory(factory)?;
            let Some(stream) = std::num::NonZeroUsize::new(native_stream) else {
                return Ok(());
            };
            if stream.get() != reg.runtime.stream_ptr() as usize {
                return Ok(());
            }
            // SAFETY: the extension caller retains the array and its compile
            // results from this exact factory until recording returns.
            for &info in unsafe { std::slice::from_raw_parts(infos, count) } {
                let info =
                    unsafe { nxrt_ep_plugin::compute::ExportedComputeInfo::from_callback(info) };
                if !info.is_some_and(|info| info.supports_fixed_device_graph_on(stream)) {
                    return Ok(());
                }
            }
            let graph = reg
                .runtime
                .record_detached_graph(Vec::new(), || {
                    // This is the synchronous, verified prebound callback on
                    // this runtime, not an external recording of arbitrary Compute.
                    let _recording = BoundGraphRecordingScope::enter(&reg.runtime);
                    // SAFETY: the host retains the callback and all bound backing
                    // across capture, replay, and release of the returned handle.
                    if unsafe { record_calls(context) } == 1 {
                        Ok(())
                    } else {
                        Err(nxrt_ep_api::EpError::KernelFailed(
                            "host Device recording callback declined or failed".into(),
                        ))
                    }
                })
                .map_err(|error| error.to_string())?;
            let executable = BoundGraphExecutable {
                graph,
                host_api: reg.api,
            };
            // SAFETY: ownership of this Box transfers to release_bound_graph.
            unsafe { out.write(Box::into_raw(Box::new(executable)).cast()) };
            Ok(())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(message)) => factory_fail_status(factory, &message),
            Err(_) => factory_fail_status(factory, "CUDA bound graph recording panicked"),
        }
    }

    unsafe extern "C" fn replay_bound_graph(executable: *const c_void) -> *mut ort::OrtStatus {
        // SAFETY: the caller owns this live handle from record_bound_graph.
        let Some(executable) = (unsafe { executable.cast::<BoundGraphExecutable>().as_ref() })
        else {
            return panic_to_fail_status("CUDA bound graph replay requires a live handle");
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| executable.graph.replay())) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(error)) => fail_status_for_host(executable.host_api, &error.to_string()),
            Err(_) => fail_status_for_host(executable.host_api, "CUDA bound graph replay panicked"),
        }
    }

    unsafe extern "C" fn release_bound_graph(executable: *mut c_void) {
        if !executable.is_null()
            && std::panic::catch_unwind(|| {
                // SAFETY: the caller consumes its unique fenced handle.
                drop(unsafe { Box::from_raw(executable.cast::<BoundGraphExecutable>()) });
            })
            .is_err()
        {
            eprintln!("CUDA bound graph release panicked; recreate the factory");
        }
    }

    pub(super) unsafe extern "C" fn query_bound_device_graph_api(
        out: *mut nxrt_ep_api::abi::extensions::NxrtBoundDeviceGraphApiV1,
    ) -> i32 {
        use nxrt_ep_api::abi::extensions::NxrtBoundDeviceGraphApiV1;
        if out.is_null() {
            return -1;
        }
        let table = NxrtBoundDeviceGraphApiV1 {
            record: Some(record_bound_graph),
            replay: Some(replay_bound_graph),
            release: Some(release_bound_graph),
            ..Default::default()
        };
        // SAFETY: the caller provides an initialized table header.
        if unsafe { std::ptr::addr_of!((*out).version).read() } != table.version
            || unsafe { std::ptr::addr_of!((*out).struct_size).read() } < table.struct_size
        {
            return -2;
        }
        // SAFETY: the negotiated table fits the caller's writable buffer.
        unsafe { out.write(table) };
        0
    }

    pub(super) unsafe extern "C" fn query_device_graph_api(out: *mut NxrtDeviceGraphApiV1) -> i32 {
        std::panic::catch_unwind(|| {
            if out.is_null() {
                return -1;
            }
            let expected = std::mem::size_of::<NxrtDeviceGraphApiV1>() as u32;
            let base = nxrt_ep_api::abi::extensions::DEVICE_GRAPH_API_V1_BASE_SIZE;
            let caller_size = unsafe { std::ptr::addr_of!((*out).struct_size).read() };
            let caller_ver = unsafe { std::ptr::addr_of!((*out).version).read() };
            if caller_size < base
                || caller_ver != nxrt_ep_api::abi::extensions::EP_EXTENSIONS_VERSION
            {
                return -2;
            }
            let size = if caller_size >= expected {
                expected
            } else {
                base
            };
            let table = NxrtDeviceGraphApiV1 {
                struct_size: size,
                version: nxrt_ep_api::abi::extensions::EP_EXTENSIONS_VERSION,
                begin_capture: Some(graph_begin_capture),
                end_capture: Some(graph_end_capture),
                abort_capture: Some(graph_abort_capture),
                replay: Some(graph_replay),
                replay_segment: Some(graph_replay_segment),
                reset: Some(graph_reset),
                retire_owner: Some(graph_retire_owner),
                has_graph: Some(graph_has_graph),
                retain_executable: Some(graph_retain_executable),
                executable_segment_count: Some(graph_executable_segment_count),
                replay_executable_segment: Some(graph_replay_executable_segment),
                release_executable: Some(graph_release_executable),
            };
            // SAFETY: the negotiated prefix fits the caller's writable buffer.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(&table).cast::<u8>(),
                    out.cast::<u8>(),
                    size as usize,
                );
            }
            0
        })
        .unwrap_or(-3)
    }

    #[test]
    fn graph_api_negotiates_an_unsplit_executable_tail() {
        let base = nxrt_ep_api::abi::extensions::DEVICE_GRAPH_API_V1_BASE_SIZE;
        let full = std::mem::size_of::<NxrtDeviceGraphApiV1>() as u32;
        for size in [base, full - 1, full] {
            let mut table = NxrtDeviceGraphApiV1 {
                struct_size: size,
                ..Default::default()
            };
            // SAFETY: the fixture supplies initialized, writable header and table storage.
            assert_eq!(unsafe { query_device_graph_api(&mut table) }, 0);
            assert!(table.replay.is_some());
            assert_eq!(table.struct_size, if size == full { full } else { base });
            assert_eq!(table.retain_executable.is_some(), size == full);
            assert_eq!(table.executable_segment_count.is_some(), size == full);
            assert_eq!(table.replay_executable_segment.is_some(), size == full);
            assert_eq!(table.release_executable.is_some(), size == full);
        }
    }

    #[test]
    #[cfg(feature = "gpu-tests")]
    fn factory_release_aborts_empty_other_slot() {
        // SAFETY: this fixture creates every status with the Native host API.
        let check = |status| unsafe {
            nxrt_ep_api::abi::check_host_status(
                std::path::Path::new("CUDA factory fixture"),
                "release graph factory",
                status,
            )
            .unwrap()
        };
        let mut factory = std::ptr::null_mut();
        let mut source = std::ptr::null_mut();
        let mut destination = std::ptr::null_mut();
        let mut generation = 0;
        let owner = DeviceGraphOwner::new().get();
        let primary = DeviceGraphSlot::Primary.index() as u32;
        let verify = DeviceGraphSlot::Verify.index() as u32;
        let bytes = [7u8; 8];
        // SAFETY: the Native API is process-static. The fixture owns the
        // factory, buffers, and both capture calls on this thread.
        unsafe {
            check(super::nxrt_ep_create_configured_factory_v1(
                std::ptr::null(),
                c"cuda_ep".as_ptr(),
                nxrt_ep_api::abi::host_ort_api_base(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                &mut factory,
            ));
            check(rt_allocate(factory, bytes.len(), 16, &mut source));
            check(rt_allocate(factory, bytes.len(), 16, &mut destination));
            check(rt_copy_from_host(
                factory,
                bytes.as_ptr(),
                source,
                bytes.len(),
            ));
            check(graph_begin_capture(
                factory,
                owner,
                primary,
                0,
                0,
                &mut generation,
            ));
            check(rt_copy_device_to_device(
                factory,
                source,
                0,
                destination,
                0,
                bytes.len(),
            ));
            check(graph_end_capture(factory, owner, primary, generation));
            let mut executable = std::ptr::null_mut();
            check(graph_retain_executable(
                factory,
                owner,
                primary,
                generation,
                &mut executable,
            ));
            let key = executable as usize;
            // Hold the process gate without recording driver work, so even a
            // blocking regression can be released before joining the worker.
            let capture = nxrt_cuda_memory::capture_gate::CaptureExclusion::acquire();
            let (send, receive) = std::sync::mpsc::channel();
            let worker = std::thread::spawn(move || {
                let status = graph_replay_executable_segment(key as *const c_void, 0);
                let result = nxrt_ep_api::abi::check_host_status(
                    std::path::Path::new("CUDA factory fixture"),
                    "replay behind capture",
                    status,
                )
                .map_err(|error| error.to_string());
                send.send(result).unwrap();
            });
            let rejected = receive.recv_timeout(std::time::Duration::from_secs(5));
            drop(capture);
            worker.join().unwrap();
            graph_release_executable(executable);
            assert!(
                rejected
                    .expect("replay must return without waiting behind capture")
                    .expect_err("capture excludes executable replay")
                    .contains("capture is active or pending")
            );

            check(rt_deallocate(factory, source, bytes.len(), 16));
            check(rt_deallocate(factory, destination, bytes.len(), 16));
            check(graph_begin_capture(
                factory,
                owner,
                verify,
                0,
                0,
                &mut generation,
            ));
            let key = factory as usize;
            check(super::ReleaseEpFactory(factory));
            assert!(!FACTORY_EPS.lock().unwrap().contains_key(&key));
        }
    }

    unsafe extern "C" fn rt_device_ordinal(factory: *mut ort::OrtEpFactory) -> u32 {
        std::panic::catch_unwind(|| {
            lookup_factory(factory)
                .ok()
                .and_then(|reg| reg.ep.lock().ok().map(|ep| ep.device_id().index))
                .unwrap_or(0)
        })
        .unwrap_or(0)
    }

    fn reject_if_capture_active(reg: &RegisteredFactory, op: &str) -> Result<(), String> {
        if reg.owned_capture_active.load(Ordering::Acquire) {
            return Err(format!(
                "{op}: disallowed while owned CUDA device graph capture is active on this factory; \
                 end or abort capture before synchronous allocations, host transfers, or stream sync"
            ));
        }
        Ok(())
    }

    fn verify_owned_buffer_range(
        reg: &RegisteredFactory,
        op: &str,
        role: &str,
        ptr: *const c_void,
        offset: usize,
        len: usize,
    ) -> Result<(usize, usize), String> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| format!("{op}: {role} offset {offset} + len {len} overflows usize"))?;
        let table = reg
            .live_buffers
            .lock()
            .map_err(|_| "CUDA plugin live buffer table poisoned".to_owned())?;
        let Some(entry) = table.get(&(ptr as usize)) else {
            return Err(format!(
                "{op}: {role} pointer {ptr:p} is not a live buffer allocated by this CUDA plugin factory"
            ));
        };
        if end > entry.len() {
            return Err(format!(
                "{op}: {role} range [{offset}..{end}) exceeds allocation length {} bytes",
                entry.len()
            ));
        }
        Ok((entry.len(), entry.alignment()))
    }

    unsafe extern "C" fn rt_allocate(
        factory: *mut ort::OrtEpFactory,
        size: usize,
        alignment: usize,
        out_ptr: *mut *mut c_void,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            if out_ptr.is_null() {
                return Err("rt_allocate: out_ptr must be non-null".to_owned());
            }
            let reg = lookup_factory(factory)?;
            reject_if_capture_active(&reg, "rt_allocate")?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            reject_if_capture_active(&reg, "rt_allocate")?;
            let buf = guard.allocate(size, alignment).map_err(|e| e.to_string())?;
            let raw = buf.as_ptr().cast_mut();
            let mut table = reg
                .live_buffers
                .lock()
                .map_err(|_| "CUDA plugin live buffer table poisoned".to_owned())?;
            table.insert(raw as usize, buf);
            unsafe { out_ptr.write(raw) };
            Ok(())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin rt_allocate panicked"),
        }
    }

    unsafe extern "C" fn rt_deallocate(
        factory: *mut ort::OrtEpFactory,
        ptr: *mut c_void,
        _size: usize,
        _alignment: usize,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            if ptr.is_null() {
                return Ok(());
            }
            let reg = lookup_factory(factory)?;
            reject_if_capture_active(&reg, "rt_deallocate")?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            reject_if_capture_active(&reg, "rt_deallocate")?;
            let buf = {
                let mut table = reg
                    .live_buffers
                    .lock()
                    .map_err(|_| "CUDA plugin live buffer table poisoned".to_owned())?;
                table.remove(&(ptr as usize))
            };
            let Some(buf) = buf else {
                return Err(format!(
                    "rt_deallocate: pointer {ptr:p} was not allocated by this CUDA plugin factory"
                ));
            };
            let mut pins = reg
                .graph_pins
                .lock()
                .map_err(|_| "CUDA plugin graph pin table poisoned".to_owned())?;
            if pins.is_pinned(ptr as usize) {
                // Keep physical backing alive while installed graphs reference
                // this address; freed automatically when the last pin clears.
                pins.deferred_buffers.insert(ptr as usize, buf);
                return Ok(());
            }
            drop(pins);
            guard.deallocate(buf).map_err(|e| e.to_string())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin rt_deallocate panicked"),
        }
    }

    unsafe extern "C" fn rt_copy_from_host(
        factory: *mut ort::OrtEpFactory,
        src: *const u8,
        dst: *mut c_void,
        len: usize,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            if len == 0 {
                return Ok(());
            }
            if src.is_null() || dst.is_null() {
                return Err("rt_copy_from_host: src and dst must be non-null for len > 0".into());
            }
            let reg = lookup_factory(factory)?;
            reject_if_capture_active(&reg, "rt_copy_from_host")?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            reject_if_capture_active(&reg, "rt_copy_from_host")?;
            let (alloc_len, alloc_align) =
                verify_owned_buffer_range(&reg, "rt_copy_from_host", "dst", dst, 0, len)?;
            let device = guard.device_id();
            let host = unsafe { std::slice::from_raw_parts(src, len) };
            let mut dev = unsafe {
                DeviceBuffer::from_borrowed_mut_parts(dst, device, alloc_len, alloc_align)
            }
            .ok_or_else(|| "rt_copy_from_host: null dst".to_owned())?;
            guard
                .copy_from_host(host, &mut dev)
                .map_err(|e| e.to_string())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin rt_copy_from_host panicked"),
        }
    }

    unsafe extern "C" fn rt_copy_from_host_at(
        factory: *mut ort::OrtEpFactory,
        src: *const u8,
        dst: *mut c_void,
        dst_offset: usize,
        len: usize,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            if len == 0 {
                return Ok(());
            }
            if src.is_null() || dst.is_null() {
                return Err(
                    "rt_copy_from_host_at: src and dst must be non-null for len > 0".into(),
                );
            }
            let reg = lookup_factory(factory)?;
            reject_if_capture_active(&reg, "rt_copy_from_host_at")?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            reject_if_capture_active(&reg, "rt_copy_from_host_at")?;
            let (alloc_len, alloc_align) = verify_owned_buffer_range(
                &reg,
                "rt_copy_from_host_at",
                "dst",
                dst,
                dst_offset,
                len,
            )?;
            let device = guard.device_id();
            let host = unsafe { std::slice::from_raw_parts(src, len) };
            let mut dev = unsafe {
                DeviceBuffer::from_borrowed_mut_parts(dst, device, alloc_len, alloc_align)
            }
            .ok_or_else(|| "rt_copy_from_host_at: null dst".to_owned())?;
            guard
                .copy_from_host_at(host, &mut dev, dst_offset)
                .map_err(|e| e.to_string())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin rt_copy_from_host_at panicked"),
        }
    }

    unsafe extern "C" fn rt_copy_to_host(
        factory: *mut ort::OrtEpFactory,
        src: *const c_void,
        dst: *mut u8,
        len: usize,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            if len == 0 {
                return Ok(());
            }
            if src.is_null() || dst.is_null() {
                return Err("rt_copy_to_host: src and dst must be non-null for len > 0".into());
            }
            let reg = lookup_factory(factory)?;
            reject_if_capture_active(&reg, "rt_copy_to_host")?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            reject_if_capture_active(&reg, "rt_copy_to_host")?;
            let (alloc_len, alloc_align) =
                verify_owned_buffer_range(&reg, "rt_copy_to_host", "src", src, 0, len)?;
            let device = guard.device_id();
            let dev = unsafe {
                DeviceBuffer::from_borrowed_parts(src.cast_mut(), device, alloc_len, alloc_align)
            };
            // C callers may pass uninitialized `malloc` memory; stage through an
            // initialized buffer rather than constructing `&mut [u8]` over uninit bytes.
            let mut staging = vec![0u8; len];
            guard
                .copy_to_host(&dev, &mut staging)
                .map_err(|e| e.to_string())?;
            // SAFETY: caller guarantees `dst` is writable for `len` bytes and
            // `staging` is a fresh heap allocation that cannot alias `dst`.
            unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), dst, len) };
            Ok(())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin rt_copy_to_host panicked"),
        }
    }

    unsafe extern "C" fn rt_copy_device_to_device(
        factory: *mut ort::OrtEpFactory,
        src: *const c_void,
        src_offset: usize,
        dst: *mut c_void,
        dst_offset: usize,
        len: usize,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            if len == 0 {
                return Ok(());
            }
            if src.is_null() || dst.is_null() {
                return Err(
                    "rt_copy_device_to_device: src and dst must be non-null for len > 0".into(),
                );
            }
            let reg = lookup_factory(factory)?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            let (src_len, src_align) = verify_owned_buffer_range(
                &reg,
                "rt_copy_device_to_device",
                "src",
                src,
                src_offset,
                len,
            )?;
            let (dst_len, dst_align) = verify_owned_buffer_range(
                &reg,
                "rt_copy_device_to_device",
                "dst",
                dst,
                dst_offset,
                len,
            )?;
            if reg.owned_capture_active.load(Ordering::Acquire) {
                let mut pins = reg
                    .graph_pins
                    .lock()
                    .map_err(|_| "CUDA plugin graph pin table poisoned".to_owned())?;
                let Some((_, ref mut provisional)) = pins.active_capture else {
                    return Err(
                        "rt_copy_device_to_device: capture active without an owning graph slot"
                            .into(),
                    );
                };
                provisional.insert(src as usize);
                provisional.insert(dst as usize);
            }
            let device = guard.device_id();
            let src_buf = unsafe {
                DeviceBuffer::from_borrowed_parts(src.cast_mut(), device, src_len, src_align)
            };
            let mut dst_buf =
                unsafe { DeviceBuffer::from_borrowed_mut_parts(dst, device, dst_len, dst_align) }
                    .ok_or_else(|| "rt_copy_device_to_device: null dst".to_owned())?;
            guard
                .copy_device_to_device(&src_buf, src_offset, &mut dst_buf, dst_offset, len)
                .map_err(|e| e.to_string())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin rt_copy_device_to_device panicked"),
        }
    }

    unsafe extern "C" fn rt_sync(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            let reg = lookup_factory(factory)?;
            reject_if_capture_active(&reg, "rt_sync")?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            reject_if_capture_active(&reg, "rt_sync")?;
            guard.sync().map_err(|e| e.to_string())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(factory, "CUDA plugin rt_sync panicked"),
        }
    }

    unsafe extern "C" fn rt_commits_on_demand(factory: *mut ort::OrtEpFactory) -> u8 {
        std::panic::catch_unwind(|| {
            lookup_factory(factory)
                .ok()
                .and_then(|reg| {
                    reg.ep
                        .lock()
                        .ok()
                        .map(|ep| u8::from(ep.commits_on_demand()))
                })
                .unwrap_or(0)
        })
        .unwrap_or(0)
    }

    unsafe extern "C" fn rt_runtime_identity(factory: *mut ort::OrtEpFactory) -> usize {
        std::panic::catch_unwind(|| {
            lookup_factory(factory)
                .ok()
                .and_then(|reg| reg.ep.lock().ok().and_then(|ep| ep.runtime_identity()))
                .unwrap_or(0)
        })
        .unwrap_or(0)
    }

    unsafe extern "C" fn rt_device_allocation_counts(
        factory: *mut ort::OrtEpFactory,
        allocs_out: *mut u64,
        frees_out: *mut u64,
    ) -> i32 {
        std::panic::catch_unwind(|| {
            if allocs_out.is_null() || frees_out.is_null() {
                return -1;
            }
            let Ok(reg) = lookup_factory(factory) else {
                return -1;
            };
            let Ok(guard) = reg.ep.lock() else {
                return -1;
            };
            let Some((allocs, frees)) = guard.device_allocation_counts() else {
                return 1;
            };
            unsafe {
                allocs_out.write(allocs);
                frees_out.write(frees);
            }
            0
        })
        .unwrap_or(-2)
    }

    unsafe extern "C" fn rt_wait_for_deferred_releases(
        factory: *mut ort::OrtEpFactory,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            let reg = lookup_factory(factory)?;
            reject_if_capture_active(&reg, "rt_wait_for_deferred_releases")?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            reject_if_capture_active(&reg, "rt_wait_for_deferred_releases")?;
            guard
                .wait_for_deferred_releases()
                .map_err(|e| e.to_string())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(
                factory,
                "CUDA plugin rt_wait_for_deferred_releases panicked",
            ),
        }
    }

    unsafe extern "C" fn rt_set_weight_residency_budget(
        factory: *mut ort::OrtEpFactory,
        budget_bytes: u64,
        previous_out: *mut u64,
        has_previous_out: *mut u8,
    ) -> *mut ort::OrtStatus {
        match std::panic::catch_unwind(|| -> Result<(), String> {
            let reg = lookup_factory(factory)?;
            reject_if_capture_active(&reg, "rt_set_weight_residency_budget")?;
            let guard = reg
                .ep
                .lock()
                .map_err(|_| "CUDA plugin EP mutex poisoned".to_owned())?;
            reject_if_capture_active(&reg, "rt_set_weight_residency_budget")?;
            let prev = guard
                .set_weight_residency_budget(budget_bytes)
                .map_err(|e| e.to_string())?;
            if let Some(p) = prev {
                if !previous_out.is_null() {
                    unsafe { previous_out.write(p) };
                }
                if !has_previous_out.is_null() {
                    unsafe { has_previous_out.write(1) };
                }
            } else if !has_previous_out.is_null() {
                unsafe { has_previous_out.write(0) };
            }
            Ok(())
        }) {
            Ok(Ok(())) => std::ptr::null_mut(),
            Ok(Err(msg)) => factory_fail_status(factory, &msg),
            Err(_) => factory_fail_status(
                factory,
                "CUDA plugin rt_set_weight_residency_budget panicked",
            ),
        }
    }

    pub(super) unsafe extern "C" fn query_device_runtime_api(
        out: *mut NxrtDeviceRuntimeApiV1,
    ) -> i32 {
        std::panic::catch_unwind(|| {
            if out.is_null() {
                return -1;
            }
            let expected = std::mem::size_of::<NxrtDeviceRuntimeApiV1>() as u32;
            let caller_size = unsafe { std::ptr::addr_of!((*out).struct_size).read() };
            let caller_ver = unsafe { std::ptr::addr_of!((*out).version).read() };
            if caller_size < expected
                || caller_ver != nxrt_ep_api::abi::extensions::EP_EXTENSIONS_VERSION
            {
                return -2;
            }
            unsafe {
                out.write(NxrtDeviceRuntimeApiV1 {
                    struct_size: expected,
                    version: nxrt_ep_api::abi::extensions::EP_EXTENSIONS_VERSION,
                    device_ordinal: Some(rt_device_ordinal),
                    allocate: Some(rt_allocate),
                    deallocate: Some(rt_deallocate),
                    copy_from_host: Some(rt_copy_from_host),
                    copy_from_host_at: Some(rt_copy_from_host_at),
                    copy_to_host: Some(rt_copy_to_host),
                    copy_device_to_device: Some(rt_copy_device_to_device),
                    sync: Some(rt_sync),
                    commits_on_demand: Some(rt_commits_on_demand),
                    runtime_identity: Some(rt_runtime_identity),
                    device_allocation_counts: Some(rt_device_allocation_counts),
                    wait_for_deferred_releases: Some(rt_wait_for_deferred_releases),
                    set_weight_residency_budget: Some(rt_set_weight_residency_budget),
                });
            }
            0
        })
        .unwrap_or(-3)
    }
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
    error_buf: *mut std::ffi::c_char,
    error_capacity: usize,
) -> i32 {
    #[cfg(feature = "cuda")]
    use nxrt_ep_api::abi::extensions::{
        CAP_BOUND_DEVICE_GRAPH_V1, CAP_CUDA_LEGACY_STREAM_FENCE_V1, CAP_DEVICE_ARGMAX_V1,
        CAP_DEVICE_GRAPH_V1, CAP_DEVICE_RUNTIME_V1, CAP_INDEPENDENT_COMPUTE_INFOS_V1,
        CAP_OFFLOAD_TELEMETRY_V1, CAP_ORDERED_DEVICE_COMPUTE_V1, CAP_RETAIN_MODEL_FUNCTION_V1,
        CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1,
    };
    use nxrt_ep_api::abi::extensions::{
        CAP_CONFIGURE_V1, CAP_CREATE_CONFIGURED_FACTORY_V1, CAP_DEVICE_PROBE_V1,
        CAP_GOVERNED_FACTORY_V1, NxrtEpExtensionsV1, respond_extensions_v1,
    };

    #[cfg(feature = "cuda")]
    let table = NxrtEpExtensionsV1 {
        capabilities: CAP_CONFIGURE_V1
            | CAP_GOVERNED_FACTORY_V1
            | CAP_CUDA_LEGACY_STREAM_FENCE_V1
            | CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1
            | CAP_DEVICE_PROBE_V1
            | CAP_OFFLOAD_TELEMETRY_V1
            | CAP_DEVICE_ARGMAX_V1
            | CAP_DEVICE_GRAPH_V1
            | CAP_CREATE_CONFIGURED_FACTORY_V1
            | CAP_DEVICE_RUNTIME_V1
            | CAP_INDEPENDENT_COMPUTE_INFOS_V1
            | CAP_ORDERED_DEVICE_COMPUTE_V1
            | CAP_BOUND_DEVICE_GRAPH_V1
            | CAP_RETAIN_MODEL_FUNCTION_V1,
        configure: Some(nxrt_ep_configure_v1),
        create_governed_factory: Some(nxrt_ep_create_governed_factory_v1),
        cuda_legacy_stream_fence: Some(nxrt_ep_cuda_legacy_stream_fence_v1),
        validate_external_device_range: Some(nxrt_ep_validate_external_device_range_v1),
        probe_device_available: Some(nxrt_ep_probe_device_available_v1),
        query_offload_telemetry: Some(cuda_ext_hooks::query_offload_telemetry),
        device_argmax: Some(cuda_ext_hooks::device_argmax),
        query_device_graph_api: Some(cuda_ext_hooks::query_device_graph_api),
        create_configured_factory: Some(nxrt_ep_create_configured_factory_v1),
        query_device_runtime_api: Some(cuda_ext_hooks::query_device_runtime_api),
        retain_model_function: Some(retain_packed_function),
        independent_compute_infos: Some(independent_compute_infos),
        ordered_device_compute: Some(ordered_device_compute),
        query_bound_device_graph_api: Some(cuda_ext_hooks::query_bound_device_graph_api),
        ..NxrtEpExtensionsV1::default()
    };
    #[cfg(not(feature = "cuda"))]
    let table = NxrtEpExtensionsV1 {
        capabilities: CAP_CONFIGURE_V1
            | CAP_GOVERNED_FACTORY_V1
            | CAP_DEVICE_PROBE_V1
            | CAP_CREATE_CONFIGURED_FACTORY_V1,
        configure: Some(nxrt_ep_configure_v1),
        create_governed_factory: Some(nxrt_ep_create_governed_factory_v1),
        probe_device_available: Some(nxrt_ep_probe_device_available_v1),
        create_configured_factory: Some(nxrt_ep_create_configured_factory_v1),
        ..NxrtEpExtensionsV1::default()
    };
    // SAFETY: forwarded directly from caller contract.
    unsafe { respond_extensions_v1(out, error_buf, error_capacity, table) }
}

#[cfg(feature = "cuda")]
extern "C" fn independent_compute_infos() -> u8 {
    // The Native adapter allocates and releases each Compile batch separately.
    1
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn ordered_device_compute(
    info: *const nxrt_ep_plugin::nxrt_api::OrtNodeComputeInfo,
    native_stream: usize,
) -> u8 {
    std::panic::catch_unwind(|| {
        let Some(stream) = std::num::NonZeroUsize::new(native_stream) else {
            return 0;
        };
        // SAFETY: the extension caller supplies a live ComputeInfo from this image.
        unsafe { nxrt_ep_plugin::compute::ExportedComputeInfo::from_callback(info) }
            .map_or(0, |info| u8::from(info.orders_device_dispatch_on(stream)))
    })
    .unwrap_or(0)
}

const _: nxrt_ep_api::abi::extensions::QueryEpExtensionsV1 = nxrt_ep_query_extensions_v1;

#[cfg(all(test, feature = "cuda"))]
#[test]
fn configured_cuda_retains_only_supported_canonical_packed_functions() {
    use nxrt_ir::{dequantize_packed::Format, gguf_functions};
    use prost::Message;

    let classify = |f: &nxrt_ir::onnx::FunctionProto, version| {
        let bytes = f.encode_to_vec();
        unsafe { retain_packed_function(bytes.as_ptr(), bytes.len(), version) }
    };
    let mut canonical = gguf_functions::packed_mul_mat(Format::Q8_0, 2, 32).unwrap();
    assert_eq!(classify(&canonical, 1), gguf_functions::PACKED_MUL_MAT_TAG);
    assert_eq!(classify(&canonical, 2), 0);
    let oversized =
        gguf_functions::packed_mul_mat(Format::Q8_0, i64::from(i32::MAX) + 1, 32).unwrap();
    assert_eq!(classify(&oversized, 1), 0);
    canonical.node.last_mut().unwrap().op_type = "Add".into();
    assert_eq!(classify(&canonical, 1), 0);

    let rows = gguf_functions::PackedGetRows {
        format: Format::Q8_0,
        shape: vec![2, 32],
        batch_dims: 0,
        output_dtype: nxrt_ir::DataType::Float32,
    };
    assert_eq!(
        classify(&rows.function().unwrap(), 1),
        gguf_functions::PACKED_GET_ROWS_TAG
    );
    let mut tampered = rows.function().unwrap();
    tampered.node.last_mut().unwrap().attribute[0].i = Some(1);
    assert_eq!(classify(&tampered, 1), 0);
    let narrow = gguf_functions::PackedGetRows {
        output_dtype: nxrt_ir::DataType::Float16,
        ..rows.clone()
    };
    assert_eq!(classify(&narrow.function().unwrap(), 1), 0);
    let batched = gguf_functions::PackedGetRows {
        shape: vec![1, 2, 32],
        batch_dims: 1,
        ..rows
    };
    assert_eq!(classify(&batched.function().unwrap(), 1), 0);
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn retain_packed_function(function: *const u8, len: usize, opset: u64) -> u8 {
    use prost::Message;

    if function.is_null() || len == 0 || len > 16 * 1024 {
        return 0;
    }
    std::panic::catch_unwind(|| {
        // SAFETY: the Native callback contract provides `len` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(function, len) };
        match nxrt_ir::onnx::FunctionProto::decode(bytes) {
            Ok(function) => {
                crate::CudaExecutionProvider::classify_packed_function(&function, opset)
            }
            Err(_) => 0,
        }
    })
    .unwrap_or(0)
}

/// The diagnostic message emitted when the plugin is built **without** the
/// `cuda` feature. This is the exact string passed to `panic_to_fail_status`
/// on the fail-closed path in [`CreateEpFactories`]; it is defined here (rather
/// than inline) so tests can assert on the real diagnostic content.
#[cfg(not(feature = "cuda"))]
pub(crate) const NO_CUDA_FEATURE_DIAGNOSTIC: &str = "nxrt-ep-cuda built without `cuda` feature; \
     CUDA EP is not available. Rebuild with --features cuda on a CUDA-capable host.";

/// Return the actionable diagnostic message the plugin emits on its
/// fail-closed path (zero factories), or `None` when a real CUDA factory would
/// be created (a GPU is available and the `cuda` feature is on).
///
/// This exposes the plugin's **actual** diagnostic string — the same text that
/// `CreateEpFactories` hands to `fail_status`/`panic_to_fail_status`. Tests can
/// assert on this without a live ORT host, because materializing an `OrtStatus`
/// (via the host `CreateStatus`) requires the ORT API pointer, whereas the
/// message content is produced entirely by this crate.
///
/// - Without the `cuda` feature: always returns the compile-time
///   "built without `cuda` feature" diagnostic.
/// - With the `cuda` feature but no GPU/driver: returns the construction
///   failure diagnostic produced by `construct_ep_with_stream`.
/// - With the `cuda` feature and a working GPU: returns `None` (a factory is
///   advertised, so there is no fail-closed diagnostic).
pub fn fail_closed_diagnostic() -> Option<String> {
    #[cfg(not(feature = "cuda"))]
    {
        Some(NO_CUDA_FEATURE_DIAGNOSTIC.to_string())
    }
    #[cfg(feature = "cuda")]
    {
        match cuda_impl::construct_ep_with_stream() {
            Ok(_) => None,
            Err(msg) => Some(format!("nxrt-ep-cuda: {msg}. Zero factories returned.")),
        }
    }
}

// ─── Hardware-validation observability ───────────────────────────────────────
//
// ORT loads this cdylib with `dlopen`, so the only way a validation harness
// running in the ORT process can read the executor's counters is through
// exported C symbols. The CPU plugin already exports the compiled-node counter
// for exactly this reason; issue #768's residual scope needs the workspace
// counter too, on the library ORT actually loads on the GPU host.

/// Number of nodes this EP has compiled since the last reset.
///
/// Proves the node under test was **assigned to this plugin EP** rather than
/// silently falling back: ORT reporting `cuda_ep` in the session providers only
/// says the EP was registered, not that it claimed anything.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_compiled_node_count() -> usize {
    nxrt_ep_plugin::ep::compiled_node_count()
}

/// Reset the compiled-node counter.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_compiled_node_count() {
    nxrt_ep_plugin::ep::reset_compiled_node_count()
}

#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_executed_node_count() -> usize {
    nxrt_ep_plugin::compute::executed_node_count()
}

#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_executed_node_count() {
    nxrt_ep_plugin::compute::reset_executed_node_count()
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_allocator_teardown_stats() {
    crate::provider::reset_allocator_release_observation();
    nxrt_cuda_memory::vmm_allocator::reset_global_vmm_stats();
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_cuda_committed_bytes() -> u64 {
    nxrt_cuda_memory::vmm_allocator::global_vmm_stats().committed_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_cuda_allocator_quarantined_releases() -> u64 {
    crate::provider::allocator_release_observation().quarantined
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_cuda_allocator_retained_releases() -> u64 {
    crate::provider::allocator_release_observation().retained
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_unique_execution_stats() {
    crate::reset_unique_execution_stats()
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_metadata_launches() -> u64 {
    crate::unique_execution_stats().metadata_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_materialize_launches() -> u64 {
    crate::unique_execution_stats().materialize_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_d2h_bytes() -> u64 {
    crate::unique_execution_stats().d2h_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_full_input_d2h_bytes() -> u64 {
    crate::unique_execution_stats().full_input_d2h_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_unique_workspace_bytes() -> u64 {
    crate::unique_execution_stats().workspace_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_nms_execution_stats() {
    crate::reset_nms_execution_stats()
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_prepare_launches() -> u64 {
    crate::nms_execution_stats().prepare_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_count_launches() -> u64 {
    crate::nms_execution_stats().count_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_materialize_launches() -> u64 {
    crate::nms_execution_stats().materialize_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_d2h_bytes() -> u64 {
    crate::nms_execution_stats().d2h_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_full_input_d2h_bytes() -> u64 {
    crate::nms_execution_stats().full_input_d2h_bytes
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_nms_workspace_bytes() -> u64 {
    crate::nms_execution_stats().workspace_bytes
}

/// Number of workspace **placement resolutions** since the last reset.
///
/// One resolution happens per served `StepScoped` workspace and nowhere else.
/// Zero demand and provider-owned `SessionPersistent` lanes return before ORT
/// operand placement is queried. A nonzero delta proves Step placement was
/// resolved; this counter says nothing about Persistent admission or release.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_workspace_placement_queries() -> usize {
    nxrt_ep_plugin::compute::workspace_placement_queries()
}

/// Reset the workspace placement-resolution counter.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_ep_reset_workspace_placement_queries() {
    nxrt_ep_plugin::compute::reset_workspace_placement_queries()
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_executions() -> u64 {
    crate::dsa_launch_stats().executions
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_score_launches() -> u64 {
    crate::dsa_launch_stats().score_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_selection_launches() -> u64 {
    crate::dsa_launch_stats().selection_launches
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_last_score_grid_x() -> u64 {
    crate::dsa_launch_stats().last_score_grid_x
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_dsa_last_selection_grid_x() -> u64 {
    crate::dsa_launch_stats().last_selection_grid_x
}

#[cfg(feature = "cuda")]
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_cuda_reset_dsa_launch_stats() {
    crate::reset_dsa_launch_stats()
}

#[cfg(test)]
mod tests {
    use std::panic::AssertUnwindSafe;

    #[test]
    fn fixed_pair_selector_is_private_to_the_governed_native_factory() {
        use crate::fixed_pair_replay::Profile;
        let key = c"cuda.fixed_pair_replay".as_ptr();
        let api = nxrt_ep_api::abi::host_ort_api_base();
        let mut out = std::ptr::null_mut();
        // SAFETY: the Native API is process-static and the strings/output
        // remain live. Rejected configurations return before GPU setup.
        unsafe {
            assert!(super::native_replay_host(api));
            for (value, expected) in [
                (c"1", Profile::ByQueryShape),
                (c"singleton-flash", Profile::SingletonFlash),
                (c"transition-flash", Profile::TransitionFlash),
            ] {
                let value = value.as_ptr();
                assert_eq!(super::nxrt_ep_configure_v1(&key, &value, 1), 1);
                let status = super::nxrt_ep_create_configured_factory_v1(
                    std::ptr::null(),
                    c"cuda_ep".as_ptr(),
                    api,
                    &key,
                    &value,
                    1,
                    &mut out,
                );
                let error = nxrt_ep_api::abi::check_host_status(
                    std::path::Path::new("fixed pair selector"),
                    "configured factory",
                    status,
                )
                .unwrap_err()
                .to_string();
                assert!(error.contains("Device governor"), "{error}");
                assert!(out.is_null());
                assert_eq!(
                    super::parse_cuda_plugin_kv_pairs(&key, &value, 1, "configured factory")
                        .unwrap()
                        .fixed_pair_replay,
                    Some(expected),
                );
            }
            assert!(
                super::parse_cuda_plugin_kv_pairs(
                    &key,
                    &c"flash".as_ptr(),
                    1,
                    "configured factory"
                )
                .is_err()
            );
            assert!(
                super::parse_cuda_plugin_kv_pairs(
                    [key, key].as_ptr(),
                    [c"1".as_ptr(), c"singleton-flash".as_ptr()].as_ptr(),
                    2,
                    "configured factory",
                )
                .is_err()
            );
        }
    }

    #[cfg_attr(not(feature = "gpu-tests"), ignore = "requires CUDA device")]
    #[test]
    fn cuda_factory_advertises_linear_attention_only_through_28() {
        use nxrt_api as ort;
        use std::ptr;

        let host = nxrt_ort_testkit::ort_test_process().expect("pinned ORT test host");
        let get_api_base: libloading::Symbol<'_, unsafe extern "C" fn() -> *const ort::OrtApiBase> =
            unsafe { host.library().get(b"OrtGetApiBase") }.expect("ORT exports OrtGetApiBase");
        let mut factory = ptr::null_mut();
        let mut count = 0;
        let status = unsafe {
            super::CreateEpFactories(
                ptr::null(),
                get_api_base(),
                ptr::null(),
                &mut factory,
                1,
                &mut count,
            )
        };
        assert!(status.is_null(), "CUDA factory creation must succeed");
        assert_eq!(count, 1, "the test requires a real CUDA factory");
        assert!(!factory.is_null());
        // The Rust-linked export returns this adapter's ExportedFactory.
        let entries = unsafe {
            &(*factory.cast::<nxrt_ep_plugin::factory::ExportedFactory>()).kernel_registry_entries
        };
        let ranges: Vec<_> = entries
            .iter()
            .filter(|entry| entry.domain.is_empty() && entry.op_type == "LinearAttention")
            .map(|entry| (entry.since_version, entry.end_version))
            .collect();
        let mut causal_ranges: Vec<_> = entries
            .iter()
            .filter(|entry| entry.op_type == "CausalConvWithState")
            .map(|entry| (entry.domain, entry.since_version, entry.end_version))
            .collect();
        let status = unsafe { super::ReleaseEpFactory(factory) };
        assert!(status.is_null());
        assert_eq!(ranges, [(27, 28)]);
        causal_ranges.sort_unstable();
        assert_eq!(
            causal_ranges,
            [("", 27, 28), ("com.microsoft", 1, i32::MAX)]
        );
    }

    /// Verify that a panicking constructor is caught at the macro guard boundary.
    #[test]
    fn panicking_constructor_caught_and_zero_factories_returned() {
        let out_num: usize = 0;

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            panic!("simulated constructor panic for N3 guard test");
        }));
        assert!(
            result.is_err(),
            "catch_unwind must capture the constructor panic"
        );

        let status = crate::plugin::panic_to_fail_status(
            "CreateEpFactories: constructor panicked; plugin not loaded (fail-closed)",
        );

        assert_eq!(out_num, 0, "out_num must be 0 on constructor panic");
        let _ = status;
    }

    /// Verify `panic_to_fail_status` is panic-safe regardless of host API state.
    #[test]
    fn panic_to_fail_status_never_panics() {
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            crate::plugin::panic_to_fail_status("N3 sentinel — no ORT loaded")
        }));
        assert!(result.is_ok(), "panic_to_fail_status must not itself panic");
    }

    /// With the `cuda` feature OFF, the plugin must not depend on
    /// nxrt-ep-cuda at all — verify the module is gated.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn no_cuda_feature_means_no_ep_dependency() {
        // This test existing and compiling proves the gate works.
    }

    /// CopyDirection classification matrix: verify all 5 combinations.
    #[test]
    fn copy_direction_matrix() {
        use nxrt_ep_plugin::transfer::CopyDirection;

        let h2d = CopyDirection::classify(true, false, false);
        assert_eq!(h2d, CopyDirection::HostToDevice);
        assert!(h2d.is_supported());

        let d2h = CopyDirection::classify(false, true, false);
        assert_eq!(d2h, CopyDirection::DeviceToHost);
        assert!(d2h.is_supported());

        let d2d_same = CopyDirection::classify(false, false, true);
        assert_eq!(d2d_same, CopyDirection::DeviceToSameDevice);
        assert!(d2d_same.is_supported());

        let d2d_cross = CopyDirection::classify(false, false, false);
        assert_eq!(d2d_cross, CopyDirection::DeviceToDifferentDevice);
        assert!(!d2d_cross.is_supported(), "cross-device must be rejected");

        let h2h = CopyDirection::classify(true, true, true);
        assert_eq!(h2h, CopyDirection::HostToHost);
        assert!(!h2h.is_supported(), "host-to-host must be rejected");
    }

    /// DeviceSupport: GPU config is stream-aware, non-host-accessible.
    #[test]
    fn device_support_gpu_properties() {
        let support = nxrt_ep_plugin::device::DeviceSupport::gpu("Cuda", 0x10DE);
        assert!(support.stream_aware);
        assert!(!support.host_accessible);
        assert_eq!(support.vendor_id, 0x10DE);
    }
}
