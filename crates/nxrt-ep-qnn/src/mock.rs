//! Miri-sound C-ABI mock `QnnInterface_t` + `QnnSystemInterface_t` vtable and
//! comprehensive host-side unit tests for `nxrt-ep-qnn`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Arc, Mutex};

use crate::config::{QnnBackendKind, QnnConfig};
use crate::ffi::*;
use crate::loader::{QnnLibrary, QnnSystemLibrary};
use crate::runtime::QnnRuntime;

/// Observable telemetry recorded by the mock QNN C vtable for a single backend instance.
#[derive(Clone, Debug, Default)]
pub struct MockTelemetry {
    pub backend_created: usize,
    pub backend_freed: usize,
    pub device_created: usize,
    pub device_freed: usize,
    pub perf_power_config_created: usize,
    pub perf_power_config_set: usize,
    pub perf_power_config_destroyed: usize,
    pub last_dcvs_v3: Option<QnnHtpPerfInfrastructure_DcvsV3_t>,
    pub last_rpc_control_latency: Option<u32>,
    pub last_rpc_polling_time: Option<u32>,
    pub context_created: usize,
    pub context_freed: usize,
    pub htp_weight_sharing_flag_seen: Option<bool>,
    pub gpu_perf_hint_seen: Option<u32>,
    pub gpu_precision_seen: Option<u32>,
    pub htp_opt_level_seen: Option<f32>,
    pub context_tensors_created: usize,
    pub graph_tensors_created: usize,
    unsupported_context_weight_buffer: Option<usize>,
    first_graph_weight_buffer: Option<usize>,
    pub ops_validated: usize,
    pub ops_added: Vec<String>,
    pub graphs_finalized: usize,
    pub graphs_executed: usize,
    pub binaries_serialized: usize,
    pub contexts_from_binary: usize,
    pub graphs_retrieved: usize,
    pub mem_registered: usize,
    pub mem_deregistered: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct MockPolicy {
    backend_id: u32,
    reject_direct_quant_weight_matmul: bool,
    reject_lpbq_matmul: bool,
    reject_relu: bool,
    reject_context_tensors: bool,
    reject_float64_outputs: bool,
}

thread_local! {
    static NEXT_MOCK_HOOK: RefCell<Option<(Arc<Mutex<MockTelemetry>>, MockPolicy)>> = const { RefCell::new(None) };
}

struct MockTensorRecord {
    id: u32,
    name: String,
    tensor_type: Qnn_TensorType_t,
    data_type: Qnn_DataType_t,
    dims: Vec<u32>,
    quant_encoding: Qnn_QuantizationEncoding_t,
    scale_offset: Option<(f32, i32)>,
    block_size: Vec<u32>,
    block_scale_offsets: Vec<(f32, i32)>,
    static_bytes: Vec<u8>,
}

mod layout;

struct MockOpRecord {
    op_type: String,
    transpose_in0: bool,
    transpose_in1: bool,
    axis: u32,
    softmax_beta: f32,
    // Exactly one of axes, perm or split_index, determined by op_type.
    index_parameter: Vec<u32>,
    tile_multiples: Vec<u32>,
    slice_ranges: Vec<i32>,
    pad_amount: Vec<u32>,
    pad_scheme: Option<u32>,
    pad_value: f32,
    input_names: Vec<String>,
    output_names: Vec<String>,
}

struct MockGraph {
    name: String,
    context_ptr: *mut MockContext,
    tensors: HashMap<String, MockTensorRecord>,
    ops: Vec<MockOpRecord>,
    finalized: bool,
    next_tensor_id: u32,
}

struct MockContext {
    backend_ptr: *mut MockBackend,
    telemetry: Arc<Mutex<MockTelemetry>>,
    context_tensors: HashMap<String, MockTensorRecord>,
    graphs: HashMap<String, *mut MockGraph>,
    next_tensor_id: u32,
}

impl Drop for MockContext {
    fn drop(&mut self) {
        for (_, ptr) in self.graphs.drain() {
            if !ptr.is_null() {
                // SAFETY: each entry was created via `Box::into_raw(Box::new(MockGraph { .. }))`
                // and is freed exactly once when `MockContext` drops.
                let _ = unsafe { Box::from_raw(ptr) };
            }
        }
    }
}

struct MockBackend {
    telemetry: Arc<Mutex<MockTelemetry>>,
    policy: MockPolicy,
}

struct MockDevice {
    telemetry: Arc<Mutex<MockTelemetry>>,
}

struct MockMemHandle {
    telemetry: Arc<Mutex<MockTelemetry>>,
}

struct MockSystemContext {
    descriptors: Vec<Box<[crate::shared_context::OwnedQnnTensor]>>,
    io: Vec<Box<[Qnn_Tensor_t]>>,
    owned_strings: Vec<CString>,
    owned_graphs: Vec<QnnSystemContext_GraphInfo_t>,
    owned_info: Option<Box<QnnSystemContext_BinaryInfo_t>>,
}

const MOCK_ERR_INVALID_ARG: Qnn_ErrorHandle_t =
    QNN_COMMON_ERROR_INVALID_ARGUMENT as Qnn_ErrorHandle_t;
const MOCK_ERR_NOT_SUPPORTED: Qnn_ErrorHandle_t =
    QNN_COMMON_ERROR_NOT_SUPPORTED as Qnn_ErrorHandle_t;

// Static HTP perf infrastructure vtable wired to a thread-local/global-free mock.
static MOCK_PERF_INFRA: QnnHtpDevice_Infrastructure_t = QnnHtpDevice_Infrastructure_t {
    infraType: QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF,
    __bindgen_anon_1: _QnnDevice_Infrastructure_t__bindgen_ty_1 {
        perfInfra: QnnHtpDevice_PerfInfrastructure_t {
            createPowerConfigId: Some(mock_create_power_config_id),
            destroyPowerConfigId: Some(mock_destroy_power_config_id),
            setPowerConfig: Some(mock_set_power_config),
            setMemoryConfig: None,
        },
    },
};

thread_local! {
    static ACTIVE_PERF_TELEMETRY: RefCell<Option<Arc<Mutex<MockTelemetry>>>> = const { RefCell::new(None) };
}

unsafe extern "C" fn mock_create_power_config_id(
    _device_id: u32,
    _core_id: u32,
    out_id: *mut u32,
) -> Qnn_ErrorHandle_t {
    if out_id.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    unsafe { *out_id = 42 };
    ACTIVE_PERF_TELEMETRY.with(|cell| {
        if let Some(t) = cell.borrow().as_ref() {
            t.lock().unwrap().perf_power_config_created += 1;
        }
    });
    QNN_SUCCESS
}

unsafe extern "C" fn mock_destroy_power_config_id(_id: u32) -> Qnn_ErrorHandle_t {
    ACTIVE_PERF_TELEMETRY.with(|cell| {
        if let Some(t) = cell.borrow().as_ref() {
            t.lock().unwrap().perf_power_config_destroyed += 1;
        }
    });
    QNN_SUCCESS
}

unsafe extern "C" fn mock_set_power_config(
    _id: u32,
    configs: *mut *const QnnHtpPerfInfrastructure_PowerConfig_t,
) -> Qnn_ErrorHandle_t {
    if configs.is_null() {
        return QNN_SUCCESS;
    }
    ACTIVE_PERF_TELEMETRY.with(|cell| {
        if let Some(t) = cell.borrow().as_ref() {
            let mut guard = t.lock().unwrap();
            guard.perf_power_config_set += 1;
            let mut idx = 0usize;
            loop {
                let ptr = unsafe { *configs.add(idx) };
                if ptr.is_null() {
                    break;
                }
                let cfg = unsafe { *ptr };
                match cfg.option {
                    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3 => {
                        guard.last_dcvs_v3 = Some(unsafe { cfg.__bindgen_anon_1.dcvsV3Config });
                    }
                    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY => {
                        guard.last_rpc_control_latency =
                            Some(unsafe { cfg.__bindgen_anon_1.rpcControlLatencyConfig });
                    }
                    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME => {
                        guard.last_rpc_polling_time =
                            Some(unsafe { cfg.__bindgen_anon_1.rpcPollingTimeConfig });
                    }
                    _ => {}
                }
                idx += 1;
            }
        }
    });
    QNN_SUCCESS
}

unsafe extern "C" fn mock_backend_create(
    _logger: Qnn_LogHandle_t,
    _config: *mut *const QnnBackend_Config_t,
    out_backend: *mut Qnn_BackendHandle_t,
) -> Qnn_ErrorHandle_t {
    if out_backend.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let (telemetry, policy) = NEXT_MOCK_HOOK.with(|h| {
        h.borrow_mut().take().unwrap_or_else(|| {
            (
                Arc::new(Mutex::new(MockTelemetry::default())),
                MockPolicy {
                    backend_id: QNN_BACKEND_ID_HTP,
                    ..Default::default()
                },
            )
        })
    });
    telemetry.lock().unwrap().backend_created += 1;
    ACTIVE_PERF_TELEMETRY.with(|c| *c.borrow_mut() = Some(Arc::clone(&telemetry)));
    let boxed = Box::new(MockBackend { telemetry, policy });
    unsafe { *out_backend = Box::into_raw(boxed).cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_backend_free(backend: Qnn_BackendHandle_t) -> Qnn_ErrorHandle_t {
    if backend.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let boxed = unsafe { Box::from_raw(backend.cast::<MockBackend>()) };
    boxed.telemetry.lock().unwrap().backend_freed += 1;
    ACTIVE_PERF_TELEMETRY.with(|c| *c.borrow_mut() = None);
    drop(boxed);
    QNN_SUCCESS
}

unsafe extern "C" fn mock_backend_get_build_id(out_id: *mut *const c_char) -> Qnn_ErrorHandle_t {
    if out_id.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    unsafe { *out_id = c"qairt-mock-2.53.0".as_ptr() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_device_create(
    _logger: Qnn_LogHandle_t,
    _config: *mut *const QnnDevice_Config_t,
    out_device: *mut Qnn_DeviceHandle_t,
) -> Qnn_ErrorHandle_t {
    if out_device.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let telemetry = ACTIVE_PERF_TELEMETRY.with(|c| {
        c.borrow()
            .clone()
            .unwrap_or_else(|| Arc::new(Mutex::new(MockTelemetry::default())))
    });
    telemetry.lock().unwrap().device_created += 1;
    let boxed = Box::new(MockDevice { telemetry });
    unsafe { *out_device = Box::into_raw(boxed).cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_device_free(device: Qnn_DeviceHandle_t) -> Qnn_ErrorHandle_t {
    if device.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let boxed = unsafe { Box::from_raw(device.cast::<MockDevice>()) };
    boxed.telemetry.lock().unwrap().device_freed += 1;
    drop(boxed);
    QNN_SUCCESS
}

unsafe extern "C" fn mock_device_get_infrastructure(
    out_infra: *const QnnDevice_Infrastructure_t,
) -> Qnn_ErrorHandle_t {
    if out_infra.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    unsafe {
        *out_infra.cast_mut() = (&MOCK_PERF_INFRA as *const QnnHtpDevice_Infrastructure_t)
            .cast_mut()
            .cast();
    }
    QNN_SUCCESS
}

unsafe extern "C" fn mock_backend_validate_op_config(
    backend: Qnn_BackendHandle_t,
    op_config: Qnn_OpConfig_t,
) -> Qnn_ErrorHandle_t {
    if backend.is_null() || op_config.version != QNN_OPCONFIG_VERSION_1 {
        return MOCK_ERR_INVALID_ARG;
    }
    let b = unsafe { &*backend.cast::<MockBackend>() };
    b.telemetry.lock().unwrap().ops_validated += 1;

    let v1 = unsafe { op_config.__bindgen_anon_1.v1 };
    if v1.typeName.is_null() || v1.packageName.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let op_type = unsafe { CStr::from_ptr(v1.typeName) }.to_string_lossy();
    let pkg = unsafe { CStr::from_ptr(v1.packageName) }.to_string_lossy();
    if pkg != QNN_OP_PACKAGE_NAME_QTI_AISW {
        return 3000; // QNN_OP_PACKAGE_ERROR
    }
    if b.policy.reject_relu && op_type == "Relu" {
        return 3001; // Validation failure
    }
    if b.policy.reject_float64_outputs && v1.numOfOutputs != 0 && !v1.outputTensors.is_null() {
        // SAFETY: the live V1 op config owns at least one output descriptor.
        let output = unsafe { (*v1.outputTensors).__bindgen_anon_1.v1 };
        if output.dataType == QNN_DATATYPE_FLOAT_64 {
            return 3001;
        }
    }
    if (b.policy.reject_direct_quant_weight_matmul || b.policy.reject_lpbq_matmul)
        && op_type == "MatMul"
        && v1.numOfInputs >= 2
        && !v1.inputTensors.is_null()
    {
        let rhs = unsafe { *v1.inputTensors.add(1) };
        let rhs = unsafe { rhs.__bindgen_anon_1.v1 };
        if (b.policy.reject_lpbq_matmul
            && rhs.quantizeParams.quantizationEncoding
                == QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION)
            || (b.policy.reject_direct_quant_weight_matmul
                && matches!(
                    rhs.dataType,
                    QNN_DATATYPE_SFIXED_POINT_4
                        | QNN_DATATYPE_UFIXED_POINT_4
                        | QNN_DATATYPE_SFIXED_POINT_8
                        | QNN_DATATYPE_UFIXED_POINT_8
                ))
        {
            return 3001;
        }
    }
    QNN_SUCCESS
}

unsafe extern "C" fn mock_context_create(
    backend: Qnn_BackendHandle_t,
    _device: Qnn_DeviceHandle_t,
    config: *mut *const QnnContext_Config_t,
    out_ctx: *mut Qnn_ContextHandle_t,
) -> Qnn_ErrorHandle_t {
    if backend.is_null() || out_ctx.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let b = unsafe { &*backend.cast::<MockBackend>() };
    {
        let mut t = b.telemetry.lock().unwrap();
        t.context_created += 1;
        if !config.is_null() {
            let mut i = 0usize;
            loop {
                let ptr = unsafe { *config.add(i) };
                if ptr.is_null() {
                    break;
                }
                let cfg = unsafe { *ptr };
                if cfg.option == QNN_CONTEXT_CONFIG_OPTION_CUSTOM {
                    let custom_ptr = unsafe { cfg.__bindgen_anon_1.customConfig };
                    if !custom_ptr.is_null() {
                        if b.policy.backend_id == QNN_BACKEND_ID_HTP {
                            let htp_cfg =
                                unsafe { *custom_ptr.cast::<QnnHtpContext_CustomConfig_t>() };
                            if htp_cfg.option
                                == QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED
                            {
                                t.htp_weight_sharing_flag_seen =
                                    Some(unsafe { htp_cfg.__bindgen_anon_1.weightSharingEnabled });
                            }
                        } else if b.policy.backend_id == QNN_BACKEND_ID_GPU {
                            let gpu_cfg =
                                unsafe { *custom_ptr.cast::<QnnGpuContext_CustomConfig_t>() };
                            if gpu_cfg.option == QNN_GPU_CONTEXT_CONFIG_OPTION_PERF_HINT {
                                t.gpu_perf_hint_seen =
                                    Some(unsafe { gpu_cfg.__bindgen_anon_1.perfHint });
                            }
                        }
                    }
                }
                i += 1;
            }
        }
    }
    let ctx = Box::new(MockContext {
        backend_ptr: backend.cast(),
        telemetry: Arc::clone(&b.telemetry),
        context_tensors: HashMap::new(),
        graphs: HashMap::new(),
        next_tensor_id: 1,
    });
    unsafe { *out_ctx = Box::into_raw(ctx).cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_context_free(
    context: Qnn_ContextHandle_t,
    _profile: Qnn_ProfileHandle_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { Box::from_raw(context.cast::<MockContext>()) };
    ctx.telemetry.lock().unwrap().context_freed += 1;
    drop(ctx);
    QNN_SUCCESS
}

mod graph;
use graph::*;

mod execution;
use execution::*;

mod ops;
use ops::*;

mod binary;
use binary::*;

unsafe extern "C" fn mock_context_get_binary_size(
    context: Qnn_ContextHandle_t,
    out_size: *mut Qnn_ContextBinarySize_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || out_size.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &*context.cast::<MockContext>() };
    let encoded = encode_mock_context(ctx);
    unsafe { *out_size = encoded.len() as u64 };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_context_get_binary(
    context: Qnn_ContextHandle_t,
    buf: *mut c_void,
    buf_size: Qnn_ContextBinarySize_t,
    out_written: *mut Qnn_ContextBinarySize_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || buf.is_null() || out_written.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &*context.cast::<MockContext>() };
    let encoded = encode_mock_context(ctx);
    if (encoded.len() as u64) > buf_size {
        return 5007; // QNN_CONTEXT_ERROR_GET_BINARY_FAILED
    }
    unsafe {
        std::ptr::copy_nonoverlapping(encoded.as_ptr(), buf.cast::<u8>(), encoded.len());
        *out_written = encoded.len() as u64;
    }
    ctx.telemetry.lock().unwrap().binaries_serialized += 1;
    QNN_SUCCESS
}

unsafe extern "C" fn mock_context_create_from_binary(
    backend: Qnn_BackendHandle_t,
    _device: Qnn_DeviceHandle_t,
    _config: *mut *const QnnContext_Config_t,
    buf: *const c_void,
    buf_size: Qnn_ContextBinarySize_t,
    out_ctx: *mut Qnn_ContextHandle_t,
    _profile: Qnn_ProfileHandle_t,
) -> Qnn_ErrorHandle_t {
    if backend.is_null() || buf.is_null() || out_ctx.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let b = unsafe { &*backend.cast::<MockBackend>() };
    let bytes = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), buf_size as usize) };
    let Some((backend_id, ctx_tensors, graphs)) = decode_mock_binary(bytes) else {
        return 5005; // QNN_CONTEXT_ERROR_CREATE_FROM_BINARY
    };
    // Model the vendor-side target check. The same semantic ONNX call
    // can be rebuilt on another backend, but its compiled binary cannot.
    if backend_id != b.policy.backend_id {
        return 5005;
    }
    b.telemetry.lock().unwrap().contexts_from_binary += 1;
    let ctx_ptr: *mut MockContext = Box::into_raw(Box::new(MockContext {
        backend_ptr: backend.cast(),
        telemetry: Arc::clone(&b.telemetry),
        context_tensors: ctx_tensors,
        graphs: HashMap::new(),
        next_tensor_id: 1,
    }));
    let ctx = unsafe { &mut *ctx_ptr };
    for (name, tensors, ops) in graphs {
        let gptr = Box::into_raw(Box::new(MockGraph {
            name: name.clone(),
            context_ptr: ctx_ptr,
            tensors,
            ops,
            finalized: true,
            next_tensor_id: 1000,
        }));
        ctx.graphs.insert(name, gptr);
    }
    unsafe { *out_ctx = ctx_ptr.cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_mem_register(
    context: Qnn_ContextHandle_t,
    descriptors: *const Qnn_MemDescriptor_t,
    num: u32,
    out_handles: *mut Qnn_MemHandle_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || descriptors.is_null() || out_handles.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &*context.cast::<MockContext>() };
    for i in 0..num as usize {
        ctx.telemetry.lock().unwrap().mem_registered += 1;
        let mh = Box::new(MockMemHandle {
            telemetry: Arc::clone(&ctx.telemetry),
        });
        unsafe { *out_handles.add(i) = Box::into_raw(mh).cast() };
    }
    QNN_SUCCESS
}

unsafe extern "C" fn mock_mem_deregister(
    handles: *const Qnn_MemHandle_t,
    num: u32,
) -> Qnn_ErrorHandle_t {
    if handles.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    for i in 0..num as usize {
        let h = unsafe { *handles.add(i) };
        if !h.is_null() {
            let boxed = unsafe { Box::from_raw(h.cast::<MockMemHandle>()) };
            boxed.telemetry.lock().unwrap().mem_deregistered += 1;
        }
    }
    QNN_SUCCESS
}

unsafe extern "C" fn mock_sys_ctx_create(
    out_handle: *mut QnnSystemContext_Handle_t,
) -> Qnn_ErrorHandle_t {
    if out_handle.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let sc = Box::new(MockSystemContext {
        descriptors: Vec::new(),
        io: Vec::new(),
        owned_strings: Vec::new(),
        owned_graphs: Vec::new(),
        owned_info: None,
    });
    unsafe { *out_handle = Box::into_raw(sc).cast() };
    QNN_SUCCESS
}

impl MockSystemContext {
    // QnnSystem owns the descriptors and their backing until contextFree.
    fn io_metadata(
        &mut self,
        tensors: &HashMap<String, MockTensorRecord>,
        kind: Option<Qnn_TensorType_t>,
    ) -> Option<(u32, *mut Qnn_Tensor_t)> {
        use crate::shared_context::{OwnedQnnTensor, QuantEncoding};
        let mut ports: Vec<_> = tensors
            .values()
            .filter(|t| kind.is_none_or(|role| t.tensor_type == role))
            .collect();
        ports.sort_unstable_by_key(|t| t.id);
        let mut owned = ports
            .into_iter()
            .map(|t| {
                let quant = match t.scale_offset {
                    Some((scale, offset)) => QuantEncoding::ScaleOffset { scale, offset },
                    None => QuantEncoding::None,
                };
                OwnedQnnTensor::new(
                    t.id,
                    &t.name,
                    t.tensor_type,
                    t.data_type,
                    &t.dims,
                    &quant,
                    None,
                )
            })
            .collect::<crate::error::Result<Vec<_>>>()
            .ok()?
            .into_boxed_slice();
        let mut raw: Box<[_]> = owned
            .iter_mut()
            .map(OwnedQnnTensor::to_raw_tensor)
            .collect();
        let result = (raw.len() as u32, raw.as_mut_ptr());
        self.descriptors.push(owned);
        self.io.push(raw);
        Some(result)
    }
}

unsafe extern "C" fn mock_sys_ctx_get_metadata(
    handle: QnnSystemContext_Handle_t,
    buf: *const c_void,
    buf_size: u64,
    out_info: *mut *const QnnSystemContext_BinaryInfo_t,
) -> Qnn_ErrorHandle_t {
    if handle.is_null() || buf.is_null() || out_info.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let sc = unsafe { &mut *handle.cast::<MockSystemContext>() };
    let bytes = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), buf_size as usize) };
    let Some((backend_id, ctx_tensors, graphs)) = decode_mock_binary(bytes) else {
        return 30010;
    };
    sc.owned_strings.clear();
    sc.owned_graphs.clear();
    sc.descriptors.clear();
    sc.io.clear();
    sc.owned_strings
        .push(CString::new("qairt-mock-2.53.0").unwrap());
    sc.owned_strings
        .push(CString::new("Snapdragon-X-Elite-Mock").unwrap());
    for (gname, _, _) in &graphs {
        sc.owned_strings.push(CString::new(gname.as_str()).unwrap());
    }
    let build_ptr = sc.owned_strings[0].as_ptr();
    let soc_ptr = sc.owned_strings[1].as_ptr();
    for (idx, (_, tensors, _)) in graphs.iter().enumerate() {
        let Some((ni, inputs)) = sc.io_metadata(tensors, Some(QNN_TENSOR_TYPE_APP_WRITE)) else {
            return MOCK_ERR_INVALID_ARG;
        };
        let Some((no, outputs)) = sc.io_metadata(tensors, Some(QNN_TENSOR_TYPE_APP_READ)) else {
            return MOCK_ERR_INVALID_ARG;
        };
        sc.owned_graphs.push(QnnSystemContext_GraphInfo_t {
            version: QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1,
            __bindgen_anon_1: QnnSystemContext_GraphInfo_t__bindgen_ty_1 {
                graphInfoV1: QnnSystemContext_GraphInfoV1_t {
                    graphName: sc.owned_strings[2 + idx].as_ptr(),
                    numGraphInputs: ni,
                    graphInputs: inputs,
                    numGraphOutputs: no,
                    graphOutputs: outputs,
                },
            },
        });
    }
    let Some((num_context_tensors, context_tensors)) = sc.io_metadata(&ctx_tensors, None) else {
        return MOCK_ERR_INVALID_ARG;
    };
    let zero_ver = Qnn_Version_t {
        major: 0,
        minor: 0,
        patch: 0,
    };
    let info = Box::new(QnnSystemContext_BinaryInfo_t {
        version: QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1,
        __bindgen_anon_1: QnnSystemContext_BinaryInfo_t__bindgen_ty_1 {
            contextBinaryInfoV1: QnnSystemContext_BinaryInfoV1_t {
                backendId: backend_id,
                buildId: build_ptr,
                coreApiVersion: Qnn_Version_t {
                    major: 2,
                    minor: 42,
                    patch: 0,
                },
                backendApiVersion: Qnn_Version_t {
                    major: 5,
                    minor: 53,
                    patch: 0,
                },
                socVersion: soc_ptr,
                hwInfoBlobVersion: zero_ver,
                contextBlobVersion: zero_ver,
                hwInfoBlobSize: 0,
                hwInfoBlob: std::ptr::null_mut(),
                contextBlobSize: buf_size,
                numContextTensors: num_context_tensors,
                contextTensors: context_tensors,
                numGraphs: sc.owned_graphs.len() as u32,
                graphs: sc.owned_graphs.as_mut_ptr(),
            },
        },
    });
    sc.owned_info = Some(info);
    let ptr: *const QnnSystemContext_BinaryInfo_t =
        sc.owned_info.as_deref().unwrap() as *const QnnSystemContext_BinaryInfo_t;
    unsafe { *out_info = ptr };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_sys_ctx_free(handle: QnnSystemContext_Handle_t) -> Qnn_ErrorHandle_t {
    if handle.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let _ = unsafe { Box::from_raw(handle.cast::<MockSystemContext>()) };
    QNN_SUCCESS
}

fn build_mock_interface(backend_id: u32, name: *const c_char) -> QnnInterface_t {
    QnnInterface_t {
        backendId: backend_id,
        providerName: name,
        apiVersion: Qnn_ApiVersion_t {
            coreApiVersion: Qnn_Version_t {
                major: 2,
                minor: 42,
                patch: 0,
            },
            backendApiVersion: Qnn_Version_t {
                major: 5,
                minor: 53,
                patch: 0,
            },
        },
        __bindgen_anon_1: QnnInterface_t__bindgen_ty_1 {
            v2_40: QnnInterfaceV2_t {
                backendCreate: Some(mock_backend_create),
                backendGetBuildId: Some(mock_backend_get_build_id),
                backendValidateOpConfig: Some(mock_backend_validate_op_config),
                backendFree: Some(mock_backend_free),
                contextCreate: Some(mock_context_create),
                contextGetBinarySize: Some(mock_context_get_binary_size),
                contextGetBinary: Some(mock_context_get_binary),
                contextCreateFromBinary: Some(mock_context_create_from_binary),
                contextFree: Some(mock_context_free),
                graphCreate: Some(mock_graph_create),
                graphAddNode: Some(mock_graph_add_node),
                graphFinalize: Some(mock_graph_finalize),
                graphRetrieve: Some(mock_graph_retrieve),
                graphExecute: Some(mock_graph_execute),
                tensorCreateContextTensor: Some(mock_tensor_create_context_tensor),
                tensorCreateGraphTensor: Some(mock_tensor_create_graph_tensor),
                memRegister: Some(mock_mem_register),
                memDeRegister: Some(mock_mem_deregister),
                deviceGetInfrastructure: Some(mock_device_get_infrastructure),
                deviceCreate: Some(mock_device_create),
                deviceFree: Some(mock_device_free),
                ..zeroed_interface_v2()
            },
        },
    }
}

fn build_mock_system_interface() -> QnnSystemInterface_t {
    QnnSystemInterface_t {
        backendId: 0,
        providerName: c"SYSTEM_QTI_AISW_MOCK".as_ptr(),
        systemApiVersion: Qnn_Version_t {
            major: 1,
            minor: 16,
            patch: 0,
        },
        __bindgen_anon_1: QnnSystemInterface_t__bindgen_ty_1 {
            v1_15: QnnSystemInterfaceV1_t {
                systemContextCreate: Some(mock_sys_ctx_create),
                systemContextGetMetaData: Some(mock_sys_ctx_get_metadata),
                systemContextFree: Some(mock_sys_ctx_free),
                ..zeroed_system_interface_v1()
            },
        },
    }
}

/// Build a Miri-sound mock [`QnnRuntime`] + [`MockTelemetry`] handle.
pub fn mock_runtime(
    config: QnnConfig,
    reject_direct_quant_weight_matmul: bool,
    reject_relu: bool,
    reject_context_tensors: bool,
) -> (Arc<QnnRuntime>, Arc<Mutex<MockTelemetry>>) {
    let policy = MockPolicy {
        backend_id: config.backend.expected_backend_id(),
        reject_direct_quant_weight_matmul,
        reject_relu,
        reject_context_tensors,
        ..Default::default()
    };
    mock_runtime_with_policy(config, policy)
}

pub fn mock_runtime_reject_lpbq_matmul(config: QnnConfig) -> Arc<QnnRuntime> {
    let policy = MockPolicy {
        backend_id: config.backend.expected_backend_id(),
        reject_lpbq_matmul: true,
        ..Default::default()
    };
    mock_runtime_with_policy(config, policy).0
}

fn mock_runtime_with_policy(
    config: QnnConfig,
    policy: MockPolicy,
) -> (Arc<QnnRuntime>, Arc<Mutex<MockTelemetry>>) {
    let telemetry = Arc::new(Mutex::new(MockTelemetry::default()));
    let name_ptr = match config.backend {
        QnnBackendKind::Htp => c"HTP_QTI_AISW_MOCK".as_ptr(),
        QnnBackendKind::Gpu => c"GPU_QTI_AISW_MOCK".as_ptr(),
    };
    NEXT_MOCK_HOOK.with(|h| *h.borrow_mut() = Some((Arc::clone(&telemetry), policy)));
    // SAFETY: mock C vtable uses static function pointers that remain valid for process life.
    let lib = unsafe {
        QnnLibrary::from_raw_interface(
            config.backend,
            build_mock_interface(policy.backend_id, name_ptr),
        )
    }
    .expect("valid mock QnnInterface_t");
    let sys = unsafe { QnnSystemLibrary::from_raw_interface(build_mock_system_interface()) };
    let rt = QnnRuntime::from_libraries(config, lib, Some(sys), None)
        .expect("mock QnnRuntime initialization");
    (rt, telemetry)
}

#[cfg(test)]
#[path = "../tests/common/constant_ml.rs"]
mod constant_ml;
#[cfg(test)]
#[path = "../tests/common/context_replay.rs"]
mod context_replay;
#[cfg(test)]
#[path = "../tests/common/large_label_encoder.rs"]
mod large_label_encoder;
#[cfg(test)]
#[path = "../tests/common/legacy_float64_tree.rs"]
mod legacy_float64_tree;
#[cfg(test)]
#[path = "../tests/common/tree_average.rs"]
mod tree_average;

#[cfg(test)]
mod tests;
