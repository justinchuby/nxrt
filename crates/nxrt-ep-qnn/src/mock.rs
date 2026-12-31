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

unsafe fn parse_raw_tensor(t: &Qnn_Tensor_t, assigned_id: u32) -> MockTensorRecord {
    let v1 = unsafe { t.__bindgen_anon_1.v1 };
    let name = if v1.name.is_null() {
        format!("unnamed_{assigned_id}")
    } else {
        unsafe { CStr::from_ptr(v1.name) }
            .to_string_lossy()
            .into_owned()
    };
    let dims = if v1.rank == 0 || v1.dimensions.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(v1.dimensions, v1.rank as usize) }.to_vec()
    };
    let static_bytes = if v1.type_ == QNN_TENSOR_TYPE_STATIC
        && v1.memType == QNN_TENSORMEMTYPE_RAW
        && !unsafe { v1.__bindgen_anon_1.clientBuf.data }.is_null()
        && unsafe { v1.__bindgen_anon_1.clientBuf.dataSize } > 0
    {
        let cb = unsafe { v1.__bindgen_anon_1.clientBuf };
        unsafe { std::slice::from_raw_parts(cb.data.cast::<u8>(), cb.dataSize as usize) }.to_vec()
    } else {
        Vec::new()
    };
    let mut scale_offset = None;
    let mut block_size = Vec::new();
    let mut block_scale_offsets = Vec::new();
    if v1.quantizeParams.encodingDefinition == QNN_DEFINITION_DEFINED {
        match v1.quantizeParams.quantizationEncoding {
            QNN_QUANTIZATION_ENCODING_SCALE_OFFSET => {
                let so = unsafe { v1.quantizeParams.__bindgen_anon_1.scaleOffsetEncoding };
                scale_offset = Some((so.scale, so.offset));
            }
            QNN_QUANTIZATION_ENCODING_BLOCK => {
                let be = unsafe { v1.quantizeParams.__bindgen_anon_1.blockEncoding };
                if !be.blockSize.is_null() && !dims.is_empty() {
                    block_size =
                        unsafe { std::slice::from_raw_parts(be.blockSize, dims.len()) }.to_vec();
                    let num_blocks: usize = dims
                        .iter()
                        .zip(block_size.iter())
                        .map(|(&d, &b)| (d as usize).div_ceil(b.max(1) as usize))
                        .product();
                    if !be.scaleOffset.is_null() && num_blocks > 0 {
                        let sl = unsafe { std::slice::from_raw_parts(be.scaleOffset, num_blocks) };
                        block_scale_offsets = sl.iter().map(|e| (e.scale, e.offset)).collect();
                    }
                }
            }
            QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION => {
                let bwe_ptr = unsafe { v1.quantizeParams.__bindgen_anon_1.blockwiseExpansion };
                if !bwe_ptr.is_null() && dims.len() == 2 {
                    let bwe = unsafe { *bwe_ptr };
                    let ch_count = if bwe.axis == 1 { dims[1] } else { dims[0] } as usize;
                    let nb = bwe.numBlocksPerAxis as usize;
                    if nb > 0
                        && !bwe.scaleOffsets.is_null()
                        && !unsafe { bwe.__bindgen_anon_1.blocksScale8 }.is_null()
                    {
                        let ch_so =
                            unsafe { std::slice::from_raw_parts(bwe.scaleOffsets, ch_count) };
                        let bs8 = unsafe {
                            std::slice::from_raw_parts(
                                bwe.__bindgen_anon_1.blocksScale8,
                                ch_count * nb,
                            )
                        };
                        if bwe.axis == 1 {
                            let d0 = dims[0] as usize;
                            let d1 = dims[1] as usize;
                            block_size = vec![(d0 / nb).max(1) as u32, 1];
                            block_scale_offsets = Vec::with_capacity(nb * d1);
                            for b in 0..nb {
                                for ch in 0..d1 {
                                    let eff = ch_so[ch].scale * f32::from(bs8[ch * nb + b]);
                                    block_scale_offsets.push((eff, ch_so[ch].offset));
                                }
                            }
                        } else {
                            let n = dims[0] as usize;
                            let k = dims[1] as usize;
                            block_size = vec![1, (k / nb).max(1) as u32];
                            block_scale_offsets = Vec::with_capacity(n * nb);
                            for ch in 0..n {
                                for b in 0..nb {
                                    let eff = ch_so[ch].scale * f32::from(bs8[ch * nb + b]);
                                    block_scale_offsets.push((eff, ch_so[ch].offset));
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    MockTensorRecord {
        id: assigned_id,
        name,
        tensor_type: v1.type_,
        data_type: v1.dataType,
        dims,
        quant_encoding: v1.quantizeParams.quantizationEncoding,
        scale_offset,
        block_size,
        block_scale_offsets,
        static_bytes,
    }
}

unsafe extern "C" fn mock_tensor_create_context_tensor(
    context: Qnn_ContextHandle_t,
    tensor: *mut Qnn_Tensor_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || tensor.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &mut *context.cast::<MockContext>() };
    let b = unsafe { &*ctx.backend_ptr };
    if b.policy.reject_context_tensors {
        // SAFETY: The caller supplied a live V1 static context tensor.
        let v1 = unsafe { (*tensor).__bindgen_anon_1.v1 };
        let buf = unsafe { v1.__bindgen_anon_1.clientBuf };
        ctx.telemetry
            .lock()
            .unwrap()
            .unsupported_context_weight_buffer = Some(buf.data.addr());
        return MOCK_ERR_NOT_SUPPORTED;
    }
    let id = ctx.next_tensor_id;
    ctx.next_tensor_id += 1;
    unsafe { (*tensor).__bindgen_anon_1.v1.id = id };
    let rec = unsafe { parse_raw_tensor(&*tensor, id) };
    ctx.context_tensors.insert(rec.name.clone(), rec);
    ctx.telemetry.lock().unwrap().context_tensors_created += 1;
    QNN_SUCCESS
}

unsafe extern "C" fn mock_tensor_create_graph_tensor(
    graph: Qnn_GraphHandle_t,
    tensor: *mut Qnn_Tensor_t,
) -> Qnn_ErrorHandle_t {
    if graph.is_null() || tensor.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let g = unsafe { &mut *graph.cast::<MockGraph>() };
    let ctx = unsafe { &*g.context_ptr };
    // SAFETY: The caller supplied a live V1 graph tensor.
    let v1 = unsafe { (*tensor).__bindgen_anon_1.v1 };
    if v1.type_ == QNN_TENSOR_TYPE_STATIC && v1.memType == QNN_TENSORMEMTYPE_RAW {
        let buf = unsafe { v1.__bindgen_anon_1.clientBuf };
        ctx.telemetry
            .lock()
            .unwrap()
            .first_graph_weight_buffer
            .get_or_insert(buf.data.addr());
    }
    let id = g.next_tensor_id;
    g.next_tensor_id += 1;
    unsafe { (*tensor).__bindgen_anon_1.v1.id = id };
    let rec = unsafe { parse_raw_tensor(&*tensor, id) };
    g.tensors.insert(rec.name.clone(), rec);
    ctx.telemetry.lock().unwrap().graph_tensors_created += 1;
    QNN_SUCCESS
}

unsafe extern "C" fn mock_graph_create(
    context: Qnn_ContextHandle_t,
    graph_name: *const c_char,
    config: *mut *const QnnGraph_Config_t,
    out_graph: *mut Qnn_GraphHandle_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || graph_name.is_null() || out_graph.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &mut *context.cast::<MockContext>() };
    let b = unsafe { &*ctx.backend_ptr };
    let name = unsafe { CStr::from_ptr(graph_name) }
        .to_string_lossy()
        .into_owned();
    if !config.is_null() {
        let mut t = ctx.telemetry.lock().unwrap();
        let mut i = 0usize;
        loop {
            let ptr = unsafe { *config.add(i) };
            if ptr.is_null() {
                break;
            }
            let cfg = unsafe { *ptr };
            if cfg.option == QNN_GRAPH_CONFIG_OPTION_CUSTOM {
                let cptr = unsafe { cfg.__bindgen_anon_1.customConfig };
                if !cptr.is_null() {
                    if b.policy.backend_id == QNN_BACKEND_ID_HTP {
                        let h = unsafe { *cptr.cast::<QnnHtpGraph_CustomConfig_t>() };
                        if h.option == QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION {
                            t.htp_opt_level_seen =
                                Some(unsafe { h.__bindgen_anon_1.optimizationOption.floatValue });
                        }
                    } else if b.policy.backend_id == QNN_BACKEND_ID_GPU {
                        let g = unsafe { *cptr.cast::<QnnGpuGraph_CustomConfig_t>() };
                        t.gpu_precision_seen = Some(g.precision);
                    }
                }
            }
            i += 1;
        }
    }

    let raw_ptr: *mut MockGraph = Box::into_raw(Box::new(MockGraph {
        name: name.clone(),
        context_ptr: context.cast(),
        tensors: HashMap::new(),
        ops: Vec::new(),
        finalized: false,
        next_tensor_id: 1000,
    }));
    ctx.graphs.insert(name, raw_ptr);
    unsafe { *out_graph = raw_ptr.cast() };
    QNN_SUCCESS
}

unsafe extern "C" fn mock_graph_add_node(
    graph: Qnn_GraphHandle_t,
    op_config: Qnn_OpConfig_t,
) -> Qnn_ErrorHandle_t {
    if graph.is_null() || op_config.version != QNN_OPCONFIG_VERSION_1 {
        return MOCK_ERR_INVALID_ARG;
    }
    let g = unsafe { &mut *graph.cast::<MockGraph>() };
    let ctx = unsafe { &*g.context_ptr };
    let v1 = unsafe { op_config.__bindgen_anon_1.v1 };
    let op_type = unsafe { CStr::from_ptr(v1.typeName) }
        .to_string_lossy()
        .into_owned();
    let mut transpose_in0 = false;
    let mut transpose_in1 = false;
    let mut axis = 0;
    let mut softmax_beta = 1.0;
    let mut index_parameter = Vec::new();
    let mut tile_multiples = Vec::new();
    let mut slice_ranges = Vec::new();
    let mut pad_amount = Vec::new();
    let mut pad_scheme = None;
    let mut pad_value = 0.0;
    if !v1.params.is_null() {
        for i in 0..v1.numOfParams as usize {
            let p = unsafe { *v1.params.add(i) };
            if p.name.is_null() {
                continue;
            }
            let pname = unsafe { CStr::from_ptr(p.name) }.to_string_lossy();
            if p.paramType == QNN_PARAMTYPE_SCALAR {
                let sc = unsafe { p.__bindgen_anon_1.scalarParam };
                if pname == "transpose_in0" {
                    transpose_in0 = unsafe { sc.__bindgen_anon_1.bool8Value } != 0;
                } else if pname == "transpose_in1" {
                    transpose_in1 = unsafe { sc.__bindgen_anon_1.bool8Value } != 0;
                } else if op_type == "Gather"
                    && pname == "axis"
                    && sc.dataType == QNN_DATATYPE_INT_32
                {
                    axis = unsafe { sc.__bindgen_anon_1.int32Value } as u32;
                } else if matches!(
                    op_type.as_str(),
                    "Softmax" | "Concat" | "Argmax" | "Argmin" | "Split"
                ) && pname == "axis"
                    && sc.dataType == QNN_DATATYPE_UINT_32
                {
                    axis = unsafe { sc.__bindgen_anon_1.uint32Value };
                } else if op_type == "Softmax"
                    && pname == "beta"
                    && sc.dataType == QNN_DATATYPE_FLOAT_32
                {
                    softmax_beta = unsafe { sc.__bindgen_anon_1.floatValue };
                } else if op_type == "Pad"
                    && pname == "scheme"
                    && sc.dataType == QNN_DATATYPE_UINT_32
                {
                    pad_scheme = Some(unsafe { sc.__bindgen_anon_1.uint32Value });
                } else if op_type == "Pad"
                    && pname == "pad_constant_value"
                    && sc.dataType == QNN_DATATYPE_FLOAT_32
                {
                    pad_value = unsafe { sc.__bindgen_anon_1.floatValue };
                }
            } else if p.paramType == QNN_PARAMTYPE_TENSOR
                && matches!(
                    (op_type.as_str(), pname.as_ref()),
                    ("ReduceMax" | "ReduceSum" | "ReduceMean", "axes")
                        | ("Transpose", "perm")
                        | ("Split", "split_index")
                        | ("Tile", "multiples")
                        | ("Pad", "pad_amount")
                        | ("StridedSlice", "ranges")
                )
            {
                let tensor = unsafe { p.__bindgen_anon_1.tensorParam };
                if tensor.version != QNN_TENSOR_VERSION_1 {
                    return MOCK_ERR_INVALID_ARG;
                }
                let tensor = unsafe { tensor.__bindgen_anon_1.v1 };
                let expected_dtype = if pname == "ranges" {
                    QNN_DATATYPE_INT_32
                } else {
                    QNN_DATATYPE_UINT_32
                };
                if tensor.dataType != expected_dtype || tensor.memType != QNN_TENSORMEMTYPE_RAW {
                    return MOCK_ERR_INVALID_ARG;
                }
                let buf = unsafe { tensor.__bindgen_anon_1.clientBuf };
                let len = buf.dataSize as usize;
                if buf.data.is_null() || !len.is_multiple_of(4) {
                    return MOCK_ERR_INVALID_ARG;
                }
                // SAFETY: QNN borrows the static parameter storage for this callback.
                let bytes = unsafe { std::slice::from_raw_parts(buf.data.cast::<u8>(), len) };
                let words = bytes
                    .chunks_exact(4)
                    .map(|x| u32::from_le_bytes(x.try_into().unwrap()));
                match pname.as_ref() {
                    "axes" | "perm" | "split_index" => index_parameter = words.collect(),
                    "multiples" => tile_multiples = words.collect(),
                    "pad_amount" => pad_amount = words.collect(),
                    "ranges" => slice_ranges = words.map(|w| w as i32).collect(),
                    _ => return MOCK_ERR_INVALID_ARG,
                }
            }
        }
    }
    let mut input_names = Vec::new();
    if !v1.inputTensors.is_null() {
        for i in 0..v1.numOfInputs as usize {
            let t = unsafe { *v1.inputTensors.add(i) };
            let tname = unsafe { CStr::from_ptr(t.__bindgen_anon_1.v1.name) }
                .to_string_lossy()
                .into_owned();
            input_names.push(tname);
        }
    }
    let mut output_names = Vec::new();
    if !v1.outputTensors.is_null() {
        for i in 0..v1.numOfOutputs as usize {
            let t = unsafe { *v1.outputTensors.add(i) };
            let tname = unsafe { CStr::from_ptr(t.__bindgen_anon_1.v1.name) }
                .to_string_lossy()
                .into_owned();
            output_names.push(tname);
        }
    }
    ctx.telemetry
        .lock()
        .unwrap()
        .ops_added
        .push(op_type.clone());
    g.ops.push(MockOpRecord {
        op_type,
        transpose_in0,
        transpose_in1,
        axis,
        softmax_beta,
        index_parameter,
        tile_multiples,
        slice_ranges,
        pad_amount,
        pad_scheme,
        pad_value,
        input_names,
        output_names,
    });
    QNN_SUCCESS
}

unsafe extern "C" fn mock_graph_finalize(
    graph: Qnn_GraphHandle_t,
    _profile: Qnn_ProfileHandle_t,
    _signal: Qnn_SignalHandle_t,
) -> Qnn_ErrorHandle_t {
    if graph.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let g = unsafe { &mut *graph.cast::<MockGraph>() };
    g.finalized = true;
    let ctx = unsafe { &*g.context_ptr };
    ctx.telemetry.lock().unwrap().graphs_finalized += 1;
    QNN_SUCCESS
}

unsafe extern "C" fn mock_graph_retrieve(
    context: Qnn_ContextHandle_t,
    graph_name: *const c_char,
    out_graph: *mut Qnn_GraphHandle_t,
) -> Qnn_ErrorHandle_t {
    if context.is_null() || graph_name.is_null() || out_graph.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &*context.cast::<MockContext>() };
    let name = unsafe { CStr::from_ptr(graph_name) }
        .to_string_lossy()
        .into_owned();
    let Some(&ptr) = ctx.graphs.get(&name) else {
        return 6002; // QNN_GRAPH_ERROR_GRAPH_DOES_NOT_EXIST
    };
    ctx.telemetry.lock().unwrap().graphs_retrieved += 1;
    unsafe { *out_graph = ptr.cast() };
    QNN_SUCCESS
}

fn read_f32_buf(bytes: &[u8], dt: Qnn_DataType_t, rec: Option<&MockTensorRecord>) -> Vec<f32> {
    match dt {
        QNN_DATATYPE_FLOAT_32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        QNN_DATATYPE_FLOAT_16 => bytes
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect(),
        QNN_DATATYPE_SFIXED_POINT_8 | QNN_DATATYPE_UFIXED_POINT_8 => {
            let rec = rec.expect("quantized tensor record");
            let numel: usize = rec.dims.iter().map(|&d| d as usize).product();
            let signed = dt == QNN_DATATYPE_SFIXED_POINT_8;
            let mut out = Vec::with_capacity(numel);
            let cols = *rec.dims.last().unwrap_or(&1) as usize;
            let b0 = *rec.block_size.first().unwrap_or(&1) as usize;
            let b1 = *rec.block_size.get(1).unwrap_or(&1) as usize;
            let nb1 = cols.div_ceil(b1.max(1));
            for (idx, &byte) in bytes.iter().take(numel).enumerate() {
                let q = if signed {
                    i32::from(byte as i8)
                } else {
                    i32::from(byte)
                };
                let (scale, offset) = if !rec.block_scale_offsets.is_empty() {
                    let r = idx / cols;
                    let c = idx % cols;
                    let bi = (r / b0.max(1)) * nb1 + (c / b1.max(1));
                    rec.block_scale_offsets[bi]
                } else {
                    rec.scale_offset.unwrap_or((1.0, 0))
                };
                out.push((q + offset) as f32 * scale);
            }
            out
        }
        QNN_DATATYPE_SFIXED_POINT_4 | QNN_DATATYPE_UFIXED_POINT_4 => {
            let rec = rec.expect("quantized tensor record");
            let numel: usize = rec.dims.iter().map(|&d| d as usize).product();
            let signed = dt == QNN_DATATYPE_SFIXED_POINT_4;
            let mut out = Vec::with_capacity(numel);
            let cols = *rec.dims.last().unwrap_or(&1) as usize;
            let b0 = *rec.block_size.first().unwrap_or(&1) as usize;
            let b1 = *rec.block_size.get(1).unwrap_or(&1) as usize;
            let nb1 = cols.div_ceil(b1.max(1));
            for idx in 0..numel {
                let byte = bytes[idx / 2];
                let raw = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let q = if signed && (raw & 0x08 != 0) {
                    i32::from(raw) - 16
                } else {
                    i32::from(raw)
                };
                let (scale, offset) = if !rec.block_scale_offsets.is_empty() {
                    let r = idx / cols;
                    let c = idx % cols;
                    let bi = (r / b0.max(1)) * nb1 + (c / b1.max(1));
                    rec.block_scale_offsets[bi]
                } else {
                    rec.scale_offset.unwrap_or((1.0, 0))
                };
                out.push((q + offset) as f32 * scale);
            }
            out
        }
        QNN_DATATYPE_UFIXED_POINT_16 => {
            let (scale, offset) = rec.and_then(|r| r.scale_offset).unwrap_or((1.0, 0));
            bytes
                .chunks_exact(2)
                .map(|c| {
                    let q = i32::from(u16::from_le_bytes(c.try_into().unwrap()));
                    (q + offset) as f32 * scale
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

fn write_f32_buf(vals: &[f32], dt: Qnn_DataType_t, rec: Option<&MockTensorRecord>) -> Vec<u8> {
    match dt {
        QNN_DATATYPE_FLOAT_32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        QNN_DATATYPE_FLOAT_16 => vals
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        QNN_DATATYPE_UFIXED_POINT_16 => {
            let (scale, offset) = rec.and_then(|r| r.scale_offset).unwrap_or((1.0, 0));
            vals.iter()
                .flat_map(|&v| {
                    let q = ((v / scale).round() as i32 - offset).clamp(0, u16::MAX as i32) as u16;
                    q.to_le_bytes()
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

unsafe extern "C" fn mock_graph_execute(
    graph: Qnn_GraphHandle_t,
    inputs: *const Qnn_Tensor_t,
    num_inputs: u32,
    outputs: *mut Qnn_Tensor_t,
    num_outputs: u32,
    _profile: Qnn_ProfileHandle_t,
    _signal: Qnn_SignalHandle_t,
) -> Qnn_ErrorHandle_t {
    if graph.is_null() {
        return MOCK_ERR_INVALID_ARG;
    }
    let g = unsafe { &*graph.cast::<MockGraph>() };
    if !g.finalized {
        return 6023; // QNN_GRAPH_ERROR_GRAPH_NOT_FINALIZED
    }
    let ctx = unsafe { &*g.context_ptr };
    ctx.telemetry.lock().unwrap().graphs_executed += 1;

    let mut values: HashMap<String, Vec<f32>> = HashMap::new();
    let mut wide_values: HashMap<String, Vec<f64>> = HashMap::new();
    let mut int_values: HashMap<String, Vec<i64>> = HashMap::new();
    let mut shapes: HashMap<String, Vec<u32>> = HashMap::new();

    let mut load = |name: &str, bytes: &[u8], dtype, dims: &[u32], rec| {
        if dtype == QNN_DATATYPE_FLOAT_64 {
            wide_values.insert(
                name.to_owned(),
                bytes
                    .chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            );
            shapes.insert(name.to_owned(), dims.to_vec());
            return;
        }
        let integers = match dtype {
            QNN_DATATYPE_BOOL_8 => Some(bytes.iter().map(|&byte| i64::from(byte != 0)).collect()),
            QNN_DATATYPE_INT_16 => Some(
                bytes
                    .chunks_exact(2)
                    .map(|c| i64::from(i16::from_le_bytes(c.try_into().unwrap())))
                    .collect(),
            ),
            QNN_DATATYPE_INT_32 => Some(
                bytes
                    .chunks_exact(4)
                    .map(|c| i64::from(i32::from_le_bytes(c.try_into().unwrap())))
                    .collect(),
            ),
            QNN_DATATYPE_UINT_32 => Some(
                bytes
                    .chunks_exact(4)
                    .map(|c| i64::from(u32::from_le_bytes(c.try_into().unwrap())))
                    .collect(),
            ),
            QNN_DATATYPE_INT_64 => Some(
                bytes
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            _ => None,
        };
        if let Some(integers) = integers {
            int_values.insert(name.to_owned(), integers);
        }
        values.insert(name.to_owned(), read_f32_buf(bytes, dtype, rec));
        shapes.insert(name.to_owned(), dims.to_vec());
    };
    // Load context static weights first, then graph static weights.
    for (name, rec) in ctx.context_tensors.iter().chain(&g.tensors) {
        if !rec.static_bytes.is_empty() {
            load(name, &rec.static_bytes, rec.data_type, &rec.dims, Some(rec));
        }
    }

    // Load runtime inputs.
    if !inputs.is_null() {
        for i in 0..num_inputs as usize {
            let t = unsafe { *inputs.add(i) };
            let v1 = unsafe { t.__bindgen_anon_1.v1 };
            let name = unsafe { CStr::from_ptr(v1.name) }
                .to_string_lossy()
                .into_owned();
            let cb = unsafe { v1.__bindgen_anon_1.clientBuf };
            let slice = if cb.data.is_null() || cb.dataSize == 0 {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(cb.data.cast::<u8>(), cb.dataSize as usize) }
            };
            let rec = g.tensors.get(&name);
            let dims = unsafe { std::slice::from_raw_parts(v1.dimensions, v1.rank as usize) };
            load(&name, slice, v1.dataType, dims, rec);
        }
    }

    let round = |dtype, value| {
        if dtype == QNN_DATATYPE_FLOAT_16 {
            half::f16::from_f32(value).to_f32()
        } else {
            value
        }
    };
    // Execute core ops in topological order.
    for op in &g.ops {
        match op.op_type.as_str() {
            "ElementWiseEqual"
            | "ElementWiseNotEqual"
            | "ElementWiseLess"
            | "ElementWiseLessEqual"
            | "ElementWiseGreater"
            | "ElementWiseGreaterEqual"
                if op.input_names.iter().all(|name| values.contains_key(name))
                    || op
                        .input_names
                        .iter()
                        .all(|name| int_values.contains_key(name))
                    || op
                        .input_names
                        .iter()
                        .all(|name| wide_values.contains_key(name)) =>
            {
                let a = &op.input_names[0];
                let b = &op.input_names[1];
                let output = &op.output_names[0];
                let dims = &g.tensors[output].dims;
                let input_dims = |name| {
                    g.tensors
                        .get(name)
                        .or_else(|| ctx.context_tensors.get(name))
                        .map(|r| r.dims.as_slice())
                };
                let (Some(a_dims), Some(b_dims), Some(count)) =
                    (input_dims(a), input_dims(b), mock_numel(dims))
                else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let compare = |i| {
                    (
                        broadcast_offset(i, a_dims, dims),
                        broadcast_offset(i, b_dims, dims),
                    )
                };
                let mask = if let (Some(a), Some(b)) = (int_values.get(a), int_values.get(b)) {
                    pointwise_compare(a, b, &op.op_type, count, compare)
                } else if let (Some(a), Some(b)) = (wide_values.get(a), wide_values.get(b)) {
                    pointwise_compare(a, b, &op.op_type, count, compare)
                } else {
                    pointwise_compare(&values[a], &values[b], &op.op_type, count, compare)
                };
                int_values.insert(output.clone(), mask);
            }
            "ElementWiseSelect" if int_values.contains_key(&op.input_names[0]) => {
                let mask = &op.input_names[0];
                let yes = &op.input_names[1];
                let no = &op.input_names[2];
                let output = &op.output_names[0];
                let dims = &g.tensors[output].dims;
                let shape = |name| {
                    shapes
                        .get(name)
                        .or_else(|| g.tensors.get(name).map(|t| &t.dims))
                };
                let (Some(mask_dims), Some(yes_dims), Some(no_dims)) =
                    (shape(mask), shape(yes), shape(no))
                else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let mask = (int_values[mask].as_slice(), mask_dims.as_slice());
                if let (Some(a), Some(b)) = (int_values.get(yes), int_values.get(no)) {
                    let out = broadcast_select(mask, (a, yes_dims), (b, no_dims), dims);
                    int_values.insert(output.clone(), out);
                } else if let (Some(a), Some(b)) = (wide_values.get(yes), wide_values.get(no)) {
                    let out = broadcast_select(mask, (a, yes_dims), (b, no_dims), dims);
                    wide_values.insert(output.clone(), out);
                } else if let (Some(a), Some(b)) = (values.get(yes), values.get(no)) {
                    let out = broadcast_select(mask, (a, yes_dims), (b, no_dims), dims);
                    values.insert(output.clone(), out);
                } else {
                    return MOCK_ERR_INVALID_ARG;
                }
                shapes.insert(output.clone(), dims.clone());
            }
            "Gather" if int_values.contains_key(&op.input_names[1]) => {
                let input = &op.input_names[0];
                let indices = &int_values[&op.input_names[1]];
                let dims = &shapes[input];
                let output = &op.output_names[0];
                if let Some(data) = int_values.get(input) {
                    let Some(out) = gather_values(data, indices, dims, op.axis as usize) else {
                        return MOCK_ERR_INVALID_ARG;
                    };
                    int_values.insert(output.clone(), out);
                } else if let Some(data) = wide_values.get(input) {
                    let Some(out) = gather_values(data, indices, dims, op.axis as usize) else {
                        return MOCK_ERR_INVALID_ARG;
                    };
                    wide_values.insert(output.clone(), out);
                } else {
                    let Some(out) = values
                        .get(input)
                        .and_then(|data| gather_values(data, indices, dims, op.axis as usize))
                    else {
                        return MOCK_ERR_INVALID_ARG;
                    };
                    values.insert(output.clone(), out);
                }
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "StridedSlice"
                if op.slice_ranges.len() == 6
                    && g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_FLOAT_32 =>
            {
                let input = &op.input_names[0];
                let output = &op.output_names[0];
                let dims = &g.tensors[output].dims;
                let Some(data) =
                    slice_matrix(&values[input], &shapes[input], &op.slice_ranges, dims)
                else {
                    return MOCK_ERR_INVALID_ARG;
                };
                values.insert(output.clone(), data);
                shapes.insert(output.clone(), dims.clone());
            }
            "Pad"
                if op.pad_scheme == Some(QNN_OP_PAD_SCHEME_CONSTANT)
                    && g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_FLOAT_32 =>
            {
                let input = &op.input_names[0];
                let output = &op.output_names[0];
                let dims = &g.tensors[output].dims;
                let Some(data) = pad_constant(
                    &values[input],
                    &shapes[input],
                    &op.pad_amount,
                    dims,
                    op.pad_value,
                ) else {
                    return MOCK_ERR_INVALID_ARG;
                };
                values.insert(output.clone(), data);
                shapes.insert(output.clone(), dims.clone());
            }
            "Concat"
                if matches!(
                    g.tensors[&op.output_names[0]].data_type,
                    QNN_DATATYPE_FLOAT_32 | QNN_DATATYPE_UFIXED_POINT_16
                ) && op.input_names.iter().all(|name| values.contains_key(name)) =>
            {
                let output = &op.output_names[0];
                let dims = &g.tensors[output].dims;
                let parts: Vec<_> = op
                    .input_names
                    .iter()
                    .map(|name| (values[name].as_slice(), shapes[name].as_slice()))
                    .collect();
                let Some(data) = concat_values(&parts, dims, op.axis as usize) else {
                    return MOCK_ERR_INVALID_ARG;
                };
                values.insert(output.clone(), data);
                shapes.insert(output.clone(), dims.clone());
            }
            "FullyConnected" => {
                let a = &values[&op.input_names[0]];
                let b = &values[&op.input_names[1]];
                let a_dims = &shapes[&op.input_names[0]];
                let b_dims = &shapes[&op.input_names[1]];
                let k = *a_dims.last().unwrap() as usize;
                let m: usize = a_dims[..a_dims.len() - 1]
                    .iter()
                    .map(|&d| d as usize)
                    .product::<usize>()
                    .max(1);
                let n = b_dims[0] as usize;
                let mut out = vec![0.0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += a[i * k + kk] * b[j * k + kk];
                        }
                        out[i * n + j] = acc;
                    }
                }
                let out_dims = g
                    .tensors
                    .get(&op.output_names[0])
                    .map(|r| r.dims.clone())
                    .unwrap_or_else(|| vec![m as u32, n as u32]);
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), out_dims);
            }
            "MatMul" => {
                let a = &values[&op.input_names[0]];
                let b = &values[&op.input_names[1]];
                let a_dims = &shapes[&op.input_names[0]];
                let b_dims = &shapes[&op.input_names[1]];
                let k = *a_dims.last().unwrap() as usize;
                let m: usize = a_dims[..a_dims.len() - 1]
                    .iter()
                    .map(|&d| d as usize)
                    .product::<usize>()
                    .max(1);
                let n = if op.transpose_in1 {
                    b_dims[0] as usize
                } else {
                    *b_dims.last().unwrap() as usize
                };
                let mut out = vec![0.0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            let av = a[i * k + kk];
                            let bv = if op.transpose_in1 {
                                b[j * k + kk]
                            } else {
                                b[kk * n + j]
                            };
                            acc += av * bv;
                        }
                        out[i * n + j] = acc;
                    }
                }
                let out_dims = g
                    .tensors
                    .get(&op.output_names[0])
                    .map(|r| r.dims.clone())
                    .unwrap_or_else(|| vec![m as u32, n as u32]);
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), out_dims);
            }
            "ElementWiseAdd"
            | "ElementWiseSubtract"
            | "ElementWisePower"
            | "ElementWiseMultiply"
            | "ElementWiseDivide"
                if g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_FLOAT_64 =>
            {
                let left = &op.input_names[0];
                let right = &op.input_names[1];
                let output = &op.output_names[0];
                let dims = &g.tensors[output].dims;
                let Some(count) = mock_numel(dims) else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let out = (0..count)
                    .map(|i| {
                        let a = wide_values[left][broadcast_offset(i, &shapes[left], dims)];
                        let b = wide_values[right][broadcast_offset(i, &shapes[right], dims)];
                        match op.op_type.as_str() {
                            "ElementWisePower" => a.powf(b),
                            "ElementWiseSubtract" => a - b,
                            "ElementWiseMultiply" => a * b,
                            "ElementWiseDivide" => a / b,
                            _ => a + b,
                        }
                    })
                    .collect();
                wide_values.insert(output.clone(), out);
                shapes.insert(output.clone(), dims.clone());
            }
            "ElementWiseExp"
            | "Tanh"
            | "ElementWiseAbs"
            | "ElementWiseLog"
            | "ElementWiseSquareRoot"
                if g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_FLOAT_64 =>
            {
                let input = &op.input_names[0];
                let output = &op.output_names[0];
                let apply: fn(f64) -> f64 = match op.op_type.as_str() {
                    "ElementWiseExp" => f64::exp,
                    "ElementWiseAbs" => f64::abs,
                    "ElementWiseLog" => f64::ln,
                    "ElementWiseSquareRoot" => f64::sqrt,
                    _ => f64::tanh,
                };
                let out = wide_values[input].iter().copied().map(apply).collect();
                wide_values.insert(output.clone(), out);
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "ElementWiseAdd"
                if op
                    .input_names
                    .iter()
                    .all(|name| int_values.contains_key(name))
                    && g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_INT_32 =>
            {
                let left = &op.input_names[0];
                let right = &op.input_names[1];
                let output = &op.output_names[0];
                let dims = &g.tensors[output].dims;
                let Some(count) = mock_numel(dims) else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let out = (0..count)
                    .map(|i| {
                        let a = int_values[left][broadcast_offset(i, &shapes[left], dims)] as i32;
                        let b = int_values[right][broadcast_offset(i, &shapes[right], dims)] as i32;
                        i64::from(a.wrapping_add(b))
                    })
                    .collect();
                int_values.insert(output.clone(), out);
                shapes.insert(output.clone(), dims.clone());
            }
            "ElementWiseAdd"
            | "ElementWiseSubtract"
            | "ElementWiseMultiply"
            | "ElementWisePower"
            | "ElementWiseDivide" => {
                let a = &values[&op.input_names[0]];
                let b = &values[&op.input_names[1]];
                let record = &g.tensors[&op.output_names[0]];
                if a.is_empty() || b.is_empty() {
                    return MOCK_ERR_INVALID_ARG;
                }
                let a_shape = &shapes[&op.input_names[0]];
                let b_shape = &shapes[&op.input_names[1]];
                let out = (0..record.dims.iter().map(|&d| d as usize).product())
                    .map(|i| {
                        let x = a[broadcast_offset(i, a_shape, &record.dims)];
                        let y = b[broadcast_offset(i, b_shape, &record.dims)];
                        let value = match op.op_type.as_str() {
                            "ElementWiseAdd" => x + y,
                            "ElementWiseSubtract" => x - y,
                            "ElementWiseMultiply" => x * y,
                            "ElementWisePower" => x.powf(y),
                            _ => x / y,
                        };
                        round(record.data_type, value)
                    })
                    .collect();
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), record.dims.clone());
            }
            "Relu" => {
                let a = &values[&op.input_names[0]];
                let out: Vec<f32> = a.iter().map(|&v| v.max(0.0)).collect();
                let d = shapes[&op.input_names[0]].clone();
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), d);
            }
            "ElementWiseAbs"
            | "ElementWiseNeg"
            | "ElementWiseExp"
            | "ElementWiseLog"
            | "ElementWiseSquareRoot"
            | "Tanh" => {
                let input = &op.input_names[0];
                let output = &op.output_names[0];
                let dtype = g.tensors[output].data_type;
                let result = values[input]
                    .iter()
                    .map(|x| {
                        let value = match op.op_type.as_str() {
                            "ElementWiseAbs" => x.abs(),
                            "ElementWiseNeg" => -*x,
                            "ElementWiseExp" => x.exp(),
                            "ElementWiseLog" => x.ln(),
                            "Tanh" => x.tanh(),
                            _ => x.sqrt(),
                        };
                        round(dtype, value)
                    })
                    .collect();
                values.insert(output.clone(), result);
                shapes.insert(output.clone(), shapes[input].clone());
            }
            "ReduceMax"
                if matches!(
                    g.tensors[&op.output_names[0]].data_type,
                    QNN_DATATYPE_FLOAT_64 | QNN_DATATYPE_INT_32
                ) =>
            {
                let input = &op.input_names[0];
                let output = &op.output_names[0];
                let Some((&width, leading)) = shapes[input].split_last() else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let dims = &g.tensors[output].dims;
                if width == 0
                    || op.index_parameter != [leading.len() as u32]
                    || dims.split_last() != Some((&1, leading))
                {
                    return MOCK_ERR_INVALID_ARG;
                }
                if let Some(values) = int_values.get(input) {
                    let reduced = values
                        .chunks_exact(width as usize)
                        .map(|row| row.iter().copied().fold(i64::MIN, i64::max))
                        .collect();
                    int_values.insert(output.clone(), reduced);
                } else if let Some(values) = wide_values.get(input) {
                    let reduced = values
                        .chunks_exact(width as usize)
                        .map(|row| row.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                        .collect();
                    wide_values.insert(output.clone(), reduced);
                } else {
                    return MOCK_ERR_INVALID_ARG;
                }
                shapes.insert(output.clone(), dims.clone());
            }
            "ReduceMax" | "ReduceSum" | "ReduceMean" => {
                let mean = op.op_type == "ReduceMean";
                let sum = mean || op.op_type == "ReduceSum";
                let input = &op.input_names[0];
                let output = &op.output_names[0];
                let dims = &shapes[input];
                let out_dims = &g.tensors[output].dims;
                let keep_dims = out_dims.len() == dims.len();
                if op
                    .index_parameter
                    .iter()
                    .any(|&axis| axis as usize >= dims.len())
                {
                    return MOCK_ERR_INVALID_ARG;
                }
                let reduce: Vec<_> = (0..dims.len())
                    .map(|i| op.index_parameter.contains(&(i as u32)))
                    .collect();
                let expected: Vec<_> = dims
                    .iter()
                    .zip(&reduce)
                    .filter_map(|(&dim, &reduce)| {
                        if !reduce {
                            Some(dim)
                        } else {
                            keep_dims.then_some(1)
                        }
                    })
                    .collect();
                if expected != *out_dims {
                    return MOCK_ERR_INVALID_ARG;
                }
                let identity = if sum { 0.0 } else { f32::NEG_INFINITY };
                let mut out = vec![identity; out_dims.iter().map(|&d| d as usize).product()];
                for (mut i, &value) in values[input].iter().enumerate() {
                    let mut offset = 0;
                    let mut stride = 1;
                    for (&dim, &reduce) in dims.iter().zip(&reduce).rev() {
                        let dim = dim as usize;
                        if !reduce {
                            offset += (i % dim) * stride;
                            stride *= dim;
                        }
                        i /= dim;
                    }
                    out[offset] = if sum {
                        out[offset] + value
                    } else if value.is_nan() || out[offset].is_nan() {
                        f32::NAN
                    } else {
                        out[offset].max(value)
                    };
                }
                let denominator = if mean {
                    dims.iter()
                        .zip(&reduce)
                        .filter(|(_, reduce)| **reduce)
                        .map(|(&dim, _)| dim as f32)
                        .product::<f32>()
                } else {
                    1.0
                };
                let dtype = g.tensors[output].data_type;
                for value in &mut out {
                    *value = round(dtype, *value / denominator);
                }
                shapes.insert(output.clone(), out_dims.clone());
                values.insert(output.clone(), out);
            }
            "Transpose" | "Split" | "Gelu" if op.input_names.len() != 1 => {
                return MOCK_ERR_INVALID_ARG;
            }
            "Transpose" | "Split" | "Gelu" if values.contains_key(&op.input_names[0]) => {
                let input = &op.input_names[0];
                let data = &values[input];
                let Some(dims) = shapes.get(input) else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let Some(targets) = op
                    .output_names
                    .iter()
                    .map(|name| g.tensors.get(name).map(|tensor| tensor.dims.as_slice()))
                    .collect::<Option<Vec<_>>>()
                else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let result = match (op.op_type.as_str(), targets.as_slice()) {
                    ("Gelu", [out]) if dims.as_slice() == *out => Some(vec![
                        data.iter()
                            .map(|&x| {
                                let x = f64::from(x);
                                (0.5 * x * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)) as f32
                            })
                            .collect(),
                    ]),
                    ("Transpose", [out]) => {
                        layout::transpose(data, dims, &op.index_parameter, out).map(|v| vec![v])
                    }
                    ("Split", _) => {
                        layout::split(data, dims, op.axis as usize, &op.index_parameter, &targets)
                    }
                    _ => None,
                };
                let Some(parts) = result else {
                    return MOCK_ERR_INVALID_ARG;
                };
                for ((name, shape), part) in op.output_names.iter().zip(targets).zip(parts) {
                    values.insert(name.clone(), part);
                    shapes.insert(name.clone(), shape.to_vec());
                }
            }
            "Softmax" => {
                let x = &values[&op.input_names[0]];
                let dims = &shapes[&op.input_names[0]];
                let axis = op.axis as usize;
                let Some(&size) = dims.get(axis) else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let size = size as usize;
                let inner = dims[axis + 1..]
                    .iter()
                    .map(|&d| d as usize)
                    .product::<usize>();
                if size == 0 || inner == 0 {
                    return MOCK_ERR_INVALID_ARG;
                }
                let mut out: Vec<_> = x.iter().map(|&s| s * op.softmax_beta).collect();
                for block in out.chunks_exact_mut(size * inner) {
                    for column in 0..inner {
                        let max = block[column..]
                            .iter()
                            .step_by(inner)
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0;
                        for value in block[column..].iter_mut().step_by(inner) {
                            *value = (*value - max).exp();
                            sum += *value;
                        }
                        for value in block[column..].iter_mut().step_by(inner) {
                            *value /= sum;
                        }
                    }
                }
                shapes.insert(op.output_names[0].clone(), dims.clone());
                values.insert(op.output_names[0].clone(), out);
            }
            "Argmax" | "Argmin" => {
                let input = &op.input_names[0];
                let output = &op.output_names[0];
                let axis = op.axis as usize;
                let input_dims = &shapes[input];
                let minimize = op.op_type == "Argmin";
                let indices = if let Some(data) = int_values.get(input) {
                    mock_arg_extrema(data, input_dims, axis, minimize)
                } else if let Some(data) = wide_values.get(input) {
                    mock_arg_extrema(data, input_dims, axis, minimize)
                } else if let Some(data) = values.get(input) {
                    mock_arg_extrema(data, input_dims, axis, minimize)
                } else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let Some(indices) = indices else {
                    return MOCK_ERR_INVALID_ARG;
                };
                if mock_numel(&g.tensors[output].dims) != Some(indices.len()) {
                    return MOCK_ERR_INVALID_ARG;
                }
                int_values.insert(output.clone(), indices);
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "Sigmoid" => {
                let a = &values[&op.input_names[0]];
                let out: Vec<f32> = a.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                let d = shapes[&op.input_names[0]].clone();
                values.insert(op.output_names[0].clone(), out);
                shapes.insert(op.output_names[0].clone(), d);
            }
            "Cast" if g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_FLOAT_64 => {
                let output = &op.output_names[0];
                let converted = values[&op.input_names[0]]
                    .iter()
                    .copied()
                    .map(f64::from)
                    .collect();
                wide_values.insert(output.clone(), converted);
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "Cast"
                if wide_values.contains_key(&op.input_names[0])
                    && g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_FLOAT_32 =>
            {
                let output = &op.output_names[0];
                let converted = wide_values[&op.input_names[0]]
                    .iter()
                    .map(|&x| x as f32)
                    .collect();
                values.insert(output.clone(), converted);
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "Cast"
                if int_values.contains_key(&op.input_names[0])
                    && g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_INT_64 =>
            {
                let output = &op.output_names[0];
                let data = int_values[&op.input_names[0]].clone();
                int_values.insert(output.clone(), data);
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "Cast"
                if int_values.contains_key(&op.input_names[0])
                    && g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_INT_32 =>
            {
                let narrowed = int_values[&op.input_names[0]]
                    .iter()
                    .map(|&x| i64::from(x as i32))
                    .collect();
                let output = &op.output_names[0];
                int_values.insert(output.clone(), narrowed);
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "Cast"
                if int_values.contains_key(&op.input_names[0])
                    && g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_FLOAT_32 =>
            {
                let values_as_float = int_values[&op.input_names[0]]
                    .iter()
                    .map(|&x| x as f32)
                    .collect();
                values.insert(op.output_names[0].clone(), values_as_float);
                shapes.insert(
                    op.output_names[0].clone(),
                    g.tensors[&op.output_names[0]].dims.clone(),
                );
            }
            "Tile" => {
                let input = &op.input_names[0];
                let output = &op.output_names[0];
                let (Some(from), Some(to)) = (shapes.get(input), g.tensors.get(output)) else {
                    return MOCK_ERR_INVALID_ARG;
                };
                let to = &to.dims;
                if from.len() != to.len()
                    || from.len() != op.tile_multiples.len()
                    || from
                        .iter()
                        .zip(&op.tile_multiples)
                        .zip(to)
                        .any(|((&from, &times), &to)| from.checked_mul(times) != Some(to))
                {
                    return MOCK_ERR_INVALID_ARG;
                }
                let Some(count) = mock_numel(to) else {
                    return MOCK_ERR_INVALID_ARG;
                };
                if let Some(input) = int_values.get(input) {
                    int_values.insert(output.clone(), tile_values(input, from, to, count));
                } else if let Some(input) = wide_values.get(input) {
                    wide_values.insert(output.clone(), tile_values(input, from, to, count));
                } else if let Some(input) = values.get(input) {
                    values.insert(output.clone(), tile_values(input, from, to, count));
                } else {
                    return MOCK_ERR_INVALID_ARG;
                }
                shapes.insert(output.clone(), to.clone());
            }
            "Reshape" if int_values.contains_key(&op.input_names[0]) => {
                let output = &op.output_names[0];
                let data = int_values[&op.input_names[0]].clone();
                int_values.insert(output.clone(), data);
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "Reshape" if wide_values.contains_key(&op.input_names[0]) => {
                let output = &op.output_names[0];
                let data = wide_values[&op.input_names[0]].clone();
                wide_values.insert(output.clone(), data);
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "Cast" if g.tensors[&op.output_names[0]].data_type == QNN_DATATYPE_FLOAT_16 => {
                let output = &op.output_names[0];
                let input = &op.input_names[0];
                let result = if let Some(data) = wide_values.get(input) {
                    data.iter()
                        .map(|&x| half::f16::from_f64(x).to_f32())
                        .collect()
                } else if let Some(data) = values.get(input) {
                    data.iter()
                        .map(|&x| round(QNN_DATATYPE_FLOAT_16, x))
                        .collect()
                } else {
                    return MOCK_ERR_INVALID_ARG;
                };
                values.insert(output.clone(), result);
                shapes.insert(output.clone(), g.tensors[output].dims.clone());
            }
            "Quantize" | "Dequantize" | "Identity" | "Reshape" | "Cast" => {
                let a = values[&op.input_names[0]].clone();
                let d = g
                    .tensors
                    .get(&op.output_names[0])
                    .map(|r| r.dims.clone())
                    .unwrap_or_else(|| shapes[&op.input_names[0]].clone());
                values.insert(op.output_names[0].clone(), a);
                shapes.insert(op.output_names[0].clone(), d);
            }
            _ => {
                // Pass-through zeros of the output tensor's declared size for structural ops.
                let d = g
                    .tensors
                    .get(&op.output_names[0])
                    .map(|r| r.dims.clone())
                    .unwrap_or_else(|| vec![1]);
                let numel: usize = d.iter().map(|&x| x as usize).product();
                values.insert(op.output_names[0].clone(), vec![0.0; numel]);
                shapes.insert(op.output_names[0].clone(), d);
            }
        }
    }

    // Write runtime outputs.
    if !outputs.is_null() {
        for i in 0..num_outputs as usize {
            let t = unsafe { &mut *outputs.add(i) };
            let v1 = unsafe { t.__bindgen_anon_1.v1 };
            let name = unsafe { CStr::from_ptr(v1.name) }
                .to_string_lossy()
                .into_owned();
            let bytes = if let Some(vals) = int_values.get(&name)
                && matches!(
                    v1.dataType,
                    QNN_DATATYPE_INT_16
                        | QNN_DATATYPE_INT_32
                        | QNN_DATATYPE_UINT_32
                        | QNN_DATATYPE_INT_64
                ) {
                if v1.dataType == QNN_DATATYPE_INT_64 {
                    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
                } else if v1.dataType == QNN_DATATYPE_INT_16 {
                    let mut bytes = Vec::new();
                    for &value in vals {
                        let Ok(value) = i16::try_from(value) else {
                            return MOCK_ERR_INVALID_ARG;
                        };
                        bytes.extend(value.to_le_bytes());
                    }
                    bytes
                } else if v1.dataType == QNN_DATATYPE_UINT_32 {
                    let mut bytes = Vec::new();
                    for &value in vals {
                        let Ok(value) = u32::try_from(value) else {
                            return MOCK_ERR_INVALID_ARG;
                        };
                        bytes.extend(value.to_le_bytes());
                    }
                    bytes
                } else {
                    let mut bytes = Vec::new();
                    for &value in vals {
                        let Ok(value) = i32::try_from(value) else {
                            return MOCK_ERR_INVALID_ARG;
                        };
                        bytes.extend(value.to_le_bytes());
                    }
                    bytes
                }
            } else if let Some(vals) = wide_values.get(&name)
                && v1.dataType == QNN_DATATYPE_FLOAT_64
            {
                vals.iter().flat_map(|v| v.to_le_bytes()).collect()
            } else if let Some(vals) = values.get(&name) {
                write_f32_buf(vals, v1.dataType, g.tensors.get(&name))
            } else {
                continue;
            };
            let cb = unsafe { v1.__bindgen_anon_1.clientBuf };
            if !cb.data.is_null() && bytes.len() <= cb.dataSize as usize {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        cb.data.cast::<u8>(),
                        bytes.len(),
                    );
                }
            }
        }
    }

    QNN_SUCCESS
}

fn mock_arg_extrema<T: PartialOrd>(
    data: &[T],
    dims: &[u32],
    axis: usize,
    minimize: bool,
) -> Option<Vec<i64>> {
    let width = *dims.get(axis)? as usize;
    if width == 0 || mock_numel(dims)? != data.len() {
        return None;
    }
    let inner = mock_numel(&dims[axis + 1..])?;
    let mut result = Vec::with_capacity(data.len() / width);
    for row in 0..data.len() / width {
        let base = row / inner * width * inner + row % inner;
        let mut winner = 0;
        for column in 1..width {
            let candidate = &data[base + column * inner];
            let best = &data[base + winner * inner];
            if if minimize {
                candidate < best
            } else {
                candidate > best
            } {
                winner = column;
            }
        }
        result.push(winner as i64);
    }
    Some(result)
}

fn gather_values<T: Copy>(
    data: &[T],
    indices: &[i64],
    dims: &[u32],
    axis: usize,
) -> Option<Vec<T>> {
    let &size = dims.get(axis)?;
    let inner = dims[axis + 1..]
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d as usize))?;
    let width = (size as usize).checked_mul(inner)?;
    if width == 0 || !data.len().is_multiple_of(width) {
        return None;
    }
    let mut out = Vec::new();
    for block in data.chunks_exact(width) {
        for &idx in indices {
            let index = usize::try_from(idx)
                .ok()
                .filter(|&idx| idx < size as usize)?;
            let offset = index * inner;
            out.extend_from_slice(&block[offset..offset + inner]);
        }
    }
    Some(out)
}

fn slice_matrix(input: &[f32], shape: &[u32], ranges: &[i32], output: &[u32]) -> Option<Vec<f32>> {
    let &[rows, cols] = shape else { return None };
    let &[row0, row1, row_step, col0, col1, col_step] = ranges else {
        return None;
    };
    let axis = |start, stop, step, extent| {
        let start = u32::try_from(start).ok()?;
        let stop = u32::try_from(stop).ok()?;
        let step = usize::try_from(step).ok().filter(|&n| n != 0)?;
        (start <= stop && stop <= extent).then(|| (start..stop).step_by(step))
    };
    let selected_rows = axis(row0, row1, row_step, rows)?;
    let selected_cols = axis(col0, col1, col_step, cols)?;
    if output
        != [
            selected_rows.clone().count() as u32,
            selected_cols.clone().count() as u32,
        ]
        || input.len() != (rows as usize).checked_mul(cols as usize)?
    {
        return None;
    }
    Some(
        selected_rows
            .flat_map(|r| {
                selected_cols
                    .clone()
                    .map(move |c| input[r as usize * cols as usize + c as usize])
            })
            .collect(),
    )
}

fn mock_numel(dims: &[u32]) -> Option<usize> {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
}

fn pad_constant(
    input: &[f32],
    shape: &[u32],
    pads: &[u32],
    output: &[u32],
    value: f32,
) -> Option<Vec<f32>> {
    if shape.len() != output.len()
        || pads.len() != shape.len().checked_mul(2)?
        || !shape
            .iter()
            .zip(pads.chunks_exact(2))
            .zip(output)
            .all(|((&n, pair), &m)| {
                n.checked_add(pair[0]).and_then(|n| n.checked_add(pair[1])) == Some(m)
            })
        || input.len() != mock_numel(shape)?
    {
        return None;
    }
    let mut padded = vec![value; mock_numel(output)?];
    for (i, dst) in padded.iter_mut().enumerate() {
        let mut i = i;
        let mut index = 0;
        let mut stride = 1;
        let mut inside = true;
        for axis in (0..output.len()).rev() {
            let extent = output[axis] as usize;
            let actual = shape[axis] as usize;
            let coordinate = (i % extent).checked_sub(pads[2 * axis] as usize);
            let Some(coordinate) = coordinate.filter(|&c| c < actual) else {
                inside = false;
                break;
            };
            index = usize::checked_add(index, coordinate.checked_mul(stride)?)?;
            stride = usize::checked_mul(stride, actual)?;
            i /= extent;
        }
        if inside {
            *dst = input[index];
        }
    }
    Some(padded)
}

fn concat_values(parts: &[(&[f32], &[u32])], output: &[u32], axis: usize) -> Option<Vec<f32>> {
    let &extent = output.get(axis)?;
    let inner = mock_numel(&output[axis + 1..])?;
    let outer = mock_numel(&output[..axis])?;
    let mut total = 0u32;
    for &(data, shape) in parts {
        if shape.len() != output.len()
            || shape[..axis] != output[..axis]
            || shape[axis + 1..] != output[axis + 1..]
            || data.len() != mock_numel(shape)?
        {
            return None;
        }
        total = total.checked_add(shape[axis])?;
    }
    if total != extent {
        return None;
    }
    let mut result = Vec::with_capacity(mock_numel(output)?);
    for row in 0..outer {
        for &(data, shape) in parts {
            let width = (shape[axis] as usize).checked_mul(inner)?;
            result.extend_from_slice(&data[row * width..(row + 1) * width]);
        }
    }
    Some(result)
}

fn broadcast_offset(mut index: usize, shape: &[u32], output: &[u32]) -> usize {
    let mut offset = 0;
    let mut stride = 1;
    for (&output_dim, &input_dim) in output.iter().rev().zip(shape.iter().rev()) {
        let output_dim = output_dim as usize;
        if input_dim != 1 {
            offset += (index % output_dim) * stride;
        }
        stride *= input_dim as usize;
        index /= output_dim;
    }
    offset
}

fn tile_values<T: Copy>(data: &[T], shape: &[u32], output: &[u32], count: usize) -> Vec<T> {
    (0..count)
        .map(|mut i| {
            let mut offset = 0;
            let mut stride = 1;
            for (&src, &dst) in shape.iter().rev().zip(output.iter().rev()) {
                let (src, dst) = (src as usize, dst as usize);
                offset += ((i % dst) % src) * stride;
                stride *= src;
                i /= dst;
            }
            data[offset]
        })
        .collect()
}

fn broadcast_select<T: Copy>(
    (mask, mask_shape): (&[i64], &[u32]),
    (yes, yes_shape): (&[T], &[u32]),
    (no, no_shape): (&[T], &[u32]),
    output: &[u32],
) -> Vec<T> {
    (0..output.iter().map(|&d| d as usize).product())
        .map(|i| {
            if mask[broadcast_offset(i, mask_shape, output)] != 0 {
                yes[broadcast_offset(i, yes_shape, output)]
            } else {
                no[broadcast_offset(i, no_shape, output)]
            }
        })
        .collect()
}

fn pointwise_compare<T: PartialOrd>(
    a: &[T],
    b: &[T],
    op: &str,
    count: usize,
    offsets: impl Fn(usize) -> (usize, usize),
) -> Vec<i64> {
    (0..count)
        .map(|i| {
            let (ai, bi) = offsets(i);
            let (x, y) = (&a[ai], &b[bi]);
            i64::from(match op {
                "ElementWiseEqual" => x == y,
                "ElementWiseNotEqual" => x != y,
                "ElementWiseLess" => x < y,
                "ElementWiseLessEqual" => x <= y,
                "ElementWiseGreater" => x > y,
                _ => x >= y,
            })
        })
        .collect()
}

// Simple deterministic binary codec for mock `QnnContext_getBinary` / `createFromBinary`
// and `QnnSystemContext_getMetadata`.
const MOCK_BIN_MAGIC: &[u8; 8] = b"QNNMOCK6";

fn encode_mock_context(ctx: &MockContext) -> Vec<u8> {
    let b = unsafe { &*ctx.backend_ptr };
    let mut out = Vec::new();
    out.extend_from_slice(MOCK_BIN_MAGIC);
    out.extend_from_slice(&b.policy.backend_id.to_le_bytes());
    out.extend_from_slice(&(ctx.context_tensors.len() as u32).to_le_bytes());
    let mut ct_names: Vec<&String> = ctx.context_tensors.keys().collect();
    ct_names.sort();
    for name in ct_names {
        let rec = &ctx.context_tensors[name];
        encode_tensor_record(&mut out, rec);
    }
    out.extend_from_slice(&(ctx.graphs.len() as u32).to_le_bytes());
    let mut g_names: Vec<&String> = ctx.graphs.keys().collect();
    g_names.sort();
    for name in g_names {
        let g = unsafe { &*ctx.graphs[name] };
        encode_str(&mut out, &g.name);
        out.extend_from_slice(&(g.tensors.len() as u32).to_le_bytes());
        let mut tnames: Vec<&String> = g.tensors.keys().collect();
        tnames.sort();
        for tn in tnames {
            encode_tensor_record(&mut out, &g.tensors[tn]);
        }
        out.extend_from_slice(&(g.ops.len() as u32).to_le_bytes());
        for op in &g.ops {
            encode_str(&mut out, &op.op_type);
            out.push(u8::from(op.transpose_in0));
            out.push(u8::from(op.transpose_in1));
            out.extend_from_slice(&op.axis.to_le_bytes());
            out.extend_from_slice(&op.softmax_beta.to_le_bytes());
            out.extend_from_slice(&(op.index_parameter.len() as u32).to_le_bytes());
            for axis in &op.index_parameter {
                out.extend_from_slice(&axis.to_le_bytes());
            }
            out.extend_from_slice(&(op.tile_multiples.len() as u32).to_le_bytes());
            for multiple in &op.tile_multiples {
                out.extend_from_slice(&multiple.to_le_bytes());
            }
            out.extend_from_slice(&(op.slice_ranges.len() as u32).to_le_bytes());
            for range in &op.slice_ranges {
                out.extend_from_slice(&range.to_le_bytes());
            }
            out.extend_from_slice(&(op.pad_amount.len() as u32).to_le_bytes());
            for amount in &op.pad_amount {
                out.extend_from_slice(&amount.to_le_bytes());
            }
            out.extend_from_slice(&op.pad_scheme.unwrap_or(u32::MAX).to_le_bytes());
            out.extend_from_slice(&op.pad_value.to_le_bytes());
            out.extend_from_slice(&(op.input_names.len() as u32).to_le_bytes());
            for s in &op.input_names {
                encode_str(&mut out, s);
            }
            out.extend_from_slice(&(op.output_names.len() as u32).to_le_bytes());
            for s in &op.output_names {
                encode_str(&mut out, s);
            }
        }
    }
    out
}

fn encode_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn encode_tensor_record(out: &mut Vec<u8>, rec: &MockTensorRecord) {
    out.extend_from_slice(&rec.id.to_le_bytes());
    encode_str(out, &rec.name);
    out.extend_from_slice(&rec.tensor_type.to_le_bytes());
    out.extend_from_slice(&rec.data_type.to_le_bytes());
    out.extend_from_slice(&(rec.dims.len() as u32).to_le_bytes());
    for &d in &rec.dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&rec.quant_encoding.to_le_bytes());
    match rec.scale_offset {
        Some((s, o)) => {
            out.push(1);
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&o.to_le_bytes());
        }
        None => out.push(0),
    }
    out.extend_from_slice(&(rec.block_size.len() as u32).to_le_bytes());
    for &b in &rec.block_size {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out.extend_from_slice(&(rec.block_scale_offsets.len() as u32).to_le_bytes());
    for &(s, o) in &rec.block_scale_offsets {
        out.extend_from_slice(&s.to_le_bytes());
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&(rec.static_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&rec.static_bytes);
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_u8(&mut self) -> Option<u8> {
        let v = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(v)
    }
    fn read_u32(&mut self) -> Option<u32> {
        let sl = self.buf.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_le_bytes(sl.try_into().ok()?))
    }
    fn read_i32(&mut self) -> Option<i32> {
        Some(self.read_u32()? as i32)
    }
    fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.read_u32()?))
    }
    fn read_bytes(&mut self, n: usize) -> Option<Vec<u8>> {
        let sl = self.buf.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(sl.to_vec())
    }
    fn read_str(&mut self) -> Option<String> {
        let n = self.read_u32()? as usize;
        String::from_utf8(self.read_bytes(n)?).ok()
    }
}

fn decode_tensor_record(c: &mut Cursor<'_>) -> Option<MockTensorRecord> {
    let id = c.read_u32()?;
    let name = c.read_str()?;
    let tensor_type = c.read_u32()?;
    let data_type = c.read_u32()?;
    let rank = c.read_u32()? as usize;
    let mut dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        dims.push(c.read_u32()?);
    }
    let quant_encoding = c.read_u32()?;
    let scale_offset = if c.read_u8()? != 0 {
        Some((c.read_f32()?, c.read_i32()?))
    } else {
        None
    };
    let bs_len = c.read_u32()? as usize;
    let mut block_size = Vec::with_capacity(bs_len);
    for _ in 0..bs_len {
        block_size.push(c.read_u32()?);
    }
    let bso_len = c.read_u32()? as usize;
    let mut block_scale_offsets = Vec::with_capacity(bso_len);
    for _ in 0..bso_len {
        block_scale_offsets.push((c.read_f32()?, c.read_i32()?));
    }
    let sb_len = c.read_u32()? as usize;
    let static_bytes = c.read_bytes(sb_len)?;
    Some(MockTensorRecord {
        id,
        name,
        tensor_type,
        data_type,
        dims,
        quant_encoding,
        scale_offset,
        block_size,
        block_scale_offsets,
        static_bytes,
    })
}

type DecodedMockGraph = (String, HashMap<String, MockTensorRecord>, Vec<MockOpRecord>);
type DecodedMockBinary = (
    u32,
    HashMap<String, MockTensorRecord>,
    Vec<DecodedMockGraph>,
);

fn decode_mock_binary(bytes: &[u8]) -> Option<DecodedMockBinary> {
    if bytes.len() < 8 || &bytes[..8] != MOCK_BIN_MAGIC {
        return None;
    }
    let mut c = Cursor { buf: bytes, pos: 8 };
    let backend_id = c.read_u32()?;
    let num_ct = c.read_u32()? as usize;
    let mut ctx_tensors = HashMap::new();
    for _ in 0..num_ct {
        let rec = decode_tensor_record(&mut c)?;
        ctx_tensors.insert(rec.name.clone(), rec);
    }
    let num_g = c.read_u32()? as usize;
    let mut graphs = Vec::with_capacity(num_g);
    for _ in 0..num_g {
        let gname = c.read_str()?;
        let num_t = c.read_u32()? as usize;
        let mut tensors = HashMap::new();
        for _ in 0..num_t {
            let rec = decode_tensor_record(&mut c)?;
            tensors.insert(rec.name.clone(), rec);
        }
        let num_ops = c.read_u32()? as usize;
        let mut ops = Vec::with_capacity(num_ops);
        for _ in 0..num_ops {
            let op_type = c.read_str()?;
            let transpose_in0 = c.read_u8()? != 0;
            let transpose_in1 = c.read_u8()? != 0;
            let axis = c.read_u32()?;
            let softmax_beta = c.read_f32()?;
            let num_axes = c.read_u32()?;
            let index_parameter = (0..num_axes)
                .map(|_| c.read_u32())
                .collect::<Option<Vec<_>>>()?;
            let num_multiples = c.read_u32()?;
            let tile_multiples = (0..num_multiples)
                .map(|_| c.read_u32())
                .collect::<Option<Vec<_>>>()?;
            let num_ranges = c.read_u32()?;
            let slice_ranges = (0..num_ranges)
                .map(|_| c.read_i32())
                .collect::<Option<Vec<_>>>()?;
            let num_pads = c.read_u32()?;
            let pad_amount = (0..num_pads)
                .map(|_| c.read_u32())
                .collect::<Option<Vec<_>>>()?;
            let scheme = c.read_u32()?;
            let pad_scheme = (scheme != u32::MAX).then_some(scheme);
            let pad_value = c.read_f32()?;
            let ni = c.read_u32()? as usize;
            let mut input_names = Vec::with_capacity(ni);
            for _ in 0..ni {
                input_names.push(c.read_str()?);
            }
            let no = c.read_u32()? as usize;
            let mut output_names = Vec::with_capacity(no);
            for _ in 0..no {
                output_names.push(c.read_str()?);
            }
            ops.push(MockOpRecord {
                op_type,
                transpose_in0,
                transpose_in1,
                axis,
                softmax_beta,
                index_parameter,
                tile_multiples,
                slice_ranges,
                pad_amount,
                pad_scheme,
                pad_value,
                input_names,
                output_names,
            });
        }
        graphs.push((gname, tensors, ops));
    }
    Some((backend_id, ctx_tensors, graphs))
}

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
mod tests {
    use super::*;
    use crate::config::{GpuPrecision, HtpPerformanceMode};
    use crate::kernel::QnnCompiledGraphKernel;
    use crate::partition::{compile_partition, partition_graph};
    use crate::provider::QnnExecutionProvider;
    use crate::rpcmem::RegisteredQnnMem;
    use crate::shared_context::{QnnSharedContext, QuantEncoding};
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::{
        Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
    };

    #[test]
    fn legacy_placement_does_not_probe_exclusive_qnn_for_leaf_support() {
        use nxrt_ep_api::EpId;
        use nxrt_session::{EpCandidate, OnnxLoadLimits, PlacementPlanner};

        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let input = add_val(&mut graph, "x", DataType::Float32, &[2]);
        let output = add_val(&mut graph, "y", DataType::Float32, &[2]);
        graph.add_input(input);
        graph.add_output(output);
        let relu = add_op(&mut graph, "Relu", vec![Some(input)], vec![Some(output)]);
        let mut cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
        cpu.initialize(&Default::default()).unwrap();
        let cpu: Arc<dyn ExecutionProvider> = Arc::new(cpu);
        for fallback in [None, Some(cpu.clone())] {
            let exclusive = fallback.is_none();
            let (runtime, _) = mock_runtime(QnnConfig::htp(), false, false, false);
            let mut npu = QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            );
            if let Some(fallback) = fallback {
                npu = npu.with_host_fallback(fallback).unwrap();
            }
            let plan = PlacementPlanner::new(vec![
                EpCandidate::from_provider(EpId(0), Arc::new(npu)),
                EpCandidate::from_provider(EpId(1), cpu.clone()),
            ])
            .plan(&graph, None, &OnnxLoadLimits::default())
            .unwrap();
            assert_eq!(
                plan.summary().contains("requires a closed source region"),
                exclusive
            );
            if exclusive {
                assert_eq!(plan.heterogeneous.node_placement[&relu], EpId(1));
            }
        }
    }

    #[test]
    fn qnn_source_offers_keep_retained_regions_indivisible() {
        use nxrt_ep_api::SourceRegionClaim;

        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, bias, sum, clipped, y] = ["x", "bias", "sum", "clipped", "y"]
            .map(|name| add_val(&mut graph, name, DataType::Float32, &[1, 4]));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        set_inline_init(
            &mut graph,
            bias,
            DataType::Float32,
            vec![1, 4],
            [1_f32, 2., 3., 4.].map(f32::to_le_bytes).concat(),
        );
        let add = add_op(
            &mut graph,
            "Add",
            vec![Some(x), Some(bias)],
            vec![Some(sum)],
        );
        let retained = [add_op(
            &mut graph,
            "Relu",
            vec![Some(sum)],
            vec![Some(clipped)],
        )];
        let mul = add_op(
            &mut graph,
            "Mul",
            vec![Some(clipped), Some(bias)],
            vec![Some(y)],
        );
        let (runtime, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
        let provider = QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime).unwrap(),
            None,
        );
        struct Inline;
        impl nxrt_ir::graph_rewrite::InitializerResolver for Inline {
            fn bytes<'a>(&'a self, weight: &'a WeightRef) -> Option<&'a [u8]> {
                match weight {
                    WeightRef::Inline(tensor) => Some(tensor.data.as_slice()),
                    _ => None,
                }
            }
        }
        let resolver = Inline;
        let whole = SourceRegionClaim::query(&provider, &graph, &resolver, None).unwrap();
        let [whole] = whole.as_slice() else {
            panic!("expected one whole offer, got {whole:?}");
        };
        assert_eq!(whole.node_ids, [add, retained[0], mul]);

        for overridable in [false, true] {
            if overridable {
                graph.set_inputs(vec![bias, x]);
            }
            let offers = SourceRegionClaim::query_with_retained_regions(
                &provider,
                &graph,
                &resolver,
                None,
                &[&retained],
            )
            .unwrap();
            let [first, last] = offers.as_slice() else {
                panic!("expected two offers separated by the retained region, got {offers:?}");
            };
            for (claim, node, input, output) in [(first, add, x, sum), (last, mul, clipped, y)] {
                assert_eq!(claim.node_ids, [node]);
                let expected_inputs = if overridable {
                    vec![bias, input]
                } else {
                    vec![input]
                };
                assert_eq!(claim.input_values, expected_inputs);
                assert_eq!(claim.output_values, [output]);
            }
        }
        let observed = telemetry.lock().unwrap();
        assert!(observed.ops_added.is_empty(), "discovery must not compile");
        assert_eq!(observed.graphs_finalized, 0);
    }

    fn add_val(g: &mut Graph, name: &str, dt: DataType, dims: &[usize]) -> ValueId {
        g.create_named_value(name, dt, static_shape(dims.iter().copied()))
    }

    fn add_op(
        g: &mut Graph,
        op_type: &str,
        inputs: Vec<Option<ValueId>>,
        outputs: Vec<Option<ValueId>>,
    ) -> NodeId {
        let outs: Vec<ValueId> = outputs.into_iter().flatten().collect();
        g.insert_node(Node::new(NodeId(0), op_type, inputs, outs))
    }

    fn set_inline_init(
        g: &mut Graph,
        vid: ValueId,
        dt: DataType,
        dims: Vec<usize>,
        bytes: Vec<u8>,
    ) {
        g.set_initializer(
            vid,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims, bytes))),
        );
    }

    fn add_f32_initializer(g: &mut Graph, name: &str, dims: &[usize], vals: &[f32]) -> ValueId {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let vid = add_val(g, name, DataType::Float32, dims);
        set_inline_init(g, vid, DataType::Float32, dims.to_vec(), bytes);
        vid
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_preprocessing_keeps_integer_exactness_and_float_precision_on_qnn() {
        use nxrt_session::{InferenceSession, Tensor};

        let ints = |data: [i32; 4]| {
            data.into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let floats = |data: [f32; 4]| {
            data.into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let wide_ints = |data: [i64; 4]| data.map(i64::to_le_bytes).concat();
        let wide = 1_i64 << 40;
        let unit = 1_i64 << 32;
        for (config, op, dtype, output_dtype, attributes, input, expected) in [
            (
                QnnConfig::htp(),
                "Binarizer",
                DataType::Int32,
                DataType::Int32,
                vec![("threshold", Attribute::Float(16_777_216.0))],
                ints([16_777_216, 16_777_217, i32::MIN, i32::MAX]),
                ints([0, 1, 0, 1]),
            ),
            (
                QnnConfig::htp(),
                "Imputer",
                DataType::Int32,
                DataType::Int32,
                vec![
                    ("replaced_value_int64", Attribute::Int(16_777_217)),
                    ("imputed_value_int64s", Attribute::Ints(vec![-2, 5])),
                ],
                ints([16_777_217, 16_777_216, 0, 16_777_217]),
                ints([-2, 16_777_216, 0, 5]),
            ),
            (
                QnnConfig::gpu(),
                "Binarizer",
                DataType::Int64,
                DataType::Int64,
                vec![("threshold", Attribute::Float(wide as f32))],
                wide_ints([wide, wide + 1, i64::MIN, i64::MAX]),
                wide_ints([0, 1, 0, 1]),
            ),
            (
                QnnConfig::gpu(),
                "Binarizer",
                DataType::Int64,
                DataType::Int64,
                vec![("threshold", Attribute::Float(i64::MAX as f32))],
                wide_ints([wide, wide + 1, i64::MIN, i64::MAX]),
                wide_ints([0, 0, 0, 0]),
            ),
            (
                QnnConfig::gpu(),
                "Imputer",
                DataType::Int64,
                DataType::Int64,
                vec![
                    ("replaced_value_int64", Attribute::Int(wide + 1)),
                    (
                        "imputed_value_int64s",
                        Attribute::Ints(vec![i64::MAX, i64::MIN]),
                    ),
                ],
                wide_ints([wide + 1, wide, wide + 2, wide + 1]),
                wide_ints([i64::MAX, wide, wide + 2, i64::MIN]),
            ),
            (
                QnnConfig::gpu(),
                "Imputer",
                DataType::Float32,
                DataType::Float32,
                vec![
                    ("replaced_value_float", Attribute::Float(f32::NAN)),
                    ("imputed_value_floats", Attribute::Floats(vec![3.0, 4.0])),
                ],
                floats([f32::NAN, -0.0, f32::INFINITY, f32::NAN]),
                floats([3.0, -0.0, f32::INFINITY, 4.0]),
            ),
            (
                QnnConfig::gpu(),
                "Scaler",
                DataType::Int32,
                DataType::Float32,
                vec![
                    ("offset", Attribute::Floats(vec![2.0, -1.0])),
                    ("scale", Attribute::Floats(vec![0.5])),
                ],
                ints([1, 2, 3, 4]),
                floats([-0.5, 1.5, 0.5, 2.5]),
            ),
            (
                QnnConfig::gpu(),
                "Scaler",
                DataType::Int64,
                DataType::Float32,
                vec![
                    ("offset", Attribute::Floats(vec![wide as f32])),
                    ("scale", Attribute::Floats(vec![2.0_f32.powi(-17)])),
                ],
                wide_ints([wide + 1, wide + (1 << 17), -wide, 0]),
                floats([0.0, 1.0, -16_777_216.0, -8_388_608.0]),
            ),
            (
                QnnConfig::gpu(),
                "Normalizer",
                DataType::Int32,
                DataType::Float32,
                vec![("norm", Attribute::String(b"L2".to_vec()))],
                ints([3, -4, 0, 0]),
                floats([0.6, -0.8, 0.0, 0.0]),
            ),
            (
                QnnConfig::gpu(),
                "Normalizer",
                DataType::Int64,
                DataType::Float32,
                vec![("norm", Attribute::String(b"L2".to_vec()))],
                wide_ints([3 * unit, -4 * unit, 0, 0]),
                floats([0.6, -0.8, 0.0, 0.0]),
            ),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", dtype, &[2, 2]);
            let y = add_val(&mut graph, "y", output_dtype, &[2, 2]);
            graph.add_input(x);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
            node.set_domain("ai.onnx.ml");
            node.attributes
                .extend(attributes.into_iter().map(|(key, attr)| (key.into(), attr)));
            graph.insert_node(node);
            let unsupported = if matches!(op, "Scaler" | "Normalizer") {
                vec![
                    QnnConfig::htp(),
                    QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
                ]
            } else if dtype == DataType::Int64 {
                vec![QnnConfig::htp()]
            } else {
                vec![]
            };
            for other in unsupported {
                let backend = other.backend;
                let (runtime, _) = mock_runtime(other, false, false, false);
                let provider = QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                );
                let unsupported = InferenceSession::builder()
                    .model_graph(graph.clone(), Default::default())
                    .execution_provider(Arc::new(provider))
                    .build();
                assert!(
                    unsupported.is_err(),
                    "{op} {dtype:?} must fail on {backend:?}"
                );
            }
            let backend = config.backend;
            let (runtime, telemetry) = mock_runtime(config, false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(session.execution_provider_fallback_report().is_none());
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
            let input = Tensor::from_raw(dtype, vec![2, 2], &input).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].as_bytes(),
                expected,
                "{op}"
            );
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_float64_preprocessing_preserves_comparisons_bits_and_reductions_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        let huge = 2.0f64.powi(200);
        let tiny = 2.0f64.powi(-537);
        let nan = f64::from_bits(0x7ff8_0000_0000_0067);
        // The small terms are lost one at a time but move the final Float32
        // quotient across a rounding midpoint if added together first.
        let midpoint = 2.0f64.powi(-25) + 2.0f64.powi(-50);
        let small = 2.0f64.powi(-54);
        let reordered = (1.0 / (1.0 + (midpoint + 8.0 * small))) as f32;
        assert_eq!(reordered, 1.0f32.next_down());
        for (op, shape, dtype, values, attrs) in [
            (
                "Binarizer",
                vec![4],
                DataType::Float64,
                vec![1.0, 1.0f64.next_up(), nan, f64::INFINITY],
                vec![("threshold", Attribute::Float(1.0))],
            ),
            (
                "Imputer",
                vec![2, 2],
                DataType::Float64,
                vec![nan, -0.0, 1.0f64.next_up(), f64::INFINITY],
                vec![
                    ("replaced_value_float", Attribute::Float(f32::NAN)),
                    ("imputed_value_floats", Attribute::Floats(vec![3.0, 4.0])),
                ],
            ),
            (
                "Imputer",
                vec![2, 2],
                DataType::Float64,
                vec![1.0, 1.0f64.next_up(), nan, -0.0],
                vec![
                    ("replaced_value_float", Attribute::Float(1.0)),
                    ("imputed_value_floats", Attribute::Floats(vec![3.0])),
                ],
            ),
            (
                "Scaler",
                vec![1, 3],
                DataType::Float32,
                vec![16_777_217.0, 16_777_216.0, 16_777_215.0],
                vec![
                    ("offset", Attribute::Floats(vec![16_777_216.0])),
                    ("scale", Attribute::Floats(vec![0.5])),
                ],
            ),
            (
                "Normalizer",
                vec![2],
                DataType::Float32,
                vec![-3.0, -6.0],
                vec![("norm", Attribute::String("MAX".into()))],
            ),
            (
                "Normalizer",
                vec![3, 2],
                DataType::Float32,
                vec![-2.0, -4.0, -0.0, 0.0, nan, 1.0],
                vec![("norm", Attribute::String("MAX".into()))],
            ),
            (
                "Normalizer",
                vec![2, 2],
                DataType::Float32,
                vec![huge, -2.0 * huge, -0.0, 0.0],
                vec![("norm", Attribute::String("L1".into()))],
            ),
            (
                "Normalizer",
                vec![10],
                DataType::Float32,
                [&[1.0, midpoint][..], &[small; 8]].concat(),
                vec![("norm", Attribute::String("L1".into()))],
            ),
            (
                "Normalizer",
                vec![2, 2],
                DataType::Float32,
                vec![tiny, -tiny, huge, -2.0 * huge],
                vec![("norm", Attribute::String("L2".into()))],
            ),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", DataType::Float64, &shape);
            let y = add_val(&mut graph, "y", dtype, &shape);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
            node.set_domain("ai.onnx.ml");
            node.attributes
                .extend(attrs.into_iter().map(|(key, attr)| (key.into(), attr)));
            graph.insert_node(node);
            if op == "Binarizer" {
                let config = QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16);
                let (narrow, _) = mock_runtime(config, false, false, false);
                let error = crate::lowering::lower_graph_candidates(&narrow, &graph, None)
                    .into_values()
                    .next()
                    .unwrap()
                    .expect_err("Float64 preprocessing must not allow implicit FP16");
                assert!(
                    error.to_string().contains("user-provided precision"),
                    "{error}"
                );
                let config = QnnConfig::gpu();
                let policy = MockPolicy {
                    backend_id: config.backend.expected_backend_id(),
                    reject_float64_outputs: true,
                    ..Default::default()
                };
                let (rejects_wide, _) = mock_runtime_with_policy(config, policy);
                let error = crate::lowering::lower_graph_candidates(&rejects_wide, &graph, None)
                    .into_values()
                    .next()
                    .unwrap()
                    .expect_err("Float64 preprocessing must honor QAIRT validation");
                assert!(error.to_string().contains("ElementWiseSelect"), "{error}");
            }
            let bytes: Vec<_> = values.into_iter().flat_map(f64::to_le_bytes).collect();
            let input = Tensor::from_raw(DataType::Float64, shape, &bytes).unwrap();
            let expected = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap()
                .run(&[("x", &input)])
                .unwrap();
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut qnn = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(qnn.execution_provider_fallback_report().is_none());
            assert_eq!(
                crate::compiled_qnn_backend(qnn.graph().nodes().values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let actual = qnn.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].shape, expected[0].shape);
            assert_eq!(actual[0].dtype, dtype);
            if dtype == DataType::Float64 {
                assert_eq!(actual[0].as_bytes(), expected[0].as_bytes(), "{op}");
            } else {
                if input.shape == [10] {
                    assert_eq!(expected[0].to_vec_f32()[0], 1.0);
                }
                for (got, want) in actual[0]
                    .to_vec_f32()
                    .into_iter()
                    .zip(expected[0].to_vec_f32())
                {
                    assert!(
                        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                        "{op}: {got} != {want}"
                    );
                }
            }
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_one_hot_converts_with_exact_integer_keys_and_full_category_width() {
        use nxrt_session::{InferenceSession, Tensor};

        let make_graph = |dtype, shape: &[usize], categories: &[i64], zeros| {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", dtype, shape);
            let mut output_shape = shape.to_vec();
            output_shape.push(categories.len());
            let y = add_val(&mut graph, "y", DataType::Float32, &output_shape);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![y]);
            node.set_domain("ai.onnx.ml");
            node.attributes
                .insert("cats_int64s".into(), Attribute::Ints(categories.to_vec()));
            node.attributes
                .insert("zeros".into(), Attribute::Int(zeros));
            graph.insert_node(node);
            (graph, output_shape)
        };
        let categories = [
            16_777_217,
            i64::from(i32::MIN),
            16_777_217,
            i64::from(i32::MAX),
            i64::from(i32::MAX) + 1,
            0,
            i64::MIN,
        ];
        let keys = [16_777_217, 16_777_216, i32::MIN, i32::MAX, 0, -1].map(i64::from);
        let columns = [Some(2), None, Some(1), Some(3), Some(5), None];
        for (dtype, shape, categories, keys, columns) in [
            (
                DataType::Int32,
                &[2, 3][..],
                &categories[..],
                &keys[..],
                &columns[..],
            ),
            (
                DataType::Int32,
                &[2][..],
                &[0][..],
                &keys[4..],
                &[Some(0), None][..],
            ),
            (
                DataType::Int64,
                &[2, 3][..],
                &[i64::MAX, i64::MIN, i64::MAX, -1, 0][..],
                &[i64::MAX, i64::MAX - 1, i64::MIN, -1, 0, 1 << 32][..],
                &[Some(2), None, Some(1), Some(3), Some(4), None][..],
            ),
        ] {
            let (graph, output_shape) = make_graph(dtype, shape, categories, 1);
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let bytes: Vec<_> = keys
                .iter()
                .flat_map(|key| key.to_le_bytes().into_iter().take(dtype.byte_size()))
                .collect();
            let x = Tensor::from_raw(dtype, shape.to_vec(), &bytes).unwrap();
            let output = session.run(&[("x", &x)]).unwrap();
            assert_eq!(output[0].shape, output_shape);
            let mut expected = vec![0.0; keys.len() * categories.len()];
            for (row, column) in columns.iter().enumerate() {
                if let Some(column) = column {
                    expected[row * categories.len() + column] = 1.0;
                }
            }
            assert_eq!(output[0].to_vec_f32(), expected);
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }

        for (config, zeros, reason) in [
            (QnnConfig::htp(), 0, "requires Adreno"),
            (
                QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
                1,
                "user-provided precision",
            ),
        ] {
            let (graph, _) = make_graph(DataType::Int32, &[2, 3], &categories, zeros);
            let (runtime, _) = mock_runtime(config, false, false, false);
            let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
                .into_values()
                .next()
                .unwrap()
                .expect_err("QNN must decline unsupported one-hot contracts");
            assert!(error.to_string().contains(reason), "{error}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_one_hot_strict_categories_are_checked_inside_qnn_partitions() {
        use nxrt_session::{InferenceSession, Tensor};

        let mut graph = Graph::new();
        graph.set_opset_import("", 18);
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Int64, &[2]);
        let encoded = add_val(&mut graph, "encoded", DataType::Float32, &[2, 3]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[2, 3]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![encoded]);
        node.set_domain("ai.onnx.ml");
        node.attributes.insert(
            "cats_int64s".into(),
            Attribute::Ints(vec![i64::MAX, i64::MIN, i64::MAX]),
        );
        node.attributes.insert("zeros".into(), Attribute::Int(0));
        graph.insert_node(node);
        add_op(&mut graph, "Relu", vec![Some(encoded)], vec![Some(y)]);
        let valid = [i64::MIN, i64::MAX].map(i64::to_le_bytes).concat();
        let unknown = [i64::MIN, i64::MAX - 1].map(i64::to_le_bytes).concat();
        let expected = [0.0f32, 1.0, 0.0, 0.0, 0.0, 1.0];
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let shared = QnnSharedContext::new(Arc::clone(&runtime)).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                Arc::clone(&shared),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        let nodes = session.graph().nodes();
        assert_eq!(
            nodes.len(),
            1,
            "Relu must consume the internal one-hot tensor"
        );
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let ok = Tensor::from_raw(DataType::Int64, vec![2], &valid).unwrap();
        let bad = Tensor::from_raw(DataType::Int64, vec![2], &unknown).unwrap();
        let err = session.run(&[("x", &bad)]).unwrap_err().to_string();
        assert!(
            err.contains("zeros=0 received an unknown category"),
            "{err}"
        );
        let outputs = session.run(&[("x", &ok)]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].to_vec_f32(), expected);
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 2);

        let parts = partition_graph(&shared, &graph, None, false).unwrap();
        let kernel =
            compile_partition(&shared, &graph, None, &parts[0], "strict_categories".into())
                .unwrap();
        assert_eq!(kernel.output_specs().len(), 2);
        // The binary contains two graphs. Restore the named one and run
        // its private validation output before passing data to a new op.
        let ep = Arc::new(QnnExecutionProvider::with_shared_context(
            Arc::clone(&shared),
            None,
        ));
        let mut replay =
            context_replay::wrapper(&graph, kernel.graph_name(), &ep.save_context().unwrap());
        let input = replay.outputs()[0];
        let output = add_val(&mut replay, "negated", DataType::Float32, &[2, 3]);
        add_op(&mut replay, "Neg", vec![Some(input)], vec![Some(output)]);
        replay.set_outputs(vec![output]);
        let mut restored_session = InferenceSession::builder()
            .model_graph(replay, Default::default())
            .execution_provider(ep)
            .build()
            .unwrap();
        let err = restored_session
            .run(&[("x", &bad)])
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown category"), "{err}");
        let y = restored_session.run(&[("x", &ok)]).unwrap();
        assert_eq!(y.len(), 1);
        assert_eq!(
            y[0].to_vec_f32(),
            expected.iter().map(|v| -*v).collect::<Vec<_>>()
        );

        let context = shared.serialize_binary().unwrap();
        let restored = QnnSharedContext::from_binary(runtime, &context).unwrap();
        let kernel = QnnCompiledGraphKernel::new(
            restored,
            kernel.graph_name().into(),
            kernel.input_specs().to_vec(),
            kernel.output_specs().to_vec(),
        )
        .unwrap();
        let mut output = [0; 24];
        let err = kernel
            .execute_raw(&[&unknown], &mut [&mut output])
            .unwrap_err();
        assert!(err.to_string().contains("unknown category"), "{err}");
        kernel.execute_raw(&[&valid], &mut [&mut output]).unwrap();
        assert_eq!(output.as_slice(), expected.map(f32::to_le_bytes).concat());
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_one_hot_float32_truncates_without_saturating_or_rounding_the_keys() {
        use nxrt_session::{InferenceSession, Tensor};

        let edge = -(i64::MIN as f32);
        let categories = vec![
            i64::MAX,
            i64::MIN,
            edge.next_down() as i64,
            0,
            -1,
            1,
            1,
            16_777_217,
            16_777_216,
        ];
        let width = categories.len();
        let values = [
            edge,
            -edge,
            edge.next_down(),
            (-edge).next_down(),
            16_777_216.,
            16_777_218.,
            (-1.0f32).next_up(),
            -1.999,
            1.0f32.next_down(),
            1.999,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
            (-2.0f32).next_up(),
        ];
        let columns = [
            None,
            Some(1),
            Some(2),
            None,
            Some(8),
            None,
            Some(3),
            Some(4),
            Some(3),
            Some(6),
            Some(3),
            None,
            None,
            None,
            Some(3),
            Some(4),
        ];
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Float32, &[4, 4]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[4, 4, width]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("cats_int64s".into(), Attribute::Ints(categories));
        graph.insert_node(node);
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let x = Tensor::from_raw(
            DataType::Float32,
            vec![4, 4],
            &values.map(f32::to_le_bytes).concat(),
        )
        .unwrap();
        let output = session.run(&[("x", &x)]).unwrap();
        assert_eq!(output[0].shape, [4, 4, width]);
        let mut expected = vec![0.0; values.len() * width];
        for (row, column) in columns.into_iter().enumerate() {
            if let Some(column) = column {
                expected[row * width + column] = 1.0;
            }
        }
        assert_eq!(output[0].to_vec_f32(), expected);
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_one_hot_float64_preserves_wide_boundaries_and_strict_unknown_status() {
        use nxrt_session::{InferenceSession, Tensor};

        let edge = -(i64::MIN as f64);
        let precision_edge = (1_i64 << 53) as f64;
        let categories = vec![i64::MIN, i64::MAX, (1 << 53) + 1, 1 << 53, -1, 0, -1];
        let width = categories.len();
        let valid = [
            -edge,
            precision_edge,
            (-1.0f64).next_up(),
            (-1.0f64).next_down(),
            -0.0,
            f64::from_bits(1),
        ];
        let invalid = [
            edge,
            precision_edge,
            (-edge).next_down(),
            (-1.0f64).next_down(),
            f64::NAN,
            f64::INFINITY,
        ];
        let tensor = |values: [f64; 6]| {
            Tensor::from_raw(
                DataType::Float64,
                vec![2, 3],
                &values.map(f64::to_le_bytes).concat(),
            )
            .unwrap()
        };
        let expected = |columns: [Option<usize>; 6]| {
            let mut rows = vec![0.0; 6 * width];
            for (row, column) in columns.into_iter().enumerate() {
                if let Some(column) = column {
                    rows[row * width + column] = 1.0;
                }
            }
            rows
        };
        for zeros in [0, 1] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", DataType::Float64, &[2, 3]);
            let y = add_val(&mut graph, "y", DataType::Float32, &[2, 3, width]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![y]);
            node.set_domain("ai.onnx.ml");
            node.attributes.extend([
                ("cats_int64s".into(), Attribute::Ints(categories.clone())),
                ("zeros".into(), Attribute::Int(zeros)),
            ]);
            graph.insert_node(node);
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut qnn = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(qnn.execution_provider_fallback_report().is_none());
            assert_eq!(
                crate::compiled_qnn_backend(qnn.graph().nodes().values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let unknown = qnn.run(&[("x", &tensor(invalid))]);
            if zeros == 0 {
                let error = unknown.unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("zeros=0 received an unknown category"),
                    "{error}"
                );
            } else {
                assert_eq!(
                    unknown.unwrap()[0].to_vec_f32(),
                    expected([None, Some(3), None, Some(6), None, None])
                );
            }
            let known = qnn.run(&[("x", &tensor(valid))]).unwrap();
            assert_eq!(known[0].shape, [2, 3, width]);
            assert_eq!(
                known[0].to_vec_f32(),
                expected([Some(0), Some(3), Some(5), Some(6), Some(5), Some(5)])
            );
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 2);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_feature_vectorizer_assembles_declared_blocks_in_float32_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        let make_graph = |dtype, shapes: &[&[usize]], widths: &[i64], output_shape: &[usize]| {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let inputs: Vec<_> = shapes
                .iter()
                .enumerate()
                .map(|(i, shape)| {
                    let id = add_val(&mut graph, &format!("x{i}"), dtype, shape);
                    graph.add_input(id);
                    Some(id)
                })
                .collect();
            let output = add_val(&mut graph, "y", DataType::Float32, output_shape);
            graph.add_output(output);
            let mut node = Node::new(NodeId(0), "FeatureVectorizer", inputs, vec![output]);
            node.set_domain("ai.onnx.ml");
            node.attributes
                .insert("inputdimensions".into(), Attribute::Ints(widths.to_vec()));
            graph.insert_node(node);
            graph
        };
        let run = |graph, inputs: &[(&str, &Tensor)]| {
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(
                crate::compiled_qnn_backend(partition),
                Some(QnnBackendKind::Gpu)
            );
            let output = session.run(inputs).unwrap();
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
            output
        };

        let integer_graph = make_graph(
            DataType::Int32,
            &[&[2, 3], &[2, 1], &[2, 2]],
            &[2, 3, 2],
            &[2, 7],
        );
        let raw_i32 = |shape, values: &[i32]| {
            let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            Tensor::from_raw(DataType::Int32, shape, &bytes).unwrap()
        };
        let a = raw_i32(vec![2, 3], &[16_777_217, -2, 999, 4, 5, 998]);
        let b = raw_i32(vec![2, 1], &[7, 8]);
        let c = raw_i32(vec![2, 2], &[10, 11, 12, 13]);
        let output = run(integer_graph.clone(), &[("x0", &a), ("x1", &b), ("x2", &c)]);
        assert_eq!(
            output[0].to_vec_f32(),
            [
                16_777_216.,
                -2.,
                7.,
                0.,
                0.,
                10.,
                11.,
                4.,
                5.,
                8.,
                0.,
                0.,
                12.,
                13.,
            ]
        );
        let wide_graph = make_graph(DataType::Int64, &[&[1, 3], &[1, 1]], &[2, 2], &[1, 4]);
        let midpoint = (1_i64 << 60) + (1_i64 << 36);
        let wide_tensor = |shape, values: &[i64]| {
            let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            Tensor::from_raw(DataType::Int64, shape, &bytes).unwrap()
        };
        let a = wide_tensor(vec![1, 3], &[midpoint + 1, midpoint, 999]);
        let b = wide_tensor(vec![1, 1], &[i64::MIN + 1]);
        let output = run(wide_graph, &[("x0", &a), ("x1", &b)]);
        assert_eq!(
            output[0].to_vec_f32(),
            [
                ((1_i64 << 60) + (1_i64 << 37)) as f32,
                (1_i64 << 60) as f32,
                i64::MIN as f32,
                0.0,
            ]
        );
        let wide_float_graph = make_graph(DataType::Float64, &[&[3], &[1]], &[2, 2], &[1, 4]);
        let midpoint = 1.0 + 2.0f64.powi(-24);
        let wide_float = |values: &[f64]| {
            let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            Tensor::from_raw(DataType::Float64, vec![values.len()], &bytes).unwrap()
        };
        let a = wide_float(&[midpoint.next_up(), midpoint, f64::NAN]);
        let b = wide_float(&[-2.0f64.powi(-160)]);
        let output = run(wide_float_graph, &[("x0", &a), ("x1", &b)]);
        assert_eq!(
            output[0].as_bytes(),
            [1.0f32.next_up(), 1.0, -0.0, 0.0]
                .map(f32::to_le_bytes)
                .concat()
        );
        for config in [
            QnnConfig::htp(),
            QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
        ] {
            let (runtime, _) = mock_runtime(config, false, false, false);
            let error = crate::lowering::lower_graph_candidates(&runtime, &integer_graph, None)
                .into_values()
                .next()
                .unwrap()
                .expect_err("FeatureVectorizer must not implicitly narrow");
            assert!(
                error.to_string().contains("user-provided precision"),
                "{error}"
            );
        }

        let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let shared = QnnSharedContext::new(runtime).unwrap();
        let parts = partition_graph(&shared, &integer_graph, None, false).unwrap();
        assert_eq!(parts.len(), 1);
        let _compiled = compile_partition(
            &shared,
            &integer_graph,
            None,
            &parts[0],
            "feature_blocks".into(),
        )
        .unwrap();
        let saved = QnnExecutionProvider::with_shared_context(shared, None)
            .save_context()
            .unwrap();
        let (_, _, graphs) = decode_mock_binary(&saved.data).unwrap();
        let ops = &graphs
            .iter()
            .find(|(name, _, _)| name == "feature_blocks")
            .unwrap()
            .2;
        assert!(
            ops.iter()
                .any(|op| op.op_type == "StridedSlice" && op.slice_ranges == [0, 2, 1, 0, 2, 1])
        );
        assert!(ops.iter().any(|op| op.op_type == "Pad"
            && op.pad_scheme == Some(QNN_OP_PAD_SCHEME_CONSTANT)
            && op.pad_amount == [0, 0, 0, 2]
            && op.pad_value.to_bits() == 0));
        assert!(ops.iter().any(|op| op.op_type == "Concat" && op.axis == 1));

        let bits = [0x8000_0000u32, 0x7fc0_0023, 0x3f80_0000];
        let a = Tensor::from_raw(
            DataType::Float32,
            vec![2],
            &bits[..2]
                .iter()
                .flat_map(|b| b.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let b = Tensor::from_raw(DataType::Float32, vec![1, 1], &bits[2].to_le_bytes()).unwrap();
        let graph = make_graph(DataType::Float32, &[&[2], &[1, 1]], &[2, 2], &[1, 4]);
        let output = run(graph, &[("x0", &a), ("x1", &b)]);
        assert_eq!(output[0].shape, [1, 4]);
        assert_eq!(
            output[0].as_bytes(),
            [bits[0], bits[1], bits[2], 0]
                .map(u32::to_le_bytes)
                .concat()
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_feature_extractor_lowers_flat_indices_without_numeric_rounding() {
        use nxrt_session::{InferenceSession, Tensor};

        let make_graph =
            |dtype, data_shape: &[usize], output_shape: &[usize], indices: Option<[i64; 4]>| {
                let mut graph = Graph::new();
                graph.set_opset_import("ai.onnx.ml", 1);
                let x = add_val(&mut graph, "x", dtype, data_shape);
                let index_id = add_val(&mut graph, "indices", DataType::Int64, &[2, 2]);
                let y = add_val(&mut graph, "y", dtype, output_shape);
                graph.add_input(x);
                if let Some(indices) = indices {
                    let bytes = indices.map(i64::to_le_bytes).concat();
                    set_inline_init(&mut graph, index_id, DataType::Int64, vec![2, 2], bytes);
                } else {
                    graph.add_input(index_id);
                }
                graph.add_output(y);
                let mut node = Node::new(
                    NodeId(0),
                    "ArrayFeatureExtractor",
                    vec![Some(x), Some(index_id)],
                    vec![y],
                );
                node.set_domain("ai.onnx.ml");
                graph.insert_node(node);
                graph
            };
        let run = |graph, config: QnnConfig, input: Tensor, expected: &[u8]| {
            let backend = config.backend;
            let (runtime, telemetry) = mock_runtime(config, false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
            let output = session.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].as_bytes(), expected);
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        };

        let ints = [i32::MIN, 16_777_217, i32::MAX];
        let input = Tensor::from_raw(
            DataType::Int32,
            vec![3],
            &ints.map(i32::to_le_bytes).concat(),
        )
        .unwrap();
        let expected = [ints[2], ints[0], ints[2], ints[1]]
            .map(i32::to_le_bytes)
            .concat();
        let indices = [2, 0, 2, 1];
        for config in [QnnConfig::htp(), QnnConfig::gpu()] {
            run(
                make_graph(DataType::Int32, &[3], &[1, 4], Some(indices)),
                config,
                input.clone(),
                &expected,
            );
        }

        let wide = [i64::MIN + 7, (1 << 60) + 1, i64::MAX];
        let wide_graph = make_graph(DataType::Int64, &[3], &[1, 4], Some(indices));
        let input = Tensor::from_raw(
            DataType::Int64,
            vec![3],
            &wide.map(i64::to_le_bytes).concat(),
        )
        .unwrap();
        let expected = [wide[2], wide[0], wide[2], wide[1]]
            .map(i64::to_le_bytes)
            .concat();
        run(
            wide_graph.clone(),
            QnnConfig::gpu(),
            input.clone(),
            &expected,
        );
        let bits = [
            (-0.0f64).to_bits(),
            1.0f64.next_up().to_bits(),
            0x7ff8_0000_0000_0042,
        ];
        let float_graph = make_graph(DataType::Float64, &[3], &[1, 4], Some(indices));
        let float_input = Tensor::from_raw(
            DataType::Float64,
            vec![3],
            &bits.map(u64::to_le_bytes).concat(),
        )
        .unwrap();
        let float_expected = [bits[2], bits[0], bits[2], bits[1]]
            .map(u64::to_le_bytes)
            .concat();
        run(float_graph, QnnConfig::gpu(), float_input, &float_expected);

        let graph = make_graph(DataType::Int64, &[3], &[1, 4], None);
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        for invalid in [-1, 3, 1_i64 << 32, i64::MIN] {
            let bytes = [2, invalid, 2, 1].map(i64::to_le_bytes).concat();
            let indices = Tensor::from_raw(DataType::Int64, vec![2, 2], &bytes).unwrap();
            let error = session
                .run(&[("x", &input), ("indices", &indices)])
                .unwrap_err();
            assert!(error.to_string().contains("outside 0..3"), "{error}");
        }
        let bytes = indices.map(i64::to_le_bytes).concat();
        let indices_input = Tensor::from_raw(DataType::Int64, vec![2, 2], &bytes).unwrap();
        let output = session
            .run(&[("x", &input), ("indices", &indices_input)])
            .unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].as_bytes(), expected);
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 5);

        let bits = [
            0x8000_0000u32,
            1.0f32.to_bits(),
            0x7fc0_0042,
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            0x7fc0_0081,
        ];
        let float_graph = make_graph(DataType::Float32, &[2, 3], &[2, 4], Some(indices));
        let expected = [
            bits[2], bits[0], bits[2], bits[1], bits[5], bits[3], bits[5], bits[4],
        ]
        .map(u32::to_le_bytes)
        .concat();
        let input = Tensor::from_raw(
            DataType::Float32,
            vec![2, 3],
            &bits.map(u32::to_le_bytes).concat(),
        )
        .unwrap();
        run(float_graph.clone(), QnnConfig::gpu(), input, &expected);

        for (config, graph, message) in [
            (QnnConfig::htp(), float_graph, "preserves the input bits"),
            (QnnConfig::htp(), wide_graph, "preserves the input bits"),
            (
                QnnConfig::htp(),
                make_graph(DataType::Int32, &[3], &[1, 4], Some([2, -1, 2, 1])),
                "indices[1]=-1",
            ),
            (
                QnnConfig::htp(),
                make_graph(DataType::Int32, &[3], &[1, 4], None),
                "runtime index validation",
            ),
        ] {
            let (runtime, _) = mock_runtime(config, false, false, false);
            let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
                .into_values()
                .next()
                .unwrap()
                .expect_err("unsafe feature gather must not be lowered");
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn group_norm_converts_and_runs_with_stash_precision_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        for (opset, dtype, stash, expected) in [
            (18, DataType::Float16, None, [0.25, 0.25]),
            (21, DataType::Float16, None, [-0.75, 0.25]),
            (21, DataType::Float32, Some(10), [0.25, -0.75]),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("", opset);
            let affine = if opset == 18 { 1 } else { 2 };
            let x = add_val(&mut graph, "x", dtype, &[1, 2, 1]);
            let scale = add_val(&mut graph, "scale", dtype, &[affine]);
            let bias = add_val(&mut graph, "bias", dtype, &[affine]);
            let y = add_val(&mut graph, "y", dtype, &[1, 2, 1]);
            graph.set_inputs(vec![x, scale, bias]);
            graph.set_outputs(vec![y]);
            let mut node = Node::new(
                NodeId(0),
                "GroupNormalization",
                vec![Some(x), Some(scale), Some(bias)],
                vec![y],
            );
            node.attributes
                .insert("num_groups".into(), Attribute::Int(1));
            node.attributes
                .insert("epsilon".into(), Attribute::Float(0.75));
            if let Some(stash) = stash {
                node.attributes
                    .insert("stash_type".into(), Attribute::Int(stash));
            }
            graph.insert_node(node);
            let mut cpu = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap();
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut qnn = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(qnn.graph().opset_import(""), Some(29));
            let nodes = qnn.graph().nodes();
            assert!(!nodes.is_empty());
            assert!(
                nodes
                    .values()
                    .all(|node| crate::compiled_qnn_backend(node) == Some(QnnBackendKind::Gpu))
            );
            let encode = |values: &[f32]| -> Vec<u8> {
                if dtype == DataType::Float16 {
                    values
                        .iter()
                        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                        .collect()
                } else {
                    values.iter().flat_map(|x| x.to_le_bytes()).collect()
                }
            };
            let x = Tensor::from_raw(dtype, vec![1, 2, 1], &encode(&[0.0, 300.0])).unwrap();
            let scale =
                Tensor::from_raw(dtype, vec![affine], &encode(&[1.0, 1.0][..affine])).unwrap();
            let bias =
                Tensor::from_raw(dtype, vec![affine], &encode(&[0.25, -0.75][..affine])).unwrap();
            let feeds = [("x", &x), ("scale", &scale), ("bias", &bias)];
            let output = qnn.run(&feeds).unwrap();
            assert_eq!(
                output[0].as_bytes(),
                encode(&expected),
                "{dtype:?} stash={stash:?}"
            );
            assert_eq!(output[0].as_bytes(), cpu.run(&feeds).unwrap()[0].as_bytes());
            assert!(telemetry.lock().unwrap().graphs_executed > 0);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn static_gather_indices_preserve_negative_indexing_when_narrowed() {
        use crate::lowering::{LoweredTensor, lower_standard_node};

        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let x = add_val(&mut graph, "x", DataType::Float32, &[3]);
        let indices = add_val(&mut graph, "indices", DataType::Int64, &[2]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[2]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let node = Node::new(NodeId(0), "Gather", vec![Some(x), Some(indices)], vec![y]);
        let set_indices = |graph: &mut Graph, values: [i64; 2]| {
            set_inline_init(
                graph,
                indices,
                DataType::Int64,
                vec![2],
                values.map(i64::to_le_bytes).concat(),
            );
        };
        let lower = |graph: &Graph| lower_standard_node(&QnnConfig::gpu(), graph, &node, None);
        set_indices(&mut graph, [-1, 0]);
        let unit = lower(&graph).unwrap();
        let LoweredTensor::StaticConstant {
            data_type, bytes, ..
        } = &unit.ops[0].inputs[1]
        else {
            panic!("expected immutable, normalized Gather indices");
        };
        assert_eq!(*data_type, QNN_DATATYPE_INT_32);
        assert_eq!(bytes, &[2i32, 0].map(i32::to_le_bytes).concat());

        set_indices(&mut graph, [0, i64::MIN]);
        let error = lower(&graph).expect_err("invalid immutable index");
        assert!(
            error.to_string().contains("out of range for axis dim 3"),
            "{error}"
        );

        graph.add_input(indices);
        let unit = lower(&graph).unwrap();
        assert!(unit.ops.iter().flat_map(|op| &op.inputs).any(|tensor| {
            matches!(tensor, LoweredTensor::OnnxValue { value_id, data_type: QNN_DATATYPE_INT_64, .. } if *value_id == indices)
        }));
        assert_eq!(
            unit.ops.last().unwrap().inputs[1].data_type(),
            QNN_DATATYPE_INT_32
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn gather_validates_runtime_int64_indices_and_wraps_negatives_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        let mut graph = Graph::new();
        graph.set_opset_import("", 11);
        let data = add_val(&mut graph, "data", DataType::Int32, &[2, 3]);
        let index = add_val(&mut graph, "indices", DataType::Int64, &[2, 2]);
        let output = add_val(&mut graph, "output", DataType::Int32, &[2, 2, 2]);
        graph.set_inputs(vec![data, index]);
        graph.set_outputs(vec![output]);
        let mut node = Node::new(
            NodeId(0),
            "Gather",
            vec![Some(data), Some(index)],
            vec![output],
        );
        node.attributes.insert("axis".into(), Attribute::Int(-1));
        graph.insert_node(node);
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import(""), Some(29));
        assert!(session.execution_provider_fallback_report().is_none());
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let data = Tensor::from_raw(
            DataType::Int32,
            vec![2, 3],
            &[16_777_217, 1, i32::MIN, 2, 3, i32::MAX]
                .map(i32::to_le_bytes)
                .concat(),
        )
        .unwrap();
        let index = |values: [i64; 4]| {
            Tensor::from_raw(
                DataType::Int64,
                vec![2, 2],
                &values.map(i64::to_le_bytes).concat(),
            )
            .unwrap()
        };
        for invalid in [-4, 3, i64::MIN, i64::MAX, 1_i64 << 32] {
            let indices = index([-3, invalid, -1, 2]);
            let err = session
                .run(&[("data", &data), ("indices", &indices)])
                .unwrap_err();
            assert!(err.to_string().contains("outside -3..3"), "{err}");
        }
        let indices = index([-3, 0, -1, 2]);
        let out = session
            .run(&[("data", &data), ("indices", &indices)])
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].shape, [2, 2, 2]);
        assert_eq!(
            out[0].as_bytes(),
            [
                16_777_217,
                16_777_217,
                i32::MIN,
                i32::MIN,
                2,
                2,
                i32::MAX,
                i32::MAX
            ]
            .map(i32::to_le_bytes)
            .concat()
        );
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 6);
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_linear_classifier_keeps_exact_labels_and_ordered_winners_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        let make_graph = |transform, intercepts: Vec<f32>, one_margin| {
            let class_labels = if one_margin {
                vec![i64::MAX, i64::MAX - 1]
            } else {
                vec![i64::MAX, i64::MAX - 1, i64::MIN + 7]
            };
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", DataType::Int32, &[3, 2]);
            let labels = add_val(&mut graph, "labels", DataType::Int64, &[3]);
            let scores = add_val(
                &mut graph,
                "scores",
                DataType::Float32,
                &[3, class_labels.len()],
            );
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![labels, scores]);
            let mut node = Node::new(
                NodeId(0),
                "LinearClassifier",
                vec![Some(x)],
                vec![labels, scores],
            );
            node.set_domain("ai.onnx.ml");
            for (name, value) in [
                (
                    "coefficients",
                    Attribute::Floats(if one_margin {
                        vec![1.0, 0.0]
                    } else {
                        vec![1.0, 0.0, 1.0, 1.0, -1.0, 0.0]
                    }),
                ),
                ("intercepts", Attribute::Floats(intercepts)),
                ("classlabels_ints", Attribute::Ints(class_labels)),
                ("post_transform", Attribute::String(transform)),
            ] {
                node.attributes.insert(name.into(), value);
            }
            graph.insert_node(node);
            graph
        };
        let x = Tensor::from_raw(
            DataType::Int32,
            vec![3, 2],
            &[2, 0, 0, 2, -1, 0].map(i32::to_le_bytes).concat(),
        )
        .unwrap();
        for (transform, intercepts, one_margin, winners) in [
            (
                "SOFTMAX",
                vec![0.0, 0.0, 0.0],
                false,
                [i64::MAX, i64::MAX - 1, i64::MIN + 7],
            ),
            (
                "NONE",
                vec![0.0, f32::NAN, 1.0],
                false,
                [i64::MAX, i64::MIN + 7, i64::MIN + 7],
            ),
            ("NONE", vec![f32::NAN, 0.0, 0.0], false, [i64::MAX; 3]),
            ("SOFTMAX", vec![], true, [i64::MAX - 1, i64::MAX, i64::MAX]),
            (
                "LOGISTIC",
                vec![0.0],
                true,
                [i64::MAX - 1, i64::MAX, i64::MAX],
            ),
        ] {
            let graph = make_graph(transform.into(), intercepts, one_margin);
            let mut cpu = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap();
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut qnn = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
            let nodes = qnn.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let actual = qnn.run(&[("x", &x)]).unwrap();
            let expected = cpu.run(&[("x", &x)]).unwrap();
            assert_eq!(actual[0].shape, [3]);
            assert_eq!(actual[1].shape, [3, if one_margin { 2 } else { 3 }]);
            assert_eq!(actual[0].as_bytes(), winners.map(i64::to_le_bytes).concat());
            assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
            for (actual, expected) in actual[1]
                .to_vec_f32()
                .into_iter()
                .zip(expected[1].to_vec_f32())
            {
                assert!(
                    (actual - expected).abs() <= 1e-6 || (actual.is_nan() && expected.is_nan()),
                    "{actual} != {expected}"
                );
            }
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }

        let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let graph = make_graph("PROBIT".into(), vec![], true);
        let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
            .into_values()
            .next()
            .unwrap()
            .expect_err("one-margin PROBIT has no supported score layout");
        assert!(error.to_string().contains("one-margin PROBIT"), "{error}");
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_host_maps_bridge_exclusive_qnn_tensor_partitions() {
        use nxrt_ir::onnx::{TypeProto, type_proto};
        use nxrt_session::map_sequence::{MapKeys, MapValue, MapValues};
        use nxrt_session::{InferenceSession, Tensor};

        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let provider = Arc::new(QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime).unwrap(),
            None,
        ));
        let build = |graph| {
            InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(provider.clone())
                .build()
                .unwrap()
        };
        let check_plan = |session: &InferenceSession, map_op| {
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(session.execution_provider_fallback_report().is_none());
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 2);
            assert!(nodes.values().any(|node| node.op_type == map_op));
            assert_eq!(
                nodes
                    .values()
                    .filter(|node| crate::compiled_qnn_backend(node) == Some(QnnBackendKind::Gpu))
                    .count(),
                1
            );
        };
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Float32, &[2, 1]);
        let labels = add_val(&mut graph, "labels", DataType::Int64, &[2]);
        let scores = add_val(&mut graph, "scores", DataType::Float32, &[2, 2]);
        let maps = add_val(&mut graph, "maps", DataType::Undefined, &[]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![labels, maps]);
        let mut classifier = Node::new(
            NodeId(0),
            "LinearClassifier",
            vec![Some(x)],
            vec![labels, scores],
        );
        classifier.set_domain("ai.onnx.ml");
        classifier.attributes.extend([
            ("coefficients".into(), Attribute::Floats(vec![1.0, -1.0])),
            ("intercepts".into(), Attribute::Floats(vec![0.0, 0.0])),
            ("classlabels_ints".into(), Attribute::Ints(vec![42, -7])),
        ]);
        graph.insert_node(classifier);
        let mut zip = Node::new(NodeId(0), "ZipMap", vec![Some(scores)], vec![maps]);
        zip.set_domain("ai.onnx.ml");
        zip.attributes
            .insert("classlabels_int64s".into(), Attribute::Ints(vec![42, -7]));
        graph.insert_node(zip);
        let mut classified = build(graph);
        check_plan(&classified, "ZipMap");
        let input = Tensor::from_f32(&[2, 1], &[2.0, -3.0]).unwrap();
        let output = classified.run_outputs(&[("x", &input)]).unwrap();
        assert_eq!(output[0].as_tensor().unwrap().to_vec_i64(), [42, -7]);
        let maps = output[1].as_map_sequence().unwrap();
        assert!(matches!(maps.keys(), MapKeys::Int64(keys) if keys == &[-7, 42]));
        assert_eq!(maps.values_at(0), Some([-2.0, 2.0].as_slice()));
        assert_eq!(maps.values_at(1), Some([3.0, -3.0].as_slice()));

        let mut graph = Graph::new();
        graph.set_opset_import("", 18);
        graph.set_opset_import("ai.onnx.ml", 1);
        let map = add_val(&mut graph, "map", DataType::Undefined, &[]);
        graph.value_mut(map).set_declared_type(Some(TypeProto {
            value: Some(type_proto::Value::MapType(Box::new(type_proto::Map {
                key_type: DataType::Int64.to_onnx(),
                value_type: Some(Box::new(TypeProto {
                    value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                        elem_type: DataType::Float32.to_onnx(),
                        shape: None,
                    })),
                    ..Default::default()
                })),
            }))),
            ..Default::default()
        }));
        let values = add_val(&mut graph, "values", DataType::Float32, &[1, 2]);
        let output = add_val(&mut graph, "output", DataType::Float32, &[1, 2]);
        graph.set_inputs(vec![map]);
        graph.set_outputs(vec![output]);
        let mut cast = Node::new(NodeId(0), "CastMap", vec![Some(map)], vec![values]);
        cast.set_domain("ai.onnx.ml");
        graph.insert_node(cast);
        add_op(&mut graph, "Relu", vec![Some(values)], vec![Some(output)]);
        let mut rectified = build(graph);
        check_plan(&rectified, "CastMap");
        let map = MapValue::from_entries(
            MapKeys::Int64(vec![42, -7]),
            MapValues::Float32(vec![5.0, -4.0].into()),
        )
        .unwrap();
        let result = rectified
            .run_outputs_with_maps(&[], &[("map", &map)])
            .unwrap();
        assert_eq!(result[0].as_tensor().unwrap().to_vec_f32(), [0.0, 5.0]);
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 2);
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_svm_direct_classifier_uses_legacy_binary_threshold_before_post_transform() {
        use nxrt_session::{InferenceSession, Tensor};

        let class0 = i64::MAX - 1;
        let class1 = i64::MIN + 7;
        let x = Tensor::from_f32(&[3, 1], &[0.0, 0.25, -1.0]).unwrap();
        for (second_weight, bias, probability_attrs, winners) in [
            (0.0, 0.25, false, [class0, class1, class1]),
            (-1.0, 0.0, false, [class0, class1, class1]),
            (0.0, 0.25, true, [class0, class0, class1]),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let features = add_val(&mut graph, "x", DataType::Float32, &[3, 1]);
            let labels = add_val(&mut graph, "labels", DataType::Int64, &[3]);
            let scores = add_val(&mut graph, "scores", DataType::Float32, &[3, 2]);
            graph.set_inputs(vec![features]);
            graph.set_outputs(vec![labels, scores]);
            let mut node = Node::new(
                NodeId(0),
                "SVMClassifier",
                vec![Some(features)],
                vec![labels, scores],
            );
            node.set_domain("ai.onnx.ml");
            node.attributes.extend([
                (
                    "coefficients".into(),
                    Attribute::Floats(vec![1.0, second_weight]),
                ),
                ("rho".into(), Attribute::Floats(vec![bias])),
                (
                    "classlabels_ints".into(),
                    Attribute::Ints(vec![class0, class1]),
                ),
                (
                    "post_transform".into(),
                    Attribute::String("LOGISTIC".into()),
                ),
            ]);
            if probability_attrs {
                node.attributes
                    .insert("prob_a".into(), Attribute::Floats(vec![1.0]));
                node.attributes
                    .insert("prob_b".into(), Attribute::Floats(vec![0.0]));
            }
            graph.insert_node(node);
            let mut cpu = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap();
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut qnn = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
            let nodes = qnn.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let actual = qnn.run(&[("x", &x)]).unwrap();
            let expected = cpu.run(&[("x", &x)]).unwrap();
            assert_eq!(actual[0].shape, [3]);
            assert_eq!(actual[1].shape, [3, 2]);
            assert_eq!(actual[0].as_bytes(), winners.map(i64::to_le_bytes).concat());
            assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
            for (actual, expected) in actual[1]
                .to_vec_f32()
                .into_iter()
                .zip(expected[1].to_vec_f32())
            {
                assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
            }
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_svm_linear_support_votes_preserve_margin_precision_and_first_tie() {
        use nxrt_session::{InferenceSession, Tensor};

        let all_labels = [i64::MAX - 1, i64::MIN + 7, (1 << 60) + 1, -77];
        let huge = 2.0f32.powi(60);
        for (counts, weights, expected_labels, expected_scores) in [
            (
                vec![1, 2],
                vec![huge, -huge, 1.0],
                vec![all_labels[0], all_labels[1], all_labels[1]],
                vec![-1.0, 1.0, 1.0, -1.0, -0.0, 0.0],
            ),
            (
                vec![1, 2, 0],
                vec![16_777_216.0, 1.0, -16_777_216.0, -1.0, 2.0, 0.0],
                vec![all_labels[0], all_labels[0], all_labels[2]],
                vec![1.0, -1.0, 2.0, -1.0, 1.0, -2.0, 0.0, 0.0, 0.0],
            ),
            (
                vec![1, 2, 0, 0],
                vec![
                    16_777_216.0,
                    1.0,
                    -16_777_216.0,
                    -1.0,
                    2.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                vec![all_labels[3]; 3],
                vec![
                    1.0, -1.0, 0.0, 2.0, 0.0, 0.0, -1.0, 1.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0,
                ],
            ),
        ] {
            let classes = counts.len();
            let pair_count = classes * (classes - 1) / 2;
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", DataType::Float32, &[3, 1]);
            let labels = add_val(&mut graph, "labels", DataType::Int64, &[3]);
            let scores = add_val(
                &mut graph,
                "scores",
                DataType::Float32,
                &[3, expected_scores.len() / 3],
            );
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![labels, scores]);
            let mut node = Node::new(
                NodeId(0),
                "SVMClassifier",
                vec![Some(x)],
                vec![labels, scores],
            );
            node.set_domain("ai.onnx.ml");
            node.attributes.extend([
                (
                    "classlabels_ints".into(),
                    Attribute::Ints(all_labels[..classes].to_vec()),
                ),
                ("vectors_per_class".into(), Attribute::Ints(counts)),
                ("support_vectors".into(), Attribute::Floats(vec![1.0; 3])),
                ("coefficients".into(), Attribute::Floats(weights)),
                ("rho".into(), Attribute::Floats(vec![0.0; pair_count])),
            ]);
            graph.insert_node(node);
            if classes == 2 {
                let config = QnnConfig::gpu();
                let policy = MockPolicy {
                    backend_id: config.backend.expected_backend_id(),
                    reject_float64_outputs: true,
                    ..Default::default()
                };
                let (without_float64, _) = mock_runtime_with_policy(config, policy);
                let error = crate::lowering::lower_graph_candidates(&without_float64, &graph, None)
                    .into_values()
                    .next()
                    .unwrap()
                    .expect_err(
                        "Adreno voting must decline when validation rejects Float64 output",
                    );
                assert!(error.to_string().contains("Cast"), "{error}");
            }
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(Arc::clone(&runtime)).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(session.execution_provider_fallback_report().is_none());
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let input = Tensor::from_f32(&[3, 1], &[1.0, -1.0, 0.0]).unwrap();
            let actual = session.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].to_vec_i64(), expected_labels);
            assert_eq!(actual[1].to_vec_f32(), expected_scores);
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_svm_binary_calibration_keeps_raw_votes_and_reference_probabilities() {
        use nxrt_session::{InferenceSession, Tensor};

        let names = [i64::MAX - 3, i64::MIN + 7];
        let rows = [
            f32::NEG_INFINITY,
            -10.0,
            -0.01,
            0.0,
            0.01,
            1.0,
            f32::INFINITY,
            f32::NAN,
        ];
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Float32, &[rows.len(), 1]);
        let labels = add_val(&mut graph, "labels", DataType::Int64, &[rows.len()]);
        let scores = add_val(&mut graph, "scores", DataType::Float32, &[rows.len(), 2]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![labels, scores]);
        let mut node = Node::new(
            NodeId(0),
            "SVMClassifier",
            vec![Some(x)],
            vec![labels, scores],
        );
        node.set_domain("ai.onnx.ml");
        node.attributes.extend([
            ("classlabels_ints".into(), Attribute::Ints(names.to_vec())),
            ("vectors_per_class".into(), Attribute::Ints(vec![1, 1])),
            ("support_vectors".into(), Attribute::Floats(vec![1.0, -1.0])),
            ("coefficients".into(), Attribute::Floats(vec![1.0, -1.0])),
            ("rho".into(), Attribute::Floats(vec![0.0])),
            ("prob_a".into(), Attribute::Floats(vec![1.0])),
            ("prob_b".into(), Attribute::Floats(vec![0.005])),
        ]);
        graph.insert_node(node);
        let input = Tensor::from_f32(&[rows.len(), 1], &rows).unwrap();
        let expected = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .build()
            .unwrap()
            .run(&[("x", &input)])
            .unwrap();
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut qnn = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(qnn.execution_provider_fallback_report().is_none());
        let nodes = qnn.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            crate::compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let result = qnn.run(&[("x", &input)]).unwrap();
        assert_eq!(result[0].as_bytes(), expected[0].as_bytes());
        let actual_scores = result[1].to_vec_f32();
        let expected_scores = expected[1].to_vec_f32();
        assert_eq!(actual_scores.len(), expected_scores.len());
        for (pair, (&got, &expected)) in actual_scores.iter().zip(&expected_scores).enumerate() {
            assert!(
                got.to_bits() == expected.to_bits() || (got.is_nan() && expected.is_nan()),
                "score {pair}: {got} != {expected}"
            );
        }
        assert_eq!(result[0].to_vec_i64()[5], names[0]);
        assert!(
            actual_scores[10] < actual_scores[11],
            "probability must not select the label"
        );
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_svm_multiclass_calibration_matches_reference_and_bounds_the_unroll() {
        use nxrt_session::{InferenceSession, Tensor};

        let all_labels = [i64::MAX - 3, i64::MIN + 7, (1 << 62) + 11, 42, -17, -55, 33];
        let rows = [-128.0, -0.5, 0.0, 0.75, 128.0, f32::NAN];
        for classes in [3, 4, 5, 6, 7] {
            let pairs = classes * (classes - 1) / 2;
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", DataType::Float32, &[rows.len(), 1]);
            let y = add_val(&mut graph, "labels", DataType::Int64, &[rows.len()]);
            let z = add_val(
                &mut graph,
                "scores",
                DataType::Float32,
                &[rows.len(), classes],
            );
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y, z]);
            let mut node = Node::new(NodeId(0), "SVMClassifier", vec![Some(x)], vec![y, z]);
            node.set_domain("ai.onnx.ml");
            let mut counts = vec![1; classes];
            counts[1] = 0;
            let coefficient = |i| ((i % 7) as f32 - 3.0) * 0.25;
            node.attributes.extend([
                (
                    "classlabels_ints".into(),
                    Attribute::Ints(all_labels[..classes].to_vec()),
                ),
                ("vectors_per_class".into(), Attribute::Ints(counts)),
                (
                    "support_vectors".into(),
                    Attribute::Floats([-2.0, 1.0, 0.5, -1.0, -4.0, 1.25][..classes - 1].to_vec()),
                ),
                (
                    "coefficients".into(),
                    Attribute::Floats((0..(classes - 1).pow(2)).map(coefficient).collect()),
                ),
                (
                    "rho".into(),
                    Attribute::Floats((0..pairs).map(|i| (i as f32 - 1.0) * 0.125).collect()),
                ),
                (
                    "prob_a".into(),
                    Attribute::Floats((0..pairs).map(|i| [-1.0, 0.5, 0.0][i % 3]).collect()),
                ),
                (
                    "prob_b".into(),
                    Attribute::Floats((0..pairs).map(|i| i as f32 * -0.125).collect()),
                ),
            ]);
            graph.insert_node(node);
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            if classes == 7 {
                let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
                    .into_values()
                    .next()
                    .unwrap()
                    .expect_err(
                        "coupling beyond the graph budget must be declined before compilation",
                    );
                assert!(
                    error.to_string().contains("unrolled graph budget"),
                    "{error}"
                );
                continue;
            }
            let input = Tensor::from_f32(&[rows.len(), 1], &rows).unwrap();
            let expected = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap()
                .run(&[("x", &input)])
                .unwrap();
            let mut qnn = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(qnn.execution_provider_fallback_report().is_none());
            let nodes = qnn.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let actual = qnn.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
            assert_eq!(actual[1].shape, expected[1].shape);
            for (index, (got, want)) in actual[1]
                .to_vec_f32()
                .into_iter()
                .zip(expected[1].to_vec_f32())
                .enumerate()
            {
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "{classes} classes, probability {index}: {got} != {want}"
                );
            }
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_svm_nonlinear_support_responses_match_the_cpu_reference() {
        use nxrt_session::{InferenceSession, Tensor};

        let labels = [i64::MAX - 1, i64::MIN + 7];
        let integers = |values: [i32; 3]| {
            Tensor::from_raw(
                DataType::Int32,
                vec![3, 1],
                &values.map(i32::to_le_bytes).concat(),
            )
            .unwrap()
        };
        for (kind, input, vectors, parameters, rho) in [
            (
                "RBF",
                integers([16_777_217, 16_777_218, 16_777_215]),
                vec![16_777_216.0, 16_777_216.0],
                vec![0.5, 0.0, 0.0],
                -0.75,
            ),
            (
                "RBF",
                Tensor::from_raw(
                    DataType::Float64,
                    vec![3, 1],
                    &[16_777_217.0f64, 16_777_218.0, 16_777_215.0]
                        .map(f64::to_le_bytes)
                        .concat(),
                )
                .unwrap(),
                vec![16_777_216.0, 16_777_216.0],
                vec![0.5, 0.0, 0.0],
                -0.75,
            ),
            (
                "RBF",
                Tensor::from_f32(&[3, 1], &[0.0, 1.0, 2.0]).unwrap(),
                vec![0.0, 1.0],
                vec![0.5, 0.0, 0.0],
                -0.75,
            ),
            (
                "POLY",
                integers([0, 1, 2]),
                vec![1.0, -1.0],
                vec![0.5, 0.25, 3.0],
                -0.5,
            ),
            (
                "SIGMOID",
                Tensor::from_f32(&[3, 1], &[-2.5, 0.0, 3.0]).unwrap(),
                vec![1.0, 2.0],
                vec![0.25, 0.5, 0.0],
                -0.25,
            ),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", input.dtype, &[3, 1]);
            let y = add_val(&mut graph, "labels", DataType::Int64, &[3]);
            let z = add_val(&mut graph, "scores", DataType::Float32, &[3, 2]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y, z]);
            let mut node = Node::new(NodeId(0), "SVMClassifier", vec![Some(x)], vec![y, z]);
            node.set_domain("ai.onnx.ml");
            node.attributes.extend([
                ("classlabels_ints".into(), Attribute::Ints(labels.to_vec())),
                ("support_vectors".into(), Attribute::Floats(vectors)),
                ("vectors_per_class".into(), Attribute::Ints(vec![1, 1])),
                ("coefficients".into(), Attribute::Floats(vec![1.0, 0.0])),
                ("rho".into(), Attribute::Floats(vec![rho])),
                ("kernel_type".into(), Attribute::String(kind.into())),
                ("kernel_params".into(), Attribute::Floats(parameters)),
            ]);
            graph.insert_node(node);
            let expected = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap()
                .run(&[("x", &input)])
                .unwrap();
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            assert!(session.execution_provider_fallback_report().is_none());
            let actual = session.run(&[("x", &input)]).unwrap();
            if kind == "RBF" && input.dtype == DataType::Float64 {
                assert_eq!(actual[0].to_vec_i64(), [labels[0], labels[1], labels[1]]);
            }
            assert_eq!(actual[0].as_bytes(), expected[0].as_bytes(), "{kind}");
            assert_eq!(actual[1].as_bytes(), expected[1].as_bytes(), "{kind}");
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_classifiers_round_wide_features_once_before_projection_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        let wide_keys = (1_i64 << 60) + (1_i64 << 36) + 1;
        let slightly_above_midpoint = f64::from_bits((1.0f64 + 2.0f64.powi(-24)).to_bits() + 1);
        for (dtype, bytes, scale) in [
            (
                DataType::Int64,
                [wide_keys, -wide_keys].map(i64::to_le_bytes).concat(),
                2.0f32.powi(-60),
            ),
            (
                DataType::Float64,
                [slightly_above_midpoint, -slightly_above_midpoint]
                    .map(f64::to_le_bytes)
                    .concat(),
                1.0,
            ),
        ] {
            for op in ["LinearClassifier", "SVMClassifier"] {
                let mut graph = Graph::new();
                graph.set_opset_import("ai.onnx.ml", 1);
                let x = add_val(&mut graph, "x", dtype, &[2, 1]);
                let y = add_val(&mut graph, "labels", DataType::Int64, &[2]);
                let z = add_val(&mut graph, "scores", DataType::Float32, &[2, 2]);
                graph.set_inputs(vec![x]);
                graph.set_outputs(vec![y, z]);
                let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y, z]);
                node.set_domain("ai.onnx.ml");
                node.attributes.extend([
                    (
                        "classlabels_ints".into(),
                        Attribute::Ints(vec![i64::MAX - 1, i64::MIN + 7]),
                    ),
                    ("coefficients".into(), Attribute::Floats(vec![scale, 0.0])),
                ]);
                if op == "LinearClassifier" {
                    node.attributes
                        .insert("intercepts".into(), Attribute::Floats(vec![0.0, 0.0]));
                } else {
                    node.attributes
                        .insert("rho".into(), Attribute::Floats(vec![0.0]));
                }
                graph.insert_node(node);
                let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
                let mut session = InferenceSession::builder()
                    .model_graph(graph, Default::default())
                    .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                        QnnSharedContext::new(runtime).unwrap(),
                        None,
                    )))
                    .build()
                    .unwrap();
                assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
                assert!(session.execution_provider_fallback_report().is_none());
                assert_eq!(
                    crate::compiled_qnn_backend(session.graph().nodes().values().next().unwrap()),
                    Some(QnnBackendKind::Gpu)
                );
                let x = Tensor::from_raw(dtype, vec![2, 1], &bytes).unwrap();
                let outputs = session.run(&[("x", &x)]).unwrap();
                let rounded = 1.0f32.next_up();
                assert_eq!(
                    outputs[1].to_vec_f32(),
                    [rounded, 0.0, -rounded, 0.0],
                    "{op} {dtype:?}"
                );
                assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_float64_softmax_preserves_wide_logits_mask_cutoff_and_invalid_rows() {
        use nxrt_session::{InferenceSession, Tensor};

        let cutoff = nxrt_ep_ops::score_transform::SOFTMAX_ZERO_EPSILON;
        for (transform, width, values, coefficients, bias) in [
            (
                "SOFTMAX",
                1,
                vec![2.0f64.powi(30), -2.0f64.powi(30)],
                vec![1.0, 1.0, 0.0],
                vec![0.0, 1.0, 0.0],
            ),
            (
                "SOFTMAX_ZERO",
                3,
                vec![
                    -1000.0,
                    -1001.0,
                    cutoff,
                    -1000.0,
                    -1001.0,
                    cutoff.next_up(),
                    0.0,
                    -0.0,
                    cutoff,
                ],
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                vec![0.0; 3],
            ),
            (
                "SOFTMAX",
                1,
                vec![1.0],
                vec![1.0, 1.0, 0.0],
                vec![0.0, f32::NAN, 1.0],
            ),
            (
                "SOFTMAX_ZERO",
                1,
                vec![1.0],
                vec![1.0, 1.0, 0.0],
                vec![0.0, f32::INFINITY, 0.0],
            ),
        ] {
            let rows = values.len() / width;
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let x = add_val(&mut graph, "x", DataType::Float64, &[rows, width]);
            let y = add_val(&mut graph, "y", DataType::Float32, &[rows, 3]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            let mut node = Node::new(NodeId(0), "LinearRegressor", vec![Some(x)], vec![y]);
            node.set_domain("ai.onnx.ml");
            node.attributes.extend([
                ("targets".into(), Attribute::Int(3)),
                ("coefficients".into(), Attribute::Floats(coefficients)),
                ("intercepts".into(), Attribute::Floats(bias)),
                ("post_transform".into(), Attribute::String(transform.into())),
            ]);
            graph.insert_node(node);
            let bytes: Vec<_> = values.into_iter().flat_map(f64::to_le_bytes).collect();
            let input = Tensor::from_raw(DataType::Float64, vec![rows, width], &bytes).unwrap();
            let expected = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap()
                .run(&[("x", &input)])
                .unwrap();
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut qnn = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(qnn.execution_provider_fallback_report().is_none());
            assert_eq!(
                crate::compiled_qnn_backend(qnn.graph().nodes().values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let actual = qnn.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].shape, expected[0].shape);
            for (got, want) in actual[0]
                .to_vec_f32()
                .into_iter()
                .zip(expected[0].to_vec_f32())
            {
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "{transform}: {got} != {want}"
                );
            }
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_regression_converts_and_runs_without_narrowing_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        let make_graph = |op,
                          dtype,
                          input_shape: &[usize],
                          output_shape: &[usize],
                          attributes: Vec<(&str, Attribute)>| {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 1);
            let input = add_val(&mut graph, "x", dtype, input_shape);
            let output = add_val(&mut graph, "y", DataType::Float32, output_shape);
            graph.add_input(input);
            graph.add_output(output);
            let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
            node.set_domain("ai.onnx.ml");
            node.attributes.extend(
                attributes
                    .into_iter()
                    .map(|(name, attr)| (name.into(), attr)),
            );
            graph.insert_node(node);
            graph
        };
        let run = |graph, input: Tensor| {
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(
                crate::compiled_qnn_backend(partition),
                Some(QnnBackendKind::Gpu)
            );
            let values = session.run(&[("x", &input)]).unwrap()[0].to_vec_f32();
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
            values
        };

        let normalized = make_graph(
            "LinearRegressor",
            DataType::Float32,
            &[2, 1],
            &[2, 3],
            vec![
                (
                    "coefficients",
                    Attribute::Floats(vec![-1000.0, -1001.0, 0.0]),
                ),
                ("targets", Attribute::Int(3)),
                ("post_transform", Attribute::String("SOFTMAX_ZERO".into())),
            ],
        );
        for config in [
            QnnConfig::htp(),
            QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
        ] {
            let (runtime, _) = mock_runtime(config, false, false, false);
            let lowering_error =
                crate::lowering::lower_graph_candidates(&runtime, &normalized, None)
                    .into_values()
                    .next()
                    .unwrap()
                    .expect_err("reduced-precision lowerings must decline Float32 regression");
            assert!(
                lowering_error
                    .to_string()
                    .contains("user-provided precision"),
                "{lowering_error}"
            );
            let error = InferenceSession::builder()
                .model_graph(normalized.clone(), Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .err()
                .expect("Float32 regression cannot silently narrow to FP16");
            assert!(error.to_string().contains("LinearRegressor"), "{error}");
        }
        let scores = run(normalized, Tensor::from_f32(&[2, 1], &[1.0, 0.0]).unwrap());
        assert!((scores[0] - 0.731_058_6).abs() <= 1e-6);
        assert!((scores[1] - 0.268_941_4).abs() <= 1e-6);
        assert_eq!(scores[2], 0.0);
        assert!(scores[3..].iter().all(|score| score.is_nan()));

        let affine = make_graph(
            "LinearRegressor",
            DataType::Int32,
            &[2],
            &[1, 2],
            vec![
                ("coefficients", Attribute::Floats(vec![1.0, -1.0, 2.0, 1.0])),
                ("intercepts", Attribute::Floats(vec![0.5, -1.0])),
                ("targets", Attribute::Int(2)),
            ],
        );
        let bytes = [1i32, 2].map(i32::to_le_bytes).concat();
        assert_eq!(
            run(
                affine,
                Tensor::from_raw(DataType::Int32, vec![2], &bytes).unwrap()
            ),
            [-0.5, 3.0],
        );

        let svm = make_graph(
            "SVMRegressor",
            DataType::Float32,
            &[3, 1],
            &[3, 1],
            vec![
                ("coefficients", Attribute::Floats(vec![1.0])),
                ("rho", Attribute::Floats(vec![0.0])),
                ("one_class", Attribute::Int(1)),
                ("post_transform", Attribute::String("LOGISTIC".into())),
            ],
        );
        assert_eq!(
            run(svm, Tensor::from_f32(&[3, 1], &[-1.0, 0.0, 1.0]).unwrap()),
            [-1.0, -1.0, 1.0],
        );

        let wide = (1_i64 << 60) + (1_i64 << 36) + 1;
        for op in ["LinearRegressor", "SVMRegressor"] {
            let mut attrs = vec![("coefficients", Attribute::Floats(vec![2.0f32.powi(-60)]))];
            if op == "SVMRegressor" {
                attrs.push(("rho", Attribute::Floats(vec![0.0])));
            }
            let graph = make_graph(op, DataType::Int64, &[2, 1], &[2, 1], attrs);
            let bytes = [wide, -wide].map(i64::to_le_bytes).concat();
            let scores = run(
                graph,
                Tensor::from_raw(DataType::Int64, vec![2, 1], &bytes).unwrap(),
            );
            assert_eq!(scores, [1.0f32.next_up(), -1.0f32.next_up()], "{op}");
        }
        let doubles = |shape, values: &[f64]| {
            let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            Tensor::from_raw(DataType::Float64, shape, &bytes).unwrap()
        };
        let huge = 2.0f64.powi(200);
        let linear = make_graph(
            "LinearRegressor",
            DataType::Float64,
            &[3],
            &[1, 1],
            vec![
                ("coefficients", Attribute::Floats(vec![1.0, -1.0, 1.0])),
                ("intercepts", Attribute::Floats(vec![0.5])),
            ],
        );
        let linear_id = linear.nodes().values().next().unwrap().id();
        let mut logistic = linear.clone();
        logistic.node_mut(linear_id).attributes_mut().insert(
            "post_transform".into(),
            Attribute::String("LOGISTIC".into()),
        );
        assert_eq!(
            run(logistic, doubles(vec![3], &[huge, huge, 1.0])),
            [(1.0 / (1.0 + (-1.5f64).exp())) as f32]
        );
        assert_eq!(run(linear, doubles(vec![3], &[huge, huge, 1.0])), [1.5]);
        let linear_svm = make_graph(
            "SVMRegressor",
            DataType::Float64,
            &[2, 1],
            &[2, 1],
            vec![
                ("coefficients", Attribute::Floats(vec![1.0, -1.0])),
                ("support_vectors", Attribute::Floats(vec![1.0, 1.0])),
                ("n_supports", Attribute::Int(2)),
                ("rho", Attribute::Floats(vec![0.5])),
            ],
        );
        assert_eq!(
            run(linear_svm, doubles(vec![2, 1], &[huge, -huge])),
            [0.5, 0.5]
        );
        let threshold = make_graph(
            "SVMRegressor",
            DataType::Float64,
            &[3, 1],
            &[3, 1],
            vec![
                ("coefficients", Attribute::Floats(vec![1.0])),
                ("rho", Attribute::Floats(vec![0.0])),
                ("one_class", Attribute::Int(1)),
            ],
        );
        let tiny = 2.0f64.powi(-160);
        assert_eq!(
            run(threshold, doubles(vec![3, 1], &[-tiny, 0.0, tiny])),
            [-1.0, -1.0, 1.0]
        );
        for (kind, shape, features, supports, transform, one_class) in [
            (
                "RBF",
                [3, 1],
                vec![16_777_217.0, 16_777_216.0, 16_777_218.0],
                vec![16_777_216.0; 2],
                "NONE",
                true,
            ),
            (
                "POLY",
                [2, 2],
                vec![16_777_217.0, 16_777_216.0, 16_777_216.0, 16_777_217.0],
                vec![1.0, -1.0, 0.0, 0.0],
                "NONE",
                false,
            ),
            (
                "SIGMOID",
                [2, 2],
                vec![16_777_217.0, 16_777_216.0, 16_777_216.0, 16_777_217.0],
                vec![1.0, -1.0, 0.0, 0.0],
                "LOGISTIC",
                false,
            ),
        ] {
            let graph = make_graph(
                "SVMRegressor",
                DataType::Float64,
                &shape,
                &[shape[0], 1],
                vec![
                    ("coefficients", Attribute::Floats(vec![1.0, 0.0])),
                    ("support_vectors", Attribute::Floats(supports)),
                    ("n_supports", Attribute::Int(2)),
                    ("rho", Attribute::Floats(vec![-0.75])),
                    ("kernel_type", Attribute::String(kind.into())),
                    ("kernel_params", Attribute::Floats(vec![0.5, 0.25, 3.0])),
                    ("post_transform", Attribute::String(transform.into())),
                    ("one_class", Attribute::Int(i64::from(one_class))),
                ],
            );
            let input = doubles(shape.to_vec(), &features);
            let expected = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap()
                .run(&[("x", &input)])
                .unwrap()[0]
                .to_vec_f32();
            assert_eq!(run(graph, input), expected, "{kind} {transform}");
        }

        for (kind, input_shape, values, vectors, one_class) in [
            (
                "LINEAR",
                &[2, 2][..],
                &[0.25, 2.0, -2.0, 0.25][..],
                [1.0, -2.0, 2.0, 1.0],
                false,
            ),
            (
                "POLY",
                &[2][..],
                &[-1.0, 0.5][..],
                [1.0, -2.0, 2.0, 1.0],
                false,
            ),
            (
                "RBF",
                &[2, 2][..],
                &[8193.0, 8192.0, 8192.0, 8192.0][..],
                [8192.0, 8192.0, 8194.0, 8192.0],
                false,
            ),
            (
                "SIGMOID",
                &[2][..],
                &[0.5, 1.0][..],
                [1.0, -2.0, 2.0, 1.0],
                false,
            ),
            (
                "SIGMOID",
                &[2, 2][..],
                &[0.5, 1.0, -1.0, 0.5][..],
                [1.0, -2.0, 2.0, 1.0],
                true,
            ),
        ] {
            let graph = make_graph(
                "SVMRegressor",
                DataType::Float32,
                input_shape,
                &[values.len() / 2, 1],
                vec![
                    ("coefficients", Attribute::Floats(vec![1.0, -0.5])),
                    ("rho", Attribute::Floats(vec![0.125])),
                    ("support_vectors", Attribute::Floats(vectors.to_vec())),
                    ("n_supports", Attribute::Int(2)),
                    ("kernel_type", Attribute::String(kind.into())),
                    ("kernel_params", Attribute::Floats(vec![0.5, -0.25, 3.0])),
                    ("one_class", Attribute::Int(i64::from(one_class))),
                ],
            );
            let mut cpu = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap();
            let input = Tensor::from_f32(input_shape, values).unwrap();
            let expected = cpu.run(&[("x", &input)]).unwrap()[0].to_vec_f32();
            let actual = run(graph, input);
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= 1e-6,
                    "{kind}: {actual} != {expected}"
                );
            }
        }

        let oversized = make_graph(
            "SVMRegressor",
            DataType::Float32,
            &[1 << 20, 32],
            &[1 << 20, 1],
            vec![
                ("coefficients", Attribute::Floats(vec![1.0; 32])),
                ("rho", Attribute::Floats(vec![0.0])),
                ("support_vectors", Attribute::Floats(vec![0.0; 32 * 32])),
                ("n_supports", Attribute::Int(32)),
                ("kernel_type", Attribute::String("RBF".into())),
                ("kernel_params", Attribute::Floats(vec![1.0, 0.0, 0.0])),
            ],
        );
        let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let error = crate::lowering::lower_graph_candidates(&runtime, &oversized, None)
            .into_values()
            .next()
            .unwrap()
            .expect_err("the RBF expansion exceeds QNN's support-response buffer capacity");
        assert!(
            error
                .to_string()
                .contains("32-bit support-response buffers"),
            "{error}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_float64_probit_preserves_center_tails_and_endpoints_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        let values = [
            f64::NAN,
            -0.5,
            -0.0,
            f64::from_bits(1),
            1.0e-20,
            0.001,
            0.5f64.next_down(),
            0.5,
            0.5f64.next_up(),
            1.0f64.next_down(),
            1.0,
            1.0f64.next_up(),
        ];
        let [rows, width] = [values.len(), 1];
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Float64, &[rows, width]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[rows, width]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "LinearRegressor", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.extend([
            ("coefficients".into(), Attribute::Floats(vec![1.0])),
            ("post_transform".into(), Attribute::String("PROBIT".into())),
        ]);
        graph.insert_node(node);
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut qnn = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(qnn.execution_provider_fallback_report().is_none());
        assert_eq!(
            crate::compiled_qnn_backend(qnn.graph().nodes().values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let x = Tensor::from_raw(
            DataType::Float64,
            vec![rows, width],
            &values.map(f64::to_le_bytes).concat(),
        )
        .unwrap();
        let actual = qnn.run(&[("x", &x)]).unwrap()[0].to_vec_f32();
        assert_eq!(actual.len(), values.len());
        for (probability, got) in values.into_iter().zip(actual) {
            let want = nxrt_ep_ops::score_transform::probit(probability) as f32;
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "PROBIT({probability:?}) = {got:?}, expected {want:?}"
            );
        }
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_label_encoder_preserves_packed_labels_and_safe_float_keys_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        let make_graph =
            |key_dtype, value_dtype, keys: &[u8], values: &[u8], default: &[u8], entries| {
                let mut graph = Graph::new();
                graph.set_opset_import("ai.onnx.ml", 4);
                let x = add_val(&mut graph, "x", key_dtype, &[6]);
                let y = add_val(&mut graph, "y", value_dtype, &[6]);
                graph.set_inputs(vec![x]);
                graph.set_outputs(vec![y]);
                let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
                node.set_domain("ai.onnx.ml");
                for (name, dtype, bytes, count) in [
                    ("keys_tensor", key_dtype, keys, entries),
                    ("values_tensor", value_dtype, values, entries),
                    ("default_tensor", value_dtype, default, 1),
                ] {
                    node.attributes.insert(
                        name.into(),
                        Attribute::Tensor(TensorData::from_raw(dtype, vec![count], bytes.to_vec())),
                    );
                }
                graph.insert_node(node);
                graph
            };
        let run = |graph, dtype, bytes: &[u8]| {
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let input = Tensor::from_raw(dtype, vec![6], bytes).unwrap();
            let result = session.run(&[("x", &input)]).unwrap();
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
            result[0].as_bytes().to_vec()
        };

        let labels = [0x8000_0000u32, 0x7fc0_0042, 0x7f7f_ffff];
        let fallback = 1.25f32.to_bits();
        let graph = make_graph(
            DataType::Int16,
            DataType::Float32,
            &[i16::MIN, -1, i16::MAX].map(i16::to_le_bytes).concat(),
            &labels.map(u32::to_le_bytes).concat(),
            &fallback.to_le_bytes(),
            3,
        );
        let x = [i16::MIN, -1, 0, i16::MAX, 1, i16::MIN]
            .map(i16::to_le_bytes)
            .concat();
        let expected = [
            labels[0], labels[1], fallback, labels[2], fallback, labels[0],
        ];
        assert_eq!(
            run(graph, DataType::Int16, &x),
            expected.map(u32::to_le_bytes).concat()
        );

        let key = [1.0f32, 1.0f32.next_up(), f32::NAN, f32::NEG_INFINITY];
        let values = [1i16, -4, i16::MIN, i16::MAX];
        let fallback = -31i16;
        let floats = [
            key[0],
            key[1],
            f32::from_bits(1),
            f32::from_bits(0xffc0_0042),
            key[3],
            -0.0,
        ];
        let graph = make_graph(
            DataType::Float32,
            DataType::Int16,
            &key.map(f32::to_le_bytes).concat(),
            &values.map(i16::to_le_bytes).concat(),
            &fallback.to_le_bytes(),
            4,
        );
        let actual = run(
            graph,
            DataType::Float32,
            &floats.map(f32::to_le_bytes).concat(),
        );
        assert_eq!(
            actual,
            [
                values[0], values[1], fallback, values[2], values[3], fallback
            ]
            .map(i16::to_le_bytes)
            .concat()
        );

        let keys = [1.0, 1.0f64.next_up(), f64::NAN, f64::NEG_INFINITY];
        let values = [
            (-0.0f64).to_bits(),
            1.0f64.next_up().to_bits(),
            0xfff8_0000_0000_0042,
            f64::MAX.to_bits(),
        ];
        let wide_fallback = 1u64;
        let wide_graph = make_graph(
            DataType::Float64,
            DataType::Float64,
            &keys.map(f64::to_le_bytes).concat(),
            &values.map(u64::to_le_bytes).concat(),
            &wide_fallback.to_le_bytes(),
            keys.len(),
        );
        let x = [
            keys[0],
            keys[1],
            f64::from_bits(1),
            f64::from_bits(0xfff8_0000_0042_0000),
            keys[3],
            -0.0,
        ];
        assert_eq!(
            run(
                wide_graph,
                DataType::Float64,
                &x.map(f64::to_le_bytes).concat()
            ),
            [
                values[0],
                values[1],
                wide_fallback,
                values[2],
                values[3],
                wide_fallback
            ]
            .map(u64::to_le_bytes)
            .concat()
        );
        let many_keys: Vec<_> = keys
            .into_iter()
            .chain((2..36).map(f64::from))
            .chain([f64::from_bits(0xfff8_0000_0000_0007)])
            .collect();
        let many_values: Vec<_> = values
            .into_iter()
            .chain((2..36).map(|x| (-f64::from(x)).to_bits()))
            .chain([0x7ff8_0000_0000_1234])
            .collect();
        let wide_graph = make_graph(
            DataType::Float64,
            DataType::Float64,
            &many_keys
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect::<Vec<_>>(),
            &many_values
                .iter()
                .copied()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
            &wide_fallback.to_le_bytes(),
            many_values.len(),
        );
        let result = run(
            wide_graph,
            DataType::Float64,
            &x.map(f64::to_le_bytes).concat(),
        );
        assert_eq!(
            result,
            [
                values[0],
                values[1],
                wide_fallback,
                0x7ff8_0000_0000_1234,
                values[3],
                wide_fallback
            ]
            .map(u64::to_le_bytes)
            .concat()
        );

        for (dtype, unsafe_key) in [
            (DataType::Float32, 0.0f32.to_le_bytes().to_vec()),
            (DataType::Float32, f32::from_bits(1).to_le_bytes().to_vec()),
            (DataType::Float64, (-0.0f64).to_le_bytes().to_vec()),
            (DataType::Float64, f64::from_bits(1).to_le_bytes().to_vec()),
        ] {
            let mut graph = make_graph(
                dtype,
                DataType::Int16,
                &unsafe_key,
                &1i16.to_le_bytes(),
                &(-31i16).to_le_bytes(),
                1,
            );
            graph.set_opset_import("ai.onnx.ml", 5);
            let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let error = crate::lowering::lower_graph_candidates(&runtime, &graph, None)
                .into_values()
                .next()
                .unwrap()
                .expect_err("unsafe float lookup keys");
            assert!(error.to_string().contains("zero or subnormal"), "{error}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_label_encoder_preserves_wide_integer_keys_and_values_on_adreno() {
        use nxrt_session::{InferenceSession, Tensor};

        let wide_keys = [i64::MAX, 0, 1 << 32, i64::MIN];
        let wide_inputs = [i64::MAX, 0, 1 << 32, i64::MIN, i64::MAX - 1, -(1 << 32)];
        let wide_values = [i64::MIN + 7, i64::MAX, i64::MAX - 1, -(1 << 60) + 1];
        let narrow_values = [-17, 0, 16_777_217, i64::from(i32::MIN)];
        let encode = |dtype: DataType, values: &[i64]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes().into_iter().take(dtype.byte_size()))
                .collect()
        };
        for (opset, key_dtype, value_dtype, keys, values, input, default, expected) in [
            (
                2,
                DataType::Int64,
                DataType::Int64,
                wide_keys,
                wide_values,
                wide_inputs,
                i64::MIN,
                [
                    wide_values[0],
                    wide_values[1],
                    wide_values[2],
                    wide_values[3],
                    i64::MIN,
                    i64::MIN,
                ],
            ),
            (
                4,
                DataType::Int32,
                DataType::Int64,
                [-1, 0, 1, 16_777_217],
                wide_values,
                [-1, 0, 16_777_216, 1, 16_777_217, i64::from(i32::MAX)],
                i64::MIN,
                [
                    wide_values[0],
                    wide_values[1],
                    i64::MIN,
                    wide_values[2],
                    wide_values[3],
                    i64::MIN,
                ],
            ),
            (
                4,
                DataType::Int64,
                DataType::Int32,
                wide_keys,
                narrow_values,
                wide_inputs,
                -91,
                [
                    narrow_values[0],
                    narrow_values[1],
                    narrow_values[2],
                    narrow_values[3],
                    -91,
                    -91,
                ],
            ),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", opset);
            let x = add_val(&mut graph, "x", key_dtype, &[2, 3]);
            let y = add_val(&mut graph, "y", value_dtype, &[2, 3]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
            node.set_domain("ai.onnx.ml");
            if opset == 2 {
                node.attributes
                    .insert("keys_int64s".into(), Attribute::Ints(keys.to_vec()));
                node.attributes
                    .insert("values_int64s".into(), Attribute::Ints(values.to_vec()));
                node.attributes
                    .insert("default_int64".into(), Attribute::Int(default));
            } else {
                for (attr, dtype, values) in [
                    ("keys_tensor", key_dtype, &keys[..]),
                    ("values_tensor", value_dtype, &values[..]),
                    (
                        "default_tensor",
                        value_dtype,
                        std::slice::from_ref(&default),
                    ),
                ] {
                    node.attributes.insert(
                        attr.into(),
                        Attribute::Tensor(TensorData::from_raw(
                            dtype,
                            vec![values.len()],
                            encode(dtype, values),
                        )),
                    );
                }
            }
            graph.insert_node(node);
            let (htp, _) = mock_runtime(QnnConfig::htp(), false, false, false);
            let mut candidate = graph.clone();
            candidate.set_opset_import("ai.onnx.ml", 5);
            let declined = crate::lowering::lower_graph_candidates(&htp, &candidate, None)
                .into_values()
                .next()
                .unwrap();
            assert!(
                declined
                    .expect_err("HTP must not narrow Int64")
                    .to_string()
                    .contains("Int64 on Adreno")
            );

            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let x = Tensor::from_raw(key_dtype, vec![2, 3], &encode(key_dtype, &input)).unwrap();
            let output = session.run(&[("x", &x)]).unwrap();
            assert_eq!(output[0].dtype, value_dtype);
            assert_eq!(output[0].as_bytes(), encode(value_dtype, &expected));
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_label_encoder_converts_and_executes_exact_int32_on_qnn() {
        use nxrt_session::{InferenceSession, Tensor};

        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 4);
        let x = add_val(&mut graph, "x", DataType::Int32, &[2, 2]);
        let y = add_val(&mut graph, "y", DataType::Int32, &[2, 2]);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        for (name, values) in [
            ("keys_tensor", vec![i32::MIN, 16_777_217, i32::MIN]),
            ("values_tensor", vec![1, i32::MAX, i32::MIN + 7]),
            ("default_tensor", vec![-19]),
        ] {
            node.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Int32,
                    vec![values.len()],
                    values.into_iter().flat_map(i32::to_le_bytes).collect(),
                )),
            );
        }

        graph.insert_node(node);
        let bytes = |values: [i32; 4]| {
            values
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let input = Tensor::from_raw(
            DataType::Int32,
            vec![2, 2],
            &bytes([16_777_216, 16_777_217, i32::MIN, 0]),
        )
        .unwrap();
        for config in [QnnConfig::htp(), QnnConfig::gpu()] {
            let backend = config.backend;
            let (runtime, telemetry) = mock_runtime(config, false, false, false);
            let provider = QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            );
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .execution_provider(Arc::new(provider))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
            let result = session.run(&[("x", &input)]).unwrap();
            assert_eq!(
                result[0].as_bytes(),
                bytes([-19, i32::MAX, i32::MIN + 7, -19])
            );
            let observed = telemetry.lock().unwrap();
            assert_eq!(
                observed.ops_added,
                [
                    "ElementWiseEqual",
                    "ElementWiseSelect",
                    "ElementWiseEqual",
                    "ElementWiseSelect"
                ]
            );
            assert_eq!(observed.graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_label_encoder_vectorizes_large_tables_and_binds_the_scratch_budget() {
        use nxrt_session::InferenceSession;

        let (graph, input, expected) = super::large_label_encoder::int32_lookup();
        for config in [QnnConfig::htp(), QnnConfig::gpu()] {
            let backend = config.backend;
            let (runtime, telemetry) = mock_runtime(config, false, false, false);

            let mut over_budget = graph.clone();
            over_budget.set_opset_import("ai.onnx.ml", 5);
            for value in [graph.inputs()[0], graph.outputs()[0]] {
                over_budget
                    .value_mut(value)
                    .set_shape(nxrt_ir::static_shape([8192, 2]));
            }
            let error = crate::lowering::lower_graph_candidates(&runtime, &over_budget, None)
                .into_values()
                .next()
                .unwrap()
                .expect_err("oversized compare matrix must decline before allocation");
            assert!(error.to_string().contains("QNN lookup budget"), "{error}");

            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(session.execution_provider_fallback_report().is_none());
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(backend)
            );
            let result = session.run(&[("x", &input)]).unwrap();
            assert_eq!(result[0].shape, [2, 1, 3]);
            assert_eq!(result[0].as_bytes(), expected);
            let observed = telemetry.lock().unwrap();
            assert_eq!(
                observed.ops_added,
                [
                    "Reshape",
                    "ElementWiseEqual",
                    "ElementWiseSelect",
                    "ReduceMax",
                    "Reshape",
                    "Gather"
                ]
            );
            assert_eq!(observed.graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_constant_results_stay_in_the_qnn_partition() {
        use nxrt_session::InferenceSession;

        for (graph, input, expected) in super::constant_ml::fixtures() {
            let shape = nxrt_ir::as_static_shape(graph.value(graph.outputs()[0]).shape()).unwrap();
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(session.execution_provider_fallback_report().is_none());
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let output = session.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].shape, shape);
            assert_eq!(output[0].as_bytes(), expected);
            let observed = telemetry.lock().unwrap();
            assert_eq!(
                observed.ops_added.iter().filter(|op| *op == "Tile").count(),
                1
            );
            assert_eq!(observed.graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_tree_regressor_converts_and_runs_without_fp32_narrowing_on_qnn_gpu() {
        use nxrt_session::{InferenceSession, Tensor};

        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 3);
        let x = add_val(&mut graph, "x", DataType::Float32, &[3, 2]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[3, 2]);
        graph.add_input(x);
        graph.add_output(y);
        let mut tree = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
        tree.set_domain("ai.onnx.ml");
        for (name, data) in [
            ("nodes_treeids", vec![0, 0, 0, 1]),
            ("nodes_nodeids", vec![0, 3, 4, 0]),
            ("nodes_featureids", vec![1, 0, 0, 0]),
            ("nodes_truenodeids", vec![3, 0, 0, 0]),
            ("nodes_falsenodeids", vec![4, 0, 0, 0]),
            ("nodes_missing_value_tracks_true", vec![1, 0, 0, 0]),
            ("target_treeids", vec![0, 0, 1]),
            ("target_nodeids", vec![3, 4, 0]),
            ("target_ids", vec![0, 1, 1]),
        ] {
            tree.attributes.insert(name.into(), Attribute::Ints(data));
        }
        tree.attributes
            .insert("n_targets".into(), Attribute::Int(2));
        tree.attributes.insert(
            "nodes_modes".into(),
            Attribute::Strings(
                ["BRANCH_LEQ", "LEAF", "LEAF", "LEAF"]
                    .map(|s| s.as_bytes().to_vec())
                    .into(),
            ),
        );
        tree.attributes.insert(
            "nodes_values".into(),
            Attribute::Floats(vec![0.5, 0.0, 0.0, 0.0]),
        );
        tree.attributes.insert(
            "target_weights".into(),
            Attribute::Floats(vec![-2.0, 4.0, 1.0]),
        );
        let id = graph.insert_node(tree);
        let next = f32::from_bits(0.5f32.to_bits() + 1);
        let input = Tensor::from_f32(&[3, 2], &[9.0, 0.5, -9.0, next, 0.0, f32::NAN]).unwrap();
        for (config, accepted, softmax) in [
            (QnnConfig::gpu(), true, false),
            (QnnConfig::gpu(), true, true),
            (
                QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
                false,
                true,
            ),
            (QnnConfig::htp(), false, true),
        ] {
            let (runtime, telemetry) = mock_runtime(config, false, false, false);
            let provider = QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            );
            let mut graph = graph.clone();
            if softmax {
                graph.node_mut(id).attributes_mut().insert(
                    "post_transform".into(),
                    Attribute::String(b"SOFTMAX".to_vec()),
                );
            }
            let session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(provider))
                .build();
            if !accepted {
                let error = session
                    .err()
                    .expect("tree precision downgrade must be declined");
                assert!(
                    error.to_string().contains("TreeEnsembleRegressor"),
                    "{error}"
                );
                continue;
            }
            let mut session = session.unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(
                crate::compiled_qnn_backend(partition),
                Some(QnnBackendKind::Gpu)
            );
            let result = session.run(&[("x", &input)]).unwrap();
            let scores = result[0].to_vec_f32();
            if softmax {
                assert_eq!(scores.len(), 6);
                for (row, gap) in scores.chunks_exact(2).zip([3.0f32, 5.0, 3.0]) {
                    let lhs = 1.0 / (1.0 + gap.exp());
                    assert!((row[0] - lhs).abs() <= 1.0e-6);
                    assert!((row[0] + row[1] - 1.0).abs() <= 1.0e-6);
                }
            } else {
                assert_eq!(scores, [-2.0, 1.0, 0.0, 5.0, -2.0, 1.0]);
            }
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_legacy_float64_tree_average_and_score_transforms_stay_in_qnn() {
        use super::legacy_float64_tree::{LegacyScores, check_scores, legacy_float64_tree};
        use nxrt_session::InferenceSession;

        for scores in LegacyScores::ALL {
            let (graph, input, expected) = legacy_float64_tree(scores);
            for config in [
                QnnConfig::htp(),
                QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
                QnnConfig::gpu(),
            ] {
                let wide = config.backend == QnnBackendKind::Gpu
                    && config.gpu.precision == GpuPrecision::UserProvided;
                let (runtime, telemetry) = mock_runtime(config, false, false, false);
                let session = InferenceSession::builder()
                    .model_graph(graph.clone(), Default::default())
                    .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                        QnnSharedContext::new(runtime).unwrap(),
                        None,
                    )))
                    .build();
                if !wide {
                    let error = session.err().expect("explicit wide precision is required");
                    assert!(
                        error.to_string().contains("TreeEnsembleRegressor"),
                        "{error}"
                    );
                    continue;
                }
                let mut session = session.unwrap();
                assert_eq!(session.graph().opset_import(""), Some(29));
                assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
                assert!(session.execution_provider_fallback_report().is_none());
                let nodes = session.graph().nodes();
                assert_eq!(nodes.len(), 1);
                assert_eq!(
                    crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                    Some(QnnBackendKind::Gpu)
                );
                let output = session.run(&[("x", &input)]).unwrap();
                check_scores(scores, &output[0], &expected);
                assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_legacy_float64_classifier_stays_in_qnn_with_exact_labels() {
        use super::legacy_float64_tree::{
            ClassifierScores, check_classifier, legacy_float64_classifier,
        };
        use nxrt_session::InferenceSession;

        for case in ClassifierScores::ALL {
            let (graph, input) = legacy_float64_classifier(case);
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(session.execution_provider_fallback_report().is_none());
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            check_classifier(case, &session.run(&[("x", &input)]).unwrap());
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_float64_tree_score_transforms_match_cpu_without_narrowing() {
        use nxrt_session::{InferenceSession, Tensor};

        let cutoff = nxrt_ep_ops::score_transform::SOFTMAX_ZERO_EPSILON;
        let high = (1_i64 << 53) as f64;
        for (transform, weights) in [
            (1, [high, f64::INFINITY, high.next_up(), 1.0]),
            (2, [-120.0, f64::NEG_INFINITY, 0.5, 120.0]),
            (3, [cutoff.next_up(), 0.0, cutoff, -cutoff]),
            (4, [0.5f64.next_down(), 0.0, 1.0e-80, 1.0f64.next_down()]),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 5);
            let x = add_val(&mut graph, "x", DataType::Float64, &[2, 1]);
            let y = add_val(&mut graph, "y", DataType::Float64, &[2, 2]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
            tree.set_domain("ai.onnx.ml");
            for (name, data) in [
                ("tree_roots", vec![0, 1]),
                ("nodes_featureids", vec![0, 0]),
                ("nodes_truenodeids", vec![0, 2]),
                ("nodes_falsenodeids", vec![1, 3]),
                ("nodes_trueleafs", vec![1, 1]),
                ("nodes_falseleafs", vec![1, 1]),
                ("leaf_targetids", vec![0, 0, 1, 1]),
            ] {
                tree.attributes.insert(name.into(), Attribute::Ints(data));
            }
            tree.attributes.extend([
                ("n_targets".into(), Attribute::Int(2)),
                ("post_transform".into(), Attribute::Int(transform)),
                (
                    "nodes_modes".into(),
                    Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![2], vec![0; 2])),
                ),
            ]);
            for (name, data) in [
                ("nodes_splits", &[0.0f64; 2][..]),
                ("leaf_weights", weights.as_slice()),
            ] {
                tree.attributes.insert(
                    name.into(),
                    Attribute::Tensor(TensorData::from_raw(
                        DataType::Float64,
                        vec![data.len()],
                        data.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    )),
                );
            }
            graph.insert_node(tree);
            let input = Tensor::from_raw(
                DataType::Float64,
                vec![2, 1],
                &[-1.0f64, 1.0].map(f64::to_le_bytes).concat(),
            )
            .unwrap();
            let cpu = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .build()
                .unwrap()
                .run(&[("x", &input)])
                .unwrap();
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(
                crate::compiled_qnn_backend(partition),
                Some(QnnBackendKind::Gpu)
            );
            assert!(session.execution_provider_fallback_report().is_none());
            let output = session.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].dtype, DataType::Float64);
            assert_eq!(output[0].shape, [2, 2]);
            for (got, want) in output[0]
                .as_bytes()
                .chunks_exact(8)
                .zip(cpu[0].as_bytes().chunks_exact(8))
            {
                let got = f64::from_le_bytes(got.try_into().unwrap());
                let want = f64::from_le_bytes(want.try_into().unwrap());
                assert!(
                    got.to_bits() == want.to_bits()
                        || (got.is_nan() && want.is_nan())
                        || (want.is_finite()
                            && want != 0.0
                            && (got - want).abs() <= 2e-14 * want.abs()),
                    "Float64 tree transform {transform}: {got} != {want}"
                );
            }
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_tree_probit_keeps_small_quantiles_and_probability_edges_on_qnn() {
        use nxrt_session::{InferenceSession, Tensor};

        for (dtype, config) in [
            (DataType::Float32, QnnConfig::gpu()),
            (DataType::Float16, QnnConfig::htp()),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 5);
            let x = add_val(&mut graph, "x", dtype, &[2, 1]);
            let y = add_val(&mut graph, "y", dtype, &[2, 3]);
            graph.add_input(x);
            graph.add_output(y);
            let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
            tree.set_domain("ai.onnx.ml");
            tree.attributes
                .insert("n_targets".into(), Attribute::Int(3));
            tree.attributes
                .insert("post_transform".into(), Attribute::Int(4));
            for (name, data) in [
                ("tree_roots", vec![0, 1, 2]),
                ("nodes_featureids", vec![0; 3]),
                ("nodes_truenodeids", vec![0, 2, 4]),
                ("nodes_falsenodeids", vec![1, 3, 5]),
                ("nodes_trueleafs", vec![1; 3]),
                ("nodes_falseleafs", vec![1; 3]),
                ("leaf_targetids", vec![0, 0, 1, 1, 2, 2]),
            ] {
                tree.attributes.insert(name.into(), Attribute::Ints(data));
            }
            tree.attributes.insert(
                "nodes_modes".into(),
                Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![3], vec![0; 3])),
            );
            let bytes = |data: &[f32]| {
                if dtype == DataType::Float16 {
                    data.iter()
                        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                        .collect::<Vec<_>>()
                } else {
                    data.iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>()
                }
            };
            let near_center = half::f16::from_bits(half::f16::from_f32(0.5).to_bits() + 1).to_f32();
            let tail = half::f16::from_bits(2).to_f32();
            for (name, data) in [
                ("nodes_splits", &[0.0f32; 3][..]),
                (
                    "leaf_weights",
                    &[near_center, tail, 0.0, 1.0, -0.5, 0.25][..],
                ),
            ] {
                tree.attributes.insert(
                    name.into(),
                    Attribute::Tensor(TensorData::from_raw(dtype, vec![data.len()], bytes(data))),
                );
            }
            graph.insert_node(tree);
            let backend = config.backend;
            let (runtime, telemetry) = mock_runtime(config, false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
            let input = Tensor::from_raw(dtype, vec![2, 1], &bytes(&[-1.0, 1.0])).unwrap();
            let output = session.run(&[("x", &input)]).unwrap();
            let scores: Vec<_> = if dtype == DataType::Float16 {
                output[0]
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|b| half::f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                    .collect()
            } else {
                output[0].to_vec_f32()
            };
            assert_eq!(scores.len(), 6);
            let reference = |x| nxrt_ep_ops::score_transform::probit(f64::from(x)) as f32;
            assert!(
                (scores[0] - reference(near_center)).abs() <= 1e-5,
                "{dtype:?}: {scores:?}"
            );
            assert_eq!(scores[1], f32::NEG_INFINITY);
            assert!(scores[2].is_nan());
            assert!(
                (scores[3] - reference(tail)).abs() <= 0.01,
                "{dtype:?}: {scores:?}"
            );
            assert_eq!(scores[4], f32::INFINITY);
            assert!(
                (scores[5] - reference(0.25)).abs() <= 0.001,
                "{dtype:?}: {scores:?}"
            );
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_tree_softmax_zero_distinguishes_masked_rows_and_individual_scores() {
        use nxrt_session::{InferenceSession, Tensor};

        for (dtype, config) in [
            (DataType::Float32, QnnConfig::gpu()),
            (DataType::Float16, QnnConfig::htp()),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 5);
            let x = add_val(&mut graph, "x", dtype, &[4, 1]);
            let y = add_val(&mut graph, "y", dtype, &[4, 3]);
            graph.add_input(x);
            graph.add_output(y);
            let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
            tree.set_domain("ai.onnx.ml");
            tree.attributes
                .insert("n_targets".into(), Attribute::Int(3));
            tree.attributes
                .insert("post_transform".into(), Attribute::Int(3));
            for (name, data) in [
                ("tree_roots", vec![0, 3]),
                ("nodes_featureids", vec![0, 0, 0, 0]),
                ("nodes_truenodeids", vec![1, 0, 2, 4]),
                ("nodes_falsenodeids", vec![2, 1, 3, 1]),
                ("nodes_trueleafs", vec![0, 1, 1, 1]),
                ("nodes_falseleafs", vec![0, 1, 1, 1]),
                ("leaf_targetids", vec![0, 0, 0, 0, 1]),
            ] {
                tree.attributes.insert(name.into(), Attribute::Ints(data));
            }
            tree.attributes.insert(
                "nodes_modes".into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Uint8,
                    vec![4],
                    vec![0, 1, 0, 1],
                )),
            );
            let bytes = |data: &[f32]| {
                if dtype == DataType::Float16 {
                    data.iter()
                        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                        .collect::<Vec<_>>()
                } else {
                    data.iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>()
                }
            };
            for (name, data) in [
                ("nodes_splits", &[0.0f32, 0.0, 1.0, 0.0][..]),
                (
                    "leaf_weights",
                    &[
                        -1000.0,
                        0.0,
                        f32::NAN,
                        half::f16::from_bits(2).to_f32(),
                        -1001.0,
                    ][..],
                ),
            ] {
                tree.attributes.insert(
                    name.into(),
                    Attribute::Tensor(TensorData::from_raw(dtype, vec![data.len()], bytes(data))),
                );
            }
            graph.insert_node(tree);
            let backend = config.backend;
            let (runtime, telemetry) = mock_runtime(config, false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
            let input =
                Tensor::from_raw(dtype, vec![4, 1], &bytes(&[-1.0, 0.0, 1.0, 2.0])).unwrap();
            let output = session.run(&[("x", &input)]).unwrap();
            let scores: Vec<_> = if dtype == DataType::Float16 {
                output[0]
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|b| half::f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                    .collect()
            } else {
                output[0].to_vec_f32()
            };
            assert_eq!(scores.len(), 12);
            assert!(
                (scores[0] - 0.731_058_6).abs() <= 0.0005,
                "{dtype:?}: {scores:?}"
            );
            assert!((scores[0] + scores[1] - 1.0).abs() <= 0.0005);
            assert_eq!(scores[2], 0.0);
            assert!(
                scores[3..9].iter().all(|x| x.is_nan()),
                "{dtype:?}: {scores:?}"
            );
            assert_eq!(scores[9..], [1.0, 0.0, 0.0]);
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_tree_aggregation_preserves_sparse_targets_and_rounding_on_qnn() {
        use nxrt_session::{InferenceSession, Tensor};

        for (dtype, config, extreme) in [
            (DataType::Float16, QnnConfig::htp(), half::f16::MAX.to_f32()),
            (DataType::Float32, QnnConfig::gpu(), f32::MAX),
        ] {
            let encode = |values: &[f32]| -> Vec<u8> {
                if dtype == DataType::Float16 {
                    values
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect()
                } else {
                    values.iter().flat_map(|v| v.to_le_bytes()).collect()
                }
            };
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 5);
            let x = add_val(&mut graph, "x", dtype, &[2, 1]);
            let y = add_val(&mut graph, "y", dtype, &[2, 2]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
            tree.set_domain("ai.onnx.ml");
            tree.attributes
                .insert("n_targets".into(), Attribute::Int(2));
            for (name, data) in [
                ("tree_roots", vec![0, 1, 2]),
                ("nodes_featureids", vec![0, 0, 0]),
                ("nodes_truenodeids", vec![0, 2, 3]),
                ("nodes_falsenodeids", vec![1, 2, 4]),
                ("nodes_trueleafs", vec![1; 3]),
                ("nodes_falseleafs", vec![1; 3]),
                ("leaf_targetids", vec![0, 0, 0, 1, 1]),
            ] {
                tree.attributes.insert(name.into(), Attribute::Ints(data));
            }
            tree.attributes.insert(
                "nodes_modes".into(),
                Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![3], vec![0; 3])),
            );
            for (name, values) in [
                ("nodes_splits", &[0.0, 0.0, 0.0][..]),
                ("leaf_weights", &[-0.0, 2.0, 0.0, f32::NAN, -3.0][..]),
            ] {
                tree.attributes.insert(
                    name.into(),
                    Attribute::Tensor(TensorData::from_raw(
                        dtype,
                        vec![values.len()],
                        encode(values),
                    )),
                );
            }
            let id = graph.insert_node(tree);
            let x = Tensor::from_raw(dtype, vec![2, 1], &encode(&[-1.0, 1.0])).unwrap();
            for (aggregate, expected) in [
                (0, [0.0, -2.0, 0.5, -1.5]),
                (2, [-0.0, extreme, 0.0, -3.0]),
                (3, [-0.0, -extreme, 2.0, -3.0]),
            ] {
                let mut graph = graph.clone();
                graph
                    .node_mut(id)
                    .attributes_mut()
                    .insert("aggregate_function".into(), Attribute::Int(aggregate));
                if aggregate == 0 {
                    let mut tree = graph.node_mut(id);
                    tree.attributes_mut()
                        .insert("tree_roots".into(), Attribute::Ints(vec![0, 1, 2, 2]));
                    tree.attributes_mut().insert(
                        "leaf_weights".into(),
                        Attribute::Tensor(TensorData::from_raw(
                            dtype,
                            vec![5],
                            encode(&[-0.0, 2.0, 0.0, -4.0, -3.0]),
                        )),
                    );
                }
                let mut cpu = InferenceSession::builder()
                    .model_graph(graph.clone(), Default::default())
                    .build()
                    .unwrap();
                let (runtime, telemetry) = mock_runtime(config.clone(), false, false, false);
                let mut session = InferenceSession::builder()
                    .model_graph(graph, Default::default())
                    .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                        QnnSharedContext::new(runtime).unwrap(),
                        None,
                    )))
                    .build()
                    .unwrap();
                let nodes = session.graph().nodes();
                assert_eq!(nodes.len(), 1);
                assert_eq!(
                    crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                    Some(config.backend),
                );
                let output = session.run(&[("x", &x)]).unwrap();
                assert_eq!(
                    output[0].as_bytes(),
                    encode(&expected),
                    "{aggregate} {dtype:?}"
                );
                assert_eq!(
                    output[0].as_bytes(),
                    cpu.run(&[("x", &x)]).unwrap()[0].as_bytes()
                );
                assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_tree_average_keeps_wide_votes_and_rounds_each_root_on_adreno() {
        use nxrt_session::InferenceSession;

        for dtype in [DataType::Float16, DataType::Float32] {
            let (graph, input, expected) = super::tree_average::average_fixture(dtype);
            let mut cpu = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .device(nxrt_session::DevicePreference::Cpu)
                .build()
                .unwrap();
            assert_eq!(cpu.run(&[("x", &input)]).unwrap()[0].as_bytes(), expected);
            let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )))
                .build()
                .unwrap();
            assert!(session.execution_provider_fallback_report().is_none());
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(QnnBackendKind::Gpu)
            );
            let output = session.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].shape, [3, 2]);
            assert_eq!(output[0].as_bytes(), expected, "{dtype:?}");
            assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ml_tree_ensemble_routes_membership_and_missing_in_fp16_on_qnn_htp() {
        use nxrt_session::{InferenceSession, Tensor};

        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 5);
        let x = add_val(&mut graph, "x", DataType::Float16, &[4, 1]);
        let y = add_val(&mut graph, "y", DataType::Float16, &[4, 1]);
        graph.add_input(x);
        graph.add_output(y);
        let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
        tree.set_domain("ai.onnx.ml");
        tree.attributes
            .insert("n_targets".into(), Attribute::Int(1));
        for (name, data) in [
            ("tree_roots", vec![0]),
            ("nodes_featureids", vec![0]),
            ("nodes_truenodeids", vec![0]),
            ("nodes_falsenodeids", vec![1]),
            ("nodes_trueleafs", vec![1]),
            ("nodes_falseleafs", vec![1]),
            ("nodes_missing_value_tracks_true", vec![1]),
            ("leaf_targetids", vec![0, 0]),
        ] {
            tree.attributes.insert(name.into(), Attribute::Ints(data));
        }
        tree.attributes.insert(
            "nodes_modes".into(),
            Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![1], vec![6])),
        );
        let bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect::<Vec<_>>()
        };
        for (name, data) in [
            ("nodes_splits", &[f32::NAN][..]),
            ("membership_values", &[0.0, 4.0, f32::NAN][..]),
            ("leaf_weights", &[5.0, -3.0][..]),
        ] {
            tree.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float16,
                    vec![data.len()],
                    bytes(data),
                )),
            );
        }
        let id = graph.insert_node(tree);
        let (runtime, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
        let provider = Arc::new(QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime).unwrap(),
            None,
        ));
        let input = Tensor::from_raw(
            DataType::Float16,
            vec![4, 1],
            &bytes(&[-0.0, 1.0, 4.0, f32::NAN]),
        )
        .unwrap();
        for transform in [0, 1, 2] {
            let mut graph = graph.clone();
            graph
                .node_mut(id)
                .attributes_mut()
                .insert("post_transform".into(), Attribute::Int(transform));
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(provider.clone())
                .build()
                .unwrap();
            let partition = session.graph().nodes().values().next().unwrap();
            assert_eq!(
                crate::compiled_qnn_backend(partition),
                Some(QnnBackendKind::Htp)
            );
            let result = session.run(&[("x", &input)]).unwrap();
            let expected = [5.0f32, -3.0, 5.0, 5.0].map(|s| match transform {
                1 => 1.0,
                2 => 1.0 / (1.0 + (-s).exp()),
                _ => s,
            });
            assert_eq!(result[0].as_bytes(), bytes(&expected));
        }
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 3);
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn legacy_add_converts_and_executes_on_exclusive_qnn_backends() {
        use nxrt_session::{InferenceSession, Tensor};

        let mut graph = Graph::new();
        graph.set_opset_import("", 6);
        let x = add_val(&mut graph, "x", DataType::Float32, &[2, 2]);
        let bias = add_f32_initializer(&mut graph, "bias", &[2], &[1.0, -2.0]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[2, 2]);
        graph.add_input(x);
        graph.add_output(y);
        let add = add_op(&mut graph, "Add", vec![Some(x), Some(bias)], vec![Some(y)]);
        graph
            .node_mut(add)
            .attributes_mut()
            .insert("broadcast".into(), Attribute::Int(1));
        let input = Tensor::from_f32(&[2, 2], &[3.0, 4.0, -5.0, 6.0]).unwrap();

        for config in [QnnConfig::htp(), QnnConfig::gpu()] {
            let backend = config.backend;
            let (runtime, telemetry) = mock_runtime(config, false, false, false);
            let ep = QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            );
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .execution_provider(Arc::new(ep))
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import(""), Some(29));
            let nodes = session.graph().nodes();
            assert_eq!(nodes.len(), 1);
            assert_eq!(
                crate::compiled_qnn_backend(nodes.values().next().unwrap()),
                Some(backend)
            );
            let result = session.run(&[("x", &input)]).unwrap();
            assert_eq!(result[0].to_vec_f32(), [4.0, 2.0, -4.0, 4.0]);
            let observed = telemetry.lock().unwrap();
            assert_eq!(observed.ops_added, ["ElementWiseAdd"]);
            assert_eq!(observed.graphs_finalized, 1, "preflight must not compile");
            assert_eq!(observed.graphs_executed, 1);
        }
    }

    #[test]
    fn broadcast_uses_vector_encoding_only_for_immutable_scalar_inputs() {
        use crate::lowering::{LoweredTensor, lower_standard_node};

        let mut graph = Graph::new();
        graph.ensure_opset_import("", 29);
        let x = add_val(&mut graph, "x", DataType::Float32, &[2, 3]);
        let bias = add_f32_initializer(&mut graph, "bias", &[], &[2.0]);
        let y = add_val(&mut graph, "y", DataType::Float32, &[2, 3]);
        let add = add_op(&mut graph, "Add", vec![Some(x), Some(bias)], vec![Some(y)]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);

        let lower = |graph: &Graph| {
            lower_standard_node(&QnnConfig::htp(), graph, graph.node(add), None).unwrap()
        };
        assert!(matches!(
            &lower(&graph).ops[0].inputs[1],
            LoweredTensor::StaticConstant { dims, bytes, .. }
                if dims == &[1] && bytes.as_slice() == 2.0f32.to_le_bytes()
        ));
        graph.add_input(bias);
        assert!(matches!(
            &lower(&graph).ops[0].inputs[1],
            LoweredTensor::OnnxValue { value_id, dims, .. }
                if *value_id == bias && dims.is_empty()
        ));
    }

    #[test]
    fn preserve_float32_keeps_fp16_partitions_and_declines_float32() {
        let config = QnnConfig::htp()
            .with_htp(|htp| htp.precision = crate::config::HtpPrecision::PreserveFloat32);
        let (runtime, _) = mock_runtime(config, false, false, false);
        let shared = QnnSharedContext::new(runtime).unwrap();
        for dtype in [DataType::Float16, DataType::Float32] {
            let mut graph = Graph::new();
            graph.ensure_opset_import("", 29);
            let x = add_val(&mut graph, "x", dtype, &[2, 3]);
            let y = add_val(&mut graph, "y", dtype, &[2, 3]);
            add_op(&mut graph, "Sigmoid", vec![Some(x)], vec![Some(y)]);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            if dtype == DataType::Float32 {
                assert!(
                    partition_graph(&shared, &graph, None, true)
                        .unwrap()
                        .is_empty()
                );
                let err = partition_graph(&shared, &graph, None, false).unwrap_err();
                assert!(err.to_string().contains("PreserveFloat32"), "{err}");
            } else {
                let parts = partition_graph(&shared, &graph, None, false).unwrap();
                assert_eq!(parts.len(), 1);
                assert_eq!(parts[0].node_ids.len(), 1);
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession with CPU thread pool")]
    fn preserve_float32_keeps_the_cpu_weight_program() {
        use crate::config::HtpPrecision;

        let mut graph = Graph::new();
        graph.ensure_opset_import("", 29);
        let x = add_val(&mut graph, "x", DataType::Float32, &[4]);
        let w = add_f32_initializer(&mut graph, "w", &[4], &[1.0, -2.0, 4.0, -8.0]);
        let weight = (0..4).fold(w, |input, index| {
            let output = add_val(
                &mut graph,
                &format!("weight_{index}"),
                DataType::Float32,
                &[4],
            );
            add_op(
                &mut graph,
                "Reciprocal",
                vec![Some(input)],
                vec![Some(output)],
            );
            output
        });
        let sum = add_val(&mut graph, "sum", DataType::Float32, &[4]);
        let output = add_val(&mut graph, "output", DataType::Float32, &[4]);
        add_op(
            &mut graph,
            "Add",
            vec![Some(x), Some(weight)],
            vec![Some(sum)],
        );
        add_op(
            &mut graph,
            "Mul",
            vec![Some(sum), Some(x)],
            vec![Some(output)],
        );
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![output]);
        let x = nxrt_session::Tensor::from_f32(&[4], &[2.0; 4]).unwrap();

        for (precision, gpu_first, shared) in [
            (HtpPrecision::Default, false, false),
            (HtpPrecision::Default, false, true),
            (HtpPrecision::PreserveFloat32, false, false),
            (HtpPrecision::PreserveFloat32, true, false),
        ] {
            let config = QnnConfig::htp().with_htp(|htp| htp.precision = precision);
            let (runtime, htp_telemetry) = mock_runtime(config, false, false, false);
            let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
            let htp = QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )
            .with_host_fallback(cpu)
            .unwrap();
            let provider = if gpu_first {
                let (runtime, _) = mock_runtime(QnnConfig::gpu(), false, false, false);
                QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(runtime).unwrap(),
                    None,
                )
                .with_host_fallback(Arc::new(htp))
                .unwrap()
            } else {
                htp
            };
            let mut candidate = graph.clone();
            if shared {
                // The same derived weight also feeds an unclaimed CPU reader.
                let extra = add_val(&mut candidate, "extra", DataType::Float32, &[4]);
                add_op(
                    &mut candidate,
                    "Reciprocal",
                    vec![Some(weight)],
                    vec![Some(extra)],
                );
                candidate.set_outputs(vec![output, extra]);
            }
            let mut session = nxrt_session::SessionBuilder::new()
                .execution_provider(Arc::new(provider))
                .model_graph(candidate, Arc::new(nxrt_loader::WeightStore::default()))
                .build()
                .unwrap();
            let kept = session
                .graph()
                .nodes()
                .values()
                .filter(|node| node.op_type == "Reciprocal")
                .count();
            let preserve = precision == HtpPrecision::PreserveFloat32;
            assert_eq!(
                kept,
                if shared {
                    5
                } else if preserve {
                    4
                } else {
                    0
                },
                "{precision:?}, gpu_first={gpu_first}"
            );
            let outputs = session.run(&[("x", &x)]).unwrap();
            if shared {
                assert_eq!(outputs[1].to_vec_f32(), [1.0, -0.5, 0.25, -0.125]);
            }
            assert_eq!(outputs[0].to_vec_f32(), [6.0, 0.0, 12.0, -12.0]);
            assert_eq!(
                htp_telemetry.lock().unwrap().graphs_executed,
                usize::from(!preserve)
            );
        }
    }

    fn build_linear_graph(m: usize, k: usize, n: usize, w_vals: &[f32], b_vals: &[f32]) -> Graph {
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);
        let x = add_val(&mut g, "x", DataType::Float32, &[1, m, k]);
        let w = add_f32_initializer(&mut g, "weight", &[k, n], w_vals);
        let b = add_f32_initializer(&mut g, "bias", &[n], b_vals);
        let mm = add_val(&mut g, "mm", DataType::Float32, &[1, m, n]);
        let y = add_val(&mut g, "y", DataType::Float32, &[1, m, n]);
        add_op(&mut g, "MatMul", vec![Some(x), Some(w)], vec![Some(mm)]);
        add_op(&mut g, "Add", vec![Some(mm), Some(b)], vec![Some(y)]);
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        g
    }

    #[test]
    fn htp_lifecycle_burst_dcvs_and_graceful_teardown() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        assert!(rt.has_htp_perf_vote());
        assert_eq!(rt.build_id(), Some("qairt-mock-2.53.0"));
        {
            let t = tel.lock().unwrap();
            assert_eq!(t.backend_created, 1);
            assert_eq!(t.device_created, 1);
            assert_eq!(t.perf_power_config_created, 1);
            assert_eq!(t.perf_power_config_set, 1);
            let dcvs = t.last_dcvs_v3.expect("burst DCVS v3 voted");
            assert_eq!(
                dcvs.busVoltageCornerTarget,
                crate::ffi::DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER
            );
            assert_eq!(
                dcvs.coreVoltageCornerTarget,
                crate::ffi::DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER
            );
            assert_eq!(dcvs.sleepDisable, 1);
            assert_eq!(t.last_rpc_polling_time, Some(9999));
        }

        let ctx = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        assert_eq!(tel.lock().unwrap().htp_weight_sharing_flag_seen, Some(true));

        // Register and deregister a mock ION memory handle (`QnnMem_register` / `deRegister`).
        let mem = unsafe {
            RegisteredQnnMem::register_ion(
                Arc::clone(&rt),
                ctx.raw_context_handle(),
                vec![1, 16],
                QNN_DATATYPE_FLOAT_32,
                7,
                None,
            )
        }
        .unwrap();
        assert_eq!(tel.lock().unwrap().mem_registered, 1);
        drop(mem);
        assert_eq!(tel.lock().unwrap().mem_deregistered, 1);

        // Drop context before runtime -> clean teardown order.
        drop(ctx);
        assert_eq!(tel.lock().unwrap().context_freed, 1);
        drop(rt);
        let t = tel.lock().unwrap();
        assert_eq!(t.perf_power_config_destroyed, 1);
        assert_eq!(t.device_freed, 1);
        assert_eq!(t.backend_freed, 1);
    }

    #[test]
    fn gpu_config_sets_perf_hint_and_precision_without_htp_perf_vote() {
        let cfg = QnnConfig::gpu().with_gpu(|g| g.precision = GpuPrecision::Float16);
        let (rt, tel) = mock_runtime(cfg, false, false, false);
        assert!(!rt.has_htp_perf_vote());
        let ctx = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        assert_eq!(
            tel.lock().unwrap().gpu_perf_hint_seen,
            Some(QNN_GPU_CONTEXT_PERF_HINT_HIGH)
        );
        let _gh = ctx.create_graph("gpu_fp16").unwrap();
        assert_eq!(
            tel.lock().unwrap().gpu_precision_seen,
            Some(QNN_GPU_PRECISION_FP16)
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "exercises OS dynamic library loader (dlopen)")]
    fn missing_library_degrades_gracefully_with_actionable_error() {
        let cfg = QnnConfig::htp().with_backend_library("/nonexistent/path/QnnHtp_missing.so");
        let err = QnnRuntime::new(cfg).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("QnnHtp"), "error should name backend: {msg}");
        assert!(
            msg.contains("QnnConfig::with_backend_library"),
            "error should explain how to configure path: {msg}"
        );
    }

    #[test]
    fn rejects_microsoft_contrib_ops_with_actionable_message() {
        let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();

        for op_name in ["MatMulNBits", "GroupQueryAttention"] {
            let mut g = Graph::new();
            g.ensure_opset_import("com.microsoft", 1);
            let x = add_val(&mut g, "x", DataType::Float32, &[1, 4]);
            let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);
            let mut node = Node::new(NodeId(0), op_name, vec![Some(x)], vec![y]);
            node.set_domain("com.microsoft");
            g.insert_node(node);
            g.set_inputs(vec![x]);
            g.set_outputs(vec![y]);

            let err = partition_graph(&ctx, &g, None, false).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains(op_name), "missing op name: {msg}");
            assert!(
                msg.contains("standard ONNX"),
                "missing standard ONNX remediation: {msg}"
            );
        }
    }

    #[test]
    fn unsupported_context_weight_returns_backing_once() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, true);
        let shared = QnnSharedContext::new(rt).unwrap();
        let register = |weight: f32| {
            shared
                .register_weight(
                    QNN_DATATYPE_FLOAT_32,
                    &[1],
                    &QuantEncoding::None,
                    &weight.to_le_bytes(),
                )
                .unwrap()
        };

        let (first, backing) = register(1.0);
        assert!(
            tel.lock()
                .unwrap()
                .unsupported_context_weight_buffer
                .take()
                .is_some(),
            "expected the mock QNN call to reject the first weight"
        );
        assert!(!first.is_context_tensor);
        assert_eq!(
            backing
                .expect("rejection must return the prepared backing, regardless of allocator reuse")
                .id(),
            0
        );

        let (next, backing) = register(2.0);
        assert_ne!(next.weight_id, first.weight_id);
        assert!(!next.is_context_tensor);
        assert!(
            backing.is_none(),
            "a disabled probe must not return backing"
        );

        let (hit, backing) = register(1.0);
        assert_eq!(hit.weight_id, first.weight_id);
        assert!(backing.is_none(), "a cache hit must not return backing");
        assert!(
            tel.lock()
                .unwrap()
                .unsupported_context_weight_buffer
                .is_none()
        );
    }

    #[test]
    fn unsupported_context_weight_reuses_backing_in_graph() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, true);
        let shared = QnnSharedContext::new(rt).unwrap();
        let compile = |rows, name: &str| {
            let graph = build_linear_graph(rows, 2, 2, &[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0]);
            let parts = partition_graph(&shared, &graph, None, false).unwrap();
            compile_partition(&shared, &graph, None, &parts[0], name.into()).unwrap()
        };
        let decode = compile(1, "local_decode");
        let prefill = compile(2, "local_prefill");
        {
            let telemetry = tel.lock().unwrap();
            assert_eq!(telemetry.context_tensors_created, 0);
            let rejected = telemetry
                .unsupported_context_weight_buffer
                .expect("expected a real rejected context-tensor registration");
            assert_ne!(rejected, 0);
            assert_eq!(telemetry.first_graph_weight_buffer, Some(rejected));
        }
        assert_eq!(shared.stats().unique_weights, 2);
        assert_eq!(shared.stats().deduplicated_weight_hits, 2);
        assert_eq!(shared.unique_weight_bytes(), 6 * size_of::<f32>());

        for (kernel, rows) in [(decode, 1), (prefill, 2)] {
            let x = [2.0f32, 3.0].repeat(rows);
            let input: Vec<_> = x.iter().flat_map(|x| x.to_le_bytes()).collect();
            let mut output = vec![0xFF; input.len()];
            kernel.execute_raw(&[&input], &mut [&mut output]).unwrap();
            let result: Vec<_> = output
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            assert_eq!(result, [21.0, 36.0].repeat(rows));
        }
    }

    #[test]
    fn cross_session_shared_context_deduplicates_weights_and_round_trips_single_bin() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();

        // Identical weight matrix W (4x3) and bias B (3) shared across two independent
        // sessions: AR-4 prefill and AR-1 decode!
        let w_vals: Vec<f32> = (1..=12).map(|v| v as f32 * 0.25).collect();
        let b_vals = vec![0.5f32, -0.5, 1.0];

        let g_prefill = build_linear_graph(4, 4, 3, &w_vals, &b_vals);
        let g_decode = build_linear_graph(1, 4, 3, &w_vals, &b_vals);

        let p_prefill = partition_graph(&shared, &g_prefill, None, false).unwrap();
        let k_prefill = compile_partition(
            &shared,
            &g_prefill,
            None,
            &p_prefill[0],
            "ar4_prefill".into(),
        )
        .unwrap();

        let p_decode = partition_graph(&shared, &g_decode, None, false).unwrap();
        let k_decode =
            compile_partition(&shared, &g_decode, None, &p_decode[0], "ar1_decode".into()).unwrap();

        // Verify cross-session deduplication: W + B = 2 unique weights registered ONCE,
        // reused TWICE by decode with exact byte savings!
        let stats = shared.stats();
        assert_eq!(stats.unique_weights, 2);
        assert_eq!(stats.deduplicated_weight_hits, 2);
        assert_eq!(
            stats.deduplicated_bytes_saved,
            ((w_vals.len() + b_vals.len()) * 4) as u64
        );
        assert_eq!(stats.graphs_compiled, 2);
        assert_eq!(tel.lock().unwrap().context_tensors_created, 2);
        assert_eq!(tel.lock().unwrap().htp_opt_level_seen, Some(3.0));

        // Execute prefill & decode on the live shared context.
        let x_decode = [1.0f32, 2.0, 3.0, 4.0];
        let x_decode_bytes: Vec<u8> = x_decode.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut y_decode_bytes = vec![0u8; 3 * 4];
        k_decode
            .execute_raw(&[&x_decode_bytes], &mut [&mut y_decode_bytes])
            .unwrap();
        let y_live: Vec<f32> = y_decode_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        // Expected: y[j] = sum_k x[k]*W[k,j] + b[j].
        let mut expected = [0.0f32; 3];
        for j in 0..3 {
            let mut acc = b_vals[j];
            for k in 0..4 {
                acc += x_decode[k] * w_vals[k * 3 + j];
            }
            expected[j] = acc;
        }
        for (a, b) in y_live.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5, "live mismatch: {a} vs {b}");
        }

        // Serialize BOTH graphs + ONE shared weight bank into ONE single `.bin`!
        let bin = shared.serialize_binary().unwrap();
        assert!(!bin.is_empty());

        // Inspect `.bin` via QnnSystemContext!
        let meta = shared.inspect_binary(&bin).unwrap();
        assert_eq!(meta.backend_id, QNN_BACKEND_ID_HTP);
        assert_eq!(meta.num_context_tensors, 2);
        assert_eq!(meta.graph_names, vec!["ar1_decode", "ar4_prefill"]);

        // Reload `.bin` into a brand-new `QnnSharedContext` and run BOTH graphs!
        let reloaded = QnnSharedContext::from_binary(Arc::clone(&rt), &bin).unwrap();

        let k_decode_reloaded = QnnCompiledGraphKernel::new(
            Arc::clone(&reloaded),
            "ar1_decode".into(),
            k_decode.input_specs().to_vec(),
            k_decode.output_specs().to_vec(),
        )
        .unwrap();
        let mut y_reloaded_bytes = vec![0u8; 3 * 4];
        k_decode_reloaded
            .execute_raw(&[&x_decode_bytes], &mut [&mut y_reloaded_bytes])
            .unwrap();
        let y_reloaded: Vec<f32> = y_reloaded_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(y_live, y_reloaded);

        let k_prefill_reloaded = QnnCompiledGraphKernel::new(
            Arc::clone(&reloaded),
            "ar4_prefill".into(),
            k_prefill.input_specs().to_vec(),
            k_prefill.output_specs().to_vec(),
        )
        .unwrap();
        let x_prefill_bytes: Vec<u8> = (0..16).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let mut y_prefill_bytes = vec![0u8; 12 * 4];
        k_prefill_reloaded
            .execute_raw(&[&x_prefill_bytes], &mut [&mut y_prefill_bytes])
            .unwrap();
        assert_eq!(reloaded.stats().graphs_retrieved, 2);
    }

    fn check_htp_binary(
        op: &str,
        kernel: QnnCompiledGraphKernel,
        check_codes: impl FnOnce(&QnnCompiledGraphKernel),
    ) {
        let owner = Arc::downgrade(kernel.shared_context());
        let runtime = Arc::downgrade(kernel.shared_context().runtime());
        let binary = kernel.shared_context().serialize_binary().unwrap();
        let name = kernel.graph_name().to_owned();
        let inputs = kernel.input_specs().to_vec();
        let outputs = kernel.output_specs().to_vec();
        drop(kernel);
        assert!(owner.upgrade().is_none(), "{op}");
        assert!(runtime.upgrade().is_none(), "{op}");
        let (rt, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
        let (gpu, rejected) = mock_runtime(QnnConfig::gpu(), false, false, false);
        assert!(QnnSharedContext::from_binary(gpu, &binary).is_err());
        assert_eq!(rejected.lock().unwrap().contexts_from_binary, 0);
        assert!(
            QnnSharedContext::from_binary(Arc::clone(&rt), &binary[..binary.len() - 1]).is_err()
        );
        let restored = QnnSharedContext::from_binary(rt, &binary).unwrap();
        drop(binary);
        let cached = QnnCompiledGraphKernel::new(restored, name, inputs, outputs).unwrap();
        check_codes(&cached);
        let trace = telemetry.lock().unwrap();
        assert_eq!(trace.contexts_from_binary, 1, "{op}");
        assert!(trace.ops_added.is_empty(), "{op}");
        assert_eq!(trace.graphs_finalized, 0, "{op}");
        assert_eq!(trace.graphs_executed, 1, "{op}");
    }

    #[test]
    fn qdq_int4_block32_fuses_directly_on_htp_and_falls_back_to_dq_matmul_on_gpu() {
        // Build pure standard ONNX opset 21 `DequantizeLinear(INT4, axis=0, block_size=32) -> MatMul`.
        let k = 32usize;
        let n = 4usize;
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);

        let x = add_val(&mut g, "x", DataType::Float32, &[1, k]);
        // Pack K*N = 128 signed 4-bit weights (alternating +1 and +2).
        let mut packed = vec![0u8; (k * n).div_ceil(2)];
        for idx in 0..(k * n) {
            let v: u8 = if idx % 2 == 0 { 1 } else { 2 };
            if idx % 2 == 0 {
                packed[idx / 2] |= v & 0x0F;
            } else {
                packed[idx / 2] |= (v & 0x0F) << 4;
            }
        }
        let w = add_val(&mut g, "w_int4", DataType::Int4, &[k, n]);
        set_inline_init(&mut g, w, DataType::Int4, vec![k, n], packed);

        let scales = vec![0.5f32; n]; // [K/32=1, N=4]
        let s = add_f32_initializer(&mut g, "w_scale", &[1, n], &scales);
        let dq_out = add_val(&mut g, "w_fp", DataType::Float32, &[k, n]);
        let mut dq_node = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(w), Some(s)],
            vec![dq_out],
        );
        dq_node.attributes.insert("axis".into(), Attribute::Int(0));
        dq_node
            .attributes
            .insert("block_size".into(), Attribute::Int(32));
        g.insert_node(dq_node);

        let y = add_val(&mut g, "y", DataType::Float32, &[1, n]);
        add_op(&mut g, "MatMul", vec![Some(x), Some(dq_out)], vec![Some(y)]);
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);

        // 1. HTP accepts fused quantized-weight MatMul directly -> single QNN `MatMul` op!
        let config = QnnConfig::htp();
        #[cfg(feature = "fusion-ablation")]
        let config = QnnConfig {
            ablation: config.ablation.observed(),
            ..config
        };
        #[cfg(feature = "fusion-ablation")]
        let report = config.ablation.clone();
        let (rt_htp, tel_htp) = mock_runtime(config, false, false, false);
        let ctx_htp = QnnSharedContext::new(rt_htp).unwrap();
        let parts_htp = partition_graph(&ctx_htp, &g, None, false).unwrap();
        assert_eq!(parts_htp.len(), 1);
        #[cfg(feature = "fusion-ablation")]
        {
            assert!(report.partitions().is_empty());
            assert_eq!(
                report.snapshot()[&crate::fusion::Rules::QnnQdqMatMul].changed,
                0
            );
        }
        let k_htp = compile_partition(&ctx_htp, &g, None, &parts_htp[0], "htp_qdq".into()).unwrap();
        #[cfg(feature = "fusion-ablation")]
        {
            assert_eq!(report.partitions(), vec![vec!["MatMul".to_string()]]);
            assert_eq!(
                report.snapshot()[&crate::fusion::Rules::QnnQdqMatMul].changed,
                1
            );
        }
        assert_eq!(tel_htp.lock().unwrap().ops_added, vec!["MatMul"]);

        // Execute and verify exact dequantized dot product!
        // Each column j has 32 elements of value (if j%2==0 { 1 } else { 2 }) * 0.5
        // (since k*n is row-major with n=4 even, col j has constant nibble!).
        let x_bytes: Vec<u8> = vec![1.0f32; k]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut y_bytes = vec![0u8; n * 4];
        k_htp.execute_raw(&[&x_bytes], &mut [&mut y_bytes]).unwrap();
        let y_vals: Vec<f32> = y_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(y_vals, [16.0, 32.0, 16.0, 32.0]);
        drop((k_htp, parts_htp, ctx_htp, tel_htp));
        #[cfg(feature = "fusion-ablation")]
        {
            drop(report);
            let mut config = QnnConfig::htp();
            config.ablation = config
                .ablation
                .without_exact([crate::fusion::Rules::QnnQdqMatMul])
                .observed();
            let disabled = config.ablation.clone();
            let (rt, _) = mock_runtime(config, false, false, false);
            let ctx = QnnSharedContext::new(rt).unwrap();
            let control = partition_graph(&ctx, &g, None, false).unwrap();
            assert_eq!(control.len(), 1);
            let kernel = compile_partition(&ctx, &g, None, &control[0], "disabled".into()).unwrap();
            assert_eq!(disabled.partitions(), vec![vec!["Dequantize", "MatMul"]]);
            let counts = &disabled.snapshot()[&crate::fusion::Rules::QnnQdqMatMul];
            assert_eq!(
                (counts.proposals, counts.skipped, counts.changed),
                (1, 1, 0)
            );
            let mut result = vec![0xee; n * 4];
            kernel.execute_raw(&[&x_bytes], &mut [&mut result]).unwrap();
            assert_eq!(result, y_bytes);
        }

        let model = {
            let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
            assert_eq!(crate::lowering::rewrite_qdq(&rt, &mut g, None).unwrap(), 1);
            assert_eq!(
                g.nodes().values().next().unwrap().op_type,
                "QdqWeightMatMul"
            );
            nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap()
        };
        drop(g);
        let g = nxrt_loader::load_model_ir_bytes(&model, &Default::default()).unwrap();
        drop(model);
        let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &g, None, false).unwrap();
        let kernel = compile_partition(&ctx, &g, None, &parts[0], "reloaded".into()).unwrap();
        let mut replay = vec![0u8; n * 4];
        kernel.execute_raw(&[&x_bytes], &mut [&mut replay]).unwrap();
        assert_eq!(y_bytes, replay);
        // 2. GPU mock rejecting direct INT4 MatMul -> dynamic fallback to `Dequantize -> MatMul`!
        let (rt_gpu, tel_gpu) = mock_runtime(QnnConfig::gpu(), true, false, false);
        let ctx_gpu = QnnSharedContext::new(rt_gpu).unwrap();
        let parts_gpu = partition_graph(&ctx_gpu, &g, None, false).unwrap();
        let k_gpu = compile_partition(&ctx_gpu, &g, None, &parts_gpu[0], "gpu_qdq".into()).unwrap();
        let mut gpu_output = vec![0xee; n * 4];
        k_gpu
            .execute_raw(&[&x_bytes], &mut [&mut gpu_output])
            .unwrap();
        assert_eq!(gpu_output, y_bytes);
        assert_eq!(
            tel_gpu.lock().unwrap().ops_added,
            vec!["Dequantize", "MatMul"]
        );
        drop((g, parts, ctx, k_gpu, parts_gpu, ctx_gpu));
        check_htp_binary("QdqWeightMatMul", kernel, |cached| {
            let mut restored = vec![0xee; n * 4];
            cached
                .execute_raw(&[&x_bytes], &mut [&mut restored])
                .unwrap();
            assert_eq!(restored, y_bytes);
        });
    }

    #[cfg(feature = "fusion-ablation")]
    #[test]
    fn qdq_regions_report_only_finalized_units() {
        use crate::fusion::Rules as R;
        use nxrt_optimizer::ablation::Ablation;

        let cases = [
            ("Split", R::QnnQdqSplit),
            ("Add", R::QnnQdqBinary),
            ("Sub", R::QnnQdqBinary),
            ("Mul", R::QnnQdqBinary),
            ("MatMul", R::QnnQdqActivationMatMul),
            ("Sigmoid", R::QnnQdqUnary),
            ("Gelu", R::QnnQdqUnary),
            ("Softmax", R::QnnQdqUnary),
            ("Transpose", R::QnnQdqUnary),
            ("Bias", R::QnnQdqBias),
            ("Concat", R::QnnQdqConcat),
            ("Reshape", R::QnnQdqReshape),
            ("Relu", R::QnnQdqUnary),
        ];
        // The block-32 test exercises the weight parent itself. Every
        // other optional site must have a concrete source graph here.
        for entry in R::RULES {
            if entry.optional() && *entry != R::QnnQdqMatMul {
                assert!(
                    cases
                        .iter()
                        .any(|(_, rule)| entry == rule || entry.key() == rule.family()),
                    "missing executable QNN control for {entry:?}"
                );
            }
        }
        for (op, rule) in cases {
            let mut g = Graph::new();
            g.ensure_opset_import("", 21);
            let scale = add_f32_initializer(&mut g, "s", &[], &[0.25]);
            let zp = add_val(&mut g, "zp", DataType::Uint16, &[]);
            set_inline_init(
                &mut g,
                zp,
                DataType::Uint16,
                vec![],
                128u16.to_le_bytes().to_vec(),
            );
            let mut inputs = Vec::new();
            let mut args = Vec::new();
            for name in if matches!(op, "Add" | "Sub" | "Mul" | "MatMul" | "Concat") {
                &["a", "b"][..]
            } else {
                &["a"][..]
            } {
                let x = add_val(&mut g, name, DataType::Uint16, &[2, 2]);
                let f = add_val(&mut g, &format!("{name}_fp"), DataType::Float32, &[2, 2]);
                add_op(
                    &mut g,
                    "DequantizeLinear",
                    vec![Some(x), Some(scale), Some(zp)],
                    vec![Some(f)],
                );
                inputs.push(x);
                args.push(Some(f));
            }
            let dims = match op {
                "Reshape" => {
                    let shape = add_val(&mut g, "shape", DataType::Int64, &[2]);
                    set_inline_init(
                        &mut g,
                        shape,
                        DataType::Int64,
                        vec![2],
                        [1i64, 4].into_iter().flat_map(i64::to_le_bytes).collect(),
                    );
                    args.push(Some(shape));
                    [1, 4]
                }
                "Bias" => {
                    args.push(Some(add_f32_initializer(&mut g, "bias", &[2], &[0.5, 1.0])));
                    [2, 2]
                }
                "Split" => [2, 1],
                "Concat" => [4, 2],
                _ => [2, 2],
            };
            let count = if op == "Split" { 2 } else { 1 };
            let floats: Vec<_> = (0..count)
                .map(|i| add_val(&mut g, &format!("f{i}"), DataType::Float32, &dims))
                .collect();
            let id = add_op(
                &mut g,
                if op == "Bias" { "Add" } else { op },
                args,
                floats.iter().copied().map(Some).collect(),
            );
            if op == "Concat" {
                g.node_mut(id)
                    .attributes_mut()
                    .insert("axis".into(), Attribute::Int(0));
            }
            if op == "Split" {
                g.node_mut(id)
                    .attributes_mut()
                    .insert("axis".into(), Attribute::Int(-1));
                g.node_mut(id)
                    .attributes_mut()
                    .insert("num_outputs".into(), Attribute::Int(2));
            }
            let mut outputs = Vec::new();
            for (i, f) in floats.into_iter().enumerate() {
                let y = add_val(&mut g, &format!("y{i}"), DataType::Uint16, &dims);
                add_op(
                    &mut g,
                    "QuantizeLinear",
                    vec![Some(f), Some(scale), Some(zp)],
                    vec![Some(y)],
                );
                outputs.push(y);
            }
            g.set_inputs(inputs);
            g.set_outputs(outputs);
            // Compare actual encoded output against hand-computed codes for
            // [[1,-1],[2,0]] and [[2,1],[0,1]], scale 1/4 and zero point 128.
            let expected: &[u16] = match op {
                "Add" => &[140, 128, 136, 132],
                "Sub" => &[124, 120, 136, 124],
                "Mul" => &[136, 124, 128, 128],
                "MatMul" => &[136, 128, 144, 136],
                "Relu" => &[132, 128, 136, 128],
                "Sigmoid" => &[131, 129, 132, 130],
                "Softmax" => &[132, 128, 132, 128],
                "Bias" => &[134, 128, 138, 132],
                "Concat" => &[132, 124, 136, 128, 136, 132, 128, 132],
                "Reshape" => &[132, 124, 136, 128],
                "Transpose" => &[132, 136, 124, 128],
                "Split" => &[132, 136, 124, 128],
                "Gelu" => &[131, 127, 136, 128],
                _ => unreachable!(),
            };
            let check_codes = |kernel: &QnnCompiledGraphKernel| {
                let encode = |a: &[u16]| a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
                let x = encode(&[132, 124, 136, 128]);
                let b = encode(&[136, 132, 128, 132]);
                let args = kernel
                    .input_specs()
                    .iter()
                    .map(|s| match s.onnx_name.as_str() {
                        "a" => x.as_slice(),
                        "b" => b.as_slice(),
                        _ => panic!("unexpected runtime input"),
                    })
                    .collect::<Vec<_>>();
                let mut actual = kernel
                    .output_specs()
                    .iter()
                    .map(|s| vec![0xee; s.byte_len])
                    .collect::<Vec<_>>();
                assert_eq!(actual.len(), if op == "Split" { 2 } else { 1 });
                let mut slots = actual.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>();
                kernel.execute_raw(&args, &mut slots).unwrap();
                assert_eq!(actual.concat(), encode(expected), "{op}");
            };
            let signature = |unit: &crate::lowering::LoweredUnit| {
                unit.ops
                    .iter()
                    .map(|op| {
                        let describe = |t: &crate::lowering::LoweredTensor| {
                            (t.data_type(), t.dims().to_vec(), t.quant().clone())
                        };
                        (
                            op.qnn_op_type,
                            op.params.clone(),
                            op.inputs.iter().map(describe).collect::<Vec<_>>(),
                            op.outputs.iter().map(describe).collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            // Retain only ordinary vendor parameter values for comparison.
            let mut active_signature = None;
            let mut policies = vec![
                Ablation::default(),
                Ablation::default().without_exact([rule.clone()]),
            ];
            if rule.family() != rule.key() {
                let parent = R::RULES.iter().find(|r| r.key() == rule.family()).unwrap();
                policies.push(Ablation::default().without([parent.clone()]));
            }
            for (arm, policy) in policies.into_iter().enumerate() {
                let disabled = arm != 0;
                let mut config = QnnConfig::htp();
                let report = policy.observed();
                config.ablation = report.clone();
                let (rt, _) = mock_runtime(config, false, false, false);
                let ctx = QnnSharedContext::new(rt).unwrap();
                let parts = partition_graph(&ctx, &g, None, false).unwrap();
                let snapshot = report.snapshot();
                let counts = snapshot
                    .get(&rule)
                    .unwrap_or_else(|| panic!("missing {op}: {snapshot:?}"));
                assert_eq!(
                    (counts.proposals, counts.skipped, counts.changed),
                    (1, usize::from(disabled), 0),
                    "{op}"
                );
                assert_eq!(parts.len(), 1, "{op}");
                let part = &parts[0];
                assert_eq!(part.output_values, g.outputs());
                assert_eq!(part.node_ids.len(), g.num_nodes(), "{op}");
                let vendor_op = match op {
                    "Add" | "Bias" => "ElementWiseAdd",
                    "Sub" => "ElementWiseSubtract",
                    "Mul" => "ElementWiseMultiply",
                    other => other,
                };
                if disabled {
                    assert!(
                        part.units.iter().all(|u| u.consumed_nodes.len() == 1),
                        "{op}"
                    );
                    let kernel =
                        compile_partition(&ctx, &g, None, part, "disabled".into()).unwrap();
                    let mut path = vec!["Dequantize"; g.inputs().len()];
                    path.push(vendor_op);
                    path.extend(vec!["Quantize"; count]);
                    assert_eq!(report.partitions(), vec![path], "{op}");
                    assert_eq!(report.snapshot()[&rule].changed, 0);
                    check_codes(&kernel);
                    continue;
                }
                assert_eq!(part.units.len(), 1, "{op}");
                active_signature = Some(signature(&part.units[0]));
                let mut bad = part.clone();
                let mut conflict = bad.units[0].ops[0].inputs[0].clone();
                let crate::lowering::LoweredTensor::OnnxValue { quant, .. } = &mut conflict else {
                    unreachable!()
                };
                *quant = crate::shared_context::QuantEncoding::ScaleOffset {
                    scale: 0.125,
                    offset: 0,
                };
                bad.units[0].ops[0].inputs.push(conflict);
                assert!(compile_partition(&ctx, &g, None, &bad, "bad".into()).is_err());
                assert_eq!(report.snapshot()[&rule].changed, 0);
                let kernel = compile_partition(&ctx, &g, None, part, "ok".into()).unwrap();
                check_codes(&kernel);
                assert_eq!(report.partitions(), vec![vec![vendor_op]], "{op}");
                assert_eq!(report.snapshot()[&rule].changed, 1);
            }
            // Encode from a separate arena and reload with a fresh context
            // and the corresponding source rewrite disabled.
            let bytes = {
                let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
                if op == "Reshape" {
                    let mut dynamic = g.clone();
                    let shape = g.node(id).inputs()[1].unwrap();
                    dynamic.remove_initializer(shape);
                    dynamic.add_input(shape);
                    assert_eq!(
                        crate::lowering::rewrite_qdq(&rt, &mut dynamic, None).unwrap(),
                        0
                    );
                }
                if op == "Relu" {
                    let mut fanout = g.clone();
                    let input = g.node(id).inputs()[0].unwrap();
                    let f = add_val(&mut fanout, "other_fp", DataType::Float32, &dims);
                    let y = add_val(&mut fanout, "other_y", DataType::Uint16, &dims);
                    add_op(&mut fanout, "Sigmoid", vec![Some(input)], vec![Some(f)]);
                    add_op(
                        &mut fanout,
                        "QuantizeLinear",
                        vec![Some(f), Some(scale), Some(zp)],
                        vec![Some(y)],
                    );
                    fanout.add_output(y);
                    let mut exposed = fanout.clone();
                    exposed.add_output(input);
                    for (mut graph, expected) in [(fanout, 2), (exposed, 3)] {
                        assert_eq!(
                            crate::lowering::rewrite_qdq(&rt, &mut graph, None).unwrap(),
                            2
                        );
                        assert_eq!(graph.nodes().len(), expected);
                        graph.validate().unwrap();
                    }
                }
                let mut lowered = g.clone();
                assert_eq!(
                    crate::lowering::rewrite_qdq(&rt, &mut lowered, None).unwrap(),
                    1,
                    "{op}"
                );
                assert_eq!(lowered.nodes().len(), 1, "{op}");
                let n = lowered.nodes().values().next().unwrap();
                assert_eq!(n.domain(), "pkg.nxrt._private.qnn");
                assert!(!n.has_runtime_artifact());
                assert_eq!(n.op_type, format!("Qdq{op}"));
                nxrt_loader::encode_model(&nxrt_loader::Model::new(&lowered)).unwrap()
            };
            if op == "Split" {
                let first = g.outputs()[0];
                let second = g.outputs()[1];
                let read = add_val(&mut g, "read", DataType::Uint16, &dims);
                let reader = add_op(&mut g, "Identity", vec![Some(first)], vec![Some(read)]);
                let captures = g.captured_inputs_by_node();
                let mut order = g.topological_order_with_captured_inputs(&captures).unwrap();
                let last = g.value(second).producer().unwrap();
                order.retain(|n| *n != reader && *n != last);
                order.extend([reader, last]);
                let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
                let plan = crate::lowering::lower_graph_candidates_in_order(
                    &rt, &g, None, &order, &captures,
                );
                assert!(
                    plan.selected.is_empty(),
                    "Split cannot publish its first output after its reader"
                );
            }
            drop(g);
            let mut replay = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            let mut config = QnnConfig::htp();
            config.ablation = config.ablation.without_exact([rule.clone()]).observed();
            let report = config.ablation.clone();
            let (rt, _) = mock_runtime(config, false, false, false);
            let ctx = QnnSharedContext::new(rt).unwrap();
            let parts = partition_graph(&ctx, &replay, None, false).unwrap();
            assert_eq!(parts.len(), 1);
            assert_eq!(parts[0].units.len(), 1);
            assert_eq!(parts[0].output_values, replay.outputs());
            let kernel =
                compile_partition(&ctx, &replay, None, &parts[0], "reload".into()).unwrap();
            drop(bytes);
            assert_eq!(
                active_signature.unwrap(),
                signature(&parts[0].units[0]),
                "{op}"
            );
            check_codes(&kernel);
            assert!(
                report
                    .snapshot()
                    .get(&rule)
                    .is_none_or(|s| s.proposals == 0 && s.changed == 0)
            );
            let mut bad_scale = replay.clone();
            let node = bad_scale.nodes().values().next().unwrap();
            let scale_id = node.inputs()[1].unwrap();
            set_inline_init(
                &mut bad_scale,
                scale_id,
                DataType::Float32,
                vec![],
                f32::NAN.to_le_bytes().to_vec(),
            );
            assert!(partition_graph(&ctx, &bad_scale, None, false).is_err());
            let id = replay.nodes().keys().next().unwrap();
            let data = replay.node(id).inputs()[0].unwrap();
            replay
                .value_mut(data)
                .set_layout(nxrt_ir::TensorLayout::strided(vec![0, 0]));
            assert!(partition_graph(&ctx, &replay, None, false).is_err());
            replay
                .value_mut(data)
                .set_layout(nxrt_ir::TensorLayout::contiguous());
            replay
                .node_mut(id)
                .attributes_mut()
                .insert("axes".into(), Attribute::Ints(vec![]));
            assert!(partition_graph(&ctx, &replay, None, false).is_err());

            // Restore with only the binary and owned I/O metadata. No source
            // graph, compiler state, vendor context or kernel can be reused.
            drop((parts, replay, bad_scale, ctx, report));
            check_htp_binary(op, kernel, check_codes);
        }
    }

    #[test]
    fn full_qdq_uint16_preserves_quantized_residual_flow_without_fp32_round_trips() {
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);

        let x = add_val(&mut g, "x", DataType::Float32, &[1, 4]);
        let scale = add_f32_initializer(&mut g, "s", &[], &[1.0 / 32767.0]);
        let zp_bytes = 32768u16.to_le_bytes().to_vec();
        let zp = add_val(&mut g, "zp", DataType::Uint16, &[]);
        set_inline_init(&mut g, zp, DataType::Uint16, vec![], zp_bytes);

        // Branch 1: Q -> DQ(x)
        let xq = add_val(&mut g, "xq", DataType::Uint16, &[1, 4]);
        let xdq = add_val(&mut g, "xdq", DataType::Float32, &[1, 4]);
        add_op(
            &mut g,
            "QuantizeLinear",
            vec![Some(x), Some(scale), Some(zp)],
            vec![Some(xq)],
        );
        add_op(
            &mut g,
            "DequantizeLinear",
            vec![Some(xq), Some(scale), Some(zp)],
            vec![Some(xdq)],
        );

        // Branch 2: Q -> DQ(x2)
        let x2 = add_val(&mut g, "x2", DataType::Float32, &[1, 4]);
        let x2q = add_val(&mut g, "x2q", DataType::Uint16, &[1, 4]);
        let x2dq = add_val(&mut g, "x2dq", DataType::Float32, &[1, 4]);
        add_op(
            &mut g,
            "QuantizeLinear",
            vec![Some(x2), Some(scale), Some(zp)],
            vec![Some(x2q)],
        );
        add_op(
            &mut g,
            "DequantizeLinear",
            vec![Some(x2q), Some(scale), Some(zp)],
            vec![Some(x2dq)],
        );

        // Residual Add -> Q -> DQ
        let sum_fp = add_val(&mut g, "sum_fp", DataType::Float32, &[1, 4]);
        let sum_q = add_val(&mut g, "sum_q", DataType::Uint16, &[1, 4]);
        let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);
        add_op(
            &mut g,
            "Add",
            vec![Some(xdq), Some(x2dq)],
            vec![Some(sum_fp)],
        );
        add_op(
            &mut g,
            "QuantizeLinear",
            vec![Some(sum_fp), Some(scale), Some(zp)],
            vec![Some(sum_q)],
        );
        add_op(
            &mut g,
            "DequantizeLinear",
            vec![Some(sum_q), Some(scale), Some(zp)],
            vec![Some(y)],
        );

        g.set_inputs(vec![x, x2]);
        g.set_outputs(vec![y]);

        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &g, None, false).unwrap();
        let _k = compile_partition(&ctx, &g, None, &parts[0], "qdq_res".into()).unwrap();

        // Notice: ONLY the 2 boundary `Quantize`s, 1 quantized `ElementWiseAdd`, and 1
        // boundary `Dequantize` are emitted — the interior DQ+DQ+Q FP32 round-trip is GONE!
        let ops = tel.lock().unwrap().ops_added.clone();
        assert_eq!(
            ops,
            vec!["Quantize", "Quantize", "ElementWiseAdd", "Dequantize"]
        );
    }

    #[test]
    fn standard_opset23_attention_gqa_decomposes_cleanly_without_ms_gqa() {
        let mut g = Graph::new();
        g.ensure_opset_import("", 23);

        let q = add_val(&mut g, "q", DataType::Float16, &[1, 4, 2, 8]);
        let k = add_val(&mut g, "k", DataType::Float16, &[1, 2, 2, 8]);
        let v = add_val(&mut g, "v", DataType::Float16, &[1, 2, 2, 8]);
        let pk = add_val(&mut g, "pk", DataType::Float16, &[1, 2, 4, 8]);
        let pv = add_val(&mut g, "pv", DataType::Float16, &[1, 2, 4, 8]);
        let out = add_val(&mut g, "out", DataType::Float16, &[1, 4, 2, 8]);
        let pres_k = add_val(&mut g, "pres_k", DataType::Float16, &[1, 2, 6, 8]);
        let pres_v = add_val(&mut g, "pres_v", DataType::Float16, &[1, 2, 6, 8]);

        let mut attn = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
            vec![out, pres_k, pres_v],
        );
        attn.attributes
            .insert("is_causal".into(), Attribute::Int(1));
        g.insert_node(attn);
        g.set_inputs(vec![q, k, v, pk, pv]);
        g.set_outputs(vec![out, pres_k, pres_v]);

        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &g, None, false).unwrap();
        let _k = compile_partition(&ctx, &g, None, &parts[0], "attn".into()).unwrap();

        let ops = tel.lock().unwrap().ops_added.clone();
        assert!(ops.contains(&"Concat".to_string()));
        assert!(
            !ops.contains(&"Tile".to_string()),
            "zero-copy 4-D broadcast GQA must not emit Tile copies: {ops:?}"
        );
        assert!(ops.contains(&"Reshape".to_string()));
        assert!(ops.contains(&"Softmax".to_string()));
        assert_eq!(ops.iter().filter(|o| o.as_str() == "MatMul").count(), 2);
    }

    #[test]
    fn convex_partitioning_splits_around_backend_rejected_op() {
        // Add -> Relu (rejected by mock) -> Mul: must produce 2 acyclic QNN partitions!
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);
        let a = add_val(&mut g, "a", DataType::Float32, &[1, 4]);
        let b = add_val(&mut g, "b", DataType::Float32, &[1, 4]);
        let c = add_val(&mut g, "c", DataType::Float32, &[1, 4]);
        let t1 = add_val(&mut g, "t1", DataType::Float32, &[1, 4]);
        let t2 = add_val(&mut g, "t2", DataType::Float32, &[1, 4]);
        let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);

        add_op(&mut g, "Add", vec![Some(a), Some(b)], vec![Some(t1)]);
        add_op(&mut g, "Relu", vec![Some(t1)], vec![Some(t2)]);
        add_op(&mut g, "Mul", vec![Some(t2), Some(c)], vec![Some(y)]);
        g.set_inputs(vec![a, b, c]);
        g.set_outputs(vec![y]);

        let (rt, _) = mock_runtime(QnnConfig::htp(), false, true, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &g, None, true).unwrap();
        assert_eq!(
            parts.len(),
            2,
            "must split into 2 convex partitions around Relu"
        );
        assert_eq!(parts[0].node_ids.len(), 1);
        assert_eq!(parts[1].node_ids.len(), 1);
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn ep_context_sessions_replay_their_own_binary_without_recompiling() {
        use nxrt_session::{CompiledPartition, InferenceSession, Tensor};
        let (runtime, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
        let base = QnnSharedContext::new(Arc::clone(&runtime)).unwrap();
        let consumer = Arc::new(QnnExecutionProvider::with_shared_context(
            Arc::clone(&base),
            None,
        ));
        let dir = std::env::temp_dir().join(format!("nxrt-qnn-replay-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut sessions = Vec::new();
        for (mode, scale) in [("0", 2.0), ("1", 3.0)] {
            let graph = build_linear_graph(1, 2, 2, &[scale, 0.0, 0.0, scale], &[1.0, 2.0]);
            let ep = Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(Arc::clone(&runtime)).unwrap(),
                Some("same_name"),
            ));
            let session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(ep.clone())
                .option("ep.context_enable", "1")
                .option("ep.context_embed_mode", mode)
                .build()
                .unwrap();
            let node = session.graph().nodes().values().next().unwrap();
            assert!(crate::is_qnn_fused_node(node));
            let path = session
                .export_ep_context(
                    &dir.join(format!("graph-{mode}.onnx")),
                    &[CompiledPartition {
                        ep: ep.as_ref(),
                        partition_name: "same_name".into(),
                        covered_nodes: vec![node.id()],
                    }],
                )
                .unwrap();
            drop(session);
            drop(ep);
            if mode == "1" {
                let pristine = nxrt_loader::load_model(&path, &Default::default()).unwrap();
                for field in ["partition_name", "input", "output"] {
                    let mut bad = pristine.clone();
                    let id = bad.nodes().values().next().unwrap().id();
                    let x = bad.inputs()[0];
                    let y = bad.outputs()[0];
                    match field {
                        "partition_name" => {
                            bad.node_mut(id).attributes_mut().insert(
                                "partition_name".into(),
                                Attribute::String(b"missing_graph".to_vec()),
                            );
                        }
                        "input" => bad.value_mut(x).set_shape(static_shape([1, 2, 1])),
                        _ => bad.value_mut(y).set_dtype(DataType::Int32),
                    }
                    let err = InferenceSession::builder()
                        .model_graph(bad, Default::default())
                        .execution_provider(consumer.clone())
                        .build()
                        .err()
                        .expect("reject a changed boundary")
                        .to_string();
                    assert!(err.contains(field) && err.contains("same_name"), "{err}");
                    assert_eq!(telemetry.lock().unwrap().contexts_from_binary, 1);
                }
            }
            let replay = InferenceSession::builder()
                .model(&path)
                .execution_provider(consumer.clone())
                .build()
                .unwrap();
            assert!(
                replay
                    .graph()
                    .nodes()
                    .values()
                    .all(crate::is_qnn_fused_node)
            );
            sessions.push((replay, scale));
        }
        assert!(Arc::ptr_eq(&base, &consumer.shared_context().unwrap()));
        let x = Tensor::from_f32(&[1, 1, 2], &[4., 7.]).unwrap();
        for _ in 0..2 {
            for (session, scale) in &mut sessions {
                let y = session.run(&[("x", &x)]).unwrap();
                let expected =
                    Tensor::from_f32(&[1, 1, 2], &[4. * *scale + 1., 7. * *scale + 2.]).unwrap();
                assert_eq!(y[0].as_bytes(), expected.as_bytes());
            }
        }
        // Export must follow the first graph's pin, even after the second
        // model with the same partition name has run on the same provider.
        let graph = sessions[0].0.graph();
        let id = graph.nodes().values().next().unwrap().id();
        let err = consumer
            .save_partition_context(graph, &[id], "missing")
            .unwrap_err();
        assert!(err.to_string().contains("qnn_graph_name"));
        let saved = consumer
            .save_partition_context(graph, &[id], "same_name")
            .unwrap();
        let info = runtime.inspect_context_binary(&saved.data).unwrap();
        assert_eq!(info.graph_names, ["same_name"]);
        let shared = QnnSharedContext::from_binary(runtime, &saved.data).unwrap();
        let info = info.graphs.into_iter().next().unwrap();
        let kernel =
            QnnCompiledGraphKernel::new(shared, info.name, info.inputs, info.outputs).unwrap();
        let mut output = [0u8; 8];
        kernel
            .execute_raw(&[x.as_bytes()], &mut [&mut output])
            .unwrap();
        assert_eq!(
            output.as_slice(),
            [9f32, 16.].map(f32::to_le_bytes).concat()
        );
        let stats = telemetry.lock().unwrap();
        assert_eq!(stats.graphs_finalized, 2);
        assert_eq!(stats.contexts_from_binary, 3);
        assert_eq!(stats.graphs_executed, 5);
        drop(stats);
        drop(sessions);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession")]
    fn shared_binary_feedback_keeps_publication_and_weights_separate() {
        use nxrt_session::state::{
            GraphStateBinding, StateConflict, StateExtent, TensorSlot, TensorStateSpec,
            WriteOutcome,
        };
        use nxrt_session::{InferenceSession, SharedWeightGroup, Tensor};
        let (runtime, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
        let stats = || telemetry.lock().unwrap().clone();
        let compile = |scale| {
            let ctx = QnnSharedContext::new(runtime.clone()).unwrap();
            let graph = build_linear_graph(1, 2, 2, &[scale, 0., 0., scale], &[1., -1.]);
            let parts = partition_graph(&ctx, &graph, None, false).unwrap();
            for name in ["first", "next"] {
                compile_partition(&ctx, &graph, None, &parts[0], name.into()).unwrap();
            }
            let ep = QnnExecutionProvider::with_shared_context(ctx, None);
            let binary = ep.save_context().unwrap();
            (
                context_replay::wrapper(&graph, "first", &binary),
                context_replay::wrapper(&graph, "next", &binary),
                graph,
            )
        };
        let (first, next, source) = compile(2.);
        let (other, _, _) = compile(3.);
        let compiled = stats().graphs_finalized;
        let group = SharedWeightGroup::new("feedback");
        let owner = Arc::new(QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime.clone()).unwrap(),
            None,
        ));
        let spec = TensorStateSpec::new(
            &group,
            vec![TensorSlot {
                name: "history".into(),
                dtype: DataType::Float32,
                shape: [1, 1, 2].map(StateExtent::Fixed).into(),
            }],
        )
        .unwrap();
        let bind = |wrapper: &Graph, ep: Arc<QnnExecutionProvider>, original: Option<&Graph>| {
            let builder = InferenceSession::builder()
                .execution_provider(ep)
                .weight_sharing_group(&group);
            match original {
                Some(graph) => {
                    let bytes =
                        nxrt_loader::encode_model(&nxrt_loader::Model::new(wrapper)).unwrap();
                    builder
                        .model_graph(graph.clone(), Default::default())
                        .build_with_embedded_ep_context(&bytes, None)
                }
                None => builder
                    .model_graph(wrapper.clone(), Default::default())
                    .build(),
            }
            .unwrap()
            .bind_state(
                &spec,
                &[GraphStateBinding {
                    slot: "history",
                    input: "x",
                    output: "y",
                }],
            )
            .unwrap()
        };
        let mut a = bind(&first, owner.clone(), None);
        let mut b = bind(
            &next,
            Arc::new(QnnExecutionProvider::new(QnnConfig::htp())),
            Some(&source),
        );
        let mut c = bind(&first, owner.clone(), Some(&source));
        assert_eq!(stats().graphs_finalized, compiled);
        assert_eq!(stats().contexts_from_binary, 1);
        assert_eq!(stats().graphs_retrieved, 2);
        let mut different = bind(&other, owner.clone(), None);
        assert_eq!(stats().contexts_from_binary, 2);
        assert_eq!(group.stats().ep_shared_contexts, 3);

        let head = spec
            .start(vec![(
                "history",
                Tensor::from_f32(&[1, 1, 2], &[1., 4.]).unwrap(),
            )])
            .unwrap();
        let initial = head.pin().unwrap();
        let fork = initial.fork();
        let first_step = a
            .run(head.reserve(initial.version()).unwrap(), &[])
            .unwrap();
        assert_eq!(
            first_step.state.get().get("history").unwrap().to_vec_f32(),
            [3., 7.]
        );
        drop(a);
        let ticket = head.reserve(first_step.state.version()).unwrap();
        let candidate = b.stage(ticket.base().get(), &[]).unwrap();
        assert_eq!(
            candidate.state.get("history").unwrap().to_vec_f32(),
            [7., 13.]
        );
        assert_eq!(ticket.cancellation().cancel(), WriteOutcome::Aborted);
        assert_eq!(
            ticket.publish(candidate.state),
            Err(StateConflict::Cancelled)
        );
        assert_eq!(&head.version().unwrap(), first_step.state.version());
        let retry = b
            .run(head.reserve(first_step.state.version()).unwrap(), &[])
            .unwrap();
        assert_eq!(
            retry.state.get().get("history").unwrap().to_vec_f32(),
            [7., 13.]
        );
        let branch = c
            .run(fork.reserve(&fork.version().unwrap()).unwrap(), &[])
            .unwrap();
        assert_eq!(
            branch.state.get().get("history").unwrap().to_vec_f32(),
            [3., 7.]
        );
        let last = different
            .run(fork.reserve(branch.state.version()).unwrap(), &[])
            .unwrap();
        assert_eq!(
            last.state.get().get("history").unwrap().to_vec_f32(),
            [10., 20.]
        );
        assert_eq!(initial.get().get("history").unwrap().to_vec_f32(), [1., 4.]);
        let freed = stats().context_freed;
        drop((b, c));
        assert_eq!(stats().context_freed, freed + 1);
        assert_eq!(group.stats().ep_shared_contexts, 2);
        drop(different);
        assert_eq!(group.stats().ep_shared_contexts, 1);
        // The provider stays attached but cannot keep a dead binary resident.
        drop(bind(&first, owner.clone(), None));
        assert_eq!(stats().contexts_from_binary, 3);
    }

    #[test]
    fn shared_binary_feedback_requires_matching_owner_target_and_static_tensors() {
        let (rt, telemetry) = mock_runtime(
            QnnConfig::htp().with_htp(|h| h.weight_sharing_enabled = true),
            false,
            false,
            false,
        );
        let loads = || telemetry.lock().unwrap().contexts_from_binary;
        let shared = QnnSharedContext::new(rt.clone()).unwrap();
        let graph = build_linear_graph(1, 2, 2, &[2., 0., 0., 2.], &[1., -1.]);
        let parts = partition_graph(&shared, &graph, None, false).unwrap();
        compile_partition(&shared, &graph, None, &parts[0], "step".into()).unwrap();
        let ep = QnnExecutionProvider::with_shared_context(shared, None);
        let mut binary = ep.save_context().unwrap();
        let model = context_replay::wrapper(&graph, "step", &binary);
        binary.covered_nodes = vec![model.nodes().values().next().unwrap().id()];
        let group = nxrt_ep_api::SharedWeightGroup::new("same");
        ep.attach_shared_weight_group(&group).unwrap();
        let session = group.attach_session("live");
        let foreign = nxrt_ep_api::SharedWeightGroup::new("same").attach_session("live");
        let _live = ep.bind_context(&model, &binary, Some(&session)).unwrap();
        assert!(ep.bind_context(&model, &binary, Some(&foreign)).is_err());
        let version = std::mem::replace(&mut binary.ep_version, "wrong".into());
        assert!(ep.bind_context(&model, &binary, Some(&session)).is_err());
        binary.ep_version = version;
        assert_eq!(loads(), 1);
        ep.bind_context(&model, &binary, None).unwrap();
        let target = std::mem::take(&mut binary.device_fingerprint);
        ep.bind_context(&model, &binary, Some(&session)).unwrap();
        binary.device_fingerprint = target;
        assert_eq!(loads(), 3);

        // Change only the first context tensor role in the mock wire format.
        let mut cursor = Cursor {
            buf: &binary.data,
            pos: MOCK_BIN_MAGIC.len(),
        };
        cursor.read_u32().unwrap(); // backend
        assert!(cursor.read_u32().unwrap() > 0);
        cursor.read_u32().unwrap(); // tensor ID
        cursor.read_str().unwrap(); // tensor name
        let offset = cursor.pos;
        assert_eq!(cursor.read_u32(), Some(QNN_TENSOR_TYPE_STATIC));
        binary.data.to_mut()[offset..offset + 4]
            .copy_from_slice(&QNN_TENSOR_TYPE_UPDATEABLE_STATIC.to_le_bytes());
        assert!(
            !rt.inspect_context_binary(&binary.data)
                .unwrap()
                .supports_shared_replay
        );
        for _ in 0..2 {
            ep.bind_context(&model, &binary, Some(&session)).unwrap();
        }
        assert_eq!(loads(), 5);
        assert_eq!(group.stats().ep_shared_contexts, 2);
    }

    #[test]
    fn provider_save_and_load_ep_context_round_trip() {
        let (rt, telemetry) = mock_runtime(
            QnnConfig::htp().with_htp(|h| h.performance_mode = HtpPerformanceMode::Disabled),
            false,
            false,
            false,
        );
        let shared = QnnSharedContext::new(rt).unwrap();
        let g = build_linear_graph(1, 2, 2, &[1.0, 0.0, 0.0, 1.0], &[0.0, 0.0]);
        let parts = partition_graph(&shared, &g, None, false).unwrap();
        let _k = compile_partition(&shared, &g, None, &parts[0], "ctx_g".into()).unwrap();

        let mut ep = QnnExecutionProvider::with_shared_context(shared, None);
        assert_eq!(ep.name(), "qnn_htp_ep");
        assert!(ep.context_source_keys().contains(&"QnnHtp".to_string()));
        let saved = ep.save_context().unwrap();
        assert!(!saved.data.is_empty());
        assert!(saved.device_fingerprint.contains("QnnHtp"));

        ep.load_context(&saved).unwrap();
        let reloaded = ep.shared_context().unwrap();
        assert!(reloaded.retrieve_graph("ctx_g").is_ok());

        for field in ["hardware_architecture", "ep_sdk_version"] {
            let mut incompatible = saved.clone();
            if field == "hardware_architecture" {
                incompatible.device_fingerprint.push_str("-different-build");
            } else {
                incompatible.ep_version.push_str("-different-api");
            }
            let err = ep.load_context(&incompatible).unwrap_err().to_string();
            assert!(err.contains(field) && err.contains("recompile"), "{err}");
            assert_eq!(telemetry.lock().unwrap().contexts_from_binary, 1);
            assert!(Arc::ptr_eq(&ep.shared_context().unwrap(), &reloaded));
        }

        // An external QAIRT release is not a core/backend API pair.
        let external = QnnExecutionProvider::with_shared_context(Arc::clone(&reloaded), None);
        let mut vendor = saved.clone();
        vendor.device_fingerprint.clear();
        vendor.ep_version = "2.53.0".into();
        external.load_context(&vendor).unwrap();
        assert!(
            external
                .shared_context()
                .unwrap()
                .retrieve_graph("ctx_g")
                .is_ok()
        );
        assert!(Arc::ptr_eq(&ep.shared_context().unwrap(), &reloaded));

        let group = nxrt_ep_api::SharedWeightGroup::new("restored-qnn");
        ep.attach_shared_weight_group(&group).unwrap();
        let sibling = QnnExecutionProvider::new(QnnConfig::htp());
        sibling.attach_shared_weight_group(&group).unwrap();
        assert!(Arc::ptr_eq(&sibling.shared_context().unwrap(), &reloaded));

        let err = ep.load_context(&saved).unwrap_err().to_string();
        assert!(err.contains("restore the context before joining"), "{err}");
        assert_eq!(telemetry.lock().unwrap().contexts_from_binary, 2);
        ep.shutdown().unwrap();
        assert!(Arc::ptr_eq(&ep.shared_context().unwrap(), &reloaded));
    }

    #[test]
    fn provider_membership_is_idempotent_and_cannot_bridge_same_named_groups() {
        let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let ep = QnnExecutionProvider::with_shared_context(Arc::clone(&ctx), Some("model"));
        let group = nxrt_ep_api::SharedWeightGroup::new("family");
        let other = nxrt_ep_api::SharedWeightGroup::new("family");
        ep.attach_shared_weight_group(&group).unwrap();
        ep.attach_shared_weight_group(&group.clone()).unwrap();
        assert_eq!(group.active_session_count(), 1);
        let err = ep
            .attach_shared_weight_group(&other)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("different sharing group") && err.contains("fresh QNN provider"),
            "{err}"
        );
        assert_eq!(other.active_session_count(), 0);
        assert_eq!(other.stats().ep_shared_contexts, 0);
        assert!(Arc::ptr_eq(&ep.shared_context().unwrap(), &ctx));
        assert_eq!(group.stats().ep_shared_contexts, 1);
        drop(ep);
        assert_eq!(group.active_session_count(), 0);
        assert_eq!(group.stats().ep_shared_contexts, 0);
    }

    #[test]
    fn shared_weight_group_rejects_a_different_qnn_context() {
        let (rt, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        let canonical = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        let other = QnnSharedContext::new(rt).unwrap();
        let first = QnnExecutionProvider::with_shared_context(canonical, Some("ar64"));
        let conflicting =
            QnnExecutionProvider::with_shared_context(Arc::clone(&other), Some("ar1"));
        let group = nxrt_ep_api::SharedWeightGroup::new("qnn-conflict");

        first.attach_shared_weight_group(&group).unwrap();
        let err = conflicting
            .attach_shared_weight_group(&group)
            .unwrap_err()
            .to_string();
        assert!(err.contains("qnn-conflict"), "{err}");
        assert!(err.contains("already owns a different context"), "{err}");
        assert!(Arc::ptr_eq(&conflicting.shared_context().unwrap(), &other));
        assert_eq!(group.active_session_count(), 1);
        assert_eq!(
            group.ep_context_profiles(&first.shared_weight_namespace(), "qnn_shared_context"),
            ["ar64"]
        );
        drop(first);
        assert_eq!(group.stats().ep_shared_contexts, 0);
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession with CPU thread pool")]
    fn session_builder_runs_qnn_execution_provider_end_to_end() {
        // Verify full `nxrt_session::SessionBuilder` integration using two
        // sessions sharing ONE `QnnSharedContext`!
        let (rt, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(rt).unwrap();

        let w = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![10.0f32, 20.0];

        let g_prefill = build_linear_graph(2, 2, 2, &w, &b);
        let g_decode = build_linear_graph(1, 2, 2, &w, &b);

        let ep_prefill = Arc::new(QnnExecutionProvider::with_shared_context(
            Arc::clone(&shared),
            Some("prefill"),
        ));
        let ep_decode = Arc::new(QnnExecutionProvider::new(
            QnnConfig::htp().with_graph_name_prefix("decode"),
        ));
        let group = nxrt_ep_api::SharedWeightGroup::new("qnn-profiles");

        let weights = Arc::new(nxrt_loader::WeightStore::default());
        let mut sess_prefill = nxrt_session::SessionBuilder::new()
            .execution_provider(ep_prefill)
            .weight_sharing_group(&group)
            .model_graph(g_prefill, Arc::clone(&weights))
            .build()
            .unwrap();
        let mut sess_decode = nxrt_session::SessionBuilder::new()
            .execution_provider(ep_decode)
            .weight_sharing_group(&group)
            .model_graph(g_decode, weights)
            .build()
            .unwrap();

        assert_eq!(telemetry.lock().unwrap().context_created, 1);
        assert_eq!(group.stats().ep_shared_contexts, 1);
        assert_eq!(shared.stats().unique_weights, 2);
        assert_eq!(shared.stats().deduplicated_weight_hits, 2);

        let inp_decode = nxrt_session::Tensor::from_f32(&[1, 1, 2], &[2.0, 3.0]).unwrap();
        let out_decode = sess_decode.run(&[("x", &inp_decode)]).unwrap();
        let vals = out_decode[0].to_vec_f32();
        // [2, 3] * [[1, 2], [3, 4]] + [10, 20] = [2+9+10, 4+12+20] = [21, 36].
        assert_eq!(vals, vec![21.0, 36.0]);

        let inp_prefill =
            nxrt_session::Tensor::from_f32(&[1, 2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
        let out_prefill = sess_prefill.run(&[("x", &inp_prefill)]).unwrap();
        assert_eq!(out_prefill[0].to_vec_f32(), vec![11.0, 22.0, 13.0, 24.0]);
        drop((out_prefill, sess_prefill));
        assert_eq!(group.stats().ep_shared_contexts, 1);
        drop((out_decode, sess_decode));
        assert_eq!(group.stats().ep_shared_contexts, 0);
    }

    #[test]
    fn standard_onnx_llm_op_suite_lowers_and_validates() {
        let mut g = Graph::new();
        g.ensure_opset_import("", 23);

        let ids = add_val(&mut g, "ids", DataType::Int32, &[1, 2]);
        let table = add_f32_initializer(&mut g, "emb", &[4, 8], &[0.5f32; 32]);
        let h0 = add_val(&mut g, "h0", DataType::Float32, &[1, 2, 8]);
        let mut gather = Node::new(NodeId(0), "Gather", vec![Some(table), Some(ids)], vec![h0]);
        gather.attributes.insert("axis".into(), Attribute::Int(0));
        g.insert_node(gather);

        let gamma = add_f32_initializer(&mut g, "gamma", &[8], &[1.0f32; 8]);
        let h1 = add_val(&mut g, "h1", DataType::Float32, &[1, 2, 8]);
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(h0), Some(gamma)],
            vec![h1],
        );
        rms.attributes.insert("axis".into(), Attribute::Int(-1));
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(1e-6));
        g.insert_node(rms);

        let h2 = add_val(&mut g, "h2", DataType::Float32, &[1, 2, 8]);
        add_op(&mut g, "Silu", vec![Some(h1)], vec![Some(h2)]);

        let h3 = add_val(&mut g, "h3", DataType::Float32, &[1, 2, 8]);
        add_op(&mut g, "Gelu", vec![Some(h2)], vec![Some(h3)]);

        let h4 = add_val(&mut g, "h4", DataType::Float32, &[1, 2, 4, 2]);
        let shape_c = add_val(&mut g, "sh", DataType::Int64, &[4]);
        let sh_bytes: Vec<u8> = [1i64, 2, 4, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        set_inline_init(&mut g, shape_c, DataType::Int64, vec![4], sh_bytes);
        add_op(
            &mut g,
            "Reshape",
            vec![Some(h3), Some(shape_c)],
            vec![Some(h4)],
        );

        let h5 = add_val(&mut g, "h5", DataType::Float32, &[1, 4, 2, 2]);
        let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(h4)], vec![h5]);
        tr.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
        g.insert_node(tr);

        let s0 = add_val(&mut g, "s0", DataType::Float32, &[1, 2, 2, 2]);
        let s1 = add_val(&mut g, "s1", DataType::Float32, &[1, 2, 2, 2]);
        let mut split = Node::new(NodeId(0), "Split", vec![Some(h5)], vec![s0, s1]);
        split.attributes.insert("axis".into(), Attribute::Int(1));
        g.insert_node(split);

        let cat = add_val(&mut g, "cat", DataType::Float32, &[1, 4, 2, 2]);
        let mut concat = Node::new(NodeId(0), "Concat", vec![Some(s0), Some(s1)], vec![cat]);
        concat.attributes.insert("axis".into(), Attribute::Int(1));
        g.insert_node(concat);

        let sl_starts = add_val(&mut g, "starts", DataType::Int64, &[1]);
        set_inline_init(
            &mut g,
            sl_starts,
            DataType::Int64,
            vec![1],
            0i64.to_le_bytes().to_vec(),
        );
        let sl_ends = add_val(&mut g, "ends", DataType::Int64, &[1]);
        set_inline_init(
            &mut g,
            sl_ends,
            DataType::Int64,
            vec![1],
            2i64.to_le_bytes().to_vec(),
        );
        let sl_axes = add_val(&mut g, "axes", DataType::Int64, &[1]);
        set_inline_init(
            &mut g,
            sl_axes,
            DataType::Int64,
            vec![1],
            1i64.to_le_bytes().to_vec(),
        );
        let sl_out = add_val(&mut g, "sl_out", DataType::Float32, &[1, 2, 2, 2]);
        add_op(
            &mut g,
            "Slice",
            vec![Some(cat), Some(sl_starts), Some(sl_ends), Some(sl_axes)],
            vec![Some(sl_out)],
        );

        let reps = add_val(&mut g, "reps", DataType::Int64, &[4]);
        let reps_b: Vec<u8> = [1i64, 2, 1, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        set_inline_init(&mut g, reps, DataType::Int64, vec![4], reps_b);
        let tiled = add_val(&mut g, "tiled", DataType::Float32, &[1, 4, 2, 2]);
        add_op(
            &mut g,
            "Tile",
            vec![Some(sl_out), Some(reps)],
            vec![Some(tiled)],
        );

        let probs = add_val(&mut g, "probs", DataType::Float32, &[1, 4, 2, 2]);
        let mut sm = Node::new(NodeId(0), "Softmax", vec![Some(tiled)], vec![probs]);
        sm.attributes.insert("axis".into(), Attribute::Int(-1));
        g.insert_node(sm);

        let cast_out = add_val(&mut g, "cast_out", DataType::Float16, &[1, 4, 2, 2]);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(probs)], vec![cast_out]);
        cast.attributes.insert("to".into(), Attribute::Int(10)); // FLOAT16
        g.insert_node(cast);

        g.set_inputs(vec![ids]);
        g.set_outputs(vec![cast_out]);

        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let ctx = QnnSharedContext::new(rt).unwrap();
        let parts = partition_graph(&ctx, &g, None, false).unwrap();
        assert_eq!(parts.len(), 1);
        let _k = compile_partition(&ctx, &g, None, &parts[0], "llm_suite".into()).unwrap();

        let ops = tel.lock().unwrap().ops_added.clone();
        for expected in [
            "Gather",
            "RmsNorm",
            "Sigmoid",
            "ElementWiseMultiply",
            "Gelu",
            "Reshape",
            "Transpose",
            "Split",
            "Concat",
            "StridedSlice",
            "Tile",
            "Softmax",
            "Cast",
        ] {
            assert!(
                ops.iter().any(|o| o == expected),
                "expected QNN op {expected} in {ops:?}"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "drives full InferenceSession with CPU thread pool")]
    fn hybrid_qnn_partitions_dispatch_through_their_actual_backend() {
        // HTP owns Add/Mul, rejects Relu, and neither QNN backend lowers Sign.
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);
        let a = add_val(&mut g, "a", DataType::Float32, &[1, 4]);
        let b = add_val(&mut g, "b", DataType::Float32, &[1, 4]);
        let c = add_val(&mut g, "c", DataType::Float32, &[1, 4]);
        let t1 = add_val(&mut g, "t1", DataType::Float32, &[1, 4]);
        let t2 = add_val(&mut g, "t2", DataType::Float32, &[1, 4]);
        let y = add_val(&mut g, "y", DataType::Float32, &[1, 4]);
        let signs = add_val(&mut g, "signs", DataType::Float32, &[1, 4]);
        add_op(&mut g, "Add", vec![Some(a), Some(b)], vec![Some(t1)]);
        add_op(&mut g, "Relu", vec![Some(t1)], vec![Some(t2)]);
        add_op(&mut g, "Mul", vec![Some(t2), Some(c)], vec![Some(y)]);
        add_op(&mut g, "Sign", vec![Some(t1)], vec![Some(signs)]);
        g.set_inputs(vec![a, b, c]);
        g.set_outputs(vec![y, signs]);

        let ta = nxrt_session::Tensor::from_f32(&[1, 4], &[-5.0, 1.0, -2.0, 3.0]).unwrap();
        let tb = nxrt_session::Tensor::from_f32(&[1, 4], &[1.0, 2.0, 1.0, 4.0]).unwrap();
        let tc = nxrt_session::Tensor::from_f32(&[1, 4], &[10.0, 10.0, 10.0, 10.0]).unwrap();

        for use_gpu in [false, true] {
            let (htp, htp_telemetry) = mock_runtime(QnnConfig::htp(), false, true, false);
            let htp = QnnSharedContext::new(htp).unwrap();
            let cpu: Arc<dyn ExecutionProvider> =
                Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
            let (fallback, gpu_telemetry): (Arc<dyn ExecutionProvider>, _) = if use_gpu {
                let (gpu, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
                let gpu = QnnExecutionProvider::with_shared_context(
                    QnnSharedContext::new(gpu).unwrap(),
                    None,
                )
                .with_host_fallback(cpu)
                .unwrap();
                (Arc::new(gpu), Some(telemetry))
            } else {
                (cpu, None)
            };
            let ep = QnnExecutionProvider::with_shared_context(htp, None)
                .with_host_fallback(fallback)
                .unwrap();
            let mut session = nxrt_session::SessionBuilder::new()
                .execution_provider(Arc::new(ep))
                .model_graph(g.clone(), Arc::new(nxrt_loader::WeightStore::default()))
                .build()
                .unwrap();

            let out = session.run(&[("a", &ta), ("b", &tb), ("c", &tc)]).unwrap();
            assert_eq!(out[0].to_vec_f32(), [0.0, 30.0, 0.0, 70.0]);
            assert_eq!(out[1].to_vec_f32(), [-1.0, 1.0, -1.0, 1.0]);
            assert_eq!(htp_telemetry.lock().unwrap().graphs_executed, 2);
            if let Some(telemetry) = gpu_telemetry {
                assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
                assert!(session.graph().nodes().values().any(|node| {
                    crate::compiled_qnn_backend(node) == Some(QnnBackendKind::Gpu)
                }));
            }
        }
    }

    #[test]
    fn opset29_qdq_attention_and_layer2_shared_weight_group_integration() {
        // 1. Verify EpHardwareProfile self-description for both HTP and GPU.
        let htp_ep = QnnExecutionProvider::new(QnnConfig::htp());
        let htp_prof = htp_ep.hardware_profile().expect("HTP hardware profile");
        assert_eq!(
            htp_prof.dynamic_shape_support,
            nxrt_cost_model::DynamicShapeSupport::FixedOnly
        );
        assert_eq!(htp_prof.max_tensor_rank, Some(4));
        assert!(htp_prof.supports_weight_sharing);
        assert_eq!(
            htp_prof.preferred_quantization[0],
            nxrt_cost_model::QuantizationFormat::Int4Block
        );

        let gpu_ep = QnnExecutionProvider::new(QnnConfig::gpu());
        let gpu_prof = gpu_ep.hardware_profile().expect("GPU hardware profile");
        assert_eq!(
            gpu_prof.preferred_quantization[0],
            nxrt_cost_model::QuantizationFormat::Float16
        );

        // 2. Verify ONNX opset 29 graph (`DequantizeLinear-28/29` block_size=32 + `RMSNormalization` + `Attention`).
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();

        let mut g29 = Graph::new();
        g29.ensure_opset_import("", 29);
        let x = add_val(&mut g29, "x", DataType::Float16, &[1, 2, 32]);
        let gamma = add_val(&mut g29, "gamma", DataType::Float16, &[32]);
        let gamma_bytes: Vec<u8> = [1.0f32; 32]
            .iter()
            .flat_map(|&v| crate::lowering::attention::f32_to_f16_le(v))
            .collect();
        set_inline_init(&mut g29, gamma, DataType::Float16, vec![32], gamma_bytes);
        let normed = add_val(&mut g29, "normed", DataType::Float16, &[1, 2, 32]);
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(gamma)],
            vec![normed],
        );
        rms.attributes.insert("axis".into(), Attribute::Int(-1));
        g29.insert_node(rms);

        let w = add_val(&mut g29, "w_i4", DataType::Int4, &[32, 16]);
        set_inline_init(
            &mut g29,
            w,
            DataType::Int4,
            vec![32, 16],
            vec![0x11u8; 32 * 16 / 2],
        );
        let s = add_val(&mut g29, "w_s", DataType::Float16, &[1, 16]);
        let s_bytes: Vec<u8> = [0.25f32; 16]
            .iter()
            .flat_map(|&v| crate::lowering::attention::f32_to_f16_le(v))
            .collect();
        set_inline_init(&mut g29, s, DataType::Float16, vec![1, 16], s_bytes);
        let w_fp = add_val(&mut g29, "w_fp", DataType::Float16, &[32, 16]);
        let mut dq = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(w), Some(s)],
            vec![w_fp],
        );
        dq.attributes.insert("axis".into(), Attribute::Int(0));
        dq.attributes
            .insert("block_size".into(), Attribute::Int(32));
        g29.insert_node(dq);

        let out = add_val(&mut g29, "out", DataType::Float16, &[1, 2, 16]);
        add_op(
            &mut g29,
            "MatMul",
            vec![Some(normed), Some(w_fp)],
            vec![Some(out)],
        );
        g29.set_inputs(vec![x]);
        g29.set_outputs(vec![out]);

        let parts = partition_graph(&shared, &g29, None, false).unwrap();
        let _k = compile_partition(&shared, &g29, None, &parts[0], "opset29_graph".into()).unwrap();
        let ops = tel.lock().unwrap().ops_added.clone();
        assert_eq!(ops, vec!["RmsNorm", "MatMul"]);

        // 3. Verify `attach_shared_weight_group` binds two providers to ONE `QnnSharedContext`.
        let group = nxrt_ep_api::SharedWeightGroup::new("qnn-layer2-group");
        let ep1 = Arc::new(QnnExecutionProvider::with_shared_context(
            Arc::clone(&shared),
            Some("ar64"),
        ));
        let ep2 = Arc::new(QnnExecutionProvider::new(
            QnnConfig::htp().with_graph_name_prefix("ar1"),
        ));
        ep1.attach_shared_weight_group(&group).unwrap();
        ep2.attach_shared_weight_group(&group).unwrap();
        assert!(Arc::ptr_eq(
            &ep1.shared_context().unwrap(),
            &ep2.shared_context().unwrap()
        ));
        assert_eq!(group.stats().ep_shared_contexts, 1);
    }

    #[test]
    fn dynamic_htp_power_switching_dlbc_and_zero_alloc_repeated_execute() {
        let cfg = QnnConfig::htp().with_htp(|h| {
            h.performance_mode = HtpPerformanceMode::Burst;
            h.share_resources = true;
            h.io_mem_estimation = true;
            h.enable_dlbc = true;
            h.enable_dlbc_weights = true;
            h.vtcm_size_mb = Some(8);
            h.num_hvx_threads = Some(4);
        });
        let (rt, tel) = mock_runtime(cfg, false, false, false);
        assert_eq!(rt.htp_performance_mode(), HtpPerformanceMode::Burst);
        assert!(rt.has_htp_perf_vote());
        assert_eq!(tel.lock().unwrap().last_rpc_polling_time, Some(9999));

        // Drop to PowerSaver between requests: RPC polling drops to 0 and SVS clocks apply.
        assert!(
            rt.set_htp_performance_mode(HtpPerformanceMode::PowerSaver)
                .unwrap()
        );
        assert_eq!(rt.htp_performance_mode(), HtpPerformanceMode::PowerSaver);
        assert_eq!(tel.lock().unwrap().last_rpc_polling_time, Some(0));
        assert_eq!(
            tel.lock().unwrap().last_dcvs_v3.unwrap().powerMode,
            QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE
        );

        // Live RPC timing tweak without recreating context.
        assert!(rt.set_htp_rpc_timing(50, 2000).unwrap());
        assert_eq!(tel.lock().unwrap().last_rpc_control_latency, Some(50));
        assert_eq!(tel.lock().unwrap().last_rpc_polling_time, Some(2000));

        // Release power vote completely while idle, then re-acquire Burst on next request.
        rt.release_htp_power_vote().unwrap();
        assert!(!rt.has_htp_perf_vote());
        assert_eq!(tel.lock().unwrap().perf_power_config_destroyed, 1);
        assert!(
            rt.set_htp_performance_mode(HtpPerformanceMode::Burst)
                .unwrap()
        );
        assert!(rt.has_htp_perf_vote());
        assert_eq!(tel.lock().unwrap().perf_power_config_created, 2);

        // Verify steady-state repeated execute_raw reuses PreparedRawIo cleanly & updates stats.
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        let w: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
        let b: Vec<f32> = vec![2.0, 3.0];
        let g = build_linear_graph(1, 2, 2, &w, &b);
        let parts = partition_graph(&shared, &g, None, false).unwrap();
        let k = compile_partition(&shared, &g, None, &parts[0], "zero_alloc_g".into()).unwrap();
        let bin = shared.serialize_binary().unwrap();
        let stats = shared.stats();
        assert!(stats.unique_weight_bytes >= 24);
        assert_eq!(stats.last_serialized_binary_bytes, Some(bin.len()));

        for step in 0..8u32 {
            let x = [step as f32, (step + 1) as f32];
            let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut y_bytes = [0u8; 8];
            k.execute_raw(&[&x_bytes], &mut [&mut y_bytes]).unwrap();
            let y0 = f32::from_le_bytes(y_bytes[0..4].try_into().unwrap());
            let y1 = f32::from_le_bytes(y_bytes[4..8].try_into().unwrap());
            assert!((y0 - (x[0] + 2.0)).abs() < 1e-5);
            assert!((y1 - (x[1] + 3.0)).abs() < 1e-5);
        }
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn vision_multimodal_conv2d_pool_norm_resize_attention_lowers() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        let mut g = Graph::new();
        g.ensure_opset_import("", 23);

        // Input image [1, 3, 8, 8] -> Conv2d(3->4, 3x3, pad=1) -> BatchNorm -> HardSwish
        // -> MaxPool(2x2) -> DepthWiseConv2d(4->4, 3x3, g=4, pad=1) -> Resize(8x8 linear)
        // -> Clip(0, 6) -> GlobalAveragePool -> Flatten -> LayerNorm
        let x = add_val(&mut g, "img", DataType::Float32, &[1, 3, 8, 8]);
        let w1 = add_val(&mut g, "w1", DataType::Float32, &[4, 3, 3, 3]);
        set_inline_init(
            &mut g,
            w1,
            DataType::Float32,
            vec![4, 3, 3, 3],
            f32_bytes(&vec![0.1; 4 * 3 * 3 * 3]),
        );
        let b1 = add_val(&mut g, "b1", DataType::Float32, &[4]);
        set_inline_init(&mut g, b1, DataType::Float32, vec![4], f32_bytes(&[0.0; 4]));
        let c1 = add_val(&mut g, "c1", DataType::Float32, &[1, 4, 8, 8]);
        let mut conv1 = Node::new(
            NodeId(0),
            "Conv",
            vec![Some(x), Some(w1), Some(b1)],
            vec![c1],
        );
        conv1
            .attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
        g.insert_node(conv1);

        let bn_s = add_val(&mut g, "bn_s", DataType::Float32, &[4]);
        let bn_b = add_val(&mut g, "bn_b", DataType::Float32, &[4]);
        let bn_m = add_val(&mut g, "bn_m", DataType::Float32, &[4]);
        let bn_v = add_val(&mut g, "bn_v", DataType::Float32, &[4]);
        set_inline_init(
            &mut g,
            bn_s,
            DataType::Float32,
            vec![4],
            f32_bytes(&[1.0; 4]),
        );
        set_inline_init(
            &mut g,
            bn_b,
            DataType::Float32,
            vec![4],
            f32_bytes(&[0.0; 4]),
        );
        set_inline_init(
            &mut g,
            bn_m,
            DataType::Float32,
            vec![4],
            f32_bytes(&[0.0; 4]),
        );
        set_inline_init(
            &mut g,
            bn_v,
            DataType::Float32,
            vec![4],
            f32_bytes(&[1.0; 4]),
        );
        let bn_out = add_val(&mut g, "bn_out", DataType::Float32, &[1, 4, 8, 8]);
        add_op(
            &mut g,
            "BatchNormalization",
            vec![Some(c1), Some(bn_s), Some(bn_b), Some(bn_m), Some(bn_v)],
            vec![Some(bn_out)],
        );

        let hswish = add_val(&mut g, "hswish", DataType::Float32, &[1, 4, 8, 8]);
        add_op(&mut g, "HardSwish", vec![Some(bn_out)], vec![Some(hswish)]);

        let pooled = add_val(&mut g, "pooled", DataType::Float32, &[1, 4, 4, 4]);
        let mut mp = Node::new(NodeId(0), "MaxPool", vec![Some(hswish)], vec![pooled]);
        mp.attributes
            .insert("kernel_shape".into(), Attribute::Ints(vec![2, 2]));
        mp.attributes
            .insert("strides".into(), Attribute::Ints(vec![2, 2]));
        g.insert_node(mp);

        let wdw = add_val(&mut g, "wdw", DataType::Float32, &[4, 1, 3, 3]);
        set_inline_init(
            &mut g,
            wdw,
            DataType::Float32,
            vec![4, 1, 3, 3],
            f32_bytes(&[0.1; 4 * 3 * 3]),
        );
        let dw_out = add_val(&mut g, "dw_out", DataType::Float32, &[1, 4, 4, 4]);
        let mut dw = Node::new(
            NodeId(0),
            "Conv",
            vec![Some(pooled), Some(wdw)],
            vec![dw_out],
        );
        dw.attributes.insert("group".into(), Attribute::Int(4));
        dw.attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
        g.insert_node(dw);

        let resized = add_val(&mut g, "resized", DataType::Float32, &[1, 4, 8, 8]);
        let mut rsz = Node::new(NodeId(0), "Resize", vec![Some(dw_out)], vec![resized]);
        rsz.attributes
            .insert("mode".into(), Attribute::String("linear".into()));
        g.insert_node(rsz);

        let cmin = add_val(&mut g, "cmin", DataType::Float32, &[1]);
        let cmax = add_val(&mut g, "cmax", DataType::Float32, &[1]);
        set_inline_init(&mut g, cmin, DataType::Float32, vec![1], f32_bytes(&[0.0]));
        set_inline_init(&mut g, cmax, DataType::Float32, vec![1], f32_bytes(&[6.0]));
        let clipped = add_val(&mut g, "clipped", DataType::Float32, &[1, 4, 8, 8]);
        add_op(
            &mut g,
            "Clip",
            vec![Some(resized), Some(cmin), Some(cmax)],
            vec![Some(clipped)],
        );

        let gap = add_val(&mut g, "gap", DataType::Float32, &[1, 4, 1, 1]);
        add_op(
            &mut g,
            "GlobalAveragePool",
            vec![Some(clipped)],
            vec![Some(gap)],
        );

        let flat = add_val(&mut g, "flat", DataType::Float32, &[1, 4]);
        add_op(&mut g, "Flatten", vec![Some(gap)], vec![Some(flat)]);

        let ln_s = add_val(&mut g, "ln_s", DataType::Float32, &[4]);
        set_inline_init(
            &mut g,
            ln_s,
            DataType::Float32,
            vec![4],
            f32_bytes(&[1.0; 4]),
        );
        let out = add_val(&mut g, "out", DataType::Float32, &[1, 4]);
        add_op(
            &mut g,
            "LayerNormalization",
            vec![Some(flat), Some(ln_s)],
            vec![Some(out)],
        );

        g.set_inputs(vec![x]);
        g.set_outputs(vec![out]);

        let parts = partition_graph(&shared, &g, None, false).unwrap();
        assert_eq!(
            parts.len(),
            1,
            "entire vision pipeline must form one QNN partition"
        );
        let _k = compile_partition(&shared, &g, None, &parts[0], "vision_pipe".into()).unwrap();
        let ops = tel.lock().unwrap().ops_added.clone();
        for expected in [
            "Conv2d",
            "Batchnorm",
            "HardSwish",
            "PoolMax2d",
            "DepthWiseConv2d",
            "Resize",
            "ReluMinMax",
            "ReduceMean",
            "Reshape",
            "LayerNorm",
        ] {
            assert!(
                ops.iter().any(|o| o == expected),
                "missing {expected} in {ops:?}"
            );
        }
    }

    #[test]
    fn audio_and_general_ops_conv1d_inorm_pad_reduce_compare_lower() {
        let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
        let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
        let mut g = Graph::new();
        g.ensure_opset_import("", 23);

        // Audio front-end: [1, 4, 16] -> Pad -> Conv1d -> InstanceNorm -> LeakyRelu -> Elu
        // -> HardSigmoid -> ConvTranspose(1d) -> ReduceMax -> ArgMax
        let x = add_val(&mut g, "mel", DataType::Float32, &[1, 4, 16]);
        let pads = add_val(&mut g, "pads", DataType::Int64, &[6]);
        set_inline_init(
            &mut g,
            pads,
            DataType::Int64,
            vec![6],
            [0i64, 0, 1, 0, 0, 1]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        );
        let padded = add_val(&mut g, "padded", DataType::Float32, &[1, 4, 18]);
        add_op(&mut g, "Pad", vec![Some(x), Some(pads)], vec![Some(padded)]);

        let w1d = add_val(&mut g, "w1d", DataType::Float32, &[8, 4, 3]);
        set_inline_init(
            &mut g,
            w1d,
            DataType::Float32,
            vec![8, 4, 3],
            f32_bytes(&vec![0.05; 8 * 4 * 3]),
        );
        let c1d = add_val(&mut g, "c1d", DataType::Float32, &[1, 8, 16]);
        add_op(
            &mut g,
            "Conv",
            vec![Some(padded), Some(w1d)],
            vec![Some(c1d)],
        );

        let ins = add_val(&mut g, "ins", DataType::Float32, &[8]);
        let inb = add_val(&mut g, "inb", DataType::Float32, &[8]);
        set_inline_init(
            &mut g,
            ins,
            DataType::Float32,
            vec![8],
            f32_bytes(&[1.0; 8]),
        );
        set_inline_init(
            &mut g,
            inb,
            DataType::Float32,
            vec![8],
            f32_bytes(&[0.0; 8]),
        );
        let inorm = add_val(&mut g, "inorm", DataType::Float32, &[1, 8, 16]);
        add_op(
            &mut g,
            "InstanceNormalization",
            vec![Some(c1d), Some(ins), Some(inb)],
            vec![Some(inorm)],
        );

        let lr = add_val(&mut g, "lr", DataType::Float32, &[1, 8, 16]);
        add_op(&mut g, "LeakyRelu", vec![Some(inorm)], vec![Some(lr)]);

        let elu = add_val(&mut g, "elu", DataType::Float32, &[1, 8, 16]);
        add_op(&mut g, "Elu", vec![Some(lr)], vec![Some(elu)]);

        let hs = add_val(&mut g, "hs", DataType::Float32, &[1, 8, 16]);
        add_op(&mut g, "HardSigmoid", vec![Some(elu)], vec![Some(hs)]);

        let wt = add_val(&mut g, "wt", DataType::Float32, &[8, 4, 3]);
        set_inline_init(
            &mut g,
            wt,
            DataType::Float32,
            vec![8, 4, 3],
            f32_bytes(&vec![0.05; 8 * 4 * 3]),
        );
        let tc = add_val(&mut g, "tc", DataType::Float32, &[1, 4, 18]);
        add_op(
            &mut g,
            "ConvTranspose",
            vec![Some(hs), Some(wt)],
            vec![Some(tc)],
        );

        let fl = add_val(&mut g, "fl", DataType::Float32, &[1, 4, 18]);
        add_op(&mut g, "Floor", vec![Some(tc)], vec![Some(fl)]);

        let mx = add_val(&mut g, "mx", DataType::Float32, &[1, 4, 18]);
        add_op(&mut g, "Max", vec![Some(tc), Some(fl)], vec![Some(mx)]);

        let rmax = add_val(&mut g, "rmax", DataType::Float32, &[1, 4, 1]);
        let mut rm = Node::new(NodeId(0), "ReduceMax", vec![Some(mx)], vec![rmax]);
        rm.attributes
            .insert("axes".into(), Attribute::Ints(vec![-1]));
        g.insert_node(rm);

        let argm = add_val(&mut g, "argm", DataType::Int64, &[1, 1, 1]);
        let mut am = Node::new(NodeId(0), "ArgMax", vec![Some(rmax)], vec![argm]);
        am.attributes.insert("axis".into(), Attribute::Int(1));
        g.insert_node(am);

        g.set_inputs(vec![x]);
        g.set_outputs(vec![argm]);

        let parts = partition_graph(&shared, &g, None, false).unwrap();
        assert_eq!(
            parts.len(),
            1,
            "entire audio/general pipeline must form one QNN partition"
        );
        let _k = compile_partition(&shared, &g, None, &parts[0], "audio_pipe".into()).unwrap();
        let ops = tel.lock().unwrap().ops_added.clone();
        for expected in [
            "Pad",
            "Conv2d",
            "InstanceNorm",
            "Prelu",
            "Elu",
            "TransposeConv1d",
            "ElementWiseFloor",
            "ElementWiseMaximum",
            "ReduceMax",
            "Argmax",
        ] {
            assert!(
                ops.iter().any(|o| o == expected),
                "missing {expected} in {ops:?}"
            );
        }
    }
}
