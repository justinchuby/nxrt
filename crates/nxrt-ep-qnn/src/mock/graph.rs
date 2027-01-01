use super::*;

pub(super) unsafe fn parse_raw_tensor(t: &Qnn_Tensor_t, assigned_id: u32) -> MockTensorRecord {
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

pub(super) unsafe extern "C" fn mock_tensor_create_context_tensor(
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

pub(super) unsafe extern "C" fn mock_tensor_create_graph_tensor(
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

pub(super) unsafe extern "C" fn mock_graph_create(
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

pub(super) unsafe extern "C" fn mock_graph_add_node(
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

pub(super) unsafe extern "C" fn mock_graph_finalize(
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

pub(super) unsafe extern "C" fn mock_graph_retrieve(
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
