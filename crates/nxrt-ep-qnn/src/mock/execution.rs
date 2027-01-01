use super::*;

pub(super) fn read_f32_buf(
    bytes: &[u8],
    dt: Qnn_DataType_t,
    rec: Option<&MockTensorRecord>,
) -> Vec<f32> {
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

pub(super) fn write_f32_buf(
    vals: &[f32],
    dt: Qnn_DataType_t,
    rec: Option<&MockTensorRecord>,
) -> Vec<u8> {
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

pub(super) unsafe extern "C" fn mock_graph_execute(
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
