use super::*;

pub(super) fn identity_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let a = ctx.resolve(&n.inputs[0])?;
    ctx.bind(&n.outputs[0], a);
    Ok(())
}

pub(super) fn integer_range_count(start: i64, limit: i64, delta: i64) -> Result<usize, MlxError> {
    if delta == 0 {
        return Err("MLX Range: delta must be nonzero".to_string());
    }
    let distance = i128::from(limit) - i128::from(start);
    let delta = i128::from(delta);
    let count = if distance == 0 || distance.signum() != delta.signum() {
        0
    } else {
        (distance.abs() - 1) / delta.abs() + 1
    };
    if count > i128::from(i32::MAX) {
        return Err("MLX Range: output length exceeds native int32 geometry".to_string());
    }
    Ok(count as usize)
}

pub(super) fn range_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    if ctx.native_attention_decode()
        && ctx.rope_dynamic()
        && n.inputs.iter().any(|input| !input.constant)
    {
        // Decode forms Range(start, start + 1, 1). Its one value is the dynamic start itself.
        let start = ctx.resolve(&n.inputs[0])?;
        let start = ctx.reshape(start, &[1])?;
        ctx.bind(&n.outputs[0], start);
        return Ok(());
    }
    if n.outputs[0].otype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 {
        let mut bounds = [0i64; 3];
        for (i, value) in bounds.iter_mut().enumerate() {
            if !ctx.tensor_shape(&n.inputs[i])?.is_empty() {
                return Err("MLX Range: inputs must be scalars".to_string());
            }
            let values = ctx.read_ints_eval(&n.inputs[i])?;
            if values.len() != 1 {
                return Err("MLX Range: expected one integer per scalar".to_string());
            }
            *value = values[0];
        }
        let [start, limit, delta] = bounds;
        let count = integer_range_count(start, limit, delta)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|error| format!("MLX Range: cannot allocate integer output: {error}"))?;
        for i in 0..count {
            let value = i128::from(start) + (i as i128) * i128::from(delta);
            values
                .push(i64::try_from(value).map_err(|_| "MLX Range: integer output exceeds int64")?);
        }
        ctx.bind_host_i64(&n.outputs[0], values, &[count as i32]);
        return Ok(());
    }
    let start = read_range_scalar(ctx, n, 0)?;
    let limit = read_range_scalar(ctx, n, 1)?;
    let delta = read_range_scalar(ctx, n, 2)?;
    let dt = mlx_dtype_from_onnx(n.outputs[0].otype);
    let double_stash = (dt == mlx::mlx_dtype__MLX_FLOAT16 || dt == mlx::mlx_dtype__MLX_BFLOAT16)
        && n.ints.get("stash_type").copied().unwrap_or(1) == 11;
    if double_stash {
        let count = ((limit - start) / delta).ceil().max(0.0) as usize;
        let values: Vec<u16> = (0..count)
            .map(|i| {
                let value = start + i as f64 * delta;
                if dt == mlx::mlx_dtype__MLX_FLOAT16 {
                    f16::from_f64(value).to_bits()
                } else {
                    bf16::from_f64(value).to_bits()
                }
            })
            .collect();
        let array = Array::from_data(
            values.as_ptr() as *const std::os::raw::c_void,
            &[count as i32],
            dt,
        );
        array.eval();
        let out = ctx.keep(array);
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    let compute_dt = if dt == mlx::mlx_dtype__MLX_FLOAT16 || dt == mlx::mlx_dtype__MLX_BFLOAT16 {
        mlx::mlx_dtype__MLX_FLOAT32
    } else {
        dt
    };
    let r =
        ctx.emit(|res, s| unsafe { mlx::mlx_arange(res, start, limit, delta, compute_dt, s) })?;
    let r = if compute_dt == dt {
        r
    } else {
        ctx.astype(r, dt)?
    };
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn read_range_scalar(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    i: usize,
) -> Result<f64, MlxError> {
    if n.inputs[i].source == Src::Intermediate {
        return ctx
            .read_ints_eval(&n.inputs[i])?
            .first()
            .map(|&value| value as f64)
            .ok_or_else(|| "Range expected a scalar input".to_string());
    }
    let h = ctx.raw_host(&n.inputs[i])?;
    if h.count != 1 || h.data.is_null() {
        return Err("Range expected a scalar initializer".to_string());
    }
    match h.dtype {
        t if t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 => {
            Ok(unsafe { *(h.data as *const i16) } as f64)
        }
        t if t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 => {
            Ok(unsafe { *(h.data as *const i32) } as f64)
        }
        t if t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => {
            Ok(unsafe { *(h.data as *const i64) } as f64)
        }
        t if t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
            Ok(unsafe { *(h.data as *const f32) } as f64)
        }
        t if t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
            Ok(f16::from_bits(unsafe { *(h.data as *const u16) }).to_f64())
        }
        t if t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
            Ok(bf16::from_bits(unsafe { *(h.data as *const u16) }).to_f64())
        }
        _ => Err("Range initializer dtype is not supported".to_string()),
    }
}

pub(super) fn shape_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let input_shape = ctx.tensor_shape(&n.inputs[0])?;
    let rank = input_shape.len() as i64;
    let start_attr = int_attr(n, "start", 0);
    let end_attr = int_attr(n, "end", rank);
    let (start, end) = shape_interval(rank, start_attr, end_attr);
    let result: Vec<i64> = (start..end).map(|i| input_shape[i as usize]).collect();
    let length = i32::try_from(result.len())
        .map_err(|_| "MLX Shape: output length exceeds native i32 shape range".to_string())?;
    ctx.bind_host_i64(&n.outputs[0], result, &[length]);
    Ok(())
}

pub(super) fn size_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let shape = ctx.tensor_shape(&n.inputs[0])?;
    if shape.iter().any(|&dim| dim < 0) {
        return Err("MLX Size: runtime tensor has a negative dimension".to_string());
    }
    let size = if shape.contains(&0) {
        0
    } else {
        shape.iter().try_fold(1i64, |size, &dim| {
            size.checked_mul(dim)
                .ok_or_else(|| "MLX Size: element count exceeds int64".to_string())
        })?
    };
    ctx.bind_host_i64(&n.outputs[0], vec![size], &[]);
    Ok(())
}

pub(super) fn shape_interval(rank: i64, start: i64, end: i64) -> (i64, i64) {
    let mut s = if start < 0 { start + rank } else { start };
    let mut e = if end < 0 { end + rank } else { end };
    s = clamp_i64(s, 0, rank);
    e = clamp_i64(e, 0, rank);
    if e < s {
        e = s;
    }
    (s, e)
}

pub(super) fn constant_of_shape_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let shape_i64 = read_ints(ctx, n, 0)?;
    let s: Vec<i32> = shape_i64
        .iter()
        .map(|&dimension| {
            if !(0..=i32::MAX as i64).contains(&dimension) {
                return Err(format!(
                    "ConstantOfShape: dimension {dimension} must be in [0, i32::MAX]"
                ));
            }
            dim_i32(dimension)
        })
        .collect::<Result<_, _>>()?;
    let out_type = n.outputs[0].otype;
    let mlx_type = crate::engine::mlx_dtype_from_onnx(out_type);

    // ONNX: `value` is a one-element tensor supplying the fill value and the output dtype; absent,
    // the output is fp32 zeros. Read the attribute when present so the explicit-value form is not
    // stranded on CPU (each such node is a partition boundary).
    let fill = n
        .tensors
        .get("value")
        .map(|t| {
            t.single_element_bytes()
                .map(|b| (b.to_vec(), t.dtype))
                .ok_or_else(|| {
                    "ConstantOfShape: value must contain exactly one element".to_string()
                })
        })
        .transpose()?;
    let r = match fill {
        Some((bytes, value_dtype)) => {
            // ONNX takes the output dtype from `value`, so build the scalar in that dtype and let
            // mlx_full carry it, with no widening round-trip. Note the scalar must be built in its
            // own dtype rather than staged through float64 as a common transport: an fp64 array is
            // only evaluable on an MLX CPU stream, and a plan gets that stream only when
            // GetCapability coloured it fp64, so routing an fp32 fill through float64 would abort
            // the GPU-stream plan it lands in.
            let scalar =
                ctx.scalar_from_bytes(&bytes, crate::engine::mlx_dtype_from_onnx(value_dtype));
            ctx.emit(|res, st| unsafe {
                mlx::mlx_full(res, s.as_ptr(), s.len(), scalar, mlx_type, st)
            })?
        }
        None => ctx.zeros(&s, mlx_type)?,
    };
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn where_handler(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let cond = ctx.resolve(&n.inputs[0])?;
    let x = ctx.resolve(&n.inputs[1])?;
    let y = ctx.resolve(&n.inputs[2])?;
    let r = where_op(ctx, cond, x, y)?;
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn resize_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let mut data = ctx.resolve(&n.inputs[0])?;
    let input_shape = ctx.shape_of(data);
    let rank = input_shape.len();
    let output_dtype = mlx_dtype_from_onnx(n.outputs[0].otype);
    let mode = n
        .strings
        .get("mode")
        .map(String::as_str)
        .unwrap_or("nearest");
    let coordinate_mode = {
        n.strings
            .get("coordinate_transformation_mode")
            .map(String::as_str)
            .unwrap_or("half_pixel")
    };
    let nearest_mode = {
        n.strings
            .get("nearest_mode")
            .map(String::as_str)
            .unwrap_or("round_prefer_floor")
    };

    let (output_lengths, scales): (Vec<i32>, Vec<f64>) = if present(n, 3) {
        let sizes = read_ints(ctx, n, 3)?;
        (
            sizes.iter().map(|&size| size as i32).collect(),
            sizes
                .iter()
                .enumerate()
                .map(|(i, &size)| size as f64 / input_shape[i] as f64)
                .collect(),
        )
    } else {
        let scales_input = { 2 };
        let scales_host = ctx.raw_host(&n.inputs[scales_input])?;
        if scales_host.data.is_null() || scales_host.count != rank {
            return Err(format!(
                "MLX {} requires constant float32 scales",
                n.op_type
            ));
        }
        let scales = unsafe {
            std::slice::from_raw_parts(scales_host.data as *const f32, scales_host.count)
        };
        (
            scales
                .iter()
                .enumerate()
                .map(|(i, &scale)| (scale as f64 * input_shape[i] as f64).floor() as i32)
                .collect(),
            scales.iter().map(|&scale| scale as f64).collect(),
        )
    };

    let restore_dtype = ctx.dtype_of(data);
    let use_f32 = mode == "linear" || restore_dtype == mlx::mlx_dtype__MLX_BFLOAT16;
    if use_f32 {
        data = ctx.astype(data, mlx::mlx_dtype__MLX_FLOAT32)?;
    }
    for axis in 0..rank {
        let input_len = input_shape[axis] as i64;
        let output_len = output_lengths[axis] as i64;
        // Equal rounded extents alone do not make fractional-scale coordinates an identity.
        if input_len == output_len
            && (scales[axis] == 1.0 || coordinate_mode == "align_corners" || input_len <= 1)
        {
            continue;
        }
        if mode == "nearest" {
            let indices: Vec<i32> = (0..output_len)
                .map(|i| {
                    resize_nearest_index(
                        nearest_mode,
                        resize_src_coord(coordinate_mode, i, scales[axis], input_len, output_len),
                        input_len,
                    )
                })
                .collect();
            let index = ctx.keep(Array::from_data(
                indices.as_ptr() as *const std::os::raw::c_void,
                &[output_len as i32],
                mlx::mlx_dtype__MLX_INT32,
            ));
            data =
                ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, data, index, axis as i32, s) })?;
            continue;
        }

        let mut lower = Vec::with_capacity(output_len as usize);
        let mut upper = Vec::with_capacity(output_len as usize);
        let mut lower_weight = Vec::with_capacity(output_len as usize);
        let mut upper_weight = Vec::with_capacity(output_len as usize);
        for i in 0..output_len {
            let source = resize_src_coord(coordinate_mode, i, scales[axis], input_len, output_len);
            let floor = source.floor();
            lower.push(clamp_i64(floor as i64, 0, input_len - 1) as i32);
            upper.push(clamp_i64(floor as i64 + 1, 0, input_len - 1) as i32);
            upper_weight.push((source - floor) as f32);
            lower_weight.push((1.0 - (source - floor)) as f32);
        }
        let lower_index = ctx.keep(Array::from_data(
            lower.as_ptr() as *const std::os::raw::c_void,
            &[output_len as i32],
            mlx::mlx_dtype__MLX_INT32,
        ));
        let upper_index = ctx.keep(Array::from_data(
            upper.as_ptr() as *const std::os::raw::c_void,
            &[output_len as i32],
            mlx::mlx_dtype__MLX_INT32,
        ));
        let mut weight_shape = vec![1i32; rank];
        weight_shape[axis] = output_len as i32;
        let lw = ctx.keep(Array::from_data(
            lower_weight.as_ptr() as *const std::os::raw::c_void,
            &weight_shape,
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let uw = ctx.keep(Array::from_data(
            upper_weight.as_ptr() as *const std::os::raw::c_void,
            &weight_shape,
            mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let lo = ctx
            .emit(|res, s| unsafe { mlx::mlx_take_axis(res, data, lower_index, axis as i32, s) })?;
        let hi = ctx
            .emit(|res, s| unsafe { mlx::mlx_take_axis(res, data, upper_index, axis as i32, s) })?;
        let lo = ctx.mul(lo, lw)?;
        let hi = ctx.mul(hi, uw)?;
        data = ctx.add(lo, hi)?;
    }
    if use_f32 {
        data = ctx.astype(data, output_dtype)?;
    }
    let data = ctx.contiguous(data)?;
    ctx.bind(&n.outputs[0], data);
    Ok(())
}
