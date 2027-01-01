use super::*;

pub(super) fn check_i64_scatter_axis_updates(updates: i64) -> Result<(), MlxError> {
    if updates > MAX_I64_SCATTER_AXIS_UPDATES {
        return Err(format!(
            "ScatterElements add INT64 update-axis extent {updates} exceeds the exact digit-sum limit {MAX_I64_SCATTER_AXIS_UPDATES}; split this scatter along its update axis or select another execution provider"
        ));
    }
    Ok(())
}

pub(super) fn scatter_i64_digits(
    ctx: &mut TranslationContext,
    value: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let bits = ctx.emit(|out, stream| unsafe {
        mlx::mlx_view(out, value, mlx::mlx_dtype__MLX_UINT64, stream)
    })?;
    let bits = ctx.expand_dims(bits, -1)?;
    let shifts = ctx.keep(Array::from_data(
        [0u64, 16, 32, 48].as_ptr().cast(),
        &[4],
        mlx::mlx_dtype__MLX_UINT64,
    ));
    let digits = ctx.binary(mlx::mlx_right_shift, bits, shifts)?;
    let mask = ctx.scalar_i64(65535);
    let mask = ctx.astype(mask, mlx::mlx_dtype__MLX_UINT64)?;
    let digits = ctx.binary(mlx::mlx_bitwise_and, digits, mask)?;
    ctx.astype(digits, mlx::mlx_dtype__MLX_UINT32)
}

pub(super) fn scatter_i64_add(
    ctx: &mut TranslationContext,
    data: mlx::mlx_array,
    indices: mlx::mlx_array,
    updates: mlx::mlx_array,
    axis: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let mut index_shape = ctx.shape_of(indices);
    check_i64_scatter_axis_updates(i64::from(index_shape[axis as usize]))?;
    let data = scatter_i64_digits(ctx, data)?;
    let updates = scatter_i64_digits(ctx, updates)?;
    let indices = ctx.expand_dims(indices, -1)?;
    index_shape.push(4);
    let indices = ctx.emit(|out, stream| unsafe {
        mlx::mlx_broadcast_to(
            out,
            indices,
            index_shape.as_ptr(),
            index_shape.len(),
            stream,
        )
    })?;
    // axis was normalized against the original rank, before adding digits.
    let sums = ctx.emit(|out, stream| unsafe {
        mlx::mlx_scatter_add_axis(out, data, indices, updates, axis, stream)
    })?;
    let mask = ctx.scalar_i64(65535);
    let mask = ctx.astype(mask, mlx::mlx_dtype__MLX_UINT32)?;
    let shift = ctx.scalar_i64(16);
    let shift = ctx.astype(shift, mlx::mlx_dtype__MLX_UINT32)?;
    let zero = ctx.scalar_i64(0);
    let mut carry = ctx.astype(zero, mlx::mlx_dtype__MLX_UINT32)?;
    let mut bits = ctx.astype(zero, mlx::mlx_dtype__MLX_UINT64)?;
    for digit in 0..4 {
        let digit_index = ctx.scalar_i32(digit);
        let part = ctx.emit(|out, stream| unsafe {
            mlx::mlx_take_axis(out, sums, digit_index, -1, stream)
        })?;
        let total = ctx.binary(mlx::mlx_add, part, carry)?;
        let value = ctx.binary(mlx::mlx_bitwise_and, total, mask)?;
        carry = ctx.binary(mlx::mlx_right_shift, total, shift)?;
        let value = ctx.astype(value, mlx::mlx_dtype__MLX_UINT64)?;
        let shift_bits = ctx.scalar_i64(i64::from(digit) * 16);
        let shift_bits = ctx.astype(shift_bits, mlx::mlx_dtype__MLX_UINT64)?;
        let value = ctx.binary(mlx::mlx_left_shift, value, shift_bits)?;
        bits = ctx.binary(mlx::mlx_bitwise_or, bits, value)?;
    }
    ctx.emit(|out, stream| unsafe { mlx::mlx_view(out, bits, mlx::mlx_dtype__MLX_INT64, stream) })
}

pub(super) fn scatter_elements_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let indices = ctx.resolve(&n.inputs[1])?;
    let updates = ctx.resolve(&n.inputs[2])?;
    let shape = ctx.shape_of(data);
    let index_shape = ctx.shape_of(indices);
    let update_shape = ctx.shape_of(updates);
    let reduction = n
        .strings
        .get("reduction")
        .map(String::as_str)
        .unwrap_or("none");
    if !matches!(reduction, "none" | "add" | "mean") {
        return Err(format!(
            "ScatterElements: reduction={reduction:?} is unsupported. Use none, add or mean"
        ));
    }
    let dtype = ctx.dtype_of(data);
    if ctx.dtype_of(updates) != dtype {
        return Err("ScatterElements: updates dtype must match data dtype; preserve the declared tensor types".into());
    }
    if !matches!(
        ctx.dtype_of(indices),
        mlx::mlx_dtype__MLX_INT32 | mlx::mlx_dtype__MLX_INT64
    ) {
        return Err(
            "ScatterElements: indices must be INT32 or INT64; supply full-width integer indices"
                .into(),
        );
    }
    let rank = shape.len() as i64;
    let axis = int_attr(n, "axis", 0);
    if rank == 0 || axis < -rank || axis >= rank {
        return Err("ScatterElements: axis is out of range".to_string());
    }
    if index_shape != update_shape || index_shape.len() != shape.len() {
        return Err(
            "ScatterElements: indices/updates must have equal shapes and data rank".to_string(),
        );
    }
    let axis = norm_axis(axis, rank as i32);
    let mut extent = shape.clone();
    for i in 0..shape.len() {
        if i != axis as usize {
            if index_shape[i] > shape[i] {
                return Err("ScatterElements: non-axis indices extent exceeds data".to_string());
            }
            extent[i] = index_shape[i];
        }
    }
    if index_shape.contains(&0) {
        let result = ctx.contiguous(data)?;
        ctx.bind(&n.outputs[0], result);
        return Ok(());
    }
    if reduction == "add" && dtype == mlx::mlx_dtype__MLX_INT64 {
        check_i64_scatter_axis_updates(i64::from(index_shape[axis as usize]))?;
    }
    if reduction == "add"
        && !matches!(
            dtype,
            mlx::mlx_dtype__MLX_FLOAT32
                | mlx::mlx_dtype__MLX_FLOAT16
                | mlx::mlx_dtype__MLX_BFLOAT16
                | mlx::mlx_dtype__MLX_INT64
        )
    {
        return Err("ScatterElements add requires FLOAT/FLOAT16/BFLOAT16 or INT64 data; select a supported type or another execution provider".into());
    }
    if reduction == "add" || reduction == "mean" {
        // Validate original INT64 values before normalize_indices narrows to
        // INT32. The eager compile policy repeats this check on every Run.
        let values = ctx.read_ints_eval(&n.inputs[1])?;
        let bound = i64::from(shape[axis as usize]);
        if values.iter().any(|&value| value < -bound || value >= bound) {
            return Err(format!(
                "ScatterElements {reduction}: index outside [-{bound}, {}]; supply indices within the selected data axis",
                bound - 1
            ));
        }
    }
    if reduction == "mean" {
        let count = gathernd_extent_product(&index_shape)?;
        let rows = gathernd_extent_product(&shape)?;
        let position = ctx.arange(0.0, f64::from(count), 1.0, mlx::mlx_dtype__MLX_INT64)?;
        let mut flat = ctx.reshape(indices, &[count])?;
        flat = normalize_indices(ctx, flat, shape[axis as usize])?;
        flat = ctx.astype(flat, mlx::mlx_dtype__MLX_INT64)?;
        let axis_stride = ctx.scalar_i64(i64::from(gathernd_extent_product(
            &shape[axis as usize + 1..],
        )?));
        flat = ctx.binary(mlx::mlx_multiply, flat, axis_stride)?;
        let mut data_stride = 1i64;
        let mut index_stride = 1i64;
        for dim in (0..shape.len()).rev() {
            if dim != axis as usize {
                let stride = ctx.scalar_i64(data_stride);
                let source_stride = ctx.scalar_i64(index_stride);
                let coordinate = ctx.binary(mlx::mlx_floor_divide, position, source_stride)?;
                let extent = ctx.scalar_i64(i64::from(index_shape[dim]));
                let coordinate = ctx.binary(mlx::mlx_remainder, coordinate, extent)?;
                let offset = ctx.binary(mlx::mlx_multiply, coordinate, stride)?;
                flat = ctx.binary(mlx::mlx_add, flat, offset)?;
            }
            data_stride *= i64::from(shape[dim]);
            index_stride *= i64::from(index_shape[dim]);
        }
        let flat = ctx.astype(flat, mlx::mlx_dtype__MLX_INT32)?;
        return scatter_mean_rows(ctx, n, data, updates, flat, rows, 1, count, &shape);
    }
    let start = vec![0; shape.len()];
    let partial = extent != shape;
    let source = if partial {
        ctx.slice(data, &start, &extent)?
    } else {
        data
    };
    let idx = normalize_indices(ctx, indices, shape[axis as usize])?;
    let result = if reduction == "add" {
        if dtype == mlx::mlx_dtype__MLX_INT64 {
            scatter_i64_add(ctx, source, idx, updates, axis)?
        } else {
            ctx.emit(|res, stream| unsafe {
                mlx::mlx_scatter_add_axis(res, source, idx, updates, axis, stream)
            })?
        }
    } else {
        ctx.emit(|res, stream| unsafe {
            mlx::mlx_put_along_axis(res, source, idx, updates, axis, stream)
        })?
    };
    let result = if partial {
        ctx.slice_update(data, result, &start, &extent)?
    } else {
        result
    };
    let result = ctx.contiguous(result)?;
    ctx.bind(&n.outputs[0], result);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_mean_rows(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    data: mlx::mlx_array,
    updates: mlx::mlx_array,
    indices: mlx::mlx_array,
    rows: i32,
    tail: i32,
    count: i32,
    shape: &[i32],
) -> Result<(), MlxError> {
    let dtype = ctx.dtype_of(data);
    if matches!(
        dtype,
        mlx::mlx_dtype__MLX_INT8
            | mlx::mlx_dtype__MLX_UINT8
            | mlx::mlx_dtype__MLX_INT16
            | mlx::mlx_dtype__MLX_UINT16
            | mlx::mlx_dtype__MLX_INT32
            | mlx::mlx_dtype__MLX_UINT32
            | mlx::mlx_dtype__MLX_INT64
            | mlx::mlx_dtype__MLX_UINT64
    ) {
        return scatter_integer_mean(ctx, n, indices, rows, tail, count, shape);
    }
    let work_dtype = if dtype == mlx::mlx_dtype__MLX_FLOAT64 {
        dtype
    } else {
        mlx::mlx_dtype__MLX_FLOAT32
    };
    let data = ctx.astype(data, work_dtype)?;
    let updates = ctx.astype(updates, work_dtype)?;
    let base = ctx.reshape(data, &[rows, tail])?;
    let updates = ctx.reshape(updates, &[count, 1, tail])?;
    let sum = ctx
        .emit(|res, s| unsafe { mlx::mlx_scatter_add_single(res, base, indices, updates, 0, s) })?;
    let ones = ctx.scalar_f32(1.0);
    let ones = ctx.astype(ones, work_dtype)?;
    let initial_counts =
        ctx.emit(|res, s| unsafe { mlx::mlx_broadcast_to(res, ones, [rows, 1].as_ptr(), 2, s) })?;
    let increments = ctx
        .emit(|res, s| unsafe { mlx::mlx_broadcast_to(res, ones, [count, 1, 1].as_ptr(), 3, s) })?;
    let counts = ctx.emit(|res, s| unsafe {
        mlx::mlx_scatter_add_single(res, initial_counts, indices, increments, 0, s)
    })?;
    let mean = ctx.binary(mlx::mlx_divide, sum, counts)?;
    // Retry overflowing finite sums with contributions scaled before addition.
    // NaNs and either sign of infinity retain the same IEEE propagation.
    let scaled_base = ctx.binary(mlx::mlx_divide, base, counts)?;
    let selected_counts =
        ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, counts, indices, 0, s) })?;
    let selected_counts = ctx.reshape(selected_counts, &[count, 1, 1])?;
    let scaled_updates = ctx.binary(mlx::mlx_divide, updates, selected_counts)?;
    let scaled = ctx.emit(|res, s| unsafe {
        mlx::mlx_scatter_add_single(res, scaled_base, indices, scaled_updates, 0, s)
    })?;
    let finite = ctx.unary(mlx::mlx_isfinite, mean)?;
    let mean = ctx.where_(finite, mean, scaled)?;
    let mean = ctx.astype(mean, dtype)?;
    let mean = ctx.reshape(mean, shape)?;
    let mean = ctx.contiguous(mean)?;
    ctx.bind(&n.outputs[0], mean);
    Ok(())
}

pub(super) fn scatter_integer_mean(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    indices: mlx::mlx_array,
    rows: i32,
    tail: i32,
    count: i32,
    shape: &[i32],
) -> Result<(), MlxError> {
    // Metal scatter cannot accumulate 64-bit integers; i128 also prevents overflow
    // when averaging UINT64_MAX values or a large number of narrow integers.
    let data = super::super::host_scan::read_live(ctx, &n.inputs[0], &n.op_type)?;
    let dtype = data.dtype;
    let bytes = data.data.to_vec();
    let updates = super::super::host_scan::read_live(ctx, &n.inputs[2], &n.op_type)?;
    let update_bytes = updates.data.to_vec();
    let (width, signed) = match dtype {
        mlx::mlx_dtype__MLX_INT8 => (1, true),
        mlx::mlx_dtype__MLX_UINT8 => (1, false),
        mlx::mlx_dtype__MLX_INT16 => (2, true),
        mlx::mlx_dtype__MLX_UINT16 => (2, false),
        mlx::mlx_dtype__MLX_INT32 => (4, true),
        mlx::mlx_dtype__MLX_UINT32 => (4, false),
        mlx::mlx_dtype__MLX_INT64 => (8, true),
        mlx::mlx_dtype__MLX_UINT64 => (8, false),
        _ => {
            return Err(format!(
                "{} mean: expected integer data and updates",
                n.op_type
            ));
        }
    };
    let decode = |bytes: &[u8]| {
        bytes
            .chunks_exact(width)
            .map(|value| {
                let mut raw = [0u8; 8];
                raw[..width].copy_from_slice(value);
                let value = u64::from_ne_bytes(raw);
                if signed {
                    let shift = 64 - width * 8;
                    i128::from(((value << shift) as i64) >> shift)
                } else {
                    i128::from(value)
                }
            })
            .collect::<Vec<_>>()
    };
    let mut sums = decode(&bytes);
    let updates = decode(&update_bytes);
    if sums.len() != rows as usize * tail as usize
        || updates.len() != count as usize * tail as usize
    {
        return Err(format!(
            "{} mean: live integer payload does not match its shape; supply matching data and updates",
            n.op_type
        ));
    }
    let indices = ctx.contiguous_eval(indices)?;
    let indices =
        unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_int32(indices), count as usize) };
    let mut counts = vec![1i128; rows as usize];
    for (update, &row) in indices.iter().enumerate() {
        if row < 0 || row >= rows {
            return Err(format!(
                "{} mean: flattened index {row} is outside [0,{rows}); supply in-bounds indices",
                n.op_type
            ));
        }
        counts[row as usize] += 1;
        for column in 0..tail as usize {
            sums[row as usize * tail as usize + column] += updates[update * tail as usize + column];
        }
    }
    let mut result = Vec::with_capacity(bytes.len());
    for (row, sum) in sums.chunks(tail as usize).enumerate() {
        for &value in sum {
            let value = value.div_euclid(counts[row]);
            result.extend_from_slice(&(value as u64).to_ne_bytes()[..width]);
        }
    }
    let result = ctx.from_host(result.as_ptr().cast(), shape, dtype);
    ctx.bind(&n.outputs[0], result);
    Ok(())
}
