use super::*;

pub(super) fn center_crop_pad_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let input_shape = ctx.shape_of(data);
    let rank = input_shape.len() as i32;
    let target = read_ints(ctx, n, 1)?;
    let axes: Vec<i64> = n
        .int_arrays
        .get("axes")
        .cloned()
        .unwrap_or_else(|| (0..rank as i64).collect());

    let mut cropped_shape = input_shape.clone();
    let mut start = vec![0i32; rank as usize];
    let mut stop = input_shape.clone();
    let mut low = vec![0i32; axes.len()];
    let mut high = vec![0i32; axes.len()];
    let mut norm_axes = vec![0i32; axes.len()];
    for (i, (&axis, &wanted)) in axes.iter().zip(&target).enumerate() {
        let ax = norm_axis(axis, rank) as usize;
        let wanted = dim_i32(wanted)?;
        norm_axes[i] = ax as i32;
        if wanted < input_shape[ax] {
            start[ax] = (input_shape[ax] - wanted) / 2;
            stop[ax] = start[ax] + wanted;
            cropped_shape[ax] = wanted;
        } else {
            low[i] = (wanted - input_shape[ax]) / 2;
            high[i] = wanted - input_shape[ax] - low[i];
        }
    }

    let cropped = if cropped_shape != input_shape {
        ctx.slice(data, &start, &stop)?
    } else {
        data
    };
    let zero_i64 = ctx.scalar_i64(0);
    let zero = ctx.astype(zero_i64, ctx.dtype_of(data))?;
    let out = ctx.emit(|res, s| unsafe {
        mlx::mlx_pad(
            res,
            cropped,
            norm_axes.as_ptr(),
            norm_axes.len(),
            low.as_ptr(),
            low.len(),
            high.as_ptr(),
            high.len(),
            zero,
            c"constant".as_ptr(),
            s,
        )
    })?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn compress_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let mut data = ctx.resolve(&n.inputs[0])?;
    let mut shape = ctx.shape_of(data);
    let axis = n.ints.get("axis").copied();
    let axis = if let Some(axis) = axis {
        norm_axis(axis, shape.len() as i32)
    } else {
        data = ctx.reshape(data, &[shape.iter().product()])?;
        shape = ctx.shape_of(data);
        0
    };
    let condition = ctx.raw_host(&n.inputs[1])?;
    let values =
        unsafe { std::slice::from_raw_parts(condition.data as *const u8, condition.count) };
    let extent = shape[axis as usize] as usize;
    let indices: Vec<i32> = values
        .iter()
        .take(extent)
        .enumerate()
        .filter_map(|(i, &value)| (value != 0).then_some(i as i32))
        .collect();
    let index = ctx.keep(Array::from_data(
        indices.as_ptr() as *const std::os::raw::c_void,
        &[indices.len() as i32],
        mlx::mlx_dtype__MLX_INT32,
    ));
    let out = ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, data, index, axis, s) })?;
    let out = ctx.contiguous(out)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn depth_to_space_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let shape = ctx.shape_of(data);
    let block = int_attr(n, "blocksize", 0) as i32;
    let channels = shape[1] / (block * block);
    let reshaped = if n.strings.get("mode").map(String::as_str).unwrap_or("DCR") == "CRD" {
        let x = ctx.reshape(
            data,
            &[shape[0], channels, block, block, shape[2], shape[3]],
        )?;
        ctx.transpose(x, &[0, 1, 4, 2, 5, 3])?
    } else {
        let x = ctx.reshape(
            data,
            &[shape[0], block, block, channels, shape[2], shape[3]],
        )?;
        ctx.transpose(x, &[0, 3, 4, 1, 5, 2])?
    };
    let out = ctx.reshape(
        reshaped,
        &[shape[0], channels, shape[2] * block, shape[3] * block],
    )?;
    let out = ctx.contiguous(out)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn eye_like_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let input = ctx.resolve(&n.inputs[0])?;
    let shape = ctx.shape_of(input);
    let dtype = mlx_dtype_from_onnx(n.outputs[0].otype);
    let k = int_attr(n, "k", 0) as i32;
    let out = ctx.emit(|res, s| unsafe { mlx::mlx_eye(res, shape[0], shape[1], k, dtype, s) })?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn reverse_sequence_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let lengths = ctx.resolve(&n.inputs[1])?;
    let rank = ctx.ndim(data) as i32;
    let batch_axis = norm_axis(int_attr(n, "batch_axis", 1), rank);
    let time_axis = norm_axis(int_attr(n, "time_axis", 0), rank);

    let mut perm = vec![batch_axis, time_axis];
    perm.extend((0..rank).filter(|&axis| axis != batch_axis && axis != time_axis));
    let mut inverse = vec![0i32; rank as usize];
    for (i, &axis) in perm.iter().enumerate() {
        inverse[axis as usize] = i as i32;
    }
    let transposed = ctx.transpose(data, &perm)?;
    let shape = ctx.shape_of(transposed);
    let lens = ctx.astype(lengths, mlx::mlx_dtype__MLX_INT32)?;
    let lens = ctx.reshape(lens, &[shape[0], 1])?;
    let time = ctx.arange(0.0, shape[1] as f64, 1.0, mlx::mlx_dtype__MLX_INT32)?;
    let time = ctx.reshape(time, &[1, shape[1]])?;
    let before = ctx.binary(mlx::mlx_less, time, lens)?;
    let one = ctx.scalar_i32(1);
    let last = ctx.binary(mlx::mlx_subtract, lens, one)?;
    let reversed = ctx.binary(mlx::mlx_subtract, last, time)?;
    let indices = ctx.where_(before, reversed, time)?;
    let mut index_shape = vec![shape[0], shape[1]];
    index_shape.resize(shape.len(), 1);
    let indices = ctx.reshape(indices, &index_shape)?;
    let indices = ctx.emit(|res, s| unsafe {
        mlx::mlx_broadcast_to(res, indices, shape.as_ptr(), shape.len(), s)
    })?;
    let out =
        ctx.emit(|res, s| unsafe { mlx::mlx_take_along_axis(res, transposed, indices, 1, s) })?;
    let out = ctx.transpose(out, &inverse)?;
    let out = ctx.contiguous(out)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn scatter_nd_geometry(
    data: &[i32],
    indices: &[i32],
    updates: &[i32],
) -> Result<(usize, i32, i32, i32), MlxError> {
    let width = *indices
        .last()
        .ok_or("ScatterND: indices rank must be positive")?;
    if data.is_empty() || width < 0 || width as usize > data.len() {
        return Err("ScatterND: index tuple width is outside the data rank".to_string());
    }
    let width = width as usize;
    let mut expected = indices[..indices.len() - 1].to_vec();
    expected.extend_from_slice(&data[width..]);
    if updates != expected || data.iter().chain(indices).any(|&d| d < 0) {
        return Err("ScatterND: updates shape does not match index/data geometry".to_string());
    }
    let product = |shape: &[i32]| {
        shape.iter().try_fold(1i32, |a, &b| {
            a.checked_mul(b)
                .ok_or_else(|| "ScatterND: flattened extent exceeds int32 indexing".to_string())
        })
    };
    Ok((
        width,
        product(&data[..width])?,
        product(&data[width..])?,
        product(&indices[..indices.len() - 1])?,
    ))
}

pub(super) fn scatter_nd_add_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let indices = ctx.resolve(&n.inputs[1])?;
    let updates = ctx.resolve(&n.inputs[2])?;
    let shape = ctx.shape_of(data);
    let index_shape = ctx.shape_of(indices);
    let update_shape = ctx.shape_of(updates);
    let (width, rows, tail, count) = scatter_nd_geometry(&shape, &index_shape, &update_shape)?;
    if count == 0 {
        let out = ctx.contiguous(data)?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    // MLX scatter does not check bounds. Validate live tuples before a native write.
    // This form is eager so checks run again when values change at identical shapes.
    let raw = ctx.read_ints_eval(&n.inputs[1])?;
    if raw.len() != count as usize * width {
        return Err("ScatterND: index value count does not match its shape".to_string());
    }
    let mut flat = if width == 0 {
        vec![0; count as usize]
    } else {
        Vec::with_capacity(count as usize)
    };
    for tuple in raw.chunks_exact(width.max(1)) {
        let mut index = 0i64;
        for (&value, &extent) in tuple.iter().zip(&shape[..width]) {
            let extent = i64::from(extent);
            if value < -extent || value >= extent {
                return Err("ScatterND: index is out of bounds".to_string());
            }
            index = index * extent + if value < 0 { value + extent } else { value };
        }
        flat.push(index as i32);
    }
    if tail == 0 {
        let out = ctx.contiguous(data)?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    let indices = ctx.keep(Array::from_data(
        flat.as_ptr() as *const std::os::raw::c_void,
        &[count],
        mlx::mlx_dtype__MLX_INT32,
    ));
    if n.strings.get("reduction").map(String::as_str) == Some("mean") {
        return scatter_mean_rows(ctx, n, data, updates, indices, rows, tail, count, &shape);
    }
    let base = ctx.reshape(data, &[rows, tail])?;
    let updates = ctx.reshape(updates, &[count, 1, tail])?;
    let out = ctx.emit(|res, stream| unsafe {
        mlx::mlx_scatter_add_single(res, base, indices, updates, 0, stream)
    })?;
    let out = ctx.reshape(out, &shape)?;
    let out = ctx.contiguous(out)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn scatter_nd_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    if matches!(
        n.strings.get("reduction").map(String::as_str),
        Some("add" | "mean")
    ) {
        return scatter_nd_add_op(ctx, n);
    }
    let data = ctx.resolve(&n.inputs[0])?;
    let indices = ctx.resolve(&n.inputs[1])?;
    let updates = ctx.resolve(&n.inputs[2])?;
    let dshape = ctx.shape_of(data);
    let ishape = ctx.shape_of(indices);
    let ushape = ctx.shape_of(updates);
    let (m, rows, tail, p) = scatter_nd_geometry(&dshape, &ishape, &ushape)?;
    if p == 0 || tail == 0 {
        let out = ctx.contiguous(data)?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    let data_flat = ctx.reshape(data, &[rows, tail])?;
    let idx2d = ctx.reshape(indices, &[p, m as i32])?;
    let idx64 = ctx.astype(idx2d, mlx::mlx_dtype__MLX_INT64)?;

    let dims: Vec<i64> = dshape[..m].iter().map(|&d| d as i64).collect();
    let mut strides = vec![0i64; m];
    let mut acc = 1i64;
    for j in (0..m).rev() {
        strides[j] = acc;
        acc *= dims[j];
    }
    let dims_a = i64_row(ctx, &dims);
    let strides_a = i64_row(ctx, &strides);
    let zero = ctx.scalar_i64(0);
    let negative = ctx.binary(mlx::mlx_less, idx64, zero)?;
    let wrapped = ctx.binary(mlx::mlx_add, idx64, dims_a)?;
    let normalized = ctx.where_(negative, wrapped, idx64)?;
    let scaled = ctx.binary(mlx::mlx_multiply, normalized, strides_a)?;
    let flat = ctx.emit(|res, s| unsafe { mlx::mlx_sum_axis(res, scaled, 1, false, s) })?;
    let flat = ctx.astype(flat, mlx::mlx_dtype__MLX_INT32)?;
    let flat = ctx.reshape(flat, &[p, 1])?;
    let flat =
        ctx.emit(|res, s| unsafe { mlx::mlx_broadcast_to(res, flat, [p, tail].as_ptr(), 2, s) })?;
    let updates = ctx.reshape(updates, &[p, tail])?;
    let out =
        ctx.emit(|res, s| unsafe { mlx::mlx_put_along_axis(res, data_flat, flat, updates, 0, s) })?;
    let out = ctx.reshape(out, &dshape)?;
    let out = ctx.contiguous(out)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn space_to_depth_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let shape = ctx.shape_of(data);
    let block = int_attr(n, "blocksize", 0) as i32;
    let h = shape[2] / block;
    let w = shape[3] / block;
    let reshaped = ctx.reshape(data, &[shape[0], shape[1], h, block, w, block])?;
    let perm = match n.strings.get("mode").map(String::as_str).unwrap_or("DCR") {
        "DCR" => [0, 3, 5, 1, 2, 4],
        "CRD" => [0, 1, 3, 5, 2, 4],
        mode => {
            return Err(format!(
                "SpaceToDepth: mode must be DCR or CRD, got {mode:?}"
            ));
        }
    };
    let transposed = ctx.transpose(reshaped, &perm)?;
    let out = ctx.reshape(transposed, &[shape[0], shape[1] * block * block, h, w])?;
    let out = ctx.contiguous(out)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}
