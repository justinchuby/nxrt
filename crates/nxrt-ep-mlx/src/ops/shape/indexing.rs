use super::*;

// ---- handlers ----------------------------------------------------------------------------------

pub(super) fn gather_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let idx_host_eligible = match n.inputs[1].source {
        Src::Absent => false,
        Src::Initializer => true,
        Src::Intermediate => {
            ctx.host_i64(&n.inputs[1]).is_some() && (!ctx.is_capturing() || n.inputs[1].shape_const)
        }
        Src::CtxInput => n.inputs[1].constant || n.inputs[1].shape_const || !ctx.is_capturing(),
    };
    if n.outputs[0].otype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
        && int_attr(n, "axis", 0) == 0
        && let Some(host_data) = ctx.host_i64(&n.inputs[0]).map(<[i64]>::to_vec)
        && ctx.tensor_shape(&n.inputs[0])?.len() == 1
        && idx_host_eligible
    {
        let idx_shape = ctx.tensor_shape(&n.inputs[1])?;
        if let Ok(idx_shape_i32) = idx_shape
            .iter()
            .map(|&d| i32::try_from(d))
            .collect::<Result<Vec<i32>, _>>()
        {
            let indices = ctx.read_ints_eval(&n.inputs[1])?;
            let dim = host_data.len() as i64;
            let mut gathered = Vec::with_capacity(indices.len());
            let mut in_bounds = true;
            for &raw in &indices {
                let norm = if raw < 0 { raw + dim } else { raw };
                if norm < 0 || norm >= dim {
                    in_bounds = false;
                    break;
                }
                gathered.push(host_data[norm as usize]);
            }
            if in_bounds {
                ctx.bind_host_i64(&n.outputs[0], gathered, &idx_shape_i32);
                return Ok(());
            }
        }
    }
    let data = ctx.resolve(&n.inputs[0])?;
    let indices = ctx.resolve(&n.inputs[1])?;
    let rank = ctx.ndim(data) as i32;
    let axis = norm_axis(int_attr(n, "axis", 0), rank);
    let dim = ctx.dim(data, axis);
    let idx = normalize_indices(ctx, indices, dim)?;
    let r = ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, data, idx, axis, s) })?;
    let r = ctx.contiguous(r)?;
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn gather_elements_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let indices = ctx.resolve(&n.inputs[1])?;
    let rank = ctx.ndim(data) as i32;
    let axis = norm_axis(int_attr(n, "axis", 0), rank);
    let dim = ctx.dim(data, axis);
    let idx = normalize_indices(ctx, indices, dim)?;
    let r = ctx.emit(|res, s| unsafe { mlx::mlx_take_along_axis(res, data, idx, axis, s) })?;
    let r = ctx.contiguous(r)?;
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

// ---- GatherND --------------------------------------------------------------------------------
pub(super) fn i64_row(ctx: &mut TranslationContext, data: &[i64]) -> mlx::mlx_array {
    ctx.keep(Array::from_data(
        data.as_ptr() as *const std::os::raw::c_void,
        &[1, data.len() as i32],
        mlx::mlx_dtype__MLX_INT64,
    ))
}

pub(super) fn gathernd_extent_product(shape: &[i32]) -> Result<i32, MlxError> {
    shape.iter().try_fold(1i32, |product, &extent| {
        product
            .checked_mul(extent)
            .ok_or_else(|| "GatherND: flattened extent exceeds MLX int32 indexing".to_string())
    })
}

pub(super) fn gathernd_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let indices = ctx.resolve(&n.inputs[1])?;
    let dshape = ctx.shape_of(data);
    let ishape = ctx.shape_of(indices);
    let (r, q) = (dshape.len(), ishape.len());
    let batch_dims = usize::try_from(int_attr(n, "batch_dims", 0))
        .map_err(|_| "GatherND: batch_dims must be non-negative".to_string())?;
    if batch_dims >= r.min(q) || dshape[..batch_dims] != ishape[..batch_dims] {
        return Err("GatherND: invalid or mismatched batch dimensions".to_string());
    }
    let m = *ishape
        .last()
        .ok_or("GatherND: indices must have rank >= 1")? as usize;
    if m == 0 || m > r - batch_dims {
        return Err(format!(
            "GatherND: indices last dim {m} out of range for data rank {r} and batch_dims {batch_dims}"
        ));
    }
    let values = ctx.read_ints_eval(&n.inputs[1])?;
    for tuple in values.chunks_exact(m) {
        for (dim, &value) in tuple.iter().enumerate() {
            let extent = i64::from(dshape[batch_dims + dim]);
            if value < -extent || value >= extent {
                return Err(format!(
                    "GatherND: index {value} is outside [-{extent}, {}] at tuple axis {dim}; supply an in-bounds index",
                    extent - 1
                ));
            }
        }
    }
    let mut oshape = ishape[..q - 1].to_vec();
    oshape.extend_from_slice(&dshape[batch_dims + m..]);
    if oshape.contains(&0) {
        let out = ctx.zeros(&oshape, ctx.dtype_of(data))?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }
    let rows = gathernd_extent_product(&dshape[..batch_dims + m])?;
    let tail = gathernd_extent_product(&dshape[batch_dims + m..])?;
    let data_flat = ctx.reshape(data, &[rows, tail])?;
    let p = gathernd_extent_product(&ishape[..q - 1])?;
    let idx2d = ctx.reshape(indices, &[p, m as i32])?;
    let idx64 = ctx.astype(idx2d, mlx::mlx_dtype__MLX_INT64)?;

    let dims: Vec<i64> = dshape[batch_dims..batch_dims + m]
        .iter()
        .map(|&d| d as i64)
        .collect();
    let mut strides = vec![0i64; m];
    let mut acc = 1i64;
    for j in (0..m).rev() {
        strides[j] = acc;
        acc *= dims[j];
    }
    let dims_a = i64_row(ctx, &dims); // [1,m]
    let strides_a = i64_row(ctx, &strides); // [1,m]

    // Wrap negative indices per column: idx = idx < 0 ? idx + dim : idx.
    let zero = ctx.scalar_i64(0);
    let neg = ctx.binary(mlx::mlx_less, idx64, zero)?;
    let wrapped = ctx.binary(mlx::mlx_add, idx64, dims_a)?;
    let idxpos = ctx.where_(neg, wrapped, idx64)?;
    // flat row index per tuple, then gather.
    let scaled = ctx.binary(mlx::mlx_multiply, idxpos, strides_a)?; // [P,m]
    let mut flat = ctx.emit(|res, s| unsafe { mlx::mlx_sum_axis(res, scaled, 1, false, s) })?;
    if batch_dims > 0 {
        let batches = gathernd_extent_product(&dshape[..batch_dims])?;
        let per_batch = gathernd_extent_product(&ishape[batch_dims..q - 1])?;
        let batch = ctx.arange(0.0, batches as f64, 1.0, mlx::mlx_dtype__MLX_INT64)?;
        let stride = ctx.scalar_i64(acc);
        let offsets = ctx.binary(mlx::mlx_multiply, batch, stride)?;
        let offsets = ctx.reshape(offsets, &[batches, 1])?;
        let offsets = ctx.emit(|res, s| unsafe {
            mlx::mlx_broadcast_to(res, offsets, [batches, per_batch].as_ptr(), 2, s)
        })?;
        let offsets = ctx.reshape(offsets, &[p])?;
        flat = ctx.binary(mlx::mlx_add, flat, offsets)?;
    }
    let flat = ctx.astype(flat, mlx::mlx_dtype__MLX_INT32)?;
    let gathered = ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, data_flat, flat, 0, s) })?; // [P,tail]

    let out = ctx.reshape(gathered, &oshape)?;
    let out = ctx.contiguous(out)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(super) fn gathernd_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "GatherND expects 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (data, out) = match movable_io(node) {
        Some(v) => v,
        None => deny!("missing tensor type/shape info on the data input or output"),
    };
    require!(
        is_movable(data),
        "data dtype {} is not a movable dtype supported on GPU",
        crate::registry::ort_dtype_name(data)
    );
    require!(out == data, "output dtype must match data dtype");
    let idt = match node.input_info(1) {
        Some(i) => i.dtype,
        None => deny!("missing indices tensor type/shape info"),
    };
    require!(
        idt == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
            || idt == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
        "GatherND indices must be int32/int64, got {}",
        crate::registry::ort_dtype_name(idt)
    );
    let data = node.input_info(0).expect("validated data above");
    let indices = node.input_info(1).expect("validated indices above");
    let batch_dims = node.int_attr("batch_dims", 0);
    require!(
        batch_dims >= 0 && batch_dims < data.shape.len().min(indices.shape.len()) as i64,
        "GatherND: batch_dims must be in [0, min(data rank, indices rank))"
    );
    let batch_dims = batch_dims as usize;
    let width = *indices.shape.last().expect("validated indices rank above");
    require!(
        width > 0 && width <= (data.shape.len() - batch_dims) as i64,
        "GatherND: tuple width must be known and in [1, data rank - batch_dims]"
    );
    for axis in 0..batch_dims {
        let (data_dim, index_dim) = (data.shape[axis], indices.shape[axis]);
        require!(
            data_dim < 0 || index_dim < 0 || data_dim == index_dim,
            "GatherND: data and indices batch dimension {axis} must match"
        );
    }
    Ok(())
}

// Each output receives at most U updates along the original scatter axis.
// With B=2^16 and U<=65535, a digit sum including the initial value is at
// most (U+1)(B-1), and incoming carry is at most U: the combined value fits
// UInt32 exactly. Discarding carry after the fourth digit is modulo 2^64.
pub(super) const MAX_I64_SCATTER_AXIS_UPDATES: i64 = 65535;
