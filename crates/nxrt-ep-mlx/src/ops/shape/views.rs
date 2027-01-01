use super::*;

pub(super) fn concat_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let mut vec = VectorArray::new();
    let mut rank = 0i32;
    for (i, inp) in n.inputs.iter().enumerate() {
        let a = ctx.resolve(inp)?;
        if i == 0 {
            rank = ctx.ndim(a) as i32;
        }
        vec.append(a);
    }
    let axis = norm_axis(int_attr(n, "axis", 0), rank);
    let r = ctx.emit(|res, s| unsafe { mlx::mlx_concatenate_axis(res, vec.as_raw(), axis, s) })?;
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

/// Resolve an ONNX Reshape target against the input shape, keeping `-1` for MLX to infer.
/// Invalid runtime targets are reported here, with the shapes involved, instead of as an
/// opaque MLX failure.
pub(super) fn reshape_target(
    in_shape: &[i32],
    requested: &[i64],
    allowzero: bool,
) -> Result<Vec<i32>, String> {
    let invalid = |why: String| {
        format!(
            "cannot reshape input of shape {in_shape:?} ({} elements) to requested shape \
             {requested:?}: {why}; pass a shape input whose dimensions multiply to the input \
             element count, with at most one -1",
            in_shape.iter().map(|&d| i64::from(d)).product::<i64>()
        )
    };
    let mut infer = None;
    let mut target = Vec::with_capacity(requested.len());
    for (i, &d) in requested.iter().enumerate() {
        let dim = match d {
            0 if !allowzero && i < in_shape.len() => in_shape[i],
            -1 if infer.is_some() => return Err(invalid("more than one -1 dimension".into())),
            -1 => {
                infer = Some(i);
                -1
            }
            d if d < -1 => return Err(invalid(format!("dimension {i} is {d}"))),
            d => dim_i32(d)?,
        };
        target.push(dim);
    }
    if allowzero && infer.is_some() && target.contains(&0) {
        return Err(invalid("allowzero=1 forbids combining 0 and -1".into()));
    }
    let total: i64 = in_shape.iter().map(|&d| i64::from(d)).product();
    let known: i64 = target
        .iter()
        .filter(|&&d| d != -1)
        .map(|&d| i64::from(d))
        .product();
    let problem = match infer {
        Some(_) if known == 0 => Some("-1 cannot be inferred next to a zero dimension".to_string()),
        Some(_) if total % known != 0 => Some(format!("{total} is not divisible by {known}")),
        None if total != known => Some(format!("the requested shape has {known} elements")),
        _ => None,
    };
    if let Some(why) = problem {
        return Err(invalid(why));
    }
    Ok(target)
}

pub(super) fn reshape_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let shape = read_ints(ctx, n, 1)?;
    let in_shape = ctx.shape_of(data);
    let allowzero = int_attr(n, "allowzero", 0) != 0;
    let target =
        reshape_target(&in_shape, &shape, allowzero).map_err(|why| match n.name.as_str() {
            "" => format!("Reshape node: {why}"),
            name => format!("Reshape node '{name}': {why}"),
        })?;
    let r = ctx.reshape(data, &target)?;
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn checked_transpose_perm(
    rank: usize,
    perm: Option<&[i64]>,
) -> Result<Vec<i32>, MlxError> {
    let rank = i32::try_from(rank).map_err(|_| "Transpose rank exceeds int32".to_string())?;
    let Some(perm) = perm else {
        return Ok((0..rank).rev().collect());
    };
    if perm.len() != rank as usize {
        return Err("Transpose permutation length must equal input rank".to_string());
    }
    let mut seen = vec![false; perm.len()];
    let mut result = Vec::with_capacity(perm.len());
    for &axis in perm {
        if axis < 0 || axis >= i64::from(rank) {
            return Err(format!(
                "Transpose axis {axis} is out of range for rank {rank}"
            ));
        }
        let axis = axis as i32;
        if seen[axis as usize] {
            return Err("Transpose permutation must contain each axis exactly once".to_string());
        }
        seen[axis as usize] = true;
        result.push(axis);
    }
    Ok(result)
}

pub(super) fn transpose_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let shape = ctx.tensor_shape(&n.inputs[0])?;
    if shape
        .iter()
        .any(|&dim| dim < 0 || dim > i64::from(i32::MAX))
    {
        return Err("Transpose input dimensions must fit nonnegative int32".to_string());
    }
    let perm = checked_transpose_perm(shape.len(), n.int_arrays.get("perm").map(Vec::as_slice))?;
    let data = ctx.resolve(&n.inputs[0])?;
    let mut t = ctx.transpose(data, &perm)?;
    // A very wide frozen projection becomes a tall RHS in backward. MLX GEMM
    // prefers that reduction dimension row-major; pack it once, including BF16
    // round-trip views proven immutable by the translation context.
    if !ctx.is_capturing()
        && shape.len() == 2
        && perm == [1, 0]
        && shape[0] >= 64
        && shape[1] / shape[0] >= 8
        && ctx.size_of(data) >= 1024 * 1024
        && ctx.dtype_of(data) == mlx::mlx_dtype__MLX_FLOAT32
        && let Some(origin) = ctx.frozen_key(&n.inputs[0])
    {
        t = ctx.cache_contiguous(format!("__frozen_transpose__{origin}:{shape:?}"), t)?;
        ctx.mark_fast("mlx_cached_frozen_transpose");
    }
    // Other transposes remain zero-copy strided views; materialised to contiguous only if it reaches the output boundary.
    ctx.bind(&n.outputs[0], t);
    Ok(())
}

pub(super) fn checked_rank_change_axes(
    shape: &[i64],
    axes: Option<&[i64]>,
    inserting: bool,
) -> Result<Vec<i32>, MlxError> {
    let rank = shape
        .len()
        .checked_add(if inserting {
            axes.map_or(0, <[i64]>::len)
        } else {
            0
        })
        .and_then(|rank| i32::try_from(rank).ok())
        .ok_or_else(|| "Squeeze/Unsqueeze rank exceeds int32".to_string())?;
    let axes = match axes {
        Some(axes) => axes,
        None if inserting => return Err("Unsqueeze requires axes".to_string()),
        None => {
            return shape
                .iter()
                .enumerate()
                .filter(|&(_, &dim)| dim == 1)
                .map(|(axis, _)| {
                    i32::try_from(axis).map_err(|_| "Squeeze rank exceeds int32".to_string())
                })
                .collect();
        }
    };
    let mut normalized = Vec::with_capacity(axes.len());
    for &axis in axes {
        if axis < -i64::from(rank) || axis >= i64::from(rank) {
            return Err(format!(
                "Squeeze/Unsqueeze axis {axis} is out of range for rank {rank}"
            ));
        }
        let axis = norm_axis(axis, rank);
        if !inserting && shape[axis as usize] >= 0 && shape[axis as usize] != 1 {
            return Err(format!("Squeeze axis {axis} must have extent 1"));
        }
        normalized.push(axis);
    }
    normalized.sort_unstable();
    if inserting && normalized.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("Unsqueeze axes must be unique".to_string());
    }
    normalized.dedup();
    Ok(normalized)
}

pub(super) fn rank_change_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let shape = ctx.tensor_shape(&n.inputs[0])?;
    if shape
        .iter()
        .any(|&dim| dim < 0 || dim > i64::from(i32::MAX))
    {
        return Err("Squeeze/Unsqueeze dimensions must fit nonnegative int32".to_string());
    }
    if present(n, 1) && ctx.tensor_shape(&n.inputs[1])?.len() != 1 {
        return Err("Squeeze/Unsqueeze axes must be one-dimensional".to_string());
    }
    let (have_axes, axes) = read_list_input(ctx, n, 1)?;
    let inserting = n.op_type == "Unsqueeze";
    let axes = checked_rank_change_axes(&shape, have_axes.then_some(axes.as_slice()), inserting)?;
    let data = ctx.resolve(&n.inputs[0])?;
    let r = if axes.is_empty() {
        data
    } else if inserting {
        ctx.emit(|res, s| unsafe {
            mlx::mlx_expand_dims_axes(res, data, axes.as_ptr(), axes.len(), s)
        })?
    } else {
        ctx.emit(|res, s| unsafe {
            mlx::mlx_squeeze_axes(res, data, axes.as_ptr(), axes.len(), s)
        })?
    };
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn checked_flatten_axis(rank: usize, axis: i64) -> Result<usize, MlxError> {
    let rank =
        i64::from(i32::try_from(rank).map_err(|_| "Flatten rank exceeds int32".to_string())?);
    if axis < -rank || axis > rank {
        return Err(format!(
            "Flatten axis {axis} is out of range for rank {rank}"
        ));
    }
    Ok((if axis < 0 { axis + rank } else { axis }) as usize)
}

pub(super) fn checked_flatten_product(dims: &[i64]) -> Result<i32, MlxError> {
    if dims.iter().any(|&dim| dim < 0 || dim > i64::from(i32::MAX)) {
        return Err("Flatten input dimensions must fit nonnegative int32".to_string());
    }
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter().try_fold(1i32, |product, &dim| {
        product
            .checked_mul(dim as i32)
            .ok_or_else(|| "Flatten folded dimension exceeds int32".to_string())
    })
}

pub(super) fn checked_flatten_shape(shape: &[i64], axis: i64) -> Result<[i32; 2], MlxError> {
    let axis = checked_flatten_axis(shape.len(), axis)?;
    Ok([
        checked_flatten_product(&shape[..axis])?,
        checked_flatten_product(&shape[axis..])?,
    ])
}

pub(super) fn flatten_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let shape = ctx.tensor_shape(&n.inputs[0])?;
    let target = checked_flatten_shape(&shape, int_attr(n, "axis", 1))?;
    let data = ctx.resolve(&n.inputs[0])?;
    let r = ctx.reshape(data, &target)?;
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn expand_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let target = read_ints(ctx, n, 1)?;
    let in_shape = ctx.shape_of(data);
    let out_rank = in_shape.len().max(target.len());
    let mut result = vec![0i32; out_rank];
    for i in 0..out_rank {
        let d_in = if i + in_shape.len() < out_rank {
            1i64
        } else {
            in_shape[i - (out_rank - in_shape.len())] as i64
        };
        let d_t = if i + target.len() < out_rank {
            1i64
        } else {
            target[i - (out_rank - target.len())]
        };
        if !(0..=i32::MAX as i64).contains(&d_t) {
            return Err(format!(
                "Expand: target dimension {d_t} must be in [0, i32::MAX]"
            ));
        }
        let d_out = if d_in == 1 {
            d_t
        } else if d_t == 1 || d_in == d_t {
            d_in
        } else {
            return Err(format!(
                "Expand: input dimension {d_in} cannot broadcast to target dimension {d_t}"
            ));
        };
        result[i] = dim_i32(d_out)?;
    }
    let r = ctx.emit(|res, s| unsafe {
        mlx::mlx_broadcast_to(res, data, result.as_ptr(), result.len(), s)
    })?;
    // Broadcast is a zero-copy stride-0 view; contiguous is deferred to the output boundary.
    ctx.bind(&n.outputs[0], r);
    Ok(())
}
