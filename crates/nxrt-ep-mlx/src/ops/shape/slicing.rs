use super::*;

pub(super) fn checked_slice_axes(
    rank: usize,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<Vec<usize>, MlxError> {
    if starts.len() != ends.len() || starts.len() != axes.len() || starts.len() != steps.len() {
        return Err("MLX Slice: starts, ends, axes and steps must have equal lengths".to_string());
    }
    if steps.contains(&0) {
        return Err("MLX Slice: step must not be zero".to_string());
    }
    let mut seen = vec![false; rank];
    let mut normalized = Vec::with_capacity(axes.len());
    for &axis in axes {
        if axis < -(rank as i64) || axis >= rank as i64 {
            return Err(format!(
                "MLX Slice: axis {axis} is out of range for rank {rank}"
            ));
        }
        let axis = norm_axis(axis, rank as i32) as usize;
        if seen[axis] {
            return Err(format!("MLX Slice: duplicate axis {axis}"));
        }
        seen[axis] = true;
        normalized.push(axis);
    }
    Ok(normalized)
}

pub(super) fn slice_list(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    index: usize,
    attr: &str,
) -> Result<(bool, Vec<i64>), MlxError> {
    if present(n, index) && ctx.tensor_shape(&n.inputs[index])?.len() != 1 {
        return Err(format!("MLX Slice: {attr} must be a rank-one tensor"));
    }
    read_list_input(ctx, n, index)
}

pub(super) fn slice_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let shape = ctx.shape_of(data);
    let rank = shape.len();
    if rank == 0 {
        return Err("MLX Slice: cannot slice a scalar".to_string());
    }
    let (have_starts, starts) = slice_list(ctx, n, 1, "starts")?;
    let (have_ends, ends) = slice_list(ctx, n, 2, "ends")?;
    if !have_starts || !have_ends {
        return Err("MLX Slice: starts and ends are required".to_string());
    }
    let (have_axes, mut axes) = slice_list(ctx, n, 3, "axes")?;
    if !have_axes {
        axes = (0..starts.len() as i64).collect();
    }
    let (have_steps, mut steps) = slice_list(ctx, n, 4, "steps")?;
    if !have_steps {
        steps = vec![1; starts.len()];
    }
    let axes = checked_slice_axes(rank, &starts, &ends, &axes, &steps)?;
    if starts.is_empty() {
        ctx.bind(&n.outputs[0], data);
        return Ok(());
    }

    let mut start = vec![0i32; rank];
    let mut stop = shape.clone();
    let mut stride = vec![1i32; rank];
    let mut reverse_axes: Vec<(usize, i64, i64, i64)> = Vec::new();
    for i in 0..starts.len() {
        let ax = axes[i];
        let dim = shape[ax] as i64;
        // A larger magnitude selects at most one element, so clip in integer arithmetic.
        let step = steps[i].clamp(-dim.max(1), dim.max(1));
        let (s, e) = if step > 0 {
            let s = if starts[i] < 0 {
                starts[i].saturating_add(dim)
            } else {
                starts[i]
            };
            let e = if ends[i] < 0 {
                ends[i].saturating_add(dim)
            } else {
                ends[i]
            };
            (clamp_i64(s, 0, dim), clamp_i64(e, 0, dim))
        } else {
            let s = if starts[i] < 0 {
                starts[i].saturating_add(dim)
            } else {
                starts[i]
            };
            let e = if ends[i] < 0 {
                ends[i].saturating_add(dim)
            } else {
                ends[i]
            };
            (clamp_i64(s, 0, dim - 1), clamp_i64(e, -1, dim - 1))
        };
        start[ax] = s as i32;
        stop[ax] = e as i32;
        if step > 0 {
            stride[ax] = step as i32;
        } else if s <= e {
            start[ax] = 0;
            stop[ax] = 0;
        } else {
            // MLX's slice wrapper re-normalizes a stop of -1, so it cannot represent ONNX's
            // reverse sentinel directly. Apply all forward axes as one view, then gather an
            // explicit descending index vector for each reverse axis.
            start[ax] = 0;
            stop[ax] = shape[ax];
            reverse_axes.push((ax, s, e, step));
        }
    }
    let mut r = ctx.emit(|res, s| unsafe {
        mlx::mlx_slice(
            res,
            data,
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            stride.as_ptr(),
            stride.len(),
            s,
        )
    })?;
    for (axis, s, e, step) in reverse_axes {
        let indices = ctx.arange(s as f64, e as f64, step as f64, mlx::mlx_dtype__MLX_INT32)?;
        r = ctx.emit(|res, stream| unsafe {
            mlx::mlx_take_axis(res, r, indices, axis as i32, stream)
        })?;
    }
    // Forward Slice is a zero-copy strided view; reverse axes use explicit gathers above.
    // Contiguous materialization is otherwise deferred to the output boundary.
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn checked_split_sizes(
    extent: Option<i64>,
    count: usize,
    sizes: Option<&[i64]>,
    num_outputs: Option<i64>,
) -> Result<Option<Vec<i64>>, MlxError> {
    if count == 0 || count > i32::MAX as usize {
        return Err("MLX Split: output count must be positive and fit int32".to_string());
    }
    if let Some(num_outputs) = num_outputs
        && (num_outputs <= 0 || num_outputs != count as i64 || sizes.is_some())
    {
        return Err(
            "MLX Split: num_outputs must match the output count and cannot accompany split sizes"
                .to_string(),
        );
    }
    if let Some(sizes) = sizes {
        if sizes.len() != count {
            return Err("MLX Split: split count must equal the output count".to_string());
        }
        let mut total = 0i64;
        for &size in sizes {
            if size < 0 {
                return Err("MLX Split: split sizes must be non-negative".to_string());
            }
            total = total
                .checked_add(size)
                .ok_or("MLX Split: split sizes sum overflows int64")?;
        }
        if extent.is_some_and(|extent| total != extent) {
            return Err("MLX Split: split sizes sum must equal the axis extent".to_string());
        }
        return Ok(Some(sizes.to_vec()));
    }
    let Some(extent) = extent else {
        return Ok(None);
    };
    let count = count as i64;
    let chunk = if num_outputs.is_some() {
        extent / count + i64::from(extent % count != 0)
    } else {
        if extent % count != 0 {
            return Err("MLX Split: equal split requires an evenly divisible axis".to_string());
        }
        extent / count
    };
    let last = extent - chunk * (count - 1);
    if last < 0 {
        return Err("MLX Split: num_outputs produces a negative final chunk".to_string());
    }
    let mut sizes = vec![chunk; count as usize];
    sizes[count as usize - 1] = last;
    Ok(Some(sizes))
}

pub(super) fn split_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let data = ctx.resolve(&n.inputs[0])?;
    let shape = ctx.shape_of(data);
    let rank = shape.len() as i64;
    let axis = int_attr(n, "axis", 0);
    if axis < -rank || axis >= rank {
        return Err(format!(
            "MLX Split: axis {axis} is out of range for rank {rank}"
        ));
    }
    let axis = norm_axis(axis, rank as i32);
    if present(n, 1) && ctx.tensor_shape(&n.inputs[1])?.len() != 1 {
        return Err("MLX Split: split sizes must have rank one".to_string());
    }
    let (have_sizes, sizes) = read_list_input(ctx, n, 1)?;
    let sizes = checked_split_sizes(
        Some(i64::from(shape[axis as usize])),
        n.outputs.len(),
        have_sizes.then_some(sizes.as_slice()),
        n.ints.get("num_outputs").copied(),
    )?
    .ok_or("MLX Split: unresolved split sizes")?;
    let mut indices = Vec::with_capacity(sizes.len() - 1);
    let mut acc = 0i32;
    for &size in &sizes[..sizes.len() - 1] {
        acc += size as i32;
        indices.push(acc);
    }
    let mut parts = VectorArray::new();
    let rc = unsafe {
        mlx::mlx_split_sections(
            parts.as_mut_ptr(),
            data,
            indices.as_ptr(),
            indices.len(),
            axis,
            ctx.stream(),
        )
    };
    if rc != 0 {
        return Err("MLX Split: mlx_split_sections failed".to_string());
    }
    if parts.size() != n.outputs.len() {
        return Err("MLX Split: backend returned an unexpected output count".to_string());
    }
    for (i, output) in n.outputs.iter().enumerate() {
        let part = ctx.keep(parts.get(i));
        // Split parts are zero-copy strided views; contiguous is deferred to the output boundary.
        ctx.bind(output, part);
    }
    Ok(())
}

/// See `misc::container_output_op`: the plugin-EP Compute ABI cannot assign a sequence to a fused
/// output slot, even though OrtApi can build a standalone sequence value.
pub(super) fn split_to_sequence_op(
    _ctx: &mut TranslationContext,
    _n: &NodeDesc,
) -> Result<(), MlxError> {
    Err(
        "MLX SplitToSequence: sequence output cannot cross the ORT 1.29 plugin EP boundary"
            .to_string(),
    )
}

pub(super) fn checked_tile_geometry(
    shape: &[i64],
    repeats_shape: &[i64],
    repeats: &[i64],
    dtype: mlx::mlx_dtype,
    symbolic: bool,
) -> Result<Vec<i64>, MlxError> {
    if repeats_shape.len() != 1 {
        return Err("MLX Tile: repeats must have rank one".to_string());
    }
    if repeats_shape[0] != repeats.len() as i64 || repeats.len() != shape.len() {
        return Err("MLX Tile: repeats length must equal data rank".to_string());
    }
    let output = shape
        .iter()
        .zip(repeats)
        .map(|(&extent, &repeat)| {
            if repeat < 0 {
                return Err("MLX Tile: repeats must be nonnegative".to_string());
            }
            if extent < 0 {
                return if symbolic {
                    Ok(if repeat == 0 { 0 } else { -1 })
                } else {
                    Err("MLX Tile: negative runtime extent".to_string())
                };
            }
            let output = extent
                .checked_mul(repeat)
                .ok_or("MLX Tile: output extent overflows int64")?;
            if output > i64::from(i32::MAX) {
                return Err("MLX Tile: output extent exceeds int32".to_string());
            }
            Ok(output)
        })
        .collect::<Result<Vec<_>, MlxError>>()?;
    if output.iter().all(|&extent| extent >= 0) {
        super::super::host_scan::layout(&output, dtype, "Tile output")?;
    }
    Ok(output)
}
