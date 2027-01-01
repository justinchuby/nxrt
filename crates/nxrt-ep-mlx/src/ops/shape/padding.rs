use super::*;

pub(super) fn tile_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    if ctx.native_attention_decode() && ctx.rope_dynamic() && !n.inputs[1].constant {
        // The token-at-a-time decoder repeats are [1, 1]. Keep this as graph data instead of
        // forcing a host read during the shapeless compiled trace.
        let data = ctx.resolve(&n.inputs[0])?;
        ctx.bind(&n.outputs[0], data);
        return Ok(());
    }
    if n.inputs[1].source != Src::Initializer && !n.inputs[1].constant && ctx.is_capturing() {
        return Err("MLX Tile: live repeats cannot be captured".to_string());
    }
    let shape = ctx.tensor_shape(&n.inputs[0])?;
    let repeats_shape = ctx.tensor_shape(&n.inputs[1])?;
    checked_tile_repeats_metadata(&repeats_shape, shape.len())?;
    let repeats_int64 = if n.inputs[1].source == Src::Intermediate {
        let repeats = ctx.resolve(&n.inputs[1])?;
        ctx.dtype_of(repeats) == mlx::mlx_dtype__MLX_INT64
    } else {
        ctx.raw_host(&n.inputs[1])?.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
    };
    if !repeats_int64 {
        return Err("MLX Tile: repeats must be int64".to_string());
    }
    let repeats = read_ints(ctx, n, 1)?;
    if repeats.len() as i64 != repeats_shape[0] {
        return Err("MLX Tile: repeats data length disagrees with metadata".to_string());
    }
    let dtype = mlx_dtype_from_onnx(n.outputs[0].otype);
    let output = checked_tile_geometry(&shape, &repeats_shape, &repeats, dtype, false)?;
    if output.contains(&0) {
        let output: Vec<_> = output
            .iter()
            .map(|&extent| dim_i32(extent))
            .collect::<Result<_, _>>()?;
        let result = ctx.zeros(&output, dtype)?;
        ctx.bind(&n.outputs[0], result);
        return Ok(());
    }
    super::super::host_scan::layout(&shape, dtype, "Tile input")?;
    let reps: Vec<i32> = repeats
        .iter()
        .map(|&repeat| dim_i32(repeat))
        .collect::<Result<_, _>>()?;
    let data = ctx.resolve(&n.inputs[0])?;
    if shape.is_empty() {
        ctx.bind(&n.outputs[0], data);
        return Ok(());
    }
    let r = ctx.emit(|res, s| unsafe { mlx::mlx_tile(res, data, reps.as_ptr(), reps.len(), s) })?;
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn checked_tile_repeats_metadata(
    shape: &[i64],
    data_rank: usize,
) -> Result<(), MlxError> {
    if shape.len() != 1 {
        return Err("MLX Tile: repeats must have rank one".to_string());
    }
    if usize::try_from(shape[0]).ok() != Some(data_rank) {
        return Err("MLX Tile: repeats length must equal data rank".to_string());
    }
    Ok(())
}

pub(super) struct PadGeometry {
    pub(super) axes: Vec<i32>,
    pub(super) output: Vec<i32>,
    pub(super) start: Vec<i32>,
    pub(super) stop: Vec<i32>,
    pub(super) low: Vec<i32>,
    pub(super) high: Vec<i32>,
    pub(super) empty_source: bool,
    pub(super) elements: usize,
}

pub(super) fn checked_pad_axes(
    rank: usize,
    axes: &[i64],
    pad_count: usize,
) -> Result<Vec<i32>, MlxError> {
    if axes.len().checked_mul(2) != Some(pad_count) {
        return Err("MLX Pad: pads length must be twice the axes length".to_string());
    }
    let rank = i32::try_from(rank).map_err(|_| "MLX Pad: rank exceeds native int32 geometry")?;
    let mut seen = vec![false; rank as usize];
    let mut normalized = Vec::with_capacity(axes.len());
    for &axis in axes {
        if axis < -i64::from(rank) || axis >= i64::from(rank) {
            return Err(format!(
                "MLX Pad: axis {axis} is out of range for rank {rank}"
            ));
        }
        let axis = norm_axis(axis, rank);
        if seen[axis as usize] {
            return Err(format!("MLX Pad: duplicate axis {axis}"));
        }
        seen[axis as usize] = true;
        normalized.push(axis);
    }
    Ok(normalized)
}

pub(super) fn checked_pad_geometry(
    shape: &[i64],
    axes: &[i64],
    pads: &[i64],
    mode: &str,
) -> Result<PadGeometry, MlxError> {
    if !matches!(mode, "constant" | "reflect" | "edge" | "wrap") {
        return Err(format!("MLX Pad: unsupported mode {mode:?}"));
    }
    let axes = checked_pad_axes(shape.len(), axes, pads.len())?;
    let axis_count = axes.len();
    let dimensions: Vec<i32> = shape
        .iter()
        .map(|&dimension| {
            if !(0..=i64::from(i32::MAX)).contains(&dimension) {
                return Err("MLX Pad: input dimensions must fit native int32 geometry".to_string());
            }
            Ok(dimension as i32)
        })
        .collect::<Result<_, _>>()?;
    let mut geometry = PadGeometry {
        axes,
        output: dimensions.clone(),
        start: vec![0; shape.len()],
        stop: dimensions,
        low: Vec::with_capacity(axis_count),
        high: Vec::with_capacity(axis_count),
        empty_source: shape.contains(&0),
        elements: 0,
    };
    for (i, &axis) in geometry.axes.iter().enumerate() {
        let axis = axis as usize;
        let extent = i128::from(shape[axis]);
        let before = i128::from(pads[i]);
        let after = i128::from(pads[i + geometry.axes.len()]);
        let output = extent + before + after;
        if !(0..=i128::from(i32::MAX)).contains(&output) {
            return Err("MLX Pad: output dimensions must fit native int32 geometry".to_string());
        }
        // Preserve the original-coordinate overlap even when removal exceeds an input edge.
        let start = (-before).clamp(0, extent);
        let stop = (extent + after).clamp(0, extent);
        let copied = (stop - start).max(0);
        if mode != "constant"
            && (extent - (-before).max(0) - (-after).max(0) < 0 || (copied == 0 && output != 0))
        {
            return Err(
                "MLX Pad: nonconstant padding requires a nonempty cropped axis".to_string(),
            );
        }
        geometry.output[axis] = output as i32;
        geometry.start[axis] = start as i32;
        geometry.stop[axis] = stop as i32;
        let low = before.clamp(0, output);
        geometry.low.push(low as i32);
        geometry.high.push((output - low - copied) as i32);
        geometry.empty_source |= copied == 0;
    }
    if !geometry.output.contains(&0) {
        geometry.elements = geometry
            .output
            .iter()
            .try_fold(1usize, |count, &dimension| {
                count
                    .checked_mul(dimension as usize)
                    .ok_or("MLX Pad: output element count overflows usize")
            })?;
    }
    Ok(geometry)
}

pub(super) fn pad_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let shape = ctx.tensor_shape(&n.inputs[0])?;
    let pads = {
        if ctx.tensor_shape(&n.inputs[1])?.len() != 1 {
            return Err("MLX Pad: pads must be a rank-one int64 tensor".to_string());
        }
        read_ints(ctx, n, 1)?
    };
    let axes = if present(n, 3) {
        if ctx.tensor_shape(&n.inputs[3])?.len() != 1 {
            return Err("MLX Pad: axes must be a rank-one integer tensor".to_string());
        }
        read_ints(ctx, n, 3)?
    } else {
        (0..shape.len() as i64).collect()
    };
    if present(n, 2) && !ctx.tensor_shape(&n.inputs[2])?.is_empty() {
        return Err("MLX Pad: constant_value must be a scalar".to_string());
    }
    let mode = n
        .strings
        .get("mode")
        .map(String::as_str)
        .unwrap_or("constant");
    let geometry = checked_pad_geometry(&shape, &axes, &pads, mode)?;
    let dt = mlx_dtype_from_onnx(n.outputs[0].otype);
    if geometry.output.contains(&0) {
        let result = ctx.zeros(&geometry.output, dt)?;
        ctx.bind(&n.outputs[0], result);
        return Ok(());
    }
    let pad_value = if mode == "constant" && present(n, 2) {
        ctx.resolve(&n.inputs[2])?
    } else {
        ctx.scalar_i64(0)
    };
    let pad_value = ctx.astype(pad_value, dt)?;
    geometry
        .elements
        .checked_mul(unsafe { mlx::mlx_array_itemsize(pad_value) })
        .ok_or("MLX Pad: output byte count overflows usize")?;
    if geometry.empty_source {
        let result = ctx.emit(|res, s| unsafe {
            mlx::mlx_broadcast_to(
                res,
                pad_value,
                geometry.output.as_ptr(),
                geometry.output.len(),
                s,
            )
        })?;
        ctx.bind(&n.outputs[0], result);
        return Ok(());
    }
    let data = ctx.resolve(&n.inputs[0])?;
    let data = if geometry.start.iter().any(|&start| start != 0)
        || geometry
            .stop
            .iter()
            .zip(&shape)
            .any(|(&stop, &extent)| i64::from(stop) != extent)
    {
        ctx.slice(data, &geometry.start, &geometry.stop)?
    } else {
        data
    };
    if geometry
        .low
        .iter()
        .chain(&geometry.high)
        .all(|&pad| pad == 0)
    {
        ctx.bind(&n.outputs[0], data);
        return Ok(());
    }
    let PadGeometry {
        axes: ax,
        low,
        high,
        ..
    } = geometry;
    let r = match mode {
        "constant" => ctx.emit(|res, s| unsafe {
            mlx::mlx_pad(
                res,
                data,
                ax.as_ptr(),
                ax.len(),
                low.as_ptr(),
                low.len(),
                high.as_ptr(),
                high.len(),
                pad_value,
                c"constant".as_ptr(),
                s,
            )
        })?,
        "reflect" => reflect_pad(ctx, data, &ax, &low, &high, pad_value)?,
        // MLX's built-in edge path aborts for multi-axis input and it has no wrap mode. Express
        // both through stable slice/broadcast/take primitives instead.
        "edge" => edge_pad(ctx, data, &ax, &low, &high)?,
        "wrap" => wrap_pad(ctx, data, &ax, &low, &high)?,
        mode => return Err(format!("Pad: unsupported mode {mode:?}")),
    };
    ctx.bind(&n.outputs[0], r);
    Ok(())
}

pub(super) fn reflect_pad(
    ctx: &mut TranslationContext,
    data: mlx::mlx_array,
    axes: &[i32],
    low: &[i32],
    high: &[i32],
    pad_value: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let mut result = data;
    for ((&axis, &before), &after) in axes.iter().zip(low).zip(high) {
        if before == 0 && after == 0 {
            continue;
        }
        let extent = ctx.dim(result, axis);
        if extent == 1 {
            let mut shape = ctx.shape_of(result);
            shape[axis as usize] = extent + before + after;
            result = ctx.emit(|res, s| unsafe {
                mlx::mlx_broadcast_to(res, result, shape.as_ptr(), shape.len(), s)
            })?;
        } else if before < extent && after < extent {
            result = ctx.emit(|res, s| unsafe {
                mlx::mlx_pad(
                    res,
                    result,
                    &axis,
                    1,
                    &before,
                    1,
                    &after,
                    1,
                    pad_value,
                    c"reflect".as_ptr(),
                    s,
                )
            })?;
        } else {
            let period = (extent - 1)
                .checked_mul(2)
                .ok_or("MLX Pad: reflection period exceeds native int32 indexing")?;
            let indices = ctx.arange(
                -f64::from(before),
                f64::from(extent + after),
                1.0,
                mlx::mlx_dtype__MLX_INT32,
            )?;
            let period = ctx.scalar_i32(period);
            let indices = ctx.binary(mlx::mlx_remainder, indices, period)?;
            let reflected = ctx.binary(mlx::mlx_subtract, period, indices)?;
            let indices = ctx.binary(mlx::mlx_minimum, indices, reflected)?;
            result =
                ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, result, indices, axis, s) })?;
        }
    }
    Ok(result)
}

pub(super) fn edge_pad(
    ctx: &mut TranslationContext,
    data: mlx::mlx_array,
    axes: &[i32],
    low: &[i32],
    high: &[i32],
) -> Result<mlx::mlx_array, MlxError> {
    let mut result = data;
    for ((&axis, &before), &after) in axes.iter().zip(low).zip(high) {
        if before > 0 {
            let shape = ctx.shape_of(result);
            let start = vec![0; shape.len()];
            let mut stop = shape.clone();
            stop[axis as usize] = 1;
            let first = ctx.slice(result, &start, &stop)?;
            let mut target = shape;
            target[axis as usize] = before;
            let first = ctx.emit(|res, s| unsafe {
                mlx::mlx_broadcast_to(res, first, target.as_ptr(), target.len(), s)
            })?;
            result = ctx.concat2(first, result, axis)?;
        }
        if after > 0 {
            let shape = ctx.shape_of(result);
            let mut start = vec![0; shape.len()];
            start[axis as usize] = shape[axis as usize] - 1;
            let last = ctx.slice(result, &start, &shape)?;
            let mut target = shape;
            target[axis as usize] = after;
            let last = ctx.emit(|res, s| unsafe {
                mlx::mlx_broadcast_to(res, last, target.as_ptr(), target.len(), s)
            })?;
            result = ctx.concat2(result, last, axis)?;
        }
    }
    Ok(result)
}

pub(super) fn wrap_pad(
    ctx: &mut TranslationContext,
    data: mlx::mlx_array,
    axes: &[i32],
    low: &[i32],
    high: &[i32],
) -> Result<mlx::mlx_array, MlxError> {
    let mut result = data;
    for ((&axis, &before), &after) in axes.iter().zip(low).zip(high) {
        let extent = ctx.dim(result, axis);
        let indices = ctx.arange(
            -(before as f64),
            (extent + after) as f64,
            1.0,
            mlx::mlx_dtype__MLX_INT32,
        )?;
        let extent = ctx.scalar_i32(extent);
        let indices = ctx.binary(mlx::mlx_remainder, indices, extent)?;
        result = ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, result, indices, axis, s) })?;
    }
    Ok(result)
}
