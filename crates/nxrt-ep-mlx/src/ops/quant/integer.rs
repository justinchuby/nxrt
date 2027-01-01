use super::*;

pub(super) fn matmul_integer_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let a0 = ctx.resolve(&n.inputs[0])?;
    let b0 = ctx.resolve(&n.inputs[1])?;
    let ashape = ctx.shape_of(a0);
    let bshape = ctx.shape_of(b0);
    if ashape.len() != 2 || bshape.len() != 2 || ashape[1] != bshape[0] {
        return Err(format!(
            "MatMulInteger: rank-2 operand shapes {ashape:?} and {bshape:?} must have matching inner dimensions; correct the inputs"
        ));
    }
    if ashape[1] > MAX_EXACT_ACCUM as i32 {
        let y = matmul_integer_large(ctx, n, a0, b0)?;
        ctx.bind(&n.outputs[0], y);
        return Ok(());
    }
    let (az, az_mode) = matmul_integer_zero(ctx, n, 2, ctx.dtype_of(a0), ashape[0])?;
    let (bz, bz_mode) = matmul_integer_zero(ctx, n, 3, ctx.dtype_of(b0), bshape[1])?;
    let mut a = ctx.astype(a0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let mut b = ctx.astype(b0, mlx::mlx_dtype__MLX_FLOAT32)?;

    if az_mode != 0 {
        let mut azp = ctx.astype(az, mlx::mlx_dtype__MLX_FLOAT32)?;
        if ctx.ndim(azp) == 1 {
            azp = ctx.expand_dims(azp, 1)?;
        }
        a = sub(ctx, a, azp)?;
    }
    if bz_mode != 0 {
        let mut bzp = ctx.astype(bz, mlx::mlx_dtype__MLX_FLOAT32)?;
        if ctx.ndim(bzp) == 1 {
            bzp = ctx.expand_dims(bzp, 0)?;
        }
        b = sub(ctx, b, bzp)?;
    }

    let y = ctx.binary(mlx::mlx_matmul, a, b)?;
    let yr = round_e(ctx, y)?;
    let out = ctx.astype(yr, mlx::mlx_dtype__MLX_INT32)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- conv NCHW<->NHWC transforms (mlx convs are channels-last) ----------------------------------

pub(super) fn to_channels_last(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    spatial_rank: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let t = if spatial_rank == 1 {
        ctx.transpose(x, &[0, 2, 1])?
    } else {
        ctx.transpose(x, &[0, 2, 3, 1])?
    };
    ctx.contiguous(t)
}

pub(super) fn from_channels_last(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    spatial_rank: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let t = if spatial_rank == 1 {
        ctx.transpose(x, &[0, 2, 1])?
    } else {
        ctx.transpose(x, &[0, 3, 1, 2])?
    };
    ctx.contiguous(t)
}

pub(super) fn weight_to_channels_last(
    ctx: &mut TranslationContext,
    w: mlx::mlx_array,
    spatial_rank: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let t = if spatial_rank == 1 {
        ctx.transpose(w, &[0, 2, 1])?
    } else {
        ctx.transpose(w, &[0, 2, 3, 1])?
    };
    ctx.contiguous(t)
}

pub(super) fn attr_or(n: &NodeDesc, name: &str, size: usize, value: i64) -> Vec<i64> {
    match n.int_arrays.get(name) {
        Some(v) if !v.is_empty() => v.clone(),
        _ => vec![value; size],
    }
}

/// Centered fp32 conv of an integer x/w pair: subtract zero points, widen, transform to channels-last,
/// conv, transform back to NCHW. `x_zp` is per-tensor scalar; `w_zp` is scalar or per-output-channel.
#[allow(clippy::too_many_arguments)]
pub(super) fn centered_conv(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    x: mlx::mlx_array,
    w: mlx::mlx_array,
    has_x_zp: bool,
    x_zp: mlx::mlx_array,
    has_w_zp: bool,
    w_zp: mlx::mlx_array,
    spatial_rank: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let mut x = ctx.astype(x, mlx::mlx_dtype__MLX_FLOAT32)?;
    let mut w = ctx.astype(w, mlx::mlx_dtype__MLX_FLOAT32)?;
    if has_x_zp {
        let xz = ctx.astype(x_zp, mlx::mlx_dtype__MLX_FLOAT32)?;
        x = sub(ctx, x, xz)?;
    }
    if has_w_zp {
        let wrank = ctx.shape_of(w).len();
        let wz = ctx.astype(w_zp, mlx::mlx_dtype__MLX_FLOAT32)?;
        let wz = align_per_axis(ctx, wz, wrank, 0)?; // per-output-channel = weight axis 0
        w = sub(ctx, w, wz)?;
    }

    let strides = attr_or(n, "strides", spatial_rank, 1);
    let pads = attr_or(n, "pads", 2 * spatial_rank, 0);
    let dilations = attr_or(n, "dilations", spatial_rank, 1);
    let group = n.ints.get("group").copied().unwrap_or(1) as i32;

    let xl = to_channels_last(ctx, x, spatial_rank)?;
    let wl = weight_to_channels_last(ctx, w, spatial_rank)?;
    let out = if spatial_rank == 1 {
        ctx.emit(|res, s| unsafe {
            mlx::mlx_conv1d(
                res,
                xl,
                wl,
                strides[0] as i32,
                pads[0] as i32,
                dilations[0] as i32,
                group,
                s,
            )
        })?
    } else {
        ctx.emit(|res, s| unsafe {
            mlx::mlx_conv2d(
                res,
                xl,
                wl,
                strides[0] as i32,
                strides[1] as i32,
                pads[0] as i32,
                pads[1] as i32,
                dilations[0] as i32,
                dilations[1] as i32,
                group,
                s,
            )
        })?
    };
    from_channels_last(ctx, out, spatial_rank)
}

// ---- ConvInteger --------------------------------------------------------------------------------

pub(super) fn conv_integer_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let w = ctx.resolve(&n.inputs[1])?;
    let spatial_rank = ctx.shape_of(x).len() - 2;

    let has_x_zp = present(n, 2);
    let has_w_zp = present(n, 3);
    let x_zp = if has_x_zp {
        ctx.resolve(&n.inputs[2])?
    } else {
        x
    };
    let w_zp = if has_w_zp {
        ctx.resolve(&n.inputs[3])?
    } else {
        w
    };

    let out = centered_conv(ctx, n, x, w, has_x_zp, x_zp, has_w_zp, w_zp, spatial_rank)?;
    let r = round_e(ctx, out)?;
    let out = ctx.astype(r, mlx::mlx_dtype__MLX_INT32)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- QLinearMatMul ------------------------------------------------------------------------------
//
// The dequant->matmul->requantize intermediate stays fp32 on purpose. Although the final output is
// requantized to int8/uint8 (so an fp16 intermediate looked near-free), the matmul here accumulates
// the UN-scaled centered integers: each product is O(2^8 * 2^8) and summed over K, the accumulator
// routinely exceeds the fp16 max (65504) — even at K=16 full-range int8 inputs overflow to inf,
// which then corrupts the requantized output. Measured: fp16 here is unsafe, so we keep fp32.

pub(super) fn qlinear_matmul_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let a0 = ctx.resolve(&n.inputs[0])?;
    let mut a = ctx.astype(a0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let asc0 = ctx.resolve(&n.inputs[1])?;
    let mut a_scale = ctx.astype(asc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let b0 = ctx.resolve(&n.inputs[3])?;
    let mut b = ctx.astype(b0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let bsc0 = ctx.resolve(&n.inputs[4])?;
    let mut b_scale = ctx.astype(bsc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let ysc0 = ctx.resolve(&n.inputs[6])?;
    let mut y_scale = ctx.astype(ysc0, mlx::mlx_dtype__MLX_FLOAT32)?;

    if present(n, 2) {
        let z0 = ctx.resolve(&n.inputs[2])?;
        let mut azp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let sz = ctx.size_of(azp);
        if sz > 1 {
            azp = ctx.reshape(azp, &[sz as i32, 1])?;
        }
        a = sub(ctx, a, azp)?;
    }
    if present(n, 5) {
        let z0 = ctx.resolve(&n.inputs[5])?;
        let mut bzp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let sz = ctx.size_of(bzp);
        if sz > 1 {
            bzp = ctx.reshape(bzp, &[1, sz as i32])?;
        }
        b = sub(ctx, b, bzp)?;
    }

    let acc = ctx.binary(mlx::mlx_matmul, a, b)?;

    let sz = ctx.size_of(a_scale);
    if sz > 1 {
        a_scale = ctx.reshape(a_scale, &[sz as i32, 1])?;
    }
    let sz = ctx.size_of(b_scale);
    if sz > 1 {
        b_scale = ctx.reshape(b_scale, &[1, sz as i32])?;
    }
    let sz = ctx.size_of(y_scale);
    if sz > 1 {
        y_scale = ctx.reshape(y_scale, &[1, sz as i32])?;
    }

    let m1 = mul(ctx, acc, a_scale)?;
    let m2 = mul(ctx, m1, b_scale)?;
    let scaled = div(ctx, m2, y_scale)?;
    let mut q = round_e(ctx, scaled)?;
    if present(n, 7) {
        let z0 = ctx.resolve(&n.inputs[7])?;
        let mut yzp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let sz = ctx.size_of(yzp);
        if sz > 1 {
            yzp = ctx.reshape(yzp, &[1, sz as i32])?;
        }
        q = add(ctx, q, yzp)?;
    }

    let (lo, hi, dt) = range_for(n.outputs[0].otype).ok_or("QLinearMatMul: bad output dtype")?;
    let flo = f32(ctx, lo);
    let fhi = f32(ctx, hi);
    let q = clip(ctx, q, flo, fhi)?;
    let out = ctx.astype(q, dt)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- QLinearConv --------------------------------------------------------------------------------
//
// Like QLinearMatMul, the conv intermediate stays fp32: the un-scaled centered-integer accumulation
// over the receptive field overflows the fp16 range (see the QLinearMatMul note), so fp16 is unsafe
// despite the int8/uint8 requantized output.

pub(super) fn qlinear_conv_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let x = ctx.resolve(&n.inputs[0])?;
    let xsc0 = ctx.resolve(&n.inputs[1])?;
    let x_scale = ctx.astype(xsc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let w = ctx.resolve(&n.inputs[3])?;
    let wsc0 = ctx.resolve(&n.inputs[4])?;
    let w_scale = ctx.astype(wsc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let ysc0 = ctx.resolve(&n.inputs[6])?;
    let y_scale = ctx.astype(ysc0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let spatial_rank = ctx.shape_of(x).len() - 2;

    let has_x_zp = present(n, 2);
    let has_w_zp = present(n, 5);
    let x_zp = if has_x_zp {
        ctx.resolve(&n.inputs[2])?
    } else {
        x
    };
    let w_zp = if has_w_zp {
        ctx.resolve(&n.inputs[5])?
    } else {
        w
    };

    let mut acc = centered_conv(ctx, n, x, w, has_x_zp, x_zp, has_w_zp, w_zp, spatial_rank)?;
    let out_rank = ctx.shape_of(acc).len();

    if present(n, 8) {
        let b0 = ctx.resolve(&n.inputs[8])?;
        let bias = ctx.astype(b0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let bias = align_per_axis(ctx, bias, out_rank, 1)?;
        acc = add(ctx, acc, bias)?;
    }

    let xw = mul(ctx, x_scale, w_scale)?;
    let mult = div(ctx, xw, y_scale)?;
    let mult = align_per_axis(ctx, mult, out_rank, 1)?;
    let scaled = mul(ctx, acc, mult)?;
    let mut q = round_e(ctx, scaled)?;
    if present(n, 7) {
        let z0 = ctx.resolve(&n.inputs[7])?;
        let yzp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let yzp = align_per_axis(ctx, yzp, out_rank, 1)?;
        q = add(ctx, q, yzp)?;
    }

    let (lo, hi, dt) = range_for(n.outputs[0].otype).ok_or("QLinearConv: bad output dtype")?;
    let flo = f32(ctx, lo);
    let fhi = f32(ctx, hi);
    let q = clip(ctx, q, flo, fhi)?;
    let out = ctx.astype(q, dt)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- claim predicates ---------------------------------------------------------------------------

pub(super) const MAX_EXACT_ACCUM: i64 = 256;

// Worst-case centered operands are each in [-255, 255].
pub(super) const MAX_INT32_ACCUM: i64 = i32::MAX as i64 / (255 * 255);

pub(super) fn is_uint8(t: ort::ONNXTensorElementDataType) -> bool {
    t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
}

pub(super) fn is_float(t: ort::ONNXTensorElementDataType) -> bool {
    mlx_float_dtype(t).is_some()
}

pub(super) fn is_int8or(t: ort::ONNXTensorElementDataType) -> bool {
    t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
}

pub(super) fn is_quant_output(t: ort::ONNXTensorElementDataType) -> bool {
    t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
        || t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
        || t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16
        || t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16
}

pub(super) fn is_dequant_input(t: ort::ONNXTensorElementDataType) -> bool {
    is_quant_output(t)
        || packed4_signed(t).is_some()
        || super::super::float8::Format::from_onnx(t).is_some()
        || t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
}

pub(super) fn block_shape_ok(data: &[i64], param: &[i64], axis: usize, block_size: i64) -> bool {
    if block_size <= 0
        || axis >= data.len()
        || data.len() != param.len()
        || data.iter().any(|&d| d <= 0)
    {
        return false;
    }
    if data
        .iter()
        .zip(param)
        .enumerate()
        .any(|(i, (&d, &p))| p <= 0 || (i != axis && p != d))
    {
        return false;
    }
    let d = data[axis];
    let scales = param[axis];
    scales
        .checked_mul(block_size)
        .is_some_and(|upper| d <= upper)
        && (scales - 1)
            .checked_mul(block_size)
            .is_some_and(|lower| lower < d)
}

pub(super) fn quant_param_shape_ok(
    data: &[i64],
    param: &[i64],
    axis: usize,
    block_size: i64,
) -> bool {
    match block_size {
        0 => {
            param.is_empty()
                || param == [1]
                || (!data.is_empty()
                    && param.len() == 1
                    && (param[0] == data[axis] || param[0] < 0 || data[axis] < 0))
        }
        _ => block_shape_ok(data, param, axis, block_size),
    }
}

pub(super) fn claim_quant_axis(rank: usize, axis: i64, param_shape: &[i64]) -> Option<usize> {
    if param_shape.is_empty() || param_shape == [1] {
        // Axis is irrelevant for per-tensor quantization, including scalar data.
        Some(0)
    } else {
        quant_axis(rank, axis)
    }
}

pub(super) fn output_dtype_matches(
    node: &NodeView,
    actual: ort::ONNXTensorElementDataType,
) -> bool {
    let requested = node.int_attr("output_dtype", 0);
    requested == 0 || requested == actual as i64
}

pub(super) const QUANT_BLOCKED_SHAPE_REASON: &str = "blocked quantization expands scale blocks with static geometry that lacks Primitive::output_shapes";

pub(super) fn quantize_linear_compile_shape_safety(
    node: &NodeView,
) -> crate::registry::CompileShapeSafety {
    if node
        .output_info(0)
        .is_some_and(|out| super::super::float8::Format::from_onnx(out.dtype).is_some())
    {
        CompileShapeSafety::EagerOnly {
            reason: "FP8 quantization produces byte payloads with device-specialized geometry",
        }
    } else if node.int_attr("block_size", 0) != 0 {
        crate::registry::CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_BLOCKED_SHAPE_REASON,
        }
    } else {
        crate::registry::CompileShapeSafety::Shapeless
    }
}

pub(super) fn dequantize_linear_compile_shape_safety(
    node: &NodeView,
) -> crate::registry::CompileShapeSafety {
    if node
        .input_info(0)
        .is_some_and(|info| packed4_signed(info.dtype).is_some())
    {
        CompileShapeSafety::EagerOnly {
            reason: "packed Q/DQ keeps logical ONNX metadata separate from byte storage",
        }
    } else if node
        .input_info(0)
        .is_some_and(|info| super::super::float8::Format::from_onnx(info.dtype).is_some())
    {
        CompileShapeSafety::EagerOnly {
            reason: "FP8 DQ transports bit patterns that MLX cannot represent as a tensor dtype",
        }
    } else {
        quantize_linear_compile_shape_safety(node)
    }
}

/// A zero-point / scale parameter is claimable when absent, or present with dtype `want` and shape
/// scalar or 1-D of length `axis_len` (per-axis). `axis_len < 0` disables per-axis (scalar only).
pub(super) fn param_ok(
    node: &NodeView,
    i: usize,
    want: ort::ONNXTensorElementDataType,
    axis_len: i64,
) -> bool {
    if !node.input_present(i) {
        return true;
    }
    let info = match node.input_info(i) {
        Some(x) => x,
        None => return false,
    };
    if info.dtype != want {
        return false;
    }
    if info.shape.is_empty() || (info.shape.len() == 1 && info.shape[0] == 1) {
        return true;
    }
    axis_len >= 0 && info.shape.len() == 1 && info.shape[0] == axis_len
}

pub(super) fn static_positive(shape: &[i64]) -> bool {
    !shape.is_empty() && shape.iter().all(|&d| d > 0)
}

pub(super) const QUANT_GEOMETRY_SHAPE_REASON: &str =
    "static quantized geometry unavailable; shapeless compile denied conservatively";
