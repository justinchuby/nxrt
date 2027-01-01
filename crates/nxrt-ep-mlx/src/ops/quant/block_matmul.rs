use super::*;

pub(super) fn block_quant_matmul(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    weight: mlx::mlx_array,
    bias_index: usize,
) -> Result<(), MlxError> {
    let a = ctx.resolve(&n.inputs[0])?;
    let act_dtype = ctx.dtype_of(a);
    let weight = ctx.astype(weight, act_dtype)?;
    let weight_t = ctx.transpose(weight, &[1, 0])?;
    let mut y = ctx.binary(mlx::mlx_matmul, a, weight_t)?;
    if present(n, bias_index) {
        let bias = ctx.resolve(&n.inputs[bias_index])?;
        y = add(ctx, y, bias)?;
    }
    ctx.bind(&n.outputs[0], y);
    Ok(())
}

pub(super) fn matmul_block_quantized_fp4_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let a = ctx.resolve(&n.inputs[0])?;
    let k = ctx.shape_of(a).last().copied().unwrap_or(0);
    let packed_weight = ctx.resolve(&n.inputs[1])?;
    let nrows = ctx.shape_of(packed_weight)[0];
    let block = n.ints.get("block_size").copied().unwrap_or(16) as i32;
    let nblocks = (k + block - 1) / block;

    let packed = ctx.raw_host(&n.inputs[1])?;
    let raw = unsafe { std::slice::from_raw_parts(packed.data as *const u8, packed.count) };
    let mut decoded = Vec::with_capacity((nrows * k) as usize);
    for &byte in raw {
        decoded.push(e2m1_to_f32(byte & 0x0f));
        decoded.push(e2m1_to_f32(byte >> 4));
    }
    decoded.truncate((nrows * k) as usize);
    let base_array = Array::from_data(
        decoded.as_ptr() as *const c_void,
        &[nrows, k],
        mlx::mlx_dtype__MLX_FLOAT32,
    );
    base_array.eval();
    let base = ctx.keep(base_array);
    let scales = constant_u8_as_f32(
        ctx,
        &n.inputs[2],
        &[nrows, nblocks],
        e4m3fn_to_f32,
        "fp4-block-scales",
    )?;
    let scales = broadcast_blocks(ctx, scales, nrows, nblocks, block)?;
    let scales = trim_block_values(ctx, scales, nrows, k)?;
    let global = ctx.resolve(&n.inputs[3])?;
    let weight = mul(ctx, base, scales)?;
    let weight = mul(ctx, weight, global)?;
    block_quant_matmul(ctx, n, weight, 5)
}

pub(super) fn fp8_quantize_dequantize_activation(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    scale: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let a = ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT32)?;
    let scale = ctx.astype(scale, mlx::mlx_dtype__MLX_FLOAT32)?;
    let zero = f32(ctx, 0.0);
    let nonzero = ctx.binary(mlx::mlx_not_equal, scale, zero)?;
    let one = f32(ctx, 1.0);
    let inv = div(ctx, one, scale)?;
    let inv = ctx.emit(|res, s| unsafe { mlx::mlx_where(res, nonzero, inv, zero, s) })?;
    let q = mul(ctx, a, inv)?;
    if crate::mlx::metal::is_gpu(ctx)? {
        let bits = super::super::float8::quantize_e4m3(ctx, q)?;
        let q = super::super::float8::decode(ctx, bits, super::super::float8::Format::E4M3Fn)?;
        return mul(ctx, q, scale);
    }
    let abs = ctx.unary(mlx::mlx_abs, q)?;
    let min_normal = f32(ctx, 2.0f32.powi(-6));
    let subnormal = ctx.binary(mlx::mlx_less, abs, min_normal)?;
    let exponent = ctx.unary(mlx::mlx_log2, abs)?;
    let exponent = ctx.unary(mlx::mlx_floor, exponent)?;
    let three = f32(ctx, 3.0);
    let exponent = sub(ctx, exponent, three)?;
    let two = f32(ctx, 2.0);
    let normal_step = ctx.binary(mlx::mlx_power, two, exponent)?;
    let subnormal_step = f32(ctx, 2.0f32.powi(-9));
    let step = ctx
        .emit(|res, s| unsafe { mlx::mlx_where(res, subnormal, subnormal_step, normal_step, s) })?;
    let scaled = div(ctx, abs, step)?;
    let rounded = round_e(ctx, scaled)?;
    let rounded = mul(ctx, rounded, step)?;
    let max_fp8 = f32(ctx, 448.0);
    let rounded = clip(ctx, rounded, zero, max_fp8)?;
    let negative = ctx.binary(mlx::mlx_less, q, zero)?;
    let neg_rounded = ctx.unary(mlx::mlx_negative, rounded)?;
    let q = ctx.emit(|res, s| unsafe { mlx::mlx_where(res, negative, neg_rounded, rounded, s) })?;
    mul(ctx, q, scale)
}

pub(super) fn matmul_block_quantized_fp8_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let mut a = ctx.resolve(&n.inputs[0])?;
    let act_dtype = ctx.dtype_of(a);
    if present(n, 3) {
        let scale = ctx.resolve(&n.inputs[3])?;
        a = fp8_quantize_dequantize_activation(ctx, a, scale)?;
        a = ctx.astype(a, act_dtype)?;
    }
    if super::super::qdq::block_fp8(ctx, n, a)? {
        return Ok(());
    }
    let b_host = ctx.raw_host(&n.inputs[1])?;
    let nrows = i32::try_from(b_host.shape[0]).map_err(|_| "FP8 weight N exceeds i32")?;
    let k = i32::try_from(b_host.shape[1]).map_err(|_| "FP8 weight K exceeds i32")?;
    let block = n.ints.get("block_size").copied().unwrap_or(128) as i32;
    let nblocks = (k + block - 1) / block;
    let base = constant_u8_as_f32(ctx, &n.inputs[1], &[nrows, k], e4m3fn_to_f32, "fp8-weight")?;
    let scales = ctx.resolve(&n.inputs[2])?;
    let scales = ctx.reshape(scales, &[nrows, nblocks])?;
    let scales = broadcast_blocks(ctx, scales, nrows, nblocks, block)?;
    let scales = trim_block_values(ctx, scales, nrows, k)?;
    let weight = mul(ctx, base, scales)?;
    let act_dtype = ctx.dtype_of(a);
    let weight = ctx.astype(weight, act_dtype)?;
    let weight_t = ctx.transpose(weight, &[1, 0])?;
    let mut y = ctx.binary(mlx::mlx_matmul, a, weight_t)?;
    if present(n, 4) {
        let bias = ctx.resolve(&n.inputs[4])?;
        y = add(ctx, y, bias)?;
    }
    ctx.bind(&n.outputs[0], y);
    Ok(())
}

pub(super) fn block_quant_matmul_claim(node: &NodeView, fp4: bool) -> ClaimResult {
    let expected_inputs = if fp4 { 6 } else { 5 };
    require!(
        node.num_inputs() <= expected_inputs && node.num_outputs() == 1,
        "invalid block-quantized MatMul arity"
    );
    let (a, b, scale, out) = match (
        node.input_info(0),
        node.input_info(1),
        node.input_info(2),
        node.output_info(0),
    ) {
        (Some(a), Some(b), Some(scale), Some(out)) => (a, b, scale, out),
        _ => deny!("block-quantized MatMul requires typed tensors"),
    };
    let f16 = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    let bf16 = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    require!(
        matches!(a.dtype, t if t == f16 || t == bf16) && out.dtype == a.dtype,
        "activation/output must share fp16 or bf16 dtype"
    );
    require!(
        !a.shape.is_empty()
            && b.shape.len() == 2
            && a.shape.iter().all(|&d| d > 0)
            && b.shape.iter().all(|&d| d > 0),
        "activation and weight require static positive shapes"
    );
    let block = node.int_attr("block_size", if fp4 { 16 } else { 128 });
    require!(block > 0, "block_size must be positive");
    let k = *a.shape.last().unwrap();
    let logical_k = if fp4 { b.shape[1] * 2 } else { b.shape[1] };
    require!(k == logical_k, "activation and weight K dimensions differ");
    let nblocks = (k + block - 1) / block;
    require!(
        scale.shape == [b.shape[0], nblocks],
        "block scale shape must be [N,ceil(K/block_size)]"
    );
    require!(
        node.is_constant_initializer(1),
        "quantized weight must be a constant initializer"
    );
    let uint8 = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    let float = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if fp4 {
        require!(
            b.dtype == uint8 && scale.dtype == uint8 && node.is_constant_initializer(2),
            "FP4 weight and raw E4M3 scales must be constant uint8 initializers"
        );
        require!(
            node.input_info(3)
                .is_some_and(|v| v.dtype == float && v.shape.iter().product::<i64>() == 1),
            "weight_scale_2 must be scalar fp32"
        );
        if node.input_present(4) {
            require!(
                node.input_info(4)
                    .is_some_and(|v| v.dtype == float && v.shape.iter().product::<i64>() == 1),
                "input_scale must be scalar fp32"
            );
        }
        if node.input_present(5) {
            require!(
                node.input_info(5)
                    .is_some_and(|v| v.dtype == a.dtype && v.shape == [b.shape[0]]),
                "bias must be [N] in activation dtype"
            );
        }
    } else {
        let fp8 = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN;
        require!(
            b.dtype == fp8 && scale.dtype == float,
            "FP8 weight must be float8e4m3fn and b_scale fp32"
        );
        if node.input_present(3) {
            require!(
                node.input_info(3)
                    .is_some_and(|v| v.dtype == float && v.shape.iter().product::<i64>() == 1),
                "a_scale must be scalar fp32"
            );
        }
        if node.input_present(4) {
            require!(
                node.input_info(4)
                    .is_some_and(|v| v.dtype == a.dtype && v.shape == [b.shape[0]]),
                "bias must be [N] in activation dtype"
            );
        }
    }
    Ok(())
}

pub(super) fn matmul_block_quantized_fp4_claim(node: &NodeView) -> ClaimResult {
    block_quant_matmul_claim(node, true)
}

pub(super) fn matmul_block_quantized_fp8_claim(node: &NodeView) -> ClaimResult {
    block_quant_matmul_claim(node, false)
}

pub(super) fn explicit_fp16_qmm_enabled() -> bool {
    std::env::var_os("ONNXRUNTIME_EP_MLX_BF16_QMM_FP16")
        .map(|value| value != "0" && !value.is_empty())
        .unwrap_or(true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn explicit_fp16_qmm_eligible(
    ctx: &TranslationContext,
    out_ndim: usize,
    m: i32,
    block: i64,
    bits: i64,
    x_dtype: mlx::mlx_dtype,
    scales_dtype: mlx::mlx_dtype,
    biases_dtype: mlx::mlx_dtype,
    w_dtype: mlx::mlx_dtype,
) -> bool {
    explicit_fp16_qmm_enabled()
        && ctx.shape_keyed_compile()
        && matches!(block, 32 | 64 | 128)
        && matches!(bits, 4 | 8)
        && out_ndim >= 2
        && m >= 32
        && x_dtype == mlx::mlx_dtype__MLX_BFLOAT16
        && scales_dtype == mlx::mlx_dtype__MLX_BFLOAT16
        && biases_dtype == mlx::mlx_dtype__MLX_BFLOAT16
        && w_dtype == mlx::mlx_dtype__MLX_UINT32
}

pub(in super::super) fn quantized_matmul(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    w: mlx::mlx_array,
    scales: mlx::mlx_array,
    biases: mlx::mlx_array,
    quantization: [i64; 2],
    transpose: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let [block, bits] = quantization;
    let group_size = mlx::mlx_optional_int_ {
        value: block as i32,
        has_value: true,
    };
    let bit_width = mlx::mlx_optional_int_ {
        value: bits as i32,
        has_value: true,
    };
    ctx.emit(|res, stream| unsafe {
        mlx::mlx_quantized_matmul(
            res,
            x,
            w,
            scales,
            biases,
            transpose,
            group_size,
            bit_width,
            c"affine".as_ptr(),
            stream,
        )
    })
}

pub(super) fn pad_last_dim(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    amount: i32,
    dt: mlx::mlx_dtype,
) -> Result<mlx::mlx_array, MlxError> {
    if amount == 0 {
        return Ok(a);
    }
    let zero = f32(ctx, 0.0);
    let zero = ctx.astype(zero, dt)?;
    let axis = [1i32];
    let low = [0i32];
    let high = [amount];
    ctx.emit(|res, stream| unsafe {
        mlx::mlx_pad(
            res,
            a,
            axis.as_ptr(),
            axis.len(),
            low.as_ptr(),
            low.len(),
            high.as_ptr(),
            high.len(),
            zero,
            c"constant".as_ptr(),
            stream,
        )
    })
}
