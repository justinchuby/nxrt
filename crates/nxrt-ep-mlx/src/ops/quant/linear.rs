use super::*;

// ---- QuantizeLinear -----------------------------------------------------------------------------

pub(super) fn quantize_linear_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let x0 = ctx.resolve(&n.inputs[0])?;
    let s0 = ctx.resolve(&n.inputs[1])?;
    let data_shape = ctx.shape_of(x0);
    let axis = node_quant_axis(n, data_shape.len(), ctx.size_of(s0) == 1)?;
    let precision = quant_precision(ctx, n, s0)?;
    let x = ctx.astype(x0, precision)?;
    let scale = ctx.astype(s0, precision)?;
    let scale = align_quant_param(
        ctx,
        scale,
        &data_shape,
        axis,
        n.ints.get("block_size").copied().unwrap_or(0),
    )?;
    let d = div(ctx, x, scale)?;
    if super::super::float8::Format::from_onnx(n.outputs[0].otype).is_some() {
        let bits = super::super::float8::quantize_e4m3(ctx, d)?;
        ctx.bind(&n.outputs[0], bits);
        return Ok(());
    }
    let q = round_e(ctx, d)?;
    let mut q = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32)?;
    if present(n, 2) {
        let z0 = ctx.resolve(&n.inputs[2])?;
        if ctx.shape_of(z0) != ctx.shape_of(s0) {
            return Err("Q/DQ: scale and zero_point shapes must match".to_string());
        }
        let zp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let zp = align_quant_param(
            ctx,
            zp,
            &data_shape,
            axis,
            n.ints.get("block_size").copied().unwrap_or(0),
        )?;
        q = add(ctx, q, zp)?;
    }
    let (lo, hi, dt) = range_for(n.outputs[0].otype).ok_or("QuantizeLinear: bad output dtype")?;
    let flo = f32(ctx, lo);
    let fhi = f32(ctx, hi);
    let q = clip(ctx, q, flo, fhi)?;
    let out = ctx.astype(q, dt)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

// ---- DequantizeLinear ---------------------------------------------------------------------------

pub(super) fn dequantize_linear_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    validate_packed_dq(ctx, n)?;
    let x0 = dequant_input(ctx, &n.inputs[0])?;
    let mut x = ctx.astype(x0, mlx::mlx_dtype__MLX_FLOAT32)?;
    let s0 = ctx.resolve(&n.inputs[1])?;
    let data_shape = ctx.shape_of(x);
    let axis = node_quant_axis(n, data_shape.len(), ctx.size_of(s0) == 1)?;
    let output_dtype = mlx_float_dtype(n.outputs[0].otype).ok_or_else(|| {
        "DequantizeLinear: output must be float32, float16, or bfloat16".to_string()
    })?;
    let scale = ctx.astype(s0, output_dtype)?;

    if present(n, 2) {
        let z0 = dequant_input(ctx, &n.inputs[2])?;
        if ctx.shape_of(z0) != ctx.shape_of(s0) {
            return Err("Q/DQ: scale and zero_point shapes must match".to_string());
        }
        let zp = ctx.astype(z0, mlx::mlx_dtype__MLX_FLOAT32)?;
        let zp = align_quant_param(
            ctx,
            zp,
            &data_shape,
            axis,
            n.ints.get("block_size").copied().unwrap_or(0),
        )?;
        x = sub(ctx, x, zp)?;
    }
    let scale = align_quant_param(
        ctx,
        scale,
        &data_shape,
        axis,
        n.ints.get("block_size").copied().unwrap_or(0),
    )?;
    let x = ctx.astype(x, output_dtype)?;
    let out = mul(ctx, x, scale)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

pub(in super::super) fn validate_packed_dq(
    ctx: &mut TranslationContext,
    node: &NodeDesc,
) -> Result<(), MlxError> {
    let Some(data) = ctx.packed4_host(&node.inputs[0])? else {
        return Ok(());
    };
    let scale = ctx.tensor_shape(&node.inputs[1])?;
    let block = node.ints.get("block_size").copied().unwrap_or(0);
    let axis = claim_quant_axis(
        data.shape.len(),
        node.ints.get("axis").copied().unwrap_or(1),
        &scale,
    )
    .ok_or("DequantizeLinear: packed input axis is outside its logical rank")?;
    if !quant_param_shape_ok(&data.shape, &scale, axis, block) {
        return Err("DequantizeLinear: invalid packed scale/axis/block geometry".into());
    }
    if present(node, 2) {
        let zero = ctx.raw_host(&node.inputs[2])?;
        if zero.dtype != data.dtype || zero.shape != scale {
            return Err(
                "DequantizeLinear: packed zero point must match input type and scale shape".into(),
            );
        }
    }
    Ok(())
}

pub(super) fn dequant_input(
    ctx: &mut TranslationContext,
    input: &crate::engine::TensorRef,
) -> Result<mlx::mlx_array, MlxError> {
    let Some(packed) = ctx.resolve_packed4(input)? else {
        if let Some((bits, format)) = ctx.resolve_float8(input)? {
            return super::super::float8::decode(ctx, bits, format);
        }
        return ctx.resolve(input);
    };
    let count = if packed.shape.contains(&0) {
        0
    } else {
        packed.shape.iter().map(|&d| i64::from(d)).product::<i64>()
    };
    if count == 0 {
        return ctx.zeros(&packed.shape, mlx::mlx_dtype__MLX_INT32);
    }
    let bytes = ctx.size_of(packed.data) as i32;
    let storage = ctx.reshape(packed.data, &[1, bytes])?;
    let values = unpack_nibbles(ctx, storage)?;
    let values = ctx.reshape(values, &[bytes * 2])?;
    let values = ctx.slice(values, &[0], &[count as i32])?;
    let mut values = ctx.astype(values, mlx::mlx_dtype__MLX_INT32)?;
    if packed.signed {
        let eight = ctx.scalar_i32(8);
        values = ctx.binary(mlx::mlx_bitwise_xor, values, eight)?;
        values = sub(ctx, values, eight)?;
    }
    ctx.reshape(values, &packed.shape)
}

// ---- DynamicQuantizeLinear ----------------------------------------------------------------------

pub(super) fn dynamic_quantize_linear_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let x0 = ctx.resolve(&n.inputs[0])?;
    let x = ctx.astype(x0, mlx::mlx_dtype__MLX_FLOAT32)?;

    let zero = f32(ctx, 0.0);
    let rmax = reduce_max(ctx, x)?;
    let xmax = ctx.binary(mlx::mlx_maximum, rmax, zero)?;
    let rmin = reduce_min(ctx, x)?;
    let xmin = ctx.binary(mlx::mlx_minimum, rmin, zero)?;
    let span = sub(ctx, xmax, xmin)?;
    let f255 = f32(ctx, 255.0);
    let scale = div(ctx, span, f255)?;

    let lo = f32(ctx, 0.0);
    let hi = f32(ctx, 255.0);
    let zero2 = f32(ctx, 0.0);
    let neg_min = sub(ctx, zero2, xmin)?;
    let zpq = div(ctx, neg_min, scale)?;
    let zpr = round_e(ctx, zpq)?;
    let zpf = clip(ctx, zpr, lo, hi)?;

    let xq = div(ctx, x, scale)?;
    let xr = round_e(ctx, xq)?;
    let yq = add(ctx, xr, zpf)?;
    let yc = clip(ctx, yq, lo, hi)?;

    let y = ctx.astype(yc, mlx::mlx_dtype__MLX_UINT8)?;
    ctx.bind(&n.outputs[0], y);
    ctx.bind(&n.outputs[1], scale);
    let zpu = ctx.astype(zpf, mlx::mlx_dtype__MLX_UINT8)?;
    ctx.bind(&n.outputs[2], zpu);
    Ok(())
}

// ---- MatMulInteger ------------------------------------------------------------------------------

pub(super) fn matmul_integer_zero(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    index: usize,
    dtype: mlx::mlx_dtype,
    axis: i32,
) -> Result<(mlx::mlx_array, i32), MlxError> {
    if !present(n, index) {
        return Ok((ctx.scalar_i32(0), 0));
    }
    let value = ctx.resolve(&n.inputs[index])?;
    let shape = ctx.shape_of(value);
    if ctx.dtype_of(value) != dtype || !(shape.is_empty() || shape == [1] || shape == [axis]) {
        return Err(format!(
            "MatMulInteger: zero point input {index} must match its operand dtype and be scalar or length {axis}; correct its dtype or shape"
        ));
    }
    let mode = if ctx.size_of(value) == 1 { 1 } else { 2 };
    Ok((ctx.contiguous(value)?, mode))
}

pub(crate) fn needs_matmul_integer_validation(n: &NodeDesc) -> bool {
    ((n.domain.is_empty() || n.domain == "ai.onnx")
        && n.op_type == "MatMulInteger"
        && (present(n, 2) || present(n, 3))
        && !n.compile_shape_safety.allows_shapeless())
        || n.subgraphs
            .iter()
            .any(|g| g.nodes.iter().any(needs_matmul_integer_validation))
}

pub(crate) fn validate_compiled_matmul_integer(
    ctx: &mut TranslationContext,
    nodes: &[NodeDesc],
) -> Result<bool, MlxError> {
    for n in nodes {
        if n.subgraphs
            .iter()
            .any(|g| g.nodes.iter().any(needs_matmul_integer_validation))
        {
            return Ok(false);
        }
        if !needs_matmul_integer_validation(n) {
            continue;
        }
        for (index, operand, axis) in [(2, 0, 0), (3, 1, 1)] {
            if !present(n, index) {
                continue;
            }
            if n.inputs[index].source == Src::Intermediate
                || n.inputs[operand].source == Src::Intermediate
            {
                return Ok(false);
            }
            let value = ctx.resolve(&n.inputs[operand])?;
            let shape = ctx.shape_of(value);
            if shape.len() != 2 {
                return Err(format!(
                    "MatMulInteger: operand {operand} must be rank 2; correct its shape {shape:?}"
                ));
            }
            matmul_integer_zero(ctx, n, index, ctx.dtype_of(value), shape[axis])?;
        }
    }
    Ok(true)
}

pub(super) fn matmul_integer_large_fallback(
    ctx: &mut TranslationContext,
    inputs: [mlx::mlx_array; 4],
    modes: [i32; 2],
    [m, k, n]: [i32; 3],
) -> Result<mlx::mlx_array, MlxError> {
    let [a, b, az, bz] = inputs;
    let [az_mode, bz_mode] = modes;
    let mut a = ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT32)?;
    let mut b = ctx.astype(b, mlx::mlx_dtype__MLX_FLOAT32)?;
    if az_mode != 0 {
        let mut zero = ctx.astype(az, mlx::mlx_dtype__MLX_FLOAT32)?;
        if az_mode == 2 {
            zero = ctx.reshape(zero, &[m, 1])?;
        }
        a = sub(ctx, a, zero)?;
    }
    if bz_mode != 0 {
        let mut zero = ctx.astype(bz, mlx::mlx_dtype__MLX_FLOAT32)?;
        if bz_mode == 2 {
            zero = ctx.reshape(zero, &[1, n])?;
        }
        b = sub(ctx, b, zero)?;
    }
    let mut result = None;
    for start in (0..k).step_by(MAX_EXACT_ACCUM as usize) {
        let end = (start + MAX_EXACT_ACCUM as i32).min(k);
        let a_slice = ctx.slice(a, &[0, start], &[m, end])?;
        let b_slice = ctx.slice(b, &[start, 0], &[end, n])?;
        let partial = ctx.binary(mlx::mlx_matmul, a_slice, b_slice)?;
        let partial = ctx.astype(partial, mlx::mlx_dtype__MLX_INT32)?;
        result = Some(match result {
            Some(sum) => add(ctx, sum, partial)?,
            None => partial,
        });
    }
    ctx.mark_composed("exact chunked MatMulInteger");
    result.ok_or_else(|| {
        "MatMulInteger: K must be positive; supply a nonempty contraction dimension".into()
    })
}

pub(super) fn matmul_integer_large_batched(
    ctx: &mut TranslationContext,
    inputs: [mlx::mlx_array; 4],
    modes: [i32; 2],
    k: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let [a, b, az, bz] = inputs;
    let [az_mode, bz_mode] = modes;
    let mut a = ctx.astype(a, mlx::mlx_dtype__MLX_FLOAT32)?;
    let mut b = ctx.astype(b, mlx::mlx_dtype__MLX_FLOAT32)?;
    if az_mode != 0 {
        let mut az = ctx.astype(az, mlx::mlx_dtype__MLX_FLOAT32)?;
        if ctx.ndim(az) == 1 {
            az = ctx.expand_dims(az, 1)?;
        }
        a = sub(ctx, a, az)?;
    }
    if bz_mode != 0 {
        let mut bz = ctx.astype(bz, mlx::mlx_dtype__MLX_FLOAT32)?;
        if ctx.ndim(bz) == 1 {
            bz = ctx.expand_dims(bz, 0)?;
        }
        b = sub(ctx, b, bz)?;
    }
    let width = MAX_EXACT_ACCUM as i32;
    let padding = (width - k % width) % width;
    if padding != 0 {
        let zero = ctx.scalar_f32(0.0);
        let a_rows =
            ctx.emit(|res, stream| unsafe { mlx::mlx_sum_axis(res, a, 1, true, stream) })?;
        let a_rows = mul(ctx, a_rows, zero)?;
        let a_zeros = ctx.zeros(&[1, padding], mlx::mlx_dtype__MLX_FLOAT32)?;
        let a_zeros = add(ctx, a_rows, a_zeros)?;
        a = ctx.concat2(a, a_zeros, 1)?;
        let b_cols =
            ctx.emit(|res, stream| unsafe { mlx::mlx_sum_axis(res, b, 0, true, stream) })?;
        let b_cols = mul(ctx, b_cols, zero)?;
        let b_zeros = ctx.zeros(&[padding, 1], mlx::mlx_dtype__MLX_FLOAT32)?;
        let b_zeros = add(ctx, b_cols, b_zeros)?;
        b = ctx.concat2(b, b_zeros, 0)?;
    }
    // Each 256-term centered int8 dot product has magnitude below 2^24.
    let chunks = [(k + padding) / width, width];
    let a = ctx.emit(|res, stream| unsafe {
        mlx::mlx_unflatten(res, a, 1, chunks.as_ptr(), chunks.len(), stream)
    })?;
    let a = ctx.transpose(a, &[1, 0, 2])?;
    let b = ctx.emit(|res, stream| unsafe {
        mlx::mlx_unflatten(res, b, 0, chunks.as_ptr(), chunks.len(), stream)
    })?;
    let partial = ctx.matmul(a, b)?;
    if ctx.shapeless_compile() {
        ctx.guard_compiled_workspace(partial);
    }
    let partial = ctx.astype(partial, mlx::mlx_dtype__MLX_INT32)?;
    let result =
        ctx.emit(|res, stream| unsafe { mlx::mlx_sum_axis(res, partial, 0, false, stream) })?;
    ctx.mark_composed("batched exact chunked MatMulInteger");
    Ok(result)
}

pub(crate) fn matmul_integer_partial_fits(shape: &[i64]) -> bool {
    const MAX_BATCHED_PARTIAL_ELEMENTS: i64 = 64 * 1024 * 1024 / 4;
    shape.len() == 3
        && shape
            .iter()
            .try_fold(1i64, |size, &dim| {
                (dim > 0).then(|| size.checked_mul(dim)).flatten()
            })
            .is_some_and(|size| size <= MAX_BATCHED_PARTIAL_ELEMENTS)
}

pub(super) fn matmul_integer_batched_fits(m: i32, k: i32, n: i32) -> bool {
    let chunks = (k + MAX_EXACT_ACCUM as i32 - 1) / MAX_EXACT_ACCUM as i32;
    matmul_integer_partial_fits(&[i64::from(chunks), i64::from(m), i64::from(n)])
}

pub(super) fn matmul_integer_large_composed(
    ctx: &mut TranslationContext,
    inputs: [mlx::mlx_array; 4],
    modes: [i32; 2],
    [m, k, n]: [i32; 3],
) -> Result<mlx::mlx_array, MlxError> {
    if matmul_integer_batched_fits(m, k, n) {
        matmul_integer_large_batched(ctx, inputs, modes, k)
    } else {
        matmul_integer_large_fallback(ctx, inputs, modes, [m, k, n])
    }
}

pub(super) fn matmul_integer_large(
    ctx: &mut TranslationContext,
    node: &NodeDesc,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let ashape = ctx.shape_of(a);
    let bshape = ctx.shape_of(b);
    if ashape.len() != 2 || bshape.len() != 2 || ashape[1] != bshape[0] {
        return Err(format!(
            "MatMulInteger: rank-2 operand shapes {ashape:?} and {bshape:?} must have matching inner dimensions; correct the inputs"
        ));
    }
    let [m, k, n] = [ashape[0], ashape[1], bshape[1]];
    if k <= MAX_EXACT_ACCUM as i32 || i64::from(k) > MAX_INT32_ACCUM {
        return Err(format!(
            "MatMulInteger: K={k} is outside the exact large-matrix range; use K in 257..={MAX_INT32_ACCUM}"
        ));
    }
    let total = m.checked_mul(n).ok_or_else(|| {
        format!(
            "MatMulInteger: output shape [{m},{n}] exceeds MLX limits; reduce the matrix dimensions"
        )
    })?;
    let (az, az_mode) = matmul_integer_zero(ctx, node, 2, ctx.dtype_of(a), m)?;
    let (bz, bz_mode) = matmul_integer_zero(ctx, node, 3, ctx.dtype_of(b), n)?;
    if total == 0 {
        if ctx.shapeless_compile() {
            return Err(
                "MatMulInteger: empty intermediate geometry requires eager execution".into(),
            );
        }
        return ctx.zeros(&[m, n], mlx::mlx_dtype__MLX_INT32);
    }
    let inputs = [a, b, az, bz];
    let modes = [az_mode, bz_mode];
    if ctx.shapeless_compile() {
        return matmul_integer_large_batched(ctx, inputs, modes, k);
    }
    let constant_weight = node.inputs[1].constant || node.inputs[1].source == Src::Initializer;
    let max_metal_rows = if constant_weight { 16 } else { 4 };
    if m > max_metal_rows || !metal::is_gpu(ctx)? {
        return matmul_integer_large_composed(ctx, inputs, modes, [m, k, n]);
    }
    let a = ctx.contiguous(a)?;
    if constant_weight {
        let Some(threads) = n.checked_mul(32) else {
            return matmul_integer_large_composed(ctx, inputs, modes, [m, k, n]);
        };
        let key = format!(
            "{}#matmul_integer_transposed#{k}x{n}",
            node.inputs[1].cache_key()
        );
        let b = if let Some(cached) = ctx.cache_get(&key) {
            cached
        } else {
            let transposed = ctx.transpose(b, &[1, 0])?;
            ctx.cache_contiguous(key, transposed)?
        };
        let y = Kernel {
            name: c"mlx_matmul_integer_transposed_matvec",
            source: include_str!("../../metal/matmul/integer_matvec_transposed.metal"),
            header: "",
            templates: &[
                ("M", m),
                ("K", k),
                ("N", n),
                ("AZ_MODE", az_mode),
                ("BZ_MODE", bz_mode),
            ],
            shape: &[m, n],
            dtype: mlx::mlx_dtype__MLX_INT32,
            grid: [threads, 1, 1],
            group: [threads.min(256), 1, 1],
        }
        .run(ctx, &[("a", a), ("b", b), ("az", az), ("bz", bz)])?;
        ctx.mark_fast("mlx_matmul_integer_transposed_matvec");
        return Ok(y);
    }
    const SIMDGROUPS: i32 = 8;
    let groups = (n - 1) / 128 + 1;
    let split = (256 / groups).clamp(1, (k / (SIMDGROUPS * 16)).max(1));
    let Some(grid_x) = groups.checked_mul(32) else {
        return matmul_integer_large_composed(ctx, inputs, modes, [m, k, n]);
    };
    if total.checked_mul(split).is_none() {
        return matmul_integer_large_composed(ctx, inputs, modes, [m, k, n]);
    }
    let b = ctx.contiguous(b)?;
    let inputs = [("a", a), ("b", b), ("az", az), ("bz", bz)];
    let partial_shape = [split, m, n];
    let y = Kernel {
        name: c"mlx_matmul_integer_matvec",
        source: include_str!("../../metal/matmul/integer_matvec.metal"),
        header: "",
        templates: &[
            ("M", m),
            ("K", k),
            ("N", n),
            ("AZ_MODE", az_mode),
            ("BZ_MODE", bz_mode),
            ("SIMDGROUPS", SIMDGROUPS),
            ("SPLIT", split),
        ],
        shape: &partial_shape,
        dtype: mlx::mlx_dtype__MLX_INT32,
        grid: [grid_x, split * SIMDGROUPS, 1],
        group: [32, SIMDGROUPS, 1],
    }
    .run(ctx, &inputs)?;
    let y = if split == 1 {
        ctx.reshape(y, &[m, n])?
    } else {
        ctx.emit(|res, stream| unsafe { mlx::mlx_sum_axis(res, y, 0, false, stream) })?
    };
    ctx.mark_fast("mlx_matmul_integer_matvec");
    Ok(y)
}
