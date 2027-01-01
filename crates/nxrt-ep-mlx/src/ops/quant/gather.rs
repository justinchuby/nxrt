use super::*;

// ---- GatherBlockQuantized -----------------------------------------------------------------------

pub(super) fn unpack_gather_bits(
    ctx: &mut TranslationContext,
    packed: mlx::mlx_array,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    if bits == 8 {
        return Ok(packed);
    }
    let packed = ctx.expand_dims(packed, -1)?;
    let shifts = ctx.emit(|res, s| unsafe {
        mlx::mlx_arange(res, 0.0, 8.0, bits as f64, mlx::mlx_dtype__MLX_UINT8, s)
    })?;
    let shifted = ctx.binary(mlx::mlx_right_shift, packed, shifts)?;
    let mask = ctx.scalar_f32(((1u32 << bits) - 1) as f32);
    let mask = ctx.astype(mask, mlx::mlx_dtype__MLX_UINT8)?;
    let unpacked = ctx.binary(mlx::mlx_bitwise_and, shifted, mask)?;
    ctx.emit(|res, s| unsafe { mlx::mlx_flatten(res, unpacked, -2, -1, s) })
}

pub(super) fn gather_block_quantized_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let block = n.ints.get("block_size").copied().unwrap_or(128) as i32;
    let bits = n.ints.get("bits").copied().unwrap_or(4);
    let idx_in = ctx.resolve(&n.inputs[1])?;
    let data = ctx.resolve(&n.inputs[0])?; // uint8 [V, ..., D*bits/8]
    let scales = ctx.resolve(&n.inputs[2])?; // float [V, ..., nblocks]
    let data_shape = ctx.shape_of(data);
    let inner = &data_shape[1..data_shape.len() - 1];
    let inner_rows: i32 = inner.iter().product();

    // Mask before narrowing so large int64 indices cannot wrap into valid rows.
    let idx64 = ctx.astype(idx_in, mlx::mlx_dtype__MLX_INT64)?;
    let rows = ctx.dim(data, 0) as i64;
    let lower = ctx.scalar_i64(-rows);
    let upper = ctx.scalar_i64(rows);
    let above_lower = ctx.binary(mlx::mlx_greater_equal, idx64, lower)?;
    let below_upper = ctx.binary(mlx::mlx_less, idx64, upper)?;
    let valid = ctx.binary(mlx::mlx_logical_and, above_lower, below_upper)?;
    let zero_index = ctx.scalar_i64(0);
    let safe_idx = ctx.where_(valid, idx64, zero_index)?;
    let idx = ctx.astype(safe_idx, mlx::mlx_dtype__MLX_INT32)?;

    let packed = *data_shape.last().unwrap();
    let lanes = (8 / bits) as i32;
    let d = packed * lanes;
    let nblocks = (d + block - 1) / block;
    let zp_data = if present(n, 3) {
        Some(ctx.resolve(&n.inputs[3])?)
    } else {
        None
    };
    let zp_aligned = zp_data.is_none_or(|zp| *ctx.shape_of(zp).last().unwrap() * lanes == nblocks);
    if data_shape.len() == 2 && d == nblocks * block && zp_aligned {
        // Preserve the runtime index dimensions; only the static packed/block axes are reshaped.
        // Flatten/Unflatten infer their output shapes on every shapeless decode replay.
        let gathered = gather_rows(ctx, data, idx)?;
        let q = unpack_gather_bits(ctx, gathered, bits)?;
        let q = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32)?;
        let block_shape = [nblocks, block];
        let q = ctx.emit(|res, s| unsafe {
            mlx::mlx_unflatten(res, q, -1, block_shape.as_ptr(), block_shape.len(), s)
        })?;
        let centered = if let Some(zp_data) = zp_data {
            let zp = gather_rows(ctx, zp_data, idx)?;
            let zp = unpack_gather_bits(ctx, zp, bits)?;
            let zp = ctx.astype(zp, mlx::mlx_dtype__MLX_FLOAT32)?;
            let zp = ctx.expand_dims(zp, -1)?;
            sub(ctx, q, zp)?
        } else {
            let midpoint = f32(ctx, (1u32 << (bits - 1)) as f32);
            sub(ctx, q, midpoint)?
        };
        let sg = gather_rows(ctx, scales, idx)?;
        let sg = ctx.expand_dims(sg, -1)?;
        let w = mul(ctx, centered, sg)?;
        let w = ctx.emit(|res, s| unsafe { mlx::mlx_flatten(res, w, -2, -1, s) })?;
        let valid = ctx.expand_dims(valid, -1)?;
        let zero = ctx.scalar_f32(0.0);
        let w = ctx.where_(valid, w, zero)?;
        let out = ctx.astype(w, ctx.dtype_of(scales))?;
        ctx.bind(&n.outputs[0], out);
        return Ok(());
    }

    let ish = ctx.shape_of(idx_in);
    let bs: i32 = ish.iter().product();
    let idx = ctx.reshape(idx, &[bs])?;
    let valid = ctx.reshape(valid, &[bs])?;
    let rows = bs * inner_rows;
    let g = gather_rows(ctx, data, idx)?; // [BS, ..., P] uint8
    let g = ctx.reshape(g, &[rows, *data_shape.last().unwrap()])?;
    let sg = gather_rows(ctx, scales, idx)?; // [BS, ..., nblocks]
    let scale_blocks = *ctx.shape_of(scales).last().unwrap();
    let sg = ctx.reshape(sg, &[rows, scale_blocks])?;

    let q = unpack_gather_bits(ctx, g, bits)?;
    let qf = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32)?;

    let zero_points = if present(n, 3) {
        let zp_data = ctx.resolve(&n.inputs[3])?; // uint8 [V, ..., ceil(nblocks*bits/8)]
        let zpg = gather_rows(ctx, zp_data, idx)?;
        let zp_packed = *ctx.shape_of(zp_data).last().unwrap();
        let zpg = ctx.reshape(zpg, &[rows, zp_packed])?;
        let zp_un = unpack_bits(ctx, zpg, bits)?;
        let zp_un = trim_block_values(ctx, zp_un, rows, nblocks)?;
        Some(ctx.astype(zp_un, mlx::mlx_dtype__MLX_FLOAT32)?)
    } else {
        None
    };

    let w = if d == nblocks * block {
        // Aligned rows dequantize per block via broadcasting, without materializing per-element
        // scale/zero-point tables.
        let q3 = ctx.reshape(qf, &[rows, nblocks, block])?;
        let centered = match zero_points {
            Some(zp) => {
                let zp = ctx.reshape(zp, &[rows, nblocks, 1])?;
                sub(ctx, q3, zp)?
            }
            None => {
                let midpoint = f32(ctx, (1u32 << (bits - 1)) as f32);
                sub(ctx, q3, midpoint)?
            }
        };
        let s3 = ctx.reshape(sg, &[rows, nblocks, 1])?;
        mul(ctx, centered, s3)?
    } else {
        let centered = match zero_points {
            Some(zp) => {
                let zp_full = broadcast_blocks(ctx, zp, rows, nblocks, block)?;
                let zp_full = trim_block_values(ctx, zp_full, rows, d)?;
                sub(ctx, qf, zp_full)?
            }
            None => {
                let midpoint = f32(ctx, (1u32 << (bits - 1)) as f32);
                sub(ctx, qf, midpoint)?
            }
        };
        let sc_full = broadcast_blocks(ctx, sg, rows, nblocks, block)?;
        let sc_full = trim_block_values(ctx, sc_full, rows, d)?;
        mul(ctx, centered, sc_full)?
    };
    let w = ctx.reshape(w, &[bs, inner_rows * d])?;
    let valid = ctx.reshape(valid, &[bs, 1])?;
    let zero = ctx.scalar_f32(0.0);
    let w = ctx.where_(valid, w, zero)?;

    let mut oshape: Vec<i32> = ish.clone();
    oshape.extend_from_slice(inner);
    oshape.push(d);
    let out = ctx.reshape(w, &oshape)?;
    let out_dtype = ctx.dtype_of(scales);
    let out = ctx.astype(out, out_dtype)?;
    ctx.bind(&n.outputs[0], out);
    Ok(())
}
