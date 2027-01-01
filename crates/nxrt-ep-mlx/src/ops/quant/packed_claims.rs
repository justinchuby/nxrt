use super::*;

pub(super) fn block_quantized_compile_shape_safety(k: i64, block: i64) -> CompileShapeSafety {
    if k <= 0 || block <= 0 {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_GEOMETRY_SHAPE_REASON,
        };
    }
    if k % block != 0 {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_SLICE_SHAPE_REASON,
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

pub(super) fn block_quantized_fp4_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    let k = node
        .input_info(0)
        .and_then(|input| input.shape.last().copied())
        .unwrap_or(0);
    block_quantized_compile_shape_safety(k, node.int_attr("block_size", 16))
}

pub(super) fn block_quantized_fp8_compile_shape_safety(_node: &NodeView) -> CompileShapeSafety {
    CompileShapeSafety::EagerOnly {
        reason: "FP8 block products import byte payloads and specialize GPU geometry",
    }
}

pub(super) fn matmulnbits_compile_shape_safety_for(
    k: i64,
    block: i64,
    bits: i64,
    has_zero_points: bool,
) -> CompileShapeSafety {
    if k <= 0 || block <= 0 {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_GEOMETRY_SHAPE_REASON,
        };
    }
    if k % block != 0 {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_PAD_SHAPE_REASON,
        };
    }
    let nblocks = k / block;
    if has_zero_points && bits < 8 && nblocks % (8 / bits) != 0 {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_SLICE_SHAPE_REASON,
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

pub(super) fn matmulnbits_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    matmulnbits_compile_shape_safety_for(
        node.int_attr("K", 0),
        node.int_attr("block_size", 32),
        node.int_attr("bits", 4),
        node.input_present(3),
    )
}

pub(super) fn gather_block_quantized_compile_shape_safety_for(
    packed_data: i64,
    packed_zero_points: i64,
    block: i64,
    bits: i64,
    has_zero_points: bool,
) -> CompileShapeSafety {
    if packed_data <= 0
        || block <= 0
        || !matches!(bits, 2 | 4 | 8)
        || (has_zero_points && packed_zero_points <= 0)
    {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_GEOMETRY_SHAPE_REASON,
        };
    }
    let components = 8 / bits;
    let d = packed_data * components;
    let nblocks = (d + block - 1) / block;
    if d % block != 0 || (has_zero_points && packed_zero_points * components != nblocks) {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_SLICE_SHAPE_REASON,
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

pub(super) fn gather_block_quantized_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    if node.input_info(0).is_some_and(|data| data.shape.len() > 2) {
        return CompileShapeSafety::ShapeKeyedOnly {
            reason: QUANT_GEOMETRY_SHAPE_REASON,
        };
    }
    let packed_data = node
        .input_info(0)
        .and_then(|input| input.shape.last().copied())
        .unwrap_or(0);
    let packed_zero_points = node
        .input_info(3)
        .and_then(|input| input.shape.last().copied())
        .unwrap_or(0);
    gather_block_quantized_compile_shape_safety_for(
        packed_data,
        packed_zero_points,
        node.int_attr("block_size", 128),
        node.int_attr("bits", 4),
        node.input_present(3),
    )
}

pub(super) fn matmulnbits_claim(node: &NodeView) -> ClaimResult {
    if node.domain() == nxrt_ir::RUNTIME_DOMAIN {
        // Another provider may have attached arithmetic such as a narrow
        // dequantized store. Only claim the unmodified projection contract.
        let known = [
            "K",
            "N",
            "bits",
            "block_size",
            "accuracy_level",
            "weight_prepacked",
        ];
        require!(
            node.num_attributes() == Some(known.iter().filter(|name| node.has_attr(name)).count()),
            "private MatMulNBits requires plain packed projection attributes"
        );
    }
    let nin = node.num_inputs();
    require!(node.num_outputs() >= 1, "requires at least one output");
    let out = match node.output_info(0) {
        Some(o) => o,
        None => deny!("missing output type/shape info"),
    };
    require!(
        is_mlx_float(out.dtype),
        "output must be a float (fp32/fp16/bf16), got {}",
        crate::registry::ort_dtype_name(out.dtype)
    );
    let (a, b, s) = match (node.input_info(0), node.input_info(1), node.input_info(2)) {
        (Some(a), Some(b), Some(s)) => (a, b, s),
        _ => deny!("missing tensor type/shape info on an input"),
    };
    require!(
        is_mlx_float(a.dtype) && is_uint8(b.dtype) && is_mlx_float(s.dtype),
        "activation/scales must be float (fp32/fp16/bf16) and packed weights uint8, got a={}, b={}, scales={}",
        crate::registry::ort_dtype_name(a.dtype),
        crate::registry::ort_dtype_name(b.dtype),
        crate::registry::ort_dtype_name(s.dtype)
    );
    // The in-graph dequant + matmul run in the activation's float dtype, so activation, scales and
    // output must share one float dtype (q4f16 = all fp16; q4 = all fp32).
    require!(
        a.dtype == s.dtype && a.dtype == out.dtype,
        "activation, scales and output must share one float dtype, got a={}, scales={}, out={}",
        crate::registry::ort_dtype_name(a.dtype),
        crate::registry::ort_dtype_name(s.dtype),
        crate::registry::ort_dtype_name(out.dtype)
    );
    require!(
        node.int_attr("weight_prepacked", 0) == 0,
        "weight_prepacked layouts are unsupported; raw block-packed weights are required"
    );
    if node.input_present(3) {
        match node.input_info(3) {
            Some(zp) if is_uint8(zp.dtype) || zp.dtype == a.dtype => {}
            _ => deny!("zero_points must be packed uint8 or share the activation float dtype"),
        }
    }
    require!(nin <= 6 && !node.input_present(4), "g_idx is unsupported");
    let bits = node.int_attr("bits", 4);
    let block = node.int_attr("block_size", 32);
    require!(
        matches!(bits, 2 | 4 | 8),
        "only 2-bit, 4-bit and 8-bit weights are supported"
    );
    require!(
        block >= 16 && block <= i32::MAX as i64 && (block as u64).is_power_of_two(),
        "block_size must be a power of two >=16 within MLX limits (got {block})"
    );
    let k = node.int_attr("K", 0);
    let big_n = node.int_attr("N", 0);
    require!(
        k > 0 && k <= i32::MAX as i64 && big_n > 0 && big_n <= i32::MAX as i64,
        "K and N must be positive within MLX limits"
    );
    let nblocks = (k + block - 1) / block;
    require!(
        nblocks * block <= i32::MAX as i64,
        "padded K must fit MLX dimensions"
    );
    require!(
        !a.shape.is_empty() && a.shape.last().is_some_and(|&d| d == k || d < 0),
        "activation last dimension must equal K"
    );
    require!(
        b.shape == [big_n, nblocks, block * bits / 8]
            && s.shape.iter().all(|&d| d > 0)
            && s.shape.iter().try_fold(1i64, |a, &d| a.checked_mul(d)) == Some(big_n * nblocks),
        "packed weight geometry and scale count must match N, K, block_size and bits"
    );
    if let Some(zp) = node.input_info(3) {
        let cols = if is_uint8(zp.dtype) {
            (nblocks + 8 / bits - 1) / (8 / bits)
        } else {
            nblocks
        };
        require!(
            zp.shape.iter().all(|&d| d > 0)
                && zp.shape.iter().try_fold(1i64, |a, &d| a.checked_mul(d)) == Some(big_n * cols),
            "zero_points count must match packed or floating block geometry"
        );
    }
    if let Some(bias) = node.input_info(5) {
        require!(
            bias.dtype == a.dtype && bias.shape == [big_n],
            "bias must be activation dtype [N]"
        );
    }
    Ok(())
}

pub(super) fn gather_block_quantized_claim(node: &NodeView) -> ClaimResult {
    require!(node.num_outputs() >= 1, "requires at least one output");
    let out = match node.output_info(0) {
        Some(o) => o,
        None => deny!("missing output type/shape info"),
    };
    let (data, idx, scales) = match (node.input_info(0), node.input_info(1), node.input_info(2)) {
        (Some(d), Some(i), Some(s)) => (d, i, s),
        _ => deny!("missing tensor type/shape info on an input"),
    };
    let bits = node.int_attr("bits", 4);
    require!(
        matches!(bits, 2 | 4 | 8),
        "bits={bits} is unsupported; uint8 data must use 2, 4, or 8 bits"
    );
    let rank = data.shape.len();
    let components = 8 / bits;
    require!(
        rank >= 2
            && data.shape.iter().all(|&d| d > 0)
            && data.shape.iter().all(|&d| d <= i32::MAX as i64),
        "data must have rank >= 2 and static positive dimensions that fit MLX i32 geometry"
    );
    if !is_uint8(data.dtype)
        || !is_int_index(idx.dtype)
        || scales.dtype != out.dtype
        || !is_mlx_float(scales.dtype)
    {
        deny!("data must be uint8, indices int32/int64, and scales/output the same float dtype");
    }
    if node.input_present(3) {
        match node.input_info(3) {
            Some(zp) if is_uint8(zp.dtype) => {}
            _ => deny!("zero_points must be uint8 when present"),
        }
    }
    let r = rank as i64;
    let gather_axis = node.int_attr("gather_axis", 0);
    let quantize_axis = node.int_attr("quantize_axis", 1);
    require!(
        (gather_axis == 0 || gather_axis == -r) && (quantize_axis == r - 1 || quantize_axis == -1),
        "uint8 data requires gather_axis=0 and quantize_axis=last; got gather_axis={gather_axis}, quantize_axis={quantize_axis} for rank {rank}"
    );
    let block = node.int_attr("block_size", 128);
    require!(
        (16..=i32::MAX as i64).contains(&block) && (block as u64).is_power_of_two(),
        "block_size must be a power of two at least 16"
    );
    let d = data.shape[rank - 1] * components;
    let blocks = (d + block - 1) / block;
    require!(
        data.shape[1..rank - 1]
            .iter()
            .product::<i64>()
            .saturating_mul(blocks * block)
            <= i32::MAX as i64,
        "expanded block geometry must fit MLX dimensions"
    );
    let mut scale_shape = data.shape.clone();
    scale_shape[rank - 1] = blocks;
    require!(
        scales.shape == scale_shape,
        "scales must have shape {scale_shape:?} (data shape with last axis ceil(D/block_size))"
    );
    if let Some(zp) = node.input_info(3) {
        let mut zp_shape = scale_shape;
        zp_shape[rank - 1] = (blocks + components - 1) / components;
        require!(
            zp.shape == zp_shape,
            "zero_points must have shape {zp_shape:?} ({components} packed values per byte)"
        );
    }
    Ok(())
}
