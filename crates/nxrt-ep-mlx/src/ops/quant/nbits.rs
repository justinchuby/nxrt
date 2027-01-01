use super::*;

/// Repack ORT's block-major uint8 weight to MLX affine uint32 words. Two-, four-, and eight-bit
/// values are packed low-to-high along K. Cached (constant) or kept (dynamic).
pub(super) fn matmulnbits_repack(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i64,
    k: i64,
    block: i64,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    let wref = &n.inputs[1];
    if wref.constant || wref.source == Src::Initializer {
        ctx.build_cached(
            format!("{}#qw", wref.cache_key()),
            crate::resources::Class::Weights,
            |ctx| matmulnbits_repacked_array(ctx, n, big_n, k, block, bits),
        )
    } else {
        if !cfg!(target_endian = "little") {
            return Err("MLX MatMulNBits: dynamic affine word views require little-endian storage; select a backend supporting this byte order".into());
        }
        let source = ctx.resolve(wref)?;
        let source = ctx.contiguous(source)?;
        let words = ((k + block - 1) / block) * block / (32 / bits);
        let packed = ctx.emit(|output, stream| unsafe {
            mlx::mlx_view(output, source, mlx::mlx_dtype__MLX_UINT32, stream)
        })?;
        ctx.reshape(packed, &[big_n as i32, words as i32])
    }
}

pub(super) fn matmulnbits_repacked_array(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i64,
    k: i64,
    block: i64,
    bits: i64,
) -> Result<Array, MlxError> {
    let wref = &n.inputs[1];
    let host = ctx.raw_host(wref)?;
    let values_per_word = 32 / bits;
    let nblocks = (k + block - 1) / block;
    let padded_k = nblocks * block;
    let words = (padded_k / values_per_word) as usize;
    let expected_bytes = (big_n as usize) * words * std::mem::size_of::<u32>();
    if cfg!(target_endian = "little") && host.count == expected_bytes {
        // ORT's block-major layout is byte-for-byte the MLX row-major layout when K is divisible
        // by the group size: blocks are consecutive along K, and each byte packs low then high
        // nibbles. Reinterpret four adjacent bytes as one little-endian uint32 word, avoiding the
        // much more expensive elementwise repack. Plan-owned initializers can be borrowed;
        // runtime constant inputs still need an owned copy.
        let shape = [big_n as i32, words as i32];
        let arr = if wref.source == Src::Initializer {
            ctx.initializer_view(wref, host.data, &shape, mlx::mlx_dtype__MLX_UINT32)?
        } else {
            Array::from_data(host.data, &shape, mlx::mlx_dtype__MLX_UINT32)
        };
        return Ok(arr);
    }
    let src = host.data as *const u8;
    let values_per_byte = 8 / bits;
    let blob = block / values_per_byte;
    let mut packed = vec![0u32; (big_n as usize) * words];
    if !src.is_null() {
        let bytes = unsafe { std::slice::from_raw_parts(src, host.count) };
        for row in 0..big_n {
            for kk in 0..padded_k {
                let blk = kk / block;
                let within = kk % block;
                let byte = within / values_per_byte;
                let lane = within % values_per_byte;
                let idx = ((row * nblocks + blk) * blob + byte) as usize;
                let b = bytes[idx];
                let q = ((b >> (lane * bits)) & ((1u16 << bits) - 1) as u8) as u32;
                let word = (row as usize) * words + (kk / values_per_word) as usize;
                packed[word] |= q << (((kk % values_per_word) * bits) as u32);
            }
        }
    }
    let sh = [big_n as i32, words as i32];
    let arr = Array::from_data(
        packed.as_ptr() as *const c_void,
        &sh,
        mlx::mlx_dtype__MLX_UINT32,
    );
    Ok(arr)
}

/// Per-block int4 zero points [N, nblocks] as fp32 (asymmetric form): unpack the packed uint8
/// `zero_points` input and trim any trailing padding nibble.
pub(super) fn matmulnbits_zp_f32(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let zp_in = ctx.resolve(&n.inputs[3])?; // uint8, packed int4 (N * ceil(nblocks/2) elements)
    let cols_per_row = (nblocks + 1) / 2; // ceil(nblocks/2)
    let zp_packed = ctx.reshape(zp_in, &[big_n, cols_per_row])?; // [N, ceil(nblocks/2)]
    let zp_un = unpack_nibbles(ctx, zp_packed)?; // [N, 2*ceil(nblocks/2)]
    let cols = ctx.shape_of(zp_un)[1];
    let zp_un = if cols != nblocks {
        let start = [0i32, 0];
        let stop = [big_n, nblocks];
        let strides = [1i32, 1];
        let sl = ctx.emit(|res, s| unsafe {
            mlx::mlx_slice(
                res,
                zp_un,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                s,
            )
        })?;
        ctx.contiguous(sl)?
    } else {
        zp_un
    };
    ctx.astype(zp_un, mlx::mlx_dtype__MLX_FLOAT32)
}

pub(super) fn matmulnbits_zp8_f32(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let zp = ctx.resolve(&n.inputs[3])?;
    let zp = ctx.reshape(zp, &[big_n, nblocks])?;
    ctx.astype(zp, mlx::mlx_dtype__MLX_FLOAT32)
}

pub(super) fn matmulnbits_zero_points(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    let zp = ctx.resolve(&n.inputs[3])?;
    if ctx.dtype_of(zp) != mlx::mlx_dtype__MLX_UINT8 || bits == 8 {
        return matmulnbits_zp8_f32(ctx, n, big_n, nblocks);
    }
    if bits == 4 {
        return matmulnbits_zp_f32(ctx, n, big_n, nblocks);
    }
    let pack = (8 / bits) as i32;
    let zp = ctx.reshape(zp, &[big_n, (nblocks + pack - 1) / pack])?;
    let unpacked = unpack_bits(ctx, zp, bits)?;
    let unpacked = trim_block_values(ctx, unpacked, big_n, nblocks)?;
    ctx.astype(unpacked, mlx::mlx_dtype__MLX_FLOAT32)
}

pub(super) fn matmulnbits_scales(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let scales_ref = &n.inputs[2];
    let key = format!("{}#qs#{big_n}x{nblocks}", scales_ref.cache_key());
    if (scales_ref.constant || scales_ref.source == Src::Initializer)
        && let Some(scales) = ctx.cache_get(&key)
    {
        return Ok(scales);
    }
    if scales_ref.constant || scales_ref.source == Src::Initializer {
        ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
            let host = ctx.raw_host(scales_ref)?;
            let count = (big_n as usize) * (nblocks as usize);
            if host.count != count {
                return Err("MatMulNBits: scale count does not match N * nblocks".to_string());
            }
            let shape = [big_n, nblocks];
            let scales = if scales_ref.source == Src::Initializer {
                ctx.initializer_view(
                    scales_ref,
                    host.data,
                    &shape,
                    crate::engine::mlx_dtype_from_onnx(host.dtype),
                )?
            } else {
                Array::from_data(
                    host.data,
                    &shape,
                    crate::engine::mlx_dtype_from_onnx(host.dtype),
                )
            };
            Ok(scales)
        })
    } else {
        let scales = ctx.resolve(scales_ref)?;
        ctx.reshape(scales, &[big_n, nblocks])
    }
}

// The caller must provide `count` valid elements; initializer bytes may be unaligned.
pub(super) unsafe fn matmulnbits_host_values<T: Copy>(
    data: *const c_void,
    count: usize,
) -> impl Iterator<Item = T> {
    (0..count).map(move |index| unsafe { data.cast::<T>().add(index).read_unaligned() })
}

pub(super) fn matmulnbits_symmetric_biases(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
    bits: i64,
    scales2d: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    let scales_ref = &n.inputs[2];
    let key = format!("{}#qb#{big_n}x{nblocks}b{bits}", scales_ref.cache_key());
    if (scales_ref.constant || scales_ref.source == Src::Initializer)
        && let Some(biases) = ctx.cache_get(&key)
    {
        return Ok(biases);
    }
    if scales_ref.constant || scales_ref.source == Src::Initializer {
        ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
            let host = ctx.raw_host(scales_ref)?;
            let count = (big_n as usize) * (nblocks as usize);
            if host.count != count || host.data.is_null() {
                return Err(
                    "MatMulNBits: scales must contain N * nblocks values; check the block geometry"
                        .to_string(),
                );
            }
            let multiplier = -((1i64 << (bits - 1)) as f32);
            let shape = [big_n, nblocks];
            let biases = match host.dtype {
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
                    let values = unsafe { matmulnbits_host_values::<u16>(host.data, count) };
                    let biases: Vec<u16> = values
                        .map(|value| {
                            half::f16::from_f32(half::f16::from_bits(value).to_f32() * multiplier)
                                .to_bits()
                        })
                        .collect();
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            biases.as_ptr().cast(),
                            std::mem::size_of_val(biases.as_slice()),
                        )
                    };
                    ctx.derived_initializer_array(scales_ref, bytes, &shape, host.dtype)?
                }
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
                    let values = unsafe { matmulnbits_host_values::<u16>(host.data, count) };
                    let biases: Vec<u16> = values
                        .map(|value| {
                            half::bf16::from_f32(half::bf16::from_bits(value).to_f32() * multiplier)
                                .to_bits()
                        })
                        .collect();
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            biases.as_ptr().cast(),
                            std::mem::size_of_val(biases.as_slice()),
                        )
                    };
                    ctx.derived_initializer_array(scales_ref, bytes, &shape, host.dtype)?
                }
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
                    let values = unsafe { matmulnbits_host_values::<f32>(host.data, count) };
                    let biases: Vec<f32> = values.map(|value| value * multiplier).collect();
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            biases.as_ptr().cast(),
                            std::mem::size_of_val(biases.as_slice()),
                        )
                    };
                    ctx.derived_initializer_array(scales_ref, bytes, &shape, host.dtype)?
                }
                _ => {
                    return Err("MatMulNBits: scales must be fp16, bf16, or fp32".to_string());
                }
            };
            Ok(biases)
        })
    } else {
        let neg_mid = f32(ctx, -((1i64 << (bits - 1)) as f32));
        let neg_mid = ctx.astype(neg_mid, ctx.dtype_of(scales2d))?;
        mul(ctx, scales2d, neg_mid)
    }
}

pub(super) fn matmulnbits_asymmetric_biases(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    big_n: i32,
    nblocks: i32,
    bits: i64,
    scales2d: mlx::mlx_array,
    promote_to_f32: bool,
) -> Result<mlx::mlx_array, MlxError> {
    let scales_ref = &n.inputs[2];
    let zp_ref = &n.inputs[3];
    let constant = (scales_ref.constant || scales_ref.source == Src::Initializer)
        && (zp_ref.constant || zp_ref.source == Src::Initializer);
    let key = format!(
        "{}#{}#qab#{big_n}x{nblocks}b{bits}{}",
        scales_ref.cache_key(),
        zp_ref.cache_key(),
        if promote_to_f32 { "#fp32" } else { "" }
    );
    if constant && let Some(biases) = ctx.cache_get(&key) {
        return Ok(biases);
    }
    let zp = ctx.resolve(zp_ref)?;
    if constant && bits != 2 && ctx.dtype_of(zp) == mlx::mlx_dtype__MLX_UINT8 && !promote_to_f32 {
        return ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
            let scales = ctx.raw_host(scales_ref)?;
            let zps = ctx.raw_host(zp_ref)?;
            let count = (big_n as usize) * (nblocks as usize);
            let zp_cols = if bits == 4 {
                (nblocks as usize).div_ceil(2)
            } else {
                nblocks as usize
            };
            if scales.count != count
                || scales.data.is_null()
                || zps.count != (big_n as usize) * zp_cols
                || zps.data.is_null()
            {
                return Err(
                    "MatMulNBits: asymmetric scale/zero-point counts must match the block geometry"
                        .to_string(),
                );
            }
            let zp_values = unsafe { std::slice::from_raw_parts(zps.data as *const u8, zps.count) };
            let zp_at = |index: usize| -> f32 {
                if bits == 4 {
                    let row = index / nblocks as usize;
                    let col = index % nblocks as usize;
                    let packed = zp_values[row * zp_cols + col / 2];
                    if col.is_multiple_of(2) {
                        (packed & 0x0f) as f32
                    } else {
                        (packed >> 4) as f32
                    }
                } else {
                    zp_values[index] as f32
                }
            };
            let shape = [big_n, nblocks];
            let biases = match scales.dtype {
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
                    let values = unsafe { matmulnbits_host_values::<u16>(scales.data, count) };
                    let biases: Vec<u16> = values
                        .enumerate()
                        .map(|(i, value)| {
                            half::f16::from_f32(-zp_at(i) * half::f16::from_bits(value).to_f32())
                                .to_bits()
                        })
                        .collect();
                    Array::from_data(
                        biases.as_ptr() as *const c_void,
                        &shape,
                        mlx::mlx_dtype__MLX_FLOAT16,
                    )
                }
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
                    let values = unsafe { matmulnbits_host_values::<u16>(scales.data, count) };
                    let biases: Vec<u16> = values
                        .enumerate()
                        .map(|(i, value)| {
                            half::bf16::from_f32(-zp_at(i) * half::bf16::from_bits(value).to_f32())
                                .to_bits()
                        })
                        .collect();
                    Array::from_data(
                        biases.as_ptr() as *const c_void,
                        &shape,
                        mlx::mlx_dtype__MLX_BFLOAT16,
                    )
                }
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
                    let values = unsafe { matmulnbits_host_values::<f32>(scales.data, count) };
                    let biases: Vec<f32> = values
                        .enumerate()
                        .map(|(i, value)| -zp_at(i) * value)
                        .collect();
                    Array::from_data(
                        biases.as_ptr() as *const c_void,
                        &shape,
                        mlx::mlx_dtype__MLX_FLOAT32,
                    )
                }
                _ => {
                    return Err("MatMulNBits: scales must be fp16, bf16, or fp32".to_string());
                }
            };
            Ok(biases)
        });
    }

    let zpf = matmulnbits_zero_points(ctx, n, big_n, nblocks, bits)?;
    let zpf = ctx.astype(zpf, ctx.dtype_of(scales2d))?;
    let neg_zp = ctx.unary(mlx::mlx_negative, zpf)?;
    let biases = mul(ctx, neg_zp, scales2d)?;
    if constant && promote_to_f32 {
        ctx.cache_contiguous(key, biases)
    } else {
        Ok(biases)
    }
}

pub(super) fn matmulnbits_large_dequant_scale_key(
    n: &NodeDesc,
    big_n: i64,
    nblocks: i32,
    repeats: i32,
    bits: i64,
) -> String {
    format!(
        "{}#{}#large_dequant_scales#{big_n}x{nblocks}x{repeats}b{bits}",
        n.inputs[2].cache_key(),
        n.inputs
            .get(3)
            .filter(|_| present(n, 3))
            .map(|input| input.cache_key())
            .unwrap_or_default()
    )
}

pub(super) fn matmulnbits_large_dequant_supported(
    ctx: &TranslationContext,
    n: &NodeDesc,
    big_n: i64,
    nblocks: i32,
    block: i64,
    bits: i64,
) -> Result<bool, MlxError> {
    let constant =
        |input: &crate::engine::TensorRef| input.constant || input.source == Src::Initializer;
    if block <= 128
        || block % 128 != 0
        || !constant(&n.inputs[1])
        || !constant(&n.inputs[2])
        || std::env::var_os("ONNXRUNTIME_EP_MLX_NO_LARGE_BLOCK_DEQUANT")
            .is_some_and(|value| value != "0" && !value.is_empty())
    {
        return Ok(false);
    }
    let zero_points = if present(n, 3) {
        if !constant(&n.inputs[3]) {
            return Ok(false);
        }
        let host = ctx.raw_host(&n.inputs[3])?;
        if !is_uint8(host.dtype) {
            return Ok(false);
        }
        let pack = (8 / bits) as usize;
        let cols = (nblocks as usize).div_ceil(pack);
        let count = (big_n as usize) * cols;
        if host.count != count || host.data.is_null() {
            return Err(format!(
                "MatMulNBits: packed zero points must contain {count} bytes; check the N and K block geometry"
            ));
        }
        Some(unsafe { std::slice::from_raw_parts(host.data.cast::<u8>(), count) })
    } else {
        None
    };
    let repeats = (block / 128) as i32;
    if ctx
        .cache_get(&matmulnbits_large_dequant_scale_key(
            n, big_n, nblocks, repeats, bits,
        ))
        .is_some()
    {
        return Ok(true);
    }
    let scales = ctx.raw_host(&n.inputs[2])?;
    let count = (big_n as usize) * (nblocks as usize);
    if scales.count != count || (count != 0 && scales.data.is_null()) {
        return Err(format!(
            "MatMulNBits: constant scales must contain {count} values; check the N and K block geometry"
        ));
    }
    // Native affine dequantization forms q*scale and -zp*scale separately.
    // Exclude nonfinite, underflow-prone, or overflowing intermediates.
    let safe = |value: f32, limit: f32| {
        value.is_finite()
            && (value == 0.0 || value.abs() >= f32::MIN_POSITIVE)
            && f64::from(value.abs()) * ((1u64 << bits) - 1) as f64 <= f64::from(limit)
    };
    let valid = match scales.dtype {
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
            let mut values = unsafe { matmulnbits_host_values::<u16>(scales.data, count) };
            values.all(|v| safe(half::f16::from_bits(v).to_f32(), 65504.0))
        }
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => {
            let mut values = unsafe { matmulnbits_host_values::<u16>(scales.data, count) };
            values.all(|v| {
                safe(
                    half::bf16::from_bits(v).to_f32(),
                    f32::from_bits(0x7f7f0000),
                )
            })
        }
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
            let values = unsafe { matmulnbits_host_values::<f32>(scales.data, count) };
            values.enumerate().all(|(index, value)| {
                if !safe(value, f32::MAX) {
                    return false;
                }
                let Some(zps) = zero_points else {
                    return true;
                };
                let pack = (8 / bits) as usize;
                let cols = (nblocks as usize).div_ceil(pack);
                let row = index / nblocks as usize;
                let col = index % nblocks as usize;
                let packed = zps[row * cols + col / pack];
                let zp = (packed >> ((col % pack) * bits as usize)) & ((1u16 << bits) - 1) as u8;
                f64::from(value * f32::from(zp)) == f64::from(value) * f64::from(zp)
            })
        }
        _ => return Err("MatMulNBits: scales must be fp16, bf16, or fp32".to_string()),
    };
    Ok(valid)
}

pub(super) fn matmulnbits_repeat_groups(
    ctx: &mut TranslationContext,
    values: mlx::mlx_array,
    key: String,
    repeats: i32,
) -> Result<mlx::mlx_array, MlxError> {
    if let Some(cached) = ctx.cache_get(&key) {
        return Ok(cached);
    }
    let expanded =
        ctx.emit(|res, stream| unsafe { mlx::mlx_repeat_axis(res, values, repeats, 1, stream) })?;
    ctx.cache_contiguous(key, expanded)
}

/// Above this many activation rows the dense dequantize + matmul route is faster than the
/// row-at-a-time exact GEMV (measured on Qwen2.5-1.5B projection shapes).
pub(super) const EXACT_QGEMV_MAX_ROWS: i32 = 8;

/// The exact GEMV is chosen from the traced row count. MatMulNBits reshapes activations to a fixed
/// `[m, K]`, so neither shapeless nor shape-keyed replay can reach it with a different `m`.
pub(super) fn exact_qgemv_eligible(
    ctx: &TranslationContext,
    m: i32,
    bits: i64,
) -> Result<bool, MlxError> {
    Ok((1..=EXACT_QGEMV_MAX_ROWS).contains(&m)
        && matches!(bits, 2 | 4 | 8)
        && !std::env::var_os("ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV")
            .is_some_and(|value| value != "0" && !value.is_empty())
        && metal::is_gpu(ctx)?)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn exact_qgemv(
    ctx: &mut TranslationContext,
    x: mlx::mlx_array,
    w: mlx::mlx_array,
    scales: mlx::mlx_array,
    biases: mlx::mlx_array,
    n: i32,
    bits: i32,
    group: i32,
) -> Result<mlx::mlx_array, MlxError> {
    super::super::shapeless::gemv(ctx,[x,w,scales,biases],n,bits,group)
        .map_err(|e|format!("MatMulNBits: exact large-block GEMV failed ({e}); set ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV=1 to use dequantize + matmul instead"))
}

pub(super) fn matmulnbits_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let k = *n.ints.get("K").ok_or("MatMulNBits: missing K")?;
    let big_n = *n.ints.get("N").ok_or("MatMulNBits: missing N")?;
    let block = n.ints.get("block_size").copied().unwrap_or(32);
    let bits = n.ints.get("bits").copied().unwrap_or(4);
    if block <= 0 {
        return Err("MatMulNBits: bad block_size".to_string());
    }
    let nblocks = ((k + block - 1) / block) as i32;
    let padded_k = i64::from(nblocks) * block;
    let has_zp = present(n, 3);

    let a = ctx.resolve(&n.inputs[0])?;
    let ashape = ctx.shape_of(a);
    if ashape.last().copied() != Some(k as i32) {
        return Err("MatMulNBits: activation last dimension must equal K".to_string());
    }
    let mut m: i32 = 1;
    for &d in &ashape[..ashape.len().saturating_sub(1)] {
        m *= d;
    }
    let act_dt = ctx.dtype_of(a);

    // Host repacking must never capture live boundary/intermediate bytes as trace constants.
    // Mutable weights use graph dequantization, including inside compiled replay.
    let large_block = matmulnbits_large_dequant_supported(ctx, n, big_n, nblocks, block, bits)?;
    let supported = large_block
        || (matches!(block, 32 | 64 | 128)
            && (n.inputs[1].constant || n.inputs[1].source == Src::Initializer));
    let y = if supported {
        // Reuse the packed uint32 weight and affine parameters across native paths.
        let w = matmulnbits_repack(ctx, n, big_n, k, block, bits)?;
        let mut scales2d = matmulnbits_scales(ctx, n, big_n as i32, nblocks)?;
        let use_nax_std_int4 = !large_block
            && !has_zp
            && bits == 4
            && block == 32
            && act_dt == mlx::mlx_dtype__MLX_FLOAT16
            && ctx.dtype_of(scales2d) == mlx::mlx_dtype__MLX_FLOAT16
            && big_n % 32 == 0
            && k % 32 == 0
            && (1..=16).contains(&m)
            && crate::ops::packed_matmul::supports_nax_matmul(ctx);
        if use_nax_std_int4 {
            let a2 = ctx.reshape(a, &[m, k as i32])?;
            ctx.mark_fast("mlx_nax_std_int4_matmul");
            crate::ops::packed_matmul::nax_std_int4_matmul(
                ctx,
                a2,
                w,
                scales2d,
                big_n as i32,
                k as i32,
            )?
        } else {
            // Computing -zp*scale in fp16/bf16 can erase a large fraction of a
            // near-zero weight. Dequantize with fp32 parameters, then round the weight to the
            // activation dtype before the dense matmul.
            let promote_to_f32 = large_block && has_zp && act_dt != mlx::mlx_dtype__MLX_FLOAT32;
            if promote_to_f32 {
                scales2d = ctx.cache_astype(
                    format!(
                        "{}#large_dequant_fp32_scales#{big_n}x{nblocks}",
                        n.inputs[2].cache_key()
                    ),
                    scales2d,
                    mlx::mlx_dtype__MLX_FLOAT32,
                )?;
            }
            let mut biases = if has_zp {
                matmulnbits_asymmetric_biases(
                    ctx,
                    n,
                    big_n as i32,
                    nblocks,
                    bits,
                    scales2d,
                    promote_to_f32,
                )?
            } else {
                matmulnbits_symmetric_biases(ctx, n, big_n as i32, nblocks, bits, scales2d)?
            };
            let group = if large_block {
                let repeats = (block / 128) as i32;
                scales2d = matmulnbits_repeat_groups(
                    ctx,
                    scales2d,
                    matmulnbits_large_dequant_scale_key(n, big_n, nblocks, repeats, bits),
                    repeats,
                )?;
                let bias_key = format!(
                    "{}#{}#large_dequant_biases#{big_n}x{nblocks}x{repeats}b{bits}",
                    n.inputs[2].cache_key(),
                    n.inputs
                        .get(3)
                        .filter(|_| has_zp)
                        .map(|input| input.cache_key())
                        .unwrap_or_default()
                );
                biases = matmulnbits_repeat_groups(ctx, biases, bias_key, repeats)?;
                128
            } else {
                block
            };

            if explicit_fp16_qmm_eligible(
                ctx,
                ashape.len(),
                m,
                block,
                bits,
                act_dt,
                ctx.dtype_of(scales2d),
                ctx.dtype_of(biases),
                ctx.dtype_of(w),
            ) {
                // MLX intentionally requires callers to select FP16 computation explicitly. Share one
                // activation cast across sibling projections, cast constant-derived quantization
                // parameters inside the compiled closure, and restore the ONNX BF16 output contract.
                let a_fp16 = ctx.astype_once(a, mlx::mlx_dtype__MLX_FLOAT16)?;
                let a2_fp16 = ctx.reshape(a_fp16, &[m, k as i32])?;
                let a2_fp16 = pad_last_dim(
                    ctx,
                    a2_fp16,
                    (padded_k - k) as i32,
                    mlx::mlx_dtype__MLX_FLOAT16,
                )?;
                let scales_constant =
                    n.inputs[2].constant || n.inputs[2].source == Src::Initializer;
                let biases_constant = scales_constant
                    && (!has_zp || n.inputs[3].constant || n.inputs[3].source == Src::Initializer);
                let scales_fp16 = if scales_constant {
                    ctx.cache_astype(
                        format!("{}#qs_fp16#{big_n}x{nblocks}", n.inputs[2].cache_key()),
                        scales2d,
                        mlx::mlx_dtype__MLX_FLOAT16,
                    )?
                } else {
                    ctx.astype_once(scales2d, mlx::mlx_dtype__MLX_FLOAT16)?
                };
                let biases_fp16 = if biases_constant {
                    ctx.cache_astype(
                        format!(
                            "{}#{}#qb_fp16#{big_n}x{nblocks}b{bits}",
                            n.inputs[2].cache_key(),
                            n.inputs
                                .get(3)
                                .map(|input| input.cache_key())
                                .unwrap_or_default()
                        ),
                        biases,
                        mlx::mlx_dtype__MLX_FLOAT16,
                    )?
                } else {
                    ctx.astype_once(biases, mlx::mlx_dtype__MLX_FLOAT16)?
                };
                let y_fp16 = quantized_matmul(
                    ctx,
                    a2_fp16,
                    w,
                    scales_fp16,
                    biases_fp16,
                    [block, bits],
                    true,
                )?;
                let y = ctx.astype(y_fp16, mlx::mlx_dtype__MLX_BFLOAT16)?;
                ctx.mark_fast("mlx_quantized_matmul_fp16");
                y
            } else {
                let a2 = ctx.reshape(a, &[m, k as i32])?;
                let a2 = pad_last_dim(ctx, a2, (padded_k - k) as i32, act_dt)?;
                if large_block && exact_qgemv_eligible(ctx, m, bits)? {
                    ctx.mark_fast("mlx_exact_large_block_gemv");
                    exact_qgemv(
                        ctx,
                        a2,
                        w,
                        scales2d,
                        biases,
                        big_n as i32,
                        bits as i32,
                        group as i32,
                    )?
                } else if large_block {
                    let group_size = mlx::mlx_optional_int_ {
                        value: group as i32,
                        has_value: true,
                    };
                    let bit_width = mlx::mlx_optional_int_ {
                        value: bits as i32,
                        has_value: true,
                    };
                    let output_dtype = mlx::mlx_optional_dtype {
                        value: act_dt,
                        has_value: true,
                    };
                    let empty = mlx::mlx_array {
                        ctx: std::ptr::null_mut(),
                    };
                    let weight = ctx.emit(|res, stream| unsafe {
                        mlx::mlx_dequantize(
                            res,
                            w,
                            scales2d,
                            biases,
                            group_size,
                            bit_width,
                            c"affine".as_ptr(),
                            empty,
                            output_dtype,
                            stream,
                        )
                    })?;
                    let transposed = ctx.transpose(weight, &[1, 0])?;
                    ctx.mark_fast("mlx_dequantize_large_block_matmul");
                    ctx.binary(mlx::mlx_matmul, a2, transposed)?
                } else {
                    ctx.mark_fast("mlx_quantized_matmul");
                    quantized_matmul(ctx, a2, w, scales2d, biases, [group, bits], true)?
                }
            }
        }
    } else {
        let a2 = ctx.reshape(a, &[m, k as i32])?;
        let a2 = pad_last_dim(ctx, a2, (padded_k - k) as i32, act_dt)?;
        // Unsupported block sizes or live/unsafe parameters stay in the graph.
        // Dequant + dense matmul run in the activation's float dtype (fp16/bf16 halves the weight
        // bytes + speeds the matmul; fp32 activations keep fp32 — no change).
        let comp_dt = compute_float_dtype(act_dt);
        ctx.mark_composed(format!(
            "block_size {block} or live/unsafe quantization parameters require dequant + dense matmul ({})",
            crate::engine::dtype_name(comp_dt)
        ));
        let wpacked = ctx.resolve(&n.inputs[1])?;
        let wflat = ctx.reshape(wpacked, &[big_n as i32, (padded_k * bits / 8) as i32])?;
        let q = unpack_bits(ctx, wflat, bits)?;
        let qf = ctx.astype(q, comp_dt)?;
        let centered = if has_zp {
            let zpf = matmulnbits_zero_points(ctx, n, big_n as i32, nblocks, bits)?;
            let zpf = ctx.astype(zpf, comp_dt)?;
            let zp_full = broadcast_blocks(ctx, zpf, big_n as i32, nblocks, block as i32)?;
            sub(ctx, qf, zp_full)?
        } else {
            let mid_f = f32(ctx, (1i64 << (bits - 1)) as f32);
            let mid = ctx.astype(mid_f, comp_dt)?;
            sub(ctx, qf, mid)?
        };
        let scales2d = matmulnbits_scales(ctx, n, big_n as i32, nblocks)?;
        let scales2d = ctx.astype(scales2d, comp_dt)?;
        let sc_full = broadcast_blocks(ctx, scales2d, big_n as i32, nblocks, block as i32)?;
        let wdeq = mul(ctx, centered, sc_full)?; // [N, K] comp_dt
        let wt = ctx.transpose(wdeq, &[1, 0])?; // [K, N]
        let a2c = ctx.astype(a2, comp_dt)?;
        ctx.binary(mlx::mlx_matmul, a2c, wt)?
    };

    // Restore leading dims with N as the last dim.
    let mut oshape: Vec<i32> = ashape.clone();
    if let Some(last) = oshape.last_mut() {
        *last = big_n as i32;
    } else {
        oshape.push(big_n as i32);
    }
    let mut out = ctx.reshape(y, &oshape)?;
    if present(n, 5) {
        let bias = ctx.resolve(&n.inputs[5])?;
        out = ctx.add(out, bias)?;
    }
    ctx.bind(&n.outputs[0], out);
    Ok(())
}
