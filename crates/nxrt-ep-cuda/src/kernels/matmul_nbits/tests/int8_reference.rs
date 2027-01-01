use super::*;

pub(super) fn zc_env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Deterministic int4/fp16 decode GEMV inputs for the #864 zero-copy probe.
/// Mirrors the block-32 asymmetric (`zp`) layout the real `qwen14b-zp`
/// decode path feeds `matmul_nbits_gemv_f16_scales_f16_zp` / its split-K
/// sibling: `packed` is `n * k_blocks * blob_size` bytes (two int4 nibbles
/// per byte), `scales` is fp16, `zero_points` is a per-(col, block) nibble.
#[allow(clippy::type_complexity)]
pub(super) fn zc_make_inputs(
    k: usize,
    n: usize,
    block_size: usize,
) -> (Vec<f16>, Vec<u8>, Vec<f16>, Vec<u8>) {
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;
    let zp_row_bytes = k_blocks.div_ceil(2);

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let mut activation = vec![f16::ZERO; k];
    for slot in activation.iter_mut() {
        *slot = f16::from_f32(next());
    }

    // Packed int4 codes, two nibbles per byte, laid out exactly as the
    // kernel unpacks: `packed[(col * k_blocks + block) * blob_size + pair]`.
    let mut packed = vec![0u8; n * k_blocks * blob_size];
    for byte in packed.iter_mut() {
        let low = ((next() * 0.5 + 0.5) * 15.0).round().clamp(0.0, 15.0) as u8;
        let high = ((next() * 0.5 + 0.5) * 15.0).round().clamp(0.0, 15.0) as u8;
        *byte = low | (high << 4);
    }

    let mut scales = vec![f16::ZERO; n * k_blocks];
    for slot in scales.iter_mut() {
        *slot = f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5));
    }

    // Asymmetric per-(col, block) int4 zero points, packed low/high nibble.
    let mut zp_packed = vec![0u8; n * zp_row_bytes];
    for col in 0..n {
        for block in 0..k_blocks {
            let code = ((next() * 0.5 + 0.5) * 15.0).round().clamp(0.0, 15.0) as u8;
            let byte = &mut zp_packed[col * zp_row_bytes + block / 2];
            if block & 1 == 0 {
                *byte = (*byte & 0xf0) | code;
            } else {
                *byte = (*byte & 0x0f) | (code << 4);
            }
        }
    }

    (activation, packed, scales, zp_packed)
}

pub(super) fn zc_kernel(
    runtime: &Arc<CudaRuntime>,
    k: usize,
    n: usize,
    block_size: usize,
) -> MatMulNBitsKernel {
    MatMulNBitsKernel {
        runtime: runtime.clone(),
        k,
        n,
        bits: 4,
        block_size,
        accuracy_level: 4,

        round_affine_weights: false,
        marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
        constant_inputs: [true; 8],
        interleaved_weight: arc_swap::ArcSwapOption::empty(),
        fold_bias_post_round: false,
        gate_up_swiglu: false,
        decomposed_silu: false,
        rmsnorm_prologue: false,
        rmsnorm_epsilon: 1e-5,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    }
}

/// Dequant-reference parity for the int8 (bits=8) fp16-activation decode
/// GEMV at arbitrary `(k, n)`. Exercises the vectorised four-lane/eight-block
/// path against an f64 oracle; `explicit_zp` toggles the symmetric zp=128
/// default versus an explicit per-block uint8 zero point.
pub(super) fn run_int8_parity_dims(
    k: usize,
    n: usize,
    block_size: usize,
    scales_fp16: bool,
    with_bias: bool,
    explicit_zp: bool,
) -> (f32, f32, f32, bool) {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping MatMulNBits int8 fp16 GEMV parity test: CUDA runtime unavailable");
        return (0.0, 0.0, 0.0, true);
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!(
            "skipping MatMulNBits int8 fp16 GEMV parity test: fp16 NVRTC headers unavailable"
        );
        return (0.0, 0.0, 0.0, true);
    }

    let k_blocks = k / block_size;
    let blob_size = block_size; // one byte per weight for bits=8

    let mut state = 0x243f_6a88_85a3_08d3u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let mut activation_f16 = vec![f16::ZERO; k];
    let mut activation_ref = vec![0.0f32; k];
    for (dst_h, dst_f) in activation_f16.iter_mut().zip(activation_ref.iter_mut()) {
        let h = f16::from_f32(next());
        *dst_h = h;
        *dst_f = h.to_f32();
    }

    // int8 quant codes (0..255), one byte per weight in [n, k_blocks, 32].
    let mut quant = vec![0u8; n * k];
    for value in quant.iter_mut() {
        *value = ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    let mut packed = vec![0u8; n * k_blocks * blob_size];
    for col in 0..n {
        for block in 0..k_blocks {
            for within in 0..block_size {
                packed[(col * k_blocks + block) * blob_size + within] =
                    quant[col * k + block * block_size + within];
            }
        }
    }

    // Explicit per-block uint8 zero points, or the symmetric 128 default.
    let mut zero_points = vec![0u8; n * k_blocks];
    if explicit_zp {
        for zp in zero_points.iter_mut() {
            *zp = ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    let zp_ref = |col: usize, block: usize| -> i32 {
        if explicit_zp {
            zero_points[col * k_blocks + block] as i32
        } else {
            128
        }
    };

    let mut scale_ref = vec![0.0f32; n * k_blocks];
    let mut scale_f16 = vec![f16::ZERO; n * k_blocks];
    let mut scale_f32 = vec![0.0f32; n * k_blocks];
    for i in 0..n * k_blocks {
        let raw = 0.015 + 0.01 * (next() * 0.5 + 0.5);
        if scales_fp16 {
            let h = f16::from_f32(raw);
            scale_f16[i] = h;
            scale_ref[i] = h.to_f32();
        } else {
            scale_f32[i] = raw;
            scale_ref[i] = raw;
        }
    }

    let mut bias_f16 = vec![f16::ZERO; n];
    let mut bias_ref = vec![0.0f32; n];
    if with_bias {
        for (h, f) in bias_f16.iter_mut().zip(bias_ref.iter_mut()) {
            let value = f16::from_f32(next());
            *h = value;
            *f = value.to_f32();
        }
    }

    let mut expected = vec![0.0f32; n];
    for col in 0..n {
        let mut acc = 0.0f64;
        for block in 0..k_blocks {
            let scale = scale_ref[col * k_blocks + block] as f64;
            let zp = zp_ref(col, block);
            for within in 0..block_size {
                let depth = block * block_size + within;
                let q = quant[col * k + depth] as i32 - zp;
                acc += activation_ref[depth] as f64 * q as f64 * scale;
            }
        }
        if with_bias {
            acc += bias_ref[col] as f64;
        }
        expected[col] = acc as f32;
    }

    let activation_dev = runtime.alloc_raw(activation_f16.len() * 2).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime
        .alloc_raw(n * k_blocks * if scales_fp16 { 2 } else { 4 })
        .unwrap();
    let zp_dev = runtime.alloc_raw(zero_points.len()).unwrap();
    let bias_dev = runtime.alloc_raw(n * 2).unwrap();
    let output_dev = runtime.alloc_raw(n * 2).unwrap();

    // SAFETY: device buffers were sized to hold each source slice.
    unsafe {
        runtime
            .htod(as_bytes(&activation_f16), activation_dev)
            .unwrap();
        runtime.htod(&packed, packed_dev).unwrap();
        if scales_fp16 {
            runtime.htod(as_bytes(&scale_f16), scales_dev).unwrap();
        } else {
            runtime.htod(as_bytes(&scale_f32), scales_dev).unwrap();
        }
        if explicit_zp {
            runtime.htod(&zero_points, zp_dev).unwrap();
        }
        if with_bias {
            runtime.htod(as_bytes(&bias_f16), bias_dev).unwrap();
        }
    }

    let a_shape = [1usize, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let zp_shape = [n, k_blocks];
    let zp_strides = [k_blocks as i64, 1];
    let bias_shape = [n];
    let bias_strides = [1i64];
    let y_shape = [1usize, n];
    let y_strides = [n as i64, 1];

    let scales_dtype = if scales_fp16 {
        DataType::Float16
    } else {
        DataType::Float32
    };
    let device = DeviceId::cuda(0);
    let mut inputs = vec![
        TensorView::new(
            device_ptr(activation_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_dev),
            scales_dtype,
            &scales_shape,
            &scales_strides,
            device,
        ),
    ];
    if explicit_zp || with_bias {
        inputs.push(if explicit_zp {
            TensorView::new(
                device_ptr(zp_dev),
                DataType::Uint8,
                &zp_shape,
                &zp_strides,
                device,
            )
        } else {
            TensorView::absent(DataType::Uint8)
        });
    }
    if with_bias {
        inputs.push(TensorView::absent(DataType::Int32));
        inputs.push(TensorView::new(
            device_ptr(bias_dev),
            DataType::Float16,
            &bias_shape,
            &bias_strides,
            device,
        ));
    }

    let mut outputs = [TensorMut::new(
        device_ptr_mut(output_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    )];

    let kernel = MatMulNBitsKernel {
        runtime: runtime.clone(),
        k,
        n,
        bits: 8,
        block_size,
        accuracy_level: 4,

        round_affine_weights: false,
        marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
        constant_inputs: [true; 8],
        interleaved_weight: arc_swap::ArcSwapOption::empty(),
        fold_bias_post_round: false,
        gate_up_swiglu: false,
        decomposed_silu: false,
        rmsnorm_prologue: false,
        rmsnorm_epsilon: 1e-5,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    };
    run_with_prepared_workspace(&kernel, &inputs, &mut outputs).unwrap();
    runtime.synchronize().unwrap();

    assert!(
        kernel.last_call_capture_safe.load(Ordering::Relaxed),
        "int8 decode GEMV must report capture-safe"
    );

    let mut got_f16 = vec![f16::ZERO; n];
    // SAFETY: `output_dev` holds `n` fp16 values.
    unsafe {
        runtime
            .dtoh(as_bytes_mut(&mut got_f16), output_dev)
            .unwrap();
    }

    // SAFETY: each pointer came from this runtime's `alloc_raw` and is freed once.
    unsafe {
        runtime.free_raw(activation_dev).unwrap();
        runtime.free_raw(packed_dev).unwrap();
        runtime.free_raw(scales_dev).unwrap();
        runtime.free_raw(zp_dev).unwrap();
        runtime.free_raw(bias_dev).unwrap();
        runtime.free_raw(output_dev).unwrap();
    }

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut max_out = 0.0f32;
    let mut all_finite = true;
    for (g16, e) in got_f16.iter().zip(expected.iter()) {
        let g = g16.to_f32();
        if !g.is_finite() {
            all_finite = false;
        }
        let abs = (g - e).abs();
        let rel = abs / e.abs().max(1e-1);
        worst_abs = worst_abs.max(abs);
        worst_rel = worst_rel.max(rel);
        max_out = max_out.max(e.abs());
    }
    (worst_abs, worst_rel, max_out, all_finite)
}

/// Int8 (bits=8) **fp32-activation** decode GEMV harness. The Foundry
/// Qwen3-0.6B artifact emits fp32 activations, so its 105
/// `MatMulNBits(bits=8, block_size=128)` decode nodes take the fp32 `run`
/// path (`launch_f32_gemv` → `matmul_nbits_gemv_f32`), not the fp16
/// `run_f16` path. This exercises the general-block-size fp32 kernel branch
/// against an f64 dequant oracle and asserts the launch stays capture-safe.
pub(super) fn run_int8_f32_parity_dims(
    k: usize,
    n: usize,
    block_size: usize,
    with_bias: bool,
    explicit_zp: bool,
) -> (f32, f32, f32, bool) {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping MatMulNBits int8 f32 GEMV parity test: CUDA runtime unavailable");
        return (0.0, 0.0, 0.0, true);
    };

    let k_blocks = k / block_size;
    let blob_size = block_size; // one byte per weight for bits=8

    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let mut activation = vec![0.0f32; k];
    for value in activation.iter_mut() {
        *value = next();
    }

    let mut quant = vec![0u8; n * k];
    for value in quant.iter_mut() {
        *value = ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    let mut packed = vec![0u8; n * k_blocks * blob_size];
    for col in 0..n {
        for block in 0..k_blocks {
            for within in 0..block_size {
                packed[(col * k_blocks + block) * blob_size + within] =
                    quant[col * k + block * block_size + within];
            }
        }
    }

    let mut zero_points = vec![0u8; n * k_blocks];
    if explicit_zp {
        for zp in zero_points.iter_mut() {
            *zp = ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    let zp_ref = |col: usize, block: usize| -> i32 {
        if explicit_zp {
            zero_points[col * k_blocks + block] as i32
        } else {
            128
        }
    };

    let mut scale = vec![0.0f32; n * k_blocks];
    for value in scale.iter_mut() {
        *value = 0.015 + 0.01 * (next() * 0.5 + 0.5);
    }

    let mut bias = vec![0.0f32; n];
    if with_bias {
        for value in bias.iter_mut() {
            *value = next();
        }
    }

    let mut expected = vec![0.0f32; n];
    for col in 0..n {
        let mut acc = 0.0f64;
        for block in 0..k_blocks {
            let s = scale[col * k_blocks + block] as f64;
            let zp = zp_ref(col, block);
            for within in 0..block_size {
                let depth = block * block_size + within;
                let q = quant[col * k + depth] as i32 - zp;
                acc += activation[depth] as f64 * q as f64 * s;
            }
        }
        if with_bias {
            acc += bias[col] as f64;
        }
        expected[col] = acc as f32;
    }

    let activation_dev = runtime.alloc_raw(activation.len() * 4).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime.alloc_raw(scale.len() * 4).unwrap();
    let zp_dev = runtime.alloc_raw(zero_points.len().max(1)).unwrap();
    let bias_dev = runtime.alloc_raw(n * 4).unwrap();
    let output_dev = runtime.alloc_raw(n * 4).unwrap();

    // SAFETY: device buffers were sized to hold each source slice.
    unsafe {
        runtime.htod(as_bytes(&activation), activation_dev).unwrap();
        runtime.htod(&packed, packed_dev).unwrap();
        runtime.htod(as_bytes(&scale), scales_dev).unwrap();
        if explicit_zp {
            runtime.htod(&zero_points, zp_dev).unwrap();
        }
        if with_bias {
            runtime.htod(as_bytes(&bias), bias_dev).unwrap();
        }
    }

    let a_shape = [1usize, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let zp_shape = [n, k_blocks];
    let zp_strides = [k_blocks as i64, 1];
    let bias_shape = [n];
    let bias_strides = [1i64];
    let y_shape = [1usize, n];
    let y_strides = [n as i64, 1];

    let device = DeviceId::cuda(0);
    let mut inputs = vec![
        TensorView::new(
            device_ptr(activation_dev),
            DataType::Float32,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_dev),
            DataType::Float32,
            &scales_shape,
            &scales_strides,
            device,
        ),
    ];
    if explicit_zp || with_bias {
        inputs.push(if explicit_zp {
            TensorView::new(
                device_ptr(zp_dev),
                DataType::Uint8,
                &zp_shape,
                &zp_strides,
                device,
            )
        } else {
            TensorView::absent(DataType::Uint8)
        });
    }
    if with_bias {
        inputs.push(TensorView::absent(DataType::Int32));
        inputs.push(TensorView::new(
            device_ptr(bias_dev),
            DataType::Float32,
            &bias_shape,
            &bias_strides,
            device,
        ));
    }

    let mut outputs = [TensorMut::new(
        device_ptr_mut(output_dev),
        DataType::Float32,
        &y_shape,
        &y_strides,
        device,
    )];

    let kernel = MatMulNBitsKernel {
        runtime: runtime.clone(),
        k,
        n,
        bits: 8,
        block_size,
        accuracy_level: 4,

        round_affine_weights: false,
        marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
        constant_inputs: [true; 8],
        interleaved_weight: arc_swap::ArcSwapOption::empty(),
        fold_bias_post_round: false,
        gate_up_swiglu: false,
        decomposed_silu: false,
        rmsnorm_prologue: false,
        rmsnorm_epsilon: 1e-5,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    };
    run_with_prepared_workspace(&kernel, &inputs, &mut outputs).unwrap();
    runtime.synchronize().unwrap();

    assert!(
        kernel.last_call_capture_safe.load(Ordering::Relaxed),
        "int8 f32 decode GEMV must report capture-safe"
    );

    let mut got = vec![0.0f32; n];
    // SAFETY: `output_dev` holds `n` fp32 values.
    unsafe {
        runtime.dtoh(as_bytes_mut(&mut got), output_dev).unwrap();
    }

    // SAFETY: each pointer came from this runtime's `alloc_raw` and is freed once.
    unsafe {
        runtime.free_raw(activation_dev).unwrap();
        runtime.free_raw(packed_dev).unwrap();
        runtime.free_raw(scales_dev).unwrap();
        runtime.free_raw(zp_dev).unwrap();
        runtime.free_raw(bias_dev).unwrap();
        runtime.free_raw(output_dev).unwrap();
    }

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut max_out = 0.0f32;
    let mut all_finite = true;
    for (g, e) in got.iter().zip(expected.iter()) {
        if !g.is_finite() {
            all_finite = false;
        }
        let abs = (g - e).abs();
        let rel = abs / e.abs().max(1e-1);
        worst_abs = worst_abs.max(abs);
        worst_rel = worst_rel.max(rel);
        max_out = max_out.max(e.abs());
    }
    (worst_abs, worst_rel, max_out, all_finite)
}

/// Runs a structurally-selected block-128 specialization and the generic
/// `matmul_nbits_gemv_f32` kernel on identical device buffers and
/// returns `(mismatching_columns, all_finite)`. The specialization only
/// rewrites address arithmetic (shift instead of divide/modulo, hoisted
/// per-column base, dropped bit-width branch) — the per-thread depth stride,
/// per-element fp32 expression, and block reduction are unchanged, so every
/// output column must be **bit-for-bit identical**. Includes partial final
/// K-blocks (`k` not a multiple of 128) to exercise the padded weight row.
pub(super) fn run_f32_block128_byte_identity(
    bits: usize,
    k: usize,
    n: usize,
    with_bias: bool,
    explicit_zp: bool,
) -> (usize, bool) {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!(
            "skipping MatMulNBits int{bits} f32 block-128 byte-identity test: CUDA runtime unavailable"
        );
        return (0, true);
    };

    let block_size = 128usize;
    let k_blocks = k.div_ceil(block_size);
    let blob_size = block_size * bits / 8;
    let zp_row_bytes = (k_blocks * bits).div_ceil(8);

    let mut state = 0x0bad_c0de_1234_5678u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let mut activation = vec![0.0f32; k];
    for value in activation.iter_mut() {
        *value = next();
    }

    // Packed weights are stored per padded K-block row (`k_blocks * blob_size`
    // bytes per column); only depths `< k` are ever read.
    let mut packed = vec![0u8; n * k_blocks * blob_size];
    for value in packed.iter_mut() {
        *value = ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    }

    let mut zero_points = vec![0u8; n * zp_row_bytes];
    if explicit_zp {
        for zp in zero_points.iter_mut() {
            *zp = ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }

    let mut scale = vec![0.0f32; n * k_blocks];
    for value in scale.iter_mut() {
        *value = 0.015 + 0.01 * (next() * 0.5 + 0.5);
    }

    let mut bias = vec![0.0f32; n];
    if with_bias {
        for value in bias.iter_mut() {
            *value = next();
        }
    }

    let activation_dev = runtime.alloc_raw(activation.len() * 4).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime.alloc_raw(scale.len() * 4).unwrap();
    let zp_dev = runtime.alloc_raw(zero_points.len().max(1)).unwrap();
    let bias_dev = runtime.alloc_raw(n * 4).unwrap();
    let spec_dev = runtime.alloc_raw(n * 4).unwrap();
    let generic_dev = runtime.alloc_raw(n * 4).unwrap();

    // SAFETY: device buffers were sized to hold each source slice.
    unsafe {
        runtime.htod(as_bytes(&activation), activation_dev).unwrap();
        runtime.htod(&packed, packed_dev).unwrap();
        runtime.htod(as_bytes(&scale), scales_dev).unwrap();
        if explicit_zp {
            runtime.htod(&zero_points, zp_dev).unwrap();
        }
        if with_bias {
            runtime.htod(as_bytes(&bias), bias_dev).unwrap();
        }
    }

    let device = DeviceId::cuda(0);
    let a_shape = [1usize, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let zp_shape = [n, zp_row_bytes];
    let zp_strides = [zp_row_bytes as i64, 1];
    let bias_shape = [n];
    let bias_strides = [1i64];

    let activation_view = TensorView::new(
        device_ptr(activation_dev),
        DataType::Float32,
        &a_shape,
        &a_strides,
        device,
    );
    let packed_view = TensorView::new(
        device_ptr(packed_dev),
        DataType::Uint8,
        &b_shape,
        &b_strides,
        device,
    );
    let scales_view = TensorView::new(
        device_ptr(scales_dev),
        DataType::Float32,
        &scales_shape,
        &scales_strides,
        device,
    );
    let zp_view = explicit_zp.then(|| {
        TensorView::new(
            device_ptr(zp_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        )
    });
    let bias_view = with_bias.then(|| {
        TensorView::new(
            device_ptr(bias_dev),
            DataType::Float32,
            &bias_shape,
            &bias_strides,
            device,
        )
    });

    let y_shape = [1usize, n];
    let y_strides = [n as i64, 1];
    let mut spec_out = TensorMut::new(
        device_ptr_mut(spec_dev),
        DataType::Float32,
        &y_shape,
        &y_strides,
        device,
    );
    let mut generic_out = TensorMut::new(
        device_ptr_mut(generic_dev),
        DataType::Float32,
        &y_shape,
        &y_strides,
        device,
    );

    let kernel = MatMulNBitsKernel {
        runtime: runtime.clone(),
        k,
        n,
        bits,
        block_size,
        accuracy_level: 4,

        round_affine_weights: false,
        marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
        constant_inputs: [true; 8],
        interleaved_weight: arc_swap::ArcSwapOption::empty(),
        fold_bias_post_round: false,
        gate_up_swiglu: false,
        decomposed_silu: false,
        rmsnorm_prologue: false,
        rmsnorm_epsilon: 1e-5,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    };

    match bits {
        4 => kernel
            .launch_int4_f32_gemv_block128(
                &activation_view,
                &packed_view,
                &scales_view,
                zp_view
                    .as_ref()
                    .expect("int4 block-128 specialization requires zero points"),
                bias_view.as_ref(),
                &mut spec_out,
                k_blocks,
            )
            .unwrap(),
        8 => kernel
            .launch_int8_f32_gemv_block128(
                &activation_view,
                &packed_view,
                &scales_view,
                zp_view.as_ref(),
                bias_view.as_ref(),
                &mut spec_out,
                k_blocks,
            )
            .unwrap(),
        _ => unreachable!("byte-identity harness only supports int4/int8"),
    }
    kernel
        .launch_f32_gemv(
            &activation_view,
            &packed_view,
            &scales_view,
            zp_view.as_ref(),
            bias_view.as_ref(),
            &mut generic_out,
            k_blocks,
            blob_size,
            zp_row_bytes,
        )
        .unwrap();
    runtime.synchronize().unwrap();

    let mut spec = vec![0.0f32; n];
    let mut generic = vec![0.0f32; n];
    // SAFETY: both device buffers hold `n` fp32 values.
    unsafe {
        runtime.dtoh(as_bytes_mut(&mut spec), spec_dev).unwrap();
        runtime
            .dtoh(as_bytes_mut(&mut generic), generic_dev)
            .unwrap();
    }

    // SAFETY: each pointer came from this runtime's `alloc_raw`, freed once.
    unsafe {
        runtime.free_raw(activation_dev).unwrap();
        runtime.free_raw(packed_dev).unwrap();
        runtime.free_raw(scales_dev).unwrap();
        runtime.free_raw(zp_dev).unwrap();
        runtime.free_raw(bias_dev).unwrap();
        runtime.free_raw(spec_dev).unwrap();
        runtime.free_raw(generic_dev).unwrap();
    }

    let mut mismatches = 0usize;
    let mut all_finite = true;
    for (s, g) in spec.iter().zip(generic.iter()) {
        if !s.is_finite() {
            all_finite = false;
        }
        if s.to_bits() != g.to_bits() {
            mismatches += 1;
        }
    }
    (mismatches, all_finite)
}
