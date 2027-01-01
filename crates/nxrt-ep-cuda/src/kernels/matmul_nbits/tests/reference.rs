use super::*;

/// Direct fp16 GEMV parity against an f32/f64 dequant-and-matmul oracle that
/// is fed the **same fp16-rounded** activations and the same (fp16- or
/// f32-) rounded scales, so the residual covers only the kernel's documented
/// accumulation precision and fp16 output rounding — not input quantization,
/// which both sides share.
pub(super) fn run_parity(scales_fp16: bool, with_bias: bool) -> (f32, f32, f32, bool) {
    // K spans 128 block-32 groups (contraction depth 4096, near the model's
    // widest hidden path), N covers several 8-column CTAs plus a ragged tail.
    run_parity_dims(4096, 70, scales_fp16, with_bias, false)
}

/// Parametrized fp16 GEMV parity harness. `k` and `n` pick the projection
/// shape so callers can pin the exact production dims (e.g. Qwen2.5-1.5B's
/// gate/up K=1536,N=8960 and down-projection K=8960,N=1536) that select
/// different GEMV variants and block-count boundaries. `explicit_zp` toggles
/// the asymmetric per-block int4 zero-point path (see
/// [`run_parity_dims_block`]). Delegates to [`run_parity_dims_block`] with
/// the default block-32 layout.
pub(super) fn run_parity_dims(
    k: usize,
    n: usize,
    scales_fp16: bool,
    with_bias: bool,
    explicit_zp: bool,
) -> (f32, f32, f32, bool) {
    run_parity_dims_block(k, n, 32, scales_fp16, with_bias, explicit_zp)
}

/// Parametrized fp16 GEMV parity harness with an explicit `block_size`. The
/// tuned block-32 kernels and the model-agnostic general-block-size kernel
/// share this oracle; passing `block_size != 32` exercises the general
/// decode GEMV (`matmul_nbits_gemv_f16_general_bs`) against the same f64
/// dequant-and-matmul reference. `block_size` must be a power of two >= 16
/// and must divide `k`. `explicit_zp` supplies a non-uniform per-block int4
/// zero-point tensor (packed two block-nibbles per byte) instead of the
/// symmetric zp=8 default, so a zero-point indexing regression in the
/// general kernel's dequant path is caught.
pub(super) fn run_parity_dims_block(
    k: usize,
    n: usize,
    block_size: usize,
    scales_fp16: bool,
    with_bias: bool,
    explicit_zp: bool,
) -> (f32, f32, f32, bool) {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping MatMulNBits fp16 GEMV parity test: CUDA runtime unavailable");
        return (0.0, 0.0, 0.0, true);
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping MatMulNBits fp16 GEMV parity test: fp16 NVRTC headers unavailable");
        return (0.0, 0.0, 0.0, true);
    }

    let k_blocks = k / block_size;
    let blob_size = block_size / 2;
    let zp_row_bytes = k_blocks.div_ceil(2);

    // Deterministic LCG so the test is reproducible without extra crates.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    // fp16 activations (device input) plus their fp16-value-as-f32 twin so
    // the oracle consumes identical inputs.
    let mut activation_f16 = vec![f16::ZERO; k];
    let mut activation_ref = vec![0.0f32; k];
    for (dst_h, dst_f) in activation_f16.iter_mut().zip(activation_ref.iter_mut()) {
        let h = f16::from_f32(next());
        *dst_h = h;
        *dst_f = h.to_f32();
    }

    // int4 quant codes (0..15), packed two nibbles per byte in the exact
    // symmetric block-32 layout the kernel unpacks.
    let mut quant = vec![0u8; n * k];
    for value in quant.iter_mut() {
        *value = ((next() * 0.5 + 0.5) * 15.0).round().clamp(0.0, 15.0) as u8;
    }
    let mut packed = vec![0u8; n * k_blocks * blob_size];
    for col in 0..n {
        for block in 0..k_blocks {
            for pair in 0..blob_size {
                let low = quant[col * k + block * block_size + pair * 2] & 15;
                let high = quant[col * k + block * block_size + pair * 2 + 1] & 15;
                packed[(col * k_blocks + block) * blob_size + pair] = low | (high << 4);
            }
        }
    }

    // Explicit asymmetric int4 zero points: a non-uniform per-(col, block)
    // code in 0..15, packed two block-nibbles per byte exactly as the kernel
    // unpacks (`zp[col*zp_row_bytes + block/2]`, low nibble for even blocks).
    // The symmetric default (zp=8) is used when `explicit_zp` is false.
    let mut zp_codes = vec![8i32; n * k_blocks];
    let mut zp_packed = vec![0u8; n * zp_row_bytes];
    if explicit_zp {
        for code in zp_codes.iter_mut().take(n * k_blocks) {
            *code = ((next() * 0.5 + 0.5) * 15.0).round().clamp(0.0, 15.0) as i32;
        }
        for col in 0..n {
            for block in 0..k_blocks {
                let code = (zp_codes[col * k_blocks + block] & 15) as u8;
                let byte = &mut zp_packed[col * zp_row_bytes + block / 2];
                if block & 1 == 0 {
                    *byte = (*byte & 0xf0) | code;
                } else {
                    *byte = (*byte & 0x0f) | (code << 4);
                }
            }
        }
    }

    // Per (col, block) scales, rounded to the storage dtype so both paths use
    // the same scale value.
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

    // f64 dequant-and-matmul oracle over the shared fp16 activations.
    let mut expected = vec![0.0f32; n];
    for col in 0..n {
        let mut acc = 0.0f64;
        for block in 0..k_blocks {
            let scale = scale_ref[col * k_blocks + block] as f64;
            let zero_point = zp_codes[col * k_blocks + block];
            for within in 0..block_size {
                let depth = block * block_size + within;
                let q = quant[col * k + depth] as i32 - zero_point;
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
    let zp_dev = runtime.alloc_raw(zp_packed.len().max(1)).unwrap();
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
            runtime.htod(&zp_packed, zp_dev).unwrap();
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
    let zp_shape = [n, zp_row_bytes];
    let zp_strides = [zp_row_bytes as i64, 1];
    let zp_view = TensorView::new(
        device_ptr(zp_dev),
        DataType::Uint8,
        &zp_shape,
        &zp_strides,
        device,
    );
    // Slots: 3 = zero_points, 4 = g_idx, 5 = bias. Fill only up to the last
    // present optional input so the kernel's `optional_input` indexing holds.
    if explicit_zp {
        inputs.push(zp_view);
    } else if with_bias {
        inputs.push(TensorView::absent(DataType::Uint8));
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
    };
    // The default decode GEMV launch is a static grid that allocates
    // nothing, so it is capture-safe on the very first call. That only holds
    // with the dispatch levers OFF: `NXRT_INTERLEAVE_DEQUANT` routes
    // through `ensure_interleaved`, which allocates and interleaves the
    // packed weights on first sight and correctly reports that call
    // capture-unsafe. Hold the shared guard so the env-mutating interleave
    // test cannot flip the lever underneath this kernel run.
    let _levers = default_levers_guard();
    run_with_prepared_workspace(&kernel, &inputs, &mut outputs).unwrap();
    runtime.synchronize().unwrap();

    assert!(
        kernel.last_call_capture_safe.load(Ordering::Relaxed),
        "fp16 decode GEMV must report capture-safe"
    );
    drop(_levers);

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

/// Raw fp16 output of a symmetric (no zero-point, no bias) int4 decode GEMV
/// at an explicit `block_size`, used by the interleaved-dequant byte-identity
/// test. `interleave` toggles `NXRT_INTERLEAVE_DEQUANT`; the general
/// split-K heuristic is pinned OFF so the non-interleaved reference always
/// takes the wide-load multicol kernel that the interleaved path replaces.
/// Returns `None` when no CUDA device / fp16 NVRTC headers are available.
// Eight parameters is the point: this helper exists to sweep a matrix of
// independent route toggles, and naming each one at the call site is what
// makes the A/B tests below readable. Bundling them into a struct would
// move that matrix somewhere the reader has to go look for it.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_symmetric_block_raw(
    k: usize,
    n: usize,
    block_size: usize,
    scales_fp16: bool,
    interleave: bool,
    general_splitk: Option<bool>,
    pipeline: Option<bool>,
    prefetch: Option<bool>,
) -> Option<Vec<f16>> {
    let (_provider, runtime) = runtime()?;
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        return None;
    }

    let k_blocks = k / block_size;
    let blob_size = block_size / 2;

    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let mut activation_f16 = vec![f16::ZERO; k];
    for dst_h in activation_f16.iter_mut() {
        *dst_h = f16::from_f32(next());
    }
    let mut quant = vec![0u8; n * k];
    for value in quant.iter_mut() {
        *value = ((next() * 0.5 + 0.5) * 15.0).round().clamp(0.0, 15.0) as u8;
    }
    let mut packed = vec![0u8; n * k_blocks * blob_size];
    for col in 0..n {
        for block in 0..k_blocks {
            for pair in 0..blob_size {
                let low = quant[col * k + block * block_size + pair * 2] & 15;
                let high = quant[col * k + block * block_size + pair * 2 + 1] & 15;
                packed[(col * k_blocks + block) * blob_size + pair] = low | (high << 4);
            }
        }
    }
    let mut scale_f16 = vec![f16::ZERO; n * k_blocks];
    let mut scale_f32 = vec![0.0f32; n * k_blocks];
    for i in 0..n * k_blocks {
        let raw = 0.015 + 0.01 * (next() * 0.5 + 0.5);
        if scales_fp16 {
            scale_f16[i] = f16::from_f32(raw);
        } else {
            scale_f32[i] = raw;
        }
    }

    let activation_dev = runtime.alloc_raw(activation_f16.len() * 2).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime
        .alloc_raw(n * k_blocks * if scales_fp16 { 2 } else { 4 })
        .unwrap();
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
    }

    let a_shape = [1usize, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let y_shape = [1usize, n];
    let y_strides = [n as i64, 1];
    let scales_dtype = if scales_fp16 {
        DataType::Float16
    } else {
        DataType::Float32
    };
    let device = DeviceId::cuda(0);
    let inputs = vec![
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
    };

    // Take the EXCLUSIVE side: the env writes below are visible to every
    // thread in the binary, so they must not overlap any test that expects
    // the levers at their default. SAFETY: the writes are confined to this
    // critical section and restored before the lock is released.
    let _guard = LeverEnvGuard::acquire();
    unsafe {
        match general_splitk {
            Some(true) => std::env::set_var("NXRT_GENERAL_SPLITK", "on"),
            Some(false) => std::env::set_var("NXRT_GENERAL_SPLITK", "off"),
            None => std::env::remove_var("NXRT_GENERAL_SPLITK"),
        }
        if interleave {
            std::env::set_var("NXRT_INTERLEAVE_DEQUANT", "1");
        } else {
            std::env::remove_var("NXRT_INTERLEAVE_DEQUANT");
        }
        match pipeline {
            Some(true) => std::env::set_var("NXRT_GEMV_PIPELINE", "1"),
            Some(false) => std::env::set_var("NXRT_GEMV_PIPELINE", "0"),
            None => std::env::remove_var("NXRT_GEMV_PIPELINE"),
        }
        match prefetch {
            Some(true) => std::env::set_var("NXRT_ZP_SPLITK_PREFETCH", "1"),
            Some(false) => std::env::set_var("NXRT_ZP_SPLITK_PREFETCH", "0"),
            None => std::env::remove_var("NXRT_ZP_SPLITK_PREFETCH"),
        }
    }
    run_with_prepared_workspace(&kernel, &inputs, &mut outputs).unwrap();
    runtime.synchronize().unwrap();
    // `_guard` clears the levers as it drops, on the unwind path too.
    drop(_guard);

    let mut got_f16 = vec![f16::ZERO; n];
    // SAFETY: `output_dev` holds `n` fp16 values.
    unsafe {
        runtime
            .dtoh(as_bytes_mut(&mut got_f16), output_dev)
            .unwrap();
        runtime.free_raw(activation_dev).unwrap();
        runtime.invalidate_interleaved_for(packed_dev, packed.len());
        runtime.free_raw(packed_dev).unwrap();
        runtime.free_raw(scales_dev).unwrap();
        runtime.free_raw(output_dev).unwrap();
    }
    Some(got_f16)
}
