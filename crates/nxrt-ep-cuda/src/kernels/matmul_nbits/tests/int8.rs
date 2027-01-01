use super::*;

/// Int8 (bits=8) fp16 decode GEMV must track an f64 dequant oracle at Phi's
/// GEMV dims — the shapes ORT beat us on. QKV (K=3072, N=5120), down
/// projection (K=8192, N=3072), and the lm_head slice (K=3072, wide N) all
/// exercise the vectorised four-lane/eight-block path; a ragged N tail and
/// an explicit-zero-point case guard the reduction and dequant edges.
#[test]
fn int8_fp16_gemv_matches_dequant_reference_phi_dims() {
    let (mut worst_abs, mut worst_rel, mut max_out, mut all_finite) =
        (0.0f32, 0.0f32, 0.0f32, true);
    // (K, N, scales_fp16, with_bias, explicit_zp)
    let cases = [
        (3072usize, 5120usize, true, false, false), // Phi QKV int8
        (8192, 3072, true, false, false),           // Phi down projection int8
        (3072, 5120, true, true, false),            // QKV with folded bias
        (3072, 5120, true, false, true),            // explicit per-block zero points
        (8192, 3072, true, false, true),            // down-proj zp: exercises split-K at K=8192
        (3072, 5121, true, false, false),           // ragged N tail (not warp-tile aligned)
        (8192, 3072, false, false, false),          // fp32 scales
    ];
    for (k, n, scales_fp16, with_bias, explicit_zp) in cases {
        let (abs, rel, out, finite) =
            run_int8_parity_dims(k, n, 32, scales_fp16, with_bias, explicit_zp);
        worst_abs = worst_abs.max(abs);
        worst_rel = worst_rel.max(rel);
        max_out = max_out.max(out);
        all_finite &= finite;
    }
    // int8 quant codes span 0..255 so accumulated magnitudes (and thus the
    // fp16 output ULP floor) are larger than the int4 case; keep the same
    // magnitude-relative bound shape with headroom for K up to 8192.
    let abs_bound = (max_out * 2e-3).max(1e-3);
    eprintln!(
        "MatMulNBits int8 fp16 GEMV parity: max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} \
             max_out={max_out:.3e} abs_bound={abs_bound:.3e}"
    );
    assert!(all_finite, "int8 fp16 GEMV produced a non-finite output");
    assert!(
        worst_abs < abs_bound,
        "int8 fp16 GEMV diverged from dequant reference: max_abs={worst_abs:.3e} \
             bound={abs_bound:.3e}"
    );
    assert!(
        worst_rel < 5e-2,
        "int8 fp16 GEMV diverged from dequant reference: max_rel={worst_rel:.3e}"
    );
}

/// Int8 (bits=8) fp16 decode GEMV at non-block-32 power-of-two block widths
/// must route through the model-agnostic general-block-size kernel and track
/// an f64 dequant oracle. This is the coverage guard for the Foundry
/// Qwen3-0.6B artifact, whose 105 `MatMulNBits(bits=8, block_size=128)` nodes
/// (e.g. the wide MLP down projection K=3072, and QKV/attention shapes) the
/// old factory rejected — forcing the whole session onto the CPU EP. The
/// block-64 rows prove the block-index math generalizes beyond a single
/// width, and the ragged-N / explicit-zero-point rows guard the reduction
/// tail and the asymmetric uint8 zero-point dequant.
#[test]
fn int8_fp16_gemv_matches_dequant_reference_block128() {
    // (block_size, k, n): all K are whole multiples of their block size.
    for (block_size, k, n) in [
        (128usize, 1024usize, 1024usize), // Qwen3-style square projection
        (128, 3072, 1024),                // tall-skinny down projection (K > N)
        (128, 1024, 3072),                // wide projection (N > K)
        (128, 1024, 1030),                // ragged N tail across CTAs
        (64, 1024, 1024),                 // block-64 generalization
    ] {
        // Any block_size != 32 must select the general variant.
        assert_eq!(
            select_f16_gemv_variant(k, n, block_size, true, false).variant,
            F16GemvVariant::General,
            "int8 block_size={block_size} K={k} N={n} must select the general variant"
        );
        let (mut worst_abs, mut worst_rel, mut max_out, mut all_finite) =
            (0.0f32, 0.0f32, 0.0f32, true);
        // (scales_fp16, with_bias, explicit_zp): cover fp16/fp32 scales, the
        // folded-bias epilogue, and the asymmetric uint8 zero-point path.
        for (scales_fp16, with_bias, explicit_zp) in [
            (true, false, false),
            (false, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            let (abs, rel, out, finite) =
                run_int8_parity_dims(k, n, block_size, scales_fp16, with_bias, explicit_zp);
            worst_abs = worst_abs.max(abs);
            worst_rel = worst_rel.max(rel);
            max_out = max_out.max(out);
            all_finite &= finite;
        }
        let abs_bound = (max_out * 2e-3).max(1e-3);
        eprintln!(
            "MatMulNBits int8 fp16 GEMV block-{block_size} parity K={k} N={n}: \
                 max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} max_out={max_out:.3e} \
                 abs_bound={abs_bound:.3e}"
        );
        assert!(
            all_finite,
            "int8 block-{block_size} fp16 GEMV produced a non-finite output (K={k} N={n})"
        );
        assert!(
            worst_abs < abs_bound,
            "int8 block-{block_size} fp16 GEMV diverged from dequant reference at K={k} \
                 N={n}: max_abs={worst_abs:.3e} bound={abs_bound:.3e}"
        );
        assert!(
            worst_rel < 5e-2,
            "int8 block-{block_size} fp16 GEMV diverged from dequant reference at K={k} \
                 N={n}: max_rel={worst_rel:.3e}"
        );
    }
}

/// The Foundry Qwen3-0.6B fp32-activation int8/block-128 decode GEMV must
/// track an f64 dequant oracle through the general-block-size fp32 kernel.
/// This is the direct unit guard for the path the real artifact takes at
/// decode (fp32 activations, `bits=8`, `block_size=128`).
#[test]
fn int8_f32_gemv_matches_dequant_reference_block128() {
    for (block_size, k, n) in [
        (128usize, 1024usize, 1024usize), // Qwen3-style square projection
        (128, 3072, 1024),                // tall-skinny down projection (K > N)
        (128, 1024, 3072),                // wide projection (N > K)
        (128, 1024, 1030),                // ragged N tail across CTAs
        (64, 1024, 1024),                 // block-64 generalization
    ] {
        let (mut worst_abs, mut worst_rel, mut max_out, mut all_finite) =
            (0.0f32, 0.0f32, 0.0f32, true);
        for (with_bias, explicit_zp) in [(false, false), (true, false), (false, true)] {
            let (abs, rel, out, finite) =
                run_int8_f32_parity_dims(k, n, block_size, with_bias, explicit_zp);
            worst_abs = worst_abs.max(abs);
            worst_rel = worst_rel.max(rel);
            max_out = max_out.max(out);
            all_finite &= finite;
        }
        let abs_bound = (max_out * 2e-3).max(1e-3);
        eprintln!(
            "MatMulNBits int8 f32 GEMV block-{block_size} parity K={k} N={n}: \
                 max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} max_out={max_out:.3e} \
                 abs_bound={abs_bound:.3e}"
        );
        assert!(
            all_finite,
            "int8 block-{block_size} f32 GEMV produced a non-finite output (K={k} N={n})"
        );
        assert!(
            worst_abs < abs_bound,
            "int8 block-{block_size} f32 GEMV diverged from dequant reference at K={k} \
                 N={n}: max_abs={worst_abs:.3e} bound={abs_bound:.3e}"
        );
        assert!(
            worst_rel < 5e-2,
            "int8 block-{block_size} f32 GEMV diverged from dequant reference at K={k} \
                 N={n}: max_rel={worst_rel:.3e}"
        );
    }
}

/// The specialized int8/block-128 asymmetric decode GEMV must be
/// **bit-for-bit identical** to the generic `matmul_nbits_gemv_f32` it
/// replaces for Qwen3-0.6B's dominant projection — greedy decode tokens must
/// not shift. Covers square/tall/wide projections, ragged-N tails, and
/// partial final K-blocks, with and without an explicit asymmetric zero
/// point and bias.
#[test]
fn int8_f32_block128_specialization_is_bit_identical_to_generic() {
    for (k, n) in [
        (1024usize, 1024usize), // Qwen3-style square projection
        (3072, 1024),           // tall-skinny down projection (K > N)
        (1024, 3072),           // wide projection (N > K)
        (1024, 1030),           // ragged N tail across CTAs
        (1000, 1024),           // partial final K-block (k % 128 != 0)
        (896, 1027),            // partial N and exact K-blocks
    ] {
        for (with_bias, explicit_zp) in [(true, true), (false, true), (true, false)] {
            let (mismatches, all_finite) =
                run_f32_block128_byte_identity(8, k, n, with_bias, explicit_zp);
            assert!(
                all_finite,
                "int8 block-128 specialization produced a non-finite output \
                     (K={k} N={n} bias={with_bias} zp={explicit_zp})"
            );
            assert_eq!(
                mismatches, 0,
                "int8 block-128 specialization diverged from the generic GEMV in \
                     {mismatches} column(s) (K={k} N={n} bias={with_bias} zp={explicit_zp}) — \
                     output must be bit-for-bit identical"
            );
        }
    }
}

/// The asymmetric int4/block-128 specialization must exactly match the
/// generic fp32 GEMV, including a partial final K-block.
#[test]
fn int4_f32_block128_specialization_is_bit_identical_to_generic() {
    let (mismatches, all_finite) = run_f32_block128_byte_identity(4, 259, 37, true, true);
    assert!(
        all_finite,
        "int4 block-128 specialization produced non-finite output"
    );
    assert_eq!(
        mismatches, 0,
        "int4 block-128 specialization diverged from generic GEMV in \
             {mismatches} column(s)"
    );
}

/// Folding a standalone `Add(MatMulNBits, bias)` into the GEMV epilogue must
/// stay **byte-identical** to the original two-op path so greedy decode
/// tokens do not shift. The two-op path is `fp16(fp16(acc) + bias)`: the
/// GEMV first rounds its accumulator to fp16, then the elementwise `Add`
/// rounds again after an fp16 add. This reproduces that exactly by running
/// the real kernel with no bias (the fp16 GEMV output) and adding the fp16
/// bias on the host, then asserting the folded-bias kernel matches bit-for-
/// bit across every output column.
#[test]
fn fp16_folded_bias_is_bit_exact_to_two_op_path() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping folded-bias bit-exactness test: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping folded-bias bit-exactness test: fp16 NVRTC headers unavailable");
        return;
    }

    // QKV decode shape: K=896, N=1152, symmetric block-32, fp16 scales.
    let k = 896usize;
    let n = 1152usize;
    let block_size = 32usize;
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;

    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let activation: Vec<f16> = (0..k).map(|_| f16::from_f32(next())).collect();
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
    let scales: Vec<f16> = (0..n * k_blocks)
        .map(|_| f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
        .collect();
    // Bias with a wide magnitude range so the second fp16 round is exercised.
    let bias: Vec<f16> = (0..n).map(|_| f16::from_f32(next() * 4.0)).collect();

    let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime.alloc_raw(scales.len() * 2).unwrap();
    let bias_dev = runtime.alloc_raw(bias.len() * 2).unwrap();
    let nobias_output_dev = runtime.alloc_raw(n * 2).unwrap();
    let fused_output_dev = runtime.alloc_raw(n * 2).unwrap();
    // SAFETY: device buffers exactly cover their source slices.
    unsafe {
        runtime.htod(as_bytes(&activation), activation_dev).unwrap();
        runtime.htod(&packed, packed_dev).unwrap();
        runtime.htod(as_bytes(&scales), scales_dev).unwrap();
        runtime.htod(as_bytes(&bias), bias_dev).unwrap();
    }

    let device = DeviceId::cuda(0);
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
    let activation_view = TensorView::new(
        device_ptr(activation_dev),
        DataType::Float16,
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
        DataType::Float16,
        &scales_shape,
        &scales_strides,
        device,
    );
    let bias_view = TensorView::new(
        device_ptr(bias_dev),
        DataType::Float16,
        &bias_shape,
        &bias_strides,
        device,
    );
    let mut nobias_output = TensorMut::new(
        device_ptr_mut(nobias_output_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    );
    let mut fused_output = TensorMut::new(
        device_ptr_mut(fused_output_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    );

    let selection = select_f16_gemv_variant(k, n, block_size, true, false);
    let kernel_nobias = MatMulNBitsKernel {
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
    let kernel_fold = MatMulNBitsKernel {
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
        fold_bias_post_round: true,
        gate_up_swiglu: false,
        decomposed_silu: false,
        rmsnorm_prologue: false,
        rmsnorm_epsilon: 1e-5,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    };
    kernel_nobias
        .launch_f16_gemv_variant(
            &activation_view,
            &packed_view,
            &scales_view,
            true,
            None,
            None,
            &mut nobias_output,
            k_blocks,
            blob_size,
            k_blocks.div_ceil(2),
            selection,
        )
        .unwrap();
    kernel_fold
        .launch_f16_gemv_variant(
            &activation_view,
            &packed_view,
            &scales_view,
            true,
            None,
            Some(&bias_view),
            &mut fused_output,
            k_blocks,
            blob_size,
            k_blocks.div_ceil(2),
            selection,
        )
        .unwrap();
    runtime.synchronize().unwrap();

    let mut gemv_out = vec![f16::ZERO; n];
    let mut fused_out = vec![f16::ZERO; n];
    // SAFETY: both output allocations hold `n` fp16 values.
    unsafe {
        runtime
            .dtoh(as_bytes_mut(&mut gemv_out), nobias_output_dev)
            .unwrap();
        runtime
            .dtoh(as_bytes_mut(&mut fused_out), fused_output_dev)
            .unwrap();
        runtime.free_raw(activation_dev).unwrap();
        runtime.free_raw(packed_dev).unwrap();
        runtime.free_raw(scales_dev).unwrap();
        runtime.free_raw(bias_dev).unwrap();
        runtime.free_raw(nobias_output_dev).unwrap();
        runtime.free_raw(fused_output_dev).unwrap();
    }

    for col in 0..n {
        // Two-op reference: fp16(fp16(acc) + bias). gemv_out is already the
        // fp16-rounded accumulator, so add the fp16 bias in f32 and round.
        let two_op = f16::from_f32(gemv_out[col].to_f32() + bias[col].to_f32());
        assert_eq!(
            fused_out[col].to_bits(),
            two_op.to_bits(),
            "folded bias diverged at column {col}: fused={:?} two_op={:?} (gemv={:?} bias={:?})",
            fused_out[col],
            two_op,
            gemv_out[col],
            bias[col]
        );
    }
}

/// The paired gate/up SwiGLU path must be byte-identical to running two
/// standalone MatMulNBits projections and then `silu_mul_f16`. Decode covers
/// the Qwen shape and an unrelated shape; prefill covers the reported
/// five-token Qwen case plus M/N tails on a small unrelated shape.
#[test]
fn fp16_gate_up_swiglu_is_bit_exact_to_two_op_path() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping gate/up SwiGLU bit-exactness test: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping gate/up SwiGLU bit-exactness test: fp16 NVRTC headers unavailable");
        return;
    }

    // (M, K=hidden, N=intermediate): preserve both decode cases, then add
    // Qwen M=5 prefill and unrelated row/column tails.
    for (m, k, n) in [
        (1usize, QWEN_DOWN_N, QWEN_DOWN_K),
        (1, 2048, 5632),
        (5, QWEN_DOWN_N, QWEN_DOWN_K),
        (3, 96, 77),
    ] {
        let block_size = 32usize;
        let k_blocks = k / block_size;
        let blob_size = block_size / 2;

        let mut state = 0x0bad_c0de_dead_beefu64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        let pack = |next: &mut dyn FnMut() -> f32| -> Vec<u8> {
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
            packed
        };

        let activation: Vec<f16> = (0..m * k).map(|_| f16::from_f32(next())).collect();
        let packed_gate = pack(&mut next);
        let scales_gate: Vec<f16> = (0..n * k_blocks)
            .map(|_| f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
            .collect();
        let packed_up = pack(&mut next);
        let scales_up: Vec<f16> = (0..n * k_blocks)
            .map(|_| f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
            .collect();

        let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
        let packed_gate_dev = runtime.alloc_raw(packed_gate.len()).unwrap();
        let scales_gate_dev = runtime.alloc_raw(scales_gate.len() * 2).unwrap();
        let packed_up_dev = runtime.alloc_raw(packed_up.len()).unwrap();
        let scales_up_dev = runtime.alloc_raw(scales_up.len() * 2).unwrap();
        let output_elements = m * n;
        let gate_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
        let up_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
        let ref_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
        let fused_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
        // SAFETY: device buffers exactly cover their source slices.
        unsafe {
            runtime.htod(as_bytes(&activation), activation_dev).unwrap();
            runtime.htod(&packed_gate, packed_gate_dev).unwrap();
            runtime
                .htod(as_bytes(&scales_gate), scales_gate_dev)
                .unwrap();
            runtime.htod(&packed_up, packed_up_dev).unwrap();
            runtime.htod(as_bytes(&scales_up), scales_up_dev).unwrap();
        }

        let device = DeviceId::cuda(0);
        let a_shape = [m, k];
        let a_strides = [k as i64, 1];
        let b_shape = [n, k_blocks, blob_size];
        let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
        let scales_shape = [n, k_blocks];
        let scales_strides = [k_blocks as i64, 1];
        let y_shape = [m, n];
        let y_strides = [n as i64, 1];
        let activation_view = TensorView::new(
            device_ptr(activation_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        );
        let packed_gate_view = TensorView::new(
            device_ptr(packed_gate_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        );
        let scales_gate_view = TensorView::new(
            device_ptr(scales_gate_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        );
        let packed_up_view = TensorView::new(
            device_ptr(packed_up_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        );
        let scales_up_view = TensorView::new(
            device_ptr(scales_up_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        );
        let mut gate_out = TensorMut::new(
            device_ptr_mut(gate_out_dev),
            DataType::Float16,
            &y_shape,
            &y_strides,
            device,
        );
        let mut up_out = TensorMut::new(
            device_ptr_mut(up_out_dev),
            DataType::Float16,
            &y_shape,
            &y_strides,
            device,
        );
        let fused_out = TensorMut::new(
            device_ptr_mut(fused_out_dev),
            DataType::Float16,
            &y_shape,
            &y_strides,
            device,
        );

        let gemv_kernel = MatMulNBitsKernel {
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
        // Reference: two standalone MatMulNBits projections.
        if m == 1 {
            let selection = select_f16_gemv_variant(k, n, block_size, true, false);
            assert_eq!(
                selection.variant,
                F16GemvVariant::General,
                "gate/up decode projections must use the general GEMV as the reference"
            );
            gemv_kernel
                .launch_f16_gemv_variant(
                    &activation_view,
                    &packed_gate_view,
                    &scales_gate_view,
                    true,
                    None,
                    None,
                    &mut gate_out,
                    k_blocks,
                    blob_size,
                    k_blocks.div_ceil(2),
                    selection,
                )
                .unwrap();
            gemv_kernel
                .launch_f16_gemv_variant(
                    &activation_view,
                    &packed_up_view,
                    &scales_up_view,
                    true,
                    None,
                    None,
                    &mut up_out,
                    k_blocks,
                    blob_size,
                    k_blocks.div_ceil(2),
                    selection,
                )
                .unwrap();
        } else {
            gemv_kernel
                .launch_f16_gemm(
                    &activation_view,
                    &packed_gate_view,
                    &scales_gate_view,
                    true,
                    None,
                    None,
                    &mut gate_out,
                    m,
                    k_blocks,
                    gemv_kernel.block_size * gemv_kernel.bits / 8,
                    0,
                )
                .unwrap();
            gemv_kernel
                .launch_f16_gemm(
                    &activation_view,
                    &packed_up_view,
                    &scales_up_view,
                    true,
                    None,
                    None,
                    &mut up_out,
                    m,
                    k_blocks,
                    gemv_kernel.block_size * gemv_kernel.bits / 8,
                    0,
                )
                .unwrap();
        }
        // Then the reference silu_mul (byte-identical to silu_mul_f16).
        let ref_function = runtime
            .nvrtc_function(
                "matmul_nbits_ref_silu_mul",
                REF_SILU_MUL_SRC,
                "ref_silu_mul_f16",
            )
            .unwrap();
        let gate_out_ptr = cuptr(device_ptr(gate_out_dev).0);
        let up_out_ptr = cuptr(device_ptr(up_out_dev).0);
        let ref_out_ptr = cuptr(device_ptr(ref_out_dev).0);
        let output_elements_i32 = output_elements as i32;
        let mut ref_builder = runtime.stream().launch_builder(&ref_function);
        ref_builder
            .arg(&gate_out_ptr)
            .arg(&up_out_ptr)
            .arg(&ref_out_ptr)
            .arg(&output_elements_i32);
        // SAFETY: all three buffers hold `output_elements` fp16 values.
        unsafe {
            ref_builder.launch(LaunchConfig {
                grid_dim: (output_elements.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();

        // Subject: exercise the fused node's real M=1/M>1 dispatch.
        let inputs = [
            activation_view,
            packed_gate_view,
            scales_gate_view,
            packed_up_view,
            scales_up_view,
        ];
        let mut outputs = [fused_out];
        run_with_prepared_workspace(&gemv_kernel, &inputs, &mut outputs).unwrap();
        // Plain (gamma=None) gate/up SwiGLU keeps the original strict
        // invariant: ONLY M==1 decode is advertised capture-safe. Unlike the
        // rmsnorm-prologue path (see the companion assertion in
        // `run_fused_gate_up_swiglu_rmsnorm_parity`, narrowed to the per-row
        // decode-GEMV loop window), the plain path is deliberately NOT routed
        // through the small-M per-row loop: a plain fused decode GEMV is
        // measured up to 2 ULP off the two-op decode reference even at M==1
        // (`fp16_gate_up_swiglu_two_op_ulp_bound_sweep`), so looping it at M>1
        // would move plain-path logits by >1 ULP vs the reference two-op path.
        // Plain M>1 therefore still falls to the prefill/Marlin GEMM
        // (capture-unsafe unless Marlin's warm path advertises otherwise),
        // and this invariant stays `m == 1`. Tracked in #1334.
        assert_eq!(
            gemv_kernel.last_call_capture_safe.load(Ordering::Relaxed),
            m == 1,
            "only M=1 decode may be advertised capture-safe"
        );
        runtime.synchronize().unwrap();

        let mut reference = vec![f16::ZERO; output_elements];
        let mut fused = vec![f16::ZERO; output_elements];
        // SAFETY: both output allocations hold `output_elements` fp16 values.
        unsafe {
            runtime
                .dtoh(as_bytes_mut(&mut reference), ref_out_dev)
                .unwrap();
            runtime
                .dtoh(as_bytes_mut(&mut fused), fused_out_dev)
                .unwrap();
            runtime.free_raw(activation_dev).unwrap();
            runtime.free_raw(packed_gate_dev).unwrap();
            runtime.free_raw(scales_gate_dev).unwrap();
            runtime.free_raw(packed_up_dev).unwrap();
            runtime.free_raw(scales_up_dev).unwrap();
            runtime.free_raw(gate_out_dev).unwrap();
            runtime.free_raw(up_out_dev).unwrap();
            runtime.free_raw(ref_out_dev).unwrap();
            runtime.free_raw(fused_out_dev).unwrap();
        }

        let marlin_prefill = m > 1
            && marlin_gemm::marlin_m_gt_1_enabled()
            && marlin_gemm::device_supports_marlin(runtime.capabilities().compute_capability())
            && k.is_multiple_of(16)
            && k.is_multiple_of(block_size);
        let mut max_ulp = 0i64;
        let mut worst = 0usize;
        for index in 0..output_elements {
            let ulp = f16_ulp_diff(fused[index].to_bits(), reference[index].to_bits());
            if ulp > max_ulp {
                max_ulp = ulp;
                worst = index;
            }
            if !marlin_prefill {
                assert_eq!(
                    fused[index].to_bits(),
                    reference[index].to_bits(),
                    "paired gate/up SwiGLU diverged at M={m}, K={k}, N={n}, row={}, \
                         column={}: fused={:?} reference={:?}",
                    index / n,
                    index % n,
                    fused[index],
                    reference[index]
                );
            }
        }
        if marlin_prefill {
            // On SM80+ the default M>1 gate/up dispatch is the Marlin
            // `mma.sync.aligned.m16n8k16` tensor-core GEMM, while the
            // two-op reference above is the portable 16x16 CUDA-core tiled
            // GEMM. Those are different reduction trees (tensor-core K=16
            // fragments, with per-group scaling around the mma accumulator,
            // vs scalar CUDA-core accumulation), so byte identity is not a
            // valid contract for this branch. Keep this sentinel tight: the
            // deterministic Marlin-vs-tiled gate/up cases covered here are
            // expected to stay within two fp16 representable values.
            assert!(
                max_ulp <= 2,
                "paired gate/up SwiGLU Marlin prefill exceeded the measured 2-ULP \
                     sentinel bound at M={m}, K={k}, N={n}, row={}, column={}: fused={:?} \
                     reference={:?}, max_ulp={max_ulp}",
                worst / n,
                worst % n,
                fused[worst],
                reference[worst]
            );
        }
    }
}
