use super::*;

/// RMS-norm analog of [`fp16_gate_up_swiglu_two_op_ulp_bound_sweep`]. The
/// rmsnorm parity tests (`fused_gate_up_swiglu_rmsnorm_*`) are byte-exact,
/// but their reference reuses a *per-row plain decode-GEMV loop* as its
/// second step, so they only prove `rmsnorm-loop == normalize + plain-loop`,
/// NOT that the rmsnorm loop matches a genuine two-op path. This sweep
/// compares the fused rmsnorm loop against a real two-op reference (prefill
/// normalize + standalone projections + silu_mul), across gamma dtypes,
/// shapes, seeds, and M. ANSWER: byte-identical (0 ULP) at M==1 only when
/// the standalone projections use the same single-warp block-32 reduction as
/// the paired fused kernel. On many-SM devices the standalone general GEMV
/// may select its grid-fill split-K variant for narrow N; that intentionally
/// reassociates the K reduction and is bounded separately below.
#[test]
fn fp16_gate_up_swiglu_rmsnorm_two_op_ulp_bound_sweep() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping gate/up SwiGLU rmsnorm ULP sweep: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping gate/up SwiGLU rmsnorm ULP sweep: fp16 NVRTC headers unavailable");
        return;
    }

    // (K=hidden, N=intermediate); K % 128 == 0 for the warp_half4 norm.
    let shapes = [
        (QWEN_DOWN_N, QWEN_DOWN_K), // 896 -> 4864
        (2048usize, 5632usize),
        (1024, 2816),
        (896, 896),
        (512, 1536),
    ];
    let ms = [1usize, 2, 5, 8];
    let seeds: [u64; 6] = [
        0x0bad_c0de_dead_beef,
        0x1234_5678_9abc_def0,
        0xdead_beef_cafe_babe,
        0xa5a5_5a5a_1111_2222,
        0x9e37_79b9_7f4a_7c15,
        0xff51_afd7_ed55_8ccd,
    ];
    let gammas = [DataType::Float16, DataType::Float32];

    let mut global_max = 0i64;
    let mut m1_max = 0i64;
    let mut m1_single_warp_max = 0i64;
    let mut m1_splitk_max = 0i64;
    let mut m1_nonzero_cases = 0usize;
    let mut m1_cases = 0usize;
    let mut m1_worst = (0usize, 0usize, 0u64, DataType::Float16);
    let mut worst = (0usize, 0usize, 0usize, 0u64, DataType::Float16);
    let caps = runtime.capabilities();
    for gamma in gammas {
        for (k, n) in shapes {
            let reference_uses_splitk = use_f16_symmetric_splitk(
                k,
                n,
                caps.multiprocessor_count(),
                caps.max_threads_per_block(),
            );
            for m in ms {
                for seed in seeds {
                    let (max_ulp, nonzero, total) =
                        gate_up_swiglu_rmsnorm_two_op_ulp_case(&runtime, m, k, n, seed, gamma);
                    assert!(total > 0);
                    if m == 1 {
                        m1_cases += 1;
                        if nonzero > 0 {
                            m1_nonzero_cases += 1;
                        }
                        if max_ulp > m1_max {
                            m1_max = max_ulp;
                            m1_worst = (k, n, seed, gamma);
                        }
                        if reference_uses_splitk {
                            m1_splitk_max = m1_splitk_max.max(max_ulp);
                        } else {
                            m1_single_warp_max = m1_single_warp_max.max(max_ulp);
                        }
                    }
                    if max_ulp > global_max {
                        global_max = max_ulp;
                        worst = (m, k, n, seed, gamma);
                    }
                }
            }
        }
    }

    eprintln!(
        "gate/up SwiGLU rmsnorm two-op ULP sweep: max_ulp={global_max} \
             (worst: M={} K={} N={} seed={:#018x} gamma={:?}); \
             M==1: max_ulp={m1_max} (worst: K={} N={} seed={:#018x} gamma={:?}), \
             {m1_nonzero_cases}/{m1_cases} cases had >=1 ULP divergence",
        worst.0, worst.1, worst.2, worst.3, worst.4, m1_worst.0, m1_worst.1, m1_worst.2, m1_worst.3
    );

    // DECISION-RULE OUTPUT: at M==1 — the apples-to-apples decode
    // comparison — the fused rmsnorm decode GEMV is BYTE-IDENTICAL to the
    // two-op reference only when the two standalone projections use the same
    // single-warp block-32 reduction shape. On this A100/sm_80, the
    // device-property selector routes narrow standalone projections
    // (`N < SM_count * F16_SYMMETRIC_SPLITK_TARGET_WARPS_PER_SM`, e.g.
    // 896/1536 < 108*16) to `matmul_nbits_gemv_f16_scales_f16_splitk`:
    // two warps own disjoint K-block ranges for one column and reduce their
    // fp32 partials through shared memory. The paired gate/up RMS kernel has
    // no split-K sibling; it keeps one warp per column and therefore cannot
    // be byte-identical to that reference reduction tree on such shapes.
    // Preserve the strict invariant where the reduction shape matches, and
    // separately bound the named split-K reassociation observed on sm_80.
    assert_eq!(
        m1_single_warp_max, 0,
        "rmsnorm fused gate/up SwiGLU decode GEMV must be byte-identical to \
             the two-op reference at M==1 when both use the single-warp reduction, \
             but observed {m1_single_warp_max} ULP"
    );
    assert!(
        m1_splitk_max <= 3,
        "rmsnorm fused gate/up SwiGLU decode GEMV exceeded the measured 3-ULP \
             bound vs the standalone split-K two-op reference at M==1: \
             max_ulp={m1_splitk_max}"
    );
    // M>1 compares the per-row decode GEMV loop against a tiled two-op GEMM
    // reference; they differ by a few ULP purely from GEMV-vs-GEMM reduction
    // order (NOT a batching-contract violation — that is guarded by the
    // per-row == single-stream byte identity test). Bound recorded, not 0.
    assert!(
        global_max <= 4,
        "rmsnorm fused gate/up SwiGLU ULP vs two-op unexpectedly large: \
             max_ulp={global_max}"
    );
}

/// Byte-for-byte parity of the fused gate/up SwiGLU kernel *with an RMS
/// prologue* against the standalone two-step sequence
/// (`RMS-normalize the activation` → `paired gate/up SwiGLU`). The reference
/// normalizes with the production prefill norm kernel
/// (`matmul_nbits_rmsnorm_f16_warp_half4`) and then runs the already-proven
/// non-prologue paired kernel, so any divergence isolates the fused
/// prologue. Exercising M==1 (the single fused decode kernel) and M>1 (the
/// normalize-into-scratch prefill path) keeps both dispatches honest.
#[test]
fn fused_gate_up_swiglu_rmsnorm_is_bit_exact_to_two_step_path() {
    run_fused_gate_up_swiglu_rmsnorm_parity(DataType::Float16, false);
}

/// Same gate/up SwiGLU RMS-norm fusion parity, but with an fp32 gamma (as
/// Phi-4-mini exports it). The fused decode/prefill kernels must read the
/// fp32 gamma at full precision and stay bit-identical to the two-step path.
#[test]
fn fused_gate_up_swiglu_rmsnorm_fp32_gamma_is_bit_exact_to_two_step_path() {
    run_fused_gate_up_swiglu_rmsnorm_parity(DataType::Float32, false);
}

/// Same gate/up SwiGLU RMS-norm fusion parity, but with asymmetric int4
/// zero points on BOTH the gate and up projections (as Phi-4-mini exports
/// them). The fused prologue kernel and the reference non-prologue paired
/// kernel are independently written, so byte-identity here proves both honor
/// the per-block zero point in the packed dequant. A fused kernel that
/// ignored the zero point would diverge from the reference and fail. fp32
/// gamma is paired with the zero points to mirror Phi's actual export.
#[test]
fn fused_gate_up_swiglu_rmsnorm_zero_points_is_bit_exact_to_two_step_path() {
    run_fused_gate_up_swiglu_rmsnorm_parity(DataType::Float32, true);
}

/// The fused-symmetric gate/up SwiGLU decode entries (`..gate_up*_vec`,
/// opt-in via `NXRT_GATEUP_VEC=1`) must be RAW-16-BIT IDENTICAL to the
/// default symmetric entries. The `_vec` entries only fold the `- 8`
/// symmetric zero point into the dequant bias constants (see
/// `int4x8_to_half2x4_sym8`); every `q[i]` value is unchanged, so the fp16
/// multiply-add accumulation, the RMS-norm prologue, the SwiGLU rounding, and
/// thus `silu(gate)*up` must match bit-for-bit — and hence match M
/// independent M=1 greedy `_dsilu` GEMVs. A single argmax flip downstream
/// would start here. Covers plain + RMS-norm-fused, decomposed +
/// non-decomposed SiLU, fp16 AND fp32 gamma, the real Qwen2.5-14b gate/up
/// dims (K=5120, N=13824), and M in {1,4,6,8}. Also asserts the
/// occupancy-raised `_vec_occ` path (`NXRT_GATEUP_OCC`,
/// `__launch_bounds__(256, 8)`) is bit-identical to the scalar reference for
/// the symmetric RMS-norm-fused kernels it applies to (it is a no-op for the
/// non-RMS launch) — `__launch_bounds__` only constrains register
/// allocation, so the math is unchanged.
#[test]
fn gate_up_swiglu_vec_is_bit_identical_to_scalar() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping gate/up SwiGLU _vec bit-identity test: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping gate/up SwiGLU _vec bit-identity test: fp16 NVRTC headers unavailable");
        return;
    }

    let epsilon = 1e-5f32;
    for (m, k, n) in [
        (1usize, 896usize, 2432usize),
        (4, 3584, 4864),
        (6, 5120, 13824),
        (8, 5120, 13824),
    ] {
        let block_size = 32usize;
        let k_blocks = k / block_size;
        let blob_size = block_size / 2;

        let mut state = 0x51de_face_c0de_1234u64 ^ ((m as u64) << 40);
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
        let gamma_f32: Vec<f32> = (0..k).map(|_| 0.5 + 0.5 * (next() * 0.5 + 0.5)).collect();

        let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
        let packed_gate_dev = runtime.alloc_raw(packed_gate.len()).unwrap();
        let scales_gate_dev = runtime.alloc_raw(scales_gate.len() * 2).unwrap();
        let packed_up_dev = runtime.alloc_raw(packed_up.len()).unwrap();
        let scales_up_dev = runtime.alloc_raw(scales_up.len() * 2).unwrap();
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
        let gamma_shape = [k];
        let gamma_strides = [1i64];
        let y_shape = [m, n];
        let y_strides = [n as i64, 1];
        let output_elements = m * n;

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

        // Every (rmsnorm, decomposed, gamma dtype) symmetric gate/up variant
        // that has a `_vec` sibling, so the bit-identity gate covers all four
        // fused-symmetric entries and both gamma widths.
        for rmsnorm in [false, true] {
            for decomposed in [false, true] {
                for gamma_dtype in [DataType::Float16, DataType::Float32] {
                    if !rmsnorm && gamma_dtype == DataType::Float32 {
                        // Gamma is only consumed by the RMS-norm prologue.
                        continue;
                    }
                    let gamma_is_f32 = gamma_dtype == DataType::Float32;
                    let gamma_bytes: Vec<u8> = if gamma_is_f32 {
                        gamma_f32.iter().flat_map(|v| v.to_le_bytes()).collect()
                    } else {
                        gamma_f32
                            .iter()
                            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
                            .collect()
                    };
                    let gamma_dev = runtime.alloc_raw(gamma_bytes.len()).unwrap();
                    // SAFETY: buffer sized to the gamma byte slice.
                    unsafe {
                        runtime.htod(&gamma_bytes, gamma_dev).unwrap();
                    }
                    let gamma_view = TensorView::new(
                        device_ptr(gamma_dev),
                        gamma_dtype,
                        &gamma_shape,
                        &gamma_strides,
                        device,
                    );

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
                        gate_up_swiglu: true,
                        decomposed_silu: decomposed,
                        rmsnorm_prologue: rmsnorm,
                        rmsnorm_epsilon: epsilon,
                        last_call_capture_safe: AtomicBool::new(false),
                        bf16_const_cache: Bf16ConstCache::default(),
                    };

                    let run_once = |vec_on: bool, occ_on: bool| -> Vec<u16> {
                        let out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
                        // Exclusive: this env write is process-wide, and the
                        // guard clears it on drop so an unwinding `unwrap`
                        // below cannot leak the lever to other tests.
                        let _guard = LeverEnvGuard::acquire();
                        // SAFETY: confined to the exclusive section.
                        unsafe {
                            std::env::set_var("NXRT_GATEUP_VEC", if vec_on { "1" } else { "0" });
                            std::env::set_var("NXRT_GATEUP_OCC", if occ_on { "1" } else { "0" });
                        }
                        let out = TensorMut::new(
                            device_ptr_mut(out_dev),
                            DataType::Float16,
                            &y_shape,
                            &y_strides,
                            device,
                        );
                        let mut outputs = [out];
                        if rmsnorm {
                            let inputs = [
                                activation_view,
                                packed_gate_view,
                                scales_gate_view,
                                packed_up_view,
                                scales_up_view,
                                gamma_view,
                            ];
                            run_with_prepared_workspace(&kernel, &inputs, &mut outputs).unwrap();
                        } else {
                            let inputs = [
                                activation_view,
                                packed_gate_view,
                                scales_gate_view,
                                packed_up_view,
                                scales_up_view,
                            ];
                            run_with_prepared_workspace(&kernel, &inputs, &mut outputs).unwrap();
                        }
                        runtime.synchronize().unwrap();
                        unsafe {
                            std::env::remove_var("NXRT_GATEUP_VEC");
                            std::env::remove_var("NXRT_GATEUP_OCC");
                        }
                        drop(_guard);

                        let mut host = vec![f16::ZERO; output_elements];
                        // SAFETY: buffer holds `output_elements` fp16 values.
                        unsafe {
                            runtime.dtoh(as_bytes_mut(&mut host), out_dev).unwrap();
                            runtime.free_raw(out_dev).unwrap();
                        }
                        host.iter().map(|v| v.to_bits()).collect()
                    };

                    let reference = run_once(false, false);
                    let fused = run_once(true, false);
                    // Occupancy-raised `_vec_occ` path. The `_vec_occ` entries
                    // exist ONLY for the two symmetric RMS-norm-fused kernels,
                    // so this actually exercises `_vec_occ` when rmsnorm==true;
                    // for the non-rmsnorm launch `NXRT_GATEUP_OCC` is a
                    // no-op and this simply re-checks the `_vec` path. Either
                    // way the result must stay bit-identical to the reference.
                    let occ = run_once(true, true);

                    // SAFETY: gamma buffer no longer referenced.
                    unsafe {
                        runtime.free_raw(gamma_dev).unwrap();
                    }

                    for index in 0..output_elements {
                        assert_eq!(
                            fused[index],
                            reference[index],
                            "fused-symmetric gate/up _vec diverged at M={m}, K={k}, N={n}, \
                                 rmsnorm={rmsnorm}, decomposed={decomposed}, \
                                 gamma_f32={gamma_is_f32}, row={}, column={}: vec=0x{:04x} \
                                 scalar=0x{:04x}",
                            index / n,
                            index % n,
                            fused[index],
                            reference[index]
                        );
                        assert_eq!(
                            occ[index],
                            reference[index],
                            "occupancy-raised gate/up _vec_occ diverged at M={m}, K={k}, \
                                 N={n}, rmsnorm={rmsnorm}, decomposed={decomposed}, \
                                 gamma_f32={gamma_is_f32}, row={}, column={}: occ=0x{:04x} \
                                 scalar=0x{:04x}",
                            index / n,
                            index % n,
                            occ[index],
                            reference[index]
                        );
                    }
                }
            }
        }

        // SAFETY: shared input buffers are done after all variants ran.
        unsafe {
            runtime.free_raw(activation_dev).unwrap();
            runtime.free_raw(packed_gate_dev).unwrap();
            runtime.free_raw(scales_gate_dev).unwrap();
            runtime.free_raw(packed_up_dev).unwrap();
            runtime.free_raw(scales_up_dev).unwrap();
        }
    }
}

/// Byte-for-byte parity of the fused SkipSimplifiedLayerNormalization
/// epilogue/prologue against the standalone three-op sequence
/// (`preceding MatMulNBits` → `SkipSimplifiedLayerNormalization` →
/// `following MatMulNBits`) on GPU.
///
/// The reference path runs the exact production kernels: a plain preceding
/// GEMV, the standalone `skip_rmsnorm_f16_warp_half4` kernel (producing the
/// normalized output and the residual sum), then a plain following GEMV. The
/// fused path folds the residual add into the preceding GEMV's bias-slot
/// epilogue and the RMS normalization into the following GEMV's prologue. The
/// residual sum (`preceding fused output`) must equal the standalone norm's
/// `input_skip_bias_sum`, and the final projection must be bit-identical —
/// for decode (M==1) and prefill (M>1), with and without a following bias.
#[test]
fn fused_skip_rmsnorm_is_bit_exact_to_three_op_path() {
    run_fused_skip_rmsnorm_parity(DataType::Float16, 4, false);
}

/// Phi-4-mini exports its `SkipSimplifiedLayerNormalization` gamma in fp32.
/// The fused RMS-norm-prologue GEMV must accept that fp32 gamma and stay
/// bit-identical to the standalone (fp32-gamma) norm + GEMV pair, so the
/// fusion fires on Phi as well as on Qwen (fp16 gamma).
#[test]
fn fused_skip_rmsnorm_fp32_gamma_is_bit_exact_to_three_op_path() {
    run_fused_skip_rmsnorm_parity(DataType::Float32, 4, false);
}

/// Phi-4-mini's qkv/down projections are int8 with non-trivial asymmetric
/// zero points. The fused int8 RMS-norm-prologue GEMV (following) and the
/// int8 residual-fold epilogue (preceding) must stay bit-identical to the
/// standalone int8 GEMV + skip_rmsnorm + int8 GEMV sequence at Phi's dims
/// (down K=8192>hidden=3072, qkv hidden=3072<=N=5120), fp32 gamma. The
/// asymmetric zero points make this a mutation guard: ignoring the zero
/// point (or dropping to fp16 accumulation) diverges from the reference.
#[test]
fn fused_skip_rmsnorm_int8_asymmetric_zp_is_bit_exact_to_three_op_path() {
    run_fused_skip_rmsnorm_parity(DataType::Float32, 8, true);
}
