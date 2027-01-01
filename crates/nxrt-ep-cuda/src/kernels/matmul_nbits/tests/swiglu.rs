use super::*;

/// Multi-request batch decode byte-identity guard for the **fused gate/up
/// SwiGLU with an RMS-norm prologue** — the node whose small-batch decode is
/// routed through the per-row capture-safe loop by this fix. For
/// `1 < m <= DECODE_GEMV_LOOP_MAX_M` and a present gamma, the production
/// path (`run_f16_gate_up_swiglu`) dispatches `launch_gate_up_swiglu_rmsnorm`
/// once per row over a 1×K sub-view, which is the *identical* kernel an M==1
/// rmsnorm decode step runs. Therefore row `r` of the batched output must be
/// BIT-for-BIT equal to running that row alone as an M==1 fused rmsnorm
/// decode. This is THE batching-contract invariant this change must protect:
/// a request batched with others produces the same tokens as if it had run
/// alone. (The two-op ULP sweeps bound accuracy vs a different reference;
/// this asserts exact single-stream equivalence.) A regression that routed
/// M>1 through the tiled prefill GEMM / Marlin (different reduction order), or
/// mis-strided the per-row sub-views, would diverge here.
#[test]
fn gate_up_swiglu_rmsnorm_loop_is_byte_identical_to_per_row_singlestream() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping rmsnorm gate/up SwiGLU byte-identity test: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!(
            "skipping rmsnorm gate/up SwiGLU byte-identity test: fp16 NVRTC headers unavailable"
        );
        return;
    }

    // Qwen2.5-0.5B-ish gate/up shapes (K<N wide MLP and a square case).
    // m=4 sits inside the default per-row loop window (max_m=8).
    for (k, n) in [(896usize, 4864usize), (896usize, 896usize)] {
        let m = 4usize;
        let block_size = 32usize;
        let k_blocks = k / block_size;
        let blob_size = block_size / 2;

        let mut state = 0x51ed_2701_c0ff_ee11u64 ^ ((k as u64) << 20) ^ (n as u64);
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        // m distinct activation rows, contiguous [m, k].
        let mut activation_f16 = vec![f16::ZERO; m * k];
        for h in activation_f16.iter_mut() {
            *h = f16::from_f32(next());
        }
        // fp16 gamma, length k.
        let mut gamma_f16 = vec![f16::ZERO; k];
        for g in gamma_f16.iter_mut() {
            *g = f16::from_f32(0.75 + 0.5 * (next() * 0.5 + 0.5));
        }

        // Symmetric int4 gate and up weights (implicit zp=8), block-32.
        let pack = |next: &mut dyn FnMut() -> f32| {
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
        let packed_gate = pack(&mut next);
        let packed_up = pack(&mut next);
        let mut scales_gate = vec![f16::ZERO; n * k_blocks];
        for s in scales_gate.iter_mut() {
            *s = f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5));
        }
        let mut scales_up = vec![f16::ZERO; n * k_blocks];
        for s in scales_up.iter_mut() {
            *s = f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5));
        }

        let activation_dev = runtime.alloc_raw(activation_f16.len() * 2).unwrap();
        let gamma_dev = runtime.alloc_raw(gamma_f16.len() * 2).unwrap();
        let packed_gate_dev = runtime.alloc_raw(packed_gate.len()).unwrap();
        let packed_up_dev = runtime.alloc_raw(packed_up.len()).unwrap();
        let scales_gate_dev = runtime.alloc_raw(scales_gate.len() * 2).unwrap();
        let scales_up_dev = runtime.alloc_raw(scales_up.len() * 2).unwrap();
        let loop_out_dev = runtime.alloc_raw(m * n * 2).unwrap();
        let ref_out_dev = runtime.alloc_raw(n * 2).unwrap();
        // SAFETY: device buffers were sized to hold each source slice.
        unsafe {
            runtime
                .htod(as_bytes(&activation_f16), activation_dev)
                .unwrap();
            runtime.htod(as_bytes(&gamma_f16), gamma_dev).unwrap();
            runtime.htod(&packed_gate, packed_gate_dev).unwrap();
            runtime.htod(&packed_up, packed_up_dev).unwrap();
            runtime
                .htod(as_bytes(&scales_gate), scales_gate_dev)
                .unwrap();
            runtime.htod(as_bytes(&scales_up), scales_up_dev).unwrap();
        }

        let device = DeviceId::cuda(0);
        let b_shape = [n, k_blocks, blob_size];
        let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
        let scales_shape = [n, k_blocks];
        let scales_strides = [k_blocks as i64, 1];
        let packed_gate_view = TensorView::new(
            device_ptr(packed_gate_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        );
        let packed_up_view = TensorView::new(
            device_ptr(packed_up_dev),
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
        let scales_up_view = TensorView::new(
            device_ptr(scales_up_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        );
        let gamma_shape = [k];
        let gamma_strides = [1i64];
        let gamma_view = TensorView::new(
            device_ptr(gamma_dev),
            DataType::Float16,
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
            decomposed_silu: false,
            rmsnorm_prologue: true,
            rmsnorm_epsilon: 1e-5,
            last_call_capture_safe: AtomicBool::new(false),
            bf16_const_cache: Bf16ConstCache::default(),
        };

        // Batched path: m>1 with gamma present routes through the looped
        // single-row fused rmsnorm decode GEMV.
        let a_shape_m = [m, k];
        let a_strides_m = [k as i64, 1];
        let y_shape_m = [m, n];
        let y_strides_m = [n as i64, 1];
        let inputs_m = [
            TensorView::new(
                device_ptr(activation_dev),
                DataType::Float16,
                &a_shape_m,
                &a_strides_m,
                device,
            ),
            packed_gate_view,
            scales_gate_view,
            packed_up_view,
            scales_up_view,
            gamma_view,
        ];
        {
            let mut outputs_m = [TensorMut::new(
                device_ptr_mut(loop_out_dev),
                DataType::Float16,
                &y_shape_m,
                &y_strides_m,
                device,
            )];
            run_with_prepared_workspace(&kernel, &inputs_m, &mut outputs_m).unwrap();
            runtime.synchronize().unwrap();
        }
        assert!(
            kernel.last_call_capture_safe.load(Ordering::Relaxed),
            "looped rmsnorm gate/up SwiGLU decode must report capture-safe (K={k} N={n})"
        );
        let mut loop_out = vec![f16::ZERO; m * n];
        // SAFETY: `loop_out_dev` holds `m * n` fp16 values.
        unsafe {
            runtime
                .dtoh(as_bytes_mut(&mut loop_out), loop_out_dev)
                .unwrap();
        }

        // Reference: run each row alone as an independent M==1 fused rmsnorm
        // gate/up SwiGLU decode over the same weights, gamma, and the same
        // (offset) activation row.
        let mut ref_out = vec![f16::ZERO; m * n];
        for r in 0..m {
            let a_off = (r * k * 2) as CUdeviceptr;
            let a_shape_1 = [1usize, k];
            let a_strides_1 = [k as i64, 1];
            let y_shape_1 = [1usize, n];
            let y_strides_1 = [n as i64, 1];
            let inputs_1 = [
                TensorView::new(
                    device_ptr(activation_dev + a_off),
                    DataType::Float16,
                    &a_shape_1,
                    &a_strides_1,
                    device,
                ),
                packed_gate_view,
                scales_gate_view,
                packed_up_view,
                scales_up_view,
                gamma_view,
            ];
            let mut outputs_1 = [TensorMut::new(
                device_ptr_mut(ref_out_dev),
                DataType::Float16,
                &y_shape_1,
                &y_strides_1,
                device,
            )];
            run_with_prepared_workspace(&kernel, &inputs_1, &mut outputs_1).unwrap();
            runtime.synchronize().unwrap();
            // SAFETY: `ref_out_dev` holds `n` fp16 values.
            unsafe {
                runtime
                    .dtoh(as_bytes_mut(&mut ref_out[r * n..(r + 1) * n]), ref_out_dev)
                    .unwrap();
            }
        }

        // SAFETY: each pointer came from this runtime's `alloc_raw`, freed once.
        unsafe {
            runtime.free_raw(activation_dev).unwrap();
            runtime.free_raw(gamma_dev).unwrap();
            runtime.free_raw(packed_gate_dev).unwrap();
            runtime.free_raw(packed_up_dev).unwrap();
            runtime.free_raw(scales_gate_dev).unwrap();
            runtime.free_raw(scales_up_dev).unwrap();
            runtime.free_raw(loop_out_dev).unwrap();
            runtime.free_raw(ref_out_dev).unwrap();
        }

        let mismatches = loop_out
            .iter()
            .zip(ref_out.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            mismatches,
            0,
            "looped batch-{m} rmsnorm gate/up SwiGLU decode diverged from per-row \
                 single-stream decode at K={k} N={n}: {mismatches}/{} fp16 outputs differ",
            m * n
        );
    }
}

/// no other Qwen2.5 size hits: gate/up is K=1536,N=8960 (K<N → *general*
/// GEMV) and the down-projection is K=8960,N=1536 (K>N → *tall-skinny*
/// specialized GEMV). K=1536 is 48 block-32 groups and N=8960 is a whole
/// multiple of the 8-column CTA width, exercising the block-count and column
/// tiling boundaries at the exact production shapes. Both variants must track
/// the f64 dequant-and-matmul oracle within the fp16 accumulation floor so a
/// future kernel change cannot silently reintroduce a decode-step logit
/// divergence at these dims.
#[test]
fn fp16_gemv_matches_dequant_reference_qwen_1_5b_dims() {
    // (k, n) → (gate/up general GEMV, down-projection tall-skinny GEMV).
    for (k, n) in [(1536usize, 8960usize), (8960usize, 1536usize)] {
        let (mut worst_abs, mut worst_rel, mut max_out, mut all_finite) =
            (0.0f32, 0.0f32, 0.0f32, true);
        for (scales_fp16, with_bias) in [(false, false), (true, false), (true, true)] {
            let (abs, rel, out, finite) = run_parity_dims(k, n, scales_fp16, with_bias, false);
            worst_abs = worst_abs.max(abs);
            worst_rel = worst_rel.max(rel);
            max_out = max_out.max(out);
            all_finite &= finite;
        }
        // Same fp16-ULP-scaled magnitude bound as the general parity test.
        // K here runs deeper (up to 8960), but the observed error stays
        // within that floor, so no extra slack is needed.
        let abs_bound = (max_out * 1e-3).max(1e-3);
        eprintln!(
            "MatMulNBits fp16 GEMV parity K={k} N={n}: max_abs={worst_abs:.3e} \
                 max_rel={worst_rel:.3e} max_out={max_out:.3e} abs_bound={abs_bound:.3e}"
        );
        assert!(
            all_finite,
            "fp16 GEMV produced a non-finite output (K={k} N={n})"
        );
        assert!(
            worst_abs < abs_bound,
            "fp16 GEMV diverged from dequant reference at K={k} N={n}: \
                 max_abs={worst_abs:.3e} bound={abs_bound:.3e}"
        );
        assert!(
            worst_rel < 5e-2,
            "fp16 GEMV diverged from dequant reference at K={k} N={n}: max_rel={worst_rel:.3e}"
        );
    }
}

/// Model-agnostic block-size guard: the general-block-size fp16 decode GEMV
/// (`matmul_nbits_gemv_f16_general_bs`, selected for any `block_size != 32`)
/// must track the same f64 dequant-and-matmul oracle as the tuned block-32
/// path. Exercised at `block_size = 128` — the Qwen2.5-0.5B **v4-bs128**
/// foundry package's layout that previously failed to load — across the
/// exact q/k/v/o/gate/up/down projection dims (K=896, and the wide MLP
/// K=4864), a ragged-N tail, and both fp16/fp32 scales with and without a
/// folded bias. It also drives an explicit **asymmetric** per-block int4
/// zero-point tensor so a zero-point indexing regression in the general
/// kernel's dequant path is caught (plausible for zp-bearing non-32-block
/// models). A regression in the general block-index math (scale/zp stride,
/// K-stepping, or nibble unpack) would diverge here.
#[test]
fn fp16_gemv_matches_dequant_reference_block128() {
    // (block_size, k, n): block-128 covers the Qwen2.5-0.5B bs128 attention
    // and MLP projection shapes (K=896, wide MLP K=4864) plus a ragged N
    // (70) spanning several 8-column CTAs with a partial tail; block-64
    // proves the block index math generalizes beyond a single width. All K
    // are whole multiples of their block size.
    for (block_size, k, n) in [
        (128usize, 896usize, 896usize),
        (128usize, 896usize, 4864usize),
        (128usize, 4864usize, 896usize),
        (128usize, 896usize, 70usize),
        (64usize, 896usize, 896usize),
        (64usize, 896usize, 70usize),
    ] {
        // Any block_size != 32 must route through the general kernel.
        assert_eq!(
            select_f16_gemv_variant(k, n, block_size, true, false).variant,
            F16GemvVariant::General,
            "block_size={block_size} K={k} N={n} must select the general variant"
        );
        let (mut worst_abs, mut worst_rel, mut max_out, mut all_finite) =
            (0.0f32, 0.0f32, 0.0f32, true);
        // (scales_fp16, with_bias, explicit_zp): the last two rows exercise
        // the general kernel's asymmetric int4 zero-point dequant path.
        for (scales_fp16, with_bias, explicit_zp) in [
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (false, false, true),
            (true, true, true),
        ] {
            let (abs, rel, out, finite) =
                run_parity_dims_block(k, n, block_size, scales_fp16, with_bias, explicit_zp);
            worst_abs = worst_abs.max(abs);
            worst_rel = worst_rel.max(rel);
            max_out = max_out.max(out);
            all_finite &= finite;
        }
        // Same fp16-ULP-scaled magnitude bound as the block-32 parity tests;
        // a wider block shares one scale across more K-elements but the oracle
        // uses the identical dequant, so the accumulation floor is unchanged.
        let abs_bound = (max_out * 1e-3).max(1e-3);
        eprintln!(
            "MatMulNBits fp16 GEMV block-{block_size} parity K={k} N={n}: \
                 max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} max_out={max_out:.3e} \
                 abs_bound={abs_bound:.3e}"
        );
        assert!(
            all_finite,
            "block-{block_size} fp16 GEMV produced a non-finite output (K={k} N={n})"
        );
        assert!(
            worst_abs < abs_bound,
            "block-{block_size} fp16 GEMV diverged from dequant reference at K={k} N={n}: \
                 max_abs={worst_abs:.3e} bound={abs_bound:.3e}"
        );
        assert!(
            worst_rel < 5e-2,
            "block-{block_size} fp16 GEMV diverged from dequant reference at K={k} N={n}: \
                 max_rel={worst_rel:.3e}"
        );
    }
}

/// Asymmetric-zero-point int4 fp16 decode GEMV at Phi-4-mini's int4 dims
/// must track an f64 dequant oracle that honors the per-block zero point.
/// Phi carries explicit zero points on every MatMulNBits, so the vectorized
/// `scales_f16` GEMV that decode routes to (o_proj K=3072,N=3072 and the
/// gate/up projection K=3072,N=8192) must dequantize `(code - zp) * scale`,
/// not the symmetric `(code - 8)`. This is the mutation guard for the shared
/// `int4x8_to_half2x4_sub` primitive: a kernel that ignored the zero point
/// (subtracting the implicit 8) would diverge from the oracle far beyond the
/// fp16 floor and fail here.
#[test]
fn fp16_gemv_matches_dequant_reference_phi_int4_zp_dims() {
    // (K, N): Phi o_proj (K==N general GEMV) and gate/up (K<N general GEMV).
    for (k, n) in [(3072usize, 3072usize), (3072, 8192)] {
        let (mut worst_abs, mut worst_rel, mut max_out, mut all_finite) =
            (0.0f32, 0.0f32, 0.0f32, true);
        // Exercise both the plain asymmetric GEMV and the folded-bias
        // (residual) epilogue that the skip-rmsnorm fusion produces on the
        // preceding projection. Routed through `run_parity_dims` (block-32
        // default) so the `explicit_zp` delegation is actually driven.
        for (with_bias, explicit_zp) in [(false, true), (true, true)] {
            let (abs, rel, out, finite) = run_parity_dims(k, n, true, with_bias, explicit_zp);
            worst_abs = worst_abs.max(abs);
            worst_rel = worst_rel.max(rel);
            max_out = max_out.max(out);
            all_finite &= finite;
        }
        let abs_bound = (max_out * 1e-3).max(1e-3);
        eprintln!(
            "MatMulNBits int4 asymmetric-zp GEMV parity K={k} N={n}: max_abs={worst_abs:.3e} \
                 max_rel={worst_rel:.3e} max_out={max_out:.3e} abs_bound={abs_bound:.3e}"
        );
        assert!(
            all_finite,
            "int4 asymmetric-zp GEMV produced a non-finite output (K={k} N={n})"
        );
        assert!(
            worst_abs < abs_bound,
            "int4 asymmetric-zp GEMV diverged from dequant reference at K={k} N={n}: \
                 max_abs={worst_abs:.3e} bound={abs_bound:.3e}"
        );
        assert!(
            worst_rel < 5e-2,
            "int4 asymmetric-zp GEMV diverged from dequant reference at K={k} N={n}: \
                 max_rel={worst_rel:.3e}"
        );
    }
}

/// The GQA k/v projection routes to the deep-split asymmetric GEMV entry, so
/// it needs its own oracle check: `K_SPLIT=8` adds a second level of fp32
/// partial accumulation that `K_SPLIT=2` does not have, and a wrong
/// `columns_per_block` there does not crash -- it silently drops output
/// columns, which the oracle catches at `max_rel = 1.0` (verified by
/// building the mismatch on purpose). Note what it does NOT catch: making
/// the kernel's `K_SPLIT` SMALLER than the launch believes is numerically
/// benign, because every column still gets computed, just redundantly. Only
/// the column-dropping direction is a correctness bug, and only that
/// direction is guarded here.
///
/// K=6656, N=256 is this repo's 30B model, whose grouped-query attention
/// makes the k and v projections 16x narrower than q.
#[test]
fn fp16_gemv_matches_dequant_reference_gqa_kv_deep_split_dims() {
    let (k, n) = (6656usize, 256usize);
    let (mut worst_abs, mut worst_rel, mut max_out, mut all_finite) =
        (0.0f32, 0.0f32, 0.0f32, true);
    for (with_bias, explicit_zp) in [(false, true), (true, true)] {
        let (abs, rel, out, finite) = run_parity_dims(k, n, true, with_bias, explicit_zp);
        worst_abs = worst_abs.max(abs);
        worst_rel = worst_rel.max(rel);
        max_out = max_out.max(out);
        all_finite &= finite;
    }
    let abs_bound = (max_out * 1e-3).max(1e-3);
    eprintln!(
        "MatMulNBits GQA k/v deep-split GEMV parity K={k} N={n}: max_abs={worst_abs:.3e} \
             max_rel={worst_rel:.3e} max_out={max_out:.3e} abs_bound={abs_bound:.3e}"
    );
    assert!(
        all_finite,
        "GQA k/v deep-split GEMV produced a non-finite output"
    );
    assert!(
        worst_abs < abs_bound,
        "GQA k/v deep-split GEMV diverged from dequant reference: \
             max_abs={worst_abs:.3e} bound={abs_bound:.3e}"
    );
    assert!(
        worst_rel < 5e-2,
        "GQA k/v deep-split GEMV diverged from dequant reference: max_rel={worst_rel:.3e}"
    );
}

/// `scales_f16_zp_split_factor` must never ask for more K-slices than the
/// launch has warps, because the launch derives `columns_per_block` by
/// dividing one by the other and a zero there produces a zero-sized grid --
/// a kernel that never runs, leaving the output tensor holding stale bytes.
/// It must also actually deepen on the shape it exists for, and leave the
/// shapes that already fill the device alone.
#[test]
fn zp_split_factor_deepens_only_for_starved_grids_and_keeps_a_column_per_block() {
    let warps = (GEMV_F16_LARGE_THREADS / 32) as usize;
    // The GQA k/v projection: 64 blocks at the default factor on an A100.
    assert_eq!(
        scales_f16_zp_split_factor(256, 108),
        GEMV_F16_SCALES_F16_ZP_SPLITK8
    );
    // q and the wider projections already saturate; leave them at the tuned
    // default rather than paying for partial reductions they do not need.
    for n in [4096usize, 6656, 19968, 202048] {
        assert_eq!(
            scales_f16_zp_split_factor(n, 108),
            GEMV_F16_SCALES_F16_ZP_SPLITK,
            "N={n} fills the grid at the default split and must not deepen"
        );
    }
    // Invariant across every width and every plausible device size.
    for mp in [1u32, 16, 80, 108, 132, 148, 256] {
        for n in [1usize, 2, 8, 64, 256, 257, 431, 432, 433, 4096, 202048] {
            let factor = scales_f16_zp_split_factor(n, mp);
            assert!(
                factor <= warps && warps.is_multiple_of(factor),
                "N={n} mp={mp} produced factor {factor}, which does not divide {warps} warps"
            );
        }
    }
}
