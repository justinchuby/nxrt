use super::*;

#[test]
fn fp16_gemv_variant_selection_is_structural() {
    // The down variant is selected by the tall-skinny (K>N) block-32 fp16
    // shape *class*, generalizing across models — not by a magic K/N.
    let qwen = select_f16_gemv_variant(QWEN_DOWN_K, QWEN_DOWN_N, 32, true, false);
    assert_eq!(qwen.variant, F16GemvVariant::DownProjection);
    assert_eq!(
        qwen.reason,
        "variant=down_projection;class=tall_skinny(K>N);block_size=32;\
             scales=fp16;K%32==0"
    );

    // Non-Qwen tall-skinny down/output projections, including contractions
    // larger than the former activation-staging limit, must also select it.
    for (k, n) in [
        (5632, 2048),
        (11008, 4096),
        (2048, 512),
        (4096, 4096 - 32),
        (32_768, 4096),
    ] {
        let selection = select_f16_gemv_variant(k, n, 32, true, false);
        assert_eq!(
            selection.variant,
            F16GemvVariant::DownProjection,
            "tall-skinny K={k}, N={n} must select the down variant"
        );
    }

    // Wide (N>=K) projections, non-multiple-of-32 K, and non-block-32 all
    // fall back.
    let general_cases = [
        (896, 4864, 32, true),    // gate/up: N > K
        (896, 896, 32, true),     // square: K == N is not tall-skinny
        (896, 151_936, 32, true), // lm_head: N >> K
        (4880, 896, 32, true),    // 4880 % 32 != 0
        (4864, 896, 64, true),    // block_size != 32
    ];
    for (k, n, block_size, scales_fp16) in general_cases {
        let selection = select_f16_gemv_variant(k, n, block_size, scales_fp16, false);
        assert_eq!(
            selection.variant,
            F16GemvVariant::General,
            "K={k}, N={n}, block_size={block_size} must retain the general GEMV"
        );
    }

    // fp32 scales are never down-eligible even for a tall-skinny shape.
    assert_eq!(
        select_f16_gemv_variant(QWEN_DOWN_K, QWEN_DOWN_N, 32, false, false).variant,
        F16GemvVariant::General,
    );

    let asymmetric = select_f16_gemv_variant(QWEN_DOWN_K, QWEN_DOWN_N, 32, true, true);
    assert_eq!(asymmetric.variant, F16GemvVariant::General);
    assert_eq!(
        asymmetric.reason,
        "variant=general;zero_points=explicit;down_projection requires symmetric zp=8"
    );
}

#[test]
fn scales_f16_pipe_well_occupied_routes_lm_head_to_plain() {
    // The pipe-vs-plain occupancy gate keys only on N, the launch's
    // columns-per-CTA and the live SM count — no model-specific magic.
    // qwen3.5-0.8b measured shapes on an H200 (132 SMs, 8-warp large launch
    // => 8 columns per CTA):
    //   LM head  N=248320 -> grid 31040 (~235 CTAs/SM): WELL-OCCUPIED -> plain
    //   proj     N=4096   -> grid 512   (~3.9 CTAs/SM): grid-starved  -> pipe
    assert!(
        scales_f16_pipe_well_occupied(248_320, 8, 132),
        "the wide LM-head projection must be treated as well-occupied (plain)"
    );
    assert!(
        !scales_f16_pipe_well_occupied(4096, 8, 132),
        "a grid-starved N=4096 projection must keep the pipe entry"
    );

    // Device-derived, not a fixed N: the same width flips with the SM count.
    // grid = ceil(N/cols); well-occupied when grid >= mp_count*32.
    // N=8192, cols=8 -> grid 1024; threshold(mp)=mp*32.
    assert!(
        scales_f16_pipe_well_occupied(8192, 8, 32),
        "grid 1024 >= 32*32=1024 on a 32-SM device is well-occupied"
    );
    assert!(
        !scales_f16_pipe_well_occupied(8192, 8, 33),
        "grid 1024 < 33*32=1056 on a 33-SM device stays grid-starved"
    );

    // Degenerate inputs must not divide by zero.
    assert!(scales_f16_pipe_well_occupied(1_000_000, 0, 1));
    assert!(!scales_f16_pipe_well_occupied(1, 8, 0));
}

/// The asymmetric block-32 split-K gate recognises two separate reasons to
/// split, so a saturated grid alone no longer vetoes it.
///
/// The wide-N/large-K case is the one that regressed real decode: an
/// occupancy-only rule sent a 26B model's N~5k-20k, K=6656/19968 projections
/// to the single-warp pipe entry, which measured 5% slower in kernel time
/// and issued 15% more launches per token than split-K on a 108-SM A100.
#[test]
fn asymmetric_splitk_gate_splits_for_bandwidth_as_well_as_for_occupancy() {
    let a100 = 108u32;
    let starved_n = 8; // far below SMs * 16
    let saturated_n = 19968;

    assert!(
        use_scales_f16_zp_splitk_gate(512, starved_n, a100),
        "a grid-starved projection must still split to fill idle SMs, \
             whatever K is"
    );
    assert!(
        use_scales_f16_zp_splitk_gate(6656, saturated_n, a100),
        "a saturated grid must still split when K is deep enough for the \
             halved load chain to pay for the extra reduction"
    );
    assert!(
        !use_scales_f16_zp_splitk_gate(512, saturated_n, a100),
        "a saturated grid with a shallow K keeps the occupancy-only rule, \
             which nothing has measured against"
    );
    assert!(
        use_scales_f16_zp_splitk_gate(ZP_SPLITK_BANDWIDTH_MIN_K, saturated_n, a100)
            && !use_scales_f16_zp_splitk_gate(ZP_SPLITK_BANDWIDTH_MIN_K - 1, saturated_n, a100),
        "the K threshold is inclusive at the measured depth and does not \
             extrapolate below it"
    );
}

#[test]
fn symmetric_int8_splitk_gate_targets_grid_starved_only() {
    // The symmetric (no zero-point) int8 decode GEMV reuses the symmetric
    // int4 grid-fill predicate: split-K fires only when the single-warp grid
    // is too narrow to fill the device (N < mp_count * 16), so the
    // already-occupied wide projections keep the byte-identical single-warp
    // entry. qwen3.5-0.8b int8 shapes on an H200 (132 SMs => threshold 2112):
    //   N=1024 (down/o)  -> grid-starved  -> split-K
    //   N=2048           -> grid-starved  -> split-K
    //   N=3584 / N=6144  -> occupied      -> single-warp
    let (mp, max_threads) = (132u32, GEMV_F16_LARGE_THREADS);
    assert!(
        use_f16_symmetric_splitk(2048, 1024, mp, max_threads),
        "grid-starved N=1024 symmetric int8 must take split-K"
    );
    assert!(
        use_f16_symmetric_splitk(1024, 2048, mp, max_threads),
        "grid-starved N=2048 symmetric int8 must take split-K"
    );
    assert!(
        !use_f16_symmetric_splitk(1024, 3584, mp, max_threads),
        "occupied N=3584 symmetric int8 must keep the single-warp entry"
    );
    assert!(
        !use_f16_symmetric_splitk(1024, 6144, mp, max_threads),
        "occupied N=6144 symmetric int8 must keep the single-warp entry"
    );
    // K < 512 is ineligible (no whole 256-wide split step to spread).
    assert!(!use_f16_symmetric_splitk(256, 512, mp, max_threads));
    // Device-derived, not a fixed N: the same width flips with the SM count.
    assert!(use_f16_symmetric_splitk(1024, 3584, 256, max_threads));
}

#[test]
fn splitk_smalln_single_column_is_shape_driven_and_general() {
    // A narrow (grid-starved) projection — e.g. a GQA k/v projection with
    // N = kv_heads * head_dim (2*128 = 256) — under-fills the device with the
    // multicol hybrid (grid = ceil(256/8) = 32 CTAs << 132 SMs), so it must
    // prefer the byte-identical single-column split-K wide entry whose 4x
    // larger grid fills the idle SMs.
    assert!(
        splitk_smalln_prefers_single_column(256, 132),
        "a narrow N=256 kv projection must fall back to the single-column entry"
    );
    // Larger GQA kv widths that still under-fill also flip (shape-driven, not
    // a single magic constant): N=512 -> grid 64 < 132.
    assert!(splitk_smalln_prefers_single_column(512, 132));

    // The medium/large projections (down_proj / q / o at N~4096) keep the
    // multicol hybrid: grid = ceil(4096/8) = 512 >= 132 SMs, so the register
    // blocking wins and the grid already fills the device.
    assert!(
        !splitk_smalln_prefers_single_column(4096, 132),
        "a wide N=4096 projection must keep the multicol hybrid"
    );
    assert!(!splitk_smalln_prefers_single_column(27_392, 132));

    // Device-derived, not model-specific: the same N flips on a bigger device
    // (more SMs to fill) and holds on a tiny one.
    assert!(
        splitk_smalln_prefers_single_column(1024, 132),
        "N=1024 -> grid 128 < 132 SMs still under-fills a large device"
    );
    assert!(
        !splitk_smalln_prefers_single_column(1024, 100),
        "N=1024 -> grid 128 >= 100 SMs fills a smaller device"
    );

    // Env override forces the decision for A/B measurement.
    // SAFETY: serial logic test (--test-threads=1); the flag is cleared below
    // so it cannot leak into other tests.
    unsafe {
        std::env::set_var("NXRT_GEMV_SPLITK_SMALLN_SINGLECOL", "1");
    }
    assert!(splitk_smalln_prefers_single_column(4096, 132));
    unsafe {
        std::env::set_var("NXRT_GEMV_SPLITK_SMALLN_SINGLECOL", "0");
    }
    assert!(!splitk_smalln_prefers_single_column(256, 132));
    unsafe {
        std::env::remove_var("NXRT_GEMV_SPLITK_SMALLN_SINGLECOL");
    }
}

#[test]
fn accuracy4_warps_follow_grid_fill_boundaries() {
    for sms in [1, 16, 132] {
        let target = sms as usize * ACCURACY4_GEMV_FILL_CTAS_PER_SM;
        for warps in [2, 4, 8] {
            let n = (target - 1) * warps as usize;
            assert_eq!(select_accuracy4_gemv_warps(n, sms), warps / 2);
            assert_eq!(select_accuracy4_gemv_warps(n + 1, sms), warps);
        }
    }
    assert_eq!(select_accuracy4_gemv_warps(1, 0), 1);
}

#[test]
fn down_columns_fill_the_device_and_never_undersplit() {
    // Wide down projection: the 8-column grid already clears the ~2-wave
    // target, so keep the cheapest 8-column launch.
    assert_eq!(
        select_down_columns(65_536, 132),
        (8, GEMV_F16_DOWN_ENTRY),
        "a wide down projection must keep the 8-column launch"
    );
    // Mid-width: 8-column grid underfills but the 4-column one clears it.
    assert_eq!(
        select_down_columns(8192, 132),
        (4, GEMV_F16_DOWN_C4_ENTRY),
        "a mid-width down projection must split to 4 columns/CTA"
    );
    // Grid-starved (Qwen2.5-7B down N=3584 on an H200's 132 SMs): split to
    // the measured-optimal 2 columns/CTA.
    assert_eq!(
        select_down_columns(3584, 132),
        (2, GEMV_F16_DOWN_C2_ENTRY),
        "a grid-starved down projection must split to 2 columns/CTA"
    );
    // Even a tiny N never drops below 2 columns/CTA (1-column launches
    // over-subscribe and re-read the activation 8x, erasing the gain).
    assert_eq!(select_down_columns(64, 132).0, 2);
    // A tiny/degenerate device (clamped to >=1 SM) has a small target, so a
    // wide-enough N stays on the cheapest 8-column launch instead of
    // over-splitting.
    assert_eq!(select_down_columns(3584, 0), (8, GEMV_F16_DOWN_ENTRY));
}

#[test]
fn accuracy4_stage64_is_limited_to_sub_wave_block32_grids() {
    assert!(use_accuracy4_stage64(4608, 132, (9, 0), 64 * 1024));
    assert!(!use_accuracy4_stage64(4608, 46, (8, 9), 48 * 1024));
    assert!(!use_accuracy4_stage64(4608, 28, (8, 6), 48 * 1024));
    assert!(!use_accuracy4_stage64(4608, 132, (9, 0), 1024));
    assert!(!use_accuracy4_stage64(65_536, 132, (9, 0), 64 * 1024));
}

/// Byte-identity guard for routing `use_accuracy4_stage64`'s resident-warp
/// estimate through the arch layer: the arch helper must reproduce the exact
/// pre-refactor inline ladder for every compute capability, so the stage-64
/// decision (and therefore H200's selection) is provably unchanged.
#[test]
fn accuracy4_resident_warps_matches_prior_inline_ladder() {
    fn prior_inline_ladder(compute_capability: (u32, u32)) -> u32 {
        match compute_capability {
            (8, 0) | (9.., _) => 64,
            _ => 48,
        }
    }
    for major in 0u32..=13 {
        for minor in 0u32..=12 {
            let cc = (major, minor);
            assert_eq!(
                crate::arch::decode_resident_warps_per_sm(cc),
                prior_inline_ladder(cc),
                "arch resident-warp ladder diverged from the frozen inline ladder at {cc:?}"
            );
        }
    }
    // And the full stage-64 decision is unchanged across a shape/arch sweep.
    for &(n, sms, cc, smem) in &[
        (4608usize, 132u32, (9u32, 0u32), 64 * 1024u32),
        (4608, 46, (8, 9), 48 * 1024),
        (4608, 28, (8, 6), 48 * 1024),
        (1024, 132, (9, 0), 64 * 1024),
        (65_536, 132, (9, 0), 64 * 1024),
        (2048, 84, (8, 9), 64 * 1024),
        (4096, 68, (8, 6), 64 * 1024),
    ] {
        let resident = prior_inline_ladder(cc) as usize;
        let resident_ctas = resident / (GEMV_ACCURACY4_THREADS as usize / 32);
        let one_wave = (sms.max(1) as usize).saturating_mul(resident_ctas);
        let expected = smem >= GEMV_ACCURACY4_STAGE64_SHARED_BYTES
            && n.div_ceil(GEMV_ACCURACY4_COLUMNS_PER_BLOCK) < one_wave;
        assert_eq!(
            use_accuracy4_stage64(n, sms, cc, smem),
            expected,
            "stage64 decision changed for n={n} sms={sms} cc={cc:?} smem={smem}"
        );
    }
}

#[test]
fn symmetric_fp16_splitk_is_device_driven_and_falls_back_on_small_gpus() {
    assert!(use_f16_symmetric_splitk(896, 1152, 132, 1024));
    assert!(!use_f16_symmetric_splitk(896, 1152, 46, 1024));
    assert!(!use_f16_symmetric_splitk(896, 1152, 132, 128));
    assert!(!use_f16_symmetric_splitk(256, 1024, 132, 1024));
}

#[test]
fn fp16_down_projection_loads_activation_directly_into_registers() {
    let start = GEMV_F16_SRC
        .find("void matmul_nbits_gemv_f16_scales_f16_down_tpl")
        .expect("down-projection template must exist");
    let body = &GEMV_F16_SRC[start..];
    let end = body
        .find("\n}\n\n// Default 8-column down projection")
        .expect("down-projection template must have a bounded body");
    let body = &body[..end];

    assert!(
        !body.contains("activation_shared"),
        "down projection must not round-trip activations through shared memory"
    );
    for offset in [
        "activation_block);",
        "activation_block + 8);",
        "activation_block + 16);",
        "activation_block + 24);",
    ] {
        assert!(
            body.contains(offset),
            "down projection must directly load the block-32 activation at {offset}"
        );
    }
}

#[test]
fn fp16_gemv_matches_dequant_reference() {
    let (mut worst_abs, mut worst_rel, mut max_out, mut all_finite) =
        (0.0f32, 0.0f32, 0.0f32, true);
    for (scales_fp16, with_bias) in [(false, false), (true, false), (true, true)] {
        let (abs, rel, out, finite) = run_parity(scales_fp16, with_bias);
        worst_abs = worst_abs.max(abs);
        worst_rel = worst_rel.max(rel);
        max_out = max_out.max(out);
        all_finite &= finite;
    }
    // fp16 output ULP is 2^-11 (~4.9e-4) of a value's magnitude, so the
    // absolute error floor scales with the largest output component. Bound
    // the observed abs error against that magnitude with 2x headroom for the
    // fp32-vs-f64 reduction-order drift accumulated over K=4096.
    let abs_bound = (max_out * 1e-3).max(1e-3);
    eprintln!(
        "MatMulNBits fp16 GEMV parity: max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} \
             max_out={max_out:.3e} abs_bound={abs_bound:.3e}"
    );
    assert!(all_finite, "fp16 GEMV produced a non-finite output");
    assert!(
        worst_abs < abs_bound,
        "fp16 GEMV diverged from dequant reference: max_abs={worst_abs:.3e} bound={abs_bound:.3e}"
    );
    // Relative error (against a 1e-1 floor so near-zero columns do not
    // explode the ratio) isolates the per-element accuracy from the output
    // magnitude and must stay well under 5e-2.
    assert!(
        worst_rel < 5e-2,
        "fp16 GEMV diverged from dequant reference: max_rel={worst_rel:.3e}"
    );
}

/// Multi-request batch decode byte-identity guard for the looped fp16 decode
/// GEMV (limiter B fix). For `1 < m <= DECODE_GEMV_LOOP_MAX_M`, `run_f16`
/// runs the specialized single-row decode GEMV once per row instead of the
/// portable tiled prefill GEMM. Because each row is dispatched through the
/// *identical* `dispatch_f16_decode_gemv_row` path the M==1 decode step uses,
/// row `r` of the batched output must be BIT-for-BIT equal to running that
/// row alone as an M==1 GEMV. This is the strong form of the bit-identity
/// claim: batched decode is byte-identical to single-stream decode, so a
/// batch cannot change any user's logits. A regression that reintroduced a
/// tiled-GEMM (fp32-accumulation, different reduction order) batch path — or
/// mis-strided the per-row sub-views — would diverge here.
#[test]
fn decode_gemv_loop_is_byte_identical_to_per_row_singlestream() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping looped decode GEMV byte-identity test: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping looped decode GEMV byte-identity test: fp16 NVRTC headers unavailable");
        return;
    }

    // Qwen2.5-0.5B-ish block-32 shapes: square attention proj and the wide
    // MLP (K<N general GEMV, K>N tall-skinny GEMV). m=4 sits inside the
    // default loop window (max_m=8).
    for (k, n) in [
        (896usize, 896usize),
        (896usize, 4864usize),
        (4864usize, 896usize),
    ] {
        let m = 4usize;
        let block_size = 32usize;
        let k_blocks = k / block_size;
        let blob_size = block_size / 2;

        let mut state = 0x0123_4567_89ab_cdefu64 ^ ((k as u64) << 20) ^ (n as u64);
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

        // Symmetric int4 weights (implicit zp=8), block-32, no bias.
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
        for s in scale_f16.iter_mut() {
            *s = f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5));
        }

        let activation_dev = runtime.alloc_raw(activation_f16.len() * 2).unwrap();
        let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
        let scales_dev = runtime.alloc_raw(scale_f16.len() * 2).unwrap();
        let loop_out_dev = runtime.alloc_raw(m * n * 2).unwrap();
        let ref_out_dev = runtime.alloc_raw(n * 2).unwrap();
        // SAFETY: device buffers were sized to hold each source slice.
        unsafe {
            runtime
                .htod(as_bytes(&activation_f16), activation_dev)
                .unwrap();
            runtime.htod(&packed, packed_dev).unwrap();
            runtime.htod(as_bytes(&scale_f16), scales_dev).unwrap();
        }

        let device = DeviceId::cuda(0);
        let b_shape = [n, k_blocks, blob_size];
        let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
        let scales_shape = [n, k_blocks];
        let scales_strides = [k_blocks as i64, 1];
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

        // Batched path: m>1 routes through the looped single-row decode GEMV.
        let a_shape_m = [m, k];
        let a_strides_m = [k as i64, 1];
        let y_shape_m = [m, n];
        let y_strides_m = [n as i64, 1];
        let inputs_m = vec![
            TensorView::new(
                device_ptr(activation_dev),
                DataType::Float16,
                &a_shape_m,
                &a_strides_m,
                device,
            ),
            packed_view,
            scales_view,
        ];
        {
            let mut outputs_m = [TensorMut::new(
                device_ptr_mut(loop_out_dev),
                DataType::Float16,
                &y_shape_m,
                &y_strides_m,
                device,
            )];
            // Warm once so scratch pools are allocated, then the measured run
            // must report capture-safe (mirrors the M==1 decode contract).
            run_with_prepared_workspace(&kernel, &inputs_m, &mut outputs_m).unwrap();
            run_with_prepared_workspace(&kernel, &inputs_m, &mut outputs_m).unwrap();
            runtime.synchronize().unwrap();
        }
        assert!(
            kernel.last_call_capture_safe.load(Ordering::Relaxed),
            "warm looped decode GEMV must report capture-safe (K={k} N={n})"
        );
        let mut loop_out = vec![f16::ZERO; m * n];
        // SAFETY: `loop_out_dev` holds `m * n` fp16 values.
        unsafe {
            runtime
                .dtoh(as_bytes_mut(&mut loop_out), loop_out_dev)
                .unwrap();
        }

        // Reference: run each row alone as an independent M==1 GEMV over the
        // same weights and the same (offset) activation row.
        let mut ref_out = vec![f16::ZERO; m * n];
        for r in 0..m {
            let a_off = (r * k * 2) as CUdeviceptr;
            let a_shape_1 = [1usize, k];
            let a_strides_1 = [k as i64, 1];
            let y_shape_1 = [1usize, n];
            let y_strides_1 = [n as i64, 1];
            let inputs_1 = vec![
                TensorView::new(
                    device_ptr(activation_dev + a_off),
                    DataType::Float16,
                    &a_shape_1,
                    &a_strides_1,
                    device,
                ),
                packed_view,
                scales_view,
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
            runtime.free_raw(packed_dev).unwrap();
            runtime.free_raw(scales_dev).unwrap();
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
            "looped batch-{m} decode GEMV diverged from per-row single-stream decode at \
                 K={k} N={n}: {mismatches}/{} fp16 outputs differ",
            m * n
        );
    }
}
