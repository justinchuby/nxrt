use super::*;

/// The opt-in TRT-LLM interleaved + biased int4 dequant
/// (`NXRT_INTERLEAVE_DEQUANT`) must be BYTE-IDENTICAL to the fp32
/// wide-load multicol decode GEMV it replaces, on symmetric weights. The
/// converter yields `(code - 8)` in fp16 exactly as the reference path, the
/// eight products accumulate in the same ascending element order, and the
/// offline nibble-interleave only changes *how* the codes are decoded, so
/// the fp16 outputs must match bit-for-bit. Covers block-128 (glm) and
/// block-64, fp16 and fp32 scales, and a ragged N tail.
#[test]
fn int4_interleaved_dequant_is_bit_identical_to_multicol() {
    let mut ran = false;
    for (k, n, block_size, scales_fp16) in [
        (4096usize, 256usize, 128usize, true),
        (4096, 256, 128, false),
        (4096, 70, 128, true),
        (8192, 512, 128, true),
        (4096, 256, 64, true),
    ] {
        let Some(base) = run_symmetric_block_raw(
            k,
            n,
            block_size,
            scales_fp16,
            false,
            Some(false),
            None,
            None,
        ) else {
            eprintln!(
                "skipping interleaved dequant byte-identity test: CUDA runtime/headers \
                     unavailable"
            );
            return;
        };
        let inter =
            run_symmetric_block_raw(k, n, block_size, scales_fp16, true, Some(false), None, None)
                .unwrap();
        ran = true;
        let mismatches = base
            .iter()
            .zip(inter.iter())
            .filter(|(b, i)| b.to_bits() != i.to_bits())
            .count();
        assert_eq!(
            mismatches, 0,
            "interleaved int4 dequant diverged from multicol at block-{block_size} K={k} \
                 N={n} scales_fp16={scales_fp16}: {mismatches}/{n} fp16 outputs differ"
        );
    }
    assert!(
        ran,
        "interleaved dequant byte-identity test did not execute any case"
    );
}

/// The opt-in interleaved+biased lever must also be BYTE-IDENTICAL on the
/// grid-starved split-K WIDE path (`NXRT_GENERAL_SPLITK=on`), which
/// serves glm's narrow-N qkv/down projections. The offline nibble-interleave
/// leaves each lane's fp32 partial bit-identical to the non-interleaved
/// split-K wide kernel, and the K_SPLIT shared-memory reduction order is
/// unchanged, so the fp16 outputs must match bit-for-bit.
#[test]
fn int4_interleaved_dequant_is_bit_identical_to_splitk_wide() {
    let mut ran = false;
    for (k, n, block_size, scales_fp16) in [
        (4096usize, 256usize, 128usize, true),
        (4096, 256, 128, false),
        (4096, 70, 128, true),
        (8192, 128, 128, true),
    ] {
        let Some(base) =
            run_symmetric_block_raw(k, n, block_size, scales_fp16, false, Some(true), None, None)
        else {
            eprintln!(
                "skipping split-K wide interleaved byte-identity test: CUDA runtime/headers \
                     unavailable"
            );
            return;
        };
        let inter =
            run_symmetric_block_raw(k, n, block_size, scales_fp16, true, Some(true), None, None)
                .unwrap();
        ran = true;
        let mismatches = base
            .iter()
            .zip(inter.iter())
            .filter(|(b, i)| b.to_bits() != i.to_bits())
            .count();
        assert_eq!(
            mismatches, 0,
            "interleaved int4 dequant diverged from split-K wide at block-{block_size} K={k} \
                 N={n} scales_fp16={scales_fp16}: {mismatches}/{n} fp16 outputs differ"
        );
    }
    assert!(
        ran,
        "split-K wide interleaved byte-identity test did not execute any case"
    );
}

/// Two providers on one device must not share interleaved weights.
///
/// The cache is keyed by the source weight's device address, and an address
/// is only a name for a buffer while the allocator that minted it is alive.
/// While this cache was a process global, a weight freed with its session
/// left an entry behind that the next session's same-size weight could hit
/// at the recycled address -- the right kernel over somebody else's weights.
/// The rule is now structural: an entry belongs to one runtime.
///
/// The host-side falsifiers for the identity and lifetime rules, driven by a
/// deterministic recycling allocator, are in `crate::interleave_cache`; this
/// one checks the wiring on a real device.
#[test]
fn interleaved_weights_are_not_shared_between_runtimes() {
    const BYTES: usize = 4096;
    let Some((_provider_first, first)) = crate::test_support::maybe_native_runtime() else {
        eprintln!("skipping interleave runtime-scoping test: no CUDA device");
        return;
    };
    let Some((_provider_second, second)) = crate::test_support::maybe_native_runtime() else {
        return;
    };

    let packed = first.alloc_raw(BYTES).unwrap();
    let (built, warm) = ensure_interleaved(&first, packed, BYTES).unwrap();
    assert!(!warm, "the first sight of a weight must build it");
    assert_eq!(first.interleaved_weight_count(), 1);
    assert_eq!(
        second.interleaved_weight_count(),
        0,
        "a second runtime must not see the first runtime's entries"
    );

    // Same address, same length, other runtime: a global cache would serve
    // the buffer above.
    let (other, warm) = ensure_interleaved(&second, packed, BYTES).unwrap();
    assert!(
        !warm,
        "a runtime that has never interleaved this weight must build it"
    );
    assert_ne!(
        other, built,
        "two runtimes were served the same interleaved buffer for one address"
    );

    // SAFETY: allocated by `first` above and freed once.
    unsafe { first.free_raw(packed) }.unwrap();
}

/// Tearing a runtime down releases the interleaved copies it built.
///
/// The map this replaced held 4096 entries, evicted only under an LRU its
/// own documentation says never fills, and had no teardown at all: a full
/// duplicate of every routed int4 weight stayed resident for the life of the
/// process, across every session that ever loaded one.
///
/// Exercises the same `release_all` that `Drop for CudaRuntime` calls, since
/// a dropped runtime can no longer be asked what it holds. The assertion is
/// that the entry is gone -- the next ask must build again rather than be
/// served warm -- and not that the address came back from `alloc_raw`:
/// `free_raw` may park a block in its size-class pool or return it to the
/// driver depending on the pool budget, and either is correct here.
#[test]
fn tearing_down_a_runtime_releases_its_interleaved_weights() {
    const BYTES: usize = 2048;
    let Some((_provider_runtime, runtime)) = crate::test_support::maybe_native_runtime() else {
        eprintln!("skipping interleave teardown test: no CUDA device");
        return;
    };
    let packed = runtime.alloc_raw(BYTES).unwrap();
    let (_, warm) = ensure_interleaved(&runtime, packed, BYTES).unwrap();
    assert!(!warm);
    assert_eq!(runtime.interleaved_weight_count(), 1);
    assert!(
        ensure_interleaved(&runtime, packed, BYTES).unwrap().1,
        "a cached weight must report warm before teardown"
    );

    runtime.release_interleaved_weights();

    assert_eq!(
        runtime.interleaved_weight_count(),
        0,
        "teardown left interleaved weights behind"
    );
    let (_, warm) = ensure_interleaved(&runtime, packed, BYTES).unwrap();
    assert!(
        !warm,
        "teardown dropped the buffer but left the entry, so a later weight \
             at this address would be served a freed pointer"
    );

    runtime.release_interleaved_weights();
    // SAFETY: allocated by this runtime above and freed once.
    unsafe { runtime.free_raw(packed).unwrap() };
}

/// The prefetch-pipelined single-warp block-32 scales-fp16 int4 decode GEMV
/// (`matmul_nbits_gemv_f16_scales_f16_pipe`, default-on, `use_scales_f16_pipeline`)
/// must be BYTE-IDENTICAL to the original single-load entry it replaces
/// (`NXRT_GEMV_PIPELINE=0`). The pipe variant only keeps extra weight
/// loads in flight per lane (memory-level parallelism to hide the Long
/// Scoreboard stall); it preserves the EXACT lane→nibble mapping, the same
/// `accumulate_int4x8_f16_zp` calls with the same fp16 arguments in the same
/// order, and the same fp16 accumulation — so every fp16 output must match
/// bit-for-bit. A single differing bit means the reschedule reassociated the
/// K-reduction and the byte-identity contract is broken. Covers the real
/// block-32 decode projection widths (Qwen2.5-14B q/o K=N=5120, the wide MLP
/// K=13824, a small attention shape, and a ragged-N tail) across fp16 and
/// fp32 scales.
#[test]
fn scales_f16_pipeline_is_bit_identical_to_scalar() {
    let mut ran = false;
    for (k, n) in [
        (5120usize, 5120usize),
        (5120, 13824),
        (896, 896),
        (896, 4870),
    ] {
        for scales_fp16 in [true, false] {
            // The block-32 General single-warp path is the only one rerouted
            // to the pipe entry; confirm the dims select it before comparing.
            assert_eq!(
                select_f16_gemv_variant(k, n, 32, scales_fp16, false).variant,
                F16GemvVariant::General,
                "K={k} N={n} scales_fp16={scales_fp16} must select the General variant"
            );
            let Some(scalar) =
                run_symmetric_block_raw(k, n, 32, scales_fp16, false, None, Some(false), None)
            else {
                eprintln!(
                    "skipping scales-fp16 pipeline byte-identity test: CUDA runtime/headers \
                         unavailable"
                );
                return;
            };
            let pipe =
                run_symmetric_block_raw(k, n, 32, scales_fp16, false, None, Some(true), None)
                    .unwrap();
            ran = true;
            let mismatches = scalar
                .iter()
                .zip(pipe.iter())
                .filter(|(s, p)| s.to_bits() != p.to_bits())
                .count();
            assert_eq!(
                mismatches, 0,
                "prefetch-pipelined scales-fp16 GEMV diverged from the scalar entry at \
                     block-32 K={k} N={n} scales_fp16={scales_fp16}: {mismatches}/{n} fp16 \
                     outputs differ"
            );
        }
    }
    assert!(
        ran,
        "scales-fp16 pipeline byte-identity test did not execute any case"
    );
}

/// The prefetch-pipelined block-32 scales-fp16 split-K int4 GEMV
/// (`NXRT_ZP_SPLITK_PREFETCH`, default-on) keeps several weight-word
/// loads in flight per lane to hide the Long-Scoreboard weight-load latency,
/// but keeps the EXACT lane->nibble mapping, per-split accumulation order and
/// K_SPLIT shared-memory reduction of the plain split-K kernel — so every
/// fp16 output must match the plain split-K entry bit-for-bit. A single
/// differing bit means the prefetch reschedule reassociated the reduction.
/// Uses tiny-N, large-K shapes that are grid-starved on any GPU, so the
/// symmetric split-K entry is provably selected (asserted below).
#[test]
fn scales_f16_zp_splitk_prefetch_is_bit_identical_to_splitk() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping split-K prefetch byte-identity test: CUDA runtime unavailable");
        return;
    };
    let sm = runtime.capabilities().multiprocessor_count();
    let max_threads = runtime.capabilities().max_threads_per_block();
    let mut ran = false;
    for (k, n) in [(5120usize, 8usize), (13824, 16), (5120, 64)] {
        for scales_fp16 in [true, false] {
            // Guard that these dims actually select the split-K entry the
            // prefetch swap targets; otherwise the comparison is vacuous.
            assert!(
                use_f16_symmetric_splitk(k, n, sm, max_threads),
                "K={k} N={n} must select the symmetric split-K entry (sm={sm})"
            );
            let Some(plain) =
                run_symmetric_block_raw(k, n, 32, scales_fp16, false, None, None, Some(false))
            else {
                eprintln!(
                    "skipping split-K prefetch byte-identity test: CUDA runtime/headers \
                         unavailable"
                );
                return;
            };
            let pf = run_symmetric_block_raw(k, n, 32, scales_fp16, false, None, None, Some(true))
                .unwrap();
            ran = true;
            let mismatches = plain
                .iter()
                .zip(pf.iter())
                .filter(|(s, p)| s.to_bits() != p.to_bits())
                .count();
            assert_eq!(
                mismatches, 0,
                "prefetch-pipelined split-K GEMV diverged from the plain split-K entry at \
                     block-32 K={k} N={n} scales_fp16={scales_fp16}: {mismatches}/{n} fp16 \
                     outputs differ"
            );
        }
    }
    assert!(
        ran,
        "split-K prefetch byte-identity test did not execute any case"
    );
}

/// GEMM. Drives the real `MatMulNBitsKernel::run` dispatch with
/// `NXRT_MARLIN_M_GT_1=1` so the `m > 1` seam routes to Marlin,
/// exercising eligibility gating, the device repack + kernel-owned cache, and
/// the launch. Validates the output against an f64 dequant→GEMM oracle
/// (asymmetric zero points) within the relayout tolerance, and asserts the
/// capture-safety contract: the first (cold) call repacks and reports
/// NOT-capture-safe, while an identical second call hits the warm cache and
/// reports capture-safe with byte-identical output.
#[test]
#[ignore = "requires an SM80+ CUDA device"]
fn marlin_m_gt_1_op_parity_and_capture_safety() {
    let _route = TiledMarlinRoute::select();
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping Marlin M>1 op parity: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("marlin_m_gt_1_op_parity")
        .is_err()
    {
        eprintln!("skipping Marlin M>1 op parity: fp16 NVRTC headers unavailable");
        return;
    }
    if !marlin_gemm::device_supports_marlin(runtime.capabilities().compute_capability()) {
        eprintln!("skipping Marlin M>1 op parity: device is pre-SM80");
        return;
    }

    // M=16 is the first height above the default looped-GEMV boundary, so
    // this exercises the Marlin dispatch rather than the M<=8 decode loop.
    let m = 16usize;
    let k = 4096usize;
    let n = 70usize;
    let block_size = 128usize;
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;
    let zp_row_bytes = k_blocks.div_ceil(2);

    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let mut activation_f16 = vec![f16::ZERO; m * k];
    let mut activation_ref = vec![0.0f32; m * k];
    for (h, f) in activation_f16.iter_mut().zip(activation_ref.iter_mut()) {
        let value = f16::from_f32(next());
        *h = value;
        *f = value.to_f32();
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

    // Asymmetric per-(col, block) zero points, nibble-packed as the kernel
    // unpacks them (low nibble for even blocks).
    let mut zp_codes = vec![0i32; n * k_blocks];
    let mut zp_packed = vec![0u8; n * zp_row_bytes];
    for code in zp_codes.iter_mut() {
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

    let mut scale_ref = vec![0.0f32; n * k_blocks];
    let mut scale_f16 = vec![f16::ZERO; n * k_blocks];
    for i in 0..n * k_blocks {
        let h = f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5));
        scale_f16[i] = h;
        scale_ref[i] = h.to_f32();
    }

    // f64 dequant→GEMM oracle: Y[row, col] = sum_k a[row,k] * (code-zp) * scale.
    let mut expected = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for block in 0..k_blocks {
                let scale = scale_ref[col * k_blocks + block] as f64;
                let zp = zp_codes[col * k_blocks + block];
                for within in 0..block_size {
                    let depth = block * block_size + within;
                    let q = quant[col * k + depth] as i32 - zp;
                    acc += activation_ref[row * k + depth] as f64 * q as f64 * scale;
                }
            }
            expected[row * n + col] = acc as f32;
        }
    }

    let activation_dev = runtime.alloc_raw(activation_f16.len() * 2).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime.alloc_raw(scale_f16.len() * 2).unwrap();
    let zp_dev = runtime.alloc_raw(zp_packed.len()).unwrap();
    let output_dev = runtime.alloc_raw(m * n * 2).unwrap();
    // SAFETY: device buffers were sized to hold each source slice.
    unsafe {
        runtime
            .htod(as_bytes(&activation_f16), activation_dev)
            .unwrap();
        runtime.htod(&packed, packed_dev).unwrap();
        runtime.htod(as_bytes(&scale_f16), scales_dev).unwrap();
        runtime.htod(&zp_packed, zp_dev).unwrap();
    }

    let device = DeviceId::cuda(0);
    let a_shape = [m, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let zp_shape = [n, zp_row_bytes];
    let zp_strides = [zp_row_bytes as i64, 1];
    let y_shape = [m, n];
    let y_strides = [n as i64, 1];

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
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        ),
        TensorView::new(
            device_ptr(zp_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        ),
    ];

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

    // Enable the opt-in Marlin path for the duration of this test.
    // SAFETY: this ignored GPU test runs serially; no other thread reads the
    // flag concurrently.
    unsafe {
        std::env::set_var("NXRT_MARLIN_M_GT_1", "1");
    }

    let run_once = |capture_expectation: &str| -> Vec<f16> {
        let mut outputs = [TensorMut::new(
            device_ptr_mut(output_dev),
            DataType::Float16,
            &y_shape,
            &y_strides,
            device,
        )];
        run_with_prepared_workspace(&kernel, &inputs, &mut outputs).unwrap();
        runtime.synchronize().unwrap();
        let mut got = vec![f16::ZERO; m * n];
        // SAFETY: `output_dev` holds `m * n` fp16 values.
        unsafe {
            runtime.dtoh(as_bytes_mut(&mut got), output_dev).unwrap();
        }
        eprintln!(
            "Marlin M>1 op {capture_expectation}: capture_safe={}",
            kernel.last_call_capture_safe.load(Ordering::Relaxed)
        );
        got
    };

    // First call: cold repack ⇒ allocates ⇒ reported NOT capture-safe.
    let got_cold = run_once("cold");
    assert!(
        !kernel.last_call_capture_safe.load(Ordering::Relaxed),
        "cold Marlin call performs the repack allocation and must report NOT capture-safe"
    );

    // Second identical call: warm cache ⇒ no alloc ⇒ capture-safe, and the
    // static-grid kernel is deterministic so the bytes match exactly.
    let got_warm = run_once("warm");
    assert!(
        kernel.last_call_capture_safe.load(Ordering::Relaxed),
        "warm Marlin call reuses the cached repack and must report capture-safe"
    );
    assert_eq!(
        got_cold, got_warm,
        "warm replay of the static-grid Marlin kernel must be byte-identical to the cold run"
    );

    // SAFETY: reset the process-global flag so it cannot leak into other tests.
    unsafe {
        std::env::remove_var("NXRT_MARLIN_M_GT_1");
    }

    // SAFETY: each pointer came from this runtime's `alloc_raw`, freed once.
    unsafe {
        runtime.free_raw(activation_dev).unwrap();
        runtime.free_raw(packed_dev).unwrap();
        runtime.free_raw(scales_dev).unwrap();
        runtime.free_raw(zp_dev).unwrap();
        runtime.free_raw(output_dev).unwrap();
    }

    let mut worst_abs = 0.0f32;
    let mut max_out = 0.0f32;
    for (g16, e) in got_warm.iter().zip(expected.iter()) {
        let g = g16.to_f32();
        assert!(g.is_finite(), "Marlin M>1 output must be finite");
        worst_abs = worst_abs.max((g - e).abs());
        max_out = max_out.max(e.abs());
    }
    let tol = 2e-2 * max_out.max(1e-3);
    eprintln!("Marlin M>1 op parity: worst_abs={worst_abs:.5}, max_out={max_out:.5}, tol={tol:.5}");
    assert!(
        worst_abs <= tol,
        "Marlin M>1 op output exceeds tolerance: worst_abs={worst_abs} > tol={tol}"
    );
}

/// The dequantize-to-fp16 + cuBLASLt tensor-core path taken at M>1, checked
/// against the same f64 dequant→GEMM oracle the Marlin parity test uses and,
/// in the same run, against Marlin itself.
///
/// Two things are easy to get wrong here and neither shows up as a crash.
/// The dequantize kernel writes `[N, K]` (matching the packed weight's own
/// storage order, which is what makes its loads and stores coalesce), so the
/// GEMM has to transpose it back — an error in that mapping silently
/// produces a plausible-looking but wrong matrix. And the cuBLASLt call
/// needs a declared workspace: when none is supplied the launch fails
/// *after* the dequantize has already run and the caller quietly falls back
/// to Marlin, so a test that only checked the numbers would pass while
/// measuring the old path. This asserts the path actually ran.
#[test]
#[ignore = "requires an SM80+ CUDA device"]
fn dequant_f16_cublas_m_gt_1_op_parity() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping dequant-f16 cuBLASLt parity: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("dequant_f16_cublas_m_gt_1_op_parity")
        .is_err()
    {
        eprintln!("skipping dequant-f16 cuBLASLt parity: fp16 NVRTC headers unavailable");
        return;
    }

    let m = 32usize;
    let k = 1024usize;
    let n = 96usize;
    let block_size = 32usize;
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;
    let zp_row_bytes = k_blocks.div_ceil(2);

    let mut state = 0x0f1e_2d3c_4b5a_6978u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let mut activation_f16 = vec![f16::ZERO; m * k];
    let mut activation_ref = vec![0.0f32; m * k];
    for (h, f) in activation_f16.iter_mut().zip(activation_ref.iter_mut()) {
        let value = f16::from_f32(next());
        *h = value;
        *f = value.to_f32();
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

    let mut zp_codes = vec![0i32; n * k_blocks];
    let mut zp_packed = vec![0u8; n * zp_row_bytes];
    for code in zp_codes.iter_mut() {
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

    let mut scale_ref = vec![0.0f32; n * k_blocks];
    let mut scale_f16 = vec![f16::ZERO; n * k_blocks];
    for i in 0..n * k_blocks {
        let h = f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5));
        scale_f16[i] = h;
        scale_ref[i] = h.to_f32();
    }

    let mut expected = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for block in 0..k_blocks {
                let scale = scale_ref[col * k_blocks + block] as f64;
                let zp = zp_codes[col * k_blocks + block];
                for within in 0..block_size {
                    let depth = block * block_size + within;
                    let q = quant[col * k + depth] as i32 - zp;
                    acc += activation_ref[row * k + depth] as f64 * q as f64 * scale;
                }
            }
            expected[row * n + col] = acc as f32;
        }
    }

    let activation_dev = runtime.alloc_raw(activation_f16.len() * 2).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime.alloc_raw(scale_f16.len() * 2).unwrap();
    let zp_dev = runtime.alloc_raw(zp_packed.len()).unwrap();
    let output_dev = runtime.alloc_raw(m * n * 2).unwrap();
    // SAFETY: device buffers were sized to hold each source slice.
    unsafe {
        runtime
            .htod(as_bytes(&activation_f16), activation_dev)
            .unwrap();
        runtime.htod(&packed, packed_dev).unwrap();
        runtime.htod(as_bytes(&scale_f16), scales_dev).unwrap();
        runtime.htod(&zp_packed, zp_dev).unwrap();
    }

    let device = DeviceId::cuda(0);
    let a_shape = [m, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let zp_shape = [n, zp_row_bytes];
    let zp_strides = [zp_row_bytes as i64, 1];
    let y_shape = [m, n];
    let y_strides = [n as i64, 1];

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
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        ),
        TensorView::new(
            device_ptr(zp_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        ),
    ];

    let kernel = zc_kernel(&runtime, k, n, block_size);

    // Size the workspace exactly the way the executor does, through the
    // kernel's own declared requirement, so this also covers the plumbing
    // that denied the fused node a workspace in the first place.
    let metadata = [TensorMetadata {
        dtype: DataType::Float16,
        shape: &a_shape,
        present: true,
    }];
    let requirement = kernel.workspace_requirement_for(&metadata).unwrap();
    let workspace_bytes = requirement.capacity.minimum().max(1) as usize;
    let workspace_dev = runtime.alloc_raw(workspace_bytes).unwrap();

    let run_once = |dequant_f16: bool| -> Vec<f16> {
        // SAFETY: this ignored GPU test runs serially; no other thread reads
        // these flags concurrently.
        unsafe {
            std::env::set_var("NXRT_DEQUANT_F16_GEMM", if dequant_f16 { "1" } else { "0" });
            std::env::set_var("NXRT_MARLIN_M_GT_1", if dequant_f16 { "0" } else { "1" });
        }
        let mut outputs = [TensorMut::new(
            device_ptr_mut(output_dev),
            DataType::Float16,
            &y_shape,
            &y_strides,
            device,
        )];
        let workspace = Some(WorkspaceView::new(
            device_ptr_mut(workspace_dev),
            workspace_bytes,
        ));
        kernel.run(&inputs, &mut outputs, workspace).unwrap();
        runtime.synchronize().unwrap();
        let mut got = vec![f16::ZERO; m * n];
        // SAFETY: `output_dev` holds `m * n` fp16 values.
        unsafe {
            runtime.dtoh(as_bytes_mut(&mut got), output_dev).unwrap();
        }
        got
    };

    assert!(
        requirement.capacity.minimum() > 0,
        "the dequant-f16 path must declare a cuBLASLt workspace; a zero requirement means \
             the launch would fail and silently fall back to Marlin"
    );

    let got_dequant = run_once(true);
    let got_marlin = run_once(false);

    // SAFETY: reset the process-global flags so they cannot leak.
    unsafe {
        std::env::remove_var("NXRT_DEQUANT_F16_GEMM");
        std::env::remove_var("NXRT_MARLIN_M_GT_1");
    }
    // SAFETY: each pointer came from this runtime's `alloc_raw`, freed once.
    unsafe {
        runtime.free_raw(activation_dev).unwrap();
        runtime.free_raw(packed_dev).unwrap();
        runtime.free_raw(scales_dev).unwrap();
        runtime.free_raw(zp_dev).unwrap();
        runtime.free_raw(output_dev).unwrap();
        runtime.free_raw(workspace_dev).unwrap();
    }

    let mut worst_abs = 0.0f32;
    let mut worst_vs_marlin = 0.0f32;
    let mut max_out = 0.0f32;
    for ((d16, m16), e) in got_dequant
        .iter()
        .zip(got_marlin.iter())
        .zip(expected.iter())
    {
        let d = d16.to_f32();
        assert!(d.is_finite(), "dequant-f16 output must be finite");
        worst_abs = worst_abs.max((d - e).abs());
        worst_vs_marlin = worst_vs_marlin.max((d - m16.to_f32()).abs());
        max_out = max_out.max(e.abs());
    }
    let tol = 2e-2 * max_out.max(1e-3);
    eprintln!(
        "dequant-f16 cuBLASLt parity: worst_abs={worst_abs:.5} vs_marlin={worst_vs_marlin:.5} \
             max_out={max_out:.5} tol={tol:.5} workspace={workspace_bytes}B"
    );
    assert!(
        worst_abs <= tol,
        "dequant-f16 cuBLASLt output exceeds oracle tolerance: {worst_abs} > {tol}"
    );
    assert!(
        worst_vs_marlin <= tol,
        "dequant-f16 cuBLASLt output diverged from Marlin: {worst_vs_marlin} > {tol}"
    );
}

/// #864 — the decisive measurement this issue asks for. The 11.4 GB/s
/// zero-copy figure on #864/#877 was an *upper bound* measured with a
/// perfectly sequential `cuMemcpyDtoD` pull from mapped host memory. This
/// runs the **real** int4/fp16 decode GEMV (`MatMulNBits`, the exact kernel
/// plus launch config the engine selects) twice — once with its `packed`
/// weight pointer from `cuMemAlloc` (VRAM) and once from
/// `cuMemHostGetDevicePointer` over a `cuMemHostRegister(DEVICEMAP|
/// READ_ONLY)` host buffer — with **only the weight pointer differing**.
/// Everything else (activation, scales, zero-points, output) stays resident.
///
/// It reports effective GB/s (packed_bytes / kernel_time, best-of-N) for
/// both arms so the numbers are directly comparable to #877's table, and
/// asserts the two arms' outputs are **bit-identical** (a zero-copy read
/// that changes the result is a correctness failure, not a perf question).
///
/// Sizes are swept because the ~11.9 MB average per-tensor page-in fits in
/// this GPU's L2: at that size repeated VRAM reads are L2-cached and
/// *overstate* device bandwidth, inflating the ratio in the hybrid's favour.
/// The larger sizes exceed L2 and report the true cold DRAM-vs-PCIe rate the
/// real 8.33 GB layer walk sees (each weight read once per step, evicted
/// long before reuse). The honest ratio is the large-size one.
///
/// `#[ignore]`: needs a live CUDA device and page-locks host RAM; it is a
/// measurement, not a CI gate. Run solo with the GPU otherwise idle:
///   cargo test -p nxrt-ep-cuda --features cuda --release \
///     zerocopy_kernel_host_mapped_vs_vram -- --ignored --nocapture --test-threads=1
#[test]
#[ignore]
fn zerocopy_kernel_host_mapped_vs_vram_bandwidth() {
    use cudarc::driver::result::event;
    use cudarc::driver::sys;

    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping zero-copy kernel probe: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("zero-copy kernel probe")
        .is_err()
    {
        eprintln!("skipping zero-copy kernel probe: fp16 NVRTC headers unavailable");
        return;
    }
    runtime.bind().unwrap();

    const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 0x02;
    const CU_MEMHOSTREGISTER_READ_ONLY: u32 = 0x08;

    let k = zc_env_usize("ZC_K", 5120);
    let block_size = zc_env_usize("ZC_BLOCK", 32);
    let reps = zc_env_usize("ZC_REPS", 7).max(3);
    assert!(
        k.is_multiple_of(block_size),
        "K must be a multiple of block_size"
    );
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;
    let zp_row_bytes = k_blocks.div_ceil(2);
    let row_bytes = k_blocks * blob_size;

    let sizes_mib: Vec<usize> = std::env::var("ZC_SIZES_MIB")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![12, 64, 128, 256, 384]);

    let caps = runtime.capabilities();
    println!(
        "\n=== #864 zero-copy REAL-kernel bandwidth probe ===\n\
             SMs={} K={k} block_size={block_size} k_blocks={k_blocks} row_bytes/col={row_bytes} best-of-{reps}\n\
             (packed = int4 weights; only the packed pointer differs VRAM vs host-mapped)\n",
        caps.multiprocessor_count(),
    );
    println!(
        "{:>10} {:>9} {:>12} {:>12} {:>8} {:>10}",
        "packedMiB", "N", "VRAM GB/s", "host GB/s", "ratio", "match"
    );

    for mib in sizes_mib {
        let target = mib * (1usize << 20);
        let n = (target / row_bytes).max(1);
        let packed_bytes = n * row_bytes;
        let packed_mib = packed_bytes as f64 / (1u64 << 20) as f64;

        let (activation, packed, scales, zp_packed) = zc_make_inputs(k, n, block_size);

        // Resident buffers (identical for both arms).
        let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
        let scales_dev = runtime.alloc_raw(scales.len() * 2).unwrap();
        let zp_dev = runtime.alloc_raw(zp_packed.len().max(1)).unwrap();
        let output_dev = runtime.alloc_raw(n * 2).unwrap();
        // VRAM copy of the weights (the arm the managed path streams into).
        let packed_vram = runtime.alloc_raw(packed_bytes).unwrap();

        // SAFETY: each device buffer was sized to its source slice.
        unsafe {
            runtime.htod(as_bytes(&activation), activation_dev).unwrap();
            runtime.htod(as_bytes(&scales), scales_dev).unwrap();
            runtime.htod(&zp_packed, zp_dev).unwrap();
            runtime.htod(&packed, packed_vram).unwrap();
        }

        // Host-mapped weights: page-lock the same bytes READ_ONLY and take a
        // device-addressable pointer into them (the zero-copy cold path).
        let host_ptr = packed.as_ptr() as *mut c_void;
        // SAFETY: `packed` outlives the registration; it is unregistered
        // below before `packed` is dropped, and never reallocated meanwhile.
        unsafe {
            sys::cuMemHostRegister_v2(
                host_ptr,
                packed_bytes,
                CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READ_ONLY,
            )
            .result()
            .expect("cuMemHostRegister(DEVICEMAP|READ_ONLY)");
        }
        let mut packed_host_dptr: CUdeviceptr = 0;
        // SAFETY: `host_ptr` was just registered with DEVICEMAP.
        unsafe {
            sys::cuMemHostGetDevicePointer_v2(&mut packed_host_dptr, host_ptr, 0)
                .result()
                .expect("cuMemHostGetDevicePointer");
        }

        let kernel = zc_kernel(&runtime, k, n, block_size);

        let a_shape = [1usize, k];
        let a_strides = [k as i64, 1];
        let b_shape = [n, k_blocks, blob_size];
        let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
        let s_shape = [n, k_blocks];
        let s_strides = [k_blocks as i64, 1];
        let zp_shape = [n, zp_row_bytes];
        let zp_strides = [zp_row_bytes as i64, 1];
        let y_shape = [1usize, n];
        let y_strides = [n as i64, 1];
        let device = DeviceId::cuda(0);

        let make_inputs = |packed_ptr: CUdeviceptr| {
            vec![
                TensorView::new(
                    device_ptr(activation_dev),
                    DataType::Float16,
                    &a_shape,
                    &a_strides,
                    device,
                ),
                TensorView::new(
                    device_ptr(packed_ptr),
                    DataType::Uint8,
                    &b_shape,
                    &b_strides,
                    device,
                ),
                TensorView::new(
                    device_ptr(scales_dev),
                    DataType::Float16,
                    &s_shape,
                    &s_strides,
                    device,
                ),
                TensorView::new(
                    device_ptr(zp_dev),
                    DataType::Uint8,
                    &zp_shape,
                    &zp_strides,
                    device,
                ),
            ]
        };

        let time_arm = |packed_ptr: CUdeviceptr| -> Vec<f32> {
            let inputs = make_inputs(packed_ptr);
            let mut outputs = [TensorMut::new(
                device_ptr_mut(output_dev),
                DataType::Float16,
                &y_shape,
                &y_strides,
                device,
            )];
            // Warm up (first call also compiles the NVRTC module).
            kernel.run(&inputs, &mut outputs, None).unwrap();
            runtime.synchronize().unwrap();
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                let start = event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).unwrap();
                let end = event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).unwrap();
                // SAFETY: both events were just created on this context; the
                // launch enqueues on the same stream between the records.
                unsafe {
                    event::record(start, runtime.stream_ptr()).unwrap();
                    kernel.run(&inputs, &mut outputs, None).unwrap();
                    event::record(end, runtime.stream_ptr()).unwrap();
                    event::synchronize(end).unwrap();
                    times.push(event::elapsed(start, end).unwrap());
                    event::destroy(start).ok();
                    event::destroy(end).ok();
                }
            }
            times
        };

        // VRAM arm, then read its output.
        let vram_times = time_arm(packed_vram);
        let mut got_vram = vec![f16::ZERO; n];
        // SAFETY: `output_dev` holds `n` fp16 values.
        unsafe {
            runtime
                .dtoh(as_bytes_mut(&mut got_vram), output_dev)
                .unwrap()
        };

        // Host-mapped arm, then read its output.
        let host_times = time_arm(packed_host_dptr);
        let mut got_host = vec![f16::ZERO; n];
        // SAFETY: `output_dev` holds `n` fp16 values.
        unsafe {
            runtime
                .dtoh(as_bytes_mut(&mut got_host), output_dev)
                .unwrap()
        };

        let best_ms = |t: &[f32]| t.iter().cloned().fold(f32::INFINITY, f32::min);
        let med_ms = |t: &[f32]| {
            let mut s = t.to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[s.len() / 2]
        };
        let gbps = |ms: f32| (packed_bytes as f64) / (ms as f64 / 1e3) / 1e9;
        let vram_gbps = gbps(best_ms(&vram_times));
        let host_gbps = gbps(best_ms(&host_times));

        let bit_match = got_vram
            .iter()
            .zip(got_host.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());

        println!(
            "{:>10.1} {:>9} {:>12.2} {:>12.2} {:>7.2}x {:>10}",
            packed_mib,
            n,
            vram_gbps,
            host_gbps,
            vram_gbps / host_gbps,
            if bit_match { "yes" } else { "NO" }
        );
        println!(
            "           spread: VRAM best={:.4} med={:.4} ms  host best={:.4} med={:.4} ms",
            best_ms(&vram_times),
            med_ms(&vram_times),
            best_ms(&host_times),
            med_ms(&host_times),
        );

        // Release this size's resources before the next (host RAM is
        // page-locked; VRAM is scarce). Not in a Drop guard — asserting in
        // Drop trips STATUS_STACK_BUFFER_OVERRUN in this tree.
        // SAFETY: `host_ptr` is still registered and `packed` still alive.
        unsafe {
            sys::cuMemHostUnregister(host_ptr)
                .result()
                .expect("cuMemHostUnregister");
        }
        // SAFETY: each pointer came from this runtime's `alloc_raw`, freed once.
        unsafe {
            runtime.free_raw(activation_dev).unwrap();
            runtime.free_raw(scales_dev).unwrap();
            runtime.free_raw(zp_dev).unwrap();
            runtime.free_raw(output_dev).unwrap();
            runtime.free_raw(packed_vram).unwrap();
        }
        drop(packed);

        assert!(
            bit_match,
            "zero-copy host-mapped read produced a DIFFERENT result than the VRAM read \
                 (packed={packed_mib:.1} MiB, N={n}) — correctness failure"
        );
    }
}
