use super::*;

#[test]
fn matmul_f16_preserves_near_tie_argmax_after_f32_accumulation() {
    // The f32 reference margin (0.01171875) is below one f16 ULP at 20.
    // Widened accumulation must still retain the correct first-column winner
    // before the single final f16 narrowing.
    let a = Owned::f16(&[1, 4], &[1., 1., 1., 1.]);
    // Exact f16 representable input used to exercise the near-tie boundary.
    #[allow(clippy::excessive_precision)]
    let b = Owned::f16(
        &[4, 2],
        &[5.00390625, 5.0, 5.00390625, 5.0, 5.00390625, 5.0, 5.0, 5.0],
    );
    let mut out = Owned::zeros(nxrt_ir::DataType::Float16, &[1, 2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f16_as_f32(), vec![20.015625, 20.0]);
}

#[test]
fn matmul_bf16_batched() {
    let a = Owned::bf16(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let b = Owned::bf16(&[2, 2, 2], &[1., 0., 0., 1., 2., 0., 0., 2.]);
    let mut out = Owned::zeros(nxrt_ir::DataType::BFloat16, &[2, 2, 2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(
        out.to_bf16_as_f32(),
        vec![1., 2., 3., 4., 10., 12., 14., 16.]
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn matmul_bf16_native_matches_f64_reference_within_bf16_tolerance() {
    // Native `_mm512_dpbf16_ps` GEMM must (a) match an f64 reference over the
    // SAME bf16-rounded operands within bf16 tolerance, and (b) be no worse
    // than the widen-to-f32 upcast path — bf16-input products are exact in
    // f32, so both paths differ from f64 only by f32 summation rounding.
    if !x86_bf16::native_available() {
        eprintln!("skipping: host lacks avx512_bf16");
        return;
    }
    // Shapes exercise m=1 decode, general prefill, and K/N-32 tails.
    const SHAPES: &[(usize, usize, usize)] = &[
        (1, 2048, 512), // decode GEMV
        (1, 100, 40),   // decode, K & N not multiples of 32
        (32, 256, 64),  // prefill, aligned
        (17, 130, 50),  // prefill, ragged M/K/N
        (4, 33, 3),     // tiny K tail (33 = 32 + 1)
    ];

    let mut state = 0x9E37_79B9_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0 // ~[-1, 1]
    };

    let mut worst_native_rel = 0.0f64;
    let mut worst_ratio = 0.0f64;
    for &(m, k, n) in SHAPES {
        let a_f32: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let b_f32: Vec<f32> = (0..k * n).map(|_| next()).collect();

        // Round operands to bf16; both compute paths and the reference share
        // these exact bf16 values so the only difference is accumulation.
        let a_bf: Vec<half::bf16> = a_f32.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let b_bf: Vec<half::bf16> = b_f32.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let a_bits: Vec<u16> = a_bf.iter().map(|v| v.to_bits()).collect();
        let b_bits: Vec<u16> = b_bf.iter().map(|v| v.to_bits()).collect();
        let a_wide: Vec<f32> = a_bf.iter().map(|v| v.to_f32()).collect();
        let b_wide: Vec<f32> = b_bf.iter().map(|v| v.to_f32()).collect();

        // f64 reference over the bf16-rounded values.
        let mut reference = vec![0.0f64; m * n];
        // Upcast reference: widen bf16 -> f32, accumulate in f32.
        let mut upcast = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc64 = 0.0f64;
                let mut acc32 = 0.0f32;
                for depth in 0..k {
                    acc64 += a_wide[row * k + depth] as f64 * b_wide[depth * n + col] as f64;
                    acc32 += a_wide[row * k + depth] * b_wide[depth * n + col];
                }
                reference[row * n + col] = acc64;
                upcast[row * n + col] = acc32;
            }
        }

        // Native bf16 path.
        let mut native = vec![0.0f32; m * n];
        let plan = x86_bf16::Plan::new(m, k, n).unwrap();
        let mut transpose =
            vec![std::mem::MaybeUninit::<u16>::uninit(); plan.allocation_layout().size() / 2];
        let lane = nxrt_ep_api::WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut(transpose.as_mut_ptr().cast()),
            plan.allocation_layout().size(),
        );
        // SAFETY: native_available was checked above; the complete lane is
        // exclusively owned by this numerical fixture and disjoint from tensors.
        unsafe {
            plan.bind(Some(lane))
                .unwrap()
                .run(&a_bits, &b_bits, &mut native)
        }
        .unwrap();

        let rel = |got: f32, want: f64| -> f64 {
            let denom = want.abs().max(1.0);
            (got as f64 - want).abs() / denom
        };
        let mut max_native = 0.0f64;
        let mut max_upcast = 0.0f64;
        for idx in 0..m * n {
            max_native = max_native.max(rel(native[idx], reference[idx]));
            max_upcast = max_upcast.max(rel(upcast[idx], reference[idx]));
        }
        worst_native_rel = worst_native_rel.max(max_native);
        // Native must not be materially worse than the upcast reference.
        let ratio = max_native / max_upcast.max(1e-9);
        worst_ratio = worst_ratio.max(ratio);
        assert!(
            max_native <= max_upcast * 4.0 + 1e-4,
            "{m}x{k}@{k}x{n}: native rel {max_native} worse than upcast {max_upcast}"
        );
        // bf16 accumulation over K stays within a loose bf16 tolerance.
        assert!(
            max_native <= 5e-2,
            "{m}x{k}@{k}x{n}: native rel {max_native} exceeds bf16 tolerance"
        );
    }
    println!(
        "native bf16 GEMM: worst native-vs-f64 rel {worst_native_rel:.3e}, \
             worst native/upcast ratio {worst_ratio:.3}"
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn matmul_bf16_native_handles_k_tail_and_kernel_matches_kernel_path() {
    // The public MatMul kernel (which auto-routes to the native path on this
    // host) must produce a bf16 result matching a direct f64 reference for a
    // K that is not a multiple of the 32-lane bf16 width.
    if !x86_bf16::native_available() {
        eprintln!("skipping: host lacks avx512_bf16");
        return;
    }
    let (m, k, n) = (3usize, 70usize, 5usize); // 70 = 64 + 6 tail
    let mut state = 0x1357_9BDF_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 1.0
    };
    let a_f32: Vec<f32> = (0..m * k).map(|_| next()).collect();
    let b_f32: Vec<f32> = (0..k * n).map(|_| next()).collect();
    let a = Owned::bf16(&[m, k], &a_f32);
    let b = Owned::bf16(&[k, n], &b_f32);
    let mut out = Owned::zeros(nxrt_ir::DataType::BFloat16, &[m, n]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();

    // f64 reference over bf16-rounded operands, then rounded to bf16 output.
    let a_w: Vec<f32> = a_f32
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect();
    let b_w: Vec<f32> = b_f32
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect();
    let got = out.to_bf16_as_f32();
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for depth in 0..k {
                acc += a_w[row * k + depth] as f64 * b_w[depth * n + col] as f64;
            }
            let want = half::bf16::from_f32(acc as f32).to_f32();
            let denom = want.abs().max(1.0);
            let rel = (got[row * n + col] - want).abs() / denom;
            assert!(rel <= 3e-2, "K-tail mismatch at ({row},{col}): rel {rel}");
        }
    }
}

/// Sweep that sets [`HALF_PREFILL_GEBP_MIN_WEIGHT`]: blocked half GEMM vs
/// the fused widen-pack GEBP, interleaved rep-by-rep so both routes see the
/// same machine load. Both arms call the exact function the gate selects
/// between, so the crossover this prints is the crossover the gate must
/// encode -- and no environment variable is touched, which keeps it safe to
/// run inside the parallel test binary.
///
/// Pin the run (`taskset -c 0-15`) and set `RAYON_NUM_THREADS`.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "microbench: run explicitly with --ignored --nocapture"]
fn bench_half_prefill_gebp_crossover() {
    use std::time::Instant;
    if !crate::backend::require_simd_x86("bench_half_prefill_gebp_crossover") {
        return;
    }

    fn median5(mut f: impl FnMut()) -> f64 {
        let mut v: Vec<f64> = (0..5)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        v.sort_by(f64::total_cmp);
        v[2]
    }

    println!("threads={}", rayon::current_num_threads());
    println!("format,m,k,n,weight,blocked_ms,gebp_ms,blocked/gebp");
    for format in [HalfFormat::F16, HalfFormat::Bf16] {
        for &(k, n) in &[
            (256usize, 256usize), //    65_536
            (512, 512),           //   262_144
            (768, 768),           //   589_824
            (1024, 1024),         // 1_048_576
            (1536, 1536),         // 2_359_296
            (2048, 2048),         // 4_194_304
        ] {
            let b: Vec<u16> = (0..k * n)
                .map(|i| narrow_bits(format, ((i % 31) as f32 - 15.0) / 16.0))
                .collect();
            for &m in &[1usize, 2, 4, 8, 16] {
                let a: Vec<u16> = (0..m * k)
                    .map(|i| narrow_bits(format, ((i % 23) as f32 - 11.0) / 16.0))
                    .collect();
                let mut c = vec![0.0f32; m * n];
                let mut blocked = || {
                    half_gemm::gemm(
                        format,
                        &a,
                        half_gemm::MatrixLayout::row_major(k),
                        &b,
                        half_gemm::MatrixLayout::row_major(n),
                        &mut c,
                        m,
                        k,
                        n,
                    );
                };
                blocked();
                let mut gebp_c = vec![0.0f32; m * n];
                let mut gebp = || {
                    // Include fixture-owned operation storage and retirement
                    // inside the original diagnostic's timed recipe.
                    let plan = x86_sgemm::HalfPlan::new(format, m, k, n).unwrap();
                    let bytes = plan.allocation_layout().size();
                    let mut storage = vec![std::mem::MaybeUninit::<f32>::uninit(); bytes / 4];
                    let lane = nxrt_ep_api::WorkspaceView::new(
                        nxrt_ep_api::DevicePtrMut(storage.as_mut_ptr().cast()),
                        bytes,
                    );
                    // SAFETY: this ignored diagnostic's caller requires SIMD;
                    // complete fixture backing is live/exclusive and disjoint.
                    unsafe { plan.bind(Some(lane)).unwrap().run(&a, &b, &mut gebp_c) }.unwrap();
                };
                gebp();

                let blocked_ms = median5(&mut blocked);
                let gebp_ms = median5(&mut gebp);
                let weight = k * n;
                println!(
                    "{format:?},{m},{k},{n},{weight},{blocked_ms:.4},{gebp_ms:.4},{:.2}",
                    blocked_ms / gebp_ms
                );
            }
        }
    }
}

/// Sweep that sets [`HALF_WIDEN_MIN_M`]: blocked half GEMM vs widening to
/// `f32` and running the tuned SGEMM, over the `M` grid at the ambient
/// thread count. Both arms run the exact code the two routes run, so the
/// crossover this prints is the crossover the gate must encode.
///
/// Pin the run (`taskset -c 0-15`) and set `RAYON_NUM_THREADS`; an
/// oversubscribed pool inflates the parallel arm by ~2.6x on this host.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "microbench: run explicitly with --ignored --nocapture"]
fn bench_f16_half_vs_widen() {
    use std::time::Instant;

    fn median5(mut f: impl FnMut()) -> f64 {
        f();
        let mut v: Vec<f64> = (0..5)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        v.sort_by(f64::total_cmp);
        v[2]
    }

    let threads = rayon::current_num_threads();
    println!("threads={threads}");
    println!("M,K,N,half_ms,widen_ms,half/widen");
    for &(m, k, n) in &[
        (2usize, 2048usize, 2048usize),
        (8, 2048, 2048),
        (16, 2048, 2048),
        (32, 2048, 2048),
        (64, 2048, 2048),
        (128, 2048, 2048),
        (256, 2048, 2048),
        (128, 3584, 3584),
        // Weight sweep at the minimum claimed M, to site the weight guard.
        (16, 8, 8),
        (16, 16, 16),
        (16, 32, 32),
        (16, 48, 48),
        (16, 64, 64),
        (16, 96, 96),
        (16, 128, 128),
        (16, 130, 11),
        (16, 256, 256),
    ] {
        let a_src: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 * 0.01 - 0.06).collect();
        let b_src: Vec<f32> = (0..k * n).map(|i| (i % 11) as f32 * 0.01 - 0.05).collect();
        let a = Owned::f16(&[m, k], &a_src);
        let b = Owned::f16(&[k, n], &b_src);
        let (av, bv) = (a.view(), b.view());
        let geom = matmul_geometry(&av, &bv).unwrap();

        // Arm 1: the blocked half GEMM, forced by asking for a backend the
        // gate never yields for.
        let half = median5(|| {
            let out = try_matmul_half_fixture(&av, &bv, &geom, CpuBackend::Generic)
                .unwrap()
                .unwrap();
            std::hint::black_box(&out);
        });
        // Arm 2: what every caller falls through to once the gate declines.
        let widen = median5(|| {
            let a_dense = to_dense_f32_widen("MatMul", &av).unwrap();
            let b_dense = to_dense_f32_widen("MatMul", &bv).unwrap();

            let plan =
                operation::OperationPlan::f32(&geom, CpuBackend::from_env().unwrap()).unwrap();
            let out = with_operation_fixture(&plan, |execution| {
                matmul_result_fixture_with_geom(
                    a_dense,
                    b_dense,
                    &geom,
                    CpuBackend::from_env().unwrap(),
                    None,
                    execution,
                )
            })
            .unwrap();
            std::hint::black_box(&out);
        });
        println!(
            "{m},{k},{n},{half:.4},{widen:.4},{:.2}",
            half / widen.max(f64::MIN_POSITIVE)
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "microbench: run explicitly with --ignored --nocapture"]
fn bench_bf16_native_vs_upcast() {
    use std::time::Instant;
    if !x86_bf16::native_available() {
        eprintln!("skipping bench: host lacks avx512_bf16");
        return;
    }
    // Decode (m=1 GEMV) and prefill (MxKxN) shapes, LLM-representative.
    const SHAPES: &[(usize, usize, usize)] = &[
        (1, 4096, 4096),   // decode GEMV
        (1, 4096, 11008),  // decode MLP up-proj
        (128, 4096, 4096), // prefill attention proj
        (256, 2048, 8192), // prefill MLP
    ];
    let mut state = 0x5DEE_CE66_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0
    };
    let median3 = |mut f: Box<dyn FnMut() -> f64>| {
        let mut t = [f(), f(), f()];
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        t[1]
    };

    println!("bf16 GEMM microbench (native _mm512_dpbf16_ps vs widen-to-f32 + SGEMM)");
    for &(m, k, n) in SHAPES {
        let a_bits: Vec<u16> = (0..m * k)
            .map(|_| half::bf16::from_f32(next()).to_bits())
            .collect();
        let b_bits: Vec<u16> = (0..k * n)
            .map(|_| half::bf16::from_f32(next()).to_bits())
            .collect();
        let flops = 2.0 * m as f64 * k as f64 * n as f64;

        // Native bf16 path.
        let native_ms = {
            let (a, b) = (a_bits.clone(), b_bits.clone());
            median3(Box::new(move || {
                let mut c = vec![0.0f32; m * n];
                let t = Instant::now();
                {
                    // Keep test-owned transpose allocation, binding and
                    // retirement inside this diagnostic's timed recipe.
                    let plan = x86_bf16::Plan::new(m, k, n).unwrap();
                    let mut transpose = vec![
                        std::mem::MaybeUninit::<u16>::uninit();
                        plan.allocation_layout().size() / 2
                    ];
                    let lane = nxrt_ep_api::WorkspaceView::new(
                        nxrt_ep_api::DevicePtrMut(transpose.as_mut_ptr().cast()),
                        plan.allocation_layout().size(),
                    );
                    // SAFETY: actual ISA check above; complete exclusive
                    // fixture-owned Host lane is disjoint from a, b and c.
                    unsafe { plan.bind(Some(lane)).unwrap().run(&a, &b, &mut c) }.unwrap();
                }
                std::hint::black_box(&c);
                t.elapsed().as_secs_f64() * 1e3
            }))
        };

        // Upcast reference: widen bf16 -> f32, then use the crate's f32
        // SGEMM.
        let upcast_ms = {
            let (a, b) = (a_bits.clone(), b_bits.clone());
            median3(Box::new(move || {
                let t = Instant::now();
                let a_f: Vec<f32> = a
                    .iter()
                    .map(|&x| half::bf16::from_bits(x).to_f32())
                    .collect();
                let b_f: Vec<f32> = b
                    .iter()
                    .map(|&x| half::bf16::from_bits(x).to_f32())
                    .collect();
                let mut c = vec![0.0f32; m * n];
                gemm_with_backend(CpuBackend::from_env().unwrap(), &a_f, &b_f, &mut c, m, k, n)
                    .unwrap();
                std::hint::black_box(&c);
                t.elapsed().as_secs_f64() * 1e3
            }))
        };

        let g = |ms: f64| flops / (ms * 1e-3) / 1e9;
        println!(
            "  {m:>4}x{k}x{n}: native {native_ms:>8.3} ms ({:>7.1} GFLOP/s)  \
                 upcast {upcast_ms:>8.3} ms ({:>7.1} GFLOP/s)  speedup {:.2}x",
            g(native_ms),
            g(upcast_ms),
            upcast_ms / native_ms,
        );
    }
}

#[test]
fn unresolved_nt_keeps_the_portable_nn_backend_available() {
    assert!(NtGemm::resolve(CpuBackend::Generic).is_none());
    let mut result = [0.; 4];
    gemm_with_backend(
        CpuBackend::Generic,
        &[1., 2., 3., 4.],
        &[5., 6., 7., 8.],
        &mut result,
        2,
        2,
        2,
    )
    .unwrap();
    assert_eq!(result, [19., 22., 43., 50.]);
}

#[test]
#[allow(clippy::needless_range_loop)]
fn matmul_generic_block_boundaries_match_naive_reference() {
    const SHAPES: &[(usize, usize, usize)] = &[
        (65, 257, 70),
        (128, 300, 200),
        (100, 64, 4),
        (4, 256, 4),
        (1, 512, 1),
        (200, 1, 200),
    ];
    const ABS_TOLERANCE: f32 = 1e-3;

    let mut state = 0x1234_5678_u32;
    let mut next_f32 = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.25
    };

    let mut overall_max_abs_error = 0.0f32;
    for &(m, k, n) in SHAPES {
        let a_data: Vec<f32> = (0..m * k).map(|_| next_f32()).collect();
        let b_data: Vec<f32> = (0..k * n).map(|_| next_f32()).collect();

        let mut reference = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0.0f32;
                for depth in 0..k {
                    sum += a_data[row * k + depth] * b_data[depth * n + col];
                }
                reference[row * n + col] = sum;
            }
        }

        let a = Owned::f32(&[m, k], &a_data);
        let b = Owned::f32(&[k, n], &b_data);
        let mut out = Owned::zeros_f32(&[m, n]);
        MatMulKernel::default()
            .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();

        let actual = out.to_f32();
        let max_abs_error = actual
            .iter()
            .zip(&reference)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f32, f32::max);
        overall_max_abs_error = overall_max_abs_error.max(max_abs_error);
        assert!(
            max_abs_error <= ABS_TOLERANCE,
            "{m}x{k} @ {k}x{n}: max abs error {max_abs_error} exceeds {ABS_TOLERANCE}"
        );
    }

    println!("generic MatMul max abs error: {overall_max_abs_error}");
}

#[test]
fn constant_weight_prepack_reuses_weight_and_keeps_activation_live() {
    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);
    let weight = Owned::f16(&[2, 2], &[2., 0., 0., 3.]);

    let a1 = Owned::f32(&[1, 2], &[1., 2.]);
    let mut out1 = Owned::zeros_f32(&[1, 2]);
    kernel
        .execute_prepared(&[a1.view(), weight.view()], &mut [out1.view_mut()])
        .unwrap();
    assert_eq!(out1.to_f32(), vec![2., 6.]);
    // On macOS with M=1 and f16 weights, the f16 GEMV path reads weights
    // directly as f16 (via transposed_b_half) and never widens to f32 —
    // so dense[1] is NOT populated. On other platforms, dense[1] IS populated.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    assert!(
        kernel
            .prepack
            .weights
            .half_transposes
            .test_first()
            .is_some()
    );
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    assert!(kernel.prepack.dense_is_filled(1));
    assert!(!kernel.prepack.dense_is_filled(0));

    // Capture the cache pointer *before* the second execute so the
    // comparison below is a real guard: it proves the first call populated
    // the cache and the second reused it (rather than repopulating).
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    let ptr_before = kernel
        .prepack
        .weights
        .half_transposes
        .test_first()
        .unwrap()
        .as_slice()
        .as_ptr();
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    let ptr_before = kernel.prepack.dense_payload(1).unwrap().as_slice().as_ptr();

    let a2 = Owned::f32(&[1, 2], &[4., 5.]);
    let mut out2 = Owned::zeros_f32(&[1, 2]);
    kernel
        .execute_prepared(&[a2.view(), weight.view()], &mut [out2.view_mut()])
        .unwrap();
    assert_eq!(out2.to_f32(), vec![8., 15.]);

    // The pointer must be unchanged — the OnceLock was already populated.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    assert_eq!(
        kernel
            .prepack
            .weights
            .half_transposes
            .test_first()
            .unwrap()
            .as_slice()
            .as_ptr(),
        ptr_before,
        "half transpose cache was reallocated on the second execute"
    );
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    assert_eq!(
        kernel.prepack.dense_payload(1).unwrap().as_slice().as_ptr(),
        ptr_before,
        "dense[1] cache was reallocated on the second execute"
    );
}

/// The x86 f16 decode GEMV must produce the same values as the blocked
/// half GEMM it now preempts.
///
/// `N = 5` is below the kernel's 8-lane SIMD step, so the whole stripe
/// runs through the scalar tail; `K = 137` is a long odd contraction.
/// Together they exercise the edges the blocked kernel never sees.
/// The fused widen-pack prefill GEBP must agree with the blocked half GEMM
/// it replaces, *and* the assertion must be about the route that actually
/// ran -- so the call count is checked too, not inferred from the numbers.
#[test]
#[cfg(target_arch = "x86_64")]
fn half_prefill_gebp_agrees_with_the_blocked_half_gemm_and_is_the_route() {
    use nxrt_ir::DataType;

    // `k * n` must clear `HALF_PREFILL_GEBP_MIN_WEIGHT` for the route to be
    // selected at all.
    let (k, n) = (1024usize, 1024usize);
    assert!(k * n >= HALF_PREFILL_GEBP_MIN_WEIGHT);
    // Multiples of 1/16 in a small range are exact in both f16 and bf16, so
    // any mismatch is the kernel's rather than the operands' rounding.
    let b_data: Vec<f32> = (0..k * n)
        .map(|i| ((i * 13 % 31) as f32 - 15.0) / 16.0)
        .collect();

    for dtype in [DataType::Float16, DataType::BFloat16] {
        for m in [2usize, 5, 17] {
            let a_data: Vec<f32> = (0..m * k)
                .map(|i| ((i * 7 % 23) as f32 - 11.0) / 16.0)
                .collect();
            let (a, b) = match dtype {
                DataType::Float16 => (Owned::f16(&[m, k], &a_data), Owned::f16(&[k, n], &b_data)),
                _ => (Owned::bf16(&[m, k], &a_data), Owned::bf16(&[k, n], &b_data)),
            };
            let mut out = Owned::zeros_f32(&[m, n]);

            reset_half_prefill_gebp_calls();
            let mut kernel = MatMulKernel::default();
            kernel.set_constant_inputs(&[false, true]);
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            {
                // Which of the two fast routes runs is a property of the
                // host, not of the kernel, so derive the expectation from
                // the very predicates `half_workspace::TilePlan` dispatches on rather
                // than restating a hardware assumption here. Two of them
                // bite on real runners:
                //
                //   * `x86_bf16::native_available()` -- `half_workspace::TilePlan`
                //     tries the native AVX-512 BF16 kernel *before* the
                //     GEBP, so on a host with `avx512bf16` a bf16 tile
                //     legitimately never reaches the GEBP. That is the same
                //     precedence `half_decode_prefers_gebp_when` already
                //     encodes for decode. A bare
                //     `half_prefill_gebp_calls() == 1` asserts a route such
                //     a host cannot take, which is why this test was
                //     intermittently red across GitHub's mixed Linux x64
                //     pool rather than consistently so.
                //
                //   * `has_simd_x86()` -- without AVX2+FMA neither fast
                //     route is selected and the portable blocked half GEMM
                //     runs. That case is a legitimate `(0, 0)`, not a
                //     reason to skip: the numeric comparison below is the
                //     half of this test that is valuable on *every* host,
                //     so it must stay on the unconditional path.
                let format = match dtype {
                    DataType::Float16 => HalfFormat::F16,
                    _ => HalfFormat::Bf16,
                };
                let expect_native_bf16 = format == HalfFormat::Bf16 && x86_bf16::native_available();
                let expect_gebp =
                    !expect_native_bf16 && half_prefill_gebp_selected(format, m, k, n);
                let want = (u64::from(expect_gebp), u64::from(expect_native_bf16));
                assert_eq!(
                    (half_prefill_gebp_calls(), half_native_bf16_calls()),
                    want,
                    "{dtype:?} m={m}: prefill took the wrong route \
                         (avx512bf16={}, simd_x86={})",
                    x86_bf16::native_available(),
                    crate::backend::has_simd_x86()
                );
            }

            let expected = naive_matmul(&a_data, &b_data, m, k, n);
            for (actual, want) in out.to_f32().iter().zip(expected.iter()) {
                // Reordered reductions over 1024 terms need a scaled
                // tolerance; a fixed epsilon would be meaningless at these
                // magnitudes.
                let tol = 1e-3 * (1.0 + want.abs());
                assert!(
                    (actual - want).abs() <= tol,
                    "{dtype:?} m={m}: got {actual}, want {want}"
                );
            }
        }
    }
}

/// Small weights must stay on the blocked half GEMM: the fused route pays a
/// widen-pack of `B` and a fork/join that a small `B` cannot repay (0.11x
/// at 256x256; see `HALF_PREFILL_GEBP_MIN_WEIGHT`).
#[test]
#[cfg(target_arch = "x86_64")]
fn half_prefill_gebp_declines_a_weight_below_the_gate() {
    let (k, n) = (64usize, 64usize);
    assert!(k * n < HALF_PREFILL_GEBP_MIN_WEIGHT);
    let a_data: Vec<f32> = (0..8 * k).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 19) as f32 - 9.0) / 16.0).collect();

    reset_half_prefill_gebp_calls();
    let a = Owned::f16(&[8, k], &a_data);
    let b = Owned::f16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[8, n]);
    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(
        half_prefill_gebp_calls(),
        0,
        "a {k}x{n} weight must stay on the blocked half GEMM"
    );
}

/// No `m == 1` half decode is diverted away from the GEMV on weight.
///
/// This replaces a gate. `half_decode_prefers_gebp` used to hand every
/// decode with `k * n >= HALF_PREFILL_GEBP_MIN_WEIGHT` to the fused
/// widen-pack GEBP; re-measured through this kernel
/// (`benches/half_decode_gemv_ab.rs`, `f32` control divided out) that
/// divert is a 1.3x-5.0x loss at 8 threads and still a loss at the model
/// shapes at 32 -- `k = 4096` 1.1x-2.4x, a 136M `lm_head` 1.16x. The
/// mechanism is not tuning: the GEBP earns its packing by reusing a `B`
/// panel across rows of `A`, and at `m == 1` `m_panels` is 1, so every
/// panel is consumed once and none of the packing is repaid.
///
/// Asserted by *execution* rather than by asking a predicate, because the
/// predicate is what was deleted. The counter is incremented by the GEMV
/// arm alone, so a re-introduced divert fails here.
#[test]
#[cfg(target_arch = "x86_64")]
fn no_half_decode_is_diverted_off_the_gemv_on_weight() {
    if !crate::backend::require_simd_x86("no_half_decode_is_diverted_off_the_gemv_on_weight") {
        return;
    }
    // Straddles the retired threshold (0.79M / 1.05M) and then follows the
    // decode shapes of a 7B-class graph out to 45M, every one of which the
    // divert used to claim.
    let shapes = [
        (512usize, 512usize),
        (1024, 768),
        (1024, 1024),
        (2048, 2048),
        (4096, 4096),
        (4096, 11008),
    ];
    for (k, n) in shapes {
        let a_data: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
        let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 19) as f32 - 9.0) / 16.0).collect();
        for format in [HalfFormat::F16, HalfFormat::Bf16] {
            if !half_gemv::simd_available(format) {
                continue;
            }
            let (a, b) = match format {
                HalfFormat::F16 => (Owned::f16(&[1, k], &a_data), Owned::f16(&[k, n], &b_data)),
                HalfFormat::Bf16 => (Owned::bf16(&[1, k], &a_data), Owned::bf16(&[k, n], &b_data)),
            };
            let mut out = Owned::zeros_f32(&[1, n]);
            let mut kernel = MatMulKernel::default();
            kernel.set_constant_inputs(&[false, true]);
            reset_half_decode_gemv_calls();
            reset_half_prefill_gebp_calls();
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(
                half_decode_gemv_calls(),
                1,
                "{format:?} {k}x{n}: an m == 1 decode must be served by the GEMV"
            );
            assert_eq!(
                half_prefill_gebp_calls(),
                0,
                "{format:?} {k}x{n}: an m == 1 decode must not reach the prefill GEBP"
            );
        }
    }
}

/// A *batched* `m == 1` half MatMul still reaches the GEBP.
///
/// The decode GEMV declines a batch outright, and the only other
/// destination is the row-blocked half GEMM -- 16x-21x slower at these
/// weights, with identical numbers. So retiring the decode handover must
/// not be mistaken for "the GEBP never serves `m == 1`": this is the case
/// that keeps `half_prefill_gebp_selected` taking `m` without a row term.
#[test]
#[cfg(target_arch = "x86_64")]
fn a_batched_single_row_half_matmul_still_reaches_the_gebp() {
    if !crate::backend::has_simd_x86() || x86_bf16::native_available() {
        return;
    }
    let (batch, k, n) = (2usize, 1024usize, 1024usize);
    assert!(
        k * n >= HALF_PREFILL_GEBP_MIN_WEIGHT,
        "the weight must clear the GEBP gate for this to be a test"
    );
    let a_data: Vec<f32> = (0..batch * k)
        .map(|i| ((i % 17) as f32 - 8.0) / 16.0)
        .collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 19) as f32 - 9.0) / 16.0).collect();
    let a = Owned::f16(&[batch, 1, k], &a_data);
    let b = Owned::f16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[batch, 1, n]);
    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);
    reset_half_decode_gemv_calls();
    reset_half_prefill_gebp_calls();
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(
        half_decode_gemv_calls(),
        0,
        "a batched decode must not reach the non-batched GEMV"
    );
    assert!(
        half_prefill_gebp_calls() > 0,
        "a batched m == 1 decode must still be served by the GEBP"
    );
}

/// Decode below the weight threshold keeps the GEMV, in both formats.
///
/// The packing only pays for itself on a weight big enough to keep every
/// worker busy; under that the GEMV is 2.6x-5.6x ahead of the blocking
/// path, so this is where `bf16` decode actually changed.
#[test]
#[cfg(target_arch = "x86_64")]
fn decode_on_a_small_weight_keeps_the_gemv() {
    let (k, n) = (512usize, 512usize);
    assert!(
        k * n < HALF_PREFILL_GEBP_MIN_WEIGHT,
        "the shape must stay under the weight gate"
    );
    let a_data: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 19) as f32 - 9.0) / 16.0).collect();

    for format in [HalfFormat::F16, HalfFormat::Bf16] {
        if !half_gemv::simd_available(format) {
            continue;
        }
        reset_half_prefill_gebp_calls();
        reset_half_decode_gemv_calls();
        let (a, b) = match format {
            HalfFormat::F16 => (Owned::f16(&[1, k], &a_data), Owned::f16(&[k, n], &b_data)),
            HalfFormat::Bf16 => (Owned::bf16(&[1, k], &a_data), Owned::bf16(&[k, n], &b_data)),
        };
        let mut out = Owned::zeros_f32(&[1, n]);
        let mut kernel = MatMulKernel::default();
        kernel.set_constant_inputs(&[false, true]);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            half_decode_gemv_calls(),
            1,
            "{format:?} M=1 on a {k}x{n} weight must take the GEMV"
        );
        assert_eq!(
            half_prefill_gebp_calls(),
            0,
            "{format:?} M=1 on a {k}x{n} weight must not pack"
        );
        // The GEMV must never widen B to f32 -- that is 4x the stored
        // weight and was the cost `try_matmul_half_into` existed to avoid.
        assert!(
            !kernel.prepack.dense_is_filled(1),
            "{format:?} decode must not widen B to f32"
        );
        // It *may* hold one transpose at the stored width, because the
        // `[N, K]` kernel is 1.6x-2.9x faster and 2.7x-9.3x more accurate
        // than reading `[K, N]` in place. What must never happen is that
        // copy being unbudgeted: the memory plan sizes this buffer from
        // `weight_transpose_cache_predicted_bytes`, so the prediction has
        // to cover whatever the kernel actually retained. This assertion
        // replaces an older "must not transpose at all" -- the concern it
        // encoded (a silent, weight-scaled resident buffer) is preserved,
        // and now checked against the number the plan budgets.
        if let Some(bt) = kernel.prepack.weights.half_transposes.test_first() {
            assert_eq!(
                bt.as_slice().len(),
                k * n,
                "{format:?} a retained transpose must be exactly the weight"
            );
            let (node, graph) = half_matmul_node(format, k, n);
            let predicted = node_weight_transpose_cache_bytes(&node, &graph);
            assert!(
                predicted >= (bt.as_slice().len() * 2) as u64,
                "{format:?} retained {} bytes but the plan predicted {predicted}",
                bt.as_slice().len() * 2
            );
        }

        let want = naive_matmul(&a_data, &b_data, 1, k, n);
        for (index, (g, w)) in out.to_f32().iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 2e-2 * (1.0 + w.abs()),
                "{format:?} column {index}: {g} != {w}"
            );
        }
    }
}
