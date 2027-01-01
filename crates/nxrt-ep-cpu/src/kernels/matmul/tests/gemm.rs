use super::*;

// ─── Dispatch-reachability: f32 fallback for non-f16 inputs ─────────

/// Guard: f32 inputs at M≥2 must NOT enter any half-precision path.
/// Verifies the dtype check at each dispatch branch.
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn f32_m_ge2_does_not_enter_half_or_rescue_paths() {
    let (m, k, n) = (4, 32, 16);
    let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.01).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.001).collect();

    let a = Owned::f32(&[m, k], &a_data);
    let b = Owned::f32(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);

    let rescue_before = NONCONTIG_RESCUE_TEST_HITS.get();
    let bnns_before = BNNS_F16_TEST_HITS.get();
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let rescue_after = NONCONTIG_RESCUE_TEST_HITS.get();
    let bnns_after = BNNS_F16_TEST_HITS.get();

    assert_eq!(
        rescue_before, rescue_after,
        "f32 input entered rescue block"
    );
    assert_eq!(bnns_before, bnns_after, "f32 input entered BNNS f16 path");
    // Correctness check
    let result = out.to_f32();
    assert!(
        result.iter().any(|&v| v != 0.0),
        "f32 matmul produced zeros"
    );
}

/// Guard: bf16 M≥2 must NOT enter the non-contiguous rescue block
/// (which is f16-only).
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn bf16_non_contiguous_does_not_enter_f16_rescue() {
    let (m, k, n) = (4, 32, 16);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32) * 0.01 - 0.5).collect();
    let b_data_transposed: Vec<f32> = (0..n * k).map(|i| ((i % 89) as f32) * 0.01 - 0.5).collect();

    let a = Owned::bf16(&[m, k], &a_data);
    let b_physical = Owned::bf16(&[n, k], &b_data_transposed);
    let b = b_physical.with_view(&[k, n], &[1, k as i64]);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);

    let before = NONCONTIG_RESCUE_TEST_HITS.get();
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let after = NONCONTIG_RESCUE_TEST_HITS.get();

    assert_eq!(
        before, after,
        "bf16 input incorrectly entered f16-only rescue block"
    );
    let result = out.to_f32();
    assert!(
        result.iter().any(|&v| v != 0.0),
        "bf16 non-contiguous B produced all zeros"
    );
}

// ─── Thin-M GEMM dispatch reachability ──────────────────────────

/// Guard: f32 thin-M prefill (M=2..16, large K×N) on macOS must reach the
/// column-parallel NEON path, not fall through to cblas_sgemm.
#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
#[test]
fn f32_thin_m_prefill_reaches_neon_col_parallel() {
    #[cfg(any(target_os = "macos", target_os = "ios", test))]
    use std::sync::atomic::Ordering;

    // Use M=7, K=64, N=65536 to trigger the thin-M path (K*N = 4.2M > 4M threshold).
    let (m, k, n) = (7, 64, 65536);
    let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.01).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.001).collect();

    let a = Owned::f32(&[m, k], &a_data);
    let b = Owned::f32(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);

    let before = THIN_M_GEMM_TEST_HITS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let after = THIN_M_GEMM_TEST_HITS.load(Ordering::Relaxed);

    assert!(
        after > before,
        "f32 thin-M (M={m}, K={k}, N={n}) did not reach column-parallel NEON — \
             cblas_sgemm is likely intercepting this shape, which causes a ~2.5× \
             TTFT regression on large-vocab prefill"
    );
}

/// Numerics parity: thin-M NEON path produces the same results as cblas_sgemm
/// within f32 tolerance.
#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
#[test]
fn f32_thin_m_numerics_match_cblas_reference() {
    // Shapes covering the lm_head (large N) pattern.
    let cases = [(7, 64, 65536), (4, 128, 50257), (16, 32, 100000)];

    for (m, k, n) in cases {
        let a_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.013).sin()).collect();
        let b_data: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.0071).cos()).collect();

        // Compute via thin-M NEON path (constant B triggers transpose cache).
        let a = Owned::f32(&[m, k], &a_data);
        let b = Owned::f32(&[k, n], &b_data);
        let mut out_neon = Owned::zeros_f32(&[m, n]);
        let mut kernel = MatMulKernel::default();
        kernel.set_constant_inputs(&[false, true]);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [out_neon.view_mut()])
            .unwrap();

        // Reference: naive f64 accumulation.
        let mut ref_out = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for p in 0..k {
                    sum += a_data[i * k + p] as f64 * b_data[p * n + j] as f64;
                }
                ref_out[i * n + j] = sum;
            }
        }

        let neon_result = out_neon.to_f32();
        let max_ref: f64 = ref_out.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let max_err: f64 = neon_result
            .iter()
            .zip(ref_out.iter())
            .map(|(&a, &b)| (a as f64 - b).abs())
            .fold(0.0f64, f64::max);
        let rel_err = if max_ref > 0.0 {
            max_err / max_ref
        } else {
            0.0
        };

        assert!(
            rel_err < 1e-5,
            "thin-M NEON path at [{m},{k}]×[{k},{n}]: relative error {rel_err:.2e} exceeds 1e-5"
        );
    }
}

#[test]
#[ignore = "manual perf harness (#1091); run explicitly"]
fn bench_f32_gemm_ab() {
    use std::time::Instant;

    // Dispatch one kernel arm. Returns false if the arm is not compiled into
    // this build (e.g. `mlas` without the feature), so the harness degrades
    // cleanly. For `m >= 2`, `simd_packed` and `simd_gemv` are byte-for-byte
    // the same call — that identity is what makes the control valid.
    #[allow(unused_variables)]
    fn run_kind(
        kind: &str,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> bool {
        match kind {
            "generic" => {
                gemm_with_backend(CpuBackend::Generic, a, b, c, m, k, n).unwrap();
                true
            }

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "simd_packed" => {
                super::super::x86_sgemm::sgemm_simd_variant(a, b, c, m, k, n, false);
                true
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            "simd_gemv" => {
                super::super::x86_sgemm::sgemm_simd_variant(a, b, c, m, k, n, true);
                true
            }
            _ => false,
        }
    }

    // Qwen2.5-14B f32 shapes (hidden 5120, inter 13824, kv 1024, vocab
    // 152064). The M=1 rows are decode GEMVs; the M=128 rows are the prefill
    // control (unaffected by the M=1 route — see the doc comment).
    let default_shapes: Vec<(usize, usize, usize)> = vec![
        (1, 5120, 7168),    // decode: fused QKV proj (q 5120 + kv 2*1024)
        (1, 5120, 5120),    // decode: o_proj
        (1, 5120, 13824),   // decode: gate/up proj
        (1, 13824, 5120),   // decode: down proj
        (1, 5120, 152064),  // decode: lm_head
        (128, 5120, 5120),  // CONTROL prefill: o_proj
        (128, 5120, 13824), // CONTROL prefill: gate/up proj
        (128, 13824, 5120), // CONTROL prefill: down proj
    ];
    let shapes: Vec<(usize, usize, usize)> = match std::env::var("GEMM_AB_SHAPES") {
        Ok(spec) if !spec.trim().is_empty() => spec
            .split(';')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                let parts: Vec<usize> = s.split(',').map(|p| p.trim().parse().unwrap()).collect();
                (parts[0], parts[1], parts[2])
            })
            .collect(),
        _ => default_shapes,
    };
    let iters: usize = std::env::var("GEMM_AB_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let control_pct: f64 = std::env::var("GEMM_AB_CONTROL_PCT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5.0);
    let arm = std::env::var("GEMM_AB_ARM").unwrap_or_else(|_| "both".to_string());
    let want_generic = std::env::var("GEMM_AB_GENERIC").is_ok();

    let mut state = 0x1234_5678_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0
    };

    // Arm order (interleaved per shape). Isolated single-arm mode selects
    // just one, for external RSS / CPU-time attribution.
    let arms: Vec<&str> = if arm == "both" {
        let mut v = vec!["simd_packed", "simd_gemv"];
        if want_generic {
            v.push("generic");
        }
        v
    } else {
        vec![arm.as_str()]
    };

    println!(
        "f32 GEMM A/B (#1091): threads={} iters={} arm={} control_pct={}",
        rayon::current_num_threads(),
        iters,
        arm,
        control_pct
    );

    // Collected control drift (|gemv/packed - 1|) over the M>=2 rows.
    let mut worst_control_drift = 0.0f64;
    let mut control_rows = 0usize;

    for &(m, k, n) in &shapes {
        let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| next()).collect();
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        // Interleave arms at the *iteration* level, not the arm level: run
        // every available arm once per round and keep each arm's min. A
        // clean moment (or a load spike) then lands on all arms' minima
        // together, so the M>=2 control ratio stays ~1.0 unless the machine
        // is *continuously* loaded. Per-arm windows (arm A x40, then B x40)
        // let sustained load during one arm's whole window bias that arm,
        // which is exactly the noise the control is meant to catch.
        let mut avail: Vec<&str> = Vec::new();
        let mut cbufs: Vec<Vec<f32>> = Vec::new();
        for &name in &arms {
            let mut c = vec![0.0f32; m * n];
            if run_kind(name, &a, &b, &mut c, m, k, n) {
                avail.push(name); // arm compiled in; c now warmed up
                cbufs.push(c);
            }
        }
        let mut best = vec![f64::INFINITY; avail.len()];
        for _ in 0..iters {
            for (i, &name) in avail.iter().enumerate() {
                let t = Instant::now();
                run_kind(name, &a, &b, &mut cbufs[i], m, k, n);
                std::hint::black_box(&cbufs[i]);
                best[i] = best[i].min(t.elapsed().as_secs_f64());
            }
        }
        let times: Vec<(&str, f64)> = avail.iter().copied().zip(best.iter().copied()).collect();
        let g = |s: f64| flops / s / 1e9;
        let get = |k: &str| times.iter().find(|(n, _)| *n == k).map(|(_, s)| *s);
        let is_control = m >= 2;
        print!(
            "  {}{m:>4}x{k:>6}x{n:>6}:",
            if is_control { "[CTL] " } else { "      " }
        );
        for (name, s) in &times {
            print!("  {name} {:>8.3}ms ({:>6.1}GF/s)", s * 1e3, g(*s));
        }
        if let (Some(packed), Some(gemv)) = (get("simd_packed"), get("simd_gemv")) {
            print!("  gemv/packed={:.3}", gemv / packed);
            if is_control {
                worst_control_drift = worst_control_drift.max((gemv / packed - 1.0).abs());
                control_rows += 1;
            }
        }
        println!();
    }

    if control_rows > 0 {
        let pct = worst_control_drift * 100.0;
        println!(
            "CONTROL: {} M>=2 rows, worst |gemv/packed - 1| = {:.1}% (threshold {:.1}%) -> {}",
            control_rows,
            pct,
            control_pct,
            if pct > control_pct {
                "RUN NOT USABLE (machine not quiet; draw no conclusions)"
            } else {
                "OK (run usable)"
            }
        );
    }
}

// Hold weights, output allocation and pool width fixed. This intentionally
// measures dispatch inside a resident pool, without a per-call install.
#[test]
#[ignore = "release timing, run via tq with --nocapture"]
fn bench_expert_projection_dispatch() {
    use std::{hint::black_box, time::Instant};
    for workers in [2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
                let shapes = [
                    (1, 32, 64),
                    (2, 64, 32),
                    (6, 32, 64),
                    (1, 128, 128),
                    (1, 256, 128),
                    (1, 256, 256),
                    (1, 512, 512),
                    (1, 1024, 1024),
                    (1, 2048, 1536),
                ];
                for (m, k, n) in shapes {
                    let a: Vec<_> = (0..m * k).map(|i| (i % 19) as f32 * 0.01 - 0.09).collect();
                    let b: Vec<_> = (0..k * n).map(|i| (i % 31) as f32 * 0.017 - 0.21).collect();
                    let mut c = vec![0.; m * n];
                    let mut expected = c.clone();
                    gemm_bt_block(&a, &b, &mut expected, m, k, n);
                    let mut samples = [Vec::new(), Vec::new(), Vec::new()];
                    let iterations = (8_000_000usize / (m * k * n)).clamp(16, 512);
                    for arm in [0, 1, 2, 2, 1, 0, 1, 2, 0, 0, 2, 1] {
                        c.fill(f32::NAN);
                        let start = Instant::now();
                        for _ in 0..iterations {
                            let out = black_box(&mut c);
                            match arm {
                                0 => gemm_bt_col_parallel(&a, &b, out, m, k, n, workers),
                                1 => gemm_bt_block(&a, &b, out, m, k, n),
                                _ => gemm_bt(&a, &b, out, m, k, n).unwrap(),
                            }
                            black_box(&*out);
                        }
                        samples[arm].push(start.elapsed().as_secs_f64() * 1e6 / iterations as f64);
                        assert!(
                            c.iter()
                                .zip(&expected)
                                .all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.))
                        );
                        #[cfg(target_arch = "aarch64")]
                        assert_eq!(c, expected);
                    }
                    let us = samples.map(|mut xs| {
                        xs.sort_by(f64::total_cmp);
                        (xs[1] + xs[2]) * 0.5
                    });
                    eprintln!(
                        "expert workers={workers} shape={m}x{k}x{n} strips_us={:.3} serial_us={:.3} dispatch_us={:.3}",
                        us[0], us[1], us[2]
                    );
                }
            });
    }
}

/// `gemm_bt` must match the independent naive oracle across every shape that
/// exercises the `4×2` interior tile, the `dot` edge/GEMV path, `k % 8`
/// tails, odd `n`, leftover rows (`rows % 4`), the `m == 1` decode case and
/// `n == 1`.
#[test]
fn gemm_bt_matches_naive_reference_across_shapes() {
    // (m, k, n): full tiles, tails, odd n, decode rows, single row/col.
    const SHAPES: &[(usize, usize, usize)] = &[
        (1, 1, 1),     // smallest
        (1, 7, 1),     // m=1, n=1, k tail (7 % 8)
        (1, 8, 5),     // m=1, exact k block, odd n
        (1, 9, 5),     // m=1, k tail 1, odd n
        (1, 1024, 64), // decode: single token, large k
        (1, 1025, 67), // parallel output with a short final strip
        (1, 300, 300), // decode: rectangular
        (4, 16, 2),    // exactly one interior tile
        (4, 17, 2),    // interior tile + k tail
        (5, 16, 2),    // 1 full row band + 1 leftover row
        (7, 33, 9),    // 3 leftover rows, k tail, odd n
        (8, 8, 8),     // two full row bands
        (13, 64, 5),   // leftover rows + odd n
        (3, 100, 1),   // all leftover rows, single column
        (6, 1, 4),     // k = 1 (tail only, no 8-block)
        (4, 3, 2),     // k < 8 (all tail)
        (2, 5, 3),
        (129, 130, 131), // large: row-block / col-parallel + all edges
    ];
    for &(m, k, n) in SHAPES {
        let mut ra = lcg_stream(0x1234_5678 ^ (m as u32).wrapping_mul(2_654_435_761));
        let mut rb = lcg_stream(0x9E37_79B9 ^ (n as u32).wrapping_mul(40_503));
        let a: Vec<f32> = (0..m * k).map(|_| ra()).collect();
        let bt: Vec<f32> = (0..n * k).map(|_| rb()).collect();
        let want = naive_bt(&a, &bt, m, k, n);
        let mut got = vec![f32::NAN; m * n];
        gemm_bt(&a, &bt, &mut got, m, k, n).unwrap();
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3,
                "shape {m}x{k}x{n} index {idx}: got {g}, want {w}"
            );
        }
    }
}

/// The zero-extent guards must leave a correctly sized result and never
/// panic on the chunking math: `m == 0` and `n == 0` produce empty products
/// and `k == 0` produces all-zero dot products.
#[test]
fn gemm_bt_handles_zero_extents() {
    // m == 0: nothing to write.
    let mut c: Vec<f32> = Vec::new();
    gemm_bt(&[], &[0.1, 0.2, 0.3, 0.4], &mut c, 0, 4, 1).unwrap();
    assert!(c.is_empty());

    // n == 0: nothing to write.
    let mut c: Vec<f32> = Vec::new();
    gemm_bt(&[0.1, 0.2, 0.3, 0.4], &[], &mut c, 2, 2, 0).unwrap();
    assert!(c.is_empty());

    // k == 0: every dot product is the empty sum, i.e. exactly 0.
    let mut c = vec![7.0f32; 3 * 5];
    gemm_bt(&[], &[], &mut c, 3, 0, 5).unwrap();
    assert!(c.iter().all(|&v| v == 0.0), "k == 0 must zero every output");
}

/// Pin the portable fallback [`gemm_bt_block_portable`] (the non-x86 /
/// no-AVX2 path) directly against the naive oracle, since the host normally
/// takes the AVX2 path and would never exercise it.
#[test]
fn gemm_bt_block_portable_matches_naive_reference() {
    const SHAPES: &[(usize, usize, usize)] = &[(1, 7, 1), (4, 17, 3), (7, 33, 9), (13, 5, 4)];
    for &(m, k, n) in SHAPES {
        let mut ra = lcg_stream(0x0BAD_F00D ^ (k as u32));
        let mut rb = lcg_stream(0xFEED_BEEF ^ (n as u32));
        let a: Vec<f32> = (0..m * k).map(|_| ra()).collect();
        let bt: Vec<f32> = (0..n * k).map(|_| rb()).collect();
        let want = naive_bt(&a, &bt, m, k, n);
        let mut got = vec![f32::NAN; m * n];
        gemm_bt_block_portable(&a, &bt, &mut got, m, k, n);
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3,
                "scalar shape {m}x{k}x{n} index {idx}: got {g}, want {w}"
            );
        }
    }
}

/// The exact oracle the task asks for: `gemm_bt` on the native `[n][k]`
/// weight layout must equal the *removed* production path — materialize the
/// `[k][n]` transpose, then run the plain `gemm`. Values must match within a
/// tight f32 tolerance (only the summation order differs).
#[test]
#[allow(clippy::needless_range_loop)]
fn gemm_bt_matches_transpose_then_gemm() {
    // Small-m shapes exercise the `dot` GEMV path; the large-m shapes force
    // the row-block driver so the `4×2` tile kernel (and its `k` tail) runs.
    const SHAPES: &[(usize, usize, usize)] = &[
        (1, 96, 40),
        (5, 7, 9),
        (12, 64, 20),
        (4, 16, 2),
        (40, 130, 34),
        (64, 96, 48),
    ];
    for &(m, k, n) in SHAPES {
        let mut ra = lcg_stream(0xA5A5_1234 ^ (m as u32));
        let mut rb = lcg_stream(0x5A5A_9876 ^ (n as u32));
        let a: Vec<f32> = (0..m * k).map(|_| ra()).collect();
        // `bt` is the expert layout `[n][k]` (i.e. `[out][in]`).
        let bt: Vec<f32> = (0..n * k).map(|_| rb()).collect();

        // Reference: the old path — transpose `bt` into `[k][n]`, plain gemm.
        let mut b_kn = vec![0.0f32; k * n];
        for out in 0..n {
            for inp in 0..k {
                b_kn[inp * n + out] = bt[out * k + inp];
            }
        }
        let mut reference = vec![0.0f32; m * n];
        gemm_with_backend(
            CpuBackend::from_env().unwrap(),
            &a,
            &b_kn,
            &mut reference,
            m,
            k,
            n,
        )
        .unwrap();

        let mut got = vec![f32::NAN; m * n];
        gemm_bt(&a, &bt, &mut got, m, k, n).unwrap();
        for (idx, (&g, &r)) in got.iter().zip(&reference).enumerate() {
            assert!(
                (g - r).abs() <= 1e-3,
                "shape {m}x{k}x{n} index {idx}: gemm_bt {g}, transpose+gemm {r}"
            );
        }
    }
}

/// Deterministically exercise the `4×2` tile kernel and its `k` tail. A
/// single-thread Rayon pool forces the row-block driver (the
/// `native-threads=1` production path), so every `m >= 4` shape runs through
/// `tile_4x2` regardless of the ambient pool width - the ambient pool would
/// otherwise split small `m`/`n` into one-row / one-column tasks that never
/// reach the tile. Checked against the independent naive oracle.
#[test]
fn gemm_bt_tile_kernel_matches_naive_single_threaded() {
    const SHAPES: &[(usize, usize, usize)] = &[
        (8, 17, 4),   // two tile bands, k tail, even n
        (12, 130, 6), // k tail 2
        (4, 96, 2),   // exactly one tile, no tail
        (9, 33, 11),  // leftover row + odd trailing column
        (16, 256, 8),
        // Large `k`. There is no K blocking: `tile_4x2` reduces the whole
        // of `k` in one pass, so these cover a long single-pass reduction
        // and its `k % 8` scalar tail, not a panelled accumulation.
        (16, 512, 8), // long reduction, no tail
        (12, 520, 6), // long reduction, no tail
        (8, 300, 4),  // long reduction with a k%8 tail
        (8, 259, 4),  // reduction whose tail is 3 lanes, all scalar
        (13, 577, 7), // leftover rows + odd trailing column + k tail
        // The only blocking in `gemm_bt` is over columns, and it engages
        // at `n * k > NC_KB` (65536). Every shape above stays under that,
        // so without these the column-panel sweep - the change that turned
        // the largest prefill shape from a regression into a win - would
        // be covered by nothing but the 629 MiB integration fixtures.
        (8, 2000, 64),  // several full column panels
        (10, 2001, 70), // column panels with a short final panel, k tail
        (1, 2000, 40),  // the decode row, multi-panel
    ];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        for &(m, k, n) in SHAPES {
            let mut ra = lcg_stream(0x00C0_FFEE ^ (m as u32));
            let mut rb = lcg_stream(0xB16B_00B5 ^ (n as u32));
            let a: Vec<f32> = (0..m * k).map(|_| ra()).collect();
            let bt: Vec<f32> = (0..n * k).map(|_| rb()).collect();
            let want = naive_bt(&a, &bt, m, k, n);
            let mut got = vec![f32::NAN; m * n];
            gemm_bt(&a, &bt, &mut got, m, k, n).unwrap();
            for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-3,
                    "tile shape {m}x{k}x{n} index {idx}: got {g}, want {w}"
                );
            }
        }
    });
}

/// Deterministically exercise the packed `6×16` micro-kernel, its pack step,
/// its column-panel sweep and both of its remainders. Every shape here has
/// `rows >= PACK_MIN_ROWS`, which is what selects the packed path over the
/// `4×2` tile; the single-thread pool then widens the row block to the whole
/// `m` (the `native-threads=1` production path), so the pack really is built
/// once and swept by every band.
///
/// The non-vacuity assertion matters more than usual here: the packed kernel
/// is chosen by a *shape predicate*, so if that predicate is ever retuned
/// these shapes could silently stop reaching the code under test and the
/// oracle comparison would keep passing against the unpacked kernel.
#[test]
fn gemm_bt_packed_kernel_matches_naive_single_threaded() {
    const SHAPES: &[(usize, usize, usize)] = &[
        (72, 64, 16),  // 12 row bands x 1 micro-panel, no remainder at all
        (72, 64, 32),  // two micro-panels
        (73, 64, 17),  // 1 leftover row, 1 leftover column
        (77, 71, 33),  // 5 leftover rows, 1 leftover column, k tail 7
        (72, 8, 16),   // shortest k the predicate admits
        (72, 9, 16),   // k tail of 1
        (78, 128, 96), // 13 bands x 6 micro-panels
        // Large `k` shrinks the panel width, so these cross several column
        // panels - the loop that makes the pack pay for itself.
        (80, 2000, 160), // multiple full column panels
        (85, 2001, 163), // multi-panel, short final panel, both remainders
        (100, 512, 80),  // wider row extent than the MAX_MC row block
    ];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        for &(m, k, n) in SHAPES {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            assert!(
                !gemm_bt_avx2::available() || gemm_bt_prefers_packed(m, k, n),
                "shape {m}x{k}x{n} no longer reaches the packed kernel: \
                     this test would be measuring the unpacked path"
            );
            let mut ra = lcg_stream(0x0BAD_F00D ^ (m as u32));
            let mut rb = lcg_stream(0xDEAD_BEEF ^ (n as u32));
            let a: Vec<f32> = (0..m * k).map(|_| ra()).collect();
            let bt: Vec<f32> = (0..n * k).map(|_| rb()).collect();
            let want = naive_bt(&a, &bt, m, k, n);
            let mut got = vec![f32::NAN; m * n];
            gemm_bt(&a, &bt, &mut got, m, k, n).unwrap();
            for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-3,
                    "packed shape {m}x{k}x{n} index {idx}: got {g}, want {w}"
                );
            }
        }
    });
}

/// The multi-threaded packed driver: whole column panels distributed over a
/// real pool, each packed exactly once by the lane that owns it.
///
/// Every shape here is asserted to reach that driver rather than the
/// row-block one, at every thread count, so a gate change that quietly
/// routes them elsewhere fails the test instead of hollowing it out. The
/// shapes cover both remainders the driver owns (`n % 16` columns and
/// `m % 6` rows), one-panel and many-panel column extents, panel counts
/// both above and below the thread count, and `k` values with a tail.
///
/// Every `k` is at or above the gate's threshold, which is what the
/// production MoE experts look like; the row-block driver's own test covers
/// the short-`k` shapes that this gate deliberately sends there.
#[test]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn gemm_bt_packed_mt_matches_naive_across_thread_counts() {
    const SHAPES: &[(usize, usize, usize)] = &[
        (72, 2048, 16),  // 12 bands x 1 micro-panel, one panel, no remainder
        (73, 2048, 17),  // 1 leftover row, 1 leftover column
        (95, 2049, 33),  // 5 leftover rows, 1 leftover column, k tail 1
        (192, 2048, 48), // 32 bands x 3 micro-panels
        (144, 4096, 64), // narrower panels, so several of them
        (205, 2053, 51), // both remainders, k tail 5
        (121, 2048, 85), // short final panel, both remainders
        (96, 2048, 147), // short final panel at two of the widths below
        (96, 2048, 163), // short final panel at two more
        (74, 2048, 48),  // row remainder with no column remainder
    ];
    const THREADS: &[usize] = &[2, 3, 4, 8];
    // The panel width is derived from the column extent and the thread
    // count, so a shape list that happens to divide evenly at every width
    // would leave the short-final-panel path untested. Pin that it does
    // not.
    assert!(
        SHAPES
            .iter()
            .any(|&(m, _, n)| n % 16 == 0 && m % 6 != 0 && m / 6 >= *THREADS.last().unwrap()),
        "no shape has a row remainder without a column remainder: the \
             remainder pass would be reached for the wrong reason"
    );
    assert!(
        !gemm_bt_avx2::available()
            || THREADS.iter().any(|&t| {
                SHAPES.iter().any(|&(m, k, n)| {
                    let n16 = n - n % 16;
                    m / 6 >= t && n16 % gemm_bt_panel_width(k, n16, t) != 0
                })
            }),
        "no shape leaves a short final column panel at any tested thread \
             count: the driver's last-panel path would go unexercised"
    );
    for &threads in THREADS {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            for &(m, k, n) in SHAPES {
                if m / 6 < threads {
                    continue; // too few bands to fill this pool by design
                }
                assert!(
                    !gemm_bt_avx2::available()
                        || (gemm_bt_prefers_packed(m, k, n)
                            && gemm_bt_packed_mt_fits(m, k, threads)),
                    "shape {m}x{k}x{n} at {threads} threads no longer reaches \
                         the multi-threaded packed driver: this test would be \
                         measuring the row-block path"
                );
                let mut ra = lcg_stream(0x51DE_51DE ^ (m as u32));
                let mut rb = lcg_stream(0xC0FF_EE00 ^ (n as u32));
                let a: Vec<f32> = (0..m * k).map(|_| ra()).collect();
                let bt: Vec<f32> = (0..n * k).map(|_| rb()).collect();
                let want = naive_bt(&a, &bt, m, k, n);
                let mut got = vec![f32::NAN; m * n];
                gemm_bt(&a, &bt, &mut got, m, k, n).unwrap();
                for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= 1e-3,
                        "packed MT {m}x{k}x{n} at {threads} threads, \
                             index {idx} (row {}, col {}): got {g}, want {w}",
                        idx / n,
                        idx % n
                    );
                }
            }
        });
    }
}
