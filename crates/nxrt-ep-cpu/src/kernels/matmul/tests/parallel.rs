use super::*;

#[test]
fn aliasing_output_takes_fallback_and_is_correct() {
    // DeviceIoBinding permits input/output aliasing. Construct an output that
    // shares A's backing buffer; the direct path must be rejected and the
    // owned-buffer fallback must still produce the correct result even though
    // A is read while C is written to the same memory.
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DataType, DeviceId};

    // A = [[1,2],[3,4]] shared with C; B = column swap so C = [[2,1],[4,3]].
    let mut shared = vec![1.0f32, 2.0, 3.0, 4.0];
    let b_buf = [0.0f32, 1.0, 1.0, 0.0];
    let shape = vec![2usize, 2];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let a_ptr = shared.as_ptr() as *const std::ffi::c_void;
    let c_ptr = shared.as_mut_ptr() as *mut std::ffi::c_void;

    let a = TensorView::new(
        DevicePtr(a_ptr),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    let b = TensorView::new(
        DevicePtr(b_buf.as_ptr() as *const std::ffi::c_void),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    let c = TensorMut::new(
        DevicePtrMut(c_ptr),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );

    // Output aliases input A: direct path must be rejected.
    assert!(!output_is_direct_f32_eligible(&a, &b, &c));

    MatMulKernel::default()
        .execute_prepared(&[a, b], &mut [c])
        .unwrap();
    // Fallback computed the full result into a temp buffer before writing.
    assert_eq!(shared, vec![2.0, 1.0, 4.0, 3.0]);
}

#[test]
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn accelerate_sgemm_matches_generic_for_small_shapes() {
    let shapes = [(1, 4, 4), (2, 3, 5), (4, 8, 4), (1, 16, 16), (8, 8, 8)];
    for (m, k, n) in shapes {
        let a: Vec<f32> = (0..m * k)
            .map(|i| (i as f32 * 0.7 + 0.3).sin() * 2.0)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| (i as f32 * 1.3 + 0.7).cos() * 2.0)
            .collect();
        let mut generic_out = vec![0.0f32; m * n];
        let mut accel = vec![0.0f32; m * n];
        gemm_with_backend(CpuBackend::Generic, &a, &b, &mut generic_out, m, k, n).unwrap();
        gemm_with_backend(CpuBackend::Accelerate, &a, &b, &mut accel, m, k, n).unwrap();
        for idx in 0..m * n {
            let diff = (generic_out[idx] - accel[idx]).abs();
            assert!(
                diff < 1e-4,
                "[{m},{k},{n}][{idx}]: g={} a={} d={}",
                generic_out[idx],
                accel[idx],
                diff
            );
        }
    }
}

#[test]
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn accelerate_decode_gemv_matches_generic_at_model_scale() {
    let shapes = [(1, 896, 896), (1, 896, 4864), (1, 4864, 896)];
    for (m, k, n) in shapes {
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.31 + 0.17).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.13 + 0.71).cos()).collect();
        let mut generic_out = vec![0.0f32; m * n];
        let mut accel = vec![0.0f32; m * n];
        gemm_with_backend(CpuBackend::Generic, &a, &b, &mut generic_out, m, k, n).unwrap();
        gemm_with_backend(CpuBackend::Accelerate, &a, &b, &mut accel, m, k, n).unwrap();
        let max_rel = generic_out
            .iter()
            .zip(accel.iter())
            .map(|(g, a)| (g - a).abs() / g.abs().max(1e-8))
            .fold(0.0f32, f32::max);
        // Chew measured the worst model-scale accumulation-order drift at
        // 1.57%; 1.8% keeps modest cross-machine headroom without letting a
        // real GEMV regression hide behind the old 2% envelope.
        assert!(max_rel < 1.8e-2, "[{m},{k},{n}]: max_rel={max_rel}");
    }
}

#[test]
fn generic_borrowed_columns_preserve_panel_order_and_output_bounds() {
    for threads in [1, 2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for m in [1, 3, 7] {
            for k in [0, 1, KC - 1, KC, KC + 1, 2 * KC + 3] {
                for n in [1, 3, NR + 1, 67] {
                    let a: Vec<f32> = (0..m * k)
                        .map(|i| ((i % 37) as f32 - 18.0) * 0.0037)
                        .collect();
                    let b: Vec<f32> = (0..k * n)
                        .map(|i| ((i % 29) as f32 - 14.0) * 0.0061)
                        .collect();
                    let expected = generic_panel_order_reference(&a, &b, m, k, n);
                    let mut storage = vec![f32::from_bits(0x7fc0_1234); m * n + 2];
                    pool.install(|| {
                        gemm_with_backend(
                            CpuBackend::Generic,
                            &a,
                            &b,
                            &mut storage[1..m * n + 1],
                            m,
                            k,
                            n,
                        )
                    })
                    .unwrap();
                    assert_eq!(storage[0].to_bits(), 0x7fc0_1234);
                    assert_eq!(storage[m * n + 1].to_bits(), 0x7fc0_1234);
                    for (index, (&got, &want)) in
                        storage[1..m * n + 1].iter().zip(&expected).enumerate()
                    {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "threads={threads} m={m} k={k} n={n} index={index}"
                        );
                    }
                }
            }
        }
    }
    for (m, n) in [(0, 9), (3, 0)] {
        gemm_generic(&[], &[], &mut [], m, 7, n);
    }
}

#[test]
fn generic_borrowed_columns_reach_the_native_dispatch_and_special_values() {
    use std::sync::atomic::Ordering;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let before = GENERIC_BORROWED_COLS_TEST_HITS.load(Ordering::Relaxed);
    let (m, k, n) = (3, KC + 1, 17);
    let a: Vec<f32> = (0..m * k).map(|i| [1.0, -1.0, 0.0][i / k]).collect();
    let patterns = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let b: Vec<f32> = (0..k * n)
        .map(|i| patterns[(i % n) % patterns.len()])
        .collect();
    let expected = generic_panel_order_reference(&a, &b, m, k, n);
    assert!(expected.iter().any(|x| x.is_infinite()));
    assert!(expected.iter().any(|x| x.is_nan()));
    assert!(expected.iter().any(|x| x.is_finite() && *x != 0.0));
    let mut actual = vec![42.0; m * n];
    pool.install(|| gemm_with_backend(CpuBackend::Generic, &a, &b, &mut actual, m, k, n))
        .unwrap();
    assert!(GENERIC_BORROWED_COLS_TEST_HITS.load(Ordering::Relaxed) > before);
    for (&got, &want) in actual.iter().zip(&expected) {
        if want.is_nan() {
            assert!(got.is_nan());
        } else {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }
}

#[test]
#[ignore = "manual Generic GEMM copy/borrow diagnostic; run under the host lock"]
fn bench_generic_borrowed_columns_ab() {
    use std::hint::black_box;
    use std::time::Instant;
    fn cpu_seconds() -> Option<f64> {
        #[cfg(unix)]
        {
            let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
            // SAFETY: the OS initializes the writable rusage on success.
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
                0,
                "Generic GEMM CPU-time probe failed: {}",
                std::io::Error::last_os_error()
            );
            // SAFETY: successful getrusage initialized usage.
            let usage = unsafe { usage.assume_init() };
            Some(
                (usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) as f64
                    + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) as f64 * 1e-6,
            )
        }
        #[cfg(not(unix))]
        {
            None
        }
    }
    println!("threads,m,k,n,iterations,arm,cpu_ms,wall_ms,cpu_min_ms,cpu_max_ms");
    for threads in [1, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for (m, k, n) in [
            (1, 256, 512),
            (1, 1025, 257),
            (1, 2048, 2048),
            (3, 1025, 513),
            (7, 1025, 513),
            (15, 257, 131),
        ] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i % 37) as f32 - 18.0) * 0.0037)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.0061)
                .collect();
            // Short per-call regions make process CPU-time samples mostly
            // scheduler/spin jitter. Batch a deterministic amount of work
            // in each sample, then normalize to one complete GEMM call.
            let iterations = (1usize << 24).div_ceil(m * k * n).clamp(1, 128);
            let expected = generic_panel_order_reference(&a, &b, m, k, n);
            let mut buffers = [vec![0.0; m * n], vec![0.0; m * n], vec![0.0; m * n]];
            let mut cpus: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
            let mut walls = cpus.clone();
            for repetition in 0..21 {
                for offset in 0..3 {
                    let arm = (repetition + offset) % 3;
                    let kernel = if arm == 0 {
                        copying_generic_reference::gemm_generic
                    } else {
                        gemm_generic
                    };
                    let run = |out: &mut [f32]| {
                        pool.install(|| kernel(black_box(&a), black_box(&b), out, m, k, n))
                    };
                    run(&mut buffers[arm]);
                    assert!(
                        buffers[arm]
                            .iter()
                            .zip(&expected)
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                    );
                    let cpu = cpu_seconds();
                    let wall = Instant::now();
                    for _ in 0..iterations {
                        run(black_box(&mut buffers[arm]));
                    }
                    let elapsed = wall.elapsed().as_secs_f64();
                    let used = cpu_seconds().zip(cpu).map(|(end, start)| end - start);
                    assert!(
                        buffers[arm]
                            .iter()
                            .zip(&expected)
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                    );
                    if let Some(used) = used {
                        cpus[arm].push(used * 1e3 / iterations as f64);
                    }
                    walls[arm].push(elapsed * 1e3 / iterations as f64);
                }
            }
            for arm in 0..3 {
                cpus[arm].sort_by(f64::total_cmp);
                walls[arm].sort_by(f64::total_cmp);
                let cpu = if cpus[arm].is_empty() {
                    "unavailable".to_string()
                } else {
                    format!("{:.6}", cpus[arm][10])
                };
                let low = cpus[arm]
                    .first()
                    .map_or_else(|| "unavailable".to_string(), |x| format!("{x:.6}"));
                let high = cpus[arm]
                    .last()
                    .map_or_else(|| "unavailable".to_string(), |x| format!("{x:.6}"));
                let label = ["copying", "borrowed", "borrowed_control"][arm];
                println!(
                    "{threads},{m},{k},{n},{iterations},{label},{cpu},{:.6},{low},{high}",
                    walls[arm][10]
                );
            }
        }
    }
}

#[test]
fn col_parallel_gemm_matches_reference_for_m1() {
    let (m, k, n) = (1, 256, 512);
    let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.41 + 0.13).sin()).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.23 + 0.57).cos()).collect();
    let mut reference = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += a[i * k + p] * b[p * n + j];
            }
            reference[i * n + j] = s;
        }
    }
    let mut col_par = vec![0.0f32; m * n];
    gemm_generic_col_parallel(&a, &b, &mut col_par, m, k, n, 8);
    for idx in 0..m * n {
        let diff = (reference[idx] - col_par[idx]).abs();
        assert!(
            diff < 1e-4,
            "[{m},{k},{n}][{idx}]: ref={} col={} d={}",
            reference[idx],
            col_par[idx],
            diff
        );
    }
}

/// Guard: an FP16 weight MatMul at M=1 (decode shape) must reach the NEON
/// GEMV path on Apple Silicon, not the half-precision blocked GEMM.  If the
/// dispatch order changes so `try_matmul_half_into` intercepts M=1 before the
/// GEMV, decode throughput drops ~4×.  This test would have caught the
/// `half_gemm.rs` regression that took native FP16 from 60→13 tok/s.
///
/// Both A and B are Float16 to exercise the real fp16-model dispatch: the
/// regression occurs precisely when `try_matmul_half_into` matches (f16, f16) at
/// M=1 before the GEMV path can claim it.
#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
#[test]
fn fp16_m1_decode_reaches_neon_gemv_not_half_gemm() {
    #[cfg(any(target_os = "macos", target_os = "ios", test))]
    use std::sync::atomic::Ordering;

    let (k, n) = (64, 32);
    let a_data: Vec<f32> = (0..k).map(|i| (i as f32) * 0.01).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.001).collect();

    let a = Owned::f16(&[1, k], &a_data);
    let b = Owned::f16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[1, n]);

    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);

    let before = GEMV_F16_TEST_HITS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let after = GEMV_F16_TEST_HITS.load(Ordering::Relaxed);

    assert!(
        after > before,
        "FP16 M=1 decode did not reach neon_gemv_f16_col_parallel — \
             half_gemm.rs is likely intercepting M=1 before the GEMV path, \
             which causes a ~4× decode throughput regression"
    );
    // Sanity: output should be finite
    assert!(
        out.to_f32().iter().all(|v| v.is_finite()),
        "GEMV produced non-finite output"
    );
}

// ─── BNNS prefill dispatch reachability ─────────────────────────

/// Guard: FP16 M≥2 prefill on macOS must reach the BNNS path, not
/// the portable half_gemm. The BNNS path reaches AMX at ~2451 GFLOPS
/// vs 52 GFLOPS for the NEON blocked GEMM.
#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
#[test]
fn fp16_m_ge2_prefill_reaches_bnns_not_half_gemm() {
    if !accelerate_gemm::bnns_matmul_available() {
        eprintln!("BNNS not available, skipping dispatch guard");
        return;
    }

    let (m, k, n) = (4, 64, 32);
    let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.01).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.001).collect();

    let a = Owned::f16(&[m, k], &a_data);
    let b = Owned::f16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);

    let before = BNNS_F16_TEST_HITS.get();
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let after = BNNS_F16_TEST_HITS.get();

    assert!(
        after > before,
        "FP16 M≥2 prefill did not reach BNNS path — \
             the portable half_gemm.rs is likely intercepting before BNNS, \
             which would regress prefill by ~47×"
    );
    assert!(
        out.to_f32().iter().all(|v| v.is_finite()),
        "BNNS produced non-finite output"
    );
}

/// Guard: BF16 M≥2 must NOT reach the BNNS path (BNNS only supports f16).
/// Verified by checking that bf16 output matches the portable half_gemm
/// reference — if BNNS were used, it would reinterpret bf16 bits as f16,
/// producing wildly incorrect results.
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn bf16_m_ge2_does_not_reach_bnns() {
    let (m, k, n) = (4, 64, 32);
    let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.01).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.001).collect();

    let a = Owned::bf16(&[m, k], &a_data);
    let b = Owned::bf16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();

    // Compute f64 reference from the actual bf16-rounded values
    let a_bf16: Vec<half::bf16> = a_data.iter().map(|&v| half::bf16::from_f32(v)).collect();
    let b_bf16: Vec<half::bf16> = b_data.iter().map(|&v| half::bf16::from_f32(v)).collect();
    let mut ref_c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for p in 0..k {
                sum += a_bf16[i * k + p].to_f64() * b_bf16[p * n + j].to_f64();
            }
            ref_c[i * n + j] = sum;
        }
    }

    let result = out.to_f32();
    let max_rel = result
        .iter()
        .zip(&ref_c)
        .filter(|(_, r)| r.abs() > 1e-6)
        .map(|(a, r)| (((*a as f64) - r) / r).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_rel < 0.05,
        "BF16 M≥2 max relative error {max_rel:.6} — if extremely large, \
             BNNS may be reinterpreting bf16 bits as f16"
    );
}

/// Numerics parity: end-to-end MatMulKernel with f16 at M≥2 must match
/// the f64 reference, exercising the BNNS dispatch path on macOS.
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn bnns_f16_prefill_matches_f64_reference_via_matmul_kernel() {
    let (m, k, n) = (8, 64, 32);
    let a_data: Vec<f32> = (0..m * k)
        .map(|i| ((i % 997) as f32) * 0.001 - 0.5)
        .collect();
    let b_data: Vec<f32> = (0..k * n)
        .map(|i| ((i % 991) as f32) * 0.001 - 0.5)
        .collect();

    let a = Owned::f16(&[m, k], &a_data);
    let b = Owned::f16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();

    let a_f16: Vec<half::f16> = a_data.iter().map(|&v| half::f16::from_f32(v)).collect();
    let b_f16: Vec<half::f16> = b_data.iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut ref_c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for p in 0..k {
                sum += a_f16[i * k + p].to_f64() * b_f16[p * n + j].to_f64();
            }
            ref_c[i * n + j] = sum;
        }
    }

    let result = out.to_f32();
    let max_rel = result
        .iter()
        .zip(&ref_c)
        .filter(|(_, r)| r.abs() > 1e-6)
        .map(|(a, r)| (((*a as f64) - r) / r).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_rel < 0.01,
        "BNNS f16 prefill max relative error {max_rel:.6} exceeds 1%"
    );
}

/// Guard: Non-constant non-contiguous f16 B at M≥2 must NOT enter the
/// rescue block (which would produce all zeros). Instead it must fall
/// through to the generic `matmul_prepacked_into` path and
/// produce correct results via f32 widening.
///
/// This is the test that would have caught Blocking Bug #1 — the rescue
/// block originally lacked the `constant_inputs[1]` guard.
#[test]
fn f16_non_constant_non_contiguous_b_produces_correct_result() {
    let (m, k, n) = (4, 32, 16);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32) * 0.01 - 0.5).collect();
    // B stored as [N, K] (transposed layout), viewed as [K, N] with
    // column-major strides [1, K] — this is non-contiguous for a [K,N]
    // shape but valid memory.
    let b_data_transposed: Vec<f32> = (0..n * k).map(|i| ((i % 89) as f32) * 0.01 - 0.5).collect();

    let a = Owned::f16(&[m, k], &a_data);
    // Physical layout is [N, K] row-major; view as [K, N] column-major
    let b_physical = Owned::f16(&[n, k], &b_data_transposed);
    let b = b_physical.with_view(&[k, n], &[1, k as i64]);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    // Crucially: B is NOT constant — simulates an activation from another op
    kernel.set_constant_inputs(&[false, false]);

    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();

    // Compute f64 reference: C[i,j] = sum_p A[i,p] * B[p,j]
    // B[p,j] in column-major with strides [1,K] means element [p,j] is at
    // physical offset j*K + p, which is b_data_transposed[j*k + p].
    let a_f16: Vec<half::f16> = a_data.iter().map(|&v| half::f16::from_f32(v)).collect();
    let b_f16: Vec<half::f16> = b_data_transposed
        .iter()
        .map(|&v| half::f16::from_f32(v))
        .collect();
    let mut ref_c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for p in 0..k {
                sum += a_f16[i * k + p].to_f64() * b_f16[j * k + p].to_f64();
            }
            ref_c[i * n + j] = sum;
        }
    }

    let result = out.to_f32();
    // Must not be all zeros (that was the bug)
    assert!(
        result.iter().any(|&v| v != 0.0),
        "Non-constant non-contiguous B produced all-zero output — \
             the rescue block is being entered without constant_inputs[1] guard"
    );
    let max_rel = result
        .iter()
        .zip(&ref_c)
        .filter(|(_, r)| r.abs() > 1e-6)
        .map(|(a, r)| (((*a as f64) - r) / r).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_rel < 0.02,
        "Non-constant non-contiguous B: max relative error {max_rel:.6} exceeds 2%"
    );
}

/// Constant non-contiguous f16 B at M≥2 correctly enters the rescue block
/// and uses the cached contiguous copy or BNNS trans_b path.
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn f16_constant_non_contiguous_b_enters_rescue_block() {
    let (m, k, n) = (4, 32, 16);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32) * 0.01 - 0.5).collect();
    let b_data_transposed: Vec<f32> = (0..n * k).map(|i| ((i % 89) as f32) * 0.01 - 0.5).collect();

    let a = Owned::f16(&[m, k], &a_data);
    let b_physical = Owned::f16(&[n, k], &b_data_transposed);
    let b = b_physical.with_view(&[k, n], &[1, k as i64]);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    // B IS constant — should enter rescue block
    kernel.set_constant_inputs(&[false, true]);

    let before = NONCONTIG_RESCUE_TEST_HITS.get();
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let after = NONCONTIG_RESCUE_TEST_HITS.get();

    assert!(
        after > before,
        "Constant non-contiguous B did not enter the rescue block — \
             dispatch may be falling through to the slow f32-widen path"
    );

    // Verify correctness regardless of path taken
    let a_f16: Vec<half::f16> = a_data.iter().map(|&v| half::f16::from_f32(v)).collect();
    let b_f16: Vec<half::f16> = b_data_transposed
        .iter()
        .map(|&v| half::f16::from_f32(v))
        .collect();
    let mut ref_c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for p in 0..k {
                sum += a_f16[i * k + p].to_f64() * b_f16[j * k + p].to_f64();
            }
            ref_c[i * n + j] = sum;
        }
    }

    let result = out.to_f32();
    assert!(
        result.iter().any(|&v| v != 0.0),
        "Constant non-contiguous B produced all-zero output"
    );
    let max_rel = result
        .iter()
        .zip(&ref_c)
        .filter(|(_, r)| r.abs() > 1e-6)
        .map(|(a, r)| (((*a as f64) - r) / r).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_rel < 0.02,
        "Constant non-contiguous B: max relative error {max_rel:.6} exceeds 2%"
    );
}

// ─── Dispatch-reachability coverage: column-major GEMV (M=1) ────────

/// Guard: M=1 decode with a constant column-major f16 B must reach the
/// zero-copy column-major GEMV path (no transpose needed).
#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
#[test]
fn fp16_m1_column_major_b_reaches_colmaj_gemv() {
    #[cfg(any(target_os = "macos", target_os = "ios", test))]
    use std::sync::atomic::Ordering;

    let (k, n) = (64, 32);
    let a_data: Vec<f32> = (0..k).map(|i| (i as f32) * 0.01).collect();
    // B stored as [N,K] row-major; viewed as [K,N] column-major strides [1,K]
    let b_transposed: Vec<f32> = (0..n * k).map(|i| (i as f32) * 0.001).collect();

    let a = Owned::f16(&[1, k], &a_data);
    let b_phys = Owned::f16(&[n, k], &b_transposed);
    let b = b_phys.with_view(&[k, n], &[1, k as i64]);
    let mut out = Owned::zeros_f32(&[1, n]);

    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);

    let before = GEMV_F16_COLMAJ_TEST_HITS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let after = GEMV_F16_COLMAJ_TEST_HITS.load(Ordering::Relaxed);

    assert!(
        after > before,
        "FP16 M=1 column-major B did not reach the zero-copy GEMV path"
    );

    // Verify correctness: C[j] = sum_p A[p] * B[p,j]
    // B[p,j] with strides [1,K] ⇒ physical offset j*K + p
    let a_f16: Vec<half::f16> = a_data.iter().map(|&v| half::f16::from_f32(v)).collect();
    let b_f16: Vec<half::f16> = b_transposed
        .iter()
        .map(|&v| half::f16::from_f32(v))
        .collect();
    let mut ref_c = vec![0.0f64; n];
    for j in 0..n {
        for p in 0..k {
            ref_c[j] += a_f16[p].to_f64() * b_f16[j * k + p].to_f64();
        }
    }
    let result = out.to_f32();
    assert!(
        result.iter().any(|&v| v != 0.0),
        "Column-major GEMV produced zeros"
    );
    let max_rel = result
        .iter()
        .zip(&ref_c)
        .filter(|(_, r)| r.abs() > 1e-6)
        .map(|(a, r)| (((*a as f64) - r) / r).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_rel < 0.01,
        "Column-major GEMV: max relative error {max_rel:.6} exceeds 1%"
    );
}

// ─── Dispatch-reachability: non-constant non-contiguous (the bug path) ──

/// Guard: non-constant non-contiguous f16 B at M=1 must NOT enter the
/// column-major GEMV (which requires constant_inputs[1]) — it must fall
/// through to the generic path and produce correct results.
#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
#[test]
fn fp16_m1_non_constant_colmaj_b_does_not_reach_gemv() {
    #[cfg(any(target_os = "macos", target_os = "ios", test))]
    use std::sync::atomic::Ordering;

    let (k, n) = (64, 32);
    let a_data: Vec<f32> = (0..k).map(|i| (i as f32) * 0.01).collect();
    let b_transposed: Vec<f32> = (0..n * k).map(|i| (i as f32) * 0.001).collect();

    let a = Owned::f16(&[1, k], &a_data);
    let b_phys = Owned::f16(&[n, k], &b_transposed);
    let b = b_phys.with_view(&[k, n], &[1, k as i64]);
    let mut out = Owned::zeros_f32(&[1, n]);

    let mut kernel = MatMulKernel::default();
    // Non-constant B — should NOT reach the GEMV path
    kernel.set_constant_inputs(&[false, false]);

    let before = GEMV_F16_COLMAJ_TEST_HITS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let after = GEMV_F16_COLMAJ_TEST_HITS.load(Ordering::Relaxed);

    assert_eq!(
        before, after,
        "Non-constant B incorrectly reached column-major GEMV"
    );
    // Still must produce correct output (via generic path)
    let result = out.to_f32();
    assert!(
        result.iter().any(|&v| v != 0.0),
        "Non-constant M=1 non-contiguous B produced all zeros"
    );
}

// ─── Dispatch-reachability: non-contiguous rescue block variations ───

/// Guard: M≥2 with non-contiguous non-constant f16 B must NOT enter the
/// rescue block. This is the exact bug scenario from PR #275 review.
/// The test proves the `constant_inputs[1]` guard is effective.
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn f16_m_ge2_non_constant_non_contiguous_b_does_not_enter_rescue() {
    let (m, k, n) = (4, 32, 16);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32) * 0.01 - 0.5).collect();
    let b_data_transposed: Vec<f32> = (0..n * k).map(|i| ((i % 89) as f32) * 0.01 - 0.5).collect();

    let a = Owned::f16(&[m, k], &a_data);
    let b_physical = Owned::f16(&[n, k], &b_data_transposed);
    let b = b_physical.with_view(&[k, n], &[1, k as i64]);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    // Non-constant — must NOT enter rescue block
    kernel.set_constant_inputs(&[false, false]);

    let before = NONCONTIG_RESCUE_TEST_HITS.get();
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let after = NONCONTIG_RESCUE_TEST_HITS.get();

    assert_eq!(
        before, after,
        "Non-constant non-contiguous B incorrectly entered rescue block — \
             this would produce all-zero output (the exact PR #275 bug)"
    );
    // Must produce correct (non-zero) output via the generic path
    let result = out.to_f32();
    assert!(
        result.iter().any(|&v| v != 0.0),
        "Non-constant non-contiguous B produced all-zero output"
    );
}

/// Guard: M≥2 with constant non-contiguous f16 B (non-column-major layout,
/// e.g. a permuted 3D weight) enters the rescue block and uses the
/// contiguous-copy fallback.
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn f16_constant_non_contiguous_non_colmaj_b_enters_rescue() {
    let (m, k, n) = (4, 16, 8);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32) * 0.01 - 0.5).collect();
    // Non-column-major, non-contiguous: e.g. shape [K,N] with strides [2, 1]
    // (stride-0 = 2 ≠ N=8, so not row-major; stride-0 ≠ 1, so not col-major)
    // Physical buffer must be large enough: need (K-1)*2 + (N-1)*1 + 1 elements
    // Keep `* 1` for symmetry with `* 2` — mirrors stride formula (dim-1)*stride.
    #[allow(clippy::identity_op)]
    let phys_len = (k - 1) * 2 + (n - 1) * 1 + 1;
    let b_phys_data: Vec<f32> = (0..phys_len)
        .map(|i| ((i % 89) as f32) * 0.01 - 0.5)
        .collect();

    let a = Owned::f16(&[m, k], &a_data);
    // Build a physically larger buffer viewed with stride [2, 1] for shape [K, N]
    let b_physical = Owned::f16(&[phys_len], &b_phys_data);
    let b = b_physical.with_view(&[k, n], &[2, 1]);
    let mut out = Owned::zeros_f32(&[m, n]);

    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);

    let before = NONCONTIG_RESCUE_TEST_HITS.get();
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let after = NONCONTIG_RESCUE_TEST_HITS.get();

    assert!(
        after > before,
        "Constant non-contiguous non-column-major B did not enter rescue block"
    );

    // Verify correctness: B[p,j] is at physical offset p*2 + j*1
    let b_f16: Vec<half::f16> = b_phys_data
        .iter()
        .map(|&v| half::f16::from_f32(v))
        .collect();
    let a_f16: Vec<half::f16> = a_data.iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut ref_c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for p in 0..k {
                let b_idx = p * 2 + j;
                sum += a_f16[i * k + p].to_f64() * b_f16[b_idx].to_f64();
            }
            ref_c[i * n + j] = sum;
        }
    }
    let result = out.to_f32();
    assert!(
        result.iter().any(|&v| v != 0.0),
        "Constant non-contiguous non-column-major B produced all zeros"
    );
    let max_rel = result
        .iter()
        .zip(&ref_c)
        .filter(|(_, r)| r.abs() > 1e-6)
        .map(|(a, r)| (((*a as f64) - r) / r).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_rel < 0.02,
        "Non-column-major rescue: max relative error {max_rel:.6} exceeds 2%"
    );
}
