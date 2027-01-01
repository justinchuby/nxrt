use super::*;

/// `f16` decode at the *retired* weight gate keeps the GEMV, and its
/// numbers are checked directly rather than by proxy.
///
/// 1024x1024 is the smallest weight the prefill GEBP accepts, and this
/// assertion has now been inverted twice: first to the GEBP on a 32-thread
/// interleaved measurement, then back to the GEMV when the same production
/// harness was run at 8 threads and across `k`. The second
/// inversion is the durable one -- it has a mechanism behind it rather
/// than a ratio: the GEBP's packing is repaid by reuse across rows of `A`,
/// and `m == 1` has one row.
#[test]
#[cfg(target_arch = "x86_64")]
fn f16_decode_at_the_retired_weight_gate_keeps_the_gemv() {
    if !crate::backend::require_simd_x86("f16_decode_at_the_retired_weight_gate_keeps_the_gemv") {
        return;
    }
    let (k, n) = (1024usize, 1024usize);
    assert!(
        k * n >= HALF_PREFILL_GEBP_MIN_WEIGHT,
        "the shape must be at or above the gate to be this test"
    );
    let a_data: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 19) as f32 - 9.0) / 16.0).collect();

    reset_half_prefill_gebp_calls();
    reset_half_decode_gemv_calls();
    let a = Owned::f16(&[1, k], &a_data);
    let b = Owned::f16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[1, n]);
    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(
        (half_decode_gemv_calls(), half_prefill_gebp_calls()),
        (1, 0),
        "f16 M=1 decode at the retired weight gate must keep the GEMV"
    );

    // The route moved, so the numbers are checked rather than assumed.
    // Multiples of 1/16 are exact in f16, so the only rounding either
    // route can introduce is its own accumulation order.
    let want = naive_matmul(&a_data, &b_data, 1, k, n);
    for (index, (g, w)) in out.to_f32().iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 2e-2 * (1.0 + w.abs()),
            "column {index}: {g} != {w}"
        );
    }
}

/// A weight freed at one address must not lend its transpose to the next
/// weight that lands there (#1726).
///
/// Original addresses can be reused after a node's lifetime. Fresh node
/// ownership must read the new values, including under the same geometry.
#[test]
#[cfg(target_arch = "x86_64")]
fn a_recycled_weight_address_must_not_serve_the_previous_weights_transpose() {
    if !crate::backend::require_simd_x86(
        "a_recycled_weight_address_must_not_serve_the_previous_weights_transpose",
    ) {
        return;
    }
    let (k, n) = (1024usize, 1024usize);
    let a_data: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
    // Distinct weights. The second is deliberately *not* on the 1/16 grid,
    // so a stale read is arithmetically unmistakable rather than a rounding
    // argument: every honest dot product here is a multiple of 1/256.
    let first_data: Vec<f32> = (0..k * n).map(|i| ((i % 19) as f32 - 9.0) / 16.0).collect();
    let second_data: Vec<f32> = (0..k * n)
        .map(|i| ((i % 23) as f32 - 11.0) / 32.0 + 0.001_953_125)
        .collect();
    let want_first = naive_matmul(&a_data, &first_data, 1, k, n);
    let want_second = naive_matmul(&a_data, &second_data, 1, k, n);

    let mut weight = Owned::f16(&[k, n], &first_data);
    let decode = |weight: &Owned| -> Vec<f32> {
        let a = Owned::f16(&[1, k], &a_data);
        let mut out = Owned::zeros_f32(&[1, n]);
        let mut kernel = MatMulKernel::default();
        kernel.set_constant_inputs(&[false, true]);
        kernel
            .execute_prepared(&[a.view(), weight.view()], &mut [out.view_mut()])
            .unwrap();
        out.to_f32()
    };

    for (index, (got, want)) in decode(&weight).iter().zip(&want_first).enumerate() {
        assert!(
            (got - want).abs() <= 2e-2 * (1.0 + want.abs()),
            "first weight column {index}: {got} != {want}"
        );
    }

    let address = weight.bytes.as_ptr();
    for (bytes, value) in weight.bytes.chunks_exact_mut(2).zip(&second_data) {
        bytes.copy_from_slice(&half::f16::from_f32(*value).to_le_bytes());
    }
    assert_eq!(weight.bytes.as_ptr(), address);

    for (index, (got, want)) in decode(&weight).iter().zip(&want_second).enumerate() {
        assert!(
            (got - want).abs() <= 2e-2 * (1.0 + want.abs()),
            "second weight column {index}: {got} != {want} -- a transpose cached for \
                     the previous weight at this address was served to this one"
        );
    }
}

/// A transient shape consumer cannot retire preparation retained by its
/// node owner or invalidate an independently executing reader.
#[test]
fn a_prewarmed_transpose_outlives_a_kernel_that_only_shared_it() {
    let owner = constant_b_prepack();
    let mut peer = constant_b_prepack();
    peer.adopt_shareable_constant_state(owner.shareable_constant_state().unwrap())
        .unwrap();
    let data: Vec<f32> = (0..48 * 64).map(|i| (i % 13) as f32 - 6.).collect();
    let first = cached_f32(&owner, &data, 48, 64).unwrap();
    let other = cached_f32(&peer, &data, 48, 64).unwrap();
    assert!(Arc::ptr_eq(&first, &other));
    drop(other);
    drop(peer);
    let warm = cached_f32(&owner, &data, 48, 64).unwrap();
    assert!(Arc::ptr_eq(&first, &warm));
    assert_eq!(owner.f32_transpose_stats(), (1, data.len() * 4));
}

#[test]
fn f16_decode_gemv_agrees_with_the_blocked_half_gemm() {
    let k = 137usize;
    let n = 5usize;
    // Multiples of 1/16 are exact in f16, so any mismatch is the kernel's
    // rather than the operands' rounding.
    let a_data: Vec<f32> = (0..k)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) / 16.0)
        .collect();
    let b_data: Vec<f32> = (0..k * n)
        .map(|i| ((i * 13 % 31) as f32 - 15.0) / 16.0)
        .collect();

    let expected = naive_matmul(&a_data, &b_data, 1, k, n);

    let a = Owned::f16(&[1, k], &a_data);
    let b = Owned::f16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[1, n]);
    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();

    for (actual, want) in out.to_f32().iter().zip(expected.iter()) {
        assert!(
            (actual - want).abs() <= 1e-3,
            "f16 decode GEMV disagreed: got {actual}, want {want}"
        );
    }
}

/// A non-constant f16 B must still be handled correctly. Unlike the
/// Accelerate GEMV, this kernel reads B in place rather than through a
/// weight cache, so an activation B is a *supported* input here, not a
/// fallthrough — and it must never be memoised as a weight.
#[test]
fn f16_decode_with_a_non_constant_weight_is_correct_and_uncached() {
    let k = 40usize;
    let n = 3usize;
    let a_data: Vec<f32> = (0..k).map(|i| ((i % 9) as f32 - 4.0) / 8.0).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32 - 3.0) / 8.0).collect();
    let expected = naive_matmul(&a_data, &b_data, 1, k, n);

    let a = Owned::f16(&[1, k], &a_data);
    let b = Owned::f16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[1, n]);
    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, false]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();

    assert!(
        kernel
            .prepack
            .weights
            .half_transposes
            .test_first()
            .is_none(),
        "an activation B must never be memoised as a weight transpose"
    );
    assert!(
        !kernel.prepack.dense_is_filled(1),
        "an activation B must never be memoised as a dense weight"
    );
    for (actual, want) in out.to_f32().iter().zip(expected.iter()) {
        assert!((actual - want).abs() <= 1e-3, "got {actual}, want {want}");
    }
}

/// A non-contiguous B must be declined by the dispatch guard: the kernel
/// reads `B` as a flat `k * n` slice, so a strided view would be read with
/// the wrong layout. Pinned as a negative test because the guard is the
/// only thing standing between a strided weight and a silently wrong
/// answer.
#[test]
fn f16_decode_declines_a_non_contiguous_weight_and_stays_correct() {
    let k = 6usize;
    let n = 4usize;
    // Build B as the transpose of a [n, k] buffer so the [k, n] view is
    // genuinely strided rather than merely offset.
    let mut bt_data = vec![0.0f32; n * k];
    let mut b_data = vec![0.0f32; k * n];
    for p in 0..k {
        for j in 0..n {
            let v = ((p * n + j) % 9) as f32 / 8.0 - 0.5;
            b_data[p * n + j] = v;
            bt_data[j * k + p] = v;
        }
    }
    let a_data: Vec<f32> = (0..k).map(|i| (i % 5) as f32 / 4.0 - 0.5).collect();
    let expected = naive_matmul(&a_data, &b_data, 1, k, n);

    let a = Owned::f16(&[1, k], &a_data);
    let bt = Owned::f16(&[n, k], &bt_data);
    let mut b_view = bt.view();
    let shape = [k, n];
    let strided = [1i64, k as i64];
    b_view.shape = &shape;
    b_view.strides = &strided;
    assert!(
        !b_view.is_contiguous(),
        "test must present a genuinely strided B"
    );

    let mut out = Owned::zeros_f32(&[1, n]);
    let mut kernel = MatMulKernel::default();
    kernel.set_constant_inputs(&[false, true]);
    kernel
        .execute_prepared(&[a.view(), b_view], &mut [out.view_mut()])
        .unwrap();

    for (actual, want) in out.to_f32().iter().zip(expected.iter()) {
        assert!(
            (actual - want).abs() <= 1e-3,
            "strided B gave {actual}, want {want}"
        );
    }
}

/// The GEMV must never *widen* the weight, and any transpose it does keep
/// must be one the memory plan predicted.
///
/// This test used to assert that no transpose was retained at all. That
/// policy was measured and reversed: the `[N, K]` kernel is 1.6x-2.9x
/// faster and 2.7x-9.3x more accurate than reading `[K, N]` in place, so
/// the `2 * K * N` copy now buys something. The property worth keeping is
/// the one the old assertion was really protecting -- that a resident,
/// weight-scaled buffer can never appear without the plan knowing -- so
/// that is what it checks now, against the predictor itself.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn f16_decode_gemv_keeps_only_a_budgeted_transpose() {
    let k = 64usize;
    let n = 8usize;
    let a_data: Vec<f32> = (0..k).map(|i| ((i % 5) as f32 - 2.0) / 4.0).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 11) as f32 - 5.0) / 8.0).collect();

    let a = Owned::f16(&[1, k], &a_data);
    let b = Owned::f16(&[k, n], &b_data);
    let mut out = Owned::zeros_f32(&[1, n]);
    let mut kernel = MatMulKernel::default();
    // B *is* a constant here: even so, no weight copy may be materialised.
    kernel.set_constant_inputs(&[false, true]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();

    let expected = naive_matmul(&a_data, &b_data, 1, k, n);
    for (actual, want) in out.to_f32().iter().zip(expected.iter()) {
        assert!((actual - want).abs() <= 1e-3, "got {actual}, want {want}");
    }
    if half_gemv::simd_available(HalfFormat::F16) {
        assert!(
            !kernel.prepack.dense_is_filled(1),
            "the GEMV must not widen B to f32"
        );
        let retained = kernel.prepack.weights.half_transposes.stats().1 as u64;
        let (node, graph) = half_matmul_node(HalfFormat::F16, k, n);
        let predicted = node_weight_transpose_cache_bytes(&node, &graph);
        assert!(
            predicted >= retained,
            "retained {retained} transpose bytes the plan did not predict ({predicted})"
        );
    }
}

#[test]
fn direct_f32_eligible_for_contiguous_cpu_output() {
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    assert!(output_is_direct_f32_eligible(
        &a.view(),
        &b.view(),
        &out.view_mut()
    ));
}

#[test]
fn direct_f32_origin_alignment_keeps_matmul_and_bias_writes_inside_canaries() {
    use crate::kernels::fused_matmul_bias::FusedMatMulBiasKernel;
    use nxrt_ep_api::{DeviceId, DevicePtrMut};
    let a = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
    let b = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
    let bias = Owned::f32(&[2], &[0.5, 1.5]);
    let shape = [2, 2];
    let strides = [2, 1];
    let sentinel = u128::from_ne_bytes([0xa5; 16]);
    for shift in 0..=4 {
        for byte_offset in [0, 4] {
            for fused in [None, Some(false), Some(true)] {
                let mut storage = [sentinel; 4];
                let base = storage.as_mut_ptr().cast::<u8>();
                // SAFETY: every shifted origin and four-result payload is
                // inside the initialized 64-byte exclusively owned buffer.
                let shifted = unsafe { base.add(shift) };
                let mut output = TensorMut::new(
                    DevicePtrMut(shifted.cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                )
                .with_byte_offset(byte_offset);
                assert_eq!(
                    output_is_direct_f32_eligible(&a.view(), &b.view(), &output),
                    shift % 4 == 0
                );
                for _ in 0..2 {
                    if let Some(relu) = fused {
                        let kernel: Box<dyn nxrt_ep_api::Kernel> = if relu {
                            Box::new(crate::kernels::fused_gemm::FusedGemmKernel::default())
                        } else {
                            Box::new(FusedMatMulBiasKernel::default())
                        };
                        kernel
                            .execute_prepared(
                                &[a.view(), b.view(), bias.view()],
                                std::slice::from_mut(&mut output),
                            )
                            .unwrap();
                    } else {
                        MatMulKernel::default()
                            .execute_with_backend(
                                &[a.view(), b.view()],
                                std::slice::from_mut(&mut output),
                                CpuBackend::Generic,
                            )
                            .unwrap();
                    }
                    let expected = if fused.is_some() {
                        [7.5, 11.5, 15.5, 23.5]
                    } else {
                        [7., 10., 15., 22.]
                    };
                    for (index, expected) in expected.into_iter().enumerate() {
                        // SAFETY: execution initialized all four result
                        // values; unaligned reads impose no typed alignment.
                        let actual = unsafe {
                            base.add(shift + byte_offset + index * 4)
                                .cast::<f32>()
                                .read_unaligned()
                        };
                        assert_eq!(actual, expected);
                    }
                    // SAFETY: byte reads cover the still-live complete buffer.
                    let bytes = unsafe { std::slice::from_raw_parts(base, 64) };
                    assert!(bytes[..shift + byte_offset].iter().all(|&b| b == 0xa5));
                    assert!(bytes[shift + byte_offset + 16..].iter().all(|&b| b == 0xa5));
                }
            }
        }
    }
}

#[test]
fn direct_f32_predicate_refuses_unrepresentable_origins_and_extents_without_reads() {
    use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
    let a = Owned::f32(&[2, 2], &[1.; 4]);
    let b = Owned::f32(&[2, 2], &[1.; 4]);
    let shape = [2, 2];
    let strides = [2, 1];
    let mut output = TensorMut::new(
        DevicePtrMut((usize::MAX - 3) as *mut std::ffi::c_void),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    )
    .with_byte_offset(4);
    assert!(!output_is_direct_f32_eligible(
        &a.view(),
        &b.view(),
        &output
    ));
    output.byte_offset = 0;
    assert!(!output_is_direct_f32_eligible(
        &a.view(),
        &b.view(),
        &output
    ));
    output.data = DevicePtrMut(4usize as *mut std::ffi::c_void);
    let huge = [usize::MAX, 2];
    output.shape = &huge;
    assert!(!output_is_direct_f32_eligible(
        &a.view(),
        &b.view(),
        &output
    ));
    let slice_too_large = [isize::MAX as usize / 4 + 1];
    let vector_stride = [1];
    output.shape = &slice_too_large;
    output.strides = &vector_stride;
    assert!(!output_is_direct_f32_eligible(
        &a.view(),
        &b.view(),
        &output
    ));
    output.shape = &shape;
    output.strides = &strides;
    let mut invalid_input = a.view();
    invalid_input.shape = &huge;
    invalid_input.data = DevicePtr(16usize as *const std::ffi::c_void);
    assert!(!output_is_direct_f32_eligible(
        &invalid_input,
        &b.view(),
        &output
    ));
}

#[test]
fn direct_f32_rejects_non_f32_output() {
    // f16 output must fall back to the narrowing writer.
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
    let mut out = Owned::zeros(nxrt_ir::DataType::Float16, &[2, 2]);
    assert!(!output_is_direct_f32_eligible(
        &a.view(),
        &b.view(),
        &out.view_mut()
    ));
}

#[test]
fn direct_f32_2d_nonsquare_matches_reference() {
    // A[2,3] @ B[3,4] contiguous f32: the direct path writes into `out`.
    let a_data = [1., 2., 3., 4., 5., 6.];
    let b_data = [1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
    let a = Owned::f32(&[2, 3], &a_data);
    let b = Owned::f32(&[3, 4], &b_data);
    let mut out = Owned::zeros_f32(&[2, 4]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), naive_matmul(&a_data, &b_data, 2, 3, 4));
}

#[test]
fn direct_f32_batched_and_broadcast_match_reference() {
    // Batched: two independent [2,2] matmuls into one contiguous output.
    let a = Owned::f32(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let b = Owned::f32(&[2, 2, 2], &[1., 0., 0., 1., 2., 0., 0., 2.]);
    let mut out = Owned::zeros_f32(&[2, 2, 2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), vec![1., 2., 3., 4., 10., 12., 14., 16.]);

    // Broadcast B over the batch dim.
    let a = Owned::f32(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let b = Owned::f32(&[2, 2], &[1., 0., 0., 1.]);
    let mut out = Owned::zeros_f32(&[2, 2, 2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), vec![1., 2., 3., 4., 5., 6., 7., 8.]);
}

#[test]
fn direct_f32_matrix_times_vector() {
    // A[2,3] @ b[3] -> [2] (b promoted to [3,1], result col squeezed).
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[3], &[7., 9., 11.]);
    let mut out = Owned::zeros_f32(&[2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    // [1*7+2*9+3*11, 4*7+5*9+6*11] = [58, 139]
    assert_eq!(out.to_f32(), vec![58., 139.]);
}

#[test]
fn direct_f32_vector_times_vector_scalar_result() {
    // a[3] @ b[3] -> scalar (shape []), a promoted [1,3], b promoted [3,1].
    let a = Owned::f32(&[3], &[1., 2., 3.]);
    let b = Owned::f32(&[3], &[4., 5., 6.]);
    let mut out = Owned::zeros_f32(&[]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    // 1*4 + 2*5 + 3*6 = 32
    assert_eq!(out.to_f32(), vec![32.]);
}

#[test]
fn direct_f32_zero_sized_result_writes_nothing() {
    // A zero batch dim yields an empty result; the direct path must return
    // before any GEMM write.
    let a = Owned::f32(&[0, 2, 3], &[]);
    let b = Owned::f32(&[0, 3, 2], &[]);
    let mut out = Owned::zeros_f32(&[0, 2, 2]);
    assert!(output_is_direct_f32_eligible(
        &a.view(),
        &b.view(),
        &out.view_mut()
    ));
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert!(out.to_f32().is_empty());
}

#[test]
fn strided_f32_output_takes_fallback_and_is_correct() {
    // A[2,2] @ B[2,2] into a NON-contiguous [2,2] output: row stride 3 over a
    // [2,3] backing buffer. It must NOT take the direct path; the strided
    // writer scatters into positions 0,1,3,4.
    let a = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
    let b = Owned::f32(&[2, 2], &[5., 6., 7., 8.]);
    let mut out = Owned::zeros_f32(&[2, 3]).with_view(&[2, 2], &[3, 1]);
    assert!(!out.view_mut().is_contiguous());
    assert!(!output_is_direct_f32_eligible(
        &a.view(),
        &b.view(),
        &out.view_mut()
    ));
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    // C = [[19,22],[43,50]] scattered: buf[0]=19, buf[1]=22, buf[3]=43, buf[4]=50.
    assert_eq!(out.to_f32(), vec![19., 22., 0., 43., 50., 0.]);
}

#[test]
fn mismatched_output_length_errors_before_write() {
    // A[2,3] @ B[3,2] -> [2,2] (4 elems), but the output view has 6 elems.
    // The direct path must error on the length check before any GEMM write.
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
    let mut out = Owned::zeros_f32(&[2, 3]);
    let err = MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap_err();
    assert!(format!("{err}").contains("does not match result length"));
    // Nothing was written.
    assert_eq!(out.to_f32(), vec![0.; 6]);
}

#[test]
fn output_overlaps_input_helper_detects_ranges() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DataType, DeviceId, DeviceType};

    let buf = [0.0f32; 8];
    let shape = [2usize, 2];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let base = buf.as_ptr() as usize;
    let bytes = 4 * 4; // 4 f32

    // Input covering buf[0..4].
    let input = TensorView::new(
        DevicePtr(buf.as_ptr() as *const std::ffi::c_void),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );

    // Overlapping output starting inside the input range.
    assert!(output_overlaps_input(
        base + 8,
        base + 8 + bytes,
        &input,
        DeviceId::cpu()
    ));
    // Disjoint output entirely past the input range.
    assert!(!output_overlaps_input(
        base + bytes,
        base + 2 * bytes,
        &input,
        DeviceId::cpu()
    ));
    // Absent input never overlaps.
    assert!(!output_overlaps_input(
        base,
        base + bytes,
        &TensorView::absent(DataType::Float32),
        DeviceId::cpu()
    ));
    // Different device is treated as non-overlapping (distinct address space).
    assert!(!output_overlaps_input(
        base,
        base + bytes,
        &input,
        DeviceId::new(DeviceType::Cuda, 0)
    ));
    let _ = DevicePtrMut(std::ptr::null_mut());
}
