use super::*;

#[test]
fn provider_cache_retention_survives_opposite_load_orders_and_interleaved_runs() {
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::NodeId;
    let (m, k, n) = (4usize, 40usize, 24usize);
    let a = Owned::f32(
        &[m, k],
        &(0..m * k)
            .map(|i| (i as f32 * 0.011).cos())
            .collect::<Vec<_>>(),
    );
    let b = Owned::f16(
        &[k, n],
        &(0..k * n)
            .map(|i| (i as f32 * 0.019).sin())
            .collect::<Vec<_>>(),
    );
    let node = Node::new(NodeId(0), "MatMul", vec![], vec![]);
    for first_admitted in [true, false] {
        let make = |admitted| {
            crate::CpuExecutionProvider::with_resources(
                crate::CpuMemoryResources::default()
                    .with_cache_retention(crate::CpuCacheRetention::new(admitted)),
            )
            .unwrap()
        };
        let first = make(first_admitted);
        let second = make(!first_admitted);
        let compile = |provider: &crate::CpuExecutionProvider| {
            let mut kernel = provider
                .get_kernel(&node, &[vec![m, k], vec![k, n]], 29)
                .unwrap();
            kernel.set_constant_inputs(&[false, true]);
            kernel
        };
        let first_kernel = compile(&first);
        let second_kernel = compile(&second);
        let mut reference = None;
        for (kernel, admitted) in [
            (&first_kernel, first_admitted),
            (&second_kernel, !first_admitted),
            (&first_kernel, first_admitted),
            (&second_kernel, !first_admitted),
        ] {
            let mut out = Owned::zeros_f32(&[m, n]);
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            let concrete = kernel
                .as_ref()
                .as_any()
                .downcast_ref::<MatMulKernel>()
                .unwrap();
            assert_eq!(
                concrete.prepack.dense_live_bytes(),
                if admitted { (k * n * 4) as u64 } else { 0 }
            );
            let values = out.to_f32();
            if let Some(expected) = &reference {
                assert_eq!(&values, expected);
            } else {
                reference = Some(values);
            }
        }
    }
}

#[test]
fn matmul_zero_batch_returns_empty_without_panicking() {
    // Regression: a zero-sized batch dim (broadcast to a 0-length result)
    // used to run the compute loop once and index empty operand slices,
    // panicking. It must return an empty buffer instead (numpy/ONNX
    // reference semantics).
    let a = Owned::f32(&[0, 1, 1], &[]);
    let b = Owned::f32(&[0, 1, 1], &[]);
    let out = matmul_dense_fixture(&a.view(), &b.view()).unwrap();
    assert!(out.is_empty());
}

#[test]
fn float_matmul_handles_zero_sized_dimensions_for_every_float_type() {
    for dtype in [
        DataType::Float32,
        DataType::Float64,
        DataType::Float16,
        DataType::BFloat16,
    ] {
        for (a_shape, b_shape, y_shape) in [
            // K = 0: every output element is an empty sum and must be +0.
            (vec![2, 3, 0], vec![0, 4], vec![2, 3, 4]),
            (vec![0], vec![0], vec![]),
            (vec![0], vec![0, 5], vec![5]),
            (vec![0, 3], vec![3, 4], vec![0, 4]),
            (vec![2, 3], vec![3, 0], vec![2, 0]),
            (vec![0, 2, 3], vec![3, 4], vec![0, 2, 4]),
        ] {
            let operand = |shape: &[usize]| {
                let mut owned = Owned::zeros(dtype, shape);
                owned.bytes.iter_mut().for_each(|byte| *byte = 0x3c);
                owned
            };
            let (a, b) = (operand(&a_shape), operand(&b_shape));
            let mut out = Owned::zeros(dtype, &y_shape);
            // All-ones bytes are NaN in every float type: unwritten fails.
            out.bytes.iter_mut().for_each(|byte| *byte = 0xff);
            MatMulKernel::default()
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap_or_else(|e| panic!("{dtype:?} {a_shape:?}x{b_shape:?}: {e}"));
            assert!(
                out.bytes.iter().all(|&byte| byte == 0),
                "{dtype:?} {a_shape:?} x {b_shape:?}: {:?}",
                out.bytes
            );
        }
    }
}

#[test]
fn matmul_2x3_times_3x2() {
    // A = [[1,2,3],[4,5,6]], B = [[7,8],[9,10],[11,12]]
    // C = [[58,64],[139,154]]
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), vec![58., 64., 139., 154.]);
}

#[cfg(feature = "tracing")]
#[test]
fn matmul_populates_active_trace_span_metrics() {
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    {
        let _span = trace.span("MatMul", "compute");
        MatMulKernel::default()
            .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
    }

    let events = events.events();
    let args = events[0].args.as_ref().expect("MatMul trace args");
    assert_eq!(args["bytes"], 64);
    assert_eq!(args["flops"], 24);
}

/// The exact CI failure of #845: two independent kernels, one recycled
/// buffer address, incompatible shapes. Kernel A caches the transpose of a
/// `[k1, n1]` weight; kernel B — a *fresh* prepack, so its own memo is
/// empty — then asks for `[k2, n2]` at the same address and must never be
/// handed A's transpose.
///
/// Grow (`n2 * k2` larger than the stale entry) is the release-mode
/// out-of-bounds read; shrink is the silently-wrong-logits variant. Both
/// orderings are covered.
#[test]
fn transposed_b_at_a_reused_address_never_serves_another_tensors_transpose() {
    // One live allocation stands in for the recycled address: the two
    // logical tensors below share a base pointer by construction, so the
    // collision is deterministic instead of allocator-dependent.
    let mut storage = vec![0.0f32; 96 * 64];
    for (i, v) in storage.iter_mut().enumerate() {
        *v = i as f32 * 0.5;
    }

    for &((k1, n1), (k2, n2)) in &[
        ((4usize, 6usize), (96usize, 64usize)), // grow: stale entry too short
        ((96, 64), (4, 6)),                     // shrink: stale entry too long
        ((4, 6), (6, 4)),                       // same extent, different geometry
    ] {
        let first = constant_b_prepack();
        let bt1 = cached_f32(&first, &storage[..k1 * n1], k1, n1)
            .expect("constant B of matching length must be transposed");
        assert_eq!(bt1.as_slice().len(), n1 * k1);
        assert_eq!(
            bt1.as_slice(),
            reference_transpose(&storage[..k1 * n1], k1, n1)
        );

        let second = constant_b_prepack();
        let bt2 = cached_f32(&second, &storage[..k2 * n2], k2, n2)
            .expect("a second kernel at the same address must still be served");
        assert_eq!(
            bt2.as_slice().len(),
            n2 * k2,
            "[{k1},{n1}] then [{k2},{n2}] at one address: served a {}-element \
                 transpose where {} are indexed — release builds read past the end",
            bt2.as_slice().len(),
            n2 * k2
        );
        assert_eq!(
            bt2.as_slice(),
            reference_transpose(&storage[..k2 * n2], k2, n2),
            "[{k1},{n1}] then [{k2},{n2}] at one address: served another tensor's data"
        );
    }
}

/// Shape kernels that explicitly adopt one node owner share one allocation.
#[test]
fn transposed_b_is_shared_across_kernels_for_the_same_weight() {
    let mut storage = vec![0.0f32; 8 * 12];
    for (i, v) in storage.iter_mut().enumerate() {
        *v = i as f32 * 0.25;
    }
    let first = constant_b_prepack();
    let mut second = constant_b_prepack();
    second
        .adopt_shareable_constant_state(first.shareable_constant_state().unwrap())
        .unwrap();
    let a = cached_f32(&first, &storage, 8, 12).expect("first");
    let b = cached_f32(&second, &storage, 8, 12).expect("second");
    assert_eq!(
        a.as_slice().as_ptr(),
        b.as_slice().as_ptr(),
        "a second kernel on the same weight must reuse the cached transpose, \
             not recompute it"
    );
}

/// Geometry that disagrees with the operand fails closed instead of
/// transposing (or serving) out of bounds.
#[test]
fn transposed_b_rejects_geometry_that_does_not_match_the_operand() {
    let prepack = constant_b_prepack();
    let b = vec![1.0f32; 12];
    assert!(cached_f32(&prepack, &b, 3, 5).is_none(), "too long");
    assert!(cached_f32(&prepack, &b, 2, 5).is_none(), "too short");
    assert!(
        cached_f32(&prepack, &b, usize::MAX, 3).is_none(),
        "k * n overflow must fail closed"
    );
    assert!(
        cached_f32(&prepack, &b, 3, 4).is_some(),
        "matching geometry"
    );

    // Non-constant B is never transposed.
    let activation = MatMulPrepack::default();
    assert!(cached_f32(&activation, &b, 3, 4).is_none());
}

/// A prepack whose memo was filled for one geometry never serves it for
/// another, whatever the reason the geometry changed.
#[test]
fn transposed_b_memo_is_validated_against_the_current_call() {
    let mut storage = vec![0.0f32; 24];
    for (i, v) in storage.iter_mut().enumerate() {
        *v = i as f32;
    }
    let prepack = constant_b_prepack();
    let first = cached_f32(&prepack, &storage[..12], 3, 4).expect("first");
    assert_eq!(first.as_slice().len(), 12);

    // Same prepack, same base address, different shape: the memo must not
    // be served. Falling back to `None` (the untransposed kernel) is
    // correct; serving a wrong-length slice is not.
    match cached_f32(&prepack, &storage, 4, 6) {
        None => {}
        Some(bt) => {
            assert_eq!(
                bt.as_slice().len(),
                24,
                "memo served a wrong-length transpose"
            );
            assert_eq!(bt.as_slice(), reference_transpose(&storage, 4, 6));
        }
    }

    // The original geometry keeps hitting the memo.
    let again = cached_f32(&prepack, &storage[..12], 3, 4).expect("again");
    assert_eq!(again.as_slice().as_ptr(), first.as_slice().as_ptr());
}

/// Zero-element weights are handled without panicking and without growing
/// the cache.
#[test]
fn transposed_b_handles_zero_sized_weights() {
    let prepack = constant_b_prepack();
    for (k, n) in [(0, 0), (0, 8), (8, 0)] {
        assert!(cached_f32(&prepack, &[], k, n).is_none());
        assert_eq!(prepack.f32_transpose_stats(), (0, 0));
    }
}

/// The f16 memo enforces the same identity, and rejects a `k`/`n` pair that
/// does not match the view — which would otherwise build a slice longer
/// than the weight and read out of bounds.
#[test]
fn transposed_b_half_validates_the_view_geometry() {
    let bits: Vec<u16> = (0..24u16).map(|i| 0x3C00 + i).collect();
    let owned = Owned::f16_bits(&[4, 6], &bits);
    let prepack = constant_b_prepack();

    assert!(
        prepack
            .transposed_b_half(&owned.view(), 4, 7, HalfFormat::F16)
            .unwrap()
            .is_none(),
        "k * n larger than the view must fail closed"
    );
    assert!(
        prepack
            .transposed_b_half(&owned.view(), 2, 6, HalfFormat::F16)
            .unwrap()
            .is_none(),
        "k * n smaller than the view must fail closed"
    );

    let bt_owner = prepack
        .transposed_b_half(&owned.view(), 4, 6, HalfFormat::F16)
        .unwrap()
        .expect("matching geometry");
    let bt = bt_owner.as_slice();
    assert_eq!(bt.len(), 24);
    for j in 0..6 {
        for i in 0..4 {
            assert_eq!(bt[j * 4 + i], bits[i * 6 + j], "B_T[{j},{i}]");
        }
    }

    // Same buffer address, different shape: never a wrong-length slice.
    let reshaped = owned.with_view(&[3, 8], &[8, 1]);
    match prepack
        .transposed_b_half(&reshaped.view(), 3, 8, HalfFormat::F16)
        .unwrap()
    {
        None => {}
        Some(other) => assert_eq!(other.as_slice().len(), 24),
    }
}

/// f16 and f32 weights that happen to share an address stay in separate
/// caches, so no cross-dtype collision is possible.
#[test]
fn f16_and_f32_transposes_do_not_collide() {
    let f32_data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let bits: Vec<u16> = (0..6u16).map(|i| 0x3C00 + i).collect();
    let owned = Owned::f16_bits(&[2, 3], &bits);
    let prepack = constant_b_prepack();

    let f32_bt = cached_f32(&prepack, &f32_data, 2, 3).expect("f32");
    assert_eq!(f32_bt.as_slice(), reference_transpose(&f32_data, 2, 3));

    let f16_prepack = constant_b_prepack();
    let f16_bt = f16_prepack
        .transposed_b_half(&owned.view(), 2, 3, HalfFormat::F16)
        .unwrap()
        .expect("f16");
    assert_eq!(
        f16_bt.as_slice(),
        [bits[0], bits[3], bits[1], bits[4], bits[2], bits[5]]
    );
}

#[test]
fn matmul_with_transposed_b_view() {
    // B stored as [2,3] row-major, exposed transposed as [3,2] strides [1,3].
    // A[2,3] @ Bt[3,2] where Bt = B.T.
    // B = [[7,9,11],[8,10,12]] stored; Bt = [[7,8],[9,10],[11,12]].
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[2, 3], &[7., 9., 11., 8., 10., 12.]).with_view(&[3, 2], &[1, 3]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    // Same as the contiguous case above.
    assert_eq!(out.to_f32(), vec![58., 64., 139., 154.]);
}

#[test]
fn matmul_batched() {
    // Two independent [2,2] matmuls.
    let a = Owned::f32(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let b = Owned::f32(&[2, 2, 2], &[1., 0., 0., 1., 2., 0., 0., 2.]);
    let mut out = Owned::zeros_f32(&[2, 2, 2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    // batch0: A@I = A; batch1: [[5,6],[7,8]]*2 = [[10,12],[14,16]]
    assert_eq!(out.to_f32(), vec![1., 2., 3., 4., 10., 12., 14., 16.]);
}

#[test]
fn matmul_broadcast_batch() {
    // A [2,2,2] @ B [2,2] (broadcast B over batch)
    let a = Owned::f32(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let b = Owned::f32(&[2, 2], &[1., 0., 0., 1.]); // identity
    let mut out = Owned::zeros_f32(&[2, 2, 2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), vec![1., 2., 3., 4., 5., 6., 7., 8.]);
}

#[test]
fn matmul_vector_times_matrix() {
    // a [3] @ B [3,2] -> [2]
    let a = Owned::f32(&[3], &[1., 2., 3.]);
    let b = Owned::f32(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
    let mut out = Owned::zeros_f32(&[2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    // [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
    assert_eq!(out.to_f32(), vec![58., 64.]);
}

#[test]
fn matmul_f16_accumulates_in_f32() {
    // A[2,3] @ B[3,2] in f16; compute widens to f32, result rounds to f16.
    let a = Owned::f16(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f16(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
    let mut out = Owned::zeros(nxrt_ir::DataType::Float16, &[2, 2]);
    MatMulKernel::default()
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f16_as_f32(), vec![58., 64., 139., 154.]);
}

#[test]
fn matmul_half_dispatch_matches_widened_reference_across_irregular_shapes() {
    use nxrt_ir::DataType;

    const SHAPES: &[(usize, usize, usize)] = &[
        (1, 127, 65),
        (3, 5, 7),
        (17, 130, 11),
        (5, 257, 2),
        (2, 0, 3),
        // Exactly on each widening threshold, and one step below each.
        (16, 16, 16),
        (15, 16, 16),
        (16, 15, 17),
    ];
    let mut state = 0x51A7_CAFE_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.5
    };

    for dtype in [DataType::Float16, DataType::BFloat16] {
        for &(m, k, n) in SHAPES {
            let a_source: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let b_source: Vec<f32> = (0..k * n).map(|_| next()).collect();
            let round = |value: f32| match dtype {
                DataType::Float16 => half::f16::from_f32(value).to_f32(),
                DataType::BFloat16 => half::bf16::from_f32(value).to_f32(),
                _ => unreachable!(),
            };
            let a_wide: Vec<f32> = a_source.iter().copied().map(round).collect();
            let b_wide: Vec<f32> = b_source.iter().copied().map(round).collect();
            let a = match dtype {
                DataType::Float16 => Owned::f16(&[m, k], &a_source),
                DataType::BFloat16 => Owned::bf16(&[m, k], &a_source),
                _ => unreachable!(),
            };
            let b = match dtype {
                DataType::Float16 => Owned::f16(&[k, n], &b_source),
                DataType::BFloat16 => Owned::bf16(&[k, n], &b_source),
                _ => unreachable!(),
            };
            let geometry = matmul_geometry(&a.view(), &b.view()).unwrap();
            // f16 above the widening crossover deliberately declines here
            // and is served by the tuned SGEMM instead; the value checks
            // below are route-independent and cover both.
            let took_half = try_matmul_half_fixture(
                &a.view(),
                &b.view(),
                &geometry,
                CpuBackend::from_env().unwrap(),
            )
            .unwrap()
            .is_some();

            let expect_widen = false;
            assert_eq!(
                took_half, !expect_widen,
                "{dtype:?} {m}x{k}x{n}: unexpected route (half={took_half})"
            );

            let mut expected = vec![0.0f32; m * n];
            for row in 0..m {
                for column in 0..n {
                    for depth in 0..k {
                        expected[row * n + column] +=
                            a_wide[row * k + depth] * b_wide[depth * n + column];
                    }
                    expected[row * n + column] = round(expected[row * n + column]);
                }
            }

            let mut first = Owned::zeros(dtype, &[m, n]);
            let mut second = Owned::zeros(dtype, &[m, n]);
            MatMulKernel::default()
                .execute_prepared(&[a.view(), b.view()], &mut [first.view_mut()])
                .unwrap();
            MatMulKernel::default()
                .execute_prepared(&[a.view(), b.view()], &mut [second.view_mut()])
                .unwrap();
            let first = match dtype {
                DataType::Float16 => first.to_f16_as_f32(),
                DataType::BFloat16 => first.to_bf16_as_f32(),
                _ => unreachable!(),
            };
            let second = match dtype {
                DataType::Float16 => second.to_f16_as_f32(),
                DataType::BFloat16 => second.to_bf16_as_f32(),
                _ => unreachable!(),
            };
            assert_eq!(first, second, "{dtype:?} {m}x{k}x{n} was not deterministic");

            let tolerance = match dtype {
                DataType::Float16 => 2e-3,
                DataType::BFloat16 => 3e-2,
                _ => unreachable!(),
            };
            let max_error = first
                .iter()
                .zip(expected)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_error <= tolerance,
                "{dtype:?} {m}x{k}x{n}: max error {max_error} exceeds {tolerance}"
            );
        }
    }
}
