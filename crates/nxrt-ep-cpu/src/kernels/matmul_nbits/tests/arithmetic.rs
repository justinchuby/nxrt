use super::*;

/// The bug this lock exists for, reproduced without needing the hardware
/// that exposed it.
///
/// `matmulnbits_arm64_kai_qsi8_asymmetric_qwen_shape_is_reachable` reads a
/// process-global counter before and after its own call and concludes from
/// the delta which route its kernel took. Several *other* tests call
/// `kai_sdot_matmul_m1` directly, so on a parallel test runner the delta
/// could include a dispatch the observing test never made -- which is
/// exactly how it reported that an `accuracy_level = 0` kernel had reached
/// the activation-quantizing KAI route it is gated out of.
///
/// Observers that hold the lock must see only their own dispatches. This
/// fails without the lock and is deterministic with it: every thread
/// asserts an exact delta, so any interleaving at all is caught.
#[test]
fn dispatch_probe_lock_hides_other_threads_dispatches() {
    const OBSERVERS: usize = 8;
    const DISPATCHES: usize = 32;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..OBSERVERS)
            .map(|_| {
                scope.spawn(|| {
                    let _probe = lock_dispatch_probe();
                    let before = KAI_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed);
                    for _ in 0..DISPATCHES {
                        KAI_SDOT_M1_TEST_CALLS.fetch_add(1, Ordering::Relaxed);
                        std::thread::yield_now();
                    }
                    let observed = KAI_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed) - before;
                    assert_eq!(
                        observed, DISPATCHES,
                        "an observer saw {observed} dispatches but \
                             made {DISPATCHES}: another thread's route was attributed to it"
                    );
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("probe observer must not panic");
        }
    });
}

#[test]
fn dense_nbits_grants_compete_with_host_kv_and_live_arcs_outlast_the_kernel() {
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let _probe = lock_dispatch_probe();
    let (k, n, block) = (67, 5, 16);
    let bytes = k * n * 4;
    let weights: Vec<f32> = (0..k * n).map(|i| (i % 17) as f32 / 9.0 - 1.0).collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block, false);
    let b = Owned::u8(&[n, k.div_ceil(block), block / 2], &packed);
    let scales = Owned::f32(&[n, k.div_ceil(block)], &scales);
    let groups = Owned::i32(
        &[k],
        &(0..k).map(|i| (i / block) as i32).collect::<Vec<_>>(),
    );
    let a = Owned::f32(
        &[1, k],
        &(0..k).map(|i| (i % 7) as f32 / 7.0).collect::<Vec<_>>(),
    );
    let (governor, resources) = governed_dense_resources(bytes, bytes);
    let provider = crate::CpuExecutionProvider::with_resources(resources).unwrap();
    let mut kernel = provider
        .get_kernel(&governed_dense_node(k, n, 4, block), &[], 1)
        .unwrap();
    kernel.set_constant_inputs(&[false, true, true, true, true]);
    assert_eq!(
        governor.used(Tier::Host),
        0,
        "an idle retention ceiling reserves nothing"
    );
    let kv = governor
        .reserve(
            Tier::Host,
            bytes as u64,
            MemoryRole::KvCache,
            HolderId::new(7),
        )
        .unwrap();
    let run = |kernel: &dyn Kernel| {
        let mut y = Owned::zeros_f32(&[1, n]);
        kernel
            .execute_prepared(
                &[
                    a.view(),
                    b.view(),
                    scales.view(),
                    TensorView::absent(DataType::Uint8),
                    groups.view(),
                ],
                &mut [y.view_mut()],
            )
            .unwrap();
        y
    };
    let row_output = run(kernel.as_ref());
    assert_eq!(governor.used(Tier::Host), bytes as u64);
    assert!(cached_dense_weight(kernel.as_any().downcast_ref().unwrap()).is_none());
    drop(kv);
    let dense_output = run(kernel.as_ref());
    assert_eq!(
        row_output.bytes, dense_output.bytes,
        "M=1 must keep the original serial dot order"
    );
    let live = cached_dense_weight(kernel.as_any().downcast_ref().unwrap()).unwrap();
    assert_eq!(governor.used(Tier::Host), bytes as u64);
    drop(kernel);
    assert_eq!(
        governor.used(Tier::Host),
        bytes as u64,
        "active payload owns its charge after kernel/cache drop"
    );
    drop(live);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn dense_nbits_refusal_matches_the_grouped_affine_oracle_for_all_bit_widths() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let _probe = lock_dispatch_probe();
    let (k, n, block) = (67usize, 5usize, 16usize);
    let blocks = k.div_ceil(block);
    let weights: Vec<f32> = (0..k * n)
        .map(|i| ((i * 13 % 43) as f32 - 19.0) / 17.0)
        .collect();
    let groups: Vec<i32> = (0..k).map(|i| ((i * 7 + 3) % blocks) as i32).collect();
    let g = Owned::i32(&[k], &groups);
    let mut max_error = 0.0f64;
    for bits in [2, 4, 8] {
        for affine in [false, true] {
            let (packed, scales, points) = match bits {
                2 => quantize_2bit(&weights, n, k, block, affine),
                4 => {
                    let (b, s, z, _) = quantize(&weights, n, k, block, affine);
                    (b, s, z)
                }
                _ => {
                    let (b, s, z, _) = quantize_8bit(&weights, n, k, block, affine);
                    (b, s, z)
                }
            };
            let b = Owned::u8(&[n, blocks, block * bits / 8], &packed);
            let scale = Owned::f32(&[n, blocks], &scales);
            let zp_width = (blocks * bits).div_ceil(8);
            let zp = points.as_ref().map(|v| Owned::u8(&[n, zp_width], v));
            for m in [1, 3] {
                let input: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 11 % 31) as f32 - 13.0) / 19.0)
                    .collect();
                let a = Owned::f32(&[m, k], &input);
                let mut oracle = vec![0.0f64; m * n];
                for row in 0..m {
                    for col in 0..n {
                        for depth in 0..k {
                            let bit = (depth % block) * bits;
                            let q = (packed
                                [(col * blocks + depth / block) * (block * bits / 8) + bit / 8]
                                >> (bit % 8))
                                & ((1u16 << bits) - 1) as u8;
                            let group = groups[depth] as usize;
                            let zbit = group * bits;
                            let z = points.as_ref().map_or(1u8 << (bits - 1), |v| {
                                (v[col * zp_width + zbit / 8] >> (zbit % 8))
                                    & ((1u16 << bits) - 1) as u8
                            });
                            // Weight arithmetic is f32, accumulation oracle is f64.
                            let weight = (q as f32 - z as f32) * scales[col * blocks + group];
                            oracle[row * n + col] += input[row * k + depth] as f64 * weight as f64;
                        }
                    }
                }
                let mut reference = None;
                for (capacity, retention) in
                    [(k * n * 4, k * n * 4), (0, k * n * 4), (k * n * 4, 0)]
                {
                    let (governor, resources) = governed_dense_resources(capacity, retention);
                    let mut kernel = MatMulNBitsFactory::new(
                        resources,
                        crate::backend::CpuBackend::from_env().unwrap(),
                    )
                    .create(&governed_dense_node(k, n, bits, block), &[])
                    .unwrap();
                    kernel.set_constant_inputs(&[false, true, true, true, true]);
                    let mut y = Owned::zeros_f32(&[m, n]);
                    kernel
                        .execute_prepared(
                            &[
                                a.view(),
                                b.view(),
                                scale.view(),
                                zp.as_ref().map_or_else(
                                    || TensorView::absent(DataType::Uint8),
                                    Owned::view,
                                ),
                                g.view(),
                            ],
                            &mut [y.view_mut()],
                        )
                        .unwrap();
                    let result = y.to_f32();
                    for (&got, &expected) in result.iter().zip(&oracle) {
                        let error = (got as f64 - expected).abs();
                        max_error = max_error.max(error);
                        assert!(
                            error <= 2e-5 * (1.0 + expected.abs()),
                            "bits={bits} affine={affine} m={m} capacity={capacity}: {got} vs {expected}"
                        );
                    }
                    let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
                    assert_eq!(
                        governor.used(Tier::Host),
                        concrete.dense_weights.stats().1 as u64
                    );
                    if capacity == 0 {
                        assert_eq!(concrete.dense_weights.stats(), (0, 0));
                        assert_eq!(
                            concrete.dense_weights.activity().1,
                            0,
                            "a refused Host grant must never invoke the full f32 builder"
                        );
                    }
                    if retention == 0 {
                        assert_eq!(concrete.dense_weights.stats(), (0, 0));
                        assert_eq!(
                            governor.used(Tier::Host),
                            0,
                            "a temporary full payload returns its grant at operation completion"
                        );
                    }
                    if m == 1 {
                        if let Some(reference) = &reference {
                            assert_eq!(&y.bytes, reference);
                        } else {
                            reference = Some(y.bytes);
                        }
                    }
                    drop(kernel);
                    assert_eq!(governor.used(Tier::Host), 0);
                }
            }
        }
    }
    eprintln!("NBits dense/row grouped affine maximum absolute f64-oracle error: {max_error}");
}

#[test]
fn folded_bias_observes_the_narrow_projection_store() {
    let _probe = lock_dispatch_probe();
    let b = Owned::u8(&[1, 1, 16], &[0x99; 16]);
    for (dtype, tiny) in [
        (DataType::Float16, 0.00048828125),
        (DataType::BFloat16, 0.00390625),
    ] {
        let make = |shape: &[usize], values: &[f32]| {
            if dtype == DataType::Float16 {
                Owned::f16(shape, values)
            } else {
                Owned::bf16(shape, values)
            }
        };
        let mut data = [0.; 32];
        data[0] = 1.;
        data[1] = tiny;
        let a = make(&[1, 32], &data);
        let scales = make(&[1, 1], &[1.]);
        let bias = make(&[1], &[-1.]);
        for folded in [false, true] {
            let (_, resources) = governed_dense_resources(128, 128);
            let mut n = governed_dense_node(32, 1, 4, 32);
            if folded {
                n.set_domain(crate::optimizer::CPU_DOMAIN);
                n.op_type = crate::optimizer::POST_BIAS.into();
                n.set_inputs(vec![
                    Some(nxrt_ir::ValueId(0)),
                    Some(nxrt_ir::ValueId(1)),
                    Some(nxrt_ir::ValueId(2)),
                    None,
                    None,
                    Some(nxrt_ir::ValueId(3)),
                ]);
                n.set_outputs(vec![Some(nxrt_ir::ValueId(4))]);
            }
            let kernel =
                MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
                    .create(&n, &[])
                    .unwrap();
            let mut y = make(&[1, 1], &[7.]);
            kernel
                .execute_prepared(
                    &[
                        a.view(),
                        b.view(),
                        scales.view(),
                        TensorView::absent(DataType::Uint8),
                        TensorView::absent(DataType::Int32),
                        bias.view(),
                    ],
                    &mut [y.view_mut()],
                )
                .unwrap();
            assert_eq!(
                y.bytes,
                make(&[1, 1], &[if folded { 0. } else { tiny }]).bytes
            );
        }
    }
}

#[test]
fn dense_nbits_refusal_preserves_lower_precision_and_bias() {
    let _probe = lock_dispatch_probe();
    let (k, n, block) = (33usize, 3usize, 16usize);
    let blocks = k.div_ceil(block);
    let b = Owned::u8(&[n, blocks, block / 2], &vec![0x3c; n * blocks * block / 2]);
    let groups = Owned::i32(
        &[k],
        &(0..k)
            .map(|i| ((i + 2) % blocks) as i32)
            .collect::<Vec<_>>(),
    );
    let make = |dtype, shape: &[usize], values: &[f32]| match dtype {
        DataType::Float16 => Owned::f16(shape, values),
        DataType::BFloat16 => Owned::bf16(shape, values),
        _ => Owned::f32(shape, values),
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let scales = make(dtype, &[n, blocks], &vec![0.0625; n * blocks]);
        let bias = make(dtype, &[n], &[0.125, -0.25, 0.375]);
        for m in [1, 3] {
            let a = make(
                dtype,
                &[m, k],
                &(0..m * k)
                    .map(|i| (i % 7) as f32 / 4.0 - 0.75)
                    .collect::<Vec<_>>(),
            );
            let mut reference = None;
            for capacity in [k * n * 4, 0] {
                let (_, resources) = governed_dense_resources(capacity, k * n * 4);
                let mut kernel = MatMulNBitsFactory::new(
                    resources,
                    crate::backend::CpuBackend::from_env().unwrap(),
                )
                .create(&governed_dense_node(k, n, 4, block), &[])
                .unwrap();
                kernel.set_constant_inputs(&[false, true, true, true, true]);
                let mut y = make(dtype, &[m, n], &vec![0.0; m * n]);
                kernel
                    .execute_prepared(
                        &[
                            a.view(),
                            b.view(),
                            scales.view(),
                            TensorView::absent(DataType::Uint8),
                            groups.view(),
                            bias.view(),
                        ],
                        &mut [y.view_mut()],
                    )
                    .unwrap();
                if let Some(reference) = &reference {
                    assert_eq!(&y.bytes, reference, "dtype={dtype:?}, m={m}");
                } else {
                    reference = Some(y.bytes);
                }
            }
        }
    }
}

#[test]
fn dense_nbits_invalid_groups_refund_full_grants_and_remain_actionable_when_refused() {
    let _probe = lock_dispatch_probe();
    let (k, n, block) = (33usize, 3usize, 16usize);
    let blocks = k.div_ceil(block);
    let b = Owned::u8(&[n, blocks, block / 2], &vec![0x78; n * blocks * block / 2]);
    let scale = Owned::f32(&[n, blocks], &vec![0.0625; n * blocks]);
    let a = Owned::f32(&[1, k], &vec![0.25; k]);
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    for capacity in [k * n * 4, 0] {
        let (governor, resources) = governed_dense_resources(capacity, k * n * 4);
        let mut kernel =
            MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
                .create(&governed_dense_node(k, n, 4, block), &[])
                .unwrap();
        kernel.set_constant_inputs(&[false, true, true, true, true]);
        for invalid in [-1, blocks as i32] {
            let mut indices = vec![0; k];
            indices[7] = invalid;
            let groups = Owned::i32(&[k], &indices);
            let mut y = Owned::zeros_f32(&[1, n]);
            let failure = kernel
                .execute_prepared(
                    &[
                        a.view(),
                        b.view(),
                        scale.view(),
                        TensorView::absent(DataType::Uint8),
                        groups.view(),
                    ],
                    &mut [y.view_mut()],
                )
                .unwrap_err();
            assert!(
                failure
                    .to_string()
                    .contains(&format!("g_idx[7]={invalid} is outside 0..{blocks}")),
                "{failure}"
            );
            assert_eq!(governor.used(Tier::Host), 0);
            let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
            assert_eq!(concrete.dense_weights.stats(), (0, 0));
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn dense_nbits_refusal_keeps_fused_gebp_reachable() {
    let _probe = lock_dispatch_probe();
    if !crate::isa::avx2_fma() {
        return;
    }
    let (k, n, block, m) = (96usize, 20usize, 32usize, 3usize);
    let blocks = k.div_ceil(block);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 37) as f32 - 9.0) / 10.0)
        .collect();
    let (packed, scales, _, dequant) = quantize_8bit(&weights, n, k, block, false);
    let input: Vec<f32> = (0..m * k)
        .map(|i| ((i * 7 % 23) as f32 - 5.0) / 8.0)
        .collect();
    let a = Owned::f32(&[m, k], &input);
    let b = Owned::u8(&[n, blocks, block], &packed);
    let scales = Owned::f32(&[n, blocks], &scales);
    let (_, resources) = governed_dense_resources(0, k * n * 4);
    let mut kernel =
        MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
            .create(&governed_dense_node(k, n, 8, block), &[])
            .unwrap();
    kernel.set_constant_inputs(&[false, true, true]);
    let before = INT8_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed);
    let mut y = Owned::zeros_f32(&[m, n]);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    assert!(
        INT8_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed) > before,
        "refused dense grant hid the existing bounded fused GEBP"
    );
    let expected = reference(&input, &dequant, m, k, n);
    assert_close(&y.to_f32(), &expected);
    let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
    assert_eq!(concrete.dense_weights.activity().1, 0);
}

#[test]
fn dense_nbits_decoder_borrows_contiguous_operands_independently_with_offsets() {
    let (k, n, block) = (67usize, 3usize, 16usize);
    let weights: Vec<f32> = (0..k * n).map(|i| (i % 23) as f32 / 13.0 - 1.0).collect();
    let (packed, scales, points, expected) = quantize(&weights, n, k, block, true);
    let points = points.unwrap();
    for mask in 0..8 {
        let steps: [usize; 3] = std::array::from_fn(|i| 1 + ((mask >> i) & 1));
        let pad_bytes = |values: &[u8], step: usize| {
            let mut bytes = vec![0; 1 + values.len() * step];
            for (i, &v) in values.iter().enumerate() {
                bytes[1 + i * step] = v;
            }
            Owned::u8(&[bytes.len()], &bytes)
        };
        let b = pad_bytes(&packed, steps[0]);
        let z = pad_bytes(&points, steps[2]);
        let mut floats = vec![0.0; 1 + scales.len() * steps[1]];
        for (i, &v) in scales.iter().enumerate() {
            floats[1 + i * steps[1]] = v;
        }
        let scale = Owned::f32(&[floats.len()], &floats);
        let shapes = [[packed.len()], [scales.len()], [points.len()]];
        let strides = [[steps[0] as i64], [steps[1] as i64], [steps[2] as i64]];
        let mut bv = b.view();
        bv.shape = &shapes[0];
        bv.strides = &strides[0];
        bv.byte_offset = 1;
        let mut sv = scale.view();
        sv.shape = &shapes[1];
        sv.strides = &strides[1];
        sv.byte_offset = 4;
        let mut zv = z.view();
        zv.shape = &shapes[2];
        zv.strides = &strides[2];
        zv.byte_offset = 1;
        let kernel = test_kernel(k, n, block);
        with_dense_inputs(&kernel, &bv, &sv, Some(&zv), None, |workspace| {
            let source = workspace.rows()?;
            assert_eq!(source.packed.as_ptr() == bv.data_ptr::<u8>(), steps[0] == 1);
            assert_eq!(
                source.scales.as_ptr() == sv.data_ptr::<f32>(),
                steps[1] == 1
            );
            assert_eq!(
                source.zero_points.unwrap().as_ptr() == zv.data_ptr::<u8>(),
                steps[2] == 1
            );
            let mut row = vec![0.0; k];
            for col in 0..n {
                source.decode_row(col, &mut row);
                assert_eq!(&row, &expected[col * k..(col + 1) * k]);
            }
            Ok(())
        })
        .unwrap();
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn apple_kn_diagnostic_scope_is_thread_local_and_restores_after_unwind() {
    assert!(!legacy_apple_kn_forced());
    let failed = std::panic::catch_unwind(|| {
        let _scope = AppleKnDiagnosticScope::new(true);
        assert!(legacy_apple_kn_forced());
        assert!(!std::thread::spawn(legacy_apple_kn_forced).join().unwrap());
        {
            let _nested = AppleKnDiagnosticScope::new(false);
            assert!(!legacy_apple_kn_forced());
        }
        assert!(legacy_apple_kn_forced());
        panic!("diagnostic scope restore control");
    });
    assert!(failed.is_err());
    assert!(!legacy_apple_kn_forced());
}
