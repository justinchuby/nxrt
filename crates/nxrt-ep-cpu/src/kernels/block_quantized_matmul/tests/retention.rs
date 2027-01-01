use super::*;

#[test]
fn streamed_rows_reject_invalid_extents_before_computation() {
    let (_, packed) = packed_smoke_matrix(BlockFormat::Mxfp4, 1);
    for (bytes, input, bias) in [
        (&packed[..16], vec![0.; 32], None),
        (&packed[..], vec![0.; 31], None),
        (&packed[..], vec![0.; 32], Some(vec![0.; 2])),
    ] {
        let error =
            linear_packed_grouped(BlockFormat::Mxfp4, bytes, &input, 1, 32, 1, bias.as_deref())
                .unwrap_err()
                .to_string();
        assert!(error.contains("geometry mismatch"), "{error}");
    }
    assert!(linear_packed_grouped(BlockFormat::Mxfp4, &[], &[], usize::MAX, 1, 2, None).is_err());
}

#[test]
fn dense_layouts_fill_the_given_target_and_match_for_all_formats_with_tails() {
    for name in [
        "mxfp4", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs", "iq2_s", "iq2_xs", "iq2_xxs", "iq1_s",
        "iq1_m", "q2_k", "q3_k", "q5_k", "q6_k", "q8_0",
    ] {
        let format = BlockFormat::parse(name).unwrap();
        let (k, n) = (2 * format.qk() - 3, 3);
        let packed = packed_for_format(format, 1, n, k);
        let kn = dequantize_weight_kn(format, k, n, &packed).unwrap();
        let mut nk = vec![f32::NAN; k * n];
        decode_dense_weight_into(format, k, n, &packed, &mut nk, DenseWeightLayout::Nk).unwrap();
        for input in 0..k {
            for output in 0..n {
                assert_eq!(
                    nk[output * k + input].to_bits(),
                    kn[input * n + output].to_bits(),
                    "{name}, K index {input}, N index {output}"
                );
            }
        }
    }
}

#[test]
fn dense_layout_decoder_rejects_bad_geometry_payload_and_target_without_panicking() {
    let packed = packed_for_format(BlockFormat::Mxfp4, 1, 2, 32);
    for layout in [DenseWeightLayout::Kn, DenseWeightLayout::Nk] {
        assert!(decode_dense_weight_into(BlockFormat::Mxfp4, 0, 2, &[], &mut [], layout).is_err());
        assert!(decode_dense_weight_into(BlockFormat::Mxfp4, 32, 0, &[], &mut [], layout).is_err());
        let mut target = vec![0.; 64];
        let failure = decode_dense_weight_into(
            BlockFormat::Mxfp4,
            32,
            2,
            &packed[..packed.len() - 1],
            &mut target,
            layout,
        )
        .unwrap_err()
        .to_string();
        assert!(failure.contains("exactly"), "{failure}");
        let failure = decode_dense_weight_into(
            BlockFormat::Mxfp4,
            32,
            2,
            &packed,
            &mut target[..63],
            layout,
        )
        .unwrap_err()
        .to_string();
        assert!(failure.contains("64 f32 output"), "{failure}");
    }
}

#[test]
fn governed_projection_refusal_matches_streaming_for_all_formats_storage_and_layouts() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    for name in [
        "mxfp4", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs", "iq2_s", "iq2_xs", "iq2_xxs", "iq1_s",
        "iq1_m", "q2_k", "q3_k", "q5_k", "q6_k", "q8_0",
    ] {
        let format = BlockFormat::parse(name).unwrap();
        let (k, n) = (2 * format.qk() - 3, 3);
        let shape = [n, 2, format.block_bytes()];
        let bytes = k * n * 4;
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let values: Vec<_> = (0..2 * k).map(|index| (index % 13) as f32 / 128.).collect();
            let input = match dtype {
                DataType::Float32 => Owned::f32(&[2, k], &values),
                DataType::Float16 => Owned::f16(&[2, k], &values),
                DataType::BFloat16 => Owned::bf16(&[2, k], &values),
                _ => unreachable!(),
            };
            let biases = [0.125, -0.25, 0.5];
            let bias = match dtype {
                DataType::Float32 => Owned::f32(&[n], &biases),
                DataType::Float16 => Owned::f16(&[n], &biases),
                DataType::BFloat16 => Owned::bf16(&[n], &biases),
                _ => unreachable!(),
            };
            for constant in [false, true] {
                for strided in [false, true] {
                    for budget in [0, bytes - 1] {
                        let governor = MemoryLedger::new(LeaseLedger::new(0, budget as u64, 0));
                        let memory =
                            crate::DerivedWeightMemory::governed(&governor, HolderId::new(13))
                                .unwrap();
                        let actual = BlockQuantizedMatMulKernel {
                            backend: crate::backend::CpuBackend::from_env().unwrap(),
                            arithmetic: ActivationArithmetic::Float32,
                            k,
                            n,
                            format,
                            packed_b_constant: constant,
                            prepared_projection: std::cell::RefCell::new(None),
                            node_state: BlockNodeState::new(WeightCache::with_limit_and_memory(
                                bytes, memory,
                            )),
                        };
                        let streamed = BlockQuantizedMatMulKernel {
                            backend: crate::backend::CpuBackend::from_env().unwrap(),
                            arithmetic: ActivationArithmetic::Float32,
                            k,
                            n,
                            format,
                            packed_b_constant: constant,
                            prepared_projection: std::cell::RefCell::new(None),
                            node_state: BlockNodeState::new(WeightCache::with_limit(0)),
                        };
                        let mut packed = packed_for_format(format, 1, n, k);
                        let mut padded: Vec<_> =
                            packed.iter().flat_map(|&byte| [byte, 0xa5]).collect();
                        let strides: Vec<_> = nxrt_ir::compute_contiguous_strides(&shape)
                            .expect("fixture shape has representable contiguous strides")
                            .into_iter()
                            .map(|stride| stride * if strided { 2 } else { 1 })
                            .collect();
                        for pass in 0..2 {
                            if !constant && pass == 1 {
                                let last = packed.len() - 1;
                                packed[last] ^= 1;
                                padded[2 * last] = packed[last];
                            }
                            let source = if strided { &padded } else { &packed };
                            let weights = TensorView::new(
                                nxrt_ep_api::DevicePtr(source.as_ptr().cast()),
                                DataType::Uint8,
                                &shape,
                                &strides,
                                nxrt_ir::DeviceId::cpu(),
                            );
                            let inputs = [input.view(), weights, bias.view()];
                            let mut expected = Owned::zeros(dtype, &[2, n]);
                            let mut output = Owned::zeros(dtype, &[2, n]);
                            streamed
                                .execute_prepared(&inputs, &mut [expected.view_mut()])
                                .unwrap();
                            actual
                                .execute_prepared(&inputs, &mut [output.view_mut()])
                                .unwrap();
                            assert_eq!(
                                output.bytes, expected.bytes,
                                "{name}/{dtype:?}, constant={constant}, strided={strided}, budget={budget}, pass={pass}"
                            );
                            assert!(
                                compute_values(&output, dtype)
                                    .iter()
                                    .all(|value| value.is_finite())
                            );
                            assert_eq!(
                                actual.node_state.cache.activity(),
                                (0, 0),
                                "refused projection must not decode any dense weight"
                            );
                            assert_eq!(governor.used(Tier::Host), 0);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn provider_factories_share_derived_grants_with_host_kv_and_recover_after_release() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let (k, n) = (32, 2);
    let bytes = (k * n * 4) as u64;
    let governor = MemoryLedger::new(LeaseLedger::new(0, bytes + 16, 0));
    let kv = governor
        .reserve(Tier::Host, 16, MemoryRole::KvCache, HolderId::new(1))
        .unwrap();
    let provider = CpuExecutionProvider::with_resources(
        crate::CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
            crate::CpuWeightCacheLimits {
                dense_bytes: bytes as usize,
                ..Default::default()
            },
        )
        .unwrap(),
    )
    .unwrap();
    let (graph, node) = model_node("mxfp4", &[1, k], &[n, 1, 17], &[1, n], k, n, false);
    let input = Owned::f32(&[1, k], &vec![0.0625; k]);
    let weights = Owned::u8(&[n, 1, 17], &packed_for_format(BlockFormat::Mxfp4, 1, n, k));
    let mut first = provider.get_kernel(graph.node(node), &[], 1).unwrap();
    let mut second = provider.get_kernel(graph.node(node), &[], 1).unwrap();
    first.set_constant_inputs(&[false, true]);
    second.set_constant_inputs(&[false, true]);
    let mut expected = Owned::zeros_f32(&[1, n]);
    let mut actual = Owned::zeros_f32(&[1, n]);
    first
        .execute_prepared(&[input.view(), weights.view()], &mut [expected.view_mut()])
        .unwrap();
    assert_eq!(governor.used(Tier::Host), bytes + 16);
    let concrete = first
        .as_any()
        .downcast_ref::<BlockQuantizedMatMulKernel>()
        .unwrap();
    let view = weights.view();
    let resolved = concrete
        .node_state
        .identity
        .resolve(&view, BlockFormat::Mxfp4, k, n, 0, None, || {
            PackedByteSource::full(OP, &view)?.digest()
        })
        .unwrap();
    let active = concrete.node_state.cache.test_get(&resolved).unwrap();
    second
        .execute_prepared(&[input.view(), weights.view()], &mut [actual.view_mut()])
        .unwrap();
    assert_eq!(actual.to_f32(), expected.to_f32());
    assert_eq!(
        governor.used(Tier::Host),
        bytes + 16,
        "second kernel cannot take a separate full Host budget"
    );
    assert_eq!(
        second
            .as_any()
            .downcast_ref::<BlockQuantizedMatMulKernel>()
            .unwrap()
            .node_state
            .cache
            .stats(),
        (0, 0),
        "an active reader prevents cross-cache eviction and forces row execution"
    );
    drop(first);
    assert_eq!(
        governor.used(Tier::Host),
        bytes + 16,
        "active weights outlive their kernel and cannot fund another projection"
    );
    drop(active);
    assert_eq!(governor.used(Tier::Host), 16);
    second
        .execute_prepared(&[input.view(), weights.view()], &mut [actual.view_mut()])
        .unwrap();
    assert_eq!(governor.used(Tier::Host), bytes + 16);
    assert_eq!(actual.to_f32(), expected.to_f32());
    drop(provider);
    drop(second);
    assert_eq!(governor.used(Tier::Host), 16);
    drop(kv);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn bounded_projection_matches_dense_and_f64_for_all_formats_and_tail_shapes() {
    for format in [
        BlockFormat::Mxfp4,
        BlockFormat::Iq4Nl,
        BlockFormat::Iq4Xs,
        BlockFormat::Iq3S,
        BlockFormat::Iq3Xxs,
        BlockFormat::Iq2S,
        BlockFormat::Iq2Xs,
        BlockFormat::Iq2Xxs,
        BlockFormat::Iq1S,
        BlockFormat::Iq1M,
        BlockFormat::Q2K,
        BlockFormat::Q3K,
        BlockFormat::Q5K,
        BlockFormat::Q6K,
        BlockFormat::Q8_0,
    ] {
        let (rows, k, n) = (6, 2 * format.qk() - 3, 5);
        let packed = packed_for_format(format, 1, n, k);
        let dense_kn = dequantize_weight_kn(format, k, n, &packed).unwrap();
        assert!(dense_kn.iter().all(|value| value.is_finite()));
        assert!(
            dense_kn.iter().any(|&value| value != 0.0),
            "{format:?} fixture must exercise nonzero weights"
        );
        let values = (0..rows * k)
            .map(|i| (i as f32 % 31. - 15.) / 2048.)
            .collect::<Vec<_>>();
        let biases = (0..n).map(|i| i as f32 / 4.).collect::<Vec<_>>();
        let a = Owned::f32(&[2, 3, k], &values);
        let b = Owned::u8(&[n, 2, format.block_bytes()], &packed);
        let bias = Owned::f32(&[n], &biases);
        let bytes = k * n * std::mem::size_of::<f32>();
        let make = |budget| BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k,
            n,
            format,
            packed_b_constant: true,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::with_limit(budget)),
        };
        let dense = make(bytes);
        for budget in [bytes - 1, 0] {
            let streamed = make(budget);
            for _ in 0..2 {
                let mut expected = Owned::zeros_f32(&[2, 3, n]);
                let mut actual = Owned::zeros_f32(&[2, 3, n]);
                let inputs = [a.view(), b.view(), bias.view()];
                dense
                    .execute_prepared(&inputs, &mut [expected.view_mut()])
                    .unwrap();
                streamed
                    .execute_prepared(&inputs, &mut [actual.view_mut()])
                    .unwrap();
                for (index, (got, dense_value)) in actual
                    .to_f32()
                    .into_iter()
                    .zip(expected.to_f32())
                    .enumerate()
                {
                    let row = index / n;
                    let column = index % n;
                    let oracle = (0..k)
                        .map(|inner| {
                            f64::from(values[row * k + inner])
                                * f64::from(dense_kn[inner * n + column])
                        })
                        .sum::<f64>()
                        + f64::from(biases[column]);
                    assert!(
                        (f64::from(got) - oracle).abs() <= 1e-5 + 1e-4 * oracle.abs(),
                        "{format:?} index {index}: {got} vs f64 {oracle}"
                    );
                    assert!(
                        (got - dense_value).abs() <= 1e-5 + 1e-4 * dense_value.abs(),
                        "{format:?} index {index}: {got} vs dense {dense_value}"
                    );
                }
            }
            assert_eq!(streamed.node_state.cache.stats(), (0, 0));
            assert_eq!(streamed.node_state.cache.activity(), (0, 0));
            assert_eq!(streamed.node_state.identity.stats(), (0, 0));
        }
        assert_eq!(dense.node_state.cache.stats(), (1, bytes));
        assert_eq!(dense.node_state.cache.activity().1, 1);
    }
}

#[test]
fn bounded_projection_refreshes_strided_weights_for_all_activation_storage_types() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let floats = |shape: &[usize], values: &[f32]| match dtype {
            DataType::Float32 => Owned::f32(shape, values),
            DataType::Float16 => Owned::f16(shape, values),
            DataType::BFloat16 => Owned::bf16(shape, values),
            _ => unreachable!(),
        };
        let kernel = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: 32,
            n: 2,
            format: BlockFormat::Mxfp4,
            packed_b_constant: true,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::with_limit(0)),
        };
        let a = floats(&[2, 32], &[1.; 64]);
        let bias = floats(&[2], &[0.5, -0.5]);
        let mut packed = vec![0x22; 34];
        packed[0] = 127;
        packed[17] = 127;
        let mut b = Owned::u8(&[2, 1, 17], &packed);
        for changed in [false, true] {
            if changed {
                // SAFETY: b owns this Uint8 allocation and all input views
                // from the previous call have been dropped.
                unsafe {
                    *b.view_mut().data_ptr_mut::<u8>().add(1) = 0x24;
                }
            }
            let mut y = Owned::zeros(dtype, &[2, 2]);
            kernel
                .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [y.view_mut()])
                .unwrap();
            assert_eq!(
                compute_values(&y, dtype),
                if changed {
                    vec![33.5, 31.5, 33.5, 31.5]
                } else {
                    vec![32.5, 31.5, 32.5, 31.5]
                }
            );
        }
        packed[1] = 0x24;
        let padded = packed
            .into_iter()
            .flat_map(|byte| [byte, 0xa5])
            .collect::<Vec<_>>();
        let shape = [2, 1, 17];
        let strides = [34, 34, 2];
        let b = TensorView::new(
            nxrt_ep_api::DevicePtr(padded.as_ptr().cast()),
            DataType::Uint8,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        );
        let mut y = Owned::zeros(dtype, &[2, 2]);
        kernel
            .execute_prepared(&[a.view(), b, bias.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(compute_values(&y, dtype), vec![33.5, 31.5, 33.5, 31.5]);
        assert_eq!(kernel.node_state.identity.stats(), (0, 0));
        assert_eq!(kernel.node_state.cache.activity(), (0, 0));
    }
}

#[test]
fn bounded_projection_empty_rows_skip_expansion_and_preserve_bias_validation() {
    let kernel = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: 32,
        n: 2,
        format: BlockFormat::Mxfp4,
        packed_b_constant: true,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::with_limit(1024)),
    };
    let a = Owned::f32(&[0, 32], &[]);
    let b = Owned::u8(
        &[2, 1, 17],
        &packed_for_format(BlockFormat::Mxfp4, 1, 2, 32),
    );
    let mut y = Owned::zeros_f32(&[0, 2]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
        .unwrap();
    assert!(y.to_f32().is_empty());
    let wrong_bias = Owned::f32(&[3], &[0.; 3]);
    let error = kernel
        .execute_prepared(
            &[a.view(), b.view(), wrong_bias.view()],
            &mut [y.view_mut()],
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("bias must have shape [2]"), "{error}");
    assert_eq!(kernel.node_state.identity.stats(), (0, 0));
    assert_eq!(kernel.node_state.cache.activity(), (0, 0));
}

#[test]
fn cached_dense_matches_uncached_for_supported_formats_and_activation_dtypes() {
    let n = 2usize;
    for format in [
        BlockFormat::Mxfp4,
        BlockFormat::Iq4Nl,
        BlockFormat::Iq4Xs,
        BlockFormat::Iq3S,
        BlockFormat::Iq3Xxs,
        BlockFormat::Iq2S,
        BlockFormat::Iq2Xs,
        BlockFormat::Iq2Xxs,
        BlockFormat::Iq1S,
        BlockFormat::Iq1M,
    ] {
        let (k, packed) = packed_smoke_matrix(format, n);
        let activations: Vec<f32> = (0..k)
            .map(|index| ((index * 7 % 23) as f32 - 11.0) / 16.0)
            .collect();
        let packed_b = Owned::u8(&[n, 1, format.block_bytes()], &packed);
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let activation = match dtype {
                DataType::Float32 => Owned::f32(&[1, k], &activations),
                DataType::Float16 => Owned::f16(&[1, k], &activations),
                DataType::BFloat16 => Owned::bf16(&[1, k], &activations),
                _ => unreachable!(),
            };
            let uncached = BlockQuantizedMatMulKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                arithmetic: ActivationArithmetic::Float32,
                k,
                n,
                format,
                packed_b_constant: false,
                prepared_projection: std::cell::RefCell::new(None),
                node_state: BlockNodeState::new(WeightCache::default()),
            };
            let mut expected = Owned::zeros(dtype, &[1, n]);
            uncached
                .execute_prepared(
                    &[activation.view(), packed_b.view()],
                    &mut [expected.view_mut()],
                )
                .unwrap();

            let mut cached = BlockQuantizedMatMulKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                arithmetic: ActivationArithmetic::Float32,
                k,
                n,
                format,
                packed_b_constant: false,
                prepared_projection: std::cell::RefCell::new(None),
                node_state: BlockNodeState::new(WeightCache::default()),
            };
            cached.set_constant_inputs(&[false, true]);
            let hits_before = BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed);
            let mut actual = Owned::zeros(dtype, &[1, n]);
            cached
                .execute_prepared(
                    &[activation.view(), packed_b.view()],
                    &mut [actual.view_mut()],
                )
                .unwrap();
            cached
                .execute_prepared(
                    &[activation.view(), packed_b.view()],
                    &mut [actual.view_mut()],
                )
                .unwrap();

            assert_eq!(
                cached.node_state.cache.stats().0,
                1,
                "{format:?}/{dtype:?} should reuse one cached dense matrix"
            );
            assert!(
                BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed) > hits_before,
                "{format:?}/{dtype:?} should hit cached-dense on the second call"
            );
            for (index, (actual, expected)) in compute_values(&actual, dtype)
                .into_iter()
                .zip(compute_values(&expected, dtype))
                .enumerate()
            {
                assert!(
                    actual.to_bits() == expected.to_bits() || (actual - expected).abs() <= 1e-5,
                    "{format:?}/{dtype:?} element {index}: cached {actual} != uncached {expected}"
                );
            }
        }
    }
}

#[test]
fn constant_mxfp4_weight_uses_bounded_cached_dense_path() {
    let (m, k, n) = (2usize, 32usize, 2usize);
    let mut packed = vec![0u8; n * MXFP4_BLOCK_BYTES];
    for output in 0..n {
        let block = &mut packed[output * MXFP4_BLOCK_BYTES..][..MXFP4_BLOCK_BYTES];
        block[0] = 127;
        for byte in &mut block[1..] {
            *byte = if output == 0 { 0x22 } else { 0x33 };
        }
    }
    let activations: Vec<f32> = (0..m * k)
        .map(|index| ((index % 17) as f32 - 8.0) / 8.0)
        .collect();
    let a = Owned::f32(&[m, k], &activations);
    let b = Owned::u8(&[n, 1, MXFP4_BLOCK_BYTES], &packed);
    let mut y = Owned::zeros_f32(&[m, n]);
    let mut kernel = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k,
        n,
        format: BlockFormat::Mxfp4,
        packed_b_constant: true,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    kernel.set_constant_inputs(&[false, true]);

    let hits_before = BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
        .unwrap();
    let identity_after_first = kernel.node_state.identity.stats();
    let activity_after_first = kernel.node_state.cache.activity();
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
        .unwrap();

    assert_eq!(
        kernel.node_state.cache.stats().0,
        1,
        "constant packed_B should occupy one bounded dense cache entry across repeated calls"
    );
    assert_eq!(
        kernel.node_state.identity.stats(),
        identity_after_first,
        "a stable constant cache hit must not copy or hash packed_B again"
    );
    assert_eq!(
        identity_after_first,
        (1, packed.len()),
        "the initial contiguous weight should be hashed once without materialization"
    );
    assert_eq!(
        kernel.node_state.cache.activity(),
        (activity_after_first.0 + 1, activity_after_first.1),
        "the repeated call must hit without another dense expansion"
    );
    assert!(
        BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed) > hits_before,
        "second execution must prove the cached-dense optimized path"
    );
}

#[test]
fn weight_cache_is_bounded_and_lru_evicts() {
    let cache = WeightCache::<DenseWeightCacheKey>::with_limit(16);
    let packed1 = Owned::u8(&[4], &[1, 2, 3, 4]);
    let packed2 = Owned::u8(&[4], &[5, 6, 7, 8]);
    let identity1 = DenseWeightIdentity::default();
    let identity2 = DenseWeightIdentity::default();
    let packed1_view = packed1.view();
    let packed2_view = packed2.view();
    let key1 = identity1
        .resolve(&packed1_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            PackedByteSource::full(OP, &packed1_view)?.digest()
        })
        .unwrap();
    let key2 = identity2
        .resolve(&packed2_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            PackedByteSource::full(OP, &packed2_view)?.digest()
        })
        .unwrap();
    let _ = cache
        .test_get_or_insert_with(key1.as_ref(), || Ok(vec![1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    assert_eq!(cache.stats(), (1, 16));
    let (_, status) = cache
        .test_get_or_insert_with(key1.as_ref(), || unreachable!("cache hit"))
        .unwrap();
    assert_eq!(status, WeightCacheStatus::Hit);
    let _ = cache
        .test_get_or_insert_with(key2.as_ref(), || Ok(vec![5.0, 6.0, 7.0, 8.0]))
        .unwrap();
    assert_eq!(
        cache.stats(),
        (1, 16),
        "second 16-byte entry must evict the older first entry under a 16-byte bound"
    );
    let (_, status) = cache
        .test_get_or_insert_with(key1.as_ref(), || Ok(vec![9.0, 10.0, 11.0, 12.0]))
        .unwrap();
    assert_eq!(status, WeightCacheStatus::MissStored);
}
