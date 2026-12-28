use super::*;
use crate::kernels::testutil::Owned;
use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMetadata};

#[test]
fn attention_preserves_shifted_q_k_v_and_mask_aliases_with_one_complete_loan() {
    let scale = 0.5;
    let t = 1.0f64 / (1.0f64 + 1.0f64.exp());
    let u = 1.0f64 / (1.0f64 + (-0.25f64).exp());
    let expected = [1. + 2. * t, 2. + 2. * t, 1. + 2. * u, 2. + 2. * u];
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for alias in 0..4 {
            for offset in [0, 4, 8, 12] {
                let make = |values: &[f32]| match dtype {
                    DataType::Float16 => Owned::f16(&[2, 2], values),
                    DataType::BFloat16 => Owned::bf16(&[2, 2], values),
                    _ => Owned::f32(&[2, 2], values),
                };
                let mut tensors = [
                    make(&[1., 0., 0., 1.]),
                    make(&[1., 0., 0., 1.]),
                    make(&[1., 2., 3., 4.]),
                    Owned::f32(&[2, 2], &[0., -0.5, 0.25, 0.]),
                ];
                let original = std::mem::take(&mut tensors[alias].bytes);
                tensors[alias].bytes = vec![0xa5; 8];
                tensors[alias].bytes.extend_from_slice(&original);
                tensors[alias].bytes.resize(64, 0xa5);
                let base = tensors[alias].bytes.as_mut_ptr();
                let mut inputs: Vec<_> = tensors.iter().map(Owned::view).collect();
                inputs[alias].byte_offset = 8;
                let shape = [2, 2];
                let strides = [2, 1];
                let make_output = || {
                    TensorMut::new(
                        DevicePtrMut(base.cast()),
                        DataType::Float32,
                        &shape,
                        &strides,
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(offset)
                };
                let kernel = FusedAttentionKernel {
                    backend: crate::backend::CpuBackend::from_env().unwrap(),
                    scale,
                    k_transposed: true,
                };
                let plan = kernel
                    .operation_plan(&inputs[0], &inputs[1], &inputs[2])
                    .unwrap();
                let req = plan.requirement();
                assert!(
                    req.capacity.minimum() >= 32,
                    "scores and final result are simultaneously live"
                );
                let mut backing = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
                let before = tensors[alias].bytes.clone();
                let invalid: Vec<_> = inputs
                    .iter()
                    .map(|v| {
                        let mut v = *v;
                        v.data = DevicePtr(4usize as *const std::ffi::c_void);
                        v
                    })
                    .collect();
                for offer in [
                    None,
                    Some(WorkspaceView::new(
                        DevicePtrMut(backing.as_mut_ptr().cast()),
                        req.capacity.minimum() as usize - 1,
                    )),
                ] {
                    let error = kernel
                        .execute_in_context(
                            &invalid,
                            &mut [make_output()],
                            nxrt_ep_api::resources::KernelExecutionContext::new(offer, None),
                        )
                        .unwrap_err()
                        .to_string();
                    assert!(error.contains("workspace"), "{error}");
                    assert_eq!(tensors[alias].bytes, before);
                    assert!(backing.iter().all(|&v| v == u128::MAX));
                }
                for bytes in [
                    req.capacity.minimum(),
                    req.capacity.preferred(),
                    req.capacity.minimum(),
                ] {
                    // SAFETY: restore the complete live owner only after the
                    // previous synchronous execution and all workers joined.
                    unsafe {
                        std::ptr::copy_nonoverlapping(before.as_ptr(), base, before.len());
                    }
                    backing.fill(u128::MAX);
                    kernel
                        .execute_in_context(
                            &inputs,
                            &mut [make_output()],
                            nxrt_ep_api::resources::KernelExecutionContext::new(
                                Some(WorkspaceView::new(
                                    DevicePtrMut(backing.as_mut_ptr().cast()),
                                    bytes as usize,
                                )),
                                None,
                            ),
                        )
                        .unwrap();
                    for (index, want) in expected.into_iter().enumerate() {
                        // SAFETY: publication initialized these live output slots.
                        let value =
                            unsafe { base.add(offset + index * 4).cast::<f32>().read_unaligned() };
                        assert!(
                            (f64::from(value) - want).abs() < 1e-5,
                            "dtype={dtype:?} alias={alias} offset={offset}: {value} vs {want}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn attention_zero_score_contraction_and_empty_query_keep_complete_result_extents() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let make = |shape: &[usize], values: &[f32]| match dtype {
            DataType::Float16 => Owned::f16(shape, values),
            DataType::BFloat16 => Owned::bf16(shape, values),
            _ => Owned::f32(shape, values),
        };
        for (sq, sk) in [(0usize, 2usize), (2, 0), (0, 0)] {
            let q = make(&[sq, 3], &vec![1.; sq * 3]);
            let k = make(&[sk, 3], &vec![1.; sk * 3]);
            let v = make(&[sk, 4], &vec![1.; sk * 4]);
            let mut output = Owned::f32(&[sq, 4], &vec![93.; sq * 4]);
            let kernel = FusedAttentionKernel {
                backend: crate::backend::CpuBackend::from_env().unwrap(),
                scale: 0.5,
                k_transposed: false,
            };
            let plan = kernel
                .operation_plan(&q.view(), &k.view(), &v.view())
                .unwrap();
            let req = plan.requirement();
            assert_eq!(req.capacity.minimum(), (sq * sk * 4 + sq * 4 * 4) as u64);
            let mut backing = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
            let offer = (!backing.is_empty()).then(|| {
                WorkspaceView::new(
                    DevicePtrMut(backing.as_mut_ptr().cast()),
                    req.capacity.preferred() as usize,
                )
            });
            kernel
                .execute_in_context(
                    &[q.view(), k.view(), v.view()],
                    &mut [output.view_mut()],
                    nxrt_ep_api::resources::KernelExecutionContext::new(offer, None),
                )
                .unwrap();
            assert_eq!(output.to_f32(), vec![0.; sq * 4]);
        }
    }
}

#[test]
fn attention_scores_and_result_share_one_governed_owner_without_warm_issuer_calls() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::{CapacityRange, ExecutionProvider};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager};
    use std::sync::Arc;
    let kernel = FusedAttentionKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        scale: 1.,
        k_transposed: true,
    };
    let q = Owned::f32(&[2, 2], &[1., 0., 0., 1.]);
    let k = Owned::f32(&[2, 2], &[1., 0., 0., 1.]);
    let v = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
    let mut output = Owned::zeros_f32(&[2, 2]);
    let inputs = [q.view(), k.view(), v.view()];
    let metadata: Vec<_> = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect();
    let req = kernel
        .workspace_requirement_for_execution(&inputs, &[output.view_mut()], &metadata, &[], None)
        .unwrap()
        .require_ready()
        .unwrap();
    assert_eq!(req.capacity.minimum(), 32);
    let books = Arc::new(RecordingGovernor::new_host(32));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources =
        crate::CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let held = books
        .reserve(Tier::Host, 1, req.role(), HolderId::new(99))
        .unwrap();
    assert!(
        provider
            .allocate_workspace(CapacityRange::exact(32), req.alignment, req.role())
            .is_err()
    );
    drop(held);
    let first = provider
        .allocate_workspace(CapacityRange::exact(32), req.alignment, req.role())
        .unwrap();
    let identity = first.managed_owner().unwrap().identity();
    provider.deallocate_workspace(first).unwrap();
    let before = (books.claims(), books.releases());
    let zero = books
        .reserve(Tier::Host, 0, req.role(), HolderId::new(99))
        .unwrap();
    assert_eq!(books.claims(), before.0 + 1);
    drop(zero);
    books.probe_zero_release();
    assert_eq!(books.releases(), before.1 + 1);
    let calls = (books.claims(), books.releases());
    let t = 1.0f32 / (1.0 + 1.0f32.exp());
    let expected = [1. + 2. * t, 2. + 2. * t, 3. - 2. * t, 4. - 2. * t];
    for _ in 0..4096 {
        let mut allocation = provider
            .allocate_workspace(CapacityRange::exact(32), req.alignment, req.role())
            .unwrap();
        assert_eq!(allocation.managed_owner().unwrap().identity(), identity);
        let view = WorkspaceView::new(DevicePtrMut(allocation.as_mut_ptr()), allocation.len());
        kernel
            .execute_in_context(
                &inputs,
                &mut [output.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None),
            )
            .unwrap();
        provider.deallocate_workspace(allocation).unwrap();
    }
    for (value, want) in output.to_f32().into_iter().zip(expected) {
        assert!((value - want).abs() < 1e-5);
    }
    assert_eq!((books.claims(), books.releases()), calls);
    assert_eq!(books.used(Tier::Host), 32);
    assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
    pool.trim_idle(32).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn optional_attention_phase_alignment_cannot_reject_a_valid_complete_minimum() {
    use std::alloc::Layout;
    let shape = [2, 2];
    let score =
        OperationPlan::f32_shapes(&shape, &shape, crate::backend::CpuBackend::Generic).unwrap();
    let value =
        OperationPlan::f32_shapes(&shape, &shape, crate::backend::CpuBackend::Generic).unwrap();
    let mut plan =
        AttentionPlan::new(Products { score, value }, None, shape.to_vec(), &shape).unwrap();
    assert_eq!(plan.requirement().capacity.minimum(), 32);
    plan.preferred = WorkspaceLayout::new([
        Layout::array::<f32>(4).unwrap(),
        Layout::array::<f32>(4).unwrap(),
        Layout::from_size_align(64, 64).unwrap(),
    ])
    .unwrap();
    let mut storage = [u128::MAX; 16];
    let base = storage.as_mut_ptr().cast::<u8>();
    let offset = base.align_offset(64) + 4;
    // SAFETY: the complete preferred-sized offer fits the live buffer while
    // satisfying f32 minimum alignment and deliberately missing 64 alignment.
    let origin = unsafe { base.add(offset) };
    let offer = WorkspaceView::new(DevicePtrMut(origin.cast()), plan.preferred.bytes());
    let mut bound = unsafe { plan.bind(Some(offer)) }.unwrap();
    assert_eq!(bound.phase.bytes(), 0);
    let scores = bound.scores.zeroed_prefix(4).unwrap();
    scores.fill(7.);
    let output = bound.output.zeroed_prefix(4).unwrap();
    output.fill(11.);
    assert_eq!(scores, [7.; 4]);
    assert_eq!(output, [11.; 4]);
}

#[test]
fn empty_attention_preserves_host_checks_and_shared_destination_errors_precede_reads() {
    let kernel = FusedAttentionKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        scale: 1.,
        k_transposed: false,
    };
    let q = Owned::f32(&[0, 2], &[]);
    let k = Owned::f32(&[2, 2], &[1.; 4]);
    let v = Owned::f32(&[2, 2], &[1.; 4]);
    let mask = Owned::f32(&[2], &[0.; 2]);
    let inputs = [q.view(), k.view(), v.view(), mask.view()];
    let mut output = Owned::zeros_f32(&[0, 2]);
    for slot in 0..4 {
        let mut invalid = inputs;
        invalid[slot].device = DeviceId::cuda(0);
        invalid[slot].data = DevicePtr(4usize as *const std::ffi::c_void);
        let error = kernel
            .execute_in_context(
                &invalid,
                &mut [output.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Host-accessible") || error.contains("host-accessible"),
            "slot {slot}: {error}"
        );
    }
    let shape = [2, 2];
    let strides = [2, 1];
    let source = TensorView::new(
        DevicePtr(4usize as *const std::ffi::c_void),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    let phase =
        OperationPlan::f32_shapes(&shape, &shape, crate::backend::CpuBackend::Generic).unwrap();
    // SAFETY: the generic phase requires zero bytes and borrows no payload.
    let mut bound = unsafe { phase.bind(None) }.unwrap();
    let mut short = [93.];
    let error = matmul_dense_into(
        &source,
        &source,
        &mut short,
        &mut bound,
        crate::backend::CpuBackend::from_env().unwrap(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("destination") && error.contains('4'),
        "{error}"
    );
    assert_eq!(short, [93.]);
}

#[test]
fn attention_rejects_an_unaddressable_combined_peak_before_any_allocation() {
    let len = isize::MAX as usize / 8 + 1;
    let error = AttentionPlan::new(
        Products {
            score: OperationPlan::EMPTY,
            value: OperationPlan::EMPTY,
        },
        None,
        vec![1, len],
        &[1, len],
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("workspace"), "{error}");
    let empty = AttentionPlan::new(
        Products {
            score: OperationPlan::EMPTY,
            value: OperationPlan::EMPTY,
        },
        None,
        vec![usize::MAX, 0, 2],
        &[0, 2],
    )
    .unwrap();
    assert_eq!(empty.requirement().capacity.minimum(), 0);
}

#[test]
fn long_prefill_plans_one_score_tile_and_the_final_result() {
    let kernel = FusedAttentionKernel {
        backend: crate::backend::CpuBackend::Generic,
        scale: 0.5,
        k_transposed: false,
    };
    for keys in [32768, tiles::SCORE_ELEMENTS + 1] {
        let q = [2, 8, 128, 16];
        let k = [2, 1, keys, 16];
        let v = [2, 1, keys, 4];
        let bias = [keys];
        let inputs =
            [&q[..], &k, &v, &bias].map(|s| TensorMetadata::new(DataType::Float32, s, true));
        let req = kernel
            .workspace_requirement(&inputs, &[])
            .unwrap()
            .require_ready()
            .unwrap();
        let expected = (tiles::SCORE_ELEMENTS.max(keys) + 2 * 8 * 128 * 4) * 4;
        assert_eq!(req.capacity, CapacityRange::exact(expected as u64));
    }
}

#[test]
fn tiled_scores_preserve_broadcast_masks_tail_and_shared_output_storage() {
    // Independent batch axes from Q, K and V. The last query occupies
    // a one-row tail. Only the first and last keys have finite scores.
    const K: usize = 4096;
    const Q: usize = tiles::SCORE_ELEMENTS / K + 1;
    let mut bias = vec![f32::NEG_INFINITY; 2 * Q * K];
    let mut q_data = Vec::new();
    for b in 0..2 {
        for i in 0..Q {
            q_data.extend([b as f32 + 1., (i % 3) as f32]);
            let base = (b * Q + i) * K;
            bias[base] = if i + 1 == Q { 2. } else { (i % 2) as f32 };
            bias[base + K - 1] = b as f32;
        }
    }
    let mask = Owned::f32(&[2, 1, Q, K], &bias);
    for (dtype, transposed) in [
        (DataType::Float32, false),
        (DataType::Float16, true),
        (DataType::BFloat16, true),
    ] {
        let kernel = FusedAttentionKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            scale: 0.5,
            k_transposed: transposed,
        };
        let make = |shape: &[usize], data: &[f32]| match dtype {
            DataType::Float16 => Owned::f16(shape, data),
            DataType::BFloat16 => Owned::bf16(shape, data),
            _ => Owned::f32(shape, data),
        };
        let q = make(&[2, 1, Q, 2], &q_data);
        let mut keys = vec![0.; 4 * K];
        for h in 0..2 {
            keys[h * 2 * K] = h as f32 + 1.;
            keys[(h + 1) * 2 * K - 1] = 1.;
        }
        let k_shape = if transposed {
            [1, 2, 2, K]
        } else {
            [1, 2, K, 2]
        };
        let k = make(&k_shape, &keys);
        let mut values = vec![0.; 2 * K];
        values[0] = 1.;
        values[K] = 3.;
        let mut v = Owned::f32(&[2, 1, 1, K, 1], &values);
        let base = v.bytes.as_mut_ptr();
        let inputs = [q.view(), k.view(), v.view(), mask.view()];
        let shape = [2, 2, 2, Q, 1];
        let strides = compute_contiguous_strides(&shape).unwrap();
        let output = || {
            TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )
        };
        let plan = kernel
            .operation_plan(&inputs[0], &inputs[1], &inputs[2])
            .unwrap();
        assert_eq!(plan.score_len, (Q - 1) * K);
        let req = plan.requirement();
        let mut backing = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
        let mut run = |bytes| {
            let view = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), bytes);
            kernel.execute_in_context(
                &inputs,
                &mut [output()],
                nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None),
            )
        };
        assert!(run(req.capacity.minimum() as usize - 1).is_err());
        assert_eq!(v.to_f32(), values);
        run(req.capacity.minimum() as usize).unwrap();
        let out = v.to_f32();
        for r in 0..2 {
            for b in 0..2 {
                for h in 0..2 {
                    for i in 0..Q {
                        let first = ((b + 1) * (h + 1)) as f32 * 0.5 + bias[(b * Q + i) * K];
                        let last = (i % 3) as f32 * 0.5 + b as f32;
                        let expected = (1 + 2 * r) as f32 / (1. + (last - first).exp());
                        let got = out[((r * 2 + b) * 2 + h) * Q + i];
                        assert!(
                            (got - expected).abs() < 1e-5,
                            "{dtype:?} {r} {b} {h} {i}: {got} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn tiled_scores_handle_zero_depth_and_an_empty_value_batch() {
    use crate::kernels::testutil::PreparedTestKernel;
    const KEYS: usize = 4096;
    const ROWS: usize = tiles::SCORE_ELEMENTS / KEYS + 1;
    let kernel = FusedAttentionKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        scale: 1.,
        k_transposed: true,
    };
    let q = Owned::f32(&[ROWS, 0], &[]);
    let k = Owned::f32(&[0, KEYS], &[]);
    let v = Owned::f32(&[KEYS, 1], &[2.; KEYS]);
    let mut out = Owned::zeros_f32(&[ROWS, 1]);
    kernel
        .execute_prepared(&[q.view(), k.view(), v.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), vec![2.; ROWS]);

    let empty = Owned::f32(&[0, KEYS, 1], &[]);
    let mut out = Owned::zeros_f32(&[0, ROWS, 1]);
    let mut inputs = [q.view(), k.view(), empty.view(), v.view()];
    let plan = kernel
        .operation_plan(&inputs[0], &inputs[1], &inputs[2])
        .unwrap();
    assert_eq!(plan.requirement().capacity.minimum(), 0);
    kernel.execute(&inputs[..3], &mut [out.view_mut()]).unwrap();
    // The empty output cannot hide an incompatible mask.
    let err = kernel.execute(&inputs, &mut [out.view_mut()]).unwrap_err();
    assert!(err.to_string().contains("must broadcast"), "{err}");
    inputs[2].device = DeviceId::cuda(0);
    assert!(
        kernel
            .execute(&inputs[..3], &mut [out.view_mut()])
            .unwrap_err()
            .to_string()
            .contains("host-accessible")
    );
}

#[test]
fn generic_prefill_reuses_dirty_tiles_over_a_broadcast_32k_bias() {
    use crate::kernels::testutil::PreparedTestKernel;
    const KEYS: usize = 32768;
    const ROWS: usize = 33;
    let kernel = FusedAttentionKernel {
        backend: crate::backend::CpuBackend::Generic,
        scale: 1.,
        k_transposed: true,
    };
    let mut queries = [0.; ROWS];
    queries[0] = 1.;
    queries[16] = -1.;
    queries[32] = 2.;
    let mut keys = vec![0.; KEYS];
    keys[0] = 1.;
    let mut bias = vec![f32::NEG_INFINITY; KEYS];
    bias[0] = 0.;
    bias[KEYS - 1] = 0.;
    let q = Owned::f32(&[ROWS, 1], &queries);
    let k = Owned::f32(&[1, KEYS], &keys);
    let v = Owned::f32(&[KEYS, 1], &keys);
    let row = Owned::f32(&[KEYS], &bias);
    let mut mask = row.view();
    mask.shape = &[ROWS, KEYS];
    mask.strides = &[0, 1];
    let mut out = Owned::zeros_f32(&[ROWS, 1]);
    kernel
        .execute_prepared(&[q.view(), k.view(), v.view(), mask], &mut [out.view_mut()])
        .unwrap();
    for (got, x) in out.to_f32().into_iter().zip(queries) {
        assert!((got - 1. / (1. + (-x).exp())).abs() < 1e-5, "{got} at {x}");
    }
}
