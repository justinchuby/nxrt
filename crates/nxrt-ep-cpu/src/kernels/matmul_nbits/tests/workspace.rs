use super::*;

/// The reassociated `dot_f32` must be at least as accurate as the serial
/// chain it replaced, judged against an `f64` reference.
///
/// This is the numerics half of the argument for breaking the reduction
/// chain. Reassociating an `f32` sum changes the result, so "it is still
/// `f32`" is not on its own a sufficient answer -- the question is which
/// order is *closer to the exact sum*. A long serial chain is the worst
/// case for `f32` accumulation: the running total grows while the addends
/// do not, so each new term is added at a progressively worse exponent and
/// error accumulates linearly in `k`. Sixteen accumulators each carry
/// `k/16` terms and are combined at the end, which is a shallow pairwise
/// tree and errs sublinearly.
///
/// The shapes here are the ones where this bites: long `k`, same-sign
/// terms, so cancellation cannot mask the drift.
/// Pins `int4_zero_point` bit-identical to the generic
/// `NBitsLayout::zero_point` it specialises.
///
/// The specialisation exists to delete two runtime integer divisions from
/// an epilogue that runs once per `(block, column)`; the divisions come
/// from `bits` being opaque across the kernels' `#[target_feature]`
/// boundary. That is a pure code-generation change and must not move a
/// single result bit, because it feeds the exact-accuracy acc0 route
/// (#1676), whose whole contract is agreeing with the scalar reference
/// exactly. A one-nibble divergence here would be an accuracy regression
/// disguised as an optimisation.
///
/// Both zero-point states and every nibble position are covered: the packed
/// byte holds two blocks, so an off-by-one in the shift or the index swaps
/// even and odd blocks -- which a run of equal zero points would hide, hence
/// the distinct per-nibble values.
#[test]
fn activation_workspace_preserves_quantized_backend_routes() {
    let _probe = lock_dispatch_probe();
    for (m, k, n) in [(1usize, 64usize, 8usize), (1, 2048, 256), (32, 1024, 256)] {
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let mut kernel = MatMulNBitsFactory::default()
                .create(&governed_dense_node(k, n, 4, 32), &[vec![m, k]])
                .unwrap();
            kernel.set_constant_inputs(&[false, true, true]);
            let values = vec![0.5; m * k];
            let a = match dtype {
                DataType::Float16 => Owned::f16(&[m, k], &values),
                DataType::BFloat16 => Owned::bf16(&[m, k], &values),
                _ => Owned::f32(&[m, k], &values),
            };
            let b = Owned::u8(&[n, k / 32, 16], &vec![0x99; n * k / 2]);
            let scales = Owned::f32(&[n, k / 32], &vec![1.; n * k / 32]);
            let mut output = Owned::zeros_f32(&[m, n]);

            kernel
                .execute_prepared(
                    &[a.view(), b.view(), scales.view()],
                    &mut [output.view_mut()],
                )
                .unwrap();
            assert_eq!(output.to_f32(), vec![k as f32 * 0.5; m * n]);

            eprintln!("activation route proof dtype={dtype:?} M={m} K={k} N={n} native-only build");
        }
    }
}

#[test]
fn activation_workspace_tracks_dtype_shape_and_rejects_unaddressable_metadata() {
    let kernel = test_kernel(16, 2, 16);
    let requirement = |dtype, shape: &[usize]| {
        kernel.workspace_requirement(
            &[
                TensorMetadata::new(dtype, shape, true),
                TensorMetadata::new(DataType::Uint8, &[2, 1, 8], true),
                TensorMetadata::new(DataType::Float32, &[2, 1], true),
            ],
            &[],
        )
    };
    assert_eq!(
        requirement(DataType::Float32, &[2, 16]).unwrap(),
        nxrt_ep_api::WorkspacePreparation::Deferred
    );
    for dtype in [DataType::Float16, DataType::BFloat16] {
        assert_eq!(
            requirement(dtype, &[2, 3, 16]).unwrap(),
            nxrt_ep_api::WorkspacePreparation::Deferred
        );
        assert_eq!(
            requirement(dtype, &[2, 0, 16]).unwrap(),
            nxrt_ep_api::WorkspacePreparation::Ready(WorkspaceRequirement::NONE)
        );
    }
    assert!(
        kernel
            .workspace_requirement(&[], &[])
            .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)
            .unwrap_err()
            .to_string()
            .contains("input slots")
    );
    for (dtype, shape, message) in [
        (DataType::Int8, vec![2, 16], "dtype"),
        (DataType::Float16, vec![2, 15], "K=16"),
        (DataType::Float16, vec![usize::MAX, 16], "overflow"),
        (
            DataType::Float32,
            vec![(isize::MAX as usize / 4) / 16 + 1, 16],
            "addressable",
        ),
    ] {
        let e = requirement(dtype, &shape).unwrap_err().to_string();
        assert!(e.contains("MatMulNBits") && e.contains(message), "{e}");
    }
    assert!(
        kernel
            .workspace_requirement(
                &[
                    TensorMetadata::new(DataType::Float16, &[2, 16], false),
                    TensorMetadata::new(DataType::Uint8, &[2, 1, 8], true),
                    TensorMetadata::new(DataType::Float32, &[2, 1], true),
                ],
                &[]
            )
            .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)
            .unwrap_err()
            .to_string()
            .contains("present A")
    );
}

#[test]
fn activation_workspace_checks_before_writes_and_handles_reversed_half_views() {
    let _probe = lock_dispatch_probe();
    let kernel = test_kernel(16, 2, 16);
    let b = Owned::u8(&[2, 1, 8], &[0x99; 16]);
    let scales = Owned::f32(&[2, 1], &[1.; 2]);
    let values: Vec<f32> = (0..32).map(|v| v as f32 / 16.).collect();
    for a in [
        Owned::f16(&[2, 16], &values),
        Owned::bf16(&[2, 16], &values),
    ] {
        let mut output = Owned::f32(&[2, 2], &[73.; 4]);
        let inputs = [a.view(), b.view(), scales.view()];
        let bytes = FloatingWorkspace::new(&kernel, &inputs, &output.view_mut())
            .unwrap()
            .requirement()
            .capacity
            .minimum() as usize;
        let mut backing = vec![0u128; bytes.div_ceil(16) + 1];
        for workspace in [
            None,
            Some(WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes - 4,
            )),
            Some(WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(
                    unsafe { backing.as_mut_ptr().cast::<u8>().add(1) }.cast(),
                ),
                bytes,
            )),
        ] {
            let e = kernel
                .execute_in_context(
                    &inputs,
                    &mut [output.view_mut()],
                    nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
                )
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("MatMulNBits float workspace") && e.contains("prepare"),
                "{e}"
            );
            assert_eq!(output.to_f32(), [73.; 4]);
        }
        let strides = [16, -1];
        let reversed = TensorView::new(
            a.view().data,
            a.dtype,
            &a.shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        )
        .with_byte_offset(30)
        .with_backing(a.view().backing);
        let workspace = WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
            bytes,
        );
        kernel
            .execute_in_context(
                &[reversed, b.view(), scales.view()],
                &mut [output.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
            )
            .unwrap();
        assert_eq!(output.to_f32(), [7.5, 7.5, 23.5, 23.5]);
    }
    for a in [Owned::f16(&[0, 16], &[]), Owned::bf16(&[0, 16], &[])] {
        let mut output = Owned::zeros_f32(&[0, 2]);
        Kernel::execute(
            &kernel,
            &[a.view(), b.view(), scales.view()],
            &mut [output.view_mut()],
        )
        .unwrap();
    }
}

#[test]
fn activation_workspace_reuses_real_host_lane_without_warm_issuer_callbacks() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{AllocationRegistry, HolderId, HostWorkspacePool, MemoryAuthority};
    let _probe = lock_dispatch_probe();
    let node = governed_dense_node(16, 2, 4, 16);
    let a = [
        Owned::f16(&[1, 16], &[0.5; 16]),
        Owned::bf16(&[1, 16], &[1.; 16]),
    ];
    let b = Owned::u8(&[2, 1, 8], &[0x99; 16]);
    let scales = Owned::f32(&[2, 1], &[1.; 2]);
    let probe = [true, false].map(|retention| {
        crate::CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_cache_retention(crate::CpuCacheRetention::new(retention)),
        )
        .unwrap()
    });
    let mut budget = 0;
    let mut alignment = 1;
    for provider in &probe {
        let kernel = provider.get_kernel(&node, &[vec![1, 16]], 1).unwrap();
        for input in &a {
            let mut output = Owned::zeros_f32(&[1, 2]);
            let req = kernel
                .workspace_requirement_for_execution(
                    &[input.view(), b.view(), scales.view()],
                    &[output.view_mut()],
                    &[],
                    &[],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            budget = budget.max(req.capacity.minimum());
            alignment = alignment.max(req.alignment);
        }
    }
    assert!(budget > 0, "activation conversion must require a real lane");
    drop(probe);
    let books = Arc::new(RecordingGovernor::new_host(budget));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let providers = [true, false].map(|retention| {
        let resources =
            CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
                .unwrap()
                .with_cache_retention(crate::CpuCacheRetention::new(retention))
                .with_workspace_pool(pool.clone())
                .unwrap();
        crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap()
    });
    let kernels = providers
        .each_ref()
        .map(|p| p.get_kernel(&node, &[vec![1, 16]], 1).unwrap());
    let mut request_output = Owned::zeros_f32(&[1, 2]);
    let request = kernels[0]
        .workspace_requirement_for_execution(
            &[a[0].view(), b.view(), scales.view()],
            &[request_output.view_mut()],
            &[],
            &[],
            None,
        )
        .unwrap()
        .require_ready()
        .unwrap();
    for kernel in &kernels {
        for input in &a {
            let req = kernel
                .workspace_requirement_for_execution(
                    &[input.view(), b.view(), scales.view()],
                    &[request_output.view_mut()],
                    &[],
                    &[],
                    None,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert!(req.capacity.minimum() <= budget && req.alignment <= alignment);
        }
    }
    let allocation = providers[0]
        .allocate_workspace(
            nxrt_ep_api::CapacityRange::exact(budget),
            alignment,
            request.role(),
        )
        .unwrap();
    let identity = allocation.managed_owner().unwrap().identity();
    assert!(
        providers[1]
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact(budget),
                alignment,
                request.role()
            )
            .is_err(),
        "a second active lane must not borrow the first lane's conversion storage"
    );
    providers[0].deallocate_workspace(allocation).unwrap();
    let calls = (books.claims(), books.releases());
    for iteration in 0..4096 {
        let index = iteration % 2;
        let mut allocation = providers[index]
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact(budget),
                alignment,
                request.role(),
            )
            .unwrap();
        assert_eq!(allocation.managed_owner().unwrap().identity(), identity);
        let workspace = WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut(allocation.as_mut_ptr()),
            allocation.len(),
        );
        let mut output = Owned::zeros_f32(&[1, 2]);
        kernels[index]
            .execute_in_context(
                &[a[index].view(), b.view(), scales.view()],
                &mut [output.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
            )
            .unwrap();
        assert_eq!(output.to_f32(), [if index == 0 { 8. } else { 16. }; 2]);
        providers[index].deallocate_workspace(allocation).unwrap();
    }
    assert_eq!((books.claims(), books.releases()), calls);
    assert_eq!(books.used(Tier::Host), budget);
    let pressure = books
        .reserve(Tier::Host, budget, MemoryRole::KvCache, HolderId::new(27))
        .unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    drop(pressure);
    let allocation = providers[0]
        .allocate_workspace(
            nxrt_ep_api::CapacityRange::exact(budget),
            alignment,
            request.role(),
        )
        .unwrap();
    assert!(
        books.claims() > calls.0,
        "reclaimed storage must re-admit before reuse"
    );
    providers[0].deallocate_workspace(allocation).unwrap();
    drop(kernels);
    drop(providers);
    pool.trim_idle(budget).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn int4_zero_point_matches_the_generic_layout() {
    let layout = NBitsLayout {
        bits: 4,
        block_size: 32,
    };
    // Distinct low/high nibbles per byte, so even and odd blocks can never
    // be confused for one another.
    let packed: Vec<u8> = (0u8..64)
        .map(|i| (i.wrapping_mul(7) & 0x0f) | ((i.wrapping_mul(11) & 0x0f) << 4))
        .collect();

    for block in 0..packed.len() * 2 {
        assert_eq!(
            int4_zero_point(Some(&packed), block),
            layout.zero_point(Some(&packed), block),
            "block {block}: specialised int4 decode diverged from the generic layout"
        );
    }

    // The absent-zero-point default must also match, at every block, and be
    // the int4 midpoint rather than whatever the last `Some` returned.
    for block in 0..8 {
        assert_eq!(int4_zero_point(None, block), layout.zero_point(None, block));
        assert_eq!(int4_zero_point(None, block), 8);
    }
}

#[test]
fn reassociated_dot_is_at_least_as_accurate_as_the_serial_chain() {
    fn serial(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum()
    }
    fn exact(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    }

    for &k in &[1024usize, 4096, 14336] {
        // Deterministic, all-positive, and deliberately spread across
        // exponents so the serial chain's growing-accumulator problem is
        // visible rather than incidental.
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 40) as f32 / (1u64 << 24) as f32) + 0.5
        };
        let a: Vec<f32> = (0..k).map(|_| next()).collect();
        let b: Vec<f32> = (0..k).map(|_| next()).collect();

        let reference = exact(&a, &b);
        let serial_err = (f64::from(serial(&a, &b)) - reference).abs();
        let reassociated_err = (f64::from(dot_f32(&a, &b)) - reference).abs();

        assert!(
            reassociated_err <= serial_err,
            "k={k}: reassociated dot is less accurate than the serial chain \
                 ({reassociated_err:e} vs {serial_err:e} absolute error against \
                 an f64 reference)"
        );
        // Guard against the test passing vacuously on a k where both orders
        // happen to be exact.
        assert!(
            reference.abs() > 0.0,
            "k={k}: degenerate reference, the comparison proves nothing"
        );
    }
}

/// `dot_f32` must agree with the scalar definition on tails and edges.
///
/// The 16-lane body plus scalar tail has an obvious failure mode -- losing
/// or double-counting the `k % 16` remainder -- that a large-`k` accuracy
/// test would hide inside its tolerance. These lengths bracket the lane
/// width from every side, including empty.
#[test]
fn reassociated_dot_handles_every_tail_length() {
    for k in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65] {
        let a: Vec<f32> = (0..k).map(|i| (i as f32) * 0.25 + 1.0).collect();
        let b: Vec<f32> = (0..k).map(|i| 2.0 - (i as f32) * 0.125).collect();
        let reference: f64 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let got = f64::from(dot_f32(&a, &b));
        assert!(
            (got - reference).abs() <= reference.abs() * 1e-6 + 1e-6,
            "k={k}: dot_f32 gave {got}, expected {reference}"
        );
    }
}
