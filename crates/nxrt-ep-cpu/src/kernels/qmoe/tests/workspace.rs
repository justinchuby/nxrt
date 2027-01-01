use super::*;

#[test]
fn expert_banks_use_one_peak_lane_without_warm_workspace_issuer_calls() {
    in_single_pool(|| {
        use crate::kernels::testutil::RecordingGovernor;
        use nxrt_ep_api::DevicePtrMut;
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{AllocationRegistry, HostWorkspacePool, MemoryAuthority};
        for rows in [1, 3] {
            const H: usize = 16;
            const E: usize = 4;
            let banks_bytes = rows * (H + H + 2 * H) * 4;
            let base = banks_bytes + (if rows > 1 { rows * H } else { 0 } + H) * 4;
            let bytes = with_routing_bytes(base, rows, E, 2, false);
            let books = RecordingGovernor::new_host(bytes as u64);
            let manager = AllocationRegistry::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
            // This isolates workspace callbacks. The kernel below explicitly uses
            // its existing local weight source; this is not a full-process cap.
            let cpu = CpuExecutionProvider::with_resources(
                crate::CpuMemoryResources::default()
                    .with_workspace_pool(pool.clone())
                    .unwrap(),
            )
            .unwrap();
            let shapes = [
                Some((DataType::Float32, &[rows, H][..])),
                Some((DataType::Float32, &[rows, E])),
                Some((DataType::Uint8, &[E, H, H])),
                Some((DataType::Float32, &[E, H, 1])),
                None,
                Some((DataType::Uint8, &[E, H, H])),
                Some((DataType::Float32, &[E, H, 1])),
            ];
            let (graph, node) = model_node(
                "SelectedQuantizedExperts",
                &shapes,
                &[rows, H],
                &attributes(8, 16, 2, true),
            );
            let kernel = test_kernel(&graph, node);
            let input = Owned::f32(&[rows, H], &pseudo_random_values(rows * H, 71));
            // Sparse, noncontiguous groups as well as a full-row skew are covered.
            let w1 = quantize(E, H, H, 8, 16, false);
            let w2 = quantize(E, H, H, 8, 16, false);
            let p1 = Owned::u8(&[E, H, H], &w1.packed);
            let p2 = Owned::u8(&[E, H, H], &w2.packed);
            let sc1 = Owned::f32(&[E, H, 1], &w1.scales);
            let sc2 = Owned::f32(&[E, H, 1], &w2.scales);
            let mut output = Owned::zeros_f32(&[rows, H]);
            for logits in [
                [4., 3., 0., -1., 0., -1., 4., 3., 4., 0., -1., 3.][..rows * E].to_vec(),
                [4., 3., 0., -1.].repeat(rows),
            ] {
                let router = Owned::f32(&[rows, E], &logits);
                let inputs = [
                    input.view(),
                    router.view(),
                    p1.view(),
                    sc1.view(),
                    TensorView::absent(DataType::Float32),
                    p2.view(),
                    sc2.view(),
                ];
                let metadata = inputs
                    .iter()
                    .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
                    .collect::<Vec<_>>();
                let preparation = kernel.workspace_requirement(&metadata, &[]).unwrap();
                assert!(matches!(
                    preparation,
                    nxrt_ep_api::WorkspacePreparation::Deferred
                ));
                let req = kernel
                    .workspace_requirement_for_execution(
                        &inputs,
                        &[output.view_mut()],
                        &metadata,
                        &[],
                        Some(preparation),
                    )
                    .unwrap()
                    .require_ready()
                    .unwrap();
                assert_eq!(
                    req.capacity.minimum(),
                    bytes as u64,
                    "serial expert groups reuse both banks, without k or E multiplication"
                );
                kernel
                    .workspace_requirement_for_execution(
                        &inputs,
                        &[output.view_mut()],
                        &metadata,
                        &[],
                        None,
                    )
                    .unwrap()
                    .require_ready()
                    .unwrap();
                let err = kernel
                    .execute(&inputs, &mut [output.view_mut()])
                    .unwrap_err();
                assert!(err.to_string().contains("QMoE expert workspace"), "{err}");
                let mut invalid_backing = vec![0f32; bytes / 4];
                for invalid in [
                    WorkspaceView::new(
                        DevicePtrMut(invalid_backing.as_mut_ptr().cast()),
                        bytes - 4,
                    ),
                    WorkspaceView::new(
                        DevicePtrMut(
                            invalid_backing
                                .as_mut_ptr()
                                .cast::<u8>()
                                .wrapping_add(1)
                                .cast(),
                        ),
                        bytes,
                    ),
                ] {
                    kernel
                        .workspace_requirement_for_execution(
                            &inputs,
                            &[output.view_mut()],
                            &metadata,
                            &[],
                            None,
                        )
                        .unwrap()
                        .require_ready()
                        .unwrap();
                    let err = kernel
                        .execute_in_context(
                            &inputs,
                            &mut [output.view_mut()],
                            nxrt_ep_api::resources::KernelExecutionContext::new(
                                Some(invalid),
                                None,
                            ),
                        )
                        .unwrap_err();
                    assert!(err.to_string().contains("QMoE expert workspace"), "{err}");
                }
                kernel
                    .execute_prepared(&inputs, &mut [output.view_mut()])
                    .unwrap();
                let expected = output.bytes.clone();
                let mut counts = None;
                for _ in 0..17 {
                    kernel
                        .workspace_requirement_for_execution(
                            &inputs,
                            &[output.view_mut()],
                            &metadata,
                            &[],
                            None,
                        )
                        .unwrap()
                        .require_ready()
                        .unwrap();
                    let mut backing = cpu
                        .allocate_workspace(
                            nxrt_ep_api::CapacityRange::exact(
                                (req.capacity.minimum() as usize) as u64,
                            ),
                            req.alignment,
                            req.role(),
                        )
                        .unwrap();
                    // SAFETY: this is the exclusively borrowed, Host-accessible
                    // allocation returned by the CPU workspace bridge.
                    unsafe {
                        std::ptr::write_bytes(backing.as_mut_ptr(), 0xff, backing.len());
                    }
                    let view =
                        WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr()), backing.len());
                    kernel
                        .execute_in_context(
                            &inputs,
                            &mut [output.view_mut()],
                            nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None),
                        )
                        .unwrap();
                    // Dense local weights must never initialize streamed-only storage.
                    // SAFETY: CPU backing is live and exclusively owned after execution.
                    let decoder_bytes = unsafe {
                        std::slice::from_raw_parts(
                            backing.as_ptr().cast::<u8>().add(banks_bytes),
                            base - banks_bytes,
                        )
                    };
                    assert!(decoder_bytes.iter().all(|b| *b == 0xff));
                    cpu.deallocate_workspace(backing).unwrap();
                    let current = (books.claims(), books.releases());
                    assert_eq!(
                        *counts.get_or_insert(current),
                        current,
                        "warm workspace checkout/compute/return must never call its issuer, including zero bytes"
                    );
                    assert_eq!(output.bytes, expected);
                    assert_eq!(books.used(Tier::Host), bytes as u64);
                    assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
                }
            }
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    });
}

#[test]
fn routing_budget_rejection_precedes_input_copies_and_can_retry() {
    let (rows, hidden, experts) = (3, 16, 4);
    let shapes = [
        Some((DataType::Float32, &[3, 16][..])),
        Some((DataType::Float32, &[3, 4])),
        Some((DataType::Uint8, &[4, 16, 16])),
        Some((DataType::Float32, &[4, 16, 1])),
        None,
        Some((DataType::Uint8, &[4, 16, 16])),
        Some((DataType::Float32, &[4, 16, 1])),
    ];
    let (graph, node) = model_node(
        "SelectedQuantizedExperts",
        &shapes,
        &[3, 16],
        &attributes(8, 16, 2, true),
    );
    let kernel = test_kernel(&graph, node);
    let x = Owned::f32(&[rows, hidden], &vec![1.; rows * hidden]);
    let router = Owned::f32(&[rows, experts], &vec![0.; rows * experts]);
    let packed = Owned::u8(
        &[experts, hidden, hidden],
        &vec![128; experts * hidden * hidden],
    );
    let scales = Owned::f32(&[experts, hidden, 1], &vec![1.; experts * hidden]);
    let original = [
        x.view(),
        router.view(),
        packed.view(),
        scales.view(),
        TensorView::absent(DataType::Float32),
        packed.view(),
        scales.view(),
    ];
    let metadata = original
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect::<Vec<_>>();
    let req = kernel
        .workspace_requirement_for_execution(&original, &[], &metadata, &[], None)
        .unwrap()
        .require_ready()
        .unwrap();
    let mut bad = original;
    bad[0].data = DevicePtr(std::ptr::without_provenance(4096));
    bad[1].data = DevicePtr(std::ptr::without_provenance(8192));
    let mut backing = vec![91u128; (req.capacity.minimum() as usize).div_ceil(16)];
    let mut y = Owned::f32(&[rows, hidden], &vec![37.; rows * hidden]);
    let short = WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
        req.capacity.minimum() as usize - 1,
    );
    assert!(
        kernel
            .execute_in_context(
                &bad,
                &mut [y.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(Some(short), None)
            )
            .unwrap_err()
            .to_string()
            .contains("QMoE expert workspace")
    );
    assert_eq!(y.to_f32(), vec![37.; rows * hidden]);
    assert!(backing.iter().all(|&b| b == 91));
    let view = WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
        req.capacity.minimum() as usize,
    );
    assert!(
        kernel
            .execute_in_context(
                &original,
                &mut [y.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None)
            )
            .unwrap_err()
            .to_string()
            .contains("absent or consumed")
    );
    kernel
        .workspace_requirement_for_execution(&original, &[], &metadata, &[], None)
        .unwrap()
        .require_ready()
        .unwrap();
    kernel
        .execute_in_context(
            &original,
            &mut [y.view_mut()],
            nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None),
        )
        .unwrap();
    assert_eq!(y.to_f32(), vec![0.; rows * hidden]);
}

#[test]
fn expert_workspace_metadata_checks_presence_geometry_dtype_and_overflow() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let kernel = overflow_test_kernel();
            let prepare = |input: TensorMetadata<'_>, fc2: TensorMetadata<'_>| {
                let mut inputs = [TensorMetadata::new(DataType::Float32, &[], false); 6];
                inputs[0] = input;
                inputs[5] = fc2;
                let preparation = kernel.workspace_requirement(&inputs, &[])?;
                let prefix = kernel.workspace_prefix_requirement(&inputs, fixed_plan(1))?;
                assert!(
                    matches!(preparation, nxrt_ep_api::WorkspacePreparation::Deferred)
                        || prefix.capacity.minimum() == 0
                );
                Ok::<_, EpError>(prefix)
            };
            let fc2 = TensorMetadata::new(DataType::Uint8, &[1, 16, 16], true);
            assert!(
                kernel
                    .workspace_requirement(&[], &[])
                    .unwrap_err()
                    .to_string()
                    .contains("input 0")
            );
            assert!(
                prepare(
                    TensorMetadata::new(DataType::Float32, &[1, 16], true),
                    TensorMetadata::new(DataType::Uint8, &[], false)
                )
                .unwrap_err()
                .to_string()
                .contains("input 5")
            );
            // Four-bit FC2's packed K=16 means I=32. FC1 cannot replace this fact.
            for shape in [
                &[2, 16][..],
                &[1, 2, 16][..],
                &[1, 16][..],
                &[1, 1, 16][..],
                &[0, 16][..],
            ] {
                let rows = shape[..shape.len() - 1].iter().product::<usize>();
                assert_eq!(
                    prepare(TensorMetadata::new(DataType::Float32, shape, true), fc2)
                        .unwrap()
                        .capacity
                        .minimum(),
                    with_routing_bytes(
                        (rows * (16 + 32 + 16)
                            + if rows == 0 {
                                0
                            } else if rows == 1 {
                                32
                            } else {
                                (rows * 32 + 16).max(rows * 16 + 32)
                            })
                            * 4,
                        rows,
                        1,
                        1,
                        false
                    ) as u64
                );
            }
            for input in [
                TensorMetadata::new(DataType::Float32, &[2, 16], false),
                TensorMetadata::new(DataType::Int8, &[2, 16], true),
                TensorMetadata::new(DataType::Float32, &[16], true),
                TensorMetadata::new(DataType::Float32, &[1, 3], true),
                TensorMetadata::new(DataType::Float32, &[usize::MAX, 16], true),
                TensorMetadata::new(DataType::Float32, &[isize::MAX as usize, 16], true),
            ] {
                assert!(prepare(input, fc2).is_err());
            }
            for fc2 in [
                TensorMetadata::new(DataType::Float32, &[1, 16, 8], true),
                TensorMetadata::new(DataType::Uint8, &[1, 16], true),
                TensorMetadata::new(DataType::Uint8, &[1, 32, 8], true),
                TensorMetadata::new(DataType::Uint8, &[1, 16, 0], true),
                TensorMetadata::new(DataType::Uint8, &[1, 16, 1], true),
                TensorMetadata::new(DataType::Uint8, &[1, 16, usize::MAX], true),
                TensorMetadata::new(DataType::Uint8, &[1, 16, isize::MAX as usize / 4], true),
            ] {
                assert!(
                    prepare(TensorMetadata::new(DataType::Float32, &[1, 16], true), fc2).is_err()
                );
            }
            // Zero hidden is not a zero-FC shortcut: FC1 can still produce bias.
            assert_eq!(
                prepare(
                    TensorMetadata::new(DataType::Float32, &[1, 0], true),
                    TensorMetadata::new(DataType::Uint8, &[1, 0, 16], true)
                )
                .unwrap()
                .capacity
                .minimum(),
                with_routing_bytes(32 * 4, 1, 1, 1, false) as u64
            );
            assert_eq!(
                prepare(
                    TensorMetadata::new(DataType::Float32, &[3, 0], true),
                    TensorMetadata::new(DataType::Uint8, &[1, 0, 16], true)
                )
                .unwrap()
                .capacity
                .minimum(),
                with_routing_bytes(2 * 3 * 32 * 4, 3, 1, 1, false) as u64
            );
        });
}
