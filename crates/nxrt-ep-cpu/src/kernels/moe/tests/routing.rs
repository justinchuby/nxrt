use super::*;

#[test]
fn gated_row_bias_states_preserve_layouts_and_signed_zero() {
    let gate = black_box([-0.0, -2.0, 3.0]);
    let linear = black_box([1.0, 2.0, -3.0]);
    let gate_bias = black_box([0.0, 0.25, -0.5]);
    let linear_bias = black_box([0.0, -0.5, 0.75]);
    // Observe rounding at the bias boundary itself. Once inlined through
    // min/clamp, optimized activation code can fold zero expressions
    // differently from a compile-time-constant scalar oracle.
    let zero = black_box(-0.0_f32);
    assert_eq!(
        AppliedActivationBias.value(false, 0, zero).to_bits(),
        (-0.0_f32).to_bits()
    );
    for fc1 in [None, Some(&gate_bias[..])] {
        assert_eq!(
            PendingActivationBias { fc1, linear: None }
                .value(false, 0, zero)
                .to_bits(),
            0.0_f32.to_bits()
        );
    }
    for fusion in 0..=2 {
        let attributes = MoeAttributes {
            k: 1,
            activation: Activation::Swiglu,
            normalize_routing_weights: false,
            swiglu_fusion: fusion,
            activation_alpha: 1.0,
            activation_beta: 0.0,
            swiglu_limit: DEFAULT_SWIGLU_LIMIT,
        };
        let arrange = |a: &[f32], b: &[f32]| match fusion {
            0 => a.to_vec(),
            1 => a.iter().zip(b).flat_map(|(&a, &b)| [a, b]).collect(),
            _ => [a, b].concat(),
        };
        let fc1 = arrange(&gate, &linear);
        let fc3 = (fusion == 0).then_some(&linear[..]);
        let mut applied = [29.0; 3];
        gated_activation_row(
            &mut applied,
            &fc1,
            fc3,
            3,
            &attributes,
            AppliedActivationBias,
        );
        let expected = std::array::from_fn::<_, 3, _>(|i| {
            attributes.swiglu(black_box(gate[i]), black_box(linear[i]))
        });
        assert_eq!(applied.map(f32::to_bits), expected.map(f32::to_bits));
        assert_eq!(applied[0].to_bits(), (-0.0f32).to_bits());
        for biased in [false, true] {
            let fc1_bias = arrange(&gate_bias, &linear_bias);
            let mut pending = [29.0; 3];
            gated_activation_row(
                &mut pending,
                &fc1,
                fc3,
                3,
                &attributes,
                PendingActivationBias {
                    fc1: biased.then_some(fc1_bias.as_slice()),
                    linear: biased.then_some(if fusion == 0 {
                        &linear_bias[..]
                    } else {
                        fc1_bias.as_slice()
                    }),
                },
            );
            let expected = std::array::from_fn::<_, 3, _>(|i| {
                attributes.swiglu(
                    black_box(gate[i]) + if biased { black_box(gate_bias[i]) } else { 0.0 },
                    black_box(linear[i])
                        + if biased {
                            black_box(linear_bias[i])
                        } else {
                            0.0
                        },
                )
            });
            assert_eq!(pending.map(f32::to_bits), expected.map(f32::to_bits));
            assert_eq!(pending[0], 0.0);
        }
    }
}

#[test]
fn output_can_overlap_each_borrowed_source_in_both_directions() {
    let mut kernel = workspace_kernel(u64::MAX);
    kernel.attributes.activation = Activation::Silu;
    let shapes = [
        vec![3, 4],
        vec![3, 4],
        vec![4, 5, 4],
        vec![4, 5],
        vec![4, 4, 5],
        vec![4, 4],
        vec![4, 5, 4],
        vec![4, 5],
    ];
    let tensors = shapes
        .iter()
        .enumerate()
        .map(|(slot, s)| {
            Owned::f32(
                s,
                &vec![if slot == 1 { 0. } else { 1. }; s.iter().product()],
            )
        })
        .collect::<Vec<_>>();
    let inputs = tensors.iter().map(Owned::view).collect::<Vec<_>>();
    let mut reference = Owned::zeros_f32(&[3, 4]);
    kernel
        .execute_prepared(&inputs, &mut [reference.view_mut()])
        .unwrap();
    let expected = reference
        .to_f32()
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>();
    let metadata = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
        .collect::<Vec<_>>();
    let req = kernel
        .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], None)
        .unwrap()
        .require_ready()
        .unwrap();
    let mut workspace = vec![0u128; (req.capacity.minimum() as usize).div_ceil(16)];
    for slot in 0..8 {
        for shift in [-1isize, 0, 1] {
            let mut aliased = vec![-37.; tensors[slot].to_f32().len() + 2];
            let len = aliased.len();
            aliased[1..len - 1].copy_from_slice(&tensors[slot].to_f32());
            let mut views = inputs.clone();
            views[slot].data = nxrt_ep_api::DevicePtr(aliased.as_ptr().wrapping_add(1).cast());
            let mut output = reference.view_mut();
            output.data = nxrt_ep_api::DevicePtrMut(
                aliased
                    .as_mut_ptr()
                    .wrapping_add((1 + shift) as usize)
                    .cast(),
            );
            kernel
                .execute_in_context(
                    &views,
                    &mut [output],
                    nxrt_ep_api::resources::KernelExecutionContext::new(
                        Some(WorkspaceView::new(
                            nxrt_ep_api::DevicePtrMut(workspace.as_mut_ptr().cast()),
                            req.capacity.minimum() as usize,
                        )),
                        None,
                    ),
                )
                .unwrap();
            let start = (1 + shift) as usize;
            let actual = aliased[start..start + 12]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "borrowed input {slot}, shift {shift}");
        }
    }
}

#[test]
fn empty_output_validates_sources_without_reading_or_staging_them() {
    let mut kernel = workspace_kernel(u64::MAX);
    kernel.attributes.activation = Activation::Silu;
    for (rows, hidden) in [(0, 4), (3, 0)] {
        let shapes = [
            vec![rows, hidden],
            vec![rows, 4],
            vec![4, 5, hidden],
            vec![4, 5],
            vec![4, hidden, 5],
            vec![4, hidden],
            vec![4, 5, hidden],
            vec![4, 5],
        ];
        let owners = shapes
            .iter()
            .map(|s| Owned::f16(s, &vec![0.; s.iter().product()]))
            .collect::<Vec<_>>();
        let inputs = owners
            .iter()
            .map(|t| {
                let mut v = t.view();
                v.data = nxrt_ep_api::DevicePtr(std::ptr::without_provenance(4096));
                v
            })
            .collect::<Vec<_>>();
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect::<Vec<_>>();
        assert_eq!(
            kernel
                .workspace_requirement(&metadata, &[])
                .unwrap()
                .require_ready()
                .unwrap()
                .capacity
                .minimum(),
            0
        );
        assert_eq!(
            kernel
                .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], None)
                .unwrap()
                .require_ready()
                .unwrap()
                .capacity
                .minimum(),
            0
        );
        let mut y = Owned::zeros_f32(&[rows, hidden]);
        kernel
            .execute_in_context(
                &inputs,
                &mut [y.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
            )
            .unwrap();
        let mut invalid = inputs.clone();
        invalid[3].strides = &[i64::MAX, i64::MAX];
        assert!(
            kernel
                .execute_in_context(
                    &invalid,
                    &mut [y.view_mut()],
                    nxrt_ep_api::resources::KernelExecutionContext::new(None, None)
                )
                .is_err()
        );
    }
}

#[test]
fn conversion_budget_binds_before_any_floating_source_is_read() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{AllocationRegistry, HostWorkspacePool, MemoryAuthority};
    const R: usize = 3;
    const H: usize = 4;
    const I: usize = 5;
    const E: usize = 4;
    let shapes = [
        vec![R, H],
        vec![R, E],
        vec![E, I, H],
        vec![E, I],
        vec![E, H, I],
        vec![E, H],
        vec![E, I, H],
        vec![E, I],
    ];
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let mut kernel = workspace_kernel(u64::MAX);
        kernel.attributes.activation = Activation::Silu;
        let tensors = shapes
            .iter()
            .enumerate()
            .map(|(slot, shape)| {
                let values = vec![if slot == 5 { 2. } else { 0. }; shape.iter().product()];
                match dtype {
                    DataType::Float32 => Owned::f32(shape, &values),
                    DataType::Float16 => Owned::f16(shape, &values),
                    _ => Owned::bf16(shape, &values),
                }
            })
            .collect::<Vec<_>>();
        let inputs = tensors.iter().map(Owned::view).collect::<Vec<_>>();
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect::<Vec<_>>();
        let cached = kernel.workspace_requirement(&metadata, &[]).unwrap();
        assert!(matches!(
            cached,
            nxrt_ep_api::WorkspacePreparation::Deferred
        ));
        let req = kernel
            .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], Some(cached))
            .unwrap()
            .require_ready()
            .unwrap();
        let base = (R * (H.max(I) + (I + I).max(H)) + R * H) * 4;
        let copies = if dtype == DataType::Float32 {
            0
        } else {
            shapes.iter().map(|s| s.iter().product::<usize>() * 4).sum()
        };
        assert_eq!(req.capacity.minimum() as usize, base + copies);
        let mut backing = vec![91u128; (req.capacity.minimum() as usize).div_ceil(16)];
        let mut y = Owned::f32(&[R, H], &[37.; R * H]);
        for slot in 0..8 {
            let mut inaccessible = inputs.clone();
            inaccessible[slot].data = nxrt_ep_api::DevicePtr(std::ptr::without_provenance(4096));
            let short = WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                req.capacity.minimum() as usize - 1,
            );
            let error = kernel
                .execute_in_context(
                    &inaccessible,
                    &mut [y.view_mut()],
                    nxrt_ep_api::resources::KernelExecutionContext::new(Some(short), None),
                )
                .unwrap_err()
                .to_string();
            assert!(error.contains("workspace"), "slot {slot}: {error}");
            assert_eq!(y.to_f32(), [37.; R * H]);
            assert!(backing.iter().all(|v| *v == 91));
        }
        let books = RecordingGovernor::new_host(req.capacity.minimum());
        let pool = HostWorkspacePool::governed(
            &AllocationRegistry::new().unwrap(),
            std::sync::Arc::new(books.clone()),
        )
        .unwrap();
        let cpu = CpuExecutionProvider::with_resources(
            crate::CpuMemoryResources::default()
                .with_workspace_pool(pool.clone())
                .unwrap(),
        )
        .unwrap();
        let mut identity = None;
        for _ in 0..3 {
            let mut owner = cpu
                .allocate_workspace(
                    nxrt_ep_api::CapacityRange::exact((req.capacity.minimum() as usize) as u64),
                    req.alignment,
                    req.role(),
                )
                .unwrap();
            let current = owner.bound_owner().unwrap().identity();
            assert_eq!(*identity.get_or_insert(current), current);
            let full = WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(owner.as_mut_ptr()),
                req.capacity.minimum() as usize,
            );
            kernel
                .execute_in_context(
                    &inputs,
                    &mut [y.view_mut()],
                    nxrt_ep_api::resources::KernelExecutionContext::new(Some(full), None),
                )
                .unwrap();
            cpu.deallocate_workspace(owner).unwrap();
            assert_eq!(y.to_f32(), [2.; R * H]);
            assert_eq!(books.used(Tier::Host), req.capacity.minimum());
        }
        assert_eq!((books.claims(), books.releases()), (1, 0));
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        let missing = &inputs[..7];
        assert!(
            kernel
                .workspace_requirement_for_execution(missing, &[], &metadata, &[], Some(cached))
                .unwrap_err()
                .to_string()
                .contains("fc3_experts_bias")
        );
    }
}

#[test]
fn execution_workspace_bounds_cover_threshold_skew_and_pool_changes() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::DevicePtrMut;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{AllocationRegistry, HostWorkspacePool, MemoryAuthority};
    use std::sync::Arc;
    const ROWS: usize = 3;
    const H: usize = 4;
    const E: usize = 4;
    const K: usize = 2;
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let input = Owned::f32(
        &[ROWS, H],
        &[1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.],
    );
    let fc1 = Owned::f32(&[E, H, H], &[1.; E * H * H]);
    let fc2 = Owned::f32(&[E, H, H], &[1.; E * H * H]);
    // The upper bound is exactly 3*4*(4+4)=96. Test both sides,
    // plus an explicit grouped override; policy lives in the kernel.
    for threshold in [97, 96, 0] {
        let kernel = workspace_kernel(threshold);
        let bytes = ROWS * (H + H) * 4 * if threshold <= 96 { K } else { 1 } + ROWS * H * 4;
        let books = RecordingGovernor::new_host(bytes as u64);
        let manager = AllocationRegistry::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
        let cpu = CpuExecutionProvider::with_resources(
            crate::CpuMemoryResources::default()
                .with_workspace_pool(pool.clone())
                .unwrap(),
        )
        .unwrap();
        let mut counts = None;
        for router_values in [
            [4., 4., 0., 0., 0., 0., 4., 4., 4., 0., 0., 4.],
            [4., 4., 0., 0.].repeat(ROWS).try_into().unwrap(),
        ] {
            let router = Owned::f32(&[ROWS, E], &router_values);
            let inputs = [
                input.view(),
                router.view(),
                fc1.view(),
                TensorView::absent(DataType::Float32),
                fc2.view(),
            ];
            let metadata: Vec<_> = inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
                .collect();
            let req = one
                .install(|| {
                    let inputs = [
                        input.view(),
                        router.view(),
                        fc1.view(),
                        TensorView::absent(DataType::Float32),
                        fc2.view(),
                    ];
                    kernel
                        .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], None)
                        .and_then(nxrt_ep_api::WorkspaceExecutionPreparation::require_ready)
                })
                .unwrap();
            assert_eq!(req.capacity.minimum(), bytes as u64);
            let plan = RoutingPlan::build(&router_values, ROWS, E, K, true).unwrap();
            assert!(!one.install(|| use_grouped_driver(&plan, H, H, H, threshold)));
            assert_eq!(
                four.install(|| use_grouped_driver(&plan, H, H, H, threshold)),
                four.install(|| moe_worker_budget() >= 2)
                    && grouped_work_units(&plan, H, H, H) >= threshold
            );
            let mut output = Owned::f32(&[ROWS, H], &[-123.; ROWS * H]);
            let mut invalid_backing = vec![0f32; bytes / 4];
            for workspace in [
                None,
                Some(WorkspaceView::new(
                    DevicePtrMut(invalid_backing.as_mut_ptr().cast()),
                    bytes - 4,
                )),
                Some(WorkspaceView::new(
                    DevicePtrMut(
                        invalid_backing
                            .as_mut_ptr()
                            .cast::<u8>()
                            .wrapping_add(1)
                            .cast(),
                    ),
                    bytes,
                )),
            ] {
                let err = kernel
                    .execute_in_context(
                        &inputs,
                        &mut [output.view_mut()],
                        nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
                    )
                    .unwrap_err();
                assert!(err.to_string().contains("MoE execution workspace"), "{err}");
                assert_eq!(output.to_f32(), [-123.; ROWS * H]);
            }
            for pool_threads in [&one, &four, &one, &four] {
                for _ in 0..17 {
                    let mut backing = cpu
                        .allocate_workspace(
                            nxrt_ep_api::CapacityRange::exact(
                                (req.capacity.minimum() as usize) as u64,
                            ),
                            req.alignment,
                            req.role(),
                        )
                        .unwrap();
                    pool_threads
                        .install(|| {
                            let view = WorkspaceView::new(
                                DevicePtrMut(backing.as_mut_ptr()),
                                backing.len(),
                            );
                            let inputs = [
                                input.view(),
                                router.view(),
                                fc1.view(),
                                TensorView::absent(DataType::Float32),
                                fc2.view(),
                            ];
                            kernel.execute_in_context(
                                &inputs,
                                &mut [output.view_mut()],
                                nxrt_ep_api::resources::KernelExecutionContext::new(
                                    Some(view),
                                    None,
                                ),
                            )
                        })
                        .unwrap();
                    cpu.deallocate_workspace(backing).unwrap();
                    // Independent identity-weight oracle: FC2(FC1(x))=16*x.
                    assert_eq!(
                        output.to_f32(),
                        [16., 16., 16., 16., 32., 32., 32., 32., 48., 48., 48., 48.]
                    );
                    let current = (books.claims(), books.releases());
                    assert_eq!(
                        *counts.get_or_insert(current),
                        current,
                        "warm workspace must never call its issuer, including zero bytes"
                    );
                    assert_eq!(books.used(Tier::Host), bytes as u64);
                    assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
                }
            }
        }
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}
