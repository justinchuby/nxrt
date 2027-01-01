use super::*;

#[test]
fn execution_workspace_metadata_checks_empty_singleton_dtype_and_overflow() {
    let kernel = workspace_kernel(MOE_GROUPED_MIN_WORK);
    let requirement = |shape: &[usize], dtype, present| {
        kernel.workspace_requirement(
            &[
                TensorMetadata::new(dtype, shape, present),
                TensorMetadata::new(dtype, &[], false),
                TensorMetadata::new(dtype, &[], false),
                TensorMetadata::new(dtype, &[], false),
                TensorMetadata::new(dtype, &[4, 4, 4], true),
            ],
            &[],
        )
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        assert_eq!(
            requirement(&[0, 4], dtype, true)
                .unwrap()
                .require_ready()
                .unwrap()
                .capacity
                .minimum(),
            0
        );
        for shape in [&[1, 4][..], &[2, 3, 4]] {
            assert!(matches!(
                requirement(shape, dtype, true).unwrap(),
                nxrt_ep_api::WorkspacePreparation::Deferred
            ));
        }
    }
    for shape in [
        &[][..],
        &[4],
        &[1, 2, 3, 4],
        &[usize::MAX, 2, 4],
        &[2, usize::MAX],
    ] {
        assert!(
            requirement(shape, DataType::Float32, true).is_err(),
            "{shape:?}"
        );
    }
    assert!(requirement(&[3, 4], DataType::Int32, true).is_err());
    assert!(requirement(&[3, 4], DataType::Float32, false).is_err());
    assert!(
        kernel
            .workspace_requirement(&[], &[])
            .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)
            .unwrap_err()
            .to_string()
            .contains("input 0")
    );
    assert!(
        kernel
            .workspace_requirement(
                &[TensorMetadata::new(DataType::Float32, &[3, 4], true)],
                &[]
            )
            .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)
            .unwrap_err()
            .to_string()
            .contains("fc2_experts_weights")
    );
    let grouped = workspace_kernel(0);
    assert_eq!(
        grouped
            .workspace_layout(&[1, 4], 4, false, [std::alloc::Layout::new::<()>(); 8])
            .unwrap()
            .bytes(),
        80
    );
    assert!(
        grouped
            .workspace_layout(
                &[isize::MAX as usize / 8, 2],
                4,
                false,
                [std::alloc::Layout::new::<()>(); 8]
            )
            .is_err()
    );
}

#[test]
fn projection_banks_cover_gates_asymmetric_widths_and_zero_axes() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::DevicePtrMut;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{AllocationRegistry, HostWorkspacePool, MemoryAuthority};
    use std::sync::Arc;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for (hidden, inter) in [(4, 7), (11, 3), (4, 0), (0, 3)] {
        for rows in [0, 1, 3] {
            for (activation, fusion, separate) in [
                (Activation::Identity, 0, false),
                (Activation::Silu, 0, true),
                (Activation::Swiglu, 0, true),
                (Activation::Swiglu, 1, false),
                (Activation::Swiglu, 2, false),
            ] {
                for threshold in [0, u64::MAX] {
                    let attributes = MoeAttributes {
                        k: 2,
                        activation,
                        normalize_routing_weights: true,
                        swiglu_fusion: fusion,
                        activation_alpha: 1.7,
                        activation_beta: 0.2,
                        swiglu_limit: 3.0,
                    };
                    let kernel = MoEKernel {
                        attributes,
                        grouped_min_work: threshold,
                    };
                    let experts = 4;
                    let fc1_size = if fusion == 0 { inter } else { 2 * inter };
                    let x_values = ramp(rows * hidden, 11, 0.2, 0.02);
                    let router_values = [4., 4., 0., 0.].repeat(rows);
                    let w1 = ramp(experts * fc1_size * hidden, 17, 0.1, 0.01);
                    let w2 = ramp(experts * hidden * inter, 19, 0.1, 0.01);
                    let w3 = ramp(experts * inter * hidden, 23, 0.1, 0.01);
                    let b1 = ramp(experts * fc1_size, 5, 0.1, 0.01);
                    let b2 = ramp(experts * hidden, 7, 0.1, 0.01);
                    let b3 = ramp(experts * inter, 3, 0.1, 0.01);
                    let expected = reference_moe(
                        rows,
                        hidden,
                        inter,
                        experts,
                        2,
                        fc1_size,
                        &x_values,
                        &router_values,
                        &w1,
                        &w2,
                        separate.then_some(&w3),
                        Some(&b1),
                        Some(&b2),
                        separate.then_some(&b3),
                        &attributes,
                    );
                    let x = Owned::f32(&[rows, hidden], &x_values);
                    let router = Owned::f32(&[rows, experts], &router_values);
                    let w1 = Owned::f32(&[experts, fc1_size, hidden], &w1);
                    let w2 = Owned::f32(&[experts, hidden, inter], &w2);
                    let w3 = Owned::f32(&[experts, inter, hidden], &w3);
                    let b1 = Owned::f32(&[experts, fc1_size], &b1);
                    let b2 = Owned::f32(&[experts, hidden], &b2);
                    let b3 = Owned::f32(&[experts, inter], &b3);
                    let inputs = [
                        x.view(),
                        router.view(),
                        w1.view(),
                        b1.view(),
                        w2.view(),
                        b2.view(),
                        if separate {
                            w3.view()
                        } else {
                            TensorView::absent(DataType::Float32)
                        },
                        if separate {
                            b3.view()
                        } else {
                            TensorView::absent(DataType::Float32)
                        },
                    ];
                    let metadata: Vec<_> = inputs
                        .iter()
                        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
                        .collect();
                    let req = kernel
                        .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], None)
                        .unwrap()
                        .require_ready()
                        .unwrap();
                    let bound = if hidden == 0 {
                        0
                    } else {
                        rows * if threshold == 0 { 2 } else { 1 }
                    };
                    let gated = activation == Activation::Swiglu || separate;
                    let widths = if gated {
                        hidden.max(inter)
                            + (fc1_size + if separate { inter } else { 0 }).max(hidden)
                    } else {
                        hidden + inter
                    };
                    assert_eq!(
                        req.capacity.minimum(),
                        ((bound * widths + rows * hidden) * 4) as u64
                    );
                    let books = RecordingGovernor::new_host(req.capacity.minimum());
                    let manager = AllocationRegistry::new().unwrap();
                    let backing_pool =
                        HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
                    let cpu = CpuExecutionProvider::with_resources(
                        crate::CpuMemoryResources::default()
                            .with_workspace_pool(backing_pool.clone())
                            .unwrap(),
                    )
                    .unwrap();
                    let mut output = Owned::zeros_f32(&[rows, hidden]);
                    let mut callbacks = None;
                    for _ in 0..3 {
                        if req.capacity.minimum() == 0 {
                            kernel.execute(&inputs, &mut [output.view_mut()]).unwrap();
                        } else {
                            let mut backing = cpu
                                .allocate_workspace(
                                    nxrt_ep_api::CapacityRange::exact(
                                        (req.capacity.minimum() as usize) as u64,
                                    ),
                                    req.alignment,
                                    req.role(),
                                )
                                .unwrap();
                            pool.install(|| {
                                let inputs = [
                                    x.view(),
                                    router.view(),
                                    w1.view(),
                                    b1.view(),
                                    w2.view(),
                                    b2.view(),
                                    if separate {
                                        w3.view()
                                    } else {
                                        TensorView::absent(DataType::Float32)
                                    },
                                    if separate {
                                        b3.view()
                                    } else {
                                        TensorView::absent(DataType::Float32)
                                    },
                                ];
                                let workspace = WorkspaceView::new(
                                    DevicePtrMut(backing.as_mut_ptr()),
                                    backing.len(),
                                );
                                kernel.execute_in_context(
                                    &inputs,
                                    &mut [output.view_mut()],
                                    nxrt_ep_api::resources::KernelExecutionContext::new(
                                        Some(workspace),
                                        None,
                                    ),
                                )
                            })
                            .unwrap();
                            cpu.deallocate_workspace(backing).unwrap();
                        }
                        assert_close(&output.to_f32(), &expected);
                        assert_eq!(
                            *callbacks.get_or_insert((books.claims(), books.releases())),
                            (books.claims(), books.releases())
                        );
                        assert_eq!(books.used(Tier::Host), req.capacity.minimum());
                    }
                    backing_pool.trim_idle(u64::MAX).unwrap();
                    assert_eq!(books.used(Tier::Host), 0);
                    assert_eq!(manager.process_used(Tier::Host), 0);
                }
            }
        }
    }
}

#[test]
fn accumulator_preserves_strided_f32_f16_and_bf16_outputs() {
    const ROWS: usize = 3;
    const H: usize = 4;
    const E: usize = 4;
    fn tensor(dtype: DataType, shape: &[usize], values: &[f32]) -> Owned {
        match dtype {
            DataType::Float32 => Owned::f32(shape, values),
            DataType::Float16 => Owned::f16(shape, values),
            DataType::BFloat16 => Owned::bf16(shape, values),
            _ => unreachable!(),
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for threshold in [0, u64::MAX] {
            let kernel = workspace_kernel(threshold);
            let input = tensor(
                dtype,
                &[ROWS, H],
                &[1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.],
            );
            let router = tensor(dtype, &[ROWS, E], &[4., 4., 0., 0.].repeat(ROWS));
            let fc1 = tensor(dtype, &[E, H, H], &[1.; E * H * H]);
            let fc2 = tensor(dtype, &[E, H, H], &[1.; E * H * H]);
            let mut output = tensor(dtype, &[ROWS, H * 2], &[-123.; ROWS * H * 2])
                .with_view(&[ROWS, H], &[(H * 2) as i64, 2]);
            pool.install(|| {
                kernel.execute_prepared(
                    &[
                        input.view(),
                        router.view(),
                        fc1.view(),
                        TensorView::absent(dtype),
                        fc2.view(),
                    ],
                    &mut [output.view_mut()],
                )
            })
            .unwrap();
            let physical = match dtype {
                DataType::Float32 => output.to_f32(),
                DataType::Float16 => output.to_f16_as_f32(),
                DataType::BFloat16 => output.to_bf16_as_f32(),
                _ => unreachable!(),
            };
            for (index, value) in physical.into_iter().enumerate() {
                assert_eq!(
                    value,
                    if index % 2 == 0 {
                        16. * (index / (2 * H) + 1) as f32
                    } else {
                        -123.
                    },
                    "dtype={dtype:?}, offset={index}"
                );
            }
        }
    }
}

#[test]
fn accumulator_finishes_reading_input_before_writing_an_aliased_output() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    let shape = [3, 4];
    let strides = [4, 1];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let router = Owned::f32(&[3, 4], &[4., 4., 0., 0.].repeat(3));
    let fc1 = Owned::f32(&[4, 4, 4], &[1.; 64]);
    let fc2 = Owned::f32(&[4, 4, 4], &[1.; 64]);
    for threshold in [0, u64::MAX] {
        let kernel = workspace_kernel(threshold);
        let mut values: Vec<f32> = vec![1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.];
        pool.install(|| {
            let pointer = values.as_mut_ptr().cast::<std::ffi::c_void>();
            // Both views share live Host backing. The kernel stages all
            // contributions before its final write, preserving this alias.
            let input = TensorView::new(
                DevicePtr(pointer.cast_const()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let output = TensorMut::new(
                DevicePtrMut(pointer),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            kernel.execute_prepared(
                &[
                    input,
                    router.view(),
                    fc1.view(),
                    TensorView::absent(DataType::Float32),
                    fc2.view(),
                ],
                &mut [output],
            )
        })
        .unwrap();
        assert_eq!(
            values,
            [16., 16., 16., 16., 32., 32., 32., 32., 48., 48., 48., 48.]
        );
    }
}

#[test]
fn grouped_moe_matches_per_token_dense_fallback_for_eight_experts_top2() {
    const ROWS: usize = 6;
    const HIDDEN: usize = 4;
    const INTER: usize = 6;
    const EXPERTS: usize = 8;
    let shapes = [
        Some(&[ROWS, HIDDEN][..]),
        Some(&[ROWS, EXPERTS]),
        Some(&[EXPERTS, INTER, HIDDEN]),
        None,
        Some(&[EXPERTS, HIDDEN, INTER]),
    ];
    let attrs = [
        ("k", Attribute::Int(2)),
        ("activation_type", Attribute::String(b"silu".to_vec())),
        ("normalize_routing_weights", Attribute::Int(1)),
    ];
    let (graph, node) = model_node(&shapes, &[ROWS, HIDDEN], &attrs);
    let input: Vec<f32> = (0..ROWS * HIDDEN)
        .map(|index| (index as f32 * 0.17).sin())
        .collect();
    let router: Vec<f32> = (0..ROWS * EXPERTS)
        .map(|index| ((index * 7 + index / EXPERTS * 3) % 19) as f32 - 9.0)
        .collect();
    let fc1: Vec<f32> = (0..EXPERTS * INTER * HIDDEN)
        .map(|index| ((index * 11 % 23) as f32 - 11.0) * 0.03125)
        .collect();
    let fc2: Vec<f32> = (0..EXPERTS * HIDDEN * INTER)
        .map(|index| ((index * 13 % 29) as f32 - 14.0) * 0.025)
        .collect();
    let x = Owned::f32(&[ROWS, HIDDEN], &input);
    let router_tensor = Owned::f32(&[ROWS, EXPERTS], &router);
    let fc1_tensor = Owned::f32(&[EXPERTS, INTER, HIDDEN], &fc1);
    let fc2_tensor = Owned::f32(&[EXPERTS, HIDDEN, INTER], &fc2);
    let mut grouped = Owned::zeros_f32(&[ROWS, HIDDEN]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router_tensor.view(),
                fc1_tensor.view(),
                TensorView::absent(DataType::Float32),
                fc2_tensor.view(),
            ],
            &mut [grouped.view_mut()],
        )
        .unwrap();

    let attributes = MoeAttributes::from_node(graph.node(node)).unwrap();
    let mut dense = vec![0.0f32; ROWS * HIDDEN];
    for row in 0..ROWS {
        for (expert, weight) in
            reference_routing_weights(&router[row * EXPERTS..(row + 1) * EXPERTS], None, 2, true)
        {
            let expert_output = run_expert(
                &input[row * HIDDEN..(row + 1) * HIDDEN],
                &fc1[expert * INTER * HIDDEN..(expert + 1) * INTER * HIDDEN],
                None,
                &fc2[expert * HIDDEN * INTER..(expert + 1) * HIDDEN * INTER],
                None,
                None,
                None,
                INTER,
                HIDDEN,
                INTER,
                &attributes,
            );
            for feature in 0..HIDDEN {
                dense[row * HIDDEN + feature] += weight * expert_output[feature];
            }
        }
    }
    assert_close(&grouped.to_f32(), &dense);
}
