use super::*;

#[test]
fn decoder_workspace_keeps_one_owner_when_execution_pool_changes() {
    use crate::kernels::testutil::RecordingGovernor;
    use crate::{CpuMemoryResources, CpuWeightCacheLimits};
    use nxrt_ep_api::DevicePtrMut;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{AllocationRegistry, HolderId, HostWorkspacePool, MemoryAuthority};
    const R: usize = 3;
    const H: usize = 16;
    const I: usize = 32;
    const E: usize = 4;
    for (construction, execution, sparse) in
        [(1, 4, false), (4, 1, false), (1, 4, true), (4, 1, true)]
    {
        let constructor = rayon::ThreadPoolBuilder::new()
            .num_threads(construction)
            .build()
            .unwrap();
        let runner = rayon::ThreadPoolBuilder::new()
            .num_threads(execution)
            .build()
            .unwrap();
        let banks = R * (H + I + 2 * H) * 4;
        let peak_width = construction.max(execution);
        let decoder = (R * I + peak_width * H).max(R * H + peak_width * I) * 4;
        let bytes = with_routing_bytes(banks + decoder, R, E, 2, false);
        let books = RecordingGovernor::new_host(bytes as u64);
        let manager = AllocationRegistry::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
        let memory = DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap();
        let resources = CpuMemoryResources::new(
            memory,
            CpuWeightCacheLimits {
                dense_bytes: 0,
                expert_bytes: 0,
            },
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let cache = resources.expert_cache().clone();
        let cpu = CpuExecutionProvider::with_resources(resources).unwrap();
        let shapes = [
            Some((DataType::Float32, &[R, H][..])),
            Some((DataType::Float32, &[R, E])),
            Some((DataType::Uint8, &[E, I, H / 2])),
            Some((DataType::Float32, &[E, I, H / 16])),
            None,
            Some((DataType::Uint8, &[E, H, I / 2])),
            Some((DataType::Float32, &[E, H, I / 16])),
        ];
        let (graph, node) = model_node(
            "SelectedQuantizedExperts",
            &shapes,
            &[R, H],
            &attributes(4, 16, 2, true),
        );
        let mut kernel = constructor
            .install(|| QMoEKernel::new(graph.node(node), cache))
            .unwrap();
        let x = Owned::f32(&[R, H], &[1.; R * H]);
        let router = Owned::f32(
            &[R, E],
            if sparse {
                &[4., 4., 0., 0., 0., 0., 4., 4., 4., 0., 0., 4.]
            } else {
                &[0.; R * E]
            },
        );
        let w1 = Owned::u8(&[E, I, H / 2], &[0x99; E * I * H / 2]);
        let sc1 = Owned::f32(&[E, I, H / 16], &[1.; E * I * H / 16]);
        let w2 = Owned::u8(&[E, H, I / 2], &[0x99; E * H * I / 2]);
        let sc2 = Owned::f32(&[E, H, I / 16], &[1.; E * H * I / 16]);
        let inputs = [
            x.view(),
            router.view(),
            w1.view(),
            sc1.view(),
            TensorView::absent(DataType::Float32),
            w2.view(),
            sc2.view(),
        ];
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect::<Vec<_>>();
        let mut output = Owned::zeros_f32(&[R, H]);
        let initial = cpu
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact((bytes) as u64),
                std::mem::align_of::<(usize, f32)>(),
                WorkspaceRequirement::NONE.role(),
            )
            .unwrap();
        let identity = initial.as_ptr() as usize;
        cpu.deallocate_workspace(initial).unwrap();
        for target in [&runner, &constructor, &runner] {
            let req = {
                let kernel = &mut kernel;
                let metadata = &metadata;
                target.install(move || {
                    assert!(matches!(
                        kernel.workspace_requirement(metadata, &[])?,
                        nxrt_ep_api::WorkspacePreparation::Deferred
                    ));
                    kernel.workspace_prefix_requirement(
                        metadata,
                        DecodedProjectionPlan::for_current_pool(
                            std::num::NonZeroUsize::new(1).unwrap(),
                        ),
                    )
                })
            }
            .unwrap();
            let active_width = target.current_num_threads();
            let active_bytes = with_routing_bytes(
                banks + (R * I + active_width * H).max(R * H + active_width * I) * 4,
                R,
                E,
                2,
                false,
            );
            assert_eq!(req.capacity.minimum(), active_bytes as u64);
            for warm in 0..3 {
                let before = (books.claims(), books.releases());
                let mut backing = cpu
                    .allocate_workspace(
                        nxrt_ep_api::CapacityRange::exact((bytes) as u64),
                        req.alignment,
                        req.role(),
                    )
                    .unwrap();
                {
                    assert_eq!(
                        before,
                        (books.claims(), books.releases()),
                        "warm workspace loan calls no issuer, even when weights later decline"
                    );
                }
                assert_eq!(identity, backing.as_ptr() as usize);
                // SAFETY: this exclusive CPU allocation is Host-accessible.
                unsafe {
                    std::ptr::write_bytes(backing.as_mut_ptr(), 0xff, backing.len());
                }
                let compute_before = books.claims();
                {
                    let kernel = &mut kernel;
                    let output = &mut output;
                    let backing = &mut backing;
                    let (x, router, w1, sc1, w2, sc2) = (&x, &router, &w1, &sc1, &w2, &sc2);
                    let metadata = &metadata;
                    target
                            .install(move || {
                                let view = WorkspaceView::new(
                                    DevicePtrMut(backing.as_mut_ptr()),
                                    backing.len(),
                                );
                                let inputs = [
                                    x.view(),
                                    router.view(),
                                    w1.view(),
                                    sc1.view(),
                                    TensorView::absent(DataType::Float32),
                                    w2.view(),
                                    sc2.view(),
                                ];
                                let preparation = match warm {
                                    0 => Some(nxrt_ep_api::WorkspacePreparation::Ready(req)),
                                    1 => Some(nxrt_ep_api::WorkspacePreparation::Deferred),
                                    _ => None,
                                };
                                let queries_before = WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get);
                                kernel
                                    .workspace_requirement_for_execution(
                                        &inputs,
                                        &[output.view_mut()],
                                        metadata,
                                        &[],
                                        preparation,
                                    )?
                                    .require_ready()?;
                                assert_eq!(WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get) - queries_before,
                                    usize::from(preparation.is_none()),
                                    "Ready and Deferred memoize metadata; every dispatch still refines actual source layouts");
                                kernel.execute_in_context(
                                    &inputs,
                                    &mut [output.view_mut()],
                                    nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None),
                                )?;
                                if warm == 0 {
                                    let before = output.bytes.clone();
                                    let consumed = kernel
                                        .execute_in_context(
                                            &inputs,
                                            &mut [output.view_mut()],
                                            nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None),
                                        )
                                        .unwrap_err()
                                        .to_string();
                                    assert!(consumed.contains("absent or consumed"), "{consumed}");
                                    kernel.workspace_requirement_for_execution(
                                        &inputs,
                                        &[output.view_mut()],
                                        metadata,
                                        &[],
                                        None,
                                    )?;
                                    let mut invalid = metadata.to_vec();
                                    invalid[0].present = false;
                                    assert!(
                                        kernel
                                            .workspace_requirement_for_execution(
                                                &inputs,
                                                &[output.view_mut()],
                                                &invalid,
                                                &[],
                                                None
                                            )
                                            .is_err()
                                    );
                                    let cleared = kernel
                                        .execute_in_context(
                                            &inputs,
                                            &mut [output.view_mut()],
                                            nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None),
                                        )
                                        .unwrap_err()
                                        .to_string();
                                    assert!(cleared.contains("absent or consumed"), "{cleared}");
                                    assert_eq!(output.bytes, before);
                                }
                                Ok::<_, EpError>(())
                            })
                            .unwrap();
                }
                assert!(
                    books.claims() > compute_before,
                    "positive transient expert requests must reach the same full authority and decline"
                );
                assert!(
                    output.to_f32().iter().all(|x| *x == (H * I) as f32),
                    "warm={warm}"
                );
                let group_rows = if sparse { 2 } else { R };
                let used_decoder =
                    (group_rows * I + active_width * H).max(group_rows * H + active_width * I) * 4;
                if sparse {
                    let actual_decoder =
                        (R * I + active_width * H).max(R * H + active_width * I) * 4;
                    assert!(used_decoder < actual_decoder);
                }
                let actual_decoder = (R * I + active_width * H).max(R * H + active_width * I) * 4;
                // SAFETY: backing is live and poisoned. Routing may write its
                // own region after the active decoder, but neither unused
                // decoder values nor the retained post-plan tail may change.
                for (start, end) in [
                    (banks + used_decoder, banks + actual_decoder),
                    (active_bytes, bytes),
                ] {
                    let unused = unsafe {
                        std::slice::from_raw_parts(
                            backing.as_ptr().cast::<u8>().add(start),
                            end - start,
                        )
                    };
                    assert!(
                        unused.iter().all(|&b| b == 0xff),
                        "only actual decode and routing regions may initialize their prefixes"
                    );
                }
                let before_return = (books.claims(), books.releases());
                cpu.deallocate_workspace(backing).unwrap();
                assert_eq!(before_return, (books.claims(), books.releases()));
                assert_eq!(books.used(Tier::Host), bytes as u64);
                assert_eq!(books.oversubscribed_bytes(Tier::Host), 0);
                assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
            }
        }
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn quantized_inputs_borrow_each_contiguous_operand_independently_of_paging() {
    const EXPERTS: usize = 2;
    const OUTPUTS: usize = 3;
    const INPUTS: usize = 96;
    const BLOCK: usize = 16;
    for bits in [2, 4, 8] {
        for affine in [false, true] {
            let quantized = quantize(EXPERTS, OUTPUTS, INPUTS, bits, BLOCK, affine);
            for prefer_mmap in [false, true] {
                for strided in 0usize..8 {
                    // Prefixes exercise byte_offset; independent stride masks
                    // ensure one strided operand does not force other copies.
                    let steps: [usize; 3] = std::array::from_fn(|i| 1 + ((strided >> i) & 1));
                    let padded_u8 = |values: &[u8], step: usize| {
                        let mut data = vec![0; 1 + values.len() * step];
                        for (i, value) in values.iter().enumerate() {
                            data[1 + i * step] = *value;
                        }
                        Owned::u8(&[data.len()], &data)
                    };
                    let packed = padded_u8(&quantized.packed, steps[0]);
                    let mut scale_data = vec![0.0; 1 + quantized.scales.len() * steps[1]];
                    for (i, value) in quantized.scales.iter().enumerate() {
                        scale_data[1 + i * steps[1]] = *value;
                    }
                    let scales = Owned::f32(&[scale_data.len()], &scale_data);
                    let points = quantized
                        .zero_points
                        .as_deref()
                        .map(|data| padded_u8(data, steps[2]));
                    let blocks = INPUTS / BLOCK;
                    let packed_in = INPUTS / (8 / bits);
                    let point_width = blocks.div_ceil(8 / bits);
                    let shapes = [
                        [EXPERTS, OUTPUTS, packed_in],
                        [EXPERTS, OUTPUTS, blocks],
                        [EXPERTS, OUTPUTS, point_width],
                    ];
                    let strides: [[i64; 3]; 3] = std::array::from_fn(|i| {
                        [
                            (OUTPUTS * shapes[i][2] * steps[i]) as i64,
                            (shapes[i][2] * steps[i]) as i64,
                            steps[i] as i64,
                        ]
                    });
                    let mut packed_view = packed.view();
                    packed_view.shape = &shapes[0];
                    packed_view.strides = &strides[0];
                    packed_view.byte_offset = 1;
                    let mut scale_view = scales.view();
                    scale_view.shape = &shapes[1];
                    scale_view.strides = &strides[1];
                    scale_view.byte_offset = 4;
                    let point_view = points.as_ref().map(|points| {
                        let mut view = points.view();
                        view.shape = &shapes[2];
                        view.strides = &strides[2];
                        view.byte_offset = 1;
                        view
                    });
                    let metadata = QuantizedExpertMetadata::new(
                        "fc1",
                        &packed_view,
                        &scale_view,
                        point_view.as_ref(),
                        EXPERTS,
                        OUTPUTS,
                        INPUTS,
                        bits,
                        BLOCK,
                        prefer_mmap,
                    )
                    .unwrap();
                    let views = bank_snapshot_views(packed_view, scale_view, point_view);
                    let snapshots = InputSnapshots::new(&views).unwrap();
                    let layouts = snapshots.layouts(false).unwrap();
                    assert_eq!(
                        layouts[2].size(),
                        if steps[0] == 1 {
                            0
                        } else {
                            quantized.packed.len().div_ceil(4) * 4
                        }
                    );
                    assert_eq!(
                        layouts[3].size(),
                        if steps[1] == 1 {
                            0
                        } else {
                            quantized.scales.len() * 4
                        }
                    );
                    let mut storage = bank_snapshot_storage(&snapshots);
                    let mut lanes = storage
                        .each_mut()
                        .map(|values| ProjectionScratch::test_binding(values));
                    let values = snapshots.read(&mut lanes).unwrap();
                    let source = metadata.bind(values.bank(input_workspace::Bank::First).unwrap());
                    assert!(
                        !source.metadata.pageable,
                        "opaque storage never becomes mmap-pageable"
                    );
                    assert_eq!(
                        source.packed.as_ptr() == packed_view.data_ptr::<u8>(),
                        steps[0] == 1
                    );
                    assert_eq!(
                        source.scales.as_ptr() == scale_view.data_ptr::<f32>(),
                        steps[1] == 1
                    );
                    if steps[0] == 1 {
                        assert_eq!(source.packed.as_ptr(), packed_view.data_ptr::<u8>());
                    }
                    if steps[1] == 1 {
                        assert_eq!(source.scales.as_ptr(), scale_view.data_ptr::<f32>());
                    }
                    assert_eq!(source.packed, quantized.packed.as_slice());
                    assert_eq!(source.scales, quantized.scales.as_slice());
                    match (&source.zero_points, &point_view) {
                        (Some(data), Some(view)) => {
                            assert_eq!(data.as_ptr() == view.data_ptr::<u8>(), steps[2] == 1);
                            if steps[2] == 1 {
                                assert_eq!(data.as_ptr(), view.data_ptr::<u8>());
                            }
                            assert_eq!(*data, quantized.zero_points.as_deref().unwrap());
                        }
                        (None, None) => {}
                        _ => panic!("optional zero-point storage changed"),
                    }
                    for expert in 0..EXPERTS {
                        let range = expert * OUTPUTS * INPUTS..(expert + 1) * OUTPUTS * INPUTS;
                        assert_eq!(
                            source.dequantize_expert(expert).unwrap(),
                            quantized.dequantized[range]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn quantized_inputs_refuse_nonhost_operands_before_reading_storage() {
    let packed = Owned::u8(&[1, 1, 8], &[0; 8]);
    let scales = Owned::f32(&[1, 1, 1], &[1.0]);
    let points = Owned::u8(&[1, 1, 1], &[0]);
    for (slot, name) in ["experts_weights", "scales", "zero_points"]
        .iter()
        .enumerate()
    {
        let mut views = [packed.view(), scales.view(), points.view()];
        views[slot].device = DeviceId::cuda(0);
        let failure = QuantizedExpertMetadata::new(
            "fc1",
            &views[0],
            &views[1],
            Some(&views[2]),
            1,
            1,
            16,
            4,
            16,
            false,
        )
        .err()
        .expect("CPU cannot read a device-only operand");
        let message = failure.to_string();
        assert!(message.contains(&format!("fc1_{name}")), "{message}");
        assert!(message.contains("move this tensor to the CPU"), "{message}");
    }
}
