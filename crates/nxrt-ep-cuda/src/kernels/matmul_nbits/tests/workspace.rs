use super::*;

#[test]
fn bf16_constant_layout_checks_all_operands_before_device_work() {
    let empty = bf16_constant_layout(&[(0, 0)]).unwrap();
    assert_eq!(empty.bytes(), 0);
    assert!(
        empty
            .bind(None)
            .unwrap()
            .iter()
            .all(|view| view.bytes() == 0)
    );
    let layout = bf16_constant_layout(&[(0x1000, 3), (0x2000, 5)]).unwrap();
    let views = layout
        .bind(Some(WorkspaceView::new(
            DevicePtrMut(raw_ptr(0x1000)),
            layout.bytes(),
        )))
        .unwrap();
    assert_eq!(views[0].bytes(), 6);
    assert_eq!(views[1].bytes(), 10);
    assert_eq!(
        cuptr(views[1].ptr().0.cast_const()) % blas::WORKSPACE_ALIGNMENT as u64,
        0
    );
    for (consts, detail) in [
        (vec![(0, 1)], "operand 0"),
        (vec![(u64::MAX - 1, 2)], "wraps"),
        (vec![(0x1000, i32::MAX as usize + 1)], "int32"),
        (vec![(0x1000, 1); BF16_MAX_CACHED_SCALES + 1], "capacity"),
    ] {
        let message = bf16_constant_layout(&consts).unwrap_err().to_string();
        assert!(message.contains(detail), "{message}");
    }
}

#[test]
fn bf16_prepared_reads_outlive_replacement_and_cache_without_repreparing_warm_hits() {
    let cache = Bf16ConstCache::default();
    let a = [(0x1000, 0)];
    let b = [(0x2000, 0)];
    let preparations = std::cell::Cell::new(0);
    let prepare = |signature: &[_]| {
        preparations.set(preparations.get() + 1);
        empty_bf16_record(signature)
    };
    let first = cache
        .get_or_prepare(&a, false, |_| unreachable!(), || prepare(&a))
        .unwrap();
    let old = Arc::downgrade(first._record.as_ref().unwrap());
    for _ in 0..32 {
        let warm = cache
            .get_or_prepare(&a, false, |_| unreachable!(), || prepare(&a))
            .unwrap();
        assert!(Arc::ptr_eq(
            first._record.as_ref().unwrap(),
            warm._record.as_ref().unwrap()
        ));
        assert_eq!(warm.pointers, [0; BF16_MAX_CACHED_SCALES]);
    }
    assert_eq!(preparations.get(), 1);
    let second = cache
        .get_or_prepare(&b, false, |_| unreachable!(), || prepare(&b))
        .unwrap();
    assert_eq!(preparations.get(), 2);
    assert_eq!(first._record.as_ref().unwrap().signature, a);
    assert_eq!(second._record.as_ref().unwrap().signature, b);
    drop(cache);
    assert!(
        old.upgrade().is_some(),
        "consumer read must keep its exact replaced record alive"
    );
    drop(first);
    assert!(old.upgrade().is_none());
    assert_eq!(second._record.as_ref().unwrap().signature, b);
}

#[test]
fn bf16_failed_candidate_and_capture_refusal_preserve_the_previous_record() {
    let cache = Bf16ConstCache::default();
    let a = [(0x1000, 0)];
    let b = [(0x2000, 0)];
    let first = cache
        .get_or_prepare(&a, false, |_| unreachable!(), || empty_bf16_record(&a))
        .unwrap();
    let failure = cache
        .get_or_prepare(
            &b,
            false,
            |_| unreachable!(),
            || Err(error("injected preparation failure after conversion")),
        )
        .unwrap_err();
    assert!(failure.to_string().contains("after conversion"));
    assert!(Arc::ptr_eq(
        first._record.as_ref().unwrap(),
        cache.current.load().as_ref().unwrap()
    ));
    let capture_miss = cache
        .get_or_prepare(
            &b,
            true,
            |_| unreachable!(),
            || panic!("capture miss must not prepare"),
        )
        .unwrap_err();
    assert!(capture_miss.to_string().contains("eagerly warm"));
    let missing_pin = cache
        .get_or_prepare(
            &a,
            true,
            |_| Err(error("injected missing actual owner pin")),
            || panic!("warm capture cannot prepare"),
        )
        .unwrap_err();
    assert!(missing_pin.to_string().contains("actual owner pin"));
    let checks = std::cell::Cell::new(0);
    let captured = cache
        .get_or_prepare(
            &a,
            true,
            |_| {
                checks.set(checks.get() + 1);
                Ok(())
            },
            || panic!("warm capture cannot prepare"),
        )
        .unwrap();
    assert_eq!(checks.get(), 1);
    assert!(Arc::ptr_eq(
        first._record.as_ref().unwrap(),
        captured._record.as_ref().unwrap()
    ));
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
#[test]
fn bf16_constant_replacements_preserve_old_graph_contents_and_reject_unpinned_capture() {
    use half::bf16;
    use nxrt_ep_api::ExecutionProvider;
    let (provider, runtime) = crate::test_support::maybe_native_runtime()
        .expect("retained artifact test requires native CUDA provider backing");
    runtime.set_defer_eager_sync(true);
    let source_a =
        NativeDeviceAllocation::allocate_shared(&runtime, 4, nxrt_memory_api::MemoryRole::Weights)
            .unwrap();
    let source_b =
        NativeDeviceAllocation::allocate_shared(&runtime, 4, nxrt_memory_api::MemoryRole::Weights)
            .unwrap();
    let output = NativeDeviceAllocation::allocate_shared(
        &runtime,
        8,
        nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
    )
    .unwrap();
    unsafe {
        runtime
            .htod(
                as_bytes(&[bf16::from_f32(1.5), bf16::from_f32(-2.0)]),
                source_a.ptr(),
            )
            .unwrap();
        runtime
            .htod(
                as_bytes(&[bf16::from_f32(7.0), bf16::from_f32(8.0)]),
                source_b.ptr(),
            )
            .unwrap();
    }
    let a = [(source_a.ptr(), 2)];
    let b = [(source_b.ptr(), 2)];
    let cache = Bf16ConstCache::default();
    let first = cache
        .staged(&runtime, &a, runtime.is_capturing().unwrap())
        .map(|read| read.pointers)
        .unwrap();
    let first_resource = cache.device_graph_resource().unwrap();
    let counts = runtime.allocation_counts();
    let transfers = runtime.transfer_counts();
    let syncs = runtime.forced_synchronization_count();
    for _ in 0..4 {
        assert_eq!(
            cache
                .staged(&runtime, &a, runtime.is_capturing().unwrap())
                .map(|read| read.pointers)
                .unwrap(),
            first
        );
    }
    assert_eq!(runtime.allocation_counts(), counts);
    assert_eq!(runtime.transfer_counts(), transfers);
    assert_eq!(runtime.forced_synchronization_count(), syncs);
    super::super::super::cast::launch_cast_raw(
        &runtime,
        first[0],
        DataType::Float16,
        output.ptr(),
        DataType::Float32,
        2,
    )
    .unwrap();
    runtime
        .begin_graph_capture_with_resources(
            &[],
            vec![
                first_resource,
                NativeDeviceAllocation::device_graph_resource(&output),
            ],
        )
        .unwrap();
    assert_eq!(
        cache
            .staged(&runtime, &a, runtime.is_capturing().unwrap())
            .map(|read| read.pointers)
            .unwrap(),
        first
    );
    let counts = runtime.allocation_counts();
    let transfers = runtime.transfer_counts();
    let syncs = runtime.forced_synchronization_count();
    assert!(
        cache
            .staged(&runtime, &b, runtime.is_capturing().unwrap())
            .map(|read| read.pointers)
            .unwrap_err()
            .to_string()
            .contains("eagerly warm")
    );
    assert_eq!(runtime.allocation_counts(), counts);
    assert_eq!(runtime.transfer_counts(), transfers);
    assert_eq!(runtime.forced_synchronization_count(), syncs);
    assert_eq!(
        runtime.stream_capture_status().unwrap(),
        cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
    );
    super::super::super::cast::launch_cast_raw(
        &runtime,
        first[0],
        DataType::Float16,
        output.ptr(),
        DataType::Float32,
        2,
    )
    .unwrap();
    runtime.end_graph_capture().unwrap();

    let replacement_syncs = runtime.forced_synchronization_count();
    #[cfg(feature = "gpu-tests")]
    {
        runtime.fail_warm_transaction_at_for_test(1);
        assert!(
            cache
                .staged(&runtime, &b, runtime.is_capturing().unwrap())
                .map(|read| read.pointers)
                .unwrap_err()
                .to_string()
                .contains("injected staged warm-cache failure")
        );
    }
    assert_eq!(
        cache
            .staged(&runtime, &a, runtime.is_capturing().unwrap())
            .map(|read| read.pointers)
            .unwrap(),
        first,
        "failed replacement preserves the previous signature and owner"
    );
    let mut original = [f16::ZERO; 2];
    unsafe {
        runtime.dtoh(as_bytes_mut(&mut original), first[0]).unwrap();
    }
    assert_eq!(original, [f16::from_f32(1.5), f16::from_f32(-2.0)]);
    let second = cache
        .staged(&runtime, &b, runtime.is_capturing().unwrap())
        .map(|read| read.pointers)
        .unwrap();
    assert_ne!(
        first[0], second[0],
        "equal-size replacement cannot rewrite a graph-retained artifact"
    );
    assert_eq!(
        runtime.forced_synchronization_count(),
        replacement_syncs,
        "distinct immutable native owners must retire through the queue without a global reader drain"
    );
    let mut replacement = [f16::ZERO; 2];
    unsafe {
        runtime
            .dtoh(as_bytes_mut(&mut replacement), second[0])
            .unwrap();
    }
    assert_eq!(replacement, [f16::from_f32(7.0), f16::from_f32(8.0)]);
    runtime.replay_graph().unwrap();
    let mut actual = [0f32; 2];
    unsafe {
        runtime
            .dtoh(as_bytes_mut(&mut actual), output.ptr())
            .unwrap();
    }
    assert_eq!(
        actual,
        [1.5, -2.0],
        "old graph must keep reading its original immutable constants"
    );

    let exclusion = nxrt_cuda_memory::capture_gate::CaptureExclusion::acquire();
    runtime
        .stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    let counts = runtime.allocation_counts();
    let transfers = runtime.transfer_counts();
    assert!(
        cache
            .staged(&runtime, &b, runtime.is_capturing().unwrap())
            .map(|read| read.pointers)
            .unwrap_err()
            .to_string()
            .contains("capture"),
        "raw capture cannot use an unregistered warm owner"
    );
    assert!(
        cache
            .staged(&runtime, &a, runtime.is_capturing().unwrap())
            .map(|read| read.pointers)
            .unwrap_err()
            .to_string()
            .contains("eagerly warm")
    );
    assert_eq!(runtime.allocation_counts(), counts);
    assert_eq!(runtime.transfer_counts(), transfers);
    assert_eq!(
        runtime.stream_capture_status().unwrap(),
        cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
    );
    runtime.test_end_unregistered_graph_capture().unwrap();
    drop(exclusion);
    runtime.reset_graph().unwrap();
    // A read handle itself must keep B alive after replacement and cache
    // destruction, even without a graph pin for B.
    let held_b = cache.staged(&runtime, &b, false).unwrap();
    let b_owner = Arc::downgrade(
        held_b
            ._record
            .as_ref()
            .unwrap()
            .allocation
            .as_ref()
            .unwrap(),
    );
    cache.staged(&runtime, &a, false).unwrap();
    drop(cache);
    assert!(b_owner.upgrade().is_some());
    super::super::super::cast::launch_cast_raw(
        &runtime,
        held_b.pointers[0],
        DataType::Float16,
        output.ptr(),
        DataType::Float32,
        2,
    )
    .unwrap();
    unsafe {
        runtime
            .dtoh(as_bytes_mut(&mut actual), output.ptr())
            .unwrap();
    }
    assert_eq!(
        actual,
        [7.0, 8.0],
        "consumer must retain the exact borrowed record"
    );
    drop(held_b);
    assert!(b_owner.upgrade().is_none());
    provider.wait_for_deferred_releases().unwrap();
    let empty = Bf16ConstCache::default();
    let counts = runtime.allocation_counts();
    assert_eq!(
        empty
            .staged(&runtime, &[(0, 0)], runtime.is_capturing().unwrap())
            .map(|read| read.pointers)
            .unwrap(),
        [0; BF16_MAX_CACHED_SCALES]
    );
    assert!(empty.device_graph_resource().is_none());
    assert_eq!(runtime.allocation_counts(), counts);
}

#[test]
fn half_accelerator_regions_are_checked_and_charge_one_serial_weight() {
    for (m, k, n, split, weight) in [
        (16, 1024, 256, 8, true),
        (64, 512, 128, 1, true),
        (16, 1024, 256, 8, false),
        (0, 0, 0, 1, false),
    ] {
        let [partials, dequant] = accelerator_regions(m, k, n, split, weight).unwrap();
        assert_eq!(
            partials.size(),
            if split > 1 { split * m * n * 4 } else { 0 }
        );
        assert_eq!(dequant.size(), if weight { k * n * 2 } else { 0 });
    }
    for geometry in [(usize::MAX, 1, 2, 8, false), (1, usize::MAX, 2, 1, true)] {
        assert!(
            accelerator_regions(geometry.0, geometry.1, geometry.2, geometry.3, geometry.4)
                .unwrap_err()
                .to_string()
                .contains("overflows")
        );
    }
    // Inactive paths must not multiply irrelevant dimensions.
    assert!(accelerator_regions(usize::MAX, usize::MAX, usize::MAX, 1, false).is_ok());
}

#[test]
fn half_composite_binds_all_live_regions_before_any_launch() {
    let empty = std::alloc::Layout::new::<()>();
    let region =
        |bytes| std::alloc::Layout::from_size_align(bytes, blas::WORKSPACE_ALIGNMENT).unwrap();
    let inputs = [TensorMetadata::new(DataType::Float16, &[16, 32], true)];
    let layout = MatMulNBitsWorkspaceLayout::new(
        [region(1024), region(2048), region(96)],
        &inputs,
        &[],
        true,
        0,
        empty,
        accelerator_regions(16, 32, 64, 4, true).unwrap(),
    )
    .unwrap();
    let view = WorkspaceView::new(DevicePtrMut(0x10000usize as *mut _), layout.bytes());
    let binding = layout.bind(Some(view)).unwrap();
    let parts = binding.prefill;
    let regions = [
        parts.normalized,
        parts.gate,
        parts.blas.unwrap(),
        parts.partials,
        parts.dequantized,
    ];
    for pair in regions.windows(2) {
        assert!(pair[0].ptr().0 as usize + pair[0].bytes() <= pair[1].ptr().0 as usize);
    }
    assert_eq!(binding.used.unwrap().bytes(), layout.bytes());
    assert_eq!(parts.dequantized.bytes(), 32 * 64 * 2);
    assert_eq!(parts.partials.bytes(), 4 * 16 * 64 * 4);
    for bad in [
        None,
        Some(WorkspaceView::new(view.ptr(), view.bytes() - 1)),
        Some(WorkspaceView::new(
            DevicePtrMut(0x10001usize as *mut _),
            view.bytes(),
        )),
    ] {
        assert!(layout.bind(bad).is_err());
    }
    assert!(
        caller_region_pointer(
            parts.dequantized,
            parts.dequantized.bytes() + 1,
            "dequantized half weight"
        )
        .unwrap_err()
        .to_string()
        .contains("prepare the complete MatMulNBits")
    );
}

#[test]
fn accuracy4_workspace_prefix_contains_padded_activation_and_disjoint_scales() {
    let geometry = Accuracy4Geometry::new(45, 32).unwrap();
    assert_eq!(geometry.padded_k, 64);
    assert_eq!(geometry.layout.bytes(), 72);
    let inputs = [TensorMetadata::new(DataType::Float32, &[1, 45], true)];
    let empty = std::alloc::Layout::from_size_align(0, blas::WORKSPACE_ALIGNMENT).unwrap();
    let composite = MatMulNBitsWorkspaceLayout::new(
        [empty; 3],
        &inputs,
        &[],
        false,
        0,
        geometry.allocation_layout().unwrap(),
        [std::alloc::Layout::new::<()>(); 2],
    )
    .unwrap();
    assert_eq!(composite.bytes(), 256);
    #[repr(align(256))]
    struct Backing([u8; 256]);
    let mut backing = Backing([0; 256]);
    let view = WorkspaceView::new(
        DevicePtrMut(backing.0.as_mut_ptr().cast()),
        composite.bytes(),
    );
    let (scratch, used) = geometry.bind(Some(view)).unwrap();
    assert_eq!(scratch.padded_k, 64);
    assert_eq!(scratch.activation_scale - scratch.quantized_activation, 64);
    assert_eq!(used.bytes(), 72);
    let [activation, scales] = geometry.layout.bind(Some(view)).unwrap();
    assert_eq!((activation.bytes(), scales.bytes()), (64, 8));
    assert_eq!(
        scales.ptr().0 as usize + scales.bytes(),
        used.ptr().0 as usize + used.bytes()
    );
    assert!(composite.bind(Some(view)).unwrap().prefill.blas.is_none());
    assert_eq!(
        blas::governed_workspace_requirement(composite.bytes()).lifetime,
        nxrt_ep_api::WorkspaceLifetime::SessionPersistent
    );
}

#[test]
fn accuracy4_workspace_rejects_invalid_geometry_and_backing() {
    for (k, block, context) in [
        (0, 32, "positive"),
        (32, 0, "positive"),
        (usize::MAX, 32, "overflows"),
        (i32::MAX as usize, 32, "exceeds i32"),
    ] {
        assert!(
            Accuracy4Geometry::new(k, block)
                .err()
                .unwrap()
                .to_string()
                .contains(context)
        );
    }
    let geometry = Accuracy4Geometry::new(45, 32).unwrap();
    for view in [
        None,
        Some(WorkspaceView::new(DevicePtrMut(256usize as *mut _), 71)),
        Some(WorkspaceView::new(DevicePtrMut(257usize as *mut _), 72)),
        Some(WorkspaceView::new(
            DevicePtrMut((usize::MAX - 3) as *mut _),
            72,
        )),
    ] {
        let cause = geometry.bind(view).err().unwrap().to_string();
        assert!(
            cause.contains("prepare the complete MatMulNBits requirement"),
            "{cause}"
        );
    }
}

#[test]
fn accuracy4_workspace_is_exclusive_to_the_quantized_decode_route() {
    for m in [0, 1, 2] {
        for bits in [4, 8] {
            for accuracy in [0, 4] {
                for block in [16, 32, 128] {
                    for grouped in [false, true] {
                        for rounded in [false, true] {
                            let route =
                                f32_matmul_route(m, bits, accuracy, block, grouped, rounded);
                            assert_eq!(
                                route == F32MatMulRoute::QuantizedGemv,
                                m == 1
                                    && bits == 4
                                    && accuracy == 4
                                    && block == 32
                                    && !grouped
                                    && !rounded
                            );
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        f32_matmul_route(2, 4, 4, 32, false, false),
        F32MatMulRoute::Accuracy4,
        "multi-row tiled GEMM quantizes internally"
    );
}

#[test]
fn f32_dequant_route_keeps_grouped_decode_and_empty_work_explicit() {
    for bits in [4, 8] {
        for accuracy in [0, 4] {
            for block in [16, 32, 128] {
                for grouped in [false, true] {
                    assert_eq!(
                        f32_matmul_route(0, bits, accuracy, block, grouped, false),
                        F32MatMulRoute::Empty
                    );
                    assert_eq!(
                        f32_matmul_route(1, bits, accuracy, block, grouped, false),
                        if grouped {
                            F32MatMulRoute::Dequant
                        } else if bits == 4 && accuracy == 4 && block == 32 {
                            F32MatMulRoute::QuantizedGemv
                        } else {
                            F32MatMulRoute::Gemv
                        }
                    );
                    assert_eq!(
                        f32_matmul_route(2, bits, accuracy, block, grouped, false),
                        if bits == 4 && accuracy == 4 && block == 32 && !grouped {
                            F32MatMulRoute::Accuracy4
                        } else {
                            F32MatMulRoute::Dequant
                        }
                    );
                }
            }
        }
    }
}

#[test]
fn f32_dequant_weight_and_blas_share_one_nonoverlapping_requirement() {
    let geometry = F32DequantGeometry::new(2, 3, 5).unwrap();
    assert_eq!(geometry.weight.size(), 60);
    let empty = std::alloc::Layout::from_size_align(0, blas::WORKSPACE_ALIGNMENT).unwrap();
    let inputs = [TensorMetadata::new(DataType::Float32, &[2, 3], true)];
    #[repr(align(256))]
    struct Backing([u8; 1024]);
    let mut backing = Backing([0; 1024]);
    for blas_bytes in [0, 96] {
        let layout = MatMulNBitsWorkspaceLayout::new(
            [
                empty,
                empty,
                std::alloc::Layout::from_size_align(blas_bytes, blas::WORKSPACE_ALIGNMENT).unwrap(),
            ],
            &inputs,
            &[],
            false,
            0,
            geometry.weight,
            [std::alloc::Layout::new::<()>(); 2],
        )
        .unwrap();
        assert!(layout.bytes() >= geometry.weight.size() + blas_bytes);
        assert_eq!(
            blas::governed_workspace_requirement(layout.bytes()).lifetime,
            nxrt_ep_api::WorkspaceLifetime::SessionPersistent
        );
        let view = WorkspaceView::new(DevicePtrMut(backing.0.as_mut_ptr().cast()), layout.bytes());
        let (weight, tail) = geometry.bind(Some(view)).unwrap();
        assert_eq!(weight.bytes(), 60);
        assert_eq!(weight.ptr().0, view.ptr().0);
        let exact_blas = layout.bind(Some(view)).unwrap().prefill.blas;
        if blas_bytes == 0 {
            assert!(tail.is_none());
            assert!(exact_blas.is_none());
        } else {
            let tail = tail.unwrap();
            assert_eq!(tail.ptr().0, exact_blas.unwrap().ptr().0);
            assert!(tail.bytes() >= blas_bytes);
            assert!(weight.ptr().0 as usize + weight.bytes() <= tail.ptr().0 as usize);
            assert_eq!(
                tail.ptr().0 as usize + tail.bytes(),
                view.ptr().0 as usize + view.bytes()
            );
        }
    }
}

#[test]
fn f32_dequant_checks_each_matrix_and_rejects_invalid_backing() {
    for (m, k, n, context) in [
        (0, 1, 1, "nonzero"),
        (1, 0, 1, "nonzero"),
        (1, 1, 0, "nonzero"),
        (usize::MAX, 2, 1, "activation"),
        (2, 1, usize::MAX / 2 + 1, "output"),
        (1, usize::MAX / 16, 5, "dequantized weight"),
    ] {
        let message = F32DequantGeometry::new(m, k, n).err().unwrap().to_string();
        assert!(message.contains(context), "{message}");
    }
    let geometry = F32DequantGeometry::new(2, 3, 5).unwrap();
    for view in [
        None,
        Some(WorkspaceView::new(DevicePtrMut(256usize as *mut _), 255)),
        Some(WorkspaceView::new(DevicePtrMut(257usize as *mut _), 512)),
        Some(WorkspaceView::new(
            DevicePtrMut((usize::MAX - 255) as *mut _),
            512,
        )),
        Some(WorkspaceView::new(
            DevicePtrMut(256usize as *mut _),
            usize::MAX,
        )),
    ] {
        let message = geometry.bind(view).err().unwrap().to_string();
        assert!(
            message.contains("workspace") || message.contains("backing"),
            "{message}"
        );
    }
}

#[test]
fn bf16_workspace_staging_preserves_optional_slots_and_excludes_constant_scales() {
    let inputs = [
        TensorMetadata::new(DataType::BFloat16, &[1, 16], true),
        TensorMetadata::new(DataType::Uint8, &[8, 1, 16], true),
        TensorMetadata::new(DataType::BFloat16, &[8, 1], true),
        TensorMetadata::new(DataType::Uint8, &[8, 1, 16], true),
        TensorMetadata::new(DataType::BFloat16, &[8, 1], true),
        TensorMetadata::new(DataType::BFloat16, &[], false),
        TensorMetadata::new(DataType::BFloat16, &[], true),
    ];
    let prefill = MatMulPrefillGeometry {
        dtype: DataType::BFloat16,
        m: 1,
        k: 16,
        n: 8,
        gate_up: true,
        rmsnorm: false,
        decomposed_silu: false,
    }
    .regions(8, 0)
    .unwrap();
    let mut facts = [false; MATMUL_MAX_INPUTS];
    facts[2] = true;
    let layout = MatMulNBitsWorkspaceLayout::new(
        prefill,
        &inputs,
        &facts,
        true,
        8,
        std::alloc::Layout::new::<()>(),
        [std::alloc::Layout::new::<()>(); 2],
    )
    .unwrap();
    assert_eq!(layout.bytes(), 784);
    #[repr(align(256))]
    struct Backing([u8; 1280]);
    let mut backing = Backing([0; 1280]);
    let view = WorkspaceView::new(DevicePtrMut(backing.0.as_mut_ptr().cast()), 1280);
    let parts = layout.bind(Some(view)).unwrap();
    assert_eq!(parts.inputs[0].unwrap().bytes(), 32);
    assert!(parts.inputs[2].is_none());
    assert_eq!(parts.inputs[4].unwrap().bytes(), 16);
    assert!(
        parts.inputs[5].is_none(),
        "absent BF16 scalar must not become a cast target"
    );
    assert_eq!(
        parts.inputs[6].unwrap().bytes(),
        2,
        "present scalar still converts"
    );
    assert_eq!(parts.result.unwrap().bytes(), 16);
    assert_eq!(parts.used.unwrap().bytes(), layout.bytes());
    let start = view.ptr().0 as usize;
    assert_eq!(parts.inputs[4].unwrap().ptr().0 as usize - start, 256);
    assert_eq!(parts.inputs[6].unwrap().ptr().0 as usize - start, 512);
    assert_eq!(parts.result.unwrap().ptr().0 as usize - start, 768);
    assert!(layout.bind(None).is_err());
    assert!(
        layout
            .bind(Some(WorkspaceView::new(view.ptr(), layout.bytes() - 1)))
            .is_err()
    );
    assert!(
        layout
            .bind(Some(WorkspaceView::new(
                DevicePtrMut(backing.0.as_mut_ptr().wrapping_add(1).cast()),
                layout.bytes()
            )))
            .is_err()
    );
    facts[2] = false;
    facts[4] = true;
    let mixed = MatMulNBitsWorkspaceLayout::new(
        prefill,
        &inputs,
        &facts,
        true,
        8,
        std::alloc::Layout::new::<()>(),
        [std::alloc::Layout::new::<()>(); 2],
    )
    .unwrap();
    let parts = mixed.bind(Some(view)).unwrap();
    assert!(parts.inputs[2].is_some());
    assert!(parts.inputs[4].is_none());
}

#[test]
fn bf16_workspace_staging_coexists_with_prefill_and_rejects_overflow() {
    let geometry = MatMulPrefillGeometry {
        dtype: DataType::BFloat16,
        m: 9,
        k: 16,
        n: 24,
        gate_up: true,
        rmsnorm: true,
        decomposed_silu: false,
    };
    let inputs = [
        TensorMetadata::new(DataType::BFloat16, &[9, 16], true),
        TensorMetadata::new(DataType::Uint8, &[24, 1, 16], true),
        TensorMetadata::new(DataType::BFloat16, &[24, 1], true),
    ];
    let layout = MatMulNBitsWorkspaceLayout::new(
        geometry.regions(8, 96).unwrap(),
        &inputs,
        &[false; 8],
        true,
        9 * 24,
        std::alloc::Layout::new::<()>(),
        [std::alloc::Layout::new::<()>(); 2],
    )
    .unwrap();
    #[repr(align(256))]
    struct Backing([u8; 4096]);
    let mut backing = Backing([0; 4096]);
    let parts = layout
        .bind(Some(WorkspaceView::new(
            DevicePtrMut(backing.0.as_mut_ptr().cast()),
            4096,
        )))
        .unwrap();
    let mut regions = vec![
        parts.prefill.normalized,
        parts.prefill.gate,
        parts.prefill.blas.unwrap(),
    ];
    regions.extend(parts.inputs.into_iter().flatten());
    regions.push(parts.result.unwrap());
    for pair in regions.windows(2) {
        assert!(pair[0].ptr().0 as usize + pair[0].bytes() <= pair[1].ptr().0 as usize);
    }
    assert_eq!(parts.prefill.blas.unwrap().bytes(), 96);
    let empty = MatMulPrefillGeometry {
        dtype: DataType::Float16,
        m: 1,
        ..geometry
    }
    .regions(8, 0)
    .unwrap();
    assert_eq!(
        MatMulNBitsWorkspaceLayout::new(
            empty,
            &[TensorMetadata::new(DataType::Float16, &[1, 16], true)],
            &[],
            false,
            24,
            std::alloc::Layout::new::<()>(),
            [std::alloc::Layout::new::<()>(); 2],
        )
        .unwrap()
        .bytes(),
        0
    );
    assert!(
        MatMulNBitsWorkspaceLayout::new(
            empty,
            &[TensorMetadata::new(
                DataType::BFloat16,
                &[usize::MAX, 2],
                true
            )],
            &[],
            false,
            24,
            std::alloc::Layout::new::<()>(),
            [std::alloc::Layout::new::<()>(); 2],
        )
        .is_err()
    );
    assert!(
        MatMulNBitsWorkspaceLayout::new(
            empty,
            &[TensorMetadata::new(DataType::BFloat16, &[1], true)],
            &[],
            false,
            usize::MAX,
            std::alloc::Layout::new::<()>(),
            [std::alloc::Layout::new::<()>(); 2],
        )
        .is_err()
    );
    assert_eq!(
        checked_staging_elements(&[usize::MAX, usize::MAX, 0]).unwrap(),
        0
    );
}

#[test]
fn prefill_workspace_regions_cover_fallbacks_without_charging_decode() {
    let base = MatMulPrefillGeometry {
        dtype: DataType::Float16,
        m: 9,
        k: 16,
        n: 24,
        gate_up: true,
        rmsnorm: true,
        decomposed_silu: false,
    };
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let geometry = MatMulPrefillGeometry { dtype, ..base };
        let layout = geometry.layout(8, 96).unwrap();
        assert_eq!(layout.bytes(), 1120);
        #[repr(align(256))]
        struct Backing([u8; 1280]);
        let mut backing = Backing([0; 1280]);
        let view = WorkspaceView::new(DevicePtrMut(backing.0.as_mut_ptr().cast()), 1280);
        let [normalized, gate, blas] = layout.bind(Some(view)).unwrap();
        assert_eq!(
            [normalized.bytes(), gate.bytes(), blas.bytes()],
            [288, 432, 96]
        );
        let start = view.ptr().0 as usize;
        assert_eq!(gate.ptr().0 as usize - start, 512);
        assert_eq!(blas.ptr().0 as usize - start, 1024);
        assert!(layout.bind(None).is_err());
        assert!(
            layout
                .bind(Some(WorkspaceView::new(view.ptr(), layout.bytes() - 1)))
                .is_err()
        );
        assert!(
            layout
                .bind(Some(WorkspaceView::new(
                    DevicePtrMut(backing.0.as_mut_ptr().wrapping_add(1).cast()),
                    layout.bytes()
                )))
                .is_err()
        );
        for m in [0, 1, 2, 8] {
            let layout = MatMulPrefillGeometry { m, ..geometry }
                .layout(8, 0)
                .unwrap();
            assert_eq!(
                layout.bytes(),
                0,
                "M={m} should not reserve prefill scratch"
            );
            assert!(layout.bind(None).is_ok());
        }
        // Plain gate/up has no row-loop equivalent; small M still needs gate output.
        let layout = MatMulPrefillGeometry {
            m: 2,
            rmsnorm: false,
            ..geometry
        }
        .layout(8, 0)
        .unwrap();
        assert_eq!(layout.bytes(), 256);
        // A row stride not aligned for vector loads must fund the prefill fallback.
        let layout = MatMulPrefillGeometry {
            m: 2,
            k: 15,
            ..geometry
        }
        .layout(8, 0)
        .unwrap();
        assert!(layout.bytes() > 0);
        let layout = MatMulPrefillGeometry {
            gate_up: false,
            ..geometry
        }
        .layout(8, 0)
        .unwrap();
        assert_eq!(layout.bytes(), 512);
    }
    let f32_layout = MatMulPrefillGeometry {
        dtype: DataType::Float32,
        ..base
    }
    .layout(8, 96)
    .unwrap();
    assert_eq!(
        f32_layout.bytes(),
        96,
        "f32 BLAS layout retains offset zero"
    );
    assert!(
        MatMulPrefillGeometry {
            m: usize::MAX,
            ..base
        }
        .layout(8, 0)
        .is_err()
    );
    assert!(base.layout(8, isize::MAX as usize).is_err());
    assert_eq!(
        checked_matmul_rows(&[usize::MAX, usize::MAX, 0, 16]).unwrap(),
        0
    );
    assert!(checked_matmul_rows(&[usize::MAX, 2, 16]).is_err());
}

#[test]
fn prefill_workspace_row_loop_classification_is_shared_with_execution() {
    for limit in [1, 8, 32] {
        for m in [0, 1, 2, 8, 9, 33] {
            for k in [15, 16, 24] {
                for gate_up in [false, true] {
                    for rmsnorm in [false, true] {
                        for decomposed_silu in [false, true] {
                            let looped =
                                f16_decode_row_loop(m, k, gate_up, rmsnorm, decomposed_silu, limit);
                            assert_eq!(
                                looped,
                                m > 1
                                    && m <= limit
                                    && k % 8 == 0
                                    && if gate_up { rmsnorm } else { !decomposed_silu }
                            );
                            let geometry = MatMulPrefillGeometry {
                                dtype: DataType::Float16,
                                m,
                                k,
                                n: 7,
                                gate_up,
                                rmsnorm,
                                decomposed_silu,
                            };
                            let layout = geometry.layout(limit, 0).unwrap();
                            if m <= 1 || looped || (!gate_up && !rmsnorm) {
                                assert_eq!(layout.bytes(), 0);
                            } else {
                                assert!(layout.bytes() > 0);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
#[test]
fn prefill_workspace_empty_half_routes_preserve_output_canary() {
    let (_provider, runtime) = runtime().expect("empty prefill regression requires CUDA");
    runtime
        .require_nvrtc_half_headers("empty prefill regression")
        .unwrap();
    let (k, n, block_size) = (128usize, 8usize, 32usize);
    let blocks = k / block_size;
    let a_dev = runtime.alloc_raw(k * 2).unwrap();
    let b_dev = runtime.alloc_raw(n * blocks * block_size / 2).unwrap();
    let scales_dev = runtime.alloc_raw(n * blocks * 2).unwrap();
    let gamma_dev = runtime.alloc_raw(k * 2).unwrap();
    let y_dev = runtime.alloc_raw(n * 2).unwrap();
    let a_shape = [0, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, blocks, block_size / 2];
    let b_strides = [(blocks * block_size / 2) as i64, (block_size / 2) as i64, 1];
    let scale_shape = [n, blocks];
    let scale_strides = [blocks as i64, 1];
    let gamma_shape = [k];
    let gamma_strides = [1];
    let y_shape = [0, n];
    let y_strides = [n as i64, 1];
    let device = DeviceId::cuda(0);
    let canary = vec![0x5a5au16; n];
    unsafe {
        runtime
            .htod(&vec![0x99; n * blocks * block_size / 2], b_dev)
            .unwrap();
    }
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let one = if dtype == DataType::Float16 {
            half::f16::ONE.to_bits()
        } else {
            half::bf16::ONE.to_bits()
        };
        unsafe {
            runtime.htod(as_bytes(&vec![one; k]), a_dev).unwrap();
            runtime
                .htod(as_bytes(&vec![one; n * blocks]), scales_dev)
                .unwrap();
            runtime.htod(as_bytes(&vec![one; k]), gamma_dev).unwrap();
        }
        for gate_up in [false, true] {
            for rmsnorm in [false, true] {
                let kernel = MatMulNBitsKernel {
                    runtime: runtime.clone(),
                    k,
                    n,
                    bits: 4,
                    block_size,
                    accuracy_level: 0,

                    round_affine_weights: false,
                    marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
                    constant_inputs: [false; 8],
                    interleaved_weight: arc_swap::ArcSwapOption::empty(),
                    fold_bias_post_round: false,
                    gate_up_swiglu: gate_up,
                    decomposed_silu: false,
                    rmsnorm_prologue: rmsnorm,
                    rmsnorm_epsilon: 1e-5,
                    last_call_capture_safe: AtomicBool::new(false),
                    bf16_const_cache: Bf16ConstCache::default(),
                };
                let weight = TensorView::new(
                    device_ptr(b_dev),
                    DataType::Uint8,
                    &b_shape,
                    &b_strides,
                    device,
                );
                let scales = TensorView::new(
                    device_ptr(scales_dev),
                    dtype,
                    &scale_shape,
                    &scale_strides,
                    device,
                );
                let gamma = TensorView::new(
                    device_ptr(gamma_dev),
                    dtype,
                    &gamma_shape,
                    &gamma_strides,
                    device,
                );
                let mut inputs = vec![
                    TensorView::new(device_ptr(a_dev), dtype, &a_shape, &a_strides, device),
                    weight,
                    scales,
                ];
                if gate_up {
                    inputs.extend([weight, scales]);
                } else if rmsnorm {
                    inputs.extend([
                        TensorView::absent(DataType::Uint8),
                        TensorView::absent(DataType::Int32),
                        TensorView::absent(dtype),
                    ]);
                }
                if rmsnorm {
                    inputs.push(gamma);
                }
                unsafe {
                    runtime.htod(as_bytes(&canary), y_dev).unwrap();
                }
                let mut outputs = [TensorMut::new(
                    device_ptr_mut(y_dev),
                    dtype,
                    &y_shape,
                    &y_strides,
                    device,
                )];
                run_with_prepared_workspace(&kernel, &inputs, &mut outputs).unwrap();
                runtime.synchronize().unwrap();
                let mut got = vec![0u16; n];
                unsafe {
                    runtime.dtoh(as_bytes_mut(&mut got), y_dev).unwrap();
                }
                assert_eq!(
                    got, canary,
                    "empty output was written: {dtype:?}, gate={gate_up}, norm={rmsnorm}"
                );
            }
        }
    }
    unsafe {
        for ptr in [a_dev, b_dev, scales_dev, gamma_dev, y_dev] {
            runtime.free_raw(ptr).unwrap();
        }
    }
}

#[test]
fn bf16_scale_cache_requires_exact_constant_proof_and_operand_role() {
    for fused in [false, true] {
        for index in 0..10 {
            assert!(!bf16_scale_input_is_cacheable(
                &[],
                fused,
                index,
                DataType::BFloat16
            ));
            assert!(!bf16_scale_input_is_cacheable(
                &[false; 8],
                fused,
                index,
                DataType::BFloat16
            ));
            let eligible = index == 2 || (fused && index == 4);
            assert_eq!(
                bf16_scale_input_is_cacheable(&[true; 8], fused, index, DataType::BFloat16),
                eligible
            );
            for dtype in [DataType::Float16, DataType::Float32, DataType::Uint8] {
                assert!(!bf16_scale_input_is_cacheable(
                    &[true; 8], fused, index, dtype
                ));
            }
            let mut facts = [false; 8];
            if index < facts.len() {
                facts[index] = true;
            }
            assert_eq!(
                bf16_scale_input_is_cacheable(&facts, fused, index, DataType::BFloat16),
                eligible
            );
        }
    }
}

#[test]
fn marlin_repack_requires_constant_weight_inputs() {
    let mut constant_inputs = [false; 8];
    assert!(!marlin_weight_inputs_are_constant(&constant_inputs, false));
    constant_inputs[1] = true;
    assert!(marlin_weight_inputs_are_constant(&constant_inputs, false));

    assert!(!marlin_weight_inputs_are_constant(&constant_inputs, true));
    constant_inputs[3] = true;
    assert!(marlin_weight_inputs_are_constant(&constant_inputs, true));
}
