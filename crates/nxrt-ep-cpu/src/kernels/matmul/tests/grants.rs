use super::*;

#[test]
fn f32_transpose_does_not_cross_node_lifetimes_at_reused_original_addresses() {
    let mut data = vec![1., 2., 3., 4., 5., 6.];
    let address = data.as_ptr();
    let first = constant_b_prepack();
    let old = cached_f32(&first, &data, 3, 2).unwrap();
    drop(first);
    data.fill(9.);
    assert_eq!(data.as_ptr(), address);
    let next = constant_b_prepack();
    let current = cached_f32(&next, &data, 3, 2).unwrap();
    assert_eq!(old.as_slice(), [1., 3., 5., 2., 4., 6.]);
    assert_eq!(current.as_slice(), [9.; 6]);
    assert!(!Arc::ptr_eq(&old, &current));
}

#[test]
fn f32_transpose_concurrent_fills_share_one_granted_payload_per_geometry() {
    for distinct in [false, true] {
        let prepack = constant_b_prepack();
        let source: Vec<f32> = (0..96).map(|v| v as f32).collect();
        let barrier = std::sync::Barrier::new(8);
        let readers = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..8)
                .map(|i| {
                    let prepack = &prepack;
                    let source = &source;
                    let barrier = &barrier;
                    scope.spawn(move || {
                        let (k, n) = if distinct { (i + 1, 3) } else { (3, 2) };
                        barrier.wait();
                        let reader = cached_f32(prepack, &source[..k * n], k, n).unwrap();
                        assert_eq!(
                            reader.as_slice(),
                            reference_transpose(&source[..k * n], k, n)
                        );
                        reader
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|job| job.join().unwrap())
                .collect::<Vec<_>>()
        });
        let expected = if distinct { 8 } else { 1 };
        assert_eq!(prepack.weights.transposed_b.activity().1, expected);
        assert_eq!(prepack.f32_transpose_stats().0, expected);
        assert_eq!(
            prepack.weights.f32_transpose_hint.lock().unwrap().is_some(),
            !distinct
        );
        if distinct {
            let hits = prepack.weights.transposed_b.activity().0;
            for i in 0..8 {
                cached_f32(&prepack, &source[..(i + 1) * 3], i + 1, 3).unwrap();
            }
            assert_eq!(
                prepack.weights.transposed_b.activity().0,
                hits + 8,
                "multi-layout hits must update canonical recency"
            );
        }
        if !distinct {
            for other in &readers {
                assert!(Arc::ptr_eq(&readers[0], other));
            }
        }
    }
}

#[test]
fn half_transpose_grants_follow_shared_node_readers_and_host_pressure() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    for format in [HalfFormat::F16, HalfFormat::Bf16] {
        let books = RecordingGovernor::new(12);
        let resources =
            CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
                .unwrap();
        let mut first = MatMulPrepack::new(resources.clone());
        first.set_constant_inputs(&[false, true]);
        let source = Owned::f16_bits(&[2, 3], &[1, 2, 3, 4, 5, 6]);
        let mut view = source.view();
        if format == HalfFormat::Bf16 {
            view.dtype = DataType::BFloat16;
        }
        let reader = first
            .transposed_b_half(&view, 2, 3, format)
            .unwrap()
            .unwrap();
        assert_eq!(reader.as_slice(), [1, 4, 2, 5, 3, 6]);
        assert_eq!(books.used(Tier::Host), 12);
        let calls = (books.claims(), books.releases());
        let mut peer = MatMulPrepack::new(resources);
        peer.set_constant_inputs(&[false, true]);
        assert!(
            peer.adopt_shareable_constant_state(first.shareable_constant_state().unwrap())
                .unwrap()
        );
        drop(first);
        for _ in 0..4096 {
            let warm = peer
                .transposed_b_half(&view, 2, 3, format)
                .unwrap()
                .unwrap();
            assert!(Arc::ptr_eq(&reader, &warm));
        }
        assert_eq!(
            (books.claims(), books.releases()),
            calls,
            "warm half readers must not request or return quota"
        );
        assert!(
            books
                .reserve(Tier::Host, 12, MemoryRole::KvCache, HolderId::new(7))
                .is_err(),
            "active readers protect their payload grant"
        );
        drop(reader);
        let kv = books
            .reserve(Tier::Host, 12, MemoryRole::KvCache, HolderId::new(7))
            .unwrap();
        assert_eq!(
            peer.weights.half_transposes.stats(),
            (0, 0),
            "any Host claimant may reclaim an idle half transpose"
        );
        let builds = peer.weights.half_transposes.activity().1;
        assert!(
            peer.transposed_b_half(&view, 2, 3, format)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            peer.weights.half_transposes.activity().1,
            builds,
            "admission refusal runs no transpose builder"
        );
        drop(kv);
        let reader = peer
            .transposed_b_half(&view, 2, 3, format)
            .unwrap()
            .unwrap();
        assert_eq!(
            peer.weights.half_transposes.activity().1,
            builds + 1,
            "a prior refusal must not poison later admission"
        );
        drop(peer);
        drop(source);
        assert_eq!(reader.as_slice(), [1, 4, 2, 5, 3, 6]);
        assert_eq!(
            books.used(Tier::Host),
            12,
            "the last executing reader independently owns its grant"
        );
        drop(reader);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn half_transpose_eligibility_and_validation_precede_any_admission() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_governor::HolderId;
    let books = RecordingGovernor::new(24);
    let resources =
        CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap();
    let source = Owned::f16(&[2, 3], &[0.5; 6]);
    let mut prepack = MatMulPrepack::new(resources.clone());
    let baseline = books.claims();
    assert!(
        prepack
            .transposed_b_half(&source.view(), 2, 3, HalfFormat::F16)
            .unwrap()
            .is_none()
    );
    prepack.set_constant_inputs(&[false, true]);
    assert!(
        prepack
            .transposed_b_half(&source.view(), 2, 3, HalfFormat::Bf16)
            .unwrap()
            .is_none()
    );
    assert!(
        prepack
            .transposed_b_half(&source.view(), 3, 3, HalfFormat::F16)
            .unwrap()
            .is_none()
    );
    let mut foreign = source.view();
    foreign.device = nxrt_ir::DeviceId::cuda(0);
    let error = prepack
        .transposed_b_half(&foreign, 2, 3, HalfFormat::F16)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("half transpose") && error.contains("host-accessible"),
        "{error}"
    );
    let empty = Owned::f16(&[0, 3], &[]);
    assert!(
        prepack
            .transposed_b_half(&empty.view(), 0, 3, HalfFormat::F16)
            .unwrap()
            .is_none()
    );
    let mut disabled =
        MatMulPrepack::new(resources.with_cache_retention(crate::CpuCacheRetention::new(false)));
    disabled.set_constant_inputs(&[false, true]);
    assert!(
        disabled
            .transposed_b_half(&source.view(), 2, 3, HalfFormat::F16)
            .unwrap()
            .is_none()
    );
    assert_eq!(books.claims(), baseline);
    assert_eq!(prepack.weights.half_transposes.stats(), (0, 0));
    let first = prepack
        .transposed_b_half(&source.view(), 2, 3, HalfFormat::F16)
        .unwrap()
        .unwrap();
    let mut bf16 = source.view();
    bf16.dtype = DataType::BFloat16;
    let other = prepack
        .transposed_b_half(&bf16, 2, 3, HalfFormat::Bf16)
        .unwrap()
        .unwrap();
    assert!(
        !Arc::ptr_eq(&first, &other),
        "different storage interpretations need distinct identities"
    );
    assert_eq!(prepack.weights.half_transposes.stats(), (2, 24));
}

#[test]
fn copy_key_inline_layout_preserves_arbitrary_rank_fallback() {
    let storage = Owned::f64(&[6], &[1., 2., 3., 4., 5., 6.]);
    let shape = [1, 1, 1, 1, 2, 3];
    let strides = [6, 6, 6, 6, 3, 1];
    let mut view = storage.view();
    view.shape = &shape;
    view.strides = &strides;
    let key = MatMulCopyKey::<4>::from_view(&view);
    assert!(key.shape.spilled() && key.strides.spilled());
    assert_eq!(key.weight_bytes().unwrap(), 24);
    let matrix = storage.view();
    let inline = MatMulCopyKey::<4>::from_view(&matrix);
    assert!(!inline.shape.spilled() && !inline.strides.spilled());
    let mut prepack = MatMulPrepack::default();
    prepack.set_constant_inputs(&[true, false]);
    let first = prepack.dense(0, &view).unwrap();
    let next = prepack.dense(0, &view).unwrap();
    assert_eq!(&*first, [1., 2., 3., 4., 5., 6.]);
    assert_eq!(first.as_ptr(), next.as_ptr());
}

#[test]
fn materialized_constant_copies_distinguish_complete_logical_views() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let layouts = [
        ([2, 3], [4, 1], [5., 6., 7., 9., 10., 11.]),
        ([2, 3], [1, 2], [5., 7., 9., 6., 8., 10.]),
        ([3, 2], [4, 1], [5., 6., 9., 10., 13., 14.]),
        ([2, 3], [0, 1], [5., 6., 7., 5., 6., 7.]),
        ([2, 3], [-4, 1], [5., 6., 7., 1., 2., 3.]),
    ];
    for (half_copy, slot) in [(false, 0), (false, 1), (true, 1)] {
        let payload_bytes = if half_copy { 12 } else { 24 };
        let books = MemoryLedger::new(LeaseLedger::new(0, payload_bytes * 5, 0));
        let resources = CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap();
        let source = if half_copy {
            Owned::f16(&[16], &(1..=16).map(|n| n as f32).collect::<Vec<_>>())
        } else {
            Owned::f64(&[16], &(1..=16).map(|n| n as f64).collect::<Vec<_>>())
        };
        let mut owner = MatMulPrepack::new(resources.clone());
        owner.set_constant_inputs(&[slot == 0, slot == 1]);
        let mut pointers = Vec::new();
        for (index, (shape, strides, expected)) in layouts.iter().enumerate() {
            let mut view = source.view();
            view.shape = shape;
            view.strides = strides;
            view.byte_offset = if half_copy { 8 } else { 32 };
            let (values, pointer) = if half_copy {
                let reader = owner.contiguous_b_f16(&view).unwrap().unwrap();
                (
                    reader
                        .as_slice()
                        .iter()
                        .map(|&v| half::f16::from_bits(v).to_f32())
                        .collect::<Vec<_>>(),
                    reader.as_slice().as_ptr() as usize,
                )
            } else {
                let reader = owner.dense(slot, &view).unwrap();
                (reader.to_vec(), reader.as_ptr() as usize)
            };
            assert_eq!(
                values, expected,
                "layout {index}, half={half_copy}, slot={slot}"
            );
            assert!(
                !pointers.contains(&pointer),
                "different logical views cannot share a derived payload"
            );
            pointers.push(pointer);
            assert_eq!(books.used(Tier::Host), payload_bytes * (index as u64 + 1));
        }
        let mut peer = MatMulPrepack::new(resources);
        peer.set_constant_inputs(&[slot == 0, slot == 1]);
        assert!(
            peer.adopt_shareable_constant_state(owner.shareable_constant_state().unwrap())
                .unwrap()
        );
        drop(owner);
        for (index, (shape, strides, expected)) in layouts.iter().enumerate() {
            let mut view = source.view();
            view.shape = shape;
            view.strides = strides;
            view.byte_offset = if half_copy { 8 } else { 32 };
            let (values, pointer) = if half_copy {
                let reader = peer.contiguous_b_f16(&view).unwrap().unwrap();
                (
                    reader
                        .as_slice()
                        .iter()
                        .map(|&v| half::f16::from_bits(v).to_f32())
                        .collect::<Vec<_>>(),
                    reader.as_slice().as_ptr() as usize,
                )
            } else {
                let reader = peer.dense(slot, &view).unwrap();
                (reader.to_vec(), reader.as_ptr() as usize)
            };
            assert_eq!(values, expected);
            assert_eq!(
                pointer, pointers[index],
                "an equivalent logical view must reuse its payload"
            );
            assert_eq!(books.used(Tier::Host), payload_bytes * 5);
        }
        let activity = if half_copy {
            peer.weights.contiguous_b_f16.activity()
        } else {
            peer.weights.dense[slot].activity()
        };
        assert_eq!(
            activity,
            (5, 5),
            "five builds and five warm hits, including after owner adoption"
        );
        drop(peer);
        assert_eq!(books.used(Tier::Host), 0);
    }
}
