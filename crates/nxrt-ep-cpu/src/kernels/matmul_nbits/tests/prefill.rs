use super::*;

/// Synchronous real execute calls, with rotating KN / NT / repeated-NT
/// arms. Test-only cache bookkeeping and the route selector are included.
/// Inputs, outputs, warm validation/checksums and printing are not timed.
#[cfg(all(any(target_os = "macos", target_os = "ios"), unix))]
#[test]
#[ignore = "manual real-execute comparison; hold the shared host lock"]
fn bench_apple_dense_execute_kn_nt_ab() {
    let _probe = lock_dispatch_probe();

    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    use std::hint::black_box;
    use std::time::Instant;
    assert_eq!(
        crate::backend::CpuBackend::from_env().unwrap(),
        crate::backend::CpuBackend::Accelerate
    );
    assert!(numa_decode_active().is_none() && spmd_decode_active().is_none());
    eprintln!(
        "APPLE_EXECUTE_CONTEXT rayon_threads={} clocks=process-cpu,wall scope=synchronous-execute",
        rayon::current_num_threads()
    );
    fn output_checksum(values: &[f32]) -> u64 {
        values.iter().fold(0xcbf29ce484222325u64, |hash, &value| {
            let bits = if value == 0. { 0 } else { value.to_bits() };
            (hash ^ u64::from(bits)).wrapping_mul(0x100000001b3)
        })
    }
    fn cpu_seconds() -> f64 {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: writable rusage is initialized on successful return.
        assert_eq!(
            unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
            0
        );
        let usage = unsafe { usage.assume_init() };
        (usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) as f64
            + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) as f64 * 1e-6
    }
    for (m, k, n) in [
        (2usize, 33usize, 3usize),
        (8, 257, 65),
        (32, 1024, 1024),
        (128, 1024, 1024),
        (16, 2048, 2048),
    ] {
        let block = 16;
        let blocks = k.div_ceil(block);
        let av: Vec<_> = (0..m * k).map(|i| ((i % 31) as f32 - 15.) / 32.).collect();
        let bv: Vec<_> = (0..n * blocks * 8)
            .map(|i| (i.wrapping_mul(73).wrapping_add(19) % 256) as u8)
            .collect();
        let sv: Vec<_> = (0..n * blocks).map(|i| (i % 7 + 1) as f32 / 128.).collect();
        // Dyadic products have a common 1/4096 quantum and sums stay below
        // 2^24 quanta, so this timing corpus has exact order-independent
        // outputs. Broad non-dyadic numerical coverage is a separate test.
        let expected: Vec<f32> = (0..m * n)
            .map(|index| {
                let (row, col) = (index / n, index % n);
                (0..k)
                    .map(|depth| {
                        let offset = (col * blocks + depth / block) * 8 + (depth % block) / 2;
                        let q = (bv[offset] >> ((depth % 2) * 4)) & 15;
                        f64::from(av[row * k + depth])
                            * f64::from(
                                (i32::from(q) - 8) as f32 * sv[col * blocks + depth / block],
                            )
                    })
                    .sum::<f64>() as f32
            })
            .collect();
        assert!(expected.windows(2).any(|p| p[0] != p[1]));
        let expected_checksum = output_checksum(&expected);
        let a = Owned::f32(&[m, k], &av);
        let b = Owned::u8(&[n, blocks, 8], &bv);
        let scales = Owned::f32(&[n, blocks], &sv);
        let groups = Owned::i32(
            &[k],
            &(0..k).map(|i| (i / block) as i32).collect::<Vec<_>>(),
        );
        for retained in [false, true] {
            let bytes = k * n * 4;
            let limit = if retained { bytes } else { 0 };
            let (old_books, old_resources) = governed_dense_resources(bytes * 2, limit);
            let (new_books, new_resources) = governed_dense_resources(bytes * 2, limit);
            let node = governed_dense_node(k, n, 4, block);
            let mut old = MatMulNBitsFactory::new(
                old_resources,
                crate::backend::CpuBackend::from_env().unwrap(),
            )
            .create(&node, &[vec![m, k]])
            .unwrap();
            let mut native = MatMulNBitsFactory::new(
                new_resources,
                crate::backend::CpuBackend::from_env().unwrap(),
            )
            .create(&node, &[vec![m, k]])
            .unwrap();
            old.set_constant_inputs(&[false, true, true, false, true]);
            native.set_constant_inputs(&[false, true, true, false, true]);
            let mut outputs = [
                Owned::zeros_f32(&[m, n]),
                Owned::zeros_f32(&[m, n]),
                Owned::zeros_f32(&[m, n]),
            ];
            let nt_before = apple_nt_successes();
            let iterations = (8_000_000 / (m * k * n)).clamp(4, 2048);
            // Six orders balance positions and every predecessor pair,
            // including round boundaries, for interleaved worker pools.
            let orders = [
                [0, 1, 2],
                [1, 2, 0],
                [2, 0, 1],
                [0, 2, 1],
                [2, 1, 0],
                [1, 0, 2],
            ];
            for round in 0..24 {
                for arm in orders[round % orders.len()] {
                    let _scope = AppleKnDiagnosticScope::new(arm == 0);
                    let kernel = if arm == 0 {
                        old.as_ref()
                    } else {
                        native.as_ref()
                    };
                    black_box(kernel)
                        .execute_prepared(
                            black_box(&[
                                a.view(),
                                b.view(),
                                scales.view(),
                                TensorView::absent(DataType::Uint8),
                                groups.view(),
                            ]),
                            &mut [black_box(&mut outputs[arm]).view_mut()],
                        )
                        .unwrap();
                    assert_eq!(outputs[arm].to_f32(), expected);
                    let cpu = cpu_seconds();
                    let wall = Instant::now();
                    for _ in 0..iterations {
                        black_box(kernel)
                            .execute_prepared(
                                black_box(&[
                                    a.view(),
                                    b.view(),
                                    scales.view(),
                                    TensorView::absent(DataType::Uint8),
                                    groups.view(),
                                ]),
                                &mut [black_box(&mut outputs[arm]).view_mut()],
                            )
                            .unwrap();
                    }
                    let wall_ns = wall.elapsed().as_nanos();
                    let cpu_ns = (cpu_seconds() - cpu) * 1e9;
                    assert!(wall_ns > 0 && cpu_ns > 0.);
                    let actual = outputs[arm].to_f32();
                    assert_eq!(actual, expected);
                    let checksum = output_checksum(&actual);
                    assert_eq!(checksum, expected_checksum);
                    println!(
                        "ANT_SAMPLE,2,{m},{k},{n},{},{round},{arm},{iterations},{cpu_ns:.0},{wall_ns},{checksum}",
                        usize::from(retained)
                    );
                }
            }
            let old_kernel = old.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
            let new_kernel = native.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
            let old_builds = old_kernel.dense_weights.activity().1;
            let new_builds = new_kernel.dense_weights.activity().1;
            assert_eq!(old_builds, 24 * (iterations + 1));
            assert_eq!(new_builds, if retained { 1 } else { 48 * (iterations + 1) });
            assert_eq!(old_kernel.dense_weights.stats(), (0, 0));
            assert_eq!(
                new_kernel.dense_weights.stats(),
                if retained { (1, bytes) } else { (0, 0) }
            );
            assert_eq!(old_books.used(Tier::Host), 0);
            assert_eq!(
                new_books.used(Tier::Host),
                if retained { bytes as u64 } else { 0 }
            );
            let nt_calls = apple_nt_successes() - nt_before;
            assert_eq!(nt_calls, if retained { 48 * (iterations + 1) } else { 0 });
            println!(
                "ANT_WITNESS,2,{m},{k},{n},{},{old_builds},{new_builds},{},{},{nt_calls}",
                usize::from(retained),
                old_books.used(Tier::Host),
                new_books.used(Tier::Host)
            );
            drop(old);
            drop(native);
            assert_eq!(old_books.used(Tier::Host), 0);
            assert_eq!(new_books.used(Tier::Host), 0);
        }
    }
    assert!(!legacy_apple_kn_forced());
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn apple_dense_prefill_without_reuse_keeps_kn_and_no_nt_calls() {
    let _probe = lock_dispatch_probe();

    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    assert_eq!(
        crate::backend::CpuBackend::from_env().unwrap(),
        crate::backend::CpuBackend::Accelerate
    );
    for (limit, constant_groups) in [(0, true), (395, true), (396, false)] {
        let (books, resources) = governed_dense_resources(792, limit);
        let mut kernel =
            MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
                .create(&governed_dense_node(33, 3, 4, 16), &[vec![3, 33]])
                .unwrap();
        kernel.set_constant_inputs(&[false, true, true, false, constant_groups]);
        let a = Owned::f32(&[3, 33], &[0.25; 99]);
        let b = Owned::u8(&[3, 3, 8], &[0x98; 72]);
        let scales = Owned::f32(&[3, 3], &[0.125; 9]);
        let groups = Owned::i32(&[33], &(0..33).map(|i| i / 16).collect::<Vec<_>>());
        let before = apple_nt_successes();
        for _ in 0..3 {
            let mut output = Owned::zeros_f32(&[3, 3]);
            kernel
                .execute_prepared(
                    &[
                        a.view(),
                        b.view(),
                        scales.view(),
                        TensorView::absent(DataType::Uint8),
                        groups.view(),
                    ],
                    &mut [output.view_mut()],
                )
                .unwrap();
            assert_eq!(output.to_f32(), [0.5; 9]);
            assert_eq!(books.used(Tier::Host), 0);
        }
        assert_eq!(
            apple_nt_successes(),
            before,
            "no reuse must keep the established KN route"
        );
        let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
        assert!(cached_dense_weight(concrete).is_none());
        assert_eq!(concrete.dense_weights.activity().1, 3);
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn apple_dense_prefill_reuses_one_nk_expansion() {
    let _probe = lock_dispatch_probe();

    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    assert_eq!(
        crate::backend::CpuBackend::from_env().unwrap(),
        crate::backend::CpuBackend::Accelerate
    );
    let (books, resources) = governed_dense_resources(396, 396);
    let mut kernel =
        MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
            .create(&governed_dense_node(33, 3, 4, 16), &[vec![3, 33]])
            .unwrap();
    kernel.set_constant_inputs(&[false, true, true, false, true]);
    let b = Owned::u8(&[3, 3, 8], &[0x98; 72]);
    let scales = Owned::f32(&[3, 3], &[0.125; 9]);
    let groups = Owned::i32(&[33], &(0..33).map(|i| i / 16).collect::<Vec<_>>());
    for _ in 0..3 {
        let a = Owned::f32(&[3, 33], &[0.25; 99]);
        let mut y = Owned::zeros_f32(&[3, 3]);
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
        assert_eq!(y.to_f32(), [0.5; 9]);
        let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
        assert!(
            cached_dense_weight(concrete).is_some(),
            "Apple prefill must use the retained NK expansion rather than rebuilding KN"
        );
        assert_eq!(
            concrete.dense_weights.activity().1,
            1,
            "warm prefill must decode only once"
        );
        assert_eq!(books.used(Tier::Host), 396);
    }
    drop(kernel);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn dense_weight_shared_shapes_preserve_readers_reclaim_and_rebuild() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let (books, resources) = governed_dense_resources(396, 396);
    let factory =
        MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap());
    let node = governed_dense_node(33, 3, 4, 16);
    let mut producer = factory.create(&node, &[vec![1, 33]]).unwrap();
    producer.set_constant_inputs(&[false, true, true]);
    let b = Owned::u8(&[3, 3, 8], &[0x98; 72]);
    let scales = Owned::f32(&[3, 3], &[0.125; 9]);
    let first = producer
        .as_any()
        .downcast_ref::<MatMulNBitsKernel>()
        .unwrap();
    let active = test_dense_weight(
        first,
        &b.view(),
        &scales.view(),
        None,
        None,
        true,
        WeightLayout::Nk,
    )
    .unwrap()
    .unwrap();
    for feature in 0..3 {
        for depth in 0..33 {
            assert_eq!(
                active.as_slice()[feature * 33 + depth],
                (depth % 2) as f32 * 0.125
            );
        }
    }
    let mut receiver = factory.create(&node, &[vec![3, 33]]).unwrap();
    receiver.set_constant_inputs(&[false, true, true]);
    assert!(
        receiver
            .adopt_shareable_constant_state(producer.shareable_constant_state().unwrap())
            .unwrap()
    );
    let second = receiver
        .as_any()
        .downcast_ref::<MatMulNBitsKernel>()
        .unwrap();
    assert!(Arc::ptr_eq(&first.dense_weights, &second.dense_weights));
    let warm = test_dense_weight(
        second,
        &b.view(),
        &scales.view(),
        None,
        None,
        true,
        WeightLayout::Nk,
    )
    .unwrap()
    .unwrap();
    assert!(Arc::ptr_eq(&active, &warm));
    drop(warm);
    drop(producer);
    assert_eq!(books.used(Tier::Host), 396);
    assert!(
        books
            .reserve(Tier::Host, 396, MemoryRole::KvCache, HolderId::new(2))
            .is_err(),
        "active dense readers must keep their funding after producer teardown"
    );
    drop(active);
    let kv = books
        .reserve(Tier::Host, 396, MemoryRole::KvCache, HolderId::new(2))
        .unwrap();
    assert!(
        cached_dense_weight(second).is_none(),
        "pressure enrollment must survive producer teardown"
    );
    drop(kv);
    let rebuilt = test_dense_weight(
        second,
        &b.view(),
        &scales.view(),
        None,
        None,
        true,
        WeightLayout::Nk,
    )
    .unwrap()
    .unwrap();
    assert_eq!(books.used(Tier::Host), 396);
    drop(receiver);
    assert_eq!(books.used(Tier::Host), 396);
    drop(rebuilt);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn dense_weight_shared_shapes_serialize_distinct_cold_builders() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let (books, resources) = governed_dense_resources(64, 64);
    let factory =
        MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap());
    let node = governed_dense_node(16, 1, 4, 16);
    let mut owner = factory.create(&node, &[vec![1, 16]]).unwrap();
    owner.set_constant_inputs(&[false, true, true]);
    let state = owner.shareable_constant_state().unwrap();
    let peers: Vec<_> = (1..=8)
        .map(|rows| {
            let mut peer = factory.create(&node, &[vec![rows, 16]]).unwrap();
            peer.set_constant_inputs(&[false, true, true]);
            assert!(peer.adopt_shareable_constant_state(state.clone()).unwrap());
            peer
        })
        .collect();
    drop(owner);
    drop(state);
    let b = Owned::u8(&[1, 1, 8], &[0x98; 8]);
    let scales = Owned::f32(&[1, 1], &[0.125]);
    let barrier = std::sync::Barrier::new(8);
    let payloads = std::thread::scope(|scope| {
        let handles: Vec<_> = peers
            .iter()
            .map(|peer| {
                let kernel = peer.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
                let (barrier, b, scales) = (&barrier, &b, &scales);
                scope.spawn(move || {
                    barrier.wait();
                    test_dense_weight(
                        kernel,
                        &b.view(),
                        &scales.view(),
                        None,
                        None,
                        true,
                        WeightLayout::Nk,
                    )
                    .unwrap()
                    .unwrap()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(payloads.iter().all(|p| Arc::ptr_eq(p, &payloads[0])));
    assert_eq!(
        payloads[0].as_slice(),
        &[
            0., 0.125, 0., 0.125, 0., 0.125, 0., 0.125, 0., 0.125, 0., 0.125, 0., 0.125, 0., 0.125
        ]
    );
    assert_eq!(books.used(Tier::Host), 64);
    drop(peers);
    assert_eq!(books.used(Tier::Host), 64);
    drop(payloads);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn dense_weight_shared_shapes_preserve_dynamic_metadata_and_denied_retention() {
    let _probe = lock_dispatch_probe();
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    for constant_group in [false, true] {
        let (books, resources) =
            governed_dense_resources(132, if constant_group { 0 } else { 132 });
        let factory =
            MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap());
        let node = governed_dense_node(33, 1, 4, 16);
        let mut owner = factory.create(&node, &[]).unwrap();
        owner.set_constant_inputs(&[false, true, true, false, constant_group]);
        let mut peer = factory.create(&node, &[]).unwrap();
        peer.set_constant_inputs(&[false, true, true, false, constant_group]);
        assert!(
            peer.adopt_shareable_constant_state(owner.shareable_constant_state().unwrap())
                .unwrap()
        );
        let a = Owned::f32(&[1, 33], &[0.25; 33]);
        let b = Owned::u8(&[1, 3, 8], &[0x98; 24]);
        let scales = Owned::f32(&[1, 3], &[0.125, 0.25, 0.5]);
        for kernel in [&owner, &peer] {
            for group in if constant_group { [0, 0] } else { [0, 1] } {
                let groups = Owned::i32(&[33], &[group; 33]);
                let mut output = Owned::zeros_f32(&[1, 1]);
                kernel
                    .execute_prepared(
                        &[
                            a.view(),
                            b.view(),
                            scales.view(),
                            TensorView::absent(DataType::Uint8),
                            groups.view(),
                        ],
                        &mut [output.view_mut()],
                    )
                    .unwrap();
                assert_eq!(output.to_f32(), [if group == 0 { 0.5 } else { 1.0 }]);
                let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
                assert!(cached_dense_weight(concrete).is_none());
                assert_eq!(books.used(Tier::Host), 0);
            }
        }
    }
}

#[test]
fn native_pack_shared_shapes_keep_all_layouts_alive_and_reclaimable() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    fn check<T: NativePackedWeight>(
        bits: usize,
        slot: impl Fn(&MatMulNBitsKernel) -> &NativeWeightCache<T>,
    ) {
        let b = Owned::u8(&[1, 1, 16 * bits / 8], &vec![0x39; 16 * bits / 8]);
        let scales = Owned::f32(&[1, 1], &[0.125]);
        let mut sizing = test_kernel(16, 1, 16);
        sizing.bits = bits;
        let (bytes, peak) = sizing
            .native_preparation_bytes(T::LAYOUT, &b.view(), &scales.view(), None, false)
            .unwrap();
        let (books, resources) = governed_dense_resources(peak, 0);
        let factory =
            MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap());
        let node = governed_dense_node(16, 1, bits, 16);
        let mut producer = factory.create(&node, &[]).unwrap();
        producer.set_constant_inputs(&[false, true, true]);
        let mut receiver = factory.create(&node, &[]).unwrap();
        receiver.set_constant_inputs(&[false, true, true]);
        assert!(
            receiver
                .adopt_shareable_constant_state(producer.shareable_constant_state().unwrap(),)
                .unwrap()
        );
        let first = producer
            .as_any()
            .downcast_ref::<MatMulNBitsKernel>()
            .unwrap();
        let second = receiver
            .as_any()
            .downcast_ref::<MatMulNBitsKernel>()
            .unwrap();
        assert!(Arc::ptr_eq(&first.native_packs, &second.native_packs));
        let active = first
            .load_native_weight(slot(first), true, &b.view(), &scales.view(), None)
            .unwrap();
        let warm = second
            .load_native_weight(slot(second), true, &b.view(), &scales.view(), None)
            .unwrap();
        assert!(std::ptr::eq::<T>(&*active, &*warm));
        drop(warm);
        drop(producer);
        assert_eq!(books.used(Tier::Host), bytes as u64);
        assert!(
            books
                .reserve(
                    Tier::Host,
                    peak as u64,
                    MemoryRole::KvCache,
                    HolderId::new(2)
                )
                .is_err(),
            "active reader must survive pressure after originating kernel drops"
        );
        drop(active);
        let kv = books
            .reserve(
                Tier::Host,
                peak as u64,
                MemoryRole::KvCache,
                HolderId::new(2),
            )
            .unwrap();
        assert!(
            slot(second).get().is_none(),
            "shared pressure enrollment must survive producer"
        );
        drop(kv);
        let rebuilt = second
            .load_native_weight(slot(second), true, &b.view(), &scales.view(), None)
            .unwrap();
        assert_eq!(books.used(Tier::Host), bytes as u64);
        drop(receiver);
        assert_eq!(books.used(Tier::Host), bytes as u64);
        drop(rebuilt);
        assert_eq!(books.used(Tier::Host), 0);
    }
    check::<Int8Weight>(4, |k| &k.native_packs.int8_weight);
    check::<PackedInt4Weight>(4, |k| &k.native_packs.packed_int4_weight);
    check::<PackedNBitsWeight>(4, |k| &k.native_packs.packed_nbits_weight);
    check::<PackedU8Weight>(8, |k| &k.native_packs.packed_u8_weight);
    check::<PackedKaiSdotWeight>(4, |k| &k.native_packs.packed_kai_qsi4_weight);
    check::<PackedKaiSdotWeight>(8, |k| &k.native_packs.packed_kai_qsi8_weight);
}

#[test]
fn native_pack_shared_shapes_serialize_distinct_cold_builders() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let (books, resources) = governed_dense_resources(12, 0);
    let factory =
        MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap());
    let node = governed_dense_node(16, 1, 4, 16);
    let mut owner = factory.create(&node, &[]).unwrap();
    owner.set_constant_inputs(&[false, true, true]);
    let state = owner.shareable_constant_state().unwrap();
    let peers: Vec<_> = (0..8)
        .map(|_| {
            let mut peer = factory.create(&node, &[]).unwrap();
            peer.set_constant_inputs(&[false, true, true]);
            assert!(peer.adopt_shareable_constant_state(state.clone()).unwrap());
            peer
        })
        .collect();
    drop(owner);
    drop(state);
    let b = Owned::u8(&[1, 1, 8], &[0x39; 8]);
    let scales = Owned::f32(&[1, 1], &[0.125]);
    let barrier = std::sync::Barrier::new(8);
    let payloads = std::thread::scope(|scope| {
        let handles: Vec<_> = peers
            .iter()
            .map(|peer| {
                let (barrier, b, scales) = (&barrier, &b, &scales);
                let kernel = peer.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
                scope.spawn(move || {
                    barrier.wait();
                    kernel
                        .load_native_weight(
                            &kernel.native_packs.packed_nbits_weight,
                            true,
                            &b.view(),
                            &scales.view(),
                            None,
                        )
                        .unwrap()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(
        payloads
            .iter()
            .all(|p| std::ptr::eq::<PackedNBitsWeight>(&**p, &*payloads[0]))
    );
    assert_eq!(books.used(Tier::Host), 12);
    assert_eq!(payloads[0].values, [0x39; 8]);
    assert_eq!(payloads[0].scales, [0.125]);
    drop(peers);
    assert_eq!(books.used(Tier::Host), 12);
    drop(payloads);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn native_pack_shared_state_rejects_foreign_sources_and_parameters() {
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};
    let books = MemoryLedger::new(LeaseLedger::new(0, 1024, 0));
    let foreign = MemoryLedger::new(LeaseLedger::new(0, 1024, 0));
    let memory = DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap();
    let mut producer = test_kernel(16, 1, 16);
    producer.weight_memory = memory.clone();
    producer.set_constant_inputs(&[false, true, true]);
    let state = producer.shareable_constant_state().unwrap();
    for source in [
        DerivedWeightMemory::default(),
        DerivedWeightMemory::governed(&foreign, HolderId::new(13)).unwrap(),
        DerivedWeightMemory::governed(&books, HolderId::new(14)).unwrap(),
        DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
    ] {
        let mut receiver = test_kernel(16, 1, 16);
        receiver.weight_memory = source;
        receiver.set_constant_inputs(&[false, true, true]);
        let failure = receiver
            .adopt_shareable_constant_state(state.clone())
            .unwrap_err()
            .to_string();
        assert!(
            failure.contains("MatMulNBits")
                && failure.contains("grant source")
                && failure.contains("CpuMemoryResources"),
            "{failure}"
        );
        assert!(!Arc::ptr_eq(&receiver.native_packs, &producer.native_packs));
    }
    for mode in 0..10 {
        let mut receiver = test_kernel(16, 1, 16);
        receiver.weight_memory = memory.clone();
        receiver.set_constant_inputs(&[false, true, true]);
        match mode {
            0 => receiver.k += 1,
            1 => receiver.n += 1,
            2 => receiver.bits = 8,
            3 => receiver.block_size = 32,
            4 => receiver.accuracy_level += 1,
            5 => receiver.constant_inputs[1] = false,
            6 => receiver.constant_inputs[3] = true,
            7 => receiver.constant_inputs[2] = false,
            8 => receiver.constant_inputs[4] = true,
            _ => {
                receiver.dense_weights = Arc::new(WeightCache::new(
                    memory.clone(),
                    if receiver.dense_weights.byte_limit() == 0 {
                        1
                    } else {
                        0
                    },
                ))
            }
        }
        assert!(
            !receiver
                .adopt_shareable_constant_state(state.clone())
                .unwrap()
        );
        assert!(!Arc::ptr_eq(&receiver.native_packs, &producer.native_packs));
    }

    let mut receiver = test_kernel(16, 1, 16);
    receiver.weight_memory = memory;
    receiver.set_constant_inputs(&[false, true, true]);
    assert!(
        !receiver
            .adopt_shareable_constant_state(Arc::new(7usize))
            .unwrap()
    );
    assert!(receiver.adopt_shareable_constant_state(state).unwrap());
    assert!(Arc::ptr_eq(&receiver.native_packs, &producer.native_packs));
    assert!(Arc::ptr_eq(
        &receiver.dense_weights,
        &producer.dense_weights
    ));
    let mut local = test_kernel(16, 1, 16);
    let mut peer = test_kernel(16, 1, 16);
    local.set_constant_inputs(&[false, true, true]);
    peer.set_constant_inputs(&[false, true, true]);
    assert!(
        peer.adopt_shareable_constant_state(local.shareable_constant_state().unwrap())
            .unwrap()
    );
}
