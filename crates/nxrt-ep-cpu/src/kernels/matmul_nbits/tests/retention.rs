use super::*;

#[test]
fn native_pack_shared_shapes_keep_dynamic_metadata_uncached() {
    let _probe = lock_dispatch_probe();
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let (books, resources) = governed_dense_resources(11, 0);
    let factory =
        MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap());
    let node = governed_dense_node(16, 1, 2, 16);
    let mut owner = factory.create(&node, &[]).unwrap();
    owner.set_constant_inputs(&[false, true, true, false]);
    let mut peer = factory.create(&node, &[]).unwrap();
    peer.set_constant_inputs(&[false, true, true, false]);
    assert!(
        peer.adopt_shareable_constant_state(owner.shareable_constant_state().unwrap())
            .unwrap()
    );
    let a = Owned::f32(&[1, 16], &[0.25; 16]);
    let b = Owned::u8(&[1, 1, 4], &[0x39; 4]);
    let scales = Owned::f16(&[1, 1], &[0.125]);
    for kernel in [&owner, &peer] {
        for (point, expected) in [(0, 0.75), (3, -0.75)] {
            let zp = Owned::u8(&[1, 1], &[point]);
            let mut output = Owned::zeros_f32(&[1, 1]);
            kernel
                .execute_prepared(
                    &[a.view(), b.view(), scales.view(), zp.view()],
                    &mut [output.view_mut()],
                )
                .unwrap();
            assert_eq!(output.to_f32(), [expected]);
            assert_eq!(books.used(Tier::Host), 0);
            let kernel = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
            assert!(kernel.native_packs.packed_nbits_weight.get().is_none());
        }
    }
}

#[test]
fn native_pack_pressure_preserves_readers_reclaims_idle_and_rebuilds() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    fn check<T: NativePackedWeight>(
        bits: usize,
        slot: impl Fn(&MatMulNBitsKernel) -> &NativeWeightCache<T>,
    ) {
        let (k, n, block) = (16, 1, 16);
        let b = Owned::u8(&[n, 1, block * bits / 8], &vec![0x39; block * bits / 8]);
        let scales = Owned::f32(&[n, 1], &[0.125]);
        let mut sizing = test_kernel(k, n, block);
        sizing.bits = bits;
        let (bytes, peak) = sizing
            .native_preparation_bytes(T::LAYOUT, &b.view(), &scales.view(), None, false)
            .unwrap();
        let (governor, resources) = governed_dense_resources(peak, 0);
        let owner =
            MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
                .create(&governed_dense_node(k, n, bits, block), &[])
                .unwrap();
        let kernel = owner.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
        let active = kernel
            .load_native_weight(slot(kernel), true, &b.view(), &scales.view(), None)
            .unwrap();
        assert_eq!(governor.used(Tier::Host), bytes as u64);
        let active_pressure = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    governor.reserve(
                        Tier::Host,
                        peak as u64,
                        MemoryRole::KvCache,
                        HolderId::new(2),
                    )
                })
                .join()
                .unwrap()
        });
        assert!(
            matches!(
                active_pressure,
                Err(nxrt_memory_api::MemoryError::TierExhausted { .. })
            ),
            "another thread's pressure must not remove a pack held by an executing reader"
        );
        let warm = kernel
            .load_native_weight(slot(kernel), true, &b.view(), &scales.view(), None)
            .unwrap();
        assert!(std::ptr::eq::<T>(&*active, &*warm));
        drop(warm);
        drop(active);
        let kv = governor
            .reserve(
                Tier::Host,
                peak as u64,
                MemoryRole::KvCache,
                HolderId::new(2),
            )
            .unwrap();
        assert!(
            slot(kernel).get().is_none(),
            "the supplying authority must reclaim an idle native pack"
        );
        assert_eq!(governor.used(Tier::Host), peak as u64);
        drop(kv);
        assert_eq!(governor.used(Tier::Host), 0);
        let rebuilt = kernel
            .load_native_weight(slot(kernel), true, &b.view(), &scales.view(), None)
            .unwrap();
        assert_eq!(governor.used(Tier::Host), bytes as u64);
        drop(owner);
        assert_eq!(
            governor.used(Tier::Host),
            bytes as u64,
            "kernel destruction must not refund a pack still held by a caller"
        );
        drop(rebuilt);
        assert_eq!(governor.used(Tier::Host), 0);
    }
    check::<Int8Weight>(4, |k| &k.native_packs.int8_weight);
    check::<PackedInt4Weight>(4, |k| &k.native_packs.packed_int4_weight);
    check::<PackedNBitsWeight>(4, |k| &k.native_packs.packed_nbits_weight);
    check::<PackedU8Weight>(8, |k| &k.native_packs.packed_u8_weight);
    check::<PackedKaiSdotWeight>(4, |k| &k.native_packs.packed_kai_qsi4_weight);
    check::<PackedKaiSdotWeight>(8, |k| &k.native_packs.packed_kai_qsi8_weight);
}

#[test]
fn native_pack_grants_match_real_payloads_and_bound_transformation_peaks() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    fn check<T: NativePackedWeight>(
        kernel: &mut MatMulNBitsKernel,
        packed: &TensorView,
        scales: &TensorView,
        points: Option<&TensorView>,
        payload_bytes: impl Fn(&T) -> usize,
    ) {
        let (bytes, peak) = kernel
            .native_preparation_bytes(T::LAYOUT, packed, scales, points, false)
            .unwrap();
        let (_, placed_peak) = kernel
            .native_preparation_bytes(T::LAYOUT, packed, scales, points, true)
            .unwrap();
        assert!(placed_peak >= bytes * 2);
        for retain in [false, true] {
            for capacity in [peak - 1, peak] {
                let (governor, resources) = governed_dense_resources(capacity, 0);
                kernel.weight_memory = resources.weight_memory().clone();
                let cache = NativeWeightCache::<T>::new(resources.weight_memory());
                let value = kernel.load_native_weight(&cache, retain, packed, scales, points);
                if capacity < peak {
                    assert!(matches!(
                        value,
                        Err(EpError::Memory(
                            nxrt_memory_api::MemoryError::TierExhausted { .. }
                        ))
                    ));
                    assert!(cache.get().is_none());
                    assert_eq!(governor.used(Tier::Host), 0);
                } else {
                    let value = value.unwrap();
                    assert_eq!(
                        payload_bytes(&value),
                        bytes,
                        "{:?} K={} N={} bits={} block={}",
                        T::LAYOUT,
                        kernel.k,
                        kernel.n,
                        kernel.bits,
                        kernel.block_size
                    );
                    assert_eq!(governor.used(Tier::Host), bytes as u64);
                    if retain {
                        let blocker = governor
                            .reserve(
                                Tier::Host,
                                (peak - bytes) as u64,
                                MemoryRole::KvCache,
                                HolderId::new(2),
                            )
                            .unwrap();
                        let warm = kernel
                            .load_native_weight(&cache, true, packed, scales, points)
                            .unwrap();
                        assert!(std::ptr::eq::<T>(&*value, &*warm));
                        assert_eq!(
                            governor.used(Tier::Host),
                            peak as u64,
                            "warm transformed packs need no new grant"
                        );
                        drop(warm);
                        drop(blocker);
                    }
                    drop(value);
                    assert_eq!(
                        governor.used(Tier::Host),
                        if retain { bytes as u64 } else { 0 }
                    );
                }
                drop(cache);
                assert_eq!(
                    governor.used(Tier::Host),
                    0,
                    "payload ownership must refund on final drop"
                );
            }
        }
    }
    for bits in [4, 8] {
        for n in [1usize, 17] {
            for k in [1usize, 33, 129] {
                for block in [16usize, 128] {
                    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
                        for affine in [false, true] {
                            let blocks = k.div_ceil(block);
                            let b = Owned::u8(
                                &[n, blocks, block * bits / 8],
                                &vec![0x39; n * blocks * block * bits / 8],
                            );
                            let values = vec![0.125; n * blocks];
                            let scales = match dtype {
                                DataType::Float16 => Owned::f16(&[n, blocks], &values),
                                DataType::BFloat16 => Owned::bf16(&[n, blocks], &values),
                                _ => Owned::f32(&[n, blocks], &values),
                            };
                            let points = affine.then(|| {
                                Owned::u8(
                                    &[n, (blocks * bits).div_ceil(8)],
                                    &vec![0x12; n * (blocks * bits).div_ceil(8)],
                                )
                            });
                            let bv = b.view();
                            let sv = scales.view();
                            let zv = points.as_ref().map(Owned::view);
                            let mut kernel = test_kernel(k, n, block);
                            kernel.bits = bits;
                            check::<PackedNBitsWeight>(&mut kernel, &bv, &sv, zv.as_ref(), |w| {
                                w.values.len()
                                    + w.scales.len() * 4
                                    + w.zero_points.as_ref().map_or(0, Vec::len)
                            });
                            check::<PackedKaiSdotWeight>(&mut kernel, &bv, &sv, zv.as_ref(), |w| {
                                w.values.len()
                                    + w.scales.len() * 4
                                    + w.rhs_sums.len() * 4
                                    + w.zero_point_offsets.len() * 2
                            });
                            if bits == 4 {
                                check::<PackedInt4Weight>(&mut kernel, &bv, &sv, None, |w| {
                                    w.values.len() + w.scales.len() * 4
                                });
                                check::<Int8Weight>(&mut kernel, &bv, &sv, zv.as_ref(), |w| {
                                    w.values.len() + w.scales.len() * 4 + w.block_sums.len() * 4
                                });
                            } else {
                                check::<PackedU8Weight>(&mut kernel, &bv, &sv, zv.as_ref(), |w| {
                                    w.values.len()
                                        + w.scales.len() * 4
                                        + w.scaled_zero_points.len() * 4
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn native_pack_governed_u8_decode_charges_and_reuses_the_actual_selected_cache() {
    let _probe = lock_dispatch_probe();
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let (k, n, block) = (33usize, 3usize, 16usize);
    let b = Owned::u8(&[n, 3, block], &[0x39; 144]);
    let scales = Owned::f16(&[n, 3], &[0.125; 9]);
    let points = Owned::u8(&[n, 3], &[0x12; 9]);
    let a = Owned::f32(&[1, k], &vec![0.25; k]);
    let mut probe = test_kernel(k, n, block);
    probe.bits = 8;
    let (bytes, peak) = probe
        .native_preparation_bytes(
            NativePackLayout::U8,
            &b.view(),
            &scales.view(),
            Some(&points.view()),
            false,
        )
        .unwrap();
    for retained in [false, true] {
        for capacity in [peak - 1, peak] {
            let (governor, resources) = governed_dense_resources(capacity, 0);
            let mut kernel =
                MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
                    .create(&governed_dense_node(k, n, 8, block), &[])
                    .unwrap();
            kernel.set_constant_inputs(&[false, retained, retained, retained]);
            let mut blocker = None;
            for _ in 0..3 {
                let mut output = Owned::zeros_f32(&[1, n]);
                let result = kernel.execute_prepared(
                    &[a.view(), b.view(), scales.view(), points.view()],
                    &mut [output.view_mut()],
                );
                let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
                if capacity < peak {
                    assert!(matches!(
                        result,
                        Err(EpError::Memory(
                            nxrt_memory_api::MemoryError::TierExhausted { .. }
                        ))
                    ));
                    assert!(concrete.native_packs.packed_u8_weight.get().is_none());
                    assert_eq!(governor.used(Tier::Host), 0);
                } else {
                    result.unwrap();
                    // Independent wire semantics: (57 - 18) * .125 * .25 per K.
                    assert_eq!(output.to_f32(), vec![k as f32 * 39.0 * 0.125 * 0.25; n]);
                    assert_eq!(
                        concrete.native_packs.packed_u8_weight.get().is_some(),
                        retained
                    );
                    if retained && blocker.is_none() {
                        assert_eq!(governor.used(Tier::Host), bytes as u64);
                        blocker = Some(
                            governor
                                .reserve(
                                    Tier::Host,
                                    (peak - bytes) as u64,
                                    MemoryRole::KvCache,
                                    HolderId::new(2),
                                )
                                .unwrap(),
                        );
                    }
                    assert_eq!(
                        governor.used(Tier::Host),
                        if retained { peak as u64 } else { 0 }
                    );
                }
            }
            drop(blocker);
            drop(kernel);
            assert_eq!(governor.used(Tier::Host), 0);
        }
    }
}

#[test]
fn native_pack_preparation_never_builds_before_grant_and_refunds_builder_failure() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    static BUILDS: AtomicUsize = AtomicUsize::new(0);
    struct Broken;
    impl NativePackedWeight for Broken {
        const LAYOUT: NativePackLayout = NativePackLayout::Wire;
        fn build(
            _kernel: &MatMulNBitsKernel,
            _packed: &TensorView,
            _scales: &TensorView,
            _points: Option<&TensorView>,
        ) -> Result<Self> {
            BUILDS.fetch_add(1, Ordering::Relaxed);
            Err(error(
                "fixture native preparation failed; restore its builder",
            ))
        }
    }
    let b = Owned::u8(&[1, 1, 8], &[0x39; 8]);
    let scales = Owned::f32(&[1, 1], &[0.125]);
    for capacity in [0, 12] {
        let (governor, resources) = governed_dense_resources(capacity, 0);
        let mut kernel = test_kernel(16, 1, 16);
        kernel.weight_memory = resources.weight_memory().clone();
        let cache = NativeWeightCache::<Broken>::new(resources.weight_memory());
        let failure = kernel
            .load_native_weight(&cache, true, &b.view(), &scales.view(), None)
            .err()
            .unwrap();
        if capacity == 0 {
            assert!(matches!(
                failure,
                EpError::Memory(nxrt_memory_api::MemoryError::TierExhausted { .. })
            ));
            assert_eq!(BUILDS.load(Ordering::Relaxed), 0);
        } else {
            assert!(failure.to_string().contains("restore its builder"));
            assert_eq!(BUILDS.load(Ordering::Relaxed), 1);
        }
        assert!(cache.get().is_none());
        assert_eq!(governor.used(Tier::Host), 0);
    }
    let mut kernel = test_kernel(usize::MAX, 17, 16);
    for layout in [
        NativePackLayout::Int8,
        NativePackLayout::U8,
        NativePackLayout::Kai,
    ] {
        kernel.bits = if matches!(layout, NativePackLayout::U8) {
            8
        } else {
            4
        };
        let failure = kernel
            .native_preparation_bytes(layout, &b.view(), &scales.view(), None, false)
            .unwrap_err();
        assert!(failure.to_string().contains("overflows"), "{failure}");
    }
}

#[test]
fn compact_nbits_preparation_grants_cover_owned_payloads_and_conversion_peak() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let (k, n, block) = (33usize, 3usize, 16usize);
    let blocks = k.div_ceil(block);
    let b = Owned::u8(&[n, blocks, block / 4], &vec![0x39; n * blocks * block / 4]);
    let points = Owned::u8(
        &[n, blocks.div_ceil(4)],
        &vec![0x12; n * blocks.div_ceil(4)],
    );
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let scales = match dtype {
            DataType::Float16 => Owned::f16(&[n, blocks], &vec![0.125; n * blocks]),
            _ => Owned::bf16(&[n, blocks], &vec![0.125; n * blocks]),
        };
        let (bytes, peak) =
            nbits_preparation_bytes(&b.view(), &scales.view(), Some(&points.view()), false)
                .unwrap();
        assert_eq!(bytes, n * blocks * (block / 4 + 4) + n * blocks.div_ceil(4));
        assert_eq!(peak, bytes + n * blocks * 2);
        let (governor, resources) = governed_dense_resources(peak, 0);
        let owner =
            MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
                .create(&governed_dense_node(k, n, 2, block), &[])
                .unwrap();
        let kernel = owner.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
        let dynamic = kernel
            .resolve_nbits_operand(&b.view(), &scales.view(), Some(&points.view()), false)
            .unwrap();
        assert!(matches!(
            dynamic,
            PackedNBitsOperand::Prepared(PreparedWeightRef::Owned(_))
        ));
        assert_eq!(governor.used(Tier::Host), bytes as u64);
        assert_eq!(dynamic.view().scales, &[0.125; 9]);
        assert!(kernel.native_packs.packed_nbits_weight.get().is_none());
        drop(dynamic);
        assert_eq!(governor.used(Tier::Host), 0);
        let bv = b.view();
        let sv = scales.view();
        let zv = points.view();
        let first = kernel
            .resolve_nbits_operand(&bv, &sv, Some(&zv), true)
            .unwrap();
        assert_eq!(governor.used(Tier::Host), bytes as u64);
        let blocker = governor
            .reserve(
                Tier::Host,
                (peak - bytes) as u64,
                MemoryRole::KvCache,
                HolderId::new(2),
            )
            .unwrap();
        let second = kernel
            .resolve_nbits_operand(&bv, &sv, Some(&zv), true)
            .unwrap();
        assert_eq!(first.view().values.as_ptr(), second.view().values.as_ptr());
        assert_eq!(first.view().scales.as_ptr(), second.view().scales.as_ptr());
        assert_eq!(
            governor.used(Tier::Host),
            peak as u64,
            "a warm prepared hit must not need another grant"
        );
        drop(blocker);
        // The kernel owns the retained grant, not either call-scoped view.
        drop(first);
        drop(second);
        assert_eq!(governor.used(Tier::Host), bytes as u64);
        drop(owner);
        assert_eq!(governor.used(Tier::Host), 0);
    }
}

#[test]
fn compact_nbits_preparation_serializes_cold_fills_under_one_payload_budget() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let b = Owned::u8(&[3, 3, 4], &[0x39; 36]);
    let scales = Owned::f16(&[3, 3], &[0.125; 9]);
    let (bytes, peak) = nbits_preparation_bytes(&b.view(), &scales.view(), None, false).unwrap();
    let (governor, resources) = governed_dense_resources(peak, 0);
    let owner = MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
        .create(&governed_dense_node(33, 3, 2, 16), &[])
        .unwrap();
    let kernel = owner.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
    let start = std::sync::Barrier::new(16);
    let pointers = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..16)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    let bv = b.view();
                    let sv = scales.view();
                    let prepared = kernel.resolve_nbits_operand(&bv, &sv, None, true).unwrap();
                    assert_eq!(prepared.view().scales, &[0.125; 9]);
                    prepared.view().values.as_ptr() as usize
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(pointers.iter().all(|p| *p == pointers[0]));
    assert_eq!(governor.used(Tier::Host), bytes as u64);
    drop(owner);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn compact_nbits_preparation_sizes_placement_and_rejects_invalid_dtype_before_grants() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let b = Owned::u8(&[3, 3, 4], &[0x39; 36]);
    let scales = Owned::f16(&[3, 3], &[0.125; 9]);
    let (bytes, peak) = nbits_preparation_bytes(&b.view(), &scales.view(), None, true).unwrap();
    assert_eq!(bytes, 72);
    assert_eq!(
        peak, 144,
        "first-touch may overlap whole source/destination payloads"
    );
    let bad = Owned::i32(&[3, 3], &[1; 9]);
    let (governor, resources) = governed_dense_resources(0, 0);
    let owner = MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
        .create(&governed_dense_node(33, 3, 2, 16), &[])
        .unwrap();
    let kernel = owner.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
    let failure = kernel
        .resolve_nbits_operand(&b.view(), &bad.view(), None, true)
        .err()
        .unwrap();
    assert!(
        failure
            .to_string()
            .contains("scales has unsupported dtype Int32"),
        "{failure}"
    );
    assert_eq!(governor.used(Tier::Host), 0);
    assert!(kernel.native_packs.packed_nbits_weight.get().is_none());
    let floats = Owned::f32(&[1], &[0.125]);
    let fv = floats.view();
    let bv = b.view();
    let borrowed = kernel.resolve_nbits_operand(&bv, &fv, None, false).unwrap();
    assert_eq!(borrowed.view().values.as_ptr(), bv.data_ptr::<u8>());
    assert_eq!(
        governor.used(Tier::Host),
        0,
        "wire borrowing needs no Host headroom"
    );
    drop(borrowed);
    // Sizing only: synthetic metadata must be rejected before any read or allocation.
    let shape = [usize::MAX / 4 + 1];
    let mut huge = floats.view();
    huge.shape = &shape;
    huge.strides = &[1];
    let failure = nbits_preparation_bytes(&bv, &huge, None, false).unwrap_err();
    assert!(failure.to_string().contains("byte count overflows usize"));
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn compact_nbits_preparation_refusals_keep_cache_empty_and_borrowing_unfunded() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let (k, n, block) = (33usize, 3usize, 16usize);
    let b = Owned::u8(&[n, 3, block / 4], &[0x39; 36]);
    let half = Owned::f16(&[n, 3], &[0.125; 9]);
    let scales = Owned::f32(&[n, 3], &[0.125; 9]);
    let (bytes, peak) = nbits_preparation_bytes(&b.view(), &half.view(), None, false).unwrap();
    assert!(peak > bytes);
    let (governor, resources) = governed_dense_resources(peak - 1, 0);
    let owner = MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
        .create(&governed_dense_node(k, n, 2, block), &[])
        .unwrap();
    let kernel = owner.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
    for retained in [false, true] {
        assert!(matches!(
            kernel.resolve_nbits_operand(&b.view(), &half.view(), None, retained),
            Err(EpError::Memory(
                nxrt_memory_api::MemoryError::TierExhausted { .. }
            ))
        ));
        assert!(kernel.native_packs.packed_nbits_weight.get().is_none());
        assert_eq!(governor.used(Tier::Host), 0);
    }
    let bv = b.view();
    let sv = scales.view();
    let borrowed = kernel.resolve_nbits_operand(&bv, &sv, None, true).unwrap();
    assert_eq!(borrowed.view().values.as_ptr(), bv.data_ptr::<u8>());
    assert_eq!(borrowed.view().scales.as_ptr(), sv.data_ptr::<f32>());
    assert_eq!(governor.used(Tier::Host), 0);
    assert!(kernel.native_packs.packed_nbits_weight.get().is_none());
}

#[test]
fn compact_nbits_governed_execution_funds_constant_and_dynamic_half_scale_weights() {
    let _probe = lock_dispatch_probe();
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let (k, n, block) = (33usize, 3usize, 16usize);
    let packed = vec![0x39; 36];
    let scale_values = vec![0.125; 9];
    let b = Owned::u8(&[n, 3, 4], &packed);
    let scales = Owned::f16(&[n, 3], &scale_values);
    let (bytes, peak) = nbits_preparation_bytes(&b.view(), &scales.view(), None, false).unwrap();
    let dequantized = dequantize_2bit_reference(&packed, &scale_values, None, n, k, block);
    for retained in [false, true] {
        for capacity in [peak - 1, peak] {
            let (governor, resources) = governed_dense_resources(capacity, 0);
            let mut kernel =
                MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
                    .create(&governed_dense_node(k, n, 2, block), &[])
                    .unwrap();
            kernel.set_constant_inputs(&[false, retained, retained]);
            for m in [1, 4] {
                let a = Owned::f32(&[m, k], &vec![0.25; m * k]);
                let mut y = Owned::zeros_f32(&[m, n]);
                let outcome = kernel
                    .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()]);
                if capacity < peak {
                    assert!(matches!(
                        outcome,
                        Err(EpError::Memory(
                            nxrt_memory_api::MemoryError::TierExhausted { .. }
                        ))
                    ));
                    assert_eq!(governor.used(Tier::Host), 0);
                    assert!(
                        kernel
                            .as_any()
                            .downcast_ref::<MatMulNBitsKernel>()
                            .unwrap()
                            .native_packs
                            .packed_nbits_weight
                            .get()
                            .is_none()
                    );
                } else {
                    outcome.unwrap();
                    assert_close(
                        &y.to_f32(),
                        &reference(&vec![0.25; m * k], &dequantized, m, k, n),
                    );
                    assert_eq!(
                        governor.used(Tier::Host),
                        if retained { bytes as u64 } else { 0 }
                    );
                }
            }
            drop(kernel);
            assert_eq!(governor.used(Tier::Host), 0);
        }
    }
}

#[test]
fn compact_nbits_wire_borrows_offsets_and_prepares_strided_operands_once() {
    let (k, n, block) = (33usize, 3usize, 16usize);
    let blocks = k.div_ceil(block);
    let values = vec![0x39; n * blocks * block / 4];
    let scales = vec![0.125; n * blocks];
    let points = vec![0x12; n * blocks.div_ceil(4)];
    for mask in 0..8 {
        let steps: [usize; 3] = std::array::from_fn(|i| 1 + ((mask >> i) & 1));
        let padded_bytes = |data: &[u8], step: usize| {
            let mut bytes = vec![0; 1 + data.len() * step];
            for (i, &value) in data.iter().enumerate() {
                bytes[1 + i * step] = value;
            }
            Owned::u8(&[bytes.len()], &bytes)
        };
        let b = padded_bytes(&values, steps[0]);
        let z = padded_bytes(&points, steps[2]);
        let mut floats = vec![0.0; 1 + scales.len() * steps[1]];
        for (i, &value) in scales.iter().enumerate() {
            floats[1 + i * steps[1]] = value;
        }
        let scale = Owned::f32(&[floats.len()], &floats);
        let shapes = [[values.len()], [scales.len()], [points.len()]];
        let strides = steps.map(|step| [step as i64]);
        let mut bv = b.view();
        bv.shape = &shapes[0];
        bv.strides = &strides[0];
        bv.byte_offset = 1;
        let mut sv = scale.view();
        sv.shape = &shapes[1];
        sv.strides = &strides[1];
        sv.byte_offset = 4;
        let mut zv = z.view();
        zv.shape = &shapes[2];
        zv.strides = &strides[2];
        zv.byte_offset = 1;
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::MemoryAuthority;
        let bytes = values.len() + scales.len() * 4 + points.len();
        let (governor, resources) = governed_dense_resources(bytes, 0);
        let mut kernel = test_kernel(k, n, block);
        kernel.weight_memory = resources.weight_memory().clone();
        let first = kernel
            .resolve_nbits_operand(&bv, &sv, Some(&zv), true)
            .unwrap();
        let first = first.view();
        assert_eq!(first.values, values);
        assert_eq!(first.scales, scales);
        assert_eq!(first.zero_points.unwrap(), points);
        assert_eq!(
            kernel.native_packs.packed_nbits_weight.get().is_none(),
            mask == 0
        );
        assert_eq!(
            governor.used(Tier::Host),
            if mask == 0 { 0 } else { bytes as u64 }
        );
        if mask == 0 {
            assert_eq!(first.values.as_ptr(), bv.data_ptr::<u8>());
            assert_eq!(first.scales.as_ptr(), sv.data_ptr::<f32>());
            assert_eq!(first.zero_points.unwrap().as_ptr(), zv.data_ptr::<u8>());
        }
        let second = kernel
            .resolve_nbits_operand(&bv, &sv, Some(&zv), true)
            .unwrap();
        assert_eq!(first.values.as_ptr(), second.view().values.as_ptr());
        assert_eq!(first.scales.as_ptr(), second.view().scales.as_ptr());
    }
}

#[test]
fn compact_nbits_wire_half_scales_preserve_constant_preparation_and_dynamic_ownership() {
    let kernel = test_kernel(32, 3, 16);
    let b = Owned::u8(&[3, 2, 4], &[0x39; 24]);
    let scale_values = [0.125; 6];
    for scales in [
        Owned::f16(&[3, 2], &scale_values),
        Owned::bf16(&[3, 2], &scale_values),
    ] {
        let dynamic = kernel
            .resolve_nbits_operand(&b.view(), &scales.view(), None, false)
            .unwrap();
        assert!(matches!(
            dynamic,
            PackedNBitsOperand::Prepared(PreparedWeightRef::Owned(_))
        ));
        assert_eq!(dynamic.view().scales, scale_values);
        assert!(kernel.native_packs.packed_nbits_weight.get().is_none());
    }
    let half = Owned::f16(&[3, 2], &scale_values);
    let first = kernel
        .resolve_nbits_operand(&b.view(), &half.view(), None, true)
        .unwrap();
    let second = kernel
        .resolve_nbits_operand(&b.view(), &half.view(), None, true)
        .unwrap();
    assert_eq!(first.view().scales.as_ptr(), second.view().scales.as_ptr());
    assert!(kernel.native_packs.packed_nbits_weight.get().is_some());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn compact_nbits_accuracy4_nibble_route_borrows_wire_operands() {
    let _probe = lock_dispatch_probe();
    let block = 32;
    if !int4_nibble::supported(block) || selected_dot_kernel().uses_vnni_int4_direct() {
        return;
    }
    // This driver is selected after the MLAS research route. Test the native
    // compact kernel directly as well so the reference feature cannot hide it.
    let (k, n, m) = (45usize, 5usize, 3usize);
    let weights: Vec<f32> = (0..k * n).map(|i| (i % 17) as f32 / 9.0 - 1.0).collect();
    for asymmetric in [false, true] {
        let (bytes, scale_values, points, _) = quantize(&weights, n, k, block, asymmetric);
        let b = Owned::u8(&[n, 2, block / 2], &bytes);
        let scales = Owned::f32(&[n, 2], &scale_values);
        let z = points.as_ref().map(|p| Owned::u8(&[n, 1], p));
        let kernel = accuracy4_kernel(k, n, block);
        let zv = z.as_ref().map(Owned::view);
        let operand = kernel
            .resolve_nbits_operand(&b.view(), &scales.view(), zv.as_ref(), false)
            .unwrap();
        let borrowed = operand.view();
        assert_eq!(borrowed.values.as_ptr(), b.view().data_ptr::<u8>());
        let owned = kernel
            .prepack_nbits_weight(&b.view(), &scales.view(), zv.as_ref())
            .unwrap();
        let activations = vec![0.25; m * k];
        let mut actual = vec![0.0; m * n];
        let mut control = actual.clone();
        int4_nibble_matmul(&activations, &borrowed, &mut actual, m, k, n, block);
        int4_nibble_matmul(&activations, &owned.view(), &mut control, m, k, n, block);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            control.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(prepack_cache_ptr(&kernel).is_none());
    }
}

#[test]
fn compact_nbits_wire_dynamic_execution_reads_each_calls_source() {
    let _probe = lock_dispatch_probe();
    let (k, n, block) = (33usize, 5usize, 16usize);
    let blocks = k.div_ceil(block);
    for constant in [false, true] {
        let mut kernel = test_kernel(k, n, block);
        kernel.bits = 2;
        kernel.set_constant_inputs(&[false, constant, constant, constant]);
        for m in [1, 4] {
            let a = Owned::f32(&[m, k], &vec![0.25; m * k]);
            for byte in [0x39u8, 0x93] {
                // Constant inputs use a fresh kernel when the value changes;
                // dynamic inputs reuse the same kernel across both values.
                let mut constant_kernel = test_kernel(k, n, block);
                constant_kernel.bits = 2;
                constant_kernel.set_constant_inputs(&[false, true, true, true]);
                let active = if constant { &constant_kernel } else { &kernel };
                let bytes = vec![byte; n * blocks * block / 4];
                let scale_values = vec![0.125; n * blocks];
                let points = vec![0x12; n * blocks.div_ceil(4)];
                let b = Owned::u8(&[n, blocks, block / 4], &bytes);
                let scales = Owned::f32(&[n, blocks], &scale_values);
                let z = Owned::u8(&[n, blocks.div_ceil(4)], &points);
                let mut y = Owned::zeros_f32(&[m, n]);
                let inputs = [a.view(), b.view(), scales.view(), z.view()];
                for _ in 0..2 {
                    active
                        .execute_prepared(&inputs, &mut [y.view_mut()])
                        .unwrap();
                    let dequantized = dequantize_2bit_reference(
                        &bytes,
                        &scale_values,
                        Some(&points),
                        n,
                        k,
                        block,
                    );
                    assert_close(
                        &y.to_f32(),
                        &reference(&vec![0.25; m * k], &dequantized, m, k, n),
                    );
                    assert!(prepack_cache_ptr(active).is_none());
                }
            }
        }
    }
}
