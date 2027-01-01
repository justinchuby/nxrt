use super::*;

#[test]
fn weight_cache_disabled_and_oversize_entries_are_not_retained() {
    let packed = Owned::u8(&[4], &[1, 2, 3, 4]);
    let identity = DenseWeightIdentity::default();
    let packed_view = packed.view();
    let key = identity
        .resolve(&packed_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            PackedByteSource::full(OP, &packed_view)?.digest()
        })
        .unwrap();

    for limit in [0, 15] {
        let cache = WeightCache::<DenseWeightCacheKey>::with_limit(limit);
        for expected_builds in 1..=2 {
            let (_, status) = cache
                .test_get_or_insert_with(key.as_ref(), || Ok(vec![1.0, 2.0, 3.0, 4.0]))
                .unwrap();
            assert_eq!(status, WeightCacheStatus::MissNotStored);
            assert_eq!(cache.stats(), (0, 0));
            assert_eq!(cache.activity(), (0, expected_builds));
        }
    }
}

#[test]
fn dense_weight_identity_failed_digest_is_not_published_and_warm_views_are_validated() {
    let packed = Owned::u8(&[4], &[1, 2, 3, 4]);
    let view = packed.view();
    let identity = DenseWeightIdentity::default();
    let error = identity
        .resolve(&view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            Err(EpError::KernelFailed(
                "digest source unavailable; rebind packed storage".into(),
            ))
        })
        .unwrap_err();
    assert!(error.to_string().contains("rebind packed storage"));
    assert_eq!(identity.stats(), (0, 0));
    let key = identity
        .resolve(&view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            PackedByteSource::full(OP, &view)?.digest()
        })
        .unwrap();
    assert_eq!(identity.stats(), (1, 4));
    let mut invalid = view;
    invalid.dtype = DataType::Float32;
    let error = identity
        .resolve(&invalid, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            unreachable!("invalid warm descriptor cannot request payload")
        })
        .unwrap_err();
    assert!(
        error.to_string().contains("Host-accessible Uint8"),
        "{error}"
    );
    let repeated = identity
        .resolve(&view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            unreachable!("failed warm validation cannot evict a valid key")
        })
        .unwrap();
    assert!(Arc::ptr_eq(&key, &repeated));
    assert_eq!(identity.stats(), (1, 4));
}

#[test]
fn dense_weight_identity_rekeys_when_the_constant_source_changes() {
    let first = Owned::u8(&[4], &[1, 2, 3, 4]);
    let second = Owned::u8(&[4], &[4, 3, 2, 1]);
    let identity = DenseWeightIdentity::default();
    let first_view = first.view();
    let first_key = identity
        .resolve(&first_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            PackedByteSource::full(OP, &first_view)?.digest()
        })
        .unwrap();
    let repeated_key = identity
        .resolve(&first_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            unreachable!("stable identity must not request the payload again")
        })
        .unwrap();
    assert!(Arc::ptr_eq(&first_key, &repeated_key));

    let second_view = second.view();
    let second_key = identity
        .resolve(&second_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            PackedByteSource::full(OP, &second_view)?.digest()
        })
        .unwrap();
    assert_ne!(first_key, second_key);
    assert_eq!(
        identity.stats(),
        (1, 8),
        "each observable source identity must be hashed exactly once"
    );
}

#[test]
fn dense_weight_identity_uses_mmap_owner_metadata_not_just_address() {
    let packed = Owned::u8(&[4], &[1, 2, 3, 4]);
    let identity = DenseWeightIdentity::default();
    let first_view = packed.view().with_backing(TensorBacking::ExternalMmap(
        nxrt_ep_api::ExternalMmapRegion {
            mapping_id: 41,
            offset: 128,
            len: 4,
        },
    ));
    let first_key = identity
        .resolve(&first_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            PackedByteSource::full(OP, &first_view)?.digest()
        })
        .unwrap();
    let second_view = packed.view().with_backing(TensorBacking::ExternalMmap(
        nxrt_ep_api::ExternalMmapRegion {
            mapping_id: 42,
            offset: 128,
            len: 4,
        },
    ));
    let second_key = identity
        .resolve(&second_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            PackedByteSource::full(OP, &second_view)?.digest()
        })
        .unwrap();
    assert_ne!(first_key, second_key);
    assert_eq!(identity.stats(), (1, 8));
}

#[test]
fn weight_cache_env_parser_handles_disable_whitespace_and_overflow() {
    assert_eq!(parse_dense_weight_cache_bytes(Some("0")), 0);
    assert_eq!(parse_dense_weight_cache_bytes(Some(" 4096 ")), 4096);
    assert_eq!(
        parse_dense_weight_cache_bytes(Some("184467440737095516160")),
        DEFAULT_DENSE_WEIGHT_CACHE_BYTES
    );
    assert_eq!(
        parse_dense_weight_cache_bytes(Some("not-a-number")),
        DEFAULT_DENSE_WEIGHT_CACHE_BYTES
    );
    assert_eq!(
        parse_dense_weight_cache_bytes(None),
        DEFAULT_DENSE_WEIGHT_CACHE_BYTES
    );
}

#[test]
fn weight_cache_concurrent_miss_builds_once() {
    use std::sync::Barrier;

    let cache = std::sync::Arc::new(WeightCache::<DenseWeightCacheKey>::with_limit(1024));
    let packed = Owned::u8(&[4], &[9, 8, 7, 6]);
    let identity = DenseWeightIdentity::default();
    let packed_view = packed.view();
    let key = identity
        .resolve(&packed_view, BlockFormat::Mxfp4, 4, 1, 0, None, || {
            PackedByteSource::full(OP, &packed_view)?.digest()
        })
        .unwrap();
    let builds = std::sync::Arc::new(AtomicUsize::new(0));
    let barrier = std::sync::Arc::new(Barrier::new(4));
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let cache = std::sync::Arc::clone(&cache);
            let builds = std::sync::Arc::clone(&builds);
            let barrier = std::sync::Arc::clone(&barrier);
            let key = Arc::clone(&key);
            scope.spawn(move || {
                barrier.wait();
                let _ = cache
                    .test_get_or_insert_with(key.as_ref(), || {
                        builds.fetch_add(1, Ordering::Relaxed);
                        Ok(vec![1.0, 2.0, 3.0, 4.0])
                    })
                    .unwrap();
            });
        }
    });
    assert_eq!(
        builds.load(Ordering::Relaxed),
        1,
        "concurrent cache miss for the same immutable weight must build once"
    );
}

#[test]
fn packed_epilogue_apply_in_place_routes_through_task_runtime_and_respects_rayon_pool() {
    let len = 12_345usize;
    let seed: Vec<f32> = (0..len)
        .map(|i| ((i as i32 % 97) - 48) as f32 * 0.0625)
        .collect();

    let mut expected = seed.clone();
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| PackedEpilogue::GeluErf.apply_in_place(&mut expected));

    // Production path outside Rayon: must dispatch via `task_runtime` rather than global Rayon.
    let mut actual_native = seed.clone();
    let native_obs = fused_fp32::ShardObserver::new(0);
    let before = crate::task_runtime::testing::counters();
    fused_fp32::with_shard_observer(&native_obs, || {
        PackedEpilogue::GeluErf.apply_in_place(&mut actual_native);
    });
    let after = crate::task_runtime::testing::counters();
    assert_eq!(actual_native, expected);
    // Serial execution bypasses the tile dispatcher.
    assert_eq!(
        native_obs.tiles_claimed(),
        if crate::task_runtime::width() > 1 {
            4
        } else {
            0
        }
    );
    if crate::task_runtime::width() > 1 {
        assert!(
            (after.dispatches - before.dispatches) + (after.slot_exhausted - before.slot_exhausted)
                >= 1,
            "PackedEpilogue::apply_in_place outside Rayon must enter task_runtime"
        );
    }

    // Explicit Rayon test pool path: must execute on the caller's Rayon pool within its width.
    let mut actual_rayon = seed;
    let rayon_obs = fused_fp32::ShardObserver::new(5);
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            fused_fp32::with_shard_observer(&rayon_obs, || {
                PackedEpilogue::GeluErf.apply_in_place(&mut actual_rayon);
            });
        });
    assert_eq!(actual_rayon, expected);
    assert_eq!(rayon_obs.tiles_claimed(), 4);
    assert!(
        rayon_obs.peak_active() <= 3,
        "Rayon epilogue peak active shards {} exceeded pool width 3",
        rayon_obs.peak_active()
    );
}

#[test]
#[ignore = "representative CPU throughput benchmark; run with --release -- --ignored"]
fn benchmark_prefill_4096x4096_m64() {
    use std::hint::black_box;
    use std::time::Instant;

    const M: usize = 64;
    const K: usize = 4096;
    const N: usize = 4096;

    for format in [BlockFormat::Mxfp4, BlockFormat::Iq4Nl] {
        let block_bytes = format.block_bytes();
        let blocks = K.div_ceil(format.qk());
        let mut packed = vec![0u8; N * blocks * block_bytes];
        for (index, block) in packed.chunks_exact_mut(block_bytes).enumerate() {
            match format {
                BlockFormat::Mxfp4 => block[0] = 128,
                BlockFormat::Iq4Nl => {
                    block[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
                }
                _ => unreachable!(),
            }
            for (offset, byte) in block[block_bytes - format.qk() / 2..]
                .iter_mut()
                .enumerate()
            {
                *byte = index.wrapping_mul(17).wrapping_add(offset * 29) as u8;
            }
        }
        let packed = Owned::u8(&[N, blocks, block_bytes], &packed);
        let kernel = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic: ActivationArithmetic::Float32,
            k: K,
            n: N,
            format,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::default()),
        };

        let decode_start = Instant::now();
        let weight = black_box(kernel.dequantize_weight_kn(&packed.view()).unwrap());
        let decode = decode_start.elapsed();
        let activations: Vec<f32> = (0..M * K)
            .map(|index| (index % 31) as f32 * (1.0 / 31.0))
            .collect();
        let mut result = vec![0.0f32; M * N];
        let gemm_start = Instant::now();
        gemm_with_backend(
            crate::backend::CpuBackend::from_env().unwrap(),
            black_box(&activations),
            black_box(&weight),
            black_box(&mut result),
            M,
            K,
            N,
        )
        .unwrap();
        let gemm_time = gemm_start.elapsed();
        let gflops = 2.0 * M as f64 * K as f64 * N as f64 / gemm_time.as_secs_f64() / 1.0e9;
        eprintln!(
            "{format:?}: decode={:.1} ms prefill={:.1} ms ({gflops:.1} GFLOP/s)",
            decode.as_secs_f64() * 1.0e3,
            gemm_time.as_secs_f64() * 1.0e3,
        );
        black_box(result);
    }
}

#[test]
fn derived_block_weight_state_shares_funding_without_a_semantic_codec() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let (k, n) = (32, 2);
    let bytes = (k * n * 4) as u64;
    let books = MemoryLedger::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, bytes, 0));
    let resources = crate::CpuMemoryResources::new(
        crate::DerivedWeightMemory::governed(&books, HolderId::new(41)).unwrap(),
        crate::CpuWeightCacheLimits {
            dense_bytes: bytes as usize,
            ..Default::default()
        },
    )
    .unwrap();
    let provider = CpuExecutionProvider::with_resources(resources).unwrap();
    let (graph, node) = model_node("mxfp4", &[1, k], &[n, 1, 17], &[1, n], k, n, false);
    assert!(
        provider
            .create_node_run_state(graph.node(node), 1)
            .unwrap()
            .is_none()
    );
    let mut owner = provider
        .get_kernel(graph.node(node), &[vec![1, k]], 1)
        .unwrap();
    let mut peer = provider
        .get_kernel(graph.node(node), &[vec![2, k]], 1)
        .unwrap();
    owner.set_constant_inputs(&[false, true]);
    peer.set_constant_inputs(&[false, true]);
    let mut semantic_bindings = 0;
    owner
        .bind_node_run_state(&mut |state| {
            semantic_bindings += 1;
            state
        })
        .unwrap();
    assert_eq!(
        semantic_bindings, 0,
        "derived cache is not a semantic participant"
    );
    let input = Owned::f32(&[1, k], &vec![0.0625; k]);
    let weights = Owned::u8(&[n, 1, 17], &packed_for_format(BlockFormat::Mxfp4, 1, n, k));
    let mut output = Owned::zeros_f32(&[1, n]);
    owner
        .execute_prepared(&[input.view(), weights.view()], &mut [output.view_mut()])
        .unwrap();
    assert_eq!(books.used(Tier::Host), bytes);
    assert!(
        peer.adopt_shareable_constant_state(owner.shareable_constant_state().unwrap())
            .unwrap()
    );
    let input_rows = Owned::f32(&[2, k], &vec![0.0625; 2 * k]);
    let mut rows = Owned::zeros_f32(&[2, n]);
    peer.execute_prepared(&[input_rows.view(), weights.view()], &mut [rows.view_mut()])
        .unwrap();
    assert_eq!(rows.to_f32(), output.to_f32().repeat(2));
    assert_eq!(
        books.used(Tier::Host),
        bytes,
        "one physical backing has one actual grant"
    );
    let foreign = CpuExecutionProvider::with_resources(
        crate::CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&books, HolderId::new(41)).unwrap(),
            crate::CpuWeightCacheLimits {
                dense_bytes: bytes as usize,
                ..Default::default()
            },
        )
        .unwrap(),
    )
    .unwrap();
    let mut foreign_kernel = foreign.get_kernel(graph.node(node), &[], 1).unwrap();
    let error = foreign_kernel
        .adopt_shareable_constant_state(owner.shareable_constant_state().unwrap())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("different derived-weight grant source")
    );
    drop(owner);
    assert_eq!(books.used(Tier::Host), bytes);
    drop(peer);
    assert_eq!(books.used(Tier::Host), 0);
}
