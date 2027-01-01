use super::*;

#[test]
fn matmulnbits_partition_scales_with_pool_size_and_work() {
    let chunk = |threads, n, k| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| output_chunk_len(n, k))
    };

    assert_eq!(chunk(1, 4864, 896), 4864);
    assert_eq!(chunk(24, 16, 32), 16);
    assert_eq!(chunk(24, 896, 896), 36);
    assert_eq!(chunk(48, 896, 896), 36);
    assert_eq!(chunk(96, 896, 896), 896);
    assert_eq!(chunk(96, 4864, 896), 4864);
    assert_eq!(chunk(96, 151_936, 896), 1583);
}

#[test]
fn decode_thread_count_defaults_invalid_values_and_clamps() {
    assert_eq!(resolve_decode_threads(None, 96), Some(8));
    assert_eq!(resolve_decode_threads(None, 4), Some(3));
    assert_eq!(resolve_decode_threads(None, 8), Some(4));
    assert_eq!(resolve_decode_threads(None, 1), Some(1));
    assert_eq!(resolve_decode_threads(Some(""), 96), Some(8));
    assert_eq!(resolve_decode_threads(Some("0"), 8), None);
    assert_eq!(resolve_decode_threads(Some("4"), 96), Some(4));
    assert_eq!(resolve_decode_threads(Some("1000"), 96), Some(96));
    assert_eq!(resolve_decode_threads(Some("abc"), 96), Some(8));
    assert_eq!(resolve_decode_threads(Some("-4"), 4), Some(3));
    assert_eq!(resolve_decode_threads(Some("4"), 0), None);
}

#[test]
fn persistent_decode_thread_fallback_accounts_for_the_dispatcher() {
    // The persistent pool scales past the flat pool's 8-worker ceiling: unset
    // -> a dispatcher-inclusive half-logical budget, not the flat cap.
    assert_eq!(default_persistent_threads(96, None), Some(47));
    assert_eq!(default_persistent_threads(8, None), Some(3));
    assert_eq!(default_persistent_threads(4, None), Some(1));
    assert_eq!(default_persistent_threads(2, None), Some(1));
    assert_eq!(default_persistent_threads(1, None), Some(1));
    assert_eq!(default_persistent_threads(0, None), None);
    // Distinct from the flat default on a big host (47 vs 8) -- proving the
    // persistent path does not inherit the fork/join-bound cap.
    assert_ne!(
        default_persistent_threads(96, None),
        default_decode_threads(96)
    );
}

#[test]
fn pre_topology_fallback_never_assumes_a_dedicated_host() {
    // Physical-core discovery cannot widen this fallback. The later
    // policy-aware resolver is the only place explicit `spread` may select
    // the dedicated-host width.
    assert_eq!(default_persistent_threads(16, Some(16)), Some(7));
    assert_eq!(default_persistent_threads(32, Some(16)), Some(15));
    assert_eq!(default_persistent_threads(96, Some(48)), Some(47));
    assert_eq!(default_persistent_threads(4, Some(9)), Some(1));
    assert_eq!(default_persistent_threads(8, Some(0)), Some(3));
    assert_eq!(default_persistent_threads(16, None), Some(7));
}

#[test]
fn persistent_decode_threads_honor_env_and_opt_out() {
    // Unset -> the dispatcher-inclusive shared-host fallback, not the flat
    // cap. Production then applies the placement-aware resolver.
    assert_eq!(resolve_persistent_decode_threads(None, 96), Some(47));
    assert_eq!(resolve_persistent_decode_threads(Some(""), 96), Some(47));
    // Explicit `0` opts out of the bounded pool (flat legacy path).
    assert_eq!(resolve_persistent_decode_threads(Some("0"), 96), None);
    // An explicit positive count is honored and clamped to the host.
    assert_eq!(resolve_persistent_decode_threads(Some("32"), 96), Some(32));
    assert_eq!(resolve_persistent_decode_threads(Some("1"), 96), Some(1));
    assert_eq!(
        resolve_persistent_decode_threads(Some("1000"), 96),
        Some(96)
    );
    // Unparseable/negative values fall back to the persistent default.
    assert_eq!(resolve_persistent_decode_threads(Some("abc"), 96), Some(47));
    assert_eq!(resolve_persistent_decode_threads(Some("-4"), 8), Some(3));
    assert_eq!(resolve_persistent_decode_threads(Some("8"), 0), None);
}

#[test]
fn rayon_global_threads_bound_only_by_an_explicit_budget() {
    // Unset budget -> None: the default `available_parallelism()` sizing of
    // the global (native prefill) Rayon pool is left untouched (no regression).
    assert_eq!(resolve_rayon_global_threads(None, None, 96), None);
    assert_eq!(resolve_rayon_global_threads(None, Some(""), 96), None);
    // The programmatic override (`--cpu-cores N`) bounds the pool to N,
    // clamped to the host, and takes precedence over the environment.
    assert_eq!(resolve_rayon_global_threads(Some(8), None, 96), Some(8));
    assert_eq!(
        resolve_rayon_global_threads(Some(8), Some("2"), 96),
        Some(8)
    );
    assert_eq!(resolve_rayon_global_threads(Some(1000), None, 96), Some(96));
    // A positive env value bounds the pool when no override is set.
    assert_eq!(resolve_rayon_global_threads(None, Some("8"), 96), Some(8));
    assert_eq!(resolve_rayon_global_threads(None, Some(" 8 "), 96), Some(8));
    // The `=0` opt-out and unparseable values leave the default sizing.
    assert_eq!(resolve_rayon_global_threads(None, Some("0"), 96), None);
    assert_eq!(resolve_rayon_global_threads(None, Some("abc"), 96), None);
    // A zero override is not an explicit budget (the setter rejects 0).
    assert_eq!(resolve_rayon_global_threads(Some(0), Some("8"), 96), None);
    // A degenerate host reports no parallelism to bound.
    assert_eq!(resolve_rayon_global_threads(Some(8), None, 0), None);
}

#[test]
fn prefill_worker_names_survive_linux_comm_truncation() {
    // Linux stores `comm` in 15 bytes plus a NUL. A name longer than that
    // is silently truncated, which is how the `onnx-genai-`-prefixed
    // convention elsewhere in this crate loses its worker index. These
    // names must stay legible for every width the pool is built at, so
    // that a thread census can attribute them without guesswork.
    const COMM_LEN: usize = 15;
    for index in [0, 1, 9, 15, 31, 63, 99] {
        let name = prefill_worker_name(index);
        assert!(
            name.len() <= COMM_LEN,
            "`{name}` is {} bytes and would be truncated in /proc/<pid>/task/*/comm",
            name.len()
        );
        assert!(
            name.starts_with("nxgn-prefill-"),
            "unexpected prefix: {name}"
        );
        assert!(
            name.ends_with(&index.to_string()),
            "`{name}` lost its worker index"
        );
    }
    // Distinct workers must stay distinguishable.
    assert_ne!(prefill_worker_name(0), prefill_worker_name(1));
}

#[test]
fn explicit_budget_precedes_env_for_every_decode_pool() {
    assert_eq!(
        resolve_decode_threads_with_override(Some(6), Some("2"), 96),
        Some(6)
    );
    assert_eq!(
        resolve_persistent_decode_threads_with_override(Some(8), Some("32"), 96, None),
        Some(8)
    );
    assert_eq!(
        resolve_dense_decode_threads_with_override(Some(12), Some("0"), 96),
        Some(12)
    );
    assert_eq!(
        resolve_persistent_decode_threads_with_override(None, None, 96, None),
        Some(47),
        "the automatic fallback must reserve scheduler capacity for the dispatcher"
    );
}

#[test]
fn dense_decode_thread_default_scales_and_clamps() {
    // The dense-f32 MLAS path scales past the flat 8-cap but plateaus at the
    // memory-bandwidth knee, so the default is `available/4` clamped to
    // `[8, MAX_DENSE_DECODE_THREADS]` (topology-derived, rule 2).
    assert_eq!(default_dense_decode_threads(96), Some(24));
    assert_eq!(default_dense_decode_threads(128), Some(32)); // clamped to the cap
    assert_eq!(default_dense_decode_threads(64), Some(16));
    assert_eq!(default_dense_decode_threads(48), Some(12));
    assert_eq!(default_dense_decode_threads(16), Some(8)); // clamped up to the floor
    assert_eq!(default_dense_decode_threads(8), Some(8)); // floor never exceeds host
    assert_eq!(default_dense_decode_threads(4), Some(4)); // tiny host: use all cores
    assert_eq!(default_dense_decode_threads(1), Some(1));
    assert_eq!(default_dense_decode_threads(0), None);
    // Distinct from both the flat cap (8) and the persistent default (48) on
    // a big host: the dense path has its own bandwidth-tuned sizing.
    assert_ne!(default_dense_decode_threads(96), default_decode_threads(96));
    assert_ne!(
        default_dense_decode_threads(96),
        default_persistent_threads(96, None)
    );
}

#[test]
fn dense_decode_threads_honor_env_and_opt_out() {
    // Unset -> the dense default (available/4, clamped).
    assert_eq!(resolve_dense_decode_threads(None, 96), Some(24));
    assert_eq!(resolve_dense_decode_threads(Some(""), 96), Some(24));
    // Explicit `0` opts out -> run on the global Rayon pool.
    assert_eq!(resolve_dense_decode_threads(Some("0"), 96), None);
    // An explicit positive count is honored and clamped to the host.
    assert_eq!(resolve_dense_decode_threads(Some("20"), 96), Some(20));
    assert_eq!(resolve_dense_decode_threads(Some("1000"), 96), Some(96));
    assert_eq!(resolve_dense_decode_threads(Some("1"), 96), Some(1));
    // Unparseable/negative values fall back to the dense default.
    assert_eq!(resolve_dense_decode_threads(Some("abc"), 96), Some(24));
    assert_eq!(resolve_dense_decode_threads(Some("8"), 0), None);
}

#[test]
fn dense_decode_pool_scope_runs_and_clears_residency() {
    // The dense scope (model_uses_spmd_pool = false) must run `f` to
    // completion and never leave the residency flag set on the caller
    // thread, regardless of whether the bounded pool was built.
    let sum = with_decode_pool_scope(false, || (0..1_000u64).sum::<u64>());
    assert_eq!(sum, 499_500);
    assert!(
        !IN_DECODE_POOL.with(Cell::get),
        "dense scope must not leak the residency flag to the caller"
    );
    // A dense scope must never route through the SPMD/numa persistent pools
    // (those are for quantized decode), so the SPMD-active probe is false in
    // the caller's frame afterwards.
    assert!(spmd_decode_active().is_none());
}

#[test]
fn decode_thread_pool_supports_global_pool_opt_out() {
    assert!(build_decode_pool(None).unwrap().is_none());
    let pool = build_decode_pool(Some(3)).unwrap().unwrap();
    assert_eq!(pool.install(rayon::current_num_threads), 3);
}

#[test]
fn decode_residency_guard_sets_and_restores_flag() {
    assert!(!IN_DECODE_POOL.with(Cell::get));
    {
        let _outer = DecodeResidencyGuard::enter();
        assert!(IN_DECODE_POOL.with(Cell::get));
        {
            let _inner = DecodeResidencyGuard::enter();
            assert!(IN_DECODE_POOL.with(Cell::get));
        }
        // Nested drop restores the previous (still-resident) state.
        assert!(IN_DECODE_POOL.with(Cell::get));
    }
    assert!(!IN_DECODE_POOL.with(Cell::get));
}

#[test]
fn decode_residency_guard_clears_on_panic() {
    assert!(!IN_DECODE_POOL.with(Cell::get));
    let result = std::panic::catch_unwind(|| {
        let _guard = DecodeResidencyGuard::enter();
        assert!(IN_DECODE_POOL.with(Cell::get));
        panic!("decode forward panicked");
    });
    assert!(result.is_err());
    assert!(
        !IN_DECODE_POOL.with(Cell::get),
        "residency flag must be cleared after a panicking forward unwinds"
    );
}

#[test]
fn with_decode_pool_runs_inline_when_resident() {
    // With the residency flag set, `with_decode_pool` must NOT re-install the
    // pool: it runs `operation` inline on the current thread. Observing the
    // running thread id proves no external-thread-to-pool crossing happened.
    let _guard = DecodeResidencyGuard::enter();
    let caller = std::thread::current().id();
    let ran_on = with_decode_pool(|| std::thread::current().id()).unwrap();
    assert_eq!(
        ran_on, caller,
        "resident with_decode_pool must run inline on the caller thread"
    );
}

#[test]
fn with_decode_pool_scope_marks_residency_when_pool_active() {
    // When a bounded decode pool exists, the scope must set the residency
    // flag on the worker thread that runs the closure, and inner
    // `with_decode_pool` calls must then run inline on that same worker.
    let pool_active = DECODE_POOL
        .get_or_init(|| build_decode_pool(configured_decode_threads()))
        .as_ref()
        .ok()
        .and_then(Option::as_ref)
        .is_some();
    let (flag_inside, inline_same_thread) = with_decode_pool_scope(true, || {
        let worker = std::thread::current().id();
        let inner = with_decode_pool(|| std::thread::current().id()).unwrap();
        (IN_DECODE_POOL.with(Cell::get), inner == worker)
    });
    if pool_active {
        assert!(flag_inside, "scope must set residency flag inside the pool");
        assert!(
            inline_same_thread,
            "inner with_decode_pool must run inline on the scope worker"
        );
    }
    // The calling thread never observes the flag set (it is set on the worker).
    assert!(!IN_DECODE_POOL.with(Cell::get));
}

#[test]
fn matmulnbits_symmetric_block32_matches_independent_dequantization() {
    let _probe = lock_dispatch_probe();
    let (m, k, n, block_size) = (3, 64, 8, 32);
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i * 17 % 29) as f32 - 14.0) / 11.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 13 % 31) as f32 - 15.0) / 9.0)
        .collect();
    let (packed, scales, _, dequantized) = quantize(&weights, n, k, block_size, false);
    let (graph, node) = model_node(
        &[m, k],
        &[n, 2, 16],
        &[n, 2],
        None,
        &[m, n],
        k,
        n,
        block_size,
    );
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .unwrap();
    let a = Owned::f32(&[m, k], &a);
    let b = Owned::u8(&[n, 2, 16], &packed);
    let scales = Owned::f32(&[n, 2], &scales);
    let mut y = Owned::zeros_f32(&[m, n]);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    assert_close(&y.to_f32(), &reference(&a.to_f32(), &dequantized, m, k, n));
}

#[test]
fn matmulnbits_f16_bf16_inputs_match_widened_f32_for_decode_and_prefill() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (64usize, 9usize, 32usize);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 13 % 31) as f32 - 15.0) / 9.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let bias_values: Vec<f32> = (0..n).map(|i| (i as f32 - 4.0) / 17.0).collect();

    for dtype in [DataType::Float16, DataType::BFloat16] {
        for m in [1usize, 3usize] {
            let a_values: Vec<f32> = (0..m * k)
                .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
                .collect();
            let low_a = match dtype {
                DataType::Float16 => Owned::f16(&[m, k], &a_values),
                DataType::BFloat16 => Owned::bf16(&[m, k], &a_values),
                _ => unreachable!(),
            };
            let low_scales = match dtype {
                DataType::Float16 => Owned::f16(&[n, 2], &scales),
                DataType::BFloat16 => Owned::bf16(&[n, 2], &scales),
                _ => unreachable!(),
            };
            let low_bias = match dtype {
                DataType::Float16 => Owned::f16(&[n], &bias_values),
                DataType::BFloat16 => Owned::bf16(&[n], &bias_values),
                _ => unreachable!(),
            };
            let widened = |owned: &Owned| match dtype {
                DataType::Float16 => owned.to_f16_as_f32(),
                DataType::BFloat16 => owned.to_bf16_as_f32(),
                _ => unreachable!(),
            };
            let f32_a = Owned::f32(&[m, k], &widened(&low_a));
            let f32_scales = Owned::f32(&[n, 2], &widened(&low_scales));
            let f32_bias = Owned::f32(&[n], &widened(&low_bias));
            let b = Owned::u8(&[n, 2, 16], &packed);
            let absent_zp = TensorView::absent(DataType::Uint8);
            let absent_gidx = TensorView::absent(DataType::Int32);

            let mut low_y = Owned::zeros(dtype, &[m, n]);
            accuracy4_kernel(k, n, block_size)
                .execute_prepared(
                    &[
                        low_a.view(),
                        b.view(),
                        low_scales.view(),
                        absent_zp,
                        absent_gidx,
                        low_bias.view(),
                    ],
                    &mut [low_y.view_mut()],
                )
                .unwrap();

            let mut f32_y = Owned::zeros_f32(&[m, n]);
            accuracy4_kernel(k, n, block_size)
                .execute_prepared(
                    &[
                        f32_a.view(),
                        b.view(),
                        f32_scales.view(),
                        absent_zp,
                        absent_gidx,
                        f32_bias.view(),
                    ],
                    &mut [f32_y.view_mut()],
                )
                .unwrap();

            let actual = widened(&low_y);
            let reference = f32_y.to_f32();
            let narrowed_reference: Vec<f32> = reference
                .iter()
                .map(|&value| match dtype {
                    DataType::Float16 => half::f16::from_f32(value).to_f32(),
                    DataType::BFloat16 => half::bf16::from_f32(value).to_f32(),
                    _ => unreachable!(),
                })
                .collect();
            assert_eq!(
                actual, narrowed_reference,
                "{dtype:?} M={m} must compute in f32 and narrow only at output"
            );

            let tolerance: f32 = match dtype {
                DataType::Float16 => 2e-2,
                DataType::BFloat16 => 1.5e-1,
                _ => unreachable!(),
            };
            for (index, (&actual, &reference)) in actual.iter().zip(&reference).enumerate() {
                assert!(
                    (actual - reference).abs() <= tolerance.max(tolerance * reference.abs()),
                    "{dtype:?} M={m} index {index}: actual={actual}, widened f32={reference}"
                );
            }
        }
    }
}

#[test]
fn matmulnbits_direct_2bit_gemv_matches_dequantized_reference() {
    let _probe = lock_dispatch_probe();
    run_direct_2bit_parity_case(1, 32, 5, 16, false, DataType::Float32);
    run_direct_2bit_parity_case(1, 81, 4, 16, true, DataType::Float16);
}

#[test]
fn matmulnbits_direct_2bit_gemm_matches_dequantized_reference() {
    let _probe = lock_dispatch_probe();
    run_direct_2bit_parity_case(4, 45, 7, 32, true, DataType::Float32);
    run_direct_2bit_parity_case(3, 64, 6, 32, false, DataType::Float16);
}

#[test]
fn matmulnbits_2bit_unpacks_low_bits_first() {
    let _probe = lock_dispatch_probe();
    let k = 32;
    let (graph, node) = model_node(&[1, k], &[1, 1, 8], &[1], None, &[1, 1], k, 1, 32);
    let mut graph = graph;
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("bits".into(), Attribute::Int(2));
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .unwrap();
    let mut activation = vec![0.0; k];
    activation[..4].copy_from_slice(&[1.0, 10.0, 100.0, 1000.0]);
    let mut packed = vec![0xaa; 8];
    packed[0] = 0b11_10_01_00;
    let a = Owned::f32(&[1, k], &activation);
    let b = Owned::u8(&[1, 1, 8], &packed);
    let scales = Owned::f32(&[1], &[1.0]);
    let mut y = Owned::zeros_f32(&[1, 1]);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    assert_eq!(y.to_f32(), vec![988.0]); // -2*1 + -1*10 + 0*100 + 1*1000
}
