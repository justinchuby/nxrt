use super::*;

#[test]
fn prefetch_group_driver_preserves_sparse_ids_and_two_live_payload_bound() {
    use std::sync::mpsc;
    use std::time::Duration;
    for ids in [vec![3, 11, 41], vec![13], Vec::new()] {
        let probe = Arc::new(PrefetchDriverProbe::default());
        let loading = probe.clone();
        let computing = probe.clone();
        let groups = prefetch_driver_test_groups(&ids);
        let (ready_tx, ready_rx) = mpsc::channel();
        bounded_prefetch_driver_test(move || {
            run_prefetched_expert_groups(
                groups,
                move |expert| {
                    loading.loaded.lock().unwrap().push(expert);
                    let weight = PrefetchDriverWeight::new(expert, loading.clone());
                    if expert == 11 {
                        ready_tx.send(()).unwrap();
                    }
                    Ok(weight)
                },
                move |expert, tasks, weight| {
                    assert_eq!(
                        weight.expert, expert,
                        "loaded weights must match the group expert ID"
                    );
                    assert_eq!(tasks, &[(expert, 0, 1.)]);
                    if expert == 3 {
                        ready_rx.recv_timeout(Duration::from_secs(5)).map_err(|_| {
                            error("next expert must load before current compute finishes")
                        })?;
                        assert_eq!(computing.live.load(Ordering::SeqCst), 2);
                    }
                    computing.computed.lock().unwrap().push(expert);
                    Ok(())
                },
            )
        })
        .unwrap();
        assert_eq!(*probe.loaded.lock().unwrap(), ids);
        assert_eq!(*probe.computed.lock().unwrap(), ids);
        assert_eq!(*probe.dropped.lock().unwrap(), ids);
        assert_eq!(probe.live.load(Ordering::SeqCst), 0);
        assert_eq!(probe.peak.load(Ordering::SeqCst), ids.len().min(2));
    }
}

#[test]
fn prefetch_group_driver_propagates_callback_failures_and_retires_pending_weights() {
    use nxrt_memory_api::{MemoryError, Tier};
    use std::sync::mpsc;
    use std::time::Duration;
    for fail_at in [3, 11] {
        let probe = Arc::new(PrefetchDriverProbe::default());
        let loading = probe.clone();
        let computing = probe.clone();
        let failure = bounded_prefetch_driver_test(move || {
            run_prefetched_expert_groups(
                prefetch_driver_test_groups(&[3, 11, 41]),
                move |expert| {
                    loading.loaded.lock().unwrap().push(expert);
                    if expert == fail_at {
                        return Err(EpError::Memory(MemoryError::InvalidRequest {
                            tier: Tier::Host.name(),
                            requested: 4,
                            reason: "injected expert loader failure",
                        }));
                    }
                    Ok(PrefetchDriverWeight::new(expert, loading.clone()))
                },
                move |expert, _, weight| {
                    assert_eq!(weight.expert, expert);
                    computing.computed.lock().unwrap().push(expert);
                    Ok(())
                },
            )
        })
        .unwrap_err();
        assert!(matches!(
            failure,
            EpError::Memory(MemoryError::InvalidRequest { requested: 4, .. })
        ));
        let expected = if fail_at == 3 { vec![3] } else { vec![3, 11] };
        assert_eq!(*probe.loaded.lock().unwrap(), expected);
        assert_eq!(
            *probe.computed.lock().unwrap(),
            if fail_at == 3 { vec![] } else { vec![3] }
        );
        assert_eq!(probe.live.load(Ordering::SeqCst), 0);
        assert_eq!(
            probe.dropped.lock().unwrap().len(),
            usize::from(fail_at == 11)
        );
    }
    let probe = Arc::new(PrefetchDriverProbe::default());
    let loading = probe.clone();
    let computing = probe.clone();
    let (ready_tx, ready_rx) = mpsc::channel();
    let failure = bounded_prefetch_driver_test(move || {
        run_prefetched_expert_groups(
            prefetch_driver_test_groups(&[3, 11, 41]),
            move |expert| {
                loading.loaded.lock().unwrap().push(expert);
                let weight = PrefetchDriverWeight::new(expert, loading.clone());
                if expert == 11 {
                    ready_tx.send(()).unwrap();
                }
                Ok(weight)
            },
            move |expert, _, weight| {
                assert_eq!(expert, 3);
                assert_eq!(weight.expert, expert);
                ready_rx.recv_timeout(Duration::from_secs(5)).map_err(|_| {
                    error("pending expert must be live before injected compute error")
                })?;
                assert_eq!(computing.live.load(Ordering::SeqCst), 2);
                Err(error("injected compute failure for expert 3"))
            },
        )
    })
    .unwrap_err();
    assert!(
        failure
            .to_string()
            .contains("injected compute failure for expert 3")
    );
    assert_eq!(*probe.loaded.lock().unwrap(), [3, 11]);
    assert_eq!(probe.live.load(Ordering::SeqCst), 0);
    assert_eq!(probe.dropped.lock().unwrap().len(), 2);
}

#[test]
fn sparse_prefetch_expert_keys_match_serial_across_capacity_modes() {
    let _guard = hold_metrics_test_lock();
    const E: usize = 8;
    const R: usize = 4;
    const H: usize = 16;
    const I: usize = 32;
    let one_expert = ((I * H + H * I) * 4) as u64;
    for rotation in 0..3 {
        let mut router = vec![-100.; R * E];
        for row in 0..R {
            for rank in 0..3 {
                router[row * E + [2, 5, 7][(rank + row + rotation) % 3]] = 3. - rank as f32;
            }
        }
        for budget in [0, 3 * one_expert, E as u64 * one_expert] {
            let routers = [router.clone()];
            let (serial, serial_stats, _) =
                run_route_first_bench(E, H, I, 4, 16, R, 3, budget, &routers, false);
            let (pipe, pipe_stats, _) =
                run_route_first_bench(E, H, I, 4, 16, R, 3, budget, &routers, true);
            assert!(serial.iter().all(|v| v.is_finite()) && serial.iter().any(|v| *v != 0.));
            assert_eq!(
                serial.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                pipe.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let mut expected = serial_stats;
            expected.peak_dequantized_experts = pipe_stats.peak_dequantized_experts;
            expected.linux_process = pipe_stats.linux_process;
            assert_eq!(pipe_stats, expected);
            assert_eq!(
                pipe_stats.tokens_per_expert,
                BTreeMap::from([(2, R as u64), (5, R as u64), (7, R as u64)])
            );
            let source_per_expert = I * (H / 2) + I * (H / 16) * 4 + H * (I / 2) + H * (I / 16) * 4;
            assert_eq!(
                pipe_stats.bytes_read_from_mmap,
                (3 * source_per_expert) as u64
            );
            if budget == 0 {
                assert!(
                    pipe_stats.peak_dequantized_experts > 0
                        && pipe_stats.peak_dequantized_experts <= 2
                );
            }
        }
    }
}

#[test]
fn prefetch_pipeline_is_byte_and_stat_identical_to_serial() {
    let _guard = hold_metrics_test_lock();
    const EXPERTS: usize = 8;
    const HIDDEN: usize = 64;
    const INTER: usize = 128;
    const ROWS: usize = 6;
    let routers = bench_routers(EXPERTS, ROWS, 6, 0xbead_1111);
    let budget: u64 = (3 * (INTER * HIDDEN + HIDDEN * INTER) * 4) as u64;
    let (serial_out, serial_stats, _) = run_route_first_bench(
        EXPERTS, HIDDEN, INTER, 4, 16, ROWS, 2, budget, &routers, false,
    );
    let (pipe_out, pipe_stats, _) = run_route_first_bench(
        EXPERTS, HIDDEN, INTER, 4, 16, ROWS, 2, budget, &routers, true,
    );
    assert_eq!(serial_out, pipe_out, "prefetch must be byte-identical");
    assert_eq!(serial_stats.host_cache_hits, pipe_stats.host_cache_hits);
    assert_eq!(serial_stats.host_cache_misses, pipe_stats.host_cache_misses);
    assert_eq!(
        serial_stats.host_cache_evictions,
        pipe_stats.host_cache_evictions
    );
    assert_eq!(
        serial_stats.bytes_read_from_mmap,
        pipe_stats.bytes_read_from_mmap
    );
    assert!(
        serial_stats.host_cache_misses > 0 && serial_stats.host_cache_evictions > 0,
        "workload must force real admission and eviction (misses={}, evictions={})",
        serial_stats.host_cache_misses,
        serial_stats.host_cache_evictions
    );
}

#[test]
fn prefetch_pipeline_survives_cache_smaller_than_working_set() {
    let _guard = hold_metrics_test_lock();
    const EXPERTS: usize = 6;
    const HIDDEN: usize = 32;
    const INTER: usize = 64;
    const ROWS: usize = 6;
    // Budget for a single expert forces eviction whenever >1 expert is hot.
    let one_expert: u64 = ((INTER * HIDDEN + HIDDEN * INTER) * 4) as u64;
    let routers = bench_routers(EXPERTS, ROWS, 8, 0xfeed_2222);
    let (serial_out, _, _) = run_route_first_bench(
        EXPERTS, HIDDEN, INTER, 4, 16, ROWS, 3, one_expert, &routers, false,
    );
    let (pipe_out, stats, _) = run_route_first_bench(
        EXPERTS, HIDDEN, INTER, 4, 16, ROWS, 3, one_expert, &routers, true,
    );
    assert_eq!(serial_out, pipe_out);
    assert!(stats.owned_host_cache_bytes <= one_expert);
    assert!(stats.peak_owned_host_cache_bytes <= one_expert);
}
