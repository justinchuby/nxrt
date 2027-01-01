use super::*;

#[test]
fn qmoe_int4_single_block_matches_float_moe() {
    run_equivalence(4, 16, 16, 16, 1, false, false);
}

#[test]
fn grouped_int4_qmoe_matches_per_token_dense_fallback_for_eight_experts_top2() {
    run_equivalence_shape(4, 16, 32, 16, 2, true, true, 8, 12);
}

#[test]
fn route_first_mmap_matches_full_dequant_on_pseudorandom_inputs() {
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0x1234_5678);
    let router = pseudo_random_values(4 * 4, 0x9876_5432);
    reset_offload_test_state(0);
    let baseline = run_mmap_qmoe(false, false, &input, &router);
    reset_offload_test_state(0);
    let route_first = run_mmap_qmoe(true, false, &input, &router);
    assert!(route_first.catalogs_pageable);
    assert_close(&route_first.output, &baseline.output);
}

#[test]
fn route_first_preserves_exact_accumulation_order_for_top_k() {
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0x0a11_ce55);
    let router = pseudo_random_values(4 * 4, 0x5151_5151);
    let baseline = run_mmap_qmoe_with_k(false, false, &input, &router, 3);
    reset_offload_test_state(0);
    let route_first = run_mmap_qmoe_with_k(true, false, &input, &router, 3);
    assert_eq!(route_first.output, baseline.output);
}

#[test]
fn route_first_reads_only_unique_selected_expert_ranges() {
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0xfeed_beef);
    let router = vec![
        0.0, 5.0, 1.0, 2.0, // expert 1
        1.0, 4.0, 0.0, 3.0, // expert 1
        0.0, 1.0, 2.0, 6.0, // expert 3
        2.0, 1.0, 0.0, 7.0, // expert 3
    ];
    reset_offload_test_state(0);
    let run = run_mmap_qmoe(true, false, &input, &router);
    let stats = crate::weight_offload_stats();
    assert_eq!(
        stats.bytes_read_from_mmap as usize,
        run.selected_source_bytes
    );
    assert_eq!(stats.layer_executions, 1);
    assert_eq!(stats.active_experts, 4);
    assert_eq!(stats.unique_experts_per_batch, 2);
    assert_eq!(stats.tokens_per_expert.get(&1), Some(&2));
    assert_eq!(stats.tokens_per_expert.get(&3), Some(&2));
    let layer = stats.per_layer.values().next().expect("per-layer stats");
    assert_eq!(layer.executions, 1);
    assert_eq!(layer.active_experts, 4);
    assert_eq!(layer.unique_experts, 2);
}

/// Route-first dequantized-expert residency must stay *bounded* — the point
/// of the #364 offload design is that we never resident every selected
/// expert at once, even when all of them are routed to.
///
/// The peak residency depends on which path runs:
///
///   * The serial route-first loop holds exactly the working set: one
///     dequantized expert is materialized, computed, and dropped before the
///     next is leased, so the peak is deterministically `WORKING_SET`.
///   * The single-ahead prefetch pipeline (engaged at `budget == 0`) holds
///     the current expert's lease while the worker leases and dequantizes
///     the next one, so residency may transiently reach
///     `WORKING_SET + IN_FLIGHT_PREFETCH_DEPTH`. Whether it actually does is
///     a *timing* question: if the prefetch overlaps compute the peak is 2,
///     otherwise it stays 1. Under coverage instrumentation the overlap is
///     far more likely, which is exactly why a fragile `== 1` assertion
///     flaked in CI while passing locally.
///
/// We therefore assert the honest invariant — residency is bounded to the
/// working set plus at most one in-flight prefetch, and never grows to hold
/// all selected experts — instead of an exact peak that is nondeterministic
/// by design.
#[test]
fn route_first_bounds_dequantized_residency_when_all_experts_are_selected() {
    /// Route-first computes one expert at a time, so the working set is a
    /// single dequantized expert.
    const WORKING_SET: u64 = 1;
    /// The prefetch pipeline keeps a single lease in flight (single-ahead),
    /// so it can add at most one more resident expert on top of the working
    /// set.
    const IN_FLIGHT_PREFETCH_DEPTH: u64 = 1;
    /// Upper bound on concurrent dequantized-expert residency for the
    /// route-first path, whether or not the prefetch overlaps compute.
    const RESIDENCY_BOUND: u64 = WORKING_SET + IN_FLIGHT_PREFETCH_DEPTH;
    /// Every one of the four experts is routed to by this fixture.
    const SELECTED_EXPERTS: u64 = 4;

    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0x1234);
    let router = vec![
        9.0, 0.0, 0.0, 0.0, // expert 0
        0.0, 9.0, 0.0, 0.0, // expert 1
        0.0, 0.0, 9.0, 0.0, // expert 2
        0.0, 0.0, 0.0, 9.0, // expert 3
    ];
    let baseline = run_mmap_qmoe(false, false, &input, &router);

    // Serial route-first (prefetch disabled): with no prefetch ever in
    // flight the peak is deterministically the working set. This pins the
    // lower edge of the bound and proves the accounting itself is correct.
    reset_offload_test_state(0);
    let serial = run_mmap_qmoe_sequence_prefetch(
        true,
        false,
        &input,
        &[&router],
        1,
        false,
        test_resources(),
        1.0,
    );
    let serial_stats = crate::weight_offload_stats();
    assert_close(&serial.output, &baseline.output);
    assert_eq!(serial_stats.unique_experts_per_batch, 4);
    assert_eq!(serial_stats.peak_dequantized_experts, WORKING_SET);

    // Single-ahead prefetch pipeline (engaged at `budget == 0`): residency
    // may reach `WORKING_SET + IN_FLIGHT_PREFETCH_DEPTH` when the prefetch
    // overlaps compute, but must never exceed it and must never resident
    // every selected expert. Asserting the bound — not an exact peak — is
    // stable regardless of scheduling, which is what makes this test
    // deterministic under coverage-instrumented timing.
    reset_offload_test_state(0);
    let route_first = run_mmap_qmoe(true, false, &input, &router);
    let stats = crate::weight_offload_stats();
    assert_close(&route_first.output, &baseline.output);
    assert_eq!(stats.unique_experts_per_batch, 4);
    assert!(
        (WORKING_SET..=RESIDENCY_BOUND).contains(&stats.peak_dequantized_experts),
        "route-first peak dequantized residency {} escaped the expected \
             bound {WORKING_SET}..={RESIDENCY_BOUND}",
        stats.peak_dequantized_experts,
    );
    assert!(
        stats.peak_dequantized_experts < SELECTED_EXPERTS,
        "route-first must bound residency, not resident all {SELECTED_EXPERTS} \
             selected experts at once (peak was {})",
        stats.peak_dequantized_experts,
    );
}

#[test]
fn interleaved_expert_layout_falls_back_without_error() {
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0x55aa);
    let router = vec![
        0.0, 5.0, 1.0, 2.0, 1.0, 4.0, 0.0, 3.0, 0.0, 1.0, 2.0, 6.0, 2.0, 1.0, 0.0, 7.0,
    ];
    let baseline = run_mmap_qmoe(false, false, &input, &router);
    reset_offload_test_state(0);
    let fallback = run_mmap_qmoe(true, true, &input, &router);
    assert!(!fallback.catalogs_pageable);
    assert_close(&fallback.output, &baseline.output);
    assert_eq!(crate::weight_offload_stats().bytes_read_from_mmap, 0);
}

#[test]
fn flag_off_preserves_legacy_path_and_counters() {
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 7);
    let router = pseudo_random_values(4 * 4, 11);
    reset_offload_test_state(0);
    let legacy = run_mmap_qmoe(false, false, &input, &router);
    let stats = crate::weight_offload_stats();
    assert_eq!(stats.bytes_read_from_mmap, 0);
    assert_eq!(stats.layer_executions, 0);

    reset_offload_test_state(0);
    let route_first = run_mmap_qmoe(true, false, &input, &router);
    assert_close(&legacy.output, &route_first.output);
}

#[test]
fn zero_byte_host_cache_matches_phase1_direct_mmap() {
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0x0bad_f00d);
    let router = vec![
        0.0, 5.0, 1.0, 2.0, 1.0, 4.0, 0.0, 3.0, 0.0, 1.0, 2.0, 6.0, 2.0, 1.0, 0.0, 7.0,
    ];
    reset_offload_test_state(0);
    let direct = run_mmap_qmoe(true, false, &input, &router);
    reset_offload_test_state(0);
    let repeated = run_mmap_qmoe_sequence(true, false, &input, &[&router, &router, &router], 1);
    let stats = crate::weight_offload_stats();
    assert_eq!(repeated.output, direct.output);
    assert_eq!(stats.host_cache_hits, 0);
    assert_eq!(stats.host_cache_misses, 6);
    assert_eq!(stats.owned_host_cache_bytes, 0);
    assert_eq!(
        stats.bytes_read_from_mmap as usize,
        repeated.selected_source_bytes * 3
    );
}

#[test]
fn host_cache_enforces_expanded_byte_cap_for_oversubscribed_working_set() {
    const EXPANDED_EXPERT_BYTES: u64 = 2 * 16 * 16 * 4;
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0xcafe_babe);
    let router = vec![
        9.0, 0.0, 0.0, 0.0, // expert 0
        0.0, 9.0, 0.0, 0.0, // expert 1
        0.0, 0.0, 9.0, 0.0, // expert 2
        0.0, 0.0, 0.0, 9.0, // expert 3
    ];
    reset_offload_test_state(0);
    let direct = run_mmap_qmoe(true, false, &input, &router);
    reset_offload_test_state(EXPANDED_EXPERT_BYTES);
    let cached = run_mmap_qmoe_sequence(
        true,
        false,
        &input,
        &[&router, &router, &router, &router],
        1,
    );
    let stats = crate::weight_offload_stats();
    assert_eq!(cached.output, direct.output);
    assert!(stats.peak_owned_host_cache_bytes <= EXPANDED_EXPERT_BYTES);
    assert!(stats.owned_host_cache_bytes <= EXPANDED_EXPERT_BYTES);
    assert_eq!(stats.host_cache_budget_bytes, EXPANDED_EXPERT_BYTES);
}

#[test]
fn repeated_routing_working_set_converges_to_host_cache_hits() {
    const TWO_EXPANDED_EXPERTS: u64 = 2 * 2 * 16 * 16 * 4;
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0x1234_abcd);
    let router = vec![
        0.0, 5.0, 1.0, 2.0, 1.0, 4.0, 0.0, 3.0, 0.0, 1.0, 2.0, 6.0, 2.0, 1.0, 0.0, 7.0,
    ];
    reset_offload_test_state(TWO_EXPANDED_EXPERTS);
    let run = run_mmap_qmoe_sequence(
        true,
        false,
        &input,
        &[&router, &router, &router, &router, &router],
        1,
    );
    let stats = crate::weight_offload_stats();
    assert_eq!(stats.host_cache_hits, 6);
    assert_eq!(stats.host_cache_misses, 4);
    assert_eq!(stats.host_cache_evictions, 0);
    assert_eq!(stats.owned_host_cache_bytes, TWO_EXPANDED_EXPERTS);
    assert!(
        stats.owned_host_cache_bytes as usize > run.selected_source_bytes,
        "cache accounting must charge expanded f32 bytes, not compressed source bytes"
    );
}

#[test]
fn one_off_rare_route_does_not_evict_pinned_hot_expert() {
    const EXPANDED_EXPERT_BYTES: u64 = 2 * 16 * 16 * 4;
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0x55aa_aa55);
    let hot = vec![
        0.0, 9.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0,
    ];
    let rare = vec![
        0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 9.0,
    ];
    reset_offload_test_state(0);
    let direct = run_mmap_qmoe(true, false, &input, &hot);
    reset_offload_test_state(EXPANDED_EXPERT_BYTES);
    let cached = run_mmap_qmoe_sequence(
        true,
        false,
        &input,
        &[&hot, &hot, &hot, &hot, &rare, &hot],
        1,
    );
    let stats = crate::weight_offload_stats();
    assert_eq!(cached.output, direct.output);
    assert_eq!(stats.host_cache_hits, 3);
    assert_eq!(stats.host_cache_evictions, 0);
    assert_eq!(stats.owned_host_cache_bytes, EXPANDED_EXPERT_BYTES);
}

#[test]
fn cached_and_uncached_routes_and_logits_are_bit_identical() {
    const TWO_EXPANDED_EXPERTS: u64 = 2 * 2 * 16 * 16 * 4;
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0xdec0_de01);
    let router = pseudo_random_values(4 * 4, 0xface_feed);
    reset_offload_test_state(0);
    let uncached = run_mmap_qmoe(true, false, &input, &router);
    reset_offload_test_state(TWO_EXPANDED_EXPERTS);
    let cached = run_mmap_qmoe_sequence(true, false, &input, &[&router, &router, &router], 1);
    assert_eq!(cached.output, uncached.output);
    assert!(crate::weight_offload_stats().host_cache_hits > 0);
}

#[test]
fn two_engine_cache_partitions_respect_independent_budgets() {
    let _guard = hold_metrics_test_lock();
    metrics().reset();
    let engine_a = WeightOffloadHostCache::new(4, DerivedWeightMemory::default()).unwrap();
    let engine_b = WeightOffloadHostCache::new(8, DerivedWeightMemory::default()).unwrap();
    let weights = |value| DequantizedExpert {
        expert: 0,
        fc1: vec![value],
        fc2: Vec::new(),
        fc3: None,
        _residency: None,
        _grant: None,
    };

    for cache in [&engine_a, &engine_b] {
        drop(cache.lease(cache_key(0), 4, || Ok(weights(1.0))).unwrap());
        drop(cache.lease(cache_key(0), 4, || Ok(weights(1.0))).unwrap());
        drop(cache.lease(cache_key(1), 4, || Ok(weights(2.0))).unwrap());
        drop(cache.lease(cache_key(1), 4, || Ok(weights(2.0))).unwrap());
    }

    assert_eq!(engine_a.retention_budget_bytes(), 4);
    assert_eq!(engine_b.retention_budget_bytes(), 8);
    let cache_a = engine_a.inner.cache.lock().unwrap();
    let cache_b = engine_b.inner.cache.lock().unwrap();
    assert!(cache_a.owned_bytes <= 4);
    assert!(cache_b.owned_bytes <= 8);
    assert_eq!(cache_a.entries.len(), 1);
    assert_eq!(cache_b.entries.len(), 2);
}

#[test]
fn retained_grant_callbacks_observe_unlocked_payloads_and_hard_failures_are_transactional() {
    use nxrt_memory_api::{MemoryError, MemoryRole, Tier};
    use nxrt_memory_governor::{
        HolderId, LeaseAccounting, LeaseLedger, MemoryAuthority, MemoryAuthorityId, MemoryLease,
    };
    use std::sync::atomic::AtomicBool;
    #[derive(Debug)]
    struct Books {
        ledger: Arc<LeaseLedger>,
        cache: Mutex<Weak<WeightOffloadHostCacheInner>>,
        payload: Mutex<Weak<DequantizedExpert>>,
        callbacks_unlocked: AtomicBool,
        released_while_live: AtomicBool,
        reject: AtomicBool,
        grants: AtomicU64,
        refunds: AtomicU64,
    }
    impl Books {
        fn observe(&self) {
            if let Some(cache) = self.cache.lock().unwrap().upgrade() {
                self.callbacks_unlocked
                    .fetch_and(cache.cache.try_lock().is_ok(), Ordering::Relaxed);
            }
        }
    }
    impl LeaseAccounting for Books {
        fn authority_id(&self) -> Option<MemoryAuthorityId> {
            self.ledger.authority_id()
        }
        fn try_claim(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
        ) -> std::result::Result<(), MemoryError> {
            if bytes != 0 {
                self.observe();
                if self.reject.load(Ordering::Relaxed) {
                    return Err(MemoryError::InvalidRequest {
                        tier: tier.name(),
                        requested: bytes,
                        reason: "fixture rejects this allocator request; restore the source before retrying",
                    });
                }
                self.grants.fetch_add(1, Ordering::Relaxed);
            }
            self.ledger.try_claim(tier, bytes, role)
        }
        fn release(&self, tier: Tier, bytes: u64) {
            if bytes != 0 {
                self.observe();
                self.released_while_live.fetch_or(
                    self.payload.lock().unwrap().strong_count() != 0,
                    Ordering::Relaxed,
                );
                self.refunds.fetch_add(1, Ordering::Relaxed);
            }
            self.ledger.release(tier, bytes);
        }
    }
    struct Governor(Arc<Books>);
    impl MemoryAuthority for Governor {
        fn pressure_registry(&self, tier: Tier) -> Option<nxrt_memory_governor::PressureRegistry> {
            Some(self.0.ledger.pressure_registry(tier))
        }
        fn authority_id(&self, _tier: Tier) -> MemoryAuthorityId {
            self.0.authority_id().unwrap()
        }
        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<MemoryLease, MemoryError> {
            self.0.try_claim(tier, bytes, role)?;
            Ok(MemoryLease::new(tier, bytes, role, holder, self.0.clone()))
        }
        fn available(&self, tier: Tier) -> u64 {
            self.0.ledger.available(tier)
        }
        fn used(&self, tier: Tier) -> u64 {
            self.0.ledger.used(tier)
        }
    }
    let _guard = hold_metrics_test_lock();
    let books = Arc::new(Books {
        ledger: LeaseLedger::new(0, 4, 0),
        cache: Mutex::new(Weak::new()),
        payload: Mutex::new(Weak::new()),
        callbacks_unlocked: AtomicBool::new(true),
        released_while_live: AtomicBool::new(false),
        reject: AtomicBool::new(false),
        grants: AtomicU64::new(0),
        refunds: AtomicU64::new(0),
    });
    let governor = Governor(books.clone());
    let cache = WeightOffloadHostCache::new(
        4,
        DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
    )
    .unwrap();
    *books.cache.lock().unwrap() = Arc::downgrade(&cache.inner);
    for _ in 0..2 {
        drop(
            cache
                .lease(cache_key(0), 4, || Ok(expert_payload(1.)))
                .unwrap(),
        );
    }
    *books.payload.lock().unwrap() =
        Arc::downgrade(&cache.inner.cache.lock().unwrap().entries[&cache_key(0)].weights);
    // The third cold reference is frequent enough to evict the first entry.
    for _ in 0..3 {
        drop(
            cache
                .lease(cache_key(1), 4, || Ok(expert_payload(2.)))
                .unwrap(),
        );
    }
    assert_eq!(governor.used(Tier::Host), 4);
    assert!(
        cache
            .inner
            .cache
            .lock()
            .unwrap()
            .entries
            .contains_key(&cache_key(1))
    );
    *books.payload.lock().unwrap() =
        Arc::downgrade(&cache.inner.cache.lock().unwrap().entries[&cache_key(1)].weights);
    cache.clear();
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(books.grants.load(Ordering::Relaxed), 2);
    assert_eq!(books.refunds.load(Ordering::Relaxed), 2);
    assert!(
        books.callbacks_unlocked.load(Ordering::Relaxed),
        "reserve/refund callbacks must never run under the payload lock"
    );
    assert!(!books.released_while_live.load(Ordering::Relaxed));
    books.reject.store(true, Ordering::Relaxed);
    drop(
        cache
            .lease(cache_key(2), 4, || Ok(expert_payload(3.)))
            .unwrap(),
    );
    let failure = cache
        .lease(cache_key(2), 4, || Ok(expert_payload(3.)))
        .err()
        .unwrap();
    assert!(matches!(
        failure,
        EpError::Memory(MemoryError::InvalidRequest { .. })
    ));
    assert_eq!(cache.inner.cache.lock().unwrap().owned_bytes, 0);
    assert_eq!(governor.used(Tier::Host), 0);
    books.reject.store(false, Ordering::Relaxed);
    assert!(matches!(
        cache
            .lease(cache_key(2), 4, || Ok(expert_payload(3.)))
            .unwrap(),
        ExpertLease::Filled(_)
    ));
    cache.clear();
    assert_eq!(governor.used(Tier::Host), 0);
    for _ in 0..2 {
        drop(
            cache
                .lease(cache_key(3), 4, || Ok(expert_payload(4.)))
                .unwrap(),
        );
    }
    // Fault injection pins the retirement error path: even an inconsistent
    // local counter must return payloads outside the lock, never refund
    // through an observer while still holding that lock.
    cache.inner.cache.lock().unwrap().owned_bytes = 1;
    for _ in 0..2 {
        drop(
            cache
                .lease(cache_key(4), 4, || Ok(expert_payload(5.)))
                .unwrap(),
        );
    }
    let failure = cache
        .lease(cache_key(4), 4, || Ok(expert_payload(5.)))
        .err()
        .unwrap();
    assert!(failure.to_string().contains("accounting underflow"));
    assert_eq!(governor.used(Tier::Host), 0);
    assert!(books.callbacks_unlocked.load(Ordering::Relaxed));
    cache.clear();
}

#[test]
fn concurrent_cold_references_publish_one_payload_and_one_grant() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    use std::sync::{Barrier, atomic::AtomicUsize};
    let _guard = hold_metrics_test_lock();
    let governor = MemoryLedger::new(LeaseLedger::new(0, 4, 0));
    let cache = WeightOffloadHostCache::new(
        64,
        DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
    )
    .unwrap();
    drop(
        cache
            .lease(cache_key(0), 4, || Ok(expert_payload(1.)))
            .unwrap(),
    );
    let loads = AtomicUsize::new(0);
    let start = Barrier::new(9);
    std::thread::scope(|scope| {
        let workers = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    let held = cache
                        .lease(cache_key(0), 4, || {
                            loads.fetch_add(1, Ordering::Relaxed);
                            Ok(expert_payload(1.))
                        })
                        .unwrap();
                    assert!(matches!(held, ExpertLease::Hit(_) | ExpertLease::Filled(_)));
                })
            })
            .collect::<Vec<_>>();
        start.wait();
        for worker in workers {
            worker.join().unwrap();
        }
    });
    assert_eq!(loads.load(Ordering::Relaxed), 1);
    assert_eq!(governor.used(Tier::Host), 4);
    assert_eq!(cache.inner.cache.lock().unwrap().owned_bytes, 4);
    cache.clear();
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn governed_retention_reserves_only_live_payloads_and_active_arcs_keep_grants() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let _guard = hold_metrics_test_lock();
    let governor = MemoryLedger::new(LeaseLedger::new(0, 8, 0));
    let cache = WeightOffloadHostCache::new(
        64,
        DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
    )
    .unwrap();
    assert_eq!(cache.retention_budget_bytes(), 64);
    assert_eq!(governor.used(Tier::Host), 0);
    drop(
        cache
            .lease(cache_key(0), 4, || Ok(expert_payload(1.)))
            .unwrap(),
    );
    assert_eq!(
        governor.used(Tier::Host),
        0,
        "history alone allocates no retained payload"
    );
    let held = cache
        .lease(cache_key(0), 4, || Ok(expert_payload(1.)))
        .unwrap();
    assert_eq!(governor.used(Tier::Host), 4);
    drop(cache);
    assert_eq!(
        governor.used(Tier::Host),
        4,
        "an active expert outlives its cache partition"
    );
    drop(held);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn shared_pressure_expert_and_dense_caches_reclaim_each_others_idle_payloads() {
    use super::super::super::weight_cache::{WeightCache, WeightCacheKey, WeightLoad, WeightSpec};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    struct Key;
    impl WeightCacheKey for Key {
        fn weight_bytes(&self) -> Result<usize> {
            Ok(4)
        }
    }
    let _guard = hold_metrics_test_lock();
    let governor = MemoryLedger::new(LeaseLedger::new(0, 4, 0));
    let source = DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap();
    let experts = WeightOffloadHostCache::new(64, source.clone()).unwrap();
    let dense = WeightCache::<Key>::new(source, 4);
    for _ in 0..4 {
        drop(
            experts
                .lease(cache_key(0), 4, || Ok(expert_payload(2.0)))
                .unwrap(),
        );
    }
    // Frequency pinning cannot keep an inactive payload physically resident
    // when the shared Host books refuse another weight allocation.
    assert_eq!(experts.inner.cache.lock().unwrap().owned_bytes, 4);
    let loaded = dense
        .load_group(&[WeightSpec::cached(&Key).unwrap()], |_, row| {
            row.fill(3.0);
            Ok(())
        })
        .unwrap();
    let WeightLoad::Ready(loaded) = loaded else {
        panic!("idle expert must fund dense payload");
    };
    assert_eq!(experts.inner.cache.lock().unwrap().owned_bytes, 0);
    assert_eq!(governor.used(Tier::Host), 4);
    assert!(matches!(
        experts
            .lease(cache_key(0), 4, || Ok(expert_payload(2.0)))
            .unwrap(),
        ExpertLease::Transient
    ));
    assert!(matches!(
        experts
            .lease(cache_key(0), 4, || Ok(expert_payload(2.0)))
            .unwrap(),
        ExpertLease::Refused(_)
    ));
    assert_eq!(loaded.weights[0].as_slice(), &[3.0]);
    drop(loaded);
    let held = experts
        .lease(cache_key(0), 4, || Ok(expert_payload(2.0)))
        .unwrap();
    assert!(matches!(held, ExpertLease::Filled(_)));
    assert_eq!(dense.stats(), (0, 0));
    assert_eq!(experts.inner.cache.lock().unwrap().owned_bytes, 4);
    let before = crate::weight_offload_stats();
    assert!(matches!(
        dense
            .load_group(&[WeightSpec::transient(4)], |_, _| panic!(
                "active expert cannot be reclaimed"
            ))
            .unwrap(),
        WeightLoad::Declined(_)
    ));
    assert_eq!(
        crate::weight_offload_stats().host_cache_evictions,
        before.host_cache_evictions
    );
    experts.clear();
    assert_eq!(governor.used(Tier::Host), 4);
    drop(held);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn governed_retention_competes_with_real_host_kv_without_idle_entitlement() {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let _guard = hold_metrics_test_lock();
    let governor = MemoryLedger::new(LeaseLedger::new(0, 12, 0));
    let mut kv = governor
        .reserve(Tier::Host, 8, MemoryRole::KvCache, HolderId::new(1))
        .unwrap();
    let cache = WeightOffloadHostCache::new(
        64,
        DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
    )
    .unwrap();
    assert_eq!(governor.used(Tier::Host), 8);
    for _ in 0..2 {
        drop(
            cache
                .lease(cache_key(0), 4, || Ok(expert_payload(1.)))
                .unwrap(),
        );
    }
    assert_eq!(governor.used(Tier::Host), 12);
    let active = cache.lease(cache_key(0), 4, || unreachable!()).unwrap();
    drop(
        cache
            .lease(cache_key(1), 4, || Ok(expert_payload(2.)))
            .unwrap(),
    );
    assert!(matches!(
        cache
            .lease(cache_key(1), 4, || Ok(expert_payload(2.)))
            .unwrap(),
        ExpertLease::Refused(_)
    ));
    assert_eq!(cache.inner.cache.lock().unwrap().owned_bytes, 4);
    drop(active);
    assert!(matches!(
        cache
            .lease(cache_key(1), 4, || Ok(expert_payload(2.)))
            .unwrap(),
        ExpertLease::Filled(_)
    ));
    assert_eq!(governor.used(Tier::Host), 12);
    kv.grow(4).unwrap();
    assert_eq!(kv.bytes(), 12);
    assert_eq!(
        cache.inner.cache.lock().unwrap().owned_bytes,
        0,
        "KV growth must reclaim the inactive expert through the common Host authority"
    );
    assert_eq!(governor.used(Tier::Host), 12);
    drop(kv);
    assert_eq!(governor.used(Tier::Host), 0);
    cache.clear();
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn prefetch_scope_rejects_partial_banks_before_payload_lock_or_grants() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    use std::sync::mpsc;
    use std::time::Duration;
    let _guard = hold_metrics_test_lock();
    for governed in [false, true] {
        for foreign in [false, true] {
            metrics().reset();
            let books = RecordingGovernor::new_host(128);
            let memory = if governed {
                books.weight_memory(HolderId::new(13))
            } else {
                DerivedWeightMemory::default()
            };
            let cache = WeightOffloadHostCache::new(8, memory).unwrap();
            if foreign {
                let mut key = cache_key(0);
                key.layer_id = 99;
                let operation = cache.begin_operation(key, 1, 4).unwrap();
                for _ in 0..2 {
                    drop(lease_fixture_expert(&operation, 0).unwrap());
                }
            }
            let operation = cache
                .begin_operation(cache_key(0), if foreign { 2 } else { 3 }, 4)
                .unwrap();
            assert_eq!(
                operation.prefetch_eligibility(),
                HostPrefetchEligibility::InsufficientCapacity {
                    required_bytes: 12,
                    budget_bytes: 8,
                }
            );
            let callbacks = (books.claims(), books.releases());
            let charged = books.used(Tier::Host);
            let before_metrics = crate::weight_offload_stats();
            let payload = cache.inner.cache.lock().unwrap();
            let state = (
                payload.entries.len(),
                payload.history.len(),
                payload.owned_bytes,
                payload.clock,
                payload.reported_owned_bytes,
                payload.reported_budget_bytes,
            );
            let (tx, rx) = mpsc::channel();
            let result = std::thread::scope(|scope| {
                let operation = &operation;
                scope.spawn(move || {
                    let selected = ExpertGroupCounts::checked(&[usize::MAX], &[1]).unwrap();
                    tx.send(operation.prefetch_memory(&selected).unwrap().is_none())
                        .unwrap();
                });
                let result = rx.recv_timeout(Duration::from_secs(5));
                // Always unlock before asserting/joining, so a misplaced
                // guard produces a bounded failure rather than a deadlock.
                drop(payload);
                result
            });
            assert!(
                result.expect("ineligible preflight must finish while payloads are locked"),
                "governed={governed}, foreign={foreign}"
            );
            assert_eq!((books.claims(), books.releases()), callbacks);
            assert_eq!(books.used(Tier::Host), charged);
            let mut after_metrics = crate::weight_offload_stats();
            after_metrics.linux_process = before_metrics.linux_process;
            assert_eq!(after_metrics, before_metrics);
            let after = cache.inner.cache.lock().unwrap();
            assert_eq!(
                (
                    after.entries.len(),
                    after.history.len(),
                    after.owned_bytes,
                    after.clock,
                    after.reported_owned_bytes,
                    after.reported_budget_bytes
                ),
                state
            );
            drop(after);
            drop(operation);
            cache.clear();
            assert_eq!(books.used(Tier::Host), 0);
        }
    }
}
