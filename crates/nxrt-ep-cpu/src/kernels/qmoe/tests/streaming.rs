use super::*;

#[test]
fn prefetch_scope_streaming_funds_one_window_without_registry_lock() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    use std::sync::mpsc;
    use std::time::Duration;
    let _guard = hold_metrics_test_lock();
    let books = RecordingGovernor::new_host(8);
    let cache = WeightOffloadHostCache::new(0, books.weight_memory(HolderId::new(13))).unwrap();
    let operation = cache.begin_operation(cache_key(0), 2, 4).unwrap();
    let registry = cache
        .inner
        .banks
        .try_write()
        .expect("streaming leaves registry unlocked");
    assert!(registry.is_empty());
    let before = (books.claims(), books.releases());
    let (tx, rx) = mpsc::channel();
    let result = std::thread::scope(|scope| {
        let operation = &operation;
        scope.spawn(move || {
            let selected = ExpertGroupCounts::checked(&[], &[]).unwrap();
            let memory = operation.prefetch_memory(&selected).unwrap();
            tx.send(memory)
                .unwrap_or_else(|_| panic!("streaming scope receiver disappeared"));
        });
        let result = rx.recv_timeout(Duration::from_secs(5));
        // Release even after a regression blocks on the registry; scope
        // joining must not strand the test or its shared host lock.
        drop(registry);
        result
    });
    let memory = result
        .expect("streaming preflight must finish while registry is locked")
        .unwrap();
    assert!(matches!(memory, ExpertMemoryScope::StreamingWindow(_)));
    assert!(cache.inner.banks.try_read().unwrap().is_empty());
    assert_eq!(books.used(Tier::Host), 8);
    assert_eq!((books.claims(), books.releases()), (before.0 + 1, before.1));
    drop(memory);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(
        (books.claims(), books.releases()),
        (before.0 + 1, before.1 + 1)
    );
}

#[test]
fn prefetch_scope_warm_hits_pin_payloads_without_new_issuer_calls() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let _guard = hold_metrics_test_lock();
    let books = RecordingGovernor::new_host(12);
    let cache = WeightOffloadHostCache::new(12, books.weight_memory(HolderId::new(13))).unwrap();
    let operation = cache.begin_operation(cache_key(0), 3, 4).unwrap();
    for expert in 0..3 {
        for _ in 0..2 {
            drop(lease_fixture_expert(&operation, expert).unwrap());
        }
    }
    assert_eq!(cache.inner.cache.lock().unwrap().entries.len(), 3);
    assert_eq!(books.used(Tier::Host), 12);
    let before = (books.claims(), books.releases());
    let memory = operation
        .prefetch_memory(&ExpertGroupCounts::checked(&[0, 1, 2], &[1, 1, 1]).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!((books.claims(), books.releases()), before);
    cache.clear();
    assert_eq!(
        books.used(Tier::Host),
        12,
        "scope pins outlive cache membership"
    );
    assert_eq!((books.claims(), books.releases()), before);
    drop(memory);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!((books.claims(), books.releases()), (before.0, before.1 + 3));
}

#[test]
fn selected_prefetch_grants_refund_each_retained_payload_independently() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let _guard = hold_metrics_test_lock();
    let governor = MemoryLedger::new(LeaseLedger::new(0, 12, 0));
    let cache = WeightOffloadHostCache::new(
        12,
        DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
    )
    .unwrap();
    let operation = cache.begin_operation(cache_key(0), 3, 4).unwrap();
    for expert in 0..3 {
        drop(
            operation
                .lease(
                    expert,
                    &ExpertMemoryScope::OnDemand(cache.memory()),
                    |grant| {
                        let mut payload = expert_payload(expert as f32);
                        payload._grant = grant;
                        Ok(payload)
                    },
                )
                .unwrap(),
        );
    }
    let scope = operation
        .prefetch_memory(&ExpertGroupCounts::checked(&[0, 1, 2], &[1, 1, 1]).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(governor.used(Tier::Host), 12);
    let mut active = None;
    for expert in 0..3 {
        let held = operation
            .lease(expert, &scope, |grant| {
                let mut payload = expert_payload(expert as f32);
                payload._grant = grant;
                Ok(payload)
            })
            .unwrap();
        assert!(matches!(held, ExpertLease::Filled(_)));
        if expert == 0 {
            active = Some(held);
        }
    }
    drop(scope);
    assert_eq!(governor.used(Tier::Host), 12);
    cache.clear();
    assert_eq!(
        governor.used(Tier::Host),
        4,
        "two evicted payloads must not keep a shared full-group allowance alive"
    );
    drop(active);
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn metrics_guard_retires_thread_local_residency_before_unlock() {
    {
        let _guard = hold_metrics_test_lock();
        reset_offload_test_state(4);
        for _ in 0..2 {
            drop(
                test_resources()
                    .expert_cache()
                    .lease(cache_key(0), 4, || Ok(expert_payload(1.0)))
                    .unwrap(),
            );
        }
        assert_eq!(crate::weight_offload_stats().owned_host_cache_bytes, 4);
    }
    // Do not reset metrics here: a later test must not inherit a cache
    // whose eventual thread-local drop subtracts from that test's books.
    let _next = hold_metrics_test_lock();
    let stats = crate::weight_offload_stats();
    assert_eq!(stats.owned_host_cache_bytes, 0);
    assert_eq!(stats.host_cache_budget_bytes, 0);
}

#[test]
fn process_metrics_aggregate_live_cache_residency_and_release_on_drop() {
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

    for expert in 0..2 {
        for _ in 0..2 {
            drop(
                engine_a
                    .lease(cache_key(expert), 4, || Ok(weights(expert as f32)))
                    .unwrap(),
            );
        }
    }
    for expert in 0..4 {
        for _ in 0..2 {
            drop(
                engine_b
                    .lease(cache_key(expert), 4, || Ok(weights(expert as f32)))
                    .unwrap(),
            );
        }
    }

    let stats = crate::weight_offload_stats();
    assert_eq!(stats.owned_host_cache_bytes, 12);
    assert_eq!(stats.peak_owned_host_cache_bytes, 12);
    assert_eq!(stats.host_cache_budget_bytes, 12);

    drop(engine_a);
    let stats = crate::weight_offload_stats();
    assert_eq!(stats.owned_host_cache_bytes, 8);
    assert_eq!(stats.host_cache_budget_bytes, 8);
}

#[test]
fn admission_history_skips_uncacheable_keys_and_expires_churn() {
    let _guard = hold_metrics_test_lock();
    metrics().reset();
    let mut cache = HostExpertCache::default();
    let weights = || DequantizedExpert {
        expert: 0,
        fc1: vec![1.0],
        fc2: Vec::new(),
        fc3: None,
        _residency: None,
        _grant: None,
    };

    drop(cache.lease(cache_key(0), 4, 0, || Ok(weights())).unwrap());
    drop(cache.lease(cache_key(1), 8, 4, || Ok(weights())).unwrap());
    assert!(cache.history.is_empty());

    for expert in 0..MAX_ADMISSION_HISTORY_ENTRIES + 32 {
        drop(
            cache
                .lease(cache_key(expert), 4, 4, || Ok(weights()))
                .unwrap(),
        );
    }
    assert_eq!(cache.history.len(), MAX_ADMISSION_HISTORY_ENTRIES);

    cache.clock = cache
        .clock
        .checked_add(HISTORY_EXPIRY_WINDOW)
        .and_then(|clock| clock.checked_add(1))
        .unwrap();
    drop(
        cache
            .lease(cache_key(MAX_ADMISSION_HISTORY_ENTRIES + 100), 4, 4, || {
                Ok(weights())
            })
            .unwrap(),
    );
    assert_eq!(cache.history.len(), 1);
}

#[test]
fn shared_bank_rejects_inconsistent_expanded_size_with_source_context() {
    let _guard = hold_metrics_test_lock();
    metrics().reset();
    let cache = WeightOffloadHostCache::new(8, DerivedWeightMemory::default()).unwrap();
    {
        let operation = cache.begin_operation(cache_key(0), 1, 4).unwrap();
        for _ in 0..2 {
            drop(lease_fixture_expert(&operation, 0).unwrap());
        }
    }
    let failure = cache
        .begin_operation(cache_key(0), 1, 8)
        .err()
        .expect("reject inconsistent source metadata");
    let message = failure.to_string();
    assert!(message.contains("layer 7"), "{message}");
    assert!(message.contains("from 4 to 8"), "{message}");
    assert!(message.contains("distinct source layout"), "{message}");
}

#[test]
fn zero_budget_prefetch_needs_no_bank_registry_lock() {
    let _guard = hold_metrics_test_lock();
    let cache = WeightOffloadHostCache::new(0, DerivedWeightMemory::default()).unwrap();
    let first = cache.begin_operation(cache_key(0), 2, 4).unwrap();
    assert!(first.prefetch_eligibility().allows_pipeline());
    let registry = cache
        .inner
        .banks
        .try_write()
        .expect("streaming must not lock the registry");
    assert!(registry.is_empty());
    let mut foreign = cache_key(0);
    foreign.layer_id = 99;
    let second = cache.begin_operation(foreign, 2, 4).unwrap();
    assert!(second.prefetch_eligibility().allows_pipeline());
    assert_eq!(second.registered_bank_count(), 0);
}

#[test]
fn shared_bank_prefetch_proof_counts_retained_foreign_payloads() {
    let _guard = hold_metrics_test_lock();
    metrics().reset();
    for (budget, expected) in [(0, true), (8, false), (12, true)] {
        let cache = WeightOffloadHostCache::new(budget, DerivedWeightMemory::default()).unwrap();
        let mut foreign = cache_key(0);
        foreign.layer_id = 99;
        {
            let operation = cache.begin_operation(foreign, 1, 4).unwrap();
            for _ in 0..2 {
                drop(lease_fixture_expert(&operation, 0).unwrap());
            }
        }
        let operation = cache.begin_operation(cache_key(0), 2, 4).unwrap();
        assert_eq!(
            operation.prefetch_eligibility().allows_pipeline(),
            expected,
            "budget={budget}"
        );
        if budget == 8 {
            assert_eq!(
                operation.prefetch_eligibility(),
                HostPrefetchEligibility::InsufficientCapacity {
                    required_bytes: 12,
                    budget_bytes: 8,
                }
            );
        }
        assert_eq!(
            operation.registered_bank_count(),
            if budget == 0 { 0 } else { 2 }
        );
    }
}

#[test]
fn shared_bank_prefetch_proof_freezes_new_registrations_but_not_worker_leases() {
    use std::sync::mpsc;
    use std::time::Duration;
    let _guard = hold_metrics_test_lock();
    metrics().reset();
    let cache = WeightOffloadHostCache::new(8, DerivedWeightMemory::default()).unwrap();
    let operation = cache.begin_operation(cache_key(0), 2, 4).unwrap();
    assert!(operation.prefetch_eligibility().allows_pipeline());
    assert!(cache.inner.banks.try_write().is_err());
    let timeout = Duration::from_secs(5);
    std::thread::scope(|scope| {
        // Known-bank operations share the proof; they do not serialize on
        // a global operation mutex.
        let (known_tx, known_rx) = mpsc::channel();
        let known_cache = &cache;
        scope.spawn(move || {
            let known = known_cache.begin_operation(cache_key(1), 2, 4).unwrap();
            known_tx
                .send(known.prefetch_eligibility().allows_pipeline())
                .unwrap();
        });
        assert!(known_rx.recv_timeout(timeout).unwrap());
        let (started_tx, started_rx) = mpsc::channel();
        let (registered_tx, registered_rx) = mpsc::channel();
        let cache_ref = &cache;
        scope.spawn(move || {
            let mut foreign = cache_key(0);
            foreign.layer_id = 99;
            started_tx.send(()).unwrap();
            let foreign = cache_ref.begin_operation(foreign, 1, 4).unwrap();
            registered_tx
                .send(foreign.prefetch_eligibility().allows_pipeline())
                .unwrap();
        });
        started_rx.recv_timeout(timeout).unwrap();
        let (worker_tx, worker_rx) = mpsc::channel();
        std::thread::scope(|workers| {
            let borrowed = &operation;
            workers.spawn(move || {
                for _ in 0..2 {
                    drop(lease_fixture_expert(borrowed, 0).unwrap());
                }
                worker_tx.send(()).unwrap();
            });
            worker_rx
                .recv_timeout(timeout)
                .expect("borrowed worker must not reacquire the registry behind a pending writer");
        });
        assert!(matches!(
            registered_rx.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        drop(operation);
        assert!(
            !registered_rx.recv_timeout(timeout).unwrap(),
            "the retained original bank must participate after registration"
        );
    });
}

#[test]
fn shared_bank_registry_prunes_dead_sources_and_retains_live_entries() {
    let _guard = hold_metrics_test_lock();
    metrics().reset();
    let cache = WeightOffloadHostCache::new(8, DerivedWeightMemory::default()).unwrap();
    {
        let retained = cache.begin_operation(cache_key(0), 1, 4).unwrap();
        for _ in 0..2 {
            drop(lease_fixture_expert(&retained, 0).unwrap());
        }
    }
    for layer_id in 100..132 {
        let mut key = cache_key(0);
        key.layer_id = layer_id;
        let operation = cache.begin_operation(key, 1, 4).unwrap();
        assert_eq!(operation.registered_bank_count(), 2);
        assert!(operation.prefetch_eligibility().allows_pipeline());
    }
    // Clearing payloads also ends their metadata lifetime. The next cold
    // registration removes all expired weak entries.
    cache.clear();
    let mut key = cache_key(0);
    key.layer_id = 200;
    let operation = cache.begin_operation(key, 1, 4).unwrap();
    assert_eq!(operation.registered_bank_count(), 1);
}

#[test]
fn foreign_bank_invalidates_layer_only_prefetch_capacity_proof() {
    let _guard = hold_metrics_test_lock();
    metrics().reset();
    let run = |hold_current: bool| {
        let mut cache = HostExpertCache::default();
        let weights = || {
            Ok(DequantizedExpert {
                expert: 0,
                fc1: vec![1.0],
                fc2: Vec::new(),
                fc3: None,
                _residency: None,
                _grant: None,
            })
        };
        let mut foreign = cache_key(0);
        foreign.layer_id = 99;
        let mut disposable = cache_key(0);
        disposable.layer_id = 100;
        for _ in 0..2 {
            drop(cache.lease(disposable.clone(), 4, 8, weights).unwrap());
        }
        for _ in 0..4 {
            drop(cache.lease(foreign.clone(), 4, 8, weights).unwrap());
        }
        drop(cache.lease(cache_key(0), 4, 8, weights).unwrap());
        for _ in 0..2 {
            drop(cache.lease(cache_key(1), 4, 8, weights).unwrap());
        }
        cache.trim_to_budget(4).unwrap();
        assert!(cache.entries.contains_key(&foreign));
        let current = cache.lease(cache_key(0), 4, 8, weights).unwrap();
        assert!(cache.entries.contains_key(&cache_key(0)));
        let current = if hold_current {
            Some(current)
        } else {
            drop(current);
            None
        };
        drop(cache.lease(cache_key(1), 4, 8, weights).unwrap());
        let admitted = cache.entries.contains_key(&cache_key(1));
        drop(current);
        admitted
    };
    assert!(run(false), "serial admits the next expert");
    assert!(!run(true), "prefetch's live Arc prevents the serial victim");
}
