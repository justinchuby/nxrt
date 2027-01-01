use super::*;

#[test]
fn full_budget_refuses_cow_snapshot_before_allocation() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};

    let config = PageTensorConfig {
        page_size: 2,
        ..small_config(KvDType::F32)
    };
    let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let pool_bytes = PageTable::planned_pool_bytes(2, 1, &layer_configs, Some(&quant));
    let ledger = LeaseLedger::new(0, pool_bytes, 0);
    let governor = MemoryLedger::new(Arc::clone(&ledger));
    let mut cache = PagedKvCache::new_leased(
        2,
        quant,
        layer_configs,
        1,
        &governor,
        Tier::Host,
        HolderId::new(99),
    )
    .unwrap();
    let source = cache.create_sequence();
    cache
        .append_token_kv(
            source,
            &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
        )
        .unwrap();
    let forked = cache.fork(source, 1).unwrap();
    let shared = cache.page_table.get_sequence(source).unwrap()[0];
    let free_before = cache.page_table.free_count(Device::Gpu(0));
    let stats_before = cache.page_table.stats();
    let resident_before = cache.resident_bytes();

    assert!(matches!(
        cache.append_token_kv(
            forked,
            &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
        ),
        Err(KvError::MigrationPressure(_))
    ));
    assert_eq!(governor.used(Tier::Host), pool_bytes);
    assert_eq!(cache.page_table.free_count(Device::Gpu(0)), free_before);
    assert_eq!(cache.page_table.stats(), stats_before);
    assert_eq!(cache.resident_bytes(), resident_before);
    assert_eq!(cache.page_table.pages[&shared].ref_count, 2);
    assert_eq!(cache.len(forked).unwrap(), 1);
}

#[test]
fn full_budget_with_free_host_page_splits_without_rollback_storage() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};

    let config = PageTensorConfig {
        page_size: 2,
        ..small_config(KvDType::F32)
    };
    let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let pool_bytes = PageTable::planned_pool_bytes(2, 2, &layer_configs, Some(&quant));
    let ledger = LeaseLedger::new(0, pool_bytes, 0);
    let governor = MemoryLedger::new(Arc::clone(&ledger));
    let mut cache = PagedKvCache::new_leased(
        2,
        quant,
        layer_configs,
        2,
        &governor,
        Tier::Host,
        HolderId::new(100),
    )
    .unwrap();
    let source = cache.create_sequence();
    cache
        .append_token_kv(
            source,
            &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
        )
        .unwrap();
    let forked = cache.fork(source, 1).unwrap();
    let shared = cache.page_table.get_sequence(source).unwrap()[0];
    let free_before = cache.page_table.free_count(Device::Gpu(0));
    let stats_before = cache.page_table.stats();
    let resident_before = cache.resident_bytes();
    let meter = Arc::new(crate::KvTelemetry::default());
    cache.page_table.attach_telemetry(meter.clone());
    cache
        .append_token_kv(
            forked,
            &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
        )
        .unwrap();
    let traffic = meter.page_traffic();
    assert_eq!(traffic.cow_pages, 1);
    assert_eq!(traffic.cow_bytes, pool_bytes / 2);
    assert_eq!(traffic.snapshot_pages, 0);
    assert_eq!(traffic.peak_store_bytes, pool_bytes);
    assert_eq!(ledger.used(Tier::Host), pool_bytes);
    assert_eq!(cache.page_table.free_count(Device::Gpu(0)), free_before - 1);
    assert_eq!(
        cache.page_table.stats().allocations,
        stats_before.allocations + 1
    );
    assert_eq!(cache.resident_bytes(), resident_before + pool_bytes / 2);
    assert_eq!(cache.page_table.pages[&shared].ref_count, 1);
    assert_eq!(
        cache.materialize_sequence(source).unwrap().layers[0].key,
        [1., 2., 3., 4.]
    );
    assert_eq!(
        cache.materialize_sequence(forked).unwrap().layers[0].value,
        [11., 12., 13., 14., 15., 16., 17., 18.]
    );
    drop(cache);
    assert_eq!(ledger.used(Tier::Host), 0);
}

#[test]
fn cow_borrows_the_source_with_only_one_rollback_page_of_headroom() {
    use nxrt_memory_api::Tier;

    let (mut cache, forked, ledger, baseline, observed_copy, observed_drop) =
        governed_tracked_cow(false);
    cache
        .append_token_kv(
            forked,
            &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
        )
        .unwrap();
    assert_eq!(
        observed_copy.load(Ordering::Relaxed),
        baseline + baseline / 2
    );
    assert_eq!(observed_drop.load(Ordering::Relaxed), 0);
    assert_eq!(cache.pool_lease_bytes(), Some(baseline));
    assert_eq!(ledger.used(Tier::Host), baseline);
}

#[test]
fn cow_holds_credit_until_the_displaced_free_page_snapshot_drops() {
    use nxrt_memory_api::Tier;
    let (mut cache, forked, ledger, baseline, _, observed_drop) = governed_tracked_cow(false);
    // Route the free destination through the tracking factory as well.
    let target = cache.page_table.allocate(Device::Gpu(0)).unwrap();
    cache
        .page_table
        .migrate_page(target, Device::Gpu(1))
        .unwrap();
    cache
        .page_table
        .migrate_page(target, Device::Gpu(0))
        .unwrap();
    cache.page_table.free(target);
    assert_eq!(observed_drop.load(Ordering::Relaxed), 0);
    cache
        .append_token_kv(forked, &borrowed_layers(&small_layers([5., 6., 7., 8.])))
        .unwrap();
    assert_eq!(cache.page_table.get_sequence(forked).unwrap(), &[target]);
    assert_eq!(
        observed_drop.load(Ordering::Relaxed),
        baseline + baseline / 2
    );
    assert_eq!(ledger.used(Tier::Host), baseline);
    let full = cache.materialize_sequence(forked).unwrap();
    assert_eq!(full.layers[0].key, [1., 2., 3., 4., 5., 6., 7., 8.]);
    assert_eq!(
        full.layers[0].value,
        [11., 12., 13., 14., 15., 16., 17., 18.]
    );
}

#[test]
fn failed_cow_keeps_the_borrowed_source_and_releases_rollback_credit() {
    use nxrt_memory_api::Tier;

    let (mut cache, forked, ledger, baseline, observed_copy, observed_drop) =
        governed_tracked_cow(true);
    let shared = cache.page_table.get_sequence(forked).unwrap()[0];
    let free = *cache
        .page_table
        .pages
        .keys()
        .find(|&&p| p != shared)
        .unwrap();
    let generation = cache.page_table.pages[&free].allocation_generation();
    assert!(matches!(
        cache.append_token_kv(
            forked,
            &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
        ),
        Err(KvError::PageStoreCopyUnsupported { .. })
    ));
    let restored = &cache.page_table.pages[&free];
    assert_eq!(restored.allocation_generation(), generation);
    assert_eq!(restored.ref_count, 0);
    assert!(restored.host_view().unwrap().data.iter().all(|&x| x == 0.));
    assert_eq!(cache.page_table.pages[&shared].ref_count, 2);
    assert_eq!(
        cache.materialize_sequence(forked).unwrap().layers[0].key,
        [1., 2., 3., 4.]
    );
    assert_eq!(
        observed_copy.load(Ordering::Relaxed),
        baseline + baseline / 2
    );
    assert_eq!(observed_drop.load(Ordering::Relaxed), 0);
    assert_eq!(ledger.used(Tier::Host), baseline);
    assert_eq!(cache.len(forked).unwrap(), 1);
}

#[test]
fn cow_pressure_refusal_happens_before_tracked_snapshot_clone() {
    use nxrt_memory_api::Tier;

    let (mut cache, forked, ledger, baseline, observed_copy, observed_drop) =
        governed_tracked_cow(false);
    ledger.set_limit(Tier::Host, baseline + baseline / 2 - 1);

    assert!(matches!(
        cache.append_token_kv(
            forked,
            &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
        ),
        Err(KvError::MigrationPressure(_))
    ));
    assert_eq!(observed_copy.load(Ordering::Relaxed), 0);
    assert_eq!(observed_drop.load(Ordering::Relaxed), 0);
    assert_eq!(ledger.used(Tier::Host), baseline);
    assert_eq!(cache.len(forked).unwrap(), 1);
}

#[test]
fn boundary_appends_charge_each_new_page_until_pool_drop() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};

    // One hot slot. Each new backing needs a lasting grant, plus
    // temporary space for the previous page's migration.
    let bytes = 2 * 4 * size_of::<f32>() as u64;
    let ledger = LeaseLedger::new(0, bytes * 4, 0);
    let governor = MemoryLedger::new(Arc::clone(&ledger));
    let mut cache = PagedKvCache::new_leased(
        1,
        KvQuantConfig::homogeneous(KvDType::F32, 1),
        vec![LayerTensorConfig::new(1, 4)],
        1,
        &governor,
        Tier::Host,
        HolderId::new(104),
    )
    .unwrap();
    let seq = cache.create_sequence();
    let data = small_layers([1., 2., 3., 4.]);
    let rows = borrowed_layers(&data);
    for count in 1..=3 {
        cache.append_token_kv(seq, &rows).unwrap();
        assert_eq!(cache.page_table.pool_bytes(), bytes * count);
        assert_eq!(cache.pool_lease_bytes(), Some(bytes * count));
        assert_eq!(ledger.used(Tier::Host), bytes * count);
    }
    let stats = cache.page_table.stats();
    assert!(matches!(
        cache.append_token_kv(seq, &rows),
        Err(KvError::OutOfMemory { .. })
    ));
    assert_eq!(cache.len(seq).unwrap(), 3);
    assert_eq!(cache.page_table.stats().hot_evictions, stats.hot_evictions);
    assert_eq!(
        cache.page_table.stats().allocation_failures,
        stats.allocation_failures + 1
    );
    assert_eq!(cache.page_table.pool_bytes(), bytes * 3);
    assert_eq!(ledger.used(Tier::Host), bytes * 3);

    // Moving the victim separately releases its temporary credit.
    // The last page can now be admitted without a concurrent migration.
    cache.page_table.evict_lru_hot(None).unwrap();
    cache.append_token_kv(seq, &rows).unwrap();
    assert_eq!(cache.pool_lease_bytes(), Some(bytes * 4));
    assert_eq!(ledger.used(Tier::Host), bytes * 4);
    assert!(cache.append_token_kv(seq, &rows).is_err());
    assert_eq!(cache.len(seq).unwrap(), 4);
    assert_eq!(cache.page_table.pool_bytes(), bytes * 4);

    // Even at the hard limit an existing free slot needs no new grant.
    cache.remove(seq).unwrap();
    let other = cache.create_sequence();
    cache.append_token_kv(other, &rows).unwrap();
    assert_eq!(cache.page_table.total_pages(), 4);
    assert_eq!(ledger.used(Tier::Host), bytes * 4);
    drop(cache);
    assert_eq!(ledger.used(Tier::Host), 0);
}

#[test]
fn cow_persistent_growth_is_absorbed_into_pool_lease() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};

    let config = PageTensorConfig {
        page_size: 2,
        ..small_config(KvDType::F32)
    };
    let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let page_bytes = PageTable::planned_pool_bytes(2, 1, &layer_configs, Some(&quant));
    let ledger = LeaseLedger::new(0, page_bytes * 5, 0);
    let governor = MemoryLedger::new(Arc::clone(&ledger));
    let mut cache = PagedKvCache::new_leased(
        2,
        quant,
        layer_configs,
        1,
        &governor,
        Tier::Host,
        HolderId::new(102),
    )
    .unwrap();
    let source = cache.create_sequence();
    cache
        .append_token_kv(
            source,
            &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
        )
        .unwrap();
    let forked = cache.fork(source, 1).unwrap();

    cache
        .append_token_kv(
            forked,
            &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
        )
        .unwrap();

    assert_eq!(cache.pool_lease_bytes(), Some(page_bytes * 2));
    assert_eq!(ledger.used(Tier::Host), page_bytes * 2);
    assert_eq!(cache.page_table.total_pages(), 2);
}

#[test]
fn repeated_cow_growth_accumulates_exact_persistent_pool_bytes() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};

    const GROWTHS: usize = 3;
    let config = PageTensorConfig {
        page_size: 4,
        ..small_config(KvDType::F32)
    };
    let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let page_bytes = PageTable::planned_pool_bytes(4, 1, &layer_configs, Some(&quant));
    let ledger = LeaseLedger::new(0, page_bytes * (GROWTHS as u64 + 4), 0);
    let governor = MemoryLedger::new(Arc::clone(&ledger));
    let mut cache = PagedKvCache::new_leased(
        4,
        quant,
        layer_configs,
        1,
        &governor,
        Tier::Host,
        HolderId::new(103),
    )
    .unwrap();
    let source = cache.create_sequence();
    cache
        .append_token_kv(
            source,
            &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
        )
        .unwrap();
    let forks = (0..GROWTHS)
        .map(|_| cache.fork(source, 1).unwrap())
        .collect::<Vec<_>>();

    for (index, forked) in forks.into_iter().enumerate() {
        cache
            .append_token_kv(
                forked,
                &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
            )
            .unwrap();
        let expected = page_bytes * (index as u64 + 2);
        assert_eq!(cache.pool_lease_bytes(), Some(expected));
        assert_eq!(ledger.used(Tier::Host), expected);
    }
}

#[test]
fn failed_cow_growth_releases_persistent_preflight_after_page_drop() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};

    let config = PageTensorConfig {
        page_size: 2,
        ..small_config(KvDType::F32)
    };
    let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let page_bytes = PageTable::planned_pool_bytes(2, 1, &layer_configs, Some(&quant));
    let ledger = LeaseLedger::new(0, page_bytes * 5, 0);
    let governor = MemoryLedger::new(Arc::clone(&ledger));
    let mut cache = PagedKvCache::new_leased(
        2,
        quant,
        layer_configs,
        1,
        &governor,
        Tier::Host,
        HolderId::new(104),
    )
    .unwrap();
    let source = cache.create_sequence();
    cache
        .append_token_kv(
            source,
            &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
        )
        .unwrap();
    let forked = cache.fork(source, 1).unwrap();
    let shared = cache.page_table.get_sequence(source).unwrap()[0];
    let observed_copy = Arc::new(AtomicU64::new(0));
    let observed_drop = Arc::new(AtomicU64::new(0));
    let fail = Arc::new(AtomicBool::new(false));
    cache
        .page_table
        .set_migration_factory(Arc::new(LeaseTrackedFactory {
            ledger: Arc::clone(&ledger),
            observed_copy_used: observed_copy,
            observed_snapshot_drop_used: observed_drop,
            fail_copy: Arc::clone(&fail),
        }));
    cache
        .page_table
        .migrate_page(shared, Device::Gpu(1))
        .unwrap();
    fail.store(true, Ordering::Relaxed);

    assert!(
        cache
            .append_token_kv(
                forked,
                &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
            )
            .is_err()
    );
    assert_eq!(cache.pool_lease_bytes(), Some(page_bytes));
    assert_eq!(ledger.used(Tier::Host), page_bytes);
    assert_eq!(cache.page_table.total_pages(), 1);
    assert_eq!(cache.len(forked).unwrap(), 1);
}
