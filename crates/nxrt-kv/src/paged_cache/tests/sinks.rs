use super::*;

#[test]
fn sink_only_cuts_fork_and_rewind_as_contiguous_prefixes() -> Result<(), KvError> {
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
    let root = cache.create_sequence();
    for i in 0..10 {
        cache.append_token_kv(root, &borrowed_layers(&layers(i as f32)))?;
    }
    cache.apply_sliding_window_with_sinks(root, 3, 3)?;
    let saved = cache.materialize_sequence(root)?;
    assert_eq!((saved.sink_len, saved.start_position), (4, 6));
    for cut in 0..=4 {
        cache.validate_attention_cut(root, cut, cut, cut)?;
        cache.validate_fork(root, cut)?;
        let a = cache.fork(root, cut)?;
        let b = cache.fork(root, 10)?;
        cache.validate_rewind_to(b, cut)?;
        cache.rewind_to(b, cut)?;
        let view = cache.materialize_sequence(a)?;
        assert_eq!(
            (view.sink_len, view.start_position, view.sequence_len),
            (0, 0, cut)
        );
        assert_eq!(cache.materialize_sequence(b)?, view);
        assert_eq!(cache.materialize_sequence_to(root, cut)?, view);
        let mut order: Vec<_> = (0..cut).map(|i| i as f32).collect();
        order.push(99.);
        cache.append_token_kv(a, &borrowed_layers(&layers(99.)))?;
        assert_materialized_order(&cache, a, &order);
        assert_eq!(cache.materialize_sequence(root)?, saved);
        cache.remove(a)?;
        cache.remove(b)?;
    }
    assert!(matches!(
        cache.fork(root, 5),
        Err(KvError::PositionEvicted { .. })
    ));
    assert!(matches!(
        cache.rewind_to(root, 5),
        Err(KvError::PositionEvicted { .. })
    ));
    assert_eq!(cache.materialize_sequence(root)?, saved);
    Ok(())
}

#[test]
fn window_transitions_match_full_page_intersections() -> Result<(), KvError> {
    let policies = [1, 3, 7, usize::MAX].into_iter().flat_map(|window| {
        [0, 1, 3, 5, usize::MAX]
            .into_iter()
            .map(move |sinks| (window, sinks))
    });
    for size in 1..=5 {
        for end in [0usize, 1, 6, 13] {
            let mut cache = PagedKvCache::new(size, 16);
            let root = cache.create_sequence();
            cache.append(root, end)?;
            let ids = cache.page_table.get_sequence(root).unwrap().to_vec();
            // Independent oracle over the original absolute token ranges.
            let select = |window, sinks: usize| {
                ids.iter()
                    .copied()
                    .enumerate()
                    .filter_map(|(i, id)| {
                        (i * size < sinks.min(end) || (i + 1) * size > end.saturating_sub(window))
                            .then_some(id)
                    })
                    .collect::<Vec<_>>()
            };
            for (window, sinks) in policies.clone() {
                let parent = cache.fork(root, end)?;
                cache.apply_sliding_window_with_sinks(parent, window, sinks)?;
                let old = select(window, sinks);
                assert_eq!(cache.page_table.get_sequence(parent).unwrap(), old);
                let original = (cache.sink_len(parent)?, cache.retained_start(parent)?);
                for (window, sinks) in policies.clone() {
                    let child = cache.fork(parent, end)?;
                    let expected = select(window, sinks);
                    let result = cache.apply_sliding_window_with_sinks(child, window, sinks);
                    if expected.iter().all(|id| old.contains(id)) {
                        assert_eq!(result?, old.len() - expected.len());
                        assert_eq!(cache.page_table.get_sequence(child).unwrap(), expected);
                        let missing = (ids.len() - expected.len()) * size;
                        assert_eq!(cache.retained_buffer_len(child)?, end - missing);
                        if missing > 0 {
                            assert_eq!(
                                cache.retained_start(child)?,
                                end.saturating_sub(window) / size * size
                            );
                        }
                    } else {
                        assert!(matches!(result, Err(KvError::PositionEvicted { .. })));
                        assert_eq!(cache.page_table.get_sequence(child).unwrap(), old);
                        assert_eq!(
                            (cache.sink_len(child)?, cache.retained_start(child)?),
                            original
                        );
                    }
                    cache.remove(child)?;
                }
                cache.remove(parent)?;
            }
            assert_eq!(cache.page_table.live_page_counts(), (ids.len(), 0));
        }
    }
    Ok(())
}

#[test]
fn sliding_window_with_zero_sinks_matches_plain_window() {
    let mut plain = PagedKvCache::new_with_tensor_config(config(), 16);
    let mut sunk = PagedKvCache::new_with_tensor_config(config(), 16);
    let a = plain.create_sequence();
    let b = sunk.create_sequence();
    for position in 0..9 {
        let token = layers(position as f32 * 1000.0);
        plain.append_token_kv(a, &borrowed_layers(&token)).unwrap();
        sunk.append_token_kv(b, &borrowed_layers(&token)).unwrap();
    }
    assert_eq!(
        plain.apply_sliding_window(a, 3).unwrap(),
        sunk.apply_sliding_window_with_sinks(b, 3, 0).unwrap(),
    );
    assert_eq!(sunk.page_table.sequence_sink_len(b), Some(0));
    assert_eq!(
        plain.retained_range(a).unwrap(),
        sunk.retained_range(b).unwrap()
    );
    assert_eq!(
        plain.materialize_sequence(a).unwrap(),
        sunk.materialize_sequence(b).unwrap()
    );
}

#[test]
fn sliding_window_with_sinks_no_gap_when_window_covers_sequence() {
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
    let seq = cache.create_sequence();
    for position in 0..4 {
        let token = layers(position as f32 * 1000.0);
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();
    }
    // window (4) + sinks cover the whole 4-token sequence: no eviction, no gap.
    assert_eq!(cache.apply_sliding_window_with_sinks(seq, 4, 2).unwrap(), 0);
    assert_eq!(cache.page_table.sequence_sink_len(seq), Some(0));
    assert_eq!(cache.retained_start(seq).unwrap(), 0);
    assert_materialized_order(&cache, seq, &[0.0, 1000.0, 2000.0, 3000.0]);
}

#[test]
fn sliding_window_with_zero_window_is_rejected() {
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
    let seq = cache.create_sequence();
    cache
        .append_token_kv(seq, &borrowed_layers(&layers(0.0)))
        .unwrap();
    assert!(matches!(
        cache.apply_sliding_window_with_sinks(seq, 0, 2),
        Err(KvError::InvalidWindowSize)
    ));
}

#[test]
fn cache_without_sliding_window_retains_full_sequence() {
    let mut cache = PagedKvCache::new(2, 4);
    let seq = cache.create_sequence();
    cache.append(seq, 7).unwrap();

    assert_eq!(cache.len(seq).unwrap(), 7);
    assert_eq!(cache.retained_range(seq).unwrap(), 0..7);
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 4);
}

#[test]
fn rewind_truncates_pages_and_sequence_length() {
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 4);
    let seq = cache.create_sequence();
    for i in 0..3 {
        let token = layers(i as f32 * 10.0);
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();
    }

    cache.rewind_to(seq, 1).unwrap();

    assert_eq!(cache.len(seq).unwrap(), 1);
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
    assert_eq!(cache.page_table.free_count(Device::Gpu(0)), 3);
    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(materialized.sequence_len, 1);
}

#[test]
fn count_append_len_and_rewind_still_work() {
    let mut cache = PagedKvCache::new(4, 4);
    let seq = cache.create_sequence();
    cache.append(seq, 5).unwrap();
    assert_eq!(cache.len(seq).unwrap(), 5);
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 2);
    cache.rewind_to(seq, 4).unwrap();
    assert_eq!(cache.len(seq).unwrap(), 4);
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
}

#[test]
fn rewind_preserves_initialized_rows_until_the_tail_is_exclusive() {
    let mut cache = PagedKvCache::new(4, 2);
    let owner = cache.create_sequence();
    cache.append(owner, 7).unwrap();
    let tail = cache.page_table.get_sequence(owner).unwrap()[1];
    let child = cache.fork(owner, 7).unwrap();
    cache.rewind_to(child, 6).unwrap();
    assert_eq!(cache.len(child).unwrap(), 6);
    assert_eq!(cache.len(owner).unwrap(), 7);
    assert_eq!(cache.page_table.pages[&tail].filled, 3);
    assert_eq!(cache.page_table.live_page_counts(), (2, 2));

    cache.remove(owner).unwrap();
    cache.rewind_to(child, 5).unwrap();
    assert_eq!(cache.page_table.pages[&tail].filled, 1);
    cache.append(child, 1).unwrap();
    assert_eq!(cache.page_table.pages[&tail].filled, 2);
    assert_eq!(cache.page_table.live_page_counts(), (2, 0));
}

#[test]
fn zero_page_size_rejects_even_an_empty_cut_without_dividing_by_zero() {
    let mut cache = PagedKvCache::new(0, 0);
    let seq = cache.create_sequence();
    assert!(
        cache
            .fork(seq, 0)
            .unwrap_err()
            .to_string()
            .contains("page size must be positive")
    );
    assert!(cache.rewind_to(seq, 0).is_err());
    assert!(cache.apply_sliding_window(seq, 1).is_err());
    assert!(cache.apply_sliding_window_with_sinks(seq, 1, 1).is_err());
}

#[test]
fn failed_fork_releases_the_acquired_prefix_before_publication() -> Result<(), KvError> {
    let mut cache = PagedKvCache::new(2, 4);
    let root = cache.create_sequence();
    cache.append(root, 6)?;
    let ids = cache.page_table.get_sequence(root).unwrap().to_vec();
    let tail = ids[2];
    let next = cache.next_seq_id;
    cache.page_table.pages.get_mut(&tail).unwrap().ref_count = u32::MAX;
    assert!(matches!(cache.fork(root, 6),
            Err(KvError::PageRetainFailed { seq, page }) if seq == root && page == tail));
    assert_eq!(cache.next_seq_id, next);
    assert_eq!(cache.page_table.sequences.len(), 1);
    assert_eq!(cache.page_table.pages[&tail].ref_count, u32::MAX);
    cache.page_table.pages.get_mut(&tail).unwrap().ref_count = 1;
    assert_eq!(cache.page_table.live_page_counts(), (3, 0));
    let retained = cache.fork(root, 6)?;
    cache.rewind_to(root, 0)?;
    assert_eq!(cache.page_table.get_sequence(retained).unwrap(), ids);
    cache.remove(retained)?;
    assert_eq!(cache.page_table.live_page_counts(), (0, 0));
    Ok(())
}

#[test]
fn malformed_window_boundaries_are_rejected_before_page_arithmetic() -> Result<(), KvError> {
    let mut cache = PagedKvCache::new(2, 4);
    let seq = cache.create_sequence();
    cache.append(seq, 6)?;
    for (sink, start) in [(4, 2), (0, 8), (0, 3), (1, 4)] {
        cache.page_table.set_sequence_start(seq, start);
        cache.page_table.set_sequence_sink_len(seq, sink);
        assert!(matches!(
            cache.apply_sliding_window(seq, 1),
            Err(KvError::InvalidTensorShape(_))
        ));
        assert!(cache.validate_attention_cut(seq, 6, 0, 5).is_err());
        assert!(cache.fork(seq, 6).is_err());
        assert!(cache.rewind_to(seq, 0).is_err());
        assert_eq!(cache.page_table.live_page_counts(), (3, 0));
        assert_eq!(cache.len(seq)?, 6);
    }
    Ok(())
}

#[test]
fn incomplete_prefix_is_rejected_before_a_fork_or_rewind() {
    let mut cache = PagedKvCache::new(4, 2);
    let seq = cache.create_sequence();
    cache.append(seq, 6).unwrap();
    let tail = cache
        .page_table
        .sequences
        .get_mut(&seq)
        .unwrap()
        .pop()
        .unwrap();
    let next = cache.next_seq_id;
    assert!(cache.apply_sliding_window(seq, 2).is_err());
    assert_eq!(cache.retained_start(seq).unwrap(), 0);
    let error = cache.validate_fork(seq, 5).unwrap_err();
    assert!(error.to_string().contains("restore the complete prefix"));
    assert!(cache.fork(seq, 5).is_err());
    assert!(cache.validate_rewind_to(seq, 5).is_err());
    assert!(cache.rewind_to(seq, 5).is_err());
    assert_eq!(cache.next_seq_id, next);
    assert_eq!(cache.page_table.live_page_counts(), (2, 0));
    assert_eq!(cache.len(seq).unwrap(), 6);
    cache.page_table.push_page(seq, tail);
    cache.validate_fork(seq, 5).unwrap();
    cache.validate_rewind_to(seq, 5).unwrap();
}

#[test]
fn append_after_fork_copies_shared_partial_page() {
    let mut cache = PagedKvCache::new(4, 4);
    let seq = cache.create_sequence();
    cache.append(seq, 2).unwrap();
    let original_page = cache.page_table.get_sequence(seq).unwrap()[0];

    let forked = cache.fork(seq, 2).unwrap();
    cache.append(forked, 1).unwrap();

    let forked_page = cache.page_table.get_sequence(forked).unwrap()[0];
    assert_ne!(original_page, forked_page);
    assert_eq!(cache.page_table.pages[&original_page].ref_count, 1);
    assert_eq!(cache.page_table.pages[&forked_page].ref_count, 1);
    assert_eq!(cache.len(seq).unwrap(), 2);
    assert_eq!(cache.len(forked).unwrap(), 3);
}

#[test]
fn promotion_pressure_keeps_both_residencies_and_releases_staging() {
    use nxrt_memory_api::Tier;
    // Each page needs 64 bytes. Two existing pages plus one replacement
    // fit. Reserving both replacements misses the budget by one byte.
    let (mut cache, ledger) = padded_cache(1, 4 * 64 - 1);
    let seq = cache.create_sequence();
    let peer = cache.create_sequence();
    for target in [seq, peer] {
        cache
            .append_token_kv(target, &borrowed_layers(&small_layers([1., 2., 3., 4.])))
            .unwrap();
    }
    let before = cache.materialize_sequence(seq).unwrap();
    let evicted = cache.page_table.stats().hot_evictions;
    for _ in 0..2 {
        assert!(matches!(
            cache.prefetch(seq, 0, 1),
            Err(KvError::MigrationPressure(_))
        ));
        assert_eq!(cache.sequence_hot_pages(seq), 0);
        assert_eq!(cache.sequence_hot_pages(peer), 1);
        assert_eq!(cache.page_table.stats().hot_evictions, evicted);
        assert_eq!(ledger.used(Tier::Host), 128);
    }
    cache.remove(peer).unwrap();
    assert_eq!(cache.prefetch(seq, 0, 1).unwrap(), 1);
    assert_eq!(cache.materialize_sequence(seq).unwrap(), before);
    assert_eq!(ledger.used(Tier::Host), 128);
}

#[test]
fn padded_batch_one_byte_short_releases_staging_and_keeps_both_sources() {
    use nxrt_memory_api::Tier;
    let (mut cache, ledger) = padded_cache(2, 128 + 2 * 128 - 1);
    let source = cache.create_sequence();
    for _ in 0..4 {
        cache
            .append_token_kv(source, &borrowed_layers(&small_layers([1., 2., 3., 4.])))
            .unwrap();
    }
    let table = &mut cache.page_table;
    let meter = Arc::new(crate::KvTelemetry::default());
    table.attach_telemetry(meter.clone());
    table.set_migration_factory(Arc::new(ToggleCopyFactory {
        max_padding: 64,
        fail_copy: Arc::new(AtomicBool::new(false)),
    }));
    assert!(matches!(
        table.evict_sequence_to_cold(source),
        Err(KvError::MigrationPressure(_))
    ));
    assert_eq!(table.sequence_hot_pages(source), 2);
    assert_eq!(meter.page_traffic().migration_pages, 1);
    assert_eq!(meter.page_traffic().peak_store_bytes, 256);
    assert_eq!(meter.page_traffic().store_bytes, 128);
    assert_eq!(table.leased_bytes(), Some(128));
    assert_eq!(ledger.used(Tier::Host), 128);
    table.set_migration_factory(Arc::new(crate::HostPageStoreFactory));
    assert_eq!(table.evict_sequence_to_cold(source).unwrap(), 2);
    assert_eq!(ledger.used(Tier::Host), 128);
}

#[test]
fn padded_migrations_keep_exact_grants_for_the_installed_backing() {
    use nxrt_memory_api::Tier;
    // Two 64-byte hot stores. CPU adds 64 bytes of padding per store.
    let (mut cache, ledger) = padded_cache(2, 512);
    let source = cache.create_sequence();
    for _ in 0..4 {
        cache
            .append_token_kv(source, &borrowed_layers(&small_layers([1., 2., 3., 4.])))
            .unwrap();
    }
    let table = &mut cache.page_table;
    let id = table.get_sequence(source).unwrap()[0];
    let meter = Arc::new(crate::KvTelemetry::default());
    table.attach_telemetry(meter.clone());
    let factory = |max_padding| {
        Arc::new(ToggleCopyFactory {
            max_padding,
            fail_copy: Arc::new(AtomicBool::new(false)),
        })
    };
    // A conservative estimate must release the unused allowance.
    table.set_migration_factory(factory(80));
    assert_eq!(
        table.migrate_page(id, Device::Cpu).unwrap().bytes_copied,
        64
    );
    assert_eq!(table.pool_bytes(), 192);
    assert_eq!(table.leased_bytes(), Some(192));
    assert_eq!(ledger.used(Tier::Host), 192);
    table.migrate_page(id, Device::Gpu(0)).unwrap();
    assert_eq!(ledger.used(Tier::Host), 128);
    for _ in 0..3 {
        assert_eq!(table.evict_sequence_to_cold(source).unwrap(), 2);
        assert_eq!(ledger.used(Tier::Host), 256);
        assert_eq!(table.leased_bytes(), Some(table.pool_bytes()));
        assert_eq!(table.restore_sequence_to_hot(source).unwrap(), 2);
        assert_eq!(table.leased_bytes(), Some(128));
        assert_eq!(ledger.used(Tier::Host), 128);
    }
    table.set_migration_factory(factory(63));
    let before = meter.page_traffic();
    let err = table.migrate_page(id, Device::Cpu).unwrap_err();
    assert!(err.to_string().contains("allocation_bytes"), "{err}");
    assert_eq!(meter.page_traffic().migration_pages, before.migration_pages);
    assert_eq!(table.sequence_hot_pages(source), 2);
    assert_eq!(ledger.used(Tier::Host), 128);
    drop(cache);
    assert_eq!(ledger.used(Tier::Host), 0);
}

#[test]
fn failed_cow_copy_rolls_back_allocation_without_capacity_loss() {
    use nxrt_memory_api::Tier;
    let (mut cache, ledger) = padded_cache(3, 512);
    let source = cache.create_sequence();
    cache
        .append_token_kv(
            source,
            &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
        )
        .unwrap();
    let forked = cache.fork(source, 1).unwrap();
    let shared_page = cache.page_table.get_sequence(source).unwrap()[0];
    let fail_copy = Arc::new(AtomicBool::new(false));
    cache
        .page_table
        .set_migration_factory(Arc::new(ToggleCopyFactory {
            max_padding: 64,
            fail_copy: Arc::clone(&fail_copy),
        }));
    cache
        .page_table
        .migrate_page(shared_page, Device::Gpu(1))
        .unwrap();
    for values in [[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]] {
        let unrelated = cache.create_sequence();
        cache
            .append_token_kv(unrelated, &borrowed_layers(&small_layers(values)))
            .unwrap();
    }

    cache.page_table.touch(shared_page);
    fail_copy.store(true, Ordering::Relaxed);

    let free_before = cache.page_table.free_count(Device::Gpu(0));
    let refs_before = cache.page_table.pages[&shared_page].ref_count;
    let resident_before = cache.resident_bytes();
    let stats_before = cache.page_table.stats();
    let hot_before = cache.page_table.hot_used_count();
    let residency_before = cache
        .page_table
        .pages
        .iter()
        .map(|(page_id, page)| (*page_id, page.residency()))
        .collect::<std::collections::HashMap<_, _>>();
    let meter = Arc::new(crate::KvTelemetry::default());
    cache.page_table.attach_telemetry(meter.clone());
    let bytes = cache.page_table.pool_bytes() / 3;
    for attempt in 1..=4 {
        assert!(
            cache
                .append_token_kv(
                    forked,
                    &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
                )
                .is_err()
        );
        assert_eq!(cache.page_table.free_count(Device::Gpu(0)), free_before);
        assert_eq!(cache.page_table.pages[&shared_page].ref_count, refs_before);
        assert_eq!(cache.resident_bytes(), resident_before);
        assert_eq!(cache.page_table.stats(), stats_before);
        assert_eq!(cache.page_table.hot_used_count(), hot_before);
        assert_eq!(
            cache
                .page_table
                .pages
                .iter()
                .map(|(page_id, page)| (*page_id, page.residency()))
                .collect::<std::collections::HashMap<_, _>>(),
            residency_before
        );
        assert_eq!(cache.len(forked).unwrap(), 1);
        // Restoring metadata cannot undo an already copied eviction.
        let traffic = meter.page_traffic();
        assert_eq!(traffic.cow_pages, 0);
        assert_eq!(traffic.cow_bytes, 0);
        assert_eq!(traffic.migration_pages, attempt);
        assert_eq!(traffic.migration_bytes, attempt * bytes);
        assert_eq!(traffic.snapshot_pages, attempt);
        assert_eq!(traffic.snapshot_bytes, attempt * bytes);
        assert_eq!(traffic.store_bytes, cache.page_table.pool_bytes());
        assert_eq!(traffic.peak_store_bytes, 5 * bytes + 64);
        assert_eq!(ledger.used(Tier::Host), 3 * bytes);
    }

    fail_copy.store(false, Ordering::Relaxed);
    cache
        .append_token_kv(
            forked,
            &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
        )
        .unwrap();
    assert_eq!(meter.page_traffic().cow_bytes, bytes);
    assert_eq!(meter.page_traffic().store_bytes, 4 * bytes + 64);
    assert_eq!(meter.page_traffic().peak_store_bytes, 5 * bytes + 64);
    assert_eq!(ledger.used(Tier::Host), 4 * bytes + 64);
    assert_eq!(cache.len(forked).unwrap(), 2);
    assert_eq!(cache.page_table.pages[&shared_page].ref_count, 1);
}
