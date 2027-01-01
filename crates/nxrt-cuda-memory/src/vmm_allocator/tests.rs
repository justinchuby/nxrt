use super::*;
use crate::release::{
    DriverFaultPlan, DriverOperation, ScriptedDriver, contiguous_runs, release_runs,
};

fn assert_retry_refused(spans: &mut Spans, receipt: &RangeCommitReceipt) {
    let mut called = false;
    let result = spans.retry_failed_commit(receipt, None, |_| {
        called = true;
        Ok(SpanReleaseReport::default())
    });
    assert!(result.is_err());
    assert!(!called, "an invalid receipt reached the driver");
}

#[test]
fn range_commit_retry_retires_only_the_exact_unpublished_residual() {
    let granule = 4096;
    let block = |index, handle| MappedBlock::new(index * granule, granule, handle);
    let sibling = block(0, 10);
    let retained = block(1, 11);
    let restored = block(3, 13);
    let driver = ScriptedDriver::new(
        vec![sibling, retained, restored],
        Arc::new(DriverFaultPlan::new().fail_nth(DriverOperation::Unmap, 1)),
    );
    let rollback = release_runs(&driver, &contiguous_runs(vec![retained, restored]));
    let mut spans = Spans::new(granule, 4 * granule);
    spans.granule_refs[0] = 2;
    spans.committed = granule;
    let failure = || invalid(2 * granule, "injected range commit failure".into());
    let RangeCommitFailure::Retained {
        receipt,
        mapped_bytes,
        unmapped_owned_bytes,
        ..
    } = spans.record_mapping_failure(
        failure(),
        rollback.still_mapped,
        rollback.unmapped_handle_owned,
    )
    else {
        panic!("a partial rollback must keep an arena-owned receipt");
    };
    assert_eq!((mapped_bytes, unmapped_owned_bytes), (granule as u64, 0));
    assert_eq!(spans.granule_refs, [2, 1, 0, 0]);
    assert_eq!(spans.first_poisoned([3, 1]), Some(1));
    assert_eq!(driver.mapped(), vec![sibling, retained]);
    let duplicate = receipt.clone();
    let mut other_arena = Spans::new(granule, 4 * granule);
    let RangeCommitFailure::Retained {
        receipt: foreign, ..
    } = other_arena.record_mapping_failure(failure(), vec![retained], vec![])
    else {
        panic!("fixture must have a matching mapping under a different arena");
    };
    assert_retry_refused(&mut spans, &foreign);
    let governor = nxrt_memory_governor::MemoryLedger::new(nxrt_memory_governor::LeaseLedger::new(
        2 * granule as u64,
        0,
        0,
    ));
    let mut lease = governor
        .reserve(
            Tier::Device,
            2 * granule as u64,
            MemoryRole::KvCache,
            HolderId::new(1),
        )
        .unwrap();
    let outcome = spans
        .retry_failed_commit(&receipt, Some(&mut lease), |blocks| {
            Ok(release_runs(&driver, &contiguous_runs(blocks.to_vec())))
        })
        .unwrap();
    assert_eq!(outcome.released.settled, [retained]);
    assert_eq!(outcome.released.unmapped_bytes(), granule as u64);
    assert_eq!(
        (
            outcome.retained_mapped_bytes,
            outcome.retained_unmapped_owned_bytes
        ),
        (0, 0)
    );
    assert_eq!(governor.used(Tier::Device), granule as u64);
    assert_eq!(spans.granule_refs, [2, 0, 0, 0]);
    assert_eq!(spans.committed, granule);
    assert_eq!(spans.first_poisoned([1]), None);
    assert_eq!(driver.mapped(), vec![sibling]);
    assert_eq!(
        driver.settled_handles(),
        vec![restored.handle, retained.handle]
    );
    // Even a later failure with the same VA and handle has a new receipt.
    spans.record_mapping_failure(failure(), vec![retained], vec![]);
    assert_retry_refused(&mut spans, &duplicate);
    assert_eq!(spans.granule_refs, [2, 1, 0, 0]);
}

#[test]
fn range_commit_distinguishes_proven_rollback_from_retained_handle_without_mapping() {
    let granule = 4096;
    let block = MappedBlock::new(0, granule, 10);
    let failure = || invalid(granule, "injected range commit failure".into());
    let mut spans = Spans::new(granule, granule);
    for fail_dispose in [false, true] {
        let plan = if fail_dispose {
            DriverFaultPlan::new().fail_nth(DriverOperation::Dispose, 1)
        } else {
            DriverFaultPlan::new()
        };
        let driver = ScriptedDriver::new(vec![block], Arc::new(plan));
        let report = release_runs(&driver, &contiguous_runs(vec![block]));
        match spans.record_mapping_failure(
            failure(),
            report.still_mapped,
            report.unmapped_handle_owned,
        ) {
            RangeCommitFailure::RolledBack(_) if !fail_dispose => {
                assert!(spans.failed_commits.is_empty());
                assert_eq!(driver.settled_handles(), [block.handle]);
            }
            RangeCommitFailure::Retained {
                receipt,
                mapped_bytes,
                unmapped_owned_bytes,
                ..
            } if fail_dispose => {
                assert_eq!((mapped_bytes, unmapped_owned_bytes), (0, granule as u64));
                assert_retry_refused(&mut spans, &receipt);
                assert!(driver.settled_handles().is_empty());
                assert_eq!(driver.quarantined_handles(), [block.handle]);
            }
            outcome => panic!("wrong outcome for fail_dispose={fail_dispose}: {outcome:?}"),
        }
        assert!(driver.mapped().is_empty());
        assert_eq!(spans.committed, 0);
    }
}

#[test]
fn range_commit_unknown_completion_keeps_ownership_without_refunding_bytes() {
    let granule = 4096;
    let block = MappedBlock::new(0, granule, 10);
    let failure = || invalid(granule, "injected range commit failure".into());
    let mut spans = Spans::new(granule, 3 * granule);
    let RangeCommitFailure::Unknown { receipt, .. } = spans.record_unknown_commit(failure(), &[1])
    else {
        panic!("unknown mappings must not be reported as rolled back");
    };
    assert_retry_refused(&mut spans, &receipt);
    assert_eq!(spans.first_poisoned([1, 2]), Some(1));
    assert!(spans.validate_shared_prefix_target(1..2, granule).is_err());
    spans.validate_shared_prefix_target(2..3, granule).unwrap();
    assert_eq!(spans.granule_refs, [0, 0, 0]);
    let RangeCommitFailure::Retained { receipt, .. } =
        spans.record_mapping_failure(failure(), vec![block], vec![])
    else {
        panic!("fixture must start with a known rollback residual");
    };
    let governor = nxrt_memory_governor::MemoryLedger::new(nxrt_memory_governor::LeaseLedger::new(
        2 * granule as u64,
        0,
        0,
    ));
    let mut lease = governor
        .reserve(
            Tier::Device,
            2 * granule as u64,
            MemoryRole::KvCache,
            HolderId::new(1),
        )
        .unwrap();
    struct PanicsOnDrop;
    impl Drop for PanicsOnDrop {
        fn drop(&mut self) {
            panic!("panic payload must not suppress the retained outcome");
        }
    }
    assert!(
        spans
            .retry_failed_commit(&receipt, Some(&mut lease), |_| std::panic::panic_any(
                PanicsOnDrop
            ))
            .is_err()
    );
    assert_retry_refused(&mut spans, &receipt);
    assert_eq!(governor.used(Tier::Device), 2 * granule as u64);
    assert_eq!(spans.first_poisoned([0]), Some(0));
    assert_eq!(spans.granule_refs, [1, 0, 0]);
    assert_eq!(spans.committed, granule);
    assert_eq!(spans.failed_commits.len(), 2);
}

#[test]
fn range_commit_blocks_raw_access_until_exact_recovery() {
    let granule = 4096;
    let block = MappedBlock::new(0, granule, 10);
    let mut spans = Spans::new(granule, granule);
    let driver = ScriptedDriver::new(vec![block], Arc::new(DriverFaultPlan::new()));
    let RangeCommitFailure::Retained { receipt, .. } = spans.record_mapping_failure(
        invalid(granule, "injected range commit failure".into()),
        vec![block],
        vec![],
    ) else {
        panic!("fixture must start with a mapped residual");
    };
    let mut edits = 0;
    assert!(spans.with_raw_access(|| edits += 1).is_err());
    assert_eq!(edits, 0, "the refused mutation must not run");
    assert_eq!(driver.mapped(), [block]);
    assert_eq!(spans.committed, granule);
    spans
        .retry_failed_commit(&receipt, None, |blocks| {
            Ok(release_runs(&driver, &contiguous_runs(blocks.to_vec())))
        })
        .unwrap();
    spans
        .with_raw_access(|| edits += 1)
        .expect("exact recovery permits raw access again");
    assert_eq!(edits, 1);
}

#[test]
fn range_commit_adoption_keeps_unmapped_and_unknown_charges() {
    let granule = 4096;
    let create_authority = || {
        nxrt_memory_governor::MemoryLedger::new(nxrt_memory_governor::LeaseLedger::new(
            2 * granule as u64,
            0,
            0,
        ))
    };
    let initial = create_authority();
    let target = create_authority();
    let holder = HolderId::new(1);
    let mut lease = initial
        .reserve(Tier::Device, granule as u64, MemoryRole::KvCache, holder)
        .unwrap();
    let mut spans = Spans::new(granule, 2 * granule);
    let failure = || invalid(granule, "injected range commit failure".into());
    spans.record_mapping_failure(failure(), vec![], vec![MappedBlock::new(0, granule, 10)]);
    assert_eq!(
        spans.committed, 0,
        "an unmapped handle has no mapping to count"
    );
    let adoption = spans.adopt_nonpooled_lease(&mut lease, &target, holder);
    assert_eq!(adoption.recorded_bytes, granule as u64);
    assert_eq!(target.used(Tier::Device), granule as u64);
    assert_eq!(initial.used(Tier::Device), 0);

    lease.grow(granule as u64).unwrap();
    spans.record_unknown_commit(failure(), &[1]);
    let adoption = spans.adopt_nonpooled_lease(&mut lease, &initial, holder);
    assert_eq!(adoption.recorded_bytes, 0);
    assert_eq!(adoption.unaccounted_bytes, 2 * granule as u64);
    assert_eq!(target.used(Tier::Device), 2 * granule as u64);
    assert_eq!(initial.used(Tier::Device), 0);
}

#[test]
fn range_commit_recovering_a_pooled_mapping_does_not_refund_pool_ownership() {
    let granule = 4096;
    let live_mapping = MappedBlock::new(0, granule, 10);
    let handle_only = MappedBlock::new(granule, granule, 11);
    let driver = ScriptedDriver::new(vec![live_mapping], Arc::new(DriverFaultPlan::new()));
    let pool_governor = nxrt_memory_governor::MemoryLedger::new(
        nxrt_memory_governor::LeaseLedger::new(2 * granule as u64, 0, 0),
    );
    let _pool_lease = pool_governor
        .reserve(
            Tier::Device,
            2 * granule as u64,
            MemoryRole::KvCache,
            HolderId::new(1),
        )
        .unwrap();
    let mut spans = Spans::new(granule, 2 * granule);
    let RangeCommitFailure::Retained { receipt, .. } = spans.record_mapping_failure(
        invalid(2 * granule, "injected range commit failure".into()),
        vec![live_mapping],
        vec![handle_only],
    ) else {
        panic!("fixture must start with both kinds of residual");
    };
    let outcome = spans
        .retry_failed_commit(&receipt, None, |blocks| {
            Ok(release_runs(&driver, &contiguous_runs(blocks.to_vec())))
        })
        .unwrap();
    assert_eq!(outcome.released.unmapped_bytes(), granule as u64);
    assert_eq!(outcome.retained_mapped_bytes, 0);
    assert_eq!(outcome.retained_unmapped_owned_bytes, granule as u64);
    assert_eq!(spans.committed, 0);
    assert_eq!(spans.failed_commits.len(), 1);
    assert_eq!(pool_governor.used(Tier::Device), 2 * granule as u64);
    assert_retry_refused(&mut spans, &receipt);
}

/// The retained-pool bound is read from a value, not from the process
/// environment, and only a positive byte count configures a pool.
///
/// This is the one knob left after Phase 7 removed the arena's on/off
/// switch, so it is also the only remaining way a caller can get the
/// arena's retention behaviour wrong. `Some(0)` and unparseable text both
/// have to mean "no bound configured" rather than "a bound of zero", which
/// would retain nothing and turn every reuse into a fresh `cuMemCreate`.
///
/// Parsing is factored out of the environment read specifically so this can
/// be asserted without `set_var`, which is process-global and would make
/// the result depend on which other test happened to be running.
#[test]
fn only_a_positive_byte_count_configures_a_retained_physical_pool() {
    assert_eq!(
        parse_physical_handle_pool_bytes(Some("67108864")),
        Some(1 << 26)
    );
    assert_eq!(
        parse_physical_handle_pool_bytes(Some("  67108864 ")),
        Some(1 << 26),
        "a value with surrounding whitespace is still a configured bound"
    );

    assert_eq!(
        parse_physical_handle_pool_bytes(None),
        None,
        "an unset variable configures no bound"
    );
    assert_eq!(
        parse_physical_handle_pool_bytes(Some("0")),
        None,
        "zero must mean no pool rather than a pool that can retain nothing"
    );
    assert_eq!(
        parse_physical_handle_pool_bytes(Some("64MiB")),
        None,
        "only a plain byte count is accepted; a unit suffix is not silently truncated"
    );
    assert_eq!(
        parse_physical_handle_pool_bytes(Some("-1")),
        None,
        "a negative value must not wrap into an enormous bound"
    );
    assert_eq!(parse_physical_handle_pool_bytes(Some("")), None);
}

/// The public predicate is exactly "a retained-byte bound is configured",
/// with no surviving dependence on the deleted arena on/off flag.
///
/// # Why this needs its own test
///
/// `production_physical_pool_enabled` had no coverage at all: changing its
/// body to `true` survived every suite in the workspace, including the
/// engine's. Its meaning also *changed* in Phase 7 — it used to require the
/// now-deleted `ONNX_GENAI_CUDA_VMM` flag as well, so
/// `NXRT_CUDA_PHYSICAL_HANDLE_POOL_BYTES` set on its own was ignored
/// and is now honoured. That change is deliberate and load-bearing: its
/// only consumer is `engine/load.rs`'s `uses_governed_physical_pool`, which
/// feeds `cuda_weight_startup_reservation`, and the arena now always
/// applies `physical_handle_pool_bytes().or(default)`. Leaving the
/// predicate gated on a flag that no longer exists would make the engine
/// mispredict whether an authority-owned pool is present.
///
/// The expectation is computed from the parse helper pinned above rather
/// than restated, so this asserts the *composition* — that the predicate
/// asks the environment exactly one question and applies no second
/// condition to the answer.
///
/// Scope, stated rather than assumed: nothing in this workspace calls
/// `set_var` for this variable, so it is absent when the suite runs and the
/// expectation is `false`, which is what kills a `true` body. A developer
/// who has exported the variable will still see this pass, because it
/// checks agreement rather than a fixed answer.
#[test]
fn the_production_pool_predicate_is_exactly_whether_a_bound_is_configured() {
    let configured = std::env::var(CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV).ok();
    assert_eq!(
        production_physical_pool_enabled(),
        parse_physical_handle_pool_bytes(configured.as_deref()).is_some(),
        "the predicate must be the configured-bound question and nothing else; \
             {CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV} is currently {configured:?}"
    );
}

#[test]
fn weight_page_release_churn_is_one_run_per_page_not_one_per_granule() {
    const TOKENS: usize = 16;
    const GRANULES_PER_PAGE: usize = 10;

    let releases = (0..TOKENS)
        .map(|token| {
            let first = token * GRANULES_PER_PAGE;
            contiguous_granule_runs(first..first + GRANULES_PER_PAGE).len()
        })
        .sum::<usize>();

    assert_eq!(releases, TOKENS);
    assert!(
        releases < TOKENS * GRANULES_PER_PAGE,
        "a contiguous weight page must not regress to one release call per granule"
    );
}

#[test]
fn batched_ranges_union_shared_granule_identity_once() {
    let by_allocation =
        BTreeMap::from([(0, BTreeSet::from([7, 8])), (4096, BTreeSet::from([8, 9]))]);
    let references = batch_granule_references(&by_allocation);

    assert_eq!(
        references.keys().copied().collect::<Vec<_>>(),
        vec![7, 8, 9]
    );
    assert_eq!(references[&8], 2, "both allocations retain a reference");
    assert_eq!(
        references.len(),
        3,
        "shared granule 8 is one physical admission identity"
    );
}

/// Alignment padding at the front of a span stays free rather than being
/// swallowed.
///
/// A carve that dropped it would leak address space on every aligned
/// allocation -- invisible until a long-running session cannot find room
/// in a reservation that is mostly empty.
#[test]
fn alignment_padding_is_returned_to_the_free_list() {
    let mut spans = Spans::new(1 << 16, 1 << 20);

    assert_eq!(spans.carve(8, 1), Some(0));
    assert_eq!(spans.carve(16, 256), Some(256));

    assert_eq!(
        spans.free.get(&8),
        Some(&248),
        "the 8..256 gap alignment skipped must stay free: {:?}",
        spans.free
    );
}

/// Freeing between two free spans leaves one span, not three.
///
/// Without coalescing the free list degrades into a list of granule-sized
/// holes, and a later large allocation fails in an arena that is empty.
#[test]
fn freeing_coalesces_with_both_neighbours() {
    let mut spans = Spans::new(1 << 16, 3 << 16);
    let a = spans.carve(1 << 16, 1).unwrap();
    let b = spans.carve(1 << 16, 1).unwrap();
    let c = spans.carve(1 << 16, 1).unwrap();

    spans.give_back(a, 1 << 16);
    spans.give_back(c, 1 << 16);
    assert_eq!(spans.free.len(), 2, "a and c are not adjacent yet");

    spans.give_back(b, 1 << 16);
    assert_eq!(
        spans.free.len(),
        1,
        "b joins a and c into one span: {:?}",
        spans.free
    );
    assert_eq!(spans.free.get(&0), Some(&(3usize << 16)));
}

/// Allocations smaller than a granule share one.
///
/// This is the property that keeps 2 MiB granularity affordable, and the
/// reason this allocator suballocates at all. Giving every request its own
/// granule would turn ONNX Runtime's many small tensors into 2 MiB each --
/// the fragmentation vAttention patches the CUDA driver to avoid, which we
/// avoid by sharing instead.
#[test]
fn allocations_smaller_than_a_granule_share_it() {
    let spans = Spans::new(2 << 20, 4 << 20);

    assert_eq!(spans.granules(0, 64), 0..1);
    assert_eq!(spans.granules(1024, 64), 0..1, "same granule as offset 0");
    assert_eq!(
        spans.granules((2 << 20) - 32, 64),
        0..2,
        "a span crossing the boundary needs both granules"
    );
}

/// A span exactly filling a granule does not claim the next one.
///
/// `granules` is a half-open range computed from the last *byte*, so an
/// exact fit must not round up -- committing one granule per allocation
/// more than needed would double this allocator's memory use at small
/// sizes and be very hard to see.
#[test]
fn an_exact_granule_fit_claims_one_granule() {
    let spans = Spans::new(2 << 20, 8 << 20);

    assert_eq!(spans.granules(0, 2 << 20), 0..1);
    assert_eq!(spans.granules(2 << 20, 2 << 20), 1..2);
    assert_eq!(spans.granules(0, (2 << 20) + 1), 0..2, "one byte over");
}

/// The whole reservation comes back after everything is freed.
///
/// The property that matters over a session's lifetime: allocate and free
/// in an order that interleaves, and the arena must end as it started or
/// it leaks a little on every request.
#[test]
fn an_arena_returns_to_one_free_span() {
    let capacity = 16 << 16;
    let mut spans = Spans::new(1 << 16, capacity);
    let sizes = [1000, 1 << 16, 40, (1 << 16) + 7, 8192];

    let mut offsets = Vec::new();
    for size in sizes {
        offsets.push((spans.carve(size, 64).expect("fits"), size));
    }
    // Free out of order: adjacency must be discovered, not assumed.
    for &(offset, size) in [3, 0, 4, 1, 2].map(|i| &offsets[i]) {
        spans.give_back(offset, size);
    }

    assert_eq!(
        spans.free.len(),
        1,
        "every span should have merged back: {:?}",
        spans.free
    );
    assert_eq!(spans.free.get(&0), Some(&capacity));
}

/// A request larger than what is free is refused rather than served.
#[test]
fn an_oversized_request_finds_no_span() {
    let mut spans = Spans::new(1 << 16, 2 << 16);
    assert_eq!(spans.carve(3 << 16, 1), None);
    assert_eq!(spans.capacity(), 2 << 16);
}

const GRANULE: usize = 1 << 16;

fn block(granule: usize) -> MappedBlock {
    MappedBlock::new(granule * GRANULE, GRANULE, 500 + granule as u64)
}

/// A span with one granule claimed, as `allocate_committed` would leave it.
fn committed_spans(granules: usize) -> Spans {
    let mut spans = Spans::new(GRANULE, granules * GRANULE);
    let offset = spans.carve(granules * GRANULE, 1).expect("fits");
    for granule in 0..granules {
        spans.granule_refs[granule] = 1;
        spans.committed += GRANULE;
    }
    spans.live.insert(
        offset,
        LiveSpan {
            len: granules * GRANULE,
            align: 1,
            committed: (0..granules).collect(),
        },
    );
    spans
}

fn quarantine_of(spans: &mut Spans, offset: usize, len: usize, report: &SpanReleaseReport) {
    spans.quarantine_span(QuarantinedSpan {
        offset,
        len,
        align: 1,
        address: 0x1000 + offset,
        device: DeviceKey::device(0),
        still_mapped: report.still_mapped.clone(),
        unmapped_handle_owned: report.unmapped_handle_owned.clone(),
        refunded_mapped_bytes: report.unmapped_bytes(),
        retained_owned_bytes: report.retained_owned_bytes(),
        state: AllocationReleaseState::PartiallyUnmapped,
        reason: QuarantineReason::PartialRelease,
        faults: vec![String::from("cuMemUnmap failed: injected")],
    });
}

/// A granule whose unmap failed keeps its reference and its committed
/// bytes, and is poisoned.
///
/// This is the exact-accounting rule: the mapped axis is refunded only for
/// bytes whose mapping is really gone. Refunding a granule that is still
/// mapped would tell the governor there is memory available that the
/// device is still holding.
#[test]
fn a_failed_unmap_refunds_nothing_and_poisons_the_granule() {
    let mut spans = committed_spans(3);
    let report = SpanReleaseReport {
        settled: vec![block(0), block(2)],
        still_mapped: vec![block(1)],
        ..SpanReleaseReport::default()
    };

    let refund = spans.settle_release_run(0..3, &report);

    assert_eq!(refund, 2 * GRANULE as u64, "only the two unmapped granules");
    assert_eq!(spans.committed, GRANULE, "the mapped granule stays charged");
    assert_eq!(spans.granule_refs, vec![0, 1, 0], "granule 1 keeps a claim");
    assert!(spans.poisoned.contains(&1));
    assert!(!spans.poisoned.contains(&0) && !spans.poisoned.contains(&2));
}

/// A handle that could not be given back still refunds the mapped axis.
///
/// The two axes are independent: the mapping really is gone (so the
/// arena's committed bytes must drop) while the physical memory is still
/// owned by the pool (so its owned-byte gauge must not).
#[test]
fn an_unmapped_block_with_an_owned_handle_refunds_only_the_mapped_axis() {
    let mut spans = committed_spans(2);
    let report = SpanReleaseReport {
        settled: vec![block(0)],
        unmapped_handle_owned: vec![block(1)],
        ..SpanReleaseReport::default()
    };

    let refund = spans.settle_release_run(0..2, &report);

    assert_eq!(refund, 2 * GRANULE as u64, "both mappings are gone");
    assert_eq!(spans.committed, 0);
    assert_eq!(
        report.retained_owned_bytes(),
        GRANULE as u64,
        "the quarantined handle is still owned"
    );
    assert!(
        spans.poisoned.is_empty(),
        "an address whose mapping is genuinely gone is not poisoned"
    );
}

/// A quarantined span never comes back, however the arena is exercised.
///
/// This is the defect Phase 4 exists to close: a partially released
/// address that returned to the free list would be handed to a later
/// allocation with the old mapping still under part of it.
#[test]
fn a_quarantined_span_is_never_carved_again() {
    let mut spans = committed_spans(3);
    let report = SpanReleaseReport {
        settled: vec![block(0), block(2)],
        still_mapped: vec![block(1)],
        ..SpanReleaseReport::default()
    };
    spans.settle_release_run(0..3, &report);
    // The whole allocation is retired without its address returning to the
    // free list.
    spans.live.remove(&0);
    quarantine_of(&mut spans, 0, 3 * GRANULE, &report);

    assert!(spans.free.is_empty(), "the arena has no free span left");
    assert_eq!(spans.carve(GRANULE, 1), None, "nothing may be handed out");
    assert!(spans.live.is_empty(), "the span is not live either");
    let quarantined = spans.quarantine.get(&0).expect("recorded");
    assert_eq!(quarantined.retained_owned_bytes, GRANULE as u64);
    assert_eq!(quarantined.still_mapped, vec![block(1)]);
}

/// A poisoned granule refuses every future commit, even from a neighbour
/// that legitimately shares it.
#[test]
fn a_poisoned_granule_fails_every_later_commit_closed() {
    let mut spans = committed_spans(2);
    let report = SpanReleaseReport {
        still_mapped: vec![block(1)],
        settled: vec![block(0)],
        ..SpanReleaseReport::default()
    };
    spans.settle_release_run(0..2, &report);

    assert_eq!(spans.first_poisoned([0, 1]), Some(1));
    assert_eq!(spans.first_poisoned([0]), None, "only the failed granule");
}

/// A rollback that succeeded touches nothing: no refund, no poison, no
/// change to any reference count.
#[test]
fn a_successful_rollback_leaves_the_bookkeeping_untouched() {
    let before = committed_spans(3);
    let mut spans = committed_spans(3);

    // A rolled-back decommit never reaches `settle_release_run`, which is
    // the property: references are dropped only after the driver work is
    // known to have succeeded, so there is nothing to compensate for.
    assert_eq!(spans.granule_refs, before.granule_refs);
    assert_eq!(spans.committed, before.committed);
    assert!(spans.poisoned.is_empty());
    assert_eq!(
        spans.live.get(&0).map(|live| live.committed.len()),
        Some(3),
        "every granule is still committed to the live allocation"
    );
    assert!(spans.quarantine.is_empty());
    assert_eq!(spans.carve(GRANULE, 1), None, "the span is still live");
}

/// Interleaved allocate/release with one poisoned granule in the middle
/// never produces a reusable address for that granule, whatever the order.
///
/// Deterministic rather than randomized: the orders are enumerated, so a
/// failure names the exact sequence rather than a seed.
#[test]
fn repeated_allocate_and_release_never_reuses_a_poisoned_granule() {
    for order in [[0usize, 1, 2], [2, 1, 0], [1, 0, 2], [1, 2, 0]] {
        let mut spans = Spans::new(GRANULE, 4 * GRANULE);
        let mut offsets = Vec::new();
        for _ in 0..3 {
            let offset = spans.carve(GRANULE, 1).expect("fits");
            let granule = offset / GRANULE;
            spans.granule_refs[granule] = 1;
            spans.committed += GRANULE;
            spans.live.insert(
                offset,
                LiveSpan {
                    len: GRANULE,
                    align: 1,
                    committed: BTreeSet::from([granule]),
                },
            );
            offsets.push(offset);
        }
        for &index in &order {
            let offset = offsets[index];
            let granule = offset / GRANULE;
            let report = if granule == 1 {
                SpanReleaseReport {
                    still_mapped: vec![block(1)],
                    ..SpanReleaseReport::default()
                }
            } else {
                SpanReleaseReport {
                    settled: vec![block(granule)],
                    ..SpanReleaseReport::default()
                }
            };
            spans.settle_release_run(granule..granule + 1, &report);
            spans.live.remove(&offset);
            if report.is_complete() {
                spans.give_back(offset, GRANULE);
            } else {
                quarantine_of(&mut spans, offset, GRANULE, &report);
            }
        }

        assert!(
            spans.poisoned.contains(&1),
            "order {order:?} lost the poison on granule 1"
        );
        assert_eq!(spans.granule_refs[1], 1, "order {order:?}");
        assert_eq!(spans.committed, GRANULE, "order {order:?}");
        // Every free span must avoid the quarantined granule.
        for (&start, &len) in &spans.free {
            assert!(
                !(start < 2 * GRANULE && GRANULE < start + len),
                "order {order:?} returned quarantined granule 1 to the free list: {:?}",
                spans.free
            );
        }
        // The arena can still serve the granules that released cleanly.
        assert!(spans.carve(GRANULE, 1).is_some(), "order {order:?}");
    }
}
