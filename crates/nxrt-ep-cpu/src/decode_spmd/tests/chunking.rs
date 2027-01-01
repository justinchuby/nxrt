use super::*;

/// Every mode must produce a genuine permutation of `0..count`.
///
/// This is the property the whole instrument rests on: coverage of the
/// output rows stays exact only because nothing is dropped or duplicated
/// here. A shuffle with an off-by-one would silently compute some rows twice
/// and others never.
#[test]
fn chunk_permutation_is_always_a_permutation() {
    let modes = [
        ChunkPermutation::Identity,
        ChunkPermutation::Rotate(1),
        ChunkPermutation::Rotate(7),
        ChunkPermutation::Rotate(64),
        ChunkPermutation::Seed(0),
        ChunkPermutation::Seed(1),
        ChunkPermutation::Seed(9_999),
    ];
    for mode in modes {
        for count in 0..=33 {
            let order = mode.indices(count);
            assert_eq!(order.len(), count, "{mode:?} count={count}: wrong length");
            let mut sorted = order.clone();
            sorted.sort_unstable();
            let expected: Vec<usize> = (0..count).collect();
            assert_eq!(
                sorted, expected,
                "{mode:?} count={count}: not a permutation ({order:?})"
            );
            if count <= 1 {
                assert_eq!(order, expected, "{mode:?} must be identity for count<=1");
            }
        }
    }
    // Determinism: the same seed must give the same permutation, or a
    // reported `seed:<n>` is not reproducible evidence.
    assert_eq!(
        ChunkPermutation::Seed(42).indices(16),
        ChunkPermutation::Seed(42).indices(16)
    );
    assert_ne!(
        ChunkPermutation::Seed(42).indices(16),
        ChunkPermutation::Seed(43).indices(16),
        "different seeds must give different permutations at this width"
    );
}

/// Permuting relabels the table without changing the segment *set*, and
/// never moves a row range across a node boundary.
#[test]
fn chunk_permutation_preserves_the_segment_set_and_stays_node_local() {
    let mut pool = two_group_pool();
    let canonical: Vec<_> = [0usize, 1, 37, 100, 101, 4096]
        .iter()
        .map(|&n| pool.worker_row_segments_canonical(n))
        .collect();

    for mode in [
        ChunkPermutation::Rotate(1),
        ChunkPermutation::Rotate(3),
        ChunkPermutation::Seed(7),
    ] {
        pool.chunk_permutation = mode;
        for (index, &n) in [0usize, 1, 37, 100, 101, 4096].iter().enumerate() {
            let base = &canonical[index];
            let permuted = pool.worker_row_segments(n);
            assert_eq!(permuted.len(), base.len(), "{mode:?} n={n}: length changed");

            // Same multiset of segments: only the assignment moved.
            let mut want = base.clone();
            let mut got = permuted.clone();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "{mode:?} n={n}: the segment set changed");

            // Coverage of 0..n is still exact.
            let mut covered = vec![0u8; n];
            for &(start, len) in &permuted {
                for slot in covered.iter_mut().skip(start).take(len) {
                    *slot += 1;
                }
            }
            assert!(
                covered.iter().all(|&hits| hits == 1),
                "{mode:?} n={n}: rows not covered exactly once"
            );

            // Node-local: each node group's lanes hold exactly that node's
            // canonical segments, so `place_rows` first-touches on the same
            // node it would have without the knob.
            let mut lane = 0;
            for &count in &pool.node_worker_counts {
                let end = lane + count;
                let mut want_group = base[lane..end].to_vec();
                let mut got_group = permuted[lane..end].to_vec();
                want_group.sort_unstable();
                got_group.sort_unstable();
                assert_eq!(
                    got_group, want_group,
                    "{mode:?} n={n}: a segment crossed a node boundary"
                );
                lane = end;
            }
        }
    }
    pool.shutdown();
}

/// Alignment must be computed on the canonical order, so that turning the
/// knob on cannot change *which* boundaries exist -- only who gets them.
#[test]
fn chunk_permutation_does_not_move_aligned_boundaries() {
    let mut pool = two_group_pool();
    let align = 16;
    let baseline: Vec<_> = [64usize, 100, 4096, 4099]
        .iter()
        .map(|&n| pool.worker_row_segments_aligned(n, align))
        .collect();
    for mode in [ChunkPermutation::Rotate(3), ChunkPermutation::Seed(11)] {
        pool.chunk_permutation = mode;
        for (index, &n) in [64usize, 100, 4096, 4099].iter().enumerate() {
            let mut want = baseline[index].clone();
            let mut got = pool.worker_row_segments_aligned(n, align);
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(
                got, want,
                "{mode:?} n={n}: permuting changed the aligned segment set"
            );
        }
    }
    pool.shutdown();
}

#[test]
fn worker_row_segments_aligned_is_identity_for_align_one() {
    let pool = two_group_pool();
    for &n in &[0usize, 1, 37, 100, 101] {
        assert_eq!(
            pool.worker_row_segments_aligned(n, 1),
            pool.worker_row_segments(n),
            "align=1 must reproduce the unaligned split (n={n})"
        );
    }
}

#[test]
fn work_stealing_segments_preserve_coarse_default_tiles() {
    let pool = single_group_pool_with_schedule(4, DecodeSchedule::Steal);
    let segments = pool.output_column_segments(2048, 16);
    assert!(
        segments.len() >= pool.total_workers(),
        "work-stealing mode must expose at least one stealable tile per worker"
    );
    let mut expected_start = 0;
    for (start, len) in segments {
        assert_eq!(start, expected_start);
        assert_eq!(start % 16, 0);
        assert!(len >= MIN_STEAL_OUTPUTS_PER_TASK || start + len == 2048);
        expected_start += len;
    }
    assert_eq!(expected_start, 2048);
}

#[test]
fn dispatch_output_rows_fans_out_under_a_narrow_ambient_rayon_pool() {
    // The regression guard for the call site itself: `dispatch_output_rows`
    // must decide serial-vs-parallel from *its own* `total_workers`, not
    // from whatever Rayon pool happens to be installed on the calling
    // thread. Sizing it from the ambient width means a narrow ambient pool
    // (`RAYON_NUM_THREADS=1`, or any caller inside a one-thread install)
    // silently collapses the whole dispatch onto the dispatcher thread
    // while every SPMD worker sits spinning -- measured at 14.2x on the
    // qwen int4 decode loop.
    //
    // Reverting the call site to the ambient-width rule turns this test
    // red; the `output_chunk_len_for` unit tests alone would not notice.
    let pool = single_group_pool(4);
    assert!(
        pool.total_workers > 1,
        "the test pool must be wide enough to fan out"
    );
    let n = 4096usize;
    let k = 1024usize;

    let threads: std::sync::Mutex<std::collections::HashSet<thread::ThreadId>> =
        std::sync::Mutex::new(std::collections::HashSet::new());
    let compute = |output_start: usize, outputs: &mut [f32]| {
        threads
            .lock()
            .expect("thread-id set")
            .insert(thread::current().id());
        for (offset, out) in outputs.iter_mut().enumerate() {
            *out = (output_start + offset) as f32;
        }
    };

    // The ambient pool must be genuinely one thread wide *on the thread that
    // calls the dispatch*, which is what `install` guarantees.
    let narrow = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("one-thread ambient pool");
    let mut sharded = vec![0.0f32; n];
    narrow.install(|| pool.dispatch_output_rows(&mut sharded, k, &compute));

    // A serial short-circuit runs `compute` exactly once, on one thread; a
    // fan-out runs it once per worker. Counting distinct threads therefore
    // separates the two regardless of which thread drove the dispatch.
    let observed = threads.lock().expect("thread-id set").len();
    assert!(
        observed > 1,
        "a {}-worker SPMD pool must still fan out when the ambient Rayon \
             pool is one thread wide, but `compute` ran on {observed} thread(s)",
        pool.total_workers
    );
    for (index, value) in sharded.iter().enumerate() {
        assert_eq!(*value, index as f32, "row {index} was not written once");
    }
}

/// The regression guard for #1746. `bound_process_to_decode_budget` confines
/// the process to exactly `N` CPUs, so `reserve_single_group_headroom(N, N)`
/// always fires and leaves `N-1` pinned workers. Without a dispatcher-owned
/// shard the user's budget buys `N-1` compute lanes -- and at `N=2` that is
/// one lane, which trips the `total_workers <= 1` serial short-circuit and
/// makes `NXRT_CPU_DECODE_THREADS=2` indistinguishable from `=1`.
///
/// Deleting the dispatcher shard turns this red at every width.
#[test]
fn a_dispatcher_owned_shard_restores_the_requested_width() {
    for threads in 1..=4usize {
        let pool = dispatcher_shard_pool(threads);
        assert_eq!(
            pool.total_workers(),
            threads + 1,
            "{threads} pinned workers plus the dispatcher must be {} lanes",
            threads + 1
        );
        assert_eq!(
            pool.node_thread_counts.iter().sum::<usize>(),
            threads,
            "only {threads} threads may be spawned; the extra lane is the dispatcher"
        );
        pool.shutdown();
    }
}

/// The `N=2` case specifically: one pinned worker plus the dispatcher must
/// actually execute on two threads, not take the serial short-circuit.
#[test]
fn a_two_lane_budget_fans_out_across_the_dispatcher_and_one_worker() {
    let pool = dispatcher_shard_pool(1);
    let n = 4096usize;
    let k = 1024usize;
    assert!(
        output_chunk_len_for(pool.total_workers(), n, k) < n,
        "the shape must be past the serial gate for this to test fan-out"
    );

    let threads: std::sync::Mutex<std::collections::HashSet<thread::ThreadId>> =
        std::sync::Mutex::new(std::collections::HashSet::new());
    let compute = |output_start: usize, outputs: &mut [f32]| {
        threads
            .lock()
            .expect("thread-id set")
            .insert(thread::current().id());
        for (offset, out) in outputs.iter_mut().enumerate() {
            *out = (output_start + offset) as f32;
        }
    };
    let mut sharded = vec![0.0f32; n];
    pool.dispatch_output_rows(&mut sharded, k, &compute);

    let observed = threads.lock().expect("thread-id set").len();
    assert_eq!(
        observed, 2,
        "a one-worker pool with a dispatcher shard must compute on two \
             threads, but `compute` ran on {observed}"
    );
    for (index, value) in sharded.iter().enumerate() {
        assert_eq!(*value, index as f32, "row {index} was not written once");
    }
    pool.shutdown();
}

/// The dispatcher's shard must cover its rows exactly once alongside the
/// worker shards -- an off-by-one in the partition would silently drop or
/// double-write rows rather than fail loudly.
#[test]
fn a_dispatcher_owned_shard_covers_its_rows_exactly_once() {
    for threads in 1..=4usize {
        for n in [1usize, 7, 64, 1000, 4096] {
            let pool = dispatcher_shard_pool(threads);
            let segments = pool.worker_row_segments(n);
            assert_eq!(
                segments.len(),
                threads + 1,
                "one segment per lane including the dispatcher"
            );
            let mut covered = vec![0u32; n];
            for (start, len) in segments {
                for hits in &mut covered[start..start + len] {
                    *hits += 1;
                }
            }
            assert!(
                covered.iter().all(|&hits| hits == 1),
                "threads={threads} n={n}: rows must be covered exactly once"
            );
            pool.shutdown();
        }
    }
}

/// The dispatcher shard is only claimed on the single-group layout, and only
/// when the headroom reservation actually took a worker away. A budget with
/// spare CPUs must be unchanged, or it would over-subscribe the request.
/// `decode_width` must never force the pool to build. Reading it is what a
/// harness does *before* deciding whether the run is trustworthy, so if the
/// read itself resolved the path it would both change process behaviour and
/// destroy the "not resolved yet" signal that keeps an early assertion from
/// passing vacuously.
#[test]
fn reading_the_decode_width_does_not_resolve_the_decode_path() {
    let before = POOLS.get().is_some();
    let width = decode_width();
    assert_eq!(
        POOLS.get().is_some(),
        before,
        "decode_width must not build the pool as a side effect"
    );
    if !before {
        assert_eq!(width.realized, None);
        assert!(
            !width.is_as_requested(),
            "an unresolved width must not report as satisfied, or a harness \
                 that asserts too early passes for the wrong reason"
        );
    }
}

/// The whole point of the read: a request that was silently reduced must not
/// report as satisfied. Covers the reduction Roy's `t=N` rows could not see.
#[test]
fn a_reduced_width_does_not_report_as_requested() {
    let reduced = DecodeWidth {
        requested: Some(16),
        realized: Some(15),
        path: "spmd-pool",
    };
    assert!(
        !reduced.is_as_requested(),
        "16 requested and 15 realized is exactly the case a t=16 row would \
             otherwise label as a width-16 measurement"
    );

    let honored = DecodeWidth {
        requested: Some(16),
        realized: Some(16),
        path: "spmd-pool",
    };
    assert!(honored.is_as_requested());

    // Dropping to the flat path is the other silent reduction: the width
    // may even look larger, but it is not the pool that was asked for.
    let flat = DecodeWidth {
        requested: Some(2),
        realized: Some(32),
        path: "flat",
    };
    assert!(!flat.is_as_requested());
}

/// An unresolved width must stay unsatisfied no matter which half is
/// missing, so a harness cannot pass by asserting before it has decoded.
#[test]
fn a_half_known_width_is_never_satisfied() {
    for (requested, realized) in [(Some(4), None), (None, Some(4)), (None, None)] {
        let width = DecodeWidth {
            requested,
            realized,
            path: "unresolved",
        };
        assert!(
            !width.is_as_requested(),
            "requested={requested:?} realized={realized:?} must not report satisfied"
        );
    }
}

/// Every op-observation is either a spin hit or a park-wake, exactly once
/// per spawned worker per dispatch.
///
/// This is the assertion the counters exist for: it pins the scheduler's
/// accounting without measuring a single duration, so it cannot pass or fail
/// because of what else is running on the runner. A miscounted branch --
/// counting a park at sleep time instead of at wake time, or missing the
/// spin-window return -- breaks the identity immediately, while a timing
/// test would still pass.
#[test]
fn every_op_observation_is_counted_exactly_once_as_a_spin_hit_or_a_park() {
    let workers = 3usize;
    let pool = single_group_pool(workers);
    let ops = 16u64;
    for _ in 0..ops {
        pool.dispatch_index_tasks(workers, &|_| {});
    }
    // Read while no dispatch is in flight: `dispatch` returns only after
    // every worker has acknowledged, so all of this op's increments have
    // landed and none of the next op's can have.
    let counters = pool.counters();
    assert_eq!(
        counters.dispatches, ops,
        "every dispatch reached the barrier"
    );
    assert_eq!(
        counters.inline_dispatches, 0,
        "nothing should degrade inline"
    );
    assert_eq!(
        counters.spin_hits + counters.parks,
        ops * workers as u64,
        "each of {workers} workers must observe each of {ops} ops exactly \
             once, as either a spin hit or a park-wake, but got \
             {} spin hits and {} parks",
        counters.spin_hits,
        counters.parks,
    );
    pool.shutdown();
}

/// Profiling is a per-pool decision, not a per-process one.
///
/// The gate is read at every build rather than latched into a `OnceLock`,
/// so this test is a real A/B: the two arms genuinely take different
/// routes. Latch the gate and the second arm inherits the first's value,
/// the assertion below compares a configuration against itself, and the
/// test passes while measuring nothing -- #1736's exact shape.
#[test]
fn worker_timings_are_collected_only_when_the_pool_asked_for_them() {
    let workers = 2usize;
    let ops = 8u64;

    let off = ForcedWorkerProfile::set(false).build(|| single_group_pool(workers));
    let on = ForcedWorkerProfile::set(true).build(|| single_group_pool(workers));

    for _ in 0..ops {
        off.dispatch_index_tasks(workers, &|_| {});
        on.dispatch_index_tasks(workers, &|_| {});
    }

    for profile in off.worker_profiles() {
        assert_eq!(
            (profile.timed_ops, profile.wake_ns, profile.work_ns),
            (0, 0, 0),
            "worker {} must pay no clock reads with profiling off",
            profile.worker
        );
    }
    let on_profiles = on.worker_profiles();
    assert_eq!(on_profiles.len(), workers, "one row per spawned worker");
    for profile in on_profiles {
        assert_eq!(
            profile.timed_ops, ops,
            "worker {} ran every op and so must have timed every op",
            profile.worker
        );
        // Only a lower bound: a shard doing nothing can legitimately take
        // near-zero ns, so anything stronger would be a runner-speed
        // assertion. Zero, though, means the accumulator never ran.
        assert!(
            profile.work_ns > 0,
            "worker {} timed {} ops but accumulated no shard time",
            profile.worker,
            profile.timed_ops
        );
    }

    off.shutdown();
    on.shutdown();
}
