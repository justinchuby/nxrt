use super::*;

/// Exactly one worker per node retires each op last, so the per-worker
/// counts sum to the dispatch count.
///
/// An identity, not a measurement -- it holds whatever the runner is doing.
/// It is what makes an *uneven* distribution interpretable: the total is
/// fixed, so a worker holding more than its `1/w` share holds it at another
/// worker's expense.
#[test]
fn last_arrivals_sum_to_the_dispatch_count() {
    let workers = 4usize;
    let pool = single_group_pool(workers);
    let ops = 24u64;
    for _ in 0..ops {
        pool.dispatch_index_tasks(workers, &|_| {});
    }

    let profiles = pool.worker_profiles();
    let total: u64 = profiles.iter().map(|p| p.last_arrivals).sum();
    assert_eq!(
        total,
        ops * pool.node_count() as u64,
        "each of {ops} dispatches has exactly one last arriver per node, \
             but the per-worker counts sum to {total}: {:?}",
        profiles.iter().map(|p| p.last_arrivals).collect::<Vec<_>>()
    );
    pool.shutdown();
}

/// A shard that is slow on one worker is attributed to *that* worker.
///
/// This is the whole point of the per-worker split: the aggregate counters
/// cannot tell "worker 1 is late every op" from "all four workers are
/// slightly slower", and those have different causes and different owners.
/// Verified by mutation -- attributing to the wrong index, or to whichever
/// worker happens to call in, fails this and passes
/// `last_arrivals_sum_to_the_dispatch_count`.
///
/// The sleep is 2 ms against shards that do nothing, and that margin is
/// fixed -- so this deliberately does **not** assert a clean sweep. Last
/// arrival is completion order, and an empty-shard worker preempted for
/// longer than the sleep between its wake and its acknowledgement
/// legitimately retires last. `cargo test` saturates every core with its
/// own parallel tests, so on a small runner that is a real scheduling
/// outcome rather than a defect, and demanding all 8 would fail a *correct*
/// implementation -- the one thing a test must never do.
///
/// A supermajority plus "is the busiest" still kills every mutation this
/// test exists for: misattribution to a fixed index leaves the slow worker
/// at zero, and attributing to whoever acknowledges leaves it at its even
/// `1/w` share.
#[test]
fn the_slow_shard_is_attributed_to_the_worker_that_ran_it() {
    let workers = 4usize;
    let slow = 2usize;
    let pool = single_group_pool(workers);
    let ops = 8u64;
    for _ in 0..ops {
        pool.dispatch_index_tasks(workers, &|task| {
            if task == slow {
                std::thread::sleep(Duration::from_millis(2));
            }
        });
    }

    let profiles = pool.worker_profiles();
    let counts: Vec<u64> = profiles.iter().map(|p| p.last_arrivals).collect();
    let busiest = profiles
        .iter()
        .enumerate()
        .max_by_key(|(_, p)| p.last_arrivals)
        .map_or(usize::MAX, |(index, _)| index);
    assert_eq!(
        busiest, slow,
        "the deliberately slow worker must own the most last arrivals, got {counts:?}"
    );
    assert!(
        profiles[slow].last_arrivals * 4 >= ops * 3,
        "the deliberately slow worker must own a supermajority of last \
             arrivals, not merely the plurality, got {counts:?}"
    );
    pool.shutdown();
}

/// A re-entrant dispatch degrades to inline rather than racing the barrier,
/// and the counter says so.    ///
/// The pool has one job slot, so a shard closure that dispatches again --
/// the nested fan-out shape, and the same shape two concurrent sessions
/// produce -- must run every shard on the calling thread. That guarantee was
/// previously only a comment; this makes it observable, which is what a
/// concurrency harness needs to tell "the pool served both" from "one
/// session ran serially".
#[test]
fn a_re_entrant_dispatch_is_counted_inline_rather_than_racing_the_barrier() {
    let workers = 2usize;
    let pool = single_group_pool(workers);
    let inner_runs = AtomicUsize::new(0);
    let outer = |_task: usize| {
        pool.dispatch_index_tasks(workers, &|_| {
            inner_runs.fetch_add(1, Ordering::Relaxed);
        });
    };
    pool.dispatch_index_tasks(workers, &outer);

    let counters = pool.counters();
    assert_eq!(
        counters.dispatches, 1,
        "only the outer dispatch may claim the slot"
    );
    assert_eq!(
        counters.inline_dispatches, workers as u64,
        "each worker's re-entrant dispatch must be declined back to it"
    );
    assert_eq!(
        inner_runs.load(Ordering::Relaxed),
        workers * workers,
        "an inline dispatch still runs every shard, on the caller"
    );
    pool.shutdown();
}

/// A dispatch that runs every shard inline gives the reserved CPU back.
///
/// This is the multi-session defect in the pin knob, and it is a
/// *measured* one rather than a theoretical one: with the knob on, two
/// concurrent sessions both pin their dispatcher to the same reserved CPU,
/// and the one that loses the claim then computes the entire op there.
/// Measured on a 32-CPU host at width 16, paired and order-alternated:
/// 0.551x of the unpinned arm at 2 sessions (0/10 wins) and 0.321x at 4,
/// i.e. the loss tracks 1/sessions. A thread census read both session
/// threads on `cpu=30` in every sample with the knob on and on distinct
/// CPUs with it off.
///
/// The post-shutdown path is used to reach `dispatch_inline`
/// deterministically *on this thread*: the contended path reaches it too,
/// but only from whichever thread loses a race, which is not a thing a test
/// can assert on. Both paths run the same shards on the caller, and both
/// are the case this releases for.
#[test]
fn an_inline_dispatch_releases_the_reserved_cpu_it_was_pinned_to() {
    if !crate::decode_affinity::AFFINITY_MASKING_SUPPORTED {
        return;
    }
    let crate::decode_affinity::ObservedAffinity::Cpus(before) =
        crate::decode_affinity::observe_current_thread_cpus()
    else {
        return;
    };
    if before.len() < 2 {
        // With one allowed CPU a pin cannot narrow anything, so the restore
        // has nothing to prove and the test would pass vacuously.
        return;
    }
    let target = before[0];
    let pool = single_group_pool(2);
    pool.shutdown();

    acquire_dispatcher_pin(target);
    let pinned = crate::decode_affinity::observe_current_thread_cpus();
    assert_eq!(
        pinned,
        crate::decode_affinity::ObservedAffinity::Cpus(vec![target]),
        "the test's own precondition failed: the dispatcher pin did not narrow this \
             thread to the reserved cpu, so the release has nothing to undo"
    );

    pool.dispatch_index_tasks(2, &|_| {});

    let after = crate::decode_affinity::observe_current_thread_cpus();
    assert_eq!(
        after,
        crate::decode_affinity::ObservedAffinity::Cpus(before),
        "a dispatch that computes every shard on this thread must hand the reserved cpu \
             back first; left pinned, two sessions serialize onto one cpu"
    );
    assert!(
        !DISPATCHER_PIN_HELD.with(std::cell::Cell::get),
        "the release must clear the held flag, or every later inline dispatch retries \
             the restore syscall"
    );
}

/// Taking the pin twice must not overwrite the mask it is holding for us.
///
/// `DISPATCHER_TICK` is a `u32` incremented with `wrapping_add`, so the
/// "first dispatch" branch that takes the pin comes back around every 2^32
/// dispatches -- roughly 8 hours of continuous decode at this pool's rate,
/// i.e. an ordinary server uptime. A second acquire that re-read the mask
/// while pinned would remember the *reserved CPU* as the mask to restore,
/// and every later release would then be a no-op that left the thread on
/// one CPU for life: the exact failure this whole change exists to remove,
/// reintroduced by a counter wrap.
#[test]
fn taking_the_pin_a_second_time_keeps_the_mask_it_first_saved() {
    if !crate::decode_affinity::AFFINITY_MASKING_SUPPORTED {
        return;
    }
    let crate::decode_affinity::ObservedAffinity::Cpus(before) =
        crate::decode_affinity::observe_current_thread_cpus()
    else {
        return;
    };
    if before.len() < 2 {
        return;
    }
    let target = before[0];

    acquire_dispatcher_pin(target);
    assert_eq!(
        crate::decode_affinity::observe_current_thread_cpus(),
        crate::decode_affinity::ObservedAffinity::Cpus(vec![target]),
        "precondition: the first acquire must narrow this thread to the reserved cpu"
    );
    // The wrap: same thread, same reserved cpu, still pinned.
    acquire_dispatcher_pin(target);
    release_dispatcher_pin();

    assert_eq!(
        crate::decode_affinity::observe_current_thread_cpus(),
        crate::decode_affinity::ObservedAffinity::Cpus(before),
        "a second acquire must not overwrite the saved mask with the reserved cpu; the \
             release then restores nothing and the thread is confined for life"
    );
}

#[test]
fn an_unproved_two_core_topology_falls_back_to_dispatcher_only() {
    let shards = [NodeShard {
        index: 0,
        cpus: vec![0, 1, 2, 3],
        workers: 1,
    }];
    assert_eq!(
        shared_two_core_default_strategy_with_topology(&shards, &[0, 1, 2, 3], None,),
        SharedTwoCoreDefaultStrategy::DispatcherOnly,
        "unknown topology must not silently recreate one resident worker plus an \
             unpinned dispatcher"
    );

    let partial =
        crate::core_topology::CoreTopology::from_sibling_groups([vec![0], vec![1], vec![2, 3]]);
    assert_eq!(
        shared_two_core_default_strategy_with_topology(&shards, &[0, 1, 2, 3], Some(&partial),),
        SharedTwoCoreDefaultStrategy::DispatcherOnly,
        "a partial Some topology, as Linux produces for unreadable sibling files, \
             must not leave a resident worker and unpinned dispatcher active"
    );

    let mismatched =
        crate::core_topology::CoreTopology::from_sibling_groups([vec![0, 1, 2], vec![3]]);
    assert_eq!(
        shared_two_core_default_strategy_with_topology(&shards, &[0, 1, 2, 3], Some(&mismatched),),
        SharedTwoCoreDefaultStrategy::DispatcherOnly,
        "a non-[2,2] topology must not make the outer automatic candidate \
             silently opt out of its shared-host fallback"
    );

    let non_siblings =
        crate::core_topology::CoreTopology::from_sibling_groups([vec![0, 2], vec![1, 3]]);
    assert_eq!(
        shared_two_core_default_strategy_with_topology(&shards, &[0, 1, 2, 3], Some(&non_siblings),),
        SharedTwoCoreDefaultStrategy::DispatcherOnly,
        "the candidate worker and dispatcher CPUs must be proven SMT siblings"
    );

    let topology =
        crate::core_topology::CoreTopology::from_sibling_groups([vec![0, 1], vec![2, 3]]);
    assert_eq!(
        shared_two_core_default_strategy_with_topology(&shards, &[0, 1, 2, 3], Some(&topology),),
        SharedTwoCoreDefaultStrategy::PinDispatcher,
        "an exact proved 2c/4t layout should retain its worker and pin the dispatcher \
             to the worker's sibling"
    );
}

#[test]
fn a_failed_mandatory_worker_pin_falls_back_to_dispatcher_only() {
    FAIL_PIN_SYSCALL.with(|slot| slot.set(true));
    let pool = SpmdDecodePools::build_with_schedule_and_dispatcher_pin(
        &[NodeShard {
            index: 0,
            cpus: vec![0, 1, 2, 3],
            workers: 1,
        }],
        DecodeSchedule::Fixed,
        true,
        true,
    );
    FAIL_PIN_SYSCALL.with(|slot| slot.set(false));

    assert_eq!(
        pool.total_workers(),
        1,
        "the dispatcher must retain one compute lane after the resident worker is \
             withdrawn"
    );
    assert!(
        pool.worker_placements().is_empty(),
        "a failed mandatory pin must not leave an unpinned resident worker alive"
    );
    assert!(
        !pool.dispatcher_pin_required,
        "dispatcher-only fallback needs no affinity mutation to preserve headroom"
    );
    pool.shutdown();
}

#[test]
fn a_nested_dispatcher_scope_releases_only_the_outer_pin() {
    if !crate::decode_affinity::AFFINITY_MASKING_SUPPORTED {
        return;
    }
    let crate::decode_affinity::ObservedAffinity::Cpus(before) =
        crate::decode_affinity::observe_current_thread_cpus()
    else {
        return;
    };
    if before.len() < 2 {
        return;
    }
    let target = before[0];
    let pool = SpmdDecodePools::build_with_schedule_and_dispatcher_pin(
        &[NodeShard {
            index: 0,
            cpus: vec![target],
            workers: 0,
        }],
        DecodeSchedule::Fixed,
        true,
        true,
    );

    let outer = pool.enter_dispatcher_scope();
    assert_eq!(
        crate::decode_affinity::observe_current_thread_cpus(),
        crate::decode_affinity::ObservedAffinity::Cpus(vec![target])
    );
    {
        let inner = pool.enter_dispatcher_scope();
        drop(inner);
        assert_eq!(
            crate::decode_affinity::observe_current_thread_cpus(),
            crate::decode_affinity::ObservedAffinity::Cpus(vec![target]),
            "dropping a nested scope must not restore the outer scope's saved mask"
        );
        assert!(
            DISPATCHER_PIN_HELD.with(std::cell::Cell::get),
            "the outer scope must still own the dispatcher pin"
        );
    }
    drop(outer);
    assert_eq!(
        crate::decode_affinity::observe_current_thread_cpus(),
        crate::decode_affinity::ObservedAffinity::Cpus(before),
        "only the outer owning guard may restore the inherited affinity mask"
    );
    assert!(!DISPATCHER_PIN_HELD.with(std::cell::Cell::get));
    pool.shutdown();
}

/// Releasing a pin nobody took is a no-op, not a widening.
///
/// The release runs on every inline dispatch, including in the overwhelming
/// majority of processes where the knob is off and no pin was ever taken.
/// If it restored a *remembered* mask unconditionally it would hand a
/// cpuset-confined thread CPUs it was never allowed to use, and it would do
/// so on the hot path.
#[test]
fn releasing_a_pin_that_was_never_taken_leaves_the_mask_alone() {
    if !crate::decode_affinity::AFFINITY_MASKING_SUPPORTED {
        return;
    }
    let before = crate::decode_affinity::observe_current_thread_cpus();
    assert!(
        !DISPATCHER_PIN_HELD.with(std::cell::Cell::get),
        "this thread must not already hold the pin for the control to mean anything"
    );
    release_dispatcher_pin();
    assert_eq!(
        crate::decode_affinity::observe_current_thread_cpus(),
        before,
        "releasing an unheld pin must not touch this thread's affinity"
    );
}

/// An idle gap far longer than the blocktime window must park the workers.
///
/// Timing-dependent by nature -- parking *is* a timing behaviour -- but the
/// margin is deliberate: the gap is an order of magnitude past the window,
/// so for this to fail a runnable worker would have to be starved of a core
/// for the whole gap, on a box where the rest of the test binary is
/// evidently getting scheduled. The complementary direction (back-to-back
/// dispatches never park) is *not* asserted, because that one really can
/// fail on a loaded runner: a descheduled worker's window expires while it
/// is off-CPU.
#[test]
fn an_idle_gap_far_longer_than_the_blocktime_parks_the_workers() {
    let workers = 2usize;
    let pool = single_group_pool(workers);
    // Prime, so the count below covers only gapped dispatches.
    pool.dispatch_index_tasks(workers, &|_| {});
    let before = pool.counters();

    let gap = decode_blocktime() * 20 + Duration::from_millis(5);
    let rounds = 4u64;
    for _ in 0..rounds {
        thread::sleep(gap);
        pool.dispatch_index_tasks(workers, &|_| {});
    }

    let after = pool.counters();
    let parks = after.parks - before.parks;
    assert!(
        parks >= rounds,
        "{rounds} gaps of {gap:?} against a {:?} blocktime window produced \
             only {parks} park-wakes across {workers} workers: the window is \
             not closing, so the pool holds cores through idle time",
        decode_blocktime(),
    );

    // Now go idle once more *without* a following dispatch, and re-check the
    // identity. This is the assertion that pins park-at-wake-time: counting
    // a park when the worker goes to sleep passes every check above (each
    // gap's park pairs 1:1 with the op that follows it) and breaks only
    // here, where the pool parks with nothing left to wake it. That is
    // exactly the state a real process sits in between requests, and the
    // state any snapshot of a served process is taken in.
    thread::sleep(gap);
    let idle = pool.counters();
    assert_eq!(
        idle.spin_hits + idle.parks,
        idle.dispatches * workers as u64,
        "a pool parked with no pending op must not have counted the sleep \
             as an observation: {} spin hits + {} parks against {} dispatches",
        idle.spin_hits,
        idle.parks,
        idle.dispatches,
    );
    pool.shutdown();
}

/// A futex wake that carries no new op must be counted as spurious and must
/// not cost the pool the next op.
///
/// The re-check under the futex guard is the pool's no-lost-wakeup argument,
/// and it was previously untested because a spurious wake cannot be waited
/// for -- so this manufactures one by waking the sense line without
/// advancing it, which is precisely the shape a `wake_all` aimed at a
/// sibling that had not re-armed produces.
#[test]
fn a_wake_that_carries_no_new_op_is_counted_spurious_and_loses_nothing() {
    let workers = 2usize;
    let pool = single_group_pool(workers);
    pool.dispatch_index_tasks(workers, &|_| {});

    // Let both workers exhaust the window and park.
    let settle = decode_blocktime() * 20 + Duration::from_millis(5);
    thread::sleep(settle);
    let shared = pool
        .shared
        .as_ref()
        .expect("the fixed schedule keeps state");
    atomic_wait::wake_all(&shared.node_sense[0].0.wake);
    thread::sleep(settle);

    let woken = pool.counters();
    assert!(
        woken.spurious_wakes >= 1,
        "waking the sense line without advancing it must be observed as a \
             spurious wake (expected up to {workers}, got {})",
        woken.spurious_wakes,
    );
    assert_eq!(
        woken.spin_hits + woken.parks,
        woken.dispatches * workers as u64,
        "a spurious wake is not an op-observation and must not be counted \
             as one"
    );

    // The property the re-check exists for: the next op still lands.
    let ran = AtomicUsize::new(0);
    pool.dispatch_index_tasks(workers, &|_| {
        ran.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(
        ran.load(Ordering::Relaxed),
        workers,
        "every shard must still run after a spurious wake"
    );
    pool.shutdown();
}

/// Dispatching *at* the blocktime boundary must keep the accounting exact.
///
/// The regression guard for the hole this instrumentation was born with:
/// when a publish lands between a worker's window expiring and the worker
/// actually sleeping, the observation belongs to neither phase's obvious
/// branch and was dropped. It survived the back-to-back and long-gap tests
/// (both sit far from the boundary) and only showed up when the whole test
/// binary ran in parallel and widened the race. A gap equal to the window is
/// the shape that hits it deliberately -- and it is also where a park/wake
/// tuning sweep spends most of its time, so the counters have to be exact
/// there or the sweep is measuring its own instrument.
#[test]
fn dispatches_at_the_blocktime_boundary_keep_the_accounting_exact() {
    let workers = 2usize;
    let pool = single_group_pool(workers);
    let gap = decode_blocktime();
    let ops = 40u64;
    for _ in 0..ops {
        thread::sleep(gap);
        pool.dispatch_index_tasks(workers, &|_| {});
    }
    let counters = pool.counters();
    assert_eq!(counters.dispatches, ops);
    assert_eq!(
        counters.spin_hits + counters.parks,
        ops * workers as u64,
        "{ops} dispatches at exactly the {gap:?} window lost observations: \
             {} spin hits + {} parks",
        counters.spin_hits,
        counters.parks,
    );
    pool.shutdown();
}

#[test]
fn the_dispatcher_only_claims_a_shard_when_headroom_was_reserved() {
    let group = |workers| {
        vec![NodeShard {
            index: 0,
            cpus: vec![],
            workers,
        }]
    };

    // Fully subscribed: `reserve_single_group_headroom` gave up a worker to
    // keep the dispatcher's CPU free, so the dispatcher computes that lane.
    // Four allowed CPUs over four physical cores (no SMT), so the core
    // budget and the logical budget agree and both reserve one.
    assert_eq!(reserve_single_group_headroom(4, 4, 4), 3);
    assert!(dispatcher_owns_a_shard(&group(3), 4));

    // Headroom already existed: no CPU was reserved, so claiming a shard
    // would make the pool one lane wider than the budget allows. Four
    // workers on a 32-logical/16-core host is far inside both budgets.
    assert_eq!(reserve_single_group_headroom(4, 32, 16), 4);
    assert!(!dispatcher_owns_a_shard(&group(4), 4));

    // A NUMA split keeps the previous behavior: the dispatcher's node is not
    // known at build time, so its shard could land cross-socket.
    let split = vec![
        NodeShard {
            index: 0,
            cpus: vec![],
            workers: 3,
        },
        NodeShard {
            index: 1,
            cpus: vec![],
            workers: 3,
        },
    ];
    assert!(!dispatcher_owns_a_shard(&split, 8));

    let pool = single_group_pool(4);
    assert_eq!(pool.total_workers(), 4);
    assert!(pool.dispatcher_shard.is_none());
    pool.shutdown();
}

/// End-to-end guard for #1746, across the process boundary the defect lived
/// in.
///
/// The off-by-one was not in either half. `bound_process_to_decode_budget`
/// correctly confines the process to `N` CPUs, and
/// `reserve_single_group_headroom` correctly keeps one allowed CPU free for
/// the dispatcher. It only appears when they *compose*: the confinement
/// makes the group fully subscribed, so the reservation always fires and the
/// budget silently buys `N-1` lanes.
///
/// A subprocess per budget is required, not stylistic. Both halves latch --
/// `PROCESS_BUDGET_BOUND` is a `OnceLock` and the pool is a `OnceLock` --
/// and the child mutates process-wide CPU affinity, which would poison the
/// test runner. Unit tests on either half in isolation cannot see this;
/// that is precisely how it shipped.
#[test]
fn an_explicit_budget_buys_its_full_width_end_to_end() {
    if std::env::var_os(BUDGET_LANE_CHILD_ENV).is_some() {
        return; // The child arm runs as its own test below.
    }
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    // A budget of 1 confines the process to one CPU, which `build_from_env`
    // deliberately declines (no core left for the dispatcher), so the
    // smallest budget that builds a pool is 2. That case is not skipped, it
    // is covered by `a_budget_of_one_reports_one_lane_on_whichever_path_serves_it`
    // below, because its contract is a change of *path* rather than of width.
    //
    // 16 is covered because it is the default physical-core budget on the
    // 16-physical / 32-logical reference host and the widest budget there
    // that is not SMT-oversubscribed, so it is the width most published rows
    // use. `matmul_nbits`'s `every_benchmarked_decode_width_realizes_the_worker_count_it_requests`
    // already sweeps 1/2/4/8/16 against the *ambient* cpuset; what is added
    // here is that width under this crate's own confinement, where
    // `bound_process_to_decode_budget` makes the group fully subscribed and
    // the `allowed == budget` arm below is the assertion that fires. Widths
    // are cheap here -- one child each -- and expensive to be wrong about.
    let budgets: Vec<usize> = [2usize, 4, 8, 16]
        .into_iter()
        .filter(|&n| n <= available)
        .collect();
    if budgets.is_empty() {
        eprintln!("skipped: needs >= 2 CPUs, host reports {available}");
        return;
    }

    for budget in budgets {
        let lane = run_budget_lane_child(budget, None).expect("the unconfined arm never skips");
        let (allowed, nodes, threads, lanes) = (lane.allowed, lane.nodes, lane.threads, lane.lanes);
        let (requested, realized, path) = (lane.requested, lane.realized, lane.path.as_str());
        if nodes != 1 {
            // A budget that straddles NUMA nodes takes the split path, which
            // keeps the previous per-node reservation. Not this test's case.
            eprintln!("budget {budget}: skipped, {nodes}-node split layout");
            continue;
        }
        // The introspection must agree with the pool it describes, on the
        // real production path. A `t=N` row is only a width-N measurement if
        // this holds, which is the whole reason the read exists.
        assert_eq!(
            (requested, realized, path),
            (Some(budget), Some(budget), "spmd-pool"),
            "budget {budget}: decode_width must report the realized width and \
                 path, got requested={requested:?} realized={realized:?} path={path}"
        );
        assert_eq!(
            lanes, budget,
            "NXRT_CPU_DECODE_THREADS={budget} must buy {budget} compute lanes, \
                 got {lanes} ({threads} pinned threads on {allowed} allowed CPUs)"
        );
        assert!(
            threads >= 1 && threads <= budget,
            "budget {budget}: {threads} pinned threads is outside the budget"
        );
        if allowed == budget {
            // The confinement landed, so the reservation must have fired and
            // the dispatcher must be covering the lane it freed.
            assert_eq!(
                threads,
                budget - 1,
                "budget {budget}: a fully-subscribed group must leave one CPU \
                     free for the dispatcher"
            );
        }
    }
}
