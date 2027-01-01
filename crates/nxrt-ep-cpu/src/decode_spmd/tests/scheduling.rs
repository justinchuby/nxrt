use super::*;

#[test]
fn scratch_capacity_stays_worker_bounded_with_many_stealable_tiles() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_STEAL_TILES_PER_WORKER.with(|c| c.set(None));
        }
    }
    TEST_STEAL_TILES_PER_WORKER.with(|c| c.set(Some(64)));
    let _reset = Reset;
    let pool = single_group_pool_with_schedule(4, DecodeSchedule::Steal);
    let tiles = pool.work_stealing_segments_aligned(4099, 1);
    assert!(tiles.len() > pool.total_workers() * 4);
    assert_eq!(pool.output_scratch_slots(4099, 256), pool.total_workers());
    scratch_slots_cover_dispatch_and_reject_short_loans_before_callbacks();
}

#[test]
fn scratch_callback_panic_joins_live_worker_borrows() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Active<'a>(&'a AtomicUsize);
    impl Drop for Active<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }
    for schedule in [DecodeSchedule::Fixed, DecodeSchedule::Steal] {
        let pools = single_group_pool_with_schedule(4, schedule);
        let (n, k) = (4099usize, 256usize);
        let slots = pools.output_scratch_slots(n, k);
        let mut scratch = vec![29.; slots * k + 7];
        let mut output = vec![73.; n];
        let active = AtomicUsize::new(0);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pools.dispatch_output_rows_with_scratch(
                &mut output,
                k,
                &mut scratch[..slots * k],
                &|start, _, decoder| {
                    active.fetch_add(1, Ordering::Relaxed);
                    let _active = Active(&active);
                    decoder.fill(start as f32);
                    if start == 0 {
                        panic!("injected decoder panic");
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    assert!(decoder.iter().all(|&v| v == start as f32));
                    Ok(())
                },
            )
        }));
        assert!(outcome.is_err());
        assert_eq!(active.load(Ordering::Acquire), 0);
        assert_eq!(&scratch[slots * k..], &[29.; 7]);
        scratch.fill(5.); // no worker can retain its exclusive slot after unwind
    }
}

#[test]
fn scratch_slots_cover_dispatch_and_reject_short_loans_before_callbacks() {
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    for schedule in [DecodeSchedule::Fixed, DecodeSchedule::Steal] {
        let pools = single_group_pool_with_schedule(4, schedule);
        let (n, k) = (4099usize, 256usize);
        let slots = pools.output_scratch_slots(n, k);
        let mut scratch = vec![29.; slots * k + 7];
        let mut output = vec![73.; n];
        let calls = AtomicUsize::new(0);
        let error = pools
            .dispatch_output_rows_with_scratch(
                &mut output,
                k,
                &mut scratch[..slots * k - 1],
                &|_, _, _| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("reprepare"));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert!(output.iter().all(|&x| x == 73.));
        assert!(scratch.iter().all(|&x| x == 29.));
        let live = Mutex::new(std::collections::HashSet::new());
        let visited = AtomicUsize::new(0);
        let base = scratch.as_ptr() as usize;
        pools
            .dispatch_output_rows_with_scratch(
                &mut output,
                k,
                &mut scratch[..slots * k],
                &|start, out, decoder| {
                    let address = decoder.as_ptr() as usize;
                    assert_eq!((address - base) % (k * 4), 0);
                    assert!((address - base) / (k * 4) < slots);
                    assert!(live.lock().unwrap().insert(address));
                    decoder.fill(start as f32);
                    std::thread::yield_now();
                    for (offset, value) in out.iter_mut().enumerate() {
                        *value = (start + offset) as f32;
                    }
                    visited.fetch_add(out.len(), Ordering::Relaxed);
                    assert!(live.lock().unwrap().remove(&address));
                    if start == 0 {
                        Err(nxrt_ep_api::EpError::KernelFailed(
                            "injected scratch callback failure".into(),
                        ))
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap_err();
        assert_eq!(visited.load(Ordering::Relaxed), n);
        assert!(live.lock().unwrap().is_empty());
        assert!(output.iter().enumerate().all(|(i, &v)| v == i as f32));
        assert_eq!(&scratch[slots * k..], &[29.; 7]);
        pools
            .dispatch_output_rows_with_scratch(
                &mut output,
                k,
                &mut scratch[..slots * k],
                &|_, out, decoder| {
                    decoder.fill(3.);
                    out.fill(5.);
                    Ok(())
                },
            )
            .unwrap();
        assert!(output.iter().all(|&v| v == 5.));
    }
}

/// A host that never enters an SPMD decode scope (the plugin EP) turns the
/// pool off by default, and an explicit environment setting still wins in
/// both directions -- otherwise opting the plugin out would take the pool
/// away from anyone who asked for it by name.
#[test]
fn process_default_decides_only_the_unset_case() {
    assert_eq!(
        resolve_persistence_mode(None, true),
        PersistenceMode::On,
        "unset with the historical default builds the pool"
    );
    assert_eq!(
        resolve_persistence_mode(None, false),
        PersistenceMode::Off,
        "unset with the pool opted out leaves decode on the flat path"
    );
    assert_eq!(
        resolve_persistence_mode(Some("1"), false),
        PersistenceMode::On,
        "an explicit =1 wins over a process opt-out"
    );
    assert_eq!(
        resolve_persistence_mode(Some("auto"), false),
        PersistenceMode::Adaptive,
        "an explicit =auto wins over a process opt-out"
    );
    assert_eq!(
        resolve_persistence_mode(Some("0"), true),
        PersistenceMode::Off,
        "an explicit =0 wins over the historical default"
    );
}

/// The dedicated-host spread policy must hand out one CPU per physical core
/// before it reuses an SMT sibling. Naming the policy is essential: compact
/// deliberately makes the opposite choice for the shared-host default.
#[test]
fn explicit_spread_shard_cpus_prefer_distinct_physical_cores() {
    let synthetic = crate::core_topology::CoreTopology::from_sibling_groups(
        (0..8).map(|c| vec![c * 2, c * 2 + 1]),
    );
    let all: Vec<usize> = (0..16).collect();
    let ordered = crate::decode_affinity::order_pin_targets_for(
        &all,
        Some(&synthetic),
        crate::decode_affinity::CorePlacement::Spread,
    );
    let mut leaders = synthetic.leaders_within(&all);
    leaders.sort_unstable();
    let mut first_eight: Vec<usize> = ordered.iter().take(8).copied().collect();
    first_eight.sort_unstable();
    assert_eq!(
        first_eight, leaders,
        "the first workers must take one CPU per physical core before any \
             worker doubles up on an SMT sibling: {ordered:?}"
    );
}

#[test]
fn dispatcher_only_pool_runs_its_single_lane_inline() {
    let pool = dispatcher_shard_pool(0);
    assert_eq!(pool.total_workers(), 1);
    assert_eq!(pool.spawned_workers(), 0);
    let mut output = vec![0.0; 4];
    pool.dispatch_output_rows(&mut output, 32, &|start, rows| {
        for (offset, row) in rows.iter_mut().enumerate() {
            *row = (start + offset) as f32;
        }
    });
    assert_eq!(output, vec![0.0, 1.0, 2.0, 3.0]);
    pool.shutdown();
}

#[test]
fn dispatcher_pin_env_accepts_only_affirmative_spellings() {
    for on in ["1", "on", "true", "yes", " ON ", "True"] {
        assert!(
            dispatcher_pin_from_raw(Some(on)),
            "{on:?} should enable the dispatcher pin"
        );
    }
    for off in ["0", "off", "false", "no", "", "  ", "maybe"] {
        assert!(
            !dispatcher_pin_from_raw(Some(off)),
            "{off:?} should not enable the dispatcher pin"
        );
    }
    // Unset is off: this knob never opts a host in by accident.
    assert!(!dispatcher_pin_from_raw(None));
}

#[test]
fn dispatcher_cpu_is_the_cpu_the_headroom_reserve_freed() {
    // A node with more CPUs than workers is exactly what the reserve
    // produces, and the first unused CPU is the one it kept clear.
    let shards = vec![NodeShard {
        index: 0,
        cpus: vec![0, 2, 4, 6],
        workers: 3,
    }];
    let pools = SpmdDecodePools::build_with_schedule(&shards, DecodeSchedule::Fixed, true);
    assert_eq!(pools.dispatcher_cpu(), Some(6));
    // The reserved CPU is precisely the one no worker claimed.
    let taken: Vec<Option<usize>> = pools.worker_cpus().to_vec();
    assert!(
        !taken.contains(&Some(6)),
        "reserved cpu must not also be a worker's pin target: {taken:?}"
    );
    pools.shutdown();
}

#[test]
fn dispatcher_cpu_is_none_without_a_reservation_or_a_dispatcher_shard() {
    // Fully subscribed: every CPU has a worker, so nothing was reserved and
    // there is no free CPU to name. Reporting one here would be the
    // unverified-label failure the placement accessors exist to avoid.
    let full = vec![NodeShard {
        index: 0,
        cpus: vec![0, 2],
        workers: 2,
    }];
    let pools = SpmdDecodePools::build_with_schedule(&full, DecodeSchedule::Fixed, true);
    assert_eq!(pools.dispatcher_cpu(), None);
    pools.shutdown();

    // No dispatcher shard: the dispatcher computes nothing, so the pool
    // makes no claim on a CPU for it even when one is spare.
    let spare = vec![NodeShard {
        index: 0,
        cpus: vec![0, 2, 4],
        workers: 2,
    }];
    let pools = SpmdDecodePools::build_with_schedule(&spare, DecodeSchedule::Fixed, false);
    assert_eq!(pools.dispatcher_cpu(), None);
    pools.shutdown();
}

#[test]
fn dispatcher_cpu_comes_from_the_node_that_owns_the_dispatcher_shard() {
    // `node_worker_counts` adds the dispatcher's shard to the *last* node,
    // so the reserved CPU must come from that node -- taking node 0's spare
    // would pin the dispatcher on the far side of the barrier it serves.
    let shards = vec![
        NodeShard {
            index: 0,
            cpus: vec![0, 2, 4],
            workers: 2,
        },
        NodeShard {
            index: 1,
            cpus: vec![16, 18, 20],
            workers: 2,
        },
    ];
    let pools = SpmdDecodePools::build_with_schedule(&shards, DecodeSchedule::Fixed, true);
    assert_eq!(pools.dispatcher_cpu(), Some(20));
    pools.shutdown();
}

#[test]
fn decode_schedule_parses_env_values() {
    assert_eq!(decode_schedule_from_raw(None), None);
    assert_eq!(decode_schedule_from_raw(Some("")), None);
    assert_eq!(
        decode_schedule_from_raw(Some("fixed")),
        Some(DecodeSchedule::Fixed)
    );
    // Steal is an atomic cursor over native SPMD tiles. Assert selection
    // as well as direct construction so the user-facing knob cannot become
    // inert while the implementation's arithmetic tests continue passing.
    assert_eq!(
        decode_schedule_from_raw(Some("steal")),
        Some(DecodeSchedule::Steal)
    );
    assert_eq!(
        decode_schedule_from_raw(Some(" work-stealing ")),
        Some(DecodeSchedule::Steal)
    );
    assert_eq!(decode_schedule_from_raw(Some("bogus")), None);
}

/// An unrecognised value must be indistinguishable from an unset one, so a
/// typo takes the default rather than silently selecting the other schedule.
#[test]
fn an_unset_or_unparseable_schedule_takes_the_same_default() {
    for raw in [None, Some(""), Some("   "), Some("bogus"), Some("stealing")] {
        assert_eq!(
            resolve_decode_schedule(raw, true),
            resolve_decode_schedule(None, true),
            "{raw:?} must resolve exactly like an unset variable"
        );
        assert_eq!(
            resolve_decode_schedule(raw, false),
            resolve_decode_schedule(None, false)
        );
    }
}

/// The default depends on topology: stealing across nodes would break the
/// `place_rows` first-touch pairing guaranteed by the fixed split.
#[test]
fn the_default_schedule_steals_only_on_a_single_node_native_pool() {
    let single = resolve_decode_schedule(None, true);
    {
        assert_eq!(single, DecodeSchedule::Steal);
    }
    assert_eq!(
        resolve_decode_schedule(None, false),
        DecodeSchedule::Fixed,
        "anything but a confirmed single node keeps the node-local fixed split"
    );
    // An explicit value still means exactly what it means today, in every
    // configuration -- this is the escape hatch, so it must not be topology
    // dependent.
    for single_node in [true, false] {
        assert_eq!(
            resolve_decode_schedule(Some("fixed"), single_node),
            DecodeSchedule::Fixed
        );
        assert_eq!(
            resolve_decode_schedule(Some("steal"), single_node),
            DecodeSchedule::Steal
        );
    }
}

/// The guard is *positive*, which is the whole point of it: a single worker
/// shard is not evidence of a single node, because `node_shards_with` also
/// builds one shard when the topology could not be read. A host that cannot
/// answer must therefore fall to `Fixed` even at `node_count == 1`.
#[test]
fn a_single_shard_alone_does_not_authorise_stealing() {
    for nodes in [0, 2, 4] {
        assert!(
            !on_confirmed_single_node(nodes),
            "a {nodes}-shard pool spans nodes, so locality is not confirmed"
        );
        assert_eq!(
            resolve_decode_schedule(None, on_confirmed_single_node(nodes)),
            DecodeSchedule::Fixed
        );
    }
    // The one-shard case defers entirely to the host probe, so the two must
    // agree: whatever this machine reports, the shard count cannot override
    // it in the permissive direction.
    assert_eq!(
        on_confirmed_single_node(1),
        crate::decode_affinity::host_is_single_numa_node(),
        "one shard must neither add nor remove confirmation"
    );
}

/// The regression guard for the defect this default fixes. One tile per
/// worker makes `target <= total_workers`, so the tile table *is* the fixed
/// split and no lane can ever claim a second tile: `steal` and `fixed`
/// produce byte-identical segments. The knob reported a schedule it did not
/// implement, and every measurement of it was measuring the fixed split.
///
/// Note what this does *not* guard, since the first version of it claimed
/// otherwise: the `target <= total_workers` early return is an
/// optimisation, not the mechanism. Deleting it leaves every assertion here
/// passing, because at `target == total_workers` the general tiling loop
/// reproduces the fixed split exactly -- verified by mutation across all
/// seven shapes below, ragged ones included. The degeneracy is arithmetic
/// and survives the shortcut being removed.
#[test]
fn one_tile_per_worker_degenerates_to_the_fixed_split() {
    let pool = single_group_pool_with_schedule(8, DecodeSchedule::Steal);
    let n = 8192;
    let align = 64;
    // The real function, not a re-derivation of it: this is the arithmetic
    // that made the knob inert, so the test has to execute it. Swept over
    // ragged shapes as well as round ones -- an equality that only holds
    // when `n` divides evenly would be a property of the shape rather than
    // of the schedule.
    for (workers, n, align) in [
        (8usize, 8192usize, 64usize),
        (8, 8191, 64),
        (6, 14336, 64),
        (6, 4097, 32),
        (15, 6144, 64),
        (15, 6151, 16),
        (3, 97, 8),
    ] {
        let pool = single_group_pool_with_schedule(workers, DecodeSchedule::Steal);
        assert_eq!(
            pool.work_stealing_segments_with_tiles(n, align, 1),
            pool.worker_row_segments_aligned(n, align),
            "one tile per lane is the fixed split at ({workers}, {n}, {align}), \
                 so `steal` was `fixed`"
        );
    }

    // And the shipped default does not: strictly more tiles than lanes is
    // the whole mechanism, since a straggler is only absorbed if there is an
    // unclaimed tile left for a lane that finished early.
    let tiles = pool.default_steal_tiles_per_worker();
    let dynamic = pool.work_stealing_segments_aligned(n, align);

    {
        assert_eq!(tiles, DEFAULT_STEAL_TILES_PER_WORKER_NATIVE);
        assert!(
            dynamic.len() > pool.total_workers,
            "{} tiles for {} lanes leaves nothing to steal",
            dynamic.len(),
            pool.total_workers
        );
    }
    // Whatever the grain, the tiles must still cover every output exactly
    // once and in order -- a rebalance that drops or duplicates a row is a
    // wrong answer, not a slow one.
    let mut covered = 0;
    for &(start, len) in &dynamic {
        assert_eq!(start, covered, "tiles must tile `0..n` in order");
        covered += len;
    }
    assert_eq!(covered, n);
    pool.shutdown();
}

/// The native dynamic claim must be reachable *and correct*. The other `work_stealing_*` tests construct
/// `DecodeSchedule::Steal` directly, which is precisely how the selector
/// came to be inert in production without any test noticing: the
/// implementation was covered, its reachability was not. This one starts
/// from the env string a user actually sets and asserts the whole chain --
/// parse, build, dispatch -- covers every output exactly once, with no gaps
/// from a cursor that overruns and no duplicates from two workers claiming
/// one tile.
#[test]
fn work_stealing_is_reachable_from_the_env_string() {
    let schedule = decode_schedule_from_raw(Some("steal")).expect("`steal` names a schedule");
    assert_eq!(
        schedule,
        DecodeSchedule::Steal,
        "the documented `steal` value must select the dynamic claim in a default build"
    );
    let pools = single_group_pool_with_schedule(4, schedule);
    assert!(pools.uses_work_stealing());

    let n = 8192;
    let k = 4096;
    // Control: a serial fallback would satisfy the coverage assertions below
    // without ever exercising the claim loop, so refuse to pass vacuously.
    assert!(
        pools.total_workers > 1 && output_chunk_len_for(pools.total_workers, n, k) < n,
        "test must reach the fan-out, not the serial threshold"
    );

    let mut result = vec![0.0f32; n];
    let claims: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let claims = &claims;
    pools.dispatch_output_rows(&mut result, k, &|start, outputs| {
        for (offset, slot) in outputs.iter_mut().enumerate() {
            let index = start + offset;
            claims[index].fetch_add(1, Ordering::Relaxed);
            *slot = index as f32;
        }
    });
    pools.shutdown();

    for index in 0..n {
        let claimed = claims[index].load(Ordering::Relaxed);
        assert_eq!(claimed, 1, "output {index} was claimed {claimed} times");
        assert_eq!(
            result[index], index as f32,
            "output {index} holds a stale value"
        );
    }
}

#[test]
fn an_unset_or_unparseable_blocktime_uses_the_default() {
    assert_eq!(parse_decode_blocktime(None), DEFAULT_BLOCKTIME);
    // Every rejected spelling must land on the default rather than on zero:
    // silently parking immediately is a real behaviour change, not a
    // conservative fallback.
    for raw in [
        "",
        "   ",
        "abc",
        "-1",
        "1.5",
        "500us",
        "18446744073709551616",
    ] {
        assert_eq!(
            parse_decode_blocktime(Some(raw)),
            DEFAULT_BLOCKTIME,
            "{raw:?} is not a microsecond count and must fall back"
        );
    }
}

#[test]
fn an_explicit_zero_blocktime_parks_immediately_rather_than_taking_the_default() {
    // Load-bearing, and the reason this policy is worth a test at all: the
    // sibling knob `steal_tiles_per_worker` filters `> 0` and treats zero as
    // "unset". Blocktime must not, because `0` is the one setting that makes
    // a worker park without spinning -- the maximally-polite mode used to
    // measure park/wake latency. Folding it into the default would silently
    // give every such run a 500us spin window and make the measurement
    // impossible while still appearing to work.
    assert_eq!(parse_decode_blocktime(Some("0")), Duration::ZERO);
    assert_ne!(parse_decode_blocktime(Some("0")), DEFAULT_BLOCKTIME);
}

#[test]
fn a_blocktime_is_read_as_microseconds_and_tolerates_surrounding_space() {
    assert_eq!(
        parse_decode_blocktime(Some("250")),
        Duration::from_micros(250)
    );
    assert_eq!(
        parse_decode_blocktime(Some(" 250\n")),
        Duration::from_micros(250)
    );
    // Pins the unit. Reading the same digits as millis or nanos would be a
    // 1000x error in either direction and every one of the tests above would
    // still pass.
    assert_ne!(
        parse_decode_blocktime(Some("250")),
        Duration::from_millis(250)
    );
    assert_ne!(
        parse_decode_blocktime(Some("250")),
        Duration::from_nanos(250)
    );
}

/// A cpuset and a CPU quota are different limits, and only the cpuset is a
/// set of CPUs. The reserve compares the requested width against a count of
/// CPUs, so it has to be given the count the process can actually keep busy
/// -- otherwise a quota-limited container (the ordinary `docker --cpus` /
/// k8s `limits.cpu` shape, where the mask still names the whole machine)
/// makes the reserve a permanent no-op.
#[test]
fn the_cpu_budget_is_the_smaller_of_the_mask_and_the_quota() {
    // Unconfined: the two agree and nothing changes.
    assert_eq!(effective_cpu_budget(32, 32), 32);
    // cpuset: `available_parallelism` follows the mask down.
    assert_eq!(effective_cpu_budget(4, 4), 4);
    // Quota: the mask still names every CPU, and this is the case the
    // reserve could not see.
    assert_eq!(effective_cpu_budget(32, 4), 4);
    // An unknown *quota* falls back to the mask. An unknown *mask* stays
    // unknown: 0 is the answer `reserve_single_group_headroom` reads as
    // "workers are unpinned", and replacing it with the quota would start
    // reserving a worker on every platform that cannot report an affinity
    // mask (macOS, a seccomp-filtered container) -- a behaviour change on
    // hosts this defect does not affect.
    assert_eq!(effective_cpu_budget(32, 0), 32);
    assert_eq!(effective_cpu_budget(0, 4), 0);
    assert_eq!(effective_cpu_budget(0, 0), 0);
}

/// The consequence of the above, stated as the shards the pool would build,
/// through the call site rather than through the helper: the defect was
/// never in `reserve_single_group_headroom`, it was in what the callers
/// handed it.
///
/// Under a 4-CPU quota on a 32-CPU host the width is already clamped to 4
/// by `available_parallelism`, but both inputs the reserve consults still
/// describe the whole machine, so it stands down -- four spinning workers
/// holding the entire budget, with the dispatcher able to publish work only
/// by preempting one. (Which rule declines depends on the host: with a
/// readable topology `4 <= 16` cores takes the core rule, and with no
/// topology `4 < 32` allowed CPUs takes the headroom rule. Both return 4,
/// which is why the fix is at the inputs and not in the rules.)
#[test]
fn a_quota_limited_container_still_gets_dispatcher_headroom() {
    let mask: Vec<usize> = (0..32).collect();
    let quota = 4;
    let total = quota;

    // Pass `0` for the quota and the call site sees exactly what it saw
    // before this fix, on any host, because the mask is synthetic.
    let unclamped = explicit_affinity_shards_for(
        ExplicitAffinity::Unpinned,
        total,
        0,
        || None,
        || Some(mask.clone()),
    )
    .expect("`off` always resolves to a single unpinned group");
    assert_eq!(
        unclamped[0].workers, 4,
        "without the quota the reserve is a no-op, which is the defect"
    );

    let shards = explicit_affinity_shards_for(
        ExplicitAffinity::Unpinned,
        total,
        quota,
        || None,
        || Some(mask.clone()),
    )
    .expect("`off` always resolves to a single unpinned group");
    assert_eq!(
        shards[0].workers, 3,
        "against the quota-clamped budget the dispatcher keeps a CPU"
    );
    assert!(
        dispatcher_owns_a_shard(&shards, total),
        "the reserved lane returns as the dispatcher's shard, so compute width is unchanged"
    );

    // The planned-CPU arm reserves from the same budget. Its CPU list is
    // the selection, so the quota has to be applied to it too -- a plan
    // naming 32 CPUs under a 4-CPU quota is still a 4-CPU budget.
    let planned = explicit_affinity_shards_for(
        ExplicitAffinity::FromPlan,
        total,
        quota,
        || Some(mask.clone()),
        || None,
    )
    .expect("a non-empty plan resolves to a single pinned group");
    assert_eq!(
        planned[0].workers, 3,
        "the planned arm reserves against the quota as well"
    );
    assert_eq!(
        planned[0].cpus.len(),
        mask.len(),
        "the quota caps the worker count, never the CPU set: pinning stays free to spread"
    );
}

/// The third call site, the default fallback, reached through
/// `node_shards_with`. It reads the host's own allowed set rather than a
/// synthetic one, so this asserts the one value that is host-independent:
/// a budget of one CPU leaves one worker, whatever the mask says. Off
/// single-node Linux (no readable mask, or a split across nodes) the
/// fallback is not the path under test and the check stands down.
#[test]
fn the_default_fallback_reserves_against_the_quota_too() {
    let Some(allowed) = crate::decode_affinity::allowed_cpus() else {
        return;
    };
    if allowed.is_empty() {
        return;
    }
    let shards = node_shards_with(4, 1, |_| None, Some(&allowed));
    if shards.len() != 1 {
        return;
    }
    assert_eq!(
        shards[0].workers,
        1,
        "a one-CPU budget cannot host four spinning workers plus a dispatcher, \
             whatever the {}-CPU affinity mask says",
        allowed.len()
    );
}

#[test]
fn reserve_single_group_headroom_frees_a_dispatcher_cpu_when_fully_subscribed() {
    // The pathological forced case: requested workers == allowed CPUs (e.g.
    // `taskset -c 0-31` with THREADS=32). One CPU must be reserved for the
    // inline dispatcher, so 31 workers are pinned and the highest-index
    // allowed CPU stays free (workers pin to cpus[0..workers] round-robin).
    // `core_count == 0` is "SMT map unavailable" and keeps the logical rule.
    assert_eq!(reserve_single_group_headroom(32, 32, 0), 31);
    // Oversubscription (workers > allowed) is likewise capped to allowed - 1.
    assert_eq!(reserve_single_group_headroom(40, 32, 0), 31);
    // Even an explicit THREADS=N on an exactly-N-CPU cpuset still reserves the
    // dispatcher core: N-1 workers, never N and never zero.
    assert_eq!(reserve_single_group_headroom(2, 2, 0), 1);
}

/// #1680: on an SMT host the logical-CPU reserve never fires for the default
/// budget -- 16 workers against 32 allowed logical CPUs looks like headroom,
/// but the 16 workers occupy all 16 *physical* cores and the inline
/// dispatcher is left to share a core with one of them. Measured 4.41 ms/token
/// against 2.81 ms/token for 15 workers (qwen int4 `accuracy_level=0`).
#[test]
fn reserve_single_group_headroom_reserves_a_physical_core_within_the_core_budget() {
    // The measured defect: 16-core SMT host, no cpuset, default budget.
    assert_eq!(reserve_single_group_headroom(16, 32, 16), 15);
    // Genuine headroom below the core budget is untouched.
    assert_eq!(reserve_single_group_headroom(8, 32, 16), 8);
    assert_eq!(reserve_single_group_headroom(1, 32, 16), 1);
    // A cpuset of 4 cores / 8 logical CPUs, asked for exactly the core budget.
    assert_eq!(reserve_single_group_headroom(4, 8, 4), 3);
    // Past the core budget the user explicitly asked for SMT oversubscription,
    // where reserving cores measured 1.28x slower (10.58 ms -> 13.56 ms), so
    // the logical-CPU reserve still governs.
    assert_eq!(reserve_single_group_headroom(16, 8, 4), 7);
    // Single-core cpuset still yields a worker rather than zero.
    assert_eq!(reserve_single_group_headroom(2, 2, 1), 1);
}

// --- #1792: the persistent pool must honor an explicit affinity request ---

/// Every accepted `NXRT_CPU_DECODE_AFFINITY` value maps to the meaning
/// the module docs promise. `off` in particular must not be read as "no
/// request": the defect this fixes is that the pool pinned workers to
/// `sched_getaffinity` regardless, so `off` and an explicit node produced
/// byte-identical placement.
#[test]
fn every_accepted_affinity_value_reaches_the_persistent_pool() {
    assert_eq!(
        explicit_affinity_request(Some("off")),
        ExplicitAffinity::Unpinned
    );
    assert_eq!(
        explicit_affinity_request(Some("compact")),
        ExplicitAffinity::FromPlan
    );
    assert_eq!(
        explicit_affinity_request(Some("node:0")),
        ExplicitAffinity::FromPlan
    );
    assert_eq!(
        explicit_affinity_request(Some("node:3")),
        ExplicitAffinity::FromPlan
    );
    // `numa-split` defers because the multi-node branch of `node_shards`
    // already *is* that layout -- deferring keeps one implementation.
    assert_eq!(
        explicit_affinity_request(Some("numa-split")),
        ExplicitAffinity::DeferToDefault
    );
    // Surrounding whitespace is the same request, matching `DecodeAffinity`.
    assert_eq!(
        explicit_affinity_request(Some("  off  ")),
        ExplicitAffinity::Unpinned
    );
}

/// Only unset and empty values leave the default placement alone. Invalid
/// selectors are rejected rather than silently becoming that default.
#[test]
fn only_a_real_affinity_request_overrides_default_placement() {
    assert_eq!(
        explicit_affinity_request(None),
        ExplicitAffinity::DeferToDefault
    );
    assert_eq!(
        explicit_affinity_request(Some("")),
        ExplicitAffinity::DeferToDefault
    );
    assert_eq!(
        explicit_affinity_request(Some("   ")),
        ExplicitAffinity::DeferToDefault
    );
    assert_eq!(
        explicit_affinity_request(Some("node:notanumber")),
        ExplicitAffinity::Malformed
    );
    assert_eq!(
        explicit_affinity_request(Some("sideways")),
        ExplicitAffinity::Malformed
    );
    let rejected = std::panic::catch_unwind(|| {
        explicit_affinity_shards_for(
            ExplicitAffinity::Malformed,
            4,
            0,
            || panic!("a malformed value must not consult topology"),
            || panic!("a malformed value must not consult topology"),
        );
    })
    .is_err();
    assert!(
        rejected,
        "a malformed value must fail instead of selecting the default"
    );
}

/// `off` yields a shard with no CPUs, which is what
/// `SpmdDecodePools::build_with_schedule` reads as "do not pin". The worker
/// count remains subject to the existing dispatcher-headroom rule.
#[test]
fn affinity_off_leaves_the_pool_unpinned_without_widening_it() {
    // Plenty of headroom: 4 workers over 16 allowed CPUs.
    let shards = explicit_affinity_shards_for(
        ExplicitAffinity::Unpinned,
        4,
        0,
        || panic!("`off` must not consult the affinity plan"),
        || Some((0..16).collect()),
    )
    .expect("`off` is an explicit request");
    assert_eq!(shards.len(), 1);
    assert!(
        shards[0].cpus.is_empty(),
        "`off` must produce no CPUs to pin to, got {:?}",
        shards[0].cpus
    );
    assert_eq!(
        shards[0].workers, 4,
        "`off` must not narrow a pool with headroom"
    );

    // `off` means "do not pin", not "also run wider": a fully subscribed
    // allowed set still reserves a slot for the inline dispatcher, because
    // an unpinned spinning worker preempts it just as a pinned one does.
    let saturated = explicit_affinity_shards_for(
        ExplicitAffinity::Unpinned,
        4,
        0,
        || panic!("`off` must not consult the affinity plan"),
        || Some(vec![0, 1, 2, 3]),
    )
    .expect("`off` is an explicit request");
    assert!(saturated[0].cpus.is_empty());
    assert!(
        saturated[0].workers < 4,
        "a saturated `off` pool must still leave the dispatcher somewhere to run, got {}",
        saturated[0].workers
    );

    // No knowable allowed set (pinning unsupported): nothing to reserve
    // against, so the requested width stands -- same as the default path.
    let unknown = explicit_affinity_shards_for(
        ExplicitAffinity::Unpinned,
        4,
        0,
        || panic!("`off` must not consult the affinity plan"),
        || None,
    )
    .expect("`off` is an explicit request");
    assert_eq!(unknown[0].workers, 4);
}

/// A `compact` / `node:<index>` request takes its CPU set from the shared
/// planner -- the one that owns topology detection and the allowed-set
/// intersection -- and is then laid out by the independently selected
/// placement policy.
#[test]
fn a_planned_affinity_request_pins_to_the_planned_cpus() {
    let planned = vec![8, 9, 10, 11];
    let shards = explicit_affinity_shards_for(
        ExplicitAffinity::FromPlan,
        4,
        0,
        || Some(planned.clone()),
        || panic!("a planned request must not consult the allowed set"),
    )
    .expect("a planned request is honored");
    assert_eq!(shards.len(), 1);

    // The request decides *which* CPUs: exactly the planned set, nothing
    // invented and nothing dropped.
    let mut got = shards[0].cpus.clone();
    got.sort_unstable();
    assert_eq!(got, planned, "the planned CPU set must be honored exactly");

    // Fully subscribed (4 workers, 4 CPUs), so the inline dispatcher still
    // gets headroom on the explicit path exactly as on the default one.
    // Every topology branch of `reserve_single_group_headroom` agrees on 3
    // here, whether the four CPUs are two SMT pairs, four cores, or a host
    // with no discoverable core topology at all.
    assert_eq!(
        shards[0].workers, 3,
        "an explicit request must not starve the dispatcher"
    );

    // With genuine headroom the requested count is untouched.
    let roomy = explicit_affinity_shards_for(
        ExplicitAffinity::FromPlan,
        2,
        0,
        || Some(vec![0, 1, 2, 3, 4, 5, 6, 7]),
        || panic!("a planned request must not consult the allowed set"),
    )
    .expect("a planned request is honored");
    assert_eq!(roomy[0].workers, 2);
}
