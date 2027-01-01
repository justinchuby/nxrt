use super::*;

/// With the selector unset, the real worker masks must realize the compact
/// shared-host policy rather than the dedicated-host spread.
#[test]
#[cfg_attr(miri, ignore = "spawns a child process")]
fn the_default_placement_is_shared_host_compact() {
    let Some((width, _cores)) = placement_probe_width() else {
        eprintln!(
            "skipping default-placement check: this target cannot pin, cannot read a \
                 mask back, or has fewer than 3 allowed physical cores"
        );
        return;
    };
    let report = realized_width_report(width);
    assert_eq!(
        report.placement_policy, "compact",
        "the unset selector did not choose the shared-host default ({report:?})"
    );
    assert_ne!(
        report.placement_honest,
        Some(false),
        "the default pool reports CPUs the kernel did not enforce ({report:?})"
    );
    assert!(
        report.fully_pinned,
        "the default check needs real pinned-worker masks, not planner intent ({report:?})"
    );
    if report.nodes > 1 {
        eprintln!(
            "the default used a NUMA-split pool; compact ordering is applied per node, \
                 so the single-group prediction is not the layout that ran ({report:?})"
        );
        return;
    }
    let Some((allowed, topology)) = parent_cpuset_matching(&report) else {
        return;
    };
    let predicted = predicted_placement_code(
        &allowed,
        topology,
        crate::decode_affinity::CorePlacement::Compact,
        report.workers,
    );
    assert_eq!(
        report.realized, predicted,
        "the unset selector did not realize the compact ordering in the workers' \
             kernel-backed masks ({report:?})"
    );

    if predicted == "shared-core" {
        let spread = realized_width_report_with(
            width,
            false,
            Some(crate::decode_affinity::CorePlacement::Spread),
        );
        assert_eq!(
            spread.realized, "one-per-core",
            "the explicit spread mutation did not produce the dedicated-host layout, \
                 so the default comparison is not discriminating ({spread:?})"
        );
        assert_ne!(
            report.realized, spread.realized,
            "restoring unconditional spread would not fail this default-policy test"
        );
    } else {
        eprintln!(
            "the current cpuset has no compact-vs-spread distinction at width {width}; \
                 the synthetic ordering test carries the policy discrimination ({report:?})"
        );
    }
}

/// With the spread policy **selected**, the workers must land one per
/// physical core.
///
/// This is the assertion the default sweep used to make unconditionally.
/// It is correct here and wrong there for one reason: here the policy is
/// named, so the test asserts a claim it actually asked for. #1802 may
/// change what the default is; it cannot change what `spread` means.
#[test]
#[cfg_attr(miri, ignore = "spawns a child process")]
fn an_explicit_spread_policy_places_one_worker_per_physical_core() {
    let Some((probe, cores)) = placement_probe_width() else {
        eprintln!(
            "skipping explicit-spread placement check: this target cannot pin, cannot \
                 read a mask back, or has fewer than 3 allowed physical cores"
        );
        return;
    };
    // Every published width the host has cores for, not one probe width.
    // The assertions this replaces ran at every swept width, and narrowing
    // them to a single one would leave a pool-side pinning defect that only
    // appears past 8 workers unguarded -- placement wrong, honesty green,
    // nothing red.
    let mut widths: Vec<usize> = BENCHMARKED_DECODE_WIDTHS
        .iter()
        .copied()
        .filter(|width| (2..=cores).contains(width))
        .collect();
    if !widths.contains(&probe) {
        widths.push(probe);
    }
    let mut checked = 0usize;
    for width in widths {
        let report = realized_width_report_with(
            width,
            false,
            Some(crate::decode_affinity::CorePlacement::Spread),
        );
        assert_eq!(
            report.placement_policy, "spread",
            "the child did not receive the policy this test selected, so it is \
                 measuring something else ({report:?})"
        );
        if report.nodes > 1 {
            eprintln!(
                "width {width}: skipping the explicit-spread check because a \
                     NUMA-split pool rebalances workers per node, so the single-group \
                     layout this asserts is not the one that ran ({report:?})"
            );
            continue;
        }
        assert!(
            report.pool_built && report.workers >= 2 && report.workers <= cores,
            "width {width} did not produce a pool inside the core budget, so the \
                 assertion below would be about the host rather than the policy \
                 ({report:?})"
        );
        assert_eq!(
            report.realized, "one-per-core",
            "`spread` was selected explicitly and the host has room for it at width \
                 {width}, yet the workers observed `{}` for themselves -- the selector is \
                 inert ({report:?})",
            report.realized
        );
        assert_eq!(
            report.planned_distinct_cores,
            Some(true),
            "the planner did not even intend one worker per physical core under an \
                 explicit `spread` at width {width} ({report:?})"
        );
        // Honest under the policy too: a spread that is reported but not
        // applied is the #1792 defect wearing a policy name.
        assert_ne!(
            report.placement_honest,
            Some(false),
            "width {width}: the pool reports CPUs the kernel did not enforce \
                 ({report:?})"
        );
        checked += 1;
    }
    assert!(
        checked > 0,
        "every width skipped, so `spread` was never actually asserted -- the probe \
             width said this host could realize one worker per core and then no width did"
    );
}

/// With the compact policy selected, workers share cores -- and the sweep's
/// policy-neutral assertions must still all pass.
///
/// Two claims in one child, deliberately. The first is that the selector
/// does something (a knob that parses and changes nothing is #1792 again).
/// The second is the mutation #1802 needs: everything the default sweep
/// asserts has to hold when the placement is compact, or the sweep is still
/// encoding the spread policy somewhere.
#[test]
#[cfg_attr(miri, ignore = "spawns a child process")]
fn a_compact_policy_shares_cores_and_still_passes_every_policy_neutral_check() {
    let Some((width, _cores)) = placement_probe_width() else {
        eprintln!(
            "skipping compact placement check: this target cannot pin, cannot read a \
                 mask back, or has fewer than 3 allowed physical cores"
        );
        return;
    };
    let report = realized_width_report_with(
        width,
        false,
        Some(crate::decode_affinity::CorePlacement::Compact),
    );
    assert_eq!(
        report.placement_policy, "compact",
        "the child did not receive the policy this test selected ({report:?})"
    );

    // Every policy-neutral claim the default sweep makes, restated here
    // against a compact pool. If any of these fail, the sweep has not been
    // made policy-neutral and #1802 is still blocked.
    assert_ne!(
        report.placement_honest,
        Some(false),
        "a compact pool reports CPUs the kernel did not enforce ({report:?})"
    );
    assert_ne!(
        report.realized, "affinity-query-failed",
        "a worker could not read its own mask ({report:?})"
    );
    assert!(
        !crate::decode_affinity::affinity_observation_supported()
            || report.realized != "no-affinity-query",
        "the realized-placement observation is switched off ({report:?})"
    );
    assert!(
        report.fully_pinned,
        "a compact pool left workers unpinned, so `compact` is being read as \
             `off` rather than as a layout ({report:?})"
    );

    // ...and the claim that makes the selector worth having: the workers
    // are where the compact ordering says they are.
    //
    // The predicate is derived from *this cpuset*, not from the machine.
    // An earlier version demanded `shared-core` whenever the host had SMT
    // anywhere, which is a different question: `taskset -c 0,2,4,6` on an
    // SMT host leaves no sibling pair inside the allowed set, so compact
    // and spread are the same layout there and the demand would have failed
    // a legitimate host. Predicting from the allowed set answers what the
    // policy will actually do here, so the assertion holds on every cpuset
    // and still catches an inert selector on the ones that can show it.
    if report.nodes > 1 {
        eprintln!(
            "skipping the compact layout prediction: a NUMA-split pool rebalances \
                 workers per node, so the single-group ordering predicted here is not the \
                 one that ran ({report:?})"
        );
        return;
    }
    assert!(
        report.workers >= 2,
        "a one-worker pool cannot share a core with anything, so the layout claim \
             below would be about the host rather than the policy ({report:?})"
    );
    let Some((allowed, topology)) = parent_cpuset_matching(&report) else {
        return;
    };
    let compact_predicted = predicted_placement_code(
        &allowed,
        topology,
        crate::decode_affinity::CorePlacement::Compact,
        report.workers,
    );
    assert_ne!(
        compact_predicted, UNPREDICTABLE_PLACEMENT,
        "no layout could be predicted for a pool this parent has already confirmed \
             has workers and a cpuset ({report:?})"
    );
    let spread_predicted = predicted_placement_code(
        &allowed,
        topology,
        crate::decode_affinity::CorePlacement::Spread,
        report.workers,
    );
    assert_eq!(
        report.realized, compact_predicted,
        "the compact ordering puts {} workers on {compact_predicted}, but the workers \
             observed `{}` for themselves -- either the selector parses and changes \
             nothing (the #1792 shape) or the pin did not take ({report:?})",
        report.workers, report.realized
    );
    if compact_predicted == spread_predicted {
        eprintln!(
            "the discrimination half of the compact check did not run: on this \
                 {}-CPU / {}-core cpuset both policies predict `{compact_predicted}` at \
                 {} workers, so no layout difference exists to observe",
            report.allowed, report.cores, report.workers
        );
    } else {
        assert_ne!(
            report.realized, spread_predicted,
            "compact was selected but the pool landed in the layout `spread` would \
                 have produced, so the selector is inert ({report:?})"
        );
    }
}

/// The mutation for the explicit-spread arm: a compact placement must
/// *fail* the spread assertion.
///
/// Without this, `an_explicit_spread_policy_places_one_worker_per_physical_core`
/// could be passing because `realized` is hardcoded to `one-per-core`
/// somewhere, and nobody would know. It re-runs the same child under the
/// other policy and checks the same predicate answers differently -- so the
/// predicate is shown to discriminate, on this host, today.
#[test]
#[cfg_attr(miri, ignore = "spawns a child process")]
fn the_spread_assertion_rejects_a_compact_placement() {
    let Some((width, _cores)) = placement_probe_width() else {
        eprintln!("skipping spread-assertion mutation: unsupported target");
        return;
    };
    let compact = realized_width_report_with(
        width,
        false,
        Some(crate::decode_affinity::CorePlacement::Compact),
    );
    if compact.nodes > 1 {
        eprintln!(
            "skipping spread-assertion mutation: a NUMA-split pool rebalances workers \
                 per node, so the single-group ordering predicted here is not the one that \
                 ran ({compact:?})"
        );
        return;
    }
    let Some((allowed, topology)) = parent_cpuset_matching(&compact) else {
        return;
    };
    // Whether a mutation exists at all is a property of *this cpuset*, not
    // of the machine: `taskset -c 0,2,4,6` on an SMT host admits no sibling
    // pair, so compact and spread are the same layout and there is nothing
    // to mutate. Keying this off whole-machine `has_smt()` would have
    // demanded a difference the cpuset cannot produce.
    //
    // Written as "only proceed on a positive shared-core prediction" rather
    // than "skip on one-per-core", so the unpredictable case skips too
    // instead of falling into the assertion.
    if predicted_placement_code(
        &allowed,
        topology,
        crate::decode_affinity::CorePlacement::Compact,
        compact.workers,
    ) != "shared-core"
    {
        eprintln!(
            "skipping spread-assertion mutation: this {}-CPU / {}-core cpuset has no \
                 SMT sibling pair among the first {} compact slots, so `compact` is the \
                 same layout as `spread` here and no mutation exists to apply",
            compact.allowed, compact.cores, compact.workers
        );
        return;
    }
    assert_ne!(
        compact.realized, "one-per-core",
        "a compact placement satisfied the one-per-core predicate, so that \
             predicate cannot fail and the explicit-spread test proves nothing \
             ({compact:?})"
    );
}

#[test]
fn spmd_adaptive_calibrated_decode_is_bit_identical_to_flat() {
    // Token-exactness of the adaptive path: with
    // `NXRT_CPU_DECODE_PERSISTENT_POOL=auto`, the calibrator may route
    // a decode step through the persistent pool. Because both paths are
    // token-exact (N-tile aligned, PR #110), the adaptive child's bytes must
    // be identical to the flat (`=0`) baseline. This guards the constraint
    // that adaptive can never route a non-exact config: it only ever selects
    // between the exact pool and the exact flat path.
    let baseline = parity_child_output_mode(SpmdParityMode::Off);
    let adaptive = parity_child_output_mode(SpmdParityMode::Adaptive);
    assert_eq!(
        adaptive, baseline,
        "adaptive-calibrated decode output must be byte-identical to the flat baseline"
    );
}

/// (a) Adaptive (`=auto`) with an explicit non-numa-split
/// affinity defers to the flat path and builds no persistent SPMD pool.
#[test]
fn auto_default_with_explicit_affinity_defers_to_flat() {
    run_affinity_defer_child("auto_off", "off", false);
    run_affinity_defer_child("auto_node", "node:0", false);
    run_affinity_defer_child("auto_compact", "compact", false);
}

/// (b) On (default or `=1`) keeps the persistent SPMD pool even when an
/// explicit affinity is set -- the affinity defer must not apply.
///
/// The spawned child (`run_affinity_defer_child`) is wrapped in a bounded
/// retry that fires *only* on the known native Windows ARM64 environmental
/// `STATUS_ACCESS_VIOLATION` (0xC0000005) crash during SPMD pool
/// build/teardown; a real assertion failure still fails fast on the first
/// attempt, and Linux behavior is unchanged.
#[test]
fn forced_persistent_pool_ignores_explicit_affinity() {
    run_affinity_defer_child("forced_off", "off", true);
}

/// (c) A malformed affinity value in the Auto-defer path still errors (the flat
/// path's `plan_decode_affinity` validates it exactly as before).
#[test]
fn auto_default_malformed_affinity_still_errors_on_flat_path() {
    run_affinity_defer_child("auto_malformed", "not-a-real-mode", false);
}

/// Unit-locks the crash-signature classifier so the affinity-defer retry
/// stays scoped to *exactly* the known environmental Windows ARM64
/// `STATUS_ACCESS_VIOLATION`: a success, a real Rust panic, an emitted success
/// marker, or any other exit code must all be treated as non-retryable.
#[test]
fn access_violation_crash_signature_classifier() {
    let marker_ok = format!("{AFFINITY_DEFER_MARKER}ok");

    // The exact environmental crash: unsuccessful, no marker, no panic,
    // access-violation exit code -> retryable.
    assert!(is_environmental_access_violation_crash(
        false,
        Some(STATUS_ACCESS_VIOLATION),
        "",
        "",
        &marker_ok,
    ));

    // A successful run is never retryable, regardless of exit code.
    assert!(!is_environmental_access_violation_crash(
        true,
        Some(STATUS_ACCESS_VIOLATION),
        &marker_ok,
        "",
        &marker_ok,
    ));

    // A real assertion failure (Rust panic in stderr) must fail fast.
    assert!(!is_environmental_access_violation_crash(
        false,
        Some(STATUS_ACCESS_VIOLATION),
        "",
        "thread 'main' panicked at src/foo.rs:1:1:\nassertion failed",
        &marker_ok,
    ));

    // Any other non-success exit code is not the known signature.
    assert!(!is_environmental_access_violation_crash(
        false,
        Some(1),
        "",
        "",
        &marker_ok,
    ));
    assert!(!is_environmental_access_violation_crash(
        false, None, "", "", &marker_ok,
    ));

    // Even with the access-violation code, an emitted success marker means the
    // child actually completed its work -> not the environmental crash.
    assert!(!is_environmental_access_violation_crash(
        false,
        Some(STATUS_ACCESS_VIOLATION),
        &marker_ok,
        "",
        &marker_ok,
    ));

    // The marker is per-caller: the realized-width child emits a different
    // token, and classifying it against the affinity marker would call a
    // completed run environmental. Each caller's own marker must be the one
    // that suppresses the retry.
    let width_report = format!("{SPMD_WIDTH_MARKER}requested=2 workers=2");
    assert!(!is_environmental_access_violation_crash(
        false,
        Some(STATUS_ACCESS_VIOLATION),
        &width_report,
        "",
        SPMD_WIDTH_MARKER,
    ));
    assert!(is_environmental_access_violation_crash(
        false,
        Some(STATUS_ACCESS_VIOLATION),
        &width_report,
        "",
        &marker_ok,
    ));
}

/// A prefill small enough that the task runtime's ~5 us dispatch dominates
/// stays on the task runtime, whatever the widths look like.
#[test]
fn small_prefill_work_stays_on_the_task_runtime() {
    assert_eq!(
        prefill_fan_out(WIDE_PREFILL_MACS - 1, 16, 32),
        PrefillFanOut::TaskRuntime
    );
    assert_eq!(prefill_fan_out(0, 16, 32), PrefillFanOut::TaskRuntime);
}

/// Past the threshold the SMT-capped pool is leaving half the machine idle
/// on work long enough for a 226 us wake-up to be noise, so take the wide
/// path.
#[test]
fn large_prefill_work_takes_the_wide_fan_out() {
    assert_eq!(
        prefill_fan_out(WIDE_PREFILL_MACS, 16, 32),
        PrefillFanOut::Wide
    );
    assert_eq!(
        prefill_fan_out(WIDE_PREFILL_MACS * 64, 16, 32),
        PrefillFanOut::Wide
    );
}

/// The wide path exists only to reach threads the runtime's pool does not
/// have. When it has them -- no SMT, an explicit task-thread budget, a
/// narrow cpuset -- the cheaper dispatch wins unconditionally.
#[test]
fn the_wide_fan_out_is_not_taken_when_it_is_not_wider() {
    for wide in 1..=16 {
        assert_eq!(
            prefill_fan_out(WIDE_PREFILL_MACS * 64, 16, wide),
            PrefillFanOut::TaskRuntime,
            "rayon width {wide} is not wider than 16 lanes"
        );
    }
}

/// The grain is a floor in *tiles*, so it must never exceed the tile count
/// (which would ask the runtime to run a partition it cannot make) nor drop
/// below one.
#[test]
fn prefill_tile_grain_stays_within_the_tile_count() {
    for tiles in [0usize, 1, 2, 7, 32, 1024] {
        let grain = prefill_tile_grain(8, 3072, 1024, tiles);
        assert!(grain >= 1, "grain {grain} for {tiles} tiles");
        assert!(grain <= tiles.max(1), "grain {grain} exceeds {tiles} tiles");
    }
}

/// Tiles that already carry enough arithmetic are handed out one per task;
/// tiles that do not get batched until they do.
#[test]
fn prefill_tile_grain_batches_only_undersized_tiles() {
    // 32 tiles of 8 x 96 x 1024 = 768 Ki MACs each, over the 512 Ki floor.
    assert_eq!(prefill_tile_grain(8, 3072, 1024, 32), 1);
    // The same output split 32x finer: 24 Ki MACs a tile, so batch them.
    assert_eq!(prefill_tile_grain(8, 3072, 1024, 1024), 22);
}

/// A degenerate shape must not divide by zero or ask for a zero grain.
#[test]
fn prefill_tile_grain_survives_a_zero_sized_problem() {
    assert_eq!(prefill_tile_grain(0, 3072, 1024, 8), 8);
    assert_eq!(prefill_tile_grain(8, 0, 1024, 8), 8);
}

/// The native fan-out's grain is a floor in *output columns*, so it must
/// never exceed the column count nor drop below one.
#[test]
fn prefill_column_grain_stays_within_the_column_count() {
    for &(m, k, n) in &[
        (1usize, 1usize, 1usize),
        (8, 1024, 3072),
        (1, 16, 7),
        (512, 4096, 14336),
    ] {
        let grain = prefill_column_grain(m, k, n);
        assert!(grain >= 1, "grain {grain} for m={m} k={k} n={n}");
        assert!(grain <= n, "grain {grain} exceeds n={n}");
    }
}

/// A column that already carries enough arithmetic is handed out one per
/// task; thinner columns get batched until they clear the floor.
#[test]
fn prefill_column_grain_batches_only_undersized_columns() {
    // 8 x 1024 = 8 Ki MACs a column, so batch 64 of them to clear 512 Ki.
    assert_eq!(prefill_column_grain(8, 1024, 3072), 64);
    // 512 x 4096 = 2 Mi MACs a column, already four times the floor.
    assert_eq!(prefill_column_grain(512, 4096, 14336), 1);
    // Never wider than the problem.
    assert_eq!(prefill_column_grain(1, 1, 8), 8);
}

/// A degenerate shape must not divide by zero or ask for a zero grain.
#[test]
fn prefill_column_grain_survives_a_zero_sized_problem() {
    assert_eq!(prefill_column_grain(0, 1024, 8), 8);
    assert_eq!(prefill_column_grain(8, 0, 8), 8);
    assert_eq!(prefill_column_grain(0, 0, 0), 1);
}

/// The flat fan-out hands each task a raw sub-slice and an `output_start`
/// that must name the first element of *that* slice: every projection kernel
/// indexes the weight by `output_start + offset`, so a partition that
/// overlaps, leaves a gap, or misreports its origin computes the wrong
/// column and no parity test above would say which.
#[test]
fn parallel_output_rows_covers_every_output_exactly_once() {
    use std::sync::atomic::AtomicU32;
    for &(n, k) in &[
        (1usize, 1usize),
        (3072, 1024),
        (1031, 512),
        (17, 1 << 16),
        (6144, 4096),
    ] {
        let writes: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        let mut result = vec![f32::NAN; n];
        parallel_output_rows(&mut result, k, |start, outputs| {
            for (offset, output) in outputs.iter_mut().enumerate() {
                writes[start + offset].fetch_add(1, Ordering::Relaxed);
                *output = (start + offset) as f32;
            }
        });
        for index in 0..n {
            assert_eq!(
                writes[index].load(Ordering::Relaxed),
                1,
                "n={n} k={k}: output {index} was written \
                     {} times, not once",
                writes[index].load(Ordering::Relaxed)
            );
            assert_eq!(
                result[index], index as f32,
                "n={n} k={k}: output {index} carries the wrong output_start"
            );
        }
    }
}

/// The deferred-width hint must nest and unwind exactly like the residency
/// flag it parallels: a leaked width would misroute every later fan-out on
/// this thread.
#[test]
fn deferred_decode_width_nests_and_restores_on_panic() {
    assert_eq!(deferred_decode_width(), None, "width leaked into the test");
    {
        let _outer = DeferredDecodeGuard::enter(16);
        assert_eq!(deferred_decode_width(), Some(16));
        {
            // `install_deferred_decode_pool` clears the hint once it is
            // genuinely resident, which must not clobber the outer value.
            let _inner = DeferredDecodeGuard::enter(0);
            assert_eq!(deferred_decode_width(), None);
        }
        assert_eq!(deferred_decode_width(), Some(16));

        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _panicking = DeferredDecodeGuard::enter(4);
            assert_eq!(deferred_decode_width(), Some(4));
            panic!("kernel blew up mid-fan-out");
        }));
        assert!(unwound.is_err(), "the test panic did not propagate");
        assert_eq!(
            deferred_decode_width(),
            Some(16),
            "a panicking kernel leaked a stale deferred width"
        );
    }
    assert_eq!(deferred_decode_width(), None);
}

/// Deferring the install must not move the routing decision. A deferred
/// width of `MIN_ROUTED_FAN_OUT_WIDTH` with `calls == 1` is the decode case,
/// and it has to reach the task runtime on any host -- the hint is read
/// instead of `rayon::current_num_threads()`, so this holds at every Rayon
/// width rather than only on a wide machine.
#[test]
fn a_deferred_decode_kernel_still_dispatches_to_the_task_runtime() {
    if crate::task_runtime::width() <= 1 {
        return;
    }
    let (n, k) = (6144usize, 4096usize);
    let mut result = vec![0.0f32; n];
    {
        let _deferred = DeferredDecodeGuard::enter(MIN_ROUTED_FAN_OUT_WIDTH);
        // Inside the guard: the deferred hint is the width both
        // `output_chunk_len` and the routing decision read, so evaluating
        // the precondition outside it would check a partition the fan-out
        // under test never uses.
        assert!(
            output_chunk_len(n, k) < n,
            "the partition policy declined to split {n}x{k}"
        );
        assert_routed_to_the_task_runtime(n, k);
        fan_out_until_dispatched("a deferred fan-out", || {
            parallel_output_rows(&mut result, k, |start, outputs| {
                for (offset, output) in outputs.iter_mut().enumerate() {
                    *output = (start + offset) as f32;
                }
            });
        });
    }
    for (index, value) in result.iter().enumerate() {
        assert_eq!(
            *value, index as f32,
            "row {index} was not written exactly once"
        );
    }
}

/// Deferring must reproduce the *grain* the installed pool would have used,
/// not just the executor choice.
///
/// `output_chunk_len` reads the current pool width directly, so if it were
/// left on `rayon::current_num_threads()` a deferred fan-out would
/// partition for whichever ambient pool happened to be current -- a
/// different chunk size, and at the boundary a serial-vs-parallel flip,
/// whenever the global pool is wider than the decode pool (no explicit
/// budget). Results would still be correct, because row sharding is
/// associative, but "routing is unchanged" would not be true.
#[test]
fn a_deferred_fan_out_partitions_for_the_pool_it_would_have_installed() {
    let (n, k) = (4096usize, 1024usize);

    let one_wide = {
        let _guard = DeferredDecodeGuard::enter(1);
        output_chunk_len(n, k)
    };
    assert_eq!(
        one_wide, n,
        "a deferred one-wide pool must not split the output at all"
    );

    // The hint must not outlive the guard.
    assert_eq!(
        output_chunk_len(n, k),
        {
            let _guard = DeferredDecodeGuard::enter(rayon::current_num_threads().max(1));
            output_chunk_len(n, k)
        },
        "with the hint equal to the ambient width the grain must be unchanged"
    );
    assert_eq!(deferred_decode_width(), None);
}

/// The SPMD decode pool is not a Rayon pool, so its fan-out grain must come
/// from its own worker count.
///
/// `output_chunk_len` reads `rayon::current_num_threads()`, which describes
/// an executor the SPMD pool never dispatches to. When the ambient pool is
/// narrower than the SPMD pool the shared rule collapses to "run it all
/// serially", and `dispatch_output_rows` then hands the whole projection to
/// the dispatcher thread while every SPMD worker sits spinning --
/// `RAYON_NUM_THREADS=1` cost 14.2x on the `qwen` int4 decode loop.
/// `output_chunk_len_for` takes the width as an argument so the partition
/// matches the executor that will actually run it.
#[test]
fn the_spmd_grain_is_independent_of_the_ambient_rayon_width() {
    let (n, k) = (4096usize, 1024usize);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("one-thread pool");

    let (ambient, explicit) = pool.install(|| {
        (
            output_chunk_len(n, k),
            output_chunk_len_for(rayon::current_num_threads().max(16), n, k),
        )
    });

    assert_eq!(
        ambient, n,
        "a one-wide ambient pool must not split the output -- this is the \
             value the SPMD pool used to read"
    );
    assert!(
        explicit < n,
        "a 16-wide SPMD pool must still split the output when the ambient \
             Rayon pool is one thread (got {explicit} for n = {n})"
    );
}

/// The width argument, not the ambient pool, is what moves the grain.
#[test]
fn output_chunk_len_for_matches_the_ambient_rule_at_the_ambient_width() {
    let (n, k) = (6144usize, 4096usize);
    assert_eq!(
        output_chunk_len(n, k),
        output_chunk_len_for(effective_fan_out_width(), n, k),
        "the ambient wrapper must be exactly the width-taking rule applied \
             to the ambient width"
    );
    assert_eq!(
        output_chunk_len_for(1, n, k),
        n,
        "one worker cannot split the output"
    );
    assert_eq!(
        output_chunk_len_for(0, n, k),
        n,
        "a zero width must degrade to serial, not divide by zero"
    );
    assert!(
        output_chunk_len_for(16, n, k) <= output_chunk_len_for(2, n, k),
        "more workers must not produce a coarser partition"
    );
}

/// The fallback half: work that genuinely routes to Rayon must still run,
/// and correctly, with the decode pool built on demand underneath it. A
/// deferred width below `MIN_ROUTED_FAN_OUT_WIDTH` is the `Wide` arm.
#[test]
fn a_deferred_wide_fan_out_runs_on_the_decode_pool() {
    let (n, k) = (6144usize, 4096usize);
    let mut result = vec![0.0f32; n];
    {
        let _deferred = DeferredDecodeGuard::enter(MIN_ROUTED_FAN_OUT_WIDTH - 1);
        // Partition against the deferred executor, not an ambient pool
        // which may intentionally have only one worker.
        assert!(output_chunk_len(n, k) < n);
        parallel_output_rows(&mut result, k, |start, outputs| {
            for (offset, output) in outputs.iter_mut().enumerate() {
                *output = (start + offset) as f32;
            }
        });
    }
    for (index, value) in result.iter().enumerate() {
        assert_eq!(
            *value, index as f32,
            "row {index} was not written exactly once"
        );
    }
}

/// Deferral must be invisible to results: the same fan-out, run installed
/// and deferred, has to produce identical output.
#[test]
fn deferring_the_decode_pool_does_not_change_results() {
    let (n, k) = (4096usize, 2048usize);
    let compute = |start: usize, outputs: &mut [f32]| {
        for (offset, output) in outputs.iter_mut().enumerate() {
            *output = ((start + offset) % 97) as f32;
        }
    };
    let mut installed = vec![0.0f32; n];
    parallel_output_rows(&mut installed, k, compute);

    let mut deferred = vec![0.0f32; n];
    {
        let _deferred = DeferredDecodeGuard::enter(MIN_ROUTED_FAN_OUT_WIDTH);
        parallel_output_rows(&mut deferred, k, compute);
    }
    assert_eq!(installed, deferred);
}

/// The flat fan-out must actually reach the task runtime, not fall back to
/// running inline: the whole point of routing it there is the ~5 us dispatch
/// to a resident worker instead of a 67-226 us Rayon park wake-up.
///
/// Routing reads `rayon::current_num_threads()`, and below
/// [`MIN_ROUTED_FAN_OUT_WIDTH`] the fan-out is *supposed* to stay on Rayon.
/// So on any host narrower than that -- every stock CI runner -- asserting a
/// dispatch asserts something policy never promised. Installing a pool of
/// exactly the routing width takes that early-out off the table.
///
/// It does not make the decision host-independent, though, and the comment
/// that used to claim it did was wrong in the same way as naming a route
/// without proving it. [`flat_fan_out`] reads *two* widths and the pool pins
/// only one: `lanes` is `task_runtime::width()`, which still reads the host,
/// so a 32-thread workstation returns at `wide <= lanes()` while a 4-vCPU
/// runner falls through to the `HOT_FAN_OUT_*` test. Same verdict at
/// `calls == 1`, different path -- which is why the route is asserted here
/// against both observed widths instead of being inferred from a counter.
#[test]
fn parallel_output_rows_dispatches_to_the_task_runtime() {
    if crate::task_runtime::width() <= 1 {
        return;
    }
    let (n, k) = (6144usize, 4096usize);
    let mut result = vec![0.0f32; n];
    let routing_width = rayon::ThreadPoolBuilder::new()
        .num_threads(MIN_ROUTED_FAN_OUT_WIDTH)
        .build()
        .expect("could not build a routing-width Rayon pool");
    routing_width.install(|| {
        // Inside the pool: `output_chunk_len` reads the same Rayon width the
        // routing decision does, so the precondition and the behaviour under
        // test have to be evaluated against the same one.
        assert!(
            output_chunk_len(n, k) < n,
            "the partition policy declined to split {n}x{k}, so this test \
                 cannot observe a dispatch"
        );
        assert_routed_to_the_task_runtime(n, k);
        fan_out_until_dispatched("the flat fan-out", || {
            parallel_output_rows(&mut result, k, |start, outputs| {
                for (offset, output) in outputs.iter_mut().enumerate() {
                    *output = (start + offset) as f32;
                }
            });
        });
    });
    for (index, value) in result.iter().enumerate() {
        assert_eq!(*value, index as f32, "output row {index} was not written");
    }
}

/// The regression the `calls` argument exists to prevent: a projection that
/// is issued once per token of a long prefill must stay on global Rayon,
/// because by then its workers never park and the runtime's physical-core
/// cap is a pure loss.
#[test]
fn flat_fan_out_sends_hot_repeated_fan_outs_to_the_wide_pool() {
    // The reference host: 16 physical cores, 32 logical, `--threads 32`.
    let (lanes, wide) = (16usize, 32usize);
    // llama3-8b MLP, `n * k`.
    let mlp = 14336 * 4096;
    // llama3-8b QKV, the largest fan-out that still prefers the runtime.
    let qkv = 6144 * 4096;

    for &calls in &[128usize, 512] {
        assert_eq!(
            flat_fan_out(mlp, calls, || lanes, wide),
            PrefillFanOut::Wide,
            "llama3_8b_mlp at {calls} calls measured 8-17% slower on the \
                 task runtime and must take the wide path"
        );
    }
    for &calls in &[1usize, 8] {
        assert_eq!(
            flat_fan_out(mlp, calls, || lanes, wide),
            PrefillFanOut::TaskRuntime,
            "llama3_8b_mlp at {calls} calls measured 1.5-2.5x faster on the \
                 task runtime"
        );
    }
    for &calls in &[1usize, 8, 128, 512] {
        assert_eq!(
            flat_fan_out(qkv, calls, || lanes, wide),
            PrefillFanOut::TaskRuntime,
            "llama3_8b_qkv at {calls} calls measured faster on the task \
                 runtime at every token count"
        );
    }
}

/// Whatever the work, a fan-out never leaves the runtime when the wide pool
/// is not actually wider than the runtime's lane count.
#[test]
fn flat_fan_out_ignores_a_wide_pool_that_is_not_wider() {
    for &(lanes, wide) in &[(16usize, 16usize), (32, 16), (24, 20)] {
        assert_eq!(
            flat_fan_out(usize::MAX, usize::MAX, || lanes, wide),
            PrefillFanOut::TaskRuntime,
            "{wide} Rayon threads is not wider than {lanes} lanes"
        );
    }
}

/// The narrow-width regression: below `MIN_ROUTED_FAN_OUT_WIDTH` there are
/// too few workers for their wake-ups to be worth moving the fan-out for,
/// and routing it anyway measured 0.81x at t=4 and 0.94x at t=8.
#[test]
fn flat_fan_out_leaves_narrow_fan_outs_where_they_are() {
    for &wide in &[1usize, 2, 4, 8, MIN_ROUTED_FAN_OUT_WIDTH - 1] {
        for &calls in &[1usize, 8, 512] {
            for &macs in &[3 << 20, 56 << 20] {
                assert_eq!(
                    flat_fan_out(macs, calls, || wide, wide),
                    PrefillFanOut::Wide,
                    "{wide} threads is too narrow to be worth re-homing a \
                         fan-out of {macs} MACs x {calls} calls"
                );
            }
        }
    }
    assert_eq!(
        flat_fan_out(
            3 << 20,
            1,
            || MIN_ROUTED_FAN_OUT_WIDTH,
            MIN_ROUTED_FAN_OUT_WIDTH
        ),
        PrefillFanOut::TaskRuntime,
        "the crossover measured between 8 and 16 threads, so 16 must route"
    );
}

/// Asking the task runtime for its width builds the pool, so a fan-out that
/// is going to stay on Rayon anyway must never ask. This is not a
/// micro-optimisation: routing was gated on width *after* the width was
/// read, and the resident workers that got spawned to answer the question
/// cost 6% of the geometric mean at t=4 and t=8 all by themselves, with
/// both arms otherwise running identical code.
#[test]
fn flat_fan_out_does_not_ask_for_a_width_it_will_not_use() {
    use std::cell::Cell;

    let asked = Cell::new(false);
    let lanes = || {
        asked.set(true);
        16
    };
    assert_eq!(
        flat_fan_out(56 << 20, 512, lanes, MIN_ROUTED_FAN_OUT_WIDTH - 1),
        PrefillFanOut::Wide
    );
    assert!(
        !asked.get(),
        "a fan-out below the routing width built the task pool to decide \
             not to use it"
    );

    let asked = Cell::new(false);
    let lanes = || {
        asked.set(true);
        16
    };
    flat_fan_out(56 << 20, 512, lanes, 32);
    assert!(
        asked.get(),
        "a fan-out at a routable width must consult the runtime's width"
    );
}

/// A single fan-out is a decode step, and a decode step is exactly the case
/// the task runtime was built for. No amount of per-call work moves it.
#[test]
fn flat_fan_out_keeps_one_shot_fan_outs_on_the_runtime() {
    assert_eq!(
        flat_fan_out(
            usize::MAX,
            1,
            || panic!("one-shot routing must not query or initialize native lanes"),
            32
        ),
        PrefillFanOut::TaskRuntime
    );
}

/// `parallel_output_rows` is the one-shot spelling: it must never pick the
/// wide path on width grounds, however large the projection it is handed.
#[test]
fn parallel_output_rows_is_the_one_shot_spelling() {
    assert_eq!(
        flat_fan_out(14336 * 4096, 1, || 16, 32),
        PrefillFanOut::TaskRuntime,
        "the `calls = 1` delegation must not reach the wide path"
    );
}

/// The wide path partitions the same output, so it owes the same coverage
/// guarantee as the task-runtime path.
#[test]
fn parallel_output_rows_repeated_covers_every_output_on_the_wide_path() {
    let _probe = lock_dispatch_probe();
    use std::sync::atomic::{AtomicU32, Ordering};

    let (n, k) = (4096usize, 1024usize);
    let mut result = vec![0.0f32; n];
    let writes: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    // `calls` at `HOT_FAN_OUT_CALLS`, so which executor this lands on
    // depends on the host's width and topology. Both must cover the output
    // exactly once, so the assertion holds either way.
    parallel_output_rows_repeated(&mut result, k, HOT_FAN_OUT_CALLS, |start, outputs| {
        for (offset, output) in outputs.iter_mut().enumerate() {
            writes[start + offset].fetch_add(1, Ordering::Relaxed);
            *output = (start + offset) as f32;
        }
    });

    for (index, (value, seen)) in result.iter().zip(writes.iter()).enumerate() {
        assert_eq!(
            seen.load(Ordering::Relaxed),
            1,
            "output {index} was written {} times, not once",
            seen.load(Ordering::Relaxed)
        );
        assert_eq!(
            *value, index as f32,
            "output {index} got the wrong `output_start`"
        );
    }
}

#[test]
fn budget_within_physical_cores_is_not_worth_warning_about() {
    assert_eq!(
        super::super::budget_beyond_physical_cores(16, Some(16)),
        None
    );
    assert_eq!(
        super::super::budget_beyond_physical_cores(8, Some(16)),
        None
    );
    assert_eq!(
        super::super::budget_beyond_physical_cores(1, Some(16)),
        None
    );
}

#[test]
fn budget_past_physical_cores_reports_the_core_count() {
    assert_eq!(
        super::super::budget_beyond_physical_cores(32, Some(16)),
        Some(16)
    );
    assert_eq!(
        super::super::budget_beyond_physical_cores(17, Some(16)),
        Some(16)
    );
}

/// An unknown topology is never an occasion to warn: the whole point of the
/// warning is that we know the request cannot pay for itself, and without a
/// core count we do not know that.
#[test]
fn unknown_topology_never_warns() {
    assert_eq!(super::super::budget_beyond_physical_cores(1024, None), None);
}

/// A zero core count means detection returned something meaningless rather
/// than a real single-core host, so it is treated as unknown.
#[test]
fn zero_physical_cores_is_treated_as_unknown() {
    assert_eq!(
        super::super::budget_beyond_physical_cores(32, Some(0)),
        None
    );
}

/// The int4 prefill GEBP crossover is size-aware: a weight that stays
/// L2-resident across rows keeps the column-blocked kernel ahead twice as
/// long, so it must not be handed the same row threshold as a weight that
/// streams from DRAM every row block.
#[cfg(target_arch = "x86_64")]
#[test]
fn int4_prefill_gebp_crossover_is_size_aware() {
    // qwen3-0.6B QKV: k=1024, n=2048+256+256 -> 1.0 MB packed.
    let small = 1024 * 2560 / 2;
    // llama3-8B QKV: k=4096, n=4096+1024+1024 -> 12.6 MB packed.
    let large = 4096 * 6144 / 2;
    assert!(small <= INT4_PREFILL_GEBP_L2_RESIDENT_BYTES);
    assert!(large > INT4_PREFILL_GEBP_L2_RESIDENT_BYTES);

    assert_eq!(
        int4_prefill_gebp_min_rows(small, 32),
        INT4_PREFILL_GEBP_MIN_ROWS_L2_RESIDENT,
        "an L2-resident weight measured its crossover at m=6"
    );
    assert_eq!(
        int4_prefill_gebp_min_rows(large, 32),
        INT4_PREFILL_GEBP_MIN_ROWS,
        "a DRAM-streaming weight measured its crossover at m=3"
    );
    // The resident threshold is the later one; swapping them would regress
    // the small shape by 1.37x at m=4.
    const {
        assert!(INT4_PREFILL_GEBP_MIN_ROWS < INT4_PREFILL_GEBP_MIN_ROWS_L2_RESIDENT);
    }
}

/// A 16-element block cannot enter either column-blocked kernel, so below
/// its crossover it falls to a scalar per-block dot on the narrow decode
/// pool rather than to a rival kernel. That is why its threshold is the
/// lowest of the three rather than, as the name once implied, a
/// conservative one.
#[cfg(target_arch = "x86_64")]
#[test]
fn int4_prefill_gebp_crossover_holds_for_blocks_the_row_kernels_reject() {
    let large = 4096 * 6144 / 2;
    let small = 1024 * 2560 / 2;
    for bytes in [small, large] {
        assert_eq!(
            int4_prefill_gebp_min_rows(bytes, 16),
            INT4_PREFILL_GEBP_MIN_ROWS_UNBLOCKED,
            "block_size=16 has no column-blocked kernel to hand off to"
        );
    }
    // Every block size the retune applies to is one those kernels accept.
    for block_size in [32usize, 64, 128, 256] {
        assert!(block_size.is_multiple_of(32));
        assert!(int4_prefill_gebp_min_rows(large, block_size) >= INT4_PREFILL_GEBP_MIN_ROWS);
    }
    // This gate is reachable at exactly one block size. `MatMulNBits`
    // rejects block sizes that are not a power of two `>= 16`, and 16 is
    // the only such size that is not a multiple of 32. If that validation
    // ever widens, the decode-loop measurement behind the value below
    // covers block 16 only and has to be re-run for whatever else arrives.
    for block_size in [16usize, 32, 64, 128, 256, 512] {
        let unblocked = int4_prefill_gebp_min_rows(large, block_size)
            == INT4_PREFILL_GEBP_MIN_ROWS_UNBLOCKED
            && !block_size.is_multiple_of(32);
        assert_eq!(
            unblocked,
            block_size == 16,
            "block_size={block_size}: the unblocked gate must name only 16"
        );
    }
    // Decode is included deliberately: measured 3.2x-4.1x faster than the
    // scalar per-block dot it replaces, growing with session count. Raising
    // this back above 1 is a decode routing change and needs a decode-loop
    // measurement (`int4_decode_loop_ab`), not the prefill sweep.
    const {
        assert!(INT4_PREFILL_GEBP_MIN_ROWS_UNBLOCKED == 1);
    }
}
