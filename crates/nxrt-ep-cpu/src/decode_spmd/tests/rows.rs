use super::*;

#[test]
fn dispatch_output_rows_matches_flat_computation() {
    let pool = two_group_pool();
    let n = 101usize;
    let compute = |output_start: usize, outputs: &mut [f32]| {
        for (offset, out) in outputs.iter_mut().enumerate() {
            *out = (output_start + offset) as f32 * 2.5 - 3.0;
        }
    };
    let mut sharded = vec![0.0f32; n];
    pool.dispatch_rows_across_workers(&mut sharded, &|_, start, output| compute(start, output));
    let mut flat = vec![0.0f32; n];
    compute(0, &mut flat);
    assert_eq!(sharded, flat);
}

#[test]
fn work_stealing_dispatch_output_rows_matches_flat_computation() {
    let pool = single_group_pool_with_schedule(4, DecodeSchedule::Steal);
    let n = 2048usize;
    let compute = |output_start: usize, outputs: &mut [f32]| {
        for (offset, out) in outputs.iter_mut().enumerate() {
            let row = output_start + offset;
            *out = row as f32 * 1.25 - 7.0;
        }
    };
    let mut sharded = vec![0.0f32; n];
    pool.dispatch_output_rows(&mut sharded, 1024, &compute);
    let mut flat = vec![0.0f32; n];
    compute(0, &mut flat);
    assert_eq!(sharded, flat);
}

#[test]
fn dispatch_preserves_per_row_reduction_bit_for_bit() {
    // Mirror the real GEMV: each output row is a full-K f32 dot product. Row
    // sharding must not reorder the per-row accumulation, so the SPMD result
    // must be *byte-for-byte* identical to a single-threaded reference (this
    // is the parity invariant the greedy-token equality relies on).
    let pool = two_group_pool();
    let n = 257usize;
    let k = 320usize;
    // Deterministic pseudo-random-ish weights/activation, mixed signs/scales.
    let activation: Vec<f32> = (0..k)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.031_25)
        .collect();
    let weight = |row: usize, col: usize| -> f32 {
        (((row * 131 + col * 17) % 251) as f32 - 125.0) * 0.007_812_5
    };
    let compute = |output_start: usize, outputs: &mut [f32]| {
        for (offset, out) in outputs.iter_mut().enumerate() {
            let row = output_start + offset;
            let mut acc = 0.0f32;
            for (col, &a) in activation.iter().enumerate() {
                acc += a * weight(row, col);
            }
            *out = acc;
        }
    };
    let mut sharded = vec![0.0f32; n];
    pool.dispatch_rows_across_workers(&mut sharded, &|_, start, output| compute(start, output));
    let mut reference = vec![0.0f32; n];
    compute(0, &mut reference);
    assert_eq!(
        sharded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "row-sharded dispatch must be bit-identical to the serial reference"
    );
}

/// A decode op issued after [`SpmdDecodePools::shutdown`] must not hang.
///
/// What this falsifies is silent and permanent rather than loud: `wait` has
/// no timeout and no shutdown check, so publishing an op to a worker set
/// that has already been joined leaves the dispatcher parked on
/// `completion_sense` forever -- at zero CPU, with an empty stack in every
/// sampling profiler, and no diagnostic anywhere. It is exactly the shape
/// that reads as "the process wedged" and never as "the pool was torn down".
///
/// Two structural choices, both load-bearing:
///
/// * the dispatch runs on its **own thread** behind a `recv_timeout`,
///   because under the defect a direct call would hang the entire test
///   binary instead of failing it -- the timeout *is* the assertion;
/// * the pool is built **inside** that thread, so if it never returns
///   nothing it borrows outlives this frame.
///
/// The live dispatch before the shutdown is a positive control: without it a
/// pool that never dispatched at all would pass.
///
/// Mutation-checked: deleting the `shared.shutdown` check in
/// [`SpmdDecodePools::dispatch`] makes this time out, and no other test in
/// this module fails. Note precisely what that kill does and does not show
/// -- the panic aborts the loop at the *first* width, so the mutation
/// demonstrates the hang at width 2 only. Widths 3 and 4 are exercised by
/// the passing run, not by the kill. The three are structurally identical
/// (`single_group_pool` builds no dispatcher shard, so
/// `node_thread_counts == [width]` in every arm), so this is a limit on the
/// evidence rather than a suspected difference between them.
///
/// The one-shot warning `report_dispatch_after_shutdown` emits is expected
/// output of this test and escapes libtest's capture, because it is printed
/// from the spawned thread rather than the test's own. A single such line
/// per binary run is the fix working, not a leak.
#[test]
fn a_dispatch_after_shutdown_runs_inline_instead_of_hanging() {
    for width in [2usize, 3, 4] {
        let (tx, rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let pool = single_group_pool(width);
            let n = 4096usize;
            let compute = |output_start: usize, outputs: &mut [f32]| {
                for (offset, out) in outputs.iter_mut().enumerate() {
                    *out = (output_start + offset) as f32 * 0.5 - 1.0;
                }
            };
            let mut live = vec![0.0f32; n];
            pool.dispatch_rows_across_workers(&mut live, &|_, start, output| {
                compute(start, output)
            });
            let before = pool.counters();
            pool.shutdown();
            let mut after = vec![0.0f32; n];
            pool.dispatch_rows_across_workers(&mut after, &|_, start, output| {
                compute(start, output)
            });
            let _ = tx.send((live, after, before, pool.counters()));
        });
        let (live, after, before, counters) = rx
            .recv_timeout(Duration::from_secs(30))
            .unwrap_or_else(|_| {
                panic!(
                    "width {width}: a dispatch issued after shutdown never returned; the \
                         pool published an op to workers that had already been joined"
                )
            });
        let mut reference = vec![0.0f32; live.len()];
        for (row, out) in reference.iter_mut().enumerate() {
            *out = row as f32 * 0.5 - 1.0;
        }
        assert_eq!(
            live, reference,
            "width {width}: the live control dispatch did not compute the shards"
        );
        assert_eq!(
            after, reference,
            "width {width}: the post-shutdown inline dispatch must compute exactly what \
                 the worker set would have"
        );
        assert_eq!(
            before.dispatches, 1,
            "width {width}: the control must have gone through the barrier, not inline"
        );
        assert_eq!(
            before.post_shutdown_dispatches, 0,
            "width {width}: nothing was shut down yet"
        );
        assert_eq!(
            counters.dispatches, 1,
            "width {width}: the post-shutdown op must not have been published"
        );
        assert_eq!(
            counters.post_shutdown_dispatches, 1,
            "width {width}: the post-shutdown op must be counted apart from a contended \
                 inline dispatch"
        );
        assert_eq!(
            counters.inline_dispatches, before.inline_dispatches,
            "width {width}: a dead pool is not a contended slot and must not be counted \
                 as one"
        );
    }
}

/// `shutdown` is idempotent, and a dispatch after the *second* call behaves
/// the same as after the first.
///
/// The second `shutdown` returns early on the drained join handles, before
/// it ever reaches `begin_shutdown` -- so this checks that the stop flag the
/// dispatch reads was left set by the first call rather than re-established
/// by the second. A `Drop` impl calling `shutdown` after an explicit
/// [`shutdown_pools`] takes exactly this path.
#[test]
fn a_second_shutdown_leaves_the_dispatch_backstop_in_place() {
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let pool = single_group_pool(3);
        let mut warm = vec![0.0f32; 256];
        let compute = |output_start: usize, outputs: &mut [f32]| {
            for (offset, out) in outputs.iter_mut().enumerate() {
                *out = (output_start + offset) as f32;
            }
        };
        pool.dispatch_rows_across_workers(&mut warm, &|_, start, output| compute(start, output));
        pool.shutdown();
        pool.shutdown();
        let mut after = vec![0.0f32; 256];
        pool.dispatch_rows_across_workers(&mut after, &|_, start, output| compute(start, output));
        let _ = tx.send((after, pool.counters()));
    });
    let (after, counters) = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("a dispatch after a repeated shutdown never returned");
    let reference: Vec<f32> = (0..256).map(|row| row as f32).collect();
    assert_eq!(after, reference);
    assert_eq!(counters.post_shutdown_dispatches, 1);
}

#[test]
fn dispatch_output_row_blocks_matches_flat_computation() {
    // Fixed-width row blocks (mirrors GroupQueryAttention's per-head output
    // rows): every `row_len`-element row is computed whole on one worker, so
    // the sharded result must equal the single-threaded reference row-for-row
    // and bit-for-bit (rows are independent).
    for (num_rows, row_len) in [
        (28usize, 128usize),
        (3, 128),
        (1, 64),
        (5, 3),
        (37, 1),
        (0, 8),
    ] {
        let pool = two_group_pool();
        let compute = |row_index: usize, row: &mut [f32]| {
            for (offset, out) in row.iter_mut().enumerate() {
                // Order-sensitive accumulation to catch any row reordering.
                let mut acc = 0.0f32;
                for step in 0..=offset {
                    acc += (row_index * 7 + step) as f32 * 0.015_625 - 1.0;
                }
                *out = acc;
            }
        };
        let mut sharded = vec![0.0f32; num_rows * row_len];
        pool.dispatch_output_row_blocks(&mut sharded, row_len, num_rows, &compute);
        let mut reference = vec![0.0f32; num_rows * row_len];
        for row in 0..num_rows {
            compute(row, &mut reference[row * row_len..(row + 1) * row_len]);
        }
        assert_eq!(
            sharded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "row-block dispatch must be bit-identical to the serial reference \
                 (num_rows={num_rows}, row_len={row_len})"
        );
    }
}

#[test]
fn dispatch_is_reusable_across_many_ops() {
    // Exercises the barrier repeatedly: every worker must re-arm and the
    // dispatcher must observe completion each time (regression guard for
    // the sequence/pending protocol).
    let pool = single_group_pool(4);
    for round in 0..200usize {
        let n = 53usize;
        let compute = move |output_start: usize, outputs: &mut [f32]| {
            for (offset, out) in outputs.iter_mut().enumerate() {
                *out = (round * 1000 + output_start + offset) as f32;
            }
        };
        let mut got = vec![0.0f32; n];
        pool.dispatch_rows_across_workers(&mut got, &|_, start, output| compute(start, output));
        let mut want = vec![0.0f32; n];
        compute(0, &mut want);
        assert_eq!(got, want, "round {round}");
    }
}

#[test]
fn build_then_immediate_dispatch_never_hangs() {
    // Regression guard: a dispatch issued right after `build` must not race
    // a not-yet-started worker (which would hang the barrier). Rebuild a
    // fresh pool and dispatch across all workers immediately, many times.
    for _ in 0..40usize {
        let pool = single_group_pool(6);
        let n = 61usize;
        let compute = |output_start: usize, outputs: &mut [f32]| {
            for (offset, out) in outputs.iter_mut().enumerate() {
                *out = (output_start + offset) as f32;
            }
        };
        let mut got = vec![-1.0f32; n];
        pool.dispatch_rows_across_workers(&mut got, &|_, start, output| compute(start, output));
        let mut want = vec![0.0f32; n];
        compute(0, &mut want);
        assert_eq!(got, want);
    }
}

#[test]
fn place_rows_preserves_bytes() {
    let pool = two_group_pool();
    let n = 7usize;
    let stride = 4usize;
    let src: Vec<u8> = (0..(n * stride) as u8).collect();
    assert_eq!(pool.place_rows(&src, n), src);

    let scales: Vec<f32> = (0..n).map(|row| row as f32 * 0.5).collect();
    assert_eq!(pool.place_rows(&scales, n), scales);
}

#[test]
fn tiny_ops_run_serially_but_correctly() {
    // Below the parallelization threshold the op runs on the dispatcher;
    // the result must still be correct.
    let pool = single_group_pool(8);
    let n = 3usize;
    let compute = |output_start: usize, outputs: &mut [f32]| {
        for (offset, out) in outputs.iter_mut().enumerate() {
            *out = (output_start + offset) as f32;
        }
    };
    let mut got = vec![0.0f32; n];
    pool.dispatch_output_rows(&mut got, 4096, &compute);
    assert_eq!(got, vec![0.0, 1.0, 2.0]);
}

#[test]
fn panicking_worker_poison_is_reported_without_hanging() {
    let pool = single_group_pool(4);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.dispatch(&|worker| {
            assert_ne!(worker, 2, "intentional SPMD worker panic");
        });
    }));
    let panic = result.expect_err("dispatcher must report a worker panic");
    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        message.contains("persistent SPMD decode worker 2 panicked")
            && message.contains("pool is poisoned"),
        "unexpected dispatcher diagnostic: {message}"
    );
}

/// The last-arrival identity survives a worker panic.
///
/// Every shard panics, so whichever worker retires last does so through
/// `WorkerCompletion::drop` rather than `complete`. If only the happy path
/// counted, the sum would be zero here and the documented identity would
/// hold "except when a worker panicked" -- an exception a harness
/// subtracting two snapshots has no way to learn about. Making every shard
/// panic is what removes the timing dependence: it does not matter which
/// worker is last, only that the last one took the unwind path.
#[test]
fn a_panicking_last_arriver_is_still_counted() {
    let pool = single_group_pool(4);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.dispatch(&|worker| panic!("intentional SPMD worker panic on {worker}"));
    }));
    assert!(result.is_err(), "the dispatcher must report the poison");

    let profiles = pool.worker_profiles();
    let total: u64 = profiles.iter().map(|p| p.last_arrivals).sum();
    assert_eq!(
        total,
        1,
        "the one dispatch must have exactly one last arriver even though it \
             unwound, got {:?}",
        profiles.iter().map(|p| p.last_arrivals).collect::<Vec<_>>()
    );
}

#[test]
fn persistence_mode_parses_env_values() {
    // Mode parsing (pool is the default): unset -> On (pool), `0` -> Off
    // (flat path), `1` -> On (pool), `auto` -> Adaptive (calibrated).
    // Whitespace is trimmed; unrecognized values map to On (the pool default).
    assert_eq!(persistence_mode_from_raw(None), PersistenceMode::On);
    assert_eq!(persistence_mode_from_raw(Some("")), PersistenceMode::On);
    assert_eq!(persistence_mode_from_raw(Some("   ")), PersistenceMode::On);
    assert_eq!(persistence_mode_from_raw(Some("0")), PersistenceMode::Off);
    assert_eq!(persistence_mode_from_raw(Some(" 0 ")), PersistenceMode::Off);
    assert_eq!(persistence_mode_from_raw(Some("1")), PersistenceMode::On);
    assert_eq!(persistence_mode_from_raw(Some(" 1 ")), PersistenceMode::On);
    // `auto` (case-insensitive) enables load-adaptive calibration.
    assert_eq!(
        persistence_mode_from_raw(Some("auto")),
        PersistenceMode::Adaptive
    );
    assert_eq!(
        persistence_mode_from_raw(Some(" Auto ")),
        PersistenceMode::Adaptive
    );
    assert_eq!(
        persistence_mode_from_raw(Some("AUTO")),
        PersistenceMode::Adaptive
    );
    // Unknown values map to On (pool), never a surprise flat path.
    assert_eq!(persistence_mode_from_raw(Some("true")), PersistenceMode::On);
    assert_eq!(persistence_mode_from_raw(Some("2")), PersistenceMode::On);

    // The pool is BUILT for `On` (default/`=1`) and `Adaptive` (`=auto`);
    // only `Off` (`=0`) skips building. On is forced (no calibration).
    assert!(pool_mode_builds(persistence_mode_from_raw(Some("1"))));
    assert!(pool_mode_builds(persistence_mode_from_raw(None)));
    assert!(pool_mode_builds(persistence_mode_from_raw(Some("auto"))));
    assert!(!pool_mode_builds(persistence_mode_from_raw(Some("0"))));
    assert!(pool_mode_forces(persistence_mode_from_raw(Some("1"))));
    assert!(pool_mode_forces(persistence_mode_from_raw(None)));
    assert!(!pool_mode_forces(persistence_mode_from_raw(Some("auto"))));
}

#[test]
fn default_selects_pool_without_probing() {
    // The default (unset) must deterministically select the pool with no
    // calibration — the core guarantee of the opt-in adaptive design.
    let mode = persistence_mode_from_raw(None);
    assert_eq!(mode, PersistenceMode::On, "default must be On (pool)");
    assert!(
        pool_mode_forces(mode),
        "default must force the pool (no calibration)"
    );
    assert!(pool_mode_builds(mode), "default must build the pool");
}

#[test]
fn adaptive_flag_enables_calibration() {
    // `=auto` must enable adaptive calibration: build the pool but do NOT
    // force it — the calibrator decides.
    let mode = persistence_mode_from_raw(Some("auto"));
    assert_eq!(mode, PersistenceMode::Adaptive);
    assert!(
        pool_mode_builds(mode),
        "adaptive must build the pool for calibration"
    );
    assert!(
        !pool_mode_forces(mode),
        "adaptive must NOT force the pool — the calibrator picks"
    );
}

#[test]
fn on_and_adaptive_build_the_pool_but_only_on_dispatches_unconditionally() {
    // The pool is built for `On` (the default) and `Adaptive` (`=auto`);
    // `Off` (`=0`) never builds it. `On` always dispatches (no calibration);
    // `Adaptive` lets the calibrator pick.
    assert!(pool_mode_builds(PersistenceMode::On));
    assert!(pool_mode_builds(PersistenceMode::Adaptive));
    assert!(!pool_mode_builds(PersistenceMode::Off));

    assert!(pool_mode_forces(PersistenceMode::On));
    assert!(!pool_mode_forces(PersistenceMode::Adaptive));
    assert!(!pool_mode_forces(PersistenceMode::Off));

    // The default env value (unset) maps to On: built, forced, not calibrated.
    assert!(pool_mode_builds(persistence_mode_from_raw(None)));
    assert!(pool_mode_forces(persistence_mode_from_raw(None)));
    assert!(!pool_mode_builds(persistence_mode_from_raw(Some("0"))));
    assert!(pool_mode_builds(persistence_mode_from_raw(Some("2"))));
    assert!(pool_mode_forces(persistence_mode_from_raw(Some("1"))));
}

#[test]
fn calibrator_defaults_to_flat_before_any_measurement() {
    // The no-regression baseline: a fresh calibrator's committed path is the
    // flat path, so a host that never lets the pool win runs exactly today's
    // flat decode path.
    let calib = Calibrator::new();
    assert_eq!(calib.committed, AutoPath::Flat);
}

#[test]
fn calibrator_probe_measures_flat_block_before_pool_block() {
    // Warmup runs on the pool (node-local placement), then the flat block is
    // measured first (pool quiesced), then the pool block -- never interleaved,
    // so a hot pool step cannot pollute a flat measurement.
    let mut calib = Calibrator::new();
    for _ in 0..CALIB_WARMUP_STEPS {
        assert_eq!(calib.choose(), AutoPath::Pool);
        assert_eq!(calib.phase, CalibPhase::Warmup);
        calib.record(AutoPath::Pool, 1_000);
    }
    assert_eq!(calib.phase, CalibPhase::ProbeFlat);
    // The whole flat block chooses Flat.
    while calib.phase == CalibPhase::ProbeFlat {
        assert_eq!(calib.choose(), AutoPath::Flat);
        calib.record(AutoPath::Flat, 100);
    }
    assert_eq!(calib.phase, CalibPhase::ProbePool);
    // The whole pool block chooses Pool.
    while calib.phase == CalibPhase::ProbePool {
        assert_eq!(calib.choose(), AutoPath::Pool);
        calib.record(AutoPath::Pool, 100);
    }
    assert_eq!(calib.phase, CalibPhase::Committed);
}

#[test]
fn calibrator_probe_discards_the_transition_sample() {
    // The first sample of each block is discarded so the other path's
    // winding-down threads do not pollute it: only CALIB_PROBE_SAMPLES land.
    let mut calib = Calibrator::new();
    for _ in 0..CALIB_WARMUP_STEPS {
        calib.record(AutoPath::Pool, 1);
    }
    assert_eq!(calib.phase, CalibPhase::ProbeFlat);
    assert_eq!(calib.discard_left, CALIB_PROBE_DISCARD);
    while calib.phase == CalibPhase::ProbeFlat {
        calib.record(AutoPath::Flat, 100);
    }
    assert_eq!(calib.flat_ns.len(), CALIB_PROBE_SAMPLES);
}

#[test]
fn calibrator_commits_pool_only_when_clearly_faster() {
    // Pool 20% faster than flat clears the 8% hysteresis margin -> adopt pool.
    let calib = run_one_probe(80, 100);
    assert_eq!(calib.phase, CalibPhase::Committed);
    assert_eq!(calib.committed, AutoPath::Pool);
    assert_eq!(calib.choose(), AutoPath::Pool);
}

#[test]
fn calibrator_stays_flat_when_pool_slower_simulating_contention() {
    // Regression guard: under (simulated) co-tenant load the spinning pool is
    // slower, so its median probe time loses and the flat path stays
    // committed -- decode behaves exactly like today's flat path. This is the
    // property that makes "never regress under load" a measured guarantee.
    let calib = run_one_probe(200, 100);
    assert_eq!(calib.committed, AutoPath::Flat);
    assert_eq!(calib.choose(), AutoPath::Flat);
}

#[test]
fn calibrator_stays_flat_within_the_hysteresis_margin() {
    // Pool only ~5% faster (< 8% margin): not worth switching, avoids flapping
    // and keeps the safe flat default.
    let calib = run_one_probe(95, 100);
    assert_eq!(calib.committed, AutoPath::Flat);
}

#[test]
fn calibrator_stays_committed_permanently_after_initial_probe() {
    // Adopt the pool on a quiet probe, then verify the path stays frozen
    // indefinitely — no re-probe, no mid-generation switching.
    let mut calib = run_one_probe(80, 100);
    assert_eq!(calib.committed, AutoPath::Pool);
    // Feed many more steps than the old CALIB_RECAL_PERIOD (600):
    // the path must never leave Committed.
    for _ in 0..2000 {
        assert_eq!(calib.choose(), AutoPath::Pool);
        calib.record(AutoPath::Pool, 80);
        assert_eq!(calib.phase, CalibPhase::Committed);
    }
}

#[test]
fn calibrator_probe_median_rejects_a_single_load_spike() {
    // The pool is genuinely faster (median 80) but one probe sample spikes
    // under a transient stall; the median ignores the outlier and still adopts
    // the pool, so a single blip does not cost the win.
    let mut calib = Calibrator::new();
    for _ in 0..CALIB_WARMUP_STEPS {
        calib.record(AutoPath::Pool, 80);
    }
    // Flat block: all 100.
    while calib.phase == CalibPhase::ProbeFlat {
        calib.record(AutoPath::Flat, 100);
    }
    // Pool block: mostly fast with one spike; the (discarded) transition
    // sample plus four 80s and one huge spike keep the median at 80.
    let mut pool_samples = [80u64, 80, 80, 80, 80, 100_000].into_iter();
    while calib.phase == CalibPhase::ProbePool {
        calib.record(AutoPath::Pool, pool_samples.next().unwrap_or(80));
    }
    assert_eq!(calib.committed, AutoPath::Pool);
}

#[test]
fn block_contended_flags_a_nonuniform_block_only() {
    // Uniformly fast (idle) or uniformly slow (sustained load) blocks have a
    // tiny fast-half spread and are NOT flagged; a burst that inflates some
    // samples above the min pushes (median - min)/median over the threshold.
    assert!(!block_contended(100, &[100, 100, 100, 100, 100]));
    assert!(!block_contended(300, &[300, 300, 300, 300, 300])); // sustained load
    assert!(!block_contended(100, &[100, 100, 100, 100, 100_000])); // lone high outlier
    assert!(block_contended(420, &[300, 300, 420, 420, 420])); // 28% spread
    // Empty / single-sample blocks have no spread to measure.
    assert!(!block_contended(u64::MAX, &[]));
    assert!(!block_contended(50, &[50]));
}

#[test]
fn calibrator_reprobes_a_burst_contaminated_pool_block_instead_of_committing() {
    // The observed failure: a transient co-tenant burst lands on part of the
    // pool block, inflating its median above the pool's true (fast) cost. The
    // calibrator must NOT lock in a decision from that block -- it re-probes.
    let mut calib = probe_once(100, &[300, 300, 420, 420, 420]);
    assert_eq!(
        calib.phase,
        CalibPhase::ProbeFlat,
        "must re-probe, not commit"
    );
    assert_eq!(calib.reprobes_left, CALIB_MAX_REPROBES - 1);
    // A clean re-probe now measures the pool as genuinely faster and adopts it,
    // recovering the throughput the poisoned probe would have thrown away.
    drive_to_commit(&mut calib, 80, 100);
    assert_eq!(calib.committed, AutoPath::Pool);
}

#[test]
fn calibrator_commits_flat_under_uniform_sustained_load_without_reprobing() {
    // No-regression guarantee: genuine sustained load makes every pool step
    // uniformly slow (low spread), so the block is NOT treated as a burst -- the
    // calibrator commits flat immediately, exactly as before this robustness
    // change. Sustained load can never be misread as a transient burst.
    let calib = probe_once(100, &[300, 300, 300, 300, 300]);
    assert_eq!(calib.phase, CalibPhase::Committed);
    assert_eq!(calib.committed, AutoPath::Flat);
    assert_eq!(
        calib.reprobes_left, CALIB_MAX_REPROBES,
        "no re-probe was spent"
    );
}

#[test]
fn calibrator_reprobe_budget_is_bounded_and_then_commits() {
    // A pathologically noisy host that never yields a clean probe must still
    // commit within CALIB_MAX_REPROBES re-probes (here on the median, which is
    // pool-slow -> flat), so re-probing can never loop or stall decode.
    let mut calib = Calibrator::new();
    for _ in 0..CALIB_WARMUP_STEPS {
        calib.record(AutoPath::Pool, 1_000);
    }
    let mut reprobes = 0u32;
    // Keep feeding contended blocks; count the re-probes until it commits.
    for _ in 0..(CALIB_MAX_REPROBES + 5) {
        while calib.phase == CalibPhase::ProbeFlat {
            calib.record(AutoPath::Flat, 100);
        }
        let mut feed = [9_999u64, 300, 300, 420, 420, 420].into_iter();
        while calib.phase == CalibPhase::ProbePool {
            calib.record(AutoPath::Pool, feed.next().unwrap_or(420));
        }
        if calib.phase == CalibPhase::Committed {
            break;
        }
        reprobes += 1;
    }
    assert_eq!(calib.phase, CalibPhase::Committed);
    assert_eq!(reprobes, CALIB_MAX_REPROBES);
    assert_eq!(calib.committed, AutoPath::Flat);
}

#[test]
fn median_ns_picks_the_middle_and_guards_empty() {
    assert_eq!(median_ns(&mut []), u64::MAX);
    assert_eq!(median_ns(&mut [5]), 5);
    assert_eq!(median_ns(&mut [30, 10, 20]), 20);
    assert_eq!(median_ns(&mut [10, 40, 20, 30]), 30);
}
