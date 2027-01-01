use super::*;

/// A worker that never announces must fail the build loudly, not spin.
///
/// This is the defect that cost a shared host 5h40m: the barrier waited on
/// a condition that had become unsatisfiable, and did it by spinning, so it
/// held ~18 cores' worth of occupancy indefinitely while looking exactly
/// like a long-running job. A hang that burns the machine is strictly worse
/// than one that blocks, because nothing distinguishes it from work.
///
/// Both knobs are thread-local and `catch_unwind` keeps the build on this
/// thread, so the fault reaches this pool and no other. An earlier global
/// version of this test injected a worker panic into whichever unrelated
/// pool happened to be building concurrently.
#[test]
fn a_worker_that_never_announces_fails_the_build_instead_of_spinning() {
    fails_loud_rather_than_hanging(
        "build_with_schedule, with a worker that never announces",
        Duration::from_secs(30),
        || {
            POOL_READY_TIMEOUT_MS.with(|slot| slot.set(250));
            FAIL_WORKER_BEFORE_READY.with(|slot| slot.set(1));
            // The injected worker panic is expected; keep it off the test log.
            let previous = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));

            let outcome = std::panic::catch_unwind(|| {
                SpmdDecodePools::build_with_schedule(
                    &[NodeShard {
                        index: 0,
                        cpus: Vec::new(),
                        workers: 3,
                    }],
                    DecodeSchedule::Fixed,
                    false,
                )
            });

            std::panic::set_hook(previous);
            FAIL_WORKER_BEFORE_READY.with(|slot| slot.set(usize::MAX));
            POOL_READY_TIMEOUT_MS.with(|slot| slot.set(0));

            let panic = outcome.err().expect(
                "a pool missing a worker cannot be built; the barrier must not report success",
            );
            let message = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            assert!(
                message.contains("never became ready"),
                "the build must say why it gave up, got: {message}"
            );
            assert!(
                message.contains("2 of 3"),
                "the diagnostic must report how many workers did arrive, got: {message}"
            );
        },
    );
}

/// The backstop must not fire on a pool that is merely slow to start.
///
/// A liveness guard that trips under load is worse than none: it converts a
/// scheduling hiccup into a crash, which is why the production deadline is
/// far beyond any real startup rather than tuned close to it.
///
/// The injected delay is what makes this an assertion rather than a
/// tautology. Real workers announce within the spin budget, so the barrier
/// never reaches its clock check and the deadline is never consulted -- a
/// version of this test without the delay passes just as happily with a 1ms
/// timeout as with 120s, and so proves nothing about the deadline at all.
/// Delaying every worker past the spin budget forces the barrier onto the
/// yield/clock path with the deadline genuinely in play, which is the only
/// arrangement in which "slow is not the same as broken" can be tested.
#[test]
fn a_healthy_pool_never_trips_the_readiness_backstop() {
    fails_loud_rather_than_hanging(
        "build_with_schedule, on a healthy but slow-starting pool",
        Duration::from_secs(60),
        || {
            // Structurally true rather than checked, now that the body runs on a
            // fresh harness thread where every knob is at its default: this cannot
            // fail as written. It is kept as a tripwire for the one refactor that
            // would matter -- hoisting the body back onto a reused libtest thread,
            // where a sibling test's leftover knob could arm a fault here. Read it
            // as a guard against that change, not as live coverage.
            assert_eq!(
                FAIL_WORKER_BEFORE_READY.with(Cell::get),
                usize::MAX,
                "no fault may be injected on the thread building a healthy pool"
            );
            const DELAY_MS: u64 = 300;
            const DEADLINE_MS: u64 = 5_000;
            POOL_READY_TIMEOUT_MS.with(|slot| slot.set(DEADLINE_MS));
            DELAY_WORKER_BEFORE_READY_MS.with(|slot| slot.set(DELAY_MS));

            let started = Instant::now();
            let pools = SpmdDecodePools::build_with_schedule(
                &[NodeShard {
                    index: 0,
                    cpus: Vec::new(),
                    workers: 4,
                }],
                DecodeSchedule::Fixed,
                false,
            );
            let elapsed = started.elapsed();
            DELAY_WORKER_BEFORE_READY_MS.with(|slot| slot.set(0));
            POOL_READY_TIMEOUT_MS.with(|slot| slot.set(0));

            assert_eq!(pools.total_workers(), 4);
            // Proves the barrier actually waited rather than exiting on the fast
            // path: without this, a build that never consulted the deadline would
            // satisfy the test and the deadline logic would go unexercised.
            assert!(
                elapsed >= Duration::from_millis(DELAY_MS),
                "the barrier returned in {elapsed:?}, before the injected {DELAY_MS}ms \
             delay could have elapsed, so it never reached the deadline path"
            );
            pools.shutdown();
        },
    );
}

/// A worker that never leaves must be abandoned, not joined forever.
///
/// This is #2123, and it is the readiness barrier's defect (#2027) at the
/// other end of the pool's life. `shutdown` ended in `handle.join()` per
/// worker, and `join` has no timeout, so one worker that never returned
/// hung teardown permanently -- with the pool's *other* workers still
/// spinning out their blocktime window, so the process pinned cores and
/// never exited. As with the barrier, the failure presents as a busy
/// machine rather than as a fault, which is what makes it expensive: a
/// deadlock announces itself, a hang that burns cores looks like work.
///
/// The wedge is injected inside `worker_loop` while `ExitCount` is still
/// alive, so the worker is in the exact state a `join` cannot distinguish
/// from a slow exit: still running, not yet counted out. Wedging *after*
/// the count would prove nothing -- teardown would see its target reached
/// and join a live thread, which no production path does.
///
/// Both assertions are load-bearing and neither implies the other. The
/// elapsed bound alone would pass on an implementation that joined
/// successfully because the wedge never fired; the abandoned count alone
/// would pass on one that reported correctly after hanging for an hour.
#[test]
fn a_worker_that_never_exits_is_abandoned_instead_of_hanging_shutdown() {
    fails_loud_rather_than_hanging(
        "shutdown, with a worker wedged before it can be counted out",
        Duration::from_secs(30),
        || {
            const WEDGED: usize = 1;
            // Releases the wedge on *every* exit from this test, including a failed
            // assertion. Released inline, an assertion that fires before the
            // release leaves the injected worker sleeping in the pool for the life
            // of the test process -- a test whose failure mode is a leaked thread
            // teaches the wrong lesson about leaked threads.
            struct ReleaseWedge;
            impl Drop for ReleaseWedge {
                fn drop(&mut self) {
                    WEDGED_WORKER_RELEASED.store(true, Ordering::Release);
                    WEDGE_WORKER_AT_SHUTDOWN.with(|slot| slot.set(usize::MAX));
                    SHUTDOWN_JOIN_TIMEOUT_MS.with(|slot| slot.set(0));
                }
            }
            WEDGED_WORKER_RELEASED.store(false, Ordering::Release);
            WEDGE_WORKER_AT_SHUTDOWN.with(|slot| slot.set(WEDGED));
            // Far above any plausible deschedule of a *healthy* sibling on a
            // contended host, and far below the harness bound below. At 250ms a
            // sibling starved past the deadline would be abandoned too, and while
            // that direction only produces a false red, the same tightness lets a
            // future broken wedge relay be masked by a coincidentally slow sibling
            // that keeps the count at 1.
            SHUTDOWN_JOIN_TIMEOUT_MS.with(|slot| slot.set(2_000));
            let _release = ReleaseWedge;

            let pools = SpmdDecodePools::build_with_schedule(
                &[NodeShard {
                    index: 0,
                    cpus: Vec::new(),
                    workers: 3,
                }],
                DecodeSchedule::Fixed,
                false,
            );
            WEDGE_WORKER_AT_SHUTDOWN.with(|slot| slot.set(usize::MAX));
            // A pool that spawned no worker cannot wedge one, and would satisfy
            // every assertion below by doing nothing at all.
            assert!(
                pools.spawned_workers() > WEDGED,
                "the wedged index {WEDGED} is not a spawned worker (spawned {}), so the \
             fault could not have been injected",
                pools.spawned_workers()
            );

            let started = Instant::now();
            pools.shutdown();
            let elapsed = started.elapsed();
            // A secondary check only. The bound that makes this test *fail* on an
            // unbounded join is the harness bound above, which does not need
            // `shutdown` to return in order to fire; this one merely reports.
            assert!(
                elapsed < Duration::from_secs(30),
                "shutdown returned, but took {elapsed:?} to give up on a wedged worker"
            );
            assert_eq!(
                pools.workers_abandoned(),
                1,
                "shutdown must report the worker it stopped waiting for; a give-up that \
             is indistinguishable from a clean teardown is not a diagnostic"
            );

            // Release it and let it leave, so the wedge does not outlive the test
            // that injected it.
            WEDGED_WORKER_RELEASED.store(true, Ordering::Release);
            let draining = Instant::now();
            while pools.workers_exited() < pools.spawned_workers()
                && draining.elapsed() < Duration::from_secs(10)
            {
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(
                pools.workers_exited(),
                pools.spawned_workers(),
                "the released worker must leave; if it does not, the abandonment above \
             was permanent rather than a deferral"
            );
        },
    );
}

/// The give-up path must not be reachable by a healthy teardown.
///
/// The other half of the pair, and the half a log line cannot supply. A
/// backstop that fires on a correct pool converts every clean shutdown into
/// a leaked thread and a false bug report, which is a worse failure than
/// the one it guards -- and one that no test asserting only the wedged case
/// can see.
///
/// Both arms are needed, and the second is the point. The wait target is
/// `handles.len()`, and the only count in this type that differs from it is
/// [`SpmdDecodePools::total_workers`], which includes the inline dispatcher
/// shard -- a participant that never runs [`worker_loop`] and so can never
/// be counted out. "Tidying" the target to `total_workers` would make the
/// wait unsatisfiable and abandon exactly one worker on *every* real
/// shutdown, and with a `dispatcher_shard: false` arm alone that regression
/// is invisible: the two counts are equal there, so both arms of this test
/// and every existing teardown test would stay green while production leaked
/// a thread per shutdown. This file has paid for that exact off-by-one
/// before -- see `shutdown_pools_is_a_barrier_not_a_request`, which was
/// wrong by one in the inline-shard regime, invisible on a 32-CPU host and a
/// hard failure on a 2-core runner.
///
/// The deadline override is deliberately short rather than absent. With the
/// production 30s bound a regression that hangs teardown would be reported
/// by this test as a 30s pass followed by an assertion failure, or by the
/// harness timing out with no attribution; 5s makes the same defect fail
/// here, quickly, and named.
#[test]
fn a_healthy_teardown_never_abandons_a_worker() {
    fails_loud_rather_than_hanging(
        "shutdown, on a healthy pool in both dispatcher-shard regimes",
        Duration::from_secs(60),
        || {
            // Structurally true rather than checked, now that the body runs on a
            // fresh harness thread where every knob is at its default: this cannot
            // fail as written. It is kept as a tripwire for the one refactor that
            // would matter -- hoisting the body back onto a reused libtest thread,
            // where a sibling test's leftover knob could arm a fault here. Read it
            // as a guard against that change, not as live coverage.
            assert_eq!(
                WEDGE_WORKER_AT_SHUTDOWN.with(Cell::get),
                usize::MAX,
                "no fault may be injected on the thread building a healthy pool"
            );
            let mut saw_inline_shard = false;
            for dispatcher_shard in [false, true] {
                SHUTDOWN_JOIN_TIMEOUT_MS.with(|slot| slot.set(5_000));
                let pools = SpmdDecodePools::build_with_schedule(
                    &[NodeShard {
                        index: 0,
                        cpus: Vec::new(),
                        workers: 4,
                    }],
                    DecodeSchedule::Fixed,
                    dispatcher_shard,
                );
                let spawned = pools.spawned_workers();
                assert!(
                    spawned > 0,
                    "a pool that spawned nothing cannot demonstrate a clean teardown"
                );
                saw_inline_shard |= spawned != pools.total_workers();

                pools.shutdown();
                SHUTDOWN_JOIN_TIMEOUT_MS.with(|slot| slot.set(0));

                assert_eq!(
                    pools.workers_abandoned(),
                    0,
                    "a healthy pool's teardown must join every worker (dispatcher_shard \
                 {dispatcher_shard}); abandoning one means the backstop fires on \
                 correct pools"
                );
                assert_eq!(
                    pools.workers_exited(),
                    spawned,
                    "shutdown returned without every worker counted out \
                 (dispatcher_shard {dispatcher_shard}), so the join it reported was \
                 not the barrier it claims to be"
                );
            }
            // Without this the `true` arm can silently degrade into a second copy of
            // the `false` arm -- and it is the *only* arm in which the wait target
            // and `total_workers` disagree, which is the whole reason it is here.
            assert!(
                saw_inline_shard,
                "no arm reached the inline-dispatcher-shard regime, so the count this \
             test exists to pin was never exercised"
            );
        },
    );
}

/// The backstop must fire *within* its deadline, not a stride of yields
/// later.
///
/// This is the assertion #1825 and #1868 were both missing. Both fixed a
/// deadline that was evaluated on a `spins.is_multiple_of(64)` stride in a
/// *yield* phase that began at `SPIN_LOOP_BUDGET` -- itself a multiple of
/// 64 -- so the clock was read once, on the first yield, and then not for
/// 64 more. Reverting either fix leaves the whole crate green, so nothing
/// stops a third reintroduction.
///
/// The observable here is deliberately *binary* rather than a duration.
/// Overshoot bounds are the natural way to test a granularity defect and
/// they are flaky by construction: the margin that makes them stable on a
/// loaded runner is wider than the defect. Choosing a deadline the pool is
/// guaranteed to exceed converts the same defect into panic-versus-success
/// -- with the stride, the deadline is consulted once while it is still
/// unexpired and the build reports success having blown its budget 3x,
/// which is exactly the measurement recorded at the production site. Load
/// can only make the injected delay longer, so this cannot flake toward a
/// false failure.
#[test]
fn the_readiness_backstop_fires_within_its_deadline_not_a_stride_later() {
    fails_loud_rather_than_hanging(
        "build_with_schedule, with workers slow enough to expire the deadline",
        Duration::from_secs(60),
        || {
            // Structurally true rather than checked, now that the body runs on a
            // fresh harness thread where every knob is at its default: this cannot
            // fail as written. It is kept as a tripwire for the one refactor that
            // would matter -- hoisting the body back onto a reused libtest thread,
            // where a sibling test's leftover knob could arm a fault here. Read it
            // as a guard against that change, not as live coverage.
            assert_eq!(
                FAIL_WORKER_BEFORE_READY.with(Cell::get),
                usize::MAX,
                "no fault may be injected; the workers here are slow, not broken"
            );
            // Sized so the two behaviours are separated by a wide margin rather
            // than a granularity: the deadline expires on the yield path at
            // ~DEADLINE_MS, while a stride of 64 injected yields would not consult
            // it again until 64 * SLOW_US = 1280ms -- long after the workers
            // announce at DELAY_MS and the loop has already exited. Fires-late
            // becomes never-fires, which is an outcome rather than a duration.
            //
            // The 8x gap between when the barrier should give up (~100ms) and when
            // it would be let off the hook (800ms) is deliberate headroom for a
            // loaded runner: this test may only fail because the deadline was not
            // consulted, never because the builder thread was descheduled.
            const DELAY_MS: u64 = 800;
            const DEADLINE_MS: u64 = 100;
            const SLOW_US: u64 = 20_000;
            POOL_READY_TIMEOUT_MS.with(|slot| slot.set(DEADLINE_MS));
            DELAY_WORKER_BEFORE_READY_MS.with(|slot| slot.set(DELAY_MS));
            SLOW_YIELD_US.with(|slot| slot.set(SLOW_US));
            let previous = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));

            let started = Instant::now();
            let outcome = std::panic::catch_unwind(|| {
                SpmdDecodePools::build_with_schedule(
                    &[NodeShard {
                        index: 0,
                        cpus: Vec::new(),
                        workers: 2,
                    }],
                    DecodeSchedule::Fixed,
                    false,
                )
            });
            let elapsed = started.elapsed();

            std::panic::set_hook(previous);
            DELAY_WORKER_BEFORE_READY_MS.with(|slot| slot.set(0));
            POOL_READY_TIMEOUT_MS.with(|slot| slot.set(0));
            SLOW_YIELD_US.with(|slot| slot.set(0));
            // This test drives the *readiness barrier's* yield site, which shares
            // `slow_yield` with `worker_wait`, and that helper counts
            // unconditionally. The reset is now belt-and-braces: the harness
            // thread is discarded after this returns, so there is no next test
            // on it to inherit the tally, and the other `YIELD_COUNT` consumers
            // zero it on entry anyway. Kept so the invariant survives if either
            // of those two facts stops holding.
            YIELD_COUNT.with(|slot| slot.set(0));

            let panic = outcome.err().unwrap_or_else(|| {
                panic!(
                    "the pool exceeded its {DEADLINE_MS}ms deadline by design and the \
                 barrier reported success after {elapsed:?}: the deadline was \
                 consulted once, before it expired, and never again"
                )
            });
            let message = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            assert!(
                message.contains("never became ready"),
                "the build must say why it gave up, got: {message}"
            );
            // Pins the granularity itself: the barrier may overrun its deadline by
            // the cost of one yield, never by the injected delay that a strided
            // check would have slept through.
            assert!(
                elapsed < Duration::from_millis(DELAY_MS),
                "the barrier gave up only after {elapsed:?}, past the {DELAY_MS}ms \
             delay it was supposed to abandon at {DEADLINE_MS}ms"
            );
        },
    );
}
