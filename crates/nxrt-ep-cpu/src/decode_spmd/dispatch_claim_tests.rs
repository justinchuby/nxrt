use super::*;
use std::sync::Barrier;
use std::sync::atomic::AtomicU32;

/// A dispatch whose shards all run, exactly once each, is the property the
/// single job slot silently violated under a concurrent second dispatcher.
fn assert_each_shard_ran_once(counts: &[AtomicU32]) {
    for (index, count) in counts.iter().enumerate() {
        assert_eq!(
            count.load(Ordering::Relaxed),
            1,
            "shard {index} ran {} times, expected exactly 1",
            count.load(Ordering::Relaxed)
        );
    }
}

/// A `SharedState` with only the barrier fields populated: one node per entry
/// of `pending`, each with that many workers outstanding, no spawned threads
/// and no job. Enough to drive the dispatcher-side publish/wait protocol
/// directly. An empty slice builds a pool with no nodes at all, which is the
/// degenerate shape the `DispatchClaim` tests want.
fn barrier_only_shared_state(pending: &[usize]) -> SharedState {
    SharedState {
        node_sense: pending
            .iter()
            .map(|_| Padded(NodeSense::default()))
            .collect(),
        job: UnsafeCell::new(None),
        node_pending: pending
            .iter()
            .map(|count| Padded(AtomicUsize::new(*count)))
            .collect(),
        worker_node: Vec::new(),
        ready: AtomicUsize::new(0),
        poisoned_worker: AtomicUsize::new(0),
        dispatching: Padded(AtomicBool::new(false)),
        shutdown: AtomicBool::new(false),
        workers_exited: AtomicUsize::new(0),
        workers_abandoned: AtomicUsize::new(0),
        profile_workers: false,
        worker_counters: Vec::new(),
        dispatch_counters: Padded(DispatchCounters::default()),
        completion_sense: Padded(AtomicU32::new(0)),
        dispatcher_parked: Padded(AtomicBool::new(false)),
    }
}

/// A one-worker, one-node pool running the real `worker_loop`.
fn one_worker_shared_state() -> Arc<SharedState> {
    Arc::new(SharedState {
        node_sense: vec![Padded(NodeSense::default())],
        job: UnsafeCell::new(None),
        node_pending: vec![Padded(AtomicUsize::new(0))],
        worker_node: vec![0],
        ready: AtomicUsize::new(0),
        poisoned_worker: AtomicUsize::new(0),
        dispatching: Padded(AtomicBool::new(false)),
        shutdown: AtomicBool::new(false),
        workers_exited: AtomicUsize::new(0),
        workers_abandoned: AtomicUsize::new(0),
        profile_workers: false,
        worker_counters: vec![Padded(WorkerCounters::default())],
        dispatch_counters: Padded(DispatchCounters::default()),
        completion_sense: Padded(AtomicU32::new(0)),
        dispatcher_parked: Padded(AtomicBool::new(false)),
    })
}

/// The blocktime deadline must be re-evaluated on *every* yield, not on a
/// 64-iteration stride.
///
/// #1868 removed that stride from `worker_wait`'s yield phase (and #1825
/// from the readiness barrier before it), but nothing guarded either site:
/// with the stride reinstated this crate still reported **1695 passed, 0
/// failed**. This is the guard, and it has this shape because the obvious
/// one does not work and the first version of this one was flaky.
///
/// **Why not shrink the deadline and assert the backstop fires.** That
/// passes against the defect. An uncontended `yield_now` costs ~1.2us here,
/// so a 64-yield stride moves the deadline by ~78us -- invisible against
/// any deadline a test can afford to wait for. The defect's damage is
/// proportional to the *yield cost*, so that is the axis injected here.
///
/// **Why the observable is a yield count and not a duration.** The first
/// version asked "was the worker parked when a bump landed at 400ms?". That
/// passed alone and failed in the parallel suite, because it is not monotone
/// under load: a starved thread can still be in the spin phase at 400ms for
/// reasons that have nothing to do with the stride. Counting yields is
/// monotone in the safe direction -- a starved thread accumulates wall time
/// faster per yield, so it crosses the deadline in FEWER yields, never more.
/// Load can only push this test towards passing, and the one way it could
/// go vacuous (deadline already expired before the first yield) is asserted
/// against rather than left to chance.
///
/// The arithmetic, which is what makes the margin host-independent:
///
/// | | first deadline check | exits after |
/// |---|---|---|
/// | checked every yield | yield 1 | ~`BLOCKTIME / YIELD` = 20 yields |
/// | checked on a stride | yield 1, then yield 65 | **65 yields** |
///
/// `SPIN_LOOP_BUDGET` (4096) is a multiple of 64, so the strided form gets
/// its first check for free on yield 1 and then goes blind for 64 more --
/// which is why the deadline must expire *during* the yield phase for this
/// to discriminate at all. A deadline that has already expired when the
/// yield phase starts exits on yield 1 in both worlds.
#[test]
// Miri makes this test's premise false rather than its assertion wrong,
// exactly as it does for the `task_runtime::pool` sibling this one is
// modelled on. The test needs the spin phase short against the deadline --
// 4096 `spin_loop`s measure 130us natively against `BLOCKTIME` of 200ms --
// but under the interpreter those iterations outlast the deadline, so the
// yield phase is entered already expired and the strided and every-yield
// forms both exit on yield 1. Verified, not assumed: run under the lane's
// own flags it fails on its own non-vacuity assertion, "left the yield
// phase after 1 yield(s) ... it is not a pass". It is green today only
// because `miri.yml` selects `decode_spmd::tests::a_panic_in_the_dispatcher`
// and not `decode_spmd::dispatch_claim_tests::`, i.e. it escapes by filter
// rather than by design -- so widening that filter would red the lane with
// a message that reads like a defect in the code under test.
#[cfg_attr(miri, ignore = "spin-vs-deadline ratio is wall-clock, not emulated")]
fn the_blocktime_deadline_is_evaluated_on_every_yield_not_on_a_stride() {
    /// Cost of one injected yield: the contended regime, where a yield
    /// costs microseconds to milliseconds rather than ~1.2us.
    const YIELD: Duration = Duration::from_millis(10);
    /// Long enough that the first yield's check does not already satisfy it
    /// (or the strided form exits on yield 1 too and nothing is measured),
    /// and long enough that the spin phase cannot plausibly consume it.
    const BLOCKTIME: Duration = Duration::from_millis(200);
    /// Later than the strided form's own exit (65 * 10ms = 650ms), so the
    /// release cannot rescue the defect by ending its wait early. Only the
    /// test's duration depends on this, never its verdict.
    const RELEASE_AT: Duration = Duration::from_millis(1200);
    /// One stride. The strided form cannot exit in fewer.
    const STRIDE: u64 = 64;

    let shared = one_worker_shared_state();
    // Both knobs are read on this thread, which is the one that runs
    // `worker_wait` below. A real pool's workers never see them.
    SLOW_YIELD_US.with(|c| c.set(YIELD.as_micros() as u64));
    YIELD_COUNT.with(|c| c.set(0));

    let last_seen = shared.node_sense[0].0.wake.load(Ordering::Acquire);
    let release = {
        let shared = Arc::clone(&shared);
        thread::spawn(move || {
            thread::sleep(RELEASE_AT);
            // The bare sense bump `publish` ends with -- enough to release a
            // parked worker, which is all this thread is for.
            let sense = &shared.node_sense[0].0.wake;
            sense.fetch_add(1, Ordering::Release);
            atomic_wait::wake_all(sense);
        })
    };

    let observed = shared.worker_wait(0, 0, last_seen, BLOCKTIME);
    release.join().expect("release thread panicked");

    let yields = YIELD_COUNT.with(Cell::get);
    // Cleared before asserting: a panic here would otherwise leave the knob
    // set for whatever else libtest runs on this thread.
    SLOW_YIELD_US.with(|c| c.set(0));
    YIELD_COUNT.with(|c| c.set(0));

    assert_ne!(
        observed, last_seen,
        "worker_wait returned without observing the sense bump"
    );
    // Non-vacuity, asserted rather than hoped for: if the deadline had
    // already expired when the yield phase began, both the strided and the
    // every-yield form exit on yield 1 and this test discriminates nothing.
    assert!(
        yields >= 2,
        "inconclusive: left the yield phase after {yields} yield(s), so the \
             {BLOCKTIME:?} deadline had already expired before the second \
             check. This test cannot tell a strided clock read from an \
             unstrided one in that regime -- it is not a pass"
    );
    assert!(
        yields < STRIDE,
        "left the yield phase after {yields} yields against a {BLOCKTIME:?} \
             deadline and {YIELD:?} yields, i.e. it did not re-check the clock \
             for at least a full {STRIDE}-yield stride. The deadline is being \
             evaluated on a stride in a phase where each iteration costs orders \
             of magnitude more than the `Instant::now()` the stride was \
             amortising"
    );
}

/// The active window offers the core on a time interval, not on every
/// iteration.
///
/// `sched_yield` releases a core only to a thread that is already eligible
/// to run. A decode budget confines the process to exactly its own CPUs, so
/// mid-barrier every other runnable thread is a peer in this same loop: the
/// yield finds nothing, returns immediately, and still pays a syscall and a
/// scheduler pass. Yielding on every iteration therefore did not make the
/// pool polite, it made it expensive -- measured at width 16 on a 16-CPU
/// cpuset, 2.59 of 16 cores in the kernel (n=20 runs, range 2.29-3.07),
/// against 21.0 tokens/s per user-core versus 21.6 with the window disabled
/// entirely, a difference inside the A/A null envelope of a 10-round paired
/// run. Kernel time bought no throughput.
///
/// The bound asserted is arithmetic rather than empirical, which is what
/// makes it host-independent: a yield happens only when `elapsed` has
/// reached `next_yield`, and `next_yield` advances by at least
/// [`YIELD_INTERVAL`] each time, so the phase cannot yield more than
/// `blocktime / YIELD_INTERVAL` times **no matter how fast the loop spins**.
/// Load can only reduce the count. That is the opposite of a threshold tuned
/// until it passed.
///
/// The ceiling is deliberately *not* computed from [`YIELD_INTERVAL`]. A
/// ceiling derived from the constant under test moves with it, so setting
/// the interval to one nanosecond would restore the exact defect and still
/// satisfy the assertion -- the same shape as an A/B whose control is
/// latched. It is stated absolutely instead, loose enough that retuning the
/// interval within a sane range cannot red the lane and tight enough that an
/// unlimited phase misses it by ~30x.
///
/// Deliberately uninjected: `SLOW_YIELD_US` stays 0, because injecting a
/// sleep to make yields countable would itself set the interval under test.
/// [`slow_yield`] counts unconditionally for exactly this reason.
#[test]
// Same premise failure as the stride sibling above: under the interpreter
// 4096 `spin_loop`s outlast a 20ms deadline, so the yield phase is entered
// already expired, no yield happens, and the non-vacuity assertion -- not
// the rate limit -- is what fires.
#[cfg_attr(miri, ignore = "spin-vs-deadline ratio is wall-clock, not emulated")]
fn the_active_window_yields_on_an_interval_not_on_every_iteration() {
    /// Long against [`YIELD_INTERVAL`] so the rate limit has room to bind,
    /// short enough that the test costs ~20ms. An unrate-limited phase
    /// yields ~16000 times here at ~1.2us per uncontended yield.
    const BLOCKTIME: Duration = Duration::from_millis(20);
    /// After the window closes, so the worker completes phase 1 and parks
    /// rather than being rescued out of the spin early.
    const RELEASE_AT: Duration = Duration::from_millis(60);
    /// The slowest yield rate this phase is allowed to sustain: one per
    /// 20us of window. Looser than the 50us [`YIELD_INTERVAL`] ships with,
    /// so retuning that constant within a sane range cannot red the lane,
    /// and ~30x tighter than the unlimited phase this replaced, which
    /// yields ~16000 times in this window at ~1.2us per uncontended yield.
    const MAX_YIELD_RATE: Duration = Duration::from_micros(20);

    let shared = one_worker_shared_state();
    SLOW_YIELD_US.with(|c| c.set(0));
    YIELD_COUNT.with(|c| c.set(0));

    let last_seen = shared.node_sense[0].0.wake.load(Ordering::Acquire);
    let release = {
        let shared = Arc::clone(&shared);
        thread::spawn(move || {
            thread::sleep(RELEASE_AT);
            let sense = &shared.node_sense[0].0.wake;
            sense.fetch_add(1, Ordering::Release);
            atomic_wait::wake_all(sense);
        })
    };

    let observed = shared.worker_wait(0, 0, last_seen, BLOCKTIME);
    release.join().expect("release thread panicked");

    let yields = YIELD_COUNT.with(Cell::get);
    // Both knobs cleared before asserting, matching the sibling above: a
    // panic here would otherwise leave them set for whatever else libtest
    // runs on this thread. `SLOW_YIELD_US` is already 0 on this path, and is
    // reset anyway so the cleanup does not have to be re-derived if this
    // test ever grows an injected arm.
    YIELD_COUNT.with(|c| c.set(0));
    SLOW_YIELD_US.with(|c| c.set(0));

    assert_ne!(
        observed, last_seen,
        "worker_wait returned without observing the sense bump"
    );
    // Non-vacuity: a phase that never yielded satisfies any upper bound.
    // Reaching 0 or 1 needs a ~20ms stall of this thread -- the whole
    // window -- which a saturated runner can produce. That is why the
    // message says inconclusive rather than naming a defect: a red here is
    // a re-run, not a regression in `worker_wait`.
    assert!(
        yields >= 2,
        "inconclusive: the yield phase yielded {yields} time(s) against a \
             {BLOCKTIME:?} window, so the window had expired before the rate \
             limit could bind. A bound nothing reached is not a pass"
    );
    let ceiling = (BLOCKTIME.as_nanos() / MAX_YIELD_RATE.as_nanos()) as u64;
    assert!(
        yields <= ceiling,
        "the active window yielded {yields} times in {BLOCKTIME:?}, above \
             the {ceiling} that one yield per {MAX_YIELD_RATE:?} allows. The \
             phase is yielding on iterations rather than on elapsed time, which \
             on a cpuset confined to the decode budget is a syscall per \
             iteration that releases nothing -- 2.59 of 16 cores in the kernel \
             when this was last measured, for no measurable throughput"
    );
}

/// Counts calls so a re-run of a retired op is visible.
///
/// The count is carried through the `Job`'s own `data` pointer rather than a
/// static, so the two tests below cannot see each other's calls. They run
/// concurrently in one process, and a shared counter made each one fail
/// depending on the other's timing while both passed in isolation.
///
/// SAFETY: `data` is the `&AtomicUsize` published alongside this fn pointer,
/// which outlives the worker that reads it.
unsafe fn counting_call(data: *const (), _global_index: usize) {
    unsafe { &*data.cast::<AtomicUsize>() }.fetch_add(1, Ordering::Release);
}

fn wait_for_ready(shared: &SharedState) {
    while shared.ready.load(Ordering::Acquire) < 1 {
        thread::sleep(Duration::from_millis(1));
    }
    // Past the spin window, so the worker is genuinely parked on the futex
    // rather than still spinning -- the park is the case that matters.
    thread::sleep(Duration::from_millis(50));
}

/// Publish one op through the *real* `SharedState::publish`.
///
/// Deliberately not a local copy of it. A mirrored version would keep
/// passing if `publish` itself regressed -- swapping its `ops` and `wake`
/// bumps, for instance, lets a worker observe the wake with `ops` still
/// stale, skip the op, and strand the dispatcher again -- which is exactly
/// the class of bug these tests exist to catch.
fn publish_one(shared: &SharedState, calls: &AtomicUsize) {
    shared.publish(
        Job {
            data: std::ptr::from_ref(calls).cast(),
            call: counting_call,
        },
        &[1],
    );
}

/// Shut down the way `SpmdDecodePools::shutdown` does once the pool is
/// quiet: flag, then bump and wake every node's sense. Notably it does *not*
/// touch `ops`.
///
/// Mirrored rather than called because the real one needs a whole
/// `SpmdDecodePools`. Its quiescence wait is covered separately by
/// `shutdown_waits_for_an_in_flight_dispatch_before_stopping_workers`.
fn shutdown_like_the_pool(shared: &SharedState) {
    shared.shutdown.store(true, Ordering::SeqCst);
    shared.node_sense[0].0.wake.fetch_add(1, Ordering::Release);
    atomic_wait::wake_all(&shared.node_sense[0].0.wake);
}

/// A shard published just before a concurrent shutdown must still be
/// retired, because a dispatcher is already blocked waiting for it.
///
/// The dispatcher holds the job closure on its own stack frame and does not
/// return until every node's pending count reaches zero, so a worker that
/// leaves without acknowledging does not merely lose work -- it strands that
/// dispatcher permanently. Since #1801 the dispatcher *parks* rather than
/// spins, so the symptom is a hang at zero CPU with no thread to attribute
/// it to, which is materially harder to diagnose than a spin.
///
/// Asserted on the pending count with a timeout rather than by joining the
/// dispatcher, because the failure is a hang: joining would hang the suite
/// instead of failing this test.
#[test]
fn a_dispatch_racing_shutdown_is_retired_not_abandoned() {
    let calls = AtomicUsize::new(0);
    let shared = one_worker_shared_state();
    let worker = {
        let shared = Arc::clone(&shared);
        thread::spawn(move || worker_loop(shared, 0))
    };
    wait_for_ready(&shared);

    // The interleaving: a dispatcher publishes, then a shutdown on another
    // thread lands before this worker has observed the op.
    publish_one(&shared, &calls);
    shutdown_like_the_pool(&shared);

    let deadline = Instant::now() + Duration::from_secs(5);
    while shared.node_pending[0].0.load(Ordering::Acquire) != 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    let outstanding = shared.node_pending[0].0.load(Ordering::Acquire);
    let _ = worker.join();

    assert_eq!(
        outstanding, 0,
        "worker left without retiring a published shard, so a dispatcher \
             waiting on it can never make progress"
    );
    assert_eq!(
        calls.load(Ordering::Acquire),
        1,
        "the published op must actually run, not just be acknowledged"
    );
}

/// The shutdown bump on its own must never be mistaken for a new op.
///
/// This is the hazard the old shutdown-first check existed to prevent, and
/// it is the more dangerous of the two directions: re-running a retired
/// `Job` dereferences a closure whose stack frame has already returned, so
/// it is a use-after-free rather than a hang. Keeping both properties is the
/// whole reason waking and having-work are two separate words.
#[test]
fn a_shutdown_bump_alone_never_re_runs_the_previous_op() {
    let calls = AtomicUsize::new(0);
    let shared = one_worker_shared_state();
    let worker = {
        let shared = Arc::clone(&shared);
        thread::spawn(move || worker_loop(shared, 0))
    };
    wait_for_ready(&shared);

    publish_one(&shared, &calls);
    let deadline = Instant::now() + Duration::from_secs(5);
    while shared.node_pending[0].0.load(Ordering::Acquire) != 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(calls.load(Ordering::Acquire), 1, "first op must run");

    // Now shut down. The wake word advances, `ops` does not.
    shutdown_like_the_pool(&shared);
    let _ = worker.join();

    assert_eq!(
        calls.load(Ordering::Acquire),
        1,
        "the shutdown bump re-ran a retired op, whose closure no longer exists"
    );
}

/// Teardown must not begin while a dispatch holds the publish slot.
///
/// `publish` commits each node's pending count before it bumps that node's
/// `ops`, so inside that window a shard is outstanding but no worker can yet
/// see it exists. A shutdown landing there is invisible to the `ops` gate --
/// the worker correctly concludes it has nothing to run, sees the flag, and
/// leaves without retiring a count the dispatcher is still waiting on.
/// Splitting the sense words cannot close that, because the op has not been
/// announced yet; waiting for the pool to go quiet is what closes it.
#[test]
fn shutdown_waits_for_an_in_flight_dispatch_before_stopping_workers() {
    let shared = one_worker_shared_state();

    // No dispatch in flight: quiescence is immediate.
    assert!(shared.await_quiescent_dispatch(Duration::from_millis(50)));

    let claim = DispatchClaim::try_claim(&shared).expect("uncontended claim");
    // With the slot held, it must refuse to report quiet rather than let a
    // teardown proceed into the middle of a publish.
    assert!(
        !shared.await_quiescent_dispatch(Duration::from_millis(50)),
        "reported quiet while a dispatch still held the publish slot"
    );

    // The property that matters is not that the helper exists but that the
    // stop flag stays down until the dispatch is done, so assert on the flag
    // through `begin_shutdown` -- the function the pool actually calls.
    let stopper = {
        let shared = Arc::clone(&shared);
        thread::spawn(move || shared.begin_shutdown(Duration::from_secs(5)))
    };
    thread::sleep(Duration::from_millis(50));
    assert!(
        !shared.shutdown.load(Ordering::SeqCst),
        "raised the stop flag while a dispatch was still in flight"
    );

    // And it must proceed once the dispatch releases, rather than block
    // teardown for the whole bound.
    drop(claim);
    assert!(
        stopper.join().expect("shutdown thread"),
        "did not observe the dispatch releasing the slot"
    );
    assert!(shared.shutdown.load(Ordering::SeqCst), "never stopped");
}

/// The dispatcher must be woken by the worker that retires the last shard.
///
/// Asserted through a channel with a timeout rather than by simply calling
/// `wait_with_yield_budget` on this thread: a lost wakeup is a *hang*, and a
/// hang in CI reads as an infrastructure timeout rather than as this test
/// failing. The budget is `0` so the dispatcher parks the moment its spin
/// budget is exhausted, which is the path under test; the worker sleeps long
/// enough that the dispatcher is reliably asleep before it signals, so the
/// wake is genuinely required and not satisfied by the pre-park re-check.
///
/// Verified by mutation: deleting the `wake_all` in `signal_completion` makes
/// this time out. The `SeqCst` pair is *not* covered -- x86 is TSO, so a
/// weakened ordering still passes here and would only fail on a weakly
/// ordered target. It is argued for in `park_until_complete`, not asserted.
#[test]
fn a_parked_dispatcher_is_woken_by_the_last_worker_to_finish() {
    let shared = std::sync::Arc::new(barrier_only_shared_state(&[1]));
    let (tx, rx) = std::sync::mpsc::channel();
    let dispatcher = {
        let shared = std::sync::Arc::clone(&shared);
        thread::spawn(move || {
            shared.wait_with_yield_budget(0);
            let _ = tx.send(());
        })
    };
    thread::sleep(Duration::from_millis(50));
    assert!(
        !shared.all_workers_done(),
        "the fixture must still have the op outstanding, or the dispatcher \
             would return without ever parking and the test would pass vacuously"
    );
    if shared.node_pending[0].0.fetch_sub(1, Ordering::AcqRel) == 1 {
        shared.signal_completion();
    }
    rx.recv_timeout(Duration::from_secs(10))
        .expect("a parked dispatcher must be woken when the op completes");
    dispatcher.join().expect("dispatcher thread");
}

/// The park must survive many consecutive ops, with `completion_sense`
/// advancing under it and `dispatcher_parked` correctly cleared each time.
///
/// Its unique coverage is the two post-conditions, not the wake itself --
/// that is already covered above. A dispatcher that failed to clear
/// `dispatcher_parked` on the way out would leave every later op paying a
/// `wake` syscall it does not need, which no pass/fail on timing would see.
///
/// One rationale deliberately *not* claimed here, because I wrote it down and
/// then falsified it: that a stale `observed` would make an iteration sleep
/// forever. It would not. A stale `observed` fails the
/// `completion_sense == observed` guard, so `park_until_complete` skips the
/// `wait` entirely and the caller's loop still exits on `all_workers_done`.
///
/// Every iteration sleeps before signalling for the same reason the single-op
/// test does, and for the same duration -- a shorter one lets a loaded runner
/// land the signal before the dispatcher has parked, which quietly drops that
/// iteration onto the pre-park re-check. Verified: this test passed unchanged
/// with `wake_all` deleted until the sleep was added.
#[test]
fn repeated_parks_never_lose_a_wakeup() {
    let shared = std::sync::Arc::new(barrier_only_shared_state(&[1]));
    for iteration in 0..16 {
        shared.node_pending[0].0.store(1, Ordering::Release);
        let (tx, rx) = std::sync::mpsc::channel();
        let dispatcher = {
            let shared = std::sync::Arc::clone(&shared);
            thread::spawn(move || {
                shared.wait_with_yield_budget(0);
                let _ = tx.send(());
            })
        };
        thread::sleep(Duration::from_millis(50));
        if shared.node_pending[0].0.fetch_sub(1, Ordering::AcqRel) == 1 {
            shared.signal_completion();
        }
        rx.recv_timeout(Duration::from_secs(10))
            .expect("every op must release the dispatcher");
        dispatcher.join().expect("dispatcher thread");
        assert_eq!(
            shared.completion_sense.0.load(Ordering::SeqCst),
            iteration + 1,
            "each op must advance the completion sense exactly once"
        );
        assert!(
            !shared.dispatcher_parked.0.load(Ordering::SeqCst),
            "a dispatcher that has returned must no longer advertise itself \
                 as parked, or every later op pays a wake syscall for nothing"
        );
    }
}

/// A dispatcher parked across a multi-node barrier must be released by
/// whichever node's worker retires last, and must not be released by the
/// first node to drain.
///
/// This covers the control flow of the cross-node scan in
/// `signal_completion` -- the path that exists only because more than one
/// worker can reach it per op. It does *not* cover the ordering hazard that
/// path's fence is there for: on x86 the `lock`-prefixed decrement is already
/// a full barrier, so the fence can be deleted and this still passes. That
/// argument is written out on `signal_completion` and is not asserted here.
///
/// Verified by mutation: deleting the `wake_all` makes this time out.
#[test]
fn a_parked_dispatcher_waits_for_every_node_not_just_the_first() {
    let shared = std::sync::Arc::new(barrier_only_shared_state(&[1, 1]));
    let (tx, rx) = std::sync::mpsc::channel();
    let dispatcher = {
        let shared = std::sync::Arc::clone(&shared);
        thread::spawn(move || {
            shared.wait_with_yield_budget(0);
            let _ = tx.send(());
        })
    };
    thread::sleep(Duration::from_millis(50));

    if shared.node_pending[0].0.fetch_sub(1, Ordering::AcqRel) == 1 {
        shared.signal_completion();
    }
    assert!(
        matches!(
            rx.recv_timeout(Duration::from_millis(250)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ),
        "draining one node of two must not release the dispatcher"
    );

    if shared.node_pending[1].0.fetch_sub(1, Ordering::AcqRel) == 1 {
        shared.signal_completion();
    }
    rx.recv_timeout(Duration::from_secs(10))
        .expect("the last node to drain must release the dispatcher");
    dispatcher.join().expect("dispatcher thread");
}

#[test]
fn an_uncontended_dispatch_releases_the_claim_for_the_next_one() {
    let shared = barrier_only_shared_state(&[]);
    {
        let claim =
            DispatchClaim::try_claim(&shared).expect("an unclaimed pool must hand out the claim");
        assert!(
            DispatchClaim::try_claim(&shared).is_none(),
            "a held claim must be exclusive; a second claimant would \
                 publish into the same job slot"
        );
        drop(claim);
    }
    assert!(
        DispatchClaim::try_claim(&shared).is_some(),
        "a released claim must let the next dispatch use the pool; leaking \
             it would send every later dispatch inline forever"
    );
}

#[test]
fn a_panic_inside_the_critical_section_still_releases_the_claim() {
    let shared = barrier_only_shared_state(&[]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _claim = DispatchClaim::try_claim(&shared).expect("claim available");
        panic!("a worker poisoned the pool");
    }));
    assert!(result.is_err());
    assert!(
        DispatchClaim::try_claim(&shared).is_some(),
        "unwinding out of the critical section must release the claim"
    );
}

#[test]
fn every_shard_of_a_dispatch_runs_exactly_once() {
    let Some(pools) = pools() else {
        return;
    };
    let counts: Vec<AtomicU32> = (0..pools.total_workers)
        .map(|_| AtomicU32::new(0))
        .collect();
    pools.dispatch(&|index: usize| {
        counts[index].fetch_add(1, Ordering::Relaxed);
    });
    assert_each_shard_ran_once(&counts);
}

/// The regression itself: two threads dispatching at the same instant. On
/// the unguarded pool the loser's shards ran the winner's closure, so its
/// own counters came back short (and the winner's over-counted). With the
/// gate the loser runs inline and both see a complete, exact partition.
#[test]
fn two_threads_dispatching_at_once_each_get_their_own_complete_partition() {
    let Some(pools) = pools() else {
        return;
    };
    let workers = pools.total_workers;
    let start = Barrier::new(2);
    let left: Vec<AtomicU32> = (0..workers).map(|_| AtomicU32::new(0)).collect();
    let right: Vec<AtomicU32> = (0..workers).map(|_| AtomicU32::new(0)).collect();
    thread::scope(|scope| {
        for counts in [&left, &right] {
            scope.spawn(|| {
                start.wait();
                for _ in 0..64 {
                    pools.dispatch(&|index: usize| {
                        counts[index].fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
        }
    });
    for (side, counts) in [("left", &left), ("right", &right)] {
        for (index, count) in counts.iter().enumerate() {
            assert_eq!(
                count.load(Ordering::Relaxed),
                64,
                "{side} shard {index} ran {} times across 64 dispatches, \
                     expected 64 -- a shard that ran the other thread's closure \
                     is the silent-corruption failure this gate prevents",
                count.load(Ordering::Relaxed)
            );
        }
    }
}

/// A shard closure that dispatches again used to deadlock: the inner
/// `publish` overwrote the job the outer barrier was still waiting on. The
/// gate turns re-entrancy into inline execution.
#[test]
fn a_reentrant_dispatch_runs_inline_instead_of_deadlocking() {
    let Some(pools) = pools() else {
        return;
    };
    let workers = pools.total_workers;
    let inner: Vec<AtomicU32> = (0..workers).map(|_| AtomicU32::new(0)).collect();
    let outer = AtomicU32::new(0);
    pools.dispatch(&|index: usize| {
        if index != 0 {
            return;
        }
        outer.fetch_add(1, Ordering::Relaxed);
        pools.dispatch(&|nested: usize| {
            inner[nested].fetch_add(1, Ordering::Relaxed);
        });
    });
    assert_eq!(outer.load(Ordering::Relaxed), 1);
    assert_each_shard_ran_once(&inner);
}
