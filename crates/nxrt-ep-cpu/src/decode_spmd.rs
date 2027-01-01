//! Persistent SPMD decode pool: one hot worker set joined by a lightweight
//! reusable barrier, replacing the ~141 per-token Rayon fork-join regions.
//!
//! # Why
//!
//! Native M=1 int4 decode issues ~141 `MatMulNBits` projections per token, each
//! run today as a *separate* Rayon parallel region (`par_chunks_mut(..).for_each`
//! -- see [`crate::kernels::matmul_nbits::parallel_output_rows`]). Even with the
//! pool kept hot by [`crate::kernels::matmul_nbits::with_decode_pool_scope`],
//! every projection still pays Rayon's per-region machinery: task publication on
//! the crossbeam deque, work-stealing coordination, `crossbeam-epoch` memory
//! reclamation, and a join latch. Profiling attributes ~27% of the decode step
//! to this fork-join glue, and it is exactly the term that makes >32 cross-socket
//! threads regress.
//!
//! This module keeps a fixed set of worker threads hot-then-parked and drives
//! them with a hand-rolled **sense-reversing broadcast + counting barrier**: a
//! per-node sense counter bump publishes the op, workers observe their node's
//! sense advance, run their pre-assigned output-row shard, and decrement a
//! per-node completion counter; the dispatcher spins on those counters. Workers
//! wait with a KMP_BLOCKTIME-style bounded active spin then park on a futex
//! (`atomic-wait`), so a single `wake` per node releases the whole node in one
//! syscall and idle workers yield the CPU. No per-op allocation, no deque, no
//! epoch GC -- just a handful of atomics per projection. An unwind-only
//! completion guard still decrements the counter if a worker panics, poisons the
//! pool, and makes the dispatcher report an actionable panic instead of hanging.
//!
//! # Two-level, NUMA-aware (mirrors `numa-split`)
//!
//! To use both sockets' memory bandwidth without a toxic flat cross-socket
//! barrier, workers are split into per-node groups (16+16 on a 2-node host),
//! each pinned to its node and reading a node-local first-touched weight shard,
//! exactly like [`crate::decode_numa`]. Row-sharding a GEMV is exactly
//! associative -- each output row is an independent dot product over the whole K
//! dimension -- so concatenating the per-worker row slices reproduces the flat
//! result bit-for-bit, with no cross-row/-node reduction. The only cross-socket
//! traffic per op is the dispatcher reading each node's own completion counter
//! (one line per node), not an N-way shared barrier.
//!
//! # Generality (rule 2)
//!
//! Topology is queried at runtime, never hardcoded. On a single-node host, a
//! non-NUMA machine, or a platform without CPU pinning, the pool degrades to one
//! unpinned worker group -- it still replaces the per-op Rayon barrier with the
//! lightweight one, and stays correct.
//!
//! # Deterministic by default, with opt-in adaptive calibration (rule 5)
//!
//! The pool is **on by default** -- the deterministic, predictable choice.
//! `NXRT_CPU_DECODE_PERSISTENT_POOL` selects the policy:
//!
//! * **unset (the default) or `=1`**: the persistent SPMD pool is always used.
//!   No host probing, no calibration, fully deterministic. The same prompt at
//!   temperature 0 always follows the same floating-point reduction order.
//! * **`=auto`**: opt-in load-adaptive calibration. A runtime heuristic times
//!   the pool and flat paths on the live workload and keeps the faster one
//!   (see [`Calibrator`]). Under co-tenant load the flat path usually wins;
//!   on a quiet host the pool wins. The tradeoff is that the selected path
//!   depends on transient system state, so results are not reproducible across
//!   runs on differently-loaded machines.
//! * **`=0`**: explicit opt-out; the decode path stays on the flat legacy pool.
//!
//! **The path is frozen once committed.** Whether the pool was selected by the
//! default, by `=1`, or by the adaptive calibrator, the path stays fixed for
//! the lifetime of the generation. The flat and pool paths use different
//! floating-point reduction orders (single-threaded vs partitioned parallel),
//! so switching mid-generation changes logits and can produce different tokens
//! under greedy decode.
//!
//! The worker count is
//! [`crate::kernels::matmul_nbits::configured_persistent_decode_threads`].
//! Shared-host `compact` leaves at least half the logical CPU capacity for the
//! dispatcher and co-tenants; explicit `spread` restores the dedicated-host
//! physical-core width. A `THREADS=0` opt-out leaves the decode path unchanged.
//!
//! # Precedence when on (default or `=1`) vs the affinity control
//!
//! When the pool is on (the default, or `=1`), the decode strategy precedence is,
//! highest first:
//!
//! 1. **`NXRT_CPU_DECODE_AFFINITY=numa-split`** -- the explicit multi-node
//!    split wins when its two-level layout can be built (the mutually-exclusive
//!    selection vs the persistent pool is reported once).
//! 2. **Persistent SPMD pool** (default or `=1`) -- its own per-node pinning applies.
//! 3. **Flat Rayon + auto-`compact`** legacy path -- reached by `=0` (Off). Under
//!    `=auto` (adaptive), an explicit `numa-split` affinity likewise takes
//!    precedence over calibration (the user picked a specific strategy), so the
//!    adaptive calibrator measures the persistent SPMD pool against the flat path
//!    only.

#[cfg(test)]
use std::cell::Cell;
use std::cell::UnsafeCell;
use std::sync::atomic::{
    AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::decode_affinity::{NodeShard, NumaTopology};
use crate::kernels::matmul_nbits::output_chunk_len_for;
use crate::persistent_pool_width::{
    DEFAULT_SERVICE_CPUS_PER_NUMA_NODE, PoolLayoutInputs, resolve_pool_layout,
};
use crate::task_runtime::atomic_wait;

/// Environment switch selecting the persistent SPMD decode pool policy:
/// **unset (the default) or `=1`** uses the persistent SPMD pool deterministically
/// (no host probing); `=auto` opts in to load-adaptive calibration (see
/// [`Calibrator`]); `=0` forces the flat legacy path. Pool selection and worker
/// placement are separate policies: the deterministic pool remains the default,
/// while its workers use the shared-host-safe compact placement unless
/// `NXRT_CPU_DECODE_PLACEMENT=spread` explicitly requests a dedicated-host
/// layout.
/// See `.squad/decisions.md` (Voight 2026-07-24; Chu 2026-07-27 opt-in adaptive).
pub const PERSISTENT_POOL_ENV: &str = "NXRT_CPU_DECODE_PERSISTENT_POOL";
pub const DECODE_SCHEDULE_ENV: &str = "NXRT_CPU_DECODE_SCHEDULE";
/// Permutes which decode lane computes which output chunk, **without moving any
/// lane off its CPU**.
///
/// Diagnostic instrument for #2017, and it exists because two different faults
/// are currently indistinguishable. Lane `i` always runs on a fixed CPU *and*
/// always computes output chunk `i`, so "lane 7 is slow" (a thread/core/hardware
/// property) and "chunk 7 is slow" (a data property -- the weight rows in that
/// range) predict identical observations in every experiment. Six candidate
/// straggler selectors have been rejected without being able to separate these
/// two, because no dataset can: both maps are static for the life of a process.
///
/// Turning this on holds placement fixed and permutes only the assignment, so
/// the straggler either follows the **lane** or follows the **chunk** and the
/// tie breaks in one run.
///
/// Values: unset / `off` / `identity` (default, byte-for-byte today's
/// behaviour), `rotate:<k>` (lane `i` takes chunk `i + k`), `seed:<n>`
/// (deterministic shuffle).
///
/// Guarantees, all asserted by tests rather than claimed here:
/// * the *set* of segments is exactly the unpermuted set -- only which worker
///   receives which one changes -- so results stay **bit-identical** and every
///   output row is still computed exactly once;
/// * the permutation is applied **within a NUMA node group**, never across one,
///   so [`SpmdDecodePools::place_rows`] first-touches each row range on the same
///   node it would have anyway and weight placement still lines up with dispatch;
/// * `place_rows` and dispatch read the same permuted table, so a lane touches
///   and later computes the same rows.
///
/// Not a performance knob and not on any default path: `identity` is the default
/// and is the identity function, not merely a permutation that happens to be
/// cheap.
pub const CHUNK_PERMUTATION_ENV: &str = "NXRT_CPU_DECODE_CHUNK_PERMUTATION";

/// Bounded active-spin window before a worker parks, mirroring the
/// **LLVM/Intel OpenMP runtime `KMP_BLOCKTIME`** design: after a fork/join the
/// worker busy-waits ("blocktime") for the next barrier release, and only sleeps
/// on a futex once genuinely idle for longer than the window. This is the gold
/// standard for exactly this OMP-style fine-grained fork/join HPC workload.
///
/// The window's *first-order* claim is measured and holds: it eliminates
/// parking during a generation. At width 16 the average worker parks a median
/// of **0.533** times per launch at the shipped 500 us, and **345.9** times
/// with the window removed (`--blocktime 0`), per
/// `benches/acc0_w16_worker_split.py`, 7 trusted launches per arm.
///
/// Its *second-order* claim did not survive measurement and has been removed.
/// This comment used to say parking on every barrier would "tank throughput".
/// Parking on essentially every barrier -- those 345.9 parks -- costs **2.2% of
/// the window** in wake latency at width 16, with a profiler exposing it
/// (`wake_frac` 0.022 at blocktime 0, 0.014 at 500 us), and the pre-registered
/// `WAKE-BOUND` verdict does **not** fire at either blocktime.
///
/// Nor is the throughput half a cliff. Removing the ramp is
/// already recorded as throughput-neutral at t=16 -- ratio
/// 0.9960 against a **5.24% A/A null**, which is the control that makes it a
/// result -- and my own unprofiled paired A/B agrees at t=2 (0.996, range
/// [0.960, 1.013] over 7 paired reps). At t=8 and t=16 my ratios straddle 1.0
/// and I ran no A/A null in that batch, so they resolve nothing either way.
///
/// What is genuinely unmeasured is the case the window exists for. Every
/// result above is a **zero-gap** decode loop, exactly where parking looks
/// falsely free because the next op is always already there. The window's
/// justification is inter-token gaps, and no measurement here has any.
///
/// So the window is retained on the evidence that exists -- it costs ~5-8% of
/// pool width in permanently-occupied cores (~1.3 cores at width 16, #2071)
/// and buys a wake term that is small but real -- and **not** on a throughput
/// cliff, which the zero-gap evidence positively contradicts. Changing
/// [`DEFAULT_BLOCKTIME`] needs the gap-distribution and concurrent-session arms
/// of #2071 and #1395's gap-aware harness; a reader reaching for this comment
/// as a reason not to re-measure should not find one. Corrected data and
/// method: #2245.
///
/// The behavioural half is asserted mechanically, without timing, by
/// `an_idle_gap_far_longer_than_the_blocktime_parks_the_workers` and the
/// `spin_hits + parks == dispatches * workers` identity on [`SpmdCounters`].
/// The complementary direction -- back-to-back dispatches never park -- is
/// deliberately *not* a test, because a descheduled worker's window expires
/// off-CPU and it would fail on a loaded runner. The 0.533 above is the
/// out-of-band substitute for it, and it is a median over launches of a mean
/// over workers, not a bound.
///
/// The window is **load-bearing, not a bad habit**: decode fires ~400 fork/join
/// barriers per token, microseconds apart, so a worker must catch the next
/// barrier while spinning. The window is sized to span the inter-op /
/// inter-token gaps of tight decode (so workers effectively never park
/// mid-generation -- the 0.533 above) yet expire quickly once a generation
/// ends, so idle CPU returns to ~0 between requests -- the spin is bounded to
/// genuinely-active decode, not "unconditional". Tunable via
/// [`decode_blocktime`].
///
/// Default 500 us: comfortably longer than the ~microsecond inter-op gap and the
/// serial dispatcher glue between barriers, and shorter than any human-scale idle
/// gap between requests. Analogous to (though far shorter than) OpenMP's 200 ms
/// default, which targets coarse parallel regions rather than per-token decode.
const DEFAULT_BLOCKTIME: Duration = Duration::from_micros(500);

/// Environment variable naming the worker active-spin window, in microseconds.
const DECODE_BLOCKTIME_ENV: &str = "NXRT_CPU_DECODE_BLOCKTIME_US";

/// Pure `spin_loop` iterations at the start of the active window before the
/// worker begins yielding the core to co-tenants between clock checks. A
/// crossbeam-`Backoff`-style ramp: hammer the sense line first to catch the
/// common immediately-ready case with the lowest latency, then relax to
/// `yield_now` so a busy host can schedule other work while we finish out the
/// blocktime window. Sized (~4096 spins, a few microseconds) to cover the
/// typical inter-op dispatcher gap so back-to-back decode barriers are caught by
/// pure spinning and only genuinely idle gaps ramp into yielding then parking.
const SPIN_LOOP_BUDGET: u32 = 1 << 12;

/// Pure `spin_loop` iterations between clock reads once the worker is past
/// [`SPIN_LOOP_BUDGET`].
///
/// A stride of *spins* is not the stride #1825 removed. That one was a stride of
/// **yields**, where each skipped check cost microseconds to milliseconds of an
/// already-starved thread; 64 `spin_loop`s cost hundreds of nanoseconds to a few
/// microseconds -- `spin_loop` lowers to `pause` on x86_64, ~5ns on Skylake and
/// ~47ns on Ice Lake and later, and to `yield`/`isb` on aarch64 -- so on every
/// microarchitecture in the matrix the blocktime deadline is evaluated far more
/// often here than the every-yield form it replaces. Kept a divisor of
/// [`SPIN_LOOP_BUDGET`] so the yield phase gets its first clock read on the
/// iteration it begins at rather than 63 spins later.
const YIELD_CLOCK_STRIDE: u32 = 64;

/// How often the active window offers the core to a co-tenant.
///
/// `sched_yield` only helps when another thread is eligible to run. A decode
/// budget confines the process to exactly its own CPUs, so during a barrier the
/// only other runnable threads are peers in the same wait: the yield finds
/// nothing, releases nothing, and still pays a syscall and a scheduler pass.
/// Yielding on every iteration made that the dominant cost of the window --
/// 2.59 of 16 cores in the kernel at width 16, for no measurable throughput.
///
/// 50us offers the core ~10 times per [`DEFAULT_BLOCKTIME`] window -- scaling
/// linearly with [`DECODE_BLOCKTIME_ENV`], so an operator who widens the window
/// gets proportionally more offers rather than a fixed budget -- which keeps the
/// phase polite on an oversubscribed host, while cutting the yield rate
/// **38.8x**: 14896 yields per 20ms window before, 384 after. Both counted
/// in-process by
/// `the_active_window_yields_on_an_interval_not_on_every_iteration`, run against
/// each version of this loop in turn; the test asserts a rate bound, not those
/// two numbers. That lands as 2.61 -> 0.22 of 16 cores in the kernel at width
/// 16, measured out-of-band with `int4_decode_loop_ab` (#2071). Deliberately not
/// an env knob: it is a property of what `sched_yield` can do, not a workload
/// tuning parameter, and a second spin knob beside [`DECODE_BLOCKTIME_ENV`]
/// would invite sweeps that confound the two.
const YIELD_INTERVAL: Duration = Duration::from_micros(50);

/// How long [`SpmdDecodePools::build_with_schedule`]'s readiness barrier waits
/// for every spawned worker to announce itself before declaring the pool
/// unbuildable.
///
/// Deliberately far beyond any real startup: workers announce within
/// microseconds, so this can only be reached when the condition has become
/// unsatisfiable. It exists so that failure mode is a loud panic instead of an
/// unbounded spin that holds a machine at full occupancy indefinitely.
const POOL_READY_TIMEOUT: Duration = Duration::from_secs(120);

/// The part of an SPMD decode worker's thread name that survives `/proc`.
///
/// Linux caps `comm` at 15 bytes *plus* its NUL, so the full name a worker is
/// spawned with -- `onnx-genai-spmd-n0-12` and longer -- is truncated to
/// exactly this before anything can read it back. Shared with the spawn site so
/// the two cannot drift: a `/proc` scan filtered on a name is a *filter*, and a
/// filter that matches nothing reports "no threads" rather than failing, so a
/// rename here would silently empty every survivor count that reads it.
/// `the_worker_name_survives_proc_truncation` is the tripwire on that.
const SPMD_THREAD_NAME_PREFIX: &str = "onnx-genai-spmd";

/// Linux's `comm` field width, excluding the terminating NUL (`TASK_COMM_LEN -
/// 1`). Not configurable and not queryable at runtime; see `man 5 proc`.
#[cfg(test)]
const COMM_MAX_BYTES: usize = 15;

// Both knobs below are scoped to the thread that builds the pool, not global. A
// global knob is read by *every* concurrently-building pool in the same test
// binary, so injecting a fault reaches pools belonging to unrelated tests --
// which is exactly how the first version of this fault injection failed
// `an_idle_gap_far_longer_than_the_blocktime_parks_the_workers`. A `Mutex` held
// by the injecting tests does not fix that, because the tests being corrupted
// never take it. Thread scoping needs no lock and cannot be forgotten by a
// future test, since the builder thread is the test's own thread.
#[cfg(test)]
thread_local! {
    /// Test override for [`POOL_READY_TIMEOUT`], in milliseconds; `0` means
    /// "use the real one". A liveness backstop is only testable if the test
    /// does not have to wait out the production deadline to observe it.
    static POOL_READY_TIMEOUT_MS: Cell<u64> = const { Cell::new(0) };

    /// Test fault injection: the global worker index that must die before
    /// announcing readiness, or `usize::MAX` for none. Reproduces the one
    /// failure the barrier cannot distinguish from slowness -- a worker that
    /// will never arrive.
    static FAIL_WORKER_BEFORE_READY: Cell<usize> = const { Cell::new(usize::MAX) };

    /// Test mutation: skip the affinity syscall entirely and report the pin as
    /// applied anyway.
    ///
    /// This reproduces, in-tree and permanently, the exact defect that makes a
    /// planner-derived placement label untrustworthy -- pinning that answers
    /// `Ok(())` and changes nothing. It is what a stubbed, `seccomp`-filtered
    /// or emulated-away `sched_setaffinity` looks like from inside the pool,
    /// and any placement check that stays green under it is reporting the plan
    /// rather than the machine.
    ///
    /// Thread-scoped like its neighbours, and latched on the builder thread, so
    /// a pool built by any other test is untouched. `cfg(test)` throughout: the
    /// production build has no branch here at all.
    static STUB_PIN_SYSCALL: Cell<bool> = const { Cell::new(false) };

    /// Test fault injection: make a requested worker pin fail before the
    /// syscall. Unlike [`STUB_PIN_SYSCALL`], this exercises the fail-safe
    /// policy rather than the placement-honesty detector.
    static FAIL_PIN_SYSCALL: Cell<bool> = const { Cell::new(false) };

    /// Test injection of the *other* case: every worker announces, but late.
    /// Without this the healthy-pool test is vacuous, because real workers
    /// announce within the spin budget and the deadline is never consulted at
    /// all -- so it would pass with a 1ms timeout just as happily as a 120s
    /// one. A delay long enough to push the barrier onto its yield/clock path
    /// is what makes "slow is not the same as broken" an actual assertion.
    static DELAY_WORKER_BEFORE_READY_MS: Cell<u64> = const { Cell::new(0) };

    /// Test override for [`SHUTDOWN_JOIN_TIMEOUT`], in milliseconds; `0` means
    /// "use the real one". Scoped to the thread that calls `shutdown`, which is
    /// where [`shutdown_join_timeout`] reads it.
    static SHUTDOWN_JOIN_TIMEOUT_MS: Cell<u64> = const { Cell::new(0) };

    /// Test fault injection: the global worker index that must refuse to leave
    /// after shutdown is flagged, or `usize::MAX` for none. Reproduces the one
    /// failure a `join` cannot distinguish from a slow exit -- a worker that
    /// will never finish leaving.
    ///
    /// Latched on the builder thread like its neighbours, so the fault belongs
    /// to the injecting test's pool and no other. The *release* it waits on is
    /// [`WEDGED_WORKER_RELEASED`], a process-global, which is safe precisely
    /// because reaching it requires having been selected by this thread-scoped
    /// knob first: no pool that was not injected ever reads it.
    static WEDGE_WORKER_AT_SHUTDOWN: Cell<usize> = const { Cell::new(usize::MAX) };

    /// Set by the spawned worker on *its own* thread when
    /// [`WEDGE_WORKER_AT_SHUTDOWN`] selected it. The selection is latched on the
    /// builder thread (so it belongs to one pool) and relayed here by the
    /// closure, which already runs on the worker -- that is what lets the wedge
    /// live inside [`worker_loop`], where it can hold the worker *before*
    /// `ExitCount` counts it out. Wedging after the count would test nothing:
    /// teardown would see its target reached and join a thread that is still
    /// alive, which no production path does.
    static WEDGE_THIS_WORKER: Cell<bool> = const { Cell::new(false) };

    /// Test injection of a *contended* yield, in microseconds; `0` means "yield
    /// normally". The readiness backstop's stride defect is invisible when
    /// yields are cheap: an uncontended `yield_now` costs ~1.2us, so a stride of
    /// 64 moves the deadline by ~78us and no assertion against a millisecond
    /// deadline can see it. The production measurement that found it recorded
    /// ~7ms per yield on a contended pair of CPUs -- three orders of magnitude
    /// larger -- which is what turns the stride into a 3x deadline overrun.
    /// Manufacturing real contention in a unit test is exactly the kind of
    /// load-dependent arrangement that flakes; injecting the yield *cost* makes
    /// the same regime deterministic.
    ///
    /// Read by [`slow_yield`], which both yield phases in this file call: the
    /// readiness barrier, which runs on the *builder* thread like the knobs
    /// above, and [`SharedState::worker_wait`], which runs on whichever thread
    /// is waiting. A real pool's workers are other threads and so always see
    /// `0`; only a test calling `worker_wait` on its own thread can reach that
    /// second site. [`YIELD_COUNT`] counts the yields injected here.
    static SLOW_YIELD_US: Cell<u64> = const { Cell::new(0) };

    /// Test override for `NXRT_PROFILE=workers`: `Some(v)` forces the per-worker
    /// timing gate to `v` for pools built on this thread. Thread-scoped for the
    /// same reason as the knobs above, and additionally because the alternative
    /// -- `set_var` around a build -- is a data race against every other test
    /// thread's `getenv` and would need a lock this module does not have.
    static FORCE_WORKER_PROFILE: Cell<Option<bool>> = const { Cell::new(None) };

    /// Yields injected by [`slow_yield`] on this thread. The observable for the
    /// stride, chosen because it is *monotone in the right direction under
    /// load*: a starved thread accumulates wall time faster per yield, so it
    /// crosses the deadline in FEWER yields, never more. A wall-clock
    /// observable ("was it parked at T?") is not monotone that way and is
    /// flaky in the parallel suite, which is how the first version of this test
    /// failed -- passing alone and failing beside 1695 siblings.
    ///
    /// Counted on every yield, injected cost or not, so the rate limit in
    /// [`SharedState::worker_wait`] can be asserted in the uninjected regime it
    /// governs.
    static YIELD_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// Injected yield cost, shared by both yield phases in this file. See
/// [`SLOW_YIELD_US`], which documents which thread reads it at each site.
///
/// [`YIELD_COUNT`] is bumped unconditionally, and only the *sleep* is
/// conditional. The rate-limit test needs to count yields in the regime it is
/// asserting about -- an uninjected one, where a yield costs ~1.2us -- and
/// injecting a sleep to make the yield countable would have set the yield
/// interval it exists to measure. A counter that only counts when the thing it
/// counts has been perturbed cannot observe the unperturbed case at all.
#[cfg(test)]
fn slow_yield() {
    YIELD_COUNT.with(|c| c.set(c.get() + 1));
    let us = SLOW_YIELD_US.with(Cell::get);
    if us > 0 {
        thread::sleep(Duration::from_micros(us));
    }
}

/// Released by the injecting test to let a wedged worker finish. See
/// [`WEDGE_WORKER_AT_SHUTDOWN`].
///
/// A process-global, unlike the knob that selects the victim: only a worker
/// already selected by that thread-scoped knob ever loads this, so no
/// uninjected pool can observe it. Making it global is what lets the injecting
/// test release the worker *after* `shutdown` has already returned, which is
/// the whole point -- the assertion is that teardown does not wait for it.
#[cfg(test)]
static WEDGED_WORKER_RELEASED: AtomicBool = AtomicBool::new(false);

/// Hold this worker inside the pool until the injecting test releases it.
///
/// Sleeps rather than spins. A spinning wedge would reproduce the production
/// symptom more faithfully -- a core held at 100% -- but it would hold that
/// core inside our own test suite on a shared host, which is the exact harm
/// this fix exists to prevent. The bound under test is on the *joiner*, and it
/// cannot tell a sleeping wedge from a spinning one.
#[cfg(test)]
fn wedge_until_released() {
    while !WEDGED_WORKER_RELEASED.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(1));
    }
}

/// Read on the builder thread only: both the barrier and the pre-spawn fault
/// latch run there, so the thread-local scoping above is what makes this
/// answer the injecting test's question rather than some other test's.
fn pool_ready_timeout() -> Duration {
    #[cfg(test)]
    {
        let ms = POOL_READY_TIMEOUT_MS.with(Cell::get);
        if ms > 0 {
            return Duration::from_millis(ms);
        }
    }
    POOL_READY_TIMEOUT
}

/// KMP_BLOCKTIME analog: the active-spin window a worker holds a core before
/// parking on the futex, read once. `NXRT_CPU_DECODE_BLOCKTIME_US` sets it
/// in microseconds; `0` parks as soon as the sense line is not already advanced
/// (maximally polite, higher wake latency). Unset uses [`DEFAULT_BLOCKTIME`].
fn decode_blocktime() -> Duration {
    static V: OnceLock<Duration> = OnceLock::new();
    *V.get_or_init(|| parse_decode_blocktime(std::env::var(DECODE_BLOCKTIME_ENV).ok().as_deref()))
}

/// Parse a [`DECODE_BLOCKTIME_ENV`] value, falling back to
/// [`DEFAULT_BLOCKTIME`] for anything unset or unparseable.
///
/// Split out from [`decode_blocktime`] so the policy is testable without the
/// environment. That is not a stylistic preference: `decode_blocktime` latches
/// into a `OnceLock` on first `worker_wait`, so a test that set the variable and
/// called it twice would compare the first value against itself and pass while
/// measuring nothing -- the same latched-control defect as #1736. Testing the
/// pure function cannot silently degrade that way, and `cargo test` runs a
/// binary's tests on parallel threads where `set_var` racing another thread's
/// `getenv` is a data race Rust 2024 forbids outright.
fn parse_decode_blocktime(raw: Option<&str>) -> Duration {
    raw.and_then(|raw| raw.trim().parse::<u64>().ok())
        .map_or(DEFAULT_BLOCKTIME, Duration::from_micros)
}

/// Snapshot timing when building the pool. Tests can override a single
/// pool on the building thread without mutating the process configuration.
fn worker_profile_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCE_WORKER_PROFILE.with(Cell::get) {
        return forced;
    }
    nxrt_tracer::profile::probes().workers
}

/// Process-wide monotonic origin for [`SpmdWorkerProfile`] timestamps. Only ever
/// read while profiling is on, and only to produce differences, so the origin
/// itself is arbitrary; it exists because `Instant` is not storable in an
/// `AtomicU64` and the publish timestamp has to cross threads.
fn profile_epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// Nanoseconds since [`profile_epoch`], saturating at `u64::MAX` (585 years).
fn profile_now_ns() -> u64 {
    u64::try_from(profile_epoch().elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Spin iterations the (single, never-idle) dispatcher busy-waits on the
/// completion counters before yielding. The dispatcher runs the barrier inline
/// and needs the workers' results the instant they land, so it spins before it
/// yields; the yields after the budget let a descheduled straggler worker get a
/// core under oversubscription, and are themselves bounded by
/// [`dispatcher_yields_before_park`].
const DISPATCHER_SPIN_BEFORE_YIELD: u32 = 1 << 12;

/// Default number of `sched_yield` calls the dispatcher makes, after its spin
/// budget, before parking on the completion futex.
///
/// This covers the case the yield backstop actually exists for -- a straggler
/// that is merely descheduled and needs a core to finish a shard that is nearly
/// done -- while bounding the cost when the shard is genuinely long. At roughly
/// a microsecond per yield on an idle core this is a window of order 100 us,
/// two orders of magnitude below the millisecond-scale dispatches where the
/// unbounded loop was burning a whole core, and comfortably above the wake
/// latency a park pays to replace it.
const DEFAULT_DISPATCHER_YIELDS_BEFORE_PARK: u32 = 128;

const DEFAULT_STEAL_TILES_PER_WORKER_NATIVE: usize = 4;
/// Minimum output columns in one dynamic tile. Keeps native/KAI GEMV calls
/// coarse enough that the extra atomic `fetch_add` scheduling is amortized.
const MIN_STEAL_OUTPUTS_PER_TASK: usize = 32;

/// Cache-line pad so per-node completion counters and per-worker park flags do
/// not false-share (which would reintroduce cross-socket coherency traffic).
#[repr(align(128))]
struct Padded<T>(T);

/// A type-erased decode job: run the shard for the given global worker index.
/// The data pointer is only dereferenced between [`SharedState::publish`] and the
/// matching dispatcher wait, so the borrowed closure always outlives its use.
#[derive(Clone, Copy)]
struct Job {
    data: *const (),
    call: unsafe fn(*const (), usize),
}

/// A node's two dispatcher-to-worker words, deliberately on one cache line.
///
/// `wake` is the word workers park on, so it has to advance for both a new op
/// and for shutdown -- shutdown must break a parked worker out, and bumping the
/// parked-on word is the only way to do that without a lost wakeup. That makes
/// `wake` ambiguous on its own: an advance means "wake up and look", not "there
/// is work", and *both* ways of resolving that ambiguity from a single word are
/// unsafe. Treat a shutdown bump as an op and the worker re-runs the previous
/// op's `Job`, whose closure lives on a stack frame that has already returned --
/// a use-after-free. Decide instead from the shutdown flag, and a dispatch that
/// lands just before a concurrent shutdown is abandoned unacknowledged, which
/// strands the dispatcher waiting on it forever.
///
/// So the two questions get two words: `wake` answers "should I wake up", `ops`
/// answers "is there an op I have not run yet". Only `ops` gates the `Job` read,
/// and only `publish` bumps it.
///
/// They share a `Padded` block rather than taking a line each because the
/// dispatcher writes both back to back and each woken worker reads both back to
/// back, so splitting them would add a second coherency miss per worker per op
/// -- at roughly 400 barriers per token that is a cost worth not paying for a
/// word that is only ever read beside its neighbour.
#[derive(Default)]
struct NodeSense {
    wake: AtomicU32,
    ops: AtomicU32,
    /// Number of workers currently committed to parking on `wake`.
    /// Maintained with a two-sided `SeqCst` handshake so `publish` skips the
    /// futex `wake_all` syscall when all workers are actively spinning.
    parked: AtomicU32,
    /// Nanoseconds since [`profile_epoch`] at which the current op was
    /// published, written by the dispatcher only while
    /// [`SharedState::profile_workers`] is set.
    ///
    /// Stored `Relaxed` *before* the `Release` bump of `ops`, so a worker whose
    /// `Acquire` load of `ops` observes the new op also observes this value: the
    /// release/acquire edge that already carries the job pointer carries this
    /// too, and it needs no ordering of its own.
    ///
    /// Lives on the sense line rather than on its own because it is written by
    /// the same thread, in the same instruction stream, as the two words beside
    /// it -- and, when profiling is off, never written at all, so it costs a
    /// disabled pool nothing.
    publish_ns: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpmdCounters {
    /// Ops published to the worker set through the barrier.
    pub dispatches: u64,
    /// Dispatches that found the single job slot already claimed and ran every
    /// shard inline on the calling thread instead. A direct nested-dispatch and
    /// concurrent-session signal: the pool serves one dispatcher at a time, so
    /// the surplus degrades to serial rather than racing.
    pub inline_dispatches: u64,
    /// Dispatches that arrived after [`SpmdDecodePools::shutdown`] had already
    /// joined the workers, and so ran every shard inline rather than publishing
    /// an op that nobody was left to acknowledge.
    ///
    /// Deliberately **not** folded into `inline_dispatches`: both degrade to
    /// serial, but one means "another dispatcher held the slot" (expected under
    /// nested dispatch or concurrent sessions) and the other means "this pool is
    /// dead and every decode from here on is single-threaded". Counting them
    /// together would hide a permanent cliff inside a transient one -- the same
    /// unverified-label failure as reporting a requested width as a realized
    /// one. Non-zero here is always a lifecycle bug in the embedder, not a
    /// tuning signal.
    pub post_shutdown_dispatches: u64,
    /// Times a worker's blocktime window caught the next op before it parked.
    ///
    /// Includes the case where the window expired but the op landed before the
    /// worker actually slept: no wake was paid, which is the distinction this
    /// pair of counters exists to draw.
    pub spin_hits: u64,
    /// Times a worker had to be woken from a futex park to observe an op.
    ///
    /// Counted when the observation completes rather than when the worker goes
    /// to sleep, so `spin_hits + parks` is **exactly** the number of
    /// op-observations: `dispatches * spawned_workers` at any point where no
    /// dispatch is in flight. That identity is what makes these assertable
    /// without timing. It holds while the pool is live; teardown bumps the same
    /// sense line to release the workers, and that bump is indistinguishable
    /// from an op here, so snapshots are taken before
    /// [`SpmdDecodePools::shutdown`].
    pub parks: u64,
    /// Times a parked worker woke without its node's sense having advanced and
    /// went back to sleep.
    ///
    /// Unlike `spin_hits` and `parks`, an increment here is not followed by a
    /// barrier acknowledgement, so it has no release edge to make it visible to
    /// a reader on another thread at a defined point. Treat it as eventually
    /// consistent: fine for a threshold or a rate, not for an exact assertion
    /// taken immediately after the wake.
    pub spurious_wakes: u64,
    /// Barriers where the dispatcher exhausted its spin budget waiting for the
    /// workers and yielded the core.
    ///
    /// **Strongly width- and regime-dependent; not an oversubscription signal.**
    /// The dispatcher publishes the op, computes its own shard when it has one,
    /// and only then spins on the completion counters, yielding once after
    /// `DISPATCHER_SPIN_BEFORE_YIELD` (~10 us). So a yield means the *last*
    /// worker lagged the dispatcher's own arrival at the barrier by more than
    /// that -- a statement about spread across workers, not about how long the
    /// op takes. Measured on an idle, un-oversubscribed host at zero gap:
    /// 0.004 yields per dispatch at width 4, ~0.9 at width 16, with the
    /// intervening widths non-monotonic. Read it as a straggler-spread
    /// indicator, and only ever against a fixed width.
    ///
    /// (Two earlier versions of this doc were wrong in opposite directions --
    /// first "only reachable when a worker is descheduled", then "any op longer
    /// than the spin budget yields, so it saturates at 1.0/dispatch". Both were
    /// reasoned from the code; the first was falsified by measuring at width 16
    /// and the second by measuring at width 4. Neither had been measured across
    /// the axis that actually moves it.)
    pub dispatcher_yields: u64,
}

/// One worker's counters, on its own cache line.
///
/// Per-worker rather than shared, and that is not micro-optimisation: these are
/// bumped once per worker per op, at roughly 400 barriers per token, so a single
/// shared line would take ~6400 contended RMWs per token at width 16. The module
/// already has a measurement of what that costs -- sharing a line with
/// [`SharedState::dispatching`] cost ~60% of dispatch latency (see its doc). An
/// exclusively-owned line stays in the owning core's L1 and the RMW is a few
/// nanoseconds.
#[derive(Default)]
struct WorkerCounters {
    spin_hits: AtomicU64,
    parks: AtomicU64,
    spurious_wakes: AtomicU64,
    /// Ops this worker retired *last* within its node -- i.e. the shard the
    /// dispatcher was still waiting on when every other shard was already done.
    ///
    /// Free: the barrier already computes it (the `fetch_sub` that returns 1 is
    /// by definition the last acknowledgement), so this adds one uncontended
    /// RMW on a line the worker owns, and only on the op it was last for. It is
    /// therefore on unconditionally, unlike the ns timings beside it.
    last_arrivals: AtomicU64,
    /// Ops for which `wake_ns`/`work_ns` below were both accumulated. Not equal
    /// to `spin_hits + parks`: those count *observations*, including the wake a
    /// worker pays for a shutdown bump, whereas an op is only timed here if it
    /// was actually run.
    timed_ops: AtomicU64,
    /// Summed nanoseconds from the dispatcher publishing an op to this worker
    /// observing it. The wake-latency half of a straggler.
    wake_ns: AtomicU64,
    /// Summed nanoseconds this worker spent inside its shard closure. The
    /// work-imbalance half of a straggler.
    work_ns: AtomicU64,
}

/// One worker's share of the barrier, for attributing a slow dispatch to a
/// *specific* worker rather than to the pool as a whole.
///
/// [`SpmdCounters`] sums across workers, which cannot distinguish "one worker is
/// consistently late" from "all workers are uniformly slower" -- and those have
/// different causes and different owners (a late single worker points at
/// placement, wakeup or a co-tenant on one CPU; uniform slowness points at the
/// kernel or at memory). No aggregate counter can separate them, which is why
/// this exists.
///
/// `last_arrivals` is always populated. `wake_ns`/`work_ns`/`timed_ops` are zero
/// unless the pool was built with `NXRT_PROFILE=workers` set, because they cost
/// two clock reads per worker per op (~4% at width 12 on a 400-barrier token)
/// and must not be paid by production.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpmdWorkerProfile {
    /// Global worker index. Spawned workers only; the dispatcher's own shard
    /// never waits on the barrier and has no entry.
    pub worker: usize,
    /// The CPU this worker is pinned to, or `None` if unpinned or the pin
    /// failed. Same realized-not-requested semantics as
    /// [`SpmdDecodePools::worker_cpus`].
    pub cpu: Option<usize>,
    /// See [`SpmdCounters::spin_hits`].
    pub spin_hits: u64,
    /// See [`SpmdCounters::parks`].
    pub parks: u64,
    /// See [`SpmdCounters::spurious_wakes`].
    pub spurious_wakes: u64,
    /// Ops this worker was the last in its node to retire. Summed over a node's
    /// workers this equals that node's dispatch count exactly, which is what
    /// makes an *uneven* distribution meaningful: with `w` workers, chance alone
    /// gives each `1/w` of them.
    pub last_arrivals: u64,
    /// Ops contributing to `wake_ns` and `work_ns`. Zero when profiling is off.
    pub timed_ops: u64,
    /// Summed publish-to-observe latency, nanoseconds. Zero when profiling is
    /// off.
    pub wake_ns: u64,
    /// Summed in-shard time, nanoseconds. Zero when profiling is off.
    pub work_ns: u64,
}

/// Dispatcher-side counters. Bumped by whichever thread owns the barrier, at
/// most once per op, and never touched from a worker's wait loop.
#[derive(Default)]
struct DispatchCounters {
    dispatches: AtomicU64,
    inline_dispatches: AtomicU64,
    post_shutdown_dispatches: AtomicU64,
    dispatcher_yields: AtomicU64,
}

/// State shared between the dispatcher (the engine thread running the forward)
/// and the persistent worker threads.
struct SharedState {
    /// Per-node sense counter, bumped once per dispatched op; a node's workers
    /// wait for *their* node's counter to advance. This is a **sense-reversing
    /// barrier** generalised from a 1-bit phase to a monotonic `u32`: each op has
    /// a strictly-increasing sense value, so barrier reuse across the ~400
    /// barriers/token can never race (no ABA -- wrap needs 2^32 barriers while a
    /// worker sleeps through exactly that many, which is impossible). Splitting it
    /// **per node** is the key locality fix: every worker spins on / futex-waits
    /// on its own node's line, so there is no single shared cache line ping-ponging
    /// across the UPI link between sockets.
    node_sense: Vec<Padded<NodeSense>>,
    /// The current op, published before the sense counters bump and read after the
    /// bump is observed (release/acquire pairing on `node_sense`).
    job: UnsafeCell<Option<Job>>,
    /// Outstanding worker acknowledgements for the current op, one counter per
    /// node so the dispatcher only reads each node's own (mostly node-local)
    /// line instead of an N-way shared barrier.
    node_pending: Vec<Padded<AtomicUsize>>,
    /// The node each global worker index belongs to (drives which pending
    /// counter it decrements and which sense line it waits on).
    worker_node: Vec<usize>,
    /// Count of workers that have entered their loop and are ready to receive
    /// ops. `build` blocks until this reaches `total_workers` so no dispatch can
    /// race a not-yet-started worker (which would miss the op and hang the
    /// barrier).
    ready: AtomicUsize,
    /// Nonzero after a worker panics while running an op (`worker_index + 1`).
    /// A poisoned pool rejects this and every later dispatch instead of hanging
    /// forever waiting for a worker that has unwound.
    poisoned_worker: AtomicUsize,
    /// Set while one thread owns the publish/wait protocol above.
    ///
    /// `job` is a **single slot** and the `node_pending` counters are a single
    /// barrier, so the whole `publish` -> `wait` sequence is one critical
    /// section over the entire worker set. Two threads running it at once would
    /// overwrite each other's job pointer and both sets of workers would run
    /// whichever closure landed last -- producing *silently wrong tensors*
    /// rather than a crash or a hang, since each shard writes a disjoint output
    /// region and the barrier still balances.
    ///
    /// [`SpmdDecodePools::dispatch`] claims this with a compare-exchange and
    /// runs the shards inline when the claim fails, so a second dispatcher
    /// degrades to serial instead of corrupting the first. This also makes a
    /// re-entrant dispatch (a shard closure that itself dispatches) run inline
    /// rather than deadlock against the barrier it is already inside.
    ///
    /// Padded onto its own line, which is not optional. It is written twice per
    /// op by the dispatcher while every worker polls `shutdown` in its wait
    /// loop, so sharing a line with those fields makes each claim invalidate
    /// all 16 workers' copies. Empty 16-worker dispatch, best of 7 x 20k,
    /// three alternating rounds:
    ///
    /// | variant | ns/dispatch |
    /// |---|---|
    /// | ungated (pre-fix) | 908 / 903 / 907 |
    /// | gated, padded | 898 / 881 / 898 |
    /// | gated, unpadded | 1452 / 1497 / 1432 |
    ///
    /// Padded, the gate costs nothing measurable. Unpadded it costs ~60%, which
    /// at ~400 barriers per token is ~230 us/token of pure coherency traffic.
    dispatching: Padded<AtomicBool>,
    shutdown: AtomicBool,
    /// Count of workers that have left [`worker_loop`] for good.
    ///
    /// The mirror of `ready`: `ready` makes "the workers have started" an
    /// observable fact that `build` can block on, and this makes "the workers
    /// have stopped" one that a teardown test can assert on. Without it the
    /// only evidence of a completed teardown is the absence of thread names in
    /// `/proc/self/task`, and a joined thread's entry lingers there for a short
    /// window after `join` returns -- the futex that unblocks `join` is
    /// signalled at `mm_release`, before the task is unhashed -- so an
    /// assertion on that count is a race under load rather than an invariant.
    /// This counter is ordered by the join itself and cannot lag it.
    ///
    /// One `fetch_add` per worker per process, so the cost is not on any path
    /// that runs more than once.
    workers_exited: AtomicUsize,
    /// Workers [`SpmdDecodePools::shutdown`] gave up waiting for and left
    /// unjoined, because they had not counted themselves out of
    /// [`Self::workers_exited`] before [`shutdown_join_timeout`] expired.
    ///
    /// Nonzero means the pool is torn down but some thread of it is still
    /// alive, so it is the observable a teardown test asserts the give-up path
    /// on -- and, just as importantly, the observable a *healthy* teardown test
    /// asserts is zero. A give-up branch reported only by a log line is one
    /// nobody can prove was not taken.
    workers_abandoned: AtomicUsize,
    /// Whether the per-worker ns timings are collected. Latched per *pool*, not
    /// per process (see [`worker_profile_enabled`]), and immutable after build so
    /// every read is a plain load of a shared read-only word.
    profile_workers: bool,
    /// One padded counter block per *spawned* worker, indexed by global worker
    /// index. The dispatcher's own shard (global index `total_threads`) never
    /// enters [`SharedState::worker_wait`], so it has no entry here.
    worker_counters: Vec<Padded<WorkerCounters>>,
    dispatch_counters: Padded<DispatchCounters>,
    /// Bumped by the worker that retires the last outstanding shard of an op, so
    /// a dispatcher that parked in [`SharedState::wait`] can be woken.
    ///
    /// Separate from `node_sense`, which runs the other direction (dispatcher to
    /// workers). Only the *last* worker of an op touches this, so it is one
    /// extra RMW per dispatch, not per worker. Each node's last worker does also
    /// scan every node's pending counter on its way here, so the full per-op cost
    /// is `node_count` scans plus the one RMW -- immaterial at the one or two
    /// nodes a decode pool actually builds.
    completion_sense: Padded<AtomicU32>,
    /// Set while the dispatcher is parked, or committed to parking, on
    /// `completion_sense`. Lets the completing worker skip the `wake` syscall
    /// entirely in the common case where the dispatcher is still spinning.
    dispatcher_parked: Padded<AtomicBool>,
}

// SAFETY: `job` is a raw pointer guarded by the publish/observe protocol on
// `node_sense`; it is only read by workers while the dispatcher blocks in
// `dispatch`, so the pointee outlives every access. All other fields are atomics.
unsafe impl Sync for SharedState {}
unsafe impl Send for SharedState {}

impl SharedState {
    /// Publish `job` for `node_pending[node] = counts[node]` workers, then wake
    /// each node's sleeping workers with a single futex `wake` per node. Must be
    /// paired with [`SharedState::wait`].
    fn publish(&self, job: Job, counts: &[usize]) {
        // Publish the job pointer, then the per-node counts, before the sense
        // bumps make them visible to workers.
        unsafe {
            *self.job.get() = Some(job);
        }
        for (counter, &count) in self.node_pending.iter().zip(counts) {
            counter.0.store(count, Ordering::Release);
        }
        // Advance each node's sense (Release) so the job + count writes above are
        // visible to any worker that observes the new sense (Acquire), then wake
        // that node's parked workers. `wake` is a single futex_wake(i32::MAX) per
        // node -- one syscall releases the whole node, not an O(workers) unpark
        // fan-out. A worker that raced into parking re-checks the sense under the
        // futex guard, so this ordering (bump-then-wake) loses no wakeup: if the
        // worker armed `wait(last_seen)` before this bump it wakes here; if it
        // armed after, `wait` sees the advanced sense and returns without sleeping.
        for (node, sense) in self.node_sense.iter().enumerate() {
            if counts.get(node).copied().unwrap_or(0) == 0 {
                continue;
            }
            // Ordered before the `ops` bump for the same reason the counts above
            // are: the Release/Acquire pair on `ops` is what publishes it.
            if self.profile_workers {
                sense
                    .0
                    .publish_ns
                    .store(profile_now_ns(), Ordering::Relaxed);
            }
            // Ordered before the wake bump so a worker that observes the wake
            // (Acquire) also observes this.
            sense.0.ops.fetch_add(1, Ordering::Release);
            // `SeqCst` pairs with the worker's `parked.fetch_add(1, SeqCst)` +
            // `wake.load(SeqCst)` re-check so no worker can enter futex sleep
            // without `publish` observing `parked != 0`.
            sense.0.wake.fetch_add(1, Ordering::SeqCst);
            if sense.0.parked.load(Ordering::SeqCst) != 0 {
                atomic_wait::wake_all(&sense.0.wake);
            }
        }
    }

    /// Spin-wait until every node's workers have finished the published op.
    ///
    /// There is exactly one dispatcher at a time -- enforced by
    /// [`SharedState::dispatching`], which callers claim through
    /// [`DispatchClaim::try_claim`] before publishing. It wants the results the
    /// instant they land, so it spins first; but it must not spin *forever*.
    ///
    /// # Why this parks
    ///
    /// This loop used to call `thread::yield_now()` on **every** iteration once
    /// past `DISPATCHER_SPIN_BEFORE_YIELD`, with no upper bound -- so the
    /// dispatcher hammered `sched_yield` for the entire remaining duration of
    /// every dispatch it did not win the race on. That is a syscall storm
    /// proportional to the shard length, not to the wake latency it was there to
    /// hide. Measured on llama int4 `accuracy_level=0` decode, zero inter-token
    /// gap, one worker per physical core, quiet host:
    ///
    /// | width | wall ms/token | **sys** ms/token | dispatches/token |
    /// |---|---|---|---|
    /// | 2 | 35.7 | **16.0** | 5 |
    /// | 3 | 23.9 | **12.0** | 5 |
    /// | 4 | 18.0 | **10.2** | 5 |
    ///
    /// At width 2 that is 3.2 ms of kernel time per dispatch against a ~7 ms
    /// dispatch -- an entire core burned to produce nothing, with roughly 45% of
    /// it inside `sched_yield` itself and the rest spent spinning between the
    /// calls. The `sys` column is the part that is unambiguously attributable, so
    /// it is the one quoted.
    ///
    /// Note this is *not* the same loop as [`SharedState::worker_wait`], where
    /// substituting spinning for yielding was measured to be a wash (kernel time
    /// down, user time up by the same amount, total CPU flat). That result does
    /// not transfer: a worker that stops yielding still burns its core in user
    /// mode, whereas a dispatcher that *parks* burns nothing at all. Spinning
    /// harder here would only relabel the waste from `sys` to `user`.
    ///
    /// So the escalation is now bounded: spin, then a fixed number of yields to
    /// cover the short waits that a park would only slow down, then park on
    /// `completion_sense` until the last worker retires the op. The yield budget
    /// is [`dispatcher_yields_before_park`].
    fn wait(&self) {
        self.wait_with_yield_budget(DEFAULT_DISPATCHER_YIELDS_BEFORE_PARK);
    }

    fn wait_with_yield_budget(&self, yield_budget: u32) {
        let mut spins = 0u32;
        let mut yielded = false;
        let mut yields = 0u32;
        loop {
            if self.all_workers_done() {
                return;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins < DISPATCHER_SPIN_BEFORE_YIELD {
                continue;
            }
            if !yielded {
                yielded = true;
                self.dispatch_counters
                    .0
                    .dispatcher_yields
                    .fetch_add(1, Ordering::Relaxed);
            }
            if yields < yield_budget {
                yields = yields.saturating_add(1);
                thread::yield_now();
                continue;
            }
            self.park_until_complete();
        }
    }

    fn all_workers_done(&self) -> bool {
        self.node_pending
            .iter()
            .all(|counter| counter.0.load(Ordering::Acquire) == 0)
    }

    /// Block on `completion_sense` until a worker signals that the op is done.
    ///
    /// The handshake with [`SharedState::signal_completion`] is the standard
    /// two-sided futex protocol, and both sides need `SeqCst` on the
    /// store-then-load pair or a wakeup can be lost: the dispatcher publishes
    /// `dispatcher_parked` then reads `completion_sense`, while the worker
    /// publishes `completion_sense` then reads `dispatcher_parked`. If either
    /// side's store were allowed to sink past its load, both could conclude the
    /// other had not arrived -- the worker skipping the `wake` while the
    /// dispatcher commits to the sleep. `atomic_wait::wait` re-checks the value
    /// under the futex bucket lock, so a bump that lands inside the call itself
    /// returns immediately rather than sleeping.
    ///
    /// That pair is necessary but *not* the whole argument: it only orders the
    /// dispatcher against a worker that reaches the bump. The separate reason
    /// some worker always does reach it lives on
    /// [`SharedState::signal_completion`]. The `all_workers_done` call here is
    /// only a fast-path gate and may stay `Acquire` -- missing a late store just
    /// costs a park that the guaranteed bump then ends.
    fn park_until_complete(&self) {
        let observed = self.completion_sense.0.load(Ordering::SeqCst);
        self.dispatcher_parked.0.store(true, Ordering::SeqCst);
        if !self.all_workers_done() && self.completion_sense.0.load(Ordering::SeqCst) == observed {
            atomic_wait::wait(&self.completion_sense.0, observed);
        }
        self.dispatcher_parked.0.store(false, Ordering::SeqCst);
    }

    /// Called by the worker that brought its node's pending count to zero. Wakes
    /// a parked dispatcher, and does nothing but one relaxed check when the
    /// dispatcher is still spinning -- which is the common case.
    ///
    /// The opening fence is load-bearing on any weakly ordered target, and its
    /// absence is a deadlock rather than a slowdown. Each node's last worker
    /// arrives here having just stored zero to *its own* counter and about to
    /// load *every other* node's counter, which is the store-buffering shape: with
    /// nothing but the release store and acquire loads, two nodes' last workers
    /// may each read the other's pre-decrement value, so neither passes the gate
    /// below, nobody bumps `completion_sense`, and a dispatcher that has already
    /// parked sleeps until the process ends. The fence puts every such arrival
    /// into one total order, and the worker whose fence is last in it is
    /// sequenced after all the other zero stores, so it cannot miss them --
    /// giving at least one signaller for any node count. `x86_64` hides this
    /// because the `lock`-prefixed decrement is already a full barrier; `aarch64`
    /// does not. It costs one fence per node per op and only on the path that was
    /// about to signal anyway, so it is off the per-worker fast path entirely.
    fn signal_completion(&self) {
        fence(Ordering::SeqCst);
        if !self.all_workers_done() {
            return;
        }
        self.completion_sense.0.fetch_add(1, Ordering::SeqCst);
        if self.dispatcher_parked.0.load(Ordering::SeqCst) {
            atomic_wait::wake_all(&self.completion_sense.0);
        }
    }

    /// Wait for the next op published to `node` (its sense advancing past
    /// `last_seen`) or for shutdown, then return the observed sense value; the
    /// caller re-checks `shutdown`.
    ///
    /// KMP_BLOCKTIME-style bounded active spin then futex park. Phase 1 busy-waits
    /// (crossbeam-`Backoff`-style `spin_loop` ramp into `yield_now`) for up to
    /// `blocktime`, catching the common immediately-ready barrier release with the
    /// lowest latency. Phase 2 parks on the futex once idle past the window.
    ///
    /// No lost wakeup: `atomic_wait::wait(sense, last_seen)` sleeps only while the
    /// sense still equals `last_seen`; the kernel re-checks it under the futex
    /// bucket lock, so a [`SharedState::publish`] bump that races the arm makes
    /// `wait` return immediately instead of sleeping. The Acquire load pairs with
    /// publish's Release bump to make the job pointer and pending counts visible.
    fn worker_wait(
        &self,
        node: usize,
        global_index: usize,
        last_seen: u32,
        blocktime: Duration,
    ) -> u32 {
        let counters = &self.worker_counters[global_index].0;
        let node_sense = &self.node_sense[node].0;
        let sense = &node_sense.wake;
        // Phase 1: bounded active spin (blocktime), spin_loop ramping into yield.
        let mut spins = 0u32;
        let start = Instant::now();
        // Zero, so the phase still offers the core on the iteration it begins
        // at -- the yield is rate-limited from then on, not delayed to start.
        let mut next_yield = Duration::ZERO;
        loop {
            let current = sense.load(Ordering::Acquire);
            if current != last_seen {
                counters.spin_hits.fetch_add(1, Ordering::Relaxed);
                return current;
            }
            if self.shutdown.load(Ordering::Acquire) {
                return current;
            }
            spins = spins.wrapping_add(1);
            if spins < SPIN_LOOP_BUDGET {
                std::hint::spin_loop();
            } else if spins.is_multiple_of(YIELD_CLOCK_STRIDE) {
                // Check the clock on a *spin* stride, and yield on a time
                // interval rather than on every iteration.
                //
                // #1825 removed a stride from this deadline because it was a
                // stride of **yields**: `SPIN_LOOP_BUDGET` (4096) is a multiple
                // of 64, so the phase checked the deadline on its first yield
                // and then went blind for 64 more, each costing microseconds to
                // milliseconds under contention. That correction stands and is
                // strengthened here, not undone -- the stride below is 64 pure
                // `spin_loop`s, ~640ns, so the deadline is now evaluated far
                // more often in wall-clock terms than "on every yield" ever
                // achieved.
                //
                // What changes is the yield rate. Yielding on every iteration
                // assumes there is somebody to yield *to*. On the cpuset a
                // decode budget confines the process to, there is not: every
                // other runnable thread is a peer in this same loop, so
                // `sched_yield` finds nothing else eligible, returns
                // immediately, and releases nothing -- while still paying a
                // syscall and a full scheduler pass. Measured at width 16 on a
                // 16-CPU cpuset, that loop held **2.59 of 16 cores in the
                // kernel** (n=20 runs, range 2.29-3.07) and bought no
                // throughput: 21.0 tokens/s per user-core against 21.6 with the
                // window disabled outright, a gap inside the A/A null envelope
                // of a 10-round paired run.
                //
                // A time interval keeps the politeness the phase was written
                // for -- an oversubscribed host still gets the core offered
                // ~10 times per default window -- at 1/39th of the syscalls:
                // 14896 yields per 20ms window before, 384 after. Measured
                // 2.61 -> 0.22 of 16 cores in the kernel, with throughput
                // unchanged (279.6 -> 276.2 tokens/s median over 20 runs each,
                // inside the A/A null). `Instant::now()` is a vDSO read (32ns
                // on this host) against a yield that costs 1214ns even
                // uncontended, so reading the clock is the cheap half of this
                // loop and the yield is the expensive half. That is the ratio
                // the rate limit is sized on.
                let elapsed = start.elapsed();
                if elapsed >= blocktime {
                    break;
                }
                if elapsed >= next_yield {
                    thread::yield_now();
                    #[cfg(test)]
                    slow_yield();
                    next_yield = elapsed + YIELD_INTERVAL;
                }
            } else {
                std::hint::spin_loop();
            }
        }
        // Phase 2: park on the futex until the sense advances (or shutdown wakes
        // us via its own sense bump). Re-check under the guard for no lost wakeup.
        //
        // `parks` is counted when the observation *completes*, not when the
        // worker goes to sleep. That is what makes `spin_hits + parks` exactly
        // the number of op-observations: counting at sleep time would leave a
        // worker parked for a not-yet-published op counted against a dispatch
        // that has not happened, and any snapshot would be off by up to one per
        // worker. It also measures closer to the quantity that matters -- wakes
        // that served an op -- rather than sleeps entered. Not *exactly* wake
        // latency paid: a publish landing during the `wait` call itself returns
        // from the futex immediately, with no real sleep, and still counts here.
        // That race is narrow and does not affect the identity (still counted
        // once), but `parks` is an upper bound on wakes paid, not an equality.
        //
        // An observation can also land *here* without the worker ever sleeping:
        // the window expires, and the publish lands in the gap between breaking
        // out of phase 1 and the first check below. That worker paid no wake, so
        // it is a spin hit. Attributing it to neither (the obvious reading of
        // "phase 2 means parked") silently drops an observation, which is how
        // this branch was found -- the accounting identity failed under a loaded
        // runner, where the race is wide enough to hit.
        struct ParkGuard<'a>(&'a AtomicU32);
        impl Drop for ParkGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let mut parked = false;
        let mut _park_guard: Option<ParkGuard<'_>> = None;
        loop {
            let current = sense.load(Ordering::Acquire);
            if current != last_seen {
                if parked {
                    counters.parks.fetch_add(1, Ordering::Relaxed);
                } else {
                    counters.spin_hits.fetch_add(1, Ordering::Relaxed);
                }
                return current;
            }
            if self.shutdown.load(Ordering::Acquire) {
                return current;
            }
            if _park_guard.is_none() {
                node_sense.parked.fetch_add(1, Ordering::SeqCst);
                _park_guard = Some(ParkGuard(&node_sense.parked));
                // Re-check `sense` and `shutdown` after publishing `parked`
                // with `SeqCst` so `publish` cannot skip `wake_all` while we
                // commit to sleeping.
                let recheck = sense.load(Ordering::SeqCst);
                if recheck != last_seen {
                    counters.spin_hits.fetch_add(1, Ordering::Relaxed);
                    return recheck;
                }
                if self.shutdown.load(Ordering::SeqCst) {
                    return recheck;
                }
            } else {
                // Woken with the sense unchanged: a spurious futex wake, or a
                // `wake_all` aimed at a sibling that had not yet re-armed.
                counters.spurious_wakes.fetch_add(1, Ordering::Relaxed);
            }
            parked = true;
            atomic_wait::wait(sense, last_seen);
        }
    }

    /// Block until no dispatch holds the pool's single publish slot, so a
    /// teardown cannot land in the middle of one.
    ///
    /// `publish` commits each node's pending count *before* it bumps that node's
    /// `ops`, so there is a window inside `publish` where a shard is already
    /// outstanding but no worker can yet see that it exists. A shutdown landing
    /// in that window is invisible to the `ops` gate in `worker_loop`: the
    /// worker correctly concludes it has no op to run, sees the flag, and
    /// leaves -- while the count it never decremented keeps the dispatcher in
    /// `wait` forever. Splitting the sense words cannot close this one, because
    /// the whole point is that the op has not been announced yet.
    ///
    /// Waiting for the claim closes it instead: `dispatch` holds it from before
    /// `publish` until after `wait` returns, so once it is free every committed
    /// count has already been retired. This cannot deadlock against a dispatcher
    /// blocked in `wait`, because that dispatcher is waiting on *workers*, which
    /// are still running -- the stop flag is not set until after this returns.
    ///
    /// Returns whether the pool actually went quiet within the bound.
    fn await_quiescent_dispatch(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(claim) = DispatchClaim::try_claim(self) {
                // Dropped immediately: holding it across the flag store would
                // deadlock any dispatcher that is about to claim it, and the
                // flag alone is enough once the pool is quiet.
                drop(claim);
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            thread::yield_now();
        }
    }

    /// Flag shutdown, but not while a dispatch is mid-`publish`.
    ///
    /// The wait is what makes the flag safe to set; the two belong together, so
    /// they live in one function rather than as two statements a later edit can
    /// separate or reorder. Bounded, so a wedged dispatcher degrades teardown to
    /// the pre-existing behaviour with a warning instead of hanging it.
    ///
    /// Returns whether the pool went quiet before the flag went up.
    fn begin_shutdown(&self, timeout: Duration) -> bool {
        let quiet = self.await_quiescent_dispatch(timeout);
        self.shutdown.store(true, Ordering::SeqCst);
        quiet
    }

    fn counters(&self) -> SpmdCounters {
        let dispatch = &self.dispatch_counters.0;
        let mut counters = SpmdCounters {
            dispatches: dispatch.dispatches.load(Ordering::Relaxed),
            inline_dispatches: dispatch.inline_dispatches.load(Ordering::Relaxed),
            post_shutdown_dispatches: dispatch.post_shutdown_dispatches.load(Ordering::Relaxed),
            dispatcher_yields: dispatch.dispatcher_yields.load(Ordering::Relaxed),
            ..SpmdCounters::default()
        };
        for worker in &self.worker_counters {
            counters.spin_hits += worker.0.spin_hits.load(Ordering::Relaxed);
            counters.parks += worker.0.parks.load(Ordering::Relaxed);
            counters.spurious_wakes += worker.0.spurious_wakes.load(Ordering::Relaxed);
        }
        counters
    }

    fn worker_profiles(&self, cpus: &[Option<usize>]) -> Vec<SpmdWorkerProfile> {
        self.worker_counters
            .iter()
            .enumerate()
            .map(|(worker, counters)| SpmdWorkerProfile {
                worker,
                cpu: cpus.get(worker).copied().flatten(),
                spin_hits: counters.0.spin_hits.load(Ordering::Relaxed),
                parks: counters.0.parks.load(Ordering::Relaxed),
                spurious_wakes: counters.0.spurious_wakes.load(Ordering::Relaxed),
                last_arrivals: counters.0.last_arrivals.load(Ordering::Relaxed),
                timed_ops: counters.0.timed_ops.load(Ordering::Relaxed),
                wake_ns: counters.0.wake_ns.load(Ordering::Relaxed),
                work_ns: counters.0.work_ns.load(Ordering::Relaxed),
            })
            .collect()
    }

    fn panic_if_poisoned(&self) {
        let poisoned = self.poisoned_worker.load(Ordering::Acquire);
        if poisoned != 0 {
            let worker = poisoned - 1;
            panic!(
                "persistent SPMD decode worker {worker} panicked while executing a decode op; \
                 the pool is poisoned and cannot continue. Disable \
                 NXRT_CPU_DECODE_PERSISTENT_POOL or restart the process"
            );
        }
    }
}

/// Exclusive ownership of the pool's single job slot and barrier.
///
/// Claiming and releasing live together here so the two halves cannot drift
/// apart: the only way to construct one is [`DispatchClaim::try_claim`], and
/// `Drop` releases on every exit including an unwind. A leaked claim would send
/// every later dispatch inline forever, so the panic path matters.
struct DispatchClaim<'a> {
    shared: &'a SharedState,
}

/// How long [`SharedState::await_quiescent_dispatch`] waits for an in-flight
/// dispatch before giving up and tearing down anyway.
///
/// Bounded rather than unbounded on purpose: a dispatcher wedged for an
/// unrelated reason must not convert into a teardown that never returns. Giving
/// up degrades to the pre-existing behaviour (a possibly stranded dispatcher),
/// which is strictly better than hanging every shutdown behind one bad op.
const SHUTDOWN_DISPATCH_QUIESCE: Duration = Duration::from_secs(5);

/// How long [`SpmdDecodePools::shutdown`] waits for every worker to count
/// itself out before it stops waiting and abandons the unjoined ones.
///
/// This bounds the *last* wait in the pool's life, which until #2123 had no
/// bound at all: `shutdown` ended in `handle.join()` per worker, so one worker
/// that never left its loop hung teardown forever. That hang is worse than a
/// deadlock, because the pool's other workers keep spinning in their blocktime
/// window while the joiner blocks -- the process pins cores and never exits,
/// which reads as work rather than as a fault.
///
/// Generous on purpose. Workers leave within microseconds of observing the stop
/// flag, so a teardown that reaches this deadline is reporting a broken pool,
/// not a slow one -- the same reasoning as [`POOL_READY_TIMEOUT`] at the other
/// end of the pool's life. It is a liveness backstop, not a performance bound.
const SHUTDOWN_JOIN_TIMEOUT: Duration = Duration::from_secs(30);

/// Read on the thread calling [`SpmdDecodePools::shutdown`], which is where the
/// test override below is set, for the same reason [`pool_ready_timeout`] is
/// read on the builder thread.
fn shutdown_join_timeout() -> Duration {
    #[cfg(test)]
    {
        let ms = SHUTDOWN_JOIN_TIMEOUT_MS.with(Cell::get);
        if ms > 0 {
            return Duration::from_millis(ms);
        }
    }
    SHUTDOWN_JOIN_TIMEOUT
}

impl<'a> DispatchClaim<'a> {
    /// Take exclusive ownership, or `None` if another thread already holds it.
    ///
    /// Acquire on success pairs with the Release in `Drop`, so the new owner
    /// observes the previous op's completion before overwriting the job slot.
    fn try_claim(shared: &'a SharedState) -> Option<Self> {
        shared
            .dispatching
            .0
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Self { shared })
    }
}

impl Drop for DispatchClaim<'_> {
    fn drop(&mut self) {
        self.shared.dispatching.0.store(false, Ordering::Release);
    }
}

/// What happened when a worker tried to take the CPU its plan named.
///
/// Three states because "no pin was asked for" and "a pin was asked for and did
/// not happen" are different facts with different consequences, and folding
/// either into success is the bug this whole type exists to prevent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinAttempt {
    /// The plan left this worker unpinned, so nothing was attempted.
    NotRequested,
    /// The pin call returned success. Note carefully: this is the call's
    /// *claim*, and on its own it proves nothing -- see
    /// [`WorkerPlacement::observed`] for what the kernel actually did.
    Applied,
    /// The pin call returned an error, including targets that have no affinity
    /// mechanism and say so.
    Failed,
}

/// One spawned worker's realized placement, recorded by that worker about
/// itself immediately after its pin attempt.
///
/// Every field is either something the worker did or something the worker
/// asked the kernel; none of it is copied from the plan after the fact. That
/// separation is the whole point. A placement report assembled on the builder
/// thread from the assignment it just handed out is a restatement of the
/// request, and it stays true when the pinning underneath it has stopped
/// working.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerPlacement {
    /// The worker's OS thread id, or `None` where the target exposes none.
    /// Present so a report can be correlated with `/proc/self/task/<tid>` by a
    /// human or an external tool.
    pub tid: Option<i64>,
    /// The CPU the plan named for this worker, `None` if it planned no pin.
    pub attempted_cpu: Option<usize>,
    /// What the pin call reported.
    pub attempt: PinAttempt,
    /// What the worker's own affinity mask actually was afterwards, or
    /// [`crate::decode_affinity::ObservedAffinity::NotQueried`] when affinity
    /// was explicitly off and no affinity API was called.
    pub observed: crate::decode_affinity::ObservedAffinity,
}

impl WorkerPlacement {
    /// The single CPU this worker is actually confined to, if it is confined to
    /// one at all. A multi-bit mask is not a pin regardless of what was asked
    /// for: the scheduler may use any CPU in it.
    pub fn realized_cpu(&self) -> Option<usize> {
        self.observed.pinned_cpu()
    }

    /// Does the observed mask match the pin this worker reports having taken?
    ///
    /// `None` when unanswerable (nothing was pinned here, or the mask could not
    /// be read). `Some(false)` is the #1792 shape in miniature: a worker that
    /// believes it is on a CPU the kernel never put it on.
    pub fn report_is_honest(&self) -> Option<bool> {
        let observed = self.observed.cpus()?;
        match (self.attempt, self.attempted_cpu) {
            (PinAttempt::Applied, Some(cpu)) => Some(observed == [cpu]),
            // A retracted or absent pin claims nothing, so there is nothing to
            // contradict -- but it must not be scored as honest *success*
            // either, hence `None` rather than `Some(true)`.
            _ => None,
        }
    }

    /// Does this worker assert a placement that something could contradict?
    ///
    /// The difference between the two kinds of `None` [`Self::report_is_honest`]
    /// returns, and the whole reason the pool-level verdict can be precise: a
    /// worker that never asked for a pin claims nothing and cannot be lying,
    /// while a worker that claims an applied pin and whose mask cannot be read
    /// is an *unverified claim*. Only the second has to withdraw a verdict.
    pub fn claims_a_pin(&self) -> bool {
        matches!(self.attempt, PinAttempt::Applied) && self.attempted_cpu.is_some()
    }
}

/// Why a realized-placement question could not be answered.
///
/// Named individually so a caller can fail closed on the ones that mean "this
/// host should have been able to answer" while still skipping the ones that
/// mean "no mechanism exists here". Collapsing them into one `None` is what
/// lets a regression hide inside a legitimate skip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementBlindSpot {
    /// The target has no per-thread affinity query at all (macOS and friends).
    AffinityQueryUnsupported,
    /// The query exists on this target but failed at runtime.
    AffinityQueryFailed,
    /// Core topology could not be detected, so siblings are unknown.
    TopologyUndetected,
}

/// Whether the pool's workers *are* -- as observed, not as planned -- one per
/// physical core.
///
/// Deliberately not `Option<bool>`. The old predicate returned `None` for both
/// "nothing was pinned" and "we could not tell", and every caller then wrote
/// `if let Some(ok) = ...`, which silently treats "could not tell" as "nothing
/// to assert". That is a guard switched off by the failure it guards against.
/// Here the unanswerable cases carry a reason and are trivially distinguishable
/// from [`Self::OneWorkerPerPhysicalCore`], which is the *only* success.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RealizedPlacement {
    /// Every worker is confined to a single CPU and no two of those CPUs share
    /// a physical core's front end.
    OneWorkerPerPhysicalCore,
    /// At least two workers can run on the same physical core -- either they
    /// landed on sibling CPUs, or one of them is not confined to a single CPU
    /// and so may land anywhere, including on top of a pinned peer.
    SharedCore,
    /// No worker is pinned, so the pool makes no placement claim to check.
    Unpinned,
    /// The question could not be answered, and this is never success.
    Unobservable(PlacementBlindSpot),
}

impl RealizedPlacement {
    /// True only for [`Self::OneWorkerPerPhysicalCore`].
    ///
    /// Provided so callers cannot accidentally write `!= SharedCore` and thereby
    /// count an unobservable pool as placed.
    pub fn is_one_worker_per_physical_core(&self) -> bool {
        matches!(self, Self::OneWorkerPerPhysicalCore)
    }
}

/// [`SpmdDecodePools::realized_placement`]'s decision, over supplied evidence.
///
/// Split out from the pool for the same reason
/// `core_topology::topology_or_fail_closed` takes its input as an argument: the
/// interesting cases here -- a target with no affinity query, a query that
/// failed, an undetectable topology -- cannot be produced on demand by building
/// a real pool on the hosts this suite runs on. A predicate reachable only
/// through a real pool is a predicate whose blind-spot handling nothing proves,
/// and blind-spot handling is the entire point of this type.
///
/// A global toggle would not do: the lib test binary is multi-threaded, so
/// unrelated tests building pools concurrently would observe the injected state
/// at random.
fn realized_placement_of(
    placements: &[WorkerPlacement],
    topology: Option<&crate::core_topology::CoreTopology>,
) -> RealizedPlacement {
    if placements.is_empty()
        || placements
            .iter()
            .all(|placement| placement.attempt == PinAttempt::NotRequested)
    {
        return RealizedPlacement::Unpinned;
    }
    // Answer the "we cannot see" cases before the "it is wrong" cases, so a
    // blind spot is never reported as a defect and -- far more importantly --
    // never as a success.
    for placement in placements {
        match &placement.observed {
            crate::decode_affinity::ObservedAffinity::NotQueried => {}
            crate::decode_affinity::ObservedAffinity::Unsupported => {
                return RealizedPlacement::Unobservable(
                    PlacementBlindSpot::AffinityQueryUnsupported,
                );
            }
            crate::decode_affinity::ObservedAffinity::QueryFailed(_) => {
                return RealizedPlacement::Unobservable(PlacementBlindSpot::AffinityQueryFailed);
            }
            crate::decode_affinity::ObservedAffinity::Cpus(_) => {}
        }
    }
    let Some(cores) = topology else {
        return RealizedPlacement::Unobservable(PlacementBlindSpot::TopologyUndetected);
    };
    let mut seen = std::collections::BTreeSet::new();
    for placement in placements {
        // Not confined to one CPU -- whether because no pin was asked for or
        // because the pin did not take -- means this worker may land on any
        // core, including on top of a pinned peer, so no distinctness claim
        // survives it.
        let Some(cpu) = placement.realized_cpu() else {
            return RealizedPlacement::SharedCore;
        };
        let core: Vec<usize> = cores
            .siblings_of(cpu)
            .map_or_else(|| vec![cpu], <[usize]>::to_vec);
        if !seen.insert(core) {
            return RealizedPlacement::SharedCore;
        }
    }
    RealizedPlacement::OneWorkerPerPhysicalCore
}

/// Whether every worker that claims a pin is observably on the CPU it claims.
///
/// `None` means *unanswerable*, and it is answered for the pool rather than
/// per worker on purpose. Round-one review caught the obvious version of this
/// returning `Some(true)` the moment a single worker verified clean, discarding
/// the `None`s from workers whose masks could not be read -- the
/// unanswerable-read-as-answered defect this whole change exists to remove,
/// reintroduced one level up from where it was removed.
///
/// The two `None`s a worker can produce are *not* the same, and collapsing them
/// would swing the check from too weak to too strict:
///
/// * a worker that never asked for a pin claims nothing, cannot contradict
///   anything, and must not withdraw a verdict its peers can support -- a
///   partially pinned pool would otherwise become permanently unanswerable;
/// * a worker that claims an applied pin and cannot read its mask is an
///   *unverified claim*, and one of those is enough to sink the pool's verdict.
///
/// A definite `Some(false)` outranks both: "this worker is not where it says it
/// is" stays true however many of its peers went unchecked.
///
/// Taken as a free function over the evidence so the case that matters -- some
/// workers readable, some not -- is testable at all. It cannot be produced by
/// building a real pool on any host in CI, where readability is a property of
/// the target and so is uniform across a pool's workers.
fn placement_report_is_honest_of(placements: &[WorkerPlacement]) -> Option<bool> {
    if placements
        .iter()
        .any(|placement| placement.report_is_honest() == Some(false))
    {
        return Some(false);
    }
    if placements
        .iter()
        .any(|placement| placement.claims_a_pin() && placement.report_is_honest().is_none())
    {
        return None;
    }
    placements
        .iter()
        .any(|placement| placement.report_is_honest() == Some(true))
        .then_some(true)
}

/// A persistent SPMD decode pool: hot worker threads plus the shared barrier
/// state that drives them.
pub struct SpmdDecodePools {
    shared: Option<Arc<SharedState>>,
    /// Owned join handles, held behind a `Mutex` so [`SpmdDecodePools::shutdown`]
    /// can join the workers through a shared `&self` (the pool is reached as a
    /// `&'static` through [`pools`]). Only touched at teardown, never on the hot
    /// path. Drained on the first shutdown so the operation is idempotent.
    join_handles: Mutex<Vec<JoinHandle<()>>>,

    /// Compute shards assigned to each node, node-major, matching global worker
    /// index order (shards `0..counts[0]` are node 0, and so on).
    ///
    /// This is the *partition* width. It exceeds the number of spawned worker
    /// threads by one on the last node when [`Self::dispatcher_shard`] is set,
    /// because the dispatcher computes that shard itself.
    node_worker_counts: Vec<usize>,
    /// Worker *threads* per node, node-major. Equal to [`Self::node_worker_counts`]
    /// except on the last node when the dispatcher owns a shard.
    ///
    /// This is what [`SharedState::publish`] counts down: only spawned threads
    /// decrement `node_pending`, so the dispatcher's shard must not be included
    /// or [`SharedState::wait`] would never observe zero.
    node_thread_counts: Vec<usize>,
    /// The global shard index the dispatcher computes inline, if any.
    ///
    /// Always the last index (`total_workers - 1`), which keeps the spawned
    /// threads on a contiguous `0..total_threads` range so their global indices,
    /// their node assignment and their CPU pinning are all unchanged.
    dispatcher_shard: Option<usize>,
    total_workers: usize,
    schedule: DecodeSchedule,
    /// The CPU each spawned worker was *asked* to take, global-worker-index
    /// order, with the request retracted to `None` where the pin call reported
    /// failure.
    ///
    /// This is the **plan**, not the placement. It is derived from the
    /// assignment and from what `pin_current_thread_to_cpu` *returned*, and a
    /// return value is not an observation: a build where the syscall is stubbed,
    /// seccomp-filtered or emulated away answers `Ok(())` while every worker
    /// stays free to roam, and this field would record the pin as taken. What
    /// the kernel actually enforced lives in [`Self::worker_placements`], and
    /// realized-placement questions must be asked there.
    worker_cpus: Vec<Option<usize>>,
    /// Which output chunk each lane computes. See [`CHUNK_PERMUTATION_ENV`].
    ///
    /// Read once at pool build and stored, not re-read per dispatch: the map has
    /// to be the same for `place_rows` (which first-touches the pages) and for
    /// every later dispatch, or a lane would compute rows it never touched.
    chunk_permutation: ChunkPermutation,
    /// What each spawned worker observed about *itself* after its pin attempt,
    /// global-worker-index order.
    ///
    /// Recorded by the worker thread, on the worker thread, by asking the kernel
    /// for its own effective mask -- so it is evidence rather than intent. This
    /// is the field #1792 needed and did not have: a pool could report
    /// `realized=16 as_requested` with a placement nothing had ever looked at.
    worker_placements: Vec<WorkerPlacement>,
    /// Test-only helper-boundary counts for this pool's worker affinity setup.
    ///
    /// The counter is installed on each spawned worker while it runs, so calls
    /// from concurrently executing tests cannot contaminate this pool's
    /// evidence.
    #[cfg(test)]
    affinity_calls: Arc<crate::decode_affinity::AffinityCallCounter>,
    /// The allowed CPU that [`DISPATCHER_RESERVED_CPUS`] freed for the inline
    /// dispatcher, or `None` when no dispatcher placement is requested or the
    /// reserved CPU could not be located (unpinned workers, empty CPU list).
    ///
    /// Reserving the CPU and *using* it are two different things. The
    /// reservation is made in [`reserve_single_group_headroom`] /
    /// [`reserve_split_headroom`] and only guarantees that no worker is pinned
    /// there; the dispatcher itself is an ordinary unpinned thread that the
    /// scheduler is free to leave on a worker's core while the reserved one
    /// sits idle. Recording the reserved CPU here is what lets
    /// [`Self::dispatcher_observed_cpu`] check whether that actually happens,
    /// and [`DISPATCHER_PIN_ENV`] test whether closing the gap is worth
    /// anything. Measured answer so far: it is worth 9.5%, which is below the
    /// bar that was set for it.
    dispatcher_cpu: Option<usize>,
    /// Whether compact placement must bind the dispatcher to
    /// [`Self::dispatcher_cpu`] to preserve a whole physical core for a
    /// co-tenant on an exact 2-core/4-thread Linux topology.
    dispatcher_pin_required: bool,
    /// OS thread id of the first thread to dispatch on this pool, or `0` before
    /// any dispatch has happened.
    ///
    /// Recorded because the dispatcher is *not* the thread that owns the pool,
    /// nor in general the process's main thread, so "which CPU is the
    /// dispatcher on" cannot be answered by asking whoever is reporting. The
    /// first attempt at this measurement read `sched_getcpu()` on the reporting
    /// thread and produced an exactly inverted result -- with the dispatcher
    /// unpinned the reporter sat on the reserved CPU (it is idle while the pool
    /// works, so the scheduler parks it on the one free core), and pinning the
    /// dispatcher *evicted* the reporter from that CPU. Both readings were of
    /// the wrong thread.
    ///
    /// Written once per pool via `compare_exchange` from the dispatch path's
    /// existing per-thread one-shot, so it costs one syscall per process and
    /// nothing on the steady path.
    dispatcher_tid: AtomicI64,
    /// The CPU the dispatcher was last seen on, sampled every
    /// [`DISPATCHER_CPU_SAMPLE_MASK`] + 1 dispatches, or `-1` before the first
    /// sample.
    ///
    /// Sampled inside the dispatch path because the dispatcher is a transient
    /// thread: by the time a harness reports, `/proc/self/task/<tid>` is
    /// usually already gone, so its placement has to be recorded while it is
    /// still running.
    dispatcher_observed_cpu: AtomicI64,
    /// How many consecutive dispatcher CPU samples differed from the one
    /// before.
    ///
    /// A lower bound on migrations, not a count of them: sampling every
    /// [`DISPATCHER_CPU_SAMPLE_MASK`] + 1 dispatches sees a thread that left
    /// and came back as no change at all. That is the right direction for the
    /// question it answers -- "does the unpinned dispatcher stay put?" -- since
    /// any non-zero reading is a migration that definitely happened, while zero
    /// is only evidence of stillness at this sampling rate.
    ///
    /// Sampled from one thread only (see `DISPATCHER_IS_RECORDED`), so a
    /// successfully pinned dispatcher reads exactly zero and this doubles as a
    /// check on the pin.
    dispatcher_cpu_changes: AtomicU64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DecodeSchedule {
    Fixed,
    Steal,
}

/// How lanes map to output chunks. See [`CHUNK_PERMUTATION_ENV`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkPermutation {
    /// Lane `i` computes chunk `i` -- today's behaviour, and the default.
    Identity,
    /// Lane `i` computes chunk `(i + k) % workers_in_node`.
    Rotate(usize),
    /// Deterministic shuffle from a fixed seed.
    Seed(u64),
}

impl ChunkPermutation {
    /// The permutation for one node group of `count` workers: entry `i` is the
    /// *canonical* chunk index that lane `i` should compute.
    ///
    /// Always a genuine permutation of `0..count` -- that is what keeps coverage
    /// exact -- and always the identity for `count <= 1`.
    /// Apply this permutation to `slice` in place without allocating.
    fn apply_in_place<T>(self, slice: &mut [T]) {
        let count = slice.len();
        if count <= 1 {
            return;
        }
        match self {
            Self::Identity => {}
            Self::Rotate(k) => {
                let k = k % count;
                slice.rotate_left(k);
            }
            Self::Seed(seed) => {
                // Fisher-Yates driven by splitmix64: no dependency, and the same
                // seed gives the same permutation on every host and run, so a
                // reported `seed:<n>` is reproducible evidence rather than a
                // description of a shuffle nobody can repeat.
                let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
                let mut next = || {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^ (z >> 31)
                };
                for i in (1..count).rev() {
                    let j = (next() % (i as u64 + 1)) as usize;
                    slice.swap(i, j);
                }
            }
        }
    }

    #[cfg(test)]
    fn indices(self, count: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..count).collect();
        self.apply_in_place(&mut order);
        order
    }

    /// Whether this is the identity for every group size.
    fn is_identity(self) -> bool {
        matches!(self, Self::Identity)
    }

    /// How this permutation prints in the benchmark width line.
    ///
    /// Round-trips through [`chunk_permutation_from_raw`], so a harness can feed
    /// the reported label back in and get the same permutation.
    pub fn label(self) -> String {
        match self {
            Self::Identity => "identity".to_string(),
            Self::Rotate(k) => format!("rotate:{k}"),
            Self::Seed(n) => format!("seed:{n}"),
        }
    }
}

fn chunk_permutation_from_raw(raw: Option<&str>) -> ChunkPermutation {
    let Some(value) = raw.map(str::trim) else {
        return ChunkPermutation::Identity;
    };
    if value.is_empty()
        || value.eq_ignore_ascii_case("off")
        || value.eq_ignore_ascii_case("identity")
    {
        return ChunkPermutation::Identity;
    }
    if let Some(rest) = value
        .strip_prefix("rotate:")
        .or_else(|| value.strip_prefix("ROTATE:"))
        && let Ok(k) = rest.trim().parse::<usize>()
    {
        return ChunkPermutation::Rotate(k);
    }
    if let Some(rest) = value
        .strip_prefix("seed:")
        .or_else(|| value.strip_prefix("SEED:"))
        && let Ok(n) = rest.trim().parse::<u64>()
    {
        return ChunkPermutation::Seed(n);
    }
    // An unparseable value falls back to the default rather than failing the
    // build: this is a diagnostic knob, and a typo must not change numerics.
    ChunkPermutation::Identity
}

fn chunk_permutation() -> ChunkPermutation {
    chunk_permutation_from_raw(std::env::var(CHUNK_PERMUTATION_ENV).ok().as_deref())
}

fn decode_schedule_from_raw(raw: Option<&str>) -> Option<DecodeSchedule> {
    match raw.map(str::trim) {
        Some(value) if value.eq_ignore_ascii_case("fixed") => Some(DecodeSchedule::Fixed),
        Some(value) if value.eq_ignore_ascii_case("spmd") => Some(DecodeSchedule::Fixed),
        Some(value) if value.eq_ignore_ascii_case("steal") => Some(DecodeSchedule::Steal),
        Some(value) if value.eq_ignore_ascii_case("work-stealing") => Some(DecodeSchedule::Steal),
        _ => None,
    }
}

fn resolve_decode_schedule(raw: Option<&str>, single_node: bool) -> DecodeSchedule {
    if let Some(explicit) = decode_schedule_from_raw(raw) {
        return explicit;
    }
    if !single_node {
        return DecodeSchedule::Fixed;
    }
    DecodeSchedule::Steal
}

/// Whether the pool spans one worker shard *and* the host affirmatively reports
/// a single NUMA node over the CPUs this process may use. See
/// [`resolve_decode_schedule`] for why one shard on its own is not enough.
#[cfg(test)]
fn on_confirmed_single_node(node_count: usize) -> bool {
    node_count == 1 && crate::decode_affinity::host_is_single_numa_node()
}

fn on_confirmed_single_node_with_allowed(node_count: usize, allowed: Option<&[usize]>) -> bool {
    node_count == 1 && crate::decode_affinity::host_is_single_numa_node_with_allowed(allowed)
}

fn decode_schedule_with_allowed(node_count: usize, allowed: Option<&[usize]>) -> DecodeSchedule {
    resolve_decode_schedule(
        std::env::var(DECODE_SCHEDULE_ENV).ok().as_deref(),
        on_confirmed_single_node_with_allowed(node_count, allowed),
    )
}

#[cfg(test)]
thread_local! {
    static TEST_STEAL_TILES_PER_WORKER: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

mod dispatch;
mod observations;
mod partition;
mod startup;
impl SpmdDecodePools {}

impl Drop for SpmdDecodePools {
    fn drop(&mut self) {
        self.shutdown();
    }
}

mod worker;
use worker::*;

/// Human-readable label for the decode path that was selected. Returns the
/// path name once the pool initialization has run, or `"unresolved"` if it
/// has not been queried yet.
///
/// Examples:
/// - `"spmd-pool"` — the persistent SPMD pool (default or `=1`)
/// - `"adaptive"` — load-adaptive calibration (`=auto`)
/// - `"flat"` — the flat legacy path (`=0` or fallback)
/// - `"unresolved"` — pool initialization has not run yet
pub fn decode_path_label() -> &'static str {
    DECODE_PATH_LABEL.get().copied().unwrap_or("unresolved")
}

/// How the built pool actually splits rows, and at what grain -- e.g.
/// `"steal-native:4"`, `"fixed"`, `"unresolved"`.
///
/// Space-free on purpose: this is printed as one whitespace-delimited field in
/// benchmark output.
///
/// [`decode_path_label`] deliberately names the *executor*, so a native pool
/// reports `spmd-pool` whether it tiles dynamically or not. That leaves the
/// schedule -- which is a default, and so changes underneath a benchmark
/// without anyone typing anything -- with no runtime read at all. A results
/// table would then say which pool ran and stay silent about the thing being
/// compared. This is that read: it is taken from the pool `POOLS` holds, not
/// from the environment, so it reports what ran rather than what was asked for.
///
/// Returns `"unresolved"` before the first decode builds the pool.
pub fn decode_schedule_label() -> String {
    let Some(pool) = POOLS.get().and_then(|p| p.as_ref()) else {
        return "unresolved".to_string();
    };
    if !pool.uses_work_stealing() {
        return "fixed".to_string();
    }
    let tiles = pool.default_steal_tiles_per_worker();
    format!("steal-native:{tiles}")
}

/// The width a decode request asked for, what it actually got, and which path
/// served it.
///
/// Three separate mechanisms can quietly hand back fewer compute lanes than
/// were requested: the pre-clamp to `available_parallelism` in
/// `resolve_persistent_decode_threads_with_override`,
/// [`reserve_split_headroom`], and the single-CPU-cpuset fallback in
/// [`build_from_env`]. Only the last reports through [`report_spmd_fallback`],
/// which is itself `tracing::debug!` or `NXRT_CALIB_DEBUG`-gated; the other two
/// log nothing at all. In a default benchmark run none of them are visible, so a
/// `t=N` row in a results table is a *label* rather than a measurement of width
/// `N`. This is the read that turns it back into a measurement.
///
/// [`reserve_single_group_headroom`] is deliberately *not* in that list. It does
/// reduce the number of spawned threads, but it only runs in the single-group
/// case, which is exactly the case where `dispatcher_owns_a_shard` is true, so
/// the lane it takes is added straight back by the dispatcher's own shard. A
/// 2-lane budget on a 2-CPU cpuset spawns one thread and still reports
/// `realized = 2`, measured, because two lanes really do compute.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecodeWidth {
    /// Compute lanes asked for: the explicit `NXRT_CPU_DECODE_THREADS`
    /// budget, or the default physical-core budget when unset. `None` means
    /// either the width was never resolved (no decode has run yet) or the
    /// caller opted out with `=0`, which is what `path` disambiguates.
    pub requested: Option<usize>,
    /// Compute lanes actually available. `None` until a decode path is chosen.
    ///
    /// On the persistent pool this is exact and includes the dispatcher's own
    /// shard. On the flat path there is no fixed layout to report, so it is the
    /// width of the Rayon pool **the calling thread is on** -- meaningful inside
    /// `with_decode_pool_scope`, and the global width outside it. Same
    /// convention as [`crate::kernels::matmul_nbits::active_decode_worker_count`].
    ///
    /// This counts **compute participants**, which is the number a throughput
    /// row should be labelled with. It is *not* the number of threads: on the
    /// persistent pool one participant is the dispatching thread running its
    /// shard inline, so the joinable-thread count is one lower whenever the
    /// group is fully subscribed. Anything reading `/proc`, attributing thread
    /// counts or joining at teardown wants
    /// [`SpmdDecodePools::spawned_workers`] instead. Conflating the two is a
    /// live hazard rather than a hypothetical one -- it produced an off-by-one
    /// that passed on a 32-CPU host and would have failed every run on a
    /// 2-core runner.
    pub realized: Option<usize>,
    /// The selected path, as [`decode_path_label`] reports it.
    pub path: &'static str,
}

impl DecodeWidth {
    /// Whether the realized width matches what was asked for.
    ///
    /// `false` whenever a request was silently reduced, and also whenever the
    /// width has not been resolved yet -- a harness that asserts on this cannot
    /// accidentally pass by querying too early.
    pub fn is_as_requested(&self) -> bool {
        match (self.requested, self.realized) {
            (Some(requested), Some(realized)) => requested == realized,
            _ => false,
        }
    }
}

/// Report the requested vs realized decode width and the path that served it.
///
/// Deliberately **does not** build the pool: it reads the already-initialized
/// statics, so calling it cannot change which path a process takes or when it is
/// chosen. A harness should run at least one decode step first and then assert;
/// before that the fields read `None` / `"unresolved"` and
/// [`DecodeWidth::is_as_requested`] is `false`.
/// The lane->chunk permutation the **built pool** is using, if a pool exists.
///
/// `None` means no persistent pool was built, so there is no static assignment
/// to permute and reporting one would be a claim about nothing. See
/// [`CHUNK_PERMUTATION_ENV`] and [`SpmdDecodePools::chunk_permutation`].
pub fn decode_chunk_permutation() -> Option<ChunkPermutation> {
    match POOLS.get() {
        Some(Some(pools)) => Some(pools.chunk_permutation()),
        _ => None,
    }
}

pub fn decode_width() -> DecodeWidth {
    let requested = REQUESTED_WIDTH.get().copied().flatten();
    let realized = match POOLS.get() {
        Some(Some(pools)) => Some(pools.total_workers()),
        // The pool was resolved and declined: decode is on the flat path, whose
        // width is whatever Rayon pool the caller is standing in.
        Some(None) => Some(rayon::current_num_threads()),
        None => None,
    };
    DecodeWidth {
        requested,
        realized,
        path: decode_path_label(),
    }
}

/// Snapshot the persistent decode pool's scheduling counters, or `None` when no
/// persistent pool exists (never built, or the flat path was chosen).
///
/// Like [`decode_width`], this **peeks** rather than forcing: reading counters
/// must not be what decides a process's decode path, or the instrument changes
/// the thing it measures. A harness runs at least one decode step first.
pub fn counters() -> Option<SpmdCounters> {
    match POOLS.get() {
        Some(Some(pools)) => Some(pools.counters()),
        _ => None,
    }
}

/// Snapshot the persistent decode pool's per-worker barrier attribution, or
/// `None` when no persistent pool exists.
///
/// Peeks, never forces, for the same reason [`counters`] does. See
/// [`SpmdWorkerProfile`] for what is always collected and what needs
/// `NXRT_PROFILE=workers`.
pub fn worker_profiles() -> Option<Vec<SpmdWorkerProfile>> {
    match POOLS.get() {
        Some(Some(pools)) => Some(pools.worker_profiles()),
        _ => None,
    }
}

/// The active-spin window a decode worker holds a core before parking, as the
/// running process resolved it.
///
/// `decode_blocktime` latches into a `OnceLock` on the first `worker_wait`, so
/// a sweep over `NXRT_CPU_DECODE_BLOCKTIME_US` has to be *across process
/// launches*; setting the variable a second time inside one process changes
/// nothing and the two arms silently measure the same window (#1736's shape). A
/// harness therefore has to report the window it actually ran with, and it has
/// to read it from here rather than re-parse the environment itself -- a second
/// parser is a second implementation that can drift from the one the workers
/// obey, and would keep printing the requested value after the real policy
/// changed.
///
/// Reading this *does* latch the window if nothing has yet, which is harmless
/// (the value is a pure function of the environment) but means a harness should
/// still call it at report time, after the decode it describes.
pub fn blocktime() -> Duration {
    decode_blocktime()
}

/// The width the caller asked for, recorded when the pool is resolved and before
/// any of the reductions that can shrink it.
///
/// When an explicit request exists this is the *unclamped*
/// [`crate::kernels::matmul_nbits::decode_thread_budget`], not the resolved
/// width `build_from_env` receives. The resolver already clamps to
/// `available_parallelism`, so recording its output would report a request of 8
/// inside a 2-CPU cpuset as `2 requested, 2 realized` -- satisfied. That is
/// exactly the silent mislabelling this read exists to expose, so the comparison
/// has to be against what the user actually asked for.
///
/// With no explicit request this falls back to the resolved default width, which
/// under default policy *is* the intended width -- there is no request for it to
/// disagree with, so [`DecodeWidth::is_as_requested`] is meaningful on a
/// default-configured run rather than trivially `false`.
///
/// `None` only while the pool is still unresolved, or when the caller opted out
/// with `=0` (which never reaches the latch in [`pools`]).
static REQUESTED_WIDTH: OnceLock<Option<usize>> = OnceLock::new();

mod persistence;
pub use persistence::*;

mod placement;
pub use placement::*;

thread_local! {
    /// Per-dispatching-thread tick. Zero means "this thread has not dispatched
    /// before", which drives the one-shot identity record and pin attempt; the
    /// low bits then drive periodic CPU sampling.
    ///
    /// The pin is attempted exactly once per thread, success or failure. A
    /// retry loop would put a failing syscall on the hot path forever on any
    /// host that refuses the pin.
    static DISPATCHER_TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Whether this thread currently holds the reserved CPU.
    ///
    /// Set by [`acquire_dispatcher_pin`], cleared by [`release_dispatcher_pin`].
    /// It gates the restore so that the common path -- a thread that never runs
    /// inline -- pays one `Cell` read per inline dispatch and no syscall ever.
    static DISPATCHER_PIN_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The affinity mask this thread had before it took the reserved CPU.
    ///
    /// Captured *before* pinning, because that is the only moment it still
    /// exists: after `sched_setaffinity` the old mask is unrecoverable, and
    /// "restore" would have to mean "guess", which on a cpuset-confined process
    /// would hand the thread CPUs it was never allowed to use.
    static DISPATCHER_PREPIN_CPUS: std::cell::RefCell<Option<Vec<usize>>> =
        const { std::cell::RefCell::new(None) };
    /// Whether this thread is the one whose id the pool recorded.
    ///
    /// A process can dispatch from more than one thread over its life -- a
    /// session per phase is enough -- and every one of them takes the reserved
    /// CPU, which is the intended behaviour: the point is that whoever is
    /// dispatching sits there. But *placement sampling* has to follow a single
    /// thread or it reports thread changes as movement. Measured before this
    /// distinction existed, a pinned dispatcher read 2 to 7 "moves" when it
    /// could only ever have made one -- the samples were coming from different
    /// threads.
    static DISPATCHER_IS_RECORDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

mod affinity;
pub(crate) use affinity::*;

mod calibration;
pub(crate) use calibration::*;

#[cfg(test)]
mod tests;

/// The pool exposes one job slot and one barrier. Before the claim gate, two
/// threads dispatching at once overwrote each other's job pointer and each
/// other's pending counts. Both failure modes were observed by deleting the
/// gate and re-running these tests: shards running the *other* thread's
/// closure (silently wrong tensors, no crash), and -- more often -- the
/// pending counters never draining, hanging `wait` forever. The pool spins in
/// `wait`, so the hang burns every core until the process is killed.
///
/// Only the last two tests here are falsifiers for the gate itself: the first
/// three hold no contention, so they pass with or without it. They cover the
/// RAII guard's own contract (exclusivity, release-on-unwind) and the ordinary
/// single-dispatcher partition, which is worth pinning separately.
#[cfg(test)]
mod dispatch_claim_tests;
