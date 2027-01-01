use super::*;

/// The lazily built persistent SPMD layout, or `None` when the mode/width opts
/// out or the single-CPU safety fallback applies. Built once and reused for the
/// whole process.
pub fn pools() -> Option<&'static SpmdDecodePools> {
    POOLS
        .get_or_init(|| {
            let allowed = crate::decode_affinity::allowed_cpus();
            let threads =
                crate::kernels::matmul_nbits::configured_persistent_decode_threads_with_allowed(
                    allowed.as_deref(),
                );
            // Latched here rather than inside `build_from_env` so the recorded
            // request can only ever describe the pool that `POOLS` actually
            // holds. `build_from_env` is `pub`; latching there would let a direct
            // call record a width that no realized pool matches -- reintroducing
            // the exact "the t=N label is a lie" failure this read exists to
            // catch, through the front door.
            //
            // Prefer the unclamped `decode_thread_budget()`, falling back to
            // `threads` only when nobody asked for a specific width. Under
            // default policy the clamped width *is* the intended width, so there
            // is no request for it to disagree with.
            REQUESTED_WIDTH
                .get_or_init(|| crate::kernels::matmul_nbits::decode_thread_budget().or(threads));
            build_from_env_with_allowed(threads, allowed)
        })
        .as_ref()
}

/// Signal the persistent pool's workers to stop and **join** them, if the pool
/// was ever built. Idempotent and safe to call when the pool was never built (it
/// only inspects the already-initialized static; it never forces a build).
///
/// The persistent pool lives in a module-level `static`, and Rust does **not**
/// run `Drop` on statics at process exit. Without an explicit join the pool's
/// hot worker threads stay alive (spinning or parked on `Arc<SharedState>`)
/// while the process tears down its runtime. On weakly-ordered targets (notably
/// native Windows ARM64) a worker still touching that shared state during
/// teardown can fault the whole process with `STATUS_ACCESS_VIOLATION`
/// (0xC0000005) and an empty stderr -- not a Rust panic. Calling this before the
/// process exits makes teardown deterministic: workers observe the stop flag,
/// return, and are joined, so none is live during runtime teardown.
///
/// This is a teardown-only operation: it takes no locks on the decode hot path
/// and must not be called between decode ops (it stops the workers).
///
/// **One-way.** `POOLS` is a `OnceLock`, so there is no rebuild: a decode op
/// issued after this returns finds the stopped pool and runs serially on the
/// calling thread (see [`SpmdDecodePools::shutdown`]). It is safe -- it neither
/// hangs nor races -- but it is a permanent single-threaded decode for the rest
/// of the process, reported once at `warn` and counted in
/// [`SpmdCounters::post_shutdown_dispatches`]. Do not call this from a
/// per-session or per-factory teardown in a host that may create another
/// session.
pub fn shutdown_pools() {
    if let Some(Some(pool)) = POOLS.get() {
        pool.shutdown();
    }
}

/// How the persistent pool was selected, parsed from `PERSISTENT_POOL_ENV`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PersistenceMode {
    /// `=0`: explicit opt-out; the decode path stays on the flat legacy pool.
    Off,
    /// Unset (or `=1`, or an unrecognized value): the default. The persistent
    /// SPMD pool is always used, deterministically -- no host probing.
    On,
    /// `=auto`: opt-in load-adaptive calibration. The pool is built but the
    /// [`Calibrator`] times the live decode step both ways and keeps the faster
    /// path. Under co-tenant load the flat path usually wins.
    Adaptive,
}

/// Parse the persistence mode from the raw env value (`None` = unset). Unset,
/// `=1`, and any unrecognized value map to `On` (the deterministic pool
/// default); `=0` is the explicit opt-out; `=auto` enables load-adaptive
/// calibration.
pub(crate) fn persistence_mode_from_raw(raw: Option<&str>) -> PersistenceMode {
    match raw.map(str::trim) {
        Some("0") => PersistenceMode::Off,
        Some(v) if v.eq_ignore_ascii_case("auto") => PersistenceMode::Adaptive,
        _ => PersistenceMode::On,
    }
}

/// Resolve the persistence mode from the raw env value and the caller's default.
/// An explicit setting always wins; the default only decides the unset case.
/// Pure so the precedence is unit-tested without env races.
pub(crate) fn resolve_persistence_mode(
    raw: Option<&str>,
    default_enabled: bool,
) -> PersistenceMode {
    match raw {
        Some(value) => persistence_mode_from_raw(Some(value)),
        None if !default_enabled => PersistenceMode::Off,
        None => persistence_mode_from_raw(None),
    }
}

pub(super) fn persistence_mode() -> PersistenceMode {
    persistence_mode_with_default(true)
}

pub(super) fn persistence_mode_with_default(default_enabled: bool) -> PersistenceMode {
    resolve_persistence_mode(
        std::env::var(PERSISTENT_POOL_ENV).ok().as_deref(),
        default_enabled,
    )
}

/// A foreign host already owns the worker budget. Allow its unscoped kernels
/// to use the persistent pool only when the caller explicitly opts in.
pub(crate) fn foreign_unscoped_pool_enabled() -> bool {
    pool_mode_builds(persistence_mode_with_default(false))
}

/// Whether a persistence mode **builds** the persistent SPMD pool. Both `On`
/// (the default or `=1`) and `Adaptive` (`=auto`) build it: `On` always
/// dispatches to it, and `Adaptive` needs it available so calibration can time
/// the real workload on it. Only `Off` (`=0`) never builds it. Pure so the
/// gating is unit-tested without env races.
pub(super) fn pool_mode_builds(mode: PersistenceMode) -> bool {
    matches!(mode, PersistenceMode::On | PersistenceMode::Adaptive)
}

/// Whether a persistence mode **unconditionally** dispatches to the pool (no
/// calibration): `On` (the default or `=1`). `Adaptive` builds the pool but
/// lets the [`Calibrator`] pick per step; `Off` never uses it.
pub(super) fn pool_mode_forces(mode: PersistenceMode) -> bool {
    matches!(mode, PersistenceMode::On)
}

/// Whether the persistent pool is unconditionally dispatched to (the default,
/// or `PERSISTENT_POOL=1`). Used to keep the `numa-split` mutual-exclusion
/// diagnostic scoped to users who actually asked for the persistent pool, to
/// make dense-f32 decode still eligible for the pool, and to skip calibration.
pub(crate) fn is_forced() -> bool {
    pool_mode_forces(persistence_mode())
}

/// Build the persistent SPMD layout when the mode builds it (`On` -- the default
/// or `=1` -- and `Adaptive` `=auto`); `=0` (Off) or `THREADS=0` return `None`
/// so decode stays on the flat path. Under `Adaptive` the pool is built but only
/// *used* when calibration adopts it (see [`Calibrator`]); under `On` it is
/// always used.
///
/// Two or more usable NUMA nodes yield the two-level node-pinned layout; a
/// single-node host, a non-NUMA machine, or a platform without pinning yields a
/// single unpinned worker group (still the lightweight barrier, still correct).
pub fn build_from_env(threads: Option<usize>) -> Option<SpmdDecodePools> {
    let allowed = crate::decode_affinity::allowed_cpus();
    build_from_env_with_allowed(threads, allowed)
}

pub(super) fn build_from_env_with_allowed(
    threads: Option<usize>,
    allowed: Option<Vec<usize>>,
) -> Option<SpmdDecodePools> {
    // Build for `On` (the default or `=1`) and `Adaptive` (`=auto`). `On` always
    // dispatches to the pool; `Adaptive` needs the pool available so the
    // calibrator can time the live decode step on it. `Off` (`=0`) and `THREADS=0`
    // leave decode on the flat Rayon path. See `PERSISTENT_POOL_ENV`.
    let mode = persistence_mode();
    if !pool_mode_builds(mode) {
        // An explicit `=0` opt-out is a decision, not an unresolved state: decode
        // is definitively on the flat path. Without this the label reads
        // "unresolved" forever and a harness cannot tell an opt-out apart from a
        // process that has not decoded yet.
        DECODE_PATH_LABEL.get_or_init(|| "flat");
        return None;
    }
    // Adaptive defers to an explicit decode-affinity request: if the user set
    // `NXRT_CPU_DECODE_AFFINITY` (numa-split, compact, node:N, off, ...),
    // they picked a specific strategy, so Adaptive does not build/calibrate the
    // persistent pool and lets that request drive decode (numa-split via
    // `numa_pools`, everything else via the flat path + `plan_decode_affinity`).
    // `On` still builds the pool and keeps its documented precedence.
    if matches!(mode, PersistenceMode::Adaptive) && explicit_decode_affinity_set() {
        // Also a decision: the user's affinity request drives decode via
        // `numa_pools` or the flat path, so record that rather than leaving the
        // label unresolved.
        DECODE_PATH_LABEL.get_or_init(|| "flat");
        return None;
    }
    let Some(total) = threads else {
        report_spmd_fallback(
            "NXRT_CPU_DECODE_THREADS=0 opts out of the bounded pool; the persistent \
             SPMD pool needs a bounded worker count -- leaving the decode path unchanged",
        );
        return None;
    };
    if total == 0 {
        DECODE_PATH_LABEL.get_or_init(|| "flat");
        return None;
    }
    // Cpuset-aware dispatcher headroom: when the requested spinning-worker count
    // would occupy *every* CPU the process is allowed to run on, a single
    // allowed CPU leaves no core for the inline dispatcher (the engine thread
    // that publishes each op and spins on the per-node completion counters).
    // With N spinning workers pinned across all N allowed CPUs the dispatcher is
    // migrated onto a busy worker core and can no longer publish jobs / read
    // counters promptly, collapsing throughput ~20-60x (measured 1.47 tok/s at
    // 32 workers on `taskset -c 0-31` vs ~29 tok/s once one CPU is spare). If the
    // whole allowed cpuset is a single CPU there is no core to reserve, so the
    // pool cannot run without starving itself -- fall back to the flat path.
    //
    // This guard reads the *mask*, not the budget, and that is deliberate: a
    // 1-CPU quota looks like the same starvation shape (#2185) but does not
    // behave like one. Measured under `cpu.max=100000 100000` on this 32-CPU
    // host, one pinned worker sharing a CPU's worth of quota with the spinning
    // dispatcher runs at 28.74 tok/s while the flat path runs 28.52 -- 0/6
    // paired launches favoured the fallback, a consistent ~1% loss. Extending
    // the fallback to quota would trade a measured regression for a starvation
    // that does not occur, so the quota fix stops at the headroom reserve.
    if allowed.as_ref().is_some_and(|cpus| cpus.len() == 1) {
        report_spmd_fallback(
            "the process is confined to a single CPU (cpuset/taskset), which leaves no core \
             for the inline dispatcher alongside a spinning worker -- leaving decode on the \
             flat path instead of starving the persistent SPMD pool",
        );
        return None;
    }
    report_pool_built(mode);
    let mut shards = node_shards_with_allowed(total, allowed.as_deref());
    let mut dispatcher_only = reserve_tiny_shared_default_for_dispatcher(&mut shards, total);
    // The dispatcher computes a shard exactly when the headroom reservation took
    // a worker away to keep its CPU free. Then `total - 1` pinned threads plus
    // the dispatcher give `total` compute lanes on `total` CPUs -- the requested
    // width, with the anti-starvation reservation still in force.
    //
    // This is the common case, not a corner case: `bound_process_to_decode_budget`
    // confines the process to exactly `total` CPUs at EP initialization, so an
    // explicit budget *always* arrives here fully subscribed. Without the
    // dispatcher shard, `NXRT_CPU_DECODE_THREADS=N` silently buys `N-1`
    // lanes -- and at `N=2` that is one lane, which trips the `total_workers <= 1`
    // serial short-circuit and makes the knob indistinguishable from `=1`.
    //
    // Restricted to the single-group layout. On a NUMA split the dispatcher's
    // node is not known at build time, so handing it a shard could pull that
    // shard's weights across sockets; those layouts keep the previous behavior.
    let require_dispatcher_pin =
        match shared_two_core_default_strategy(&shards, total, allowed.as_deref()) {
            SharedTwoCoreDefaultStrategy::NotApplicable => false,
            SharedTwoCoreDefaultStrategy::PinDispatcher => true,
            SharedTwoCoreDefaultStrategy::DispatcherOnly => {
                shards[0].workers = 0;
                dispatcher_only = true;
                report_spmd_fallback(
                    "the exact shared-host topology could not be proved; using the \
                     dispatcher-only pool instead of risking activity on both physical cores",
                );
                false
            }
        };
    Some(SpmdDecodePools::build_with_dispatcher_pin(
        &shards,
        dispatcher_only || dispatcher_owns_a_shard(&shards, total),
        require_dispatcher_pin,
        allowed.as_deref(),
    ))
}
