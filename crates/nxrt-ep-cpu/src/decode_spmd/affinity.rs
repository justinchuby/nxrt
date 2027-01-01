use super::*;

pub(crate) struct DispatcherPinGuard {
    pub(super) release: bool,
}

impl Drop for DispatcherPinGuard {
    fn drop(&mut self) {
        if self.release {
            restore_dispatcher_pin(false);
        }
    }
}

/// Take the reserved CPU for this thread, remembering the mask it replaces.
///
/// Refuses when the pre-pin mask cannot be read, because a thread that pinned
/// without a saved mask would be stuck on one CPU for the rest of its life the
/// first time it had to compute an op inline, and a host that cannot report a
/// thread's affinity is exactly a host where that would go unnoticed.
///
/// **Readable is not the same as restorable, and only Linux is both.**
/// [`crate::decode_affinity::set_current_thread_affinity`] is a documented
/// no-op off Linux while `observe_current_thread_cpus` answers on Windows too,
/// so on Windows this check passes and the pin is still unrecoverable. The
/// release says so when it fails; see [`DISPATCHER_PIN_ENV`] for why that is
/// left as a platform limitation of an opt-in knob rather than papered over by
/// refusing to pin at all -- there is no Windows measurement either way, and
/// silently disabling a knob on one platform is its own kind of dishonesty.
///
/// Never re-pins a thread that already holds the reserve. That is not
/// defensive: [`DISPATCHER_TICK`] is a `u32` incremented with `wrapping_add`,
/// so a long-lived dispatcher re-enters the first-dispatch branch every 2^32
/// dispatches -- about 8 hours of continuous decode at ~140k dispatches a
/// second, which is a server uptime, not a hypothetical. Without this guard
/// that re-entry would re-read the mask *while pinned*, save the reserved CPU
/// itself as the "previous" mask, and turn every later release into a no-op
/// that leaves the thread confined for life.
pub(super) fn acquire_dispatcher_pin(cpu: usize) -> bool {
    if DISPATCHER_PIN_HELD.with(std::cell::Cell::get) {
        return true;
    }
    let saved = match crate::decode_affinity::observe_current_thread_cpus() {
        crate::decode_affinity::ObservedAffinity::Cpus(cpus) if !cpus.is_empty() => cpus,
        other => {
            report_dispatcher_pin(&format!(
                "dispatcher affinity requested, but this thread's affinity mask could not be read \
                 ({other:?}), so the reserved cpu {cpu} could not be given back later; \
                 dispatcher left unpinned"
            ));
            return false;
        }
    };
    match crate::decode_affinity::pin_current_thread_to_cpu(cpu) {
        Ok(()) => {
            DISPATCHER_PREPIN_CPUS.with(|slot| *slot.borrow_mut() = Some(saved));
            DISPATCHER_PIN_HELD.with(|held| held.set(true));
            report_dispatcher_pin(&format!("dispatcher pinned to reserved cpu {cpu}"));
            true
        }
        Err(message) => {
            report_dispatcher_pin(&format!(
                "dispatcher affinity requested, but pinning it to reserved cpu \
                 {cpu} failed: {message}; dispatcher left unpinned"
            ));
            false
        }
    }
}

/// Give the reserved CPU back for an inline fallback, restoring the mask this
/// thread had before it was pinned. No-op unless this thread is holding the pin.
///
/// Once given back it is not taken again: the pin is attempted at a thread's
/// first dispatch and nowhere else, so a thread that has run inline stays
/// unpinned for the rest of its life. That is deliberate. Re-pinning on the
/// next win would put a `sched_setaffinity` pair on the hot path of exactly the
/// contended case -- two sessions trading the claim would pay two syscalls per
/// op against a ~7us op -- and the case where a thread runs inline at all is
/// the case where the pin is harmful.
pub(super) fn release_dispatcher_pin() {
    restore_dispatcher_pin(true);
}

pub(super) fn restore_dispatcher_pin(report_inline_release: bool) {
    if !DISPATCHER_PIN_HELD.with(std::cell::Cell::get) {
        return;
    }
    let saved = DISPATCHER_PREPIN_CPUS.with(|slot| slot.borrow_mut().take());
    let Some(saved) = saved else {
        // Unreachable by construction -- `acquire_dispatcher_pin` only sets the
        // held flag after storing the mask -- but restoring nothing is the safe
        // reading, and leaving the flag set would retry it every inline op.
        DISPATCHER_PIN_HELD.with(|held| held.set(false));
        return;
    };
    match crate::decode_affinity::set_current_thread_affinity(&saved) {
        Ok(()) => {
            if report_inline_release {
                report_dispatcher_unpin(&format!(
                    "dispatcher affinity was active, but this dispatch runs every shard inline: \
                     reserved cpu released back to {} cpus for the life of this thread",
                    saved.len()
                ));
            }
        }
        Err(message) => report_dispatcher_unpin(&format!(
            "dispatcher affinity was active, but restoring this thread's affinity failed: \
             {message}; it stays on the reserved cpu"
        )),
    }
    DISPATCHER_PIN_HELD.with(|held| held.set(false));
}

/// The number of CPUs this process can actually keep busy: the affinity mask,
/// clamped by the cgroup CPU quota.
///
/// The two are different limits and only one of them is a set of CPUs. A cpuset
/// (`taskset`, `cpuset.cpus`, a pinned k8s guaranteed pod) narrows the mask, so
/// counting the mask is right. A *quota* (`docker --cpus`, `cpu.max`, the
/// default k8s CPU limit) narrows nothing: the mask still names every CPU on
/// the machine and the kernel simply stops scheduling the group once it has
/// spent its share of each period.
///
/// `available_parallelism` already accounts for both -- on Linux it returns
/// `min(CPU_COUNT(affinity), cgroup quota)` -- and the requested width is
/// clamped to it. The headroom reserve was not: it compared the width against
/// the *mask*, so under a quota the width was always strictly below the number
/// of usable CPUs the reserve was checking and the reserve was a permanent
/// no-op. The result on a quota-limited container is the exact configuration
/// the reserve exists to prevent: a worker for every CPU of the budget, all of
/// them spinning, plus a dispatcher thread that can only publish the next op by
/// preempting one of them.
///
/// `mask_len == 0` means the allowed set is unknown, and that answer is
/// preserved rather than replaced by the quota: it is what
/// [`reserve_single_group_headroom`] reads as "workers are unpinned, so they
/// cannot occupy a CPU the dispatcher needs", and turning it into a live budget
/// would silently start reserving on every platform that cannot report an
/// affinity mask (macOS, a seccomp-filtered container). `parallelism == 0`
/// means the platform could not report *that*, so the mask stands alone.
pub(super) fn effective_cpu_budget(mask_len: usize, parallelism: usize) -> usize {
    crate::persistent_pool_width::effective_cpu_budget(mask_len, parallelism)
}

/// CPUs this process may run on at once, as the platform reports it, or 0 when
/// it cannot. Injected into the shard helpers rather than read inside them so
/// their unit tests keep describing a synthetic host instead of this one.
pub(super) fn host_parallelism() -> usize {
    std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get)
}

/// Cap a single pinned worker group so at least [`DISPATCHER_RESERVED_CPUS`]
/// allowed CPU stays free for the inline dispatcher.
///
/// `allowed_count == 0` means the allowed set is unknown, so workers run
/// unpinned and cannot starve the dispatcher by occupying every core -- the
/// count is returned unchanged. When there is already headroom
/// (`total < allowed_count`) the count is likewise unchanged, so this is a
/// strict no-op unless the group would otherwise be fully subscribed. The result
/// is floored at one worker: even a user who sets
/// `NXRT_CPU_DECODE_THREADS=N` on an exactly-N-CPU cpuset gets N-1 pinned
/// workers (never zero); the single-CPU case is handled earlier by falling back
/// to the flat path in [`build_from_env`].
pub(super) fn reserve_single_group_headroom(
    total: usize,
    allowed_count: usize,
    core_count: usize,
) -> usize {
    crate::persistent_pool_width::reserve_single_group_headroom(
        total,
        allowed_count,
        core_count,
        DISPATCHER_RESERVED_CPUS,
    )
}

/// Cap each NUMA-split shard so at least [`DISPATCHER_RESERVED_CPUS`] CPU of that
/// node stays free for the inline dispatcher. Only nodes that would be fully
/// subscribed (`workers == node CPUs`) are reduced; a node that already has a
/// spare core is left untouched, so this is a no-op wherever headroom exists.
/// Each shard keeps at least one worker.
///
/// Note: this reserve compares against each node's *CPU list*, so like its
/// single-group sibling it cannot see a CPU quota (#2185). It is deliberately
/// left alone here: a quota is one global limit with no per-node share to
/// compare against, and unlike the single-group path a worker taken here is
/// *not* handed back -- `dispatcher_owns_a_shard` is false whenever there is
/// more than one shard -- so guessing a per-node budget would cost compute
/// width on hosts this change cannot measure. Tracked as #2195.
#[cfg(test)]
pub(super) fn reserve_split_headroom(shards: &mut [NodeShard]) {
    crate::persistent_pool_width::reserve_split_headroom(shards, DISPATCHER_RESERVED_CPUS);
}

/// The calling thread's OS thread id, or `None` where the platform exposes no
/// stable per-thread id. Linux only in practice: this exists so a harness can
/// find the dispatcher's `/proc/self/task/<tid>` entry, which has no
/// counterpart elsewhere.
///
/// `None` under Miri as well, for the same reason
/// [`SpmdDecodePools::sample_dispatcher_cpu`] is inert there: there is no
/// `/proc` to look the id up in, so recording one buys nothing and calling the
/// shim risks an unsupported-operation abort in a test that is running for a
/// different reason entirely.
pub(super) fn current_thread_os_id() -> Option<i64> {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        // Use the syscall rather than glibc's gettid wrapper, which was added
        // in glibc 2.30 and is unavailable in manylinux_2_28 wheels.
        // SAFETY: SYS_gettid takes no arguments and returns the calling
        // thread's kernel id.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) };
        (tid > 0).then_some(tid as i64)
    }
    #[cfg(not(all(target_os = "linux", not(miri))))]
    {
        None
    }
}

/// Report a realized-placement anomaly once.
///
/// Its own static for the same reason [`report_dispatcher_pin`] has one: a
/// placement that collapsed is not a fallback, and sharing a one-shot with
/// anything else would let whichever fired first silence this permanently --
/// which is materially how #1792 stayed unnoticed.
pub(super) fn report_spmd_placement(message: &str) {
    static REPORTED: OnceLock<()> = OnceLock::new();
    if REPORTED.set(()).is_ok() {
        #[cfg(feature = "tracing")]
        tracing_crate::debug!(placement = %message, "cpu decode pool placement");
        #[cfg(not(feature = "tracing"))]
        if std::env::var("NXRT_CALIB_DEBUG").is_ok() {
            eprintln!("nxrt: {message}");
        }
    }
}

/// Report the dispatcher-pin outcome once. Separate static from
/// [`report_spmd_fallback`]'s: this is not a fallback, and folding the two
/// would let whichever fired first silence the other.
pub(super) fn report_dispatcher_pin(message: &str) {
    static REPORTED: OnceLock<()> = OnceLock::new();
    if REPORTED.set(()).is_ok() {
        #[cfg(feature = "tracing")]
        tracing_crate::debug!(dispatcher_pin = %message, "cpu decode dispatcher pin");
        #[cfg(not(feature = "tracing"))]
        if std::env::var("NXRT_CALIB_DEBUG").is_ok() {
            eprintln!("nxrt: {message}");
        }
    }
}

/// Report, once, that the dispatcher gave the reserved CPU back.
///
/// Its own static rather than [`report_dispatcher_pin`]'s, for the reason that
/// function already gives for not sharing one: the pin message fires first by
/// construction, so a shared one-shot would mean the release -- the interesting
/// half, because it says the pool is contended and the knob has stopped
/// applying -- could never be printed.
pub(super) fn report_dispatcher_unpin(message: &str) {
    static REPORTED: OnceLock<()> = OnceLock::new();
    if REPORTED.set(()).is_ok() {
        #[cfg(feature = "tracing")]
        tracing_crate::debug!(dispatcher_pin = %message, "cpu decode dispatcher pin released");
        #[cfg(not(feature = "tracing"))]
        if std::env::var("NXRT_CALIB_DEBUG").is_ok() {
            eprintln!("nxrt: {message}");
        }
    }
}

/// Report, once per process, that a dispatch arrived on a pool whose workers are
/// already gone.
///
/// `warn` and ungated, unlike the placement/pin reports: this is not a
/// host-capability nuance that only a debugging session cares about. It means
/// every decode from this point on runs serially on the calling thread, which
/// presents as "the CPU EP got slow" and nothing else -- a permanent
/// order-of-magnitude cliff with no other symptom. Per #1812, a diagnostic that
/// only fires under `NXRT_CALIB_DEBUG` is a diagnostic nobody reads, and this
/// one has to reach whoever is looking at the slowdown.
///
/// Its own static, for the same reason the others have theirs: sharing one would
/// let whichever fired first silence this permanently.
pub(super) fn report_dispatch_after_shutdown() {
    static REPORTED: OnceLock<()> = OnceLock::new();
    if REPORTED.set(()).is_ok() {
        #[cfg(feature = "tracing")]
        tracing_crate::warn!(
            "cpu decode pool received a dispatch after shutdown joined its workers; every \
             decode op from here runs serially on the calling thread. This is a lifecycle \
             bug in the embedder: shutdown_pools() is teardown-only and the pool cannot be \
             rebuilt in the same process"
        );
        #[cfg(not(feature = "tracing"))]
        eprintln!(
            "nxrt: persistent SPMD decode pool: received a dispatch after shutdown \
             joined its workers; every decode op from here runs serially on the calling \
             thread. This is a lifecycle bug in the embedder: shutdown_pools() is \
             teardown-only and the pool cannot be rebuilt in the same process"
        );
    }
}

/// Log the first persistent-pool fallback/pinning problem once so a restricted
/// or unsupported host surfaces the reason without spamming every worker.
/// Emitted as `tracing::debug!` when the `tracing` feature is enabled, or
/// gated behind `NXRT_CALIB_DEBUG` otherwise.
pub(super) fn report_spmd_fallback(message: &str) {
    DECODE_PATH_LABEL.get_or_init(|| "flat");
    static REPORTED: OnceLock<()> = OnceLock::new();
    if REPORTED.set(()).is_ok() {
        #[cfg(feature = "tracing")]
        tracing_crate::debug!(path = "flat", reason = %message, "cpu decode pool fallback");
        #[cfg(not(feature = "tracing"))]
        if std::env::var("NXRT_CALIB_DEBUG").is_ok() {
            eprintln!("nxrt: persistent SPMD decode pool: {message}");
        }
    }
}

/// Record the selected decode path in the queryable [`DECODE_PATH_LABEL`] static
/// so callers can inspect it via [`decode_path_label`]. Emitted as
/// `tracing::debug!` when the `tracing` feature is enabled (visible to any
/// subscriber at `debug` level or below), or gated behind `NXRT_CALIB_DEBUG`
/// otherwise.
pub(super) fn report_pool_built(mode: PersistenceMode) {
    let label = match mode {
        // The fixed and stealing schedules both use this native executor.
        PersistenceMode::On => "spmd-pool",
        PersistenceMode::Adaptive => "adaptive",
        PersistenceMode::Off => "flat",
    };
    DECODE_PATH_LABEL.get_or_init(|| label);

    #[cfg(feature = "tracing")]
    {
        let workers = POOLS
            .get()
            .and_then(|p| p.as_ref())
            .map(|p| p.total_workers())
            .unwrap_or(0);
        tracing_crate::debug!(path = label, workers, "cpu decode path selected");
    }
    #[cfg(not(feature = "tracing"))]
    if std::env::var("NXRT_CALIB_DEBUG").is_ok() {
        static REPORTED: OnceLock<()> = OnceLock::new();
        if REPORTED.set(()).is_ok() {
            match mode {
                PersistenceMode::On => eprintln!(
                    "NXRT_CALIB: decode path = persistent SPMD pool (default). \
                     Set NXRT_CPU_DECODE_PERSISTENT_POOL=auto for load-adaptive \
                     selection, =0 for the flat legacy path"
                ),
                PersistenceMode::Adaptive => eprintln!(
                    "NXRT_CALIB: decode path = adaptive \
                     (NXRT_CPU_DECODE_PERSISTENT_POOL=auto); \
                     the initial decode steps are timed both ways and the faster path is \
                     kept permanently. Set =1 or unset for the deterministic pool, =0 for flat"
                ),
                PersistenceMode::Off => {}
            }
        }
    }
}
