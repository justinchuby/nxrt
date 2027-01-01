use super::*;

/// Keep a two-CPU compact default genuinely shared-host-safe.
///
/// One spawned worker plus the inline dispatcher are two runnable threads and
/// consume the entire restricted cpuset. The automatic compact policy keeps its
/// one compute lane but assigns it to the dispatcher instead, leaving one CPU
/// available to a co-tenant. Explicit widths and explicit `spread` retain their
/// requested/dedicated behavior.
pub(super) fn reserve_tiny_shared_default_for_dispatcher(
    shards: &mut [NodeShard],
    requested: usize,
) -> bool {
    if requested != 1
        || !crate::kernels::matmul_nbits::persistent_decode_threads_are_automatic()
        || crate::decode_affinity::CorePlacement::from_env()
            != crate::decode_affinity::CorePlacement::Compact
        || !crate::decode_affinity::allowed_cpus().is_some_and(|cpus| cpus.len() == 2)
        || shards.len() != 1
        || shards[0].workers != 1
    {
        return false;
    }
    shards[0].workers = 0;
    true
}

/// Whether the exact 2-core/4-thread shared-host default needs a mandatory
/// dispatcher pin.
///
/// Compact ordering puts the sole spawned worker on one logical CPU and the
/// next target on its SMT sibling. Binding the dispatcher to that sibling keeps
/// both active decode threads on one physical core, leaving the other physical
/// core wholly outside the decode affinity masks. Wider hosts retain the
/// measured unpinned-dispatcher policy; explicit spread remains the
/// dedicated-host opt-in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SharedTwoCoreDefaultStrategy {
    NotApplicable,
    PinDispatcher,
    DispatcherOnly,
}

pub(super) fn shared_two_core_default_strategy(
    shards: &[NodeShard],
    requested: usize,
    allowed: Option<&[usize]>,
) -> SharedTwoCoreDefaultStrategy {
    if !cfg!(target_os = "linux")
        || requested != 1
        || !crate::kernels::matmul_nbits::persistent_decode_threads_are_automatic()
        || crate::decode_affinity::CorePlacement::from_env()
            != crate::decode_affinity::CorePlacement::Compact
        || shards.len() != 1
        || shards[0].workers != 1
        || shards[0].cpus.len() != 4
        || allowed.is_none_or(|cpus| cpus.len() != 4)
    {
        return SharedTwoCoreDefaultStrategy::NotApplicable;
    }
    shared_two_core_default_strategy_with_topology(
        shards,
        allowed.expect("the length check above requires an allowed CPU set"),
        crate::core_topology::host(),
    )
}

pub(super) fn shared_two_core_default_strategy_with_topology(
    shards: &[NodeShard],
    allowed: &[usize],
    topology: Option<&crate::core_topology::CoreTopology>,
) -> SharedTwoCoreDefaultStrategy {
    let Some(cores) = topology else {
        return SharedTwoCoreDefaultStrategy::DispatcherOnly;
    };
    let populated: Vec<usize> = cores
        .cores()
        .iter()
        .map(|siblings| siblings.iter().filter(|cpu| allowed.contains(cpu)).count())
        .filter(|&count| count > 0)
        .collect();
    if populated != [2, 2] {
        return SharedTwoCoreDefaultStrategy::DispatcherOnly;
    }
    let worker_cpu = shards[0].cpus[0];
    let dispatcher_cpu = shards[0].cpus[1];
    if cores
        .siblings_of(worker_cpu)
        .is_some_and(|siblings| siblings.contains(&dispatcher_cpu))
    {
        SharedTwoCoreDefaultStrategy::PinDispatcher
    } else {
        SharedTwoCoreDefaultStrategy::DispatcherOnly
    }
}

/// Whether the inline dispatcher should own a compute shard.
///
/// True exactly when the single-group headroom reservation took a worker away
/// to keep a CPU free for the dispatcher: giving that CPU back a compute lane
/// restores the requested width without re-pinning a worker to every core. A
/// group that already had headroom is left alone, or the pool would be one lane
/// wider than the user asked for.
pub(super) fn dispatcher_owns_a_shard(shards: &[NodeShard], requested: usize) -> bool {
    shards.len() == 1 && shards[0].workers < requested
}

/// Whether `NXRT_CPU_DECODE_AFFINITY` is set to a non-empty value.
/// Adaptive calibration only engages when it is unset, so an explicit affinity
/// request is honored on the flat/numa path exactly as before.
pub(super) fn explicit_decode_affinity_set() -> bool {
    std::env::var(crate::decode_affinity::DECODE_AFFINITY_ENV)
        .ok()
        .is_some_and(|value| !value.trim().is_empty())
}

/// What an explicit [`DECODE_AFFINITY_ENV`] request means for the persistent
/// pool's CPU set.
///
/// Kept pure and separate from topology so the precedence is unit-tested
/// without env races or a particular host, in the same style as
/// [`persistence_mode_from_raw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExplicitAffinity {
    /// Unset, empty, or `numa-split`: the existing default placement already
    /// implements it, so nothing is overridden.
    DeferToDefault,
    /// `off`: the user asked for unpinned workers, so the pool must not pin.
    Unpinned,
    /// `compact` / `node:<index>`: the CPU set comes from the shared planner,
    /// which owns topology detection and the allowed-set intersection.
    FromPlan,
    /// A value that is not a selector at all. The caller rejects it before
    /// building a pool; it must never become a default-placement fallback.
    Malformed,
}

/// Map a raw [`DECODE_AFFINITY_ENV`] value to its meaning for this path.
///
/// `numa-split` defers because [`node_shards_with_allowed`]'s multi-node branch *is* the
/// numa-split layout; deferring keeps one implementation rather than two that
/// can drift.
///
/// An unparseable value is reported as [`ExplicitAffinity::Malformed`] so the
/// caller can reject it with the parser's complete accepted-mode menu.
pub(super) fn explicit_affinity_request(raw: Option<&str>) -> ExplicitAffinity {
    let Some(raw) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return ExplicitAffinity::DeferToDefault;
    };
    match crate::decode_affinity::DecodeAffinity::parse(Some(raw)) {
        Ok(crate::decode_affinity::DecodeAffinity::Off) => ExplicitAffinity::Unpinned,
        Ok(crate::decode_affinity::DecodeAffinity::Compact)
        | Ok(crate::decode_affinity::DecodeAffinity::Node(_)) => ExplicitAffinity::FromPlan,
        Ok(crate::decode_affinity::DecodeAffinity::NumaSplit) => ExplicitAffinity::DeferToDefault,
        Err(_) => ExplicitAffinity::Malformed,
    }
}

/// Resolve the shards an explicit affinity request asks for, or `None` to leave
/// the default placement in charge.
///
/// This is the fix for the case where `NXRT_CPU_DECODE_AFFINITY` was
/// parsed for nothing on the default pool: the worker CPUs came straight from
/// `sched_getaffinity`, so `off`, `compact` and `node:<index>` all produced
/// byte-identical placement. Only the *CPU set* is decided here -- how workers
/// are then laid out across it stays with the placement policy, so the two
/// concerns do not have to know about each other.
pub(super) fn explicit_affinity_shards_with_allowed(
    total: usize,
    allowed: Option<&[usize]>,
) -> Option<Vec<NodeShard>> {
    let raw = std::env::var(crate::decode_affinity::DECODE_AFFINITY_ENV).ok();
    let request = explicit_affinity_request(raw.as_deref());
    if request == ExplicitAffinity::Malformed {
        let message = crate::decode_affinity::DecodeAffinity::parse(raw.as_deref().map(str::trim))
            .expect_err("Malformed is produced only for a rejected selector");
        panic!("invalid CPU scheduler configuration: {message}");
    }
    explicit_affinity_shards_for(
        request,
        total,
        host_parallelism(),
        || match crate::decode_affinity::plan_decode_affinity(total) {
            Ok(plan) => {
                if let Some(message) = plan.log {
                    crate::kernels::matmul_nbits::report_decode_affinity_policy(&message);
                }
                plan.cpus
            }
            Err(message) => panic!("invalid CPU scheduler configuration: {message}"),
        },
        || allowed.map(<[usize]>::to_vec),
    )
}

/// The shard decision itself, with topology supplied by the caller.
///
/// Split from [`explicit_affinity_shards_with_allowed`] for the reason given on
/// [`parse_decode_blocktime`]: the env read is the only impure part, so keeping
/// it out means the precedence can be tested exhaustively without `set_var` and
/// without depending on the test host's NUMA layout.
///
/// `parallelism` is that same seam for the CPU *quota* -- the one limit that is
/// not visible in `allowed_cpus` (see [`effective_cpu_budget`]). It is passed
/// in rather than read from the host so a synthetic 16-CPU allowed set stays a
/// synthetic 16-CPU host on a 2-vCPU CI runner. `0` means "unknown", which is
/// what a test that is not describing a quota should pass.
pub(super) fn explicit_affinity_shards_for(
    request: ExplicitAffinity,
    total: usize,
    parallelism: usize,
    planned_cpus: impl FnOnce() -> Option<Vec<usize>>,
    allowed_cpus: impl FnOnce() -> Option<Vec<usize>>,
) -> Option<Vec<NodeShard>> {
    match request {
        ExplicitAffinity::DeferToDefault => None,
        ExplicitAffinity::Malformed => {
            panic!("a malformed affinity selector must be rejected before pool placement")
        }
        // An empty CPU list is how `SpmdDecodePools::build_with_schedule` reads
        // "do not pin": it resolves `cpus.get(worker % len.max(1))` to `None`
        // and skips the pin, keeping every worker.
        //
        // The worker *count* is still reserved against the allowed set, because
        // `off` means "do not pin", not "also run wider". Dropping the
        // reservation here would add an oversubscription mode that does not
        // exist today: under an external `taskset` of K CPUs with a requested
        // width of K, the pool would run K spinning workers plus the inline
        // dispatcher on K CPUs, and the dispatcher's preemption makes it the
        // straggler the whole barrier waits on. Reserving costs nothing on an
        // unconfined host, where an explicit request already stands the
        // process self-confinement down (`bound_process_to_decode_budget`) and
        // the allowed set is the whole machine.
        ExplicitAffinity::Unpinned => {
            let allowed = allowed_cpus().unwrap_or_default();
            let budget = effective_cpu_budget(allowed.len(), parallelism);
            let core_count = crate::core_topology::host()
                .map_or(0, |cores| cores.leaders_within(&allowed).len())
                .min(budget);
            let workers = reserve_single_group_headroom(total, budget, core_count);
            Some(vec![NodeShard {
                index: 0,
                cpus: Vec::new(),
                workers,
            }])
        }
        ExplicitAffinity::FromPlan => {
            let cpus = planned_cpus()?;
            if cpus.is_empty() {
                return None;
            }
            // Order through the same placement policy the default path uses. An
            // explicit request selects *which* CPUs, never how workers are laid
            // out across them; without this, `compact` (a NUMA-node selector)
            // would inherit whatever ordering happened to be lying around and
            // could quietly reintroduce the defect #1729 fixed. The layout
            // itself is chosen by `NXRT_CPU_DECODE_PLACEMENT`, whose
            // shared-host-safe default is compact.
            let cores = crate::core_topology::host();
            let cpus = crate::decode_affinity::order_pin_targets(&cpus, cores);
            let budget = effective_cpu_budget(cpus.len(), parallelism);
            let core_count = cores
                .map_or(0, |cores| cores.leaders_within(&cpus).len())
                .min(budget);
            let workers = reserve_single_group_headroom(total, budget, core_count);
            Some(vec![NodeShard {
                index: 0,
                cpus,
                workers,
            }])
        }
    }
}

/// Resolve the node shards for `total` workers: the multi-node split when the
/// (cpuset-restricted) topology exposes >=2 nodes, otherwise a single group.
///
/// In both cases the pinned-worker count is capped so the inline dispatcher
/// always keeps at least one allowed CPU free (see [`DISPATCHER_RESERVED_CPUS`]
/// and [`reserve_single_group_headroom`] / [`reserve_split_headroom`]). Without
/// that reservation a fully-subscribed cpuset (workers == allowed CPUs) pins a
/// spinning worker on every core, starving the dispatcher and collapsing
/// throughput.
///
/// An explicit affinity request is resolved first (see
/// [`explicit_affinity_shards_with_allowed`]); it selects the CPU *set*, and the worker
/// count is still capped by the same reservation.
pub(super) fn node_shards_with_allowed(total: usize, allowed: Option<&[usize]>) -> Vec<NodeShard> {
    node_shards_with(
        total,
        host_parallelism(),
        |total| explicit_affinity_shards_with_allowed(total, allowed),
        allowed,
    )
}

/// [`node_shards_with_allowed`] with the explicit-request lookup injected.
///
/// The seam exists so a test can prove the request is *consulted at all*. That
/// is the whole defect in #1792: the helpers below can each be correct while
/// `node_shards` never calls them, and every unit test of the helpers still
/// passes. Deleting the early return has to fail something.
pub(super) fn node_shards_with(
    total: usize,
    parallelism: usize,
    explicit: impl FnOnce(usize) -> Option<Vec<NodeShard>>,
    allowed: Option<&[usize]>,
) -> Vec<NodeShard> {
    // An explicit request wins over the default placement. Without this the
    // persistent pool reads the env var for exactly nothing.
    if let Some(shards) = explicit(total) {
        return shards;
    }
    let cores = crate::core_topology::host();
    let numa = NumaTopology::detect();
    let mut layout = resolve_pool_layout(PoolLayoutInputs {
        requested_workers: total,
        allowed_cpus: allowed,
        core_topology: cores,
        numa_topology: numa.as_ref(),
        available_parallelism: parallelism,
        service_cpus_per_numa_node: DISPATCHER_RESERVED_CPUS,
    });
    for shard in &mut layout.shards {
        shard.cpus = crate::decode_affinity::order_pin_targets(&shard.cpus, cores);
    }
    layout.shards
}

/// Allowed CPUs kept free for the inline dispatcher per pinned worker group.
///
/// The dispatcher is a single thread, so one spare core is sufficient for it to
/// run; reserving *per node* (see [`reserve_split_headroom`]) rather than once
/// globally guarantees the spare core lands on whichever socket the scheduler
/// places the dispatcher on, and keeps every node's completion-counter reads
/// unblocked on a NUMA-split layout. One is enough because there is exactly one
/// inline dispatcher thread to house, so giving up the single highest-index core
/// costs one worker's share of a bandwidth-bound loop while removing the
/// starvation cliff.
///
/// Under the shared-host default, the automatic width already accounts for the
/// dispatcher and leaves at least half the logical capacity outside the active
/// decode threads. Explicit widths and explicit `spread` may be wider; this
/// reserve is the final anti-starvation guard when either would otherwise fully
/// subscribe a worker group.
pub(super) const DISPATCHER_RESERVED_CPUS: usize = DEFAULT_SERVICE_CPUS_PER_NUMA_NODE;

/// Opt-in: bind the inline dispatcher to the CPU [`DISPATCHER_RESERVED_CPUS`]
/// reserved for it (`1`/`on`/`true`/`yes`). Default off except for the exact
/// 2-core/4-thread compact default, where binding to the worker's SMT sibling
/// is required to preserve one whole physical core for a co-tenant.
///
/// The reservation already keeps one allowed CPU clear of workers, because a
/// dispatcher sharing a core with a worker makes that worker a straggler the
/// whole barrier waits on -- 1.57x on qwen int4 at 16 cores, which is why
/// [`reserve_single_group_headroom`] exists. But reserving a CPU does not put
/// anything on it: the dispatcher is an ordinary unpinned thread, and nothing
/// stops the scheduler leaving it on a worker's core while the reserved CPU
/// sits idle. Whether that happens is now measurable rather than assumed --
/// [`SpmdDecodePools::dispatcher_observed_cpu`] samples the dispatcher's actual
/// CPU during the run, and a harness can compare it against
/// [`SpmdDecodePools::dispatcher_cpu`]. If the two diverge, the collision the
/// reserve was built to prevent is happening anyway, non-deterministically per
/// launch, which would also make it a candidate explanation for the
/// launch-to-launch dispersion that swamps width-16 A/B work.
///
/// Off by default deliberately, and for two independent reasons.
///
/// The first is that it has not earned a default. Measured against the
/// pre-registered single-knob rule on `7e274a4e2` -- 16 launches, 15 trusted --
/// it is faster in **15 of 15** launches and the median gain is **1.0953**,
/// under the 1.10 the rule requires: **REJECT**. A companion rule about
/// launch-to-launch dispersion failed its own self-test and certified nothing.
/// An earlier 6-launch run scored 1.1910 and ACCEPT; it did not replicate. The
/// mechanism is also unproven -- the migration counter says the unpinned
/// dispatcher moves at most once per launch, which is far too little to explain
/// anything, so whatever this does is not "it stops migrating".
///
/// The second is that binding the dispatching thread is not free of
/// consequence: it is the session thread, so it keeps that affinity after the
/// decode loop ends, and a subsequent prefill on the same thread would run
/// one-CPU-wide. Turning this into a default needs evidence that covers prefill
/// as well as decode, and that evidence does not exist yet. The knob is here so
/// the decode half can be measured at all.
///
/// The third was measured after the first two were written, and it is the
/// reason [`SpmdDecodePools::dispatch_inline`] gives the CPU back. The reserve
/// frees **one** CPU and every dispatching thread pins to it, while the pool
/// serves one dispatcher at a time -- so with the knob on, a second session's
/// dispatcher used to compute an entire op's shards inline while confined to
/// the CPU the first one was already sitting on. At width 16 on a 32-CPU host,
/// paired and order-alternated: **0.551x** of the unpinned arm at 2 sessions
/// (0/10) and **0.321x** at 4 (0/10), a loss that tracks `1/sessions`. With the
/// release in place the same cells read 1.027 and 1.019 and the single-session
/// gain is unchanged (1.074 against 1.078).
///
/// The release is Linux-only, because
/// [`crate::decode_affinity::set_current_thread_affinity`] is: on Windows the
/// pin is taken and reported but cannot be handed back, so the multi-session
/// cost above still applies there. That is one more reason this stays opt-in.
pub const DISPATCHER_PIN_ENV: &str = "NXRT_CPU_DECODE_DISPATCHER_PIN";

/// Whether [`DISPATCHER_PIN_ENV`] asks for the dispatcher to be pinned.
/// Read once per process, like every other decode knob, so a mid-run
/// environment change cannot make two ops disagree.
pub fn dispatcher_pin_requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(|| {
        std::env::var(DISPATCHER_PIN_ENV)
            .ok()
            .map(|raw| dispatcher_pin_from_raw(Some(raw.as_str())))
            .unwrap_or(false)
    })
}

/// Parse of [`DISPATCHER_PIN_ENV`], split out so the accepted spellings are
/// directly testable without touching process environment.
pub(super) fn dispatcher_pin_from_raw(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// Sample the dispatcher's CPU once every this many dispatches (minus one).
///
/// The dispatcher's *placement* is the quantity under study, and it is not a
/// constant: an unpinned thread migrates, so a single reading taken at the
/// first dispatch describes startup rather than steady state. Sampling costs
/// one `sched_getcpu` -- a vDSO read, no syscall -- per 1024 dispatches, which
/// at ~400 barriers per token is under three tokens' spacing and immaterial
/// beside the barrier itself.
pub(super) const DISPATCHER_CPU_SAMPLE_MASK: u32 = 1023;
