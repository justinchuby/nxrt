use super::*;

pub(super) fn decode_threads_env() -> Option<&'static str> {
    static VALUE: OnceLock<Option<String>> = OnceLock::new();
    VALUE
        .get_or_init(|| std::env::var(DECODE_THREADS_ENV).ok())
        .as_deref()
}

pub(super) fn configured_decode_threads() -> Option<usize> {
    let available = available_parallelism();
    resolve_decode_threads_with_override(decode_threads_override(), decode_threads_env(), available)
}

/// The worker count for the persistent SPMD decode pool ([`crate::decode_spmd`]).
///
/// It honors `NXRT_CPU_DECODE_THREADS` when set (`0` opts out), but when
/// the variable is unset it uses a *different, higher* default than the flat
/// pool: `default_persistent_threads` instead of the flat pool's eight-worker
/// ceiling. Compact placement budgets the dispatcher and spawned workers
/// together so at least half the process's logical CPU capacity stays available
/// even in a one-CPU-per-core cpuset; explicit spread may use one worker per
/// allowed physical core. The flat Rayon pool caps at eight because its per-op
/// fork/join regresses beyond that; the persistent pool replaces that fork/join
/// with one hot broadcast barrier.
pub fn configured_persistent_decode_threads() -> Option<usize> {
    let allowed = crate::decode_affinity::allowed_cpus();
    configured_persistent_decode_threads_with_allowed(allowed.as_deref())
}

pub(crate) fn configured_persistent_decode_threads_with_allowed(
    allowed: Option<&[usize]>,
) -> Option<usize> {
    let value = decode_threads_env();
    let available = available_parallelism();
    let uses_default = persistent_decode_threads_are_automatic_for(value);
    let allowed_physical_cores = crate::core_topology::host()
        .map(|topology| {
            allowed.map_or_else(
                || topology.core_count(),
                |cpus| topology.physical_cores_within(cpus),
            )
        })
        .filter(|&cores| cores > 0);
    let threads = resolve_persistent_decode_threads_with_override(
        decode_threads_override(),
        value,
        available,
        allowed_physical_cores,
    );
    if !uses_default {
        return threads;
    }
    // On Apple Silicon, when no explicit thread count was set, override the
    // generic `available/2` default with `P_cores - 1`. The SPMD dispatcher
    // thread spin-waits on completion counters, occupying one P-core; using
    // P_cores - 1 workers fills the performance cluster exactly. This is
    // derived at runtime from `hw.perflevel0.physicalcpu` and generalizes
    // across all Apple Silicon tiers. Falls back silently on Intel Macs.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if let Some(perf_cores) = performance_core_count() {
        let override_threads = perf_cores.saturating_sub(1).max(1).min(available);
        return Some(override_threads);
    }

    let cores = crate::core_topology::host();
    let numa = crate::decode_affinity::NumaTopology::detect();
    crate::persistent_pool_width::resolve_default_pool_width(
        crate::persistent_pool_width::DefaultPoolWidthInputs {
            allowed_cpus: allowed,
            core_topology: cores,
            numa_topology: numa.as_ref(),
            available_parallelism: available,
            architecture_cap: default_persistent_architecture_cap(),
            service_cpus_per_numa_node:
                crate::persistent_pool_width::DEFAULT_SERVICE_CPUS_PER_NUMA_NODE,
            placement: crate::decode_affinity::CorePlacement::from_env(),
        },
    )
    .map(|plan| plan.global_workers)
    .or(threads)
}

pub(crate) fn persistent_decode_threads_are_automatic() -> bool {
    persistent_decode_threads_are_automatic_for(decode_threads_env())
}

pub(super) fn persistent_decode_threads_are_automatic_for(raw: Option<&str>) -> bool {
    decode_threads_override().is_none()
        && raw.is_none_or(|value| value.is_empty() || value.parse::<usize>().is_err())
}

/// Process-wide architecture ceiling for the automatic persistent-pool width.
///
/// It is applied after affinity/topology and `available_parallelism` establish
/// the global capacity, but before NUMA distribution and per-node service-core
/// headroom. Explicit user budgets bypass it.
pub(super) fn default_persistent_architecture_cap() -> Option<usize> {
    #[cfg(all(
        target_arch = "aarch64",
        not(any(target_os = "macos", target_os = "ios"))
    ))]
    {
        // Snapdragon/X Elite style ARM64 hosts have measured their decode
        // roofline at 6--8 workers. This is a ceiling, not an instruction to
        // inflate an SMT/restricted topology with fewer than eight physical
        // leaders to exactly eight workers.
        Some(MAX_TOPOLOGY_DECODE_THREADS)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        not(any(target_os = "macos", target_os = "ios"))
    )))]
    {
        None
    }
}

/// Set or clear a process-local CPU decode worker budget.
///
/// This is the programmatic equivalent of `NXRT_CPU_DECODE_THREADS`, with
/// higher precedence. Call it before constructing a native decode session; pools
/// are initialized lazily and retain their initial size for the process lifetime.
///
/// When an explicit budget is set, native CPU EP initialization also bounds the
/// global (native prefill) Rayon pool and, on Linux, the process CPU affinity to
/// the budget (see [`bound_process_to_decode_budget`]), so the budget governs
/// the whole engine -- not just the steady-decode SPMD pool.
pub fn set_decode_thread_budget(threads: Option<usize>) -> std::result::Result<(), &'static str> {
    if threads == Some(0) {
        return Err("CPU decode thread budget must be greater than zero");
    }
    DECODE_THREADS_OVERRIDE.store(threads.unwrap_or(0), Ordering::Release);
    Ok(())
}

pub(super) fn decode_threads_override() -> Option<usize> {
    std::num::NonZeroUsize::new(DECODE_THREADS_OVERRIDE.load(Ordering::Acquire))
        .map(std::num::NonZeroUsize::get)
}

/// The CPU decode thread budget, if one was configured explicitly.
///
/// Returns the programmatic override set by [`set_decode_thread_budget`] when
/// present, otherwise a positive `NXRT_CPU_DECODE_THREADS`, otherwise
/// `None`. Unlike [`configured_persistent_decode_threads`] this applies no
/// default: `None` means "nobody asked for a specific width", which is what a
/// caller needs to know before substituting a default of its own.
///
/// `0` (the documented opt-out) reads as `None` for the same reason — it is a
/// request to *not* size a pool from this knob.
pub fn decode_thread_budget() -> Option<usize> {
    decode_threads_override().or_else(|| {
        decode_threads_env()?
            .parse::<usize>()
            .ok()
            .filter(|threads| *threads > 0)
    })
}

/// Whether static attributes and the selected dot kernel make a constant
/// decode weight a candidate for the legacy f32 retention family.
///
/// This mirrors the dispatch branch order: earlier packed/on-the-fly routes
/// are excluded. It does not inspect the provider's retention ceiling or the
/// available Host capacity, and does not promise a cached allocation. Real
/// kernel tests pin the classification with retention admitted and sufficient
/// capacity; separate tests cover declined retention and refused Host grants.
/// `n`/`k` are only consulted for the MLAS route's shape capability probe.
#[allow(clippy::too_many_arguments)]
pub fn nbits_decode_f32_retention_candidate(
    bits: usize,
    block_size: usize,
    accuracy_level: i64,
    n: usize,
    k: usize,
    has_zero_points: bool,
    has_g_idx: bool,
) -> bool {
    let dot_kernel = selected_dot_kernel();
    // (A) borrowed_affine_int4 on-the-fly path: bits==4, accuracy_level==0,
    // no g_idx, symmetric OR asymmetric. Dequantizes per call, no resident
    // cache. Constant initializers are contiguous host slices, so the runtime
    // slice guards this path also checks always hold here.
    //
    // Symmetry is deliberately NOT part of this condition. #979 extended the
    // borrowed path to symmetric int4 (implicit midpoint 8, no zero_points
    // input); before that, symmetric fell through to the resident f32 cache and
    // paid ~8x the file size in RAM. This predictor must track the kernel's gate
    // exactly — when it did not, it over-reported `resident_f32_cache_bytes` for
    // symmetric models and the governed cache decision (#987) would have
    // declined a cache that was never going to be built.
    if bits == 4 && accuracy_level == 0 && !has_g_idx {
        return false;
    }
    // (B) MLAS SQNBit path (feature-gated). When present and the shape is
    // supported it consumes the packed weight directly, never the f32 cache.

    {
        let _ = (n, k);
    }
    // (C) 2-bit packed path.
    if bits == 2 && !has_g_idx {
        return false;
    }
    // (D) int4-direct decode (accuracy_level==4, host supports it).
    if bits == 4
        && accuracy_level == 4
        && !has_g_idx
        && dot_kernel.supports_int4_direct(block_size, has_zero_points)
    {
        return false;
    }
    // (E) int8-repacked decode (accuracy_level==4).
    if bits == 4 && accuracy_level == 4 && !has_g_idx {
        return false;
    }
    // (F) 8-bit on-the-fly decode (one byte per element, no f32 expansion).
    if bits == 8 && !has_g_idx {
        return false;
    }
    // (G) Terminal generic m==1 path: materializes the resident f32 weight_nk.
    true
}

/// Nominal per-node cost of a candidate native f32 weight expansion.
/// This admission estimate is neither a reservation nor a live-memory counter.
///
/// Compact native packs and decoder/activation scratch are outside this
/// estimate; zero does not imply zero-copy execution. F32 NK cache entries
/// share the executor node's immutable state across shape variants; policy or
/// physical-capacity refusal may retain none. Active evicted payloads keep
/// their owned Host grants, which authorize live bytes independently of this
/// estimate.
#[allow(clippy::too_many_arguments)]
pub fn planned_nbits_node_retained_bytes(
    bits: usize,
    block_size: usize,
    accuracy_level: i64,
    n: usize,
    k: usize,
    has_zero_points: bool,
    has_g_idx: bool,
) -> u64 {
    if nbits_decode_f32_retention_candidate(
        bits,
        block_size,
        accuracy_level,
        n,
        k,
        has_zero_points,
        has_g_idx,
    ) {
        (n as u64).saturating_mul(k as u64).saturating_mul(4)
    } else {
        0
    }
}

/// Sum of nominal NBits retention candidates for a graph's constant weights.
///
/// This combines [`planned_nbits_node_retained_bytes`] for planning before
/// provider construction. It excludes compact native packs, transient buffers,
/// scratch and the runtime number of shape-keyed kernel instances. Actual f32
/// payloads still acquire owned Host grants; this estimate never reserves or
/// promises capacity and cannot replace live accounting.
pub fn planned_nbits_retained_bytes(graph: &Graph) -> u64 {
    let mut total = 0_u64;
    for node in graph.nodes().values() {
        if !is_post_bias(node)
            && !LazyWeightBoundary::MatMulNBits.matches(node.domain(), &node.op_type)
        {
            continue;
        }
        // Only constant weights are cached; a non-constant B input rebuilds a
        // transient dequant per call, so it never holds a resident expansion.
        let Some(Some(weight_value)) = node.inputs().get(1) else {
            continue;
        };
        if !graph.initializers().contains_key(weight_value) {
            continue;
        }
        let bits = node
            .attr("bits")
            .and_then(Attribute::as_int)
            .unwrap_or(4)
            .max(0) as usize;
        let block_size = node
            .attr("block_size")
            .and_then(Attribute::as_int)
            .unwrap_or(0)
            .max(0) as usize;
        let accuracy_level = node
            .attr("accuracy_level")
            .and_then(Attribute::as_int)
            .unwrap_or(0);
        let Some(n) = node.attr("N").and_then(Attribute::as_int) else {
            continue;
        };
        let Some(k) = node.attr("K").and_then(Attribute::as_int) else {
            continue;
        };
        if n <= 0 || k <= 0 {
            continue;
        }
        let (n, k) = (n as u64, k as u64);
        let has_zero_points = matches!(node.inputs().get(3), Some(Some(_)));
        let has_g_idx = matches!(node.inputs().get(4), Some(Some(_)));
        total = total.saturating_add(planned_nbits_node_retained_bytes(
            bits,
            block_size,
            accuracy_level,
            n as usize,
            k as usize,
            has_zero_points,
            has_g_idx,
        ));
    }
    total
}

/// should be built with, given the explicit decode budget.
///
/// Only an *explicit* budget bounds the global pool: the process-local override
/// (from [`set_decode_thread_budget`]) or a positive `NXRT_CPU_DECODE_THREADS`.
/// An unset budget returns `None` so the default `available_parallelism()`
/// sizing is left untouched (no regression to the out-of-box path); the opt-out
/// `NXRT_CPU_DECODE_THREADS=0` and any unparseable value likewise return
/// `None`. The result is clamped to `available` so a budget larger than the host
/// never over-subscribes.
pub(super) fn resolve_rayon_global_threads(
    override_threads: Option<usize>,
    raw: Option<&str>,
    available: usize,
) -> Option<usize> {
    let available = std::num::NonZeroUsize::new(available)?.get();
    let requested = match override_threads {
        Some(threads) if threads > 0 => threads,
        Some(_) => return None,
        None => match raw?.trim().parse::<usize>() {
            Ok(0) => return None,
            Ok(threads) => threads,
            Err(_) => return None,
        },
    };
    Some(requested.min(available))
}

/// Guards the one-shot process-wide "good CPU citizen" bounding so it runs at
/// most once and only its first attempt logs.
pub(super) static PROCESS_BUDGET_BOUND: OnceLock<()> = OnceLock::new();

/// Whether an explicit decode budget asks for more workers than the host has
/// physical cores, returning that core count when it does.
///
/// `None` whenever the topology is unknown or the request fits: an unknown
/// topology is never an occasion to warn, and neither is a budget at or below
/// the core count.
///
/// Split out as a pure function because the interesting part is the policy, and
/// this way it is testable without a host to interrogate.
pub(super) fn budget_beyond_physical_cores(
    threads: usize,
    physical: Option<usize>,
) -> Option<usize> {
    physical.filter(|&cores| cores > 0 && threads > cores)
}

/// Warn once when an explicit decode budget oversubscribes the physical cores.
///
/// Every pool this budget sizes -- the global Rayon pool built below, the decode
/// pool, and the task runtime's lanes -- is a worker set that either spins or
/// fork-joins. Past one worker per physical core the surplus workers are SMT
/// siblings of workers that already exist, and
/// [`crate::core_topology::cap_spinning_workers`] already refuses to spin that
/// many for exactly this reason.
///
/// The cost is paid twice, and it is large. Measured on a 16-physical-core /
/// 32-logical host, raising the budget from 16 to 32 for an int4 decode GEMM:
///
/// | budget | steady-state wall | CPU per inference | pool construction |
/// | --- | --- | --- | --- |
/// | 16 | 0.921 ms | 13.99 ms | 1.55 CPU-s |
/// | 32 | 0.934 ms | 15.17 ms | 3.67 CPU-s |
///
/// No wall-clock gain at all, 8% more CPU per inference, and 2.4x the one-off
/// construction cost -- which is futex and yield-spin churn while ~2x the
/// threads come up, and which grows faster than linearly in the worker count.
/// Larger prefill shapes in the same diagnostic harness measured the same way
/// or worse. The runtime honours the request either way; this only makes a
/// request that cannot pay for itself visible instead of silent.
pub(super) fn report_budget_beyond_physical_cores(threads: usize) {
    let Some(cores) =
        budget_beyond_physical_cores(threads, crate::core_topology::allowed_physical_cores())
    else {
        return;
    };
    eprintln!(
        "nxrt: CPU decode budget {threads} exceeds the {cores} physical cores available \
         to this process; the surplus workers are SMT siblings that contend rather than add \
         throughput, and they cost both CPU per inference and a larger one-off pool \
         construction. Consider {DECODE_THREADS_ENV}={cores} unless a measurement on this host \
         says otherwise"
    );
}

pub fn bound_process_to_decode_budget() {
    try_bound_process_to_decode_budget()
        .unwrap_or_else(|message| panic!("invalid CPU scheduler configuration: {message}"));
}

/// Fallible implementation used by CPU EP initialization so invalid scheduler
/// selectors surface as an initialization error before any affinity is changed.
pub(crate) fn try_bound_process_to_decode_budget() -> std::result::Result<(), String> {
    crate::decode_affinity::validate_scheduler_configuration()?;
    if PROCESS_BUDGET_BOUND.set(()).is_err() {
        return Ok(());
    }
    let available = available_parallelism();
    let Some(threads) =
        resolve_rayon_global_threads(decode_threads_override(), decode_threads_env(), available)
    else {
        return Ok(());
    };

    // Before the affinity mask narrows the allowed set, so the request is judged
    // against the machine the caller was looking at when they chose the budget.
    report_budget_beyond_physical_cores(threads);

    // Apply the process CPU affinity mask *before* building the Rayon global
    // pool so its worker threads inherit the restricted CPU set.
    #[cfg(target_os = "linux")]
    if crate::decode_affinity::explicit_decode_affinity_requested() {
        eprintln!(
            "nxrt: CPU decode budget {threads} bounds the native prefill Rayon pool; \
             process CPU affinity is left to the explicit NXRT_CPU_DECODE_AFFINITY setting"
        );
    } else if let Some(cpus) = crate::decode_affinity::select_budget_cpus(threads) {
        match crate::decode_affinity::set_current_thread_affinity(&cpus) {
            Ok(()) => eprintln!(
                "nxrt: CPU decode budget {threads} confined the process to {count} CPUs \
                 {cpus:?} (prefill + decode stay off the rest of the machine)",
                count = cpus.len()
            ),
            Err(message) => eprintln!(
                "nxrt: CPU decode budget {threads}: could not apply process CPU affinity \
                 ({message}); the Rayon thread-count bound still applies"
            ),
        }
    }

    match rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(prefill_worker_name)
        .build_global()
    {
        Ok(()) => eprintln!(
            "nxrt: CPU decode budget {threads} bounded the global Rayon pool \
             (native prefill parallelism capped at {threads} workers)"
        ),
        Err(err) => eprintln!(
            "nxrt: CPU decode budget {threads}: the global Rayon pool was already built \
             and cannot be resized ({err}); set the budget before the first inference to bound \
             native prefill parallelism"
        ),
    }
    Ok(())
}

/// Name for a worker in the process-wide native prefill Rayon pool.
///
/// Rayon does not name `build_global` workers by default, and an unnamed
/// thread's `comm` defaults to the *process* name — so an unnamed pool of
/// `N` workers reads, in `ps`/`top`/`/proc/<pid>/task`, as `N` extra copies
/// of the host binary rather than as a pool. That made this pool the single
/// largest unattributed block of threads in a budgeted process (an explicit
/// budget of `N` more than doubles the thread count, and until now `N` of
/// those were anonymous).
///
/// Deliberately short: Linux truncates `comm` to 15 bytes, so the longer
/// `onnx-genai-`-prefixed convention used elsewhere in this crate collapses
/// to `onnx-genai-deco`/`onnx-genai-spmd` and loses the index. This form
/// survives truncation intact for every width this pool is ever built at,
/// which is the whole point of naming it.
pub(super) fn prefill_worker_name(index: usize) -> String {
    format!("nxgn-prefill-{index}")
}

/// Conservative pre-topology fallback for the persistent pool.
///
/// The dispatcher publishes every operation and spin-waits for completion, so
/// it is an active decode thread even when it owns no output shard. The fallback
/// therefore assigns workers from the capacity left after the dispatcher and
/// keeps at least half the logical CPUs available to co-tenants. The
/// policy-aware resolver later replaces this value with the same shared-host
/// rule for `compact`, or with the physical-core width for explicit `spread`.
pub(super) fn default_persistent_threads(
    available: usize,
    _allowed_physical_cores: Option<usize>,
) -> Option<usize> {
    let available = std::num::NonZeroUsize::new(available)?.get();
    let default = available.saturating_sub(1) / 2;
    Some(default.clamp(1, available))
}

/// Query the performance-core count on Apple Silicon via sysctl.
/// Returns `None` on Intel Macs or if the query fails.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(super) fn performance_core_count() -> Option<usize> {
    use std::ffi::CString;
    let name = CString::new("hw.perflevel0.physicalcpu").ok()?;
    let mut value: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    // SAFETY: sysctlbyname reads a kernel sysctl into a correctly-sized buffer.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            &raw mut value as *mut std::ffi::c_void,
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && value > 0 {
        Some(value as usize)
    } else {
        None
    }
}

/// Resolve the persistent-pool worker count from the raw `NXRT_CPU_DECODE_THREADS`
/// value and the host's logical CPU count. `Some("0")` opts out (`None`); an
/// explicit positive count is honored (clamped to `available`); an unset or
/// unparseable value falls back to `default_persistent_threads`.
#[cfg(test)]
pub(super) fn resolve_persistent_decode_threads(
    raw: Option<&str>,
    available: usize,
) -> Option<usize> {
    resolve_persistent_decode_threads_with_override(None, raw, available, None)
}

pub(super) fn resolve_persistent_decode_threads_with_override(
    override_threads: Option<usize>,
    raw: Option<&str>,
    available: usize,
    allowed_physical_cores: Option<usize>,
) -> Option<usize> {
    let available = std::num::NonZeroUsize::new(available)?.get();
    let default = default_persistent_threads(available, allowed_physical_cores)?;
    let threads = match override_threads {
        Some(threads) => threads,
        None => match raw {
            Some("0") => return None,
            Some(raw) => raw
                .parse::<usize>()
                .ok()
                .filter(|threads| *threads > 0)
                .unwrap_or(default),
            None => default,
        },
    };
    Some(threads.min(available))
}

pub(super) fn available_parallelism() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// Resolve the lazy decode width for [`with_decode_pool_lazy`] without
/// repeating env reads or unnecessary OS queries.
///
/// Once `DECODE_POOL` is built, its width is fixed for the process lifetime and
/// returned directly. Explicit `NXRT_CPU_DECODE_THREADS=0` opt-out (with
/// no programmatic override) also short-circuits in O(1). On non-Linux hosts
/// (no per-thread affinity mask), the pre-build width is cached per thread; on
/// Linux, pre-build calls read live `available_parallelism()` so same-thread
/// affinity mask changes are always respected.
pub(super) fn lazy_decode_threads() -> Option<usize> {
    if let Some(Ok(pool)) = DECODE_POOL.get() {
        return pool.as_ref().map(rayon::ThreadPool::current_num_threads);
    }
    let override_raw = DECODE_THREADS_OVERRIDE.load(Ordering::Acquire);
    let override_threads =
        std::num::NonZeroUsize::new(override_raw).map(std::num::NonZeroUsize::get);
    let env_val = decode_threads_env();
    if override_threads.is_none() && env_val == Some("0") {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        resolve_decode_threads_with_override(override_threads, env_val, available_parallelism())
    }
    #[cfg(not(target_os = "linux"))]
    {
        thread_local! {
            static CACHE: Cell<Option<(usize, Option<usize>)>> = const { Cell::new(None) };
        }
        CACHE.with(|cell| {
            if let Some((cached_override, width)) = cell.get()
                && cached_override == override_raw
            {
                return width;
            }
            let width = resolve_decode_threads_with_override(
                override_threads,
                env_val,
                available_parallelism(),
            );
            cell.set(Some((override_raw, width)));
            width
        })
    }
}

/// Choose a bounded decode pool from the host's logical CPU count.
///
/// Decode projections are small and bandwidth-bound, so worker demand grows
/// much more slowly than core count: `1 + ceil(log2(logical_cpus))` gives 3
/// workers on 4-way hosts, 4 on 8-way hosts, and the profiled 8 workers on the
/// 96-way Xeon. The measured eight-worker ceiling limits fork/join overhead, and
/// the result never exceeds the CPUs available to a cgroup.
pub(super) fn default_decode_threads(available: usize) -> Option<usize> {
    let available = std::num::NonZeroUsize::new(available)?.get();
    let ceil_log2 = usize::BITS as usize - (available - 1).leading_zeros() as usize;
    Some(
        (ceil_log2 + 1)
            .min(MAX_TOPOLOGY_DECODE_THREADS)
            .min(available),
    )
}

#[cfg(test)]
pub(super) fn resolve_decode_threads(raw: Option<&str>, available: usize) -> Option<usize> {
    resolve_decode_threads_with_override(None, raw, available)
}

pub(super) fn resolve_decode_threads_with_override(
    override_threads: Option<usize>,
    raw: Option<&str>,
    available: usize,
) -> Option<usize> {
    let available = std::num::NonZeroUsize::new(available)?.get();
    let default = default_decode_threads(available)?;
    let threads = match override_threads {
        Some(threads) => threads,
        None => match raw {
            Some("0") => return None,
            Some(raw) => raw.parse::<usize>().unwrap_or(default),
            None => default,
        },
    };
    (threads > 0).then(|| threads.min(available))
}

/// Default worker count for the **dense-f32** decode pool (`DENSE_DECODE_POOL`).
///
/// The dense path runs the multi-threaded MLAS GEMM, which scales past the flat
/// pool's eight-worker ceiling but is memory-bandwidth-bound, so it plateaus
/// once the memory controllers saturate. `available / 4`, clamped to
/// `[8, MAX_DENSE_DECODE_THREADS]`, lands inside the measured plateau on large
/// hosts (24 workers on a 96-way 2-socket Xeon) while still using every core on
/// small hosts. Derived purely from the logical CPU count (Rule 2, no per-model
/// tuning); `NXRT_CPU_DECODE_THREADS` overrides it.
pub(super) fn default_dense_decode_threads(available: usize) -> Option<usize> {
    let available = std::num::NonZeroUsize::new(available)?.get();
    let scaled = (available / 4).max(1);
    Some(
        scaled
            .clamp(8.min(available), MAX_DENSE_DECODE_THREADS)
            .min(available),
    )
}

/// Resolve the dense-f32 decode pool worker count from the raw
/// `NXRT_CPU_DECODE_THREADS` value and the host's logical CPU count.
/// `Some("0")` opts out (`None` → run on the global Rayon pool); an explicit
/// positive count is honored (clamped to `available`); unset/unparseable falls
/// back to [`default_dense_decode_threads`].
#[cfg(test)]
pub(super) fn resolve_dense_decode_threads(raw: Option<&str>, available: usize) -> Option<usize> {
    resolve_dense_decode_threads_with_override(None, raw, available)
}

pub(super) fn resolve_dense_decode_threads_with_override(
    override_threads: Option<usize>,
    raw: Option<&str>,
    available: usize,
) -> Option<usize> {
    let available = std::num::NonZeroUsize::new(available)?.get();
    let default = default_dense_decode_threads(available)?;
    let threads = match override_threads {
        Some(threads) => threads,
        None => match raw {
            Some("0") => return None,
            Some(raw) => raw
                .parse::<usize>()
                .ok()
                .filter(|threads| *threads > 0)
                .unwrap_or(default),
            None => default,
        },
    };
    Some(threads.min(available))
}

pub(super) fn configured_dense_decode_threads() -> Option<usize> {
    let available = available_parallelism();
    resolve_dense_decode_threads_with_override(
        decode_threads_override(),
        decode_threads_env(),
        available,
    )
}

pub(super) fn build_decode_pool(
    threads: Option<usize>,
) -> std::result::Result<Option<rayon::ThreadPool>, String> {
    threads
        .map(|threads| {
            let affinity_cpus = decode_affinity_cpus(threads)?;
            let mut builder = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|index| format!("onnx-genai-decode-{index}"));
            if let Some(cpus) = affinity_cpus {
                builder = builder.start_handler(move |worker_index| {
                    // Pin each worker to a distinct CPU of the selected NUMA node
                    // so the per-op fork-join barrier and the streamed weights
                    // stay node-local. Best-effort: a restricted cgroup that
                    // rejects the request is logged once, not fatal, so decode
                    // still runs (unpinned) rather than failing outright.
                    let cpu = cpus[worker_index % cpus.len()];
                    if let Err(message) = crate::decode_affinity::pin_current_thread_to_cpu(cpu) {
                        report_decode_affinity_failure(&message);
                    }
                });
            }
            builder
                .build()
                .map_err(|err| format!("failed to build {DECODE_THREADS_ENV} pool: {err}"))
        })
        .transpose()
}

/// Resolve the CPU set the decode pool should pin `threads` workers to, honoring
/// the explicit [`crate::decode_affinity::DECODE_AFFINITY_ENV`] switch, the
/// auto-enable policy, and the process's allowed CPU set (cpuset/taskset). The
/// chosen auto-policy is logged once at info. Returns `Ok(None)` when pinning is
/// off, unsupported, or declined; propagates malformed configuration as a clear
/// error.
pub(super) fn decode_affinity_cpus(
    threads: usize,
) -> std::result::Result<Option<Vec<usize>>, String> {
    let plan = crate::decode_affinity::plan_decode_affinity(threads)?;
    if let Some(message) = plan.log {
        report_decode_affinity_policy(&message);
    }
    Ok(plan.cpus)
}

/// Log the decode-affinity auto-policy decision once (info): whether pinning was
/// auto-enabled, declined (cpuset/single-node/unsupported OS), and why.
pub(crate) fn report_decode_affinity_policy(message: &str) {
    static REPORTED: OnceLock<()> = OnceLock::new();
    if REPORTED.set(()).is_ok() {
        eprintln!(
            "nxrt: native CPU worker affinity policy: {message}. \
             This configures CPU kernels only and does not select the decode backend"
        );
    }
}

/// Log the first decode-affinity pinning failure once so a restricted
/// environment surfaces the reason without spamming every worker.
pub(super) fn report_decode_affinity_failure(message: &str) {
    static REPORTED: OnceLock<()> = OnceLock::new();
    if REPORTED.set(()).is_ok() {
        eprintln!(
            "nxrt: decode-pool CPU affinity unavailable; \
             continuing without pinning ({message})"
        );
    }
}
