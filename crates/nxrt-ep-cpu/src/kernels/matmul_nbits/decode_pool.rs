use super::*;

/// Run an M=1 decode kernel *without* installing the decode pool up front.
///
/// `with_decode_pool` pays a Rayon `install` per call: the pool's workers are
/// woken, one runs the kernel, and the rest find nothing to do and go back to
/// sleep. When the flat fan-out inside then routes to the task runtime -- which
/// is the whole point of [`flat_fan_out`] -- not one of those workers performs
/// any model work. Measured on `gemm_nbits_llama3_8b_mlp_t1` at a 16-core
/// budget, that crossing costs a fixed ~1.8 ms of CPU per forward (~9.5% of
/// process CPU) and it is *per dispatch*, not idle spin: holding the iteration
/// count fixed and stretching the inter-token gap from 100 us to 4000 us grew
/// wall 2.9x while the pool's CPU stayed flat (360 ms -> 350 ms).
///
/// So the install is deferred to the one place that genuinely needs a Rayon
/// pool -- the `PrefillFanOut::Wide` arm of [`parallel_output_rows_repeated`] --
/// and a model whose fan-outs all route to the task runtime never builds the
/// decode pool at all.
///
/// # Invariant
///
/// Only call this around a kernel whose *sole* parallelism is
/// `parallel_output_rows`. A kernel that reaches Rayon by any other route
/// (`packed_nbits_gemm`, `borrowed_affine_int4_matmul_prefill`, `int8_matmul`
/// and `kai_sdot_matmul_m1` all call `par_chunks_mut` directly) would silently
/// run that work on the global pool instead of the bounded, pinned decode pool.
/// `packed_nbits_gemv`, `gemv_nk` and the `m == 1` half of the borrowed int4
/// path were audited against this; every other call site keeps
/// `with_decode_pool`.
///
/// Routing is unchanged: while deferred, [`deferred_decode_width`] reports the
/// width the pool *would* have had, which is exactly what
/// `rayon::current_num_threads()` returned inside the installation.
pub(super) fn with_decode_pool_lazy<T: Send>(operation: impl FnOnce() -> T + Send) -> Result<T> {
    #[cfg(test)]
    DEFERRED_DECODE_TEST_CALLS.fetch_add(1, Ordering::Relaxed);
    // Already resident inside a real installation: identical to `with_decode_pool`.
    if IN_DECODE_POOL.with(Cell::get) {
        return Ok(operation());
    }
    // A construction failure already observed must keep failing the forward
    // rather than silently degrading to the global pool.
    if let Some(Err(message)) = DECODE_POOL.get() {
        return Err(error(message.clone()));
    }
    let Some(width) = lazy_decode_threads() else {
        // No bounded decode pool configured; `with_decode_pool` would run the
        // operation inline on the global pool, so do exactly that.
        return Ok(operation());
    };
    let _guard = DeferredDecodeGuard::enter(width.max(1));
    Ok(operation())
}

/// Width the decode pool *would* have had on a thread that deferred installing
/// it, or `None` when no deferral is in effect.
pub(super) fn deferred_decode_width() -> Option<usize> {
    let width = DEFERRED_DECODE_WIDTH.with(Cell::get);
    (width > 0).then_some(width)
}

/// The pool width a fan-out should partition for.
///
/// Normally the installed pool's width. While a decode-pool install is deferred
/// this is the width that pool *would* have had, so both the executor choice
/// ([`flat_fan_out`]) and the grain ([`output_chunk_len`]) match the installed
/// case exactly rather than reflecting whichever ambient pool happens to be
/// current.
pub(super) fn effective_fan_out_width() -> usize {
    deferred_decode_width()
        .unwrap_or_else(rayon::current_num_threads)
        .max(1)
}

/// Build and install the deferred decode pool around the one fan-out that needs
/// it.
///
/// Falls back to the current pool when the decode pool is opted out or fails to
/// build: `parallel_output_rows_repeated` returns `()` and cannot surface an
/// error, and running the fan-out on the global pool is the same degradation
/// [`with_decode_pool_scope`] already documents for its `Err(_)` arm.
pub(super) fn install_deferred_decode_pool(fan_out: impl FnOnce() + Send) {
    match DECODE_POOL.get_or_init(|| build_decode_pool(configured_decode_threads())) {
        Ok(Some(pool)) => pool.install(|| {
            // Genuinely resident now, so a nested fan-out must read the
            // installed width rather than the deferred hint.
            let _guard = DeferredDecodeGuard::enter(0);
            fan_out();
        }),
        _ => fan_out(),
    }
}

pub(super) fn with_decode_pool<T: Send>(operation: impl FnOnce() -> T + Send) -> Result<T> {
    // If we are already resident inside a `with_decode_pool_scope` installation
    // on this worker thread, run inline: the enclosing `pool.install(...)` already
    // put us on a decode-pool worker, so a fresh `install` here would only add a
    // redundant external-thread-to-pool crossing (task publication + wakeup +
    // join) per projection -- exactly the per-op fork-join fragmentation the
    // whole-forward residency scope eliminates. Inline `operation()` still
    // fans out via rayon's work-stealing on the current (decode) pool.
    if IN_DECODE_POOL.with(Cell::get) {
        return Ok(operation());
    }
    match DECODE_POOL.get_or_init(|| build_decode_pool(configured_decode_threads())) {
        Ok(Some(pool)) => Ok(pool.install(operation)),
        Ok(None) => Ok(operation()),
        Err(message) => Err(error(message.clone())),
    }
}

/// The lazily built `numa-split` decode layout, or `None` when the mode is not
/// requested or the host cannot be split (fallback, logged once).
///
/// It is sized from [`configured_persistent_decode_threads`] (one worker per
/// allowed physical core), *not* the flat pool's eight-worker ceiling. `numa-split` is
/// the two-level, node-pinned mirror of the persistent SPMD pool (see
/// [`crate::decode_spmd`]) and its whole purpose is to reach *both* sockets'
/// memory bandwidth; the eight-worker flat ceiling would leave only ~four
/// row-sharded workers per node, far too few to saturate either memory
/// controller, so it could never realize the bandwidth win the layout exists
/// for. One worker per physical core, split across the nodes, lands each
/// per-node sub-pool at the measured bandwidth knee; [`reserve_split_headroom`]
/// is what then leaves room for the dispatcher, since a *fully*-subscribed split
/// oversubscribes the cores and collapses throughput.
/// `NXRT_CPU_DECODE_THREADS` still overrides the count (and `0` opts out).
///
/// Note the per-node reserve frees one *logical* CPU rather than a physical
/// core, so on an SMT host the on-node dispatcher gets a sibling rather than a
/// free core; tracked separately as issue 1791.
pub(super) fn numa_pools() -> Option<&'static crate::decode_numa::NumaDecodePools> {
    static NUMA_POOLS: OnceLock<Option<crate::decode_numa::NumaDecodePools>> = OnceLock::new();
    NUMA_POOLS
        .get_or_init(|| crate::decode_numa::build_from_env(configured_persistent_decode_threads()))
        .as_ref()
}

/// The active `numa-split` layout when the current thread is running a
/// `numa-split` decode forward; `None` otherwise (so prefill, non-decode work,
/// and the flat single-node modes keep their existing behaviour).
pub(super) fn numa_decode_active() -> Option<&'static crate::decode_numa::NumaDecodePools> {
    if IN_NUMA_SCOPE.with(Cell::get) {
        numa_pools()
    } else {
        None
    }
}

/// The active persistent SPMD layout when the current thread is running a
/// persistent-pool decode forward; `None` otherwise.
pub(crate) fn spmd_decode_active() -> Option<&'static crate::decode_spmd::SpmdDecodePools> {
    if IN_SPMD_SCOPE.with(Cell::get) {
        crate::decode_spmd::pools()
    } else {
        None
    }
}

/// Whether *some* bounded decode pool owns this thread's forward pass.
///
/// The routing predicate for kernels that are not themselves decode
/// projections but run inside a decode forward — attention, above all. When it
/// is true the decode workers are resident and (under the SPMD scope) spinning,
/// so a fan-out belongs on [`decode_parallel_output_row_blocks`] rather than on
/// any second executor that would compete with them for the same cores. When it
/// is false there is no decode pool to contend with and the task runtime is the
/// right home. Keys off the active scope, never off op or model identity.
pub(crate) fn decode_pool_active() -> bool {
    spmd_decode_active().is_some() || numa_decode_active().is_some()
}

/// Fan a projection's output rows out across the decode workers.
///
/// With `numa-split` active, the rows are sharded across the per-node sub-pools
/// (node-local weights, single cross-node join). Otherwise the flat single-node
/// pool chunks them as before. `compute(output_start, outputs)` fills the rows
/// `output_start .. output_start + outputs.len()`, so the math is identical
/// regardless of how the rows are partitioned (row-sharding a GEMV is exactly
/// associative -- no cross-row reduction -- so results are bit-identical).
///
/// Treats this call as the operator's only fan-out. A kernel that issues one
/// per activation row must call [`parallel_output_rows_repeated`] instead, so
/// the executor choice can see how many of them are coming.
pub(super) fn parallel_output_rows<F>(result: &mut [f32], k: usize, compute: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    parallel_output_rows_repeated(result, k, 1, compute);
}

/// `parallel_output_rows` for a kernel that issues `calls` of them
/// back-to-back, one per activation row.
///
/// `calls` is not bookkeeping -- it is half of the executor choice. See
/// [`flat_fan_out`].
pub(super) fn parallel_output_rows_repeated<F>(
    result: &mut [f32],
    k: usize,
    calls: usize,
    compute: F,
) where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if let Some(numa) = numa_decode_active() {
        numa.dispatch_output_rows(result, k, &compute);
        return;
    }
    if let Some(spmd) = spmd_decode_active() {
        #[cfg(test)]
        SPMD_TEST_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        spmd.dispatch_output_rows(result, k, &compute);
        return;
    }
    let chunk = output_chunk_len(result.len(), k);
    if chunk >= result.len() {
        compute(0, result);
        return;
    }
    // The flat fan-out. Historically a bare `par_chunks_mut` on whichever Rayon
    // pool happened to be installed, which is the parked-worker wake-up disease: a decode-shaped
    // projection is a few tens of microseconds of work, and a parked Rayon
    // worker takes 67-226 us to reach it. The task runtime dispatches to a
    // resident worker in ~5 us, hands the fan-out to ORT's pool when we are
    // inside a plugin compute call instead of fighting it for cores, and caps
    // its width at the physical cores rather than every SMT sibling.
    // While a decode-pool install is deferred (see `with_decode_pool_lazy`) the
    // width the pool *would* have had is what the installed case reported here,
    // so routing is bit-identical either way.
    let wide = effective_fan_out_width();
    let fan_out_macs = result.len().saturating_mul(k);
    let lanes = || crate::task_runtime::width().max(1);
    if flat_fan_out(fan_out_macs, calls, lanes, wide) == PrefillFanOut::Wide {
        let mut fan_out = || {
            result
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(chunk_index, outputs)| compute(chunk_index * chunk, outputs));
        };
        // This is the only work in a deferred kernel that actually needs a
        // Rayon pool, so this is where the decode pool gets built.
        if deferred_decode_width().is_some() {
            install_deferred_decode_pool(fan_out);
        } else {
            fan_out();
        }
        return;
    }
    // `chunk` is passed through unchanged as the *minimum* grain, so the
    // partition can only get coarser, never finer, than the one Rayon used.
    let total = result.len();
    let base = result.as_mut_ptr() as usize;
    let _backend = crate::task_runtime::for_each_range(total, chunk, |start, end| {
        // SAFETY: `for_each_range` covers `0..total` with disjoint half-open
        // ranges and blocks until every one has been run exactly once, so this
        // task is the only holder of `result[start..end]`. A raw pointer is
        // needed because the runtime partitions an index space, not a slice.
        let outputs =
            unsafe { std::slice::from_raw_parts_mut((base as *mut f32).add(start), end - start) };
        compute(start, outputs);
    });
    // Which executor served *this* call, for the thread that made it. The
    // pool's counters are process-global by design, so they cannot tell a test
    // its own dispatch from a concurrent one; `Backend` is returned precisely
    // so scheduling can be asserted without that ambiguity.
    #[cfg(test)]
    FLAT_FAN_OUT_TEST_BACKEND.with(|cell| cell.set(Some(_backend)));
}

/// Fan `num_rows` fixed-width output rows (each `row_len` elements of `result`)
/// out across the active decode workers, running `compute(row_index, row_slice)`
/// on each whole row.
///
/// This is the row-block analogue of `parallel_output_rows` for decode kernels
/// (e.g. `GroupQueryAttention`) whose parallel unit is a full contiguous row
/// rather than a GEMV scalar output. It exists so those kernels use the *same*
/// decode pool as the `MatMulNBits` projections instead of a second thread pool:
///
/// * When a persistent SPMD decode scope is active the forward runs on the
///   engine thread (not a Rayon worker), so a bare `par_chunks_mut` here would
///   fall to the *global* Rayon pool and contend with the SPMD pool's resident,
///   pinned, spinning workers. Routing through the SPMD pool removes that
///   contention (measured to dominate 7B CPU decode).
/// * The `numa-split` and flat decode scopes install the forward onto a bounded
///   Rayon pool, so `par_chunks_mut` already runs on that pool (no global-pool
///   contention); they keep the existing behaviour.
///
/// Each row is independent, so sharding it across workers reproduces the
/// single-threaded result bit-for-bit. Generality: the routing keys off which
/// decode scope is active, never off op or model identity (RULES.md §2).
pub fn decode_parallel_output_row_blocks<F>(
    result: &mut [f32],
    row_len: usize,
    num_rows: usize,
    compute: F,
) where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if let Some(spmd) = spmd_decode_active() {
        spmd.dispatch_output_row_blocks(result, row_len, num_rows, &compute);
        return;
    }
    // numa-split and flat decode scopes run the forward on a bounded Rayon pool,
    // so this `par_chunks_mut` uses that pool rather than the global one.
    //
    // `for_each_init` rather than `for_each` so the trace span is opened once
    // per Rayon job — that is, once per worker per contiguous slice of rows —
    // instead of once per row. A row is far too small to carry a span.
    result.par_chunks_mut(row_len).enumerate().for_each_init(
        || crate::trace::worker_span("MatMulNBits.decode_rows"),
        |_span, (row_index, row)| compute(row_index, row),
    );
}

/// Fan `num_tasks` independent decode subtasks out across the active decode
/// workers, running `compute(task_index)` on each.
///
/// Tasks are handed out in contiguous index ranges, mirroring
/// [`decode_parallel_output_row_blocks`] but *without* partitioning a shared
/// result buffer — each `compute` writes into its own disjoint scratch region,
/// an invariant the caller owns. This is the scheduling primitive
/// `GroupQueryAttention` flash-decoding uses to spread its
/// `attention_rows × split_count` KV-chunk partials across otherwise-idle cores
/// (when `attention_rows` alone cannot fill the pool). Routing keys off which
/// decode scope is active, never off op or model identity, exactly like
/// [`decode_parallel_output_row_blocks`].
pub fn decode_parallel_index_tasks<F>(num_tasks: usize, compute: F)
where
    F: Fn(usize) + Sync + Send,
{
    if let Some(spmd) = spmd_decode_active() {
        spmd.dispatch_index_tasks(num_tasks, &compute);
        return;
    }
    // numa-split and flat decode scopes run the forward on a bounded Rayon pool,
    // so this parallel iterator uses that pool rather than the global one.
    (0..num_tasks).into_par_iter().for_each(compute);
}

/// Effective number of decode workers on the active decode scope.
///
/// Used to decide whether attention has idle cores to exploit for flash-decoding
/// KV splitting: when the worker count exceeds `attention_rows` (16 query heads
/// in decode), the surplus cores would otherwise sit idle during the attention
/// reduction. Returns the persistent SPMD or `numa-split` worker count when one
/// of those scopes is active, otherwise the current Rayon pool width (the flat
/// decode pool the forward is installed on).
pub fn active_decode_worker_count() -> usize {
    if let Some(numa) = numa_decode_active() {
        return numa.total_workers();
    }
    if let Some(spmd) = spmd_decode_active() {
        return spmd.total_workers();
    }
    rayon::current_num_threads()
}

/// First-touch each row-major weight component on the NUMA node that will read
/// it under `numa-split` or the persistent SPMD pool, so each node's workers
/// stream node-local memory. A no-op (returns the input) when neither node-aware
/// decode mode is active.
pub(super) fn numa_place_int4(weight: PackedInt4Weight, n: usize) -> PackedInt4Weight {
    if let Some(numa) = numa_decode_active() {
        return PackedInt4Weight {
            values: numa.place_rows(&weight.values, n),
            scales: numa.place_rows(&weight.scales, n),
        };
    }
    if let Some(spmd) = spmd_decode_active() {
        return PackedInt4Weight {
            values: spmd.place_rows(&weight.values, n),
            scales: spmd.place_rows(&weight.scales, n),
        };
    }
    weight
}

pub(super) fn numa_place_kai_sdot(weight: PackedKaiSdotWeight, n: usize) -> PackedKaiSdotWeight {
    let tiles = n.div_ceil(KAI_SDOT_OUTPUTS);
    if let Some(numa) = numa_decode_active() {
        return PackedKaiSdotWeight {
            bits: weight.bits,
            values: numa.place_rows(&weight.values, tiles),
            scales: numa.place_rows(&weight.scales, tiles),
            rhs_sums: numa.place_rows(&weight.rhs_sums, tiles),
            zero_point_offsets: numa.place_rows(&weight.zero_point_offsets, tiles),
        };
    }
    if let Some(spmd) = spmd_decode_active() {
        return PackedKaiSdotWeight {
            bits: weight.bits,
            values: spmd.place_rows(&weight.values, tiles),
            scales: spmd.place_rows(&weight.scales, tiles),
            rhs_sums: spmd.place_rows(&weight.rhs_sums, tiles),
            zero_point_offsets: spmd.place_rows(&weight.zero_point_offsets, tiles),
        };
    }
    weight
}

/// Node-local first-touch for a standard packed NBits weight.
pub(super) fn numa_place_nbits(weight: PackedNBitsWeight, n: usize) -> PackedNBitsWeight {
    let place =
        |values: Vec<u8>, scales: Vec<f32>, zero_points: Option<Vec<u8>>| PackedNBitsWeight {
            values,
            scales,
            zero_points,
        };
    if let Some(numa) = numa_decode_active() {
        return place(
            numa.place_rows(&weight.values, n),
            numa.place_rows(&weight.scales, n),
            weight
                .zero_points
                .as_ref()
                .map(|points| numa.place_rows(points, n)),
        );
    }
    if let Some(spmd) = spmd_decode_active() {
        return place(
            spmd.place_rows(&weight.values, n),
            spmd.place_rows(&weight.scales, n),
            weight
                .zero_points
                .as_ref()
                .map(|points| spmd.place_rows(points, n)),
        );
    }
    weight
}

/// Node-local first-touch for the prepacked int8 weight (see [`numa_place_int4`]).
pub(super) fn numa_place_int8(weight: Int8Weight, n: usize) -> Int8Weight {
    if let Some(numa) = numa_decode_active() {
        return Int8Weight {
            values: numa.place_rows(&weight.values, n),
            scales: numa.place_rows(&weight.scales, n),
            block_sums: numa.place_rows(&weight.block_sums, n),
        };
    }
    if let Some(spmd) = spmd_decode_active() {
        return Int8Weight {
            values: spmd.place_rows(&weight.values, n),
            scales: spmd.place_rows(&weight.scales, n),
            block_sums: spmd.place_rows(&weight.block_sums, n),
        };
    }
    weight
}

/// Node-local first-touch for the prepacked 8-bit `u8` weight (see
/// [`numa_place_int4`]).
pub(super) fn numa_place_u8(weight: PackedU8Weight, n: usize) -> PackedU8Weight {
    if let Some(numa) = numa_decode_active() {
        return PackedU8Weight {
            values: numa.place_rows(&weight.values, n),
            scales: numa.place_rows(&weight.scales, n),
            scaled_zero_points: numa.place_rows(&weight.scaled_zero_points, n),
        };
    }
    if let Some(spmd) = spmd_decode_active() {
        return PackedU8Weight {
            values: spmd.place_rows(&weight.values, n),
            scales: spmd.place_rows(&weight.scales, n),
            scaled_zero_points: spmd.place_rows(&weight.scaled_zero_points, n),
        };
    }
    weight
}

/// Node-local first-touch for the dequantized `[N, K]` weight (see
/// [`numa_place_int4`]).
pub(super) enum DenseWeightPlacement {
    Local,
    Numa(&'static crate::decode_numa::NumaDecodePools),
    Spmd(&'static crate::decode_spmd::SpmdDecodePools),
}

impl DenseWeightPlacement {
    pub(super) fn active() -> Self {
        if let Some(numa) = numa_decode_active() {
            Self::Numa(numa)
        } else if let Some(spmd) = spmd_decode_active() {
            Self::Spmd(spmd)
        } else {
            Self::Local
        }
    }
    pub(super) fn build_peak(&self, bytes: usize) -> Result<usize> {
        bytes
            .checked_mul(if matches!(self, Self::Local) { 1 } else { 2 })
            .ok_or_else(|| error("MatMulNBits f32 placement peak overflows; reduce K/N"))
    }
    pub(super) fn place(&self, weight: Vec<f32>, n: usize) -> Vec<f32> {
        match self {
            Self::Local => weight,
            Self::Numa(pool) => pool.place_rows(&weight, n),
            Self::Spmd(pool) => pool.place_rows(&weight, n),
        }
    }
}

/// RAII guard that marks the current thread as running a `numa-split` decode
/// forward and restores the previous state on drop (including on panic).
pub(super) struct NumaScopeGuard {
    pub(super) previous: bool,
}

impl NumaScopeGuard {
    pub(super) fn enter() -> Self {
        let previous = IN_NUMA_SCOPE.with(|flag| flag.replace(true));
        Self { previous }
    }
}

impl Drop for NumaScopeGuard {
    fn drop(&mut self) {
        let previous = self.previous;
        IN_NUMA_SCOPE.with(|flag| flag.set(previous));
    }
}

/// RAII guard that marks the current thread as running a persistent SPMD-pool
/// decode forward and restores the previous state on drop (including on panic).
pub(super) struct SpmdScopeGuard {
    pub(super) previous: bool,
}

impl SpmdScopeGuard {
    pub(super) fn enter() -> Self {
        let previous = IN_SPMD_SCOPE.with(|flag| flag.replace(true));
        Self { previous }
    }
}

impl Drop for SpmdScopeGuard {
    fn drop(&mut self) {
        let previous = self.previous;
        IN_SPMD_SCOPE.with(|flag| flag.set(previous));
    }
}

/// RAII guard that marks the current thread as resident inside the decode pool
/// and restores the previous state on drop -- including during panic unwinding,
/// so a panicking forward pass cannot leak a stale `true` onto a pooled worker.
/// RAII guard that records the width of a *deferred* decode-pool installation
/// on the current thread and restores the previous value on drop, including
/// during panic unwinding so a panicking kernel cannot leak a stale width.
pub(super) struct DeferredDecodeGuard {
    pub(super) previous: usize,
}

impl DeferredDecodeGuard {
    pub(super) fn enter(width: usize) -> Self {
        let previous = DEFERRED_DECODE_WIDTH.with(|width_cell| width_cell.replace(width));
        Self { previous }
    }
}

impl Drop for DeferredDecodeGuard {
    fn drop(&mut self) {
        let previous = self.previous;
        DEFERRED_DECODE_WIDTH.with(|width_cell| width_cell.set(previous));
    }
}

pub(super) struct DecodeResidencyGuard {
    pub(super) previous: bool,
}

impl DecodeResidencyGuard {
    pub(super) fn enter() -> Self {
        let previous = IN_DECODE_POOL.with(|flag| flag.replace(true));
        Self { previous }
    }
}

impl Drop for DecodeResidencyGuard {
    fn drop(&mut self) {
        let previous = self.previous;
        IN_DECODE_POOL.with(|flag| flag.set(previous));
    }
}

/// Run `f` with the whole call tree resident inside the bounded M=1 decode pool.
///
/// Wrapping an entire single-token CPU decode forward in one installation lets
/// the many inner `MatMulNBits` projections execute inline on already-woken
/// decode-pool workers (see `with_decode_pool`), eliminating the per-op
/// external-thread-to-pool crossing that fragments end-to-end decode throughput.
///
/// `model_uses_spmd_pool` says whether this model's decode actually dispatches
/// work *through* the shared decode pool -- i.e. it contains quantized
/// `MatMulNBits` (or quantized MoE) projections whose row-sharding runs on the
/// persistent SPMD / numa-split workers. When it is `false` the decode is a
/// **dense-f32** graph whose dominant `MatMul`s are serviced by the
/// multi-threaded MLAS GEMM on the pool's Rayon workers; the persistent SPMD
/// pool's pinned, *spinning* workers then provide no benefit and actively steal
/// cores from (and contend with) that GEMM. Such models therefore skip the
/// spinning SPMD/numa pools (unless the pool was explicitly forced on) and use
/// the bounded, non-spinning `DENSE_DECODE_POOL` instead. This keys off a
/// structural graph property (quantized vs dense), never off a specific model,
/// so it generalizes across every f32 and quantized model (RULES §2).
///
/// Behaviour by pool state:
/// * `Ok(Some(pool))` -- install `f` on the decode pool; the residency flag is
///   set *inside* the installed closure (on the worker thread that actually runs
///   `f`, not the caller) and cleared by the RAII guard on exit or panic.
/// * `Ok(None)` -- decode pool opted out (`NXRT_CPU_DECODE_THREADS=0`); run
///   `f` inline on the global rayon pool with the flag left `false`, so inner
///   `with_decode_pool` calls keep their existing global-pool behaviour.
/// * `Err(_)` -- pool construction failed; run `f` inline with the flag `false`.
///   The inner `with_decode_pool` calls surface the same error and the forward
///   fails identically to the un-scoped path.
///
/// Callers should enter this scope only for the M=1 CPU decode case; prefill
/// (M>1) and non-CPU paths must keep using the global pool.
pub fn with_decode_pool_scope<R: Send>(
    model_uses_spmd_pool: bool,
    f: impl FnOnce() -> R + Send,
) -> R {
    // The persistent SPMD pool benefits quantized models whose decode kernels
    // dispatch output shards through it, including the MLAS QNBit shard route.
    // Keep the existing default/forced SPMD policy for all other callers.

    let spmd_pool_eligible = model_uses_spmd_pool
        || crate::decode_spmd::is_forced()
        || crate::decode_spmd::pools().is_some(); // default or adaptive

    if !spmd_pool_eligible {
        return with_dense_decode_pool_scope(f);
    }
    static NUMA_SPLIT_ENV_REQUESTED: OnceLock<bool> = OnceLock::new();
    let both_requested = crate::decode_spmd::is_forced()
        && *NUMA_SPLIT_ENV_REQUESTED.get_or_init(|| {
            std::env::var(crate::decode_affinity::DECODE_AFFINITY_ENV)
                .is_ok_and(|value| value.trim() == "numa-split")
        });
    // `numa-split`: run the forward on the dispatcher pool and let each M=1
    // projection fan its output rows out across the per-node sub-pools. The
    // decode-residency flag is set too, so the inner `with_decode_pool` calls
    // run inline on the dispatcher worker (they must not re-install the flat
    // single-node pool); the numa-scope flag makes `parallel_output_rows`
    // choose the two-level per-node dispatch.
    if let Some(numa) = numa_pools() {
        if both_requested {
            report_decode_strategy_precedence(
                "NXRT_CPU_DECODE_AFFINITY=numa-split and the persistent \
                 SPMD decode pool (NXRT_CPU_DECODE_PERSISTENT_POOL) are mutually \
                 exclusive; numa-split is active because it has precedence and its two-level \
                 NUMA layout was built successfully. Set \
                 NXRT_CPU_DECODE_PERSISTENT_POOL=0 to silence this if intentional",
            );
        }
        return numa.install_scope(move || {
            let _numa_guard = NumaScopeGuard::enter();
            let _decode_guard = DecodeResidencyGuard::enter();
            f()
        });
    }
    // Persistent SPMD pool: run the forward inline on this (dispatcher) thread
    // and let each M=1 projection broadcast its output-row shards to the hot
    // persistent workers under one lightweight barrier. The decode-residency
    // flag makes inner `with_decode_pool` calls run inline (they must not
    // re-install the flat pool); the SPMD-scope flag routes `parallel_output_rows`
    // through the persistent pool.
    //
    // The pool is built for both `On` (default/`=1`) and `Adaptive` (`=auto`).
    // `On` always dispatches to it. `Adaptive` lets the calibrator time the same
    // token-exact step both ways and commit the faster path (defaulting to flat,
    // the safe choice under load) -- see `crate::decode_spmd::Calibrator`.
    if crate::decode_spmd::pools().is_some() {
        if both_requested {
            report_decode_strategy_precedence(
                "NXRT_CPU_DECODE_AFFINITY=numa-split and the persistent \
                 SPMD decode pool (NXRT_CPU_DECODE_PERSISTENT_POOL) are mutually \
                 exclusive; persistent SPMD is active because the higher-precedence \
                 numa-split layout was unavailable",
            );
        }
        if crate::decode_spmd::is_forced() {
            return with_spmd_decode_scope(f);
        }
        // `Adaptive` (`=auto`): measure the live decode step on the chosen path
        // and feed the timing back so the pool is adopted only when genuinely faster.
        return with_auto_calibrated_decode_scope(f);
    }
    if both_requested {
        report_decode_strategy_precedence(
            "NXRT_CPU_DECODE_AFFINITY=numa-split and the persistent SPMD \
             decode pool (NXRT_CPU_DECODE_PERSISTENT_POOL) are mutually exclusive; \
             neither strategy is active because no bounded decode worker count or usable \
             numa-split layout is available",
        );
    }
    with_flat_decode_pool_scope(f)
}

/// Run the forward inline under the persistent SPMD decode scope: the SPMD-scope
/// flag routes each projection's row-sharding through the persistent pool, and
/// the decode-residency flag makes inner `with_decode_pool` calls run inline.
pub(super) fn with_spmd_decode_scope<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let _dispatcher_pin = crate::decode_spmd::pools().map(|pool| pool.enter_dispatcher_scope());
    let _spmd_guard = SpmdScopeGuard::enter();
    let _decode_guard = DecodeResidencyGuard::enter();
    f()
}

/// Install the forward on the flat, bounded [`DECODE_POOL`] (the legacy decode
/// path, used by `=0` or when the SPMD pool cannot be built). When the pool opts
/// out (`NXRT_CPU_DECODE_THREADS=0`) or fails to build, `f` runs on the
/// global Rayon pool, preserving correctness.
pub(super) fn with_flat_decode_pool_scope<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match DECODE_POOL.get_or_init(|| build_decode_pool(configured_decode_threads())) {
        Ok(Some(pool)) => pool.install(move || {
            let _guard = DecodeResidencyGuard::enter();
            f()
        }),
        _ => f(),
    }
}

/// Adaptive-mode calibrate-and-pick (`=auto`): ask the calibrator which path this
/// decode step should take, time the *real* step on it, and feed the wall time
/// back. Both paths are token-exact, so the choice never changes the emitted
/// tokens -- only how fast the step runs. The calibrator keeps the flat path
/// committed by default and adopts the pool only when it measures faster, so a
/// loaded host stays on the flat path (no regression); see
/// `crate::decode_spmd::Calibrator`.
pub(super) fn with_auto_calibrated_decode_scope<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    use crate::decode_spmd::AutoPath;
    let path = crate::decode_spmd::auto_choose_path();
    let start = std::time::Instant::now();
    let result = match path {
        AutoPath::Pool => with_spmd_decode_scope(f),
        AutoPath::Flat => with_flat_decode_pool_scope(f),
    };
    crate::decode_spmd::auto_record_sample(path, start.elapsed());
    result
}

/// Install `f` on the bounded, non-spinning `DENSE_DECODE_POOL` used by the
/// dense-f32 decode path. The multi-threaded MLAS GEMM behind each dense
/// `MatMul` tiles its work across this pool's Rayon workers; the decode-residency
/// flag makes any inner `with_decode_pool` calls run inline. When the pool
/// opts out (`NXRT_CPU_DECODE_THREADS=0`) or fails to build, `f` runs on
/// the global Rayon pool, preserving correctness.
pub(super) fn with_dense_decode_pool_scope<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match DENSE_DECODE_POOL.get_or_init(|| build_decode_pool(configured_dense_decode_threads())) {
        Ok(Some(pool)) => pool.install(move || {
            let _guard = DecodeResidencyGuard::enter();
            f()
        }),
        _ => f(),
    }
}

pub(super) fn report_decode_strategy_precedence(message: &str) {
    static REPORTED: OnceLock<()> = OnceLock::new();
    if REPORTED.set(()).is_ok() {
        eprintln!("nxrt: decode strategy selection: {message}");
    }
}
