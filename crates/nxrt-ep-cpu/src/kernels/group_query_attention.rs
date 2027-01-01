//! CPU grouped attention selected from standard cache and attention operations.
//!
//! Implements unpacked Q/K/V and packed QKV inputs, BNSH KV caches, causal and
//! local-window masking, rotary embedding, score softcap, and the learned
//! per-head attention sink (`head_sink`). Packed KV, quantized caches,
//! attention bias, smooth softmax, and QK capture are rejected.
//!
//! ## Performance design (M=1 decode, long context)
//!
//! The decode hot path is a GEMV over the KV cache, executed per
//! `(batch, query_head, query_seq)` row.  Three targeted optimizations reduce
//! GQA latency at long context relative to the scalar reference:
//!
//! 1. **Attended-window scoring only**: scores are computed and stored only for
//!    the `[local_start, causal_limit]` range; unattended positions are never
//!    written to a full-length scratch buffer.
//! 2. **Shared decode SDPA core**: Q·K scoring, softcap, softmax, and P·V
//!    accumulation delegate to [`super::sdpa::sdpa_decode_row`], including its
//!    AVX2+FMA dot/AXPY implementation.
//!
//! ### Precision contract (RULES.md §4 / cross-EP parity)
//! Softmax uses the **exact** `(score - max) as f64).exp() as f32` path, unchanged
//! from the original.  The dot-product and AXPY SIMD paths may reorder f32
//! additions (parallel accumulator reduction).  Under the standard
//! floating-point model, a length-`n` dot product has forward error proportional
//! to `γ_n × Σ|a_i b_i|`, where `γ_n = n u / (1 - n u)` and the unit roundoff
//! for round-to-nearest f32 is `u = 0.5 × f32::EPSILON`.  This is a numerical
//! parity contract, not a universal greedy-token identity guarantee; model-level
//! greedy parity is established empirically by profiling.

use super::sdpa::{
    DecodePartial, SoftmaxExp, combine_decode_partials, sdpa_decode_group, sdpa_decode_partial,
    sdpa_decode_row,
};
use super::{check_arity, to_dense_i64};
use crate::dtype::{to_dense_f32_widen, widen_bf16_slice_quieting_into, write_dense_f32_narrow};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::Node;

// Below this many row × key × head-dimension elements, Rayon synchronization
// costs more than the attention work on the decode pool.
const MIN_PARALLEL_ATTENTION_WORK: usize = 160 * 1024;

// Minimum bytes of present KV cache **per participating worker** before the
// past->present widen is fanned out across the decode pool. Expressed per worker
// rather than in total so the gate follows the machine: a wider pool needs a
// proportionally larger cache before the copy outweighs the dispatch. Paired
// A/B on a 16-thread host puts the crossover just under a 512 KiB share -- at
// 256 KiB per worker the fan-out loses, at 1 MiB it wins by 1.3x-1.4x.
const MIN_PARALLEL_PRESENT_BYTES_PER_WORKER: usize = 512 * 1024;

/// Counts fills that took the pooled arm, so a test can prove the fan-out ran
/// rather than silently falling back to the serial loop.
#[cfg(test)]
static PRESENT_POOLED_FILLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Test-only override of [`MIN_PARALLEL_PRESENT_BYTES_PER_WORKER`], so the
/// fan-out can be exercised at a cache size that is cheap to build and to
/// compare exhaustively. `usize::MAX` means "use the production constant".
#[cfg(test)]
static PRESENT_PARALLEL_BYTES_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

#[cfg(test)]
fn min_parallel_present_bytes_per_worker() -> usize {
    let override_value = PRESENT_PARALLEL_BYTES_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if override_value == usize::MAX {
        MIN_PARALLEL_PRESENT_BYTES_PER_WORKER
    } else {
        override_value
    }
}

#[cfg(not(test))]
#[inline]
fn min_parallel_present_bytes_per_worker() -> usize {
    MIN_PARALLEL_PRESENT_BYTES_PER_WORKER
}

// Flash-decoding (split-KV) engages only when a single head's attended KV window
// is at least this long: below it the per-head path already parallelizes well
// enough that the split's extra fork-join, per-call scratch allocation, and
// combine cost is not worth paying (measured: a slight regression at a ~1024
// window on a single memory-bandwidth-bound socket, a clear win from ~2048 up).
const SPLIT_MIN_KV: usize = 1536;

// Minimum KV rows per split chunk. Splitting finer than this lets fork-join
// overhead (~50µs per decode dispatch) dominate the per-chunk streaming work, so
// the split count is capped so every chunk still streams at least this many KV
// rows.
const SPLIT_MIN_CHUNK: usize = 512;

/// Count of decode attention forwards that engaged the flash-decoding split
/// path. Cheap observability for A/B runs; read via [`attention_split_count`].
static ATTENTION_SPLIT_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Number of decode forwards that took the flash-decoding split path so far.
pub fn attention_split_count() -> usize {
    ATTENTION_SPLIT_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Test-only tri-state override of [`group_fusion_enabled`]: `-1` defers to the
/// environment, `0` forces off, `1` forces on.
static GROUP_FUSION_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Whether the M=1 KV-group-fused decode path is enabled. **Opt-in**: set
/// `NXRT_GQA_GROUP_FUSED=1` (or `true`/`on`) to enable it.
///
/// The fused schedule is bit-identical and, where both gates open, is a
/// 1.25x – 2.76x win on the attention operator, 1.31x end to end at a fixed
/// decode width, and a 6% – 22% wall-clock win in a model-level A/B against a
/// real ORT CPU session (see [`group_fused_min_kv_bytes`] for the matrix).
///
/// It is nonetheless still off by default. [`group_fused_min_kv_bytes`] now
/// reads the host's last-level cache and can only *tighten* the calibrated
/// 8 MiB threshold, which closes the large-L3 hole the fixed constant had. What
/// remains unproven is the other direction: the sweep that forced the traffic
/// gate fully open could not separate the 1 – 4 MiB per-head range from a +-9%
/// contention noise floor, so the true crossover on an unfamiliar host is still
/// unknown, and no model-level measurement exists for the batch >= 2 regime the
/// pool gate also admits.
///
/// Flip the default once a wall-clock A/B on a quiet host resolves the
/// crossover to better than the noise floor at a reachable geometry.
fn group_fusion_enabled() -> bool {
    match GROUP_FUSION_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => group_fusion_env_default(),
    }
}

/// Environment default for [`group_fusion_enabled`], latched on first read.
fn group_fusion_env_default() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("NXRT_GQA_GROUP_FUSED") {
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on"
        ),
        Err(_) => false,
    })
}

/// Count of decode attention forwards that engaged the KV-group-fused path.
/// Cheap reachability evidence for A/B runs; read via [`group_fused_count`].
static GROUP_FUSED_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Number of decode forwards that took the KV-group-fused path so far.
pub fn group_fused_count() -> usize {
    GROUP_FUSED_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Count of forwards that assembled the present KV cache straight inside the
/// graph's `present_key`/`present_value` outputs.
static PRESENT_DIRECT_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Count of forwards that fell back to owned present scratch plus a copy out.
static PRESENT_SCRATCH_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Count of forwards that appended into an aliased *half-precision*
/// (`f16`/`bf16`) present==past cache instead of re-materialising the whole
/// history. Reachability evidence for the append A/B, in the same spirit as
/// [`present_direct_count`].
static PRESENT_INPLACE_HALF_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Count of forwards that appended into an aliased **f32** present==past cache
/// instead of re-materialising the whole history. The f32 counterpart of
/// [`PRESENT_INPLACE_HALF_CALLS`], and the only externally observable signal
/// that the aliasing gate actually fired — which is what makes it possible to
/// test that a cache that was *reallocated* mid-decode is still aliased.
static PRESENT_INPLACE_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Number of forwards that took the f32 in-place append path.
pub fn present_inplace_count() -> usize {
    PRESENT_INPLACE_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Number of forwards that took the half-precision in-place append path.
pub fn present_inplace_half_count() -> usize {
    PRESENT_INPLACE_HALF_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Number of forwards that built the present cache directly in the graph
/// outputs (no owned scratch, no trailing copy). Reachability evidence for A/B
/// runs, in the same spirit as [`group_fused_count`].
pub fn present_direct_count() -> usize {
    PRESENT_DIRECT_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Number of forwards that fell back to owned present scratch.
pub fn present_scratch_count() -> usize {
    PRESENT_SCRATCH_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Test-only tri-state override of the direct-present gate: `-1` defers to the
/// structural detection, `0` forces the owned-scratch fall-back.
#[cfg(test)]
static PRESENT_DIRECT_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Serialises tests that force the present path, so the override cannot leak
/// into a test running concurrently in the same process.
#[cfg(test)]
static PRESENT_DIRECT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Held for the whole body of any test that overrides a present-path knob or
/// asserts on the direct/scratch/pooled counters. The knobs are process-wide
/// statics, so a test that only locked while *forcing* an override would still
/// race with a concurrent test's unforced arm - which is exactly the arm those
/// tests assert took the default path.
#[cfg(test)]
struct PresentTestGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

#[cfg(test)]
fn present_test_guard() -> PresentTestGuard {
    PresentTestGuard(
        PRESENT_DIRECT_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
    )
}

/// Forces the owned-scratch present path for the lifetime of the guard, so a
/// test can A/B it against the direct-write path on identical inputs.
#[cfg(test)]
struct PresentScratchOverride;

#[cfg(test)]
impl PresentScratchOverride {
    fn forced(_serialised: &PresentTestGuard) -> Self {
        PRESENT_DIRECT_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

#[cfg(test)]
impl Drop for PresentScratchOverride {
    fn drop(&mut self) {
        PRESENT_DIRECT_OVERRIDE.store(-1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Number of present fills that used the pooled arm (tests only).
#[cfg(test)]
fn pooled_fill_count() -> u64 {
    PRESENT_POOLED_FILLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Lowers the fan-out gate for the lifetime of the guard so a test can drive
/// the pooled fill at a cache size small enough to compare exhaustively.
#[cfg(test)]
struct PresentParallelOverride;

#[cfg(test)]
impl PresentParallelOverride {
    fn bytes_per_worker(_serialised: &PresentTestGuard, bytes: usize) -> Self {
        PRESENT_PARALLEL_BYTES_OVERRIDE.store(bytes, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

#[cfg(test)]
impl Drop for PresentParallelOverride {
    fn drop(&mut self) {
        PRESENT_PARALLEL_BYTES_OVERRIDE.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Serialises tests that force [`group_fusion_enabled`] on, so the override
/// cannot leak into a test running concurrently in the same process.
#[cfg(test)]
static GROUP_FUSION_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Forces [`group_fusion_enabled`] on for the lifetime of the guard. Tests need
/// this because the path is opt-in and the environment default latches in a
/// `OnceLock`, so it cannot be toggled twice in one process.
#[cfg(test)]
struct GroupFusionOverride {
    _guard: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl GroupFusionOverride {
    fn forced_on() -> Self {
        let guard = GROUP_FUSION_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        GROUP_FUSION_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        // Pin the traffic threshold too: the bit-identity tests pick a geometry
        // that must reach the fused path, and the production threshold now
        // depends on the runner's cache size.
        GROUP_FUSED_MIN_KV_BYTES_PIN.store(8 << 20, std::sync::atomic::Ordering::Relaxed);
        Self { _guard: guard }
    }
}

#[cfg(test)]
impl Drop for GroupFusionOverride {
    fn drop(&mut self) {
        GROUP_FUSION_OVERRIDE.store(-1, std::sync::atomic::Ordering::Relaxed);
        GROUP_FUSED_MIN_KV_BYTES_PIN.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Test-only pin for the per-head traffic threshold (`0` = unset). Without it
/// every gate assertion would depend on the runner's last-level cache, so a
/// CI host with a small L3 would silently take a different branch than the
/// developer machine the test was written on.
#[cfg(test)]
static GROUP_FUSED_MIN_KV_BYTES_PIN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Pins the per-head traffic threshold for the lifetime of the guard.
#[cfg(test)]
struct FusedTrafficThresholdPin {
    _guard: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl FusedTrafficThresholdPin {
    fn bytes_per_head(bytes: usize) -> Self {
        let guard = GROUP_FUSION_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        GROUP_FUSED_MIN_KV_BYTES_PIN.store(bytes, std::sync::atomic::Ordering::Relaxed);
        Self { _guard: guard }
    }
}

#[cfg(test)]
impl Drop for FusedTrafficThresholdPin {
    fn drop(&mut self) {
        GROUP_FUSED_MIN_KV_BYTES_PIN.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether collapsing the decode schedule to one task per `(batch, kv_head)`
/// still keeps every decode worker busy.
///
/// KV-group fusion trades parallel tasks for KV-cache traffic: it turns
/// `batch * num_heads` independent attention rows into `batch * kv_num_heads`
/// group tasks. Paired A/B on an 8-worker decode pool shows the trade is only
/// worth taking while the pool stays saturated — starving it costs far more
/// than the traffic saving is worth:
///
/// | geometry (heads/kv_heads/head_size) | fused tasks | fused vs per-head |
/// |---|---|---|
/// | 14/2/64   | 2 | 0.32x – 0.39x (2.6x slower) |
/// | 28/4/128  | 4 | 0.59x – 0.75x (1.7x slower) |
/// | 32/8/128  | 8 | 0.89x – 2.05x (length dependent) |
///
/// Repeating the sweep on a 16-worker pool (the width this host actually
/// resolves for decode) reproduces the same shape: half-covered pools
/// (8 fused tasks against 16 workers) lose 0.64x – 0.87x on short caches, while
/// fully-covered pools (16 fused tasks) win 1.24x – 2.76x. Half coverage does
/// recover on very long caches, but the sign is not stable across pool widths —
/// it lost at every length measured on the 8-worker pool — so the gate stays at
/// full coverage: "the fused task count still covers the workers".
/// A single-worker scope (`worker_count <= 1`) has no parallelism to lose, so
/// the traffic saving is taken unconditionally there.
fn group_fusion_saturates_pool(fused_tasks: usize, worker_count: usize) -> bool {
    fused_tasks >= worker_count
}

/// Last-level cache assumed when the host's cache topology cannot be read.
///
/// Guessing *small* here is the safe direction: the topology term can only make
/// the gate stricter (see [`group_fused_min_kv_bytes`]), so an unreadable cache
/// falls back to exactly the calibrated constant and nothing changes.
const DEFAULT_LAST_LEVEL_CACHE_BYTES: usize = 0;

/// Per-head threshold measured directly on the calibration host, and the floor
/// the topology term may never go below.
///
/// The topology term can raise this but never lower it, so no host can end up
/// admitting a working set that the calibration host measured as a loss.
const GROUP_FUSED_CALIBRATED_MIN_KV_BYTES: usize = 8 << 20;

/// Bytes of the largest cache level shared by this thread's CPU, read once from
/// `/sys/devices/system/cpu/cpu0/cache/index*`.
fn last_level_cache_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| probe_last_level_cache_bytes().unwrap_or(DEFAULT_LAST_LEVEL_CACHE_BYTES))
}

/// Largest `size` among the cache levels sysfs reports for cpu0. Returns `None`
/// on any platform or container where the directory is absent or unparseable.
fn probe_last_level_cache_bytes() -> Option<usize> {
    let mut best = None;
    for entry in std::fs::read_dir("/sys/devices/system/cpu/cpu0/cache").ok()? {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path().join("size");
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        if let Some(bytes) = parse_cache_size(raw.trim()) {
            best = Some(best.map_or(bytes, |current: usize| current.max(bytes)));
        }
    }
    best
}

/// sysfs writes cache sizes as a decimal with a `K`/`M`/`G` suffix, e.g. `32768K`.
fn parse_cache_size(raw: &str) -> Option<usize> {
    let (digits, scale) = match raw.as_bytes().last()? {
        b'K' | b'k' => (&raw[..raw.len() - 1], 1 << 10),
        b'M' | b'm' => (&raw[..raw.len() - 1], 1 << 20),
        b'G' | b'g' => (&raw[..raw.len() - 1], 1 << 30),
        b'0'..=b'9' => (raw, 1),
        _ => return None,
    };
    digits.parse::<usize>().ok()?.checked_mul(scale)
}

/// Attended KV bytes per KV head (K and V, at the f32 width SDPA reads) below
/// which KV-group fusion is not worth taking.
///
/// ```text
/// max(GROUP_FUSED_CALIBRATED_MIN_KV_BYTES, last_level_cache_bytes / fused_tasks)
/// ```
///
/// Re-reading a KV head `group` times is only expensive once those re-reads
/// miss the last-level cache. While the *aggregate* concurrently attended KV
/// (`bytes_per_head * fused_tasks`) still fits LLC, the repeat traffic is served
/// at cache bandwidth, the fusion's saving is worth little, and its extra
/// score-buffer traffic makes it a net loss. That is the topology term.
///
/// `fused_tasks` is `batch * kv_num_heads`, an *upper* bound on the KV heads
/// whose working sets are live at once: the pool only runs `worker_count` of
/// them concurrently, and `group_fusion_saturates_pool` guarantees
/// `fused_tasks >= worker_count`. Dividing by the larger number yields a
/// smaller - looser - topology term than the aggregate model strictly implies.
/// That is deliberate: the floor is what makes this safe, not the model, and
/// the measurements at `worker_count = 1` (0.85x - 0.94x at 8-32 MiB per head)
/// are a win that the tighter `min(fused_tasks, worker_count)` divisor would
/// have declined.
///
/// It is a `max`, not a replacement, and that asymmetry is deliberate. The
/// 8 MiB figure is measured; the topology term is a *model*. Taking the larger
/// of the two means the topology term can only ever make the gate **stricter**
/// than the calibration, never looser, so no host can be talked into a working
/// set the calibration measured as a loss. Concretely:
///
/// - On the calibration host (32 MiB LLC shared by 16 CPUs, 8 fused tasks for a
///   batch-1 8-KV-head decode) the topology term is 4 MiB, the `max` keeps
///   8 MiB, and behaviour is unchanged.
/// - On a 256 MiB-LLC part the topology term is 32 MiB, so the gate stays shut
///   through the 8-16 MiB range where the KV still fits that cache. This is the
///   large-L3 failure mode the fixed constant could not express, and it is the
///   whole reason for the change.
///
/// *Kernel sweep, 8-worker pool, `head_size = 128`* (ratio = fused / per-head,
/// >1 is a fusion win) — the origin of the 8 MiB figure:
///
/// | attended KV per head | group 2 | group 3 | group 4 | group 6 | group 8 |
/// |---|---|---|---|---|---|
/// | 1 MiB (kv 1024)  | 1.05x | 0.94x | 1.12x | 0.83x | 0.81x |
/// | 2 MiB (kv 2048)  | 1.00x | 1.18x | 1.11x | 0.81x | 0.83x |
/// | 4 MiB (kv 4096)  | 0.96x | 1.18x | 0.89x | 0.83x | 0.82x |
/// | 8 MiB (kv 8192)  | 1.32x | 1.44x | 1.41x | 1.11x | 1.00x |
/// | 16 MiB (kv 16384)| 1.49x | 1.68x | 2.05x | 1.61x | 1.56x |
///
/// A model-level A/B against a real ORT CPU session (llama-3-8B head geometry,
/// batch 1, the fused path forced on vs off in the same binary, interleaved,
/// p50 of 3 trials x 8 runs) confirms the *reachable* range is a win and that
/// the unreachable range is measurement noise:
///
/// | attended KV/head | t=1 | t=4 | t=8 | t=16 | t=32 |
/// |---|---|---|---|---|---|
/// | 8 MiB  | 0.93 | 0.93 | 0.91 | 1.01 | 0.99 |
/// | 16 MiB | 0.94 | 0.84 | 0.85 | 1.02 | 0.99 |
/// | 32 MiB | 0.85 | 0.78 | 0.78 | 1.00 | 1.01 |
///
/// (fused/unfused wall clock, lower is better. t=16 and t=32 are *controls*:
/// `group_fusion_saturates_pool` closes the gate there for 8 fused tasks, so
/// those columns must read 1.00 and do, to within 2%.)
///
/// Deliberately **not** claimed: that the topology term identifies the true
/// crossover. A follow-up sweep with the traffic gate forced fully open put the
/// 4 MiB per-head point at 0.91-1.19 across thread counts, i.e. inside a
/// contention noise floor of +-9% measured from the no-op controls. 4 MiB is
/// what `llc / fused_tasks` alone would admit on this host, and the measurement
/// does not support admitting it - which is exactly why the `max` keeps 8 MiB.
fn group_fused_min_kv_bytes(fused_tasks: usize) -> usize {
    #[cfg(test)]
    {
        let pinned = GROUP_FUSED_MIN_KV_BYTES_PIN.load(std::sync::atomic::Ordering::Relaxed);
        if pinned != 0 {
            return pinned;
        }
    }
    min_kv_bytes_for(last_level_cache_bytes(), fused_tasks)
}

/// The threshold computation itself, split out from the environment and cache
/// probe so it can be exercised with a synthetic cache size. On the calibration
/// host the topology term is inert (4 MiB, below the floor), so testing it
/// through [`group_fused_min_kv_bytes`] alone would prove nothing.
fn min_kv_bytes_for(llc_bytes: usize, fused_tasks: usize) -> usize {
    (llc_bytes / fused_tasks.max(1)).max(GROUP_FUSED_CALIBRATED_MIN_KV_BYTES)
}

/// KV tokens a decode step actually streams per head.
///
/// `local_window_size` caps the attended window independently of how long the
/// cache is, so the traffic gate must see this rather than
/// `total_sequence_length`: a sliding-window model at long context reads a
/// short window out of a long cache and belongs on the per-head path.
fn fused_attended_window(total_sequence_length: usize, local_window_size: i64) -> usize {
    if local_window_size > 0 {
        total_sequence_length.min(local_window_size as usize)
    } else {
        total_sequence_length
    }
}

/// Whether the attended window is long enough for the fusion's traffic saving
/// to beat its overhead. See [`group_fused_min_kv_bytes`].
fn group_fusion_pays_for_traffic(
    window: usize,
    k_dim: usize,
    v_dim: usize,
    fused_tasks: usize,
) -> bool {
    window
        .saturating_mul(k_dim.saturating_add(v_dim))
        .saturating_mul(size_of::<f32>())
        >= group_fused_min_kv_bytes(fused_tasks)
}

/// Contiguous `[start, end)` bounds of chunk `chunk` when the KV window
/// `[lo, hi)` is split into `split_count` even contiguous pieces (the earlier
/// chunks absorb the remainder). A `split_count` larger than the window length
/// leaves the trailing chunks empty (`start == end`), which
/// [`sdpa_decode_partial`] and [`combine_decode_partials`] both handle.
fn split_chunk_bounds(lo: usize, hi: usize, split_count: usize, chunk: usize) -> (usize, usize) {
    let length = hi - lo;
    let base = length / split_count;
    let remainder = length % split_count;
    let start = lo + chunk * base + chunk.min(remainder);
    let end = start + base + usize::from(chunk < remainder);
    (start, end)
}

/// Raw, `Sync` view over the flash-decoding partial scratch. Each KV-chunk task
/// writes only its own `task_index` slot, so the shared `*mut` never aliases.
struct SplitPartialScratch {
    partials: *mut DecodePartial,
    outputs: *mut f64,
}

// SAFETY: the scheduler runs each task index exactly once, and every task writes
// only `partials[task_index]` and `outputs[task_index * v_head_size ..]`, so no
// two workers ever touch the same element.
unsafe impl Sync for SplitPartialScratch {}

pub struct GroupQueryAttentionKernel {
    num_heads: usize,
    kv_num_heads: usize,
    scale: Option<f32>,
    do_rotary: bool,
    rotary_interleaved: bool,
    local_window_size: i64,
    softcap: f32,
}

pub struct GroupQueryAttentionFactory;

pub(super) struct CompactGqaFactory;

struct CompactGqa(GroupQueryAttentionKernel);

impl KernelFactory for CompactGqaFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let config = attributes_from_node(node)?;
        if config.do_rotary || config.local_window_size <= 0 {
            return Err(EpError::KernelFailed(
                "compact CPU GQA requires externally positioned Q/K and a positive local window; keep the dense graph otherwise".into(),
            ));
        }
        Ok(Box::new(CompactGqa(config)))
    }
}

impl Kernel for CompactGqa {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let reject = |reason: &str| {
            EpError::KernelFailed(format!(
                "compact CPU GQA: {reason}; bind matching retained rows and candidate outputs"
            ))
        };
        let [q, k, v, past_k, past_v, slots, query] = inputs else {
            return Err(reject(
                "expected Q/K/V, retained K/V, positions and query position",
            ));
        };
        let [y, candidate_k, candidate_v] = outputs else {
            return Err(reject("expected attention and two candidate outputs"));
        };
        let c = &self.0;
        let [1, query_rows, hidden] = q.shape else {
            return Err(reject("Q must have shape [1, rows, hidden]"));
        };
        let d = hidden / c.num_heads;
        let group = c.num_heads / c.kv_num_heads;
        if *query_rows == 0 || d == 0 || !hidden.is_multiple_of(c.num_heads) {
            return Err(reject(
                "Q needs nonempty rows and a hidden extent divisible into heads",
            ));
        }
        let kv_hidden = hidden / group;
        let kv_shape = [1, *query_rows, kv_hidden];
        let candidate_shape = [1, c.kv_num_heads, *query_rows, d];
        let [rows] = slots.shape else {
            return Err(reject("retained positions must be a vector"));
        };
        let past_shape = [1, c.kv_num_heads, *rows, d];
        if k.shape != kv_shape
            || v.shape != kv_shape
            || past_k.shape != past_shape
            || past_v.shape != past_shape
            || y.shape != q.shape
            || candidate_k.shape != candidate_shape
            || candidate_v.shape != candidate_shape
        {
            return Err(reject("incompatible Q/K/V or retained/candidate geometry"));
        }
        let position = scalar_i64(query, "compact GQA query position")?;
        let positions = to_dense_i64(slots)?;
        let window = c.local_window_size as usize;
        let first = position.saturating_sub(window - 1);
        if positions.len() != position - first
            || !positions
                .iter()
                .copied()
                .eq((first..position).map(|pos| pos as i64))
        {
            return Err(reject(
                "required absolute window positions are missing or out of order",
            ));
        }
        let op = "compact CPU GQA";
        let q = to_dense_f32_widen(op, q)?;
        let k = to_dense_f32_widen(op, k)?;
        let v = to_dense_f32_widen(op, v)?;
        let past_k = to_dense_f32_widen(op, past_k)?;
        let past_v = to_dense_f32_widen(op, past_v)?;
        let mut result = vec![0.0; q.len()];
        fn row<'a>(
            past: &'a [f32],
            current: &'a [f32],
            slot: usize,
            rows: usize,
            kv_head: usize,
            kv_hidden: usize,
            d: usize,
        ) -> &'a [f32] {
            if slot >= rows {
                let start = (slot - rows) * kv_hidden + kv_head * d;
                &current[start..start + d]
            } else {
                let start = (kv_head * rows + slot) * d;
                &past[start..start + d]
            }
        }
        for token in 0..*query_rows {
            let hi = rows + token + 1;
            let lo = hi.saturating_sub(window);
            for head in 0..c.num_heads {
                let kv_head = head / group;
                let start = token * hidden + head * d;
                super::sdpa::sdpa_decode_row_accessor(
                    &q[start..start + d],
                    |slot| row(&past_k, &k, slot, *rows, kv_head, kv_hidden, d),
                    |slot| row(&past_v, &v, slot, *rows, kv_head, kv_hidden, d),
                    lo,
                    hi,
                    c.scale.unwrap_or_else(|| (d as f32).sqrt().recip()),
                    (c.softcap > 0.0).then_some(c.softcap),
                    SoftmaxExp::F64Intermediate,
                    None,
                    &mut result[start..start + d],
                );
            }
        }
        let to_head_major = |incoming: &[f32]| {
            let mut values = Vec::with_capacity(incoming.len());
            for head in 0..c.kv_num_heads {
                for token in 0..*query_rows {
                    let start = token * kv_hidden + head * d;
                    values.extend_from_slice(&incoming[start..start + d]);
                }
            }
            values
        };
        write_dense_f32_narrow(op, y, &result)?;
        if *query_rows == 1 || c.kv_num_heads == 1 {
            write_dense_f32_narrow(op, candidate_k, &k)?;
            write_dense_f32_narrow(op, candidate_v, &v)
        } else {
            write_dense_f32_narrow(op, candidate_k, &to_head_major(&k))?;
            write_dense_f32_narrow(op, candidate_v, &to_head_major(&v))
        }
    }
}

/// Why this kernel cannot run a given `GroupQueryAttention` node, if it cannot.
///
/// Must be answered at *claim* time. `GetCapability` consults only the dtype
/// and shape filters, so a rejection raised later, in the kernel factory,
/// arrives after ORT has compiled the node onto this EP and is a **hard session
/// failure that no fallback recovers from**. ORT's own CPU GQA kernel runs
/// several configurations this one does not yet implement — `smooth_softmax=1`
/// (Gemma-style), quantized KV caches, `qk_output` — so claiming and then
/// failing would take a model that works today and kill it at `CreateSession`.
///
/// Implemented by running the factory's own attribute parse, so a limit cannot
/// be added to [`attributes_from_node`] without appearing here too. These are
/// capability answers, not performance ones: each is a kernel we owe, and none
/// of them is a range where we are merely slower.
fn unsupported_reason(node: &Node) -> Option<String> {
    attributes_from_node(node).err().map(|e| e.to_string())
}

/// Every attribute check the factory performs, in one place.
fn attributes_from_node(node: &Node) -> Result<GroupQueryAttentionKernel> {
    let required_heads = |name: &str| -> Result<usize> {
        let value = node.attr(name).and_then(|a| a.as_int()).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "GroupQueryAttention: missing required `{name}` attribute"
            ))
        })?;
        usize::try_from(value)
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                EpError::KernelFailed(format!("GroupQueryAttention: `{name}` must be > 0"))
            })
    };
    let num_heads = required_heads("num_heads")?;
    let kv_num_heads = required_heads("kv_num_heads")?;
    if !num_heads.is_multiple_of(kv_num_heads) {
        return Err(EpError::KernelFailed(format!(
            "GroupQueryAttention: num_heads {num_heads} must be a multiple of kv_num_heads {kv_num_heads}"
        )));
    }

    for name in ["k_quant_type", "v_quant_type"] {
        if let Some(value) = node.attr(name)
            && value.as_str() != Some("NONE")
        {
            return Err(EpError::KernelFailed(format!(
                "GroupQueryAttention: `{name}` other than NONE is not yet supported by the f32 CPU kernel"
            )));
        }
    }
    if node
        .attr("kv_cache_bit_width")
        .and_then(|a| a.as_int())
        .unwrap_or(0)
        != 0
    {
        return Err(EpError::KernelFailed(
            "GroupQueryAttention: quantized KV cache is not yet supported".into(),
        ));
    }
    if node.attr("qk_output").and_then(|a| a.as_int()).unwrap_or(0) != 0 {
        return Err(EpError::KernelFailed(
            "GroupQueryAttention: qk_output is not yet supported".into(),
        ));
    }
    // ORT's schema default for this attribute is -1, not 0, and ORT
    // materialises schema defaults onto the node before an EP ever sees it
    // -- so every GQA node from a real ORT session arrives carrying
    // `smooth_softmax = -1`. Its own kernel enables the feature only for
    // the exact value 1 (`use_smooth_softmax_ = ... == 1`), so anything
    // else means "off". Testing `!= 0` here rejected every ORT-resolved GQA
    // node, which is why `plugin_ort_e2e`'s GQA assignment fixture is the
    // regression test for this line.
    let smooth_softmax = node
        .attr("smooth_softmax")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    if smooth_softmax == 1 {
        return Err(EpError::KernelFailed(
            "GroupQueryAttention: smooth_softmax is not yet supported".into(),
        ));
    }

    let softcap = node
        .attr("softcap")
        .and_then(|a| a.as_float())
        .unwrap_or(0.0);
    if softcap < 0.0 {
        return Err(EpError::KernelFailed(
            "GroupQueryAttention: softcap must be non-negative".into(),
        ));
    }

    Ok(GroupQueryAttentionKernel {
        num_heads,
        kv_num_heads,
        // Defensive, not load-bearing: ORT does *not* stamp this
        // attribute (it is OPTIONAL_VALUE with no schema default, and a
        // real session was instrumented to confirm it arrives as absent).
        // But both ORT's kernels and ours read an explicit `scale = 0` as
        // "use 1/sqrt(head_size)" rather than literally, so a zero taken at
        // face value would multiply every score by zero and return a
        // silently wrong answer. `> 0` is deliberately broader than ORT's
        // `== 0`: a negative scale is meaningless and would otherwise be
        // honoured.
        scale: node
            .attr("scale")
            .and_then(|a| a.as_float())
            .filter(|s| *s > 0.0),
        do_rotary: node.attr("do_rotary").and_then(|a| a.as_int()).unwrap_or(0) != 0,
        rotary_interleaved: node
            .attr("rotary_interleaved")
            .and_then(|a| a.as_int())
            .unwrap_or(0)
            != 0,
        local_window_size: node
            .attr("local_window_size")
            .and_then(|a| a.as_int())
            .unwrap_or(-1),
        softcap,
    })
}

impl KernelFactory for GroupQueryAttentionFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _input_dtypes: &[nxrt_ir::DataType],
    ) -> Option<String> {
        unsupported_reason(node)
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(attributes_from_node(node)?))
    }
}

struct Bhsd {
    data: Vec<f32>,
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
}

impl Bhsd {
    fn from_bsh(view: &TensorView, heads: usize, name: &str) -> Result<Self> {
        if view.shape.len() != 3 {
            return Err(EpError::KernelFailed(format!(
                "GroupQueryAttention: unpacked {name} must be rank 3 [B,S,H*D], got {:?}",
                view.shape
            )));
        }
        let (batch, seq, hidden) = (view.shape[0], view.shape[1], view.shape[2]);
        if !hidden.is_multiple_of(heads) {
            return Err(EpError::KernelFailed(format!(
                "GroupQueryAttention: {name} hidden size {hidden} is not divisible by {heads} heads"
            )));
        }
        let dim = hidden / heads;
        let src = to_dense_f32_widen("GroupQueryAttention", view)?;
        let mut data = vec![0.0; src.len()];
        for b in 0..batch {
            for s in 0..seq {
                for h in 0..heads {
                    for d in 0..dim {
                        data[((b * heads + h) * seq + s) * dim + d] =
                            src[((b * seq + s) * heads + h) * dim + d];
                    }
                }
            }
        }
        Ok(Self {
            data,
            batch,
            heads,
            seq,
            dim,
        })
    }

    fn from_packed_qkv(
        view: &TensorView,
        num_heads: usize,
        kv_num_heads: usize,
    ) -> Result<(Self, Self, Self)> {
        if view.shape.len() != 3 {
            return Err(EpError::KernelFailed(format!(
                "GroupQueryAttention: packed query must be rank 3 [B,S,(N+2*Nk)*D], got {:?}",
                view.shape
            )));
        }
        let (batch, seq, hidden) = (view.shape[0], view.shape[1], view.shape[2]);
        let packed_heads = num_heads + 2 * kv_num_heads;
        if !hidden.is_multiple_of(packed_heads) {
            return Err(EpError::KernelFailed(format!(
                "GroupQueryAttention: packed QKV hidden size {hidden} is not divisible by num_heads + 2*kv_num_heads ({packed_heads})"
            )));
        }
        let dim = hidden / packed_heads;
        if dim == 0 {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: packed QKV head size must be positive".into(),
            ));
        }

        let src = to_dense_f32_widen("GroupQueryAttention", view)?;
        let q_hidden = num_heads * dim;
        let kv_hidden = kv_num_heads * dim;
        let mut q = vec![0.0; batch * num_heads * seq * dim];
        let mut k = vec![0.0; batch * kv_num_heads * seq * dim];
        let mut v = vec![0.0; k.len()];
        for b in 0..batch {
            for s in 0..seq {
                let src_base = (b * seq + s) * hidden;
                for h in 0..num_heads {
                    for d in 0..dim {
                        q[((b * num_heads + h) * seq + s) * dim + d] = src[src_base + h * dim + d];
                    }
                }
                for h in 0..kv_num_heads {
                    for d in 0..dim {
                        let dst = ((b * kv_num_heads + h) * seq + s) * dim + d;
                        k[dst] = src[src_base + q_hidden + h * dim + d];
                        v[dst] = src[src_base + q_hidden + kv_hidden + h * dim + d];
                    }
                }
            }
        }

        Ok((
            Self {
                data: q,
                batch,
                heads: num_heads,
                seq,
                dim,
            },
            Self {
                data: k,
                batch,
                heads: kv_num_heads,
                seq,
                dim,
            },
            Self {
                data: v,
                batch,
                heads: kv_num_heads,
                seq,
                dim,
            },
        ))
    }
}

/// Borrowed reference to a BNSH KV cache input that widens **incrementally**
/// into the caller's `present` buffer.
///
/// The decode hot path used to widen the entire growing past cache (`f16`→`f32`)
/// into an owned buffer and then copy it again into `present_k`/`present_v` every
/// token — an `O(sequence_length)` widen plus an `O(sequence_length)` copy per
/// step. Profiling attributed ~40% of GroupQueryAttention to that pair. Instead,
/// this keeps only the raw view (for the common contiguous `f16`/`f32` cache) and
/// widens each per-head run *directly into* the destination `present` slice via
/// [`widen_run`](PastCache::widen_run), eliminating the intermediate materialize
/// and the copy. Exotic layouts (strided, `bf16`, `f64`) fall back to a one-time
/// dense widen, so generality is preserved.
struct PastCache<'a> {
    src: PastSrc<'a>,
    seq: usize,
    dim: usize,
    batch: usize,
}

/// Backing storage strategy for a [`PastCache`] head-run widen.
enum PastSrc<'a> {
    /// Contiguous `f32` cache: the run is copied verbatim.
    F32(&'a [f32]),
    /// Contiguous `f16` cache (raw `u16` bits): the run is F16C/scalar widened.
    F16(&'a [u16]),
    /// Contiguous `bf16` cache (raw `u16` bits): the run is shift-widened.
    Bf16(&'a [u16]),
    /// Non-contiguous, or a dtype with no borrowing arm, widened once up front.
    Dense(Vec<f32>),
}

/// Element encoding of an aliased half-precision KV cache. Both variants are
/// 16 bits wide but their bit layouts differ, so the append and widen passes
/// must agree on one for the whole run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HalfKv {
    F16,
    Bf16,
}

impl HalfKv {
    fn dtype(self) -> nxrt_ir::DataType {
        match self {
            HalfKv::F16 => nxrt_ir::DataType::Float16,
            HalfKv::Bf16 => nxrt_ir::DataType::BFloat16,
        }
    }

    fn widen_into(self, src: &[u16], dst: &mut [f32]) {
        match self {
            HalfKv::F16 => crate::dtype::widen_f16_slice_into(src, dst),
            // Quieting, not the raw shift: the copy path widens the same cache
            // through `to_dense_f32_widen` (i.e. `half::bf16::to_f32`), and the
            // in-place path has to produce identical bits or the two disagree
            // on signalling NaN.
            HalfKv::Bf16 => crate::dtype::widen_bf16_slice_quieting_into(src, dst),
        }
    }

    fn narrow_into(self, src: &[f32], dst: &mut [u16]) {
        match self {
            HalfKv::F16 => crate::dtype::narrow_f16_slice_into(src, dst),
            HalfKv::Bf16 => crate::dtype::narrow_bf16_slice_into(src, dst),
        }
    }
}

impl<'a> PastCache<'a> {
    fn from_cache(view: &'a TensorView<'a>, heads: usize, name: &str) -> Result<Self> {
        if view.shape.len() != 4 || view.shape[1] != heads {
            return Err(EpError::KernelFailed(format!(
                "GroupQueryAttention: {name} must use BNSH layout [B,{heads},S,D], got {:?}",
                view.shape
            )));
        }
        view.validate()?;
        let len = view.numel();
        let src = if len == 0 {
            PastSrc::Dense(Vec::new())
        } else if view.dtype == nxrt_ir::DataType::Float32 && view.is_contiguous() {
            // SAFETY: a validated contiguous Float32 view addresses exactly `len`
            // initialized f32 elements from `data_ptr`, kept alive for `'a`.
            PastSrc::F32(unsafe { std::slice::from_raw_parts(view.data_ptr::<f32>(), len) })
        } else if view.dtype == nxrt_ir::DataType::Float16 && view.is_contiguous() {
            // SAFETY: a validated contiguous Float16 view addresses exactly `len`
            // 2-byte elements; `half::f16` is `repr(transparent)` over `u16`.
            PastSrc::F16(unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), len) })
        } else if view.dtype == nxrt_ir::DataType::BFloat16 && view.is_contiguous() {
            // SAFETY: as the Float16 arm above -- a validated contiguous
            // BFloat16 view addresses exactly `len` 2-byte elements.
            PastSrc::Bf16(unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), len) })
        } else {
            PastSrc::Dense(to_dense_f32_widen("GroupQueryAttention", view)?.into_owned())
        };
        Ok(Self {
            src,
            seq: view.shape[2],
            dim: view.shape[3],
            batch: view.shape[0],
        })
    }

    /// Widen the contiguous `[start, start + dst.len())` element run of this
    /// cache (row-major BNSH element offsets) into `dst`.
    #[inline]
    fn widen_run(&self, start: usize, dst: &mut [f32]) {
        let len = dst.len();
        match &self.src {
            PastSrc::F32(s) => dst.copy_from_slice(&s[start..start + len]),
            PastSrc::F16(s) => crate::dtype::widen_f16_slice_into(&s[start..start + len], dst),
            PastSrc::Bf16(s) => {
                crate::dtype::widen_bf16_slice_quieting_into(&s[start..start + len], dst)
            }
            PastSrc::Dense(s) => dst.copy_from_slice(&s[start..start + len]),
        }
    }
}

fn scalar_i64(view: &TensorView, name: &str) -> Result<usize> {
    let values = to_dense_i64(view)?;
    if values.len() != 1 || values[0] < 0 {
        return Err(EpError::KernelFailed(format!(
            "GroupQueryAttention: {name} must be one non-negative int32 scalar"
        )));
    }
    Ok(values[0] as usize)
}

fn rotate(
    tensor: &mut Bhsd,
    cos: &[f32],
    sin: &[f32],
    cache_rows: usize,
    rotary_dim: usize,
    positions: &[usize],
    interleaved: bool,
) -> Result<()> {
    if rotary_dim == 0 || rotary_dim > tensor.dim || !rotary_dim.is_multiple_of(2) {
        return Err(EpError::KernelFailed(format!(
            "GroupQueryAttention: rotary dimension {rotary_dim} must be positive, even, and no larger than head_size {}",
            tensor.dim
        )));
    }
    let half = rotary_dim / 2;
    if cos.len() != cache_rows * half || sin.len() != cache_rows * half {
        return Err(EpError::KernelFailed(format!(
            "GroupQueryAttention: cos_cache/sin_cache must have shape [max_sequence_length,{half}]"
        )));
    }
    for b in 0..tensor.batch {
        for s in 0..tensor.seq {
            let pos = positions[b * tensor.seq + s];
            if pos >= cache_rows {
                return Err(EpError::KernelFailed(format!(
                    "GroupQueryAttention: rotary position {pos} exceeds cache rows {cache_rows}"
                )));
            }
            for h in 0..tensor.heads {
                for k in 0..half {
                    let (d0, d1) = if interleaved {
                        (2 * k, 2 * k + 1)
                    } else {
                        (k, k + half)
                    };
                    let i0 = ((b * tensor.heads + h) * tensor.seq + s) * tensor.dim + d0;
                    let i1 = ((b * tensor.heads + h) * tensor.seq + s) * tensor.dim + d1;
                    let (x0, x1) = (tensor.data[i0], tensor.data[i1]);
                    let (c, sn) = (cos[pos * half + k], sin[pos * half + k]);
                    tensor.data[i0] = c * x0 - sn * x1;
                    tensor.data[i1] = sn * x0 + c * x1;
                }
            }
        }
    }
    Ok(())
}

/// Widen only the first `rows` rows (`rows * half` contiguous elements) of a
/// rank-2 `[cache_rows, half]` rotary `cos`/`sin` cache into `f32`.
///
/// The rotary caches ship the model's *entire* position table (commonly
/// `max_position_embeddings` = tens of thousands of rows). Decode/prefill only
/// index positions up to the live context length, so widening the whole cache
/// (`f16`→`f32`) on every `GroupQueryAttention` call was an `O(cache_rows)`
/// per-token cost dwarfing the attention itself; this bounds it to the rows
/// actually addressed. Contiguous `f16`/`f32` caches take the fast path; exotic
/// layouts fall back to a full widen + truncate (correct, rarely hit).
fn widen_rotary_prefix(op: &str, view: &TensorView, rows: usize, half: usize) -> Result<Vec<f32>> {
    view.validate()?;
    let count = rows * half;
    if count == 0 {
        return Ok(Vec::new());
    }
    if view.dtype == nxrt_ir::DataType::Float16 && view.is_contiguous() {
        // SAFETY: a validated contiguous Float16 view addresses `numel() >= count`
        // 2-byte elements; `half::f16` is `repr(transparent)` over `u16`.
        let src = unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), count) };
        let mut dst = vec![0.0f32; count];
        crate::dtype::widen_f16_slice_into(src, &mut dst);
        return Ok(dst);
    }
    if view.dtype == nxrt_ir::DataType::BFloat16 && view.is_contiguous() {
        // SAFETY: a validated contiguous BFloat16 view addresses `numel() >= count`
        // 2-byte elements; BF16 widening is the exact high-half f32 bit shift.
        let src = unsafe { std::slice::from_raw_parts(view.data_ptr::<u16>(), count) };
        let mut dst = vec![0.0f32; count];
        // Quieting, to match the `to_dense_f32_widen` fallback below on sNaN.
        widen_bf16_slice_quieting_into(src, &mut dst);
        return Ok(dst);
    }
    if view.dtype == nxrt_ir::DataType::Float32 && view.is_contiguous() {
        // SAFETY: a validated contiguous Float32 view addresses `numel() >= count`
        // initialized f32 elements.
        let src = unsafe { std::slice::from_raw_parts(view.data_ptr::<f32>(), count) };
        return Ok(src.to_vec());
    }
    let full = to_dense_f32_widen(op, view)?;
    Ok(full[..count.min(full.len())].to_vec())
}

fn write_decode_output(out: &mut TensorMut, data: &[f32]) -> Result<()> {
    if out.dtype == nxrt_ir::DataType::Float32 && out.is_contiguous() {
        out.validate()?;
    }
    write_dense_f32_narrow("GroupQueryAttention", out, data)
}

// ── temporary within-GQA phase profiling (gated by NXRT_PROFILE=gqa) ────
#[cfg(feature = "gqa_phase_profile")]
mod phase_prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    pub static WIDEN_NS: AtomicU64 = AtomicU64::new(0);
    pub static PRESENT_NS: AtomicU64 = AtomicU64::new(0);
    pub static ATTN_NS: AtomicU64 = AtomicU64::new(0);
    pub static OUT_NS: AtomicU64 = AtomicU64::new(0);
    pub static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
    pub static CALLS: AtomicU64 = AtomicU64::new(0);

    pub fn enabled() -> bool {
        nxrt_tracer::profile::probes().gqa
    }

    pub struct Phase(Option<(Instant, &'static AtomicU64)>);
    impl Phase {
        pub fn start(acc: &'static AtomicU64) -> Self {
            if enabled() {
                Phase(Some((Instant::now(), acc)))
            } else {
                Phase(None)
            }
        }
    }
    impl Drop for Phase {
        fn drop(&mut self) {
            if let Some((t, acc)) = self.0 {
                acc.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
    }

    pub fn tick() {
        if !enabled() {
            return;
        }
        let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if calls.is_multiple_of(240) {
            let w = WIDEN_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let p = PRESENT_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let a = ATTN_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let o = OUT_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let total = TOTAL_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let tot = w + p + a + o;
            let other = total - tot;
            eprintln!(
                "[gqa-phase] calls={calls} exec_total={total:.1}ms widen={w:.1}ms({wp:.1}%) present={p:.1}ms({pp:.1}%) attn={a:.1}ms({ap:.1}%) out={o:.1}ms({op:.1}%) other={other:.1}ms({ot:.1}%)",
                wp = 100.0 * w / total,
                pp = 100.0 * p / total,
                ap = 100.0 * a / total,
                op = 100.0 * o / total,
                ot = 100.0 * other / total,
            );
        }
    }
}

mod execution;

mod attention;
#[cfg(test)]
use attention::normalized_sequence_lengths;

#[cfg(test)]
mod tests;
