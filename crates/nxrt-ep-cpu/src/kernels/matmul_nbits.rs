//! Correctness-first `MatMulNBits` for f32/f16/bf16 activations
//! and block-quantized 2-bit, 4-bit, or 8-bit weights.
//!
//! ORT stores `B` as
//! `[N, ceil(K / block_size), block_size * bits / 8]`, least-significant bits
//! first within each byte. For M=1 decode, constant quantized weights are
//! prepacked once and reused by a N-parallel GEMV. For symmetric block-32
//! int4 M=1, `accuracy_level=4` streams the packed weights directly into a VNNI
//! dot product on x86, or a KAI GEMV on eligible ARM64 targets. Other
//! int4 accuracy-level-4 shapes keep the weights in int8 and quantize each
//! activation into int8 per K-block (matching ORT/MLAS CompInt8).
//! Only standard ONNX wire-layout weights are accepted.
//! The 2-bit path decodes packed weights directly inside its f32 GEMV/GEMM,
//! while the default int4 path dequantizes to f32. The 8-bit correctness path
//! uses the same affine dequantization with one uint8 weight and optional uint8
//! zero point per block.

use std::cell::Cell;

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, LazyWeightBoundary, Result, TensorMetadata, TensorMut,
    TensorView, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{Attribute, DataType, Graph, Node};
use rayon::prelude::*;

use super::int4_nibble;

use super::weight_cache::{GrantedWeight, WeightCache, WeightCacheKey, WeightLoad, WeightSpec};
use super::{check_arity, to_dense_bytes, to_dense_f32, write_dense_f32};
use crate::dtype::{to_dense_f32_widen, write_dense_f32_narrow};

mod dense_inputs;
use dense_inputs::DenseInputWorkspace;
#[cfg(test)]
mod borrowed_storage_tests;
mod decoder_workspace;
mod floating_workspace;
#[cfg(target_arch = "x86_64")]
mod gebp_workspace;
mod single_row_workspace;
use crate::resources::{DerivedWeightGrant, IdleWeightCache, WeightAdmission};
use crate::strided::numel;
use crate::{CpuMemoryResources, DerivedWeightMemory};
use floating_workspace::FloatingWorkspace;

/// Opt-in native weight-preparation timing, gated by `NXRT_PROFILE=mm`.
mod mm_profile {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    static PREPACK_NS: AtomicU64 = AtomicU64::new(0);
    static PREPACK_CALLS: AtomicU64 = AtomicU64::new(0);
    static PREPACK_BYTES: AtomicU64 = AtomicU64::new(0);

    pub fn enabled() -> bool {
        nxrt_tracer::profile::probes().mm
    }

    pub fn time_prepack<T>(phase: &'static str, weight_bytes: usize, f: impl FnOnce() -> T) -> T {
        if !enabled() {
            return f();
        }
        let start = Instant::now();
        let out = f();
        let ns = start.elapsed().as_nanos() as u64;
        let total_ns = PREPACK_NS.fetch_add(ns, Ordering::Relaxed) + ns;
        let calls = PREPACK_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        let bytes =
            PREPACK_BYTES.fetch_add(weight_bytes as u64, Ordering::Relaxed) + weight_bytes as u64;
        eprintln!(
            "[mm_prepack] phase={phase} calls={calls} prepack_total={total:.1}ms \
             cum_bytes={bytes} this={this:.2}ms this_bytes={weight_bytes}",
            total = total_ns as f64 / 1e6,
            this = ns as f64 / 1e6,
        );
        out
    }
}

/// Overrides the bounded M=1 decode pool size; set to `0` to use the global
/// Rayon pool as an escape hatch.
pub(crate) const DECODE_THREADS_ENV: &str = "NXRT_CPU_DECODE_THREADS";

/// Process-local override set by first-class callers such as the CLI. Zero means
/// no override, so the environment variable and automatic default still apply.
static DECODE_THREADS_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Decode is bandwidth-bound and pays one fork/join per projection. Profiling
/// across the existing 4--96 worker sweep found no gain above eight workers and
/// clear regressions at 16+, so topology scaling is capped here; the environment
/// override remains available for processors whose measurements differ.
const MAX_TOPOLOGY_DECODE_THREADS: usize = 8;
static DECODE_POOL: OnceLock<std::result::Result<Option<rayon::ThreadPool>, String>> =
    OnceLock::new();

/// Upper bound on the bounded pool used for the **dense-f32** decode path (see
/// [`configured_dense_decode_threads`]). Unlike the quantized `MatMulNBits`
/// kernels, a dense-f32 model's decode is serviced by the multi-threaded MLAS
/// GEMM (one cache-aware parallel-for per projection, not a per-row fork/join),
/// so it scales well past the eight-worker flat ceiling. It is nonetheless pure
/// memory-bandwidth-bound GEMV, so throughput plateaus once the memory channels
/// saturate and extra workers only add sync + contention; the cap keeps the
/// default inside that plateau on many-core hosts (measured flat 16--32 workers
/// on a 96-core 2-socket Xeon; regressions when oversubscribing toward all 96).
const MAX_DENSE_DECODE_THREADS: usize = 32;
static DENSE_DECODE_POOL: OnceLock<std::result::Result<Option<rayon::ThreadPool>, String>> =
    OnceLock::new();

/// Which executor a `m > 1` prefill fan-out runs on.
///
/// Shared by the native borrowed-int4 column fan-out and the MLAS shard tiling:
/// the two kernels differ in what a task *does*, not in which pool should own
/// the threads while it does it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefillFanOut {
    /// The CPU task runtime: bounded, topology-aware, adaptive spin/park.
    TaskRuntime,
    /// Global Rayon at its full logical-CPU width.
    Wide,
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const WIDE_PREFILL_MACS: usize = 1 << 29;

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn prefill_fan_out(macs: usize, lanes: usize, wide: usize) -> PrefillFanOut {
    // Nothing to win from the wide path when it is not actually wider; prefer
    // the runtime's cheaper dispatch.
    if wide <= lanes || macs < WIDE_PREFILL_MACS {
        return PrefillFanOut::TaskRuntime;
    }
    PrefillFanOut::Wide
}

/// Per-fan-out multiply-accumulate work above which the *executor's width*
/// matters more than its dispatch latency.
///
/// One flat fan-out of this size runs for hundreds of microseconds, so the
/// ~5 us the task runtime saves on the dispatch is rounding error and all that
/// is left is the runtime's physical-core cap against global Rayon's SMT width.
/// Below it the dispatch is a double-digit percentage of the fan-out and the
/// runtime wins outright.
const HOT_FAN_OUT_MACS: usize = 1 << 25;

/// Number of back-to-back fan-outs above which global Rayon's workers stop
/// parking between them.
///
/// A parked Rayon worker takes 67-226 us to reach its first task; a hot one
/// takes single-digit microseconds. Which of those a kernel pays is decided by
/// how quickly the *next* fan-out arrives, and a kernel that issues one per
/// activation row of an `m`-token prefill issues them with no gap at all. Past
/// a few tens of rows the pool never gets to sleep and the park penalty --
/// the entire reason the task runtime exists -- stops being charged.
const HOT_FAN_OUT_CALLS: usize = 32;

/// Rayon width below which a flat fan-out is left where it is.
///
/// The park cost this whole campaign is about is charged per worker that has to
/// be woken, so it scales with how many there are. At four threads there are
/// three wake-ups to pay for and moving the fan-out to another pool costs more
/// than it saves; at thirty-two it is the dominant term in the kernel. Measured
/// on this document's 16-cell `gemm_nbits_*` grid, native-only, geometric mean
/// of Rayon / task runtime with the runtime routed unconditionally:
///
/// | width | geomean | cells below 0.95x |
/// | --- | --- | --- |
/// | t=1  | 1.01x | 1/8 |
/// | t=2  | 1.01x | 1/8 |
/// | t=4  | **0.81x** | 6/8 |
/// | t=8  | **0.94x** | 4/16 |
/// | t=16 | 1.07x | 4/16 |
/// | t=32 | **2.22x** | 2/16 |
///
/// t=1 and t=2 are flat because the partition policy declines to split at all
/// and both arms run the same serial code. t=4 and t=8 are a real, reproduced
/// loss -- `gemm_nbits_llama3_8b_mlp_t1` at t=4 went 6.22 ms to 8.41 ms across
/// three independent driver invocations. The crossover is between 8 and 16.
///
/// Like [`SMT_CAP_FLOOR`] this is empirical and from a single microarchitecture
/// (AMD EPYC 9V74, 16 physical / 32 logical), and it happens to coincide with
/// that host's physical core count. Anyone porting this to a machine with a
/// very different memory system should re-run the grid rather than trust the
/// number.
const MIN_ROUTED_FAN_OUT_WIDTH: usize = 16;

/// Which executor a *flat* output-row fan-out runs on.
///
/// Distinct from [`prefill_fan_out`], which partitions one big call. Here the
/// kernel issues `calls` fan-outs of `fan_out_macs` each, and the choice needs
/// both numbers because neither alone separates the measurements. Native-only,
/// 32 threads (so 32 Rayon workers against the runtime's 16 physical lanes),
/// medians of 5 trials x 7 runs, `par_chunks_mut` against the task runtime:
///
/// | cell | n*k | calls | Rayon | task runtime | winner |
/// |---|---|---|---|---|---|
/// | `qwen3_0p6b_qkv_t1`   |  3 Mi |   1 |   1.69 ms |  0.63 ms | runtime 2.7x |
/// | `qwen3_0p6b_mlp_t1`   |  6 Mi |   1 |  11.78 ms |  0.66 ms | runtime 17.8x |
/// | `llama3_8b_qkv_t1`    | 24 Mi |   1 |  15.41 ms |  1.94 ms | runtime 7.9x |
/// | `llama3_8b_mlp_t1`    | 56 Mi |   1 |  16.90 ms |  6.76 ms | runtime 2.5x |
/// | `qwen3_0p6b_qkv_t8`   |  3 Mi |   8 |  40.09 ms |  4.99 ms | runtime 8.0x |
/// | `llama3_8b_mlp_t8`    | 56 Mi |   8 |  68.56 ms | 44.61 ms | runtime 1.5x |
/// | `qwen3_0p6b_mlp_t128` |  6 Mi | 128 |  85.31 ms | 74.34 ms | runtime 1.15x |
/// | `llama3_8b_qkv_t128`  | 24 Mi | 128 | 166.62 ms | 155.29 ms | runtime 1.07x |
/// | `llama3_8b_qkv_t512`  | 24 Mi | 512 | 487.90 ms | 448.18 ms | runtime 1.09x |
/// | `llama3_8b_mlp_t128`  | 56 Mi | 128 | 270.11 ms | 291.75 ms | **Rayon 1.08x** |
/// | `llama3_8b_mlp_t512`  | 56 Mi | 512 | 905.81 ms | 1057.8 ms | **Rayon 1.17x** |
///
/// The last two rows are the only losses at this width and they are exactly
/// the cells where both conditions hold: fan-outs big enough that dispatch
/// latency has stopped mattering, arriving fast enough that Rayon never parks.
/// Note that no threshold on the *product* can express this -- `llama3_8b_qkv`
/// at 512 calls is 12.3 Gi of work and wants the runtime, while
/// `llama3_8b_mlp` at 128 calls is 7.2 Gi and wants Rayon -- which is why this
/// takes two constants rather than reusing [`WIDE_PREFILL_MACS`]. Both
/// separations are wide: 24 Mi against 56 Mi, and 8 calls against 128.
///
/// `lanes` is a closure and not a `usize` on purpose. The only way to learn the
/// runtime's width is [`task_runtime::width`], which *builds the pool* -- it
/// spawns resident workers that spin before they park. Asking for it and then
/// declining to use it is not free: it costs whatever those workers take from
/// the threads doing the actual arithmetic, which on a narrow configuration is
/// a measurable share of the machine. So the width test that needs no pool runs
/// first, and `lanes` is never called on the paths that end on Rayon.
fn flat_fan_out<L>(fan_out_macs: usize, calls: usize, lanes: L, wide: usize) -> PrefillFanOut
where
    L: FnOnce() -> usize,
{
    // Too few workers for their wake-ups to add up to anything worth moving the
    // fan-out for -- and, more to the point, too few to be worth building a
    // second pool for. This is the whole `t <= 8` half of the grid.
    if wide < MIN_ROUTED_FAN_OUT_WIDTH {
        return PrefillFanOut::Wide;
    }
    if fan_out_macs < HOT_FAN_OUT_MACS || calls < HOT_FAN_OUT_CALLS {
        return PrefillFanOut::TaskRuntime;
    }
    // Rayon is not actually wider than the pool, so the runtime's SMT cap costs
    // nothing and its cheaper dispatch is free money.
    if wide <= lanes() {
        return PrefillFanOut::TaskRuntime;
    }
    PrefillFanOut::Wide
}

/// Smallest amount of multiply-accumulate work worth handing to another thread
/// on a prefill fan-out, in MACs.
///
/// Shared by both prefill fan-outs. Neither can subdivide below one unit of its
/// own partition — the MLAS tiling cannot merge output-column shards (each
/// shard owns its own packed weight) and the native path cannot split a single
/// output column — so this constant is what converts "how much arithmetic is a
/// wake-up worth" into a tile or column count.
///
/// Sized from the task runtime's measured dispatch latency (p50 4.8 us to reach
/// a resident worker, see `task_runtime::pool`) against roughly 2 GMAC/s per
/// core for int4 SQNBit: 512 Ki MACs is ~250 us of arithmetic, about 50x the
/// dispatch cost, so the fan-out is still overwhelmingly useful work.
const MIN_PREFILL_TASK_MACS: usize = 1 << 19;

/// Output columns per task for a native `m x n` prefill over depth `k`, so that
/// no task is handed less than [`MIN_PREFILL_TASK_MACS`] of arithmetic.
///
/// Returns a *floor* the task runtime applies to its own partition; the runtime
/// still uses a larger grain when there are more columns than workers.
/// Its only non-test caller is `borrowed_affine_int4_matmul_prefill`, which is
/// `#[cfg(target_arch = "x86_64")]` -- `run_mlas_shards` takes
/// `prefill_tile_grain` instead -- so off x86 this is unit-test-only whether or
/// not MLAS is on. Narrower than the predicate on the two symbols above for
/// exactly that reason: widening it to their union would leave the lint live on
/// `aarch64 + mlas`, where this function has no caller.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn prefill_column_grain(m: usize, k: usize, n: usize) -> usize {
    let macs_per_column = m.saturating_mul(k);
    if macs_per_column == 0 {
        return n.max(1);
    }
    MIN_PREFILL_TASK_MACS
        .div_ceil(macs_per_column)
        .clamp(1, n.max(1))
}

/// Tiles per task for a prefill fan-out of `tiles` tiles over an `m x n` output
/// with depth `k`, so that no task is handed less than
/// [`MIN_PREFILL_TASK_MACS`] of arithmetic.
///
/// Returns a *floor* the task runtime applies to its own partition; the runtime
/// still uses a larger grain when there are more tiles than workers.
#[allow(dead_code)]
fn prefill_tile_grain(m: usize, n: usize, k: usize, tiles: usize) -> usize {
    if tiles == 0 {
        return 1;
    }
    let macs_per_tile = m.saturating_mul(n).saturating_mul(k) / tiles;
    if macs_per_tile == 0 {
        return tiles;
    }
    MIN_PREFILL_TASK_MACS
        .div_ceil(macs_per_tile)
        .clamp(1, tiles)
}

// This key names the immutable f32 NK slot of one node, not a process-wide
// weight address. Only the existing all-constant operand proof enables retention.
#[derive(Clone, PartialEq, Eq, Hash)]
struct NBitsDenseKey {
    bytes: usize,
}
impl WeightCacheKey for NBitsDenseKey {
    fn weight_bytes(&self) -> Result<usize> {
        Ok(self.bytes)
    }
}

pub struct MatMulNBitsKernel {
    backend: crate::backend::CpuBackend,
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
    accuracy_level: i64,
    post_store_bias: bool,
    round_affine_weights: bool,
    /// Structural FLOPs (`2*rows*N*K`) when the activation's leading dims were
    /// static at build time; `None` otherwise (issue #995 — never fabricated).
    flops: Option<u64>,
    constant_inputs: [bool; 5],
    dense_weights: Arc<WeightCache<NBitsDenseKey>>,
    weight_memory: DerivedWeightMemory,
    native_packs: Arc<NativePackCaches>,
    shared_pack_registry: Arc<SharedNBitsPackRegistry>,
    /// Retains the registry entry while this kernel is alive so sibling
    /// sessions/workers sharing `CpuMemoryResources` can upgrade its `Weak`.
    shared_pack_entry: Option<Arc<SharedNBitsEntry>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct NBitsPackIdentity {
    packed_ptr: usize,
    packed_bytes: usize,
    scales_ptr: usize,
    scales_bytes: usize,
    scales_dtype: DataType,
    zp_ptr: usize,
    zp_bytes: usize,
    zp_dtype: DataType,
    g_idx_ptr: usize,
    g_idx_bytes: usize,
    g_idx_dtype: DataType,
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
    accuracy_level: i64,
    round_affine_weights: bool,
    dense_byte_limit: usize,
}

struct SharedNBitsEntry {
    caches: Arc<NativePackCaches>,
    dense_weights: Arc<WeightCache<NBitsDenseKey>>,
    packed_owner: nxrt_ep_api::ImmutableConstantOwner,
    scales_owner: nxrt_ep_api::ImmutableConstantOwner,
    zp_owner: Option<nxrt_ep_api::ImmutableConstantOwner>,
    g_idx_owner: Option<nxrt_ep_api::ImmutableConstantOwner>,
}

impl SharedNBitsEntry {
    fn matches_owners(
        &self,
        packed: &nxrt_ep_api::ImmutableConstantOwner,
        scales: &nxrt_ep_api::ImmutableConstantOwner,
        zp: Option<&nxrt_ep_api::ImmutableConstantOwner>,
        g_idx: Option<&nxrt_ep_api::ImmutableConstantOwner>,
    ) -> bool {
        let opt_match =
            |a: Option<&nxrt_ep_api::ImmutableConstantOwner>,
             b: Option<&nxrt_ep_api::ImmutableConstantOwner>| match (a, b) {
                (None, None) => true,
                (Some(a), Some(b)) => a.matches(b),
                _ => false,
            };
        self.packed_owner.matches(packed)
            && self.scales_owner.matches(scales)
            && opt_match(self.zp_owner.as_ref(), zp)
            && opt_match(self.g_idx_owner.as_ref(), g_idx)
    }
}

/// Process-local weak index sharing immutable `MatMulNBits` derived packs
/// across sessions and parallel CPU workers that share one [`CpuMemoryResources`]
/// derived-weight authority and immutable initializer backing.
///
/// Storing only `Weak` pointers plus [`ImmutableConstantOwner`] weak proofs
/// guarantees that:
/// 1. When all kernels for a weight drop, the entry expires and every governed
///    byte returns to `DerivedWeightMemory`.
/// 2. Lookup succeeds only when the exact same `Arc`-owned initializer store
///    is still alive at those addresses, ruling out ABA pointer reuse.
#[derive(Default)]
pub(crate) struct SharedNBitsPackRegistry {
    entries: std::sync::Mutex<
        std::collections::HashMap<NBitsPackIdentity, std::sync::Weak<SharedNBitsEntry>>,
    >,
}

impl SharedNBitsPackRegistry {
    fn get_or_insert(
        &self,
        key: NBitsPackIdentity,
        packed_owner: &nxrt_ep_api::ImmutableConstantOwner,
        scales_owner: &nxrt_ep_api::ImmutableConstantOwner,
        zp_owner: Option<&nxrt_ep_api::ImmutableConstantOwner>,
        g_idx_owner: Option<&nxrt_ep_api::ImmutableConstantOwner>,
        create: impl FnOnce() -> SharedNBitsEntry,
    ) -> Arc<SharedNBitsEntry> {
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = entries.get(&key).and_then(std::sync::Weak::upgrade)
            && existing.matches_owners(packed_owner, scales_owner, zp_owner, g_idx_owner)
        {
            return existing;
        }
        entries.retain(|_, weak| weak.strong_count() > 0);
        let entry = Arc::new(create());
        entries.insert(key, Arc::downgrade(&entry));
        entry
    }
}

/// One node's native layout slots and cold-fill gate. Shape variants share
/// this owner; active readers and pressure registration keep their old lifetime.
struct NativePackCaches {
    int8_weight: NativeWeightCache<Int8Weight>,
    packed_int4_weight: NativeWeightCache<PackedInt4Weight>,
    packed_kai_qsi4_weight: NativeWeightCache<PackedKaiSdotWeight>,
    packed_nbits_weight: NativeWeightCache<PackedNBitsWeight>,
    packed_u8_weight: NativeWeightCache<PackedU8Weight>,
    packed_kai_qsi8_weight: NativeWeightCache<PackedKaiSdotWeight>,
    native_pack_fill: std::sync::Mutex<()>,
}
impl NativePackCaches {
    fn new(memory: &DerivedWeightMemory) -> Self {
        Self {
            int8_weight: NativeWeightCache::new(memory),
            packed_int4_weight: NativeWeightCache::new(memory),
            packed_kai_qsi4_weight: NativeWeightCache::new(memory),
            packed_nbits_weight: NativeWeightCache::new(memory),
            packed_u8_weight: NativeWeightCache::new(memory),
            packed_kai_qsi8_weight: NativeWeightCache::new(memory),
            native_pack_fill: std::sync::Mutex::new(()),
        }
    }
}

#[derive(PartialEq, Eq)]
struct NBitsWeightParameters {
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
    accuracy_level: i64,
    round_affine_weights: bool,
    constant_inputs: [bool; 5],
    dense_byte_limit: usize,
}
struct SharedNBitsWeightState {
    caches: Arc<NativePackCaches>,
    dense_weights: Arc<WeightCache<NBitsDenseKey>>,
    memory: DerivedWeightMemory,
    parameters: NBitsWeightParameters,
}

struct Int8Weight {
    values: Vec<i8>,
    scales: Vec<f32>,
    block_sums: Vec<i32>,
}

struct PackedInt4Weight {
    values: Vec<u8>,
    scales: Vec<f32>,
}

// N16 is exercised directly against the int8 and f32 oracles in tests.
#[cfg(test)]
const N16_SDOT_OUTPUTS: usize = 16;
#[cfg(test)]
const N16_SDOT_K_GROUP: usize = 4;

/// Tile-major signed weights for ARM dot-product decode.
///
/// Layout: `[ceil(N/16), k_blocks, block_size/4, 16 outputs, 4 K lanes]`.
/// Each four-output group can be loaded as one 16-byte vector and consumed by
/// one `sdot`, leaving the four int32 lanes as four output columns.
#[cfg(test)]
struct PackedN16SdotWeight {
    values: Vec<i8>,
    scales: Vec<f32>,
    zero_point_offsets: Vec<i16>,
}

const KAI_SDOT_OUTPUTS: usize = 16;
const KAI_SDOT_K_GROUP: usize = 4;

/// KleidiAI-inspired ARM decode prepack. Int4 weights stay packed (two
/// nibbles per byte); int8 weights stay one byte per weight centered around
/// 128. Layout: `[ceil(N/16), k_blocks, block_size/4, 16 outputs, payload]`,
/// where payload is 2 bytes for qsi4 and 4 bytes for qsi8.
struct PackedKaiSdotWeight {
    bits: usize,
    values: Vec<u8>,
    scales: Vec<f32>,
    rhs_sums: Vec<i32>,
    zero_point_offsets: Vec<i16>,
}

#[cfg(test)]
static INT4_DIRECT_M1_TEST_CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static N16_SDOT_M1_TEST_CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static KAI_SDOT_M1_TEST_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Serialises every test that reads a dispatch-probe counter against every
/// test that can increment one.
///
/// The probe counters above are process-global while `cargo test` runs test
/// functions on parallel threads, so a reachability test can otherwise observe
/// *another* test's dispatch between its own before/after reads and conclude
/// its kernel took a route it never took. That is not hypothetical: several
/// tests call `kai_sdot_matmul_m1` directly, bypassing the route gate that
/// makes the counter meaningful, and on lanes where the route is enabled a
/// plain `execute` reaches it too.
///
/// Poisoning is deliberately ignored: a panic in one probe test must surface
/// as that test's own failure, not as a cascade of unrelated lock errors.
#[cfg(test)]
static DISPATCH_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Counts entries to the register-blocked int4 decode kernel, so a test can
/// assert the `accuracy_level = 0` default actually *reaches* it. #1104 added
/// the kernel behind a default-off toggle and nothing asserted which route
/// production took, so it stayed dormant; this makes the default route a
/// checked property instead of a comment.
///
/// `target_arch` is part of the gate because the N-blocked kernel is x86-only,
/// so on aarch64 this static would be dead code and the cross-compile lane
/// builds tests with `-D warnings`.
#[cfg(all(test, target_arch = "x86_64"))]
static BORROWED_INT4_NBLOCK_TEST_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Positive-proof counters for the zero-copy borrowed int4 decode path (#979).
/// Split by symmetry so a test can assert the *symmetric* branch is the one that
/// executed, not merely that some path avoided the resident `weight_nk` f32
/// cache. Incremented once per `execute` that routes into
/// [`borrowed_affine_int4_matmul`].
#[cfg(test)]
static BORROWED_INT4_SYMMETRIC_TEST_CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static BORROWED_INT4_ASYMMETRIC_TEST_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Positive-proof counter for the fused-dequant 8-bit prefill GEBP.
///
/// The route it replaces produces the same numbers to the last bit, so a test
/// comparing values cannot tell which one ran. Incremented once per `execute`
/// that routes into [`x86_sgemm::QuantPlan`] with an
/// [`x86_sgemm::Int8Weight`].
#[cfg(all(test, target_arch = "x86_64"))]
static INT8_PREFILL_GEBP_TEST_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Positive-proof counter for the fused-dequant 4-bit prefill GEBP.
///
/// The same argument as [`INT8_PREFILL_GEBP_TEST_CALLS`]: the routes either
/// side of `int4_prefill_gebp_min_rows` agree to within a few f32 ulps, so a
/// test that only compares values passes whether or not GEBP ran. Without this
/// counter a threshold retune silently changes what the parity test covers --
/// which is how `matmulnbits_int4_prefill_gebp_matches_reference_and_stays_borrowed`
/// came to claim a dispatch threshold of 4 for an L2-resident weight gated at
/// 6. Incremented once per `execute` that routes into
/// [`x86_sgemm::QuantPlan`] with an [`x86_sgemm::Int4Weight`].
#[cfg(all(test, target_arch = "x86_64"))]
static INT4_PREFILL_GEBP_TEST_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Counts entries into [`with_decode_pool_lazy`], so a test can assert *which*
/// shapes defer building the decode pool and which still install it eagerly.
#[cfg(test)]
static DEFERRED_DECODE_TEST_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Standard ONNX row-major packed NBits weight with affine block metadata.
///
/// This preserves the wire layout instead of expanding it to f32. Direct
/// kernels obtain [`PackedNBitsRow`] and [`PackedNBitsBlock`] views so packed
/// value, scale, and zero-point indexing is shared across bit widths.
struct PackedNBitsWeight {
    values: Vec<u8>,
    scales: Vec<f32>,
    zero_points: Option<Vec<u8>>,
}

/// A prepared native payload cannot outlive its Host ownership grant.
/// Declaration order frees all payload buffers before returning capacity.
struct PreparedWeight<T> {
    weight: T,
    bytes: usize,
    _grant: DerivedWeightGrant,
}
impl<T> std::ops::Deref for PreparedWeight<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.weight
    }
}

/// A kernel's immutable native layout slot. Readers own the payload so idle
/// eviction never returns funding while a matrix multiplication still uses it.
struct NativeWeightCache<T> {
    inner: Arc<std::sync::Mutex<Option<Arc<PreparedWeight<T>>>>>,
}
impl<T: Send + Sync + 'static> NativeWeightCache<T> {
    fn new(memory: &DerivedWeightMemory) -> Self {
        let inner = Arc::new(std::sync::Mutex::new(None));
        memory.register_idle_cache(&inner);
        Self { inner }
    }
    fn get(&self) -> Option<Arc<PreparedWeight<T>>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
    fn insert(&self, weight: Arc<PreparedWeight<T>>) {
        let old = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .replace(weight);
        // Returning grants can call an external accountant; never do so under
        // the cache lock, including when replacing an entry in a cold fill.
        drop(old);
    }
}
impl<T: Send + Sync> IdleWeightCache for std::sync::Mutex<Option<Arc<PreparedWeight<T>>>> {
    fn reclaim_idle(&self, want: usize) -> Result<usize> {
        let retired = {
            let mut slot = self
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if want == 0
                || slot
                    .as_ref()
                    .is_none_or(|weight| Arc::strong_count(weight) != 1)
            {
                return Ok(0);
            }
            slot.take()
        };
        let bytes = retired.as_ref().map_or(0, |weight| weight.bytes);
        drop(retired);
        Ok(bytes)
    }
}

/// A shared cached reader or call-owned preparation keeps its funding alive.
enum PreparedWeightRef<T> {
    Cached(Arc<PreparedWeight<T>>),
    Owned(PreparedWeight<T>),
}
impl<T> std::ops::Deref for PreparedWeightRef<T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Self::Cached(weight) => &weight.weight,
            Self::Owned(weight) => &weight.weight,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum NativePackLayout {
    Wire,
    Int4,
    Int8,
    U8,
    Kai,
}

/// A payload's Rust type fixes its physical layout and preparation recipe.
/// Admission cannot accidentally charge a compact layout for an expanded pack.
trait NativePackedWeight: Sized + Send + Sync + 'static {
    const LAYOUT: NativePackLayout;
    fn build(
        kernel: &MatMulNBitsKernel,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<Self>;
}
impl NativePackedWeight for PackedNBitsWeight {
    const LAYOUT: NativePackLayout = NativePackLayout::Wire;
    fn build(
        kernel: &MatMulNBitsKernel,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<Self> {
        Ok(numa_place_nbits(
            kernel.prepack_nbits_weight(packed, scales, zero_points)?,
            kernel.n,
        ))
    }
}
impl NativePackedWeight for Int8Weight {
    const LAYOUT: NativePackLayout = NativePackLayout::Int8;
    fn build(
        kernel: &MatMulNBitsKernel,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<Self> {
        Ok(numa_place_int8(
            kernel.prepack_int8_weight(packed, scales, zero_points)?,
            kernel.n,
        ))
    }
}
impl NativePackedWeight for PackedU8Weight {
    const LAYOUT: NativePackLayout = NativePackLayout::U8;
    fn build(
        kernel: &MatMulNBitsKernel,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<Self> {
        Ok(numa_place_u8(
            kernel.prepack_u8_weight(packed, scales, zero_points)?,
            kernel.n,
        ))
    }
}
impl NativePackedWeight for PackedKaiSdotWeight {
    const LAYOUT: NativePackLayout = NativePackLayout::Kai;
    fn build(
        kernel: &MatMulNBitsKernel,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<Self> {
        Ok(numa_place_kai_sdot(
            kernel.prepack_kai_sdot_weight(packed, scales, zero_points)?,
            kernel.n,
        ))
    }
}
impl NativePackedWeight for PackedInt4Weight {
    const LAYOUT: NativePackLayout = NativePackLayout::Int4;
    fn build(
        kernel: &MatMulNBitsKernel,
        packed: &TensorView,
        scales: &TensorView,
        _zero_points: Option<&TensorView>,
    ) -> Result<Self> {
        Ok(numa_place_int4(
            Self {
                values: to_dense_bytes(packed)?,
                scales: to_dense_compute_f32(scales)?,
            },
            kernel.n,
        ))
    }
}

/// Call-scoped wire-layout operands shared by owned and borrowed execution.
/// No source tensor reference is retained in a kernel cache.
#[derive(Clone, Copy)]
struct PackedNBitsView<'a> {
    values: &'a [u8],
    scales: &'a [f32],
    zero_points: Option<&'a [u8]>,
}

/// Ownership is necessary only when conversion or explicit placement requires it.
enum PackedNBitsOperand<'a> {
    View(PackedNBitsView<'a>),
    Prepared(PreparedWeightRef<PackedNBitsWeight>),
}

impl PackedNBitsOperand<'_> {
    fn view(&self) -> PackedNBitsView<'_> {
        match self {
            Self::View(view) => *view,
            Self::Prepared(weight) => weight.view(),
        }
    }
}

#[derive(Clone, Copy)]
struct BorrowedInt4<'a> {
    packed: &'a [u8],
    scales: BorrowedScales<'a>,
    zero_points: Option<&'a [u8]>,
}
impl<'a> BorrowedInt4<'a> {
    fn new(kernel: &MatMulNBitsKernel, inputs: &[TensorView<'a>]) -> Option<Self> {
        if kernel.bits != 4 || kernel.accuracy_level != 0 || optional_input(inputs, 4).is_some() {
            return None;
        }
        Some(Self {
            packed: contiguous_host_slice::<u8>(&inputs[1])?,
            scales: borrowed_scales(&inputs[2])?,
            zero_points: borrow_optional_packed_zero_points(optional_input(inputs, 3))?,
        })
    }
}

#[derive(Clone, Copy)]
enum BorrowedScales<'a> {
    F32(&'a [f32]),
    F16(&'a [half::f16]),
    Bf16(&'a [half::bf16]),
}

impl BorrowedScales<'_> {
    /// Only the x86-64 fused-dequant GEBP bounds-checks the borrowed scale
    /// slice up front; every other reader indexes it through [`Self::get`].
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F16(values) => values.len(),
            Self::Bf16(values) => values.len(),
        }
    }

    #[inline]
    fn get(&self, index: usize) -> f32 {
        match self {
            Self::F32(values) => values[index],
            Self::F16(values) => values[index].to_f32(),
            Self::Bf16(values) => values[index].to_f32(),
        }
    }
}

#[derive(Clone, Copy)]
struct NBitsLayout {
    bits: usize,
    block_size: usize,
}

impl NBitsLayout {
    #[inline]
    fn mask(self) -> u8 {
        if self.bits == 8 {
            u8::MAX
        } else {
            (1u8 << self.bits) - 1
        }
    }

    #[inline]
    fn packed_block_size(self) -> usize {
        self.block_size * self.bits / 8
    }

    #[inline]
    fn zero_point_row_size(self, block_count: usize) -> usize {
        (block_count * self.bits).div_ceil(8)
    }

    #[inline]
    fn values_per_byte(self) -> usize {
        8 / self.bits
    }

    #[inline]
    fn unpack_byte(self, packed: u8, index: usize) -> u8 {
        (packed >> (index * self.bits)) & self.mask()
    }

    #[inline]
    fn unpack(self, packed: &[u8], index: usize) -> u8 {
        let values_per_byte = self.values_per_byte();
        self.unpack_byte(packed[index / values_per_byte], index % values_per_byte)
    }

    #[inline]
    fn zero_point(self, zero_points: Option<&[u8]>, block: usize) -> u8 {
        zero_points.map_or(1u8 << (self.bits - 1), |points| self.unpack(points, block))
    }
}

/// Decode one **int4** zero point without the generic layout's integer divisions.
///
/// [`NBitsLayout::zero_point`] is generic over `bits`, so it reaches
/// `unpack`, which computes `8 / bits`, `index / values_per_byte` and
/// `index % values_per_byte` from a runtime field. Every int4 decode kernel
/// carries `#[target_feature(enable = "avx2,fma")]`, which stops it being
/// inlined into its un-annotated caller, so `bits` stays opaque across that
/// boundary and LLVM cannot fold those into shifts. The result is real integer
/// division in an epilogue that runs once per `(block, column)` -- for a
/// 4096-deep row at `block_size = 32` that is 128 blocks x 4 columns of
/// division per output group, and `div` is both long-latency and poorly
/// pipelined.
///
/// With `bits == 4` the whole computation is a shift and a mask. This is
/// **bit-identical** to `layout.zero_point(points, block)` for `bits == 4`, not
/// an approximation: `values_per_byte` is `8 / 4 == 2`, so `index / 2` is
/// `index >> 1` and `index % 2` is `index & 1`; the shift amount
/// `(index % 2) * bits` is `(block & 1) << 2`; `mask()` is `0x0f`; and the
/// absent-zero-point default `1 << (bits - 1)` is `8`. Indexing is the same
/// element, so out-of-range blocks still panic identically.
///
/// `int4_zero_point_matches_the_generic_layout` pins the equivalence over every
/// block index and both zero-point states, so a future change to either
/// definition cannot silently diverge. Exactness matters here beyond tidiness:
/// this feeds the acc0 route, whose contract is exact agreement with the scalar
/// reference (#1676).
#[inline(always)]
fn int4_zero_point(zero_points: Option<&[u8]>, block: usize) -> u8 {
    match zero_points {
        Some(points) => (points[block >> 1] >> ((block & 1) << 2)) & 0x0f,
        None => 8,
    }
}

struct PackedNBitsRow<'a> {
    values: &'a [u8],
    scales: &'a [f32],
    zero_points: Option<&'a [u8]>,
    layout: NBitsLayout,
}

impl<'a> PackedNBitsRow<'a> {
    #[inline]
    fn block(&self, block: usize) -> PackedNBitsBlock<'a> {
        let packed_block_size = self.layout.packed_block_size();
        let start = block * packed_block_size;
        PackedNBitsBlock {
            values: &self.values[start..start + packed_block_size],
            scale: self.scales[block],
            zero_point: self.layout.zero_point(self.zero_points, block),
            layout: self.layout,
        }
    }

    #[inline]
    fn dequantized_value(&self, depth: usize) -> f32 {
        let block = depth / self.layout.block_size;
        self.block(block)
            .dequantized_value(depth % self.layout.block_size)
    }
}

struct PackedNBitsBlock<'a> {
    values: &'a [u8],
    scale: f32,
    zero_point: u8,
    layout: NBitsLayout,
}

impl PackedNBitsBlock<'_> {
    #[inline]
    fn dequantized_packed_value(&self, packed: u8, index: usize) -> f32 {
        let quantized = self.layout.unpack_byte(packed, index);
        (quantized as f32 - self.zero_point as f32) * self.scale
    }

    #[inline]
    fn dequantized_value(&self, within_block: usize) -> f32 {
        let values_per_byte = self.layout.values_per_byte();
        self.dequantized_packed_value(
            self.values[within_block / values_per_byte],
            within_block % values_per_byte,
        )
    }
}

impl PackedNBitsWeight {
    fn view(&self) -> PackedNBitsView<'_> {
        PackedNBitsView {
            values: &self.values,
            scales: &self.scales,
            zero_points: self.zero_points.as_deref(),
        }
    }
}

impl PackedNBitsView<'_> {
    fn row(&self, output: usize, block_count: usize, layout: NBitsLayout) -> PackedNBitsRow<'_> {
        let packed_row_size = block_count * layout.packed_block_size();
        let packed_start = output * packed_row_size;
        let scale_start = output * block_count;
        let zero_point_row_size = layout.zero_point_row_size(block_count);
        let zero_points = self.zero_points.as_ref().map(|points| {
            let start = output * zero_point_row_size;
            &points[start..start + zero_point_row_size]
        });
        PackedNBitsRow {
            values: &self.values[packed_start..packed_start + packed_row_size],
            scales: &self.scales[scale_start..scale_start + block_count],
            zero_points,
            layout,
        }
    }
}

/// Dense `u8` weight for the 8-bit `MatMulNBits` decode (`m == 1`) path.
///
/// Unlike [the dense f32 cache](MatMulNBitsKernel::dense_weights) — which fully expands each
/// weight to `f32` (4 bytes/elem) — this keeps the quantized weight at one byte
/// per element and dequantizes on the fly inside the GEMV, cutting the weight
/// memory traffic (which dominates decode) ~4x while keeping the activations in
/// `f32` so the result stays full-precision. Rows are `[N, K]` (`values`), with
/// one `scale` and one pre-scaled zero point (`scale * zero_point`) per K block.
struct PackedU8Weight {
    values: Vec<u8>,
    scales: Vec<f32>,
    scaled_zero_points: Vec<f32>,
}

#[derive(Default)]
pub struct MatMulNBitsFactory {
    backend: crate::backend::CpuBackend,
    resources: CpuMemoryResources,
}
impl MatMulNBitsFactory {
    pub fn new(resources: CpuMemoryResources, backend: crate::backend::CpuBackend) -> Self {
        Self { backend, resources }
    }
}

fn is_post_bias(node: &Node) -> bool {
    node.domain() == crate::optimizer::CPU_DOMAIN && node.op_type == crate::optimizer::POST_BIAS
}

impl KernelFactory for MatMulNBitsFactory {
    fn weight_delivery(&self, node: &Node) -> nxrt_ep_api::NodeWeightDelivery {
        nxrt_ep_api::NodeWeightDelivery::Independent(
            (1..node.inputs().len().min(6))
                .map(|slot| {
                    (
                        slot,
                        nxrt_ep_api::LazyWeightDelivery::PageBeforeExecution {
                            boundary: nxrt_ep_api::LazyWeightBoundary::MatMulNBits,
                            prefetch: true,
                        },
                    )
                })
                .collect(),
        )
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        if is_post_bias(node)
            && (!matches!(node.inputs(), [Some(_), Some(_), Some(_), _, _, Some(_)])
                || !matches!(node.outputs(), [Some(_)])
                || node.version.is_some_and(|v| v != 1)
                || !node.overload.is_empty()
                || node.has_runtime_artifact())
        {
            return Err(error(
                "invalid private MatMulNBitsBias signature; supply revision 1 with six slots, bias at input 5 and one result",
            ));
        }
        let k = required_positive_attr(node, "K")?;
        let n = required_positive_attr(node, "N")?;
        let bits = optional_int_attr(node, "bits")?.unwrap_or(4);
        if !matches!(bits, 2 | 4 | 8) {
            return Err(error(format!(
                "MatMulNBits CPU supports bits in {{2, 4, 8}}, got bits={bits}. Why: other packed \
                 widths do not have a validated dequantization path. How to fix: export bits=2, \
                 bits=4, or bits=8, or select another execution provider"
            )));
        }
        let weight_prepacked = optional_int_attr(node, "weight_prepacked")?.unwrap_or(0);
        if weight_prepacked != 0 {
            return Err(error(format!(
                "weight_prepacked must be 0 (standard ONNX wire layout), got {weight_prepacked}; external packed weights are unsupported by the CPU EP, so export standard MatMulNBits weights"
            )));
        }
        let block_size = required_positive_attr(node, "block_size")?;
        if block_size < 16 || !block_size.is_power_of_two() {
            return Err(error(format!(
                "block_size must be a power of two and at least 16, got {block_size}"
            )));
        }

        let accuracy_level = node
            .attr("accuracy_level")
            .and_then(|value| value.as_int())
            .unwrap_or(0);

        // Structural FLOPs: the activation `A` is `[..leading.., K]`; the GEMM
        // does `2*rows*N*K` multiply-adds where `rows` is the product of the
        // leading dims. When the shape is dynamic we report `None` rather than
        // guess a token count (issue #995 constraint 2).
        let rows = input_shapes
            .first()
            .and_then(|a| super::flops::leading_rows(a));
        let flops = super::flops::matmul_nbits_flops(rows, n as u64, k as u64);

        Ok(Box::new(MatMulNBitsKernel {
            backend: self.backend,
            k,
            n,
            bits: bits as usize,
            block_size,
            accuracy_level,
            post_store_bias: is_post_bias(node),
            round_affine_weights: node
                .attr(nxrt_optimizer::quantized_matmul::ROUND_AFFINE_WEIGHTS)
                .and_then(|attr| attr.as_int())
                == Some(1),
            flops,
            constant_inputs: [false; 5],
            dense_weights: Arc::new(WeightCache::new(
                self.resources.weight_memory().clone(),
                if self.resources.cache_retention().is_admitted() {
                    self.resources.weight_cache_limits().dense_bytes
                } else {
                    0
                },
            )),
            weight_memory: self.resources.weight_memory().clone(),
            native_packs: Arc::new(NativePackCaches::new(self.resources.weight_memory())),
            shared_pack_registry: Arc::clone(self.resources.nbits_pack_registry()),
            shared_pack_entry: None,
        }))
    }
}

mod execution;

/// The same affine decoder serves complete dense weights and refused-grant
/// row projections; group indices select scales/zero points, not packed bytes.
struct NBitsDenseRows<'a> {
    packed: &'a [u8],
    scales: &'a [f32],
    zero_points: Option<&'a [u8]>,
    group_indices: Option<&'a [i32]>,
    k_blocks: usize,
    zp_row_bytes: usize,
    layout: NBitsLayout,
}
impl NBitsDenseRows<'_> {
    fn packed_row(&self, feature: usize) -> PackedNBitsRow<'_> {
        let row_bytes = self.k_blocks * self.layout.packed_block_size();
        let start = feature * row_bytes;
        PackedNBitsRow {
            values: &self.packed[start..start + row_bytes],
            scales: &self.scales[feature * self.k_blocks..(feature + 1) * self.k_blocks],
            zero_points: self
                .zero_points
                .as_ref()
                .map(|v| &v[feature * self.zp_row_bytes..(feature + 1) * self.zp_row_bytes]),
            layout: self.layout,
        }
    }
    fn value(&self, feature: usize, depth: usize) -> f32 {
        let row = self.packed_row(feature);
        match &self.group_indices {
            None => row.dequantized_value(depth),
            Some(groups) => {
                let group = groups[depth] as usize;
                let bit = (depth % self.layout.block_size) * self.layout.bits;
                let byte = row.values
                    [(depth / self.layout.block_size) * self.layout.packed_block_size() + bit / 8];
                let quant = (byte >> (bit % 8)) & self.layout.mask();
                (quant as f32 - self.layout.zero_point(row.zero_points, group) as f32)
                    * row.scales[group]
            }
        }
    }
    fn decode_row(&self, feature: usize, output: &mut [f32]) {
        if self.group_indices.is_none() {
            let row = self.packed_row(feature);
            dequantize_nbits_row(
                row.values,
                row.scales,
                row.zero_points,
                output,
                self.layout.bits,
                self.layout.block_size,
            );
        } else {
            for (depth, value) in output.iter_mut().enumerate() {
                *value = self.value(feature, depth);
            }
        }
    }
}

/// Dequantize one packed output row using ORT's LSB-first affine NBits layout.
///
/// `scales` contains one value per K block. `zero_points`, when present,
/// contains those block zero points packed with the same bit width.
pub(super) fn dequantize_nbits_row(
    packed: &[u8],
    scales: &[f32],
    zero_points: Option<&[u8]>,
    output: &mut [f32],
    bits: usize,
    block_size: usize,
) {
    for (depth, value) in output.iter_mut().enumerate() {
        *value = dequantize_nbits_value(packed, scales, zero_points, depth, bits, block_size);
    }
}

#[inline]
fn dequantize_nbits_value(
    packed: &[u8],
    scales: &[f32],
    zero_points: Option<&[u8]>,
    depth: usize,
    bits: usize,
    block_size: usize,
) -> f32 {
    PackedNBitsRow {
        values: packed,
        scales,
        zero_points,
        layout: NBitsLayout { bits, block_size },
    }
    .dequantized_value(depth)
}

mod thread_budget;
pub use thread_budget::*;

#[cfg(test)]
static SPMD_TEST_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

mod decode_pool;
pub use decode_pool::*;

thread_local! {
    /// Per-worker-thread flag marking that the current thread is executing
    /// inside a [`with_decode_pool_scope`] installation. Set on the decode-pool
    /// worker that runs the wrapped forward pass so the inner `with_decode_pool`
    /// calls run inline instead of re-installing.
    static IN_DECODE_POOL: Cell<bool> = const { Cell::new(false) };

    /// Per-thread flag marking that the current thread is running the forward
    /// pass inside a `numa-split` [`with_decode_pool_scope`] installation. Set on
    /// the dispatcher worker that runs the forward so each M=1 projection fans
    /// its output rows out across the per-node sub-pools (see
    /// `parallel_output_rows` and [`crate::decode_numa`]).
    static IN_NUMA_SCOPE: Cell<bool> = const { Cell::new(false) };

    /// Per-thread flag marking that the current thread is running the forward
    /// pass inside a persistent SPMD-pool ([`crate::decode_spmd`])
    /// [`with_decode_pool_scope`] installation, so each M=1 projection fans its
    /// output rows out across the persistent worker set instead of a per-op
    /// Rayon region.
    static IN_SPMD_SCOPE: Cell<bool> = const { Cell::new(false) };

    /// Width the decode pool *would* have had on a thread that deliberately
    /// skipped installing it (see [`with_decode_pool_lazy`]). Zero means no
    /// deferral is in effect. Read by [`parallel_output_rows_repeated`] so the
    /// fan-out routing decision is identical to the installed case.
    static DEFERRED_DECODE_WIDTH: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// Which backend served the last flat fan-out issued *on this thread*.
    ///
    /// `None` until one is issued, and `None` again for a call that never
    /// reached [`crate::task_runtime::for_each_range`] at all -- a NUMA or SPMD
    /// dispatch, a partition that declined to split, or a route to the wide
    /// Rayon pool. Thread-local rather than global because the point of it is
    /// attribution: [`crate::task_runtime::testing::counters`] is process-wide
    /// on purpose, so a test reading a delta across its own call cannot tell
    /// its dispatch from a concurrent test's.
    static FLAT_FAN_OUT_TEST_BACKEND: Cell<Option<crate::task_runtime::Backend>> =
        const { Cell::new(None) };
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DotKernel {
    // On aarch64 the SIMD `Neon` kernel is baseline and always selected, so the
    // runtime `Scalar` variant is never constructed in library code there (it
    // still backs the parity tests and the dispatcher reference). Allow it to
    // avoid a dead-code error under `-D warnings` on aarch64.
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    Scalar,
    /// AVX2, 256-bit, **no** VNNI. Exact `u8 x i8` int8 dot for the huge
    /// installed base of AVX2 CPUs without VNNI (Haswell/Broadwell/Skylake/
    /// Cascade-Lake client, all AMD Zen1/Zen2, most pre-Ice-Lake cloud
    /// instances). Consumes the natural (non-deinterleaved) activation layout —
    /// it MUST NOT be routed into the VNNI int4-direct path.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    /// ARM NEON / AdvSIMD exact `u8 x i8` int8 dot for aarch64. NEON is the
    /// baseline ISA on aarch64, so this is selected unconditionally on ARM
    /// (Apple Silicon, AWS Graviton, Ampere, Windows-on-ARM) to replace the slow
    /// scalar fallback. It consumes the natural (non-deinterleaved) activation
    /// layout and takes the int8 route — it MUST NOT enter the VNNI int4-direct
    /// path. The kernel uses a widen-`vmlal` baseline (stable, always-available
    /// AdvSIMD) that is bit-exact vs scalar.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// ARMv8.2-A dot-product int4 decode kernel. This consumes signed int8
    /// activations and signed int4 weights (`q - 8`), so it uses signed `sdot`
    /// via inline asm rather than the unavailable mixed unsigned/signed
    /// dot-product intrinsic.
    #[cfg(target_arch = "aarch64")]
    NeonDot,
}

/// The best `DotKernel` this host can actually execute, resolved once.
///
/// [`selected_dot_kernel`] does the CPUID probing; this caches it so
/// [`DotKernel::clamped_to_host`] costs one relaxed load per dot instead of a
/// feature-detection call per dot.
fn host_dot_kernel() -> DotKernel {
    static HOST: OnceLock<DotKernel> = OnceLock::new();
    *HOST.get_or_init(selected_dot_kernel)
}

/// Bitmask of the `DotKernel`s whose ISA this host implements, resolved once.
fn host_dot_kernel_mask() -> u8 {
    static MASK: OnceLock<u8> = OnceLock::new();
    *MASK.get_or_init(|| {
        let mut mask = DotKernel::Scalar.bit();
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                mask |= DotKernel::Avx2.bit();
                if crate::isa::avx_vnni() {
                    mask |= DotKernel::AvxVnni.bit();
                }
                if crate::isa::avx512_vnni() {
                    mask |= DotKernel::Avx512Vnni.bit();
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            // AdvSIMD is baseline on aarch64 and `dot_u8_i8_neon` uses only
            // baseline intrinsics, so both NEON variants are always runnable;
            // `dotprod` selects between them for throughput, not for safety.
            mask |= DotKernel::Neon.bit() | DotKernel::NeonDot.bit();
        }
        mask
    })
}

impl DotKernel {
    /// One-hot tag used by [`host_dot_kernel_mask`].
    fn bit(self) -> u8 {
        match self {
            DotKernel::Scalar => 1 << 0,
            #[cfg(target_arch = "x86_64")]
            DotKernel::Avx2 => 1 << 1,
            #[cfg(target_arch = "x86_64")]
            DotKernel::AvxVnni => 1 << 2,
            #[cfg(target_arch = "x86_64")]
            DotKernel::Avx512Vnni => 1 << 3,
            #[cfg(target_arch = "aarch64")]
            DotKernel::Neon => 1 << 1,
            #[cfg(target_arch = "aarch64")]
            DotKernel::NeonDot => 1 << 2,
        }
    }

    /// Whether this host implements every instruction this kernel issues.
    ///
    /// Membership is tested per kernel rather than by ranking the ladder,
    /// because the x86 ISA ladder is **not** a total order: Ice Lake and Cooper
    /// Lake server parts ship AVX512-VNNI (EVEX `vpdpbusd`) with **no**
    /// AVX-VNNI (the VEX encoding), so "supports the stronger kernel" does not
    /// imply "supports the weaker one". A rank comparison would keep an
    /// `AvxVnni` request on such a host and fault.
    fn is_runnable_here(self) -> bool {
        host_dot_kernel_mask() & self.bit() != 0
    }

    /// Degrade a requested kernel to one this host can actually run.
    ///
    /// The `unsafe fn`s behind [`dot_u8_i8`] carry `#[target_feature]` for
    /// AVX2/AVX-VNNI/AVX-512-VNNI and are called on the strength of the
    /// `DotKernel` value alone. Producing that value from anywhere other than
    /// [`selected_dot_kernel`] -- a test, a future env override, a plumbed-through
    /// field that outlives a process migration -- would execute an instruction
    /// the CPU may not implement, i.e. `SIGILL`, from safe code. Rather than rely
    /// on every present and future caller having probed CPUID first, the
    /// dispatcher clamps: a request this host cannot run is answered by the
    /// host's own best kernel.
    ///
    /// Every kernel in the ladder is bit-exact against [`dot_u8_i8_scalar`]
    /// (asserted for all of them by `every_dot_kernel_is_bit_exact_on_this_host`),
    /// so the substitution costs throughput and never accuracy.
    ///
    /// This is deliberately *not* an assertion. Clamping is total, allocation
    /// free and bit-exact, so it is safe to leave enabled in release builds,
    /// where a `debug_assert!` would be compiled out -- restoring the `SIGILL`
    /// exactly where it is least debuggable.
    fn clamped_to_host(self) -> DotKernel {
        if self.is_runnable_here() {
            self
        } else {
            host_dot_kernel()
        }
    }
}

impl DotKernel {
    /// Whether this kernel consumes the VNNI-only *deinterleaved* int4
    /// activation layout and may take the int4-direct decode path. `Scalar`
    /// and `Avx2` use the natural layout / int8 route, so they must NOT enter
    /// that path (a wrong classification silently corrupts decode).
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    fn uses_vnni_int4_direct(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            // `is_runnable_here` rather than `clamped_to_host`: the int4-direct
            // route is layout-coupled (the VNNI kernels consume the
            // deinterleaved activation of `deinterleave_activation_int4`, the
            // others natural order), so substituting a different kernel *inside*
            // `int4_dot_row` would silently mis-decode. Refusing the route
            // instead sends an unrunnable request down the int8 path, which
            // builds its own layout and is bit-exact -- a degrade that is
            // correct rather than merely safe.
            matches!(self, DotKernel::AvxVnni | DotKernel::Avx512Vnni) && self.is_runnable_here()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Whether this host kernel can consume the packed int4 weight directly for
    /// M=1 decode. x86 VNNI currently supports only block-32 because its
    /// deinterleaved activation layout is hard-coded at that granularity; the
    /// aarch64 dot-product kernel handles any quantization block that is a
    /// multiple of 32, including the Foundry Qwen3 block-128 graph.
    fn supports_int4_direct(self, block_size: usize, _has_zero_points: bool) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            !_has_zero_points && self.uses_vnni_int4_direct() && block_size == 32
        }
        #[cfg(target_arch = "aarch64")]
        {
            self.uses_kai_sdot_direct(4, block_size)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = block_size;
            false
        }
    }

    fn uses_kai_sdot_direct(self, bits: usize, block_size: usize) -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            matches!(self, DotKernel::NeonDot)
                && matches!(bits, 4 | 8)
                && block_size.is_multiple_of(32)
                && Self::arm64_kai_sdot_direct_enabled()
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = bits;
            let _ = block_size;
            false
        }
    }

    // Keep macOS and iOS on their measured fallback. Other ARM64 targets
    // use KAI when the dot-product feature and block layout permit it.
    #[cfg(target_arch = "aarch64")]
    const fn arm64_kai_sdot_direct_enabled() -> bool {
        !cfg!(any(target_os = "macos", target_os = "ios"))
    }
}

fn selected_dot_kernel() -> DotKernel {
    use DotKernel::*;
    // Keep the order explicit. AVX2 without VNNI consumes natural activation
    // rows. AArch64 always has the baseline widening NEON implementation.
    const KERNELS: &[DotKernel] = &[
        #[cfg(target_arch = "x86_64")]
        Avx512Vnni,
        #[cfg(target_arch = "x86_64")]
        AvxVnni,
        #[cfg(target_arch = "x86_64")]
        Avx2,
        #[cfg(target_arch = "aarch64")]
        NeonDot,
        #[cfg(target_arch = "aarch64")]
        Neon,
        #[cfg(not(target_arch = "aarch64"))]
        Scalar,
    ];
    *nxrt_ep_api::registry::select_kernel(KERNELS, |kind| match kind {
        #[cfg(target_arch = "x86_64")]
        Avx512Vnni => crate::isa::avx512_vnni(),
        #[cfg(target_arch = "x86_64")]
        AvxVnni => crate::isa::avx_vnni(),
        #[cfg(target_arch = "x86_64")]
        Avx2 => std::arch::is_x86_feature_detected!("avx2"),
        #[cfg(target_arch = "aarch64")]
        NeonDot => std::arch::is_aarch64_feature_detected!("dotprod"),
        #[cfg(target_arch = "aarch64")]
        Neon => true,
        Scalar => true,
    })
    .expect("the target baseline dot implementation must be registered")
    .implementation
}

/// Symmetric int8 activation quantization, per K-block, matching ORT/MLAS's
/// `QuantizeARow_CompInt8`: each `block_size`-wide block gets its own
/// `scale = max_abs_block / 127` and round-to-nearest int8 codes. A single
/// per-row scale (the previous scheme) let one outlier block inflate the scale
/// for the whole row, roughly doubling the CompInt8 error versus ORT; per-block
/// scaling closes that gap. Returns the padded int8 activations and one scale
/// per block (`padded_k / block_size` entries).
fn quantize_activation_signed(
    activation: &[f32],
    padded_k: usize,
    block_size: usize,
) -> (Vec<i8>, Vec<f32>) {
    let k_blocks = padded_k / block_size;
    let mut quantized = vec![0i8; padded_k];
    let mut scales = vec![0.0f32; k_blocks];
    for (block, (out_block, scale)) in quantized
        .chunks_mut(block_size)
        .zip(scales.iter_mut())
        .enumerate()
    {
        let start = block * block_size;
        let real_end = (start + block_size).min(activation.len());
        if real_end <= start {
            continue;
        }
        let src = &activation[start..real_end];
        *scale = crate::kernels::simd_quant::quantize_block_i8(src, &mut out_block[..src.len()]);
    }
    (quantized, scales)
}

fn int4_matmul_m1(
    activation: &[f32],
    weight: &PackedInt4Weight,
    result: &mut [f32],
    k: usize,
    n: usize,
    block_size: usize,
    dot_kernel: DotKernel,
) {
    debug_assert!(block_size.is_multiple_of(32));
    #[cfg(target_arch = "x86_64")]
    debug_assert!(!dot_kernel.uses_vnni_int4_direct() || block_size == 32);
    let packed_block_size = block_size / 2;
    let k_blocks = k.div_ceil(block_size);
    let padded_k = k_blocks * block_size;
    debug_assert_eq!(activation.len(), k);
    debug_assert_eq!(weight.values.len(), n * k_blocks * packed_block_size);
    debug_assert_eq!(weight.scales.len(), n * k_blocks);
    debug_assert_eq!(result.len(), n);

    let (activation, activation_scales) =
        quantize_activation_signed(activation, padded_k, block_size);
    // The SIMD int4 kernels consume a deinterleaved activation layout (evens
    // then odds per 32-block) so they can skip the per-block nibble
    // deinterleave; the scalar reference keeps natural order. Deinterleave once
    // here, amortized over all N output rows.
    #[cfg(target_arch = "x86_64")]
    let use_simd = dot_kernel.uses_vnni_int4_direct();
    #[cfg(not(target_arch = "x86_64"))]
    let use_simd = false;
    let deinterleaved;
    let activation: &[i8] = if use_simd {
        deinterleaved = deinterleave_activation_int4(&activation);
        &deinterleaved
    } else {
        &activation
    };
    // The int4 zero-point correction is `8 * sum(activation)` per K-block, which
    // depends only on the (deinterleaved) activation — it is identical for every
    // one of the N output columns. The AVX-512 VNNI kernel used to recompute it
    // per column via a second `vpdpbusd` against all-ones (doubling the VNNI-port
    // work in the hot loop). Precompute it once here (already `<< 3`) in the exact
    // per-lane `vpdpbusd(ones, act)` layout so the kernel just loads and subtracts,
    // keeping the integer result bit-identical while halving the hot-loop dpbusd
    // count. Only the AVX-512 kernel consumes it; other kernels ignore the slice.
    #[cfg(target_arch = "x86_64")]
    let precompute_act_sums = matches!(dot_kernel, DotKernel::Avx512Vnni);
    #[cfg(not(target_arch = "x86_64"))]
    let precompute_act_sums = false;
    let act_sum8: Vec<i32> = if precompute_act_sums {
        activation_block_sums8(activation, k_blocks)
    } else {
        Vec::new()
    };
    #[cfg(test)]
    INT4_DIRECT_M1_TEST_CALLS.fetch_add(1, Ordering::Relaxed);
    let compute = |output_start: usize, outputs: &mut [f32]| {
        for (offset, output) in outputs.iter_mut().enumerate() {
            let output_index = output_start + offset;
            let packed_start = output_index * k_blocks * packed_block_size;
            let packed_end = packed_start + k_blocks * packed_block_size;
            let scale_start = output_index * k_blocks;
            let scale_end = scale_start + k_blocks;
            *output = int4_dot_row(
                activation,
                &weight.values[packed_start..packed_end],
                &weight.scales[scale_start..scale_end],
                &activation_scales,
                &act_sum8,
                block_size,
                dot_kernel,
            );
        }
    };

    parallel_output_rows(result, padded_k, compute);
}

mod packing_kai;
use packing_kai::*;

#[cfg(test)]
mod packing_n16;
#[cfg(test)]
use packing_n16::*;

#[allow(clippy::too_many_arguments)]
fn packed_nbits_gemv(
    activation: &[f32],
    weight: &PackedNBitsView<'_>,
    result: &mut [f32],
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
) {
    debug_assert_eq!(activation.len(), k);
    debug_assert_eq!(result.len(), n);
    packed_nbits_output_row(activation, weight, result, k, n, bits, block_size, true);
}

#[allow(clippy::too_many_arguments)]
fn packed_nbits_gemm(
    activations: &[f32],
    weight: &PackedNBitsView<'_>,
    result: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
) {
    debug_assert_eq!(activations.len(), m * k);
    debug_assert_eq!(result.len(), m * n);
    let parallel_columns = m < rayon::current_num_threads() && output_chunk_len(n, k) < n;
    result
        .par_chunks_mut(n)
        .zip(activations.par_chunks_exact(k))
        .for_each(|(output, activation)| {
            packed_nbits_output_row(
                activation,
                weight,
                output,
                k,
                n,
                bits,
                block_size,
                parallel_columns,
            );
        });
}

#[allow(clippy::too_many_arguments)]
fn packed_nbits_output_row(
    activation: &[f32],
    weight: &PackedNBitsView<'_>,
    result: &mut [f32],
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
    parallel: bool,
) {
    let layout = NBitsLayout { bits, block_size };
    let block_count = k.div_ceil(block_size);
    debug_assert_eq!(
        weight.values.len(),
        n * block_count * layout.packed_block_size()
    );
    debug_assert_eq!(weight.scales.len(), n * block_count);
    debug_assert_eq!(result.len(), n);
    let compute = |output_start: usize, outputs: &mut [f32]| {
        for (offset, output) in outputs.iter_mut().enumerate() {
            let weight_row = weight.row(output_start + offset, block_count, layout);
            let mut sum = 0.0f32;
            for block_index in 0..block_count {
                let block = weight_row.block(block_index);
                let depth_start = block_index * block_size;
                let valid = k.saturating_sub(depth_start).min(block_size);
                let values_per_byte = layout.values_per_byte();
                for (byte_index, &packed_values) in block.values.iter().enumerate() {
                    let within_start = byte_index * values_per_byte;
                    let packed_count = valid.saturating_sub(within_start).min(values_per_byte);
                    for packed_index in 0..packed_count {
                        sum += activation[depth_start + within_start + packed_index]
                            * block.dequantized_packed_value(packed_values, packed_index);
                    }
                }
            }
            *output = sum;
        }
    };
    if parallel {
        parallel_output_rows(result, k, compute);
    } else {
        compute(0, result);
    }
}

mod borrowed;
use borrowed::*;

mod affine_blocks;
use affine_blocks::*;

mod int4_dot;
use int4_dot::*;

/// Symmetric int8 activation quantization for the int4→int8 dequantized weight
/// path, stored offset by 128 (unsigned) so a VNNI `u8×i8` dot can run, with one
/// `scale = max_abs_block / 127` per K-block (see [`quantize_activation_signed`]
/// for why per-block scaling matches ORT's CompInt8 accuracy). Returns the
/// padded u8 activations and one scale per block (`padded_k / block_size`).
fn quantize_activation(
    activation: &[f32],
    padded_k: usize,
    block_size: usize,
) -> (Vec<u8>, Vec<f32>) {
    let k_blocks = padded_k / block_size;
    let mut quantized = vec![128u8; padded_k];
    let mut scales = vec![0.0f32; k_blocks];
    for (block, (out_block, scale)) in quantized
        .chunks_mut(block_size)
        .zip(scales.iter_mut())
        .enumerate()
    {
        let start = block * block_size;
        let real_end = (start + block_size).min(activation.len());
        if real_end <= start {
            continue;
        }
        let src = &activation[start..real_end];
        *scale =
            crate::kernels::simd_quant::quantize_block_u8_offset(src, &mut out_block[..src.len()]);
    }
    (quantized, scales)
}

/// Rows the packed-nibble route serves before the expanded-`i8` prefill path
/// takes over.
///
/// The nibble kernel re-quantizes and deinterleaves the activation per row and
/// re-reads the whole weight per row -- it is a GEMV repeated, with no `B`
/// reuse. That is the right trade exactly while the weight stream dominates,
/// which is decode and the short prefills that follow it; past that the
/// expanded-`i8` path's packing amortizes and AMX/VNNI blocking becomes
/// available.
/// Largest `m` the packed-nibble route serves.
///
/// Every `m` up to and including this one was measured a win against the
/// expanded-`i8` route it replaces (~2x at `m = 1..64`, `qwen3_8b_square`,
/// `block_size = 32`, 8 threads); past it there is no measurement, so the gate
/// is the largest `m` with evidence rather than a modelled crossover. The
/// driver parallelizes over rows without weight reuse, so a real prefill
/// geometry wants a blocked kernel rather than a wider gate here.
const INT4_NIBBLE_MAX_ROWS: usize = 64;

/// Which int4 `accuracy_level = 4` route a call took. Test-only: the counters
/// exist so a route can be asserted rather than inferred from a timing.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Int4Route {
    /// The packed-nibble AVX2 kernel, 0.5 B/weight.
    PackedNibble,
    /// `prepack_int8_weight` + `int8_matmul`, 1 B/weight.
    ExpandedInt8,
}

#[cfg(test)]
thread_local! {
    static INT4_ROUTES: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
fn record_int4_route(route: Int4Route) {
    INT4_ROUTES.with(|routes| {
        let (nibble, int8) = routes.get();
        routes.set(match route {
            Int4Route::PackedNibble => (nibble + 1, int8),
            Int4Route::ExpandedInt8 => (nibble, int8 + 1),
        });
    });
}

#[cfg(not(test))]
#[inline(always)]
fn record_int4_route(_route: Int4Route) {}

#[cfg(not(test))]
#[derive(Clone, Copy)]
pub(crate) enum Int4Route {
    PackedNibble,
    ExpandedInt8,
}

/// `(packed nibble, expanded int8)` route counts since [`reset_int4_routes`].
#[cfg(test)]
pub(crate) fn int4_routes() -> (usize, usize) {
    INT4_ROUTES.with(|routes| routes.get())
}

#[cfg(test)]
pub(crate) fn reset_int4_routes() {
    INT4_ROUTES.with(|routes| routes.set((0, 0)));
}

mod integer_gemv;
use integer_gemv::*;

/// Intel AMX INT8 tile GEMM fast path for int4 `MatMulNBits` **prefill** (M > 1).
///
/// Decode (`M == 1`) is a GEMV and AMX (which multiplies 16-row A tiles) cannot
/// help it, so this is scoped to prefill. It reproduces the exact `int8_row`
/// arithmetic — per-K-block `u8 x i8` dot, the `- 128 * block_sum` unsigned->
/// signed correction, and the per-block `f32` scale accumulation — but computes
/// each 16xN x block int8 dot with an AMX `tdpbusd` (exact `u8 x i8 -> i32`
/// tile MAC, no saturating intermediate) instead of a scalar/VNNI reduction.
/// Because `tdpbusd` accumulates in i32 with no rounding and the f32 scaling is
/// applied in the same block order as the scalar reference, the result is
/// **bit-identical** to `int8_matmul`'s `DotKernel::Scalar` path.
///
/// Everything is gated on runtime AMX detection ([`crate::isa::amx_int8`]) and a
/// worthwhile `M` ([`AMX_PREFILL_MIN_M`]); non-AMX hosts, decode, and other
/// accuracy levels never reach here and are byte-for-byte unaffected.
#[cfg(target_arch = "x86_64")]
mod amx {
    use std::arch::asm;

    use rayon::prelude::*;

    use super::{Int8Weight, quantize_activation};

    /// Minimum prefill `M` before the AMX tile GEMM is worth its fixed setup
    /// (tile config + one-time VNNI4 weight repack). AMX consumes A in 16-row
    /// tiles, so below one full tile there is no tile to fill; the existing
    /// VNNI/scalar prefill path handles `M < AMX_PREFILL_MIN_M`. Tunable.
    pub(super) const AMX_PREFILL_MIN_M: usize = 16;

    /// Tile shapes for a `ksub`-wide K sub-tile (`ksub` is the bytes of K
    /// consumed per `tdpbusd`, `<= 64` and a multiple of 4): tmm0 = C (16 x 16
    /// i32), tmm1 = A (16 rows x `ksub` u8), tmm2 = B (VNNI4, `ksub / 4` rows x
    /// 64 bytes).
    fn tile_config(ksub: usize) -> crate::amx::TileConfig {
        crate::amx::TileConfig::new()
            .tile(0, 16, 64)
            .tile(1, 16, ksub)
            .tile(2, ksub / 4, 64)
    }

    /// Whether a `block_size` maps cleanly onto AMX K sub-tiles: K per
    /// `tdpbusd` is `min(block_size, 64)` and must be a positive multiple of 4,
    /// and a `> 64` block must be a whole number of 64-wide sub-tiles. Every
    /// spec-legal power-of-two `MatMulNBits` block size (16/32/64/128/256/...)
    /// qualifies; the guard keeps any exotic size on the scalar/VNNI path.
    pub(super) fn amx_block_size_supported(block_size: usize) -> bool {
        let ksub = block_size.min(64);
        ksub >= 4 && ksub.is_multiple_of(4) && block_size.is_multiple_of(ksub)
    }

    /// One K-block of the tile GEMM for a fixed 16-row A tile and 16-column B
    /// tile: zero the C accumulator, run `steps` `tdpbusd`s over the block's K
    /// (advancing the A and B pointers between sub-tiles), and store the i32
    /// result into `c_buf` (16x16, row stride 64 bytes).
    ///
    /// # Safety
    /// - AMX must be available and `ldtilecfg` already loaded for `(16, ksub)`
    ///   tiles on this thread.
    /// - `a_ptr` must address at least 16 rows at stride `a_stride`, each with
    ///   `steps * ksub` valid bytes from `a_ptr`; `b_ptr` likewise `steps`
    ///   contiguous VNNI4 sub-tiles; `c_buf` must hold 256 `i32`s.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn amx_block(
        a_ptr: *const u8,
        a_stride: u64,
        a_advance: u64,
        b_ptr: *const i8,
        b_advance: u64,
        steps: u64,
        c_buf: *mut i32,
    ) {
        // SAFETY: caller guarantees the tile config and buffer extents; the tmm
        // registers are the only AMX state touched and are marked clobbered.
        unsafe {
            asm!(
                "tilezero tmm0",
                "2:",
                "tileloadd tmm1, [{a} + {a_stride}]",
                "tileloadd tmm2, [{b} + {b_stride}]",
                "tdpbusd tmm0, tmm1, tmm2",
                "add {a}, {a_advance}",
                "add {b}, {b_advance}",
                "dec {steps}",
                "jnz 2b",
                "tilestored [{c} + {c_stride}], tmm0",
                a = inout(reg) a_ptr => _,
                b = inout(reg) b_ptr => _,
                steps = inout(reg) steps => _,
                a_stride = in(reg) a_stride,
                b_stride = in(reg) 64u64,
                a_advance = in(reg) a_advance,
                b_advance = in(reg) b_advance,
                c = in(reg) c_buf,
                c_stride = in(reg) 64u64,
                out("tmm0") _,
                out("tmm1") _,
                out("tmm2") _,
                options(nostack),
            );
        }
    }

    /// Repack the whole int8 weight `[N, padded_k]` into the AMX B-tile "VNNI4"
    /// layout, padding `N` up to a multiple of 16 with zero columns.
    ///
    /// For output column `n` and K index `k`, `weight.values[n * padded_k + k]`
    /// lands at `packed[n_tile * n_tile_stride + (k/4) * 64 + (n%16) * 4 + k%4]`,
    /// where `n_tile = n / 16`. A B sub-tile for `(n_tile, k0)` is then the
    /// contiguous 64-byte-per-row block at `n_tile * n_tile_stride + (k0/4)*64`.
    fn pack_b_vnni4(weight: &Int8Weight, n: usize, padded_k: usize) -> Vec<i8> {
        let n_tiles = n.div_ceil(16);
        let n_tile_stride = (padded_k / 4) * 64;
        let mut packed = vec![0i8; n_tiles * n_tile_stride];
        for col in 0..n {
            let n_tile = col / 16;
            let nn = col % 16;
            let src = &weight.values[col * padded_k..(col + 1) * padded_k];
            let base = n_tile * n_tile_stride + nn * 4;
            for (k, &value) in src.iter().enumerate() {
                packed[base + (k / 4) * 64 + (k % 4)] = value;
            }
        }
        packed
    }

    /// AMX INT8 tile GEMM for int4 `MatMulNBits` prefill; bit-identical to
    /// [`super::int8_matmul`]'s scalar path (see the module doc comment).
    ///
    /// `result` is the row-major `[M, N]` output; `activations` is `[M, K]`
    /// f32. Parallelism is over 16-row M-tiles (each writes a disjoint,
    /// contiguous slice of `result`), which keeps the shared VNNI4 weight repack
    /// one-time and avoids any cross-thread output aliasing.
    pub(super) fn int8_matmul_amx(
        activations: &[f32],
        weight: &Int8Weight,
        result: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        block_size: usize,
    ) {
        let k_blocks = k.div_ceil(block_size);
        let padded_k = k_blocks * block_size;
        debug_assert_eq!(result.len(), m * n);
        debug_assert_eq!(weight.values.len(), n * padded_k);
        debug_assert_eq!(weight.scales.len(), n * k_blocks);
        debug_assert_eq!(weight.block_sums.len(), n * k_blocks);

        let ksub = block_size.min(64);
        let steps = (block_size / ksub) as u64;
        let a_advance = ksub as u64;
        let b_advance = (ksub / 4 * 64) as u64;
        let n_tiles = n.div_ceil(16);
        let n_tile_stride = (padded_k / 4) * 64;

        // One-time VNNI4 repack of the weight, shared read-only by every worker.
        let b_packed = pack_b_vnni4(weight, n, padded_k);

        // Process 16 output rows per parallel task. `par_chunks_mut(16 * n)`
        // yields contiguous, disjoint row bands (last band may be short), so no
        // unsafe aliasing is needed and each task owns its output rows.
        result.par_chunks_mut(16 * n).enumerate().for_each_init(
            || crate::trace::worker_span("MatMulNBits.prefill_tiles"),
            |_span, (m_tile, out_rows)| {
                let m0 = m_tile * 16;
                let mr = out_rows.len() / n; // valid rows in this band (<= 16)

                // Quantize this band's activations into a 16-row-padded buffer so
                // A tiles always load 16 whole rows (padding rows read as 128 =
                // signed 0 and are never written back).
                let mut act = vec![128u8; 16 * padded_k];
                let mut act_scales = vec![0.0f32; 16 * k_blocks];
                for row in 0..mr {
                    let (q, s) = quantize_activation(
                        &activations[(m0 + row) * k..(m0 + row + 1) * k],
                        padded_k,
                        block_size,
                    );
                    act[row * padded_k..(row + 1) * padded_k].copy_from_slice(&q);
                    act_scales[row * k_blocks..(row + 1) * k_blocks].copy_from_slice(&s);
                }

                // Workers run this closure without nesting tile users, so the
                // session is free; dropping it releases the tiles.
                let mut tiles = crate::amx::TileSession::new().expect(
                    "AMX was detected before dispatch and no other tile session is live on a MatMulNBits prefill worker; a nested AMX tile user on this thread is a kernel bug",
                );
                tiles.configure(ksub as u64, || tile_config(ksub));

                let mut c_buf = [0i32; 16 * 16];
                for n_tile in 0..n_tiles {
                    let n0 = n_tile * 16;
                    let nr = (n - n0).min(16);
                    let b_tile_base = n_tile * n_tile_stride;
                    let mut acc = [0.0f32; 16 * 16];
                    for block in 0..k_blocks {
                        let k0 = block * block_size;
                        // SAFETY: `act` holds 16 rows of `padded_k`, `b_packed`
                        // holds this tile's `steps` sub-tiles, `c_buf` is 256
                        // i32; pointers/extents are all in bounds.
                        unsafe {
                            amx_block(
                                act.as_ptr().add(k0),
                                padded_k as u64,
                                a_advance,
                                b_packed.as_ptr().add(b_tile_base + (k0 / 4) * 64),
                                b_advance,
                                steps,
                                c_buf.as_mut_ptr(),
                            );
                        }
                        for i in 0..mr {
                            let activation_scale = act_scales[i * k_blocks + block];
                            for j in 0..nr {
                                let weight_index = (n0 + j) * k_blocks + block;
                                let signed_dot =
                                    c_buf[i * 16 + j] - 128 * weight.block_sums[weight_index];
                                acc[i * 16 + j] += signed_dot as f32
                                    * (activation_scale * weight.scales[weight_index]);
                            }
                        }
                    }
                    for i in 0..mr {
                        for j in 0..nr {
                            out_rows[i * n + n0 + j] = acc[i * 16 + j];
                        }
                    }
                }
                drop(tiles);
            },
        );
    }
}

#[derive(Clone, Copy)]
enum WeightLayout {
    Kn,
    Nk,
}

mod gemv;
use gemv::*;

pub(crate) fn output_chunk_len(n: usize, k: usize) -> usize {
    output_chunk_len_for(effective_fan_out_width(), n, k)
}

/// [`output_chunk_len`] for an executor whose width is known independently of
/// the ambient Rayon pool.
///
/// The Rayon fan-outs partition the pool they are already installed on, so
/// reading the width back out of Rayon is exactly right for them. The persistent
/// SPMD pool is *not* a Rayon pool: it owns its own workers and dispatches
/// through a broadcast barrier, so `rayon::current_num_threads()` describes an
/// unrelated executor. Letting it choose the SPMD grain has two costs, both
/// measured on a 32-vCPU/16-core EPYC 9V74:
///
/// 1. **A silent cliff.** `RAYON_NUM_THREADS=1` made `output_chunk_len` return
///    the whole output, so [`crate::decode_spmd::SpmdDecodePools::dispatch_output_rows`]
///    took its serial short-circuit and ran every projection on the dispatcher
///    thread while 15 SPMD workers sat spinning: 2.82 ms/token to 39.97 ms/token
///    (14.2x) on the `qwen` int4 decode loop, with the pool fully built.
/// 2. **A pool nobody asked for.** `rayon::current_num_threads()` *builds* the
///    global pool, so a decode that never touches Rayon still paid for
///    `available_parallelism()` worth of threads: 49 process threads for a
///    16-core budget (15 SPMD workers plus 32 global Rayon workers plus main).
///
/// Sizing the SPMD grain from `total_workers` fixes both: the partition matches
/// the executor that will actually run it, and the decode path stops
/// constructing a Rayon pool it never dispatches to.
pub(crate) fn output_chunk_len_for(threads: usize, n: usize, k: usize) -> usize {
    let total_work = n.saturating_mul(k);
    // Small projections amortize Rayon well on one socket, but dispatching each
    // one across a larger pool costs more than its GEMV on the dual-socket host.
    let work_per_thread = if threads <= MANY_THREAD_CUTOFF {
        MIN_PARALLEL_DOT_PRODUCTS_PER_THREAD
    } else {
        MANY_THREAD_DOT_PRODUCTS_PER_THREAD
    };
    if threads <= 1 || total_work < threads.saturating_mul(work_per_thread) {
        return n.max(1);
    }
    let max_tasks = if threads <= MANY_THREAD_CUTOFF {
        threads.saturating_mul(2)
    } else {
        threads
    };
    let tasks = total_work
        .div_ceil(MIN_PARALLEL_DOT_PRODUCTS_PER_TASK)
        .min(max_tasks)
        .min(n);
    if tasks < 2 {
        return n.max(1);
    }
    n.div_ceil(tasks).max(MIN_OUTPUTS_PER_TASK).min(n)
}

fn optional_input<'v, 'd>(
    inputs: &'v [TensorView<'d>],
    index: usize,
) -> Option<&'v TensorView<'d>> {
    inputs.get(index).filter(|input| !input.is_absent())
}

fn required_positive_attr(node: &Node, name: &str) -> Result<usize> {
    let value = optional_int_attr(node, name)?
        .ok_or_else(|| error(format!("missing required integer attribute '{name}'")))?;
    if value <= 0 {
        return Err(error(format!(
            "attribute '{name}' must be positive, got {value}"
        )));
    }
    Ok(value as usize)
}

fn optional_int_attr(node: &Node, name: &str) -> Result<Option<i64>> {
    match node.attr(name) {
        Some(attribute) => attribute
            .as_int()
            .map(Some)
            .ok_or_else(|| error(format!("attribute '{name}' must be an integer"))),
        None => Ok(None),
    }
}

fn require_dtype(name: &str, got: DataType, expected: DataType) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have dtype {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn require_float_compute_dtype(name: &str, got: DataType) -> Result<()> {
    if !matches!(
        got,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return Err(error(format!(
            "{name} must have dtype Float32, Float16, or BFloat16, got {got:?}"
        )));
    }
    Ok(())
}

/// Preserve the original f32 materialization path exactly; lower-precision
/// tensors reuse the shared scalar, cross-architecture widening machinery.
fn to_dense_compute_f32(view: &TensorView) -> Result<Vec<f32>> {
    match view.dtype {
        DataType::Float32 => to_dense_f32(view),
        DataType::Float16 | DataType::BFloat16 => {
            Ok(to_dense_f32_widen("MatMulNBits", view)?.into_owned())
        }
        other => Err(error(format!(
            "compute input must have dtype Float32, Float16, or BFloat16, got {other:?}"
        ))),
    }
}

/// Preserve the original f32 writer exactly; f16/bf16 outputs reuse the shared
/// narrowing path, which has portable scalar conversion on every processor.
fn write_compute_f32(out: &mut TensorMut, data: &[f32]) -> Result<()> {
    match out.dtype {
        DataType::Float32 => write_dense_f32(out, data),
        DataType::Float16 | DataType::BFloat16 => write_dense_f32_narrow("MatMulNBits", out, data),
        other => Err(error(format!(
            "Y must have dtype Float32, Float16, or BFloat16, got {other:?}"
        ))),
    }
}

fn require_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have shape {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn require_flat_or_matrix_shape(
    name: &str,
    got: &[usize],
    rows: usize,
    columns: usize,
) -> Result<()> {
    if got != [rows * columns] && got != [rows, columns] {
        return Err(error(format!(
            "{name} must have shape [{}] or [{rows}, {columns}], got {got:?}",
            rows * columns
        )));
    }
    Ok(())
}

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("MatMulNBits: {}", message.into()))
}

#[cfg(test)]
mod tests;
