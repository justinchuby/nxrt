use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum F16GemvVariant {
    General,
    DownProjection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct F16GemvSelection {
    pub(super) variant: F16GemvVariant,
    pub(super) reason: &'static str,
}

/// Choose the fp16 int4 GEMV variant by **structural shape class + capability**,
/// never by a specific model's dimensions.
///
/// The specialized `DownProjection` tiling stages the entire activation in
/// shared memory once and reuses it across the 8 columns of a CTA while the full
/// 256-thread block cooperatively reduces along `K`. That wins on the
/// **tall-skinny** class — a `K > N` GEMV (reduction depth exceeds output width,
/// e.g. an MLP down-projection or attention output-projection) — where the long
/// reduction benefits from block-parallel accumulation and each thread reuses
/// its register-held activation block across the CTA's columns. It is only
/// *correct* under the tiling's
/// hard constraints, all derived from the kernel body:
///
/// * `scales_fp16` and 4-bit weights (this fp16 GEMV path is always 4-bit),
/// * no explicit zero-points (the specialized half2/down kernels encode zp=8),
/// * `block_size == 32` and `K % 32 == 0` (full K-blocks; the kernel has no
///   partial-block tail).
///
/// Every other shape (wide `N >= K` projections, non-block-32, non-multiple-of-32
/// `K`) falls back to the general per-warp GEMV. Selection is thus generic across
/// models: any architecture's down/output projection that fits the class is
/// accelerated, and nothing keys on a magic `K`/`N`.
pub(super) fn select_f16_gemv_variant(
    k: usize,
    n: usize,
    block_size: usize,
    scales_fp16: bool,
    has_zero_points: bool,
) -> F16GemvSelection {
    let down_eligible = !has_zero_points
        && scales_fp16
        && block_size == GEMV_F16_DOWN_BLOCK_SIZE
        && k.is_multiple_of(GEMV_F16_DOWN_BLOCK_SIZE)
        && k > n;
    if down_eligible {
        F16GemvSelection {
            variant: F16GemvVariant::DownProjection,
            reason: "variant=down_projection;class=tall_skinny(K>N);block_size=32;\
                     scales=fp16;K%32==0",
        }
    } else {
        F16GemvSelection {
            variant: F16GemvVariant::General,
            reason: if has_zero_points {
                "variant=general;zero_points=explicit;down_projection requires symmetric zp=8"
            } else {
                "variant=general;class=not(tall_skinny K>N & block_size=32 & \
                 scales=fp16 & K%32==0)"
            },
        }
    }
}

/// Per-SM CTA target used to size the down-projection launch. The tuned down
/// kernel is register-limited to ~6 resident CTAs/SM on sm_90, so `SM_count * 6`
/// is roughly one wave. This latency-bound M=1 GEMV keeps improving past one
/// wave — more resident CTAs hide the dependent global-load latency — so we aim
/// for ~2 waves. Measured on Qwen2.5-7B down (K=18944, N=3584) on an H200 (132
/// SMs): 8 cols/CTA = 448 CTAs (~0.57 waves) = 301.9 tok/s; 4 cols = 896
/// (~1.1 waves) = 305.8; 2 cols = 1792 (~2.3 waves) = 308.5 (+2.2%); 1 col =
/// 3584 (~4.5 waves) fell back to ~302 as 8x activation re-reads and CTA
/// oversubscription cancelled the occupancy gain. So 2 waves is the sweet spot
/// and `COLS` is floored at 2.
pub(super) const DOWN_FILL_CTAS_PER_SM: usize = 12;

/// Pick the down-projection columns-per-CTA (8, 4, or 2) and matching kernel
/// entry to fill the multiprocessors. The base 8-column launch emits `ceil(N/8)`
/// CTAs; on tall-skinny down/output projections `N` is small, so a many-SM
/// device is left grid-starved (well under one wave) on this latency-bound M=1
/// GEMV. Halving the columns-per-CTA doubles the grid with bit-identical
/// numerics (each column is still reduced entirely within one CTA in the same
/// order). We keep the largest `COLS` whose grid already meets the ~2-wave
/// per-SM CTA target, so wide down projections retain the cheaper 8-column
/// launch while narrow ones split just enough to fill; `COLS` never drops below
/// 2 (a 1-column launch over-subscribes and re-reads the activation 8x, erasing
/// the gain). Keys only on `N` and the SM count — no per-model magic — and
/// returns a launch-time constant that is stable across CUDA-graph replays.
pub(super) fn select_down_columns(n: usize, multiprocessor_count: u32) -> (usize, &'static str) {
    let target = (multiprocessor_count.max(1) as usize).saturating_mul(DOWN_FILL_CTAS_PER_SM);
    for (cols, entry) in [
        (GEMV_F16_DOWN_COLUMNS_PER_BLOCK, GEMV_F16_DOWN_ENTRY),
        (4usize, GEMV_F16_DOWN_C4_ENTRY),
    ] {
        if n.div_ceil(cols) >= target {
            return (cols, entry);
        }
    }
    (2usize, GEMV_F16_DOWN_C2_ENTRY)
}

/// Per-SM CTA target for the fp32-activation accuracy_level=4 blockwise GEMV.
/// This is a dependent-global-load latency-bound M=1 GEMV, so — like the
/// down-projection launch — it keeps improving past one wave; aim for ~2 waves
/// of resident CTAs.
pub(super) const ACCURACY4_GEMV_FILL_CTAS_PER_SM: usize = 12;

pub(super) const F16_SYMMETRIC_SPLITK_TARGET_WARPS_PER_SM: usize = 16;

/// Per-SM CTA count at or above which a single-warp block-32 scales-fp16 int4
/// GEMV is considered WELL-OCCUPIED and routed to the lower-register plain entry
/// instead of the prefetch-pipelined one (see [`scales_f16_pipe_well_occupied`]).
/// The pipe kernel's deeper register footprint hides the Long-Scoreboard
/// weight-load latency on grid-starved (warp-capped) projections but only shaves
/// occupancy once the launch already has many resident waves — measured on the
/// qwen3.5-0.8b LM head (N=248320, grid=31040 ≈ 235 CTAs/SM on an H200): the
/// plain entry runs ~85.0 µs vs the pipe entry's ~98.8 µs (-14%), while the
/// grid-starved projections (N=4096, grid=512 ≈ 3.9 CTAs/SM) keep the pipe entry
/// (4.66 vs 4.79 µs). One resident wave of 8-warp CTAs is 8/SM on sm_90; the
/// crossover is far above that, so the threshold is set well clear of it.
pub(super) const GEMV_F16_PIPE_WELL_OCCUPIED_CTAS_PER_SM: usize = 32;

/// Per-SM CTA target for the block!=32 general_bs split-K decode GEMV. The
/// single-warp `general_bs` launch emits one 256-thread (8-warp) CTA per 8
/// output columns, so a projection is grid-starved (leaves SMs idle, starving
/// the latency-bound global loads of in-flight work) when `ceil(N/8)` CTAs is
/// below ~2 waves of resident CTAs. glm-4-9b's medium projections (N=4096) sit
/// at ~0.5 waves single-warp; K_SPLIT=2 doubles the grid to ~1 wave. The fused
/// gate_up (N~27k) is already >3 waves and stays single-warp.
pub(super) const GENERAL_BS_SPLITK_TARGET_CTAS_PER_SM: usize = 16;

/// Whether the block!=32 int4 decode GEMV should take the split-K entry
/// ([`GEMV_F16_GENERAL_BS_SPLITK_ENTRY`]) instead of the single-warp
/// [`GEMV_F16_GENERAL_BS_ENTRY`]. Enabled only for grid-starved int4
/// projections so the well-occupied wide GEMVs (fused gate_up) keep the
/// single-warp path. `NXRT_GENERAL_SPLITK=0|1` forces off/on for A/B
/// measurement; unset uses the device-derived heuristic.
pub(super) fn use_general_bs_splitk(
    k: usize,
    n: usize,
    bits: usize,
    multiprocessor_count: u32,
) -> bool {
    if let Some(forced) = general_bs_splitk_override() {
        return forced;
    }
    let single_warp_ctas = n.div_ceil((GEMV_F16_LARGE_THREADS / 32) as usize);
    bits == 4
        && k >= 512
        // Split-K needs >= K_SPLIT warps/block; the small-shape path uses only
        // 64 threads (2 warps) < K_SPLIT, so restrict to the 256-thread large
        // path (matches the block-32 split-K gating).
        && !(n <= GEMV_F16_SMALL_N_MAX && k <= GEMV_F16_SMALL_N_MAX)
        && single_warp_ctas
            < (multiprocessor_count.max(1) as usize)
                .saturating_mul(GENERAL_BS_SPLITK_TARGET_CTAS_PER_SM)
}

/// Benchmark-only override for the general_bs split-K decode GEMV: `1`/`true`/`on`
/// forces the split-K entry, `0`/`false`/`off` forces the single-warp entry,
/// and any other/unset value defers to the device-derived heuristic.
pub(super) fn general_bs_splitk_override() -> Option<bool> {
    match crate::bench_tuning::var("NXRT_GENERAL_SPLITK").as_deref() {
        Some("1") | Some("true") | Some("on") => Some(true),
        Some("0") | Some("false") | Some("off") => Some(false),
        _ => None,
    }
}

/// Whether the block!=32 int4 decode GEMV should take the wide-load (128-bit
/// `uint4`, software-pipelined) entries ([`GEMV_F16_GENERAL_BS_WIDE_ENTRY`] /
/// [`GEMV_F16_GENERAL_BS_SPLITK_WIDE_ENTRY`]) instead of the 32-bit narrow-load
/// entries. Default-on (the wide load is portable — no SM80 intrinsic — and
/// raises DRAM bandwidth on the memory-latency-bound M=1 GEMV toward ORT's).
/// Restricted to int4 with `block_size % 32 == 0 && k % 32 == 0` so each lane's
/// 32-nibble `uint4` chunk lies inside a single block; other layouts fall back
/// to the narrow entry byte-for-byte. Only wired into the `block_size != 32`
/// general_bs dispatch arm (glm-class block-128 large-N GEMV, measured +35%
/// decode); the block-32 (`scales_f16` / fused gate_up) path was measured a
/// NO-GO — those kernels are compute/SM-bound, not DRAM-bound, so the wide
/// fp32 path is flat-to-negative there (see the decode decision drop), and they
/// keep their tuned fp16-accumulate narrow entries. `NXRT_GEMV_WIDELOAD=0`
/// forces the narrow entry for A/B measurement, `1` forces wide where permitted.
pub(super) fn use_gemv_wideload(bits: usize, block_size: usize, k: usize) -> bool {
    if bits != 4 || !block_size.is_multiple_of(32) || !k.is_multiple_of(32) {
        return false;
    }
    !matches!(
        crate::bench_tuning::var("NXRT_GEMV_WIDELOAD").as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Whether the non-split-K wide GEMV should take the column register-blocked
/// entry ([`GEMV_F16_GENERAL_BS_WIDE_MULTICOL_ENTRY`]) instead of the
/// single-column [`GEMV_F16_GENERAL_BS_WIDE_ENTRY`]. Only consulted once
/// wide-load is already in effect (same int4 / `block_size % 32 == 0` /
/// `k % 32 == 0` preconditions, checked by the caller via [`use_gemv_wideload`]).
/// The multicol kernel decodes each activation sub-word once and reuses it
/// across [`GEMV_F16_WIDE_MULTICOL_NC`] columns; out-of-range columns are skipped
/// in-kernel, so any `n` is safe, and the result is byte-identical to the
/// single-column wide entry. `NXRT_GEMV_WIDE_MULTICOL=0` forces the
/// single-column wide entry for A/B measurement.
pub(super) fn use_gemv_wide_multicol() -> bool {
    !matches!(
        crate::bench_tuning::var("NXRT_GEMV_WIDE_MULTICOL").as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Grid-fill override for the split-K wide path on GRID-STARVED narrow-N
/// projections (e.g. a GQA k/v projection: N = kv_heads * head_dim, ~256).
///
/// The multicol hybrid ([`GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_ENTRY`])
/// register-blocks [`GEMV_F16_WIDE_MULTICOL_NC`] columns per warp group, so a
/// 256-thread (8-warp) CTA covers `(8 / GENERAL_BS_SPLITK_MULTICOL) *
/// GEMV_F16_WIDE_MULTICOL_NC` output columns and its launch grid is only
/// `ceil(N / cols_per_cta)`. That register blocking is a WIN on the medium/large
/// projections (down_proj / q / o at N~4096) where it lifts the memory-level
/// parallelism at ~1 wave, but on a narrow projection it collapses the grid so
/// far below the device SM count that most SMs sit idle (measured N=256 on GLM's
/// 2-kv-head GQA: grid=32 / ~0.06 waves / 2% DRAM / 6.1 us), starving the
/// latency-bound global loads of any in-flight parallelism to hide behind.
///
/// The single-column split-K wide entry
/// ([`GEMV_F16_GENERAL_BS_SPLITK_WIDE_ENTRY`]) covers only `8 /
/// GENERAL_BS_SPLITK` columns per CTA (4x fewer), so its grid is `4 *
/// GEMV_F16_WIDE_MULTICOL_NC` = 4x larger and fills those idle SMs. It is
/// BYTE-IDENTICAL to the multicol hybrid (same per-column depth0/stride, same
/// K_SPLIT reduction order — the only difference is how many columns a warp
/// register-blocks), so this is a pure occupancy swap, not a numeric change
/// (measured N=256: grid=32->128, 6.1->4.1 us / -33%). The medium/large
/// projections keep the multicol hybrid unchanged.
///
/// Returns true (prefer the single-column entry) when the multicol grid would
/// leave the device under-filled — `ceil(N / multicol_cols_per_cta) <
/// multiprocessor_count` — i.e. below ~1 CTA/SM from the column dimension. This
/// is shape/device-derived (narrow-N + SM count), not model-specific, so it
/// helps every GQA/MLA int4 model's narrow k/v projection. `unset` uses the
/// heuristic; `NXRT_GEMV_SPLITK_SMALLN_SINGLECOL=0|1` forces off/on.
pub(super) fn splitk_smalln_prefers_single_column(n: usize, multiprocessor_count: u32) -> bool {
    match crate::bench_tuning::var("NXRT_GEMV_SPLITK_SMALLN_SINGLECOL").as_deref() {
        Some("1") | Some("true") | Some("on") => return true,
        Some("0") | Some("false") | Some("off") => return false,
        _ => {}
    }
    // Columns covered by one 256-thread (8-warp) CTA of the multicol hybrid.
    let multicol_cols_per_cta = (8 / GENERAL_BS_SPLITK_MULTICOL) * GEMV_F16_WIDE_MULTICOL_NC;
    let multicol_grid = n.div_ceil(multicol_cols_per_cta.max(1));
    multicol_grid < multiprocessor_count.max(1) as usize
}

/// Whether the column register-blocked wide GEMV should take the fp16
/// mixed-precision entry ([`GEMV_F16_GENERAL_BS_WIDE_MULTICOL_FP16_ENTRY`])
/// instead of the fp32 [`GEMV_F16_GENERAL_BS_WIDE_MULTICOL_ENTRY`]. Only
/// consulted once wide-load + multicol are already in effect. The fp16 kernel
/// runs the per-chunk MAC in `__hfma2` (matching ORT's fp16 arithmetic, the
/// equal-conditions fp16-vs-fp16 path) at the cost of NOT being byte-identical
/// to the fp32 path — so it is OPT-IN during the accuracy-validation phase via
/// `NXRT_GEMV_FP16=1` and gated on accuracy (error <= ORT vs an f64
/// oracle), not bit-identity. It becomes default-on only after passing that gate.
pub(super) fn use_gemv_fp16() -> bool {
    matches!(
        crate::bench_tuning::var("NXRT_GEMV_FP16").as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// Whether the M>1 half-precision path dequantizes to fp16 and runs the GEMM on
/// cuBLASLt tensor cores (`NXRT_DEQUANT_F16_GEMM`, default ON).
///
/// Prefill on this shape is otherwise a choice between two slow kernels: the
/// `matmul_nbits_marlin_gemm_f16` int4 GEMM, which stages nothing in shared
/// memory and re-reads the whole A panel from global memory per warp, and the
/// f32 dequant fallback, which gives up tensor cores entirely. Materializing the
/// weights as fp16 and calling cuBLASLt costs one K*N pass over the weight and
/// then runs the matmul at the fp16 tensor-core rate.
///
/// Set to `0`/`false`/`off` to force the previous behaviour.
pub(super) fn dequant_f16_gemm_enabled() -> bool {
    !matches!(
        std::env::var("NXRT_DEQUANT_F16_GEMM").ok().as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Smallest M that takes the dequantize + fp16 cuBLASLt GEMM.
///
/// The dequantize pass costs a fixed K*N of bandwidth regardless of M, so it
/// only pays for itself once the GEMM has enough rows to amortize it. Below the
/// threshold the existing kernels, which read the weights in their packed form,
/// stay ahead.
pub(super) const DEQUANT_F16_GEMM_MIN_M: usize = 8;

/// Largest dequantized fp16 weight this path will materialize, in bytes
/// (`NXRT_DEQUANT_F16_GEMM_MAX_SCRATCH`, default 1 GiB).
///
/// The scratch is transient, but a vocabulary projection is far larger than any
/// other node in the graph, and expanding one to fp16 would dwarf the GEMM it
/// feeds. Oversized nodes fall through rather than allocate.
pub(super) fn dequant_f16_gemm_max_scratch_bytes() -> usize {
    std::env::var("NXRT_DEQUANT_F16_GEMM_MAX_SCRATCH")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1 << 30)
}

/// Offer published by `run_bf16` for the duration of the staged fp16 call it
/// makes on this same thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Bf16DirectOut {
    /// fp16 staging buffer the fp16 path would otherwise write.
    pub(super) staging: CUdeviceptr,
    /// Real bf16 destination the GEMV may write instead.
    pub(super) dst: CUdeviceptr,
    /// Elements the caller's output holds. A launch may only accept the offer
    /// if it writes all of them: `run_f16` loops one single-row GEMV per row
    /// for `1 < m <= DECODE_GEMV_LOOP_MAX_M`, and row 0 of that loop starts
    /// at the staging pointer, so a pointer match alone would let row 0 claim
    /// the whole output and leave rows 1.. unwritten.
    pub(super) elements: usize,
    /// Set once a GEMV has accepted the offer, so `run_bf16` knows to skip the
    /// narrowing cast and so a second GEMV in the same call cannot take it.
    pub(super) taken: bool,
}

/// Accept the pending bf16 direct-store offer if it targets `staging`.
pub(super) fn take_bf16_direct_out(staging: CUdeviceptr, elements: usize) -> Option<CUdeviceptr> {
    BF16_DIRECT_OUT.with(|cell| match cell.get() {
        Some(mut offer)
            if !offer.taken && offer.staging == staging && offer.elements == elements =>
        {
            offer.taken = true;
            cell.set(Some(offer));
            BF16_DIRECT_OUT_STORES.with(|count| count.set(count.get() + 1));
            Some(offer.dst)
        }
        _ => None,
    })
}

/// Opt-in gate for the TRT-LLM-style interleaved + biased int4 decode dequant
/// (`NXRT_INTERLEAVE_DEQUANT`). Default OFF: the lever bakes an offline
/// nibble-interleave into the packed weights and folds the symmetric `-8` bias
/// into the LOP3 converter, dropping the per-block zero-point `sub.f16x2` and the
/// `prmt.b32` activation reorder from the decode inner loop. Byte-identical to the
/// fp32 multicol path on symmetric weights. Only routes symmetric (no zero-point)
/// block!=32 int4 nodes that already qualify for the wide-load multicol kernel;
/// every other node is untouched.
///
/// It stays opt-in because the speedup is bought with memory, not for free:
/// [`CudaRuntime::prepare_interleaved_int4`] allocates a SECOND copy of each routed weight and
/// keys the cache off the ORIGINAL proven immutable packed pointer. Source
/// retirement invalidates the key; prepared kernels and captured graphs may
/// retain the derived owner until their last use (see [`crate::interleave_cache`]).
/// Measured +8.6% on H200 (211.9 → 230.0
/// tok/s, glm base); on a 20 GB int4 model that costs ~20 GB extra VRAM, which is
/// why it must NOT be defaulted on for the memory-tight consumer cards that would
/// otherwise benefit most from the instruction-count win.
pub(super) fn interleave_dequant_enabled() -> bool {
    matches!(
        std::env::var("NXRT_INTERLEAVE_DEQUANT").ok().as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// Default-on gate for the prefetch-pipelined block-32 scales-fp16 split-K int4
/// GEMV. The `_pf` entries are bit-identical drop-ins for the plain split-K
/// entries (same launch geometry and accumulation order), differing only in that
/// each lane keeps several weight-word loads in flight to hide the
/// Long-Scoreboard weight-load latency the split-K loop otherwise stalls on.
/// `NXRT_ZP_SPLITK_PREFETCH=0` forces the plain entry for A/B measurement.
pub(super) fn use_scales_f16_zp_splitk_pf() -> bool {
    !matches!(
        crate::bench_tuning::var("NXRT_ZP_SPLITK_PREFETCH").as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Runs the device side of the offline nibble-interleave for the cache in
/// [`crate::interleave_cache`].
///
/// The interleave itself lives on [`CudaRuntime`] rather than in a module
/// global: the cache key is a device address, an address is only a name for a
/// buffer while the allocator that minted it is alive, and the runtime is the
/// type that owns that allocator. The rules and their falsifiers are in
/// [`crate::interleave_cache`]; the device work is here because the interleave
/// pass is a kernel in this module's NVRTC source.
impl crate::interleave_cache::InterleaveDevice for Arc<CudaRuntime> {
    type Allocation = NativeDeviceAllocation;
    fn interleave_device_id(&self) -> u64 {
        self.runtime_id()
    }

    fn interleave_alloc(&self, bytes: usize) -> Result<NativeDeviceAllocation> {
        NativeDeviceAllocation::allocate(self, bytes, nxrt_memory_api::MemoryRole::Weights)
    }

    fn interleave_build(&self, src: CUdeviceptr, dst: CUdeviceptr, bytes: usize) -> Result<()> {
        launch_interleave_int4(self, src, dst, bytes)
    }

    fn interleave_is_capturing(&self) -> Result<bool> {
        self.is_capturing()
    }

    fn interleave_frees_are_observed(&self) -> bool {
        !self.weights_may_be_paged()
    }
}

/// Launch the once-per-weight int4 nibble-interleave pass over `bytes` bytes
/// (`bytes` must be a multiple of 4). Reads `src` as 32-bit words and writes the
/// TRT-LLM interleaved order into `dst`.
pub(super) fn launch_interleave_int4(
    runtime: &CudaRuntime,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    bytes: usize,
) -> Result<()> {
    let words = (bytes / 4) as u64;
    let function = runtime.nvrtc_function(GEMV_F16_MODULE, GEMV_F16_SRC, INTERLEAVE_INT4_ENTRY)?;
    let src_ptr = cuptr(src as usize as *const c_void);
    let dst_ptr = cuptr(dst as usize as *const c_void);
    const THREADS: u32 = 256;
    let grid = u32::try_from(words.div_ceil(THREADS as u64))
        .unwrap_or(u32::MAX)
        .max(1);
    let mut builder = runtime.stream().launch_builder(&function);
    builder.arg(&src_ptr).arg(&dst_ptr).arg(&words);
    // SAFETY: static grid; `src`/`dst` each cover `bytes` bytes and the kernel
    // bounds-checks the word index against `words`.
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|err| driver_err("launch MatMulNBits int4 interleave", err))
}

/// Pointer snapshots for device cache identity tests; production retains the owner.
#[cfg(test)]
pub(super) fn ensure_interleaved(
    runtime: &Arc<CudaRuntime>,
    packed: CUdeviceptr,
    bytes: usize,
) -> Result<(CUdeviceptr, bool)> {
    let source =
        crate::interleave_cache::ImmutablePackedWeight::from_input(packed, bytes, true).unwrap();
    runtime
        .prepare_interleaved_int4(source)
        .map(|(entry, warm)| (entry.ptr(), warm))
}

pub(super) fn use_f16_symmetric_splitk(
    k: usize,
    n: usize,
    multiprocessor_count: u32,
    max_threads_per_block: u32,
) -> bool {
    let eligible =
        k >= 512 && k.is_multiple_of(32) && max_threads_per_block >= GEMV_F16_LARGE_THREADS;
    if !eligible {
        return false;
    }
    n < (multiprocessor_count.max(1) as usize)
        .saturating_mul(F16_SYMMETRIC_SPLITK_TARGET_WARPS_PER_SM)
}

/// Gate for the ASYMMETRIC (zero-point) block-32 `scales_f16` split-K int4
/// decode GEMV, where `K_SPLIT=2` warps cooperate on each output column.
///
/// Split-K pays off for two independent reasons, and this gate covers both.
///
/// The first is occupancy: on a grid-STARVED projection the `K_SPLIT=2` fan-out
/// doubles the grid and fills idle SMs. That is the only reason this gate used
/// to recognise, mirroring the symmetric path (`n < SMs * target`), on the
/// argument that split-K must be a net loss once `ceil(N/8)` single-warp CTAs
/// already fill the device many waves over — so wide-N projections were routed
/// to the single-warp pipe entry instead.
///
/// Measurement does not support that argument. Batch-1 decode of a 26B int4
/// model (K = 6656 and 19968, N = 5k-20k) on a 108-SM A100-SXM4-80GB is
/// **faster** with split-K even though its grid is saturated many waves over:
/// marginal kernel time 48.30 -> 45.90 ms/token (-5.0%) and 4120 -> 3494 kernel
/// launches/token (-15%), nsys-measured with `--cuda-graph-trace=node` over a
/// 32-vs-96-token difference, agreeing in direction with wall clock (27.4 ->
/// 28.5 tok/s over paired runs).
///
/// The reason is the second one: a batch-1 decode GEMV is bound by weight
/// bandwidth, not by the grid. Splitting K halves each column's serial load
/// chain and so doubles the memory-level parallelism per output column, which
/// matters precisely when K is large. The occupancy argument prices the cost
/// (a shared-mem cross-warp reduction plus a per-split activation re-read) but
/// never priced this benefit; on these shapes the benefit is larger.
///
/// So: grid-starved OR large-K. The K threshold is set at the low end of what
/// has actually been measured rather than extrapolated downwards -- below it the
/// original occupancy-only rule stands, because no measurement contradicts it
/// there.
///
/// The split changes the reduction ORDER, so results are not bit-identical to
/// the single-warp pipe entry. That is acceptable for a bf16/fp16 decode path
/// and was checked end to end: 96 greedy tokens of the 26B model are unchanged.
///
/// Keys only on K, N and the live SM count -- no model constants.
pub(super) fn use_scales_f16_zp_splitk_gate(k: usize, n: usize, multiprocessor_count: u32) -> bool {
    let grid_starved = n
        < (multiprocessor_count.max(1) as usize)
            .saturating_mul(F16_SYMMETRIC_SPLITK_TARGET_WARPS_PER_SM);
    grid_starved || k >= ZP_SPLITK_BANDWIDTH_MIN_K
}

/// Warps cooperating per output column for the asymmetric block-32 split-K
/// decode GEMV. [`use_scales_f16_zp_splitk_gate`] decides WHETHER to split K;
/// this decides HOW FAR.
///
/// The default factor of 2 doubles a starved grid, which was enough for the
/// medium projections it was tuned against but not for the GQA k/v projection.
/// At N=256 a 256-thread CTA still covers 4 output columns, so the whole launch
/// is 64 blocks on a 108-SM A100 -- under a single wave, with 8 of 64 possible
/// warps resident per SM and nothing to hide the weight-load latency behind. It
/// measured 28 GB/s, 1.4% of peak, while the SAME K at N=4096 moved 16x the
/// bytes in 21% LESS time. No bandwidth explanation survives that comparison, so
/// the cost is grid starvation, and the remedy is more grid.
///
/// So: if the grid is still under one wave AFTER the default split, split all the
/// way down to one output column per CTA.
pub(super) fn scales_f16_zp_split_factor(n: usize, multiprocessor_count: u32) -> usize {
    let warps_per_cta = (GEMV_F16_LARGE_THREADS / 32) as usize;
    let blocks_at_default = n.div_ceil(warps_per_cta / GEMV_F16_SCALES_F16_ZP_SPLITK);
    if blocks_at_default < multiprocessor_count.max(1) as usize {
        GEMV_F16_SCALES_F16_ZP_SPLITK8
    } else {
        GEMV_F16_SCALES_F16_ZP_SPLITK
    }
}

/// Smallest K at which split-K has been measured to win on a saturated grid.
///
/// 6656 is the narrower of the two reduction depths in the 26B measurement
/// above; 19968 is the other. Nothing below this has been measured, so the
/// threshold sits on the evidence rather than beneath it.
pub(super) const ZP_SPLITK_BANDWIDTH_MIN_K: usize = 6656;

/// Warps-per-CTA (one warp reduces one output column) for the accuracy_level=4
/// blockwise GEMV, chosen so the `ceil(N / warps)` grid fills the device. The
/// grid-starved tiled `matmul_nbits_accuracy4` fallback issued only
/// `ceil(M*N / 256)` CTAs (4 CTAs for a 1024-wide decode projection); here each
/// output column is a warp, so an 8-warp CTA already emits `ceil(N/8)` CTAs. On
/// narrow projections a many-SM device would still be under the ~2-wave target,
/// so the warp count is halved (down to a single warp) until the grid fills.
/// Keying only on `N` and the SM count keeps the choice a launch-time constant
/// that is stable across CUDA-graph replays and never hard-codes a GPU.
pub(super) fn select_accuracy4_gemv_warps(n: usize, multiprocessor_count: u32) -> u32 {
    let target =
        (multiprocessor_count.max(1) as usize).saturating_mul(ACCURACY4_GEMV_FILL_CTAS_PER_SM);
    for warps in [8usize, 4, 2] {
        if n.div_ceil(warps) >= target {
            return warps as u32;
        }
    }
    1
}

/// Select the wider activation stage only when the fixed 8-warp block-32 launch
/// does not provide one resident CTA wave. The estimate uses architectural warp
/// limits via [`crate::arch::decode_resident_warps_per_sm`]: datacenter
/// sm_80/sm_90 parts expose 64 warps/SM, while sm_86/sm_89 consumer parts expose
/// 48. Routing the ladder through the arch layer keeps this decode selector's
/// occupancy math byte-identical to the previous inline `match` (crucially
/// sm_90 → 64) while giving the pending RTX split-K tuning a single seam.
/// Hudson's general blockwise path keeps its separate device-derived warp-width
/// selection.
pub(super) fn use_accuracy4_stage64(
    n: usize,
    multiprocessor_count: u32,
    compute_capability: (u32, u32),
    max_shared_memory_per_block: u32,
) -> bool {
    if max_shared_memory_per_block < GEMV_ACCURACY4_STAGE64_SHARED_BYTES {
        return false;
    }
    let resident_warps = crate::arch::decode_resident_warps_per_sm(compute_capability) as usize;
    let resident_ctas = resident_warps / (GEMV_ACCURACY4_THREADS as usize / 32);
    let one_wave = (multiprocessor_count.max(1) as usize).saturating_mul(resident_ctas);
    n.div_ceil(GEMV_ACCURACY4_COLUMNS_PER_BLOCK) < one_wave
}

/// Whether the single-warp block-32 scales-fp16 int4 decode GEMV takes the
/// prefetch-pipelined entry (4 weight loads in flight per lane to hide the
/// Long-Scoreboard global-load latency). Byte-identical to the original entry,
/// so it is default-on; `NXRT_GEMV_PIPELINE=0` (or `false`/`off`) forces
/// the original single-load entry for A/B measurement.
pub(super) fn scales_f16_pipeline_enabled() -> bool {
    !matches!(
        crate::bench_tuning::var("NXRT_GEMV_PIPELINE").as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Whether a single-warp block-32 scales-fp16 int4 GEMV launch is WELL-OCCUPIED
/// enough that it should take the lower-register plain entry
/// ([`GEMV_F16_SCALES_F16_ENTRY`]) instead of the prefetch-pipelined entry
/// ([`GEMV_F16_SCALES_F16_PIPE_ENTRY`]). Both entries are BYTE-IDENTICAL (same
/// lane→nibble mapping, same fp16 accumulation order), so this is a pure
/// occupancy/register trade, not a numeric change. The pipe entry's extra
/// registers pay off only on grid-starved (warp-capped) projections where the
/// scheduler has too few resident warps to hide the Long-Scoreboard weight-load
/// latency; once the launch already fills the SMs many times over (e.g. the
/// wide LM-head projection), the pipe entry's lower occupancy makes it a net
/// loss and the plain entry wins. Keys only on `N`, the launch width and the
/// live SM count (no per-model magic); returns a launch-time constant stable
/// across CUDA-graph replays. `NXRT_GEMV_PIPELINE=0` still forces the
/// plain entry everywhere for A/B.
pub(super) fn scales_f16_pipe_well_occupied(
    n: usize,
    columns_per_block: usize,
    multiprocessor_count: u32,
) -> bool {
    let ctas = n.div_ceil(columns_per_block.max(1));
    let threshold = (multiprocessor_count.max(1) as usize)
        .saturating_mul(GEMV_F16_PIPE_WELL_OCCUPIED_CTAS_PER_SM);
    ctas >= threshold
}

/// Whether the SYMMETRIC paired gate/up SwiGLU decode GEMV takes the
/// fused-symmetric (`_vec`) entry, which folds the `- 8` symmetric zero point
/// into the dequant bias constants and so issues four fewer `f16x2` ops per
/// weight word. That kernel is the largest decode kernel on qwen2.5-14b and is
/// issue-bound (ncu: ~28% DRAM, ~48% issue-active), so cutting issued
/// instructions is the right lever (prefetch/`uint4` loads do not help: the
/// loads are already 128B-coalesced per warp and strided per lane). The `_vec`
/// entry is BYTE-IDENTICAL to the default entry — every dequant intermediate is
/// an exactly-representable fp16 integer, so folding the two constant
/// subtractions changes no rounding — so it is default-on;
/// `NXRT_GATEUP_VEC=0` (or `false`/`off`) forces the scalar entry for A/B
/// measurement.
pub(super) fn gate_up_vec_enabled() -> bool {
    !matches!(
        crate::bench_tuning::var("NXRT_GATEUP_VEC").as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Whether the SYMMETRIC RMS-norm-fused gate/up SwiGLU decode GEMV takes the
/// occupancy-raised `_vec_occ` entry (`__launch_bounds__(256, 8)` → 32 regs,
/// 8 blocks/SM, 100% theoretical vs 75% register-limited). That kernel is the
/// largest decode kernel on qwen2.5-14b and is Short-Scoreboard bound (~51% of
/// stall cycles wait on the staged-activation shared load); the extra resident
/// warps hide the latency (isolated ncu: 57.5 -> 54.0us, occupancy 62 -> 82%;
/// E2E +2.6% on 14b). Byte-identical to the `_vec` entry — `__launch_bounds__`
/// only constrains register allocation. DEFAULT-ON; `NXRT_GATEUP_OCC=0`
/// (or `false`/`off`) forces the non-occ path for A/B.
pub(super) fn gate_up_occ_enabled() -> bool {
    !matches!(
        crate::bench_tuning::var("NXRT_GATEUP_OCC").as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}
