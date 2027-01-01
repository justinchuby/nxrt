//! `com.microsoft::MatMulNBits`: decode-specialized packed INT4/INT8 GEMV plus
//! the block-wise dequantization and f32 cuBLASLt GEMM fallback used for prefill.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cudarc::driver::{LaunchConfig, PushKernelArg, sys::CUdeviceptr};
use nxrt_ep_api::{
    DeviceGraphResource, DevicePtr, DevicePtrMut, EpError, Kernel, KernelFactory, Result,
    TensorMetadata, TensorMut, TensorView, WorkspaceLayout, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};

use crate::blas::{self, GemmDtype, GemmEpilogue, GemmEpilogueKind, GemmEx, GemmParams};
use crate::error::driver_err;
use crate::kernels::marlin_gemm;
use crate::runtime::{CudaRuntime, NativeDeviceAllocation, cuptr, raw_ptr};

const DEQUANT_MODULE: &str = "matmul_nbits_dequant_f32";
const DEQUANT_ENTRY: &str = "matmul_nbits_dequant_f32";
const GEMV_MODULE: &str = "matmul_nbits_gemv";
const GEMV_F32_ENTRY: &str = "matmul_nbits_gemv_f32";
const GEMV_INT8_F32_ENTRY: &str = "matmul_nbits_gemv_int8_f32";
/// Structurally-selected int4 / `block_size == 128` / asymmetric fp32-activation
/// decode GEMV. It preserves the generic f32 GEMV's per-thread accumulation and
/// reduction order while folding block arithmetic and vectorizing packed-nibble
/// loads.
const GEMV_INT4_F32_BLOCK128_ENTRY: &str = "matmul_nbits_gemv_int4_f32_block128";
/// Structurally-selected int8 / `block_size == 128` / asymmetric fp32-activation
/// decode GEMV. Bit-for-bit identical to the generic [`GEMV_F32_ENTRY`] path
/// (same per-thread depth stride, same per-element expression, same fp32
/// reduction) but with `block_size == 128` folded into a shift (`>> 7`) so the
/// per-weight division/modulo, the runtime bit-width branch, and the repeated
/// `column * k_blocks` scale/zero-point base recomputation all drop out.
const GEMV_INT8_F32_BLOCK128_ENTRY: &str = "matmul_nbits_gemv_int8_f32_block128";
const QUANTIZE_ACCURACY4_ENTRY: &str = "matmul_nbits_quantize_accuracy4_block32";
const GEMV_ACCURACY4_ENTRY: &str = "matmul_nbits_gemv_accuracy4_block32";
const GEMV_ACCURACY4_STAGE64_ENTRY: &str = "matmul_nbits_gemv_accuracy4_block32_stage64";
// General-block-size fp32-activation accuracy_level=4 decode entries. These give
// the fp32 `run` path the same "quantize the activation to int8 once, then run a
// parallelized GEMV" treatment the block-32 path already enjoys, but for any
// power-of-two block_size and for the asymmetric (zero-point) int4 layout. They
// are bit-for-bit identical to the grid-starved `matmul_nbits_accuracy4` tiled
// GEMM (same per-K-block int8 activation quantization, same per-block integer
// dot, same sequential fp32 block accumulation) — only the parallelization
// differs, so decode tokens are unchanged.
const QUANTIZE_ACCURACY4_BLOCKWISE_ENTRY: &str = "matmul_nbits_quantize_accuracy4_blockwise";
const GEMV_ACCURACY4_BLOCKWISE_ENTRY: &str = "matmul_nbits_gemv_accuracy4_blockwise";
const ACCURACY4_MODULE: &str = "matmul_nbits_accuracy4";
const ACCURACY4_ENTRY: &str = "matmul_nbits_accuracy4";
pub(crate) const BLOCK_THREADS: u32 = 256;
const GEMV_ACCURACY4_THREADS: u32 = 256;
const GEMV_ACCURACY4_COLUMNS_PER_BLOCK: usize = 8;
const GEMV_ACCURACY4_SHARED_BYTES: u32 = 32 * 32;
const GEMV_ACCURACY4_STAGE64_SHARED_BYTES: u32 = 64 * 32;
const GEMV_F16_MODULE: &str = "matmul_nbits_gemv_f16";
const GEMV_F16_ENTRY: &str = "matmul_nbits_gemv_f16";
const GEMV_INT8_F16_ENTRY: &str = "matmul_nbits_gemv_int8_f16";
/// Split-K specialization of [`GEMV_INT8_F16_ENTRY`]. ncu showed the single-warp
/// standalone int8 GEMV grid-starved on Phi's int8 down projection (grid 384,
/// ~0.48 waves/SM, ~35% occupancy, 28µs) — unlike the fused RMSNorm-prologue int8
/// kernel, it has no serial prologue, so partitioning the K reduction across
/// [`GEMV_INT8_F16_SPLITK`] cooperating warps per output column multiplies the
/// grid to fill the SMs and directly attacks the memory-latency bound. The K-slice
/// partials are summed in fp32 (a new block-sum association vs the single-warp
/// kernel), so this path is near-equal — not byte-identical — to the plain entry;
/// asymmetric-zp parity is validated against a dequant reference to tolerance. Only
/// launched when `K % 256 == 0` (whole 256-wide steps, no divergent tail) and the
/// weights carry zero points; symmetric int8 keeps the byte-identical single-warp
/// kernel.
const GEMV_INT8_F16_SPLITK_ENTRY: &str = "matmul_nbits_gemv_int8_f16_splitk";
/// Warps cooperating per output column in the split-K standalone int8 GEMV. Must
/// match `K_SPLIT` in `matmul_nbits_gemv_int8_f16_splitk`. A block keeps its
/// `blockDim.x / 32` warps but now covers `warps / K_SPLIT` columns, so the launch
/// grid grows by this factor.
const GEMV_INT8_F16_SPLITK: usize = 2;
const GEMM_F16_ENTRY: &str = "matmul_nbits_gemm_f16";
/// Model-agnostic fp16 int4 decode GEMV for any power-of-two `block_size` (16,
/// 64, 128, 256, ...). The tuned [`GEMV_F16_ENTRY`]/[`GEMV_F16_SCALES_F16_ENTRY`]
/// kernels bake in the block-32 four-lane/eight-block warp layout; this entry
/// instead derives the scale/zero-point block index from the actual
/// `block_size` (`block = depth / block_size`) so a lane's contiguous 8-element
/// chunk maps to the correct block regardless of block width.
const GEMV_F16_GENERAL_BS_ENTRY: &str = "matmul_nbits_gemv_f16_general_bs";
/// Split-K counterpart of [`GEMV_F16_GENERAL_BS_ENTRY`]: `K_SPLIT` warps
/// cooperate on one output column and reduce their fp32 partials through shared
/// memory, so the launch grid is `K_SPLIT`x larger and fills the SMs on the
/// grid-starved block!=32 decode projections (medium/KV GEMVs run at ~0.5
/// waves single-warp). Near-equal (not byte-identical) to the single-warp
/// entry — the split reorders the partial-sum association, the same trade the
/// block-32 split-K entries already ship by default.
const GEMV_F16_GENERAL_BS_SPLITK_ENTRY: &str = "matmul_nbits_gemv_f16_general_bs_splitk";
/// Wide-load (128-bit `uint4` weight load, software-pipelined) counterpart of
/// [`GEMV_F16_GENERAL_BS_ENTRY`]. Each lane owns 32 contiguous nibbles per step
/// and streams them with one pipelined `uint4` load (4x fewer load instructions,
/// 2+ loads in flight) to raise memory-level parallelism / DRAM bandwidth on
/// the M=1 int4 decode GEMV toward ORT's (head-to-head: ORT 2.42 TB/s vs our
/// 0.92 TB/s at the same grid/occupancy — a pure narrow-load-issue gap). int4
/// only; requires `block_size % 32 == 0 && k % 32 == 0`. Near-equal (32-wide
/// lane interleave regroups the fp32 partials), gated greedy-token-identical.
const GEMV_F16_GENERAL_BS_WIDE_ENTRY: &str = "matmul_nbits_gemv_f16_general_bs_wide";
/// Wide-load counterpart of [`GEMV_F16_GENERAL_BS_SPLITK_ENTRY`] (see
/// [`GEMV_F16_GENERAL_BS_WIDE_ENTRY`]): `K_SPLIT` warps each walk a
/// `32 * K_SPLIT`-strided set of 32-nibble chunks with pipelined `uint4` loads.
const GEMV_F16_GENERAL_BS_SPLITK_WIDE_ENTRY: &str = "matmul_nbits_gemv_f16_general_bs_splitk_wide";
/// Column register-blocked wide-load GEMV
/// (`matmul_nbits_gemv_f16_general_bs_wide_multicol`): each warp emits
/// [`GEMV_F16_WIDE_MULTICOL_NC`] output columns, decoding each activation
/// sub-word once and reusing it across the columns. Attacks the L1/TEX-throughput
/// limiter of [`GEMV_F16_GENERAL_BS_WIDE_ENTRY`] (redundant per-column activation
/// re-reads) while staying byte-identical (per-column fp32 accumulation order
/// unchanged). Non-split-K only (used on the wide, occupancy-filled gate_up).
const GEMV_F16_GENERAL_BS_WIDE_MULTICOL_ENTRY: &str =
    "matmul_nbits_gemv_f16_general_bs_wide_multicol";
/// fp16 mixed-precision counterpart of
/// [`GEMV_F16_GENERAL_BS_WIDE_MULTICOL_ENTRY`]
/// (`matmul_nbits_gemv_f16_general_bs_wide_multicol_fp16`): identical
/// column-register-blocking, but the per-chunk MAC runs in fp16 `__hfma2` (two
/// fused MACs/instruction) to cut the dequant/MAC ALU that limits the fp32
/// multicol kernel — the fp16-vs-fp16 equal-conditions path against ORT's fp16
/// `MatMulFloatInt4Kernel`. The entire per-lane K reduction runs in fp16
/// `__half2` accumulators (each 32-product chunk summed in fp16, its per-block
/// scale folded in with `__hfma2`), exactly mirroring ORT's
/// `MatMulFloat4BitsKernelM1`; fp32 is used ONLY in the final cross-lane
/// warp-shuffle reduction. This is safe (no token-flipping mantissa loss)
/// because each lane strides K by 32 and folds only a handful of chunks, so the
/// fp16 accumulation is a wide, shallow tree of depth ~tens, not K. Because the
/// arithmetic mirrors ORT's it lands in ORT's own error class — NOT byte-identical
/// to the fp32 path, so it is opt-in via [`use_gemv_fp16`] and gated on accuracy
/// (error <= ORT vs an f64 oracle), not bit-identity.
const GEMV_F16_GENERAL_BS_WIDE_MULTICOL_FP16_ENTRY: &str =
    "matmul_nbits_gemv_f16_general_bs_wide_multicol_fp16";
/// Interleaved + biased (symmetric-only, OPT-IN) counterpart of
/// [`GEMV_F16_GENERAL_BS_WIDE_MULTICOL_ENTRY`]
/// (`matmul_nbits_gemv_f16_general_bs_wide_multicol_interleaved`). Same
/// column-register-blocking wide-load geometry, but consumes offline
/// nibble-interleaved weights and folds the symmetric `-8` bias into the LOP3
/// magic-removal constants (TRT-LLM `FastInterleavedAndBiasedNumericArrayConverter`
/// lever). This drops the per-block zero-point `sub.f16x2` and the `prmt.b32`
/// activation reorder from the decode inner loop (~14 -> ~9 dequant instrs / 8
/// values), attacking the instruction/issue-slot limiter of the M=1 decode GEMV.
/// Byte-identical output to the fp32 multicol kernel on symmetric weights.
/// Enabled only when [`interleave_dequant_enabled`] is set; the dispatch swaps
/// the packed pointer for the interleaved cache buffer at the same time.
const GEMV_F16_GENERAL_BS_WIDE_MULTICOL_INTERLEAVED_ENTRY: &str =
    "matmul_nbits_gemv_f16_general_bs_wide_multicol_interleaved";
/// Interleaved + biased (symmetric-only, OPT-IN) counterpart of
/// [`GEMV_F16_GENERAL_BS_SPLITK_WIDE_ENTRY`]
/// (`matmul_nbits_gemv_f16_general_bs_splitk_wide_interleaved`). Same split-K
/// wide-load geometry (K_SPLIT warps/column, shared-memory fp32 partial
/// reduction), but consumes offline nibble-interleaved weights and folds the
/// symmetric `-8` bias into the LOP3 converter. Captures the grid-starved
/// narrow-N projections (glm qkv/down) that take the split-K path, compounding
/// the multicol lever. Byte-identical to the non-interleaved split-K wide kernel
/// on symmetric weights. Enabled only when [`interleave_dequant_enabled`] is set.
const GEMV_F16_GENERAL_BS_SPLITK_WIDE_INTERLEAVED_ENTRY: &str =
    "matmul_nbits_gemv_f16_general_bs_splitk_wide_interleaved";
/// Multicol x split-K hybrid of [`GEMV_F16_GENERAL_BS_SPLITK_WIDE_ENTRY`]
/// (`matmul_nbits_gemv_f16_general_bs_splitk_wide_multicol`): keeps the split-K
/// grid-fill (K_SPLIT warps/column group, shared-memory fp32 partial reduction)
/// but register-blocks [`GEMV_F16_WIDE_MULTICOL_NC`] output columns per warp, so
/// each warp issues WIDE_NC independent 128-bit weight loads per chunk. This
/// ports the gate_up `wide_multicol` kernel's memory-level parallelism (which
/// runs at ~37% DRAM peak) to the grid-starved medium-N split-K projections
/// (down_proj / qkv / attn-out) that the single-column split-K wide kernel left
/// latency-bound at ~16% DRAM peak. A 256-thread CTA covers
/// `(8 / K_SPLIT) * GEMV_F16_WIDE_MULTICOL_NC` output columns. Byte-identical to
/// [`GEMV_F16_GENERAL_BS_SPLITK_WIDE_ENTRY`] (same per-lane depth0/stride, same
/// per-column accumulation order, same K_SPLIT reduction order).
const GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_ENTRY: &str =
    "matmul_nbits_gemv_f16_general_bs_splitk_wide_multicol";
/// Interleaved + biased (symmetric-only, OPT-IN) sibling of
/// [`GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_ENTRY`]
/// (`matmul_nbits_gemv_f16_general_bs_splitk_wide_multicol_interleaved`). Same
/// multicol x split-K geometry, consumes offline nibble-interleaved weights and
/// folds the symmetric -8 bias into the LOP3 converter. Byte-identical to the
/// non-interleaved multicol split-K kernel on symmetric weights; enabled only
/// when [`interleave_dequant_enabled`] is set.
const GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_INTERLEAVED_ENTRY: &str =
    "matmul_nbits_gemv_f16_general_bs_splitk_wide_multicol_interleaved";
/// Offline int4 nibble-interleave pass entry
/// (`matmul_nbits_interleave_int4`); runs once per weight into the cache buffer.
const INTERLEAVE_INT4_ENTRY: &str = "matmul_nbits_interleave_int4";
/// Output columns each warp emits in the register-blocked wide GEMV. Must match
/// `#define WIDE_NC` in the CUDA source. A 256-thread CTA (8 warps) therefore
/// covers `8 * GEMV_F16_WIDE_MULTICOL_NC` columns.
const GEMV_F16_WIDE_MULTICOL_NC: usize = 4;
/// Warps cooperating per output column in the block!=32 general_bs split-K GEMV.
/// Must match `constexpr int K_SPLIT` in `matmul_nbits_gemv_f16_general_bs_splitk`.
/// A block keeps its `blockDim.x / 32` warps but now covers `warps / K_SPLIT`
/// columns, so the launch grid grows by this factor. Tuned to 4 on glm-4-9b
/// (block-128, N=4096 medium projections): K_SPLIT=2 lifts the grid-starved
/// single-warp launch from ~0.5 to ~1 wave, K_SPLIT=4 to ~2 waves (the
/// latency-hiding target), which measured fastest (+9.7% decode vs single-warp);
/// K_SPLIT=8 saturated.
const GENERAL_BS_SPLITK: usize = 4;
/// Warps cooperating per output column GROUP in the multicol x split-K hybrid
/// GEMV (`matmul_nbits_gemv_f16_general_bs_splitk_wide_multicol`). Kept at 4
/// (independent of [`GENERAL_BS_SPLITK`] so it can be tuned separately) because
/// the hybrid register-blocks [`GEMV_F16_WIDE_MULTICOL_NC`] columns per warp
/// (WIDE_NC independent weight-load streams supply the memory-level parallelism),
/// so K_SPLIT only has to refill the grid. With WIDE_NC=4 a 256-thread CTA covers
/// `(8 / K_SPLIT) * WIDE_NC` columns; K_SPLIT=4 lands N=4096 at ~1 wave and
/// measured fastest — K_SPLIT=8 (~2 waves) regressed decode (the 8-way partial
/// reduction + halved per-warp work outweighed the extra grid-fill). Must match
/// `constexpr int K_SPLIT` in the `*_splitk_wide_multicol*` CUDA kernels.
const GENERAL_BS_SPLITK_MULTICOL: usize = 4;
/// Model-agnostic fp16 int4/int8 prefill GEMM for any power-of-two `block_size`.
/// Mirrors [`GEMM_F16_ENTRY`] but walks `K` in fixed 32-wide tiles and computes
/// `block = depth / block_size`, decoupling the tile width from the block width.
const GEMM_F16_GENERAL_BS_ENTRY: &str = "matmul_nbits_gemm_f16_general_bs";
const GEMV_F16_SCALES_F16_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16";
/// Asymmetric-zero-point specialization of [`GEMV_F16_SCALES_F16_ENTRY`]. The
/// symmetric entry above is compiled with `HasZp == false`, which
/// dead-code-eliminates the per-block zero-point global load and folds the
/// subtrahend to the constant fp16 `8.0` (byte-identical to the pre-zero-point
/// path). Weights that actually carry zero points launch this `_zp` entry so
/// only the asymmetric path pays for the extra per-block load.
const GEMV_F16_SCALES_F16_ZP_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_zp";
/// Prefetch-pipelined siblings of [`GEMV_F16_SCALES_F16_ENTRY`] /
/// [`GEMV_F16_SCALES_F16_ZP_ENTRY`]. Same lane->nibble mapping, fp16
/// accumulation, and reduction order (BYTE-IDENTICAL output), but a depth-4
/// register shift register keeps 4 weight loads in flight per lane to hide the
/// Long-Scoreboard global-load latency that dominates the single-warp kernel
/// (ncu: ~75% of warp cycles stalled on the one in-flight 32-bit load). Selected
/// by [`use_scales_f16_pipeline`] (default-on for the single-warp block-32 int4
/// path; `NXRT_GEMV_PIPELINE=0` forces the original entry for A/B).
const GEMV_F16_SCALES_F16_PIPE_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_pipe";
const GEMV_F16_SCALES_F16_ZP_PIPE_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_zp_pipe";
const GEMV_F16_SCALES_F16_SPLITK_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_splitk";
/// Split-K specialization for standalone fp16/scales-fp16 int4 GEMV. ncu showed
/// the plain single-warp kernel can be grid-starved
/// (~0.36 waves/SM, ~64% of the SMs idle) and memory-latency bound: partitioning
/// the K reduction across [`GEMV_F16_SCALES_F16_ZP_SPLITK`] cooperating warps per
/// output column multiplies the grid, filling the machine so the extra in-flight
/// loads hide the Long-Scoreboard latency. The K-slice partials are summed in
/// fp32 (a new block-sum association vs the single-warp kernel), so this path is
/// near-equal — not byte-identical — to the plain `_zp` kernel; the asymmetric-zp
/// parity tests track a dequant reference to tolerance.
const GEMV_F16_SCALES_F16_ZP_SPLITK_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_zp_splitk";
/// Prefetch-pipelined siblings of the block-32 scales-fp16 split-K int4 GEMVs.
/// Same K_SPLIT geometry, lane->nibble mapping and per-split accumulation order,
/// so they are bit-identical to the non-`_pf` split-K entries; the only change
/// is that each lane keeps `PF` weight-word loads in flight (a register-resident
/// shift register) to hide the Long-Scoreboard weight-load latency that the
/// split-K loop otherwise stalls on. Selected by [`use_scales_f16_zp_splitk_pf`]
/// (default-on; `NXRT_ZP_SPLITK_PREFETCH=0` forces the plain split-K entry
/// for A/B).
const GEMV_F16_SCALES_F16_SPLITK_PF_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_splitk_pf";
const GEMV_F16_SCALES_F16_ZP_SPLITK_PF_ENTRY: &str =
    "matmul_nbits_gemv_f16_scales_f16_zp_splitk_pf";
/// Warps cooperating per output column in the split-K asymmetric int4 GEMV. Must
/// match `K_SPLIT` in `matmul_nbits_gemv_f16_scales_f16_splitk`. A block keeps
/// its `blockDim.x / 32` warps but now covers `warps / K_SPLIT` columns, so the
/// launch grid grows by this factor.
const GEMV_F16_SCALES_F16_ZP_SPLITK: usize = 2;
/// Deep-split entry for output widths that are still grid-starved at
/// [`GEMV_F16_SCALES_F16_ZP_SPLITK`]. See
/// [`scales_f16_zp_split_factor`] for when it is chosen.
const GEMV_F16_SCALES_F16_ZP_SPLITK8_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_zp_splitk8";
/// Prefetch-pipelined sibling of [`GEMV_F16_SCALES_F16_ZP_SPLITK8_ENTRY`]
/// (default-on; `NXRT_ZP_SPLITK_PREFETCH=0` forces the plain deep-split
/// entry for A/B).
const GEMV_F16_SCALES_F16_ZP_SPLITK8_PF_ENTRY: &str =
    "matmul_nbits_gemv_f16_scales_f16_zp_splitk8_pf";
/// Warps per output column in [`GEMV_F16_SCALES_F16_ZP_SPLITK8_ENTRY`]. Must
/// match the `K_SPLIT` template argument of that entry, and must not exceed the
/// 8 warps of the 256-thread launch (at equality each CTA covers one column).
const GEMV_F16_SCALES_F16_ZP_SPLITK8: usize = 8;
/// General fp16/fp16-scales GEMV with a fused RMS-normalization prologue (see
/// [`crate::optimizer::CudaSkipRmsNormMatMulFusion`]). It normalizes the input
/// activation in-kernel — byte-identically to `skip_rmsnorm_f16_warp_half4` —
/// before the standard `scales_f16` int4 dot, folding a
/// `SkipSimplifiedLayerNormalization` normalization into the following GEMV.
const GEMV_F16_SCALES_F16_RMSNORM_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_rmsnorm";
const GEMV_F16_SCALES_F16_RMSNORM_SPLITK_ENTRY: &str =
    "matmul_nbits_gemv_f16_scales_f16_rmsnorm_splitk";
/// Asymmetric-zero-point specialization of [`GEMV_F16_SCALES_F16_RMSNORM_ENTRY`]
/// (see [`GEMV_F16_SCALES_F16_ZP_ENTRY`] for the `HasZp` specialization scheme).
const GEMV_F16_SCALES_F16_RMSNORM_ZP_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_rmsnorm_zp";
/// INT8 sibling of [`GEMV_F16_SCALES_F16_RMSNORM_ENTRY`]. Shares the RMS
/// reduction and normalized-activation staging bit-for-bit and swaps in the
/// block-32 int8 dequant dot, fusing a `SkipSimplifiedLayerNormalization` into
/// the following int8 GEMV (e.g. Phi's int8 qkv projection). Compiled in the
/// same symmetric/`_zp` `HasZp` pair as the int4 sibling so a future
/// symmetric-int8 model keeps the constant-subtrahend (no per-block load) path.
const GEMV_INT8_F16_SCALES_F16_RMSNORM_ENTRY: &str =
    "matmul_nbits_gemv_int8_f16_scales_f16_rmsnorm";
/// Asymmetric-zero-point specialization of
/// [`GEMV_INT8_F16_SCALES_F16_RMSNORM_ENTRY`] (Phi int8 qkv carries zero points).
const GEMV_INT8_F16_SCALES_F16_RMSNORM_ZP_ENTRY: &str =
    "matmul_nbits_gemv_int8_f16_scales_f16_rmsnorm_zp";
/// Standalone RMS-normalization prologue used by the fused GEMV's M>1 prefill
/// path (see [`MatMulNBitsKernel::launch_rmsnorm_prefill`]).
const RMSNORM_PREFILL_ENTRY: &str = "matmul_nbits_rmsnorm_f16_warp_half4";
/// One warp (32 lanes) normalizes one token row in the prefill prologue.
const RMSNORM_PREFILL_THREADS: u32 = 32;
const GEMV_F16_DOWN_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_down";
/// Grid-fill specializations of [`GEMV_F16_DOWN_ENTRY`]: identical numerics with
/// 4 / 2 columns per CTA instead of 8, so the launch grid grows 2x / 4x to fill
/// the multiprocessors on grid-starved (small-N) tall-skinny down projections.
/// Every output column is still reduced entirely within one CTA in the same
/// order, so the fp32 accumulation is bit-identical to the 8-column entry — only
/// the CTA count changes. Selected by [`select_down_columns`] from the device
/// multiprocessor count.
const GEMV_F16_DOWN_C4_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_down_c4";
const GEMV_F16_DOWN_C2_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_down_c2";
const GEMM_F16_TILE: usize = 16;

/// Upper bound on batch `M` for which small-batch decode reuses the capture-safe
/// single-row decode GEMV once per row instead of the tiled prefill GEMM.
///
/// Why a bound exists: the M>1 tiled GEMM tiles the M dimension in
/// [`GEMM_F16_TILE`]-row (16) blocks with a grid of `ceil(M/16)` tile-rows, so
/// for any `M in [1, 16]` it launches the *same* `(N/16) x 1` CTA grid and pays
/// a full weight-grid dequant+MAC pass whose cost is independent of `M`. A
/// single-row decode GEMV instead reads the weights once for one row; looping it
/// `M` times reads the weights `M` times but skips the tiled GEMM's fixed
/// full-grid overhead, so it is faster while `M x gemv_step < tiled_step`.
///
/// Measured crossover on **RTX 4060 Laptop 8 GB, i7-13800H (14C/20T), CUDA 13.1**,
/// `qwen05b-q4` (native CUDA, fp16 activation, int4): the M==1 decode GEMV runs a
/// full forward step in ~2.55 ms; the tiled GEMM step is ~28.6 ms and flat for
/// M=2..16. So `M x 2.55 ms < 28.6 ms` holds up to `M ~ 11`. The default is set
/// conservatively below that measured crossover; the ratio is a kernel-efficiency
/// property (both paths are weight-bandwidth bound on the same weights) so it is
/// approximately model-independent. The crossover varies by GPU.
const DECODE_GEMV_LOOP_MAX_M: usize = 8;
/// The decode GEMVs load activation chunks as `uint4` (8 fp16 values). The base
/// allocation is aligned, so every per-row sub-view remains 16-byte aligned only
/// when the row stride `K * sizeof(fp16)` is a multiple of 16 bytes.
const GEMV_F16_ACTIVATION_VECTOR_ELEMENTS: usize = 8;

mod geometry;
use geometry::*;

const GEMV_F16_SMALL_THREADS: u32 = 64;
const GEMV_F16_LARGE_THREADS: u32 = 256;
const GEMV_F16_SMALL_N_MAX: usize = 1152;
/// Block-quantization size the down-projection tiling assumes. It stages the
/// activation as `K/8` permuted half8 vectors and indexes them as 4 `uint4` per
/// K-block (`block*4 .. block*4+3`), i.e. exactly 32 activation elements per
/// block, and it has **no** partial-block tail. So the variant is only correct
/// when `block_size == 32` and `K` is a whole multiple of 32.
const GEMV_F16_DOWN_BLOCK_SIZE: usize = 32;
const GEMV_F16_DOWN_THREADS: u32 = 256;
const GEMV_F16_DOWN_COLUMNS_PER_BLOCK: usize = 8;
const GATE_UP_SWIGLU_ENTRY: &str = "matmul_nbits_gemv_f16_gate_up_swiglu";
const GATE_UP_DECOMPOSED_SWIGLU_ENTRY: &str = "matmul_nbits_gemv_f16_gate_up_decomposed_swiglu";
const GATE_UP_SWIGLU_RMSNORM_ENTRY: &str = "matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm";
const GATE_UP_DECOMPOSED_SWIGLU_RMSNORM_ENTRY: &str =
    "matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_rmsnorm";
/// Asymmetric-zero-point specializations of the paired gate/up SwiGLU entries
/// (see [`GEMV_F16_SCALES_F16_ZP_ENTRY`] for the `HasZp` specialization scheme).
const GATE_UP_SWIGLU_ZP_ENTRY: &str = "matmul_nbits_gemv_f16_gate_up_swiglu_zp";
const GATE_UP_DECOMPOSED_SWIGLU_ZP_ENTRY: &str =
    "matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_zp";
const GATE_UP_SWIGLU_RMSNORM_ZP_ENTRY: &str = "matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_zp";
const GATE_UP_DECOMPOSED_SWIGLU_RMSNORM_ZP_ENTRY: &str =
    "matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_rmsnorm_zp";
/// Fused-symmetric (`NXRT_GATEUP_VEC`) specializations of the four
/// SYMMETRIC paired gate/up SwiGLU entries. Byte-identical to the entries above
/// — the dequant folds the `- 8` symmetric zero point into the magic-bias
/// constants (see `int4x8_to_half2x4_sym8`), issuing four fewer `f16x2` ops per
/// weight word to relieve the issue-bound decode GEMV. Selected by
/// [`gate_up_vec_enabled`] (default-ON, byte-identical magic-bias-fold;
/// `NXRT_GATEUP_VEC=0` forces scalar for A/B). The asymmetric `_zp` entries
/// have no `_vec` sibling: their per-block zero point cannot fold to a constant.
const GATE_UP_SWIGLU_VEC_ENTRY: &str = "matmul_nbits_gemv_f16_gate_up_swiglu_vec";
const GATE_UP_DECOMPOSED_SWIGLU_VEC_ENTRY: &str =
    "matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_vec";
const GATE_UP_SWIGLU_RMSNORM_VEC_ENTRY: &str = "matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_vec";
const GATE_UP_DECOMPOSED_SWIGLU_RMSNORM_VEC_ENTRY: &str =
    "matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_rmsnorm_vec";
/// Occupancy-raised (`NXRT_GATEUP_OCC`) siblings of the two SYMMETRIC
/// RMS-norm-fused `_vec` entries. Same kernel body + `__launch_bounds__(256, 8)`
/// (32 regs → 8 blocks/SM, 100% theoretical vs 75% register-limited) to hide the
/// Short-Scoreboard shared-load latency of the staged activation. Byte-identical
/// to the `_vec` entries (register-allocation hint only).
const GATE_UP_SWIGLU_RMSNORM_VEC_OCC_ENTRY: &str =
    "matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_vec_occ";
const GATE_UP_DECOMPOSED_SWIGLU_RMSNORM_VEC_OCC_ENTRY: &str =
    "matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_rmsnorm_vec_occ";
const GATE_UP_SWIGLU_THREADS: u32 = 256;

const DEQUANT_SRC: &str = r#"
extern "C" __global__ void matmul_nbits_dequant_f32(
    const unsigned char* packed,
    const float* scales,
    const unsigned char* zero_points,
    const int* group_indices,
    float* weight_kn,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int bits)
{
    const long total = (long)k * n;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        const int depth = (int)(idx / n);
        const int output = (int)(idx % n);
        const int block = depth / block_size;
        const int within = depth - block * block_size;
        const int bit_offset = within * bits;
        const unsigned char byte =
            packed[((long)output * k_blocks + block) * blob_size + bit_offset / 8];
        const int mask = bits == 8 ? 255 : ((1 << bits) - 1);
        const int quantized = (byte >> (bit_offset & 7)) & mask;
        const int group = group_indices ? group_indices[depth] : block;
        if (group < 0 || group >= k_blocks) {
            weight_kn[idx] = 0.0f;
            continue;
        }
        int zero_point = 1 << (bits - 1);
        if (zero_points) {
            const int zp_bit_offset = group * bits;
            const unsigned char zp =
                zero_points[(long)output * zp_row_bytes + zp_bit_offset / 8];
            zero_point = (zp >> (zp_bit_offset & 7)) & mask;
        }
        weight_kn[idx] =
            ((float)quantized - (float)zero_point) * scales[(long)output * k_blocks + group];
    }
}
"#;

const DEQUANT_F16_MODULE: &str = "matmul_nbits_dequant_f16";
const DEQUANT_F16_ENTRY: &str = "matmul_nbits_dequant_f16";

/// Half-precision dequantization feeding a cuBLASLt tensor-core GEMM.
///
/// The f32 dequant feeds a `CUDA_R_32F` cuBLASLt GEMM, which on A100 runs at the
/// 19.5 TFLOP/s FP32 rate. Materializing the weights as `__half` lets the same
/// GEMM run on tensor cores with f32 accumulation instead, and halves the
/// scratch buffer.
///
/// It writes `[N, K]` rather than the f32 path's `[K, N]`, and the GEMM
/// transposes it back. `[N, K]` is the order the weights are already packed in,
/// so a thread reads one aligned 32-bit word of eight nibbles and writes the
/// eight halves they expand to as one aligned 16-byte store, with the group's
/// scale and zero point loaded once for the whole word. The `[K, N]` order would
/// instead stride every packed read by a full quantized row.
///
/// Restricted to 4-bit weights whose block size is a multiple of 8 and a power
/// of two, so a word never straddles two groups and the group index is a shift.
/// Everything else keeps the general path.
const DEQUANT_F16_SRC: &str = r#"
#include <cuda_fp16.h>

// grid.x covers K/8 eight-weight words, grid.y one output column each.
extern "C" __global__ void matmul_nbits_dequant_f16(
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    __half* __restrict__ weight_nk,
    const int k,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int block_shift,
    const int scales_fp16)
{
    const int words = k >> 3;
    const int w = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (w >= words) return;
    const int out = (int)blockIdx.y;

    const int depth0 = w << 3;
    const int block = depth0 >> block_shift;

    const long row_bytes = (long)k_blocks * blob_size;
    const unsigned codes =
        *reinterpret_cast<const unsigned*>(packed + (long)out * row_bytes + (long)w * 4);

    const long scale_idx = (long)out * k_blocks + block;
    const float scale = scales_fp16
        ? __half2float(reinterpret_cast<const __half*>(scales_raw)[scale_idx])
        : reinterpret_cast<const float*>(scales_raw)[scale_idx];

    float zero_point = 8.0f;
    if (zero_points) {
        const unsigned char byte = zero_points[(long)out * zp_row_bytes + (block >> 1)];
        zero_point = (float)((block & 1) ? (byte >> 4) : (byte & 15));
    }

    __half2 out2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = (float)((codes >> (8 * i)) & 15) - zero_point;
        const float hi = (float)((codes >> (8 * i + 4)) & 15) - zero_point;
        out2[i] = __floats2half2_rn(lo * scale, hi * scale);
    }
    *reinterpret_cast<float4*>(weight_nk + (long)out * k + depth0) =
        *reinterpret_cast<const float4*>(out2);
}
"#;

const GEMV_SRC: &str = include_str!("matmul_nbits/gemv.cuh");

const ACCURACY4_SRC: &str = r#"
extern "C" __global__ void matmul_nbits_accuracy4(
    const float* a,
    const unsigned char* packed,
    const float* scales,
    const unsigned char* zero_points,
    const float* bias,
    float* y,
    const int m,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes)
{
    const long total = (long)m * n;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        const int row = (int)(idx / n);
        const int output = (int)(idx % n);
        const float* activation = a + (long)row * k;

        // Per-K-block int8 activation quantization (block scale == the weight
        // block granularity), matching ORT/MLAS CompInt8 and the CPU native
        // path. A single per-row scale is dominated by activation outliers and
        // collapses small in-block magnitudes to zero, which flips argmaxes on
        // outlier-heavy models (e.g. Phi-3.5); per-block scales avoid that.
        float value = 0.0f;
        for (int block = 0; block < k_blocks; ++block) {
            const int begin = block * block_size;
            const int end = min(begin + block_size, k);
            float block_max = 0.0f;
            for (int depth = begin; depth < end; ++depth) {
                block_max = fmaxf(block_max, fabsf(activation[depth]));
            }
            if (block_max == 0.0f) {
                continue;
            }
            const float activation_scale = block_max / 127.0f;
            const float inverse_scale = 1.0f / activation_scale;
            int zero_point = 8;
            if (zero_points) {
                const unsigned char zp =
                    zero_points[(long)output * zp_row_bytes + block / 2];
                zero_point = (block & 1) ? (zp >> 4) : (zp & 15);
            }
            int dot = 0;
            for (int depth = begin; depth < end; ++depth) {
                int quantized_activation =
                    (int)roundf(fminf(127.0f, fmaxf(-127.0f,
                        activation[depth] * inverse_scale)));
                const int within = depth - begin;
                const unsigned char byte =
                    packed[((long)output * k_blocks + block) * blob_size + within / 2];
                const int quantized_weight =
                    (within & 1) ? (byte >> 4) : (byte & 15);
                dot += quantized_activation * (quantized_weight - zero_point);
            }
            const float combined_scale = __fmul_rn(
                activation_scale,
                scales[(long)output * k_blocks + block]);
            value = __fadd_rn(value, __fmul_rn((float)dot, combined_scale));
        }
        y[idx] = bias ? __fadd_rn(value, bias[output]) : value;
    }
}
"#;

// Direct fp16-activation x packed-int4 GEMV (decode M=1). Unlike the
// accuracy_level=4 path this performs NO separate int8 activation-quantization
// pass. Packed nibbles are converted in registers and multiplied by fp16
// activations directly. The common fp16-scale path uses half2 accumulation,
// matching the storage precision before an fp32 warp reduction; f32 scales use
// fp32 block accumulation. Both paths round once more to fp16 on write.
// Keep this NVRTC translation unit intact. Its variants share device helpers
// and the exp_cr prelude. Preserve their order and the exact source bytes.
const GEMV_F16_SRC: &str = concat!(
    include_str!("exp_cr.cuh"),
    include_str!("matmul_nbits/gemv_f16.cuh")
);

mod variants;
use variants::*;

thread_local! {
    /// Thread-local rather than a field on the op: `run_bf16` calls the fp16
    /// path synchronously on the calling thread, so the offer cannot outlive
    /// that call or be observed by a concurrent session executing the same
    /// node. Acceptance additionally requires an exact match on the staging
    /// pointer, so an unrelated fp16 node can never claim it.
    static BF16_DIRECT_OUT: std::cell::Cell<Option<Bf16DirectOut>> =
        const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Count of GEMV launches that narrowed straight into a bf16 output. Tests
    /// assert this moves, so a routing change that silently reverts to the
    /// staged cast fails loudly instead of passing on an unexercised equality.
    /// Thread-local like the offer itself, so tests running in parallel cannot
    /// perturb each other's deltas.
    static BF16_DIRECT_OUT_STORES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub struct MatMulNBitsFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for MatMulNBitsFactory {
    fn weight_delivery(&self, node: &Node) -> nxrt_ep_api::NodeWeightDelivery {
        nxrt_ep_api::NodeWeightDelivery::Independent(
            (1..node
                .inputs()
                .len()
                .min(if crate::optimizer::native_pair(node) {
                    8
                } else {
                    6
                }))
                .filter(|&slot| node.inputs()[slot].is_some())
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

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        crate::optimizer::StandaloneCudaRewrite::validate(node)?;
        let arithmetic = crate::optimizer::projection::Arithmetic::read(node);
        let k = required_positive_attr(node, "K")?;
        let n = required_positive_attr(node, "N")?;
        let bits = optional_int_attr(node, "bits")?.unwrap_or(4);
        if !matches!(bits, 4 | 8) {
            return Err(error(format!(
                "MatMulNBits CUDA supports bits in {{4, 8}}, got bits={bits}. Why: the native \
                 kernels implement packed int4 and int8 layouts. How to fix: export bits=4 or \
                 bits=8, or select another execution provider"
            )));
        }
        let weight_prepacked = optional_int_attr(node, "weight_prepacked")?.unwrap_or(0);
        if weight_prepacked != 0 {
            return Err(error(format!(
                "weight_prepacked={weight_prepacked} is unsupported: CUDA only supports the standard (non-prepacked) layout"
            )));
        }
        let block_size = required_positive_attr(node, "block_size")?;
        if block_size < 16 || !block_size.is_power_of_two() {
            return Err(error(format!(
                "block_size must be a power of two and at least 16, got {block_size}"
            )));
        }
        // int8 at block_size==32 uses the tuned four-lane/eight-block GEMV; any
        // other power-of-two int8 block width routes to the model-agnostic
        // general-block-size GEMV/GEMM (both implement the one-byte-per-weight
        // layout), so no int8 block width is rejected here.
        let accuracy_level = node
            .attr("accuracy_level")
            .and_then(|value| value.as_int())
            .unwrap_or(0);

        Ok(Box::new(MatMulNBitsKernel {
            runtime: self.runtime.clone(),
            k,
            n,
            bits: bits as usize,
            block_size,
            accuracy_level,
            round_affine_weights: node
                .attr(nxrt_optimizer::quantized_matmul::ROUND_AFFINE_WEIGHTS)
                .and_then(|attr| attr.as_int())
                == Some(1),
            marlin_repack_cache: marlin_gemm::RepackCache::new(self.runtime.clone()),
            constant_inputs: [false; 8],
            interleaved_weight: arc_swap::ArcSwapOption::empty(),
            fold_bias_post_round: arithmetic.post,
            gate_up_swiglu: arithmetic.pair,
            decomposed_silu: arithmetic.round_sigmoid,
            rmsnorm_prologue: arithmetic.epsilon.is_some(),
            rmsnorm_epsilon: arithmetic.epsilon.unwrap_or(1e-5),
            last_call_capture_safe: AtomicBool::new(false),
            bf16_const_cache: Bf16ConstCache::default(),
        }))
    }
}

/// Per-invocation activation quantization, borrowed from one caller lane.
struct Accuracy4Geometry {
    layout: WorkspaceLayout<2>,
    padded_k: usize,
}

#[derive(Clone, Copy)]
struct Accuracy4Scratch {
    quantized_activation: CUdeviceptr,
    activation_scale: CUdeviceptr,
    padded_k: usize,
}

impl Accuracy4Geometry {
    fn new(k: usize, block_size: usize) -> Result<Self> {
        if k == 0 || block_size == 0 {
            return Err(error(format!(
                "accuracy-4 scratch requires positive K and block_size, got {k}/{block_size}; use valid quantized matrix geometry"
            )));
        }
        let blocks = k.div_ceil(block_size);
        let padded_k = blocks
            .checked_mul(block_size)
            .ok_or_else(|| error("accuracy-4 padded K overflows; reduce K or block_size"))?;
        as_i32("accuracy-4 padded K", padded_k)?;
        let scales = blocks
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| error("accuracy-4 scales byte count overflows; reduce K"))?;
        let activation = std::alloc::Layout::from_size_align(padded_k, 1)
            .map_err(|_| error("accuracy-4 activation exceeds addressable capacity; reduce K"))?;
        let scales = std::alloc::Layout::from_size_align(scales, std::mem::align_of::<f32>())
            .map_err(|_| error("accuracy-4 scales exceed addressable capacity; reduce K"))?;
        Ok(Self {
            layout: WorkspaceLayout::new([activation, scales])?,
            padded_k,
        })
    }

    fn allocation_layout(&self) -> Result<std::alloc::Layout> {
        std::alloc::Layout::from_size_align(self.layout.bytes(), self.layout.alignment())
            .map_err(|_| error("accuracy-4 workspace exceeds addressable capacity; reduce K"))
    }

    fn bind(&self, workspace: Option<WorkspaceView>) -> Result<(Accuracy4Scratch, WorkspaceView)> {
        let [activation,scales]=self.layout.bind(workspace).map_err(|cause|error(format!("cannot bind accuracy-4 quantized activation/scales: {cause}; prepare the complete MatMulNBits requirement")))?;
        let used = WorkspaceView::new(activation.ptr(), self.layout.bytes());
        Ok((
            Accuracy4Scratch {
                quantized_activation: cuptr(activation.ptr().0.cast_const()),
                activation_scale: cuptr(scales.ptr().0.cast_const()),
                padded_k: self.padded_k,
            },
            used,
        ))
    }
}

/// Persistent per-kernel cache of the Float16-staged **constant** inputs on the
/// BFloat16 activation path. A node's scales / zero-point-scales / gamma are
/// immutable weights, but the original `run_bf16` re-cast them from BFloat16 to
/// Float16 into an ephemeral arena on *every* decode step. For Muse-Glimmer that
/// is ~3.3 GB/token of pure-copy traffic (≈25% of the int4 weight traffic) doing
/// nothing but reproducing an identical Float16 buffer. This cache stages each
/// constant once (keyed by its device pointer + element count) and reuses the
/// result across steps. Converting BFloat16→Float16 in one staging pass is
/// byte-identical whether done once or per step, so decode output is unchanged.
#[derive(Debug)]
struct PreparedBf16Constants {
    signature: Vec<(CUdeviceptr, usize)>,
    layout: WorkspaceLayout<BF16_MAX_CACHED_SCALES>,
    allocation: Option<Arc<NativeDeviceAllocation>>,
}

fn bf16_constant_layout(
    consts: &[(CUdeviceptr, usize)],
) -> Result<WorkspaceLayout<BF16_MAX_CACHED_SCALES>> {
    if consts.len() > BF16_MAX_CACHED_SCALES {
        return Err(error(format!(
            "BF16 constant cache received {} operands, capacity is {BF16_MAX_CACHED_SCALES}; use the declared gate/up signature",
            consts.len()
        )));
    }
    let mut regions = [std::alloc::Layout::new::<()>(); BF16_MAX_CACHED_SCALES];
    for (index, &(src, numel)) in consts.iter().enumerate() {
        if numel > i32::MAX as usize {
            return Err(error(format!(
                "BF16 constant cache operand {index} has {numel} elements, exceeding the cast kernel's int32 extent; reduce the constant shape"
            )));
        }
        if numel == 0 {
            continue;
        }
        let bytes = numel.checked_mul(2).ok_or_else(|| error(format!(
            "BF16 constant cache operand {index} byte extent overflows; reduce the constant shape"
        )))?;
        if src == 0 || src.checked_add(bytes as u64).is_none() {
            return Err(error(format!(
                "BF16 constant cache operand {index} at {src:#x} with {bytes} bytes is null or wraps device address space; pass a live BF16 constant span"
            )));
        }
        regions[index] = std::alloc::Layout::from_size_align(bytes, blas::WORKSPACE_ALIGNMENT)
            .map_err(|source| EpError::Backend {
                operation: "plan BF16 constant cache region; reduce the constant shape",
                source: Box::new(source),
            })?;
    }
    WorkspaceLayout::new(regions)
}

impl PreparedBf16Constants {
    fn pointers(&self) -> Result<[CUdeviceptr; BF16_MAX_CACHED_SCALES]> {
        let views =
            self.layout.bind(self.allocation.as_ref().map(|owner| {
                WorkspaceView::new(DevicePtrMut(raw_ptr(owner.ptr())), owner.bytes())
            }))?;
        Ok(std::array::from_fn(|index| {
            if index < self.signature.len() && views[index].bytes() != 0 {
                cuptr(views[index].ptr().0.cast_const())
            } else {
                0
            }
        }))
    }
}

/// A borrowed exact record, kept alive through the consumer's final launch.
/// The pointer array is an invocation-local binding, never cache-owned state.
#[derive(Debug)]
struct Bf16ConstRead {
    _record: arc_swap::Guard<Option<Arc<PreparedBf16Constants>>>,
    pointers: [CUdeviceptr; BF16_MAX_CACHED_SCALES],
}

#[derive(Debug, Default)]
struct Bf16ConstCache {
    current: arc_swap::ArcSwapOption<PreparedBf16Constants>,
}

impl Bf16ConstCache {
    /// Device-independent publication contract, also exercised by Host tests
    /// with genuine zero-element constants (which require no device backing).
    fn get_or_prepare(
        &self,
        consts: &[(CUdeviceptr, usize)],
        capturing: bool,
        validate_capture: impl FnOnce(&PreparedBf16Constants) -> Result<()>,
        prepare: impl FnOnce() -> Result<PreparedBf16Constants>,
    ) -> Result<Bf16ConstRead> {
        let current = self.current.load();
        if let Some(entry) = current.as_ref()
            && entry.signature == consts
        {
            if capturing {
                validate_capture(entry)?;
            }
            let pointers = entry.pointers()?;
            return Ok(Bf16ConstRead {
                _record: current,
                pointers,
            });
        }
        if capturing {
            return Err(error(
                "BF16 constant signature changed during CUDA graph capture; abort recording and eagerly warm the exact constant signature before capture",
            ));
        }
        let candidate = Arc::new(prepare()?);
        let read = Bf16ConstRead {
            _record: arc_swap::Guard::from_inner(Some(Arc::clone(&candidate))),
            pointers: candidate.pointers()?,
        };
        // Return this exact candidate: a reload could bind another caller's
        // signature. No old contents are overwritten or globally drained.
        self.current.store(Some(candidate));
        Ok(read)
    }

    /// Warm calls borrow the prepared record without constructing a signature
    /// Vec or cloning an owner. Capture status is the caller's observation for
    /// this invocation, shared with its workspace ownership validation.
    fn staged(
        &self,
        runtime: &Arc<CudaRuntime>,
        consts: &[(CUdeviceptr, usize)],
        capturing: bool,
    ) -> Result<Bf16ConstRead> {
        self.get_or_prepare(
            consts,
            capturing,
            |entry| {
                if let Some(owner) = &entry.allocation {
                    runtime.require_captured_address_owner(
                        NativeDeviceAllocation::identity(owner),
                        "MatMulNBits BF16 constants",
                    )?;
                }
                Ok(())
            },
            || Self::prepare(runtime, consts),
        )
    }

    fn prepare(
        runtime: &Arc<CudaRuntime>,
        consts: &[(CUdeviceptr, usize)],
    ) -> Result<PreparedBf16Constants> {
        let layout = bf16_constant_layout(consts)?;
        let contextual = |operation, source| EpError::Backend {
            operation,
            source: Box::new(source),
        };
        let allocation = if layout.bytes() == 0 {
            None
        } else {
            Some(NativeDeviceAllocation::allocate_shared(
                runtime,
                layout.bytes(), nxrt_memory_api::MemoryRole::Weights).map_err(|source| contextual(
                "allocate immutable MatMulNBits BF16 constant composite; free device capacity or reduce constant shapes", source,
            ))?)
        };
        let candidate = PreparedBf16Constants {
            signature: consts.to_vec(),
            layout,
            allocation,
        };
        let pointers = candidate.pointers()?;
        for (&(src, numel), dst) in consts.iter().zip(pointers) {
            super::cast::launch_cast_raw(
                runtime, src, DataType::BFloat16, dst, DataType::Float16, numel,
            ).map_err(|source| contextual(
                "convert MatMulNBits BF16 constant candidate; verify live BF16 inputs and CUDA kernel support before warming again", source,
            ))?;
        }
        runtime.staged_warm_cache_mutation("MatMulNBits BF16 constants")?;
        Ok(candidate)
    }

    fn device_graph_resource(&self) -> Option<DeviceGraphResource> {
        self.current
            .load()
            .as_ref()?
            .allocation
            .as_ref()
            .map(NativeDeviceAllocation::device_graph_resource)
    }
}

#[derive(Debug)]
pub struct MatMulNBitsKernel {
    runtime: Arc<CudaRuntime>,
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
    accuracy_level: i64,
    round_affine_weights: bool,
    /// Repacked immutable weights owned by this kernel. Owner scoping prevents a
    /// later kernel from hitting stale contents when CUDA reuses an address.
    marlin_repack_cache: marlin_gemm::RepackCache,
    /// Session-lifetime graph constants. Only proven immutable inputs may enter
    /// the owner-scoped weight-repack or BF16 scale-conversion caches.
    constant_inputs: [bool; MATMUL_MAX_INPUTS],
    /// One prepared conversion, shared with the runtime cache and graph pins.
    /// Warm loads borrow the ArcSwap guard without cache locks or quota work.
    interleaved_weight: arc_swap::ArcSwapOption<crate::interleave_cache::InterleaveEntry>,
    /// Set when this node's bias input came from folding a standalone `Add`
    /// (see [`crate::optimizer::projection::Arithmetic`]). The fp16 GEMV
    /// then reproduces the two-op `fp16(fp16(acc) + bias)` rounding.
    fold_bias_post_round: bool,
    /// Set on a synthetic node produced by
    /// [`crate::optimizer::CudaGateUpSwiGluFusion`]: inputs are
    /// `[x, W_gate, scales_gate, W_up, scales_up]` and the kernel writes
    /// `silu(gate) * up` directly (see [`GATE_UP_SWIGLU_ENTRY`]).
    gate_up_swiglu: bool,
    decomposed_silu: bool,
    /// Set on a general fp16 GEMV whose input activation must be RMS-normalized
    /// in-kernel before the int4 dot, produced by
    /// [`crate::optimizer::CudaSkipRmsNormMatMulFusion`]. The `gamma` weight is
    /// bound at input slot 6 and the kernel reproduces
    /// `skip_rmsnorm_f16_warp_half4` bit-for-bit (see
    /// [`GEMV_F16_SCALES_F16_RMSNORM_ENTRY`]).
    rmsnorm_prologue: bool,
    /// Epsilon copied from the folded `SkipSimplifiedLayerNormalization` node so
    /// the fused prologue reproduces its `1/sqrt(mean_sq + epsilon)`.
    rmsnorm_epsilon: f32,
    last_call_capture_safe: AtomicBool,
    /// Persistent Float16 staging of proven immutable BFloat16 scales, so they
    /// are cast once rather than re-cast every decode step.
    bf16_const_cache: Bf16ConstCache,
}

mod accuracy;
mod dequant;
mod gemv;
mod half_dispatch;
mod marlin;
mod prefill;
mod swiglu;
mod workspace;
impl MatMulNBitsKernel {
    fn finish_call(&self, result: Result<()>) -> Result<()> {
        if result.is_err() {
            self.last_call_capture_safe.store(false, Ordering::Relaxed);
        }
        result
    }

    fn marlin_weight_inputs_constant(&self) -> bool {
        marlin_weight_inputs_are_constant(&self.constant_inputs, self.gate_up_swiglu)
    }

    fn release_marlin_repack_for_decode(&self) {
        // The Marlin repack is a second, tensor-core-layout copy of this op's
        // weights, governed by the native allocation domain and only read by
        // the M > 1 tensor-core GEMM. At decode it is pure device overhead:
        // measured at ~384 MiB on a 1.8B model whose weights are under 1 GiB.
        //
        // The atomic load is the steady-state cost; the drop happens at most
        // once per prefill→decode transition, and a later prefill simply
        // repacks. Never release during capture, where freeing device memory
        // would invalidate the graph.
        if self.marlin_repack_cache.retained_bytes() > 0
            && !self.runtime.is_capturing().unwrap_or(true)
        {
            self.marlin_repack_cache.release_all();
        }
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        self.last_call_capture_safe.store(false, Ordering::Relaxed);
        self.marlin_repack_cache.begin_call();
        let max_inputs = if self.gate_up_swiglu { 8 } else { 7 };
        if !(3..=max_inputs).contains(&inputs.len()) || outputs.len() != 1 {
            return Err(error(format!(
                "expected 3 to {max_inputs} inputs and 1 output, got {} inputs and {} outputs",
                inputs.len(),
                outputs.len()
            )));
        }
        if inputs[0].dtype == DataType::Float16 {
            return self.dispatch_f16(
                inputs,
                outputs,
                self.bind_prefill_workspace(inputs, workspace)?,
            );
        }
        if inputs[0].dtype == DataType::BFloat16 {
            return self.run_bf16(inputs, outputs, workspace);
        }
        require_dtype("A", inputs[0].dtype, DataType::Float32)?;
        require_dtype("B", inputs[1].dtype, DataType::Uint8)?;
        require_dtype("scales", inputs[2].dtype, DataType::Float32)?;
        require_dtype("Y", outputs[0].dtype, DataType::Float32)?;
        let a_shape = inputs[0].shape;
        if a_shape.is_empty() || a_shape[a_shape.len() - 1] != self.k {
            return Err(error(format!(
                "A must have rank >= 1 and last dimension K={}, got {:?}",
                self.k, a_shape
            )));
        }
        let expected_output_shape = [&a_shape[..a_shape.len() - 1], &[self.n]].concat();
        if outputs[0].shape != expected_output_shape {
            return Err(error(format!(
                "Y must have shape {expected_output_shape:?}, got {:?}",
                outputs[0].shape
            )));
        }

        let k_blocks = self.k.div_ceil(self.block_size);
        let blob_size = self.block_size * self.bits / 8;
        require_shape("B", inputs[1].shape, &[self.n, k_blocks, blob_size])?;
        require_flat_or_matrix_shape("scales", inputs[2].shape, self.n, k_blocks)?;

        let zero_points = optional_input(inputs, 3);
        let zp_row_bytes = (k_blocks * self.bits).div_ceil(8);
        if let Some(zp) = zero_points {
            require_dtype("zero_points", zp.dtype, DataType::Uint8)?;
            require_flat_or_matrix_shape("zero_points", zp.shape, self.n, zp_row_bytes)?;
        }

        let group_indices = optional_input(inputs, 4);
        if let Some(g_idx) = group_indices {
            require_dtype("g_idx", g_idx.dtype, DataType::Int32)?;
            if !g_idx.is_contiguous() {
                return Err(error(
                    "g_idx must be contiguous on the CUDA execution provider",
                ));
            }
            let padded_k = k_blocks * self.block_size;
            if g_idx.shape != [self.k] && g_idx.shape != [padded_k] {
                return Err(error(format!(
                    "g_idx must have shape [{}] or [{padded_k}], got {:?}",
                    self.k, g_idx.shape
                )));
            }
            let mut bytes = vec![0u8; g_idx.numel() * 4];
            // SAFETY: `g_idx` is a live contiguous device tensor and `bytes`
            // exactly covers all of its i32 elements.
            unsafe {
                self.runtime
                    .dtoh(&mut bytes, cuptr(g_idx.data_ptr::<u8>() as *const c_void))?
            };
            for (index, value) in bytes.chunks_exact(4).enumerate() {
                let group = i32::from_ne_bytes([value[0], value[1], value[2], value[3]]);
                if group < 0 || group as usize >= k_blocks {
                    return Err(error(format!(
                        "g_idx[{index}]={group} is outside 0..{k_blocks}"
                    )));
                }
            }
        }

        let bias = optional_input(inputs, 5);
        if let Some(bias) = bias {
            require_dtype("bias", bias.dtype, DataType::Float32)?;
            require_shape("bias", bias.shape, &[self.n])?;
        }

        for (name, contiguous) in [
            ("A", inputs[0].is_contiguous()),
            ("B", inputs[1].is_contiguous()),
            ("scales", inputs[2].is_contiguous()),
            (
                "zero_points",
                zero_points.is_none_or(TensorView::is_contiguous),
            ),
            ("g_idx", group_indices.is_none_or(TensorView::is_contiguous)),
            ("bias", bias.is_none_or(TensorView::is_contiguous)),
            ("Y", outputs[0].is_contiguous()),
        ] {
            if !contiguous {
                return Err(error(format!(
                    "{name} must be contiguous on the CUDA execution provider"
                )));
            }
        }

        let m = checked_matmul_rows(a_shape)?;
        let route = f32_matmul_route(
            m,
            self.bits,
            self.accuracy_level,
            self.block_size,
            group_indices.is_some(),
            self.round_affine_weights,
        );
        if route == F32MatMulRoute::Empty {
            return Ok(());
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let mut flops = (m as u64)
                .saturating_mul(self.n as u64)
                .saturating_mul(self.k as u64)
                .saturating_mul(2);
            if bias.is_some() {
                flops = flops.saturating_add((m as u64).saturating_mul(self.n as u64));
            }
            flops
        });
        if route == F32MatMulRoute::Gemv {
            self.last_call_capture_safe.store(true, Ordering::Relaxed);
        }
        if matches!(route, F32MatMulRoute::Gemv | F32MatMulRoute::QuantizedGemv) {
            self.release_marlin_repack_for_decode();
            if self.round_affine_weights {
                return self.launch_f32_gemv(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                    bias,
                    &mut outputs[0],
                    k_blocks,
                    blob_size,
                    zp_row_bytes,
                );
            }
            if self.bits == 4
                && self.block_size == 128
                && let Some(zero_points) = zero_points
            {
                // The asymmetric int4/block-128 fp32 path is the dominant Qwen3
                // decode kernel. Its specialized entry preserves the generic
                // GEMV's arithmetic and reduction order while replacing block
                // division/modulo with shifts, hoisting metadata row bases, and
                // loading each warp's packed nibbles as four aligned u32 words.
                nxrt_ep_api::record_kernel_variant!(
                    "gemv_int4_f32_block128",
                    "M==1 decode: bits=4, block_size=128, asymmetric → specialized \
                     shift-indexed int4 f32 GEMV (bit-identical to the generic path)"
                );
                return self.launch_int4_f32_gemv_block128(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                    bias,
                    &mut outputs[0],
                    k_blocks,
                );
            }
            if self.bits == 8 && self.block_size == 128 && zero_points.is_some() {
                // Qwen3-0.6B's dominant decode kernel: int8, block-128,
                // asymmetric (per-block byte zero point), fp32 activations. The
                // generic f32 GEMV below handles this correctly but pays a
                // per-weight integer divide/modulo, a runtime bit-width branch,
                // and repeated scale/zero-point base recomputation. This
                // specialization folds block_size=128 into a shift and hoists the
                // per-column base while preserving each thread's depth order and
                // fp32 reduction, so its output is bit-for-bit identical. Launch
                // geometry is unchanged (one CTA per column, BLOCK_THREADS lanes,
                // no shared memory or arch-specific instructions) so it stays
                // capture-safe and portable across SM counts and CCs.
                nxrt_ep_api::record_kernel_variant!(
                    "gemv_int8_f32_block128",
                    "M==1 decode: bits=8, block_size=128, asymmetric → specialized \
                     shift-indexed int8 f32 GEMV (bit-identical to the generic path)"
                );
                return self.launch_int8_f32_gemv_block128(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                    bias,
                    &mut outputs[0],
                    k_blocks,
                );
            }
            if self.bits == 8 && self.block_size == 32 {
                nxrt_ep_api::record_kernel_variant!(
                    "gemv_int8_f32",
                    "M==1 decode: bits=8, block_size=32 → direct capture-safe f32 GEMV"
                );
                return self.launch_int8_f32_gemv(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                    bias,
                    &mut outputs[0],
                    k_blocks,
                );
            }
            if self.bits == 8 {
                // int8 at any non-block-32 power-of-two block size: the tuned
                // int8 f32 GEMV bakes in the block-32 geometry, so route to the
                // model-agnostic general f32 GEMV, which derives the block index
                // from the real block_size and accumulates in fp32. accuracy_level
                // 4 (int8-activation) has no block-size-general kernel, so fp32
                // accumulation is used instead (strictly higher precision than the
                // int8-activation reference), keeping the path capture-safe.
                nxrt_ep_api::record_kernel_variant!(
                    "gemv_f32_general_bs_int8",
                    "M==1 decode: bits=8, block_size={} → model-agnostic f32 GEMV \
                     (fp32 accumulation, any power-of-two block_size)",
                    self.block_size
                );
                return self.launch_f32_gemv(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                    bias,
                    &mut outputs[0],
                    k_blocks,
                    blob_size,
                    zp_row_bytes,
                );
            }
            if route == F32MatMulRoute::QuantizedGemv {
                let geometry = Accuracy4Geometry::new(self.k, self.block_size)?;
                let (scratch, used) = geometry.bind(workspace)?;
                if self.runtime.is_capturing()? {
                    self.runtime.require_registered_workspace_capture(
                        used,
                        "MatMulNBits accuracy-4 activation workspace",
                    )?;
                }
                let result = if zero_points.is_none() {
                    nxrt_ep_api::record_kernel_variant!(
                        "gemv_accuracy4_int8",
                        "M==1, int4, accuracy_level=4, block_size=32, symmetric: quantize activation once in caller workspace"
                    );
                    self.launch_accuracy4_gemv(
                        &inputs[0],
                        &inputs[1],
                        &inputs[2],
                        bias,
                        &mut outputs[0],
                        k_blocks,
                        scratch,
                    )
                } else {
                    nxrt_ep_api::record_kernel_variant!(
                        "gemv_accuracy4_blockwise_int8",
                        "M==1, int4, accuracy_level=4, block_size=32, asymmetric: quantize activation once in caller workspace"
                    );
                    self.launch_accuracy4_gemv_blockwise(
                        &inputs[0],
                        &inputs[1],
                        &inputs[2],
                        zero_points,
                        bias,
                        &mut outputs[0],
                        k_blocks,
                        blob_size,
                        zp_row_bytes,
                        scratch,
                    )
                };
                if result.is_ok() {
                    self.last_call_capture_safe.store(true, Ordering::Relaxed);
                }
                return result;
            }
            if self.bits == 4 && self.accuracy_level == 4 {
                // accuracy_level 4 requests int8-quantized activations, but the
                // int8 activation quantum is only calibrated at block_size=32
                // (the size the blockwise/tiled accuracy4 kernels bake in). At
                // larger block sizes (e.g. 128) quantizing the activations to
                // int8 discards enough precision to flip razor-thin decode logit
                // ties and diverge from the fp32 reference, so accumulate the
                // activations in fp32 instead. This mirrors the int8/non-block-32
                // path above and the int8/block-128 specialization: fp32
                // activations are strictly higher precision than the
                // int8-activation reference and match the fp32 oracle stream.
                nxrt_ep_api::record_kernel_variant!(
                    "gemv_f32_general_bs_int4",
                    "M==1 decode: bits=4, accuracy_level==4, block_size={} (≠32) → \
                     model-agnostic f32 GEMV (fp32 activations, higher precision than the \
                     int8-activation reference)",
                    self.block_size
                );
                return self.launch_f32_gemv(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                    bias,
                    &mut outputs[0],
                    k_blocks,
                    blob_size,
                    zp_row_bytes,
                );
            }
            if self.accuracy_level != 4 {
                nxrt_ep_api::record_kernel_variant!(
                    "gemv_f32",
                    "M==1 decode: accuracy_level={} (non-accuracy4) → direct f32 GEMV",
                    self.accuracy_level
                );
                return self.launch_f32_gemv(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                    bias,
                    &mut outputs[0],
                    k_blocks,
                    blob_size,
                    zp_row_bytes,
                );
            }
        }
        if route == F32MatMulRoute::Accuracy4 {
            nxrt_ep_api::record_kernel_variant!(
                "gemm_tiled_accuracy4",
                "M={} (GEMV requires M==1), accuracy_level==4, block_size=32, no g_idx → \
                 tiled accuracy4 GEMM (int8-quantized activations)",
                m
            );
            return self.launch_accuracy4(
                &inputs[0],
                &inputs[1],
                &inputs[2],
                zero_points,
                bias,
                &mut outputs[0],
                m,
                k_blocks,
                blob_size,
                zp_row_bytes,
            );
        }

        nxrt_ep_api::record_kernel_variant!(
            "dequant_cublas_gemm",
            "M={}, accuracy_level={}, g_idx={} → dequantize weights to f32 then cuBLAS GEMM \
             (general prefill / grouped path)",
            m,
            self.accuracy_level,
            group_indices.is_some()
        );

        let geometry = F32DequantGeometry::new(m, self.k, self.n)?;
        let (weight, blas_workspace) = geometry.bind(workspace)?;
        let weight = cuptr(weight.ptr().0.cast_const());
        self.launch_dequant(
            &inputs[1],
            &inputs[2],
            zero_points,
            group_indices,
            weight,
            k_blocks,
            blob_size,
            zp_row_bytes,
        )?;
        let params = GemmParams {
            dtype: GemmDtype::F32,
            a: cuptr(inputs[0].data_ptr::<u8>() as *const c_void),
            b: weight,
            c: cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void),
            m,
            k: self.k,
            n: self.n,
            batch: 1,
            a_batch_stride: geometry.activation_elements,
            b_batch_stride: 0,
            epilogue: bias.map(|bias| GemmEpilogue {
                kind: GemmEpilogueKind::Bias,
                bias: cuptr(bias.data_ptr::<u8>() as *const c_void),
            }),
        };
        // SAFETY: checked input/output spans and a separately bound weight
        // matrix cover the GEMM. BLAS receives only its disjoint suffix. All
        // backing remains caller/provider owned through asynchronous settlement.
        unsafe {
            blas::governed_gemm(
                self.runtime.blas(),
                self.runtime.stream_ptr(),
                &params,
                blas_workspace,
                "MatMulNBits",
            )
        }?;
        self.runtime.synchronize()
    }
}

impl Kernel for MatMulNBitsKernel {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.gate_up_swiglu || self.rmsnorm_prologue || self.fold_bias_post_round
    }
    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if !self.supports_metadata_output_shapes() {
            return Ok(None);
        }
        let x = inputs
            .first()
            .filter(|x| x.present && x.shape.last() == Some(&self.k))
            .ok_or_else(|| {
                error("CUDA packed projection requires an activation with trailing dimension K")
            })?;
        let mut shape = x.shape.to_vec();
        *shape.last_mut().unwrap() = self.n;
        Ok(Some(vec![shape]))
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.interleaved_weight.store(None);
        for (index, is_constant) in self.constant_inputs.iter_mut().enumerate() {
            *is_constant = constant_inputs.get(index).copied().unwrap_or(false);
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.finish_call(self.run(inputs, outputs, None))
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        self.workspace_requirement_for(inputs)
            .map(nxrt_ep_api::WorkspacePreparation::Ready)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.finish_call(self.run(inputs, outputs, workspace))
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        false
    }

    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        let mut resources = self.marlin_repack_cache.device_graph_resources();
        if let Some(resource) = self.bf16_const_cache.device_graph_resource() {
            resources.push(resource);
        }
        if let Some(owner) = self.interleaved_weight.load().as_ref() {
            resources.push(crate::interleave_cache::InterleaveEntry::device_graph_resource(owner));
        }
        resources
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        // The m=1 no-g_idx GEMV uses only launch-time shared memory and a
        // caller-owned accuracy-4 activation workspace; it performs no
        // per-call allocation, D2H, or synchronization. The direct fp16 GEMV is
        // likewise capture-safe: fixed grid/block geometry from the shape
        // signature and register/launch-time-shared scratch.
        //
        // The opt-in Marlin M>1 tensor-core GEMM is ALSO capture-safe once its
        // weights are repacked: its launch grid is a pure function of (M, N) and,
        // on a warm repack-cache hit, the call performs no allocation, D2H, or
        // synchronization. The dispatch records this by storing the cache-warm
        // flag into `last_call_capture_safe`, so a cold (repacking) first call is
        // reported unsupported and only warm replays advertise support — which is
        // exactly what unlocks capture-stable speculative verification at M>1.
        //
        // The portable (non-Marlin) fp16 prefill GEMM remains conservatively
        // unadvertised because variable-M prefill is outside the persistent
        // decode graph and lacks replay coverage; f32 prefill scratch and g_idx
        // validation are also non-capturable.
        if self.last_call_capture_safe.load(Ordering::Relaxed) {
            nxrt_ep_api::CaptureSupport::Supported
        } else {
            nxrt_ep_api::CaptureSupport::unsupported(
                "requires M==1 decode GEMV without group_indices, or a warm-cache Marlin M>1 GEMM; a cold Marlin repack and portable prefill are outside the advertised capture contract and group_indices validation reads D2H",
            )
        }
    }
}

fn optional_input<'a>(inputs: &'a [TensorView<'a>], index: usize) -> Option<&'a TensorView<'a>> {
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

// The RMS-norm prologue accepts an fp16 OR fp32 gamma. Gamma is only a final
// multiplicand (never in the fp32 variance accumulation), so an fp32 gamma is
// numerically safe and lets fp32-gamma exports (e.g. Phi-4-mini) fuse. The
// fused kernels branch on `gamma_is_half` to read gamma at full precision.
fn require_gamma_dtype(got: DataType) -> Result<()> {
    if got != DataType::Float16 && got != DataType::Float32 {
        return Err(error(format!(
            "gamma must have dtype Float16 or Float, got {got:?}"
        )));
    }
    Ok(())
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

fn as_i32(name: &str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| error(format!("{name}={value} exceeds i32")))
}

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("cuda_ep MatMulNBits: {}", message.into()))
}

#[cfg(test)]
mod tests;
