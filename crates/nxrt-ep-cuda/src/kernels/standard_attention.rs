//! Standard `ai.onnx::Attention` (opset 23–26): scaled dot-product attention
//! (SDPA) with multi-head / grouped-query head sharing, an optional additive or
//! boolean attention mask, causal masking, and an in-op KV cache
//! (`past_key`/`past_value` → `present_key`/`present_value`).
//!
//! This is the *standard* ONNX operator, distinct from the private
//! `com.microsoft::FusedAttention` fusion node (see [`super::fused_attention`]),
//! which only reproduces the plain `MatMul → scale → [+mask] → Softmax →
//! MatMul` core the optimizer fuses. Standard `Attention` is a richer op: it
//! reshapes 3D `(batch, seq, hidden)` inputs into heads, supports GQA/MQA head
//! sharing, concatenates a past KV cache, offset-aware causal masking, softcap,
//! and emits up to four outputs (`Y`, `present_key`, `present_value`,
//! `qk_matmul_output`).
//!
//! ## Semantics (per the spec's applied pattern)
//!
//! ```text
//! scores = (Q·√scale) · (K·√scale)ᵀ      # √scale folded into each operand so
//!                                        # extreme magnitudes don't overflow;
//!                                        # scale defaults to 1/sqrt(head_size)
//! scores = softcap · tanh(scores/softcap)  # only when softcap != 0
//! scores = scores + attn_bias            # attn_mask (add/-inf) and causal mask
//! probs  = softmax(scores, axis=-1)      # numerically stable; fully-masked → 0
//! Y      = probs · V
//! ```
//!
//! ## GPU-native execution
//!
//! Unlike a host-staged reference that copies Q/K/V to the CPU, this kernel is
//! GPU-native: Q, K, V, the attention mask, and every bulk output stay resident
//! on the device. Two NVRTC kernels do all the heavy lifting:
//!
//! * `build_kv` gathers each K/V input — handling the 3D→4D head reshape and the
//!   `past ⧺ current` cache concatenation — into a contiguous
//!   `[batch, kv_heads, total_seq, dim]` present buffer (also the `present_key`/
//!   `present_value` outputs when requested).
//! * `attention_row` runs one CUDA block per `(batch, q_head, query)` row: it
//!   computes the scaled QK scores, softcap, the composed causal/pad/attn masks,
//!   a numerically-stable softmax, and the probs·V accumulation, writing `Y`
//!   (and the optional `qk_matmul_output`) directly to device output buffers.
//!
//! Q/K/V, the score/probability tensors, and `nonpad_kv_seqlen` controls all
//! stay device-resident: `prepare_nonpad_controls` derives the per-batch
//! causal `offset` and padding-frontier arrays directly on-device, so neither
//! eager runs nor CUDA-graph capture ever round-trip through host memory.
//!
//! ## Determinism
//!
//! Each score row is reduced in a fixed order: the per-row `QK` dot products and
//! the `probs·V` accumulation each sum in ascending index order within a single
//! thread (bit-identical to the CPU reference), and the softmax max/exp/sum are
//! performed sequentially by the block's lead thread. No atomics contribute to a
//! shared accumulator, so results are byte-identical run to run.
//!
//! ## Versioning
//!
//! `Attention` was added at opset 23 and revised at opsets 24 and 25:
//!
//! * `nonpad_kv_seqlen` (7th input) — an external-cache per-batch valid-token
//!   count — is honored for v24+ and rejected for v23 (it did not exist there).
//! * Inclusive left/right sliding windows are supported from v25.
//!
//! `qk_matmul_output_mode` has the same meaning in each revision: `0` = raw QK, `1` = after
//! softcap (before mask), `2` = after mask+softcap, `3` = after softmax.
//!
//! ## Supported vs. unimplemented
//!
//! * dtype: **f32, f16, and bf16** Q/K/V, cache, additive mask, and outputs.
//!   Q/K/V, cache, and outputs use one dtype; an additive mask may independently
//!   use f32, f16, or bf16. Device f16/bf16 loads and stores are converted around
//!   fp32 score, softmax, and value accumulators.
//! * `qk_matmul_output_mode`: modes **0, 1, 2, 3** implemented per spec; any
//!   other value errors.

use std::borrow::Cow;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use cudarc::driver::sys::CUdeviceptr;
use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::WorkspaceLayout;
use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceLifetime, WorkspaceRequirement, WorkspaceView,
    attention_window::{AttentionWindow, validate_attention_head_attributes},
};
use nxrt_ir::{DataType, Node};

use crate::error::driver_err;
use crate::runtime::{CudaRuntime, cuptr};

const BLOCK: u32 = 256;
/// Threads per block for `attention_row` (one block services one score row).
const ROW_THREADS: u32 = 128;

/// Threads-per-block for `attention_row`, selected by query length.
///
/// `attention_row` launches one block per (batch, q_head, query) row. In the
/// decode regime (q_seq == 1) the grid is only `batch * q_heads` blocks (16 for
/// a 16-head model), so the kernel is badly under-occupied and memory-latency
/// bound on the per-key K/V load chains. Giving each block more warps lets it
/// hide that latency without changing any reduction order, so the result stays
/// byte-identical.
fn attention_row_threads(is_decode: bool) -> u32 {
    if is_decode { 256 } else { ROW_THREADS }
}

/// Upper bound on FlashDecoding key-splits per row (keeps the combine's per-row
/// loop and the partial-output scratch small while still filling the machine).
const ATTN_SPLIT_MAX_SPLITS: u64 = 64;
/// Threads per block for the `attention_split` / `attention_combine` kernels.
const ATTN_SPLIT_THREADS: u32 = 256;
/// Adaptive split-KV target: total `attention_split` blocks
/// (`total_rows * num_splits`) to aim for so the launch fills roughly one full
/// occupancy wave of the machine (~4 resident CTAs on each of the 132 H200 SMs).
/// The decode split kernel is memory-latency bound, so an ncu + E2E chunk sweep
/// on V2-Lite showed the optimum is ~this many blocks (grid ~512 at deep
/// context), NOT one block per SM: at deep context a grid of 132 blocks
/// (`chunk`=512) leaves the SMs latency-starved and is ~5% slower than a grid of
/// 512 (`chunk`=128). Targeting a whole wave keeps enough resident CTAs per SM
/// to hide the KV-load latency.
const ATTN_SPLIT_TARGET_BLOCKS: u64 = 512;
/// Floor on keys per split for the adaptive sizing: never split so finely that a
/// split covers fewer than this many keys. Also the byte-identity margin — any
/// live context `<= ATTN_SPLIT_MIN_CHUNK` stays on the single-split bit-exact
/// fast path (the V2-Lite golden 24-tok decode lock sits well under this).
const ATTN_SPLIT_MIN_CHUNK: u64 = 128;

/// FlashDecoding split-KV configuration for one decode launch, or `None` when
/// the monolithic `attention_row` kernel should be used instead.
///
/// The decode grid is only `batch*q_heads` blocks (~16), so `attention_row`
/// leaves ~116 of 132 SMs idle and is memory-latency bound. Splitting each row's
/// key reduction across `num_splits` blocks fills the machine at wide context,
/// where `attention_row` is the #1 decode kernel (~40% of decode time).
///
/// `num_splits` is derived purely from the fixed physical KV capacity `cap` and
/// the fixed row count `total_rows` (never the live sequence length), so the
/// launch geometry — and the decision to split at all — is identical under eager
/// and CUDA-graph capture. The keys-per-split `chunk` follows from `num_splits`:
/// when the live `total_seq <= chunk` only split 0 is active and reproduces
/// `attention_row` bit-for-bit, so short-context decode stays byte-identical;
/// only genuinely wide context reorders the fp32 accumulation (validated to the
/// f64 oracle tolerance).
///
/// Adaptive sizing: aim for `ATTN_SPLIT_TARGET_BLOCKS` total blocks
/// (`total_rows * num_splits`) so the launch fills ~one occupancy wave, but never
/// split a row into pieces smaller than `ATTN_SPLIT_MIN_CHUNK` keys (which would
/// starve each split of work and lower the byte-identity threshold). For
/// V2-Lite's 16 decode rows this lands `num_splits` near 32 (grid ~512, the
/// measured optimum) at deep context and scales down gracefully at shallow
/// context, where `cap` alone caps the useful split count.
fn attention_split_config(
    is_decode: bool,
    dev_length_eligible: bool,
    is_causal: bool,
    want_qk: bool,
    cap: u64,
    total_rows: u64,
    _v_head_size: u64,
) -> Option<(u64, u64)> {
    // Split only on the capture-safe fixed-capacity decode route, and never when
    // the raw QK scores are an observable output (the score scratch is reused as
    // per-key storage inside the split kernel).
    //
    // Also never for the causal form. The multi-split path reorders the fp32
    // key reduction (chunk-local online softmax merged by `attention_combine`)
    // versus the monolithic `attention_row` serial ascending reduction. That is
    // a legitimately different — but not bit-identical — fp32 result, and at a
    // near-tie between the top-1 and top-2 logits it can flip the greedy argmax.
    // The monolithic reduction is the reference: it matches both the parent CUDA
    // build and an independent CPU dense-prefill oracle token-for-token, whereas
    // the split reduction diverges at such a tie (measured on granite-1b: the
    // decode stream flips at the first near-tie once causal decode is routed
    // through the split kernel). The non-causal fixed-capacity decode has always
    // taken the split path, so its byte-identity baseline already includes it;
    // gating the causal form out keeps the newly capture-enabled causal decode
    // bit-for-bit equal to the pre-capture monolithic path while still capturing
    // (the split is a throughput optimization, not a capture requirement).
    if !is_decode || !dev_length_eligible || is_causal || want_qk || cap == 0 {
        return None;
    }
    attention_split_geometry(cap, total_rows)
}

/// Use fixed capacity and row count so the geometry is stable across replays.
fn attention_split_geometry(cap: u64, total_rows: u64) -> Option<(u64, u64)> {
    if cap == 0 {
        return None;
    }
    let rows = total_rows.max(1);
    let target_splits = ATTN_SPLIT_TARGET_BLOCKS.div_ceil(rows);
    let splits_by_cap = cap.div_ceil(ATTN_SPLIT_MIN_CHUNK);
    let num_splits = target_splits
        .min(splits_by_cap)
        .clamp(1, ATTN_SPLIT_MAX_SPLITS);
    // A single split is just the monolithic kernel plus combine overhead.
    if num_splits < 2 {
        return None;
    }
    // Keys per split; the single-split fast path triggers when total_seq <= chunk.
    let chunk = cap.div_ceil(num_splits);
    Some((num_splits, chunk))
}

/// Floats of split-KV partial scratch for `num_splits` splits over `total_rows`
/// decode rows: 2 metadata floats (running max + sum) plus `v_head_size`
/// unnormalized P·V floats per (row, split) partial.
fn attention_split_scratch_bytes(
    num_splits: u64,
    total_rows: u64,
    v_head_size: u64,
) -> Result<usize> {
    let bytes = v_head_size.checked_add(2)
        .and_then(|columns| columns.checked_mul(total_rows))
        .and_then(|elements| elements.checked_mul(num_splits))
        .and_then(|elements| elements.checked_mul(4))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .filter(|bytes| *bytes <= isize::MAX as usize)
        .ok_or_else(|| EpError::KernelFailed("Attention: split-KV workspace exceeds addressable capacity; reduce the decode geometry".into()))?;
    Ok(bytes)
}
const ATTENTION_MODULE: &str = "standard_attention_f32_f16_bf16_v6";
const ATTENTION_SOURCE: &str = include_str!("standard_attention/attention_source.cuh");

/// Return the claim-time denial for Attention's positional input contract.
///
/// An omitted optional input is represented by [`DataType::Undefined`]. Keep
/// that distinct from a supplied tensor so absent mask/cache/length slots are
/// accepted without weakening dtype checks for tensors that are present.
pub(crate) fn unsupported_reason(
    node: &Node,
    opset: u64,
    input_dtypes: &[DataType],
    q_rank: Option<usize>,
) -> Option<Cow<'static, str>> {
    if let Err(error) = validate_attention_attributes(node, opset, q_rank) {
        return Some(Cow::Owned(error.to_string()));
    }
    if let Err(error) = AttentionWindow::from_node(node, opset) {
        return Some(Cow::Owned(error.to_string()));
    }
    let dtype_at = |index: usize| {
        input_dtypes
            .get(index)
            .copied()
            .unwrap_or(DataType::Undefined)
    };
    let floating_denial = |dtype| {
        let dtype = match dtype {
            DataType::Float16 => "f16".into(),
            DataType::BFloat16 => "bf16".into(),
            other => format!("{other:?}"),
        };
        Cow::Owned(format!(
            "Attention: dtype {dtype} not supported on CUDA (supported: f32, f16, bf16)"
        ))
    };

    for index in 0..3 {
        let dtype = dtype_at(index);
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Some(floating_denial(dtype));
        }
    }
    if dtype_at(1) != dtype_at(0) || dtype_at(2) != dtype_at(0) {
        return Some(Cow::Borrowed(
            "Attention: Q, K, and V must use the same floating dtype on CUDA",
        ));
    }

    let mask_dtype = dtype_at(3);
    if !matches!(
        mask_dtype,
        DataType::Undefined
            | DataType::Bool
            | DataType::Float32
            | DataType::Float16
            | DataType::BFloat16
    ) {
        return Some(Cow::Owned(format!(
            "Attention: attn_mask dtype {mask_dtype:?} not supported (expected bool, f32, f16, or bf16 when provided)"
        )));
    }
    let past_key_dtype = dtype_at(4);
    let past_value_dtype = dtype_at(5);
    for dtype in [past_key_dtype, past_value_dtype] {
        if dtype != DataType::Undefined
            && !matches!(
                dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
        {
            return Some(floating_denial(dtype));
        }
        if dtype != DataType::Undefined && dtype != dtype_at(0) {
            return Some(Cow::Borrowed(
                "Attention: Q/K/V and past_key/past_value must use the same floating dtype on CUDA",
            ));
        }
    }
    let has_past_key = past_key_dtype != DataType::Undefined;
    let has_past_value = past_value_dtype != DataType::Undefined;
    if has_past_key != has_past_value {
        return Some(Cow::Borrowed(
            "Attention: past_key and past_value must be provided together",
        ));
    }

    let nonpad_dtype = dtype_at(6);
    if !matches!(nonpad_dtype, DataType::Undefined | DataType::Int64) {
        return Some(Cow::Owned(format!(
            "Attention: nonpad_kv_seqlen dtype {nonpad_dtype:?} not supported (expected int64 when provided)"
        )));
    }
    let has_nonpad = nonpad_dtype != DataType::Undefined;
    if has_nonpad && opset < 24 {
        return Some(Cow::Borrowed(
            "Attention: nonpad_kv_seqlen was added in opset 24 and is not valid for opset 23",
        ));
    }
    if has_nonpad && has_past_key {
        return Some(Cow::Borrowed(
            "Attention: nonpad_kv_seqlen must not be used together with past_key/past_value",
        ));
    }

    None
}

/// f32/f16/bf16 standard-`Attention` kernel carrying the resolved attributes.
pub struct StandardAttentionKernel {
    runtime: Arc<CudaRuntime>,
    narrow_kv_storage: bool,
    recorded_singleton_flash: bool,
    /// Explicit score scale; `None` → default `1/sqrt(head_size)`.
    scale: Option<f32>,
    is_causal: bool,
    window: AttentionWindow,
    q_num_heads: Option<usize>,
    kv_num_heads: Option<usize>,
    qk_matmul_output_mode: i64,
    /// Softcap value; `0.0` disables it.
    softcap: f32,
    /// Compiled positional output presence; omitted outputs need temporary KV
    /// backing and must not be confused with unresolved output shapes.
    output_slots: [bool; 4],
    /// The registered schema revision this kernel serves (23, 24 or 25).
    /// Controls `nonpad_kv_seqlen` acceptance (opset 24+ only).
    since_version: u32,
    /// Only capture readiness is retained; scratch belongs to the caller lane.
    warm_state: Mutex<Option<StdAttnCaptureSignature>>,
}

/// Decode signature warmed as capture-safe. A subsequent capture pass reuses
/// the borrowed workspace layout prepared for this shape.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StdAttnCaptureSignature {
    dtype: DataType,
    inputs: Vec<(DataType, Vec<usize>, bool)>,
    outputs: Vec<(DataType, Vec<usize>)>,
    batch: usize,
    q_heads: usize,
    kv_heads: usize,
    q_seq: usize,
    key_cap: usize,
    head_size: usize,
    v_head_size: usize,
    workspace_base: usize,
    workspace_bytes: usize,
    split: Option<(u64, u64)>,
    default_offset: i64,
}

/// Alignment of the governed default-domain `Attention` score buffer (#736),
/// matching the executor's 256-byte device-allocation granularity.
const STD_SCORES_ALIGN: usize = 256;

#[cfg(test)]
const SCORES: usize = 0;
#[cfg(test)]
const DEVICE_LENGTH: usize = 1;
#[cfg(test)]
const OFFSETS: usize = 2;
#[cfg(test)]
const PAD_LIMITS: usize = 3;
#[cfg(test)]
const STAGED_KEY: usize = 4;
#[cfg(test)]
const STAGED_VALUE: usize = 5;
#[cfg(test)]
const PRESENT_KEY: usize = 6;
#[cfg(test)]
const PRESENT_VALUE: usize = 7;
#[cfg(test)]
const SPLIT_PARTIALS: usize = 8;
mod workspace;
pub(crate) use workspace::*;

mod factory;
pub use factory::*;

impl StandardAttentionKernel {
    fn mask_can_supply_length(&self) -> bool {
        self.window.allows_capacity_mask_frontier(self.is_causal)
    }

    /// Launch `build_kv` to gather a K/V input (plus an optional past cache)
    /// into a contiguous `[batch, heads, total_seq, dim]` present buffer at
    /// `out_ptr`.
    #[allow(clippy::too_many_arguments)]
    fn launch_build_kv(
        &self,
        past_ptr: CUdeviceptr,
        cur_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        has_past: bool,
        cur_is_3d: bool,
        past_is_3d: bool,
        dtype: i32,
        batch: usize,
        heads: usize,
        past_seq: usize,
        cur_seq: usize,
        total_seq: usize,
        dim: usize,
        out_cap: usize,
        past_cap: usize,
        write_start: usize,
        dev_len: CUdeviceptr,
    ) -> Result<()> {
        // With a device length the append rebuilds exactly `cur_seq` rows into
        // their fixed slot, so the element count (and thus grid geometry) is
        // host-constant regardless of the growing valid length.
        let span = if dev_len != 0 {
            cur_seq
        } else {
            total_seq.saturating_sub(write_start)
        };
        let elements =
            std_attention_elements(&[batch, heads, span, dim], "build-KV launch")? as u64;
        if elements == 0 {
            return Ok(());
        }
        let func = self
            .runtime
            .nvrtc_function(ATTENTION_MODULE, ATTENTION_SOURCE, "build_kv")?;
        let has_past_i = i32::from(has_past);
        let cur_is_3d_i = i32::from(cur_is_3d);
        let past_is_3d_i = i32::from(past_is_3d);
        let batch = batch as u64;
        let heads = heads as u64;
        let past_seq = past_seq as u64;
        let cur_seq = cur_seq as u64;
        let total_seq = total_seq as u64;
        let dim = dim as u64;
        let out_cap = out_cap as u64;
        let past_cap = past_cap as u64;
        let write_start = write_start as u64;
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder
            .arg(&past_ptr)
            .arg(&cur_ptr)
            .arg(&out_ptr)
            .arg(&dtype)
            .arg(&has_past_i)
            .arg(&cur_is_3d_i)
            .arg(&past_is_3d_i)
            .arg(&batch)
            .arg(&heads)
            .arg(&past_seq)
            .arg(&cur_seq)
            .arg(&total_seq)
            .arg(&dim)
            .arg(&out_cap)
            .arg(&past_cap)
            .arg(&write_start)
            .arg(&elements)
            .arg(&dev_len);
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (
                    elements.div_ceil(BLOCK as u64).clamp(1, 65_535) as u32,
                    1,
                    1,
                ),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch build_kv", error))
        .map(|_| ())
    }

    /// Scan the additive attention-mask bias for its valid-length frontier and
    /// write it to `out_len` (a device `i32`). One launch of a single thread;
    /// used by the capture-safe decode path so the growing length is read from
    /// device memory rather than host shape metadata.
    #[allow(clippy::too_many_arguments)]
    fn launch_derive_len(
        &self,
        mask_ptr: CUdeviceptr,
        mask_kind: i32,
        batch: usize,
        key_len: u64,
        row_base: u64,
        batch_stride: u64,
        out_len: CUdeviceptr,
    ) -> Result<()> {
        let grid_x = u32::try_from(batch.max(1)).map_err(|_| {
            EpError::KernelFailed("Attention: batch exceeds CUDA grid limit for derive_len".into())
        })?;
        let func = self
            .runtime
            .nvrtc_function(ATTENTION_MODULE, ATTENTION_SOURCE, "derive_len")?;
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder
            .arg(&mask_ptr)
            .arg(&mask_kind)
            .arg(&key_len)
            .arg(&row_base)
            .arg(&batch_stride)
            .arg(&out_len);
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid_x, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch derive_len", error))
        .map(|_| ())
    }
}

impl StandardAttentionKernel {
    fn validate_capture_signature(
        state: &Option<StdAttnCaptureSignature>,
        signature: &StdAttnCaptureSignature,
    ) -> Result<()> {
        let ready = state.as_ref().ok_or_else(|| {
            EpError::KernelFailed(
                "Attention: CUDA graph capture began without a successful warmed decode \
                 signature. HOW: run the exact fixed-capacity decode call eagerly before \
                 capture."
                    .into(),
            )
        })?;
        if *ready != *signature {
            return Err(EpError::KernelFailed(format!(
                "Attention: signature changed during CUDA graph capture: warmed={ready:?}, \
                 current={signature:?}. HOW: abort capture and warm the exact replacement.",
            )));
        }
        Ok(())
    }

    pub(crate) fn new_recorded_external(
        runtime: Arc<CudaRuntime>,
        recorded_singleton_flash: bool,
    ) -> Self {
        Self {
            runtime,
            narrow_kv_storage: true,
            recorded_singleton_flash,
            scale: None,
            is_causal: false,
            window: AttentionWindow::default(),
            q_num_heads: None,
            kv_num_heads: None,
            qk_matmul_output_mode: 0,
            softcap: 0.,
            output_slots: [true, false, false, false],
            since_version: 25,
            warm_state: Mutex::new(None),
        }
    }

    pub(crate) fn prepare_recorded_external(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        prepared: WorkspaceView,
    ) -> Result<()> {
        self.run_inner(inputs, outputs, Some(prepared), true)
    }

    pub(crate) fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        prepared: Option<WorkspaceView>,
    ) -> Result<()> {
        self.run_inner(inputs, outputs, prepared, false)
    }

    fn run_inner(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        prepared: Option<WorkspaceView>,
        prepare_recording: bool,
    ) -> Result<()> {
        let mut warm_state = self.warm_state.lock().map_err(|_| {
            EpError::KernelFailed(
                "Attention: warm-state lock poisoned; recreate the kernel before execution".into(),
            )
        })?;
        // Invalidate before validation or submission. Only a successful exact
        // invocation republishes readiness; errors cannot retain stale proof.
        let prior_signature = warm_state.take();
        let capturing = self.runtime.is_capturing()?;
        if self.recorded_singleton_flash && !prepare_recording && !capturing {
            return Err(EpError::KernelFailed(
                "CUDA singleton Flash is available only in the retained fixed-pair recorder; use the configured Native Device replay plan".into(),
            ));
        }
        check_arity("Attention", inputs, outputs, 3, 7, 1)?;
        if outputs.len() > 4 {
            return Err(EpError::KernelFailed(format!(
                "Attention: received {} output slots, expected at most four positional outputs; use the declared Y/present-key/present-value/QK slots",
                outputs.len()
            )));
        }
        let output_metadata: [_; 4] = std::array::from_fn(|index| {
            outputs
                .get(index)
                .map(OutputMetadata::from_view)
                .unwrap_or(OutputMetadata::Absent)
        });
        let dtype = inputs[0].dtype;
        let kv_dtype = inputs[1].dtype;
        if inputs[2].dtype != kv_dtype
            || if self.narrow_kv_storage {
                !is_narrow_kv_storage(dtype, kv_dtype)
            } else {
                dtype != kv_dtype
            }
        {
            return Err(EpError::KernelFailed(format!(
                "CUDA Attention cannot execute Q/K/V types {:?}/{:?}/{:?} in this kernel; bind matching storage for K/V and use the compiled query precision",
                dtype, kv_dtype, inputs[2].dtype,
            )));
        }
        validate_std_attention_outputs(self.output_slots, &output_metadata, (dtype, kv_dtype))?;
        // Inputs and launches are strictly ordered on the EP stream with no
        // host readbacks.

        let q_rank = inputs[0].shape.len();
        validate_attention_head_attributes(
            u64::from(self.since_version),
            Some(q_rank),
            self.q_num_heads.is_some(),
            self.kv_num_heads.is_some(),
        )?;
        let q = resolve_bhsd(&inputs[0], "Q", self.q_num_heads)?;
        let k_cur = resolve_bhsd(&inputs[1], "K", self.kv_num_heads)?;
        let v_cur = resolve_bhsd(&inputs[2], "V", self.kv_num_heads)?;
        let encode_dtype = |dtype| match dtype {
            DataType::Float32 => 0,
            DataType::Float16 => 1,
            _ => 2,
        };
        let dtype_code = encode_dtype(dtype);
        let kv_dtype_code = encode_dtype(kv_dtype);
        let element_bytes = kv_dtype.storage_bytes(1);

        // Optional past KV cache (inputs 4 and 5). They must be used together.
        // Presence is decided by input-slot binding (a null "absent" view for an
        // omitted optional input), NOT by an empty shape — a genuinely present
        // rank-0 tensor also has an empty shape but must not be treated as
        // absent.
        let has_past_key = inputs.len() > 4 && !inputs[4].is_absent();
        let has_past_value = inputs.len() > 5 && !inputs[5].is_absent();
        if has_past_key != has_past_value {
            return Err(EpError::KernelFailed(
                "Attention: past_key and past_value must be provided together".into(),
            ));
        }
        let past_key = if has_past_key {
            Some(resolve_bhsd(&inputs[4], "past_key", self.kv_num_heads)?)
        } else {
            None
        };
        let past_value = if has_past_value {
            Some(resolve_bhsd(&inputs[5], "past_value", self.kv_num_heads)?)
        } else {
            None
        };
        if has_past_key && (inputs[4].dtype != kv_dtype || inputs[5].dtype != kv_dtype) {
            return Err(EpError::KernelFailed(
                "CUDA Attention requires past_key/past_value to use the same storage dtype as current K/V; bind the original cache dtype".into(),
            ));
        }
        let key_past_seq = past_key.as_ref().map(|p| p.seq).unwrap_or(0);
        let value_past_seq = past_value.as_ref().map(|p| p.seq).unwrap_or(0);

        // Preserve the concat compatibility checks (past vs current dims).
        if let Some(past) = &past_key
            && (past.batch != k_cur.batch || past.heads != k_cur.heads || past.dim != k_cur.dim)
        {
            return Err(EpError::KernelFailed(format!(
                "Attention: past_key dims (b={},h={},d={}) incompatible with current \
                 (b={},h={},d={})",
                past.batch, past.heads, past.dim, k_cur.batch, k_cur.heads, k_cur.dim
            )));
        }
        if let Some(past) = &past_value
            && (past.batch != v_cur.batch || past.heads != v_cur.heads || past.dim != v_cur.dim)
        {
            return Err(EpError::KernelFailed(format!(
                "Attention: past_value dims (b={},h={},d={}) incompatible with current \
                 (b={},h={},d={})",
                past.batch, past.heads, past.dim, v_cur.batch, v_cur.heads, v_cur.dim
            )));
        }

        // `nonpad_kv_seqlen` (7th input, opset 24+): per-batch count of valid
        // (non-padding) KV tokens, used when the KV cache lives outside the op.
        // It shifts the causal frontier by `nonpad_kv_seqlen[b] - q_seq` and is
        // mutually exclusive with an in-op past cache.
        let has_nonpad = inputs.len() > 6 && !inputs[6].is_absent();
        if has_nonpad && self.since_version < 24 {
            return Err(EpError::KernelFailed(
                "Attention: the optional `nonpad_kv_seqlen` input was added in opset 24 and is \
                 not valid for opset 23"
                    .into(),
            ));
        }
        if has_nonpad && (has_past_key || has_past_value) {
            return Err(EpError::KernelFailed(
                "Attention: `nonpad_kv_seqlen` must not be used together with past_key/past_value \
                 (external vs. in-op KV cache)"
                    .into(),
            ));
        }
        let nonpad_ptr: Option<CUdeviceptr> = if has_nonpad {
            let view = &inputs[6];
            if view.dtype != DataType::Int64 {
                return Err(EpError::KernelFailed(
                    "Attention: nonpad_kv_seqlen must be int64".into(),
                ));
            }
            if !view.is_contiguous() {
                return Err(EpError::KernelFailed(
                    "Attention: non-contiguous inputs are not supported".into(),
                ));
            }
            if view.numel() != q.batch {
                return Err(EpError::KernelFailed(format!(
                    "Attention: nonpad_kv_seqlen length {} must equal batch_size {}",
                    view.numel(),
                    q.batch
                )));
            }
            Some(cuptr(view.data_ptr::<u8>() as *const c_void))
        } else {
            None
        };

        let batch = q.batch;
        let q_heads = q.heads;
        let q_seq = q.seq;
        let head_size = q.dim;
        let kv_heads = k_cur.heads;
        let total_seq = key_past_seq.checked_add(k_cur.seq).ok_or_else(|| {
            EpError::KernelFailed(
                "Attention: total key length overflow; reduce the cache shape".into(),
            )
        })?;
        let value_total_seq = value_past_seq.checked_add(v_cur.seq).ok_or_else(|| {
            EpError::KernelFailed(
                "Attention: total value length overflow; reduce the cache shape".into(),
            )
        })?;
        let v_head_size = v_cur.dim;

        if k_cur.dim != head_size {
            return Err(EpError::KernelFailed(format!(
                "Attention: Q head_size {head_size} != K head_size {}",
                k_cur.dim
            )));
        }
        if value_total_seq != total_seq {
            return Err(EpError::KernelFailed(format!(
                "Attention: present_key seq {total_seq} != present_value seq {value_total_seq}"
            )));
        }
        if k_cur.batch != batch || v_cur.batch != batch {
            return Err(EpError::KernelFailed(
                "Attention: Q, K, V must share the batch dimension".into(),
            ));
        }
        if kv_heads == 0 || q_heads % kv_heads != 0 {
            return Err(EpError::KernelFailed(format!(
                "Attention: q_num_heads {q_heads} must be a positive multiple of kv_num_heads \
                 {kv_heads} (MHA/GQA/MQA)"
            )));
        }
        let group = q_heads / kv_heads;

        let scale = self
            .scale
            .unwrap_or_else(|| 1.0 / (head_size as f32).sqrt());
        // Fold `sqrt(scale)` into each Q and K operand so the dot product is
        // `(Q·√scale)·(K·√scale)` rather than `scale·(Q·K)`. This matches the
        // spec's `Q*sqrt(scale)`, `K*sqrt(scale)` pattern and avoids overflowing
        // an intermediate `Q·Kᵀ` for extreme magnitudes.
        let sqrt_scale = scale.sqrt();

        // Resolve the attention mask (input 3), if present. Its bytes stay on
        // the device; only the broadcast metadata is read on the host. Presence
        // is decided by input-slot binding, so a rank-0 (scalar) mask is honored
        // rather than mistaken for an omitted input.
        let mask = if inputs.len() > 3 && !inputs[3].is_absent() {
            let m = &inputs[3];
            if !m.is_contiguous() {
                return Err(EpError::KernelFailed(
                    "Attention: non-contiguous inputs are not supported".into(),
                ));
            }
            let rank = m.shape.len();
            if rank > 4 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: attn_mask rank {rank} is not supported (max 4)"
                )));
            }
            // Right-align the mask dims against [b, h, i, j]; missing leading
            // axes broadcast (size 1).
            let mut dims = [1u64; 4];
            for (k, &d) in m.shape.iter().enumerate() {
                dims[4 - rank + k] = d as u64;
            }
            let kind = match m.dtype {
                DataType::Bool => 2,
                DataType::Float32 => 1,
                DataType::Float16 => 3,
                DataType::BFloat16 => 4,
                other => {
                    return Err(EpError::KernelFailed(format!(
                        "Attention: attn_mask dtype {other:?} not supported (expected bool, f32, f16, or bf16)"
                    )));
                }
            };
            MaskMeta {
                ptr: cuptr(m.data_ptr::<u8>() as *const c_void),
                kind,
                rank: rank as i32,
                dims,
            }
        } else {
            MaskMeta {
                ptr: 0,
                kind: 0,
                rank: 0,
                dims: [1u64; 4],
            }
        };

        // Validate output slots up front (before any device work) so shape
        // errors surface cleanly.
        let y_expected = std_attention_elements(&[batch, q_seq, q_heads, v_head_size], "Y")?;
        std_attention_stage_bytes(y_expected, element_bytes)?;
        let y_ptr = output_ptr(&mut outputs[0], dtype, y_expected)?;
        let want_present_key = self.output_slots[1];
        let want_present_value = self.output_slots[2];
        let want_qk = self.output_slots[3];
        let meta = |slot: usize| {
            let view = &inputs[slot];
            TensorMetadata::new(view.dtype, view.shape, !view.is_absent())
        };
        let read_external = reads_external_fp16_cache(
            dtype,
            meta(1),
            meta(2),
            inputs.get(3).map(|_| meta(3)),
            has_past_key,
            has_nonpad,
            self.output_slots,
        );
        if read_external {
            check_external_fp16_mask(inputs[3].shape, [batch, q_heads, q_seq, total_seq])?;
            if v_cur.heads != kv_heads {
                return Err(EpError::KernelFailed(format!(
                    "CUDA StorageAttention: external K/V head counts differ ({kv_heads}/{}); bind the matching fixed-capacity owners",
                    v_cur.heads
                )));
            }
        }
        // Physical per-head seq capacity of the bound present K/V slots (their
        // stride when exposed at fixed capacity). Zero for dense/unbound slots.
        let present_key_phys = if want_present_key && outputs[1].shape.len() == 4 {
            outputs[1].shape[2]
        } else {
            0
        };
        let present_value_phys = if want_present_value && outputs[2].shape.len() == 4 {
            outputs[2].shape[2]
        } else {
            0
        };
        // Frozen (fixed-capacity) KV binding: the past K/V *input* is bound at its
        // physical capacity too (extent == present capacity), so its tensor
        // extent no longer reports the valid past length — that length now lives
        // on-device (the attention-mask frontier scanned by `derive_len`). This
        // is what makes the decode step carry no growing logical input shape, so
        // whole-step CUDA-graph capture stays shape-static. The eager-growing
        // path (past extent < present capacity, exercised by the unit tests with
        // explicit shapes) keeps host-derived lengths and is left untouched.
        let kv_frozen = self.mask_can_supply_length()
            && !want_qk
            && has_past_key
            && has_past_value
            && present_key_phys > 0
            && present_value_phys > 0
            && key_past_seq >= present_key_phys
            && value_past_seq >= present_value_phys;
        // Fixed-capacity KV: a bound present K/V output may be exposed at its
        // physical capacity (seq stride > valid length) so the cache lives at a
        // constant per-head slot and the new token is appended without
        // restriding the prior rows. `*_cap` is that per-head seq stride; it
        // collapses to the valid length for dense (non-capacity) present slots,
        // preserving the legacy contiguous layout. When the binding is frozen
        // the host cannot see the valid length, so it sizes everything to the
        // physical capacity and the device length bounds the actual compute.
        let (key_cap, value_cap, total_seq, value_total_seq) = if kv_frozen {
            (
                present_key_phys,
                present_value_phys,
                present_key_phys,
                present_value_phys,
            )
        } else {
            let key_cap = if want_present_key && outputs[1].shape.len() == 4 {
                outputs[1].shape[2].max(total_seq)
            } else {
                total_seq
            };
            let value_cap = if want_present_value && outputs[2].shape.len() == 4 {
                outputs[2].shape[2].max(value_total_seq)
            } else {
                value_total_seq
            };
            (key_cap, value_cap, total_seq, value_total_seq)
        };
        if key_cap != value_cap {
            return Err(EpError::KernelFailed(format!(
                "Attention: key/value physical capacities {key_cap}/{value_cap} differ; use the same per-head sequence capacity for both caches"
            )));
        }
        let present_key_expected =
            std_attention_elements(&[batch, kv_heads, key_cap, head_size], "present key")?;
        let present_value_expected =
            std_attention_elements(&[batch, kv_heads, value_cap, v_head_size], "present value")?;
        let qk_expected = std_attention_elements(&[batch, q_heads, q_seq, total_seq], "QK output")?;

        let present_key_out = if want_present_key {
            Some(output_ptr(&mut outputs[1], kv_dtype, present_key_expected)?)
        } else {
            None
        };
        let present_value_out = if want_present_value {
            Some(output_ptr(
                &mut outputs[2],
                kv_dtype,
                present_value_expected,
            )?)
        } else {
            None
        };
        let qk_ptr = if want_qk {
            output_ptr(&mut outputs[3], dtype, qk_expected)?
        } else {
            0
        };

        // Q/K/V device pointers (bulk data stays on the device).
        let q_ptr = cuptr(inputs[0].data_ptr::<u8>() as *const c_void);
        let k_cur_ptr = cuptr(inputs[1].data_ptr::<u8>() as *const c_void);
        let v_cur_ptr = cuptr(inputs[2].data_ptr::<u8>() as *const c_void);
        let past_key_ptr = past_key
            .as_ref()
            .map(|_| cuptr(inputs[4].data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let past_value_ptr = past_value
            .as_ref()
            .map(|_| cuptr(inputs[5].data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);

        // Per-batch causal offset and padding frontier. Query in-block index
        // `i` attends key `j` iff `j <= i + offset`. With an external cache
        // (`nonpad_kv_seqlen`), `prepare_nonpad_controls` computes
        // `offsets[b] = nonpad_kv_seqlen[b] - q_seq` and
        // `pad_limits[b] = nonpad_kv_seqlen[b]` directly on device (no D2H/H2D
        // sync, fully CUDA-graph capture-safe); with an in-op past cache the
        // offset is `past_seq`; otherwise 0.
        let query_i64 = if nonpad_ptr.is_some() {
            i64::try_from(q_seq).map_err(|_| {
                EpError::KernelFailed(
                    "Attention: query length exceeds signed control capacity; reduce the query shape"
                        .into(),
                )
            })?
        } else {
            0
        };
        let default_offset = i64::try_from(key_past_seq).map_err(|_| EpError::KernelFailed("Attention: past length exceeds CUDA signed offset capacity; reduce the cache shape".into()))?;

        // In-place KV growth. The decode graph binds the present K/V output
        // onto the same buffer as the past K/V input.
        //
        // Fixed-capacity present (key_cap/value_cap > valid length): the
        // cache lives at a constant per-head stride, so `build_kv` appends
        // only the new token's rows into their fixed slot and leaves the
        // prior rows (already at that stride) untouched — no restride, no
        // cross-head overlap, race-free and deterministic in place. No
        // staging needed.
        //
        // Dense present (legacy): `build_kv` rewrites the whole cache with a
        // *wider* per-head stride (total_seq > past_seq), so an aliased
        // in-place write makes head h's current-token store overlap head
        // h+1's past load across unordered threads — a data race that leaves
        // every head beyond head 0 nondeterministic. Stage the rebuild in a
        // disjoint scratch buffer (reads the pristine past), then copy the
        // fully-formed dense cache back. General: any model whose
        // default-domain Attention grows an aliased KV cache.
        let alias_key = has_past_key && present_key_out == Some(past_key_ptr);
        let alias_value = has_past_value && present_value_out == Some(past_value_ptr);
        let capacity_key = kv_frozen || key_cap > total_seq;
        let capacity_value = kv_frozen || value_cap > value_total_seq;
        let stage_key = alias_key && !capacity_key;
        let stage_value = alias_value && !capacity_value;
        // On-device valid length ABI for default-domain Attention: derive
        // the valid attended length from the attention-mask frontier so the
        // kernel reads it from device memory instead of host shape metadata
        // (whose extent is frozen when a CUDA graph is captured). Scanning
        // the LAST query row makes it correct for BOTH phases — prefill
        // returns prompt_len, decode returns total_seq (row 0 would report 1
        // under a causal prefill mask). Eligible for the fixed-capacity,
        // masked fixed-slot-append path in BOTH causal and non-causal form:
        // the standard additive causal-mask builder (`Where(And(mask, causal),
        // 0, -inf)`) is frozen to physical capacity alongside the KV, so its
        // last-row frontier is the true valid length regardless of the op's
        // `is_causal` attribute (the causal frontier and the padding frontier
        // coincide at the last query row). When `dev_len` is set the causal
        // offset and score-loop extent are both derived from it (see
        // `attention_row`), so no host length leaks into a captured causal
        // decode. Every other path passes a null pointer and keeps the
        // host-derived length, so eager/dense/GQA are bit-for-bit unchanged.
        let dev_length_eligible = self.mask_can_supply_length()
            && !want_qk
            && has_past_key
            && has_past_value
            && mask.kind != 0
            && capacity_key
            && capacity_value
            && alias_key
            && alias_value;

        // Single-token fixed-capacity decode and the staged dense growth path
        // can be captured once warmed. Both have host-static launch geometry
        // for a given step; borrow all scratch from the caller lane so
        // capture records only device work. The staged path needs
        // dedicated K/V slots because its source must remain disjoint from the
        // aliased present/past destination.
        let staged_decode_eligible = (stage_key || stage_value) && batch == 1 && q_seq == 1;
        let external_kv_capture_eligible = nonpad_ptr.is_some()
            && !has_past_key
            && !has_past_value
            && !want_present_key
            && !want_present_value;
        let capture_workspace_eligible =
            dev_length_eligible || staged_decode_eligible || external_kv_capture_eligible;
        let mut capture_signature = capture_workspace_eligible.then(|| StdAttnCaptureSignature {
            dtype,
            inputs: inputs
                .iter()
                .map(|input| (input.dtype, input.shape.to_vec(), input.is_absent()))
                .collect(),
            outputs: outputs
                .iter()
                .map(|output| (output.dtype, output.shape.to_vec()))
                .collect(),
            batch,
            q_heads,
            kv_heads,
            q_seq,
            key_cap,
            head_size,
            v_head_size,
            workspace_base: 0,
            workspace_bytes: 0,
            split: None,
            default_offset,
        });
        // FlashDecoding split-KV: engage on the capture-safe fixed-capacity
        // decode route. `num_splits`/`chunk` derive only from the fixed cap
        // and row count, so the choice is identical under eager and capture.
        let total_rows_u =
            std_attention_elements(&[batch, q_heads, q_seq], "attention rows")? as u64;
        let split_cfg = attention_split_config(
            q_seq == 1 && dtype == kv_dtype,
            dev_length_eligible,
            self.is_causal,
            want_qk,
            key_cap as u64,
            total_rows_u,
            v_head_size as u64,
        );
        let split_bytes = split_cfg
            .map(|(splits, _)| {
                attention_split_scratch_bytes(splits, total_rows_u, v_head_size as u64)
            })
            .transpose()?
            .unwrap_or(0);
        let tiled_budget = self
            .runtime
            .capabilities()
            .max_shared_memory_per_block_optin();
        let flash = select_flash_launch(
            batch,
            q_heads,
            q_seq,
            head_size,
            v_head_size,
            want_qk,
            tiled_budget,
            read_external,
            self.recorded_singleton_flash,
        )?;
        let workspace_layout = std_attention_workspace_layout(
            batch,
            q_heads,
            q_seq,
            total_seq,
            kv_heads,
            key_cap,
            head_size,
            value_cap,
            v_head_size,
            element_bytes,
            flash.is_none(),
            stage_key,
            stage_value,
            present_key_out.is_none() && !read_external,
            present_value_out.is_none() && !read_external,
            batch,
            dev_length_eligible,
            split_bytes,
        )?;
        let parts = workspace_layout.bind(prepared).map_err(|cause| {
            EpError::KernelFailed(format!("Attention: cannot bind caller workspace: {cause}"))
        })?;
        let prepared = WorkspaceView::new(
            prepared
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "Attention: prepare and pass caller workspace before execution".into(),
                    )
                })?
                .ptr(),
            workspace_layout.bytes(),
        );
        let [
            scores_region,
            dev_len_region,
            offsets_region,
            pad_limits_region,
            stage_key_region,
            stage_value_region,
            present_key_region,
            present_value_region,
            split_region,
        ] = parts;
        if let Some(signature) = capture_signature.as_mut() {
            signature.workspace_base = prepared.ptr().0 as usize;
            signature.workspace_bytes = prepared.bytes();
            signature.split = split_cfg;
        }
        if prepare_recording {
            if capturing || !read_external || capture_signature.is_none() {
                return Err(EpError::KernelFailed(
                    "CUDA recorded StorageAttention requires metadata preparation outside capture for the exact external FP16 binding".into(),
                ));
            }
            let entry = match flash {
                Some(FlashLaunch { entry, tiled: None }) => entry,
                None if q_seq == 1 => "attention_row",
                _ => return Err(EpError::KernelFailed(
                    "CUDA recorded StorageAttention prefill requires warp-tiled Flash without dynamic shared-memory configuration; use a supported fixed query geometry".into(),
                )),
            };
            for entry in ["prepare_nonpad_controls", entry] {
                self.runtime
                    .nvrtc_function(ATTENTION_MODULE, ATTENTION_SOURCE, entry)?;
            }
            *warm_state = capture_signature;
            return Ok(());
        }
        if capturing {
            Self::validate_capture_signature(&prior_signature, capture_signature.as_ref().ok_or_else(|| EpError::KernelFailed("Attention: route is not capture eligible; warm an eligible decode before capture".into()))?)?;
            self.runtime
                .require_registered_workspace_capture(prepared, "Attention prepared workspace")?;
        }
        let pointer = |view: WorkspaceView| cuptr(view.ptr().0.cast_const());
        let scores_ptr = pointer(scores_region);
        let split_base_ptr = (split_region.bytes() != 0).then(|| pointer(split_region));
        let present_key_ptr = present_key_out.unwrap_or_else(|| pointer(present_key_region));
        let present_value_ptr = present_value_out.unwrap_or_else(|| pointer(present_value_region));
        let key_kv_ptr = if read_external {
            k_cur_ptr
        } else if stage_key {
            pointer(stage_key_region)
        } else {
            present_key_ptr
        };
        let value_kv_ptr = if read_external {
            v_cur_ptr
        } else if stage_value {
            pointer(stage_value_region)
        } else {
            present_value_ptr
        };
        let dev_len_ptr = if dev_length_eligible {
            pointer(dev_len_region)
        } else {
            0
        };
        // Without nonpad, controls are uniform launch arguments. With nonpad,
        // derive `offsets` and `pad_limits` directly on device into the caller
        // workspace so eager runs avoid D2H/H2D round-trips and CUDA-graph
        // capture records purely stream-ordered work.
        let (offsets_ptr, pad_limits_ptr) = if let Some(nonpad_dev_ptr) = nonpad_ptr {
            let offsets_ptr = pointer(offsets_region);
            let pad_limits_ptr = pointer(pad_limits_region);
            if batch > 0 {
                let total_seq_i64 = i64::try_from(total_seq).map_err(|_| {
                    EpError::KernelFailed(
                        "Attention: KV sequence length exceeds signed control capacity; reduce the KV cache shape"
                            .into(),
                    )
                })?;
                let func = self.runtime.nvrtc_function(
                    ATTENTION_MODULE,
                    ATTENTION_SOURCE,
                    "prepare_nonpad_controls",
                )?;
                let batch_u = batch as u64;
                let threads = 128u32;
                let grid_x = batch_u
                    .div_ceil(u64::from(threads))
                    .min(u32::MAX as u64)
                    .max(1) as u32;
                let mut builder = self.runtime.stream().launch_builder(&func);
                builder
                    .arg(&nonpad_dev_ptr)
                    .arg(&offsets_ptr)
                    .arg(&pad_limits_ptr)
                    .arg(&batch_u)
                    .arg(&query_i64)
                    .arg(&total_seq_i64);
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: (grid_x, 1, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|error| driver_err("launch prepare_nonpad_controls", error))?;
            }
            (offsets_ptr, pad_limits_ptr)
        } else {
            (0, 0)
        };
        if dev_length_eligible {
            let key_len = mask.dims[3];
            let last_row = mask.dims[2].saturating_sub(1);
            let row_base = last_row.checked_mul(key_len).ok_or_else(|| {
                EpError::KernelFailed(
                    "Attention: mask last-row offset overflow; reduce the mask shape".into(),
                )
            })?;
            let batch_stride = if mask.dims[0] <= 1 {
                0
            } else {
                mask.dims[1]
                    .checked_mul(mask.dims[2])
                    .and_then(|v| v.checked_mul(key_len))
                    .ok_or_else(|| {
                        EpError::KernelFailed(
                            "Attention: mask batch stride overflow; reduce the mask shape".into(),
                        )
                    })?
            };
            self.launch_derive_len(
                mask.ptr,
                mask.kind,
                batch,
                key_len,
                row_base,
                batch_stride,
                dev_len_ptr,
            )?;
        }
        // External BNSH K/V already has the attention read stride and has no
        // successor output. Do not create an unowned duplicate of that cache.
        // Other routes build present_key / present_value on the device. In capacity mode
        // the append writes only the new rows [past_seq, total_seq) into
        // their fixed slot; the dense path rebuilds all rows.
        let key_write_start = if capacity_key && alias_key {
            key_past_seq
        } else {
            0
        };
        // The past sits at the capacity stride only when it is the aliased
        // present buffer (or frozen at capacity); a separately bound past is dense.
        let key_past_cap = if capacity_key && (alias_key || kv_frozen) {
            key_cap
        } else {
            key_past_seq
        };
        let value_write_start = if capacity_value && alias_value {
            value_past_seq
        } else {
            0
        };
        let value_past_cap = if capacity_value && (alias_value || kv_frozen) {
            value_cap
        } else {
            value_past_seq
        };
        if !read_external {
            self.launch_build_kv(
                past_key_ptr,
                k_cur_ptr,
                key_kv_ptr,
                has_past_key,
                k_cur.is_3d,
                past_key.as_ref().map(|p| p.is_3d).unwrap_or(false),
                kv_dtype_code,
                batch,
                kv_heads,
                key_past_seq,
                k_cur.seq,
                total_seq,
                head_size,
                key_cap,
                key_past_cap,
                key_write_start,
                dev_len_ptr,
            )?;
            self.launch_build_kv(
                past_value_ptr,
                v_cur_ptr,
                value_kv_ptr,
                has_past_value,
                v_cur.is_3d,
                past_value.as_ref().map(|p| p.is_3d).unwrap_or(false),
                kv_dtype_code,
                batch,
                kv_heads,
                value_past_seq,
                v_cur.seq,
                value_total_seq,
                v_head_size,
                value_cap,
                value_past_cap,
                value_write_start,
                dev_len_ptr,
            )?;
        }

        // When staged, publish the freshly-built dense cache back into the
        // aliased present/past buffer for the next step. Source and
        // destination are disjoint, so this copy is race-free. Issue it
        // stream-ordered on the EP compute stream: `build_kv` (the producer)
        // and the next step's `build_kv` (the consumer) both run on that same
        // stream, so the copy is implicitly ordered against them without a
        // full device `synchronize()`. The execute-exit synchronize (below)
        // still drains it, preserving blocking semantics for eager callers.
        if stage_key {
            unsafe {
                self.runtime.dtod_async(
                    key_kv_ptr,
                    present_key_ptr,
                    present_key_expected * element_bytes,
                )?;
            }
        }
        if stage_value {
            unsafe {
                self.runtime.dtod_async(
                    value_kv_ptr,
                    present_value_ptr,
                    present_value_expected * element_bytes,
                )?;
            }
        }

        // Launch split-KV decode, Flash prefill, or the remaining row path.
        let total_rows = total_rows_u;
        if total_rows > 0 {
            let batch_u = batch as u64;
            let q_heads_u = q_heads as u64;
            let q_seq_u = q_seq as u64;
            let kv_heads_u = kv_heads as u64;
            let total_seq_u = total_seq as u64;
            let kv_cap_u = key_cap as u64;
            let head_size_u = head_size as u64;
            let v_head_size_u = v_head_size as u64;
            let group_u = group as u64;
            let q_is_3d = i32::from(q.is_3d);
            let out_is_3d = i32::from(q_rank == 3);
            let is_causal = i32::from(self.is_causal);
            let window_left = self.window.left.unwrap_or(-1);
            let window_right = self.window.right.unwrap_or(-1);
            let mask_kind = mask.kind;
            let mask_rank = mask.rank;
            let (md0, md1, md2, md3) = (mask.dims[0], mask.dims[1], mask.dims[2], mask.dims[3]);
            let qk_mode = self.qk_matmul_output_mode as i32;
            let want_qk_i = i32::from(want_qk);
            let softcap = self.softcap;
            let grid_x = total_rows.min(u32::MAX as u64).max(1) as u32;
            if let Some((num_splits, chunk)) = split_cfg {
                let split_base = split_base_ptr.ok_or_else(|| {
                    EpError::KernelFailed(
                        "Attention: split-KV engaged but partial scratch is unallocated".into(),
                    )
                })?;
                let meta_floats = total_rows.saturating_mul(num_splits).saturating_mul(2);
                let split_meta_ptr = split_base;
                let split_out_ptr = split_base + meta_floats * std::mem::size_of::<f32>() as u64;
                let num_splits_u = num_splits;
                let chunk_u = chunk;

                let split_func = self.runtime.nvrtc_function(
                    ATTENTION_MODULE,
                    ATTENTION_SOURCE,
                    "attention_split",
                )?;
                let mut builder = self.runtime.stream().launch_builder(&split_func);
                builder
                    .arg(&q_ptr)
                    .arg(&key_kv_ptr)
                    .arg(&value_kv_ptr)
                    .arg(&mask.ptr)
                    .arg(&scores_ptr)
                    .arg(&split_out_ptr)
                    .arg(&split_meta_ptr)
                    .arg(&offsets_ptr)
                    .arg(&pad_limits_ptr)
                    .arg(&default_offset)
                    .arg(&batch_u)
                    .arg(&q_heads_u)
                    .arg(&q_seq_u)
                    .arg(&kv_heads_u)
                    .arg(&total_seq_u)
                    .arg(&kv_cap_u)
                    .arg(&head_size_u)
                    .arg(&v_head_size_u)
                    .arg(&group_u)
                    .arg(&dtype_code)
                    .arg(&q_is_3d)
                    .arg(&is_causal)
                    .arg(&sqrt_scale)
                    .arg(&softcap)
                    .arg(&mask_kind)
                    .arg(&mask_rank)
                    .arg(&md0)
                    .arg(&md1)
                    .arg(&md2)
                    .arg(&md3)
                    .arg(&dev_len_ptr)
                    .arg(&num_splits_u)
                    .arg(&chunk_u);
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: (grid_x, num_splits.min(u32::MAX as u64).max(1) as u32, 1),
                        block_dim: (ATTN_SPLIT_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|error| driver_err("launch attention_split", error))?;

                let combine_func = self.runtime.nvrtc_function(
                    ATTENTION_MODULE,
                    ATTENTION_SOURCE,
                    "attention_combine",
                )?;
                let mut cbuilder = self.runtime.stream().launch_builder(&combine_func);
                cbuilder
                    .arg(&split_out_ptr)
                    .arg(&split_meta_ptr)
                    .arg(&y_ptr)
                    .arg(&batch_u)
                    .arg(&q_heads_u)
                    .arg(&q_seq_u)
                    .arg(&v_head_size_u)
                    .arg(&dtype_code)
                    .arg(&out_is_3d)
                    .arg(&num_splits_u);
                unsafe {
                    cbuilder.launch(LaunchConfig {
                        grid_dim: (grid_x, 1, 1),
                        block_dim: (ATTN_SPLIT_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|error| driver_err("launch attention_combine", error))?;
            } else if let Some(FlashLaunch { entry, tiled }) = flash {
                let func =
                    self.runtime
                        .nvrtc_function(ATTENTION_MODULE, ATTENTION_SOURCE, entry)?;
                if let Some(tiled) = tiled {
                    self.runtime
                        .configure_dynamic_shared_memory(&func, tiled.shared_bytes)?;
                }
                let mut builder = self.runtime.stream().launch_builder(&func);
                builder
                    .arg(&q_ptr)
                    .arg(&key_kv_ptr)
                    .arg(&value_kv_ptr)
                    .arg(&mask.ptr)
                    .arg(&y_ptr)
                    .arg(&offsets_ptr)
                    .arg(&pad_limits_ptr)
                    .arg(&default_offset)
                    .arg(&batch_u)
                    .arg(&q_heads_u)
                    .arg(&q_seq_u)
                    .arg(&kv_heads_u)
                    .arg(&total_seq_u)
                    .arg(&kv_cap_u)
                    .arg(&head_size_u)
                    .arg(&v_head_size_u)
                    .arg(&group_u)
                    .arg(&dtype_code)
                    .arg(&kv_dtype_code)
                    .arg(&q_is_3d)
                    .arg(&out_is_3d)
                    .arg(&is_causal)
                    .arg(&sqrt_scale)
                    .arg(&softcap)
                    .arg(&mask_kind)
                    .arg(&mask_rank)
                    .arg(&md0)
                    .arg(&md1)
                    .arg(&md2)
                    .arg(&md3)
                    .arg(&dev_len_ptr)
                    .arg(&window_left)
                    .arg(&window_right);
                let (q_tiles, block, shared_mem_bytes) = match tiled {
                    Some(tiled) => (
                        q_seq.div_ceil(tiled.queries),
                        TILED_PREFILL_THREADS,
                        tiled.shared_bytes,
                    ),
                    None => (q_seq.div_ceil(8), 256, 0),
                };
                let q_tiles = q_tiles.min(u32::MAX as usize).max(1) as u32;
                let bh_grid = (batch * q_heads).max(1) as u32;
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: (q_tiles, bh_grid, 1),
                        block_dim: (block, 1, 1),
                        shared_mem_bytes,
                    })
                }
                .map_err(|error| driver_err(entry, error))?;
            } else {
                let func = self.runtime.nvrtc_function(
                    ATTENTION_MODULE,
                    ATTENTION_SOURCE,
                    "attention_row",
                )?;
                let mut builder = self.runtime.stream().launch_builder(&func);
                let external_kv = i32::from(read_external);
                builder
                    .arg(&q_ptr)
                    .arg(&key_kv_ptr)
                    .arg(&value_kv_ptr)
                    .arg(&mask.ptr)
                    .arg(&scores_ptr)
                    .arg(&y_ptr)
                    .arg(&qk_ptr)
                    .arg(&offsets_ptr)
                    .arg(&pad_limits_ptr)
                    .arg(&default_offset)
                    .arg(&batch_u)
                    .arg(&q_heads_u)
                    .arg(&q_seq_u)
                    .arg(&kv_heads_u)
                    .arg(&total_seq_u)
                    .arg(&kv_cap_u)
                    .arg(&head_size_u)
                    .arg(&v_head_size_u)
                    .arg(&group_u)
                    .arg(&dtype_code)
                    .arg(&kv_dtype_code)
                    .arg(&q_is_3d)
                    .arg(&out_is_3d)
                    .arg(&is_causal)
                    .arg(&sqrt_scale)
                    .arg(&softcap)
                    .arg(&mask_kind)
                    .arg(&mask_rank)
                    .arg(&md0)
                    .arg(&md1)
                    .arg(&md2)
                    .arg(&md3)
                    .arg(&qk_mode)
                    .arg(&want_qk_i)
                    .arg(&dev_len_ptr)
                    .arg(&external_kv)
                    .arg(&window_left)
                    .arg(&window_right);
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: (grid_x, 1, 1),
                        block_dim: (attention_row_threads(q_seq == 1), 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|error| driver_err("launch attention_row", error))?;
            }
        }
        *warm_state = capture_signature;
        Ok(())
    }

    /// Report the exact score + route-required staged-K/V composite this
    /// dispatch can materialize (#736). The free helper is covered by CPU-only
    /// tests so planning and execution remain aligned without a GPU.
    pub(crate) fn composite_workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspaceRequirement> {
        std_attention_workspace_requirement(
            inputs,
            self.q_num_heads,
            self.kv_num_heads,
            self.mask_can_supply_length(),
            self.is_causal,
            self.output_slots,
            outputs,
            self.runtime
                .capabilities()
                .max_shared_memory_per_block_optin(),
            self.recorded_singleton_flash,
        )
    }
}

impl Kernel for StandardAttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        self.composite_workspace_requirement(inputs, outputs)
            .map(nxrt_ep_api::WorkspacePreparation::Ready)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        false
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        // Eligible once a single-token decode step has been warmed with all
        // scratch borrowed from the persistent caller lane. Uniform controls
        // are launch arguments; device length is regenerated on every replay.
        match self.warm_state.lock() {
            Ok(state) if state.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "requires a warmed capture-eligible single-token decode step",
            ),
            Err(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Attention capture signature is unavailable because its state lock was poisoned",
            ),
        }
    }
}

#[cfg(test)]
fn execute_prepared(
    kernel: &StandardAttentionKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    let metadata = inputs
        .iter()
        .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
        .collect::<Vec<_>>();
    let out = outputs
        .iter()
        .map(OutputMetadata::from_view)
        .collect::<Vec<_>>();
    let requirement = kernel
        .workspace_requirement(&metadata, &out)
        .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)?;
    let owner = crate::runtime::NativeDeviceAllocation::allocate_shared(
        &kernel.runtime,
        requirement.capacity.minimum() as usize,
        nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
    )?;
    let view = WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(owner.ptr() as *mut c_void),
        requirement.capacity.minimum() as usize,
    );
    let result = kernel.execute_in_context(
        inputs,
        outputs,
        nxrt_ep_api::resources::KernelExecutionContext::new(Some(view), None),
    );
    let complete = kernel
        .runtime
        .stream()
        .synchronize()
        .map_err(|cause| driver_err("complete Attention workspace fixture", cause));
    result.and(complete)
}

#[cfg(test)]
mod row_threads_tests {
    //! Locks the decode-vs-prefill launch width for `attention_row`. The decode
    //! path (`is_decode == true`, i.e. `q_seq == 1`) intentionally launches wider
    //! blocks (256 threads) so each of the few per-head blocks has enough warps to
    //! hide the per-key K/V load latency; prefill keeps the base `ROW_THREADS`
    //! width. The change is byte-identical (more threads, same reduction order).
    use super::{ROW_THREADS, attention_row_threads};

    #[test]
    fn decode_uses_wider_blocks_prefill_keeps_base() {
        assert_eq!(attention_row_threads(false), ROW_THREADS);
        assert_eq!(attention_row_threads(true), 256);
        // Both widths must be positive multiples of a warp.
        assert_eq!(attention_row_threads(true) % 32, 0);
        assert_eq!(attention_row_threads(false) % 32, 0);
    }
}

#[cfg(test)]
mod alias_tests;

#[cfg(test)]
mod workspace_governance_tests;

/// Regression guard for issue #736: the governed default-domain `Attention`
/// score + staged-K/V composite is routed through
/// `Kernel::workspace_requirement` + an executor-prepared workspace, consumed
/// via `execute_in_context`.
/// This CPU-only source scan fails if the governed dispatch reintroduces raw
/// staged K/V allocation, and runs on CI without a GPU.
#[cfg(test)]
mod raw_allocation_guard {
    #[test]
    fn std_attention_composite_is_governed_not_raw_allocated() {
        let normalized = concat!(
            include_str!("standard_attention/factory.rs"),
            "\n",
            include_str!("standard_attention/workspace.rs"),
            "\n",
            include_str!("standard_attention.rs")
        )
        .replace("\r\n", "\n");
        let source = normalized
            .split("#[cfg(test)]\nfn execute_prepared")
            .next()
            .unwrap();
        for forbidden in [
            ".alloc_raw(",
            ".free_raw(",
            "StdAttnWorkspace",
            "StdWorkspaceSlot",
        ] {
            assert!(
                !source.contains(forbidden),
                "production Attention must borrow one caller lane rather than {forbidden}"
            );
        }
        assert!(source.contains("require_registered_workspace_capture"));
    }
}

#[cfg(test)]
mod claim_tests {
    use super::*;

    #[test]
    fn attention_claim_honors_explicit_softmax_precision() {
        use nxrt_ir::{Attribute, NodeId};
        let mut node = Node::new(NodeId(0), "Attention", vec![], vec![]);
        for precision in [0, 1, 10, 11, 16] {
            node.attributes
                .insert("softmax_precision".into(), Attribute::Int(precision));
            let reason = unsupported_reason(&node, 25, &[DataType::Float32; 3], Some(4));
            assert_eq!(reason.is_none(), precision == 1);
            if let Some(reason) = reason {
                assert!(reason.contains("softmax_precision"), "{reason}");
            }
        }
    }

    #[test]
    fn attention25_window_claim_is_opset_and_value_aware() {
        use nxrt_ir::{Attribute, NodeId};

        let mut node = Node::new(NodeId(0), "Attention", vec![], vec![]);
        let types = [DataType::Float32; 3];
        node.attributes
            .insert("left_window_size".into(), Attribute::Int(0));
        let reason = unsupported_reason(&node, 24, &types, Some(4)).unwrap();
        assert!(reason.contains("requires opset 25"));
        assert!(unsupported_reason(&node, 25, &types, Some(4)).is_none());
        node.attributes
            .insert("kv_num_heads".into(), Attribute::Int(1));
        let reason = unsupported_reason(&node, 25, &types, Some(4)).unwrap();
        assert!(reason.contains("not valid for 4D Q"));
        assert!(unsupported_reason(&node, 25, &types, Some(3)).is_none());
        node.attributes
            .insert("right_window_size".into(), Attribute::Int(-2));
        let reason = unsupported_reason(&node, 25, &types, Some(3)).unwrap();
        assert!(reason.contains("invalid right_window_size"));
    }

    #[test]
    fn accepts_float32_additive_mask_for_half_attention() {
        for activation_dtype in [DataType::Float16, DataType::BFloat16] {
            assert!(
                unsupported_reason(
                    &Node::new(nxrt_ir::NodeId(0), "Attention", vec![], vec![]),
                    24,
                    &[
                        activation_dtype,
                        activation_dtype,
                        activation_dtype,
                        DataType::Float32,
                    ],
                    None,
                )
                .is_none(),
                "{activation_dtype:?} attention should accept an f32 additive mask"
            );
        }
    }
}
