//! Fused **normalization** kernels on the GPU via runtime-compiled (NVRTC)
//! kernels: `LayerNormalization` (ai.onnx + `com.microsoft`),
//! `SkipLayerNormalization` and `SimplifiedLayerNormalization` /
//! `RMSNormalization` (`com.microsoft` / ai.onnx).
//!
//! ## Backend choice — custom fused NVRTC, and *why* (the "我们能优化的才自己写" case)
//!
//! A library path (cuDNN/cub reduction + several pointwise passes) reads the
//! activation from HBM multiple times. The **fused** kernel does the mean/variance
//! reduction, the normalize, and the affine (`γ·x̂ + β`) in **one** pass over a
//! single HBM read — the classic normalization fusion win, and PyTorch's own
//! `LayerNorm` CUDA kernel is fused for exactly this reason.
//! `SkipLayerNormalization` folds the residual add (`input + skip + bias`) into
//! the same kernel, saving an entire tensor round-trip. `RMSNormalization` drops
//! the mean subtraction (root-mean-square scale only) — the LLaMA-family norm.
//!
//! Numerics mirror `crates/nxrt-ep-cpu/src/kernels/layernorm.rs`:
//!
//! ```text
//! LayerNorm: y = (x - mean) / sqrt(var + eps) · scale + bias
//! RMSNorm:   y = x / sqrt(mean(x²) + eps) · scale
//! ```
//!
//! with `mean`/`var` the **population** statistics (divide by N) over the
//! normalized axes `[axis..]` (LayerNorm) or the last dimension (Skip/RMS).
//!
//! ## Limits (actionable errors, never panics — RULES.md #1)
//!
//! * activation dtype other than f32/f16/bf16 → deferred (names the dtype + op).
//! * `axis`/last-dim size 0, or a `scale`/`bias`/`gamma`/`beta` length that does
//!   not match the normalized size → rejected, naming the offending length.
//! * non-contiguous (strided) operands → "materialise first" error.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::sys::CUdeviceptr;
use cudarc::driver::{LaunchConfig, PushKernelArg};

use nxrt_ep_api::{
    DeviceGraphResource, DevicePtr, EpError, Kernel, KernelFactory, OutputMetadata, Result,
    TensorMetadata, TensorMut, TensorView, WorkspaceLayout, WorkspaceLifetime,
    WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};

use crate::device_metadata::{DeviceMetadataCache, publish_metadata_candidate};
use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr, raw_ptr};

use super::softmax::resolve_axis;

/// NVRTC source for the fused f32 `LayerNormalization`. One block per group
/// (`group = prod(shape[..axis])`); the block reduces the mean then the variance
/// over `norm_size = prod(shape[axis..])` in shared memory, then writes the
/// normalized+affine output in a third pass. Optional `mean`/`inv_std` outputs
/// are written when the pointers are non-null.
const LAYERNORM_SRC: &str = include_str!("normalization/layernorm.cuh");

/// NVRTC source for the fused f32 `RMSNormalization` /
/// `SimplifiedLayerNormalization`: no mean subtraction, scale by the inverse
/// root-mean-square.
const RMSNORM_SRC: &str = include_str!("normalization/rmsnorm.cuh");

/// NVRTC source for `com.microsoft::SkipSimplifiedLayerNormalization`.
/// The residual sum supports right-aligned NumPy broadcasting for `skip`.
const SKIP_RMSNORM_SRC: &str = include_str!("normalization/skip_rmsnorm.cuh");

/// NVRTC source for the fused f32/f16/bf16 `SkipLayerNormalization`
/// (`com.microsoft`):
/// `y = LayerNorm(input + skip + bias) · gamma + beta`. The residual sum is
/// computed once into `y` (scratch) and optionally published to `sum_out`, then
/// the standard two-pass LayerNorm runs over it.
const SKIP_LAYERNORM_SRC: &str = include_str!("normalization/skip_layernorm.cuh");

const LAYERNORM_MODULE: &str = "layernorm_bf16_v2";
const RMSNORM_MODULE: &str = "rmsnorm_bf16_v5_fp32_residual";
const SKIP_RMSNORM_MODULE: &str = "skip_rmsnorm_f16_warp_v6_block";

/// Max `num_groups` (rows) that routes the fp16 half4 skip-RMSNorm through the
/// multi-warp `skip_rmsnorm_f16_block_half4` variant instead of one warp per row.
/// At decode there is a single row, and speculative verify runs a small query
/// width (M<=8); both leave the one-warp-per-row grid so starved that the kernel
/// hits ~1.6% occupancy and stalls on global-load latency. Filling one row
/// across a whole block hides that latency. Above this many rows the warp path
/// already has enough resident warps (one per row) to saturate, so prefill keeps
/// the byte-for-byte warp kernel untouched.
pub(crate) const SKIP_RMSNORM_BLOCK_MAX_GROUPS: u32 = 8;

/// Threads per block for the decode `skip_rmsnorm_f16_block_half4` launch. Sized
/// to put many warps on the single active SM to hide the Long-Scoreboard load
/// latency; `reduction_launch_config` rounds this down to a device-legal power
/// of two and sizes the `red[tid]` reduction's dynamic shared memory.
const SKIP_RMSNORM_BLOCK_THREADS: u32 = 1024;

const SKIP_LAYERNORM_MODULE: &str = "skip_layernorm_typed_v2";

/// Threads per block for the norm reductions (power of two → exact tree reduce).
const NORM_BLOCK: u32 = 256;
const SKIP_RMSNORM_WARP_HALF4_MULTIPLE: usize = 32 * 4;

fn preferred_norm_block_threads(norm_size: usize, max_threads_per_block: u32) -> u32 {
    let reported_limit = max_threads_per_block.clamp(32, NORM_BLOCK);
    let device_limit = 1 << (31 - reported_limit.leading_zeros());
    let useful_threads = norm_size
        .max(32)
        .next_power_of_two()
        .min(NORM_BLOCK as usize) as u32;
    useful_threads.min(device_limit)
}

/// Threads per block for a norm reduction, widened when the launch is
/// grid-starved.
///
/// The grid is one block per group, so decode (`num_groups == 1`) puts a whole
/// row's reduction on a *single SM*. On Muse-Glimmer-30B (hidden 6656) that is
/// 209 launches per decode step, each measured at 13.4 us on one of an A100's
/// 108 SMs — ~9% of the step spent moving 13 KB. Nothing about that is
/// bandwidth; it is one block's worth of memory parallelism strided over 26
/// elements per thread at `NORM_BLOCK` threads.
///
/// Widening only helps while the grid cannot already fill the device: once
/// there is at least a block per SM, more threads per block would trade
/// block-level parallelism for thread-level and change the summation order for
/// no gain, so the starved case is the only one that moves.
///
/// The result is a pure function of shape and device, which is what lets the
/// two launch sites that must agree bit-for-bit (`rmsnorm` and the dense
/// skip-rmsnorm) keep agreeing: both size their block from here, so for a given
/// shape they still share one summation order.
fn norm_block_threads(
    norm_size: usize,
    num_groups: usize,
    multiprocessor_count: u32,
    max_threads_per_block: u32,
) -> u32 {
    let cap = if num_groups < multiprocessor_count.max(1) as usize {
        max_threads_per_block.max(NORM_BLOCK)
    } else {
        NORM_BLOCK
    };
    let reported_limit = max_threads_per_block.clamp(32, cap);
    let device_limit = 1 << (31 - reported_limit.leading_zeros());
    let useful_threads = norm_size.max(32).next_power_of_two().min(cap as usize) as u32;
    useful_threads.min(device_limit)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SkipRmsnormVariant {
    F32Dense,
    F32,
    F16Generic,
    F16WarpHalf4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SkipRmsnormSelection {
    variant: SkipRmsnormVariant,
    entry: &'static str,
    reason: &'static str,
}

/// Select the one-warp half4 path by its actual data-layout capabilities, never
/// by a model-specific hidden dimension.
fn select_skip_rmsnorm_variant(
    is_half: bool,
    dense_skip: bool,
    norm_size: usize,
    has_bias: bool,
    gamma_is_half: bool,
) -> SkipRmsnormSelection {
    // gamma is only a final multiplicand (never part of the fp32 variance
    // accumulation), so the vectorized warp path serves an fp32 gamma at full
    // precision too.
    use SkipRmsnormVariant::*;
    let variant =
        *nxrt_ep_api::registry::select_kernel(&[F16WarpHalf4, F16Generic, F32Dense, F32], |v| {
            match v {
                F16WarpHalf4 => {
                    is_half
                        && dense_skip
                        && norm_size.is_multiple_of(SKIP_RMSNORM_WARP_HALF4_MULTIPLE)
                        && !has_bias
                }
                F16Generic => is_half,
                F32Dense => dense_skip,
                F32 => true,
            }
        })
        .expect("register a generic skip RMSNorm implementation")
        .implementation;
    match variant {
        F16WarpHalf4 => SkipRmsnormSelection {
            variant,
            entry: "skip_rmsnorm_f16_warp_half4",
            reason: if gamma_is_half {
                "variant=warp_half4;dtype=fp16;dense_skip;bias=none;gamma=fp16;\
                 hidden%128==0;one_warp"
            } else {
                "variant=warp_half4;dtype=fp16;dense_skip;bias=none;gamma=fp32;\
                 hidden%128==0;one_warp"
            },
        },
        F16Generic => SkipRmsnormSelection {
            variant,
            entry: "skip_rmsnorm_f16",
            reason: "variant=generic;dtype=fp16;not(dense_skip & bias=none & \
                     hidden%128==0)",
        },
        F32Dense => SkipRmsnormSelection {
            variant,
            entry: "skip_rmsnorm_f32_dense",
            reason: "variant=parallel_block_tree;dtype=fp32;dense_skip;fixed_reduction_order",
        },
        F32 => SkipRmsnormSelection {
            variant,
            entry: "skip_rmsnorm_f32",
            reason: "variant=generic;dtype=fp32",
        },
    }
}

/// Reject any non-f32 tensor with an actionable, op-named error (RULES.md #1).
fn require_f32(op: &str, name: &str, dt: DataType) -> Result<()> {
    if dt != DataType::Float32 {
        return Err(not_implemented(format!(
            "{op} with {name} dtype {dt:?} (this slice is f32-only; f16/bf16 pending)"
        )));
    }
    Ok(())
}

fn require_float_storage(op: &str, name: &str, dt: DataType) -> Result<()> {
    if !matches!(
        dt,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32
    ) {
        return Err(not_implemented(format!(
            "{op} with {name} dtype {dt:?} (expected f16, bf16, or f32)"
        )));
    }
    Ok(())
}

fn require_param_for_activation(
    op: &str,
    name: &str,
    activation: DataType,
    parameter: DataType,
) -> Result<()> {
    if parameter != DataType::Float32 && parameter != activation {
        return Err(not_implemented(format!(
            "{op} with {name} dtype {parameter:?} for {activation:?} activations \
             (expected matching storage dtype or f32)"
        )));
    }
    Ok(())
}

fn require_f16_or_f32(op: &str, name: &str, dt: DataType) -> Result<()> {
    if !matches!(dt, DataType::Float16 | DataType::Float32) {
        return Err(not_implemented(format!(
            "{op} with {name} dtype {dt:?} (expected f16 or f32)"
        )));
    }
    Ok(())
}

fn layernorm_entry(dtype: DataType) -> &'static str {
    match dtype {
        DataType::Float16 => "layernorm_f16",
        DataType::BFloat16 => "layernorm_bf16",
        DataType::Float32 => "layernorm_f32",
        _ => unreachable!("LayerNormalization dtype must be validated before dispatch"),
    }
}

fn rmsnorm_entry(dtype: DataType) -> &'static str {
    match dtype {
        DataType::Float16 => "rmsnorm_f16",
        DataType::BFloat16 => "rmsnorm_bf16",
        DataType::Float32 => "rmsnorm_f32",
        _ => unreachable!("RMSNormalization dtype must be validated before dispatch"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RmsNormStash {
    Float16,
    Float32,
    Float64,
    BFloat16,
}

impl RmsNormStash {
    fn from_onnx(value: i64) -> Result<Self> {
        match value {
            10 => Ok(Self::Float16),
            1 => Ok(Self::Float32),
            11 => Ok(Self::Float64),
            16 => Ok(Self::BFloat16),
            _ => Err(EpError::KernelFailed(format!(
                "RMSNormalization: stash_type {value} is invalid; expected FLOAT (1), FLOAT16 (10), DOUBLE (11), or BFLOAT16 (16)"
            ))),
        }
    }

    fn onnx_value(self) -> i32 {
        match self {
            Self::Float16 => 10,
            Self::Float32 => 1,
            Self::Float64 => 11,
            Self::BFloat16 => 16,
        }
    }
}

fn rmsnorm_storage_code(dtype: DataType) -> i32 {
    match dtype {
        DataType::Float32 => 0,
        DataType::Float16 => 1,
        DataType::BFloat16 => 2,
        _ => unreachable!("RMSNormalization dtype must be validated before dispatch"),
    }
}

/// Reject a strided view with a "materialise first" error.
fn require_contiguous(op: &str, name: &str, contiguous: bool) -> Result<()> {
    if !contiguous {
        return Err(not_implemented(format!(
            "{op} with a non-contiguous (strided) {name}; \
             insert an explicit copy to materialise it before the op"
        )));
    }
    Ok(())
}

fn dim_overflow(op: &str, name: &str, v: usize) -> EpError {
    EpError::KernelFailed(format!(
        "cuda_ep {op}: {name} ({v}) exceeds the i32 kernel bound"
    ))
}

// ───────────────────────────── LayerNormalization ──────────────────────────

/// Factory reading `axis` (default -1) and `epsilon` (default 1e-5).
pub struct LayerNormFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for LayerNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        if let Some(attribute) = node.attr("stash_type")
            && attribute.as_int() != Some(1)
        {
            return Err(EpError::KernelFailed(format!(
                "LayerNormalization: stash_type {attribute:?} is unsupported by this kernel; use FLOAT stash_type=1 or select an EP that implements the requested accumulation precision"
            )));
        }
        let axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1);
        let epsilon = node
            .attr("epsilon")
            .and_then(|a| a.as_float())
            .unwrap_or(1e-5);
        Ok(Box::new(LayerNormKernel {
            axis,
            epsilon,
            runtime: self.runtime.clone(),
            warmed_signature: Mutex::new(None),
            last_call_capture_safe: AtomicBool::new(false),
        }))
    }
}

/// Fused f32/f16 LayerNormalization kernel.
#[derive(Debug)]
pub struct LayerNormKernel {
    axis: i64,
    epsilon: f32,
    runtime: Arc<CudaRuntime>,
    warmed_signature: Mutex<Option<NormCaptureSignature>>,
    last_call_capture_safe: AtomicBool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct NormCaptureSignature {
    activation_dtype: DataType,
    scale_dtype: DataType,
    bias_dtype: Option<DataType>,
    input_shape: Vec<usize>,
    output_dtypes_and_shapes: Vec<(DataType, Vec<usize>)>,
}

impl NormCaptureSignature {
    /// Build the exact-shape capture signature for a normalization launch.
    ///
    /// CUDA graph replay re-runs the recorded kernel verbatim, so the launch
    /// geometry — fixed by `num_groups` (`prod(input_shape[..axis])`) and the
    /// normalization size — together with every activation/scale/bias dtype and
    /// output dtype/shape must be byte-for-byte identical between the eager
    /// warmup and the captured step. Encoding all of them here lets the
    /// warmed-signature drift check reject any change during capture, so a
    /// fixed multi-group shape (e.g. Qwen3's per-head Q/K RMSNorm, 16 or 8
    /// groups per layer) is exactly as replayable as a single-group token norm:
    /// both resolve a deterministic launch config from the fixed shape with no
    /// host-side runtime-value branching or per-op allocation.
    fn build(
        activation_dtype: DataType,
        scale_dtype: DataType,
        bias_dtype: Option<DataType>,
        input_shape: &[usize],
        outputs: &[TensorMut],
    ) -> Self {
        Self {
            activation_dtype,
            scale_dtype,
            bias_dtype,
            input_shape: input_shape.to_vec(),
            output_dtypes_and_shapes: outputs
                .iter()
                .map(|output| (output.dtype, output.shape.to_vec()))
                .collect(),
        }
    }
}

mod layer;
pub use layer::*;

mod rms;
pub use rms::*;

mod skip_rms;
pub use skip_rms::*;

mod skip_layer;
use skip_layer::*;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod claim_probes;

#[cfg(test)]
#[path = "skip_norm_workspace_tests.rs"]
mod skip_norm_workspace_tests;
