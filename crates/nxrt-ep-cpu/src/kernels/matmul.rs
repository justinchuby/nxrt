//! `MatMul`: numpy-style matrix multiplication for floating-point tensors,
//! including batched and broadcast leading dimensions and 1-D vector operands.
//!
//! ## Perf seam (Phase-1.5)
//!
//! The 2-D tile GEMM ([`gemm_with_backend`]) consumes an explicitly resolved [`CpuBackend`]:
//!
//! * **Generic** (default fallback, always compiled, offline): a blocked,
//!   register-tiled, rayon-parallelized pure-Rust f32 GEMM ([`gemm_generic`]).
//!   It is the correctness baseline and contains no `unsafe`.
//! * **`SimdX86`** (default on AVX2/FMA x86-64, runtime-detected): an
//!   MLAS-style packed SIMD f32 SGEMM ([`x86_sgemm`]) — panel packing + a
//!   `6×16` AVX2/FMA register microkernel + K/N cache blocking, parallelized
//!   over column strips. Selected automatically with no cargo feature; falls
//!   back to Generic when AVX2/FMA is absent.
//!
//! The batched / broadcast / 1-D-vector handling in [`matmul_dense_into`] is
//! backend-agnostic; only the inner 2-D tile GEMM changes. The session also
//! marks graph-initializer inputs so this kernel can safely prepack constants.

#[path = "integer_projection.rs"]
pub(crate) mod integer;
#[path = "wide_projection.rs"]
pub(crate) mod wide;

#[path = "matmul/dense_workspace.rs"]
pub(super) mod dense_workspace;

#[path = "matmul/half_source.rs"]
mod half_source;

#[path = "matmul/half_workspace.rs"]
mod half_workspace;
#[path = "matmul/operation.rs"]
pub(super) mod operation;

use std::borrow::Cow;
use std::sync::Arc;

use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, Graph, Node, broadcast_shapes, compute_contiguous_strides};
use rayon::prelude::*;
use smallvec::SmallVec;

use super::check_arity;
use super::half_gemm::{self, HalfFormat};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::half_gemv;

use super::weight_cache::{GrantedWeight, WeightCache, WeightCacheKey, WeightLoad, WeightSpec};
use super::weight_transpose;
use crate::CpuMemoryResources;
use crate::backend::CpuBackend;
use crate::dtype::{
    FloatElem, to_dense_f32_widen, to_dense_f32_widen_into, validate_f32_widen_input,
};
use crate::strided::{next_index, numel};
use crate::{dispatch_float, dispatch_ledger};

// MLAS-style packed SIMD f32 GEMM (the `SimdX86` backend). Kept in a sibling
// file but included here so `kernels/mod.rs` needs no edit; it is an internal
// perf detail of the MatMul hot path, not a new op.
#[path = "x86_sgemm.rs"]
pub(crate) mod x86_sgemm;

// Native BF16×BF16→FP32 GEMM (`_mm512_dpbf16_ps`) for avx512_bf16 hosts. It is
// runtime-detected and otherwise falls back to the portable blocked half GEMM.
#[path = "x86_bf16.rs"]
mod x86_bf16;

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[path = "accelerate_gemm.rs"]
mod accelerate_gemm;

/// Re-export the f16 GEMV for use by sibling kernels (FusedMatMulBias).
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) use accelerate_gemm::neon_gemv_f16_col_parallel;

/// Test-only counter: incremented each time the FP16 GEMV decode path is reached
/// inside [`MatMulKernel::run_with_backend`]. Guards against dispatch
/// regressions where a broader half-precision GEMM intercepts M=1 decode before
/// the bandwidth-optimal GEMV.
#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "ios")
))]
static GEMV_F16_TEST_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Test-only counter: incremented each time the column-major GEMV decode path
/// is reached (M=1, constant column-major B, zero-copy from mmap'd data).
#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "ios")
))]
static GEMV_F16_COLMAJ_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Test-only counter: incremented each time the thin-M GEMM path is reached
/// (M=2..16, large N×K, f32 on macOS with pre-transposed B).
#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "ios")
))]
static THIN_M_GEMM_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// Dispatch checks run concurrently. Count only the synchronous calls issued
// by this test thread so a neighboring f16 case cannot trip a negative check.
#[cfg(all(test, any(target_os = "macos", target_os = "ios")))]
thread_local! {
    static NONCONTIG_RESCUE_TEST_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BNNS_F16_TEST_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Always-on counter: tracks total BNNS fp16 prefill calls for diagnostics.
/// Queryable via [`bnns_prefill_stats`].
#[cfg(any(target_os = "macos", target_os = "ios"))]
static BNNS_PREFILL_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Cumulative nanoseconds spent in BNNS fp16 prefill calls.
#[cfg(any(target_os = "macos", target_os = "ios"))]
static BNNS_PREFILL_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Returns (call_count, cumulative_nanos) for BNNS fp16 prefill calls.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn bnns_prefill_stats() -> (usize, u64) {
    use std::sync::atomic::Ordering;
    (
        BNNS_PREFILL_CALLS.load(Ordering::Relaxed),
        BNNS_PREFILL_NANOS.load(Ordering::Relaxed),
    )
}

/// Conservative transpose retention forecast for direct constant operands.
/// All payloads are node-owned and obtain actual Host grants; this estimate
/// is not admission.
///
/// # What actually populates the cache
///
/// The cache holds one f32/f16 `N x K` transpose per **constant** (initializer)
/// weight that a kernel feeds through a node-owned transpose cache. The precise callers, and hence
/// this predictor, are platform-split because the transpose is only consumed by
/// the CPU EP's fast paths:
///
/// * **All platforms — `Gemm` with `transB != 0`** (`gemm.rs`
///   `GemmKernel::execute`, the `transposed_b(&b, n, k)` call added in #1035):
///   a constant `B` stored `[N, K]` is transposed once to the `[K, N]` the
///   shared GEMM consumes and cached as **f32** (`gemm.rs` first widens `B` to
///   dense f32 via `MatMulPrepack::dense`). Cost `N * K * 4` bytes. A
///   non-constant `B`, or `transB == 0`, never caches. When both operands are
///   f16/bf16 the node takes the half path (`try_half_gemm`) and does not
///   transpose; this predictor still counts it (over-predicts, never under —
///   the #1056-mandated safe direction), because whether `A` is half is not a
///   graph-static property here.
///
/// * **Apple only — `MatMul` / `FusedMatMulBias` with a constant `B`**
///   (`matmul.rs` `execute_with_backend` and `fused_matmul_bias.rs`, all guarded
///   by `#[cfg(any(target_os = "macos", target_os = "ios"))]`): the Accelerate
///   GEMV / thin-M paths cache the transpose as **f16** (`N * K * 2`, raw `u16`
///   bit patterns) for a contiguous Float16 `B`, else **f32** (`N * K * 4`).
///   These call sites are compiled out on x86/Windows, so this predictor's
///   Apple arm is likewise `cfg`-gated: a binary predicts exactly what its own
///   kernels will allocate.
///
/// * **x86 — `MatMul` / `FusedMatMulBias` / `Gemm transB=0` with a constant
///   16-bit `B`**: the decode GEMV transposes the weight once to `[N, K]` and
///   caches it at its stored width, `N * K * 2`. All three route through the
///   single `try_half_decode_gemv_into` helper, so all three are counted by the
///   same arm — see the note there on why keying on the shared helper rather
///   than on an op-name list is what stops this going stale.
///
/// Shape variants share the node's preparation owner, so one direct constant
/// layout needs no shape multiplier. Runtime-created logical views are not
/// represented by WeightRef and rely on actual grants when prepared.
pub fn weight_transpose_cache_predicted_bytes(graph: &Graph) -> u64 {
    let mut total = 0_u64;
    for node in graph.nodes().values() {
        total = total.saturating_add(node_weight_transpose_cache_bytes(node, graph));
    }
    total
}

/// Element count of a node's constant 2-D `B` initializer (input index 1), or
/// `None` when `B` is absent, non-constant, or not rank-2. Shared by both arms
/// of [`weight_transpose_cache_predicted_bytes`].
fn constant_b_numel(node: &Node, graph: &Graph) -> Option<(u64, DataType)> {
    let b_value = (*node.inputs().get(1)?)?;
    let weight = graph.initializers().get(&b_value)?;
    let dims = weight.dims();
    // MatMul promotes a vector B[K] to B[K,1]; Gemm requires a matrix.
    // Higher-rank B never enters the single-matrix transpose consumers.
    if dims.is_empty() || dims.len() > 2 || (dims.len() == 1 && node.op_type == "Gemm") {
        return None;
    }
    let elements = dims
        .iter()
        .fold(1u64, |n, &dim| n.saturating_mul(dim as u64));
    Some((elements, weight.dtype()))
}

/// Per-node contribution to [`weight_transpose_cache_predicted_bytes`]. Mirrors
/// exactly the kernel call sites documented there.
fn node_weight_transpose_cache_bytes(node: &Node, graph: &Graph) -> u64 {
    // Include CPU-private fused projections when predicting cache demand.
    // Counting only standard MatMul and Gemm misses weights after recovery.
    let private = node.domain() == nxrt_ir::RUNTIME_DOMAIN;
    if !node.is_default_domain() && !private {
        return 0;
    }
    // All platforms: `Gemm` with `transB != 0` transposes a constant `B[N,K]`
    // to `[K,N]` and caches it as f32 (`gemm.rs:119`).
    // Whether this binary contains the x86 16-bit decode GEMV, which transposes
    // a constant `[K, N]` f16/bf16 weight once so both stored orders can share
    // the `[N, K]` kernel (`half_decode_gemv_dispatch`).
    let x86_half_decode = cfg!(any(target_arch = "x86", target_arch = "x86_64"));
    let half = |dtype: DataType| matches!(dtype, DataType::Float16 | DataType::BFloat16);

    if node.op_type == "Gemm" && node.is_default_domain() {
        let trans_b = node.attr("transB").and_then(Attribute::as_int).unwrap_or(0) != 0;
        let Some((numel, dtype)) = constant_b_numel(node, graph) else {
            return 0;
        };
        // All platforms: `transB != 0` transposes a constant `B[N,K]` to `[K,N]`
        // and caches it as f32 (`gemm.rs:119`).
        if trans_b {
            return numel.saturating_mul(4);
        }
        // x86: `transB == 0` holds the weight in the layout the decode GEMV
        // wants to leave behind, so a 16-bit constant is transposed to `[N, K]`
        // and cached at its stored width. Nothing is retained for other dtypes:
        // they never reach this route.
        if x86_half_decode && half(dtype) {
            return numel.saturating_mul(2);
        }
        return 0;
    }
    // Fused MatMul+bias+Relu reaches the shared dense-f32 compute path.
    // On Apple its optional f32 transpose is a 4-byte output even when the
    // original source needs widening. Same-half execution can retain less.
    if node.op_type == "FusedGemm" && private {
        return if cfg!(any(target_os = "macos", target_os = "ios")) {
            constant_b_numel(node, graph).map_or(0, |(elements, _)| elements.saturating_mul(4))
        } else {
            0
        };
    }
    // `MatMul` ships in the default domain, `FusedMatMulBias` in private.
    if (node.op_type == "MatMul" && node.is_default_domain())
        || (node.op_type == "FusedMatMulBias" && private)
    {
        let Some((numel, dtype)) = constant_b_numel(node, graph) else {
            return 0;
        };
        // Apple: both ops cache a constant `B`'s transpose in the Accelerate
        // paths (see the function docs).
        if cfg!(any(target_os = "macos", target_os = "ios")) {
            let elem = if dtype == DataType::Float16 { 2 } else { 4 };
            return numel.saturating_mul(elem);
        }
        // x86 elsewhere: `MatMul` and, since #1702, `FusedMatMulBias` both
        // reach the decode GEMV through the same `try_half_decode_gemv_into`
        // helper, so both retain the same `2 * numel` transpose. This arm
        // deliberately does *not* name one op and exclude the other: the
        // predictor's previous `node.op_type == "MatMul"` restriction was
        // correct only for as long as the two operators had different
        // routes, and it went silently stale the moment they were unified.
        // Keying on "does this node reach the shared helper" instead of on a
        // hardcoded op name is what keeps it from going stale again.
        if x86_half_decode && half(dtype) {
            return numel.saturating_mul(2);
        }
        return 0;
    }
    0
}

/// Predicted retained f32 materialization bytes for registered MatMul-prepack
/// consumers. Count each constant half operand once per graph node: the
/// executor shares one preparation owner across that node's shape variants.
/// Both operand slots and both fused forms use the same ownership contract.
/// Contiguous f32 constants borrow original storage and claim zero bytes.
/// F64 projections read original storage without entering this F32 cache.
///
/// Same-half kernels can avoid widening entirely, so this remains conservative
/// for those routes. This predicts dense materialization only, not native packed
/// panels, transposes or activation/output/workspace scratch. Custom strided f32
/// views are not represented in WeightRef; their required owned copies still
/// obtain actual grants at execution even though this graph estimate sees zero.
pub fn matmul_dense_cache_predicted_bytes(graph: &Graph) -> u64 {
    let mut total = 0_u64;
    for node in graph.nodes().values() {
        total = total.saturating_add(node_matmul_dense_cache_bytes(node, graph));
    }
    total
}

/// Per-node contribution to [`matmul_dense_cache_predicted_bytes`]. Mirrors the
/// caching condition in [`MatMulPrepack::dense`] exactly.
fn node_matmul_dense_cache_bytes(node: &Node, graph: &Graph) -> u64 {
    // These are the registered consumers of MatMulPrepack's dense operand
    // preparation. Scalar/transpose/epilogue attributes do not change the
    // pre-operation widening bytes. The predictor and real-factory regression
    // cover the same resource-bearing family, including both fused forms.
    let uses_dense_prepack = match node.domain() {
        "" | "ai.onnx" => matches!(node.op_type.as_str(), "MatMul" | "Gemm"),
        nxrt_ir::RUNTIME_DOMAIN => {
            matches!(node.op_type.as_str(), "FusedMatMulBias" | "FusedGemm")
        }
        _ => false,
    };
    if !uses_dense_prepack {
        return 0;
    }
    // F64 execution reads the original storage without any f32 preparation.
    // Include output/bias facts: mixed floating extensions select the widest
    // projection domain just like execution, not only the constant B dtype.
    if node
        .inputs()
        .iter()
        .flatten()
        .chain(node.outputs().iter().flatten())
        .any(|id| {
            graph
                .values()
                .get(*id)
                .is_some_and(|value| value.dtype() == DataType::Float64)
                || graph
                    .initializers()
                    .get(id)
                    .is_some_and(|weight| weight.dtype() == DataType::Float64)
        })
    {
        return 0;
    }
    let mut total = 0_u64;
    for index in 0..2 {
        total = total.saturating_add(dense_operand_cache_bytes(node, graph, index));
    }
    // Shape-specialized kernels share one node owner through the executor seam.
    total
}

/// Bytes `MatMulPrepack::dense(index, ..)` retains for one operand of `node`:
/// `4 * numel` for a constant non-f32-float initializer, else 0. See
/// [`matmul_dense_cache_predicted_bytes`] for the reasoning.
fn dense_operand_cache_bytes(node: &Node, graph: &Graph, index: usize) -> u64 {
    let Some(Some(value)) = node.inputs().get(index) else {
        return 0;
    };
    let Some(weight) = graph.initializers().get(value) else {
        return 0;
    };
    // A contiguous f32 constant is borrowed zero-copy (no cache). Only float
    // dtypes reach `dense` (`to_dense_f32_widen` rejects non-float), and every
    // non-f32 float widens to an owned `4 * numel` f32 copy.
    let widens_to_owned = matches!(
        weight.dtype(),
        DataType::Float16 | DataType::BFloat16 | DataType::Float64
    );
    if !widens_to_owned {
        return 0;
    }
    let numel = weight
        .dims()
        .iter()
        .try_fold(1_u64, |acc, &dim| acc.checked_mul(dim as u64));
    match numel {
        Some(numel) => numel.saturating_mul(4),
        None => u64::MAX,
    }
}

/// A materialized copy is a function of the complete logical source view.
/// Immutable backing bytes do not imply immutable shape/strides: runtime views
/// and shape variants may interpret the same address and extent differently.
/// The output element width is part of the cache's type, not runtime metadata.
#[derive(Clone, PartialEq, Eq, Hash)]
struct MatMulCopyKey<const ELEMENT_BYTES: usize> {
    source: usize,
    dtype: DataType,
    shape: SmallVec<usize, 4>,
    strides: SmallVec<i64, 4>,
}

impl<const ELEMENT_BYTES: usize> MatMulCopyKey<ELEMENT_BYTES> {
    fn from_view(view: &TensorView<'_>) -> Self {
        Self {
            source: view.data_ptr::<u8>() as usize,
            dtype: view.dtype,
            shape: SmallVec::from(view.shape),
            strides: SmallVec::from(view.strides),
        }
    }
}

impl<const ELEMENT_BYTES: usize> WeightCacheKey for MatMulCopyKey<ELEMENT_BYTES> {
    fn weight_bytes(&self) -> Result<usize> {
        self.shape.iter().try_fold(1usize, |elements, &dim| elements.checked_mul(dim))
            .and_then(|elements| elements.checked_mul(ELEMENT_BYTES)).ok_or_else(||
            EpError::KernelFailed(format!("MatMul constant copy of {:?} with {ELEMENT_BYTES}-byte elements overflows usize; use addressable operand dimensions", self.shape)))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HalfTransposeKey {
    source: usize,
    dtype: DataType,
    k: usize,
    n: usize,
}
impl WeightCacheKey for HalfTransposeKey {
    fn weight_bytes(&self) -> Result<usize> {
        self.k.checked_mul(self.n).and_then(|n| n.checked_mul(2)).ok_or_else(||
            EpError::KernelFailed(format!("MatMul half transpose [{}, {}] byte count overflows usize; use addressable weight dimensions", self.k, self.n)))
    }
}

/// A converted constant carries its Host grant through the executing reader;
/// removing cache membership or dropping the kernel cannot revoke this payload.
pub(super) struct DenseOperand<'a>(DenseOperandStorage<'a>);

impl<'a> DenseOperand<'a> {
    pub(super) fn scratch_bytes(&self) -> Option<usize> {
        match &self.0 {
            DenseOperandStorage::Direct(Cow::Owned(values)) => {
                values.len().checked_mul(std::mem::size_of::<f32>())
            }
            DenseOperandStorage::Direct(Cow::Borrowed(_)) | DenseOperandStorage::Funded(_) => {
                Some(0)
            }
        }
    }
    pub(super) fn borrowed(values: &'a [f32]) -> Self {
        Self(DenseOperandStorage::Direct(Cow::Borrowed(values)))
    }
    pub(super) fn funded(values: Arc<GrantedWeight>) -> Self {
        Self(DenseOperandStorage::Funded(values))
    }
}

enum DenseOperandStorage<'a> {
    Direct(Cow<'a, [f32]>),
    Funded(Arc<GrantedWeight>),
}
impl std::ops::Deref for DenseOperand<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match &self.0 {
            DenseOperandStorage::Direct(values) => values,
            DenseOperandStorage::Funded(values) => values.as_slice(),
        }
    }
}
impl AsRef<[f32]> for DenseOperand<'_> {
    fn as_ref(&self) -> &[f32] {
        self
    }
}

/// Identity is the original logical operand, never a recyclable conversion
/// allocation. A transpose can retire independently of its widened source.
#[derive(Clone, PartialEq, Eq, Hash)]
struct F32TransposeKey {
    source: MatMulCopyKey<4>,
    k: usize,
    n: usize,
}
impl WeightCacheKey for F32TransposeKey {
    fn weight_bytes(&self) -> Result<usize> {
        self.source.weight_bytes()
    }
}

struct F32TransposeHint {
    key: F32TransposeKey,
    // Flat-vector identity retains only a small Arc control block after the
    // payload and grant retire; it cannot retain an inline matrix allocation.
    reader: std::sync::Weak<GrantedWeight>,
}

fn transpose_source_geometry(source: &TensorView<'_>, k: usize, n: usize) -> bool {
    k.checked_mul(n).is_some()
        && (source.shape == [k, n].as_slice() || (n == 1 && source.shape == [k].as_slice()))
}

/// Widen directly into the transposed destination, never through a second
/// matrix. Tiled source coordinates preserve the exact set of addressed elements.
fn transpose_source_into(
    source: &TensorView<'_>,
    k: usize,
    n: usize,
    output: &mut [f32],
) -> Result<()> {
    // SAFETY: f32 and MaybeUninit<f32> have identical layouts; output is
    // exclusive and f32 has no destructor. The common fill initializes all
    // elements before returning a readable slice.
    let uninit =
        unsafe { std::slice::from_raw_parts_mut(output.as_mut_ptr().cast(), output.len()) };
    transpose_source_uninit(source, k, n, uninit).map(|_| ())
}

pub(super) fn transpose_source_uninit<'a>(
    source: &TensorView<'_>,
    k: usize,
    n: usize,
    output: &'a mut [std::mem::MaybeUninit<f32>],
) -> Result<&'a mut [f32]> {
    validate_f32_widen_input("CPU operand transpose source", source)?;
    if !transpose_source_geometry(source, k, n) || k.checked_mul(n) != Some(output.len()) {
        return Err(EpError::KernelFailed(format!(
            "CPU operand transpose [{k}, {n}] has source shape {:?} and {} output elements; supply a matching matrix or promoted vector and complete output storage",
            source.shape,
            output.len()
        )));
    }
    if output.is_empty() {
        return Ok(&mut []);
    }
    if source.dtype == DataType::Float32
        && source.is_contiguous()
        && (source.data_ptr::<u8>() as usize).is_multiple_of(std::mem::align_of::<f32>())
    {
        // SAFETY: validated host-contiguous aligned f32 storage has exactly
        // the checked matrix extent; source backing bounds are the EP contract.
        let values = unsafe { std::slice::from_raw_parts(source.data_ptr::<f32>(), output.len()) };
        return weight_transpose::transpose_map_uninit(k, n, output, |i, j| values[i * n + j]);
    }
    let (sr, sc) = if source.shape.len() == 1 {
        (source.strides[0] as isize, 0)
    } else {
        (source.strides[0] as isize, source.strides[1] as isize)
    };
    dispatch_float!(source.dtype,"CPU operand transpose conversion",T=>{
        let origin=source.data_ptr::<T>() as usize;
        weight_transpose::transpose_map_uninit(k,n,output,|i,j| {
            // SAFETY: the validated original host view addresses this logical
            // coordinate. Transposition changes traversal, never source bounds;
            // the caller supplies backing bounds under the TensorView contract.
            unsafe{(origin as *const T).offset(i as isize*sr+j as isize*sc).read_unaligned()}.to_f32()
        })
    })
}

mod packing;
pub use packing::*;

impl Default for MatMulFactory {
    fn default() -> Self {
        Self::new(CpuMemoryResources::default(), CpuBackend::detect())
    }
}

impl KernelFactory for MatMulFactory {
    fn weight_delivery(&self, node: &Node) -> nxrt_ep_api::NodeWeightDelivery {
        nxrt_ep_api::NodeWeightDelivery::Independent(
            (0..node.inputs().len().min(2))
                .map(|slot| {
                    (
                        slot,
                        nxrt_ep_api::LazyWeightDelivery::PageBeforeExecution {
                            boundary: nxrt_ep_api::LazyWeightBoundary::MatMul,
                            prefetch: true,
                        },
                    )
                })
                .collect(),
        )
    }

    fn prepare_static_constants(
        &self,
        _node: &Node,
        constant_inputs: &[bool],
        constants: &[Option<nxrt_ep_api::KernelConstantInput<'_>>],
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
        MatMulPrepack::prepare_static_state(&self.resources, constant_inputs, constants)
    }

    fn create(&self, _node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let flops = match (input_shapes.first(), input_shapes.get(1)) {
            (Some(a), Some(b)) => super::flops::matmul_flops(a, b),
            _ => None,
        };
        Ok(Box::new(MatMulKernel::new(
            self.resources.clone(),
            flops,
            self.backend,
        )))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_with_backend(
    backend: CpuBackend,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    record_gemm(backend, m, k, n);
    match backend {
        // Built-in MLAS-style packed SIMD backend for AVX2/FMA x86-64 hosts.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuBackend::SimdX86 => {
            x86_sgemm::sgemm_simd(a, b, c, m, k, n);
            Ok(())
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        CpuBackend::Accelerate => {
            if m == 1 {
                accelerate_gemm::neon_gemv_parallel(a, b, c, k, n)?;
            } else {
                accelerate_gemm::sgemm(a, b, c, m, k, n)?;
            }
            Ok(())
        }
        _ => {
            gemm_generic(a, b, c, m, k, n);
            Ok(())
        }
    }
}

/// Observe the selected native implementation without consulting the host's
/// maximum ISA. Library internals remain unknown; only the checked AVX2/FMA
/// backend establishes an ISA claim. Disabled recording performs no ISA probe.
fn record_gemm(backend: CpuBackend, m: usize, k: usize, n: usize) {
    dispatch_ledger::record_with(|| {
        let isa = match backend {
            CpuBackend::Generic => dispatch_ledger::Isa::Scalar,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            CpuBackend::SimdX86 => {
                if m > 0 && k > 0 && n > 0 && crate::backend::has_simd_x86() {
                    dispatch_ledger::Isa::Avx2Fma
                } else {
                    dispatch_ledger::Isa::Unknown
                }
            }
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            CpuBackend::Accelerate => dispatch_ledger::Isa::Unknown,
        };
        dispatch_ledger::Observation::gemm(
            dispatch_ledger::KernelFamily::MatMulF32,
            "f32",
            m,
            n,
            k,
            isa,
        )
    });
}

mod gemm;
pub use gemm::*;

// Per-test-thread witnesses live at the actual native/reference compute boundary.
// Production builds carry neither the counters nor their increments.
#[cfg(test)]
std::thread_local! {
    static SERIAL_PROJECTION_ROUTES: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(target_arch = "aarch64")]
#[path = "matmul_neon.rs"]
mod gemm_bt_neon;
#[cfg(target_arch = "aarch64")]
pub(super) use gemm_bt_neon::project_four;

mod panels;
use panels::*;

/// Decode directly from row-major half storage when optional preparation is
/// unavailable. Only the activation and output are materialized; no weight
/// widening or second weight grant is needed under Host memory pressure.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(super) fn untransposed_f16_decode_into(
    prepack: &MatMulPrepack,
    a: &TensorView,
    b: &TensorView,
    k: usize,
    n: usize,
    result: &mut operation::OutputSlot<'_>,
) -> Result<bool> {
    if b.dtype != DataType::Float16 || !b.is_contiguous() {
        return Ok(false);
    }
    let Some(bits) = half_source::contiguous("CPU half decode B", b)? else {
        return Ok(false);
    };
    if !operation::apple_decode_metadata(a, b, k, n) {
        return Ok(false);
    }
    let activation = prepack.dense(0, a)?;
    if activation.len() != k {
        return Ok(false);
    }
    if result.len() != n {
        return Err(EpError::KernelFailed(format!(
            "CPU half decode requires {n} output values, received {}; bind the complete destination",
            result.len()
        )));
    }
    let result = result.initialized();
    result.fill(0.0);
    result
        .par_chunks_mut(64)
        .enumerate()
        .for_each(|(tile, output)| {
            let start = tile * 64;
            for (p, &av) in activation.iter().enumerate() {
                let row = &bits[p * n + start..p * n + start + output.len()];
                for (slot, &weight) in output.iter_mut().zip(row) {
                    *slot = half::f16::from_bits(weight).to_f32().mul_add(av, *slot);
                }
            }
        });
    Ok(true)
}

pub(super) fn projection_shapes(
    inputs: &[nxrt_ep_api::TensorMetadata<'_>],
) -> Result<Option<Vec<Vec<usize>>>> {
    let [a, b] = inputs else { return Ok(None) };
    if !a.present || !b.present {
        return Ok(None);
    }
    let geometry = matmul_geometry_from_shapes(a.shape, b.shape)?;
    let mut shape = geometry.batch_shape;
    if a.shape.len() > 1 {
        shape.push(geometry.m);
    }
    if b.shape.len() > 1 {
        shape.push(geometry.n);
    }
    Ok(Some(vec![shape]))
}

mod execute;
pub(crate) use execute::*;

mod half_product;
pub(crate) use half_product::*;

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
thread_local! {
    /// Test-only, per-thread override of the decode-GEMV gate. `None` defers to
    /// the production default; `Some(v)` forces `v` on **this thread only**,
    /// so one test's arm cannot leak into another test running concurrently.
    /// Set exclusively through [`HalfDecodeGemvScope`]. Production never reads
    /// this — the `#[cfg(test)]` lookup in [`half_decode_gemv_enabled`] compiles
    /// out entirely.
    static HALF_DECODE_GEMV_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    /// Test-only count of half GEMM tiles served by the fused widen-pack GEBP,
    /// so a test can assert *which route* ran rather than only the numbers.
    static HALF_PREFILL_GEBP_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    /// Test-only count of half GEMM tiles served by the native AVX-512 BF16
    /// kernel. `half_workspace::TilePlan` tries that kernel *before* the fused
    /// widen-pack GEBP, so on a host with `avx512bf16` a bf16 tile never
    /// reaches the GEBP. Counting both arms lets a test assert that exactly
    /// one of them ran, which keeps the dispatch guarded on every CPU instead
    /// of only on the ones that lack AVX-512 BF16.
    static HALF_NATIVE_BF16_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
thread_local! {
    /// Test-only count of decodes served by the 16-bit GEMV, so a test can
    /// assert *which route* ran rather than only the numbers. The two routes
    /// agree to half-precision rounding, so numbers alone cannot tell them
    /// apart.
    static HALF_DECODE_GEMV_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
thread_local! {
    /// Test-only count of decodes that reached the `[N, K]` GEMV *through the
    /// transpose cache*, i.e. from a weight the model stored as `[K, N]`.
    ///
    /// Separate from `HALF_DECODE_GEMV_CALLS` on purpose: that counter says a
    /// GEMV ran, this one says *which layout kernel* served it. Only the pair
    /// distinguishes the three routes a 16-bit decode can take.
    static HALF_DECODE_TRANSPOSED_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Compute `A @ B` (numpy semantics: batched, broadcast leading dims, 1-D
/// operand promotion) into a dense row-major `Vec<f32>`.
///
/// Operands may be any float dtype (`f32`/`f16`/`bf16`/`f64`). Contiguous half
/// inputs use the blocked half GEMM; other low/medium precision layouts widen to
/// dense `f32`. Both routes accumulate in `f32`. Shared by [`MatMulKernel`] and
/// the fused `FusedMatMulBias` kernel.
pub(crate) fn matmul_dense_into(
    a: &TensorView,
    b: &TensorView,
    out: &mut [f32],
    execution: &mut operation::BoundOperation<'_, '_>,
    backend: CpuBackend,
) -> Result<()> {
    let geom = matmul_geometry(a, b)?;
    if out.len() != geom.result_len {
        return Err(EpError::KernelFailed(format!(
            "MatMul requires {} destination values, received {}; supply the complete result before reading operands",
            geom.result_len,
            out.len()
        )));
    }
    if out.is_empty() {
        validate_f32_widen_input("MatMul empty A", a)?;
        validate_f32_widen_input("MatMul empty B", b)?;
        return Ok(());
    }
    {
        let mut slot = operation::OutputSlot::Initialized(out);
        if try_matmul_half_into(a, b, &geom, execution.half_tile(), &mut slot)? {
            return Ok(());
        }
    }
    let a_dense = to_dense_f32_widen("MatMul", a)?;
    let b_dense = to_dense_f32_widen("MatMul", b)?;

    matmul_dense_into_with_backend(&a_dense, &b_dense, &geom, backend, None, out, execution)
}

pub(crate) fn matmul_projection_into(
    a: &TensorView,
    b: &TensorView,
    prepack: &MatMulPrepack,
    out: &mut operation::OutputSlot<'_>,
    execution: &mut operation::BoundOperation<'_, '_>,
    backend: CpuBackend,
) -> Result<()> {
    let geom = matmul_geometry(a, b)?;
    if try_matmul_half_into(a, b, &geom, execution.half_tile(), out)? {
        return Ok(());
    }
    matmul_prepacked_into(a, b, &geom, backend, prepack, out, execution)
}

/// Compute `MatMul(A, B)` into the complete caller-supplied output buffer,
/// skipping the intermediate `Vec<f32>` allocation.
pub(crate) fn matmul_dense_prepacked_into(
    a: &TensorView,
    b: &TensorView,
    prepack: &MatMulPrepack,
    out: &mut operation::OutputSlot<'_>,
    execution: &mut operation::BoundOperation<'_, '_>,
    backend: CpuBackend,
) -> Result<()> {
    let geom = matmul_geometry(a, b)?;
    if out.len() != geom.result_len {
        return Err(EpError::KernelFailed(format!(
            "FusedMatMulBias direct output has {} elements, expected {}; supply the complete result buffer",
            out.len(),
            geom.result_len
        )));
    }
    if out.is_empty() {
        validate_f32_widen_input("MatMul prepared A", a)?;
        validate_f32_widen_input("MatMul prepared B", b)?;
        return Ok(());
    }
    matmul_prepacked_into(a, b, &geom, backend, prepack, out, execution)
}

fn matmul_prepacked_into(
    a: &TensorView,
    b: &TensorView,
    geom: &MatMulGeometry,
    backend: CpuBackend,
    prepack: &MatMulPrepack,
    out: &mut operation::OutputSlot<'_>,
    execution: &mut operation::BoundOperation<'_, '_>,
) -> Result<()> {
    if out.len() != geom.result_len {
        return Err(EpError::KernelFailed(format!(
            "MatMul prepared output has {} elements, expected {}; supply the complete result buffer",
            out.len(),
            geom.result_len
        )));
    }
    if out.is_empty() {
        validate_f32_widen_input("MatMul prepared A", a)?;
        validate_f32_widen_input("MatMul prepared B", b)?;
        return Ok(());
    }
    // Mandatory activation materialization precedes optional B admission, so
    // an optional transpose cannot consume memory needed to execute at all.
    let activation = prepack.dense(0, a)?;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if backend == CpuBackend::Accelerate
        && numel(&geom.batch_shape) <= 1
        && geom.b_promoted_rank == 2
        && (geom.m == 1 || accelerate_gemm::thin_m_gemm_eligible(geom.m, geom.k, geom.n))
        && let Some(bt) = prepack.transposed_b(b, geom.k, geom.n)?
    {
        let out = out.initialized();
        if geom.m == 1 {
            accelerate_gemm::neon_gemv_col_parallel(
                &activation,
                bt.as_slice(),
                out,
                geom.k,
                geom.n,
            );
        } else {
            #[cfg(all(test, target_arch = "aarch64"))]
            THIN_M_GEMM_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            accelerate_gemm::neon_thin_m_gemm_col_parallel(
                &activation,
                bt.as_slice(),
                out,
                geom.m,
                geom.k,
                geom.n,
            );
        }
        return Ok(());
    }
    let rhs = prepack.dense(1, b)?;
    matmul_dense_into_with_backend(
        &activation,
        &rhs,
        geom,
        backend,
        Some(prepack),
        out.initialized(),
        execution,
    )
}

#[inline]
fn dot_f32_scalar_or_neon(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON detected and slices have equal length.
        return unsafe { dot_f32_neon_1x1(a, b) };
    }
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    let n = a.len();
    while i + 4 <= n {
        s0 = a[i].mul_add(b[i], s0);
        s1 = a[i + 1].mul_add(b[i + 1], s1);
        s2 = a[i + 2].mul_add(b[i + 2], s2);
        s3 = a[i + 3].mul_add(b[i + 3], s3);
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum = a[i].mul_add(b[i], sum);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon_1x1(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    unsafe {
        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            i += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        while i < n {
            sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            i += 1;
        }
        sum
    }
}

/// Shared owned-vector GEMM: allocate the result buffer and GEMM into it.
/// Geometry is pre-computed by the caller to avoid redundant derivation.
#[cfg(all(test, target_arch = "x86_64"))]
fn matmul_result_fixture_with_geom(
    a_dense: impl AsRef<[f32]>,

    b_dense: impl AsRef<[f32]>,
    geom: &MatMulGeometry,
    backend: CpuBackend,
    prepack: Option<&MatMulPrepack>,
    execution: &mut operation::BoundOperation<'_, '_>,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; geom.result_len];

    let b = b_dense.as_ref();
    matmul_dense_into_with_backend(
        a_dense.as_ref(),
        b,
        geom,
        backend,
        prepack,
        &mut out,
        execution,
    )?;
    Ok(out)
}

/// Precomputed MatMul dimensions: 1-D promotion, inner-dim agreement, batch
/// broadcast, and per-tile element counts. Computed once so both the owned and
/// direct-output paths share exactly one geometry derivation.
pub(crate) struct MatMulGeometry {
    m: usize,
    k: usize,
    n: usize,
    a_mat: usize,
    b_mat: usize,
    c_mat: usize,
    a_batch: Vec<usize>,
    b_batch: Vec<usize>,
    a_batch_strides: Vec<i64>,
    b_batch_strides: Vec<i64>,
    batch_shape: Vec<usize>,
    /// Promoted rank of B; native decode paths require a matrix weight.
    #[allow(dead_code)]
    b_promoted_rank: usize,
    /// Total elements in the result: `batch_count * c_mat`.
    result_len: usize,
}

impl MatMulGeometry {
    pub(super) fn result_len(&self) -> usize {
        self.result_len
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(super) fn is_unbatched_row(&self) -> bool {
        self.m == 1 && numel(&self.batch_shape) <= 1
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(super) fn inner_dim(&self) -> usize {
        self.k
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(super) fn columns(&self) -> usize {
        self.n
    }
}

/// Derive [`MatMulGeometry`] from the two operand views (numpy matmul
/// semantics: 1-D promotion, inner-dim check, broadcast leading dims).
pub(crate) fn matmul_geometry(a: &TensorView, b: &TensorView) -> Result<MatMulGeometry> {
    matmul_geometry_from_shapes(a.shape, b.shape)
}

fn checked_matmul_numel(shape: &[usize], operand: &str) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize,|elements,&extent|elements.checked_mul(extent)).ok_or_else(|| EpError::KernelFailed(format!("MatMul {operand} shape {shape:?} element count overflowed usize; reduce the dimensions")))
}

pub(super) fn matmul_geometry_from_shapes(
    a_raw: &[usize],
    b_raw: &[usize],
) -> Result<MatMulGeometry> {
    // Promote 1-D operands per numpy matmul: a [K] -> [1,K] (drop row after),
    // b [K] -> [K,1] (drop col after).
    let a_1d = a_raw.len() == 1;
    let b_1d = b_raw.len() == 1;
    let a_shape: Vec<usize> = if a_1d {
        vec![1, a_raw[0]]
    } else {
        a_raw.to_vec()
    };
    let b_shape: Vec<usize> = if b_1d {
        vec![b_raw[0], 1]
    } else {
        b_raw.to_vec()
    };

    if a_shape.len() < 2 || b_shape.len() < 2 {
        return Err(EpError::KernelFailed(
            "MatMul: operands must be at least 1-D".into(),
        ));
    }

    let m = a_shape[a_shape.len() - 2];
    let k = a_shape[a_shape.len() - 1];
    let k2 = b_shape[b_shape.len() - 2];
    let n = b_shape[b_shape.len() - 1];
    if k != k2 {
        return Err(EpError::KernelFailed(format!(
            "MatMul: inner dims disagree ({k} vs {k2})"
        )));
    }

    // Broadcast the batch (leading) dimensions.
    let a_batch = a_shape[..a_shape.len() - 2].to_vec();
    let b_batch = b_shape[..b_shape.len() - 2].to_vec();
    let batch_shape = broadcast_shapes(&a_batch, &b_batch)?;
    let batch_count = checked_matmul_numel(&batch_shape, "batch")?;
    // Empty results never use matrix offsets or batch strides. Do not reject
    // or overflow irrelevant large extents before the no-op can return.
    if batch_count == 0 || m == 0 || n == 0 {
        return Ok(MatMulGeometry {
            m,
            k,
            n,
            a_mat: 0,
            b_mat: 0,
            c_mat: 0,
            a_batch_strides: vec![0; a_batch.len()],
            b_batch_strides: vec![0; b_batch.len()],
            a_batch,
            b_batch,
            batch_shape,
            b_promoted_rank: b_shape.len(),
            result_len: 0,
        });
    }
    i64::try_from(batch_count).map_err(|_| EpError::KernelFailed(format!("MatMul batch shape {batch_shape:?} exceeds signed-stride addressability; reduce the batch dimensions")))?;
    let a_mat = checked_matmul_numel(&[m, k], "A matrix")?;
    let b_mat = checked_matmul_numel(&[k, n], "B matrix")?;
    let c_mat = checked_matmul_numel(&[m, n], "output matrix")?;
    let result_len = batch_count.checked_mul(c_mat).ok_or_else(|| EpError::KernelFailed(format!("MatMul broadcast result {batch_shape:?} x [{m}, {n}] element count overflowed usize; reduce the dimensions")))?;
    let a_batch_strides = compute_contiguous_strides(&a_batch)?;
    let b_batch_strides = compute_contiguous_strides(&b_batch)?;

    Ok(MatMulGeometry {
        m,
        k,
        n,
        a_mat,
        b_mat,
        c_mat,
        a_batch,
        b_batch,
        a_batch_strides,
        b_batch_strides,
        batch_shape,
        b_promoted_rank: b_shape.len(),
        result_len,
    })
}

/// Run the GEMM (single, batched, or broadcast) into the caller-supplied
/// row-major `out` slice. `out.len()` MUST equal `geom.result_len`; a mismatch
/// returns an `EpError` before any write. This is the single code path shared by
/// the owned-vector wrapper and the direct-output fast path.
fn matmul_dense_into_with_backend(
    a_dense: &[f32],

    b_dense: &[f32],
    geom: &MatMulGeometry,
    backend: CpuBackend,
    prepack: Option<&MatMulPrepack>,
    out: &mut [f32],
    execution: &mut operation::BoundOperation<'_, '_>,
) -> Result<()> {
    if out.len() != geom.result_len {
        return Err(EpError::KernelFailed(format!(
            "MatMul: output buffer length {} does not match result length {}; supply the complete result buffer",
            out.len(),
            geom.result_len
        )));
    }

    // Any zero dimension (batch, M, or N) yields an empty result — matching
    // numpy/ONNX reference semantics. Return before the compute loop, which
    // otherwise runs once even for a zero-sized batch (a `loop { … } while`) and
    // would index into empty operand slices.
    if out.is_empty() {
        return Ok(());
    }

    if geom.k == 0 {
        out.fill(0.0);
        return Ok(());
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    let (m, k, n) = (geom.m, geom.k, geom.n);
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    let _ = backend;
    let (a_mat, b_mat, c_mat) = (geom.a_mat, geom.b_mat, geom.c_mat);

    let _ = &prepack;

    // Accelerate hybrid M=1 fast path (macOS/iOS):
    //
    // Column-parallel NEON GEMV on pre-transposed B_T, parallelized via the
    // Rayon decode pool. Single-threaded for small matrices (dispatch > compute).
    // Accelerate sgemv was measured at ~30-50 µs GCD wake-up overhead per call,
    // making it SLOWER than single-threaded NEON for L2-resident matrices (the
    // wake-up dominates the compute saving). Accelerate sgemm is retained for
    // M>1 prefill where AMX provides genuine compute benefit.
    //
    // Treat batch_shape with product ≤ 1 as non-batched: during decode the
    // activation is typically [1, 1, K] against a [K, N] weight, giving
    // batch_shape = [1]. The single-element batch is equivalent to no batch
    // and must not skip this optimized path.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if backend == CpuBackend::Accelerate
        && m == 1
        && numel(&geom.batch_shape) <= 1
        && geom.b_promoted_rank == 2
    {
        accelerate_gemm::neon_gemv_parallel(a_dense, b_dense, out, k, n)?;
        return Ok(());
    }

    // A batch product of 1 (e.g. batch_shape = [1] from a [1,1,K] activation
    // against a [K,N] weight) is equivalent to no batch. Use the non-batched
    // path to pick up packed_b, avoid the per-batch iteration overhead, and
    // stay consistent with the Accelerate M=1 fast path above.
    if numel(&geom.batch_shape) <= 1 {
        // No effective batch dims: a single matmul.

        execution.run_f32(a_dense, b_dense, out)?;
    } else {
        let mut bidx = vec![0usize; geom.batch_shape.len()];
        let mut b_out = 0usize;
        loop {
            let a_off = broadcast_offset(&bidx, &geom.a_batch, &geom.a_batch_strides) * a_mat;
            let b_off = broadcast_offset(&bidx, &geom.b_batch, &geom.b_batch_strides) * b_mat;
            let a_tile = &a_dense[a_off..a_off + a_mat];
            let c_tile = &mut out[b_out * c_mat..b_out * c_mat + c_mat];

            execution.run_f32(a_tile, &b_dense[b_off..b_off + b_mat], c_tile)?;
            b_out += 1;
            if !next_index(&geom.batch_shape, &mut bidx) {
                break;
            }
        }
    }

    Ok(())
}

/// Element offset of batch index `bidx` into a batch of shape `batch`,
/// broadcasting any size-1 axis (stride 0). `bidx` is indexed over the
/// broadcast (output) batch shape, right-aligned onto `batch`.
fn broadcast_offset(bidx: &[usize], batch: &[usize], batch_strides: &[i64]) -> usize {
    let out_rank = bidx.len();
    let mut off = 0i64;
    for axis in 0..batch.len() {
        let out_axis = axis + (out_rank - batch.len());
        let i = if batch[axis] == 1 { 0 } else { bidx[out_axis] };
        off += batch_strides[axis] * i as i64;
    }
    off as usize
}

pub(super) fn half_metadata(inputs: &[nxrt_ep_api::TensorMetadata<'_>]) -> bool {
    inputs
        .first()
        .zip(inputs.get(1))
        .is_some_and(|(a, b)| half_storage_format(a.dtype, b.dtype).is_some())
}

#[cfg(test)]
fn with_operation_fixture<T>(
    plan: &operation::OperationPlan,
    run: impl FnOnce(&mut operation::BoundOperation<'_, '_>) -> Result<T>,
) -> Result<T> {
    let requirement = plan.requirement();
    let mut backing = vec![
        std::mem::MaybeUninit::<u128>::uninit();
        (requirement.capacity.preferred() as usize).div_ceil(16)
    ];
    let workspace = (!backing.is_empty()).then(|| {
        nxrt_ep_api::WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
            backing.len() * 16,
        )
    });
    // SAFETY: explicit fixture-owned aligned backing is exclusive until the
    // blocking callback returns; no borrowed tile can escape this operation.
    let mut tile = unsafe { plan.bind(workspace) }?;
    run(&mut tile)
}
#[cfg(test)]
fn try_matmul_half_fixture(
    a: &TensorView,
    b: &TensorView,
    geom: &MatMulGeometry,
    backend: CpuBackend,
) -> Result<Option<Vec<f32>>> {
    let plan = operation::OperationPlan::dense(a, b, geom, backend)?;
    with_operation_fixture(&plan, |tile| {
        let mut result = vec![0.; geom.result_len];
        let ran = {
            let mut slot = operation::OutputSlot::Initialized(&mut result);
            try_matmul_half_into(a, b, geom, tile.half_tile(), &mut slot)?
        };
        Ok(ran.then_some(result))
    })
}
#[cfg(test)]
fn matmul_dense_fixture(a: &TensorView, b: &TensorView) -> Result<Vec<f32>> {
    let geom = matmul_geometry(a, b)?;
    let plan = operation::OperationPlan::dense(a, b, &geom, CpuBackend::from_env().unwrap())?;
    with_operation_fixture(&plan, |tile| {
        let mut result = vec![0.; geom.result_len];
        matmul_dense_into(a, b, &mut result, tile, CpuBackend::from_env().unwrap())?;
        Ok(result)
    })
}
#[cfg(test)]
#[path = "matmul/operation_tests.rs"]
mod operation_tests;
#[cfg(test)]
#[path = "matmul/result_workspace_tests.rs"]
mod result_workspace_tests;
#[cfg(test)]
mod tests;

/// #1702: keeps the weight-cache *accounting* honest, as distinct from the
/// weight-cache *governance* `.github/workflows/weight-cache-guard.yml`
/// already enforces.
///
/// # The escape this closes
///
/// The governance guard greps new `OnceLock<..Cache..>` declarations and makes
/// the author declare a retained-weight policy. It is a good guard for
/// "somebody added a new cache". It says nothing about the *other* half, which
/// is how #1702 escaped: the cache already existed and was already governed,
/// and a new **route** (`FusedMatMulBias` reaching the shared decode GEMV) was
/// pointed at it. `node_weight_transpose_cache_bytes` named `MatMul` explicitly
/// and returned 0 for `FusedMatMulBias` — a comment that was true when written
/// and false the moment the two operators were unified. Nothing failed. The
/// memory plan would simply have under-budgeted every fused projection.
///
/// A per-route hand-written reconciliation test (`gemm.rs`'s
/// `predicted_transpose_bytes_equal_actual_after_gemm_execution`) cannot close
/// this either, because the omission and the missing test are the *same*
/// omission: whoever forgets the predictor forgets its test.
///
/// # The property
///
/// The only structure that cannot be silently omitted is one derived from the
/// **real registry**. [`weight_cache_accounting_classification`] must answer
/// for every `(op_type, domain)` in `build_cpu_registry`, and the test below
/// walks `OpRegistry::keys()` to check that. Registering a kernel without
/// classifying it fails the test with the file and line to edit — the author is
/// *forced* to state whether their op retains weight-scaled bytes, at the
/// moment they add it, rather than being trusted to remember.
#[cfg(test)]
mod weight_cache_accounting;
