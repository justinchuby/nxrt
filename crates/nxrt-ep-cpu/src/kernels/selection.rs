//! Value selection kernels: `Clip`, `ArgMax`, `ArgMin`, `TopK`, and `NonZero`.

use core::cmp::Ordering;
use std::mem::MaybeUninit;

use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, KernelSizedOutput, Result, TensorMut, TensorView,
};
use nxrt_ep_ops::non_max_suppression::{NmsParameters, non_max_suppression};
use nxrt_ir::{DataType, Node};

use super::{check_arity, contiguous_f32_slice, to_dense_f32, to_dense_i64, write_dense_bytes};
use crate::dispatch_arith;
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense, to_dense_bool,
    to_dense_borrowed, validate_host_output, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_ARG_ELEMENTS: usize = 16 * 1024;
#[cfg(not(miri))]
const ARG_TILE_BYTES: usize = 32 * 1024;
const ARG_COL_TILE: usize = 128;

const TOPK_SMALL_K_STACK: usize = 16;
const MIN_PARALLEL_TOPK_ELEMENTS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const TOPK_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

#[cfg(test)]
static PARALLEL_TOPK_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_topk_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_TOPK_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub struct ClipKernel {
    min: Option<f32>,
    max: Option<f32>,
}
pub struct ClipFactory;
impl KernelFactory for ClipFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ClipKernel {
            min: node.attr("min").and_then(|a| a.as_float()),
            max: node.attr("max").and_then(|a| a.as_float()),
        }))
    }
}
impl Kernel for ClipKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Clip", inputs, outputs, 1, 3, 1)?;
        dispatch_arith!(inputs[0].dtype, "Clip", T => {
            clip_execute::<T>(self, inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

fn validate_clip_storage<T: NumericElem>(
    inputs: &[TensorView],
    output: &TensorMut,
) -> Result<usize> {
    use crate::strided::validate_host_storage;
    if output.dtype != T::DTYPE || output.shape != inputs[0].shape {
        return Err(EpError::KernelFailed(format!(
            "Clip: output must match input dtype {:?} and shape {:?}, got {:?} {:?}; bind an output with the input's type and dimensions",
            T::DTYPE,
            inputs[0].shape,
            output.dtype,
            output.shape,
        )));
    }
    let input = validate_host_storage::<T>("Clip", "input 0", &inputs[0])?;
    for (index, bound) in inputs.iter().enumerate().skip(1) {
        if !bound.is_absent() {
            let label = if index == 1 {
                "min input 1"
            } else {
                "max input 2"
            };
            let geometry = validate_host_storage::<T>("Clip", label, bound)?;
            if geometry.elements() != 1 {
                return Err(EpError::KernelFailed(format!(
                    "Clip: {label} must contain one scalar value, got shape {:?}; bind a scalar of type {:?}",
                    bound.shape,
                    T::DTYPE,
                )));
            }
        }
    }
    let output_view = TensorView::new(
        nxrt_ep_api::DevicePtr(output.data.0.cast_const()),
        output.dtype,
        output.shape,
        output.strides,
        output.device,
    )
    .with_byte_offset(output.byte_offset);
    validate_host_storage::<T>("Clip", "output 0", &output_view)?;
    Ok(input.elements())
}

fn clip_execute<T: NumericElem + PartialOrd + Copy + Send + Sync>(
    kernel: &ClipKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    // Validate every supplied descriptor before either implementation can read
    // a bound or form a raw dense slice. The feature never changes this contract.
    let elements = validate_clip_storage::<T>(inputs, &outputs[0])?;
    if elements != 0 && clip_dense(kernel, inputs, &mut outputs[0])? {
        return Ok(());
    }
    clip_typed::<T>(kernel, inputs, outputs)
}

/// Fast dense Clip using shared SIMD infrastructure. Uses NEON on aarch64,
/// plain scalar loop elsewhere. Avoids the `to_dense` allocation that
/// dominates MobileNetV2 inference (35 Clip nodes × large spatial tensors).
///
/// Accepts forward dense permutations, not just row-major contiguous layout.
/// The shared walker validates Host spans, alignment and slice exclusivity;
/// reversed, unaligned and shifted half overlaps use the typed snapshot;
/// exact half origins use a single mutable borrow.
///
/// Handles f32, f16, and bf16 inputs. Bounds are read as f32 regardless of
/// their homogeneous storage dtype after validation; half bounds widen to the
/// same f32 compute domain as their input values.
fn clip_dense(kernel: &ClipKernel, inputs: &[TensorView], output: &mut TensorMut) -> Result<bool> {
    let input_dtype = inputs[0].dtype;
    // Only handle float types we have SIMD for.
    if !matches!(
        input_dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return Ok(false);
    }

    // Resolve bounds — read as f32 regardless of bound tensor dtype.
    let minimum = if inputs.len() > 1 && !inputs[1].is_absent() {
        read_scalar_as_f32(&inputs[1])?
    } else {
        kernel.min.unwrap_or(f32::NEG_INFINITY)
    };
    let maximum = if inputs.len() > 2 && !inputs[2].is_absent() {
        read_scalar_as_f32(&inputs[2])?
    } else {
        kernel.max.unwrap_or(f32::INFINITY)
    };
    if minimum > maximum {
        return Err(EpError::KernelFailed(
            "Clip: min must not exceed max".into(),
        ));
    }

    use super::dense_elementwise::{ClipOp, try_dense_elementwise};
    let op = ClipOp { minimum, maximum };
    let handled = try_dense_elementwise(&op, &inputs[0], output)?;
    if handled {
        CLIP_F32_FAST_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(handled)
}

/// Read a scalar tensor as f32, regardless of its storage dtype.
fn read_scalar_as_f32(view: &TensorView) -> Result<f32> {
    match view.dtype {
        DataType::Float32 => scalar_typed::<f32>("Clip bound", view),
        DataType::Float16 => {
            let v = scalar_typed::<half::f16>("Clip bound", view)?;
            Ok(v.to_f32())
        }
        DataType::BFloat16 => {
            let v = scalar_typed::<half::bf16>("Clip bound", view)?;
            Ok(v.to_f32())
        }
        dtype => Err(EpError::KernelFailed(format!(
            "Clip: dense float bounds require FLOAT/FLOAT16/BFLOAT16, got {dtype:?}; use the validated input dtype"
        ))),
    }
}

/// Dispatch counter proving the fast Clip path fires.
#[doc(hidden)]
pub static CLIP_F32_FAST_TEST_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Bulk f32 clamp: dst[i] = clamp(src[i], minimum, maximum).
/// Uses NEON fmax/fmin on aarch64; scalar loop elsewhere.
#[inline]
fn clip_typed<T: NumericElem + PartialOrd + Copy + Send + Sync>(
    kernel: &ClipKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    // Read scalar bounds before `execute_typed_unary` mutates `outputs[0]` so
    // even a min/max scalar aliasing the output buffer stays sound.
    let min = if inputs.len() > 1 && !inputs[1].is_absent() {
        Some(scalar_typed::<T>("Clip min", &inputs[1])?)
    } else {
        kernel.min.map(T::from_f32_scalar)
    };
    let max = if inputs.len() > 2 && !inputs[2].is_absent() {
        Some(scalar_typed::<T>("Clip max", &inputs[2])?)
    } else {
        kernel.max.map(T::from_f32_scalar)
    };
    if let (Some(min), Some(max)) = (min, max)
        && min > max
    {
        return Err(EpError::KernelFailed(
            "Clip: min must not exceed max".into(),
        ));
    }

    let fp_guarded = matches!(
        T::DTYPE,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
    );
    super::unary_math::execute_typed_unary::<T>(
        "Clip",
        &inputs[0],
        &mut outputs[0],
        fp_guarded,
        move |x| {
            let x = if let Some(min) = min {
                if x < min { min } else { x }
            } else {
                x
            };
            if let Some(max) = max {
                if x > max { max } else { x }
            } else {
                x
            }
        },
    )
}

fn scalar_typed<T: NumericElem>(name: &str, view: &TensorView) -> Result<T> {
    let x = to_dense::<T>(view)?;
    if x.len() == 1 {
        Ok(x[0])
    } else {
        Err(EpError::KernelFailed(format!("{name} must be a scalar")))
    }
}

#[derive(Clone, Copy)]
enum ArgOp {
    Max,
    Min,
}
pub struct ArgKernel {
    op: ArgOp,
    axis: i64,
    keepdims: bool,
    select_last_index: bool,
}
pub struct ArgMaxFactory;
pub struct ArgMinFactory;
fn arg_factory(node: &Node, op: ArgOp) -> Box<dyn Kernel> {
    Box::new(ArgKernel {
        op,
        axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0),
        keepdims: node.attr("keepdims").and_then(|a| a.as_int()).unwrap_or(1) != 0,
        select_last_index: node
            .attr("select_last_index")
            .and_then(|a| a.as_int())
            .unwrap_or(0)
            != 0,
    })
}
impl KernelFactory for ArgMaxFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(arg_factory(node, ArgOp::Max))
    }
}
impl KernelFactory for ArgMinFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(arg_factory(node, ArgOp::Min))
    }
}
impl Kernel for ArgKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = match self.op {
            ArgOp::Max => "ArgMax",
            ArgOp::Min => "ArgMin",
        };
        check_arity(name, inputs, outputs, 1, 1, 1)?;
        if outputs[0].dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(format!(
                "{name}: output must be Int64"
            )));
        }
        if arg_reduce_contiguous_f32(self, name, &inputs[0], &mut outputs[0])? {
            return Ok(());
        }
        dispatch_arith!(inputs[0].dtype, name, T => {
            arg_reduce::<T>(self, name, &inputs[0], &mut outputs[0])
        })
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod simd_arg_avx2 {
    use super::ArgOp;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_mask_8(v: __m256, vbest: __m256, op: ArgOp, select_last: bool) -> i32 {
        match (op, select_last) {
            (ArgOp::Max, false) => _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, vbest)),
            (ArgOp::Max, true) => _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(v, vbest)),
            (ArgOp::Min, false) => _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, vbest)),
            (ArgOp::Min, true) => _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(v, vbest)),
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn arg_row_f32(row: &[f32], op: ArgOp, select_last: bool) -> usize {
        let n = row.len();
        let first = row[0];
        if first.is_nan() {
            return 0;
        }
        let mut best = 0usize;
        let mut best_val = first;
        let mut vbest = _mm256_set1_ps(best_val);
        let ptr = row.as_ptr();
        let mut d = 1usize;

        // SAFETY: `d + 32 <= n` keeps all four 8-lane unaligned loads in bounds.
        // Ordered AVX comparisons return 0 for NaN lanes and treat -0.0 == +0.0,
        // matching Rust `>`/`>=`/`<`/`<=` bit-for-bit.
        unsafe {
            while d + 32 <= n {
                let m0 = cmp_mask_8(_mm256_loadu_ps(ptr.add(d)), vbest, op, select_last);
                let m1 = cmp_mask_8(_mm256_loadu_ps(ptr.add(d + 8)), vbest, op, select_last);
                let m2 = cmp_mask_8(_mm256_loadu_ps(ptr.add(d + 16)), vbest, op, select_last);
                let m3 = cmp_mask_8(_mm256_loadu_ps(ptr.add(d + 24)), vbest, op, select_last);
                if (m0 | m1 | m2 | m3) != 0 {
                    for k in d..d + 32 {
                        let c = *ptr.add(k);
                        let better = match op {
                            ArgOp::Max => c > best_val,
                            ArgOp::Min => c < best_val,
                        };
                        if better || (select_last && c == best_val) {
                            best = k;
                            best_val = c;
                        }
                    }
                    vbest = _mm256_set1_ps(best_val);
                }
                d += 32;
            }
            while d + 8 <= n {
                if cmp_mask_8(_mm256_loadu_ps(ptr.add(d)), vbest, op, select_last) != 0 {
                    for k in d..d + 8 {
                        let c = *ptr.add(k);
                        let better = match op {
                            ArgOp::Max => c > best_val,
                            ArgOp::Min => c < best_val,
                        };
                        if better || (select_last && c == best_val) {
                            best = k;
                            best_val = c;
                        }
                    }
                    vbest = _mm256_set1_ps(best_val);
                }
                d += 8;
            }
            while d < n {
                let c = *ptr.add(d);
                let better = match op {
                    ArgOp::Max => c > best_val,
                    ArgOp::Min => c < best_val,
                };
                if better || (select_last && c == best_val) {
                    best = d;
                    best_val = c;
                }
                d += 1;
            }
        }
        best
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod simd_arg_neon {
    use super::ArgOp;
    use std::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn cmp_mask_4(
        v: float32x4_t,
        vbest: float32x4_t,
        op: ArgOp,
        select_last: bool,
    ) -> uint32x4_t {
        match (op, select_last) {
            (ArgOp::Max, false) => vcgtq_f32(v, vbest),
            (ArgOp::Max, true) => vcgeq_f32(v, vbest),
            (ArgOp::Min, false) => vcltq_f32(v, vbest),
            (ArgOp::Min, true) => vcleq_f32(v, vbest),
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn arg_row_f32(row: &[f32], op: ArgOp, select_last: bool) -> usize {
        let n = row.len();
        let first = row[0];
        if first.is_nan() {
            return 0;
        }
        let mut best = 0usize;
        let mut best_val = first;
        let mut vbest = vdupq_n_f32(best_val);
        let ptr = row.as_ptr();
        let mut d = 1usize;

        // SAFETY: `d + 16 <= n` bounds all four 4-lane loads within `row`.
        // ARM NEON `vcgtq`/`vcgeq`/`vcltq`/`vcleq` return 0 for NaN lanes and
        // treat -0.0 == +0.0, matching Rust `>`/`>=`/`<`/`<=` exactly.
        unsafe {
            while d + 16 <= n {
                let m0 = cmp_mask_4(vld1q_f32(ptr.add(d)), vbest, op, select_last);
                let m1 = cmp_mask_4(vld1q_f32(ptr.add(d + 4)), vbest, op, select_last);
                let m2 = cmp_mask_4(vld1q_f32(ptr.add(d + 8)), vbest, op, select_last);
                let m3 = cmp_mask_4(vld1q_f32(ptr.add(d + 12)), vbest, op, select_last);
                let combined = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
                if vmaxvq_u32(combined) != 0 {
                    for k in d..d + 16 {
                        let c = *ptr.add(k);
                        let better = match op {
                            ArgOp::Max => c > best_val,
                            ArgOp::Min => c < best_val,
                        };
                        if better || (select_last && c == best_val) {
                            best = k;
                            best_val = c;
                        }
                    }
                    vbest = vdupq_n_f32(best_val);
                }
                d += 16;
            }
            while d + 4 <= n {
                let m = cmp_mask_4(vld1q_f32(ptr.add(d)), vbest, op, select_last);
                if vmaxvq_u32(m) != 0 {
                    for k in d..d + 4 {
                        let c = *ptr.add(k);
                        let better = match op {
                            ArgOp::Max => c > best_val,
                            ArgOp::Min => c < best_val,
                        };
                        if better || (select_last && c == best_val) {
                            best = k;
                            best_val = c;
                        }
                    }
                    vbest = vdupq_n_f32(best_val);
                }
                d += 4;
            }
            while d < n {
                let c = *ptr.add(d);
                let better = match op {
                    ArgOp::Max => c > best_val,
                    ArgOp::Min => c < best_val,
                };
                if better || (select_last && c == best_val) {
                    best = d;
                    best_val = c;
                }
                d += 1;
            }
        }
        best
    }
}

#[inline]
fn arg_row_scalar<T: Copy + PartialOrd + PartialEq>(
    row: &[T],
    op: ArgOp,
    select_last: bool,
) -> usize {
    let mut best = 0usize;
    let mut best_val = row[0];
    for (d, &candidate) in row.iter().enumerate().skip(1) {
        let better = match op {
            ArgOp::Max => candidate > best_val,
            ArgOp::Min => candidate < best_val,
        };
        if better || (select_last && candidate == best_val) {
            best = d;
            best_val = candidate;
        }
    }
    best
}

#[inline]
fn arg_row_typed<T: NumericElem + PartialOrd + PartialEq>(
    row: &[T],
    op: ArgOp,
    select_last: bool,
    use_simd: bool,
) -> usize {
    let _ = use_simd;
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
    if T::DTYPE == DataType::Float32 && use_simd && row.len() >= 16 {
        // SAFETY: `T::DTYPE == Float32` guarantees `T` is `f32`.
        let f32_row = unsafe { std::slice::from_raw_parts(row.as_ptr().cast::<f32>(), row.len()) };
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime AVX2 verified.
            return unsafe { simd_arg_avx2::arg_row_f32(f32_row, op, select_last) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: runtime NEON verified.
            return unsafe { simd_arg_neon::arg_row_f32(f32_row, op, select_last) };
        }
    }
    arg_row_scalar(row, op, select_last)
}

fn fill_arg_strided_tile<T: Copy + PartialOrd + PartialEq>(
    x: &[T],
    dst_row: &mut [MaybeUninit<i64>],
    slab_base: usize,
    col: usize,
    w: usize,
    width: usize,
    inner: usize,
    op: ArgOp,
    select_last: bool,
) {
    debug_assert!(w <= ARG_COL_TILE);
    let first_row = &x[slab_base + col..slab_base + col + w];
    let mut best_vals = [first_row[0]; ARG_COL_TILE];
    let mut best_idxs = [0usize; ARG_COL_TILE];
    best_vals[..w].copy_from_slice(first_row);
    for d in 1..width {
        let row = &x[slab_base + d * inner + col..slab_base + d * inner + col + w];
        for j in 0..w {
            let candidate = row[j];
            let cur = best_vals[j];
            let better = match op {
                ArgOp::Max => candidate > cur,
                ArgOp::Min => candidate < cur,
            };
            if better || (select_last && candidate == cur) {
                best_vals[j] = candidate;
                best_idxs[j] = d;
            }
        }
    }
    for (slot, &best) in dst_row[..w].iter_mut().zip(&best_idxs[..w]) {
        slot.write(best as i64);
    }
}

fn fill_arg_uninit<T: NumericElem + PartialOrd + PartialEq + Sync>(
    x: &[T],
    dst: &mut [MaybeUninit<i64>],
    outer: usize,
    width: usize,
    inner: usize,
    op: ArgOp,
    select_last: bool,
) {
    let slab_len = width * inner;
    debug_assert_eq!(x.len(), outer * slab_len);
    debug_assert_eq!(dst.len(), outer * inner);
    let use_simd = crate::task_runtime::caller_has_standard_fp_mode();

    if inner == 1 {
        #[cfg(not(miri))]
        if outer >= 2 && x.len() >= MIN_PARALLEL_ARG_ELEMENTS && use_simd {
            let row_bytes = width.saturating_mul(size_of::<T>()).max(1);
            let min_rows = (ARG_TILE_BYTES / row_bytes).clamp(1, outer);
            if outer / min_rows >= 2 {
                crate::task_runtime::chunk_runs_mut(dst, 1, min_rows, |first, run| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    for (offset, slot) in run.iter_mut().enumerate() {
                        let base = (first + offset) * width;
                        slot.write(
                            arg_row_typed(&x[base..base + width], op, select_last, true) as i64
                        );
                    }
                });
                return;
            }
        }
        for (slot, row) in dst.iter_mut().zip(x.chunks_exact(width)) {
            slot.write(arg_row_typed(row, op, select_last, use_simd) as i64);
        }
        return;
    }

    let tiles_per_outer = inner.div_ceil(ARG_COL_TILE);
    #[cfg(not(miri))]
    {
        let total_tiles = outer.saturating_mul(tiles_per_outer);
        if total_tiles >= 2 && x.len() >= MIN_PARALLEL_ARG_ELEMENTS && use_simd {
            let tile_bytes = width
                .saturating_mul(inner.min(ARG_COL_TILE))
                .saturating_mul(size_of::<T>())
                .max(1);
            let min_tiles = (ARG_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
            if total_tiles / min_tiles >= 2 {
                let dst_sync = crate::strided::SyncMutPtr(dst.as_mut_ptr());
                crate::task_runtime::for_each_range(total_tiles, min_tiles, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let dp = dst_sync.as_ptr();
                    for tile_idx in start..end {
                        let o = tile_idx / tiles_per_outer;
                        let col = (tile_idx % tiles_per_outer) * ARG_COL_TILE;
                        let w = (inner - col).min(ARG_COL_TILE);
                        let slab_base = o * slab_len;
                        // SAFETY: `(o, col..col+w)` tiles partition `dst` disjointly across
                        // workers within `0..outer * inner`.
                        let dst_tile =
                            unsafe { std::slice::from_raw_parts_mut(dp.add(o * inner + col), w) };
                        fill_arg_strided_tile(
                            x,
                            dst_tile,
                            slab_base,
                            col,
                            w,
                            width,
                            inner,
                            op,
                            select_last,
                        );
                    }
                });
                return;
            }
        }
    }
    for (o, dst_row) in dst.chunks_exact_mut(inner).enumerate() {
        let slab_base = o * slab_len;
        for tile in 0..tiles_per_outer {
            let col = tile * ARG_COL_TILE;
            let w = (inner - col).min(ARG_COL_TILE);
            fill_arg_strided_tile(
                x,
                &mut dst_row[col..col + w],
                slab_base,
                col,
                w,
                width,
                inner,
                op,
                select_last,
            );
        }
    }
}

fn arg_reduce<T: NumericElem + PartialOrd + PartialEq + Sync>(
    kernel: &ArgKernel,
    name: &str,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<()> {
    let x = to_dense_borrowed::<T>(name, input)?;
    arg_reduce_values(kernel, name, input, output, &x)
}

/// Reduce a contiguous Float32 tensor without materializing the logits.
fn arg_reduce_contiguous_f32(
    kernel: &ArgKernel,
    name: &str,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<bool> {
    if input.dtype != DataType::Float32
        || !input.device.is_host_accessible()
        || !input.is_contiguous()
        || !input.data_ptr::<f32>().is_aligned()
    {
        return Ok(false);
    }
    let x = contiguous_f32_slice(input)?;
    arg_reduce_values(kernel, name, input, output, x)?;
    Ok(true)
}

fn arg_reduce_values<T: NumericElem + PartialOrd + PartialEq + Sync>(
    kernel: &ArgKernel,
    name: &str,
    input: &TensorView,
    output: &mut TensorMut,
    x: &[T],
) -> Result<()> {
    let axis = axis(name, kernel.axis, input.shape.len())?;
    let width = input.shape[axis];
    if width == 0 {
        return Err(EpError::KernelFailed(format!(
            "{name}: reduced axis must be non-empty"
        )));
    }
    validate_host_output(name, output)?;
    let empty_outer = input.shape[..axis].contains(&0);
    let empty_inner = input.shape[axis + 1..].contains(&0);
    if empty_outer || empty_inner {
        if !output.shape.contains(&0) {
            return Err(EpError::KernelFailed(format!(
                "{name}: output shape {:?} has {} elements, expected 0 for empty input shape {:?} along axis {axis}",
                output.shape,
                output.numel(),
                input.shape
            )));
        }
        return Ok(());
    }
    let outer = nxrt_ir::checked_numel(&input.shape[..axis]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{name}: outer shape {:?} overflows element count; reduce tensor dimensions",
            &input.shape[..axis]
        ))
    })?;
    let inner = nxrt_ir::checked_numel(&input.shape[axis + 1..]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{name}: inner shape {:?} overflows element count; reduce tensor dimensions",
            &input.shape[axis + 1..]
        ))
    })?;
    let out_count = outer.checked_mul(inner).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{name}: output element count overflows usize for shape {:?}",
            input.shape
        ))
    })?;
    if output.numel() != out_count {
        return Err(EpError::KernelFailed(format!(
            "{name}: output shape {:?} has {} elements, expected {out_count} for input shape {:?} along axis {axis}",
            output.shape,
            output.numel(),
            input.shape
        )));
    }
    let _ = kernel.keepdims;
    if output_direct_write_eligible_typed::<i64>(output, out_count, &[slice_byte_range(x)]) {
        // SAFETY: `output_direct_write_eligible_typed::<i64>` verified a contiguous,
        // aligned, host-accessible `Int64` output of `out_count` elements disjoint
        // from `x`, and `fill_arg_uninit` writes every slot.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<i64>>(), out_count)
        };
        fill_arg_uninit(
            x,
            dst,
            outer,
            width,
            inner,
            kernel.op,
            kernel.select_last_index,
        );
        return Ok(());
    }
    let mut staged = Vec::<i64>::with_capacity(out_count);
    fill_arg_uninit(
        x,
        &mut staged.spare_capacity_mut()[..out_count],
        outer,
        width,
        inner,
        kernel.op,
        kernel.select_last_index,
    );
    // SAFETY: `fill_arg_uninit` initialized every slot in `0..out_count`.
    unsafe { staged.set_len(out_count) };
    write_dense::<i64>(output, &staged)
}

pub struct TopKKernel {
    axis: i64,
    largest: bool,
}

/// ONNX `NonMaxSuppression` for the standard `[batch, boxes, 4]` /
/// `[batch, classes, boxes]` representation.
pub struct NonMaxSuppressionKernel {
    center_point_box: i64,
}

pub struct NonMaxSuppressionFactory;

#[cfg(test)]
std::thread_local! {
    static NMS_SELECTION_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl KernelFactory for NonMaxSuppressionFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let center_point_box = node
            .attr("center_point_box")
            .and_then(|attribute| attribute.as_int())
            .unwrap_or(0);
        if !matches!(center_point_box, 0 | 1) {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: center_point_box must be 0 or 1, got {center_point_box}"
            )));
        }
        Ok(Box::new(NonMaxSuppressionKernel { center_point_box }))
    }
}

impl Kernel for NonMaxSuppressionKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("NonMaxSuppression", inputs, outputs, 2, 5, 1)?;
        validate_host_output("NonMaxSuppression", &outputs[0])?;
        let owned = self.compute_owned_output(inputs)?;
        if outputs[0].dtype != owned.dtype || outputs[0].shape != owned.shape {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: selected_indices output must be Int64 with shape {:?}, got \
                 {:?} with dtype {:?}",
                owned.shape, outputs[0].shape, outputs[0].dtype
            )));
        }
        write_dense_bytes(&mut outputs[0], &owned.bytes)?;
        Ok(())
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],

        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        let _workspace = kernel_execution_context.workspace();

        if requested_outputs != [true] {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: required selected_indices output must be present; got \
                 requested slots {requested_outputs:?}"
            )));
        }
        Ok(vec![Some(self.compute_owned_output(inputs)?)])
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

impl NonMaxSuppressionKernel {
    fn compute_owned_output(&self, inputs: &[TensorView]) -> Result<KernelSizedOutput> {
        if !(2..=5).contains(&inputs.len()) {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: expected 2..=5 inputs, got {}",
                inputs.len()
            )));
        }
        if inputs[0].is_absent() || inputs[1].is_absent() {
            return Err(EpError::KernelFailed(
                "NonMaxSuppression: required boxes and scores inputs must be present".into(),
            ));
        }
        for (slot, name) in [(0usize, "boxes"), (1usize, "scores")] {
            if inputs[slot].dtype != DataType::Float32 {
                return Err(EpError::KernelFailed(format!(
                    "NonMaxSuppression: {name} input must be Float32, got {:?}",
                    inputs[slot].dtype
                )));
            }
        }
        if let Some(input) = inputs.get(2).filter(|input| !input.is_absent())
            && input.dtype != DataType::Int64
        {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: max_output_boxes_per_class must be Int64, got {:?}",
                input.dtype
            )));
        }
        for (slot, name) in [(3usize, "iou_threshold"), (4usize, "score_threshold")] {
            if let Some(input) = inputs.get(slot).filter(|input| !input.is_absent())
                && input.dtype != DataType::Float32
            {
                return Err(EpError::KernelFailed(format!(
                    "NonMaxSuppression: {name} must be Float32, got {:?}",
                    input.dtype
                )));
            }
        }
        if let Some((slot, input)) = inputs
            .iter()
            .enumerate()
            .find(|(_, input)| !input.is_absent() && !input.device.is_host_accessible())
        {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: kernel-sized output execution is host-only, but input slot \
                 {slot} is on {:?}; place NonMaxSuppression on a host EP instead of copying \
                 device payloads implicitly",
                input.device
            )));
        }
        let boxes = to_dense_f32(&inputs[0])?;
        let scores = to_dense_f32(&inputs[1])?;
        let max_output_boxes_per_class = optional_i64_scalar(
            "NonMaxSuppression max_output_boxes_per_class",
            inputs.get(2),
        )?
        .unwrap_or(0);
        let iou_threshold =
            optional_f32_scalar("NonMaxSuppression iou_threshold", inputs.get(3))?.unwrap_or(0.0);
        let score_threshold =
            optional_f32_scalar("NonMaxSuppression score_threshold", inputs.get(4))?
                .unwrap_or(f32::NEG_INFINITY);
        #[cfg(test)]
        NMS_SELECTION_RUNS.with(|runs| runs.set(runs.get() + 1));
        let selected = non_max_suppression(
            &boxes,
            inputs[0].shape,
            &scores,
            inputs[1].shape,
            NmsParameters {
                max_output_boxes_per_class,
                iou_threshold,
                score_threshold,
                center_point_box: self.center_point_box,
            },
        )?;
        let bytes = selected
            .iter()
            .flat_map(|indices| indices.iter().flat_map(|index| index.to_le_bytes()))
            .collect::<Vec<_>>();
        Ok(KernelSizedOutput {
            shape: vec![selected.len(), 3],
            dtype: DataType::Int64,
            bytes: bytes.into(),
        })
    }
}

fn optional_i64_scalar(name: &str, input: Option<&TensorView>) -> Result<Option<i64>> {
    let Some(input) = input.filter(|input| !input.is_absent()) else {
        return Ok(None);
    };
    let values = to_dense_i64(input)?;
    if values.len() != 1 {
        return Err(EpError::KernelFailed(format!(
            "{name}: expected an Int64 scalar"
        )));
    }
    Ok(Some(values[0]))
}

fn optional_f32_scalar(name: &str, input: Option<&TensorView>) -> Result<Option<f32>> {
    let Some(input) = input.filter(|input| !input.is_absent()) else {
        return Ok(None);
    };
    let values = to_dense_f32(input)?;
    if values.len() != 1 {
        return Err(EpError::KernelFailed(format!(
            "{name}: expected a Float32 scalar"
        )));
    }
    Ok(Some(values[0]))
}

pub struct TopKFactory;
impl KernelFactory for TopKFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(TopKKernel {
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1),
            largest: node.attr("largest").and_then(|a| a.as_int()).unwrap_or(1) != 0,
            // `sorted` is intentionally not stored: this kernel always emits the
            // k winners in sorted order, which satisfies both `sorted=1` (must be
            // sorted) and `sorted=0` (order unspecified).
        }))
    }
}
impl Kernel for TopKKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("TopK", inputs, outputs, 2, 2, 2)?;
        inputs[0].validate()?;
        inputs[1].validate()?;
        if !inputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "TopK: input 0 is on non-host device {:?}; transfer it to CPU first",
                    inputs[0].device
                ),
            });
        }
        if !inputs[1].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "TopK: K input is on non-host device {:?}; transfer it to CPU first",
                    inputs[1].device
                ),
            });
        }
        validate_host_output("TopK", &outputs[0])?;
        validate_host_output("TopK", &outputs[1])?;
        if outputs[1].dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(
                "TopK: indices output must be Int64".into(),
            ));
        }
        if outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "TopK: values output dtype {:?} must match input dtype {:?}",
                outputs[0].dtype, inputs[0].dtype
            )));
        }
        let k_values = to_dense_i64(&inputs[1])?;
        if k_values.len() != 1 || k_values[0] < 0 {
            return Err(EpError::KernelFailed(
                "TopK: K must be a non-negative scalar".into(),
            ));
        }
        let axis = axis("TopK", self.axis, inputs[0].shape.len())?;
        let width = inputs[0].shape[axis];
        let k = usize::try_from(k_values[0]).map_err(|_| {
            EpError::KernelFailed(format!(
                "TopK: K={} does not fit in platform usize",
                k_values[0]
            ))
        })?;
        if k > width {
            return Err(EpError::KernelFailed(
                "TopK: K exceeds selected axis".into(),
            ));
        }

        let mut expected_shape = inputs[0].shape.to_vec();
        expected_shape[axis] = k;
        if outputs[0].shape != expected_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "TopK: values output shape {:?} does not match expected {expected_shape:?}",
                outputs[0].shape
            )));
        }
        if outputs[1].shape != expected_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "TopK: indices output shape {:?} does not match expected {expected_shape:?}",
                outputs[1].shape
            )));
        }

        if !matches!(
            inputs[0].dtype,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::Uint8
                | DataType::Uint16
                | DataType::Uint32
                | DataType::Uint64
                | DataType::Float16
                | DataType::BFloat16
                | DataType::Float32
                | DataType::Float64
        ) {
            return Err(EpError::KernelFailed(format!(
                "TopK: unsupported input dtype {:?}; expected a floating-point or integer tensor",
                inputs[0].dtype
            )));
        }

        if expected_shape.contains(&0) {
            return Ok(());
        }

        let outputs_span_intersect = super::outputs_may_overlap(&outputs[0], &outputs[1]);
        if outputs_span_intersect && super::outputs_actually_overlap(&outputs[0], &outputs[1]) {
            return Err(EpError::InvalidTensorView {
                reason: "TopK: values output 0 and indices output 1 alias overlapping memory; bind disjoint output buffers".into(),
            });
        }

        let outer = nxrt_ir::checked_numel(&inputs[0].shape[..axis]).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "TopK: outer shape {:?} overflows element count",
                &inputs[0].shape[..axis]
            ))
        })?;
        let inner = nxrt_ir::checked_numel(&inputs[0].shape[axis + 1..]).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "TopK: inner shape {:?} overflows element count",
                &inputs[0].shape[axis + 1..]
            ))
        })?;
        let largest = self.largest;

        macro_rules! run_ord {
            ($ty:ty) => {
                execute_topk_typed::<$ty, _>(
                    &inputs[0],
                    outputs,
                    outer,
                    width,
                    inner,
                    k,
                    false,
                    outputs_span_intersect,
                    move |a, b, ia, ib| {
                        let order = if largest { b.cmp(&a) } else { a.cmp(&b) };
                        order.then_with(|| ia.cmp(&ib))
                    },
                )
            };
        }

        match inputs[0].dtype {
            DataType::Int8 => run_ord!(i8),
            DataType::Int16 => run_ord!(i16),
            DataType::Int32 => run_ord!(i32),
            DataType::Int64 => run_ord!(i64),
            DataType::Uint8 => run_ord!(u8),
            DataType::Uint16 => run_ord!(u16),
            DataType::Uint32 => run_ord!(u32),
            DataType::Uint64 => run_ord!(u64),
            DataType::Float32 => execute_topk_typed::<f32, _>(
                &inputs[0],
                outputs,
                outer,
                width,
                inner,
                k,
                true,
                outputs_span_intersect,
                move |a, b, ia, ib| topk_order(a, b, ia, ib, largest),
            ),
            DataType::Float64 => execute_topk_typed::<f64, _>(
                &inputs[0],
                outputs,
                outer,
                width,
                inner,
                k,
                true,
                outputs_span_intersect,
                move |a, b, ia, ib| topk_order_f64(a, b, ia, ib, largest),
            ),
            DataType::Float16 => execute_topk_typed::<half::f16, _>(
                &inputs[0],
                outputs,
                outer,
                width,
                inner,
                k,
                true,
                outputs_span_intersect,
                move |a, b, ia, ib| topk_order(a.to_f32(), b.to_f32(), ia, ib, largest),
            ),
            DataType::BFloat16 => execute_topk_typed::<half::bf16, _>(
                &inputs[0],
                outputs,
                outer,
                width,
                inner,
                k,
                true,
                outputs_span_intersect,
                move |a, b, ia, ib| topk_order(a.to_f32(), b.to_f32(), ia, ib, largest),
            ),
            other => Err(EpError::KernelFailed(format!(
                "TopK: unsupported input dtype {other:?}; expected a floating-point or integer tensor"
            ))),
        }
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

#[inline]
fn sift_down_worst<T: Copy, F>(heap: &mut [(T, usize)], mut pos: usize, cmp: &F)
where
    F: Fn(T, T, usize, usize) -> Ordering,
{
    let len = heap.len();
    loop {
        let left = 2 * pos + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut worst = left;
        if right < len
            && cmp(heap[right].0, heap[left].0, heap[right].1, heap[left].1) == Ordering::Greater
        {
            worst = right;
        }
        if cmp(heap[worst].0, heap[pos].0, heap[worst].1, heap[pos].1) == Ordering::Greater {
            heap.swap(pos, worst);
            pos = worst;
        } else {
            break;
        }
    }
}

/// Select the top-`k` elements of one lane of length `width` (`k >= 1`, `k <= width`)
/// and write them to `val_dst` and `idx_dst` at stride `inner` starting at `out_base`.
///
/// # Safety
/// Every position `out_base + rank * inner` for `rank in 0..k` must be valid for
/// exclusive unaliased writes to `val_dst` and `idx_dst`.
#[allow(clippy::too_many_arguments)]
unsafe fn select_topk_lane_raw<T, F>(
    input: &[T],
    in_base: usize,
    width: usize,
    inner: usize,
    k: usize,
    val_dst: *mut MaybeUninit<T>,
    idx_dst: *mut MaybeUninit<i64>,
    out_base: usize,
    scratch: &mut Vec<(T, usize)>,
    cmp: &F,
) where
    T: Copy + Default,
    F: Fn(T, T, usize, usize) -> Ordering,
{
    let at = |j: usize| input[in_base + j * inner];

    if k == 1 {
        let mut best_val = at(0);
        let mut best_idx = 0usize;
        for j in 1..width {
            let v = at(j);
            if cmp(v, best_val, j, best_idx) == Ordering::Less {
                best_val = v;
                best_idx = j;
            }
        }
        // SAFETY: caller guarantees `out_base` is valid and exclusively owned.
        unsafe {
            val_dst.add(out_base).write(MaybeUninit::new(best_val));
            idx_dst
                .add(out_base)
                .write(MaybeUninit::new(best_idx as i64));
        }
        return;
    }

    if k <= TOPK_SMALL_K_STACK {
        let mut top = [(T::default(), 0usize); TOPK_SMALL_K_STACK];
        for j in 0..k {
            let v = at(j);
            let mut pos = j;
            while pos > 0 && cmp(v, top[pos - 1].0, j, top[pos - 1].1) == Ordering::Less {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = (v, j);
        }
        for j in k..width {
            let v = at(j);
            if cmp(v, top[k - 1].0, j, top[k - 1].1) != Ordering::Less {
                continue;
            }
            let mut pos = k - 1;
            while pos > 0 && cmp(v, top[pos - 1].0, j, top[pos - 1].1) == Ordering::Less {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = (v, j);
        }
        for (rank, &(val, idx)) in top[..k].iter().enumerate() {
            let dst = out_base + rank * inner;
            // SAFETY: caller guarantees `out_base + rank * inner` is valid and exclusive.
            unsafe {
                val_dst.add(dst).write(MaybeUninit::new(val));
                idx_dst.add(dst).write(MaybeUninit::new(idx as i64));
            }
        }
        return;
    }

    if k <= width / 8 {
        scratch.clear();
        scratch.reserve(k.saturating_sub(scratch.capacity()));
        for j in 0..k {
            scratch.push((at(j), j));
        }
        for start in (0..k / 2).rev() {
            sift_down_worst(scratch, start, cmp);
        }
        for j in k..width {
            let v = at(j);
            if cmp(v, scratch[0].0, j, scratch[0].1) == Ordering::Less {
                scratch[0] = (v, j);
                sift_down_worst(scratch, 0, cmp);
            }
        }
        scratch.sort_unstable_by(|&(va, ia), &(vb, ib)| cmp(va, vb, ia, ib));
    } else {
        scratch.clear();
        scratch.reserve(width.saturating_sub(scratch.capacity()));
        for j in 0..width {
            scratch.push((at(j), j));
        }
        if k < width {
            scratch.select_nth_unstable_by(k - 1, |&(va, ia), &(vb, ib)| cmp(va, vb, ia, ib));
            scratch.truncate(k);
        }
        scratch.sort_unstable_by(|&(va, ia), &(vb, ib)| cmp(va, vb, ia, ib));
    }

    for (rank, &(val, idx)) in scratch.iter().enumerate() {
        let dst = out_base + rank * inner;
        // SAFETY: caller guarantees `out_base + rank * inner` is valid and exclusive.
        unsafe {
            val_dst.add(dst).write(MaybeUninit::new(val));
            idx_dst.add(dst).write(MaybeUninit::new(idx as i64));
        }
    }
}

/// # Safety
/// `val_dst` and `idx_dst` must point to distinct writable regions of
/// `outer * k * inner` elements each.
#[allow(clippy::too_many_arguments)]
unsafe fn execute_topk_into_raw<T, F>(
    input: &[T],
    outer: usize,
    width: usize,
    inner: usize,
    k: usize,
    is_float: bool,
    val_dst: *mut MaybeUninit<T>,
    idx_dst: *mut MaybeUninit<i64>,
    cmp: &F,
) where
    T: Copy + Default + Send + Sync,
    F: Fn(T, T, usize, usize) -> Ordering + Sync,
{
    let lanes = outer * inner;
    let total_in_elems = lanes.saturating_mul(width);
    let can_parallel = !is_float || crate::task_runtime::caller_has_standard_fp_mode();
    if lanes >= 2 && total_in_elems >= MIN_PARALLEL_TOPK_ELEMENTS && can_parallel {
        let min_lanes = (TOPK_TASK_WORK_ELEMS / width.max(1)).clamp(1, lanes);
        if lanes / min_lanes >= 2 {
            let val_sync = crate::strided::SyncMutPtr(val_dst);
            let idx_sync = crate::strided::SyncMutPtr(idx_dst);
            let backend = crate::task_runtime::for_each_range(lanes, min_lanes, |start, end| {
                let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                let vp = val_sync.as_ptr();
                let ip = idx_sync.as_ptr();
                let mut scratch = Vec::new();
                for lane in start..end {
                    let o = lane / inner;
                    let i = lane % inner;
                    let in_base = o * width * inner + i;
                    let out_base = o * k * inner + i;
                    // SAFETY: each `lane = (o, i)` owns strictly disjoint
                    // positions `out_base + rank * inner` for `rank in 0..k`.
                    unsafe {
                        select_topk_lane_raw(
                            input,
                            in_base,
                            width,
                            inner,
                            k,
                            vp,
                            ip,
                            out_base,
                            &mut scratch,
                            cmp,
                        );
                    }
                }
            });
            record_parallel_topk_dispatch(backend);
            return;
        }
    }

    let mut scratch = Vec::new();
    for o in 0..outer {
        for i in 0..inner {
            let in_base = o * width * inner + i;
            let out_base = o * k * inner + i;
            // SAFETY: caller guarantees `val_dst` and `idx_dst` cover all lanes.
            unsafe {
                select_topk_lane_raw(
                    input,
                    in_base,
                    width,
                    inner,
                    k,
                    val_dst,
                    idx_dst,
                    out_base,
                    &mut scratch,
                    cmp,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_topk_typed<T, F>(
    input: &TensorView,
    outputs: &mut [TensorMut],
    outer: usize,
    width: usize,
    inner: usize,
    k: usize,
    is_float: bool,
    force_stage_outputs: bool,
    cmp: F,
) -> Result<()>
where
    T: NumericElem + Copy + Default + Send + Sync,
    F: Fn(T, T, usize, usize) -> Ordering + Sync,
{
    let out_len = outer
        .checked_mul(k)
        .and_then(|n| n.checked_mul(inner))
        .ok_or_else(|| EpError::KernelFailed("TopK: output element count overflowed".into()))?;
    let x = to_dense_borrowed::<T>("TopK", input)?;
    let src_range = match &x {
        std::borrow::Cow::Borrowed(slice) => Some(slice_byte_range(slice)),
        std::borrow::Cow::Owned(_) => None,
    };

    let val_direct = !force_stage_outputs
        && output_direct_write_eligible_typed::<T>(&outputs[0], out_len, src_range.as_slice());
    let idx_direct = !force_stage_outputs
        && output_direct_write_eligible_typed::<i64>(&outputs[1], out_len, src_range.as_slice());

    let mut owned_vals: Vec<MaybeUninit<T>> = if val_direct {
        Vec::new()
    } else {
        vec![MaybeUninit::uninit(); out_len]
    };
    let mut owned_idx: Vec<MaybeUninit<i64>> = if idx_direct {
        Vec::new()
    } else {
        vec![MaybeUninit::uninit(); out_len]
    };

    let val_dst = if val_direct {
        outputs[0].data_ptr_mut::<MaybeUninit<T>>()
    } else {
        owned_vals.as_mut_ptr()
    };
    let idx_dst = if idx_direct {
        outputs[1].data_ptr_mut::<MaybeUninit<i64>>()
    } else {
        owned_idx.as_mut_ptr()
    };

    // SAFETY: `val_dst` and `idx_dst` point to disjoint, aligned, writable
    // regions of `out_len` elements each, disjoint from `x`.
    unsafe {
        execute_topk_into_raw(&x, outer, width, inner, k, is_float, val_dst, idx_dst, &cmp);
    }

    if !val_direct {
        // SAFETY: `execute_topk_into_raw` initialized every element in `0..out_len`.
        let vals = unsafe { std::slice::from_raw_parts(owned_vals.as_ptr().cast::<T>(), out_len) };
        write_dense(&mut outputs[0], vals)?;
    }
    if !idx_direct {
        // SAFETY: `execute_topk_into_raw` initialized every element in `0..out_len`.
        let idx = unsafe { std::slice::from_raw_parts(owned_idx.as_ptr().cast::<i64>(), out_len) };
        write_dense(&mut outputs[1], idx)?;
    }
    Ok(())
}

#[inline]
fn cmp_float_asc_f32(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        // Neither operand is NaN, so `partial_cmp` is total and treats -0.0 == +0.0.
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

#[inline]
fn cmp_float_asc_f64(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        // Neither operand is NaN, so `partial_cmp` is total and treats -0.0 == +0.0.
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

#[inline]
pub(super) fn topk_order(a: f32, b: f32, ia: usize, ib: usize, largest: bool) -> Ordering {
    let order = if largest {
        cmp_float_asc_f32(b, a)
    } else {
        cmp_float_asc_f32(a, b)
    };
    order.then_with(|| ia.cmp(&ib))
}

#[inline]
fn topk_order_f64(a: f64, b: f64, ia: usize, ib: usize, largest: bool) -> Ordering {
    let order = if largest {
        cmp_float_asc_f64(b, a)
    } else {
        cmp_float_asc_f64(a, b)
    };
    order.then_with(|| ia.cmp(&ib))
}

#[cfg(target_endian = "little")]
fn collect_nonzero_typed<T: NumericElem + Copy>(
    input: &TensorView,
    is_nonzero: impl Fn(T) -> bool,
) -> Result<Vec<usize>> {
    let values = to_dense_borrowed::<T>("NonZero", input)?;
    let mut nonzero = Vec::new();
    for (idx, &v) in values.iter().enumerate() {
        if is_nonzero(v) {
            nonzero.push(idx);
        }
    }
    Ok(nonzero)
}

#[cfg(not(target_endian = "little"))]
fn collect_nonzero_le_bytes(input: &TensorView) -> Result<Vec<usize>> {
    let bytes = super::to_dense_bytes(input)?;
    let elem = super::elem_size(input.dtype)?;
    let mut nonzero = Vec::new();
    match input.dtype {
        DataType::Float16 | DataType::BFloat16 => {
            for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
                if (u16::from_le_bytes([chunk[0], chunk[1]]) & 0x7FFF) != 0 {
                    nonzero.push(idx);
                }
            }
        }
        DataType::Float32 => {
            for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
                if (u32::from_le_bytes(chunk.try_into().unwrap()) & 0x7FFF_FFFF) != 0 {
                    nonzero.push(idx);
                }
            }
        }
        DataType::Float64 => {
            for (idx, chunk) in bytes.chunks_exact(8).enumerate() {
                if (u64::from_le_bytes(chunk.try_into().unwrap()) & 0x7FFF_FFFF_FFFF_FFFF) != 0 {
                    nonzero.push(idx);
                }
            }
        }
        _ => {
            for (idx, chunk) in bytes.chunks_exact(elem).enumerate() {
                if chunk.iter().any(|&b| b != 0) {
                    nonzero.push(idx);
                }
            }
        }
    }
    Ok(nonzero)
}

fn fill_nonzero_coords<T>(
    nonzero: &[usize],
    shape: &[usize],
    strides: &[usize],
    dst: &mut [T],
    mut write: impl FnMut(&mut T, i64),
) {
    let rank = shape.len();
    let nnz = nonzero.len();
    if rank == 1 {
        for (&linear, slot) in nonzero.iter().zip(dst.iter_mut()) {
            write(slot, linear as i64);
        }
        return;
    }
    for d in 0..rank {
        let row = &mut dst[d * nnz..(d + 1) * nnz];
        let stride = strides[d];
        let dim = shape[d];
        if d == 0 {
            for (&linear, slot) in nonzero.iter().zip(row.iter_mut()) {
                write(slot, (linear / stride) as i64);
            }
        } else if d + 1 == rank {
            for (&linear, slot) in nonzero.iter().zip(row.iter_mut()) {
                write(slot, (linear % dim) as i64);
            }
        } else {
            for (&linear, slot) in nonzero.iter().zip(row.iter_mut()) {
                write(slot, ((linear / stride) % dim) as i64);
            }
        }
    }
}

fn validate_nonzero_input(input: &TensorView<'_>) -> Result<()> {
    input.validate()?;
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "NonZero: input 0 is on non-host device {:?}; transfer it to CPU first",
                input.device
            ),
        });
    }
    Ok(())
}

fn nonzero_indices(input: &TensorView<'_>) -> Result<Vec<usize>> {
    let numel = nxrt_ir::checked_numel(input.shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "NonZero: input shape {:?} overflows element count",
            input.shape
        ))
    })?;
    for &dim in input.shape {
        if dim > 0 && i64::try_from(dim - 1).is_err() {
            return Err(EpError::KernelFailed(format!(
                "NonZero: input dimension {dim} exceeds Int64 coordinate range"
            )));
        }
    }

    // Evaluate non-zero natively per dtype using integer bit-masks for
    // floating types so Float64 small values never underflow through f32
    // and subnormals remain nonzero even under DAZ FP control modes.
    let nonzero = if numel == 0 {
        Vec::new()
    } else {
        #[cfg(not(target_endian = "little"))]
        {
            match input.dtype {
                DataType::Bool
                | DataType::Uint8
                | DataType::Int8
                | DataType::Uint16
                | DataType::Int16
                | DataType::Uint32
                | DataType::Int32
                | DataType::Uint64
                | DataType::Int64
                | DataType::Float16
                | DataType::BFloat16
                | DataType::Float32
                | DataType::Float64 => collect_nonzero_le_bytes(input)?,
                other => {
                    return Err(EpError::KernelFailed(format!(
                        "NonZero: unsupported input dtype {other:?}"
                    )));
                }
            }
        }
        #[cfg(target_endian = "little")]
        match input.dtype {
            DataType::Bool => {
                let can_borrow = input.is_contiguous()
                    && numel <= isize::MAX as usize
                    && (input.data.0 as usize)
                        .checked_add(input.byte_offset)
                        .and_then(|start| start.checked_add(numel))
                        .is_some();
                if can_borrow {
                    // SAFETY: validated contiguous host-accessible Bool tensor of
                    // `numel <= isize::MAX` bytes with non-wrapping span.
                    let bytes =
                        unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), numel) };
                    let mut indices = Vec::new();
                    for (idx, &b) in bytes.iter().enumerate() {
                        if b != 0 {
                            indices.push(idx);
                        }
                    }
                    indices
                } else {
                    to_dense_bool(input)?
                        .into_iter()
                        .enumerate()
                        .filter_map(|(idx, b)| (b != 0).then_some(idx))
                        .collect()
                }
            }
            DataType::Uint8 => collect_nonzero_typed::<u8>(input, |v| v != 0)?,
            DataType::Int8 => collect_nonzero_typed::<i8>(input, |v| v != 0)?,
            DataType::Uint16 => collect_nonzero_typed::<u16>(input, |v| v != 0)?,
            DataType::Int16 => collect_nonzero_typed::<i16>(input, |v| v != 0)?,
            DataType::Uint32 => collect_nonzero_typed::<u32>(input, |v| v != 0)?,
            DataType::Int32 => collect_nonzero_typed::<i32>(input, |v| v != 0)?,
            DataType::Uint64 => collect_nonzero_typed::<u64>(input, |v| v != 0)?,
            DataType::Int64 => collect_nonzero_typed::<i64>(input, |v| v != 0)?,
            DataType::Float16 => {
                collect_nonzero_typed::<half::f16>(input, |v| (v.to_bits() & 0x7FFF) != 0)?
            }
            DataType::BFloat16 => {
                collect_nonzero_typed::<half::bf16>(input, |v| (v.to_bits() & 0x7FFF) != 0)?
            }
            DataType::Float32 => {
                collect_nonzero_typed::<f32>(input, |v| (v.to_bits() & 0x7FFF_FFFF) != 0)?
            }
            DataType::Float64 => {
                collect_nonzero_typed::<f64>(input, |v| (v.to_bits() & 0x7FFF_FFFF_FFFF_FFFF) != 0)?
            }
            other => {
                return Err(EpError::KernelFailed(format!(
                    "NonZero: unsupported input dtype {other:?}"
                )));
            }
        }
    };
    Ok(nonzero)
}

fn nonzero_output_count(rank: usize, nnz: usize) -> Result<usize> {
    rank.checked_mul(nnz).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "NonZero: output element count overflow ({rank} * {nnz}); reduce tensor size"
        ))
    })
}

#[derive(Default)]
pub struct NonZeroKernel {
    native_output: bool,
}

pub struct NonZeroFactory {
    pub(super) native_output: bool,
}

impl KernelFactory for NonZeroFactory {
    fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(NonZeroKernel {
            native_output: self.native_output,
        }))
    }
}

impl Kernel for NonZeroKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        self.native_output
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested: &[bool],
        _: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        if !self.native_output {
            return Err(EpError::KernelFailed(
                "NonZero: this registration requires caller-provided output storage; use the Native CPU provider for runtime-sized output".into(),
            ));
        }
        let ([input], [wanted]) = (inputs, requested) else {
            return Err(EpError::KernelFailed(format!(
                "NonZero: expected one input and one output slot, got {} and {}; preserve the compiled boundary",
                inputs.len(),
                requested.len()
            )));
        };
        if !*wanted {
            return Ok(vec![None]);
        }
        validate_nonzero_input(input)?;
        let indices = nonzero_indices(input)?;
        let rank = input.shape.len();
        let nnz = indices.len();
        let len = nonzero_output_count(rank, nnz)?
            .checked_mul(size_of::<i64>())
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "NonZero: output byte extent overflows; reduce tensor size".into(),
                )
            })?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(|error| {
            EpError::KernelFailed(format!(
                "NonZero: cannot allocate {len} output bytes ({error}); reduce tensor size"
            ))
        })?;
        if len != 0 {
            let (coordinates, _) =
                bytes.spare_capacity_mut()[..len].as_chunks_mut::<{ size_of::<i64>() }>();
            fill_nonzero_coords(
                &indices,
                input.shape,
                &contiguous(input.shape),
                coordinates,
                |slot, coordinate| {
                    for (dst, byte) in slot.iter_mut().zip(coordinate.to_le_bytes()) {
                        dst.write(byte);
                    }
                },
            );
            // SAFETY: the coordinate writer initialized rank * nnz complete
            // little-endian i64 slots, exactly len bytes of spare capacity.
            unsafe { bytes.set_len(len) };
        }
        Ok(vec![Some(KernelSizedOutput {
            shape: vec![rank, nnz],
            dtype: DataType::Int64,
            bytes: bytes.into(),
        })])
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("NonZero", inputs, outputs, 1, 1, 1)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        validate_nonzero_input(input)?;
        validate_host_output("NonZero", output)?;
        if output.dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(
                "NonZero: output must be Int64".into(),
            ));
        }
        let rank = input.shape.len();
        let nonzero = nonzero_indices(input)?;
        let nnz = nonzero.len();
        if output.shape != [rank, nnz] {
            return Err(EpError::KernelFailed(format!(
                "NonZero: output shape {:?} does not match expected [{rank}, {nnz}]",
                output.shape
            )));
        }
        if rank == 0 || nnz == 0 {
            return Ok(());
        }
        let total_out = nonzero_output_count(rank, nnz)?;
        let strides = contiguous(input.shape);

        #[cfg(target_endian = "little")]
        if output_direct_write_eligible_typed::<i64>(output, total_out, &[]) {
            // SAFETY: input borrow ended before Pass 2, and `output_direct_write_eligible_typed`
            // verified a contiguous aligned host-accessible Int64 output of `total_out` slots.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<i64>>(), total_out)
            };
            fill_nonzero_coords(&nonzero, input.shape, &strides, dst, |slot, coordinate| {
                slot.write(coordinate);
            });
            return Ok(());
        }

        let mut staged = Vec::<i64>::new();
        staged.try_reserve_exact(total_out).map_err(|_| {
            EpError::KernelFailed(format!(
                "NonZero: failed to allocate {total_out} output indices; reduce tensor size"
            ))
        })?;
        fill_nonzero_coords(
            &nonzero,
            input.shape,
            &strides,
            &mut staged.spare_capacity_mut()[..total_out],
            |slot, coordinate| {
                slot.write(coordinate);
            },
        );
        // SAFETY: `fill_nonzero_coords` initialized all `total_out` slots.
        unsafe { staged.set_len(total_out) };
        #[cfg(target_endian = "little")]
        {
            write_dense::<i64>(output, &staged)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let byte_len = total_out
                .checked_mul(std::mem::size_of::<i64>())
                .ok_or_else(|| {
                    EpError::KernelFailed("NonZero: output byte length overflow".into())
                })?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(byte_len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "NonZero: failed to allocate {byte_len} output bytes; reduce tensor size"
                ))
            })?;
            for &v in &staged {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            write_dense_bytes(output, &bytes)
        }
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}
fn axis(name: &str, raw: i64, rank: usize) -> Result<usize> {
    super::resolve_axis(name, raw, rank)
}
fn contiguous(shape: &[usize]) -> Vec<usize> {
    let mut r = vec![1; shape.len()];
    for d in (0..shape.len()).rev().skip(1) {
        r[d] = r[d + 1] * shape[d + 1];
    }
    r
}

#[cfg(test)]
mod tests;
