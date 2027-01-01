//! Elementwise kernels.
//!
//! Two tight families share this module because they share the same dense-f32
//! read/write plumbing:
//!
//! * **Binary broadcasting** — `Sub`, `Mul`, `Div`, `Mod`, `Pow`, and the variadic
//!   `Min`. Each reuses [`broadcast_apply`](super::add::broadcast_apply) (the
//!   numpy right-alignment / size-1 broadcast machinery Add already defines) so
//!   broadcasting semantics stay identical across every binary op.
//! * **Unary** — `Sqrt`, `Erf`, `Tanh`: a straight per-element map.
//!
//! Numerics target ONNX/NumPy exactly. `Erf` has no `std` intrinsic: on
//! AVX2+FMA it runs the ported MLAS polynomial in `kernels::simd_activations`
//! (what ORT's own CPU kernel evaluates), and everywhere else the pure-Rust
//! `libm::erf` (the correctly-rounded Sun/FreeBSD algorithm), keeping the crate
//! FFI-free (libm is pure Rust, no `cc`).

use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::modulo::ModMode;
use nxrt_ir::{DataType, Node};
use std::mem::MaybeUninit;

use super::add::{broadcast_apply, require_same_dtype};
use super::check_arity;
use super::simd_activations;
use crate::dtype::{NumericElem, to_dense, to_dense_f32_widen, unsupported_dtype, write_dense};
use crate::strided::numel;
use crate::{dispatch_arith, dispatch_float};
use nxrt_ep_ops::arithmetic::{ComputeDomain, ModDomain};

/// The combining operation for a binary elementwise kernel.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BinOp {
    Sub,
    Mul,
    Div,
    Pow,
    /// Variadic minimum (ONNX `Min` accepts 1..N inputs).
    Min,
    /// Variadic maximum (ONNX `Max` accepts 1..N inputs).
    Max,
    /// Variadic sum (ONNX `Sum` accepts 1..N inputs).
    Sum,
    /// Variadic arithmetic mean (ONNX `Mean` accepts 1..N inputs).
    Mean,
}

impl BinOp {
    fn name(self) -> &'static str {
        match self {
            BinOp::Sub => "Sub",
            BinOp::Mul => "Mul",
            BinOp::Div => "Div",
            BinOp::Pow => "Pow",
            BinOp::Min => "Min",
            BinOp::Max => "Max",
            BinOp::Sum => "Sum",
            BinOp::Mean => "Mean",
        }
    }

    /// Fold `acc` (accumulated left value) with a new operand `v`, in the
    /// element's compute domain. NaN-propagation for `Min`/`Max` and integer
    /// wrapping/divide semantics live in [`ComputeDomain`], so this stays a thin
    /// dtype-generic dispatch.
    fn apply<C: ComputeDomain>(self, acc: C, v: C) -> C {
        match self {
            BinOp::Sub => acc.c_sub(v),
            BinOp::Mul => acc.c_mul(v),
            BinOp::Div => acc.c_div(v),
            BinOp::Pow => acc.c_pow(v),
            BinOp::Min => acc.c_min(v),
            BinOp::Max => acc.c_max(v),
            BinOp::Sum | BinOp::Mean => acc.c_add(v),
        }
    }
}

/// Resolve a [`BinOp`] to a monomorphised combiner **once**, outside the hot
/// loop. Every arm binds `$fold` to a closure over `C: ComputeDomain` and
/// evaluates `$body`.
macro_rules! dispatch_binop {
    ($op:expr, $fold:ident => $body:expr) => {
        match $op {
            BinOp::Sub => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_sub(b);
                $body
            }
            BinOp::Mul => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_mul(b);
                $body
            }
            BinOp::Div => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_div(b);
                $body
            }
            BinOp::Pow => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_pow(b);
                $body
            }
            BinOp::Min => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_min(b);
                $body
            }
            BinOp::Max => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_max(b);
                $body
            }
            BinOp::Sum | BinOp::Mean => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_add(b);
                $body
            }
        }
    };
}

/// A stateless binary/variadic elementwise kernel.
pub struct BinaryKernel {
    op: BinOp,
    /// Structural FLOPs (one op per broadcast output element) when the input
    /// shapes were static at build time; `None` otherwise (issue #995 — never
    /// fabricated).
    flops: Option<u64>,
}

macro_rules! binary_factory {
    ($factory:ident, $variant:expr) => {
        /// Factory (no attributes).
        pub struct $factory;
        impl KernelFactory for $factory {
            fn lowered_host_work(
                &self,
                graph: &nxrt_ir::Graph,
                node: &Node,
            ) -> Option<nxrt_ep_api::KernelStructure> {
                if matches!($variant, BinOp::Sub | BinOp::Mul) {
                    super::flops::dense_f32_pointwise_work(graph, node, 2)
                } else {
                    None
                }
            }

            fn create(&self, _node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                Ok(Box::new(BinaryKernel {
                    op: $variant,
                    flops: super::flops::elementwise_flops(shapes),
                }))
            }
        }
    };
}

binary_factory!(SubFactory, BinOp::Sub);
binary_factory!(MulFactory, BinOp::Mul);
binary_factory!(DivFactory, BinOp::Div);
binary_factory!(PowFactory, BinOp::Pow);
binary_factory!(MinFactory, BinOp::Min);
binary_factory!(MaxFactory, BinOp::Max);
binary_factory!(SumFactory, BinOp::Sum);
binary_factory!(MeanFactory, BinOp::Mean);

/// Factory for ONNX `Mod`, carrying its `fmod` semantic selector.
pub struct ModFactory {
    pub since_version: u64,
}

impl KernelFactory for ModFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let mode = ModMode::parse(node)
            .map_err(|reason| EpError::KernelFailed(format!("Mod: {reason}")))?;
        Ok(Box::new(ModKernel {
            mode,
            since_version: self.since_version,
        }))
    }
}

/// ONNX `Mod`: floor or truncating remainder, with float floor added in opset 28.
pub struct ModKernel {
    mode: ModMode,
    since_version: u64,
}

impl Kernel for ModKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Mod", inputs, outputs, 2, 2, 1)?;
        self.mode
            .validate_dtype(self.since_version, inputs[0].dtype)
            .map_err(|reason| EpError::KernelFailed(format!("Mod: {reason}")))?;
        dispatch_arith!(inputs[0].dtype, "Mod", T => {
            match self.mode {
                ModMode::Floor => mod_typed::<T, true>(inputs, outputs),
                ModMode::Trunc => mod_typed::<T, false>(inputs, outputs),
            }
        })
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn mod_typed<T: NumericElem, const FLOOR: bool>(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()>
where
    T::Acc: ModDomain,
{
    require_same_dtype("Mod", &inputs[1], T::DTYPE)?;
    let lhs = to_dense::<T>(&inputs[0])?;
    let rhs = to_dense::<T>(&inputs[1])?;
    let out_shape = outputs[0].shape.to_vec();
    let mut acc = vec![T::Acc::default(); numel(&out_shape)];
    broadcast_apply(&lhs, inputs[0].shape, &out_shape, |i, value| {
        acc[i] = value.to_acc()
    })?;
    broadcast_apply(&rhs, inputs[1].shape, &out_shape, |i, divisor| {
        acc[i] = acc[i].remainder::<FLOOR>(divisor.to_acc())
    })?;
    let out = acc.into_iter().map(T::from_acc).collect::<Vec<_>>();
    write_dense::<T>(&mut outputs[0], &out)
}

impl Kernel for BinaryKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // Min/Max/Sum/Mean are variadic (1..N); the rest are strictly binary.
        let (min_in, max_in) = match self.op {
            BinOp::Min | BinOp::Max | BinOp::Sum | BinOp::Mean => (1, usize::MAX),
            _ => (2, 2),
        };
        check_arity(self.op.name(), inputs, outputs, min_in, max_in, 1)?;
        let op = self.op;
        if op == BinOp::Mul {
            crate::trace::record_kernel_metrics(inputs, outputs, || {
                (outputs[0].numel() as u64).saturating_mul(inputs.len().saturating_sub(1) as u64)
            });
        }
        if matches!(op, BinOp::Sub | BinOp::Mul | BinOp::Div)
            && (binary_contiguous(op, inputs, &mut outputs[0])
                || binary_broadcast_contiguous(op, inputs, &mut outputs[0]))
        {
            return Ok(());
        }
        match op {
            BinOp::Pow => {
                dispatch_arith!(inputs[0].dtype, op.name(), T => pow_typed::<T>(inputs, outputs))
            }
            BinOp::Sum | BinOp::Mean => {
                dispatch_float!(inputs[0].dtype, op.name(), T => binary_typed::<T>(op, inputs, outputs))
            }
            _ => {
                dispatch_arith!(inputs[0].dtype, op.name(), T => binary_typed::<T>(op, inputs, outputs))
            }
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn estimated_flops(&self) -> Option<u64> {
        self.flops
    }
}

#[inline]
fn has_negative_stride(shape: &[usize], strides: &[i64]) -> bool {
    shape
        .iter()
        .zip(strides)
        .any(|(&dim, &stride)| dim > 1 && stride < 0)
}

#[inline]
fn checked_host_byte_range(
    ptr: *const u8,
    elements: usize,
    elem_size: usize,
) -> Option<core::ops::Range<usize>> {
    let bytes = elements.checked_mul(elem_size)?;
    let start = ptr as usize;
    let end = start.checked_add(bytes)?;
    Some(start..end)
}

#[inline]
fn float_dtype_layout(dtype: DataType) -> Option<(usize, usize)> {
    match dtype {
        DataType::Float32 => Some((size_of::<f32>(), align_of::<f32>())),
        DataType::Float64 => Some((size_of::<f64>(), align_of::<f64>())),
        DataType::Float16 => Some((size_of::<half::f16>(), align_of::<half::f16>())),
        DataType::BFloat16 => Some((size_of::<half::bf16>(), align_of::<half::bf16>())),
        _ => None,
    }
}

#[inline]
fn ptr_valid_for_nonempty(ptr: *const u8, align: usize) -> bool {
    !ptr.is_null() && (ptr as usize).is_multiple_of(align)
}

/// Evaluate equal-shape Float32 operands directly into dense output.
/// Accept padded rows and at most one dense matrix transpose, avoiding
/// the input copies and accumulator of the general broadcast path.
fn binary_row_strided_f32(op: BinOp, inputs: &[TensorView], output: &mut TensorMut) -> bool {
    if output.dtype != DataType::Float32
        || inputs.len() != 2
        || inputs[0].dtype != DataType::Float32
        || inputs[1].dtype != DataType::Float32
        || inputs[0].shape != output.shape
        || inputs[1].shape != output.shape
        || !output.device.is_host_accessible()
        || !inputs[0].device.is_host_accessible()
        || !inputs[1].device.is_host_accessible()
        || output.validate().is_err()
        || inputs[0].validate().is_err()
        || inputs[1].validate().is_err()
        || !output.is_contiguous()
        || !matches!(op, BinOp::Sum | BinOp::Sub | BinOp::Mul | BinOp::Div)
    {
        return false;
    }
    let n = output.numel();
    if n == 0 {
        return true;
    }
    let layout = |v: &TensorView<'_>| {
        if let Some(row) = crate::strided::row_strided_layout(v.shape, v.strides) {
            return Some((row, false));
        }
        // A dense matrix transpose occupies the same span as a compact
        // row-major matrix. Only the read order differs. Never flatten
        // across a batch of independent transposes.
        let [prefix @ .., rows, cols] = v.shape else {
            return None;
        };
        let [.., 1, pitch] = v.strides else {
            return None;
        };
        (prefix.iter().all(|&d| d == 1) && usize::try_from(*pitch).ok()? == *rows)
            .then_some(((*rows, *cols, *cols), true))
    };
    let (Some(((r0, c0, s0), left_t)), Some(((r1, c1, s1), right_t))) =
        (layout(&inputs[0]), layout(&inputs[1]))
    else {
        return false;
    };
    if left_t && right_t {
        return false;
    }
    // Align row/col splits: if one operand is fully contiguous (r==1) and the
    // other has r>1 rows of width c, reinterpret the contiguous one as (r, c, c).
    let (cols, lhs_stride, rhs_stride) = if r0 == r1 && c0 == c1 {
        (c0, s0, s1)
    } else if r0 == 1 && r1 * c1 == c0 {
        (c1, c1, s1)
    } else if r1 == 1 && r0 * c0 == c1 {
        (c0, s0, c0)
    } else {
        return false;
    };
    run_binary_rows(
        op,
        inputs,
        output,
        cols,
        [RowAccess::Pitch(lhs_stride), RowAccess::Pitch(rhs_stride)],
        [left_t, right_t],
    )
}

#[derive(Clone, Copy)]
enum RowAccess<'a> {
    Pitch(usize),
    // Each logical row is contiguous, but outer axes may be permuted,
    // padded, or broadcast. Keep only the aligned output axes.
    Indexed {
        dims: &'a [usize],
        shape: &'a [usize],
        strides: &'a [i64],
    },
}

impl<'a> RowAccess<'a> {
    fn broadcast(v: &TensorView<'a>, out: &'a [usize]) -> Option<Self> {
        let (&width, shape) = v.shape.split_last()?;
        let (&step, strides) = v.strides.split_last()?;
        if step != 1
            || out.last() != Some(&width)
            || !shape_broadcasts_to(v.shape, out)
            || strides.iter().any(|&s| s < 0)
        {
            return None;
        }
        Some(Self::Indexed {
            dims: &out[out.len() - v.shape.len()..out.len() - 1],
            shape,
            strides,
        })
    }

    fn span(self, rows: usize, cols: usize) -> Option<usize> {
        match self {
            Self::Pitch(step) => (rows - 1).checked_mul(step)?.checked_add(cols),
            Self::Indexed { shape, strides, .. } => {
                shape.iter().zip(strides).try_fold(cols, |span, (&d, &s)| {
                    span.checked_add((d - 1).checked_mul(s as usize)?)
                })
            }
        }
    }

    // The checked span bounds every term, including for broadcast axes.
    fn offset(self, mut row: usize) -> usize {
        match self {
            Self::Pitch(step) => row * step,
            Self::Indexed {
                dims,
                shape,
                strides,
            } => {
                let mut offset = 0;
                for ((&d, &size), &step) in dims.iter().zip(shape).zip(strides).rev() {
                    if size > 1 {
                        offset += row % d * step as usize;
                    }
                    row /= d;
                }
                offset
            }
        }
    }
}

// Callers validate host f32 views, nonempty contiguous destination,
// supported arithmetic and row geometry before entering this loop.
fn run_binary_rows(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    cols: usize,
    [lhs_stride, rhs_stride]: [RowAccess<'_>; 2],
    [left_t, right_t]: [bool; 2],
) -> bool {
    let n = output.numel();
    let rows = n / cols;
    let lhs_ptr = inputs[0].data_ptr::<f32>();
    let rhs_ptr = inputs[1].data_ptr::<f32>();
    let out_ptr = output.data_ptr_mut::<f32>();
    let elem_align = std::mem::align_of::<f32>();
    if !ptr_valid_for_nonempty(lhs_ptr.cast(), elem_align)
        || !ptr_valid_for_nonempty(rhs_ptr.cast(), elem_align)
        || !ptr_valid_for_nonempty(out_ptr.cast_const().cast(), elem_align)
    {
        return false;
    }
    let (Some(lhs_span), Some(rhs_span)) =
        (lhs_stride.span(rows, cols), rhs_stride.span(rows, cols))
    else {
        return false;
    };
    let elem_size = std::mem::size_of::<f32>();
    let Some(out_range) = checked_host_byte_range(out_ptr.cast_const().cast(), n, elem_size) else {
        return false;
    };
    let Some(lhs_range) = checked_host_byte_range(lhs_ptr.cast(), lhs_span, elem_size) else {
        return false;
    };
    let Some(rhs_range) = checked_host_byte_range(rhs_ptr.cast(), rhs_span, elem_size) else {
        return false;
    };
    if (out_range.start < lhs_range.end && lhs_range.start < out_range.end)
        || (out_range.start < rhs_range.end && rhs_range.start < out_range.end)
    {
        return false;
    }
    let lhs_sync = crate::strided::SyncConstPtr(lhs_ptr);
    let rhs_sync = crate::strided::SyncConstPtr(rhs_ptr);
    // SAFETY: `output` is a validated contiguous aligned Host Float32 buffer of
    // `n = rows * cols` elements disjoint from both input spans.
    let out_uninit =
        unsafe { std::slice::from_raw_parts_mut(out_ptr.cast::<MaybeUninit<f32>>(), n) };
    let run_chunk = |first_row: usize, dst_run: &mut [MaybeUninit<f32>]| {
        let lhs_base = lhs_sync;
        let rhs_base = rhs_sync;
        for (rel_r, out) in dst_run.chunks_exact_mut(cols).enumerate() {
            let r = first_row + rel_r;
            if left_t || right_t {
                let (matrix, other, stride) = if left_t {
                    (lhs_base, rhs_base, rhs_stride)
                } else {
                    (rhs_base, lhs_base, lhs_stride)
                };
                // SAFETY: the transpose is dense with exactly n elements.
                // Read just one logical row of the other input, excluding
                // any padding. Both spans are disjoint from the output.
                let transposed = unsafe { std::slice::from_raw_parts(matrix.0, n) };
                let row =
                    unsafe { std::slice::from_raw_parts(other.0.add(stride.offset(r)), cols) };
                for ((dst, &x), column) in
                    out.iter_mut().zip(row).zip(transposed.chunks_exact(rows))
                {
                    let y = column[r];
                    dst.write(if left_t {
                        op.apply(y, x)
                    } else {
                        op.apply(x, y)
                    });
                }
                continue;
            }
            // SAFETY: disjoint non-overlapping host f32 rows verified above; never
            // forms a slice over inter-row padding gaps.
            let lhs =
                unsafe { std::slice::from_raw_parts(lhs_base.0.add(lhs_stride.offset(r)), cols) };
            let rhs =
                unsafe { std::slice::from_raw_parts(rhs_base.0.add(rhs_stride.offset(r)), cols) };
            match op {
                BinOp::Sum => {
                    for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                        o.write(a + b);
                    }
                }
                BinOp::Sub => {
                    for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                        o.write(a - b);
                    }
                }
                BinOp::Mul => {
                    for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                        o.write(a * b);
                    }
                }
                BinOp::Div => {
                    for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                        o.write(a / b);
                    }
                }
                _ => unreachable!("binary_row_strided_f32 only runs on Sum/Sub/Mul/Div"),
            }
        }
    };
    #[cfg(not(miri))]
    if rows > 1
        && n >= 65_536
        && !crate::task_runtime::in_task()
        && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
    {
        let grain = (16_384 / cols.max(1)).max(1);
        crate::task_runtime::chunk_runs_mut(out_uninit, cols, grain, run_chunk);
        return true;
    }
    run_chunk(0, out_uninit);
    true
}

/// Byte-identical to the general path: each element uses the same
/// `to_acc`/`from_acc` rounding and the same [`BinOp::apply`] combiner. Covers
/// every numeric dtype (f16/bf16 previously fell to the slow path since the old
/// fast path was f32-only).
fn binary_contiguous(op: BinOp, inputs: &[TensorView], output: &mut TensorMut) -> bool {
    let Some((elem_size, elem_align)) = float_dtype_layout(output.dtype) else {
        return false;
    };
    if inputs.len() != 2
        || inputs[0].dtype != output.dtype
        || inputs[1].dtype != output.dtype
        || inputs[0].shape != output.shape
        || inputs[1].shape != output.shape
        || !output.device.is_host_accessible()
        || !inputs[0].device.is_host_accessible()
        || !inputs[1].device.is_host_accessible()
        || output.validate().is_err()
        || inputs[0].validate().is_err()
        || inputs[1].validate().is_err()
    {
        return false;
    }
    let same_dense =
        crate::strided::strides_match_nonunit(output.shape, inputs[0].strides, output.strides)
            && crate::strided::strides_match_nonunit(
                output.shape,
                inputs[1].strides,
                output.strides,
            )
            && nxrt_ir::is_dense(output.shape, output.strides)
            && !has_negative_stride(output.shape, output.strides);
    if !same_dense {
        return binary_row_strided_f32(op, inputs, output);
    }

    let n = output.numel();
    if n == 0 {
        return true;
    }
    let output_ptr = output.data_ptr_mut::<u8>();
    if !ptr_valid_for_nonempty(output_ptr.cast_const(), elem_align) {
        return false;
    }
    let Some(output_range) = checked_host_byte_range(output_ptr.cast_const(), n, elem_size) else {
        return false;
    };
    // Exact-start overlap (`input_start == output_start`) is safe for
    // elementwise loops because element `i` is read before `out[i]` is written;
    // reject only partial overlaps.
    let mut exact_alias = false;
    for input in inputs {
        let input_ptr = input.data_ptr::<u8>();
        if !ptr_valid_for_nonempty(input_ptr, elem_align) {
            return false;
        }
        let Some(input_range) = checked_host_byte_range(input_ptr, n, elem_size) else {
            return false;
        };
        if output_range.start < input_range.end && input_range.start < output_range.end {
            if input_range.start == output_range.start {
                exact_alias = true;
            } else {
                return false;
            }
        }
    }

    match output.dtype {
        DataType::Float32 => binary_contiguous_typed::<f32>(op, inputs, output, n, exact_alias),
        DataType::Float64 => binary_contiguous_typed::<f64>(op, inputs, output, n, exact_alias),
        DataType::Float16 => {
            binary_contiguous_typed::<half::f16>(op, inputs, output, n, exact_alias)
        }
        DataType::BFloat16 => {
            binary_contiguous_typed::<half::bf16>(op, inputs, output, n, exact_alias)
        }
        _ => return false,
    }
    true
}

fn binary_contiguous_typed<T: NumericElem>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    n: usize,
    exact_alias: bool,
) {
    // Parallelize large contiguous elementwise ops (e.g. prefill residual Add /
    // SwiGLU Mul over `[512, 2048]` = 1M f32s) across `task_runtime` workers so
    // DRAM-bound binary ops saturate multi-channel memory bandwidth instead of
    // stalling on one core. Each `[start..end)` sub-range reads `lhs[i], rhs[i]`
    // and writes `out[i]` strictly disjointly (safe even under exact-start alias).
    {
        const PARALLEL_THRESHOLD: usize = 65_536;
        const MIN_GRAIN: usize = 16_384;
        if n >= PARALLEL_THRESHOLD
            && std::mem::size_of::<T>() == std::mem::size_of::<f32>()
            && output.dtype == DataType::Float32
            && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
            && crate::task_runtime::can_parallelize()
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            let lhs_base = crate::strided::SyncConstPtr(inputs[0].data_ptr::<f32>());
            let rhs_base = crate::strided::SyncConstPtr(inputs[1].data_ptr::<f32>());
            let out_base = crate::strided::SyncMutPtr(output.data_ptr_mut::<f32>());
            crate::task_runtime::for_each_range(n, MIN_GRAIN, |start, end| {
                let len = end - start;
                // SAFETY: caller verified forward dense aligned Host Float32
                // buffers of `n` elements and any aliasing is exact-start
                // (`ptr == out_ptr`), so disjoint `[start..end)` ranges never race.
                let lhs_p = unsafe { lhs_base.as_ptr().add(start) };
                let rhs_p = unsafe { rhs_base.as_ptr().add(start) };
                let out_p = unsafe { out_base.as_ptr().add(start) };
                if exact_alias {
                    match op {
                        BinOp::Sum => {
                            for i in 0..len {
                                unsafe { out_p.add(i).write(*lhs_p.add(i) + *rhs_p.add(i)) };
                            }
                        }
                        BinOp::Sub => {
                            for i in 0..len {
                                unsafe { out_p.add(i).write(*lhs_p.add(i) - *rhs_p.add(i)) };
                            }
                        }
                        BinOp::Mul => {
                            for i in 0..len {
                                unsafe { out_p.add(i).write(*lhs_p.add(i) * *rhs_p.add(i)) };
                            }
                        }
                        BinOp::Div => {
                            for i in 0..len {
                                unsafe { out_p.add(i).write(*lhs_p.add(i) / *rhs_p.add(i)) };
                            }
                        }
                        _ => unreachable!("binary_contiguous only runs on Sum/Sub/Mul/Div"),
                    }
                } else {
                    let lhs = unsafe { std::slice::from_raw_parts(lhs_p, len) };
                    let rhs = unsafe { std::slice::from_raw_parts(rhs_p, len) };
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(out_p.cast::<MaybeUninit<f32>>(), len)
                    };
                    match op {
                        BinOp::Sum => {
                            for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                                o.write(a + b);
                            }
                        }
                        BinOp::Sub => {
                            for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                                o.write(a - b);
                            }
                        }
                        BinOp::Mul => {
                            for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                                o.write(a * b);
                            }
                        }
                        BinOp::Div => {
                            for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                                o.write(a / b);
                            }
                        }
                        _ => unreachable!("binary_contiguous only runs on Sum/Sub/Mul/Div"),
                    }
                }
            });
            return;
        }
    }

    if exact_alias {
        let lhs_ptr = inputs[0].data_ptr::<T>();
        let rhs_ptr = inputs[1].data_ptr::<T>();
        let out_ptr = output.data_ptr_mut::<T>();
        // SAFETY: caller proved forward dense aligned shapes spanning `n` `T`s and
        // any overlap is exact-start (`ptr == out_ptr`), so reading element `i`
        // before writing `out_ptr.add(i)` is race- and alias-free without
        // forming overlapping Rust references.
        dispatch_binop!(op, fold => {
            for i in 0..n {
                unsafe {
                    let a = (*lhs_ptr.add(i)).to_acc();
                    let b = (*rhs_ptr.add(i)).to_acc();
                    out_ptr.add(i).write(T::from_acc(fold(a, b)));
                }
            }
        });
        return;
    }
    // SAFETY: the caller proved forward dense aligned shapes (each pointer spans
    // `n` `T`s), matching dtypes, and no output/input aliasing. Writing through
    // `&mut [MaybeUninit<T>]` stays sound on uninitialized `HostAllocator` outputs.
    let lhs = unsafe { std::slice::from_raw_parts(inputs[0].data_ptr::<T>(), n) };
    let rhs = unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<T>(), n) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    if try_half_binary_uninit::<T>(op, lhs, rhs, out) {
        return;
    }
    // Same reason as `binary_broadcast_typed`: resolve the combiner once so the
    // element loop is a single arithmetic op and can vectorise.
    dispatch_binop!(op, fold => {
        for ((out, &lhs), &rhs) in out.iter_mut().zip(lhs).zip(rhs) {
            out.write(T::from_acc(fold(lhs.to_acc(), rhs.to_acc())));
        }
    });
}

/// Elements converted per staged pass when a 16-bit float binary op runs
/// through the `f32` compute domain. The two `f32` staging buffers of this
/// length are 8 KiB total, so a pass stays resident in L1 next to the 16-bit
/// chunks. Matches `HALF_STAGE_CHUNK` in `dense_elementwise`, which stages the
/// unary paths the same way.
///
/// Only the x86 and aarch64 staging paths consume this; on other targets
/// `try_half_binary` declines unconditionally and the constant would be dead code.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
const HALF_STAGE_CHUNK: usize = 1024;

/// The two 16-bit float storages whose `NumericElem::Acc` is `f32`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum HalfKind {
    F16,
    Bf16,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
impl HalfKind {
    fn available(self) -> bool {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match self {
                HalfKind::F16 => crate::dtype::f16c::available(),
                HalfKind::Bf16 => crate::dtype::bf16x::available(),
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            match self {
                // `neon_f16_*` uses inline `asm!("fcvtl"/"fcvtn")`, which Miri
                // cannot execute; base NEON BF16 uses pure intrinsics and runs
                // everywhere including Miri.
                HalfKind::F16 => cfg!(not(miri)),
                HalfKind::Bf16 => true,
            }
        }
    }

    /// Bulk equivalent of `NumericElem::to_acc` (`<half>::to_f32`).
    ///
    /// # Safety
    /// [`HalfKind::available`] must hold for `self`; `src.len() == dst.len()`.
    #[inline]
    unsafe fn widen(self, src: &[u16], dst: &mut [f32]) {
        debug_assert_eq!(src.len(), dst.len());
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            match self {
                HalfKind::F16 => crate::dtype::f16c::widen(src, dst),
                // `widen_quieting`, not `widen`: `to_acc` is `bf16::to_f32`,
                // which quiets a signalling NaN, and the fallback this replaces
                // would too.
                HalfKind::Bf16 => crate::dtype::bf16x::widen_quieting(src, dst),
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            match self {
                HalfKind::F16 => {
                    #[cfg(not(miri))]
                    {
                        crate::dtype::widen_f16_slice_into(src, dst);
                    }
                    #[cfg(miri)]
                    {
                        let _ = (src, dst);
                        unreachable!("HalfKind::F16::available() is false under Miri");
                    }
                }
                HalfKind::Bf16 => crate::dtype::widen_bf16_slice_quieting_into(src, dst),
            }
        }
    }

    /// Bulk equivalent of `NumericElem::from_acc` (`<half>::from_f32`), writing
    /// through a raw `*mut u16` so uninitialized `HostAllocator` buffers stay sound.
    ///
    /// # Safety
    /// [`HalfKind::available`] must hold for `self`; `dst` must point to at
    /// least `src.len()` aligned, writable `u16` slots disjoint from `src`.
    #[inline]
    unsafe fn narrow_ptr(self, src: &[f32], dst: *mut u16) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            match self {
                HalfKind::F16 => crate::dtype::f16c::narrow_ptr(src, dst),
                HalfKind::Bf16 => crate::dtype::bf16x::narrow_ptr(src, dst),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            match self {
                HalfKind::F16 => {
                    #[cfg(not(miri))]
                    {
                        crate::dtype::narrow_f16_slice_into_ptr(src, dst);
                    }
                    #[cfg(miri)]
                    {
                        let _ = (src, dst);
                        unreachable!("HalfKind::F16::available() is false under Miri");
                    }
                }
                HalfKind::Bf16 => crate::dtype::narrow_bf16_slice_into_ptr(src, dst),
            }
        }
    }
}

/// How one operand of a staged 16-bit binary op maps onto the output.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
enum HalfSide<'a> {
    /// One element per output element, in output order; widened per chunk.
    Full(&'a [u16]),
    /// A single value, widened once and splatted.
    Splat(f32),
    /// A block repeated over the output, widened once up front so the repeat
    /// costs an `f32` copy per pass instead of a re-conversion.
    Block(Vec<f32>),
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
impl HalfSide<'_> {
    /// # Safety
    /// [`HalfKind::available`] must hold for `kind`.
    unsafe fn new(kind: HalfKind, src: &[u16], n: usize) -> HalfSide<'_> {
        if src.len() == n {
            HalfSide::Full(src)
        } else if src.len() == 1 {
            let mut v = [0.0f32];
            unsafe { kind.widen(src, &mut v) };
            HalfSide::Splat(v[0])
        } else {
            let mut block = vec![0.0f32; src.len()];
            unsafe { kind.widen(src, &mut block) };
            HalfSide::Block(block)
        }
    }

    /// Materialize `dst.len()` `f32` operand values starting at output element
    /// `offset`. Mirrors the `i % len` indexing of [`broadcast_loops`].
    ///
    /// # Safety
    /// [`HalfKind::available`] must hold for `kind`.
    #[inline]
    unsafe fn stage(&self, kind: HalfKind, offset: usize, dst: &mut [f32]) {
        match self {
            HalfSide::Full(src) => unsafe { kind.widen(&src[offset..offset + dst.len()], dst) },
            HalfSide::Splat(v) => dst.fill(*v),
            HalfSide::Block(block) => {
                let mut pos = offset % block.len();
                let mut written = 0;
                while written < dst.len() {
                    let take = (block.len() - pos).min(dst.len() - written);
                    dst[written..written + take].copy_from_slice(&block[pos..pos + take]);
                    written += take;
                    pos = 0;
                }
            }
        }
    }
}

/// Run a 16-bit float binary op by widening both operands to `f32` in bulk,
/// folding in the `f32` domain, and narrowing back.
///
/// This is not an approximation: `NumericElem::Acc` for `f16`/`bf16` is already
/// `f32`, so the scalar path this replaces computes exactly the same
/// `from_acc(fold(to_acc(a), to_acc(b)))`. The only change is that the two
/// conversions become vector instructions instead of the `half` crate's
/// software conversion, which is what made every 16-bit binary op ~12x slower
/// than ORT even after the dense walk was in place.
///
/// # Safety
/// [`HalfKind::available`] must hold for `kind`, and each of `lhs`/`rhs` must
/// have length `out.len()`, `1`, or a length that divides the output the same
/// way [`broadcast_loops`] assumes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
unsafe fn binary_half<T: NumericElem<Acc = f32>>(
    op: BinOp,
    kind: HalfKind,
    lhs: &[u16],
    rhs: &[u16],
    out: &mut [MaybeUninit<u16>],
) {
    let n = out.len();
    let (lhs, rhs) = unsafe { (HalfSide::new(kind, lhs, n), HalfSide::new(kind, rhs, n)) };
    // Two buffers, not three: the fold writes back over the left staging
    // buffer, so a pass touches 8 KiB instead of 12 KiB.
    let mut lbuf = [0.0f32; HALF_STAGE_CHUNK];
    let mut rbuf = [0.0f32; HALF_STAGE_CHUNK];
    dispatch_binop!(op, fold => {
        let mut offset = 0;
        while offset < n {
            let len = HALF_STAGE_CHUNK.min(n - offset);
            let lbuf = &mut lbuf[..len];
            match (&lhs, &rhs) {
                // `x op scalar` and `scalar op x`: the operand is a register
                // constant, so the pass is one widen, one arithmetic op and one
                // narrow with no second staging buffer touched at all. This is
                // the shape an inlined ONNX activation function emits.
                (HalfSide::Full(src), HalfSide::Splat(v)) => {
                    unsafe { kind.widen(&src[offset..offset + len], lbuf) };
                    let v = *v;
                    for a in lbuf.iter_mut() {
                        *a = fold(*a, v);
                    }
                }
                (HalfSide::Splat(v), HalfSide::Full(src)) => {
                    unsafe { kind.widen(&src[offset..offset + len], lbuf) };
                    let v = *v;
                    for b in lbuf.iter_mut() {
                        *b = fold(v, *b);
                    }
                }
                _ => {
                    let rbuf = &mut rbuf[..len];
                    unsafe {
                        lhs.stage(kind, offset, lbuf);
                        rhs.stage(kind, offset, rbuf);
                    }
                    for (a, &b) in lbuf.iter_mut().zip(rbuf.iter()) {
                        *a = fold(*a, b);
                    }
                }
            }
            unsafe {
                kind.narrow_ptr(lbuf, out[offset..offset + len].as_mut_ptr().cast::<u16>());
            }
            offset += len;
        }
    });
}

/// If `T` is a 16-bit float and the host has the bulk converters, run the op
/// through [`binary_half`] and report that it was handled.
///
/// Declines (returning `false`, leaving `out` untouched) for every other dtype
/// and on hosts without hardware bulk converters, so the scalar loops below
/// stay the portable fallback.
#[inline]
fn try_half_binary_uninit<T: NumericElem>(
    op: BinOp,
    lhs: &[T],
    rhs: &[T],
    out: &mut [MaybeUninit<T>],
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    {
        try_half_binary_simd::<T>(op, lhs, rhs, out)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (op, lhs, rhs, out);
        false
    }
}

#[cfg(all(
    test,
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline]
fn try_half_binary<T: NumericElem>(op: BinOp, lhs: &[T], rhs: &[T], out: &mut [T]) -> bool {
    // SAFETY: `MaybeUninit<T>` is `repr(transparent)` over `T`, and
    // `try_half_binary_uninit` writes only initialized `T` values when returning `true`.
    let out_uninit = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<T>>(), out.len())
    };
    try_half_binary_uninit::<T>(op, lhs, rhs, out_uninit)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn try_half_binary_simd<T: NumericElem>(
    op: BinOp,
    lhs: &[T],
    rhs: &[T],
    out: &mut [MaybeUninit<T>],
) -> bool {
    let kind = match T::DTYPE {
        DataType::Float16 => HalfKind::F16,
        DataType::BFloat16 => HalfKind::Bf16,
        _ => return false,
    };
    if !kind.available() {
        return false;
    }
    // A zero-length operand against a non-empty output would make the
    // repeat modulo in `HalfSide::stage` divide by zero. `dense_operand`
    // cannot produce that (a zero extent in an operand is a zero extent in
    // the output), but decline rather than rely on it.
    if (lhs.is_empty() || rhs.is_empty()) && !out.is_empty() {
        return false;
    }
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<u16>());
    debug_assert_eq!(std::mem::align_of::<T>(), std::mem::align_of::<u16>());
    // SAFETY: `T::DTYPE` pinned `T` to `half::f16`/`half::bf16`, each a
    // `#[repr(transparent)]` newtype over `u16`, so the reinterpretation is
    // layout-preserving and length-preserving. The three slices came from
    // the caller and keep their provenance and exclusivity here.
    let (lhs, rhs, out) = unsafe {
        (
            std::slice::from_raw_parts(lhs.as_ptr().cast::<u16>(), lhs.len()),
            std::slice::from_raw_parts(rhs.as_ptr().cast::<u16>(), rhs.len()),
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u16>>(), out.len()),
        )
    };
    // SAFETY: `available()` was just checked, and the operand lengths are
    // whatever the caller already proved valid for the scalar loops.
    unsafe {
        match kind {
            HalfKind::F16 => binary_half::<half::f16>(op, kind, lhs, rhs, out),
            HalfKind::Bf16 => binary_half::<half::bf16>(op, kind, lhs, rhs, out),
        }
    }
    true
}

/// Run a 16-bit float row-broadcast binary op (`[rows, inner] op [rows, 1]` or
/// `[rows, 1] op [rows, inner]`) in the `f32` compute domain using one
/// L1-resident staging buffer and zero heap allocation.
///
/// # Safety
/// [`HalfKind::available`] must hold for `kind`, and `full_u16.len() == out_u16.len() == row_u16.len() * inner`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
unsafe fn row_broadcast_half<T: NumericElem<Acc = f32>>(
    op: BinOp,
    kind: HalfKind,
    row_u16: &[u16],
    full_u16: &[u16],
    out_u16: &mut [MaybeUninit<u16>],
    inner: usize,
    lhs_is_row: bool,
) {
    let mut buf = [0.0f32; HALF_STAGE_CHUNK];
    let mut scalar = [0.0f32; 1];
    dispatch_binop!(op, fold => {
        for (r, (out_row, full_row)) in out_u16
            .chunks_exact_mut(inner)
            .zip(full_u16.chunks_exact(inner))
            .enumerate()
        {
            // SAFETY: caller guarantees `kind.available()`; lengths match (1 == 1).
            unsafe { kind.widen(&row_u16[r..r + 1], &mut scalar) };
            let s = scalar[0];
            for (out_chunk, full_chunk) in out_row
                .chunks_mut(HALF_STAGE_CHUNK)
                .zip(full_row.chunks(HALF_STAGE_CHUNK))
            {
                let len = full_chunk.len();
                let stage = &mut buf[..len];
                // SAFETY: caller guarantees `kind.available()`; lengths match (`len`).
                unsafe { kind.widen(full_chunk, stage) };
                if lhs_is_row {
                    for v in stage.iter_mut() {
                        *v = fold(s, *v);
                    }
                } else {
                    for v in stage.iter_mut() {
                        *v = fold(*v, s);
                    }
                }
                // SAFETY: caller guarantees `kind.available()`; lengths match (`len`).
                unsafe { kind.narrow_ptr(stage, out_chunk.as_mut_ptr().cast::<u16>()) };
            }
        }
    });
}

/// Staged 16-bit row-broadcast binary op (`[rows, inner] op [rows, 1]` or
/// `[rows, 1] op [rows, inner]`) using one L1-resident `f32` staging buffer
/// and zero heap allocation.
#[inline]
fn try_half_row_broadcast_uninit<T: NumericElem>(
    op: BinOp,
    lhs: &[T],
    rhs: &[T],
    out: &mut [MaybeUninit<T>],
    rows: usize,
    inner: usize,
    lhs_is_row: bool,
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let kind = match T::DTYPE {
            DataType::Float16 => HalfKind::F16,
            DataType::BFloat16 => HalfKind::Bf16,
            _ => return false,
        };
        if !kind.available() {
            return false;
        }
        let Some(expected_n) = rows.checked_mul(inner) else {
            return false;
        };
        let (row_slice, full_slice) = if lhs_is_row { (lhs, rhs) } else { (rhs, lhs) };
        if row_slice.len() != rows || full_slice.len() != expected_n || out.len() != expected_n {
            return false;
        }
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<u16>());
        debug_assert_eq!(std::mem::align_of::<T>(), std::mem::align_of::<u16>());
        // SAFETY: `T::DTYPE` pinned `T` to `half::f16`/`half::bf16` (`#[repr(transparent)]` over `u16`).
        let (row_u16, full_u16, out_u16) = unsafe {
            (
                std::slice::from_raw_parts(row_slice.as_ptr().cast::<u16>(), row_slice.len()),
                std::slice::from_raw_parts(full_slice.as_ptr().cast::<u16>(), full_slice.len()),
                std::slice::from_raw_parts_mut(
                    out.as_mut_ptr().cast::<MaybeUninit<u16>>(),
                    out.len(),
                ),
            )
        };
        // SAFETY: `kind.available()` and exact lengths were verified above.
        unsafe {
            match kind {
                HalfKind::F16 => {
                    row_broadcast_half::<half::f16>(
                        op, kind, row_u16, full_u16, out_u16, inner, lhs_is_row,
                    );
                }
                HalfKind::Bf16 => {
                    row_broadcast_half::<half::bf16>(
                        op, kind, row_u16, full_u16, out_u16, inner, lhs_is_row,
                    );
                }
            }
        }
        true
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (op, lhs, rhs, out, rows, inner, lhs_is_row);
        false
    }
}

#[cfg(all(
    test,
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline]
fn try_half_row_broadcast<T: NumericElem>(
    op: BinOp,
    lhs: &[T],
    rhs: &[T],
    out: &mut [T],
    rows: usize,
    inner: usize,
    lhs_is_row: bool,
) -> bool {
    // SAFETY: `MaybeUninit<T>` is `repr(transparent)` over `T`, and
    // `try_half_row_broadcast_uninit` writes only initialized `T` values when returning `true`.
    let out_uninit = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<T>>(), out.len())
    };
    try_half_row_broadcast_uninit::<T>(op, lhs, rhs, out_uninit, rows, inner, lhs_is_row)
}

/// How a dense operand maps onto the output in [`binary_broadcast_contiguous`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseOperand {
    /// One element per output element, in the same order.
    Full,
    /// A contiguous block of `n` elements repeated over the output, i.e. the
    /// operand's shape is a right-aligned suffix of the output shape. Covers a
    /// scalar (`n == 1`) and the row-bias case `[B, S, C] op [C]`.
    Repeat(usize),
    /// Each element repeats across a contiguous inner block of `inner` output
    /// elements, i.e. `[..., R, 1, ..., 1]` against `[..., R, C1, ..., Ck]`
    /// with `rows * inner == output.numel()`. Covers per-stream and per-head
    /// scalar gates such as `[1, 1, 4, 2048] * [1, 1, 4, 1]`.
    RowBroadcast { rows: usize, inner: usize },
    /// One interior broadcast axis of size 1 (`[B..., 1, K...]` against
    /// `[B..., repeat, K...]`) with `batch * repeat * block == output.numel()`.
    /// Covers multi-token hyper-connection mixing such as `[1, S, 1, 4, 2048]`
    /// against `[1, S, 4, 4, 2048]`.
    BatchRepeat {
        batch: usize,
        repeat: usize,
        block: usize,
    },
}

fn shape_broadcasts_to(src_shape: &[usize], out_shape: &[usize]) -> bool {
    if src_shape.len() > out_shape.len() {
        return false;
    }
    let pad = out_shape.len() - src_shape.len();
    src_shape
        .iter()
        .enumerate()
        .all(|(i, &dim)| dim == out_shape[pad + i] || dim == 1)
}

/// Classify `view` against a **row-major contiguous** output shape, or `None`
/// when the broadcast is not a simple suffix repeat, trailing-unit row
/// broadcast, or single interior-axis repeat.
fn dense_operand(view: &TensorView, out_shape: &[usize]) -> Option<DenseOperand> {
    if !view.is_contiguous() {
        return None;
    }
    if view.shape == out_shape {
        return Some(DenseOperand::Full);
    }
    // Leading unit axes carry no elements, so strip them before matching.
    let first = view
        .shape
        .iter()
        .position(|&d| d != 1)
        .unwrap_or(view.shape.len());
    let tail = &view.shape[first..];
    if tail.len() <= out_shape.len() && tail == &out_shape[out_shape.len() - tail.len()..] {
        return Some(DenseOperand::Repeat(nxrt_ir::checked_numel(tail)?));
    }
    if view.shape.len() > out_shape.len() {
        return None;
    }
    let pad = out_shape.len() - view.shape.len();
    // Trailing unit axes with an exact outer prefix: right-align `view.shape`
    // against `out_shape`, locate the last non-unit axis, and check that every
    // axis up to and including it matches `out_shape`.
    if let Some(last_non_one) = view.shape.iter().rposition(|&d| d != 1) {
        let split = pad + last_non_one + 1;
        if split < out_shape.len()
            && (0..split).all(|axis| {
                let view_dim = if axis < pad {
                    1
                } else {
                    view.shape[axis - pad]
                };
                view_dim == out_shape[axis]
            })
        {
            let rows = nxrt_ir::checked_numel(&out_shape[..split])?;
            let inner = nxrt_ir::checked_numel(&out_shape[split..])?;
            return Some(DenseOperand::RowBroadcast { rows, inner });
        }
    }
    // Single contiguous run of interior broadcast axes (`[B..., 1.., K...]`
    // against `[B..., R.., K...]`).
    let mut bcast_start = None;
    let mut bcast_end = 0usize;
    for (axis, &out_dim) in out_shape.iter().enumerate() {
        let view_dim = if axis < pad {
            1
        } else {
            view.shape[axis - pad]
        };
        if view_dim == out_dim {
            continue;
        }
        if view_dim != 1 {
            return None;
        }
        match bcast_start {
            None => {
                bcast_start = Some(axis);
                bcast_end = axis + 1;
            }
            Some(_) if axis == bcast_end => {
                bcast_end = axis + 1;
            }
            Some(_) => return None,
        }
    }
    let start = bcast_start?;
    let batch = nxrt_ir::checked_numel(&out_shape[..start])?;
    let repeat = nxrt_ir::checked_numel(&out_shape[start..bcast_end])?;
    let block = nxrt_ir::checked_numel(&out_shape[bcast_end..])?;
    if batch > 1 && repeat > 1 && block > 0 {
        return Some(DenseOperand::BatchRepeat {
            batch,
            repeat,
            block,
        });
    }
    None
}

/// Binary Add/Sub/Mul/Div into a contiguous destination. For Float32 views
/// with contiguous inner rows, compute the broadcast offsets once per row
/// even if the outer axes are sliced or transposed.
/// Dense specializations include suffix repeats and trailing-unit broadcasts,
/// covering scalar ops (`x * 0.5`), row-bias ops (`[..., C] op [C]`), and
/// per-stream/per-head gates (`[..., R, C] op [..., R, 1]`).
///
/// [`binary_contiguous`] only fires when all three shapes are identical, so
/// `x * 0.5` fell all the way to [`broadcast_apply`], which per element does a
/// dot product over the rank, a `next_index` carry chain and a closure call,
/// and additionally allocates a whole-tensor accumulator that it walks three
/// times. That measured ~7.7 ns/element, about **60x slower than ORT**.
///
/// Byte-identical to the general path: same `to_acc`/`from_acc` rounding and the
/// same [`BinOp::apply`] combiner, just with the index arithmetic hoisted.
fn binary_broadcast_contiguous(op: BinOp, inputs: &[TensorView], output: &mut TensorMut) -> bool {
    let Some((elem_size, elem_align)) = float_dtype_layout(output.dtype) else {
        return false;
    };
    if inputs.len() != 2
        || inputs[0].dtype != output.dtype
        || inputs[1].dtype != output.dtype
        || !output.device.is_host_accessible()
        || !inputs[0].device.is_host_accessible()
        || !inputs[1].device.is_host_accessible()
        || output.validate().is_err()
        || inputs[0].validate().is_err()
        || inputs[1].validate().is_err()
        || !output.is_contiguous()
    {
        return false;
    }
    let out_shape = output.shape;
    let Some(n) = output.checked_numel() else {
        return false;
    };
    if n == 0 {
        return shape_broadcasts_to(inputs[0].shape, out_shape)
            && shape_broadcasts_to(inputs[1].shape, out_shape);
    }
    let (Some(lhs_kind), Some(rhs_kind)) = (
        dense_operand(&inputs[0], out_shape),
        dense_operand(&inputs[1], out_shape),
    ) else {
        if output.dtype != DataType::Float32
            || !matches!(op, BinOp::Sum | BinOp::Sub | BinOp::Mul | BinOp::Div)
        {
            return false;
        }
        let (Some(lhs), Some(rhs)) = (
            RowAccess::broadcast(&inputs[0], out_shape),
            RowAccess::broadcast(&inputs[1], out_shape),
        ) else {
            return false;
        };
        return run_binary_rows(
            op,
            inputs,
            output,
            out_shape[out_shape.len() - 1],
            [lhs, rhs],
            [false, false],
        );
    };
    // Nothing to gain over `binary_contiguous`, which already handles this and
    // also accepts dense-but-permuted layouts.
    if lhs_kind == DenseOperand::Full && rhs_kind == DenseOperand::Full {
        return false;
    }

    let output_ptr = output.data_ptr_mut::<u8>();
    if !ptr_valid_for_nonempty(output_ptr.cast_const(), elem_align) {
        return false;
    }
    let Some(output_range) = checked_host_byte_range(output_ptr.cast_const(), n, elem_size) else {
        return false;
    };
    for input in inputs {
        let input_len = input.numel();
        if input_len == 0 {
            continue;
        }
        let input_ptr = input.data_ptr::<u8>();
        if !ptr_valid_for_nonempty(input_ptr, elem_align) {
            return false;
        }
        let Some(input_range) = checked_host_byte_range(input_ptr, input_len, elem_size) else {
            return false;
        };
        if output_range.start < input_range.end && input_range.start < output_range.end {
            return false;
        }
    }

    match (lhs_kind, rhs_kind) {
        (DenseOperand::Full, DenseOperand::RowBroadcast { rows, inner })
        | (DenseOperand::RowBroadcast { rows, inner }, DenseOperand::Full) => {
            let lhs_is_row = matches!(lhs_kind, DenseOperand::RowBroadcast { .. });
            match output.dtype {
                DataType::Float32 => binary_row_broadcast_typed::<f32>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::Float64 => binary_row_broadcast_typed::<f64>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::Float16 => binary_row_broadcast_typed::<half::f16>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::BFloat16 => binary_row_broadcast_typed::<half::bf16>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                _ => return false,
            }
            return true;
        }
        (DenseOperand::Repeat(rep), DenseOperand::RowBroadcast { rows, inner })
        | (DenseOperand::RowBroadcast { rows, inner }, DenseOperand::Repeat(rep))
            if rep == inner && rows.checked_mul(inner) == Some(n) =>
        {
            let lhs_is_row = matches!(lhs_kind, DenseOperand::RowBroadcast { .. });
            match output.dtype {
                DataType::Float32 => binary_outer_broadcast_typed::<f32>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::Float64 => binary_outer_broadcast_typed::<f64>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::Float16 => binary_outer_broadcast_typed::<half::f16>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::BFloat16 => binary_outer_broadcast_typed::<half::bf16>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                _ => return false,
            }
            return true;
        }
        (
            DenseOperand::RowBroadcast { rows, inner },
            DenseOperand::BatchRepeat {
                batch,
                repeat,
                block,
            },
        )
        | (
            DenseOperand::BatchRepeat {
                batch,
                repeat,
                block,
            },
            DenseOperand::RowBroadcast { rows, inner },
        ) if inner != 0
            && block.is_multiple_of(inner)
            && batch
                .checked_mul(repeat)
                .and_then(|br| br.checked_mul(block / inner))
                == Some(rows)
            && rows.checked_mul(inner) == Some(n) =>
        {
            let lhs_is_row = matches!(lhs_kind, DenseOperand::RowBroadcast { .. });
            match output.dtype {
                DataType::Float32 => binary_batched_outer_broadcast_typed::<f32>(
                    op, inputs, output, batch, repeat, block, inner, lhs_is_row,
                ),
                DataType::Float64 => binary_batched_outer_broadcast_typed::<f64>(
                    op, inputs, output, batch, repeat, block, inner, lhs_is_row,
                ),
                DataType::Float16 => binary_batched_outer_broadcast_typed::<half::f16>(
                    op, inputs, output, batch, repeat, block, inner, lhs_is_row,
                ),
                DataType::BFloat16 => binary_batched_outer_broadcast_typed::<half::bf16>(
                    op, inputs, output, batch, repeat, block, inner, lhs_is_row,
                ),
                _ => return false,
            }
            return true;
        }
        (
            DenseOperand::Full,
            DenseOperand::BatchRepeat {
                batch,
                repeat,
                block,
            },
        )
        | (
            DenseOperand::BatchRepeat {
                batch,
                repeat,
                block,
            },
            DenseOperand::Full,
        ) => {
            let lhs_is_full = matches!(lhs_kind, DenseOperand::Full);
            match output.dtype {
                DataType::Float32 => binary_full_batch_repeat_typed::<f32>(
                    op,
                    inputs,
                    output,
                    batch,
                    repeat,
                    block,
                    lhs_is_full,
                ),
                DataType::Float64 => binary_full_batch_repeat_typed::<f64>(
                    op,
                    inputs,
                    output,
                    batch,
                    repeat,
                    block,
                    lhs_is_full,
                ),
                DataType::Float16 => binary_full_batch_repeat_typed::<half::f16>(
                    op,
                    inputs,
                    output,
                    batch,
                    repeat,
                    block,
                    lhs_is_full,
                ),
                DataType::BFloat16 => binary_full_batch_repeat_typed::<half::bf16>(
                    op,
                    inputs,
                    output,
                    batch,
                    repeat,
                    block,
                    lhs_is_full,
                ),
                _ => return false,
            }
            return true;
        }
        (DenseOperand::RowBroadcast { .. }, _)
        | (_, DenseOperand::RowBroadcast { .. })
        | (DenseOperand::BatchRepeat { .. }, _)
        | (_, DenseOperand::BatchRepeat { .. }) => {
            return false;
        }
        _ => {}
    }

    let lens = (kind_len(lhs_kind, n), kind_len(rhs_kind, n));
    match output.dtype {
        DataType::Float32 => binary_broadcast_typed::<f32>(op, inputs, output, n, lens),
        DataType::Float64 => binary_broadcast_typed::<f64>(op, inputs, output, n, lens),
        DataType::Float16 => binary_broadcast_typed::<half::f16>(op, inputs, output, n, lens),
        DataType::BFloat16 => binary_broadcast_typed::<half::bf16>(op, inputs, output, n, lens),
        _ => return false,
    }
    true
}

fn kind_len(kind: DenseOperand, n: usize) -> usize {
    match kind {
        DenseOperand::Full => n,
        DenseOperand::Repeat(m) => m,
        DenseOperand::RowBroadcast { rows, .. } => rows,
        DenseOperand::BatchRepeat { batch, block, .. } => batch * block,
    }
}

#[allow(clippy::too_many_arguments)]
fn binary_batched_outer_broadcast_typed<T: NumericElem + Send + Sync>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    batch: usize,
    repeat: usize,
    block: usize,
    inner: usize,
    lhs_is_row: bool,
) {
    let sub_rows = block / inner;
    let rows = batch * repeat * sub_rows;
    let n = rows * inner;
    if n == 0 {
        return;
    }
    let (row_view, rep_view) = if lhs_is_row {
        (&inputs[0], &inputs[1])
    } else {
        (&inputs[1], &inputs[0])
    };
    // SAFETY: caller proved contiguous aligned shapes matching `rows` and
    // `batch * block`, contiguous aligned output of `n` `T`s, matching dtypes,
    // and no aliasing. `&mut [MaybeUninit<T>]` stays sound on uninit outputs.
    let row_slice = unsafe { std::slice::from_raw_parts(row_view.data_ptr::<T>(), rows) };
    let rep_slice = unsafe { std::slice::from_raw_parts(rep_view.data_ptr::<T>(), batch * block) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    let batch_stride = repeat * block;
    let run_batch = |b: usize, out_b: &mut [MaybeUninit<T>]| {
        let rep_b = &rep_slice[b * block..(b + 1) * block];
        let row_b = &row_slice[b * repeat * sub_rows..(b + 1) * repeat * sub_rows];
        dispatch_binop!(op, fold => {
            for r in 0..repeat {
                for sr in 0..sub_rows {
                    let s = row_b[r * sub_rows + sr].to_acc();
                    let src = &rep_b[sr * inner..(sr + 1) * inner];
                    let dst = &mut out_b[(r * sub_rows + sr) * inner..(r * sub_rows + sr + 1) * inner];
                    if lhs_is_row {
                        for (o, &v) in dst.iter_mut().zip(src) {
                            o.write(T::from_acc(fold(s, v.to_acc())));
                        }
                    } else {
                        for (o, &v) in dst.iter_mut().zip(src) {
                            o.write(T::from_acc(fold(v.to_acc(), s)));
                        }
                    }
                }
            }
        });
    };
    dispatch_batch_chunks(out, batch, batch_stride, n, run_batch);
}

fn dispatch_batch_chunks<T: Send + Sync, F: Fn(usize, &mut [T]) + Sync>(
    out: &mut [T],
    batch: usize,
    batch_stride: usize,
    n: usize,
    run_batch: F,
) {
    #[cfg(not(miri))]
    if n >= 262_144
        && batch >= 4
        && batch_stride > 0
        && crate::task_runtime::caller_has_standard_fp_mode()
        && !crate::task_runtime::in_task()
    {
        if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
            use rayon::prelude::*;
            out.par_chunks_exact_mut(batch_stride)
                .enumerate()
                .for_each(|(b, out_b)| run_batch(b, out_b));
        } else {
            crate::task_runtime::chunk_runs_mut(out, batch_stride, 1, |first_batch, chunk| {
                for (offset, out_b) in chunk.chunks_exact_mut(batch_stride).enumerate() {
                    run_batch(first_batch + offset, out_b);
                }
            });
        }
        return;
    }
    #[cfg(miri)]
    let _ = (batch, n);
    for (b, out_b) in out.chunks_exact_mut(batch_stride).enumerate() {
        run_batch(b, out_b);
    }
}

fn binary_full_batch_repeat_typed<T: NumericElem + Send + Sync>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    batch: usize,
    repeat: usize,
    block: usize,
    lhs_is_full: bool,
) {
    let batch_stride = repeat * block;
    let n = batch * batch_stride;
    if n == 0 {
        return;
    }
    let (full_view, rep_view) = if lhs_is_full {
        (&inputs[0], &inputs[1])
    } else {
        (&inputs[1], &inputs[0])
    };
    // SAFETY: caller proved contiguous aligned shapes, matching dtypes, and no
    // aliasing. `&mut [MaybeUninit<T>]` stays sound on uninit outputs.
    let full_slice = unsafe { std::slice::from_raw_parts(full_view.data_ptr::<T>(), n) };
    let rep_slice = unsafe { std::slice::from_raw_parts(rep_view.data_ptr::<T>(), batch * block) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    let run_batch = |b: usize, out_b: &mut [MaybeUninit<T>]| {
        let rep_b = &rep_slice[b * block..(b + 1) * block];
        let full_b = &full_slice[b * batch_stride..(b + 1) * batch_stride];
        dispatch_binop!(op, fold => {
            for r in 0..repeat {
                let src = &full_b[r * block..(r + 1) * block];
                let dst = &mut out_b[r * block..(r + 1) * block];
                if lhs_is_full {
                    for ((o, &a), &v) in dst.iter_mut().zip(src).zip(rep_b) {
                        o.write(T::from_acc(fold(a.to_acc(), v.to_acc())));
                    }
                } else {
                    for ((o, &a), &v) in dst.iter_mut().zip(src).zip(rep_b) {
                        o.write(T::from_acc(fold(v.to_acc(), a.to_acc())));
                    }
                }
            }
        });
    };
    dispatch_batch_chunks(out, batch, batch_stride, n, run_batch);
}

fn binary_outer_broadcast_typed<T: NumericElem>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    n: usize,
    rows: usize,
    inner: usize,
    lhs_is_row: bool,
) {
    if n == 0 || inner == 0 {
        return;
    }
    let (lhs_len, rhs_len) = if lhs_is_row {
        (rows, inner)
    } else {
        (inner, rows)
    };
    // SAFETY: caller proved contiguous aligned shapes matching `lhs_len`/`rhs_len`,
    // contiguous aligned output of `n = rows * inner` `T`s, matching dtypes, and
    // no aliasing. `&mut [MaybeUninit<T>]` stays sound on uninit outputs.
    let lhs = unsafe { std::slice::from_raw_parts(inputs[0].data_ptr::<T>(), lhs_len) };
    let rhs = unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<T>(), rhs_len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    dispatch_binop!(op, fold => {
        if lhs_is_row {
            for (r, out_chunk) in out.chunks_exact_mut(inner).enumerate() {
                let a = lhs[r].to_acc();
                for (dst, &b) in out_chunk.iter_mut().zip(rhs) {
                    dst.write(T::from_acc(fold(a, b.to_acc())));
                }
            }
        } else {
            for (r, out_chunk) in out.chunks_exact_mut(inner).enumerate() {
                let b = rhs[r].to_acc();
                for (dst, &a) in out_chunk.iter_mut().zip(lhs) {
                    dst.write(T::from_acc(fold(a.to_acc(), b)));
                }
            }
        }
    });
}

fn binary_row_broadcast_typed<T: NumericElem>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    n: usize,
    rows: usize,
    inner: usize,
    lhs_is_row: bool,
) {
    if n == 0 || inner == 0 {
        return;
    }
    let (row_len, full_len) = (rows, n);
    let (lhs_len, rhs_len) = if lhs_is_row {
        (row_len, full_len)
    } else {
        (full_len, row_len)
    };
    // SAFETY: the caller proved both inputs are contiguous and aligned with shapes
    // matching `lhs_len`/`rhs_len`, the output is contiguous and aligned over `n`
    // `T`s, dtypes match, and no input aliases the output. `&mut [MaybeUninit<T>]`
    // stays sound on uninitialized `HostAllocator` outputs.
    let lhs = unsafe { std::slice::from_raw_parts(inputs[0].data_ptr::<T>(), lhs_len) };
    let rhs = unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<T>(), rhs_len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    if try_half_row_broadcast_uninit::<T>(op, lhs, rhs, out, rows, inner, lhs_is_row) {
        return;
    }
    dispatch_binop!(op, fold => {
        if lhs_is_row {
            for (r, (out_chunk, rhs_chunk)) in out
                .chunks_exact_mut(inner)
                .zip(rhs.chunks_exact(inner))
                .enumerate()
            {
                let a = lhs[r].to_acc();
                for (dst, &b) in out_chunk.iter_mut().zip(rhs_chunk) {
                    dst.write(T::from_acc(fold(a, b.to_acc())));
                }
            }
        } else {
            for (r, (out_chunk, lhs_chunk)) in out
                .chunks_exact_mut(inner)
                .zip(lhs.chunks_exact(inner))
                .enumerate()
            {
                let b = rhs[r].to_acc();
                for (dst, &a) in out_chunk.iter_mut().zip(lhs_chunk) {
                    dst.write(T::from_acc(fold(a.to_acc(), b)));
                }
            }
        }
    });
}

fn binary_broadcast_typed<T: NumericElem + Send + Sync>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    n: usize,
    (lhs_len, rhs_len): (usize, usize),
) {
    if n == 0 || lhs_len == 0 || rhs_len == 0 {
        return;
    }
    // SAFETY: the caller proved both inputs are contiguous and aligned with shapes
    // that are right-aligned suffixes of the output shape, so each pointer spans
    // exactly `lhs_len`/`rhs_len` `T`s; the output is contiguous and aligned over
    // `n` `T`s; dtypes match; and no input overlaps the output.
    let lhs = unsafe { std::slice::from_raw_parts(inputs[0].data_ptr::<T>(), lhs_len) };
    let rhs = unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<T>(), rhs_len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    if try_half_binary_uninit::<T>(op, lhs, rhs, out) {
        return;
    }

    // `BinOp::apply` matches on a runtime value. Left inside the element loop
    // that match is re-evaluated per element and blocks auto-vectorisation
    // entirely (measured: 1.1 ns/element for an f32 multiply, ~8x off ORT).
    // Resolving it once here lets each arm monomorphise to a straight-line
    // loop over a single arithmetic op.
    // Split only on complete suffix repetitions. Each worker reads the
    // broadcast operand from its beginning, even for a partial final task.
    let width = lhs_len.min(rhs_len);
    if T::DTYPE == DataType::Float32
        && n >= 65_536
        && lhs_len.max(rhs_len) == n
        && width <= n / 2
        && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
        && crate::task_runtime::can_parallelize()
        && crate::task_runtime::caller_has_standard_fp_mode()
    {
        crate::task_runtime::chunk_runs_mut(out, width, 16_384usize.div_ceil(width), |row, dst| {
            let start = row * width;
            let end = start + dst.len();
            let a = if lhs_len == n { &lhs[start..end] } else { lhs };
            let b = if rhs_len == n { &rhs[start..end] } else { rhs };
            dispatch_binop!(op, fold => broadcast_loops::<T, _>(fold, a, b, dst));
        });
        return;
    }
    dispatch_binop!(op, fold => broadcast_loops::<T, _>(fold, lhs, rhs, out));
}

/// The four broadcast shapes, generic over an already-resolved combiner.
#[inline(always)]
fn broadcast_loops<T: NumericElem, F: Fn(T::Acc, T::Acc) -> T::Acc>(
    fold: F,
    lhs: &[T],
    rhs: &[T],
    out: &mut [MaybeUninit<T>],
) {
    let n = out.len();
    match (lhs.len(), rhs.len()) {
        // `x op scalar` -- the dominant case; hoisting the operand out of the
        // loop is what lets this vectorise.
        (l, 1) if l == n => {
            let r = rhs[0].to_acc();
            for (out, &lhs) in out.iter_mut().zip(lhs) {
                out.write(T::from_acc(fold(lhs.to_acc(), r)));
            }
        }
        (1, r) if r == n => {
            let l = lhs[0].to_acc();
            for (out, &rhs) in out.iter_mut().zip(rhs) {
                out.write(T::from_acc(fold(l, rhs.to_acc())));
            }
        }
        // `[.., C] op [C]` -- walk whole rows so the repeated operand stays in
        // L1 and neither index needs a division.
        (l, r) if l == n && r != 0 => {
            for (row, out) in out.chunks_mut(r).enumerate() {
                let lhs = &lhs[row * r..row * r + out.len()];
                for ((out, &lhs), &rhs) in out.iter_mut().zip(lhs).zip(rhs) {
                    out.write(T::from_acc(fold(lhs.to_acc(), rhs.to_acc())));
                }
            }
        }
        (l, r) if r == n && l != 0 => {
            for (row, out) in out.chunks_mut(l).enumerate() {
                let rhs = &rhs[row * l..row * l + out.len()];
                for ((out, &lhs), &rhs) in out.iter_mut().zip(lhs).zip(rhs) {
                    out.write(T::from_acc(fold(lhs.to_acc(), rhs.to_acc())));
                }
            }
        }
        // Both operands repeat (e.g. `[4, 3] <- [3] op [3]`). Rare; still far
        // cheaper than the strided walk.
        (l, r) => {
            for (i, out) in out.iter_mut().enumerate() {
                out.write(T::from_acc(fold(lhs[i % l].to_acc(), rhs[i % r].to_acc())));
            }
        }
    }
}

/// `Add` shares this primitive: `BinOp::Sum` folds with `c_add`, which is
/// exactly what `add_typed` computes, with the same `to_acc`/`from_acc`
/// rounding. Exposed so `add.rs` does not grow a second copy of the walk.
pub(super) fn add_dense_fast_path(inputs: &[TensorView], output: &mut TensorMut) -> bool {
    binary_contiguous(BinOp::Sum, inputs, output)
        || binary_broadcast_contiguous(BinOp::Sum, inputs, output)
}

/// Base-storage behavior for ONNX Pow.  The exponent is allowed to have a
/// different numeric storage type, while the result always uses this base type.
trait PowBase: NumericElem {
    fn pow_exponent(self, exponent: f64) -> Self;
    fn pow_integer(self, exponent: i128) -> Self {
        self.pow_exponent(exponent as f64)
    }
}

// Implement explicitly so f16/bf16 retain their normal f32 compute-and-round path.
impl PowBase for f32 {
    fn pow_exponent(self, exponent: f64) -> Self {
        self.powf(exponent as f32)
    }
}
impl PowBase for f64 {
    fn pow_exponent(self, exponent: f64) -> Self {
        self.powf(exponent)
    }
}
impl PowBase for half::f16 {
    fn pow_exponent(self, exponent: f64) -> Self {
        half::f16::from_f32(self.to_f32().powf(exponent as f32))
    }
}
impl PowBase for half::bf16 {
    fn pow_exponent(self, exponent: f64) -> Self {
        half::bf16::from_f32(self.to_f32().powf(exponent as f32))
    }
}
// Integer powers with non-negative integer exponents are computed exactly and
// wrap at the storage width, like NumPy. Negative and fractional exponents
// keep the truncated floating-point result.
macro_rules! impl_pow_int {
    ($($t:ty),* $(,)?) => {$(
        impl PowBase for $t {
            fn pow_exponent(self, exponent: f64) -> Self { (self as f64).powf(exponent) as Self }
            fn pow_integer(self, exponent: i128) -> Self {
                let Ok(mut exponent) = u64::try_from(exponent) else {
                    return self.pow_exponent(exponent as f64);
                };
                let mut base = self;
                let mut result: $t = 1;
                while exponent != 0 {
                    if exponent & 1 == 1 {
                        result = result.wrapping_mul(base);
                    }
                    exponent >>= 1;
                    if exponent != 0 {
                        base = base.wrapping_mul(base);
                    }
                }
                result
            }
        }
    )*};
}
impl_pow_int!(i8, i16, i32, i64, u8, u16, u32, u64);

enum PowExponents {
    Float(Vec<f64>),
    Integer(Vec<i128>),
}

fn read_pow_exponents(input: &TensorView) -> Result<PowExponents> {
    macro_rules! float {
        ($t:ty, $widen:expr) => {
            PowExponents::Float(to_dense::<$t>(input)?.into_iter().map($widen).collect())
        };
    }
    macro_rules! integer {
        ($t:ty) => {
            PowExponents::Integer(to_dense::<$t>(input)?.into_iter().map(i128::from).collect())
        };
    }
    Ok(match input.dtype {
        DataType::Float32 => float!(f32, f64::from),
        DataType::Float64 => float!(f64, |v| v),
        DataType::Float16 => float!(half::f16, |v: half::f16| f64::from(v.to_f32())),
        DataType::BFloat16 => float!(half::bf16, |v: half::bf16| f64::from(v.to_f32())),
        DataType::Int8 => integer!(i8),
        DataType::Int16 => integer!(i16),
        DataType::Int32 => integer!(i32),
        DataType::Int64 => integer!(i64),
        DataType::Uint8 => integer!(u8),
        DataType::Uint16 => integer!(u16),
        DataType::Uint32 => integer!(u32),
        DataType::Uint64 => integer!(u64),
        dtype => {
            return Err(EpError::KernelFailed(format!(
                "Pow: unsupported exponent dtype {dtype:?}; use a float or integer exponent"
            )));
        }
    })
}

fn pow_typed<T: PowBase>(inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
    if outputs[0].dtype != T::DTYPE {
        return Err(EpError::KernelFailed(
            "Pow: output dtype must match base dtype".into(),
        ));
    }
    let base = to_dense::<T>(&inputs[0])?;
    let exponent = read_pow_exponents(&inputs[1])?;
    let out_shape = outputs[0].shape.to_vec();
    let mut values = vec![T::from_f32_scalar(0.0); numel(&out_shape)];
    broadcast_apply(&base, inputs[0].shape, &out_shape, |i, value| {
        values[i] = value
    })?;
    match exponent {
        PowExponents::Float(exponent) => {
            broadcast_apply(&exponent, inputs[1].shape, &out_shape, |i, value| {
                values[i] = values[i].pow_exponent(value)
            })?
        }
        PowExponents::Integer(exponent) => {
            broadcast_apply(&exponent, inputs[1].shape, &out_shape, |i, value| {
                values[i] = values[i].pow_integer(value)
            })?
        }
    }
    write_dense::<T>(&mut outputs[0], &values)
}

/// Dtype-generic binary/variadic fold: seed from the first operand, then fold
/// each remaining operand with the op's combiner, all in `T`'s compute domain.
fn binary_typed<T: NumericElem>(
    op: BinOp,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    let out_shape = outputs[0].shape.to_vec();
    let n = nxrt_ir::checked_numel(&out_shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{}: output shape {out_shape:?} overflows element count; reduce tensor dimensions",
            op.name()
        ))
    })?;
    let mut acc = vec![T::Acc::default(); n];

    // Seed the accumulator from the first operand (broadcast to the output).
    let first = to_dense::<T>(&inputs[0])?;
    broadcast_apply(&first, inputs[0].shape, &out_shape, |i, v| {
        acc[i] = v.to_acc()
    })?;

    // Fold each remaining operand with the op's combiner.
    for input in &inputs[1..] {
        require_same_dtype(op.name(), input, T::DTYPE)?;
        let rhs = to_dense::<T>(input)?;
        broadcast_apply(&rhs, input.shape, &out_shape, |i, v| {
            acc[i] = op.apply(acc[i], v.to_acc())
        })?;
    }

    let out: Vec<T> = acc
        .into_iter()
        .map(|v| {
            T::from_acc(if matches!(op, BinOp::Mean) {
                v.c_div_usize(inputs.len())
            } else {
                v
            })
        })
        .collect();
    write_dense::<T>(&mut outputs[0], &out)
}

/// The per-element operation for a unary elementwise kernel.
#[derive(Clone, Copy)]
enum UnOp {
    Sqrt,
    Erf,
    Tanh,
}

impl UnOp {
    fn name(self) -> &'static str {
        match self {
            UnOp::Sqrt => "Sqrt",
            UnOp::Erf => "Erf",
            UnOp::Tanh => "Tanh",
        }
    }
}

/// A stateless unary elementwise kernel.
pub struct UnaryKernel {
    op: UnOp,
    /// Structural FLOPs (one op per element) when the input shape was static at
    /// build time; `None` otherwise (issue #995 — never fabricated).
    flops: Option<u64>,
}

impl UnaryKernel {
    fn from_shapes(op: UnOp, shapes: &[Vec<usize>]) -> Self {
        Self {
            op,
            flops: super::flops::elementwise_flops(shapes),
        }
    }
}

macro_rules! unary_factory {
    ($factory:ident, $variant:expr) => {
        /// Factory (no attributes).
        pub struct $factory;
        impl KernelFactory for $factory {
            fn create(&self, _node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                Ok(Box::new(UnaryKernel::from_shapes($variant, shapes)))
            }
        }
    };
}

pub struct SqrtFactory;

impl KernelFactory for SqrtFactory {
    fn lowered_host_work(
        &self,
        graph: &nxrt_ir::Graph,
        node: &Node,
    ) -> Option<nxrt_ep_api::KernelStructure> {
        super::flops::dense_f32_pointwise_work(graph, node, 1)
    }

    fn create(&self, _node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(UnaryKernel::from_shapes(UnOp::Sqrt, shapes)))
    }
}

unary_factory!(ErfFactory, UnOp::Erf);
unary_factory!(TanhFactory, UnOp::Tanh);

impl Kernel for UnaryKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(self.op.name(), inputs, outputs, 1, 1, 1)?;
        let op = self.op;
        // Vectorised f32-domain fast path. `Float64` is excluded because it
        // would round-trip through f32 and lose precision.
        //
        // `Sqrt` joins `Tanh` here for a different reason than the usual
        // speed-vs-accuracy trade: `vsqrtps` is the same correctly-rounded IEEE
        // square root as the `sqrtss` it replaces, so this is pure throughput.
        // `Erf` follows ORT: its CPU kernel calls `MlasComputeErf`, whose
        // faithfully-rounded polynomial this path ports (see
        // `kernels::simd_activations::erf_f32_slice`). The scalar
        // correctly-rounded `libm::erf` remains the fallback off AVX2.
        //
        // The old `dispatch_float!`/`unary_typed` arm was the cost — it widened
        // element by element through the `FloatElem` trait, `collect()`ed a
        // whole `Vec<T>`, then copied that into the output, and the per-element
        // `match` on the runtime `UnOp` blocked vectorisation of even the plain
        // f32 case.
        if inputs[0].dtype == DataType::Float64 {
            return super::unary_math::execute_typed_unary::<f64>(
                op.name(),
                &inputs[0],
                &mut outputs[0],
                true,
                move |v| match op {
                    UnOp::Sqrt => v.sqrt(),
                    UnOp::Erf => erf(v),
                    UnOp::Tanh => v.tanh(),
                },
            );
        }
        if !matches!(
            inputs[0].dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32
        ) {
            return Err(unsupported_dtype(op.name(), inputs[0].dtype));
        }
        let run_slice = |x: &[f32], y: &mut [f32]| match op {
            UnOp::Tanh => simd_activations::tanh_f32_slice(x, y),
            UnOp::Sqrt => simd_activations::sqrt_f32_slice(x, y),
            UnOp::Erf => simd_activations::erf_f32_slice(x, y),
        };
        // Row-strided inputs stay on the pack-and-map path below: per-row calls
        // could pick a different SIMD/scalar split than one whole-slice call.
        if inputs[0].is_contiguous()
            && super::activations::contiguous_f32(&inputs[0], &mut outputs[0], run_slice)
        {
            return Ok(());
        }
        let x = to_dense_f32_widen(op.name(), &inputs[0])?;
        simd_activations::write_mapped!(op.name(), &mut outputs[0], &x, run_slice)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }

    fn estimated_flops(&self) -> Option<u64> {
        self.flops
    }
}

/// Gauss error function. Delegates to the pure-Rust `libm::erf`, which is the
/// correctly-rounded (< 1 ulp) Sun/FreeBSD algorithm — the same one the C
/// standard library and ONNX reference runtimes use. An earlier polynomial
/// (Abramowitz & Stegun 7.1.26) was ~1e-9 off near zero and failed the upstream
/// conformance suite's tight (`atol=0`) tolerance. NaN propagates.
///
/// Shared with the fused `Gelu` kernel (`kernels::gelu`) so both the standalone
/// `Erf` op and the fused GELU compute bit-identical error-function values.
pub(crate) fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    libm::erf(x)
}

#[cfg(test)]
mod tests;

/// The dense broadcast fast path must be a *pure* optimisation of the general
/// [`broadcast_apply`] walk.
///
/// Each case is run twice over the **same logical values**: once with a
/// contiguous broadcast operand (which takes the fast path) and once with a
/// strided view of padded storage holding the same elements (which
/// `dense_operand` rejects, so it falls through to the general path). The two
/// results are compared **bitwise**, so a difference in `to_acc`/`from_acc`
/// rounding, in NaN payload, or in signed zero cannot be hidden by `==` on
/// floats.
#[cfg(test)]
mod dense_broadcast_equivalence_tests;

/// The staged f16/bf16 binary path must be a pure speed-up of the scalar loop
/// it replaces: same `to_acc`, same combiner, same `from_acc`, therefore the
/// same *bits*. These compare against that scalar formula directly rather than
/// against approximate expectations, and use adversarial inputs (signed zero,
/// ±inf, quiet and signalling NaN, both subnormal edges, f16 overflow, and
/// values engineered to land on an f16 rounding tie) so a rounding or
/// NaN-handling difference cannot hide behind float equality.
#[cfg(all(
    test,
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
mod half_binary_staging_tests;
