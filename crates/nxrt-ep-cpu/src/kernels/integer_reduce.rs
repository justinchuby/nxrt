//! Integer `ReduceSum`, `ReduceProd`, `ReduceMax`, `ReduceMin` and
//! `ReduceMean` in the storage dtype.
//!
//! Sum and product wrap at the storage width like NumPy's fixed-width
//! reductions. Mean sums exactly in `i128` and truncates toward zero, which is
//! ONNX's `mean(...).astype(T)` without float rounding of large values.
//! Contiguous `[outer, reduced, inner]` geometry reads the input in place and
//! vectorizes across reduction rows or inner columns; other axis sets walk the
//! logical index space.

use std::mem::MaybeUninit;

use nxrt_ep_api::{EpError, Result, TensorMut, TensorView};
use nxrt_ir::DataType;

use super::reduce_ops::contiguous_reduce_geometry;
use crate::dtype::{
    IntElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    validate_host_output, write_dense,
};
use crate::strided::next_index;

const MIN_PARALLEL_ELEMENTS: usize = if cfg!(miri) { 64 } else { 32 * 1024 };
const TASK_ELEMENTS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };
const COLUMN_BLOCK: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IntegerReduce {
    Sum,
    Prod,
    Max,
    Min,
    Mean,
}

pub(super) fn is_integer(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::Uint8
            | DataType::Uint16
            | DataType::Uint32
            | DataType::Uint64
    )
}

/// Reduce `input` over the axes marked in `reduce` into `output`, whose dtype
/// must equal the input dtype.
pub(super) fn execute(
    op_name: &str,
    op: IntegerReduce,
    input: &TensorView,
    reduce: &[bool],
    output: &mut TensorMut,
) -> Result<()> {
    if output.dtype != input.dtype {
        return Err(EpError::KernelFailed(format!(
            "{op_name}: output dtype {:?} must equal integer input dtype {:?}; bind an output of the input type",
            output.dtype, input.dtype
        )));
    }
    validate_host_output(op_name, output)?;
    dispatch_integer!(input.dtype, op_name, T => run::<T>(op_name, op, input, reduce, output))
}

fn run<T: IntElem>(
    op_name: &str,
    op: IntegerReduce,
    input: &TensorView,
    reduce: &[bool],
    output: &mut TensorMut,
) -> Result<()> {
    let shape = input.shape;
    let kept_shape = shape
        .iter()
        .zip(reduce)
        .filter(|(_, reduced)| !**reduced)
        .map(|(&dim, _)| dim)
        .collect::<Vec<_>>();
    let reduced_shape = shape
        .iter()
        .zip(reduce)
        .filter(|(_, reduced)| **reduced)
        .map(|(&dim, _)| dim)
        .collect::<Vec<_>>();
    let overflow = |what: &str, dims: &[usize]| {
        EpError::KernelFailed(format!(
            "{op_name}: {what} {dims:?} overflows element count; reduce tensor dimensions"
        ))
    };
    let in_len = nxrt_ir::checked_numel(shape).ok_or_else(|| overflow("input shape", shape))?;
    let kept =
        nxrt_ir::checked_numel(&kept_shape).ok_or_else(|| overflow("output shape", &kept_shape))?;
    let count = nxrt_ir::checked_numel(&reduced_shape)
        .ok_or_else(|| overflow("reduced dimensions", &reduced_shape))?;
    if output.numel() != kept {
        return Err(EpError::KernelFailed(format!(
            "{op_name}: output shape {:?} holds {} elements but reducing X {shape:?} produces {kept}; bind the inferred output shape",
            output.shape,
            output.numel()
        )));
    }
    let x = to_dense_borrowed::<T>(op_name, input)?;
    if kept == 0 {
        return Ok(());
    }
    if op == IntegerReduce::Mean && count == 0 {
        return Err(EpError::KernelFailed(format!(
            "{op_name}: X {:?} shape {shape:?} reduces a zero-length axis, and the mean of no integers is undefined; remove the empty reduced axis or cast X to a floating type",
            input.dtype
        )));
    }

    let direct = output_direct_write_eligible_typed::<T>(output, kept, &[slice_byte_range(&x)]);
    let mut owned = Vec::<T>::new();
    let dst: &mut [MaybeUninit<T>] = if direct {
        // SAFETY: the eligibility check proved `kept` contiguous, aligned and
        // Host-accessible `T` slots disjoint from `x`. Slots are written through
        // `MaybeUninit`, so uninitialized executor storage remains sound.
        unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), kept) }
    } else {
        owned.reserve_exact(kept);
        &mut owned.spare_capacity_mut()[..kept]
    };

    let plan = Plan {
        x: &x,
        shape,
        reduce,
        kept_shape: &kept_shape,
        in_len,
    };
    match op {
        IntegerReduce::Sum => plan.run(dst, T::ZERO, T::wrapping_sum, T::wrapping_sum, |a| a),
        IntegerReduce::Prod => {
            plan.run(dst, T::ONE, T::wrapping_product, T::wrapping_product, |a| a)
        }
        IntegerReduce::Max => plan.run(dst, T::MIN, Ord::max, Ord::max, |a| a),
        IntegerReduce::Min => plan.run(dst, T::MAX, Ord::min, Ord::min, |a| a),
        IntegerReduce::Mean => {
            let count = count as i128;
            plan.run(
                dst,
                0i128,
                |sum, value: T| sum.wrapping_add(value.widen()),
                i128::wrapping_add,
                |sum| T::narrow(sum / count),
            )
        }
    }

    if !direct {
        // SAFETY: `Plan::run` initialized every one of the `kept` reserved slots.
        unsafe { owned.set_len(kept) };
        drop(x);
        write_dense::<T>(output, &owned)?;
    }
    Ok(())
}

struct Plan<'a, T> {
    x: &'a [T],
    shape: &'a [usize],
    reduce: &'a [bool],
    kept_shape: &'a [usize],
    in_len: usize,
}

impl<T: IntElem> Plan<'_, T> {
    /// Fold `step(acc, x)` from `seed` over each reduced group and publish
    /// `finish(acc)`. `combine` merges partial accumulators of disjoint
    /// sub-ranges and must agree with `step`.
    fn run<A: Copy + Send + Sync>(
        &self,
        dst: &mut [MaybeUninit<T>],
        seed: A,
        step: impl Fn(A, T) -> A + Sync,
        combine: impl Fn(A, A) -> A + Sync + Send,
        finish: impl Fn(A) -> T + Sync,
    ) {
        if self.in_len == 0 {
            dst.iter_mut().for_each(|slot| {
                slot.write(finish(seed));
            });
            return;
        }
        let Some((outer, red, inner)) =
            contiguous_reduce_geometry(self.shape, self.reduce, self.in_len)
        else {
            return self.walk(dst, seed, step, finish);
        };
        let parallel = self.in_len >= MIN_PARALLEL_ELEMENTS;
        let fold = |values: &[T]| values.iter().fold(seed, |acc, &value| step(acc, value));
        if inner == 1 && outer == 1 {
            let total = if parallel {
                let mut partials = vec![seed; red.div_ceil(TASK_ELEMENTS)];
                crate::task_runtime::chunk_runs_mut(&mut partials, 1, 1, |first, slots| {
                    for (task, slot) in slots.iter_mut().enumerate() {
                        let start = (first + task) * TASK_ELEMENTS;
                        *slot = fold(&self.x[start..(start + TASK_ELEMENTS).min(red)]);
                    }
                });
                partials.into_iter().fold(seed, &combine)
            } else {
                fold(self.x)
            };
            dst[0].write(finish(total));
            return;
        }
        if inner == 1 {
            let rows = |first: usize, out: &mut [MaybeUninit<T>]| {
                let rows = self.x[first * red..].chunks_exact(red);
                for (slot, row) in out.iter_mut().zip(rows) {
                    slot.write(finish(fold(row)));
                }
            };
            if parallel {
                crate::task_runtime::chunk_runs_mut(dst, 1, (TASK_ELEMENTS / red).max(1), rows);
            } else {
                rows(0, dst);
            }
            return;
        }
        // Accumulate a column block across reduced slabs so each slab row is a
        // contiguous, vectorizable update. A flat output range may cross output
        // rows; split it at row boundaries.
        let columns = |mut flat: usize, mut out: &mut [MaybeUninit<T>]| {
            let mut acc = Vec::with_capacity(out.len().min(COLUMN_BLOCK));
            while !out.is_empty() {
                let (o, j) = (flat / inner, flat % inner);
                let len = (inner - j).min(out.len()).min(COLUMN_BLOCK);
                let (segment, rest) = out.split_at_mut(len);
                acc.clear();
                acc.resize(segment.len(), seed);
                let base = o * red * inner + j;
                for r in 0..red {
                    let slab = &self.x[base + r * inner..][..segment.len()];
                    for (sum, &value) in acc.iter_mut().zip(slab) {
                        *sum = step(*sum, value);
                    }
                }
                for (slot, &sum) in segment.iter_mut().zip(&acc) {
                    slot.write(finish(sum));
                }
                flat += segment.len();
                out = rest;
            }
        };
        if parallel {
            let blocks_per_task = (TASK_ELEMENTS / (COLUMN_BLOCK * red)).max(1);
            crate::task_runtime::chunk_runs_mut(
                dst,
                COLUMN_BLOCK,
                blocks_per_task,
                |block, out| columns(block * COLUMN_BLOCK, out),
            );
        } else {
            columns(0, dst);
        }
    }
    /// Reduce a non-contiguous axis set by walking every input coordinate.
    fn walk<A: Copy>(
        &self,
        dst: &mut [MaybeUninit<T>],
        seed: A,
        step: impl Fn(A, T) -> A,
        finish: impl Fn(A) -> T,
    ) {
        let rank = self.shape.len();
        let mut kept_strides = vec![0usize; self.kept_shape.len()];
        let mut stride = 1usize;
        for (slot, &dim) in kept_strides.iter_mut().zip(self.kept_shape).rev() {
            *slot = stride;
            stride *= dim;
        }
        let mut acc = vec![seed; dst.len()];
        let mut index = vec![0usize; rank];
        for &value in self.x {
            let mut offset = 0usize;
            let mut kept_axis = 0usize;
            for axis in 0..rank {
                if !self.reduce[axis] {
                    offset += kept_strides[kept_axis] * index[axis];
                    kept_axis += 1;
                }
            }
            acc[offset] = step(acc[offset], value);
            next_index(self.shape, &mut index);
        }
        for (slot, sum) in dst.iter_mut().zip(acc) {
            slot.write(finish(sum));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn owned<T: IntElem>(shape: &[usize], values: &[T]) -> Owned {
        let bytes = values
            .iter()
            .flat_map(|value| {
                // SAFETY: integer storage has no padding; read its native bytes.
                unsafe {
                    std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>())
                }
                .to_vec()
            })
            .collect();
        Owned {
            bytes,
            shape: shape.to_vec(),
            strides: nxrt_ir::compute_contiguous_strides(shape).unwrap(),
            dtype: T::DTYPE,
        }
    }

    fn values<T: IntElem>(owned: &Owned) -> Vec<T> {
        owned
            .bytes
            .chunks_exact(size_of::<T>())
            // SAFETY: each chunk holds one native-endian `T`.
            .map(|chunk| unsafe { chunk.as_ptr().cast::<T>().read_unaligned() })
            .collect()
    }

    fn reduce<T: IntElem>(
        op: IntegerReduce,
        x: &Owned,
        axes: &[bool],
        out_shape: &[usize],
    ) -> Result<Vec<T>> {
        let mut out = Owned::zeros(T::DTYPE, out_shape);
        execute("Reduce", op, &x.view(), axes, &mut out.view_mut())?;
        Ok(values(&out))
    }

    #[test]
    fn unsigned_and_narrow_integers_reduce_in_storage_width() {
        let x = owned::<u64>(&[2, 2], &[u64::MAX, 2, 1 << 63, 3]);
        assert_eq!(
            reduce::<u64>(IntegerReduce::Max, &x, &[true, false], &[2]).unwrap(),
            [u64::MAX, 3]
        );
        assert_eq!(
            reduce::<u64>(IntegerReduce::Sum, &x, &[true, false], &[2]).unwrap(),
            [(1u64 << 63).wrapping_add(u64::MAX), 5]
        );
        assert_eq!(
            reduce::<u64>(IntegerReduce::Mean, &x, &[true, false], &[2]).unwrap(),
            [((u64::MAX as u128 + (1u128 << 63)) / 2) as u64, 2]
        );
        let x = owned::<u32>(&[3], &[0x8000_0000, 2, 3]);
        assert_eq!(
            reduce::<u32>(IntegerReduce::Prod, &x, &[true], &[]).unwrap(),
            [0x8000_0000u32.wrapping_mul(6)]
        );
        let x = owned::<i8>(&[2, 2], &[-128, 127, 5, -6]);
        assert_eq!(
            reduce::<i8>(IntegerReduce::Min, &x, &[false, true], &[2]).unwrap(),
            [-128, -6]
        );
        let x = owned::<u8>(&[2, 2], &[200, 7, 255, 0]);
        assert_eq!(
            reduce::<u8>(IntegerReduce::Max, &x, &[true, true], &[]).unwrap(),
            [255]
        );
    }

    #[test]
    fn integer_mean_truncates_toward_zero_without_float_rounding() {
        let big = (1i64 << 53) + 1;
        let x = owned::<i64>(&[2, 2], &[big, big, -7, 2]);
        assert_eq!(
            reduce::<i64>(IntegerReduce::Mean, &x, &[false, true], &[2]).unwrap(),
            [big, -2]
        );
        let err = reduce::<i32>(
            IntegerReduce::Mean,
            &owned::<i32>(&[2, 0], &[]),
            &[false, true],
            &[2],
        )
        .unwrap_err();
        assert!(err.to_string().contains("zero-length axis"), "{err}");
    }

    #[test]
    fn empty_groups_publish_identities() {
        let x = owned::<u32>(&[2, 0], &[]);
        for (op, expected) in [
            (IntegerReduce::Sum, 0),
            (IntegerReduce::Prod, 1),
            (IntegerReduce::Max, u32::MIN),
            (IntegerReduce::Min, u32::MAX),
        ] {
            assert_eq!(
                reduce::<u32>(op, &x, &[false, true], &[2]).unwrap(),
                [expected; 2]
            );
        }
    }

    #[test]
    fn strided_and_non_contiguous_axes_match_reference() {
        // Reduce axes 0 and 2 of [3, 4, 5]: not one contiguous block.
        let shape = [3, 4, 5];
        let data = (0..60u32)
            .map(|v| v.wrapping_mul(2_654_435_761))
            .collect::<Vec<_>>();
        let x = owned::<u32>(&shape, &data);
        let got = reduce::<u32>(IntegerReduce::Sum, &x, &[true, false, true], &[4]).unwrap();
        let mut expected = [0u32; 4];
        for (i, &value) in data.iter().enumerate() {
            let j = i / 5 % 4;
            expected[j] = expected[j].wrapping_add(value);
        }
        assert_eq!(got, expected);

        // Transposed view of a [5, 4] buffer reduced over its last axis.
        let x = owned::<u32>(&[5, 4], &data[..20]).with_view(&[4, 5], &[1, 4]);
        let got = reduce::<u32>(IntegerReduce::Max, &x, &[false, true], &[4]).unwrap();
        let expected = (0..4)
            .map(|j| (0..5).map(|i| data[i * 4 + j]).max().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(got, expected);
    }

    #[test]
    fn provider_runs_integer_reductions_at_current_opset() {
        use crate::CpuExecutionProvider;
        use nxrt_ep_api::ExecutionProvider;
        use nxrt_ir::{Node, NodeId};

        let ep = CpuExecutionProvider::new().unwrap();
        let data = [u64::MAX, 3, 1 << 63, 5];
        let x = owned::<u64>(&[4], &data);
        {
            let opset = 29;
            for (op, expected) in [
                (
                    "ReduceSum",
                    data.iter().fold(0u64, |a, &v| a.wrapping_add(v)),
                ),
                (
                    "ReduceProd",
                    data.iter().fold(1u64, |a, &v| a.wrapping_mul(v)),
                ),
                ("ReduceMax", u64::MAX),
                ("ReduceMin", 3),
                (
                    "ReduceMean",
                    (data.iter().map(|&v| v as u128).sum::<u128>() / 4) as u64,
                ),
            ] {
                let node = Node::new(NodeId(0), op, vec![], vec![]);
                let claim = ep.supports_op(
                    &node,
                    opset,
                    &[nxrt_ir::static_shape([4])],
                    &[DataType::Uint64],
                    &[],
                );
                assert!(claim.is_supported(), "{op} at opset {opset}: {claim:?}");
                let kernel = ep.get_kernel(&node, &[vec![4]], opset).unwrap();
                let mut out = Owned::zeros(DataType::Uint64, &[1]);
                kernel.execute(&[x.view()], &mut [out.view_mut()]).unwrap();
                assert_eq!(values::<u64>(&out), [expected], "{op} at opset {opset}");
            }
        }
    }

    #[test]
    fn parallel_paths_match_serial_reference() {
        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel reduction Miri test needs 2 task workers"
            );
        }
        let n = MIN_PARALLEL_ELEMENTS * 2 + 3;
        let data = (0..n as u64)
            .map(|v| v.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect::<Vec<_>>();
        let all = owned::<u64>(&[n], &data);
        let expected = data.iter().fold(0u64, |a, &v| a.wrapping_add(v));
        assert_eq!(
            reduce::<u64>(IntegerReduce::Sum, &all, &[true], &[]).unwrap(),
            [expected]
        );
        let expected_mean = (data.iter().map(|&v| v as i128).sum::<i128>() / n as i128) as u64;
        assert_eq!(
            reduce::<u64>(IntegerReduce::Mean, &all, &[true], &[]).unwrap(),
            [expected_mean]
        );

        // Rows (inner == 1) and columns (inner > 1) beyond the threshold. The
        // column count is not a multiple of the block, so task ranges cross
        // output rows.
        let (outer, red, inner) = (3, 2, n / 6);
        let x = owned::<u64>(&[outer, red, inner], &data[..outer * red * inner]);
        let by_row = reduce::<u64>(
            IntegerReduce::Min,
            &owned::<u64>(&[outer * red, inner], &data[..outer * red * inner]),
            &[false, true],
            &[outer * red],
        )
        .unwrap();
        for (r, &got) in by_row.iter().enumerate() {
            assert_eq!(got, *data[r * inner..][..inner].iter().min().unwrap());
        }
        let by_col = reduce::<u64>(
            IntegerReduce::Max,
            &x,
            &[false, true, false],
            &[outer, inner],
        )
        .unwrap();
        for o in 0..outer {
            for c in 0..inner {
                let want = (0..red)
                    .map(|r| data[(o * red + r) * inner + c])
                    .max()
                    .unwrap();
                assert_eq!(by_col[o * inner + c], want, "outer {o} column {c}");
            }
        }
    }
}
