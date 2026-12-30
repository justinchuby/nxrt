//! Integer MatMul in the operand dtype. Products and sums wrap at the storage
//! width like NumPy's fixed-width `matmul`; nothing is widened to float.
//!
//! Dense, aligned operands are read in place, and a dense output disjoint from
//! both operands is written in place. Strided operands and an output that is
//! strided or overlaps an operand are staged in executor-admitted workspace
//! before any output element is published.

use std::alloc::Layout;

use nxrt_ep_api::{
    CapacityRange, EpError, Result, TensorMut, TensorView, WorkspaceLayout, WorkspaceRequirement,
    WorkspaceView,
};
use nxrt_ir::DataType;

use super::{MatMulGeometry, broadcast_offset, matmul_geometry_from_shapes};
use crate::dtype::{
    IntElem, can_borrow_dense, output_direct_write_eligible_typed, to_dense_into, write_dense,
};
use crate::strided::next_index;

/// Output columns per cache block; one block of B rows stays resident in L1/L2
/// while every row of a task accumulates into it.
const COLUMN_BLOCK: usize = 256;
/// Reduction depth per cache block.
const DEPTH_BLOCK: usize = 128;
/// Output rows per parallel task (at minimum).
const ROW_BLOCK: usize = 8;
const MIN_PARALLEL_WORK: usize = if cfg!(miri) { 64 } else { 64 * 1024 };

fn is_integer(dtype: DataType) -> bool {
    super::super::integer_reduce::is_integer(dtype)
}

pub(crate) fn required(inputs: &[TensorView<'_>], outputs: &[TensorMut<'_>]) -> bool {
    inputs
        .iter()
        .take(2)
        .any(|v| !v.is_absent() && is_integer(v.dtype))
        || outputs
            .first()
            .is_some_and(|v| !v.is_absent() && is_integer(v.dtype))
}

/// Which views must be staged: `[A, B, Y]`.
struct Staging {
    layout: WorkspaceLayout<3>,
    staged: [bool; 3],
}

fn validate<T: IntElem>(op: &str, inputs: &[TensorView<'_>], output: &TensorMut<'_>) -> Result<()> {
    for (name, view) in [("A", &inputs[0]), ("B", &inputs[1])] {
        view.validate()?;
        if view.dtype != T::DTYPE || !view.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{op}: {name} is {:?} on {:?}, but integer MatMul requires Host-accessible {:?} operands of one dtype; cast both operands to the same integer type",
                view.dtype,
                view.device,
                T::DTYPE
            )));
        }
    }
    output.validate()?;
    if output.dtype != T::DTYPE || !output.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "{op}: output is {:?} on {:?}, but integer MatMul writes Host-accessible {:?}; bind an output of the operand dtype",
            output.dtype,
            output.device,
            T::DTYPE
        )));
    }
    Ok(())
}

fn staging<T: IntElem>(inputs: &[TensorView<'_>], output: &TensorMut<'_>) -> Result<Staging> {
    let mut staged = [false; 3];
    let mut ranges = Vec::with_capacity(2);
    for (slot, view) in inputs.iter().take(2).enumerate() {
        if can_borrow_dense::<T>(view) {
            let start = view.data_ptr::<T>() as usize;
            ranges.push(start..start + view.numel() * size_of::<T>());
        } else {
            staged[slot] = true;
        }
    }
    staged[2] = output.numel() != 0
        && !output_direct_write_eligible_typed::<T>(output, output.numel(), &ranges);
    let region = |stage: bool, elements: usize| {
        Layout::array::<T>(if stage { elements } else { 0 }).map_err(|_| {
            EpError::KernelFailed(format!(
                "MatMul: staging {elements} {:?} elements exceeds addressable memory; reduce the operand dimensions",
                T::DTYPE
            ))
        })
    };
    let layout = WorkspaceLayout::new([
        region(staged[0], inputs[0].numel())?,
        region(staged[1], inputs[1].numel())?,
        region(staged[2], output.numel())?,
    ])?;
    Ok(Staging { layout, staged })
}

pub(crate) fn workspace(
    inputs: &[TensorView<'_>],
    outputs: &[TensorMut<'_>],
) -> Result<WorkspaceRequirement> {
    let output = outputs.first().ok_or_else(|| {
        EpError::KernelFailed(
            "MatMul: integer projection needs one output before planning execution workspace"
                .into(),
        )
    })?;
    dispatch_integer!(inputs[0].dtype, "MatMul", T => {
        validate::<T>("MatMul", inputs, output)?;
        let layout = staging::<T>(inputs, output)?.layout;
        Ok(WorkspaceRequirement {
            capacity: CapacityRange::exact(layout.bytes() as u64),
            alignment: layout.alignment(),
            ..WorkspaceRequirement::NONE
        })
    })
}

pub(crate) fn matmul(
    inputs: &[TensorView<'_>],
    outputs: &mut [TensorMut<'_>],
    workspace: Option<WorkspaceView>,
) -> Result<()> {
    dispatch_integer!(inputs[0].dtype, "MatMul", T => {
        run::<T>(inputs, &mut outputs[0], workspace)
    })
}

/// Zero-fill `len` elements of writable storage and borrow it as initialized.
///
/// # Safety
/// `ptr` must address `len` writable, aligned `T` slots, exclusive for `'a`.
unsafe fn zeroed<'a, T: IntElem>(ptr: *mut T, len: usize) -> &'a mut [T] {
    // SAFETY: caller contract; all-zero bytes are a valid integer value.
    unsafe {
        std::ptr::write_bytes(ptr, 0, len);
        std::slice::from_raw_parts_mut(ptr, len)
    }
}

fn run<T: IntElem>(
    inputs: &[TensorView<'_>],
    output: &mut TensorMut<'_>,
    workspace: Option<WorkspaceView>,
) -> Result<()> {
    validate::<T>("MatMul", inputs, output)?;
    let (a, b) = (&inputs[0], &inputs[1]);
    let geometry = matmul_geometry_from_shapes(a.shape, b.shape)?;
    let mut expected = geometry.batch_shape.clone();
    if a.shape.len() > 1 {
        expected.push(geometry.m);
    }
    if b.shape.len() > 1 {
        expected.push(geometry.n);
    }
    if output.shape != expected.as_slice() {
        return Err(EpError::KernelFailed(format!(
            "MatMul: output shape {:?} must equal projection shape {expected:?}; bind the inferred output",
            output.shape
        )));
    }
    let plan = staging::<T>(inputs, output)?;
    // All structural checks and workspace admission precede the first write.
    let [a_region, b_region, y_region] = plan.layout.bind(workspace)?;
    if geometry.result_len == 0 {
        return Ok(());
    }
    crate::trace::record_kernel_metrics(inputs, std::slice::from_ref(output), || {
        (geometry.result_len as u64)
            .saturating_mul(geometry.k as u64)
            .saturating_mul(2)
    });

    let operand = |view: &TensorView<'_>, region: WorkspaceView, staged: bool| -> Result<&[T]> {
        let len = view.numel();
        if len == 0 {
            // K = 0: an empty operand has no storage to read or stage.
            return Ok(&[]);
        }
        if !staged {
            // SAFETY: `can_borrow_dense` proved a validated, contiguous, aligned
            // Host view of `len` elements that outlives this call.
            return Ok(unsafe { std::slice::from_raw_parts(view.data_ptr::<T>(), len) });
        }
        // SAFETY: the bound region holds `len` aligned `T` slots, exclusive to
        // this call and disjoint from every tensor.
        let dense = unsafe { zeroed(region.ptr().0.cast::<T>(), len) };
        to_dense_into("MatMul", view, dense)?;
        Ok(dense)
    };
    let a_dense = operand(a, a_region, plan.staged[0])?;
    let b_dense = operand(b, b_region, plan.staged[1])?;
    let y_ptr = if plan.staged[2] {
        y_region.ptr().0.cast::<T>()
    } else {
        output.data_ptr_mut::<T>()
    };
    // SAFETY: either the admitted staging region or the direct-write-eligible
    // output, which holds `result_len` aligned slots disjoint from A and B.
    let y = unsafe { zeroed(y_ptr, geometry.result_len) };
    gemm(a_dense, b_dense, y, &geometry);
    if plan.staged[2] {
        write_dense::<T>(output, y)?;
    }
    Ok(())
}

/// `y[batch, i, :] = sum_p a[batch, i, p] * b[batch, p, :]` over dense
/// row-major operands with broadcast batches. `y` must be zero-filled.
fn gemm<T: IntElem>(a: &[T], b: &[T], y: &mut [T], g: &MatMulGeometry) {
    let (m, k, n) = (g.m, g.k, g.n);
    if k == 0 {
        return;
    }
    let batches = y.len() / g.c_mat;
    let mut offsets = Vec::with_capacity(batches);
    let mut index = vec![0usize; g.batch_shape.len()];
    for _ in 0..batches {
        offsets.push((
            broadcast_offset(&index, &g.a_batch, &g.a_batch_strides) * g.a_mat,
            broadcast_offset(&index, &g.b_batch, &g.b_batch_strides) * g.b_mat,
        ));
        next_index(&g.batch_shape, &mut index);
    }
    let rows = |first: usize, out: &mut [T]| {
        for j0 in (0..n).step_by(COLUMN_BLOCK) {
            let j1 = (j0 + COLUMN_BLOCK).min(n);
            for p0 in (0..k).step_by(DEPTH_BLOCK) {
                let p1 = (p0 + DEPTH_BLOCK).min(k);
                for (r, row) in out.chunks_exact_mut(n).enumerate() {
                    let global = first + r;
                    let (a_base, b_base) = offsets[global / m];
                    let a_row = &a[a_base + global % m * k..][..k];
                    let row = &mut row[j0..j1];
                    for p in p0..p1 {
                        let scale = a_row[p];
                        let b_row = &b[b_base + p * n + j0..][..j1 - j0];
                        for (acc, &value) in row.iter_mut().zip(b_row) {
                            *acc = acc.wrapping_sum(scale.wrapping_product(value));
                        }
                    }
                }
            }
        }
    };
    if y.len().saturating_mul(k) >= MIN_PARALLEL_WORK && y.len() / n > 1 {
        crate::task_runtime::chunk_runs_mut(y, n, ROW_BLOCK, rows);
    } else {
        rows(0, y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::matmul::MatMulKernel;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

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

    /// Reference over logical coordinates, independent of the blocked kernel.
    fn reference<T: IntElem>(
        a: &[T],
        b: &[T],
        batch: usize,
        a_batched: bool,
        b_batched: bool,
        (m, k, n): (usize, usize, usize),
    ) -> Vec<T> {
        let mut y = vec![T::ZERO; batch * m * n];
        for bi in 0..batch {
            let ab = if a_batched { bi * m * k } else { 0 };
            let bb = if b_batched { bi * k * n } else { 0 };
            for i in 0..m {
                for j in 0..n {
                    let mut sum = T::ZERO;
                    for p in 0..k {
                        sum =
                            sum.wrapping_sum(a[ab + i * k + p].wrapping_product(b[bb + p * n + j]));
                    }
                    y[bi * m * n + i * n + j] = sum;
                }
            }
        }
        y
    }

    fn run_kernel(a: &Owned, b: &Owned, out: &mut Owned) -> Result<()> {
        MatMulKernel::default().execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
    }

    #[test]
    fn integer_matmul_wraps_in_storage_width_for_every_type() {
        macro_rules! case {
            ($t:ty) => {{
                let a = owned::<$t>(&[2, 3], &[<$t>::MAX, 2, 3, 4, <$t>::MIN, 6]);
                let b = owned::<$t>(&[3, 2], &[7, 1, <$t>::MAX, 0, 1, 1]);
                let mut out = Owned::zeros(<$t as crate::dtype::NumericElem>::DTYPE, &[2, 2]);
                run_kernel(&a, &b, &mut out).unwrap();
                assert_eq!(
                    values::<$t>(&out),
                    reference(
                        &values::<$t>(&a),
                        &values::<$t>(&b),
                        1,
                        false,
                        false,
                        (2, 3, 2)
                    ),
                    stringify!($t)
                );
            }};
        }
        case!(i8);
        case!(u8);
        case!(i16);
        case!(u16);
        case!(i32);
        case!(u32);
        case!(i64);
        case!(u64);
    }

    #[test]
    fn integer_matmul_promotes_vectors_and_broadcasts_batches() {
        let a = owned::<i64>(&[3], &[1, -2, 3]);
        let b = owned::<i64>(&[3], &[4, 5, -6]);
        let mut out = Owned::zeros(DataType::Int64, &[]);
        run_kernel(&a, &b, &mut out).unwrap();
        assert_eq!(values::<i64>(&out), [4 - 10 - 18]);

        let (m, k, n) = (3, 5, 4);
        let a_data = (0..2 * m * k)
            .map(|v| (v as u32).wrapping_mul(2_654_435_761))
            .collect::<Vec<_>>();
        let b_data = (0..k * n)
            .map(|v| v as u32 ^ 0xdead_beef)
            .collect::<Vec<_>>();
        let a = owned::<u32>(&[2, 1, m, k], &a_data);
        let b = owned::<u32>(&[1, k, n], &b_data);
        let mut out = Owned::zeros(DataType::Uint32, &[2, 1, m, n]);
        run_kernel(&a, &b, &mut out).unwrap();
        assert_eq!(
            values::<u32>(&out),
            reference(&a_data, &b_data, 2, true, false, (m, k, n))
        );
    }

    #[test]
    fn integer_matmul_handles_zero_sized_dimensions() {
        macro_rules! case {
            ($t:ty) => {{
                // K = 0: every output element is an empty sum and must be zero.
                let a = owned::<$t>(&[2, 3, 0], &[]);
                let b = owned::<$t>(&[0, 4], &[]);
                let mut out = owned::<$t>(&[2, 3, 4], &[<$t>::MAX; 24]);
                run_kernel(&a, &b, &mut out).unwrap();
                assert_eq!(values::<$t>(&out), [0 as $t; 24], stringify!($t));

                // Empty M, N, and batch produce empty outputs.
                for (a_shape, b_shape, y_shape) in [
                    (vec![0, 3], vec![3, 4], vec![0, 4]),
                    (vec![2, 3], vec![3, 0], vec![2, 0]),
                    (vec![0, 2, 3], vec![3, 4], vec![0, 2, 4]),
                    (vec![0], vec![0], vec![]),
                ] {
                    let a_len = a_shape.iter().product::<usize>();
                    let b_len = b_shape.iter().product::<usize>();
                    let a = owned::<$t>(&a_shape, &vec![1 as $t; a_len]);
                    let b = owned::<$t>(&b_shape, &vec![1 as $t; b_len]);
                    let y_len = y_shape.iter().product::<usize>();
                    let mut out = owned::<$t>(&y_shape, &vec![<$t>::MAX; y_len]);
                    run_kernel(&a, &b, &mut out).unwrap();
                    assert_eq!(
                        values::<$t>(&out),
                        vec![0 as $t; y_len],
                        "{} {a_shape:?} x {b_shape:?}",
                        stringify!($t)
                    );
                }
            }};
        }
        case!(i8);
        case!(u8);
        case!(i16);
        case!(u16);
        case!(i32);
        case!(u32);
        case!(i64);
        case!(u64);
    }

    #[test]
    fn integer_matmul_stages_strided_operands_and_aliased_output() {
        // B is the transpose of a [n, k] buffer; output is strided.
        let (m, k, n) = (2, 3, 2);
        let a_data = [1i32, -2, 3, 4, 5, -6];
        let bt = [7i32, 8, 9, 10, 11, 12];
        let b_logical = [7, 10, 8, 11, 9, 12];
        let a = owned::<i32>(&[m, k], &a_data);
        let b = owned::<i32>(&[n, k], &bt).with_view(&[k, n], &[1, k as i64]);
        let mut out =
            Owned::zeros(DataType::Int32, &[m * n * 2]).with_view(&[m, n], &[2 * n as i64, 2]);
        run_kernel(&a, &b, &mut out).unwrap();
        let expected = reference(&a_data, &b_logical, 1, false, false, (m, k, n));
        let got = values::<i32>(&out);
        for (i, want) in expected.iter().enumerate() {
            assert_eq!(got[i * 2], *want);
        }

        // Output aliases A in place: [2, 2] @ [2, 2] written over A.
        let mut backing = [1i64, 2, 3, 4];
        let b = owned::<i64>(&[2, 2], &[5, 6, 7, 8]);
        let shape = [2, 2];
        let strides = [2, 1];
        let base = backing.as_mut_ptr();
        let a_view = TensorView::new(
            DevicePtr(base.cast()),
            DataType::Int64,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let y_view = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Int64,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        MatMulKernel::default()
            .execute_prepared(&[a_view, b.view()], &mut [y_view])
            .unwrap();
        assert_eq!(backing, [19, 22, 43, 50]);
    }

    #[test]
    fn integer_matmul_parallel_blocks_match_reference() {
        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel MatMul Miri test needs 2 task workers"
            );
        }
        // Exceed the parallel threshold and every block size with tails.
        let (m, k, n) = if cfg!(miri) {
            (ROW_BLOCK * 2 + 1, 5, 3)
        } else {
            (ROW_BLOCK * 3 + 1, DEPTH_BLOCK + 3, COLUMN_BLOCK + 5)
        };
        let a_data = (0..m * k)
            .map(|v| (v as i64).wrapping_mul(0x9e37_79b9_7f4a_7c15u64 as i64))
            .collect::<Vec<_>>();
        let b_data = (0..k * n).map(|v| v as i64 - 4000).collect::<Vec<_>>();
        let a = owned::<i64>(&[m, k], &a_data);
        let b = owned::<i64>(&[k, n], &b_data);
        let mut out = Owned::zeros(DataType::Int64, &[m, n]);
        run_kernel(&a, &b, &mut out).unwrap();
        assert_eq!(
            values::<i64>(&out),
            reference(&a_data, &b_data, 1, false, false, (m, k, n))
        );
    }
    #[test]
    fn provider_runs_integer_matmul_at_current_opset() {
        use crate::CpuExecutionProvider;
        use nxrt_ep_api::ExecutionProvider;
        use nxrt_ir::{Node, NodeId};

        let ep = CpuExecutionProvider::new().unwrap();
        let a = owned::<u64>(&[1, 2], &[u64::MAX, 2]);
        let b = owned::<u64>(&[2, 1], &[3, 1 << 63]);
        let expected = u64::MAX
            .wrapping_mul(3)
            .wrapping_add(2u64.wrapping_mul(1 << 63));
        {
            let opset = 29;
            let node = Node::new(NodeId(0), "MatMul", vec![], vec![]);
            let claim = ep.supports_op(
                &node,
                opset,
                &[nxrt_ir::static_shape([1, 2]), nxrt_ir::static_shape([2, 1])],
                &[DataType::Uint64, DataType::Uint64],
                &[],
            );
            assert!(claim.is_supported(), "MatMul at opset {opset}: {claim:?}");
            let kernel = ep
                .get_kernel(&node, &[vec![1, 2], vec![2, 1]], opset)
                .unwrap();
            let mut out = Owned::zeros(DataType::Uint64, &[1, 1]);
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(values::<u64>(&out), [expected], "opset {opset}");
        }
    }

    #[test]
    fn integer_matmul_rejects_mixed_dtypes_with_guidance() {
        let a = owned::<i32>(&[1, 1], &[1]);
        let b = owned::<i64>(&[1, 1], &[1]);
        let mut out = Owned::zeros(DataType::Int32, &[1, 1]);
        let err = run_kernel(&a, &b, &mut out).unwrap_err().to_string();
        assert!(err.contains("same integer type"), "{err}");
    }
}
