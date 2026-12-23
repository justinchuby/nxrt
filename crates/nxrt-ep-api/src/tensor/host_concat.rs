//! Host byte movement for fixed-width Concat.

use nxrt_ir::{ViewElementRange, checked_numel, try_resolve_axis};

use crate::{EpError, Result, TensorMut, TensorView};

use super::host::{checked_dense_byte_len, elem_size, to_dense_bytes};

/// Join fixed-width Host tensors into a contiguous output, using slab copies
/// when possible. An overlapping input is snapshotted before any writes.
///
/// # Safety
/// If bytes are used, every effective pointer must have provenance for its
/// addressed byte range within live Host storage. Inputs are initialized and
/// the output is writable, not necessarily initialized. The views may
/// overlap, but no other accesses may conflict with the copy.
pub unsafe fn copy_concat(
    raw_axis: i64,
    inputs: &[TensorView<'_>],
    outputs: &mut [TensorMut<'_>],
) -> Result<()> {
    let ([first, ..], [output]) = (inputs, outputs) else {
        return Err(EpError::KernelFailed(
            "Concat: connect one or more Host inputs and allocate exactly one result".into(),
        ));
    };
    for (slot, input) in inputs.iter().enumerate() {
        if input.is_absent() || !input.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Concat: input {slot} is absent or on non-host device {:?}; bind the tensor in Host storage",
                    input.device
                ),
            });
        }
    }
    let rank = first.shape.len();
    if rank == 0 {
        return Err(EpError::KernelFailed(
            "Concat: input 0 is scalar (shape []); reshape it to rank 1 or higher before concatenating"
                .into(),
        ));
    }
    let axis = try_resolve_axis(raw_axis, rank).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Concat: WHAT: axis {raw_axis} is out of range for input 0 shape {:?} (rank {rank}). WHY: concatenation requires an existing axis. HOW: supply a ranked tensor and an axis in [-{rank}, {rank}).",
            first.shape
        ))
    })?;
    if output.is_absent() || !output.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "Concat: output {:?} with shape {:?} is absent or on a non-host device; allocate a dense Host result",
            output.device, output.shape
        )));
    }
    output.validate().map_err(|error| {
        EpError::KernelFailed(format!(
            "Concat: invalid output view for shape {:?}: {error}; bind a valid contiguous Host result",
            output.shape
        ))
    })?;
    if !output.is_contiguous() {
        return Err(EpError::KernelFailed(format!(
            "Concat: output shape {:?} has noncontiguous strides {:?}; allocate the result in row-major order",
            output.shape, output.strides
        )));
    }
    let width = elem_size(output.dtype).map_err(|error| {
        EpError::KernelFailed(format!(
            "Concat: output {:?} has no fixed-width byte layout: {error}; bind a fixed-width result",
            output.dtype
        ))
    })?;
    let mut shape = first.shape.to_vec();
    shape[axis] = 0;
    for (slot, input) in inputs.iter().enumerate() {
        input.validate().map_err(|error| {
            EpError::InvalidTensorView {
                reason: format!(
                    "Concat: invalid input {slot} view for shape {:?}: {error}; bind valid Host storage with matching shape and strides",
                    input.shape
                )
            }
        })?;
        if input.dtype != output.dtype {
            return Err(EpError::KernelFailed(format!(
                "Concat: input {slot} dtype {:?} differs from output {:?}; bind tensors of a single dtype",
                input.dtype, output.dtype
            )));
        }
        if input.shape.len() != rank
            || input
                .shape
                .iter()
                .zip(first.shape)
                .enumerate()
                .any(|(dim, (given, expected))| dim != axis && given != expected)
        {
            return Err(EpError::KernelFailed(format!(
                "Concat: WHAT: input {slot} shape {:?} is incompatible with input 0 shape {:?} on axis {axis}. WHY: ranks and non-concat dimensions must match. HOW: reshape input {slot} before concatenating.",
                input.shape, first.shape
            )));
        }
        shape[axis] = shape[axis].checked_add(input.shape[axis]).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Concat: axis {axis} overflows after input {slot} shape {:?}; reduce the input extents",
                input.shape
            ))
        })?;
    }
    if output.shape != shape {
        return Err(EpError::KernelFailed(format!(
            "Concat: output shape {:?} must be {shape:?} on axis {axis}; allocate the exact result shape",
            output.shape
        )));
    }
    let (_, bytes) = checked_dense_byte_len(&shape, width)?;
    if bytes == 0 {
        return Ok(());
    }
    let dst = output.data_ptr_mut::<u8>();
    let dst_end = dst.addr().checked_add(bytes).filter(|_| bytes <= isize::MAX as usize).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Concat: output shape {shape:?} exceeds the addressable Host byte range; reduce the dimensions"
        ))
    })?;
    let outer = checked_numel(&shape[..axis]).expect("prefix of nonempty checked shape");
    let inner = checked_numel(&shape[axis + 1..]).expect("suffix of nonempty checked shape");
    let inner_bytes = inner * width;

    let mut snapshots = Vec::with_capacity(inputs.len());
    for input in inputs {
        let Some(range) = ViewElementRange::new(input.shape, input.strides).map_err(|error| {
            EpError::InvalidTensorView {
                reason: format!(
                    "Concat: invalid strides for {:?}: {error}; bind an addressable input",
                    input.shape
                ),
            }
        })?
        else {
            snapshots.push(None);
            continue;
        };
        let bounded = |offset: i128| {
            offset
                .checked_mul(width as i128)
                .and_then(|offset| isize::try_from(offset).ok())
        };
        let (Some(lo), Some(hi)) = (bounded(range.minimum()), bounded(range.maximum())) else {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "Concat: strided shape {:?} exceeds the Host byte range; bind an addressable input",
                    input.shape
                ),
            });
        };
        let start = input.data_ptr::<u8>().addr();
        let (lo, hi) = start.checked_add_signed(lo)
            .zip(start.checked_add_signed(hi).and_then(|end| end.checked_add(width)))
            .ok_or_else(|| EpError::InvalidTensorView {
                reason: format!("Concat: tensor {:?} overflows the Host address range; bind an addressable input", input.shape),
            })?;
        let disjoint = hi <= dst.addr() || dst_end <= lo;
        snapshots.push(if disjoint {
            None
        } else {
            Some(to_dense_bytes(input)?)
        });
    }

    let mut prefix = 0;
    for (input, snapshot) in inputs.iter().zip(&snapshots) {
        let extent = input.shape[axis];
        if extent == 0 {
            continue;
        }
        let slab_bytes = extent * inner_bytes;
        if snapshot.is_some() || input.is_contiguous() {
            let src = snapshot
                .as_ref()
                .map_or_else(|| input.data_ptr::<u8>(), |data| data.as_ptr());
            for row in 0..outer {
                let offset = (row * shape[axis] + prefix) * inner_bytes;
                // SAFETY: this source is disjoint from the destination and
                // its full, contiguous slab fits; output slabs are disjoint.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(row * slab_bytes),
                        dst.add(offset),
                        slab_bytes,
                    )
                };
            }
        } else {
            // Copy the longest row-major suffix at or after the concat axis as
            // one run. Size-1 axes never step, so their strides are ignored:
            // a row slice such as [1, S, H] of a [1, B, H] tensor is still one
            // dense slab per outer row.
            let mut split = rank;
            let mut run = 1usize;
            while split > axis {
                let dim = input.shape[split - 1];
                if dim > 1 && input.strides[split - 1] != run as i64 {
                    break;
                }
                split -= 1;
                run *= dim;
            }
            let run_bytes = run * width;
            let runs = checked_numel(&input.shape[axis..split]).expect("prefix of checked slab");
            let src = input.data_ptr::<u8>();
            for row in 0..outer {
                let start = element_offset(row, &input.shape[..axis], &input.strides[..axis]);
                let slab = (row * shape[axis] + prefix) * inner_bytes;
                for index in 0..runs {
                    let offset = start
                        + element_offset(
                            index,
                            &input.shape[axis..split],
                            &input.strides[axis..split],
                        );
                    let from = (offset * width as i64) as isize;
                    // SAFETY: the strided source run is within the live
                    // allocation and disjoint from the output. Runs are dense
                    // in the source and map to disjoint output lanes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.offset(from),
                            dst.add(slab + index * run_bytes),
                            run_bytes,
                        )
                    };
                }
            }
        }
        prefix += extent;
    }
    Ok(())
}

fn element_offset(mut flat: usize, shape: &[usize], strides: &[i64]) -> i64 {
    let mut offset = 0;
    for (&extent, &stride) in shape.iter().zip(strides).rev() {
        offset += (flat % extent) as i64 * stride;
        flat /= extent;
    }
    offset
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceId, DevicePtr, DevicePtrMut};
    use nxrt_ir::{DataType, compute_contiguous_strides};

    #[test]
    fn concat_snapshots_later_overlapping_inputs_before_the_first_slab() {
        let cpu = DeviceId::cpu();
        let prefix = [7_i32, 8];
        let mut storage = [1_i32, 2, -99, -99, -99];
        let ptr = storage.as_mut_ptr();
        let inputs = [
            TensorView::new(
                DevicePtr(prefix.as_ptr().cast()),
                DataType::Int32,
                &[2],
                &[1],
                cpu,
            ),
            TensorView::new(DevicePtr(ptr.cast()), DataType::Int32, &[2], &[-1], cpu)
                .with_byte_offset(size_of::<i32>()),
        ];
        let output = |ptr: *mut i32| {
            TensorMut::new(DevicePtrMut(ptr.cast()), DataType::Int32, &[4], &[1], cpu)
        };
        let mut separate = [-99_i32; 4];
        // SAFETY: all input and output extents lie in live, disjoint arrays.
        unsafe { copy_concat(0, &inputs, &mut [output(separate.as_mut_ptr())]) }.unwrap();
        assert_eq!(separate, [7, 8, 2, 1]);
        // SAFETY: the same inputs are still live, and the shifted input
        // and output lie within storage; the copy permits overlap.
        unsafe { copy_concat(0, &inputs, &mut [output(ptr)]) }.unwrap();
        assert_eq!(storage, [7, 8, 2, 1, -99]);
    }

    #[test]
    fn strided_inputs_copy_dense_runs_and_match_reference() {
        let cpu = DeviceId::cpu();
        let storage: Vec<i32> = (0..96).collect();
        let read = |base: usize, strides: &[i64], index: &[usize]| {
            let offset: i64 = index.iter().zip(strides).map(|(&i, &s)| i as i64 * s).sum();
            storage[(base as i64 + offset) as usize]
        };
        // (axis, first element offset, first shape/strides, second shape) with
        // a dense second input.
        type Case = (i64, usize, [usize; 3], [i64; 3], [usize; 3]);
        let cases: [Case; 7] = [
            // [1, 3, 4] row slice of a [1, 6, 4] tensor: unit-axis stride differs.
            (1, 0, [1, 3, 4], [24, 4, 1], [1, 2, 4]),
            // Row-strided rows: each [3, 4] slab row skips 4 elements.
            (1, 0, [2, 3, 4], [32, 8, 1], [2, 1, 4]),
            // Transposed inner axes: only single elements are dense.
            (2, 0, [2, 3, 4], [12, 1, 3], [2, 3, 2]),
            // Inner run dense, middle axis strided.
            (2, 0, [2, 3, 2], [24, 8, 1], [2, 3, 1]),
            // Reversed innermost axis: a negative stride is never a dense run.
            (1, 3, [2, 3, 4], [12, 4, -1], [2, 1, 4]),
            // Broadcast middle axis: a zero stride on a non-singleton axis.
            (1, 0, [2, 3, 4], [4, 0, 1], [2, 2, 4]),
            // A singleton inside the suffix carries an arbitrary stride.
            (1, 0, [2, 3, 1], [12, 1, 99], [2, 2, 1]),
        ];
        for (axis, base, first_shape, first_strides, second_shape) in cases {
            let ax = axis as usize;
            let second: Vec<i32> =
                (1000..1000 + second_shape.iter().product::<usize>() as i32).collect();
            let second_strides = compute_contiguous_strides(&second_shape).unwrap();
            let mut out_shape = first_shape;
            out_shape[ax] += second_shape[ax];
            let mut got = vec![-1_i32; out_shape.iter().product()];
            let out_strides = compute_contiguous_strides(&out_shape).unwrap();
            let inputs = [
                TensorView::new(
                    DevicePtr(storage.as_ptr().cast()),
                    DataType::Int32,
                    &first_shape,
                    &first_strides,
                    cpu,
                )
                .with_byte_offset(base * size_of::<i32>()),
                TensorView::new(
                    DevicePtr(second.as_ptr().cast()),
                    DataType::Int32,
                    &second_shape,
                    &second_strides,
                    cpu,
                ),
            ];
            let output = TensorMut::new(
                DevicePtrMut(got.as_mut_ptr().cast()),
                DataType::Int32,
                &out_shape,
                &out_strides,
                cpu,
            );
            // SAFETY: every view addresses live, disjoint vectors.
            unsafe { copy_concat(axis, &inputs, &mut [output]) }.unwrap();
            let mut expected = Vec::with_capacity(got.len());
            for a in 0..out_shape[0] {
                for b in 0..out_shape[1] {
                    for c in 0..out_shape[2] {
                        let mut index = [a, b, c];
                        expected.push(if index[ax] < first_shape[ax] {
                            read(base, &first_strides, &index)
                        } else {
                            index[ax] -= first_shape[ax];
                            second[index
                                .iter()
                                .zip(&second_strides)
                                .map(|(&i, &s)| i * s as usize)
                                .sum::<usize>()]
                        });
                    }
                }
            }
            assert_eq!(
                got, expected,
                "axis {axis} {first_shape:?} {first_strides:?}"
            );
        }
    }

    #[test]
    fn concat_rejects_bad_views_and_scalar_inputs_before_writing() {
        let cpu = DeviceId::cpu();
        let input = [7_i32, 8];
        let mut storage = [-99_i32; 4];
        let mut output = || {
            TensorMut::new(
                DevicePtrMut(storage.as_mut_ptr().cast()),
                DataType::Int32,
                &[4],
                &[1],
                cpu,
            )
        };
        let valid = TensorView::new(
            DevicePtr(input.as_ptr().cast()),
            DataType::Int32,
            &[2],
            &[1],
            cpu,
        );
        let wrong_strides = TensorView::new(
            DevicePtr(input.as_ptr().cast()),
            DataType::Int32,
            &[2],
            &[],
            cpu,
        );
        let scalar = TensorView::new(
            DevicePtr(input.as_ptr().cast()),
            DataType::Int32,
            &[],
            &[],
            cpu,
        );
        for (inputs, expected) in [
            ([valid, wrong_strides], "invalid input 1 view"),
            (
                [TensorView::absent(DataType::Int32), valid],
                "input 0 is absent",
            ),
            (
                [valid, TensorView::absent(DataType::Int32)],
                "input 1 is absent",
            ),
            ([scalar, valid], "reshape it to rank 1 or higher"),
        ] {
            // SAFETY: all views that pass layout/admission checks have
            // live Host storage. The rejected views are never accessed.
            let error = unsafe { copy_concat(0, &inputs, &mut [output()]) }.unwrap_err();
            let message = error.to_string();
            assert!(message.contains(expected), "{message}");
        }
        assert_eq!(storage, [-99; 4]);
    }
}
