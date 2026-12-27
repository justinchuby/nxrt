//! Host byte movement for a tensor expanded to an already resolved shape.

use nxrt_ir::compute_contiguous_strides;

use crate::{EpError, Result, TensorMut, TensorView};

use super::host::{
    checked_dense_byte_len, elem_offset, elem_size, next_index, to_dense_bytes,
    validate_host_output, write_dense_bytes,
};

/// Compose a read-only broadcast with existing element strides. A
/// materialized copy uses the same geometry over its dense snapshot.
pub fn expanded_strides(
    source: &[usize],
    input_steps: &[i64],
    out_shape: &[usize],
) -> Result<Vec<i64>> {
    if source.len() != input_steps.len() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Expand: shape {source:?} and strides {input_steps:?} have different ranks, supply one stride per axis"
            ),
        });
    }
    let incompatible = || {
        EpError::KernelFailed(format!(
            "Expand: input shape {source:?} not broadcastable to {out_shape:?}"
        ))
    };
    let lead = out_shape
        .len()
        .checked_sub(source.len())
        .ok_or_else(incompatible)?;

    let mut steps = vec![0; out_shape.len()];
    for ((&src, &dst), (&step, out_step)) in source
        .iter()
        .zip(&out_shape[lead..])
        .zip(input_steps.iter().zip(&mut steps[lead..]))
    {
        if src == dst {
            *out_step = step;
        } else if src != 1 {
            return Err(incompatible());
        }
    }
    Ok(steps)
}

/// Broadcast one fixed-width Host view into a caller-provided output.
///
/// The output carries the resolved broadcast shape. Overlapping or strided
/// input is snapshotted before writes. Dense disjoint buffers copy in runs
/// along the longest preserved contiguous suffix.
///
/// # Safety
/// If validation succeeds and data are accessed, each view must have live
/// Host backing covering all of its strided element addresses. The input
/// elements must be initialized and readable, the output elements writable,
/// and no concurrent access may conflict with the copy. The views themselves
/// may overlap. Rejected and empty views are never dereferenced.
pub unsafe fn copy_expanded(input: &TensorView<'_>, output: &mut TensorMut<'_>) -> Result<()> {
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Expand: input is on non-host-accessible device {:?}; transfer it to Host before expanding",
                input.device
            ),
        });
    }

    input.validate()?;
    validate_host_output("Expand", output)?;
    if input.dtype != output.dtype {
        return Err(EpError::KernelFailed(format!(
            "Expand: output dtype {:?} must match input dtype {:?}",
            output.dtype, input.dtype
        )));
    }
    let width = elem_size(input.dtype)?;
    let out_shape = output.shape;
    let input_steps = compute_contiguous_strides(input.shape)?;
    let steps = expanded_strides(input.shape, &input_steps, out_shape)?;
    if out_shape.contains(&0) {
        return Ok(());
    }

    let (_, in_bytes) = checked_dense_byte_len(input.shape, width)?;
    let (_, out_bytes) = checked_dense_byte_len(out_shape, width)?;
    let contiguous = output.is_contiguous();
    let src = input.data_ptr::<u8>();
    let dst = output.data_ptr_mut::<u8>();
    let borrowed = input.is_contiguous()
        && contiguous
        && src
            .addr()
            .checked_add(in_bytes)
            .zip(dst.addr().checked_add(out_bytes))
            .is_some_and(|(src_end, dst_end)| src_end <= dst.addr() || dst_end <= src.addr());
    let owned;
    let source = if borrowed {
        // SAFETY: the validated Host input spans in_bytes; the checked address
        // ranges are disjoint, so writes cannot alias this slice.
        unsafe { std::slice::from_raw_parts(src, in_bytes) }
    } else {
        owned = to_dense_bytes(input)?;
        &owned
    };

    // Trailing broadcast axes become a per-element repeat count, so an
    // innermost broadcast (e.g. [B, G, 1] -> [B, G, S]) fills each source
    // element `repeat` times instead of issuing one copy per output element.
    let mut inner = out_shape.len();
    let mut repeat = 1usize;
    while inner != 0 && steps[inner - 1] == 0 {
        inner -= 1;
        repeat *= out_shape[inner];
    }
    let mut outer = inner;
    let mut run = 1usize;
    while outer != 0 && steps[outer - 1] == run as i64 {
        outer -= 1;
        run *= out_shape[outer];
    }
    let run_bytes = run * width;
    let fill = |dst: *mut u8| {
        let mut index = vec![0; outer];
        let mut written = 0;
        loop {
            let offset = elem_offset(&steps[..outer], &index) as usize * width;
            // SAFETY: offsets visit valid broadcast coordinates and whole
            // contiguous runs. Source and destination are disjoint, and the
            // caller supplies the proven dense destination or owned scratch.
            unsafe {
                if repeat == 1 {
                    std::ptr::copy_nonoverlapping(
                        source.as_ptr().add(offset),
                        dst.add(written),
                        run_bytes,
                    );
                } else {
                    for element in 0..run {
                        replicate_element(
                            source.as_ptr().add(offset + element * width),
                            dst.add(written + element * repeat * width),
                            width,
                            repeat,
                        );
                    }
                }
            }
            written += run_bytes * repeat;
            if outer == 0 || !next_index(&out_shape[..outer], &mut index) {
                break;
            }
        }
    };
    if contiguous {
        fill(dst);
        Ok(())
    } else {
        let mut scratch = Vec::new();
        scratch.try_reserve_exact(out_bytes).map_err(|error| {
            EpError::KernelFailed(format!(
                "Expand: cannot stage {out_bytes} Host bytes for strided output {out_shape:?}: {error}; reduce the output shape"
            ))
        })?;
        scratch.resize(out_bytes, 0);
        fill(scratch.as_mut_ptr());
        write_dense_bytes(output, &scratch)
    }
}

/// Write the `width`-byte element at `src` to `count` consecutive slots at `dst`.
///
/// # Safety
/// `src` must be readable for `width` bytes, `dst` writable for
/// `width * count` bytes, and the two ranges must not overlap.
unsafe fn replicate_element(src: *const u8, dst: *mut u8, width: usize, count: usize) {
    unsafe fn fill<const N: usize>(src: *const u8, dst: *mut u8, count: usize) {
        // SAFETY: [u8; N] has alignment 1; the caller proves both extents.
        // Raw writes never read or reference possibly uninitialized output.
        unsafe {
            let value = std::ptr::read(src.cast::<[u8; N]>());
            let dst = dst.cast::<[u8; N]>();
            for slot in 0..count {
                dst.add(slot).write(value);
            }
        }
    }
    // SAFETY: forwarded caller contract.
    unsafe {
        match width {
            1 => std::ptr::write_bytes(dst, *src, count),
            2 => fill::<2>(src, dst, count),
            4 => fill::<4>(src, dst, count),
            8 => fill::<8>(src, dst, count),
            16 => fill::<16>(src, dst, count),
            _ => {
                let total = width * count;
                std::ptr::copy_nonoverlapping(src, dst, width.min(total));
                let mut filled = width.min(total);
                while filled < total {
                    let chunk = filled.min(total - filled);
                    std::ptr::copy_nonoverlapping(dst, dst.add(filled), chunk);
                    filled += chunk;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceId, DevicePtr, DevicePtrMut};
    use nxrt_ir::DataType;

    #[test]
    fn expanded_strides_validate_input_and_preserve_non_dense_axes() {
        assert_eq!(
            expanded_strides(&[3, 1, 2], &[-8, 19, 3], &[5, 3, 4, 2]).unwrap(),
            [0, -8, 0, 3]
        );
        assert_eq!(expanded_strides(&[], &[], &[4, 0]).unwrap(), [0, 0]);
        assert!(expanded_strides(&[3], &[], &[3]).is_err());
        assert!(expanded_strides(&[3], &[1], &[1]).is_err());
        assert!(expanded_strides(&[1, 1], &[0, 0], &[1]).is_err());
    }

    #[test]
    fn trailing_broadcast_repeats_match_reference_for_every_width() {
        let cases: [(&[usize], &[usize]); 5] = [
            (&[3, 1, 2, 1], &[3, 4, 2, 5]),
            (&[2, 3, 1], &[2, 3, 4]),
            (&[1], &[3, 2]),
            (&[1, 3], &[2, 3]),
            (&[2, 1, 1], &[2, 3, 1]),
        ];
        for dtype in [
            DataType::Uint8,
            DataType::Float16,
            DataType::Float32,
            DataType::Int64,
            DataType::Complex128,
        ] {
            let width = elem_size(dtype).unwrap();
            for (in_shape, out_shape) in cases {
                let in_elems: usize = in_shape.iter().product();
                let out_elems: usize = out_shape.iter().product();
                let source: Vec<u8> = (0..in_elems * width).map(|i| (i * 7 + 3) as u8).collect();
                let mut got = vec![0xAAu8; out_elems * width];
                let in_strides: Vec<i64> = compute_contiguous_strides(in_shape).unwrap();
                let out_strides: Vec<i64> = compute_contiguous_strides(out_shape).unwrap();
                let input = TensorView::new(
                    DevicePtr(source.as_ptr().cast()),
                    dtype,
                    in_shape,
                    &in_strides,
                    DeviceId::cpu(),
                );
                let mut output = TensorMut::new(
                    DevicePtrMut(got.as_mut_ptr().cast()),
                    dtype,
                    out_shape,
                    &out_strides,
                    DeviceId::cpu(),
                );
                // SAFETY: both views cover their live, disjoint vectors.
                unsafe { copy_expanded(&input, &mut output) }.unwrap();
                let lead = out_shape.len() - in_shape.len();
                let mut expected = Vec::with_capacity(got.len());
                for flat in 0..out_elems {
                    let mut rest = flat;
                    let mut src = 0usize;
                    for axis in (0..out_shape.len()).rev() {
                        let coord = rest % out_shape[axis];
                        rest /= out_shape[axis];
                        if axis >= lead && in_shape[axis - lead] != 1 {
                            src += coord * in_strides[axis - lead] as usize;
                        }
                    }
                    expected.extend_from_slice(&source[src * width..(src + 1) * width]);
                }
                assert_eq!(got, expected, "{dtype:?} {in_shape:?} -> {out_shape:?}");
            }
        }
    }

    #[test]
    fn trailing_broadcast_writes_uninit_dense_and_strided_outputs() {
        let source = [1_i32, 2, 3];
        let input = TensorView::new(
            DevicePtr(source.as_ptr().cast()),
            DataType::Int32,
            &[3, 1],
            &[1, 1],
            DeviceId::cpu(),
        );

        let mut dense = [std::mem::MaybeUninit::<i32>::uninit(); 6];
        let mut output = TensorMut::new(
            DevicePtrMut(dense.as_mut_ptr().cast()),
            DataType::Int32,
            &[3, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        // SAFETY: both views cover live, disjoint arrays; output is writable.
        unsafe { copy_expanded(&input, &mut output) }.unwrap();
        // SAFETY: the copy initialized every dense output element.
        let dense = dense.map(|value| unsafe { value.assume_init() });
        assert_eq!(dense, [1, 1, 2, 2, 3, 3]);

        let mut strided = [-7_i32; 9];
        let mut output = TensorMut::new(
            DevicePtrMut(strided.as_mut_ptr().cast()),
            DataType::Int32,
            &[3, 2],
            &[3, 1],
            DeviceId::cpu(),
        );
        // SAFETY: both views cover live, disjoint arrays.
        unsafe { copy_expanded(&input, &mut output) }.unwrap();
        assert_eq!(strided, [1, 1, -7, 2, 2, -7, 3, 3, -7]);
    }

    #[test]
    fn expand_overlap_snapshots_source_before_writing() {
        let mut dense = [11_i32, 22, -1, -1, -1];
        let raw = dense.as_mut_ptr();
        let input = TensorView::new(
            DevicePtr(raw.cast()),
            DataType::Int32,
            &[1, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        let mut output = TensorMut::new(
            DevicePtrMut(raw.wrapping_add(1).cast()),
            DataType::Int32,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        // SAFETY: Both ranges lie in the live array and only this call accesses
        // it. Writing the first output overlaps a source lane needed later.
        unsafe { copy_expanded(&input, &mut output) }.unwrap();
        assert_eq!(dense, [11, 11, 22, 11, 22]);

        let mut backing = [11_i32, -1, 22, -1, -1, -1, -1];
        let raw = backing.as_mut_ptr();
        let input = TensorView::new(
            DevicePtr(raw.cast()),
            DataType::Int32,
            &[1, 2],
            &[4, 2],
            DeviceId::cpu(),
        );
        let mut output = TensorMut::new(
            DevicePtrMut(raw.wrapping_add(1).cast()),
            DataType::Int32,
            &[2, 2],
            &[4, 1],
            DeviceId::cpu(),
        );
        // SAFETY: All strided element addresses are within the live stack
        // array. The source is initialized, and only this call accesses it.
        unsafe { copy_expanded(&input, &mut output) }.unwrap();
        assert_eq!(backing, [11, 11, 22, -1, -1, 11, 22]);
    }
}
