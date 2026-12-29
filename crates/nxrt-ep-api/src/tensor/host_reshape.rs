//! Host byte copies for operations that change the shape but not element order.

use nxrt_ir::{ViewElementRange, checked_numel};

use crate::{EpError, Result, TensorMut, TensorView};

use super::host::{checked_dense_byte_len, elem_size, to_dense_bytes, write_dense_bytes};

/// Copy elements in logical order, preserving their storage bits.
///
/// The output carries the resolved shape. Contiguous aliases need no copy
/// when they have the same origin; strided overlap is staged before writes.
/// Packed types need contiguous views.
///
/// # Safety
/// If bytes are accessed, the effective pointers must have provenance for
/// their addressed bytes within live Host allocations. Input bytes must be
/// initialized; output bytes must be writable but need not be initialized.
/// The views may overlap, but no other access may conflict with the copy.
pub unsafe fn copy_shape_only(
    op: &str,
    input: &TensorView<'_>,
    output: &mut TensorMut<'_>,
) -> Result<()> {
    if input.dtype != output.dtype {
        return Err(EpError::KernelFailed(format!(
            "{op}: output dtype {:?} must match input dtype {:?}",
            output.dtype, input.dtype
        )));
    }
    input.validate()?;
    output.validate()?;
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: input tensor is on non-host device {:?}; transfer it to CPU first",
                input.device
            ),
        });
    }
    if !output.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: output tensor is on non-host device {:?}; allocate the output on CPU",
                output.device
            ),
        });
    }
    let elements = |shape: &[usize]| {
        checked_numel(shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: element count overflows for shape {shape:?}; reduce the dimensions"
            ))
        })
    };
    let len = elements(input.shape)?;
    if len != elements(output.shape)? {
        return Err(EpError::KernelFailed(format!(
            "{op}: input shape {:?} and output shape {:?} must have the same element count",
            input.shape, output.shape
        )));
    }
    if input.dtype.is_sub_byte() {
        if len == 0 {
            return Ok(());
        }
        if !input.is_contiguous() || !output.is_contiguous() {
            return Err(EpError::KernelFailed(format!(
                "{op}: packed {:?} storage requires contiguous input and output",
                input.dtype
            )));
        }
        let bytes = input.dtype.checked_storage_bytes(len).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: packed {:?} storage size overflows for {len} elements; reduce the dimensions",
                input.dtype
            ))
        })?;
        check_copy_extent(op, input.shape, bytes)?;
        let src = input.data_ptr::<u8>();
        let dst = output.data_ptr_mut::<u8>();
        if !std::ptr::eq(src, dst) {
            // SAFETY: the caller provides contiguous byte backing. The two
            // ranges may overlap, which ptr::copy supports.
            unsafe { std::ptr::copy(src, dst, bytes) };
        }
        return Ok(());
    }

    let width = elem_size(input.dtype)?;
    let (_, bytes) = checked_dense_byte_len(input.shape, width)?;
    check_copy_extent(op, input.shape, bytes)?;
    if bytes == 0 {
        return Ok(());
    }
    let src = input.data_ptr::<u8>();
    let dst = output.data_ptr_mut::<u8>();
    if input.is_contiguous() && output.is_contiguous() {
        if std::ptr::eq(src, dst) {
            return Ok(());
        }
        if ranges_disjoint(src.addr(), src.addr().checked_add(bytes), dst.addr(), bytes) {
            // SAFETY: supplied contiguous Host backing is proven disjoint.
            unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) };
        } else {
            // SAFETY: supplied contiguous Host backing can overlap.
            unsafe { std::ptr::copy(src, dst, bytes) };
        }
        return Ok(());
    }

    // For scalar gathers into dense storage, keep the specialized Host gather.
    if let (Some(mut from), Some(mut to)) = (
        Runs::new(input.shape, input.strides, width, src.addr()),
        Runs::new(output.shape, output.strides, width, dst.addr()),
    ) && (from.run > width || to.run < bytes)
        && (from.end <= to.start || to.end <= from.start)
    {
        // SAFETY: validated views describe the same logical byte count.
        // Each chunk stays inside a contiguous run on both sides. The
        // complete bounding ranges are disjoint, including negative strides.
        let mut remaining = bytes;
        while remaining != 0 {
            let count = from.left.min(to.left);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.offset(from.position()),
                    dst.offset(to.position()),
                    count,
                );
            }
            remaining -= count;
            if remaining != 0 {
                from.advance(count);
                to.advance(count);
            }
        }
        return Ok(());
    }
    write_dense_bytes(output, &to_dense_bytes(input)?)
}

// Follow each layout independently in logical order. A reshape may pair
// different ranks and row lengths. Only the non-dense prefix needs a cursor.
struct Runs<'a> {
    shape: &'a [usize],
    strides: &'a [i64],
    index: [usize; 16],
    width: usize,
    run: usize,
    left: usize,
    offset: isize,
    start: usize,
    end: usize,
}

impl<'a> Runs<'a> {
    fn new(shape: &'a [usize], strides: &'a [i64], width: usize, origin: usize) -> Option<Self> {
        let range = ViewElementRange::new(shape, strides).ok()??;
        let byte_offset = |n: i128| isize::try_from(n.checked_mul(width as i128)?).ok();
        let start = origin.checked_add_signed(byte_offset(range.minimum())?)?;
        let end = origin.checked_add_signed(byte_offset(range.maximum().checked_add(1)?)?)?;
        let mut rank = shape.len();
        let mut elements = 1usize;
        while rank > 0 {
            let axis = rank - 1;
            if shape[axis] != 1 && strides[axis] != elements as i64 {
                break;
            }
            elements *= shape[axis];
            rank -= 1;
        }
        let index = [0; 16];
        if rank > index.len() {
            return None;
        }
        let run = elements * width;
        Some(Self {
            shape: &shape[..rank],
            strides: &strides[..rank],
            index,
            width,
            run,
            left: run,
            offset: 0,
            start,
            end,
        })
    }

    fn position(&self) -> isize {
        self.offset + (self.run - self.left) as isize
    }

    fn advance(&mut self, n: usize) {
        self.left -= n;
        if self.left != 0 {
            return;
        }
        self.left = self.run;
        // Each intermediate offset is a valid row origin. Reset singleton
        // axes before multiplying by the byte width (their stride is unused).
        for axis in (0..self.shape.len()).rev() {
            let step = self.strides[axis] as isize;
            self.index[axis] += 1;
            if self.index[axis] < self.shape[axis] {
                self.offset += step * self.width as isize;
                break;
            }
            self.index[axis] = 0;
            self.offset -= (self.shape[axis] - 1) as isize * step * self.width as isize;
        }
    }
}

fn check_copy_extent(op: &str, shape: &[usize], bytes: usize) -> Result<()> {
    if bytes > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "{op}: shape {shape:?} needs {bytes} Host bytes, exceeding the addressable limit; reduce dimensions"
        )));
    }
    Ok(())
}

fn ranges_disjoint(src: usize, src_end: Option<usize>, dst: usize, bytes: usize) -> bool {
    src_end
        .zip(dst.checked_add(bytes))
        .is_some_and(|(src_end, dst_end)| src_end <= dst || dst_end <= src)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceId, DevicePtr, DevicePtrMut};
    use nxrt_ir::DataType;

    #[test]
    fn shape_only_copy_handles_strided_rows_and_shifted_overlap() {
        let cpu = DeviceId::cpu();
        let mut source = [1_i32, 2, -99, -99, 3, 4, -99];
        let mut destination = [-99_i32; 4];
        let ptr = source.as_mut_ptr();
        let input = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Int32,
            &[2, 2],
            &[4, 1],
            cpu,
        );
        let output = |ptr: *mut i32| {
            TensorMut::new(DevicePtrMut(ptr.cast()), DataType::Int32, &[4], &[1], cpu)
        };
        // SAFETY: disjoint live Host arrays cover the views.
        unsafe { copy_shape_only("Reshape", &input, &mut output(destination.as_mut_ptr())) }
            .unwrap();
        assert_eq!(destination, [1, 2, 3, 4]);

        let mut shifted = output(ptr).with_byte_offset(3 * size_of::<i32>());
        // SAFETY: both strided input and shifted output fit in source.
        unsafe { copy_shape_only("Reshape", &input, &mut shifted) }.unwrap();
        assert_eq!(source, [1, 2, -99, 1, 2, 3, 4]);

        let mut dense = [-99_i32, 1, 2, 3, 4, -99, -99];
        let ptr = dense.as_mut_ptr();
        let input = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Int32,
            &[2, 2],
            &[2, 1],
            cpu,
        )
        .with_byte_offset(size_of::<i32>());
        let mut shifted = output(ptr).with_byte_offset(2 * size_of::<i32>());
        // SAFETY: both contiguous views fit in the same live array.
        unsafe { copy_shape_only("Reshape", &input, &mut shifted) }.unwrap();
        assert_eq!(dense, [-99, 1, 1, 2, 3, 4, -99]);
    }

    #[test]
    fn splits_dense_suffixes_and_leaves_row_padding_untouched() -> Result<()> {
        let src = [1u8, 2, 3, 4, 5, 6, 99, 99, 99, 7, 8, 9, 10, 11, 12];
        let mut dst = [88u8; 18];
        let input = TensorView::new(
            DevicePtr(src.as_ptr().cast()),
            DataType::Uint8,
            &[2, 2, 3],
            &[9, 3, 1],
            DeviceId::cpu(),
        );
        let mut output = TensorMut::new(
            DevicePtrMut(dst.as_mut_ptr().cast()),
            DataType::Uint8,
            &[3, 4],
            &[6, 1],
            DeviceId::cpu(),
        )
        .with_byte_offset(1);
        // SAFETY: both arrays cover all logical rows including the shifted origin.
        unsafe { copy_shape_only("Reshape", &input, &mut output) }?;
        assert_eq!(
            dst,
            [
                88, 1, 2, 3, 4, 88, 88, 5, 6, 7, 8, 88, 88, 9, 10, 11, 12, 88
            ]
        );
        Ok(())
    }

    #[test]
    fn broadcast_into_reversed_rows_handles_unaligned_origins() -> Result<()> {
        let src = [99u8, 1, 2, 3, 4];
        let mut dst = [88u8; 12];
        let input = TensorView::new(
            DevicePtr(src.as_ptr().wrapping_add(1).cast()),
            DataType::Float16,
            &[2, 1, 2],
            &[0, i64::MAX, 1],
            DeviceId::cpu(),
        );
        let mut output = TensorMut::new(
            DevicePtrMut(dst.as_mut_ptr().wrapping_add(1).cast()),
            DataType::Float16,
            &[2, 2],
            &[-3, 1],
            DeviceId::cpu(),
        )
        .with_byte_offset(6);
        // SAFETY: byte copies touch only src[1..5] and dst[1..5], dst[7..11].
        unsafe { copy_shape_only("Reshape", &input, &mut output) }?;
        assert_eq!(dst, [88, 1, 2, 3, 4, 88, 88, 1, 2, 3, 4, 88]);
        Ok(())
    }
}
