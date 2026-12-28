use objc2_io_surface::IOSurface;

use crate::io_surface::IOSurfaceExt;
use crate::tensor_data::{TensorData, TensorDataError};
use crate::{DataType, padded_shape, row_strides};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    name: String,
    shape: Box<[usize]>,
    dtype: DataType,
    strides: [usize; 4],
    bytes: usize,
}

impl TensorSpec {
    pub fn new(
        name: impl Into<String>,
        shape: &[usize],
        dtype: DataType,
    ) -> Result<Self, TensorDataError> {
        let physical = checked_shape(shape)?;
        let (strides, bytes) = checked_row_layout(&physical, dtype, physical[3])?;
        Ok(Self {
            name: name.into(),
            shape: shape.into(),
            dtype,
            strides,
            bytes,
        })
    }

    pub fn with_layout(
        mut self,
        strides: [usize; 4],
        bytes: usize,
    ) -> Result<Self, TensorDataError> {
        let shape = checked_shape(&self.shape)?;
        if strides[3] != self.dtype.byte_width() {
            return Err(TensorDataError::InvalidStrides(strides));
        }
        let mut extent = self.dtype.byte_width();
        for axis in (0..4).rev() {
            if shape[axis] > 1 && strides[axis] < extent {
                return Err(TensorDataError::InvalidStrides(strides));
            }
            extent = (shape[axis] - 1)
                .checked_mul(strides[axis])
                .and_then(|n| n.checked_add(extent))
                .ok_or(TensorDataError::InvalidStrides(strides))?;
        }
        if bytes < extent || bytes > isize::MAX as usize {
            return Err(TensorDataError::AllocationTooSmall {
                required: extent,
                available: bytes,
            });
        }
        self.strides = strides;
        self.bytes = bytes;
        Ok(self)
    }

    /// Sets the distance between row starts, in elements.
    pub fn with_row_stride(self, row_stride: usize) -> Result<Self, TensorDataError> {
        let physical = checked_shape(&self.shape)?;
        let (strides, bytes) = checked_row_layout(&physical, self.dtype, row_stride)?;
        self.with_layout(strides, bytes)
    }

    pub fn with_shape(mut self, shape: &[usize]) -> Result<Self, TensorDataError> {
        if checked_shape(shape)? != checked_shape(&self.shape)? {
            return Err(TensorDataError::ShapeMismatch {
                expected: self.shape,
                actual: shape.into(),
            });
        }
        self.shape = shape.into();
        Ok(self)
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn data_type(&self) -> DataType {
        self.dtype
    }
    pub fn strides(&self) -> &[usize; 4] {
        &self.strides
    }
    pub fn allocation_size(&self) -> usize {
        self.bytes
    }
    /// Bytes requested from IOSurface by `allocate`, including the binding's
    /// minimum. The OS may round up. Charge the returned allocation as well.
    pub fn requested_surface_bytes(&self) -> usize {
        self.bytes.max(16384)
    }
    /// Page capacity for a one-row IOSurface. Check the returned allocation
    /// independently. Property alignment alone omits the final partial page.
    pub fn surface_page_bytes(&self) -> usize {
        // TensorSpec construction bounds the requested size by isize::MAX.
        objc2_foundation::NSRoundUpToMultipleOfPageSize(self.requested_surface_bytes())
    }
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_contiguous(&self) -> bool {
        self.copy_layout().0 == [1; 3]
    }

    // All constructors validate positive dimensions, a dense innermost
    // axis, non-overlapping strides and the maximum addressable extent.
    // Fold the contiguous suffix once, ignoring arbitrary singleton strides.
    fn copy_layout(&self) -> ([usize; 3], usize) {
        let [n, c, h, w] = padded_shape(&self.shape).expect("validated TensorSpec");
        let mut counts = [n, c, h];
        let mut bytes = w * self.dtype.byte_width();
        for axis in (0..3).rev() {
            if counts[axis] > 1 && self.strides[axis] != bytes {
                break;
            }
            bytes *= counts[axis];
            counts[axis] = 1;
        }
        (counts, bytes)
    }

    /// Visit (dense offset, surface offset, length) in logical order.
    /// Padding between rows, planes or batches is never part of a run.
    pub(super) fn for_each_run(&self, mut visit: impl FnMut(usize, usize, usize)) {
        let ([batches, channels, rows], bytes) = self.copy_layout();
        let [batch, channel, row, _] = self.strides;
        let mut dense = 0;
        for n in 0..batches {
            for c in 0..channels {
                let plane = n * batch + c * channel;
                for h in 0..rows {
                    visit(dense, plane + h * row, bytes);
                    dense += bytes;
                }
            }
        }
        debug_assert_eq!(dense, self.element_count() * self.dtype.byte_width());
    }
    pub fn byte_offset(&self, index: usize) -> Result<usize, TensorDataError> {
        let count = self.element_count();
        if index >= count {
            return Err(TensorDataError::IndexOutOfRange { index, count });
        }
        let shape = checked_shape(&self.shape)?;
        let mut index = index;
        let mut offset = 0;
        for axis in (0..4).rev() {
            offset += (index % shape[axis]) * self.strides[axis];
            index /= shape[axis];
        }
        Ok(offset)
    }
    pub fn validate(&self, data: &TensorData) -> Result<(), TensorDataError> {
        let shape = checked_shape(self.shape())?;
        if checked_shape(data.shape())? != shape
            || data.data_type() != self.data_type()
            || (0..4)
                .any(|axis| shape[axis] > 1 && data.spec().strides()[axis] != self.strides()[axis])
            || (data.surface().allocationSize() as usize) < self.allocation_size()
        {
            return Err(TensorDataError::LayoutMismatch {
                expected: Box::new(self.clone()),
                actual: Box::new(data.spec().clone()),
                allocation: data.surface().allocationSize() as usize,
            });
        }
        Ok(())
    }
    pub fn allocate(&self) -> Result<TensorData, TensorDataError> {
        unsafe {
            TensorData::from_layout(
                IOSurface::with_byte_count(self.requested_surface_bytes())?,
                self.clone(),
            )
        }
    }
}

fn checked_row_layout(
    shape: &[usize; 4],
    dtype: DataType,
    row_stride: usize,
) -> Result<([usize; 4], usize), TensorDataError> {
    let element_strides = row_strides(shape, row_stride).ok_or(TensorDataError::LayoutOverflow)?;
    let byte_width = dtype.byte_width();
    let mut strides = [0; 4];
    for (stride, element_stride) in strides.iter_mut().zip(element_strides) {
        *stride = element_stride
            .checked_mul(byte_width)
            .ok_or(TensorDataError::LayoutOverflow)?;
    }
    let bytes = strides[0]
        .checked_mul(shape[0])
        .ok_or(TensorDataError::LayoutOverflow)?;
    Ok((strides, bytes))
}

fn checked_shape(shape: &[usize]) -> Result<[usize; 4], TensorDataError> {
    padded_shape(shape).ok_or_else(|| TensorDataError::InvalidShape(shape.into()))
}
