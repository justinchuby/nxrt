use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};

use half::f16;
use objc2::Message;
use objc2::rc::Retained;
use objc2_io_surface::IOSurface;

use crate::io_surface::SurfaceLock;
use crate::tensor_data::{LockedSlice, LockedSliceMut, TensorDataError, TensorElement, TensorSpec};
use crate::{DataType, logical_shape};

#[derive(Clone)]
pub struct TensorData {
    surface: Retained<IOSurface>,
    spec: TensorSpec,
}

impl TensorData {
    pub fn from_slice<T: TensorElement, const RANK: usize>(
        data: &[T],
        shape: [usize; RANK],
    ) -> Result<Self, TensorDataError> {
        let tensor = Self::with_type(shape, T::DATA_TYPE)?;
        tensor.write(data)?;
        Ok(tensor)
    }
    pub fn write<T: TensorElement>(&self, data: &[T]) -> Result<(), TensorDataError> {
        self.expect_data_type(T::DATA_TYPE)?;
        self.expect_length(data.len())?;
        self.write_bytes(bytemuck::cast_slice(data))
    }
    pub fn read<T: TensorElement>(&self) -> Result<Box<[T]>, TensorDataError> {
        self.expect_data_type(T::DATA_TYPE)?;
        self.read_bytes()?
            .chunks(T::DATA_TYPE.byte_width())
            .map(bytemuck::checked::try_pod_read_unaligned)
            .collect::<Result<_, _>>()
            .map_err(|_| TensorDataError::InvalidBitPattern)
    }

    pub fn with_type<const RANK: usize>(
        shape: [usize; RANK],
        dtype: DataType,
    ) -> Result<Self, TensorDataError> {
        TensorSpec::new("", logical_shape(&shape), dtype)?.allocate()
    }
    /// # Safety
    ///
    /// Same requirements as [`Self::from_layout`].
    pub unsafe fn from_surface<const RANK: usize>(
        surface: Retained<IOSurface>,
        shape: [usize; RANK],
        dtype: DataType,
    ) -> Result<Self, TensorDataError> {
        unsafe { Self::from_layout(surface, TensorSpec::new("", logical_shape(&shape), dtype)?) }
    }
    /// # Safety
    ///
    /// Synchronize external CPU/GPU/device access with this crate. Keep the allocation
    /// large enough for `spec`, and initialize every element before reading it.
    pub unsafe fn from_layout(
        surface: Retained<IOSurface>,
        spec: TensorSpec,
    ) -> Result<Self, TensorDataError> {
        let available = surface.allocationSize() as usize;
        if spec.allocation_size() > available {
            return Err(TensorDataError::AllocationTooSmall {
                required: spec.allocation_size(),
                available,
            });
        }
        if !(surface.baseAddress().as_ptr() as usize).is_multiple_of(spec.data_type().byte_width())
        {
            return Err(TensorDataError::Misaligned(spec.data_type()));
        }
        Ok(Self { surface, spec })
    }
    /// Views the same surface using `spec`, without copying.
    ///
    /// # Safety
    ///
    /// Same requirements as [`Self::from_layout`].
    pub unsafe fn view_as(&self, spec: &TensorSpec) -> Result<Self, TensorDataError> {
        unsafe { Self::from_layout(self.surface.retain(), spec.clone()) }
    }
    pub fn copy_from_f32(&self, data: &[f32]) -> Result<(), TensorDataError> {
        self.expect_length(data.len())?;
        match self.data_type() {
            DataType::Float32 if self.spec.is_contiguous() => {
                self.as_f32_slice_mut()?.copy_from_slice(data);
                Ok(())
            }
            DataType::Float32 => self.write(data),
            DataType::Float16 => {
                let data: Box<[_]> = data.iter().copied().map(f16::from_f32).collect();
                self.write(&data)
            }
            dtype => Err(TensorDataError::NotFloatingPoint(dtype)),
        }
    }
    /// Convert one dense source element per logical FP32 lane, skipping
    /// surface padding. The conversion runs under the surface write lease.
    pub fn write_f32_from<T>(
        &self,
        data: &[T],
        convert: impl Fn(&T) -> f32,
    ) -> Result<(), TensorDataError> {
        self.write_converted(data, convert)
    }

    /// Convert one element per UInt16 index directly into its surface lane.
    /// Calls are in dense logical order, including across padded rows.
    pub fn write_u16_from<T>(
        &self,
        data: &[T],
        convert: impl FnMut(&T) -> u16,
    ) -> Result<(), TensorDataError> {
        self.write_converted(data, convert)
    }

    fn write_converted<T, U: TensorElement>(
        &self,
        data: &[T],
        mut convert: impl FnMut(&T) -> U,
    ) -> Result<(), TensorDataError> {
        self.expect_data_type(U::DATA_TYPE)?;
        self.expect_length(data.len())?;
        let lock = SurfaceLock::new(&self.surface, true)?;
        let base = lock.base_address();
        self.spec.for_each_run(|dense, surface, len| {
            let start = dense / size_of::<U>();
            let count = len / size_of::<U>();
            for (i, item) in data[start..start + count].iter().enumerate() {
                let value = convert(item);
                // SAFETY: from_layout checked the extent and the exclusive
                // lease covers this run. Each store stays within len bytes.
                unsafe {
                    base.add(surface + i * size_of::<U>())
                        .cast::<U>()
                        .write_unaligned(value)
                };
            }
        });
        Ok(lock.unlock()?)
    }

    pub fn write_bytes(&self, data: &[u8]) -> Result<(), TensorDataError> {
        self.expect_byte_length(data.len())?;
        let lock = SurfaceLock::new(&self.surface, true)?;
        let base = lock.base_address();
        self.spec.for_each_run(|dense, surface, len| {
            // SAFETY: from_layout checks the full strided extent. The write
            // lease excludes aliases and the input has the exact dense size.
            unsafe { ptr::copy_nonoverlapping(data.as_ptr().add(dense), base.add(surface), len) };
        });
        Ok(lock.unlock()?)
    }

    /// Fill one dense destination directly, including uninitialized Host
    /// output storage. Only a successful read exposes initialized bytes.
    pub fn read_bytes_into<'a>(
        &self,
        dst: &'a mut [MaybeUninit<u8>],
    ) -> Result<&'a mut [u8], TensorDataError> {
        self.expect_byte_length(dst.len())?;
        let lock = SurfaceLock::new(&self.surface, false)?;
        let base = lock.base_address();
        self.spec.for_each_run(|dense, surface, len| {
            // SAFETY: the read lease protects initialized logical bytes
            // within the checked surface extent. Runs partition the exact
            // destination and never read surface padding.
            unsafe {
                ptr::copy_nonoverlapping(base.add(surface), dst.as_mut_ptr().add(dense).cast(), len)
            };
        });
        lock.unlock()?;
        // SAFETY: the complete logical payload was copied under the lock.
        Ok(unsafe { dst.assume_init_mut() })
    }

    pub fn read_bytes(&self) -> Result<Box<[u8]>, TensorDataError> {
        let size = self.data_type().byte_width();
        let mut bytes = Box::new_uninit_slice(self.spec.element_count() * size);
        self.read_bytes_into(&mut bytes)?;
        // SAFETY: read_bytes_into succeeded for this entire allocation.
        Ok(unsafe { bytes.assume_init() })
    }
    pub fn as_f32_slice(&self) -> Result<LockedSlice<'_>, TensorDataError> {
        self.try_into()
    }
    pub fn as_f32_slice_mut(&self) -> Result<LockedSliceMut<'_>, TensorDataError> {
        self.try_into()
    }
    pub fn read_f32(&self) -> Result<Box<[f32]>, TensorDataError> {
        match self.data_type() {
            DataType::Float32 if self.spec.is_contiguous() => {
                Ok(self.as_f32_slice()?.to_vec().into())
            }
            DataType::Float32 => self.read(),
            DataType::Float16 => Ok(self
                .read::<f16>()?
                .iter()
                .map(|value| value.to_f32())
                .collect()),
            dtype => Err(TensorDataError::NotFloatingPoint(dtype)),
        }
    }
    pub fn shape(&self) -> &[usize] {
        self.spec.shape()
    }
    pub fn data_type(&self) -> DataType {
        self.spec.data_type()
    }
    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }
    pub fn surface(&self) -> &IOSurface {
        &self.surface
    }
    pub fn allocation_size(&self) -> usize {
        self.surface.allocationSize() as usize
    }
    /// Pointer valid while `self` lives; access must be synchronized.
    pub fn base_address(&self) -> NonNull<c_void> {
        self.surface.baseAddress()
    }
    pub fn row_stride_bytes(&self) -> usize {
        self.spec.strides()[2]
    }

    fn expect_data_type(&self, actual: DataType) -> Result<(), TensorDataError> {
        if actual == self.data_type() {
            Ok(())
        } else {
            Err(TensorDataError::DataTypeMismatch {
                expected: self.data_type(),
                actual,
            })
        }
    }
    fn expect_length(&self, actual: usize) -> Result<(), TensorDataError> {
        if actual == self.spec.element_count() {
            Ok(())
        } else {
            Err(TensorDataError::LengthMismatch {
                expected: self.spec.element_count(),
                actual,
            })
        }
    }
    fn expect_byte_length(&self, actual: usize) -> Result<(), TensorDataError> {
        let expected = self.spec.element_count() * self.data_type().byte_width();
        if actual == expected {
            Ok(())
        } else {
            Err(TensorDataError::ByteLengthMismatch { expected, actual })
        }
    }
}
