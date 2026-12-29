use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::WeightDataType;
use crate::ir::IrError;

#[derive(Clone, PartialEq, Eq)]
pub struct WeightBlob {
    data: Arc<[u8]>,
    dtype: WeightDataType,
    elements: usize,
}

// Bucket candidates without streaming every large constant before MIL emission.
// Both graph deduplication and file offsets still require exact blob equality.
impl Hash for WeightBlob {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.dtype as u32).hash(state);
        self.elements.hash(state);
        let bytes = self.bytes();
        const WINDOW: usize = 64;
        const SAMPLES: usize = 8;
        if bytes.len() <= WINDOW * SAMPLES {
            bytes.hash(state);
        } else {
            let stride = (bytes.len() - WINDOW) / (SAMPLES - 1);
            for i in 0..SAMPLES - 1 {
                let start = i * stride;
                state.write(&bytes[start..start + WINDOW]);
            }
            state.write(&bytes[bytes.len() - WINDOW..]);
        }
    }
}

impl WeightBlob {
    pub fn from_bytes(
        data: impl Into<Arc<[u8]>>,
        elements: usize,
        dtype: WeightDataType,
    ) -> Result<Self, IrError> {
        let data = data.into();
        let expected = elements
            .checked_mul(dtype.bit_width())
            .ok_or(IrError::WeightSizeOverflow {
                elements,
                data_type: dtype,
            })?
            .div_ceil(8);
        if data.len() != expected {
            return Err(IrError::WeightLength {
                elements,
                data_type: dtype,
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            data,
            dtype,
            elements,
        })
    }
    pub fn from_f32(values: &[f32]) -> Result<Self, IrError> {
        if values
            .iter()
            .any(|&v| v.is_finite() && !half::f16::from_f32(v).is_finite())
        {
            return Err(IrError::InvalidValue("fp16"));
        }
        let values: Box<[_]> = values.iter().copied().map(half::f16::from_f32).collect();
        Ok(Self {
            data: bytemuck::cast_slice(&values).into(),
            dtype: WeightDataType::Float16,
            elements: values.len(),
        })
    }
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }
    pub fn data_type(&self) -> WeightDataType {
        self.dtype
    }
    pub fn element_count(&self) -> usize {
        self.elements
    }
}
