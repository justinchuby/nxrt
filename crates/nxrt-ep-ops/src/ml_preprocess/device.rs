//! Shared argument encoding and tensor bindings for CUDA/HIP ML preprocessing.

use nxrt_ep_api::{Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId};

use super::{Imputation, IntegerThreshold, Norm, Operation, integer_threshold};

pub const SOURCE: &str = include_str!("preprocess.h");

pub struct Geometry {
    pub elements: u64,
    pub features: u64,
    pub work_items: u64,
    pub dtype: u32,
}

impl Operation {
    pub fn device_parameters(&self) -> Vec<u8> {
        let bits = |value: f32| u64::from(value.to_bits());
        let words = match self {
            Self::Binarizer(threshold) => {
                let mut words = vec![0, bits(*threshold)];
                for dtype in [DataType::Int32, DataType::Int64] {
                    words.extend(match integer_threshold(*threshold, dtype) {
                        IntegerThreshold::GreaterThan(bound) => [0, bound as u64],
                        IntegerThreshold::Always => [1, 0],
                        IntegerThreshold::Never => [2, 0],
                    });
                }
                words
            }
            Self::Normalizer(kind) => vec![match kind {
                Norm::Max => 1,
                Norm::L1 => 2,
                Norm::L2 => 3,
            }],
            Self::Scaler { offset, scale } => [4, offset.len() as u64, scale.len() as u64]
                .into_iter()
                .chain(offset.iter().chain(scale).copied().map(bits))
                .collect(),
            Self::Imputer(Imputation::Float { sentinel, values }) => {
                [5, bits(*sentinel), values.len() as u64]
                    .into_iter()
                    .chain(values.iter().copied().map(bits))
                    .collect()
            }
            Self::Imputer(Imputation::Integer { sentinel, values }) => {
                [6, *sentinel as u64, values.len() as u64]
                    .into_iter()
                    .chain(values.iter().map(|&value| value as u64))
                    .collect()
            }
        };
        words.into_iter().flat_map(u64::to_le_bytes).collect()
    }

    pub fn device_geometry(
        &self,
        input: &TensorView<'_>,
        output: &mut TensorMut<'_>,
        device: DeviceId,
    ) -> Result<Geometry> {
        let features = input.shape.last().copied().unwrap_or(1);
        self.validate(input.dtype, input.shape.len(), Some(features))?;
        let elements = crate::dense_device::validate_unary(
            self.name(),
            input,
            output,
            device,
            input.dtype,
            self.output_dtype(input.dtype),
        )? as u64;
        let work_items = if elements != 0 && matches!(self, Self::Normalizer(_)) {
            elements / features as u64
        } else {
            elements
        };
        Ok(Geometry {
            elements,
            features: features as u64,
            work_items,
            dtype: input.dtype.to_onnx() as u32,
        })
    }
}
