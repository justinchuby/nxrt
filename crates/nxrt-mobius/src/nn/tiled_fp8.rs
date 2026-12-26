//! Portable expansion of explicitly tiled FP8 weight scales.
use super::{invalid, read_parameter};
use crate::{
    Result,
    builder::{Input, OpBuilder, Parameter, Value},
};
use nxrt_ir::DataType;
use std::num::NonZeroUsize;

/// Original row-major FP8 matrix and one FP32 multiplier per complete 2-D tile.
pub struct TiledFp8Weight {
    weight: Parameter,
    scale: Parameter,
    matrix: [i64; 2],
    grid_view: [i64; 4],
}

impl TiledFp8Weight {
    /// `tile` is ordered `[weight_rows, weight_columns]`; the separate scale
    /// matrix uses those same axes, indexed by tile rather than element.
    pub fn new(weight: Parameter, scale: Parameter, tile: [NonZeroUsize; 2]) -> Result<Self> {
        weight.validate_geometry()?;
        scale.validate_geometry()?;
        let w = weight.binding();
        let s = scale.binding();
        let invalid_layout = || {
            invalid(format!(
                "FP8 tiles {:?} require original Float8E4M3FN matrix {:?} and a Float32 row/column scale grid {:?} with one value per complete tile; actual storage {:?} {:?} and {:?} {:?}",
                tile,
                w.name,
                s.name,
                w.storage_dtype,
                w.storage_shape,
                s.storage_dtype,
                s.storage_shape
            ))
        };
        let [rows, cols] = *w.storage_shape.as_slice() else {
            return Err(invalid_layout());
        };
        let [r, c] = tile.map(NonZeroUsize::get);
        if w.storage_dtype != DataType::Float8E4M3FN
            || s.storage_dtype != DataType::Float32
            || w.packed_format.is_some()
            || s.packed_format.is_some()
            || w.logical_shape != w.storage_shape
            || s.logical_shape != s.storage_shape
            || rows == 0
            || cols == 0
            || !rows.is_multiple_of(r)
            || !cols.is_multiple_of(c)
            || s.storage_shape != [rows / r, cols / c]
        {
            return Err(invalid_layout());
        }
        let [Ok(rows), Ok(cols), Ok(rb), Ok(r), Ok(cb), Ok(c)] =
            [rows, cols, rows / r, r, cols / c, c].map(i64::try_from)
        else {
            return Err(invalid_layout());
        };
        Ok(Self {
            weight,
            scale,
            matrix: [rows, cols],
            grid_view: [rb, r, cb, c],
        })
    }

    /// Expand with standard ONNX operators into a Float32 `[rows, columns]`
    /// value. The graph still references the original FP8 values and FP32
    /// multipliers; this does not quantize activations or choose GEMM precision.
    pub fn dequantize(&self, op: &mut OpBuilder<'_>) -> Result<Value> {
        let weight = op.parameter(&self.weight)?;
        let weight = op.cast(&weight, DataType::Float32)?;
        let weight = op.reshape_to(&weight, &self.grid_view)?;
        let scale = read_parameter(op, &self.scale, DataType::Float32)?;
        let scale = op.onnx("Unsqueeze", &[(&scale).into(), Input::Ints(&[1, 3])], &[])?;
        let out = op.mul(&weight, &scale)?;
        op.reshape_to(&out, &self.matrix)
    }
}
