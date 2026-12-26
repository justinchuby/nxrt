//! Portable expansion of explicitly tiled FP8 weight scales.
use super::{invalid, read_parameter};
use crate::{
    Result,
    builder::{Input, OpBuilder, Parameter, Value},
};
use nxrt_ir::{Attribute, DataType};
use std::num::NonZeroUsize;

/// Original row-major FP8 matrix and one FP32 multiplier per complete 2-D tile.
pub struct TiledFp8Weight {
    weight: Parameter,
    scale: Parameter,
    matrix: [i64; 2],
    grid_view: [i64; 4],
}

impl TiledFp8Weight {
    pub(crate) fn shape(&self) -> [i64; 2] {
        self.matrix
    }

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

    /// Dynamically quantize each token's input tiles, then form and scale the
    /// FP8 dot products in increasing input-tile order with a Float32 accumulator.
    /// The final projection rounds once to the input dtype.
    pub fn project_dynamic(&self, op: &mut OpBuilder<'_>, input: &Value) -> Result<Value> {
        let [rows, cols] = self.matrix;
        let [_, row_tile, col_blocks, col_tile] = self.grid_view;
        let dtype = op.type_info(input)?.and_then(|x| {
            (x.rank() >= 2
                && x.shape.last().and_then(|dim| dim.as_const()) == Some(cols)
                && matches!(x.dtype, DataType::Float32 | DataType::Float16 | DataType::BFloat16))
            .then_some(x.dtype)
        }).ok_or_else(|| invalid(format!(
            "dynamic FP8 projection requires rank 2 or higher Float32, Float16 or BFloat16 input with a known last dimension of {cols}; match the original weight columns"
        )))?;
        let prefix = op.onnx("Shape", &[input.into()], &[("end", Attribute::Int(-1))])?;
        let x = op.cast(input, DataType::Float32)?;
        let x = op.reshape_to(&x, &[-1, col_blocks, col_tile])?;
        let raw_weight = op.parameter(&self.weight)?;
        let weight = op.cast(&raw_weight, DataType::Float32)?;
        let weight = op.reshape_to(&weight, &[rows, col_blocks, col_tile])?;
        let scales = read_parameter(op, &self.scale, DataType::Float32)?;
        let output_rows = op.onnx("Range", &[0i64.into(), rows.into(), 1i64.into()], &[])?;
        let output_tiles = op.onnx("Div", &[(&output_rows).into(), row_tile.into()], &[])?;

        let mut acc: Option<Value> = None;
        for k in 0..col_blocks {
            let mut column = |v: &Value| {
                op.onnx(
                    "Gather",
                    &[v.into(), k.into()],
                    &[("axis", Attribute::Int(1))],
                )
            };
            let a = column(&x)?;
            let b = column(&weight)?;
            let weight_scale = column(&scales)?;
            let abs = op.unary("Abs", &a)?;
            let max = op.onnx("ReduceMax", &[(&abs).into(), Input::Ints(&[1])], &[])?;
            let scale = op.onnx("Div", &[(&max).into(), Input::F32(448.)], &[])?;
            // An all-zero input tile has a zero contribution without ever forming 0/0.
            let zero = op.onnx("Equal", &[(&scale).into(), Input::F32(0.)], &[])?;
            let divisor = op.onnx(
                "Where",
                &[(&zero).into(), Input::F32(1.), (&scale).into()],
                &[],
            )?;
            let q = op.onnx("Div", &[(&a).into(), (&divisor).into()], &[])?;
            let q = op.cast(&q, DataType::Float8E4M3FN)?;
            let q = op.cast(&q, DataType::Float32)?;
            let dot = op.matmul_transposed_rhs(&q, &b)?;
            let dot = op.mul(&dot, &scale)?;
            let weight_scale = op.onnx(
                "Gather",
                &[(&weight_scale).into(), (&output_tiles).into()],
                &[],
            )?;
            let block = op.mul(&dot, &weight_scale)?;
            acc = Some(match acc {
                Some(prior) => op.add(&prior, &block)?,
                None => block,
            });
        }
        let acc = acc.ok_or_else(|| {
            invalid("dynamic FP8 projection requires at least one complete input tile")
        })?;
        let shape = op.onnx(
            "Concat",
            &[(&prefix).into(), Input::Ints(&[rows])],
            &[("axis", Attribute::Int(0))],
        )?;
        let result = op.reshape(&acc, &shape)?;
        op.cast(&result, dtype)
    }
}
