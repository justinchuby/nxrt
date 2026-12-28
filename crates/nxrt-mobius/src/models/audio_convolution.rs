//! Shared dense time-axis convolution for neural audio synthesis.

use crate::{
    MobiusError, Result,
    builder::{Input, OpBuilder, Parameter, Value},
    functional::{ConvGeometry, conv},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType};

const FLOAT: DataType = DataType::Float32;

pub struct AudioConvolution {
    pub weight: Parameter,
    pub bias: Parameter,
}

pub(super) fn is_original_float(parameter: &Parameter, shape: &[usize]) -> bool {
    let b = parameter.binding();
    b.storage_dtype == FLOAT
        && b.storage_shape == shape
        && b.logical_shape == shape
        && b.packed_format.is_none()
        && shape.iter().all(|&n| n > 0 && i64::try_from(n).is_ok())
}

fn invalid(reason: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "audio convolution: {reason}; supply the original dense Float32 weight and bias"
    ))
}

impl AudioConvolution {
    pub(super) fn dimensions(&self, transposed: bool) -> Result<(usize, usize, usize)> {
        let b = self.weight.binding();
        let shape = b.logical_shape.as_slice();
        let &[first, second, kernel] = shape else {
            return Err(invalid(format!(
                "convolution {:?} must be rank three, got {shape:?}",
                b.name
            )));
        };
        let (input, output) = if transposed {
            (first, second)
        } else {
            (second, first)
        };
        if !is_original_float(&self.weight, shape) || !is_original_float(&self.bias, &[output]) {
            return Err(invalid(format!(
                "convolution {:?} and its bias need matching positive Float32 geometry, got {shape:?} and {:?}",
                b.name,
                self.bias.binding().logical_shape
            )));
        }
        Ok((input, output, kernel))
    }

    pub(super) fn same_length(
        &self,
        op: &mut OpBuilder<'_>,
        value: &Value,
        channels: [usize; 2],
        dilation: usize,
    ) -> Result<Value> {
        let (input, output, kernel) = self.dimensions(false)?;
        let padding = (kernel - 1).checked_mul(dilation)
            .filter(|&n| n.is_multiple_of(2) && i64::try_from(n).is_ok())
            .ok_or_else(|| invalid("convolution needs an odd effective kernel for symmetric length-preserving padding"))? / 2;
        if [input, output] != channels || dilation == 0 || i64::try_from(dilation).is_err() {
            return Err(invalid(format!(
                "convolution {:?} has channels {input}->{output} and dilation {dilation}, expected {channels:?} with positive Int64 dilation",
                self.weight.binding().name,
            )));
        }
        self.apply(op, value, 1, dilation as i64, padding as i64)
    }

    pub(super) fn apply(
        &self,
        op: &mut OpBuilder<'_>,
        value: &Value,
        stride: i64,
        dilation: i64,
        padding: i64,
    ) -> Result<Value> {
        let weight = read_parameter(op, &self.weight, FLOAT)?;
        let bias = read_parameter(op, &self.bias, FLOAT)?;
        conv(
            op,
            value,
            &weight,
            Some(&bias),
            ConvGeometry {
                strides: &[stride],
                dilations: &[dilation],
                pads_begin: &[padding],
                pads_end: &[padding],
                groups: 1,
            },
        )
    }

    pub(super) fn transpose(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        stride: usize,
        pad: usize,
        output_padding: usize,
    ) -> Result<Value> {
        let weight = read_parameter(op, &self.weight, FLOAT)?;
        let bias = read_parameter(op, &self.bias, FLOAT)?;
        op.onnx(
            "ConvTranspose",
            &[x.into(), (&weight).into(), (&bias).into()],
            &[
                ("strides", Attribute::Ints(vec![stride as i64])),
                ("pads", Attribute::Ints(vec![pad as i64; 2])),
                (
                    "output_padding",
                    Attribute::Ints(vec![output_padding as i64]),
                ),
            ],
        )
    }
}

pub(super) fn snake(
    op: &mut OpBuilder<'_>,
    x: &Value,
    alpha: &Value,
    beta: &Value,
) -> Result<Value> {
    let angle = op.mul(alpha, x)?;
    let sine = op.unary("Sin", &angle)?;
    let square = op.mul(&sine, &sine)?;
    let denominator = op.onnx("Add", &[beta.into(), Input::F32(1e-9)], &[])?;
    let inverse = op.unary("Reciprocal", &denominator)?;
    let scaled = op.mul(&inverse, &square)?;
    op.add(x, &scaled)
}

pub(super) fn normalized_kernel(
    op: &mut OpBuilder<'_>,
    weight: &Value,
    magnitude: &Value,
) -> Result<Value> {
    let l2 = op.onnx("ReduceL2", &[weight.into(), Input::Ints(&[1, 2])], &[])?;
    let scale = op.div(magnitude, &l2)?;
    op.mul(weight, &scale)
}
