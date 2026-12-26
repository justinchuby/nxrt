//! Depthwise token mixing and pointwise feed-forward at a text tower's edges.

use super::absolute_seq2seq::unsqueeze;
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
    nn::{Activation, read_parameter},
};
use nxrt_ir::{Attribute, DataType};

pub struct TextMixerEdges {
    pub first: TextRepMixer,
    pub last: Option<TextRepMixer>,
}

pub struct TextMixerBatchNorm {
    /// Scale, bias, running mean, running variance.
    pub parameters: [Parameter; 4],
}

pub struct TextRepMixer {
    pub mixer_conv: Parameter,
    pub mixer_conv_norm: TextMixerBatchNorm,
    pub mixer_skip_norm: TextMixerBatchNorm,
    pub mixer_reference_norm: TextMixerBatchNorm,
    pub mixer_scale: Parameter,
    pub ffn_conv: Parameter,
    pub ffn_norm: TextMixerBatchNorm,
    pub ffn_up: [Parameter; 2],
    pub ffn_down: [Parameter; 2],
    pub ffn_scale: Parameter,
    pub activation: Activation,
}

fn parameter(op: &mut OpBuilder<'_>, weight: &Parameter) -> Result<Value> {
    read_parameter(op, weight, DataType::Float32)
}

fn depthwise(op: &mut OpBuilder<'_>, x: &Value, weight: &Parameter) -> Result<Value> {
    let [channels, 1, 1, kernel] = *weight.binding().logical_shape.as_slice() else {
        return Err(MobiusError::InvalidArgument(
            "text mixer requires depthwise weights shaped [channels, 1, 1, kernel]".into(),
        ));
    };
    let channels = i64::try_from(channels).ok().filter(|&v| v > 0);
    let kernel = i64::try_from(kernel).ok().filter(|&v| v % 2 == 1);
    let (Some(channels), Some(kernel)) = (channels, kernel) else {
        return Err(MobiusError::InvalidArgument(
            "text mixer requires positive channels and an odd kernel within Int64".into(),
        ));
    };
    let weight = parameter(op, weight)?;
    op.onnx(
        "Conv",
        &[x.into(), (&weight).into()],
        &[
            ("pads", Attribute::Ints(vec![0, kernel / 2, 0, kernel / 2])),
            ("group", Attribute::Int(channels)),
        ],
    )
}

fn pointwise(op: &mut OpBuilder<'_>, x: &Value, [weight, bias]: &[Parameter; 2]) -> Result<Value> {
    let weight = parameter(op, weight)?;
    let bias = parameter(op, bias)?;
    op.onnx("Conv", &[x.into(), (&weight).into(), (&bias).into()], &[])
}

impl TextMixerBatchNorm {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let [scale, bias, mean, variance] = &self.parameters;
        let scale = parameter(op, scale)?;
        let bias = parameter(op, bias)?;
        let mean = parameter(op, mean)?;
        let variance = parameter(op, variance)?;
        op.onnx(
            "BatchNormalization",
            &[
                x.into(),
                (&scale).into(),
                (&bias).into(),
                (&mean).into(),
                (&variance).into(),
            ],
            &[("epsilon", Attribute::Float(1e-5))],
        )
    }
}

impl TextRepMixer {
    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let input = op.transpose(&input, &[0, 2, 1])?;
        let input = unsqueeze(op, &input, &[2])?;
        let local = depthwise(op, &input, &self.mixer_conv)?;
        let local = self.mixer_conv_norm.forward(op, &local)?;
        let skip = self.mixer_skip_norm.forward(op, &input)?;
        let reference = self.mixer_reference_norm.forward(op, &input)?;
        let local = op.add(&local, &skip)?;
        let local = op.sub(&local, &reference)?;
        let scale = parameter(op, &self.mixer_scale)?;
        let local = op.mul(&local, &scale)?;
        let mixed = op.add(&input, &local)?;

        let ffn = depthwise(op, &mixed, &self.ffn_conv)?;
        let ffn = self.ffn_norm.forward(op, &ffn)?;
        let ffn = pointwise(op, &ffn, &self.ffn_up)?;
        let ffn = self.activation.forward(op, ffn)?;
        let ffn = pointwise(op, &ffn, &self.ffn_down)?;
        let scale = parameter(op, &self.ffn_scale)?;
        let ffn = op.mul(&ffn, &scale)?;
        let y = op.add(&mixed, &ffn)?;
        let y = op.onnx("Squeeze", &[(&y).into(), Input::Ints(&[2])], &[])?;
        op.transpose(&y, &[0, 2, 1])
    }
}
