//! Subframe projection and masked temporal residuals for boundary logits.
use super::conformer_convolution::AffineConv1d;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{ConvGeometry, conv},
    nn::{Activation, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct BoundaryBlock {
    pub scale: Parameter,
    pub bias: Parameter,
    pub temporal: AffineConv1d,
    pub pointwise: AffineConv1d,
    pub dilation: NonZeroUsize,
}

pub struct FrameBoundary {
    pub encoder_projection: Linear,
    pub subframes: Parameter,
    pub mel_projection: AffineConv1d,
    pub blocks: Vec<BoundaryBlock>,
    pub activation: Activation,
    pub classifier: AffineConv1d,
    pub input_dtype: DataType,
}

fn geometry(conv: &AffineConv1d, out: usize, input: usize) -> Option<i64> {
    let [n, k, width] = *conv.weight.binding().logical_shape.as_slice() else {
        return None;
    };
    (n == out
        && k == input
        && width % 2 == 1
        && conv
            .bias
            .as_ref()
            .is_none_or(|b| b.binding().logical_shape == [out]))
    .then(|| i64::try_from(width).ok())
    .flatten()
}

fn apply_conv(
    op: &mut OpBuilder<'_>,
    x: &Value,
    layer: &AffineConv1d,
    dilation: i64,
    pad: i64,
) -> Result<Value> {
    let weight = read_parameter(op, &layer.weight, DataType::Float32)?;
    let bias = layer
        .bias
        .as_ref()
        .map(|b| read_parameter(op, b, DataType::Float32))
        .transpose()?;
    conv(
        op,
        x,
        &weight,
        bias.as_ref(),
        ConvGeometry {
            strides: &[1],
            dilations: &[dilation],
            pads_begin: &[pad],
            pads_end: &[pad],
            groups: 1,
        },
    )
}

fn masked(op: &mut OpBuilder<'_>, x: &Value, mask: &Value) -> Result<Value> {
    op.onnx("Where", &[mask.into(), x.into(), Input::F32(0.)], &[])
}

impl FrameBoundary {
    /// `hidden_states` come from the designated encoder block before final norm.
    /// Each batch row must have at least one unmasked mel frame.
    pub fn build(&self, mel_bins: NonZeroUsize, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("mel_frames")?;
        let encoded = graph.symbol("encoder_frames")?;
        let states = graph.input(
            "hidden_states",
            self.input_dtype,
            vec![batch, encoded, self.encoder_projection.input_width().into()],
        )?;
        let mel = graph.input(
            "input_features",
            self.input_dtype,
            vec![batch, frames, mel_bins.get().into()],
        )?;
        let keep = graph.input("attention_mask", DataType::Bool, vec![batch, frames])?;
        let logits = self.forward(&mut graph.ops(), &states, &mel, &keep, mel_bins)?;
        graph.output("word_boundary_logits", &logits)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        states: &Value,
        mel: &Value,
        keep: &Value,
        mel_bins: NonZeroUsize,
    ) -> Result<Value> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "frame boundary head needs a matching subframe table, odd temporal kernels, and consistent projection and norm widths".into()
        )
        };
        let width = self.encoder_projection.output_width();
        let [subframes, lanes] = *self.subframes.binding().logical_shape.as_slice() else {
            return Err(invalid());
        };
        let wide = i64::try_from(width).map_err(|_| invalid())?;
        let mel_kernel =
            geometry(&self.mel_projection, width, mel_bins.get()).ok_or_else(invalid)?;
        if width != lanes
            || subframes == 0
            || self.blocks.is_empty()
            || geometry(&self.classifier, 2, width) != Some(1)
            || !matches!(self.input_dtype, DataType::Float32 | DataType::BFloat16)
        {
            return Err(invalid());
        }
        let blocks = self
            .blocks
            .iter()
            .map(|b| {
                let kernel = geometry(&b.temporal, width, width).ok_or_else(invalid)?;
                let dilation = i64::try_from(b.dilation.get()).map_err(|_| invalid())?;
                let pad = dilation.checked_mul(kernel / 2).ok_or_else(invalid)?;
                if geometry(&b.pointwise, width, width) != Some(1)
                    || b.scale.binding().logical_shape != [width]
                    || b.bias.binding().logical_shape != [width]
                {
                    return Err(invalid());
                }
                Ok((b, dilation, pad))
            })
            .collect::<Result<Vec<_>>>()?;
        let states = op.cast(states, DataType::Float32)?;
        let states = self.encoder_projection.forward(op, states)?;
        let states = op.onnx("Unsqueeze", &[(&states).into(), Input::Ints(&[2])], &[])?;
        let sub = read_parameter(op, &self.subframes, DataType::Float32)?;
        let states = op.add(&states, &sub)?;
        let states = op.reshape_to(&states, &[0, -1, wide])?;
        let length = |op: &mut OpBuilder<'_>, x: &Value| {
            op.onnx(
                "Shape",
                &[x.into()],
                &[("start", Attribute::Int(1)), ("end", Attribute::Int(2))],
            )
        };
        let len = length(op, mel)?;
        let have = length(op, &states)?;
        let extra = op.sub(&len, &have)?;
        let extra = op.onnx("Max", &[(&extra).into(), 0i64.into()], &[])?;
        let pads = op.onnx(
            "Concat",
            &[
                Input::Ints(&[0, 0, 0, 0]),
                (&extra).into(),
                Input::Ints(&[0]),
            ],
            &[("axis", Attribute::Int(0))],
        )?;
        let states = op.onnx("Pad", &[(&states).into(), (&pads).into()], &[])?;
        let states = op.onnx(
            "Slice",
            &[
                (&states).into(),
                Input::Ints(&[0]),
                (&len).into(),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let states = op.transpose(&states, &[0, 2, 1])?;
        let mel = op.cast(mel, DataType::Float32)?;
        let mel = op.transpose(&mel, &[0, 2, 1])?;
        let mel = apply_conv(op, &mel, &self.mel_projection, 1, mel_kernel / 2)?;
        let mut x = op.add(&states, &mel)?;
        let keep = op.onnx("Unsqueeze", &[keep.into(), Input::Ints(&[1])], &[])?;
        let mask = op.cast(&keep, DataType::Float32)?;
        let count = op.onnx("ReduceSum", &[(&mask).into(), Input::Ints(&[2])], &[])?;
        let count = op.onnx("Mul", &[(&count).into(), Input::F32(width as f32)], &[])?;
        for (i, (b, dilation, pad)) in blocks.into_iter().enumerate() {
            x = op.with_scope(format!("boundary/{i}"), |op| {
                let sum = |op: &mut OpBuilder<'_>, t: &Value| {
                    let t = masked(op, t, &keep)?;
                    op.onnx("ReduceSum", &[(&t).into(), Input::Ints(&[1, 2])], &[])
                };
                let mean = sum(op, &x)?;
                let mean = op.div(&mean, &count)?;
                let centered = op.sub(&x, &mean)?;
                let square = op.mul(&centered, &centered)?;
                let variance = sum(op, &square)?;
                let variance = op.div(&variance, &count)?;
                let variance = op.onnx("Add", &[(&variance).into(), Input::F32(1e-5)], &[])?;
                let deviation = op.unary("Sqrt", &variance)?;
                let normal = op.div(&centered, &deviation)?;
                let affine = |op: &mut OpBuilder<'_>, p: &Parameter| {
                    let p = read_parameter(op, p, DataType::Float32)?;
                    op.reshape_to(&p, &[1, wide, 1])
                };
                let scale = affine(op, &b.scale)?;
                let bias = affine(op, &b.bias)?;
                let normal = op.mul(&normal, &scale)?;
                let normal = op.add(&normal, &bias)?;
                let normal = masked(op, &normal, &keep)?;
                let y = apply_conv(op, &normal, &b.temporal, dilation, pad)?;
                let y = self.activation.forward(op, y)?;
                let y = apply_conv(op, &y, &b.pointwise, 1, 0)?;
                op.add(&x, &y)
            })?;
        }
        let logits = apply_conv(op, &x, &self.classifier, 1, 0)?;
        let logits = masked(op, &logits, &keep)?;
        op.transpose(&logits, &[0, 2, 1])
    }
}
