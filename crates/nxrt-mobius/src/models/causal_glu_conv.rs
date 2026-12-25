//! Offline residual causal depthwise convolution with a GLU input projection.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{ConvGeometry, conv},
    nn::{Activation, Linear, RmsNorm, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct ClippedProjection {
    pub linear: Linear,
    /// Input min/max, followed by output min/max, in original scalar storage.
    pub bounds: Option<[Parameter; 4]>,
}

impl ClippedProjection {
    pub fn forward(&self, op: &mut OpBuilder<'_>, x: Value, dtype: DataType) -> Result<Value> {
        let clip = |op: &mut OpBuilder<'_>, x: Value, lo, hi| {
            let lo = read_parameter(op, lo, dtype)?;
            let hi = read_parameter(op, hi, dtype)?;
            op.onnx("Clip", &[(&x).into(), (&lo).into(), (&hi).into()], &[])
        };
        match &self.bounds {
            None => self.linear.forward(op, x),
            Some([a, b, c, d]) => {
                let x = clip(op, x, a, b)?;
                let x = self.linear.forward(op, x)?;
                clip(op, x, c, d)
            }
        }
    }
}

pub struct CausalGluConv {
    pub pre_norm: RmsNorm,
    pub input_projection: ClippedProjection,
    pub kernel: Parameter,
    pub conv_norm: RmsNorm,
    pub output_projection: ClippedProjection,
    pub activation: Activation,
    pub conv_clip: f32,
    pub dtype: DataType,
}

fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("causal GLU convolution: {message}"))
}

pub(crate) fn clip_audio(
    op: &mut OpBuilder<'_>,
    x: &Value,
    limit: f32,
    dtype: DataType,
) -> Result<Value> {
    let bound = |op: &mut OpBuilder<'_>, v| {
        op.onnx(
            "Cast",
            &[Input::F32(v)],
            &[("to", Attribute::Int(dtype as i64))],
        )
    };
    let lo = bound(op, -limit)?;
    let hi = bound(op, limit)?;
    op.onnx("Clip", &[x.into(), (&lo).into(), (&hi).into()], &[])
}

impl CausalGluConv {
    pub fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let width = self.input_projection.linear.input_width();
        let [channels, 1, kernel] = *self.kernel.binding().logical_shape.as_slice() else {
            return Err(invalid(
                "depthwise kernel needs [hidden, 1, kernel] weights",
            ));
        };
        let hidden = i64::try_from(width).map_err(|_| invalid("hidden width exceeds Int64"))?;
        let doubled = hidden
            .checked_mul(2)
            .ok_or_else(|| invalid("GLU width exceeds Int64"))?;
        let kernel = i64::try_from(kernel).map_err(|_| invalid("kernel size exceeds Int64"))?;
        if channels != width
            || kernel == 0
            || self.input_projection.linear.output_width() != doubled as usize
            || self.output_projection.linear.input_width() != width
            || self.output_projection.linear.output_width() != width
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || !self.conv_clip.is_finite()
            || self.conv_clip <= 0.
        {
            return Err(invalid(
                "expected matching GLU, depthwise and residual widths, Float32 or BFloat16, and a positive finite clip",
            ));
        }
        let x = op.cast(&input, DataType::Float32)?;
        let x = self.pre_norm.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let x = self.input_projection.forward(op, x, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let slice = |op: &mut OpBuilder<'_>, start, end| {
            op.onnx(
                "Slice",
                &[
                    (&x).into(),
                    Input::Ints(&[start]),
                    Input::Ints(&[end]),
                    Input::Ints(&[-1]),
                ],
                &[],
            )
        };
        let a = slice(op, 0, hidden)?;
        let b = slice(op, hidden, doubled)?;
        let b = op.unary("Sigmoid", &b)?;
        let x = op.mul(&a, &b)?;
        let x = op.cast(&x, self.dtype)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let weights = read_parameter(op, &self.kernel, self.dtype)?;
        let x = conv(
            op,
            &x,
            &weights,
            None,
            ConvGeometry {
                strides: &[1],
                dilations: &[1],
                pads_begin: &[kernel - 1],
                pads_end: &[0],
                groups: hidden,
            },
        )?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = clip_audio(op, &x, self.conv_clip, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.conv_norm.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.activation.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let x = self.output_projection.forward(op, x, self.dtype)?;
        op.add(&input, &x)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("frames")?;
        let input = graph.input(
            "audio_hidden_states",
            self.dtype,
            vec![
                batch,
                frames,
                self.input_projection.linear.input_width().into(),
            ],
        )?;
        let x = self.forward(&mut graph.ops(), input)?;
        graph.output("convolved_audio_states", &x)?;
        graph.finish()
    }
}
