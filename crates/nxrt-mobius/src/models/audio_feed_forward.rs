//! Clipped, weighted feed-forward residual for acoustic transformers.
use super::causal_glu_conv::{ClippedProjection, clip_audio};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    nn::{Activation, RmsNorm},
};
use nxrt_ir::{DataType, Graph};

pub struct AudioFeedForward {
    pub pre_norm: RmsNorm,
    pub up: ClippedProjection,
    pub down: ClippedProjection,
    pub post_norm: RmsNorm,
    pub activation: Activation,
    pub clip: f32,
    pub residual_weight: f32,
    pub dtype: DataType,
}

impl AudioFeedForward {
    pub(super) fn finish_block(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        norm: &RmsNorm,
    ) -> Result<Value> {
        let x = clip_audio(op, x, self.clip, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = norm.forward(op, x)?;
        op.cast(&x, self.dtype)
    }

    pub fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        if !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || !self.clip.is_finite()
            || self.clip <= 0.
            || !self.residual_weight.is_finite()
            || self.up.linear.output_width() != self.down.linear.input_width()
            || self.down.linear.output_width() != self.up.linear.input_width()
        {
            return Err(MobiusError::InvalidArgument(
                "audio feed-forward requires matched residual and intermediate widths, Float32 or BFloat16, finite residual weight and positive finite clip".into(),
            ));
        }
        let x = clip_audio(op, &input, self.clip, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.pre_norm.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let x = self.up.forward(op, x, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.activation.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let x = self.down.forward(op, x, self.dtype)?;
        let x = clip_audio(op, &x, self.clip, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.post_norm.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = op.onnx("Mul", &[(&x).into(), Input::F32(self.residual_weight)], &[])?;
        let x = op.cast(&x, self.dtype)?;
        op.add(&input, &x)
    }

    pub fn build(&self, output_norm: Option<&RmsNorm>, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("frames")?;
        let input = graph.input(
            "audio_hidden_states",
            self.dtype,
            vec![batch, frames, self.up.linear.input_width().into()],
        )?;
        let op = &mut graph.ops();
        let mut x = self.forward(op, input)?;
        if let Some(norm) = output_norm {
            x = self.finish_block(op, &x, norm)?;
        }
        graph.output("audio_feed_forward_states", &x)?;
        graph.finish()
    }
}
