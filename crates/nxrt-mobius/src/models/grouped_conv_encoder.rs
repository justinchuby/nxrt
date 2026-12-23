//! Bidirectional post-norm encoder block with pointwise grouped projections.
use super::{NonCausalEncoder, NormSpec, bad};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    functional::{ConvGeometry, conv},
    nn::Activation,
};
use nxrt_ir::{Attribute, DataType};

/// A pointwise convolution with original `[out, in / groups, 1]` weights.
#[derive(Clone, Debug)]
pub struct GroupedPointwiseConv {
    pub weight: String,
    pub bias: String,
    pub groups: i64,
}

impl GroupedPointwiseConv {
    fn forward(
        &self,
        encoder: &NonCausalEncoder,
        op: &mut OpBuilder<'_>,
        x: &Value,
    ) -> Result<Value> {
        let weight = encoder.param(&self.weight)?;
        let bias = encoder.param(&self.bias)?;
        let binding = weight.binding();
        if !matches!(binding.logical_shape.as_slice(), [_, _, 1])
            || [&weight, &bias].iter().any(|p| {
                let b = p.binding();
                b.storage_dtype != DataType::Float32
                    || b.packed_format.is_some()
                    || b.storage_shape != b.logical_shape
            })
        {
            return Err(bad(format!(
                "grouped pointwise projection {:?} requires original Float32 [out, in / groups, 1] weights and Float32 bias",
                self.weight
            )));
        }
        let weight = op.parameter(&weight)?;
        let bias = op.parameter(&bias)?;
        conv(
            op,
            x,
            &weight,
            Some(&bias),
            ConvGeometry {
                strides: &[1],
                dilations: &[1],
                pads_begin: &[0],
                pads_end: &[0],
                groups: self.groups,
            },
        )
    }
}

#[derive(Clone, Debug)]
pub struct GroupedConvEncoderLayer {
    pub heads: i64,
    pub head_width: i64,
    pub query: GroupedPointwiseConv,
    pub key: GroupedPointwiseConv,
    pub value: GroupedPointwiseConv,
    pub attention_output: GroupedPointwiseConv,
    pub attention_norm: NormSpec,
    pub up: GroupedPointwiseConv,
    pub down: GroupedPointwiseConv,
    pub activation: Activation,
    pub output_norm: NormSpec,
}

impl GroupedConvEncoderLayer {
    /// `x` and the result are token-major; the optional mask is boolean
    /// `[batch, 1, 1, sequence]` and applies to keys only.
    pub(super) fn forward(
        &self,
        encoder: &NonCausalEncoder,
        op: &mut OpBuilder<'_>,
        x: &Value,
        key_mask: Option<&Value>,
    ) -> Result<Value> {
        let channels = self
            .heads
            .checked_mul(self.head_width)
            .filter(|_| self.heads > 0 && self.head_width > 0)
            .ok_or_else(|| {
                bad(format!(
                    "grouped convolution attention needs positive heads and head width with an Int64 product; got {} × {}",
                    self.heads, self.head_width
                ))
            })?;
        let x = op.transpose(x, &[0, 2, 1])?;
        let q = self.query.forward(encoder, op, &x)?;
        let k = self.key.forward(encoder, op, &x)?;
        let v = self.value.forward(encoder, op, &x)?;
        let head_shape = [0, self.heads, self.head_width, -1];
        let q = op.reshape_to(&q, &head_shape)?;
        let k = op.reshape_to(&k, &head_shape)?;
        let v = op.reshape_to(&v, &head_shape)?;
        let q = op.transpose(&q, &[0, 1, 3, 2])?;
        let v = op.transpose(&v, &[0, 1, 3, 2])?;
        let scores = op.matmul(&q, &k)?;
        let divisor = (self.head_width as f64).sqrt() as f32;
        let mut scores = op.onnx("Div", &[(&scores).into(), Input::F32(divisor)], &[])?;
        if let Some(mask) = key_mask {
            // Finite additive bias preserves the original softmax on fully masked rows.
            let bias = op.onnx(
                "Where",
                &[mask.into(), Input::F32(0.), Input::F32(f32::MIN)],
                &[],
            )?;
            scores = op.add(&scores, &bias)?;
        }
        let probs = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let ctx = op.matmul(&probs, &v)?;
        let ctx = op.transpose(&ctx, &[0, 1, 3, 2])?;
        let ctx = op.reshape_to(&ctx, &[0, channels, -1])?;
        let attn = self.attention_output.forward(encoder, op, &ctx)?;
        let post = op.add(&attn, &x)?;
        let post = op.transpose(&post, &[0, 2, 1])?;
        let post = encoder.apply_norm(op, &self.attention_norm, post)?;
        let post = op.transpose(&post, &[0, 2, 1])?;

        let up = self.up.forward(encoder, op, &post)?;
        let up = self.activation.forward(op, up)?;
        let down = self.down.forward(encoder, op, &up)?;
        let out = op.add(&down, &post)?;
        let out = op.transpose(&out, &[0, 2, 1])?;
        encoder.apply_norm(op, &self.output_norm, out)
    }
}
