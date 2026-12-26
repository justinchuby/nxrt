//! Packed-frame Transformer block with affine pre-norms and a GELU MLP.

use super::{
    F32, invalid, linear_source, round_source,
    segmented::{PackedAttention, PackedAttentionPrecision, same_segment},
    unsqueeze,
};
use crate::{
    Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    nn::{Activation, LayerNorm, Linear},
};
use nxrt_ir::{DataType, Graph};

pub struct AffineFrameBlock {
    pub attention_norm: LayerNorm,
    pub qkv: FrameQkv,
    pub attention_out: Linear,
    pub ffn_norm: LayerNorm,
    pub ffn_in: Linear,
    pub ffn_out: Linear,
    pub activation: Activation,
    pub attention_precision: PackedAttentionPrecision,
    pub heads: usize,
    pub dtype: DataType,
}

pub enum FrameQkv {
    Fused(Linear),
    Separate(Box<[Linear; 3]>),
}

impl FrameQkv {
    pub(super) fn input_width(&self) -> usize {
        match self {
            Self::Fused(qkv) => qkv.input_width(),
            Self::Separate(qkv) => qkv[0].input_width(),
        }
    }

    fn has_width(&self, width: usize) -> bool {
        match self {
            Self::Fused(qkv) => width.checked_mul(3) == Some(qkv.output_width()),
            Self::Separate(qkv) => qkv
                .iter()
                .all(|p| p.input_width() == width && p.output_width() == width),
        }
    }
}

impl AffineFrameBlock {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.qkv.input_width();
        let half_head = self.half_head()?;
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("frame_rows")?;
        let hidden = graph.input("hidden_states", self.dtype, vec![rows, width.into()])?;
        let cos = graph.input("rotary_cos", F32, vec![rows, half_head.into()])?;
        let sin = graph.input("rotary_sin", F32, vec![rows, half_head.into()])?;
        let frames = graph.input("frame_ids", DataType::Int64, vec![rows])?;
        let op = &mut graph.ops();
        let keep = same_segment(op, &frames)?;
        let cos = unsqueeze(op, &cos, &[0])?;
        let sin = unsqueeze(op, &sin, &[0])?;
        let hidden = op.cast(&hidden, F32)?;
        let output = self.forward(op, hidden, &cos, &sin, &keep)?;
        let output = op.cast(&output, self.dtype)?;
        graph.output("last_hidden_state", &output)?;
        graph.finish()
    }

    pub(super) fn half_head(&self) -> Result<usize> {
        let width = self.qkv.input_width();
        if self.heads == 0
            || !width.is_multiple_of(self.heads)
            || width / self.heads == 0
            || !(width / self.heads).is_multiple_of(4)
            || !matches!(self.dtype, F32 | DataType::BFloat16)
            || !self.qkv.has_width(width)
            || self.attention_out.input_width() != width
            || self.attention_out.output_width() != width
            || self.ffn_in.input_width() != width
            || self.ffn_out.output_width() != width
            || self.ffn_in.output_width() != self.ffn_out.input_width()
        {
            return Err(invalid(
                "affine frame block needs consistent QKV, output and MLP widths, a head width divisible by four, and Float32 or BFloat16 states",
            ));
        }
        Ok(width / self.heads / 2)
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        cos: &Value,
        sin: &Value,
        keep: &Value,
    ) -> Result<Value> {
        let z = self.attention_norm.forward(op, x.clone())?;
        let z = round_source(op, z, self.dtype)?;
        let attention = PackedAttention {
            width: self.qkv.input_width(),
            heads: self.heads,
            kv_heads: self.heads,
            dtype: self.dtype,
            group_ids: None,
            precision: self.attention_precision,
        };
        let y = match &self.qkv {
            FrameQkv::Fused(qkv) => {
                let qkv = linear_source(op, qkv, z, self.dtype)?;
                attention.forward(op, &qkv, cos, sin, keep)?
            }
            FrameQkv::Separate(qkv) => {
                let [q, k, v] = qkv.as_ref();
                let q = linear_source(op, q, z.clone(), self.dtype)?;
                let k = linear_source(op, k, z.clone(), self.dtype)?;
                let v = linear_source(op, v, z, self.dtype)?;
                attention.forward_projected(op, [&q, &k, &v], cos, sin, keep)?
            }
        };
        let y = linear_source(op, &self.attention_out, y, self.dtype)?;
        let x = op.add(&x, &y)?;
        let x = round_source(op, x, self.dtype)?;
        let z = self.ffn_norm.forward(op, x.clone())?;
        let z = round_source(op, z, self.dtype)?;
        let y = linear_source(op, &self.ffn_in, z, self.dtype)?;
        let y = self.activation.forward(op, y)?;
        let y = round_source(op, y, self.dtype)?;
        let y = linear_source(op, &self.ffn_out, y, self.dtype)?;
        let x = op.add(&x, &y)?;
        round_source(op, x, self.dtype)
    }
}
