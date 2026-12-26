//! Shared pre-normalized self-attention blocks for spatial patch tokens.
use super::{
    clip::{AttentionWeights, NormWeights},
    spatial_conv::parameter,
};
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType};
use std::collections::BTreeMap;

pub(crate) fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("patch token encoder: {message}"))
}

pub(crate) fn dim(n: usize) -> Result<i64> {
    i64::try_from(n)
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid(format!("dimension {n} must be a positive Int64")))
}

pub(crate) struct Weights<'a> {
    pub(crate) tensors: &'a BTreeMap<String, TensorBinding>,
    pub(crate) epsilon: f32,
}

impl Weights<'_> {
    pub(crate) fn read(&self, op: &mut OpBuilder<'_>, key: &str) -> Result<Value> {
        read_parameter(op, &parameter(self.tensors, key)?, DataType::Float32)
    }

    pub(crate) fn linear(
        &self,
        op: &mut OpBuilder<'_>,
        w: &LinearWeights,
        x: Value,
    ) -> Result<Value> {
        if w.scale.is_some() {
            return Err(invalid(format!(
                "unexpected scale on affine parameter {:?}",
                w.weight
            )));
        }
        Linear::new(
            parameter(self.tensors, &w.weight)?,
            w.bias
                .as_deref()
                .map(|name| parameter(self.tensors, name))
                .transpose()?,
            DataType::Float32,
        )?
        .forward(op, x)
    }

    pub(crate) fn norm(&self, op: &mut OpBuilder<'_>, w: &NormWeights, x: Value) -> Result<Value> {
        use super::clip::NormKind;
        let scale = parameter(self.tensors, &w.scale)?;
        let bias = w
            .bias
            .as_deref()
            .map(|name| parameter(self.tensors, name))
            .transpose()?;
        match (w.kind, bias) {
            (NormKind::LayerNorm, bias) => {
                LayerNorm::new(scale, bias, self.epsilon, DataType::Float32)?.forward(op, x)
            }
            (NormKind::RmsNorm, None) => {
                crate::nn::RmsNorm::new(scale, self.epsilon, DataType::Float32)?.forward(op, x)
            }
            _ => Err(invalid("RMS normalization does not accept a bias")),
        }
    }

    pub(crate) fn attention(
        &self,
        op: &mut OpBuilder<'_>,
        attention: &Attention,
        input: Value,
        heads: i64,
        width: i64,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let (q, k, v) = match &attention.qkv {
            AttentionWeights::Separate { query, key, value } => (
                self.linear(op, query, input.clone())?,
                self.linear(op, key, input.clone())?,
                self.linear(op, value, input)?,
            ),
            AttentionWeights::Fused { qkv } => {
                let qkv = self.linear(op, qkv, input)?;
                let packed_width = width
                    .checked_mul(3)
                    .ok_or_else(|| invalid("packed QKV width exceeds Int64"))?;
                (
                    slice_last(op, &qkv, 0, width)?,
                    slice_last(op, &qkv, width, 2 * width)?,
                    slice_last(op, &qkv, 2 * width, packed_width)?,
                )
            }
        };
        let context = match mask {
            None => op.packed_attention(&q, &k, &v, heads, None)?,
            Some(visible) => {
                let mut split = |x: &Value| {
                    let x = op.reshape_to(x, &[0, -1, heads, width / heads])?;
                    op.transpose(&x, &[0, 2, 1, 3])
                };
                let q = split(&q)?;
                let k = split(&k)?;
                let v = split(&v)?;
                let y = op.onnx(
                    "Attention",
                    &[(&q).into(), (&k).into(), (&v).into(), visible.into()],
                    &[],
                )?;
                let y = op.transpose(&y, &[0, 2, 1, 3])?;
                op.reshape_to(&y, &[0, -1, width])?
            }
        };
        self.linear(op, &attention.output, context)
    }

    pub(crate) fn block(
        &self,
        op: &mut OpBuilder<'_>,
        block: &Block,
        x: Value,
        heads: i64,
        width: i64,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let (x, hidden) = self.block_features(op, block, x, heads, width, mask)?;
        let update = self.linear(op, &block.down, hidden)?;
        op.add(&x, &update)
    }

    pub(crate) fn block_features(
        &self,
        op: &mut OpBuilder<'_>,
        block: &Block,
        x: Value,
        heads: i64,
        width: i64,
        mask: Option<&Value>,
    ) -> Result<(Value, Value)> {
        let norm = self.norm(op, &block.attention_norm, x.clone())?;
        let update = self.attention(op, &block.attention, norm, heads, width, mask)?;
        let x = op.add(&x, &update)?;
        let norm = self.norm(op, &block.mlp_norm, x.clone())?;
        let hidden = self.linear(op, &block.up, norm)?;
        let hidden = block.activation.forward(op, hidden)?;
        Ok((x, hidden))
    }

    pub(crate) fn conv2d(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        weight: &str,
        bias: Option<&str>,
        strides: [i64; 2],
        groups: i64,
    ) -> Result<Value> {
        let w = self.read(op, weight)?;
        let b = bias.map(|name| self.read(op, name)).transpose()?;
        let mut inputs = vec![x.into(), (&w).into()];
        if let Some(b) = &b {
            inputs.push(b.into());
        }
        op.onnx(
            "Conv",
            &inputs,
            &[
                ("strides", Attribute::Ints(strides.to_vec())),
                ("group", Attribute::Int(groups)),
            ],
        )
    }
}

pub struct Attention {
    pub qkv: AttentionWeights,
    pub output: LinearWeights,
}

pub struct Block {
    pub attention_norm: NormWeights,
    pub attention: Attention,
    pub mlp_norm: NormWeights,
    pub up: LinearWeights,
    pub down: LinearWeights,
    pub activation: Activation,
}

pub(crate) fn slice_last(op: &mut OpBuilder<'_>, x: &Value, start: i64, end: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            x.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[-1]),
        ],
        &[],
    )
}
