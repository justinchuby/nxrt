//! Pre-normalized bidirectional Transformer over dense features.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Value},
    nn::{Activation, LayerNorm, Linear},
};
use nxrt_ir::{Attribute, DataType};

pub struct FeatureBlock {
    pub attention_norm: LayerNorm,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub attention_output: Linear,
    pub ffn_norm: LayerNorm,
    pub up: Linear,
    pub down: Linear,
    pub activation: Activation,
}

pub struct FeatureTransformer {
    pub heads: usize,
    pub head_width: usize,
    pub dtype: DataType,
    pub layers: Vec<FeatureBlock>,
    pub final_norm: LayerNorm,
}

impl FeatureTransformer {
    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        visibility: Option<&Value>,
    ) -> Result<Value> {
        let invalid = || {
            MobiusError::InvalidArgument(
                "feature Transformer attention requires positive, Int64-sized head geometry".into(),
            )
        };
        let heads = i64::try_from(self.heads).map_err(|_| invalid())?;
        let width = i64::try_from(self.head_width).map_err(|_| invalid())?;
        if heads == 0 || width == 0 {
            return Err(invalid());
        }
        let projected = heads.checked_mul(width).ok_or_else(invalid)?;
        let scale = (width as f64).sqrt().recip() as f32;
        let split = |op: &mut OpBuilder<'_>, v: Value, perm: &[i64]| {
            let v = op.reshape_to(&v, &[0, 0, heads, width])?;
            op.transpose(&v, perm)
        };
        for layer in &self.layers {
            let normalized = layer.attention_norm.forward(op, x.clone())?;
            let q = layer.query.forward(op, normalized.clone())?;
            let k = layer.key.forward(op, normalized.clone())?;
            let v = layer.value.forward(op, normalized)?;
            let q = split(op, q, &[0, 2, 1, 3])?;
            let k = split(op, k, &[0, 2, 3, 1])?;
            let v = split(op, v, &[0, 2, 1, 3])?;
            let scores = op.matmul(&q, &k)?;
            let scores = op.cast(&scores, DataType::Float32)?;
            let scores = op.onnx("Mul", &[(&scores).into(), Input::F32(scale)], &[])?;
            let scores = op.cast(&scores, self.dtype)?;
            let scores = op.cast(&scores, DataType::Float32)?;
            let scores = if let Some(keep) = visibility {
                op.onnx(
                    "Where",
                    &[keep.into(), (&scores).into(), Input::F32(f32::MIN)],
                    &[],
                )?
            } else {
                scores
            };
            let probabilities = op.onnx(
                "Softmax",
                &[(&scores).into()],
                &[("axis", Attribute::Int(-1))],
            )?;
            let probabilities = op.cast(&probabilities, self.dtype)?;
            let attended = op.matmul(&probabilities, &v)?;
            let attended = op.transpose(&attended, &[0, 2, 1, 3])?;
            let attended = op.reshape_to(&attended, &[0, 0, projected])?;
            let attended = layer.attention_output.forward(op, attended)?;
            x = op.add(&x, &attended)?;

            let ff = layer.ffn_norm.forward(op, x.clone())?;
            let ff = layer.up.forward(op, ff)?;
            let ff = layer.activation.forward(op, ff)?;
            let ff = layer.down.forward(op, ff)?;
            x = op.add(&x, &ff)?;
        }
        self.final_norm.forward(op, x)
    }
}
