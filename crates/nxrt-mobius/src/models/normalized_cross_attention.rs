//! Cross-attention with separate query and memory streams and narrow per-head RMS.
use super::{conformer_attention::narrow_rms, rounded_causal_attention::rounded_attention_context};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::Linear,
    state::KvBank,
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct NormalizedCrossAttention {
    pub heads: NonZeroUsize,
    pub width: NonZeroUsize,
    pub dtype: DataType,
    pub epsilon: f32,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub query_scale: Parameter,
    pub key_scale: Parameter,
    pub output: Linear,
}

impl NormalizedCrossAttention {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        self.validate()?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let tokens = graph.symbol("tokens")?;
        let frames = graph.symbol("encoder_frames")?;
        let x = graph.input(
            "hidden_states",
            self.dtype,
            vec![batch, tokens, self.query.input_width().into()],
        )?;
        let memory = graph.input(
            "encoder_memory",
            self.dtype,
            vec![batch, frames, self.key.input_width().into()],
        )?;
        let mask = graph.input(
            "output_attention_mask",
            DataType::Int32,
            vec![batch, frames],
        )?;
        let op = &mut graph.ops();
        let bank = self.project_memory(op, &memory)?;
        let x = self.attend(op, &x, &bank, &mask)?;
        graph.output("cross_attention_output", &x)?;
        graph.finish()
    }

    pub(super) fn validate(&self) -> Result<()> {
        let width = self.width.get();
        let lanes = self
            .heads
            .get()
            .checked_mul(width)
            .and_then(|n| i64::try_from(n).ok());
        if !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
            || lanes.is_none_or(|n| {
                [
                    self.query.output_width(),
                    self.key.output_width(),
                    self.value.output_width(),
                    self.output.input_width(),
                ] != [n as usize; 4]
            })
            || self.key.input_width() != self.value.input_width()
            || self.query.input_width() != self.output.output_width()
            || self.query_scale.binding().logical_shape != [width]
            || self.key_scale.binding().logical_shape != [width]
        {
            return Err(MobiusError::InvalidArgument(
                "normalized cross-attention needs matched projection/head widths, one RMS scale per head lane, and positive finite epsilon".into(),
            ));
        }
        Ok(())
    }

    fn project(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        linear: &Linear,
        scale: Option<&Parameter>,
    ) -> Result<Value> {
        let x = op.shared_f32(x)?;
        let x = linear.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let x = op.reshape_to(
            &x,
            &[0, 0, self.heads.get() as i64, self.width.get() as i64],
        )?;
        let x = if let Some(scale) = scale {
            narrow_rms(op, &x, scale, self.dtype, self.epsilon)?
        } else {
            x
        };
        let x = op.cast(&x, DataType::Float32)?;
        op.transpose(&x, &[0, 2, 1, 3])
    }

    pub(crate) fn project_memory(&self, op: &mut OpBuilder<'_>, memory: &Value) -> Result<KvBank> {
        let key = self.project(op, memory, &self.key, Some(&self.key_scale))?;
        let value = self.project(op, memory, &self.value, None)?;
        op.read_only_kv(&key, &value)
    }

    pub(crate) fn attend(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Value,
        bank: &KvBank,
        mask: &Value,
    ) -> Result<Value> {
        let q = self.project(op, input, &self.query, Some(&self.query_scale))?;
        let keep = op.memo_value(mask, b"cross/visibility".to_vec(), |op| {
            let keep = op.cast(mask, DataType::Bool)?;
            op.onnx("Unsqueeze", &[(&keep).into(), Input::Ints(&[1, 2])], &[])
        })?;
        let [k, v] = bank.operands();
        let y =
            rounded_attention_context(op, [&q, k, v], &keep, self.heads, self.width, self.dtype)?;
        let y = op.cast(&y, DataType::Float32)?;
        let y = self.output.forward(op, y)?;
        op.cast(&y, self.dtype)
    }
}
