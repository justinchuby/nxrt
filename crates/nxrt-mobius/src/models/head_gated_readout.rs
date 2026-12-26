//! Head-wise attention gating followed by the output projection.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    models::grid_rotary_vision::round_source,
    nn::Linear,
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct HeadGatedReadout {
    gate: Linear,
    output: Linear,
    head_width: i64,
    heads: i64,
    dtype: DataType,
}

impl HeadGatedReadout {
    pub(super) fn matches(
        &self,
        hidden: usize,
        heads: usize,
        head_width: usize,
        dtype: DataType,
    ) -> bool {
        self.gate.input_width() == hidden
            && usize::try_from(self.heads).ok() == Some(heads)
            && usize::try_from(self.head_width).ok() == Some(head_width)
            && self.dtype == dtype
    }

    pub fn new(
        gate: Parameter,
        output: Parameter,
        head_width: NonZeroUsize,
        dtype: DataType,
    ) -> Result<Self> {
        let gate = Linear::new(gate, None, DataType::Float32)?;
        let output = Linear::new(output, None, DataType::Float32)?;
        let heads = gate.output_width();
        if heads.checked_mul(head_width.get()) != Some(output.input_width())
            || i64::try_from(output.input_width()).is_err()
            || gate.input_width() != output.output_width()
            || !matches!(dtype, DataType::Float32 | DataType::BFloat16)
        {
            return Err(MobiusError::InvalidArgument(
                "head-gated attention readout requires a gate per head, matching hidden width, and Float32 or BFloat16 states".into(),
            ));
        }
        Ok(Self {
            gate,
            output,
            head_width: head_width.get() as i64,
            heads: heads as i64,
            dtype,
        })
    }

    pub fn forward(&self, op: &mut OpBuilder<'_>, hidden: Value, context: Value) -> Result<Value> {
        let hidden = op.cast(&hidden, DataType::Float32)?;
        let gate = self.gate.forward(op, hidden)?;
        let gate = round_source(op, gate, self.dtype)?;
        let gate = op.unary("Sigmoid", &gate)?;
        let gate = round_source(op, gate, self.dtype)?;
        let gate = op.reshape_to(&gate, &[0, 0, self.heads, 1])?;
        let context = op.cast(&context, DataType::Float32)?;
        let context = op.reshape_to(&context, &[0, 0, self.heads, self.head_width])?;
        let y = op.mul(&context, &gate)?;
        let y = round_source(op, y, self.dtype)?;
        let y = op.reshape_to(&y, &[0, 0, self.output.input_width() as i64])?;
        let y = self.output.forward(op, y)?;
        op.cast(&y, self.dtype)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let tokens = graph.symbol("tokens")?;
        let hidden = graph.input(
            "hidden_states",
            self.dtype,
            vec![batch, tokens, self.gate.input_width().into()],
        )?;
        let context = graph.input(
            "attention_context",
            self.dtype,
            vec![batch, tokens, self.output.input_width().into()],
        )?;
        let y = self.forward(&mut graph.ops(), hidden, context)?;
        graph.output("attention_output", &y)?;
        graph.finish()
    }
}
