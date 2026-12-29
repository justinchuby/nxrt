//! Source-precision SwiGLU with optional post-activation clipping.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    models::grid_rotary_vision::round_source,
    nn::{Activation, Linear},
};
use nxrt_ir::{DataType, Graph};

pub struct ClippedSwiGlu {
    gate: Linear,
    up: Linear,
    down: Linear,
    dtype: DataType,
    limit: Option<f32>,
}

impl ClippedSwiGlu {
    pub fn new(
        gate: Parameter,
        up: Parameter,
        down: Parameter,
        dtype: DataType,
        limit: Option<f32>,
    ) -> Result<Self> {
        Self::with_down_bias(gate, up, down, None, dtype, limit)
    }

    pub fn with_down_bias(
        gate: Parameter,
        up: Parameter,
        down: Parameter,
        bias: Option<Parameter>,
        dtype: DataType,
        limit: Option<f32>,
    ) -> Result<Self> {
        Self::with_biases([gate, up, down], [None, None, bias], dtype, limit)
    }

    pub fn with_biases(
        [gate, up, down]: [Parameter; 3],
        [gate_bias, up_bias, down_bias]: [Option<Parameter>; 3],
        dtype: DataType,
        limit: Option<f32>,
    ) -> Result<Self> {
        let f32 = DataType::Float32;
        let gate = Linear::new(gate, gate_bias, f32)?;
        let up = Linear::new(up, up_bias, f32)?;
        let down = Linear::new(down, down_bias, f32)?;
        if !matches!(dtype, DataType::Float32 | DataType::BFloat16)
            || limit.is_some_and(|x| !x.is_finite() || x <= 0.)
            || gate.input_width() != up.input_width()
            || gate.output_width() != up.output_width()
            || down.input_width() != gate.output_width()
            || down.output_width() != gate.input_width()
        {
            return Err(MobiusError::InvalidArgument(
                "clipped SwiGLU requires matching gate/up/down dimensions, a positive finite clip if specified, and Float32 or BFloat16 states".into(),
            ));
        }

        Ok(Self {
            gate,
            up,
            down,
            dtype,
            limit,
        })
    }

    pub(super) fn accepts(&self, hidden: usize, dtype: DataType) -> bool {
        self.gate.input_width() == hidden && self.dtype == dtype
    }

    pub fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let round = |op: &mut OpBuilder<'_>, x| round_source(op, x, self.dtype);
        let x = op.cast(&x, DataType::Float32)?;
        let gate = self.gate.forward(op, x.clone())?;
        let gate = round(op, gate)?;
        let gate = Activation::Silu.forward(op, gate)?;
        let mut gate = round(op, gate)?;
        let up = self.up.forward(op, x)?;
        let mut up = round(op, up)?;
        if let Some(limit) = self.limit {
            // Clip computes in FP32, with the bound rounded to the source precision.
            let bound = if self.dtype == DataType::BFloat16 {
                half::bf16::from_f32(limit).to_f32()
            } else {
                limit
            };
            let limit = op.float_scalar(bound, DataType::Float32)?;
            let lower = op.float_scalar(-bound, DataType::Float32)?;
            gate = op.onnx(
                "Clip",
                &[(&gate).into(), Input::Missing, (&limit).into()],
                &[],
            )?;
            up = op.onnx(
                "Clip",
                &[(&up).into(), (&lower).into(), (&limit).into()],
                &[],
            )?;
        }
        let product = op.mul(&gate, &up)?;
        let product = round(op, product)?;
        let output = self.down.forward(op, product)?;
        op.cast(&output, self.dtype)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let batch = g.symbol("batch")?;
        let tokens = g.symbol("tokens")?;
        let x = g.input(
            "hidden_states",
            self.dtype,
            vec![batch, tokens, self.gate.input_width().into()],
        )?;
        let y = self.forward(&mut g.ops(), x)?;
        g.output("ffn_output", &y)?;
        g.finish()
    }
}
