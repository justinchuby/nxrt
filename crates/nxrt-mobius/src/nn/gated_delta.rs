//! Projected grouped-head gated-delta recurrence. Format-specific head order,
//! projection/conv/gate rounding and effective parameter transforms are external.
use super::invalid;
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    state::{
        LinearAttentionInputs, LinearAttentionOptions, LinearAttentionOutput,
        LinearAttentionUpdate, RecurrentState, emit_linear_attention,
    },
};
use nxrt_ir::{Attribute, DataType};
use std::num::NonZeroUsize;
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaConfig {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub l2_epsilon: f32,
    /// Applied once by LinearAttention readout, never by normalization as well.
    pub query_scale: f32,
    pub trajectory: bool,
}
#[derive(Clone)]
pub struct GatedDeltaCore {
    config: GatedDeltaConfig,
    key_hidden: i64,
    attention: LinearAttentionOptions,
}
pub struct GatedDeltaInputs {
    /// [B,T,Hk*Dk], grouped key-head order, explicitly F32.
    pub query: Value,
    pub key: Value,
    /// [B,T,Hv*Dv]; each key head serves Hv/Hk consecutive value heads.
    pub value: Value,
    /// F32 log decay g, not exp(g): [B,T,Hv].
    pub log_decay: Value,
    /// Already discretized beta: [B,T,Hv], no implicit sigmoid/cast.
    pub beta: Value,
    /// Optional F32 [B,Hv,Dk,Dv]. No hidden runtime cache.
    pub past: Option<Value>,
}
pub struct GatedDeltaOutputs {
    pub output: Value,
    pub present: Value,
    pub trajectory: Option<Value>,
}
impl GatedDeltaCore {
    pub fn new(config: GatedDeltaConfig) -> Result<Self> {
        if config.key_heads == 0
            || config.value_heads == 0
            || config.key_width == 0
            || config.value_width == 0
            || !config.value_heads.is_multiple_of(config.key_heads)
        {
            return Err(invalid(
                "gated delta needs positive key/value head geometry with value heads a multiple of key heads",
            ));
        }
        for extent in [
            config.key_heads,
            config.value_heads,
            config.key_width,
            config.value_width,
        ] {
            if i64::try_from(extent).is_err() {
                return Err(invalid("gated delta head dimensions must fit INT64"));
            }
        }
        let key_hidden = config
            .key_heads
            .checked_mul(config.key_width)
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| invalid("gated delta key projection width exceeds INT64"))?;
        if config
            .value_heads
            .checked_mul(config.value_width)
            .and_then(|n| i64::try_from(n).ok())
            .is_none()
            || !config.l2_epsilon.is_finite()
            || config.l2_epsilon <= 0.
            || !config.query_scale.is_finite()
            || config.query_scale <= 0.
        {
            return Err(invalid(
                "gated delta requires representable value projection width and finite positive L2 epsilon/query scale",
            ));
        }
        let heads = |count| {
            NonZeroUsize::new(count)
                .ok_or_else(|| invalid("gated delta head count must be positive"))
        };
        let attention = LinearAttentionOptions {
            query_heads: heads(config.key_heads)?,
            key_heads: heads(config.key_heads)?,
            value_heads: Some(heads(config.value_heads)?),
            scale: config.query_scale,
            trajectory: config.trajectory,
        };
        Ok(Self {
            config,
            key_hidden,
            attention,
        })
    }
    fn normalized(&self, op: &mut OpBuilder<'_>, input: &Value) -> Result<Value> {
        let heads = op.reshape_to(
            input,
            &[
                0,
                0,
                self.config.key_heads as i64,
                self.config.key_width as i64,
            ],
        )?;
        let squares = op.mul(&heads, &heads)?;
        let sum = op.onnx(
            "ReduceSum",
            &[(&squares).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let sum = op.onnx(
            "Add",
            &[(&sum).into(), Input::F32(self.config.l2_epsilon)],
            &[],
        )?;
        let norm = op.unary("Sqrt", &sum)?;
        let normalized = op.div(&heads, &norm)?;
        op.reshape_to(&normalized, &[0, 0, self.key_hidden])
    }
}
impl Module for GatedDeltaCore {
    type Inputs = GatedDeltaInputs;
    type Outputs = GatedDeltaOutputs;
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: GatedDeltaInputs,
    ) -> Result<GatedDeltaOutputs> {
        self.forward_with_trajectory(op, input, self.config.trajectory)
    }
}
impl GatedDeltaCore {
    pub fn forward_with_state(
        &self,
        op: &mut OpBuilder<'_>,
        input: LinearAttentionInputs<'_>,
        state: &RecurrentState,
    ) -> Result<LinearAttentionOutput> {
        self.forward_with_state_and_trajectory(op, input, state, false)
    }

    pub(crate) fn forward_with_state_and_trajectory(
        &self,
        op: &mut OpBuilder<'_>,
        input: LinearAttentionInputs<'_>,
        state: &RecurrentState,
        record_trajectory: bool,
    ) -> Result<LinearAttentionOutput> {
        let LinearAttentionUpdate::GatedDelta { log_decay, beta } = input.update else {
            return Err(invalid(
                "gated delta requires both log_decay and beta; use the GatedDelta update",
            ));
        };
        self.validate_projected(op, input.query, input.key, input.value, log_decay, beta)?;
        let query = self.normalized(op, input.query)?;
        let key = self.normalized(op, input.key)?;
        op.linear_attention(
            LinearAttentionInputs {
                query: &query,
                key: &key,
                ..input
            },
            state,
            LinearAttentionOptions {
                trajectory: self.attention.trajectory || record_trajectory,
                ..self.attention
            },
        )
    }

    pub(crate) fn forward_with_trajectory(
        &self,
        op: &mut OpBuilder<'_>,
        input: GatedDeltaInputs,
        trajectory: bool,
    ) -> Result<GatedDeltaOutputs> {
        self.validate_projected(
            op,
            &input.query,
            &input.key,
            &input.value,
            &input.log_decay,
            &input.beta,
        )?;
        if let Some(past) = &input.past
            && let Some(ty) = op.type_info(past)?
            && (ty.dtype != DataType::Float32
                || ty.shape.len() != 4
                || ty
                    .shape
                    .iter()
                    .skip(1)
                    .zip([
                        self.config.value_heads,
                        self.config.key_width,
                        self.config.value_width,
                    ])
                    .any(|(actual, expected)| {
                        actual
                            .as_const()
                            .is_some_and(|actual| actual != expected as i64)
                    }))
        {
            return Err(invalid(
                "gated delta past requires explicit F32 [batch,value_heads,key_width,value_width] state",
            ));
        }
        let query = self.normalized(op, &input.query)?;
        let key = self.normalized(op, &input.key)?;
        let (output, present, trajectory) = emit_linear_attention(
            op,
            LinearAttentionInputs {
                query: &query,
                key: &key,
                value: &input.value,
                update: LinearAttentionUpdate::GatedDelta {
                    log_decay: &input.log_decay,
                    beta: &input.beta,
                },
            },
            input.past.as_ref(),
            LinearAttentionOptions {
                trajectory,
                ..self.attention
            },
        )?;
        Ok(GatedDeltaOutputs {
            output,
            present,
            trajectory,
        })
    }

    fn validate_projected(
        &self,
        op: &OpBuilder<'_>,
        query: &Value,
        key: &Value,
        value: &Value,
        log_decay: &Value,
        beta: &Value,
    ) -> Result<()> {
        let value_hidden = (self.config.value_heads * self.config.value_width) as i64;
        for (name, value, width) in [
            ("query", query, self.key_hidden),
            ("key", key, self.key_hidden),
            ("value", value, value_hidden),
            ("log_decay", log_decay, self.config.value_heads as i64),
            ("beta", beta, self.config.value_heads as i64),
        ] {
            if let Some(ty) = op.type_info(value)?
                && (ty.dtype != DataType::Float32
                    || ty.shape.len() != 3
                    || ty.shape[2].as_const().is_some_and(|actual| actual != width))
            {
                return Err(invalid(format!(
                    "gated delta {name} requires explicit F32 [batch,time,{width}]; preserve projection/gate rounding then cast deliberately before this core"
                )));
            }
        }
        Ok(())
    }
}
