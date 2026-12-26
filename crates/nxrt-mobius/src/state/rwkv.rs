use super::{Edge, StateNames, invalid};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Operator, Value},
};
use nxrt_ir::{Attribute, ai_ggml};

pub(crate) mod v4;

/// Float32 RWKV recurrence matrix `[1, heads, head_size, head_size]`.
pub(crate) struct RwkvWkvState(Edge<1>);

pub(crate) enum RwkvWkvUpdate<'a> {
    V6 {
        key: &'a Value,
        value: &'a Value,
        receptance: &'a Value,
        bonus: &'a Value,
        decay: &'a Value,
    },
    GatedLinear {
        key: &'a Value,
        value: &'a Value,
        receptance: &'a Value,
        decay: &'a Value,
        scale: f32,
    },
    V7 {
        receptance: &'a Value,
        decay: &'a Value,
        key: &'a Value,
        value: &'a Value,
        negative_normalized_key: &'a Value,
        scaled_normalized_key: &'a Value,
    },
}

/// Float32 last-token activations `[1, slots, hidden]`, attention first.
pub(crate) struct RwkvShiftState {
    edge: Edge<1>,
    channel_slot: bool,
}

impl GraphBuilder {
    pub(crate) fn declare_rwkv_layer_state(
        &mut self,
        layer: usize,
        hidden: usize,
        channel_slot: bool,
        heads: usize,
        head_size: usize,
    ) -> Result<(RwkvShiftState, RwkvWkvState)> {
        let mut declare = |role, shape| {
            self.declare_fixed_float_replacement(
                StateNames {
                    group: &format!("recurrent.{layer}.{role}"),
                    input: &format!("past_state.{layer}.{role}"),
                    output: &format!("present_state.{layer}.{role}"),
                },
                layer,
                shape,
            )
        };
        let slots = if channel_slot { 2usize } else { 1usize };
        let shift = declare("rwkv_shift", vec![1.into(), slots.into(), hidden.into()])?;
        let wkv = declare(
            "rwkv_wkv",
            vec![1.into(), heads.into(), head_size.into(), head_size.into()],
        )?;
        Ok((
            RwkvShiftState {
                edge: shift,
                channel_slot,
            },
            RwkvWkvState(wkv),
        ))
    }

    pub(crate) fn bind_rwkv_layer_state(
        &mut self,
        (shift, wkv): &(RwkvShiftState, RwkvWkvState),
        (next_shift, next_wkv): &(RwkvShiftState, RwkvWkvState),
    ) -> Result<()> {
        self.bind(&shift.edge, &next_shift.edge)?;
        self.bind(&wkv.0, &next_wkv.0)
    }
}

impl OpBuilder<'_> {
    pub(crate) fn rwkv_wkv(
        &mut self,
        state: &RwkvWkvState,
        update: RwkvWkvUpdate<'_>,
    ) -> Result<(Value, RwkvWkvState)> {
        self.builder.check_write(&state.0)?;
        let past = &state.0.values[0];
        let mut emit = |name, inputs: &[Input<'_>], attributes: &[(&str, Attribute)]| {
            self.op_multi(
                Operator {
                    domain: ai_ggml::DOMAIN,
                    name,
                    version: ai_ggml::VERSION,
                    outputs: 2,
                },
                inputs,
                attributes,
            )
        };
        let outputs = match update {
            RwkvWkvUpdate::V6 {
                key,
                value,
                receptance,
                bonus,
                decay,
            } => emit(
                ai_ggml::RWKV_WKV6,
                &[
                    key.into(),
                    value.into(),
                    receptance.into(),
                    bonus.into(),
                    decay.into(),
                    past.into(),
                ],
                &[],
            ),
            RwkvWkvUpdate::GatedLinear {
                key,
                value,
                receptance,
                decay,
                scale,
            } => emit(
                ai_ggml::GATED_LINEAR_ATTN,
                &[
                    key.into(),
                    value.into(),
                    receptance.into(),
                    decay.into(),
                    past.into(),
                ],
                &[("scale", Attribute::Float(scale))],
            ),
            RwkvWkvUpdate::V7 {
                receptance,
                decay,
                key,
                value,
                negative_normalized_key,
                scaled_normalized_key,
            } => emit(
                ai_ggml::RWKV_WKV7,
                &[
                    receptance.into(),
                    decay.into(),
                    key.into(),
                    value.into(),
                    negative_normalized_key.into(),
                    scaled_normalized_key.into(),
                    past.into(),
                ],
                &[],
            ),
        }?;
        let [output, present]: [Value; 2] = outputs
            .try_into()
            .map_err(|_| invalid("RWKV WKV recurrence must return its output and successor"))?;
        Ok((output, RwkvWkvState(state.0.successor([present]))))
    }
}

impl RwkvShiftState {
    pub(crate) fn read_attention(&self, op: &mut OpBuilder<'_>) -> Result<RwkvAttentionShift<'_>> {
        op.builder.check_write(&self.edge)?;
        Ok(RwkvAttentionShift {
            input: self,
            previous: slice(op, &self.edge.values[0], 0, 1)?,
        })
    }

    fn successor(&self, present: Value) -> Self {
        Self {
            edge: self.edge.successor([present]),
            channel_slot: self.channel_slot,
        }
    }
}

pub(crate) struct RwkvAttentionShift<'a> {
    input: &'a RwkvShiftState,
    previous: Value,
}

impl<'a> RwkvAttentionShift<'a> {
    pub(crate) fn shift(
        self,
        op: &mut OpBuilder<'_>,
        current: &Value,
    ) -> Result<(Value, RwkvShiftPending<'a>)> {
        let (shifted, last_attention) = shift_tokens(op, &self.previous, current)?;
        Ok((
            shifted,
            RwkvShiftPending {
                input: self.input,
                last_attention,
            },
        ))
    }
}

pub(crate) struct RwkvShiftPending<'a> {
    input: &'a RwkvShiftState,
    last_attention: Value,
}

impl RwkvShiftPending<'_> {
    pub(crate) fn finish_attention_only(self) -> Result<RwkvShiftState> {
        if self.input.channel_slot {
            return Err(invalid(
                "RWKV shift has a channel slot; advance both attention and channel before binding feedback",
            ));
        }
        Ok(self.input.successor(self.last_attention))
    }

    pub(crate) fn finish_with_channel(
        self,
        op: &mut OpBuilder<'_>,
        current: &Value,
    ) -> Result<(Value, RwkvShiftState)> {
        if !self.input.channel_slot {
            return Err(invalid(
                "RWKV shift has no channel slot; finish with attention feedback only",
            ));
        }
        let previous = slice(op, &self.input.edge.values[0], 1, 2)?;
        let (shifted, last_channel) = shift_tokens(op, &previous, current)?;
        let present = concat(op, &self.last_attention, &last_channel)?;
        Ok((shifted, self.input.successor(present)))
    }
}

fn shift_tokens(
    op: &mut OpBuilder<'_>,
    previous: &Value,
    current: &Value,
) -> Result<(Value, Value)> {
    let prefix = slice(op, current, 0, -1)?;
    let shifted = concat(op, previous, &prefix)?;
    let last = slice(op, current, -1, i64::MAX)?;
    Ok((shifted, last))
}

fn slice(op: &mut OpBuilder<'_>, input: &Value, start: i64, end: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            input.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[1]),
        ],
        &[],
    )
}

fn concat(op: &mut OpBuilder<'_>, first: &Value, second: &Value) -> Result<Value> {
    op.onnx(
        "Concat",
        &[first.into(), second.into()],
        &[("axis", Attribute::Int(1))],
    )
}
