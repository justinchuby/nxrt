//! Shared bounded causal hybrid stack for streaming audio components.
use super::{
    dense::KvValues,
    lfm3::{Attention, Layer, Mixer, ShortConv},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Module, OpBuilder, Value},
    state::{ConvHistory, KvCache, StateNames},
};

enum State<'a> {
    Attention(&'a Attention, KvCache),
    Conv(&'a ShortConv, ConvHistory),
}

pub(super) enum StackSuccessor {
    Attention(KvCache, KvValues),
    Conv(ConvHistory, ConvHistory),
}

impl StackSuccessor {
    pub(super) fn bind(self, graph: &mut GraphBuilder) -> Result<()> {
        match self {
            Self::Attention(past, next) => graph.bind_causal_kv(&past, next.key, next.value),
            Self::Conv(past, next) => graph.conv_history_output(&past, &next),
        }
    }
}

pub(crate) struct BoundLayers<'a> {
    layers: &'a [Layer],
    states: Vec<State<'a>>,
    hidden: usize,
}

impl<'a> BoundLayers<'a> {
    pub(crate) fn bind(
        graph: &mut GraphBuilder,
        layers: &'a [Layer],
        hidden: usize,
        offset: usize,
        prefix: &str,
    ) -> Result<Self> {
        let mut states = Vec::new();
        for (i, layer) in layers.iter().enumerate() {
            let ordinal = offset + i;
            let name = format!("{prefix}.{i}");
            let state = match &layer.mixer {
                Mixer::Attention(attention) => {
                    let window = attention.window.as_ref().ok_or_else(|| {
                        MobiusError::InvalidArgument(format!(
                            "streaming audio layer {ordinal} needs a bounded attention window"
                        ))
                    })?;
                    let past = graph.symbol("audio_past_tokens")?;
                    let cache = graph.local_kv_input(
                        &name,
                        ordinal,
                        attention.cache_spec(window.width())?,
                        past,
                        false,
                    )?;
                    State::Attention(attention, cache)
                }
                Mixer::ShortConv(conv) => {
                    let history = conv.conv.declare_history(
                        graph,
                        StateNames {
                            group: &name,
                            input: &format!("past_state.{ordinal}.shortconv"),
                            output: &format!("present_state.{ordinal}.shortconv"),
                        },
                        1.into(),
                        Some(ordinal),
                    )?;
                    State::Conv(conv, history)
                }
            };
            states.push(state);
        }
        Ok(Self {
            layers,
            states,
            hidden,
        })
    }

    pub(crate) fn forward(
        self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        positions: &Value,
    ) -> Result<(Value, Vec<StackSuccessor>)> {
        let mut outputs = Vec::new();
        for (layer, state) in self.layers.iter().zip(self.states) {
            let normalized = layer.pre_mixer.forward(op, x.clone())?;
            let (mut y, present) = match state {
                State::Attention(attention, past) => {
                    let [key, value] = past.operands().clone();
                    let (y, kv) =
                        attention.forward(op, normalized, positions, KvValues { key, value })?;
                    (y, StackSuccessor::Attention(past, kv))
                }
                State::Conv(conv, past) => {
                    let (y, next) = conv.forward(op, normalized, &past, self.hidden)?;
                    (y, StackSuccessor::Conv(past, next))
                }
            };
            outputs.push(present);
            if let Some((norm, _)) = &layer.sandwich {
                y = norm.forward(op, y)?;
            }
            x = op.add(&x, &y)?;
            let normalized = layer.pre_ffn.forward(op, x.clone())?;
            let mut y = layer.ffn.forward(op, normalized)?;
            if let Some((_, norm)) = &layer.sandwich {
                y = norm.forward(op, y)?;
            }
            x = op.add(&x, &y)?;
        }
        Ok((x, outputs))
    }
}
