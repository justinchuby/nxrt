//! Exponential time-mix and squared-ReLU channel-mix decoder topology.
use super::{
    decoder::{BuiltModel, TaskOptions},
    dense::NormalizationKind,
    rwkv::RwkvNorm,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    functional::WeightOrientation,
    nn::{self, Activation, LayerNorm, read_parameter, read_parameter_rows},
    state::coalesce_group,
};
use nxrt_ir::DataType;
use nxrt_metadata::{DecoderAbi, LoopStatePair, SequenceInputKind, StateAliasing};
use std::collections::BTreeMap;

pub struct TimeMix {
    pub mixes: [String; 3],
    pub first: String,
    pub decay: String,
    pub projections: [LinearWeights; 3],
    pub output: LinearWeights,
}

pub struct ChannelMix {
    pub mixes: [String; 2],
    pub key: LinearWeights,
    pub receptance: LinearWeights,
    pub value: LinearWeights,
}

pub struct Layer {
    pub input_norm: RwkvNorm,
    pub channel_norm: RwkvNorm,
    pub time: TimeMix,
    pub channel: ChannelMix,
    pub output_weight_multiplier: f32,
    pub rescale_residual: bool,
}

pub struct Definition {
    pub hidden: usize,
    pub context: usize,
    pub vocab: usize,
    pub embedding: String,
    pub embedding_norm: RwkvNorm,
    pub output_norm: RwkvNorm,
    pub output: LinearWeights,
    pub layers: Vec<Layer>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("exponential recurrent decoder: {detail}"))
}

impl Definition {
    fn parameter(&self, key: &str) -> Result<Parameter> {
        self.tensors
            .get(key)
            .cloned()
            .map(Parameter::new)
            .ok_or_else(|| {
                invalid(format!(
                    "missing original tensor {key:?}; restore the required weight"
                ))
            })
    }

    fn compute_parameter(&self, op: &mut OpBuilder<'_>, key: &str) -> Result<Value> {
        read_parameter(op, &self.parameter(key)?, DataType::Float32)
    }

    fn norm(&self, op: &mut OpBuilder<'_>, x: Value, norm: &RwkvNorm) -> Result<Value> {
        if norm.kind != NormalizationKind::Layer {
            return Err(invalid(format!(
                "normalization {:?} must be the source LayerNorm",
                norm.weight
            )));
        }
        LayerNorm::new(
            self.parameter(&norm.weight)?,
            norm.bias
                .as_ref()
                .map(|name| self.parameter(name))
                .transpose()?,
            norm.epsilon,
            DataType::Float32,
        )?
        .forward(op, x)
    }

    fn linear(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        spec: &LinearWeights,
        scale: f32,
    ) -> Result<Value> {
        if spec.scale.is_some() || !scale.is_finite() || scale <= 0. {
            return Err(invalid(format!(
                "projection {:?} requires a positive finite layer multiplier and no extra source scale",
                spec.weight
            )));
        }
        let source = self.parameter(&spec.weight)?;
        let mut weight = read_parameter(op, &source, DataType::Float32)?;
        if scale != 1. {
            weight = op.onnx("Mul", &[(&weight).into(), Input::F32(scale)], &[])?;
        }
        let bias = spec
            .bias
            .as_ref()
            .map(|name| self.compute_parameter(op, name))
            .transpose()?;
        nn::project(
            op,
            x,
            &weight,
            bias.as_ref(),
            WeightOrientation::OutputInput,
            &source,
        )
    }

    fn mix(
        &self,
        op: &mut OpBuilder<'_>,
        current: &Value,
        previous: &Value,
        role: &str,
    ) -> Result<Value> {
        let factor = self.compute_parameter(op, role)?;
        let inv = op.onnx("Sub", &[Input::F32(1.), (&factor).into()], &[])?;
        let current = op.mul(current, &factor)?;
        let previous = op.mul(previous, &inv)?;
        op.add(&current, &previous)
    }

    /// Advance the five logical recurrent values one token at a time.
    pub fn build(self, task: TaskOptions, limits: Limits) -> Result<BuiltModel> {
        if self.layers.is_empty() || self.hidden == 0 || self.vocab == 0 || self.context == 0 {
            return Err(invalid(
                "hidden width, vocabulary, context, and layer count must all be positive",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("exponential_recurrent_decoder_step");
        let states = (0..self.layers.len())
            .map(|i| graph.declare_rwkv4_state(i, self.hidden))
            .collect::<Result<Vec<_>>>()?;
        let embedding = self.parameter(&self.embedding)?;
        let embedded = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), 1.into()])?;
                read_parameter_rows(&mut graph.ops(), &embedding, &ids, DataType::Float32)?
            }
            SequenceInputKind::InputsEmbeds => graph.input(
                "inputs_embeds",
                DataType::Float32,
                vec![1.into(), 1.into(), self.hidden.into()],
            )?,
        };
        let mut op = graph.ops();
        let mut x = self.norm(&mut op, embedded, &self.embedding_norm)?;
        let mut next = Vec::with_capacity(states.len());
        for (i, (layer, state)) in self.layers.iter().zip(&states).enumerate() {
            let (hidden, successor) = op.with_scope(format!("layers/{i}"), |op| {
                let a = self.norm(op, x.clone(), &layer.input_norm)?;
                let (old, pending) = state.0.read_attention(op)?.shift(op, &a)?;
                let time = &layer.time;
                let mut projection = |j: usize| {
                    let mixed = self.mix(op, &a, &old, time.mixes[j].as_str())?;
                    self.linear(op, &mixed, &time.projections[j], 1.)
                };
                let (k, v, r) = (projection(0_usize)?, projection(1)?, projection(2)?);
                let first = self.compute_parameter(op, &time.first)?;
                let decay = self.compute_parameter(op, &time.decay)?;
                let (history, successor) = state.1.step(op, &k, &v, &first, &decay)?;
                let r = op.unary("Sigmoid", &r)?;
                let ts = op.mul(&r, &history)?;
                let branch = self.linear(op, &ts, &time.output, layer.output_weight_multiplier)?;
                let residual = op.add(&x, &branch)?;
                let c = self.norm(op, residual.clone(), &layer.channel_norm)?;
                let (old, shift) = pending.finish_with_channel(op, &c)?;
                let channel = &layer.channel;
                let key = self.mix(op, &c, &old, &channel.mixes[0])?;
                let key = self.linear(op, &key, &channel.key, 1.)?;
                let key = Activation::ReluSquared.forward(op, key)?;
                let value =
                    self.linear(op, &key, &channel.value, layer.output_weight_multiplier)?;
                let r = self.mix(op, &c, &old, &channel.mixes[1])?;
                let r = self.linear(op, &r, &channel.receptance, 1.)?;
                let r = op.unary("Sigmoid", &r)?;
                let branch = op.mul(&r, &value)?;
                let hidden = op.add(&residual, &branch)?;
                let hidden = if layer.rescale_residual {
                    op.onnx("Mul", &[(&hidden).into(), Input::F32(0.5)], &[])?
                } else {
                    hidden
                };
                Ok((hidden, (shift, successor)))
            })?;
            x = hidden;
            next.push(successor);
        }
        let hidden = self.norm(&mut op, x, &self.output_norm)?;
        let logits = self.linear(&mut op, &hidden, &self.output, 1.)?;
        graph.output("last_hidden_state", &hidden)?;
        graph.output("logits", &logits)?;
        for (past, present) in states.iter().zip(&next) {
            graph.bind_rwkv4_state(past, present)?;
        }
        let (graph, groups) = graph.finish_component()?.into_parts();
        let group = coalesce_group("recurrent", groups.into_iter())?
            .ok_or_else(|| invalid("missing recurrent feedback ports"))?;
        let state_pairs = group
            .ports
            .iter()
            .map(|port| LoopStatePair {
                input: port.input.clone(),
                output: port.output.clone(),
            })
            .collect();
        Ok(BuiltModel {
            graph,
            decoder: DecoderAbi {
                sequence_source: Some(task.sequence_source),
                token_input: (task.sequence_source == SequenceInputKind::TokenIds)
                    .then(|| "input_ids".into()),
                inputs_embeds_input: (task.sequence_source == SequenceInputKind::InputsEmbeds)
                    .then(|| "inputs_embeds".into()),
                hidden_output: Some("last_hidden_state".into()),
                logits_output: Some("logits".into()),
                state_pairs: Some(state_pairs),
                state_groups: vec![group],
                aliasing: Some(StateAliasing::Forbidden),
                ..DecoderAbi::default()
            },
            input_embedding: embedding.binding().clone(),
            source_bindings: self.tensors.into_values().collect(),
            input_vocab: self.vocab,
            output_vocab: self.vocab,
            max_sequence_length: task.effective_context(self.context),
        })
    }
}
