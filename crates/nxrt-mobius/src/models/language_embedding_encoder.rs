//! Bidirectional post-norm token encoder with learned absolute positions.
//! Visibility is a key mask; the corresponding numeric mask is applied to
//! embedding rows and again after each residual block.

use super::encoder::{BuiltEncoderModel, EncoderPooling};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, Mlp, read_parameter_rows},
};
use nxrt_ir::{Attribute, DataType};
use std::{collections::BTreeMap, num::NonZeroUsize};

const FLOAT: DataType = DataType::Float32;
const OUTPUT: &str = "hidden_states";

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("language embedding encoder: {detail}"))
}

/// Select which additional Int64 `[1, sequence]` inputs to make explicit.
/// These choices fix the graph signature; there are no optional runtime feeds.
#[derive(Clone, Copy, Debug, Default)]
pub struct LanguageEmbeddingEncoderPorts {
    /// Otherwise, keep the prefix whose length equals the count of non-pad IDs.
    pub attention_mask: bool,
    /// Otherwise, omit segment embeddings. Segment IDs index the token table.
    pub token_type_ids: bool,
    /// Otherwise, use absolute sequence positions beginning at zero.
    pub position_ids: bool,
}

pub struct LanguageEmbeddingNorm {
    pub scale: String,
    pub bias: String,
}

pub struct LanguageEmbeddingEncoderLayer {
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub attention_output: LinearWeights,
    pub attention_norm: LanguageEmbeddingNorm,
    pub ffn_up: LinearWeights,
    pub ffn_down: LinearWeights,
    pub ffn_norm: LanguageEmbeddingNorm,
}

pub struct LanguageEmbeddingEncoderDefinition {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub vocab: usize,
    pub positions: usize,
    pub pad_id: i64,
    pub epsilon: f32,
    pub activation: Activation,
    pub token_embedding: String,
    pub position_embedding: String,
    pub embedding_norm: LanguageEmbeddingNorm,
    pub layers: Vec<LanguageEmbeddingEncoderLayer>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl LanguageEmbeddingEncoderDefinition {
    fn parameter(&self, name: &str, dims: &[usize]) -> Result<Parameter> {
        let binding = self.tensors.get(name).ok_or_else(|| {
            invalid(format!(
                "missing original parameter {name:?} with shape {dims:?}"
            ))
        })?;
        if binding.name != name
            || binding.storage_dtype != FLOAT
            || binding.storage_shape != dims
            || binding.logical_shape != dims
            || binding.packed_format.is_some()
        {
            return Err(invalid(format!(
                "parameter {name:?} has binding {binding:?}; provide its original unpacked Float32 shape {dims:?}"
            )));
        }
        Ok(Parameter::new(binding.clone()))
    }

    fn linear(&self, binding: &LinearWeights, output: usize, input: usize) -> Result<Linear> {
        if binding.scale.is_some() {
            return Err(invalid(format!(
                "projection {:?} declares an output scale; supply an ordinary affine projection",
                binding.weight
            )));
        }
        Linear::new(
            self.parameter(&binding.weight, &[output, input])?,
            binding
                .bias
                .as_deref()
                .map(|name| self.parameter(name, &[output]))
                .transpose()?,
            FLOAT,
        )
    }

    fn norm(&self, binding: &LanguageEmbeddingNorm) -> Result<LayerNorm> {
        LayerNorm::new(
            self.parameter(&binding.scale, &[self.hidden])?,
            Some(self.parameter(&binding.bias, &[self.hidden])?),
            self.epsilon,
            FLOAT,
        )
    }

    /// Build a stateless, batch-one model. Token and segment IDs must be in
    /// `[0, vocab)` and explicit position IDs in `[0, positions)`. Use nonempty
    /// requests no longer than the returned maximum sequence length.
    pub fn build(
        &self,
        ports: LanguageEmbeddingEncoderPorts,
        context_limit: Option<NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltEncoderModel> {
        for (field, size) in [
            ("hidden", self.hidden),
            ("intermediate", self.intermediate),
            ("heads", self.heads),
            ("vocab", self.vocab),
            ("positions", self.positions),
        ] {
            if size == 0 || i64::try_from(size).is_err() {
                return Err(invalid(format!(
                    "{field}={size} must be a positive Int64 dimension"
                )));
            }
        }
        if !self.hidden.is_multiple_of(self.heads)
            || !usize::try_from(self.pad_id).is_ok_and(|pad| pad < self.vocab)
            || self.layers.is_empty()
        {
            return Err(invalid(format!(
                "need nonempty layers, hidden width {} divisible by {} heads, and pad ID {} in vocabulary of size {} (got {} layers)",
                self.hidden,
                self.heads,
                self.pad_id,
                self.vocab,
                self.layers.len()
            )));
        }
        let words = self.parameter(&self.token_embedding, &[self.vocab, self.hidden])?;
        let positions = self.parameter(&self.position_embedding, &[self.positions, self.hidden])?;
        let embedding_norm = self.norm(&self.embedding_norm)?;
        let mut graph = GraphBuilder::new(limits);
        let sequence = graph.symbol("sequence")?;
        let token_shape = vec![1usize.into(), sequence];
        let ids = graph.input("input_ids", DataType::Int64, token_shape.clone())?;
        let mask = ports
            .attention_mask
            .then(|| graph.input("attention_mask", DataType::Int64, token_shape.clone()))
            .transpose()?;
        let segments = ports
            .token_type_ids
            .then(|| graph.input("token_type_ids", DataType::Int64, token_shape.clone()))
            .transpose()?;
        let position_ids = ports
            .position_ids
            .then(|| graph.input("position_ids", DataType::Int64, token_shape))
            .transpose()?;

        let (mut x, row_mask, keep_keys) = graph.ops().with_scope("embeddings", |op| {
            let (mask, pos_ids) = match mask {
                Some(mask) => match position_ids {
                    Some(position_ids) => (mask, position_ids),
                    None => (mask, sequence_positions(op, &ids)?),
                },
                None => {
                    let sequence = sequence_positions(op, &ids)?;
                    let mask = prefix_mask(op, &ids, &sequence, self.pad_id)?;
                    (mask, position_ids.unwrap_or(sequence))
                }
            };
            let token_rows = read_parameter_rows(op, &words, &ids, FLOAT)?;
            let position_rows = read_parameter_rows(op, &positions, &pos_ids, FLOAT)?;
            let mut x = op.add(&token_rows, &position_rows)?;
            if let Some(segments) = segments {
                let segment_rows = read_parameter_rows(op, &words, &segments, FLOAT)?;
                x = op.add(&x, &segment_rows)?;
            }
            x = embedding_norm.forward(op, x)?;
            let row_mask = op.cast(&mask, FLOAT)?;
            let row_mask = unsqueeze(op, &row_mask, &[-1])?;
            let hidden = op.mul(&x, &row_mask)?;
            let blocked = op.onnx("Equal", &[(&mask).into(), Input::I64(0)], &[])?;
            let keep = op.onnx("Not", &[(&blocked).into()], &[])?;
            let keep = unsqueeze(op, &keep, &[1, 2])?;
            Ok((hidden, row_mask, keep))
        })?;

        let hidden = self.hidden;
        let head_width = hidden / self.heads;
        let split = |op: &mut OpBuilder<'_>, x: &Value, perm: &[i64]| {
            let x = op.reshape_to(x, &[1, -1, self.heads as i64, head_width as i64])?;
            op.transpose(&x, perm)
        };
        for (index, layer) in self.layers.iter().enumerate() {
            let query = self.linear(&layer.query, hidden, hidden)?;
            let key = self.linear(&layer.key, hidden, hidden)?;
            let value = self.linear(&layer.value, hidden, hidden)?;
            let output = self.linear(&layer.attention_output, hidden, hidden)?;
            let attention_norm = self.norm(&layer.attention_norm)?;
            let ffn = Mlp::new(
                self.linear(&layer.ffn_up, self.intermediate, hidden)?,
                self.linear(&layer.ffn_down, hidden, self.intermediate)?,
                self.activation,
            )?;
            let ffn_norm = self.norm(&layer.ffn_norm)?;
            x = graph.ops().with_scope(format!("blocks/{index}"), |op| {
                let q = query.forward(op, x.clone())?;
                let k = key.forward(op, x.clone())?;
                let v = value.forward(op, x.clone())?;
                let q = split(op, &q, &[0, 2, 1, 3])?;
                let q = op.onnx(
                    "Div",
                    &[(&q).into(), Input::F32((head_width as f64).sqrt() as f32)],
                    &[],
                )?;
                let k = split(op, &k, &[0, 2, 3, 1])?;
                let v = split(op, &v, &[0, 2, 1, 3])?;
                let scores = op.matmul(&q, &k)?;
                // Replacing with a finite minimum (not adding -inf) preserves
                // the source's softmax even when every key is masked.
                let scores = op.onnx(
                    "Where",
                    &[(&keep_keys).into(), (&scores).into(), Input::F32(f32::MIN)],
                    &[],
                )?;
                let probabilities = op.onnx(
                    "Softmax",
                    &[(&scores).into()],
                    &[("axis", Attribute::Int(-1))],
                )?;
                let context = op.matmul(&probabilities, &v)?;
                let context = op.transpose(&context, &[0, 2, 1, 3])?;
                let context = op.reshape_to(&context, &[1, -1, hidden as i64])?;
                let attention = output.forward(op, context)?;
                let residual = op.add(&x, &attention)?;
                let post_attn = attention_norm.forward(op, residual)?;
                let feed_forward = ffn.forward(op, post_attn.clone())?;
                let residual = op.add(&post_attn, &feed_forward)?;
                let post_ffn = ffn_norm.forward(op, residual)?;
                op.mul(&post_ffn, &row_mask)
            })?;
        }

        graph.output(OUTPUT, &x)?;
        Ok(BuiltEncoderModel {
            graph: graph.finish()?,
            source_bindings: self.tensors.values().cloned().collect(),
            input_vocab: self.vocab,
            output_dim: hidden,
            max_sequence_length: context_limit
                .map_or(self.positions, |n| self.positions.min(n.get())),
            pooling: EncoderPooling::None,
            output_name: OUTPUT.into(),
            is_diffusion: false,
            output_vocab: None,
        })
    }
}

fn unsqueeze(op: &mut OpBuilder<'_>, value: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[value.into(), Input::Ints(axes)], &[])
}

fn sequence_positions(op: &mut OpBuilder<'_>, ids: &Value) -> Result<Value> {
    let shape = op.shape(ids)?;
    let length = op.onnx(
        "Gather",
        &[(&shape).into(), Input::I64(1)],
        &[("axis", Attribute::Int(0))],
    )?;
    let positions = op.onnx(
        "Range",
        &[Input::I64(0), (&length).into(), Input::I64(1)],
        &[],
    )?;
    unsqueeze(op, &positions, &[0])
}

fn prefix_mask(
    op: &mut OpBuilder<'_>,
    ids: &Value,
    positions: &Value,
    pad_id: i64,
) -> Result<Value> {
    let pads = op.onnx("Equal", &[ids.into(), Input::I64(pad_id)], &[])?;
    let not_pad = op.onnx("Not", &[(&pads).into()], &[])?;
    let not_pad = op.cast(&not_pad, DataType::Int64)?;
    let lengths = op.onnx(
        "ReduceSum",
        &[(&not_pad).into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let prefix = op.onnx("Less", &[positions.into(), (&lengths).into()], &[])?;
    op.cast(&prefix, DataType::Int64)
}
