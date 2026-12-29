//! Encoder and cached decoder with absolute positions.
use super::text_repmixer::TextMixerEdges;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{ComponentArtifact, LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, read_parameter, read_parameter_rows},
    state::KvSpec,
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::{collections::BTreeMap, num::NonZeroUsize};

const FLOAT: DataType = DataType::Float32;

pub struct AffineNorm {
    pub scale: String,
    pub bias: String,
}

pub struct AttentionWeights {
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub output: LinearWeights,
    pub norm: AffineNorm,
}

pub struct TokenInput {
    pub embedding: String,
    pub positions: AbsolutePositions,
    pub embedding_norm: Option<(EmbeddingNormSite, AffineNorm)>,
    pub heads: usize,
    pub stack_norm: StackNormalization,
}

pub enum AbsolutePositions {
    Table {
        weight: String,
        offset: usize,
    },
    /// Resize a learned `[1, 1, rows, hidden]` table only along its position axis.
    Interpolated {
        weight: String,
    },
    /// Fairseq-style frequencies in sin-then-cos order. Padded token rows
    /// are zero; the other positions start at `pad_id + 1`.
    CountedSinusoidal {
        pad_id: u32,
    },
    /// Contiguous positions, with half-width sine and cosine bands. For an
    /// odd width the sine band has the additional frequency.
    SequentialSinusoidal,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingNormSite {
    BeforePosition,
    AfterPosition,
}

pub enum StackNormalization {
    PostResidual,
    PreResidual { output: AffineNorm },
}

pub struct Seq2SeqLayer {
    pub self_attention: AttentionWeights,
    pub expand: LinearWeights,
    pub contract: LinearWeights,
    pub ffn_norm: AffineNorm,
}

pub struct CrossDecoderLayer {
    pub core: Seq2SeqLayer,
    pub cross_attention: AttentionWeights,
}

pub struct AbsoluteSequence {
    pub hidden: usize,
    pub embedding_scale: f32,
    pub norm_epsilon: f32,
    pub activation: Activation,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub struct EncoderStack {
    pub input: TokenInput,
    pub layers: Vec<Seq2SeqLayer>,
}

pub enum TokenPool {
    GreatestTokenId,
    FirstMatch { token_id: i64 },
}

pub enum TextReadout<'a> {
    Pooled(TokenPool, &'a LinearWeights),
    PerToken(&'a LinearWeights),
}

pub struct DecoderStack {
    pub input: TokenInput,
    pub layers: Vec<CrossDecoderLayer>,
    pub output: LinearWeights,
    pub logits_bias: LogitsBias,
    pub source: EncoderMemory,
    pub scale: AttentionScale,
}

pub enum EncoderMemory {
    Masked,
    Unmasked { positions: NonZeroUsize },
}

#[derive(Clone, Copy)]
pub enum AttentionScale {
    Scores,
    Query,
}

pub enum LogitsBias {
    None,
    Zero,
    Parameter(String),
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("absolute encoder-decoder: {detail}"))
}

pub(crate) fn dimension(op: &mut OpBuilder<'_>, value: &Value, axis: i64) -> Result<Value> {
    let shape = op.shape(value)?;
    op.onnx(
        "Gather",
        &[(&shape).into(), Input::I64(axis)],
        &[("axis", Attribute::Int(0))],
    )
}

pub(crate) fn sequence_positions(op: &mut OpBuilder<'_>, ids: &Value) -> Result<Value> {
    let length = dimension(op, ids, 1)?;
    op.onnx(
        "Range",
        &[Input::I64(0), (&length).into(), Input::I64(1)],
        &[],
    )
}

pub(crate) fn unsqueeze(op: &mut OpBuilder<'_>, value: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[value.into(), Input::Ints(axes)], &[])
}

pub(super) fn prompt_bias(op: &mut OpBuilder<'_>, mask: &Value) -> Result<Value> {
    op.memo_value(mask, b"spatial/prompt_bias".to_vec(), |op| {
        let keep = key_visibility(op, mask)?;
        additive_mask(op, &keep)
    })
}

pub(super) fn boolean_mask(op: &mut OpBuilder<'_>, mask: &Value) -> Result<Value> {
    op.memo_value(mask, b"mask/bool".to_vec(), |op| {
        op.cast(mask, DataType::Bool)
    })
}

pub(crate) fn key_visibility(op: &mut OpBuilder<'_>, mask: &Value) -> Result<Value> {
    let keep = boolean_mask(op, mask)?;
    op.memo_value(&keep, b"mask/key_visibility".to_vec(), |op| {
        unsqueeze(op, &keep, &[1, 2])
    })
}

pub(crate) fn causal_visibility(
    op: &mut OpBuilder<'_>,
    query: &Value,
    key: &Value,
) -> Result<Value> {
    let query = unsqueeze(op, query, &[1])?;
    let key = unsqueeze(op, key, &[0])?;
    let keep = op.onnx("LessOrEqual", &[(&key).into(), (&query).into()], &[])?;
    unsqueeze(op, &keep, &[0, 1])
}

pub(crate) fn additive_mask(op: &mut OpBuilder<'_>, keep: &Value) -> Result<Value> {
    // The finite minimum preserves eager Softmax behavior for fully masked rows.
    op.onnx(
        "Where",
        &[keep.into(), Input::F32(0.), Input::F32(f32::MIN)],
        &[],
    )
}

impl AbsoluteSequence {
    /// `input_ids` and Int64 `attention_mask` have shape `[batch, source_sequence]`.
    /// `encoder_hidden_states` has shape `[batch, source_sequence, hidden]`.
    pub fn build_encoder(&self, encoder: &EncoderStack, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("absolute_seq2seq_encoder");
        let (_, hidden, _) = self.encode_tokens(&mut graph, encoder, false)?;
        graph.output("encoder_hidden_states", &hidden)?;
        graph.finish()
    }

    /// Encode bidirectionally and project the final physical sequence row,
    /// including when that row is masked as an attention key.
    pub fn build_last_token_text(
        &self,
        encoder: &EncoderStack,
        projection: &LinearWeights,
        limits: Limits,
    ) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("absolute_last_token_text");
        let projection = self.linear(projection)?;
        let (hidden, pooled) = self.encode_last_token_text(&mut graph, encoder, &projection)?;
        graph.output("last_hidden_state", &hidden)?;
        graph.output("pooler_output", &pooled)?;
        graph.finish()
    }

    pub(crate) fn encode_last_token_text(
        &self,
        graph: &mut GraphBuilder,
        encoder: &EncoderStack,
        projection: &Linear,
    ) -> Result<(Value, Value)> {
        let (_, hidden, _) = self.encode_tokens(graph, encoder, false)?;
        let mut op = graph.ops();
        let last = op.onnx(
            "Gather",
            &[(&hidden).into(), Input::I64(-1)],
            &[("axis", Attribute::Int(1))],
        )?;
        let pooled = projection.forward(&mut op, last)?;
        Ok((hidden, pooled))
    }

    /// Build a causal token-feature graph with a pooled row and optional
    /// projection. This is a stateless readout: no decoding feedback ports.
    pub fn build_pooled_text(
        &self,
        encoder: &EncoderStack,
        pool: TokenPool,
        projection: Option<&LinearWeights>,
        limits: Limits,
    ) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("absolute_pooled_text");
        let projection = projection.map(|weight| self.linear(weight)).transpose()?;
        let (hidden, pooled) =
            self.encode_pooled_text(&mut graph, encoder, pool, projection.as_ref())?;
        if projection.is_some() {
            graph.output("text_embeds", &pooled)?;
            graph.output("last_hidden_state", &hidden)?;
        } else {
            graph.output("last_hidden_state", &hidden)?;
            graph.output("pooler_output", &pooled)?;
        }
        graph.finish()
    }

    /// Expose the unnormalized input of a block counted from the end.
    /// Only a projected pooled readout requires evaluating the remaining blocks.
    pub fn build_text_conditioning(
        &self,
        encoder: &EncoderStack,
        from_end: NonZeroUsize,
        pool: TokenPool,
        projection: Option<&LinearWeights>,
        limits: Limits,
    ) -> Result<Graph> {
        let n = encoder
            .layers
            .len()
            .checked_sub(from_end.get())
            .ok_or_else(|| invalid("selected text block exceeds encoder depth"))?;
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("absolute_text_conditioning");
        if n == 0 && projection.is_none() {
            // The embedding tap has no attention layers. Keep the mask port
            // for the same request signature without materializing its bias.
            let (_, rows, _, _) = self.token_embeddings(&mut graph, &encoder.input, true)?;
            graph.output("hidden_states", &rows)?;
            return graph.finish();
        }
        let (ids, x, bias, _) = self.token_features(&mut graph, &encoder.input, true)?;
        let stack = &encoder.input.stack_norm;
        let heads = encoder.input.heads;
        let mut layers = encoder.layers.iter().enumerate();
        let rows = self.encode_blocks(
            &mut graph.ops(),
            x,
            layers.by_ref().take(n),
            stack,
            heads,
            &bias,
        )?;
        if let Some(weights) = projection {
            let mut op = graph.ops();
            let final_rows =
                self.encode_blocks(&mut op, rows.clone(), layers, stack, heads, &bias)?;
            let normalized = self.finish_stack(&mut op, final_rows, stack)?;
            let pooled = Self::pool_text(
                &mut op,
                &ids,
                &normalized,
                pool,
                Some(&self.linear(weights)?),
            )?;
            graph.output("text_embeds", &pooled)?;
        }
        graph.output("hidden_states", &rows)?;
        graph.finish()
    }

    pub(crate) fn encode_pooled_text(
        &self,
        graph: &mut GraphBuilder,
        encoder: &EncoderStack,
        pool: TokenPool,
        projection: Option<&Linear>,
    ) -> Result<(Value, Value)> {
        let (ids, hidden, _) = self.encode_tokens(graph, encoder, true)?;
        let mut op = graph.ops();
        let pooled = Self::pool_text(&mut op, &ids, &hidden, pool, projection)?;
        Ok((hidden, pooled))
    }

    /// Project every row of a causal text tower, without pooling.
    pub fn build_causal_projected_text(
        &self,
        encoder: &EncoderStack,
        projection: &LinearWeights,
        limits: Limits,
    ) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("causal_projected_text");
        let [hidden, projected, _] = self.causal_projected_text(&mut graph, encoder, projection)?;
        graph.output("last_hidden_state", &hidden)?;
        graph.output("pooler_output", &projected)?;
        graph.finish()
    }

    pub(super) fn causal_projected_text(
        &self,
        graph: &mut GraphBuilder,
        encoder: &EncoderStack,
        projection: &LinearWeights,
    ) -> Result<[Value; 3]> {
        let (_, hidden, mask) = self.encode_tokens(graph, encoder, true)?;
        let projected = self
            .linear(projection)?
            .forward(&mut graph.ops(), hidden.clone())?;
        Ok([hidden, projected, mask])
    }

    /// Build bidirectional masked text features and a projected readout.
    pub fn build_bidirectional_text(
        &self,
        encoder: &EncoderStack,
        mixers: Option<&TextMixerEdges>,
        readout: TextReadout<'_>,
        limits: Limits,
    ) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("bidirectional_text");
        let [hidden, output, _] = self.bidirectional_text(&mut graph, encoder, mixers, readout)?;
        graph.output("last_hidden_state", &hidden)?;
        graph.output("pooler_output", &output)?;
        graph.finish()
    }

    pub(super) fn bidirectional_text(
        &self,
        graph: &mut GraphBuilder,
        encoder: &EncoderStack,
        mixers: Option<&TextMixerEdges>,
        readout: TextReadout<'_>,
    ) -> Result<[Value; 3]> {
        let (ids, mut hidden, mask, _) = self.token_embeddings(graph, &encoder.input, false)?;
        let mut op = graph.ops();
        if let Some(mixers) = mixers {
            hidden = op.with_scope("first_mixer", |op| mixers.first.forward(op, hidden))?;
        }
        if !encoder.layers.is_empty() {
            let keep = key_visibility(&mut op, &mask)?;
            let bias = additive_mask(&mut op, &keep)?;
            hidden = self.encode_blocks(
                &mut op,
                hidden,
                encoder.layers.iter().enumerate(),
                &encoder.input.stack_norm,
                encoder.input.heads,
                &bias,
            )?;
        }
        if let Some(last) = mixers.and_then(|mixers| mixers.last.as_ref()) {
            hidden = op.with_scope("last_mixer", |op| last.forward(op, hidden))?;
        }
        let hidden = self.finish_stack(&mut op, hidden, &encoder.input.stack_norm)?;
        let output = match readout {
            TextReadout::Pooled(pool, projection) => Self::pool_text(
                &mut op,
                &ids,
                &hidden,
                pool,
                Some(&self.linear(projection)?),
            )?,
            TextReadout::PerToken(projection) => {
                self.linear(projection)?.forward(&mut op, hidden.clone())?
            }
        };
        Ok([hidden, output, mask])
    }

    fn pool_text(
        op: &mut OpBuilder<'_>,
        ids: &Value,
        hidden: &Value,
        pool: TokenPool,
        projection: Option<&Linear>,
    ) -> Result<Value> {
        let candidates = match pool {
            TokenPool::GreatestTokenId => ids.clone(),
            TokenPool::FirstMatch { token_id } => {
                let matched = op.onnx("Equal", &[ids.into(), Input::I64(token_id)], &[])?;
                op.cast(&matched, DataType::Int64)?
            }
        };
        let index = op.onnx(
            "ArgMax",
            &[(&candidates).into()],
            &[
                ("axis", Attribute::Int(1)),
                ("keepdims", Attribute::Int(1)),
                ("select_last_index", Attribute::Int(0)),
            ],
        )?;
        let pooled = op.onnx(
            "GatherND",
            &[hidden.into(), (&index).into()],
            &[("batch_dims", Attribute::Int(1))],
        )?;
        if let Some(projection) = projection {
            projection.forward(op, pooled)
        } else {
            Ok(pooled)
        }
    }

    fn encode_tokens(
        &self,
        graph: &mut GraphBuilder,
        encoder: &EncoderStack,
        causal: bool,
    ) -> Result<(Value, Value, Value)> {
        let (ids, x, bias, mask) = self.token_features(graph, &encoder.input, causal)?;
        let x = self.encode_features(
            &mut graph.ops(),
            x,
            &encoder.layers,
            &encoder.input.stack_norm,
            encoder.input.heads,
            &bias,
        )?;
        Ok((ids, x, mask))
    }

    fn token_embeddings(
        &self,
        graph: &mut GraphBuilder,
        input: &TokenInput,
        causal: bool,
    ) -> Result<(Value, Value, Value, Option<Value>)> {
        let batch = graph.symbol("batch")?;
        let seq = graph.symbol("source_sequence")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![batch, seq])?;
        let mask = graph.input("attention_mask", DataType::Int64, vec![batch, seq])?;
        let mut op = graph.ops();
        let positions = causal
            .then(|| sequence_positions(&mut op, &ids))
            .transpose()?;
        let x = self.embed(&mut op, &ids, positions.as_ref(), None, input)?;
        Ok((ids, x, mask, positions))
    }

    fn token_features(
        &self,
        graph: &mut GraphBuilder,
        input: &TokenInput,
        causal: bool,
    ) -> Result<(Value, Value, Value, Value)> {
        let (ids, x, mask, positions) = self.token_embeddings(graph, input, causal)?;
        let mut op = graph.ops();
        let mut keep = key_visibility(&mut op, &mask)?;
        if let Some(positions) = &positions {
            let visible = causal_visibility(&mut op, positions, positions)?;
            keep = op.onnx("And", &[(&keep).into(), (&visible).into()], &[])?;
        }
        let bias = additive_mask(&mut op, &keep)?;
        Ok((ids, x, bias, mask))
    }

    pub(crate) fn encode_features(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        layers: &[Seq2SeqLayer],
        stack: &StackNormalization,
        heads: usize,
        bias: &Value,
    ) -> Result<Value> {
        let x = self.encode_blocks(op, x, layers.iter().enumerate(), stack, heads, bias)?;
        self.finish_stack(op, x, stack)
    }

    fn encode_blocks<'a>(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        layers: impl Iterator<Item = (usize, &'a Seq2SeqLayer)>,
        stack: &StackNormalization,
        heads: usize,
        bias: &Value,
    ) -> Result<Value> {
        let geometry = self.geometry(heads, AttentionScale::Scores)?;
        for (i, layer) in layers {
            x = op.with_scope(format!("encoder/layers/{i}"), |op| {
                let weights = &layer.self_attention;
                let input = self.branch_input(op, &x, &weights.norm, stack)?;
                let bank = geometry.project_kv(self, op, &input, weights)?;
                let branch = geometry.attend_bank(self, op, input, &bank, Some(bias), weights)?;
                let x = self.residual(op, &x, &branch, &weights.norm, stack)?;
                self.feed_forward(op, x, layer, stack)
            })?;
        }
        Ok(x)
    }

    /// Append to each layer's typed self-attention state. The decoder key mask
    /// covers cached and current tokens; cross-attention reads encoder outputs.
    pub fn build_decoder(
        &self,
        decoder: &DecoderStack,
        capacity: NonZeroUsize,
        limits: Limits,
    ) -> Result<ComponentArtifact> {
        let geometry = self.geometry(decoder.input.heads, decoder.scale)?;
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("absolute_seq2seq_cached_decoder");
        let batch = graph.symbol("batch")?;
        let target = graph.symbol("target_sequence")?;
        let past = graph.symbol("past_sequence")?;
        let total = graph.symbol("total_target_sequence")?;
        let source = match decoder.source {
            EncoderMemory::Masked => graph.symbol("source_sequence")?,
            EncoderMemory::Unmasked { positions } => positions.get().into(),
        };
        let ids = graph.input("decoder_input_ids", DataType::Int64, vec![batch, target])?;
        let self_mask = graph.input(
            "decoder_attention_mask",
            DataType::Int64,
            vec![batch, total],
        )?;
        let enc = graph.input(
            "encoder_hidden_states",
            FLOAT,
            vec![batch, source, self.hidden.into()],
        )?;
        let cross_mask = matches!(decoder.source, EncoderMemory::Masked)
            .then(|| {
                graph.input(
                    "encoder_attention_mask",
                    DataType::Int64,
                    vec![batch, source],
                )
            })
            .transpose()?;
        let heads = NonZeroUsize::new(decoder.input.heads)
            .ok_or_else(|| invalid("declare a positive decoder head count"))?;
        let width = NonZeroUsize::new(self.hidden / heads)
            .ok_or_else(|| invalid("declare a positive decoder head width"))?;
        let spec = KvSpec {
            batch,
            heads,
            key_width: width,
            value_width: width,
            capacity,
        };
        let caches = (0..decoder.layers.len())
            .map(|index| {
                graph.decoder_kv_input(&format!("decoder_kv.{index}"), index, spec, past, true)
            })
            .collect::<Result<Vec<_>>>()?;
        let first = caches
            .first()
            .ok_or_else(|| invalid("declare at least one decoder layer"))?;
        let mut op = graph.ops();
        let cached = dimension(&mut op, &first.operands()[0], 2)?;
        let chunk = dimension(&mut op, &ids, 1)?;
        let size = op.add(&cached, &chunk)?;
        let positions = op.onnx(
            "Range",
            &[(&cached).into(), (&size).into(), Input::I64(1)],
            &[],
        )?;
        let key_positions = op.onnx(
            "Range",
            &[Input::I64(0), (&size).into(), Input::I64(1)],
            &[],
        )?;
        let causal = causal_visibility(&mut op, &positions, &key_positions)?;
        let keep = key_visibility(&mut op, &self_mask)?;
        let keep = op.onnx("And", &[(&causal).into(), (&keep).into()], &[])?;
        let self_bias = additive_mask(&mut op, &keep)?;
        let cross_bias = cross_mask
            .as_ref()
            .map(|mask| {
                let keep = key_visibility(&mut op, mask)?;
                additive_mask(&mut op, &keep)
            })
            .transpose()?;
        let mut x = self.embed(
            &mut op,
            &ids,
            Some(&positions),
            Some(&cached),
            &decoder.input,
        )?;
        let stack = &decoder.input.stack_norm;
        let mut successors = Vec::with_capacity(caches.len());
        for (i, (layer, cache)) in decoder.layers.iter().zip(&caches).enumerate() {
            let (next, state) = op.with_scope(format!("decoder/layers/{i}"), |op| {
                let weights = &layer.core.self_attention;
                let input = self.branch_input(op, &x, &weights.norm, stack)?;
                let [key, value] = geometry.project_kv(self, op, &input, weights)?;
                let state = op.kv_append(cache, &key, &value)?;
                let branch = geometry.attend_bank(
                    self,
                    op,
                    input,
                    state.operands(),
                    Some(&self_bias),
                    weights,
                )?;
                let x = self.residual(op, &x, &branch, &weights.norm, stack)?;
                let cross = &layer.cross_attention;
                let query = self.branch_input(op, &x, &cross.norm, stack)?;
                let bank = geometry.project_kv(self, op, &enc, cross)?;
                let branch =
                    geometry.attend_bank(self, op, query, &bank, cross_bias.as_ref(), cross)?;
                let x = self.residual(op, &x, &branch, &cross.norm, stack)?;
                Ok((self.feed_forward(op, x, &layer.core, stack)?, state))
            })?;
            x = next;
            successors.push(state);
        }
        let x = self.finish_stack(&mut op, x, stack)?;
        let logits = self.linear(&decoder.output)?.forward(&mut op, x)?;
        let logits = match &decoder.logits_bias {
            LogitsBias::Parameter(key) => {
                let bias = read_parameter(&mut op, &self.parameter(key)?, FLOAT)?;
                op.add(&logits, &bias)?
            }
            LogitsBias::Zero => op.onnx("Add", &[(&logits).into(), Input::F32(0.)], &[])?,
            LogitsBias::None => logits,
        };
        graph.output("logits", &logits)?;
        for (input, next) in caches.iter().zip(&successors) {
            graph.kv_output(input, next)?;
        }
        graph.finish_component()
    }

    pub(crate) fn parameter(&self, name: &str) -> Result<Parameter> {
        self.tensors
            .get(name)
            .filter(|binding| {
                matches!(binding.storage_dtype,DataType::Float16|DataType::BFloat16|DataType::Float32)
                    && binding.packed_format.is_none()
                    && binding.logical_shape == binding.storage_shape
            })
            .cloned()
            .map(Parameter::new)
            .ok_or_else(|| {
                invalid(format!(
                    "parameter {name:?} must have an original unpacked Float16, BFloat16 or Float32 binding"
                ))
            })
    }

    pub(crate) fn linear(&self, weights: &LinearWeights) -> Result<Linear> {
        if weights.scale.is_some() {
            return Err(invalid(format!(
                "projection {:?} does not accept a separate weight scale",
                weights.weight
            )));
        }
        Linear::new(
            self.parameter(&weights.weight)?,
            weights
                .bias
                .as_deref()
                .map(|name| self.parameter(name))
                .transpose()?,
            FLOAT,
        )
    }

    fn norm(&self, op: &mut OpBuilder<'_>, x: Value, weights: &AffineNorm) -> Result<Value> {
        LayerNorm::new(
            self.parameter(&weights.scale)?,
            Some(self.parameter(&weights.bias)?),
            self.norm_epsilon,
            FLOAT,
        )?
        .forward(op, x)
    }

    fn embed(
        &self,
        op: &mut OpBuilder<'_>,
        ids: &Value,
        positions: Option<&Value>,
        cached: Option<&Value>,
        input: &TokenInput,
    ) -> Result<Value> {
        let token = read_parameter_rows(op, &self.parameter(&input.embedding)?, ids, FLOAT)?;
        let mut token = op.onnx(
            "Mul",
            &[(&token).into(), Input::F32(self.embedding_scale)],
            &[],
        )?;
        if let Some((EmbeddingNormSite::BeforePosition, norm)) = &input.embedding_norm {
            token = self.norm(op, token, norm)?;
        }
        let mut sequential = || -> Result<Value> {
            match positions {
                Some(positions) => Ok(positions.clone()),
                None => sequence_positions(op, ids),
            }
        };
        let pos = match &input.positions {
            AbsolutePositions::Table { weight, offset } => {
                let offset = i64::try_from(*offset)
                    .map_err(|_| invalid("absolute position table offset must fit ONNX Int64"))?;
                let positions = sequential()?;
                let indices = op.onnx("Add", &[(&positions).into(), Input::I64(offset)], &[])?;
                read_parameter_rows(op, &self.parameter(weight)?, &indices, FLOAT)?
            }
            AbsolutePositions::Interpolated { weight } => {
                if cached.is_some() {
                    return Err(invalid(
                        "interpolated positions depend on the full input; use a stateless text graph",
                    ));
                }
                self.interpolate_positions(op, ids, weight)?
            }
            AbsolutePositions::CountedSinusoidal { pad_id } => {
                self.counted_sinusoidal(op, ids, *pad_id, cached)?
            }
            AbsolutePositions::SequentialSinusoidal => {
                let positions = sequential()?;
                self.sequential_sinusoidal(op, &positions)?
            }
        };
        let x = op.add(&token, &pos)?;
        if let Some((EmbeddingNormSite::AfterPosition, norm)) = &input.embedding_norm {
            self.norm(op, x, norm)
        } else {
            Ok(x)
        }
    }

    fn interpolate_positions(
        &self,
        op: &mut OpBuilder<'_>,
        ids: &Value,
        weight: &str,
    ) -> Result<Value> {
        let parameter = self.parameter(weight)?;
        let [1, 1, rows, width] = *parameter.binding().logical_shape.as_slice() else {
            return Err(invalid(
                "interpolated positions require a [1, 1, rows, hidden] table",
            ));
        };
        let rows = i64::try_from(rows).map_err(|_| invalid("position rows must fit ONNX Int64"))?;
        let width =
            i64::try_from(width).map_err(|_| invalid("position width must fit ONNX Int64"))?;
        if rows == 0 || width as usize != self.hidden {
            return Err(invalid(
                "use a nonempty position table with the embedding's hidden width",
            ));
        }
        let table = read_parameter(op, &parameter, FLOAT)?;
        let table = op.reshape_to(&table, &[rows, width])?;
        let length = dimension(op, ids, 1)?;
        let index = op.onnx(
            "Range",
            &[Input::I64(0), (&length).into(), Input::I64(1)],
            &[],
        )?;
        let length = op.cast(&length, FLOAT)?;
        let index = op.cast(&index, FLOAT)?;
        // Keep half-pixel coordinates in the source's Float32 arithmetic.
        let scale = op.onnx("Div", &[Input::F32(rows as f32), (&length).into()], &[])?;
        let shifted = op.onnx("Add", &[(&index).into(), Input::F32(0.5)], &[])?;
        let shifted = op.mul(&shifted, &scale)?;
        let shifted = op.onnx("Sub", &[(&shifted).into(), Input::F32(0.5)], &[])?;
        let shifted = op.onnx(
            "Clip",
            &[
                (&shifted).into(),
                Input::F32(0.),
                Input::F32((rows - 1) as f32),
            ],
            &[],
        )?;
        let floor = op.unary("Floor", &shifted)?;
        let frac = op.sub(&shifted, &floor)?;
        let frac = unsqueeze(op, &frac, &[1])?;
        let rest = op.onnx("Sub", &[Input::F32(1.), (&frac).into()], &[])?;
        let low = op.cast(&floor, DataType::Int64)?;
        let high = op.onnx("Add", &[(&low).into(), Input::I64(1)], &[])?;
        let high = op.onnx("Min", &[(&high).into(), Input::I64(rows - 1)], &[])?;
        let a = op.onnx("Gather", &[(&table).into(), (&low).into()], &[])?;
        let b = op.onnx("Gather", &[(&table).into(), (&high).into()], &[])?;
        let a = op.mul(&a, &rest)?;
        let b = op.mul(&b, &frac)?;
        op.add(&a, &b)
    }

    fn sequential_sinusoidal(&self, op: &mut OpBuilder<'_>, positions: &Value) -> Result<Value> {
        let sine_lanes = self.hidden.div_ceil(2) as i64;
        let lanes = op.onnx(
            "Range",
            &[Input::I64(0), Input::I64(sine_lanes), Input::I64(1)],
            &[],
        )?;
        // The source computes the phases and trigonometry in Float64 before
        // storing the results as Float32. Use the same precision in the graph.
        let lanes = op.cast(&lanes, DataType::Float64)?;
        let width_scale = TensorData::from_raw(
            DataType::Float64,
            vec![],
            (2. / self.hidden as f64).to_le_bytes().to_vec(),
        );
        let base =
            TensorData::from_raw(DataType::Float64, vec![], 10_000_f64.to_le_bytes().to_vec());
        let exponent = op.onnx("Mul", &[(&lanes).into(), Input::Tensor(&width_scale)], &[])?;
        let denominators = op.onnx("Pow", &[Input::Tensor(&base), (&exponent).into()], &[])?;
        let positions = op.cast(positions, DataType::Float64)?;
        let positions = unsqueeze(op, &positions, &[-1])?;
        let phase = op.onnx("Div", &[(&positions).into(), (&denominators).into()], &[])?;
        let sin = op.unary("Sin", &phase)?;
        if self.hidden == 1 {
            return op.cast(&sin, FLOAT);
        }
        let cos_phase = if self.hidden.is_multiple_of(2) {
            phase
        } else {
            op.onnx(
                "Slice",
                &[
                    (&phase).into(),
                    Input::Ints(&[0]),
                    Input::Ints(&[sine_lanes - 1]),
                    Input::Ints(&[-1]),
                ],
                &[],
            )?
        };
        let cos = op.unary("Cos", &cos_phase)?;
        let values = op.onnx(
            "Concat",
            &[(&sin).into(), (&cos).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        op.cast(&values, FLOAT)
    }

    fn counted_sinusoidal(
        &self,
        op: &mut OpBuilder<'_>,
        ids: &Value,
        pad_id: u32,
        cached: Option<&Value>,
    ) -> Result<Value> {
        let half = self.hidden / 2;
        if half < 2 {
            return Err(invalid(format!(
                "counted sine/cosine positions require at least four hidden channels, got {}",
                self.hidden
            )));
        }
        let pad = op.onnx("Equal", &[ids.into(), Input::I64(i64::from(pad_id))], &[])?;
        let keep = op.onnx("Not", &[(&pad).into()], &[])?;
        let valid = op.cast(&keep, DataType::Int64)?;
        let mut index = op.onnx("CumSum", &[(&valid).into(), Input::I64(1)], &[])?;
        if let Some(cached) = cached {
            index = op.add(&index, cached)?;
        }
        let index = op.onnx(
            "Add",
            &[(&index).into(), Input::I64(i64::from(pad_id))],
            &[],
        )?;
        let index = op.cast(&index, FLOAT)?;
        let index = unsqueeze(op, &index, &[-1])?;
        let lane = op.onnx(
            "Range",
            &[Input::I64(0), Input::I64(half as i64), Input::I64(1)],
            &[],
        )?;
        let lane = op.cast(&lane, FLOAT)?;
        let frequency_exponent = (-10_000_f64.ln() / (half - 1) as f64) as f32;
        let exponent = op.onnx(
            "Mul",
            &[(&lane).into(), Input::F32(frequency_exponent)],
            &[],
        )?;
        let frequency = op.unary("Exp", &exponent)?;
        let phase = op.mul(&index, &frequency)?;
        let sin = op.unary("Sin", &phase)?;
        let cos = op.unary("Cos", &phase)?;
        let mut position = op.onnx(
            "Concat",
            &[(&sin).into(), (&cos).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        if !self.hidden.is_multiple_of(2) {
            position = op.onnx(
                "Pad",
                &[(&position).into(), Input::Ints(&[0, 0, 0, 0, 0, 1])],
                &[],
            )?;
        }
        let keep = unsqueeze(op, &keep, &[-1])?;
        op.onnx(
            "Where",
            &[(&keep).into(), (&position).into(), Input::F32(0.)],
            &[],
        )
    }

    fn feed_forward(
        &self,
        op: &mut OpBuilder<'_>,
        residual: Value,
        layer: &Seq2SeqLayer,
        stack: &StackNormalization,
    ) -> Result<Value> {
        let x = self.branch_input(op, &residual, &layer.ffn_norm, stack)?;
        let x = self.linear(&layer.expand)?.forward(op, x)?;
        let x = self.activation.forward(op, x)?;
        let x = self.linear(&layer.contract)?.forward(op, x)?;
        self.residual(op, &residual, &x, &layer.ffn_norm, stack)
    }

    fn branch_input(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        norm: &AffineNorm,
        stack: &StackNormalization,
    ) -> Result<Value> {
        match stack {
            StackNormalization::PostResidual => Ok(x.clone()),
            StackNormalization::PreResidual { .. } => self.norm(op, x.clone(), norm),
        }
    }

    fn residual(
        &self,
        op: &mut OpBuilder<'_>,
        residual: &Value,
        branch: &Value,
        norm: &AffineNorm,
        stack: &StackNormalization,
    ) -> Result<Value> {
        let x = op.add(residual, branch)?;
        match stack {
            StackNormalization::PostResidual => self.norm(op, x, norm),
            StackNormalization::PreResidual { .. } => Ok(x),
        }
    }

    fn finish_stack(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        stack: &StackNormalization,
    ) -> Result<Value> {
        match stack {
            StackNormalization::PostResidual => Ok(x),
            StackNormalization::PreResidual { output } => self.norm(op, x, output),
        }
    }

    fn geometry(&self, heads: usize, placement: AttentionScale) -> Result<HeadGeometry> {
        if heads == 0
            || self.hidden == 0
            || !self.hidden.is_multiple_of(heads)
            || i64::try_from(self.hidden).is_err()
            || !self.embedding_scale.is_finite()
            || self.embedding_scale <= 0.
        {
            return Err(invalid(format!(
                "invalid hidden width {}, head count {heads}, or embedding scale {}; check stack geometry",
                self.hidden, self.embedding_scale,
            )));
        }
        let width = self.hidden / heads;
        Ok(HeadGeometry {
            heads: heads as i64,
            width: width as i64,
            scale: (width as f64).sqrt().recip() as f32,
            placement,
        })
    }
}

struct HeadGeometry {
    heads: i64,
    width: i64,
    scale: f32,
    placement: AttentionScale,
}

impl HeadGeometry {
    fn split(&self, op: &mut OpBuilder<'_>, projected: &Value) -> Result<Value> {
        let x = op.reshape_to(projected, &[0, 0, self.heads, self.width])?;
        op.transpose(&x, &[0, 2, 1, 3])
    }

    fn project_kv(
        &self,
        model: &AbsoluteSequence,
        op: &mut OpBuilder<'_>,
        source: &Value,
        weights: &AttentionWeights,
    ) -> Result<[Value; 2]> {
        let k = model.linear(&weights.key)?.forward(op, source.clone())?;
        let k = self.split(op, &k)?;
        let v = model.linear(&weights.value)?.forward(op, source.clone())?;
        let v = self.split(op, &v)?;
        Ok([k, v])
    }

    fn attend_bank(
        &self,
        model: &AbsoluteSequence,
        op: &mut OpBuilder<'_>,
        query: Value,
        [k, v]: &[Value; 2],
        additive_bias: Option<&Value>,
        weights: &AttentionWeights,
    ) -> Result<Value> {
        let q = model.linear(&weights.query)?.forward(op, query)?;
        let q = if matches!(self.placement, AttentionScale::Query) {
            op.onnx("Mul", &[(&q).into(), Input::F32(self.scale)], &[])?
        } else {
            q
        };
        let q = self.split(op, &q)?;
        let k = op.transpose(k, &[0, 1, 3, 2])?;
        let mut scores = op.matmul(&q, &k)?;
        if matches!(self.placement, AttentionScale::Scores) {
            scores = op.onnx("Mul", &[(&scores).into(), Input::F32(self.scale)], &[])?;
        }
        if let Some(bias) = additive_bias {
            scores = op.add(&scores, bias)?;
        }
        let probabilities = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let x = op.matmul(&probabilities, v)?;
        let x = op.transpose(&x, &[0, 2, 1, 3])?;
        let x = op.reshape_to(&x, &[0, 0, self.heads * self.width])?;
        model.linear(&weights.output)?.forward(op, x)
    }
}
