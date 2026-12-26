//! Rotary causal text decoder with positioned external memory.

use super::{
    absolute_seq2seq::{additive_mask, causal_visibility, dimension, key_visibility},
    dense::Rotary,
    positioned_memory::PositionedMemory,
    windowed_waveform_encoder::WindowedWaveformEncoder,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, KvState, Limits, Module, OpBuilder, Parameter, Value},
    functional::{SdpaLayout, SdpaOptions, sdpa},
    nn::{Activation, LayerNorm, Linear, ProjectionPair, read_parameter_rows},
};
use nxrt_ir::{DataType, Dim, Graph};
use std::num::NonZeroUsize;

pub struct DecoderAttention {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
}

#[derive(Clone, Copy)]
struct AttentionContext<'a> {
    query_heads: i64,
    kv_heads: i64,
    mask: &'a Value,
    phases: Option<(&'a Rotary, &'a Value, &'a Value)>,
}

impl DecoderAttention {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        text: Value,
        memory: Option<&Value>,
        context: AttentionContext<'_>,
    ) -> Result<Value> {
        let input = memory.unwrap_or(&text);
        let k = self.key.forward(op, input.clone())?;
        let v = self.value.forward(op, input.clone())?;
        let q = self.query.forward(op, text)?;
        let (q, k) = if let Some((rotary, cos, sin)) = context.phases {
            (
                rotary.rotate(op, &q, cos, sin, context.query_heads as usize)?,
                rotary.rotate(op, &k, cos, sin, context.kv_heads as usize)?,
            )
        } else {
            (q, k)
        };
        self.attend(op, &q, &k, &v, context)
    }

    fn attend(
        &self,
        op: &mut OpBuilder<'_>,
        q: &Value,
        k: &Value,
        v: &Value,
        context: AttentionContext<'_>,
    ) -> Result<Value> {
        let z = sdpa(
            op,
            q,
            k,
            v,
            SdpaOptions {
                layout: SdpaLayout::Packed {
                    query_heads: context.query_heads,
                    kv_heads: context.kv_heads,
                },
                mask: Some(context.mask),
                scale: None,
                right_aligned_causal: None,
            },
        )?;
        self.output.forward(op, z)
    }
}

pub struct RotaryCrossBlock {
    pub self_norm: LayerNorm,
    pub self_attention: DecoderAttention,
    pub cross_norm: LayerNorm,
    pub cross_attention: DecoderAttention,
    pub mlp_norm: LayerNorm,
    /// Original storage order: value channels, then gate channels.
    pub value_gate: ProjectionPair,
    pub mlp_down: Linear,
    pub activation: Activation,
}

pub struct RotaryCrossDecoder {
    pub words: Parameter,
    pub memory: PositionedMemory,
    pub query_heads: NonZeroUsize,
    pub kv_heads: NonZeroUsize,
    pub rotary: Rotary,
    pub layers: Vec<RotaryCrossBlock>,
    pub final_norm: LayerNorm,
    pub logits: Linear,
}

impl RotaryCrossDecoder {
    /// Project the acoustic memory once and use the resulting K/V tensors in
    /// successive decoder chunks. Only self-attention history is mutable.
    pub fn build_with_projected_memory(&self, limits: Limits) -> Result<[Graph; 2]> {
        let mut project = GraphBuilder::new(limits);
        let batch = project.symbol("batch")?;
        let audio = project.symbol("audio_frames")?;
        let memory = self.memory_input(&mut project, batch, audio)?;
        let mut op = project.ops();
        let memory = self.memory.forward(&mut op, memory)?;
        let pairs = self
            .layers
            .iter()
            .map(|layer| {
                let attn = &layer.cross_attention;
                Ok([
                    attn.key.forward(&mut op, memory.clone())?,
                    attn.value.forward(&mut op, memory.clone())?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        for (i, pair) in pairs.iter().enumerate() {
            for (role, value) in ["key", "value"].into_iter().zip(pair) {
                project.output(&format!("cross.{i}.{role}"), value)?;
            }
        }

        let mut decode = GraphBuilder::new(limits);
        let batch = decode.symbol("batch")?;
        let audio = decode.symbol("audio_frames")?;
        let text = text_inputs(&mut decode, batch, true)?;
        let pairs = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, layer)| {
                let attn = &layer.cross_attention;
                Ok([
                    decode.input(
                        &format!("cross.{i}.key"),
                        DataType::Float32,
                        vec![batch, audio, attn.key.output_width().into()],
                    )?,
                    decode.input(
                        &format!("cross.{i}.value"),
                        DataType::Float32,
                        vec![batch, audio, attn.value.output_width().into()],
                    )?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        let mask = decode.input("encoder_attention_mask", DataType::Bool, vec![batch, audio])?;
        Ok([
            project.finish()?,
            self.finish_logits(decode, text, AcousticMemory::Projected(pairs), mask)?,
        ])
    }

    /// Project, rotate and attend in one component. The runtime may place
    /// the tensor regions and opaque history operations independently.
    pub fn build_self_attention(&self, layer: usize, limits: Limits) -> Result<Graph> {
        let block = self.layers.get(layer).ok_or_else(|| {
            MobiusError::InvalidArgument(format!(
                "decoder layer {layer} is outside 0..{}",
                self.layers.len()
            ))
        })?;
        let dtype = DataType::Float32;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let chunk = graph.symbol("chunk")?;
        let x = graph.input(
            "hidden_states",
            dtype,
            vec![
                batch,
                chunk,
                block.self_attention.query.input_width().into(),
            ],
        )?;
        let position = graph.input("position_ids", DataType::Int64, vec![batch, chunk])?;
        let total = graph.symbol("history_after_append")?;
        let mask = graph.input(
            "attention_mask",
            DataType::Bool,
            vec![batch, 1.into(), chunk, total],
        )?;
        let past = graph.kv_state_input("past")?;
        let (y, present) =
            self.feedback_attention(&mut graph.ops(), block, x, &position, &mask, &past)?;
        graph.output("attention_update", &y)?;
        graph.kv_state_output("present", &present)?;
        graph.finish()
    }

    fn feedback_attention(
        &self,
        op: &mut OpBuilder<'_>,
        block: &RotaryCrossBlock,
        x: Value,
        position: &Value,
        mask: &Value,
        past: &KvState,
    ) -> Result<(Value, KvState)> {
        let attn = &block.self_attention;
        let invalid =
            || MobiusError::InvalidArgument("invalid self-attention head geometry".into());
        let qh = self.query_heads.get();
        let kh = self.kv_heads.get();
        let q_width = attn.query.output_width();
        let head = q_width / qh;
        let kv_width = head.checked_mul(kh).ok_or_else(invalid)?;
        if head == 0
            || !q_width.is_multiple_of(qh)
            || !qh.is_multiple_of(kh)
            || [attn.key.output_width(), attn.value.output_width()] != [kv_width; 2]
            || attn.output.input_width() != q_width
        {
            return Err(invalid());
        }
        let [qh_i, kh_i, d, w] =
            [qh, kh, head, q_width].map(|n| i64::try_from(n).map_err(|_| invalid()));
        let (qh_i, kh_i, d, w) = (qh_i?, kh_i?, d?, w?);
        let x = block.self_norm.forward(op, x)?;
        let q = attn.query.forward(op, x.clone())?;
        let k = attn.key.forward(op, x.clone())?;
        let v = attn.value.forward(op, x)?;
        let (q, k) = self.rotary.rotate_pair(op, position, (&q, qh), (&k, kh))?;
        let mut split = |x, heads| {
            let x = op.reshape_to(x, &[0, 0, heads, d])?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        let [q, k, v] = [split(&q, qh_i)?, split(&k, kh_i)?, split(&v, kh_i)?];
        let present = past.append(op, &k, &v)?;
        let y = present.attention(op, &q, Some(mask))?;
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        let y = op.reshape_to(&y, &[0, 0, w])?;
        Ok((attn.output.forward(op, y)?, present))
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        self.build_decoder(limits, false)
    }

    /// Append one opaque self-attention history per layer and emit its successor.
    pub fn build_with_history(&self, limits: Limits) -> Result<Graph> {
        self.build_decoder(limits, true)
    }

    fn build_decoder(&self, limits: Limits, history: bool) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let audio = graph.symbol("audio_frames")?;
        let text = text_inputs(&mut graph, batch, history)?;
        let memory = self.memory_input(&mut graph, batch, audio)?;
        let audio_mask =
            graph.input("encoder_attention_mask", DataType::Bool, vec![batch, audio])?;
        self.finish_logits(graph, text, AcousticMemory::Raw(memory), audio_mask)
    }

    fn memory_input(&self, graph: &mut GraphBuilder, batch: Dim, audio: Dim) -> Result<Value> {
        let [_, memory_width] = self.memory.positions.binding().logical_shape.as_slice() else {
            return Err(MobiusError::InvalidArgument(
                "cross-attention needs a [position, encoder_width] table".into(),
            ));
        };
        graph.input(
            "encoder_hidden_states",
            DataType::Float32,
            vec![batch, audio, (*memory_width).into()],
        )
    }

    /// Connect waveform encoder states and their Boolean mask directly to the decoder.
    pub fn build_from_waveform(
        &self,
        encoder: &WindowedWaveformEncoder,
        limits: Limits,
    ) -> Result<Graph> {
        if self.memory.positions.binding().logical_shape.get(1)
            != Some(&encoder.frontend.projection.output_width())
        {
            return Err(MobiusError::InvalidArgument(
                "waveform encoder output width must match the decoder's audio position table"
                    .into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let (memory, mask) = encoder.forward(&mut graph, "audio_sample_mask")?;
        let batch = graph.symbol("batch")?;
        let text = text_inputs(&mut graph, batch, false)?;
        self.finish_logits(graph, text, AcousticMemory::Raw(memory), mask)
    }

    fn finish_logits(
        &self,
        mut graph: GraphBuilder,
        text: TextInputs,
        memory: AcousticMemory,
        audio_mask: Value,
    ) -> Result<Graph> {
        let bad_heads = || {
            MobiusError::InvalidArgument(
                "rotary cross decoder needs Int64 query and KV heads with exact grouping".into(),
            )
        };
        let q_heads = i64::try_from(self.query_heads.get()).map_err(|_| bad_heads())?;
        let kv_heads = i64::try_from(self.kv_heads.get()).map_err(|_| bad_heads())?;
        if q_heads % kv_heads != 0 {
            return Err(bad_heads());
        }
        let TextInputs {
            ids,
            mask,
            position,
        } = text;
        let past = if position.is_some() {
            (0..self.layers.len())
                .map(|i| graph.kv_state_input(&format!("past.{i}")))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let mut op = graph.ops();
        let prefix = if position.is_none() {
            let n = dimension(&mut op, &ids, 1)?;
            let axis = op.onnx("Range", &[Input::I64(0), (&n).into(), Input::I64(1)], &[])?;
            let causal = causal_visibility(&mut op, &axis, &axis)?;
            let valid = key_visibility(&mut op, &mask)?;
            let keep = op.onnx("And", &[(&causal).into(), (&valid).into()], &[])?;
            let ids_shape = op.shape(&ids)?;
            let positions = op.onnx("Expand", &[(&axis).into(), (&ids_shape).into()], &[])?;
            let (cos, sin) = self.rotary.phases(&mut op, &positions)?;
            Some((additive_mask(&mut op, &keep)?, cos, sin))
        } else {
            None
        };
        let keep = key_visibility(&mut op, &audio_mask)?;
        let audio_mask = additive_mask(&mut op, &keep)?;
        let memory = match memory {
            AcousticMemory::Raw(x) => AcousticMemory::Raw(self.memory.forward(&mut op, x)?),
            projected => projected,
        };
        let mut x = read_parameter_rows(&mut op, &self.words, &ids, DataType::Float32)?;
        let cross_context = AttentionContext {
            query_heads: q_heads,
            kv_heads,
            mask: &audio_mask,
            phases: None,
        };
        let mut next = Vec::with_capacity(past.len());
        for (i, layer) in self.layers.iter().enumerate() {
            x = op.with_scope(format!("layers/{i}"), |op| {
                let y = if let Some((bias, cos, sin)) = &prefix {
                    let context = AttentionContext {
                        mask: bias,
                        phases: Some((&self.rotary, cos, sin)),
                        ..cross_context
                    };
                    let z = layer.self_norm.forward(op, x.clone())?;
                    layer.self_attention.forward(op, z, None, context)?
                } else {
                    let position = position.as_ref().ok_or_else(|| {
                        MobiusError::InvalidArgument(
                            "decoder history requires explicit positions".into(),
                        )
                    })?;
                    let (update, successor) =
                        self.feedback_attention(op, layer, x.clone(), position, &mask, &past[i])?;
                    next.push(successor);
                    update
                };
                let x = op.add(&x, &y)?;
                let z = layer.cross_norm.forward(op, x.clone())?;
                let attn = &layer.cross_attention;
                let y = match &memory {
                    AcousticMemory::Raw(memory) => {
                        attn.forward(op, z, Some(memory), cross_context)?
                    }
                    AcousticMemory::Projected(pairs) => {
                        let [k, v] = &pairs[i];
                        let q = attn.query.forward(op, z)?;
                        attn.attend(op, &q, k, v, cross_context)?
                    }
                };
                let x = op.add(&x, &y)?;
                let z = layer.mlp_norm.forward(op, x.clone())?;
                let (value, gate) = layer.value_gate.forward(op, z)?;
                let y = layer.activation.gated(op, gate, value)?;
                let y = layer.mlp_down.forward(op, y)?;
                op.add(&x, &y)
            })?;
        }

        let x = self.final_norm.forward(&mut op, x)?;
        let logits = self.logits.forward(&mut op, x)?;
        graph.output("logits", &logits)?;
        for (i, state) in next.iter().enumerate() {
            graph.kv_state_output(&format!("present.{i}"), state)?;
        }
        graph.finish()
    }
}

enum AcousticMemory {
    Raw(Value),
    Projected(Vec<[Value; 2]>),
}

struct TextInputs {
    ids: Value,
    mask: Value,
    position: Option<Value>,
}

fn text_inputs(graph: &mut GraphBuilder, batch: Dim, history: bool) -> Result<TextInputs> {
    let seq = graph.symbol("sequence")?;
    let ids = graph.input("input_ids", DataType::Int64, vec![batch, seq])?;
    let (mask, position) = if history {
        let total = graph.symbol("history_after_append")?;
        let mask = graph.input(
            "attention_mask",
            DataType::Bool,
            vec![batch, 1.into(), seq, total],
        )?;
        let position = graph.input("position_ids", DataType::Int64, vec![batch, seq])?;
        (mask, Some(position))
    } else {
        (
            graph.input("attention_mask", DataType::Int64, vec![batch, seq])?,
            None,
        )
    };
    Ok(TextInputs {
        ids,
        mask,
        position,
    })
}
