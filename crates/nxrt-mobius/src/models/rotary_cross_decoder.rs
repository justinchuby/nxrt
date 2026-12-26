//! Rotary causal text decoder with positioned external memory.

use super::{
    absolute_seq2seq::{additive_mask, causal_visibility, dimension, key_visibility},
    dense::Rotary,
    positioned_memory::PositionedMemory,
    windowed_waveform_encoder::WindowedWaveformEncoder,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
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
        let z = sdpa(
            op,
            &q,
            &k,
            &v,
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
    /// Split the layer at its projected rows for runtimes that cannot yet prove
    /// the complete rotary decoder as a single stateful invocation.
    pub fn build_self_attention_parts(&self, layer: usize, limits: Limits) -> Result<[Graph; 2]> {
        let block = self.layers.get(layer).ok_or_else(|| {
            MobiusError::InvalidArgument(format!(
                "decoder layer {layer} is outside 0..{}",
                self.layers.len()
            ))
        })?;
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
        let dtype = DataType::Float32;
        let mut project = GraphBuilder::new(limits);
        let batch = project.symbol("batch")?;
        let chunk = project.symbol("chunk")?;
        let x = project.input(
            "hidden_states",
            dtype,
            vec![batch, chunk, attn.query.input_width().into()],
        )?;
        let position = project.input("position_ids", DataType::Int64, vec![batch, chunk])?;
        let mut op = project.ops();
        let x = block.self_norm.forward(&mut op, x)?;
        let q = attn.query.forward(&mut op, x.clone())?;
        let k = attn.key.forward(&mut op, x.clone())?;
        let v = attn.value.forward(&mut op, x)?;
        let (cos, sin) = self.rotary.phases(&mut op, &position)?;
        let q = self.rotary.rotate(&mut op, &q, &cos, &sin, qh)?;
        let k = self.rotary.rotate(&mut op, &k, &cos, &sin, kh)?;
        let mut split = |x, heads| {
            let x = op.reshape_to(x, &[0, 0, heads, d])?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        let rows = [split(&q, qh_i)?, split(&k, kh_i)?, split(&v, kh_i)?];
        for (name, row) in ["query", "key", "value"].into_iter().zip(rows) {
            project.output(name, &row)?;
        }

        let mut read = GraphBuilder::new(limits);
        let batch = read.symbol("batch")?;
        let chunk = read.symbol("chunk")?;
        let total = read.symbol("history_after_append")?;
        let q = read.input("query", dtype, vec![batch, qh.into(), chunk, head.into()])?;
        let k = read.input("key", dtype, vec![batch, kh.into(), chunk, head.into()])?;
        let v = read.input("value", dtype, vec![batch, kh.into(), chunk, head.into()])?;
        let mask = read.input(
            "attention_mask",
            DataType::Bool,
            vec![batch, 1.into(), chunk, total],
        )?;
        let past = read.kv_state_input("past")?;
        let mut op = read.ops();
        let present = past.append(&mut op, &k, &v)?;
        let y = present.attention(&mut op, &q, Some(&mask))?;
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        let y = op.reshape_to(&y, &[0, 0, w])?;
        let y = attn.output.forward(&mut op, y)?;
        read.output("attention_update", &y)?;
        read.kv_state_output("present", &present)?;
        Ok([project.finish()?, read.finish()?])
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let [_, memory_width] = self.memory.positions.binding().logical_shape.as_slice() else {
            return Err(MobiusError::InvalidArgument(
                "cross-attention needs a [position, encoder_width] table".into(),
            ));
        };
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let audio = graph.symbol("audio_frames")?;
        let text = text_inputs(&mut graph, batch)?;
        let memory = graph.input(
            "encoder_hidden_states",
            DataType::Float32,
            vec![batch, audio, (*memory_width).into()],
        )?;
        let audio_mask =
            graph.input("encoder_attention_mask", DataType::Bool, vec![batch, audio])?;
        self.finish_logits(graph, text, memory, audio_mask)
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
        let text = text_inputs(&mut graph, batch)?;
        self.finish_logits(graph, text, memory, mask)
    }

    fn finish_logits(
        &self,
        mut graph: GraphBuilder,
        (ids, text_mask): (Value, Value),
        memory: Value,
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
        let mut op = graph.ops();
        let n = dimension(&mut op, &ids, 1)?;
        let axis = op.onnx("Range", &[Input::I64(0), (&n).into(), Input::I64(1)], &[])?;
        let causal = causal_visibility(&mut op, &axis, &axis)?;
        let valid = key_visibility(&mut op, &text_mask)?;
        let keep = op.onnx("And", &[(&causal).into(), (&valid).into()], &[])?;
        let text_mask = additive_mask(&mut op, &keep)?;
        let keep = key_visibility(&mut op, &audio_mask)?;
        let audio_mask = additive_mask(&mut op, &keep)?;
        let ids_shape = op.shape(&ids)?;
        let positions = op.onnx("Expand", &[(&axis).into(), (&ids_shape).into()], &[])?;
        let (cos, sin) = self.rotary.phases(&mut op, &positions)?;
        let memory = self.memory.forward(&mut op, memory)?;
        let mut x = read_parameter_rows(&mut op, &self.words, &ids, DataType::Float32)?;
        let self_context = AttentionContext {
            query_heads: q_heads,
            kv_heads,
            mask: &text_mask,
            phases: Some((&self.rotary, &cos, &sin)),
        };
        let cross_context = AttentionContext {
            mask: &audio_mask,
            phases: None,
            ..self_context
        };
        for (i, layer) in self.layers.iter().enumerate() {
            x = op.with_scope(format!("layers/{i}"), |op| {
                let z = layer.self_norm.forward(op, x.clone())?;
                let y = layer.self_attention.forward(op, z, None, self_context)?;
                let x = op.add(&x, &y)?;
                let z = layer.cross_norm.forward(op, x.clone())?;
                let y = layer
                    .cross_attention
                    .forward(op, z, Some(&memory), cross_context)?;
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
        graph.finish()
    }
}

fn text_inputs(graph: &mut GraphBuilder, batch: Dim) -> Result<(Value, Value)> {
    let seq = graph.symbol("sequence")?;
    let ids = graph.input("input_ids", DataType::Int64, vec![batch, seq])?;
    let mask = graph.input("attention_mask", DataType::Int64, vec![batch, seq])?;
    Ok((ids, mask))
}
