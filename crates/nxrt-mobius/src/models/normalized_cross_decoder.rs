//! Tied causal decoder with normalized self- and cross-attention.
use super::{
    clipped_swiglu::ClippedSwiGlu, conformer_attention::narrow_rms,
    normalized_cross_attention::NormalizedCrossAttention, normalized_qkv::SplitRotary,
    rounded_causal_attention::RoundedCausalAttention,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::ComponentArtifact,
    nn::{Linear, Projection3, ProjectionValues, read_parameter},
};
use nxrt_ir::{Attribute, DataType};

pub struct NormalizedCrossDecoderLayer {
    pub self_norm: Parameter,
    pub self_qkv: Projection3,
    pub self_head_norms: [Parameter; 2],
    pub self_output: Linear,
    pub cross_norm: Parameter,
    pub cross: NormalizedCrossAttention,
    pub ffn_norm: Parameter,
    pub ffn: ClippedSwiGlu,
}

/// Unpadded chronological text chunks with explicit self KV feedback.
/// Cross K/V is projected from read-only encoder memory on every call.
pub fn build_normalized_cross_decoder(
    attention: &RoundedCausalAttention,
    rotary: &SplitRotary,
    layers: &[NormalizedCrossDecoderLayer],
    embedding: Parameter,
    final_norm: &Parameter,
    epsilon: f32,
    limits: Limits,
) -> Result<ComponentArtifact> {
    attention.validate()?;
    let dtype = attention.dtype;
    let width = attention.width.get();
    let q = attention.heads.get() * width;
    let kv = attention.kv_heads.get() * width;
    let readout = Linear::new(embedding.clone(), None, DataType::Float32)?;
    let hidden = readout.input_width();
    let memory_width = layers
        .first()
        .map(|l| l.cross.key.input_width())
        .ok_or_else(|| {
            MobiusError::InvalidArgument(
                "normalized cross decoder requires at least one layer".into(),
            )
        })?;
    if attention.window.is_some()
        || !epsilon.is_finite()
        || epsilon <= 0.
        || rotary.width() != width
        || final_norm.binding().logical_shape != [hidden]
        || layers.iter().any(|l| {
            l.self_qkv.input_width() != hidden
                || l.self_qkv.output_widths() != [q, kv, kv]
                || [l.self_output.input_width(), l.self_output.output_width()] != [q, hidden]
                || l.self_head_norms
                    .iter()
                    .any(|p| p.binding().logical_shape != [width])
                || [&l.self_norm, &l.cross_norm, &l.ffn_norm]
                    .iter()
                    .any(|p| p.binding().logical_shape != [hidden])
                || l.cross.dtype != dtype
                || l.cross.query.input_width() != hidden
                || l.cross.key.input_width() != memory_width
                || !l.ffn.accepts(hidden, dtype)
        })
    {
        return Err(MobiusError::InvalidArgument(
            "normalized cross decoder requires full-history self-attention, nonempty matching layers, full-head rotary and a tied readout".into(),
        ));
    }
    for l in layers {
        l.cross.validate()?;
    }
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("batch")?;
    let tokens = graph.symbol("tokens")?;
    let frames = graph.symbol("encoder_frames")?;
    let past_tokens = graph.symbol("past_tokens")?;
    let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
    let pos = graph.input("position_ids", DataType::Int64, vec![batch, tokens])?;
    let memory = graph.input(
        "encoder_memory",
        dtype,
        vec![batch, frames, memory_width.into()],
    )?;
    let mask = graph.input(
        "output_attention_mask",
        DataType::Int32,
        vec![batch, frames],
    )?;
    let op = &mut graph.ops();
    let table = read_parameter(op, &embedding, dtype)?;
    let mut x = op.onnx(
        "Gather",
        &[(&table).into(), (&ids).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    let mut feedback = Vec::with_capacity(layers.len());
    for (i, l) in layers.iter().enumerate() {
        let past = attention.declare(
            &mut graph,
            &format!("self_attention.{i}"),
            i,
            batch,
            past_tokens,
        )?;
        let (y, next) = graph.ops().with_scope(format!("layers/{i}"), |op| {
            let h = narrow_rms(op, &x, &l.self_norm, dtype, epsilon)?;
            let h = op.cast(&h, DataType::Float32)?;
            let p = l.self_qkv.forward(op, h)?;
            let mut project = |p: &crate::builder::Value, heads: usize| {
                let p = op.cast(p, dtype)?;
                op.reshape_to(&p, &[0, 0, heads as i64, width as i64])
            };
            let query = project(&p.query, attention.heads.get())?;
            let key = project(&p.key, attention.kv_heads.get())?;
            let value = project(&p.value, attention.kv_heads.get())?;
            let query = narrow_rms(op, &query, &l.self_head_norms[0], dtype, epsilon)?;
            let key = narrow_rms(op, &key, &l.self_head_norms[1], dtype, epsilon)?;
            let p = rotary.forward(op, ProjectionValues { query, key, value }, &pos, dtype)?;
            let (h, next) = attention.forward(op, [p.query, p.key, p.value], &past)?;
            let h = op.cast(&h, DataType::Float32)?;
            let h = l.self_output.forward(op, h)?;
            let h = op.cast(&h, dtype)?;
            let x = op.add(&x, &h)?;
            let h = narrow_rms(op, &x, &l.cross_norm, dtype, epsilon)?;
            let bank = l.cross.project_memory(op, &memory)?;
            let h = l.cross.attend(op, &h, &bank, &mask)?;
            let x = op.add(&x, &h)?;
            let h = narrow_rms(op, &x, &l.ffn_norm, dtype, epsilon)?;
            let h = l.ffn.forward(op, h)?;
            Ok((op.add(&x, &h)?, next))
        })?;
        x = y;
        feedback.push((past, next));
    }
    let op = &mut graph.ops();
    let x = narrow_rms(op, &x, final_norm, dtype, epsilon)?;
    let x = op.cast(&x, DataType::Float32)?;
    let logits = readout.forward(op, x)?;
    let logits = op.cast(&logits, dtype)?;
    graph.output("logits", &logits)?;
    for (past, next) in feedback {
        graph.kv_output(&past, &next)?;
    }
    graph.finish_component()
}
