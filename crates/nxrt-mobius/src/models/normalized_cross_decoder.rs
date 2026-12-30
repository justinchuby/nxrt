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
use std::num::NonZeroUsize;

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

/// The tensor interface is for stand-alone replay. The paired interface
/// consumes encoder-owned immutable projections and advances opaque history.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DecoderMemory {
    ProjectOnDemand,
    Prepared,
}

/// Unpadded chronological text chunks with explicit self KV feedback.
/// Prepared mode reads opaque history and projected audio. Standalone mode
/// projects encoder memory on demand and exposes tensor feedback.
pub fn build_normalized_cross_decoder(
    attention: &RoundedCausalAttention,
    rotary: &SplitRotary,
    layers: &[NormalizedCrossDecoderLayer],
    embedding: Parameter,
    (final_norm, epsilon): (&Parameter, f32),
    memory_mode: DecoderMemory,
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
    let prepared = memory_mode == DecoderMemory::Prepared;
    let memory = (!prepared)
        .then(|| {
            graph.input(
                "encoder_memory",
                dtype,
                vec![batch, frames, memory_width.into()],
            )
        })
        .transpose()?;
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
    let mut successors = Vec::new();
    let mut feedback = Vec::with_capacity(layers.len());
    for (i, l) in layers.iter().enumerate() {
        let native = if prepared {
            Some((
                graph.kv_state_input(&format!("history.{i}"))?,
                graph.kv_state_input(&format!("memory.{i}"))?,
            ))
        } else {
            None
        };
        let past = (!prepared)
            .then(|| {
                attention.declare(
                    &mut graph,
                    &format!("self_attention.{i}"),
                    i,
                    batch,
                    past_tokens,
                )
            })
            .transpose()?;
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
            let (h, next) = if let Some((history, _)) = &native {
                // Preserve eager BF16 score/probability rounding. KVRead exposes
                // chronological values without prescribing storage to an EP.
                let mut head_major = |v: &crate::builder::Value| {
                    let x = op.cast(v, DataType::Float32)?;
                    op.transpose(&x, &[0, 2, 1, 3])
                };
                let q = head_major(&p.query)?;
                let k = head_major(&p.key)?;
                let v = head_major(&p.value)?;
                let [pk, pv] = history.read(op)?;
                let mut extend = |prior: &crate::builder::Value, row: &crate::builder::Value| {
                    op.onnx(
                        "Concat",
                        &[prior.into(), row.into()],
                        &[("axis", Attribute::Int(2))],
                    )
                };
                let full_k = extend(&pk, &k)?;
                let full_v = extend(&pv, &v)?;
                successors.push((format!("key.{i}"), k));
                successors.push((format!("value.{i}"), v));
                let (k, v) = (full_k, full_v);
                let end = op.axis_extent(&k, 2)?;
                let indices = op.onnx("Range", &[0i64.into(), (&end).into(), 1i64.into()], &[])?;
                let positions = op.memo_value(&pos, b"causal/positions".to_vec(), |op| {
                    op.onnx(
                        "Unsqueeze",
                        &[(&pos).into(), crate::builder::Input::Ints(&[1, 3])],
                        &[],
                    )
                })?;
                let keep = op.onnx(
                    "LessOrEqual",
                    &[(&indices).into(), (&positions).into()],
                    &[],
                )?;

                (attention.score(op, q, [&k, &v], keep)?, None)
            } else {
                let prior = past.as_ref().ok_or_else(|| {
                    MobiusError::InvalidArgument(
                        "supply tensor history for stand-alone cross decoder".into(),
                    )
                })?;
                let (context, next) = attention.forward(op, [p.query, p.key, p.value], prior)?;
                (context, Some(next))
            };
            let h = op.cast(&h, DataType::Float32)?;
            let h = l.self_output.forward(op, h)?;
            let h = op.cast(&h, dtype)?;
            let x = op.add(&x, &h)?;
            let h = narrow_rms(op, &x, &l.cross_norm, dtype, epsilon)?;
            let bank = if let Some((_, memory)) = &native {
                let [key, value] = memory.read(op)?;
                op.read_only_kv(&key, &value)?
            } else {
                l.cross.project_memory(
                    op,
                    memory.as_ref().ok_or_else(|| {
                        MobiusError::InvalidArgument(
                            "supply encoder memory for cross attention".into(),
                        )
                    })?,
                )?
            };
            let h = l.cross.attend(op, &h, &bank, &mask)?;
            let x = op.add(&x, &h)?;
            let h = narrow_rms(op, &x, &l.ffn_norm, dtype, epsilon)?;
            let h = l.ffn.forward(op, h)?;
            Ok((op.add(&x, &h)?, next))
        })?;
        x = y;
        feedback.extend(past.zip(next));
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
    for (name, successor) in successors {
        graph.output(&name, &successor)?;
    }
    graph.finish_component()
}

/// State mutation is a separate publication step. Each operand is an actual
/// graph feed, so no projection proof is needed for an arbitrary producer.
pub fn build_kv_commit(
    depth: NonZeroUsize,
    heads: NonZeroUsize,
    width: NonZeroUsize,
    limits: Limits,
) -> Result<ComponentArtifact> {
    let mut graph = GraphBuilder::new(limits);
    let batch = 1usize.into(); // One independently owned stream per state.
    let rows = graph.symbol("rows")?;
    for i in 0..depth.get() {
        let prior = graph.kv_state_input(&format!("prior.{i}"))?;
        let dims = vec![batch, heads.get().into(), rows, width.get().into()];
        let key = graph.input(&format!("key.{i}"), DataType::Float32, dims.clone())?;
        let value = graph.input(&format!("value.{i}"), DataType::Float32, dims)?;
        let next = prior.append(&mut graph.ops(), &key, &value)?;
        graph.kv_state_output(&format!("next.{i}"), &next)?;
    }
    graph.finish_component()
}
