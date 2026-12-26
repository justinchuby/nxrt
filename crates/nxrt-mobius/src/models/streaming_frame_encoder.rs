//! Causal frame transformer with source-precision arithmetic and bounded KV feedback.
use super::{
    clipped_swiglu::ClippedSwiGlu, normalized_qkv::SplitRotary,
    rounded_causal_attention::RoundedCausalAttention,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    component::ComponentArtifact,
    nn::{Linear, Projection3, ProjectionValues, read_parameter, unit_rms_norm},
    state::KvSpec,
};
use nxrt_ir::DataType;

pub struct StreamingFrameLayer {
    pub attention_norm: Parameter,
    pub projections: Projection3,
    pub readout: Linear,
    pub ffn_norm: Parameter,
    pub ffn: ClippedSwiGlu,
}

/// Importers supply original projections and scale parameters. Position IDs
/// are chronological across calls, independent of the retained cache length.
pub fn build_streaming_frame_encoder(
    attention: &RoundedCausalAttention,
    rotary: &SplitRotary,
    epsilon: f32,
    layers: &[StreamingFrameLayer],
    final_norm: &Parameter,
    limits: Limits,
) -> Result<ComponentArtifact> {
    attention.validate()?;
    let window = attention.window.ok_or_else(|| {
        MobiusError::InvalidArgument(
            "streaming frame encoder requires a finite local attention window".into(),
        )
    })?;
    let [hidden] = final_norm.binding().logical_shape.as_slice() else {
        return Err(MobiusError::InvalidArgument(
            "streaming frame encoder final norm requires one scale per hidden feature".into(),
        ));
    };
    let hidden = *hidden;
    let head_width = attention.width.get();
    let q = attention.heads.get() * head_width;
    let kv = attention.kv_heads.get() * head_width;
    let dtype = attention.dtype;
    if hidden == 0
        || layers.is_empty()
        || !epsilon.is_finite()
        || epsilon <= 0.
        || rotary.width() != head_width
        || layers.iter().any(|layer| {
            layer.attention_norm.binding().logical_shape != [hidden]
                || layer.ffn_norm.binding().logical_shape != [hidden]
                || layer.projections.input_width() != hidden
                || layer.projections.output_widths() != [q, kv, kv]
                || layer.readout.input_width() != q
                || layer.readout.output_width() != hidden
                || !layer.ffn.accepts(hidden, dtype)
        })
    {
        return Err(MobiusError::InvalidArgument(
            "streaming frame encoder requires nonempty layers with matching QKV, readout, FFN and norm geometry, full-head rotary, and positive finite RMS epsilon".into(),
        ));
    }
    let mut graph = GraphBuilder::new(limits);
    let batch = 1.into();
    let frames = graph.symbol("encoder_frames")?;
    let past_frames = graph.symbol("past_encoder_frames")?;
    let mut x = graph.input("inputs_embeds", dtype, vec![batch, frames, hidden.into()])?;
    let positions = graph.input("position_ids", DataType::Int64, vec![batch, frames])?;
    let normalize = |op: &mut OpBuilder<'_>, x: &Value, scale: &Parameter| {
        let x = op.cast(x, DataType::Float32)?;
        let x = unit_rms_norm(op, &x, epsilon)?;
        let x = op.cast(&x, dtype)?;
        let scale = read_parameter(op, scale, dtype)?;
        op.mul(&x, &scale)
    };
    let mut feedback = Vec::with_capacity(layers.len());
    for (i, layer) in layers.iter().enumerate() {
        let past = graph.local_kv_input(
            &format!("audio_attention.{i}"),
            i,
            KvSpec {
                batch,
                heads: attention.kv_heads,
                key_width: attention.width,
                value_width: attention.width,
                capacity: window,
            },
            past_frames,
            false,
        )?;
        let (y, next) = graph.ops().with_scope(format!("layers/{i}"), |op| {
            let a = normalize(op, &x, &layer.attention_norm)?;
            let a = op.cast(&a, DataType::Float32)?;
            let p = layer.projections.forward(op, a)?;
            let reshape = |op: &mut OpBuilder<'_>, x: &Value| {
                let x = op.cast(x, dtype)?;
                op.reshape_to(&x, &[0, 0, -1, head_width as i64])
            };
            let p = ProjectionValues {
                query: reshape(op, &p.query)?,
                key: reshape(op, &p.key)?,
                value: reshape(op, &p.value)?,
            };
            let p = rotary.forward(op, p, &positions, dtype)?;
            let (a, next) = attention.forward_local(op, [p.query, p.key, p.value], &past)?;
            let a = op.cast(&a, DataType::Float32)?;
            let a = layer.readout.forward(op, a)?;
            let a = op.cast(&a, dtype)?;
            let residual = op.add(&x, &a)?;
            let ffn = normalize(op, &residual, &layer.ffn_norm)?;
            let ffn = layer.ffn.forward(op, ffn)?;
            Ok((op.add(&residual, &ffn)?, next))
        })?;
        x = y;
        feedback.push((past, next));
    }
    let y = normalize(&mut graph.ops(), &x, final_norm)?;
    graph.output("audio_hidden_states", &y)?;
    for (past, next) in feedback {
        graph.kv_output(&past, &next)?;
    }
    graph.finish_component()
}
