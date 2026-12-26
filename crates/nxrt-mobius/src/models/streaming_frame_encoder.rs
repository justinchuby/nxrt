//! Causal frame transformer with source-precision arithmetic and bounded KV feedback.
use super::{
    clipped_swiglu::ClippedSwiGlu,
    normalized_qkv::SplitRotary,
    rounded_causal_attention::RoundedCausalAttention,
    streaming_mel_stem::{MelStem, StreamingMelConvolution, bind_mel_feedback},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::ComponentArtifact,
    nn::{Activation, Linear, Mlp, Projection3, ProjectionValues, read_parameter, unit_rms_norm},
    state::{KvCache, KvSpec},
};
use nxrt_ir::{Attribute, DataType};
use std::num::NonZeroUsize;

pub struct StreamingFrameLayer {
    pub attention_norm: Parameter,
    pub projections: Projection3,
    pub readout: Linear,
    pub ffn_norm: Parameter,
    pub ffn: ClippedSwiGlu,
}

pub struct StreamingFrameEncoder<'a> {
    pub attention: &'a RoundedCausalAttention,
    pub rotary: &'a SplitRotary,
    pub epsilon: f32,
    pub layers: &'a [StreamingFrameLayer],
    pub final_norm: &'a Parameter,
}

type FrameFeedback = Vec<(KvCache, KvCache)>;

impl StreamingFrameEncoder<'_> {
    /// Position IDs are chronological across calls, independent of the retained KV length.
    pub fn build(&self, limits: Limits) -> Result<ComponentArtifact> {
        let (hidden, window) = self.geometry()?;
        let mut graph = GraphBuilder::new(limits);
        let batch = 1.into();
        let frames = graph.symbol("encoder_frames")?;
        let x = graph.input(
            "inputs_embeds",
            self.attention.dtype,
            vec![batch, frames, hidden.into()],
        )?;
        let positions = graph.input("position_ids", DataType::Int64, vec![batch, frames])?;
        let (y, feedback) = self.forward(
            &mut graph,
            x,
            &positions,
            window,
            "audio_attention",
            |_, _, x| Ok(x),
        )?;
        graph.output("audio_hidden_states", &y)?;
        bind_frame_feedback(&mut graph, feedback)?;
        graph.finish_component()
    }
    pub(super) fn geometry(&self) -> Result<(usize, NonZeroUsize)> {
        let Self {
            attention,
            rotary,
            epsilon,
            layers,
            final_norm,
        } = *self;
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
        Ok((hidden, window))
    }

    pub(super) fn forward(
        &self,
        graph: &mut GraphBuilder,
        mut x: Value,
        positions: &Value,
        window: NonZeroUsize,
        state_group: &str,
        mut adjust_ffn: impl FnMut(usize, &mut OpBuilder<'_>, Value) -> Result<Value>,
    ) -> Result<(Value, FrameFeedback)> {
        let Self {
            attention,
            rotary,
            epsilon,
            layers,
            final_norm,
        } = *self;
        let batch = 1.into();
        let past_frames = graph.symbol("past_encoder_frames")?;
        let dtype = attention.dtype;
        let head_width = attention.width.get() as i64;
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
                &format!("{state_group}.{i}"),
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
                    op.reshape_to(&x, &[0, 0, -1, head_width])
                };
                let p = ProjectionValues {
                    query: reshape(op, &p.query)?,
                    key: reshape(op, &p.key)?,
                    value: reshape(op, &p.value)?,
                };
                let p = rotary.forward(op, p, positions, dtype)?;
                let (a, next) = attention.forward_local(op, [p.query, p.key, p.value], &past)?;
                let a = op.cast(&a, DataType::Float32)?;
                let a = layer.readout.forward(op, a)?;
                let a = op.cast(&a, dtype)?;
                let residual = op.add(&x, &a)?;
                let ffn = normalize(op, &residual, &layer.ffn_norm)?;
                let ffn = adjust_ffn(i, op, ffn)?;
                let ffn = layer.ffn.forward(op, ffn)?;
                Ok((op.add(&residual, &ffn)?, next))
            })?;
            x = y;
            feedback.push((past, next));
        }
        Ok((normalize(&mut graph.ops(), &x, final_norm)?, feedback))
    }
}

pub(super) fn bind_frame_feedback(graph: &mut GraphBuilder, feedback: FrameFeedback) -> Result<()> {
    for (past, next) in feedback {
        graph.kv_output(&past, &next)?;
    }
    Ok(())
}

/// Feed whole mel groups and the chronological encoder-frame offset for each call.
pub fn build_streaming_audio_encoder(
    convolutions: &[StreamingMelConvolution],
    encoder: &StreamingFrameEncoder<'_>,
    (up, down, activation): (Linear, Linear, Activation),
    limits: Limits,
) -> Result<ComponentArtifact> {
    let (hidden, window) = encoder.geometry()?;
    let stem = MelStem::new(convolutions, encoder.attention.dtype)?;
    let merged = up.input_width();
    let group = merged / hidden;
    if stem.hidden != hidden || group == 0 || !merged.is_multiple_of(hidden) {
        return Err(MobiusError::InvalidArgument(
            "streaming audio requires matching stem and Transformer widths and complete projector frame groups".into(),
        ));
    }
    let merged = i64::try_from(merged).map_err(|_| {
        MobiusError::InvalidArgument("streaming audio projector input width must fit Int64".into())
    })?;
    let projector = Mlp::new(up, down, activation)?;
    let mut graph = GraphBuilder::new(limits);
    let features = stem.input(&mut graph, group)?;
    let offset = graph.input("position_offset", DataType::Int64, vec![])?;
    let (frames, mel_feedback) = stem.forward(&mut graph, &features)?;
    let positions = {
        let op = &mut graph.ops();
        let shape = op.shape(&frames)?;
        let len = op.onnx(
            "Gather",
            &[(&shape).into(), 1i64.into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let end = op.add(&offset, &len)?;
        let positions = op.onnx(
            "Range",
            &[(&offset).into(), (&end).into(), 1i64.into()],
            &[],
        )?;
        op.onnx("Unsqueeze", &[(&positions).into(), Input::Ints(&[0])], &[])?
    };
    let (x, frame_feedback) = encoder.forward(
        &mut graph,
        frames,
        &positions,
        window,
        "audio_attention",
        |_, _, x| Ok(x),
    )?;
    let op = &mut graph.ops();
    let groups = op.reshape_to(&x, &[0, -1, merged])?;
    let y = projector.forward(op, groups)?;
    graph.output("audio_embeds", &y)?;
    bind_mel_feedback(&mut graph, mel_feedback)?;
    bind_frame_feedback(&mut graph, frame_feedback)?;
    graph.finish_component()
}
