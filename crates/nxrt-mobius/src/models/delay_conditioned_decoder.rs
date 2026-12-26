//! Tied decoder over aligned acoustic and token embeddings with delay-conditioned RMS scales.
use super::streaming_frame_encoder::{StreamingFrameEncoder, bind_frame_feedback};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::ComponentArtifact,
    models::grid_rotary_vision::round_source,
    nn::{Activation, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType};

pub struct DelayModulation {
    down: Linear,
    up: Linear,
}

impl DelayModulation {
    pub fn new(down: Parameter, up: Parameter) -> Result<Self> {
        let down = Linear::new(down, None, DataType::Float32)?;
        let up = Linear::new(up, None, DataType::Float32)?;
        if down.output_width() != up.input_width() || down.input_width() != up.output_width() {
            return Err(MobiusError::InvalidArgument(
                "delay modulation matrices must project from hidden width to a bottleneck and back"
                    .into(),
            ));
        }
        Ok(Self { down, up })
    }

    fn scale(&self, op: &mut OpBuilder<'_>, time: &Value, dtype: DataType) -> Result<Value> {
        let down = self.down.forward(op, time.clone())?;
        let down = round_source(op, down, dtype)?;
        let activation = Activation::GeluErf.forward(op, down)?;
        let activation = round_source(op, activation, dtype)?;
        let up = self.up.forward(op, activation)?;
        let up = round_source(op, up, dtype)?;
        let scale = op.onnx("Add", &[(&up).into(), Input::F32(1.)], &[])?;
        op.cast(&scale, dtype)
    }
}

fn time_embedding(
    op: &mut OpBuilder<'_>,
    delay: &Value,
    width: usize,
    theta: f32,
    dtype: DataType,
) -> Result<Value> {
    let half = (width / 2) as f32;
    let lanes = op.onnx("Range", &[0f32.into(), half.into(), 1f32.into()], &[])?;
    let lanes = op.onnx("Mul", &[(&lanes).into(), (-theta.ln()).into()], &[])?;
    let exponent = op.onnx("Div", &[(&lanes).into(), half.into()], &[])?;
    let frequencies = op.unary("Exp", &exponent)?;
    let frequencies = round_source(op, frequencies, dtype)?;
    let delay = op.cast(delay, dtype)?;
    let delay = op.cast(&delay, DataType::Float32)?;
    let phase = op.mul(&delay, &frequencies)?;
    let phase = round_source(op, phase, dtype)?;
    let cos = op.unary("Cos", &phase)?;
    let cos = round_source(op, cos, dtype)?;
    let sin = op.unary("Sin", &phase)?;
    let sin = round_source(op, sin, dtype)?;
    let time = op.onnx(
        "Concat",
        &[(&cos).into(), (&sin).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    op.onnx("Unsqueeze", &[(&time).into(), Input::Ints(&[0])], &[])
}

/// Feed one stream of aligned token IDs and acoustic embedding rows plus a fixed
/// delay (in tokens) shared by all layers and chunks of a request.
pub fn build_delay_conditioned_decoder(
    decoder: &StreamingFrameEncoder<'_>,
    embedding: Parameter,
    modulation: &[DelayModulation],
    time_theta: f32,
    limits: Limits,
) -> Result<ComponentArtifact> {
    let (hidden, window) = decoder.geometry()?;
    let dtype = decoder.attention.dtype;
    let shape = &embedding.binding().logical_shape;
    if !hidden.is_multiple_of(2)
        || i64::try_from(hidden).is_err()
        || shape.len() != 2
        || shape[0] == 0
        || shape[1] != hidden
        || modulation.len() != decoder.layers.len()
        || modulation
            .iter()
            .any(|layer| layer.down.input_width() != hidden)
        || !time_theta.is_finite()
        || time_theta <= 0.
    {
        return Err(MobiusError::InvalidArgument(
            "delay-conditioned decoder requires a tied vocabulary matrix, even hidden width, one matching delay projection pair per layer, and positive finite time theta".into(),
        ));
    }
    let readout = Linear::new(embedding.clone(), None, DataType::Float32)?;
    let mut graph = GraphBuilder::new(limits);
    let batch = 1.into();
    let tokens = graph.symbol("tokens")?;
    let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
    let positions = graph.input("position_ids", DataType::Int64, vec![batch, tokens])?;
    let acoustic = graph.input("audio_embeds", dtype, vec![batch, tokens, hidden.into()])?;
    let delay = graph.input("num_delay_tokens", DataType::Int64, vec![])?;
    let op = &mut graph.ops();
    let table = read_parameter(op, &embedding, dtype)?;
    let text = op.onnx(
        "Gather",
        &[(&table).into(), (&ids).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    let x = op.add(&text, &acoustic)?;
    let time = time_embedding(op, &delay, hidden, time_theta, dtype)?;
    let (x, feedback) = decoder.forward(
        &mut graph,
        x,
        &positions,
        window,
        "text_attention",
        |i, op, x| {
            op.with_scope("delay_modulation", |op| {
                let scale = modulation[i].scale(op, &time, dtype)?;
                op.mul(&x, &scale)
            })
        },
    )?;
    let op = &mut graph.ops();
    let x = op.cast(&x, DataType::Float32)?;
    let logits = readout.forward(op, x)?;
    let logits = op.cast(&logits, dtype)?;
    graph.output("logits", &logits)?;
    bind_frame_feedback(&mut graph, feedback)?;
    graph.finish_component()
}
