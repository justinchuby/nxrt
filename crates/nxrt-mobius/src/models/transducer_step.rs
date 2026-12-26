//! One-frame, one-token LSTM transducer scoring with explicit predictor feedback.
use super::embedding::TokenEmbedding;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::ComponentArtifact,
    nn::{Activation, Linear, read_parameter},
    state::{
        HiddenStateSpec, RecurrentCell, RecurrentDirection, RecurrentInputs, RecurrentLayout,
        RecurrentOptions, StateNames,
    },
};
use nxrt_ir::{Attribute, DataType};
use std::num::NonZeroUsize;

pub struct TransducerLstm {
    pub input_weight: Parameter,
    pub recurrent_weight: Parameter,
    pub input_bias: Parameter,
    pub recurrent_bias: Parameter,
}

pub struct TransducerStep {
    pub embedding: Parameter,
    pub layers: Vec<TransducerLstm>,
    pub encoder_projection: Linear,
    pub decoder_projection: Linear,
    pub joint: Linear,
    pub activation: Activation,
    pub blank_token_id: i64,
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axis: i64) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(&[axis])], &[])
}

fn gates(op: &mut OpBuilder<'_>, p: &Parameter, width: i64) -> Result<Value> {
    let raw = read_parameter(op, p, DataType::Float32)?;
    let mut slice = |i| {
        op.onnx(
            "Slice",
            &[
                (&raw).into(),
                Input::Ints(&[i * width]),
                Input::Ints(&[(i + 1) * width]),
                Input::Ints(&[0]),
            ],
            &[],
        )
    };
    // PyTorch stores IFGO; ONNX uses IOFC. Preserve original external bytes.
    let (i, o, f, c) = (slice(0)?, slice(3)?, slice(1)?, slice(2)?);
    op.onnx(
        "Concat",
        &[(&i).into(), (&o).into(), (&f).into(), (&c).into()],
        &[("axis", Attribute::Int(0))],
    )
}

impl TransducerStep {
    pub fn build(&self, limits: Limits) -> Result<ComponentArtifact> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "transducer needs a nonempty LSTM stack with matching IFGO gates, prediction/joint widths and a blank token in the embedding vocabulary".into()
        )
        };
        let [vocab, hidden] = *self.embedding.binding().logical_shape.as_slice() else {
            return Err(invalid());
        };
        let width = NonZeroUsize::new(hidden).ok_or_else(invalid)?;
        let hidden_i = i64::try_from(hidden).map_err(|_| invalid())?;
        let gate = hidden
            .checked_mul(4)
            .filter(|&g| i64::try_from(g).is_ok())
            .ok_or_else(invalid)?;
        if self.layers.is_empty()
            || usize::try_from(self.blank_token_id).map_or(true, |id| id >= vocab)
            || [
                self.decoder_projection.input_width(),
                self.decoder_projection.output_width(),
                self.encoder_projection.output_width(),
                self.joint.input_width(),
            ] != [hidden; 4]
            || self.layers.iter().any(|l| {
                l.input_weight.binding().logical_shape != [gate, hidden]
                    || l.recurrent_weight.binding().logical_shape != [gate, hidden]
                    || l.input_bias.binding().logical_shape != [gate]
                    || l.recurrent_bias.binding().logical_shape != [gate]
            })
        {
            return Err(invalid());
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let audio = graph.input(
            "encoder_frame",
            DataType::Float32,
            vec![
                batch,
                1.into(),
                self.encoder_projection.input_width().into(),
            ],
        )?;
        let token = graph.input("decoder_input_ids", DataType::Int64, vec![batch, 1.into()])?;
        let prediction = graph.prediction_input(batch, hidden)?;
        let spec = HiddenStateSpec {
            cell: RecurrentCell::Lstm,
            batch,
            width,
            dtype: DataType::Float32,
            layout: RecurrentLayout::TimeMajor,
        };
        let states = (0..self.layers.len())
            .map(|i| {
                graph.hidden_state_input(
                    StateNames {
                        group: &format!("prediction_lstm.{i}"),
                        input: &format!("past_hidden.{i}"),
                        output: &format!("present_hidden.{i}"),
                    },
                    spec,
                    Some((&format!("past_cell.{i}"), &format!("present_cell.{i}"))),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let op = &mut graph.ops();
        let active = prediction.active(op, &token, self.blank_token_id)?;
        let lengths = op.onnx("Squeeze", &[(&active).into(), Input::Ints(&[1])], &[])?;
        let lengths = op.cast(&lengths, DataType::Int32)?;
        let x = TokenEmbedding::new(self.embedding.clone())?.forward(op, token)?;
        let mut x = op.transpose(&x, &[1, 0, 2])?;
        let mut next = Vec::with_capacity(states.len());
        for (i, (l, past)) in self.layers.iter().zip(&states).enumerate() {
            let out = op.with_scope(format!("lstm/{i}"), |op| {
                let w = gates(op, &l.input_weight, hidden_i)?;
                let w = unsqueeze(op, &w, 0)?;
                let r = gates(op, &l.recurrent_weight, hidden_i)?;
                let r = unsqueeze(op, &r, 0)?;
                let b1 = gates(op, &l.input_bias, hidden_i)?;
                let b2 = gates(op, &l.recurrent_bias, hidden_i)?;
                let b = op.onnx(
                    "Concat",
                    &[(&b1).into(), (&b2).into()],
                    &[("axis", Attribute::Int(0))],
                )?;
                let b = unsqueeze(op, &b, 0)?;
                op.recurrent(
                    RecurrentInputs {
                        sequence: &x,
                        input_weights: &w,
                        recurrent_weights: &r,
                        bias: Some(&b),
                        sequence_lens: Some(&lengths),
                        peepholes: None,
                    },
                    past,
                    RecurrentOptions {
                        direction: RecurrentDirection::Forward,
                        sequence_output: true,
                        attributes: &[],
                    },
                )
            })?;
            let sequence = out.sequence.ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "transducer LSTM omitted the requested sequence output".into(),
                )
            })?;
            x = op.onnx("Squeeze", &[(&sequence).into(), Input::Ints(&[1])], &[])?;
            next.push(out.next);
        }
        let x = op.transpose(&x, &[1, 0, 2])?;
        let x = self.decoder_projection.forward(op, x)?;
        let (x, prediction_next) = prediction.update(op, &active, &x)?;
        let audio = self.encoder_projection.forward(op, audio)?;
        let x = op.add(&audio, &x)?;
        let x = self.activation.forward(op, x)?;
        let logits = self.joint.forward(op, x)?;
        let logits = unsqueeze(op, &logits, 2)?;
        graph.output("logits", &logits)?;
        graph.prediction_output(&prediction, &prediction_next)?;
        for (past, next) in states.iter().zip(&next) {
            graph.hidden_state_output(past, next)?;
        }
        graph.finish_component()
    }
}
