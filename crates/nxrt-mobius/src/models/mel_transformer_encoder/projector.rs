//! Project and pack valid pooled acoustic rows.
use super::{encoder_lengths, invalid, prefix_mask};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    nn::{Activation, LayerNorm, Linear, Mlp},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

/// Flatten complete frame groups and project every group, including padded clips.
pub struct PackedFrameProjector {
    pub frames: NonZeroUsize,
    pub frame_width: NonZeroUsize,
    pub dtype: DataType,
    pub up: Linear,
    pub down: Linear,
    pub activation: Activation,
}

impl PackedFrameProjector {
    pub fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let merged = self.up.input_width();
        let group = merged / self.frame_width.get();
        if group == 0
            || !merged.is_multiple_of(self.frame_width.get())
            || !self.frames.get().is_multiple_of(group)
        {
            return Err(invalid(
                "packed audio projection requires complete frame groups and matching affine width",
            ));
        }

        let width = i64::try_from(merged)
            .map_err(|_| invalid("packed audio projection width exceeds Int64"))?;
        let x = op.reshape_to(&x, &[-1, width])?;
        Mlp::new(self.up.clone(), self.down.clone(), self.activation)?.forward(op, x)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let x = graph.input(
            "audio_hidden_states",
            self.dtype,
            vec![
                batch,
                self.frames.get().into(),
                self.frame_width.get().into(),
            ],
        )?;
        let y = self.forward(&mut graph.ops(), x)?;
        graph.output("audio_embeds", &y)?;
        graph.finish()
    }
}

/// Preserve streams and accept a dynamic number of already grouped frames.
pub fn build_grouped_frame_projector(
    up: Linear,
    down: Linear,
    activation: Activation,
    frame_width: NonZeroUsize,
    dtype: DataType,
    limits: Limits,
) -> Result<Graph> {
    let merged = up.input_width();
    let group = merged / frame_width.get();
    if group == 0 || !merged.is_multiple_of(frame_width.get()) {
        return Err(invalid(
            "grouped audio projection requires a whole number of encoder frames per affine input",
        ));
    }
    let merged = i64::try_from(merged).map_err(|_| invalid("grouped audio width exceeds Int64"))?;
    let mlp = Mlp::new(up, down, activation)?;
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("batch")?;
    let groups = graph.symbol("audio_tokens")?;
    let x = graph.input(
        "audio_hidden_states",
        dtype,
        vec![batch, groups, group.into(), frame_width.get().into()],
    )?;
    let op = &mut graph.ops();
    let x = op.reshape_to(&x, &[0, 0, merged])?;
    let y = mlp.forward(op, x)?;
    graph.output("audio_embeds", &y)?;
    graph.finish()
}

pub enum ReadoutFrames {
    PooledPairs,
    Merge(NonZeroUsize),
}

pub struct MaskedAudioProjector {
    pub mel_frames: NonZeroUsize,
    pub frames: ReadoutFrames,
    pub dtype: DataType,
    pub up: Linear,
    pub down: Linear,
    pub activation: Activation,
    pub norm: Option<LayerNorm>,
}

impl MaskedAudioProjector {
    pub fn build(self, limits: Limits) -> Result<Graph> {
        let mel_frames = self.mel_frames.get();
        if mel_frames < 2 || !mel_frames.is_multiple_of(2) {
            return Err(invalid(
                "audio readout requires an even mel window with at least two frames",
            ));
        }
        let encoded_frames = mel_frames / 2;
        let merged_width = self.up.input_width();
        let (input_frames, input_width, frames, group) = match self.frames {
            ReadoutFrames::PooledPairs if encoded_frames >= 2 => {
                (encoded_frames / 2, merged_width, encoded_frames / 2, None)
            }
            ReadoutFrames::Merge(group)
                if encoded_frames.is_multiple_of(group.get())
                    && merged_width.is_multiple_of(group.get()) =>
            {
                (
                    encoded_frames,
                    merged_width / group.get(),
                    encoded_frames / group.get(),
                    Some(group.get()),
                )
            }
            _ => {
                return Err(invalid(
                    "audio readout requires at least one complete group; concatenation must divide the encoded frame count and MLP input width",
                ));
            }
        };
        let output_width = i64::try_from(self.down.output_width())
            .map_err(|_| invalid("audio readout width exceeds Int64"))?;
        let mlp = Mlp::new(self.up, self.down, self.activation)?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let features = graph.input(
            "audio_features",
            self.dtype,
            vec![batch, input_frames.into(), input_width.into()],
        )?;
        let mask = graph.input(
            "input_features_mask",
            DataType::Int64,
            vec![batch, mel_frames.into()],
        )?;
        let op = &mut graph.ops();
        let encoded = encoder_lengths(op, &mask)?;
        let (features, lengths) = if let Some(group) = group {
            let group =
                i64::try_from(group).map_err(|_| invalid("audio group size exceeds Int64"))?;
            let width = i64::try_from(merged_width)
                .map_err(|_| invalid("merged audio width exceeds Int64"))?;
            let features = op.reshape_to(&features, &[0, -1, width])?;
            let rounded = op.onnx("Add", &[(&encoded).into(), Input::I64(group - 1)], &[])?;
            let lengths = op.onnx("Div", &[(&rounded).into(), Input::I64(group)], &[])?;
            (features, lengths)
        } else {
            (
                features,
                op.onnx("Div", &[(&encoded).into(), Input::I64(2)], &[])?,
            )
        };
        let keep = prefix_mask(op, &lengths, frames)?;
        let keep = op.reshape_to(&keep, &[-1])?;
        let projected = mlp.forward(op, features)?;
        let projected = match self.norm {
            Some(norm) => norm.forward(op, projected)?,
            None => projected,
        };
        let rows = op.reshape_to(&projected, &[-1, output_width])?;
        let packed = op.onnx(
            "Compress",
            &[(&rows).into(), (&keep).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        graph.output("projected_features", &packed)?;
        graph.finish()
    }
}
