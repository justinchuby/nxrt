//! Project and pack valid pooled acoustic rows.
use super::{encoder_lengths, invalid, prefix_mask};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module},
    nn::{Activation, Linear, Mlp},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct PooledAudioProjector {
    pub mel_frames: NonZeroUsize,
    pub dtype: DataType,
    pub up: Linear,
    pub down: Linear,
    pub activation: Activation,
}

impl PooledAudioProjector {
    pub fn build(self, limits: Limits) -> Result<Graph> {
        let mel_frames = self.mel_frames.get();
        let frames = mel_frames / 4;
        if frames == 0 || !mel_frames.is_multiple_of(2) {
            return Err(invalid(
                "audio readout requires an even mel window of at least four frames",
            ));
        }
        let input_width = self.up.input_width();
        let output_width = i64::try_from(self.down.output_width())
            .map_err(|_| invalid("audio readout width exceeds Int64"))?;
        let mlp = Mlp::new(self.up, self.down, self.activation)?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let features = graph.input(
            "audio_features",
            self.dtype,
            vec![batch, frames.into(), input_width.into()],
        )?;
        let mask = graph.input(
            "input_features_mask",
            DataType::Int64,
            vec![batch, mel_frames.into()],
        )?;
        let op = &mut graph.ops();
        let encoded = encoder_lengths(op, &mask)?;
        let pooled = op.onnx("Div", &[(&encoded).into(), Input::I64(2)], &[])?;
        let keep = prefix_mask(op, &pooled, frames)?;
        let keep = op.reshape_to(&keep, &[-1])?;
        let projected = mlp.forward(op, features)?;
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
