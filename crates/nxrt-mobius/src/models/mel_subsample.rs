//! Mask-aware 2D convolutional subsampling of log-mel features.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, Parameter},
    functional::{ConvGeometry, conv},
    nn::{LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct MelSubsampleStage {
    pub weight: Parameter,
    pub norm: LayerNorm,
}

pub struct MelSubsample {
    pub mel_bins: NonZeroUsize,
    pub dtype: DataType,
    pub stages: [MelSubsampleStage; 2],
    pub projection: Linear,
}

impl MelSubsample {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        if !matches!(
            self.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(MobiusError::InvalidArgument(
                "mel subsampling requires original floating weights".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("mel_frames")?;
        let input = graph.input(
            "input_features",
            DataType::Float32,
            vec![batch, frames, self.mel_bins.get().into()],
        )?;
        let mut mask = graph.input("input_features_mask", DataType::Bool, vec![batch, frames])?;
        let op = &mut graph.ops();
        let mut x = op.onnx("Unsqueeze", &[(&input).into(), Input::Ints(&[1])], &[])?;
        for (i, stage) in self.stages.iter().enumerate() {
            let keep = op.onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[1, 3])], &[])?;
            let dtype = if i == 0 {
                DataType::Float32
            } else {
                self.dtype
            };
            let keep = op.cast(&keep, dtype)?;
            let x_masked = op.mul(&x, &keep)?;
            let x_masked = op.cast(&x_masked, self.dtype)?;
            let weight = read_parameter(op, &stage.weight, self.dtype)?;
            let y = conv(
                op,
                &x_masked,
                &weight,
                None,
                ConvGeometry {
                    strides: &[2, 2],
                    dilations: &[1, 1],
                    pads_begin: &[1, 1],
                    pads_end: &[1, 1],
                    groups: 1,
                },
            )?;
            let y = op.transpose(&y, &[0, 2, 3, 1])?;
            let y = op.cast(&y, DataType::Float32)?;
            let y = stage.norm.forward(op, y)?;
            let y = op.cast(&y, self.dtype)?;
            let y = op.unary("Relu", &y)?;
            x = op.transpose(&y, &[0, 3, 1, 2])?;
            mask = op.onnx(
                "Slice",
                &[
                    (&mask).into(),
                    Input::Ints(&[0]),
                    Input::Ints(&[i64::MAX]),
                    Input::Ints(&[1]),
                    Input::Ints(&[2]),
                ],
                &[],
            )?;
        }
        let width = i64::try_from(self.projection.input_width()).map_err(|_| {
            MobiusError::InvalidArgument("mel projection width exceeds Int64".into())
        })?;
        let x = op.transpose(&x, &[0, 2, 3, 1])?;
        let x = op.reshape_to(&x, &[0, 0, width])?;
        let x = self.projection.forward(op, x)?;
        graph.output("audio_embeddings", &x)?;
        graph.output("audio_attention_mask", &mask)?;
        graph.finish()
    }
}
