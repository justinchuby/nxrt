//! Average waveform transformer taps and project strided semantic features.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    functional::{ConvGeometry, conv},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct SemanticConv {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
    pub stride: i64,
    pub dilation: i64,
    pub pad: i64,
}

impl SemanticConv {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let weight = read_parameter(op, &self.weight, DataType::Float32)?;
        let bias = self
            .bias
            .as_ref()
            .map(|p| read_parameter(op, p, DataType::Float32))
            .transpose()?;
        conv(
            op,
            x,
            &weight,
            bias.as_ref(),
            ConvGeometry {
                strides: &[self.stride],
                dilations: &[self.dilation],
                pads_begin: &[self.pad],
                pads_end: &[self.pad],
                groups: 1,
            },
        )
    }
}

pub struct SemanticBlock {
    pub residuals: Vec<[SemanticConv; 2]>,
    pub projection: SemanticConv,
}

pub struct SemanticReadout {
    pub taps: NonZeroUsize,
    pub width: NonZeroUsize,
    pub sample_stride: NonZeroUsize,
    pub stem: SemanticConv,
    pub blocks: Vec<SemanticBlock>,
}

impl SemanticReadout {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let stride = i64::try_from(self.sample_stride.get()).map_err(|_| {
            MobiusError::InvalidArgument("semantic feature stride must fit Int64".into())
        })?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("audio_batch")?;
        let frames = graph.symbol("semantic_frames")?;
        let states = graph.input(
            "hidden_states",
            DataType::Float32,
            vec![
                batch,
                self.taps.get().into(),
                frames,
                self.width.get().into(),
            ],
        )?;
        let op = &mut graph.ops();
        let mut x = op.onnx(
            "ReduceMean",
            &[(&states).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        if stride > 1 {
            x = op.onnx(
                "Slice",
                &[
                    (&x).into(),
                    Input::Ints(&[0]),
                    Input::Ints(&[i64::MAX]),
                    Input::Ints(&[1]),
                    Input::Ints(&[stride]),
                ],
                &[],
            )?;
        }
        let x = op.transpose(&x, &[0, 2, 1])?;
        let mut x = self.stem.forward(op, &x)?;
        for block in &self.blocks {
            for [first, second] in &block.residuals {
                let y = op.unary("Elu", &x)?;
                let y = first.forward(op, &y)?;
                let y = op.unary("Elu", &y)?;
                let y = second.forward(op, &y)?;
                x = op.add(&x, &y)?;
            }
            x = block.projection.forward(op, &x)?;
        }
        graph.output("semantic_latents", &x)?;
        graph.finish()
    }
}
