//! Residual image trunk, parallel dilated bridges and coordinate projection.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{self, ConvGeometry},
    nn::{Activation, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};

const F32: DataType = DataType::Float32;

#[derive(Clone, Copy)]
pub enum SpatialPadding {
    Zero,
    Reflect,
    Replicate,
}

pub struct GridConv {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
    pub stride: i64,
    pub dilation: i64,
    pub padding: i64,
    pub mode: SpatialPadding,
}

impl GridConv {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let mode = match self.mode {
            SpatialPadding::Zero => None,
            SpatialPadding::Reflect => Some(b"reflect".as_slice()),
            SpatialPadding::Replicate => Some(b"edge".as_slice()),
        };
        let mut pad = self.padding;
        let padded;
        let x = if let Some(mode) = mode.filter(|_| pad != 0) {
            padded = op.onnx(
                "Pad",
                &[x.into(), Input::Ints(&[0, 0, pad, pad, 0, 0, pad, pad])],
                &[("mode", Attribute::String(mode.to_vec()))],
            )?;
            pad = 0;
            &padded
        } else {
            x
        };
        let weight = read_parameter(op, &self.weight, F32)?;
        let bias = self
            .bias
            .as_ref()
            .map(|p| read_parameter(op, p, F32))
            .transpose()?;
        functional::conv(
            op,
            x,
            &weight,
            bias.as_ref(),
            ConvGeometry {
                strides: &[self.stride; 2],
                dilations: &[self.dilation; 2],
                pads_begin: &[pad; 2],
                pads_end: &[pad; 2],
                groups: 1,
            },
        )
    }
}

pub enum GridActivation {
    Identity,
    Pointwise(Activation),
    ScalarPRelu(Parameter),
}

pub struct GridNormConv {
    pub conv: GridConv,
    pub norm: [Parameter; 4],
    pub activation: GridActivation,
}

impl GridNormConv {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let y = self.conv.forward(op, x)?;
        let norm = self
            .norm
            .iter()
            .map(|p| read_parameter(op, p, F32))
            .collect::<Result<Vec<_>>>()?;
        let args = std::iter::once(Input::Value(&y))
            .chain(norm.iter().map(Input::Value))
            .collect::<Vec<_>>();
        let y = op.onnx(
            "BatchNormalization",
            &args,
            &[("epsilon", Attribute::Float(1e-5))],
        )?;
        match &self.activation {
            GridActivation::Identity => Ok(y),
            GridActivation::Pointwise(a) => a.forward(op, y),
            GridActivation::ScalarPRelu(slope) => {
                let slope = read_parameter(op, slope, F32)?;
                op.onnx("PRelu", &[(&y).into(), (&slope).into()], &[])
            }
        }
    }
}

pub struct GridResidual {
    pub main: [GridNormConv; 2],
    pub shortcut: Option<GridNormConv>,
}

pub struct DilatedSpatialGrid {
    pub channels: usize,
    pub stem: Vec<GridNormConv>,
    pub trunk: Vec<GridResidual>,
    pub bridges: Vec<Vec<GridNormConv>>,
    pub join: GridNormConv,
    pub refine: GridNormConv,
    pub output: GridConv,
}

impl DilatedSpatialGrid {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        if self.channels == 0
            || self.stem.is_empty()
            || self.bridges.is_empty()
            || self.bridges.iter().any(Vec::is_empty)
        {
            return Err(MobiusError::InvalidArgument(
                "coordinate grid needs positive image channels, a stem and nonempty parallel branches".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let (batch, rows, cols) = (
            graph.symbol("batch")?,
            graph.symbol("height")?,
            graph.symbol("width")?,
        );
        let mut x = graph.input(
            "pixel_values",
            F32,
            vec![batch, self.channels.into(), rows, cols],
        )?;
        let op = &mut graph.ops();
        for layer in &self.stem {
            x = layer.forward(op, &x)?;
        }
        for block in &self.trunk {
            let y = block.main[0].forward(op, &x)?;
            let y = block.main[1].forward(op, &y)?;
            let residual = if let Some(skip) = &block.shortcut {
                skip.forward(op, &x)?
            } else {
                x
            };
            let y = op.add(&y, &residual)?;
            x = op.unary("Relu", &y)?;
        }
        let features = self
            .bridges
            .iter()
            .map(|branch| {
                branch
                    .iter()
                    .try_fold(x.clone(), |y, layer| layer.forward(op, &y))
            })
            .collect::<Result<Vec<_>>>()?;
        let args = features.iter().map(Input::Value).collect::<Vec<_>>();
        let merged = op.onnx("Concat", &args, &[("axis", Attribute::Int(1))])?;
        let joined = self.join.forward(op, &merged)?;
        let refined = self.refine.forward(op, &joined)?;
        let grid = self.output.forward(op, &refined)?;
        graph.output("last_hidden_state", &grid)?;
        graph.finish()
    }
}
