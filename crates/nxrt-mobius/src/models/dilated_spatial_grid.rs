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

pub struct DilatedSpatialBackbone {
    pub channels: usize,
    pub stem: Vec<GridNormConv>,
    pub trunk: Vec<GridResidual>,
    pub bridges: Vec<Vec<GridNormConv>>,
}

pub struct DilatedSpatialGrid {
    pub backbone: DilatedSpatialBackbone,
    pub join: GridNormConv,
    pub refine: GridNormConv,
    pub output: GridConv,
}

impl DilatedSpatialGrid {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (mut graph, input) = self.backbone.graph(limits)?;
        let op = &mut graph.ops();
        let hidden = self.backbone.trunk(op, input)?;
        let features = self
            .backbone
            .bridges
            .iter()
            .map(|branch| bridge(op, branch, &hidden))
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

fn bridge(op: &mut OpBuilder<'_>, branch: &[GridNormConv], x: &Value) -> Result<Value> {
    branch
        .iter()
        .try_fold(x.clone(), |y, layer| layer.forward(op, &y))
}

impl DilatedSpatialBackbone {
    /// Stage 0 is the common residual trunk; later stages are independent bridges.
    pub fn build(&self, limits: Limits, stages: &[usize]) -> Result<Graph> {
        if stages.is_empty()
            || stages.windows(2).any(|p| p[0] >= p[1])
            || stages
                .last()
                .is_some_and(|&stage| stage > self.bridges.len())
        {
            return Err(MobiusError::InvalidArgument(
                "dilated backbone needs nonempty, increasing feature stages within the available bridges".into(),
            ));
        }
        let (mut graph, input) = self.graph(limits)?;
        let hidden = self.trunk(&mut graph.ops(), input)?;
        for &stage in stages {
            let out = if stage == 0 {
                hidden.clone()
            } else {
                bridge(&mut graph.ops(), &self.bridges[stage - 1], &hidden)?
            };
            graph.output(&format!("feature_map_{stage}"), &out)?;
        }
        graph.finish()
    }

    fn graph(&self, limits: Limits) -> Result<(GraphBuilder, Value)> {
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
        let x = graph.input(
            "pixel_values",
            F32,
            vec![batch, self.channels.into(), rows, cols],
        )?;
        Ok((graph, x))
    }

    fn trunk(&self, op: &mut OpBuilder<'_>, mut x: Value) -> Result<Value> {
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
        Ok(x)
    }
}
