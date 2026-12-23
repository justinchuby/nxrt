//! Source-neutral ConvNeXt-class image classification with channel-last block math.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub struct SpatialProjection {
    pub weight: String,
    pub bias: String,
    pub stride: usize,
    pub padding: usize,
    pub groups: usize,
}

pub struct ChannelNorm {
    pub scale: String,
    pub bias: String,
    pub epsilon: f32,
}

pub enum Response {
    None,
    LayerScale(String),
    Global { scale: String, bias: String },
}

pub struct ConvNextBlock {
    pub spatial: SpatialProjection,
    pub norm: ChannelNorm,
    pub expand: LinearWeights,
    pub contract: LinearWeights,
    pub activation: Activation,
    pub response: Response,
}

pub struct ConvNextStage {
    pub downsample: Option<(ChannelNorm, SpatialProjection)>,
    pub blocks: Vec<ConvNextBlock>,
}

pub struct ConvNextHead {
    pub norm: ChannelNorm,
    pub projection: LinearWeights,
}

pub struct ConvNext {
    pub channels: usize,
    pub stem: SpatialProjection,
    pub stem_norm: ChannelNorm,
    pub stages: Vec<ConvNextStage>,
    pub head: Option<ConvNextHead>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("ConvNeXt: {message}"))
}

impl ConvNext {
    fn parameter(&self, name: &str) -> Result<Parameter> {
        self.tensors
            .get(name)
            .cloned()
            .map(Parameter::new)
            .ok_or_else(|| invalid(format!("missing original parameter {name:?}")))
    }

    fn shaped_parameter(&self, name: &str, dims: &[usize]) -> Result<Parameter> {
        let p = self.parameter(name)?;
        if p.binding().logical_shape != dims {
            return Err(invalid(format!(
                "{name:?} has shape {:?}, expected {dims:?}; restore the matching model weights",
                p.binding().logical_shape
            )));
        }
        Ok(p)
    }

    fn conv(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        projection: &SpatialProjection,
    ) -> Result<(Value, usize)> {
        let weight = self.parameter(&projection.weight)?;
        let [out, inp, h, w] = *weight.binding().logical_shape.as_slice() else {
            return Err(invalid(format!(
                "{:?} requires original rank-four convolution storage",
                projection.weight
            )));
        };
        let groups = projection.groups;
        if groups == 0
            || !channels.is_multiple_of(groups)
            || !out.is_multiple_of(groups)
            || out == 0
            || channels / groups != inp
            || h == 0
            || w == 0
        {
            return Err(invalid(format!(
                "{:?} cannot map {channels} channels with {groups} groups; restore the original convolution geometry",
                projection.weight
            )));
        }
        let stride = i64::try_from(projection.stride)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("convolution stride must be positive and fit ONNX Int64"))?;
        let pad = i64::try_from(projection.padding)
            .map_err(|_| invalid("convolution padding exceeds ONNX Int64"))?;
        let group =
            i64::try_from(groups).map_err(|_| invalid("convolution groups exceed ONNX Int64"))?;
        let weight = read_parameter(op, &weight, DataType::Float32)?;
        let bias = read_parameter(
            op,
            &self.shaped_parameter(&projection.bias, &[out])?,
            DataType::Float32,
        )?;
        let y = op.onnx(
            "Conv",
            &[x.into(), (&weight).into(), (&bias).into()],
            &[
                ("strides", Attribute::Ints(vec![stride; 2])),
                ("pads", Attribute::Ints(vec![pad; 4])),
                ("group", Attribute::Int(group)),
            ],
        )?;
        Ok((y, out))
    }

    fn norm(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        width: usize,
        norm: &ChannelNorm,
    ) -> Result<Value> {
        LayerNorm::new(
            self.shaped_parameter(&norm.scale, &[width])?,
            Some(self.shaped_parameter(&norm.bias, &[width])?),
            norm.epsilon,
            DataType::Float32,
        )?
        .forward(op, x)
    }

    fn norm_nchw(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        width: usize,
        norm: &ChannelNorm,
    ) -> Result<Value> {
        let last = op.transpose(x, &[0, 2, 3, 1])?;
        let last = self.norm(op, last, width, norm)?;
        op.transpose(&last, &[0, 3, 1, 2])
    }

    fn linear(&self, w: &LinearWeights) -> Result<Linear> {
        Linear::new(
            self.parameter(&w.weight)?,
            w.bias
                .as_ref()
                .map(|name| self.parameter(name))
                .transpose()?,
            DataType::Float32,
        )
    }

    fn block(
        &self,
        op: &mut OpBuilder<'_>,
        residual: &Value,
        channels: usize,
        block: &ConvNextBlock,
    ) -> Result<Value> {
        let (spatial, out) = self.conv(op, residual, channels, &block.spatial)?;
        if out != channels || block.spatial.groups != channels || block.spatial.stride != 1 {
            return Err(invalid(
                "residual spatial projection must be stride-one and depthwise with unchanged channels",
            ));
        }
        let y = op.transpose(&spatial, &[0, 2, 3, 1])?;
        let y = self.norm(op, y, channels, &block.norm)?;
        let expand = self.linear(&block.expand)?;
        let contract = self.linear(&block.contract)?;
        let inner = expand.output_width();
        if expand.input_width() != channels
            || contract.input_width() != inner
            || contract.output_width() != channels
        {
            return Err(invalid(
                "pointwise expansion and contraction must share their inner width and return to the residual channels",
            ));
        }
        let y = expand.forward(op, y)?;
        let mut y = block.activation.forward(op, y)?;
        if let Response::Global { scale, bias } = &block.response {
            let shape = [1, 1, 1, inner];
            let scale = read_parameter(
                op,
                &self.shaped_parameter(scale, &shape)?,
                DataType::Float32,
            )?;
            let bias =
                read_parameter(op, &self.shaped_parameter(bias, &shape)?, DataType::Float32)?;
            let spatial = op.onnx("ReduceL2", &[(&y).into(), Input::Ints(&[1, 2])], &[])?;
            let mean = op.onnx("ReduceMean", &[(&spatial).into(), Input::Ints(&[-1])], &[])?;
            let denom = op.onnx("Add", &[(&mean).into(), Input::F32(1e-6)], &[])?;
            let response = op.div(&spatial, &denom)?;
            let scaled = op.mul(&y, &response)?;
            let weighted = op.mul(&scale, &scaled)?;
            let shifted = op.add(&weighted, &bias)?;
            y = op.add(&shifted, &y)?;
        }
        y = contract.forward(op, y)?;
        if let Response::LayerScale(scale) = &block.response {
            let scale = read_parameter(
                op,
                &self.shaped_parameter(scale, &[channels])?,
                DataType::Float32,
            )?;
            y = op.mul(&scale, &y)?;
        }
        let y = op.transpose(&y, &[0, 3, 1, 2])?;
        op.add(residual, &y)
    }

    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        if self.channels == 0
            || self.stages.is_empty()
            || self.stages.iter().any(|s| s.blocks.is_empty())
        {
            return Err(invalid(
                "positive pixel channels and nonempty convolutional stages are required",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let h = graph.symbol("image_height")?;
        let w = graph.symbol("image_width")?;
        let input = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1usize.into(), self.channels.into(), h, w],
        )?;
        let (output, width) = graph.ops().with_scope("convnext", |op| {
            let (mut x, mut channels) = self.conv(op, &input, self.channels, &self.stem)?;
            x = self.norm_nchw(op, &x, channels, &self.stem_norm)?;
            for (index, stage) in self.stages.iter().enumerate() {
                (x, channels) = op.with_scope(format!("stages/{index}"), |op| {
                    if let Some((norm, conv)) = &stage.downsample {
                        x = self.norm_nchw(op, &x, channels, norm)?;
                        (x, channels) = self.conv(op, &x, channels, conv)?;
                    }
                    for (n, block) in stage.blocks.iter().enumerate() {
                        x = op.with_scope(format!("blocks/{n}"), |op| self.block(op, &x, channels, block))?;
                    }
                    Ok((x, channels))
                })?;
            }
            let Some(head) = &self.head else {
                return Ok((x, channels));
            };
            let x = op.unary("GlobalAveragePool", &x)?;
            let x = op.reshape_to(&x, &[0, -1])?;
            let x = self.norm(op, x, channels, &head.norm)?;
            let head = self.linear(&head.projection)?;
            if head.input_width() != channels || head.output_width() == 0 {
                return Err(invalid(format!("classifier must consume {channels} pooled channels and produce a positive label count")));
            }
            Ok((head.forward(op, x)?, head.output_width()))
        })?;
        graph.output(
            if self.head.is_some() {
                "logits"
            } else {
                "hidden_states"
            },
            &output,
        )?;
        Ok((graph.finish()?, width))
    }
}
