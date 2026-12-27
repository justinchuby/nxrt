//! Source-neutral ConvNeXt-class image classification with channel-last block math.
use super::spatial_conv::{SpatialProjection, parameter, shaped_parameter};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{DataType, Graph};
use std::collections::BTreeMap;

mod readout;
pub use readout::FeatureReadout;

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
        parameter(&self.tensors, name)
    }

    fn shaped_parameter(&self, name: &str, dims: &[usize]) -> Result<Parameter> {
        shaped_parameter(&self.tensors, name, dims)
    }

    fn conv(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        projection: &SpatialProjection,
    ) -> Result<(Value, usize)> {
        projection.forward(op, &self.tensors, x, channels)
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
            y = global_response(op, y, scale, bias, &[1, 2])?;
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

    fn encode(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Value,
        mut stage_output: impl FnMut(usize, &Value),
    ) -> Result<(Value, usize)> {
        if self.channels == 0
            || self.stages.is_empty()
            || self.stages.iter().any(|s| s.blocks.is_empty())
        {
            return Err(invalid(
                "positive pixel channels and nonempty convolutional stages are required",
            ));
        }
        stage_output(0, input);
        let (mut x, mut channels) = self.conv(op, input, self.channels, &self.stem)?;
        x = self.norm_nchw(op, &x, channels, &self.stem_norm)?;
        for (index, stage) in self.stages.iter().enumerate() {
            (x, channels) = op.with_scope(format!("stages/{index}"), |op| {
                if let Some((norm, conv)) = &stage.downsample {
                    x = self.norm_nchw(op, &x, channels, norm)?;
                    (x, channels) = self.conv(op, &x, channels, conv)?;
                }
                for (n, block) in stage.blocks.iter().enumerate() {
                    x = op.with_scope(format!("blocks/{n}"), |op| {
                        self.block(op, &x, channels, block)
                    })?;
                }
                Ok((x, channels))
            })?;
            stage_output(index + 1, &x);
        }
        Ok((x, channels))
    }

    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        let mut graph = GraphBuilder::new(limits);
        let h = graph.symbol("image_height")?;
        let w = graph.symbol("image_width")?;
        let input = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1usize.into(), self.channels.into(), h, w],
        )?;
        let (output, width) = graph.ops().with_scope("convnext", |op| {
            let (x, channels) = self.encode(op, &input, |_, _| {})?;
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

/// Channel-last ConvNeXt V2 response across spatial or temporal dimensions.
pub(super) fn global_response(
    op: &mut OpBuilder<'_>,
    y: Value,
    scale: Value,
    bias: Value,
    axes: &[i64],
) -> Result<Value> {
    let spatial = op.onnx("ReduceL2", &[(&y).into(), Input::Ints(axes)], &[])?;
    let mean = op.onnx("ReduceMean", &[(&spatial).into(), Input::Ints(&[-1])], &[])?;
    let denom = op.onnx("Add", &[(&mean).into(), Input::F32(1e-6)], &[])?;
    let response = op.div(&spatial, &denom)?;
    let scaled = op.mul(&y, &response)?;
    let weighted = op.mul(&scale, &scaled)?;
    let shifted = op.add(&weighted, &bias)?;
    op.add(&shifted, &y)
}
