//! Hierarchical image classifier with spatial key/value reduction and convolutional MLPs.

use super::spatial_conv::{SpatialProjection, parameter, shaped_parameter};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub struct ChannelNorm {
    pub scale: String,
    pub bias: String,
}

pub struct SpatialReduction {
    pub projection: SpatialProjection,
    pub norm: ChannelNorm,
}

pub struct SpatialAttention {
    pub heads: usize,
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub output: LinearWeights,
    pub reduction: Option<SpatialReduction>,
}

pub struct SpatialMlp {
    pub expand: LinearWeights,
    pub depthwise: SpatialProjection,
    pub activation: Activation,
    pub contract: LinearWeights,
}

pub struct SpatialBlock {
    pub attention_norm: ChannelNorm,
    pub attention: SpatialAttention,
    pub mlp_norm: ChannelNorm,
    pub mlp: SpatialMlp,
}

pub struct SpatialStage {
    pub patch: SpatialProjection,
    pub patch_norm: ChannelNorm,
    pub blocks: Vec<SpatialBlock>,
    pub output_norm: ChannelNorm,
}

pub struct SpatialReductionVision {
    pub pixel_channels: usize,
    pub stages: Vec<SpatialStage>,
    pub classifier: LinearWeights,
    pub epsilon: f32,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("spatial-reduction vision: {message}"))
}

fn dim(n: usize) -> Result<i64> {
    i64::try_from(n)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid(format!("dimension {n} must be positive and fit ONNX Int64")))
}

fn to_tokens(op: &mut OpBuilder<'_>, grid: &Value, channels: usize) -> Result<Value> {
    let rows = op.reshape_to(grid, &[0, dim(channels)?, -1])?;
    op.transpose(&rows, &[0, 2, 1])
}

fn to_grid(
    op: &mut OpBuilder<'_>,
    tokens: &Value,
    channels: usize,
    height_width: &Value,
) -> Result<Value> {
    let rows = op.transpose(tokens, &[0, 2, 1])?;
    let shape = op.onnx(
        "Concat",
        &[Input::Ints(&[1, dim(channels)?]), height_width.into()],
        &[("axis", Attribute::Int(0))],
    )?;
    op.reshape(&rows, &shape)
}

impl SpatialReductionVision {
    fn normalize(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        channels: usize,
        weights: &ChannelNorm,
    ) -> Result<Value> {
        LayerNorm::new(
            shaped_parameter(&self.tensors, &weights.scale, &[channels])?,
            Some(shaped_parameter(&self.tensors, &weights.bias, &[channels])?),
            self.epsilon,
            DataType::Float32,
        )?
        .forward(op, x)
    }

    fn linear(
        &self,
        weights: &LinearWeights,
        input: usize,
        output: Option<usize>,
    ) -> Result<Linear> {
        let linear = Linear::new(
            parameter(&self.tensors, &weights.weight)?,
            weights
                .bias
                .as_deref()
                .map(|name| parameter(&self.tensors, name))
                .transpose()?,
            DataType::Float32,
        )?;
        if linear.input_width() != input || output.is_some_and(|n| n != linear.output_width()) {
            return Err(invalid(format!(
                "projection {:?} with shape [{}, {}] must consume {input} channels and match output width {output:?}",
                weights.weight,
                linear.output_width(),
                linear.input_width()
            )));
        }
        Ok(linear)
    }

    fn attention(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        width: usize,
        height_width: &Value,
        a: &SpatialAttention,
    ) -> Result<Value> {
        let query = self.linear(&a.query, width, None)?;
        let projected = query.output_width();
        let heads = dim(a.heads)?;
        if !projected.is_multiple_of(a.heads) {
            return Err(invalid(format!(
                "projected width {projected} is not divisible by {} heads",
                a.heads
            )));
        }
        let head_dim = dim(projected / a.heads)?;
        let key = self.linear(&a.key, width, Some(projected))?;
        let value = self.linear(&a.value, width, Some(projected))?;
        let output = self.linear(&a.output, projected, Some(width))?;

        let kv = if let Some(reduction) = &a.reduction {
            let grid = to_grid(op, x, width, height_width)?;
            let (reduced, reduced_width) =
                reduction
                    .projection
                    .forward(op, &self.tensors, &grid, width)?;
            if reduced_width != width {
                return Err(invalid(format!(
                    "spatial reduction must preserve key/value width {width}, got {reduced_width}"
                )));
            }
            let rows = to_tokens(op, &reduced, width)?;
            self.normalize(op, rows, width, &reduction.norm)?
        } else {
            x.clone()
        };
        let mut project = |linear: &Linear, source: &Value, perm: &[i64]| {
            let y = linear.forward(op, source.clone())?;
            let y = op.reshape_to(&y, &[0, 0, heads, head_dim])?;
            op.transpose(&y, perm)
        };
        let q = project(&query, x, &[0, 2, 1, 3])?;
        let k = project(&key, &kv, &[0, 2, 3, 1])?;
        let v = project(&value, &kv, &[0, 2, 1, 3])?;
        let scores = op.matmul(&q, &k)?;
        let scale = (head_dim as f64).sqrt().recip() as f32;
        let scores = op.onnx("Mul", &[(&scores).into(), Input::F32(scale)], &[])?;
        let probs = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let context = op.matmul(&probs, &v)?;
        let context = op.transpose(&context, &[0, 2, 1, 3])?;
        let context = op.reshape_to(&context, &[0, 0, dim(projected)?])?;
        output.forward(op, context)
    }

    fn block(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        width: usize,
        height_width: &Value,
        block: &SpatialBlock,
    ) -> Result<Value> {
        let y = self.normalize(op, x.clone(), width, &block.attention_norm)?;
        let y = self.attention(op, &y, width, height_width, &block.attention)?;
        let x = op.add(&x, &y)?;

        let y = self.normalize(op, x.clone(), width, &block.mlp_norm)?;
        let expand = self.linear(&block.mlp.expand, width, None)?;
        let inner = expand.output_width();
        let y = expand.forward(op, y)?;
        let grid = to_grid(op, &y, inner, height_width)?;
        let conv = &block.mlp.depthwise;
        if conv.groups != inner || conv.stride != 1 {
            return Err(invalid(
                "MLP convolution must be depthwise with unit stride",
            ));
        }
        let weights = parameter(&self.tensors, &conv.weight)?;
        let shape = &weights.binding().logical_shape;
        let kernel = conv.padding.checked_mul(2).and_then(|n| n.checked_add(1));
        if !kernel.is_some_and(|n| shape.as_slice() == [inner, 1, n, n]) {
            return Err(invalid(format!(
                "MLP convolution {:?} with shape {shape:?} and padding {} must preserve all {inner} channels and both spatial axes",
                conv.weight, conv.padding
            )));
        }
        let (grid, _) = conv.forward(op, &self.tensors, &grid, inner)?;
        let y = to_tokens(op, &grid, inner)?;
        let y = block.mlp.activation.forward(op, y)?;
        let y = self
            .linear(&block.mlp.contract, inner, Some(width))?
            .forward(op, y)?;
        op.add(&x, &y)
    }

    /// Build symbolic spatial axes for a batch of one. Each stage's patch grid must
    /// fit that stage's unpadded key/value reduction kernel, if present.
    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        dim(self.pixel_channels)?;
        if self.stages.is_empty() || self.stages.iter().any(|stage| stage.blocks.is_empty()) {
            return Err(invalid(
                "at least one stage with nonempty blocks is required",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let h = graph.symbol("image_height")?;
        let w = graph.symbol("image_width")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1usize.into(), self.pixel_channels.into(), h, w],
        )?;
        let (logits, labels) = graph.ops().with_scope("visual_classifier", |op| {
            let mut x = pixels;
            let mut width = self.pixel_channels;
            for (i, stage) in self.stages.iter().enumerate() {
                (x, width) = op.with_scope(format!("stages/{i}"), |op| {
                    let (grid, channels) = stage.patch.forward(op, &self.tensors, &x, width)?;
                    let height_width =
                        op.onnx("Shape", &[(&grid).into()], &[("start", Attribute::Int(2))])?;
                    let tokens = to_tokens(op, &grid, channels)?;
                    let mut tokens = self.normalize(op, tokens, channels, &stage.patch_norm)?;
                    for (j, block) in stage.blocks.iter().enumerate() {
                        tokens = op.with_scope(format!("blocks/{j}"), |op| {
                            self.block(op, tokens, channels, &height_width, block)
                        })?;
                    }
                    let tokens = self.normalize(op, tokens, channels, &stage.output_norm)?;
                    let output = if i + 1 == self.stages.len() {
                        tokens
                    } else {
                        to_grid(op, &tokens, channels, &height_width)?
                    };
                    Ok((output, channels))
                })?;
            }
            let pooled = op.onnx(
                "ReduceMean",
                &[(&x).into(), Input::Ints(&[1])],
                &[("keepdims", Attribute::Int(0))],
            )?;
            let classifier = self.linear(&self.classifier, width, None)?;
            Ok((classifier.forward(op, pooled)?, classifier.output_width()))
        })?;
        graph.output("logits", &logits)?;
        Ok((graph.finish()?, labels))
    }
}
