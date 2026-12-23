//! Interleaved spatial bottlenecks and per-patch-offset transformer stages.
//! Activations use the Float32 vision interface; parameter reads preserve external storage.
use super::{
    conv_norm::{ConvBatchNorm, pooled_classifier},
    convnext::ChannelNorm,
    spatial_conv::{parameter, shaped_parameter},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub struct Bottleneck {
    pub expand: ConvBatchNorm,
    pub depthwise: ConvBatchNorm,
    pub reduce: ConvBatchNorm,
    pub residual: bool,
}

pub struct PatchTransformerBlock {
    pub attention_norm: ChannelNorm,
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub attention_output: LinearWeights,
    pub mlp_norm: ChannelNorm,
    pub mlp_expand: LinearWeights,
    pub mlp_reduce: LinearWeights,
}

pub struct PatchStage {
    pub downsample: Bottleneck,
    pub local: ConvBatchNorm,
    /// Bias-free pointwise convolution, without normalization or activation.
    pub embed: String,
    pub patch_size: [usize; 2],
    pub heads: usize,
    pub blocks: Vec<PatchTransformerBlock>,
    pub final_norm: ChannelNorm,
    pub project: ConvBatchNorm,
    pub fuse: ConvBatchNorm,
}

pub enum SpatialStage {
    Bottlenecks(Vec<Bottleneck>),
    Patches(Box<PatchStage>),
}

pub struct PatchFoldVision {
    /// Static height and width, in NCHW order.
    pub image_size: [usize; 2],
    pub channels: usize,
    pub batch_norm_epsilon: f32,
    /// Activation after the designated spatial and token projections.
    pub activation: Activation,
    pub stem: ConvBatchNorm,
    pub stages: Vec<SpatialStage>,
    pub tail: ConvBatchNorm,
    pub classifier: LinearWeights,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("patch-fold vision: {message}"))
}

struct PatchLayout {
    patch: [i64; 2],
    grid: [i64; 2],
    offsets: i64,
    tokens: i64,
}

impl PatchLayout {
    fn new(op: &OpBuilder<'_>, x: &Value, size: [usize; 2]) -> Result<Self> {
        let shape = &op
            .type_info(x)?
            .ok_or_else(|| invalid("patch embedding must have static NCHW geometry"))?
            .shape;
        if shape.len() != 4 || shape[0].as_const() != Some(1) {
            return Err(invalid(
                "patch embedding must have static batch-one NCHW geometry",
            ));
        }
        let mut patch = [0; 2];
        let mut grid = [0; 2];
        for axis in 0..2 {
            let extent = shape[axis + 2]
                .as_const()
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    invalid("patch embedding spatial axes must be static and positive")
                })?;
            let side = i64::try_from(size[axis])
                .ok()
                .filter(|&n| n > 0 && extent % n == 0)
                .ok_or_else(|| {
                    invalid(format!(
                        "patch axis {axis} of size {} must divide feature extent {extent}; supply an aligned static image",
                        size[axis]
                    ))
                })?;
            patch[axis] = side;
            grid[axis] = extent / side;
        }
        let product = |[h, w]: [i64; 2]| {
            h.checked_mul(w)
                .ok_or_else(|| invalid("patch area or token count exceeds ONNX Int64"))
        };
        Ok(Self {
            patch,
            grid,
            offsets: product(patch)?,
            tokens: product(grid)?,
        })
    }

    fn unfold(&self, op: &mut OpBuilder<'_>, x: &Value, channels: i64) -> Result<Value> {
        let [ph, pw] = self.patch;
        let [gh, gw] = self.grid;
        let x = op.reshape_to(x, &[1, channels, gh, ph, gw, pw])?;
        // Each (dy, dx) is its own batch lane; attention mixes patch positions only.
        let x = op.transpose(&x, &[0, 3, 5, 2, 4, 1])?;
        op.reshape_to(&x, &[self.offsets, self.tokens, channels])
    }

    fn fold(&self, op: &mut OpBuilder<'_>, x: &Value, channels: i64) -> Result<Value> {
        let [ph, pw] = self.patch;
        let [gh, gw] = self.grid;
        let x = op.reshape_to(x, &[1, ph, pw, gh, gw, channels])?;
        let x = op.transpose(&x, &[0, 5, 3, 1, 4, 2])?;
        op.reshape_to(&x, &[1, channels, gh * ph, gw * pw])
    }
}

impl PatchFoldVision {
    fn conv(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &ConvBatchNorm,
        x: &Value,
        channels: usize,
        activate: bool,
    ) -> Result<(Value, usize)> {
        let (x, channels) =
            layer.forward(op, &self.tensors, x, channels, self.batch_norm_epsilon)?;
        let x = if activate {
            self.activation.forward(op, x)?
        } else {
            x
        };
        Ok((x, channels))
    }

    fn bottleneck(
        &self,
        op: &mut OpBuilder<'_>,
        block: &Bottleneck,
        input: &Value,
        channels: usize,
    ) -> Result<(Value, usize)> {
        let (x, expanded) = self.conv(op, &block.expand, input, channels, true)?;
        let (x, depthwise) = self.conv(op, &block.depthwise, &x, expanded, true)?;
        let (x, out) = self.conv(op, &block.reduce, &x, depthwise, false)?;
        if block.residual {
            if out != channels
                || [&block.expand, &block.depthwise, &block.reduce]
                    .iter()
                    .any(|layer| layer.stride != 1)
            {
                return Err(invalid(
                    "a residual bottleneck must preserve channels and extent",
                ));
            }
            Ok((op.add(input, &x)?, out))
        } else {
            Ok((x, out))
        }
    }

    fn norm(
        &self,
        op: &mut OpBuilder<'_>,
        spec: &ChannelNorm,
        x: Value,
        width: usize,
    ) -> Result<Value> {
        LayerNorm::new(
            shaped_parameter(&self.tensors, &spec.scale, &[width])?,
            Some(shaped_parameter(&self.tensors, &spec.bias, &[width])?),
            spec.epsilon,
            DataType::Float32,
        )?
        .forward(op, x)
    }

    fn linear(
        &self,
        op: &mut OpBuilder<'_>,
        layout: &PatchLayout,
        spec: &LinearWeights,
        x: &Value,
    ) -> Result<Value> {
        if spec.scale.is_some() {
            return Err(invalid("patch projections require unscaled affine weights"));
        }
        let linear = Linear::new(
            parameter(&self.tensors, &spec.weight)?,
            spec.bias
                .as_deref()
                .map(|name| parameter(&self.tensors, name))
                .transpose()?,
            DataType::Float32,
        )?;
        let input_width = op
            .type_info(x)?
            .and_then(|info| info.shape.last())
            .and_then(|dim| dim.as_const())
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("token projection needs a static positive input width"))?;
        let output_width = i64::try_from(linear.output_width())
            .map_err(|_| invalid("token projection output width exceeds ONNX Int64"))?;
        let input = op.reshape_to(x, &[-1, input_width])?;
        let output = linear.forward(op, input)?;
        op.reshape_to(&output, &[layout.offsets, layout.tokens, output_width])
    }

    fn transformer(
        &self,
        op: &mut OpBuilder<'_>,
        stage: &PatchStage,
        block: &PatchTransformerBlock,
        layout: &PatchLayout,
        width: usize,
        x: Value,
    ) -> Result<Value> {
        let heads = i64::try_from(stage.heads)
            .ok()
            .filter(|&n| n > 0 && width.is_multiple_of(stage.heads))
            .ok_or_else(|| {
                invalid(format!(
                    "{} heads must divide hidden width {width}",
                    stage.heads
                ))
            })?;
        let head_width = i64::try_from(width / stage.heads)
            .map_err(|_| invalid("attention head width exceeds ONNX Int64"))?;
        let normalized = self.norm(op, &block.attention_norm, x.clone(), width)?;
        let mut project = |weights, perm: &[i64]| {
            let p = self.linear(op, layout, weights, &normalized)?;
            let p = op.reshape_to(&p, &[layout.offsets, layout.tokens, heads, head_width])?;
            op.transpose(&p, perm)
        };
        let q = project(&block.query, &[0, 2, 1, 3])?;
        let k = project(&block.key, &[0, 2, 3, 1])?;
        let v = project(&block.value, &[0, 2, 1, 3])?;
        let scores = op.matmul(&q, &k)?;
        let scores = op.onnx(
            "Div",
            &[(&scores).into(), Input::F32((head_width as f32).sqrt())],
            &[],
        )?;
        let probs = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let context = op.matmul(&probs, &v)?;
        let context = op.transpose(&context, &[0, 2, 1, 3])?;
        let context = op.reshape_to(&context, &[layout.offsets, layout.tokens, -1])?;
        let update = self.linear(op, layout, &block.attention_output, &context)?;
        let x = op.add(&update, &x)?;
        let normalized = self.norm(op, &block.mlp_norm, x.clone(), width)?;
        let expanded = self.linear(op, layout, &block.mlp_expand, &normalized)?;
        let activated = self.activation.forward(op, expanded)?;
        let update = self.linear(op, layout, &block.mlp_reduce, &activated)?;
        op.add(&update, &x)
    }

    fn patch_stage(
        &self,
        op: &mut OpBuilder<'_>,
        stage: &PatchStage,
        input: &Value,
        channels: usize,
    ) -> Result<(Value, usize)> {
        let (residual, channels) = self.bottleneck(op, &stage.downsample, input, channels)?;
        let (local, local_channels) = self.conv(op, &stage.local, &residual, channels, true)?;
        let weight = parameter(&self.tensors, &stage.embed)?;
        let &[width, in_channels, 1, 1] = weight.binding().logical_shape.as_slice() else {
            return Err(invalid(
                "patch embedding requires original [out,in,1,1] weights",
            ));
        };
        if width == 0 || in_channels != local_channels || stage.blocks.is_empty() {
            return Err(invalid(
                "patch embedding and transformer need matching, nonempty geometry",
            ));
        }
        let weight = read_parameter(op, &weight, DataType::Float32)?;
        let local = op.onnx("Conv", &[(&local).into(), (&weight).into()], &[])?;
        let layout = PatchLayout::new(op, &local, stage.patch_size)?;
        let width_i64 = i64::try_from(width)
            .map_err(|_| invalid("patch embedding width exceeds ONNX Int64"))?;
        let mut tokens = layout.unfold(op, &local, width_i64)?;
        for (index, block) in stage.blocks.iter().enumerate() {
            tokens = op.with_scope(format!("transformer/{index}"), |op| {
                self.transformer(op, stage, block, &layout, width, tokens)
            })?;
        }
        let tokens = self.norm(op, &stage.final_norm, tokens, width)?;
        let folded = layout.fold(op, &tokens, width_i64)?;
        let (projected, projected_channels) =
            self.conv(op, &stage.project, &folded, width, true)?;
        let fused = op.onnx(
            "Concat",
            &[(&residual).into(), (&projected).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let joined = channels
            .checked_add(projected_channels)
            .ok_or_else(|| invalid("fusion channel count overflow"))?;
        self.conv(op, &stage.fuse, &fused, joined, true)
    }

    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        let [height, width] = self.image_size;
        if [self.channels, height, width]
            .into_iter()
            .any(|n| n == 0 || i64::try_from(n).is_err())
            || self.stages.is_empty()
            || !self.batch_norm_epsilon.is_finite()
            || self.batch_norm_epsilon <= 0.
            || self.classifier.scale.is_some()
        {
            return Err(invalid(
                "requires positive static NCHW geometry, nonempty stages, valid BatchNorm epsilon and an unscaled classifier",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![
                1usize.into(),
                self.channels.into(),
                height.into(),
                width.into(),
            ],
        )?;
        let (output, labels) = graph.ops().with_scope("patch_fold_vision", |op| {
            let (mut x, mut channels) = self.conv(op, &self.stem, &pixels, self.channels, true)?;
            for (index, stage) in self.stages.iter().enumerate() {
                (x, channels) = op.with_scope(format!("stage/{index}"), |op| match stage {
                    SpatialStage::Bottlenecks(blocks) => {
                        for (index, block) in blocks.iter().enumerate() {
                            (x, channels) = op.with_scope(format!("block/{index}"), |op| {
                                self.bottleneck(op, block, &x, channels)
                            })?;
                        }
                        Ok((x, channels))
                    }
                    SpatialStage::Patches(stage) => self.patch_stage(op, stage, &x, channels),
                })?;
            }
            let (x, channels) = self.conv(op, &self.tail, &x, channels, true)?;
            pooled_classifier(op, &self.tensors, &x, channels, &self.classifier)
        })?;
        graph.output("logits", &output)?;
        Ok((graph.finish()?, labels))
    }
}
