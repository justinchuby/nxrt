//! Pooling-based residual image encoder with source-owned parameters.
use super::{
    conv_norm::pooled_classifier,
    spatial_conv::{SpatialProjection, parameter, shaped_parameter},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub struct GroupNormWeights {
    pub scale: String,
    pub bias: String,
}

pub struct PoolFormerBlock {
    pub before: GroupNormWeights,
    pub after: GroupNormWeights,
    pub expand: SpatialProjection,
    pub contract: SpatialProjection,
    pub activation: Activation,
    pub scales: Option<[String; 2]>,
}

pub struct PoolFormerStage {
    pub patch: SpatialProjection,
    pub blocks: Vec<PoolFormerBlock>,
}

pub struct PoolFormerHead {
    pub norm: GroupNormWeights,
    pub classifier: LinearWeights,
}

pub struct PoolFormer {
    pub channels: usize,
    pub pool_size: usize,
    pub epsilon: f32,
    pub stages: Vec<PoolFormerStage>,
    pub head: Option<PoolFormerHead>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("pooling image encoder: {message}"))
}

impl PoolFormer {
    fn normalize(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        norm: &GroupNormWeights,
    ) -> Result<Value> {
        let scale = read_parameter(
            op,
            &shaped_parameter(&self.tensors, &norm.scale, &[channels])?,
            DataType::Float32,
        )?;
        let bias = read_parameter(
            op,
            &shaped_parameter(&self.tensors, &norm.bias, &[channels])?,
            DataType::Float32,
        )?;
        op.onnx(
            "GroupNormalization",
            &[x.into(), (&scale).into(), (&bias).into()],
            &[
                ("num_groups", Attribute::Int(1)),
                ("epsilon", Attribute::Float(self.epsilon)),
            ],
        )
    }

    fn scale_branch(
        &self,
        op: &mut OpBuilder<'_>,
        y: Value,
        channels: usize,
        scale: Option<&str>,
    ) -> Result<Value> {
        let Some(scale) = scale else { return Ok(y) };
        let parameter = shaped_parameter(&self.tensors, scale, &[channels])?;
        let original = read_parameter(op, &parameter, DataType::Float32)?;
        let scale = op.reshape_to(&original, &[1, -1, 1, 1])?;
        op.mul(&y, &scale)
    }

    fn pointwise(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        projection: &SpatialProjection,
    ) -> Result<(Value, usize)> {
        let weight = parameter(&self.tensors, &projection.weight)?;
        if !matches!(weight.binding().logical_shape.as_slice(), [_, _, 1, 1])
            || projection.stride != 1
            || projection.padding != 0
            || projection.groups != 1
        {
            return Err(invalid(format!(
                "{:?} must be a dense, unpadded 1x1 projection with stride one; restore the original pointwise geometry",
                projection.weight
            )));
        }
        projection.forward(op, &self.tensors, x, channels)
    }

    fn block(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        c: usize,
        size: i64,
        block: &PoolFormerBlock,
    ) -> Result<Value> {
        let normalized = self.normalize(op, x, c, &block.before)?;
        let pooled = op.onnx(
            "AveragePool",
            &[(&normalized).into()],
            &[
                ("kernel_shape", Attribute::Ints(vec![size; 2])),
                ("strides", Attribute::Ints(vec![1; 2])),
                ("pads", Attribute::Ints(vec![size / 2; 4])),
                ("count_include_pad", Attribute::Int(0)),
            ],
        )?;
        let mixed = op.sub(&pooled, &normalized)?;
        let mixed =
            self.scale_branch(op, mixed, c, block.scales.as_ref().map(|s| s[0].as_str()))?;
        let residual = op.add(x, &mixed)?;
        let y = self.normalize(op, &residual, c, &block.after)?;
        let (y, inner) = self.pointwise(op, &y, c, &block.expand)?;
        let y = block.activation.forward(op, y)?;
        let (y, out) = self.pointwise(op, &y, inner, &block.contract)?;
        if out != c {
            return Err(invalid(format!(
                "pointwise path returns {out} channels but the residual has {c}"
            )));
        }
        let y = self.scale_branch(op, y, c, block.scales.as_ref().map(|s| s[1].as_str()))?;
        op.add(&residual, &y)
    }

    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        let size = i64::try_from(self.pool_size)
            .ok()
            .filter(|n| n % 2 == 1)
            .ok_or_else(|| invalid("pool_size must be positive, odd and fit ONNX Int64"))?;
        if self.channels == 0
            || self.stages.is_empty()
            || self.stages.iter().any(|s| s.blocks.is_empty())
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "positive pixel channels and epsilon and nonempty pooling stages are required",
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
        let (output, width) = graph.ops().with_scope("poolformer", |op| {
            let mut x = input;
            let mut channels = self.channels;
            for (i, stage) in self.stages.iter().enumerate() {
                (x, channels) = op.with_scope(format!("stages/{i}"), |op| {
                    let (mut x, width) = stage.patch.forward(op, &self.tensors, &x, channels)?;
                    for (n, block) in stage.blocks.iter().enumerate() {
                        x = op.with_scope(format!("blocks/{n}"), |op| {
                            self.block(op, &x, width, size, block)
                        })?;
                    }
                    Ok((x, width))
                })?;
            }
            if let Some(head) = &self.head {
                let normalized = self.normalize(op, &x, channels, &head.norm)?;
                pooled_classifier(op, &self.tensors, &normalized, channels, &head.classifier)
            } else {
                Ok((x, channels))
            }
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
