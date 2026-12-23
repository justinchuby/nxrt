//! Grouped residual bottlenecks with optional channel gates and global classification.
use super::{
    conv_norm::{ConvBatchNorm, pooled_classifier},
    spatial_conv::SpatialProjection,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
};
use nxrt_ir::{DataType, Graph};
use std::collections::BTreeMap;

pub struct SqueezeExcitation {
    pub reduce: SpatialProjection,
    pub expand: SpatialProjection,
}

pub struct GroupedBottleneck {
    pub entry: ConvBatchNorm,
    pub spatial: ConvBatchNorm,
    pub gate: Option<SqueezeExcitation>,
    pub exit: ConvBatchNorm,
    pub shortcut: Option<ConvBatchNorm>,
}

pub struct GroupedBottleneckVision {
    pub channels: usize,
    pub epsilon: f32,
    pub stem: ConvBatchNorm,
    pub blocks: Vec<GroupedBottleneck>,
    pub classifier: LinearWeights,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("grouped bottleneck vision: {message}"))
}

impl SqueezeExcitation {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        tensors: &BTreeMap<String, TensorBinding>,
        input: &Value,
        channels: usize,
    ) -> Result<Value> {
        for projection in [&self.reduce, &self.expand] {
            if projection.stride != 1
                || projection.padding != 0
                || projection.groups != 1
                || !tensors
                    .get(&projection.weight)
                    .is_some_and(|p| matches!(p.logical_shape.as_slice(), [_, _, 1, 1]))
            {
                return Err(invalid(format!(
                    "squeeze-excitation projection {:?} must be a dense 1x1 convolution with unit stride and no padding",
                    projection.weight
                )));
            }
        }
        let pooled = op.unary("GlobalAveragePool", input)?;
        let (reduced, reduced_channels) = self.reduce.forward(op, tensors, &pooled, channels)?;
        let reduced = op.unary("Relu", &reduced)?;
        let (expanded, expanded_channels) =
            self.expand
                .forward(op, tensors, &reduced, reduced_channels)?;
        if expanded_channels != channels {
            return Err(invalid(format!(
                "squeeze-excitation expands to {expanded_channels} rather than the input's {channels} channels"
            )));
        }
        let gate = op.unary("Sigmoid", &expanded)?;
        op.mul(input, &gate)
    }
}

impl GroupedBottleneckVision {
    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        if self.channels == 0
            || self.blocks.is_empty()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "positive pixel channels, at least one block and finite positive BatchNorm epsilon are required",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let height = graph.symbol("image_height")?;
        let width = graph.symbol("image_width")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1usize.into(), self.channels.into(), height, width],
        )?;
        let tensors = &self.tensors;
        let epsilon = self.epsilon;
        let (logits, labels) = graph.ops().with_scope("grouped_bottleneck_vision", |op| {
            let (mut hidden, mut channels) =
                self.stem.forward(op, tensors, &pixels, self.channels, epsilon)?;
            for (i, block) in self.blocks.iter().enumerate() {
                (hidden, channels) = op.with_scope(format!("blocks/{i}"), |op| {
                    let (entered, inner) =
                        block.entry.forward(op, tensors, &hidden, channels, epsilon)?;
                    let (spatial, inner) =
                        block.spatial.forward(op, tensors, &entered, inner, epsilon)?;
                    let spatial = match &block.gate {
                        Some(gate) => op.with_scope("channel_gate", |op| {
                            gate.forward(op, tensors, &spatial, inner)
                        })?,
                        None => spatial,
                    };
                    let (main, out) = block.exit.forward(op, tensors, &spatial, inner, epsilon)?;
                    let stride = block
                        .entry
                        .stride
                        .checked_mul(block.spatial.stride)
                        .and_then(|s| s.checked_mul(block.exit.stride))
                        .ok_or_else(|| invalid(format!("block {i} stride product overflows")))?;
                    let (shortcut, shortcut_channels, shortcut_stride) = match &block.shortcut {
                        Some(layer) => {
                            let (value, width) =
                                layer.forward(op, tensors, &hidden, channels, epsilon)?;
                            (value, width, layer.stride)
                        }
                        None => (hidden.clone(), channels, 1),
                    };
                    if out != shortcut_channels || stride != shortcut_stride {
                        return Err(invalid(format!(
                            "block {i} main and shortcut disagree: {out} vs {shortcut_channels} channels, stride {stride} vs {shortcut_stride}"
                        )));
                    }
                    let sum = op.add(&main, &shortcut)?;
                    Ok((op.unary("Relu", &sum)?, out))
                })?;
            }
            pooled_classifier(op, tensors, &hidden, channels, &self.classifier)
        })?;
        graph.output("logits", &logits)?;
        Ok((graph.finish()?, labels))
    }
}
