//! Source-neutral residual image classification over original convolution and BatchNorm tensors.
use super::conv_norm::{ConvBatchNorm, pooled_classifier};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits},
    component::{LinearWeights, TensorBinding},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub struct ResidualBlock {
    pub main: Vec<ConvBatchNorm>,
    pub shortcut: Option<ConvBatchNorm>,
}

pub struct ResNet {
    pub channels: usize,
    pub epsilon: f32,
    pub stem: ConvBatchNorm,
    pub blocks: Vec<ResidualBlock>,
    pub classifier: Option<LinearWeights>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("residual image classifier: {message}"))
}

impl ResNet {
    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        if self.channels == 0
            || self.blocks.is_empty()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "positive pixel channels, at least one residual block and finite positive BatchNorm epsilon are required",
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
        let (output, width) = graph.ops().with_scope("resnet", |op| {
            let (stem, mut channels) = self.stem.forward(op, &self.tensors, &pixels, self.channels, self.epsilon)?;
            let mut hidden = op.onnx(
                "MaxPool",
                &[(&stem).into()],
                &[
                    ("kernel_shape", Attribute::Ints(vec![3; 2])),
                    ("strides", Attribute::Ints(vec![2; 2])),
                    ("pads", Attribute::Ints(vec![1; 4])),
                ],
            )?;
            for (index, block) in self.blocks.iter().enumerate() {
                (hidden, channels) = op.with_scope(format!("blocks/{index}"), |op| {
                    if block.main.is_empty() {
                        return Err(invalid(format!("residual block {index} must have a main convolution path")));
                    }
                    let mut main = hidden.clone();
                    let mut out = channels;
                    let mut strides = 1usize;
                    for conv in &block.main {
                        strides = strides.checked_mul(conv.stride)
                            .ok_or_else(|| invalid(format!("residual block {index} stride product overflows")))?;
                        (main, out) = conv.forward(op, &self.tensors, &main, out, self.epsilon)?;
                    }
                    let (shortcut, shortcut_channels, shortcut_stride) = match &block.shortcut {
                        Some(projection) => {
                            let (value, width) = projection.forward(op, &self.tensors, &hidden, channels, self.epsilon)?;
                            (value, width, projection.stride)
                        }
                        None => (hidden.clone(), channels, 1),
                    };
                    if out != shortcut_channels || strides != shortcut_stride {
                        return Err(invalid(format!("residual block {index} main and shortcut disagree: {out} vs {shortcut_channels} channels, stride {strides} vs {shortcut_stride}")));
                    }
                    let sum = op.add(&main, &shortcut)?;
                    Ok((op.unary("Relu", &sum)?, out))
                })?;
            }
            let Some(classifier) = &self.classifier else {
                return Ok((hidden, channels));
            };
            pooled_classifier(op, &self.tensors, &hidden, channels, classifier)
        })?;
        graph.output(
            if self.classifier.is_some() {
                "logits"
            } else {
                "hidden_states"
            },
            &output,
        )?;
        Ok((graph.finish()?, width))
    }
}
