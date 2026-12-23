//! Symbolic inverted-residual vision trunk with explicit depthwise blocks.
use super::conv_norm::{ConvBatchNorm, pooled_classifier};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits},
    component::{LinearWeights, TensorBinding},
};
use nxrt_ir::{DataType, Graph};
use std::collections::BTreeMap;

pub struct InvertedResidual {
    pub layers: [ConvBatchNorm; 3],
    pub residual: bool,
}

pub struct MobileNet {
    pub channels: usize,
    pub epsilon: f32,
    pub stem: Vec<ConvBatchNorm>,
    pub blocks: Vec<InvertedResidual>,
    pub tail: ConvBatchNorm,
    pub classifier: Option<LinearWeights>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl MobileNet {
    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        if self.channels == 0
            || self.stem.is_empty()
            || self.blocks.is_empty()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(MobiusError::InvalidArgument(
                "inverted residual encoder requires positive channels and epsilon and nonempty stem and blocks".into(),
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
        let (output, channels) = graph.ops().with_scope("mobilenet", |op| {
            let mut hidden = pixels;
            let mut channels = self.channels;
            for (i, layer) in self.stem.iter().enumerate() {
                (hidden, channels) = op.with_scope(format!("stem/{i}"), |op| {
                    layer.forward(op, &self.tensors, &hidden, channels, self.epsilon)
                })?;
            }
            for (i, block) in self.blocks.iter().enumerate() {
                (hidden, channels) = op.with_scope(format!("blocks/{i}"), |op| {
                    let mut x = hidden.clone();
                    let mut out = channels;
                    for layer in &block.layers {
                        (x, out) = layer.forward(op, &self.tensors, &x, out, self.epsilon)?;
                    }
                    if block.residual {
                        if out != channels || block.layers.iter().any(|layer| layer.stride != 1) {
                            return Err(MobiusError::InvalidArgument(format!(
                                "inverted residual block {i} must preserve channels and spatial stride before addition"
                            )));
                        }
                        x = op.add(&hidden, &x)?;
                    }
                    Ok((x, out))
                })?;
            }
            let (hidden, channels) = self.tail.forward(op, &self.tensors, &hidden, channels, self.epsilon)?;
            if let Some(head) = &self.classifier {
                pooled_classifier(op, &self.tensors, &hidden, channels, head)
            } else {
                Ok((hidden, channels))
            }
        })?;
        graph.output(
            if self.classifier.is_some() {
                "logits"
            } else {
                "hidden_states"
            },
            &output,
        )?;
        Ok((graph.finish()?, channels))
    }
}
