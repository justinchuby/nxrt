//! Feed-forward normalized spatial convolution stack with optional global pooling head.
use super::conv_norm::{ConvBatchNorm, pooled_classifier};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits},
    component::{LinearWeights, TensorBinding},
};
use nxrt_ir::{DataType, Graph};
use std::collections::BTreeMap;

pub enum SpatialStackOutput {
    Features,
    PooledLogits,
    Classifier(LinearWeights),
}

pub struct SpatialStack {
    pub channels: usize,
    pub epsilon: f32,
    pub layers: Vec<ConvBatchNorm>,
    pub output: SpatialStackOutput,
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl SpatialStack {
    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        if self.channels == 0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
            || self.layers.is_empty()
        {
            return Err(MobiusError::InvalidArgument(
                "spatial convolution stack requires positive input channels and BatchNorm epsilon and at least one layer".into(),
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
        let (output, channels, pooled) = graph.ops().with_scope("spatial_stack", |op| {
            let mut hidden = pixels;
            let mut channels = self.channels;
            for (index, layer) in self.layers.iter().enumerate() {
                (hidden, channels) = op.with_scope(format!("layer/{index}"), |op| {
                    layer.forward(op, &self.tensors, &hidden, channels, self.epsilon)
                })?;
            }
            match &self.output {
                SpatialStackOutput::Features | SpatialStackOutput::PooledLogits => {
                    let pooled = op.unary("GlobalAveragePool", &hidden)?;
                    let pooled = op.reshape_to(&pooled, &[0, -1])?;
                    if matches!(&self.output, SpatialStackOutput::Features) {
                        Ok((hidden, channels, Some(pooled)))
                    } else {
                        Ok((pooled, channels, None))
                    }
                }
                SpatialStackOutput::Classifier(head) => {
                    let (logits, labels) =
                        pooled_classifier(op, &self.tensors, &hidden, channels, head)?;
                    Ok((logits, labels, None))
                }
            }
        })?;
        graph.output(
            if pooled.is_some() {
                "hidden_states"
            } else {
                "logits"
            },
            &output,
        )?;
        if let Some(pooled) = pooled {
            graph.output("pooler_output", &pooled)?;
        }
        Ok((graph.finish()?, channels))
    }
}
