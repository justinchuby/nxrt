//! Fuse a prepared mask and an image feature map into spatial memory.

use super::{
    spatial_feature_pyramid::sine_positions,
    spatial_mask_downsampler::{SpatialMaskDownsampler, convolution},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct SpatialMemoryBlock {
    pub depthwise: [Parameter; 2],
    pub padding: usize,
    pub norm: LayerNorm,
    pub expand: Linear,
    pub contract: Linear,
    pub activation: Activation,
    pub scale: Parameter,
}

pub struct SpatialMemoryEncoder {
    pub input_width: NonZeroUsize,
    pub memory_width: NonZeroUsize,
    pub grid: [usize; 2],
    pub mask_shape: [usize; 2],
    pub mask: SpatialMaskDownsampler,
    pub feature_projection: [Parameter; 2],
    pub blocks: Vec<SpatialMemoryBlock>,
    pub memory_projection: [Parameter; 2],
}

impl SpatialMemoryEncoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("spatial_memory_encoder");
        let batch = graph.symbol("batch")?;
        let [h, w] = self.grid;
        let [mh, mw] = self.mask_shape;
        let image = graph.input(
            "vision_features",
            DataType::Float32,
            vec![batch, self.input_width.get().into(), h.into(), w.into()],
        )?;
        let mask = graph.input(
            "memory_masks",
            DataType::Float32,
            vec![batch, 1.into(), mh.into(), mw.into()],
        )?;
        let [memory, positions] = self.forward(&mut graph.ops(), &image, mask)?;
        graph.output("memory_features", &memory)?;
        graph.output("memory_positions", &positions)?;
        graph.finish()
    }

    fn forward(&self, op: &mut OpBuilder<'_>, image: &Value, mask: Value) -> Result<[Value; 2]> {
        let mask = op.with_scope("mask", |op| self.mask.forward(op, mask))?;
        let image = convolution(op, image, &self.feature_projection, 1, 0, 1)?;
        let mut x = op.add(&image, &mask)?;
        let groups = i64::try_from(self.input_width.get()).map_err(|_| {
            MobiusError::InvalidArgument("spatial memory width exceeds ONNX Int64".into())
        })?;
        for (i, block) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("blocks/{i}"), |op| {
                let pad = i64::try_from(block.padding).map_err(|_| {
                    MobiusError::InvalidArgument(
                        "spatial memory depthwise padding exceeds ONNX Int64".into(),
                    )
                })?;
                let y = convolution(op, &x, &block.depthwise, 1, pad, groups)?;
                let y = op.transpose(&y, &[0, 2, 3, 1])?;
                let y = block.norm.forward(op, y)?;
                let y = block.expand.forward(op, y)?;
                let y = block.activation.forward(op, y)?;
                let y = block.contract.forward(op, y)?;
                let scale = read_parameter(op, &block.scale, DataType::Float32)?;
                let y = op.mul(&y, &scale)?;
                let y = op.transpose(&y, &[0, 3, 1, 2])?;
                op.add(&x, &y)
            })?;
        }
        let memory = convolution(op, &x, &self.memory_projection, 1, 0, 1)?;
        let positions = sine_positions(op, &memory, self.grid, self.memory_width.get())?;
        Ok([memory, positions])
    }
}
