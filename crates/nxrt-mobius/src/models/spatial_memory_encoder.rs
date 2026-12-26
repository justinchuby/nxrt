//! Fuse a prepared mask and an image feature map into spatial memory.

use super::{
    spatial_feature_pyramid::sine_positions,
    spatial_mask_downsampler::{SpatialMaskDownsampler, convolution, resize_mask},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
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

pub struct SpatialMemoryEntry {
    pub mask_from_points: bool,
    pub mask_scale: f32,
    pub mask_bias: f32,
    pub occlusion: Option<Parameter>,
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

    pub fn build_entry(&self, entry: &SpatialMemoryEntry, limits: Limits) -> Result<Graph> {
        if !entry.mask_scale.is_finite() || !entry.mask_bias.is_finite() {
            return Err(MobiusError::InvalidArgument(
                "spatial memory mask scale and bias must be finite".into(),
            ));
        }
        let extent = |n| {
            i64::try_from(n).ok().filter(|&n| n > 0).ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "spatial memory entry needs positive Int64 extents".into(),
                )
            })
        };
        let [h, w] = self.grid;
        let pixels = h.checked_mul(w).ok_or_else(|| {
            MobiusError::InvalidArgument("spatial memory raster size overflow".into())
        })?;
        extent(pixels)?;
        let grid = [extent(h)?, extent(w)?];
        let mask_size = [extent(self.mask_shape[0])?, extent(self.mask_shape[1])?];
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("spatial_memory_entry");
        let batch = graph.symbol("batch")?;
        let height = graph.symbol("logit_height")?;
        let width = graph.symbol("logit_width")?;
        let vision = graph.input(
            "vision_features",
            DataType::Float32,
            vec![pixels.into(), batch, self.input_width.get().into()],
        )?;
        let logits = graph.input(
            "mask_logits",
            DataType::Float32,
            vec![batch, 1.into(), height, width],
        )?;
        let score = if entry.occlusion.is_some() {
            Some(graph.input(
                "object_score_logits",
                DataType::Float32,
                vec![batch, 1.into()],
            )?)
        } else {
            None
        };
        let mut op = graph.ops();
        let vision = op.transpose(&vision, &[1, 2, 0])?;
        let vision = op.reshape_to(&vision, &[0, 0, grid[0], grid[1]])?;
        let logits = resize_mask(&mut op, &logits, mask_size)?;
        let mask = if entry.mask_from_points {
            let selected = op.onnx("Greater", &[(&logits).into(), Input::F32(0.)], &[])?;
            op.cast(&selected, DataType::Float32)?
        } else {
            op.unary("Sigmoid", &logits)?
        };
        let mask = op.onnx("Mul", &[(&mask).into(), Input::F32(entry.mask_scale)], &[])?;
        let mask = op.onnx("Add", &[(&mask).into(), Input::F32(entry.mask_bias)], &[])?;
        let [mut memory, positions] = self.forward(&mut op, &vision, mask)?;
        if let (Some(score), Some(occlusion)) = (score, &entry.occlusion) {
            let present = op.onnx("Greater", &[(&score).into(), Input::F32(0.)], &[])?;
            let absent = op.unary("Not", &present)?;
            let absent = op.cast(&absent, DataType::Float32)?;
            let absent = op.reshape_to(&absent, &[0, 1, 1, 1])?;
            let embedding = read_parameter(&mut op, occlusion, DataType::Float32)?;
            let embedding = op.reshape_to(&embedding, &[1, -1, 1, 1])?;
            let offset = op.mul(&absent, &embedding)?;
            memory = op.add(&memory, &offset)?;
        }
        let row_layout = |op: &mut OpBuilder<'_>, x| {
            let x = op.reshape_to(x, &[0, 0, -1])?;
            op.transpose(&x, &[2, 0, 1])
        };
        let memory = row_layout(&mut op, &memory)?;
        let memory = op.cast(&memory, DataType::BFloat16)?;
        let positions = row_layout(&mut op, &positions)?;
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
