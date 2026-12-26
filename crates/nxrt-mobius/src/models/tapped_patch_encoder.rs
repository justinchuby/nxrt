//! Positioned raster stem followed by pre-normalized attention and feature taps.

use super::{
    clip::NormWeights,
    offset_patch_stem::OffsetPatchStem,
    patch_token_encoder::{Block, Weights, dim, invalid},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub struct TappedPatchEncoder {
    pub stem: OffsetPatchStem,
    pub heads: usize,
    pub width: usize,
    pub epsilon: f32,
    pub norm: NormWeights,
    /// Only the blocks up through the final selected stage.
    pub blocks: Vec<TappedPatchBlock>,
    /// Ordered stages: zero is the stem; one is the first block.
    pub taps: Vec<usize>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub struct TappedPatchBlock {
    pub block: Block,
    /// Optional independent expert outputs appended to the shared MLP projection.
    pub tails: Vec<LinearWeights>,
}

impl TappedPatchEncoder {
    pub fn dataset_experts(&self) -> Option<usize> {
        self.blocks
            .first()
            .map(|b| b.tails.len())
            .filter(|&n| n > 0)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let (pixels, dataset) = self.inputs(&mut graph)?;
        let maps = self.forward(&mut graph.ops(), &pixels, dataset.as_ref())?;
        for (stage, map) in self.taps.iter().zip(maps) {
            graph.output(&format!("feature_map_{stage}"), &map)?;
        }
        graph.finish()
    }

    pub(super) fn inputs(&self, graph: &mut GraphBuilder) -> Result<(Value, Option<Value>)> {
        let pixels = self.stem.input(graph)?;
        let dataset = if self.dataset_experts().is_some() {
            let batch = graph.symbol("batch")?;
            Some(graph.input("dataset_index", DataType::Int64, vec![batch])?)
        } else {
            None
        };
        Ok((pixels, dataset))
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        pixels: &Value,
        dataset: Option<&Value>,
    ) -> Result<Vec<Value>> {
        let heads = dim(self.heads)?;
        let width = dim(self.width)?;
        if width % heads != 0
            || self.stem.bias.binding().logical_shape != [self.width]
            || self.taps.last() != Some(&self.blocks.len())
            || self.taps.windows(2).any(|p| p[0] >= p[1])
            || self
                .blocks
                .iter()
                .any(|b| b.tails.len() != self.dataset_experts().unwrap_or(0))
        {
            return Err(invalid(
                "tapped encoder needs matching stem and attention widths and strictly ordered stages through the last bound block",
            ));
        }
        let weights = Weights {
            tensors: &self.tensors,
            epsilon: self.epsilon,
        };
        let mut x = self.stem.forward(op, pixels)?;
        let mut maps = Vec::with_capacity(self.taps.len());
        let mut remaining = self.taps.iter().copied().peekable();
        let mut expert_masks = Vec::new();
        if let Some(count) = self.dataset_experts() {
            let dataset = dataset
                .ok_or_else(|| invalid("routed patch blocks need one dataset index per image"))?;
            let batch = op.onnx(
                "Shape",
                &[pixels.into()],
                &[("start", Attribute::Int(0)), ("end", Attribute::Int(1))],
            )?;
            let shape = op.onnx(
                "Concat",
                &[(&batch).into(), Input::Ints(&[1, 1])],
                &[("axis", Attribute::Int(0))],
            )?;
            let dataset = op.reshape(dataset, &shape)?;
            for index in 0..count {
                let index = i64::try_from(index)
                    .map_err(|_| invalid("dataset expert index exceeds Int64"))?;
                let mask = op.onnx("Equal", &[(&dataset).into(), Input::I64(index)], &[])?;
                expert_masks.push(op.cast(&mask, DataType::Float32)?);
            }
        }
        if remaining.next_if_eq(&0).is_some() {
            maps.push(weights.norm(op, &self.norm, x.clone())?);
        }
        for (i, layer) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("blocks/{i}"), |op| {
                let block = &layer.block;
                if layer.tails.is_empty() {
                    return weights.block(op, block, x, heads, width, None);
                }
                let (residual, hidden) =
                    weights.block_features(op, block, x, heads, width, None)?;
                let shared = weights.linear(op, &block.down, hidden.clone())?;
                let mut tail: Option<Value> = None;
                for (projection, mask) in layer.tails.iter().zip(&expert_masks) {
                    let selected = weights.linear(op, projection, hidden.clone())?;
                    let selected = op.mul(&selected, mask)?;
                    tail = Some(match tail {
                        Some(previous) => op.add(&previous, &selected)?,
                        None => selected,
                    });
                }
                let tail =
                    tail.ok_or_else(|| invalid("routed patch block requires expert projections"))?;
                let update = op.onnx(
                    "Concat",
                    &[(&shared).into(), (&tail).into()],
                    &[("axis", Attribute::Int(-1))],
                )?;
                op.add(&residual, &update)
            })?;
            if remaining.next_if_eq(&(i + 1)).is_some() {
                maps.push(weights.norm(op, &self.norm, x.clone())?);
            }
        }
        Ok(maps)
    }
}
