//! Positioned raster stem followed by pre-normalized attention and feature taps.

use super::{
    clip::NormWeights,
    offset_patch_stem::OffsetPatchStem,
    patch_token_encoder::{Block, Weights, dim, invalid},
};
use crate::{
    Result,
    builder::{GraphBuilder, Limits, OpBuilder, Value},
    component::TensorBinding,
};
use nxrt_ir::Graph;
use std::collections::BTreeMap;

pub struct TappedPatchEncoder {
    pub stem: OffsetPatchStem,
    pub heads: usize,
    pub width: usize,
    pub epsilon: f32,
    pub norm: NormWeights,
    /// Only the blocks up through the final selected stage.
    pub blocks: Vec<Block>,
    /// Ordered stages: zero is the stem; one is the first block.
    pub taps: Vec<usize>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl TappedPatchEncoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let pixels = self.stem.input(&mut graph)?;
        let maps = self.forward(&mut graph.ops(), &pixels)?;
        for (stage, map) in self.taps.iter().zip(maps) {
            graph.output(&format!("feature_map_{stage}"), &map)?;
        }
        graph.finish()
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, pixels: &Value) -> Result<Vec<Value>> {
        let heads = dim(self.heads)?;
        let width = dim(self.width)?;
        if width % heads != 0
            || self.stem.bias.binding().logical_shape != [self.width]
            || self.taps.last() != Some(&self.blocks.len())
            || self.taps.windows(2).any(|p| p[0] >= p[1])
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
        if remaining.next_if_eq(&0).is_some() {
            maps.push(weights.norm(op, &self.norm, x.clone())?);
        }
        for (i, block) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("blocks/{i}"), |op| {
                weights.block(op, block, x, heads, width, None)
            })?;
            if remaining.next_if_eq(&(i + 1)).is_some() {
                maps.push(weights.norm(op, &self.norm, x.clone())?);
            }
        }
        Ok(maps)
    }
}
