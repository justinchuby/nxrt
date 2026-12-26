//! Packed-frame vision with intermediate and final grouped projections.

use super::{
    F32,
    affine_frame_block::AffineFrameBlock,
    dim, invalid,
    patch_merger::AxialPatchMerger,
    patch_positions::BilinearPatchPositions,
    patch_projection::VideoPatchProjection,
    segmented::{axial_factors, same_segment},
    unsqueeze,
};
use crate::{
    Result,
    builder::{GraphBuilder, Limits},
};
use nxrt_ir::{DataType, Graph};

pub struct TappedFrameTower {
    pub stem: VideoPatchProjection,
    pub positions: BilinearPatchPositions,
    pub blocks: Vec<AffineFrameBlock>,
    pub merger: AxialPatchMerger,
    pub taps: Vec<(usize, AxialPatchMerger)>,
    pub theta: f64,
}

impl TappedFrameTower {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.stem.hidden_width();
        let dtype = self.stem.dtype();
        let group = self.merger.group;
        let first = self
            .blocks
            .first()
            .ok_or_else(|| invalid("tapped frame tower needs at least one attention block"))?;
        let half_head = first.half_head()?;
        let position = self.positions.table.binding();
        if !self.theta.is_finite()
            || self.theta <= 0.
            || position.logical_shape.get(1) != Some(&width)
            || position.storage_dtype != dtype
            || self.taps.windows(2).any(|pair| pair[0].0 >= pair[1].0)
            || self
                .taps
                .last()
                .is_some_and(|tap| tap.0 >= self.blocks.len())
            || std::iter::once(&self.merger)
                .chain(self.taps.iter().map(|(_, merger)| merger))
                .any(|m| {
                    m.hidden != width
                        || m.dtype != dtype
                        || m.group != group
                        || m.output.output_width() != self.merger.output.output_width()
                })
        {
            return Err(invalid(
                "tapped frame tower needs matching positions and mergers, positive theta, and sorted in-range taps",
            ));
        }
        for block in &self.blocks {
            if block.half_head()? != half_head
                || block.qkv.input_width() != width
                || block.dtype != dtype
            {
                return Err(invalid(
                    "tapped frame tower blocks must match the stem and share rotary geometry",
                ));
            }
        }
        let grouped = [-1, dim(group)?, dim(width)?];
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("packed_patches")?;
        let pixels = graph.input(
            "pixel_values",
            F32,
            vec![rows, self.stem.patch_width().into()],
        )?;
        let indices = graph.input("interp_indices", DataType::Int64, vec![rows, 4.into()])?;
        let weights = graph.input("interp_weights", F32, vec![rows, 4.into()])?;
        let pos = graph.input("position_yx", DataType::Int64, vec![rows, 2.into()])?;
        let frames = graph.input("frame_ids", DataType::Int64, vec![rows])?;
        let op = &mut graph.ops();
        let patch = self.stem.forward(op, pixels)?;
        let hidden = self.positions.forward(op, &patch, &indices, &weights)?;
        let mut hidden = op.cast(&hidden, F32)?;
        let (cos, sin) = axial_factors(op, &pos, 2 * half_head, self.theta)?;
        let cos = unsqueeze(op, &cos, &[0])?;
        let sin = unsqueeze(op, &sin, &[0])?;
        let keep = same_segment(op, &frames)?;
        let mut taps = self.taps.iter().peekable();
        let mut features = Vec::with_capacity(self.taps.len());
        for (i, block) in self.blocks.iter().enumerate() {
            hidden = op.with_scope(format!("blocks/{i}"), |op| {
                block.forward(op, hidden, &cos, &sin, &keep)
            })?;
            if let Some((_, merger)) = taps.next_if(|tap| tap.0 == i) {
                let x = op.reshape_to(&hidden, &grouped)?;
                features.push(merger.forward(op, x)?);
            }
        }
        let hidden = op.cast(&hidden, dtype)?;
        let x = op.reshape_to(&hidden, &grouped)?;
        let pooled = self.merger.forward(op, x)?;
        graph.output("last_hidden_state", &hidden)?;
        graph.output("pooler_output", &pooled)?;
        for (i, feature) in features.iter().enumerate() {
            graph.output(&format!("deepstack_features.{i}"), feature)?;
        }
        graph.finish()
    }
}
