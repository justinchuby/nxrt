//! Packed-frame vision transformer with learned class tokens.

use super::{
    F32,
    affine_frame_block::AffineFrameBlock,
    dim,
    frame_prelude::PackedFramePrelude,
    gather, invalid,
    patch_merger::AxialPatchMerger,
    patch_projection::VideoPatchProjection,
    segmented::{axial_factors, same_segment},
    unsqueeze,
};
use crate::{
    Result,
    builder::{GraphBuilder, Limits},
};
use nxrt_ir::{DataType, Graph};

pub struct ClassFrameTower {
    pub stem: VideoPatchProjection,
    pub prelude: PackedFramePrelude,
    pub blocks: Vec<AffineFrameBlock>,
    pub merger: AxialPatchMerger,
    pub theta: f64,
}

impl ClassFrameTower {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.stem.hidden_width();
        let dtype = self.stem.dtype();
        let half_head = self.prelude.half_head;
        if width != self.prelude.width
            || width != self.merger.hidden
            || dtype != self.prelude.dtype
            || dtype != self.merger.dtype
            || half_head == 0
            || !half_head.is_multiple_of(2)
            || self.blocks.is_empty()
            || !self.theta.is_finite()
            || self.theta <= 0.
        {
            return Err(invalid(
                "class frame tower requires compatible stem, class prelude, blocks and merger, and positive rotary theta",
            ));
        }
        for block in &self.blocks {
            if block.half_head()? != half_head
                || block.qkv.input_width() != width
                || block.dtype != dtype
            {
                return Err(invalid(
                    "class frame tower block disagrees with stem width, rotary geometry or checkpoint precision",
                ));
            }
        }
        let head = half_head
            .checked_mul(2)
            .ok_or_else(|| invalid("class frame tower head width overflows"))?;
        let mut graph = GraphBuilder::new(limits);
        let patches = graph.symbol("patches")?;
        let rows = graph.symbol("class_and_patch_rows")?;
        let pixels = graph.input(
            "pixel_values",
            F32,
            vec![patches, self.stem.patch_width().into()],
        )?;
        let pos = graph.input("position_yx", DataType::Int64, vec![patches, 2.into()])?;
        let pack = graph.input("frame_pack", DataType::Int64, vec![rows])?;
        let frames = graph.input("frame_ids", DataType::Int64, vec![rows])?;
        let restore = graph.input("patch_rows", DataType::Int64, vec![patches])?;
        let op = &mut graph.ops();
        let hidden = self.stem.forward(op, pixels)?;
        let (cos, sin) = axial_factors(op, &pos, head, self.theta)?;
        let (hidden, cos, sin) = self.prelude.forward(op, hidden, cos, sin, &pack)?;
        let cos = unsqueeze(op, &cos, &[0])?;
        let sin = unsqueeze(op, &sin, &[0])?;
        let keep = same_segment(op, &frames)?;
        let mut hidden = op.cast(&hidden, F32)?;
        for (i, block) in self.blocks.iter().enumerate() {
            hidden = op.with_scope(format!("blocks/{i}"), |op| {
                block.forward(op, hidden, &cos, &sin, &keep)
            })?;
        }
        let hidden = gather(op, &hidden, (&restore).into(), 0)?;
        let hidden = op.cast(&hidden, dtype)?;
        let grouped = op.reshape_to(&hidden, &[-1, dim(self.merger.group)?, dim(width)?])?;
        let pooled = self.merger.forward(op, grouped)?;
        graph.output("last_hidden_state", &hidden)?;
        graph.output("pooler_output", &pooled)?;
        graph.finish()
    }
}
