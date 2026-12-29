//! Compose patch projection, bicubic positions, axial encoding and soft tokenization.

use super::{
    grid_rotary_vision::{
        frame_encoder::AffineFrameEncoder, patch_projection::VideoPatchProjection,
    },
    packed_bicubic_positions::PackedBicubicPositions,
    soft_patch_tokens::SoftPatchTokens,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits},
};
use nxrt_ir::{DataType, Graph};

pub struct SoftPatchVision {
    pub stem: VideoPatchProjection,
    pub positions: PackedBicubicPositions,
    pub encoder: AffineFrameEncoder,
    pub tokenizer: SoftPatchTokens,
}

impl SoftPatchVision {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (width, dtype, _) = self.encoder.geometry()?;
        if (width, dtype) != self.positions.geometry()?
            || (width, dtype) != (self.stem.hidden_width(), self.stem.dtype())
            || (width, dtype) != (self.tokenizer.hidden.get(), self.tokenizer.dtype)
        {
            return Err(MobiusError::InvalidArgument(
                "soft patch vision stem, positions, encoder and tokenizer must agree on hidden width and checkpoint precision".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("packed_patches")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![rows, self.stem.patch_width().into()],
        )?;
        let grid = graph.input("grid_hw", DataType::Int64, vec![2.into()])?;
        let order = graph.input("position_order", DataType::Int64, vec![rows])?;
        let position = graph.input("position_yx", DataType::Int64, vec![rows, 2.into()])?;
        let frames = graph.input("frame_ids", DataType::Int64, vec![rows])?;
        let op = &mut graph.ops();
        let patches = self.stem.forward(op, pixels)?;
        let patches = self.positions.forward(op, &patches, &grid, &order)?;
        let (normalized, pre_norm) = self
            .encoder
            .forward(op, &patches, &position, &frames, None)?;
        let pre_norm = op.cast(&pre_norm, dtype)?;
        let tokens = self.tokenizer.forward(op, &pre_norm)?;
        graph.output("visual_tokens", &tokens)?;
        graph.output("last_hidden_state", &normalized)?;
        graph.finish()
    }
}
