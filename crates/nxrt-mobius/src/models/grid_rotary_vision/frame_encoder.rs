//! Packed axial frame blocks followed by affine normalization.

use super::{
    F32,
    affine_frame_block::AffineFrameBlock,
    invalid,
    segmented::{axial_factors, same_segment},
    unsqueeze,
};
use crate::{
    Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    nn::LayerNorm,
};
use nxrt_ir::{DataType, Graph};

pub struct AffineFrameEncoder {
    pub blocks: Vec<AffineFrameBlock>,
    pub post_norm: LayerNorm,
    pub theta: f64,
    /// Match sources that store generated rotary factors in activation dtype.
    pub round_rotary_factors: bool,
    /// One flag per block, or empty when every block uses full frame attention.
    pub windowed: Vec<bool>,
}

impl AffineFrameEncoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (width, dtype, _) = self.geometry()?;
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("packed_patches")?;
        let hidden = graph.input("hidden_states", dtype, vec![rows, width.into()])?;
        let positions = graph.input("position_yx", DataType::Int64, vec![rows, 2.into()])?;
        let frames = graph.input("frame_ids", DataType::Int64, vec![rows])?;
        let windows = self
            .has_windows()
            .then(|| graph.input("window_ids", DataType::Int64, vec![rows]))
            .transpose()?;
        let (normalized, hidden) = self.forward(
            &mut graph.ops(),
            &hidden,
            &positions,
            &frames,
            windows.as_ref(),
        )?;
        let hidden = graph.ops().cast(&hidden, dtype)?;
        graph.output("last_hidden_state", &normalized)?;
        graph.output("pre_norm_hidden_states", &hidden)?;
        graph.finish()
    }

    pub(in crate::models) fn has_windows(&self) -> bool {
        self.windowed.contains(&true)
    }

    pub(in crate::models) fn geometry(&self) -> Result<(usize, DataType, usize)> {
        let first = self
            .blocks
            .first()
            .ok_or_else(|| invalid("packed frame encoder needs at least one attention block"))?;
        let width = first.qkv.input_width();
        let dtype = first.dtype;
        let half_head = first.half_head()?;
        for block in &self.blocks {
            if block.half_head()? != half_head
                || block.qkv.input_width() != width
                || block.dtype != dtype
            {
                return Err(invalid(
                    "packed frame blocks must agree on width, heads and dtype",
                ));
            }
        }
        if !self.theta.is_finite() || self.theta <= 0. {
            return Err(invalid(
                "packed frame encoder requires finite positive rotary theta",
            ));
        }
        Ok((width, dtype, 2 * half_head))
    }

    /// Return the normalized output and the wide pre-norm residual. Callers
    /// exposing the residual must round it to checkpoint precision.
    pub(in crate::models) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: &Value,
        positions: &Value,
        frames: &Value,
        windows: Option<&Value>,
    ) -> Result<(Value, Value)> {
        let (_, dtype, head) = self.geometry()?;
        let (mut cos, mut sin) = axial_factors(op, positions, head, self.theta)?;
        if self.round_rotary_factors {
            cos = super::round_source(op, cos, dtype)?;
            sin = super::round_source(op, sin, dtype)?;
        }
        let cos = unsqueeze(op, &cos, &[0])?;
        let sin = unsqueeze(op, &sin, &[0])?;
        let keep = same_segment(op, frames)?;
        if (!self.windowed.is_empty() && self.windowed.len() != self.blocks.len())
            || windows.is_some() != self.has_windows()
        {
            return Err(invalid(
                "frame encoder window schedule and window_ids must match the declared blocks",
            ));
        }
        let window_keep = windows
            .map(|ids| -> Result<_> {
                let same = same_segment(op, ids)?;
                op.onnx("And", &[(&keep).into(), (&same).into()], &[])
            })
            .transpose()?;
        let mut hidden = op.cast(hidden, F32)?;
        for (i, block) in self.blocks.iter().enumerate() {
            let keep = if self.windowed.get(i) == Some(&true) {
                window_keep
                    .as_ref()
                    .ok_or_else(|| invalid("windowed frame block requires window_ids"))?
            } else {
                &keep
            };
            hidden = op.with_scope(format!("blocks/{i}"), |op| {
                block.forward(op, hidden, &cos, &sin, keep)
            })?;
        }
        let normalized = self.post_norm.forward(op, hidden.clone())?;
        let normalized = op.cast(&normalized, dtype)?;
        Ok((normalized, hidden))
    }
}
