//! Resize a learned square position table and add it in packed patch order.

use super::embedding::{project_probabilities, vocabulary_geometry};
use super::grid_rotary_vision::{
    frame_encoder::AffineFrameEncoder, patch_projection::VideoPatchProjection,
};
use super::soft_patch_tokens::SoftPatchTokens;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct PackedBicubicPositions {
    pub table: Parameter,
    pub side: usize,
}

impl PackedBicubicPositions {
    /// Add positions from explicit bicubic taps. Unlike resizing the whole
    /// table, this path rounds coefficients and products in the source dtype.
    pub fn build_from_taps(&self, limits: Limits) -> Result<Graph> {
        let (width, dtype) = self.geometry()?;
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("packed_patches")?;
        let patches = graph.input("patch_hidden_states", dtype, vec![rows, width.into()])?;
        let indices = graph.input("interp_indices", DataType::Int64, vec![rows, 16.into()])?;
        let weights = graph.input("interp_weights", DataType::Float32, vec![rows, 16.into()])?;
        let positioned = self.forward_taps(&mut graph.ops(), &patches, &indices, &weights)?;
        graph.output("patch_embeddings", &positioned)?;
        graph.finish()
    }

    /// Compose patch projection, position taps, and frame attention.
    /// An optional tokenizer consumes the final block's pre-norm rows.
    pub fn build_frame_tower(
        &self,
        stem: &VideoPatchProjection,
        encoder: &AffineFrameEncoder,
        tokenizer: Option<&SoftPatchTokens>,
        visual_table: Option<&Parameter>,
        limits: Limits,
    ) -> Result<Graph> {
        let (width, dtype) = self.geometry()?;
        let (encoder_width, encoder_dtype, _) = encoder.geometry()?;
        if stem.hidden_width() != width
            || stem.dtype() != dtype
            || encoder_width != width
            || encoder_dtype != dtype
        {
            return Err(invalid(
                "patch stem, position table and frame encoder must share hidden width and dtype",
            ));
        }
        if tokenizer.is_some_and(|head| head.hidden.get() != width || head.dtype != dtype) {
            return Err(invalid(
                "frame encoder and tokenizer must share hidden width and dtype",
            ));
        }
        if let Some(table) = visual_table {
            let (vocab, _, table_dtype) = vocabulary_geometry(table)?;
            if table_dtype != dtype
                || !tokenizer.is_some_and(|head| {
                    head.projection
                        .output_width()
                        .checked_add(head.reserved.get())
                        == Some(vocab)
                })
            {
                return Err(invalid(
                    "visual projection requires a tokenizer and a matching vocabulary table and dtype",
                ));
            }
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("packed_bicubic_frame_tower");
        let rows = graph.symbol("packed_patches")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![rows, stem.patch_width().into()],
        )?;
        let indices = graph.input("interp_indices", DataType::Int64, vec![rows, 16.into()])?;
        let weights = graph.input("interp_weights", DataType::Float32, vec![rows, 16.into()])?;
        let positions = graph.input("position_yx", DataType::Int64, vec![rows, 2.into()])?;
        let frames = graph.input("frame_ids", DataType::Int64, vec![rows])?;
        let windows = encoder
            .has_windows()
            .then(|| graph.input("window_ids", DataType::Int64, vec![rows]))
            .transpose()?;
        let mut op = graph.ops();
        let patches = stem.forward(&mut op, pixels)?;
        let patches = self.forward_taps(&mut op, &patches, &indices, &weights)?;
        let (normalized, pre_norm) =
            encoder.forward(&mut op, &patches, &positions, &frames, windows.as_ref())?;
        let tokens = tokenizer
            .map(|head| {
                let pre_norm = op.cast(&pre_norm, dtype)?;
                head.forward(&mut op, &pre_norm)
            })
            .transpose()?;
        let embeddings = visual_table
            .zip(tokens.as_ref())
            .map(|(table, tokens)| project_probabilities(&mut op, table, tokens, dtype))
            .transpose()?;
        graph.output("last_hidden_state", &normalized)?;
        if let Some(tokens) = tokens {
            graph.output("visual_tokens", &tokens)?;
        }
        if let Some(embeddings) = embeddings {
            graph.output("visual_embeddings", &embeddings)?;
        }
        graph.finish()
    }

    fn forward_taps(
        &self,
        op: &mut OpBuilder<'_>,
        patches: &Value,
        indices: &Value,
        weights: &Value,
    ) -> Result<Value> {
        let dtype = self.table.binding().storage_dtype;
        let table = read_parameter(op, &self.table, dtype)?;
        let taps = op.onnx("Gather", &[(&table).into(), indices.into()], &[])?;
        let weights = op.cast(weights, dtype)?;
        let weights = op.onnx("Unsqueeze", &[(&weights).into(), Input::Ints(&[-1])], &[])?;
        let weighted = op.mul(&taps, &weights)?;
        let weighted = op.cast(&weighted, DataType::Float32)?;
        let positions = op.onnx(
            "ReduceSum",
            &[(&weighted).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let positions = op.cast(&positions, dtype)?;
        op.add(patches, &positions)
    }

    /// `grid_hw` resizes one spatial grid; `position_order` indexes it in
    /// processor order and may repeat the same grid for multiple frames.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (width, dtype) = self.geometry()?;
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("packed_patches")?;
        let patches = graph.input("patch_hidden_states", dtype, vec![rows, width.into()])?;
        let grid = graph.input("grid_hw", DataType::Int64, vec![2.into()])?;
        let order = graph.input("position_order", DataType::Int64, vec![rows])?;
        let positioned = self.forward(&mut graph.ops(), &patches, &grid, &order)?;
        graph.output("patch_embeddings", &positioned)?;
        graph.finish()
    }

    pub(super) fn geometry(&self) -> Result<(usize, DataType)> {
        let binding = self.table.binding();
        let [rows, width] = *binding.logical_shape.as_slice() else {
            return Err(invalid(
                "position table must have shape [source_grid_area, hidden]",
            ));
        };
        let dtype = binding.storage_dtype;
        if width == 0
            || self.side == 0
            || self.side.checked_mul(self.side) != Some(rows)
            || !matches!(dtype, DataType::Float32 | DataType::BFloat16)
        {
            return Err(invalid(
                "position table needs a square source grid and Float32 or BFloat16 storage",
            ));
        }
        Ok((width, dtype))
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        patches: &Value,
        grid: &Value,
        order: &Value,
    ) -> Result<Value> {
        let (width, dtype) = self.geometry()?;
        let width = i64::try_from(width).map_err(|_| invalid("position width must fit Int64"))?;
        let side =
            i64::try_from(self.side).map_err(|_| invalid("position grid side must fit Int64"))?;
        let table = read_parameter(op, &self.table, dtype)?;
        let table = op.reshape_to(&table, &[1, side, side, width])?;
        let table = op.transpose(&table, &[0, 3, 1, 2])?;
        let sizes = op.onnx(
            "Concat",
            &[Input::Ints(&[1, width]), grid.into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let resized = op.onnx(
            "Resize",
            &[
                (&table).into(),
                Input::Missing,
                Input::Missing,
                (&sizes).into(),
            ],
            &[
                ("mode", Attribute::String("cubic".into())),
                (
                    "coordinate_transformation_mode",
                    Attribute::String("half_pixel".into()),
                ),
                ("cubic_coeff_a", Attribute::Float(-0.75)),
            ],
        )?;
        let resized = op.transpose(&resized, &[0, 2, 3, 1])?;
        let resized = op.reshape_to(&resized, &[-1, width])?;
        let position = op.onnx("Gather", &[(&resized).into(), order.into()], &[])?;
        op.add(patches, &position)
    }
}

fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(message.into())
}
