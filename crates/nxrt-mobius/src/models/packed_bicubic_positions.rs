//! Resize a learned square position table and add it in packed patch order.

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
