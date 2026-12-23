//! Space-to-depth projection for dense vision token grids.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder},
    nn::Linear,
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct SpatialFoldProjection {
    pub channels: usize,
    pub factor: usize,
    pub projection: Linear,
    pub dtype: DataType,
}

impl SpatialFoldProjection {
    /// Convert a square NHWC grid into a sequence of projected patch groups.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let dim = |n: usize| {
            i64::try_from(n).ok().filter(|n| *n > 0).ok_or_else(|| {
                MobiusError::InvalidArgument(format!(
                    "spatial fold dimension {n} must be positive and fit Int64"
                ))
            })
        };
        let c = dim(self.channels)?;
        let f = dim(self.factor)?;
        let packed = c
            .checked_mul(f)
            .and_then(|n| n.checked_mul(f))
            .ok_or_else(|| {
                MobiusError::InvalidArgument("spatial fold packed channels overflow Int64".into())
            })?;
        if usize::try_from(packed).ok() != Some(self.projection.input_width()) {
            return Err(MobiusError::InvalidArgument(format!(
                "spatial fold produces {packed} channels but the projection expects {}; supply matching original weights",
                self.projection.input_width()
            )));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("spatial_fold_projection");
        let batch = graph.symbol("image_batch")?;
        let side = graph.symbol("patch_grid_side")?;
        let input = graph.input(
            "vision_features",
            self.dtype,
            vec![batch, side, side, self.channels.into()],
        )?;
        let mut op = graph.ops();
        let shape = op.shape(&input)?;
        let axis = |op: &mut OpBuilder<'_>, index| {
            op.onnx("Gather", &[(&shape).into(), Input::Ints(&[index])], &[])
        };
        let batch = axis(&mut op, 0)?;
        let side = axis(&mut op, 1)?;
        let outer = op.onnx("Div", &[(&side).into(), Input::I64(f)], &[])?;
        let axes = [("axis", Attribute::Int(0))];
        let split = op.onnx(
            "Concat",
            &[
                (&batch).into(),
                (&outer).into(),
                Input::Ints(&[f]),
                (&outer).into(),
                Input::Ints(&[f, c]),
            ],
            &axes,
        )?;
        let x = op.reshape(&input, &split)?;
        let x = op.transpose(&x, &[0, 1, 3, 2, 4, 5])?;
        let shape = op.onnx(
            "Concat",
            &[(&batch).into(), Input::Ints(&[-1, packed])],
            &axes,
        )?;
        let x = op.reshape(&x, &shape)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.projection.forward(&mut op, x)?;
        let x = op.cast(&x, self.dtype)?;
        graph.output("projected_features", &x)?;
        graph.finish()
    }
}
