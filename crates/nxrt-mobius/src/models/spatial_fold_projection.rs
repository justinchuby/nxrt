//! Space-to-depth projection for dense vision token grids.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module},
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
        // Position zero copies the batch dimension in both Reshapes.
        // A 1x1 fold already has the desired row order.
        let x = if f == 1 {
            input
        } else {
            let side = op.shape_span(&input, 1..2)?;
            let outer = op.onnx("Div", &[(&side).into(), Input::I64(f)], &[])?;
            let split = op.onnx(
                "Concat",
                &[
                    Input::Ints(&[0]),
                    (&outer).into(),
                    Input::Ints(&[f]),
                    (&outer).into(),
                    Input::Ints(&[f, c]),
                ],
                &[("axis", Attribute::Int(0))],
            )?;
            let x = op.reshape(&input, &split)?;
            op.transpose(&x, &[0, 1, 3, 2, 4, 5])?
        };
        let x = op.reshape_to(&x, &[0, -1, packed])?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.projection.forward(&mut op, x)?;
        let x = op.cast(&x, self.dtype)?;
        graph.output("projected_features", &x)?;
        graph.finish()
    }
}
