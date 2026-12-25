//! Patch-major spatial merge followed by an affine LayerNorm and MLP.
use super::{PatchGrid, spatial_merge_2d};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    nn::{LayerNorm, Mlp},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct RasterMlpProjector {
    pub grid: NonZeroUsize,
    pub channels: NonZeroUsize,
    pub merge: NonZeroUsize,
    pub dtype: DataType,
    pub norm: LayerNorm,
    pub mlp: Mlp,
}

impl RasterMlpProjector {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let grid = self.grid.get();
        let rows = grid.checked_pow(2).ok_or_else(|| {
            MobiusError::InvalidArgument("raster MLP patch grid area overflows".into())
        })?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let x = graph.input(
            "image_features",
            self.dtype,
            vec![batch, rows.into(), self.channels.get().into()],
        )?;
        let x = self.forward(&mut graph.ops(), x)?;
        graph.output("projected_features", &x)?;
        graph.finish()
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let grid = self.grid.get();
        let channels = self.channels.get();
        let merge = self.merge.get();
        let fits = |n: usize| i64::try_from(n).is_ok();
        if !grid.is_multiple_of(merge)
            || !grid.checked_pow(2).is_some_and(fits)
            || !merge
                .checked_pow(2)
                .and_then(|n| n.checked_mul(channels))
                .is_some_and(fits)
        {
            return Err(MobiusError::InvalidArgument(
                "raster MLP needs an Int64-sized patch grid divisible by the merge factor and an Int64-sized merged width".into(),
            ));
        }
        let x = spatial_merge_2d(op, x, PatchGrid::square(grid), merge, channels)?;
        let x = self.norm.forward(op, x)?;
        self.mlp.forward(op, x)
    }
}
