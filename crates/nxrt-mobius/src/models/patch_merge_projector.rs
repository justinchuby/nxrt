//! Project packed patch rows before and after a contiguous spatial merge.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    nn::{Activation, Linear},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct PatchMergeProjector {
    pub patch: [Linear; 2],
    pub merged: [Linear; 2],
    pub group: NonZeroUsize,
    pub dtype: DataType,
}

impl PatchMergeProjector {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.patch[1].output_width();
        let merged_width = width
            .checked_mul(self.group.get())
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| MobiusError::InvalidArgument(
                "patch projector merged width exceeds ONNX Int64; reduce the merge group or restore the source width".into()
            ))?;
        if !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || self.patch[0].output_width() != self.patch[1].input_width()
            || self.merged[0].input_width() != merged_width as usize
            || self.merged[0].output_width() != self.merged[1].input_width()
            || self.merged[1].output_width() != width
        {
            return Err(MobiusError::InvalidArgument(format!(
                "patch projector needs matching patch and merge projections at merged width {merged_width} in Float32 or BFloat16; check the original projection geometry and precision"
            )));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("patch_merge_projector");
        let rows = graph.symbol("patches")?;
        let x = graph.input(
            "image_features",
            self.dtype,
            vec![rows, self.patch[0].input_width().into()],
        )?;
        let mut op = graph.ops();
        let x = self.project(&mut op, &self.patch, x)?;
        let x = op.reshape_to(&x, &[-1, merged_width])?;
        let x = self.project(&mut op, &self.merged, x)?;
        graph.output("projected_features", &x)?;
        graph.finish()
    }

    fn project(
        &self,
        op: &mut OpBuilder<'_>,
        [first, second]: &[Linear; 2],
        x: Value,
    ) -> Result<Value> {
        let x = op.cast(&x, DataType::Float32)?;
        let x = first.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = Activation::GeluErf.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = second.forward(op, x)?;
        op.cast(&x, self.dtype)
    }
}
