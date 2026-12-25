//! Project disjoint channel/time/height/width patches as dense rows.

use super::{F32, dim, invalid, round_source};
use crate::{
    Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    nn::Linear,
};
use nxrt_ir::{DataType, Graph};

pub struct VideoPatchProjection {
    projection: Linear,
    dtype: DataType,
}

impl VideoPatchProjection {
    /// Interpret a biasless Conv3d kernel as one projection per complete patch.
    pub fn new(weight: Parameter) -> Result<Self> {
        let mut binding = weight.binding().clone();
        let [output, channels, time, height, width] = *binding.storage_shape.as_slice() else {
            return Err(invalid(
                "video patch projection requires original [out, channels, time, height, width] weights",
            ));
        };
        dim(output)?;
        let patch_width = [channels, time, height, width]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| dim(n).is_ok())
            .ok_or_else(|| invalid("video patch width must be positive and fit Int64"))?;
        let dtype = binding.storage_dtype;
        if !matches!(dtype, F32 | DataType::BFloat16)
            || binding.logical_shape != binding.storage_shape
            || binding.packed_format.is_some()
        {
            return Err(invalid(
                "video patch projection requires unmodified Float32 or BFloat16 Conv3d weights",
            ));
        }
        binding.logical_shape = vec![output, patch_width];
        let projection = Linear::new(Parameter::new(binding), None, F32)?;
        Ok(Self { projection, dtype })
    }

    pub fn patch_width(&self) -> usize {
        self.projection.input_width()
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub(super) fn hidden_width(&self) -> usize {
        self.projection.output_width()
    }

    pub fn forward(&self, op: &mut OpBuilder<'_>, pixels: Value) -> Result<Value> {
        let x = round_source(op, pixels, self.dtype)?;
        let x = self.projection.forward(op, x)?;
        op.cast(&x, self.dtype)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("packed_patches")?;
        let pixels = graph.input("pixel_values", F32, vec![rows, self.patch_width().into()])?;
        let x = self.forward(&mut graph.ops(), pixels)?;
        graph.output("patch_embeddings", &x)?;
        graph.finish()
    }
}
