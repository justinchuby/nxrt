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
        Self::from_kernel(weight, None, 5)
    }

    /// Interpret a biased Conv3d kernel as one affine projection per complete patch.
    pub fn temporal(weight: Parameter, bias: Parameter) -> Result<Self> {
        Self::from_kernel(weight, Some(bias), 5)
    }

    /// Interpret a Conv2d kernel as one affine projection per complete patch.
    pub fn spatial(weight: Parameter, bias: Option<Parameter>) -> Result<Self> {
        Self::from_kernel(weight, bias, 4)
    }

    fn from_kernel(weight: Parameter, bias: Option<Parameter>, rank: usize) -> Result<Self> {
        let mut binding = weight.binding().clone();
        let [output, patch @ ..] = binding.storage_shape.as_slice() else {
            return Err(invalid(
                "patch projection requires a nonempty original convolution weight",
            ));
        };
        if binding.storage_shape.len() != rank {
            return Err(invalid(format!(
                "patch projection needs rank {rank} original convolution weights, got {:?}",
                binding.storage_shape
            )));
        }
        let output = *output;
        dim(output)?;
        let patch_width = patch
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| dim(n).is_ok())
            .ok_or_else(|| invalid("patch width must be positive and fit Int64"))?;
        let dtype = binding.storage_dtype;
        if !matches!(dtype, F32 | DataType::BFloat16)
            || binding.logical_shape != binding.storage_shape
            || binding.packed_format.is_some()
        {
            return Err(invalid(
                "patch projection requires unmodified Float32 or BFloat16 convolution weights",
            ));
        }
        binding.logical_shape = vec![output, patch_width];
        if let Some(bias) = &bias
            && (bias.binding().storage_dtype != dtype || bias.binding().storage_shape != [output])
        {
            return Err(invalid(format!(
                "patch projection bias {:?} must have the kernel precision {dtype:?} and original shape [{output}]",
                bias.binding().name
            )));
        }
        let projection = Linear::new(Parameter::new(binding), bias, F32)?;
        Ok(Self { projection, dtype })
    }

    pub fn patch_width(&self) -> usize {
        self.projection.input_width()
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub(in crate::models) fn hidden_width(&self) -> usize {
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
