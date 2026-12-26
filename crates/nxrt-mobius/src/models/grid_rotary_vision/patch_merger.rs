//! Normalize patch rows or groups before a grouped GELU projection.
use super::{AxialRmsNorm, F32, dim, invalid, linear_source, round_source};
use crate::{
    Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, Linear},
};
use nxrt_ir::{DataType, Graph};

pub struct AxialPatchMerger {
    pub hidden: usize,
    pub group: usize,
    pub dtype: DataType,
    pub norm: PatchNorm,
    pub input: Linear,
    pub output: Linear,
}

pub enum PatchNorm {
    Rms(AxialRmsNorm),
    Layer {
        scale: Parameter,
        bias: Parameter,
        epsilon: f32,
        placement: LayerNormPlacement,
    },
}

#[derive(Clone, Copy)]
pub enum LayerNormPlacement {
    PerPatch,
    PerGroup,
}

impl AxialPatchMerger {
    /// Each input group contains adjacent patches in the source merge order.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let groups = graph.symbol("merged_patches")?;
        let x = graph.input(
            "patch_hidden_states",
            self.dtype,
            vec![groups, self.group.into(), self.hidden.into()],
        )?;
        let x = self.forward(&mut graph.ops(), x)?;
        graph.output("pooler_output", &x)?;
        graph.finish()
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let wide = self
            .hidden
            .checked_mul(self.group)
            .and_then(|n| dim(n).ok());
        let Some(wide) = wide else {
            return Err(invalid(
                "patch merger grouped width must be positive and fit Int64",
            ));
        };
        let (scale, after_group) = match &self.norm {
            PatchNorm::Rms(norm) => (&norm.weight, false),
            PatchNorm::Layer {
                scale, placement, ..
            } => (scale, matches!(placement, LayerNormPlacement::PerGroup)),
        };
        let norm_width = if after_group {
            wide as usize
        } else {
            self.hidden
        };
        if !matches!(self.dtype, F32 | DataType::BFloat16)
            || scale.binding().logical_shape != [norm_width]
            || self.input.input_width() != wide as usize
            || self.output.input_width() != self.input.output_width()
        {
            return Err(invalid(
                "patch merger requires compatible norm and linear widths and Float32 or BFloat16 precision",
            ));
        }
        let x = op.cast(&x, F32)?;
        let x = if after_group {
            op.reshape_to(&x, &[0, wide])?
        } else {
            x
        };
        let x = match &self.norm {
            PatchNorm::Rms(norm) => norm.forward_source(op, x, self.dtype)?,
            PatchNorm::Layer {
                scale,
                bias,
                epsilon,
                ..
            } => {
                let x = LayerNorm::new(scale.clone(), Some(bias.clone()), *epsilon, F32)?
                    .forward(op, x)?;
                round_source(op, x, self.dtype)?
            }
        };
        let x = if after_group {
            x
        } else {
            op.reshape_to(&x, &[0, wide])?
        };
        let x = linear_source(op, &self.input, x, self.dtype)?;
        let x = Activation::GeluErf.forward(op, x)?;
        let x = round_source(op, x, self.dtype)?;
        let x = self.output.forward(op, x)?;
        op.cast(&x, self.dtype)
    }
}
