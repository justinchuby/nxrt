//! Project non-overlapping raster windows in channel-major order.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, Linear, read_parameter, unit_rms_norm},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct IndexedPatchProjector {
    pub scale: Parameter,
    pub epsilon: f32,
    pub group: NonZeroUsize,
    pub merge: Linear,
    pub project: [Linear; 2],
    pub activation: Activation,
    pub dtype: DataType,
}

impl IndexedPatchProjector {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.merge.output_width();
        let group = self.group.get();
        let merged = width.checked_mul(group).and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| MobiusError::InvalidArgument("indexed patch projector merge width exceeds Int64; restore a supported patch geometry".into()))?;
        if !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
            || self.scale.binding().logical_shape != [width]
            || self.merge.input_width() != merged as usize
            || self.project[0].input_width() != width
            || self.project[1].input_width() != self.project[0].output_width()
        {
            return Err(MobiusError::InvalidArgument("indexed patch projector requires matching RMS scale, merge and projection geometry in Float32 or BFloat16; check the original source roles".into()));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("indexed_patch_projector");
        let rows = graph.symbol("patches")?;
        let windows = graph.symbol("windows")?;
        let x = graph.input("image_features", self.dtype, vec![rows, width.into()])?;
        let indices = graph.input(
            "patch_indices",
            DataType::Int64,
            vec![windows, group.into()],
        )?;
        let mut op = graph.ops();
        let x = op.cast(&x, DataType::Float32)?;
        let x = unit_rms_norm(&mut op, &x, self.epsilon)?;
        let x = self.round(&mut op, x)?;
        let scale = read_parameter(&mut op, &self.scale, DataType::Float32)?;
        let x = op.mul(&x, &scale)?;
        let x = self.round(&mut op, x)?;
        let x = op.onnx("Gather", &[(&x).into(), (&indices).into()], &[])?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = op.reshape_to(&x, &[-1, merged])?;
        let x = self.merge.forward(&mut op, x)?;
        let x = self.round(&mut op, x)?;
        let x = self.project[0].forward(&mut op, x)?;
        let x = self.round(&mut op, x)?;
        let x = self.activation.forward(&mut op, x)?;
        let x = self.round(&mut op, x)?;
        let x = self.project[1].forward(&mut op, x)?;
        let x = op.cast(&x, self.dtype)?;
        graph.output("projected_features", &x)?;
        graph.finish()
    }

    fn round(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let x = op.cast(&x, self.dtype)?;
        op.cast(&x, DataType::Float32)
    }
}
