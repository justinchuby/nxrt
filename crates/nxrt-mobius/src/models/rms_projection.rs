//! Parameter-free RMS normalization followed by a learned projection.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module},
    nn::{Linear, unit_rms_norm},
};
use nxrt_ir::{DataType, Graph};

pub struct RmsProjection {
    pub projection: Linear,
    pub epsilon: f32,
    pub dtype: DataType,
}

impl RmsProjection {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        if !matches!(
            self.dtype,
            DataType::Float32 | DataType::BFloat16 | DataType::Float16
        ) || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(MobiusError::InvalidArgument(
                "RMS projection needs original floating precision and a finite positive epsilon"
                    .into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("features")?;
        let input = graph.input(
            "media_features",
            self.dtype,
            vec![rows, self.projection.input_width().into()],
        )?;
        let op = &mut graph.ops();
        let input = op.cast(&input, DataType::Float32)?;
        let norm = unit_rms_norm(op, &input, self.epsilon)?;
        let norm = op.cast(&norm, self.dtype)?;
        let output = self.projection.forward(op, norm)?;
        graph.output("projected_features", &output)?;
        graph.finish()
    }
}
