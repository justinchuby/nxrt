//! Final RMS normalization and vocabulary projection over decoder hidden rows.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Linear, RmsNorm},
};
use nxrt_ir::{DataType, Graph};

/// Build a readout whose RMS scale offset is applied in Float32 before the
/// normalized rows are rounded to the vocabulary projection's input dtype.
pub fn build_rms_lm_readout(
    scale: Parameter,
    scale_offset: f32,
    epsilon: f32,
    weight: Parameter,
    dtype: DataType,
    limits: Limits,
) -> Result<Graph> {
    let readout = RmsLmReadout::new(scale, scale_offset, epsilon, weight, dtype)?;
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("batch")?;
    let sequence = graph.symbol("sequence")?;
    let x = graph.input(
        "hidden_states",
        dtype,
        vec![batch, sequence, readout.hidden().into()],
    )?;
    let logits = readout.forward(&mut graph.ops(), x)?;
    graph.output("logits", &logits)?;
    graph.finish()
}

pub struct RmsLmReadout {
    norm: RmsNorm,
    projection: Linear,
    dtype: DataType,
}

impl RmsLmReadout {
    pub fn new(
        scale: Parameter,
        scale_offset: f32,
        epsilon: f32,
        weight: Parameter,
        dtype: DataType,
    ) -> Result<Self> {
        let projection = Linear::new(weight, None, dtype)?;
        let hidden = projection.input_width();
        if scale.binding().logical_shape != [hidden] {
            return Err(MobiusError::InvalidArgument(format!(
                "language readout RMS scale must have shape [{hidden}] matching the vocabulary projection input"
            )));
        }
        let norm =
            RmsNorm::new(scale, epsilon, DataType::Float32)?.with_scale_offset(scale_offset)?;
        Ok(Self {
            norm,
            projection,
            dtype,
        })
    }
    pub(super) fn hidden(&self) -> usize {
        self.projection.input_width()
    }
    pub(super) fn dtype(&self) -> DataType {
        self.dtype
    }
    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.norm.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        self.projection.forward(op, x)
    }
}
