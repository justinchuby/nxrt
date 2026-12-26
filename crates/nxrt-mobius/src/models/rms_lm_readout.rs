//! Final RMS normalization and vocabulary projection over decoder hidden rows.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, Parameter},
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
    let projection = Linear::new(weight, None, dtype)?;
    let hidden = projection.input_width();
    if scale.binding().logical_shape != [hidden] {
        return Err(MobiusError::InvalidArgument(format!(
            "language readout RMS scale must have shape [{hidden}] matching the vocabulary projection input"
        )));
    }
    let norm = RmsNorm::new(scale, epsilon, DataType::Float32)?.with_scale_offset(scale_offset)?;
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("batch")?;
    let sequence = graph.symbol("sequence")?;
    let x = graph.input("hidden_states", dtype, vec![batch, sequence, hidden.into()])?;
    let op = &mut graph.ops();
    let x = op.cast(&x, DataType::Float32)?;
    let x = norm.forward(op, x)?;
    let x = op.cast(&x, dtype)?;
    let logits = projection.forward(op, x)?;
    graph.output("logits", &logits)?;
    graph.finish()
}
