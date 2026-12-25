//! Apply two activated vision projections and return normalized language-width rows.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    nn::{Activation, Linear, unit_rms_norm},
};
use nxrt_ir::{DataType, Graph};

pub struct ActivatedVisionAdapter {
    pub adapter: [Linear; 2],
    pub projection: Linear,
    pub activation: Activation,
    pub epsilon: f32,
    pub dtype: DataType,
}

impl ActivatedVisionAdapter {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        if !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
            || self.adapter[0].output_width() != self.adapter[1].input_width()
            || self.adapter[1].output_width() != self.projection.input_width()
        {
            return Err(MobiusError::InvalidArgument(
                "activated vision adapter needs compatible original Float32 or BFloat16 projections and a finite positive RMS epsilon".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("activated_vision_adapter");
        let rows = graph.symbol("features")?;
        let input = graph.input(
            "image_features",
            self.dtype,
            vec![rows, self.adapter[0].input_width().into()],
        )?;
        let mut op = graph.ops();
        let mut x = op.cast(&input, DataType::Float32)?;
        for linear in &self.adapter {
            x = linear.forward(&mut op, x)?;
            x = self.round(&mut op, x)?;
            x = self.activation.forward(&mut op, x)?;
            x = self.round(&mut op, x)?;
        }
        let x = self.projection.forward(&mut op, x)?;
        let x = self.round(&mut op, x)?;
        let x = unit_rms_norm(&mut op, &x, self.epsilon)?;
        let x = op.cast(&x, self.dtype)?;
        graph.output("projected_features", &x)?;
        graph.finish()
    }

    fn round(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let x = op.cast(&x, self.dtype)?;
        op.cast(&x, DataType::Float32)
    }
}
