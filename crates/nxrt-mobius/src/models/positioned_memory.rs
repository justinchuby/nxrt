//! Prepare cross-attention memory with learned absolute positions and an optional width bridge.

use super::absolute_seq2seq::dimension;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Linear, read_parameter_rows},
};
use nxrt_ir::{DataType, Graph};

pub struct PositionedMemory {
    pub positions: Parameter,
    pub projection: Option<Linear>,
}

impl PositionedMemory {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let [_, width] = self.positions.binding().logical_shape.as_slice() else {
            return Err(MobiusError::InvalidArgument(
                "cross-attention positions must have [position, encoder_width] shape".into(),
            ));
        };
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let rows = graph.symbol("audio_frames")?;
        let memory = graph.input(
            "encoder_hidden_states",
            DataType::Float32,
            vec![batch, rows, (*width).into()],
        )?;
        let output = self.forward(&mut graph.ops(), memory)?;
        graph.output("cross_attention_memory", &output)?;
        graph.finish()
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, memory: Value) -> Result<Value> {
        let rows = dimension(op, &memory, 1)?;
        let positions = op.onnx(
            "Range",
            &[Input::I64(0), (&rows).into(), Input::I64(1)],
            &[],
        )?;
        let positional = read_parameter_rows(op, &self.positions, &positions, DataType::Float32)?;
        let memory = op.add(&memory, &positional)?;
        if let Some(projection) = &self.projection {
            projection.forward(op, memory)
        } else {
            Ok(memory)
        }
    }
}
