//! Projected prediction carry and initialization for blank-skipping transducers.
use super::{
    Edge,
    sequence::{fixed_port, replacement},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
};
use nxrt_ir::{DataType, Dim};
use nxrt_metadata::ScalarValue;

pub(crate) struct PredictionState(Edge<2>);

impl GraphBuilder {
    pub(crate) fn prediction_input(&mut self, batch: Dim, width: usize) -> Result<PredictionState> {
        Ok(PredictionState(self.declare(
            replacement("prediction_output"),
            [
                fixed_port(
                    "past_prediction",
                    "present_prediction",
                    DataType::Float32,
                    vec![batch, 1.into(), width.into()],
                    Some(0),
                    Some(ScalarValue::Float(0.)),
                ),
                fixed_port(
                    "past_prediction_initialized",
                    "present_prediction_initialized",
                    DataType::Bool,
                    vec![batch, 1.into()],
                    Some(0),
                    Some(ScalarValue::Bool(false)),
                ),
            ],
        )?))
    }

    pub(crate) fn prediction_output(
        &mut self,
        past: &PredictionState,
        next: &PredictionState,
    ) -> Result<()> {
        self.bind(&past.0, &next.0)
    }
}

impl PredictionState {
    pub(crate) fn active(
        &self,
        op: &mut OpBuilder<'_>,
        token: &Value,
        blank: i64,
    ) -> Result<Value> {
        op.builder.check_write(&self.0)?;
        let blank = op.onnx("Equal", &[token.into(), blank.into()], &[])?;
        let skip = op.onnx("And", &[(&blank).into(), (&self.0.values[1]).into()], &[])?;
        op.unary("Not", &skip)
    }

    pub(crate) fn update(
        &self,
        op: &mut OpBuilder<'_>,
        active: &Value,
        candidate: &Value,
    ) -> Result<(Value, Self)> {
        op.builder.check_write(&self.0)?;
        let active_rows = op.onnx("Unsqueeze", &[active.into(), Input::Ints(&[2])], &[])?;
        let value = op.onnx(
            "Where",
            &[
                (&active_rows).into(),
                candidate.into(),
                (&self.0.values[0]).into(),
            ],
            &[],
        )?;
        let initialized = op.onnx("Or", &[active.into(), (&self.0.values[1]).into()], &[])?;
        Ok((value.clone(), Self(self.0.successor([value, initialized]))))
    }
}
