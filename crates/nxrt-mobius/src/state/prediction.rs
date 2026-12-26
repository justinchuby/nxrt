//! Projected prediction carry and initialization for blank-skipping transducers.
use super::{BundleField, BundleSpec, StateBundle};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
};
use nxrt_ir::{DataType, Dim};

pub(crate) struct PredictionState {
    prior: StateBundle,
    value: Value,
    initialized: Value,
}

impl GraphBuilder {
    pub(crate) fn prediction_input(&mut self, batch: Dim, width: usize) -> Result<PredictionState> {
        let prior = self.bundle_input(
            "past_prediction",
            BundleSpec {
                schema: "pkg.nxrt.transducer.prediction.v1".into(),
                fields: vec![
                    BundleField {
                        name: "prediction".into(),
                        dtype: DataType::Float32,
                        shape: vec![batch, 1.into(), width.into()],
                    },
                    BundleField {
                        name: "initialized".into(),
                        dtype: DataType::Bool,
                        shape: vec![batch, 1.into()],
                    },
                ],
            },
        )?;
        let fields = prior.read(&mut self.ops())?;
        Ok(PredictionState {
            prior,
            value: fields[0].clone(),
            initialized: fields[1].clone(),
        })
    }
}

impl PredictionState {
    pub(crate) fn active(
        &self,
        op: &mut OpBuilder<'_>,
        token: &Value,
        blank: i64,
    ) -> Result<Value> {
        let blank = op.onnx("Equal", &[token.into(), blank.into()], &[])?;
        let skip = op.onnx("And", &[(&blank).into(), (&self.initialized).into()], &[])?;
        op.unary("Not", &skip)
    }

    pub(crate) fn update(
        &self,
        op: &mut OpBuilder<'_>,
        active: &Value,
        candidate: &Value,
    ) -> Result<(Value, StateBundle)> {
        let active_rows = op.onnx("Unsqueeze", &[active.into(), Input::Ints(&[2])], &[])?;
        let value = op.onnx(
            "Where",
            &[
                (&active_rows).into(),
                candidate.into(),
                (&self.value).into(),
            ],
            &[],
        )?;
        let initialized = op.onnx("Or", &[active.into(), (&self.initialized).into()], &[])?;
        let next = self
            .prior
            .replace(op, &[("prediction", &value), ("initialized", &initialized)])?;
        Ok((value, next))
    }
}
