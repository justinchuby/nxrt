//! Stable exponential weighted-value feedback for one token per invocation.
use super::{RwkvShiftState, StateNames};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
    state::{
        Edge,
        sequence::{fixed_port, replacement},
    },
};
use nxrt_ir::DataType;
use nxrt_metadata::ScalarValue;

pub(crate) struct ExponentialHistory(Edge<3>);

impl GraphBuilder {
    pub(crate) fn declare_rwkv4_state(
        &mut self,
        layer: usize,
        width: usize,
    ) -> Result<(RwkvShiftState, ExponentialHistory)> {
        let shift = self.declare_fixed_float_replacement(
            StateNames {
                group: &format!("recurrent.{layer}.rwkv_shift"),
                input: &format!("past_state.{layer}.rwkv_shift"),
                output: &format!("present_state.{layer}.rwkv_shift"),
            },
            layer,
            vec![1.into(), 2.into(), width.into()],
        )?;
        let ports = [
            ("numerator", 0.),
            ("denominator", 0.),
            ("log_magnitude", -1e30),
        ]
        .map(|(role, seed)| {
            let mut port = fixed_port(
                &format!("past_state.{layer}.{role}"),
                &format!("present_state.{layer}.{role}"),
                DataType::Float32,
                vec![1.into(), 1.into(), width.into()],
                Some(0),
                Some(ScalarValue::Float(seed)),
            );
            port.layer = Some(layer);
            port
        });
        let accumulation = self.declare(
            replacement(&format!("recurrent.{layer}.exponential")),
            ports,
        )?;
        Ok((
            RwkvShiftState {
                edge: shift,
                channel_slot: true,
            },
            ExponentialHistory(accumulation),
        ))
    }

    pub(crate) fn bind_rwkv4_state(
        &mut self,
        input: &(RwkvShiftState, ExponentialHistory),
        output: &(RwkvShiftState, ExponentialHistory),
    ) -> Result<()> {
        self.bind(&input.0.edge, &output.0.edge)?;
        self.bind(&input.1.0, &output.1.0)
    }
}

impl ExponentialHistory {
    pub(crate) fn step(
        &self,
        op: &mut OpBuilder<'_>,
        key: &Value,
        value: &Value,
        first: &Value,
        decay: &Value,
    ) -> Result<(Value, Self)> {
        op.builder.check_write(&self.0)?;
        let [numerator, denominator, magnitude] = &self.0.values;
        let bonus = op.add(key, first)?;
        let [visible_numerator, visible_denominator, _] =
            combine(op, numerator, denominator, magnitude, &bonus, value)?;
        let result = op.div(&visible_numerator, &visible_denominator)?;
        let decay = op.unary("Exp", decay)?;
        let decayed = op.sub(magnitude, &decay)?;
        let updated = combine(op, numerator, denominator, &decayed, key, value)?;
        Ok((result, Self(self.0.successor(updated))))
    }
}

fn combine(
    op: &mut OpBuilder<'_>,
    numerator: &Value,
    denominator: &Value,
    old_log: &Value,
    new_log: &Value,
    value: &Value,
) -> Result<[Value; 3]> {
    let pivot = op.onnx("Max", &[Input::from(old_log), Input::from(new_log)], &[])?;
    let old_delta = op.sub(old_log, &pivot)?;
    let new_delta = op.sub(new_log, &pivot)?;
    let old_weight = op.unary("Exp", &old_delta)?;
    let new_weight = op.unary("Exp", &new_delta)?;
    let old_num = op.mul(&old_weight, numerator)?;
    let new_num = op.mul(&new_weight, value)?;
    let next_num = op.add(&old_num, &new_num)?;
    let old_den = op.mul(&old_weight, denominator)?;
    let next_den = op.add(&old_den, &new_weight)?;
    Ok([next_num, next_den, pivot])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::Limits;
    use nxrt_metadata::LiteralValue;

    #[test]
    fn logarithmic_history_keeps_its_nonzero_empty_seed() -> Result<()> {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 256,
            max_inline_bytes: 4096,
        });
        let current = graph.input(
            "current",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into()],
        )?;
        let state = graph.declare_rwkv4_state(0, 2)?;
        let (result, next) = {
            let mut op = graph.ops();
            let (_, pending) = state.0.read_attention(&mut op)?.shift(&mut op, &current)?;
            let (_, shift) = pending.finish_with_channel(&mut op, &current)?;
            let (result, history) = state
                .1
                .step(&mut op, &current, &current, &current, &current)?;
            (result, (shift, history))
        };
        graph.output("result", &result)?;
        graph.bind_rwkv4_state(&state, &next)?;
        let (_, groups) = graph.finish_component()?.into_parts();
        let port = groups
            .iter()
            .flat_map(|group| &group.ports)
            .find(|port| port.input == "past_state.0.log_magnitude")
            .unwrap();
        assert_eq!(
            port.initializer.as_ref().unwrap().value,
            LiteralValue::Scalar(ScalarValue::Float(-1e30))
        );
        Ok(())
    }
}
