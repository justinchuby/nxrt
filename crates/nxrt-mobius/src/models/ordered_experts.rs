//! Sparse expert dispatch with source-precision accumulation in expert order.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    models::grid_rotary_vision::round_source,
    nn::Activation,
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct OrderedExperts {
    pub gate: Parameter,
    pub up: Parameter,
    pub down: Parameter,
    pub selected: NonZeroUsize,
    pub dtype: DataType,
    pub clip: Option<f32>,
}

impl OrderedExperts {
    /// Each token supplies distinct, in-range expert IDs and corresponding weights.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let [_, _, hidden] = self.geometry()?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let tokens = graph.symbol("tokens")?;
        let x = graph.input(
            "hidden_states",
            self.dtype,
            vec![batch, tokens, hidden.into()],
        )?;
        let shape = vec![batch, tokens, self.selected.get().into()];
        let ids = graph.input("selected_experts", DataType::Int64, shape.clone())?;
        let weights = graph.input("routing_weights", DataType::Float32, shape)?;
        let y = self.forward(&mut graph.ops(), x, ids, weights)?;
        graph.output("routed_output", &y)?;
        graph.finish()
    }

    fn geometry(&self) -> Result<[usize; 3]> {
        let error = || {
            MobiusError::InvalidArgument(
            "ordered experts require original matching floating banks, valid top-k and a finite positive clip".into()
        )
        };
        let [experts, inner, hidden] = *self.gate.binding().logical_shape.as_slice() else {
            return Err(error());
        };
        for (bank, shape) in [
            (&self.gate, [experts, inner, hidden]),
            (&self.up, [experts, inner, hidden]),
            (&self.down, [experts, hidden, inner]),
        ] {
            let b = bank.binding();
            if b.logical_shape != shape
                || b.storage_shape != shape
                || b.storage_dtype != self.dtype
                || b.packed_format.is_some()
                || shape.iter().any(|&x| x == 0 || i64::try_from(x).is_err())
            {
                return Err(error());
            }
        }
        if self.selected.get() > experts
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || self.clip.is_some_and(|x| !x.is_finite() || x <= 0.)
        {
            return Err(error());
        }
        Ok([experts, inner, hidden])
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        ids: Value,
        weights: Value,
    ) -> Result<Value> {
        let [experts, _, hidden] = self.geometry()?;
        let shape = op.shape(&x)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = op.reshape_to(&x, &[-1, hidden as i64])?;
        let ids = op.reshape_to(&ids, &[-1])?;
        let weights = op.reshape_to(&weights, &[-1])?;
        let flat_shape = op.shape(&x)?;
        let mut accumulated = op.onnx("ConstantOfShape", &[(&flat_shape).into()], &[])?;
        let gate = op.parameter(&self.gate)?;
        let up = op.parameter(&self.up)?;
        let down = op.parameter(&self.down)?;
        for expert in 0..experts {
            let expert = expert as i64;
            accumulated = op.with_scope(format!("experts/{expert}"), |op| {
                let matches = op.onnx("Equal", &[(&ids).into(), expert.into()], &[])?;
                let slots = op.onnx("NonZero", &[(&matches).into()], &[])?;
                let slots = op.onnx("Squeeze", &[(&slots).into(), Input::Ints(&[0])], &[])?;
                let rows = op.onnx(
                    "Div",
                    &[(&slots).into(), (self.selected.get() as i64).into()],
                    &[],
                )?;
                let input = op.onnx("Gather", &[(&x).into(), (&rows).into()], &[])?;
                let input = op.onnx("Unsqueeze", &[(&input).into(), Input::Ints(&[1])], &[])?;
                let count = op.shape(&slots)?;
                let active = op.onnx("Greater", &[(&count).into(), 0i64.into()], &[])?;
                let active = op.cast(&active, DataType::Int64)?;
                let end = op.onnx("Add", &[(&active).into(), expert.into()], &[])?;
                let g = selected_matmul(op, &input, &gate, expert, &end)?;
                let mut g = Activation::Silu.forward(op, g)?;
                let mut u = selected_matmul(op, &input, &up, expert, &end)?;
                if let Some(limit) = self.clip {
                    g = op.onnx("Clip", &[(&g).into(), Input::Missing, limit.into()], &[])?;
                    u = op.onnx("Clip", &[(&u).into(), (-limit).into(), limit.into()], &[])?;
                }
                let product = op.mul(&g, &u)?;
                let y = selected_matmul(op, &product, &down, expert, &end)?;
                let y = op.onnx("Squeeze", &[(&y).into(), Input::Ints(&[1])], &[])?;
                let weight = op.onnx("Gather", &[(&weights).into(), (&slots).into()], &[])?;
                let weight = op.onnx("Unsqueeze", &[(&weight).into(), Input::Ints(&[1])], &[])?;
                let y = op.mul(&y, &weight)?;
                let y = round_source(op, y, self.dtype)?;
                let old = op.onnx("Gather", &[(&accumulated).into(), (&rows).into()], &[])?;
                let y = op.add(&old, &y)?;
                let y = round_source(op, y, self.dtype)?;
                let rows = op.onnx("Unsqueeze", &[(&rows).into(), Input::Ints(&[1])], &[])?;
                op.onnx(
                    "ScatterND",
                    &[(&accumulated).into(), (&rows).into(), (&y).into()],
                    &[],
                )
            })?;
        }
        let y = op.reshape(&accumulated, &shape)?;
        op.cast(&y, self.dtype)
    }
}

fn selected_matmul(
    op: &mut OpBuilder<'_>,
    input: &Value,
    bank: &Value,
    expert: i64,
    end: &Value,
) -> Result<Value> {
    // Slice before casting: an inactive expert produces an empty view.
    let bank = op.onnx(
        "Slice",
        &[
            bank.into(),
            Input::Ints(&[expert]),
            end.into(),
            Input::Ints(&[0]),
        ],
        &[],
    )?;
    let bank = op.cast(&bank, DataType::Float32)?;
    let bank = op.onnx(
        "Transpose",
        &[(&bank).into()],
        &[("perm", Attribute::Ints(vec![0, 2, 1]))],
    )?;
    op.matmul(input, &bank)
}
