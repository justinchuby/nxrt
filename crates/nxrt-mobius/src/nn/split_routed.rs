//! Sparse expert output over separate original matrices.
use super::{
    Activation, Linear, Routing, invalid,
    routed::{routed_weights, topk_descending},
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use nxrt_ir::{Attribute, DataType};

#[derive(Clone)]
pub(crate) struct SplitExpert {
    pub gate: Parameter,
    pub up: Parameter,
    pub down: Parameter,
}

#[derive(Clone)]
pub(crate) struct SplitRoutedMlp {
    router: Linear,
    experts: Vec<SplitExpert>,
    routing: Routing,
    activation: Activation,
}

impl SplitRoutedMlp {
    pub(crate) fn new(
        router: Linear,
        experts: Vec<SplitExpert>,
        routing: Routing,
        activation: Activation,
    ) -> Result<Self> {
        let hidden = router.input_width();
        routing.validate_scaling()?;
        if router.dtype != DataType::Float32
            || router.output_width() != experts.len()
            || !(1..=experts.len()).contains(&routing.selected)
        {
            return Err(invalid(
                "split-expert routing requires an original Float32 [experts, hidden] router and positive top-k within the expert count",
            ));
        }
        for (index, expert) in experts.iter().enumerate() {
            for weight in [&expert.gate, &expert.up, &expert.down] {
                weight.validate_geometry()?;
                let binding = weight.binding();
                if binding.packed_format.is_some()
                    || binding.storage_shape != binding.logical_shape
                    || !matches!(
                        binding.storage_dtype,
                        DataType::Float16 | DataType::BFloat16 | DataType::Float32
                    )
                    || binding
                        .logical_shape
                        .iter()
                        .any(|&axis| i64::try_from(axis).is_err())
                {
                    return Err(invalid(format!(
                        "split expert {index} weight {:?} must be an original unpacked floating matrix with INT64-representable dimensions",
                        binding.name,
                    )));
                }
            }
            let gate = expert.gate.binding().logical_shape.as_slice();
            let up = expert.up.binding().logical_shape.as_slice();
            let down = expert.down.binding().logical_shape.as_slice();
            if !matches!(gate, [ff, width] if *ff > 0 && *width == hidden && gate == up && down == [hidden, *ff])
            {
                return Err(invalid(format!(
                    "split expert {index} gate/up/down shapes {gate:?}, {up:?}, {down:?} must be [intermediate,{hidden}], [intermediate,{hidden}], [{hidden},intermediate]",
                )));
            }
        }
        Ok(Self {
            router,
            experts,
            routing,
            activation,
        })
    }

    pub(crate) fn intermediate_width(&self) -> usize {
        self.experts[0].gate.binding().logical_shape[0]
    }
}

fn selected_matmul(
    op: &mut OpBuilder<'_>,
    input: &Value,
    weight: &Parameter,
    active: &Value,
) -> Result<Value> {
    // MatMul broadcasts the original matrix's single batch lane across the
    // routed rows. For an unused expert, both batch extents are zero: the
    // empty view is formed before casting, without realizing its full matrix.
    let raw = op.parameter(weight)?;
    let bank = op.onnx("Unsqueeze", &[(&raw).into(), Input::Ints(&[0])], &[])?;
    let selected = op.onnx(
        "Slice",
        &[
            (&bank).into(),
            Input::Ints(&[0]),
            active.into(),
            Input::Ints(&[0]),
        ],
        &[],
    )?;
    let selected = op.cast(&selected, DataType::Float32)?;
    let matrix = op.onnx(
        "Transpose",
        &[(&selected).into()],
        &[("perm", Attribute::Ints(vec![0, 2, 1]))],
    )?;
    op.onnx("MatMul", &[input.into(), (&matrix).into()], &[])
}

impl Module for SplitRoutedMlp {
    type Inputs = Value;
    type Outputs = Value;

    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let original_shape = op.shape(&input)?;
        let flat = op.onnx(
            "Flatten",
            &[(&input).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let logits = self.router.forward(op, flat.clone())?;
        let probs = op.onnx(
            "Softmax",
            &[(&logits).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let selected = self.routing.selected as i64;
        let [weights, ids] = topk_descending(op, &probs, selected)?;
        let weights = routed_weights(op, weights, self.routing)?;
        let ids = op.reshape_to(&ids, &[-1])?;
        let mut positions = Vec::with_capacity(self.experts.len());
        let mut outputs = Vec::with_capacity(self.experts.len());
        for (id, expert) in self.experts.iter().enumerate() {
            let (positions_i, output) = op.with_scope(format!("experts/{id}"), |op| {
                let matches = op.onnx("Equal", &[(&ids).into(), Input::I64(id as i64)], &[])?;
                let slots = op.onnx("NonZero", &[(&matches).into()], &[])?;
                let slots = op.onnx("Squeeze", &[(&slots).into(), Input::Ints(&[0])], &[])?;
                let tokens = op.onnx("Div", &[(&slots).into(), Input::I64(selected)], &[])?;
                let rows = op.onnx("Gather", &[(&flat).into(), (&tokens).into()], &[])?;
                let rows = op.onnx("Unsqueeze", &[(&rows).into(), Input::Ints(&[1])], &[])?;
                let count = op.shape(&slots)?;
                let active = op.onnx("Greater", &[(&count).into(), Input::I64(0)], &[])?;
                let active = op.cast(&active, DataType::Int64)?;
                let gate = selected_matmul(op, &rows, &expert.gate, &active)?;
                let up = selected_matmul(op, &rows, &expert.up, &active)?;
                let product = self.activation.gated(op, gate, up)?;
                let down = selected_matmul(op, &product, &expert.down, &active)?;
                let output = op.onnx("Squeeze", &[(&down).into(), Input::Ints(&[1])], &[])?;
                Ok((slots, output))
            })?;
            positions.push(positions_i);
            outputs.push(output);
        }
        let concat = |op: &mut OpBuilder<'_>, values: &[Value]| {
            op.onnx(
                "Concat",
                &values.iter().map(Input::Value).collect::<Vec<_>>(),
                &[("axis", Attribute::Int(0))],
            )
        };
        let order = concat(op, &positions)?;
        let order = op.onnx("Unsqueeze", &[(&order).into(), Input::Ints(&[1])], &[])?;
        let updates = concat(op, &outputs)?;
        let count = op.shape(&ids)?;
        let hidden = self.router.input_width() as i64;
        let shape = op.onnx(
            "Concat",
            &[(&count).into(), Input::Ints(&[hidden])],
            &[("axis", Attribute::Int(0))],
        )?;
        let zeros = op.onnx("ConstantOfShape", &[(&shape).into()], &[])?;
        let distributed = op.onnx(
            "ScatterND",
            &[(&zeros).into(), (&order).into(), (&updates).into()],
            &[],
        )?;
        let distributed = op.reshape_to(&distributed, &[-1, selected, hidden])?;
        let weights = op.reshape_to(&weights, &[-1, selected, 1])?;
        let weighted = op.mul(&distributed, &weights)?;
        let sum = op.onnx(
            "ReduceSum",
            &[(&weighted).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        op.reshape(&sum, &original_shape)
    }
}
