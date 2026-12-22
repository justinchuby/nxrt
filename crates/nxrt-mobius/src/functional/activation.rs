use nxrt_ir::{Attribute, DataType};

use crate::{
    MobiusError, Result,
    builder::{OpBuilder, Operator, Value},
};

/// Arithmetic used by the standard GELU activation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeluApproximation {
    Erf,
    Tanh,
}

/// Type facts and unary emission in the caller's opset-29 graph.
pub trait ActivationOps {
    type Value;

    /// Reject foreign values; return `None` when the dtype is not known.
    fn activation_dtype(&self, input: &Self::Value) -> Result<Option<DataType>>;

    fn emit_activation(
        &mut self,
        input: &Self::Value,
        operator: Operator<'_>,
        attributes: &[(&str, Attribute)],
    ) -> Result<Self::Value>;
}

/// Lower SiLU on an already resolved floating-point operand.
pub fn silu<G: ActivationOps>(graph: &mut G, input: &G::Value) -> Result<G::Value> {
    activation(graph, input, "Swish", &[("alpha", Attribute::Float(1.0))])
}

/// Lower GELU without changing the operand dtype or approximation.
pub fn gelu<G: ActivationOps>(
    graph: &mut G,
    input: &G::Value,
    approximation: GeluApproximation,
) -> Result<G::Value> {
    let approximate = match approximation {
        GeluApproximation::Erf => b"none",
        GeluApproximation::Tanh => b"tanh",
    };
    activation(
        graph,
        input,
        "Gelu",
        &[("approximate", Attribute::String(approximate.to_vec()))],
    )
}

fn activation<G: ActivationOps>(
    graph: &mut G,
    input: &G::Value,
    op: &str,
    attributes: &[(&str, Attribute)],
) -> Result<G::Value> {
    if let Some(dtype) = graph.activation_dtype(input)?
        && !dtype.is_float()
    {
        return Err(MobiusError::InvalidArgument(format!(
            "{op} requires a floating-point operand, got {dtype:?}; cast to the required compute dtype before activation"
        )));
    }
    graph.emit_activation(input, Operator::onnx(op), attributes)
}

impl ActivationOps for OpBuilder<'_> {
    type Value = Value;

    fn activation_dtype(&self, input: &Value) -> Result<Option<DataType>> {
        Ok(self.type_info(input)?.map(|info| info.dtype))
    }

    fn emit_activation(
        &mut self,
        input: &Value,
        operator: Operator<'_>,
        attributes: &[(&str, Attribute)],
    ) -> Result<Value> {
        self.op(operator, &[input.into()], attributes)
    }
}
