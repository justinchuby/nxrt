//! Portable operations over values already bound in the caller's graph.

mod activation;

pub use activation::{ActivationOps, GeluApproximation, gelu, silu};

use std::borrow::Cow;

use nxrt_ir::{
    DataType,
    gemm::{GemmAxes, bias_broadcasts},
};
use nxrt_shape_inference::{DimExpr, TypeInfo};

use crate::{
    MobiusError, Result,
    builder::{OpBuilder, Value},
};

/// The semantic axes of the stored dense weight, even when it is square.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightOrientation {
    /// `[N, K]`: one row per output feature.
    OutputInput,
    /// `[K, N]`: one column per output feature.
    InputOutput,
}

/// The facts and emission needed by [`linear`], within a single opset-29 graph.
pub trait LinearOps {
    type Value;

    /// Return ranked tensor facts without resolving or changing storage.
    /// Reject values from outside the adapter's graph.
    fn linear_type(&self, value: &Self::Value) -> Result<Option<Cow<'_, TypeInfo>>>;

    /// Emit unscaled, two-input Gemm with only the requested B transpose.
    fn linear_gemm(
        &mut self,
        input: &Self::Value,
        weight: &Self::Value,
        trans_b: bool,
    ) -> Result<Self::Value>;

    /// Add bias in the projection's element type, after the Gemm result.
    fn linear_add(&mut self, projection: &Self::Value, bias: &Self::Value) -> Result<Self::Value>;
}

/// Project a ranked `[..., K]` input through a rank-two weight to `[..., N]`.
///
/// The caller binds and, if necessary, converts the operands to one compute
/// type before calling. The optional bias must broadcast without expanding the
/// projection. Symbolic extents are retained; a statically unknown contraction
/// size is checked by Gemm at execution.
pub fn linear<G: LinearOps>(
    graph: &mut G,
    input: &G::Value,
    weight: &G::Value,
    bias: Option<&G::Value>,
    orientation: WeightOrientation,
) -> Result<G::Value> {
    let trans_b = orientation == WeightOrientation::OutputInput;
    validate_linear(graph, input, weight, bias, trans_b)?;
    let projection = graph.linear_gemm(input, weight, trans_b)?;
    match bias {
        Some(bias) => graph.linear_add(&projection, bias),
        None => Ok(projection),
    }
}

fn validate_linear<G: LinearOps>(
    graph: &G,
    input: &G::Value,
    weight: &G::Value,
    bias: Option<&G::Value>,
    trans_b: bool,
) -> Result<()> {
    let input_type = ranked(graph, input, "input")?;
    let weight_type = ranked(graph, weight, "weight")?;
    let a = &input_type.shape;
    let b = &weight_type.shape;
    let axes = GemmAxes::new(a.len(), b.len(), false, trans_b, true).map_err(invalid)?;
    if let (Some(k), Some(wk)) = (a[axes.a_k].as_const(), b[axes.b_k].as_const())
        && k != wk
    {
        return Err(invalid(format!(
            "input contraction has extent {k}, but weight axis {} has extent {wk}; supply matching input and weight feature dimensions",
            axes.b_k
        )));
    }

    let dtype = input_type.dtype;
    if !matches!(
        dtype,
        DataType::Float16
            | DataType::BFloat16
            | DataType::Float32
            | DataType::Float64
            | DataType::Int32
            | DataType::Int64
            | DataType::Uint32
            | DataType::Uint64
    ) {
        return Err(invalid(format!(
            "input compute type {dtype:?} is not a dense Gemm type; supply decoded operands in a supported real floating-point or 32/64-bit integer type"
        )));
    }
    check_dtype("weight", weight_type.dtype, dtype)?;
    if let Some(bias) = bias {
        let bias = ranked(graph, bias, "bias")?;
        check_dtype("bias", bias.dtype, dtype)?;
        let output: Vec<_> = axes.output_dims(a, b).cloned().collect();
        if !bias_broadcasts(&bias.shape, &output, DimExpr::as_const)
            || bias
                .shape
                .iter()
                .rev()
                .zip(output.iter().rev())
                .any(|(c, y)| {
                    // Add is bidirectional: when Y might be 1, an unrelated bias
                    // extent could expand Y instead of broadcasting into it.
                    y.as_const().is_none_or(|n| n == 1)
                        && c.as_const() != Some(1)
                        && (c.is_overflow() || c != y)
                })
        {
            return Err(invalid(format!(
                "bias shape {} is not known to broadcast into projection shape {} without expanding it; use right-aligned equal (including shared symbolic) or singleton dimensions",
                describe_shape(&bias.shape),
                describe_shape(&output)
            )));
        }
    }
    Ok(())
}

fn describe_shape(shape: &[DimExpr]) -> String {
    let dims: Vec<_> = shape
        .iter()
        .map(|dim| match (dim.as_const(), dim.as_symbol()) {
            (Some(n), _) => n.to_string(),
            (_, Some(symbol)) => format!("symbol#{}", symbol.0),
            _ => "?".into(),
        })
        .collect();
    format!("[{}]", dims.join(", "))
}

fn ranked<'a, G: LinearOps>(
    graph: &'a G,
    value: &G::Value,
    operand: &str,
) -> Result<Cow<'a, TypeInfo>> {
    graph.linear_type(value)?.ok_or_else(|| {
        invalid(format!(
            "{operand} has no ranked tensor type; declare its element type and rank (extents may be symbolic)"
        ))
    })
}

fn check_dtype(operand: &str, actual: DataType, expected: DataType) -> Result<()> {
    if actual != expected {
        return Err(invalid(format!(
            "{operand} compute type {actual:?} does not match input compute type {expected:?}; convert operands to one compute type before Linear"
        )));
    }
    Ok(())
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("dense Linear: {detail}"))
}

impl LinearOps for OpBuilder<'_> {
    type Value = Value;

    fn linear_type(&self, value: &Value) -> Result<Option<Cow<'_, TypeInfo>>> {
        Ok(self.type_info(value)?.map(Cow::Borrowed))
    }

    fn linear_gemm(&mut self, input: &Value, weight: &Value, trans_b: bool) -> Result<Value> {
        if trans_b {
            self.matmul_transposed_rhs(input, weight)
        } else {
            self.gemm(input, weight)
        }
    }

    fn linear_add(&mut self, projection: &Value, bias: &Value) -> Result<Value> {
        self.add(projection, bias)
    }
}
