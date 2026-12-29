//! Portable operations over values already bound in the caller's graph.

mod activation;
mod attention;
mod conv;

pub use activation::{ActivationOps, GeluApproximation, gelu, silu};
pub use attention::{SdpaLayout, SdpaOps, SdpaOptions, SdpaScale, sdpa, sdpa_with_window};
pub use conv::{ConvGeometry, ConvOps, conv};

use std::borrow::Cow;

use nxrt_ir::{
    Attribute, DataType, Dim, TensorData,
    gemm::{GemmAxes, bias_broadcasts},
};
use nxrt_shape_inference::{DimExpr, TypeInfo};

use crate::{
    MobiusError, Result,
    builder::{Input, OpBuilder, Operator, Value},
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

pub(crate) fn validate_linear<G: LinearOps>(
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

/// Tensor facts and typed Gather emission for [`embedding`] in one opset-29 graph.
pub trait EmbeddingOps {
    type Value;

    /// Return the known rank and element type independently. Reject unbound values.
    fn embedding_facts(&self, value: &Self::Value) -> Result<(Option<usize>, Option<DataType>)>;

    /// Emit standard Gather, preserving the table element type.
    fn embedding_gather(
        &mut self,
        table: &Self::Value,
        indices: &Self::Value,
        axis: i64,
    ) -> Result<Self::Value>;
}

/// Select rows along axis zero of a resolved table of rank at least one.
///
/// The result has shape `indices.shape + table.shape[1..]` and the table's
/// element type. The caller binds storage and resolves indices to Int32 or
/// Int64; this operation does not insert casts or decode parameter storage.
pub fn embedding<G: EmbeddingOps>(
    graph: &mut G,
    table: &G::Value,
    indices: &G::Value,
) -> Result<G::Value> {
    let (rank, _) = graph.embedding_facts(table)?;
    if rank == Some(0) {
        return Err(MobiusError::InvalidArgument(
            "embedding table has rank 0; supply a tensor with a row axis".into(),
        ));
    }
    let (_, dtype) = graph.embedding_facts(indices)?;
    if let Some(dtype) = dtype
        && !matches!(dtype, DataType::Int32 | DataType::Int64)
    {
        return Err(MobiusError::InvalidArgument(format!(
            "embedding indices have element type {dtype:?}; supply Int32 or Int64 row indices"
        )));
    }
    graph.embedding_gather(table, indices, 0)
}

/// Shape facts and node emission for [`rms_norm`] in the caller's opset-29 graph.
pub trait RmsNormOps {
    type Value;

    /// Reject unbound values; return `None` when the tensor rank is unknown.
    fn rms_norm_shape(&self, value: &Self::Value) -> Result<Option<Cow<'_, [DimExpr]>>>;

    /// Emit the supplied standard node with the shape of `input` and dtype of `scale`.
    fn emit_rms_norm(
        &mut self,
        input: &Self::Value,
        scale: &Self::Value,
        operator: Operator<'_>,
        attributes: &[(&str, Attribute)],
    ) -> Result<Self::Value>;
}

/// Normalize the axes from `axis` to the end of `input`, then multiply by `scale`.
///
/// The caller binds the operands and chooses their types and epsilon. Scale
/// must broadcast into the input without expanding it. Unknown dimensions are
/// checked at execution. The standard node uses its default Float32 stash;
/// callers requiring different arithmetic must lower that separately.
pub fn rms_norm<G: RmsNormOps>(
    graph: &mut G,
    input: &G::Value,
    scale: &G::Value,
    axis: i64,
    epsilon: f32,
) -> Result<G::Value> {
    let (operator, attributes) = rms_norm_node(
        graph.rms_norm_shape(input)?.as_deref(),
        graph.rms_norm_shape(scale)?.as_deref(),
        axis,
        epsilon,
    )?;
    graph.emit_rms_norm(input, scale, operator, &attributes)
}

type RmsNormNode = (Operator<'static>, [(&'static str, Attribute); 2]);

fn rms_norm_node(
    input: Option<&[DimExpr]>,
    scale: Option<&[DimExpr]>,
    axis: i64,
    epsilon: f32,
) -> Result<RmsNormNode> {
    if let Some(input) = input {
        let rank = input.len() as i64;
        if !(-rank..rank).contains(&axis) {
            return Err(MobiusError::InvalidArgument(format!(
                "RMSNormalization axis {axis} is out of bounds for input rank {rank}; select the first normalized dimension of a non-scalar input"
            )));
        }
        if let Some(scale) = scale {
            let incompatible = scale.iter().rev().zip(input.iter().rev()).any(|(s, x)| {
                matches!((s.as_const(), x.as_const()), (Some(s), Some(x)) if s != 1 && s != x)
            });
            if scale.len() > input.len() || incompatible {
                return Err(MobiusError::InvalidArgument(format!(
                    "RMSNormalization scale shape {} cannot broadcast into input shape {}; supply right-aligned equal or singleton scale dimensions",
                    describe_shape(scale),
                    describe_shape(input),
                )));
            }
        }
    }

    Ok((
        Operator::onnx("RMSNormalization"),
        [
            ("axis", Attribute::Int(axis)),
            ("epsilon", Attribute::Float(epsilon)),
        ],
    ))
}

impl RmsNormOps for OpBuilder<'_> {
    type Value = Value;

    fn rms_norm_shape(&self, value: &Value) -> Result<Option<Cow<'_, [DimExpr]>>> {
        Ok(self
            .type_info(value)?
            .map(|info| Cow::Borrowed(info.shape.as_slice())))
    }

    fn emit_rms_norm(
        &mut self,
        input: &Value,
        scale: &Value,
        operator: Operator<'_>,
        attributes: &[(&str, Attribute)],
    ) -> Result<Value> {
        self.op(operator, &[input.into(), scale.into()], attributes)
    }
}

pub(crate) fn rms_norm_inline_scale(
    op: &mut OpBuilder<'_>,
    input: &Value,
    scale: &TensorData,
    epsilon: f32,
) -> Result<Value> {
    let shape: Vec<_> = scale
        .dims
        .iter()
        .map(|&dim| DimExpr::from(Dim::Static(dim)))
        .collect();
    let (operator, attributes) = rms_norm_node(
        op.rms_norm_shape(input)?.as_deref(),
        Some(&shape),
        -1,
        epsilon,
    )?;
    op.op(operator, &[input.into(), Input::Tensor(scale)], &attributes)
}

pub(crate) fn unit_rms_norm(op: &mut OpBuilder<'_>, input: &Value, epsilon: f32) -> Result<Value> {
    let (operator, attributes) =
        rms_norm_node(op.rms_norm_shape(input)?.as_deref(), Some(&[]), -1, epsilon)?;
    op.op(operator, &[input.into(), Input::F32(1.)], &attributes)
}

/// Emit standard opset-29 LayerNormalization over the axes from `axis` to the end.
///
/// The caller binds the scale, optional bias, and any compute casts. The emitter
/// receives the ordered inputs, explicit attributes, and dtypes of the requested
/// Mean and InvStdDev outputs after Y. Both statistics use the default Float32 stash.
pub fn layer_norm<I, O>(
    input: I,
    scale: I,
    bias: Option<I>,
    axis: i64,
    epsilon: f32,
    with_statistics: bool,
    emit: impl FnOnce(
        Operator<'static>,
        [Option<I>; 3],
        [(&'static str, Attribute); 2],
        &[DataType],
    ) -> O,
) -> O {
    let statistics: &[DataType] = if with_statistics {
        &[DataType::Float32, DataType::Float32]
    } else {
        &[]
    };
    emit(
        Operator {
            outputs: 1 + statistics.len(),
            ..Operator::onnx("LayerNormalization")
        },
        [Some(input), Some(scale), bias],
        [
            ("axis", Attribute::Int(axis)),
            ("epsilon", Attribute::Float(epsilon)),
        ],
        statistics,
    )
}

pub(crate) fn layer_norm_last_axis(
    op: &mut OpBuilder<'_>,
    input: &Value,
    scale: Input<'_>,
    bias: Option<&Value>,
    epsilon: f32,
) -> Result<Value> {
    layer_norm(
        input.into(),
        scale,
        bias.map(Input::Value),
        -1,
        epsilon,
        false,
        |operator, inputs, attributes, _| {
            op.op(
                operator,
                &inputs.map(|input| input.unwrap_or(Input::Missing)),
                &attributes,
            )
        },
    )
}
