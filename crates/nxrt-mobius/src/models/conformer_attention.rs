//! Bidirectional frame attention with checkpoint-precision per-head RMS.
use super::{normalized_qkv::SplitRotary, rounded_causal_attention::rounded_attention_context};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Linear, Projection3, ProjectionValues, read_parameter, unit_rms_norm},
};
use nxrt_ir::{DataType, Graph};
use nxrt_shape_inference::TypeInfo;
use std::num::NonZeroUsize;

pub struct ConformerAttention {
    pub heads: NonZeroUsize,
    pub width: NonZeroUsize,
    pub dtype: DataType,
    pub epsilon: f32,
    pub rotary: SplitRotary,
    pub qkv: Projection3,
    pub q_norm: Parameter,
    pub k_norm: Parameter,
    pub readout: Linear,
}

pub(super) fn narrow_rms(
    op: &mut OpBuilder<'_>,
    x: &Value,
    scale: &Parameter,
    dtype: DataType,
    epsilon: f32,
) -> Result<Value> {
    let wide = op.cast(x, DataType::Float32)?;
    let x = unit_rms_norm(op, &wide, epsilon)?;
    let x = op.cast(&x, dtype)?;
    let scale = read_parameter(op, scale, dtype)?;
    op.mul(&x, &scale)
}

pub(super) fn check_frame_mask(
    x: Option<&TypeInfo>,
    mask: Option<&TypeInfo>,
    dtype: DataType,
    width: usize,
) -> Result<()> {
    if x.zip(mask).is_some_and(|(x, mask)| {
        x.rank() == 3
            && x.dtype == dtype
            && x.shape[2].as_const().is_none_or(|n| usize::try_from(n).ok() == Some(width))
            && mask.dtype == DataType::Bool
            && mask.rank() == 2
            // Equivalent extents from the convolution and mask slice need not share a symbol.
            && x.shape.iter().zip(&mask.shape).all(|(a, b)| {
                a.as_const().zip(b.as_const()).is_none_or(|(a, b)| a == b)
            })
    }) {
        return Ok(());
    }
    Err(MobiusError::InvalidArgument(format!(
        "Conformer requires {dtype:?} hidden rows [batch, frames, {width}] and a matching Boolean mask [batch, frames]; got {x:?} and {mask:?}"
    )))
}

impl ConformerAttention {
    fn geometry(&self) -> Result<usize> {
        let width = self.width.get();
        let hidden = self.qkv.input_width();
        let lanes = self
            .heads
            .get()
            .checked_mul(width)
            .filter(|&w| i64::try_from(w).is_ok())
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "Conformer attention projection width exceeds Int64".into(),
                )
            })?;
        if self.qkv.output_widths() != [lanes; 3]
            || [self.readout.input_width(), self.readout.output_width()] != [lanes, hidden]
            || self.q_norm.binding().logical_shape != [width]
            || self.k_norm.binding().logical_shape != [width]
            || self.rotary.width() != width
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(MobiusError::InvalidArgument(
                "Conformer attention requires matching QKV and readout geometry, full-head rotary, per-head RMS scales, and finite positive epsilon".into(),
            ));
        }
        Ok(hidden)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let hidden = self.geometry()?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("frames")?;
        let x = graph.input(
            "hidden_states",
            self.dtype,
            vec![batch, frames, hidden.into()],
        )?;
        let mask = graph.input("attention_mask", DataType::Bool, vec![batch, frames])?;
        let y = self.forward(&mut graph.ops(), x, &mask)?;
        graph.output("attention_output", &y)?;
        graph.finish()
    }

    pub fn forward(&self, op: &mut OpBuilder<'_>, input: Value, mask: &Value) -> Result<Value> {
        let hidden = self.geometry()?;
        check_frame_mask(
            op.type_info(&input)?,
            op.type_info(mask)?,
            self.dtype,
            hidden,
        )?;
        let width = self.width.get() as i64;
        let shape = op.shape(&input)?;
        let len = op.onnx("Gather", &[(&shape).into(), 1i64.into()], &[])?;
        let pos = op.onnx("Range", &[0i64.into(), (&len).into(), 1i64.into()], &[])?;
        let pos = op.onnx("Unsqueeze", &[(&pos).into(), Input::Ints(&[0])], &[])?;
        let x = op.cast(&input, DataType::Float32)?;
        let qkv = self.qkv.forward(op, x)?;
        let project = |op: &mut OpBuilder<'_>, x: &Value| {
            let x = op.cast(x, self.dtype)?;
            op.reshape_to(&x, &[0, 0, -1, width])
        };
        let q = project(op, &qkv.query)?;
        let k = project(op, &qkv.key)?;
        let v = project(op, &qkv.value)?;
        let q = narrow_rms(op, &q, &self.q_norm, self.dtype, self.epsilon)?;
        let k = narrow_rms(op, &k, &self.k_norm, self.dtype, self.epsilon)?;
        let qkv = self.rotary.forward(
            op,
            ProjectionValues {
                query: q,
                key: k,
                value: v,
            },
            &pos,
            self.dtype,
        )?;
        let mut head_major = |x: Value| {
            let x = op.cast(&x, DataType::Float32)?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        let (q, k, v) = (
            head_major(qkv.query)?,
            head_major(qkv.key)?,
            head_major(qkv.value)?,
        );
        let keep = op.onnx("Unsqueeze", &[mask.into(), Input::Ints(&[1, 2])], &[])?;
        let y =
            rounded_attention_context(op, [&q, &k, &v], &keep, self.heads, self.width, self.dtype)?;
        let y = op.cast(&y, DataType::Float32)?;
        let y = self.readout.forward(op, y)?;
        op.cast(&y, self.dtype)
    }
}
