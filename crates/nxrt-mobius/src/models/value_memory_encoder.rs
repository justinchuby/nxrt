//! Bidirectional frame attention with a parallel depthwise value filter.
use super::{
    grid_rotary_vision::round_source, rounded_causal_attention::rounded_attention_context,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{ConvGeometry, conv},
    nn::{Activation, LayerNorm, Linear, Projection3, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct ValueMemoryLayer {
    pub input_norm: LayerNorm,
    pub projections: Projection3,
    pub output: Linear,
    pub temporal_filter: Parameter,
    pub ffn_norm: LayerNorm,
    pub expand: Linear,
    pub contract: Linear,
    pub output_norm: Option<LayerNorm>,
}

pub struct ValueMemoryEncoder {
    pub input_width: NonZeroUsize,
    pub hidden_width: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub dtype: DataType,
    pub activation: Activation,
    pub layers: Vec<ValueMemoryLayer>,
}

const F32: DataType = DataType::Float32;

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(axes)], &[])
}

impl ValueMemoryEncoder {
    /// Accept stacked Float32 mel frames and a binary Int64 valid-frame mask.
    /// Every row requires at least one valid frame.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let input = self.input_width.get();
        let hidden = self.hidden_width.get();
        let heads = self.heads.get();
        let [Ok(input_i), Ok(hidden_i), Ok(heads_i)] = [input, hidden, heads].map(i64::try_from)
        else {
            return Err(MobiusError::InvalidArgument(
                "value-memory encoder widths must fit Int64".into(),
            ));
        };
        let head = NonZeroUsize::new(hidden / heads).filter(|_| hidden.is_multiple_of(heads));
        let Some(head) = head else {
            return Err(MobiusError::InvalidArgument(
                "value-memory hidden width must divide into nonempty attention heads".into(),
            ));
        };
        if input < 4
            || !input.is_multiple_of(2)
            || self.layers.is_empty()
            || !matches!(self.dtype, F32 | DataType::BFloat16)
        {
            return Err(MobiusError::InvalidArgument(
                "value-memory encoder requires a positive stack of layers, Float32 or BF16 and an even input width of at least four".into(),
            ));
        }
        let kernels = self.layers.iter().enumerate().map(|(i, l)| {
            let in_width = if i == 0 { input } else { hidden };
            let [groups, 1, kernel] = *l.temporal_filter.binding().logical_shape.as_slice() else {
                return Err(MobiusError::InvalidArgument(format!("value-memory layer {i} filter needs [hidden, 1, kernel]")));
            };
            if groups != hidden || kernel == 0
                || l.projections.input_width() != in_width || l.projections.output_widths() != [hidden;3]
                || [l.output.input_width(), l.output.output_width()] != [hidden;2]
                || l.expand.input_width() != hidden || l.expand.output_width() != l.contract.input_width()
                || l.contract.output_width() != hidden
            {
                return Err(MobiusError::InvalidArgument(format!("value-memory layer {i} has inconsistent projection, FFN or depthwise filter geometry")));
            }
            i64::try_from(kernel).map_err(|_| MobiusError::InvalidArgument(format!("value-memory layer {i} kernel must fit Int64")))
        }).collect::<Result<Vec<_>>>()?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("frames")?;
        let features = graph.input("input_features", F32, vec![batch, frames, input.into()])?;
        let mask = graph.input("input_features_mask", DataType::Int64, vec![batch, frames])?;
        let op = &mut graph.ops();
        let round = |op: &mut OpBuilder<'_>, x| round_source(op, x, self.dtype);
        let shape = op.shape(&features)?;
        let frames = op.onnx("Gather", &[(&shape).into(), 1i64.into()], &[])?;
        let end = op.onnx("Add", &[(&frames).into(), 1i64.into()], &[])?;
        let positions = op.onnx("Range", &[1i64.into(), (&end).into(), 1i64.into()], &[])?;
        let positions = op.cast(&positions, F32)?;
        let positions = unsqueeze(op, &positions, &[1])?;
        let half = input_i / 2;
        let lane = op.onnx("Range", &[0i64.into(), half.into(), 1i64.into()], &[])?;
        let lane = op.cast(&lane, F32)?;
        let step = -(10000f64.ln() / (half - 1) as f64) as f32;
        let exponent = op.onnx("Mul", &[(&lane).into(), step.into()], &[])?;
        let freq = op.unary("Exp", &exponent)?;
        let angles = op.mul(&positions, &freq)?;
        let sin = op.unary("Sin", &angles)?;
        let cos = op.unary("Cos", &angles)?;
        let pos = op.onnx(
            "Concat",
            &[(&sin).into(), (&cos).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let pos = round(op, pos)?;
        let features = round(op, features)?;
        let features = op.onnx(
            "Mul",
            &[
                (&features).into(),
                Input::F32((hidden as f64).sqrt() as f32),
            ],
            &[],
        )?;
        let features = round(op, features)?;
        let x = op.add(&features, &pos)?;
        let mut x = round(op, x)?;
        let keep = op.onnx("Equal", &[(&mask).into(), 1i64.into()], &[])?;
        let rows = unsqueeze(op, &keep, &[2])?;
        let rows = op.cast(&rows, F32)?;
        let keep = unsqueeze(op, &keep, &[1, 2])?;
        for (i, (l, kernel)) in self.layers.iter().zip(kernels).enumerate() {
            x = op.with_scope(format!("layers/{i}"), |op| {
                let norm = l.input_norm.forward(op, x.clone())?;
                let norm = round(op, norm)?;
                let p = l.projections.forward(op, norm)?;
                let q = round(op, p.query)?;
                let k = round(op, p.key)?;
                let v = round(op, p.value)?;
                let split = |op: &mut OpBuilder<'_>, x: &Value| {
                    let x = op.reshape_to(x, &[0, 0, heads_i, head.get() as i64])?;
                    op.transpose(&x, &[0, 2, 1, 3])
                };
                let (q, k, v_heads) = (split(op, &q)?, split(op, &k)?, split(op, &v)?);
                let attn = rounded_attention_context(
                    op,
                    [&q, &k, &v_heads],
                    &keep,
                    self.heads,
                    head,
                    self.dtype,
                )?;
                let attn = op.cast(&attn, F32)?;
                let attn = l.output.forward(op, attn)?;
                let attn = round(op, attn)?;
                let value = op.mul(&v, &rows)?;
                let channel_first = op.transpose(&value, &[0, 2, 1])?;
                let w = read_parameter(op, &l.temporal_filter, F32)?;
                let left = (kernel - 1) / 2;
                let memory = conv(
                    op,
                    &channel_first,
                    &w,
                    None,
                    ConvGeometry {
                        strides: &[1],
                        dilations: &[1],
                        pads_begin: &[left],
                        pads_end: &[kernel - 1 - left],
                        groups: hidden_i,
                    },
                )?;
                let memory = round(op, memory)?;
                let memory = op.transpose(&memory, &[0, 2, 1])?;
                let memory = op.add(&memory, &value)?;
                let memory = round(op, memory)?;
                let y = op.add(&attn, &memory)?;
                let y = round(op, y)?;
                let y = if i != 0 || input == hidden {
                    let y = op.add(&x, &y)?;
                    round(op, y)?
                } else {
                    y
                };
                let f = l.ffn_norm.forward(op, y.clone())?;
                let f = round(op, f)?;
                let f = l.expand.forward(op, f)?;
                let f = round(op, f)?;
                let f = self.activation.forward(op, f)?;
                let f = round(op, f)?;
                let f = l.contract.forward(op, f)?;
                let f = round(op, f)?;
                let y = op.add(&y, &f)?;
                let y = round(op, y)?;
                if let Some(norm) = &l.output_norm {
                    let y = norm.forward(op, y)?;
                    round(op, y)
                } else {
                    Ok(y)
                }
            })?;
        }
        let x = op.cast(&x, self.dtype)?;
        graph.output("last_hidden_state", &x)?;
        graph.finish()
    }
}
