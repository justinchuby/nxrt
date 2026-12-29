//! Bidirectional vision transformer with independent rotary coordinates per axis.
use super::dense::{Rotary, RotaryLayout};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{SdpaLayout, SdpaOptions, SdpaScale, sdpa},
    nn::{Activation, Linear, RmsNorm, read_parameter, unit_rms_norm},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::num::NonZeroUsize;

pub struct AxialVisionBlock {
    pub attention_norm: RmsNorm,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub query_norm: RmsNorm,
    pub key_norm: RmsNorm,
    pub attention_out: Linear,
    pub post_attention_norm: RmsNorm,
    pub feed_forward_norm: RmsNorm,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    pub post_feed_forward_norm: RmsNorm,
}

pub struct AxialVisionEncoder {
    pub hidden: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub kv_heads: NonZeroUsize,
    pub head_width: NonZeroUsize,
    pub theta: f64,
    pub epsilon: f32,
    pub dtype: DataType,
    pub activation: Activation,
    pub blocks: Vec<AxialVisionBlock>,
}

fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("axial vision encoder: {message}"))
}

fn gather(op: &mut OpBuilder<'_>, x: &Value, axis: i64, index: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[x.into(), Input::I64(index)],
        &[("axis", Attribute::Int(axis))],
    )
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(axes)], &[])
}

struct AxialPhases {
    axes: [(Value, Value); 2],
    width: i64,
    fp32: bool,
}

impl AxialPhases {
    fn rotate(&self, op: &mut OpBuilder<'_>, x: &Value, heads: usize) -> Result<Value> {
        let mut values = Vec::new();
        let width = self.width;
        let slice = |op: &mut OpBuilder<'_>, start, end| {
            op.onnx(
                "Slice",
                &[
                    x.into(),
                    Input::Ints(&[start]),
                    Input::Ints(&[end]),
                    Input::Ints(&[-1]),
                ],
                &[],
            )
        };
        for (start, (c, s)) in [0, width].into_iter().zip(&self.axes) {
            if self.fp32 {
                let part = slice(op, start, start + width)?;
                values.push(Rotary::apply_phases(
                    op,
                    &part,
                    c,
                    s,
                    heads,
                    width,
                    RotaryLayout::SplitHalves,
                )?);
            } else {
                // BF16 rounds each product before the sum. A fused rotary
                // operator may widen the two products and round just once.
                let a = slice(op, start, start + width / 2)?;
                let b = slice(op, start + width / 2, start + width)?;
                let ac = op.mul(&a, c)?;
                let bs = op.mul(&b, s)?;
                let as_ = op.mul(&a, s)?;
                let bc = op.mul(&b, c)?;
                values.push(op.sub(&ac, &bs)?);
                values.push(op.add(&as_, &bc)?);
            }
        }
        op.onnx(
            "Concat",
            &values.iter().map(Input::Value).collect::<Vec<_>>(),
            &[("axis", Attribute::Int(-1))],
        )
    }
}

impl AxialVisionEncoder {
    /// Build the patch-to-packed-features graph without changing checkpoint precision.
    pub fn build_tower(
        &self,
        stem: &super::axial_patch_stem::AxialPatchStem,
        pool: &super::position_pool::PositionPool,
        limits: Limits,
    ) -> Result<Graph> {
        self.build_tower_with_standardization(stem, pool, None, limits)
    }

    /// Optionally center and scale the pooled values in Float32 before
    /// rounding the final tokens to checkpoint precision.
    pub fn build_tower_with_standardization(
        &self,
        stem: &super::axial_patch_stem::AxialPatchStem,
        pool: &super::position_pool::PositionPool,
        standardization: Option<&[Parameter; 2]>,
        limits: Limits,
    ) -> Result<Graph> {
        if stem.dtype != self.dtype
            || pool.dtype != self.dtype
            || stem.projection.output_width() != self.hidden.get()
            || pool.hidden != self.hidden
        {
            return Err(invalid(
                "stem, encoder and pool must share hidden width and dtype",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let patches = graph.symbol("patches")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![batch, patches, stem.projection.input_width().into()],
        )?;
        let xy = graph.input(
            "pixel_position_ids",
            DataType::Int64,
            vec![batch, patches, 2.into()],
        )?;
        let op = &mut graph.ops();
        let x = op.with_scope("stem", |op| stem.forward(op, pixels, &xy))?;
        let x = op.with_scope("encoder", |op| self.forward(op, x, &xy))?;
        let mut x = op.with_scope("pool", |op| pool.forward_float(op, &x, &xy))?;
        if let Some([bias, scale]) = standardization {
            let bias = read_parameter(op, bias, DataType::Float32)?;
            let scale = read_parameter(op, scale, DataType::Float32)?;
            x = op.sub(&x, &bias)?;
            x = op.mul(&x, &scale)?;
        }
        let x = op.cast(&x, self.dtype)?;
        graph.output("last_hidden_state", &x)?;
        graph.finish()
    }

    fn norm(&self, op: &mut OpBuilder<'_>, x: &Value, norm: Option<&RmsNorm>) -> Result<Value> {
        let x = op.cast(x, DataType::Float32)?;
        let y = match norm {
            Some(norm) => norm.forward(op, x)?,
            None => unit_rms_norm(op, &x, self.epsilon)?,
        };
        op.cast(&y, self.dtype)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let patches = graph.symbol("patches")?;
        let x = graph.input(
            "patch_embeddings",
            self.dtype,
            vec![batch, patches, self.hidden.get().into()],
        )?;
        let xy = graph.input(
            "pixel_position_ids",
            DataType::Int64,
            vec![batch, patches, 2.into()],
        )?;
        let x = self.forward(&mut graph.ops(), x, &xy)?;
        graph.output("patch_hidden_states", &x)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        xy: &Value,
    ) -> Result<Value> {
        let as_dim = |n: NonZeroUsize| {
            i64::try_from(n.get()).map_err(|_| invalid("dimension exceeds Int64"))
        };
        let heads = as_dim(self.heads)?;
        let kv_heads = as_dim(self.kv_heads)?;
        let head = as_dim(self.head_width)?;
        as_dim(self.hidden)?;
        if heads % kv_heads != 0
            || head % 4 != 0
            || self.blocks.is_empty()
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || !self.theta.is_finite()
            || self.theta <= 0.
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "requires grouped attention, head width divisible by four, floating data, and positive finite RoPE and RMS parameters",
            ));
        }
        let q_width = heads
            .checked_mul(head)
            .ok_or_else(|| invalid("query width exceeds Int64"))?;
        let padding = super::axial_patch_stem::patch_padding(op, xy)?;
        let keep = op.unary("Not", &padding)?;
        let keep = unsqueeze(op, &keep, &[1, 2])?;
        let quarter = (head / 4) as usize;
        op.check_inline_budget(
            quarter
                .checked_mul(4)
                .ok_or_else(|| invalid("rotary table size overflows"))?,
        )?;
        let freq = (0..quarter)
            .flat_map(|i| (self.theta.powf(-(i as f64) / quarter as f64) as f32).to_le_bytes())
            .collect();
        let freq = op.constant(&TensorData::from_raw(
            DataType::Float32,
            vec![quarter],
            freq,
        ))?;
        let axes = op.cast(xy, DataType::Float32)?;
        let axes = unsqueeze(op, &axes, &[-1])?;
        let angles = op.mul(&axes, &freq)?;
        let cosine = op.unary("Cos", &angles)?;
        let sine = op.unary("Sin", &angles)?;
        let cos = op.cast(&cosine, self.dtype)?;
        let sin = op.cast(&sine, self.dtype)?;
        let fp32 = self.dtype == DataType::Float32;
        let mut axis_phase = |phase: &Value, axis| {
            let table = gather(op, phase, 2, axis)?;
            if fp32 {
                Ok(table)
            } else {
                unsqueeze(op, &table, &[2])
            }
        };
        let phases = AxialPhases {
            axes: [
                (axis_phase(&cos, 0)?, axis_phase(&sin, 0)?),
                (axis_phase(&cos, 1)?, axis_phase(&sin, 1)?),
            ],
            width: head / 2,
            fp32,
        };
        let repeat = if fp32 || heads == kv_heads {
            None
        } else {
            op.check_inline_budget(
                self.heads
                    .get()
                    .checked_mul(8)
                    .ok_or_else(|| invalid("group expansion size overflows"))?,
            )?;
            Some(
                (0..heads)
                    .map(|i| i / (heads / kv_heads))
                    .collect::<Vec<_>>(),
            )
        };
        for (i, block) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("blocks/{i}"), |op| {
                let z = self.norm(op, &x, Some(&block.attention_norm))?;
                let (q, k, v) = (
                    block.query.forward(op, z.clone())?,
                    block.key.forward(op, z.clone())?,
                    block.value.forward(op, z)?,
                );
                let q = op.reshape_to(&q, &[0, 0, heads, head])?;
                let k = op.reshape_to(&k, &[0, 0, kv_heads, head])?;
                let v = op.reshape_to(&v, &[0, 0, kv_heads, head])?;
                let q = self.norm(op, &q, Some(&block.query_norm))?;
                let k = self.norm(op, &k, Some(&block.key_norm))?;
                let v = self.norm(op, &v, None)?;
                let v = op.transpose(&v, &[0, 2, 1, 3])?;
                let z = if fp32 {
                    let q = op.transpose(&q, &[0, 2, 1, 3])?;
                    let k = op.transpose(&k, &[0, 2, 1, 3])?;
                    let q = phases.rotate(op, &q, self.heads.get())?;
                    let k = phases.rotate(op, &k, self.kv_heads.get())?;
                    sdpa(
                        op,
                        &q,
                        &k,
                        &v,
                        SdpaOptions {
                            layout: SdpaLayout::ExplicitHeads,
                            mask: Some(&keep),
                            scale: Some(SdpaScale::new(1.)?),
                            right_aligned_causal: None,
                        },
                    )?
                } else {
                    // Keep the checkpoint's BF16 score and probability round trips.
                    let q = phases.rotate(op, &q, self.heads.get())?;
                    let k = phases.rotate(op, &k, self.kv_heads.get())?;
                    let q = op.transpose(&q, &[0, 2, 1, 3])?;
                    let k = op.transpose(&k, &[0, 2, 3, 1])?;
                    let grouped = |op: &mut OpBuilder<'_>, x: Value| {
                        if let Some(indices) = &repeat {
                            op.onnx(
                                "Gather",
                                &[(&x).into(), Input::Ints(indices)],
                                &[("axis", Attribute::Int(1))],
                            )
                        } else {
                            Ok(x)
                        }
                    };
                    let k = grouped(op, k)?;
                    let v = grouped(op, v)?;
                    let scores = op.matmul(&q, &k)?;
                    let scores = op.cast(&scores, DataType::Float32)?;
                    let scores = op.onnx(
                        "Where",
                        &[
                            (&keep).into(),
                            (&scores).into(),
                            Input::F32(f32::NEG_INFINITY),
                        ],
                        &[],
                    )?;
                    let probs = op.onnx(
                        "Softmax",
                        &[(&scores).into()],
                        &[("axis", Attribute::Int(-1))],
                    )?;
                    let probs = op.cast(&probs, self.dtype)?;
                    op.matmul(&probs, &v)?
                };
                let z = op.transpose(&z, &[0, 2, 1, 3])?;
                let z = op.reshape_to(&z, &[0, 0, q_width])?;
                let z = block.attention_out.forward(op, z)?;
                let z = self.norm(op, &z, Some(&block.post_attention_norm))?;
                let x = op.add(&x, &z)?;
                let z = self.norm(op, &x, Some(&block.feed_forward_norm))?;
                let g = block.gate.forward(op, z.clone())?;
                let g = op.cast(&g, DataType::Float32)?;
                let g = self.activation.forward(op, g)?;
                let g = op.cast(&g, self.dtype)?;
                let u = block.up.forward(op, z)?;
                let z = op.mul(&g, &u)?;
                let z = block.down.forward(op, z)?;
                let z = self.norm(op, &z, Some(&block.post_feed_forward_norm))?;
                op.add(&x, &z)
            })?;
        }
        Ok(x)
    }
}
