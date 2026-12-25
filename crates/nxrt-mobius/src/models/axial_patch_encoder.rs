//! Packed axial vision encoder with explicit coordinate and grouping tensors.

use super::{
    clip::{AttentionWeights, NormWeights},
    grid_rotary_vision::round_source,
    patch_token_encoder::{Block, Weights, dim, invalid},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
    nn::split_last,
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::{collections::BTreeMap, num::NonZeroUsize};

const F32: DataType = DataType::Float32;
const I64: DataType = DataType::Int64;

pub struct AxialPatchBlock {
    pub block: Block,
    pub windowed: bool,
}

pub struct AxialPatchEncoder {
    pub patch_width: usize,
    pub width: usize,
    pub heads: usize,
    pub merge: NonZeroUsize,
    pub epsilon: f32,
    pub theta: f32,
    pub dtype: DataType,
    pub patch: LinearWeights,
    pub position_table: String,
    pub pre_norm: NormWeights,
    pub blocks: Vec<AxialPatchBlock>,
    pub post_norm: NormWeights,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axis: i64) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(&[axis])], &[])
}

fn same_group(op: &mut OpBuilder<'_>, ids: &Value) -> Result<Value> {
    let column = unsqueeze(op, ids, 1)?;
    op.onnx("Equal", &[(&column).into(), ids.into()], &[])
}

impl AxialPatchEncoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (width, heads) = (dim(self.width)?, dim(self.heads)?);
        let head = width / heads;
        if width % heads != 0
            || head == 0
            || head % 4 != 0
            || self.blocks.is_empty()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
            || !self.theta.is_finite()
            || self.theta <= 0.
            || !matches!(self.dtype, F32 | DataType::BFloat16)
        {
            return Err(invalid(
                "packed axial vision needs an axial head width divisible by four, nonempty blocks, positive theta and epsilon, and Float32 or BFloat16 storage",
            ));
        }
        let area = dim(self.merge.get())?
            .checked_pow(2)
            .ok_or_else(|| invalid("patch merge area exceeds Int64"))?;
        let output_width = width
            .checked_mul(area)
            .ok_or_else(|| invalid("merged patch width exceeds Int64"))?;
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("axial_patch_encoder");
        let rows = graph.symbol("patches")?;
        let pixels = graph.input("pixel_values", F32, vec![rows, self.patch_width.into()])?;
        let positions = graph.input("position_ids", I64, vec![rows, 2.into()])?;
        let frames = graph.input("frame_ids", I64, vec![rows])?;
        let windows = self
            .blocks
            .iter()
            .any(|b| b.windowed)
            .then(|| graph.input("window_ids", I64, vec![rows]))
            .transpose()?;
        let idx = graph.input("interp_indices", I64, vec![rows, 4.into()])?;
        let coeff = graph.input("interp_weights", F32, vec![rows, 4.into()])?;
        let shuffle = graph.input("shuffle_indices", I64, vec![rows])?;
        let w = Weights {
            tensors: &self.tensors,
            epsilon: self.epsilon,
        };
        let blocks = Weights {
            tensors: &self.tensors,
            epsilon: 1e-5,
        };
        let dtype = self.dtype;
        let mut op = graph.ops();
        let x = round_source(&mut op, pixels, dtype)?;
        let x = w.linear(&mut op, &self.patch, x)?;
        let x = round_source(&mut op, x, dtype)?;
        let table = w.read(&mut op, &self.position_table)?;
        let taps = op.onnx("Gather", &[(&table).into(), (&idx).into()], &[])?;
        let coeff = unsqueeze(&mut op, &coeff, -1)?;
        let y = op.mul(&taps, &coeff)?;
        let y = op.onnx(
            "ReduceSum",
            &[(&y).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let y = round_source(&mut op, y, dtype)?;
        let x = op.add(&x, &y)?;
        let x = round_source(&mut op, x, dtype)?;
        let x = w.norm(&mut op, &self.pre_norm, x)?;
        let mut x = round_source(&mut op, x, dtype)?;
        let frame_mask = same_group(&mut op, &frames)?;
        let window_mask = windows
            .as_ref()
            .map(|ids| -> Result<_> {
                let windows = same_group(&mut op, ids)?;
                op.onnx("And", &[(&frame_mask).into(), (&windows).into()], &[])
            })
            .transpose()?;
        let phases = self.phases(&mut op, &positions, head)?;
        for (i, layer) in self.blocks.iter().enumerate() {
            let mask = if layer.windowed {
                window_mask
                    .as_ref()
                    .ok_or_else(|| invalid("windowed block requires window_ids"))?
            } else {
                &frame_mask
            };
            x = op.with_scope(format!("blocks/{i}"), |op| {
                self.block(op, &blocks, layer, x, &phases, mask, [width, heads, head])
            })?;
        }
        let x = w.norm(&mut op, &self.post_norm, x)?;
        let x = round_source(&mut op, x, dtype)?;
        let x = op.onnx("Gather", &[(&x).into(), (&shuffle).into()], &[])?;
        let x = op.reshape_to(&x, &[-1, area, width])?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = op.reshape_to(&x, &[-1, output_width])?;
        let x = op.cast(&x, dtype)?;
        graph.output("last_hidden_state", &x)?;
        graph.finish()
    }

    fn phases(&self, op: &mut OpBuilder<'_>, coords: &Value, head: i64) -> Result<[Value; 2]> {
        let quarter = (head / 4) as usize;
        let bytes = quarter
            .checked_mul(4)
            .ok_or_else(|| invalid("axial frequencies exceed inline budget"))?;
        op.check_inline_budget(bytes)?;
        let freqs = TensorData::from_raw(
            F32,
            vec![quarter],
            (0..quarter)
                .flat_map(|i| (1. / self.theta.powf(i as f32 / quarter as f32)).to_le_bytes())
                .collect(),
        );
        let inv = op.constant(&freqs)?;
        let coords = op.cast(coords, F32)?;
        let coords = unsqueeze(op, &coords, -1)?;
        let xy = op.mul(&coords, &inv)?;
        let xy = op.reshape_to(&xy, &[-1, head / 2])?;
        let angles = op.onnx(
            "Concat",
            &[(&xy).into(), (&xy).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let cos = op.unary("Cos", &angles)?;
        let sin = op.unary("Sin", &angles)?;
        Ok([
            round_source(op, cos, self.dtype)?,
            round_source(op, sin, self.dtype)?,
        ])
    }

    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        op: &mut OpBuilder<'_>,
        w: &Weights<'_>,
        layer: &AxialPatchBlock,
        x: Value,
        [cos, sin]: &[Value; 2],
        mask: &Value,
        [width, heads, head]: [i64; 3],
    ) -> Result<Value> {
        let b = &layer.block;
        let dtype = self.dtype;
        let y = w.norm(op, &b.attention_norm, x.clone())?;
        let y = round_source(op, y, dtype)?;
        let [q, k, v] = match &b.attention.qkv {
            AttentionWeights::Separate { query, key, value } => [
                w.linear(op, query, y.clone())?,
                w.linear(op, key, y.clone())?,
                w.linear(op, value, y)?,
            ],
            AttentionWeights::Fused { qkv } => {
                let x = w.linear(op, qkv, y)?;
                split_last(op, &x, &[width as usize; 3])?
                    .try_into()
                    .map_err(|_| invalid("fused QKV did not yield three projection segments"))?
            }
        };
        let mut split = |v| {
            let v = round_source(op, v, dtype)?;
            let v = op.reshape_to(&v, &[-1, heads, head])?;
            op.transpose(&v, &[1, 0, 2])
        };
        let (q, k, v) = (split(q)?, split(k)?, split(v)?);
        let mut rotate = |x: Value| {
            let halves = split_last(op, &x, &[(head / 2) as usize; 2])?;
            let neg = op.unary("Neg", &halves[1])?;
            let swapped = op.onnx(
                "Concat",
                &[(&neg).into(), (&halves[0]).into()],
                &[("axis", Attribute::Int(-1))],
            )?;
            let a = op.mul(&x, cos)?;
            let b = op.mul(&swapped, sin)?;
            let x = op.add(&a, &b)?;
            round_source(op, x, dtype)
        };
        let q = rotate(q)?;
        let k = rotate(k)?;
        let k = op.transpose(&k, &[0, 2, 1])?;
        let scores = op.matmul(&q, &k)?;
        let scores = round_source(op, scores, dtype)?;
        let scores = op.onnx(
            "Mul",
            &[
                (&scores).into(),
                Input::F32((head as f64).sqrt().recip() as f32),
            ],
            &[],
        )?;
        let scores = round_source(op, scores, dtype)?;
        let scores = op.onnx(
            "Where",
            &[mask.into(), (&scores).into(), Input::F32(f32::NEG_INFINITY)],
            &[],
        )?;
        let p = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let p = round_source(op, p, dtype)?;
        let y = op.matmul(&p, &v)?;
        let y = round_source(op, y, dtype)?;
        let y = op.transpose(&y, &[1, 0, 2])?;
        let y = op.reshape_to(&y, &[-1, width])?;
        let y = w.linear(op, &b.attention.output, y)?;
        let y = round_source(op, y, dtype)?;
        let x = op.add(&x, &y)?;
        let x = round_source(op, x, dtype)?;
        let y = w.norm(op, &b.mlp_norm, x.clone())?;
        let y = round_source(op, y, dtype)?;
        let y = w.linear(op, &b.up, y)?;
        let y = round_source(op, y, dtype)?;
        let y = b.activation.forward(op, y)?;
        let y = round_source(op, y, dtype)?;
        let y = w.linear(op, &b.down, y)?;
        let y = round_source(op, y, dtype)?;
        let x = op.add(&x, &y)?;
        round_source(op, x, dtype)
    }
}
