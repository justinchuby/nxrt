//! Raster patch transformer with axial RoPE and optional non-overlapping windows.

use super::{
    absolute_seq2seq::{dimension, unsqueeze},
    dense::{Rotary, RotaryLayout},
    tiled_patch_stem::TiledPatchStem,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    nn::{LayerNorm, Linear, Mlp},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::num::NonZeroUsize;

pub struct TiledPatchBlock {
    pub attention_norm: LayerNorm,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    pub mlp_norm: LayerNorm,
    pub mlp: Mlp,
    pub windowed: bool,
}

pub struct TiledPatchTransformer {
    pub stem: TiledPatchStem,
    pub input_norm: LayerNorm,
    pub heads: NonZeroUsize,
    pub window: NonZeroUsize,
    pub theta: f32,
    pub blocks: Vec<TiledPatchBlock>,
}

fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("tiled patch transformer: {message}"))
}

struct Grid {
    height: i64,
    width: i64,
    channels: i64,
    window: i64,
    groups: [i64; 2],
}

impl Grid {
    fn pack(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let Self {
            height: h,
            width: w,
            channels: c,
            window: s,
            groups: [a, b],
        } = *self;
        let x = op.reshape_to(x, &[0, h, w, c])?;
        let padding = [0, 0, 0, 0, 0, a * s - h, b * s - w, 0];
        let x = if padding.iter().any(|&x| x != 0) {
            op.onnx("Pad", &[(&x).into(), Input::Ints(&padding)], &[])?
        } else {
            x
        };
        let x = op.reshape_to(&x, &[0, a, s, b, s, c])?;
        let x = op.transpose(&x, &[0, 1, 3, 2, 4, 5])?;
        op.reshape_to(&x, &[-1, s * s, c])
    }

    fn unpack(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let Self {
            height: h,
            width: w,
            channels: c,
            window: s,
            groups: [a, b],
        } = *self;
        let x = op.reshape_to(x, &[-1, a, b, s, s, c])?;
        let x = op.transpose(&x, &[0, 1, 3, 2, 4, 5])?;
        let x = op.reshape_to(&x, &[0, a * s, b * s, c])?;
        let x = if [a * s, b * s] != [h, w] {
            op.onnx(
                "Slice",
                &[
                    (&x).into(),
                    Input::Ints(&[0, 0]),
                    Input::Ints(&[h, w]),
                    Input::Ints(&[1, 2]),
                ],
                &[],
            )?
        } else {
            x
        };
        op.reshape_to(&x, &[0, h * w, c])
    }
}

impl TiledPatchTransformer {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let pixels = self.input(&mut graph)?;
        let x = self.forward(&mut graph.ops(), &pixels)?;
        graph.output("last_hidden_state", &x)?;
        graph.finish()
    }

    pub(super) fn input(&self, graph: &mut GraphBuilder) -> Result<Value> {
        let [channels, h, w] = self.stem.image;
        let batch = graph.symbol("batch")?;
        graph.input(
            "pixel_values",
            DataType::Float32,
            vec![batch, channels.into(), h.into(), w.into()],
        )
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, pixels: &Value) -> Result<Value> {
        let heads = self.heads.get();
        let [_, h, w] = self.stem.image;
        let [hidden, _, _, _] = *self.stem.weight.binding().logical_shape.as_slice() else {
            return Err(invalid("expected a rank-four patch kernel"));
        };
        let p = self.stem.patch.get();
        let side = self.window.get();
        let [gh, gw] = [h / p, w / p];
        let d = hidden / heads;
        if gh == 0
            || gw == 0
            || d == 0
            || !hidden.is_multiple_of(heads)
            || !d.is_multiple_of(4)
            || !self.theta.is_finite()
            || self.theta <= 0.
            || self.blocks.is_empty()
        {
            return Err(invalid(
                "need a nonempty grid and tower, positive rotary base, and head width divisible by four",
            ));
        }
        let groups = [gh.div_ceil(side), gw.div_ceil(side)];
        let d_i64 = i64::try_from(d).map_err(|_| invalid("head width exceeds Int64"))?;
        for (a, b) in [(gh, gw), (side, side), (groups[0], side), (groups[1], side)] {
            if a.checked_mul(b).is_none_or(|n| i64::try_from(n).is_err()) {
                return Err(invalid("grid extents exceed Int64"));
            }
        }
        let grid = Grid {
            height: gh as i64,
            width: gw as i64,
            channels: i64::try_from(hidden).map_err(|_| invalid("patch width exceeds Int64"))?,
            window: side as i64,
            groups: groups.map(|n| n as i64),
        };
        let patches = self.stem.forward(op, pixels)?;
        let mut x = self.input_norm.forward(op, patches)?;
        let mut global = None;
        let mut local = None;
        for (i, block) in self.blocks.iter().enumerate() {
            let (slot, height, width, scale) = if block.windowed {
                (&mut local, side, side, 1.)
            } else {
                (&mut global, gh, gw, side as f32 / gw as f32)
            };
            if slot.is_none() {
                *slot = Some(axial_tables(op, [height, width], d, self.theta, scale)?);
            }
            let [cos, sin] = slot.as_ref().expect("phase tables initialized");
            x = op.with_scope(format!("layers/{i}"), |op| {
                let mut z = block.attention_norm.forward(op, x.clone())?;
                if block.windowed {
                    // Source pads normalized tokens before Q/K/V; padding participates in attention.
                    z = grid.pack(op, &z)?;
                }
                let batch = dimension(op, &z, 0)?;
                let batch = unsqueeze(op, &batch, &[0])?;
                let shape = op.onnx(
                    "Concat",
                    &[
                        (&batch).into(),
                        Input::Ints(&[(height * width) as i64, d_i64 / 2]),
                    ],
                    &[("axis", Attribute::Int(0))],
                )?;
                let expand = |op: &mut OpBuilder<'_>, phase: &Value| {
                    op.onnx("Expand", &[phase.into(), (&shape).into()], &[])
                };
                let cos = expand(op, cos)?;
                let sin = expand(op, sin)?;
                let q = block.query.forward(op, z.clone())?;
                let k = block.key.forward(op, z.clone())?;
                let v = block.value.forward(op, z)?;
                let q = Rotary::apply_phases(
                    op,
                    &q,
                    &cos,
                    &sin,
                    heads,
                    d_i64,
                    RotaryLayout::AdjacentPairs,
                )?;
                let k = Rotary::apply_phases(
                    op,
                    &k,
                    &cos,
                    &sin,
                    heads,
                    d_i64,
                    RotaryLayout::AdjacentPairs,
                )?;
                let y = op.packed_attention(&q, &k, &v, heads as i64, None)?;
                let y = block.output.forward(op, y)?;
                let y = if block.windowed {
                    grid.unpack(op, &y)?
                } else {
                    y
                };
                let x = op.add(&x, &y)?;
                let z = block.mlp_norm.forward(op, x.clone())?;
                let z = block.mlp.forward(op, z)?;
                op.add(&x, &z)
            })?;
        }
        Ok(x)
    }
}

pub(super) fn axial_tables(
    op: &mut OpBuilder<'_>,
    [h, w]: [usize; 2],
    d: usize,
    theta: f32,
    scale: f32,
) -> Result<[Value; 2]> {
    let rows = h * w;
    let bins = d / 4;
    let bytes = rows
        .checked_mul(d)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            invalid("rotary phase table size overflows; reduce the grid or head width")
        })?;
    op.check_inline_budget(bytes)?;
    let frequencies = (0..bins)
        .map(|i| theta.powf(-(i as f32) / (bins as f32)))
        .collect::<Vec<_>>();
    let mut cos = Vec::with_capacity(bytes / 2);
    let mut sin = Vec::with_capacity(bytes / 2);
    for y in 0..h {
        for x in 0..w {
            for index in [x, y] {
                let index = index as f32 * scale;
                for frequency in &frequencies {
                    let phase = index * frequency;
                    cos.extend(phase.cos().to_le_bytes());
                    sin.extend(phase.sin().to_le_bytes());
                }
            }
        }
    }
    let tensor = |bytes| TensorData::from_raw(DataType::Float32, vec![1, rows, d / 2], bytes);
    Ok([op.constant(&tensor(cos))?, op.constant(&tensor(sin))?])
}
